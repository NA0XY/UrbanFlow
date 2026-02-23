import argparse
import yaml
import os
import sys
import time
import threading
from datetime import datetime
import pandas as pd
import numpy as np
import openmeteo_requests
import requests_cache
from retry_requests import retry
from termcolor import colored
import geopandas as gpd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from scipy.spatial import cKDTree
from scipy.spatial import cKDTree

# Import the environment-aware path manager
from config_utils import get_config_path, get_data_dir

# Setup paths
CONFIG_PATH = get_config_path()
DATA_RAW_DIR = get_data_dir() / "raw"
DATA_PROCESSED_DIR = get_data_dir() / "processed"

def load_config():
    """Load cities configuration."""
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)["cities"]

def get_grid_points(bbox, resolution=0.01):
    """
    Generate a grid of (lat, lon) coordinates covering the bounding box.
    0.01 degrees is roughly 1km spacing, resulting in high-resolution spatial coverage.
    """
    lats = np.arange(bbox["south"], bbox["north"] + resolution, resolution)
    lons = np.arange(bbox["west"], bbox["east"] + resolution, resolution)
    
    # Create meshgrid
    lon_grid, lat_grid = np.meshgrid(lons, lats)
    
    # Flatten to list of (lat, lon) tuples
    grid_points = list(zip(lat_grid.flatten(), lon_grid.flatten()))
    return grid_points

def fetch_chunk(openmeteo, lat, lon, start_date_str, end_date_str):
    """Fetches a single chunk of data from Open-Meteo for a specific coordinate."""
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date_str,
        "end_date": end_date_str,
        "hourly": ["precipitation", "soil_moisture_0_to_7cm"],
        "timezone": "auto"
    }
    
    try:
        responses = openmeteo.weather_api(url, params=params)
        response = responses[0]
        hourly = response.Hourly()
        
        # Optimize memory: convert to float16 immediately since precision isn't sub-millimeter
        hourly_precipitation = hourly.Variables(0).ValuesAsNumpy().astype(np.float16)
        hourly_soil_moisture = hourly.Variables(1).ValuesAsNumpy().astype(np.float16)
        
        hourly_data = {
            "timestamp": pd.date_range(
                start = pd.to_datetime(hourly.Time(), unit = "s", utc = True),
                end = pd.to_datetime(hourly.TimeEnd(), unit = "s", utc = True),
                freq = pd.Timedelta(seconds = hourly.Interval()),
                inclusive = "left"
            )
        }
        
        hourly_data["precipitation_mm"] = hourly_precipitation
        hourly_data["soil_moisture"] = hourly_soil_moisture
        
        # Add coordinate identifiers so we can map back to hexes later
        hourly_data["grid_lat"] = np.float32(lat)
        hourly_data["grid_lon"] = np.float32(lon)
        
        return pd.DataFrame(data=hourly_data)
        
    except Exception as e:
        error_str = str(e)
        if "limit exceeded" in error_str.lower():
             print(colored(f"\n[!] Rate Limit Detected at chunk {start_date_str}: {error_str}", "red"))
             return "RATE_LIMIT"
        print(colored(f"\nError fetching chunk {start_date_str} to {end_date_str} at ({lat}, {lon}): {e}", "red"))
        return None

def fetch_point_history(openmeteo, lat, lon, start_date, end_date, cache_file):
    """
    Fetches the full 21-year history for a single point, chunked by 2-years.
    Saves to a temporary parquet file so we can resume if killed.
    """
    if os.path.exists(cache_file):
        print(f"   {colored('↪ CACHED:', 'green')} Found history for ({lat:.4f}, {lon:.4f}) at {cache_file.name}. Skipping download.")
        return pd.read_parquet(cache_file)
        
    start_dt = pd.to_datetime(start_date)
    end_dt = pd.to_datetime(end_date)
    date_chunks = pd.date_range(start=start_dt, end=end_dt, freq='2YS').tolist()
    
    if len(date_chunks) == 0 or date_chunks[-1] < end_dt:
         date_chunks.append(end_dt)
    if date_chunks[0] > start_dt:
         date_chunks.insert(0, start_dt)
         
    total_chunks = len(date_chunks) - 1
    point_frames = []
    
    # Background heartbeat for Colab Activity Tracking
    stop_heartbeat = False
    def heartbeat():
        elapsed = 0
        while not stop_heartbeat:
            time.sleep(1)
            elapsed += 1
            if elapsed > 0 and elapsed % 30 == 0 and not stop_heartbeat:
                print(colored(f"        ... still downloading 21-yr history ({elapsed}s elapsed) ...", "magenta"))
                sys.stdout.flush()
                
    t = threading.Thread(target=heartbeat)
    t.start()
    
    try:
        for i in range(total_chunks):
            c_start = date_chunks[i].strftime('%Y-%m-%d')
            c_end = (date_chunks[i+1] - pd.Timedelta(days=1)).strftime('%Y-%m-%d') if i < total_chunks - 1 else date_chunks[i+1].strftime('%Y-%m-%d')
            
            chunk_success = False
            while not chunk_success:
                df_chunk = fetch_chunk(openmeteo, lat, lon, c_start, c_end)
                
                if isinstance(df_chunk, pd.DataFrame):
                     point_frames.append(df_chunk)
                     chunk_success = True
                elif df_chunk == "RATE_LIMIT":
                     print(colored(f"\n⏸️  HOURLY LIMIT HIT! The API has locked us out. Sleeping for 20 minutes to wait for the hourly reset...", "yellow", attrs=['bold']))
                     # Suspend the heartbeat so we don't spam for 20 minutes
                     stop_heartbeat = True
                     t.join() 
                     
                     # The 20-minute hibernation
                     for m in range(20, 0, -1):
                         print(colored(f"   ⏳ Resuming in {m} minutes...", "yellow"))
                         time.sleep(60)
                         
                     print(colored("\n▶️  Resuming extraction...", "green", attrs=['bold']))
                     
                     # Restart the heartbeat thread
                     stop_heartbeat = False
                     t = threading.Thread(target=heartbeat)
                     t.start()
                else:
                     # It returned None (some other unrecoverable error), skip chunk
                     chunk_success = True
            
            # API Respect - Increased to prevent "Minutely/Hourly API request limit exceeded"
            time.sleep(1.5)
    finally:
        stop_heartbeat = True
        t.join()
        
    if not point_frames:
        return None
        
    full_point_df = pd.concat(point_frames, ignore_index=True)
    full_point_df = full_point_df.sort_values(by="timestamp").drop_duplicates(subset=["timestamp"]).reset_index(drop=True)
    
    # Save to individual point cache
    full_point_df.to_parquet(cache_file, engine='pyarrow', compression='brotli', index=False)
    return full_point_df

def execute_spatial_weather_engine(city_key, start_date, end_date, worker_id, total_workers):
    print(colored(f"\n🌍 Init Hourly Spatial Weather Engine: {city_key.upper()}", "cyan", attrs=['bold']))
    
    # 1. Config & Validation
    cities_config = load_config()
    if city_key not in cities_config:
         sys.exit(colored(f"Error: '{city_key}' not in configs.", "red"))
         
    hex_path = DATA_RAW_DIR / city_key / f"{city_key}_hex_grid.geojson"
    if not hex_path.exists():
         sys.exit(colored(f"Error: {city_key}_hex_grid.geojson not found! Run generate_hex_grid.py first.", "red"))

    # 2. Generate Sampling Grid
    bbox = cities_config[city_key]["bbox"]
    # 0.01 degrees ~ 1km resolution
    grid_points = get_grid_points(bbox, resolution=0.01)
    total_nodes = len(grid_points)
    print(colored(f"🗺️  Generated High-Res Spatial Sampling Grid: {total_nodes} Weather Nodes.", "yellow"))
    print(f"   (At 0.01° resolution [~1km], it requires {total_nodes} sampling points to fully cover {city_key}'s bounding box.)\n")
    
    # --- DISTRIBUTED WORKER SLICING ---
    chunk_size = int(np.ceil(total_nodes / total_workers))
    start_idx = (worker_id - 1) * chunk_size
    end_idx = start_idx + chunk_size
    my_grid_points = grid_points[start_idx:end_idx]
    
    print(colored(f"🖥️  Distributed Scope: Worker {worker_id}/{total_workers}", "cyan", attrs=['bold']))
    print(colored(f"   Targeting nodes {start_idx+1} to min({end_idx}, {total_nodes}) -> Total {len(my_grid_points)} nodes to extract.\n", "cyan"))
    
    # 3. Setup Directories & Cache Layer
    output_dir = DATA_PROCESSED_DIR / city_key / "weather_high_res"
    cache_dir = DATA_RAW_DIR / city_key / "weather_high_res_cache"
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    # API Resiliency - Upgraded for heavy bulk extraction
    # The Open-Meteo free tier has strict limits (10,000/day, 500/hour, 100/min approx)
    cache_session = requests_cache.CachedSession('.cache', expire_after=-1)
    
    # Configure retry strategy with capped connection pooling
    retry_strategy = Retry(
        total=10, # Increased retries
        backoff_factor=2.0, # Exponential backoff: 2, 4, 8, 16, 32...
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["HEAD", "GET", "OPTIONS"]
    )
    adapter = HTTPAdapter(max_retries=retry_strategy, pool_connections=1, pool_maxsize=1)
    cache_session.mount("https://", adapter)
    cache_session.mount("http://", adapter)
    
    retry_session = retry(cache_session, retries=10, backoff_factor=2.0)
    openmeteo = openmeteo_requests.Client(session=retry_session)

    # 4. The Bulk Fetcher
    print(colored("\n📥 Commencing Distributed Historical Extraction (21 Years per Node)...", "cyan"))
    all_weather_dfs = []
    
    for relative_idx, (lat, lon) in enumerate(my_grid_points):
        global_idx = start_idx + relative_idx
        print(colored(f"\nWorker {worker_id} Node {relative_idx+1}/{len(my_grid_points)} [Global Node {global_idx+1}]: ({lat:.4f}, {lon:.4f})", "magenta"))
        
        # Save cache directly to the new isolated Drive path
        cache_file = cache_dir / f"node_{global_idx}_{lat:.4f}_{lon:.4f}.parquet"
        
        df = fetch_point_history(openmeteo, lat, lon, start_date, end_date, cache_file)
        if df is not None:
            all_weather_dfs.append(df)
            
    if not all_weather_dfs:
         sys.exit(colored(f"Worker {worker_id} Finished: No weather data extracted.", "red"))
         
    # Merge all grid data into one master DataFrame
    print(colored("\n🧩 Merging spatial weather nodes...", "yellow"))
    master_weather_df = pd.concat(all_weather_dfs, ignore_index=True)
    
    # Create KDTree from unique grid points for fast nearest-neighbor lookups
    unique_coords = master_weather_df[['grid_lat', 'grid_lon']].drop_duplicates().values
    tree = cKDTree(unique_coords)
    
    # Memory optimization: allow python to free the list of 255 separate DFs
    del all_weather_dfs
    
    # 5. The "Hex-Link" (Spatial Mapping)
    print(colored("\n🔗 Performing 'Hex-Link' Nearest-Neighbor Mapping...", "cyan"))
    sys.stdout.flush()
    gdf_hex = gpd.read_file(hex_path)
    
    # Extract hex centroids
    centroids = gdf_hex.geometry.centroid
    hex_coords = np.array([(pt.y, pt.x) for pt in centroids]) # (lat, lon)
    
    # Query the KDTree: For each hex centroid, find the index of the nearest weather grid node
    print("Executing cKDTree search across 7,200 hexagons...")
    sys.stdout.flush()
    distances, indices = tree.query(hex_coords)
    
    # Map the nearest weather node coordinates back to the hexagons
    nearest_weather_nodes = unique_coords[indices]
    gdf_hex['match_lat'] = np.float32(nearest_weather_nodes[:, 0])
    gdf_hex['match_lon'] = np.float32(nearest_weather_nodes[:, 1])
    
    # Assign a unique integer ID to each weather node to reduce memory in joins
    unique_coords_df = pd.DataFrame(unique_coords, columns=['grid_lat', 'grid_lon'])
    unique_coords_df['weather_node_id'] = unique_coords_df.index.astype(np.int16)
    
    # Create the mapping between hex_id and the weather node it belongs to
    hex_mapping_df = pd.DataFrame({
         'hex_id': gdf_hex['hex_id'],
         'grid_lat': gdf_hex['match_lat'],
         'grid_lon': gdf_hex['match_lon']
    })
    
    hex_mapping_df = hex_mapping_df.merge(unique_coords_df, on=['grid_lat', 'grid_lon'], how='left')
    # Keep only the optimal mapping info
    hex_mapping_df = hex_mapping_df[['hex_id', 'weather_node_id', 'grid_lat', 'grid_lon']]
    
    # 6. Refactor into Relational Tables (OOM-Safe)
    print(colored("\n💥 Refactoring into Relational Memory-Optimized Engine Tables...", "yellow"))
    sys.stdout.flush()
    # Apply optimal IDs, drop heavy 32-bit floats
    master_weather_df = master_weather_df.merge(unique_coords_df, on=['grid_lat', 'grid_lon'], how='left')
    master_weather_df = master_weather_df.drop(columns=['grid_lat', 'grid_lon'])
    
    # Multi-Index: [weather_node_id, timestamp] provides hyper-fast lookups for GNN training.
    master_weather_df = master_weather_df.set_index(["weather_node_id", "timestamp"]).sort_index()

    # 7. Save to Production
    output_path_nodes = output_dir / f"{city_key}_hourly_weather_nodes.parquet"
    output_path_map = output_dir / f"{city_key}_hex_weather_mapping.parquet"
    
    print(colored(f"\n💾 Saving Memory-Optimized Parquets to disk...", "green"))
    sys.stdout.flush()
    # Engine 'pyarrow' handles multi-index properly
    master_weather_df.to_parquet(output_path_nodes, engine='pyarrow', compression='brotli')
    hex_mapping_df.to_parquet(output_path_map, engine='pyarrow', compression='brotli')
    
    w_size = os.path.getsize(output_path_nodes) / (1024 * 1024)
    h_size = os.path.getsize(output_path_map) / (1024 * 1024)
    print(colored(f"✅ Success! Generated Split Engine Registry.", "green", attrs=['bold']))
    print(f"Weather Nodes: {output_path_nodes.name} ({w_size:.2f} MB)")
    print(f"Hex Mapping: {output_path_map.name} ({h_size:.2f} MB)")

def main():
    parser = argparse.ArgumentParser(description="Distributed High-Resolution Spatial Weather Engine (1km)")
    parser.add_argument("--city", required=True, help="City key (e.g., bengaluru)")
    parser.add_argument("--start_date", default="2004-01-01", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end_date", default="2025-12-31", help="End date (YYYY-MM-DD)")
    parser.add_argument("--worker_id", type=int, default=1, help="Worker ID for distributed extraction")
    parser.add_argument("--total_workers", type=int, default=1, help="Total number of workers")
    
    args = parser.parse_args()
    execute_spatial_weather_engine(args.city.lower(), args.start_date, args.end_date, args.worker_id, args.total_workers)

if __name__ == "__main__":
    main()
