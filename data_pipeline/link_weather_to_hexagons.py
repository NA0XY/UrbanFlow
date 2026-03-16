import argparse
import yaml
import os
import sys
<<<<<<< HEAD
=======
import warnings
>>>>>>> harsh
import pandas as pd
import numpy as np
from termcolor import colored
import geopandas as gpd
from scipy.spatial import cKDTree
<<<<<<< HEAD
=======
import pyarrow as pa
import pyarrow.parquet as pq
>>>>>>> harsh

# Import the environment-aware path manager
from config_utils import get_config_path, get_data_dir

# Setup paths
CONFIG_PATH = get_config_path()
DATA_RAW_DIR = get_data_dir() / "raw"
DATA_PROCESSED_DIR = get_data_dir() / "processed"

def load_config():
    """Load cities configuration."""
    with open(CONFIG_PATH, "r") as f:
        cfg = yaml.safe_load(f)
        return cfg.get("cities", cfg)

def perform_spatial_link(city_key):
    print(colored(f"\n🌍 Init Spatial Hex-Link Weather Connector: {city_key.upper()}", "cyan", attrs=['bold']))

    # 1. Config & Validation
    cities_config = load_config()
    if city_key not in cities_config:
         sys.exit(colored(f"Error: '{city_key}' not in configs.", "red"))

    weather_dir = DATA_PROCESSED_DIR / city_key / "weather_high_res"
    if not weather_dir.exists():
        weather_dir = DATA_PROCESSED_DIR / city_key

    output_path_nodes = weather_dir / f"{city_key}_hourly_weather_nodes.parquet"
    output_path_map = weather_dir / f"{city_key}_hex_weather_mapping.parquet"

    # 1.5 Cache Check
    if output_path_nodes.exists() and output_path_map.exists():
        print(colored(f"   ↪ Output parquets already exist (CACHED). Skipping mapping.", "green"))
        return

    hex_path = DATA_RAW_DIR / city_key / f"{city_key}_hex_grid.geojson"
    if not hex_path.exists():
         sys.exit(colored(f"Error: {city_key}_hex_grid.geojson not found! Run generate_hex_grid.py first.", "red"))

    # 2. Setup Directories
    weather_dir = DATA_PROCESSED_DIR / city_key / "weather_high_res"
    if not weather_dir.exists():
        weather_dir = DATA_PROCESSED_DIR / city_key
        
    master_weather_path = weather_dir / f"{city_key}_hourly_weather_nodes_raw.parquet"
    if not master_weather_path.exists():
        sys.exit(colored(f"Error: Raw weather nodes '{master_weather_path.name}' not found. Run weather extraction first.", "red"))
        
<<<<<<< HEAD
    # 3. Load Raw Weather Data
    print(colored("\n📥 Loading extracted raw weather nodes...", "cyan"))
    master_weather_df = pd.read_parquet(master_weather_path)
    
    # Optimization: define coordinates from valid nodes avoiding memory copy
    unique_coords_df = master_weather_df[['weather_node_id', 'grid_lat', 'grid_lon']].drop_duplicates()
    unique_coords = unique_coords_df[['grid_lat', 'grid_lon']].values
    weather_node_ids = unique_coords_df['weather_node_id'].values
    
    # Create KDTree from unique grid points for fast nearest-neighbor lookups
    tree = cKDTree(unique_coords)
        
=======
    # 3. Build KDTree from spatial columns only (avoids loading full parquet into RAM)
    print(colored("\n📥 Loading spatial index columns from raw weather nodes...", "cyan"))
    coords_df = pd.read_parquet(master_weather_path, columns=['weather_node_id', 'grid_lat', 'grid_lon'])
    unique_coords_df = coords_df.drop_duplicates(subset=['weather_node_id'])
    del coords_df  # free immediately — only need unique rows

    unique_coords = unique_coords_df[['grid_lat', 'grid_lon']].values
    weather_node_ids = unique_coords_df['weather_node_id'].values
    del unique_coords_df

    # Create KDTree from unique grid points for fast nearest-neighbor lookups
    tree = cKDTree(unique_coords)

>>>>>>> harsh
    # 4. The "Hex-Link" (Spatial Mapping)
    print(colored("\n🔗 Performing 'Hex-Link' Nearest-Neighbor Mapping...", "cyan"))
    sys.stdout.flush()
    gdf_hex = gpd.read_file(hex_path)
<<<<<<< HEAD
    
    # Extract hex centroids
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        centroids = gdf_hex.geometry.centroid
        
    hex_coords = np.array([(pt.y, pt.x) for pt in centroids]) # (lat, lon)
    
=======

    # Extract hex centroids
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        centroids = gdf_hex.geometry.centroid

    hex_coords = np.array([(pt.y, pt.x) for pt in centroids])  # (lat, lon)

>>>>>>> harsh
    # Query the KDTree: For each hex centroid, find the index of the nearest weather grid node
    print(colored(f"Executing cKDTree search across {len(hex_coords)} hexagons...", "yellow"))
    sys.stdout.flush()
    distances, indices = tree.query(hex_coords)
<<<<<<< HEAD
    
=======

>>>>>>> harsh
    # Map the nearest weather node coordinates back to the hexagons
    nearest_node_ids = weather_node_ids[indices]
    nearest_lats = unique_coords[indices, 0]
    nearest_lons = unique_coords[indices, 1]
<<<<<<< HEAD
    
=======
    del tree, unique_coords, weather_node_ids, distances, indices

>>>>>>> harsh
    # Create the mapping between hex_id and the weather node it belongs to
    hex_mapping_df = pd.DataFrame({
         'hex_id': gdf_hex['hex_id'],
         'weather_node_id': nearest_node_ids,
         'grid_lat': np.float32(nearest_lats),
         'grid_lon': np.float32(nearest_lons)
    })
<<<<<<< HEAD
    
    # 5. Refactor into Relational Tables (OOM-Safe)
    print(colored("\n💥 Refactoring into Relational Memory-Optimized Engine Tables...", "yellow"))
    sys.stdout.flush()
    
    # Multi-Index: [weather_node_id, timestamp] provides hyper-fast lookups for GNN training.
    # The dataframe is inherently sorted due to processing globally sequential nodes each having chronologically ordered queries
    if 'grid_lat' in master_weather_df.columns:
        master_weather_df = master_weather_df.drop(columns=['grid_lat', 'grid_lon'])
        
    master_weather_df.set_index(["weather_node_id", "timestamp"], inplace=True)

    # 6. Save to Production
    output_dir = weather_dir
    output_path_nodes = output_dir / f"{city_key}_hourly_weather_nodes.parquet"
    output_path_map = output_dir / f"{city_key}_hex_weather_mapping.parquet"
    
    print(colored(f"\n💾 Saving Memory-Optimized Parquets to disk...", "green"))
    sys.stdout.flush()
    # Engine 'pyarrow' handles multi-index properly
    master_weather_df.to_parquet(output_path_nodes, engine='pyarrow', compression='brotli')
=======
    del gdf_hex, nearest_node_ids, nearest_lats, nearest_lons

    # 5. Refactor into Relational Tables — stream the raw parquet row-group by row-group
    #    to avoid loading the full file into RAM (drop lat/lon, set multi-index per batch)
    print(colored("\n💥 Streaming raw nodes -> Relational Memory-Optimized Engine Table...", "yellow"))
    sys.stdout.flush()

    output_dir = weather_dir
    output_path_nodes = output_dir / f"{city_key}_hourly_weather_nodes.parquet"
    output_path_map = output_dir / f"{city_key}_hex_weather_mapping.parquet"

    raw_pf = pq.ParquetFile(master_weather_path)
    nodes_writer = None
    total_rows = 0
    try:
        for batch in raw_pf.iter_batches(batch_size=500_000):
            df_batch = batch.to_pandas()

            # Drop spatial columns no longer needed
            df_batch.drop(columns=['grid_lat', 'grid_lon'], errors='ignore', inplace=True)

            # Set multi-index
            df_batch.set_index(["weather_node_id", "timestamp"], inplace=True)

            table = pa.Table.from_pandas(df_batch, preserve_index=True)
            if nodes_writer is None:
                nodes_writer = pq.ParquetWriter(output_path_nodes, table.schema, compression='brotli')
            nodes_writer.write_table(table)

            total_rows += len(df_batch)
            del df_batch, table
    finally:
        if nodes_writer:
            nodes_writer.close()

    # 6. Save hex mapping (small — fits comfortably in RAM)
    print(colored(f"\n💾 Saving Hex Mapping parquet...", "green"))
    sys.stdout.flush()
>>>>>>> harsh
    hex_mapping_df.to_parquet(output_path_map, engine='pyarrow', compression='brotli')
    
    w_size = os.path.getsize(output_path_nodes) / (1024 * 1024)
    h_size = os.path.getsize(output_path_map) / (1024 * 1024)
    print(colored(f"✅ Success! Generated Split Engine Registry.", "green", attrs=['bold']))
<<<<<<< HEAD
    print(f"Weather Nodes: {output_path_nodes.name} ({w_size:.2f} MB)")
    print(f"Hex Mapping: {output_path_map.name} ({h_size:.2f} MB)")
    
=======
    print(f"Weather Nodes: {output_path_nodes.name} ({w_size:.2f} MB)  |  Rows: {total_rows:,}")
    print(f"Hex Mapping:   {output_path_map.name} ({h_size:.2f} MB)")

>>>>>>> harsh
    # Optional: cleanup raw file
    try:
        os.remove(master_weather_path)
    except:
        pass

def main():
    parser = argparse.ArgumentParser(description="Spatial Weather Hex-Link Mapping Engine")
    parser.add_argument("--city", required=True, help="City key (e.g., bengaluru)")
    
    args = parser.parse_args()
    perform_spatial_link(args.city.lower())

if __name__ == "__main__":
    main()
