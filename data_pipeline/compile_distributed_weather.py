import argparse
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from termcolor import colored
import yaml
import pyarrow as pa
import pyarrow.parquet as pq

# Import the environment-aware path manager
from config_utils import get_config_path, get_data_dir

# Setup paths
CONFIG_PATH = get_config_path()
DATA_PROCESSED_DIR = get_data_dir() / "processed"

def load_config():
    with open(CONFIG_PATH, "r") as f:
        cfg = yaml.safe_load(f)
        return cfg.get("cities", cfg)

def get_grid_points(bbox, resolution=0.01):
    lats = np.arange(bbox["south"], bbox["north"] + resolution, resolution)
    lons = np.arange(bbox["west"], bbox["east"] + resolution, resolution)
    lon_grid, lat_grid = np.meshgrid(lons, lats)
    return list(zip(lat_grid.flatten(), lon_grid.flatten()))

def compile_workers(city_key):
    print(colored(f"\n🌍 Init Distributed Weather Node Compiler: {city_key.upper()}", "cyan", attrs=['bold']))
    
    cities_config = load_config()
    if city_key not in cities_config:
         sys.exit(colored(f"Error: '{city_key}' not in configs.", "red"))

    weather_dir = DATA_PROCESSED_DIR / city_key / "weather_high_res"
    if not weather_dir.exists():
         sys.exit(colored(f"Error: Weather directory '{weather_dir}' not found.", "red"))

    output_path = weather_dir / f"{city_key}_hourly_weather_nodes_raw.parquet"
    final_output_path = weather_dir / f"{city_key}_hourly_weather_nodes.parquet"

    # 0. Check if it's already been compiled or fully processed
    if output_path.exists() or final_output_path.exists():
        print(colored(f"   ℹ️  Weather nodes already exist (raw or processed). Skipping...", "yellow"))
        return

    # Find all worker output files
    worker_files = list(weather_dir.glob(f"{city_key}_hourly_weather_nodes_worker_*.parquet"))
    
    if not worker_files:
        sys.exit(colored(f"Error: No worker output parquets found in {weather_dir}", "red"))
        
    print(colored(f"📥 Found {len(worker_files)} worker shards to compile...", "cyan"))
    
    # 1. Generate the spatial grid to recover dropped lat/lon coordinates
    bbox = cities_config[city_key]["bbox"]
    grid_points = get_grid_points(bbox, resolution=0.01)
    
    # original_id -> lat/lon mapping
    id_to_lat = {i: np.float32(pt[0]) for i, pt in enumerate(grid_points)}
    id_to_lon = {i: np.float32(pt[1]) for i, pt in enumerate(grid_points)}

    # 2. Read all files to find unique original IDs (to calculate gapless mapping)
    print(colored("🔍 Scanning shards for valid nodes...", "yellow"))
    valid_original_ids = set()
    for f in sorted(worker_files):
        df = pd.read_parquet(f, columns=['weather_node_id']).drop_duplicates()
        valid_original_ids.update(df['weather_node_id'].unique())
        
    sorted_valid_ids = sorted(list(valid_original_ids))
    
    # Map old ID -> new gapless ID
    old_id_to_new_id = {old_id: new_id for new_id, old_id in enumerate(sorted_valid_ids)}
    
    # 3. Stream each shard directly to the output Parquet file (no full in-memory concat)
    print(colored("\n🧩 Restoring coordinates and streaming to output parquet...", "yellow"))
    parquet_writer = None
    total_rows = 0
    try:
        for f in sorted(worker_files):
            print(f"   Processing: {f.name}")
            df_chunk = pd.read_parquet(f)

            # Restore coordinates
            df_chunk['grid_lat'] = df_chunk['weather_node_id'].map(id_to_lat).astype('float32')
            df_chunk['grid_lon'] = df_chunk['weather_node_id'].map(id_to_lon).astype('float32')

            # Remap to gapless ID
            df_chunk['weather_node_id'] = df_chunk['weather_node_id'].map(old_id_to_new_id).astype('int32')

            # Convert to Arrow table and stream-write
            table = pa.Table.from_pandas(df_chunk, preserve_index=False)
            if parquet_writer is None:
                parquet_writer = pq.ParquetWriter(output_path, table.schema, compression='brotli')
            parquet_writer.write_table(table)

            total_rows += len(df_chunk)
            del df_chunk, table
    finally:
        if parquet_writer:
            parquet_writer.close()

    import os
    w_size = os.path.getsize(output_path) / (1024 * 1024)
    print(colored(f"✅ Success! Compiled all nodes into a memory-safe master set.", "green", attrs=['bold']))
    print(f"Master Raw Nodes: {output_path.name} ({w_size:.2f} MB)")
    print(f"Total Rows Written: {total_rows:,}")
    print(f"Total Unique Nodes Compiled: {len(sorted_valid_ids)}")
    
    # Optional cleanup of worker files
    for f in worker_files:
        try:
             os.remove(f)
        except Exception as e:
             pass

def main():
    parser = argparse.ArgumentParser(description="Distributed Spatial Weather Compiler")
    parser.add_argument("--city", required=True, help="City key (e.g., bengaluru)")
    
    args = parser.parse_args()
    compile_workers(args.city.lower())

if __name__ == "__main__":
    main()