import argparse
import sys
import copy
from pathlib import Path
import pandas as pd
from termcolor import colored

# Import the environment-aware path manager
from config_utils import get_config_path, get_data_dir

# Setup paths
DATA_PROCESSED_DIR = get_data_dir() / "processed"

def compile_workers(city_key):
    print(colored(f"\n🌍 Init Distributed Weather Node Compiler: {city_key.upper()}", "cyan", attrs=['bold']))
    
    weather_dir = DATA_PROCESSED_DIR / city_key / "weather_high_res"
    if not weather_dir.exists():
         sys.exit(colored(f"Error: Weather directory '{weather_dir}' not found.", "red"))

    # Find all worker output files
    worker_files = list(weather_dir.glob(f"{city_key}_hourly_weather_nodes_worker_*.parquet"))
    
    if not worker_files:
        sys.exit(colored(f"Error: No worker output parquets found in {weather_dir}", "red"))
        
    print(colored(f"📥 Found {len(worker_files)} worker shards to compile...", "cyan"))
    
    # 1. First Pass: Identify all Unique Coordinates efficiently
    unique_coords_set = set()
    for f in sorted(worker_files):
        print(f"   Scanning Coords: {f.name}")
        # Need to read just the coords. Columns might vary so read full then extract
        df = pd.read_parquet(f, columns=['grid_lat', 'grid_lon']).drop_duplicates()
        for row in df.itertuples(index=False):
             unique_coords_set.add((row.grid_lat, row.grid_lon))
             
    # Sort for deterministic ID assignment
    unique_coords_list = sorted(list(unique_coords_set))
    # Create the Mapping Dictionary
    coord_to_id = {coord: idx for idx, coord in enumerate(unique_coords_list)}
    
    # 2. Second Pass: Read, Remap, and Append
    dfs = []
    print(colored("\n🧩 Restoring sequential node IDs across full dataset...", "yellow"))
    for f in sorted(worker_files):
        print(f"   Merging & Remapping: {f.name}")
        df_chunk = pd.read_parquet(f)
        
        # Vectorized mapping of the new IDs
        # Creating a temporary series of tuples to map
        coords_series = pd.Series(zip(df_chunk['grid_lat'], df_chunk['grid_lon']))
        df_chunk['weather_node_id'] = coords_series.map(coord_to_id).astype('int32')
        
        dfs.append(df_chunk)
        
    # Free up chunk variables before massive concat
    del df_chunk, coords_series
    
    # 3. Final Concat (Much safer now because no subsequent joins are needed)
    print(colored(f"\n💾 Concatenating Master DataFrame...", "yellow"))
    master_df = pd.concat(dfs, ignore_index=True)
    del dfs
    
    output_path = weather_dir / f"{city_key}_hourly_weather_nodes_raw.parquet"
    
    print(colored(f"💾 Saving Master Raw Parquet to disk...", "green"))
    master_df.to_parquet(output_path, engine='pyarrow', compression='brotli')
    
    import os
    w_size = os.path.getsize(output_path) / (1024 * 1024)
    print(colored(f"✅ Success! Compiled all nodes into a memory-safe master set.", "green", attrs=['bold']))
    print(f"Master Raw Nodes: {output_path.name} ({w_size:.2f} MB)")
    print(f"Total Unique Nodes Compiled: {len(unique_coords_list)}")
    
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
