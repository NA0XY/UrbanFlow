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
    
    # Read and merge
    dfs = []
    for f in sorted(worker_files):
        print(f"   Merging: {f.name}")
        dfs.append(pd.read_parquet(f))
        
    master_df = pd.concat(dfs, ignore_index=True)
    
    # Deduplicate nodes to handle edge-case overlaps
    print(colored("\n🧩 Restoring sequential node IDs across full merged dataset...", "yellow"))
    
    # Get unique coords
    unique_coords_df = master_df[['grid_lat', 'grid_lon']].drop_duplicates()
    unique_coords_df = unique_coords_df.reset_index(drop=True)
    # Assign global node IDs
    unique_coords_df['weather_node_id_new'] = unique_coords_df.index.astype(int)
    
    # Mapping back to the master set
    master_df = master_df.merge(unique_coords_df, on=['grid_lat', 'grid_lon'], how='left')
    master_df['weather_node_id'] = master_df['weather_node_id_new']
    master_df = master_df.drop(columns=['weather_node_id_new'])
    
    output_path = weather_dir / f"{city_key}_hourly_weather_nodes_raw.parquet"
    
    print(colored(f"\n💾 Saving Master Raw Parquet to disk...", "green"))
    master_df.to_parquet(output_path, engine='pyarrow', compression='brotli')
    
    import os
    w_size = os.path.getsize(output_path) / (1024 * 1024)
    print(colored(f"✅ Success! Compiled all nodes into a single master set.", "green", attrs=['bold']))
    print(f"Master Raw Nodes: {output_path.name} ({w_size:.2f} MB)")
    print(f"Total Unique Nodes Compiled: {len(unique_coords_df)}")
    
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
