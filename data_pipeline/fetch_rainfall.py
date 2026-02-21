import argparse
import yaml
import os
import sys
import time
from datetime import datetime
import pandas as pd
import numpy as np
import openmeteo_requests
import requests_cache
from retry_requests import retry
from pathlib import Path
from termcolor import colored

# Setup paths
BASE_DIR = Path(__file__).parent.parent
CONFIG_PATH = BASE_DIR / "configs" / "cities.yaml"
DATA_RAW_DIR = BASE_DIR / "data" / "raw"

def load_config():
    """Load cities configuration."""
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)["cities"]

def fetch_chunk(openmeteo, lat, lon, start_date_str, end_date_str):
    """Fetches a single chunk of data from Open-Meteo."""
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
        
        # Optimize memory: convert to float32 immediately
        hourly_precipitation = hourly.Variables(0).ValuesAsNumpy().astype(np.float32)
        hourly_soil_moisture = hourly.Variables(1).ValuesAsNumpy().astype(np.float32)
        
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
        
        return pd.DataFrame(data=hourly_data)
        
    except Exception as e:
        print(colored(f"\nError fetching chunk {start_date_str} to {end_date_str}: {e}", "red"))
        return None

def fetch_rainfall_climate_scale(city_key, start_date, end_date):
    """
    Fetch 21-year historical rainfall and soil moisture data (Climate-Scale).
    Uses 2-year chunking, retry mechanisms, and memory optimization (float32).
    """
    print(colored(f"\n🌍 Init Climate-Scale Fetcher: {city_key.upper()}", "cyan", attrs=['bold']))
    print(f"Target Period: {start_date} to {end_date}\n")
    
    # 1. Config & Centroid
    cities_config = load_config()
    if city_key not in cities_config:
        print(colored(f"Error: City '{city_key}' not found in configs.", "red"))
        sys.exit(1)
        
    bbox = cities_config[city_key]["bbox"]
    lat = (bbox["north"] + bbox["south"]) / 2
    lon = (bbox["east"] + bbox["west"]) / 2
    
    print(f"📍 Geographic Center: Lat {lat:.4f}, Lon {lon:.4f}")
    
    # 2. API Setup (Resilient)
    # Exponential backoff: 5 retries.
    cache_session = requests_cache.CachedSession('.cache', expire_after=-1)
    retry_session = retry(cache_session, retries=5, backoff_factor=1.0)
    openmeteo = openmeteo_requests.Client(session=retry_session)

    # 3. Automated Temporal Chunking (2-Year Intervals)
    start_dt = pd.to_datetime(start_date)
    end_dt = pd.to_datetime(end_date)
    
    date_chunks = pd.date_range(start=start_dt, end=end_dt, freq='2YS').tolist()
    
    # Handle end boundaries
    if len(date_chunks) == 0 or date_chunks[-1] < end_dt:
        date_chunks.append(end_dt)
        
    if date_chunks[0] > start_dt:
        date_chunks.insert(0, start_dt)
        
    all_data_frames = []
    total_chunks = len(date_chunks) - 1
    
    print(f"📦 Scheduled {total_chunks} Data Chunks...\n")

    # 4. Fetch Loop with Delay
    for i in range(total_chunks):
        c_start = date_chunks[i].strftime('%Y-%m-%d')
        
        if i == total_chunks - 1:
            c_end = date_chunks[i+1].strftime('%Y-%m-%d')
        else:
            c_end = (date_chunks[i+1] - pd.Timedelta(days=1)).strftime('%Y-%m-%d')

        print(f"   ➜ Fetching [{c_start} -> {c_end}]...", end=" ")
        
        # Wrapped in try-except for resilience (though fetch_chunk also has one)
        try:
            df_chunk = fetch_chunk(openmeteo, lat, lon, c_start, c_end)
            if df_chunk is not None:
                all_data_frames.append(df_chunk)
                print(colored(f"Done ({len(df_chunk)} records)", "green"))
            else:
                print(colored("FAILED (Skipping Chunk)", "red", attrs=['bold']))
        except Exception as e:
            print(colored(f"Critical Chunk Failure: {e}", "red", attrs=['bold']))
            
        # Respect Rate Limits
        time.sleep(1.0)

    if not all_data_frames:
        print(colored("\n🚨 Critical Error: All chunks failed. No data retrieved.", "red", attrs=['bold']))
        sys.exit(1)

    # 5. Merge & Schema validation
    print("\n🔗 Merging temporal chunks...")
    final_df = pd.concat(all_data_frames, ignore_index=True)
    
    final_df = final_df.sort_values(by="timestamp").drop_duplicates(subset=["timestamp"]).reset_index(drop=True)
    
    # 6. Save Optimized Storage (Parquet + Brotli)
    output_dir = DATA_RAW_DIR / city_key
    os.makedirs(output_dir, exist_ok=True)
    output_path = output_dir / f"{city_key}_rainfall.parquet"
    
    print(f"💾 Saving to disk (Brotli compression)...")
    final_df.to_parquet(output_path, engine='pyarrow', compression='brotli', index=False)
    
    # 7. Final Inventory Report
    file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
    min_date = final_df['timestamp'].min().strftime('%Y-%m-%d %H:00')
    max_date = final_df['timestamp'].max().strftime('%Y-%m-%d %H:00')
    rainy_hours = (final_df['precipitation_mm'] > 0).sum()
    
    print("\n" + "="*50)
    print(colored("📊 DATA INVENTORY REPORT", "cyan", attrs=['bold']))
    print("="*50)
    print(f"Location:       {city_key.capitalize()} ({lat:.4f}, {lon:.4f})")
    print(f"Time Range:     {min_date} to {max_date}")
    print(f"Total Records:  {len(final_df):,} hours (~{len(final_df)/8760:.1f} years)")
    print(f"Rainy Hours:    {rainy_hours:,} (Precip > 0)")
    print(f"Missing Values: {final_df.isnull().sum().sum()}")
    print(f"Output File:    {output_path.name}")
    print(f"File Size:      {file_size_mb:.2f} MB (Optimized Parquet)")
    print("="*50 + "\n")

def main():
    parser = argparse.ArgumentParser(description="Climate-Scale Bulk Rainfall Fetcher (21-Year)")
    parser.add_argument("--city", required=True, help="City key (e.g., bengaluru)")
    parser.add_argument("--start_date", default="2004-01-01", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end_date", default="2025-12-31", help="End date (YYYY-MM-DD)")
    
    args = parser.parse_args()
    
    fetch_rainfall_climate_scale(args.city.lower(), args.start_date, args.end_date)

if __name__ == "__main__":
    main()
