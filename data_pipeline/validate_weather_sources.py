import argparse
import requests
import pandas as pd
import numpy as np
import os
import sys
from datetime import timedelta
from termcolor import colored
import matplotlib.pyplot as plt

def get_nasa_power_data(lat, lon, start_date, end_date):
    """
    Fetches daily precipitation from NASA POWER (Prediction of Worldwide Energy Resources).
    NASA POWER returns data at 0.5 x 0.5 degree resolution (approx 50km).
    """
    print(colored(f"🛰️  Fetching NASA POWER Data for ({lat:.4f}, {lon:.4f})...", "cyan"))
    # Format dates as YYYYMMDD for NASA APICode
    sd = pd.to_datetime(start_date).strftime('%Y%m%d')
    ed = pd.to_datetime(end_date).strftime('%Y%m%d')
    
    url = "https://power.larc.nasa.gov/api/temporal/daily/point"
    params = {
        "parameters": "PRECTOTCORR", # Precipitation (Corrected)
        "community": "RE",           # Renewable Energy community (standard)
        "longitude": lon,
        "latitude": lat,
        "start": sd,
        "end": ed,
        "format": "JSON"
    }
    
    response = requests.get(url, params=params)
    if response.status_code != 200:
        print(colored(f"Error fetching NASA data: {response.text}", "red"))
        return None
        
    data = response.json()
    if 'properties' not in data or 'parameter' not in data['properties']:
        return None
        
    precip_dict = data['properties']['parameter']['PRECTOTCORR']
    
    # Convert to DataFrame
    df = pd.DataFrame(list(precip_dict.items()), columns=['date', 'nasa_precip_mm'])
    df['date'] = pd.to_datetime(df['date'], format='%Y%m%d')
    
    # NASA POWER uses -999 for missing data
    df.loc[df['nasa_precip_mm'] == -999.0, 'nasa_precip_mm'] = np.nan
    
    return df

def validate_weather(city_key, hex_id):
    """
    Performs empirical validation of Open-Meteo's extreme events against NASA POWER.
    Requires the full dataset to be processed first.
    """
    print(colored(f"\n🔍 Initializing Empirical Weather Validation against NASA POWER Data", "magenta", attrs=['bold']))
    
    # Needs to be implemented properly once we know where the local files are.
    # Because Colab creates the output, running this script requires the parquet 
    # files to be downloaded locally if running locally, or run strictly in Colab.
    print(colored("\n[!] Validation Note:", "yellow"))
    print("To validate the 21-year temporal curve, the massive `_hourly_spatial_weather.parquet`")
    print("must be present. Because Phase 2.6 targets Google Colab processing,")
    print("this script should be run *after* the distributed extraction is downloaded.")
    
    lat = 12.9716  # Bengaluru Center as an example
    lon = 77.5946
    
    # Let's test a known historic flood window in Bengaluru: September 2022
    start_date = "2022-09-01"
    end_date = "2022-09-15"
    
    nasa_df = get_nasa_power_data(lat, lon, start_date, end_date)
    
    if nasa_df is not None:
        print(colored(f"\n✅ NASA POWER Connection Successful!", "green", attrs=['bold']))
        print(f"Data retrieved for {start_date} to {end_date}:")
        print(nasa_df.head())
        print(colored("\n[Next Steps] Merge this DataFrame on the 'date' index against the aggregated Open-Meteo daily sums.", "cyan"))

def main():
    parser = argparse.ArgumentParser(description="Empirical Spatial Weather Validation Pipeline")
    parser.add_argument("--city", required=True, help="City key (e.g., bengaluru)")
    parser.add_argument("--hex_id", required=False, help="Specific H3 hex ID to validate")
    args = parser.parse_args()
    
    validate_weather(args.city.lower(), args.hex_id)

if __name__ == "__main__":
    main()
