import argparse
import sys
import os
import yaml
import rasterio
from rasterio.merge import merge
from pathlib import Path

# Important: This uses termcolor for logging consistency with the rest of the pipeline
from termcolor import colored

try:
    import pystac_client
    import planetary_computer
except ImportError:
    print(colored("Error: Missing 'pystac_client' or 'planetary_computer'.", "red"))
    print(colored("Please ensure they are installed (already available in the Colab notebook).", "yellow"))
    sys.exit(1)

# Import the environment-aware path manager
from config_utils import get_config_path, get_data_dir

CONFIG_PATH = get_config_path()
DATA_RAW_DIR = get_data_dir() / "raw"

def load_config():
    with open(CONFIG_PATH, "r") as f:
        cfg = yaml.safe_load(f)
        return cfg.get("cities", cfg)

def download_dem(city_key):
    """
    Downloads Copernicus 30m DEM tiles from Microsoft Planetary Computer 
    for the specified bounding box, merges them, and saves as dem.tif
    """
    cities_config = load_config()
    if city_key not in cities_config:
        sys.exit(colored(f"Error: '{city_key}' not defined in config.", "red"))

    city_cfg = cities_config[city_key]
    
    if "bbox" not in city_cfg:
        sys.exit(colored(f"Error: No bounding box (bbox) defined for {city_key} in configs/cities.yaml.", "red"))

    bbox = city_cfg["bbox"]
    north, south, east, west = bbox["north"], bbox["south"], bbox["east"], bbox["west"]
    
    output_dir = DATA_RAW_DIR / city_key
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "dem.tif"

    if out_path.exists():
        print(colored(f"   ↪ {out_path.name} already exists (CACHED). Skipping download.", "green"))
        return

    print(colored(f"Downloading Copernicus DEM (30m) for {city_key.upper()}...", "cyan"))
    
    # 1. Open Planetary Computer STAC Catalog
    try:
        catalog = pystac_client.Client.open(
            "https://planetarycomputer.microsoft.com/api/stac/v1",
            modifier=planetary_computer.sign_inplace,
        )
    except Exception as e:
        sys.exit(colored(f"Error connecting to Planetary Computer STAC: {e}", "red"))

    # 2. Search for the Copernicus 30m DEM
    print("   🛰️  Querying STAC catalog...")
    search = catalog.search(
        collections=["copernicus-dem-30"],
        # order is standard STAC/bbox: [minx, miny, maxx, maxy] -> [west, south, east, north]
        bbox=[west, south, east, north]
    )
    items = list(search.items())
    
    if not items:
        sys.exit(colored(f"Error: No DEM tiles found for the given bounding box in Planetary Computer.", "red"))

    print(colored(f"   ✔ Found {len(items)} DEM tiles. Merging...", "yellow"))
    
    # 3. Read and merge the tiles using Rasterio
    src_files_to_mosaic = []
    for item in items:
        # Get the URL of the actual data
        href = item.assets["data"].href
        
        try:
            src = rasterio.open(href)
            src_files_to_mosaic.append(src)
        except Exception as e:
            print(colored(f"   [!] Failed to open tile {item.id}: {e}", "yellow"))
            continue
            
    if not src_files_to_mosaic:
        sys.exit(colored("Error: Failed to open any DEM tiles.", "red"))
        
    try:
        mosaic, out_trans = merge(src_files_to_mosaic)
    except Exception as e:
        sys.exit(colored(f"Error merging tiles: {e}", "red"))

    # 4. Save to dem.tif
    out_meta = src_files_to_mosaic[0].meta.copy()
    out_meta.update({
        "driver": "GTiff",
        "height": mosaic.shape[1],
        "width": mosaic.shape[2],
        "transform": out_trans
    })

    print(colored(f"   💾 Saving combined DEM to {out_path}...", "cyan"))
    try:
        with rasterio.open(out_path, "w", **out_meta) as dest:
            dest.write(mosaic)
    except Exception as e:
        sys.exit(colored(f"Error saving {out_path}: {e}", "red"))

    # Close sources
    for src in src_files_to_mosaic:
        src.close()

    print(colored(f"✅ Successfully acquired DEM for {city_key.upper()}", "green", attrs=["bold"]))

def main():
    parser = argparse.ArgumentParser(description="Automate DEM downloading using Planetary Computer.")
    parser.add_argument("--city", required=True, help="City key (e.g., mumbai)")
    
    args = parser.parse_args()
    download_dem(args.city.lower())

if __name__ == "__main__":
    main()
