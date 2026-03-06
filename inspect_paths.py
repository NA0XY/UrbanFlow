
import sys
import os
from pathlib import Path

# Add data_pipeline to sys.path
sys.path.append(os.path.join(os.getcwd(), 'data_pipeline'))

from config_utils import get_data_dir

data_dir = get_data_dir()
raw_dir = data_dir / "raw"
city_key = "bengaluru"
raster_path = raw_dir / city_key / "worldpop_ind_2020.tif"

print(f"Project Root: {os.getcwd()}")
print(f"Data Dir: {data_dir}")
print(f"Raw Dir: {raw_dir}")
print(f"Raster Path: {raster_path}")
print(f"Raster Path Absolute: {raster_path.absolute()}")
print(f"Exists: {raster_path.exists()}")

if raster_path.exists():
    print(f"Size: {raster_path.stat().st_size}")
