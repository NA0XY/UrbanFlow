
import os
import rasterio
from pathlib import Path

def debug_raster():
    # Attempt to find the file
    possible_paths = [
        Path("data/raw/bengaluru/worldpop_ind_2020.tif"),
        Path("data/raw/bengaluru/dem.tif"),
        Path("data/raw/worldpop_ind_2020.tif"),
    ]
    
    for p in possible_paths:
        exists = p.exists()
        size = p.stat().st_size if exists else 0
        print(f"Path: {p}, Exists: {exists}, Size: {size}")
        
        if exists:
            try:
                with rasterio.open(p) as src:
                    print(f"  Successfully opened {p}")
                    print(f"  CRS: {src.crs}")
                    print(f"  Bounds: {src.bounds}")
                    print(f"  Width: {src.width}, Height: {src.height}")
                    
                    # Try to sample a point
                    # For Bengaluru: ~12.9, 77.5
                    # Since we don't know the CRS, let's try (77.5, 12.9)
                    coords = [(77.5, 12.9)]
                    print(f"  Sampling at {coords}...")
                    samples = list(src.sample(coords))
                    print(f"  Sample value: {samples[0]}")
            except Exception as e:
                print(f"  Error with {p}: {e}")

if __name__ == "__main__":
    debug_raster()
