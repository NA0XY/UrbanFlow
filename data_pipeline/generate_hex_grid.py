import argparse
import yaml
import os
import sys
import h3
import osmnx as ox
import geopandas as gpd
import time
from shapely.geometry import Polygon, mapping, box
from pathlib import Path

# Import the environment-aware path manager
from config_utils import get_config_path, get_data_dir

# Setup paths
CONFIG_PATH = get_config_path()
DATA_RAW_DIR = get_data_dir() / "raw"

def load_config():
    """Load cities configuration."""
    with open(CONFIG_PATH, "r") as f:
        cfg = yaml.safe_load(f)
        return cfg.get("cities", cfg)

def fetch_boundary(city_name):
    """Fetch city boundary from OSM."""
    print(f"Fetching boundary for: {city_name}...")
    try:
        gdf = ox.geocode_to_gdf(city_name)
        if gdf.empty:
            raise ValueError(f"No boundary found for {city_name}")
        return gdf
    except Exception as e:
        print(f"Error fetching boundary: {e}")
        sys.exit(1)

def generate_hex_grid(city_key, city_config):
    """Generate H3 hex grid for the city with 'is_core' masking."""
    city_name = city_config["name"]
    resolution = city_config["h3_resolution"]
    
    # 1. Determine Grid Boundary (BBox vs OSM)
    if "bbox" in city_config:
        print(f"Using Bounding Box for {city_name} from config...")
        bbox = city_config["bbox"]
        # shapely.geometry.box(minx, miny, maxx, maxy) -> (west, south, east, north)
        grid_boundary_poly = box(bbox["west"], bbox["south"], bbox["east"], bbox["north"])
    else:
        # Fallback to OSM
        boundary_gdf = fetch_boundary(city_name)
        grid_boundary_poly = boundary_gdf.iloc[0].geometry
    
    # 2. Fetch Core Boundary for Masking
    print(f"Fetching core city boundary for masking: {city_name}...")
    core_gdf = fetch_boundary(city_name)
    # Buffer by 0.04 degrees (~4-5km) to capture suburbs
    core_poly = core_gdf.iloc[0].geometry.buffer(0.04)

    # 3. Generate H3 Hexagons
    print(f"Generating H3 hexagons at resolution {resolution}...")
    
    start_time = time.time()
    
    def to_latlng_poly(poly_geom):
        """Convert Shapely Polygon to h3.LatLngPoly (swapping coords)."""
        # Exterior
        outer = [(lat, lon) for lon, lat in poly_geom.exterior.coords]
        # Interiors
        holes = []
        for interior in poly_geom.interiors:
            holes.append([(lat, lon) for lon, lat in interior.coords])
        
        return h3.LatLngPoly(outer, *holes)

    hex_ids = set()
    
    try:
        # Check if MultiPolygon
        if grid_boundary_poly.geom_type == 'MultiPolygon':
            print("Found MultiPolygon boundary, processing parts...")
            for part in grid_boundary_poly.geoms:
                latlng_poly = to_latlng_poly(part)
                part_hexes = h3.polygon_to_cells(latlng_poly, resolution)
                hex_ids.update(part_hexes)
        else:
            # Single Polygon
            latlng_poly = to_latlng_poly(grid_boundary_poly)
            hex_ids = h3.polygon_to_cells(latlng_poly, resolution)
            
    except AttributeError:
        # Fallback to v3 styling (using mapping)
        print("Fallback to v3 styling (using mapping)")
        geo_json = mapping(grid_boundary_poly)
        hex_ids = h3.polyfill(geo_json, resolution, geo_json_conformant=True)
        
    except Exception as e:
        print(f"H3 Generation Failed: {e}")
        sys.exit(1)

    print(f"Generated {len(hex_ids)} hexagons in {time.time() - start_time:.2f}s.")
    
    # 4. Reconstruct Geometry
    hex_polys = []
    valid_hex_ids = []
    
    print("Reconstructing hexagon geometries...")
    for hid in hex_ids:
        try:
            # Handle API differences for boundary generation
            try:
                # v4 API: cell_to_boundary returns (lat, lon) tuples
                boundary_coords = h3.cell_to_boundary(hid)
                # Swap to (lon, lat) for Shapely/GeoJSON
                boundary_coords = [(lon, lat) for lat, lon in boundary_coords]
            except AttributeError:
                # v3 API: h3_to_geo_boundary(geo_json=True) returns (lon, lat)
                boundary_coords = h3.h3_to_geo_boundary(hid, geo_json=True)
            
            # Create Polygon from coordinates
            poly = Polygon(boundary_coords)
            hex_polys.append(poly)
            valid_hex_ids.append(hid)
        except Exception as e:
            print(f"Skipping hex {hid}: {e}")
            continue
            
    # 5. Create GeoDataFrame
    gdf_hex = gpd.GeoDataFrame(
        {"hex_id": valid_hex_ids, "geometry": hex_polys},
        crs="EPSG:4326"
    )
    
    # 6. Compute Masking
    print("Computing 'is_core' mask...")
    # Check intersection with buffered core polygon
    # Note: intersecting 15k hexagons with a complex polygon might take a moment.
    # Using spatial index is automatic in recent GeoPandas for sjoin/intersects if not bulk
    
    # Vectorized check
    gdf_hex['is_core'] = gdf_hex.intersects(core_poly).astype(int)
    
    core_count = gdf_hex['is_core'].sum()
    print(f"Identified {core_count} core hexagons out of {len(gdf_hex)}.")
    
    # 7. Save to File
    output_dir = DATA_RAW_DIR / city_key
    os.makedirs(output_dir, exist_ok=True)
    output_path = output_dir / f"{city_key}_hex_grid.geojson"

    if output_path.exists():
        print(f"   ↪ {output_path.name} already exists (CACHED). Skipping generation.")
        return

    print(f"Saving to {output_path}...")
    gdf_hex.to_file(output_path, driver="GeoJSON")
    print("Done!")

def main():
    parser = argparse.ArgumentParser(description="Generate H3 Hexagon Grid for a specific city.")
    parser.add_argument("--city", required=True, help="City key from configs/cities.yaml (e.g., bengaluru)")
    
    args = parser.parse_args()
    city_key = args.city.lower()
    
    # Load Config
    cities_config = load_config()
    
    if city_key not in cities_config:
        print(f"Error: City '{city_key}' not found in configs/cities.yaml")
        print(f"Available cities: {', '.join(cities_config.keys())}")
        sys.exit(1)
        
    generate_hex_grid(city_key, cities_config[city_key])

if __name__ == "__main__":
    main()
