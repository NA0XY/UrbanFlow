import argparse
import yaml
import os
import sys
import h3
import osmnx as ox
import geopandas as gpd
import time
from shapely.geometry import Polygon, mapping
from pathlib import Path

# Setup paths
BASE_DIR = Path(__file__).parent.parent
CONFIG_PATH = BASE_DIR / "configs" / "cities.yaml"
DATA_RAW_DIR = BASE_DIR / "data" / "raw"

def load_config():
    """Load cities configuration."""
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)["cities"]

def fetch_boundary(city_name):
    """Fetch city boundary from OSM."""
    print(f"Fetching boundary for: {city_name}...")
    try:
        gdf = ox.geocode_to_gdf(city_name)
        if gdf.empty:
            raise ValueError(f"No boundary found for {city_name}")
        return gdf.iloc[0].geometry
    except Exception as e:
        print(f"Error fetching boundary: {e}")
        sys.exit(1)

def generate_hex_grid(city_key, city_config):
    """Generate H3 hex grid for the city."""
    city_name = city_config["name"]
    resolution = city_config["h3_resolution"]
    
    # 1. Fetch Boundary
    boundary_poly = fetch_boundary(city_name)
    
    # 2. Convert to GeoJSON-like dict
    geo_json = mapping(boundary_poly)
    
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
        if boundary_poly.geom_type == 'MultiPolygon':
            print("Found MultiPolygon boundary, processing parts...")
            for part in boundary_poly.geoms:
                latlng_poly = to_latlng_poly(part)
                part_hexes = h3.polygon_to_cells(latlng_poly, resolution)
                hex_ids.update(part_hexes)
        else:
            # Single Polygon
            latlng_poly = to_latlng_poly(boundary_poly)
            hex_ids = h3.polygon_to_cells(latlng_poly, resolution)
            
    except AttributeError:
        # Fallback to v3 if LatLngPoly doesn't exist (unlikely given previous output)
        print("Fallback to v3 styling (using mapping)")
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
    
    # 6. Save to File
    output_dir = DATA_RAW_DIR / city_key
    os.makedirs(output_dir, exist_ok=True)
    output_path = output_dir / f"{city_key}_hex_grid.geojson"
    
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
