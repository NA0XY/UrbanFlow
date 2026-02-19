import argparse
import os
import sys
import geopandas as gpd
import folium
from pathlib import Path

# Setup paths
BASE_DIR = Path(__file__).parent.parent
DATA_RAW_DIR = BASE_DIR / "data" / "raw"

def visualize_hex_grid(city_key):
    """Visualize H3 hex grid for the city using folium with masking support."""
    
    # 1. Load Data
    input_path = DATA_RAW_DIR / city_key / f"{city_key}_hex_grid.geojson"
    
    if not input_path.exists():
        print(f"Error: Hex grid file not found at {input_path}")
        print(f"Please run generate_hex_grid.py first.")
        sys.exit(1)
        
    print(f"Loading hex grid from {input_path}...")
    try:
        gdf = gpd.read_file(input_path)
    except Exception as e:
        print(f"Error loading GeoJSON: {e}")
        sys.exit(1)
        
    if gdf.empty:
        print("Error: GeoDataFrame is empty.")
        sys.exit(1)

    # 2. Initialize Map
    print("Initializing map...")
    # Calculate centroid
    try:
        # Geopandas 1.0+
        center = gdf.geometry.union_all().centroid
    except AttributeError:
        # Older versions
        center = gdf.geometry.unary_union.centroid
    map_center = [center.y, center.x] # Folium uses [lat, lon]
    
    m = folium.Map(location=map_center, zoom_start=11, tiles="CartoDB positron")
    
    # 3. Add Hexagons with Style Function
    print(f"Adding {len(gdf)} hexagons to map...")
    
    def style_function(feature):
        properties = feature.get('properties', {})
        is_core = properties.get('is_core', 1) # Default to 1 if not present
        
        if is_core == 1:
            return {
                'fillColor': '#3388ff',
                'color': '#3388ff',
                'weight': 1,
                'fillOpacity': 0.4
            }
        else:
            return {
                'fillColor': '#888888',
                'color': '#888888',
                'weight': 0.5,
                'fillOpacity': 0.0 # Invisible fill
            }

    folium.GeoJson(
        gdf,
        style_function=style_function,
        name="H3 Hex Grid"
    ).add_to(m)
    
    # Add layer control
    folium.LayerControl().add_to(m)
    
    # 4. Save Map
    output_path = DATA_RAW_DIR / city_key / f"{city_key}_hex_map.html"
    print(f"Saving map to {output_path}...")
    m.save(str(output_path))
    print("Done! Open the HTML file in your browser to view the grid with masking.")

def main():
    parser = argparse.ArgumentParser(description="Visualize H3 Hexagon Grid for a specific city.")
    parser.add_argument("--city", required=True, help="City key (e.g., bengaluru)")
    
    args = parser.parse_args()
    city_key = args.city.lower()
    
    visualize_hex_grid(city_key)

if __name__ == "__main__":
    main()
