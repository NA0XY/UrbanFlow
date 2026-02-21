import argparse
import os
import sys
import geopandas as gpd
import pandas as pd
import folium
import numpy as np
from folium import plugins
from pathlib import Path
from termcolor import colored

# Setup paths
BASE_DIR = Path(__file__).parent.parent
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"

def visualize_graph(city_key, sample_size=1000):
    """Visualize the Directed Acyclic Graph (DAG) of surface flow.

    Args:
        city_key (str): City identifier (e.g., 'bengaluru').
        sample_size (int): Number of edges to sample for visualization.
    """
    print(colored(f"Visualizing Surface Flow Graph for {city_key}...", "cyan"))
    
    # Paths
    hex_path = DATA_RAW_DIR / city_key / f"{city_key}_hex_grid.geojson"
    edges_path = DATA_PROCESSED_DIR / city_key / f"{city_key}_surface_edges.parquet"
    output_html = DATA_RAW_DIR / city_key / f"{city_key}_graph_inspection.html"
    
    # 1. Validation
    if not hex_path.exists():
        print(colored(f"Error: Hex grid not found at {hex_path}", "red"))
        sys.exit(1)
    if not edges_path.exists():
        print(colored(f"Error: Edges file not found at {edges_path}", "red"))
        sys.exit(1)
        
    # 2. Load Data
    print("Loading Hex Grid...")
    gdf = gpd.read_file(hex_path)
    
    # Check for elevation column
    if "elevation_m" not in gdf.columns:
        print(colored("Error: 'elevation_m' column missing in GeoJSON.", "red"))
        print(colored("Please re-run 'data_pipeline/build_surface_edges.py' to generate elevation data.", "yellow"))
        sys.exit(1)
        
    print(f"Loaded {len(gdf)} hexagons.")
    
    print("Loading Edges...")
    edges_df = pd.read_parquet(edges_path)
    print(f"Loaded {len(edges_df)} edges.")
    
    # 3. Initialize Map at City Center
    # Calculate bounds/center
    try:
        # Geopandas 1.0+
        center = gdf.geometry.union_all().centroid
    except AttributeError:
        # Older versions
        center = gdf.geometry.unary_union.centroid
        
    m = folium.Map(location=[center.y, center.x], zoom_start=12, tiles="CartoDB positron")
    
    # 4. Elevation Choropleth
    print("Adding Elevation Choropleth Layer...")
    folium.Choropleth(
        geo_data=gdf,
        name="Elevation",
        data=gdf,
        columns=["hex_id", "elevation_m"],
        key_on="feature.properties.hex_id",
        fill_color="YlOrRd",
        fill_opacity=0.6,
        line_opacity=0.1,
        legend_name="Elevation (meters)"
    ).add_to(m)
    
    # 5. Visualize Edges (Flow Vectors)
    print(f"Sampling {sample_size} edges for visualization...")
    
    if len(edges_df) > sample_size:
        sampled_edges = edges_df.sample(n=sample_size, random_state=42)
    else:
        sampled_edges = edges_df
        
    # Build geometry lookup for speed
    # hex_id -> Point(x,y)
    centroids = gdf.set_index("hex_id").geometry.centroid
    centroid_map = {idx: (pt.y, pt.x) for idx, pt in centroids.items()} # Lat, Lon
    
    print("Drawing flow vectors...")
    lines = []
    
    for _, row in sampled_edges.iterrows():
        src_id = row["source"]
        dst_id = row["target"]
        
        if src_id in centroid_map and dst_id in centroid_map:
            src_coords = centroid_map[src_id]
            dst_coords = centroid_map[dst_id]
            
            # Create a directed line (AntPath or just a list of coords)
            lines.append([src_coords, dst_coords])
            
    # Add AntPath for animation/directionality
    plugins.AntPath(
        locations=lines,
        color="#3388ff", # Blue water flow
        weight=2,
        opacity=0.8,
        delay=1000,
        pulse_color="#ffffff"
    ).add_to(m)
    
    # 6. Save Map
    print(f"Saving map to {output_html}...")
    m.save(output_html)
    print(colored(f"Success! Open the map to inspect flow directions: {output_html}", "green"))

def main():
    parser = argparse.ArgumentParser(description="Visualize UrbanFlow Connectivity Graph")
    parser.add_argument("--city", required=True, help="City key (e.g., bengaluru)")
    parser.add_argument("--sample", type=int, default=1000, help="Number of edges to sample")
    args = parser.parse_args()
    
    visualize_graph(args.city.lower(), args.sample)

if __name__ == "__main__":
    main()
