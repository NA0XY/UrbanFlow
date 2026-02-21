import argparse
import sys
import geopandas as gpd
import pandas as pd
import folium
from folium import plugins
from pathlib import Path
from termcolor import colored

# Setup paths
BASE_DIR = Path(__file__).parent.parent
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"

def inspect_vectors(city_key, sample_size=800):
    """
    Generates a high-resolution validation map for checking surface flow directionality.
    
    Args:
        city_key (str): City identifier (e.g., 'bengaluru').
        sample_size (int): Number of edges to sample (default: 800).
    """
    print(colored(f"Initializing Vector Inspector for {city_key}...", "cyan"))
    
    # Paths
    hex_path = DATA_RAW_DIR / city_key / f"{city_key}_hex_grid.geojson"
    edges_path = DATA_PROCESSED_DIR / city_key / f"{city_key}_surface_edges.parquet"
    output_html = DATA_RAW_DIR / city_key / "vector_validation.html"

    # Validation
    if not hex_path.exists():
        print(colored(f"Error: Hex grid not found at {hex_path}", "red"))
        sys.exit(1)
    if not edges_path.exists():
        print(colored(f"Error: Edges file not found at {edges_path}", "red"))
        sys.exit(1)
        
    # Load Data
    print("Loading Hex Grid...")
    gdf = gpd.read_file(hex_path)
    
    if "elevation_m" not in gdf.columns:
        print(colored("Error: 'elevation_m' column missing. Run build_surface_edges.py first.", "red"))
        sys.exit(1)

    print("Loading Edges...")
    edges_df = pd.read_parquet(edges_path)
    
    # Smart Sampling: Prioritize Steepest Slopes
    print(f"Smart Sampling: Selecting top {sample_size} edges by slope...")
    if len(edges_df) > sample_size:
        # Sort by slope (descending) and take top 50% of sample_size
        top_n = int(sample_size * 0.6)
        remainder = sample_size - top_n
        
        steepest = edges_df.nlargest(top_n, "slope")
        # Random sample from the rest to ensure coverage
        others = edges_df.drop(steepest.index).sample(n=remainder, random_state=42)
        
        sampled_edges = pd.concat([steepest, others])
    else:
        sampled_edges = edges_df

    # Initialize Map
    try:
        center = gdf.geometry.union_all().centroid # GeoPandas 1.0+
    except AttributeError:
        center = gdf.geometry.unary_union.centroid
        
    m = folium.Map(location=[center.y, center.x], zoom_start=13, tiles="CartoDB positron")

    # 1. Terrain Heatmap (Choropleth)
    print("Adding Terrain Heatmap...")
    folium.Choropleth(
        geo_data=gdf,
        name="Elevation Heatmap",
        data=gdf,
        columns=["hex_id", "elevation_m"],
        key_on="feature.properties.hex_id",
        fill_color="viridis",  # Darker = Lower, Brighter = Higher (generally)
        fill_opacity=0.7,
        line_opacity=0.1,
        legend_name="Elevation (meters)",
        highlight=True
    ).add_to(m)

    # 2. Interactive Hexagon Popups
    print("Adding Hexagon Popups...")
    folium.GeoJson(
        gdf,
        style_function=lambda x: {'fillColor': '#00000000', 'color': '#00000000'}, # Invisible, just for popups
        tooltip=folium.GeoJsonTooltip(
            fields=['hex_id', 'elevation_m', 'is_core'],
            aliases=['Hex ID:', 'Elevation (m):', 'Core Type:'],
            localize=True
        )
    ).add_to(m)

    # 3. Animated Flow Vectors (AntPath)
    print(colored("Generating AntPath Flow Vectors...", "yellow"))
    
    # Precompute centroids
    centroids = gdf.set_index("hex_id").geometry.centroid
    centroid_map = {idx: (pt.y, pt.x) for idx, pt in centroids.items()}
    
    lines = []
    
    for _, row in sampled_edges.iterrows():
        src = row["source"]
        dst = row["target"]
        slope = row["slope"]
        
        if src in centroid_map and dst in centroid_map:
            # Determine color based on slope intensity? 
            # ideally, steeper = faster/redder, but requirement says "AntPath"
            
            p1 = centroid_map[src]
            p2 = centroid_map[dst]
            
            # Add simple popup to the path? AntPath doesn't easily support popups per feature
            # So we draw a transparent polyline underneath for interaction if needed, 
            # OR just trust visual inspection. Requester asked for Popups on edges.
            
            # To add popups to edges, we need a PolyLine. 
            # AntPath is for animation. We can do both.
            
            # Invisible interactive line
            folium.PolyLine(
                locations=[p1, p2],
                weight=10,
                opacity=0,
                popup=f"Slope: {slope:.2f} m",
                tooltip=f"Slope: {slope:.2f} m"
            ).add_to(m)
            
            lines.append([p1, p2])

    plugins.AntPath(
        locations=lines,
        color="cyan",      # Bright cyan against dark viridis/heat map
        weight=2,
        opacity=1.0,
        delay=800,         # Speed of animation
        pulse_color="white",
        hardware_acceleration=True
    ).add_to(m)

    # Save
    print(f"Saving validation map to {output_html}...")
    m.save(output_html)
    print(colored(f"Success! Open {output_html} to validate flows.", "green"))

def main():
    parser = argparse.ArgumentParser(description="High-Resolution Vector Inspector")
    parser.add_argument("--city", required=True, help="City key (e.g., bengaluru)")
    parser.add_argument("--sample_size", type=int, default=800, help="Number of edges to validate")
    args = parser.parse_args()
    
    inspect_vectors(args.city.lower(), args.sample_size)

if __name__ == "__main__":
    main()
