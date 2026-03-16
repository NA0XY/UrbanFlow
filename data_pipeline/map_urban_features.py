import argparse
import sys
import yaml
import os
import geopandas as gpd
import pandas as pd
import numpy as np
import osmnx as ox
from pathlib import Path
from shapely.geometry import Point
from termcolor import colored
import time
import threading

# Import the environment-aware path manager
from config_utils import get_config_path, get_data_dir

# Setup absolute paths
CONFIG_PATH = get_config_path()
DATA_DIR = get_data_dir()
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_PROCESSED_DIR = DATA_DIR / "processed"

# OSMnx settings for Heavy Compute
ox.settings.use_cache = True
ox.settings.log_console = False
ox.settings.max_query_area_size = 250000000000 # 250 Billion sq meters to completely suppress subdivision warnings
ox.settings.timeout = 600                      # Prevent API timeouts

def fetch_features_with_progress(bbox_tuple, tags, label):
    """
    Subdivides the bounding box into a 10x10 grid (100 sub-queries) and fetches OSM 
    features with a progress bar. A finer grid drastically reduces the payload per
    request, circumventing Overpass API RAM limits and silent subdivision hangs.
    """
    north, south, east, west = bbox_tuple
    n_splits = 10
    lats = np.linspace(south, north, n_splits + 1)
    lons = np.linspace(west, east, n_splits + 1)
    
    sub_bboxes = []
    for i in range(len(lats) - 1):
        for j in range(len(lons) - 1):
            # OSMnx 2.0+ uses (left, bottom, right, top) -> (west, south, east, north)
            # This fixes the massive area bug caused by passing North/South to Left/Right
            sub_box = (lons[j], lats[i], lons[j+1], lats[i+1])
            sub_bboxes.append(sub_box)
            
    gdfs = []
    total_boxes = len(sub_bboxes)
    print(colored(f"     {label} - Initiating {total_boxes} spatial chunks...", "cyan"))
    sys.stdout.flush()
    
    # We drop tqdm because Colab's subprocess.Popen readline() blocks on carriage returns (\r)
    # causing the output to appear frozen for 10 minutes. Explicit prints stream correctly.
    for i, sub_box in enumerate(sub_bboxes):
        if (i + 1) % 10 == 0 or i == 0:
            print(colored(f"     -> Progress: {i+1}/{total_boxes} chunks completed.", "cyan"))
            sys.stdout.flush()
            
        # Background heartbeat for Colab Activity Tracking
        stop_heartbeat = False
        def heartbeat():
            elapsed = 0
            while not stop_heartbeat:
                time.sleep(1)
                elapsed += 1
                if elapsed > 0 and elapsed % 30 == 0 and not stop_heartbeat:
                    print(colored(f"        ... still extracting chunk {i+1} ({elapsed}s elapsed) ...", "cyan"))
                    sys.stdout.flush()
                    
        t = threading.Thread(target=heartbeat)
        t.start()
            
        try:
            gdf = ox.features_from_bbox(bbox=sub_box, tags=tags)
            if not gdf.empty:
                gdfs.append(gdf)
        except Exception:
            pass # Ignore empty or failed sub-queries
        finally:
            stop_heartbeat = True
            t.join()
            
    if not gdfs:
        return gpd.GeoDataFrame()
        
    merged = pd.concat(gdfs)
    # Drop duplicate features that cross subdivision boundaries MultiIndex: ['element_type', 'osmid']
    merged = merged[~merged.index.duplicated(keep='first')]
    return merged

def load_config():
    """Load cities configuration."""
    with open(CONFIG_PATH, "r") as f:
        cfg = yaml.safe_load(f)
        return cfg.get("cities", cfg)

def get_h3_for_point(point, hex_gdf):
    """
    Finds the H3 hex_id that a given Point falls into.
    For performance, uses a spatial join.
    """
    # Create a temporary GeoDataFrame for the point
    point_gdf = gpd.GeoDataFrame(geometry=[point], crs=hex_gdf.crs)
    # Perform spatial join
    joined = gpd.sjoin(point_gdf, hex_gdf, how="inner", predicate="within")
    
    if not joined.empty:
        return joined.iloc[0]["hex_id"]
    return None

def process_land_use(city_key, hex_gdf, bbox):
    """
    Fetches land use data to calculate imperviousness and identify sinks (water).
    Returns the enriched GeoDataFrame.
    """
    print(colored("   ➜ Fetching OSM Land Use & Water features...", "yellow"))
    
    # Define tags for land use and water
    tags_impervious = {'building': True, 'landuse': ['commercial', 'industrial', 'residential', 'retail', 'highway']}
    tags_pervious = {'landuse': ['forest', 'grass', 'meadow', 'recreation_ground', 'village_green'], 'leisure': ['park', 'garden', 'pitch']}
    tags_water = {'natural': ['water', 'wetland'], 'waterway': ['riverbank', 'dock']}
    
    # Configure bbox tuple for osmnx (North, South, East, West)
    bbox_tuple = (bbox['north'], bbox['south'], bbox['east'], bbox['west'])
    
    # Initialize columns
    hex_gdf['impervious_score'] = 0.5  # Default mixed
    hex_gdf['is_sink'] = 0             # Default no
    
    # 1. Process Impervious (High runoff) - Score 0.9
    try:
        impervious_features = fetch_features_with_progress(bbox_tuple, tags_impervious, "Fetching Impervious")
        if not impervious_features.empty:
            # Ensure CRS matches
            if impervious_features.crs != hex_gdf.crs:
                impervious_features = impervious_features.to_crs(hex_gdf.crs)
            
            # Find hexagons intersecting high impervious areas
            joined_imp = gpd.sjoin(hex_gdf, impervious_features[['geometry']], how='inner', predicate='intersects')
            imp_hex_ids = joined_imp.index.unique() # Index is original integer index if reset, or hex_id if set
            # To be safe, use the column if index isn't hex_id
            if 'hex_id' in joined_imp.columns:
                 imp_hex_ids = joined_imp['hex_id'].unique()
                 hex_gdf.loc[hex_gdf['hex_id'].isin(imp_hex_ids), 'impervious_score'] = 0.9
    except Exception as e:
        print(colored(f"     [Warning] Could not fetch impervious features: {e}", "yellow"))

    # 2. Process Pervious (High absorption) - Score 0.2
    try:
        pervious_features = fetch_features_with_progress(bbox_tuple, tags_pervious, "Fetching Pervious")
        if not pervious_features.empty:
            if pervious_features.crs != hex_gdf.crs:
                pervious_features = pervious_features.to_crs(hex_gdf.crs)
                
            joined_perv = gpd.sjoin(hex_gdf, pervious_features[['geometry']], how='inner', predicate='intersects')
            if 'hex_id' in joined_perv.columns:
                 perv_hex_ids = joined_perv['hex_id'].unique()
                 # Overwrite or average? Pervious parks usually act as sinks/absorption areas.
                 # Let's overwrite for simplicity if a major park exists in the hex.
                 hex_gdf.loc[hex_gdf['hex_id'].isin(perv_hex_ids), 'impervious_score'] = 0.2
    except Exception as e:
        print(colored(f"     [Warning] Could not fetch pervious features: {e}", "yellow"))
        
    # 3. Process Sinks (Water bodies)
    try:
        water_features = fetch_features_with_progress(bbox_tuple, tags_water, "Fetching Water Bodies")
        if not water_features.empty:
             if water_features.crs != hex_gdf.crs:
                 water_features = water_features.to_crs(hex_gdf.crs)
                 
             joined_water = gpd.sjoin(hex_gdf, water_features[['geometry']], how='inner', predicate='intersects')
             if 'hex_id' in joined_water.columns:
                 water_hex_ids = joined_water['hex_id'].unique()
                 hex_gdf.loc[hex_gdf['hex_id'].isin(water_hex_ids), 'is_sink'] = 1
                 # Water bodies don't generate surface runoff in the same way, but for modeling,
                 # it acts as a sink. We leave impervious_score as is or set to 0.
    except Exception as e:
         print(colored(f"     [Warning] Could not fetch water features: {e}", "yellow"))

    print(colored(f"     ✔ Enriched Nodes: Impervious Score & Sinks mapped.", "green"))
    return hex_gdf

def process_infrastructure_edges(city_key, hex_gdf, bbox):
    """
    Fetches drainage networks to create high-velocity shortcut edges.
    Returns a DataFrame of edges.
    """
    print(colored("   ➜ Fetching OSM Drainage Infrastructure (Edges)...", "yellow"))
    
    tags_drainage = {'waterway': ['drain', 'ditch', 'canal'], 'man_made': 'pipeline'}
    bbox_tuple = (bbox['north'], bbox['south'], bbox['east'], bbox['west'])
    
    infra_edges = []
    
    try:
        drainage = fetch_features_with_progress(bbox_tuple, tags_drainage, "Fetching Drainage")
        
        if not drainage.empty:
            # Filter for LineStrings/MultiLineStrings
            lines = drainage[drainage.geometry.type.isin(['LineString', 'MultiLineString'])]
            
            if lines.crs != hex_gdf.crs:
                lines = lines.to_crs(hex_gdf.crs)
            
            print(f"     Processing {len(lines)} drainage segments...")
            
            for _, row in lines.iterrows():
                geom = row.geometry
                # Simplify to start and end point of the linestring
                if geom.geom_type == 'LineString':
                    start_pt = Point(geom.coords[0])
                    end_pt = Point(geom.coords[-1])
                elif geom.geom_type == 'MultiLineString':
                    # Take first point of first line, last point of last line
                    start_pt = Point(geom.geoms[0].coords[0])
                    end_pt = Point(geom.geoms[-1].coords[-1])
                else:
                    continue
                
                # Find corresponding Hex IDs
                source_hex = get_h3_for_point(start_pt, hex_gdf)
                target_hex = get_h3_for_point(end_pt, hex_gdf)
                
                if source_hex and target_hex and source_hex != target_hex:
                    infra_edges.append({
                        "source": source_hex,
                        "target": target_hex,
                        "edge_type": "drainage",
                        "velocity_multiplier": 2.0  # Pipes/drains move water faster than surface
                    })
                    
        print(colored(f"     ✔ Generated {len(infra_edges)} Infrastructure Edges.", "green"))
    except Exception as e:
        print(colored(f"     [Warning] Could not fetch drainage features: {e}", "yellow"))
        
    return pd.DataFrame(infra_edges)

def map_urban_features(city_key):
    """Main orchestration function."""
    print(colored(f"\n🏗️  Mapping Urban Infrastructure & Land Use: {city_key.upper()}", "cyan", attrs=['bold']))
    
    # 1. Config & Paths
    cities_config = load_config()
    if city_key not in cities_config:
        print(colored(f"Error: City '{city_key}' not found.", "red"))
        sys.exit(1)
        
    bbox = cities_config[city_key]["bbox"]
    hex_path = DATA_RAW_DIR / city_key / f"{city_key}_hex_grid.geojson"
    infra_edges_path = DATA_PROCESSED_DIR / city_key / f"{city_key}_infra_edges.parquet"

    # 1.5 Cache Check
    if infra_edges_path.exists():
        print(colored(f"   ↪ {infra_edges_path.name} already exists (CACHED). Skipping.", "green"))
        return

    if not hex_path.exists():
        print(colored(f"Error: Hex grid not found. Run generate_hex_grid.py first.", "red"))
        sys.exit(1)
        
    # 2. Load Hex Grid
    print(f"   ➜ Loading Hex Grid form {hex_path.name}...")
    hex_gdf = gpd.read_file(hex_path)
    
    # 3. Process Node Features (Imperviousness, Sinks)
    enriched_hex_gdf = process_land_use(city_key, hex_gdf, bbox)
    
    # Save enriched Hex Grid
    print(f"   💾 Overwriting enriched Hex Grid to GeoJSON...")
    enriched_hex_gdf.to_file(hex_path, driver="GeoJSON")
    
    # 4. Process Edges (Infrastructure shortcuts)
    infra_edges_df = process_infrastructure_edges(city_key, enriched_hex_gdf, bbox)
    
    if not infra_edges_df.empty:
        # Check for duplicates
        infra_edges_df = infra_edges_df.drop_duplicates(subset=["source", "target"])
        
        # Ensure directory exists just in case
        os.makedirs(infra_edges_path.parent, exist_ok=True)
        
        print(f"   💾 Saving Infrastructure Edges to {infra_edges_path.name}...")
        infra_edges_df.to_parquet(infra_edges_path, index=False)
    else:
        print(colored(f"   ℹ️  No valid infrastructure edges found mapping between distinct hexagons.", "cyan"))

    print(colored("\n✅ Phase 2.5: Urban Feature Mapping Complete.", "green", attrs=['bold']))

def main():
    parser = argparse.ArgumentParser(description="Map Urban Infrastructure & Land Use from OSM")
    parser.add_argument("--city", required=True, help="City key (e.g., bengaluru)")
    args = parser.parse_args()
    
    map_urban_features(args.city.lower())

if __name__ == "__main__":
    main()
