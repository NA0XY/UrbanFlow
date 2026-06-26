import argparse
import sys
import os
import yaml
import h3
import geopandas as gpd
import pandas as pd
import rasterio
import numpy as np
from pathlib import Path
from termcolor import colored
from shapely.geometry import Point, LineString

# Import the environment-aware path manager
from config_utils import get_config_path, get_data_dir

# Setup paths
CONFIG_PATH = get_config_path()
DATA_DIR = get_data_dir()
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_PROCESSED_DIR = DATA_DIR / "processed"


def _bbox_cells(city_cfg: dict, resolution: int) -> list[str]:
    bbox = city_cfg.get("bbox", {})
    ring = [
        (bbox["north"], bbox["west"]),
        (bbox["north"], bbox["east"]),
        (bbox["south"], bbox["east"]),
        (bbox["south"], bbox["west"]),
    ]
    try:
        poly = h3.LatLngPoly(ring)
        cells = h3.polygon_to_cells(poly, resolution)
    except AttributeError:
        geojson = {
            "type": "Polygon",
            "coordinates": [[
                [bbox["west"], bbox["north"]],
                [bbox["east"], bbox["north"]],
                [bbox["east"], bbox["south"]],
                [bbox["west"], bbox["south"]],
                [bbox["west"], bbox["north"]],
            ]],
        }
        cells = h3.polyfill_geojson(geojson, resolution)
    return sorted(cells)


def _build_adjacency_graph(hex_ids: list[str]) -> tuple[tuple[np.ndarray, np.ndarray], dict[str, int]]:
    hex_to_idx = {hex_id: idx for idx, hex_id in enumerate(hex_ids)}
    src = []
    dst = []
    attr = []
    for hex_id in hex_ids:
        src_idx = hex_to_idx[hex_id]
        try:
            neighbors = h3.grid_disk(hex_id, 1)
        except AttributeError:
            neighbors = h3.k_ring(hex_id, 1)
        for neighbor in neighbors:
            if neighbor == hex_id or neighbor not in hex_to_idx:
                continue
            src.append(src_idx)
            dst.append(hex_to_idx[neighbor])
            attr.append([1.0])
    if not src:
        return (np.empty((2, 0), dtype=np.int64), np.empty((0, 1), dtype=np.float32)), hex_to_idx
    edge_index = np.vstack([np.asarray(src, dtype=np.int64), np.asarray(dst, dtype=np.int64)])
    edge_attr = np.asarray(attr, dtype=np.float32)
    return (edge_index, edge_attr), hex_to_idx


def build_dual_resolution_graph(city_cfg: dict):
    """
    Build a hierarchical H3 graph with macro, micro, and cross-resolution edges.
    """
    macro_hexes = _bbox_cells(city_cfg, resolution=7)
    micro_hexes = _bbox_cells(city_cfg, resolution=9)

    macro_graph, macro_lookup = _build_adjacency_graph(macro_hexes)
    micro_graph, micro_lookup = _build_adjacency_graph(micro_hexes)

    cross_src = []
    cross_dst = []
    cross_attr = []
    for macro_hex in macro_hexes:
        try:
            children = h3.cell_to_children(macro_hex, 9)
        except AttributeError:
            children = h3.h3_to_children(macro_hex, 9)
        for child in sorted(children):
            if child not in micro_lookup:
                continue
            cross_src.append(macro_lookup[macro_hex])
            cross_dst.append(micro_lookup[child])
            cross_attr.append([1.0])

    if cross_src:
        cross_edges = (
            np.vstack([
                np.asarray(cross_src, dtype=np.int64),
                np.asarray(cross_dst, dtype=np.int64),
            ]),
            np.asarray(cross_attr, dtype=np.float32),
        )
    else:
        cross_edges = (
            np.empty((2, 0), dtype=np.int64),
            np.empty((0, 1), dtype=np.float32),
        )

    return macro_graph, micro_graph, cross_edges


def load_config():
    """Load cities configuration."""
    with open(CONFIG_PATH, "r") as f:
        cfg = yaml.safe_load(f)
        return cfg.get("cities", cfg)


def build_surface_edges(city_key):
    """Build directed edges based on elevation data using Rasterio sampling,
    with hydro‑conditioning from OSM drainage edges.
    """
    
    # Paths
    hex_path = DATA_RAW_DIR / city_key / f"{city_key}_hex_grid.geojson"
    dem_path = DATA_RAW_DIR / city_key / "dem.tif"
    infra_edges_path = DATA_PROCESSED_DIR / city_key / f"{city_key}_infra_edges.parquet"
    output_dir = DATA_PROCESSED_DIR / city_key
    output_path = output_dir / f"{city_key}_surface_edges.parquet"

    if output_path.exists():
        print(colored(f"   ↪ {output_path.name} already exists (CACHED). Skipping.", "green"))
        return

    print(colored(f"Building surface edges for {city_key} (Rasterio Method) with hydro‑conditioning...", "cyan"))
    
    # 0. Check Validation - Files Exist
    if not hex_path.exists():
        print(colored(f"Error: Hex grid not found at {hex_path}", "red"))
        sys.exit(1)
        
    if not dem_path.exists():
        print(colored(f"Error: DEM file not found at {dem_path}", "red"))
        print(colored("Please place the DEM file (dem.tif) in the city's raw data folder.", "yellow"))
        sys.exit(1)

    # 1. Load Data
    print("Loading hex grid...")
    gdf = gpd.read_file(hex_path)
    
    print("Loading DEM...")
    try:
        raster = rasterio.open(dem_path)
    except Exception as e:
        print(colored(f"Error opening DEM file: {e}", "red"))
        sys.exit(1)

    # 2. CRS Validation & Alignment
    print(f"Hex CRS: {gdf.crs}")
    print(f"DEM CRS: {raster.crs}")
    
    if gdf.crs != raster.crs:
        print(colored("CRS Mismatch. Reprojecting Hex Grid to match DEM...", "yellow"))
        gdf = gdf.to_crs(raster.crs)
    
    # 3. Coverage Validation
    print("Verifying DEM coverage...")
    minx, miny, maxx, maxy = gdf.total_bounds
    dem_minx, dem_miny, dem_maxx, dem_maxy = raster.bounds
    
    tolerance = 1e-6
    if (minx < dem_minx - tolerance or 
        miny < dem_miny - tolerance or 
        maxx > dem_maxx + tolerance or 
        maxy > dem_maxy + tolerance):
        
        print(colored("CRITICAL ERROR: DEM does not cover the entire hex grid.", "red"))
        print(f"Hex Bounds: {minx:.4f}, {miny:.4f}, {maxx:.4f}, {maxy:.4f}")
        print(f"DEM Bounds: {dem_minx:.4f}, {dem_miny:.4f}, {dem_maxx:.4f}, {dem_maxy:.4f}")
        print(colored("Please download a larger DEM that covers the full city and bounding box.", "yellow"))
        sys.exit(1)
    
    print(colored("Coverage check passed.", "green"))

    # 4. Elevation Extraction (Rasterio Sample)
    print("Sampling elevation at hexagon centroids...")
    
    centroids = gdf.geometry.centroid
    coords = [(point.x, point.y) for point in centroids]
    
    try:
        sampled_values = raster.sample(coords)
        elevations = [val[0] for val in sampled_values]
    except Exception as e:
        print(colored(f"Error sampling elevation: {e}", "red"))
        sys.exit(1)
        
    gdf["elevation_m"] = elevations
    
    nodata = raster.nodata
    if nodata is not None:
        mask = gdf["elevation_m"] == nodata
        if mask.any():
            print(colored(f"Warning: {mask.sum()} hexagons have NoData value. Filling with 0.", "yellow"))
            gdf.loc[mask, "elevation_m"] = 0

    if gdf["elevation_m"].isnull().any():
        print(colored("Warning: NaN elevations found. Filling with 0.", "yellow"))
        gdf["elevation_m"] = gdf["elevation_m"].fillna(0)
         
    print(f"Elevation extracted. Range: {gdf['elevation_m'].min():.2f}m to {gdf['elevation_m'].max():.2f}m")
    
    # Save enriched GeoJSON with elevation
    print("Saving enriched Hex Grid (with elevation) to GeoJSON...")
    gdf.to_file(hex_path, driver="GeoJSON")

    # 5. Graph Edge Construction
    print("Constructing topography-based flow edges...")
    
    elevation_map = dict(zip(gdf["hex_id"], gdf["elevation_m"]))
    
    edges = []
    count_processed = 0
    
    for _, row in gdf.iterrows():
        source_hex = row["hex_id"]
        source_elev = row["elevation_m"]
        
        try:
            neighbors = h3.grid_disk(source_hex, 1)
        except AttributeError:
            neighbors = h3.k_ring(source_hex, 1)

        for target_hex in neighbors:
            if target_hex == source_hex:
                continue
            if target_hex not in elevation_map:
                continue
            
            target_elev = elevation_map[target_hex]
            elevation_diff = source_elev - target_elev
            slope = float(elevation_diff)  # proxy; can be refined later
            
            edges.append({
                "source": source_hex,
                "target": target_hex,
                "elevation_diff": elevation_diff,
                "slope": slope
            })
                
        count_processed += 1
        if count_processed % 2000 == 0:
            print(f"\rProcessed {count_processed} hexagons...", end="")
            
    print(f"\rProcessed {count_processed} hexagons. Generated {len(edges)} edges.")

    # 6. Hydro‑Conditioning: Override slopes using OSM drainage edges
    print("Applying hydro‑conditioning from OSM drainage edges...")
    if infra_edges_path.exists():
        infra_df = pd.read_parquet(infra_edges_path)
        if not infra_df.empty and {"source", "target"}.issubset(infra_df.columns):
            # Create a set of drainage edge pairs for fast lookup
            drain_pairs = set(zip(infra_df["source"], infra_df["target"]))
            # Also include reverse direction (drains are bidirectional in OSM)
            drain_pairs.update((t, s) for s, t in drain_pairs)
            
            # Override slope for edges that coincide with a drainage path
            conditioned = 0
            for edge in edges:
                pair = (edge["source"], edge["target"])
                if pair in drain_pairs:
                    # Force a small positive slope (downhill) even if DEM says otherwise
                    if edge["slope"] <= 0:
                        edge["slope"] = 0.01  # gentle downhill
                        edge["elevation_diff"] = 0.01
                        conditioned += 1
            print(colored(f"   Hydro‑conditioned {conditioned} edges using OSM drainage.", "green"))
        else:
            print(colored("   Infra edges file exists but has no valid source/target columns.", "yellow"))
    else:
        print(colored("   No infra edges file found; skipping hydro‑conditioning.", "yellow"))

    # 7. Save as Parquet
    print("Saving edges to Parquet...")
    
    edges_df = pd.DataFrame(edges)
    
    if edges_df.empty:
        print(colored("Warning: No edges generated! Grid might be perfectly flat.", "yellow"))
    else:
        os.makedirs(output_dir, exist_ok=True)
        edges_df.to_parquet(output_path, index=False)
        print(colored(f"Success! Saved edges to {output_path}", "green"))
    
    raster.close()


def main():
    parser = argparse.ArgumentParser(description="Build Surface Flow Edges from DEM with Hydro‑Conditioning.")
    parser.add_argument("--city", required=True, help="City key (e.g., bengaluru)")
    
    args = parser.parse_args()
    city_key = args.city.lower()
    
    cities_config = load_config()
    if city_key not in cities_config:
        print(f"Error: City '{city_key}' not defined in config.")
        sys.exit(1)
        
    build_surface_edges(city_key)


if __name__ == "__main__":
    main()
