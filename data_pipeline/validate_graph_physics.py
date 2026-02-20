import argparse
import sys
import logging
import geopandas as gpd
import pandas as pd
from pathlib import Path
from termcolor import colored

# Setup Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

# Setup paths
BASE_DIR = Path(__file__).parent.parent
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"

def validate_graph(city_key):
    """
    Audits the Surface Flow Graph for physical and structural integrity.
    
    Checks:
    1. Gravity Law: Source Elevation > Target Elevation.
    2. Sinks: Identification of dead-end nodes.
    3. Orphans: Edges referencing non-existent nodes.
    4. Schema: Duplicates and non-positive drops.
    """
    print(colored(f"\n🚀 Starting Graph Physics Audit for {city_key.upper()}...\n", "cyan", attrs=['bold']))
    
    # Paths
    hex_path = DATA_RAW_DIR / city_key / f"{city_key}_hex_grid.geojson"
    edges_path = DATA_PROCESSED_DIR / city_key / f"{city_key}_surface_edges.parquet"
    
    # 0. File Existence
    if not hex_path.exists():
        logger.error(colored(f"❌ Critical: Hex grid not found at {hex_path}", "red"))
        sys.exit(1)
    if not edges_path.exists():
        logger.error(colored(f"❌ Critical: Edges file not found at {edges_path}", "red"))
        sys.exit(1)
        
    # 1. Load Data
    logger.info("loading data...")
    gdf = gpd.read_file(hex_path)
    edges_df = pd.read_parquet(edges_path)
    
    logger.info(f"Loaded {len(gdf)} hexagons.")
    logger.info(f"Loaded {len(edges_df)} edges.")
    
    if "elevation_m" not in gdf.columns:
        logger.error(colored("❌ Validation Failed: 'elevation_m' missing in Hex GeoJSON.", "red"))
        sys.exit(1)
        
    # Create lookup for fast validation
    hex_elevation = dict(zip(gdf["hex_id"], gdf["elevation_m"]))
    valid_hex_ids = set(gdf["hex_id"])
    
    violations = 0
    
    # ---------------------------------------------------------
    # Test 1: Gravity Law (Source > Target)
    # ---------------------------------------------------------
    logger.info(colored("\n[1/4] Checking Gravity Law (Physics)...", "yellow"))
    
    # Vectorized check
    # Map elevations to edges
    edges_df["src_elev"] = edges_df["source"].map(hex_elevation)
    edges_df["dst_elev"] = edges_df["target"].map(hex_elevation)
    
    # Check for NaNs (Missing nodes) implies Test 3 failure, but check here too
    if edges_df["src_elev"].isnull().any() or edges_df["dst_elev"].isnull().any():
        logger.warning(colored("⚠️  Warning: Some edges connect to missing hexagons (Orphans).", "yellow"))
    
    # strict inequality: src > dst
    gravity_mask = edges_df["src_elev"] > edges_df["dst_elev"]
    gravity_violations = (~gravity_mask).sum()
    
    if gravity_violations > 0:
        logger.error(colored(f"❌ FAILED: {gravity_violations} edges violate gravity (Water flowing uphill).", "red"))
        bad_edges = edges_df[~gravity_mask]
        print(bad_edges[["source", "target", "src_elev", "dst_elev"]].head())
        violations += 1
    else:
        logger.info(colored("✅ PASSED: All edges flow downhill.", "green"))

    # ---------------------------------------------------------
    # Test 2: Dead-End (Sink) Analysis
    # ---------------------------------------------------------
    logger.info(colored("\n[2/4] Analyzing Sinks (Dead-Ends)...", "yellow"))
    
    # Nodes with incoming edges
    targets = set(edges_df["target"].unique())
    # Nodes with outgoing edges
    sources = set(edges_df["source"].unique())
    
    # Sinks = Nodes in Targets but NOT in Sources
    # (Water flows in, but never flows out)
    # Note: Valid sinks are usually at the boundaries or local minima (lakes).
    # But strictly speaking, every node inside graph should flow somewhere unless it's a sink.
    
    # Better definition: Nodes present in the graph (as source or target) that have 0 Outdegree.
    active_nodes = sources.union(targets)
    true_sinks = active_nodes - sources
    
    sink_count = len(true_sinks)
    logger.info(f"ℹ️  Found {sink_count} Sinks (Local Minima/Pits).")
    
    # This isn't a "Failure" condition for the code, but important for Hydrology.
    # If sink_count is very high (e.g. > 50%), graph might be fragmented.
    pct_sinks = (sink_count / len(active_nodes)) * 100
    logger.info(f"   ({pct_sinks:.2f}% of active nodes are sinks)")

    # ---------------------------------------------------------
    # Test 3: Spatial Consistency (Orphans)
    # ---------------------------------------------------------
    logger.info(colored("\n[3/4] Checking Spatial Consistency...", "yellow"))
    
    # All edge nodes must exist in gdf
    edge_nodes = set(edges_df["source"]).union(set(edges_df["target"]))
    orphans = edge_nodes - valid_hex_ids
    
    if len(orphans) > 0:
        logger.error(colored(f"❌ FAILED: Found {len(orphans)} orphan nodes in edges file.", "red"))
        violations += 1
    else:
        logger.info(colored("✅ PASSED: All graph nodes exist in spatial grid.", "green"))

    # ---------------------------------------------------------
    # Test 4: Schema Validation
    # ---------------------------------------------------------
    logger.info(colored("\n[4/4] Validating Data Schema...", "yellow"))
    
    # Check 1: Non-positive elevation diff (already covered strictly by Test 1, but check the column specifically)
    if (edges_df["elevation_diff"] <= 0).any():
        logger.error(colored("❌ FAILED: 'elevation_diff' column contains non-positive values.", "red"))
        violations += 1
        
    # Check 2: Duplicates
    dupes = edges_df.duplicated(subset=["source", "target"]).sum()
    if dupes > 0:
        logger.error(colored(f"❌ FAILED: Found {dupes} duplicate edges.", "red"))
        violations += 1
    else:
        logger.info(colored("✅ PASSED: No duplicate edges.", "green"))

    # ---------------------------------------------------------
    # Final Report
    # ---------------------------------------------------------
    print("-" * 50)
    if violations == 0:
        logger.info(colored("✅ GREEN LIGHT: Graph is Physics-Ready.", "green", attrs=['bold']))
        sys.exit(0)
    else:
        logger.error(colored(f"🚫 RED LIGHT: Graph failed {violations} checks.", "red", attrs=['bold']))
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Automated Graph Physics Auditor")
    parser.add_argument("--city", required=True, help="City key (e.g., bengaluru)")
    args = parser.parse_args()
    
    validate_graph(args.city.lower())

if __name__ == "__main__":
    main()
