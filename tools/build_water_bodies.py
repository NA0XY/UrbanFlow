"""Build the per-hex water-body table that the hazard engine uses for lakes (Phase 1b).

Why: the enriched hex grid has no usable water-body column. Its `is_sink` column *is* the OSM
water flag (data_pipeline/map_urban_features.py: natural=water|wetland, waterway=riverbank|dock),
but it marks any hex that merely touches a water polygon (3,515 of 15,548 hexes, 23 %), so it
cannot tell a lake from a street next to a pond. This tool measures how much of each hex is
covered by water.

Source: OpenStreetMap through OSMnx (the same source as the original enrichment):
  natural=water (lakes, tanks, ponds, reservoirs, rivers drawn as areas), landuse=reservoir|basin,
  and natural=wetland only with --include_wetland.
For every hex it writes water_frac = water area / hex area (UTM 43N), plus two reference columns
from the existing grid: osm_touch (the old is_sink flag) and ndvi_negative (ndvi_mean < 0).

The hazard engine treats hexes with water_frac >= hydrology.lake_min_fraction (default 0.5) as
lakes: water routed into them is stored and leaves the surface. Offline fallback (--from_grid):
water_frac = 1 where is_sink == 1 and ndvi_mean < 0, else 0 (no download).

Writes --out (parquet, refuses to overwrite) and prints a summary. About 1-3 min with internet.

Example (Jupyter):
  cd ~/urbanflow_fix && DATA_ROOT=$R/local_stage/data $PY tools/build_water_bodies.py \
      --out ~/urbanflow_fix/phase1b/water_bodies_bengaluru.parquet
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(os.environ.get("URBANFLOW_REPO", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(REPO / "data_pipeline"))
from config_utils import get_data_dir  # noqa: E402

CITY = "bengaluru"
UTM = "EPSG:32643"   # WGS 84 / UTM zone 43N (Bengaluru)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--include_wetland", action="store_true", help="also count natural=wetland as water")
    ap.add_argument("--from_grid", action="store_true",
                    help="no download: water_frac = 1 where is_sink==1 and ndvi_mean<0 (offline fallback)")
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"ERROR: {args.out} exists; refusing to overwrite")

    import geopandas as gpd
    t0 = time.time()
    grid = gpd.read_file(get_data_dir() / "raw" / CITY / f"{CITY}_hex_grid_enriched.geojson")
    grid["hex_id"] = grid["hex_id"].astype(str)
    out = pd.DataFrame({"hex_id": grid["hex_id"],
                        "osm_touch": grid["is_sink"].fillna(0).astype(int).to_numpy(),
                        "ndvi_negative": (grid["ndvi_mean"] < 0).astype(int).to_numpy()})
    meta: dict = {"hexes": int(len(grid))}

    if args.from_grid:
        out["water_frac"] = ((out.osm_touch == 1) & (out.ndvi_negative == 1)).astype(float)
        meta["source"] = "grid fallback: is_sink==1 & ndvi_mean<0"
    else:
        import osmnx as ox
        tags = {"natural": ["water"] + (["wetland"] if args.include_wetland else []),
                "landuse": ["reservoir", "basin"]}
        area = grid.to_crs("EPSG:4326").unary_union.convex_hull
        print(f"downloading OSM water polygons {tags} ...", flush=True)
        feats = ox.features_from_polygon(area, tags)
        feats = feats[feats.geometry.geom_type.isin(["Polygon", "MultiPolygon"])]
        print(f"  {len(feats)} water polygons ({time.time() - t0:.0f}s)", flush=True)
        if feats.empty:
            raise SystemExit("ERROR: OSM returned no water polygons; use --from_grid")
        water = gpd.GeoDataFrame(geometry=[feats.to_crs(UTM).unary_union], crs=UTM)
        hexes = grid[["hex_id", "geometry"]].to_crs(UTM)
        hexes["hex_area"] = hexes.area
        inter = gpd.overlay(hexes, water, how="intersection", keep_geom_type=True)
        inter["w"] = inter.area
        wa = inter.groupby("hex_id")["w"].sum()
        frac = (wa / hexes.set_index("hex_id")["hex_area"]).reindex(out.hex_id).fillna(0.0).clip(0, 1)
        out["water_frac"] = frac.to_numpy()
        named = feats.get("name")
        meta["source"] = f"OpenStreetMap via osmnx {ox.__version__}, tags {tags}"
        meta["osm_polygons"] = int(len(feats))
        meta["named_polygons"] = int(named.notna().sum()) if named is not None else 0
        meta["downloaded_utc"] = pd.Timestamp.utcnow().isoformat()

    wf = out["water_frac"].to_numpy()
    print(f"hexes: {len(out)} | any water: {int((wf > 0).sum())} | old is_sink flag: {int(out.osm_touch.sum())} | "
          f"ndvi<0: {int(out.ndvi_negative.sum())}")
    for thr in (0.25, 0.5, 0.75):
        m = wf >= thr
        print(f"  water share >= {thr:.2f}: {int(m.sum()):5d} hexes  "
              f"(of these ndvi<0: {int((m & (out.ndvi_negative == 1)).sum())}, old flag: {int((m & (out.osm_touch == 1)).sum())})")
    meta["lake_hexes_at"] = {str(t): int((wf >= t).sum()) for t in (0.25, 0.5, 0.75)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out, index=False)
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {args.out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
