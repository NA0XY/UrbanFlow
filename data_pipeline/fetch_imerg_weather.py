"""
UrbanFlow — Step 37: Fetch IMERG Satellite Rainfall  (Phase 4, Secondary Source)
================================================================================
Pulls NASA GPM IMERG Late Run V06 30-minute precipitation data from Google
Earth Engine (GEE), aggregates to hourly resolution, maps to H3 hexagon
centroids via KDTree nearest-neighbor, and writes year-partitioned parquet
shards matching the Open-Meteo schema exactly.

📡 Compute:        **Heavy network I/O** (GEE API). Minimal CPU.
🧮 Memory:         Low — streams one year at a time.
⏱  Runtime:        ~3-6 h (21 years × API round-trips).

Prerequisites
-------------
1. Google Earth Engine account with authenticated credentials:
       earthengine authenticate          (once, on the machine)
2. `earthengine-api` and pyarrow installed:
       pip install earthengine-api pyarrow

Input
-----
    configs/cities.yaml        → city bounding box

Output
------
    data/raw/{city}/rainfall_imerg/imerg_{YYYY}.parquet
        cols: timestamp (UTC, hourly), hex_id (H3), precipitation_mm

Usage
-----
    # Full 21-year run:
    python data_pipeline/fetch_imerg_weather.py --city bengaluru

    # Smoke test (Jan 2004 only):
    python data_pipeline/fetch_imerg_weather.py --city bengaluru --smoke

    # Single year:
    python data_pipeline/fetch_imerg_weather.py --city bengaluru --year 2015
"""

import argparse
import gc
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

# ── repo-local imports ──
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config_utils import get_data_dir

# Add utils to path for retry_utils and path_manager
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "utils"))
from retry_utils import retry_with_backoff
from path_manager import get_guard

# ── GEE — import lazily so the module is importable without credentials ──
try:
    import ee
    _GEE_AVAILABLE = True
except ImportError:
    _GEE_AVAILABLE = False


# ──────────────── Constants ────────────────

IMERG_COLLECTION = "NASA/GPM_L3/IMERG_V06"  # 30-min, mm/hr
IMERG_BAND       = "precipitationCal"         # calibrated surface precip rate

# IMERG start of archive (30-min product)
IMERG_START_YEAR = 2000
PLAN_START_YEAR  = 2004
PLAN_END_YEAR    = 2025

# PyArrow schema — must mirror Open-Meteo parquet schema
PARQUET_SCHEMA = pa.schema([
    pa.field("timestamp",        pa.timestamp("us", tz="UTC")),
    pa.field("hex_id",           pa.string()),
    pa.field("precipitation_mm", pa.float32()),
])

# ──────────────── GEE helpers ────────────────

def init_gee(project_id: str = None) -> None:
    """Initialise Earth Engine. Raises RuntimeError if auth fails."""
    if not _GEE_AVAILABLE:
        raise RuntimeError(
            "earthengine-api not installed. Run: pip install earthengine-api"
        )
    try:
        # In non-interactive environments (like subprocesses), Initialize() is enough
        # provided the user has authenticated in the parent notebook/shell.
        if project_id:
            ee.Initialize(project=project_id)
        else:
            ee.Initialize()
    except Exception as exc:
        raise RuntimeError(
            f"GEE initialization failed: {exc}\n"
            "If running in Colab, run 'ee.Authenticate()' in a notebook cell FIRST, "
            "then restart the pipeline. Subprocesses cannot trigger interactive auth."
        ) from exc


def bbox_to_ee_geometry(bbox: dict) -> "ee.Geometry.Rectangle":
    """Convert YAML bbox dict to GEE Rectangle."""
    return ee.Geometry.Rectangle(
        [bbox["west"], bbox["south"], bbox["east"], bbox["north"]],
        proj="EPSG:4326",
        evenOdd=True,
    )


@retry_with_backoff(retries=3, backoff_in_seconds=5)
def fetch_year_imerg(
    year:     int,
    geometry: "ee.Geometry",
    hex_centroids: np.ndarray,   # shape (N, 2) — [lon, lat]
    hex_ids:       List[str],
) -> pd.DataFrame:
    """
    Fetch one calendar year of IMERG 30-min data from GEE and return a
    tidy DataFrame with columns [timestamp, hex_id, precipitation_mm].

    Strategy:
      1. Filter the IMERG collection to [year-01-01, year+1-01-01).
      2. For each 30-min image, sample the collection at the hex centroids
         using a FeatureCollection (GEE handles the spatial query server-side).
      3. Download the result as a list of dicts via .getInfo().
      4. Aggregate 30-min values to hourly (sum of two 30-min slots).
    """
    start = f"{year}-01-01"
    end   = f"{year + 1}-01-01"

    col = (
        ee.ImageCollection(IMERG_COLLECTION)
        .filterDate(start, end)
        .filterBounds(geometry)
        .select(IMERG_BAND)
    )

    # Build a FeatureCollection of sample points (centroid per hex)
    features = [
        ee.Feature(
            ee.Geometry.Point([float(lon), float(lat)]),
            {"hex_id": hid},
        )
        for (lon, lat), hid in zip(hex_centroids, hex_ids)
    ]
    fc = ee.FeatureCollection(features)

    # Map over the ImageCollection: for each image, sample at all centroids.
    def sample_image(img: "ee.Image") -> "ee.FeatureCollection":
        ts_ms = img.date().millis()
        sampled = img.sampleRegions(
            collection=fc,
            scale=11000,          # IMERG native ~11km
            geometries=False,
        ).map(lambda f: f.set("timestamp_ms", ts_ms))
        return sampled

    sampled_col = col.map(sample_image).flatten()

    # Download — may be large, GEE has a 5000-feature limit per getInfo call
    # so we use pagination via limit/offset iteration.
    records = []
    offset  = 0
    PAGE    = 5000

    print(f"    ↓  Streaming {year} from GEE … ", end="", flush=True)
    while True:
        page = sampled_col.toList(PAGE, offset).getInfo()
        if not page:
            break
        for feat in page:
            props = feat.get("properties", {})
            records.append({
                "timestamp_ms":    props.get("timestamp_ms"),
                "hex_id":          props.get("hex_id"),
                "precipitation_mm": props.get(IMERG_BAND, 0.0),
            })
        offset += PAGE
        if len(page) < PAGE:
            break
        time.sleep(0.2)  # be polite to the GEE backend

    print(f"{len(records):,} samples", flush=True)

    if not records:
        return pd.DataFrame(columns=["timestamp", "hex_id", "precipitation_mm"])

    df = pd.DataFrame(records)

    # Convert timestamp (ms since epoch) → UTC datetime
    df["timestamp"] = pd.to_datetime(df["timestamp_ms"], unit="ms", utc=True)

    # IMERG rate is mm/hr; each slot is 30 min → actual depth = rate × 0.5
    df["precipitation_mm"] = (
        df["precipitation_mm"].clip(lower=0.0).astype(np.float32) * 0.5
    )

    # Aggregate 30-min → hourly by summing two consecutive slots
    df["timestamp"] = df["timestamp"].dt.floor("H")
    df = (
        df.groupby(["timestamp", "hex_id"], as_index=False)["precipitation_mm"]
        .sum()
    )
    df["precipitation_mm"] = df["precipitation_mm"].astype(np.float32)
    df["timestamp"] = df["timestamp"].dt.tz_convert("UTC")

    return df[["timestamp", "hex_id", "precipitation_mm"]]


# ──────────────── Hex centroid loader ────────────────

def load_hex_centroids(data_dir: Path, city: str) -> Tuple[np.ndarray, List[str]]:
    """
    Load hex centroids from the enriched grid GeoJSON.
    Returns (centroids, hex_ids) where centroids is [[lon, lat], …].
    """
    import geopandas as gpd

    candidates = [
        data_dir / "raw" / city / f"{city}_hex_grid_enriched.geojson",
        data_dir / "processed" / city / f"{city}_hex_grid.geojson",
        data_dir / "raw" / city / f"{city}_hex_grid.geojson",
    ]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        raise FileNotFoundError(
            f"No hex grid found for '{city}' in {data_dir}. "
            "Run generate_hex_grid.py first."
        )

    gdf = gpd.read_file(path)
    gdf = gdf.to_crs("EPSG:4326")
    centroids = np.column_stack([
        gdf.geometry.centroid.x.values,   # lon
        gdf.geometry.centroid.y.values,   # lat
    ])
    hex_ids = gdf["hex_id"].tolist()
    return centroids, hex_ids


# ──────────────── Per-year persistence ────────────────

def save_year_parquet(df: pd.DataFrame, out_dir: Path, year: int) -> Path:
    """Write a year shard to parquet, schema-enforced."""
    if df.empty:
        print(f"    ⚠️  No data for {year} — skipping write.")
        return None

    # Enforce schema
    table = pa.Table.from_pandas(df, schema=PARQUET_SCHEMA, preserve_index=False)
    out_path = out_dir / f"imerg_{year}.parquet"
    pq.write_table(table, out_path, compression="snappy")
    print(f"    ✅ Saved {out_path.name}  ({len(df):,} rows)")
    return out_path


# ──────────────── Main ────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="UrbanFlow Step 37 — Fetch IMERG satellite rainfall (GEE)"
    )
    parser.add_argument("--city",  required=True, help="City name (matches cities.yaml)")
    parser.add_argument("--year",  type=int,       default=None,
                        help="Process a single year only (default: all 2004-2025)")
    parser.add_argument("--smoke", action="store_true",
                        help="Smoke-mode: process 2004 only")
    parser.add_argument("--project", default=None,
                        help="Google Cloud Project ID for Earth Engine")
    args = parser.parse_args()

    city = args.city.lower()
    data_dir = get_data_dir()

    # ── Load city config ──
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "cities.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"cities.yaml not found at {cfg_path}")
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    cities_dict = cfg.get("cities", cfg)
    city_cfg = cities_dict.get(city)

    if city_cfg is None:
        raise ValueError(f"City '{city}' not found in cities.yaml. "
                         f"Available: {list(cities_dict.keys())}")
    bbox = city_cfg["bbox"]

    # ── Output directory ──
    out_dir = get_guard().resolve("raw", city, "rainfall_imerg")
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Determine year range ──
    if args.smoke:
        years = [PLAN_START_YEAR]
        print("🚬 Smoke mode — processing 2004 only.")
    elif args.year:
        years = [args.year]
    else:
        years = list(range(PLAN_START_YEAR, PLAN_END_YEAR + 1))

    # ── Skip already-downloaded years ──
    years = [y for y in years if not (out_dir / f"imerg_{y}.parquet").exists()]
    if not years:
        print("✅ All requested years already downloaded. Nothing to do.")
        return

    # ── Initialise GEE ──
    print("🌍 Initialising Google Earth Engine …")
    init_gee(args.project)

    geometry = bbox_to_ee_geometry(bbox)

    # ── Load hex centroids ──
    print(f"📐 Loading hex centroids for '{city}' …")
    hex_centroids, hex_ids = load_hex_centroids(data_dir, city)
    print(f"   {len(hex_ids):,} hexagons loaded.")

    # ── Year-by-year fetch ──
    print(f"🛰  Fetching IMERG data: years {years[0]} → {years[-1]}")
    for year in years:
        print(f"\n  📅 Year {year}")
        try:
            df = fetch_year_imerg(year, geometry, hex_centroids, hex_ids)
            save_year_parquet(df, out_dir, year)
        except Exception as exc:
            print(f"  ❌ Year {year} failed: {exc}")
            print("     Continuing to next year …")
        finally:
            gc.collect()

    print("\n✅ IMERG fetch complete.")
    print(f"   Output directory: {out_dir}")
    print(f"   Files written: {len(list(out_dir.glob('imerg_*.parquet')))}")


if __name__ == "__main__":
    main()
