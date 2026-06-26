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
import http.client
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from tqdm.auto import tqdm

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

IMERG_COLLECTION = "NASA/GPM_L3/IMERG_V07"  # 30-min, mm/hr (V07 replaces V06)
IMERG_BAND       = "precipitation"           # calibrated surface precip rate

# IMERG start of archive (30-min product)
IMERG_START_YEAR = 2000
PLAN_START_YEAR  = 2004
PLAN_END_YEAR    = 2025
GEE_HTTP_TIMEOUT_SECONDS = 600

# PyArrow schema — must mirror Open-Meteo parquet schema
PARQUET_SCHEMA = pa.schema([
    pa.field("timestamp",        pa.timestamp("us", tz="UTC")),
    pa.field("hex_id",           pa.string()),
    pa.field("precipitation_mm", pa.float32()),
])

import concurrent.futures

# ──────────────── GEE helpers ────────────────

def _patch_google_auth_httplib2_timeout_warning() -> None:
    """
    google-auth-httplib2 warns on every credential refresh whenever a per-request
    timeout is supplied, even if the underlying transport already has one.
    Earth Engine goes through this path, so drop the redundant kwarg locally.
    """
    try:
        import google_auth_httplib2
        import httplib2
        from google.auth import exceptions as google_auth_exceptions
    except ImportError:
        return

    if getattr(google_auth_httplib2.Request, "_urbanflow_timeout_patch", False):
        return

    def _request_without_timeout_warning(
        self,
        url,
        method="GET",
        body=None,
        headers=None,
        timeout=None,
        **kwargs,
    ):
        if timeout is not None and getattr(self.http, "timeout", None) is None:
            try:
                self.http.timeout = timeout
            except Exception:
                pass

        try:
            response, data = self.http.request(
                url,
                method=method,
                body=body,
                headers=headers,
                **kwargs,
            )
            return google_auth_httplib2._Response(response, data)
        except (httplib2.HttpLib2Error, http.client.HTTPException) as exc:
            raise google_auth_exceptions.TransportError(exc)

    google_auth_httplib2.Request.__call__ = _request_without_timeout_warning
    google_auth_httplib2.Request._urbanflow_timeout_patch = True


def init_gee(project_id: str = None) -> None:
    """Initialise Earth Engine. Raises RuntimeError if auth fails."""
    if not _GEE_AVAILABLE:
        raise RuntimeError(
            "earthengine-api not installed. Run: pip install earthengine-api"
        )

    _patch_google_auth_httplib2_timeout_warning()

    init_kwargs = {}
    if project_id:
        init_kwargs["project"] = project_id

    try:
        import httplib2
        init_kwargs["http_transport"] = httplib2.Http(
            timeout=GEE_HTTP_TIMEOUT_SECONDS
        )
    except ImportError:
        pass

    try:
        # In non-interactive environments (like subprocesses), Initialize() is enough
        # provided the user has authenticated in the parent notebook/shell.
        ee.Initialize(**init_kwargs)
    except TypeError:
        # Older/newer client combinations may not accept http_transport.
        init_kwargs.pop("http_transport", None)
        ee.Initialize(**init_kwargs)
    except Exception as exc:
        raise RuntimeError(
            f"GEE initialization failed: {exc}\n"
            "If running in Colab, run 'ee.Authenticate()' in a notebook cell FIRST, "
            "then restart the pipeline. Subprocesses cannot trigger interactive auth."
        ) from exc

    if hasattr(ee, "data") and hasattr(ee.data, "setDeadline"):
        ee.data.setDeadline(GEE_HTTP_TIMEOUT_SECONDS * 1000)


def bbox_to_ee_geometry(bbox: dict) -> "ee.Geometry.Rectangle":
    """Convert YAML bbox dict to GEE Rectangle."""
    return ee.Geometry.Rectangle(
        [bbox["west"], bbox["south"], bbox["east"], bbox["north"]],
        proj="EPSG:4326",
        evenOdd=True,
    )


@retry_with_backoff(retries=5, backoff_in_seconds=5)
def fetch_imerg_batch(
    start_date: str,
    end_date:   str,
    geometry:   "ee.Geometry",
    hex_centroids: np.ndarray,
    hex_ids:       List[str],
) -> pd.DataFrame:
    """
    Low-level GEE fetch for a specific time window and hexagon subset.
    Aggregates to HOURLY on the server to save memory.
    """
    col = (
        ee.ImageCollection(IMERG_COLLECTION)
        .filterDate(start_date, end_date)
        .filterBounds(geometry)
        .select(IMERG_BAND)
    )

    # 1. Server-side Hourly Aggregation
    # IMERG is 30-min. We group by 'YYYY-MM-DD-HH'
    def aggregate_hourly(img):
        # Round down to the hour
        date = img.date()
        hour_start = ee.Date.fromYMD(
            date.get('year'), date.get('month'), date.get('day')
        ).advance(date.get('hour'), 'hour')
        return img.set('hour_millis', hour_start.millis())

    col_with_hours = col.map(aggregate_hourly)
    unique_hours = col_with_hours.aggregate_array('hour_millis').distinct()

    def sum_hour(h_ms):
        h_ms = ee.Number(h_ms)
        # IMERG 'precipitation' band is a RATE (mm/hr).
        # To get the total accumulation for a 1-hour window, we take the mean
        # of the two 30-min rates. Numerically, (Rate1 + Rate2) / 2 * 1hr = Total mm.
        hour_avg = (
            col_with_hours.filter(ee.Filter.eq('hour_millis', h_ms))
            .mean()
        )
        return hour_avg.set('timestamp_ms', h_ms)

    hourly_col = ee.ImageCollection(unique_hours.map(sum_hour))

    # 2. Build a FeatureCollection of sample points
    features = [
        ee.Feature(
            ee.Geometry.Point([float(lon), float(lat)]),
            {"hex_id": hid},
        )
        for (lon, lat), hid in zip(hex_centroids, hex_ids)
    ]
    fc = ee.FeatureCollection(features)

    # 3. Sample the hourly images
    def sample_image(img):
        ts_ms = img.get("timestamp_ms")
        return img.sampleRegions(
            collection=fc,
            scale=11000,
            geometries=False,
        ).map(lambda f: f.set("timestamp_ms", ts_ms))

    sampled_col = hourly_col.map(sample_image).flatten()

    # 4. Download via pagination
    records = []
    offset  = 0
    PAGE    = 5000

    while True:
        try:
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
        except Exception as e:
            if "memory limit" in str(e).lower() or "timeout" in str(e).lower():
                raise # trigger retry with backoff
            print(f"Error in pagination: {e}")
            break

    if not records:
        return pd.DataFrame(columns=["timestamp_ms", "hex_id", "precipitation_mm"])

    return pd.DataFrame(records)


def fetch_year_imerg(
    year:     int,
    geometry: "ee.Geometry",
    hex_centroids: np.ndarray,   # shape (N, 2) — [lon, lat]
    hex_ids:       List[str],
    temp_dir:      Path,
) -> None:
    """
    Fetch one calendar year of IMERG 30-min data from GEE by batching
    temporally (7-day windows) and spatially (500-hex chunks).
    Uses ThreadPoolExecutor for parallel fetch speedup.
    """
    # Batch settings - 500 hexes is stable for GEE getInfo()
    HEX_BATCH_SIZE = 500
    MAX_WORKERS    = 5    # Reduced from 10 to avoid "Too many concurrent aggregations"
    WINDOW_DAYS    = 7    # Weekly batches

    # Generate range for fewer API round-trips
    start_dt = pd.Timestamp(f"{year}-01-01")
    end_dt   = pd.Timestamp(f"{year+1}-01-01")
    windows = pd.date_range(start=start_dt, end=end_dt, freq=f"{WINDOW_DAYS}D", inclusive="left")

    # Calculate hex chunks
    num_hex = len(hex_ids)
    hex_chunks = [
        (i, min(i + HEX_BATCH_SIZE, num_hex))
        for i in range(0, num_hex, HEX_BATCH_SIZE)
    ]

    print(f"    ↓  Batching {year} into {len(windows)} windows × {len(hex_chunks)} hex chunks (Parallel)")

    pbar_win = tqdm(windows, desc=f"       📅 Year {year}", unit="window", leave=True)

    for win_start in pbar_win:
        win_end = win_start + pd.Timedelta(days=WINDOW_DAYS)
        # Don't overshoot the year boundary
        if win_end.year > year:
            win_end = pd.Timestamp(f"{year+1}-01-01")

        date_str = win_start.strftime("%Y-%m-%d")
        next_date_str = win_end.strftime("%Y-%m-%d")
        win_id = win_start.strftime("%m%d")

        pbar_win.set_postfix({"start": date_str})

        # Window summary file path (aggregates all chunks for this temporal period)
        win_cache_path = temp_dir / f"imerg_{year}_{win_id}.parquet"

        if win_cache_path.exists():
            continue

        def fetch_single_chunk(chunk_idx):
            start_idx, end_idx = hex_chunks[chunk_idx]
            chunk_cache_path = temp_dir / f"imerg_{year}_{win_id}_chunk_{chunk_idx:02d}.parquet"

            if chunk_cache_path.exists():
                return chunk_cache_path

            chunk_centroids = hex_centroids[start_idx:end_idx]
            chunk_ids       = hex_ids[start_idx:end_idx]

            df_chunk = fetch_imerg_batch(
                date_str, next_date_str, geometry,
                chunk_centroids, chunk_ids
            )

            if not df_chunk.empty:
                table = pa.Table.from_pandas(df_chunk, preserve_index=False)
                pq.write_table(table, chunk_cache_path, compression="snappy")
                return chunk_cache_path
            return None

        # Execute hex chunks in PARALLEL for this 3-day window
        current_win_chunks = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {executor.submit(fetch_single_chunk, i): i for i in range(len(hex_chunks))}

            error_occurred = False
            for future in concurrent.futures.as_completed(futures):
                try:
                    result = future.result()
                    if result:
                        current_win_chunks.append(result)
                except Exception as e:
                    print(f"\n       x(chunk {futures[future]} failed: {e})", flush=True)
                    error_occurred = True
                    # Cancel remaining futures if possible
                    executor.shutdown(wait=False, cancel_futures=True)
                    break

        if error_occurred:
            raise RuntimeError(f"Fetch failed for window starting {date_str}")

        if current_win_chunks:
            # Sort chunks to maintain order
            current_win_chunks.sort()

            # Concatenate chunks for the window
            dfs = [pd.read_parquet(p) for p in current_win_chunks]
            w_df = pd.concat(dfs, ignore_index=True)

            # Data is ALREADY Hourly from server
            w_df["timestamp"] = pd.to_datetime(w_df["timestamp_ms"], unit="ms", utc=True)
            w_df["precipitation_mm"] = w_df["precipitation_mm"].clip(lower=0.0).astype(np.float32)
            w_df.drop(columns=["timestamp_ms"], inplace=True)
            w_df = w_df[["timestamp", "hex_id", "precipitation_mm"]]

            # Write window cache
            table = pa.Table.from_pandas(w_df, schema=PARQUET_SCHEMA, preserve_index=False)
            pq.write_table(table, win_cache_path, compression="snappy")

            # Cleanup chunk shards
            for p in current_win_chunks:
                p.unlink()

            del w_df, dfs
            gc.collect()
            print(" done", flush=True)
        else:
            # Handle empty window
            empty_df = pd.DataFrame(columns=["timestamp", "hex_id", "precipitation_mm"])
            table = pa.Table.from_pandas(empty_df, schema=PARQUET_SCHEMA, preserve_index=False)
            pq.write_table(table, win_cache_path, compression="snappy")
            print(" empty", flush=True)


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

    # Project to a planar CRS (Web Mercator) to calculate accurate centroids
    # and avoid UserWarning about geographic CRS.
    gdf_planar = gdf.to_crs("EPSG:3857")
    centroids_planar = gdf_planar.geometry.centroid
    centroids_4326 = centroids_planar.to_crs("EPSG:4326")

    centroids = np.column_stack([
        centroids_4326.x.values,   # lon
        centroids_4326.y.values,   # lat
    ])
    hex_ids = gdf["hex_id"].tolist()
    return centroids, hex_ids


# ──────────────── Per-year persistence ────────────────

def merge_windows_to_year(temp_dir: Path, out_dir: Path, year: int) -> Path:
    """
    Stream-merge 3-day window shards into a single year-partitioned parquet.
    """
    out_path = out_dir / f"imerg_{year}.parquet"
    window_files = sorted(temp_dir.glob(f"imerg_{year}_*.parquet"))

    if not window_files:
        print(f"    ⚠️  No window shards for {year} — skipping write.")
        return None

    print(f"    📦 Merging {len(window_files)} shards into {out_path.name} …")

    # Use ParquetWriter for memory-efficient streaming merge
    writer = None
    total_rows = 0

    try:
        for f in window_files:
            table = pq.read_table(f)
            if writer is None:
                writer = pq.ParquetWriter(out_path, PARQUET_SCHEMA, compression="snappy")
            writer.write_table(table)
            total_rows += table.num_rows

        if writer:
            writer.close()

        # Cleanup shards after successful merge
        for f in window_files:
            f.unlink()

        print(f"    ✅ Saved {out_path.name}  ({total_rows:,} rows)")
        return out_path

    except Exception as e:
        if writer:
            writer.close()
        if out_path.exists():
            out_path.unlink()
        print(f"    ❌ Merge failed for {year}: {e}")
        raise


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

    # ── Temp directory for daily shards ──
    temp_dir = out_dir / ".temp"
    temp_dir.mkdir(parents=True, exist_ok=True)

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
            fetch_year_imerg(year, geometry, hex_centroids, hex_ids, temp_dir)
            merge_windows_to_year(temp_dir, out_dir, year)
        except Exception as exc:
            print(f"  ❌ Year {year} failed: {exc}")
            print("     Continuing to next year …")
        finally:
            gc.collect()

    # ── Cleanup temp dir if empty ──
    try:
        if temp_dir.exists() and not any(temp_dir.iterdir()):
            temp_dir.rmdir()
    except:
        pass

    print("\n✅ IMERG fetch complete.")
    print(f"   Output directory: {out_dir}")
    print(f"   Files written: {len(list(out_dir.glob('imerg_*.parquet')))}")


if __name__ == "__main__":
    main()
