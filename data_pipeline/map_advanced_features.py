"""
============================================================================
  UrbanFlow — Research-Grade Advanced Static Feature Mapper
  Script:  data_pipeline/map_advanced_features.py
  Purpose: Enrich the H3 hex grid with four pillars of static knowledge
           before GNN training:
             1. Hydrologic Soil Groups & USDA Curve Numbers  (SoilGrids API)
             2. Sentinel-2 Satellite Indices (NDVI / NDBI)   (STAC + rasterio)
             3. Population Density                            (WorldPop raster)
             4. Critical Infrastructure Amenities             (OSMnx)
============================================================================
"""

import argparse
import sys
import os
import time
import warnings
import yaml
import requests
import threading
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.transform import rowcol
from pathlib import Path
from termcolor import colored
from tqdm import tqdm
from shapely.geometry import Point, box

try:
    import pystac_client
    import planetary_computer
    HAS_STAC = True
except ImportError:
    HAS_STAC = False

try:
    import osmnx as ox
    HAS_OSMNX = True
except ImportError:
    HAS_OSMNX = False

try:
    from pyproj import Transformer
    HAS_PYPROJ = True
except ImportError:
    HAS_PYPROJ = False

# Import the environment-aware path manager
from config_utils import get_config_path, get_data_dir

# Add utils to path for retry_utils
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "utils"))
from retry_utils import retry_with_backoff

# ────────────────────────── global paths ──────────────────────────
CONFIG_PATH = get_config_path()
DATA_DIR    = get_data_dir()
DATA_RAW_DIR       = DATA_DIR / "raw"
DATA_PROCESSED_DIR = DATA_DIR / "processed"


# ────────────────────────── helpers ───────────────────────────────

def load_config():
    with open(CONFIG_PATH, "r") as f:
        cfg = yaml.safe_load(f)
        return cfg.get("cities", cfg)


def extract_centroids(hex_gdf):
    """Return arrays of (lat, lon) for every hexagon centroid."""
    # Project to a planar CRS (Web Mercator) to calculate accurate centroids
    # and avoid UserWarning about geographic CRS.
    gdf_planar = hex_gdf.to_crs("EPSG:3857")
    centroids_planar = gdf_planar.geometry.centroid
    centroids_4326 = centroids_planar.to_crs("EPSG:4326")

    lats = np.array([pt.y for pt in centroids_4326], dtype=np.float64)
    lons = np.array([pt.x for pt in centroids_4326], dtype=np.float64)
    return lats, lons


# ════════════════════════════════════════════════════════════════════
#  PILLAR 1 — Hydrologic Soil Groups  (SoilGrids REST API)
# ════════════════════════════════════════════════════════════════════

SOILGRIDS_URL = "https://rest.isric.org/soilgrids/v2.0/properties/query"

# USDA Curve Number lookup — rows = soil group (A‑D), cols = land cover
# cover classes mapped via impervious_score bands:
#   0.0–0.25 → open/park,  0.25–0.55 → mixed,
#   0.55–0.80 → residential,  0.80–1.0 → impervious/concrete
CN_TABLE = {
    # soil_group: [open, mixed, residential, impervious]
    1: [39, 61, 74, 89],   # Group A — high sand
    2: [61, 73, 82, 92],   # Group B — loamy
    3: [74, 82, 90, 94],   # Group C — silty/clay-loam
    4: [80, 87, 94, 98],   # Group D — heavy clay
}


def classify_hsg(sand, clay, silt):
    """Classify Hydrologic Soil Group from texture percentages."""
    if sand > 90:
        return 1   # A
    if clay > 40:
        return 4   # D
    if silt > 40 or (20 <= clay <= 40):
        return 3   # C
    return 2       # B  (default loamy)


def lookup_curve_number(soil_group, impervious_score):
    """Map soil group × impervious band to a USDA Curve Number."""
    if impervious_score <= 0.25:
        idx = 0
    elif impervious_score <= 0.55:
        idx = 1
    elif impervious_score <= 0.80:
        idx = 2
    else:
        idx = 3
    return CN_TABLE.get(soil_group, CN_TABLE[2])[idx]


@retry_with_backoff(retries=5, backoff_in_seconds=2)
def fetch_soil_for_point(lat, lon, session):
    """Query SoilGrids REST API for sand/clay/silt at a single point."""
    params = {
        "lon": round(float(lon), 6),
        "lat": round(float(lat), 6),
        "property": ["sand", "clay", "silt"],
        "depth": "0-5cm",
        "value": "mean",
    }
    try:
        resp = session.get(SOILGRIDS_URL, params=params, timeout=30)
        if resp.status_code != 200:
            return None, None, None

        data = resp.json()
        layers = {l["name"]: l for l in data.get("properties", {}).get("layers", [])}

        def _val(name):
            layer = layers.get(name)
            if layer is None:
                return None
            depths = layer.get("depths", [])
            if not depths:
                return None
            v = depths[0].get("values", {}).get("mean")
            # SoilGrids returns g/kg → divide by 10 to get %
            return v / 10.0 if v is not None else None

        return _val("sand"), _val("clay"), _val("silt")
    except Exception:
        return None, None, None


def enrich_soil(hex_gdf, city_key):
    """Pillar 1: Fetch soil texture from SoilGrids and compute HSG + CN.
    Saves a checkpoint parquet every 100 hexagons so interrupted runs resume."""
    print(colored("\n═══════════════════════════════════════════════════════", "cyan"))
    print(colored("  PILLAR 1 — Hydrologic Soil Groups  (SoilGrids API)", "cyan", attrs=["bold"]))
    print(colored("═══════════════════════════════════════════════════════\n", "cyan"))

    lats, lons = extract_centroids(hex_gdf)
    n = len(lats)

    # ── Checkpoint Setup ──
    CHECKPOINT_INTERVAL = 100
    cache_dir = DATA_RAW_DIR / city_key / "soil_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = cache_dir / f"{city_key}_soilgrids_checkpoint.parquet"

    sand_arr  = np.full(n, np.nan, dtype=np.float32)
    clay_arr  = np.full(n, np.nan, dtype=np.float32)
    silt_arr  = np.full(n, np.nan, dtype=np.float32)
    group_arr = np.full(n, 2, dtype=np.int8)  # default → Group B

    # ── Resume from checkpoint if it exists ──
    start_idx = 0
    if checkpoint_path.exists():
        print(colored(f"   ↪ RESUMING from checkpoint: {checkpoint_path.name}", "green", attrs=["bold"]))
        ckpt_df = pd.read_parquet(checkpoint_path)
        start_idx = len(ckpt_df)
        sand_arr[:start_idx]  = ckpt_df["sand_pct"].values
        clay_arr[:start_idx]  = ckpt_df["clay_pct"].values
        silt_arr[:start_idx]  = ckpt_df["silt_pct"].values
        group_arr[:start_idx] = ckpt_df["soil_group"].values
        del ckpt_df
        print(colored(f"   ✔ Loaded {start_idx}/{n} cached results. Resuming from hex {start_idx}...", "green"))

    if start_idx >= n:
        print(colored(f"   ✔ All {n} hexagons already cached. Skipping API calls.", "green"))
    else:
        session = requests.Session()
        adapter = requests.adapters.HTTPAdapter(
            max_retries=requests.adapters.Retry(total=5, backoff_factor=1.0,
                                                 status_forcelist=[429, 500, 502, 503, 504]),
            pool_connections=1, pool_maxsize=1,
        )
        session.mount("https://", adapter)

        # Heartbeat to keep Colab alive during long API runs
        stop_heartbeat = False
        def heartbeat():
            elapsed = 0
            while not stop_heartbeat:
                time.sleep(1)
                elapsed += 1
                if elapsed > 0 and elapsed % 60 == 0 and not stop_heartbeat:
                    print(colored(f"   ... SoilGrids heartbeat — {elapsed}s elapsed ...", "magenta"))
                    sys.stdout.flush()

        t = threading.Thread(target=heartbeat)
        t.start()

        try:
            for i in tqdm(range(start_idx, n), desc="   🌍 SoilGrids",
                          unit="hex", ncols=80, initial=start_idx, total=n):
                sand, clay, silt = fetch_soil_for_point(lats[i], lons[i], session)

                if sand is not None:
                    sand_arr[i] = sand
                if clay is not None:
                    clay_arr[i] = clay
                if silt is not None:
                    silt_arr[i] = silt

                if sand is not None and clay is not None and silt is not None:
                    group_arr[i] = classify_hsg(sand, clay, silt)

                # ── Save checkpoint every 100 hexagons ──
                processed = i + 1
                if processed % CHECKPOINT_INTERVAL == 0 or processed == n:
                    ckpt_df = pd.DataFrame({
                        "sand_pct":   sand_arr[:processed],
                        "clay_pct":   clay_arr[:processed],
                        "silt_pct":   silt_arr[:processed],
                        "soil_group": group_arr[:processed],
                    })
                    ckpt_df.to_parquet(checkpoint_path, engine="pyarrow", compression="snappy")
                    print(colored(f"\n   💾 Checkpoint saved: {processed}/{n} hexagons", "green"))
                    sys.stdout.flush()

                time.sleep(1)   # API respect
        finally:
            # Always save final checkpoint on exit (even on crash/interrupt)
            processed = max(start_idx, min(i + 1, n)) if 'i' in dir() else start_idx
            if processed > start_idx:
                ckpt_df = pd.DataFrame({
                    "sand_pct":   sand_arr[:processed],
                    "clay_pct":   clay_arr[:processed],
                    "silt_pct":   silt_arr[:processed],
                    "soil_group": group_arr[:processed],
                })
                ckpt_df.to_parquet(checkpoint_path, engine="pyarrow", compression="snappy")
                print(colored(f"\n   💾 Emergency checkpoint saved: {processed}/{n} hexagons", "yellow"))
            stop_heartbeat = True
            t.join()

    hex_gdf["sand_pct"]    = sand_arr
    hex_gdf["clay_pct"]    = clay_arr
    hex_gdf["silt_pct"]    = silt_arr
    hex_gdf["soil_group"]  = group_arr

    # Compute Curve Number
    imp = hex_gdf["impervious_score"].values if "impervious_score" in hex_gdf.columns \
          else np.full(n, 0.5, dtype=np.float32)
    hex_gdf["curve_number"] = np.array(
        [lookup_curve_number(int(g), float(s)) for g, s in zip(group_arr, imp)],
        dtype=np.int16,
    )

    valid = np.count_nonzero(~np.isnan(sand_arr))
    print(colored(f"\n   ✔ SoilGrids enrichment complete.  Valid responses: {valid}/{n}", "green"))
    return hex_gdf


# ════════════════════════════════════════════════════════════════════
#  PILLAR 2 — Sentinel-2 Satellite Indices  (STAC)
# ════════════════════════════════════════════════════════════════════

def enrich_satellite(hex_gdf, bbox):
    """Pillar 2: Compute NDVI & NDBI from Sentinel-2 L2A via Planetary Computer."""
    print(colored("\n═══════════════════════════════════════════════════════", "cyan"))
    print(colored("  PILLAR 2 — Sentinel-2 Satellite Indices  (STAC)", "cyan", attrs=["bold"]))
    print(colored("═══════════════════════════════════════════════════════\n", "cyan"))

    if not HAS_STAC:
        print(colored("   [!] pystac_client / planetary_computer not installed. "
                       "Skipping satellite indices.", "yellow"))
        hex_gdf["ndvi_mean"] = np.float32(np.nan)
        hex_gdf["ndbi_mean"] = np.float32(np.nan)
        return hex_gdf

    catalog = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace,
    )

    search_bbox = [bbox["west"], bbox["south"], bbox["east"], bbox["north"]]

    print("   🛰️  Querying Planetary Computer for Sentinel-2 L2A scenes...")
    sys.stdout.flush()

    @retry_with_backoff(retries=3, backoff_in_seconds=2)
    def _search_stac():
        search = catalog.search(
            collections=["sentinel-2-l2a"],
            bbox=search_bbox,
            datetime="2024-01-01/2025-12-31",
            query={"eo:cloud_cover": {"lt": 15}},
            sortby=[{"field": "datetime", "direction": "desc"}],
            max_items=5,
        )
        return list(search.items())

    items = _search_stac()

    if not items:
        print(colored("   [!] No cloud-free Sentinel-2 scenes found. Skipping.", "yellow"))
        hex_gdf["ndvi_mean"] = np.float32(np.nan)
        hex_gdf["ndbi_mean"] = np.float32(np.nan)
        return hex_gdf

    # Sort items by cloud cover, pick the top 4
    items_sorted = sorted(items, key=lambda it: it.properties.get("eo:cloud_cover", 100))[:4]
    
    # Band mapping for Sentinel-2 L2A on Planetary Computer
    band_keys = {
        "red":  "B04",  # Band 4 — Red  (10m)
        "nir":  "B08",  # Band 8 — NIR  (10m)
        "swir": "B11",  # Band 11 — SWIR (20m)
    }

    lats, lons = extract_centroids(hex_gdf)
    n = len(lats)

    ndvi_arr = np.full(n, np.nan, dtype=np.float32)
    ndbi_arr = np.full(n, np.nan, dtype=np.float32)

    for item in items_sorted:
        # Stop early if all pixels are filled
        if np.count_nonzero(~np.isnan(ndvi_arr)) == n:
            break
            
        print(colored(f"\n   🛰️  Selected scene: {item.id} (cloud: {item.properties.get('eo:cloud_cover', '?')}%)", "cyan"))

        # Read bands into memory for fast centroid sampling
        band_data = {}
        band_transform = {}
        target_crs = None
        
        valid_assets = True
        for name, key in band_keys.items():
            asset = item.assets.get(key)
            if asset is None:
                print(colored(f"   [!] Missing asset '{key}' in scene. Skipping this scene.", "yellow"))
                valid_assets = False
                break

            href = asset.href
            print(f"   📥 Reading {name.upper()} band ({key})...")
            sys.stdout.flush()

            @retry_with_backoff(retries=3, backoff_in_seconds=2)
            def _read_band(url):
                with rasterio.open(url) as src:
                    # Read the first band as float32 to allow NaN and division
                    data = src.read(1).astype(np.float32)
                    transform = src.transform
                    crs = src.crs
                return data, transform, crs

            try:
                b_data, b_transform, b_crs = _read_band(href)
                band_data[name] = b_data
                band_transform[name] = b_transform
                if target_crs is None:
                    target_crs = b_crs
            except Exception as e:
                print(colored(f"   [!] Failed to read raster: {e}", "yellow"))
                valid_assets = False
                break
                
        if not valid_assets:
            continue

        # ── Handle CRS Reprojection per scene ──
        print(f"   🔄 Projecting coordinates to raster CRS: {target_crs}")
        if HAS_PYPROJ and target_crs is not None:
            transformer = Transformer.from_crs("EPSG:4326", target_crs, always_xy=True)
            sample_xs, sample_ys = transformer.transform(lons, lats)
        else:
            sample_xs, sample_ys = lons, lats
            if not HAS_PYPROJ:
                print(colored("   [!] Missing pyproj. Cannot transform coordinates. Expect 0 pixels.", "yellow"))

        print("   🧮 Computing NDVI & NDBI and mosaicing missing gaps...")
        sys.stdout.flush()

        fills_this_round = 0
        for i in tqdm(range(n), desc="   🛰️  Sampling", unit="hex", ncols=80):
            # Only sample if this hex still needs data
            if np.isnan(ndvi_arr[i]) or np.isnan(ndbi_arr[i]):
                try:
                    def _sample(band_name):
                        r, c = rowcol(band_transform[band_name], sample_xs[i], sample_ys[i])
                        data = band_data[band_name]
                        if 0 <= r < data.shape[0] and 0 <= c < data.shape[1]:
                            v = data[r, c]
                            return v if v > 0 else np.nan   # 0 often = nodata
                        return np.nan

                    red  = _sample("red")
                    nir  = _sample("nir")
                    swir = _sample("swir")

                    if not np.isnan(nir) and not np.isnan(red) and (nir + red) != 0:
                        ndvi_arr[i] = (nir - red) / (nir + red)
                    
                    if not np.isnan(swir) and not np.isnan(nir) and (swir + nir) != 0:
                        ndbi_arr[i] = (swir - nir) / (swir + nir)
                        
                    if not np.isnan(ndvi_arr[i]) and not np.isnan(ndbi_arr[i]):
                        fills_this_round += 1
                except Exception:
                    pass
                    
        print(f"   ✔ Mosaiced {fills_this_round} new pixels from this scene.")

    hex_gdf["ndvi_mean"] = ndvi_arr
    hex_gdf["ndbi_mean"] = ndbi_arr

    # Refine impervious_score using NDBI where valid
    valid_ndbi = ~np.isnan(ndbi_arr)
    if valid_ndbi.any() and "impervious_score" in hex_gdf.columns:
        print("   🔄 Refining impervious_score from satellite NDBI...")
        # Linear mapping: NDBI -0.2 → imp 0.15,  NDBI 0.1 → imp 0.85
        ndbi_clipped = np.clip(ndbi_arr, -0.2, 0.1)
        imp_from_ndbi = 0.15 + (ndbi_clipped - (-0.2)) / (0.1 - (-0.2)) * (0.85 - 0.15)
        # Only overwrite where satellite data exists
        mask = valid_ndbi
        hex_gdf.loc[mask, "impervious_score"] = np.float32(imp_from_ndbi[mask])

    valid = int(valid_ndbi.sum())
    print(colored(f"\n   ✔ Satellite enrichment complete.  Valid pixels: {valid}/{n}", "green"))
    return hex_gdf


# ════════════════════════════════════════════════════════════════════
#  PILLAR 3 — Population Density  (WorldPop)
# ════════════════════════════════════════════════════════════════════

WORLDPOP_URL = (
    "https://data.worldpop.org/GIS/Population/Global_2000_2020_Constrained/"
    "2020/BSGM/IND/ind_ppp_2020_constrained.tif"
)


@retry_with_backoff(retries=3, backoff_in_seconds=5)
def download_worldpop(dest_path):
    """Stream-download the WorldPop India raster (~1.7 GB)."""
    print(colored(f"   📥 Downloading WorldPop India 2020 raster (~1.7 GB)...", "yellow"))
    print(f"      Target: {dest_path}")
    sys.stdout.flush()

    dest_path.parent.mkdir(parents=True, exist_ok=True)

    resp = requests.get(WORLDPOP_URL, stream=True, timeout=120)
    resp.raise_for_status()

    total = int(resp.headers.get("content-length", 0))
    downloaded = 0
    chunk_size = 1024 * 1024  # 1 MB

    with open(dest_path, "wb") as f:
        for chunk in resp.iter_content(chunk_size=chunk_size):
            f.write(chunk)
            downloaded += len(chunk)
            if total > 0 and downloaded % (50 * chunk_size) == 0:
                pct = downloaded / total * 100
                print(colored(f"      ... {pct:.1f}% ({downloaded / 1e6:.0f} MB)", "cyan"))
                sys.stdout.flush()

    print(colored(f"   ✔ Download complete: {dest_path.name}", "green"))


def enrich_population(hex_gdf, city_key):
    """Pillar 3: Sample population counts from WorldPop raster."""
    print(colored("\n═══════════════════════════════════════════════════════", "cyan"))
    print(colored("  PILLAR 3 — Population Density  (WorldPop 100m)", "cyan", attrs=["bold"]))
    print(colored("═══════════════════════════════════════════════════════\n", "cyan"))

    raster_path = DATA_RAW_DIR / city_key / "worldpop_ind_2020.tif"

    # Step 1: Aggressive Validation
    is_valid = False
    if raster_path.exists():
        size = raster_path.stat().st_size
        if size < 500_000_000:
             print(colored(f"   [!] Found partial WorldPop file ({size:,} bytes). Expected ~1.7GB. Deleting...", "yellow"))
             raster_path.unlink()
        else:
            try:
                # Try to "lazy open" to check if it's a valid GeoTIFF
                with rasterio.open(raster_path) as test_ds:
                    _ = test_ds.crs
                is_valid = True
            except Exception as e:
                print(colored(f"   [!] Rasterio cannot read existing file: {e}. Deleting corrupted file...", "yellow"))
                raster_path.unlink()

    # Step 2: Download if missing or deleted above
    if not raster_path.exists():
        try:
            download_worldpop(raster_path)
        except Exception as e:
            print(colored(f"   [!] WorldPop download failed: {e}. Setting pop_count = 0.", "yellow"))
            print(colored(f"   [!] Check your internet connection or URL: {WORLDPOP_URL}", "cyan"))
            hex_gdf["pop_count"] = np.float32(0)
            return hex_gdf

    lats, lons = extract_centroids(hex_gdf)
    n = len(lats)
    pop_arr = np.zeros(n, dtype=np.float32)

    print("   🗺️  Sampling population at hex centroids...")
    sys.stdout.flush()

    try:
        with rasterio.open(raster_path) as src:
            target_crs = src.crs
            print(f"   🔄 Projecting coordinates to raster CRS: {target_crs}")
            sys.stdout.flush()
            
            if HAS_PYPROJ and target_crs is not None:
                transformer = Transformer.from_crs("EPSG:4326", target_crs, always_xy=True)
                sample_xs, sample_ys = transformer.transform(lons, lats)
            else:
                sample_xs, sample_ys = lons, lats

            # Handle potential NaNs in transformed coordinates
            mask = ~(np.isnan(sample_xs) | np.isnan(sample_ys))
            if not mask.all():
                 print(colored(f"   [!] Warning: {np.count_nonzero(~mask)} centroids projected to NaN. Skipping.", "yellow"))

            # Batch sample using rasterio — ultra-efficient
            coords = list(zip(sample_xs[mask], sample_ys[mask]))  # rasterio expects (x, y)
            samples = list(src.sample(coords))

            # Map samples back to pop_arr
            valid_indices = np.where(mask)[0]
            for i, val in enumerate(samples):
                v = val[0]
                if v is not None and not np.isnan(v) and v > 0:
                    pop_arr[valid_indices[i]] = v
    except Exception as e:
        print(colored(f"   [!] Rasterio sampling failed: {e}.", "red", attrs=["bold"]))
        print(colored(f"   [!] This often happens if the .tif is corrupted (e.g. 404 HTML saved as .tif).", "yellow"))
        print(colored(f"   [!] Try deleting {raster_path} and re-running.", "cyan"))

    hex_gdf["pop_count"] = pop_arr

    total_pop = int(pop_arr.sum())
    print(colored(f"\n   ✔ Population enrichment complete.  "
                  f"Total pop in grid: {total_pop:,}", "green"))
    return hex_gdf


# ════════════════════════════════════════════════════════════════════
#  PILLAR 4 — Critical Infrastructure  (OSMnx)
# ════════════════════════════════════════════════════════════════════

def fetch_features_with_progress(bbox_tuple, tags, label):
    """
    Subdivides the bounding box into a 10x10 grid (100 sub-queries) and
    fetches OSM features with progress logging. Reuses the exact pattern
    from map_urban_features.py.
    """
    north, south, east, west = bbox_tuple
    n_splits = 10
    lats = np.linspace(south, north, n_splits + 1)
    lons = np.linspace(west, east, n_splits + 1)

    sub_bboxes = []
    for i in range(len(lats) - 1):
        for j in range(len(lons) - 1):
            # OSMnx 2.0+: (left, bottom, right, top) = (west, south, east, north)
            sub_box = (lons[j], lats[i], lons[j + 1], lats[i + 1])
            sub_bboxes.append(sub_box)

    gdfs = []
    total_boxes = len(sub_bboxes)
    print(colored(f"     {label}: Querying {total_boxes} spatial chunks...", "cyan"))
    sys.stdout.flush()

    for idx, sub_box in enumerate(sub_bboxes):
        if (idx + 1) % 20 == 0 or idx == 0:
            print(colored(f"     -> Progress: {idx + 1}/{total_boxes}", "cyan"))
            sys.stdout.flush()
        try:
            gdf = ox.features_from_bbox(bbox=sub_box, tags=tags)
            if not gdf.empty:
                gdfs.append(gdf)
        except Exception:
            pass

    if not gdfs:
        return gpd.GeoDataFrame()

    merged = pd.concat(gdfs)
    merged = merged[~merged.index.duplicated(keep="first")]
    return merged


def enrich_critical_infra(hex_gdf, bbox):
    """Pillar 4: Tag hexagons containing critical public infrastructure."""
    print(colored("\n═══════════════════════════════════════════════════════", "cyan"))
    print(colored("  PILLAR 4 — Critical Infrastructure  (OSMnx)", "cyan", attrs=["bold"]))
    print(colored("═══════════════════════════════════════════════════════\n", "cyan"))

    if not HAS_OSMNX:
        print(colored("   [!] osmnx not installed. Skipping critical infra.", "yellow"))
        hex_gdf["is_critical"] = np.int8(0)
        return hex_gdf

    ox.settings.use_cache = True
    ox.settings.log_console = False
    ox.settings.max_query_area_size = 250_000_000_000
    ox.settings.timeout = 600

    tags_critical = {
        "amenity": ["hospital", "fire_station", "police"],
        "power": "plant",
    }
    bbox_tuple = (bbox["north"], bbox["south"], bbox["east"], bbox["west"])

    hex_gdf["is_critical"] = np.int8(0)

    try:
        critical_features = fetch_features_with_progress(
            bbox_tuple, tags_critical, "Critical Amenities"
        )

        if not critical_features.empty:
            if critical_features.crs != hex_gdf.crs:
                critical_features = critical_features.to_crs(hex_gdf.crs)

            joined = gpd.sjoin(
                hex_gdf, critical_features[["geometry"]], how="inner", predicate="intersects"
            )
            if "hex_id" in joined.columns:
                crit_ids = joined["hex_id"].unique()
                hex_gdf.loc[hex_gdf["hex_id"].isin(crit_ids), "is_critical"] = np.int8(1)

            count = int(hex_gdf["is_critical"].sum())
            print(colored(f"\n   ✔ Critical infra enrichment complete.  "
                          f"Tagged hexagons: {count}", "green"))
        else:
            print(colored("   ℹ️  No critical amenity features found.", "cyan"))

    except Exception as e:
        print(colored(f"   [!] OSMnx critical infra query failed: {e}", "yellow"))

    return hex_gdf


# ════════════════════════════════════════════════════════════════════
#  ORCHESTRATOR
# ════════════════════════════════════════════════════════════════════

def map_advanced_features(city_key):
    print(colored(f"\n🔬 UrbanFlow Advanced Static Feature Mapper: {city_key.upper()}", "cyan", attrs=["bold"]))
    print(colored("=" * 60, "cyan"))

    # ── Config & Load ──
    cities_config = load_config()
    if city_key not in cities_config:
        sys.exit(colored(f"Error: '{city_key}' not in configs.", "red"))

    bbox = cities_config[city_key]["bbox"]
    hex_path = DATA_RAW_DIR / city_key / f"{city_key}_hex_grid.geojson"
    if not hex_path.exists():
        sys.exit(colored(f"Error: {hex_path.name} not found. Run generate_hex_grid.py first.", "red"))

    print(f"   📂 Loading hex grid: {hex_path.name}")
    hex_gdf = gpd.read_file(hex_path)
    print(f"   🗺️  Hexagons loaded: {len(hex_gdf):,}")

    # ── Execute Pillars ──
    hex_gdf = enrich_soil(hex_gdf, city_key)
    hex_gdf = enrich_satellite(hex_gdf, bbox)
    hex_gdf = enrich_population(hex_gdf, city_key)
    hex_gdf = enrich_critical_infra(hex_gdf, bbox)

    # ── Save Enriched GeoJSON ──
    output_path = DATA_RAW_DIR / city_key / f"{city_key}_hex_grid_enriched.geojson"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(colored(f"\n💾 Saving enriched GeoJSON → {output_path.name}", "green"))
    sys.stdout.flush()
    hex_gdf.to_file(output_path, driver="GeoJSON")

    out_size = os.path.getsize(output_path) / (1024 * 1024)
    print(colored(f"   ✔ Saved: {output_path.name} ({out_size:.2f} MB)", "green"))

    # ── Final Audit Report ──
    print(colored("\n" + "=" * 60, "yellow"))
    print(colored("  📊  FINAL AUDIT REPORT", "yellow", attrs=["bold"]))
    print(colored("=" * 60, "yellow"))

    # Soil
    if "soil_group" in hex_gdf.columns:
        group_names = {1: "A (Sandy)", 2: "B (Loamy)", 3: "C (Silty)", 4: "D (Clay)"}
        dominant = int(hex_gdf["soil_group"].mode().iloc[0])
        for g in sorted(hex_gdf["soil_group"].unique()):
            cnt = int((hex_gdf["soil_group"] == g).sum())
            print(f"   Soil Group {group_names.get(g, g)}: {cnt} hexagons")
        print(colored(f"   → Dominant Soil Group for {city_key}: {group_names.get(dominant, dominant)}", "yellow", attrs=["bold"]))

    # Population
    if "pop_count" in hex_gdf.columns:
        total_pop = int(hex_gdf["pop_count"].sum())
        print(colored(f"   → Total Estimated Population: {total_pop:,}", "yellow", attrs=["bold"]))

    # Critical Infra
    if "is_critical" in hex_gdf.columns:
        crit = int(hex_gdf["is_critical"].sum())
        print(colored(f"   → Critical Infrastructure Hexagons: {crit}", "yellow", attrs=["bold"]))

    # Satellite
    if "ndvi_mean" in hex_gdf.columns:
        valid_ndvi = hex_gdf["ndvi_mean"].notna().sum()
        valid_ndbi = hex_gdf["ndbi_mean"].notna().sum()
        print(f"   Satellite NDVI valid: {valid_ndvi}/{len(hex_gdf)}")
        print(f"   Satellite NDBI valid: {valid_ndbi}/{len(hex_gdf)}")

    print(colored("\n✅ Phase 3.0: Advanced Static Feature Mapping Complete.\n", "green", attrs=["bold"]))


def main():
    parser = argparse.ArgumentParser(
        description="UrbanFlow — Research-Grade Advanced Static Feature Mapper"
    )
    parser.add_argument("--city", required=True, help="City key (e.g., bengaluru)")
    args = parser.parse_args()
    map_advanced_features(args.city.lower())


if __name__ == "__main__":
    main()
