"""
UrbanFlow Hydrologic Hazard Engine  (Steps 43-48)
──────────────────────────────────────────────────
Translates raw meteorological rain + soil-moisture into physically
grounded standing-water hazards using the SCS-CN method.

🏗 Compute requirement:  **Heavy CPU** (large matrix math, year-by-year).
                         No GPU needed for this step.

Inputs
------
- data/processed/{city}/weather_high_res/{city}_hourly_weather_nodes.parquet
      cols: timestamp, hex_id, precipitation_mm, soil_moisture_0_to_7cm

- data/processed/{city}/{city}_static_features.parquet   (or enriched grid)
      cols: hex_id, curve_number

Outputs
-------
- data/hydrologic_components/{source}/hazard_{YYYY}.parquet
      cols: timestamp, hex_id, runoff_mm, residual_water_mm, flood_label

Usage
-----
    python data_pipeline/hazard_engine.py --city bengaluru --source openmeteo
    python data_pipeline/hazard_engine.py --city bengaluru --source imerg
"""

import argparse
import gc
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

# ── repo-local imports ──
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config_utils import get_data_dir

# ──────────────── Physical constants ────────────────
# Default Residual Decay λ — represents municipal drain clearance rate.
# 0.75 means 75 % of previous standing water remains after one hour.
DEFAULT_DECAY_LAMBDA = 0.75

# Initial Abstraction coefficient (standard SCS value)
IA_COEFFICIENT = 0.2

# Hard clamp on residual water to prevent infinite accumulation (mm)
MAX_RESIDUAL_MM = 500.0

# Flood label threshold — 95th percentile of residual_water column
FLOOD_PERCENTILE = 0.95


# ──────────────── SCS-CN physics ────────────────

def compute_dynamic_retention(cn: np.ndarray, soil_moisture: np.ndarray) -> np.ndarray:
    """
    Dynamic S (max soil retention in mm).

    Base formula: S_base = 25400/CN - 254
    We scale S down linearly by soil_moisture (normalised 0‒1)
    so saturated soil absorbs almost nothing.
    """
    s_base = 25400.0 / np.clip(cn, 30, 98) - 254.0

    # Normalise soil moisture into 0-1; ERA5-Land 0-7cm is m³/m³ ∈ [0, ~0.5]
    sm_norm = np.clip(soil_moisture / 0.5, 0.0, 1.0)

    # Wet soil → smaller S → more runoff
    s_dyn = s_base * (1.0 - 0.8 * sm_norm)
    return np.maximum(s_dyn, 0.0)


def compute_runoff(precip: np.ndarray, s_dyn: np.ndarray) -> np.ndarray:
    """
    SCS-CN surface runoff depth  Q (mm).

    If P > Ia : Q = (P - Ia)^2 / (P - Ia + S)
    Else      : Q = 0
    """
    ia = IA_COEFFICIENT * s_dyn
    excess = precip - ia
    q = np.where(
        excess > 0,
        (excess ** 2) / (excess + s_dyn + 1e-9),   # +eps to avoid /0
        0.0,
    )
    return q


def compute_residual(runoff: np.ndarray,
                     decay: float = DEFAULT_DECAY_LAMBDA) -> np.ndarray:
    """
    Standing-water accumulation with decay (vectorised over hexes, sequential over time).

    W_t = clamp(λ * W_{t-1} + Q_t, 0, MAX_RESIDUAL_MM)

    Parameters
    ----------
    runoff : (T, N) array – runoff_mm per timestep × hex
    decay  : float – fraction of water retained from previous hour

    Returns
    -------
    residual : (T, N) array – standing water mm
    """
    T, N = runoff.shape
    residual = np.zeros_like(runoff)
    prev = np.zeros(N, dtype=np.float32)
    for t in range(T):
        prev = np.clip(decay * prev + runoff[t], 0.0, MAX_RESIDUAL_MM)
        residual[t] = prev
    return residual


# ──────────────── Per-year processor ────────────────

def process_year(
    weather_df: pd.DataFrame,
    cn_lookup: pd.Series,
    year: int,
    output_dir: Path,
    source: str,
    decay: float = DEFAULT_DECAY_LAMBDA,
):
    """Process a single calendar year to produce hazard labels.

    This function intentionally operates on a single year to keep
    peak RAM under ~4 GB on Colab.
    """
    print(f"  ⚡ Processing {year} … ", end="", flush=True)

    df = weather_df[weather_df["timestamp"].dt.year == year].copy()
    if df.empty:
        print("no data, skipping.")
        return

    # Pivot: rows = timestamp, cols = hex_id
    ts_index = sorted(df["timestamp"].unique())
    hex_ids  = sorted(df["hex_id"].unique())

    # Build aligned matrices  (T × N)
    precip_mat = (
        df.pivot(index="timestamp", columns="hex_id", values="precipitation_mm")
        .reindex(index=ts_index, columns=hex_ids)
        .fillna(0.0)
        .values
        .astype(np.float32)
    )

    sm_col = "soil_moisture_0_to_7cm" if "soil_moisture_0_to_7cm" in df.columns else "soil_moisture"
    sm_mat = (
        df.pivot(index="timestamp", columns="hex_id", values=sm_col)
        .reindex(index=ts_index, columns=hex_ids)
        .fillna(method="ffill", limit=6)  # forward-fill up to 6 h
        .fillna(0.0)
        .values
        .astype(np.float32)
    )

    # CN vector aligned to hex_ids
    cn_vec = cn_lookup.reindex(hex_ids).fillna(80).values.astype(np.float32)

    # Physics
    S   = compute_dynamic_retention(cn_vec[np.newaxis, :], sm_mat)   # (T, N)
    Q   = compute_runoff(precip_mat, S)                               # (T, N)
    W   = compute_residual(Q, decay=decay)                            # (T, N)

    # Flatten back to long-form
    out = pd.DataFrame({
        "timestamp": np.repeat(ts_index, len(hex_ids)),
        "hex_id": np.tile(hex_ids, len(ts_index)),
        "runoff_mm": Q.ravel(),
        "residual_water_mm": W.ravel(),
    })

    # Save before labelling (labels are dataset-global, computed in Step 48)
    out_path = output_dir / f"hazard_{year}.parquet"
    out.to_parquet(out_path, index=False, engine="pyarrow")
    print(f"saved → {out_path.name}  ({len(out):,} rows)")

    # Free memory explicitly
    del df, precip_mat, sm_mat, S, Q, W, out
    gc.collect()


# ──────────────── Label generation (Step 48) ────────────────

def generate_labels(output_dir: Path):
    """Read all hazard_YYYY.parquet files, compute the 95th-percentile
    flood threshold, and append a `flood_label` column to each file."""
    files = sorted(output_dir.glob("hazard_*.parquet"))
    if not files:
        print("  ⚠️  No hazard files found – cannot generate labels.")
        return

    # First pass: collect residual_water statistics
    print("  📊 Computing 95th-percentile flood threshold (memory-safe) …")
    all_residual = []
    total_samples_collected = 0
    MAX_SAMPLES = 10_000_000  # Cap at 10M samples for percentile estimation

    for f in files:
        # We only need the residual column to compute the global threshold
        chunk = pq.read_table(f, columns=["residual_water_mm"]).to_pandas()
        # Only positive values matter for percentile
        pos = chunk["residual_water_mm"][chunk["residual_water_mm"] > 0].values.astype(np.float32)

        if len(pos) > 0:
            # If we already have enough samples, we subsample this year to keep total under cap
            if total_samples_collected > MAX_SAMPLES:
                # We already have enough data for a very stable P95 estimate
                pass
            else:
                all_residual.append(pos)
                total_samples_collected += len(pos)

        del chunk
        gc.collect()

    if not all_residual:
        print("  ⚠️  All residual water values are 0 – no floods detected.")
        return

    combined = np.concatenate(all_residual)

    # If we still have too much data after concatenation, sample it down
    if len(combined) > MAX_SAMPLES:
        print(f"     (Subsampling {len(combined):,} -> {MAX_SAMPLES:,} for P95 estimation)")
        combined = np.random.choice(combined, size=MAX_SAMPLES, replace=False)

    threshold = float(np.percentile(combined, FLOOD_PERCENTILE * 100))
    print(f"  🎯 Flood threshold (P{int(FLOOD_PERCENTILE*100)}): {threshold:.2f} mm")
    del combined, all_residual
    gc.collect()

    # Second pass: label & overwrite
    for f in files:
        df = pd.read_parquet(f)
        df["flood_label"] = (df["residual_water_mm"] >= threshold).astype(int)
        df.to_parquet(f, index=False, engine="pyarrow")
        flood_hours = df["flood_label"].sum()
        print(f"    {f.name}: {flood_hours:,} flood-hours labelled")
        del df
        gc.collect()


# ──────────────── CLI entry-point ────────────────

def main():
    parser = argparse.ArgumentParser(
        description="UrbanFlow SCS-CN Hazard Engine (Phase 5)"
    )
    parser.add_argument("--city", required=True)
    parser.add_argument("--source", default="openmeteo",
                        choices=["openmeteo", "imerg"])
    parser.add_argument("--decay", type=float, default=DEFAULT_DECAY_LAMBDA,
                        help="Residual water decay factor λ (default 0.75)")
    args = parser.parse_args()

    city = args.city.lower()
    data_dir = get_data_dir()

    # ── Resolve inputs ──
    weather_path = (
        data_dir / "processed" / city / "weather_high_res"
        / f"{city}_hourly_weather_nodes.parquet"
    )
    # Static features – try enriched grid first, fall back to static parquet
    static_path = data_dir / "processed" / city / f"{city}_static_features.parquet"
    if not static_path.exists():
        static_path = data_dir / "raw" / city / f"{city}_hex_grid_enriched.geojson"

    for p in [weather_path, static_path]:
        if not p.exists():
            print(f"❌ Required input missing: {p}")
            sys.exit(1)

    # ── Load static CN lookup ──
    import geopandas as gpd
    if str(static_path).endswith(".geojson"):
        static_df = gpd.read_file(static_path)
    else:
        static_df = pd.read_parquet(static_path)

    if "curve_number" not in static_df.columns:
        print("⚠️  'curve_number' not found in static features – using default CN=80")
        static_df["curve_number"] = 80.0

    cn_lookup = static_df.set_index("hex_id")["curve_number"]

    # ── Load weather ──
    print(f"📂 Loading weather matrix: {weather_path.name}")
    weather_df = pd.read_parquet(weather_path)
    weather_df["timestamp"] = pd.to_datetime(weather_df["timestamp"])

    # ── Output dir ──
    output_dir = data_dir / "hydrologic_components" / args.source
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Year-by-year processing ──
    years = sorted(weather_df["timestamp"].dt.year.unique())
    print(f"🗓  Years to process: {years[0]} → {years[-1]}  ({len(years)} years)")

    for y in years:
        out_path = output_dir / f"hazard_{y}.parquet"
        if out_path.exists():
            print(f"  ↪ Year {y} already processed (CACHED). Skipping.")
            continue
        process_year(weather_df, cn_lookup, y, output_dir,
                     source=args.source, decay=args.decay)

    # ── Generate flood labels (Step 48) ──
    print("\n🏷  Generating binary flood labels …")
    generate_labels(output_dir)

    print("\n✅ Hazard Engine complete.")


if __name__ == "__main__":
    main()
