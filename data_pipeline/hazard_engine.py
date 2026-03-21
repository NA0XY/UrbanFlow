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
- data/hydrologic_components/{city}/{source}/hazard_{YYYY}.parquet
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
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm.auto import tqdm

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
                     prev_state: np.ndarray = None,
                     decay: float = DEFAULT_DECAY_LAMBDA) -> tuple[np.ndarray, np.ndarray]:
    """
    Standing-water accumulation with decay (vectorised over hexes, sequential over time).

    W_t = clamp(λ * W_{t-1} + Q_t, 0, MAX_RESIDUAL_MM)

    Parameters
    ----------
    runoff : (T, N) array – runoff_mm per timestep × hex
    prev_state : (N,) array – standing water mm from previous chunk
    decay  : float – fraction of water retained from previous hour

    Returns
    -------
    residual : (T, N) array – standing water mm
    final_state : (N,) array – last row of residual
    """
    T, N = runoff.shape
    residual = np.zeros_like(runoff)

    if prev_state is not None:
        prev = prev_state.astype(np.float32)
    else:
        prev = np.zeros(N, dtype=np.float32)

    for t in range(T):
        prev = np.clip(decay * prev + runoff[t], 0.0, MAX_RESIDUAL_MM)
        residual[t] = prev
    return residual, prev


def forward_fill_nan_limit(matrix: np.ndarray, limit: int) -> np.ndarray:
    """Forward-fill NaNs down each column up to a fixed gap length."""
    filled = matrix.astype(np.float32, copy=True)
    last_seen = np.full(filled.shape[1], np.nan, dtype=np.float32)
    gap_len = np.zeros(filled.shape[1], dtype=np.int32)

    for row_idx in range(filled.shape[0]):
        row = filled[row_idx]
        valid = ~np.isnan(row)

        if valid.any():
            last_seen[valid] = row[valid]
            gap_len[valid] = 0

        missing = ~valid
        fillable = missing & ~np.isnan(last_seen) & (gap_len < limit)
        if fillable.any():
            row[fillable] = last_seen[fillable]

        gap_len[missing] += 1

    return filled


def _normalize_weather_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Restore parquet index levels like timestamp/weather_node_id as columns."""
    if "timestamp" in df.columns:
        return df

    if isinstance(df.index, pd.MultiIndex):
        index_names = [name for name in df.index.names if name is not None]
        if "timestamp" in index_names or "weather_node_id" in index_names:
            return df.reset_index()

    if df.index.name in {"timestamp", "weather_node_id"}:
        return df.reset_index()

    return df


def _load_hex_weather_slice(
    weather_path: Path,
    mapping_path: Path,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
) -> pd.DataFrame:
    """
    Load a monthly weather slice and project node-level rows onto hexagons.
    Supports parquet files where timestamp/weather_node_id were stored as index levels.
    """
    table = pq.read_table(
        weather_path,
        filters=[("timestamp", ">=", start_ts), ("timestamp", "<", end_ts)],
    )
    df = _normalize_weather_frame(table.to_pandas())
    del table

    if df.empty:
        return df

    if "timestamp" not in df.columns:
        raise KeyError("timestamp")

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    if "hex_id" in df.columns:
        return df

    if "weather_node_id" not in df.columns:
        raise KeyError("weather_node_id")

    mapping_df = pd.read_parquet(
        mapping_path,
        columns=["hex_id", "weather_node_id"],
    ).drop_duplicates(subset=["hex_id"])

    merged = mapping_df.merge(df, on="weather_node_id", how="left", copy=False)
    merged.drop(columns=["weather_node_id"], inplace=True, errors="ignore")
    merged.dropna(subset=["timestamp"], inplace=True)
    return merged


# ──────────────── Per-year processor ────────────────

def process_year(
    weather_path: Path,
    mapping_path: Path,
    cn_lookup: pd.Series,
    year: int,
    output_dir: Path,
    source: str,
    decay: float = DEFAULT_DECAY_LAMBDA,
):
    """Process a single calendar year to produce hazard labels
    by chunking into months to keep RAM low.
    """
    print(f"  ⚡ Processing {year} … ")

    # Create temp directory for monthly shards
    temp_dir = output_dir / f".temp_{year}"
    temp_dir.mkdir(parents=True, exist_ok=True)

    prev_state = None
    all_months = range(1, 13)

    # Parquet schema for hazard results
    hazard_schema = pa.schema([
        pa.field("timestamp", pa.timestamp("us", tz="UTC")),
        pa.field("hex_id", pa.string()),
        pa.field("runoff_mm", pa.float32()),
        pa.field("residual_water_mm", pa.float32()),
    ])

    pbar_month = tqdm(all_months, desc=f"       🗓  {year}", unit="month", leave=False)

    for month in pbar_month:
        pbar_month.set_postfix({"month": f"{month:02d}"})

        # 1. Load only this month's weather via PyArrow filtering
        start_ts = pd.Timestamp(f"{year}-{month:02d}-01", tz="UTC")
        if month == 12:
            end_ts = pd.Timestamp(f"{year+1}-01-01", tz="UTC")
        else:
            end_ts = pd.Timestamp(f"{year}-{month+1:02d}-01", tz="UTC")

        try:
            df = _load_hex_weather_slice(weather_path, mapping_path, start_ts, end_ts)
        except Exception as e:
            print(f"skipped (error reading: {e})", flush=True)
            continue

        if df.empty:
            print("no data, skipped.", flush=True)
            del df
            continue

        # 2. Pivot: rows = timestamp, cols = hex_id
        ts_index = sorted(df["timestamp"].unique())
        hex_ids  = sorted(df["hex_id"].unique())

        precip_df = df[["timestamp", "hex_id", "precipitation_mm"]].copy()
        precip_df["precipitation_mm"] = pd.to_numeric(
            precip_df["precipitation_mm"], errors="coerce"
        )
        precip_mat = (
            precip_df.pivot_table(
                index="timestamp",
                columns="hex_id",
                values="precipitation_mm",
                aggfunc="first",
            )
            .reindex(index=ts_index, columns=hex_ids)
            .fillna(0.0)
            .to_numpy(dtype=np.float32)
        )

        sm_col = "soil_moisture_0_to_7cm" if "soil_moisture_0_to_7cm" in df.columns else "soil_moisture"
        sm_df = df[["timestamp", "hex_id", sm_col]].copy()
        sm_df[sm_col] = pd.to_numeric(sm_df[sm_col], errors="coerce")
        sm_pivot = (
            sm_df.pivot_table(
                index="timestamp",
                columns="hex_id",
                values=sm_col,
                aggfunc="first",
            )
            .reindex(index=ts_index, columns=hex_ids)
        )
        sm_mat = forward_fill_nan_limit(sm_pivot.to_numpy(dtype=np.float32), limit=6)
        np.nan_to_num(sm_mat, copy=False, nan=0.0)

        # 3. CN vector aligned to hex_ids
        cn_vec = cn_lookup.reindex(hex_ids).fillna(80).values.astype(np.float32)

        # 4. Physics
        S = compute_dynamic_retention(cn_vec[np.newaxis, :], sm_mat)
        Q = compute_runoff(precip_mat, S)
        W, prev_state = compute_residual(Q, prev_state=prev_state, decay=decay)

        # 5. Flatten to long-form and cache shard
        out = pd.DataFrame({
            "timestamp": np.repeat(ts_index, len(hex_ids)),
            "hex_id": np.tile(hex_ids, len(ts_index)),
            "runoff_mm": Q.ravel(),
            "residual_water_mm": W.ravel(),
        })

        month_path = temp_dir / f"hazard_{year}_{month:02d}.parquet"
        out.to_parquet(month_path, index=False, engine="pyarrow")
        print(f"done ({len(out):,} rows)", flush=True)

        # 6. Aggressive cleanup
        del df, precip_df, sm_df, sm_pivot, precip_mat, sm_mat, S, Q, W, out
        gc.collect()

    # 7. Final Stream-Merge for the year
    out_path = output_dir / f"hazard_{year}.parquet"
    monthly_files = sorted(temp_dir.glob(f"hazard_{year}_*.parquet"))

    if not monthly_files:
        print(f"  ⚠️  No hazard data produced for {year}.")
        return

    print(f"    📦 Merging {len(monthly_files)} months into {out_path.name} … ", end="")
    writer = None
    for f in monthly_files:
        table = pq.read_table(f)
        if writer is None:
            writer = pq.ParquetWriter(out_path, table.schema, compression="snappy")
        writer.write_table(table)
        f.unlink()  # delete shard after write

    if writer:
        writer.close()
    temp_dir.rmdir()
    print("done.")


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
    mapping_path = (
        data_dir / "processed" / city / "weather_high_res"
        / f"{city}_hex_weather_mapping.parquet"
    )
    # Static features – try enriched grid first, fall back to static parquet
    static_path = data_dir / "processed" / city / f"{city}_static_features.parquet"
    if not static_path.exists():
        static_path = data_dir / "raw" / city / f"{city}_hex_grid_enriched.geojson"

    for p in [weather_path, mapping_path, static_path]:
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
    print(f"📂 Scanning weather matrix: {weather_path.name}")
    import pyarrow.compute as pc
    # Use PyArrow to get unique years without loading the entire file
    ts_table = pq.read_table(weather_path, columns=["timestamp"])
    years = sorted(pc.year(ts_table["timestamp"]).unique().to_pylist())
    del ts_table
    gc.collect()

    # ── Output dir ──
    output_dir = data_dir / "hydrologic_components" / city / args.source
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Year-by-year processing ──
    print(f"🗓  Years to process: {years[0]} → {years[-1]}  ({len(years)} years)")

    for y in years:
        out_path = output_dir / f"hazard_{y}.parquet"
        if out_path.exists():
            print(f"  ↪ Year {y} already processed (CACHED). Skipping.")
            continue
        process_year(weather_path, mapping_path, cn_lookup, y, output_dir,
                     source=args.source, decay=args.decay)

    # ── Generate flood labels (Step 48) ──
    print("\n🏷  Generating binary flood labels …")
    generate_labels(output_dir)

    print("\n✅ Hazard Engine complete.")


if __name__ == "__main__":
    main()
