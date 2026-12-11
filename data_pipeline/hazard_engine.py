"""
UrbanFlow Hydrologic Hazard Engine (with continuous physics, routing, and municipal drainage)
────────────────────────────────────────────────────────────────────────────────────────────
Implements a continuous accumulation and routing bucket model:
  - Fresh rain is added to existing standing water.
  - Ground absorption is continuous (no hourly reset).
  - All surface excess is routed downstream along directed edges.
  - Decay: fractional natural loss + fixed municipal drain rate (from config).
"""

import argparse
import concurrent.futures
import gc
import json
import multiprocessing
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from tqdm.auto import tqdm

# ── repo-local imports ──
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config_utils import get_data_dir

# ──────────────── Physical constants ────────────────
DEFAULT_DECAY_LAMBDA = 0.75
MAX_RESIDUAL_MM = 500.0
ROUTING_FRACTION = 0.85
CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.yaml"


def get_available_cpu_count() -> int:
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)

DEFAULT_MAX_WORKERS = get_available_cpu_count()


def iso_utc_now() -> str:
    return pd.Timestamp.utcnow().isoformat()


def make_run_id() -> str:
    return pd.Timestamp.utcnow().strftime("%Y%m%dT%H%M%S%fZ")


def append_runtime_record(
    log_paths: Union[Path, list[Path], tuple[Path, ...]],
    record: dict,
) -> None:
    if isinstance(log_paths, Path):
        targets = [log_paths]
    else:
        targets = list(log_paths)
    for log_path in targets:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=True) + "\n")


# ──────────────── Physics helpers ────────────────

def compute_dynamic_retention(cn: np.ndarray, soil_moisture: np.ndarray) -> np.ndarray:
    """
    Smoothly transitions CN based on soil saturation (0.0 to 1.0).
    As soil saturates, CN approaches 99 (concrete/fully saturated).
    """
    sm_norm = np.clip(soil_moisture / 0.5, 0.0, 1.0)
    dynamic_cn = cn + (99.0 - cn) * sm_norm
    dynamic_cn = np.clip(dynamic_cn, 30.0, 99.0)
    # Storage capacity S (mm)
    s_dyn = 25400.0 / dynamic_cn - 254.0
    return np.maximum(s_dyn, 0.0)


def forward_fill_nan_limit(matrix: np.ndarray, limit: int) -> np.ndarray:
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


# ──────────────── Spatial Routing ────────────────

def precompute_routing_fractions(edge_index: np.ndarray, slopes: np.ndarray, num_nodes: int) -> dict:
    from collections import defaultdict
    out_edges = defaultdict(list)
    src = edge_index[0]
    dst = edge_index[1]
    for i, s in enumerate(src):
        out_edges[s].append((dst[i], slopes[i]))
    fractions = {}
    for s, edges in out_edges.items():
        total_slope = sum(e[1] for e in edges)
        if total_slope > 0:
            fractions[s] = [(e[0], e[1] / total_slope) for e in edges]
        else:
            frac = 1.0 / len(edges) if edges else 0.0
            fractions[s] = [(e[0], frac) for e in edges]
    return fractions


# ──────────────── Data loading helpers ────────────────

def _normalize_weather_frame(df: pd.DataFrame) -> pd.DataFrame:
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
    table = pq.read_table(
        weather_path,
        filters=[("timestamp", ">=", start_ts), ("timestamp", "<", end_ts)],
    )
    df = _normalize_weather_frame(table.to_pandas())
    del table
    if df.empty:
        return df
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


# ──────────────── Per‑year processor (new physics) ────────────────

def process_year(
    weather_path: Path,
    mapping_path: Path,
    cn_lookup: pd.Series,
    year: int,
    output_dir: Path,
    source: str,
    decay: float = DEFAULT_DECAY_LAMBDA,
    show_progress: bool = True,
    edge_index: Optional[np.ndarray] = None,
    edge_attr: Optional[np.ndarray] = None,
    routing_frac: float = ROUTING_FRACTION,
) -> dict:
    year_started_at = iso_utc_now()
    year_started = time.perf_counter()
    pid = os.getpid()

    if show_progress:
        print(f"  ⚡ Processing {year} … ")

    temp_dir = output_dir / f".temp_{year}"
    temp_dir.mkdir(parents=True, exist_ok=True)

    prev_state = None
    all_months = range(1, 13)
    month_timings = []
    rows_written = 0

    hazard_schema = pa.schema([
        pa.field("timestamp", pa.timestamp("us", tz="UTC")),
        pa.field("hex_id", pa.string()),
        pa.field("runoff_mm", pa.float32()),
        pa.field("residual_water_mm", pa.float32()),
    ])

    # Load municipal drainage rate from config
    municipal_drain_rate = 5.0
    if CONFIG_PATH.exists():
        try:
            with open(CONFIG_PATH) as f:
                config = yaml.safe_load(f)
            municipal_drain_rate = config.get('hydrology', {}).get('municipal_drain_rate_mm', 5.0)
        except Exception:
            pass
    if show_progress:
        print(f"   Municipal drain rate: {municipal_drain_rate} mm/hr")

    # Pre‑compute routing fractions if graph provided
    fractions = None
    if edge_index is not None and edge_attr is not None and edge_index.shape[1] > 0:
        slopes = edge_attr.flatten()
        fractions = precompute_routing_fractions(edge_index, slopes, len(cn_lookup))
        if show_progress:
            print(f"    Routing enabled: {len(fractions)} source nodes with downstream edges.")

    month_iter = (
        tqdm(all_months, desc=f"       🗓  {year}", unit="month", leave=False)
        if show_progress else all_months
    )

    for month in month_iter:
        month_started_at = iso_utc_now()
        month_started = time.perf_counter()
        month_record = {
            "month": f"{month:02d}",
            "started_at": month_started_at,
        }
        if show_progress:
            month_iter.set_postfix({"month": f"{month:02d}"})

        start_ts = pd.Timestamp(f"{year}-{month:02d}-01", tz="UTC")
        if month == 12:
            end_ts = pd.Timestamp(f"{year+1}-01-01", tz="UTC")
        else:
            end_ts = pd.Timestamp(f"{year}-{month+1:02d}-01", tz="UTC")

        try:
            df = _load_hex_weather_slice(weather_path, mapping_path, start_ts, end_ts)
        except Exception as e:
            month_record.update({
                "status": "read_error",
                "error": str(e),
                "finished_at": iso_utc_now(),
                "duration_seconds": round(time.perf_counter() - month_started, 3),
            })
            month_timings.append(month_record)
            if show_progress:
                print(f"skipped (error reading: {e})", flush=True)
            continue

        if df.empty:
            month_record.update({
                "status": "no_data",
                "rows_written": 0,
                "finished_at": iso_utc_now(),
                "duration_seconds": round(time.perf_counter() - month_started, 3),
            })
            month_timings.append(month_record)
            if show_progress:
                print("no data, skipped.", flush=True)
            del df
            continue

        # 1. Pivot precipitation and soil moisture
        ts_index = sorted(df["timestamp"].unique())
        hex_ids = sorted(df["hex_id"].unique())

        precip_df = df[["timestamp", "hex_id", "precipitation_mm"]].copy()
        precip_df["precipitation_mm"] = pd.to_numeric(precip_df["precipitation_mm"], errors="coerce")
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

        # 2. CN vector aligned to hex_ids
        cn_vec = cn_lookup.reindex(hex_ids).fillna(80).values.astype(np.float32)

        # 3. NEW PHYSICS LOOP: Continuous Accumulation + Routing
        T, N_hex = precip_mat.shape
        W_matrix = np.zeros((T, N_hex), dtype=np.float32)

        if prev_state is None:
            prev_state = np.zeros(N_hex, dtype=np.float32)

        # Pre‑compute node index mapping for routing (if fractions exist)
        if fractions is not None:
            full_index = cn_lookup.index
            hex_to_full = {h: i for i, h in enumerate(full_index)}
            current_positions = np.array([hex_to_full[h] for h in hex_ids], dtype=np.int64)
            full_N = len(full_index)

        for t in range(T):
            # 1. Current soil retention capacity (depends on soil moisture at this hour)
            S_t = compute_dynamic_retention(cn_vec, sm_mat[t])   # (N_hex,)

            # 2. Total water on surface = previous standing water + fresh rain
            available_water = prev_state + precip_mat[t]         # (N_hex,)

            # 3. Ground absorption (continuous abstraction, no reset)
            absorbed = np.minimum(available_water, 0.2 * S_t)

            # 4. Surface excess (water that can flow)
            surface_excess = available_water - absorbed

            # 5. Route the ENTIRE surface excess (not just fresh rain)
            if fractions is not None:
                full_excess = np.zeros(full_N, dtype=np.float32)
                full_excess[current_positions] = surface_excess

                routed_full = np.zeros_like(full_excess)

                for src, dst_fracs in fractions.items():
                    vol = full_excess[src]
                    if vol > 0:
                        routed_full[src] += (1.0 - routing_frac) * vol
                        for dst, frac in dst_fracs:
                            routed_full[dst] += routing_frac * frac * vol

                final_water = routed_full[current_positions]
            else:
                final_water = surface_excess

            # 6. Apply decay: fractional natural loss + fixed municipal drain
            drained = (final_water * decay) - municipal_drain_rate
            prev_state = np.clip(drained, 0.0, MAX_RESIDUAL_MM)

            # 7. Store the residual for this timestep
            W_matrix[t] = prev_state

        # After the loop, W_matrix is the new residual water matrix
        W = W_matrix

        # 8. Flatten and write month shard
        out = pd.DataFrame({
            "timestamp": np.repeat(ts_index, len(hex_ids)),
            "hex_id": np.tile(hex_ids, len(ts_index)),
            "runoff_mm": np.zeros_like(W.ravel()),   # not used anymore; keep for compatibility
            "residual_water_mm": W.ravel(),
        })
        rows_written += len(out)

        month_path = temp_dir / f"hazard_{year}_{month:02d}.parquet"
        out.to_parquet(month_path, index=False, engine="pyarrow")
        month_record.update({
            "status": "completed",
            "rows_written": int(len(out)),
            "finished_at": iso_utc_now(),
            "duration_seconds": round(time.perf_counter() - month_started, 3),
        })
        month_timings.append(month_record)
        if show_progress:
            print(f"done ({len(out):,} rows)", flush=True)

        # Aggressive cleanup
        del df, precip_df, sm_df, sm_pivot, precip_mat, sm_mat, S_t, available_water, absorbed, surface_excess, out, W
        gc.collect()

    # 9. Final Stream‑Merge for the year
    out_path = output_dir / f"hazard_{year}.parquet"
    monthly_files = sorted(temp_dir.glob(f"hazard_{year}_*.parquet"))
    if not monthly_files:
        if show_progress:
            print(f"  ⚠️  No hazard data produced for {year}.")
        return {
            "kind": "year",
            "year": year,
            "pid": pid,
            "status": "no_data",
            "rows_written": 0,
            "month_timings": month_timings,
            "started_at": year_started_at,
            "finished_at": iso_utc_now(),
            "duration_seconds": round(time.perf_counter() - year_started, 3),
            "output_path": None,
        }

    if show_progress:
        print(f"    📦 Merging {len(monthly_files)} months into {out_path.name} … ", end="")
    writer = None
    for f in monthly_files:
        table = pq.read_table(f)
        if writer is None:
            writer = pq.ParquetWriter(out_path, table.schema, compression="snappy")
        writer.write_table(table)
        f.unlink()
    if writer:
        writer.close()
    temp_dir.rmdir()
    if show_progress:
        print("done.")

    return {
        "kind": "year",
        "year": year,
        "pid": pid,
        "status": "completed",
        "rows_written": int(rows_written),
        "month_timings": month_timings,
        "started_at": year_started_at,
        "finished_at": iso_utc_now(),
        "duration_seconds": round(time.perf_counter() - year_started, 3),
        "output_path": str(out_path),
    }


# ──────────────── Label generation (physical threshold from config) ────────────────

def load_flood_threshold() -> float:
    """Load physical flood threshold from config.yaml."""
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, "r") as f:
            config = yaml.safe_load(f)
        target_key = config.get("hydrology", {}).get("target_label", "severe_flood_mm")
        threshold = config.get("hydrology", {}).get(target_key, 150.0)
        print(f"🎯 Using physical flood threshold: {threshold} mm (from {target_key})")
        return float(threshold)
    else:
        print("⚠️  config.yaml not found; using fallback threshold 150.0 mm")
        return 150.0


def generate_labels(output_dir: Path):
    """Read all hazard_YYYY.parquet files and add flood_label using physical threshold."""
    files = sorted([f for f in output_dir.glob("hazard_*.parquet") if not f.name.endswith(".tmp.parquet")])
    if not files:
        print("  ⚠️  No hazard files found – cannot generate labels.")
        return

    threshold = load_flood_threshold()
    print(f"  🎯 Labelling with physical threshold: {threshold} mm")

    for idx, f in enumerate(files):
        print(f"      -> Processing {f.name} ({idx+1}/{len(files)})...", flush=True)
        pf = pq.ParquetFile(f)
        base_fields = [field for field in pf.schema_arrow if field.name != "flood_label"]
        output_schema = pa.schema(base_fields + [pa.field("flood_label", pa.int8())])
        temp_path = f.with_name(f"{f.stem}.tmp.parquet")
        writer = None
        try:
            for batch in pf.iter_batches(batch_size=500_000):
                df_batch = pa.Table.from_batches([batch]).to_pandas()
                labels = (df_batch["residual_water_mm"].to_numpy(dtype=np.float32) >= threshold).astype(np.int8)
                df_batch["flood_label"] = labels
                table = pa.Table.from_pandas(df_batch, schema=output_schema, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(temp_path, output_schema, compression="snappy")
                writer.write_table(table)
                del df_batch, labels, table
                gc.collect()
        except Exception:
            if temp_path.exists():
                temp_path.unlink()
            raise
        finally:
            if writer:
                writer.close()
        if writer is None:
            print(f"    {f.name}: 0 flood‑hours labelled")
            gc.collect()
            continue
        temp_path.replace(f)
        print(f"    {f.name}: labelled")
        gc.collect()


# ──────────────── Parallel year runner ────────────────

def run_year_job(
    weather_path: Path,
    mapping_path: Path,
    cn_lookup: pd.Series,
    year: int,
    output_dir: Path,
    source: str,
    decay: float,
    show_progress: bool,
    edge_index: Optional[np.ndarray],
    edge_attr: Optional[np.ndarray],
    routing_frac: float,
) -> dict:
    started_at = iso_utc_now()
    started = time.perf_counter()
    try:
        record = process_year(
            weather_path=weather_path,
            mapping_path=mapping_path,
            cn_lookup=cn_lookup,
            year=year,
            output_dir=output_dir,
            source=source,
            decay=decay,
            show_progress=show_progress,
            edge_index=edge_index,
            edge_attr=edge_attr,
            routing_frac=routing_frac,
        )
        record["started_at"] = started_at
        record["finished_at"] = iso_utc_now()
        record["duration_seconds"] = round(time.perf_counter() - started, 3)
        return record
    except Exception as exc:
        return {
            "kind": "year",
            "year": year,
            "pid": os.getpid(),
            "status": "failed",
            "rows_written": 0,
            "month_timings": [],
            "started_at": started_at,
            "finished_at": iso_utc_now(),
            "duration_seconds": round(time.perf_counter() - started, 3),
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }


# ──────────────── CLI entry-point ────────────────

def main():
    parser = argparse.ArgumentParser(
        description="UrbanFlow Hazard Engine with continuous physics, routing, and municipal drainage"
    )
    parser.add_argument("--city", required=True)
    parser.add_argument("--source", default="openmeteo", choices=["openmeteo", "imerg"])
    parser.add_argument("--decay", type=float, default=DEFAULT_DECAY_LAMBDA,
                        help="Residual water decay factor λ (default 0.75)")
    parser.add_argument("--routing_frac", type=float, default=ROUTING_FRACTION,
                        help="Fraction of runoff routed downstream (0‑1, default 0.85)")
    parser.add_argument("--workers", type=int, default=DEFAULT_MAX_WORKERS,
                        help="Number of parallel year workers (default: CPU cores)")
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

    # ── Load graph edges for routing ──
    edge_path = data_dir / "processed" / city / f"{city}_surface_edges.parquet"
    edge_index = None
    edge_attr = None
    if edge_path.exists():
        edge_df = pd.read_parquet(edge_path)
        if {"source", "target"}.issubset(edge_df.columns) and "slope" in edge_df.columns:
            hex_to_idx = {h: i for i, h in enumerate(cn_lookup.index)}
            edge_df["src_idx"] = edge_df["source"].map(hex_to_idx)
            edge_df["dst_idx"] = edge_df["target"].map(hex_to_idx)
            edge_df = edge_df.dropna(subset=["src_idx", "dst_idx"])
            if not edge_df.empty:
                src = edge_df["src_idx"].values.astype(np.int64)
                dst = edge_df["dst_idx"].values.astype(np.int64)
                slope = edge_df["slope"].values.astype(np.float32)
                edge_index = np.stack([src, dst])
                edge_attr = slope.reshape(-1, 1)
                print(f"✅ Loaded {len(src)} directed edges for routing.")
            else:
                print("⚠️  No valid edges after mapping – routing disabled.")
        else:
            print("⚠️  surface_edges.parquet missing required columns (source, target, slope) – routing disabled.")
    else:
        print("⚠️  No surface_edges.parquet found – routing disabled.")

    # ── Determine years ──
    import pyarrow.compute as pc
    ts_table = pq.read_table(weather_path, columns=["timestamp"])
    years = sorted(pc.year(ts_table["timestamp"]).unique().to_pylist())
    del ts_table
    gc.collect()

    # ── Output dir ──
    output_dir = data_dir / "hydrologic_components" / city / args.source
    output_dir.mkdir(parents=True, exist_ok=True)
    runtime_log_path = output_dir / "hazard_runtime_log.jsonl"
    runtime_log_dir = output_dir / "hazard_runtime_logs"
    run_id = make_run_id()
    run_log_path = runtime_log_dir / f"hazard_runtime_{run_id}.jsonl"
    runtime_log_paths = [runtime_log_path, run_log_path]
    run_started_at = iso_utc_now()
    run_started = time.perf_counter()

    append_runtime_record(runtime_log_paths, {
        "kind": "run_start",
        "city": city,
        "source": args.source,
        "run_id": run_id,
        "workers": max(1, args.workers),
        "started_at": run_started_at,
    })

    # ── Process years in parallel (or sequential) ──
    years_to_process = []
    for y in years:
        out_path = output_dir / f"hazard_{y}.parquet"
        if out_path.exists():
            print(f"  ↪ Year {y} already processed (CACHED). Skipping.")
            append_runtime_record(runtime_log_paths, {
                "kind": "year",
                "city": city,
                "source": args.source,
                "run_id": run_id,
                "year": y,
                "status": "cached",
                "rows_written": 0,
                "started_at": iso_utc_now(),
                "finished_at": iso_utc_now(),
                "duration_seconds": 0.0,
                "output_path": str(out_path),
            })
            continue
        years_to_process.append(y)

    failures = []
    if args.workers > 1 and len(years_to_process) > 1:
        print(f"⚙️  Parallel year processing with {args.workers} workers.")
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=ctx,
        ) as executor:
            futures = {
                executor.submit(
                    run_year_job,
                    weather_path,
                    mapping_path,
                    cn_lookup,
                    y,
                    output_dir,
                    args.source,
                    args.decay,
                    False,
                    edge_index,
                    edge_attr,
                    args.routing_frac,
                ): y
                for y in years_to_process
            }
            pbar_years = tqdm(
                concurrent.futures.as_completed(futures),
                total=len(futures),
                desc="  🚀 Year Jobs",
                unit="year",
                leave=True,
            )
            for future in pbar_years:
                record = future.result()
                record["city"] = city
                record["source"] = args.source
                record["run_id"] = run_id
                append_runtime_record(runtime_log_paths, record)
                year = record["year"]
                status = record["status"]
                if status == "completed":
                    print(f"  ✅ Year {year} completed in {record['duration_seconds']:.1f}s ({record['rows_written']:,} rows)")
                elif status == "no_data":
                    print(f"  ⚠️  Year {year} had no hazard data.")
                elif status == "failed":
                    failures.append(record)
                    print(f"  ❌ Year {year} failed: {record.get('error', 'unknown error')}")
    else:
        for y in years_to_process:
            record = run_year_job(
                weather_path,
                mapping_path,
                cn_lookup,
                y,
                output_dir,
                args.source,
                args.decay,
                True,
                edge_index,
                edge_attr,
                args.routing_frac,
            )
            record["city"] = city
            record["source"] = args.source
            record["run_id"] = run_id
            append_runtime_record(runtime_log_paths, record)
            if record["status"] == "failed":
                failures.append(record)
                print(f"  ❌ Year {y} failed: {record.get('error', 'unknown error')}")
                break

    if failures:
        append_runtime_record(runtime_log_paths, {
            "kind": "run_end",
            "city": city,
            "source": args.source,
            "run_id": run_id,
            "workers": args.workers,
            "status": "failed",
            "started_at": run_started_at,
            "finished_at": iso_utc_now(),
            "duration_seconds": round(time.perf_counter() - run_started, 3),
            "failed_years": [f["year"] for f in failures],
        })
        print(f"\n❌ Hazard Engine aborted. Runtime log: {runtime_log_path}")
        print(f"📓 Run-specific log: {run_log_path}")
        sys.exit(1)

    # ── Generate flood labels (using physical threshold) ──
    print("\n🏷  Generating binary flood labels …")
    label_started_at = iso_utc_now()
    label_started = time.perf_counter()
    generate_labels(output_dir)
    append_runtime_record(runtime_log_paths, {
        "kind": "label_generation",
        "city": city,
        "source": args.source,
        "run_id": run_id,
        "status": "completed",
        "started_at": label_started_at,
        "finished_at": iso_utc_now(),
        "duration_seconds": round(time.perf_counter() - label_started, 3),
    })

    append_runtime_record(runtime_log_paths, {
        "kind": "run_end",
        "city": city,
        "source": args.source,
        "run_id": run_id,
        "workers": args.workers,
        "status": "completed",
        "started_at": run_started_at,
        "finished_at": iso_utc_now(),
        "duration_seconds": round(time.perf_counter() - run_started, 3),
    })

    print("\n✅ Hazard Engine complete.")
    print(f"📓 Runtime log: {runtime_log_path}")
    print(f"📓 Run-specific log: {run_log_path}")


if __name__ == "__main__":
    main()
