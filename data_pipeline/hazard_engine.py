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
# Routing passes per hour. One pass moves water one hex (~300 m between centres) per hour,
# i.e. ~0.08 m/s - far slower than urban overland/street flow (~0.2-0.5 m/s), so water never
# reaches the bottom of long flow paths. 3 passes ~ 0.25 m/s. Config: hydrology.route_substeps.
DEFAULT_ROUTE_SUBSTEPS = 1
# Override with URBANFLOW_HAZARD_CONFIG (env, so spawned year workers see it too).
CONFIG_PATH = Path(os.environ.get("URBANFLOW_HAZARD_CONFIG", Path(__file__).resolve().parents[1] / "config.yaml"))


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
    """Downhill-only, mass-conserving routing weights.

    surface_edges.parquet stores every edge in BOTH directions with a SIGNED slope
    (source_elev - target_elev), so half the slopes are negative (uphill). The old
    version divided each slope by the signed sum, which produced fractions > 1 (up to
    ~3000x) and negative fractions: routing created and destroyed water, and ~60% of
    flood labels came from the amplified hexes. Now only edges with slope > 0 carry
    water, each source's fractions sum to exactly 1, and a hex with no downhill edge
    (a local sink) keeps its water.

    Returns arrays for vectorised routing:
      src, dst, frac : downhill edges and their share of the source's routed water
      has_out        : bool[num_nodes], True where the node has at least one downhill edge
    """
    src = np.asarray(edge_index[0], dtype=np.int64)
    dst = np.asarray(edge_index[1], dtype=np.int64)
    slopes = np.asarray(slopes, dtype=np.float64).reshape(-1)
    keep = np.isfinite(slopes) & (slopes > 0) & (src != dst)
    src, dst, slopes = src[keep], dst[keep], slopes[keep]
    total = np.bincount(src, weights=slopes, minlength=num_nodes)
    frac = slopes / total[src]
    has_out = total > 0
    out_sum = np.bincount(src, weights=frac, minlength=num_nodes)
    assert np.allclose(out_sum[has_out], 1.0, atol=1e-6), "routing fractions must sum to 1 per source"
    assert (frac > 0).all() and (frac <= 1.0 + 1e-9).all(), "routing fractions must lie in (0, 1]"
    return {"src": src, "dst": dst, "frac": frac, "has_out": has_out, "num_nodes": int(num_nodes)}


# ──────────────── Pit filling and lakes (Phase 1b) ────────────────
# Without these, the ~700-800 hexes that are lower than all their neighbours (DEM pits) keep every
# drop routed into them and sit above the flood line for ~1,000 h/yr: the labels described ponds,
# not urban flooding. Priority-flood filling gives every hex a downhill path to the city edge (or a
# lake), and real water bodies (tanks/lakes) store whatever reaches them.

DEFAULT_FILL_EPSILON_M = 0.01    # rise added per hex across a filled flat so it still drains (m)
HEX_FULL_DEGREE = 6              # interior H3 cells have 6 neighbours; fewer = city boundary
DEFAULT_LAKE_MIN_FRACTION = 0.5  # a hex is a lake when OSM water covers at least this share of it


def hex_neighbour_lists(edge_index: np.ndarray, num_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """CSR (offsets, neighbours) of the undirected hex adjacency implied by the directed edges."""
    src = np.asarray(edge_index[0], dtype=np.int64)
    dst = np.asarray(edge_index[1], dtype=np.int64)
    keep = src != dst
    a = np.concatenate([src[keep], dst[keep]])
    b = np.concatenate([dst[keep], src[keep]])
    pairs = np.unique(np.stack([a, b], 1), axis=0)
    offsets = np.zeros(num_nodes + 1, dtype=np.int64)
    np.add.at(offsets, pairs[:, 0] + 1, 1)
    return np.cumsum(offsets), pairs[:, 1]


def fill_depressions(
    elev: np.ndarray,
    edge_index: np.ndarray,
    num_nodes: int,
    extra_outlets: Optional[np.ndarray] = None,
    eps: float = DEFAULT_FILL_EPSILON_M,
) -> tuple[np.ndarray, dict]:
    """Priority-flood depression filling on the hex graph (Barnes et al. 2014, epsilon variant).

    Outlets are boundary hexes (fewer than 6 neighbours) plus `extra_outlets` (lakes). Hexes are
    processed in increasing order of filled elevation; each unvisited neighbour v of a processed
    hex u gets filled[v] = max(elev[v], filled[u] + eps). Every non-outlet hex then has a neighbour
    that is strictly lower, i.e. a downhill path to an outlet.
    """
    import heapq

    elev = np.asarray(elev, dtype=np.float64)
    if not np.isfinite(elev).all():
        raise ValueError(f"{int((~np.isfinite(elev)).sum())} hexes have no elevation; cannot fill pits")
    offsets, nbrs = hex_neighbour_lists(edge_index, num_nodes)
    degree = np.diff(offsets)
    outlets = degree < HEX_FULL_DEGREE
    n_boundary = int(outlets.sum())
    if extra_outlets is not None:
        outlets = outlets | np.asarray(extra_outlets, dtype=bool)
    filled = elev.copy()
    done = np.zeros(num_nodes, dtype=bool)
    heap = [(filled[i], int(i)) for i in np.flatnonzero(outlets)]
    heapq.heapify(heap)
    done[outlets] = True
    while heap:
        z, u = heapq.heappop(heap)
        for v in nbrs[offsets[u]:offsets[u + 1]]:
            if done[v]:
                continue
            done[v] = True
            if filled[v] <= z:
                filled[v] = z + eps
            heapq.heappush(heap, (filled[v], int(v)))
    unreached = int((~done).sum())   # islands with no outlet (not expected on a connected grid): left as is
    raised = filled - elev
    info = {
        "outlets_boundary": n_boundary,
        "outlets_total": int(outlets.sum()),
        "hexes_raised": int((raised > 1e-9).sum()),
        "max_raise_m": float(raised.max()),
        "mean_raise_m_where_raised": float(raised[raised > 1e-9].mean()) if (raised > 1e-9).any() else 0.0,
        "unreached": unreached,
        "eps_m": float(eps),
    }
    return filled, info


def resolve_hydrology_path(value, base_dir: Optional[Path] = None) -> Optional[Path]:
    if not value:
        return None
    p = Path(os.path.expanduser(str(value)))
    if not p.is_absolute() and base_dir is not None:
        p = base_dir / p
    return p


def load_lake_mask(
    hex_order: list,
    lake_file: Optional[Path],
    min_fraction: float = DEFAULT_LAKE_MIN_FRACTION,
) -> Optional[np.ndarray]:
    """Bool mask (aligned to hex_order) of water-body hexes, from tools/build_water_bodies.py output
    (columns hex_id, water_frac = share of the hex covered by OSM water polygons)."""
    if lake_file is None:
        return None
    if not Path(lake_file).exists():
        raise FileNotFoundError(f"hydrology.lake_file {lake_file} not found (run tools/build_water_bodies.py)")
    df = pd.read_parquet(lake_file, columns=["hex_id", "water_frac"])
    frac = df.set_index("hex_id")["water_frac"].reindex(pd.Index([str(h) for h in hex_order])).fillna(0.0)
    return frac.to_numpy(dtype=np.float64) >= float(min_fraction)


def build_routing(
    hex_order: list,
    elev: Optional[np.ndarray],
    edge_index: np.ndarray,
    slopes: np.ndarray,
    hyd: Optional[dict] = None,
    base_dir: Optional[Path] = None,
    verbose: bool = True,
) -> tuple[dict, Optional[np.ndarray], dict]:
    """Routing fractions and lake mask for the hydrology settings `hyd` (config.yaml `hydrology:`).

      fill_pits (bool)        priority-flood the DEM and route on the filled surface
      fill_epsilon_m (float)  rise per hex across filled flats (default 0.01 m)
      lake_file (path)        parquet from tools/build_water_bodies.py (relative to the config's folder)
      lake_min_fraction       water share that makes a hex a lake (default 0.5)

    Shared by the engine, calibrate_hazard.py and plausibility_checks.py so all three run identical physics.
    """
    hyd = hyd or {}
    n = len(hex_order)
    info: dict = {"fill_pits": bool(hyd.get("fill_pits", False))}
    lake_file = resolve_hydrology_path(hyd.get("lake_file"), base_dir)
    lake_min = float(hyd.get("lake_min_fraction", DEFAULT_LAKE_MIN_FRACTION))
    lake_mask = load_lake_mask(hex_order, lake_file, lake_min)
    info["lake_file"] = str(lake_file) if lake_file else None
    info["lake_min_fraction"] = lake_min
    info["lake_hexes"] = int(lake_mask.sum()) if lake_mask is not None else 0
    slopes = np.asarray(slopes, dtype=np.float64).reshape(-1)
    src = np.asarray(edge_index[0], dtype=np.int64)
    dst = np.asarray(edge_index[1], dtype=np.int64)
    info["dem_sinks_before"] = int(n - len(np.unique(src[slopes > 0])))
    if info["fill_pits"]:
        if elev is None:
            raise ValueError("hydrology.fill_pits needs hex elevations (elevation_m)")
        filled, finfo = fill_depressions(elev, edge_index, n, extra_outlets=lake_mask,
                                         eps=float(hyd.get("fill_epsilon_m", DEFAULT_FILL_EPSILON_M)))
        info.update(finfo)
        slopes = filled[src] - filled[dst]
    fractions = precompute_routing_fractions(edge_index, slopes, n)
    no_out = ~fractions["has_out"]
    info["sinks_after"] = int(no_out.sum())
    if lake_mask is not None:
        info["sinks_after_excluding_lakes"] = int((no_out & ~lake_mask).sum())
    if info["fill_pits"]:
        # After filling, the only hexes without a downhill neighbour are outlets: lakes and boundary
        # hexes. A boundary outlet is where water leaves the city, so it must not pond there either:
        # it absorbs inflow exactly like a lake (counted in state["lake_in"], never labelled flooded).
        offsets, _ = hex_neighbour_lists(edge_index, n)
        exits = no_out & (np.diff(offsets) < HEX_FULL_DEGREE)
        if lake_mask is not None:
            exits &= ~lake_mask
        info["edge_exits"] = int(exits.sum())
        lake_mask = exits if lake_mask is None else (lake_mask | exits)
        info["sinks_left"] = int((no_out & ~lake_mask).sum())   # should be 0 (only unreached islands)
    if verbose:
        msg = f"    Routing: {int(fractions['has_out'].sum())} hexes drain via {len(fractions['src'])} downhill edges"
        if info["fill_pits"]:
            msg += (f"; pit filling raised {info['hexes_raised']} hexes (max {info['max_raise_m']:.1f} m), "
                    f"local sinks {info['dem_sinks_before']} -> {info['sinks_after']} "
                    f"(outlets: {info['outlets_boundary']} boundary hexes + lakes; water leaves the city at "
                    f"{info['edge_exits']} edge hexes; undrained hexes left: {info['sinks_left']})")
        else:
            msg += f"; {info['sinks_after']} local sinks keep their water (fill_pits off)"
        msg += (f"; lakes: {info['lake_hexes']} hexes (water share >= {lake_min}) absorb inflow"
                if lake_mask is not None else "; no lake file")
        print(msg, flush=True)
    return fractions, lake_mask, info


def route_surface_water(excess: np.ndarray, fractions: dict, routing_frac: float) -> np.ndarray:
    """Move `routing_frac` of each routable node's water downhill; everything else stays put.

    Mass-conserving: routed.sum() == excess.sum() (to float precision).
    """
    src, dst, frac, has_out = fractions["src"], fractions["dst"], fractions["frac"], fractions["has_out"]
    moving = np.where(has_out, routing_frac * excess, 0.0)
    routed = excess - moving
    routed += np.bincount(dst, weights=moving[src] * frac, minlength=excess.shape[0])
    return routed


# ──────────────── Hourly water balance (shared by the engine and calibration) ────────────────

DEFAULT_EVENT_DRY_HOURS = 6      # a storm ends after this many consecutive hours below RAIN_EPS_MM
RAIN_EPS_MM = 0.1


def scs_cumulative_runoff(p_cum: np.ndarray, s: np.ndarray) -> np.ndarray:
    """SCS-CN cumulative direct runoff Q(P) = (P - Ia)^2 / (P - Ia + S), Ia = 0.2 S."""
    ia = 0.2 * s
    excess = np.maximum(p_cum - ia, 0.0)
    return np.where(excess > 0, excess * excess / np.maximum(excess + s, 1e-6), 0.0)


def new_water_state(n: int) -> dict:
    return {
        "water": np.zeros(n, dtype=np.float64),     # standing surface water (mm)
        "event_p": np.zeros(n, dtype=np.float64),   # cumulative rain of the current storm (mm)
        "dry": np.zeros(n, dtype=np.int32),         # consecutive dry hours
        "lake_in": 0.0,                             # hex-mm absorbed by lakes so far (water balance)
    }


def simulate_hours(
    precip_mat: np.ndarray,
    sm_mat: np.ndarray,
    cn_vec: np.ndarray,
    state: dict,
    *,
    decay: float,
    drain_mm: float,
    routing_frac: float,
    fractions: Optional[dict] = None,
    positions: Optional[np.ndarray] = None,
    full_n: Optional[int] = None,
    dry_hours: int = DEFAULT_EVENT_DRY_HOURS,
    ts_index=None,
    max_residual: float = MAX_RESIDUAL_MM,
    substeps: int = DEFAULT_ROUTE_SUBSTEPS,
    lake_mask: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Advance the surface-water state through T hours. Returns (residual T x N, runoff T x N).

    Event-based SCS-CN: the initial abstraction Ia = 0.2 S is taken once per storm from the
    storm's cumulative rain, and each hour adds Q(P_t) - Q(P_{t-1}). (The previous engine
    re-applied 0.2 S of absorption every hour, to standing water too, which removed ~11 mm/h
    at CN 82 for ever.) Standing water then routes downhill `substeps` times per hour
    (each pass moves `routing_frac` of every routable hex's water one hop; mass-conserving), loses a fraction
    (1 - decay) to infiltration/evaporation, and drains `drain_mm` per hour.

    lake_mask (bool, full graph order): water-body hexes. Whatever is on them, or is routed into
    them, is stored in the lake and leaves the surface (added to state["lake_in"]), so lake hexes
    never hold surface water and are never labelled flooded.
    """
    T, n = precip_mat.shape
    W = np.zeros((T, n), dtype=np.float32)
    R = np.zeros((T, n), dtype=np.float32)
    for t in range(T):
        p = precip_mat[t].astype(np.float64)
        s_t = compute_dynamic_retention(cn_vec, sm_mat[t]).astype(np.float64)

        wet = p >= RAIN_EPS_MM
        state["dry"] = np.where(wet, 0, state["dry"] + 1)
        ended = state["dry"] >= dry_hours
        state["event_p"] = np.where(ended, 0.0, state["event_p"])

        p_prev = state["event_p"]
        p_now = p_prev + p
        runoff = np.maximum(scs_cumulative_runoff(p_now, s_t) - scs_cumulative_runoff(p_prev, s_t), 0.0)
        state["event_p"] = p_now

        surface = state["water"] + runoff
        if fractions is not None:
            full = np.zeros(full_n, dtype=np.float64)
            full[positions] = surface
            before = float(full.sum())
            to_lakes = 0.0
            if lake_mask is not None:
                to_lakes += float(full[lake_mask].sum())
                full[lake_mask] = 0.0
            routed = full
            for _ in range(max(1, int(substeps))):
                routed = route_surface_water(routed, fractions, routing_frac)
                if lake_mask is not None:
                    to_lakes += float(routed[lake_mask].sum())
                    routed[lake_mask] = 0.0
            after = float(routed.sum())
            if abs(after + to_lakes - before) > 1e-6 * max(1.0, before):
                when = ts_index[t] if ts_index is not None else t
                raise RuntimeError(f"routing changed total water at {when}: {before:.3f} -> "
                                   f"{after:.3f} mm (+{to_lakes:.3f} into lakes)")
            state["lake_in"] = float(state.get("lake_in", 0.0)) + to_lakes
            surface = routed[positions]

        state["water"] = np.clip(surface * decay - drain_mm, 0.0, max_residual)
        W[t] = state["water"]
        R[t] = runoff
    return W, R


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
    lake_mask: Optional[np.ndarray] = None,
) -> dict:
    """edge_attr holds the routing slopes: main() passes the pit-filled ones when hydrology.fill_pits is on."""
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

    # Load municipal drainage rate and storm definition from config
    municipal_drain_rate = 5.0
    dry_hours = DEFAULT_EVENT_DRY_HOURS
    substeps = DEFAULT_ROUTE_SUBSTEPS
    if CONFIG_PATH.exists():
        try:
            with open(CONFIG_PATH) as f:
                config = yaml.safe_load(f)
            hyd = config.get('hydrology', {})
            municipal_drain_rate = float(hyd.get('municipal_drain_rate_mm', 5.0))
            dry_hours = int(hyd.get('event_dry_hours', DEFAULT_EVENT_DRY_HOURS))
            substeps = int(hyd.get('route_substeps', DEFAULT_ROUTE_SUBSTEPS))
        except Exception:
            pass
    if show_progress:
        print(f"   Municipal drain rate: {municipal_drain_rate} mm/hr | decay {decay} | storm ends after {dry_hours} dry h | routing passes/h {substeps}")

    # Pre‑compute routing fractions if graph provided
    fractions = None
    if edge_index is not None and edge_attr is not None and edge_index.shape[1] > 0:
        slopes = edge_attr.flatten()
        fractions = precompute_routing_fractions(edge_index, slopes, len(cn_lookup))
        if show_progress:
            n_out = int(fractions["has_out"].sum())
            print(f"    Routing enabled (downhill only): {n_out} nodes drain via {len(fractions['src'])} edges; "
                  f"{fractions['num_nodes'] - n_out} local sinks keep their water.")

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

        # 3. Hourly water balance (event-based SCS-CN + downhill routing + decay/drain)
        T, N_hex = precip_mat.shape
        if prev_state is None:
            prev_state = new_water_state(N_hex)
        positions = full_N = None
        if fractions is not None:
            full_index = cn_lookup.index
            hex_to_full = {h: i for i, h in enumerate(full_index)}
            positions = np.array([hex_to_full[h] for h in hex_ids], dtype=np.int64)
            full_N = len(full_index)
        W_matrix, R_matrix = simulate_hours(
            precip_mat, sm_mat, cn_vec, prev_state,
            decay=decay, drain_mm=municipal_drain_rate, routing_frac=routing_frac,
            fractions=fractions, positions=positions, full_n=full_N,
            dry_hours=dry_hours, ts_index=ts_index, substeps=substeps,
            lake_mask=lake_mask if fractions is not None else None,
        )

        # After the loop, W_matrix is the new residual water matrix
        W = W_matrix

        # 8. Flatten and write month shard
        out = pd.DataFrame({
            "timestamp": np.repeat(ts_index, len(hex_ids)),
            "hex_id": np.tile(hex_ids, len(ts_index)),
            "runoff_mm": R_matrix.ravel(),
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
        del df, precip_df, sm_df, sm_pivot, precip_mat, sm_mat, out, W, W_matrix, R_matrix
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
    lake_mask: Optional[np.ndarray] = None,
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
            lake_mask=lake_mask,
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
    parser.add_argument("--output_root", type=Path, default=None,
                        help="Where hazard_<year>.parquet go (default: <data_dir>/hydrologic_components). "
                             "Files land in <output_root>/<city>/<source>.")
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

    # ── Pit filling and lakes (hydrology.fill_pits / hydrology.lake_file) ──
    lake_mask = None
    routing_info = {}
    hyd_cfg = {}
    if CONFIG_PATH.exists():
        hyd_cfg = (yaml.safe_load(CONFIG_PATH.read_text()) or {}).get("hydrology", {}) or {}
    if edge_index is not None:
        elev = None
        if hyd_cfg.get("fill_pits"):
            if "elevation_m" in static_df.columns:
                elev = pd.to_numeric(static_df.set_index("hex_id")["elevation_m"], errors="coerce").reindex(cn_lookup.index)
            else:
                geo = gpd.read_file(data_dir / "raw" / city / f"{city}_hex_grid_enriched.geojson")
                elev = pd.to_numeric(geo.set_index("hex_id")["elevation_m"], errors="coerce").reindex(cn_lookup.index)
            elev = elev.to_numpy(dtype=np.float64)
        fractions, lake_mask, routing_info = build_routing(
            list(cn_lookup.index), elev, edge_index, edge_attr.flatten(), hyd_cfg, base_dir=CONFIG_PATH.parent)
        if hyd_cfg.get("fill_pits"):
            # hand the filled-surface slopes to the year workers (they rebuild the fractions from them)
            fsrc, fdst, ffrac = fractions["src"], fractions["dst"], fractions["frac"]
            edge_index = np.stack([fsrc, fdst])
            edge_attr = ffrac.astype(np.float64).reshape(-1, 1)
    print(f"🧭 Routing setup: {json.dumps(routing_info)}", flush=True)

    # ── Determine years ──
    import pyarrow.compute as pc
    ts_table = pq.read_table(weather_path, columns=["timestamp"])
    years = sorted(pc.year(ts_table["timestamp"]).unique().to_pylist())
    del ts_table
    gc.collect()

    # ── Output dir ──
    output_root = args.output_root or (data_dir / "hydrologic_components")
    output_dir = output_root / city / args.source
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "routing_setup.json").write_text(json.dumps(routing_info, indent=2))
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
                    lake_mask,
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
                lake_mask,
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
