"""
UrbanFlow ST-GNN Training Script  (Steps 55, 59-61)
----------------------------------------------------
Constructs PyG tensors, runs Expanding-Window temporal CV,
and exports all artifacts. Includes Vectorized Smart Downsampling
and Spatial Graph Visualizations.

?? Compute requirement:  **GPU (NVIDIA T4 / V100 - 16 GB VRAM)**

Usage
-----
    python model_training/train_gnn.py \
        --city bengaluru --source openmeteo \
        --exp_name fast_run --no_resume
"""

import argparse
import random
import gc
import json
import os
import shutil
import signal
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau, LambdaLR
from tqdm.auto import tqdm
import yaml

# Ensure repo root is in sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "data_pipeline"))
sys.path.insert(0, str(REPO_ROOT / "model_training"))
sys.path.insert(0, str(REPO_ROOT / "utils"))

from config_utils import get_data_dir
from models import UrbanFlowSTGNN, UrbanFlowLoss
from training_viz import save_geographic_h3_map, save_gnn_spatial_graph


# ------------------ Utilities ------------------

def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str) + "\n")


def is_cuda_oom(exc: BaseException) -> bool:
    return isinstance(exc, torch.OutOfMemoryError) or "out of memory" in str(exc).lower()


def build_resume_config(args) -> dict:
    return {
        "city":       args.city.lower(),
        "source":     args.source,
        "exp_name":   args.exp_name,
        "epochs":     args.epochs,
        "lr":         args.lr,
        "batch_size": args.batch_size,
        "seq_len":    args.seq_len,
        "hidden":     args.hidden,
        "use_gat":    bool(args.use_gat),
        "smoke":      bool(args.smoke),
        "seed":       args.seed,
    }


def save_resume_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")


def load_resume_state(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def find_latest_fold_checkpoint(
    checkpoints_dir: Path,
    fold_idx: int,
    max_epoch: Optional[int] = None,
) -> Optional[Path]:
    pattern = f"fold_{fold_idx + 1:02d}_epoch_*.pt"
    candidates = []
    for cp in checkpoints_dir.glob(pattern):
        try:
            epoch = int(cp.stem.split("_")[-1])
        except (TypeError, ValueError):
            continue
        if max_epoch is not None and epoch > max_epoch:
            continue
        candidates.append((epoch, cp))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[-1][1]


def configure_streams() -> None:
    """Prefer line-buffered output so nohup logs update promptly."""
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name, None)
        if stream is None or not hasattr(stream, "reconfigure"):
            continue
        try:
            stream.reconfigure(line_buffering=True)
        except Exception:
            pass


def should_use_tqdm(mode: str) -> bool:
    if mode == "tqdm":
        return True
    if mode == "plain":
        return False
    return bool(getattr(sys.stdout, "isatty", lambda: False)())



def shutdown_dataloader(loader) -> None:
    """Eagerly stop DataLoader workers so fold tensors can be reclaimed now."""
    if loader is None:
        return
    iterator = getattr(loader, "_iterator", None)
    if iterator is not None and hasattr(iterator, "_shutdown_workers"):
        try:
            iterator._shutdown_workers()
        except Exception:
            pass

# ------------------ Reproducibility (Step 60) ------------------

def seed_everything(seed: int = 42) -> None:
    """Lock all random sources for deterministic training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ------------------ Data Loading (Step 55) ------------------

def load_graph(data_dir: Path, city: str, hex_ids: list[str] = None):
    """Load directed adjacency (edge_index) and edge weights (slope)."""
    edge_path = data_dir / "processed" / city / f"{city}_surface_edges.parquet"
    df_edges  = pd.read_parquet(edge_path)

    if {"source_idx", "target_idx"}.issubset(df_edges.columns):
        src = df_edges["source_idx"].to_numpy(dtype=np.int64)
        dst = df_edges["target_idx"].to_numpy(dtype=np.int64)
    elif {"source", "target"}.issubset(df_edges.columns):
        if hex_ids is None:
            raise ValueError("hex_ids required when edges use source/target hex columns")
        hex_to_idx = {h: i for i, h in enumerate(hex_ids)}
        mapped = df_edges[["source", "target"]].copy()
        mapped["source_idx"] = mapped["source"].map(hex_to_idx)
        mapped["target_idx"] = mapped["target"].map(hex_to_idx)
        mapped.dropna(subset=["source_idx", "target_idx"], inplace=True)
        src = mapped["source_idx"].to_numpy(dtype=np.int64)
        dst = mapped["target_idx"].to_numpy(dtype=np.int64)
    else:
        raise KeyError(
            f"Expected source_idx/target_idx or source/target columns in {edge_path}"
        )

    edge_index = torch.tensor(np.stack([src, dst]), dtype=torch.long)
    edge_attr  = None
    if "slope" in df_edges.columns:
        edge_attr = torch.tensor(
            df_edges["slope"].values, dtype=torch.float32
        ).unsqueeze(-1)

    return edge_index, edge_attr


def load_static_features(data_dir: Path, city: str):
    """
    Load the static feature matrix X_static (N, F_s).

    Missing values are imputed with the column median (not zero) and a
    binary missingness-indicator column is appended per affected feature.
    This avoids treating 0 as a valid substitute for physically meaningful
    quantities like elevation or imperviousness.
    """
    import geopandas as gpd

    path = data_dir / "raw" / city / f"{city}_hex_grid_enriched.geojson"
    if not path.exists():
        path = data_dir / "processed" / city / f"{city}_static_features.parquet"

    gdf = gpd.read_file(path) if str(path).endswith(".geojson") else pd.read_parquet(path)

    if "soil_group" in gdf.columns:
        _sg_map = {"A": 0, "B": 1, "C": 2, "D": 3}
        gdf["soil_group_enc"] = (
            gdf["soil_group"].map(_sg_map).fillna(-1).astype(np.int8)
        )

    _EXCLUDE = {"hex_id", "geometry", "is_core", "name", "soil_group"}
    feature_cols = [
        c for c in gdf.columns
        if c not in _EXCLUDE and pd.api.types.is_numeric_dtype(gdf[c])
    ]

    frame = gdf[feature_cols].copy()
    extra_cols: list[str] = []
    for col in feature_cols:
        if not frame[col].isna().any():
            continue
        # Append binary missing indicator before imputing.
        flag_col = f"{col}_missing"
        frame[flag_col] = frame[col].isna().astype(np.float32)
        extra_cols.append(flag_col)

        finite_vals = pd.to_numeric(frame[col], errors="coerce").dropna().to_numpy(
            dtype=np.float64
        )
        median = float(np.median(finite_vals)) if finite_vals.size else 0.0
        if not np.isfinite(median):
            print(
                f"??  Static feature '{col}' is fully missing; filling with 0.0.",
                flush=True,
            )
            median = 0.0
        frame[col] = frame[col].fillna(median)

    hex_ids   = gdf["hex_id"].tolist()
    X_static  = torch.tensor(frame.values, dtype=torch.float32)
    all_cols  = feature_cols + extra_cols
    return X_static, hex_ids, all_cols


def load_hazard_labels(
    data_dir: Path, city: str, source: str, years: list[int] = None
) -> pd.DataFrame:
    """Load hazard labels from Phase 5 outputs for specific years."""
    hazard_dir = data_dir / "hydrologic_components" / city / source
    if years is None:
        files = sorted(hazard_dir.glob("hazard_*.parquet"))
    else:
        files = [hazard_dir / f"hazard_{y}.parquet" for y in years]
        files = [f for f in files if f.exists()]

    if not files:
        raise FileNotFoundError(f"No hazard files in {hazard_dir}")

    dfs = [
        pd.read_parquet(f, columns=["timestamp", "hex_id", "flood_label"])
        for f in files
    ]
    df = pd.concat(dfs, ignore_index=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def _normalize_weather_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Restore parquet index levels like timestamp/weather_node_id as columns."""
    if "timestamp" in df.columns:
        return df
    if isinstance(df.index, pd.MultiIndex):
        names = [n for n in df.index.names if n is not None]
        if "timestamp" in names or "weather_node_id" in names:
            return df.reset_index()
    if df.index.name in {"timestamp", "weather_node_id"}:
        return df.reset_index()
    return df


def load_dynamic_features(data_dir: Path, city: str, years: list[int] = None) -> pd.DataFrame:
    """Load hourly weather matrix X_dynamic for specific years."""
    path = (
        data_dir / "processed" / city / "weather_high_res"
        / f"{city}_hourly_weather_nodes.parquet"
    )

    if years is None:
        df = _normalize_weather_frame(pd.read_parquet(path))
    else:
        import pyarrow.parquet as pq
        start_ts = pd.Timestamp(f"{min(years)}-01-01", tz="UTC")
        end_ts   = pd.Timestamp(f"{max(years) + 1}-01-01", tz="UTC")
        table    = pq.read_table(
            path,
            filters=[("timestamp", ">=", start_ts), ("timestamp", "<", end_ts)],
        )
        df = _normalize_weather_frame(table.to_pandas())
        del table

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    value_cols = [c for c in df.columns if c not in ("timestamp", "hex_id", "weather_node_id")]
    if value_cols:
        df[value_cols] = df[value_cols].apply(pd.to_numeric, errors="coerce")
    return df



def get_weather_parquet_path(data_dir: Path, city: str) -> Path:
    return (
        data_dir / "processed" / city / "weather_high_res"
        / f"{city}_hourly_weather_nodes.parquet"
    )


def get_dynamic_feature_columns(data_dir: Path, city: str) -> list[str]:
    import pyarrow.parquet as pq

    schema_names = pq.ParquetFile(get_weather_parquet_path(data_dir, city)).schema_arrow.names
    return [
        c for c in schema_names
        if c not in ("timestamp", "hex_id", "weather_node_id")
    ]


def load_hazard_timestamps(
    data_dir: Path, city: str, source: str, years: list[int]
) -> list[pd.Timestamp]:
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    hazard_dir = data_dir / "hydrologic_components" / city / source
    timestamps: list[pd.Timestamp] = []
    for year in years:
        path = hazard_dir / f"hazard_{year}.parquet"
        if not path.exists():
            continue
        print(f"   -> Reading hazard timestamps for {year}", flush=True)
        table = pq.read_table(path, columns=["timestamp"])
        timestamps.extend(pd.to_datetime(pc.unique(table["timestamp"]).to_pylist()).tolist())
        del table

    if not timestamps:
        raise FileNotFoundError(f"No hazard files found for years {years} in {hazard_dir}")

    return sorted(pd.DatetimeIndex(timestamps).unique())


def fit_dynamic_scaler_from_years(
    data_dir: Path,
    city: str,
    train_years: list[int],
    value_cols: list[str],
) -> tuple[dict[str, float], dict[str, float]]:
    sums = {col: 0.0 for col in value_cols}
    sumsq = {col: 0.0 for col in value_cols}
    counts = {col: 0 for col in value_cols}

    for year in train_years:
        print(f"   -> Fitting scaler on weather year {year}", flush=True)
        year_df = load_dynamic_features(data_dir, city, years=[year])
        for col in value_cols:
            arr = pd.to_numeric(year_df[col], errors="coerce").to_numpy(
                dtype=np.float64, na_value=np.nan
            )
            finite = arr[np.isfinite(arr)]
            if finite.size == 0:
                continue
            sums[col] += float(finite.sum(dtype=np.float64))
            sumsq[col] += float((finite * finite).sum(dtype=np.float64))
            counts[col] += int(finite.size)
        del year_df
        gc.collect()

    means: dict[str, float] = {}
    stds: dict[str, float] = {}
    for col in value_cols:
        count = counts[col]
        if count == 0:
            means[col] = 0.0
            stds[col] = 1.0
            continue
        mean = sums[col] / count
        var = max((sumsq[col] / count) - (mean * mean), 0.0)
        std = float(np.sqrt(var))
        means[col] = float(mean)
        stds[col] = std if np.isfinite(std) and std > 1e-6 else 1.0
    return means, stds


def load_fold_tensors(
    data_dir: Path,
    city: str,
    source: str,
    fold_years: list[int],
    train_years: list[int],
    hex_ids: list[str],
    mapping_df: pd.DataFrame,
) -> tuple[torch.Tensor, torch.Tensor, list[pd.Timestamp], list[str]]:
    value_cols = get_dynamic_feature_columns(data_dir, city)
    timestamps = load_hazard_timestamps(data_dir, city, source, fold_years)
    ts_index = pd.DatetimeIndex(timestamps)
    means, stds = fit_dynamic_scaler_from_years(data_dir, city, train_years, value_cols)

    T, N, D = len(timestamps), len(hex_ids), len(value_cols)
    dynamic_np = np.zeros((T, N, D), dtype=np.float16)
    labels_np = np.zeros((T, N), dtype=np.uint8)
    node_cats = pd.Index(mapping_df["weather_node_id"].dropna().unique())
    hex_node_codes = pd.Categorical(mapping_df["weather_node_id"], categories=node_cats).codes
    valid_hex = hex_node_codes >= 0

    hazard_dir = data_dir / "hydrologic_components" / city / source
    for year in fold_years:
        hazard_path = hazard_dir / f"hazard_{year}.parquet"
        if not hazard_path.exists():
            continue
        print(f"   -> Building label tensor from hazard year {year}", flush=True)
        hazard_df = pd.read_parquet(hazard_path, columns=["timestamp", "hex_id", "flood_label"])
        hazard_df["timestamp"] = pd.to_datetime(hazard_df["timestamp"])
        ts_codes = ts_index.get_indexer(hazard_df["timestamp"])
        hex_codes = pd.Categorical(hazard_df["hex_id"], categories=hex_ids, ordered=True).codes
        values = pd.to_numeric(hazard_df["flood_label"], errors="coerce").fillna(0).to_numpy(dtype=np.uint8)
        valid = (ts_codes >= 0) & (hex_codes >= 0)
        labels_np[ts_codes[valid], hex_codes[valid]] = values[valid]
        del hazard_df
        gc.collect()

        print(f"   -> Building dynamic tensor from weather year {year}", flush=True)
        dynamic_df = load_dynamic_features(data_dir, city, years=[year])
        dynamic_df["timestamp"] = pd.to_datetime(dynamic_df["timestamp"])
        ts_codes = ts_index.get_indexer(dynamic_df["timestamp"])
        if "hex_id" in dynamic_df.columns:
            hex_codes = pd.Categorical(dynamic_df["hex_id"], categories=hex_ids, ordered=True).codes
            valid_base = (ts_codes >= 0) & (hex_codes >= 0)
            for i, col in enumerate(value_cols):
                arr = pd.to_numeric(dynamic_df[col], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
                invalid = ~np.isfinite(arr)
                if invalid.any():
                    arr[invalid] = means[col]
                scaled = ((arr - means[col]) / stds[col]).astype(np.float32)
                dynamic_np[ts_codes[valid_base], hex_codes[valid_base], i] = scaled[valid_base].astype(np.float16)
        else:
            node_codes = pd.Categorical(dynamic_df["weather_node_id"], categories=node_cats).codes
            valid_base = (ts_codes >= 0) & (node_codes >= 0)
            for i, col in enumerate(value_cols):
                arr = pd.to_numeric(dynamic_df[col], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
                invalid = ~np.isfinite(arr)
                if invalid.any():
                    arr[invalid] = means[col]
                scaled = ((arr - means[col]) / stds[col]).astype(np.float32)
                node_mat = np.zeros((T, len(node_cats)), dtype=np.float16)
                node_mat[ts_codes[valid_base], node_codes[valid_base]] = scaled[valid_base].astype(np.float16)
                dynamic_np[:, valid_hex, i] = node_mat[:, hex_node_codes[valid_hex]]
        del dynamic_df
        gc.collect()

    return torch.from_numpy(dynamic_np), torch.from_numpy(labels_np), timestamps, value_cols

# ------------------ Feature Normalisation ------------------

def _finite_float64(series) -> np.ndarray:
    arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
    return arr[np.isfinite(arr)]


def fit_dynamic_scaler(
    dynamic_df: pd.DataFrame,
    train_years: list[int],
) -> tuple[list[str], dict[str, float], dict[str, float]]:
    """
    Compute per-column mean and std using ONLY training years.
    Must be called before apply_dynamic_scaler to avoid val/test leakage.
    """
    value_cols   = [c for c in dynamic_df.columns
                    if c not in ("timestamp", "hex_id", "weather_node_id")]
    train_mask   = dynamic_df["timestamp"].dt.year.isin(train_years)
    train_frame  = dynamic_df.loc[train_mask, value_cols]

    means: dict[str, float] = {}
    stds:  dict[str, float] = {}
    for col in value_cols:
        finite = _finite_float64(train_frame[col])
        mean   = float(finite.mean(dtype=np.float64)) if finite.size else 0.0
        std    = float(finite.std(ddof=0, dtype=np.float64)) if finite.size else 1.0
        means[col] = mean
        stds[col]  = std if np.isfinite(std) and std > 1e-6 else 1.0

    return value_cols, means, stds


def apply_dynamic_scaler(
    dynamic_df: pd.DataFrame,
    value_cols: list[str],
    means: dict[str, float],
    stds:  dict[str, float],
) -> pd.DataFrame:
    """
    Apply z-score normalisation in-place (copy).
    NaN / inf values are replaced with the training mean (i.e. 0 after scaling)
    before normalisation - never with literal 0 - so missingness is treated
    as a typical observation rather than an extreme value.
    """
    scaled = dynamic_df.copy()
    for col in value_cols:
        arr = pd.to_numeric(scaled[col], errors="coerce").to_numpy(
            dtype=np.float64, na_value=np.nan
        )
        invalid = ~np.isfinite(arr)
        if invalid.any():
            arr[invalid] = means[col]  # ? 0 after z-score
        scaled[col] = ((arr - means[col]) / stds[col]).astype(np.float32)
    return scaled


# ------------------ Graph / Label Tensor Builders ------------------

def load_hex_weather_mapping(
    data_dir: Path, city: str, hex_ids: list[str]
) -> pd.DataFrame:
    """Load hex ? weather-node mapping aligned to the static hex ordering."""
    mapping_path = (
        data_dir / "processed" / city / "weather_high_res"
        / f"{city}_hex_weather_mapping.parquet"
    )
    mapping_df = pd.read_parquet(
        mapping_path, columns=["hex_id", "weather_node_id"]
    ).drop_duplicates(subset=["hex_id"])
    return mapping_df.set_index("hex_id").reindex(hex_ids).reset_index()


def build_dynamic_tensor(
    dynamic_df: pd.DataFrame,
    timestamps,
    hex_ids: list[str],
    mapping_df: pd.DataFrame,
) -> tuple[torch.Tensor, list[str]]:
    """
    Build (T, N, D) dynamic feature tensor without pandas pivot tables.

    dynamic_df should already be z-score normalised via apply_dynamic_scaler,
    so values are approximately N(0, 1) and well within float16 range.
    """
    dyn_cols = [
        c for c in dynamic_df.columns
        if c not in ("timestamp", "hex_id", "weather_node_id")
    ]
    T, N, D = len(timestamps), len(hex_ids), len(dyn_cols)
    dynamic_np = np.zeros((T, N, D), dtype=np.float16)

    ts_codes = pd.Categorical(
        dynamic_df["timestamp"], categories=timestamps, ordered=True
    ).codes

    if "hex_id" in dynamic_df.columns:
        hex_codes  = pd.Categorical(
            dynamic_df["hex_id"], categories=hex_ids, ordered=True
        ).codes
        valid_base = (ts_codes >= 0) & (hex_codes >= 0)
        for i, col in enumerate(dyn_cols):
            values = pd.to_numeric(dynamic_df[col], errors="coerce").to_numpy(
                dtype=np.float32
            )
            values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
            valid  = valid_base & np.isfinite(values)
            dynamic_np[ts_codes[valid], hex_codes[valid], i] = values[valid].astype(
                np.float16
            )
    else:
        node_cats      = pd.Index(mapping_df["weather_node_id"].dropna().unique())
        node_codes     = pd.Categorical(
            dynamic_df["weather_node_id"], categories=node_cats
        ).codes
        hex_node_codes = pd.Categorical(
            mapping_df["weather_node_id"], categories=node_cats
        ).codes
        valid_base = (ts_codes >= 0) & (node_codes >= 0)
        valid_hex  = hex_node_codes >= 0
        for i, col in enumerate(dyn_cols):
            values = pd.to_numeric(dynamic_df[col], errors="coerce").to_numpy(
                dtype=np.float32
            )
            values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
            valid  = valid_base & np.isfinite(values)
            node_mat = np.zeros((T, len(node_cats)), dtype=np.float16)
            node_mat[ts_codes[valid], node_codes[valid]] = values[valid].astype(np.float16)
            dynamic_np[:, valid_hex, i] = node_mat[:, hex_node_codes[valid_hex]]

    return torch.from_numpy(dynamic_np), dyn_cols


def build_label_tensor(
    hazard_df: pd.DataFrame, timestamps, hex_ids: list[str]
) -> torch.Tensor:
    """Build (T, N) flood label tensor without pivot tables."""
    T, N = len(timestamps), len(hex_ids)
    labels_np = np.zeros((T, N), dtype=np.uint8)
    ts_codes  = pd.Categorical(
        hazard_df["timestamp"], categories=timestamps, ordered=True
    ).codes
    hex_codes = pd.Categorical(
        hazard_df["hex_id"], categories=hex_ids, ordered=True
    ).codes
    values = pd.to_numeric(
        hazard_df["flood_label"], errors="coerce"
    ).fillna(0).to_numpy(dtype=np.uint8)
    valid = (ts_codes >= 0) & (hex_codes >= 0)
    labels_np[ts_codes[valid], hex_codes[valid]] = values[valid]
    return torch.from_numpy(labels_np)


# ------------------ Sliding Window Dataset (Vectorized Cloudburst) ------------------

class FloodWindowDataset(torch.utils.data.Dataset):
    """
    Sliding-window dataset over hourly flood data.

    Returns (x_window, y_label) pairs where:
      x_window : (seq_len, N, D_dyn)  - dynamic features over the look-back window
      y_label  : (N,)                 - binary flood label at the target timestep

    Applies Vectorized Cloudburst Downsampling to trim dry-weather windows
    while retaining 100 % of flooded timesteps and all rain-event windows.
    Validation sets should pass keep_dry_ratio=1.0 to keep metrics unbiased.
    """

    def __init__(
        self,
        dynamic_tensor: torch.Tensor,
        label_tensor:   torch.Tensor,
        seq_len:        int = 6,
        dyn_cols:       list[str] = None,
        keep_dry_ratio: float = 0.10,
    ):
        self.dynamic = dynamic_tensor
        self.labels  = label_tensor
        self.seq_len = seq_len

        rain_indices: list[int] = []
        if dyn_cols is not None:
            rain_indices = [
                i for i, c in enumerate(dyn_cols)
                if "rain" in c.lower() or "precip" in c.lower()
            ]

        print(f"    ? Applying Vectorized Smart Downsampling "
              f"(keep_dry_ratio={keep_dry_ratio})...", flush=True)
        T = dynamic_tensor.size(0)

        # -- 1. Keep every timestep where at least one hex flooded --
        flood_mask = self.labels.sum(dim=1) > 0  # (T,)

        # -- 2. Keep every window where meaningful rain fell (cloudburst detection) --
        rain_mask = torch.zeros(T, dtype=torch.bool, device=self.labels.device)
        if rain_indices:
            # Max rain across all hexes for each hour, then rolling window sum.
            hourly_max  = self.dynamic[:, :, rain_indices].amax(dim=(1, 2))
            pad         = torch.cat([torch.zeros(1, device=hourly_max.device), hourly_max])
            cumsum      = pad.cumsum(dim=0)
            # rolling_rain_sum[t] = sum of hourly_max in window (t-seq_len, t]
            rolling_rain_sum = cumsum[seq_len:T] - cumsum[:T - seq_len]
            rain_mask[seq_len:T] = rolling_rain_sum > 5.0  # mm threshold
        else:
            rain_mask[:] = True  # fallback when no rain column present

        # -- 3. Keep a random fraction of dry/non-rain windows --
        random_mask = torch.rand(T, device=self.labels.device) < keep_dry_ratio

        # -- 4. Combine and enforce minimum valid window length --
        final_mask = flood_mask | rain_mask | random_mask
        final_mask[:seq_len] = False  # insufficient look-back

        self.valid_t = final_mask.nonzero(as_tuple=True)[0].tolist()

        original = max(T - seq_len, 1)
        new_size = len(self.valid_t)
        reduction = 100.0 * (1.0 - new_size / original)
        print(
            f"    ?? Downsampled: {original:,} ? {new_size:,} "
            f"({reduction:.1f}% reduction)",
            flush=True,
        )

    def __len__(self) -> int:
        return len(self.valid_t)

    def __getitem__(self, idx: int):
        t        = self.valid_t[idx]
        x_window = self.dynamic[t - self.seq_len : t]  # (seq_len, N, D)
        y        = self.labels[t]                       # (N,)
        return x_window, y


# ------------------ Target / Prediction Helpers ------------------

def build_targets(y_flood: torch.Tensor) -> dict:
    """
    Assemble the targets dict expected by UrbanFlowLoss.

    hazard_mm and risk_score are zero-filled placeholders; the corresponding
    loss terms are disabled (w_mse=0.0, w_risk=0.0) until real labels exist.
    """
    return {
        "flood_label": y_flood,
        "hazard_mm":   torch.zeros_like(y_flood),
        "risk_score":  torch.zeros_like(y_flood),
        "graph_total": y_flood.sum(dim=-1),
    }


def cast_prediction_dict(preds: dict) -> dict:
    """Ensure all prediction tensors are float32 (needed after AMP autocast)."""
    return {
        k: v.float() if torch.is_tensor(v) else v
        for k, v in preds.items()
    }
def summarize_batch_tensors(preds: dict, targets: dict) -> dict:
    summary = {}
    tensor_map = {
        "flood_prob": preds.get("flood_prob"),
        "graph_total_pred": preds.get("graph_total"),
        "graph_total_target": targets.get("graph_total"),
        "flood_label": targets.get("flood_label"),
    }
    for name, tensor in tensor_map.items():
        if not torch.is_tensor(tensor):
            continue
        flat = tensor.detach().reshape(-1).float()
        finite_mask = torch.isfinite(flat)
        summary[name] = {
            "finite_fraction": float(finite_mask.float().mean().item()) if flat.numel() else 1.0,
            "min": float(flat[finite_mask].min().item()) if finite_mask.any() else None,
            "max": float(flat[finite_mask].max().item()) if finite_mask.any() else None,
        }
    return summary

# ------------------ Training Loop ------------------

def train_epoch(
    model,
    loader,
    criterion,
    optimizer,
    x_static,
    edge_index,
    edge_attr,
    device,
    scaler=None,
    amp_enabled: bool = False,
    fold_idx=None,
    epoch_idx=None,
    total_epochs=None,
    log_every_batches: int = 25,
    progress_callback=None,
):
    model.train()
    total_loss  = 0.0
    epoch_start = time.time()
    num_batches = max(len(loader), 1)

    for batch_idx, (x_dyn, y_flood) in enumerate(loader, start=1):
        x_dyn   = x_dyn.to(device=device, dtype=torch.float32, non_blocking=True)
        y_flood = y_flood.to(device=device, dtype=torch.float32, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type="cuda", enabled=amp_enabled):
            preds = model(
                x_static,
                x_dyn.permute(0, 2, 1, 3),  # (B, T, N, D) ? (B, N, T, D)
                edge_index,
                edge_attr,
            )
        # Loss computed in float32 outside autocast for numerical stability.
        preds = cast_prediction_dict(preds)
        targets = build_targets(y_flood)
        loss = criterion(preds, targets)
        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Non-finite train loss at fold={fold_idx} epoch={epoch_idx} batch={batch_idx}: "
                f"{json.dumps(summarize_batch_tensors(preds, targets))}"
            )

        if scaler is not None and amp_enabled:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        total_loss += loss.item()

        if (
            batch_idx == 1
            or batch_idx % max(log_every_batches, 1) == 0
            or batch_idx == num_batches
        ):
            prefix    = f"   [Fold {fold_idx} | Epoch {epoch_idx}/{total_epochs}]"
            avg_loss  = total_loss / batch_idx
            elapsed   = time.time() - epoch_start
            print(
                f"{prefix} train batch {batch_idx}/{num_batches} "
                f"avg_loss={avg_loss:.4f} elapsed={elapsed:.0f}s",
                flush=True,
            )
            if progress_callback is not None:
                progress_callback({
                    "phase":           "train",
                    "fold":            fold_idx,
                    "epoch":           epoch_idx,
                    "total_epochs":    total_epochs,
                    "batch_idx":       batch_idx,
                    "num_batches":     num_batches,
                    "avg_loss":        avg_loss,
                    "elapsed_seconds": elapsed,
                })

    return total_loss / num_batches


@torch.no_grad()
def eval_epoch(
    model,
    loader,
    criterion,
    x_static,
    edge_index,
    edge_attr,
    device,
    amp_enabled: bool = False,
    fold_idx=None,
    epoch_idx=None,
    total_epochs=None,
    log_every_batches: int = 25,
    progress_callback=None,
    exp_dir=None,
    hex_ids=None,
):
    model.eval()
    total_loss  = 0.0
    all_preds:  list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    eval_start  = time.time()
    num_batches = max(len(loader), 1)

    for batch_idx, (x_dyn, y_flood) in enumerate(loader, start=1):
        x_dyn   = x_dyn.to(device=device, dtype=torch.float32, non_blocking=True)
        y_flood = y_flood.to(device=device, dtype=torch.float32, non_blocking=True)

        with torch.amp.autocast(device_type="cuda", enabled=amp_enabled):
            preds = model(
                x_static,
                x_dyn.permute(0, 2, 1, 3),
                edge_index,
                edge_attr,
            )

        # -- Optional: spatial graph visualisation on first batch --
        if batch_idx == 1 and exp_dir is not None:
            try:
                sample_probs = preds["flood_prob"][0]
                viz_dir      = Path(exp_dir) / "visualizations"
                save_gnn_spatial_graph(edge_index, sample_probs, epoch_idx, str(viz_dir), hex_ids=hex_ids)
            except Exception as exc:
                print(f"    ??  Could not generate graph viz: {exc}", flush=True)

        preds = cast_prediction_dict(preds)
        targets = build_targets(y_flood)
        batch_loss = criterion(preds, targets)
        if not torch.isfinite(batch_loss):
            raise RuntimeError(
                f"Non-finite val loss at fold={fold_idx} epoch={epoch_idx} batch={batch_idx}: "
                f"{json.dumps(summarize_batch_tensors(preds, targets))}"
            )
        total_loss += batch_loss.item()
        all_preds.append(preds["flood_prob"].clamp(0.0, 1.0).reshape(-1).cpu())
        all_labels.append(y_flood.reshape(-1).cpu())

        if (
            batch_idx == 1
            or batch_idx % max(log_every_batches, 1) == 0
            or batch_idx == num_batches
        ):
            prefix   = f"   [Fold {fold_idx} | Epoch {epoch_idx}/{total_epochs}]"
            avg_loss = total_loss / batch_idx
            elapsed  = time.time() - eval_start
            print(
                f"{prefix} val batch {batch_idx}/{num_batches} "
                f"avg_loss={avg_loss:.4f} elapsed={elapsed:.0f}s",
                flush=True,
            )

    all_preds  = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)

    # -- Fixed-threshold metrics (used for early stopping) --
    # Early stopping uses f1_at_0_5 - the honest, unoptimised metric.
    # Threshold search is reported separately for analysis only; using the
    # best threshold from the val set for early stopping would inflate the
    # metric by overfitting the threshold to validation noise.
    pred_cls  = (all_preds >= 0.5).float()
    tp        = ((pred_cls == 1) & (all_labels == 1)).sum().item()
    fp        = ((pred_cls == 1) & (all_labels == 0)).sum().item()
    fn        = ((pred_cls == 0) & (all_labels == 1)).sum().item()
    precision = tp / (tp + fp + 1e-9)
    recall    = tp / (tp + fn + 1e-9)
    f1_at_0_5 = 2 * precision * recall / (precision + recall + 1e-9)

    # -- Threshold search (informational only - not used for early stopping) --
    best_thr_metrics = {"threshold": 0.5, "precision": precision,
                        "recall": recall, "f1": f1_at_0_5}
    for thr in np.linspace(0.10, 0.90, 17):
        thr = float(thr)
        if abs(thr - 0.5) < 1e-9:
            continue
        pred_cls_t    = (all_preds >= thr).float()
        tp_t          = ((pred_cls_t == 1) & (all_labels == 1)).sum().item()
        fp_t          = ((pred_cls_t == 1) & (all_labels == 0)).sum().item()
        fn_t          = ((pred_cls_t == 0) & (all_labels == 1)).sum().item()
        prec_t        = tp_t / (tp_t + fp_t + 1e-9)
        rec_t         = tp_t / (tp_t + fn_t + 1e-9)
        f1_t          = 2 * prec_t * rec_t / (prec_t + rec_t + 1e-9)
        if f1_t > best_thr_metrics["f1"]:
            best_thr_metrics = {
                "threshold": thr,
                "precision": prec_t,
                "recall":    rec_t,
                "f1":        f1_t,
            }

    # -- AUC-PR: threshold-independent metric for imbalanced classification --
    try:
        from sklearn.metrics import average_precision_score
        auc_pr = average_precision_score(
            all_labels.numpy(), all_preds.numpy()
        )
    except Exception:
        auc_pr = float("nan")

    return {
        "loss":           total_loss / num_batches,
        # f1_at_0_5 is the honest metric; drive early stopping with this.
        "f1_at_0_5":      f1_at_0_5,
        "precision":      precision,
        "recall":         recall,
        "auc_pr":         auc_pr,
        # best_threshold / best_f1 are informational - do not use for model selection.
        "best_threshold": best_thr_metrics["threshold"],
        "best_f1":        best_thr_metrics["f1"],
    }


# ------------------ Expanding Window CV (Step 60) ------------------

def expanding_window_splits(years, val_window: int = 2):
    """
    Yield (train_years, val_years) tuples for expanding-window cross-validation.

    Example with val_window=2:
      train 2004-2012, val 2013-2014
      train 2004-2014, val 2015-2016
      ...
    """
    years = sorted(years)
    min_train = 5  # require at least 5 years of training history
    for i in range(min_train, len(years) - val_window + 1, val_window):
        yield years[:i], years[i: i + val_window]


# ------------------ Main ------------------

def main():
    parser = argparse.ArgumentParser(description="UrbanFlow ST-GNN Training")
    parser.add_argument("--city",     required=True)
    parser.add_argument("--source",   default="openmeteo", choices=["openmeteo", "imerg"])
    parser.add_argument("--exp_name", type=str, default="",
                        help="Optional tag for a separate experiment folder")
    parser.add_argument("--epochs",       type=int,   default=30)
    parser.add_argument("--lr",           type=float, default=1e-3)
    parser.add_argument("--batch_size",   type=int,   default=16)
    parser.add_argument("--seq_len",      type=int,   default=6)
    parser.add_argument("--hidden",       type=int,   default=128)
    parser.add_argument("--use_gat",      action="store_true")
    parser.add_argument("--num_workers",  type=int,   default=4,
                        help="DataLoader worker count; set 0 for debugging")
    parser.add_argument("--persistent_workers", action="store_true",
                        help="Keep DataLoader workers alive across epochs for speed")
    parser.add_argument("--no_amp",       action="store_true",
                        help="Disable automatic mixed precision (AMP)")
    parser.add_argument("--log_every_batches", type=int, default=25,
                        help="Emit a plain-text progress line every N batches")
    parser.add_argument("--progress_mode",
                        choices=["auto", "tqdm", "plain"], default="auto",
                        help="Progress rendering: auto disables tqdm outside TTY")
    parser.add_argument("--min_batch_size", type=int, default=1,
                        help="Smallest batch size to fall back to after CUDA OOM")
    parser.add_argument("--early_stop_patience", type=int, default=8,
                        help="Stop a fold after this many epochs without f1_at_0_5 improvement")
    parser.add_argument("--early_stop_min_delta", type=float, default=1e-4,
                        help="Minimum f1_at_0_5 improvement to reset early-stopping patience")
    parser.add_argument("--no_resume",  action="store_true",
                        help="Start fresh instead of resuming the latest checkpoint")
    parser.add_argument("--smoke",      action="store_true",
                        help="Quick test with minimal data (200 timesteps)")
    parser.add_argument("--seed",       type=int, default=42)
    args = parser.parse_args()
    configure_streams()

    seed_everything(args.seed)
    device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = (device.type == "cuda") and (not args.no_amp)
    print(f"?? Device: {device}  |  AMP: {amp_enabled}", flush=True)

    city     = args.city.lower()
    use_tqdm = should_use_tqdm(args.progress_mode)
    data_dir = get_data_dir()
    exp_root = data_dir / "experiments" / "model_outputs" / args.source

    resume_name = f"{city}_{args.source}"
    if args.exp_name:
        resume_name += f"_{args.exp_name}"
    if args.smoke:
        resume_name += "_smoke"

    resume_dir        = exp_root / f"_resume_{resume_name}"
    checkpoints_dir   = resume_dir / "checkpoints"
    resume_state_path = resume_dir / "resume_state.json"
    runtime_log_path  = resume_dir / "training_runtime_log.jsonl"
    resume_config     = build_resume_config(args)
    saved_state       = None if args.no_resume else load_resume_state(resume_state_path)

    if (
        saved_state
        and saved_state.get("status") != "completed"
        and saved_state.get("config") == resume_config
    ):
        run_id          = saved_state["run_id"]
        exp_dir         = Path(saved_state["exp_dir"])
        all_metrics     = list(saved_state.get("all_metrics", []))
        resume_fold_idx = int(saved_state.get("current_fold_idx", 0))
        resume_epoch    = int(saved_state.get("next_epoch", 1))
        print(
            f"??  Resuming run {run_id} from fold {resume_fold_idx + 1}, "
            f"epoch {resume_epoch}",
            flush=True,
        )
    else:
        run_id          = f"{resume_name}_{uuid.uuid4().hex[:8]}"
        exp_dir         = exp_root / run_id
        all_metrics     = []
        resume_fold_idx = 0
        resume_epoch    = 1
        saved_state     = None
        resume_dir.mkdir(parents=True, exist_ok=True)
        save_resume_state(resume_state_path, {
            "run_id":            run_id,
            "exp_dir":           str(exp_dir),
            "status":            "running",
            "config":            resume_config,
            "created_at":        utc_now_iso(),
            "updated_at":        utc_now_iso(),
            "current_fold_idx":  0,
            "next_epoch":        1,
            "all_metrics":       [],
            "batch_size":        args.batch_size,
            "best_f1":           0.0,
            "stale_epochs":      0,
        })

    exp_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    append_jsonl(runtime_log_path, {
        "event":     "run_started",
        "run_id":    run_id,
        "timestamp": utc_now_iso(),
        "resume":    bool(saved_state),
        "config":    resume_config,
        "exp_dir":   str(exp_dir),
    })
    print(f"?? Training data root: {data_dir}", flush=True)
    print(f"?? Final artifact dir: {exp_dir}", flush=True)
    print(f"??  Resume state dir:  {resume_dir}", flush=True)
    print(f"?? Checkpoints dir:   {checkpoints_dir}", flush=True)
    print(f"?? Progress mode:      {'tqdm' if use_tqdm else 'plain'}", flush=True)

    # -- Mutable runtime state (updated in signal handler) --
    runtime_state = {
        "fold_idx":   None,
        "epoch":      None,
        "batch_size": args.batch_size,
        "best_f1":    0.0,
        "stale_epochs": 0,
    }

    def persist_interrupted_state(signame: str) -> None:
        append_jsonl(runtime_log_path, {
            "event":        "run_interrupted",
            "run_id":       run_id,
            "timestamp":    utc_now_iso(),
            "signal":       signame,
            "fold":         None if runtime_state["fold_idx"] is None
                            else runtime_state["fold_idx"] + 1,
            "epoch":        runtime_state["epoch"],
            "batch_size":   runtime_state["batch_size"],
            "best_f1":      runtime_state["best_f1"],
            "stale_epochs": runtime_state["stale_epochs"],
        })
        base        = load_resume_state(resume_state_path) or {}
        created_at  = base.get("created_at", utc_now_iso())
        save_resume_state(resume_state_path, {
            "run_id":            run_id,
            "exp_dir":           str(exp_dir),
            "status":            "interrupted",
            "config":            resume_config,
            "created_at":        created_at,
            "updated_at":        utc_now_iso(),
            "current_fold_idx":  runtime_state["fold_idx"] or 0,
            "next_epoch":        runtime_state["epoch"] or 1,
            "all_metrics":       base.get("all_metrics", all_metrics),
            "batch_size":        runtime_state["batch_size"],
            "best_f1":           runtime_state["best_f1"],
            "stale_epochs":      runtime_state["stale_epochs"],
            "last_signal":       signame,
        })

    def _signal_handler(signum, _frame):
        signame = signal.Signals(signum).name
        print(f"\n??  Received {signame}; saving resume state before exit.", flush=True)
        persist_interrupted_state(signame)
        raise SystemExit(128 + signum)

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, _signal_handler)

    def record_progress(payload):
        append_jsonl(runtime_log_path, {
            "event":     "batch_progress",
            "run_id":    run_id,
            "timestamp": utc_now_iso(),
            **payload,
        })

    # -- Static data (loaded once; moved to GPU once) --
    X_static, hex_ids, feat_cols = load_static_features(data_dir, city)
    hex_weather_mapping           = load_hex_weather_mapping(data_dir, city, hex_ids)
    edge_index, edge_attr         = load_graph(data_dir, city, hex_ids=hex_ids)
    X_static   = X_static.to(device)
    edge_index = edge_index.to(device)
    edge_attr  = edge_attr.to(device) if edge_attr is not None else None

    # -- Resolve available years --
    weather_path = (
        data_dir / "processed" / city / "weather_high_res"
        / f"{city}_hourly_weather_nodes.parquet"
    )
    import pyarrow.parquet as pq
    import pyarrow.compute as pc
    ts_table = pq.read_table(weather_path, columns=["timestamp"])
    ts_years = sorted(pc.year(ts_table["timestamp"]).unique().to_pylist())
    del ts_table
    gc.collect()

    # -- Build CV splits --
    splits = list(expanding_window_splits(ts_years))

    dyn_cols = get_dynamic_feature_columns(data_dir, city)
    gc.collect()


    # Track the single best (fold, epoch) pair across all CV folds.
    best_fold_checkpoint_path: Optional[Path] = None
    best_fold_f1: float = float("-inf")

    print(f"?? Expanding-window splits: {len(splits)} folds", flush=True)

    pbar_split = tqdm(
        splits, desc="Overall CV Progress", unit="fold", disable=not use_tqdm
    )
    for fold_idx, (train_years, val_years) in enumerate(pbar_split):
        if fold_idx < resume_fold_idx:
            print(f"? Skipping completed fold {fold_idx + 1} from resumed state",
                  flush=True)
            continue

        print(f"\n{'=' * 50}")
        print(f"  FOLD {fold_idx + 1}: Train {train_years[0]}-{train_years[-1]}"
              f" ? Val {val_years[0]}-{val_years[-1]}")
        print(f"{'=' * 50}")
        append_jsonl(runtime_log_path, {
            "event":       "fold_started",
            "run_id":      run_id,
            "timestamp":   utc_now_iso(),
            "fold":        fold_idx + 1,
            "train_years": train_years,
            "val_years":   val_years,
        })

        # -- Load fold data --
        fold_years = list(train_years) + list(val_years)
        print(f"?? Loading data for years: {fold_years}", flush=True)
        dynamic_tensor, label_tensor, timestamps, dyn_cols = load_fold_tensors(
            data_dir, city, args.source, fold_years, list(train_years), hex_ids, hex_weather_mapping
        )

        print("?? Fold tensors ready.", flush=True)
        if args.smoke:
            timestamps = timestamps[:200]
            print(f"   ?? Smoke mode: {len(timestamps)} timesteps", flush=True)
            dynamic_tensor = dynamic_tensor[:len(timestamps)]
            label_tensor = label_tensor[:len(timestamps)]
        gc.collect()

        # -- Split into train / val subsets --
        ts_arr     = pd.DatetimeIndex(timestamps)
        train_mask = ts_arr.year.isin(train_years)
        val_mask   = ts_arr.year.isin(val_years)

        train_ds = FloodWindowDataset(
            dynamic_tensor[train_mask], label_tensor[train_mask],
            seq_len=args.seq_len, dyn_cols=dyn_cols, keep_dry_ratio=0.30,
        )
        # Validation keeps all eligible windows so metrics are unbiased.
        val_ds = FloodWindowDataset(
            dynamic_tensor[val_mask], label_tensor[val_mask],
            seq_len=args.seq_len, dyn_cols=dyn_cols, keep_dry_ratio=1.0,
        )

        if len(train_ds) == 0 or len(val_ds) == 0:
            print("  ??  Insufficient data for this fold, skipping.", flush=True)
            continue

        # -- Dynamic BCE loss weighting --
        total_samples = label_tensor[train_mask].numel()
        total_floods  = label_tensor[train_mask].sum().item()
        if total_floods > 0:
            raw_weight      = (total_samples - total_floods) / total_floods
            dynamic_pos_weight = min(max(raw_weight, 1.0), 150.0)
        else:
            dynamic_pos_weight = 20.0
        print(f"    ??  pos_weight for BCE: {dynamic_pos_weight:.2f}", flush=True)

        criterion = UrbanFlowLoss(
            pos_weight=dynamic_pos_weight,
            # Hazard and risk labels are not yet available; disable those heads
            # to prevent the loss from training them against fake zero targets.
            w_mse=0.0,
            w_risk=0.0,
            w_graph=0.05,
        ).to(device)

        current_batch_size = (
            int(saved_state.get("batch_size", args.batch_size))
            if saved_state else args.batch_size
        )
        current_batch_size = max(args.min_batch_size, current_batch_size)

        def make_loaders(batch_size: int):
            pin     = device.type == "cuda"
            persist = args.persistent_workers and args.num_workers > 0
            tl = torch.utils.data.DataLoader(
                train_ds, batch_size=batch_size, shuffle=True, drop_last=True,
                num_workers=args.num_workers, pin_memory=pin,
                persistent_workers=persist,
            )
            vl = torch.utils.data.DataLoader(
                val_ds, batch_size=batch_size, shuffle=False,
                num_workers=args.num_workers, pin_memory=pin,
                persistent_workers=persist,
            )
            return tl, vl

        train_loader, val_loader = make_loaders(current_batch_size)

        dyn_gb = (
            dynamic_tensor.numel() * dynamic_tensor.element_size()
            + label_tensor.numel() * label_tensor.element_size()
        ) / (1024 ** 3)
        print(
            f"   Train windows: {len(train_ds):,} | Val windows: {len(val_ds):,} | "
            f"Train batches: {len(train_loader):,} | Val batches: {len(val_loader):,} | "
            f"Fold tensors: {dyn_gb:.2f} GB | Batch size: {current_batch_size}",
            flush=True,
        )

        # -- Re-create model from scratch for this fold --
        model = UrbanFlowSTGNN(
            static_dim=X_static.shape[1],
            dynamic_dim=len(dyn_cols),
            hidden_dim=args.hidden,
            seq_len=args.seq_len,
            use_gat=args.use_gat,
        ).to(device)

        # Exclude biases and LayerNorm parameters from weight decay
        decay_params = []
        no_decay_params = []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if "bias" in name or "norm" in name:
                no_decay_params.append(param)
            else:
                decay_params.append(param)
        optimizer = AdamW([
            {"params": decay_params, "weight_decay": 1e-4},
            {"params": no_decay_params, "weight_decay": 0.0},
        ], lr=args.lr)

        # ReduceLROnPlateau: compatible with early stopping (not epoch-count)
        scheduler = ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=3,
        )
        # Linear warmup over the first 5 epochs
        warmup_epochs = 5
        warmup_scheduler = LambdaLR(
            optimizer,
            lr_lambda=lambda ep: min(1.0, (ep + 1) / warmup_epochs),
        )
        amp_scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

        best_f1      = 0.0
        stale_epochs = 0
        cp_path      = None
        start_epoch  = 1

        # -- Resume checkpoint (if applicable) --
        if fold_idx == resume_fold_idx and saved_state:
            cp_path = checkpoints_dir / f"fold_{fold_idx + 1:02d}_epoch_{resume_epoch:03d}.pt"
            if not cp_path.exists():
                cp_path = find_latest_fold_checkpoint(
                    checkpoints_dir, fold_idx, max_epoch=resume_epoch
                )
            if cp_path and cp_path.exists():
                ckpt = torch.load(cp_path, map_location=device, weights_only=True)
                model.load_state_dict(ckpt["model_state"])
                optimizer.load_state_dict(ckpt["optimizer_state"])
                scheduler.load_state_dict(ckpt["scheduler_state"])
                if "warmup_scheduler_state" in ckpt:
                    warmup_scheduler.load_state_dict(ckpt["warmup_scheduler_state"])
                if "scaler_state" in ckpt and amp_enabled:
                    amp_scaler.load_state_dict(ckpt["scaler_state"])
                best_f1      = float(ckpt.get("best_f1", 0.0))
                stale_epochs = int(ckpt.get("stale_epochs", 0))
                start_epoch  = min(int(ckpt.get("epoch", 0)) + 1, args.epochs)
                print(
                    f"   ? Loaded {cp_path.name}; resuming at epoch {start_epoch}",
                    flush=True,
                )
            else:
                start_epoch = 1
                print(
                    f"   ? Resume state found for fold {fold_idx + 1} but no "
                    f"checkpoint exists; restarting from epoch 1",
                    flush=True,
                )

        pbar_epoch = tqdm(
            range(start_epoch, args.epochs + 1),
            desc=f"Fold {fold_idx + 1}",
            unit="epoch",
            leave=False,
            disable=not use_tqdm,
        )

        for epoch in pbar_epoch:
            runtime_state["fold_idx"]   = fold_idx
            runtime_state["epoch"]      = epoch
            runtime_state["batch_size"] = current_batch_size
            runtime_state["best_f1"]    = best_f1
            runtime_state["stale_epochs"] = stale_epochs

            while True:  # retry loop for CUDA OOM
                t0 = time.time()
                print(
                    f"   [Fold {fold_idx + 1}] Starting epoch {epoch}/{args.epochs} "
                    f"with batch_size={current_batch_size}",
                    flush=True,
                )
                try:
                    train_loss = train_epoch(
                        model, train_loader, criterion, optimizer,
                        X_static, edge_index, edge_attr, device,
                        scaler=amp_scaler, amp_enabled=amp_enabled,
                        fold_idx=fold_idx + 1, epoch_idx=epoch,
                        total_epochs=args.epochs,
                        log_every_batches=args.log_every_batches,
                        progress_callback=record_progress,
                    )
                    # Step warmup scheduler during warmup phase, then plateau scheduler
                    if epoch <= warmup_epochs:
                        warmup_scheduler.step()

                    val_metrics = eval_epoch(
                        model, val_loader, criterion,
                        X_static, edge_index, edge_attr, device,
                        amp_enabled=amp_enabled,
                        fold_idx=fold_idx + 1, epoch_idx=epoch,
                        total_epochs=args.epochs,
                        log_every_batches=args.log_every_batches,
                        progress_callback=record_progress,
                        exp_dir=str(exp_dir),
                        hex_ids=hex_ids,
                    )
                    elapsed = time.time() - t0
                    break

                except Exception as exc:
                    if not is_cuda_oom(exc):
                        raise
                    if current_batch_size <= args.min_batch_size:
                        raise
                    new_bs = max(args.min_batch_size, current_batch_size // 2)
                    if new_bs == current_batch_size:
                        raise
                    print(
                        f"   [Fold {fold_idx + 1}] CUDA OOM at epoch {epoch}; "
                        f"reducing batch {current_batch_size} ? {new_bs} and retrying",
                        flush=True,
                    )
                    append_jsonl(runtime_log_path, {
                        "event":            "cuda_oom_retry",
                        "run_id":           run_id,
                        "timestamp":        utc_now_iso(),
                        "fold":             fold_idx + 1,
                        "epoch":            epoch,
                        "old_batch_size":   current_batch_size,
                        "new_batch_size":   new_bs,
                        "error":            str(exc),
                    })
                    current_batch_size = new_bs
                    runtime_state["batch_size"] = current_batch_size
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    gc.collect()
                    train_loader, val_loader = make_loaders(current_batch_size)
                    save_resume_state(resume_state_path, {
                        "run_id":            run_id,
                        "exp_dir":           str(exp_dir),
                        "status":            "running",
                        "config":            resume_config,
                        "created_at":        saved_state.get("created_at") if saved_state else utc_now_iso(),
                        "updated_at":        utc_now_iso(),
                        "current_fold_idx":  fold_idx,
                        "next_epoch":        epoch,
                        "all_metrics":       all_metrics,
                        "batch_size":        current_batch_size,
                        "best_f1":           best_f1,
                        "stale_epochs":      stale_epochs,
                    })

            print(
                f"   [Fold {fold_idx + 1}] Epoch {epoch}/{args.epochs} done "
                f"in {elapsed:.0f}s | train_loss={train_loss:.4f} | "
                f"val_loss={val_metrics['loss']:.4f} | "
                f"f1@0.5={val_metrics['f1_at_0_5']:.4f} | "
                f"precision={val_metrics['precision']:.4f} | "
                f"recall={val_metrics['recall']:.4f} | "
                f"best_thr_f1={val_metrics['best_f1']:.4f} "
                f"@ thr={val_metrics['best_threshold']:.2f}",
                flush=True,
            )
            pbar_epoch.set_postfix({
                "loss":    f"{train_loss:.4f}",
                "f1@0.5":  f"{val_metrics['f1_at_0_5']:.4f}",
            })
            # -- Step ReduceLROnPlateau after warmup --
            if epoch > warmup_epochs:
                scheduler.step(val_metrics["f1_at_0_5"])

            # -- Early stopping: compare against f1_at_0_5 (honest metric) --
            improved = val_metrics["f1_at_0_5"] > (best_f1 + args.early_stop_min_delta)
            if improved:
                best_f1      = val_metrics["f1_at_0_5"]
                stale_epochs = 0
            else:
                stale_epochs += 1
            runtime_state["best_f1"]      = best_f1
            runtime_state["stale_epochs"] = stale_epochs

            # -- Checkpoint (only on improvement to save disk I/O) --
            if improved:
                cp_path = checkpoints_dir / f"fold_{fold_idx + 1:02d}_epoch_{epoch:03d}.pt"
                torch.save({
                    "run_id":         run_id,
                    "fold_idx":       fold_idx,
                    "epoch":          epoch,
                    "best_f1":        best_f1,
                    "stale_epochs":   stale_epochs,
                    "model_state":    model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                    "warmup_scheduler_state": warmup_scheduler.state_dict(),
                    "scaler_state":   amp_scaler.state_dict(),
                    "val_metrics":    val_metrics,
                    "train_loss":     train_loss,
                }, cp_path)

                # Track the globally best (fold, epoch) for final model export.
                if val_metrics["f1_at_0_5"] > best_fold_f1:
                    best_fold_f1               = val_metrics["f1_at_0_5"]
                    best_fold_checkpoint_path  = cp_path

            state = {
                "run_id":            run_id,
                "exp_dir":           str(exp_dir),
                "status":            "running",
                "config":            resume_config,
                "created_at":        saved_state.get("created_at") if saved_state else utc_now_iso(),
                "updated_at":        utc_now_iso(),
                "current_fold_idx":  fold_idx,
                "next_epoch":        min(epoch + 1, args.epochs),
                "all_metrics":       all_metrics,
                "batch_size":        current_batch_size,
                "best_f1":           best_f1,
                "stale_epochs":      stale_epochs,
            }
            save_resume_state(resume_state_path, state)
            append_jsonl(runtime_log_path, {
                "event":            "epoch_checkpoint_saved",
                "run_id":           run_id,
                "timestamp":        utc_now_iso(),
                "fold":             fold_idx + 1,
                "epoch":            epoch,
                "train_loss":       train_loss,
                "val_loss":         val_metrics["loss"],
                "f1_at_0_5":        val_metrics["f1_at_0_5"],
                "precision":        val_metrics["precision"],
                "recall":           val_metrics["recall"],
                "best_thr_f1":      val_metrics["best_f1"],
                "best_threshold":   val_metrics["best_threshold"],
                "elapsed_seconds":  elapsed,
                "checkpoint_path":  str(cp_path) if cp_path else None,
            })

            if stale_epochs >= args.early_stop_patience:
                print(
                    f"   [Fold {fold_idx + 1}] Early stopping after "
                    f"{stale_epochs} stale epochs; best f1@0.5={best_f1:.4f}",
                    flush=True,
                )
                append_jsonl(runtime_log_path, {
                    "event":        "early_stop_triggered",
                    "run_id":       run_id,
                    "timestamp":    utc_now_iso(),
                    "fold":         fold_idx + 1,
                    "epoch":        epoch,
                    "best_f1":      best_f1,
                    "stale_epochs": stale_epochs,
                    "patience":     args.early_stop_patience,
                })
                break

        val_metrics["fold"]        = fold_idx + 1
        val_metrics["train_years"] = f"{train_years[0]}-{train_years[-1]}"
        val_metrics["val_years"]   = f"{val_years[0]}-{val_years[-1]}"
        val_metrics["best_f1"]     = best_f1
        all_metrics.append(val_metrics)
        save_resume_state(resume_state_path, {
            "run_id":            run_id,
            "exp_dir":           str(exp_dir),
            "status":            "running",
            "config":            resume_config,
            "created_at":        saved_state.get("created_at") if saved_state else utc_now_iso(),
            "updated_at":        utc_now_iso(),
            "current_fold_idx":  fold_idx + 1,
            "next_epoch":        1,
            "all_metrics":       all_metrics,
            "batch_size":        current_batch_size,
            "best_f1":           best_f1,
            "stale_epochs":      0,
        })
        append_jsonl(runtime_log_path, {
            "event":       "fold_completed",
            "run_id":      run_id,
            "timestamp":   utc_now_iso(),
            "fold":        fold_idx + 1,
            "best_f1":     best_f1,
            "train_years": train_years,
            "val_years":   val_years,
        })
        saved_state  = load_resume_state(resume_state_path)
        resume_epoch = 1

        # -- Cleanup fold memory --
        shutdown_dataloader(train_loader)
        shutdown_dataloader(val_loader)
        del (
            train_ds, val_ds, train_loader, val_loader,
            dynamic_tensor, label_tensor, criterion, optimizer,
            scheduler, amp_scaler, val_metrics, train_loss
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    # -------------- Export Artifacts (Step 61) ------------------
    print("\n?? Exporting artifacts...", flush=True)
    exp_dir.mkdir(parents=True, exist_ok=True)

    # Export the best epoch from the best CV fold as the serving model.
    # This avoids saving the last fold's weights (which may not be the best).
    if best_fold_checkpoint_path and best_fold_checkpoint_path.exists():
        best_ckpt = torch.load(best_fold_checkpoint_path, map_location="cpu", weights_only=True)
        torch.save(best_ckpt["model_state"], exp_dir / "model.pt")
        shutil.copy2(best_fold_checkpoint_path, exp_dir / "best_fold_checkpoint.pt")
        print(
            f"   Best checkpoint: {best_fold_checkpoint_path.name} "
            f"(f1@0.5={best_fold_f1:.4f})",
            flush=True,
        )
    else:
        # Fallback: no improved epoch was recorded (e.g. smoke run).
        torch.save(model.state_dict(), exp_dir / "model.pt")

    with open(exp_dir / "metrics.json", "w") as f:
        json.dump(all_metrics, f, indent=2, default=str)

    cfg_snap = vars(args).copy()
    cfg_snap["run_id"]       = run_id
    cfg_snap["feature_cols"] = feat_cols
    cfg_snap["num_hexes"]    = len(hex_ids)
    cfg_snap["device"]       = str(device)
    with open(exp_dir / "config_snapshot.yaml", "w") as f:
        yaml.dump(cfg_snap, f)

    save_resume_state(resume_state_path, {
        "run_id":            run_id,
        "exp_dir":           str(exp_dir),
        "status":            "completed",
        "config":            resume_config,
        "created_at":        (saved_state or {}).get("created_at", utc_now_iso()),
        "updated_at":        utc_now_iso(),
        "current_fold_idx":  len(splits),
        "next_epoch":        1,
        "all_metrics":       all_metrics,
        "batch_size":        current_batch_size if "current_batch_size" in locals() else args.batch_size,
        "best_f1":           best_fold_f1 if best_fold_f1 != float("-inf") else 0.0,
        "stale_epochs":      0,
    })
    append_jsonl(runtime_log_path, {
        "event":      "run_completed",
        "run_id":     run_id,
        "timestamp":  utc_now_iso(),
        "exp_dir":    str(exp_dir),
        "num_folds":  len(all_metrics),
    })

    print(f"? Artifacts saved to: {exp_dir}", flush=True)
    print("? Training complete.", flush=True)


if __name__ == "__main__":
    main()



