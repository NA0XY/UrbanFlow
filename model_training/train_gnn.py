"""
UrbanFlow ST-GNN Training Script  (Steps 55, 59-61)
â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
Constructs PyG tensors, runs Expanding-Window temporal CV,
and exports all artifacts. Includes Vectorized Smart Downsampling 
and Spatial Graph Visualizations.

ðŸ— Compute requirement:  **GPU (NVIDIA T4 / V100 â€” 16 GB VRAM)**

Usage
-----
    python model_training/train_gnn.py --city bengaluru --source openmeteo --exp_name fast_run --no_resume
"""

import argparse
import gc
import json
import shutil
import os
import signal
import sys
import time
import uuid
from pathlib import Path
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import yaml
from tqdm.auto import tqdm

# Ensure repo root is in sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "data_pipeline"))
sys.path.insert(0, str(REPO_ROOT / "model_training"))
sys.path.insert(0, str(REPO_ROOT / "utils"))  # Added to access training_viz.py

from config_utils import get_data_dir
from models import UrbanFlowSTGNN, UrbanFlowLoss
from training_viz import save_geographic_h3_map, save_gnn_spatial_graph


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
        "city": args.city.lower(),
        "source": args.source,
        "exp_name": args.exp_name,
        "epochs": args.epochs,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "seq_len": args.seq_len,
        "hidden": args.hidden,
        "use_gat": bool(args.use_gat),
        "smoke": bool(args.smoke),
        "seed": args.seed,
    }


def save_resume_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")


def load_resume_state(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def find_latest_fold_checkpoint(checkpoints_dir: Path, fold_idx: int, max_epoch: Optional[int] = None) -> Optional[Path]:

    pattern = f"fold_{fold_idx + 1:02d}_epoch_*.pt"

    candidates = []

    for checkpoint_path in checkpoints_dir.glob(pattern):

        stem_parts = checkpoint_path.stem.split("_")

        try:

            epoch = int(stem_parts[-1])

        except (TypeError, ValueError):

            continue

        if max_epoch is not None and epoch > max_epoch:

            continue

        candidates.append((epoch, checkpoint_path))

    if not candidates:

        return None

    candidates.sort(key=lambda item: item[0])

    return candidates[-1][1]


def configure_streams() -> None:
    """Prefer line-buffered output so nohup logs update promptly."""
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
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

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ Reproducibility (Step 60) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def seed_everything(seed: int = 42):
    """Lock all random sources for deterministic training."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ Data Loading (Step 55) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def load_graph(data_dir: Path, city: str, hex_ids: list[str] = None):
    """Load directed adjacency (edge_index) and edge weights (slope)."""
    edge_path = data_dir / "processed" / city / f"{city}_surface_edges.parquet"
    df_edges = pd.read_parquet(edge_path)

    if {"source_idx", "target_idx"}.issubset(df_edges.columns):
        src = df_edges["source_idx"].to_numpy(dtype=np.int64)
        dst = df_edges["target_idx"].to_numpy(dtype=np.int64)
    elif {"source", "target"}.issubset(df_edges.columns):
        if hex_ids is None:
            raise ValueError("hex_ids are required when edges use source/target hex columns")
        hex_to_idx = {hex_id: idx for idx, hex_id in enumerate(hex_ids)}
        mapped = df_edges[["source", "target"]].copy()
        mapped["source_idx"] = mapped["source"].map(hex_to_idx)
        mapped["target_idx"] = mapped["target"].map(hex_to_idx)
        mapped.dropna(subset=["source_idx", "target_idx"], inplace=True)
        src = mapped["source_idx"].to_numpy(dtype=np.int64)
        dst = mapped["target_idx"].to_numpy(dtype=np.int64)
    else:
        raise KeyError(
            f"Expected edge columns source_idx/target_idx or source/target in {edge_path}"
        )

    edge_index = torch.tensor(np.stack([src, dst]), dtype=torch.long)

    edge_attr = None
    if "slope" in df_edges.columns:
        edge_attr = torch.tensor(
            df_edges["slope"].values, dtype=torch.float32
        ).unsqueeze(-1)

    return edge_index, edge_attr


def load_static_features(data_dir: Path, city: str):
    """Load the static feature matrix X_static (N, F_s)."""
    import geopandas as gpd

    path = data_dir / "raw" / city / f"{city}_hex_grid_enriched.geojson"
    if not path.exists():
        path = data_dir / "processed" / city / f"{city}_static_features.parquet"

    if str(path).endswith(".geojson"):
        gdf = gpd.read_file(path)
    else:
        gdf = pd.read_parquet(path)

    if "soil_group" in gdf.columns:
        _sg_map = {"A": 0, "B": 1, "C": 2, "D": 3}
        gdf["soil_group_enc"] = (
            gdf["soil_group"].map(_sg_map).fillna(-1).astype(np.int8)
        )

    _EXCLUDE = {"hex_id", "geometry", "is_core", "name", "soil_group"}
    feature_cols = [
        c for c in gdf.columns
        if c not in _EXCLUDE
        and pd.api.types.is_numeric_dtype(gdf[c])
    ]
    static_frame = gdf[feature_cols].copy()
    missing_cols = []
    for col in feature_cols:
        if static_frame[col].isna().any():
            missing_flag = f"{col}_missing"
            static_frame[missing_flag] = static_frame[col].isna().astype(np.float32)
            finite_values = pd.to_numeric(static_frame[col], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
            finite_values = finite_values[np.isfinite(finite_values)]
            median_value = float(np.median(finite_values)) if finite_values.size else np.nan
            if pd.isna(median_value):
                print(f"⚠️ Static feature '{col}' is fully missing; filling with 0.0 and keeping {missing_flag}.", flush=True)
            static_frame[col] = static_frame[col].fillna(0.0 if pd.isna(median_value) else median_value)
            missing_cols.append(missing_flag)

    hex_ids = gdf["hex_id"].tolist()
    X_static = torch.tensor(
        static_frame.values, dtype=torch.float32
    )
    return X_static, hex_ids, feature_cols + missing_cols


def load_hazard_labels(data_dir: Path, city: str, source: str, years: list[int] = None):
    """Load hazard labels from Phase 5 outputs for specific years."""
    hazard_dir = data_dir / "hydrologic_components" / city / source
    if years is None:
        files = sorted(hazard_dir.glob("hazard_*.parquet"))
    else:
        files = [hazard_dir / f"hazard_{y}.parquet" for y in years]
        files = [f for f in files if f.exists()]

    if not files:
        raise FileNotFoundError(f"No hazard files in {hazard_dir}")

    dfs = []
    for f in files:
        dfs.append(pd.read_parquet(f, columns=["timestamp", "hex_id", "flood_label"]))
    df = pd.concat(dfs, ignore_index=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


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


def load_dynamic_features(data_dir: Path, city: str, years: list[int] = None):
    """Load hourly weather matrix X_dynamic for specific years."""
    path = (data_dir / "processed" / city / "weather_high_res"
            / f"{city}_hourly_weather_nodes.parquet")

    if years is None:
        df = _normalize_weather_frame(pd.read_parquet(path))
    else:
        import pyarrow.parquet as pq
        start_ts = pd.Timestamp(f"{min(years)}-01-01", tz="UTC")
        end_ts = pd.Timestamp(f"{max(years)+1}-01-01", tz="UTC")

        table = pq.read_table(
            path,
            filters=[("timestamp", ">=", start_ts), ("timestamp", "<", end_ts)]
        )
        df = _normalize_weather_frame(table.to_pandas())
        del table

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    value_cols = [c for c in df.columns if c not in ("timestamp", "hex_id", "weather_node_id")]
    if value_cols:
        df[value_cols] = df[value_cols].apply(pd.to_numeric, errors="coerce")
    return df


def finite_float64(values) -> np.ndarray:
    numeric = pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
    return numeric[np.isfinite(numeric)]


def fit_dynamic_scaler(dynamic_df: pd.DataFrame, train_years: list[int]) -> tuple[list[str], dict[str, float], dict[str, float]]:
    value_cols = [c for c in dynamic_df.columns if c not in ("timestamp", "hex_id", "weather_node_id")]
    train_mask = dynamic_df["timestamp"].dt.year.isin(train_years)
    train_frame = dynamic_df.loc[train_mask, value_cols]
    means = {}
    stds = {}
    for col in value_cols:
        finite_values = finite_float64(train_frame[col])
        mean = float(finite_values.mean(dtype=np.float64)) if finite_values.size else 0.0
        std = float(finite_values.std(ddof=0, dtype=np.float64)) if finite_values.size else 1.0
        means[col] = mean
        stds[col] = std if np.isfinite(std) and std > 1e-6 else 1.0
    return value_cols, means, stds


def apply_dynamic_scaler(dynamic_df: pd.DataFrame, value_cols: list[str], means: dict[str, float], stds: dict[str, float]) -> pd.DataFrame:
    scaled_df = dynamic_df.copy()
    for col in value_cols:
        numeric = pd.to_numeric(scaled_df[col], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
        invalid_mask = ~np.isfinite(numeric)
        if invalid_mask.any():
            numeric[invalid_mask] = means[col]
        scaled_df[col] = ((numeric - means[col]) / stds[col]).astype(np.float32)
    return scaled_df


def load_hex_weather_mapping(data_dir: Path, city: str, hex_ids: list[str]) -> pd.DataFrame:
    """Load hex->weather-node mapping aligned to the static hex ordering."""
    mapping_path = (
        data_dir / "processed" / city / "weather_high_res"
        / f"{city}_hex_weather_mapping.parquet"
    )
    mapping_df = pd.read_parquet(
        mapping_path,
        columns=["hex_id", "weather_node_id"],
    ).drop_duplicates(subset=["hex_id"])
    return mapping_df.set_index("hex_id").reindex(hex_ids).reset_index()


def build_dynamic_tensor(
    dynamic_df: pd.DataFrame,
    timestamps,
    hex_ids: list[str],
    mapping_df: pd.DataFrame,
) -> tuple[torch.Tensor, list[str]]:
    """Build (T, N, D) dynamic tensor without pandas pivot tables."""
    dyn_cols = [c for c in dynamic_df.columns if c not in ("timestamp", "hex_id", "weather_node_id")]
    T, N, D_dyn = len(timestamps), len(hex_ids), len(dyn_cols)
    dynamic_np = np.zeros((T, N, D_dyn), dtype=np.float16)

    ts_codes = pd.Categorical(dynamic_df["timestamp"], categories=timestamps, ordered=True).codes

    if "hex_id" in dynamic_df.columns:
        hex_codes = pd.Categorical(dynamic_df["hex_id"], categories=hex_ids, ordered=True).codes
        valid_base = (ts_codes >= 0) & (hex_codes >= 0)
        for i, col in enumerate(dyn_cols):
            values = pd.to_numeric(dynamic_df[col], errors="coerce").fillna(0).to_numpy(dtype=np.float16)
            valid = valid_base & np.isfinite(values)
            dynamic_np[ts_codes[valid], hex_codes[valid], i] = values[valid]
    else:
        node_categories = pd.Index(mapping_df["weather_node_id"].dropna().unique())
        node_codes = pd.Categorical(dynamic_df["weather_node_id"], categories=node_categories).codes
        hex_node_codes = pd.Categorical(mapping_df["weather_node_id"], categories=node_categories).codes
        valid_base = (ts_codes >= 0) & (node_codes >= 0)
        valid_hex = hex_node_codes >= 0
        for i, col in enumerate(dyn_cols):
            values = pd.to_numeric(dynamic_df[col], errors="coerce").fillna(0).to_numpy(dtype=np.float16)
            valid = valid_base & np.isfinite(values)
            node_mat = np.zeros((T, len(node_categories)), dtype=np.float16)
            node_mat[ts_codes[valid], node_codes[valid]] = values[valid]
            dynamic_np[:, valid_hex, i] = node_mat[:, hex_node_codes[valid_hex]]

    return torch.from_numpy(dynamic_np), dyn_cols


def build_label_tensor(hazard_df: pd.DataFrame, timestamps, hex_ids: list[str]) -> torch.Tensor:
    """Build (T, N) flood label tensor without pivot tables."""
    T, N = len(timestamps), len(hex_ids)
    labels_np = np.zeros((T, N), dtype=np.uint8)
    ts_codes = pd.Categorical(hazard_df["timestamp"], categories=timestamps, ordered=True).codes
    hex_codes = pd.Categorical(hazard_df["hex_id"], categories=hex_ids, ordered=True).codes
    values = pd.to_numeric(hazard_df["flood_label"], errors="coerce").fillna(0).to_numpy(dtype=np.uint8)
    valid = (ts_codes >= 0) & (hex_codes >= 0)
    labels_np[ts_codes[valid], hex_codes[valid]] = values[valid]
    return torch.from_numpy(labels_np)


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ Sliding Window Dataset (VECTORIZED CLOUDBURST) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

class FloodWindowDataset(torch.utils.data.Dataset):
    """
    Creates (X_dynamic_window, y_label) tuples for each timestamp
    using a sliding window of `seq_len` hours.
    Uses lightning-fast Vectorized Cloudburst Downsampling.
    """
    def __init__(self, dynamic_tensor, label_tensor, seq_len=6, dyn_cols=None, keep_dry_ratio=0.10):
        self.dynamic = dynamic_tensor
        self.labels  = label_tensor
        self.seq_len = seq_len
        
        rain_indices = []
        if dyn_cols is not None:
            rain_indices = [i for i, c in enumerate(dyn_cols) if "rain" in c.lower() or "precip" in c.lower()]
        
        print(f"    â³ Applying Vectorized Smart Downsampling (keep_dry_ratio={keep_dry_ratio})...")
        T = dynamic_tensor.size(0)
        
        # 1. Did it flood? (Keep 100% of Positives)
        flood_mask = self.labels.sum(dim=1) > 0  # Shape: (T,)
        
        # 2. Was there rain? (Cloudburst Detection)
        rain_mask = torch.zeros(T, dtype=torch.bool, device=self.labels.device)
        if rain_indices:
            # Find the max rain in ANY single hexagon for each hour
            hourly_max = self.dynamic[:, :, rain_indices].amax(dim=(1, 2))
            
            # Fast rolling window sum using cumsum
            pad_rain = torch.cat([torch.zeros(1, device=hourly_max.device), hourly_max])
            cumsum_rain = pad_rain.cumsum(dim=0)
            rolling_rain_sum = cumsum_rain[seq_len:T] - cumsum_rain[:T - seq_len]
            
            # Threshold: Only keep if the heaviest localized rain was > 5.0mm over 6 hours
            rain_mask[seq_len:T] = (rolling_rain_sum > 5.0)
        else:
            rain_mask[:] = True  # Fallback
            
        # 3. Easy Negative (Sunny Day): Keep a random subset
        random_mask = torch.rand(T, device=self.labels.device) < keep_dry_ratio
        
        # Combine all logical masks instantly
        final_mask = flood_mask | rain_mask | random_mask
        
        # We only care about valid sequence lengths (t >= seq_len)
        final_mask[:seq_len] = False
        
        # Convert the boolean mask back into a list of valid 't' indices
        self.valid_t = final_mask.nonzero(as_tuple=True)[0].tolist()
                    
        # Calculate and print the compute savings
        original_size = max(T - seq_len, 1)
        new_size = len(self.valid_t)
        reduction = 100 * (1 - (new_size / original_size))
        print(f"    ðŸ“‰ Downsampled windows: {original_size:,} -> {new_size:,} ({reduction:.1f}% reduction in compute!)")

    def __len__(self):
        return len(self.valid_t)

    def __getitem__(self, idx):
        t = self.valid_t[idx]
        x_window = self.dynamic[t - self.seq_len: t]  # (T, N, D)
        y = self.labels[t]                            # (N,)
        return x_window, y


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ Training Loop â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def build_targets(y_flood: torch.Tensor) -> dict:
    return {
        "flood_label": y_flood,
        "hazard_mm": torch.zeros_like(y_flood),
        "risk_score": torch.zeros_like(y_flood),
        "graph_total": y_flood.sum(dim=1),
    }


def cast_prediction_dict(preds: dict) -> dict:
    return {
        key: value.float() if torch.is_tensor(value) else value
        for key, value in preds.items()
    }


# Deprecated notebook-derived path retained only temporarily for diff safety.
def _legacy_train_epoch_unused(model, loader, criterion, optimizer, x_static,
                edge_index, edge_attr, device, scaler=None, amp_enabled: bool = False,
                fold_idx=None, epoch_idx=None, total_epochs=None,
                log_every_batches=25, progress_callback=None):
    model.train()
    total_loss = 0.0
    epoch_start = time.time()
    num_batches = max(len(loader), 1)

    for batch_idx, (x_dyn, y_flood) in enumerate(loader, start=1):
        x_dyn = x_dyn.to(device=device, dtype=torch.float32, non_blocking=True)    # (B, T, N, D)
        y_flood = y_flood.to(device=device, dtype=torch.float32, non_blocking=True)  # (B, N)

        preds = model(
            x_static,
            x_dyn.permute(0, 2, 1, 3),   # (B, N, T, D)
            edge_index,
            edge_attr,
        )
        targets = {
            "flood_label":  y_flood,
            "hazard_mm":    torch.zeros_like(y_flood),  # placeholder
            "risk_score":   torch.zeros_like(y_flood),
            "graph_total":  y_flood.sum(dim=1),
        }

        loss = criterion(preds, build_targets(y_flood))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()

        if (
            batch_idx == 1
            or batch_idx % max(log_every_batches, 1) == 0
            or batch_idx == num_batches
        ):
            prefix = f"   [Fold {fold_idx} | Epoch {epoch_idx}/{total_epochs}]"
            avg_loss = total_loss / batch_idx
            elapsed = time.time() - epoch_start
            print(
                f"{prefix} train batch {batch_idx}/{num_batches} "
                f"avg_loss={avg_loss:.4f} elapsed={elapsed:.0f}s",
                flush=True,
            )
            if progress_callback is not None:
                progress_callback({
                    "phase": "train",
                    "fold": fold_idx,
                    "epoch": epoch_idx,
                    "total_epochs": total_epochs,
                    "batch_idx": batch_idx,
                    "num_batches": num_batches,
                    "avg_loss": avg_loss,
                    "elapsed_seconds": elapsed,
                })

    return total_loss / max(len(loader), 1)


@torch.no_grad()
def _legacy_eval_epoch_unused(model, loader, criterion, x_static,
               edge_index, edge_attr, device,
               fold_idx=None, epoch_idx=None, total_epochs=None,
               log_every_batches=25, progress_callback=None, exp_dir=None, hex_ids=None):
    model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []
    eval_start = time.time()
    num_batches = max(len(loader), 1)

    for batch_idx, (x_dyn, y_flood) in enumerate(loader, start=1):
        x_dyn   = x_dyn.to(device=device, dtype=torch.float32)
        y_flood = y_flood.to(device=device, dtype=torch.float32)
        preds = model(
            x_static,
            x_dyn.permute(0, 2, 1, 3),
            edge_index,
            edge_attr,
        )
        
        # â”€â”€ Viz Hook: Generate graph visualization on first batch of validation â”€â”€
        if batch_idx == 1 and exp_dir is not None:
            try:
                sample_probs = preds["flood_prob"][0] 
                viz_dir = Path(exp_dir) / "visualizations"
                save_gnn_spatial_graph(edge_index, sample_probs, epoch_idx, str(viz_dir))
            except Exception as e:
                print(f"    âš ï¸ Could not generate graph viz: {e}")

        targets = {
            "flood_label": y_flood,
            "hazard_mm":   torch.zeros_like(y_flood),
            "risk_score":  torch.zeros_like(y_flood),
            "graph_total": y_flood.sum(dim=1),
        }
        total_loss += criterion(preds, build_targets(y_flood)).item()
        all_preds.append(preds["flood_prob"].reshape(-1).cpu())
        all_labels.append(y_flood.reshape(-1).cpu())

        if (
            batch_idx == 1
            or batch_idx % max(log_every_batches, 1) == 0
            or batch_idx == num_batches
        ):
            prefix = f"   [Fold {fold_idx} | Epoch {epoch_idx}/{total_epochs}]"
            avg_loss = total_loss / batch_idx
            elapsed = time.time() - eval_start
            print(
                f"{prefix} val batch {batch_idx}/{num_batches} "
                f"avg_loss={avg_loss:.4f} elapsed={elapsed:.0f}s",
                flush=True,
            )

    all_preds  = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)

    # Metrics
    pred_cls = (all_preds >= 0.5).float()
    tp = ((pred_cls == 1) & (all_labels == 1)).sum().item()
    fp = ((pred_cls == 1) & (all_labels == 0)).sum().item()
    fn = ((pred_cls == 0) & (all_labels == 1)).sum().item()
    precision = tp / (tp + fp + 1e-9)
    recall    = tp / (tp + fn + 1e-9)
    f1        = 2 * precision * recall / (precision + recall + 1e-9)

    baseline_metrics = {
        "threshold": 0.5,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }

    best_metrics = baseline_metrics
    for threshold in np.linspace(0.10, 0.90, 17):
        if abs(float(threshold) - 0.5) < 1e-9:
            continue
        pred_cls = (all_preds >= float(threshold)).float()
        tp = ((pred_cls == 1) & (all_labels == 1)).sum().item()
        fp = ((pred_cls == 1) & (all_labels == 0)).sum().item()
        fn = ((pred_cls == 0) & (all_labels == 1)).sum().item()
        precision_thr = tp / (tp + fp + 1e-9)
        recall_thr = tp / (tp + fn + 1e-9)
        f1_thr = 2 * precision_thr * recall_thr / (precision_thr + recall_thr + 1e-9)
        if f1_thr > best_metrics["f1"]:
            best_metrics = {
                "threshold": float(threshold),
                "precision": precision_thr,
                "recall": recall_thr,
                "f1": f1_thr,
            }

    return {
        "loss": total_loss / max(len(loader), 1),
        "precision": best_metrics["precision"],
        "recall": best_metrics["recall"],
        "f1": best_metrics["f1"],
        "threshold": best_metrics["threshold"],
        "f1_at_0_5": baseline_metrics["f1"],
    }


def train_epoch_v2(model, loader, criterion, optimizer, x_static,
                   edge_index, edge_attr, device, scaler=None, amp_enabled: bool = False,
                   fold_idx=None, epoch_idx=None, total_epochs=None,
                   log_every_batches=25, progress_callback=None):
    model.train()
    total_loss = 0.0
    epoch_start = time.time()
    num_batches = max(len(loader), 1)

    for batch_idx, (x_dyn, y_flood) in enumerate(loader, start=1):
        x_dyn = x_dyn.to(device=device, dtype=torch.float32, non_blocking=True)
        y_flood = y_flood.to(device=device, dtype=torch.float32, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", enabled=amp_enabled):
            preds = model(
                x_static,
                x_dyn.permute(0, 2, 1, 3),
                edge_index,
                edge_attr,
            )
        loss = criterion(cast_prediction_dict(preds), build_targets(y_flood))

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
            prefix = f"   [Fold {fold_idx} | Epoch {epoch_idx}/{total_epochs}]"
            avg_loss = total_loss / batch_idx
            elapsed = time.time() - epoch_start
            print(
                f"{prefix} train batch {batch_idx}/{num_batches} "
                f"avg_loss={avg_loss:.4f} elapsed={elapsed:.0f}s",
                flush=True,
            )
            if progress_callback is not None:
                progress_callback({
                    "phase": "train",
                    "fold": fold_idx,
                    "epoch": epoch_idx,
                    "total_epochs": total_epochs,
                    "batch_idx": batch_idx,
                    "num_batches": num_batches,
                    "avg_loss": avg_loss,
                    "elapsed_seconds": elapsed,
                })

    return total_loss / max(len(loader), 1)


@torch.no_grad()
# Deprecated notebook-derived path retained only temporarily for diff safety.
def eval_epoch_v2(model, loader, criterion, x_static,
                  edge_index, edge_attr, device,
                  fold_idx=None, epoch_idx=None, total_epochs=None,
                  log_every_batches=25, progress_callback=None, exp_dir=None, hex_ids=None):
    model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []
    eval_start = time.time()
    num_batches = max(len(loader), 1)
    amp_enabled = device.type == "cuda"

    for batch_idx, (x_dyn, y_flood) in enumerate(loader, start=1):
        x_dyn = x_dyn.to(device=device, dtype=torch.float32, non_blocking=True)
        y_flood = y_flood.to(device=device, dtype=torch.float32, non_blocking=True)

        with torch.amp.autocast(device_type="cuda", enabled=amp_enabled):
            preds = model(
                x_static,
                x_dyn.permute(0, 2, 1, 3),
                edge_index,
                edge_attr,
            )
        batch_loss = criterion(cast_prediction_dict(preds), build_targets(y_flood))

        if batch_idx == 1 and exp_dir is not None:
            try:
                sample_probs = preds["flood_prob"][0]
                viz_dir = Path(exp_dir) / "visualizations"
                save_gnn_spatial_graph(edge_index, sample_probs, epoch_idx, str(viz_dir))
            except Exception as e:
                print(f"    ⚠️ Could not generate graph viz: {e}")

        total_loss += batch_loss.item()
        all_preds.append(preds["flood_prob"].reshape(-1).cpu())
        all_labels.append(y_flood.reshape(-1).cpu())

        if (
            batch_idx == 1
            or batch_idx % max(log_every_batches, 1) == 0
            or batch_idx == num_batches
        ):
            prefix = f"   [Fold {fold_idx} | Epoch {epoch_idx}/{total_epochs}]"
            avg_loss = total_loss / batch_idx
            elapsed = time.time() - eval_start
            print(
                f"{prefix} val batch {batch_idx}/{num_batches} "
                f"avg_loss={avg_loss:.4f} elapsed={elapsed:.0f}s",
                flush=True,
            )

    all_preds = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)

    pred_cls = (all_preds >= 0.5).float()
    tp = ((pred_cls == 1) & (all_labels == 1)).sum().item()
    fp = ((pred_cls == 1) & (all_labels == 0)).sum().item()
    fn = ((pred_cls == 0) & (all_labels == 1)).sum().item()
    precision = tp / (tp + fp + 1e-9)
    recall = tp / (tp + fn + 1e-9)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)

    baseline_metrics = {
        "threshold": 0.5,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }

    best_metrics = baseline_metrics
    for thr in np.linspace(0.10, 0.90, 17):
        thr = float(thr)
        if abs(thr - 0.5) < 1e-9:
            continue
        pred_cls = (all_preds >= thr).float()
        tp = ((pred_cls == 1) & (all_labels == 1)).sum().item()
        fp = ((pred_cls == 1) & (all_labels == 0)).sum().item()
        fn = ((pred_cls == 0) & (all_labels == 1)).sum().item()
        precision_thr = tp / (tp + fp + 1e-9)
        recall_thr = tp / (tp + fn + 1e-9)
        f1_thr = 2 * precision_thr * recall_thr / (precision_thr + recall_thr + 1e-9)
        if f1_thr > best_metrics["f1"]:
            best_metrics = {
                "threshold": thr,
                "precision": precision_thr,
                "recall": recall_thr,
                "f1": f1_thr,
            }

    return {
        "loss": total_loss / max(len(loader), 1),
        "precision": best_metrics["precision"],
        "recall": best_metrics["recall"],
        "f1": best_metrics["f1"],
        "threshold": best_metrics["threshold"],
        "f1_at_0_5": baseline_metrics["f1"],
    }


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ Expanding Window CV (Step 60) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def expanding_window_splits(years, val_window=2):
    """
    Yield (train_years, val_years) tuples.
    E.g. train 2004-2012, val 2013-2014;
         train 2004-2014, val 2015-2016 â€¦
    """
    years = sorted(years)
    min_train = 5  # at least 5 years of training data
    for i in range(min_train, len(years) - val_window + 1, val_window):
        train_yrs = years[:i]
        val_yrs   = years[i: i + val_window]
        yield train_yrs, val_yrs


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ Main â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def main():
    parser = argparse.ArgumentParser(description="UrbanFlow ST-GNN Training")
    parser.add_argument("--city", required=True)
    parser.add_argument("--source", default="openmeteo",
                        choices=["openmeteo", "imerg"])
    parser.add_argument("--exp_name", type=str, default="",
                        help="Optional tag to create a separate experiment folder (e.g., 'v2_fast')")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--seq_len", type=int, default=6)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--use_gat", action="store_true")
    parser.add_argument("--log_every_batches", type=int, default=25,
                        help="Emit a plain-text progress line every N train/val batches")
    parser.add_argument("--progress_mode", choices=["auto", "tqdm", "plain"], default="auto",
                        help="Progress rendering mode; auto disables tqdm in nohup/non-TTY runs")
    parser.add_argument("--min_batch_size", type=int, default=1,
                        help="Smallest batch size to fall back to after CUDA OOM")
    parser.add_argument("--num_workers", type=int, default=4,

                        help="DataLoader worker count; reduce to 2 on smaller machines")

    parser.add_argument("--early_stop_patience", type=int, default=8,
                        help="Stop a fold if validation F1 does not improve for this many epochs")
    parser.add_argument("--early_stop_min_delta", type=float, default=1e-4,
                        help="Minimum validation F1 improvement to reset early stopping patience")
    parser.add_argument("--no_resume", action="store_true",
                        help="Start a fresh run instead of resuming the latest checkpoint state")
    parser.add_argument("--smoke", action="store_true",
                        help="Quick test with minimal data")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    configure_streams()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"ðŸ”§ Device: {device}")

    city     = args.city.lower()
    use_tqdm = should_use_tqdm(args.progress_mode)
    data_dir = get_data_dir()
    exp_root = data_dir / "experiments" / "model_outputs" / args.source
    
    resume_name = f"{city}_{args.source}"
    if args.exp_name:
        resume_name += f"_{args.exp_name}"
    if args.smoke:
        resume_name += "_smoke"
        
    resume_dir = exp_root / f"_resume_{resume_name}"
    checkpoints_dir = resume_dir / "checkpoints"
    resume_state_path = resume_dir / "resume_state.json"
    runtime_log_path = resume_dir / "training_runtime_log.jsonl"
    resume_config = build_resume_config(args)
    saved_state = None if args.no_resume else load_resume_state(resume_state_path)

    if (
        saved_state
        and saved_state.get("status") != "completed"
        and saved_state.get("config") == resume_config
    ):
        run_id = saved_state["run_id"]
        exp_dir = Path(saved_state["exp_dir"])
        all_metrics = list(saved_state.get("all_metrics", []))
        resume_fold_idx = int(saved_state.get("current_fold_idx", 0))
        resume_epoch = int(saved_state.get("next_epoch", 1))
        print(
            f"â™»ï¸ Resuming run {run_id} from fold {resume_fold_idx + 1}, epoch {resume_epoch}",
            flush=True,
        )
    else:
        run_id = f"{resume_name}_{uuid.uuid4().hex[:8]}"
        exp_dir = exp_root / run_id
        all_metrics = []
        resume_fold_idx = 0
        resume_epoch = 1
        saved_state = None
        resume_dir.mkdir(parents=True, exist_ok=True)
        state = {
            "run_id": run_id,
            "exp_dir": str(exp_dir),
            "status": "running",
            "config": resume_config,
            "created_at": utc_now_iso(),
            "updated_at": utc_now_iso(),
            "current_fold_idx": 0,
            "next_epoch": 1,
            "all_metrics": [],
            "batch_size": args.batch_size,
            "best_f1": 0.0,
            "stale_epochs": 0,
        }
        save_resume_state(resume_state_path, state)

    exp_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    append_jsonl(runtime_log_path, {
        "event": "run_started",
        "run_id": run_id,
        "timestamp": utc_now_iso(),
        "resume": bool(saved_state),
        "config": resume_config,
        "exp_dir": str(exp_dir),
    })
    print(f"ðŸ“‚ Training data root: {data_dir}", flush=True)
    print(f"ðŸ’¾ Final artifact dir: {exp_dir}", flush=True)
    print(f"â™»ï¸ Resume state dir: {resume_dir}", flush=True)
    print(f"ðŸ§± Checkpoints dir: {checkpoints_dir}", flush=True)
    print(f"📟 Progress mode: {'tqdm' if use_tqdm else 'plain'}", flush=True)

    runtime_state = {
        "fold_idx": None,
        "epoch": None,
        "batch_size": args.batch_size,
        "best_f1": 0.0,
        "stale_epochs": 0,
    }

    def persist_interrupted_state(signame: str) -> None:
        append_jsonl(runtime_log_path, {
            "event": "run_interrupted",
            "run_id": run_id,
            "timestamp": utc_now_iso(),
            "signal": signame,
            "fold": None if runtime_state["fold_idx"] is None else runtime_state["fold_idx"] + 1,
            "epoch": runtime_state["epoch"],
            "batch_size": runtime_state["batch_size"],
            "best_f1": runtime_state["best_f1"],
            "stale_epochs": runtime_state["stale_epochs"],
        })
        base_state = load_resume_state(resume_state_path) or {}
        created_at = base_state.get("created_at", utc_now_iso())
        current_fold_idx = runtime_state["fold_idx"] if runtime_state["fold_idx"] is not None else 0
        next_epoch = runtime_state["epoch"] if runtime_state["epoch"] is not None else 1
        save_resume_state(resume_state_path, {
            "run_id": run_id,
            "exp_dir": str(exp_dir),
            "status": "interrupted",
            "config": resume_config,
            "created_at": created_at,
            "updated_at": utc_now_iso(),
            "current_fold_idx": current_fold_idx,
            "next_epoch": next_epoch,
            "all_metrics": base_state.get("all_metrics", all_metrics),
            "batch_size": runtime_state["batch_size"],
            "best_f1": runtime_state["best_f1"],
            "stale_epochs": runtime_state["stale_epochs"],
            "last_signal": signame,
        })

    def _signal_handler(signum, _frame):
        signame = signal.Signals(signum).name
        print(f"\n⚠️ Received {signame}; saving resume state before exit.", flush=True)
        persist_interrupted_state(signame)
        raise SystemExit(128 + signum)

    for handled_signal in (signal.SIGINT, signal.SIGTERM):
        signal.signal(handled_signal, _signal_handler)

    def record_progress(payload):
        append_jsonl(runtime_log_path, {
            "event": "batch_progress",
            "run_id": run_id,
            "timestamp": utc_now_iso(),
            **payload,
        })

    X_static, hex_ids, feat_cols = load_static_features(data_dir, city)
    hex_weather_mapping = load_hex_weather_mapping(data_dir, city, hex_ids)
    edge_index, edge_attr = load_graph(data_dir, city, hex_ids=hex_ids)
    X_static = X_static.to(device)
    edge_index = edge_index.to(device)
    edge_attr = edge_attr.to(device) if edge_attr is not None else None

    # â”€â”€ Resolve years â”€â”€
    weather_path = (data_dir / "processed" / city / "weather_high_res"
                    / f"{city}_hourly_weather_nodes.parquet")
    import pyarrow.parquet as pq
    import pyarrow.compute as pc
    ts_table = pq.read_table(weather_path, columns=["timestamp"])
    ts_years = sorted(pc.year(ts_table["timestamp"]).unique().to_pylist())
    del ts_table
    gc.collect()

    # â”€â”€ Expanding Window CV (Step 60) â”€â”€
    splits = list(expanding_window_splits(ts_years))
    dynamic_probe = load_dynamic_features(data_dir, city, years=ts_years[:1])
    dyn_cols = [
        c for c in dynamic_probe.columns
        if c not in ("timestamp", "hex_id", "weather_node_id")
    ]
    del dynamic_probe
    gc.collect()

    model = UrbanFlowSTGNN(
        static_dim=X_static.shape[1],
        dynamic_dim=len(dyn_cols),
        hidden_dim=args.hidden,
        seq_len=args.seq_len,
        use_gat=args.use_gat,
    ).to(device)
    best_fold_checkpoint_path = None
    best_fold_f1 = float("-inf")
    print(f"ðŸ“Š Expanding-window splits: {len(splits)} folds")

    pbar_split = tqdm(splits, desc="Overall CV Progress", unit="fold", disable=not use_tqdm)
    for fold_idx, (train_years, val_years) in enumerate(pbar_split):
        if fold_idx < resume_fold_idx:
            print(f"â†ª Skipping completed fold {fold_idx + 1} from resumed state", flush=True)
            continue

        print(f"\n{'='*50}")
        print(f"  FOLD {fold_idx+1}: Train {train_years[0]}-{train_years[-1]} "
              f"â†’ Val {val_years[0]}-{val_years[-1]}")
        print(f"{'='*50}")
        append_jsonl(runtime_log_path, {
            "event": "fold_started",
            "run_id": run_id,
            "timestamp": utc_now_iso(),
            "fold": fold_idx + 1,
            "train_years": train_years,
            "val_years": val_years,
        })

        # â”€â”€ Load data for THIS fold only â”€â”€
        fold_years = list(train_years) + list(val_years)
        print(f"ðŸ“‚ Loading data for years: {fold_years}")

        hazard_df = load_hazard_labels(data_dir, city, args.source, years=fold_years)
        dynamic_df = load_dynamic_features(data_dir, city, years=fold_years)
        scale_cols, dyn_means, dyn_stds = fit_dynamic_scaler(dynamic_df, train_years)
        dynamic_df = apply_dynamic_scaler(dynamic_df, scale_cols, dyn_means, dyn_stds)

        # â”€â”€ Build fold-specific tensors â”€â”€
        print("ðŸ”¨ Building fold tensors â€¦")
        timestamps = sorted(hazard_df["timestamp"].unique())
        if args.smoke:
            timestamps = timestamps[:200]
            print(f"   ðŸ”¥ Smoke mode: using first {len(timestamps)} timesteps")

        dynamic_tensor, dyn_cols = build_dynamic_tensor(
            dynamic_df,
            timestamps,
            hex_ids,
            hex_weather_mapping,
        )
        label_tensor = build_label_tensor(hazard_df, timestamps, hex_ids)

        del hazard_df, dynamic_df
        gc.collect()

        # â”€â”€ Split masks â”€â”€
        ts_arr = pd.DatetimeIndex(timestamps)
        train_mask = ts_arr.year.isin(train_years)
        val_mask   = ts_arr.year.isin(val_years)

        train_ds = FloodWindowDataset(
            dynamic_tensor[train_mask], label_tensor[train_mask], args.seq_len, dyn_cols=dyn_cols, keep_dry_ratio=0.10
        )
        # Validation keeps every eligible window so metrics stay unbiased.
        val_ds = FloodWindowDataset(
            dynamic_tensor[val_mask], label_tensor[val_mask], args.seq_len, dyn_cols=dyn_cols, keep_dry_ratio=1.0
        )

        if len(train_ds) == 0 or len(val_ds) == 0:
            print("  âš ï¸ Insufficient data for this fold, skipping.")
            continue

        # â”€â”€ Dynamic BCE Loss Weighting â”€â”€
        total_train_samples = label_tensor[train_mask].numel()
        total_train_floods = label_tensor[train_mask].sum().item()
        
        if total_train_floods > 0:
            calculated_weight = (total_train_samples - total_train_floods) / total_train_floods
            dynamic_pos_weight = min(max(calculated_weight, 20.0), 150.0)
        else:
            dynamic_pos_weight = 20.0
            
        print(f"    âš–ï¸ Calculated pos_weight for BCE Loss: {dynamic_pos_weight:.2f}")
        criterion = UrbanFlowLoss(
            pos_weight=dynamic_pos_weight,
            # Hazard/risk labels are not available yet, so keep these heads dormant
            # instead of training them against fake zeros.
            w_mse=0.0,
            w_risk=0.0,
        ).to(device)

        current_batch_size = int(saved_state.get("batch_size", args.batch_size)) if saved_state else args.batch_size
        current_batch_size = max(args.min_batch_size, current_batch_size)

        def make_loaders(batch_size: int):
            pin_memory = device.type == "cuda"
            persistent_workers = args.num_workers > 0
            train_loader_local = torch.utils.data.DataLoader(
                train_ds,
                batch_size=batch_size,
                shuffle=True,
                drop_last=True,
                num_workers=args.num_workers,
                pin_memory=pin_memory,
                persistent_workers=persistent_workers
            )
            val_loader_local = torch.utils.data.DataLoader(
                val_ds,
                batch_size=batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=pin_memory,
                persistent_workers=persistent_workers
            )
            return train_loader_local, val_loader_local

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

        # Reset model + optimizer each fold
        model.apply(lambda m: m.reset_parameters() if hasattr(m, "reset_parameters") else None)
        optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
        amp_enabled = device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

        best_f1 = 0.0
        stale_epochs = 0
        start_epoch = 1
        if fold_idx == resume_fold_idx and saved_state:
            checkpoint_path = checkpoints_dir / f"fold_{fold_idx + 1:02d}_epoch_{resume_epoch:03d}.pt"
            if not checkpoint_path.exists():

                checkpoint_path = find_latest_fold_checkpoint(

                    checkpoints_dir,

                    fold_idx,

                    max_epoch=resume_epoch,

                )

            if checkpoint_path and checkpoint_path.exists():
                checkpoint = torch.load(checkpoint_path, map_location=device)
                model.load_state_dict(checkpoint["model_state"])
                optimizer.load_state_dict(checkpoint["optimizer_state"])
                scheduler.load_state_dict(checkpoint["scheduler_state"])
                best_f1 = float(checkpoint.get("best_f1", 0.0))
                stale_epochs = int(checkpoint.get("stale_epochs", 0))
                start_epoch = min(int(checkpoint.get("epoch", 0)) + 1, args.epochs)
                print(
                    f"   â†ª Loaded checkpoint {checkpoint_path.name}; resuming at epoch {start_epoch}",
                    flush=True,
                )
            else:
                start_epoch = 1

                print(

                    f"   ↪ Resume state found for fold {fold_idx + 1}, but no checkpoint exists yet; restarting fold from epoch 1",

                    flush=True,

                )
        pbar_epoch = tqdm(range(start_epoch, args.epochs + 1), desc=f"Fold {fold_idx+1}", unit="epoch", leave=False, disable=not use_tqdm)
        for epoch in pbar_epoch:
            runtime_state["fold_idx"] = fold_idx
            runtime_state["epoch"] = epoch
            runtime_state["batch_size"] = current_batch_size
            runtime_state["best_f1"] = best_f1
            runtime_state["stale_epochs"] = stale_epochs
            while True:
                t0 = time.time()
                print(
                    f"   [Fold {fold_idx+1}] Starting epoch {epoch}/{args.epochs} "
                    f"with batch_size={current_batch_size}",
                    flush=True,
                )
                try:
                    train_loss = train_epoch_v2(
                        model, train_loader, criterion, optimizer,
                        X_static, edge_index, edge_attr, device,
                        scaler=scaler, amp_enabled=amp_enabled,
                        fold_idx=fold_idx + 1,
                        epoch_idx=epoch,
                        total_epochs=args.epochs,
                        log_every_batches=args.log_every_batches,
                        progress_callback=record_progress,
                    )
                    scheduler.step()

                    val_metrics = eval_epoch_v2(
                        model, val_loader, criterion,
                        X_static, edge_index, edge_attr, device,
                        fold_idx=fold_idx + 1,
                        epoch_idx=epoch,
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
                    new_batch_size = max(args.min_batch_size, current_batch_size // 2)
                    if new_batch_size == current_batch_size:
                        raise
                    print(
                        f"   [Fold {fold_idx+1}] CUDA OOM at epoch {epoch}; "
                        f"reducing batch size {current_batch_size} -> {new_batch_size} and retrying",
                        flush=True,
                    )
                    append_jsonl(runtime_log_path, {
                        "event": "cuda_oom_retry",
                        "run_id": run_id,
                        "timestamp": utc_now_iso(),
                        "fold": fold_idx + 1,
                        "epoch": epoch,
                        "old_batch_size": current_batch_size,
                        "new_batch_size": new_batch_size,
                        "error": str(exc),
                    })
                    current_batch_size = new_batch_size
                    runtime_state["batch_size"] = current_batch_size
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    gc.collect()
                    train_loader, val_loader = make_loaders(current_batch_size)
                    save_resume_state(resume_state_path, {
                        "run_id": run_id,
                        "exp_dir": str(exp_dir),
                        "status": "running",
                        "config": resume_config,
                        "created_at": saved_state.get("created_at") if saved_state else utc_now_iso(),
                        "updated_at": utc_now_iso(),
                        "current_fold_idx": fold_idx,
                        "next_epoch": epoch,
                        "all_metrics": all_metrics,
                        "batch_size": current_batch_size,
                        "best_f1": best_f1,
                        "stale_epochs": stale_epochs,
                    })

            print(
                f"   [Fold {fold_idx+1}] Epoch {epoch}/{args.epochs} done "
                f"in {elapsed:.0f}s | train_loss={train_loss:.4f} | "
                f"val_loss={val_metrics['loss']:.4f} | "
                f"precision={val_metrics['precision']:.4f} | "
                f"recall={val_metrics['recall']:.4f} | "
                f"f1={val_metrics['f1']:.4f} | thr={val_metrics['threshold']:.2f} "
                f"(f1@0.50={val_metrics['f1_at_0_5']:.4f})",
                flush=True,
            )

            pbar_epoch.set_postfix({
                "loss": f"{train_loss:.4f}",
                "f1": f"{val_metrics['f1']:.4f}"
            })

            improved = val_metrics["f1"] > (best_f1 + args.early_stop_min_delta)
            if improved:
                best_f1 = val_metrics["f1"]
                stale_epochs = 0
            else:
                stale_epochs += 1
            runtime_state["best_f1"] = best_f1
            runtime_state["stale_epochs"] = stale_epochs

            checkpoint_path = checkpoints_dir / f"fold_{fold_idx + 1:02d}_epoch_{epoch:03d}.pt"
            torch.save({
                "run_id": run_id,
                "fold_idx": fold_idx,
                "epoch": epoch,
                "best_f1": best_f1,
                "stale_epochs": stale_epochs,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "val_metrics": val_metrics,
                "train_loss": train_loss,
            }, checkpoint_path)
            if improved and val_metrics["f1"] > best_fold_f1:
                best_fold_f1 = val_metrics["f1"]
                best_fold_checkpoint_path = checkpoint_path
            state = {
                "run_id": run_id,
                "exp_dir": str(exp_dir),
                "status": "running",
                "config": resume_config,
                "created_at": saved_state.get("created_at") if saved_state else utc_now_iso(),
                "updated_at": utc_now_iso(),
                "current_fold_idx": fold_idx,
                "next_epoch": min(epoch + 1, args.epochs),
                "all_metrics": all_metrics,
                "batch_size": current_batch_size,
                "best_f1": best_f1,
                "stale_epochs": stale_epochs,
            }
            save_resume_state(resume_state_path, state)
            append_jsonl(runtime_log_path, {
                "event": "epoch_checkpoint_saved",
                "run_id": run_id,
                "timestamp": utc_now_iso(),
                "fold": fold_idx + 1,
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_metrics["loss"],
                "precision": val_metrics["precision"],
                "recall": val_metrics["recall"],
                "f1": val_metrics["f1"],
                "best_threshold": val_metrics["threshold"],
                "f1_at_0_5": val_metrics["f1_at_0_5"],
                "elapsed_seconds": elapsed,
                "checkpoint_path": str(checkpoint_path),
            })

            if stale_epochs >= args.early_stop_patience:
                print(
                    f"   [Fold {fold_idx+1}] Early stopping triggered after "
                    f"{stale_epochs} stale epochs; best_f1={best_f1:.4f}",
                    flush=True,
                )
                append_jsonl(runtime_log_path, {
                    "event": "early_stop_triggered",
                    "run_id": run_id,
                    "timestamp": utc_now_iso(),
                    "fold": fold_idx + 1,
                    "epoch": epoch,
                    "best_f1": best_f1,
                    "stale_epochs": stale_epochs,
                    "patience": args.early_stop_patience,
                })
                break

        val_metrics["fold"] = fold_idx + 1
        val_metrics["train_years"] = f"{train_years[0]}-{train_years[-1]}"
        val_metrics["val_years"]   = f"{val_years[0]}-{val_years[-1]}"
        val_metrics["best_f1"]     = best_f1
        all_metrics.append(val_metrics)
        save_resume_state(resume_state_path, {
            "run_id": run_id,
            "exp_dir": str(exp_dir),
            "status": "running",
            "config": resume_config,
            "created_at": saved_state.get("created_at") if saved_state else utc_now_iso(),
            "updated_at": utc_now_iso(),
            "current_fold_idx": fold_idx + 1,
            "next_epoch": 1,
            "all_metrics": all_metrics,
            "batch_size": current_batch_size,
            "best_f1": best_f1,
            "stale_epochs": 0,
        })
        append_jsonl(runtime_log_path, {
            "event": "fold_completed",
            "run_id": run_id,
            "timestamp": utc_now_iso(),
            "fold": fold_idx + 1,
            "best_f1": best_f1,
            "train_years": train_years,
            "val_years": val_years,
        })
        saved_state = load_resume_state(resume_state_path)
        resume_epoch = 1

        # â”€â”€ Cleanup fold memory â”€â”€
        del train_ds, val_ds, train_loader, val_loader, dynamic_tensor, label_tensor
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    # â”€â”€ Export Artifacts (Step 61) â”€â”€
    print("\nðŸ’¾ Exporting artifacts â€¦")
    exp_dir.mkdir(parents=True, exist_ok=True)

    # Model weights
    # Export the single best epoch from the single best CV fold as the serving model.
    if best_fold_checkpoint_path and best_fold_checkpoint_path.exists():
        best_checkpoint = torch.load(best_fold_checkpoint_path, map_location="cpu")
        torch.save(best_checkpoint["model_state"], exp_dir / "model.pt")
        shutil.copy2(best_fold_checkpoint_path, exp_dir / "best_fold_checkpoint.pt")
    else:
        torch.save(model.state_dict(), exp_dir / "model.pt")

    # Metrics
    with open(exp_dir / "metrics.json", "w") as f:
        json.dump(all_metrics, f, indent=2, default=str)

    # Config snapshot
    cfg_snap = vars(args)
    cfg_snap["run_id"]      = run_id
    cfg_snap["feature_cols"] = feat_cols
    cfg_snap["num_hexes"]   = len(hex_ids)
    cfg_snap["device"]      = str(device)
    with open(exp_dir / "config_snapshot.yaml", "w") as f:
        yaml.dump(cfg_snap, f)

    save_resume_state(resume_state_path, {
        "run_id": run_id,
        "exp_dir": str(exp_dir),
        "status": "completed",
        "config": resume_config,
        "created_at": saved_state.get("created_at") if saved_state else utc_now_iso(),
        "updated_at": utc_now_iso(),
        "current_fold_idx": len(splits),
        "next_epoch": 1,
        "all_metrics": all_metrics,
        "batch_size": current_batch_size if 'current_batch_size' in locals() else args.batch_size,
        "best_f1": best_fold_f1 if best_fold_f1 != float("-inf") else 0.0,
        "stale_epochs": 0,
    })
    append_jsonl(runtime_log_path, {
        "event": "run_completed",
        "run_id": run_id,
        "timestamp": utc_now_iso(),
        "exp_dir": str(exp_dir),
        "num_folds": len(all_metrics),
    })

    print(f"âœ… Artifacts saved to: {exp_dir}")
    print("âœ… Training complete.")


if __name__ == "__main__":
    main()




