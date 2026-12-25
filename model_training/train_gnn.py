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
import hashlib
import json
import math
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
from torch.optim.swa_utils import AveragedModel, SWALR
from tqdm.auto import tqdm
import yaml

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

# Ensure repo root is in sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "data_pipeline"))
sys.path.insert(0, str(REPO_ROOT / "model_training"))
sys.path.insert(0, str(REPO_ROOT / "utils"))

from config_utils import get_data_dir
from models import UrbanFlowSTGNN, UrbanFlowLoss
from map_advanced_features import compute_api
from training_viz import save_geographic_h3_map, save_gnn_spatial_graph
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss

def calculate_physics_violation_rate(probs, edge_index, elevation, margin=0.1):
    """
    Calculates the % of directed edges where upstream flood probability 
    significantly exceeds downstream flood probability.
    """
    src, dst = edge_index
    
    # Only check edges where water actually flows (src elevation > dst elevation)
    valid_flow_edges = elevation[src] > elevation[dst]
    src_valid = src[valid_flow_edges]
    dst_valid = dst[valid_flow_edges]
    
    if len(src_valid) == 0:
        return 0.0
        
    # A violation occurs if Upstream Prob > Downstream Prob + margin
    violations = probs[src_valid] > (probs[dst_valid] + margin)
    
    violation_rate = violations.sum().item() / len(src_valid)
    return violation_rate

def calculate_advanced_metrics(y_true, y_prob):
    """Calculates PR-AUC and Brier Score."""
    brier = brier_score_loss(y_true, y_prob)
    
    # Only skip PR-AUC on empty batches; Brier Score is always mathematically valid.
    if y_true.sum() == 0:
        return 0.0, brier
        
    pr_auc = average_precision_score(y_true, y_prob)
    return pr_auc, brier

# ------------------ Utilities ------------------

def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_available_cpu_count() -> int:
    """Respect CPU affinity on shared Linux hosts and fall back safely elsewhere."""
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def _summarize_feature_tensor(
    tensor: Optional[torch.Tensor],
    *,
    chunk_rows: int = 250_000,
) -> dict:
    """Compute feature-wise std/max statistics without materializing the full tensor on CPU."""
    if tensor is None:
        return {
            "std": np.zeros(0, dtype=np.float32),
            "max_abs": np.zeros(0, dtype=np.float32),
            "global_max_abs": 0.0,
        }

    detached = tensor.detach()
    if detached.numel() == 0:
        feature_dim = int(detached.shape[-1]) if detached.dim() else 0
        return {
            "std": np.zeros(feature_dim, dtype=np.float32),
            "max_abs": np.zeros(feature_dim, dtype=np.float32),
            "global_max_abs": 0.0,
        }

    if detached.dim() == 1:
        flattened = detached.float().reshape(-1, 1)
    else:
        flattened = detached.float().reshape(-1, detached.shape[-1])

    feature_dim = int(flattened.shape[1]) if flattened.dim() == 2 else 0
    if feature_dim == 0:
        return {
            "std": np.zeros(0, dtype=np.float32),
            "max_abs": np.zeros(0, dtype=np.float32),
            "global_max_abs": 0.0,
        }

    sum_vec = torch.zeros(feature_dim, dtype=torch.float64)
    sumsq_vec = torch.zeros(feature_dim, dtype=torch.float64)
    max_abs_vec = torch.zeros(feature_dim, dtype=torch.float32)
    total_rows = 0

    for start in range(0, int(flattened.shape[0]), chunk_rows):
        chunk = flattened[start:start + chunk_rows].cpu()
        if not chunk.numel():
            continue
        total_rows += int(chunk.shape[0])
        sum_vec += chunk.sum(dim=0, dtype=torch.float64)
        sumsq_vec += chunk.square().sum(dim=0, dtype=torch.float64)
        chunk_max = chunk.abs().max(dim=0).values
        max_abs_vec = torch.maximum(max_abs_vec, chunk_max)
        del chunk, chunk_max

    if total_rows == 0:
        std = np.zeros(feature_dim, dtype=np.float32)
        max_abs = np.zeros(feature_dim, dtype=np.float32)
        global_max_abs = 0.0
    else:
        mean_vec = sum_vec / total_rows
        var_vec = torch.clamp((sumsq_vec / total_rows) - mean_vec.square(), min=0.0)
        std = torch.sqrt(var_vec).to(torch.float32).numpy()
        max_abs = max_abs_vec.numpy()
        global_max_abs = float(max_abs_vec.max().item()) if max_abs_vec.numel() else 0.0

    del flattened, sum_vec, sumsq_vec, max_abs_vec
    gc.collect()

    return {
        "std": std,
        "max_abs": max_abs,
        "global_max_abs": global_max_abs,
    }


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str) + "\n")


def is_cuda_oom(exc: BaseException) -> bool:
    return isinstance(exc, torch.OutOfMemoryError) or "out of memory" in str(exc).lower()


def build_resume_config(args, config: dict) -> dict:
    # Merge command-line overrides with config
    return {
        "city":       args.city.lower(),
        "source":     args.source,
        "exp_name":   args.exp_name,
        "epochs":     args.epochs or config["training"]["epochs"],
        "lr":         args.lr or config["training"]["learning_rate"],
        "batch_size": args.batch_size or config["training"]["batch_size"],
        "seq_len":    args.seq_len or config["hydrology"]["time_of_concentration_hours"],
        "hidden":     args.hidden or config["architecture"]["hidden_dim"],
        "use_gat":    args.use_gat if args.use_gat is not None else (config["architecture"]["model_type"] == "gatv2"),
        "hierarchical": args.hierarchical if args.hierarchical is not None else config["architecture"]["use_hierarchical"],
        "grad_accum_steps": args.grad_accum_steps or config["training"]["grad_accum_steps"],
        "curriculum": args.curriculum if args.curriculum is not None else config["training"]["curriculum"],
        "smoke":      bool(args.smoke),
        "dev":        bool(args.dev),
        "seed":       args.seed or config["training"]["seed"],
        "test_years": sorted(int(y) for y in (getattr(args, "test_years", None) or [])),
        "lead_hours": int(getattr(args, "lead_hours", 1) or 1),
        "depth_input": bool(getattr(args, "depth_input", False)),
        "future_rain": bool(getattr(args, "future_rain", False)),
    }


def save_resume_state(path: Path, state: dict) -> None:
    # Atomic: write a temp file then rename, so an interrupt mid-write can't leave a
    # truncated (unparseable) resume_state.json.
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def atomic_torch_save(obj, path: Path) -> None:
    """torch.save to a temp file, then rename into place. A SIGINT/SIGTERM/preemption during
    the write used to leave a truncated checkpoint that crashed the next resume."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_latest_valid_checkpoint(checkpoints_dir: Path, fold_idx: int, max_epoch: int, device):
    """Newest readable checkpoint of this fold with epoch <= max_epoch; skips unreadable
    (e.g. truncated by an interrupted write) ones and falls back to the previous."""
    ep = max_epoch
    while ep >= 1:
        path = find_latest_fold_checkpoint(checkpoints_dir, fold_idx, max_epoch=ep)
        if path is None:
            return None, None
        try:
            return torch.load(path, map_location=device, weights_only=False), path
        except Exception as exc:
            print(f"   WARN checkpoint {path.name} is unreadable ({type(exc).__name__}); "
                  f"falling back to an earlier one.", flush=True)
            ep = int(path.stem.split("_")[-1]) - 1
    return None, None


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


_MODEL_TYPE_ALIASES = {"gat": "gatv2", "gatv2": "gatv2", "gcn": "gcn"}


def normalize_model_type(value) -> str:
    """
    'gat' and 'gatv2' both mean the GATv2 model; 'gcn' the GCN baseline. Anything else
    raises. (Previously `use_gat = (model_type == "gatv2")` meant a config value of
    'gat' silently trained the GCN while the log still said 'GAT'.)
    """
    key = str(value).strip().lower()
    if key not in _MODEL_TYPE_ALIASES:
        raise ValueError(f"architecture.model_type={value!r} is not one of "
                         f"{sorted(_MODEL_TYPE_ALIASES)}")
    return _MODEL_TYPE_ALIASES[key]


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


def compute_data_hash(*file_paths: Path) -> str:
    h = hashlib.md5()
    for path in sorted(file_paths):
        if not path.exists():
            continue
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
    return h.hexdigest()


# ------------------ Config loading ------------------
def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def resolve_static_feature_path(data_dir: Path, city: str) -> Path:
    raw_path = data_dir / "raw" / city / f"{city}_hex_grid_enriched.geojson"
    if raw_path.exists():
        return raw_path
    return data_dir / "processed" / city / f"{city}_static_features.parquet"


def load_static_feature_frame(data_dir: Path, city: str):
    path = resolve_static_feature_path(data_dir, city)
    if str(path).endswith(".geojson"):
        import geopandas as gpd  # only needed for the geojson source
        return gpd.read_file(path)
    return pd.read_parquet(path)


MIN_HOURS_PER_YEAR = 24 * 30


def resolve_training_years(weather_path: Path, min_hours: int = MIN_HOURS_PER_YEAR) -> list[int]:
    """Years with at least `min_hours` distinct hourly timestamps.

    The weather series starts at 2004-01-01 00:00 IST = 2003-12-31 18:30 UTC, so a naive
    year list contains a 6-hour '2003' with no rain and no labels. Skip such stubs.
    """
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    ts = pc.unique(pq.read_table(weather_path, columns=["timestamp"])["timestamp"])
    counts = pc.value_counts(pc.year(ts)).to_pylist()
    years = sorted(int(c["values"]) for c in counts if c["counts"] >= min_hours)
    skipped = sorted(int(c["values"]) for c in counts if c["counts"] < min_hours)
    if skipped:
        print(f"   -> Skipping partial years {skipped} (< {min_hours} hours of weather).", flush=True)
    return years


def find_feature_index(feature_cols: list[str], candidates: list[str]) -> Optional[int]:
    lowered = {col.lower(): idx for idx, col in enumerate(feature_cols)}
    for candidate in candidates:
        if candidate.lower() in lowered:
            return lowered[candidate.lower()]
    for idx, col in enumerate(feature_cols):
        col_l = col.lower()
        if any(candidate.lower() in col_l for candidate in candidates):
            return idx
    return None


def infer_rainfall_column(columns: list[str]) -> Optional[str]:
    for col in columns:
        col_l = col.lower()
        if "rain" in col_l or "precip" in col_l:
            return col
    return None


def collect_parquet_validation_stats(
    data_dir: Path,
    city: str,
    years: list[int],
    dynamic_feature_names: list[str],
) -> dict:
    rain_col = infer_rainfall_column(dynamic_feature_names)
    stats = {
        "rainfall_idx": find_feature_index(dynamic_feature_names, ["precipitation_mm", "rainfall", "rain", "precip"]),
        "raw_rainfall_min": None,
    }
    if rain_col is None:
        return stats

    min_rainfall = None
    for year in years:
        year_df = load_dynamic_features(data_dir, city, years=[year])
        if rain_col not in year_df.columns:
            continue
        rain_values = pd.to_numeric(year_df[rain_col], errors="coerce").to_numpy(
            dtype=np.float64,
            na_value=np.nan,
        )
        finite = rain_values[np.isfinite(rain_values)]
        if finite.size == 0:
            continue
        current_min = float(finite.min())
        min_rainfall = current_min if min_rainfall is None else min(min_rainfall, current_min)
        del year_df
        gc.collect()

    stats["raw_rainfall_min"] = min_rainfall
    return stats


def validate_urban_graph_data(graph_data, city_name="Bengaluru"):
    print(f"Running Data Validation Suite for {city_name}...", flush=True)

    x_static = graph_data["x_static"]
    x_dynamic = graph_data["x_dynamic"]
    edge_index = graph_data["edge_index"]
    edge_attr = graph_data.get("edge_attr")
    static_feature_names = graph_data.get("static_feature_names", [])
    dynamic_feature_names = graph_data.get("dynamic_feature_names", [])
    dynamic_is_scaled = bool(graph_data.get("dynamic_is_scaled", False))
    rainfall_idx = graph_data.get("rainfall_idx")

    if x_static.dim() != 2:
        raise AssertionError(f"Static features must be 2D [N, F], got shape {tuple(x_static.shape)}")
    if x_dynamic.dim() not in {3, 4}:
        raise AssertionError(
            f"Dynamic features must be 3D or 4D, got shape {tuple(x_dynamic.shape)}"
        )
    if edge_index.dim() != 2:
        raise AssertionError(f"edge_index must be 2D [2, E], got shape {tuple(edge_index.shape)}")

    num_nodes = x_static.shape[0]
    num_edges = edge_index.shape[1]

    if x_dynamic.dim() == 3:
        if x_dynamic.shape[0] == num_nodes:
            dynamic_node_axis = 0
        elif x_dynamic.shape[1] == num_nodes:
            dynamic_node_axis = 1
        else:
            raise AssertionError(
                f"Mismatch: {num_nodes} static nodes but dynamic tensor shape is {tuple(x_dynamic.shape)}."
            )
    else:
        if x_dynamic.shape[1] == num_nodes:
            dynamic_node_axis = 1
        elif x_dynamic.shape[0] == num_nodes:
            dynamic_node_axis = 0
        else:
            raise AssertionError(
                f"Mismatch: {num_nodes} static nodes but batched dynamic tensor shape is {tuple(x_dynamic.shape)}."
            )

    assert edge_index.shape[0] == 2, "edge_index must have shape [2, num_edges]"
    if edge_attr is not None:
        assert edge_attr.shape[0] == num_edges, (
            f"Mismatch: {num_edges} edges but {edge_attr.shape[0]} edge attributes."
        )

    for name, tensor in [
        ("Static Features", x_static),
        ("Dynamic Features", x_dynamic),
        ("Edge Attributes", edge_attr),
    ]:
        if tensor is None:
            continue
        assert not torch.isnan(tensor).any(), f"FATAL: NaNs detected in {name}!"
        assert not torch.isinf(tensor).any(), f"FATAL: Infinite values detected in {name}!"

    if rainfall_idx is None:
        rainfall_idx = find_feature_index(
            dynamic_feature_names,
            ["precipitation_mm", "rainfall", "rain", "precip"],
        )
    raw_rainfall_min = graph_data.get("raw_rainfall_min")
    if rainfall_idx is not None:
        if dynamic_is_scaled:
            if raw_rainfall_min is not None:
                assert raw_rainfall_min >= 0.0, (
                    f"Physical violation: Negative rainfall detected in parquet weather data (min={raw_rainfall_min:.4f} mm)."
                )
            else:
                print(
                    "WARNING: Rainfall feature is scaled and raw parquet minimum was not provided; "
                    "skipping direct non-negative rainfall assertion.",
                    flush=True,
                )
        else:
            if x_dynamic.dim() == 3:
                rainfall_view = x_dynamic[:, :, rainfall_idx]
            else:
                rainfall_view = x_dynamic[..., rainfall_idx]
            assert (rainfall_view >= 0).all(), (
                "Physical violation: Negative rainfall detected in dynamic features."
            )

    elevation_idx = graph_data.get("elevation_idx")
    if elevation_idx is None:
        elevation_idx = find_feature_index(static_feature_names, ["elevation_m", "elevation"])
    if elevation_idx is not None:
        max_elevation = x_static[:, elevation_idx].max().item()
        min_elevation = x_static[:, elevation_idx].min().item()
        if max_elevation > 8000 or min_elevation < -100:
            print(
                f"WARNING: Extreme elevation detected (Min: {min_elevation}, Max: {max_elevation}). Check DEM scaling.",
                flush=True,
            )

    assert edge_index.max().item() < num_nodes, (
        "FATAL: edge_index points to a node ID that does not exist!"
    )
    assert edge_index.min().item() >= 0, "FATAL: edge_index contains a negative node ID!"

    print(
        f"All data validation checks passed for {city_name}. "
        f"(nodes={num_nodes}, edges={num_edges}, dynamic_node_axis={dynamic_node_axis})",
        flush=True,
    )
    return True


def audit_urban_graph_data(
    graph_data,
    city_name: str = "Bengaluru",
    max_report_features: int = 12,
) -> dict:
    """
    Build a structured pre-training audit report around the already-loaded graph
    tensors so notebooks and scripts can fail fast before training begins.
    """
    x_static = graph_data["x_static"]
    x_dynamic = graph_data["x_dynamic"]
    edge_index = graph_data["edge_index"]
    edge_attr = graph_data.get("edge_attr")
    label_tensor = graph_data.get("label_tensor")
    timestamps = graph_data.get("timestamps")
    hex_ids = graph_data.get("hex_ids")
    mapping_df = graph_data.get("mapping_df")
    static_feature_names = graph_data.get("static_feature_names", [])
    dynamic_feature_names = graph_data.get("dynamic_feature_names", [])
    raw_rainfall_min = graph_data.get("raw_rainfall_min")
    scaled_dynamic_diagnostics = graph_data.get("scaled_dynamic_diagnostics") or {}

    num_nodes = int(x_static.shape[0])
    num_edges = int(edge_index.shape[1])
    dynamic_dim = int(x_dynamic.shape[-1]) if x_dynamic.dim() >= 1 else 0
    time_steps = int(x_dynamic.shape[0]) if x_dynamic.dim() == 3 else int(x_dynamic.shape[-2])

    report = {
        "city": city_name,
        "summary": {
            "num_nodes": num_nodes,
            "num_edges": num_edges,
            "static_dim": int(x_static.shape[1]) if x_static.dim() == 2 else None,
            "dynamic_dim": dynamic_dim,
            "time_steps": time_steps,
            "num_hex_ids": len(hex_ids) if hex_ids is not None else None,
        },
        "graph": {},
        "features": {},
        "labels": {},
        "timestamps": {},
        "mapping": {},
        "warnings": [],
        "failures": [],
    }

    src, dst = edge_index
    if num_edges:
        unique_edges = int(torch.unique(edge_index.t().contiguous(), dim=0).shape[0])
    else:
        unique_edges = 0
    degree = torch.bincount(torch.cat([src, dst]), minlength=num_nodes) if num_edges else torch.zeros(num_nodes, dtype=torch.long)
    isolated_nodes = int((degree == 0).sum().item()) if num_nodes else 0
    self_loops = int((src == dst).sum().item()) if num_edges else 0
    duplicate_edges = int(num_edges - unique_edges)

    report["graph"] = {
        "isolated_nodes": isolated_nodes,
        "self_loops": self_loops,
        "duplicate_edges": duplicate_edges,
        "edge_density": float(num_edges / max(num_nodes, 1)),
    }
    if isolated_nodes:
        report["warnings"].append(
            f"{isolated_nodes} nodes are isolated and will never exchange graph messages."
        )
    if self_loops:
        report["warnings"].append(
            f"{self_loops} self-loop edges detected in the directed graph."
        )
    if duplicate_edges:
        report["warnings"].append(
            f"{duplicate_edges} duplicate directed edges detected."
        )

    if edge_attr is not None and edge_attr.numel():
        edge_attr_flat = edge_attr.detach().float().reshape(-1).cpu()
        report["graph"]["edge_attr"] = {
            "min": float(edge_attr_flat.min().item()),
            "max": float(edge_attr_flat.max().item()),
            "mean": float(edge_attr_flat.mean().item()),
            "std": float(edge_attr_flat.std(unbiased=False).item()),
        }
        if torch.isclose(edge_attr_flat.std(unbiased=False), torch.tensor(0.0)):
            report["warnings"].append(
                "Edge attributes have zero variance; slope-driven message passing may be ineffective."
            )

    static_summary = _summarize_feature_tensor(x_static)
    static_std = static_summary["std"]
    static_zero_var_idx = np.where(np.isclose(static_std, 0.0))[0].tolist()
    static_zero_var_features = [
        static_feature_names[idx] if idx < len(static_feature_names) else f"static_{idx}"
        for idx in static_zero_var_idx[:max_report_features]
    ]

    dynamic_summary = _summarize_feature_tensor(x_dynamic) if dynamic_dim else {
        "std": np.zeros(0, dtype=np.float32),
        "max_abs": np.zeros(0, dtype=np.float32),
        "global_max_abs": 0.0,
    }
    dynamic_std = dynamic_summary["std"]
    dynamic_zero_var_idx = np.where(np.isclose(dynamic_std, 0.0))[0].tolist()
    dynamic_zero_var_features = [
        dynamic_feature_names[idx] if idx < len(dynamic_feature_names) else f"dynamic_{idx}"
        for idx in dynamic_zero_var_idx[:max_report_features]
    ]
    dynamic_max_abs = float(dynamic_summary["global_max_abs"])
    dynamic_feature_max_abs = dynamic_summary["max_abs"]
    dynamic_feature_rank = np.argsort(dynamic_feature_max_abs)[::-1].tolist() if len(dynamic_feature_max_abs) else []
    top_dynamic_abs_features = [
        {
            "feature": dynamic_feature_names[idx] if idx < len(dynamic_feature_names) else f"dynamic_{idx}",
            "max_abs": float(dynamic_feature_max_abs[idx]),
        }
        for idx in dynamic_feature_rank[:max_report_features]
    ]
    extreme_dynamic_feature = top_dynamic_abs_features[0] if top_dynamic_abs_features else None

    report["features"] = {
        "static_zero_variance_count": int(len(static_zero_var_idx)),
        "dynamic_zero_variance_count": int(len(dynamic_zero_var_idx)),
        "static_zero_variance_examples": static_zero_var_features,
        "dynamic_zero_variance_examples": dynamic_zero_var_features,
        "dynamic_max_abs_value": dynamic_max_abs,
        "dynamic_top_abs_features": top_dynamic_abs_features,
        "dynamic_extreme_feature": extreme_dynamic_feature,
        "raw_rainfall_min_mm": None if raw_rainfall_min is None else float(raw_rainfall_min),
    }
    if scaled_dynamic_diagnostics:
        report["features"]["scaled_dynamic_diagnostics"] = scaled_dynamic_diagnostics
    if static_zero_var_idx:
        report["warnings"].append(
            f"{len(static_zero_var_idx)} static features have zero variance."
        )
    if dynamic_zero_var_idx:
        report["warnings"].append(
            f"{len(dynamic_zero_var_idx)} dynamic features have zero variance."
        )
    if dynamic_max_abs > 25:
        extreme_summary = ""
        if extreme_dynamic_feature is not None:
            extreme_summary = f" worst feature={extreme_dynamic_feature['feature']}"
        worst_year = scaled_dynamic_diagnostics.get("worst_year")
        if worst_year is not None:
            extreme_summary += f", worst year={worst_year}"
        report["warnings"].append(
            f"Dynamic tensor contains extreme scaled values (max abs={dynamic_max_abs:.2f}{extreme_summary})."
        )

    if timestamps is not None:
        ts_index = pd.DatetimeIndex(timestamps)
        duplicate_ts = int(ts_index.duplicated().sum())
        irregular_gaps = 0
        if len(ts_index) > 1:
            delta_hours = ts_index.to_series().diff().dropna()
            irregular_gaps = int((delta_hours != pd.Timedelta(hours=1)).sum())
        report["timestamps"] = {
            "start": ts_index.min().isoformat() if len(ts_index) else None,
            "end": ts_index.max().isoformat() if len(ts_index) else None,
            "duplicate_count": duplicate_ts,
            "irregular_gap_count": irregular_gaps,
        }
        if duplicate_ts:
            report["failures"].append(
                f"{duplicate_ts} duplicate timestamps detected in the fold tensor timeline."
            )
        if irregular_gaps:
            report["warnings"].append(
                f"{irregular_gaps} non-hourly timestamp gaps detected."
            )

    if label_tensor is not None:
        label_cpu = label_tensor.detach().cpu()
        unique_labels = sorted(int(v) for v in torch.unique(label_cpu).tolist())
        positive_count = int((label_cpu > 0).sum().item())
        total_count = int(label_cpu.numel())
        positive_rate = float(positive_count / max(total_count, 1))
        positive_timesteps = int((label_cpu.sum(dim=1) > 0).sum().item()) if label_cpu.dim() >= 2 else None
        report["labels"] = {
            "unique_values": unique_labels,
            "positive_count": positive_count,
            "positive_rate": positive_rate,
            "positive_timesteps": positive_timesteps,
        }
        if not set(unique_labels).issubset({0, 1}):
            report["failures"].append(
                f"Non-binary flood labels detected: {unique_labels}"
            )
        if positive_count == 0:
            report["failures"].append(
                "Fold contains zero positive flood labels; training would be uninformative."
            )
        elif positive_rate < 1e-4:
            report["warnings"].append(
                f"Flood labels are extremely sparse (positive rate={positive_rate:.6f})."
            )

    if mapping_df is not None and "weather_node_id" in mapping_df.columns:
        missing_weather_nodes = int(mapping_df["weather_node_id"].isna().sum())
        unique_weather_nodes = int(mapping_df["weather_node_id"].nunique(dropna=True))
        duplicate_hex_rows = int(mapping_df["hex_id"].duplicated().sum()) if "hex_id" in mapping_df.columns else 0
        report["mapping"] = {
            "missing_weather_node_ids": missing_weather_nodes,
            "unique_weather_nodes": unique_weather_nodes,
            "duplicate_hex_rows": duplicate_hex_rows,
        }
        if missing_weather_nodes:
            report["warnings"].append(
                f"{missing_weather_nodes} hexes are missing weather-node mappings."
            )
        if duplicate_hex_rows:
            report["failures"].append(
                f"{duplicate_hex_rows} duplicate hex rows found in the hex-weather mapping."
            )

    report["passed"] = not report["failures"]
    return report


def compute_base_curve_numbers(static_df: pd.DataFrame) -> pd.Series:
    if "curve_number" in static_df.columns:
        return pd.to_numeric(static_df["curve_number"], errors="coerce").fillna(85.0).astype(float)

    def normalize_hsg(value) -> str:
        if pd.isna(value):
            return "C"
        if isinstance(value, str):
            token = value.strip().upper()
            if token in {"A", "B", "C", "D"}:
                return token
        mapping = {1: "A", 2: "B", 3: "C", 4: "D"}
        try:
            return mapping.get(int(value), "C")
        except (TypeError, ValueError):
            return "C"

    def infer_lulc(row: pd.Series) -> str:
        for key in ("lulc_class", "lulc", "land_cover", "land_use", "class_name"):
            if key in row and pd.notna(row[key]):
                value = str(row[key]).strip().lower()
                if any(token in value for token in ("water", "wetland", "river", "lake")):
                    return "water body"
                if any(token in value for token in ("impervious", "urban", "built", "road")):
                    return "urban/impervious"
                if "forest" in value or "tree" in value:
                    return "forest"
                if "crop" in value or "agri" in value:
                    return "cropland"
                if "grass" in value or "shrub" in value or "pasture" in value:
                    return "grassland"
        impervious = float(row.get("impervious_score", 0.0) or 0.0)
        ndvi = float(row.get("ndvi_mean", 0.0) or 0.0)
        ndbi = float(row.get("ndbi_mean", 0.0) or 0.0)
        if impervious >= 0.6 or ndbi >= 0.12:
            return "urban/impervious"
        if ndvi >= 0.55:
            return "forest"
        if ndvi >= 0.30:
            return "grassland"
        return "cropland"

    cn_lookup = {
        "urban/impervious": {"A": 77, "B": 85, "C": 90, "D": 92},
        "forest": {"A": 30, "B": 55, "C": 70, "D": 77},
        "grassland": {"A": 49, "B": 69, "C": 79, "D": 84},
        "cropland": {"A": 67, "B": 78, "C": 85, "D": 89},
        "water body": {"A": 100, "B": 100, "C": 100, "D": 100},
    }

    values = []
    for _, row in static_df.iterrows():
        values.append(cn_lookup[infer_lulc(row)][normalize_hsg(row.get("soil_group"))])
    return pd.Series(values, index=static_df.index, dtype=float)


TEMPORAL_FEATURE_CACHE_VERSION = "event_based_scs_cn_v5_depth"   # v5: per-year cache also stores water depth

# Phase 1b: the simulated surface-water depth (hazard parquet residual_water_mm) as an extra dynamic
# input channel, with a FIXED scaling log1p(mm) / 4 (no scaler change; 500 mm cap -> 1.55).
# Enabled with --depth_input; the channel is appended after the scaled weather channels.
DEPTH_COL = "water_depth_log1p"
DEPTH_LOG_DIVISOR = 4.0


def scale_water_depth(mm: np.ndarray) -> np.ndarray:
    return (np.log1p(np.clip(np.nan_to_num(mm, nan=0.0), 0.0, None)) / DEPTH_LOG_DIVISOR).astype(np.float16)


def compute_cn_runoff_from_arrays(
    rainfall_matrix: np.ndarray,
    api_matrix: np.ndarray,
    base_curve_numbers: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    base_curve_numbers = np.asarray(base_curve_numbers, dtype=np.float32).reshape(1, -1)
    base_grid = np.repeat(base_curve_numbers, rainfall_matrix.shape[0], axis=0)
    cn_matrix = base_grid.copy()
    
    # Adjust CN for Antecedent Moisture Condition (AMC)
    amc_i = api_matrix < 35.0
    amc_iii = api_matrix > 53.0
    if np.any(amc_i):
        cn_matrix[amc_i] = base_grid[amc_i] / (2.281 - 0.01281 * base_grid[amc_i])
    if np.any(amc_iii):
        cn_matrix[amc_iii] = base_grid[amc_iii] / (0.427 + 0.00573 * base_grid[amc_iii])

    s_val = (25400.0 / np.clip(cn_matrix, 1.0, 100.0)) - 254.0
    ia = 0.2 * s_val

    # Simulates the ground draining 20% of its surface water per hour
    decay_rate = 0.80
    storm_cum = np.zeros_like(rainfall_matrix)
    current_storm = np.zeros(rainfall_matrix.shape[1], dtype=np.float32)

    for t in range(rainfall_matrix.shape[0]):
        current_storm = (current_storm * decay_rate) + rainfall_matrix[t]
        storm_cum[t] = current_storm

    # 2. Calculate cumulative runoff using standard SCS-CN
    cum_runoff = np.where(
        storm_cum > ia,
        np.square(storm_cum - ia) / np.clip(storm_cum - ia + s_val, 1e-6, None),
        0.0,
    )

    # 3. Differencing to get discrete hourly runoff
    runoff = np.zeros_like(cum_runoff)
    runoff[0] = cum_runoff[0]
    runoff[1:] = np.where(
        storm_cum[1:] > 0.1,
        np.maximum(cum_runoff[1:] - cum_runoff[:-1], 0.0),
        0.0,
    )

    return cn_matrix.astype(np.float32), runoff.astype(np.float32)


def add_api_feature(dynamic_df: pd.DataFrame, rain_col: Optional[str]) -> pd.DataFrame:
    frame = dynamic_df.copy()
    if rain_col is None or rain_col not in frame.columns:
        frame["api"] = 0.0
        return frame

    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    entity_col = "hex_id" if "hex_id" in frame.columns else "weather_node_id"
    frame[rain_col] = pd.to_numeric(frame[rain_col], errors="coerce").fillna(0.0)
    frame = frame.sort_values([entity_col, "timestamp"]).reset_index(drop=True)

    rain = frame[rain_col].to_numpy(dtype=np.float32, copy=True)
    entities = frame[entity_col].to_numpy()
    api = np.zeros_like(rain)
    k = 0.8
    start = 0
    while start < len(rain):
        end = start + 1
        while end < len(rain) and entities[end] == entities[start]:
            end += 1
        for idx in range(start + 1, end):
            api[idx] = rain[idx - 1] + k * api[idx - 1]
        start = end

    frame["api"] = api.astype(float)
    return frame


def build_year_feature_matrices(
    dynamic_df: pd.DataFrame,
    timestamps: pd.DatetimeIndex,
    hex_ids: list[str],
    mapping_df: pd.DataFrame,
    rain_col: Optional[str],
    base_curve_numbers: np.ndarray,
) -> dict[str, np.ndarray]:
    T = len(timestamps)
    N = len(hex_ids)
    rain_matrix = np.zeros((T, N), dtype=np.float32)
    api_matrix = np.zeros((T, N), dtype=np.float32)
    if rain_col is None or rain_col not in dynamic_df.columns:
        cn_matrix, _ = compute_cn_runoff_from_arrays(
            rain_matrix,
            api_matrix,
            base_curve_numbers,
        )
        return {
            "rain": rain_matrix,
            "api": api_matrix,
            "cn_dynamic": cn_matrix,
        }

    frame = dynamic_df.copy()
    entity_col = "hex_id" if "hex_id" in frame.columns else "weather_node_id"
    frame = add_api_feature(frame, rain_col)

    ts_codes = pd.Categorical(frame["timestamp"], categories=timestamps, ordered=True).codes
    if entity_col == "hex_id":
        hex_codes = pd.Categorical(frame["hex_id"], categories=hex_ids, ordered=True).codes
        valid = (ts_codes >= 0) & (hex_codes >= 0)
        rain_vals = frame[rain_col].to_numpy(dtype=np.float32, na_value=0.0)
        api_vals = frame["api"].to_numpy(dtype=np.float32, na_value=0.0)
        rain_matrix[ts_codes[valid], hex_codes[valid]] = rain_vals[valid]
        api_matrix[ts_codes[valid], hex_codes[valid]] = api_vals[valid]
    else:
        node_cats = pd.Index(mapping_df["weather_node_id"].dropna().unique())
        node_codes = pd.Categorical(frame["weather_node_id"], categories=node_cats).codes
        hex_node_codes = pd.Categorical(mapping_df["weather_node_id"], categories=node_cats).codes
        valid_base = (ts_codes >= 0) & (node_codes >= 0)
        valid_hex = hex_node_codes >= 0
        node_rain = np.zeros((T, len(node_cats)), dtype=np.float32)
        node_api = np.zeros((T, len(node_cats)), dtype=np.float32)
        rain_vals = frame[rain_col].to_numpy(dtype=np.float32, na_value=0.0)
        api_vals = frame["api"].to_numpy(dtype=np.float32, na_value=0.0)
        node_rain[ts_codes[valid_base], node_codes[valid_base]] = rain_vals[valid_base]
        node_api[ts_codes[valid_base], node_codes[valid_base]] = api_vals[valid_base]
        rain_matrix[:, valid_hex] = node_rain[:, hex_node_codes[valid_hex]]
        api_matrix[:, valid_hex] = node_api[:, hex_node_codes[valid_hex]]

    cn_matrix, _ = compute_cn_runoff_from_arrays(
        rain_matrix,
        api_matrix,
        base_curve_numbers,
    )
    return {
        "rain": rain_matrix,
        "api": api_matrix,
        "cn_dynamic": cn_matrix,
    }


class EarlyStopping:
    def __init__(self, patience: int = 10, min_delta: float = 0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.best_f1 = -float("inf")
        self.counter = 0
        self.should_stop = False

    def step(self, val_f1: float) -> bool:
        if val_f1 > self.best_f1 + self.min_delta:
            self.best_f1 = val_f1
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop


class CurriculumSampler(torch.utils.data.Sampler[int]):
    """
    Stage the training distribution from easy examples to harder boundary cases.
    """

    def __init__(self, dataset: "FloodWindowDataset"):
        self.dataset = dataset
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _candidate_indices(self) -> list[int]:
        if self.epoch < 5:
            return self.dataset.obvious_indices
        if self.epoch < 15:
            return self.dataset.moderate_indices
        return list(range(len(self.dataset)))

    def __iter__(self):
        candidates = self._candidate_indices()
        if not candidates:
            return iter([])
        if self.epoch >= 15:
            weights = self.dataset.sample_weights[candidates]
            draws = torch.multinomial(weights, num_samples=len(candidates), replacement=True)
            return iter([candidates[idx] for idx in draws.tolist()])
        perm = torch.randperm(len(candidates)).tolist()
        return iter([candidates[idx] for idx in perm])

    def __len__(self) -> int:
        candidates = self._candidate_indices()
        return len(candidates)


def push_to_s3(local_path: Path, city: str, run_id: str):
    """Push model artifact to S3 with versioned key."""
    try:
        import boto3

        bucket = os.environ.get("URBANFLOW_S3_BUCKET")
        if not bucket:
            return
        s3 = boto3.client("s3")
        key = f"models/{city}/{run_id}/best_model.pt"
        s3.upload_file(str(local_path), bucket, key)
        s3.copy_object(
            Bucket=bucket,
            CopySource={"Bucket": bucket, "Key": key},
            Key=f"models/{city}/latest/best_model.pt",
        )
        print(f"OK Model pushed to s3://{bucket}/{key}", flush=True)
    except Exception as exc:
        print(f"WARN S3 push failed (non-fatal): {exc}", flush=True)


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


# Bump when load_static_features changes, so the static graph cache rebuilds.
STATIC_FEATURE_VERSION = "static_v2_soilgroup_twi"

H3_RES9_CENTER_SPACING_M = 302.0   # ~ sqrt(3) x 174 m mean edge length
H3_RES9_EDGE_M = 174.0
H3_RES9_AREA_M2 = 105_333.0


def compute_twi_from_surface_graph(data_dir: Path, city: str, gdf) -> pd.Series:
    """Topographic Wetness Index ln(a / tan(beta)) from the hex DEM graph.

    The geojson's `twi` column is a constant (no slope / upslope-area inputs reached
    map_advanced_features.compute_twi). Here: beta = steepest downhill slope to a neighbour,
    a = upslope area accumulated along downhill edges (slope-weighted, like the hazard
    engine's routing) divided by the hex edge length.
    """
    edges = pd.read_parquet(data_dir / "processed" / city / f"{city}_surface_edges.parquet")
    hex_ids = gdf["hex_id"].astype(str).tolist()
    idx = {h: i for i, h in enumerate(hex_ids)}
    src = edges["source"].astype(str).map(idx)
    dst = edges["target"].astype(str).map(idx)
    ok = src.notna() & dst.notna()
    src = src[ok].to_numpy(np.int64)
    dst = dst[ok].to_numpy(np.int64)
    drop = edges.loc[ok, "elevation_diff" if "elevation_diff" in edges.columns else "slope"].to_numpy(np.float64)
    n = len(hex_ids)

    down = drop > 0
    s, d, w = src[down], dst[down], drop[down]
    max_drop = np.zeros(n)
    np.maximum.at(max_drop, s, w)
    tan_beta = np.maximum(max_drop / H3_RES9_CENTER_SPACING_M, np.tan(np.deg2rad(0.1)))

    total = np.bincount(s, weights=w, minlength=n)
    frac = w / total[s]
    elev = pd.to_numeric(gdf["elevation_m"], errors="coerce").fillna(0).to_numpy(np.float64) \
        if "elevation_m" in gdf.columns else np.zeros(n)
    order = np.argsort(-elev)                       # highest first
    out_start = np.zeros(n + 1, dtype=np.int64)
    by_src = np.argsort(s, kind="stable")
    np.add.at(out_start, s + 1, 1)
    out_start = np.cumsum(out_start)
    s_sorted, d_sorted, f_sorted = s[by_src], d[by_src], frac[by_src]
    area = np.full(n, H3_RES9_AREA_M2)
    for i in order:
        a = area[i]
        for k in range(out_start[i], out_start[i + 1]):
            area[d_sorted[k]] += a * f_sorted[k]
    twi = np.log((area / H3_RES9_EDGE_M) / tan_beta)
    return pd.Series(np.clip(twi, 0, 30), index=gdf.index, name="twi")


def load_static_features(data_dir: Path, city: str):
    """
    Load the static feature matrix X_static (N, F_s).

    Missing values are imputed with the column median (not zero) and a
    binary missingness-indicator column is appended per affected feature.
    This avoids treating 0 as a valid substitute for physically meaningful
    quantities like elevation or imperviousness.
    """
    gdf = load_static_feature_frame(data_dir, city)

    if "soil_group" in gdf.columns:
        # soil_group is stored as integers 1-4 (map_advanced_features.classify_hsg); older
        # files used letters. Mapping only letters turned every hex into -1 (a dead feature).
        _sg_map = {"A": 0, "B": 1, "C": 2, "D": 3, "1": 0, "2": 1, "3": 2, "4": 3}
        sg = gdf["soil_group"].map(lambda v: str(int(v)) if isinstance(v, (int, float, np.integer, np.floating)) and pd.notna(v) else str(v).strip().upper())
        gdf["soil_group_enc"] = sg.map(_sg_map).fillna(-1).astype(np.int8)

    if "twi" not in gdf.columns or pd.to_numeric(gdf["twi"], errors="coerce").nunique(dropna=True) <= 1:
        gdf["twi"] = compute_twi_from_surface_graph(data_dir, city, gdf)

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
    all_cols  = feature_cols + extra_cols

    # Convert to a tensor BEFORE normalizing. Previously this block referenced
    # X_static.mean(...) without ever assigning X_static first, which raised
    # UnboundLocalError the moment this function ran without a valid cache on
    # disk (i.e. any fresh build: new city, deleted cache, changed features).
    X_static = torch.tensor(
        frame[all_cols].to_numpy(dtype=np.float64), dtype=torch.float32
    )
    # Normalize static features to zero mean, unit variance to prevent GATv2 exp() overflow (NaNs)
    # Add 1e-6 to std to prevent division by zero for zero-variance features
    mean = X_static.mean(dim=0, keepdim=True)
    std = X_static.std(dim=0, keepdim=True) + 1e-6
    X_static = (X_static - mean) / std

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

    import pyarrow.dataset as ds

    dataset = ds.dataset(path, format="parquet")
    if years is None:
        table = dataset.to_table()
    else:
        start_ts = pd.Timestamp(f"{min(years)}-01-01", tz="UTC")
        end_ts   = pd.Timestamp(f"{max(years) + 1}-01-01", tz="UTC")
        table = dataset.to_table(
            filter=(ds.field("timestamp") >= start_ts) & (ds.field("timestamp") < end_ts)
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
    base_cols = [
        c for c in schema_names
        if c not in ("timestamp", "hex_id", "weather_node_id")
    ]
    extra_cols = []
    if infer_rainfall_column(base_cols):
        extra_cols.extend(["api", "cn_dynamic"])
    return list(dict.fromkeys(base_cols + extra_cols))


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


def get_city_tensor_cache_dir(
    city: str,
    cache_root: Optional[Path] = None,
) -> Path:
    root = cache_root or (REPO_ROOT / ".cache" / "training")
    path = root / city
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_shared_training_cache_dir(
    city: str,
    source: str,
    cache_root: Optional[Path] = None,
) -> Path:
    path = get_city_tensor_cache_dir(city, cache_root=cache_root) / source
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_static_graph_cache_path(
    city: str,
    cache_root: Optional[Path] = None,
) -> Path:
    return get_city_tensor_cache_dir(city, cache_root=cache_root) / f"{city}_static_graph.pt"


def get_static_graph_hash_path(
    city: str,
    cache_root: Optional[Path] = None,
) -> Path:
    return get_city_tensor_cache_dir(city, cache_root=cache_root) / f"{city}_static_graph_hash.txt"


def get_year_temporal_cache_path(
    city: str,
    source: str,
    year: int,
    cache_root: Optional[Path] = None,
) -> Path:
    return get_shared_training_cache_dir(city, source, cache_root=cache_root) / f"{city}_dynamic_{year}.pt"


def get_year_temporal_stats_path(
    city: str,
    source: str,
    year: int,
    cache_root: Optional[Path] = None,
) -> Path:
    return get_shared_training_cache_dir(city, source, cache_root=cache_root) / f"{city}_dynamic_{year}_stats.json"


def get_year_temporal_hash_path(
    city: str,
    source: str,
    year: int,
    cache_root: Optional[Path] = None,
) -> Path:
    return get_shared_training_cache_dir(city, source, cache_root=cache_root) / f"{city}_dynamic_{year}_hash.txt"


def compute_static_graph_hash(data_dir: Path, city: str) -> str:
    static_hash_path = resolve_static_feature_path(data_dir, city)
    edge_path = data_dir / "processed" / city / f"{city}_surface_edges.parquet"
    return f"{compute_data_hash(static_hash_path, edge_path)}|{STATIC_FEATURE_VERSION}"


def compute_temporal_base_hash(data_dir: Path, city: str) -> str:
    weather_hash_path = get_weather_parquet_path(data_dir, city)
    static_hash_path = resolve_static_feature_path(data_dir, city)
    mapping_hash_path = (
        data_dir / "processed" / city / "weather_high_res" / f"{city}_hex_weather_mapping.parquet"
    )
    return compute_data_hash(weather_hash_path, static_hash_path, mapping_hash_path)


def compute_year_temporal_hash(
    data_dir: Path,
    city: str,
    source: str,
    year: int,
    base_hash: Optional[str] = None,
) -> str:
    shared = base_hash or compute_temporal_base_hash(data_dir, city)
    hazard_path = data_dir / "hydrologic_components" / city / source / f"hazard_{year}.parquet"
    hazard_hash = compute_data_hash(hazard_path) if hazard_path.exists() else "missing"
    payload = f"{shared}|{hazard_hash}|{year}|{TEMPORAL_FEATURE_CACHE_VERSION}"
    return hashlib.md5(payload.encode("utf-8")).hexdigest()


def build_static_graph_cache(
    data_dir: Path,
    city: str,
    cache_root: Optional[Path] = None,
) -> dict:
    cache_path = get_static_graph_cache_path(city, cache_root=cache_root)
    hash_path = get_static_graph_hash_path(city, cache_root=cache_root)
    static_df = load_static_feature_frame(data_dir, city)
    x_static, hex_ids, feat_cols = load_static_features(data_dir, city)
    edge_index, edge_attr = load_graph(data_dir, city, hex_ids=hex_ids)
    static_aligned = static_df.set_index("hex_id").reindex(hex_ids).reset_index()
    base_curve_numbers = compute_base_curve_numbers(static_aligned).to_numpy(dtype=np.float32)
    payload = {
        "city": city,
        "x_static": x_static,
        "edge_index": edge_index,
        "edge_attr": edge_attr,
        "hex_ids": list(hex_ids),
        "feature_cols": list(feat_cols),
        "base_curve_numbers": torch.tensor(base_curve_numbers, dtype=torch.float32),
    }
    torch.save(payload, cache_path)
    hash_path.write_text(compute_static_graph_hash(data_dir, city), encoding="utf-8")
    print(f"   -> Saved static graph cache to {cache_path}", flush=True)
    return payload


def load_or_build_static_graph_cache(
    data_dir: Path,
    city: str,
    cache_root: Optional[Path] = None,
    force_rebuild: bool = False,
) -> dict:
    cache_path = get_static_graph_cache_path(city, cache_root=cache_root)
    hash_path = get_static_graph_hash_path(city, cache_root=cache_root)
    cache_hash = compute_static_graph_hash(data_dir, city)
    if (
        not force_rebuild
        and cache_path.exists()
        and hash_path.exists()
        and hash_path.read_text(encoding="utf-8").strip() == cache_hash
    ):
        print("   -> Static graph restored from cache.", flush=True)
        return torch.load(cache_path, map_location="cpu")
    return build_static_graph_cache(data_dir, city, cache_root=cache_root)


def _empty_feature_stats(value_cols: list[str]) -> dict[str, dict[str, float]]:
    return {
        col: {"sum": 0.0, "sumsq": 0.0, "count": 0}
        for col in value_cols
    }


def _update_feature_stats(stats: dict[str, float], values: np.ndarray) -> None:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return
    stats["sum"] += float(finite.sum(dtype=np.float64))
    stats["sumsq"] += float((finite * finite).sum(dtype=np.float64))
    stats["count"] += int(finite.size)


def build_year_temporal_cache(
    data_dir: Path,
    city: str,
    source: str,
    year: int,
    cache_root: Optional[Path] = None,
    static_payload: Optional[dict] = None,
    mapping_df: Optional[pd.DataFrame] = None,
    base_hash: Optional[str] = None,
) -> tuple[dict, dict]:
    cache_path = get_year_temporal_cache_path(city, source, year, cache_root=cache_root)
    stats_path = get_year_temporal_stats_path(city, source, year, cache_root=cache_root)
    hash_path = get_year_temporal_hash_path(city, source, year, cache_root=cache_root)
    static_payload = static_payload or load_or_build_static_graph_cache(
        data_dir,
        city,
        cache_root=cache_root,
    )
    hex_ids = list(static_payload["hex_ids"])
    if mapping_df is None:
        mapping_df = load_hex_weather_mapping(data_dir, city, hex_ids)
    base_curve_numbers = static_payload["base_curve_numbers"].detach().cpu().numpy().astype(np.float32)
    value_cols = get_dynamic_feature_columns(data_dir, city)
    base_cols = [col for col in value_cols if col != "cn_dynamic"]
    rain_col = infer_rainfall_column(value_cols)
    value_to_idx = {col: idx for idx, col in enumerate(value_cols)}
    timestamps = load_hazard_timestamps(data_dir, city, source, [year])
    ts_index = pd.DatetimeIndex(timestamps)
    T, N, D = len(ts_index), len(hex_ids), len(value_cols)
    dynamic_np = np.zeros((T, N, D), dtype=np.float16)
    labels_np = np.zeros((T, N), dtype=np.uint8)
    depth_np = np.zeros((T, N), dtype=np.float16)
    feature_stats = _empty_feature_stats(value_cols)
    raw_rainfall_min: Optional[float] = None
    node_cats = pd.Index(mapping_df["weather_node_id"].dropna().unique())
    hex_node_codes = pd.Categorical(mapping_df["weather_node_id"], categories=node_cats).codes
    valid_hex = hex_node_codes >= 0

    hazard_path = data_dir / "hydrologic_components" / city / source / f"hazard_{year}.parquet"
    print(f"   -> Building yearly labels from {hazard_path.name}", flush=True)
    with tqdm(total=4, desc=f"   Building cache for {year}", leave=False) as pbar:
        hazard_df = pd.read_parquet(hazard_path, columns=["timestamp", "hex_id", "flood_label", "residual_water_mm"])
        hazard_df["timestamp"] = pd.to_datetime(hazard_df["timestamp"])
        ts_codes = ts_index.get_indexer(hazard_df["timestamp"])
        hex_codes = pd.Categorical(hazard_df["hex_id"], categories=hex_ids, ordered=True).codes
        label_values = pd.to_numeric(hazard_df["flood_label"], errors="coerce").fillna(0).to_numpy(dtype=np.uint8)
        valid_labels = (ts_codes >= 0) & (hex_codes >= 0)
        labels_np[ts_codes[valid_labels], hex_codes[valid_labels]] = label_values[valid_labels]
        depth_values = pd.to_numeric(hazard_df["residual_water_mm"], errors="coerce").to_numpy(dtype=np.float32)
        depth_np[ts_codes[valid_labels], hex_codes[valid_labels]] = scale_water_depth(depth_values[valid_labels])
        del depth_values
        del hazard_df
        gc.collect()
        pbar.update(1)

        print(f"   -> Building yearly dynamics from weather year {year}", flush=True)
        dynamic_df = load_dynamic_features(data_dir, city, years=[year])
        dynamic_df = add_api_feature(dynamic_df, rain_col)
        dynamic_df["timestamp"] = pd.to_datetime(dynamic_df["timestamp"])
        ts_codes = ts_index.get_indexer(dynamic_df["timestamp"])

        if "hex_id" in dynamic_df.columns:
            hex_codes = pd.Categorical(dynamic_df["hex_id"], categories=hex_ids, ordered=True).codes
            valid_base = (ts_codes >= 0) & (hex_codes >= 0)
            for col in base_cols:
                idx = value_to_idx[col]
                values = pd.to_numeric(dynamic_df[col], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
                _update_feature_stats(feature_stats[col], values)
                finite_valid = valid_base & np.isfinite(values)
                invalid_valid = valid_base & ~np.isfinite(values)
                if finite_valid.any():
                    dynamic_np[ts_codes[finite_valid], hex_codes[finite_valid], idx] = values[finite_valid].astype(np.float16)
                if invalid_valid.any():
                    dynamic_np[ts_codes[invalid_valid], hex_codes[invalid_valid], idx] = np.nan
                if col == rain_col:
                    finite = values[np.isfinite(values)]
                    if finite.size:
                        current_min = float(finite.min())
                        raw_rainfall_min = current_min if raw_rainfall_min is None else min(raw_rainfall_min, current_min)
        else:
            node_codes = pd.Categorical(dynamic_df["weather_node_id"], categories=node_cats).codes
            valid_base = (ts_codes >= 0) & (node_codes >= 0)
            for col in base_cols:
                idx = value_to_idx[col]
                values = pd.to_numeric(dynamic_df[col], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
                _update_feature_stats(feature_stats[col], values)
                node_mat = np.zeros((T, len(node_cats)), dtype=np.float16)
                finite_valid = valid_base & np.isfinite(values)
                invalid_valid = valid_base & ~np.isfinite(values)
                if finite_valid.any():
                    node_mat[ts_codes[finite_valid], node_codes[finite_valid]] = values[finite_valid].astype(np.float16)
                if invalid_valid.any():
                    node_mat[ts_codes[invalid_valid], node_codes[invalid_valid]] = np.nan
                dynamic_np[:, valid_hex, idx] = node_mat[:, hex_node_codes[valid_hex]]
                if col == rain_col:
                    finite = values[np.isfinite(values)]
                    if finite.size:
                        current_min = float(finite.min())
                        raw_rainfall_min = current_min if raw_rainfall_min is None else min(raw_rainfall_min, current_min)
        pbar.update(1)

        year_timestamps = pd.DatetimeIndex(sorted(dynamic_df["timestamp"].unique()))
        hydrology = build_year_feature_matrices(
            dynamic_df,
            timestamps=year_timestamps,
            hex_ids=hex_ids,
            mapping_df=mapping_df,
            rain_col=rain_col,
            base_curve_numbers=base_curve_numbers,
        )
        year_ts_codes = ts_index.get_indexer(year_timestamps)
        valid_year_ts = year_ts_codes >= 0
        for col in ("cn_dynamic",):
            if col not in value_to_idx:
                continue
            hydro_values = hydrology[col].astype(np.float64)
            _update_feature_stats(feature_stats[col], hydro_values.reshape(-1))
            dynamic_np[year_ts_codes[valid_year_ts], :, value_to_idx[col]] = hydro_values[valid_year_ts].astype(np.float16)
        pbar.update(1)

        payload = {
            "city": city,
            "source": source,
            "year": int(year),
            "x_dynamic": torch.from_numpy(dynamic_np),
            "labels": torch.from_numpy(labels_np),
            "depth": torch.from_numpy(depth_np),   # log1p(residual_water_mm) / 4, see DEPTH_COL
            "timestamps": [pd.Timestamp(ts).isoformat() for ts in ts_index],
            "dyn_cols": list(value_cols),
        }
        stats_record = {
            "city": city,
            "source": source,
            "year": int(year),
            "dyn_cols": list(value_cols),
            "feature_stats": feature_stats,
            "raw_rainfall_min": raw_rainfall_min,
            "timesteps": int(T),
            "num_nodes": int(N),
            "dynamic_dim": int(D),
        }
        temp_cache_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
        try:
            torch.save(payload, temp_cache_path)
        except RuntimeError as exc:
            if temp_cache_path.exists():
                temp_cache_path.unlink()
            # Some networked filesystems are flaky with the zipfile-based writer.
            if "PytorchStreamWriter failed" in str(exc) or "unexpected pos" in str(exc):
                torch.save(payload, temp_cache_path, _use_new_zipfile_serialization=False)
            else:
                raise
        temp_cache_path.replace(cache_path)
        stats_path.write_text(json.dumps(stats_record, indent=2), encoding="utf-8")
        hash_path.write_text(
            compute_year_temporal_hash(data_dir, city, source, year, base_hash=base_hash),
            encoding="utf-8",
        )
        pbar.update(1)

    print(f"   -> Saved yearly tensor cache for {year}", flush=True)
    del dynamic_df
    gc.collect()
    return payload, stats_record


def load_year_temporal_stats(
    city: str,
    source: str,
    year: int,
    cache_root: Optional[Path] = None,
) -> dict:
    stats_path = get_year_temporal_stats_path(city, source, year, cache_root=cache_root)
    return json.loads(stats_path.read_text(encoding="utf-8"))


def load_or_build_year_temporal_stats(
    data_dir: Path,
    city: str,
    source: str,
    year: int,
    cache_root: Optional[Path] = None,
    static_payload: Optional[dict] = None,
    mapping_df: Optional[pd.DataFrame] = None,
    base_hash: Optional[str] = None,
    force_rebuild: bool = False,
) -> dict:
    cache_path = get_year_temporal_cache_path(city, source, year, cache_root=cache_root)
    stats_path = get_year_temporal_stats_path(city, source, year, cache_root=cache_root)
    hash_path = get_year_temporal_hash_path(city, source, year, cache_root=cache_root)
    cache_hash = compute_year_temporal_hash(data_dir, city, source, year, base_hash=base_hash)
    if (
        not force_rebuild
        and cache_path.exists()
        and stats_path.exists()
        and hash_path.exists()
        and hash_path.read_text(encoding="utf-8").strip() == cache_hash
    ):
        return load_year_temporal_stats(city, source, year, cache_root=cache_root)
    _, stats_record = build_year_temporal_cache(
        data_dir=data_dir,
        city=city,
        source=source,
        year=year,
        cache_root=cache_root,
        static_payload=static_payload,
        mapping_df=mapping_df,
        base_hash=base_hash,
    )
    return stats_record


def load_or_build_year_temporal_cache(
    data_dir: Path,
    city: str,
    source: str,
    year: int,
    cache_root: Optional[Path] = None,
    static_payload: Optional[dict] = None,
    mapping_df: Optional[pd.DataFrame] = None,
    base_hash: Optional[str] = None,
    force_rebuild: bool = False,
) -> tuple[dict, dict]:
    cache_path = get_year_temporal_cache_path(city, source, year, cache_root=cache_root)
    stats_path = get_year_temporal_stats_path(city, source, year, cache_root=cache_root)
    hash_path = get_year_temporal_hash_path(city, source, year, cache_root=cache_root)
    cache_hash = compute_year_temporal_hash(data_dir, city, source, year, base_hash=base_hash)
    if (
        not force_rebuild
        and cache_path.exists()
        and stats_path.exists()
        and hash_path.exists()
        and hash_path.read_text(encoding="utf-8").strip() == cache_hash
    ):
        print(f"   -> Year {year} restored from cache.", flush=True)
        return torch.load(cache_path, map_location="cpu"), load_year_temporal_stats(
            city,
            source,
            year,
            cache_root=cache_root,
        )
    return build_year_temporal_cache(
        data_dir=data_dir,
        city=city,
        source=source,
        year=year,
        cache_root=cache_root,
        static_payload=static_payload,
        mapping_df=mapping_df,
        base_hash=base_hash,
    )


def fit_dynamic_scaler_from_year_cache_stats(
    data_dir: Path,
    city: str,
    source: str,
    train_years: list[int],
    cache_root: Optional[Path] = None,
    static_payload: Optional[dict] = None,
    mapping_df: Optional[pd.DataFrame] = None,
    base_hash: Optional[str] = None,
) -> tuple[list[str], dict[str, float], dict[str, float]]:
    value_cols: Optional[list[str]] = None
    sums: dict[str, float] = {}
    sumsq: dict[str, float] = {}
    counts: dict[str, int] = {}
    for year in train_years:
        stats_record = load_or_build_year_temporal_stats(
            data_dir=data_dir,
            city=city,
            source=source,
            year=year,
            cache_root=cache_root,
            static_payload=static_payload,
            mapping_df=mapping_df,
            base_hash=base_hash,
        )
        dyn_cols = list(stats_record["dyn_cols"])
        if value_cols is None:
            value_cols = dyn_cols
            sums = {col: 0.0 for col in value_cols}
            sumsq = {col: 0.0 for col in value_cols}
            counts = {col: 0 for col in value_cols}
        elif dyn_cols != value_cols:
            raise ValueError(f"Dynamic feature columns changed between cached years for {city}.")
        for col in value_cols:
            col_stats = stats_record["feature_stats"][col]
            sums[col] += float(col_stats["sum"])
            sumsq[col] += float(col_stats["sumsq"])
            counts[col] += int(col_stats["count"])
    if value_cols is None:
        raise RuntimeError(f"No training years available to fit scaler for {city}.")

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
    return value_cols, means, stds


def scale_dynamic_tensor(
    x_dynamic: torch.Tensor,
    dyn_cols: list[str],
    means: dict[str, float],
    stds: dict[str, float],
) -> torch.Tensor:
    mean_vec = torch.tensor([means[col] for col in dyn_cols], dtype=torch.float32).view(1, 1, -1)
    std_vec = torch.tensor([stds[col] for col in dyn_cols], dtype=torch.float32).view(1, 1, -1)
    scaled = x_dynamic.to(torch.float32)
    if not torch.isfinite(scaled).all():
        scaled = torch.where(torch.isfinite(scaled), scaled, mean_vec.expand_as(scaled))
    scaled = (scaled - mean_vec) / std_vec
    return scaled.to(torch.float16)


def assemble_yearly_temporal_tensors(
    data_dir: Path,
    city: str,
    source: str,
    years: list[int],
    dyn_cols: list[str],
    means: dict[str, float],
    stds: dict[str, float],
    cache_root: Optional[Path] = None,
    static_payload: Optional[dict] = None,
    mapping_df: Optional[pd.DataFrame] = None,
    base_hash: Optional[str] = None,
    include_depth: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, list[pd.Timestamp], list[str]]:
    """include_depth appends the fixed-scaled water-depth channel (DEPTH_COL) after the z-scored ones."""
    x_parts: list[torch.Tensor] = []
    y_parts: list[torch.Tensor] = []
    timestamps: list[pd.Timestamp] = []
    expected_cols: Optional[list[str]] = None

    for year in years:
        payload, _ = load_or_build_year_temporal_cache(
            data_dir=data_dir,
            city=city,
            source=source,
            year=year,
            cache_root=cache_root,
            static_payload=static_payload,
            mapping_df=mapping_df,
            base_hash=base_hash,
        )
        year_cols = list(payload["dyn_cols"])
        if expected_cols is None:
            expected_cols = year_cols
        elif year_cols != expected_cols:
            raise ValueError(f"Dynamic feature columns changed between cached years for {city}.")
        x_year = scale_dynamic_tensor(payload["x_dynamic"], year_cols, means, stds)
        if include_depth:
            if "depth" not in payload:
                raise KeyError(f"year {year} cache has no water depth: rebuild it (cache version {TEMPORAL_FEATURE_CACHE_VERSION})")
            x_year = torch.cat([x_year, payload["depth"].to(torch.float16).unsqueeze(-1)], dim=-1)
        x_parts.append(x_year)
        y_parts.append(payload["labels"].to(torch.uint8))
        timestamps.extend(pd.Timestamp(ts) for ts in payload["timestamps"])

    if not x_parts:
        raise FileNotFoundError(f"No yearly tensor caches found for years {years}.")
    out_cols = list(expected_cols or dyn_cols) + ([DEPTH_COL] if include_depth else [])
    return torch.cat(x_parts, dim=0), torch.cat(y_parts, dim=0), timestamps, out_cols


def collect_temporal_cache_validation_stats(
    data_dir: Path,
    city: str,
    source: str,
    years: list[int],
    dynamic_feature_names: list[str],
    train_years: Optional[list[int]] = None,
    cache_root: Optional[Path] = None,
    static_payload: Optional[dict] = None,
    mapping_df: Optional[pd.DataFrame] = None,
    base_hash: Optional[str] = None,
) -> dict:
    stats = {
        "rainfall_idx": find_feature_index(dynamic_feature_names, ["precipitation_mm", "rainfall", "rain", "precip"]),
        "raw_rainfall_min": None,
    }
    rain_col = infer_rainfall_column(dynamic_feature_names)
    if rain_col is None:
        return stats

    min_rainfall = None
    for year in years:
        stats_record = load_or_build_year_temporal_stats(
            data_dir=data_dir,
            city=city,
            source=source,
            year=year,
            cache_root=cache_root,
            static_payload=static_payload,
            mapping_df=mapping_df,
            base_hash=base_hash,
        )
        year_min = stats_record.get("raw_rainfall_min")
        if year_min is None:
            continue
        min_rainfall = float(year_min) if min_rainfall is None else min(min_rainfall, float(year_min))
    stats["raw_rainfall_min"] = min_rainfall

    if train_years:
        scaler_cols, means, stds = fit_dynamic_scaler_from_year_cache_stats(
            data_dir=data_dir,
            city=city,
            source=source,
            train_years=train_years,
            cache_root=cache_root,
            static_payload=static_payload,
            mapping_df=mapping_df,
            base_hash=base_hash,
        )
        if scaler_cols != list(dynamic_feature_names):
            raise ValueError(
                f"Dynamic feature columns mismatch between scaler stats and validation inputs for {city}."
            )

        per_year_diagnostics = []
        worst_year = None
        worst_feature = None
        worst_feature_max_abs = 0.0
        for year in years:
            payload, _ = load_or_build_year_temporal_cache(
                data_dir=data_dir,
                city=city,
                source=source,
                year=year,
                cache_root=cache_root,
                static_payload=static_payload,
                mapping_df=mapping_df,
                base_hash=base_hash,
            )
            year_scaled = scale_dynamic_tensor(payload["x_dynamic"], scaler_cols, means, stds).to(torch.float32)
            year_flat = year_scaled.reshape(-1, len(scaler_cols))
            feature_max_abs = year_flat.abs().max(dim=0).values.cpu().numpy()
            top_idx = int(feature_max_abs.argmax()) if len(feature_max_abs) else 0
            top_feature_name = (
                scaler_cols[top_idx] if top_idx < len(scaler_cols) else f"dynamic_{top_idx}"
            ) if len(feature_max_abs) else None
            year_max_abs = float(feature_max_abs[top_idx]) if len(feature_max_abs) else 0.0
            per_year_diagnostics.append(
                {
                    "year": int(year),
                    "max_abs": year_max_abs,
                    "top_feature": top_feature_name,
                }
            )
            if year_max_abs > worst_feature_max_abs:
                worst_feature_max_abs = year_max_abs
                worst_year = int(year)
                worst_feature = top_feature_name

        stats["scaled_dynamic_diagnostics"] = {
            "train_years": [int(year) for year in train_years],
            "worst_year": worst_year,
            "worst_feature": worst_feature,
            "worst_feature_max_abs": float(worst_feature_max_abs),
            "per_year_max_abs": per_year_diagnostics,
        }
    return stats


def load_fold_tensors(
    data_dir: Path,
    city: str,
    source: str,
    fold_years: list[int],
    train_years: list[int],
    hex_ids: Optional[list[str]] = None,
    mapping_df: Optional[pd.DataFrame] = None,
    cache_root: Optional[Path] = None,
    return_scaler: bool = False,
    include_depth: bool = False,
):
    """
    Returns (dynamic_tensor, label_tensor, timestamps, dyn_cols). With
    return_scaler=True returns two extra dicts (means, stds) -- the z-score
    parameters fitted on `train_years` -- so callers can convert physical
    thresholds (e.g. "0.1 mm of rain") into the model's scaled units.
    """
    static_payload = load_or_build_static_graph_cache(data_dir, city, cache_root=cache_root)
    cached_hex_ids = list(static_payload["hex_ids"])
    hex_ids = hex_ids or cached_hex_ids
    full_mapping_df = load_hex_weather_mapping(data_dir, city, cached_hex_ids)
    base_hash = compute_temporal_base_hash(data_dir, city)
    value_cols, means, stds = fit_dynamic_scaler_from_year_cache_stats(
        data_dir=data_dir,
        city=city,
        source=source,
        train_years=train_years,
        cache_root=cache_root,
        static_payload=static_payload,
        mapping_df=full_mapping_df,
        base_hash=base_hash,
    )
    dynamic_tensor, label_tensor, timestamps, dyn_cols = assemble_yearly_temporal_tensors(
        data_dir=data_dir,
        city=city,
        source=source,
        years=fold_years,
        dyn_cols=value_cols,
        means=means,
        stds=stds,
        cache_root=cache_root,
        static_payload=static_payload,
        mapping_df=full_mapping_df,
        base_hash=base_hash,
        include_depth=include_depth,
    )
    if hex_ids != cached_hex_ids:
        cache_index = {hex_id: idx for idx, hex_id in enumerate(cached_hex_ids)}
        node_indices = [cache_index[hex_id] for hex_id in hex_ids]
        dynamic_tensor = dynamic_tensor[:, node_indices, :]
        label_tensor = label_tensor[:, node_indices]

    # Global Cleanup: Strip NaNs and Infinites once so the DataLoader doesn't choke.
    dynamic_tensor = torch.nan_to_num(dynamic_tensor, nan=0.0, posinf=0.0, neginf=0.0)
    if return_scaler:
        return dynamic_tensor, label_tensor, timestamps, dyn_cols, means, stds
    return dynamic_tensor, label_tensor, timestamps, dyn_cols


def precompute_yearly_tensor_caches(
    data_dir: Path,
    city: str,
    source: str,
    years: list[int],
    cache_root: Optional[Path] = None,
    force_rebuild: bool = False,
    rebuild_years: Optional[list[int]] = None,
) -> dict:
    static_payload = load_or_build_static_graph_cache(
        data_dir=data_dir,
        city=city,
        cache_root=cache_root,
        force_rebuild=force_rebuild,
    )
    base_hash = compute_temporal_base_hash(data_dir, city)
    mapping_df = load_hex_weather_mapping(data_dir, city, list(static_payload["hex_ids"]))
    records: list[dict] = []
    ordered_years = sorted(set(int(year) for year in years))
    rebuild_year_set = {int(year) for year in rebuild_years} if rebuild_years else set()
    for year in tqdm(ordered_years, desc="Precomputing Yearly Caches", unit="year"):
        payload, stats_record = load_or_build_year_temporal_cache(
            data_dir=data_dir,
            city=city,
            source=source,
            year=year,
            cache_root=cache_root,
            static_payload=static_payload,
            mapping_df=mapping_df,
            base_hash=base_hash,
            force_rebuild=force_rebuild or year in rebuild_year_set,
        )
        records.append(
            {
                "year": int(year),
                "timesteps": int(len(payload["timestamps"])),
                "num_nodes": int(payload["x_dynamic"].shape[1]) if payload["x_dynamic"].dim() >= 2 else 0,
                "dynamic_dim": int(payload["x_dynamic"].shape[2]) if payload["x_dynamic"].dim() >= 3 else 0,
                "cache_path": str(get_year_temporal_cache_path(city, source, year, cache_root=cache_root)),
                "raw_rainfall_min": stats_record.get("raw_rainfall_min"),
            }
        )
        del payload
        gc.collect()
    return {
        "city": city,
        "source": source,
        "static_graph_path": str(get_static_graph_cache_path(city, cache_root=cache_root)),
        "temporal_cache_dir": str(get_shared_training_cache_dir(city, source, cache_root=cache_root)),
        "rebuild_years": sorted(rebuild_year_set),
        "years": records,
    }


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

def build_input_window(dynamic: torch.Tensor, t: int, seq_len: int, lead: int = 1,
                       future_rain_idx: Optional[int] = None) -> torch.Tensor:
    """Input window for hours t-seq_len .. t-1, shape (seq_len, N, D) or (seq_len, N, D + 1).

    With future_rain_idx (--future_rain) one channel is appended LAST: the same scaled rain shifted
    `lead` hours ahead, so its final `lead` steps are the rain of hours t .. t+lead-1, i.e. up to and
    including the target hour. That is recorded rain: a PERFECT rain forecast. Labels and water depth
    of those hours are never exposed. Training, evaluation and export all build windows here.
    """
    x = dynamic[t - seq_len : t]
    if future_rain_idx is None:
        return x.clone()
    ahead = dynamic[t - seq_len + lead : t + lead, :, future_rain_idx].unsqueeze(-1)
    if ahead.shape[0] != seq_len:
        raise IndexError(f"window ending at {t} has no rain up to hour {t + lead - 1}")
    return torch.cat([x, ahead], dim=-1)


def window_max_rain(x_dyn: torch.Tensor, rain_idx) -> Optional[torch.Tensor]:
    """Per-node max scaled rain (B, N) over the window; rain_idx is one channel or a list of channels
    (past rain + forecast rain), so the physics "dry" rule does not call a hex dry before forecast rain."""
    if rain_idx is None:
        return None
    if isinstance(rain_idx, int):
        return x_dyn[:, :, :, rain_idx].amax(dim=1)
    return x_dyn[:, :, :, list(rain_idx)].amax(dim=(1, 3))


class FloodWindowDataset(torch.utils.data.Dataset):
    """
    Sliding-window dataset over hourly flood data.

    Returns (x_window, y_label) pairs where:
      x_window : (seq_len, N, D_dyn)  - dynamic features over the look-back window
      y_label  : (N,)                 - binary flood label at the target timestep

    Windows cover hours t-seq_len .. t-1; the target is the label at t + lead_hours - 1
    (lead_hours = 1 is the original next-hour task). `valid_t` holds window ends t, and
    `target_t` the matching target hours.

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
        augment: bool = False,
        lead_hours: int = 1,
        future_rain_idx: Optional[int] = None,
    ):
        if augment and future_rain_idx is not None:
            raise ValueError("augment=True is not supported with the future-rain channel")
        self.future_rain_idx = future_rain_idx
        self.dynamic = dynamic_tensor
        self.labels  = label_tensor
        self.seq_len = seq_len
        self.augment = augment
        self.lead = max(1, int(lead_hours))
        off = self.lead - 1

        self.rain_indices: list[int] = []
        if dyn_cols is not None:
            self.rain_indices = [
                i for i, c in enumerate(dyn_cols)
                if "rain" in c.lower() or "precip" in c.lower()
            ]

        print(f"    ? Applying Vectorized Smart Downsampling "
              f"(keep_dry_ratio={keep_dry_ratio})...", flush=True)
        T = dynamic_tensor.size(0)

        # -- 1. Keep every window whose TARGET hour has at least one flooded hex --
        target_flood = self.labels.sum(dim=1) > 0  # (T,) by target hour
        flood_mask = torch.zeros(T, dtype=torch.bool, device=self.labels.device)
        flood_mask[: T - off] = target_flood[off:]

        # -- 2. Keep every window where meaningful rain fell (cloudburst detection) --
        rain_mask = torch.zeros(T, dtype=torch.bool, device=self.labels.device)
        if self.rain_indices:
            # Max rain across all hexes for each hour, then rolling window sum.
            hourly_max  = self.dynamic[:, :, self.rain_indices].amax(dim=(1, 2))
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
        if off:
            final_mask[T - off:] = False  # target hour t + lead - 1 must exist

        self.valid_t = final_mask.nonzero(as_tuple=True)[0].tolist()
        self.target_t = [t + off for t in self.valid_t]
        self.window_rain = []
        self.window_is_flood = []
        for t in self.valid_t:
            self.window_is_flood.append(bool((self.labels[t + off] > 0).any().item()))
            if self.rain_indices:
                rain_score = float(
                    self.dynamic[t - self.seq_len : t, :, self.rain_indices]
                    .amax(dim=(1, 2))
                    .sum()
                    .item()
                )
            else:
                rain_score = 0.0
            self.window_rain.append(rain_score)

        rain_scores = np.asarray(self.window_rain, dtype=np.float32) if self.window_rain else np.zeros(0, dtype=np.float32)
        positive_mask = np.asarray(self.window_is_flood, dtype=bool)
        if positive_mask.any():
            flood_rain_threshold = float(np.quantile(rain_scores[positive_mask], 0.8))
        else:
            flood_rain_threshold = float("inf")
        obvious = []
        moderate = []
        sample_weights = []
        self.positive_indices = []
        for idx, (is_flood, rain_score) in enumerate(zip(self.window_is_flood, self.window_rain)):
            if is_flood:
                self.positive_indices.append(idx)
                sample_weights.append(3.0)
            else:
                sample_weights.append(1.0)
            if (is_flood and rain_score >= flood_rain_threshold) or ((not is_flood) and rain_score <= 0.0):
                obvious.append(idx)
            if (is_flood and rain_score > 0.0) or ((not is_flood) and rain_score <= 2.0):
                moderate.append(idx)
        self.obvious_indices = obvious if obvious else list(range(len(self.valid_t)))
        self.moderate_indices = moderate if moderate else list(range(len(self.valid_t)))
        self.sample_weights = torch.tensor(sample_weights, dtype=torch.float32)

        original = max(T - seq_len - off, 1)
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
        t = self.valid_t[idx]
        if self.augment and self.window_is_flood[idx]:
            jitter = random.choice([-1, 0, 1])
            candidate_t = t + jitter
            if self.seq_len <= candidate_t and candidate_t + self.lead - 1 < self.dynamic.size(0):
                t = candidate_t

        x_window = build_input_window(self.dynamic, t, self.seq_len, self.lead, self.future_rain_idx)
        y = self.labels[t + self.lead - 1].clone().to(torch.float32)       # (N,)

        if self.augment and self.window_is_flood[idx]:
            if self.rain_indices:
                scale = random.uniform(0.85, 1.15)
                x_window[:, :, self.rain_indices] = x_window[:, :, self.rain_indices] * scale

            if self.positive_indices and random.random() < 0.3:
                mix_idx = random.choice(self.positive_indices)
                mix_t = self.valid_t[mix_idx]
                mix_x = self.dynamic[mix_t - self.seq_len : mix_t]
                mix_y = self.labels[mix_t + self.lead - 1].to(torch.float32)
                lam = np.random.beta(0.4, 0.4)
                x_window = (lam * x_window) + ((1.0 - lam) * mix_x)
                y = (lam * y) + ((1.0 - lam) * mix_y)
        return x_window, y


# ------------------ Target / Prediction Helpers ------------------

def build_targets(y_flood: torch.Tensor) -> dict:
    """
    Assemble the targets dict expected by UrbanFlowLoss.

    hazard_mm and risk_score are zero-filled placeholders; the corresponding
    loss terms are disabled (w_mse=0.0, w_risk=0.0) until real labels exist.
    """
    return {
        "flood_label": y_flood.reshape(-1),
        "hazard_mm":   torch.zeros_like(y_flood).reshape(-1),
        "risk_score":  torch.zeros_like(y_flood).reshape(-1),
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

# ------------------ Batch-Norm recalibration for SWA ------------------

def recalibrate_batchnorm(
    model: nn.Module,
    loader,
    x_static: torch.Tensor,
    edge_index: torch.Tensor,
    edge_attr: Optional[torch.Tensor],
    device: torch.device,
    max_batches: int = 200,
) -> None:
    """
    Manual replacement for torch.optim.swa_utils.update_bn().

    update_bn(loader, model) assumes a model whose forward() takes a single
    tensor pulled straight from the loader (`model(input)`); UrbanFlowSTGNN's
    forward() needs four positional arguments (x_static, x_dynamic_seq,
    edge_index, edge_attr), which is exactly the TypeError this project's
    comment referred to when update_bn() was removed for SWA.

    Running the model in train() mode with gradients disabled updates
    BatchNorm's running_mean/running_var via its own forward-pass hook,
    the same underlying mechanism update_bn() relies on -- this just calls
    the model the normal way instead of assuming a single-tensor signature.
    """
    momenta = {}
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            momenta[module] = module.momentum
            module.reset_running_stats()
            module.momentum = None  # cumulative moving average, matching update_bn()

    if not momenta:
        return  # no BatchNorm layers found; nothing to recalibrate

    was_training = model.training
    model.train()
    with torch.no_grad(), torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
        for batch_idx, (x_dyn, _y_flood) in enumerate(loader):
            if batch_idx >= max_batches:
                break
            # Slice batch to <= 4 windows to guarantee zero OOM during BN recalibration
            x_dyn = x_dyn[:4].to(device=device, dtype=torch.float32, non_blocking=True)
            model(x_static, x_dyn.permute(0, 2, 1, 3), edge_index, edge_attr)

    for module, momentum in momenta.items():
        module.momentum = momentum
    model.train(was_training)


# ------------------ State-dict helpers ------------------

def clean_state_dict(state: dict) -> dict:
    """CPU copy of a state dict with torch.compile's `_orig_mod.` prefix stripped."""
    return {k.replace("_orig_mod.", ""): v.detach().cpu().clone() for k, v in state.items()}


def load_init_weights(path) -> dict:
    """
    Read model weights from any checkpoint this project has produced and return a plain,
    CPU, prefix-free state dict:
      * a bare state dict (best_model.pt / base_model.pt / physics_*.pt)
      * a per-epoch training checkpoint ({"model_state": ..., "optimizer_state": ...})
      * an SWA AveragedModel dump (keys "module.*" plus "n_averaged"), as written by the old code
    A torch.compile `_orig_mod.` prefix is stripped in every case.
    """
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict) and "model_state" in obj:
        obj = obj["model_state"]
    if not isinstance(obj, dict):
        raise ValueError(f"{path}: not a state dict / checkpoint (got {type(obj).__name__})")
    if "n_averaged" in obj:                                   # AveragedModel wrapper
        obj = {k[len("module."):]: v for k, v in obj.items() if k.startswith("module.")}
    return clean_state_dict(obj)


# Keys that older checkpoints contain but the current model no longer has (it was defined and
# never used in forward(), so dropping it does not change predictions).
_LEGACY_UNUSED_KEYS = {"dynamic_proj.weight", "dynamic_proj.bias"}


def load_state_into(model: nn.Module, state: dict, strict: bool = True):
    """
    Load a (possibly `_orig_mod.`-prefixed) state dict into a model that may or may
    not be wrapped by torch.compile. Parameters are shared with the compiled
    wrapper, so loading into the underlying module updates both.
    """
    target = getattr(model, "_orig_mod", model)
    return target.load_state_dict(
        {k.replace("_orig_mod.", ""): v for k, v in state.items()}, strict=strict
    )


# ------------------ Physics fine-tuning stage ------------------

PHYSICS_DEFAULTS = {
    "enabled": False,            # master switch (config `physics.enabled`, CLI --no_physics)
    "sweep": False,              # True: run every non-empty subset of {grav, mass, sink}
    "weights": [0.1, 0.1, 0.1],  # [gravity, mass, sink], relative to the focal loss (auto_scale)
    "experiments": None,         # optional explicit list of {name, weights}
    "control": None,             # add a zero-physics fine-tune as a control (None -> on iff sweep)
    "auto_scale": True,
    "max_scale_factor": 50.0,
    "max_phys_ratio": 1.0,
    "epochs": 10,
    "patience": 3,
    "lr": 1e-5,
    "rain_dry_mm": 0.1,          # window-max rainfall <= this counts as "dry"
    "dry_prob_cap": 0.1,
    "max_f1_drop": 0.02,         # physics model must keep >= (1 - this) x base F1@0.5
    "require_phys_viol_not_worse": True,
}

_METRIC_KEYS = ("loss", "f1_at_0_5", "precision", "recall", "csi", "far",
                "auc_pr", "roc_auc", "brier", "phys_viol")


def _metric_summary(m: dict) -> dict:
    return {k: float(m[k]) for k in _METRIC_KEYS if k in m}


CONTROL_NAME = "Control_NoPhysics"


def physics_experiment_grid(weights, sweep: bool, experiments=None, control: bool = False) -> list[dict]:
    """
    The experiments to run. `control=True` prepends a fine-tune with ALL physics weights
    at zero: same extra epochs / LR, no physics. Without it, any F1 gain after the physics
    stage can't be separated from simply having trained a few more epochs.
    """
    if experiments:
        grid = [{"name": str(e["name"]), "weights": tuple(float(x) for x in e["weights"])}
                for e in experiments]
    else:
        grid = _physics_grid(weights, sweep)
    if control:
        grid = [{"name": CONTROL_NAME, "weights": (0.0, 0.0, 0.0)}] + grid
    return grid


def _physics_grid(weights, sweep: bool) -> list[dict]:
    wg, wm, ws = (float(x) for x in weights)
    if not sweep:
        return [{"name": "Physics", "weights": (wg, wm, ws)}]
    combos = [
        ("Grav", (wg, 0.0, 0.0)), ("Mass", (0.0, wm, 0.0)), ("Sink", (0.0, 0.0, ws)),
        ("Grav_Mass", (wg, wm, 0.0)), ("Grav_Sink", (wg, 0.0, ws)),
        ("Mass_Sink", (0.0, wm, ws)), ("Grav_Mass_Sink", (wg, wm, ws)),
    ]
    return [{"name": n, "weights": w} for n, w in combos if any(x > 0 for x in w)]


def run_physics_finetune(
    model,
    base_state: dict,
    name: str,
    weights,
    train_loader,
    val_loader,
    x_static,
    edge_index,
    edge_attr,
    device,
    elevation,
    rain_idx: int,
    loss_kwargs: dict,
    physics_cfg: dict,
    amp_enabled: bool,
    grad_accum_steps: int,
    log_every_batches: int,
) -> dict:
    """
    Fine-tune from `base_state` for a few epochs with the physics terms switched on
    (low LR), using the SAME train_epoch/eval_epoch/metrics as base training.
    Returns the best epoch (by val f1_at_0_5, the same criterion base training
    uses) as a CPU state dict plus its metrics and the per-epoch history.
    """
    load_state_into(model, base_state)
    criterion = UrbanFlowLoss(
        **loss_kwargs,
        w_grav=weights[0], w_mass=weights[1], w_sink=weights[2],
        auto_scale=physics_cfg["auto_scale"],
        max_scale_factor=physics_cfg["max_scale_factor"],
        max_phys_ratio=physics_cfg["max_phys_ratio"],
        rain_dry_threshold=physics_cfg["rain_dry_threshold_scaled"],
        dry_prob_cap=physics_cfg["dry_prob_cap"],
    ).to(device)

    decay_params, no_decay_params = [], []
    for pname, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (no_decay_params if ("bias" in pname or "norm" in pname) else decay_params).append(param)
    optimizer = AdamW(
        [{"params": decay_params, "weight_decay": 1e-4},
         {"params": no_decay_params, "weight_decay": 0.0}],
        lr=physics_cfg["lr"],
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    # With --curriculum the train sampler restricts the data by epoch (epochs < 5: "obvious" windows
    # only, < 15: moderate). The physics stage is not part of that schedule -- always use the full
    # (weighted) set, regardless of what epoch the sampler was last left on.
    _sampler = getattr(train_loader, "sampler", None)
    if hasattr(_sampler, "set_epoch"):
        _sampler.set_epoch(10 ** 6)

    tag = f"phys:{name}"
    best = {"f1": -float("inf"), "state": None, "metrics": None, "epoch": 0}
    history, stale = [], 0
    epochs = int(physics_cfg["epochs"])
    for ep in range(1, epochs + 1):
        train_loss = train_epoch(
            model, train_loader, criterion, optimizer, x_static, edge_index, edge_attr, device,
            elevation=elevation, scaler=scaler, amp_enabled=amp_enabled,
            fold_idx=tag, epoch_idx=ep, total_epochs=epochs,
            log_every_batches=log_every_batches, grad_accum_steps=grad_accum_steps,
            rain_idx=rain_idx,
        )
        val = eval_epoch(
            model, val_loader, criterion, x_static, edge_index, edge_attr, device,
            elevation=elevation, amp_enabled=amp_enabled,
            fold_idx=tag, epoch_idx=ep, total_epochs=epochs,
            log_every_batches=log_every_batches, rain_idx=rain_idx,
        )
        comps = criterion.describe_last()
        rec = {"epoch": ep, "train_loss": float(train_loss), **_metric_summary(val),
               "scale_grav": comps.get("scale_grav"), "scale_mass": comps.get("scale_mass"),
               "scale_sink": comps.get("scale_sink")}
        history.append(rec)
        print(
            f"   [{tag}] epoch {ep}/{epochs} | train_loss={train_loss:.4f} | "
            f"f1@0.5={val['f1_at_0_5']:.4f} | csi={val['csi']:.4f} | far={val['far']:.4f} | "
            f"recall={val['recall']:.4f} | phys_viol={val['phys_viol']:.4f} | "
            f"scale(g/m/s)={comps.get('scale_grav', 0):.1f}/{comps.get('scale_mass', 0):.1f}/"
            f"{comps.get('scale_sink', 0):.1f}",
            flush=True,
        )
        if val["f1_at_0_5"] > best["f1"] + 1e-6:
            best = {"f1": val["f1_at_0_5"], "state": clean_state_dict(model.state_dict()),
                    "metrics": _metric_summary(val), "epoch": ep}
            stale = 0
        else:
            stale += 1
            if stale >= int(physics_cfg["patience"]):
                print(f"   [{tag}] early stop at epoch {ep} (best epoch {best['epoch']})", flush=True)
                break
    del optimizer, scaler, criterion
    return {"name": name, "weights": list(weights), "best_epoch": best["epoch"],
            "best_metrics": best["metrics"], "best_state": best["state"], "history": history}


def decide_physics_deployment(base_metrics: dict, results: list[dict], max_f1_drop: float,
                              require_phys_viol_not_worse: bool):
    """
    A physics-tuned candidate is only deployable if it (a) keeps F1@0.5 within
    `max_f1_drop` (relative) of the base model and (b) does not raise the physics
    violation rate. Among the deployable ones, pick the lowest violation rate
    (ties -> higher F1). Returns the chosen result dict, or None to keep the base.
    """
    base_f1 = float(base_metrics["f1_at_0_5"])
    base_pv = float(base_metrics.get("phys_viol", float("nan")))
    passing = []
    for r in results:
        m = r.get("best_metrics")
        if sum(abs(float(w)) for w in r.get("weights", [1])) == 0.0:
            r["guard"] = {"control": True}   # zero-physics control: reported, never deployed
            continue
        if not m:
            r["guard"] = {"f1_ok": False, "phys_viol_ok": False}
            continue
        f1_ok = m["f1_at_0_5"] >= base_f1 * (1.0 - max_f1_drop)
        pv_ok = True
        if require_phys_viol_not_worse and not math.isnan(base_pv) and not math.isnan(m["phys_viol"]):
            pv_ok = m["phys_viol"] <= base_pv + 1e-12
        r["guard"] = {"f1_ok": bool(f1_ok), "phys_viol_ok": bool(pv_ok)}
        if f1_ok and pv_ok:
            passing.append(r)
    if not passing:
        return None

    def _key(r):
        pv = r["best_metrics"]["phys_viol"]
        return (9e9 if math.isnan(pv) else pv, -r["best_metrics"]["f1_at_0_5"])

    return min(passing, key=_key)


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
    elevation=None,
    scaler=None,
    amp_enabled: bool = False,
    fold_idx=None,
    epoch_idx=None,
    total_epochs=None,
    log_every_batches: int = 25,
    progress_callback=None,
    grad_accum_steps: int = 1,
    rain_idx: Optional[int] = None,
):
    model.train()
    total_loss  = 0.0
    epoch_start = time.time()
    num_batches = max(len(loader), 1)
    optimizer.zero_grad(set_to_none=True)

    for batch_idx, (x_dyn, y_flood) in enumerate(loader, start=1):
        x_dyn   = x_dyn.to(device=device, dtype=torch.float32, non_blocking=True)
        y_flood = y_flood.to(device=device, dtype=torch.float32, non_blocking=True)
        # Diagnostic for first batch
        if batch_idx == 1:
            print(f'[Diagnostic] y_flood min: {y_flood.min().item():.2f}, max: {y_flood.max().item():.2f}')
            print(f'[Diagnostic] x_dyn has NaN: {torch.isnan(x_dyn).any().item()}, Inf: {torch.isinf(x_dyn).any().item()}')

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
        # Check for NaNs in predictions
        if torch.isnan(preds["flood_prob"]).any():
            print(f'[WARNING] NaN detected in flood_prob at batch {batch_idx}. Skipping batch.')
            optimizer.zero_grad(set_to_none=True)
            continue
        # Per-node MAX rainfall over the input window (B, N), in scaled units. Only
        # needed when the criterion has physics terms on; harmless otherwise.
        rain = window_max_rain(x_dyn, rain_idx)
        raw_loss = criterion(
            preds,
            targets,
            edge_index=edge_index,
            elevation=elevation,
            rain=rain,
        )
        loss = raw_loss / max(grad_accum_steps, 1)
        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Non-finite train loss at fold={fold_idx} epoch={epoch_idx} batch={batch_idx}: "
                f"{json.dumps(summarize_batch_tensors(preds, targets))}"
            )

        if scaler is not None and amp_enabled:
            scaler.scale(loss).backward()
            if (batch_idx % max(grad_accum_steps, 1) == 0) or (batch_idx == num_batches):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
        else:
            loss.backward()
            total_norm = 0
            for p in model.parameters():
                if p.grad is not None:
                    param_norm = p.grad.data.norm(2)
                    total_norm += param_norm.item() ** 2
            total_norm = total_norm ** 0.5
            if total_norm > 300.0:
                print(f"⚠️ Gradient Norm Warning: {total_norm:.2f}")
                for name, p in model.named_parameters():
                    if p.grad is not None:
                        if p.grad.data.norm(2).item() > 50.0:
                            print(f"    -> Culprit: {name} (norm={p.grad.data.norm(2).item():.2f})")
            if (batch_idx % max(grad_accum_steps, 1) == 0) or (batch_idx == num_batches):
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        total_loss += raw_loss.item()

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


train_epoch_v2 = train_epoch


@torch.no_grad()
def eval_epoch(
    model,
    loader,
    criterion,
    x_static,
    edge_index,
    edge_attr,
    device,
    elevation=None,
    amp_enabled: bool = False,
    fold_idx=None,
    epoch_idx=None,
    total_epochs=None,
    log_every_batches: int = 25,
    progress_callback=None,
    exp_dir=None,
    hex_ids=None,
    rain_idx: Optional[int] = None,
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
        # FIX: Only freeze GPU to draw maps on epochs 10, 20, 30 (or final)
        if batch_idx == 1 and exp_dir is not None and (epoch_idx % 10 == 0 or epoch_idx == total_epochs):
            try:
                sample_probs = preds["flood_prob"].reshape(x_dyn.size(0), x_static.size(0))[0]
                fold_label = f"fold_{int(fold_idx):02d}" if fold_idx is not None else "fold_unknown"
                viz_dir = Path(exp_dir) / "visualizations" / fold_label
                save_gnn_spatial_graph(edge_index, sample_probs, epoch_idx, str(viz_dir), hex_ids=hex_ids)
            except Exception as exc:
                print(f"    ??  Could not generate graph viz: {exc}", flush=True)

        preds = cast_prediction_dict(preds)
        targets = build_targets(y_flood)
        rain = window_max_rain(x_dyn, rain_idx)
        batch_loss = criterion(
            preds,
            targets,
            edge_index=edge_index,
            elevation=elevation,
            rain=rain,
        )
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

# -- Advanced Meteorological Metrics --
    try:
        from sklearn.metrics import roc_auc_score
        auc_pr, brier = calculate_advanced_metrics(all_labels.numpy(), all_preds.numpy())
        roc_auc = roc_auc_score(all_labels.numpy(), all_preds.numpy())

        # Recalculate CSI, FAR, F2 using the honest 0.5 threshold
        pred_cls_05 = (all_preds >= 0.5).float()
        tp_05 = ((pred_cls_05 == 1) & (all_labels == 1)).sum().item()
        fp_05 = ((pred_cls_05 == 1) & (all_labels == 0)).sum().item()
        fn_05 = ((pred_cls_05 == 0) & (all_labels == 1)).sum().item()

        csi = tp_05 / (tp_05 + fp_05 + fn_05 + 1e-9)
        far = fp_05 / (tp_05 + fp_05 + 1e-9)
        f2 = (5 * precision * recall) / (4 * precision + recall + 1e-9)
    except Exception as e:
        print(f"   [WARN] Sklearn metrics error: {e}", flush=True)
        auc_pr, brier, roc_auc, csi, far, f2 = [float("nan")] * 6

    # -- Physics Violation (Isolated Block) --
    try:
        if elevation is not None:
            # 1. Ensure everything is on the same device as the predictions
            device = all_preds.device
            num_nodes = x_static.size(0)
            preds_2d = all_preds.to(device).reshape(-1, num_nodes)
            
            # 2. Ensure edge_index and elevation are on the same device
            src = edge_index[0].to(device)
            dst = edge_index[1].to(device)
            elev = elevation.to(device)
            
            # 3. Perform the calculation
            valid_flow_edges = elev[src] > elev[dst]
            src_valid = src[valid_flow_edges]
            dst_valid = dst[valid_flow_edges]
            
            if len(src_valid) > 0:
                # Use mean() across the batch dimension
                violations = preds_2d[:, src_valid] > (preds_2d[:, dst_valid] + 0.1)
                phys_viol = violations.float().mean().item()
            else:
                phys_viol = 0.0
        else:
            phys_viol = float("nan")
    except Exception as e:
        print(f"   [WARN] Physics violation error: {e}", flush=True)
        phys_viol = float("nan")

    return {
        "loss":           total_loss / num_batches,
        "f1_at_0_5":      f1_at_0_5,
        "precision":      precision,
        "recall":         recall,
        "auc_pr":         auc_pr,
        "roc_auc":        roc_auc,
        "brier":          brier,
        "csi":            csi,
        "far":            far,
        "f2":             f2,
        "phys_viol":      phys_viol,
        "best_threshold": best_thr_metrics["threshold"],
        "best_f1":        best_thr_metrics["f1"],
        "preds":          all_preds,
        "labels":         all_labels,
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
    parser.add_argument("--epochs",       type=int,   default=None)
    parser.add_argument("--lr",           type=float, default=None)
    parser.add_argument("--batch_size",   type=int,   default=None)
    parser.add_argument("--seq_len",      type=int,   default=None)
    parser.add_argument("--hidden",       type=int,   default=None)
    parser.add_argument("--use_gat",      action="store_true", default=None)
    parser.add_argument("--num_workers",  type=int,   default=get_available_cpu_count(),
                        help="DataLoader worker count; defaults to available CPU cores, set 0 for debugging")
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
    parser.add_argument("--early_stop_patience", type=int, default=None,
                        help="Stop a fold after this many epochs without validation F1 improvement")
    parser.add_argument("--early_stop_min_delta", type=float, default=None,
                        help="Minimum validation F1 improvement to reset early stopping")
    parser.add_argument("--grad_accum_steps", type=int, default=None)
    parser.add_argument("--curriculum", action="store_true", default=None)
    parser.add_argument("--swa_start_epoch", type=int, default=None)
    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--hierarchical", action="store_true", default=None)
    parser.add_argument("--lambda_physics", type=float, default=None,
                        help="DEPRECATED/ignored: replaced by the `physics:` config section")
    parser.add_argument("--no_physics", action="store_true",
                        help="Skip the physics fine-tuning stage even if enabled in config")
    parser.add_argument("--physics_sweep", action="store_true",
                        help="Run every subset of {gravity, mass, sink} instead of one configuration")
    parser.add_argument("--push_s3", action="store_true")
    parser.add_argument("--pretrained_from", type=str, default=None)
    parser.add_argument("--init_from", type=str, default=None,
                        help="Path to a checkpoint (any format this project writes) to start from. "
                             "Without --physics_only this warm-starts base training.")
    parser.add_argument("--physics_only", action="store_true",
                        help="Skip base training: load --init_from as the base model, then run only "
                             "the physics fine-tune stage, the deployment guard and the exports "
                             "(final fold only).")
    parser.add_argument("--freeze_spatial_layers", type=int, default=0)
    parser.add_argument("--production", action="store_true", help="Run a single continuous training block")
    parser.add_argument("--test_years", type=int, nargs="*", default=[],
                        help="Years held out completely (never trained on, never used for epoch/threshold "
                             "selection). Score them afterwards with tools/evaluate_test_year.py.")
    parser.add_argument("--lead_hours", type=int, default=1,
                        help="Forecast lead: inputs t-12..t-1 predict the label at t+L-1 (1 = next hour, as before)")
    parser.add_argument("--depth_input", action="store_true",
                        help="Add the simulated water depth (hazard residual_water_mm, log1p/4) as an input channel")
    parser.add_argument("--future_rain", action="store_true",
                        help="Add the recorded rain of the forecast hours t..t+L-1 as an input channel "
                             "(assumes a perfect rain forecast)")
    parser.add_argument("--no_resume",  action="store_true",
                        help="Start fresh instead of resuming the latest checkpoint")
    parser.add_argument("--smoke",      action="store_true",
                        help="Quick test with minimal data (200 timesteps)")
    parser.add_argument("--seed",       type=int, default=None)
    parser.add_argument("--config",     type=str, default="config.yaml",
                        help="Path to YAML configuration file")
    args = parser.parse_args()
    configure_streams()

    # Load config
    config = load_config(args.config)
    city = args.city.lower()
    source = args.source
    data_dir = get_data_dir()

    # Merge command-line overrides with config
    cfg = config.copy()
    # CLI flag -> (config section, config key). This used to look for the CLI name itself inside
    # the training/hydrology/loss sections, so --lr, --hidden and --seq_len (whose config keys are
    # learning_rate, architecture.hidden_dim, hydrology.time_of_concentration_hours) were
    # silently ignored.
    cli_to_cfg = {
        "epochs": ("training", "epochs"), "lr": ("training", "learning_rate"),
        "batch_size": ("training", "batch_size"), "grad_accum_steps": ("training", "grad_accum_steps"),
        "early_stop_patience": ("training", "early_stop_patience"),
        "early_stop_min_delta": ("training", "early_stop_min_delta"),
        "swa_start_epoch": ("training", "swa_start_epoch"),
        "seq_len": ("hydrology", "time_of_concentration_hours"),
        "hidden": ("architecture", "hidden_dim"),
    }
    for flag, (section, key) in cli_to_cfg.items():
        val = getattr(args, flag, None)
        if val is not None:
            cfg.setdefault(section, {})[key] = val
    if args.use_gat is not None:
        cfg["architecture"]["model_type"] = "gatv2" if args.use_gat else "gcn"
    cfg["architecture"]["model_type"] = normalize_model_type(cfg["architecture"]["model_type"])
    if args.hierarchical is not None:
        cfg["architecture"]["use_hierarchical"] = args.hierarchical
    if args.curriculum is not None:
        cfg["training"]["curriculum"] = args.curriculum
    if args.seed is not None:
        cfg["training"]["seed"] = args.seed
    if args.lead_hours < 1:
        raise SystemExit("--lead_hours must be >= 1")
    # Recorded in config_snapshot.yaml and split.json; evaluate_test_year.py / export_demo_scenario.py read it.
    cfg["task"] = {"lead_hours": int(args.lead_hours), "depth_input": bool(args.depth_input),
                   "future_rain": bool(args.future_rain),
                   "depth_channel": DEPTH_COL if args.depth_input else None,
                   "depth_scaling": f"log1p(residual_water_mm) / {DEPTH_LOG_DIVISOR:g}" if args.depth_input else None}
    lead_hours = int(args.lead_hours)
    print(f"   -> Task: inputs t-{cfg['hydrology']['time_of_concentration_hours']}..t-1 -> label at t+{lead_hours - 1} "
          f"(lead {lead_hours} h); water-depth input {'ON' if args.depth_input else 'off'}; "
          f"rain for the forecast hours {'ON (perfect forecast)' if args.future_rain else 'off'}", flush=True)

    # Extract parameters from merged config
    seq_len             = cfg["hydrology"]["time_of_concentration_hours"]
    hidden              = cfg["architecture"]["hidden_dim"]
    hierarchical        = cfg["architecture"]["use_hierarchical"]
    epochs              = cfg["training"]["epochs"]
    lr                  = cfg["training"]["learning_rate"]
    batch_size          = cfg["training"]["batch_size"]
    seed                = cfg["training"]["seed"]
    early_stop_patience = cfg["training"]["early_stop_patience"]
    early_stop_min_delta = cfg["training"]["early_stop_min_delta"]
    # Reset grad_accum_steps inside each fold so OOM recovery does not drift across folds.
    curriculum          = cfg["training"]["curriculum"]
    swa_start_epoch_cfg = cfg["training"].get("swa_start_epoch", int(0.8 * epochs))
    if args.lambda_physics is not None or cfg["loss"].get("lambda_physics"):
        print("WARN `lambda_physics` (CLI/config) is deprecated and ignored; use the "
              "`physics:` config section (w_grav/w_mass/w_sink via physics.weights).", flush=True)
    swa_lr              = float(cfg["training"].get("swa_lr", 0.5 * lr))
    # focal_alpha/focal_gamma/w_mse/w_risk/w_graph previously sat in config.yaml's
    # loss section but were never actually read anywhere in this file -- w_mse/
    # w_risk/w_graph were hardcoded at the UrbanFlowLoss(...) call site below, and
    # alpha/gamma always fell back to UrbanFlowLoss's class defaults regardless of
    # what config said. Now genuinely wired through, with those same values as
    # defaults so omitting them from config.yaml keeps current behavior.
    focal_alpha         = cfg["loss"].get("focal_alpha", 0.98)
    focal_gamma         = cfg["loss"].get("focal_gamma", 2.0)
    loss_w_mse          = cfg["loss"].get("w_mse", 0.0)
    loss_w_risk         = cfg["loss"].get("w_risk", 0.0)
    loss_w_graph        = cfg["loss"].get("w_graph", 0.05)

    # ---- physics fine-tuning settings (all optional; disabled unless physics.enabled) ----
    physics_cfg = dict(PHYSICS_DEFAULTS)
    physics_cfg.update(cfg.get("physics") or {})
    if args.physics_sweep:
        physics_cfg["sweep"] = True
    physics_enabled = bool(physics_cfg["enabled"]) and not args.no_physics
    if args.physics_only:
        if not args.init_from:
            raise SystemExit("--physics_only needs --init_from <checkpoint> (the base model to fine-tune).")
        if not physics_enabled:
            raise SystemExit("--physics_only needs physics enabled (physics.enabled: true and no --no_physics).")
        if not Path(args.init_from).exists():
            raise SystemExit(f"--init_from file not found: {args.init_from}")

    if args.dev:
        epochs = min(epochs, 3)
        print("\n" + "=" * 56, flush=True)
        print("WARNING DEV MODE: 100 nodes, 2 years, 3 epochs", flush=True)
        print("=" * 56 + "\n", flush=True)

    seed_everything(seed)
    device      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = (device.type == "cuda") and (not args.no_amp)
    print(f"Device: {device}  |  AMP: {amp_enabled}", flush=True)

    use_tqdm    = should_use_tqdm(args.progress_mode)
    exp_root    = data_dir / "experiments" / "model_outputs" / source

    resume_name = f"{city}_{source}"
    if args.exp_name:
        resume_name += f"_{args.exp_name}"
    if args.smoke:
        resume_name += "_smoke"
    if args.dev:
        resume_name += "_dev"

    # Determine which model types to train (A/B dual-model support)
    if not args.use_gat and cfg["architecture"].get("run_both", False):
        model_types = ["gcn", "gatv2"]
    else:
        model_types = [cfg["architecture"]["model_type"]]

    # Load static data once (shared across model types)
    static_payload    = load_or_build_static_graph_cache(data_dir, city)
    X_static_cpu      = static_payload["x_static"]
    hex_ids           = list(static_payload["hex_ids"])
    feat_cols         = list(static_payload["feature_cols"])
    edge_index_cpu    = static_payload["edge_index"]
    edge_attr_cpu     = static_payload["edge_attr"]
    if args.dev:
        max_nodes      = min(100, len(hex_ids))
        keep_mask      = (edge_index_cpu[0] < max_nodes) & (edge_index_cpu[1] < max_nodes)
        X_static_cpu   = X_static_cpu[:max_nodes]
        hex_ids        = hex_ids[:max_nodes]
        edge_index_cpu = edge_index_cpu[:, keep_mask]
        edge_attr_cpu  = edge_attr_cpu[keep_mask] if edge_attr_cpu is not None else None
    elevation_idx        = find_feature_index(feat_cols, ["elevation_m", "elevation"])
    elevation_tensor_cpu = X_static_cpu[:, elevation_idx] if elevation_idx is not None else None
    if physics_enabled and elevation_tensor_cpu is None:
        print("WARN physics requested but no elevation feature was found in the static "
              "features; physics stage disabled.", flush=True)
        physics_enabled = False

    # Resolve available years
    weather_path = (
        data_dir / "processed" / city / "weather_high_res"
        / f"{city}_hourly_weather_nodes.parquet"
    )
    import pyarrow.parquet as pq
    import pyarrow.compute as pc
    ts_years = resolve_training_years(weather_path)
    test_years = sorted(int(y) for y in (args.test_years or []))
    if test_years:
        missing = [y for y in test_years if y not in ts_years]
        if missing:
            raise SystemExit(f"--test_years {missing} not in the available years {ts_years}")
        ts_years = [y for y in ts_years if y not in test_years]
        print(f"   -> Held-out TEST years {test_years}: excluded from training and validation.", flush=True)
    gc.collect()

    # Build CV splits
    if args.dev:
        dev_years = ts_years[: min(len(ts_years), 4)]
        splits = []
        for start_idx in range(max(min(len(dev_years) - 2, 2), 0)):
            train_years = dev_years[start_idx : start_idx + 2]
            val_years   = dev_years[start_idx + 2 : start_idx + 3]
            if len(train_years) == 2 and len(val_years) == 1:
                splits.append((train_years, val_years))
        if not splits and len(ts_years) >= 3:
            splits = [(ts_years[:2], ts_years[2:3])]
        splits = splits[:2]
    # --- ADD THIS ELIF BLOCK FOR PRODUCTION ---
    elif args.production:
        print("🚀 PRODUCTION MODE ENGAGED: Continuous Training on all history.", flush=True)
        # Train on all years except the very last one. Validate on the last year.
        train_years = ts_years[:-1]
        val_years = [ts_years[-1]]
        splits = [(train_years, val_years)]
    #----------------------------------------------
    else:
        splits = list(expanding_window_splits(ts_years))

    dyn_cols  = get_dynamic_feature_columns(data_dir, city)
    cache_dir = get_shared_training_cache_dir(city, source)
    gc.collect()

    # --- Outer loop: one full training run per model type ---
    for model_type in model_types:
        use_gat  = (model_type == "gatv2")
        exp_tag  = f"{resume_name}_{model_type}"
        exp_dir  = exp_root / exp_tag
        checkpoints_dir   = exp_dir / "checkpoints"
        resume_dir        = exp_root / f"_resume_{exp_tag}"
        resume_state_path = resume_dir / "resume_state.json"
        runtime_log_path  = resume_dir / "training_runtime_log.jsonl"
        resume_config     = build_resume_config(args, cfg)

        saved_state = None if args.no_resume else load_resume_state(resume_state_path)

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
                f"Resuming run {run_id} from fold {resume_fold_idx + 1}, "
                f"epoch {resume_epoch}",
                flush=True,
            )
        else:
            run_id          = f"{exp_tag}_{uuid.uuid4().hex[:8]}"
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
                "batch_size":        batch_size,
                "best_f1":           0.0,
                "stale_epochs":      0,
            })

        # Checkpoints belong to THIS run. (They used to live under the tag-keyed directory, so two
        # runs sharing an --exp_name wrote into one folder and a later "latest checkpoint" lookup
        # could return another run's weights.) On resume, exp_dir is the original run's directory.
        checkpoints_dir = exp_dir / "checkpoints"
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

        wandb_run = None
        if args.use_wandb:
            if WANDB_AVAILABLE:
                wandb_run = wandb.init(
                    project="urbanflow",
                    name=args.exp_name or f"{city}-{run_id[:8]}",
                    config=vars(args),
                )
            else:
                print("WARN Weights & Biases requested but wandb is not installed.", flush=True)

        print(f"\n=== Training {model_type.upper()} model ===", flush=True)
        print(f"Training data root: {data_dir}", flush=True)
        print(f"Final artifact dir: {exp_dir}", flush=True)
        print(f"Resume state dir:   {resume_dir}", flush=True)
        print(f"Checkpoints dir:    {checkpoints_dir}", flush=True)
        print(f"Progress mode:      {'tqdm' if use_tqdm else 'plain'}", flush=True)

        # Mutable runtime state (updated in signal handler)
        runtime_state = {
            "fold_idx":    None,
            "epoch":       None,
            "batch_size":  batch_size,
            "best_f1":     0.0,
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
            base       = load_resume_state(resume_state_path) or {}
            created_at = base.get("created_at", utc_now_iso())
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
            print(f"\nReceived {signame}; saving resume state before exit.", flush=True)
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

        # Move static graph tensors to device
        X_static       = X_static_cpu.to(device)
        edge_index     = edge_index_cpu.to(device)
        edge_attr      = edge_attr_cpu.to(device) if edge_attr_cpu is not None else None
        elevation_tensor = elevation_tensor_cpu.to(device) if elevation_tensor_cpu is not None else None

        # Best-epoch bookkeeping is PER FOLD. The deployed model comes from the FINAL
        # fold only (most training data); taking the best score across folds would
        # compare F1 on different validation years (the "lucky validation set" trap).
        best_fold_f1: float = float("-inf")      # best f1_at_0_5 in the current fold
        swa_export_path: Optional[Path] = None
        swa_eval_metrics: Optional[dict] = None
        model = None
        final_epoch_state: Optional[dict] = None
        base_best_state: Optional[dict] = None
        base_best_meta: dict = {}
        deployed_state: Optional[dict] = None
        deploy_info: dict = {"deployed": "final_epoch", "reason": "no fold completed in this invocation"}

        print(f"Expanding-window splits: {len(splits)} folds", flush=True)

        pbar_split = tqdm(
            splits, desc="Overall CV Progress", unit="fold", disable=not use_tqdm
        )
        for fold_idx, (train_years, val_years) in enumerate(pbar_split):
            if args.physics_only and fold_idx != len(splits) - 1:
                print(f"Skipping fold {fold_idx + 1} (--physics_only runs the final fold only)", flush=True)
                continue
            if fold_idx < resume_fold_idx:
                print(f"Skipping completed fold {fold_idx + 1} from resumed state",
                      flush=True)
                continue

            best_fold_f1 = float("-inf")
            print(f"\n{'=' * 50}")
            print(f"  FOLD {fold_idx + 1}: Train {train_years[0]}-{train_years[-1]}"
                  f" -> Val {val_years[0]}-{val_years[-1]}")
            print(f"{'=' * 50}")
            append_jsonl(runtime_log_path, {
                "event":       "fold_started",
                "run_id":      run_id,
                "timestamp":   utc_now_iso(),
                "fold":        fold_idx + 1,
                "train_years": train_years,
                "val_years":   val_years,
            })

            # Load fold data
            fold_years = list(train_years) + list(val_years)
            print(f"Loading data for years: {fold_years}", flush=True)
            dynamic_tensor, label_tensor, timestamps, dyn_cols, fold_means, fold_stds = load_fold_tensors(
                data_dir=data_dir,
                city=city,
                source=source,
                fold_years=fold_years,
                train_years=list(train_years),
                hex_ids=hex_ids,
                cache_root=cache_dir.parent.parent,
                return_scaler=True,
                include_depth=bool(args.depth_input),
            )
            # The dynamic tensors are z-scored, so "dry" (e.g. <= 0.1 mm) must be expressed in
            # scaled units for the physics rules; raw 0 mm is NOT 0 in model space.
            fold_rain_idx = find_feature_index(dyn_cols, ["precipitation_mm", "rainfall", "rain", "precip"])
            if args.future_rain and fold_rain_idx is None:
                raise SystemExit("--future_rain needs a rain column in the dynamic features")
            future_rain_idx = fold_rain_idx if args.future_rain else None
            # the future-rain channel is appended last, at index len(dyn_cols)
            physics_rain_idx = [fold_rain_idx, len(dyn_cols)] if args.future_rain else fold_rain_idx
            if physics_enabled and fold_rain_idx is not None:
                _rc = dyn_cols[fold_rain_idx]
                physics_cfg["rain_dry_threshold_scaled"] = (
                    (float(physics_cfg["rain_dry_mm"]) - fold_means[_rc]) / fold_stds[_rc]
                )

            print("Fold tensors ready.", flush=True)
            if args.smoke:
                timestamps     = timestamps[:200]
                print(f"   Smoke mode: {len(timestamps)} timesteps", flush=True)
                dynamic_tensor = dynamic_tensor[:len(timestamps)]
                label_tensor   = label_tensor[:len(timestamps)]
            if args.dev:
                train_year_limit = sorted(set(train_years))[:2]
                val_year_limit   = sorted(set(val_years))[:1]
                ts_arr_dev       = pd.DatetimeIndex(timestamps)
                year_keep_np     = np.asarray(ts_arr_dev.year.isin(train_year_limit + val_year_limit), dtype=bool)
                timestamps       = [ts for ts, keep in zip(timestamps, year_keep_np) if keep]
                year_keep        = torch.as_tensor(year_keep_np, dtype=torch.bool)
                dynamic_tensor   = dynamic_tensor[year_keep]
                label_tensor     = label_tensor[year_keep]
            gc.collect()

            fold_validation_stats = collect_temporal_cache_validation_stats(
                data_dir=data_dir,
                city=city,
                source=source,
                years=fold_years,
                dynamic_feature_names=[c for c in dyn_cols if c != DEPTH_COL],
                train_years=list(train_years),
                cache_root=cache_dir.parent.parent,
            )

            validate_urban_graph_data(
                {
                    "x_static":             X_static_cpu,
                    "x_dynamic":            dynamic_tensor,
                    "edge_index":           edge_index_cpu,
                    "edge_attr":            edge_attr_cpu,
                    "static_feature_names": feat_cols,
                    "dynamic_feature_names": dyn_cols,
                    "dynamic_is_scaled":    True,
                    "elevation_idx":        elevation_idx,
                    "rainfall_idx":         fold_validation_stats.get("rainfall_idx"),
                    "raw_rainfall_min":     fold_validation_stats.get("raw_rainfall_min"),
                },
                city_name=city.title(),
            )

            # Split into train / val subsets
            ts_arr     = pd.DatetimeIndex(timestamps)
            train_mask = torch.as_tensor(np.asarray(ts_arr.year.isin(train_years), dtype=bool), dtype=torch.bool)
            val_mask   = torch.as_tensor(np.asarray(ts_arr.year.isin(val_years), dtype=bool), dtype=torch.bool)

            train_ds = FloodWindowDataset(
                dynamic_tensor[train_mask], label_tensor[train_mask],
                seq_len=seq_len,
                dyn_cols=dyn_cols,
                keep_dry_ratio=cfg["training"].get("keep_dry_ratio", 0.05),
                augment=False,
                lead_hours=lead_hours,
                future_rain_idx=future_rain_idx,
            )
            val_ds = FloodWindowDataset(
                dynamic_tensor[val_mask], label_tensor[val_mask],
                seq_len=seq_len,
                dyn_cols=dyn_cols,
                keep_dry_ratio=1.0,
                augment=False,
                lead_hours=lead_hours,
                future_rain_idx=future_rain_idx,
            )

            if len(train_ds) == 0 or len(val_ds) == 0:
                print("  Insufficient data for this fold, skipping.", flush=True)
                continue

            # Diagnostic: class-imbalance ratio (informational only). This used to be
            # fed into UrbanFlowLoss as `pos_weight`, but UrbanFlowLoss never actually
            # used that parameter -- it was accepted and silently discarded. Imbalance
            # is handled by the focal loss alpha/gamma below; kept here purely as a
            # logged diagnostic of how skewed this fold's training labels are.
            kept_labels = train_ds.labels[train_ds.target_t]
            total_samples = int(kept_labels.numel())
            total_floods  = int((kept_labels > 0).sum().item())
            if total_floods > 0:
                raw_weight = (total_samples - total_floods) / total_floods
                dynamic_pos_weight = min(max(raw_weight, 1.0), 50.0)
            else:
                dynamic_pos_weight = 1.0
            print(f"    class imbalance ratio (diagnostic only, not fed into the loss): "
                  f"{dynamic_pos_weight:.2f}", flush=True)

            loss_kwargs = dict(
                w_mse=loss_w_mse, w_risk=loss_w_risk, w_graph=loss_w_graph,
                alpha=focal_alpha, gamma=focal_gamma,
            )
            # Base training runs WITHOUT physics terms; physics is a separate fine-tuning
            # stage that starts from the best base checkpoint (see below).
            criterion = UrbanFlowLoss(**loss_kwargs).to(device)

            current_batch_size = (
                int(saved_state.get("batch_size", batch_size))
                if saved_state else batch_size
            )
            current_batch_size = max(args.min_batch_size, current_batch_size)
            # Maintain constant effective batch size across OOM recoveries
            target_effective_bs = batch_size * cfg["training"]["grad_accum_steps"]
            grad_accum_steps = max(1, target_effective_bs // current_batch_size)

            curriculum_sampler = CurriculumSampler(train_ds) if curriculum else None

            def make_loaders(bs: int):
                pin     = device.type == "cuda"
                persist = args.persistent_workers and args.num_workers > 0
                tl = torch.utils.data.DataLoader(
                    train_ds,
                    batch_size=bs,
                    shuffle=curriculum_sampler is None,
                    sampler=curriculum_sampler,
                    drop_last=True,
                    num_workers=args.num_workers, pin_memory=pin,
                    persistent_workers=persist,
                )
                vl = torch.utils.data.DataLoader(
                    val_ds, batch_size=bs, shuffle=False,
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

            # Re-create model from scratch for this fold
            model = UrbanFlowSTGNN(
                static_dim=X_static_cpu.shape[1],
                dynamic_dim=len(dyn_cols) + int(args.future_rain),
                hidden_dim=hidden,
                seq_len=seq_len,
                use_gat=use_gat,
                hierarchical=hierarchical,
                # These sat in config.yaml but were never passed to the model (it silently used
                # its own defaults, which happen to be the same values). Now actually applied.
                dropout=cfg["architecture"].get("dropout", 0.2),
                gat_heads=cfg["architecture"].get("gat_heads", 4),
                num_spatial_layers=cfg["architecture"].get("num_spatial_layers", 1),
                gru_layers=cfg["architecture"].get("gru_layers", 2),
            ).to(device)

            if args.init_from:
                try:
                    _res = load_state_into(model, load_init_weights(args.init_from), strict=False)
                except RuntimeError as exc:      # shape mismatch (strict=False doesn't cover sizes)
                    raise RuntimeError(
                        f"--init_from {args.init_from} does not fit this architecture (a size mismatch -- "
                        f"check architecture.hidden_dim / gat_heads / gru_layers / model_type in the "
                        f"config, and that the static feature set is unchanged). First error: "
                        f"{str(exc).strip().splitlines()[1] if len(str(exc).splitlines()) > 1 else exc}"
                    ) from None
                _bad_unexpected = set(_res.unexpected_keys) - _LEGACY_UNUSED_KEYS
                if _res.missing_keys or _bad_unexpected:
                    raise RuntimeError(
                        f"--init_from {args.init_from} does not match this architecture "
                        f"(missing={list(_res.missing_keys)[:5]}, unexpected={sorted(_bad_unexpected)[:5]}). "
                        "Check hidden_dim / gat_heads / model_type in the config."
                    )
                print(f"OK Initialised from {args.init_from} "
                      f"(ignored legacy keys: {sorted(set(_res.unexpected_keys))})", flush=True)

            if args.pretrained_from:
                pretrain_root = REPO_ROOT / "model_training" / "weights" / args.pretrained_from
                pretrain_ptr  = pretrain_root / "latest_model.txt"
                pretrain_path = pretrain_root / "best_model.pt"
                if pretrain_ptr.exists():
                    candidate = pretrain_root / pretrain_ptr.read_text(encoding="utf-8").strip()
                    if candidate.exists():
                        pretrain_path = candidate
                if pretrain_path.exists():
                    pretrained_state = torch.load(pretrain_path, map_location=device)
                    if isinstance(pretrained_state, dict) and "model_state" in pretrained_state:
                        pretrained_state = pretrained_state["model_state"]
                    # Checkpoints saved from a torch.compile'd model carry an `_orig_mod.`
                    # prefix; with strict=False those keys used to be silently ignored,
                    # i.e. "loaded" nothing. Strip the prefix and report what matched.
                    _res = load_state_into(model, pretrained_state, strict=False)
                    print(f"OK Loaded pre-trained weights from: {args.pretrained_from} "
                          f"(missing={len(_res.missing_keys)}, unexpected={len(_res.unexpected_keys)})",
                          flush=True)
                else:
                    print(f"WARN Pre-trained weights not found at {pretrain_path}, training from scratch.", flush=True)

            if args.freeze_spatial_layers > 0:
                for i, block in enumerate(model.spatial_blocks):
                    if i < args.freeze_spatial_layers:
                        for param in block.parameters():
                            param.requires_grad = False
                print(f"Froze first {args.freeze_spatial_layers} spatial blocks for fine-tuning.", flush=True)

            # Exclude biases and LayerNorm parameters from weight decay
            decay_params    = []
            no_decay_params = []
            for name, param in model.named_parameters():
                if not param.requires_grad:
                    continue
                if "bias" in name or "norm" in name:
                    no_decay_params.append(param)
                else:
                    decay_params.append(param)
            no_decay_params.extend([param for param in criterion.parameters() if param.requires_grad])
            optimizer = AdamW([
                {"params": decay_params,    "weight_decay": 1e-4},
                {"params": no_decay_params, "weight_decay": 0.0},
            ], lr=lr)

            scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
            warmup_epochs    = cfg["training"].get("warmup_epochs", 5)
            warmup_scheduler = LambdaLR(
                optimizer,
                lr_lambda=lambda ep: min(1.0, (ep + 1) / warmup_epochs),
            )
            amp_scaler    = torch.amp.GradScaler("cuda", enabled=amp_enabled)
            early_stopper = EarlyStopping(
                patience=early_stop_patience,
                min_delta=early_stop_min_delta,
            )
            swa_start_epoch = args.swa_start_epoch or swa_start_epoch_cfg
            is_final_fold   = fold_idx == (len(splits) - 1)
            swa_model       = AveragedModel(model).to(device) if is_final_fold else None
            swa_scheduler   = SWALR(optimizer, swa_lr=swa_lr) if is_final_fold else None

            best_f1      = 0.0
            stale_epochs = 0
            cp_path      = None
            start_epoch  = 1

            # Resume checkpoint (if applicable)
            if fold_idx == resume_fold_idx and saved_state:
                ckpt, cp_path = load_latest_valid_checkpoint(
                    checkpoints_dir, fold_idx, resume_epoch, device
                )
                if ckpt is not None:
                    
                    # --- PATCH: Strip '_orig_mod.' prefix from compiled model keys ---
                    state_dict = ckpt["model_state"]
                    new_state_dict = {}
                    for k, v in state_dict.items():
                        name = k.replace("_orig_mod.", "")
                        new_state_dict[name] = v
                    
                    # Load the cleaned state_dict
                    model.load_state_dict(new_state_dict, strict=True)
                    # -----------------------------------------------------------------

                    optimizer.load_state_dict(ckpt["optimizer_state"])
                    scheduler.load_state_dict(ckpt["scheduler_state"])
                    if "warmup_scheduler_state" in ckpt:
                        warmup_scheduler.load_state_dict(ckpt["warmup_scheduler_state"])
                    if "scaler_state" in ckpt and amp_enabled:
                        amp_scaler.load_state_dict(ckpt["scaler_state"])
                    best_f1      = float(ckpt.get("best_f1", 0.0))
                    best_fold_f1 = best_f1
                    stale_epochs = int(ckpt.get("stale_epochs", 0))
                    early_stopper.best_f1 = best_f1
                    early_stopper.counter = stale_epochs
                    start_epoch  = min(int(ckpt.get("epoch", 0)) + 1, epochs)
                    print(
                        f"   Loaded {cp_path.name}; resuming at epoch {start_epoch}",
                        flush=True,
                    )
                else:
                    # ... (rest of your else block)
                    start_epoch = 1
                    print(
                        f"   Resume state found for fold {fold_idx + 1} but no "
                        f"checkpoint exists; restarting from epoch 1",
                        flush=True,
                    )

            # Defined here so the post-loop code is valid even when the epoch loop runs zero times
            # (--physics_only).
            epoch = 0
            val_metrics = {}
            train_loss = float("nan")
            if args.physics_only and is_final_fold:
                start_epoch = epochs + 1       # empty epoch range: base training is skipped

            # Compile model for faster execution on modern GPUs
            if hasattr(torch, "compile") and device.type == "cuda":
                try:
                    model = torch.compile(model)
                    print("⚡ PyTorch 2.0 Compiler Engaged! Training speed optimized.", flush=True)
                except Exception as e:
                    print(f"⚠️ Could not compile model (falling back to eager mode): {e}", flush=True)

            pbar_epoch = tqdm(
                range(start_epoch, epochs + 1),
                desc=f"Fold {fold_idx + 1}",
                unit="epoch",
                leave=False,
                disable=not use_tqdm,
            )

            for epoch in pbar_epoch:
                runtime_state["fold_idx"]    = fold_idx
                runtime_state["epoch"]       = epoch
                runtime_state["batch_size"]  = current_batch_size
                runtime_state["best_f1"]     = best_f1
                runtime_state["stale_epochs"] = stale_epochs
                if curriculum_sampler is not None:
                    curriculum_sampler.set_epoch(epoch)
                if args.freeze_spatial_layers > 0 and epoch == 6:
                    for block in model.spatial_blocks:
                        for param in block.parameters():
                            param.requires_grad = True
                    print("Unfroze all spatial layers after epoch 5.", flush=True)

                while True:  # retry loop for CUDA OOM
                    t0 = time.time()
                    print(
                        f"   [Fold {fold_idx + 1}] Starting epoch {epoch}/{epochs} "
                        f"with batch_size={current_batch_size}",
                        flush=True,
                    )
                    try:
                        train_loss = train_epoch(
                            model, train_loader, criterion, optimizer,
                            X_static, edge_index, edge_attr, device,
                            elevation=elevation_tensor,
                            scaler=amp_scaler, amp_enabled=amp_enabled,
                            fold_idx=fold_idx + 1, epoch_idx=epoch,
                            total_epochs=epochs,
                            log_every_batches=args.log_every_batches,
                            progress_callback=record_progress,
                            grad_accum_steps=grad_accum_steps,
                        )
                        if epoch <= warmup_epochs:
                            warmup_scheduler.step()

                        val_metrics = eval_epoch(
                            model, val_loader, criterion,
                            X_static, edge_index, edge_attr, device,
                            elevation=elevation_tensor,
                            amp_enabled=amp_enabled,
                            fold_idx=fold_idx + 1, epoch_idx=epoch,
                            total_epochs=epochs,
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
                            f"reducing batch {current_batch_size} -> {new_bs} and retrying",
                            flush=True,
                        )
                        append_jsonl(runtime_log_path, {
                            "event":          "cuda_oom_retry",
                            "run_id":         run_id,
                            "timestamp":      utc_now_iso(),
                            "fold":           fold_idx + 1,
                            "epoch":          epoch,
                            "old_batch_size": current_batch_size,
                            "new_batch_size": new_bs,
                            "error":          str(exc),
                        })
                        if new_bs < current_batch_size:
                            grad_accum_steps = max(1, grad_accum_steps * 2)
                            print(
                                f"   [Fold {fold_idx + 1}] Increasing grad_accum_steps to {grad_accum_steps} to preserve effective batch size.",
                                flush=True,
                            )
                        current_batch_size          = new_bs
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
                    f"   [Fold {fold_idx + 1}] Epoch {epoch}/{epochs} done "
                    f"in {elapsed:.0f}s | train_loss={train_loss:.4f} | "
                    f"val_loss={val_metrics['loss']:.4f} | "
                    f"f1@0.5={val_metrics['f1_at_0_5']:.4f} | "
                    f"precision={val_metrics['precision']:.4f} | "
                    f"recall={val_metrics['recall']:.4f} | "
                    f"best_f1={val_metrics['best_f1']:.4f} @ thr={val_metrics['best_threshold']:.2f} | "
                    f"pr_auc={val_metrics['auc_pr']:.4f} | "
                    f"roc_auc={val_metrics['roc_auc']:.4f} | "
                    f"brier={val_metrics['brier']:.4f} | "
                    f"csi={val_metrics['csi']:.4f} | "
                    f"far={val_metrics['far']:.4f} | "
                    f"f2={val_metrics['f2']:.4f} | "
                    f"phys_viol={val_metrics['phys_viol']:.4f}",
                    flush=True,
                )
                pbar_epoch.set_postfix({
                    "loss":   f"{train_loss:.4f}",
                    "f1@0.5": f"{val_metrics['f1_at_0_5']:.4f}",
                })
                if args.use_wandb and WANDB_AVAILABLE and wandb_run is not None:
                    wandb.log({
                        "epoch":       epoch,
                        "train_loss":  train_loss,
                        "val_loss":    val_metrics["loss"],
                            "val_f1":      val_metrics["f1_at_0_5"],
                        "val_auc_pr":  val_metrics["auc_pr"],
                        "lr":          optimizer.param_groups[0]["lr"],
                    })

                if is_final_fold and swa_model is not None and swa_scheduler is not None and epoch >= swa_start_epoch:
                    swa_model.update_parameters(model)
                    swa_scheduler.step()
                elif epoch > warmup_epochs:
                    scheduler.step(val_metrics["f1_at_0_5"])

                improved = val_metrics["f1_at_0_5"] > (best_f1 + early_stop_min_delta)
                if improved:
                    best_f1      = val_metrics["f1_at_0_5"]
                    stale_epochs = 0
                else:
                    stale_epochs += 1
                runtime_state["best_f1"]      = best_f1
                runtime_state["stale_epochs"] = stale_epochs

                # Checkpoint on improvement to save disk I/O
                if improved:
                    cp_path = checkpoints_dir / f"fold_{fold_idx + 1:02d}_epoch_{epoch:03d}.pt"
                    atomic_torch_save({
                        "run_id":          run_id,
                        "fold_idx":        fold_idx,
                        "epoch":           epoch,
                        "best_f1":         best_f1,
                        "stale_epochs":    stale_epochs,
                        "model_state":     model.state_dict(),
                        "optimizer_state": optimizer.state_dict(),
                        "scheduler_state": scheduler.state_dict(),
                        "warmup_scheduler_state": warmup_scheduler.state_dict(),
                        "scaler_state":    amp_scaler.state_dict(),
                        "val_metrics":     {k: v for k, v in val_metrics.items()
                                            if k not in ("preds", "labels")},
                        "train_loss":      train_loss,
                    }, cp_path)

                    best_fold_f1 = max(best_fold_f1, val_metrics["f1_at_0_5"])

                state = {
                    "run_id":            run_id,
                    "exp_dir":           str(exp_dir),
                    "status":            "running",
                    "config":            resume_config,
                    "created_at":        saved_state.get("created_at") if saved_state else utc_now_iso(),
                    "updated_at":        utc_now_iso(),
                    "current_fold_idx":  fold_idx,
                    "next_epoch":        min(epoch + 1, epochs),
                    "all_metrics":       all_metrics,
                    "batch_size":        current_batch_size,
                    "best_f1":           best_f1,
                    "stale_epochs":      stale_epochs,
                }
                save_resume_state(resume_state_path, state)
                append_jsonl(runtime_log_path, {
                    "event":           "epoch_checkpoint_saved",
                    "run_id":          run_id,
                    "timestamp":       utc_now_iso(),
                    "fold":            fold_idx + 1,
                    "epoch":           epoch,
                    "train_loss":      train_loss,
                    "val_loss":        val_metrics["loss"],
                    "f1_at_0_5":       val_metrics["f1_at_0_5"],
                    "precision":       val_metrics["precision"],
                    "recall":          val_metrics["recall"],
                    "threshold_search_f1": val_metrics["best_f1"],
                    "best_threshold":  val_metrics["best_threshold"],
                    "elapsed_seconds": elapsed,
                    "checkpoint_path": str(cp_path) if cp_path else None,
                })

                if early_stopper.step(val_metrics["f1_at_0_5"]):
                    print(
                        f"   [Fold {fold_idx + 1}] Early stopping after "
                        f"{stale_epochs} stale epochs; best val_f1={best_f1:.4f}",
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
                        "patience":     early_stop_patience,
                        "message":      f"Early stopping triggered at epoch {epoch}",
                    })
                    break

            # ---------- final-fold post-processing: best base epoch + optional physics stage ----------
            if is_final_fold:
                final_epoch_state = clean_state_dict(model.state_dict())
                if args.physics_only:
                    base_best_state = final_epoch_state      # == the --init_from weights
                    base_best_meta = {"fold": fold_idx + 1, "epoch": None,
                                      "source": str(args.init_from),
                                      "note": "--physics_only: base model = --init_from weights"}
                    print(f"   -> --physics_only: base model = {args.init_from}", flush=True)
                else:
                    # Checkpoints are written only on improvement, so the highest-numbered
                    # checkpoint of this fold IS its best epoch (also correct after a resume).
                    ckpt_best, best_ckpt_path = load_latest_valid_checkpoint(
                        checkpoints_dir, fold_idx, 10 ** 6, "cpu"   # skips truncated/unreadable files
                    )
                    if ckpt_best is not None:
                        if ckpt_best.get("run_id") != run_id:
                            print(f"   WARN checkpoint {best_ckpt_path.name} belongs to run "
                                  f"{ckpt_best.get('run_id')!r}, not {run_id!r}; ignoring it.", flush=True)
                            ckpt_best = None
                    if ckpt_best is not None:
                        base_best_state = clean_state_dict(ckpt_best["model_state"])
                        base_best_meta = {
                            "fold": fold_idx + 1,
                            "epoch": int(ckpt_best.get("epoch", -1)),
                            "val_metrics": {k: float(v) for k, v in ckpt_best.get("val_metrics", {}).items()
                                            if isinstance(v, (int, float))},
                        }
                        _bf1 = base_best_meta["val_metrics"].get("f1_at_0_5", best_fold_f1)
                        print(f"   -> Best base epoch of final fold: epoch {base_best_meta['epoch']} "
                              f"(val f1@0.5={_bf1:.4f}); final epoch was {epoch}.", flush=True)
                    else:
                        base_best_state = final_epoch_state
                        base_best_meta = {"fold": fold_idx + 1, "epoch": None,
                                          "note": "no improved checkpoint recorded; using final epoch"}
                        print("   -> WARNING: no improved checkpoint was recorded in the final fold "
                              "(F1@0.5 never rose above 0); falling back to the final epoch's weights.",
                              flush=True)

                deployed_state = base_best_state
                deploy_info = {"deployed": "base", "base": base_best_meta}

                if physics_enabled and fold_rain_idx is None:
                    print("WARN physics requested but no rainfall column was found; skipping.", flush=True)
                elif physics_enabled:
                    print("\n" + "=" * 50 + "\n  PHYSICS FINE-TUNING (final fold)\n" + "=" * 50, flush=True)
                    load_state_into(model, base_best_state)
                    base_eval = eval_epoch(
                        model, val_loader, criterion, X_static, edge_index, edge_attr, device,
                        elevation=elevation_tensor, amp_enabled=amp_enabled,
                        fold_idx=fold_idx + 1, epoch_idx=0, total_epochs=epochs,
                        log_every_batches=args.log_every_batches,
                    )
                    base_metrics = _metric_summary(base_eval)
                    rec_f1 = base_best_meta.get("val_metrics", {}).get("f1_at_0_5")
                    print(f"   base-best re-evaluated: f1@0.5={base_metrics['f1_at_0_5']:.4f} "
                          f"csi={base_metrics['csi']:.4f} far={base_metrics['far']:.4f} "
                          f"phys_viol={base_metrics['phys_viol']:.4f}"
                          + (f" (checkpoint recorded f1@0.5={rec_f1:.4f})" if rec_f1 is not None else ""),
                          flush=True)
                    if rec_f1 is not None and abs(rec_f1 - base_metrics["f1_at_0_5"]) > 5e-3:
                        print("   WARN re-evaluated base F1 differs from the checkpoint's recorded "
                              "value by > 0.005 -- check that the right weights were loaded.", flush=True)
                    del base_eval

                    results = []
                    _control = (physics_cfg["control"] if physics_cfg["control"] is not None
                                else bool(physics_cfg["sweep"]))
                    for exp_cfg in physics_experiment_grid(
                        physics_cfg["weights"], physics_cfg["sweep"], physics_cfg["experiments"],
                        control=bool(_control),
                    ):
                        print(f"\n  >>> physics experiment '{exp_cfg['name']}' "
                              f"weights (grav, mass, sink) = {exp_cfg['weights']}", flush=True)
                        results.append(run_physics_finetune(
                            model, base_best_state, exp_cfg["name"], exp_cfg["weights"],
                            train_loader, val_loader, X_static, edge_index, edge_attr, device,
                            elevation_tensor, physics_rain_idx, loss_kwargs, physics_cfg,
                            amp_enabled, grad_accum_steps, args.log_every_batches,
                        ))
                    chosen = decide_physics_deployment(
                        base_metrics, results, float(physics_cfg["max_f1_drop"]),
                        bool(physics_cfg["require_phys_viol_not_worse"]),
                    )
                    _ctl = next((r for r in results if r["name"] == CONTROL_NAME), None)
                    if _ctl is not None and _ctl.get("best_metrics"):
                        _cm = _ctl["best_metrics"]
                        print(f"\n   Control (same fine-tune, NO physics): f1@0.5={_cm['f1_at_0_5']:.4f} "
                              f"phys_viol={_cm['phys_viol']:.5f}  <- compare physics runs against THIS, "
                              f"not just against the base model", flush=True)
                    vs_control = None
                    if chosen is not None and _ctl is not None and _ctl.get("best_metrics"):
                        c_pv, p_pv = _ctl["best_metrics"]["phys_viol"], chosen["best_metrics"]["phys_viol"]
                        if not (math.isnan(c_pv) or math.isnan(p_pv)):
                            helps = p_pv <= 0.9 * c_pv          # >= 10% fewer violations than the control
                            vs_control = {"control_phys_viol": c_pv, "physics_phys_viol": p_pv,
                                          "control_f1_at_0_5": _ctl["best_metrics"]["f1_at_0_5"],
                                          "physics_f1_at_0_5": chosen["best_metrics"]["f1_at_0_5"],
                                          "physics_lowers_violations_vs_control": bool(helps)}
                            if not helps:
                                print("   ⚠️  Physics did NOT lower the violation rate by >=10% relative to the "
                                      "zero-physics control, so any gain over the base model may just be the extra "
                                      "fine-tuning epochs. Treat the physics benefit as unproven.", flush=True)
                    if chosen is not None:
                        deployed_state = chosen["best_state"]
                        deploy_info = {"deployed": "physics", "experiment": chosen["name"],
                                       "weights": chosen["weights"], "epoch": chosen["best_epoch"],
                                       "metrics": chosen["best_metrics"], "vs_control": vs_control,
                                       "base": base_best_meta}
                        print(f"\n   ✅ Deploying physics model '{chosen['name']}': "
                              f"f1@0.5 {base_metrics['f1_at_0_5']:.4f} -> {chosen['best_metrics']['f1_at_0_5']:.4f}, "
                              f"phys_viol {base_metrics['phys_viol']:.4f} -> {chosen['best_metrics']['phys_viol']:.4f}",
                              flush=True)
                    else:
                        deploy_info = {"deployed": "base",
                                       "reason": "no physics candidate kept F1 within tolerance "
                                                 "without raising the physics-violation rate",
                                       "base": base_best_meta}
                        print("\n   ℹ️  No physics candidate passed the guard; keeping the base model "
                              "as best_model.pt (all candidates are still saved/reported).", flush=True)
                    (exp_dir / "physics_results.json").write_text(json.dumps({
                        "base_metrics": base_metrics,
                        "guard": {"max_f1_drop": physics_cfg["max_f1_drop"],
                                  "require_phys_viol_not_worse": physics_cfg["require_phys_viol_not_worse"]},
                        "rain_dry_mm": physics_cfg["rain_dry_mm"],
                        "rain_dry_threshold_scaled": physics_cfg["rain_dry_threshold_scaled"],
                        "experiments": [{k: v for k, v in r.items() if k != "best_state"} for r in results],
                        "deployed": deploy_info,
                    }, indent=2, default=str), encoding="utf-8")
                    for r in results:
                        torch.save(r["best_state"], exp_dir / f"physics_{r['name']}.pt")
                    del results
                load_state_into(model, deployed_state)

            val_metrics["fold"]        = fold_idx + 1
            val_metrics["train_years"] = f"{train_years[0]}-{train_years[-1]}"
            val_metrics["val_years"]   = f"{val_years[0]}-{val_years[-1]}"
            val_metrics["selected_f1"] = best_f1
            # Drop raw tensor arrays before persisting to JSON
            all_metrics.append({k: v for k, v in val_metrics.items() if k not in ("preds", "labels")})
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
            if is_final_fold and swa_model is not None and epoch >= swa_start_epoch:
                # Recalibrate BatchNorm running stats for the SWA-averaged weights.
                # torch.optim.swa_utils.update_bn() was removed here because it
                # TypeErrors against this model's 4-argument forward(); this
                # calls the model the normal way in train() mode instead, which
                # updates the same BN running-stat buffers update_bn() would.
                recalibrate_batchnorm(
                    swa_model, train_loader, X_static, edge_index, edge_attr, device
                )
                swa_export_path = exp_dir / "swa_model.pt"
                # Save the wrapped model's plain weights (not the AveragedModel wrapper, whose
                # `module.` prefix + `n_averaged` key can't be loaded like every other checkpoint).
                torch.save(clean_state_dict(swa_model.module.state_dict()), swa_export_path)
                try:  # informational only: SWA weights were previously exported without ever being scored
                    _swa_eval = eval_epoch(
                        swa_model, val_loader, criterion, X_static, edge_index, edge_attr, device,
                        elevation=elevation_tensor, amp_enabled=amp_enabled,
                        fold_idx=fold_idx + 1, epoch_idx=0, total_epochs=epochs,
                        log_every_batches=args.log_every_batches,
                    )
                    swa_eval_metrics = _metric_summary(_swa_eval)
                    print(f"   SWA model (BN recalibrated) val: f1@0.5={swa_eval_metrics['f1_at_0_5']:.4f} "
                          f"csi={swa_eval_metrics['csi']:.4f} phys_viol={swa_eval_metrics['phys_viol']:.4f}",
                          flush=True)
                    del _swa_eval
                except Exception as exc:
                    print(f"   WARN could not evaluate SWA model: {exc}", flush=True)
            saved_state  = load_resume_state(resume_state_path)
            resume_epoch = 1

            # Cleanup fold memory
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
        print("\nExporting artifacts...", flush=True)
        exp_dir.mkdir(parents=True, exist_ok=True)
        weights_dir = REPO_ROOT / "model_training" / "weights" / city
        weights_dir.mkdir(parents=True, exist_ok=True)

        if deployed_state is None:
            raise RuntimeError(
                "Nothing was trained in this invocation (every fold was skipped as already "
                "completed by the resume state). Re-run with --no_resume, or load the existing "
                "checkpoints directly."
            )

        # What gets saved (all with torch.compile's `_orig_mod.` prefix stripped, so every
        # consumer can load with strict=True):
        #   best_model.pt         the DEPLOYED model: best base epoch of the final fold, or the
        #                         physics-tuned model if it passed the guard (see model_selection.json)
        #   base_model.pt         best base epoch of the final fold (pre-physics)
        #   final_epoch_model.pt  weights at the end of base training (may be past the peak)
        #   physics_<name>.pt     each physics candidate (only when the physics stage ran)
        final_version = f"model_v{len(splits)}_{epochs:03d}.pt"
        torch.save(final_epoch_state, exp_dir / "final_epoch_model.pt")
        torch.save(base_best_state, exp_dir / "base_model.pt")
        torch.save(deployed_state, exp_dir / "best_model.pt")
        torch.save(deployed_state, exp_dir / "model.pt")
        torch.save(deployed_state, exp_dir / final_version)
        torch.save(deployed_state, weights_dir / "best_model.pt")
        torch.save(deployed_state, weights_dir / final_version)
        (exp_dir / "latest_model.txt").write_text(final_version, encoding="utf-8")
        (weights_dir / "latest_model.txt").write_text(final_version, encoding="utf-8")
        (exp_dir / "split.json").write_text(json.dumps({
            "train_years": [int(y) for y in splits[-1][0]],
            "val_years": [int(y) for y in splits[-1][1]],
            "test_years": test_years,
            "lead_hours": lead_hours,
            "depth_input": bool(args.depth_input),
            "future_rain": bool(args.future_rain),
            "note": "scaler is fitted on train_years; test_years were never seen in training or selection",
        }, indent=2), encoding="utf-8")
        (exp_dir / "model_selection.json").write_text(json.dumps(
            {**deploy_info, "swa_model_val_metrics": swa_eval_metrics}, indent=2, default=str),
            encoding="utf-8")
        print(f"   -> best_model.pt = {deploy_info.get('deployed')} "
              f"({deploy_info.get('experiment', 'best base epoch ' + str(base_best_meta.get('epoch')))})",
              flush=True)

        if swa_export_path and swa_export_path.exists():
            shutil.copy2(swa_export_path, weights_dir / "swa_model.pt")

        if args.push_s3:
            # Push the validated, selected model. (SWA weights are exported separately above
            # but are not pushed automatically: they were never part of model selection.)
            push_to_s3(exp_dir / "best_model.pt", city, run_id)

        with open(exp_dir / "metrics.json", "w") as f:
            json.dump(all_metrics, f, indent=2, default=str)

        # Save config snapshot (YAML from merged cfg, not raw args)
        with open(exp_dir / "config_snapshot.yaml", "w") as f:
            yaml.dump(cfg, f)
        shutil.copy2(exp_dir / "config_snapshot.yaml", weights_dir / "config_snapshot.yaml")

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
            "batch_size":        current_batch_size if "current_batch_size" in locals() else batch_size,
            "best_f1":           best_fold_f1 if best_fold_f1 != float("-inf") else 0.0,
            "stale_epochs":      0,
        })
        append_jsonl(runtime_log_path, {
            "event":     "run_completed",
            "run_id":    run_id,
            "timestamp": utc_now_iso(),
            "exp_dir":   str(exp_dir),
            "num_folds": len(all_metrics),
        })
        if wandb_run is not None:
            wandb.finish()

        print(f"✅ Training for {model_type} complete. Artifacts in {exp_dir}", flush=True)

    print("\n🎉 All models trained.", flush=True)


if __name__ == "__main__":
    main()