"""
UrbanFlow ST-GNN  –  Standalone Model Evaluation Script
═══════════════════════════════════════════════════════
Loads a trained checkpoint and evaluates it on a set of held-out years,
producing a comprehensive metrics report with per-threshold analysis,
confusion matrix, and optional per-hex spatial breakdown.

Now uses a pre‑fitted calibrator (saved during training) to calibrate
probabilities without data leakage.

Usage
─────
  # Evaluate on 2023-2024 using the exported model.pt
  python -m model_training.evaluate_model \
      --city bengaluru --source openmeteo \
      --eval_years 2023 2024 \
      --model_path experiments/bengaluru/run_abc123/model.pt

  # Evaluate using a full fold checkpoint (includes optimizer state etc.)
  python -m model_training.evaluate_model \
      --city bengaluru --source openmeteo \
      --eval_years 2023 2024 \
      --model_path experiments/bengaluru/checkpoints/fold_03_epoch_012.pt \
      --checkpoint_key model_state

  # Quick validation on a small slice
  python -m model_training.evaluate_model \
      --city bengaluru --source openmeteo \
      --eval_years 2023 \
      --model_path experiments/bengaluru/run_abc123/model.pt \
      --smoke
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib

# ── Project imports ──
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data_pipeline.config_utils import get_data_dir
from model_training.models import UrbanFlowSTGNN, UrbanFlowLoss
from model_training.train_gnn import (
    FloodWindowDataset,
    build_targets,
    cast_prediction_dict,
    get_dynamic_feature_columns,
    load_fold_tensors,
    load_graph,
    load_hex_weather_mapping,
    load_static_features,
    seed_everything,
)


# ═══════════════════════════════════════════════════════════════════════
#  Metrics helpers (unchanged)
# ═══════════════════════════════════════════════════════════════════════

def compute_threshold_metrics(
    all_preds: torch.Tensor,
    all_labels: torch.Tensor,
    threshold: float,
) -> dict:
    """Precision / recall / F1 at a single threshold."""
    pred_cls = (all_preds >= threshold).float()
    tp = ((pred_cls == 1) & (all_labels == 1)).sum().item()
    fp = ((pred_cls == 1) & (all_labels == 0)).sum().item()
    fn = ((pred_cls == 0) & (all_labels == 1)).sum().item()
    tn = ((pred_cls == 0) & (all_labels == 0)).sum().item()

    precision = tp / (tp + fp + 1e-9)
    recall    = tp / (tp + fn + 1e-9)
    f1        = 2 * precision * recall / (precision + recall + 1e-9)
    accuracy  = (tp + tn) / (tp + fp + fn + tn + 1e-9)

    return {
        "threshold": threshold,
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "precision": round(precision, 6),
        "recall":    round(recall, 6),
        "f1":        round(f1, 6),
        "accuracy":  round(accuracy, 6),
    }


def compute_full_metrics(
    all_preds: torch.Tensor,
    all_labels: torch.Tensor,
) -> dict:
    """
    Compute a full suite of classification metrics:
      - F1 / precision / recall at the canonical 0.5 threshold
      - Threshold sweep to find the optimal operating point
      - AUC-PR (threshold-independent, ideal for imbalanced data)
      - AUC-ROC
      - Confusion matrix at 0.5
      - Label distribution stats
    """
    n_total   = int(all_labels.numel())
    n_pos     = int(all_labels.sum().item())
    n_neg     = n_total - n_pos
    imbalance = n_neg / max(n_pos, 1)

    # ── Fixed threshold (0.5) ──
    fixed = compute_threshold_metrics(all_preds, all_labels, 0.5)

    # ── Threshold sweep ──
    thresholds = np.concatenate([
        np.linspace(0.05, 0.50, 10),
        np.linspace(0.50, 0.95, 10),
    ])
    thresholds = sorted(set(np.round(thresholds, 3)))
    sweep = [compute_threshold_metrics(all_preds, all_labels, t) for t in thresholds]

    best_sweep = max(sweep, key=lambda m: m["f1"])

    # ── AUC-PR and AUC-ROC ──
    auc_pr  = float("nan")
    auc_roc = float("nan")
    try:
        from sklearn.metrics import average_precision_score, roc_auc_score
        y_true = all_labels.numpy()
        y_prob = all_preds.numpy()
        if n_pos > 0 and n_neg > 0:
            auc_pr  = float(average_precision_score(y_true, y_prob))
            auc_roc = float(roc_auc_score(y_true, y_prob))
    except ImportError:
        pass

    return {
        "n_samples":       n_total,
        "n_positive":      n_pos,
        "n_negative":      n_neg,
        "imbalance_ratio": round(imbalance, 2),
        "fixed_threshold": fixed,
        "best_threshold":  best_sweep,
        "auc_pr":          round(auc_pr, 6) if np.isfinite(auc_pr) else None,
        "auc_roc":         round(auc_roc, 6) if np.isfinite(auc_roc) else None,
        "threshold_sweep": sweep,
    }


def compute_per_hex_metrics(
    all_preds_2d: torch.Tensor,   # (T_eval, N)
    all_labels_2d: torch.Tensor,  # (T_eval, N)
    hex_ids: list[str],
    threshold: float = 0.5,
) -> pd.DataFrame:
    """
    Per-hex F1 / precision / recall at the given threshold.
    Returns a DataFrame indexed by hex_id.
    """
    pred_cls = (all_preds_2d >= threshold).float()
    tp = ((pred_cls == 1) & (all_labels_2d == 1)).sum(dim=0)  # (N,)
    fp = ((pred_cls == 1) & (all_labels_2d == 0)).sum(dim=0)
    fn = ((pred_cls == 0) & (all_labels_2d == 1)).sum(dim=0)
    tn = ((pred_cls == 0) & (all_labels_2d == 0)).sum(dim=0)

    tp, fp, fn, tn = tp.float(), fp.float(), fn.float(), tn.float()
    precision = tp / (tp + fp + 1e-9)
    recall    = tp / (tp + fn + 1e-9)
    f1        = 2 * precision * recall / (precision + recall + 1e-9)

    return pd.DataFrame({
        "hex_id":    hex_ids,
        "tp":        tp.int().tolist(),
        "fp":        fp.int().tolist(),
        "fn":        fn.int().tolist(),
        "tn":        tn.int().tolist(),
        "precision": precision.tolist(),
        "recall":    recall.tolist(),
        "f1":        f1.tolist(),
        "flood_rate": (tp + fn).float().div(tp + fp + fn + tn + 1e-9).tolist(),
    }).set_index("hex_id")


# ═══════════════════════════════════════════════════════════════════════
#  Model loading (unchanged)
# ═══════════════════════════════════════════════════════════════════════

def load_model_weights(
    model: UrbanFlowSTGNN,
    model_path: Path,
    checkpoint_key: str | None,
    device: torch.device,
) -> UrbanFlowSTGNN:
    """
    Load weights from either:
      - A raw state_dict (exported model.pt)
      - A training checkpoint dict with a 'model_state' key
    """
    ckpt = torch.load(model_path, map_location=device, weights_only=True)

    if isinstance(ckpt, dict) and checkpoint_key and checkpoint_key in ckpt:
        state_dict = ckpt[checkpoint_key]
        extra_info = {
            k: v for k, v in ckpt.items()
            if k not in {checkpoint_key, "optimizer_state", "scheduler_state",
                         "warmup_scheduler_state", "scaler_state"}
        }
        if extra_info:
            print(f"   Checkpoint metadata: {json.dumps(extra_info, default=str, indent=2)}")
    elif isinstance(ckpt, dict) and "model_state" in ckpt:
        state_dict = ckpt["model_state"]
    else:
        # Assume the file IS the state_dict itself
        state_dict = ckpt

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


# ═══════════════════════════════════════════════════════════════════════
#  Evaluation loop (returns raw predictions for calibration)
# ═══════════════════════════════════════════════════════════════════════

@torch.no_grad()
def run_evaluation(
    model: UrbanFlowSTGNN,
    loader: torch.utils.data.DataLoader,
    criterion: UrbanFlowLoss,
    x_static: torch.Tensor,
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor | None,
    device: torch.device,
    elevation: torch.Tensor | None,
    num_hexes: int,
) -> tuple[dict, torch.Tensor, torch.Tensor]:
    """
    Run the full evaluation pass.

    Returns
    -------
    metrics : dict       – aggregate classification metrics
    preds_2d : (T, N)    – predicted flood probabilities per hex per window
    labels_2d : (T, N)   – ground truth labels per hex per window
    """
    model.eval()
    total_loss = 0.0
    all_preds:  list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []

    num_batches = max(len(loader), 1)
    t0 = time.time()

    for batch_idx, (x_dyn, y_flood) in enumerate(loader, start=1):
        x_dyn   = x_dyn.to(device=device, dtype=torch.float32, non_blocking=True)
        y_flood = y_flood.to(device=device, dtype=torch.float32, non_blocking=True)

        preds = model(
            x_static,
            x_dyn.permute(0, 2, 1, 3),   # (B, T, N, D) → (B, N, T, D)
            edge_index,
            edge_attr,
        )
        preds   = cast_prediction_dict(preds)
        targets = build_targets(y_flood)
        loss    = criterion(preds, targets, edge_index=edge_index, elevation=elevation)

        total_loss += loss.item()
        all_preds.append(preds["flood_prob"].clamp(0.0, 1.0).reshape(y_flood.size(0), -1).cpu())
        all_labels.append(y_flood.cpu())

        if batch_idx == 1 or batch_idx % 25 == 0 or batch_idx == num_batches:
            elapsed = time.time() - t0
            avg = total_loss / batch_idx
            print(
                f"   eval batch {batch_idx}/{num_batches}  "
                f"avg_loss={avg:.4f}  elapsed={elapsed:.0f}s",
                flush=True,
            )

    preds_2d  = torch.cat(all_preds, dim=0)    # (T_eval, N)
    labels_2d = torch.cat(all_labels, dim=0)

    flat_preds  = preds_2d.reshape(-1)
    flat_labels = labels_2d.reshape(-1)

    metrics = compute_full_metrics(flat_preds, flat_labels)
    metrics["loss"] = round(total_loss / num_batches, 6)
    metrics["eval_time_seconds"] = round(time.time() - t0, 1)

    return metrics, preds_2d, labels_2d


# ═══════════════════════════════════════════════════════════════════════
#  CLI entry point (modified to load calibrator)
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="UrbanFlow ST-GNN – Standalone Evaluation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--city",       required=True, help="City key (e.g. bengaluru)")
    parser.add_argument("--source",     default="openmeteo", choices=["openmeteo", "imerg"])
    parser.add_argument("--eval_years", type=int, nargs="+", required=True,
                        help="Year(s) to evaluate on (e.g. 2023 2024)")
    parser.add_argument("--train_years", type=int, nargs="+", default=None,
                        help="Year(s) used for training (for scaler fitting). "
                             "Defaults to all years before the earliest eval year.")
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to model.pt or a fold checkpoint .pt file")
    parser.add_argument("--checkpoint_key", type=str, default=None,
                        help="Key inside checkpoint dict holding the state_dict "
                             "(e.g. 'model_state'). Auto-detected if omitted.")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Directory to write results. Defaults to "
                             "experiments/<city>/eval_<timestamp>/")
    parser.add_argument("--seq_len",    type=int, default=6)
    parser.add_argument("--hidden",     type=int, default=128)
    parser.add_argument("--use_gat",    action="store_true")
    parser.add_argument("--hierarchical", action="store_true")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--smoke",      action="store_true",
                        help="Limit to 200 timesteps for quick validation")
    parser.add_argument("--per_hex",    action="store_true",
                        help="Compute and export per-hex spatial metrics")
    parser.add_argument("--seed",       type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)

    # ── Paths ──
    city     = args.city.lower()
    data_dir = get_data_dir()
    device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = (
            Path(__file__).resolve().parent.parent
            / "experiments" / city / f"eval_{ts_tag}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"── UrbanFlow ST-GNN Evaluation ──")
    print(f"   City:        {city}")
    print(f"   Eval years:  {args.eval_years}")
    print(f"   Model:       {args.model_path}")
    print(f"   Device:      {device}")
    print(f"   Output:      {output_dir}")
    print()

    # ── Load static data ──
    print("▶ Loading static features & graph…", flush=True)
    X_static, hex_ids, feat_cols = load_static_features(data_dir, city)
    hex_weather_mapping = load_hex_weather_mapping(data_dir, city, hex_ids)
    edge_index, edge_attr = load_graph(data_dir, city, hex_ids=hex_ids)
    elevation_idx = next(
        (
            idx
            for idx, col in enumerate(feat_cols)
            if col.lower() in {"elevation_m", "elevation"} or "elevation" in col.lower()
        ),
        None,
    )

    X_static   = X_static.to(device)
    edge_index = edge_index.to(device)
    edge_attr  = edge_attr.to(device) if edge_attr is not None else None
    elevation = X_static[:, elevation_idx] if elevation_idx is not None else None

    # ── Resolve train years for scaler fitting ──
    if args.train_years:
        train_years = sorted(args.train_years)
    else:
        # Default: all available years before the eval window
        import pyarrow.parquet as pq
        import pyarrow.compute as pc
        weather_path = (
            data_dir / "processed" / city / "weather_high_res"
            / f"{city}_hourly_weather_nodes.parquet"
        )
        ts_table = pq.read_table(weather_path, columns=["timestamp"])
        all_years = sorted(pc.year(ts_table["timestamp"]).unique().to_pylist())
        del ts_table
        gc.collect()

        min_eval = min(args.eval_years)
        train_years = [y for y in all_years if y < min_eval]
        if not train_years:
            print(
                f"⚠  No years before {min_eval} available for scaler fitting. "
                f"Using eval years themselves (metrics may be slightly optimistic).",
                flush=True,
            )
            train_years = sorted(args.eval_years)

    print(f"   Train years (for scaler): {train_years}")

    # ── Load eval tensors ──
    print("▶ Loading evaluation data…", flush=True)
    fold_years = sorted(set(train_years + args.eval_years))
    dynamic_tensor, label_tensor, timestamps, dyn_cols = load_fold_tensors(
        data_dir, city, args.source, fold_years, train_years,
        hex_ids, hex_weather_mapping,
    )

    if args.smoke:
        timestamps     = timestamps[:200]
        dynamic_tensor = dynamic_tensor[:200]
        label_tensor   = label_tensor[:200]
        print(f"   🔬 Smoke mode: {len(timestamps)} timesteps", flush=True)

    # Filter to eval years only
    ts_arr   = pd.DatetimeIndex(timestamps)
    eval_mask = torch.as_tensor(np.asarray(ts_arr.year.isin(args.eval_years), dtype=bool), dtype=torch.bool)
    eval_dynamic = dynamic_tensor[eval_mask]
    eval_labels  = label_tensor[eval_mask]
    eval_ts      = [t for t, m in zip(timestamps, eval_mask.tolist()) if m]

    print(
        f"   Eval window: {len(eval_ts)} timesteps, "
        f"{int(eval_labels.sum().item())} flood labels",
        flush=True,
    )

    del dynamic_tensor, label_tensor
    gc.collect()

    # ── Build evaluation dataset (no downsampling – keep all windows) ──
    eval_ds = FloodWindowDataset(
        eval_dynamic, eval_labels,
        seq_len=args.seq_len, dyn_cols=dyn_cols,
        keep_dry_ratio=1.0,   # keep ALL windows for unbiased evaluation
    )

    if len(eval_ds) == 0:
        print("⚠  No valid evaluation windows; exiting.", flush=True)
        sys.exit(1)

    eval_loader = torch.utils.data.DataLoader(
        eval_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    print(f"   Eval windows: {len(eval_ds):,}  |  Batches: {len(eval_loader):,}")

    # ── Instantiate model ──
    print("▶ Loading model…", flush=True)
    model = UrbanFlowSTGNN(
        static_dim=X_static.shape[1],
        dynamic_dim=len(dyn_cols),
        hidden_dim=args.hidden,
        seq_len=args.seq_len,
        use_gat=args.use_gat,
        hierarchical=args.hierarchical,
    )
    model = load_model_weights(model, Path(args.model_path), args.checkpoint_key, device)

    param_count = sum(p.numel() for p in model.parameters())
    print(f"   Model parameters: {param_count:,}")

    # ── Loss (for comparable loss values – same config as training) ──
    criterion = UrbanFlowLoss(
        pos_weight=20.0,  # default; exact value doesn't affect metrics
        w_mse=0.0, w_risk=0.0, w_graph=0.05,
    ).to(device)

    # ── Run evaluation ──
    print("\n▶ Running evaluation…", flush=True)
    metrics, preds_2d, labels_2d = run_evaluation(
        model, eval_loader, criterion,
        X_static, edge_index, edge_attr, device,
        elevation,
        num_hexes=len(hex_ids),
    )

    # ── Load pre‑fitted calibrator (if available) and apply without refit ──
    calibrator_path = Path(args.model_path).parent / "calibrator.pkl"
    flat_preds_np = preds_2d.reshape(-1).numpy()
    flat_labels_np = labels_2d.reshape(-1).numpy()

    if calibrator_path.exists():
        try:
            calibrator = joblib.load(calibrator_path)
            calibrated_preds = calibrator.transform(flat_preds_np)
            metrics["calibrated_brier"] = float(np.mean((calibrated_preds - flat_labels_np) ** 2))
            # Also compute calibrated metrics if needed
            calibrated_metrics = compute_full_metrics(
                torch.from_numpy(calibrated_preds).float(),
                torch.from_numpy(flat_labels_np).float(),
            )
            # Store calibrated threshold metrics separately
            metrics["calibrated"] = {
                "fixed_threshold": calibrated_metrics["fixed_threshold"],
                "best_threshold":  calibrated_metrics["best_threshold"],
                "auc_pr":          calibrated_metrics["auc_pr"],
                "auc_roc":         calibrated_metrics["auc_roc"],
                "brier_score":     metrics["calibrated_brier"],
            }
            print(f"   ✔ Calibrator loaded and applied from {calibrator_path}")
            # Optionally, use calibrated probabilities for subsequent metrics
            # but we keep raw for consistency.
        except Exception as e:
            print(f"   ⚠  Failed to load calibrator: {e}. Using raw probabilities.")
            metrics["calibration_warning"] = str(e)
    else:
        print("   ℹ  No calibrator found – using raw probabilities.")
        # We can still compute Brier score on raw
        metrics["brier_score_raw"] = float(np.mean((flat_preds_np - flat_labels_np) ** 2))

    # ── Print summary ──
    ft = metrics["fixed_threshold"]
    bt = metrics["best_threshold"]
    print("\n" + "=" * 60)
    print("  EVALUATION RESULTS")
    print("=" * 60)
    print(f"  Eval years:        {args.eval_years}")
    print(f"  Samples:           {metrics['n_samples']:,}")
    print(f"  Positive labels:   {metrics['n_positive']:,}")
    print(f"  Imbalance ratio:   {metrics['imbalance_ratio']:.1f}:1")
    print(f"  Loss:              {metrics['loss']:.4f}")
    print()
    print(f"  ── At threshold 0.50 ──")
    print(f"  Precision:   {ft['precision']:.4f}")
    print(f"  Recall:      {ft['recall']:.4f}")
    print(f"  F1:          {ft['f1']:.4f}")
    print(f"  Accuracy:    {ft['accuracy']:.4f}")
    print()
    print(f"  ── Best threshold ({bt['threshold']:.2f}) ──")
    print(f"  Precision:   {bt['precision']:.4f}")
    print(f"  Recall:      {bt['recall']:.4f}")
    print(f"  F1:          {bt['f1']:.4f}")
    print()
    print(f"  AUC-PR:      {metrics['auc_pr']}")
    print(f"  AUC-ROC:     {metrics['auc_roc']}")
    if "calibrated" in metrics:
        print(f"  Calibrated Brier: {metrics['calibrated']['brier_score']:.6f}")
    else:
        print(f"  Raw Brier:   {metrics.get('brier_score_raw', 'N/A')}")
    print(f"  Eval time:   {metrics['eval_time_seconds']}s")
    print("=" * 60)

    # ── Save results ──
    results = {
        "timestamp":   datetime.now(timezone.utc).isoformat(),
        "city":        city,
        "eval_years":  args.eval_years,
        "train_years": train_years,
        "model_path":  str(args.model_path),
        "device":      str(device),
        "seq_len":     args.seq_len,
        "hidden":      args.hidden,
        "use_gat":     args.use_gat,
        "num_hexes":   len(hex_ids),
        "num_params":  param_count,
        "smoke":       args.smoke,
        "metrics":     metrics,
    }

    metrics_path = output_dir / "eval_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n✓ Metrics saved to: {metrics_path}")

    # ── Optional: per-hex spatial analysis ──
    if args.per_hex:
        print("▶ Computing per-hex spatial metrics…", flush=True)
        # Use the best threshold from the raw metrics, or 0.5
        thr = bt["threshold"] if bt else 0.5
        hex_df = compute_per_hex_metrics(
            preds_2d, labels_2d, hex_ids,
            threshold=thr,
        )
        hex_path = output_dir / "eval_per_hex.parquet"
        hex_df.to_parquet(hex_path)
        print(f"✓ Per-hex metrics saved to: {hex_path}")

        # Also save a CSV summary of worst-performing hexes
        worst = hex_df.nlargest(50, "fn").reset_index()
        worst_path = output_dir / "eval_worst_hexes.csv"
        worst.to_csv(worst_path, index=False)
        print(f"✓ Top 50 worst-performing hexes: {worst_path}")

    # ── Save raw predictions for downstream analysis ──
    pred_path = output_dir / "eval_predictions.pt"
    torch.save({
        "preds":  preds_2d,
        "labels": labels_2d,
        "hex_ids": hex_ids,
    }, pred_path)
    print(f"✓ Raw predictions saved to: {pred_path}")

    print("\n✅ Evaluation complete.")


if __name__ == "__main__":
    main()