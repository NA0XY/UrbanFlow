# =====================================================================
# Model Evaluation: Full Validation Performance Report for UrbanFlow ST-GNN
# ---------------------------------------------------------------------
# WHY THIS SCRIPT EXISTS
# The IG/attention/sanity-check scripts all explain ONE prediction on
# ONE event. None of them tell you whether the model is actually any
# good. train_gnn.py's eval_epoch() already computes roc_auc, auc_pr,
# brier, csi, far, f2, best_f1 -- but nothing in advanced_visualizations/
# ever plots them (the zip only has a radar chart, a per-epoch F1 curve,
# a PR trajectory over epochs, and a loss/AUC-PR overfitting chart -- no
# ROC curve, no PR curve, no calibration curve, no CSI/FAR-vs-threshold
# sweep, no confusion matrix). This script reruns the golden model over
# the FULL held-out year (keep_dry_ratio=1.0, matching how the training
# script itself defines an unbiased validation set) and produces the
# standard verification plots so the "why is it 91% confident" story
# from the XAI scripts can be read alongside "and here is how much to
# trust that number in general."
# =====================================================================
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pyarrow.parquet as pq
import pyarrow.compute as pc
from sklearn.metrics import roc_curve, roc_auc_score, precision_recall_curve, average_precision_score, brier_score_loss
from sklearn.calibration import calibration_curve

from model_training.models import UrbanFlowSTGNN
from model_training.train_gnn import load_or_build_static_graph_cache, load_fold_tensors, FloodWindowDataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🔍 Initializing Validation Performance Engine on {device}...")

# 1. SETUP & LOAD GOLDEN MODEL
data_root = Path.cwd() / 'local_stage' / 'data'
city = "bengaluru"
exp_dir = data_root / "experiments" / "model_outputs" / "openmeteo"
golden_path = exp_dir / "bengaluru_openmeteo_gat_baseline_gatv2_579007c8" / "best_model.pt"

static_payload = load_or_build_static_graph_cache(data_root, city)
x_static = static_payload["x_static"].to(device)
edge_index = static_payload["edge_index"].to(device)
edge_attr = static_payload["edge_attr"].to(device)

# Elevation column, if present, lets us also report physics-violation rate here
elevation = None
if "feature_cols" in static_payload and "elevation" in static_payload["feature_cols"]:
    elevation_idx = static_payload["feature_cols"].index("elevation")
    elevation = static_payload["x_static"][:, elevation_idx].to(device)

model = UrbanFlowSTGNN(
    static_dim=x_static.shape[1], dynamic_dim=4,
    hidden_dim=64, seq_len=12, use_gat=True
).to(device)
state_dict = torch.load(golden_path, map_location=device)
clean_state_dict = {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}
model.load_state_dict(clean_state_dict, strict=True)
model.eval()

# 2. LOAD THE FULL HELD-OUT YEAR, UNBIASED (keep_dry_ratio=1.0)
print("📊 Loading the full held-out validation year (no downsampling)...")
weather_path = data_root / "processed" / city / "weather_high_res" / f"{city}_hourly_weather_nodes.parquet"
ts_table = pq.read_table(weather_path, columns=["timestamp"])
ts_years = sorted(pc.year(ts_table["timestamp"]).unique().to_pylist())

dynamic_tensor, label_tensor, timestamps, dyn_cols = load_fold_tensors(
    data_dir=data_root, city=city, source="openmeteo",
    fold_years=ts_years, train_years=ts_years[:-1]
)

seq_len = 12
val_ds = FloodWindowDataset(dynamic_tensor, label_tensor, seq_len=seq_len,
                             dyn_cols=dyn_cols, keep_dry_ratio=1.0, augment=False)
val_loader = torch.utils.data.DataLoader(val_ds, batch_size=8, shuffle=False)
print(f"   Validation windows (unbiased, full year): {len(val_ds):,}")

# 3. RUN INFERENCE OVER THE FULL VALIDATION SET
print("🧮 Running inference over the full held-out year...")
all_preds, all_labels = [], []
with torch.no_grad():
    for batch_idx, (x_dyn, y_flood) in enumerate(val_loader, start=1):
        x_dyn = x_dyn.to(device, dtype=torch.float32)
        y_flood = y_flood.to(device, dtype=torch.float32)
        preds = model(x_static, x_dyn.permute(0, 2, 1, 3), edge_index, edge_attr)
        prob = preds['flood_prob'] if isinstance(preds, dict) else preds
        all_preds.append(prob.clamp(0.0, 1.0).reshape(-1).cpu())
        all_labels.append(y_flood.reshape(-1).cpu())
        if batch_idx % 25 == 0:
            print(f"   ...batch {batch_idx}/{len(val_loader)}")

all_preds = torch.cat(all_preds).numpy()
all_labels = torch.cat(all_labels).numpy()
base_rate = all_labels.mean()
print(f"   Total predictions: {len(all_preds):,} | Positive (flood) rate: {base_rate*100:.3f}%")

# 4. STANDARD SKILL METRICS
roc_auc = roc_auc_score(all_labels, all_preds)
pr_auc = average_precision_score(all_labels, all_preds)
brier = brier_score_loss(all_labels, all_preds)
fpr, tpr, roc_thr = roc_curve(all_labels, all_preds)
precision_curve, recall_curve, pr_thr = precision_recall_curve(all_labels, all_preds)

print(f"   ROC-AUC: {roc_auc:.4f} | PR-AUC: {pr_auc:.4f} (base rate: {base_rate:.4f}, "
      f"lift over base rate at PR-AUC: {pr_auc/base_rate:.1f}x) | Brier: {brier:.4f}")

# 5. CSI / FAR / POD SWEEP (World Meteorological Organization-style verification,
# the metric family most flood-forecast papers actually report, vs. plain AUC/F1)
thresholds = np.linspace(0.05, 0.95, 37)
csi_list, far_list, pod_list, f1_list = [], [], [], []
for thr in thresholds:
    pred_cls = (all_preds >= thr).astype(np.float32)
    tp = float(((pred_cls == 1) & (all_labels == 1)).sum())
    fp = float(((pred_cls == 1) & (all_labels == 0)).sum())
    fn = float(((pred_cls == 0) & (all_labels == 1)).sum())
    csi_list.append(tp / (tp + fp + fn + 1e-9))
    far_list.append(fp / (tp + fp + 1e-9))
    pod_list.append(tp / (tp + fn + 1e-9))
    prec = tp / (tp + fp + 1e-9)
    rec = tp / (tp + fn + 1e-9)
    f1_list.append(2 * prec * rec / (prec + rec + 1e-9))

best_csi_idx = int(np.argmax(csi_list))
best_f1_idx = int(np.argmax(f1_list))
print(f"   Best-CSI threshold: {thresholds[best_csi_idx]:.2f} (CSI={csi_list[best_csi_idx]:.4f}, "
      f"POD={pod_list[best_csi_idx]:.4f}, FAR={far_list[best_csi_idx]:.4f})")
print(f"   Best-F1 threshold:  {thresholds[best_f1_idx]:.2f} (F1={f1_list[best_f1_idx]:.4f})")

# Fixed-threshold (0.5) confusion matrix -- what training actually used for early stopping
pred_05 = (all_preds >= 0.5).astype(np.float32)
tp05 = int(((pred_05 == 1) & (all_labels == 1)).sum())
fp05 = int(((pred_05 == 1) & (all_labels == 0)).sum())
fn05 = int(((pred_05 == 0) & (all_labels == 1)).sum())
tn05 = int(((pred_05 == 0) & (all_labels == 0)).sum())

# Best-F1-threshold confusion matrix -- what the radar chart's "Best F1" axis implies,
# but note: this threshold was chosen on this SAME validation set, so it is optimistic.
best_thr = thresholds[best_f1_idx]
pred_best = (all_preds >= best_thr).astype(np.float32)
tp_b = int(((pred_best == 1) & (all_labels == 1)).sum())
fp_b = int(((pred_best == 1) & (all_labels == 0)).sum())
fn_b = int(((pred_best == 0) & (all_labels == 1)).sum())
tn_b = int(((pred_best == 0) & (all_labels == 0)).sum())

# 6. CALIBRATION
frac_pos, mean_pred = calibration_curve(all_labels, all_preds, n_bins=15, strategy="quantile")

# 7. OPTIONAL: PHYSICS VIOLATION OVER THE FULL VALIDATION SET (not just one event)
phys_viol = None
if elevation is not None:
    src, dst = edge_index[0], edge_index[1]
    valid_flow = elevation[src] > elevation[dst]
    src_v, dst_v = src[valid_flow], dst[valid_flow]
    if len(src_v) > 0:
        num_nodes = x_static.shape[0]
        preds_2d = torch.from_numpy(all_preds).reshape(-1, num_nodes)
        violations = preds_2d[:, src_v.cpu()] > (preds_2d[:, dst_v.cpu()] + 0.1)
        phys_viol = violations.float().mean().item()
        print(f"   Physics violation rate (full val year): {phys_viol*100:.2f}% of valid downhill edges")

# 8. VISUALIZATION
print("🎨 Generating Validation Performance Report...")
out_dir = data_root / "experiments" / "model_outputs" / "advanced_visualizations"
out_dir.mkdir(parents=True, exist_ok=True)

fig, axes = plt.subplots(2, 3, figsize=(20, 12))

# ROC curve
axes[0, 0].plot(fpr, tpr, color="darkorange", linewidth=2, label=f"ROC (AUC={roc_auc:.3f})")
axes[0, 0].plot([0, 1], [0, 1], color="grey", linestyle="--", linewidth=1, label="No skill")
axes[0, 0].set_xlabel("False Positive Rate")
axes[0, 0].set_ylabel("True Positive Rate")
axes[0, 0].set_title("ROC Curve", fontsize=12, fontweight="bold")
axes[0, 0].legend()
axes[0, 0].grid(linestyle="--", alpha=0.5)

# PR curve
axes[0, 1].plot(recall_curve, precision_curve, color="teal", linewidth=2, label=f"PR (AUC={pr_auc:.3f})")
axes[0, 1].axhline(base_rate, color="grey", linestyle="--", linewidth=1, label=f"No skill ({base_rate:.4f})")
axes[0, 1].set_xlabel("Recall")
axes[0, 1].set_ylabel("Precision")
axes[0, 1].set_title("Precision-Recall Curve", fontsize=12, fontweight="bold")
axes[0, 1].legend()
axes[0, 1].grid(linestyle="--", alpha=0.5)

# Calibration curve
axes[0, 2].plot(mean_pred, frac_pos, marker="o", color="purple", linewidth=2, label="Model")
axes[0, 2].plot([0, 1], [0, 1], color="grey", linestyle="--", linewidth=1, label="Perfectly calibrated")
axes[0, 2].set_xlabel("Mean predicted probability (per bin)")
axes[0, 2].set_ylabel("Observed flood frequency (per bin)")
axes[0, 2].set_title(f"Calibration Curve (Brier={brier:.4f})", fontsize=12, fontweight="bold")
axes[0, 2].legend()
axes[0, 2].grid(linestyle="--", alpha=0.5)

# CSI/POD/FAR vs threshold
axes[1, 0].plot(thresholds, csi_list, label="CSI", linewidth=2)
axes[1, 0].plot(thresholds, pod_list, label="POD (Recall)", linewidth=2)
axes[1, 0].plot(thresholds, far_list, label="FAR", linewidth=2)
axes[1, 0].axvline(0.5, color="grey", linestyle=":", label="Training's fixed 0.5 threshold")
axes[1, 0].axvline(thresholds[best_csi_idx], color="green", linestyle=":", label="Best-CSI threshold")
axes[1, 0].set_xlabel("Decision threshold")
axes[1, 0].set_ylabel("Score")
axes[1, 0].set_title("Operational Verification Metrics vs. Threshold\n(WMO-style: CSI/POD/FAR)",
                      fontsize=12, fontweight="bold")
axes[1, 0].legend(fontsize=8)
axes[1, 0].grid(linestyle="--", alpha=0.5)

# Confusion matrix @ 0.5 (what the model was actually early-stopped on)
cm05 = np.array([[tn05, fp05], [fn05, tp05]])
im1 = axes[1, 1].imshow(cm05, cmap="Blues")
for i in range(2):
    for j in range(2):
        axes[1, 1].text(j, i, f"{cm05[i, j]:,}", ha="center", va="center",
                         color="white" if cm05[i, j] > cm05.max() / 2 else "black", fontsize=13)
axes[1, 1].set_xticks([0, 1]); axes[1, 1].set_xticklabels(["No Flood", "Flood"])
axes[1, 1].set_yticks([0, 1]); axes[1, 1].set_yticklabels(["No Flood", "Flood"])
axes[1, 1].set_xlabel("Predicted"); axes[1, 1].set_ylabel("Actual")
axes[1, 1].set_title("Confusion Matrix @ Fixed 0.5 Threshold\n(honest, matches early-stopping metric)",
                      fontsize=12, fontweight="bold")

# Confusion matrix @ best-F1 threshold (optimistic -- chosen on this same val set)
cm_best = np.array([[tn_b, fp_b], [fn_b, tp_b]])
im2 = axes[1, 2].imshow(cm_best, cmap="Oranges")
for i in range(2):
    for j in range(2):
        axes[1, 2].text(j, i, f"{cm_best[i, j]:,}", ha="center", va="center",
                         color="white" if cm_best[i, j] > cm_best.max() / 2 else "black", fontsize=13)
axes[1, 2].set_xticks([0, 1]); axes[1, 2].set_xticklabels(["No Flood", "Flood"])
axes[1, 2].set_yticks([0, 1]); axes[1, 2].set_yticklabels(["No Flood", "Flood"])
axes[1, 2].set_xlabel("Predicted"); axes[1, 2].set_ylabel("Actual")
axes[1, 2].set_title(f"Confusion Matrix @ Best-F1 Threshold ({best_thr:.2f})\n"
                      f"(optimistic: threshold tuned on this same val set)",
                      fontsize=12, fontweight="bold")

plt.suptitle(f"UrbanFlow ST-GNN (GATv2) — Validation-Year Performance Report "
             f"(N={len(all_preds):,}, base rate={base_rate*100:.2f}%)",
             fontsize=15, fontweight="bold", y=1.02)
plt.tight_layout()
save_path = out_dir / "validation_performance_report.png"
plt.savefig(save_path, dpi=300, bbox_inches="tight")
plt.close()

print(f"✨ SUCCESS! Validation performance report saved to: {save_path.name}")
