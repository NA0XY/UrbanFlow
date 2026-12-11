# =====================================================================
# Explainable AI: Sanity Checks for Integrated Gradients (UrbanFlow ST-GNN)
# ---------------------------------------------------------------------
# WHY THIS SCRIPT EXISTS
# A saliency-style method can produce a plausible-looking heatmap that
# doesn't actually reflect what the trained model learned. Adebayo et al.
# (2018, "Sanity Checks for Saliency Maps") showed several popular
# gradient methods look essentially unchanged even when a model's
# weights are randomized -- i.e. the "explanation" was really an
# artifact of the input/architecture, not the learned parameters.
# This script runs two checks before trusting the IG heatmap:
#   (1) Baseline sensitivity  -- does the top feature ranking survive
#       swapping the all-zero baseline for a different reference point?
#   (2) Cascading model-parameter randomization -- does the explanation
#       actually degrade as we randomize the model layer-by-layer,
#       output -> input? A faithful explanation should change a lot.
# Neither check "proves" the explanation is correct, but failing them
# is a strong signal that it's not trustworthy.
# =====================================================================
import copy
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pyarrow.parquet as pq
import pyarrow.compute as pc

from model_training.models import UrbanFlowSTGNN
from model_training.train_gnn import load_or_build_static_graph_cache, load_fold_tensors

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🔍 Initializing XAI Sanity-Check Engine on {device}...")

# 1. SETUP & LOAD GOLDEN MODEL
data_root = Path.cwd() / 'local_stage' / 'data'
city = "bengaluru"
exp_dir = data_root / "experiments" / "model_outputs" / "openmeteo"
golden_path = exp_dir / "bengaluru_openmeteo_gat_baseline_gatv2_579007c8" / "best_model.pt"

static_payload = load_or_build_static_graph_cache(data_root, city)
x_static = static_payload["x_static"].to(device)
edge_index = static_payload["edge_index"].to(device)
edge_attr = static_payload["edge_attr"].to(device)

def build_model():
    m = UrbanFlowSTGNN(
        static_dim=x_static.shape[1], dynamic_dim=4,
        hidden_dim=64, seq_len=12, use_gat=True
    ).to(device)
    return m

model = build_model()
state_dict = torch.load(golden_path, map_location=device)
clean_state_dict = {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}
model.load_state_dict(clean_state_dict, strict=True)
model.eval()

# 2. FETCH THE SAME SEVERE VALIDATION EVENT
print("🌩️ Hunting for a severe storm event in the validation data...")
weather_path = data_root / "processed" / city / "weather_high_res" / f"{city}_hourly_weather_nodes.parquet"
ts_table = pq.read_table(weather_path, columns=["timestamp"])
ts_years = sorted(pc.year(ts_table["timestamp"]).unique().to_pylist())

dynamic_tensor, label_tensor, timestamps, dyn_cols = load_fold_tensors(
    data_dir=data_root, city=city, source="openmeteo",
    fold_years=ts_years, train_years=ts_years[:-1]
)

flood_counts = label_tensor.sum(dim=1)
worst_t_idx = int(flood_counts.argmax().item())
seq_len = 12
x_dyn_target = dynamic_tensor[worst_t_idx - seq_len: worst_t_idx].unsqueeze(0).to(device, dtype=torch.float32)
mean_dry_window = dynamic_tensor[:worst_t_idx].mean(dim=0, keepdim=True).unsqueeze(0).to(device, dtype=torch.float32)

with torch.no_grad():
    prob_map = model(x_static, x_dyn_target.permute(0, 2, 1, 3), edge_index, edge_attr)['flood_prob'].squeeze()
target_node_idx = int(prob_map.argmax().item())
print(f"🎯 Target Acquired: Node {target_node_idx} (Predicted Flood Prob: {prob_map[target_node_idx].item()*100:.1f}%)")


def compute_ig(model_to_use, baseline_tensor, steps=20):
    integrated_grads = torch.zeros_like(x_dyn_target)
    with torch.backends.cudnn.flags(enabled=False):
        for i in range(1, steps + 1):
            alpha = i / steps
            interp = (baseline_tensor + alpha * (x_dyn_target - baseline_tensor)).requires_grad_(True)
            preds = model_to_use(x_static, interp.permute(0, 2, 1, 3), edge_index, edge_attr)
            prob = preds['flood_prob'] if isinstance(preds, dict) else preds
            node_prob = prob.squeeze()[target_node_idx]
            model_to_use.zero_grad()
            node_prob.backward()
            integrated_grads += interp.grad
    avg_grads = integrated_grads / steps
    ig_scores = (x_dyn_target - baseline_tensor) * avg_grads
    return ig_scores[0, :, target_node_idx, :].detach().cpu().numpy()  # (seq_len, F)


# 3. CHECK 1 -- BASELINE SENSITIVITY
print("🧪 Check 1/2: Baseline sensitivity (zero vs. mean-dry-window vs. random)...")
zero_baseline = torch.zeros_like(x_dyn_target)
random_baseline = torch.randn_like(x_dyn_target) * 0.1  # small noise around z-score-normalized "typical"

ig_zero = compute_ig(model, zero_baseline)
ig_mean = compute_ig(model, mean_dry_window)
ig_random = compute_ig(model, random_baseline)

feat_zero = ig_zero.sum(axis=0)
feat_mean = ig_mean.sum(axis=0)
feat_random = ig_random.sum(axis=0)

rank_zero = np.argsort(-np.abs(feat_zero))
rank_mean = np.argsort(-np.abs(feat_mean))
rank_random = np.argsort(-np.abs(feat_random))

top_feature_stable = (rank_zero[0] == rank_mean[0] == rank_random[0])
print(f"   Top feature by baseline -> zero: {dyn_cols[rank_zero[0]]}, "
      f"mean-dry: {dyn_cols[rank_mean[0]]}, random: {dyn_cols[rank_random[0]]}")
print(f"   {'✅ Stable' if top_feature_stable else '⚠️  UNSTABLE'} top-feature ranking across baselines.")

# 4. CHECK 2 -- CASCADING MODEL PARAMETER RANDOMIZATION (Adebayo et al. 2018)
print("🧪 Check 2/2: Cascading model-parameter randomization test...")
# Order matters: randomize from OUTPUT toward INPUT, one block at a time,
# and re-measure IG each time. A faithful method's attribution map should
# increasingly diverge from the original as more of the trained model is
# destroyed. Layer order chosen to match the actual forward-pass dependency:
# head_flood is closest to the output; spatial_blocks -> temporal/static_proj
# are progressively further upstream.
randomization_order = [
    ("head_flood", lambda m: m.head_flood),
    ("spatial_blocks", lambda m: m.spatial_blocks),
    ("temporal", lambda m: m.temporal),
    ("static_proj", lambda m: m.static_proj),
]

def reinit_module(module):
    for p in module.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
        else:
            nn.init.zeros_(p)

ig_original = ig_zero  # from Check 1, full-precision zero-baseline IG
original_flat = ig_original.flatten()

cascade_model = build_model()
cascade_model.load_state_dict(clean_state_dict, strict=True)
cascade_model.eval()

cos_similarities = [1.0]  # 100% similar to itself before any randomization
labels = ["Trained\n(original)"]

for name, getter in randomization_order:
    reinit_module(getter(cascade_model))
    ig_cascaded = compute_ig(cascade_model, zero_baseline, steps=20)
    cascaded_flat = ig_cascaded.flatten()
    denom = (np.linalg.norm(original_flat) * np.linalg.norm(cascaded_flat))
    cos_sim = float(np.dot(original_flat, cascaded_flat) / denom) if denom > 1e-12 else 0.0
    cos_similarities.append(cos_sim)
    labels.append(f"+ {name}\nrandomized")
    print(f"   After randomizing '{name}': cosine similarity to original explanation = {cos_sim:.3f}")

passed_sanity_check = cos_similarities[-1] < 0.5  # fully-randomized model should look very different
print(f"   {'✅ PASSED' if passed_sanity_check else '⚠️  FAILED'} — a faithful IG map should look "
      f"substantially different once the whole model is randomized (similarity should trend toward 0).")

# 5. VISUALIZATION
print("🎨 Generating Sanity Check Plots...")
out_dir = data_root / "experiments" / "model_outputs" / "advanced_visualizations"
out_dir.mkdir(parents=True, exist_ok=True)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Plot A: Baseline sensitivity -- feature attribution under 3 baselines
x_pos = np.arange(len(dyn_cols))
width = 0.25
axes[0].bar(x_pos - width, feat_zero, width, label="Zero baseline", edgecolor="black")
axes[0].bar(x_pos, feat_mean, width, label="Mean dry-window baseline", edgecolor="black")
axes[0].bar(x_pos + width, feat_random, width, label="Small random baseline", edgecolor="black")
axes[0].set_xticks(x_pos)
axes[0].set_xticklabels(dyn_cols)
axes[0].axhline(0, color="black", linewidth=1)
axes[0].set_title("Check 1: Feature Attribution Across Baselines", fontsize=13, fontweight="bold")
axes[0].set_ylabel("Net IG Attribution")
axes[0].legend()
axes[0].grid(axis="y", linestyle="--", alpha=0.5)

# Plot B: Cascading randomization -- explanation similarity should collapse
axes[1].plot(range(len(cos_similarities)), cos_similarities, marker="o", markersize=10,
             linewidth=2, color="crimson")
axes[1].axhline(0, color="grey", linestyle=":", linewidth=1)
axes[1].set_xticks(range(len(labels)))
axes[1].set_xticklabels(labels, fontsize=9)
axes[1].set_ylim(-0.2, 1.1)
axes[1].set_title("Check 2: Model Parameter Randomization Test\n(explanation should trend toward 0)",
                   fontsize=13, fontweight="bold")
axes[1].set_ylabel("Cosine similarity to original IG map")
axes[1].grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()
save_path = out_dir / "xai_sanity_checks.png"
plt.savefig(save_path, dpi=300, bbox_inches="tight")
plt.close()

print(f"✨ SUCCESS! Sanity check plots saved to: {save_path.name}")
