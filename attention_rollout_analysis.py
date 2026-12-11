# =====================================================================
# Explainable AI: GATv2 Attention Rollout for UrbanFlow ST-GNN
# ---------------------------------------------------------------------
# WHY THIS SCRIPT EXISTS
# The golden model uses GATv2 specifically because it LEARNS attention
# weights over edges -- but nothing in the current XAI pipeline ever
# looks at them. Attention gives a second, architecture-native view of
# "who mattered," independent of gradients. Neither IG nor attention is
# ground truth on its own (attention weights are known to sometimes
# diverge from gradient-based importance -- Jain & Wallace, 2019), so
# this script's real value is the AGREEMENT check at the end: if IG and
# attention broadly agree on which neighbors mattered for this flood
# event, that's a real trust signal. If they don't, that's worth
# investigating before trusting either explanation.
# =====================================================================
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pyarrow.parquet as pq
import pyarrow.compute as pc
from scipy.stats import spearmanr

from model_training.models import UrbanFlowSTGNN
from model_training.train_gnn import load_or_build_static_graph_cache, load_fold_tensors

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🔍 Initializing Attention XAI Engine on {device}...")

# 1. SETUP & LOAD GOLDEN MODEL
data_root = Path.cwd() / 'local_stage' / 'data'
city = "bengaluru"
exp_dir = data_root / "experiments" / "model_outputs" / "openmeteo"
golden_path = exp_dir / "bengaluru_openmeteo_gat_baseline_gatv2_579007c8" / "best_model.pt"

static_payload = load_or_build_static_graph_cache(data_root, city)
x_static = static_payload["x_static"].to(device)
edge_index = static_payload["edge_index"].to(device)
edge_attr = static_payload["edge_attr"].to(device)

model = UrbanFlowSTGNN(
    static_dim=x_static.shape[1],
    dynamic_dim=4,
    hidden_dim=64,
    seq_len=12,
    use_gat=True
).to(device)

state_dict = torch.load(golden_path, map_location=device)
clean_state_dict = {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}
model.load_state_dict(clean_state_dict, strict=True)
model.eval()

if not model.use_gat if hasattr(model, "use_gat") else False:
    raise RuntimeError("This script requires the GATv2 variant (use_gat=True); GCN has no attention weights.")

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

with torch.no_grad():
    baseline_preds = model(x_static, x_dyn_target.permute(0, 2, 1, 3), edge_index, edge_attr)
    prob_map = baseline_preds['flood_prob'].squeeze()

target_node_idx = int(prob_map.argmax().item())
print(f"🎯 Target Acquired: Node {target_node_idx} (Predicted Flood Prob: {prob_map[target_node_idx].item()*100:.1f}%)")

# 3. MANUALLY REPLAY THE FORWARD PASS UP TO THE SPATIAL BLOCK
# The model's forward() doesn't expose attention weights, so we replicate
# static_proj -> temporal GRU -> fuse, then call the GATv2Conv layers
# directly with return_attention_weights=True. This mirrors exactly what
# UrbanFlowSTGNN.forward() does internally (unbatched N,T,F path).
print("🧠 Extracting GATv2 attention weights (both conv layers)...")
with torch.no_grad():
    N, T, D = x_static.shape[0], seq_len, x_dyn_target.shape[-1]
    x_dyn_unbatched = x_dyn_target[0].permute(1, 0, 2)  # (1,T,N,F) -> (N,T,F)

    static_embed = model.static_proj(x_static)
    temporal_out = model.temporal(x_dyn_unbatched)
    fused = temporal_out + static_embed

    block = model.spatial_blocks[0]
    prepared_edge_attr = block._prepare_edge_attr(edge_attr, edge_index)

    h1, (ei1, alpha1) = block.conv1(fused, edge_index, edge_attr=prepared_edge_attr,
                                     return_attention_weights=True)
    h1n = block.act(block.norm1(h1))
    h2, (ei2, alpha2) = block.conv2(h1n, edge_index, edge_attr=prepared_edge_attr,
                                     return_attention_weights=True)

# alpha1: (E, heads=4), alpha2: (E, heads=1). Average heads for a single score per edge per layer.
alpha1_mean = alpha1.mean(dim=1).cpu().numpy()  # (E,)
alpha2_mean = alpha2.mean(dim=1).squeeze(-1).cpu().numpy() if alpha2.dim() > 1 else alpha2.cpu().numpy()

# ATTENTION ROLLOUT (Abnar & Zuidema, 2020 style): multiply per-edge attention
# across layers to approximate 2-hop importance, since conv1 -> conv2 means a
# node's final representation depends on attention at BOTH hops.
edge_src = ei1[0].cpu().numpy()
edge_dst = ei1[1].cpu().numpy()
num_nodes = x_static.shape[0]

# Build a simple sparse "attention into target" rollout: for each node v that is
# 1-2 hops from target, accumulate alpha1(v->target's neighbors) * alpha2(that neighbor->target)
incoming_to_target_l2 = {}
for e in range(len(edge_dst)):
    if edge_dst[e] == target_node_idx:
        incoming_to_target_l2[edge_src[e]] = incoming_to_target_l2.get(edge_src[e], 0.0) + alpha2_mean[e]

rollout_scores = {}
for e in range(len(edge_dst)):
    mid_node = edge_dst[e]
    if mid_node in incoming_to_target_l2:
        src_node = edge_src[e]
        contribution = alpha1_mean[e] * incoming_to_target_l2[mid_node]
        rollout_scores[src_node] = rollout_scores.get(src_node, 0.0) + contribution

# Direct 1-hop attention into the target (layer 2, since that's the last hop before the head)
direct_attention = {int(edge_src[e]): float(alpha2_mean[e])
                     for e in range(len(edge_dst)) if edge_dst[e] == target_node_idx}

print(f"   Found {len(direct_attention)} direct neighbors and {len(rollout_scores)} "
      f"2-hop-reachable nodes contributing attention to Node {target_node_idx}.")

# 4. CROSS-CHECK AGAINST INTEGRATED GRADIENTS (same event, same target)
# Recomputing a lightweight IG here (fewer steps) purely for the agreement check.
print("🧮 Recomputing a fast Integrated Gradients pass for cross-validation...")
steps = 10
baseline = torch.zeros_like(x_dyn_target)
integrated_grads = torch.zeros_like(x_dyn_target)
with torch.backends.cudnn.flags(enabled=False):
    for i in range(1, steps + 1):
        alpha = i / steps
        interp = (baseline + alpha * (x_dyn_target - baseline)).requires_grad_(True)
        preds = model(x_static, interp.permute(0, 2, 1, 3), edge_index, edge_attr)
        node_prob = preds['flood_prob'].squeeze()[target_node_idx]
        model.zero_grad()
        node_prob.backward()
        integrated_grads += interp.grad
ig_scores = (x_dyn_target - baseline) * (integrated_grads / steps)
per_node_ig = ig_scores[0].sum(dim=(0, 2)).detach().cpu().numpy()

common_nodes = sorted(set(direct_attention.keys()) | set(rollout_scores.keys()))
ig_vals = np.array([per_node_ig[n] for n in common_nodes])
attn_vals = np.array([rollout_scores.get(n, 0.0) for n in common_nodes])

if len(common_nodes) >= 3:
    rho, pval = spearmanr(np.abs(ig_vals), attn_vals)
    print(f"   ℹ️  Spearman rank correlation between |IG attribution| and 2-hop attention "
          f"rollout across {len(common_nodes)} shared neighbors: rho={rho:.3f} (p={pval:.3f})")
    if rho < 0.3:
        print("   ⚠️  Low agreement -- attention and gradients are telling different stories here. "
              "Treat either explanation with caution until this is understood.")
else:
    rho = float("nan")
    print("   ⚠️  Too few shared neighbor nodes to compute a meaningful correlation.")

# 5. VISUALIZATION
print("🎨 Generating Attention Maps...")
out_dir = data_root / "experiments" / "model_outputs" / "advanced_visualizations"
out_dir.mkdir(parents=True, exist_ok=True)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Plot A: Direct (last-hop) attention into the target node
sorted_direct = sorted(direct_attention.items(), key=lambda kv: -kv[1])[:12]
labels_a = [f"Node {n}" for n, _ in sorted_direct]
vals_a = [v for _, v in sorted_direct]
axes[0].barh(labels_a[::-1], vals_a[::-1], color="darkorange", edgecolor="black")
axes[0].set_title(f"Direct GATv2 Attention into Node {target_node_idx}\n(layer-2, heads averaged)",
                   fontsize=13, fontweight="bold")
axes[0].set_xlabel("Attention weight")
axes[0].grid(axis="x", linestyle="--", alpha=0.5)

# Plot B: IG vs Attention agreement scatter
axes[1].scatter(np.abs(ig_vals), attn_vals, color="teal", edgecolors="black", s=60)
for n, x, y in zip(common_nodes, np.abs(ig_vals), attn_vals):
    axes[1].annotate(str(n), (x, y), fontsize=7, xytext=(3, 3), textcoords="offset points")
axes[1].set_xlabel("|Integrated Gradients attribution|")
axes[1].set_ylabel("2-hop attention rollout score")
axes[1].set_title(f"IG vs. Attention Agreement (Spearman ρ={rho:.2f})",
                   fontsize=13, fontweight="bold")
axes[1].grid(linestyle="--", alpha=0.5)

plt.tight_layout()
save_path = out_dir / "attention_rollout_analysis.png"
plt.savefig(save_path, dpi=300, bbox_inches="tight")
plt.close()

print(f"✨ SUCCESS! Attention rollout analysis saved to: {save_path.name}")
