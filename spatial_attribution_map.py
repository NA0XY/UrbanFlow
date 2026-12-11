# =====================================================================
# Explainable AI: Spatial Integrated Gradients Map for UrbanFlow ST-GNN
# ---------------------------------------------------------------------
# WHY THIS SCRIPT EXISTS
# The original integrated_gradients_analysis.py computes IG over the
# FULL input tensor (all N nodes x seq_len x features) because the GNN
# needs every node's weather history to do message passing correctly.
# But it then keeps only ig_scores[:, :, target_node_idx, :] -- the
# node's own diagonal term -- and throws away every other node's
# attribution. For a graph model, that discarded part is exactly the
# thing a GNN uniquely offers over a per-node time-series model: which
# UPSTREAM/NEIGHBORING nodes' weather history pushed this node's flood
# probability up. This script keeps the full tensor and maps it.
# =====================================================================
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
print(f"🔍 Initializing Spatial XAI Engine on {device}...")

# 1. SETUP & LOAD GOLDEN MODEL
data_root = Path.cwd() / 'local_stage' / 'data'
city = "bengaluru"
exp_dir = data_root / "experiments" / "model_outputs" / "openmeteo"
golden_path = exp_dir / "bengaluru_openmeteo_gat_baseline_gatv2_579007c8" / "best_model.pt"

static_payload = load_or_build_static_graph_cache(data_root, city)
x_static = static_payload["x_static"].to(device)
edge_index = static_payload["edge_index"].to(device)
edge_attr = static_payload["edge_attr"].to(device)
hex_ids = static_payload["hex_ids"]  # needed to label real nodes, not just indices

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

# 2. FETCH THE SAME SEVERE VALIDATION EVENT AS THE ORIGINAL SCRIPT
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
    prob_map = baseline_preds['flood_prob'] if isinstance(baseline_preds, dict) else baseline_preds
    prob_map = prob_map.squeeze()

target_node_idx = int(prob_map.argmax().item())
print(f"🎯 Target Acquired: Node {target_node_idx} (Predicted Flood Prob: {prob_map[target_node_idx].item()*100:.1f}%)")

# 3. COMPUTE FULL-GRAPH INTEGRATED GRADIENTS (keep every node's attribution)
print("🧮 Computing full-graph Integrated Gradients (20 Steps)...")
steps = 20
baseline = torch.zeros_like(x_dyn_target)
integrated_grads = torch.zeros_like(x_dyn_target)

with torch.backends.cudnn.flags(enabled=False):
    for i in range(1, steps + 1):
        alpha = i / steps
        interpolated_input = baseline + alpha * (x_dyn_target - baseline)
        interpolated_input.requires_grad_(True)

        preds = model(x_static, interpolated_input.permute(0, 2, 1, 3), edge_index, edge_attr)
        prob = preds['flood_prob'] if isinstance(preds, dict) else preds
        node_prob = prob.squeeze()[target_node_idx]

        model.zero_grad()
        node_prob.backward()
        integrated_grads += interpolated_input.grad

avg_grads = integrated_grads / steps
ig_scores = (x_dyn_target - baseline) * avg_grads  # (1, seq_len, N, F) -- FULL tensor, nothing discarded

# 4. COMPLETENESS SANITY CHECK (cheap, do it inline rather than skip it)
# IG's core axiom: sum(attributions) should approximate f(x) - f(baseline).
with torch.no_grad():
    f_x = prob_map[target_node_idx].item()
    base_out = model(x_static, baseline.permute(0, 2, 1, 3), edge_index, edge_attr)
    f_base = (base_out['flood_prob'] if isinstance(base_out, dict) else base_out).squeeze()[target_node_idx].item()
ig_sum = ig_scores.sum().item()
completeness_gap = abs(ig_sum - (f_x - f_base))
print(f"   Completeness check: sum(IG)={ig_sum:.4f} vs f(x)-f(baseline)={f_x - f_base:.4f} "
      f"(gap={completeness_gap:.4f}, {steps} Riemann steps -- gap should shrink as steps increases)")

# 5. COLLAPSE TO PER-NODE ATTRIBUTION (sum over time and feature dims)
per_node_attr = ig_scores[0].sum(dim=(0, 2)).detach().cpu().numpy()  # (N,)
target_self_attr = per_node_attr[target_node_idx]
neighbor_attr = per_node_attr.copy()
neighbor_attr[target_node_idx] = 0.0  # isolate "external" influence for ranking

# Graph distance (in hops) from target node, for context on the bar chart
edge_index_np = edge_index.cpu().numpy()
num_nodes = x_static.shape[0]
adj = {i: set() for i in range(num_nodes)}
for s, d in zip(edge_index_np[0], edge_index_np[1]):
    adj[int(s)].add(int(d))
    adj[int(d)].add(int(s))  # treat as undirected for hop-distance purposes only

def bfs_hops(start, max_hop=4):
    hops = {start: 0}
    frontier = [start]
    for h in range(1, max_hop + 1):
        nxt = []
        for n in frontier:
            for nb in adj[n]:
                if nb not in hops:
                    hops[nb] = h
                    nxt.append(nb)
        frontier = nxt
        if not frontier:
            break
    return hops

hop_dist = bfs_hops(target_node_idx)

top_k = 12
top_idx = np.argsort(-np.abs(neighbor_attr))[:top_k]

# 6. VISUALIZATION
print("🎨 Generating Spatial Attribution Maps...")
out_dir = data_root / "experiments" / "model_outputs" / "advanced_visualizations"
out_dir.mkdir(parents=True, exist_ok=True)

try:
    import networkx as nx
    G = nx.Graph()
    G.add_nodes_from(range(num_nodes))
    G.add_edges_from(zip(edge_index_np[0], edge_index_np[1]))
    # Restrict layout to the target's local neighborhood so the plot is legible
    local_nodes = set([target_node_idx])
    for n in top_idx:
        local_nodes.add(int(n))
    local_nodes.update(adj[target_node_idx])
    G_local = G.subgraph(local_nodes)
    pos = nx.spring_layout(G_local, seed=42, k=0.6)
    has_layout = True
except ImportError:
    print("   ⚠️ networkx not available -- falling back to a manual circular layout.")
    local_nodes = set([target_node_idx]) | set(int(n) for n in top_idx) | adj[target_node_idx]
    angles = np.linspace(0, 2 * np.pi, len(local_nodes), endpoint=False)
    pos = {n: (np.cos(a), np.sin(a)) for n, a in zip(local_nodes, angles)}
    pos[target_node_idx] = (0.0, 0.0)
    G_local = None
    has_layout = True

fig, axes = plt.subplots(1, 2, figsize=(18, 7))

# Plot A: Local subgraph colored by attribution
vmax = np.max(np.abs(per_node_attr[list(local_nodes)])) if local_nodes else 1e-9
vmax = vmax if vmax > 0 else 1e-9

if G_local is not None:
    for s, d in G_local.edges():
        x_vals = [pos[s][0], pos[d][0]]
        y_vals = [pos[s][1], pos[d][1]]
        axes[0].plot(x_vals, y_vals, color="grey", linewidth=0.8, zorder=1, alpha=0.6)

node_list = list(local_nodes)
xs = [pos[n][0] for n in node_list]
ys = [pos[n][1] for n in node_list]
colors = [per_node_attr[n] for n in node_list]
sizes = [900 if n == target_node_idx else 250 for n in node_list]
sc = axes[0].scatter(xs, ys, c=colors, cmap="coolwarm", vmin=-vmax, vmax=vmax,
                      s=sizes, edgecolors="black", linewidths=1.2, zorder=2)
for n in node_list:
    label = f"{n}\n(target)" if n == target_node_idx else f"{n}\nh={hop_dist.get(n, '?')}"
    axes[0].annotate(label, pos[n], fontsize=7, ha="center", va="center", zorder=3)

fig.colorbar(sc, ax=axes[0], fraction=0.046, pad=0.04, label="IG attribution to target's flood_prob")
axes[0].set_title(f"Spatial Attribution: Who Influenced Node {target_node_idx}'s Flood Prediction?",
                   fontsize=13, fontweight='bold', pad=10)
axes[0].axis("off")

# Plot B: Top contributing OTHER nodes, with hop distance annotated
top_labels = [f"Node {n}\n(h={hop_dist.get(int(n), '>4')})" for n in top_idx]
top_vals = [neighbor_attr[n] for n in top_idx]
bar_colors = ['crimson' if v > 0 else 'royalblue' for v in top_vals]
axes[1].barh(top_labels[::-1], top_vals[::-1], color=bar_colors[::-1], edgecolor='black')
axes[1].axvline(0, color='black', linewidth=1)
axes[1].set_title(f"Top {top_k} External Contributors to Node {target_node_idx}\n"
                   f"(target's own self-attribution: {target_self_attr:.4f})",
                   fontsize=13, fontweight='bold', pad=10)
axes[1].set_xlabel("Net IG Contribution to Target's Flood Probability", fontsize=11)
axes[1].grid(axis='x', linestyle='--', alpha=0.5)

plt.tight_layout()
save_path = out_dir / "spatial_attribution_map.png"
plt.savefig(save_path, dpi=300, bbox_inches='tight')
plt.close()

# 7. Quantify how much signal the original (diagonal-only) script was throwing away
total_abs_attr = np.abs(per_node_attr).sum()
self_share = np.abs(target_self_attr) / total_abs_attr if total_abs_attr > 0 else float("nan")
print(f"   ℹ️  Target node's own history explains {self_share*100:.1f}% of total |attribution| magnitude; "
      f"the remaining {100 - self_share*100:.1f}% comes from other nodes and was previously discarded.")

print(f"✨ SUCCESS! Spatial attribution map saved to: {save_path.name}")
