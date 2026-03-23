"""
UrbanFlow Visualization Utilities
─────────────────────────────────
Functions for plotting and exporting Spatio-Temporal GNN outputs.
"""

import os
import torch
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

def save_gnn_spatial_graph(edge_index: torch.Tensor, flood_probs: torch.Tensor, 
                           epoch: int, save_dir: str, max_nodes: int = 1500):
    """
    Converts PyTorch PyG tensors into a Directed Graph and saves a topographical 
    visualization of the AI's flood predictions.
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # 1. Subsample to prevent a 15,000-node visual "hairball"
    # We take a localized cluster of the graph to clearly see the connections
    num_nodes = min(flood_probs.size(0), max_nodes)
    
    # Filter edges that only exist within our localized subgraph
    src, dst = edge_index[0], edge_index[1]
    mask = (src < num_nodes) & (dst < num_nodes)
    sub_edges = edge_index[:, mask].cpu().numpy().T
    sub_probs = flood_probs[:num_nodes].detach().cpu().numpy()

    # 2. Build the NetworkX Directed Graph
    G = nx.DiGraph()
    G.add_nodes_from(range(num_nodes))
    G.add_edges_from(sub_edges)

    # 3. Calculate Layout (Kamada-Kawai mathematically pushes connected nodes together)
    print("    🎨 Calculating topographical graph layout (this takes a few seconds)...", flush=True)
    pos = nx.kamada_kawai_layout(G)

    # 4. Draw the Graph
    fig, ax = plt.subplots(figsize=(12, 12), facecolor='#0d1117')
    ax.set_facecolor('#0d1117')

    # Draw edges (Water routing pathways)
    edge_lines = [(pos[u], pos[v]) for u, v in G.edges()]
    lc = LineCollection(edge_lines, colors='#30363d', linewidths=0.5, alpha=0.4, zorder=1)
    ax.add_collection(lc)

    # Draw nodes (Hexagons colored by Flood Probability)
    x_vals = [pos[i][0] for i in range(num_nodes)]
    y_vals = [pos[i][1] for i in range(num_nodes)]
    
    scatter = ax.scatter(x_vals, y_vals, c=sub_probs, cmap='inferno', 
                         s=35, alpha=0.9, zorder=2, edgecolors='black', linewidths=0.5)

    # Styling
    plt.colorbar(scatter, label="AI Predicted Flood Probability", shrink=0.7)
    plt.title(f"GNN Spatial Message Passing — Epoch {epoch}", color='white', fontsize=16)
    plt.axis('off')

    # Save artifact
    save_path = os.path.join(save_dir, f"gnn_spatial_epoch_{epoch:03d}.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    print(f"    🖼️ Saved spatial graph visualization to {save_path}", flush=True)