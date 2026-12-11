"""
UrbanFlow ST-GNN model and loss definitions.
Fixed forward pass: dynamic → temporal → fuse → spatial GNN (allows rainfall to flow).
Full hierarchical support retained (macro/micro) – requires watershed-based macro nodes.

Loss: focal classification loss (+ optional graph-total MAE) with OPTIONAL soft physics
regularizers (gravity / mass / sink) built into UrbanFlowLoss itself, so the existing
train/eval loops need no wrapper. The physics terms are heuristic regularizers on
flood *probabilities*, not a discretisation of the shallow-water equations.
"""

from __future__ import annotations

import warnings
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, GCNConv, GlobalAttention


# ────────────────────────────────────────────────
#  Utilities (used for physics penalty)
# ────────────────────────────────────────────────

# ────────────────────────────────────────────────
#  Utilities (used for physics penalty)
# ────────────────────────────────────────────────

def focal_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    alpha: float = 0.75,
    gamma: float = 2.0,
) -> torch.Tensor:
    """
    Focal loss - the primary classification loss used by UrbanFlowLoss.forward().
    """
    pred = pred.float().clamp(1e-6, 1.0 - 1e-6)
    target = target.float()
    bce = F.binary_cross_entropy(pred, target, reduction="none")
    pt = torch.exp(-bce)
    alpha_t = alpha * target + (1.0 - alpha) * (1.0 - target)
    focal = alpha_t * ((1.0 - pt) ** gamma) * bce
    return focal.mean()


def huber_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Smooth L1 loss for regression tasks."""
    return F.smooth_l1_loss(pred.float(), target.float())


def _reshape_node_tensor(node_values: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """
    Reshape a flat or batched node tensor to (batch, num_nodes) if possible.
    """
    node_values = node_values.float()
    if node_values.dim() == 1 and node_values.numel() == num_nodes:
        return node_values.unsqueeze(0)
    if node_values.dim() == 1 and node_values.numel() % max(num_nodes, 1) == 0:
        return node_values.reshape(-1, num_nodes)
    if node_values.dim() == 2 and node_values.size(-1) == num_nodes:
        return node_values
    raise ValueError(
        f"Cannot reshape tensor of shape {tuple(node_values.shape)} into batches of {num_nodes} nodes."
    )


# =============================================================================
# Spatial Blocks (GCN / GATv2)
# =============================================================================

class SpatialBlock(nn.Module):
    """
    Two‑layer GCN or GATv2 block with residual connection and normalisation.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 128,
        dropout: float = 0.2,
        use_gat: bool = False,
        heads: int = 4,
        edge_dim: int = 1,
    ):
        super().__init__()
        self.use_gat = use_gat
        self.hidden_dim = hidden_dim
        self.skip = nn.Linear(in_dim, hidden_dim) if in_dim != hidden_dim else nn.Identity()

        if use_gat:
            gat_out = max(hidden_dim // max(heads, 1), 1)
            self.conv1 = GATv2Conv(
                in_dim,
                gat_out,
                heads=heads,
                concat=True,
                edge_dim=hidden_dim,
                dropout=dropout,
            )
            self.conv2 = GATv2Conv(
                hidden_dim,
                hidden_dim,
                heads=1,
                concat=False,
                edge_dim=hidden_dim,
                dropout=dropout,
            )
            self.norm1 = nn.LayerNorm(hidden_dim)
            self.norm2 = nn.LayerNorm(hidden_dim)
            self.edge_mlp = nn.Sequential(
                nn.Linear(edge_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
        else:
            self.conv1 = GCNConv(in_dim, hidden_dim)
            self.conv2 = GCNConv(hidden_dim, hidden_dim)
            self.norm1 = nn.LayerNorm(hidden_dim)
            self.norm2 = nn.LayerNorm(hidden_dim)
            self.edge_mlp = None

        self.drop = nn.Dropout(dropout)
        self.act = nn.ELU()

    def _prepare_edge_attr(
        self,
        edge_attr: Optional[torch.Tensor],
        edge_index: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        """
        Prepares edge attributes for GCN or GATv2.
        For GCN we apply ReLU to enforce non‑negative weights (gravity).
        """
        if not self.use_gat:
            if edge_attr is None:
                return None
            # [CRITICAL FIX]: GCNConv requires non-negative edge weights.
            # Negative slopes cause degree < 0, resulting in sqrt(negative) = NaN!
            # ReLU physically blocks uphill message passing.
            return torch.relu(edge_attr.reshape(edge_index.size(1), -1).squeeze(-1))

        # GATv2 uses edge_attr as features; we still normalize them.
        if edge_attr is None:
            edge_attr = torch.zeros(
                edge_index.size(1), 1, device=edge_index.device, dtype=torch.float32
            )
        edge_attr = edge_attr.reshape(edge_index.size(1), -1).float()
        mean = edge_attr.mean(dim=0, keepdim=True)
        std = edge_attr.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-6)
        edge_attr = (edge_attr - mean) / std
        return self.edge_mlp(edge_attr)

    def _apply_norm(
        self,
        norm: nn.Module,
        x: torch.Tensor,
        batch: Optional[torch.Tensor],
    ) -> torch.Tensor:
        return norm(x)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
        batch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Double-standardization block deleted. Handled purely by _prepare_edge_attr now.

        identity = self.skip(x)
        prepared_edge_attr = self._prepare_edge_attr(edge_attr, edge_index)

        if self.use_gat:
            h = self.conv1(x, edge_index, edge_attr=prepared_edge_attr)
        else:
            h = self.conv1(x, edge_index, edge_weight=prepared_edge_attr)
        h = self._apply_norm(self.norm1, h, batch)
        h = self.act(h)
        h = self.drop(h)

        if self.use_gat:
            h = self.conv2(h, edge_index, edge_attr=prepared_edge_attr)
        else:
            h = self.conv2(h, edge_index, edge_weight=prepared_edge_attr)
        h = self._apply_norm(self.norm2, h, batch)
        h = h + identity
        h = self.act(h)
        return h


# =============================================================================
# Hierarchical Spatial Block (retained, but requires watershed-based macro nodes)
# =============================================================================

class HierarchicalSpatialBlock(nn.Module):
    """
    Two‑level GNN: macro nodes (e.g., watersheds) → micro nodes.
    WARNING: macro nodes must be defined by physical catchments, not geometric H3.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 128,
        dropout: float = 0.2,
        use_gat: bool = False,
        heads: int = 4,
        edge_dim: int = 1,
    ):
        super().__init__()
        self.macro_block = SpatialBlock(
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            use_gat=use_gat,
            heads=heads,
            edge_dim=edge_dim,
        )
        self.micro_block = SpatialBlock(
            in_dim=hidden_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            use_gat=use_gat,
            heads=heads,
            edge_dim=edge_dim,
        )
        self.cross_project = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,                     # (N, in_dim)
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
        batch: Optional[torch.Tensor] = None,
        macro_graph: Optional[tuple[torch.Tensor, Optional[torch.Tensor]]] = None,
        micro_graph: Optional[tuple[torch.Tensor, Optional[torch.Tensor]]] = None,
        cross_edges: Optional[tuple[torch.Tensor, Optional[torch.Tensor]]] = None,
    ) -> torch.Tensor:
        """
        Args:
            macro_graph: (edge_index_macro, edge_attr_macro) for macro nodes.
            micro_graph: (edge_index_micro, edge_attr_micro) for micro nodes.
            cross_edges: (cross_edge_index, cross_edge_attr) where index 0 = macro node, index 1 = micro node.
        """
        if macro_graph is None or micro_graph is None or cross_edges is None:
            # Fallback to a single spatial block (no hierarchy)
            return self.micro_block(x, edge_index, edge_attr=edge_attr, batch=batch)

        macro_edge_index, macro_edge_attr = macro_graph
        micro_edge_index, micro_edge_attr = micro_graph
        cross_edge_index, cross_edge_attr = cross_edges

        macro_idx, micro_idx = cross_edge_index
        num_macro = int(macro_idx.max().item()) + 1 if macro_idx.numel() else 0
        if num_macro == 0:
            return self.micro_block(x, micro_edge_index, edge_attr=micro_edge_attr, batch=batch)

        # Aggregate micro features to macro nodes (average pooling)
        macro_x = torch.zeros(num_macro, x.size(-1), device=x.device, dtype=x.dtype)
        macro_counts = torch.zeros(num_macro, 1, device=x.device, dtype=x.dtype)
        macro_x.index_add_(0, macro_idx, x[micro_idx])
        macro_counts.index_add_(
            0,
            macro_idx,
            torch.ones((micro_idx.numel(), 1), device=x.device, dtype=x.dtype),
        )
        macro_x = macro_x / macro_counts.clamp_min(1.0)

        # Process macro graph
        macro_encoded = self.macro_block(
            macro_x,
            macro_edge_index,
            edge_attr=macro_edge_attr,
            batch=None,  # macro graph is a single graph
        )

        # Broadcast back to micro nodes and fuse with original micro features
        broadcast = torch.zeros_like(x)
        broadcast.index_add_(0, micro_idx, macro_encoded[macro_idx])
        micro_input = self.cross_project(torch.cat([x, broadcast], dim=-1))

        # Process micro graph
        return self.micro_block(
            micro_input,
            micro_edge_index,
            edge_attr=micro_edge_attr,
            batch=batch,
        )


# =============================================================================
# Temporal Block
# =============================================================================

class TemporalBlock(nn.Module):
    """GRU encoder over the temporal look‑back window."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        # x_seq: (batch, seq_len, input_dim) or (seq_len, input_dim)
        out, _ = self.gru(x_seq)
        # Take last output
        if out.dim() == 3:
            return self.norm(out[:, -1, :])   # (batch, hidden)
        else:
            return self.norm(out[-1, :])      # (hidden)


# =============================================================================
# Main ST-GNN Model
# =============================================================================

# =============================================================================
# Main ST-GNN Model
# =============================================================================

class UrbanFlowSTGNN(nn.Module):
    """
    UrbanFlow Spatio‑Temporal GNN with correct forward pass:
      dynamic → GRU → fuse with static → spatial GNN → prediction heads.
    Supports hierarchical aggregation (if macro/micro graphs are provided).
    """

    def __init__(
        self,
        static_dim: int,
        dynamic_dim: int,
        hidden_dim: int = 128,
        seq_len: int = 12,
        use_gat: bool = False,
        gat_heads: int = 4,
        dropout: float = 0.2,
        num_spatial_layers: int = 1,
        gru_layers: int = 2,
        hierarchical: bool = False,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim
        self.hierarchical = hierarchical
        self._cached_graphs = {}

        # [Fix 2] Stabilize input projection with BatchNorm + ELU
        self.static_proj = nn.Sequential(
            nn.Linear(static_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ELU(),
        )

        block_cls = HierarchicalSpatialBlock if hierarchical else SpatialBlock
        self.spatial_blocks = nn.ModuleList(
            [
                block_cls(
                    in_dim=hidden_dim,
                    hidden_dim=hidden_dim,
                    dropout=dropout,
                    use_gat=use_gat,
                    heads=gat_heads,
                )
                for _ in range(max(num_spatial_layers, 1))
            ]
        )

        self.temporal = TemporalBlock(
            input_dim=dynamic_dim,
            hidden_dim=hidden_dim,
            num_layers=gru_layers,
            dropout=dropout,
        )

        # [Fix 3] Classification head with LayerNorm and proper weight initialisation
        self.head_flood = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.LayerNorm(64),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )
        # Initialise linear layers with Xavier
        for m in self.head_flood:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

        self.head_hazard = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )
        self.head_risk = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

        # --- NEW: Global Attention Pooling ---
        # 1. The attention gate learns the "importance score" of each node
        self.attn_net = nn.Sequential(
            nn.Linear(hidden_dim, max(hidden_dim // 2, 1)),
            nn.ELU(),
            nn.Linear(max(hidden_dim // 2, 1), 1)
        )
        self.global_pool = GlobalAttention(gate_nn=self.attn_net)

        # 2. Predicts the total city-wide severity using the attention-weighted graph embedding
        self.head_graph_total = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )
    def _build_block_diag_graph(
        self,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor],
        batch_size: int,
        num_nodes: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        """
        Construct a block‑diagonal adjacency matrix for batched processing.
        Returns:
            edge_index_batch : (2, E * B) with node indices offset by sample index.
            edge_attr_batch  : (E * B, edge_dim) repeated B times.
            batch_tensor     : (B * N) indicating which sample each node belongs to.
        """
        if batch_size == 1:
            return edge_index, edge_attr, None

        # Repeat edge_index with offsets
        offsets = torch.arange(batch_size, device=device) * num_nodes
        edge_index_batch = edge_index.repeat(1, batch_size)
        edge_index_batch += offsets.repeat_interleave(edge_index.size(1)).unsqueeze(0)

        # Repeat edge_attr if present
        if edge_attr is not None:
            edge_attr_batch = edge_attr.repeat(batch_size, 1)
        else:
            edge_attr_batch = None

        # Batch tensor retained for batched graph ops.
        batch_tensor = torch.arange(batch_size, device=device).repeat_interleave(num_nodes)

        return edge_index_batch, edge_attr_batch, batch_tensor

    def forward(
        self,
        x_static: torch.Tensor,           # (N, static_dim)
        x_dynamic_seq: torch.Tensor,      # (B, N, seq_len, dyn_dim) or (N, seq_len, dyn_dim)
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
        batch: Optional[torch.Tensor] = None,
        macro_graph: Optional[tuple] = None,
        micro_graph: Optional[tuple] = None,
        cross_edges: Optional[tuple] = None,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            x_static: static features (N, F_static)
            x_dynamic_seq: dynamic features, either (B, N, T, F_dyn) or (N, T, F_dyn)
            edge_index: directed graph edges (2, E)
            edge_attr: edge attributes (E, edge_dim)
            batch: optional batch tensor for batched graph ops (retained for API compatibility)
            macro_graph, micro_graph, cross_edges: hierarchical components (if used)
        Returns:
            dict with flood_prob, hazard_mm, risk_score, graph_total
        """
        num_nodes = x_static.size(0)
        batched = x_dynamic_seq.dim() == 4

        # ---------- Step 1: Static embedding ----------
        static_embed = self.static_proj(x_static)   # (N, H)

        # ---------- Step 2: Temporal GRU on dynamics ----------
        if batched:
            B, N, T, D = x_dynamic_seq.shape
            # Reshape to (B*N, T, D) for GRU
            dynamic_flat = x_dynamic_seq.reshape(B * N, T, D)
            temporal_out = self.temporal(dynamic_flat)   # (B*N, H)
            temporal_out = temporal_out.reshape(B, N, self.hidden_dim)  # (B, N, H)
        else:
            N, T, D = x_dynamic_seq.shape
            temporal_out = self.temporal(x_dynamic_seq)   # (N, H)
            B = 1

        # ---------- Step 3: Fuse static + temporal ----------
        if batched:
            fused = temporal_out + static_embed.unsqueeze(0)  # (B, N, H)
        else:
            fused = temporal_out + static_embed                 # (N, H)

        # ---------- Step 4: Build block‑diagonal graph for batched GNN ----------
        if batched:
            cache_key = (B, num_nodes, x_static.device.type)
            if cache_key not in self._cached_graphs:
                # Build the batched graph once and store it in memory
                edge_index_b, edge_attr_b, batch_t = self._build_block_diag_graph(
                    edge_index, edge_attr, B, num_nodes, x_static.device
                )

                macro_b, micro_b, cross_b = None, None, None
                if self.hierarchical and macro_graph is not None and micro_graph is not None and cross_edges is not None:
                    macro_edge_idx, macro_edge_attr = macro_graph
                    micro_edge_idx, micro_edge_attr = micro_graph
                    cross_edge_idx, cross_edge_attr = cross_edges

                    num_macro = int(macro_edge_idx.max().item()) + 1 if macro_edge_idx.numel() > 0 else 0
                    if num_macro > 0:
                        macro_b = (
                            torch.cat([macro_edge_idx + (b * num_macro) for b in range(B)], dim=1),
                            macro_edge_attr.repeat(B, 1) if macro_edge_attr is not None else None,
                        )
                        micro_b = (
                            torch.cat([micro_edge_idx + (b * num_nodes) for b in range(B)], dim=1),
                            micro_edge_attr.repeat(B, 1) if micro_edge_attr is not None else None,
                        )
                        cross_b = (
                            torch.cat([
                                torch.stack([
                                    cross_edge_idx[0] + (b * num_macro),
                                    cross_edge_idx[1] + (b * num_nodes),
                                ], dim=0)
                                for b in range(B)
                            ], dim=1),
                            cross_edge_attr.repeat(B, 1) if cross_edge_attr is not None else None,
                        )

                self._cached_graphs[cache_key] = (edge_index_b, edge_attr_b, batch_t, macro_b, micro_b, cross_b)

            # Retrieve perfectly pre-calculated tensors from cache (Zero VRAM fragmentation)
            (edge_index_batch, edge_attr_batch, batch_tensor,
             macro_graph_batch, micro_graph_batch, cross_edges_batch) = self._cached_graphs[cache_key]
            fused_flat = fused.reshape(B * N, -1)
        else:
            edge_index_batch = edge_index
            edge_attr_batch = edge_attr
            batch_tensor = None
            fused_flat = fused
            B = 1
            macro_graph_batch = macro_graph
            micro_graph_batch = micro_graph
            cross_edges_batch = cross_edges

        # ---------- Step 5: Spatial GNN blocks ----------
        node_hidden = fused_flat
        for block in self.spatial_blocks:
            if isinstance(block, HierarchicalSpatialBlock):
                node_hidden = block(
                    node_hidden,
                    edge_index_batch,
                    edge_attr=edge_attr_batch,
                    batch=batch_tensor,
                    macro_graph=macro_graph_batch,
                    micro_graph=micro_graph_batch,
                    cross_edges=cross_edges_batch,
                )
            else:
                node_hidden = block(
                    node_hidden,
                    edge_index_batch,
                    edge_attr=edge_attr_batch,
                    batch=batch_tensor,
                )

        # ---------- Step 6: Prediction heads ----------
        # node_hidden: (B*N, H)
        flood_logits = self.head_flood(node_hidden).squeeze(-1)
        flood_prob = torch.sigmoid(flood_logits)
        flood_prob = torch.clamp(flood_prob, 0.0, 1.0)            # safety clamp
        hazard_mm = self.head_hazard(node_hidden).squeeze(-1)     # (B*N)
        risk_score = self.head_risk(node_hidden).squeeze(-1)      # (B*N)

        # --- NEW: Global Attention Pooling ---
        # Extract the global embedding by weighting the critical nodes
        if batched:
            # batch_tensor ensures we pool Nodes 0-N into City 1, Nodes N-2N into City 2, etc.
            graph_embed = self.global_pool(node_hidden, batch_tensor)  # (B, hidden_dim)
        else:
            # If batch_size=1, assign all nodes to graph 0
            batch_zeros = torch.zeros(num_nodes, dtype=torch.long, device=x_static.device)
            graph_embed = self.global_pool(node_hidden, batch_zeros)  # (1, hidden_dim)

        # Pass the global embedding through the regression head to guess the total number of flooded hexes
        # ReLU prevents predicting negative floods
        graph_total = F.relu(self.head_graph_total(graph_embed).squeeze(-1))

        return {
            "flood_logits": flood_logits.float(),
            "flood_prob": flood_prob.float(),
            "hazard_mm": hazard_mm.float(),
            "risk_score": risk_score.float(),
            "graph_total": graph_total.float(),
        }


# =============================================================================
# Physics helpers (used by UrbanFlowLoss)
# =============================================================================

def compute_sink_mask(elevation: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    """
    (N,) bool: True for nodes with NO strictly-lower downstream neighbour
    (topographic sinks / bathtubs). elevation: (N,), edge_index: (2, E).
    """
    src, dst = edge_index
    lower_neighbor = (elevation[src] > elevation[dst]).float()
    has_lower_out = torch.zeros_like(elevation, dtype=torch.float32)
    has_lower_out = has_lower_out.scatter_reduce(
        0, src, lower_neighbor, reduce="amax", include_self=False
    )
    return has_lower_out == 0.0


def max_upstream_pred(preds_2d: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    """
    preds_2d: (B, N). For every node, the max prediction among nodes that have an
    edge INTO it (src -> node). Floor of 0 (probabilities are non-negative).
    """
    src, dst = edge_index
    B = preds_2d.size(0)
    src_vals = preds_2d[:, src]                           # (B, E)
    dst_expanded = dst.unsqueeze(0).expand(B, -1)         # (B, E)
    init_val = torch.zeros_like(preds_2d)
    return init_val.scatter_reduce(1, dst_expanded, src_vals, reduce="amax", include_self=True)


def _count_normalized(penalty: torch.Tensor, min_count: float = 1.0) -> torch.Tensor:
    """
    Sum of a ReLU-gated penalty divided by the number of entries that actually
    violated (penalty > 0), instead of .mean() over every node/edge.

    Why: on any batch ~98% of nodes are dry and non-violating, so a plain .mean()
    shrinks the penalty just because violations are RARE, not because they are
    small. The focal loss already deals with "most examples are easy" through its
    own down-weighting; dividing by the violation count keeps the physics term
    measuring how bad the violations that DO occur are.
    """
    count = (penalty > 0).sum().clamp_min(min_count)
    return penalty.sum() / count


class UrbanFlowLoss(nn.Module):
    """
    Focal loss for extreme class imbalance + optional regression heads +
    OPTIONAL soft physics regularizers.

    Physics terms (all heuristic regularizers on flood PROBABILITIES; none of them
    is a literal mass-balance / shallow-water constraint):
      * gravity (w_grav): on edges that run downhill (elev[src] > elev[dst]),
        penalise a higher flood probability upstream than downstream, weighted by
        the elevation drop.
      * mass (w_mass): penalise flood probability above `dry_prob_cap` on nodes
        whose rainfall over the WHOLE input window is <= `rain_dry_threshold`
        (no water source in the window -> no flooding).
      * sink (w_sink): on topographic sinks that saw rain in the window, penalise
        a probability LOWER than the highest upstream neighbour (water pools).

    `rain` passed to forward() is the per-node MAX rainfall over the input window,
    shape (B, N), in the SAME units as `rain_dry_threshold`. NOTE: the dynamic
    tensors in this project are z-score scaled, so a raw "0 mm" is NOT 0 in model
    space -- train_gnn.py converts the dry threshold (mm) into scaled units before
    building this loss. Passing mass/sink weights without `rain` raises, rather
    than silently skipping the term.

    auto_scale (default True): each raw physics term is rescaled so that
    `weight` means "about weight x (focal loss)" -- using the FOCAL term as the
    reference (not the total loss, which also contains the graph-total MAE and can
    be much larger). The rescale factor is capped at `max_scale_factor` so a term
    that is almost zero (few, tiny violations) cannot be amplified into a huge
    gradient; it simply fades out when there is little left to correct.
    `max_phys_ratio` additionally caps the combined physics loss at that multiple
    of the focal loss. This is a simple relative-scale normalisation, not a learned
    adaptive balancer (GradNorm etc.).

    Deprecated args `pos_weight` / `lambda_physics` are accepted ONLY to warn: both
    were previously swallowed without effect.
    """

    def __init__(
        self,
        w_mse: float = 0.0,
        w_risk: float = 0.0,
        w_graph: float = 0.05,
        alpha: float = 0.98,      # 0.98 targets the 1.4% flood frequency
        gamma: float = 2.0,       # 2.0 aggressively suppresses false alarms
        w_grav: float = 0.0,
        w_mass: float = 0.0,
        w_sink: float = 0.0,
        auto_scale: bool = True,
        max_scale_factor: float = 50.0,
        max_phys_ratio: float = 1.0,
        rain_dry_threshold: float = 0.0,
        dry_prob_cap: float = 0.1,
        eps: float = 1e-8,
        pos_weight: Optional[float] = None,
        lambda_physics: Optional[float] = None,
        **kwargs,
    ):
        super().__init__()
        if pos_weight is not None:
            warnings.warn("UrbanFlowLoss: `pos_weight` is not used (class imbalance is handled "
                          "by focal alpha/gamma); ignoring.", stacklevel=2)
        if lambda_physics:
            warnings.warn("UrbanFlowLoss: `lambda_physics` was replaced by w_grav/w_mass/w_sink; "
                          "ignoring.", stacklevel=2)
        if kwargs:
            raise TypeError(f"UrbanFlowLoss got unexpected keyword arguments: {sorted(kwargs)}")
        self.w_mse = w_mse
        self.w_risk = w_risk
        self.w_graph = w_graph
        self.alpha = alpha
        self.gamma = gamma
        self.w_grav = float(w_grav)
        self.w_mass = float(w_mass)
        self.w_sink = float(w_sink)
        self.auto_scale = auto_scale
        self.max_scale_factor = float(max_scale_factor)
        self.max_phys_ratio = float(max_phys_ratio)
        self.rain_dry_threshold = float(rain_dry_threshold)
        self.dry_prob_cap = float(dry_prob_cap)
        self.eps = eps
        self.mse = nn.MSELoss()
        self.mae = nn.L1Loss()
        self.last_components: dict = {}

    @property
    def physics_active(self) -> bool:
        return (self.w_grav > 0.0) or (self.w_mass > 0.0) or (self.w_sink > 0.0)

    def describe_last(self) -> dict:
        """Floats for logging (forces a device sync, so call sparingly)."""
        return {k: (v.item() if torch.is_tensor(v) else v) for k, v in self.last_components.items()}

    def _physics_loss(self, flood_prob, focal, edge_index, elevation, rain):
        if edge_index is None or elevation is None:
            raise ValueError("Physics terms enabled but edge_index/elevation were not supplied.")
        if (self.w_mass > 0.0 or self.w_sink > 0.0) and rain is None:
            raise ValueError("w_mass/w_sink > 0 requires `rain` (per-node max rainfall over the "
                             "input window, shape (B, N)).")
        N = elevation.numel()
        if flood_prob.numel() % N != 0:
            raise ValueError(f"flood_prob has {flood_prob.numel()} entries, not a multiple of "
                             f"num_nodes={N}.")
        p = flood_prob.reshape(-1, N)
        src, dst = edge_index
        elev = elevation.float()
        zero = p.new_zeros(())

        raw = {"l_grav": zero, "l_mass": zero, "l_sink": zero}
        if self.w_grav > 0.0:
            delta_e = (elev[src] - elev[dst]).clamp_min(0.0).unsqueeze(0)       # (1, E)
            delta_p = torch.relu(p[:, src] - p[:, dst])                          # (B, E)
            raw["l_grav"] = _count_normalized(delta_p * delta_e)
        if rain is not None and (self.w_mass > 0.0 or self.w_sink > 0.0):
            rain2d = rain.reshape(-1, N).float()
            dry = (rain2d <= self.rain_dry_threshold).float()
            if self.w_mass > 0.0:
                raw["l_mass"] = _count_normalized(torch.relu(p - self.dry_prob_cap) * dry)
            if self.w_sink > 0.0:
                sink = compute_sink_mask(elev, edge_index).unsqueeze(0).float()
                max_n = max_upstream_pred(p, edge_index)
                raw["l_sink"] = _count_normalized(torch.relu(max_n - p) * sink * (1.0 - dry))

        weights = {"l_grav": self.w_grav, "l_mass": self.w_mass, "l_sink": self.w_sink}
        ref = focal.detach().clamp_min(self.eps)
        total = zero
        factors = {}
        for name, term in raw.items():
            if self.auto_scale:
                tv = term.detach()
                factor = torch.where(
                    tv > self.eps,
                    (ref / tv.clamp_min(self.eps)).clamp(max=self.max_scale_factor),
                    torch.ones_like(tv),
                )
            else:
                factor = torch.ones_like(term.detach())
            factors[name] = factor
            total = total + weights[name] * factor * term

        # Combined cap relative to the focal loss (branch-free, no device sync).
        cap = self.max_phys_ratio * ref
        ratio = (cap / total.detach().clamp_min(self.eps)).clamp(max=1.0)
        total = total * ratio

        self.last_components = {
            "focal": focal.detach(),
            "l_grav_raw": raw["l_grav"].detach(), "l_mass_raw": raw["l_mass"].detach(),
            "l_sink_raw": raw["l_sink"].detach(),
            "scale_grav": factors["l_grav"], "scale_mass": factors["l_mass"],
            "scale_sink": factors["l_sink"],
            "phys_weighted": total.detach(), "cap_ratio": ratio,
        }
        return total

    def forward(
        self,
        preds: dict[str, torch.Tensor],
        targets: dict[str, torch.Tensor],
        edge_index: Optional[torch.Tensor] = None,
        elevation: Optional[torch.Tensor] = None,
        rain: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        
        # --- EXPERIMENT 2: FOCAL LOSS ---
        # We use the raw probabilities instead of logits for the custom focal_loss
        flood_prob = preds["flood_prob"].float()
        flood_target = targets["flood_label"].float().reshape_as(flood_prob)

        focal = focal_loss(flood_prob, flood_target, alpha=self.alpha, gamma=self.gamma)
        total_loss = focal

        # Optional hazard regression loss
        if self.w_mse > 0.0 and "hazard_mm" in preds and "hazard_mm" in targets:
            hazard_pred = preds["hazard_mm"].float()
            hazard_target = targets["hazard_mm"].float().reshape_as(hazard_pred)
            total_loss = total_loss + self.w_mse * huber_loss(hazard_pred, hazard_target)

        # Optional risk loss
        if self.w_risk > 0.0 and "risk_score" in preds and "risk_score" in targets:
            risk_pred = preds["risk_score"].float()
            risk_target = targets["risk_score"].float().reshape_as(risk_pred)
            total_loss = total_loss + self.w_risk * self.mse(risk_pred, risk_target)

        # Global Attention Graph-level loss (MAE)
        if self.w_graph > 0.0 and "graph_total" in preds and "graph_total" in targets:
            graph_pred = preds["graph_total"].float()
            graph_target = targets["graph_total"].float().reshape_as(graph_pred)
            total_loss = total_loss + self.w_graph * self.mae(graph_pred, graph_target)

        if self.physics_active:
            total_loss = total_loss + self._physics_loss(flood_prob, focal, edge_index, elevation, rain)

        return total_loss.mean() if total_loss.dim() > 0 else total_loss
