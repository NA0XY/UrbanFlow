"""
UrbanFlow ST-GNN model and loss definitions.
Fixed forward pass: dynamic → temporal → fuse → spatial GNN (allows rainfall to flow).
Full hierarchical support retained (macro/micro) – requires watershed-based macro nodes.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, GCNConv, GraphNorm


def focal_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    alpha: float = 0.75,
    gamma: float = 2.0,
) -> torch.Tensor:
    """Focal loss for imbalanced flood classification."""
    pred = pred.float().clamp(1e-6, 1.0 - 1e-6)
    target = target.float()
    bce = F.binary_cross_entropy(pred, target, reduction="none")
    pt = torch.exp(-bce)
    alpha_t = alpha * target + (1.0 - alpha) * (1.0 - target)
    focal = alpha_t * ((1.0 - pt) ** gamma) * bce
    return focal.mean()


def huber_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.smooth_l1_loss(pred.float(), target.float())


def _reshape_node_tensor(node_values: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Reshape a flat or batched node tensor to (batch, num_nodes) if possible."""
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


def mass_conservation_penalty(
    flood_prob: torch.Tensor,
    edge_index: torch.Tensor,
    elevation: torch.Tensor,
) -> torch.Tensor:
    """
    Physics‑informed penalty: downstream flood prob should not exceed upstream without support.
    Now consistent with fixed ground truth that includes spatial routing.
    """
    if edge_index is None or elevation is None:
        device = flood_prob.device if torch.is_tensor(flood_prob) else "cpu"
        return torch.tensor(0.0, device=device)

    elevation = elevation.reshape(-1).float()
    num_nodes = elevation.numel()
    probs = _reshape_node_tensor(flood_prob, num_nodes)
    src, dst = edge_index
    downhill_mask = elevation[src] > elevation[dst]
    if int(downhill_mask.sum().item()) == 0:
        return torch.tensor(0.0, device=probs.device)

    src_down = src[downhill_mask]
    dst_down = dst[downhill_mask]
    margin = 0.1
    penalties = []
    for batch_probs in probs:
        penalties.append(
            F.relu(batch_probs[dst_down] - batch_probs[src_down] - margin).mean()
        )
    return torch.stack(penalties).mean()


# =============================================================================
# Spatial Blocks (GCN / GATv2)
# =============================================================================

class SpatialBlock(nn.Module):
    """Two‑layer GCN or GATv2 block with residual connection and normalisation."""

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
            self.norm1 = GraphNorm(hidden_dim)
            self.norm2 = GraphNorm(hidden_dim)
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

    def _prepare_edge_attr(self, edge_attr: Optional[torch.Tensor], edge_index: torch.Tensor) -> Optional[torch.Tensor]:
        """Project raw edge attributes to a feature vector for GATv2, or return scalar for GCN."""
        if not self.use_gat:
            if edge_attr is None:
                return None
            # GCN expects edge_weight as (E,) or (E,1) – we squeeze to (E,)
            return edge_attr.reshape(edge_index.size(1), -1).squeeze(-1)

        # GATv2: we need edge features of shape (E, edge_dim)
        if edge_attr is None:
            edge_attr = torch.zeros(
                edge_index.size(1),
                1,
                device=edge_index.device,
                dtype=torch.float32,
            )
        edge_attr = edge_attr.reshape(edge_index.size(1), -1).float()
        # Normalise per feature
        mean = edge_attr.mean(dim=0, keepdim=True)
        std = edge_attr.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-6)
        edge_attr = (edge_attr - mean) / std
        return self.edge_mlp(edge_attr)

    def _apply_norm(self, norm: nn.Module, x: torch.Tensor, batch: Optional[torch.Tensor]) -> torch.Tensor:
        if isinstance(norm, GraphNorm):
            if batch is None:
                batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
            return norm(x, batch)
        return norm(x)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
        batch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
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
        self.hierarchical = hierarchical

        self.static_proj = nn.Linear(static_dim, hidden_dim)
        self.dynamic_proj = nn.Linear(dynamic_dim, hidden_dim)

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

        # Prediction heads
        self.head_flood = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )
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
        self.head_graph = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ELU(),
            nn.Linear(32, 1),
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
        edge_index_batch = edge_index_batch + offsets.repeat_interleave(edge_index.size(1)).unsqueeze(0)

        # Repeat edge_attr if present
        if edge_attr is not None:
            edge_attr_batch = edge_attr.repeat(batch_size, 1)
        else:
            edge_attr_batch = None

        # Batch tensor for GraphNorm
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
            batch: optional batch tensor for GraphNorm (if not provided, we infer)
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
            temporal_out = temporal_out.reshape(B, N, H)  # (B, N, H)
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
            # Build block‑diagonal graph so that GNN processes all samples simultaneously
            edge_index_batch, edge_attr_batch, batch_tensor = self._build_block_diag_graph(
                edge_index, edge_attr, B, num_nodes, x_static.device
            )
            # Flatten fused to (B*N, H)
            fused_flat = fused.reshape(B * N, -1)
        else:
            edge_index_batch = edge_index
            edge_attr_batch = edge_attr
            batch_tensor = None
            fused_flat = fused
            B = 1

        # ---------- Step 5: Spatial GNN blocks ----------
        node_hidden = fused_flat
        for block in self.spatial_blocks:
            # For hierarchical, we need to pass macro/micro graphs.
            # They must also be expanded for batch if batched.
            # For simplicity, we assume hierarchical is used only with single graph (non‑batched).
            # If batched and hierarchical is True, we would need to expand macro graphs similarly.
            # For now, we pass the original graphs; block will fallback to micro only.
            if isinstance(block, HierarchicalSpatialBlock):
                node_hidden = block(
                    node_hidden,
                    edge_index_batch,
                    edge_attr=edge_attr_batch,
                    batch=batch_tensor,
                    macro_graph=macro_graph,
                    micro_graph=micro_graph,
                    cross_edges=cross_edges,
                )
            else:
                node_hidden = block(
                    node_hidden,
                    edge_index_batch,
                    edge_attr=edge_attr_batch,
                    batch=batch_tensor,
                )

        # ---------- Step 6: Prediction heads ----------
        # node_hidden: (B*N, H) or (N, H)
        flood_logits = self.head_flood(node_hidden).squeeze(-1)   # (B*N)
        flood_prob = torch.sigmoid(flood_logits)                  # (B*N)
        hazard_mm = self.head_hazard(node_hidden).squeeze(-1)     # (B*N)
        risk_score = self.head_risk(node_hidden).squeeze(-1)      # (B*N)

        # graph_total: sum of flood probabilities per sample
        if batched:
            graph_total = flood_prob.reshape(B, -1).sum(dim=1)    # (B)
        else:
            graph_total = flood_prob.sum().unsqueeze(0)           # (1)

        return {
            "flood_logits": flood_logits.float(),
            "flood_prob": flood_prob.float(),
            "hazard_mm": hazard_mm.float(),
            "risk_score": risk_score.float(),
            "graph_total": graph_total.float(),
        }


# =============================================================================
# Loss Function
# =============================================================================

class UrbanFlowLoss(nn.Module):
    """
    Combined loss: focal classification + optional regression + graph loss + physics penalty.
    """

    def __init__(
        self,
        pos_weight: float = 20.0,
        w_mse: float = 0.0,
        w_risk: float = 0.0,
        w_graph: float = 0.0,
        alpha: float = 0.75,
        gamma: float = 2.0,
        lambda_physics: float = 0.01,
    ):
        super().__init__()
        self.pos_weight = pos_weight
        self.w_mse = w_mse
        self.w_risk = w_risk
        self.w_graph = w_graph
        self.alpha = alpha
        self.gamma = gamma
        self.lambda_physics = lambda_physics
        self.mae = nn.L1Loss()
        self.mse = nn.MSELoss()
        # Learnable uncertainty weighting
        self.log_var_cls = nn.Parameter(torch.zeros(1))
        self.log_var_reg = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        preds: dict[str, torch.Tensor],
        targets: dict[str, torch.Tensor],
        edge_index: Optional[torch.Tensor] = None,
        elevation: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        flood_prob = preds["flood_prob"].float()
        flood_target = targets["flood_label"].float().reshape_as(flood_prob)

        # Focal loss for classification
        loss_cls = focal_loss(
            flood_prob,
            flood_target,
            alpha=self.alpha,
            gamma=self.gamma,
        )
        # Uncertainty weighting
        total = torch.exp(-self.log_var_cls) * loss_cls + self.log_var_cls

        # Optional hazard regression loss
        if self.w_mse > 0.0 and "hazard_mm" in preds and "hazard_mm" in targets:
            hazard_pred = preds["hazard_mm"].float()
            hazard_target = targets["hazard_mm"].float().reshape_as(hazard_pred)
            loss_reg = huber_loss(hazard_pred, hazard_target)
            total = total + self.w_mse * (
                torch.exp(-self.log_var_reg) * loss_reg + self.log_var_reg
            )

        # Optional risk loss
        if self.w_risk > 0.0 and "risk_score" in preds and "risk_score" in targets:
            risk_pred = preds["risk_score"].float()
            risk_target = targets["risk_score"].float().reshape_as(risk_pred)
            total = total + self.w_risk * self.mse(risk_pred, risk_target)

        # Optional graph‑level loss
        if self.w_graph > 0.0 and "graph_total" in preds and "graph_total" in targets:
            total = total + self.w_graph * self.mae(
                preds["graph_total"].float(),
                targets["graph_total"].float().reshape_as(preds["graph_total"]),
            )

        # Physics penalty (now consistent with routed ground truth)
        if self.lambda_physics > 0.0 and edge_index is not None and elevation is not None:
            total = total + self.lambda_physics * mass_conservation_penalty(
                preds["flood_prob"],
                edge_index=edge_index,
                elevation=elevation,
            )

        return total.mean() if total.dim() > 0 else total
