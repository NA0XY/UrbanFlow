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
    Focal loss – kept for reference but not used in the main loss.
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


def mass_conservation_penalty(
    flood_prob: torch.Tensor,
    edge_index: torch.Tensor,
    elevation: torch.Tensor,
) -> torch.Tensor:
    """
    Physics‑informed penalty: downstream flood prob should not exceed
    upstream without support. Now consistent with routed ground truth.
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
        # Normalise edge_attr to prevent numerical overflow (safety net)
        if edge_attr is not None:
            edge_attr = edge_attr.float()
            edge_attr = (edge_attr - edge_attr.mean(dim=0, keepdim=True)) / (
                edge_attr.std(dim=0, keepdim=True) + 1e-6
            )
            edge_attr = torch.clamp(edge_attr, -5.0, 5.0)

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
        self.hidden_dim = hidden_dim
        self.hierarchical = hierarchical

        # [Fix 2] Stabilize input projection with BatchNorm + ELU
        self.static_proj = nn.Sequential(
            nn.Linear(static_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ELU(),
        )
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
        edge_index_batch += offsets.repeat_interleave(edge_index.size(1)).unsqueeze(0)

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
            edge_index_batch, edge_attr_batch, batch_tensor = self._build_block_diag_graph(
                edge_index, edge_attr, B, num_nodes, x_static.device
            )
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
        # node_hidden: (B*N, H)
        flood_logits = self.head_flood(node_hidden).squeeze(-1)
        flood_prob = torch.sigmoid(flood_logits)
        flood_prob = torch.clamp(flood_prob, 0.0, 1.0)            # safety clamp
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
    Combined loss: classification (BCEWithLogits) + optional regression + graph loss + physics penalty.
    Uncertainty weighting has been removed to prevent negative-loss loophole.
    """

    def __init__(
        self,
        pos_weight: float = 20.0,
        w_mse: float = 0.0,
        w_risk: float = 0.0,
        w_graph: float = 0.0,
        alpha: float = 0.75,          # kept for compatibility, not used
        gamma: float = 2.0,           # kept for compatibility, not used
        lambda_physics: float = 0.01,
    ):
        super().__init__()
        self.pos_weight = pos_weight
        self.w_mse = w_mse
        self.w_risk = w_risk
        self.w_graph = w_graph
        self.lambda_physics = lambda_physics
        self.mae = nn.L1Loss()
        self.mse = nn.MSELoss()

    def forward(
        self,
        preds: dict[str, torch.Tensor],
        targets: dict[str, torch.Tensor],
        edge_index: Optional[torch.Tensor] = None,
        elevation: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # [Fix 5] Use BCEWithLogitsLoss + pos_weight for stable imbalance-aware training
        flood_logits = preds["flood_logits"].float()
        flood_target = targets["flood_label"].float().reshape_as(flood_logits)

        pw_tensor = torch.tensor([self.pos_weight], device=flood_logits.device)
        loss_cls = F.binary_cross_entropy_with_logits(
            flood_logits,
            flood_target,
            pos_weight=pw_tensor,
        )

        total = loss_cls

        # Optional hazard regression loss
        if self.w_mse > 0.0 and "hazard_mm" in preds and "hazard_mm" in targets:
            hazard_pred = preds["hazard_mm"].float()
            hazard_target = targets["hazard_mm"].float().reshape_as(hazard_pred)
            loss_reg = huber_loss(hazard_pred, hazard_target)
            total += self.w_mse * loss_reg

        # Optional risk loss
        if self.w_risk > 0.0 and "risk_score" in preds and "risk_score" in targets:
            risk_pred = preds["risk_score"].float()
            risk_target = targets["risk_score"].float().reshape_as(risk_pred)
            total += self.w_risk * self.mse(risk_pred, risk_target)

        # Optional graph‑level loss
        if self.w_graph > 0.0 and "graph_total" in preds and "graph_total" in targets:
            total += self.w_graph * self.mae(
                preds["graph_total"].float(),
                targets["graph_total"].float().reshape_as(preds["graph_total"]),
            )

        # Physics penalty (now consistent with routed ground truth)
        if self.lambda_physics > 0.0 and edge_index is not None and elevation is not None:
            total += self.lambda_physics * mass_conservation_penalty(
                preds["flood_prob"],
                edge_index=edge_index,
                elevation=elevation,
            )

        return total.mean() if total.dim() > 0 else total
