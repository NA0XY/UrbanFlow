"""
UrbanFlow ST-GNN Model Architecture  (Steps 56-58)
──────────────────────────────────────────────────
Multi-headed Spatio-Temporal Graph Neural Network for
urban flood prediction.

ðŸ— Compute requirement:  **GPU (16 GB VRAM recommended)**

Architecture
────────────
  Static features ───
                     ├───► [ GCNConv × 2 ] ───► [ GRU ] ───► Multi-Head Output
  Dynamic features ───┘

Multi-Head Outputs
──────────────────
  1. Classification Head (Logits)   → raw logits (apply sigmoid externally)
  2. Hazard Head (Linear)           → standing water depth (mm)
  3. Risk Head (Linear)             → human-impact score (prob × pop)
  4. Graph Head (Add Pool)          → city-wide flooded-hex count
"""

import torch
import torch.nn as nn
from torch_geometric.nn import GATv2Conv, GCNConv, global_add_pool


class SpatialBlock(nn.Module):
    """Two-layer GCN (or GATv2) message-passing encoder with residual connection."""

    def __init__(self, in_dim: int, hidden_dim: int = 128,
                 dropout: float = 0.2, use_gat: bool = False,
                 heads: int = 4):
        super().__init__()
        self.use_gat = use_gat
        if use_gat:
            self.conv1 = GATv2Conv(in_dim, hidden_dim // heads,
                                   heads=heads, edge_dim=1, dropout=dropout)
            self.conv2 = GATv2Conv(hidden_dim, hidden_dim,
                                   heads=1, concat=False, edge_dim=1,
                                   dropout=dropout)
        else:
            self.conv1 = GCNConv(in_dim, hidden_dim)
            self.conv2 = GCNConv(hidden_dim, hidden_dim)

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.drop  = nn.Dropout(dropout)
        self.act   = nn.ELU()

    def _extract_edge_weight(self, edge_attr):
        """Convert (E, 1) edge_attr to (E,) edge_weight for GCNConv."""
        if edge_attr is None:
            return None
        return edge_attr.squeeze(-1)

    def forward(self, x, edge_index, edge_attr=None):
        """
        x          : (N, in_dim)   — in_dim == hidden_dim (after static_proj)
        edge_index : (2, E)
        edge_attr  : (E, 1) — slope weights (optional)
        """
        identity = x  # residual (in_dim == hidden_dim guaranteed by static_proj)

        if self.use_gat:
            h = self.conv1(x, edge_index, edge_attr=edge_attr)
        else:
            ew = self._extract_edge_weight(edge_attr)
            h = self.conv1(x, edge_index, edge_weight=ew)
        h = self.norm1(h)
        h = self.act(h)
        h = self.drop(h)

        if self.use_gat:
            h = self.conv2(h, edge_index, edge_attr=edge_attr)
        else:
            ew = self._extract_edge_weight(edge_attr)
            h = self.conv2(h, edge_index, edge_weight=ew)
        h = self.norm2(h)
        h = h + identity  # residual skip connection
        h = self.act(h)
        return h


class TemporalBlock(nn.Module):
    """GRU encoder over a sliding window of spatial embeddings."""

    def __init__(self, input_dim: int, hidden_dim: int = 128,
                 num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x_seq):
        """
        x_seq : (B, T, D)   – batch of temporal sequences
        returns : (B, D)    – last hidden state
        """
        out, _ = self.gru(x_seq)         # (B, T, D)
        return self.norm(out[:, -1, :])  # last timestep


class UrbanFlowSTGNN(nn.Module):
    """
    Complete multi-headed ST-GNN for urban flood prediction.

    Parameters
    ----------
    static_dim  : int  – number of static features per hex
    dynamic_dim : int  – number of dynamic features per timestep
    hidden_dim  : int  – latent embedding size (default 128)
    seq_len     : int  – GRU window length in hours (default 6)
    use_gat     : bool – use GATv2 instead of GCN for spatial block
    gat_heads   : int  – attention heads when use_gat=True
    dropout     : float – dropout probability
    """

    def __init__(self, static_dim: int, dynamic_dim: int,
                 hidden_dim: int = 128, seq_len: int = 6,
                 use_gat: bool = False, gat_heads: int = 4,
                 dropout: float = 0.2):
        super().__init__()
        self.seq_len = seq_len

        # ── Feature projections ──
        self.static_proj  = nn.Linear(static_dim, hidden_dim)
        self.dynamic_proj = nn.Linear(dynamic_dim, hidden_dim)

        # ── Spatial encoder ──
        self.spatial = SpatialBlock(
            in_dim=hidden_dim, hidden_dim=hidden_dim,
            dropout=dropout, use_gat=use_gat, heads=gat_heads,
        )

        # ── Temporal encoder ──
        self.temporal = TemporalBlock(
            input_dim=hidden_dim, hidden_dim=hidden_dim,
            num_layers=2, dropout=dropout,
        )

        # ── Multi-Head Outputs ──
        # 1. Classification: raw flood logits (no Sigmoid — use BCEWithLogitsLoss)
        self.head_flood = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

        # 2. Hazard: continuous water depth (mm).
        #    Placeholder until depth labels exist; disabled in loss via w_mse=0.0.
        self.head_hazard = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

        # 3. Risk: human-impact score (prob × pop).
        #    Population is multiplied externally; placeholder until risk labels exist.
        #    Disabled in loss via w_risk=0.0.
        self.head_risk = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

        # 4. Graph-level: total flooded-hex count.
        #    Uses add-pool (not mean-pool) to preserve absolute scale,
        #    since the target is a raw count not a mean.
        self.head_graph = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ELU(),
            nn.Linear(32, 1),
        )

    def forward(self, x_static, x_dynamic_seq,
                edge_index, edge_attr=None, batch=None):
        """
        Parameters
        ----------
        x_static       : (N, static_dim)
        x_dynamic_seq  : (N, T, dynamic_dim)  or  (B, N, T, dynamic_dim)
        edge_index     : (2, E)
        edge_attr      : (E, 1)  optional slope weights
        batch          : (N,)   optional batch vector for graph-level pooling

        Returns
        -------
        dict with keys: flood_logits, flood_prob, hazard_mm, risk_score, graph_total
        """
        N = x_static.size(0)
        batched = x_dynamic_seq.dim() == 4
        B = x_dynamic_seq.size(0) if batched else 1

        # Project static features –> spatial GNN embedding
        h_static  = self.static_proj(x_static)                        # (N, H)
        h_spatial = self.spatial(h_static, edge_index, edge_attr)     # (N, H)

        # Fuse spatial embedding with dynamic features across the time window,
        # then encode the sequence with the GRU.
        if batched:
            _, _, T, _ = x_dynamic_seq.shape
            h_dynamic = self.dynamic_proj(x_dynamic_seq)               # (B, N, T, H)
            h_fused   = h_dynamic + h_spatial.unsqueeze(0).unsqueeze(2)  # (B, N, T, H)
            h_temp    = self.temporal(h_fused.reshape(B * N, T, -1)).reshape(B, N, -1)
        else:
            T = x_dynamic_seq.size(1)
            h_dynamic = self.dynamic_proj(x_dynamic_seq)               # (N, T, H)
            h_fused   = h_dynamic + h_spatial.unsqueeze(1)             # (N, T, H)
            h_temp    = self.temporal(h_fused)                         # (N, H)

        # ── Per-node heads ──
        flood_logits = self.head_flood(h_temp).squeeze(-1)  # (N,) or (B, N)
        flood_prob   = torch.sigmoid(flood_logits)          # for metrics / inference
        hazard_mm    = self.head_hazard(h_temp).squeeze(-1)
        risk_score   = self.head_risk(h_temp).squeeze(-1)

        # ── Graph-level head (add-pool preserves count scale) ──
        if batch is None:
            if batched:
                batch = torch.arange(B, dtype=torch.long,
                                     device=h_temp.device).repeat_interleave(N)
            else:
                batch = torch.zeros(N, dtype=torch.long, device=h_temp.device)
        h_pool = global_add_pool(
            h_temp.reshape(-1, h_temp.size(-1)).float(),
            batch,
        )  # (B, H)
        graph_total = self.head_graph(h_pool).squeeze(-1).float()      # (B,)

        return {
            "flood_logits": flood_logits,
            "flood_prob":   flood_prob,
            "hazard_mm":    hazard_mm,
            "risk_score":   risk_score,
            "graph_total":  graph_total,
        }


class UrbanFlowLoss(nn.Module):
    """
    Combined multi-task loss (Step 59).

    L_total = w_bce  * BCEWithLogits(flood_logits, y_flood)
             + w_mse  * MSE(hazard_mm,  y_hazard)   # set w_mse=0.0 until labels exist
            + w_risk * MSE(risk_score, y_risk)      # set w_risk=0.0 until labels exist
            + w_graph * MAE(graph_total, y_graph)

    Parameters
    ----------
    pos_weight : float – BCE weight applied to positive (flooded) samples.
                         Set dynamically per fold from the class-imbalance ratio.
    w_bce      : float – loss weight for the classification head (default 1.0)
    w_mse      : float – loss weight for the hazard depth head.  Pass 0.0 when
                         depth labels are not available (placeholder training).
    w_risk     : float – loss weight for the risk head.  Pass 0.0 when risk
                         labels are not available.
    w_graph    : float – loss weight for the graph-level count head (default 0.1)
    """

    def __init__(self, pos_weight: float = 20.0,
                 w_bce: float = 1.0, w_mse: float = 0.0,
                 w_risk: float = 0.0, w_graph: float = 0.1):
        super().__init__()
        self.mse  = nn.MSELoss()
        self.mae  = nn.L1Loss()
        self.pos_weight = pos_weight

        self.w_bce   = w_bce
        self.w_mse   = w_mse
        self.w_risk  = w_risk
        self.w_graph = w_graph

    def forward(self, preds: dict, targets: dict) -> torch.Tensor:
        # ── Weighted BCE with logits — numerically stable (log-sum-exp trick) ──
        # Use the native pos_weight parameter which broadcasts a single scalar
        # instead of constructing per-element weight tensors every call.
        flood_logits = preds["flood_logits"].float()
        flood_target = targets["flood_label"].float()
        pw = torch.tensor(
            [self.pos_weight], device=flood_logits.device, dtype=flood_logits.dtype
        )
        bce_loss = nn.functional.binary_cross_entropy_with_logits(
            flood_logits,
            flood_target,
            pos_weight=pw,
        )

        total = self.w_bce * bce_loss

        # Only compute auxiliary losses if the corresponding weight is non-zero,
        # skipping the MSE forward passes entirely while labels are unavailable.
        if self.w_mse > 0.0:
            total = total + self.w_mse * self.mse(
                preds["hazard_mm"], targets["hazard_mm"]
            )
        if self.w_risk > 0.0:
            total = total + self.w_risk * self.mse(
                preds["risk_score"], targets["risk_score"]
            )

        total = total + self.w_graph * self.mae(
            preds["graph_total"], targets["graph_total"]
        )
        return total
