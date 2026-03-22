"""
UrbanFlow ST-GNN Model Architecture  (Steps 56-58)
───────────────────────────────────────────────────
Multi-headed Spatio-Temporal Graph Neural Network for
urban flood prediction.

🏗 Compute requirement:  **GPU (16 GB VRAM recommended)**

Architecture
────────────
  Static features ──┐
                     ├─▶ [ GCNConv × 2 ] ──▶ [ GRU ] ──▶ Multi-Head Output
  Dynamic features ──┘

Multi-Head Outputs
──────────────────
  1. Classification Head (Sigmoid)  → binary flood probability [0, 1]
  2. Hazard Head (Linear)           → standing water depth (mm)
  3. Risk Head (Linear)             → human-impact score (prob × pop)
  4. Graph Head (Mean Pool)         → city-wide flooded-hex count
"""

import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv, GATv2Conv, global_mean_pool


class SpatialBlock(nn.Module):
    """Two-layer GCN (or GATv2) message-passing encoder."""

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

    def forward(self, x, edge_index, edge_attr=None):
        """
        x          : (N, in_dim)
        edge_index : (2, E)
        edge_attr  : (E, 1) – slope weights (optional)
        """
        if self.use_gat:
            h = self.conv1(x, edge_index, edge_attr=edge_attr)
        else:
            h = self.conv1(x, edge_index)
        h = self.norm1(h)
        h = self.act(h)
        h = self.drop(h)

        if self.use_gat:
            h = self.conv2(h, edge_index, edge_attr=edge_attr)
        else:
            h = self.conv2(h, edge_index)
        h = self.norm2(h)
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
        out, _ = self.gru(x_seq)      # (B, T, D)
        return self.norm(out[:, -1, :])  # last timestep


class UrbanFlowSTGNN(nn.Module):
    """
    Complete multi-headed ST-GNN for urban flood prediction.

    Parameters
    ----------
    static_dim  : int – number of static features per hex
    dynamic_dim : int – number of dynamic features per timestep
    hidden_dim  : int – latent embedding size (default 128)
    seq_len     : int – GRU window length in hours (default 6)
    use_gat     : bool – use GATv2 instead of GCN for spatial block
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
        # 1. Classification: binary flood probability
        self.head_flood = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

        # 2. Hazard: continuous water depth (mm)
        self.head_hazard = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

        # 3. Risk: human-impact score (prob × pop) – population multiplied
        #    externally; this head learns a risk embedding
        self.head_risk = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

        # 4. Graph-level: total flooded-hex count (mean-pool → scalar)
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
        x_dynamic_seq  : (N, T, dynamic_dim) or (B, N, T, dynamic_dim)
        edge_index     : (2, E)
        edge_attr      : (E, 1) optional slope weights
        batch          : (N,) optional batch vector for graph-level pooling

        Returns
        -------
        dict with keys: flood_prob, hazard_mm, risk_score, graph_total
        """
        N = x_static.size(0)
        batched = x_dynamic_seq.dim() == 4
        B = x_dynamic_seq.size(0) if batched else 1

        # Project static features and pass through spatial GNN
        h_static = self.static_proj(x_static)            # (N, H)
        h_spatial = self.spatial(h_static, edge_index, edge_attr)  # (N, H)

        # For each timestep, fuse spatial embedding + dynamic features
        # then run through GRU
        if batched:
            _, _, T, _ = x_dynamic_seq.shape
            h_dynamic = self.dynamic_proj(x_dynamic_seq)               # (B, N, T, H)
            h_fused = h_dynamic + h_spatial.unsqueeze(0).unsqueeze(2) # (B, N, T, H)
            h_temp = self.temporal(h_fused.reshape(B * N, T, -1)).reshape(B, N, -1)
        else:
            T = x_dynamic_seq.size(1)
            h_dynamic = self.dynamic_proj(x_dynamic_seq)     # (N, T, H)

            # Add spatial context to every timestep
            h_fused = h_dynamic + h_spatial.unsqueeze(1)     # (N, T, H)

            # Temporal encoding
            h_temp = self.temporal(h_fused)                  # (N, H)

        # ── Heads ──
        flood_prob  = self.head_flood(h_temp).squeeze(-1)   # (N,)
        hazard_mm   = self.head_hazard(h_temp).squeeze(-1)  # (N,)
        risk_score  = self.head_risk(h_temp).squeeze(-1)    # (N,)

        # Graph-level aggregation
        if batch is None:
            if batched:
                batch = torch.arange(B, dtype=torch.long, device=h_temp.device).repeat_interleave(N)
            else:
                batch = torch.zeros(N, dtype=torch.long, device=h_temp.device)
        h_pool = global_mean_pool(h_temp.reshape(-1, h_temp.size(-1)), batch)  # (B, H)
        graph_total = self.head_graph(h_pool).squeeze(-1)   # (B,)

        return {
            "flood_prob":  flood_prob,
            "hazard_mm":   hazard_mm,
            "risk_score":  risk_score,
            "graph_total": graph_total,
        }


class UrbanFlowLoss(nn.Module):
    """
    Combined multi-task loss (Step 59).

    L_total = w_bce * WeightedBCE(flood_prob, y_flood)
            + w_mse * MSE(hazard_mm, y_hazard)
            + w_risk * MSE(risk_score, y_risk)
            + w_graph * MAE(graph_total, y_graph)
    """

    def __init__(self, pos_weight: float = 20.0,
                 w_bce: float = 1.0, w_mse: float = 1.0,
                 w_risk: float = 1.0, w_graph: float = 0.1):
        super().__init__()
        self.bce = nn.BCELoss(
            weight=None  # per-sample weighting handled below
        )
        self.mse  = nn.MSELoss()
        self.mae  = nn.L1Loss()
        self.pos_weight = pos_weight

        self.w_bce   = w_bce
        self.w_mse   = w_mse
        self.w_risk  = w_risk
        self.w_graph = w_graph

    def forward(self, preds: dict, targets: dict) -> torch.Tensor:
        # Weighted BCE — punish missed floods heavily
        weight = torch.where(
            targets["flood_label"] == 1,
            torch.tensor(self.pos_weight, device=targets["flood_label"].device),
            torch.tensor(1.0, device=targets["flood_label"].device),
        )
        bce_loss = nn.functional.binary_cross_entropy(
            preds["flood_prob"], targets["flood_label"].float(),
            weight=weight,
        )

        mse_loss = self.mse(preds["hazard_mm"], targets["hazard_mm"])
        risk_loss = self.mse(preds["risk_score"], targets["risk_score"])
        graph_loss = self.mae(preds["graph_total"], targets["graph_total"])

        return (self.w_bce * bce_loss
                + self.w_mse * mse_loss
                + self.w_risk * risk_loss
                + self.w_graph * graph_loss)
