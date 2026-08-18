# physics_curriculum.py

import torch
import torch.nn as nn
from torch.optim import Adam
import copy
import json
from pathlib import Path

def compute_sink_mask(elevation, edge_index):
    """elevation: (N,), edge_index: (2, E)"""
    src, dst = edge_index
    lower_neighbor = elevation[src] > elevation[dst]   # water flows from higher to lower
    has_lower_out = torch.zeros_like(elevation, dtype=torch.bool)
    # Use scatter_reduce to mark nodes that have at least one lower neighbor
    has_lower_out.scatter_reduce_(0, src, lower_neighbor, reduce='any', include_self=False)
    sink_mask = ~has_lower_out
    return sink_mask

def get_max_neighbor_preds(preds, edge_index):
    """preds: (B, N) or (N)"""
    src, dst = edge_index
    if preds.dim() == 2:
        B, N = preds.shape
        max_vals = torch.full_like(preds, -float('inf'))
        # Expand for batch
        src_exp = src.unsqueeze(0).expand(B, -1)          # (B, E)
        dst_exp = dst.unsqueeze(0).expand(B, -1)          # (B, E)
        # gather preds at src for each batch
        # flatten indices: (B*E)
        flat_idx = src_exp + (torch.arange(B, device=preds.device)*N).unsqueeze(1)  # (B, E)
        flat_preds = preds.reshape(-1)
        src_vals = flat_preds[flat_idx.reshape(-1)].reshape(B, -1)  # (B, E)
        # scatter max
        flat_dst = dst_exp.reshape(-1)
        flat_max = max_vals.reshape(-1)
        flat_max.scatter_reduce_(0, flat_dst, src_vals.reshape(-1), reduce='amax', include_self=False)
        max_vals = flat_max.reshape(B, N)
        # replace -inf with 0 (no neighbours)
        max_vals[~torch.isfinite(max_vals)] = 0.0
        return max_vals
    else:
        N = preds.shape[0]
        max_vals = torch.full_like(preds, -float('inf'))
        max_vals[dst] = torch.max(max_vals[dst], preds[src])
        max_vals[~torch.isfinite(max_vals)] = 0.0
        return max_vals

class PhysicsAwareUrbanFlowLoss(nn.Module):
    def __init__(self, base_loss, w_grav, w_mass, w_sink):
        super().__init__()
        self.base_loss = base_loss
        self.w_grav = w_grav
        self.w_mass = w_mass
        self.w_sink = w_sink

    def forward(self, preds, targets, edge_index, elevation, rainfall, sink_mask, max_neighbor_preds):
        base = self.base_loss(preds, targets, edge_index=edge_index, elevation=elevation)
        # preds["flood_prob"] is (B*N) or (N)
        p = preds["flood_prob"].float()
        if p.dim() == 1:
            p = p.unsqueeze(0)   # (1, N)
            B, N = 1, p.shape[1]
            rain = rainfall.unsqueeze(0) if rainfall.dim() == 1 else rainfall
            max_n = max_neighbor_preds.unsqueeze(0) if max_neighbor_preds.dim() == 1 else max_neighbor_preds
        else:
            B, N = p.shape
            rain = rainfall
            max_n = max_neighbor_preds

        src, dst = edge_index
        elev = elevation.float()
        total_phys = 0.0
        for b in range(B):
            pb = p[b]
            # Gravity
            delta_e = elev[src] - elev[dst]
            delta_p = pb[src] - pb[dst]
            l_grav = (torch.relu(delta_p) * torch.relu(delta_e)).mean()
            # Mass conservation
            l_mass = (torch.relu(pb - 0.1) * (rain[b] == 0).float()).mean()
            # Bathtub
            l_sink = (torch.relu(max_n[b] - pb) * sink_mask.float() * (rain[b] > 0).float()).mean()
            total_phys += self.w_grav * l_grav + self.w_mass * l_mass + self.w_sink * l_sink
        return base + total_phys / B

def run_physics_curriculum(
    model,
    train_loader,
    val_loader,
    x_static,
    edge_index,
    edge_attr,
    elevation,
    rainfall_idx,       # index in dynamic features for rainfall
    sink_mask,
    device,
    base_loss_fn,       # e.g., UrbanFlowLoss with desired settings
    experiments=None,
    max_epochs=15,
    patience=3,
    lr=1e-5,
    checkpoint_dir="physics_curriculum",
):
    if experiments is None:
        experiments = [
            {"name": "Gravity_Only", "weights": (0.1, 0.0, 0.0)},
            {"name": "Mass_Only",    "weights": (0.0, 0.1, 0.0)},
            {"name": "Sink_Only",    "weights": (0.0, 0.0, 0.1)},
            {"name": "Grav_Mass",    "weights": (0.1, 0.1, 0.0)},
            {"name": "Grav_Sink",    "weights": (0.1, 0.0, 0.1)},
            {"name": "Mass_Sink",    "weights": (0.0, 0.1, 0.1)},
            {"name": "Grand_Unified","weights": (0.1, 0.1, 0.1)}
        ]

    results = []
    best_overall = None
    best_loss = float('inf')

    # Save golden state once
    golden_state = copy.deepcopy(model.state_dict())

    for exp in experiments:
        print(f"\n🚀 Starting curriculum: {exp['name']}")
        w_grav, w_mass, w_sink = exp['weights']
        # Reset to golden weights
        model.load_state_dict(golden_state)
        model.to(device)
        model.train()

        # Prepare loss
        phys_loss = PhysicsAwareUrbanFlowLoss(
            base_loss=base_loss_fn,
            w_grav=w_grav,
            w_mass=w_mass,
            w_sink=w_sink
        )

        optimizer = Adam(model.parameters(), lr=lr)
        best_val_loss = float('inf')
        stale = 0

        for epoch in range(max_epochs):
            # --- Training ---
            model.train()
            total_train_loss = 0.0
            for batch_idx, (x_dyn, y_flood) in enumerate(train_loader):
                x_dyn = x_dyn.to(device)
                y_flood = y_flood.to(device)
                # x_dyn: (B, T, N, D) -> we need rainfall per node per batch
                # rainfall = x_dyn[:, -1, :, rainfall_idx]   # take last timestep? or average over window?
                # Better: use the current timestep's rainfall (the target timestep)
                # Since we have sequence, we can use the last frame of the window (time step t)
                rainfall = x_dyn[:, -1, :, rainfall_idx]  # (B, N)

                # Forward
                preds = model(x_static, x_dyn.permute(0,2,1,3), edge_index, edge_attr)
                preds = cast_prediction_dict(preds)  # ensure float32
                targets = build_targets(y_flood)

                # Compute max neighbor preds (using current batch predictions)
                flood_prob = preds["flood_prob"].reshape(x_dyn.size(0), x_static.size(0))
                max_n = get_max_neighbor_preds(flood_prob, edge_index)

                loss = phys_loss(preds, targets, edge_index, elevation, rainfall, sink_mask, max_n)

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                total_train_loss += loss.item()

            avg_train_loss = total_train_loss / len(train_loader)

            # --- Validation ---
            model.eval()
            total_val_loss = 0.0
            with torch.no_grad():
                for x_dyn, y_flood in val_loader:
                    x_dyn = x_dyn.to(device)
                    y_flood = y_flood.to(device)
                    rainfall = x_dyn[:, -1, :, rainfall_idx]  # (B, N)
                    preds = model(x_static, x_dyn.permute(0,2,1,3), edge_index, edge_attr)
                    preds = cast_prediction_dict(preds)
                    targets = build_targets(y_flood)
                    flood_prob = preds["flood_prob"].reshape(x_dyn.size(0), x_static.size(0))
                    max_n = get_max_neighbor_preds(flood_prob, edge_index)
                    loss = phys_loss(preds, targets, edge_index, elevation, rainfall, sink_mask, max_n)
                    total_val_loss += loss.item()
            avg_val_loss = total_val_loss / len(val_loader)

            print(f"  Epoch {epoch+1}/{max_epochs} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

            # Early stopping
            if avg_val_loss < best_val_loss - 1e-6:
                best_val_loss = avg_val_loss
                stale = 0
                # Save best model for this experiment
                torch.save(model.state_dict(), f"{checkpoint_dir}/pinn_{exp['name']}_best.pt")
            else:
                stale += 1
                if stale >= patience:
                    print(f"  Early stopping at epoch {epoch+1}")
                    break

        results.append({
            "experiment": exp['name'],
            "weights": exp['weights'],
            "best_val_loss": best_val_loss
        })
        if best_val_loss < best_loss:
            best_loss = best_val_loss
            best_overall = exp

    # Save results
    with open(f"{checkpoint_dir}/physics_curriculum_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\n🏆 Curriculum complete. Best overall:", best_overall)
    return results, best_overall