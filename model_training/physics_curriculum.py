# physics_curriculum.py

import sys
import torch
import torch.nn as nn
from torch.optim import Adam
import copy
import json
from pathlib import Path
from typing import Optional

# THE FIX: Import standard tqdm (not auto) to bypass the missing Jupyter widgets
from tqdm import tqdm

from model_training.train_gnn import build_targets, calculate_physics_violation_rate


def compute_sink_mask(elevation, edge_index):
    """elevation: (N,), edge_index: (2, E)"""
    src, dst = edge_index
    lower_neighbor = (elevation[src] > elevation[dst]).float()   
    has_lower_out = torch.zeros_like(elevation, dtype=torch.float32)
    has_lower_out = has_lower_out.scatter_reduce(0, src, lower_neighbor, reduce='amax', include_self=False)
    return (has_lower_out == 0.0)


def get_max_neighbor_preds(preds, edge_index):
    """preds: (B, N) or (N)"""
    src, dst = edge_index
    if preds.dim() == 2:
        B, N = preds.shape
        src_vals = preds[:, src]  # (B, E)
        dst_expanded = dst.unsqueeze(0).expand(B, -1)  # (B, E)
        init_val = torch.zeros_like(preds)  # (B, N)
        max_vals = init_val.scatter_reduce(1, dst_expanded, src_vals, reduce='amax', include_self=True)
        return max_vals
    else:
        N = preds.shape[0]
        src_vals = preds[src]  # (E,)
        init_val = torch.zeros_like(preds)  # (N,)
        max_vals = init_val.scatter_reduce(0, dst, src_vals, reduce='amax', include_self=True)
        return max_vals


def compute_quick_classification_metrics(all_preds, all_labels, edge_index=None, elevation=None):
    """
    Physics-invariant classification metrics (f1@0.5, precision, recall, CSI, FAR)
    plus physics-violation-rate, computed the same way as train_gnn.py's
    eval_epoch(). Deliberately separate from the raw loss value, since
    different physics-weight combinations add a different NUMBER of penalty
    terms to the total loss -- comparing raw avg_val_loss across experiments
    with different (w_grav, w_mass, w_sink) is comparing objectives that
    aren't the same shape, not a fair "which model predicts floods better"
    comparison. These metrics are.
    """
    pred_cls = (all_preds >= 0.5).float()
    all_labels_bin = (all_labels > 0).float()
    tp = ((pred_cls == 1) & (all_labels_bin == 1)).sum().item()
    fp = ((pred_cls == 1) & (all_labels_bin == 0)).sum().item()
    fn = ((pred_cls == 0) & (all_labels_bin == 1)).sum().item()
    precision = tp / (tp + fp + 1e-9)
    recall = tp / (tp + fn + 1e-9)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)
    csi = tp / (tp + fp + fn + 1e-9)
    far = fp / (tp + fp + 1e-9)

    phys_viol = float("nan")
    if edge_index is not None and elevation is not None:
        num_nodes = elevation.numel()
        if all_preds.numel() % num_nodes == 0:
            preds_2d = all_preds.reshape(-1, num_nodes)
            phys_viol = calculate_physics_violation_rate(
                preds_2d.mean(dim=0).to(edge_index.device), edge_index, elevation, margin=0.1
            )

    return {
        "f1_at_0_5": f1,
        "precision": precision,
        "recall": recall,
        "csi": csi,
        "far": far,
        "phys_viol": phys_viol,
    }


class PhysicsAwareUrbanFlowLoss(nn.Module):
    def __init__(self, base_loss, w_grav, w_mass, w_sink):
        super().__init__()
        self.base_loss = base_loss
        self.w_grav = w_grav
        self.w_mass = w_mass
        self.w_sink = w_sink

    def forward(self, preds, targets, edge_index, elevation, rainfall, sink_mask, max_neighbor_preds):
        # targets must be the dict shape UrbanFlowLoss expects (flood_label/
        # hazard_mm/risk_score/graph_total), built via build_targets(y_flood)
        # at the call site -- passing the raw y_flood tensor here will crash
        # inside self.base_loss with `targets["flood_label"]` on a plain tensor.
        base = self.base_loss(preds, targets, edge_index=edge_index, elevation=elevation)

        p = preds["flood_prob"].float() if isinstance(preds, dict) else preds.float()

        N = elevation.size(0)
        p = p.reshape(-1, N)
        B = p.size(0)

        rain = rainfall.reshape(B, N) if rainfall.dim() == 1 else rainfall
        max_n = max_neighbor_preds.reshape(B, N) if max_neighbor_preds.dim() == 1 else max_neighbor_preds

        src, dst = edge_index
        elev = elevation.float()

        # Rule 1: Gravity
        delta_e = (elev[src] - elev[dst]).unsqueeze(0)  # (1, E)
        delta_p = p[:, src] - p[:, dst]                 # (B, E)
        l_grav = (torch.relu(delta_p) * torch.relu(delta_e)).mean()

        # Rule 2: Mass Conservation
        l_mass = (torch.relu(p - 0.1) * (rain == 0).float()).mean()

        # Rule 3: Bathtub Sinks
        l_sink = (torch.relu(max_n - p) * sink_mask.unsqueeze(0).float() * (rain > 0).float()).mean()

        total_phys = (self.w_grav * l_grav) + (self.w_mass * l_mass) + (self.w_sink * l_sink)
        # Return the components too so callers can log raw magnitudes without
        # re-deriving them -- useful for checking whether a weight like 0.1 is
        # actually comparable in scale to the base classification loss before
        # committing to a full run.
        components = {
            "base": base.detach().item() if hasattr(base, "item") else float(base),
            "l_grav": l_grav.detach().item(),
            "l_mass": l_mass.detach().item(),
            "l_sink": l_sink.detach().item(),
        }
        return base + total_phys, components


class HydrodynamicContinuityLoss(nn.Module):
    def __init__(self, num_losses=3, alpha=1.5):
        super().__init__()
        self.alpha = alpha
        self.num_losses = num_losses
        self.weights = nn.Parameter(torch.ones(num_losses, dtype=torch.float32))

    def forward(
        self,
        vol_seq: torch.Tensor,
        target_vol: torch.Tensor,
        runoff_seq: torch.Tensor,
        edge_index: torch.Tensor,
        elevation: torch.Tensor,
    ):
        B, T, N = vol_seq.shape
        src, dst = edge_index

        l_base = nn.functional.smooth_l1_loss(vol_seq[:, -1, :], target_vol)

        delta_vol = vol_seq[:, 1:, :] - vol_seq[:, :-1, :]
        elev_diff = torch.relu(elevation[src] - elevation[dst]).unsqueeze(0)
        flow_in = torch.zeros(B, T - 1, N, device=vol_seq.device, dtype=vol_seq.dtype)
        vol_src = vol_seq[:, :-1, src]
        flow_rates = vol_src * elev_diff * 0.1
        flow_in.index_add_(2, dst, flow_rates)

        mass_residual = delta_vol - (runoff_seq[:, 1:, :] + flow_in)
        l_mass = torch.abs(mass_residual).mean()

        vol_diff = vol_seq[:, -1, src] - vol_seq[:, -1, dst]
        l_grav = (torch.relu(vol_diff) * torch.relu(elev_diff)).mean()

        return torch.stack([l_base, l_mass, l_grav])


def run_dual_pass_gradnorm_curriculum(
    model,
    train_loader,
    val_loader,
    x_static,
    edge_index,
    edge_attr=None,
    edge_type=None,
    elevation=None,
    rainfall_idx=None,
    device="cuda",      # <--- Ensure this has a default!
    max_epochs=15,      # <--- Ensure this has a default!
    lr_model=1e-5,      # <--- Ensure this has a default!
    lr_weights=1e-3     # <--- Ensure this has a default!
):
    loss_fn = HydrodynamicContinuityLoss(num_losses=3, alpha=1.5).to(device)

    opt_model = torch.optim.Adam(model.parameters(), lr=lr_model)
    opt_weights = torch.optim.Adam([loss_fn.weights], lr=lr_weights)
    shared_layer = model.spatial_blocks[-1].conv2
    shared_param = next((p for p in shared_layer.parameters() if p.requires_grad), None)
    if shared_param is None:
        raise RuntimeError("Could not locate a trainable shared parameter for GradNorm.")

    model.train()
    for epoch in range(max_epochs):
        for batch_idx, (x_dyn, y_vol) in enumerate(train_loader):
            x_dyn = x_dyn.to(device, dtype=torch.float32)
            y_vol = y_vol.to(device, dtype=torch.float32)

            B, T, N, D = x_dyn.shape
            runoff_seq = x_dyn[:, :, :, rainfall_idx]

            opt_model.zero_grad()
            opt_weights.zero_grad()

            preds = model(x_static, x_dyn.permute(0, 2, 1, 3), edge_index, edge_attr, edge_type=edge_type)
            vol_pred = preds.get("water_volume", preds.get("hazard_mm")).reshape(B, N)
            vol_seq = vol_pred.unsqueeze(1).repeat(1, T, 1)

            task_losses = loss_fn(vol_seq, y_vol, runoff_seq, edge_index, elevation)

            weighted_task_loss = torch.sum(loss_fn.weights.detach() * task_losses)
            weighted_task_loss.backward(retain_graph=True)

            grad_norms = []
            for i in range(loss_fn.num_losses):
                g = torch.autograd.grad(task_losses[i], shared_param, retain_graph=True)[0]
                grad_norms.append(torch.norm(g * loss_fn.weights[i], p=2))

            grad_norms = torch.stack(grad_norms)
            mean_grad_norm = grad_norms.mean().detach()

            if not hasattr(loss_fn, "initial_losses"):
                loss_fn.initial_losses = task_losses.detach()

            loss_ratios = task_losses.detach() / loss_fn.initial_losses
            target_norms = mean_grad_norm * ((loss_ratios / loss_ratios.mean()) ** loss_fn.alpha)
            l_gradnorm = nn.functional.l1_loss(grad_norms, target_norms.detach())

            opt_weights.zero_grad()
            grad_weights = torch.autograd.grad(l_gradnorm, loss_fn.weights, retain_graph=False)[0]
            loss_fn.weights.grad = grad_weights
            opt_weights.step()

            opt_model.step()

            with torch.no_grad():
                normalize_factor = loss_fn.num_losses / loss_fn.weights.sum()
                loss_fn.weights.data.mul_(normalize_factor)

    return model


def run_physics_curriculum(
    # --- 1. NON-DEFAULT ARGUMENTS FIRST ---
    model,
    train_loader,
    val_loader,
    x_static,
    edge_index,
    edge_attr,
    elevation,
    sink_mask,
    base_loss_fn,
    
    # --- 2. DEFAULT ARGUMENTS SECOND ---
    edge_type=None,
    rainfall_idx=None,       
    device="cuda",                       # <--- Fixed the missing quote here!
    experiments=None,
    max_epochs=15,
    patience=3,
    lr=1e-5,
    checkpoint_dir="physics_curriculum",
    grad_accum_steps=4,
    diagnostic_batches=3,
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

    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)

    results = []
    # Track "best" separately by raw loss (legacy behavior) and by CSI (the
    # physics-invariant metric). These can disagree -- that disagreement is
    # itself the signal that raw loss isn't a fair comparator across
    # differently-weighted experiments.
    best_overall_by_loss = None
    best_loss = float('inf')
    best_overall_by_csi = None
    best_csi = -float('inf')
    golden_state = copy.deepcopy(model.state_dict())

    scaler = torch.amp.GradScaler('cuda')

    for exp in experiments:
        print(f"\n🚀 Starting curriculum stage: {exp['name']}", flush=True)
        w_grav, w_mass, w_sink = exp['weights']
        
        model.load_state_dict(golden_state)
        model.to(device)

        phys_loss = PhysicsAwareUrbanFlowLoss(base_loss_fn, w_grav, w_mass, w_sink)
        optimizer = Adam(model.parameters(), lr=lr)
        
        best_val_loss = float('inf')
        best_val_metrics = None
        stale = 0

        for epoch in range(max_epochs):
            # --- Training ---
            model.train()
            total_train_loss = 0.0
            optimizer.zero_grad(set_to_none=True)
            
            # THE FIX: Force standard text output via sys.stdout
            train_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{max_epochs} [Train]", leave=False, file=sys.stdout)
            
            for batch_idx, (x_dyn, y_flood) in enumerate(train_pbar):
                x_dyn = x_dyn.to(device, dtype=torch.float32)
                y_flood = y_flood.to(device, dtype=torch.float32)
                rainfall = x_dyn[:, -1, :, rainfall_idx]  

                with torch.amp.autocast('cuda'):
                    preds = model(x_static, x_dyn.permute(0,2,1,3), edge_index, edge_attr, edge_type=edge_type)
                
                if not isinstance(preds, dict):
                    preds = {"flood_prob": preds.float()}
                else:
                    preds = {k: v.float() for k, v in preds.items()}
                    
                flood_prob = preds["flood_prob"].reshape(x_dyn.size(0), x_static.size(0))
                max_n = get_max_neighbor_preds(flood_prob, edge_index)

                targets = build_targets(y_flood)
                loss, components = phys_loss(preds, targets, edge_index, elevation, rainfall, sink_mask, max_n)
                if epoch == 0 and batch_idx < diagnostic_batches:
                    print(f"    [diagnostic] batch {batch_idx}: base={components['base']:.5f} "
                          f"l_grav={components['l_grav']:.5f} l_mass={components['l_mass']:.5f} "
                          f"l_sink={components['l_sink']:.5f} "
                          f"(weighted: grav={w_grav*components['l_grav']:.5f}, "
                          f"mass={w_mass*components['l_mass']:.5f}, sink={w_sink*components['l_sink']:.5f})",
                          flush=True)
                loss = loss / grad_accum_steps

                scaler.scale(loss).backward()

                if ((batch_idx + 1) % grad_accum_steps == 0) or ((batch_idx + 1) == len(train_loader)):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)

                total_train_loss += (loss.item() * grad_accum_steps)
                
                # Update live progress bar
                train_pbar.set_postfix({"loss": f"{loss.item() * grad_accum_steps:.4f}"})

            avg_train_loss = total_train_loss / len(train_loader)

            # --- Validation ---
            model.eval()
            total_val_loss = 0.0
            val_preds_all = []
            val_labels_all = []
            
            # THE FIX: Force standard text output via sys.stdout
            val_pbar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{max_epochs} [Val]", leave=False, file=sys.stdout)
            
            with torch.no_grad():
                for x_dyn, y_flood in val_pbar:
                    x_dyn = x_dyn.to(device, dtype=torch.float32)
                    y_flood = y_flood.to(device, dtype=torch.float32)
                    rainfall = x_dyn[:, -1, :, rainfall_idx]  
                    
                    with torch.amp.autocast('cuda'):
                        preds = model(x_static, x_dyn.permute(0,2,1,3), edge_index, edge_attr, edge_type=edge_type)
                        
                    if not isinstance(preds, dict):
                        preds = {"flood_prob": preds.float()}
                    else:
                        preds = {k: v.float() for k, v in preds.items()}
                        
                    flood_prob = preds["flood_prob"].reshape(x_dyn.size(0), x_static.size(0))
                    max_n = get_max_neighbor_preds(flood_prob, edge_index)
                    targets = build_targets(y_flood)
                    loss, _ = phys_loss(preds, targets, edge_index, elevation, rainfall, sink_mask, max_n)
                        
                    total_val_loss += loss.item()
                    val_pbar.set_postfix({"loss": f"{loss.item():.4f}"})
                    val_preds_all.append(preds["flood_prob"].detach().clamp(0.0, 1.0).reshape(-1).cpu())
                    val_labels_all.append(y_flood.reshape(-1).cpu())
                    
            avg_val_loss = total_val_loss / len(val_loader)
            val_metrics = compute_quick_classification_metrics(
                torch.cat(val_preds_all), torch.cat(val_labels_all),
                edge_index=edge_index, elevation=elevation,
            )

            print(f"  Epoch {epoch+1}/{max_epochs} | Train Loss: {avg_train_loss:.4f} | "
                  f"Val Loss: {avg_val_loss:.4f} | f1@0.5={val_metrics['f1_at_0_5']:.4f} | "
                  f"csi={val_metrics['csi']:.4f} | far={val_metrics['far']:.4f} | "
                  f"phys_viol={val_metrics['phys_viol']:.4f}", flush=True)

            if avg_val_loss < best_val_loss - 1e-6:
                best_val_loss = avg_val_loss
                best_val_metrics = val_metrics
                stale = 0
                torch.save(model.state_dict(), f"{checkpoint_dir}/pinn_{exp['name']}_best.pt")
            else:
                stale += 1
                if stale >= patience:
                    print(f"  Early stopping at epoch {epoch+1}", flush=True)
                    break

        results.append({
            "experiment": exp['name'],
            "weights": exp['weights'],
            "best_val_loss": best_val_loss,
            "metrics_at_best_loss_epoch": best_val_metrics,
        })
        if best_val_loss < best_loss:
            best_loss = best_val_loss
            best_overall_by_loss = exp
        if best_val_metrics is not None and best_val_metrics["csi"] > best_csi:
            best_csi = best_val_metrics["csi"]
            best_overall_by_csi = exp

    with open(f"{checkpoint_dir}/physics_curriculum_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    print("\n🏆 Curriculum complete.")
    print(f"   Best by raw val loss (NOT physics-invariant -- experiments with more "
          f"active penalty terms structurally tend toward different loss scales): "
          f"{best_overall_by_loss}")
    print(f"   Best by CSI (physics-invariant classification metric): {best_overall_by_csi}")
    if best_overall_by_loss != best_overall_by_csi:
        print("   ⚠️  These disagree -- inspect physics_curriculum_results.json before "
              "picking a winner. Recommend using the CSI-selected configuration.")
    return results, best_overall_by_csi, best_overall_by_loss
