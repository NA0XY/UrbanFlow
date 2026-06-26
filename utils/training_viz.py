"""

UrbanFlow Visualization Utilities

─────────────────────────────────

Functions for plotting and exporting Spatio-Temporal GNN outputs,

as well as rendering the HTML training dashboard.

"""



import html

import json

import os

from pathlib import Path

from typing import Dict, List, Optional



import torch

import networkx as nx

import matplotlib.pyplot as plt

import numpy as np

import pandas as pd

from matplotlib.collections import LineCollection



try:

    import pydeck as pdk

except Exception:  # pragma: no cover - optional dependency at runtime

    pdk = None



try:

    import h3

except Exception:  # pragma: no cover - optional dependency at runtime

    h3 = None





# ─────────────────────────────────────────────────────────

# 1. GNN SPATIAL GRAPH VISUALIZATION (New)

# ─────────────────────────────────────────────────────────



def save_gnn_spatial_graph(
    edge_index: torch.Tensor,
    flood_probs: torch.Tensor,
    epoch: int,
    save_dir: str,
    max_nodes: int = 1500,
    hex_ids: Optional[list[str]] = None,
):

    """
    Save a spatial prediction visual.

    Prefer a true geographic H3 layout when hex ids are available. Fall back to
    a graph-topology layout only when geographic metadata is unavailable.
    """

    os.makedirs(save_dir, exist_ok=True)
    num_nodes = min(flood_probs.size(0), max_nodes)
    sub_probs = flood_probs[:num_nodes].detach().cpu().numpy()
    save_path = os.path.join(save_dir, f"gnn_spatial_epoch_{epoch:03d}.png")

    if hex_ids is not None and h3 is not None and len(hex_ids) >= num_nodes:
        print("    Rendering geographic H3 layout for spatial predictions...", flush=True)
        sub_hex_ids = list(hex_ids[:num_nodes])
        centers = np.asarray([h3.cell_to_latlng(cell) for cell in sub_hex_ids], dtype=float)
        latitudes = centers[:, 0]
        longitudes = centers[:, 1]

        fig, ax = plt.subplots(figsize=(12, 12), facecolor="#0d1117")
        ax.set_facecolor("#0d1117")

        if edge_index is not None:
            src, dst = edge_index[0], edge_index[1]
            mask = (src < num_nodes) & (dst < num_nodes)
            sub_edges = edge_index[:, mask].cpu().numpy().T
            edge_lines = [
                ((longitudes[u], latitudes[u]), (longitudes[v], latitudes[v]))
                for u, v in sub_edges
            ]
            if edge_lines:
                lc = LineCollection(
                    edge_lines,
                    colors="#25303a",
                    linewidths=0.25,
                    alpha=0.18,
                    zorder=1,
                )
                ax.add_collection(lc)

        scatter = ax.scatter(
            longitudes,
            latitudes,
            c=sub_probs,
            cmap="inferno",
            s=28,
            alpha=0.95,
            zorder=2,
            edgecolors="black",
            linewidths=0.25,
        )

        plt.colorbar(scatter, label="AI Predicted Flood Probability", shrink=0.7)
        plt.title(f"GNN Geographic Flood Predictions - Epoch {epoch}", color="white", fontsize=16)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("Longitude", color="#9fb3c8")
        ax.set_ylabel("Latitude", color="#9fb3c8")
        ax.tick_params(colors="#7f93a6")
        for spine in ax.spines.values():
            spine.set_color("#33414d")

        plt.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="#0d1117")
        plt.close()

        if pdk is not None:
            try:
                save_geographic_h3_map(sub_hex_ids, sub_probs, epoch, save_dir)
            except Exception as exc:
                print(f"    Could not save interactive H3 map: {exc}", flush=True)

        print(f"    Saved geographic spatial visualization to {save_path}", flush=True)
        return

    src, dst = edge_index[0], edge_index[1]
    mask = (src < num_nodes) & (dst < num_nodes)
    sub_edges = edge_index[:, mask].cpu().numpy().T

    G = nx.DiGraph()
    G.add_nodes_from(range(num_nodes))
    G.add_edges_from(sub_edges)

    print("    Calculating graph layout fallback (geographic hex ids unavailable)...", flush=True)
    pos = nx.kamada_kawai_layout(G)

    fig, ax = plt.subplots(figsize=(12, 12), facecolor="#0d1117")
    ax.set_facecolor("#0d1117")

    edge_lines = [(pos[u], pos[v]) for u, v in G.edges()]
    lc = LineCollection(edge_lines, colors="#30363d", linewidths=0.5, alpha=0.4, zorder=1)
    ax.add_collection(lc)

    x_vals = [pos[i][0] for i in range(num_nodes)]
    y_vals = [pos[i][1] for i in range(num_nodes)]
    scatter = ax.scatter(
        x_vals,
        y_vals,
        c=sub_probs,
        cmap="inferno",
        s=35,
        alpha=0.9,
        zorder=2,
        edgecolors="black",
        linewidths=0.5,
    )

    plt.colorbar(scatter, label="AI Predicted Flood Probability", shrink=0.7)
    plt.title(f"GNN Spatial Message Passing - Epoch {epoch}", color="white", fontsize=16)
    plt.axis("off")
    plt.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="#0d1117")
    plt.close()
    print(f"    Saved fallback graph visualization to {save_path}", flush=True)





# ─────────────────────────────────────────────────────────

# 2. HTML TRAINING DASHBOARD (Original)

# ─────────────────────────────────────────────────────────



def _safe_load_json(path: Path) -> Dict:

    if not path.exists():

        return {}

    try:

        return json.loads(path.read_text(encoding="utf-8"))

    except Exception:

        return {}





def _safe_load_jsonl(path: Path) -> List[Dict]:

    if not path.exists():

        return []

    records = []

    try:

        for line in path.read_text(encoding="utf-8").splitlines():

            line = line.strip()

            if not line:

                continue

            try:

                records.append(json.loads(line))

            except Exception:

                continue

    except Exception:

        return []

    return records





def _fmt_metric(value: Optional[float], digits: int = 4) -> str:

    if value is None:

        return "--"

    try:

        return f"{float(value):.{digits}f}"

    except Exception:

        return "--"





def _sparkline_path(values: List[float], width: int, height: int, padding: int = 8) -> str:

    if not values:

        mid = height / 2

        return f"M {padding:.1f} {mid:.1f} L {width - padding:.1f} {mid:.1f}"

    if len(values) == 1:

        y = height / 2

        x = width / 2

        return f"M {x:.1f} {y:.1f} L {x + 0.1:.1f} {y:.1f}"

    min_v = min(values)

    max_v = max(values)

    span = max(max_v - min_v, 1e-9)

    pts = []

    for idx, value in enumerate(values):

        x = padding + idx * ((width - 2 * padding) / max(1, len(values) - 1))

        norm = (value - min_v) / span

        y = height - padding - norm * (height - 2 * padding)

        pts.append(f"{x:.1f},{y:.1f}")

    return "M " + " L ".join(pts)





def summarize_training_state(resume_dir: Path) -> Dict:

    resume_state = _safe_load_json(resume_dir / "resume_state.json")

    records = _safe_load_jsonl(resume_dir / "training_runtime_log.jsonl")

    checkpoints_dir = resume_dir / "checkpoints"

    checkpoint_count = len(list(checkpoints_dir.glob("fold_*.pt"))) if checkpoints_dir.exists() else 0

    latest_checkpoint = None

    if checkpoints_dir.exists():

        pts = sorted(checkpoints_dir.glob("fold_*.pt"))

        if pts:

            latest_checkpoint = pts[-1].name



    last_event = records[-1] if records else {}

    epoch_events = [r for r in records if r.get("event") == "epoch_checkpoint_saved"]

    recent_epochs = epoch_events[-12:]

    batch_events = [r for r in records if r.get("event") == "batch_progress"]

    last_batch = batch_events[-1] if batch_events else {}

    oom_events = [r for r in records if r.get("event") == "cuda_oom_retry"]

    early_stop_events = [r for r in records if r.get("event") == "early_stop_triggered"]



    total_epochs = last_batch.get("total_epochs") or resume_state.get("config", {}).get("epochs", 0)

    next_epoch = int(resume_state.get("next_epoch", 1) or 1)

    current_epoch = min(next_epoch, total_epochs) if total_epochs else next_epoch

    phase = last_batch.get("phase", "waiting")

    batch_idx = int(last_batch.get("batch_idx", 0) or 0)

    num_batches = int(last_batch.get("num_batches", 0) or 0)

    batch_progress = (batch_idx / num_batches) if num_batches else 0.0

    epoch_progress = (current_epoch / total_epochs) if total_epochs else 0.0



    val_f1_values = [float(r.get("f1")) for r in recent_epochs if r.get("f1") is not None]

    train_loss_values = [float(r.get("train_loss")) for r in recent_epochs if r.get("train_loss") is not None]

    val_loss_values = [float(r.get("val_loss")) for r in recent_epochs if r.get("val_loss") is not None]



    last_epoch = recent_epochs[-1] if recent_epochs else {}



    return {

        "run_id": resume_state.get("run_id", "pending"),

        "status": resume_state.get("status", "waiting"),

        "current_fold_idx": int(resume_state.get("current_fold_idx", 0)),

        "next_epoch": next_epoch,

        "total_epochs": int(total_epochs or 0),

        "batch_size": resume_state.get("batch_size", "n/a"),

        "best_f1": resume_state.get("best_f1"),

        "stale_epochs": int(resume_state.get("stale_epochs", 0) or 0),

        "last_event": last_event.get("event", "no-events"),

        "last_phase": phase,

        "last_batch_idx": batch_idx,

        "last_num_batches": num_batches,

        "batch_progress": batch_progress,

        "epoch_progress": epoch_progress,

        "last_f1": last_epoch.get("f1"),

        "last_train_loss": last_epoch.get("train_loss"),

        "last_val_loss": last_epoch.get("val_loss"),

        "checkpoint_count": checkpoint_count,

        "latest_checkpoint": latest_checkpoint or "none",

        "recent_f1": val_f1_values,

        "recent_train_loss": train_loss_values,

        "recent_val_loss": val_loss_values,

        "oom_count": len(oom_events),

        "early_stop_count": len(early_stop_events),

    }





def render_training_dashboard_html(summary: Dict, resources: Dict, label: str = "UrbanFlow Training Dashboard") -> str:

    gpu_util = float(resources.get("gpu_util") or 0)

    cpu_util = float(resources.get("cpu_percent") or 0)

    ram_percent = float(resources.get("ram_percent") or 0)

    fold_number = summary.get("current_fold_idx", 0) + 1

    epoch_number = summary.get("next_epoch", 1)

    total_epochs = summary.get("total_epochs", 0)

    phase = str(summary.get("last_phase", "waiting")).upper()

    batch_idx = summary.get("last_batch_idx", 0)

    num_batches = summary.get("last_num_batches", 0)

    batch_progress = max(0.0, min(1.0, float(summary.get("batch_progress", 0.0))))

    epoch_progress = max(0.0, min(1.0, float(summary.get("epoch_progress", 0.0))))



    run_id = html.escape(str(summary.get("run_id", "pending")))

    event_label = html.escape(str(summary.get("last_event", "no-events")).replace("_", " "))

    checkpoint_label = html.escape(str(summary.get("latest_checkpoint", "none")))



    cards = [

        ("Status", str(summary.get("status", "waiting"))),

        ("Fold", str(fold_number)),

        ("Epoch", f"{epoch_number}/{total_epochs or '--'}"),

        ("Phase", phase),

        ("Batch", f"{batch_idx}/{num_batches or '--'}"),

        ("Batch Size", str(summary.get("batch_size", "n/a"))),

        ("Best F1", _fmt_metric(summary.get("best_f1"))),

        ("Stale Epochs", str(summary.get("stale_epochs", 0))),

        ("Last F1", _fmt_metric(summary.get("last_f1"))),

        ("Train Loss", _fmt_metric(summary.get("last_train_loss"))),

        ("Val Loss", _fmt_metric(summary.get("last_val_loss"))),

        ("OOM Retries", str(summary.get("oom_count", 0))),

    ]

    card_html = "".join(

        f"<div class='uf-card'><div class='uf-card-label'>{html.escape(k)}</div><div class='uf-card-value'>{html.escape(v)}</div></div>"

        for k, v in cards

    )



    f1_path = _sparkline_path(summary.get("recent_f1", []), 340, 120)

    train_loss_path = _sparkline_path(summary.get("recent_train_loss", []), 340, 120)

    val_loss_path = _sparkline_path(summary.get("recent_val_loss", []), 340, 120)

    progress_offset = 339.29 * (1.0 - epoch_progress)

    batch_wave_x = 90 + batch_progress * 520



    return f"""

<div class="uf-wrap">

  <style>

    .uf-wrap {{

      --bg0: #07131d;

      --bg1: #102130;

      --cyan: #67e8f9;

      --amber: #f59e0b;

      --mint: #5eead4;

      --red: #fb7185;

      --text: #eef7ff;

      --muted: #88a8bd;

      --glass: rgba(7, 19, 29, 0.74);

      color: var(--text);

      background:

        radial-gradient(circle at top left, rgba(103,232,249,0.16), transparent 22%),

        radial-gradient(circle at 85% 20%, rgba(94,234,212,0.10), transparent 18%),

        radial-gradient(circle at bottom right, rgba(245,158,11,0.14), transparent 28%),

        linear-gradient(145deg, var(--bg0), var(--bg1));

      border-radius: 24px;

      padding: 18px;

      border: 1px solid rgba(136,168,189,0.18);

      box-shadow: 0 18px 70px rgba(0,0,0,0.34);

      font-family: "Segoe UI", "Trebuchet MS", sans-serif;

    }}

    .uf-head {{

      display: flex;

      justify-content: space-between;

      align-items: baseline;

      gap: 16px;

      margin-bottom: 16px;

    }}

    .uf-sub {{ color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: 0.16em; }}

    .uf-title {{ font-size: 24px; font-weight: 700; letter-spacing: 0.03em; }}

    .uf-grid {{ display: grid; grid-template-columns: 1.4fr 1fr; gap: 16px; }}

    .uf-panel {{

      background: var(--glass);

      border: 1px solid rgba(136,168,189,0.16);

      border-radius: 18px;

      padding: 14px;

      backdrop-filter: blur(8px);

    }}

    .uf-topology {{

      position: relative;

      overflow: hidden;

      min-height: 314px;

    }}

    .uf-topology svg {{ width: 100%; height: 300px; display: block; }}

    .uf-edge {{ fill: none; stroke-linecap: round; stroke-width: 5; stroke-dasharray: 12 14; animation: uf-flow 1.1s linear infinite; }}

    .uf-edge.train {{ stroke: rgba(103,232,249,0.9); }}

    .uf-edge.val {{ stroke: rgba(245,158,11,0.88); animation-duration: 1.55s; }}

    .uf-node {{ fill: rgba(11,26,38,0.92); stroke: rgba(255,255,255,0.10); stroke-width: 1.4; }}

    .uf-node.active {{ filter: drop-shadow(0 0 14px rgba(103,232,249,0.45)); }}

    .uf-burst {{ animation: uf-burst 1.5s ease-in-out infinite alternate; transform-origin: center; }}

    .uf-runner {{

      animation: uf-run 1.4s linear infinite;

    }}

    .uf-progress-ring {{

      transform: rotate(-90deg);

      transform-origin: center;

    }}

    .uf-cards {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }}

    .uf-card {{ padding: 10px 12px; border-radius: 14px; background: rgba(255,255,255,0.03); border: 1px solid rgba(136,168,189,0.12); }}

    .uf-card-label {{ color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.14em; margin-bottom: 5px; }}

    .uf-card-value {{ font-size: 20px; font-weight: 700; }}

    .uf-bars {{ display: grid; gap: 10px; margin-top: 12px; }}

    .uf-bar-label {{ display: flex; justify-content: space-between; color: var(--muted); font-size: 12px; margin-bottom: 4px; }}

    .uf-bar {{ height: 10px; background: rgba(255,255,255,0.05); border-radius: 999px; overflow: hidden; }}

    .uf-bar-fill {{ height: 100%; border-radius: 999px; background: linear-gradient(90deg, var(--mint), var(--cyan), var(--amber)); box-shadow: 0 0 16px rgba(103,232,249,0.35); }}

    .uf-metrics {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; margin-top: 14px; }}

    .uf-metric svg {{ width: 100%; height: 120px; display: block; }}

    .uf-metric-label {{ color: var(--muted); font-size: 12px; margin-bottom: 6px; text-transform: uppercase; letter-spacing: 0.14em; }}

    .uf-foot {{ margin-top: 12px; color: var(--muted); font-size: 12px; display: grid; gap: 4px; }}

    @keyframes uf-flow {{ from {{ stroke-dashoffset: 0; }} to {{ stroke-dashoffset: -52; }} }}

    @keyframes uf-burst {{ from {{ transform: scale(0.96); }} to {{ transform: scale(1.04); }} }}

    @keyframes uf-run {{ from {{ transform: translateX(0px); }} to {{ transform: translateX(520px); }} }}

  </style>

  <div class="uf-head">

    <div>

      <div class="uf-sub">{html.escape(label)}</div>

      <div class="uf-title">Training Signal Board</div>

    </div>

    <div class="uf-sub">Run {run_id}</div>

  </div>

  <div class="uf-grid">

    <div class="uf-panel uf-topology">

      <svg viewBox="0 0 760 300" xmlns="http://www.w3.org/2000/svg">

        <path class="uf-edge train" d="M110 90 C180 90, 190 90, 250 90" />

        <path class="uf-edge train" d="M110 150 C180 150, 190 150, 250 150" />

        <path class="uf-edge train" d="M110 210 C180 210, 190 210, 250 210" />

        <path class="uf-edge train" d="M290 90 C360 90, 370 110, 430 120" />

        <path class="uf-edge train" d="M290 150 C360 150, 370 150, 430 150" />

        <path class="uf-edge train" d="M290 210 C360 210, 370 190, 430 180" />

        <path class="uf-edge {('val' if phase == 'VAL' else 'train')}" d="M470 120 C545 120, 560 95, 635 95" />

        <path class="uf-edge {('val' if phase == 'VAL' else 'train')}" d="M470 150 C545 150, 560 150, 635 150" />

        <path class="uf-edge {('val' if phase == 'VAL' else 'train')}" d="M470 180 C545 180, 560 205, 635 205" />



        <g class="uf-burst">

          <circle class="uf-node active" cx="90" cy="90" r="20"/><circle class="uf-node active" cx="90" cy="150" r="20"/><circle class="uf-node active" cx="90" cy="210" r="20"/>

          <circle class="uf-node active" cx="270" cy="90" r="20"/><circle class="uf-node active" cx="270" cy="150" r="20"/><circle class="uf-node active" cx="270" cy="210" r="20"/>

          <circle class="uf-node active" cx="450" cy="120" r="20"/><circle class="uf-node active" cx="450" cy="150" r="20"/><circle class="uf-node active" cx="450" cy="180" r="20"/>

          <circle class="uf-node active" cx="660" cy="95" r="20"/><circle class="uf-node active" cx="660" cy="150" r="20"/><circle class="uf-node active" cx="660" cy="205" r="20"/>

        </g>



        <g transform="translate(0,0)">

          <circle class="uf-runner" cx="{batch_wave_x:.1f}" cy="{150 if phase == 'TRAIN' else 205}" r="8" fill="{('#67e8f9' if phase == 'TRAIN' else '#f59e0b')}"/>

        </g>



        <g transform="translate(680, 62)">

          <circle cx="0" cy="0" r="54" fill="none" stroke="rgba(255,255,255,0.08)" stroke-width="10"/>

          <circle class="uf-progress-ring" cx="0" cy="0" r="54" fill="none" stroke="#5eead4" stroke-width="10" stroke-linecap="round" stroke-dasharray="339.29" stroke-dashoffset="{progress_offset:.2f}"/>

          <text x="0" y="-4" fill="#eef7ff" font-size="16" text-anchor="middle" font-weight="700">{epoch_number}</text>

          <text x="0" y="16" fill="#88a8bd" font-size="10" text-anchor="middle">epoch progress</text>

        </g>



        <text x="62" y="38" fill="#88a8bd" font-size="13" letter-spacing="2">INPUT</text>

        <text x="226" y="38" fill="#88a8bd" font-size="13" letter-spacing="2">GRAPH</text>

        <text x="406" y="38" fill="#88a8bd" font-size="13" letter-spacing="2">TEMPORAL</text>

        <text x="607" y="38" fill="#88a8bd" font-size="13" letter-spacing="2">HEADS</text>

      </svg>

      <div class="uf-foot">

        <div>Last event: <strong>{event_label}</strong></div>

        <div>Latest checkpoint: <strong>{checkpoint_label}</strong></div>

      </div>

    </div>

    <div class="uf-panel">

      <div class="uf-cards">{card_html}</div>

      <div class="uf-bars">

        <div>

          <div class="uf-bar-label"><span>Batch Progress</span><span>{batch_progress * 100:.0f}%</span></div>

          <div class="uf-bar"><div class="uf-bar-fill" style="width:{batch_progress * 100:.0f}%"></div></div>

        </div>

        <div>

          <div class="uf-bar-label"><span>GPU Utilization</span><span>{gpu_util:.0f}%</span></div>

          <div class="uf-bar"><div class="uf-bar-fill" style="width:{gpu_util:.0f}%"></div></div>

        </div>

        <div>

          <div class="uf-bar-label"><span>CPU Utilization</span><span>{cpu_util:.0f}%</span></div>

          <div class="uf-bar"><div class="uf-bar-fill" style="width:{cpu_util:.0f}%"></div></div>

        </div>

        <div>

          <div class="uf-bar-label"><span>RAM Utilization</span><span>{ram_percent:.0f}%</span></div>

          <div class="uf-bar"><div class="uf-bar-fill" style="width:{ram_percent:.0f}%"></div></div>

        </div>

      </div>

    </div>

  </div>

  <div class="uf-panel" style="margin-top:16px;">

    <div class="uf-metrics">

      <div class="uf-metric">

        <div class="uf-metric-label">Validation F1 Trend</div>

        <svg viewBox="0 0 340 120" xmlns="http://www.w3.org/2000/svg">

          <rect x="0" y="0" width="340" height="120" rx="16" fill="rgba(255,255,255,0.02)"/>

          <path d="{f1_path}" fill="none" stroke="#5eead4" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>

        </svg>

      </div>

      <div class="uf-metric">

        <div class="uf-metric-label">Train Loss Trend</div>

        <svg viewBox="0 0 340 120" xmlns="http://www.w3.org/2000/svg">

          <rect x="0" y="0" width="340" height="120" rx="16" fill="rgba(255,255,255,0.02)"/>

          <path d="{train_loss_path}" fill="none" stroke="#67e8f9" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>

        </svg>

      </div>

      <div class="uf-metric">

        <div class="uf-metric-label">Val Loss Trend</div>

        <svg viewBox="0 0 340 120" xmlns="http://www.w3.org/2000/svg">

          <rect x="0" y="0" width="340" height="120" rx="16" fill="rgba(255,255,255,0.02)"/>

          <path d="{val_loss_path}" fill="none" stroke="#f59e0b" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>

        </svg>

      </div>

    </div>

  </div>

</div>

"""



# ?????????????????????????????????????????????????????????

# 3. 3D GEOGRAPHIC H3 MAP VISUALIZATION

# ?????????????????????????????????????????????????????????



def save_geographic_h3_map(hex_ids: list[str], flood_probs: np.ndarray, epoch: int, save_dir: str):

    """Render predicted flood probabilities onto an interactive 3D H3 map."""

    if pdk is None:

        raise RuntimeError("pydeck is not installed; install it with `pip install pydeck`.")

    if h3 is None:

        raise RuntimeError("h3 is not available; geographic H3 visualization cannot be rendered.")



    os.makedirs(save_dir, exist_ok=True)

    probs = np.asarray(flood_probs, dtype=float).reshape(-1)

    if len(hex_ids) != len(probs):

        raise ValueError(f"hex_ids/probability length mismatch: {len(hex_ids)} != {len(probs)}")



    df = pd.DataFrame({

        "hex_id": list(hex_ids),

        "flood_prob": probs,

    })

    df = df[df["flood_prob"] > 0.02].copy()

    if df.empty:

        df = pd.DataFrame({

            "hex_id": list(hex_ids),

            "flood_prob": probs,

        }).nlargest(min(250, len(hex_ids)), "flood_prob").copy()



    df["color_r"] = (df["flood_prob"].clip(0, 1) * 255).astype(int)

    df["color_g"] = ((1.0 - df["flood_prob"].clip(0, 1)) * 100).astype(int)

    df["color_b"] = 80



    centers = [h3.cell_to_latlng(cell) for cell in df["hex_id"].tolist()]

    latitudes = [center[0] for center in centers]

    longitudes = [center[1] for center in centers]

    view_state = pdk.ViewState(

        latitude=float(np.mean(latitudes)),

        longitude=float(np.mean(longitudes)),

        zoom=10.5,

        pitch=50,

        bearing=0,

    )



    layer = pdk.Layer(

        "H3HexagonLayer",

        df,

        pickable=True,

        stroked=True,

        filled=True,

        extruded=True,

        get_hexagon="hex_id",

        get_fill_color="[color_r, color_g, color_b, 200]",

        get_elevation="flood_prob * 2500",

        elevation_scale=2,

    )



    deck = pdk.Deck(

        layers=[layer],

        initial_view_state=view_state,

        map_style="dark_no_labels",

        tooltip={"text": "H3 Node: {hex_id}\nAI Flood Probability: {flood_prob}"},

    )



    save_path = os.path.join(save_dir, f"h3_flood_map_epoch_{epoch:03d}.html")

    deck.to_html(save_path)

    print(f"    ??? Saved 3D geographic map to {save_path}", flush=True)

    return save_path


