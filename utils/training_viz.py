import html
import json
from pathlib import Path
from typing import Dict, Optional


def _safe_load_json(path: Path) -> Dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _safe_last_jsonl(path: Path) -> Dict:
    if not path.exists():
        return {}
    try:
        lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        return json.loads(lines[-1]) if lines else {}
    except Exception:
        return {}


def summarize_training_state(resume_dir: Path) -> Dict:
    resume_state = _safe_load_json(resume_dir / "resume_state.json")
    last_event = _safe_last_jsonl(resume_dir / "training_runtime_log.jsonl")
    checkpoints_dir = resume_dir / "checkpoints"
    checkpoint_count = len(list(checkpoints_dir.glob("fold_*.pt"))) if checkpoints_dir.exists() else 0
    latest_checkpoint = None
    if checkpoints_dir.exists():
        pts = sorted(checkpoints_dir.glob("fold_*.pt"))
        if pts:
            latest_checkpoint = pts[-1].name

    return {
        "run_id": resume_state.get("run_id", "pending"),
        "status": resume_state.get("status", "waiting"),
        "current_fold_idx": int(resume_state.get("current_fold_idx", 0)),
        "next_epoch": int(resume_state.get("next_epoch", 1)),
        "batch_size": resume_state.get("batch_size", "n/a"),
        "last_event": last_event.get("event", "no-events"),
        "last_f1": last_event.get("f1"),
        "last_train_loss": last_event.get("train_loss"),
        "last_val_loss": last_event.get("val_loss"),
        "checkpoint_count": checkpoint_count,
        "latest_checkpoint": latest_checkpoint or "none",
    }


def render_training_dashboard_html(summary: Dict, resources: Dict, label: str = "UrbanFlow Neural Flow") -> str:
    gpu_util = resources.get("gpu_util") or 0
    cpu_util = resources.get("cpu_percent") or 0
    ram_percent = resources.get("ram_percent") or 0
    pulse = max(1.0, min(2.6, 1.0 + gpu_util / 100.0))
    fold_number = summary.get("current_fold_idx", 0) + 1
    epoch_number = summary.get("next_epoch", 1)
    f1 = summary.get("last_f1")
    train_loss = summary.get("last_train_loss")
    val_loss = summary.get("last_val_loss")

    def fmt(value: Optional[float], digits: int = 4) -> str:
        if value is None:
            return "--"
        try:
            return f"{float(value):.{digits}f}"
        except Exception:
            return "--"

    cards = [
        ("Status", summary.get("status", "waiting")),
        ("Fold", str(fold_number)),
        ("Epoch", str(epoch_number)),
        ("Batch Size", str(summary.get("batch_size", "n/a"))),
        ("Train Loss", fmt(train_loss)),
        ("Val Loss", fmt(val_loss)),
        ("F1", fmt(f1)),
        ("Checkpoints", str(summary.get("checkpoint_count", 0))),
    ]
    card_html = "".join(
        f"<div class='uf-card'><div class='uf-card-label'>{html.escape(k)}</div><div class='uf-card-value'>{html.escape(v)}</div></div>"
        for k, v in cards
    )

    event_label = html.escape(str(summary.get("last_event", "no-events")).replace("_", " "))
    checkpoint_label = html.escape(str(summary.get("latest_checkpoint", "none")))
    run_id = html.escape(str(summary.get("run_id", "pending")))

    return f"""
<div class="uf-wrap">
  <style>
    .uf-wrap {{
      --bg0: #081421;
      --bg1: #10253a;
      --line: #5eead4;
      --line2: #f59e0b;
      --text: #eaf6ff;
      --muted: #8fb4cc;
      --glass: rgba(9, 24, 36, 0.74);
      color: var(--text);
      background:
        radial-gradient(circle at top left, rgba(94,234,212,0.18), transparent 24%),
        radial-gradient(circle at bottom right, rgba(245,158,11,0.18), transparent 28%),
        linear-gradient(145deg, var(--bg0), var(--bg1));
      border-radius: 22px;
      padding: 18px;
      border: 1px solid rgba(143,180,204,0.2);
      box-shadow: 0 20px 60px rgba(0,0,0,0.35);
      font-family: "Segoe UI", "Trebuchet MS", sans-serif;
    }}
    .uf-head {{
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      gap: 16px;
      margin-bottom: 14px;
    }}
    .uf-title {{
      font-size: 22px;
      font-weight: 700;
      letter-spacing: 0.04em;
    }}
    .uf-sub {{
      color: var(--muted);
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.16em;
    }}
    .uf-grid {{
      display: grid;
      grid-template-columns: 1.35fr 1fr;
      gap: 16px;
    }}
    .uf-panel {{
      background: var(--glass);
      border: 1px solid rgba(143,180,204,0.18);
      border-radius: 18px;
      padding: 14px;
      backdrop-filter: blur(8px);
    }}
    .uf-cards {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 10px;
    }}
    .uf-card {{
      padding: 10px 12px;
      border-radius: 14px;
      background: rgba(255,255,255,0.03);
      border: 1px solid rgba(143,180,204,0.12);
    }}
    .uf-card-label {{
      color: var(--muted);
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.14em;
      margin-bottom: 5px;
    }}
    .uf-card-value {{
      font-size: 20px;
      font-weight: 700;
    }}
    .uf-meters {{
      margin-top: 12px;
      display: grid;
      gap: 10px;
    }}
    .uf-meter-label {{
      display: flex;
      justify-content: space-between;
      color: var(--muted);
      font-size: 12px;
      margin-bottom: 4px;
    }}
    .uf-meter {{
      height: 10px;
      background: rgba(255,255,255,0.05);
      border-radius: 999px;
      overflow: hidden;
    }}
    .uf-fill {{
      height: 100%;
      border-radius: 999px;
      background: linear-gradient(90deg, #5eead4, #22d3ee, #f59e0b);
      box-shadow: 0 0 18px rgba(94,234,212,0.35);
    }}
    .uf-flow svg {{
      width: 100%;
      height: 300px;
      display: block;
    }}
    .uf-node {{
      fill: rgba(10,25,40,0.95);
      stroke: rgba(255,255,255,0.12);
      stroke-width: 1.5;
      filter: drop-shadow(0 0 10px rgba(94,234,212,0.15));
    }}
    .uf-node-core {{
      animation: uf-pulse {pulse:.2f}s ease-in-out infinite alternate;
      transform-origin: center;
    }}
    .uf-edge {{
      fill: none;
      stroke-linecap: round;
      stroke-width: 4;
      stroke-dasharray: 14 16;
      animation: uf-flow 1.2s linear infinite;
      opacity: 0.95;
    }}
    .uf-edge.a {{ stroke: rgba(94,234,212,0.88); }}
    .uf-edge.b {{ stroke: rgba(34,211,238,0.76); animation-duration: 1.5s; }}
    .uf-edge.c {{ stroke: rgba(245,158,11,0.68); animation-duration: 1.9s; }}
    .uf-legend {{
      display: grid;
      gap: 6px;
      margin-top: 10px;
      color: var(--muted);
      font-size: 12px;
    }}
    @keyframes uf-flow {{
      from {{ stroke-dashoffset: 0; }}
      to {{ stroke-dashoffset: -60; }}
    }}
    @keyframes uf-pulse {{
      from {{ transform: scale(0.96); filter: drop-shadow(0 0 8px rgba(94,234,212,0.22)); }}
      to {{ transform: scale(1.04); filter: drop-shadow(0 0 18px rgba(245,158,11,0.34)); }}
    }}
  </style>
  <div class="uf-head">
    <div>
      <div class="uf-sub">{html.escape(label)}</div>
      <div class="uf-title">Neural Flood Pulse</div>
    </div>
    <div class="uf-sub">Run {run_id}</div>
  </div>
  <div class="uf-grid">
    <div class="uf-panel uf-flow">
      <svg viewBox="0 0 760 300" xmlns="http://www.w3.org/2000/svg">
        <path class="uf-edge a" d="M110 80 C180 80, 190 70, 250 70" />
        <path class="uf-edge b" d="M110 150 C180 150, 190 150, 250 150" />
        <path class="uf-edge c" d="M110 220 C180 220, 190 230, 250 230" />
        <path class="uf-edge a" d="M290 70 C360 70, 370 95, 430 110" />
        <path class="uf-edge b" d="M290 150 C360 150, 370 150, 430 150" />
        <path class="uf-edge c" d="M290 230 C360 230, 370 205, 430 190" />
        <path class="uf-edge a" d="M470 110 C545 110, 560 90, 630 90" />
        <path class="uf-edge b" d="M470 150 C545 150, 560 150, 630 150" />
        <path class="uf-edge c" d="M470 190 C545 190, 560 210, 630 210" />

        <g class="uf-node-core">
          <circle class="uf-node" cx="90" cy="80" r="22"/><circle class="uf-node" cx="90" cy="150" r="22"/><circle class="uf-node" cx="90" cy="220" r="22"/>
          <circle class="uf-node" cx="270" cy="70" r="22"/><circle class="uf-node" cx="270" cy="150" r="22"/><circle class="uf-node" cx="270" cy="230" r="22"/>
          <circle class="uf-node" cx="450" cy="110" r="22"/><circle class="uf-node" cx="450" cy="150" r="22"/><circle class="uf-node" cx="450" cy="190" r="22"/>
          <circle class="uf-node" cx="660" cy="90" r="22"/><circle class="uf-node" cx="660" cy="150" r="22"/><circle class="uf-node" cx="660" cy="210" r="22"/>
        </g>
        <text x="64" y="36" fill="#8fb4cc" font-size="13" letter-spacing="2">INPUT</text>
        <text x="228" y="36" fill="#8fb4cc" font-size="13" letter-spacing="2">SPATIAL</text>
        <text x="410" y="36" fill="#8fb4cc" font-size="13" letter-spacing="2">TEMPORAL</text>
        <text x="610" y="36" fill="#8fb4cc" font-size="13" letter-spacing="2">OUTPUT</text>
      </svg>
      <div class="uf-legend">
        <div>Last event: <strong>{event_label}</strong></div>
        <div>Latest checkpoint: <strong>{checkpoint_label}</strong></div>
      </div>
    </div>
    <div class="uf-panel">
      <div class="uf-cards">{card_html}</div>
      <div class="uf-meters">
        <div>
          <div class="uf-meter-label"><span>GPU Utilization</span><span>{gpu_util:.0f}%</span></div>
          <div class="uf-meter"><div class="uf-fill" style="width:{gpu_util:.0f}%"></div></div>
        </div>
        <div>
          <div class="uf-meter-label"><span>CPU Utilization</span><span>{cpu_util:.0f}%</span></div>
          <div class="uf-meter"><div class="uf-fill" style="width:{cpu_util:.0f}%"></div></div>
        </div>
        <div>
          <div class="uf-meter-label"><span>RAM Utilization</span><span>{ram_percent:.0f}%</span></div>
          <div class="uf-meter"><div class="uf-fill" style="width:{ram_percent:.0f}%"></div></div>
        </div>
      </div>
    </div>
  </div>
</div>
"""
