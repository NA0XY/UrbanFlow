"""Export a recorded-replay demo scenario from the deployed Bengaluru GATv2 model.

Mirrors the inference path of UrbanFlow_Full_Pipeline.ipynb (Cell 7):
  * deployed checkpoint: <RUN_DIR>/best_model.pt (physics fine-tuned GATv2)
  * production scheme: scaler fitted on all years but the last; replay year = last year
  * 12-hour input window (time_of_concentration_hours); for a run trained with --lead_hours L the
    hour shown, h, is forecast from inputs up to h-L; with --depth_input the simulated water-depth
    channel is fed too (both read from split.json / config_snapshot `task:`)

For each of N_HOURS consecutive hours around the worst storm it writes
  hours/<UTC timestamp>.json  ->  [{"h3", "p", "d", "u", "obs"}]
where p = flood probability, u = MC-dropout std of p, d = 0 (the model has no
trained depth head: w_mse = 0), obs = hazard-engine label for that hour.

Writes only into OUT_DIR (must not exist yet). Reads everything else.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import yaml

import os

REPO = Path(os.environ.get("URBANFLOW_REPO", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(REPO))

from model_training.models import UrbanFlowSTGNN  # noqa: E402
from model_training.train_gnn import (  # noqa: E402
    load_fold_tensors,
    load_init_weights,
    load_or_build_static_graph_cache,
    load_state_into,
    build_input_window,
    find_feature_index,
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True, type=Path)
    ap.add_argument("--data_dir", required=True, type=Path)
    ap.add_argument("--out_dir", required=True, type=Path)
    ap.add_argument("--hours", type=int, default=12)
    ap.add_argument("--hours_after_peak", type=int, default=3)
    ap.add_argument("--mc_samples", type=int, default=20)
    ap.add_argument("--start_utc", help="first hour, e.g. 2025-10-21T14:30 (overrides --hours)")
    ap.add_argument("--end_utc", help="last hour, e.g. 2025-10-23T02:30")
    args = ap.parse_args()

    if args.out_dir.exists():
        raise SystemExit(f"{args.out_dir} already exists; refusing to overwrite.")

    cfg = yaml.safe_load((args.run_dir / "config_snapshot.yaml").read_text())
    city, source = cfg["city"], cfg["source"]
    A = cfg["architecture"]
    seq_len = int(cfg["hydrology"]["time_of_concentration_hours"])
    task = cfg.get("task") or {}
    split_info = json.loads((args.run_dir / "split.json").read_text()) if (args.run_dir / "split.json").exists() else {}
    lead = int(split_info.get("lead_hours", task.get("lead_hours", 1)))
    depth_input = bool(split_info.get("depth_input", task.get("depth_input", False)))
    future_rain = bool(split_info.get("future_rain", task.get("future_rain", False)))
    off = lead - 1   # each shown hour h is forecast from inputs h-off-seq_len .. h-off-1
    print(f"lead {lead} h, water-depth input {'ON' if depth_input else 'off'}, "
          f"rain for the forecast hours {'ON (perfect forecast)' if future_rain else 'off'}", flush=True)

    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    wp = args.data_dir / "processed" / city / "weather_high_res" / f"{city}_hourly_weather_nodes.parquet"
    try:  # same year list as training (skips partial stub years such as the 6-hour 2003)
        from model_training.train_gnn import resolve_training_years
        all_years = resolve_training_years(wp)
    except ImportError:
        all_years = sorted(pc.year(pq.read_table(wp, columns=["timestamp"])["timestamp"]).unique().to_pylist())
    train_years, year = all_years[:-1], all_years[-1]
    split_file = args.run_dir / "split.json"
    if split_file.exists():  # runs trained with --test_years: scaler was fitted on fewer years
        train_years = [int(y) for y in json.loads(split_file.read_text())["train_years"]]
        print(f"scaler years from split.json: {train_years[0]}-{train_years[-1]}; replay year {year}", flush=True)

    dyn, lab, ts, dyn_cols = load_fold_tensors(
        data_dir=args.data_dir, city=city, source=source, fold_years=[year], train_years=train_years,
        include_depth=depth_input,
    )
    sp = load_or_build_static_graph_cache(args.data_dir, city)
    hex_ids = [str(h) for h in sp["hex_ids"]]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_static = sp["x_static"].to(device)
    edge_index = sp["edge_index"].to(device)
    edge_attr = sp["edge_attr"].to(device) if sp["edge_attr"] is not None else None

    model = UrbanFlowSTGNN(
        static_dim=x_static.shape[1], dynamic_dim=len(dyn_cols) + int(future_rain), hidden_dim=A["hidden_dim"],
        seq_len=seq_len, use_gat=True, gat_heads=A["gat_heads"], dropout=A["dropout"],
        num_spatial_layers=A["num_spatial_layers"], gru_layers=A["gru_layers"],
    ).to(device)
    ckpt = args.run_dir / "best_model.pt"
    res = load_state_into(model, load_init_weights(ckpt), strict=False)
    assert not res.missing_keys and set(res.unexpected_keys) <= {"dynamic_proj.weight", "dynamic_proj.bias"}, res

    fr_idx = find_feature_index(list(dyn_cols), ["precipitation_mm", "rainfall", "rain", "precip"]) if future_rain else None
    first = seq_len + off   # first hour that has a full input window before it
    counts = lab.sum(dim=1).clone()
    counts[:first] = 0
    peak = int(counts.argmax())
    end = min(peak + args.hours_after_peak, len(ts) - 1)
    start = max(end - args.hours + 1, first)
    if args.start_utc or args.end_utc:
        import pandas as pd
        tsu = pd.DatetimeIndex(ts)
        tsu = tsu.tz_convert("UTC") if tsu.tz is not None else tsu.tz_localize("UTC")
        def locate(v: str) -> int:
            hits = np.where(tsu == pd.Timestamp(v, tz="UTC"))[0]
            if not len(hits):
                raise SystemExit(f"{v} is not an hour in the {year} tensors")
            return int(hits[0])
        if args.start_utc:
            start = max(locate(args.start_utc), first)
        if args.end_utc:
            end = locate(args.end_utc)
        if not start <= peak <= end:
            print(f"note: peak {ts[peak]} is outside the requested window", flush=True)
    idxs = list(range(start, end + 1))

    def enable_mc_dropout(m: torch.nn.Module) -> None:
        m.eval()
        for mod in m.modules():
            if isinstance(mod, torch.nn.Dropout):
                mod.train()

    hours_dir = args.out_dir / "hours"
    hours_dir.mkdir(parents=True)
    summary = []
    torch.manual_seed(42)
    for t in idxs:
        t_in = t - off   # window end (exclusive)
        x_in = build_input_window(dyn, t_in, seq_len, lead, fr_idx).unsqueeze(0).float().to(device).permute(0, 2, 1, 3).contiguous()
        with torch.no_grad():
            model.eval()
            p = model(x_static, x_in, edge_index, edge_attr)["flood_prob"].view(-1).cpu().numpy()
            enable_mc_dropout(model)
            mc = np.stack([
                model(x_static, x_in, edge_index, edge_attr)["flood_prob"].view(-1).cpu().numpy()
                for _ in range(args.mc_samples)
            ])
            model.eval()
        u = mc.std(axis=0)
        obs = lab[t].view(-1).cpu().numpy()
        stamp = ts[t]
        iso = (stamp.tz_convert("UTC") if getattr(stamp, "tzinfo", None) else stamp).strftime("%Y-%m-%dT%H:%M:%SZ")
        rows = [
            {"h3": h, "p": round(float(pi), 4), "d": 0.0, "u": round(float(ui), 4), "obs": int(oi > 0.5)}
            for h, pi, ui, oi in zip(hex_ids, p, u, obs)
        ]
        fname = iso.replace(":", "") + ".json"
        (hours_dir / fname).write_text(json.dumps(rows, separators=(",", ":")))
        summary.append({
            "timestamp_utc": iso, "file": f"hours/{fname}",
            "observed_flooded_hexes": int((obs > 0.5).sum()),
            "predicted_hexes_p_ge_0_5": int((p >= 0.5).sum()),
            "mean_p": round(float(p.mean()), 5), "max_p": round(float(p.max()), 4),
            "mean_u": round(float(u.mean()), 5), "is_peak": t == peak, "rain_city_mean_z": round(float(dyn[t, :, 0].mean()), 3),
        })
        print(f"{iso}  obs={summary[-1]['observed_flooded_hexes']:4d}  pred>=0.5={summary[-1]['predicted_hexes_p_ge_0_5']:4d}  "
              f"mean_p={summary[-1]['mean_p']:.4f}  mean_u={summary[-1]['mean_u']:.4f}", flush=True)

    sel = json.loads((args.run_dir / "model_selection.json").read_text()) if (args.run_dir / "model_selection.json").exists() else None
    manifest = {
        "kind": "recorded_model_replay",
        "city": city, "source": source, "year": year,
        "model_id": f"{args.run_dir.name}/best_model.pt",
        "checkpoint_sha256": sha256(ckpt),
        "config_snapshot_sha256": sha256(args.run_dir / "config_snapshot.yaml"),
        "weather_parquet_sha256": sha256(wp),
        "model_selection": sel,
        "scaler_fit_years": [train_years[0], train_years[-1]],
        "seq_len_hours": seq_len, "dynamic_features": list(dyn_cols),
        "lead_hours": lead, "water_depth_input": depth_input, "future_rain_input": future_rain,
        "rain_forecast_assumption": "perfect (recorded rain up to the shown hour)" if future_rain else "none",
        "input_window": f"each hour h is predicted from hours h-{off + seq_len} .. h-{off + 1}",
        "num_hexes": len(hex_ids), "mc_dropout_samples": args.mc_samples,
        "fields": {"p": "flood probability", "u": "MC-dropout std of p",
                   "d": "always 0: model has no trained depth head (w_mse=0)",
                   "obs": "hazard-engine severe-flood label for the hour"},
        "peak_timestamp_utc": next((s["timestamp_utc"] for s in summary if s["is_peak"]), None),
        "hours": summary,
        "device": str(device), "torch": torch.__version__,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    print(f"wrote {len(summary)} hours to {args.out_dir}")


if __name__ == "__main__":
    main()
