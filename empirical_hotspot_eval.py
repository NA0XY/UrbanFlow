#!/usr/bin/env python3
"""
UrbanFlow empirical hotspot benchmark.

Run this from the repository root on the Jupyter server. It reads the server
training caches directly from:

  .cache/training/<city>/<city>_static_graph.pt
  .cache/training/<city>/<source>/<city>_dynamic_<year>.pt

The empirical GeoJSON contains static known hotspot hexagons, not timestamped
events. This script therefore evaluates spatial ranking agreement. Unlabelled
hexagons are treated as unknown, not confirmed negatives.

Example:

  python empirical_hotspot_eval.py \
    --empirical-file bengaluru_empirical_ground_truth.geojson \
    --score-years 2024 2025

If no local checkpoint remains after server cleanup, the script restores the
newest exported best_model.pt from:

  gdrive:UrbanFlow_Data/data/experiments/model_outputs/<source>/<run_id>/
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from model_training.models import UrbanFlowSTGNN  # noqa: E402


def torch_load(path: Path) -> Any:
    """Load trusted local training artifacts across PyTorch versions."""
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def get_rclone_binary() -> str:
    candidate = shutil.which("rclone")
    if candidate:
        return candidate
    fallback = Path.home() / "bin" / "rclone"
    if fallback.exists():
        return str(fallback)
    raise FileNotFoundError(
        "rclone was not found. Run the notebook rclone setup cell or install it under ~/bin/rclone."
    )


def discover_local_model_path(city: str) -> Path | None:
    candidates = [
        REPO_ROOT / "model_training" / "weights" / city / "best_model.pt",
        REPO_ROOT / "best_model.pt",
    ]
    candidates.extend(sorted(REPO_ROOT.glob(f"{city}_*_run_*/best_model.pt")))
    existing = [path for path in candidates if path.exists()]
    if not existing:
        return None
    if len(existing) > 1:
        print(f"[model] Multiple candidates found; using {existing[0]}")
    return existing[0]


def parse_remote_mod_time(value: str | None) -> datetime:
    if not value:
        return datetime.min.replace(tzinfo=timezone.utc)
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def restore_latest_drive_model(
    city: str,
    source: str,
    drive_model_root: str,
    restore_dir: Path,
) -> Path:
    rclone = get_rclone_binary()
    remote_root = f"{drive_model_root.rstrip('/')}/{source}"
    print(f"[model] No local checkpoint found. Searching Drive: {remote_root}")
    proc = subprocess.run(
        [
            rclone,
            "lsjson",
            "--recursive",
            "--files-only",
            "--include",
            "best_model.pt",
            remote_root,
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Failed to list Drive model artifacts under {remote_root}:\n{proc.stderr.strip()}"
        )

    records = json.loads(proc.stdout or "[]")
    candidates = [
        record
        for record in records
        if str(record.get("Path", "")).endswith("/best_model.pt")
        and Path(str(record["Path"])).parts[0].startswith(f"{city}_")
    ]
    if not candidates:
        raise FileNotFoundError(
            f"No {city} best_model.pt exports were found under {remote_root}. "
            "Pass --model-path explicitly if the model was saved elsewhere."
        )
    newest = max(candidates, key=lambda record: parse_remote_mod_time(record.get("ModTime")))
    remote_model = f"{remote_root}/{newest['Path']}"
    restore_dir.mkdir(parents=True, exist_ok=True)
    local_model = restore_dir / f"{city}_{source}_best_model.pt"
    print(f"[model] Restoring newest Drive export: {remote_model}")
    copy_proc = subprocess.run(
        [
            rclone,
            "copyto",
            "--progress",
            "--stats=10s",
            "--stats-one-line",
            remote_model,
            str(local_model),
        ]
    )
    if copy_proc.returncode != 0 or not local_model.exists():
        raise RuntimeError(f"Failed to restore Drive model artifact: {remote_model}")
    print(f"[model] Restored evaluation checkpoint: {local_model}")
    return local_model


def load_empirical_hotspots(path: Path) -> dict[str, int]:
    payload = load_json(path)
    features = payload.get("features", [])
    hotspots: dict[str, int] = {}
    for feature in features:
        props = feature.get("properties") or {}
        hex_id = str(props.get("hex_id", "")).strip()
        count = int(props.get("empirical_flood_count", 0) or 0)
        if hex_id and count > 0:
            hotspots[hex_id] = hotspots.get(hex_id, 0) + count
    if not hotspots:
        raise ValueError(
            f"{path} did not contain positive empirical_flood_count values keyed by hex_id."
        )
    return hotspots


def cache_paths(cache_root: Path, city: str, source: str, year: int) -> tuple[Path, Path]:
    year_dir = cache_root / city / source
    return (
        year_dir / f"{city}_dynamic_{year}.pt",
        year_dir / f"{city}_dynamic_{year}_stats.json",
    )


def list_stats_years(cache_root: Path, city: str, source: str) -> list[int]:
    year_dir = cache_root / city / source
    years = []
    for path in year_dir.glob(f"{city}_dynamic_*_stats.json"):
        stem = path.name.removesuffix("_stats.json")
        try:
            years.append(int(stem.rsplit("_", 1)[1]))
        except ValueError:
            continue
    return sorted(set(years))


def fit_scaler(
    cache_root: Path,
    city: str,
    source: str,
    train_years: list[int],
) -> tuple[list[str], torch.Tensor, torch.Tensor]:
    totals: dict[str, dict[str, float]] = {}
    dyn_cols: list[str] | None = None
    for year in train_years:
        _, stats_path = cache_paths(cache_root, city, source, year)
        if not stats_path.exists():
            raise FileNotFoundError(f"Missing scaler stats: {stats_path}")
        stats = load_json(stats_path)
        year_cols = list(stats["dyn_cols"])
        if dyn_cols is None:
            dyn_cols = year_cols
        elif year_cols != dyn_cols:
            raise ValueError(f"Dynamic feature columns changed in scaler year {year}.")
        for col, values in stats["feature_stats"].items():
            dst = totals.setdefault(col, {"sum": 0.0, "sumsq": 0.0, "count": 0.0})
            dst["sum"] += float(values["sum"])
            dst["sumsq"] += float(values["sumsq"])
            dst["count"] += float(values["count"])

    if not dyn_cols:
        raise ValueError("No dynamic feature columns found in cache stats.")

    means = []
    stds = []
    for col in dyn_cols:
        values = totals[col]
        count = max(values["count"], 1.0)
        mean = values["sum"] / count
        variance = max((values["sumsq"] / count) - (mean * mean), 0.0)
        std = math.sqrt(variance)
        means.append(mean)
        stds.append(std if math.isfinite(std) and std > 1e-6 else 1.0)
    return (
        dyn_cols,
        torch.tensor(means, dtype=torch.float32).view(1, 1, 1, -1),
        torch.tensor(stds, dtype=torch.float32).view(1, 1, 1, -1),
    )


def extract_state_dict(checkpoint: Any) -> dict[str, torch.Tensor]:
    if isinstance(checkpoint, dict) and "model_state" in checkpoint:
        return checkpoint["model_state"]
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        return checkpoint["state_dict"]
    if isinstance(checkpoint, dict):
        return checkpoint
    raise TypeError("Checkpoint is not a state_dict or a supported checkpoint dictionary.")


def build_model(
    model_path: Path,
    static_dim: int,
    dynamic_dim: int,
    hidden: int,
    seq_len: int,
    use_gat: bool,
    hierarchical: bool,
    device: torch.device,
) -> UrbanFlowSTGNN:
    model = UrbanFlowSTGNN(
        static_dim=static_dim,
        dynamic_dim=dynamic_dim,
        hidden_dim=hidden,
        seq_len=seq_len,
        use_gat=use_gat,
        hierarchical=hierarchical,
    )
    model.load_state_dict(extract_state_dict(torch_load(model_path)))
    model.to(device)
    model.eval()
    return model


def scale_windows(windows: torch.Tensor, means: torch.Tensor, stds: torch.Tensor) -> torch.Tensor:
    windows = windows.to(dtype=torch.float32)
    means = means.to(windows.device)
    stds = stds.to(windows.device)
    windows = torch.where(torch.isfinite(windows), windows, means.expand_as(windows))
    return ((windows - means) / stds).to(dtype=torch.float32)


def make_window(x_year: torch.Tensor, history: torch.Tensor, target_t: int, seq_len: int) -> torch.Tensor:
    if target_t >= seq_len:
        return x_year[target_t - seq_len : target_t]
    needed = seq_len - target_t
    return torch.cat([history[-needed:], x_year[:target_t]], dim=0)


@torch.no_grad()
def score_years(
    model: UrbanFlowSTGNN,
    cache_root: Path,
    city: str,
    source: str,
    years: list[int],
    context_year: int | None,
    x_static: torch.Tensor,
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor | None,
    means: torch.Tensor,
    stds: torch.Tensor,
    seq_len: int,
    batch_size: int,
    threshold: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    num_nodes = x_static.size(0)
    score_sum = torch.zeros(num_nodes, dtype=torch.float64)
    score_max = torch.zeros(num_nodes, dtype=torch.float32)
    exceed_count = torch.zeros(num_nodes, dtype=torch.int64)
    scored_windows = 0
    history = torch.empty((0, num_nodes, means.size(-1)), dtype=torch.float16)

    if context_year is not None:
        context_path, _ = cache_paths(cache_root, city, source, context_year)
        if context_path.exists():
            print(f"[cache] Loading context tail from {context_path}")
            context = torch_load(context_path)
            history = context["x_dynamic"][-seq_len:].clone()
            del context
        else:
            print(f"[cache] Context year {context_year} not found; first {seq_len} windows will be skipped.")

    for year in years:
        year_path, _ = cache_paths(cache_root, city, source, year)
        if not year_path.exists():
            raise FileNotFoundError(f"Missing score-year cache: {year_path}")
        print(f"[cache] Loading score year {year}: {year_path}")
        payload = torch_load(year_path)
        x_year = payload["x_dynamic"]
        if x_year.dim() != 3 or x_year.size(1) != num_nodes:
            raise ValueError(f"Unexpected x_dynamic shape for {year}: {tuple(x_year.shape)}")

        first_t = 0 if history.size(0) >= seq_len else seq_len
        target_times = list(range(first_t, x_year.size(0)))
        for start in range(0, len(target_times), batch_size):
            batch_times = target_times[start : start + batch_size]
            windows = torch.stack(
                [make_window(x_year, history, target_t, seq_len) for target_t in batch_times],
                dim=0,
            )
            windows = scale_windows(windows, means, stds).to(device)
            predictions = model(
                x_static,
                windows.permute(0, 2, 1, 3),
                edge_index,
                edge_attr,
            )["flood_prob"].reshape(len(batch_times), num_nodes)
            predictions = predictions.detach().cpu()
            score_sum += predictions.to(torch.float64).sum(dim=0)
            score_max = torch.maximum(score_max, predictions.max(dim=0).values)
            exceed_count += (predictions >= threshold).sum(dim=0)
            scored_windows += len(batch_times)

        history = x_year[-seq_len:].clone()
        del payload, x_year
        print(f"[score] Completed {year}; cumulative windows={scored_windows:,}")

    if scored_windows == 0:
        raise ValueError("No windows were scored.")
    return (
        (score_sum / scored_windows).to(torch.float32),
        score_max,
        (exceed_count.to(torch.float64) / scored_windows).to(torch.float32),
        scored_windows,
    )


def rank_rows(
    hex_ids: list[str],
    hotspot_counts: dict[str, int],
    mean_scores: torch.Tensor,
    max_scores: torch.Tensor,
    exceedance_rates: torch.Tensor,
    rank_by: str,
) -> list[dict[str, Any]]:
    score_vectors = {
        "mean_probability": mean_scores,
        "max_probability": max_scores,
        "exceedance_rate": exceedance_rates,
    }
    ranking_scores = score_vectors[rank_by]
    order = torch.argsort(ranking_scores, descending=True).tolist()
    rows = []
    for rank, idx in enumerate(order, start=1):
        hex_id = str(hex_ids[idx])
        rows.append(
            {
                "rank": rank,
                "hex_id": hex_id,
                "known_hotspot": int(hex_id in hotspot_counts),
                "empirical_flood_count": int(hotspot_counts.get(hex_id, 0)),
                "mean_probability": float(mean_scores[idx]),
                "max_probability": float(max_scores[idx]),
                "exceedance_rate": float(exceedance_rates[idx]),
            }
        )
    return rows


def summarize_ranking(
    rows: list[dict[str, Any]],
    hotspot_counts: dict[str, int],
    unmatched_hotspots: list[str],
) -> dict[str, Any]:
    total_ranked = len(rows)
    matched_hotspots = len(hotspot_counts) - len(unmatched_hotspots)
    hotspot_ranks = [row["rank"] for row in rows if row["known_hotspot"]]
    top_k_values = sorted(set([10, 25, 50, 100, 250, 500, 1000, matched_hotspots]))
    top_k = []
    for k in top_k_values:
        if k <= 0:
            continue
        effective_k = min(k, total_ranked)
        hits = sum(row["known_hotspot"] for row in rows[:effective_k])
        top_k.append(
            {
                "k": effective_k,
                "known_hotspot_hits": hits,
                "known_hotspot_hit_rate_at_k": hits / effective_k,
                "known_hotspot_recall_at_k": hits / max(matched_hotspots, 1),
                "random_expected_hits": effective_k * matched_hotspots / max(total_ranked, 1),
                "enrichment_over_random": (
                    hits / max(effective_k * matched_hotspots / max(total_ranked, 1), 1e-12)
                ),
            }
        )
    return {
        "interpretation": (
            "Positive-unlabelled spatial ranking benchmark. Unlabelled hexagons are unknown, "
            "not confirmed negatives. Hit-rate-at-k is not strict precision."
        ),
        "ranked_hexagons": total_ranked,
        "empirical_hotspots": len(hotspot_counts),
        "matched_empirical_hotspots": matched_hotspots,
        "unmatched_empirical_hotspots": unmatched_hotspots,
        "median_hotspot_rank": (
            sorted(hotspot_ranks)[len(hotspot_ranks) // 2] if hotspot_ranks else None
        ),
        "mean_hotspot_rank": (
            sum(hotspot_ranks) / len(hotspot_ranks) if hotspot_ranks else None
        ),
        "top_k": top_k,
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--city", default="bengaluru")
    parser.add_argument("--source", default="openmeteo")
    parser.add_argument("--cache-root", type=Path, default=Path(".cache/training"))
    parser.add_argument("--empirical-file", type=Path, default=Path("bengaluru_empirical_ground_truth.geojson"))
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument(
        "--drive-model-root",
        default="gdrive:UrbanFlow_Data/data/experiments/model_outputs",
        help="rclone remote root containing <source>/<run_id>/best_model.pt exports",
    )
    parser.add_argument(
        "--no-drive-model-restore",
        action="store_true",
        help="Fail instead of restoring the newest exported checkpoint when no local model remains",
    )
    parser.add_argument(
        "--restored-model-dir",
        type=Path,
        default=Path(".cache/empirical_hotspot_eval/models"),
        help="Local staging directory used when a checkpoint is restored from Drive",
    )
    parser.add_argument("--score-years", type=int, nargs="+", default=[2024, 2025])
    parser.add_argument("--scaler-years", type=int, nargs="+", default=None)
    parser.add_argument("--context-year", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("empirical_hotspot_eval_output"))
    parser.add_argument("--rank-by", choices=["exceedance_rate", "mean_probability", "max_probability"], default="exceedance_rate")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=6)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--use-gat", action="store_true")
    parser.add_argument("--hierarchical", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cache_root = (REPO_ROOT / args.cache_root).resolve() if not args.cache_root.is_absolute() else args.cache_root
    empirical_file = (REPO_ROOT / args.empirical_file).resolve() if not args.empirical_file.is_absolute() else args.empirical_file
    output_dir = (REPO_ROOT / args.output_dir).resolve() if not args.output_dir.is_absolute() else args.output_dir
    model_path = args.model_path
    if model_path is None:
        model_path = discover_local_model_path(args.city)
        if model_path is None:
            if args.no_drive_model_restore:
                raise FileNotFoundError(
                    "No local model checkpoint found and Drive model restore is disabled."
                )
            restore_dir = (
                (REPO_ROOT / args.restored_model_dir).resolve()
                if not args.restored_model_dir.is_absolute()
                else args.restored_model_dir
            )
            model_path = restore_latest_drive_model(
                city=args.city,
                source=args.source,
                drive_model_root=args.drive_model_root,
                restore_dir=restore_dir,
            )
    elif not model_path.is_absolute():
        model_path = (REPO_ROOT / model_path).resolve()

    static_path = cache_root / args.city / f"{args.city}_static_graph.pt"
    if not static_path.exists():
        raise FileNotFoundError(f"Missing server static graph cache: {static_path}")
    if not empirical_file.exists():
        raise FileNotFoundError(f"Missing empirical GeoJSON: {empirical_file}")
    if not model_path.exists():
        raise FileNotFoundError(f"Missing model checkpoint: {model_path}")

    selected_score_years = sorted(set(args.score_years))
    available_stats_years = list_stats_years(cache_root, args.city, args.source)
    scaler_years = (
        sorted(set(args.scaler_years))
        if args.scaler_years
        else [year for year in available_stats_years if year < min(selected_score_years)]
    )
    if not scaler_years:
        raise ValueError("No scaler years selected. Pass --scaler-years explicitly.")
    context_year = args.context_year if args.context_year is not None else min(selected_score_years) - 1
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")

    print("UrbanFlow empirical hotspot benchmark")
    print(f"[server-cache] root={cache_root}")
    print(f"[empirical] file={empirical_file}")
    print(f"[model] checkpoint={model_path}")
    print(f"[device] {device}")
    print(f"[years] scaler={scaler_years}")
    print(f"[years] context={context_year}; score={selected_score_years}")

    hotspots = load_empirical_hotspots(empirical_file)
    static_payload = torch_load(static_path)
    hex_ids = [str(hex_id) for hex_id in static_payload["hex_ids"]]
    static_hex_ids = set(hex_ids)
    unmatched_hotspots = sorted(set(hotspots) - static_hex_ids)
    print(
        f"[empirical] hotspots={len(hotspots)}; matched={len(hotspots) - len(unmatched_hotspots)}; "
        f"unmatched={len(unmatched_hotspots)}"
    )

    dyn_cols, means, stds = fit_scaler(cache_root, args.city, args.source, scaler_years)
    print(f"[features] dynamic={dyn_cols}")

    x_static = static_payload["x_static"].to(device=device, dtype=torch.float32)
    edge_index = static_payload["edge_index"].to(device)
    edge_attr = static_payload.get("edge_attr")
    edge_attr = edge_attr.to(device=device, dtype=torch.float32) if edge_attr is not None else None
    model = build_model(
        model_path=model_path,
        static_dim=x_static.size(1),
        dynamic_dim=len(dyn_cols),
        hidden=args.hidden,
        seq_len=args.seq_len,
        use_gat=args.use_gat,
        hierarchical=args.hierarchical,
        device=device,
    )

    mean_scores, max_scores, exceedance_rates, scored_windows = score_years(
        model=model,
        cache_root=cache_root,
        city=args.city,
        source=args.source,
        years=selected_score_years,
        context_year=context_year,
        x_static=x_static,
        edge_index=edge_index,
        edge_attr=edge_attr,
        means=means,
        stds=stds,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        threshold=args.threshold,
        device=device,
    )
    rows = rank_rows(
        hex_ids=hex_ids,
        hotspot_counts=hotspots,
        mean_scores=mean_scores,
        max_scores=max_scores,
        exceedance_rates=exceedance_rates,
        rank_by=args.rank_by,
    )
    summary = summarize_ranking(rows, hotspots, unmatched_hotspots)
    summary.update(
        {
            "city": args.city,
            "source": args.source,
            "model_path": str(model_path),
            "cache_root": str(cache_root),
            "empirical_file": str(empirical_file),
            "score_years": selected_score_years,
            "scaler_years": scaler_years,
            "context_year": context_year,
            "scored_windows": scored_windows,
            "rank_by": args.rank_by,
            "threshold": args.threshold,
            "device": str(device),
        }
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "all_hex_rankings.csv", rows)
    write_csv(output_dir / "known_hotspot_rankings.csv", [row for row in rows if row["known_hotspot"]])
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nEmpirical hotspot benchmark summary")
    print(json.dumps(summary, indent=2))
    print(f"\n[output] {output_dir}")


if __name__ == "__main__":
    main()
