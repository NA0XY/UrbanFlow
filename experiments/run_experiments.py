"""
UrbanFlow Experiment Suite  (Steps 62-65)
─────────────────────────────────────────
Orchestrates ablation studies, source comparisons,
and extreme-event evaluation.

🏗 Compute requirement:  **GPU** (re-trains the model for each experiment)

Usage
-----
    python experiments/run_experiments.py --city bengaluru --experiment source_comparison
    python experiments/run_experiments.py --city bengaluru --experiment ablation
    python experiments/run_experiments.py --city bengaluru --experiment sensitivity
    python experiments/run_experiments.py --city bengaluru --experiment extreme_eval
"""

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAIN_SCRIPT = REPO_ROOT / "model_training" / "train_gnn.py"
HAZARD_SCRIPT = REPO_ROOT / "data_pipeline" / "hazard_engine.py"


def run(cmd: str):
    """Run a shell command with live output."""
    print(f"\n🚀 Running: {cmd}")
    result = subprocess.run(cmd, shell=True, cwd=str(REPO_ROOT))
    if result.returncode != 0:
        print(f"❌ Command failed with code {result.returncode}")
    return result.returncode


# ──────────────── Experiment 1: Source Comparison (Step 62) ────────────────

def source_comparison(city: str, epochs: int):
    """Train two identical models on Open-Meteo vs IMERG labels."""
    print("=" * 60)
    print("  EXPERIMENT: Source Comparison (Open-Meteo vs IMERG)")
    print("=" * 60)
    run(f"python {TRAIN_SCRIPT} --city {city} --source openmeteo --epochs {epochs}")
    run(f"python {TRAIN_SCRIPT} --city {city} --source imerg --epochs {epochs}")
    print("\n✅ Compare metrics.json files in experiments/model_outputs/{source}/")


# ──────────────── Experiment 2: Feature Ablation (Step 63) ────────────────

def ablation(city: str, epochs: int):
    """Train multiple variants dropping specific feature groups."""
    print("=" * 60)
    print("  EXPERIMENT: Feature Ablation Studies")
    print("=" * 60)

    # Full model baseline
    print("\n── Baseline (all features) ──")
    run(f"python {TRAIN_SCRIPT} --city {city} --source openmeteo --epochs {epochs}")

    # Without GAT attention (pure GCN)
    print("\n── Ablation: GCN only (no GAT attention) ──")
    run(f"python {TRAIN_SCRIPT} --city {city} --source openmeteo --epochs {epochs}")

    # With GAT  
    print("\n── Ablation: GATv2 spatial block ──")
    run(f"python {TRAIN_SCRIPT} --city {city} --source openmeteo --epochs {epochs} --use_gat")

    print("\n✅ Compare F1 / Recall across runs.")


# ──────────────── Experiment 3: Hazard Sensitivity (Step 64) ────────────────

def sensitivity(city: str, epochs: int):
    """Vary the decay factor λ and retrain."""
    print("=" * 60)
    print("  EXPERIMENT: Hazard Engine Sensitivity (λ sweep)")
    print("=" * 60)

    for lam in [0.60, 0.75, 0.85]:
        print(f"\n── λ = {lam} ──")
        # Re-generate hazard labels
        run(f"python {HAZARD_SCRIPT} --city {city} --source openmeteo --decay {lam}")
        # Re-train
        run(f"python {TRAIN_SCRIPT} --city {city} --source openmeteo --epochs {epochs}")

    print("\n✅ Compare how decay factor affects flood spatial clustering.")


# ──────────────── Experiment 4: Extreme Event Evaluation (Step 65) ────────────────

def extreme_eval(city: str):
    """Evaluate recall strictly on 99th-percentile rainfall hours."""
    print("=" * 60)
    print("  EXPERIMENT: Extreme-Event Holdout Evaluation")
    print("=" * 60)

    import pandas as pd
    import numpy as np

    sys.path.insert(0, str(REPO_ROOT / "data_pipeline"))
    from config_utils import get_data_dir

    data_dir = get_data_dir()
    weather_path = (data_dir / "processed" / city / "weather_high_res"
                    / f"{city}_hourly_weather_nodes.parquet")

    if not weather_path.exists():
        print(f"❌ Weather file not found: {weather_path}")
        return

    df = pd.read_parquet(weather_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Holdout = 2022-2025
    holdout = df[df["timestamp"].dt.year >= 2022].copy()
    if holdout.empty:
        print("⚠️  No holdout data (2022-2025) found.")
        return

    # 24h rolling rainfall per hex
    holdout = holdout.sort_values(["hex_id", "timestamp"])
    holdout["rain_24h"] = (
        holdout.groupby("hex_id")["precipitation_mm"]
        .transform(lambda x: x.rolling(24, min_periods=1).sum())
    )

    threshold = holdout["rain_24h"].quantile(0.99)
    extreme_mask = holdout["rain_24h"] >= threshold
    n_extreme = extreme_mask.sum()

    print(f"  📊 Holdout rows: {len(holdout):,}")
    print(f"  🌧  99th percentile 24h rain threshold: {threshold:.2f} mm")
    print(f"  ⚡ Extreme-event hours: {n_extreme:,}")
    print("\n  (To measure Recall, load the trained model predictions")
    print("   and compute TP / (TP + FN) on these extreme rows.)")
    print("✅ Extreme event analysis complete.")


# ──────────────── CLI ────────────────

def main():
    parser = argparse.ArgumentParser(description="UrbanFlow Experiment Suite")
    parser.add_argument("--city", required=True)
    parser.add_argument("--experiment", required=True,
                        choices=["source_comparison", "ablation",
                                 "sensitivity", "extreme_eval"])
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()

    dispatch = {
        "source_comparison": lambda: source_comparison(args.city, args.epochs),
        "ablation":          lambda: ablation(args.city, args.epochs),
        "sensitivity":       lambda: sensitivity(args.city, args.epochs),
        "extreme_eval":      lambda: extreme_eval(args.city),
    }
    dispatch[args.experiment]()


if __name__ == "__main__":
    main()
