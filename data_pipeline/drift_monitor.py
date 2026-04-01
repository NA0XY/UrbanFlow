"""
Population Stability Index based input drift detection for live weather features.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    breakpoints = np.linspace(0, 100, bins + 1)
    expected_bins = np.percentile(expected, breakpoints)
    expected_pct = np.histogram(expected, bins=expected_bins)[0] / max(len(expected), 1)
    actual_pct = np.histogram(actual, bins=expected_bins)[0] / max(len(actual), 1)

    expected_pct = np.clip(expected_pct, 1e-4, None)
    actual_pct = np.clip(actual_pct, 1e-4, None)
    psi = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
    return float(psi)


def check_feature_drift(training_stats_path: Path, live_features: dict) -> dict:
    stats = json.loads(training_stats_path.read_text(encoding="utf-8"))
    report = {}

    for feature, live_vals in live_features.items():
        if feature not in stats:
            continue
        s = stats[feature]
        training_sample = np.random.normal(s["mean"], max(s["std"], 1e-6), size=1000)
        psi = compute_psi(training_sample, np.array(live_vals))
        report[feature] = {
            "psi": round(psi, 4),
            "status": "OK" if psi < 0.1 else "WARN" if psi < 0.2 else "DRIFT",
        }

    return report
