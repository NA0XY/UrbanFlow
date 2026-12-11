"""Calibrate the hazard engine's drain rate, decay and flood threshold against known hotspots.

Runs the exact hourly physics of data_pipeline/hazard_engine.simulate_hours in memory (no
parquet output) for a few calibration years and a grid of (drain_mm, decay). For each
(drain, decay, threshold) it reports:
  * positive label rate per year (target: trainable, ~0.3-3 % of hex-hours)
  * hotspot AUC: do hexes that flood most often include the BBMP hotspots?
    (ranks all hexes by flood-hours; 26 hotspot hexes vs the rest; unlabelled != negative,
    so this is a ranking sanity check, not a precision measure)
  * top-1 % share: fraction of positives in the 1 % most-flooded hexes (artefact check)

Read-only: prints a table and writes a CSV to --out.

Example (Jupyter):
  DATA_ROOT=.../local_stage/data python tools/calibrate_hazard.py \
      --hotspots bengaluru_empirical_ground_truth.geojson --years 2020 2022 2024 --out calib.csv
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(os.environ.get("URBANFLOW_REPO", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(REPO / "data_pipeline"))
import hazard_engine as he  # noqa: E402
from config_utils import get_data_dir  # noqa: E402

CITY = "bengaluru"
_G: dict = {}


def load_year(data_dir: Path, year: int, hex_order: list[str]):
    wx = data_dir / "processed" / CITY / "weather_high_res"
    weather_path = wx / f"{CITY}_hourly_weather_nodes.parquet"
    mapping_path = wx / f"{CITY}_hex_weather_mapping.parquet"
    df = he._load_hex_weather_slice(weather_path, mapping_path,
                                    pd.Timestamp(f"{year}-01-01", tz="UTC"), pd.Timestamp(f"{year + 1}-01-01", tz="UTC"))
    ts = sorted(df["timestamp"].unique())
    precip = (df.pivot_table(index="timestamp", columns="hex_id", values="precipitation_mm", aggfunc="first")
              .reindex(index=ts, columns=hex_order).fillna(0.0).to_numpy(np.float32))
    sm_col = "soil_moisture_0_to_7cm" if "soil_moisture_0_to_7cm" in df.columns else "soil_moisture"
    sm = (df.pivot_table(index="timestamp", columns="hex_id", values=sm_col, aggfunc="first")
          .reindex(index=ts, columns=hex_order).to_numpy(np.float32))
    sm = he.forward_fill_nan_limit(sm, limit=6)
    np.nan_to_num(sm, copy=False, nan=0.0)
    return precip, sm


def run_config(args):
    drain, decay, substeps = args
    g = _G
    out = []
    flood_hours = {thr: np.zeros(g["n"], dtype=np.int64) for thr in g["thresholds"]}
    rates = {thr: [] for thr in g["thresholds"]}
    max_depth = 0.0
    for year in g["years"]:
        precip, sm = g["data"][year]
        state = he.new_water_state(g["n"])
        W, _ = he.simulate_hours(precip, sm, g["cn"], state, decay=decay, drain_mm=drain,
                                 routing_frac=g["routing_frac"], fractions=g["fractions"],
                                 positions=g["positions"], full_n=g["n"], dry_hours=g["dry_hours"],
                                 substeps=substeps)
        max_depth = max(max_depth, float(W.max()))
        for thr in g["thresholds"]:
            hit = W >= thr
            flood_hours[thr] += hit.sum(axis=0)
            rates[thr].append(float(hit.mean()))
        del W
    hot = g["hot_mask"]
    for thr in g["thresholds"]:
        fh = flood_hours[thr]
        ranks = pd.Series(fh).rank(method="average").to_numpy()
        n_pos, n_neg = hot.sum(), (~hot).sum()
        auc = (ranks[hot].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg) if fh.any() else float("nan")
        total = fh.sum()
        top = np.sort(fh)[::-1][: max(1, len(fh) // 100)].sum() / total if total else float("nan")
        out.append({
            "drain_mm": drain, "decay": decay, "substeps": substeps, "threshold_mm": thr,
            **{f"rate_{y}": r for y, r in zip(g["years"], rates[thr])},
            "min_rate": min(rates[thr]), "max_rate": max(rates[thr]),
            "hotspot_auc": auc, "hotspots_ever_flooded": int((fh[hot] > 0).sum()),
            "hexes_ever_flooded": int((fh > 0).sum()), "top1pct_share": top, "max_depth_mm": max_depth,
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hotspots", type=Path, required=True)
    ap.add_argument("--years", type=int, nargs="+", default=[2020, 2022, 2024])
    ap.add_argument("--drains", type=float, nargs="+", default=[2.0, 5.0, 10.0, 22.5])
    ap.add_argument("--decays", type=float, nargs="+", default=[0.75, 0.85, 0.92])
    ap.add_argument("--substeps", type=int, nargs="+", default=[1],
                    help="routing passes per hour (hydrology.route_substeps)")
    ap.add_argument("--thresholds", type=float, nargs="+", default=[25, 50, 100, 150])
    ap.add_argument("--routing_frac", type=float, default=he.ROUTING_FRACTION)
    ap.add_argument("--dry_hours", type=int, default=he.DEFAULT_EVENT_DRY_HOURS)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    data_dir = get_data_dir()
    import geopandas as gpd
    static = gpd.read_file(data_dir / "raw" / CITY / f"{CITY}_hex_grid_enriched.geojson")
    hex_order = static["hex_id"].astype(str).tolist()
    idx = {h: i for i, h in enumerate(hex_order)}
    cn = static["curve_number"].fillna(80).to_numpy(np.float32)

    edges = pd.read_parquet(data_dir / "processed" / CITY / f"{CITY}_surface_edges.parquet")
    edges = edges[edges["source"].isin(idx) & edges["target"].isin(idx)]
    ei = np.stack([edges["source"].map(idx).to_numpy(), edges["target"].map(idx).to_numpy()]).astype(np.int64)
    fractions = he.precompute_routing_fractions(ei, edges["slope"].to_numpy(np.float32), len(hex_order))

    hot_ids = {f["properties"]["hex_id"] for f in json.loads(args.hotspots.read_text(encoding="utf-8"))["features"]}
    hot_mask = np.array([h in hot_ids for h in hex_order])
    print(f"hexes {len(hex_order)}, hotspots matched {hot_mask.sum()}/{len(hot_ids)}", flush=True)

    t0 = time.time()
    data = {y: load_year(data_dir, y, hex_order) for y in args.years}
    print(f"loaded {args.years} in {time.time() - t0:.0f}s", flush=True)

    _G.update(n=len(hex_order), cn=cn, fractions=fractions, positions=np.arange(len(hex_order)),
              hot_mask=hot_mask, years=args.years, data=data, thresholds=args.thresholds,
              routing_frac=args.routing_frac, dry_hours=args.dry_hours)

    grid = list(itertools.product(args.drains, args.decays, args.substeps))
    rows = []
    import multiprocessing as mp
    with ProcessPoolExecutor(max_workers=min(args.workers, len(grid)), mp_context=mp.get_context("fork")) as ex:
        for res in ex.map(run_config, grid):
            rows.extend(res)
            r = res[0]
            print(f"  done drain={r['drain_mm']} decay={r['decay']} substeps={r['substeps']} max_depth={r['max_depth_mm']:.1f} mm "
                  f"({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows).sort_values(["threshold_mm", "substeps", "drain_mm", "decay"])
    df.to_csv(args.out, index=False)
    pd.set_option("display.width", 250)
    cols = ["drain_mm", "decay", "substeps", "threshold_mm", "min_rate", "max_rate", "hotspot_auc",
            "hotspots_ever_flooded", "hexes_ever_flooded", "top1pct_share"]
    print(df[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    ok = df[(df.min_rate >= 0.003) & (df.max_rate <= 0.03)]
    print("\ncandidates with 0.3-3 % positives in every year, best hotspot AUC first:")
    print(ok.sort_values("hotspot_auc", ascending=False)[cols].head(10).to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
