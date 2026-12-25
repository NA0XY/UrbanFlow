"""Pick hazard-engine parameters from calibrate_hazard.py output and write them into a config.yaml.

Default rule ("hotspot" mode) needs the simulation to agree with the 26 BBMP hotspots.
With --surrogate the hotspot requirement is dropped: the labels are then the hydrologic
simulator's own output and the GNN is trained as a fast surrogate of that simulator
(hotspot AUC is still reported, for honesty in the write-up).

Rule (in order):
  1. keep rows with 0.3-3 % positive hex-hours in every calibration year,
     at least 15 of the 26 hotspots flooded at least once, and top1pct_share < 0.5
     (labels not concentrated in a handful of hexes, i.e. no routing-style artefact);
  2. hotspot mode: highest hotspot AUC; ties -> higher threshold (more severe floods).
     surrogate mode: most routing passes per hour (physically realistic flow speed), then the
     highest threshold (closest to real flooding), then the rate closest to 1 %.
If nothing passes, relax to 0.1-5 % and >= 10 hotspots. If still nothing: exit 1.
Phase 1b grids (calib_v4+) also carry sink_share (share of flood-hours in raw-DEM pits); rows with
sink_share >= 0.5 are dropped (labels would again be ponds), and fill_pits / lake_file /
lake_min_fraction are copied into the config so the engine runs the same physics.

Writes into --config (hydrology section):
  municipal_drain_rate_mm, route_substeps, calibrated_flood_mm, target_label: calibrated_flood_mm,
  decay_lambda, calibration_note
and prints the --decay value to pass to hazard_engine.py.
A copy of the original config is saved as <config>.before_calibration (once).
"""
import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd
import yaml


def pick(df: pd.DataFrame, lo: float, hi: float, min_hot: int, surrogate: bool = False) -> pd.DataFrame:
    ok = df[(df.min_rate >= lo) & (df.max_rate <= hi) & (df.hotspots_ever_flooded >= min_hot) & (df.top1pct_share < 0.5)]
    if "sink_share" in ok.columns:
        ok = ok[ok.sink_share.fillna(1.0) < 0.5]
    if surrogate:
        ok = ok.assign(_dist=(((ok.min_rate + ok.max_rate) / 2) - 0.01).abs())
        return ok.sort_values(["substeps", "threshold_mm", "_dist"], ascending=[False, False, True])
    return ok.sort_values(["hotspot_auc", "threshold_mm"], ascending=[False, False])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--surrogate", action="store_true",
                    help="do not require hotspot agreement (labels = simulator output)")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    if "substeps" not in df.columns:
        df["substeps"] = 1
    hot1, hot2 = (0, 0) if args.surrogate else (15, 10)
    best = pick(df, 0.003, 0.03, hot1, args.surrogate)
    band = "0.3-3 %"
    if best.empty:
        best = pick(df, 0.001, 0.05, hot2, args.surrogate)
        band = "0.1-5 % (relaxed)"
    if best.empty:
        print("NO CANDIDATE: no parameter set gives a trainable, hotspot-consistent label rate.")
        print("Closest rows by hotspot AUC:")
        print(df.sort_values("hotspot_auc", ascending=False).head(8).to_string(index=False))
        sys.exit(1)

    r = best.iloc[0]
    print(f"Chosen ({band}): drain={r.drain_mm} mm/h  decay={r.decay}  routing passes/h={int(r.substeps)}  "
          f"threshold={r.threshold_mm} mm")
    print(f"  label rate per year: {r.min_rate:.3%} .. {r.max_rate:.3%}")
    print(f"  hotspot AUC {r.hotspot_auc:.3f}  hotspots flooded {int(r.hotspots_ever_flooded)}/26  "
          f"hexes ever flooded {int(r.hexes_ever_flooded)}  top-1% share {r.top1pct_share:.2f}")
    if "sink_share" in r.index:
        print(f"  share of flood-hours in DEM pits {r.sink_share:.2f}  pit filling {bool(r.fill_pits)}  "
              f"lake hexes {int(r.lake_hexes)}")

    backup = args.config.with_name(args.config.name + ".before_calibration")
    if not backup.exists():
        shutil.copy2(args.config, backup)
    cfg = yaml.safe_load(args.config.read_text())
    hyd = cfg.setdefault("hydrology", {})
    hyd["municipal_drain_rate_mm"] = float(r.drain_mm)
    hyd["decay_lambda"] = float(r.decay)
    hyd["route_substeps"] = int(r.substeps)
    hyd["calibrated_flood_mm"] = float(r.threshold_mm)
    hyd["target_label"] = "calibrated_flood_mm"
    if "fill_pits" in r.index:
        hyd["fill_pits"] = bool(r.fill_pits)
        lake = r.get("lake_file")
        if isinstance(lake, str) and lake.strip():
            hyd["lake_file"] = lake.strip()
            hyd["lake_min_fraction"] = float(r.lake_min_fraction)
        else:
            hyd.pop("lake_file", None)
    mode = "surrogate (labels = simulator output)" if args.surrogate else "hotspot-calibrated"
    hyd["calibration_note"] = (f"{mode}; calibrate_hazard.py: hotspot AUC {r.hotspot_auc:.3f}, "
                               f"rate {r.min_rate:.3%}-{r.max_rate:.3%}")
    print(f"Mode: {mode}")
    args.config.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"Wrote hydrology settings to {args.config}")
    print(f"DECAY={r.decay}")


if __name__ == "__main__":
    main()
