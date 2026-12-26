"""Physical plausibility checks for the hazard-engine labels (the substitute for real-flood validation).

Runs the exact hourly physics (hazard_engine.simulate_hours) in memory for one year with the
parameters in --config (hydrology section, as written by pick_calibration.py) and reports:

  1. water balance  - rain in, runoff generated, losses, storage change; runoff never exceeds rain
                      and routing conserves water (asserted inside simulate_hours)
  2. rain response  - flooded share of hex-hours rises with the 12-hour rain total
  3. recession      - after the biggest storms the flooded count falls off within hours/days
  4. terrain        - flooding concentrates where water collects (high upstream area, sinks,
                      local low points), not on ridges
  5. sensitivity    - label rate and overlap with the base labels when drain, loss (1-decay),
                      threshold and routing passes change
  6. (optional) --event_dates: city-wide flooded count on given dates vs the year's typical wet day
  7. Phase 1b criteria - flood-hours not concentrated in DEM pits (< 50 %), flooded count halves
                      within ~6-24 h of a peak (median <= 48 h passes), terrain AUC > 0.5,
                      label rate 0.3-3 %. Prints "PHASE 1B CRITERIA MET" or names what failed.

Pit filling and lakes come from the config (hydrology.fill_pits, hydrology.lake_file), through
hazard_engine.build_routing: the same routing the engine uses.

Read-only. Prints a report and writes --out (JSON, refuses to overwrite).

Example (Jupyter):
  cd ~/urbanflow_fix && DATA_ROOT=$R/local_stage/data URBANFLOW_REPO=$PWD \
    python tools/plausibility_checks.py --config config.yaml --year 2022 --out plausibility_2022.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(os.environ.get("URBANFLOW_REPO", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(REPO / "data_pipeline"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hazard_engine as he  # noqa: E402
from calibrate_hazard import load_year  # noqa: E402
from config_utils import get_data_dir  # noqa: E402

CITY = "bengaluru"
_G: dict = {}


def spearman(a, b) -> float:
    return float(pd.Series(a).rank().corr(pd.Series(b).rank()))


def auc(score: np.ndarray, pos: np.ndarray) -> float:
    r = pd.Series(score).rank().to_numpy()
    n1, n0 = pos.sum(), (~pos).sum()
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def simulate(params: dict) -> np.ndarray:
    g = _G
    state = he.new_water_state(g["n"])
    W, _ = he.simulate_hours(g["precip"], g["sm"], g["cn"], state, decay=params["decay"],
                             drain_mm=params["drain"], routing_frac=g["routing_frac"],
                             fractions=g["fractions"], positions=np.arange(g["n"]), full_n=g["n"],
                             dry_hours=g["dry_hours"], substeps=params["substeps"], lake_mask=g["lake_mask"])
    return W


def run_variant(item):
    name, params = item
    W = simulate(params)
    lab = W >= params["thr"]
    return name, params, np.packbits(lab, axis=None), lab.shape, float(lab.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--year", type=int, default=2022)
    ap.add_argument("--event_dates", nargs="*", default=[], help="YYYY-MM-DD dates of known city floods in --year")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; refusing to overwrite")

    hyd = yaml.safe_load(args.config.read_text())["hydrology"]
    base = {"drain": float(hyd["municipal_drain_rate_mm"]), "decay": float(hyd["decay_lambda"]),
            "substeps": int(hyd.get("route_substeps", 1)),
            "thr": float(hyd[hyd.get("target_label", "calibrated_flood_mm")])}
    routing_frac = float(hyd.get("routing_fraction", he.ROUTING_FRACTION))
    dry_hours = int(hyd.get("event_dry_hours", he.DEFAULT_EVENT_DRY_HOURS))
    print(f"parameters: drain {base['drain']} mm/h, decay {base['decay']}, routing passes/h {base['substeps']}, "
          f"flood threshold {base['thr']} mm, routed fraction {routing_frac}, storm ends after {dry_hours} dry h")

    data_dir = get_data_dir()
    import geopandas as gpd
    static = gpd.read_file(data_dir / "raw" / CITY / f"{CITY}_hex_grid_enriched.geojson")
    hex_order = static["hex_id"].astype(str).tolist()
    idx = {h: i for i, h in enumerate(hex_order)}
    n = len(hex_order)
    cn = static["curve_number"].fillna(80).to_numpy(np.float32)
    elev = static["elevation_m"].to_numpy(np.float64)
    edges = pd.read_parquet(data_dir / "processed" / CITY / f"{CITY}_surface_edges.parquet")
    edges = edges[edges["source"].isin(idx) & edges["target"].isin(idx)]
    src, dst = edges["source"].map(idx).to_numpy(), edges["target"].map(idx).to_numpy()
    slope = edges["slope"].to_numpy(np.float32)
    fractions, lake_mask, rinfo = he.build_routing(hex_order, elev, np.stack([src, dst]).astype(np.int64),
                                                   slope, hyd, base_dir=args.config.resolve().parent)

    t0 = time.time()
    precip, sm = load_year(data_dir, args.year, hex_order)
    ts = pd.date_range(f"{args.year}-01-01", periods=precip.shape[0], freq="h", tz="UTC")
    print(f"loaded {args.year}: {precip.shape[0]} hours x {n} hexes ({time.time() - t0:.0f}s)", flush=True)
    _G.update(n=n, cn=cn, precip=precip, sm=sm, fractions=fractions, routing_frac=routing_frac, dry_hours=dry_hours,
              lake_mask=lake_mask)
    report: dict = {"year": args.year, "parameters": base, "routing": rinfo}

    # ---- 1. water balance (base run, with runoff)
    state = he.new_water_state(n)
    W, Rn = he.simulate_hours(precip, sm, cn, state, decay=base["decay"], drain_mm=base["drain"],
                              routing_frac=routing_frac, fractions=fractions, positions=np.arange(n),
                              full_n=n, dry_hours=dry_hours, substeps=base["substeps"], lake_mask=lake_mask)
    rain_tot, runoff_tot = float(precip.sum()), float(Rn.sum())
    over = int((Rn > precip + 1e-4).sum())
    storage_end = float(W[-1].sum())
    to_lakes = float(state.get("lake_in", 0.0))
    losses = runoff_tot - storage_end - to_lakes
    print("\n1. WATER BALANCE (hex-mm summed over the year)")
    print(f"   rain {rain_tot:,.0f}  runoff {runoff_tot:,.0f} (runoff coefficient {runoff_tot / rain_tot:.2f})  "
          f"into lakes {to_lakes:,.0f}  lost to infiltration/drains {losses:,.0f}  stored at year end {storage_end:,.0f}")
    print(f"   hex-hours where runoff > rain: {over}   (must be 0)  | routing conserved water every hour (asserted)")
    report["water_balance"] = {"rain": rain_tot, "runoff": runoff_tot, "runoff_coefficient": runoff_tot / rain_tot,
                               "losses": losses, "into_lakes": to_lakes, "storage_end": storage_end,
                               "runoff_exceeds_rain_hexhours": over}

    lab = W >= base["thr"]
    del Rn

    # ---- 2. rain response
    cs = np.concatenate([np.zeros((1, n), np.float32), np.cumsum(precip, 0, dtype=np.float64).astype(np.float32)])
    r12 = cs[1:] - cs[np.maximum(np.arange(1, len(cs)) - 12, 0)]
    bins = [0, 0.1, 5, 10, 20, 40, 60, 80, 1e9]
    names = ["0", "0.1-5", "5-10", "10-20", "20-40", "40-60", "60-80", ">80"]
    b = np.digitize(r12, bins[1:-1])
    share = [float(lab[b == k].mean()) if (b == k).any() else float("nan") for k in range(len(names))]
    count = [int((b == k).sum()) for k in range(len(names))]
    print("\n2. RAIN RESPONSE: flooded share of hex-hours by 12-hour rain at the hex (mm)")
    for nm, s, c in zip(names, share, count):
        print(f"   {nm:>6s} mm: {s:8.3%}   ({c:,} hex-hours)")
    # from the first rainy bin upward (the 0 mm bin also holds water left over from earlier storms)
    valid = [s for s in share[1:] if s == s]
    mono = all(x <= y + 1e-9 for x, y in zip(valid, valid[1:]))
    print(f"   increases with rain (0.1 mm bin upward): {'YES' if mono else 'NO (check)'}")
    report["rain_response"] = {"bins_mm": names, "flooded_share": share, "hex_hours": count, "monotonic": mono}
    del r12, b

    # ---- 3. recession after the biggest storms
    city = lab.sum(1)
    peaks = []
    for t in np.argsort(-city):
        if city[t] == 0 or len(peaks) == 5:
            break
        if all(abs(t - p) > 72 for p in peaks):
            peaks.append(int(t))
    lags = [0, 3, 6, 12, 24, 48]
    print("\n3. RECESSION: flooded hexes at the 5 biggest peaks and hours after")
    rec = []
    for p in sorted(peaks):
        row = [int(city[p + L]) if p + L < len(city) else None for L in lags]
        rec.append({"peak_utc": str(ts[p]), "flooded": row})
        print(f"   {str(ts[p])[:16]}  " + "  ".join(f"+{L}h:{v}" for L, v in zip(lags, row)))
    half = []
    for p in peaks:
        after = np.flatnonzero(city[p:] <= city[p] / 2)
        half.append(int(after[0]) if len(after) else None)
    print(f"   hours until the flooded count halves: {half}")
    report["recession"] = {"lags_h": lags, "events": rec, "halving_hours": half}

    # ---- 4. terrain
    flood_hours = lab.sum(0)
    ever = flood_hours > 0
    down = slope > 0
    order = np.argsort(-elev)
    steep = pd.DataFrame({"s": src[down], "d": dst[down], "w": slope[down]}).sort_values("w").groupby("s").tail(1)
    nxt = np.full(n, -1); nxt[steep.s.to_numpy()] = steep.d.to_numpy()
    acc = np.ones(n)
    for i in order:
        if nxt[i] >= 0:
            acc[nxt[i]] += acc[i]
    nb_mean = pd.Series(elev[dst]).groupby(src).mean().reindex(range(n)).to_numpy()
    rel = elev - nb_mean   # negative = lower than its neighbours
    sink = ~np.isin(np.arange(n), src[down])
    print("\n4. TERRAIN: do flooded hexes sit where water collects? (AUC 0.5 = no relation)")
    t_auc = {"upstream_area": auc(np.log(acc), ever), "lower_than_neighbours": auc(-rel, ever),
             "is_sink": auc(sink.astype(float), ever)}
    for k, v in t_auc.items():
        print(f"   ever-flooded vs {k:22s} AUC {v:.3f}")
    rho = spearman(np.log(acc), flood_hours)
    print(f"   flood-hours vs upstream area Spearman {rho:+.3f}")
    print(f"   flood-hours: sinks {flood_hours[sink].mean():.1f} h/yr vs others {flood_hours[~sink].mean():.1f} h/yr")
    tot_fh = float(flood_hours.sum())
    sink_share = float(flood_hours[sink].sum() / tot_fh) if tot_fh else float("nan")
    print(f"   share of all flood-hours in the {int(sink.sum())} DEM pits: {sink_share:.1%}"
          f"   (before pit filling ~100 %; lake hexes: {rinfo['lake_hexes']}, never flooded)")
    report["terrain"] = {"auc_ever_flooded": t_auc, "spearman_floodhours_upstream_area": rho,
                         "mean_flood_hours_sink": float(flood_hours[sink].mean()),
                         "mean_flood_hours_other": float(flood_hours[~sink].mean()),
                         "dem_sinks": int(sink.sum()), "sink_share_of_flood_hours": sink_share}

    # ---- 6. known dates (optional)
    if args.event_dates:
        daily = pd.Series(city, index=ts).resample("D").max()
        wet_days = pd.Series(precip.mean(1), index=ts).resample("D").sum()
        typical = float(daily[wet_days > 5].median()) if (wet_days > 5).any() else float("nan")
        print(f"\n6. KNOWN FLOOD DATES (daily max flooded hexes; typical wet day {typical:.0f})")
        ev = {}
        for d in args.event_dates:
            v = daily.get(pd.Timestamp(d, tz="UTC"))
            rank = int((daily > v).sum()) + 1 if v is not None else None
            ev[d] = {"max_flooded_hexes": None if v is None else int(v), "rank_among_days": rank}
            print(f"   {d}: {ev[d]['max_flooded_hexes']} hexes (rank {rank} of {len(daily)} days)")
        report["event_dates"] = {"typical_wet_day": typical, "events": ev}
    del W

    # ---- 5. sensitivity
    loss = 1 - base["decay"]
    variants = {
        "drain -20%": {**base, "drain": base["drain"] * 0.8},
        "drain +20%": {**base, "drain": base["drain"] * 1.2},
        "loss -20%": {**base, "decay": 1 - loss * 0.8},
        "loss +20%": {**base, "decay": 1 - loss * 1.2},
        "routing passes 1" if base["substeps"] != 1 else "routing passes 3": {**base, "substeps": 1 if base["substeps"] != 1 else 3},
    }
    print("\n5. SENSITIVITY: label rate and overlap (Jaccard of flooded hex-hours) with the base labels")
    print(f"   base: rate {lab.mean():.3%}")
    sens = {"base_rate": float(lab.mean())}
    variants["threshold -20%"] = {**base, "thr": base["thr"] * 0.8}
    variants["threshold +20%"] = {**base, "thr": base["thr"] * 1.2}
    import multiprocessing as mp
    with ProcessPoolExecutor(max_workers=min(args.workers, len(variants)), mp_context=mp.get_context("fork")) as ex:
        for name, params, packed, shape, rate in ex.map(run_variant, variants.items()):
            other = np.unpackbits(packed)[: shape[0] * shape[1]].reshape(shape).astype(bool)
            inter, union = int((other & lab).sum()), int((other | lab).sum())
            jac = inter / union if union else float("nan")
            sens[name] = {"rate": rate, "jaccard_with_base": jac, "params": params}
            print(f"   {name:18s} rate {rate:7.3%}  ({rate / lab.mean():4.2f}x base)  overlap {jac:.2f}")
    report["sensitivity"] = sens

    # ---- 7. Phase 1b success criteria
    halves = [h for h in half if h is not None]
    med_half = float(np.median(halves)) if halves else float("nan")
    rate = float(lab.mean())
    crit = {
        "sink_share_below_0.5": bool(sink_share == sink_share and sink_share < 0.5),
        "halving_median_le_48h": bool(med_half == med_half and med_half <= 48),
        "terrain_auc_above_0.5": bool(t_auc["upstream_area"] > 0.5),
        "rate_0.3_to_3pct": bool(0.003 <= rate <= 0.03),
    }
    print("\n7. PHASE 1B CRITERIA")
    print(f"   flood-hours in DEM pits {sink_share:.1%} (< 50 %): {'OK' if crit['sink_share_below_0.5'] else 'NO'}")
    print(f"   median hours to halve after a peak {med_half:.0f} h (target 6-24, <= 48 passes): "
          f"{'OK' if crit['halving_median_le_48h'] else 'NO'}")
    print(f"   terrain AUC (upstream area) {t_auc['upstream_area']:.3f} (> 0.5): {'OK' if crit['terrain_auc_above_0.5'] else 'NO'}")
    print(f"   label rate {rate:.3%} (0.3-3 %): {'OK' if crit['rate_0.3_to_3pct'] else 'NO'}")
    failed = [k for k, v in crit.items() if not v]
    print("PHASE 1B CRITERIA MET" if not failed else f"PHASE 1B CRITERIA NOT MET: {', '.join(failed)}")
    report["phase1b_criteria"] = {**crit, "median_halving_hours": med_half, "label_rate": rate, "failed": failed}

    args.out.write_text(json.dumps(report, indent=2, default=str))
    print(f"\nwrote {args.out}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
