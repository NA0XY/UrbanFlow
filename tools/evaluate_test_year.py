"""Score the trained GNN and simple baselines on the held-out test year (never seen in training
or model selection), using exactly the same hex-hours for every method.

Task (same as the GNN's, read from the run's config_snapshot.yaml `task:`): from data up to t-1
(12-hour input window t-12 .. t-1) predict the hazard-engine flood label at hour t+L-1, where
L = lead_hours (1 = next hour; Phase 1b trains L = 3). Every method scores the same hex-hours.

Methods
  gnn             the deployed model (<run_dir>/best_model.pt); gets the water-depth channel when
                  the run was trained with --depth_input
  persistence     label at t-1 (the simulator's state when the forecast is made) - the bar to beat
  depth_now       simulated water depth at t-1 (score 1 - exp(-depth / flood threshold)); with its
                  threshold tuned on the validation year this is the best "depth now >= x" rule
  rain_12h        12-hour rain total at the hex
  logistic        logistic regression on the 16 static features + rain (1 h, 3 h, 12 h sums)
                  + last-hour soil moisture / API / dynamic CN. Fitted on the validation year.
  logistic_depth  the same plus the water depth at t-1 and its change over the last hour
  climatology     constant base rate (PR-AUC = positive rate; F1 = 0)

Thresholds: every method's decision threshold is chosen on the VALIDATION year (max F1) and then
applied unchanged to the test year. The GNN is also reported at the fixed 0.5 threshold.
Scores use histograms of 2,000 bins for PR-AUC / ROC-AUC (exact for binary methods).

Writes <out> (JSON, refuses to overwrite) and prints a table.

Example (Jupyter):
  cd ~/urbanflow_train_v3
  DATA_ROOT=$PWD/data python ~/urbanflow_fix/tools/evaluate_test_year.py \
      --run_dir <run_dir> --data_dir $PWD/data --out <run_dir>/test_eval.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = Path(os.environ.get("URBANFLOW_REPO", Path.cwd()))
sys.path.insert(0, str(REPO))

from model_training.models import UrbanFlowSTGNN  # noqa: E402
from model_training.train_gnn import (  # noqa: E402
    find_feature_index,
    load_fold_tensors,
    load_init_weights,
    load_or_build_static_graph_cache,
    load_state_into,
    DEPTH_COL,
    DEPTH_LOG_DIVISOR,
)

BINS = 2000


class Hist:
    """Positive/negative score histograms on [0, 1] for one method and one year."""

    def __init__(self):
        self.pos = np.zeros(BINS, dtype=np.int64)
        self.neg = np.zeros(BINS, dtype=np.int64)

    def add(self, score: np.ndarray, label: np.ndarray):
        b = np.clip((score * BINS).astype(np.int64), 0, BINS - 1)
        lab = label.astype(bool)
        self.pos += np.bincount(b[lab], minlength=BINS)
        self.neg += np.bincount(b[~lab], minlength=BINS)

    def at(self, thr: float) -> dict:
        k = int(np.clip(np.ceil(thr * BINS - 1e-9), 0, BINS))
        tp, fp = int(self.pos[k:].sum()), int(self.neg[k:].sum())
        fn = int(self.pos.sum()) - tp
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        csi = tp / (tp + fp + fn) if tp + fp + fn else 0.0
        return {"threshold": thr, "f1": f1, "precision": p, "recall": r, "csi": csi, "far": 1 - p if tp + fp else 0.0}

    def best_threshold(self) -> float:
        best, best_f1 = 0.5, -1.0
        for k in range(1, BINS):
            f1 = self.at(k / BINS)["f1"]
            if f1 > best_f1:
                best, best_f1 = k / BINS, f1
        return best

    def pr_auc(self) -> float:
        tp = np.cumsum(self.pos[::-1]).astype(float)
        fp = np.cumsum(self.neg[::-1]).astype(float)
        P = tp[-1]
        if P == 0:
            return float("nan")
        prec = tp / np.maximum(tp + fp, 1)
        rec = tp / P
        return float(np.sum(np.diff(np.concatenate([[0.0], rec])) * prec))

    def roc_auc(self) -> float:
        P, N = self.pos.sum(), self.neg.sum()
        if P == 0 or N == 0:
            return float("nan")
        neg_below = np.cumsum(self.neg) - self.neg
        return float((np.sum(self.pos * neg_below) + 0.5 * np.sum(self.pos * self.neg)) / (P * N))

    def rate(self) -> float:
        tot = self.pos.sum() + self.neg.sum()
        return float(self.pos.sum() / tot) if tot else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True, type=Path)
    ap.add_argument("--data_dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr_negatives", type=int, default=3_000_000)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; refusing to overwrite")

    split = json.loads((args.run_dir / "split.json").read_text())
    train_years = [int(y) for y in split["train_years"]]
    val_year = int(split["val_years"][-1])
    if not split.get("test_years"):
        raise SystemExit("this run has no held-out test year (split.json test_years is empty)")
    test_year = int(split["test_years"][0])
    cfg = yaml.safe_load((args.run_dir / "config_snapshot.yaml").read_text())
    city, source, A = cfg["city"], cfg["source"], cfg["architecture"]
    seq_len = int(cfg["hydrology"]["time_of_concentration_hours"])
    task = cfg.get("task") or {}
    lead = int(split.get("lead_hours", task.get("lead_hours", 1)))
    depth_input = bool(split.get("depth_input", task.get("depth_input", False)))
    if split.get("future_rain", task.get("future_rain", False)):
        raise SystemExit("this run uses --future_rain: score it with tools/evaluate_lead_run.py")
    off = lead - 1
    hyd = cfg.get("hydrology", {})
    flood_mm = float(hyd.get(hyd.get("target_label", "calibrated_flood_mm"), 50.0) or 50.0)
    print(f"train {train_years[0]}-{train_years[-1]} | val (thresholds, LR fit) {val_year} | TEST {test_year} | "
          f"lead {lead} h (inputs t-{seq_len}..t-1 -> label at t+{off}) | GNN depth input {'ON' if depth_input else 'off'}",
          flush=True)

    t0 = time.time()
    # the depth channel is always loaded (baselines use it); the GNN only sees it if it was trained with it
    dyn, lab, ts, dyn_cols, means, stds = load_fold_tensors(
        data_dir=args.data_dir, city=city, source=source, fold_years=[val_year, test_year],
        train_years=train_years, return_scaler=True, include_depth=True)
    di = dyn_cols.index(DEPTH_COL)
    depth_mm = np.expm1(dyn[:, :, di].numpy().astype(np.float32) * DEPTH_LOG_DIVISOR).clip(min=0)
    gnn_cols = dyn_cols if depth_input else [c for c in dyn_cols if c != DEPTH_COL]
    gnn_idx = [dyn_cols.index(c) for c in gnn_cols]
    years = np.array([t.year for t in ts])
    print(f"loaded tensors {tuple(dyn.shape)} in {time.time() - t0:.0f}s", flush=True)

    sp = load_or_build_static_graph_cache(args.data_dir, city)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_static = sp["x_static"].to(device)
    edge_index = sp["edge_index"].to(device)
    edge_attr = sp["edge_attr"].to(device) if sp["edge_attr"] is not None else None
    elev_idx = find_feature_index(list(sp["feature_cols"]), ["elevation_m", "elevation"])

    model = UrbanFlowSTGNN(
        static_dim=x_static.shape[1], dynamic_dim=len(gnn_cols), hidden_dim=A["hidden_dim"],
        seq_len=seq_len, use_gat=True, gat_heads=A["gat_heads"], dropout=A["dropout"],
        num_spatial_layers=A["num_spatial_layers"], gru_layers=A["gru_layers"],
    ).to(device)
    res = load_state_into(model, load_init_weights(args.run_dir / "best_model.pt"), strict=False)
    assert not res.missing_keys, res
    model.eval()

    # raw rain (mm) and its running sums for the baselines
    ri = find_feature_index(dyn_cols, ["precipitation_mm", "rainfall", "rain", "precip"])
    rc = dyn_cols[ri]
    rain = (dyn[:, :, ri].numpy().astype(np.float32) * stds[rc] + means[rc]).clip(min=0)
    cs = np.concatenate([np.zeros((1, rain.shape[1]), np.float32), np.cumsum(rain, axis=0, dtype=np.float64).astype(np.float32)])

    def rain_sum(t: int, h: int) -> np.ndarray:  # sum over hours t-h .. t-1
        return cs[t] - cs[max(t - h, 0)]

    other = [i for i in range(len(dyn_cols)) if i not in (ri, di)]
    xs = sp["x_static"].numpy().astype(np.float32)

    def lr_features(t: int, with_depth: bool = False) -> np.ndarray:
        n = xs.shape[0]
        dynf = np.stack([np.log1p(rain[t - 1]), np.log1p(rain_sum(t, 3)), np.log1p(rain_sum(t, 12))], 1)
        last = dyn[t - 1][:, other].numpy().astype(np.float32)
        parts = [xs, dynf, last]
        if with_depth:
            d1, d2 = np.log1p(depth_mm[t - 1]), np.log1p(depth_mm[t - 2])
            parts.append(np.stack([d1, d1 - d2], 1))
        return np.concatenate(parts, 1).reshape(n, -1)

    # windows end at t (inputs t-seq_len .. t-1); the target hour is t+off and decides the year
    T = dyn.shape[0]
    val_t = [t for t in range(seq_len, T - off) if years[t + off] == val_year]
    test_t = [t for t in range(seq_len, T - off) if years[t + off] == test_year]

    # ---- fit logistic regression on the validation year (all positives + sampled negatives)
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(0)
    neg_per_hour = max(1, args.lr_negatives // max(len(val_t), 1))
    rows = []   # (t, positive hex idx, sampled negative hex idx): same samples for both regressions
    for t in val_t:
        y = lab[t + off].numpy().astype(bool)
        neg = np.flatnonzero(~y)
        rows.append((t, np.flatnonzero(y), rng.choice(neg, size=min(neg_per_hour, len(neg)), replace=False)))
    LR = {}
    for name, wd in (("logistic", False), ("logistic_depth", True)):
        Xp, Xn = [], []
        for t, pi, ni in rows:
            F = lr_features(t, wd)
            Xp.append(F[pi]); Xn.append(F[ni])
        Xp, Xn = np.concatenate(Xp), np.concatenate(Xn)
        X = np.concatenate([Xp, Xn]); Y = np.r_[np.ones(len(Xp)), np.zeros(len(Xn))]
        sc = StandardScaler().fit(X)
        LR[name] = (sc, LogisticRegression(max_iter=300, class_weight="balanced").fit(sc.transform(X), Y), wd)
        print(f"{name} fitted on {len(Xp):,} positive / {len(Xn):,} negative {val_year} hex-hours "
              f"({time.time() - t0:.0f}s)", flush=True)
        del X, Xp, Xn

    methods = ["gnn", "persistence", "depth_now", "rain_12h", "logistic", "logistic_depth", "climatology"]
    H = {(m, y): Hist() for m in methods for y in (val_year, test_year)}
    base_rate = None
    viol_num = viol_den = 0
    if elev_idx is not None:
        elev = x_static[:, elev_idx]
        down = elev[edge_index[0]] > elev[edge_index[1]]
        vsrc, vdst = edge_index[0][down], edge_index[1][down]

    for year, tlist in ((val_year, val_t), (test_year, test_t)):
        for i in range(0, len(tlist), args.batch):
            chunk = tlist[i:i + args.batch]
            x = torch.stack([dyn[t - seq_len:t][:, :, gnn_idx] for t in chunk]).to(device, torch.float32)
            with torch.no_grad(), torch.amp.autocast(device_type="cuda", enabled=device.type == "cuda"):
                out = model(x_static, x.permute(0, 2, 1, 3), edge_index, edge_attr)
            p = out["flood_prob"].float().clamp(0, 1).reshape(len(chunk), -1)
            if year == test_year and elev_idx is not None:
                viol_num += int((p[:, vsrc] > p[:, vdst] + 0.1).sum())
                viol_den += p.shape[0] * len(vsrc)
            p = p.cpu().numpy()
            for j, t in enumerate(chunk):
                y = lab[t + off].numpy()
                H["gnn", year].add(p[j], y)
                H["persistence", year].add(lab[t - 1].numpy().astype(np.float32), y)
                H["depth_now", year].add(1 - np.exp(-depth_mm[t - 1] / flood_mm), y)
                H["rain_12h", year].add(1 - np.exp(-rain_sum(t, 12) / 20.0), y)
                for name, (sc, model_lr, wd) in LR.items():
                    H[name, year].add(model_lr.predict_proba(sc.transform(lr_features(t, wd)))[:, 1], y)
                if base_rate is None:
                    base_rate = float(sum(lab[tt + off].float().mean() for tt in val_t[::24]) / len(val_t[::24]))
                H["climatology", year].add(np.full(y.shape, base_rate, np.float32), y)
        print(f"scored {year}: {len(tlist)} hours ({time.time() - t0:.0f}s)", flush=True)

    results = {"train_years": train_years, "val_year": val_year, "test_year": test_year,
               "lead_hours": lead, "gnn_depth_input": depth_input, "flood_threshold_mm": flood_mm,
               "test_positive_rate": H["gnn", test_year].rate(), "methods": {}}
    print(f"\nTEST {test_year}  (lead {lead} h; positive rate {results['test_positive_rate']:.3%}; thresholds chosen on {val_year})")
    print(f"{'method':14s} {'thr':>6s} {'F1':>7s} {'prec':>7s} {'recall':>7s} {'CSI':>7s} {'PR-AUC':>7s} {'ROC-AUC':>7s}")
    for m in methods:
        thr = 0.5 if m in ("persistence", "climatology") else H[m, val_year].best_threshold()
        r = H[m, test_year].at(thr)
        r.update(pr_auc=H[m, test_year].pr_auc(), roc_auc=H[m, test_year].roc_auc())
        results["methods"][m] = r
        print(f"{m:14s} {thr:6.3f} {r['f1']:7.4f} {r['precision']:7.4f} {r['recall']:7.4f} {r['csi']:7.4f} "
              f"{r['pr_auc']:7.4f} {r['roc_auc']:7.4f}")
    g05 = H["gnn", test_year].at(0.5)
    results["methods"]["gnn_at_0.5"] = g05
    print(f"{'gnn @0.5':14s} {0.5:6.3f} {g05['f1']:7.4f} {g05['precision']:7.4f} {g05['recall']:7.4f} {g05['csi']:7.4f}")
    if viol_den:
        results["gnn_test_violation_rate"] = viol_num / viol_den
        print(f"GNN uphill-violation rate on {test_year}: {viol_num / viol_den:.4f}")
    baselines = ("persistence", "depth_now", "rain_12h", "logistic", "logistic_depth")
    best_f1 = max(baselines, key=lambda m: results["methods"][m]["f1"])
    best_pr = max(baselines, key=lambda m: results["methods"][m]["pr_auc"])
    g = results["methods"]["gnn"]
    beats_f1 = g["f1"] > results["methods"][best_f1]["f1"]
    beats_pr = g["pr_auc"] > results["methods"][best_pr]["pr_auc"]
    print(f"best baseline by F1: {best_f1} ({results['methods'][best_f1]['f1']:.4f}); "
          f"by PR-AUC: {best_pr} ({results['methods'][best_pr]['pr_auc']:.4f})")
    verdict = ("GNN BEATS ALL BASELINES" if beats_f1 and beats_pr else
               "GNN BEATS ALL BASELINES ON F1 ONLY" if beats_f1 else
               "GNN BEATS ALL BASELINES ON PR-AUC ONLY" if beats_pr else
               "GNN DOES NOT BEAT THE BEST BASELINE")
    results["verdict"] = verdict
    print(verdict)
    args.out.write_text(json.dumps(results, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
