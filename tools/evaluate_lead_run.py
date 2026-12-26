"""Score a lead-time run (with or without --future_rain) on its held-out test year.

Every method sees the same information as the GNN. Inputs end at t-1, the target is the label at
t+L-1; for a --future_rain run the GNN and the learned baselines also get the recorded rain of hours
t .. t+L-1 (a PERFECT rain forecast, so scores are an upper bound on real forecast skill).

Methods
  gnn                   the deployed model
  persistence           label at t-1
  depth_now             "water depth at t-1 >= x"
  logistic              logistic regression: static features, recent rain, soil state, depth (+ forecast rain)
  gbdt                  gradient-boosted trees on the same features: non-linear but no graph, so the gap
                        between gnn and gbdt is what the hex-to-hex graph and 12 h history add
Learned baselines are fitted on the last 3 TRAINING years. Every threshold is picked on the validation year.
For a --future_rain run the GNN is also re-scored with its threshold fixed but a worse rain forecast:
  gnn_rain_noisy        forecast rain x city-wide random factor (log-normal, sigma 0.5, mean 1)
  gnn_rain_none         forecast rain set to 0 mm

Reports all hex-hours and NEW FLOODS only (hexes dry at t-1; separate threshold, same rule), plus a 95 %
interval of the F1 gain over each baseline from resampling test days. Refuses to overwrite --out.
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

sys.path.insert(0, str(Path(os.environ.get("URBANFLOW_REPO", Path.cwd()))))
from model_training.models import UrbanFlowSTGNN  # noqa: E402
from model_training.train_gnn import (  # noqa: E402
    DEPTH_COL, DEPTH_LOG_DIVISOR, build_input_window, find_feature_index, load_fold_tensors,
    load_init_weights, load_or_build_static_graph_cache, load_state_into)


def curve(score, y):
    """tp and number predicted positive at every distinct score, highest first."""
    o = np.argsort(-score, kind="stable")
    s, tp = score[o], np.cumsum(y[o])
    k = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    return s[k], tp[k].astype(float), (k + 1).astype(float)


def best_threshold(score, y) -> float:
    s, tp, n = curve(score, y)
    return float(s[(2 * tp / (n + tp[-1])).argmax()])


def pr_auc(score, y) -> float:
    _, tp, n = curve(score, y)
    return float(np.sum(np.diff(np.r_[0.0, tp / tp[-1]]) * tp / n))


def prf(tp, fp, fn) -> dict:
    tp, fp, fn = float(tp), float(fp), float(fn)
    return {"f1": 2 * tp / max(2 * tp + fp + fn, 1), "precision": tp / max(tp + fp, 1),
            "recall": tp / max(tp + fn, 1), "csi": tp / max(tp + fp + fn, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True, type=Path)
    ap.add_argument("--data_dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max_hours", type=int, default=0, help="smoke test: only this many hours per year")
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"{a.out} exists; refusing to overwrite")
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    t0 = time.time()
    split = json.loads((a.run_dir / "split.json").read_text())
    cfg = yaml.safe_load((a.run_dir / "config_snapshot.yaml").read_text())
    A, S, L = cfg["architecture"], int(cfg["hydrology"]["time_of_concentration_hours"]), int(split["lead_hours"])
    off, future, depth_in = L - 1, bool(split.get("future_rain", False)), bool(split["depth_input"])
    fit_years = [int(y) for y in split["train_years"]][-3:]
    val, test = int(split["val_years"][-1]), int(split["test_years"][0])
    print(f"lead {L} h | baselines fitted on {fit_years} | thresholds {val} | TEST {test} | depth input "
          f"{'ON' if depth_in else 'off'} | rain for the forecast hours {'ON (perfect forecast)' if future else 'off'}", flush=True)
    dyn, lab, ts, cols, means, stds = load_fold_tensors(
        data_dir=a.data_dir, city=cfg["city"], source=cfg["source"], fold_years=fit_years + [val, test],
        train_years=split["train_years"], return_scaler=True, include_depth=True)
    sp = load_or_build_static_graph_cache(a.data_dir, cfg["city"])
    Y = lab.numpy().astype(bool)
    T, N = Y.shape
    years = np.array([t.year for t in ts])
    days = np.array([t.strftime("%Y%m%d") for t in ts])
    di = cols.index(DEPTH_COL)
    ri = find_feature_index(cols, ["precipitation_mm", "rainfall", "rain", "precip"])
    r_mean, r_std = means[cols[ri]], stds[cols[ri]]
    depth = np.expm1(dyn[:, :, di].numpy().astype(np.float32) * DEPTH_LOG_DIVISOR).clip(0)
    rain = (dyn[:, :, ri].numpy().astype(np.float32) * r_std + r_mean).clip(0)
    cs = np.concatenate([np.zeros((1, N)), np.cumsum(rain, 0, dtype=np.float64)])
    xs = sp["x_static"].numpy().astype(np.float32)
    other = [i for i in range(len(cols)) if i not in (ri, di)]

    def feats(t):
        d1, d2 = np.log1p(depth[t - 1]), np.log1p(depth[t - 2])
        p = [np.log1p(rain[t - 1]), np.log1p(cs[t] - cs[t - 3]), np.log1p(cs[t] - cs[t - 12]), d1, d1 - d2]
        if future:
            p += [np.log1p(rain[h]) for h in range(t, t + L)] + [np.log1p(cs[t + L] - cs[t])]
        return np.concatenate([xs, np.stack(p, 1), dyn[t - 1][:, other].numpy()], 1).astype(np.float32)

    def hours(y):
        h = [t for t in range(S, T - off) if years[t + off] == y]
        if a.max_hours:   # smoke test: hours around the year's biggest flood, so positives exist
            c = int(np.argmax([Y[t + off].sum() for t in h])); lo = max(0, c - a.max_hours // 2)
            h = h[lo:lo + a.max_hours]
        return h

    rng = np.random.default_rng(0)
    Xp, Xn = [], []
    for y in fit_years:
        for t in hours(y):
            F, pos = feats(t), Y[t + off]
            Xp.append(F[pos]); Xn.append(F[rng.choice(np.flatnonzero(~pos), 120, replace=False)])
    Xp, Xn = np.concatenate(Xp), np.concatenate(Xn)
    X, lbl = np.concatenate([Xp, Xn]), np.r_[np.ones(len(Xp)), np.zeros(len(Xn))]
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(max_iter=300).fit(sc.transform(X), lbl)
    gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_leaf_nodes=63, random_state=0).fit(X, lbl)
    print(f"baselines fitted on {len(Xp):,} flooded / {len(Xn):,} dry hex-hours ({time.time() - t0:.0f}s)", flush=True)
    del X, Xp, Xn

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    keep = [i for i in range(len(cols)) if depth_in or i != di] + ([len(cols)] if future else [])
    model = UrbanFlowSTGNN(static_dim=xs.shape[1], dynamic_dim=len(keep), hidden_dim=A["hidden_dim"], seq_len=S,
                           use_gat=True, gat_heads=A["gat_heads"], dropout=A["dropout"],
                           num_spatial_layers=A["num_spatial_layers"], gru_layers=A["gru_layers"]).to(dev)
    res = load_state_into(model, load_init_weights(a.run_dir / "best_model.pt"), strict=False)
    assert not res.missing_keys, res
    model.eval()
    xst, ei = sp["x_static"].to(dev), sp["edge_index"].to(dev)
    ea = sp["edge_attr"].to(dev) if sp["edge_attr"] is not None else None

    def gnn(tl, rain_mode="perfect"):
        out, g = np.zeros((len(tl), N), np.float32), np.random.default_rng(1)
        for i in range(0, len(tl), a.batch):
            c = tl[i:i + a.batch]
            x = torch.stack([build_input_window(dyn, t, S, L, ri if future else None)[:, :, keep] for t in c]).to(dev, torch.float32)
            if rain_mode != "perfect":   # only the last L steps of the last channel are forecast rain
                f = np.zeros(len(c)) if rain_mode == "none" else np.exp(g.normal(-0.125, 0.5, len(c)))
                f = torch.tensor(f, device=dev, dtype=torch.float32).view(-1, 1, 1)
                x[:, -L:, :, -1] = ((x[:, -L:, :, -1] * r_std + r_mean).clamp(min=0) * f - r_mean) / r_std
            with torch.no_grad(), torch.amp.autocast(device_type="cuda", enabled=dev.type == "cuda"):
                p = model(xst, x.permute(0, 2, 1, 3), ei, ea)["flood_prob"]
            out[i:i + len(c)] = p.float().reshape(len(c), -1).cpu().numpy()
        return out

    def score_year(y):
        tl = hours(y); h = np.array(tl)
        s = {"gnn": gnn(tl), "persistence": Y[h - 1].astype(np.float32), "depth_now": depth[h - 1],
             "logistic": np.zeros((len(tl), N), np.float32), "gbdt": np.zeros((len(tl), N), np.float32)}
        if future and y == test:
            s["gnn_rain_noisy"], s["gnn_rain_none"] = gnn(tl, "noisy"), gnn(tl, "none")
        for i in range(0, len(tl), 64):
            F = np.concatenate([feats(t) for t in tl[i:i + 64]]); k = len(tl[i:i + 64])
            s["logistic"][i:i + k] = lr.decision_function(sc.transform(F)).reshape(k, N)
            s["gbdt"][i:i + k] = gb.decision_function(F).reshape(k, N)
        print(f"scored {y}: {len(tl)} hours ({time.time() - t0:.0f}s)", flush=True)
        return s, Y[h + off], Y[h - 1], days[h + off]

    sv, yv, nv, _ = score_year(val)
    st, yt, nt, dt = score_year(test)
    ud, dinv = np.unique(dt, return_inverse=True)
    R = {"lead_hours": L, "future_rain": future, "rain_forecast": "perfect (recorded)" if future else "none",
         "fit_years": fit_years, "val_year": val, "test_year": test, "positive_rate": float(yt.mean()),
         "new_flood_share": float((yt & ~nt).sum() / yt.sum()), "all": {}, "new_floods": {}, "f1_gain_ci95": {}}
    per_day = {}
    for m in st:
        src = "gnn" if m.startswith("gnn") else m
        thr = 0.5 if m == "persistence" else best_threshold(sv[src].ravel(), yv.ravel())
        p = st[m] >= thr
        per_day[m] = np.stack([np.bincount(dinv, w, len(ud)) for w in
                               ((p & yt).sum(1), (p & ~yt).sum(1), (~p & yt).sum(1))], 1)
        R["all"][m] = {"threshold": thr, **prf(*per_day[m].sum(0)), "pr_auc": pr_auc(st[m].ravel(), yt.ravel())}
        if m != "persistence":   # persistence never predicts a new flood
            thr = best_threshold(sv[src][~nv], yv[~nv]); s, y = st[m][~nt], yt[~nt]; p = s >= thr
            R["new_floods"][m] = {"threshold": thr, **prf((p & y).sum(), (p & ~y).sum(), (~p & y).sum()), "pr_auc": pr_auc(s, y)}
    boot = np.random.default_rng(0).integers(0, len(ud), (2000, len(ud)))
    fb = {m: np.array([prf(*c[b].sum(0))["f1"] for b in boot]) for m, c in per_day.items()}
    for title, key in (("ALL HEX-HOURS", "all"), ("NEW FLOODS ONLY (hex dry when the forecast is made)", "new_floods")):
        print(f"\n{title}, TEST {test}, lead {L} h\n{'method':16s} {'F1':>7s} {'prec':>7s} {'recall':>7s} {'CSI':>7s} {'PR-AUC':>7s}")
        for m, r in R[key].items():
            print(f"{m:16s} {r['f1']:7.4f} {r['precision']:7.4f} {r['recall']:7.4f} {r['csi']:7.4f} {r['pr_auc']:7.4f}")
    base = ("persistence", "depth_now", "logistic", "gbdt")
    print("\nGNN F1 gain (95 % range over resampled test days)")
    for m in base:
        d = fb["gnn"] - fb[m]
        g = R["f1_gain_ci95"][m] = {"gain": R["all"]["gnn"]["f1"] - R["all"][m]["f1"],
                                     "low": float(np.quantile(d, .025)), "high": float(np.quantile(d, .975))}
        print(f"  over {m:12s} {g['gain']:+.4f}  [{g['low']:+.4f}, {g['high']:+.4f}]")
    wins = all(R["f1_gain_ci95"][m]["low"] > 0 and R["all"]["gnn"]["pr_auc"] > R["all"][m]["pr_auc"] for m in base)
    new = all(R["new_floods"]["gnn"]["f1"] > R["new_floods"][m]["f1"] for m in base if m != "persistence")
    R["verdict"] = (f"ALL HEX-HOURS: GNN {'BEATS' if wins else 'DOES NOT CLEARLY BEAT'} every baseline; "
                    f"NEW FLOODS: GNN {'BEATS' if new else 'DOES NOT BEAT'} every baseline")
    print(R["verdict"])
    if future:
        print("NOTE: assumes a PERFECT rain forecast; see gnn_rain_noisy / gnn_rain_none for worse ones")
    a.out.write_text(json.dumps(R, indent=2))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
