"""Independent read-only re-scoring of gatv2_lead3_v4 on 2025. Usage: review_v4.py RUN_DIR DATA_DIR OUT.json"""
import json, sys, time, os
from pathlib import Path
import numpy as np, torch, yaml
sys.path.insert(0, os.environ["URBANFLOW_REPO"])
from model_training.models import UrbanFlowSTGNN
from model_training.train_gnn import (load_fold_tensors, load_init_weights, load_or_build_static_graph_cache,
                                      load_state_into, find_feature_index, DEPTH_COL, DEPTH_LOG_DIVISOR)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
run, data, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); assert not out.exists()
t0 = time.time(); say = lambda *a: print(f"[{time.time()-t0:.0f}s]", *a, flush=True)
split = json.loads((run/"split.json").read_text()); cfg = yaml.safe_load((run/"config_snapshot.yaml").read_text())
A = cfg["architecture"]; L = split["lead_hours"]; off = L-1; S = 12
dyn, lab, ts, cols, means, stds = load_fold_tensors(data_dir=data, city="bengaluru", source="openmeteo",
    fold_years=[2021,2022,2023,2024,2025], train_years=split["train_years"], return_scaler=True, include_depth=True)
sp = load_or_build_static_graph_cache(data, "bengaluru"); say("loaded", tuple(dyn.shape))
Y = lab.numpy().astype(bool); yr = np.array([t.year for t in ts]); day = np.array([t.strftime("%Y%m%d") for t in ts])
T, N = Y.shape; di = cols.index(DEPTH_COL); ri = find_feature_index(cols, ["precipitation_mm","rain"]); rc = cols[ri]
mm = np.expm1(dyn[:,:,di].numpy().astype(np.float32)*DEPTH_LOG_DIVISOR)
rain = (dyn[:,:,ri].numpy().astype(np.float32)*stds[rc]+means[rc]).clip(0)
cs = np.concatenate([np.zeros((1,N)), np.cumsum(rain, 0, dtype=np.float64)])
xs = sp["x_static"].numpy().astype(np.float32); other = [i for i in range(len(cols)) if i not in (ri, di)]
def feats(t):
    d1, d2 = np.log1p(mm[t-1]), np.log1p(mm[t-2])
    return np.concatenate([xs, np.stack([np.log1p(rain[t-1]), np.log1p(cs[t]-cs[t-3]), np.log1p(cs[t]-cs[t-12]), d1, d1-d2], 1),
                           dyn[t-1][:,other].numpy().astype(np.float32)], 1).astype(np.float32)
idx = {y: [t for t in range(S, T-off) if yr[t+off]==y] for y in (2021,2022,2023,2024,2025)}
rng = np.random.default_rng(0); P, Q = [], []
for y in (2021,2022,2023):
    for t in idx[y]:
        F = feats(t); y1 = Y[t+off]; P.append(F[y1]); Q.append(F[rng.choice(np.flatnonzero(~y1), 120, replace=False)])
P, Q = np.concatenate(P), np.concatenate(Q); X = np.concatenate([P, Q]); sc = StandardScaler().fit(X)
lr = LogisticRegression(max_iter=300).fit(sc.transform(X), np.r_[np.ones(len(P)), np.zeros(len(Q))]); say("LR fitted 2021-23", len(P), len(Q))
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = UrbanFlowSTGNN(static_dim=xs.shape[1], dynamic_dim=len(cols), hidden_dim=A["hidden_dim"], seq_len=S, use_gat=True, gat_heads=A["gat_heads"],
    dropout=A["dropout"], num_spatial_layers=A["num_spatial_layers"], gru_layers=A["gru_layers"]).to(dev)
r = load_state_into(model, load_init_weights(run/"best_model.pt"), strict=False); assert not r.missing_keys; model.eval()
xst, ei = sp["x_static"].to(dev), sp["edge_index"].to(dev); ea = sp["edge_attr"].to(dev) if sp["edge_attr"] is not None else None
def scores(y):
    tl = idx[y]; g = np.zeros((len(tl), N), np.float32); l = np.zeros_like(g)
    for i in range(0, len(tl), 8):
        c = tl[i:i+8]; x = torch.stack([dyn[t-S:t] for t in c]).to(dev, torch.float32)
        with torch.no_grad(): g[i:i+len(c)] = model(xst, x.permute(0,2,1,3), ei, ea)["flood_prob"].float().reshape(len(c), -1).cpu().numpy()
    for i, t in enumerate(tl): l[i] = lr.decision_function(sc.transform(feats(t)))
    a = np.array(tl); return {"gnn": g, "depth_now": mm[a-1], "logistic_depth_3yr": l}, Y[a+off], Y[a-1], day[a+off]
def prauc(s, y):
    o = np.argsort(-s, kind="stable"); s, y = s[o], y[o]; tp = np.cumsum(y); k = np.r_[np.flatnonzero(np.diff(s)), len(s)-1]
    tp = tp[k]; rec = tp/tp[-1]; return float(np.sum(np.diff(np.r_[0, rec])*tp/(k+1)))
def best(s, y):
    o = np.argsort(-s, kind="stable"); s, y = s[o], y[o]; tp = np.cumsum(y); k = np.r_[np.flatnonzero(np.diff(s)), len(s)-1]
    f = 2*tp[k]/(k+1+tp[-1]); return float(s[k[f.argmax()]])
def f1(tp, fp, fn): return float(2*tp/max(2*tp+fp+fn, 1))
SV, yv, nv, _ = scores(2024); say("scored 2024"); ST, yt, nt, dt = scores(2025); say("scored 2025")
res = {"all": {}, "onset": {}, "boot": {}}; days, dinv = np.unique(dt, return_inverse=True); cnt = {}
def counts(pred, y): return np.stack([np.bincount(dinv, w, len(days)) for w in ((pred&y).sum(1), (pred&~y).sum(1), (~pred&y).sum(1))], 1)
for m in list(ST):
    th = best(SV[m].ravel(), yv.ravel()); c = counts(ST[m] >= th, yt); cnt[m] = c; tp, fp, fn = c.sum(0)
    res["all"][m] = dict(thr=th, f1=f1(tp,fp,fn), precision=tp/(tp+fp), recall=tp/(tp+fn), pr_auc=prauc(ST[m].ravel(), yt.ravel()))
    mv, mt = ~nv, ~nt; tho = best(SV[m][mv], yv[mv]); s, y = ST[m][mt], yt[mt]; p = s >= tho
    tp, fp, fn = (p&y).sum(), (p&~y).sum(), (~p&y).sum()
    res["onset"][m] = dict(thr=tho, f1=f1(tp,fp,fn), precision=float(tp/max(tp+fp,1)), recall=float(tp/(tp+fn)), pr_auc=prauc(s, y))
    say(m, {k: round(float(v),4) for k,v in res["all"][m].items()}, "| ONSET", {k: round(float(v),4) for k,v in res["onset"][m].items()})
cnt["persistence"] = counts(nt, yt)
B = rng.integers(0, len(days), (2000, len(days)))
fb = {m: np.array([f1(*c[b].sum(0)) for b in B]) for m, c in cnt.items()}
for m in fb:
    if m != "gnn":
        d = fb["gnn"]-fb[m]; res["boot"][m] = dict(diff=f1(*cnt["gnn"].sum(0))-f1(*cnt[m].sum(0)), lo=float(np.quantile(d,.025)), hi=float(np.quantile(d,.975)))
res["positives"] = int(yt.sum()); res["onsets"] = int((yt&~nt).sum()); res["flood_days"] = int((np.bincount(dinv, yt.sum(1))>0).sum())
tot = np.bincount(dinv, yt.sum(1)); res["top10_day_share"] = float(np.sort(tot)[-10:].sum()/tot.sum())
out.write_text(json.dumps(res, indent=2, default=float)); say(json.dumps({k: res[k] for k in res if k not in ("all","onset")}, default=float)); say("REVIEW DONE")
