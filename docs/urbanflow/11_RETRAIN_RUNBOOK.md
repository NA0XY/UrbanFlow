# UrbanFlow retrain runbook: fixed labels → new model → demo (Bengaluru)

Everything runs on the Jupyter server unless a step says **(PC)**. Each step is one command.
Every script refuses to overwrite earlier outputs, and **nothing on the server is deleted**.
If a step prints `ERROR`, `FAIL`, `Traceback` or anything not shown under "Looks like", send me the output.

Background: [10_AUDIT_2026-12-11.md](10_AUDIT_2026-12-11.md).

---

## 0. Connect (PC, PowerShell)

```powershell
ssh -i "$env:USERPROFILE\.ssh\urbanflow_jupyter" <server-user>@<server-ip>
```

Replace `<server-user>@<server-ip>` with the real login from `docs/urbanflow/SERVER.local.md` (git-ignored, on the owner's PC only).

Looks like: Ubuntu welcome text, then a `$` prompt. All commands below are typed at that `$` prompt.

**Status of everything, at any time:**

```bash
bash ~/urbanflow_fix/status.sh
```

It prints sections `=== 1. calibration` … `=== 6. test-year evaluation` and `=== GPU / disk`.
Until step 5 starts, section 5 shows the **old** failed log (`FileNotFoundError … data_v2/data/…`). That's expected, and step 5 replaces it.

---

## 1. Calibration: **already done** on 2026-12-11 (`calib_v3.csv` exists), so skip to step 2

The grid includes the number of routing passes per hour. One pass moves water one cell (about 300 m) per hour,
which is too slow for city streets. Three passes is about 0.25 m/s.

```bash
bash ~/urbanflow_fix/step1_calibrate.sh
```

- **Takes:** about 25 min.
- **Done when:** `status.sh` section 1 says `DONE: calib_v3.csv written`.
- Re-running prints `ERROR: ... calib_v3.csv exists already`. That's expected, because it never overwrites.

## 2. Choose the hydrology parameters

```bash
bash ~/urbanflow_fix/step2_pick.sh calib_v3.csv --surrogate
```

`--surrogate` means the flood label is whatever the corrected flood simulation says, and the GNN learns to
forecast it. The rule picks the faster water movement (3 passes per hour), then the deepest flood line that still
gives a usable share of flooded hours, then a rate closest to 1 %. The hotspot numbers are printed but not used.

- **Looks like** (tested on a copy on 2026-12-11):
  ```
  Chosen (0.3-3 %): drain=0.5 mm/h  decay=0.96  routing passes/h=3  threshold=50.0 mm
    label rate per year: 0.520% .. 0.622%
    hotspot AUC 0.468  hotspots flooded 2/26  hexes ever flooded 2225  top-1% share 0.38
  Mode: surrogate (labels = simulator output)
  Wrote hydrology settings to ~/urbanflow_fix/config.yaml
  DECAY=0.96
  saved decay 0.96 to ~/urbanflow_fix/decay.txt
  ```
  `0.1-5 % (relaxed)` instead of `0.3-3 %` is also fine.
- **Bad:** `NO CANDIDATE` or `ERROR: no parameters chosen` → send me the output.

## 3. Regenerate all hazard years and labels (new folder `hydrologic_components_v3`)

```bash
bash ~/urbanflow_fix/step3_hazard.sh
```

- **Looks like right away:**
  `started hazard regeneration PID NNNNNNN with decay=0.96 (free disk 2x GB)`. Expect about 28 GB free before it runs and about 22 GB after.
- **Takes:** about 1 h; 3 routing passes make each year slower than before.
- **Progress:** `status.sh` section 3. `year files written` climbs to 23. You can also run `tail -c 600 ~/urbanflow_fix/hazard_v3.log`.
- **Done when** the log ends with:
  ```
  🏷  Generating binary flood labels …
  🎯 Using physical flood threshold: 50.0 mm (from calibrated_flood_mm)
  ...
  ✅ Hazard Engine complete.
  ```
- **Bad:** `❌ Year XXXX failed`, `routing changed total water`, or `ERROR: only N GB free` → send me the output.

## 4. Check the new labels, run the plausibility checks, and switch training to them

```bash
bash ~/urbanflow_fix/step4_check.sh
```

- **Takes:** about 10–15 min: label check 3 min, then the physical plausibility checks on 2022.
- **Looks like:**
  ```
  positive label rate by year: {2003: '0.000%', 2004: '0.x%', ..., 2025: '0.x%'}   <- most years ~0.2-0.8 %
  2025: hexes flooded >90% of hours: 0, >50%: 0, hex-hours at 500 mm cap: <small>, max depth ...
    2025-10-21 18:30 UTC flooded hexes: <small, dry hour>
    2025-10-22 09:30 UTC flooded hexes: <clearly larger, storm peak>
    2025-10-22 10:30 UTC flooded hexes: <larger>
    2025-10-23 02:30 UTC flooded hexes: <small again>
  LABEL CHECK PASSED

  === physical plausibility checks (year 2022, ~8 min)
  parameters: drain 0.5 mm/h, decay 0.96, routing passes/h 3, flood threshold 50.0 mm, ...
  1. WATER BALANCE ...   hex-hours where runoff > rain: 0   (must be 0)
  2. RAIN RESPONSE ...   increases with rain (0.1 mm bin upward): YES
  3. RECESSION ...       (flooded counts fall after each peak)
  4. TERRAIN ...         ever-flooded vs upstream_area AUC 0.6+ ...
  5. SENSITIVITY ...     one line per change: rate and overlap with the base labels
  PLAUSIBILITY PASSED
  training labels now -> ~/Geospatial-Urban-Flood-Analytics/local_stage/data/hydrologic_components_v3
  ```
  The full plausibility report is `~/urbanflow_fix/plausibility_2022.log`, with the numbers in `plausibility_2022.json`. Keep both for the paper.
  2003 at 0 % is expected: it is only 6 hours long and training skips it. The storm hours should be clearly higher than
  the dry hours. If all four numbers are about equal, tell me even if the check passed.
- **Bad:** `LABEL CHECK FAILED` or `PLAUSIBILITY FAILED` (both name the reason) → do not train; send me the output.

## 5. Retrain (base GATv2 → physics stage)

This step overwrites the 34 GB training cache, as approved. **2025 is held out**: the model trains on
2004–2023 and picks its best epoch on 2024. 2025 is only scored in step 6.

```bash
bash ~/urbanflow_fix/step5_train.sh
```

- **Looks like right away:** `started training PID NNNNNNN; log: .../train_v3.log ...`
- **Takes:** about 1 h to rebuild the cache, then about 45 min per epoch. That's up to 30 base epochs (early stopping can end it sooner) plus 8 physics epochs, so allow **1–1.5 days**.
- **Watch:** `bash ~/urbanflow_fix/status.sh`. Section 5 shows the last epoch lines. For the full log, run `tail -f ~/urbanflow_train_v3/train_v3.log` and press Ctrl+C to stop watching; that does not stop training.
- **Looks like (first hour):**
  ```
  run config: local_stage/run_configs/gatv2_surrogate_v3.yaml {... 'route_substeps': 3, 'calibrated_flood_mm': 50.0 ...}
     -> Skipping partial years [2003] (< 720 hours of weather).
     -> Held-out TEST years [2025]: excluded from training and validation.
     -> Saved static graph cache to .../bengaluru_static_graph.pt
  ...yearly cache build lines for 2004 ... 2024...
    FOLD 1: Train 2004-2023 -> Val 2024
  Final artifact dir: .../bengaluru_openmeteo_gatv2_fixedlabels_v3_gatv2_xxxxxxxx
  ```
- **Looks like (each epoch):**
  ```
     [Fold 1] Epoch 3/30 done in 27xxs | train_loss=0.0xxx | val_loss=0.0xxx | f1@0.5=0.xxxx | ... | pr_auc=0.xxxx | roc_auc=0.9xxx | ...
  ```
  - Healthy: `train_loss` mostly goes down, `f1@0.5` and `pr_auc` go up over the first epochs, and `roc_auc` stays above about 0.85.
  - f1 will **not** match the old 0.71. That number was inflated by the bug.
  - Physics stage lines look like `[phys:Physics] epoch 1/4 | train_loss=... | f1@0.5=...`.
- **Done when:**
  ```
     -> best_model.pt = physics (Physics)      (or: base ...)
  ✅ Training for gatv2 complete. Artifacts in .../bengaluru_openmeteo_gatv2_fixedlabels_v3_gatv2_xxxxxxxx
  ```
- **Bad:** `Traceback`, `nan` in the losses, `CUDA out of memory` that repeats, or `f1@0.5=0.0000` for 5 or more epochs in a row → send me the last 40 lines (`tail -40 ~/urbanflow_train_v3/train_v3.log`).
- If the server reboots or the job dies mid-way, tell me before re-running. The script uses `--no_resume`, which starts from scratch.

## 6. Score the held-out 2025 test year, then export the storm replay

```bash
bash ~/urbanflow_fix/step6_export.sh
```

- **Takes:** about 10 min for the test scoring (it builds the 2025 cache the first time), then about 3 min for the export.
- **Looks like (a), the test table.** These are the paper's main results, so keep `~/urbanflow_fix/test_eval.log`:
  ```
  TEST 2025  (positive rate 0.5xx%; thresholds chosen on 2024)
  method            thr      F1    prec  recall     CSI  PR-AUC ROC-AUC
  gnn             0.xxx  0.xxxx  ...
  persistence     0.500  0.xxxx  ...      <- "same as last hour"
  rain_12h        ...
  logistic        ...
  climatology     0.500  0.0000  ...
  gnn @0.5        0.500  0.xxxx  ...
  GNN uphill-violation rate on 2025: 0.0xxx
  GNN BEATS ALL BASELINES        (or: GNN DOES NOT BEAT THE BEST BASELINE)
  wrote .../test_eval.json
  ```
  Either verdict is a valid result. Send me the table either way.
- **Looks like (b):** `exporting from .../bengaluru_openmeteo_gatv2_fixedlabels_v3_...`, then 37 lines like
  `2025-10-21T14:30:00Z  obs=   N  pred>=0.5=   M  mean_p=0.0xxx  mean_u=0.0xxx`, then
  `wrote 37 hours to ~/urbanflow_demo_export/bengaluru_2025-10-21_to_23_v3`.
  The `obs` numbers should be low in the dry hours and peak around 22 Oct 09:30–10:30.

## 7. Show it in the demo (PC, PowerShell, in the project folder)

The demo always picks the scenario with the most hours. Both are 37 hours, so first move the old one aside (not deleted):

```powershell
cd "D:\Code\Major Project\Geospatial-Urban-Flood-Analytics"
```
```powershell
New-Item -ItemType Directory -Force local_stage\data\demo_scenarios_old | Out-Null; Move-Item local_stage\data\demo_scenarios\bengaluru_2025-10-21_to_23 local_stage\data\demo_scenarios_old\
```
```powershell
scp -r -i "$env:USERPROFILE\.ssh\urbanflow_jupyter" <server-user>@<server-ip>:urbanflow_demo_export/bengaluru_2025-10-21_to_23_v3 local_stage\data\demo_scenarios\
```

Then start the backend and the frontend in two terminals:

```powershell
.\.venv-demo\Scripts\python.exe -m uvicorn backend.app.demo_main:app --port 8000
```
```powershell
npm --prefix frontend run dev
```

- **Looks like:** uvicorn prints `Uvicorn running on http://127.0.0.1:8000`, and Vite prints `Local: http://localhost:5173/`.
  Open http://localhost:5173, then **Explore the Dashboard**. The slider shows 37 hours. In "Change vs dry hour", red cells appear as the slider moves into 22 Oct.
- **Check the API alone:** http://127.0.0.1:8000/api/health should show `"status":"ok"`, with `bengaluru_2025-10-21_to_23_v3` in `scenarios`.

---

## What is where (server)

| Path | What |
|---|---|
| `~/urbanflow_fix/` | Step scripts, `status.sh`, the patched hazard engine (`data_pipeline/`), `tools/`, calibrated `config.yaml` (original saved as `config.yaml.before_calibration`), all logs |
| `~/urbanflow_train_v3/` | Training code copy with the feature fixes; `data` → `local_stage/data_v2`; `.cache` → repo cache; `train_v3.log` |
| `~/Geospatial-Urban-Flood-Analytics/local_stage/data/hydrologic_components/` | Original (buggy) labels, untouched |
| `…/hydrologic_components_v2/` | Routing fixed, old absorption: almost no floods (kept for the record) |
| `…/hydrologic_components_v3/` | Calibrated labels used for training (created by step 3) |
| `…/local_stage/data_v2/` | Links to the original data, except `hydrologic_components` → v3 |
| `~/urbanflow_demo_export/` | Demo exports (old model and new `_v3`) |

The source of every changed file is in this repo: `data_pipeline/hazard_engine.py`, `model_training/train_gnn.py`,
`tools/*.py`, `tools/server/*.sh`.
