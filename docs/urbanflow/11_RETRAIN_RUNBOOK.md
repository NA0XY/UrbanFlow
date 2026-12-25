# UrbanFlow retrain runbook, Phase 1b: pit filling + lakes → 3-hour forecast with water depth (Bengaluru)

Everything runs on the Jupyter server unless a step says **(PC)**. Each step is one command.
Every script refuses to overwrite earlier outputs, and **nothing on the server is deleted**.
If a step prints `ERROR`, `FAIL`, `Traceback` or anything not shown under "Looks like", send me the output.

Background: [10_AUDIT_2026-12-11.md](10_AUDIT_2026-12-11.md) and [12_HANDOFF.md](12_HANDOFF.md) §6.

**What changed from the Phase 1 runbook (all new names end in `v4`):**

- The hazard engine fills DEM pits (priority-flood) so every hex drains to the city edge or a lake, and
  OpenStreetMap lakes/tanks store the water that reaches them. Before this, the labels were mostly water
  ponding in ~700 DEM pits for days.
- New step 0 builds the lake table. Step 1 writes `calib_v4.csv`. Step 2 now checks the physics
  (plausibility + Phase 1b criteria) on a **copy** of the config *before* anything is regenerated.
- Training forecasts **3 hours ahead** (`--lead_hours 3`) and gets the simulated water depth as an extra
  input (`--depth_input`). Experiment name `gatv2_lead3_v4`.
- The test table has two new baselines: `depth_now` and `logistic_depth`.

The old Phase 1 scripts are kept in `~/urbanflow_fix/phase1a_scripts/` (not used any more).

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

It prints sections `=== 0. water bodies` … `=== 6. test-year evaluation` and `=== GPU / disk`.
Sections that have not started say `not done` / `not started`.

---

## Step 0. Lakes from OpenStreetMap (new)

```bash
bash ~/urbanflow_fix/step0_water.sh
```

- **Takes:** about 2–3 min (downloads OSM water polygons; needs internet, which the server has).
- **Looks like** (tested on 2026-12-11, written then to a test file):
  ```
  downloading OSM water polygons {'natural': ['water'], 'landuse': ['reservoir', 'basin']} ...
    2896 water polygons (106s)
  hexes: 15548 | any water: 3457 | old is_sink flag: 3515 | ndvi<0: 180
    water share >= 0.25:   677 hexes  (of these ndvi<0: 97, old flag: 653)
    water share >= 0.50:   339 hexes  (of these ndvi<0: 80, old flag: 330)
    water share >= 0.75:   162 hexes  (of these ndvi<0: 44, old flag: 160)
  wrote /home/<server-user>/urbanflow_fix/phase1b/water_bodies_bengaluru.parquet (144s)
  STEP 0 DONE: /home/<server-user>/urbanflow_fix/phase1b/water_bodies_bengaluru.parquet
  ```
  The polygon count can differ by a few if OSM was edited since. Hexes at ≥ 0.50 water share (about 340) are
  the lakes the engine uses.
- **Bad:** `ERROR: OSM returned no water polygons` or a network error → send me the output. (There is an
  offline fallback, `--from_grid`, but tell me before using it.)

Why a new table: the hex grid's `is_sink` column is the OSM water flag from the original enrichment, but it
marks any hex that *touches* water (3,515 hexes, 23 % of the city). The new table measures how much of each
hex is water.

## Step 1. Calibration with pit filling + lakes (`calib_v4.csv`)

```bash
bash ~/urbanflow_fix/step1_calibrate.sh
```

- **Looks like right away:** `started calibration (pit filling + lakes) PID NNNNNNN; log /home/.../urbanflow_fix/calib_v4.log (~25-30 min)`
- **Takes:** about 25–30 min (loading 3 years of weather is ~10 min, then 24 parameter sets).
- **Progress:** `status.sh` section 1, or `tail -5 ~/urbanflow_fix/calib_v4.log`. The log starts with:
  ```
      Routing: 15355 hexes drain via 45886 downhill edges; pit filling raised 1008 hexes (max 18.6 m), local sinks 691 -> 193 (outlets: 516 boundary hexes + lakes; water leaves the city at 59 edge hexes; undrained hexes left: 0); lakes: 339 hexes (water share >= 0.5) absorb inflow
  hexes 15548, hotspots matched 26/26
  loaded [2020, 2022, 2024] in 5xxs
    done drain=0.5 decay=0.85 substeps=1 max_depth=... mm (6xxs)
  ...
  ```
  The exact counts in the first line may differ slightly, but **`undrained hexes left` must be 0**.
- **Done when:** `status.sh` section 1 says `DONE: calib_v4.csv written`. The end of the log has a table and
  `candidates with 0.3-3 % positives in every year ...`; that table now has a `sink_share` column (share of
  flood-hours in DEM pits; it was ~0.9 before Phase 1b).
- Re-running prints `ERROR: ... calib_v4.csv exists already`. That's expected.

## Step 2. Pick the parameters, check the physics, then apply (new order)

```bash
bash ~/urbanflow_fix/step2_pick.sh
```

It (a) picks parameters into a **copy** of the config, (b) runs the physical plausibility checks on 2022 with
that copy, and (c) only if they pass writes the same pick into `~/urbanflow_fix/config.yaml`.

- **Takes:** about 10 min (the checks load a year of weather, ~3 min, then simulate).
- **Looks like (a):**
  ```
  === (a) dry-run pick -> /home/.../urbanflow_fix/phase1b/config_dryrun_v4.yaml
  Chosen (0.3-3 %): drain=... mm/h  decay=...  routing passes/h=3  threshold=... mm
    label rate per year: 0.x% .. 0.x%
    hotspot AUC 0.4xx  hotspots flooded n/26  hexes ever flooded nnnn  top-1% share 0.xx
    share of flood-hours in DEM pits 0.xx  pit filling True  lake hexes 339
  Mode: surrogate (labels = simulator output)
  Wrote hydrology settings to /home/.../phase1b/config_dryrun_v4.yaml
  DECAY=0.9x
  ```
  `0.1-5 % (relaxed)` instead of `0.3-3 %` is also fine. Expect a **lower threshold than before (likely 15–35 mm
  instead of 50)**: lakes now absorb water that used to pile up in pits.
- **Looks like (b)**, the plausibility report (also saved as `~/urbanflow_fix/plausibility_2022_v4.log` and `.json`;
  keep both for the paper):
  ```
  parameters: drain ... mm/h, decay ..., routing passes/h 3, flood threshold ... mm, ...
      Routing: ... pit filling raised 1008 hexes ... undrained hexes left: 0); lakes: 339 hexes ...
  1. WATER BALANCE ...   rain ...  runoff ... (runoff coefficient 0.5x)  into lakes ...  lost to ...
     hex-hours where runoff > rain: 0   (must be 0)
  2. RAIN RESPONSE ...   increases with rain (0.1 mm bin upward): YES
  3. RECESSION ...       hours until the flooded count halves: [a few hours to ~1 day each]
  4. TERRAIN ...         ever-flooded vs upstream_area AUC 0.7-0.95
     share of all flood-hours in the 691 DEM pits: 20-40 %   (before pit filling ~100 %)
  5. SENSITIVITY ...     one line per change
  7. PHASE 1B CRITERIA
     flood-hours in DEM pits xx.x% (< 50 %): OK
     median hours to halve after a peak n h (target 6-24, <= 48 passes): OK
     terrain AUC (upstream area) 0.xxx (> 0.5): OK
     label rate 0.xxx% (0.3-3 %): OK
  PHASE 1B CRITERIA MET
  PLAUSIBILITY PASSED
  ```
  For reference, my smoke test on the 2022 wet season with the old v3 parameters gave: flood-hours in DEM pits
  **90 % → 24 %**, hours to halve after the peak **39 → 6**, and nothing ever flooded on a lake hex.
- **Looks like (c):** the same `Chosen ...` lines again, then
  ```
  Wrote hydrology settings to /home/.../urbanflow_fix/config.yaml
  DECAY=0.9x
  STEP 2 PASSED: decay 0.9x saved to /home/.../urbanflow_fix/decay_v4.txt
  ```
- **Bad:**
  - `NO CANDIDATE` or `ERROR: no parameters chosen` → send me `~/urbanflow_fix/phase1b/pick_dryrun_v4.log`.
  - `PLAUSIBILITY FAILED: ...` (it names the reason, e.g. `phase 1b: halving_median_le_48h`) → `config.yaml` was
    **not** changed. Do not run step 3; send me `~/urbanflow_fix/plausibility_2022_v4.log`.
- Re-running after it passed prints `ERROR: step 2 already passed`. That's expected.

## Step 3. Regenerate all hazard years and labels (new folder `hydrologic_components_v4`)

```bash
bash ~/urbanflow_fix/step3_hazard.sh
```

- **Looks like right away:**
  `started hazard regeneration PID NNNNNNN with decay=0.9x (free disk 2x GB)`. Expect about 28 GB free before and about 22 GB after.
- **Takes:** about 1 h.
- **Progress:** `status.sh` section 3; `year files written` climbs to 23. Or `tail -c 600 ~/urbanflow_fix/hazard_v4.log`.
- **The log starts with** a line `🧭 Routing setup: {"fill_pits": true, ... "lake_hexes": 339, ... "sinks_left": 0, ...}`.
- **Done when** the log ends with:
  ```
  🏷  Generating binary flood labels …
  🎯 Using physical flood threshold: xx.0 mm (from calibrated_flood_mm)
  ...
  ✅ Hazard Engine complete.
  ```
- **Bad:** `❌ Year XXXX failed`, `routing changed total water`, `lake_file ... not found`, or `ERROR: only N GB free` → send me the output.

## Step 4. Check the new labels and switch training to them

```bash
bash ~/urbanflow_fix/step4_check.sh
```

- **Takes:** about 3 min. (The plausibility checks already ran in step 2 with exactly the same physics.)
- **Looks like:**
  ```
  positive label rate by year: {2003: '0.000%', 2004: '0.x%', ..., 2025: '0.x%'}   <- most years ~0.2-1 %
  2025: hexes flooded >90% of hours: 0, >50%: 0, hex-hours at 500 mm cap: <small>, max depth ...
    2025-10-21 18:30 UTC flooded hexes: <small, dry hour>
    2025-10-22 09:30 UTC flooded hexes: <clearly larger, storm peak>
    2025-10-22 10:30 UTC flooded hexes: <larger>
    2025-10-23 02:30 UTC flooded hexes: <small again>
  LABEL CHECK PASSED
  routing used: {"fill_pits":true,...,"lake_hexes":339,...}
  training labels now -> /home/.../local_stage/data/hydrologic_components_v4
  ```
  2003 at 0 % is expected (6-hour stub, skipped by training). The storm hours should be clearly higher than the dry
  hours, and **the 02:30 number should be back near the 18:30 one** (before Phase 1b, water lingered for days).
- **Bad:** `LABEL CHECK FAILED` (it names the reason) → do not train; send me `~/urbanflow_fix/check_v4.log`.

## Step 5. Retrain: 3-hour forecast with the water-depth input

This step rebuilds the 34 GB training cache (approved; the format changed because it now also stores water depth,
so it grows by about 6 GB). **2025 is held out**: the model trains on 2004–2023 and picks its best epoch on 2024.

```bash
bash ~/urbanflow_fix/step5_train.sh
```

- **Looks like right away:** `run config: local_stage/run_configs/gatv2_lead3_v4.yaml {...}`, then
  `started training PID NNNNNNN (lead 3 h, water-depth input); log: .../train_v4.log ...`
- **Takes:** about 1 h to rebuild the cache, then about 45–50 min per epoch (one more input channel). Up to 30 base
  epochs (early stopping can end it sooner) plus the physics epochs, so allow **1–1.5 days**.
- **Watch:** `bash ~/urbanflow_fix/status.sh` (section 5), or `tail -f ~/urbanflow_train_v3/train_v4.log` and Ctrl+C to stop watching (training keeps running).
- **Looks like (first hour):**
  ```
     -> Task: inputs t-12..t-1 -> label at t+2 (lead 3 h); water-depth input ON
     -> Skipping partial years [2003] (< 720 hours of weather).
     -> Held-out TEST years [2025]: excluded from training and validation.
  ...
     -> Building yearly labels from hazard_2004.parquet
     -> Saved yearly tensor cache for 2004
  ...yearly cache lines for 2005 ... 2024...
    FOLD 1: Train 2004-2023 -> Val 2024
  Final artifact dir: .../bengaluru_openmeteo_gatv2_lead3_v4_gatv2_xxxxxxxx
  ```
- **Looks like (each epoch):**
  ```
     [Fold 1] Epoch 3/30 done in 2xxxs | train_loss=0.0xxx | val_loss=0.0xxx | f1@0.5=0.xxxx | ... | pr_auc=0.xxxx | roc_auc=0.9xxx | ...
  ```
  - Healthy: `train_loss` mostly goes down, `f1@0.5` and `pr_auc` go up over the first epochs, `roc_auc` stays above about 0.85.
  - With the depth input, f1 can be high from the first epoch (the current water state is very informative). The
    real question is answered in step 6: does it beat "depth now" and persistence 3 hours ahead?
  - Physics stage lines look like `[phys:Physics] epoch 1/4 | train_loss=... | f1@0.5=...`.
- **Done when:**
  ```
     -> best_model.pt = physics (Physics)      (or: base ...)
  ✅ Training for gatv2 complete. Artifacts in .../bengaluru_openmeteo_gatv2_lead3_v4_gatv2_xxxxxxxx
  ```
- **Bad:** `Traceback`, `nan` in the losses, `CUDA out of memory` that repeats, `KeyError: ... has no water depth`,
  or `f1@0.5=0.0000` for 5 or more epochs in a row → send me `tail -40 ~/urbanflow_train_v3/train_v4.log`.
- If the server reboots or the job dies mid-way, tell me before re-running (the script refuses to start a second
  time while `train_v4.log` exists).

## Step 6. Score the held-out 2025 test year, then export the storm replay

```bash
bash ~/urbanflow_fix/step6_export.sh
```

- **Takes:** about 15 min for the test scoring (two logistic regressions now), then about 3 min for the export.
- **Looks like (a), the test table.** These are the paper's main results, so keep `~/urbanflow_fix/test_eval_v4.log`:
  ```
  train 2004-2023 | val (thresholds, LR fit) 2024 | TEST 2025 | lead 3 h (inputs t-12..t-1 -> label at t+2) | GNN depth input ON
  ...
  TEST 2025  (lead 3 h; positive rate 0.xxx%; thresholds chosen on 2024)
  method            thr      F1    prec  recall     CSI  PR-AUC ROC-AUC
  gnn             0.xxx  0.xxxx  ...
  persistence     0.500  0.xxxx  ...      <- flooded at the forecast time (t-1) -> flooded 3 h later
  depth_now       0.xxx  0.xxxx  ...      <- best "water depth now >= x" rule
  rain_12h        ...
  logistic        ...
  logistic_depth  ...
  climatology     0.500  0.0000  ...
  gnn @0.5        0.500  0.xxxx  ...
  GNN uphill-violation rate on 2025: 0.0xxx
  best baseline by F1: <name> (0.xxxx); by PR-AUC: <name> (0.xxxx)
  GNN BEATS ALL BASELINES        (or: ... ON F1 ONLY / ON PR-AUC ONLY / GNN DOES NOT BEAT THE BEST BASELINE)
  wrote .../test_eval.json
  ```
  Either verdict is a valid result; send me the table either way. Persistence is expected to be much weaker than the
  0.994 it scored on the old 1-hour task.
- **Looks like (b):** `lead 3 h, water-depth input ON`, `exporting ...`, then 37 lines like
  `2025-10-21T14:30:00Z  obs=   N  pred>=0.5=   M  mean_p=0.0xxx  mean_u=0.0xxx`, then
  `wrote 37 hours to ~/urbanflow_demo_export/bengaluru_2025-10-21_to_23_v4`.
  Each hour shown is the 3-hour-ahead forecast for that hour. The `obs` numbers should be low in the dry hours and
  peak around 22 Oct 09:30–10:30.

## Step 7. Retrain with the rain of the 3 forecast hours (`gatv2_lead3_rain_v5`)

Same labels, settings and years as `gatv2_lead3_v4`. The only change is one extra input: the recorded rain of the
3 forecast hours (`--future_rain`). **This assumes a perfect rain forecast; the paper must say so.** The v4 run stays as
the "no rain forecast" comparison. Steps 0–6 are not repeated.

```bash
bash ~/urbanflow_fix/step7_train_rain.sh
```

- **Takes:** about 12 hours (v4 took that long), in the background. You can close the terminal.
- **Looks like:** `started training PID NNNN (lead 3 h, water depth + rain for the forecast hours); log: ~/urbanflow_train_v5/train_v5.log`
- **Check after 5 minutes, then whenever you like:**
  ```bash
  bash ~/urbanflow_fix/status_rain.sh
  ```
  It should say `RUNNING (PID NNNN)`, and after about 20 minutes a line like `[Fold 1] Epoch 1/30 done in 1xxxs | ... f1@0.5=0.xxxx`.
- **Finished when** it says `not running (finished or crashed)` **and** shows `Training for gatv2 complete`.
- **`ERROR: ... v5 was started before`:** the script never restarts over an old run. Send me the status output.
- It works in its own folder `~/urbanflow_train_v5/`, reuses the v4 tensor cache, and writes a new run folder. v4 is not touched.

## Step 8. Score the rain run on 2025 and export the storm replay

```bash
bash ~/urbanflow_fix/step8_score_rain.sh
```

- **Takes:** about 30 minutes. Keep the terminal open (if it disconnects during (a), run it again).
- **Looks like (a):** two tables (`ALL HEX-HOURS` and `NEW FLOODS ONLY`) with the rows `gnn`, `persistence`, `depth_now`,
  `logistic`, `gbdt`, `gnn_rain_noisy`, `gnn_rain_none`, then the GNN's F1 gain over each baseline with a 95 % range,
  then a line starting `ALL HEX-HOURS: GNN ...`. Saved in `~/urbanflow_train_v5/score_v5.log` and the run's `lead_eval.json`.
  - The baselines get the same forecast rain, so the comparison is fair. `gbdt` (boosted trees) is the one to beat.
  - `gnn_rain_noisy` / `gnn_rain_none` show the same model when the rain forecast is wrong or missing.
- **Looks like (b):** four lines such as `new floods only  gnn   F1 0.249 -> 0.xxx   PR-AUC 0.165 -> 0.xxx`.
- **Looks like (c):** 37 replay lines, then `wrote 37 hours to ~/urbanflow_demo_export/bengaluru_2025-10-21_to_23_v5`.
  Compare when `pred` peaks: the simulated peak is 22 Oct 09:30, and v4 peaked at 12:30.

## 9. Show it in the demo (PC, PowerShell, in the project folder)

The demo always picks the scenario with the most hours. All are 37 hours, so first move the current one aside (not deleted):

```powershell
cd "D:\Code\Major Project\Geospatial-Urban-Flood-Analytics"
```
```powershell
New-Item -ItemType Directory -Force local_stage\data\demo_scenarios_old | Out-Null; Move-Item local_stage\data\demo_scenarios\bengaluru_2025-10-21_to_23 local_stage\data\demo_scenarios_old\
```
```powershell
scp -r -i "$env:USERPROFILE\.ssh\urbanflow_jupyter" <server-user>@<server-ip>:urbanflow_demo_export/bengaluru_2025-10-21_to_23_v4 local_stage\data\demo_scenarios\
```

Then start the backend and the frontend in two terminals:

```powershell
.\.venv-demo\Scripts\python.exe -m uvicorn backend.app.demo_main:app --port 8000
```
```powershell
npm --prefix frontend run dev
```

- **Looks like:** uvicorn prints `Uvicorn running on http://127.0.0.1:8000`, and Vite prints `Local: http://localhost:5173/`.
  Open http://localhost:5173, then **Explore the Dashboard**. The slider shows 37 hours.
- **Check the API alone:** http://127.0.0.1:8000/api/health should show `"status":"ok"`, with `bengaluru_2025-10-21_to_23_v4` in `scenarios`.

---

## What is where (server)

| Path | What |
|---|---|
| `~/urbanflow_fix/` | Step scripts, `status.sh`, `common.sh`, the hazard engine (`data_pipeline/`), `tools/`, `config.yaml` (original saved as `config.yaml.before_calibration`), all logs |
| `~/urbanflow_fix/phase1b/` | Water-body table + log (step 0), dry-run config and pick logs (step 2), my smoke-test files (`water_bodies_smoketest.parquet`, `stage/`, `probe*.py`) |
| `~/urbanflow_fix/phase1a_scripts/` | The Phase 1 step scripts, runbook and code as they were before Phase 1b (kept, unused) |
| `~/urbanflow_fix/calib_v4.csv`, `plausibility_2022_v4.{log,json}`, `check_v4.log`, `hazard_v4.log`, `test_eval_v4.log` | Phase 1b results (created by steps 1–6) |
| `~/urbanflow_train_v3/` | Training code copy (now with `--lead_hours` / `--depth_input`); `data` → `local_stage/data_v2`; `.cache` → repo cache; `train_v4.log` |
| `~/urbanflow_train_v5/` | Steps 7–8: training code with `--future_rain`, logs, `lead_eval_v4.json` (v4 scored with the new table) |
| `~/Geospatial-Urban-Flood-Analytics/local_stage/data/hydrologic_components/` | Original (buggy) labels, untouched |
| `…/hydrologic_components_v2/` | Routing fixed, old absorption: almost no floods (kept for the record) |
| `…/hydrologic_components_v4/` | Phase 1b labels used for training (created by step 3; `routing_setup.json` records pits/lakes) |
| `…/local_stage/data_v2/` | Links to the original data, except `hydrologic_components` → v4 (after step 4) |
| `~/urbanflow_demo_export/` | Demo exports (old model, and the new `_v4`) |

`hydrologic_components_v3` was never created: Phase 1b replaced it before step 3 ran.

The source of every changed file is in this repo: `data_pipeline/hazard_engine.py`, `model_training/train_gnn.py`,
`tools/*.py` (new: `tools/build_water_bodies.py`, `tools/evaluate_lead_run.py`), `tools/server/*.sh` (new: `step0_water.sh`, `step7_train_rain.sh`, `step8_score_rain.sh`, `status_rain.sh`).
