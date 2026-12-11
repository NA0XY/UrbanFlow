# UrbanFlow: handoff (2026-12-11)

State of the project at the end of the Claude Code session that ran the audit, Phase 1 and the start of Phase 1b.
Read this first, then [10_AUDIT_2026-12-11.md](10_AUDIT_2026-12-11.md) and [11_RETRAIN_RUNBOOK.md](11_RETRAIN_RUNBOOK.md).

---

## 1. What the project is

UrbanFlow predicts hourly urban flooding for Bengaluru:

- **Grid and graph:** 15,548 H3 res-9 hexagons, linked by 92,250 directed surface-flow edges built from the DEM.
- **Inputs:** 16 static features per hexagon, plus 4 dynamic weather features (rain, soil moisture, API, dynamic CN) from Open-Meteo, 2003–2025.
- **Labels:** a hazard engine (SCS-CN bucket model + routing) turns rain into simulated flood labels.
- **Model:** **GATv2** spatio-temporal GNN, `UrbanFlowSTGNN`:
  - 2-layer GRU over a 12 h input window;
  - static encoder;
  - one spatial block = two GATv2 layers (4 heads, then 1);
  - hidden size 64, 88,518 parameters.
- **Training extras:** focal loss, then a 4-epoch physics fine-tune (gravity / dry / sink penalties) with a zero-weight control arm. Platt scaling is applied afterwards.
- **Paper:** "A Computational Geospatial Framework for Predictive Urban Flood Analytics" (6-page IEEE style) reports F1 0.713 / PR-AUC 0.778 on 2025. **Those numbers are invalid** (see §3).
- **Demo:** FastAPI replay backend plus a React/deck.gl map. It replays a recorded 37-hour storm (21–23 Oct 2025).

## 2. Ground rules from the owner

- **Nothing on the Jupyter server is ever deleted.** Always write to new folders or files; scripts refuse to overwrite.
- The **Jupyter server is the source of truth** for everything except the frontend (which lives locally).
- **Do not push to GitHub** unless asked. Nothing from this session is committed; local branch `newarch`.
- Overwriting the 34 GB training tensor cache (`.cache/training/bengaluru/openmeteo`) **is approved** for the retrain.
- A GitHub token is embedded in the server repo's git remote. Treat it as exposed: **revoke it on GitHub**.
- **Collecting real flood data is ruled out** (owner: "impossible to get real data in India"). The 26 BBMP hotspots are **dropped as a reference**.
- The owner wants to **build on what exists, not start from scratch**.
- The owner runs long server jobs themself from the runbook and asks only when something errors. Manuals must show the expected output for every step.

## 3. What was found (audit, 2026-12-11)

1. **Label routing bug:**
   - The old hazard engine normalised routing weights by *signed* slope over a bidirectional graph. Some cells received up to 2,969× the water they should have, and some got negative shares. Water was created out of nothing.
   - About 1.04 M hex-hours sat at the 500 mm cap, and 60 % of 2025 positives came from 2.9 % of hexes.
   - With routing fixed (downhill only, mass-conserving), water essentially never reaches the 150 mm flood line. **The old 1.41 % positive rate was almost entirely the bug.**
2. **Broken features:**
   - `twi` was constant for all hexes, and `soil_group_enc` was −1 everywhere. Both are fixed in the new `train_gnn.py`.
   - 2003 is a 6-hour stub; it is now skipped.
3. **Absorption bug:** 0.2·S initial abstraction was applied every hour, forever. It is now event-based (taken once per storm; a storm ends after 6 dry hours).
4. **Hotspot check (now dropped):**
   - No simulator setting matches the 26 BBMP spots (AUC 0.44–0.51).
   - The spots are on *higher* ground with *less* upstream area. They are predicted best by population (AUC 0.80) and critical-facility flags (0.68), which points to reporting bias.
   - Useful as a paper remark; not used any more.
5. **Persistence beats the old model:**
   - On 2025 with the old labels, "same as last hour" scores **F1 0.994**, against the paper's GNN at 0.712.
   - The evaluation script reproduced the paper's numbers exactly (F1 0.712, PR-AUC 0.777, violation 0.0133), so the script is trustworthy.
6. **New labels (calib_v3 dry run) pass plausibility but are dominated by ponds:**
   - Settings: drain 0.5 mm/h, decay 0.96, 3 routing passes/h, threshold 50 mm, giving 0.52–0.62 %/yr.
   - **Passes:**
     - water balance: runoff never exceeds rain, runoff coefficient 0.56;
     - flooding rises with rain (0.07 % → 7.4 %);
     - terrain: ever-flooded vs upstream area AUC 0.95;
     - sensitivity: ±20 % on parameters gives 85–96 % overlap.
   - **But:**
     - the 804 topographic sink hexes are flooded **1,025 h/yr**, against 5 h/yr for all other hexes;
     - the flooded count takes **35–130 h to halve** after a peak;
     - labels ≈ "water ponding in DEM pits / lakes for days". Not urban flooding, and persistence will win again.

## 4. Decided framing

> A GATv2 GNN that **forecasts a physically corrected flood simulation of Bengaluru** from public data,
> evaluated on an untouched test year against simple baselines (persistence, rain threshold, logistic regression),
> with physical-plausibility checks in place of real-flood validation.

- The flood line moves from 150 mm "severe flood" to whatever the calibration picks (currently 50 mm).
- Limitations stated plainly:
  - simulated labels;
  - modelled rain;
  - static features from 2024–25 applied to all years;
  - untrained depth/risk heads;
  - a degenerate graph-total head (0.998 weight on one hex).

## 5. Done

### Phase 1 (complete; tested; uploaded; hashes match local)

| Change | Where |
|---|---|
| Downhill-only, mass-conserving routing; event-based SCS-CN (`simulate_hours`, shared by engine and tools) | `data_pipeline/hazard_engine.py` |
| Routing passes per hour (`hydrology.route_substeps`; 3 ≈ 0.25 m/s) | `hazard_engine.py`, `tools/calibrate_hazard.py` |
| `URBANFLOW_HAZARD_CONFIG` env and `--output_root` arg | `hazard_engine.py` |
| `soil_group_enc` A–D/1–4; TWI from DEM graph when constant; `STATIC_FEATURE_VERSION`; skip partial years | `model_training/train_gnn.py` |
| `--test_years` (held-out test year; production trains 2004–2023, validates 2024); writes `split.json` | `train_gnn.py` |
| Export uses the scaler years from `split.json` | `tools/export_demo_scenario.py` |
| Calibration grid (drain × decay × substeps × threshold) | `tools/calibrate_hazard.py` |
| Parameter pick → `config.yaml` (`--surrogate`: most passes, highest threshold, rate closest to 1 %) | `tools/pick_calibration.py` |
| Label gate (rates 0.05–5 %/yr, no persistent hexes) | `tools/check_labels.py` |
| Test-year scoring: GNN vs persistence / rain_12h / logistic / climatology; thresholds picked on val year | `tools/evaluate_test_year.py` |
| Plausibility: water balance, rain response, recession, terrain, sensitivity, optional event dates | `tools/plausibility_checks.py` |
| Step scripts 1–6, `status.sh`, `common.sh` | `tools/server/*.sh` |

### Demo (works locally)

- `backend/app/api/replay.py`: `GET /api/health`, `GET /api/scenarios`, `POST /api/predict`.
- `backend/app/demo_main.py`; scenario dir from `URBANFLOW_SCENARIO_DIR`.
- Frontend `App.jsx`: replay slider, change-vs-dry-hour view, observed outline, uncertainty. `vite.config.js` proxies `/api` to port 8000.
- Run commands are in runbook step 7.
- Current scenarios (old model): `local_stage/data/demo_scenarios/bengaluru_2025-10-22` (12 h) and `bengaluru_2025-10-21_to_23` (37 h).

## 6. Next: Phase 1b (approved by the owner, not started; only code reading had begun)

Goal: labels that mean urban flooding (not ponds), and a task where the GNN can beat persistence.

### A. Pit filling and lakes, in the hazard engine and tools

1. **Priority-flood depression filling on the hex graph.**
   - Outlets are boundary hexes (fewer than 6 neighbours).
   - `filled[v] = max(elev[v], filled[u] + ε)`, processed in increasing order of filled elevation.
   - Recompute edge slopes from the filled elevation, so every hex drains to the city edge.
   - Add as `hydrology.fill_pits: true`, applied wherever `precompute_routing_fractions` gets slopes: `process_year` in `hazard_engine.py`, `calibrate_hazard.py`, `plausibility_checks.py`.
2. **Real water bodies (tanks/lakes) act as storage.**
   - Water routed into a lake hex is removed (counted as a loss in the water balance), and lake hexes are forced to label 0.
   - **Open question:** the enriched geojson has **no water-body column**. The columns are hex_id, is_core, elevation_m, impervious_score, is_sink, sand/clay/silt_pct, soil_group, curve_number, ndvi_mean, ndbi_mean, pop_count, is_critical, twi.
   - The paper mentions an OSM water/wetland flag. Find where it is built (`load_static_features` in `train_gnn.py`, or the OSM step in `data_pipeline/`). Otherwise derive one (e.g. OSM `natural=water` / `water=lake|reservoir` via OSMnx, or NDVI < 0).
3. **Re-run:**
   - calibration (`step1_calibrate.sh` with a new output name, e.g. `calib_v4.csv`; about 25 min);
   - a dry-run pick on a copy of the config;
   - `plausibility_checks.py` on the dry-run config.
4. **Success criteria:**
   - sink hexes are no longer about 100 % of positives;
   - the flooded count halves within roughly 6–24 h after peaks;
   - terrain AUC is still > 0.5;
   - rates are 0.3–3 %.

### B. Forecasting from the current water state, in `train_gnn.py`

1. Add the **simulated water depth** (hazard parquet `residual_water_mm`) as an extra dynamic input channel over the 12 h window.
   - Fixed scaling, e.g. `log1p(mm)/4`, to avoid scaler changes.
   - Load it beside `flood_label` where the label tensors are built (around `train_gnn.py:1493–1510` and `2174–2190`), and store it in the per-year cache (the cache format/hash changes → rebuild, approved).
   - Concatenate in `FloodWindowDataset.__getitem__`. Set the model's `dynamic_dim = len(dyn_cols) + 1`.
2. Add `--lead_hours L` (default 1 = current behaviour).
   - Inputs t−12…t−1 → target label at t+L−1.
   - Restrict valid t so that t+L−1 < T.
   - Record it in `split.json` and `config_snapshot`.
3. Train the **3 h lead** first (one run ≈ 1–1.5 days on the V100). 1 h and 6 h runs are optional if time allows.
4. Update `evaluate_test_year.py`:
   - feed the same depth channel;
   - persistence = label[t−1] predicting label[t+L−1];
   - add a "depth now ≥ thr" rule and a logistic regression with depth.
5. Update `export_demo_scenario.py` for the depth channel and lead time.
6. **Success:** GNN F1 / PR-AUC beat persistence at the trained lead on 2025. If not, report that honestly.

### C. Then

- Update `step2`–`step6` and the runbook for the new names (`calib_v4`, new experiment name).
- The owner runs steps 2–6.
- Phase 3: rewrite the paper's Methods (Eqs 4–6 → new physics, pit filling, lakes, lead-time task), Results (test table vs baselines, plausibility report, physics/control, calibration, attribution) and Limitations. Load the new replay into the demo.
- Commit the local work on `newarch` (nothing committed yet). Revoke the exposed GitHub token.

## 7. Jupyter server

- **Login:** `ssh -i ~/.ssh/urbanflow_jupyter <server-user>@<server-ip>`. The real user and addresses are in `docs/urbanflow/SERVER.local.md` (git-ignored, on the owner's PC only).
- **Hardware:** Tesla V100 32 GB, 32 cores, 125 GB RAM.
- **Disk:** 97 % full, about 28 GB free; `step3_hazard.sh` refuses to run under 12 GB.
- **Repo and Python:**
  - repo: `~/Geospatial-Urban-Flood-Analytics`;
  - Python: `$R/.venvs/urbanflow-training-server/bin/python` (3.9);
  - `DATA_ROOT`: `get_data_dir()` appends `/data` unless the path's name is already `data`.
- **Windows shell gotchas:**
  - From Windows Git Bash, quote the key path: `"$HOME/.ssh/urbanflow_jupyter"`, because the home folder has a space.
  - PowerShell strips quotes in remote commands. Use Bash-tool ssh with single quotes, or scp a script.

| Server path | What |
|---|---|
| `~/urbanflow_fix/` | Step scripts, `status.sh`, `common.sh`, `RUNBOOK.md`, `docs/`, patched `data_pipeline/hazard_engine.py`, `tools/`, `config.yaml` (still uncalibrated: step 2 not run), logs |
| `~/urbanflow_fix/calib_v1.csv`, `calib_v2.csv`, `calib_v3.csv` (+ `.log`) | Calibration grids (v3 includes routing passes) |
| `~/urbanflow_fix/dryrun/` | Dry-run pick config and plausibility report for calib_v3 (the numbers in §3.6) |
| `~/urbanflow_fix/evaltest_oldmodel/` | Old-model test-eval smoke run (`test_eval_smoke.json`: persistence 0.994 vs GNN 0.712) |
| `~/urbanflow_fix/hot_diag.py` | The hotspot feature-AUC diagnostic (§3.4) |
| `~/urbanflow_train_v3/` | Training code copy (patched `train_gnn.py` + `hazard_engine.py`); `data` → `$R/local_stage/data_v2`; `.cache` → repo cache; `local_stage/run_configs/gatv2_fixedlabels_v3.yaml`; `train_v3.log` = an OLD failed log (FileNotFoundError, expected) |
| `$R/local_stage/data/hydrologic_components/` | Original buggy labels (untouched) |
| `$R/local_stage/data/hydrologic_components_v2/` | Routing fixed, old absorption: almost no floods |
| `$R/local_stage/data/hydrologic_components_v3/` | Does not exist yet (step 3 creates it) |
| `$R/local_stage/data_v2/` | Symlinks to the original data; `hydrologic_components` → v2 for now (step 4 repoints it) |
| Old model run | `$R/local_stage/data/experiments/model_outputs/openmeteo/bengaluru_openmeteo_gatv2_physics_v2_gatv2_0a45a5e3` |
| `~/urbanflow_demo_export/` | Demo exports |
| `~/urbanflow_demo_tools/` | Earlier export/probe scripts |

**Runbook status:** step 1 (calibration) is done. **Steps 2–6 must NOT be run until Phase 1b is finished**: the parameters, labels and training command will change.

## 8. Local machine (Windows)

- **Repo:** `D:\Code\Major Project\Geospatial-Urban-Flood-Analytics`, branch `newarch`, all changes uncommitted.
- **Docs:** `docs/urbanflow/10_AUDIT_2026-12-11.md`, `11_RETRAIN_RUNBOOK.md`, this file.
- **Demo Python env:** `.venv-demo` (Python 3.14; fastapi, uvicorn, httpx). `.claude/launch.json` has `demo-api` and `frontend`.
- **Paper PDF:** `UrbanFlow_Paper_6page (1).pdf` in the owner's Downloads folder.

## 9. Key numbers to carry into the paper

| Item | Value |
|---|---|
| Old paper (invalid labels) | F1@0.5 0.712, PR-AUC 0.777, violation 0.0133 on 2025 |
| Persistence on old labels | F1 0.994, PR-AUC 0.988 |
| Hotspot spots vs features | population AUC 0.80, critical 0.68, elevation 0.61 (higher), upstream area 0.39 |
| calib_v3 pick (pre-1b, will change) | drain 0.5 mm/h, decay 0.96, 3 passes/h, 50 mm, 0.52–0.62 %/yr |
| Plausibility (pre-1b) | runoff coeff 0.56; terrain AUC 0.95; sinks 1,025 h/yr vs 5 h/yr; halving 35–130 h |
