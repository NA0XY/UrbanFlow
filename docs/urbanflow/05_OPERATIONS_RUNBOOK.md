# UrbanFlow Operations Runbook

## 1. Environment Rules

Project-local environments are mandatory:

- Use `.venv` for Python dependencies.
- Use repository-local `node_modules` through `npm`.
- Do not install Python packages or npm packages globally.
- Keep large runtime artifacts in project-local or explicitly configured storage paths.
- Never commit secrets.

## 2. Repository Orientation

```text
configs/             City, model, and platform configuration
data_pipeline/       Geospatial and weather preparation
model_training/      Training and evaluation
cloudflare-worker/   Public API gateway
hf-inference/        Private model runtime
backend/             Legacy local compatibility backend
frontend/            Transitional frontend
hpc-monitor-api/     Training telemetry API
hpc-monitor-app/     Expo monitoring client
experiments/         Evaluation orchestration
```

## 3. Python Environment Setup

From the repository root:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For the private HF runtime:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r .\hf-inference\requirements.txt
python -m pip install -r .\hf-inference\requirements-dev.txt
```

If `py` is unavailable, install a user-scoped Python runtime or use an approved bundled runtime. Do not install packages globally.

## 4. Node Environment Setup

For the Worker:

```powershell
Set-Location .\cloudflare-worker
npm.cmd install
npm.cmd test
```

For the tracked frontend:

```powershell
Set-Location .\frontend
npm.cmd install
npm.cmd run build
```

## 5. Configuration Checklist

Before extraction or training:

1. Confirm the city entry in `configs/cities.yaml`.
2. Confirm that required bounding-box or boundary inputs exist.
3. Confirm DEM presence or download path.
4. Confirm weather source and date window.
5. Confirm static graph artifacts.
6. Confirm yearly-cache manifest.
7. Verify that no cache file is truncated.
8. Record the exact Git commit and configuration snapshot.

## 6. Cache Integrity Procedure

The local `2016` tensor mirror failed archive validation during the documentation audit. Treat all cached years as untrusted until checked.

Minimum integrity procedure:

1. Compare file existence against the manifest.
2. Compare expected size against the canonical artifact store.
3. Confirm that each `.pt` artifact opens successfully with the project-local PyTorch runtime.
4. Rebuild or remirror any invalid year.
5. Record the repaired manifest checksum.

Do not launch a reproducibility run until the `2016` artifact is repaired.

## 7. Pipeline Execution Order

The exact flags vary by city and environment. Use script help and configuration snapshots before running long jobs.

Recommended order:

1. `data_pipeline/generate_hex_grid.py`
2. `data_pipeline/download_dem.py`
3. `data_pipeline/build_surface_edges.py`
4. `data_pipeline/map_urban_features.py`
5. `data_pipeline/fetch_hourly_weather_distributed.py`
6. `data_pipeline/compile_distributed_weather.py`
7. `data_pipeline/link_weather_to_hexagons.py`
8. `data_pipeline/hazard_engine.py`
9. `model_training/train_gnn.py`
10. `model_training/evaluate_model.py`

Use notebooks when they provide the preferred orchestration layer:

- `UrbanFlow_Colab_Distributed_Weather.ipynb`
- `UrbanFlow_Training_Server.ipynb`
- `UrbanFlow_Validation_Server.ipynb`

## 8. Training Recovery

Long training runs should use:

- yearly tensor caches;
- checkpoints;
- resume support;
- early stopping;
- metrics persistence;
- and the HPC monitor where available.

Recovery checklist:

1. Preserve the failed run directory.
2. Record the last completed fold and epoch.
3. Check disk capacity.
4. Verify cache files used by the next fold.
5. Resume from the latest valid checkpoint.
6. Compare resumed metrics against pre-failure trends.

## 9. Worker Verification

From `cloudflare-worker/`:

```powershell
npm.cmd test
```

The audited suite should report `8` passing tests.

## 10. Frontend Verification

From `frontend/`:

```powershell
npm.cmd run build
```

At audit time, the build passed with bundle-size warnings. Future work should split heavy mapping dependencies where practical.

## 11. Hosted Deployment Checklist

### 11.1 Private HF Runtime

1. Confirm private Dataset repository access.
2. Configure bearer token secrets.
3. Verify default-city artifacts.
4. Verify cold-start warmup.
5. Verify `/health`.
6. Run one authenticated prediction smoke test.

### 11.2 Cloudflare Worker

1. Configure HF runtime URL.
2. Configure HF bearer token.
3. Apply D1 migration.
4. Configure optional R2 binding only if saved snapshots are required.
5. Set CORS allowlist.
6. Run Worker contract tests.
7. Run one live prediction smoke test.

### 11.3 Frontend

1. Set Worker base URL.
2. Confirm city readiness list.
3. Confirm cold-start messaging.
4. Label proxy and experimental outputs accurately.
5. Verify map rendering and save-map workflow.

## 12. HPC Monitor

`hpc-monitor-api/api.py` exposes:

- `/health`
- `/metrics`
- `/metrics/stream`
- `/artifact`

Protected endpoints require a bearer token or supported query token. Query tokens are convenient for SSE clients but may leak through URLs, logs, or browser history. Prefer bearer headers where the client supports them.

## 13. Failure Triage

| Symptom | First checks |
| --- | --- |
| Weather extraction stops | Resume metadata, API throttling, disk space, missing city bbox |
| Training crashes with OOM | Batch size, cache loading strategy, graph size, checkpoint recovery |
| Training fold metrics collapse | Cache integrity, label distribution, temporal shift, source consistency |
| Worker returns cold-start response | HF runtime health, artifact warmup, private token |
| Non-Bengaluru inference fails | City artifacts and runtime loading support |
| Frontend build warns about chunk size | Map libraries, dynamic imports, bundle split configuration |

## 14. Release Checklist

Before a documented release:

1. Reconcile `main` and `newarch`.
2. Tag the release.
3. Persist a configuration snapshot.
4. Validate every yearly tensor cache.
5. Run Worker tests.
6. Run Python tests in a working project-local `.venv`.
7. Run frontend build.
8. Run one live hosted smoke path.
9. Publish a city-readiness matrix.
10. Update this documentation set.

