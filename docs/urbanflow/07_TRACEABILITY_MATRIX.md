# UrbanFlow Traceability Matrix

## 1. Evidence Classes

| Class | Meaning |
| --- | --- |
| Source | Current implementation code or configuration |
| Artifact | Local generated data, metrics, cache, or model snapshot |
| Git | Commit metadata or branch graph |
| Discussion | Gemini conversation export; intent only |
| Documentation | Existing README, guide, or runbook |

## 2. Current-State Claims

| Claim | Status | Primary evidence | Notes |
| --- | --- | --- | --- |
| Bengaluru graph uses H3 resolution-9 cells | Implemented | `configs/cities.yaml`, `data_pipeline/generate_hex_grid.py`, local graph artifacts | Audited graph has `15,548` cells |
| Static urban and environmental features are mapped | Implemented | `data_pipeline/map_urban_features.py`, `data_pipeline/map_advanced_features.py` | SoilGrids, Sentinel-2, WorldPop, OSM-related enrichment |
| Surface graph follows downhill topography | Implemented | `data_pipeline/build_surface_edges.py` | Do not describe as full drainage network |
| Hourly Open-Meteo data supports the active model | Implemented | distributed weather modules, cache snapshot | Active source in audited training snapshot |
| IMERG ingestion exists | Partially implemented | `data_pipeline/fetch_imerg_weather.py` | Secondary source path |
| SCS-CN weak labels drive training | Implemented | `data_pipeline/hazard_engine.py`, `model_training/train_gnn.py` | Not empirical ground truth |
| ST-GNN training exists | Implemented | `model_training/models.py`, `model_training/train_gnn.py` | Active snapshot uses GCN-style path and GRU |
| Hierarchical graph support exists | Partially implemented | `model_training/models.py`, edge-building helpers | Disabled in audited snapshot |
| Physics regularization exists | Implemented heuristic | `model_training/models.py`, training arguments | Not full hydrodynamic conservation |
| Temporal expanding-window validation exists | Implemented | training code and local metrics | Nine audited folds |
| Private hosted inference exists in code | Implemented | `hf-inference/` | Live health not verified during documentation generation |
| Public Worker gateway exists in code | Implemented | `cloudflare-worker/` | Local tests passed |
| Worker stores map metadata in D1 | Implemented | Worker source and `0001_init.sql` | R2 optional for artifacts |
| Multi-city serving is complete | Not established | config versus HF runtime behavior | Bengaluru-ready only |
| Empirical labels replace weak labels | Not established | empirical adapter versus active training flow | Validation adjunct only |
| Municipal EWS is operational | Not established | no operational evidence | Aspirational |

## 3. Historical Claims

| Claim | Evidence |
| --- | --- |
| Multi-city refactor began on 2026-02-19 | Git `fa3a3ce` |
| H3 generation was added on 2026-02-19 | Git `14d015f` |
| Distributed weather pipeline matured in late February | Git `b17819a`, `5928ee8`, `10c4650` |
| Static enrichment expanded on 2026-03-04 | Git `8c31478` |
| Hazard engine and ST-GNN landed on 2026-03-12 | Git `5aebc2c`, `dff5315`, `ec0ac6b` |
| Yearly cache reliability work landed in early April | Git history, `PROJECT_LOG.md` |
| Worker and HF runtime appeared in April | Git history, Worker and HF source |
| HF Dataset replaced R2 as primary artifact source | April history, `hf-inference` source |

## 4. Discussion Cross-Reference

| Gemini export topic | Implementation result |
| --- | --- |
| Expand daily ward model into richer flood platform | Implemented as H3 graph platform |
| Use H3 compromise | Implemented |
| Add hourly weather | Implemented |
| Use SCS-CN carefully | Implemented as weak labels; empirical replacement incomplete |
| Add graph-temporal learning | Implemented |
| Use Colab, Drive, and persistent workflows | Reflected in notebooks and artifact design |
| Add alert channels | Not implemented |
| Add hyperparameter optimization | Not implemented |
| Add full physical simulation | Not implemented |

## 5. Documentation Drift Register

| File or surface | Drift |
| --- | --- |
| `README.md` | Older R2 model-artifact statements |
| `docs/EDGE_DEPLOYMENT.md` | Mixes current HF Dataset path with stale R2 upload flow |
| `docs/PROJECT_GUIDE.md` | Some loss and graph-loss descriptions do not match active arguments |
| `frontend/README.md` | Still resembles stock Vite documentation |
| UI city options | Broader than audited hosted-runtime readiness |

## 6. Verification Record

| Check | Result |
| --- | --- |
| Python syntax compilation for core packages | Passed |
| Cloudflare Worker test suite | Passed: `8/8` |
| Frontend production build | Passed with chunk-size warnings |
| Git whitespace check | Passed; line-ending warnings only |
| Yearly-cache spot-check | Exposed invalid local `2016` mirror |
| Full Python tests | Not run; repository `.venv` executable was inaccessible and bundled runtime lacked project packages |
| Live hosted smoke test | Not run |

