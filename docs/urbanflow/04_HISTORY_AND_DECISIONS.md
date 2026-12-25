# UrbanFlow History And Architecture Decisions

## 1. Historical Method

This history is reconstructed from:

- Git commits and branches;
- `PROJECT_LOG.md`;
- the supplied Gemini conversation export;
- source-code state;
- migrations;
- configuration files;
- and local artifacts.

Where the reason for a change cannot be established, this document says so explicitly.

## 2. Branch Context

| Branch | Audited state |
| --- | --- |
| `newarch` | Active audited implementation line at `b5807b0` |
| `main` | Contains merge-side commits not present on `newarch` |
| `origin/harsh` | Earlier shared ancestor line |

At audit time:

- `newarch` was `144` commits ahead of `main`;
- `main` contained `6` commits not present on `newarch`;
- no tags or formal releases were present.

## 3. Commit-Backed Timeline

| Date | Commit or range | Change | Reason and impact |
| --- | --- | --- | --- |
| 2026-02-19 | `fa3a3ce` | Config-driven multi-city refactor | Established reusable city configuration |
| 2026-02-19 | `14d015f` | H3 grid generator | Replaced coarse spatial framing with fine-grained cells |
| 2026-02-20 | `b1f8000` | Bounding-box and spatial masking changes | Added geographic scoping and core-cell handling |
| 2026-02-20 | `7f9b603` | DVC and validation support | Added artifact reproducibility surface |
| 2026-02-21 | `581125b` | Cloud-hybrid data pipeline | Supported notebook and remote workflows |
| 2026-02-21 | `a3e183e` | Hourly spatial weather mapping | Increased temporal fidelity |
| 2026-02-23 | `b17819a` | Hibernation and auto-resume | Made long extraction jobs survivable |
| 2026-02-23 | `5928ee8` | Relational Parquet flow | Reduced memory pressure and Code 137 failures |
| 2026-02-23 | `10c4650` | Distributed scraper | Improved extraction throughput |
| 2026-03-04 | `5187b3a` | PyArrow streaming for very large row counts | Improved scale |
| 2026-03-04 | `8c31478` | SoilGrids, Sentinel-2, WorldPop, and OSM mapping | Expanded urban and environmental context |
| 2026-03-04 | `17a789c` | Empirical-validation adapter | Began connecting model outputs to observed-event evidence |
| 2026-03-12 | `5aebc2c` | Hazard engine | Established SCS-CN weak labels |
| 2026-03-12 | `dff5315` | Graph-temporal model | Established main ML architecture |
| 2026-03-12 | `ec0ac6b` | Training workflow | Enabled repeatable model runs |
| 2026-03-12 | `6d57ae2` | Experiment orchestration | Added evaluation surface |
| 2026-03-12 | `93168f0` | IMERG support | Added alternate weather source |
| 2026-03-16 to 2026-03-25 | Commit series | OOM handling, batching, checkpoints, early stopping, cloudburst logic, monitor tooling | Hardened long-running training |
| 2026-03-30 to 2026-04-01 | Commit series | Copernicus DEM, hydrology helpers, hierarchical support, drift helpers, local backend, Redis option, SSE monitor | Expanded research and operational capabilities |
| 2026-04-03 to 2026-04-08 | Commit series | Yearly caches, validation workflow, dtype and checkpoint fixes | Improved throughput and reproducibility |
| 2026-04-11 | Commit series | Worker, D1 migration, HF inference scaffold, contract tests | Established public-edge/private-runtime architecture |
| 2026-04-15 | Commit series | Private HF Dataset artifacts, Worker resiliency, CORS, backend proxy, frontend map, runbooks | Replaced R2 as primary model-artifact source |
| 2026-05-06 | `b5807b0` | Missing city bounding-box fallback | Reduced extractor brittleness |

## 4. Architecture Decision Records

### ADR-001: Use H3 Resolution-9 Cells

**Status:** Accepted  
**Evidence:** Gemini discussion, `generate_hex_grid.py`, Bengaluru artifacts  
**Decision:** Use H3 resolution-9 cells instead of ward-only nodes.  
**Rationale:** Preserve local variation while keeping graph size computationally manageable.  
**Impact:** Bengaluru graph contains `15,548` cells.  
**Limitation:** Administrative aggregation may still be required for municipal reporting.

### ADR-002: Use Weak Hydrology Labels

**Status:** Accepted with limitation  
**Evidence:** Gemini discussion, `hazard_engine.py`, training flow  
**Decision:** Use SCS-CN runoff and residual water as weak supervision.  
**Rationale:** Empirical municipal flood labels are sparse and inconsistent.  
**Impact:** Training is possible across long weather histories.  
**Limitation:** Outputs must not be presented as measured flood depth or verified flood events.

### ADR-003: Use Distributed Hourly Open-Meteo Extraction

**Status:** Accepted  
**Evidence:** Commit history, distributed fetcher, compiler, local yearly caches  
**Decision:** Use distributed extraction with resumability and yearly tensors.  
**Rationale:** Long hourly histories exceeded simple notebook workflow reliability.  
**Impact:** Training can reuse `2003-2025` dynamic caches.  
**Limitation:** Cache integrity must be checked; the local `2016` mirror currently fails validation.

### ADR-004: Separate Public Edge Gateway From Private Inference

**Status:** Accepted  
**Evidence:** Worker source, HF runtime source, April commit history  
**Decision:** Use Cloudflare Worker publicly and private Hugging Face FastAPI for model execution.  
**Rationale:** Keep model runtime and artifact credentials off the public frontend.  
**Impact:** Public requests gain validation, rate limiting, and cold-start handling.  
**Limitation:** Additional city artifact loading remains incomplete.

### ADR-005: Use Private Hugging Face Dataset For Model Artifacts

**Status:** Accepted; older docs stale  
**Evidence:** `hf-inference` artifact store and README  
**Decision:** Download model artifacts from a private Hugging Face Dataset repository.  
**Rationale:** Centralize hosted-runtime artifact retrieval.  
**Impact:** R2 is no longer the primary model-artifact store.  
**Limitation:** Some runbooks still describe the superseded R2 path.

## 5. Discussion Versus Implementation

| Topic | Discussion direction | Audited implementation |
| --- | --- | --- |
| Spatial units | Wards, hydrologic units, H3 compromise | H3 resolution-9 cells implemented |
| Weather | Daily sources, CHIRPS, IMERG, hourly sources | Open-Meteo hourly baseline; IMERG secondary |
| Ground truth | Municipal logs and empirical validation | SCS-CN weak labels remain primary |
| Physics | Conservation-aware flood modeling | Heuristic physics regularization |
| Graph | Rich drainage and infrastructure propagation | Primary saved graph is downhill surface flow |
| Deployment | R2 and edge serving concepts | Cloudflare Worker plus private HF runtime and HF Dataset artifacts |
| Multi-city | Bengaluru, Mumbai, Chennai, Delhi, Hyderabad | Configurable surface; Bengaluru is evidenced |
| Alerts | Sensors and messaging | Aspirational |
| Tuning | Optuna, Ray Tune, population-based tuning | Not implemented |

## 6. Abandoned Or Superseded Approaches

- Ward-only graph nodes were superseded by H3 cells.
- Full hydrodynamic simulation was not adopted.
- R2 model-artifact storage was superseded by private Hugging Face Dataset retrieval.
- The local backend ceased to be the primary public serving path.
- Old frontend experiments should not be treated as canonical system behavior.
- Hyperparameter-optimization concepts remain unimplemented.

## 7. Unknowns

The repository does not establish:

- the live deployment health of Cloudflare or Hugging Face services on 2026-06-03;
- municipal acceptance or operational use;
- calibrated flood-depth accuracy;
- complete multi-city artifact parity;
- or a formal release version.

