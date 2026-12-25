# UrbanFlow System Overview

## 1. Executive Summary

UrbanFlow is a geospatial urban flood-risk research platform. It combines a city-scale H3 graph, static terrain and urban features, hourly weather tensors, hydrology-inspired weak labels, a spatiotemporal graph neural network, and an edge-oriented inference platform.

The strongest implemented workflow is for Bengaluru. The repository contains a broader multi-city configuration surface, but it does not yet contain equivalent trained and deployable artifacts for every configured city.

UrbanFlow is best described as:

- an **AI- and data-heavy research prototype**;
- an **offline geospatial data factory**;
- an **artifact-driven ST-GNN training system**;
- an **edge gateway plus private inference runtime**;
- and a **foundation for future operational flood-risk workflows**.

It should not yet be described as a fully validated municipal early-warning system.

## 2. Problem Context

Urban flooding depends on interacting factors: rainfall intensity, antecedent soil wetness, terrain, impervious surfaces, drainage constraints, land use, and the spatial propagation of runoff. Coarse city-level or ward-level predictions can hide localized risk. UrbanFlow addresses this by representing a city as H3 resolution-9 hexagons and modeling time-varying conditions over a spatial graph.

The project balances three constraints:

1. **Resolution:** preserve neighborhood-scale variation.
2. **Computational feasibility:** support long hourly histories without exceeding memory limits.
3. **Deployability:** expose compact predictions through a public API while keeping model execution private.

## 3. Current Objectives

### 3.1 Implemented Objectives

- Generate H3 city grids with a core-city mask.
- Attach elevation, terrain, soil, vegetation, built-up, population, and infrastructure-related features.
- Collect and map hourly weather histories.
- Build downhill surface-flow graph edges.
- Generate SCS Curve Number runoff and residual-water weak labels.
- Train a temporal graph model with expanding-window validation.
- Cache yearly tensors for repeatable training.
- Serve inference through a Cloudflare Worker and private Hugging Face runtime.
- Monitor long training runs through an authenticated SSE API and Expo client.

### 3.2 Partially Implemented Objectives

- Multi-city support.
- Empirical flood-event validation.
- IMERG-based weather comparison.
- Drift monitoring and outcome collection.
- Hierarchical graph modeling.
- Rich ablation and extreme-event evaluation.

### 3.3 Aspirational Objectives

- Municipal alerting workflows.
- Real-time sensor ingestion.
- Telegram or WhatsApp notifications.
- Coastal tide modeling.
- Climate-scenario analysis.
- Full hydrodynamic simulation.

## 4. Target Users

| User group | Need | Current support |
| --- | --- | --- |
| Research evaluators | Understand methodology, results, and limitations | Strong |
| ML engineers | Rebuild artifacts, train models, inspect metrics | Strong for Bengaluru |
| Platform engineers | Operate API gateway and private inference runtime | Implemented |
| Future maintainers | Trace decisions and distinguish current from legacy paths | Supported by this documentation set |
| Urban planners | Inspect risk-map demonstrations | Prototype support |
| Emergency operators | Depend on validated alerts and operational SLAs | Not yet supported |

## 5. Architectural Style

UrbanFlow uses a modular monorepo with:

- offline batch ETL;
- artifact-based boundaries between pipeline stages;
- notebooks and CLIs for orchestration;
- PyTorch and PyTorch Geometric model training;
- a public edge gateway;
- a private model runtime;
- optional local Docker services;
- and a retained legacy backend.

### 5.1 Logical Architecture

```mermaid
flowchart LR
  CFG["City configuration"] --> GRID["H3 grid"]
  GRID --> STATIC["Static feature mapping"]
  GRID --> EDGES["Surface edge construction"]
  WX["Hourly weather sources"] --> DYN["Dynamic hex tensors"]
  STATIC --> LABELS["Hydrology weak labels"]
  DYN --> LABELS
  EDGES --> TRAIN["ST-GNN training"]
  LABELS --> TRAIN
  TRAIN --> ART["Model and tensor artifacts"]
  ART --> HF["Private HF inference runtime"]
  UI["Frontend"] --> CF["Cloudflare Worker"]
  CF --> HF
  CF --> D1["D1 metadata and rate limits"]
  CF --> R2["Optional R2 saved snapshots"]
```

### 5.2 Repository Map

| Path | Responsibility | Status |
| --- | --- | --- |
| `data_pipeline/` | Geospatial acquisition, mapping, weak labels, validation helpers | Implemented |
| `model_training/` | Models, training, checkpointing, evaluation | Implemented |
| `cloudflare-worker/` | Public API gateway | Implemented |
| `hf-inference/` | Private hosted FastAPI inference service | Implemented |
| `backend/` | Local proxy and admin feedback path | Legacy but usable |
| `frontend/` | Transitional map consumer | Transitional |
| `hpc-monitor-api/` | Training telemetry and artifact access | Implemented |
| `hpc-monitor-app/` | Expo mobile training monitor | Implemented |
| `experiments/` | Evaluation orchestration | Partial |
| `configs/` | City, model, and platform configuration | Implemented |

## 6. Core Workflows

### 6.1 City Preparation

1. Read city configuration.
2. Generate H3 resolution-9 hexagons for a configured bounding box or city boundary.
3. Mark core cells with `is_core`.
4. Download or reuse DEM data.
5. Construct downhill edges from neighboring cells.
6. Map static environmental and urban features.

### 6.2 Weather Preparation

1. Extract hourly Open-Meteo ERA5-Land data with distributed workers.
2. Resume interrupted jobs when needed.
3. Compile worker outputs.
4. Map weather values onto H3 cells.
5. Build yearly tensor caches.

NASA IMERG V07 ingestion exists as a secondary path. The audited trained run uses Open-Meteo.

### 6.3 Training

1. Load the static graph.
2. Load yearly dynamic tensors.
3. Generate or load runoff and residual-water weak labels.
4. Create six-step temporal sequences.
5. Run expanding-window temporal folds.
6. Persist checkpoints, metrics, and best-model artifacts.

### 6.4 Hosted Inference

1. The frontend sends a prediction request to the Cloudflare Worker.
2. The Worker validates the request and enforces rate limits.
3. The Worker forwards a private bearer-authenticated request to the Hugging Face runtime.
4. The runtime loads or reuses private artifacts.
5. The runtime returns compact H3 prediction rows.
6. The Worker returns the response to the frontend.

### 6.5 Monitoring

1. The training process writes logs and artifacts.
2. The monitor API exposes token-protected metrics and SSE updates.
3. The Expo app displays progress, losses, F1 metrics, and events.

## 7. Current Readiness Statement

UrbanFlow has a credible Bengaluru research workflow and an implemented hosted-serving architecture. Its strongest claims are reproducible geospatial preparation, long-history tensor caching, spatiotemporal graph training, and edge/private-runtime integration.

The next maturity step is not adding more features. It is tightening truthfulness and reproducibility: repair artifact integrity, calibrate labels and outputs, complete multi-city readiness criteria, and reconcile documentation with the actual runtime.

