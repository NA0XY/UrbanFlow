# UrbanFlow Complete Project Book

## Publication Record

| Field | Value |
| --- | --- |
| Project | UrbanFlow: Geospatial Urban Flood Analytics |
| Audited repository | `D:\Code\Major Project\Geospatial-Urban-Flood-Analytics` |
| Audited branch | `newarch` |
| Audited commit | `b5807b0597bdd11f7d52faae68e1d7a5637e2ca2` |
| Commit timestamp | `2026-05-06T14:47:52+05:30` |
| Documentation date | `2026-06-03` |
| Primary evidenced city | Bengaluru |
| Source-history range | `2026-02-19T23:38:52+05:30` to `2026-05-06T14:47:52+05:30` |
| Git commits inspected | `235` |
| Tracked files inspected | `145` |
| Gemini export inspected | `398` pages |

## How To Read This Book

This book is the current-state technical record, historical reconstruction, codebase audit, operational handover, and research-continuation guide for UrbanFlow. It is deliberately larger than an ordinary README. It exists for four different readers:

1. A project evaluation committee that needs to understand what was actually built.
2. A future engineer who needs to rebuild, operate, debug, or extend the system.
3. A researcher who needs to distinguish demonstrated results from proposed work.
4. An auditor who needs timestamps, source references, and an evidence trail.

The book uses six status labels:

| Label | Meaning |
| --- | --- |
| **Implemented** | The current codebase or local artifact set directly supports the statement. |
| **Partially implemented** | Meaningful code exists, but the end-to-end claim is incomplete. |
| **Scaffolded** | An interface, placeholder, or extension point exists without a finished workflow. |
| **Legacy** | Code remains useful for compatibility or local workflows, but it is not the primary architecture. |
| **Aspirational** | The idea appears in discussions or roadmap material but is not implemented. |
| **Unknown** | The inspected evidence does not establish the fact. |

The original Gemini export and `PROJECT_LOG.md` contain valuable design reasoning, but neither is automatically treated as proof of current implementation. Whenever the diary, discussion, configuration, and current code disagree, this book gives precedence to the current code and records the discrepancy.

---

# Part I: Executive Understanding

## 1. What UrbanFlow Is

UrbanFlow is a geospatial urban flood-risk research platform. It represents a city as a graph of H3 resolution-9 hexagons, enriches those cells with terrain and urban features, maps hourly weather histories onto the graph, produces hydrology-inspired weak labels, trains a spatiotemporal graph neural network, and exposes compact inference rows through a public edge API backed by a private model runtime.

The implemented platform is not one program. It is a system of cooperating pipelines and services:

1. **Offline geospatial preparation** builds the city lattice and terrain graph.
2. **Static feature enrichment** maps soil, satellite, population, and infrastructure context.
3. **Hourly weather preparation** creates long-history spatiotemporal tensors.
4. **Hydrology-inspired labeling** converts rain and soil moisture into runoff and residual-water proxies.
5. **ST-GNN training** learns a flood-risk classifier over graph-structured time windows.
6. **Evaluation and monitoring** record metrics, artifacts, uncertainty, and runtime state.
7. **Hosted inference** loads private artifacts and answers prediction requests.
8. **Public API gateway** validates, rate-limits, and proxies inference.
9. **Frontend surfaces** visualize compact H3 risk rows.

The strongest implemented and evidenced city is Bengaluru. The codebase is designed to expand to other cities, but multi-city configuration should not be mistaken for complete multi-city model readiness.

## 2. What UrbanFlow Is Not Yet

UrbanFlow should not currently be described as:

- a production municipal early-warning system;
- a calibrated flood-depth estimator;
- a full hydrodynamic simulator;
- a complete underground-drainage-network model;
- a fully empirical flood-event prediction system;
- or a validated five-city hosted service.

Those directions are useful roadmap goals. They are not the current audited state.

## 3. Primary Objectives

### 3.1 Implemented Objectives

- Produce neighborhood-scale flood-risk scores on an H3 lattice.
- Preserve spatial context with downhill surface-flow graph edges.
- Preserve temporal context with hourly weather windows and GRU encoding.
- Operate on long historical windows without repeatedly rebuilding tensors.
- Survive long-running notebook and HPC workloads through caches, checkpoints, resume state, and runtime logs.
- Keep the hosted model runtime private while exposing a constrained public API.
- Provide visual and mobile observability for long training jobs.

### 3.2 Partially Implemented Objectives

- Transfer the system to additional cities.
- Compare Open-Meteo and IMERG consistently.
- Evaluate model hotspots against empirical flood-event records.
- Detect feature drift after deployment.
- Ingest confirmed outcomes into a retraining queue.
- Activate hierarchical macro-to-micro graph learning.

### 3.3 Aspirational Objectives

- Real-time sensor ingestion.
- Municipal operations integration.
- Messaging-based alert channels.
- Coastal tide and storm-surge logic.
- Climate-scenario evaluation.
- Full calibrated hydraulic depth prediction.

## 4. Target Users

| User | Current value | Important limitation |
| --- | --- | --- |
| Final-year-project evaluators | End-to-end data, ML, and platform architecture | Claims must be phrased as prototype evidence |
| ML researchers | Reproducible Bengaluru graph-temporal training surface | Weak labels remain the primary training target |
| Data engineers | Distributed weather extraction and cache pipelines | Large artifact integrity needs explicit validation |
| Platform engineers | Worker and private-runtime serving path | Multi-city runtime loading remains narrow |
| Future frontend developers | Stable Worker request and response contract | Current visual implementations are transitional |
| Urban planners | High-resolution map demonstration | Not a validated decision-support product |
| Emergency operators | Potential future use | No operational SLA, sensor feed, or alert workflow |

## 5. Current Readiness Statement

UrbanFlow is a credible research and engineering prototype. Its most defensible story is not that it solves every municipal flood problem. Its value is that it integrates:

- a scalable H3 geospatial representation;
- static and dynamic environmental data;
- a hydrology-inspired weak-label engine;
- graph-temporal learning;
- recoverable HPC-oriented training;
- uncertainty-aware outputs;
- private hosted inference;
- edge request handling;
- and monitoring surfaces.

Its next maturity step is evidence tightening: artifact integrity, calibrated evaluation, documentation alignment, and explicit city readiness gates.

---

# Part II: Current Architecture

## 6. System Context

The live repository has two main planes:

1. **Offline model-production plane:** geospatial ETL, weak-label generation, tensor caching, training, evaluation, and artifact export.
2. **Online demonstration plane:** frontend, Cloudflare Worker, private Hugging Face inference runtime, D1 metadata, and optional R2 saved-map artifacts.

The HPC monitor is a supporting operational plane for long training runs.

## 7. Logical Architecture

```mermaid
flowchart LR
  CFG["configs/cities.yaml"] --> GRID["H3 grid generation"]
  GRID --> DEM["DEM sampling"]
  DEM --> EDGES["Downhill surface edges"]
  GRID --> STATIC["Static feature enrichment"]
  WX1["Open-Meteo Archive API"] --> FETCH["Distributed hourly weather extraction"]
  WX2["NASA IMERG via GEE"] --> IMERG["Optional IMERG extraction"]
  FETCH --> COMPILE["Shard compiler"]
  COMPILE --> LINK["KDTree hex-to-weather mapping"]
  STATIC --> LABEL["SCS-CN hazard engine"]
  LINK --> LABEL
  LABEL --> CACHE["Yearly tensor caches"]
  EDGES --> CACHE
  CACHE --> TRAIN["ST-GNN training"]
  TRAIN --> EVAL["Evaluation and artifacts"]
  EVAL --> HFDS["Private HF Dataset artifact repository"]
  HFDS --> HF["Private HF FastAPI runtime"]
  UI["Frontend"] --> WK["Cloudflare Worker"]
  WK --> HF
  WK --> D1["Cloudflare D1"]
  WK --> R2["Optional R2 saved-map snapshots"]
  TRAIN --> MON["HPC monitor API"]
  MON --> APP["Expo monitor app"]
```

## 8. Repository Subsystems

| Path | Responsibility | Audited status |
| --- | --- | --- |
| `configs/` | City, model, and web-platform configuration | Implemented, with drift |
| `data_pipeline/` | Spatial grid, terrain, weather, hydrology, validation, drift, outcomes | Mixed implemented and partial |
| `model_training/` | Model definitions, training, evaluation, weights | Implemented |
| `experiments/` | Source comparison, architecture comparison, sensitivity, extreme events | Partial |
| `hf-inference/` | Private hosted model runtime | Implemented for default-city path |
| `cloudflare-worker/` | Public edge API, D1 metadata, rate limiting, optional R2 snapshots | Implemented and locally tested |
| `backend/` | Local FastAPI compatibility proxy, optional Redis, manual label queue | Legacy but useful |
| `frontend/` | Transitional React map demonstration | Implemented but transitional |
| `hpc-monitor-api/` | Authenticated metrics, SSE, and artifact access | Implemented |
| `hpc-monitor-app/` | Expo mobile operations monitor | Implemented |
| `utils/` | Environment, path, retry, and visualization helpers | Implemented |
| notebooks | Colab extraction, server training, validation, and visualization orchestration | Implemented workflow assets |

## 9. Runtime Boundaries

### 9.1 Public Boundary

The Cloudflare Worker is the intended public API boundary. It handles:

- request validation;
- supported-city checks;
- client-key-based rate limiting;
- Hugging Face token injection;
- cold-start translation;
- D1 writes;
- R2 snapshot access;
- and CORS behavior.

### 9.2 Private Boundary

The Hugging Face FastAPI runtime is the intended private compute boundary. It handles:

- private artifact download;
- model warmup;
- static-graph loading;
- lazy yearly-tensor loading;
- inference;
- and MC-dropout uncertainty.

### 9.3 Legacy Local Boundary

The repository also contains a local FastAPI backend. Its primary prediction route now proxies the Worker. This service remains useful for local compatibility, Redis caching, GeoJSON conversion, and the manual label-event queue. It should not be confused with the private HF runtime.

---

# Part III: Configuration And City Readiness

## 10. City Configuration

`configs/cities.yaml` declares five city keys:

| City key | Display name | H3 resolution | EPSG | Bounding box present | Audited readiness |
| --- | --- | ---: | ---: | --- | --- |
| `bengaluru` | Bengaluru, Karnataka, India | 9 | 32643 | Yes | Primary evidenced city |
| `mumbai` | Brihanmumbai, Maharashtra, India | 9 | 32643 | Yes | Partial expansion path |
| `chennai` | Chennai, Tamil Nadu, India | 9 | 32644 | No | Config placeholder |
| `delhi` | New Delhi, Delhi, India | 9 | 32643 | No | Config placeholder |
| `hyderabad` | Hyderabad, Telangana, India | 9 | 32644 | No | Config placeholder |

The May 6 commit `b5807b0` added a weather-extraction fallback that can infer a missing bounding box from a generated hex grid. That improves extraction resilience. It does not make every downstream script bounding-box independent. For example, hierarchical graph construction and the distributed compiler still rely on configured bounding-box values.

## 11. Model Parameter Configuration

`configs/model_params.yaml` contains an older compact hyperparameter surface:

- GAT input channels: `10`
- GAT hidden channels: `64`
- GAT output channels: `16`
- GAT heads: `4`
- GRU hidden size: `64`
- GRU layers: `2`
- training epochs: `100`
- batch size: `32`
- learning rate: `0.001`

The active trainer exposes richer CLI defaults:

- hidden dimension: `128`
- epochs: `30`
- batch size: `16`
- sequence length: `6`
- learning rate: `0.001`
- early stopping patience: `15`
- optional GAT;
- optional hierarchy;
- optional AMP;
- optional curriculum;
- optional SWA;
- optional W&B;
- optional fine-tuning;
- and physics weight `0.01`.

The YAML file is therefore not a complete authoritative description of current trainer behavior. A future cleanup should either remove it, update it, or make the trainer explicitly consume it.

## 12. Web Platform Configuration

`configs/web_platform.json` centralizes:

- default city;
- demonstration year and date;
- supported city declarations;
- cold-start text;
- storage prefixes;
- Worker rate limits;
- map camera settings;
- and frontend story copy.

Two important discrepancies remain:

1. Cold-start text says `Connecting to R2 Storage` and `Downloading Model Weights`, but hosted model artifacts now come from a private Hugging Face Dataset repository.
2. `supportedCities` lists five cities, while the audited HF runtime warms only the default city and does not load static payloads for every advertised city.

---

# Part IV: Geospatial Data Factory

## 13. H3 Grid Generation

The city lattice is generated by `data_pipeline/generate_hex_grid.py`.

### 13.1 Inputs

- city key;
- city display name;
- H3 resolution;
- optional configured bounding box;
- OSM geocoded city boundary.

### 13.2 Behavior

1. Use the configured bounding box when present.
2. Otherwise use an OSM boundary as the grid boundary.
3. Fetch the core city boundary from OSM.
4. Buffer that core boundary by `0.04` degrees.
5. Generate H3 cells at the configured resolution.
6. Reconstruct cell polygons.
7. Mark each cell with `is_core`.
8. Write `data/raw/{city}/{city}_hex_grid.geojson`.

### 13.3 Interpretation

The `is_core` field distinguishes the main visible city area from a surrounding simulation domain. The buffer helps retain surrounding context that may influence runoff movement.

### 13.4 Limitations

- OSM boundary acquisition is a live external dependency.
- The buffer is a simple geographic-degree buffer rather than a hydrologic catchment boundary.
- The cached output short-circuits regeneration if a file already exists.

## 14. DEM Acquisition

`data_pipeline/download_dem.py` provides Copernicus DEM acquisition. The commit history shows the DEM path was updated on March 30, 2026:

- `f3d9e17` at `2026-03-30T23:04:27+05:30`: add Copernicus DEM download step.
- `45e8cfc` at `2026-03-30T23:12:02+05:30`: update to current Copernicus collection.

## 15. Surface Graph Construction

`data_pipeline/build_surface_edges.py` builds the primary saved graph.

### 15.1 Inputs

- H3 grid GeoJSON;
- `dem.tif`;
- city configuration.

### 15.2 Procedure

1. Validate that the H3 grid and DEM exist.
2. Reproject the H3 grid when its CRS differs from the DEM.
3. Check that the DEM covers the full H3 grid.
4. Sample elevation at each hex centroid.
5. Persist elevation into the H3 GeoJSON.
6. Inspect each H3 cell's immediate neighbors.
7. Create a directed edge when source elevation is greater than target elevation.
8. Store `elevation_diff` and `slope`.
9. Write `{city}_surface_edges.parquet`.

### 15.3 Correct Interpretation

The primary graph is a downhill surface-topography graph. The stored `slope` is currently an elevation-difference proxy. It is not a distance-normalized hydraulic slope.

### 15.4 Hierarchical Graph Support

The same module contains `build_dual_resolution_graph`, which constructs:

- macro H3 resolution-7 adjacency;
- micro H3 resolution-9 adjacency;
- and macro-to-micro cross edges.

This is a real implementation surface, but the audited trained snapshot has `hierarchical: false`.

## 16. Graph Physics Audit

`data_pipeline/validate_graph_physics.py` checks:

1. Every directed edge follows the strict downhill condition.
2. Sink cells are counted.
3. Edge nodes exist in the spatial grid.
4. `elevation_diff` values remain positive.
5. Duplicate source-target edges do not exist.

The script calls the graph “Physics-Ready” when those checks pass. This phrase should be interpreted narrowly: it verifies local edge consistency, not full hydrodynamic validity.

## 17. Basic Urban Feature Mapping

`data_pipeline/map_urban_features.py` processes:

- land-use features;
- water-body sink indicators;
- imperviousness heuristics;
- and infrastructure-related edge candidates.

The diary discusses drainage lines and pipelines as accelerated edges. The training graph audited in this repository still primarily consumes `{city}_surface_edges.parquet`. Infrastructure edge ideas should therefore be documented as enrichment and experimental graph-extension work, not as the definitive active topology.

## 18. Advanced Static Feature Mapping

`data_pipeline/map_advanced_features.py` contains richer enrichment logic.

### 18.1 Soil

- SoilGrids access;
- hydrologic soil-group classification;
- raster clip materialization;
- raster sampling;
- checkpoint and cache behavior;
- curve-number lookup.

### 18.2 Satellite

- Sentinel-2 access;
- scene handling;
- vegetation and built-up indicators;
- NDVI and NDBI-derived context.

### 18.3 Population

- WorldPop acquisition;
- corruption checks;
- raster sampling;
- population exposure context.

### 18.4 Infrastructure

- OSM-derived critical amenities;
- intersection with H3 cells;
- priority context.

### 18.5 Hydrologic Feature Helpers

The module also contains:

- antecedent precipitation index calculation;
- dynamic SCS-CN helpers;
- and TWI-related computation.

### 18.6 Audit Note

The file contains more than one `enrich_soil` definition. In Python, the later definition replaces the earlier one at import time. This makes historical logic harder to understand and should be cleaned up.

---

# Part V: Hourly Weather Engineering

## 19. Open-Meteo Distributed Extraction

The active baseline weather source is the Open-Meteo Archive API. The distributed extractor is `data_pipeline/fetch_hourly_weather_distributed.py`.

### 19.1 Sampling Grid

The extractor builds latitude-longitude sampling points at `0.01` degree spacing, approximately one kilometer. For each point it requests:

- hourly precipitation;
- hourly near-surface soil moisture.

### 19.2 Time Chunking

Each weather point is fetched in approximately two-year chunks. This reduces API timeout exposure and allows point-level caching.

### 19.3 Rate-Limit Recovery

When the extractor identifies an hourly limit error, it pauses for twenty minutes and resumes. The script also emits heartbeat messages so notebook users can distinguish a slow operation from a stalled one.

### 19.4 Distributed Worker Slicing

The CLI accepts:

- `--worker_id`
- `--total_workers`

The spatial point list is sliced so multiple notebook workers can operate independently.

### 19.5 May 6 Bounding-Box Fallback

The current extractor normalizes configured bounding boxes. If a valid bounding box is absent, it can infer one from the city hex-grid file. This behavior was added by `b5807b0` at `2026-05-06T14:47:52+05:30`.

### 19.6 Remaining Memory Risk

Within a worker, extracted point DataFrames are still accumulated in `all_weather_dfs` and concatenated before the worker shard is written. The later compiler is streaming, but worker memory use can still grow with assigned nodes. This is a practical continuation target.

## 20. Distributed Shard Compiler

`data_pipeline/compile_distributed_weather.py`:

1. Finds worker shard Parquets.
2. Reads weather-node IDs.
3. Reconstructs grid coordinates from the configured bounding box.
4. Creates a dense ID remapping.
5. Streams each shard into a PyArrow Parquet writer.
6. Deletes worker files after successful compilation.

This module was specifically shaped by Code 137 OOM failures. It avoids a full in-memory concat.

### 20.1 Limitation

The compiler still reads `cities_config[city_key]["bbox"]`. The extractor's missing-bbox fallback does not automatically make the compiler safe for cities lacking a configured bounding box.

## 21. Hex-To-Weather Mapping

`data_pipeline/link_weather_to_hexagons.py` decouples weather nodes from H3 mapping.

### 21.1 Procedure

1. Load only spatial columns from the raw weather-node Parquet.
2. Deduplicate weather-node coordinates.
3. Build a SciPy `cKDTree`.
4. Project H3 cells into a planar CRS for centroid calculation.
5. Convert centroids back to WGS84.
6. Associate each H3 cell with its nearest weather node.
7. Stream the raw node table into a relational weather-node Parquet.
8. Write a smaller H3-to-weather-node mapping Parquet.

### 21.2 Relational Result

The active representation is split:

- `{city}_hourly_weather_nodes.parquet`
- `{city}_hex_weather_mapping.parquet`

This avoids repeating identical weather rows for every mapped hexagon.

## 22. IMERG Secondary Path

`data_pipeline/fetch_imerg_weather.py` provides a NASA GPM IMERG V07 path through Google Earth Engine.

Its history includes:

- non-interactive GEE initialization;
- project-ID forwarding;
- monthly and spatial batching;
- V07 migration;
- chunk-level caching;
- retry behavior;
- and server-side aggregation.

IMERG is a meaningful alternate source path. The audited trained snapshot uses Open-Meteo, so IMERG should be described as a secondary experiment path rather than the production baseline.

---

# Part VI: Hydrology-Inspired Weak Labels

## 23. Why Weak Labels Exist

Urban flood-event labels are difficult to obtain consistently at hourly H3 resolution. UrbanFlow therefore uses a hydrology-inspired proxy pipeline to create training labels over long weather histories.

This choice makes model training possible. It also creates the most important scientific limitation in the project: model classification quality is primarily quality against the weak-label engine, not direct proof of observed municipal flood-event accuracy.

## 24. Hazard Engine Inputs

`data_pipeline/hazard_engine.py` reads:

- relational hourly weather-node data;
- H3-to-weather-node mapping;
- static curve-number context;
- city key;
- source identifier;
- decay factor;
- and worker count.

## 25. Dynamic Retention

The code computes:

```text
S_base = 25400 / CN - 254
```

It normalizes soil moisture and reduces retention under wet conditions:

```text
S_dynamic = S_base * (1 - 0.8 * normalized_soil_moisture)
```

The result is clamped at zero.

## 26. SCS-CN Runoff

The initial abstraction is:

```text
Ia = 0.2 * S_dynamic
```

Runoff is:

```text
Q = (P - Ia)^2 / (P - Ia + S_dynamic) when P > Ia
Q = 0 otherwise
```

## 27. Residual-Water Memory

The residual-water proxy is:

```text
W_t = clamp(lambda * W_(t-1) + Q_t, 0, 500)
```

The default decay factor is `0.75`, meaning seventy-five percent of the preceding residual state remains into the next hour before new runoff is added.

## 28. Label Generation

After per-year hazard files are produced, the engine:

1. Reads positive residual-water values.
2. Samples up to ten million values for percentile estimation.
3. Calculates a global `P95` residual-water threshold.
4. Streams each yearly Parquet in batches.
5. Writes `flood_label = 1` when residual water reaches or exceeds the threshold.

## 29. Memory Engineering

The engine is designed around memory constraints:

- year-level parallelism;
- month-level weather slices;
- PyArrow filtering;
- streamed year merge;
- streamed label rewrite;
- bounded percentile samples;
- explicit garbage collection;
- runtime JSONL logs;
- and per-run runtime logs.

## 30. Scientific Interpretation Rules

Correct terms:

- hydrology-inspired weak label;
- SCS-CN runoff proxy;
- residual-water proxy;
- physically motivated heuristic;
- flood-risk classification target.

Incorrect terms unless separately proven:

- observed flood ground truth;
- calibrated flood depth;
- full drainage simulation;
- hydraulic digital twin;
- mass-conserving hydrodynamic model.

---

# Part VII: Empirical Evidence And Feedback

## 31. Empirical Validation Adapter

`data_pipeline/build_empirical_validation.py` attempts to build an empirical hotspot layer from:

1. Bengaluru BBMP fallback hotspot names.
2. DuckDuckGo HTML search snippets.
3. Hugging Face `dslim/bert-base-NER`.
4. OSM Nominatim geocoding.
5. H3 spatial joins.

## 32. What The Adapter Actually Establishes

The adapter can produce a hotspot-oriented empirical layer for cross-reference. It does not currently replace the hazard-engine labels in the trainer.

The module's top-level documentation says it “replaces synthetic SCS-CN ground truth.” That is an overstatement relative to the active training flow.

## 33. Limitations

- BBMP fallback names are hard-coded.
- Non-Bengaluru cities receive an empty official-data adapter.
- Search snippets are volatile.
- NER and geocoding add external dependencies and ambiguity.
- The layer is hotspot-oriented rather than a complete hourly flood-event label table.
- The code assumes a configured bounding box during orchestration.

## 34. Outcome Collection

`data_pipeline/outcome_collector.py` provides:

- a placeholder `fetch_ndma_events`;
- and a functional `label_event` helper that appends manual outcomes to `retraining_queue.jsonl`.

The local backend exposes a bearer-protected `/api/admin/label_event` endpoint for this queue.

## 35. Drift Monitoring

`data_pipeline/drift_monitor.py` computes Population Stability Index values against synthetic normal samples derived from stored summary statistics.

The utility is real. The operational deployment path that invokes it automatically is not established.

---

# Part VIII: ST-GNN Model

## 36. Model Identity

The primary model is `UrbanFlowSTGNN` in `model_training/models.py`.

It combines:

- static feature projection;
- graph spatial encoding;
- dynamic feature projection;
- temporal GRU encoding;
- node-level prediction heads;
- graph-level aggregation;
- and optional heuristic physics regularization.

## 37. Spatial Block

The `SpatialBlock` supports two modes:

### 37.1 GCN Mode

- `GCNConv`
- edge weights when provided;
- `LayerNorm`;
- ELU;
- dropout;
- residual projection.

### 37.2 GATv2 Mode

- `GATv2Conv`;
- edge-attribute projection through an MLP;
- edge normalization;
- `GraphNorm`;
- ELU;
- dropout;
- residual projection.

The audited trained snapshot uses `use_gat: false`.

## 38. Hierarchical Spatial Block

`HierarchicalSpatialBlock` supports:

- macro graph encoding;
- micro graph encoding;
- macro aggregation from micro cells;
- macro-to-micro broadcast;
- and a single-graph fallback.

The audited trained snapshot uses `hierarchical: false`.

## 39. Temporal Block

`TemporalBlock` uses a GRU with:

- batch-first sequences;
- configurable hidden size;
- configurable layer count;
- dropout between GRU layers;
- and `LayerNorm` on the final hidden state.

The active training CLI defaults to:

```text
sequence length: 6
hidden dimension: 128
GRU layers: 2
```

## 40. Fusion Strategy

The model:

1. Projects static node features.
2. Applies spatial encoding.
3. Projects dynamic features.
4. Adds spatial context to each temporal step.
5. Flattens node sequences for GRU processing.
6. Produces node hidden states.
7. Applies prediction heads.

## 41. Prediction Heads

| Head | Output | Current interpretation |
| --- | --- | --- |
| Flood | `flood_prob` | Primary supported output |
| Hazard | `hazard_mm` | Experimental; not calibrated depth |
| Risk | `risk_score` | Experimental; inactive supervised loss |
| Graph | `graph_total` | Sum of node flood probabilities |

## 42. Loss Function

`UrbanFlowLoss` supports:

- focal classification loss;
- optional Huber hazard regression;
- optional risk regression;
- optional graph-total MAE;
- and heuristic mass-conservation penalty.

The active trainer constructs:

```text
w_mse = 0.0
w_risk = 0.0
w_graph = 0.05
lambda_physics = CLI argument, default 0.01
```

Hazard and risk targets are placeholder zeros, but their loss weights are disabled. Graph total is based on the actual sum of binary labels and remains active.

## 43. Physics Penalty

The mass-conservation penalty:

1. Identifies downhill edges using elevation.
2. Penalizes downstream probability spikes that exceed upstream probability by more than a margin.

This is a graph-consistency heuristic. It does not solve fluid equations or guarantee physical conservation.

## 44. Loss Audit Finding: Dynamic `pos_weight`

The trainer calculates and prints fold-specific `dynamic_pos_weight`. The loss object stores `pos_weight`. However, the active `focal_loss` implementation uses `alpha` and `gamma`, and it does not consume `pos_weight`.

Impact:

- the logged fold-specific BCE-style weight does not directly affect the active focal classification loss;
- documentation should not claim that fold-specific positive-class weighting is currently active;
- and the code should either wire `pos_weight` into the classification objective or remove misleading output.

---

# Part IX: Training System

## 45. Trainer Responsibilities

`model_training/train_gnn.py` is the largest operational module in the repository. It handles:

- data hashing;
- static graph caching;
- yearly temporal caches;
- cache validation;
- feature scaling;
- fold assembly;
- cloudburst-oriented downsampling;
- augmentation;
- training and evaluation loops;
- AMP;
- gradient accumulation;
- gradient clipping;
- CUDA OOM fallback;
- checkpointing;
- resume state;
- early stopping;
- optional curriculum;
- optional SWA;
- optional W&B;
- optional pretraining;
- optional spatial-layer freezing;
- and artifact export.

## 46. Static Graph Cache

The trainer caches:

- static node tensors;
- H3 IDs;
- feature columns;
- edge index;
- edge attributes;
- and graph hashes.

## 47. Yearly Temporal Caches

The trainer replaced fold caches with modular yearly caches. This was a major April reliability improvement.

Benefits:

- a year is built once and reused across folds;
- failed fold runs do not force complete temporal reconstruction;
- validation can check cache coverage independently;
- and long windows become tractable.

## 48. Active Dynamic Features

The audited training snapshot uses:

- `precipitation_mm`
- `soil_moisture`
- `api`
- `cn_dynamic`

## 49. Sliding Windows

`FloodWindowDataset` returns:

```text
x_window: (sequence_length, nodes, dynamic_features)
y_label:  (nodes)
```

The default lookback is six hours.

## 50. Cloudburst-Oriented Sampling

Training reduces dry-window dominance by preserving:

- every flooded timestep;
- meaningful rainfall windows;
- and a random subset of dry windows.

Validation uses `keep_dry_ratio=1.0` to preserve unbiased metrics.

The dataset also supports:

- flood-window jitter;
- rainfall scaling;
- and flood-window mixup.

## 51. Expanding-Window Validation

`expanding_window_splits` requires at least five years of training history and advances validation windows in two-year steps.

This design protects against future-to-past leakage better than random K-fold validation.

## 52. Evaluation Metrics

The trainer reports:

- validation loss;
- F1 at threshold `0.5`;
- precision;
- recall;
- AUC-PR when available;
- best informational threshold;
- and best informational threshold F1.

Important detail: early stopping is driven by honest `F1@0.5`, not the threshold-swept best F1.

## 53. Runtime Recovery

The trainer persists:

- `resume_state.json`;
- append-only runtime JSONL;
- fold and epoch checkpoints;
- interruption events;
- effective batch size;
- best F1;
- stale epochs;
- and configuration.

The signal handler records `SIGINT` and `SIGTERM` interruptions before exit.

## 54. CUDA OOM Recovery

When GPU memory is insufficient, the trainer can:

1. detect CUDA OOM;
2. halve batch size;
3. clear CUDA cache;
4. rebuild loaders;
5. retry the epoch;
6. and persist the effective batch size.

## 55. Audited Bengaluru Snapshot

The local audited snapshot records:

| Field | Value |
| --- | --- |
| City | Bengaluru |
| Source | Open-Meteo |
| H3 nodes | `15,548` |
| Sequence length | `6` |
| Hidden size | `128` |
| Batch size | `16` |
| Epoch limit | `30` |
| Device | CUDA |
| Hierarchical mode | `false` |
| GAT mode | `false` |
| Physics weight | `0.01` |

## 56. Observed Fold Metrics

| Fold | Final F1 | Best F1 |
| ---: | ---: | ---: |
| 1 | 0.7333 | 0.7376 |
| 2 | 0.6403 | 0.6652 |
| 3 | 0.7170 | 0.7526 |
| 4 | 0.4991 | 0.6663 |
| 5 | 0.4895 | 0.6910 |
| 6 | 0.8397 | 0.8423 |
| 7 | 0.7163 | 0.7387 |
| 8 | 0.5740 | 0.6989 |
| 9 | 0.8433 | 0.8463 |

The fold variance is important. Reporting only the best score would hide temporal instability.

## 57. Local Cache Integrity Finding

The local yearly-cache mirror contains approximately `24.89 GB` across `72` files. Spot checks found:

- `2004` cache: valid Torch ZIP archive.
- `2016` cache: not a valid Torch ZIP archive.
- `2025` cache: valid Torch ZIP archive.

The local `2016` mirror is corrupt or truncated and must be replaced before claiming a fully reproducible local retraining run.

---

# Part X: Evaluation And Experimentation

## 58. Standalone Evaluator

`model_training/evaluate_model.py` provides:

- checkpoint loading;
- classification metrics;
- threshold sweep;
- AUC-PR;
- AUC-ROC;
- confusion matrix values;
- optional per-hex metrics;
- and optional isotonic calibration support.

## 59. Experiment Orchestrator

`experiments/run_experiments.py` exposes:

- Open-Meteo versus IMERG source comparison;
- baseline versus GAT-style training;
- hazard-decay sensitivity;
- and extreme-rainfall analysis.

## 60. Experiment Audit Findings

### 60.1 Ablation Duplication

The “baseline” and “GCN only” commands are currently identical. This does not produce a meaningful ablation difference.

### 60.2 Feature Removal

The script describes feature ablation but does not currently remove static or dynamic feature groups.

### 60.3 Extreme Events

The extreme-event path calculates rainfall thresholds and row counts. It prints instructions for model recall but does not complete the model-prediction recall computation.

### 60.4 Source Comparison

The source-comparison path is structurally meaningful if both Open-Meteo and IMERG hazard artifacts exist. Equivalent artifact readiness must be verified before interpreting results.

---

# Part XI: Hosted Inference

## 61. Artifact Store

`hf-inference/hf_inference/app/artifact_store.py` downloads artifacts with `huggingface_hub.hf_hub_download`.

Required environment settings include:

- `HF_ARTIFACT_REPO_ID`
- optional repository type, default `dataset`
- optional revision;
- artifact token;
- cache directory;
- model prefix;
- cache prefix.

This is the current model-artifact source. Older R2 model-loading language is stale.

## 62. HF Runtime Startup

On startup:

1. The runtime status becomes `downloading_artifacts`.
2. A background task warms the default city.
3. The model bundle and static graph are downloaded.
4. The model is constructed from a snapshot.
5. Weights are loaded.
6. Status becomes `ready`.

An environment flag can skip warmup for testing.

## 63. Yearly Tensor Loading

Year payloads are loaded lazily:

1. Build the local cache path.
2. Download `{city}_dynamic_{year}.pt` if absent.
3. Load the Torch artifact on CPU.
4. Add it to the runtime cache.
5. Mark the year loaded.

## 64. Timestamp Resolution

The runtime:

1. Converts cached timestamp strings.
2. Finds the latest cached timestamp not later than the request.
3. Rejects requests earlier than the cache.
4. Rejects requests without enough lookback context.
5. Builds a six-step window.

## 65. Prediction Rows

The runtime returns:

```json
{
  "h3": "H3 cell identifier",
  "p": 0.82,
  "d": 0.31,
  "u": 0.07
}
```

| Field | Meaning | Audit interpretation |
| --- | --- | --- |
| `h3` | H3 cell | Stable identifier |
| `p` | Flood probability-like score | Primary output |
| `d` | Hazard or depth-like head | Experimental |
| `u` | MC-dropout standard deviation | Uncertainty indicator |

## 66. Multi-City Runtime Limitation

The runtime checks whether a city appears in the supported-city configuration. However, startup loads only the default city's static payload. A non-default city with no loaded static payload receives:

```text
City '<city>' is not loaded
```

The hosted runtime is therefore Bengaluru-ready, not fully five-city-ready.

## 67. Stale Runtime Comment

`load_torch_artifact` still says R2 artifacts are written by the training pipeline. The actual `ArtifactStore` uses private Hugging Face Dataset downloads. The comment should be corrected.

---

# Part XII: Cloudflare Worker And Storage

## 68. Worker Routes

| Method | Route | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Worker configuration and upstream metadata |
| `POST` | `/api/predict` | Validated, rate-limited prediction proxy |
| `POST` | `/api/maps` | Save compressed map artifact and metadata |
| `GET` | `/api/maps` | List saved-map metadata |
| `GET` | `/api/maps/:id` | Read one saved-map record |
| `GET` | `/api/maps/:id/artifact` | Read a compressed R2 artifact |

## 69. Prediction Request

The Worker expects:

```json
{
  "city": "bengaluru",
  "year": 2024,
  "target_timestamp": "2024-08-15T14:00:00Z"
}
```

Validation requires:

- non-empty city;
- integer year between `2000` and `2100`;
- and an ISO timestamp with offset.

## 70. Rate Limiting

The Worker:

1. derives a client key;
2. deletes stale rate events;
3. counts recent events;
4. rejects excess calls;
5. writes a new event into D1.

The configured default is five prediction requests per sixty seconds.

## 71. Cold Start Translation

The Worker converts:

- connection failures;
- upstream `429`;
- upstream `503`;
- upstream `504`;
- and opaque upstream `500`

into a frontend-safe `202 waking_up` response where appropriate.

## 72. Saved Maps

Saved maps use:

- D1 for metadata;
- R2 for compressed `json.gz` prediction rows;
- UUID identifiers;
- city and year prefixes;
- and artifact download routes.

## 73. D1 Schema

The migration creates:

- `saved_maps`;
- `rate_limit_events`;
- index on saved-map city and timestamp;
- index on rate-limit actor, route, and timestamp.

## 74. Worker Security Finding

Saved-map create, list, detail, and artifact routes do not enforce user authentication. The input `user_id` is optional caller-provided metadata. If maps are meant to be private, ownership and authorization are missing. If maps are public showcase snapshots, the product should say so explicitly.

## 75. Unused TTL Configuration

The Worker config loads `mapArtifactTtlSeconds`, but the save path does not apply an expiration to the R2 object. The value is currently configuration drift.

---

# Part XIII: Frontend

## 76. Tracked Frontend

The tracked React frontend uses:

- Vite;
- React;
- DeckGL;
- MapLibre;
- GSAP;
- Framer Motion;
- Recharts;
- and `h3-js`.

## 77. Frontend Flow

The tracked app:

1. presents an animated hero;
2. presents a scroll story;
3. posts prediction requests to the Worker;
4. polls through cold-start responses;
5. converts H3 rows to map points;
6. renders heatmap and scatter layers;
7. displays a city risk score;
8. supports city selection;
9. and saves map artifacts.

## 78. Historical Demonstration Date

The frontend defaults to:

```text
defaultYear: 2024
defaultBaseDate: 2024-08-15
defaultTargetHour: 14
```

The hero copy says “Real-time ST-GNN,” but the tracked interface is primarily a historical-hour demonstration surface. It should not be described as a live real-time forecast unless the runtime inputs are changed accordingly.

## 79. Presentation Proxy Finding

`deriveWeatherContext(rows)` does not read observed weather fields. It derives:

- “rain” from average model risk;
- “soil” from one minus average uncertainty;
- “curve number” from average risk.

These values are display proxies. They must not be presented as measured rainfall, measured soil saturation, or actual curve number.

## 80. Metadata Copy Finding

The UI metadata chip says:

```text
GCN + GRU · 9-hop radius
```

The audited model uses graph convolution and GRU, but the specific “9-hop radius” claim is not established by the inspected runtime path. This copy should be verified or removed.

## 81. Environment Variable Drift

The frontend configuration reads:

```text
VITE_WORKER_API_BASE
```

The legacy Docker Compose file sets:

```text
VITE_API_BASE
```

The local container stack therefore contains a frontend API-base mismatch.

## 82. Frontend Replacement Boundary

A separate frontend is being developed under `D:\aib\UrbanFlow`. This book treats that surface as a successor integration target. The stable handover boundary is:

- Worker URL;
- request schema;
- response rows;
- cold-start behavior;
- map-saving behavior;
- city readiness;
- and user-facing labeling rules.

---

# Part XIV: Legacy Backend

## 83. Purpose

The local FastAPI backend remains useful for:

- local development;
- Worker proxying;
- GeoJSON conversion;
- optional Redis caching;
- and manual outcome labeling.

## 84. Prediction Proxy

`GET /api/predict/{city_name}`:

1. validates city key;
2. checks Redis cache;
3. calls the Worker;
4. translates `202 waking_up`;
5. converts compact rows into GeoJSON polygons;
6. caches by city and UTC hour.

## 85. Redis Behavior

Redis is optional. Failure to connect produces a warning and disables caching gracefully.

## 86. Local Model Service

`backend/app/services/inference.py` contains a local model-loading service with:

- local weight resolution;
- optional S3 pull;
- optional calibrator;
- MC dropout;
- and optional Integrated Gradients.

The active backend route no longer uses this class for the primary prediction path. It is retained legacy capability.

---

# Part XV: HPC Monitoring

## 87. Monitor API

`hpc-monitor-api/api.py` exposes:

| Route | Purpose |
| --- | --- |
| `/health` | Basic service health |
| `/metrics` | Current normalized metrics |
| `/metrics/stream` | SSE updates |
| `/artifact` | Guarded experiment-artifact access |

## 88. Authentication

The monitor accepts:

- bearer token;
- or query token.

Query tokens make SSE and artifact links convenient but may leak through browser history, logs, or copied URLs.

## 89. Artifact Path Guard

Artifact access rejects:

- absolute paths;
- `..` traversal;
- and paths that escape the experiment directory after resolution.

It can optionally fetch a missing artifact through `rclone`.

## 90. Mobile App

The Expo client presents:

- metrics;
- progress;
- events;
- epoch history;
- F1 and loss charts;
- connectivity state;
- and live timeline information.

The history records an SDK compatibility cleanup and a clean Expo Doctor check. APK generation remained blocked by environment credentials and tooling rather than an identified code defect.

---

# Part XVI: Security Model

## 91. Trust Boundaries

| Boundary | Protection |
| --- | --- |
| Browser to Worker | Validation, CORS, prediction rate limiting |
| Worker to HF runtime | Private bearer token |
| HF runtime to private Dataset | HF artifact token |
| Operator to monitor API | Monitor token |
| Local admin feedback route | Admin or monitor token |

## 92. Security Risks

| ID | Risk | Severity | Action |
| --- | --- | --- | --- |
| SEC-01 | Saved-map routes have no ownership checks | Medium | Decide whether maps are public; add auth if private |
| SEC-02 | Monitor query token can leak through URLs | Medium | Prefer bearer headers and rotate tokens |
| SEC-03 | Tracked secret-reference files may accumulate credentials | High | Audit and redact immediately; rotate exposed values |
| SEC-04 | Worker health exposes upstream URL | Low | Reduce production diagnostics if unnecessary |
| SEC-05 | Shared HF tokens may exceed least privilege | Medium | Scope and rotate tokens |
| SEC-06 | Local label queue trusts authenticated manual input without secondary validation | Low | Add provenance and review workflow |

This audit does not reproduce or disclose credential values.

---

# Part XVII: Technical Debt Register

## 93. High-Priority Technical Debt

| ID | Finding | Impact | Recommended correction |
| --- | --- | --- | --- |
| TD-01 | Local `2016` yearly tensor mirror is invalid | Reproducibility risk | Rebuild or remirror, then validate all years |
| TD-02 | Hosted runtime loads default city only | UI and API overstate city readiness | Add per-city load path or restrict city list |
| TD-03 | Weak labels are sometimes described as ground truth | Scientific overclaim risk | Use explicit weak-supervision language |
| TD-04 | Hazard-depth-like output is not calibrated | User interpretation risk | Hide, relabel, or train against valid depth labels |
| TD-05 | Dynamic `pos_weight` is calculated but unused in focal loss | Misleading training diagnostics | Wire it into objective or remove the setting |
| TD-06 | Config and docs still describe R2 model retrieval | Deployment confusion | Replace with HF Dataset model-artifact flow |

## 94. Medium-Priority Technical Debt

| ID | Finding | Impact | Recommended correction |
| --- | --- | --- | --- |
| TD-07 | `model_params.yaml` drifts from active trainer | Reproducibility confusion | Make config authoritative or remove it |
| TD-08 | `mapArtifactTtlSeconds` is unused | Configuration drift | Apply TTL lifecycle policy or remove |
| TD-09 | Docker frontend variable does not match Vite reader | Local stack misconfiguration | Use `VITE_WORKER_API_BASE` |
| TD-10 | Empirical adapter top comment overstates training integration | Documentation drift | Reword and connect to evaluation explicitly |
| TD-11 | Advanced feature mapper has duplicate function definition | Maintainability risk | Remove superseded implementation |
| TD-12 | Weather fetcher duplicates imports and accumulates worker frames | Code quality and memory risk | Clean imports and stream worker writes |
| TD-13 | Compiler still requires bbox even after extractor fallback | Multi-city brittleness | Share bbox resolution helper |
| TD-14 | “9-hop radius” UI copy is unverified | Product-truthfulness risk | Verify or remove |
| TD-15 | “Real-time” UI copy uses historical demo date | Product-truthfulness risk | Label historical mode or wire live inputs |
| TD-16 | Weather cards are derived proxies | User interpretation risk | Label as proxies or use actual weather values |

## 95. Lower-Priority Technical Debt

| ID | Finding | Impact | Recommended correction |
| --- | --- | --- | --- |
| TD-17 | Frontend build has large chunks | Performance | Split mapping dependencies |
| TD-18 | Frontend README remains generic | Handover quality | Replace with integration guide |
| TD-19 | `main` and `newarch` diverge | Release clarity | Reconcile branches and tag release |
| TD-20 | No formal Git tags | Release traceability | Add versioned releases |
| TD-21 | Bibliographic claims from discussions are not fully verified | Submission quality | Verify references before final academic submission |

---

# Part XVIII: Historical Reconstruction

## 96. Historical Method

The history is reconstructed from:

- `235` Git commits;
- branch metadata;
- `PROJECT_LOG.md`;
- the supplied Gemini export;
- source code;
- migrations;
- configuration;
- and local artifacts.

The project diary is useful but not always current. The Git record is timestamped. The codebase establishes current behavior.

## 97. Historical Phase 1: Multi-City Foundation And H3 Graph

### 97.1 February 19, 2026

| Timestamp | Commit | Event |
| --- | --- | --- |
| `2026-02-19T23:38:52+05:30` | `fa3a3ce` | Config-driven multi-city architecture |
| `2026-02-19T23:56:24+05:30` | `14d015f` | H3 hexagon generator |

This established the central architectural decision: city-specific values should move into configuration, and the spatial domain should become an H3 lattice.

### 97.2 February 20, 2026

| Timestamp | Commit | Event |
| --- | --- | --- |
| `2026-02-20T00:10:20+05:30` | `6b857b8` | H3 v4 API compatibility |
| `2026-02-20T00:42:35+05:30` | `b1f8000` | Bounding-box and spatial masking |
| `2026-02-20T13:19:07+05:30` | `7f9b603` | DVC and validation suite |

This phase added practical reliability: H3 version compatibility, bounded simulation domains, core masks, artifact versioning, and graph validation.

## 98. Historical Phase 2: Cloud-Hybrid ETL

### 98.1 February 21, 2026

| Timestamp | Commit | Event |
| --- | --- | --- |
| `2026-02-21T22:35:08+05:30` | `581125b` | Cloud-hybrid pipeline with config utilities |
| `2026-02-21T23:06:22+05:30` | `4f01bfe` | Master Colab orchestrator and idempotent caching |
| `2026-02-21T23:46:44+05:30` | `a3e183e` | Hourly spatial weather over H3 cells |

The pipeline moved from a local-only concept into a cloud-hybrid execution model: GitHub for code, Colab for compute, and Drive-oriented persistence.

### 98.2 February 22-23, 2026

| Timestamp | Commit | Event |
| --- | --- | --- |
| `2026-02-22T22:14:50+05:30` | `f3c0792` | Flushed progress output for Colab |
| `2026-02-22T22:18:45+05:30` | `4a9f5fa` | Subprocess-friendly Colab detection |
| `2026-02-23T01:33:54+05:30` | `aa6182b` | OSMnx 2.0 bounding-box order correction |
| `2026-02-23T02:32:32+05:30` | `3c254cd` | Weather API progress heartbeat |
| `2026-02-23T03:30:20+05:30` | `b17819a` | Open-Meteo rate-limit hibernation and resume |
| `2026-02-23T09:52:27+05:30` | `5928ee8` | Relational Parquet refactor for OOM avoidance |
| `2026-02-23T13:12:15+05:30` | `10c4650` | Distributed high-resolution scraper |

The important story is operational learning. Colab buffering, external API limits, OSMnx coordinate changes, and exploding row counts forced the weather system toward resumable and relational design.

## 99. Historical Phase 3: Map-Reduce Weather And Rich Static Features

### 99.1 February 25, 2026

| Timestamp | Commit | Event |
| --- | --- | --- |
| `2026-02-25T12:12:41+05:30` | `666f67d` | Move hex mapping into standalone linker |
| `2026-02-25T12:36:00+05:30` | `8645fce` | Add distributed compiler |
| `2026-02-25T13:58:03+05:30` | `c8c6270` | Use map-reduce compilation |
| `2026-02-25T14:04:10+05:30` | `93a142d` | Replace heavy merge with vectorized ID mapping |
| `2026-02-25T14:47:46+05:30` | `6cf4b29` | Reconstruct worker coordinates procedurally |

The extraction flow became a true staged pipeline:

```text
distributed shards -> compiler -> spatial linker -> relational weather tables
```

### 99.2 March 4-6, 2026

| Timestamp | Commit | Event |
| --- | --- | --- |
| `2026-03-04T12:30:44+05:30` | `5187b3a` | PyArrow streaming for 280M+ rows |
| `2026-03-04T13:07:54+05:30` | `8c31478` | SoilGrids, Sentinel-2, WorldPop, and OSM enrichment |
| `2026-03-04T13:22:55+05:30` | `6f9cb6a` | Soil checkpoint cache |
| `2026-03-04T16:05:57+05:30` | `17a789c` | Open-source empirical validation adapter |
| `2026-03-05T02:02:02+05:30` | `e85b867` | CRS reprojection repair |
| `2026-03-05T03:45:20+05:30` | `e2fa493` | Sentinel scene mosaicing |
| `2026-03-06T17:06:40+05:30` | `7741559` | Population corruption recovery |

This phase expanded UrbanFlow beyond rainfall and elevation. It also demonstrates the codebase's recurring style: field failures became explicit cache, recovery, or streaming logic.

## 100. Historical Phase 4: Hazard Labels And ST-GNN

### 100.1 March 12, 2026

| Timestamp | Commit | Event |
| --- | --- | --- |
| `2026-03-12T00:47:41+05:30` | `9da0ba8` | PathGuard and environment checker |
| `2026-03-12T00:47:53+05:30` | `5aebc2c` | SCS-CN hazard engine |
| `2026-03-12T00:48:05+05:30` | `dff5315` | GCN/GATv2 plus GRU model |
| `2026-03-12T00:48:26+05:30` | `ec0ac6b` | Expanding-window CV trainer |
| `2026-03-12T00:48:40+05:30` | `6d57ae2` | Experiment suite |
| `2026-03-12T01:05:05+05:30` | `93168f0` | IMERG Earth Engine fetcher |

This is the central ML milestone. The repository moved from data engineering into a trainable graph-temporal research system.

## 101. Historical Phase 5: IMERG And Hazard Reliability

### 101.1 March 16-19, 2026

| Timestamp | Commit | Event |
| --- | --- | --- |
| `2026-03-16T14:00:09+05:30` | `2b13e34` | Reliability and model enhancements |
| `2026-03-16T14:09:55+05:30` | `05b0d12` | GEE subprocess-auth fix |
| `2026-03-18T13:08:49+05:30` | `b261eab` | GEE project-ID forwarding |
| `2026-03-18T14:16:43+05:30` | `85e16f0` | Temporal and spatial IMERG batching |
| `2026-03-18T14:28:36+05:30` | `43f56a2` | IMERG V07 and CRS repair |
| `2026-03-18T21:42:24+05:30` | `81d4272` | IMERG and hazard OOM repair |
| `2026-03-18T23:31:09+05:30` | `57f7b86` | Sub-daily chunk caching |
| `2026-03-19T00:09:37+05:30` | `f4772d3` | Weekly parallel batches |
| `2026-03-19T01:05:43+05:30` | `f379e92` | Server-side hourly aggregation |

This phase continued the memory-safety theme and made the secondary satellite path more practical.

## 102. Historical Phase 6: HPC Training Stabilization

### 102.1 March 21-22, 2026

The March 22 cluster is the densest operational period in the Git record. It includes:

- Mumbai configuration;
- notebook parameterization;
- hazard year parallelism;
- hazard streaming;
- persistent venv;
- Jupyter kernel registration;
- Python 3.9 compatibility;
- glibc-aware PyG setup;
- resource monitoring;
- rclone verification;
- dirty-worktree protection;
- staging fixes;
- graph-loader fixes;
- memory-efficient tensor building;
- GCN edge handling;
- plaintext logging;
- checkpoints;
- true batching;
- CUDA OOM backoff;
- repo-local staging;
- dashboard visualization;
- and early stopping.

Representative commits:

| Timestamp | Commit | Event |
| --- | --- | --- |
| `2026-03-21T21:51:52+05:30` | `b069f13` | Mumbai bbox |
| `2026-03-22T03:30:43+05:30` | `09b2cc8` | Streaming hazard labels |
| `2026-03-22T16:21:57+05:30` | `c4c2302` | Persistent training venv |
| `2026-03-22T17:25:31+05:30` | `180c50b` | Heartbeats and resource monitor |
| `2026-03-22T18:16:46+05:30` | `5cf8c2e` | H3-ID graph edge support |
| `2026-03-22T18:33:25+05:30` | `080030c` | Lower tensor-build memory |
| `2026-03-22T18:41:16+05:30` | `a07116c` | Correct GCN edge forwarding |
| `2026-03-22T19:25:19+05:30` | `428d53c` | Resumable checkpoints |
| `2026-03-22T20:07:54+05:30` | `9b50574` | True batched windows |
| `2026-03-22T20:15:56+05:30` | `b20b8bc` | CUDA OOM backoff |
| `2026-03-22T22:59:43+05:30` | `e9f0d2b` | F1 early stopping |

### 102.2 March 23-25, 2026

| Timestamp | Commit | Event |
| --- | --- | --- |
| `2026-03-23T13:18:28+05:30` | `ef991b7` | Dry-window downsampling and weighting |
| `2026-03-23T14:10:46+05:30` | `5cb4879` | Cloudburst logic |
| `2026-03-23T16:43:26+05:30` | `60e2503` | PyDeck H3 flood map |
| `2026-03-24T15:53:35+05:30` | `6267fee` | Resume and H3 map improvement |
| `2026-03-24T17:34:02+05:30` | `c87cd8e` | Monitoring API |
| `2026-03-24T20:41:48+05:30` | `eccd3c9` | Training failure repair |
| `2026-03-25T21:07:44+05:30` | `5948cb7` | Training and evaluation update |

This phase turned long training from a fragile notebook action into a recoverable operational workflow.

## 103. Historical Phase 7: Broader Architecture Refactor

### 103.1 April 1, 2026

The April 1 refactor landed a sequence of subsystem commits:

| Timestamp | Commit | Event |
| --- | --- | --- |
| `2026-04-01T20:40:28+05:30` | `c751f0f` | Hydrologic feature helpers |
| `2026-04-01T20:40:35+05:30` | `dec9cef` | Dual-resolution graph builder |
| `2026-04-01T20:40:38+05:30` | `a45201f` | Feature-drift utility |
| `2026-04-01T20:40:41+05:30` | `b4c7e87` | Outcome collection scaffold |
| `2026-04-01T20:40:43+05:30` | `53ac655` | Model block and loss upgrades |
| `2026-04-01T20:40:46+05:30` | `ec13056` | Training cache, validation, curriculum, and audit hooks |
| `2026-04-01T20:40:48+05:30` | `ded696f` | Calibration-aware evaluation |
| `2026-04-01T20:40:54+05:30` | `e86d8b2` | Config-backed backend path |
| `2026-04-01T20:40:56+05:30` | `e81281a` | Model loading and calibrated inference |
| `2026-04-01T20:40:59+05:30` | `2cf9a4c` | Optional Redis cache |
| `2026-04-01T20:41:04+05:30` | `b60d37e` | Monitor auth and SSE |
| `2026-04-01T20:41:33+05:30` | `3c5f451` | Local Docker Compose |

## 104. Historical Phase 8: Yearly Caches And Validation

### 104.1 April 3-8, 2026

| Timestamp | Commit | Event |
| --- | --- | --- |
| `2026-04-03T01:51:39+05:30` | `d1c277b` | Validation notebook |
| `2026-04-03T17:09:00+05:30` | `14b71da` | Replace fold caches with yearly caches |
| `2026-04-03T20:09:52+05:30` | `9668926` | Network-filesystem cache hardening |
| `2026-04-03T21:22:08+05:30` | `e6f0199` | Feature-level diagnostics |
| `2026-04-03T21:43:03+05:30` | `7fa4d05` | Runoff cache stabilization |
| `2026-04-03T22:07:39+05:30` | `0a3e6f4` | Cache rebuild consolidation and disk cleanup |
| `2026-04-04T16:35:15+05:30` | `496b701` | Cap runoff before log scaling |
| `2026-04-05T17:49:24+05:30` | `4c12e94` | Remove cached runoff depth dynamic feature |
| `2026-04-07T16:57:56+05:30` | `6b83d34` | Label dtype fix |
| `2026-04-08T11:14:24+05:30` | `af827c7` | README update |

This phase reduced repeated work and added a validation-first approach around expensive tensor artifacts.

## 105. Historical Phase 9: Edge Platform

### 105.1 April 11, 2026

| Timestamp | Commit | Event |
| --- | --- | --- |
| `2026-04-11T15:24:04+05:30` | `146afa7` | Cloudflare edge and HF inference scaffold |
| `2026-04-11T16:49:06+05:30` | `9bcfb11` | Edge deployment runbook |
| `2026-04-11T18:20:51+05:30` | `2f2f391` | Central web-platform config |
| `2026-04-11T18:51:31+05:30` | `4c7f055` | Worker contract tests |
| `2026-04-11T19:03:29+05:30` | `78d3798` | HF startup and tests |

### 105.2 April 15, 2026

| Timestamp | Commit | Event |
| --- | --- | --- |
| `2026-04-15T01:22:06+05:30` | `e9a0414` | Switch runtime artifacts to HF Dataset |
| `2026-04-15T01:22:14+05:30` | `486eb53` | Worker resiliency and dynamic CORS |
| `2026-04-15T01:22:19+05:30` | `ed71485` | Backend Worker proxy |
| `2026-04-15T01:22:31+05:30` | `3a2e4d1` | MapLibre frontend and cinematic heatmaps |
| `2026-04-15T01:23:03+05:30` | `d15ecb6` | Edge deployment runbooks and secret checklists |

This pivot established the hosted architecture audited today:

```text
Frontend -> Cloudflare Worker -> private HF FastAPI -> private HF Dataset
```

D1 stores metadata and rate-limit events. R2 stores optional saved-map snapshots.

## 106. Historical Phase 10: Missing-BBox Recovery

| Timestamp | Commit | Event |
| --- | --- | --- |
| `2026-05-06T14:47:52+05:30` | `b5807b0` | Infer weather-extraction bbox from hex grid when config bbox is missing |

This is the audited HEAD commit.

---

# Part XIX: Discussion-To-Code Reconciliation

## 107. H3 Versus Wards

The discussions considered ward-level and hydrologic-unit alternatives. The code implements H3 resolution-9 cells. This is a realized design choice.

## 108. SCS-CN Feature Versus Label

The discussions correctly identified the scientific risk of using SCS-CN as a label. The current code still uses SCS-CN-derived residual-water weak labels as the primary training target. Empirical labels remain an evaluation adjunct.

## 109. Rich Drainage Graph

Discussions and older diary entries describe infrastructure shortcut edges. The active training graph is primarily a downhill topography graph. Infrastructure data enriches the system, but a complete drainage topology is not the audited active graph.

## 110. Full Physics

The discussions use ambitious physics language. Current code contains:

- SCS-CN runoff;
- residual-water decay;
- local downhill graph edges;
- and a probability consistency penalty.

This is physics-inspired modeling, not full hydraulic simulation.

## 111. Multi-City

The discussions propose city transfer. The configuration declares multiple cities. The current evidence supports Bengaluru strongly and Mumbai partially. The HF runtime does not load every configured city.

## 112. R2 Versus HF Dataset

Earlier hosted-serving notes use R2 for model artifacts. The April 15 implementation moved model artifacts to a private HF Dataset. R2 remains optional for saved map snapshots.

## 113. Sensors And Alerts

Sensor feeds and messaging alerts are aspirational. They do not exist in the audited implementation.

## 114. Hyperparameter Optimization

Optuna, Ray Tune, and population-based tuning appear in discussion. They are not implemented in the repository.

---

# Part XX: Operations

## 115. Environment Rule

Use project-local environments:

- Python dependencies in `.venv` or the documented repo-local server venv.
- npm dependencies through project-local `node_modules`.
- no global Python or npm package installs.

## 116. Core Verification Commands

### 116.1 Worker

```powershell
Set-Location .\cloudflare-worker
npm.cmd test
```

### 116.2 Frontend

```powershell
Set-Location .\frontend
npm.cmd run build
```

### 116.3 Python

```powershell
.\.venv\Scripts\Activate.ps1
python -m pytest
```

## 117. Pipeline Order

1. Generate H3 grid.
2. Download DEM.
3. Build surface edges.
4. Map urban features.
5. Map advanced features.
6. Run distributed Open-Meteo extraction.
7. Compile worker shards.
8. Link weather nodes to hexes.
9. Generate hydrology weak labels.
10. Build yearly tensor caches.
11. Run training.
12. Run evaluation.
13. Publish validated artifacts.

## 118. Deployment Order

1. Validate model and yearly artifacts.
2. Upload private HF Dataset artifacts.
3. Configure HF runtime secrets.
4. Verify HF health and one authenticated prediction.
5. Apply D1 migration.
6. Configure Worker secrets and optional R2 binding.
7. Run Worker contract tests.
8. Deploy Worker.
9. Point frontend to Worker base URL.
10. Verify one end-to-end browser path.

## 119. Cache Repair Procedure

1. Identify canonical hosted copy.
2. Compare size and hash.
3. Replace invalid local `2016` mirror.
4. Load each yearly Torch artifact with project-local PyTorch.
5. Record hashes.
6. Re-run a smoke fold.

---

# Part XXI: Roadmap

## 120. Immediate Stabilization

1. Repair the `2016` cache.
2. Restore a functional project-local `.venv`.
3. Run full Python tests.
4. Resolve `pos_weight` objective drift.
5. Restrict UI cities to ready artifacts.
6. Correct stale R2 text.
7. Remove or label display proxies.
8. Fix Docker frontend environment variable.

## 121. Empirical Evaluation

1. Build durable observed-event records.
2. Preserve provenance.
3. Separate training weak labels from evaluation labels.
4. Report hotspot precision, recall, calibration, and fold variance.
5. Validate bibliography.

## 122. Multi-City Gates

For every advertised city:

1. Complete configuration.
2. Build graph artifacts.
3. Build weather tables.
4. Build yearly caches.
5. Train or validate model strategy.
6. Add hosted runtime loading.
7. Run one smoke inference.
8. Publish limitations.

## 123. Productization

1. Decide saved-map privacy.
2. Add user ownership if needed.
3. Add live weather inputs.
4. Add sensor adapters.
5. Add alert channels.
6. Add incident logging.
7. Add load and security testing.

---

# Part XXII: Verification Record

## 124. Checks Performed During Audit

| Check | Result |
| --- | --- |
| Core Python package syntax compilation | Passed |
| Cloudflare Worker test suite | Passed: `8/8` |
| Frontend production build | Passed with chunk-size warnings |
| Git whitespace check | Passed; line-ending warnings only |
| Yearly cache spot-check | Found invalid local `2016` mirror |
| Full Python tests | Not run: repo `.venv` executable inaccessible and bundled runtime lacks project packages |
| Live Cloudflare smoke path | Not run |
| Live HF smoke path | Not run |
| Successor frontend live inspection | Not run in this repository audit |

## 125. Audit Constraints

- The live hosted deployment was not queried.
- The repository worktree already contained user changes.
- Secret-reference documents were treated as sensitive and not reproduced.
- The separate successor frontend was recorded as a handover boundary rather than audited as current repository code.
- LibreOffice was not available for DOCX rendering during the first handover build.

---

# Part XXIII: Appendix Guide

## 126. Evidence Appendices To Include In The PDF

The complete PDF should include the following appendices after this authored volume:

1. The complete source-controlled UrbanFlow documentation set.
2. The complete `PROJECT_LOG.md` developer diary.
3. The exact timestamped Git commit ledger for all `235` commits.
4. Branch and working-tree metadata.
5. The tracked-file inventory.
6. Current configuration snapshots.
7. The D1 migration.
8. Current line-numbered source listings for relevant text files.
9. Test files and verification records.
10. The supplied `398`-page Gemini export as the original discussion record.

Credential-reference files must appear as metadata-only entries unless they are manually redacted first.

## 127. Final Truthfulness Rule

When this project is presented, separate:

- **what the code does now**;
- **what the local artifacts prove**;
- **what Git history records**;
- **what the Gemini discussion proposed**;
- and **what the roadmap still intends to build**.

UrbanFlow is strongest when those categories remain visible.

