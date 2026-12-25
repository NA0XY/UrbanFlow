# UrbanFlow Data And Model Architecture

## 1. Spatial Representation

UrbanFlow models a city as H3 resolution-9 cells rather than wards. This is a practical compromise between coarse administrative units and computationally expensive hydrologic micro-units.

The grid generator in `data_pipeline/generate_hex_grid.py`:

- reads city configuration;
- derives cells from a configured bounding box or source boundary;
- computes geometry and centroid fields;
- and marks `is_core` cells using a buffered city boundary.

For the audited Bengaluru artifacts, the graph contains `15,548` cells.

## 2. Static Feature Pipeline

Static feature processing is implemented across:

- `data_pipeline/download_dem.py`
- `data_pipeline/map_urban_features.py`
- `data_pipeline/map_advanced_features.py`
- `data_pipeline/build_surface_edges.py`
- `data_pipeline/validate_graph_physics.py`

### 2.1 Feature Families

| Feature family | Examples | Purpose |
| --- | --- | --- |
| Terrain | elevation, slope proxy, sink behavior, TWI-related fields | Approximate runoff movement and accumulation |
| Soil | SoilGrids-derived texture, hydrologic soil group | Parameterize infiltration behavior |
| Surface | Sentinel-2 NDVI and NDBI, imperviousness-related fields | Represent vegetation and built-up surfaces |
| Population | WorldPop-derived density | Add exposure context |
| Infrastructure | OSM-derived critical infrastructure and urban indicators | Add vulnerability and context |

### 2.2 Surface Graph

`data_pipeline/build_surface_edges.py` connects neighboring cells when the source elevation is greater than the target elevation. The primary saved graph is therefore a downhill surface-topography graph.

Important limitation: the active graph should not be described as a complete storm-drain or underground-pipe network. Infrastructure features may enrich nodes, and hierarchical support exists in code, but the audited saved training graph is based primarily on surface elevation.

## 3. Dynamic Weather Pipeline

### 3.1 Open-Meteo Baseline

The active training source is Open-Meteo ERA5-Land. The distributed workflow was introduced to manage long extraction windows and recover from interruptions.

Key modules:

- `data_pipeline/fetch_hourly_weather_distributed.py`
- `data_pipeline/compile_distributed_weather.py`
- `data_pipeline/link_weather_to_hexagons.py`

The local yearly cache mirror covers `2003-2025`. Full years are roughly one gigabyte each after serialization.

### 3.2 IMERG Secondary Path

`data_pipeline/fetch_imerg_weather.py` provides a NASA IMERG V07 path. It is useful for source comparison and future validation, but the audited model snapshot uses Open-Meteo.

### 3.3 Active Dynamic Features

The audited trained snapshot uses:

- `precipitation_mm`
- `soil_moisture`
- `api`
- `cn_dynamic`

`api` represents antecedent precipitation influence. `cn_dynamic` allows runoff behavior to react to changing moisture conditions.

## 4. Weak-Label Hazard Engine

`data_pipeline/hazard_engine.py` implements hydrology-inspired weak supervision:

1. Compute dynamic retention parameters.
2. Compute SCS Curve Number runoff.
3. Propagate residual water with a decay factor.
4. Derive binary flood labels from a global high-percentile residual threshold.

The implementation provides a defensible prototype target when municipal event labels are sparse. It does not establish empirical ground truth.

### 4.1 Correct Terminology

Use:

- hydrology-inspired weak label;
- SCS-CN runoff proxy;
- residual-water risk proxy;
- physics-informed heuristic.

Avoid:

- measured flood depth;
- fully conserved hydraulic simulation;
- verified municipal flood label;
- hydrodynamic digital twin.

## 5. Empirical Validation

`data_pipeline/build_empirical_validation.py` adds an empirical-validation adapter using:

- vulnerable-location fallbacks for Bengaluru;
- search-result snippets;
- named-entity recognition;
- and geocoding.

This is **partially implemented**. The adapter is useful as an evaluation adjunct, but it does not replace synthetic weak labels in the active training flow. The current fallback is Bengaluru-specific.

`data_pipeline/outcome_collector.py` remains scaffolded: the NDMA event fetch currently returns an empty result.

## 6. Model Architecture

The main model is `UrbanFlowSTGNN` in `model_training/models.py`.

### 6.1 Spatial Processing

The implementation includes:

- graph convolution support;
- optional GATv2 attention;
- optional hierarchical spatial support;
- edge forwarding;
- residual handling;
- and dropout.

The audited snapshot uses standard graph convolution rather than GAT:

```text
use_gat: false
hierarchical: false
```

### 6.2 Temporal Processing

The temporal block uses a GRU over per-cell sequences. The audited snapshot uses:

```text
sequence length: 6
hidden dimension: 128
```

### 6.3 Prediction Heads

The model exposes:

- flood classification;
- risk-like prediction;
- hazard or depth-like prediction;
- and MC-dropout uncertainty at inference time.

The classification path is the strongest supported output. Hazard-depth-like interpretation remains experimental because the corresponding loss contribution is not strongly active in the audited training configuration.

### 6.4 Losses

The code supports:

- focal classification loss;
- optional MSE-like regression terms;
- optional graph-related loss;
- and a heuristic mass-conservation penalty.

The active training configuration in `model_training/train_gnn.py` uses classification as the dominant supervised signal, with a small physics regularizer:

```text
lambda_physics: 0.01
w_mse: 0
w_risk: 0
w_graph: 0.05
```

The physics term is useful regularization. It is not a complete hydraulic conservation solver.

## 7. Training Workflow

### 7.1 Artifact-Driven Training

Training consumes:

- static graph artifacts;
- mapped static features;
- yearly dynamic tensors;
- model configuration;
- and fold metadata.

The yearly cache system reduces repeated preprocessing cost and supports checkpoint recovery.

### 7.2 Temporal Cross-Validation

The active workflow uses expanding-window temporal validation. Available local metrics show nine folds:

| Fold | Validation period | Final F1 | Best F1 |
| --- | --- | ---: | ---: |
| 1 | 2008-2009 | 0.7333 | 0.7376 |
| 2 | Subsequent window | 0.6403 | 0.6652 |
| 3 | Subsequent window | 0.7170 | 0.7526 |
| 4 | Subsequent window | 0.4991 | 0.6663 |
| 5 | Subsequent window | 0.4895 | 0.6910 |
| 6 | Subsequent window | 0.8397 | 0.8423 |
| 7 | Subsequent window | 0.7163 | 0.7387 |
| 8 | Subsequent window | 0.5740 | 0.6989 |
| 9 | Subsequent window | 0.8433 | 0.8463 |

The fold variance is itself an important research result. Evaluation should explain temporal instability rather than report only the highest score.

### 7.3 Reproducibility Warning

The local `2016` tensor-cache mirror is corrupt or truncated. Adjacent checked yearly files are valid Torch ZIP archives; the `2016` file is not. Any local reproduction run that depends on this mirror should rebuild or replace it and verify the complete yearly manifest.

## 8. Evaluation Surface

`experiments/run_experiments.py` provides orchestration for:

- source comparison;
- ablation;
- sensitivity;
- and extreme-event evaluation.

Current limitations:

- some ablation commands are effectively duplicates;
- feature-group removal is incomplete;
- extreme-rain counts are available, but prediction recall analysis is incomplete;
- leave-one-city-out validation is not established because equivalent city artifacts are not yet ready.

## 9. Research Interpretation

The current model is a strong final-year-project prototype because it integrates data engineering, spatial modeling, temporal learning, weak supervision, and deployable inference. Its scientific narrative should remain precise:

- the model predicts proxy flood risk at H3 level;
- Bengaluru is the evidenced city;
- the hydrology engine supplies weak labels;
- empirical validation remains a continuation area;
- and the architecture is designed for expansion, not proof that expansion is complete.

