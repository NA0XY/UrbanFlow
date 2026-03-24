# UrbanFlow

UrbanFlow is a geospatial urban flood analytics system built around a spatio-temporal graph neural network (ST-GNN).

It combines:

- H3 hex-grid based city modeling
- terrain-driven surface-flow graphs
- static urban and environmental features
- hourly weather inputs
- flood-label generation through the hazard engine
- temporal cross-validated GNN training
- HPC/mobile monitoring through a FastAPI + Expo stack

## Start Here

If you want the full project explanation, read:

- [Project Guide](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/docs/PROJECT_GUIDE.md)
- [Project Log](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/PROJECT_LOG.md)

## Main Components

### Data Pipeline

Located in [data_pipeline](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/data_pipeline).

This stage builds the city graph, static features, weather features, and hazard labels.

Key scripts:

- [generate_hex_grid.py](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/data_pipeline/generate_hex_grid.py)
- [build_surface_edges.py](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/data_pipeline/build_surface_edges.py)
- [map_advanced_features.py](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/data_pipeline/map_advanced_features.py)
- [hazard_engine.py](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/data_pipeline/hazard_engine.py)

### Model Training

Located in [model_training](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/model_training).

Key files:

- [train_gnn.py](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/model_training/train_gnn.py)
- [models.py](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/model_training/models.py)

Current training characteristics:

- expanding-window temporal cross-validation
- resume support through `resume_state.json`
- runtime event logging through `training_runtime_log.jsonl`
- AMP-enabled training with runtime safety fixes
- early stopping driven by `f1_at_0_5`

### Training Visualizations

Located in [utils/training_viz.py](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/utils/training_viz.py).

Outputs include:

- spatial prediction PNGs
- interactive H3 map HTML when dependencies are available
- dashboard summaries

### HPC Monitor

Backend:

- [hpc-monitor-api/api.py](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/hpc-monitor-api/api.py)

Android app:

- [hpc-monitor-app/App.js](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/hpc-monitor-app/App.js)

The monitor reads training runtime files and shows:

- epoch and batch progress
- train/validation loss
- F1 metrics
- runtime and cluster status
- event history and epoch history

## Quick Commands

Train:

```bash
python model_training/train_gnn.py --city bengaluru --source openmeteo --exp_name fast_run
```

Fresh run without resume:

```bash
python model_training/train_gnn.py --city bengaluru --source openmeteo --exp_name fast_run --no_resume
```

Disable AMP for debugging:

```bash
python model_training/train_gnn.py --city bengaluru --source openmeteo --no_amp
```

Run the monitor API:

```bash
python hpc-monitor-api/api.py --file /path/to/resume_state.json --port 8010
```

## Notebooks / Orchestration

- [UrbanFlow_Extraction_Colab.ipynb](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/UrbanFlow_Extraction_Colab.ipynb)
- [UrbanFlow_Training_Server.ipynb](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/UrbanFlow_Training_Server.ipynb)
- [UrbanFlow_Training_Server.py](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/UrbanFlow_Training_Server.py)

## Important Note

The most accurate operational documentation now lives in [docs/PROJECT_GUIDE.md](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/docs/PROJECT_GUIDE.md). The project has evolved substantially beyond the original README structure.
