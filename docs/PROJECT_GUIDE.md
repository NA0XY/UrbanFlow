# UrbanFlow Project Guide

## What This Project Is

UrbanFlow is a geospatial flood prediction system built around a spatio-temporal graph neural network (ST-GNN).

At a high level it does this:

1. Build an H3 hex grid over a city.
2. Attach static features to each hexagon.
3. Attach hourly weather features to each hexagon.
4. Build a directed graph that approximates how water can move across terrain.
5. Generate flood labels with the hazard engine.
6. Train a GNN that predicts flood probability for each hex at each hour.
7. Export checkpoints, metrics, visualizations, and runtime logs.
8. Monitor the run from the mobile app through the FastAPI monitor.

The project is currently centered on Bengaluru, but the pipeline is organized so other cities can be added through config and data preparation.

## Repository Layout

Core folders:

- [configs](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/configs)
- [data_pipeline](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/data_pipeline)
- [model_training](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/model_training)
- [utils](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/utils)
- [backend](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/backend)
- [frontend](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/frontend)
- [cloudflare-worker](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/cloudflare-worker)
- [hf-inference](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/hf-inference)
- [hpc-monitor-api](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/hpc-monitor-api)
- [hpc-monitor-app](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/hpc-monitor-app)

Important top-level notebooks/scripts:

- [UrbanFlow_Extraction_Colab.ipynb](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/UrbanFlow_Extraction_Colab.ipynb)
- [UrbanFlow_Training_Server.ipynb](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/UrbanFlow_Training_Server.ipynb)
- [UrbanFlow_Training_Server.py](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/UrbanFlow_Training_Server.py)
- [UrbanFlow_Training_Visualizations.ipynb](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/UrbanFlow_Training_Visualizations.ipynb)
- [EDGE_DEPLOYMENT.md](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/docs/EDGE_DEPLOYMENT.md)

## End-to-End Flow

### 1. City Grid and Spatial Graph

The pipeline first defines a city grid as H3 cells.

Then it constructs a directed graph over those cells:

- nodes = H3 hexagons
- edges = terrain-driven or surface-flow connections between hexes
- edge features = slope-related weights when available

This graph is the structure the GNN uses for message passing.

Relevant files:

- [generate_hex_grid.py](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/data_pipeline/generate_hex_grid.py)
- [build_surface_edges.py](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/data_pipeline/build_surface_edges.py)

### 2. Static Features

Static features are per-hex values that do not change each hour.

Examples:

- elevation
- slope-derived behavior
- imperviousness
- vegetation or urbanization proxies
- soil group / soil texture
- population or infrastructure indicators

These are loaded in [train_gnn.py](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/model_training/train_gnn.py) by `load_static_features(...)`.

Important implementation details:

- numeric columns are selected automatically
- missing values are imputed with per-column medians
- a boolean missingness indicator is added for any column with nulls
- the static tensor is moved to GPU once before the fold loop

### 3. Dynamic Features

Dynamic features are hourly weather inputs.

Examples:

- rainfall / precipitation
- temperature
- humidity
- soil moisture
- other weather-node variables depending on source

These are loaded in [train_gnn.py](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/model_training/train_gnn.py) by:

- `load_dynamic_features(...)`
- `load_hex_weather_mapping(...)`
- `build_dynamic_tensor(...)`

Important implementation details:

- weather can come from `openmeteo` or `imerg`
- weather is mapped from weather nodes onto hexes
- dynamic features are standardized per fold using training years only
- the dynamic tensor is stored as `float16` for memory efficiency, then cast to `float32` when loaded into the model

### 4. Labels / Ground Truth

The training label used by the classifier head is `flood_label`.

This is built from hazard outputs, not from a direct sensor flood depth label.

Relevant file:

- [hazard_engine.py](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/data_pipeline/hazard_engine.py)

Current status of targets:

- `flood_label`: active and used
- `hazard_mm`: placeholder target in training loop, loss disabled
- `risk_score`: placeholder target in training loop, loss disabled
- `graph_total`: derived from `y_flood.sum(dim=1)`, but graph loss is currently disabled

That means the model architecture is multi-head, but in the current stable training setup only the flood classification objective is actually active.

## Model Architecture

Defined in [models.py](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/model_training/models.py).

### Inputs

- `x_static`: `(N, static_dim)`
- `x_dynamic_seq`: `(B, N, T, dynamic_dim)` during training
- `edge_index`: `(2, E)`
- `edge_attr`: optional edge weights

### Blocks

#### Static Projection

Projects static features into the hidden size.

- layer: `nn.Linear(static_dim, hidden_dim)`

#### Dynamic Projection

Projects each weather feature vector at each timestep into the same hidden size.

- layer: `nn.Linear(dynamic_dim, hidden_dim)`

#### SpatialBlock

Applies graph message passing over the city graph.

Options:

- `GCNConv`
- `GATv2Conv` when `--use_gat` is enabled

Structure:

- graph conv
- `LayerNorm`
- `ELU`
- dropout
- second graph conv
- `LayerNorm`
- `ELU`

Purpose:

- let each hex borrow context from connected neighboring hexes
- encode terrain-driven spatial interactions

#### TemporalBlock

Encodes the look-back sequence with a GRU.

Structure:

- 2-layer GRU
- final timestep hidden state
- `LayerNorm`

Purpose:

- model rainfall accumulation and delayed flood response over time

### Output Heads

#### `head_flood`

Outputs flood probability per node.

- architecture: `Linear -> ELU -> Dropout -> Linear -> Sigmoid`
- target: `flood_label`
- active loss: yes

#### `head_hazard`

Outputs placeholder hazard depth per node.

- target: currently fake zeros
- active loss: no

#### `head_risk`

Outputs placeholder risk score per node.

- target: currently fake zeros
- active loss: no

#### `head_graph`

Outputs graph-level total flooded-hex count.

- pooling: `global_add_pool`
- target: sum of positive flood labels per graph/window
- active loss: currently disabled for training stability

## Loss Function

Defined in [models.py](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/model_training/models.py) as `UrbanFlowLoss`.

Current effective loss:

`total_loss = BCE_weighted(flood_prob, flood_label)`

Configured but currently dormant:

- `w_mse=0.0` for hazard head
- `w_risk=0.0` for risk head
- `w_graph=0.0` for graph count head

### `pos_weight`

`pos_weight` is computed per fold from class imbalance.

Purpose:

- reduce the tendency to predict all-negative on imbalanced flood data

### Numerical Stability Fixes

Current protections:

- BCE uses clamped probabilities
- graph pooling runs in `float32`
- AMP loss is computed outside autocast
- non-finite loss raises immediately with diagnostics

## Training Pipeline

Main entry point:

- [train_gnn.py](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/model_training/train_gnn.py)

### Cross-Validation Strategy

Uses expanding-window temporal CV.

This avoids temporal leakage.

### Fold Construction

For each fold:

1. load hazard labels for train + val years
2. load dynamic weather only for those years
3. fit scaler on train years only
4. build tensors
5. create train and val datasets
6. compute fold-specific class weight
7. reset model
8. train epochs with early stopping

### Window Dataset

`FloodWindowDataset` creates:

- input: previous `seq_len` hours of dynamic features
- target: flood label at current target hour

It also applies smart downsampling:

- keep all positive windows
- keep windows with meaningful recent rain
- randomly keep only a subset of easy dry negatives

Validation uses `keep_dry_ratio=1.0` intentionally so evaluation stays unbiased.

## Runtime Files and Artifacts

The trainer writes two important runtime files:

- `resume_state.json`
- `training_runtime_log.jsonl`

### `resume_state.json`

Overwritten as the current run state.

Contains things like:

- run id
- experiment dir
- status
- config
- current fold
- next epoch
- current batch size
- best F1
- stale epoch count

### `training_runtime_log.jsonl`

Append-only event log.

Contains events such as:

- `run_started`
- `batch_progress`
- `epoch_checkpoint_saved`
- `cuda_oom_retry`
- `run_interrupted`
- `run_completed`

Important metrics logged on epoch checkpoints:

- `train_loss`
- `val_loss`
- `f1_at_0_5`
- `precision`
- `recall`
- `best_thr_f1`
- `best_threshold`
- `elapsed_seconds`
- `checkpoint_path`

### Checkpoints

Stored in the `_resume_<run_name>/checkpoints/` directory.

Saved state includes:

- model weights
- optimizer state
- scheduler state
- AMP scaler state
- best F1 for the fold
- stale epoch count
- train loss and val metrics

### Final Export

The final model export is based on the best fold checkpoint, not just the last fold.

## Parameters in `train_gnn.py`

Current CLI arguments from [train_gnn.py](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/model_training/train_gnn.py):

### Core run identity

- `--city`
  - city name, required

- `--source`
  - weather / label source
  - choices: `openmeteo`, `imerg`

- `--exp_name`
  - extra tag appended to experiment/resume folder names

### Optimization and model size

- `--epochs`
  - max epochs per fold
  - default: `30`

- `--lr`
  - optimizer learning rate
  - default: `1e-3`

- `--batch_size`
  - starting batch size
  - default: `16`

- `--seq_len`
  - look-back window length in hours
  - default: `6`

- `--hidden`
  - hidden dimension
  - default: `128`

- `--use_gat`
  - use `GATv2Conv` instead of `GCNConv`

### Performance and stability

- `--num_workers`
  - DataLoader workers
  - default: `4`

- `--no_amp`
  - disables automatic mixed precision

- `--min_batch_size`
  - smallest batch size allowed after CUDA OOM retries
  - default: `1`

- `--log_every_batches`
  - print frequency for train/val progress lines
  - default: `25`

- `--progress_mode`
  - `auto`, `tqdm`, or `plain`

### Early stopping

- `--early_stop_patience`
  - number of stale epochs allowed
  - default: `8`

- `--early_stop_min_delta`
  - minimum improvement required to reset patience
  - default: `1e-4`

Important:

- early stopping uses `f1_at_0_5`
- threshold-optimized F1 is reported, but not used for selection

### Run control

- `--no_resume`
  - ignore saved resume state and start fresh

- `--smoke`
  - small debug run with reduced data

- `--seed`
  - RNG seed

## How Resume Works

Resume state lives in the `_resume_<run_name>` directory.

When training starts:

1. it compares the saved config to the requested config
2. if they match and status is not completed, it resumes
3. it loads the latest checkpoint for the current fold/epoch
4. if the exact checkpoint is missing, it falls back to the latest available checkpoint for that fold

What resume restores:

- fold index
- next epoch
- batch size
- optimizer state
- scheduler state
- AMP scaler state
- best F1 / stale epochs

## Metrics: What They Mean

### `train_loss`

Current training BCE-dominant loss.

### `val_loss`

Validation loss on the same objective.

### `precision`

Of predicted flooded hexes, how many were actually flooded.

### `recall`

Of actual flooded hexes, how many were found.

### `f1_at_0_5`

F1 using a fixed decision threshold of `0.50`.

This is the honest model-selection metric in the current setup.

### `best_thr_f1`

Best F1 found by sweeping thresholds from `0.10` to `0.90`.

This is useful for analysis and deployment tuning, but not for early stopping.

### `best_threshold`

Threshold that produced `best_thr_f1`.

## Monitoring Stack

### HPC Monitor API

Location:

- [hpc-monitor-api/api.py](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/hpc-monitor-api/api.py)

Purpose:

- expose runtime metrics over HTTP
- read either `resume_state.json` or `training_runtime_log.jsonl`
- normalize them into a mobile-app-friendly payload

Endpoints:

- `GET /health`
- `GET /metrics`

### Mobile App

Location:

- [hpc-monitor-app/App.js](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/hpc-monitor-app/App.js)

Purpose:

- poll `/metrics`
- show training status, runtime, fold, epoch, losses, F1, event feed, and epoch history

Important display fields:

- `val_f1` maps to `f1_at_0_5`
- `best_thr_f1` is shown as the threshold-optimized auxiliary metric

## Visualizations

Current training visual outputs include:

- spatial prediction PNGs
- optional interactive H3 map HTML
- dashboard summaries

The spatial prediction renderer now prefers H3 geographic coordinates when `hex_ids` are available, so images should look like the city footprint rather than a force-directed graph blob.

## Recommended Working Commands

Training:

```bash
python model_training/train_gnn.py --city bengaluru --source openmeteo --exp_name fast_run
```

Fresh run:

```bash
python model_training/train_gnn.py --city bengaluru --source openmeteo --exp_name fast_run --no_resume
```

Debug unstable training without AMP:

```bash
python model_training/train_gnn.py --city bengaluru --source openmeteo --no_amp
```

Run monitor API:

```bash
python hpc-monitor-api/api.py --file /path/to/resume_state.json --port 8010
```

## Current Known Limitations

- hazard and risk heads are placeholders; no real labels yet
- graph-count head exists but its loss is disabled in the current stable trainer path
- some source files still contain mojibake in comments/docstrings from prior encoding issues
- the root README was historically mixed between concept, implementation, and notebook workflow; this guide is the more accurate operational reference

## Where to Look First

If you are trying to understand or modify a specific part:

- training loop: [train_gnn.py](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/model_training/train_gnn.py)
- model architecture: [models.py](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/model_training/models.py)
- visualization utilities: [training_viz.py](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/utils/training_viz.py)
- mobile monitor API: [api.py](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/hpc-monitor-api/api.py)
- mobile monitor UI: [App.js](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/hpc-monitor-app/App.js)
- development history: [PROJECT_LOG.md](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/PROJECT_LOG.md)
