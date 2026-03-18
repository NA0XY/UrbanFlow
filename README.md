# 🌊 UrbanFlow

> **Spatio-Temporal Graph Neural Network for Urban Flood Prediction**  
> Real-time, hyper-local flood risk mapping at 174m hexagonal resolution for Indian cities.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Pipeline Architecture](#pipeline-architecture)
- [Directory Structure](#directory-structure)
- [Technology Stack](#technology-stack)
- [Quick Start](#quick-start)
- [Data Sources](#data-sources)
- [Model Architecture](#model-architecture)
- [Experiments](#experiments)
- [Team](#team)

---

## Overview

UrbanFlow predicts **flood inundation risk** at the hexagon level for Bengaluru (and other Indian cities) using a graph neural network trained on 21 years (~1.38 billion data points) of hourly geospatial data.

**Core Innovation:** Instead of expensive PDE-based hydraulic simulations, UrbanFlow learns the physics of water flow — terrain gradients, soil saturation, impervious surfaces, infrastructure drainage — directly from historical patterns via a Spatio-Temporal GNN.

| Metric | Value |
|--------|-------|
| Spatial Resolution | H3 Resolution 9 (~174m edge, ~0.1 km²) |
| Spatial Nodes | 15,548 hexagons (Bengaluru) |
| Temporal Span | 2004–2025 (21 years, hourly) |
| Total Data Points | ~1.38 Billion |
| Weather Grid | 1,476 nodes at 1km resolution |

---

## Pipeline Architecture

```
Phase 1 · Grid Generation          generate_hex_grid.py
Phase 2 · Surface Edges            build_surface_edges.py
Phase 2.5 · Urban Features         map_urban_features.py
Phase 2.6 · Spatial Weather        fetch_hourly_weather_distributed.py
           (Distributed Scraper)    compile_distributed_weather.py
                                    link_weather_to_hexagons.py
Phase 3 · Advanced Static Feats    map_advanced_features.py
Phase 3.5 · Ground Truth           build_empirical_validation.py
Phase 5 · Hazard Engine            hazard_engine.py
Phase 7 · GNN Training             model_training/train_gnn.py
Phase 8 · Experiments              experiments/run_experiments.py
```

**Data Flow:**

```
Google Drive (permanent storage)
        │
        ▼  [Cell 4 — staging]
/tmp/urbanflow_local/  ◄── fast local disk (server)
        │
        ▼  [Phase 7 — GPU training reads from here]
experiments/model_outputs/
        │
        ▼  [Cell 6 — sync back]
Google Drive (results persisted)
```

---

## Directory Structure

```
Geospatial-Urban-Flood-Analytics/
├── UrbanFlow_Colab_Master.ipynb   # Master orchestrator notebook
├── configs/
│   └── cities.yaml                # City bounding boxes, CRS, resolution
├── data_pipeline/
│   ├── config_utils.py            # Env-aware path resolver (Colab/server/local)
│   ├── generate_hex_grid.py       # Phase 1: H3 hexagonal grid
│   ├── build_surface_edges.py     # Phase 2: DEM-derived flow edges
│   ├── map_urban_features.py      # Phase 2.5: OSM land-use, infra edges
│   ├── fetch_hourly_spatial_weather.py   # Phase 2.6: 2.5km weather grid
│   ├── fetch_hourly_weather_distributed.py # Phase 2.6: 1km distributed scraper
│   ├── fetch_imerg_weather.py     # Phase 2.6: NASA GPM IMERG via Earth Engine
│   ├── compile_distributed_weather.py    # Phase 2.6: Merge worker shards
│   ├── link_weather_to_hexagons.py       # Phase 2.6: KDTree hex mapping
│   ├── map_advanced_features.py   # Phase 3: Soil/Satellite/Population/Infra
│   ├── build_empirical_validation.py # Phase 3.5: NLP + BBMP ground truth
│   └── hazard_engine.py           # Phase 5: SCS-CN flood label generation
├── model_training/
│   ├── models.py                  # ST-GNN architecture (GCN/GATv2 + GRU)
│   └── train_gnn.py               # Training loop, CV, artifact export
├── experiments/
│   └── run_experiments.py         # Source comparison, ablation, sensitivity
├── utils/
│   ├── path_manager.py            # PathGuard — safe I/O across environments
│   └── env_check.py               # Pre-flight CUDA/RAM/library checks
├── PROJECT_LOG.md                 # Detailed developer diary (Steps 1–30)
└── requirements.txt
```

---

## Technology Stack

### Machine Learning
| Library | Purpose |
|---------|---------|
| **PyTorch 2.0+** | Core deep learning framework |
| **PyTorch Geometric** | GCNConv, GATv2Conv message passing |
| `torch_geometric.nn.GRUCell` | Temporal recurrence |

### Geospatial Engineering
| Library | Purpose |
|---------|---------|
| **Uber H3** | Hexagonal spatial indexing (Resolution 9) |
| **GeoPandas + Shapely** | Vector spatial operations |
| **OSMnx** | OpenStreetMap network/building extraction |
| **Rasterio** | DEM raster I/O and centroid sampling |
| **SciPy cKDTree** | Nearest-neighbor weather-to-hex mapping |

### Data Infrastructure
| Tool | Purpose |
|------|---------|
| **Parquet + PyArrow** | Columnar storage, streaming writes |
| **Google Drive + rclone** | Permanent dataset storage |
| **Open-Meteo API** | 21 years of hourly weather (free tier) |
| **Google Earth Engine** | IMERG satellite rainfall (integrated) |

### External Data Sources
| Source | Data |
|--------|------|
| **SRTM DEM** | 30m terrain elevation |
| **OpenStreetMap** | Buildings, roads, drains, land-use |
| **SoilGrids REST** | Soil texture (sand/clay/silt) per hex |
| **Sentinel-2 (STAC)** | NDVI / NDBI satellite indices |
| **WorldPop** | 100m population density raster |
| **BBMP / OpenCity** | Official Bengaluru flood records |
| **HuggingFace NER** | `dslim/bert-base-NER` for news extraction |

---

## Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/<your-org>/Geospatial-Urban-Flood-Analytics.git
cd Geospatial-Urban-Flood-Analytics
pip install -r requirements.txt
```

### 2. Run on Google Colab / Server Jupyter

The master notebook has been split for specialized environments:

- **Data Extraction**: `UrbanFlow_Extraction_Colab.ipynb` (optimized for Colab).
- **Model Training**: `UrbanFlow_Training_Server.ipynb` (optimized for GPU servers with `rclone` support).

The notebooks auto-detect the environment:

| Environment | Drive Mount Method |
|-------------|-------------------|
| Google Colab | `google.colab.drive.mount()` |
| Server Jupyter | Selective `rclone copy` fetch to `/tmp/` |

> ⚠️ **Google Drive is required.** The notebook raises `RuntimeError` if no Drive mount is detected.

### 3. Run a Smoke Test (fast end-to-end check)

In `configs/cities.yaml`, set `smoke_mode: true`. This caps all temporal loops to January 2004 for rapid shape/logic validation.

```bash
python model_training/train_gnn.py --city bengaluru --smoke
```

### 4. Full Training

```bash
python model_training/train_gnn.py --city bengaluru --source openmeteo
```

---

## Model Architecture

```
Input per hexagon (per timestep):
  Static:   elevation, impervious_score, soil_group, curve_number,
            ndvi, ndbi, pop_count, is_critical, is_sink, is_core
  Dynamic:  precipitation, soil_moisture (last 6h window)

                ┌─────────────────────────┐
                │   SpatialBlock (GCN)    │  ← 2× GCNConv / GATv2Conv
                │   LayerNorm + ELU       │    slope edge weights
                └────────────┬────────────┘
                             │
                ┌────────────▼────────────┐
                │   TemporalBlock (GRU)   │  ← 2-layer GRU, window=6h
                └────────────┬────────────┘
                             │
             ┌───────┬───────┼───────┬───────┐
             ▼       ▼       ▼       ▼
          Flood   Hazard   Risk   GraphPool
          P(y)    depth    score  hex_count
         (BCE)   (MSE)   (MSE)   (MAE×0.1)
```

**Loss:** `L = BCE(pos_weight=20) + MSE_hazard + MSE_risk + 0.1×MAE_graph`

**Cross-Validation:** Expanding-window (temporal), no K-fold data leakage.

---

## Experiments

Defined in `experiments/run_experiments.py`:

| Experiment | What it tests |
|------------|--------------|
| **Source Comparison** | Open-Meteo labels vs IMERG satellite labels |
| **Spatial Block Ablation** | GCN vs GATv2Conv |
| **Hazard Sensitivity** | Decay λ ∈ {0.60, 0.75, 0.85} |
| **Extreme Event Eval** | 99th-pct rainfall recall on 2022–2025 holdout |

Artifacts saved to `experiments/model_outputs/{source}/{run_id}/`:
- `model.pt` — trained model weights
- `metrics.json` — F1, AUC-ROC, recall per fold
- `config_snapshot.yaml` — exact hyperparameters used

---

## Team

| Role | Member |
|------|--------|
| **Lead Data Engineer & ML Architect** | Harsh Singhal |
| **Frontend Developer & UI/UX** | Parinita |

**Harsh** is responsible for the full backend: data pipeline, GNN model, training infrastructure, and Colab orchestration.  
**Parinita** leads the React + Mapbox/Deck.gl visualization frontend.

---

*For full development history, architectural decisions, and implementation notes, see [PROJECT_LOG.md](./PROJECT_LOG.md).*
