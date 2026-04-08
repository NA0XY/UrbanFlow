<div align="center">

# UrbanFlow

**Spatio-Temporal Graph Neural Network for Urban Flood Prediction**

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)](https://react.dev)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)](https://docker.com)
[![H3](https://img.shields.io/badge/Uber_H3-Resolution_9-black)](https://h3geo.org)

*Predicting flood risk at hyper-local resolution — one hexagon at a time.*

</div>

---

## What is UrbanFlow?

UrbanFlow is a geospatial flood prediction platform that uses a **Spatio-Temporal Graph Neural Network (ST-GNN)** to forecast urban flood risk at the level of individual H3 hexagons (~174m resolution). It ingests terrain, weather, and urban infrastructure data to produce per-hex flood probability maps in near real-time.

Unlike traditional hydrological models that rely on computationally expensive Partial Differential Equations (PDEs), UrbanFlow learns the physics of water flow across complex urban topographies directly from data — making it fast enough for emergency response scenarios.

The system is currently centered on **Bengaluru**, with pipeline support for Mumbai, Chennai, Delhi, and Hyderabad.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        UrbanFlow System                         │
├──────────────┬──────────────┬──────────────┬────────────────────┤
│ Data Pipeline│Model Training│   Backend    │     Frontend       │
│              │              │              │                    │
│ H3 Hex Grid  │  ST-GNN      │  FastAPI     │  React + Leaflet   │
│ Surface Graph│  (GCN/GAT)   │  Inference   │  Flood Risk Map    │
│ Static Feats │  Temporal CV │  Redis Cache │  City Selector     │
│ Weather Feats│  AMP + GRU   │  GeoJSON API │                    │
│ Hazard Labels│  Checkpoints │              │                    │
└──────────────┴──────────────┴──────────────┴────────────────────┘
                                    │
              ┌─────────────────────┴──────────────────┐
              │           HPC Monitor Stack             │
              │  FastAPI Monitor API + Expo Mobile App  │
              │  Live loss curves, F1, epoch progress   │
              └─────────────────────────────────────────┘
```

The full end-to-end flow:

1. Build an H3 hex grid over the city
2. Construct a terrain-driven directed graph (edges = downhill water flow)
3. Attach static features per hex (elevation, soil, imperviousness, population, etc.)
4. Attach hourly weather features per hex (precipitation, soil moisture, temperature)
5. Generate flood labels via the physics-informed hazard engine (SCS-CN method)
6. Train the ST-GNN with expanding-window temporal cross-validation
7. Serve predictions via FastAPI, visualize on the React dashboard

---

## Tech Stack

| Layer | Technologies |
|---|---|
| ML / Training | PyTorch 2.0+, PyTorch Geometric, AdamW, AMP |
| GNN Architecture | GCNConv / GATv2Conv, GRU, LayerNorm |
| Geospatial | H3, GeoPandas, Shapely, OSMnx, Rasterio |
| Weather Sources | Open-Meteo API, NASA IMERG (via GEE) |
| Backend | FastAPI, Uvicorn, Redis |
| Frontend | React 19, Vite, Leaflet, React-Leaflet |
| Mobile Monitor | Expo (React Native), Victory Native charts |
| Data Format | Parquet (PyArrow), GeoJSON |
| Infrastructure | Docker Compose, DVC |
| Notebooks | Google Colab (data extraction + training) |

---

## Repository Layout

```
UrbanFlow/
├── configs/                        # City bounds, H3 resolution, model params
│   ├── cities.yaml
│   └── model_params.yaml
│
├── data_pipeline/                  # End-to-end data engineering
│   ├── generate_hex_grid.py        # H3 hexagon grid generation
│   ├── download_dem.py             # Digital Elevation Model (DEM) fetch
│   ├── build_surface_edges.py      # Terrain-driven directed graph
│   ├── map_urban_features.py       # OSM land-use, buildings, drainage
│   ├── map_advanced_features.py    # Soil, satellite indices, population
│   ├── fetch_hourly_weather_distributed.py  # 21yr hourly weather (Open-Meteo)
│   ├── fetch_imerg_weather.py      # IMERG satellite rainfall
│   ├── link_weather_to_hexagons.py # Map weather nodes → hexes
│   ├── hazard_engine.py            # SCS-CN physics-informed flood labels
│   ├── build_empirical_validation.py
│   └── validate_graph_physics.py
│
├── model_training/
│   ├── models.py                   # ST-GNN architecture + loss functions
│   ├── train_gnn.py                # Training loop, CV, checkpointing
│   └── evaluate_model.py
│
├── backend/                        # FastAPI inference service
│   └── app/
│       ├── main.py
│       ├── api/routes.py           # /predict/{city}, /admin/label_event
│       └── services/
│           ├── inference.py        # Model loading, MC dropout, calibration
│           └── cache.py            # Redis caching layer
│
├── frontend/                       # React flood risk dashboard
│   └── src/
│       ├── App.jsx
│       └── components/
│           ├── MapComponent.jsx    # Leaflet hex map
│           └── CitySelector.jsx
│
├── hpc-monitor-api/
│   └── api.py                      # Training metrics API (ngrok-ready)
│
├── hpc-monitor-app/                # Expo mobile training monitor
│   └── src/components/             # Loss charts, F1, epoch feed
│
├── utils/
│   ├── training_viz.py             # Spatial prediction PNGs + H3 HTML maps
│   ├── path_manager.py
│   └── retry_utils.py
│
├── data/                           # DVC-tracked raw + processed data
├── docs/                           # Architecture overview, project guide
│
├── UrbanFlow_Extraction_Colab.ipynb
├── UrbanFlow_Training_Server.ipynb
├── UrbanFlow_Training_Visualizations.ipynb
└── docker-compose.yml
```

---

## Model Architecture

The ST-GNN combines spatial graph convolution with temporal sequence modeling:

```
x_static  (N, static_dim)  ──► Static Projection ──────────────────┐
                                                                     ▼
x_dynamic (B, N, T, dyn_dim) ► Dynamic Projection ► TemporalBlock (GRU) ► Fusion
                                                                     │
                                                              SpatialBlock
                                                           (GCNConv / GATv2)
                                                                     │
                                                    ┌────────────────┼────────────────┐
                                                    ▼                ▼                ▼
                                              head_flood       head_hazard       head_risk
                                           (flood_prob)       (placeholder)    (placeholder)
```

- **SpatialBlock**: 2-layer GCN or GATv2 with residual projection, LayerNorm, ELU, dropout. Encodes terrain-driven spatial interactions between neighboring hexes.
- **TemporalBlock**: 2-layer GRU over a configurable look-back window (default 6h). Captures rainfall accumulation and delayed flood response.
- **Loss**: Weighted BCE with per-fold `pos_weight` to handle class imbalance. Focal loss available.
- **Training**: Expanding-window temporal CV, AdamW, ReduceLROnPlateau, AMP, early stopping on F1@0.5.

---

## Data Pipeline

### Spatial Graph

Each city is represented as a directed graph of H3 hexagons at resolution 9 (~174m edge length). Edges are derived from terrain slope — water flows downhill. The graph is the message-passing substrate for the GNN.

### Static Features (per hex, time-invariant)

- Elevation and slope-derived behavior
- Hydrologic Soil Group (SoilGrids API)
- Imperviousness and urbanization proxies
- NDVI / NDBI from Sentinel-2 (Planetary Computer)
- Population density (WorldPop)
- Critical infrastructure proximity

### Dynamic Features (per hex, hourly)

- Precipitation (mm)
- Soil moisture (0–7cm)
- Temperature, humidity, and other Open-Meteo variables
- Mapped from 1,600 weather nodes to hexes via nearest-neighbor

### Hazard Labels (SCS-CN Method)

The `hazard_engine.py` generates physics-grounded flood labels:

1. Compute dynamic soil retention `S` from Curve Number + soil moisture
2. Apply SCS-CN runoff formula: `Q = (P - Ia)² / (P - Ia + S)`
3. Track residual standing water with decay `λ = 0.75/hr` (municipal drain rate)
4. Label hexes as flooded at the 95th percentile of residual water

---

## Supported Cities

| City | H3 Resolution | EPSG | Status |
|---|---|---|---|
| Bengaluru | 9 | 32643 | Active (primary) |
| Mumbai | 9 | 32643 | Config ready |
| Chennai | 9 | 32644 | Config ready |
| Delhi | 9 | 32643 | Config ready |
| Hyderabad | 9 | 32644 | Config ready |

---

## Quick Start

### Docker (recommended)

```bash
docker-compose up
```

- Frontend: http://localhost:5173
- Backend API: http://localhost:8000
- Redis: localhost:6379

### Manual Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Run backend
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload

# Run frontend
cd frontend && npm install && npm run dev
```

### Training

```bash
# Standard run
python model_training/train_gnn.py --city bengaluru --source openmeteo --exp_name fast_run

# Fresh run (ignore saved resume state)
python model_training/train_gnn.py --city bengaluru --source openmeteo --exp_name fast_run --no_resume

# Debug without AMP
python model_training/train_gnn.py --city bengaluru --source openmeteo --no_amp

# Use GAT instead of GCN
python model_training/train_gnn.py --city bengaluru --source openmeteo --use_gat
```

Key training arguments:

| Argument | Default | Description |
|---|---|---|
| `--city` | required | City name |
| `--source` | required | `openmeteo` or `imerg` |
| `--epochs` | 30 | Max epochs per fold |
| `--lr` | 1e-3 | Learning rate |
| `--seq_len` | 6 | Look-back window (hours) |
| `--hidden` | 128 | Hidden dimension |
| `--early_stop_patience` | 8 | Stale epochs before stopping |
| `--seed` | — | RNG seed |

### HPC Monitor

```bash
# Start the monitor API (point it at your training state file)
python hpc-monitor-api/api.py --file /path/to/resume_state.json --port 8010

# With ngrok tunnel for remote access
python hpc-monitor-api/api.py --file /path/to/resume_state.json --port 8010 --ngrok-token <token>
```

Then open the Expo mobile app and enter your API URL + token to monitor training live.

---

## API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Health check |
| `/api/predict/{city}` | GET | GeoJSON flood probability map for city |
| `/api/admin/label_event` | POST | Submit a confirmed flood label (token required) |

The `/predict/{city}` response is a GeoJSON `FeatureCollection` where each feature is an H3 hexagon polygon with properties:

```json
{
  "hex_id": "8a3d4a6a4ffffff",
  "flood_prob": 0.7231,
  "uncertainty": 0.0412,
  "calibrated_prob": 0.6894
}
```

---

## Training Artifacts

The trainer writes two runtime files used by the monitor and resume system:

- `resume_state.json` — current run state (fold, epoch, best F1, config)
- `training_runtime_log.jsonl` — append-only event log (batch progress, checkpoints, OOM retries)

Checkpoints are saved to `_resume_<run_name>/checkpoints/` and include model weights, optimizer state, scheduler state, and AMP scaler state.

---

## Environment Variables

Copy `.env.example` and fill in:

```bash
REDIS_HOST=redis
ADMIN_TOKEN=your-secret-token
URBANFLOW_S3_BUCKET=your-bucket   # optional, for S3 model weight sync
URBANFLOW_LABEL_DIR=./runtime_labels
```

---

## Documentation

- [Project Guide](docs/PROJECT_GUIDE.md) — detailed operational reference
- [Project Log](PROJECT_LOG.md) — development diary and architectural decisions
- [Architecture Overview](docs/exports/ARCHITECTURE_OVERVIEW.txt) — system layers and data flow

---

## Team

| Role | Member |
|---|---|
| Lead Data Engineer & ML Architect | Harsh Singhal |
| Frontend Developer & UI/UX | Parinita |
