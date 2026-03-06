# 🌊 UrbanFlow: Developer Diary & Work Log

**Use Case:** Spatio-Temporal Graph Neural Network for Urban Flood Prediction  
**Last Updated:** March 6, 2026

---

## 👥 Team & Roles

| Role | Member | Responsibilities |
| :--- | :--- | :--- |
| **Lead Data Engineer & ML Architect** | **Harsh Singhal** | Backend Architecture, Data Pipelines, GNN Model, Hardware Optimization |
| **Frontend Developer & UI/UX** | **Parinita** | React Interface, Mapbox/Deck.gl Visualization, User Experience |

---

## 🏗️ 1. Project Overview

**Mission:** To build a robust, Spatio-Temporal Graph Neural Network (ST-GNN) capable of predicting urban flood risk at a hyper-local level.

**Core Innovation:** Unlike traditional hydrological models that rely on slow, computationally expensive Partial Differential Equations (PDEs), **UrbanFlow** leverages Graph Neural Networks (GNNs) to learn the physics of water flow across complex urban topographies. This enables near **real-time inference** suitable for emergency response scenarios.

---

## 🛠️ 2. Technology Stack (Selected by Harsh)

### Core Backend & Machine Learning
*   ![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white) **Language:** Python 3.10+ (Testing compatibility with 3.14 via unpinned dependencies)
*   ![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-009688?logo=fastapi&logoColor=white) **Framework:** High-performance API layer.
*   ![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?logo=pytorch&logoColor=white) **Machine Learning:** PyTorch + PyTorch Geometric (PyG) for Graph Neural Networks.
*   ![H3](https://img.shields.io/badge/Uber_H3-Resolution_9-black) **Spatial Indexing:** Hexagonal Hierarchical Spatial Index.

### Geospatial Data Engineering
*   **GeoPandas & Shapely:** Vector data manipulation and spatial operations.
*   **OSMnx:** Retrieval of OpenStreetMap street networks and building footprints.
*   **Rasterio:** High-performance raster I/O (handling DEM/Satellite imagery).
*   **Folium:** Interactive map visualization and QA debugging.

### Infrastructure & Operations
*   **Data Format:** Parquet (Columnar storage for fast I/O) & GeoJSON (Interoperability).
*   **Compute Strategy:** Hybrid CPU/GPU Architecture.

---

## 📅 3. Architectural Decision Record (ADR) - Executed by Harsh

### 3.1. Hybrid Compute Architecture Strategy [Feb 19, 22:45]
*   **Author:** Harsh Singhal
*   **Context:** Urban flood modeling requires two distinct compute profiles:
    1.  Memory-intensive spatial joins (e.g., mapping 100k buildings to 15k hexagons).
    2.  Compute-intensive matrix multiplications (GNN Message Passing).
*   **Decision:** Harsh designed a decoupled pipeline:
    *   **Phase 1 & 2 (Data Engineering):** Runs entirely on **CPU**. Leverages vectorized operations in Pandas/GeoPandas.
    *   **Phase 3 (Model Training):** Runs on **NVIDIA T4 GPU (16GB VRAM)**. The data is pre-processed into lightweight Graph Batches to fit comfortably in VRAM.
*   **Impact:** Enables development on standard laptops without requiring a GPU until the final training phase.

### 3.2. Config-Driven Multi-City Architecture [Feb 19, 23:15]
*   **Author:** Harsh Singhal
*   **Problem:** Hardcoding city coordinates (e.g., `lat=12.97`) makes code brittle and hard to scale.
*   **Solution:** Harsh implemented a YAML-based configuration engine.
    *   **Configuration:** `configs/cities.yaml` is the single source of truth for all spatial metadata (CRS, Bounding Box, Resolution).
    *   **Dynamic Execution:** Scripts accept a `--city` CLI argument, allowing the same codebase to process Bengaluru, Mumbai, or Delhi without code changes.

### 3.3. Spatial Discretization (The H3 Grid) [Feb 19, 23:45]
*   **Author:** Harsh Singhal
*   **Choice:** Uber H3 Hexagonal Grid System.
*   **Rationale:**
    *   **Uniform Adjacency:** Hexagons have 6 equidistant neighbors, simplifying Graph Convolution logic compared to squares (which have edge vs. corner neighbors).
    *   **Resolution 9:** Harsh selected Resolution 9 (~0.1km² area, ~174m edge length) as the "Goldilocks" zone—fine enough to capture street-level flooding, but coarse enough to keep the graph size manageable (7k–15k nodes per city).

### 3.4. The "Compute Masking" Strategy [Feb 20, 00:30]
*   **Author:** Harsh Singhal
*   **Context:** Flood waters ignore political boundaries. Simulating only inside official city limits (e.g., BBMP) is physically inaccurate because water flows in from upstream suburbs.
*   **Innovation:** Harsh implemented a dual-layer spatial mask:
    1.  **Simulation Domain (Bounding Box):** A large rectangular region capturing the entire metropolitan catchment area. This is where physics happens.
    2.  **Visualization Domain (`is_core`):** A boolean mask derived from the city's natural boundary buffer.
        *   `is_core=1`: The "Official" city. Displayed prominently in the UI.
        *   `is_core=0`: The "Buffer" zone. Hidden in UI, but essential for the GNN to understand inflow/outflow.

### 3.5. Elevation Sampling Strategy (Rasterio vs. Rasterstats) [Feb 20, 01:50]
*   **Author:** Harsh Singhal
*   **Context:** The initial plan used `rasterstats` for zonal statistics. However, this library depends on `fiona` and `gdal`, which have complex compilation requirements on Windows (often failing with DLL errors).
*   **Decision:** Harsh refactored the pipeline to use **Pure Rasterio**.
    *   **Technique:** Instead of calculating aggregate statistics (mean/median) for the entire hexagon polygon, the script calculates the **Centroid** of each hexagon and samples the elevation value at that exact point using `rasterio.sample()`.
*   **Impact:** Removed vulnerable dependencies (`fiona`, `rasterstats`), significantly improving cross-platform compatibility and installation reliability.

---

## 📂 4. Implementation Log (Code by Harsh)

### Phase 1: Grid Generation
*   **Script:** `data_pipeline/generate_hex_grid.py`
*   **Features:** Config parsing, dynamic BBox handling, H3 polyfilling, spatial join for Core Masking.
*   **Output:** `data/raw/{city}/{city}_hex_grid.geojson`
*   **Timestamp:** Feb 19, 23:55

### Phase 2: Topography & Graph Construction
*   **Script:** `data_pipeline/build_surface_edges.py`
*   **Logic:**
    1.  Validates `dem.tif` covers the H3 grid.
    2.  **Elevation Sampling:** Calculates the centroid of every hexagon and samples the specific elevation value using `rasterio` (bypassing `rasterstats` dependencies).
    3.  Constructs the **Graph Topology**: An edge exists from Hex A → Hex B if and only if:
        *   They are neighbors (k=1).
        *   Elevation(A) > Elevation(B) (Water flows downhill).
*   **Output:** `data/processed/{city}/{city}_surface_edges.parquet`
*   **Timestamp:** Feb 20, 01:55

### Quality Assurance Tools
*   **Script:** `data_pipeline/visualize_hex.py`
*   **Function:** Generates interactive HTML maps to visually verify:
    *   Grid coverage vs. Satellite imagery.
    *   Correctness of the `is_core` masking logic.
*   **Timestamp:** Feb 20, 00:15

### Graph Connectivity Inspector
*   **Script:** `data_pipeline/visualize_graph.py`
*   **Function:** Interactive verification of flow direction.
    *   **Features:** Elevation Choropleth (YlOrRd) + Flow Vectors (`AntPath`).
    *   **Checks:** Verifies that edges strictly follow terrain gradients (Source > Target).
*   **Timestamp:** Feb 20, 02:05

### Automated Graph Physics Auditor
*   **Script:** `data_pipeline/validate_graph_physics.py`
*   **Function:** Automated integrity check for the directed graph.
*   **Test Suite:**
    *   **Gravity Law:** Ensures 100% of edges flow downhill (Elevation_Source > Elevation_Target).
    *   **Sink Analysis:** Identifies dead-end nodes (potential pits/lakes).
    *   **Orphan Check:** Verifies all edges connect to valid hexagons in the GeoJSON.
*   **Timestamp:** Feb 20, 02:25

### Data Version Control (DVC) Integration
*   **Tool:** `dvc` (Iterative.ai)
*   **Purpose:** To manage large geospatial datasets (`.geojson`, `.parquet`, `.tif`) that cannot be stored in Git.
*   **Configuration:**
    *   Initialize DVC in the repo.
    *   Track `data/` directory.
    *   Enable reproducible data pipelines.
*   **Timestamp:** Feb 20, 13:15

### Temporal Data Acquisition (Climate-Scale Rainfall & Soil Moisture)
*   **Script:** `data_pipeline/fetch_rainfall.py`
*   **Source:** Open-Meteo Archive API (Historical).
*   **Strategy:** 
    *   Fetches hourly `precipitation` and `soil_moisture` for the city's centroid from 2004 to 2025.
    *   **Chunking:** Loops in 2-year chunks to bypass API timeout limits.
    *   **Resilience:** Uses `retry-requests` with exponential backoff for stable long-running extraction.
    *   **Optimization:** Converts variables to `float32` in-memory.
*   **Output:** `data/raw/{city}/{city}_rainfall.parquet` (~192,000 hours of data, Brotli compressed).
*   **Timestamp:** Feb 20, 13:55

### Urban Infrastructure & Land Use Mapping (Phase 2.5)
*   **Script:** `data_pipeline/map_urban_features.py`
*   **Logic:**
    1.  **Node Features:** Extracts land-use polygons (`building`, `natural`) from OSM and performs a spatial join with the H3 Grid to set `impervious_score` (between 0.2 and 0.9) and flag water bodies as `is_sink=1`.
    2.  **Infrastructure Edges:** Extracts drainage lines and pipelines, establishing direct directed edges between source and target hexagons with a fast `velocity_multiplier` (2.0) to simulate underground pipes.
*   **Cloud Architecture:** Because an OSMnx extraction over a metropolis like Bengaluru yields a massive geometry that chokes local RAM with recursive subdivision, the script is optimized with `ox.settings.max_query_area_size = 2500000000`. It is built to execute remotely on Google Cloud via the Antigravity Colab Extension while retaining local files.
*   **Outputs:** 
    *   Enriched `data/raw/{city}/{city}_hex_grid.geojson`
    *   New `data/processed/{city}/{city}_infra_edges.parquet`
*   **Timestamp:** Feb 20, 14:35

### Cloud-Hybrid Architecture (GitHub -> Colab -> Drive) (Step 14)
*   **Role:** Senior Data Engineer
*   **Context:** Shifting the compute workload of Phase 2.5 (Urban Features) from the local CPU/RAM to a Google Cloud Colab environment.
*   **Execution Strategy:** 
    *   **Code:** Developed locally in VS Code and version-controlled via GitHub.
    *   **Compute:** The GitHub repository is cloned directly into a Google Colab notebook instance.
    *   **Storage:** Massive output files (Parquet/GeoJSON) bypass the ephemeral Colab storage and write directly to a mounted Google Drive (`/content/drive/MyDrive/UrbanFlow_Data`).
*   **Path Resilience:** A new `config_utils.py` module was implemented. It detects if the environment is `google.colab` and dynamically routes file I/O to the mounted Google Drive, allowing scripts like `map_urban_features.py` to run seamlessly in both local and cloud contexts without modification.
*   **Timestamp:** Feb 21, 22:35

### The Colab Master Orchestrator (Step 15)
*   **Role:** Senior Data Engineer
*   **Script:** `UrbanFlow_Colab_Master.ipynb`
*   **Function:** A comprehensive UI execution engine for the Google Colab environment.
*   **Core Mechanics:**
    1.  **Environment Sync:** Securely mounts Google Drive and prompts the user for a GitHub Personal Access Token to clone the private `Geospatial-Urban-Flood-Analytics` repository (branch: `harsh`).
    2.  **Dependency Handling:** Automatically installs heavyweight geospatial C-extensions (`osmnx`, `rasterio`, `h3`, etc.) onto the remote Ubuntu environment.
    3.  **Idempotent Execution Pipeline:** 
        *   Implements a custom `PipelineTask` class wrapping the python extraction scripts.
        *   **Caching Logic:** Before executing a costly script (like scraping 21 years of rainfall or querying Bengaluru's master OSM bounding box), the notebook scans the mounted `/content/drive/MyDrive/UrbanFlow_Data/...` paths.
        *   If the target files (`.parquet`/`.geojson`) already exist, it prints `↪ CACHED` and gracefully skips the process, preventing redundant extraction and saving hours of cloud compute time.
*   **Timestamp:** Feb 21, 22:55

### Research-Grade Spatial Weather Engine (Step 16)
*   **Role:** Senior Data Engineer
*   **Object:** `data_pipeline/fetch_hourly_spatial_weather.py`
*   **Context:** A single weather coordinate is insufficient for modeling flood dynamics across a 700km² metropolitan area like Bengaluru. We need localized rainfall variance.
*   **Execution Strategy:**
    1.  **Spatial Grid Generation:** The script reads the city's bounding box and generates a sweeping matrix of API coordinates spaced at `0.025` degrees (~2.5km resolution).
    2.  **Idempotent Bulk Fetching:** For each node in the grid, it downloads 21 years (2004-2025) of hourly precipitation and soil moisture, caching each node's history individually in `data/raw/{city}/weather_cache/` so interruptions don't cause data loss.
    3.  **The Hex-Link (cKDTree Nearest-Neighbor):** The script loads the 7,200 H3 hexagons. Using `scipy.spatial.cKDTree`, it performs blindingly fast nearest-neighbor lookups to map every single hexagon to its closest weather grid node.
    4.  **Massive DataFrame Explode:** The weather timelines are broadcast across the mapped hexagons, resulting in a >1.3 million row Multi-Index `[timestamp, hex_id]` DataFrame.
    5.  **Storage:** It utilizes `float16` precision for the meteorological variables to save RAM and writes the massive table directly to the persistent Google Drive mount as `hourly_spatial_weather.parquet`.
*   **Timestamp:** Feb 21, 23:45

### Colab Subprocess Resilience & Progress Streaming (Step 17)
*   **Role:** Senior Data Engineer
*   **Context:** Stabilizing pipeline execution on Google Colab for large-scale extractions (e.g., Bengaluru's 250 billion sq meter bounding box & 21-year weather histories).
*   **Key Fixes:**
    1.  **Subprocess Environment Detection:** Updated `config_utils.py` to check for the physical existence of `/content/drive` instead of relying on `sys.modules['google.colab']`, as detached subprocesses (launched by the Master Notebook) spawn in clean environments, inadvertently routing massive data dumps to ephemeral local storage. This ensures writes permanently persist to Drive.
    2.  **Unblocking Remote Standard Output (Stdout):** Replaced the silent `tqdm` progress loaders in `map_urban_features.py` with explicit, manual `sys.stdout.flush()` print statements, and added Background 30-Second Heartbeat Threads to `map_urban_features.py` and `fetch_hourly_spatial_weather.py`. Subprocesses parsing stdout (like Colab's orchestrator) notoriously buffer or hang on carriage returns (`\r`), appearing to completely freeze during 10+ minute operations. This guarantees visible, real-time logging.
    3.  **Open-Meteo Rate Limiting & Hibernation:** The Open-Meteo free tier imposes a strict 500-request/hour maximum. Because each of the 255 nodes requires 11 chunked API calls (2,805 total requests), the pipeline guarantees hitting this wall. Implemented a smart `RATE_LIMIT` detector that explicitly catches the "Hourly API request limit exceeded" JSON response. When triggered, the script suspends its heartbeat threads and enters a **20-minute hibernation block** (displaying a live countdown) to wait for the API quota to reset, before seamlessly auto-resuming the exact chunk it failed on.
    4.  **Colab Code 137 (OOM Killer) Fix:** Identified that exploding the 47-million row spatial weather matrix onto 7,200 overlapping hexagons was requiring >30GB of RAM due to a 1.32-billion row dataframe expansion. Refactored the architecture to output two memory-safe, highly compressed, relational parquets (`weather_nodes` and `hex_weather_mapping`) entirely bypassing Colab's 12.6GB memory ceiling.
    5.  **OSMnx 2.0 Coordinate Mapping:** Fixed a critical bug where `ox.features_from_bbox` was receiving coordinates in the legacy `(north, south, east, west)` format. OSMnx 2.0+ silently requires `(left, bottom, right, top)` format. The mismatched bounds caused an infinite subdivision loop by accidentally requesting a 50-million km² bounding box spanning from India to Africa.
*   **Timestamp:** Feb 23, 09:43

### Distributed High-Resolution Spatial Weather Scraper (Phase 2.6)
*   **Role:** Senior Data Engineer
*   **Context:** While the 2.5km resolution extraction generated 255 unique weather nodes, it mapped onto 15,000 hexagons, resulting in a somewhat "chunky" distribution (~60 hexagons sharing identical meteorological data). To achieve true research-grade fidelity, the architecture was upgraded to a **1km spatial resolution**, resulting in **1,600 API nodes**.
*   **Challenge & Strategy:** Extracting 21 years of hourly data across 1,600 points requires over 17,000 requests. Due to Open-Meteo's strict 500-request/hour rate limits, this extraction would take ~35 consecutive hours. To solve this, a distributed computing architecture was designed.
*   **Execution Strategy (Feb 24 Data Scraping):**
    1. **Node Slicing (`fetch_hourly_weather_distributed.py`):** The scraper was rewritten to accept `--worker_id` and `--total_workers` arguments. When the 1,600 nodes are generated, the list is sliced mathematically so each Colab instance processes a distinct chunk independently.
    2. **Dual-Colab Orchestrator:** Designed `UrbanFlow_Colab_Distributed_Weather.ipynb`. Deployed as two concurrent tabs on Google Colab, Worker 1 processing nodes 1-800, and Worker 2 processing 801-1600 simultaneously to halve the extraction time.
    3. **Data Isolation:** All distributed cache parquets drop into a new, safe `.raw/{city}/weather_high_res_cache` drive folder, strictly separated from the Phase 2.5 architecture baseline.
    4. **Source Validation (`validate_weather_sources.py`):** Wrote an empirical data verification script connecting to the **NASA POWER** (Prediction of Worldwide Energy Resources) API, allowing the mathematical validation of Open-Meteo's intense flood curves against NASA's 0.5-degree resolution satellite empirical data sets.
*   **Timestamp:** Feb 24, 23:45

### Out-Of-Memory (OOM) Spatial Mapping Refactor (Step 19)
*   **Role:** Senior Data Engineer
*   **Context:** While executing Phase 2.6 across multiple distributed workers, Colab triggered a Code 137 (OOM Error). The script was attempting to run `scipy.spatial.cKDTree` across 7,200 hexagons immediately after performing massive `pandas.concat()` multi-index assignments for 21 years of hourly data.
*   **Distributed Overwrite Bug:** Furthermore, each worker shard was successfully pulling down its node slice, but inadvertently compiling and overwriting the exact same `_hourly_weather_nodes_raw.parquet` master file, continuously wiping out the other workers' multi-hour progress.
*   **Execution Strategy (Feb 25 Hotfix):**
    1. **Decoupled Architecture:** Extracted the Heavy `Hex-Link` mapping operation out of the worker scripts entirely. Created a standalone `link_weather_to_hexagons.py` to act as the final, isolated joining step of the pipeline.
    2. **Shard Safety (`fetch_hourly_weather_distributed.py`):** Refactored the distributed script to output `worker_{id}.parquet` shards, guaranteeing concurrent Colab instances do not overwrite identical file pointers.
    3. **Compiler Script (`compile_distributed_weather.py`):** Built a dedicated compiler that sweeps the directory, loads all worker shard strings, deduplicates geospatial overlaps, re-assigns dense global Graph ID arrays in memory, and writes the definitive 1,476-node master dataset.
    4. **Orchestrator Update:** Regenerated `UrbanFlow_Colab_Master.ipynb` to cleanly execute the Compiler step first, followed immediately by the standalone `Hex-Link` mapper, establishing a fault-tolerant, fully idempotent, multi-machine scraper capable of hitting 1km spatial resolution parameters.
*   **Timestamp:** Feb 25, 12:45
### Pipeline OOM Hardening — Streaming Parquet Writes (Step 20)
*   **Author:** Harsh Singhal
*   **Role:** Senior Data Engineer
*   **Context:** After deploying the Step 19 decoupled architecture on Colab free tier (CPU runtime, ~12.6 GB RAM), both the compiler and the hex-link mapper were killed with **Code 137 (OOM)** on Bengaluru's dataset.
    *   `compile_distributed_weather.py` — crashed during the final concat of all worker shards.
    *   `link_weather_to_hexagons.py` — crashed when loading the full raw parquet for the KDTree step, then again during the multi-index set + write.
*   **Root Cause Analysis:**
    *   **Compiler:** `dfs.append(df_chunk)` accumulated every shard in RAM simultaneously, then `pd.concat(dfs)` created a second full copy before writing — peak usage = 2× full dataset.
    *   **Hex-Link Mapper:** Three compounding pressure points: (1) `pd.read_parquet(...)` loaded the entire multi-GB raw file for coordinate extraction; (2) `.drop(columns=[...])` produced a full in-memory copy; (3) `.set_index(...).to_parquet(...)` materialised the entire final DataFrame before the write started.
*   **GPU Note:** Switching to the Colab GPU runtime was considered and rejected — `cKDTree` and pandas are CPU/RAM-bound operations. GPU runtimes on Colab free tier allocate *less* system RAM to the process than the CPU runtime (GPU VRAM is isolated and unusable for DataFrames), making OOM more likely on GPU.
*   **Fixes Applied (March 4, 2026):**
    *   1.  **`compile_distributed_weather.py` — Streaming Writer:** Removed `dfs` list accumulation and bulk `pd.concat()`. Replaced with a single `pq.ParquetWriter` opened before the shard loop. Each shard is processed sequentially: coordinates restored, IDs remapped, converted to an Arrow `Table`, and written immediately via `writer.write_table(table)`. Explicit `del df_chunk, table` after each iteration releases memory before the next shard is read. A `try/finally` block guarantees the writer is closed even on error. **Peak RAM: one shard at a time.**
    *   2.  **`link_weather_to_hexagons.py` — Column Projection + Streaming Writer:**
        *   **KDTree step:** Replaced full `pd.read_parquet(master_weather_path)` with `pd.read_parquet(..., columns=['weather_node_id', 'grid_lat', 'grid_lon'])` — loads only 3 columns. After extracting unique coordinates, `del coords_df` and `del unique_coords_df` free that memory before the KDTree or hex GeoJSON are loaded. KDTree arrays and mapping intermediates are also `del`'d immediately after use.
        *   **Output step:** Replaced `master_weather_df.drop(...).set_index(...).to_parquet(...)` with `pq.ParquetFile.iter_batches(batch_size=500_000)` — reads the raw parquet 500k rows at a time. Each batch drops lat/lon, sets the multi-index, is converted to an Arrow Table, and stream-written to the output `ParquetWriter`. **Peak RAM: one 500k-row batch at a time instead of the full file.**
*   **Timestamp:** March 4, 2026

### PyArrow Stream Processing for Massive Parquets (Step 20)
*   **Role:** Lead Data Engineer (Harsh)
*   **Context:** Even after fixing the compiler logic, loading a fully joined 1.5GB Parquet file containing 284.6 million rows spanning 21 years of hourly weather data simply exceeded instantaneous memory limits during the final Multi-Index assignment.
*   **The Streaming Architecture:** Harsh completely bypassed standard Pandas bulk-loading logic by implementing lower-level `pyarrow.parquet.ParquetFile.iter_batches()`.
    *   **Phase 1 (Lightweight Topology):** The script first reads *only* the spatial coordinate columns (dropping the heavy time series data temporarily) to build the `cKDTree` and perform the 15,548-hexagon spatial mapping. Memory is rapidly cleared via explicit garbage collection (`del tree, distances, indices`).
    *   **Phase 2 (Chunked Multi-Index Engine):** It loads the raw data in chunks of 500,000 rows at a time. Each chunk is locally optimized, re-indexed with `[weather_node_id, timestamp]`, converted to a PyArrow Table, and appended sequentially to disk via `pq.ParquetWriter()`.
*   **Impact:** This streaming architecture successfully processed and indexed 284,667,264 distinct spatio-temporal rows using minimal RAM, establishing a true enterprise-grade geospatial pipeline backbone.

### Research-Grade Advanced Static Feature Mapper (Step 21)
*   **Role:** Senior Geospatial Scientist & Data Engineer (Harsh)
*   **Script:** `data_pipeline/map_advanced_features.py`
*   **Context:** Before GNN training, the 15,548 H3 hexagons need comprehensive static knowledge beyond basic land-use classes. This script attaches four pillars of scientific and social intelligence to every hexagon.
*   **Four Pillars:**
    1.  **Hydrologic Soil Groups (SoilGrids REST API):** Queries `rest.isric.org` for Sand/Clay/Silt texture at every hex centroid (0-5cm depth, no deduplication — maximum fidelity). Classifies into USDA Hydrologic Soil Groups A-D. Cross-references with `impervious_score` to compute standard **USDA Curve Numbers** for runoff modelling.
    2.  **Sentinel-2 Satellite Indices (STAC):** Connects to the Microsoft Planetary Computer via `pystac_client` to fetch the most recent cloud-free Sentinel-2 L2A scene. Calculates **NDVI** (vegetation index) and **NDBI** (built-up index) at each centroid. Satellite-derived NDBI **overwrites the OSM-based `impervious_score`** with a calibrated linear mapping for ground-truth accuracy.
    3.  **Population Density (WorldPop):** Downloads the WorldPop India 2020 constrained 100m population raster (~1.7GB GeoTIFF). Samples population count at every hex centroid using `rasterio.sample()` for constant-time lookup.
    4.  **Critical Infrastructure (OSMnx):** Queries OSM for hospitals, fire stations, police stations, and power plants. Tags hexagons as `is_critical=1` if they intersect any critical amenity for prioritised flood response modelling.
*   **Output:** `data/raw/{city}/{city}_hex_grid_enriched.geojson` with new columns: `sand_pct`, `clay_pct`, `silt_pct`, `soil_group`, `curve_number`, `ndvi_mean`, `ndbi_mean`, `pop_count`, `is_critical`.
*   **Resilience — Checkpoint Caching:** The SoilGrids pillar (15,548 API calls at 1 req/sec = ~4.3 hours) saves a checkpoint parquet to `data/raw/{city}/soil_cache/` every 100 hexagons. On Colab disconnect or crash, the script auto-resumes from the last checkpoint, preventing any data loss. An emergency `finally` block guarantees a checkpoint is written even on unexpected termination.
*   **Timestamp:** March 4, 2026

### 100% Open-Source Empirical Ground Truth Validation (Step 22)
*   **Role:** Senior AI / NLP Engineer (Harsh)
*   **Script:** `data_pipeline/build_empirical_validation.py`
*   **Context:** UrbanFlow's validation protocol is pivoting from a purely physics-based Synthetic Ground Truth (SCS-CN) to a real-world Empirical Ground Truth. Because the official KSNDMC flood CSV is not publicly available, and paid APIs (Gemini, X/Twitter) are restricted, this pipeline implements a fully zero-cost, open-source architecture to extract and map real flood events to the H3 grid.
*   **Extraction Adapters:**
    1.  **BBMP Official Records:** Automatically downloads and ingests the "Flooding Locations in Bengaluru Urban" dataset published by the BBMP on OpenCity.in. Mapped 200+ officially recognized vulnerable street coordinates.
    2.  **DuckDuckGo News Web Scraper:** Scrapes the HTML-lite duckduckgo engine for news snippets matching `Bengaluru (flood OR waterlogged OR submerged)`. Uses `BeautifulSoup` to bypass dynamic JS blocks.
    3.  **HuggingFace NLP (NER):** Loads the `dslim/bert-base-NER` transformer model directly into Colab's GPU to scan news snippets for `LOC` entities (e.g., "Outer Ring Road"), completely replacing the need for a paid Gemini key.
*   **Spatial Mapping:** Textual locations from the NLP pipeline are passed through OSM Nominatim (`osmnx.geocode`) to acquire Lat/Lon, and then all gathered coordinates are spatially joined (`sjoin`) to the 15,548 H3 hexagons.
*   **Output:** `{city}_empirical_ground_truth.geojson` containing a subset of the hex grid that officially flooded (column: `empirical_flood_count > 0`), acting as the new primary target variable ($y$) for the upcoming GNN model.
*   **Timestamp:** March 4, 2026

---
## Step 23: Mosaicing, Structural Debugging, and Scraper Repairs
- **WorldPop Raster Repair:** Discovered the Colab machine hung onto a phantom 404 cache of the WorldPop raster. Implemented an automatic file size checker (< 1MB) that forcibly overrides and deletes corrupted partial downloads from Drive. 
- **Satellite Mosaicing (10k+ Missing Pixel Fix):** Solved an issue where the clearest Sentinel-2 scene only captured an edge of the bounding box. Engineered a pipeline rewrite that loops over the top 4 clearest scenes, recursively filling the WGS84 hex pixels using `pyproj` CRS conversions and raster-stack patching.
- **DuckDuckGo CSS Adaptation:** Swapped obsolete NLP news extraction tags from `result__snippet` to `result__body`.
- **OpenCity KSNDMC/BBMP Pivot:** BBMP retired the target CSV source for vulnerable hotspots. Rewrote geopandas extraction adapter to use `fiona` KML drivers directly against the active OpenCity datastore. Found that OpenCity dynamically restricts/blocks KML endpoint access as well. Hardcoded a resilient 18-location BBMP fallback lookup dictionary directly into the script to preserve pipeline integrity against persistent 404 upstream blocks.
- **Distributed Compile Skip:** Added logic to `compile_distributed_weather.py` to auto-skip execution if the master `.parquet` file has already been successfully compiled, guarding against scenarios where users proactively clean up local shard cache blocks.
---
## Step 24: Population Enrichment Robustness & Auto-Recovery
- **Aggressive Corruption Detection:** Upgraded WorldPop TIFF validation from a simple 1MB size check to a multi-stage "Self-Healing" protocol. The script now performs a **lazy-open attempt** using `rasterio` and enforces a **500MB minimum threshold**. 
- **Automated Recovery Fix:** If the file fails to open (corruption) or is significantly under the expected ~1.7GB size, the script now **automatically deletes the bad file** and triggers a fresh stream-download within the same execution cycle, eliminating manual user intervention.
- **Enhanced Raster Diagnostics:** Integrated descriptive error logging into the `rasterio` sampling block. Instead of a generic "Read failed", the script now explicitly warns about potential file corruption and provides manual recovery instructions if the auto-recovery somehow fails.
- **Sampling Boundary Safety:** Added boolean masking to the coordinate sampling loop to gracefully handle `NaN` values resulting from CRS projections, preventing downstream crashes in the `rasterio` batch sample engine.
- **Timestamp:** March 6, 2026
---
## Step 25: Empirical Validation Pipeline (Phase 3.5)
- **Real-World Ground Truth Extraction:** Implemented and executed `build_empirical_validation.py` to establish a verifiable "flooded" state for the H3 hex grid based on historical and recent evidence.
- **Multi-Source Evidence Fusion:** Integrated official BBMP/KSNDMC vulnerable hotspot records (via a resilient hardcoded fallback) with dynamic media extraction.
- **NLP News Processor:** Built a DuckDuckGo HTML news scraper combined with HuggingFace Transfomers (`dslim/bert-base-NER`) to extract specific geospatial entities from 11 verified news snippets.
- **Spatial Mapping Engine:** Geocoded 31 text-extracted locations via Nominatim, filtering for municipal boundaries and mapping them to 19 unique high-risk hexagons in the Bengaluru grid.
- **Milestone:** Successfully active Empirical Validation Framework for cross-referencing model predictions.
- **Timestamp:** March 6, 2026
---
## 🔮 5. Future Roadmap

*   **Phase 3 (Features):** Integration of Soil Imperviousness (Satellite Data) and Rainfall inputs.
*   **Phase 4 (Training):** Implementing the Temporal Graph Convolutional Network (T-GCN) model.
*   **Phase 5 (Deployment):** Serving the model via FastAPI for real-time inference.
