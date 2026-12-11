# ð UrbanFlow: Developer Diary & Work Log



**Use Case:** Spatio-Temporal Graph Neural Network for Urban Flood Prediction  

**Last Updated:** April 15, 2026



---



## ð¥ Team & Roles



| Role | Member | Responsibilities |

| :--- | :--- | :--- |

| **Lead Data Engineer & ML Architect** | **Harsh Singhal** | Backend Architecture, Data Pipelines, GNN Model, Hardware Optimization |

| **Frontend Developer & UI/UX** | **Parinita** | React Interface, Mapbox/Deck.gl Visualization, User Experience |



---



## ðï¸ 1. Project Overview



**Mission:** To build a robust, Spatio-Temporal Graph Neural Network (ST-GNN) capable of predicting urban flood risk at a hyper-local level.



**Core Innovation:** Unlike traditional hydrological models that rely on slow, computationally expensive Partial Differential Equations (PDEs), **UrbanFlow** leverages Graph Neural Networks (GNNs) to learn the physics of water flow across complex urban topographies. This enables near **real-time inference** suitable for emergency response scenarios.



---



## ð ï¸ 2. Technology Stack (Selected by Harsh)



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



## ð 3. Architectural Decision Record (ADR) - Executed by Harsh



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

    *   **Resolution 9:** Harsh selected Resolution 9 (~0.1kmÂ² area, ~174m edge length) as the "Goldilocks" zoneâfine enough to capture street-level flooding, but coarse enough to keep the graph size manageable (7kâ15k nodes per city).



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



## ð 4. Implementation Log (Code by Harsh)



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

    3.  Constructs the **Graph Topology**: An edge exists from Hex A â Hex B if and only if:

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

        *   If the target files (`.parquet`/`.geojson`) already exist, it prints `âª CACHED` and gracefully skips the process, preventing redundant extraction and saving hours of cloud compute time.

*   **Timestamp:** Feb 21, 22:55



### Research-Grade Spatial Weather Engine (Step 16)

*   **Role:** Senior Data Engineer

*   **Object:** `data_pipeline/fetch_hourly_spatial_weather.py`

*   **Context:** A single weather coordinate is insufficient for modeling flood dynamics across a 700kmÂ² metropolitan area like Bengaluru. We need localized rainfall variance.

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

    5.  **OSMnx 2.0 Coordinate Mapping:** Fixed a critical bug where `ox.features_from_bbox` was receiving coordinates in the legacy `(north, south, east, west)` format. OSMnx 2.0+ silently requires `(left, bottom, right, top)` format. The mismatched bounds caused an infinite subdivision loop by accidentally requesting a 50-million kmÂ² bounding box spanning from India to Africa.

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

### Pipeline OOM Hardening â Streaming Parquet Writes (Step 20)

*   **Author:** Harsh Singhal

*   **Role:** Senior Data Engineer

*   **Context:** After deploying the Step 19 decoupled architecture on Colab free tier (CPU runtime, ~12.6 GB RAM), both the compiler and the hex-link mapper were killed with **Code 137 (OOM)** on Bengaluru's dataset.

    *   `compile_distributed_weather.py` â crashed during the final concat of all worker shards.

    *   `link_weather_to_hexagons.py` â crashed when loading the full raw parquet for the KDTree step, then again during the multi-index set + write.

*   **Root Cause Analysis:**

    *   **Compiler:** `dfs.append(df_chunk)` accumulated every shard in RAM simultaneously, then `pd.concat(dfs)` created a second full copy before writing â peak usage = 2Ã full dataset.

    *   **Hex-Link Mapper:** Three compounding pressure points: (1) `pd.read_parquet(...)` loaded the entire multi-GB raw file for coordinate extraction; (2) `.drop(columns=[...])` produced a full in-memory copy; (3) `.set_index(...).to_parquet(...)` materialised the entire final DataFrame before the write started.

*   **GPU Note:** Switching to the Colab GPU runtime was considered and rejected â `cKDTree` and pandas are CPU/RAM-bound operations. GPU runtimes on Colab free tier allocate *less* system RAM to the process than the CPU runtime (GPU VRAM is isolated and unusable for DataFrames), making OOM more likely on GPU.

*   **Fixes Applied (March 4, 2026):**

    *   1.  **`compile_distributed_weather.py` â Streaming Writer:** Removed `dfs` list accumulation and bulk `pd.concat()`. Replaced with a single `pq.ParquetWriter` opened before the shard loop. Each shard is processed sequentially: coordinates restored, IDs remapped, converted to an Arrow `Table`, and written immediately via `writer.write_table(table)`. Explicit `del df_chunk, table` after each iteration releases memory before the next shard is read. A `try/finally` block guarantees the writer is closed even on error. **Peak RAM: one shard at a time.**

    *   2.  **`link_weather_to_hexagons.py` â Column Projection + Streaming Writer:**

        *   **KDTree step:** Replaced full `pd.read_parquet(master_weather_path)` with `pd.read_parquet(..., columns=['weather_node_id', 'grid_lat', 'grid_lon'])` â loads only 3 columns. After extracting unique coordinates, `del coords_df` and `del unique_coords_df` free that memory before the KDTree or hex GeoJSON are loaded. KDTree arrays and mapping intermediates are also `del`'d immediately after use.

        *   **Output step:** Replaced `master_weather_df.drop(...).set_index(...).to_parquet(...)` with `pq.ParquetFile.iter_batches(batch_size=500_000)` â reads the raw parquet 500k rows at a time. Each batch drops lat/lon, sets the multi-index, is converted to an Arrow Table, and stream-written to the output `ParquetWriter`. **Peak RAM: one 500k-row batch at a time instead of the full file.**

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

    1.  **Hydrologic Soil Groups (SoilGrids REST API):** Queries `rest.isric.org` for Sand/Clay/Silt texture at every hex centroid (0-5cm depth, no deduplication â maximum fidelity). Classifies into USDA Hydrologic Soil Groups A-D. Cross-references with `impervious_score` to compute standard **USDA Curve Numbers** for runoff modelling.

    2.  **Sentinel-2 Satellite Indices (STAC):** Connects to the Microsoft Planetary Computer via `pystac_client` to fetch the most recent cloud-free Sentinel-2 L2A scene. Calculates **NDVI** (vegetation index) and **NDBI** (built-up index) at each centroid. Satellite-derived NDBI **overwrites the OSM-based `impervious_score`** with a calibrated linear mapping for ground-truth accuracy.

    3.  **Population Density (WorldPop):** Downloads the WorldPop India 2020 constrained 100m population raster (~1.7GB GeoTIFF). Samples population count at every hex centroid using `rasterio.sample()` for constant-time lookup.

    4.  **Critical Infrastructure (OSMnx):** Queries OSM for hospitals, fire stations, police stations, and power plants. Tags hexagons as `is_critical=1` if they intersect any critical amenity for prioritised flood response modelling.

*   **Output:** `data/raw/{city}/{city}_hex_grid_enriched.geojson` with new columns: `sand_pct`, `clay_pct`, `silt_pct`, `soil_group`, `curve_number`, `ndvi_mean`, `ndbi_mean`, `pop_count`, `is_critical`.

*   **Resilience â Checkpoint Caching:** The SoilGrids pillar (15,548 API calls at 1 req/sec = ~4.3 hours) saves a checkpoint parquet to `data/raw/{city}/soil_cache/` every 100 hexagons. On Colab disconnect or crash, the script auto-resumes from the last checkpoint, preventing any data loss. An emergency `finally` block guarantees a checkpoint is written even on unexpected termination.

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

## Step 26: PathGuard & Environment Pre-Flight Utilities

- **Role:** Lead Data Engineer (Harsh)

- **New Files:** `utils/path_manager.py`, `utils/env_check.py`

- **PathGuard:** Singleton class wrapping all file I/O to guarantee no script writes outside the allowed data root (`UrbanFlow_Data/`). Raises `PathGuardError` on escape attempts. Auto-detects Colab vs server vs local environments.

- **Env Check:** Automated pre-flight checklist validating CUDA availability, RAM budget, critical library imports, and `smoke_mode` support. When `smoke_mode: true` is set in `cities.yaml`, all temporal loops are capped to January 2004 for rapid end-to-end pipeline testing.

- **Timestamp:** March 11, 2026

---

## Step 27: SCS-CN Hydrologic Hazard Engine (Phase 5)

- **Role:** Lead Data Engineer & Hydrologic Modeller (Harsh)

- **Script:** `data_pipeline/hazard_engine.py`

- **Context:** Translates raw meteorological rainfall and soil moisture into physically grounded standing-water hazards using the USDA Soil Conservation Service Curve Number (SCS-CN) method.

- **Physics Pipeline (per-year, streaming):**

    1. **Dynamic Retention (S):** Scales the static Curve Number using hourly soil moisture to model saturated-soil runoff amplification.

    2. **Initial Abstraction (Ia):** `Ia = 0.2 Ã S` â rain intercepted by canopy, evaporation, and surface depressions.

    3. **SCS-CN Runoff (Q):** Non-linear formula `Q = (P - Ia)Â² / (P - Ia + S)` when `P > Ia`, else 0.

    4. **Residual Decay:** Standing water accumulation with municipal drain clearance: `W_t = clamp(Î» Ã W_{t-1} + Q_t, 0, 500)`.

    5. **Binary Labels:** 95th-percentile threshold generates weak flood training labels.

- **Memory Safety:** Processes year-by-year with explicit `gc.collect()` between years.

- **Timestamp:** March 11, 2026

---

## Step 28: ST-GNN Model Architecture (Phase 7)

- **Role:** ML Architect (Harsh)

- **Script:** `model_training/models.py`

- **Architecture:** `UrbanFlowSTGNN` â a multi-headed Spatio-Temporal Graph Neural Network:

    - **SpatialBlock:** 2-layer GCNConv (or GATv2Conv with slope-weighted edge attention), LayerNorm, ELU activation.

    - **TemporalBlock:** 2-layer GRU with 6-hour sliding window capturing antecedent moisture accumulation.

    - **Multi-Head Outputs:**

        1. Classification Head (Sigmoid) â binary flood probability

        2. Hazard Head (Linear) â standing water depth in mm

        3. Risk Head (Linear) â human-impact score

        4. Graph Head (Mean Pool) â city-wide flooded-hex count

- **Custom Loss (`UrbanFlowLoss`):** Combined weighted BCE (pos_weight=20 to punish missed floods) + MSE (hazard regression) + MSE (risk) + 0.1ÃMAE (graph-level).

- **Timestamp:** March 11, 2026

---

## Step 29: Training Pipeline & Expanding-Window CV

- **Role:** ML Engineer (Harsh)

- **Script:** `model_training/train_gnn.py`

- **Tensor Construction:** Builds PyG data bundles from static features, directed adjacency, slope edge weights, and 21-year hourly dynamic weather.

- **Expanding-Window Cross-Validation (Step 60):** Strictly temporal â no random K-fold to prevent future-to-past data leakage. Example folds: Train 2004-2012 â Val 2013-2014; Train 2004-2014 â Val 2015-2016.

- **Reproducibility:** Explicit `torch.manual_seed()`, `numpy.random.seed()`, `cudnn.deterministic = True`.

- **Artifact Export:** Model weights (`model.pt`), metrics (`metrics.json`), config snapshot (`config_snapshot.yaml`), all under `experiments/model_outputs/{source}/{run_id}/`. Never overwrites previous runs.

- **Smoke Mode:** `--smoke` flag caps to 200 timesteps for quick shape/logic validation.

- **Timestamp:** March 11, 2026

---

## Step 30: Experiment Suite & Master Notebook Rewrite

- **Role:** Senior Data Engineer (Harsh)

- **Experiment Script:** `experiments/run_experiments.py`

    - **Source Comparison (Step 62):** Trains identical models on Open-Meteo vs IMERG labels.

    - **Feature Ablation (Step 63):** GCN vs GATv2 spatial block comparison.

    - **Hazard Sensitivity (Step 64):** Sweeps decay factor Î» â {0.60, 0.75, 0.85}; re-generates hazard labels and retrains.

    - **Extreme Event Evaluation (Step 65):** 99th-percentile 24h rainfall recall on 2022-2025 holdout.

- **Master Notebook Rewrite:** `UrbanFlow_Colab_Master.ipynb`

    - **Drive-Only Storage:** Hard requirement â raises `RuntimeError` if Drive is not mounted.

    - **Server Jupyter Support:** Works on Colab (native `drive.mount()`) and server Jupyter (rclone pre-mount).

    - **Data Staging:** Cell 4 copies required data from Drive â fast local `/tmp/urbanflow_local/` before GPU training. Cell 6 syncs results back to Drive.

    - **Compute Annotations:** Every task tagged ð¢ CPU-Light / ð¡ CPU-Heavy / ð´ GPU.

    - **Crash-Recovery:** `logs/run_state.json` tracks completed steps; resumes on disconnect.

- **Timestamp:** March 11, 2026

---

## Step 31: Model Interpretability & Uncertainty (Phase 7.5)

- **Role:** ML Architect (Harsh)

- **Feature:** Uncertainty Quantification (UQ) via Monte Carlo Dropout.

- **Implementation:** Updated `InferenceService` to support multiple forward passes with dropout active (`model.train()`). Returns mean flood probability and a standard deviation "Uncertainty Score" per hexagon.

- **Feature:** Explainable AI (XAI) via Integrated Gradients.

- **Implementation:** Integrated `captum` library into `InferenceService`. Uses a model forward wrapper to calculate feature attributions, identifying which specific hourly rainfall patterns contributed most to a predicted flood.

- **Timestamp:** March 16, 2026

---

## Step 32: Data Pipeline Reliability & GEE Fixes

- **Role:** Senior Data Engineer (Harsh)

- **Reliability:** Created `utils/retry_utils.py` providing an exponential backoff decorator with jitter. Applied to SoilGrids, Sentinel-2 (STAC), and IMERG (GEE) fetchers to handle transient 429/500 API errors.

- **GEE Fix:** Resolved `ValueError` in `fetch_imerg_weather.py` by correctly traversing the `cities:` key in `cities.yaml`.

- **Idempotency:** Hardened `compile_distributed_weather.py` to skip processing if the final master parquet already exists, preventing crashes during pipeline restarts where intermediate shards were deleted.

- **Timestamp:** March 16, 2026

---

## Step 33: Notebook Specialization & Selective Fetching

- **Role:** Senior Data Engineer (Harsh)

- **Architecture:** Split monolithic notebook into `UrbanFlow_Extraction_Colab.ipynb` (Phases 1-6) and `UrbanFlow_Training_Server.ipynb` (Phases 7-8).

- **Selective Fetching:** Implemented `rclone copy` logic in the Training notebook to pull only required model inputs (enriched grid, edges, weather, hazards) from Drive. Eliminates the need for slow FUSE mounts on remote Jupyter servers.

- **Bug Fix:** Fixed `NameError: name 'sys' is not defined` in Colab environment check cells.

- **Timestamp:** March 16, 2026

---

## Step 34: GEE Subprocess Auth Fix

- **Role:** Senior Data Engineer (Harsh)

- **Problem:** `ee.Authenticate()` crashed when called from a background subprocess in Colab.

- **Fix:** Refactored auth flow. Added an interactive GEE auth cell to the Master Extraction notebook to persist credentials. Updated `fetch_imerg_weather.py` to use a non-interactive `init_gee()` that leverages existing environment credentials.

- **Timestamp:** March 16, 2026

---

## Step 35: GEE Batching & Pipeline Memory Hardening

- **Role:** Senior Data Engineer (Harsh)

- **GEE Batching (Step 37):** Refactored `fetch_imerg_weather.py` to use monthly temporal loops and spatial hexagon chunks (2,000 hexes). This resolved "User memory limit exceeded" and "Computation timed out" errors in Google Earth Engine.

- **IMERG V07 Update:** Switched from deprecated V06 to NASA GPM IMERG V07 and updated the calibrated precipitation band mapping.

- **Hazard Engine (Step 43) Memory Fix:** Implemented a memory-safe subsampling method for calculating the 95th-percentile flood threshold in `hazard_engine.py`, preventing OOM crashes on multi-year, high-resolution datasets.

- **CRS Accuracy:** Standardized centroid calculation by projecting to EPSG:3857 before computing centers in all spatial scripts, suppressing inaccurate geographic CRS warnings.

- **Conflict Resolution:** Repaired corrupted git merge markers in `link_weather_to_hexagons.py` and optimized it for chunked Parquet processing.

- **Notebook Fix:** Updated `UrbanFlow_Extraction_Colab.ipynb` to correctly pass the GEE `PROJECT_ID` to background subprocesses.

- **Timestamp:** March 18, 2026

---

## Step 37 & 43: Temporal Chunking & Disk-Based Caching (Hotfix)

- **Role:** Lead Data Engineer (Harsh)

- **Context:** Large-scale metropolis extractions (15.5k hexagons Ã 21 years) triggered persistent OOM errors in GEE (Step 37) and local RAM (Step 43).

- **IMERG Fetch Refactor (Step 37):**

    - **Server-Side Aggregation:** Refactored GEE logic to perform hourly rainfall aggregation directly on Google's servers. This halved the memory footprint and resolved the "User memory limit exceeded" error.

    - **Parallel Multi-Window Fetch:** Implemented `concurrent.futures.ThreadPoolExecutor` to fire 5 simultaneous GEE requests. Increased batch window to **7 days (Weekly)**.

    - **Performance:** Achieved a documented **20x speedup** compared to the original serial implementation.

    - **Resumable Cache:** Granular chunk-level `.temp/` shards enable fault-tolerant resumes.

- **Pipeline UI/UX Overhaul:**

    - **Interactive Progress:** Integrated `tqdm` bars across all extraction and training steps (IMERG, Hazard, GNN Training, OSM Mapping, WorldPop).

    - **Notebook Integration:** Engineered a custom real-time progress renderer in `UrbanFlow_Extraction_Colab.ipynb` and `UrbanFlow_Training_Server.ipynb` using `IPython.display`.

    - **Smoke Mode Toggle:** Added a global `USE_SMOKE_MODE` flag for easy pipeline testing.

- **Timestamp:** March 19, 2026

---

## ð® 5. Future Roadmap



*   **IMERG Integration (Step 37):** Fetch NASA GPM IMERG satellite rainfall via Google Earth Engine API for dual-source experimentation.
*   **Multi-City Transfer:** Extend pipeline to Mumbai, Chennai, Delhi, Hyderabad using the config-driven architecture.
*   **Deployment:** Serve trained model via FastAPI for real-time inference with the React + Mapbox frontend.

---
## Step 38-45: Multi-City Expansion, IMERG Hardening, Hazard Reliability, and Jupyter Server Stabilization
- **Role:** Senior Data Engineer (Harsh)
- **Context:** Bengaluru extraction exposed several production blockers: Google Earth Engine transport warnings, weather parquet schema mismatches, hazard-engine OOM kills during label generation, and unstable execution in the remote Jupyter training notebook. At the same time, the pipeline had to be generalized for Mumbai and for city-specific resumability.
- **Config and Multi-City Notebook Updates:**
    - Added **Mumbai** to `configs/cities.yaml` with a validated bounding box.
    - Parameterized the notebooks around `TARGET_CITY` instead of hardcoded `bengaluru` strings.
    - Switched notebook state files to **city-specific** paths so Mumbai and Bengaluru cannot accidentally share completion state.
    - Updated notebook experiment commands and hazard-path expectations to use city-specific directories.
    - Reworked the extraction notebooks so **IMERG is optional and deferred until after the first Open-Meteo baseline training run**, preventing IMERG download time from blocking initial model iteration.
- **IMERG / GEE Reliability Hardening (Step 37):**
    - Added explicit `httplib2.Http(timeout=...)` construction during Earth Engine initialization.
    - Patched the `google_auth_httplib2` request path used during token refresh to suppress repeated per-request timeout warnings in long IMERG runs.
    - Set an explicit Earth Engine request deadline and added the missing Earth Engine dependency to `requirements.txt`.
    - Result: IMERG fetches now initialize with a transport aligned to the older httplib2-backed GEE client stack used in Colab and server runtimes.
- **Hazard Engine Schema and Memory Fixes (Step 43):**
    - Refactored `data_pipeline/hazard_engine.py` and `model_training/train_gnn.py` to correctly load the new **relational weather format** (`weather_nodes` + `hex_weather_mapping`) instead of assuming a flat weather matrix with direct `timestamp` / `hex_id` columns.
    - Restored parquet index metadata safely, joined node-level weather to hexagons, and moved hazard outputs to **city-specific** directories under `data/hydrologic_components/{city}/{source}/`.
    - Hardened dynamic matrix construction with numeric coercion, duplicate-safe `pivot_table(..., aggfunc='first')`, and a NumPy-based soil-moisture forward-fill path after pandas `fillna(..., method='ffill')` / `.ffill()` triggered compatibility failures.
    - Parallelized hazard generation **by year** using `ProcessPoolExecutor`, with configurable worker count and conservative defaults for Colab memory budgets.
    - Added append-only runtime logging to `hazard_runtime_log.jsonl`, then extended it with **run-specific logs** under `hazard_runtime_logs/` so every retry gets its own preserved execution trace without overwriting prior records.
    - Replaced the label-generation overwrite pass with a **streaming Parquet batch writer**. This eliminated the final OOM / Code 137 failure that occurred after all yearly hazard parquets had already been generated.
- **Training Notebook and Server Jupyter Fixes:**
    - Repaired `UrbanFlow_Training_Server.ipynb` so it detects the current repo correctly on a Jupyter server instead of assuming a nested clone path.
    - Fixed restart-sensitive cells that were breaking after `%pip` / kernel resets, including the `NameError: sys is not defined` path in the environment pre-flight cell.
    - Corrected city-specific selective fetch paths for hazards and replaced the broken Drive sync cell with direct `rclone` copy operations.
    - Added a **persistent virtual environment** at `.venvs/urbanflow-training-server` so the training notebook no longer reinstalls dependencies on every run. The notebook now caches installs using a lightweight stamp file and runs environment checks and training subprocesses through the venv interpreter.
- **Timestamp:** March 22, 2026

---
## Step 46: Training Venv Kernel Registration & PyG Binary Wheel Fix
- **Role:** Senior Data Engineer (Harsh)
- **Context:** The first venv integration for `UrbanFlow_Training_Server.ipynb` correctly isolated subprocesses, but two practical issues remained on the remote Jupyter server:
    - The notebook kernel itself was still often attached to the base Python environment, making it appear that the venv was "not working."
    - PyTorch Geometric extension installs (`torch_scatter`, etc.) fell back to source builds because the notebook was hardcoding `cu121` instead of deriving the actual CUDA tag from the installed PyTorch build.
- **Fixes Applied:**
    - Registered a dedicated Jupyter kernel directly from the venv (`Python (UrbanFlow Training Server)`) and made the notebook print both the current kernel interpreter and the venv interpreter so mismatches are explicit.
    - Updated the install cell to compute the correct PyG wheel index from `torch.__version__` and `torch.version.cuda` instead of assuming all GPU hosts use CUDA 12.1.
    - Switched the PyG install command to the official binary-only package set (`pyg_lib`, `torch_scatter`, `torch_sparse`, `torch_cluster`, `torch_spline_conv`, `torch_geometric`) so pip does not silently attempt expensive and failure-prone source builds when a matching wheel is available.
- **Impact:** The server notebook now exposes a real venv-backed kernel to Jupyter and installs PyTorch Geometric using the correct prebuilt wheel channel for the actual Torch/CUDA combination.
- **Timestamp:** March 22, 2026

---
## Step 47: Env-Check Failure Visibility & UTF-8 Subprocess Hardening
- **Role:** Senior Data Engineer (Harsh)
- **Context:** After the venv and PyG wheel fixes, the remote Jupyter server still surfaced an opaque `CalledProcessError` in the notebookâs environment-check cell. The subprocess wrapper was hiding the real stderr, and server locales could still cause Unicode-heavy pipeline logs to fail noisily.
- **Fixes Applied:**
    - Hardened `utils/env_check.py` so library validation now catches **all import-time exceptions**, not only `ImportError`. This prevents the pre-flight runner from crashing outright when a dependency is installed but misconfigured at import time.
    - Updated `UrbanFlow_Training_Server.ipynb` to launch the venv-backed env-check and training subprocesses with `PYTHONIOENCODING=utf-8` and `PYTHONUTF8=1`, making stdout/stderr handling deterministic on restrictive HPC/Jupyter locales.
    - Removed the blind `check=True` failure mode from the env-check notebook wrapper and replaced it with explicit stdout/stderr printing plus a clearer runtime error when the subprocess exits non-zero.
- **Impact:** The notebook now exposes the *actual* cause of environment failures instead of collapsing into an unreadable subprocess exception, and downstream training scripts inherit UTF-8-safe output settings.
- **Timestamp:** March 22, 2026

---
## Step 48: Python 3.9 Type-Annotation Compatibility Fix
- **Role:** Senior Data Engineer (Harsh)
- **Context:** The remote Jupyter server venv is running **Python 3.9**, while several shared utility files had already been updated with Python 3.10-style union type syntax using `|`. This caused imports to fail immediately during notebook pre-flight execution, even before the actual logic ran.
- **Fixes Applied:**
    - Replaced `Path | str | None` and similar union annotations with `typing.Optional` / `typing.Union` in `utils/env_check.py`, `utils/path_manager.py`, and `data_pipeline/hazard_engine.py`.
    - Preserved the underlying runtime behavior; this was a compatibility-only patch to unblock 3.9-based Jupyter and HPC environments.
- **Impact:** Shared utilities and the hazard engine can now be imported correctly on both modern Colab runtimes and older Python 3.9 server environments.
- **Timestamp:** March 22, 2026

---
## Step 49: glibc-Aware PyG Provisioning for Older Jupyter Servers
- **Role:** Senior Data Engineer (Harsh)
- **Context:** The server environment successfully loaded `torch` and `torch_geometric`, but optional PyG compiled extension wheels (`pyg_lib`, `torch_scatter`, `torch_sparse`, `torch_cluster`, `torch_spline_conv`) were linked against newer system `glibc` versions than the host provided (`glibc 2.31` on Ubuntu 20.04-class nodes). This produced repeated import warnings even though the core notebook and venv were otherwise healthy.
- **Fixes Applied:**
    - Updated `UrbanFlow_Training_Server.ipynb` to detect the host `glibc` version and switch between two install modes:
        - **`optional_extensions`** for newer hosts
        - **`core_only`** for older hosts where compiled PyG wheels are not ABI-compatible
    - Changed the install flow so `torch_geometric` is always installed, but optional compiled extensions are only installed on sufficiently new hosts.
    - Added cleanup logic to uninstall those optional extension packages on older `glibc` systems, preventing a partially broken environment from continuing to emit extension import warnings.
- **Impact:** The training notebook now provisions a stable PyG environment on older HPC/Jupyter servers by favoring the `torch_geometric` core path when binary extension wheels are not system-compatible.
- **Timestamp:** March 22, 2026

---
## Step 50: Notebook Heartbeats, Progress Streaming, and Resource Monitoring
- **Role:** Senior Data Engineer (Harsh)
- **Context:** Long-running install, fetch, sync, and training steps on the server notebook could appear stalled because subprocess output was intermittent or carriage-return based. Users also needed a quick way to see whether the CPU and GPU were actually being utilized during heavy work.
- **Fixes Applied:**
    - Added reusable notebook helpers in `UrbanFlow_Training_Server.ipynb` for:
        - one-shot resource snapshots
        - a live resource monitor panel
        - streamed subprocess execution with periodic heartbeats
    - Instrumented the venv install cell, `rclone` fetches, training execution, and sync-back steps to use the streamed command wrapper instead of silent `subprocess.run(...)` paths.
    - Enabled `rclone` progress output (`--progress --stats=10s --stats-one-line`) so file transfers show live throughput instead of appearing frozen.
    - Added CPU/RAM/GPU snapshots before and after long tasks, plus a live training monitor so GPU utilization and memory pressure are visible during model runs.
- **Impact:** The server notebook now surfaces regular âstill workingâ heartbeats and direct resource telemetry, making it much easier to distinguish genuine hangs from normal long-running work.
- **Timestamp:** March 22, 2026

---
## Step 51: rclone Verification Cell and Remote Guard
- **Role:** Senior Data Engineer (Harsh)
- **Context:** On the remote Jupyter server, it was easy to confuse the presence of the `rclone` binary with a fully configured `rclone` remote. Users needed a notebook-native way to verify both before the staged data fetch attempted to read from Drive.
- **Fixes Applied:**
    - Added a dedicated **Cell 4.5** to `UrbanFlow_Training_Server.ipynb` that:
        - verifies the `rclone` binary path
        - runs `rclone version`
        - lists configured remotes
        - explicitly tells the user when the required `gdrive` remote is still missing
    - Added a fetch-time guard so the data staging cell now fails immediately with a clear message if `gdrive` is not configured, instead of failing later in a less obvious `rclone copy` call.
- **Impact:** The notebook now separates âbinary installedâ from âremote configured,â reducing setup ambiguity on server environments.
- **Timestamp:** March 22, 2026

---
## Step 52: Dirty-Worktree Safe Notebook Startup
- **Role:** Senior Data Engineer (Harsh)
- **Context:** The server training notebook was auto-running `git pull` from inside notebook cells. As soon as the notebook itself accumulated execution metadata or local edits, the repo became dirty and later cells crashed on pull conflicts against `UrbanFlow_Training_Server.ipynb`.
- **Fixes Applied:**
    - Updated the notebookâs `ensure_repo(...)` logic to check `git status --porcelain --untracked-files=no` before attempting a pull.
    - If the repo is dirty, the notebook now **skips auto-pull with a warning** instead of raising a `CalledProcessError`.
- **Impact:** Interactive notebook execution no longer self-breaks just because the `.ipynb` file has local execution-state changes.
- **Timestamp:** March 22, 2026

---
## Step 53: Server Staging Path Fix for `data/`-Prefixed Fetches
- **Role:** Senior Data Engineer (Harsh)
- **Context:** The server training notebook stages data into `LOCAL_DATA = /tmp/urbanflow_local/data`, but the `rclone` fetch list also used fully prefixed paths such as `data/raw/...` and `data/processed/...`. Joining those directly produced incorrect local destinations under `/tmp/urbanflow_local/data/data/...`.
- **Fixes Applied:**
    - Normalized fetched relative paths in `UrbanFlow_Training_Server.ipynb` so a leading `data/` prefix is stripped before joining onto `LOCAL_DATA`.
    - Preserved the remote path format (`gdrive:UrbanFlow_Data/data/...`) while correcting the local destination to `/tmp/urbanflow_local/data/...`.
- **Impact:** Server-side staging now lands files in the expected local paths used by the rest of the notebook and training pipeline.
- **Timestamp:** March 22, 2026

---
## Step 54: Missing Weather Mapping Input in Server Training Fetch
- **Role:** Senior Data Engineer (Harsh)
- **Context:** Server-side training failed after staged data fetch because `model_training/train_gnn.py` expects both the node-level weather parquet and the companion `hex_weather_mapping.parquet` lookup. The notebook fetch list included the weather-node parquet but omitted the mapping parquet.
- **Fixes Applied:**
    - Added `data/processed/{city}/weather_high_res/{city}_hex_weather_mapping.parquet` to the staged fetch list in `UrbanFlow_Training_Server.ipynb`.
- **Impact:** The server training notebook now stages the full relational weather input required by `load_dynamic_features(...)` instead of failing at the first fold with a `FileNotFoundError`.
- **Timestamp:** March 22, 2026

---
## Step 55: Restore Base Graph and Model Initialization in Training Script
- **Role:** Senior Data Engineer (Harsh)
- **Context:** The server training run reached the tensor-construction phase and failed with `NameError: name 'hex_ids' is not defined`. The expanding-window CV refactor had left the per-fold tensor build path intact, but the base initialization for graph structure, static features, and model dimensions was no longer executed before the loop.
- **Fixes Applied:**
    - Restored loading of `edge_index`, `edge_attr`, `X_static`, `hex_ids`, and `feat_cols` near the start of `main()` in `model_training/train_gnn.py`.
    - Added a dynamic-feature probe before CV starts so `UrbanFlowSTGNN` can be initialized with the correct `dynamic_dim`.
    - Restored `UrbanFlowLoss()` initialization before fold training begins.
- **Impact:** Step 55 can now build fold tensors with a valid hex ordering and a fully initialized model instead of failing before the first epoch.
- **Timestamp:** March 22, 2026

---
## Step 56: Make Training Graph Loader Compatible with Hex-ID Edge Schemas
- **Role:** Senior Data Engineer (Harsh)
- **Context:** The next server training attempt failed immediately in `load_graph(...)` because the DEM edge parquet uses `source` and `target` H3 IDs, while the training loader expected pre-indexed `source_idx` and `target_idx` columns.
- **Fixes Applied:**
    - Updated `model_training/train_gnn.py` so `load_graph(...)` accepts either indexed edge columns (`source_idx`, `target_idx`) or raw H3 edge columns (`source`, `target`).
    - Added conversion from H3 IDs to node indices using the static hex ordering from `load_static_features(...)`.
    - Reordered initialization in `main()` so static hex IDs are available before graph edges are mapped to tensor indices.
- **Impact:** Training is now compatible with the actual `build_surface_edges.py` output schema and can construct `edge_index` without requiring a separate reindexing step in stored parquet files.
- **Timestamp:** March 22, 2026

---
## Step 57: Reduce Training Fold Tensor Memory Pressure
- **Role:** Senior Data Engineer (Harsh)
- **Context:** The first expanding-window training fold was being killed by the OS with exit code `-9` while building tensors. Peak RAM reached roughly 91 GB because the training loader expanded weather data to hex level and then repeatedly materialized large `pivot_table()` intermediates across multi-year folds.
- **Fixes Applied:**
    - Limited hazard parquet reads in `model_training/train_gnn.py` to the columns actually needed for labels: `timestamp`, `hex_id`, and `flood_label`.
    - Stopped merging weather-node data out to hex level inside `load_dynamic_features(...)`.
    - Added `load_hex_weather_mapping(...)` and direct index-based builders for dynamic tensors and label tensors, replacing the repeated `pivot_table()` path.
    - Stored dynamic fold tensors in `float16` and label tensors in `uint8`, then cast batches to `float32` only when moving them into the training step.
- **Impact:** Step 55 now builds fold tensors through bounded NumPy arrays instead of high-overhead pandas reshapes, substantially reducing host-memory pressure during server training.
- **Timestamp:** March 22, 2026

---
## Step 58: Fix GCN Edge-Attribute Call Path in ST-GNN
- **Role:** Senior Data Engineer (Harsh)
- **Context:** After the tensor-build fixes, server training entered the model forward pass and failed in `SpatialBlock.forward(...)` with `TypeError: forward() got an unexpected keyword argument 'edge_attr'`. The current code was still passing `edge_attr=` into `GCNConv`, which only applies to the GAT path.
- **Fixes Applied:**
    - Updated `model_training/models.py` so `edge_attr` is only passed into `GATv2Conv` when `use_gat=True`.
    - Left the `GCNConv` path as a plain `(x, edge_index)` call.
- **Impact:** Default ST-GNN training with GCN now uses a valid PyG call signature and can proceed past the first spatial forward pass.
- **Timestamp:** March 22, 2026

---
## Step 59: Add Plain-Text Training Progress Heartbeats
- **Role:** Senior Data Engineer (Harsh)
- **Context:** Even after training began using the GPU correctly, the notebook view still looked frozen for long stretches because `tqdm` carriage-return updates are not reliably visible through the server notebook's streamed subprocess capture. Users needed explicit lines showing that epochs and batches were progressing.
- **Fixes Applied:**
    - Added `--log_every_batches` to `model_training/train_gnn.py` with a default of `25`.
    - Updated `train_epoch(...)` and `eval_epoch(...)` to emit plain stdout progress lines for the first batch, every N batches, and the final batch.
    - Added fold-level summaries showing train/validation window counts, batch counts, and approximate fold tensor memory size.
    - Added an explicit per-epoch completion line with train loss, validation loss, precision, recall, and F1.
- **Impact:** Step 55 now surfaces ongoing progress in a notebook-friendly way even when `tqdm` bars are not rendering well through the subprocess output stream.
- **Timestamp:** March 22, 2026

---
## Step 60: Add Resumable Server Training Checkpoints
- **Role:** Senior Data Engineer (Harsh)
- **Context:** Step 55 runs for hours on the server, and before this change an interruption meant the entire training job restarted from Fold 1. The pipeline needed checkpointing and resumable state to survive manual stops or transient server interruptions.
- **Fixes Applied:**
    - Added a stable resume directory under `data/experiments/model_outputs/{source}/_resume_{city}_{source}[_smoke]/`.
    - Added append-only runtime logging to `training_runtime_log.jsonl` for run start, fold start, epoch checkpoint save, fold completion, and run completion events.
    - Added `resume_state.json` tracking the active run ID, completed folds, last checkpointed epoch, config, and accumulated metrics.
    - Added per-epoch checkpoints under `checkpoints/fold_XX_epoch_YYY.pt` containing model, optimizer, scheduler, best F1, and fold metadata.
    - Added automatic resume behavior on rerun, plus `--no_resume` for forcing a fresh training run.
- **Impact:** Stopping and rerunning Step 55 now resumes from the last saved fold/epoch checkpoint instead of losing the entire training run.
- **Timestamp:** March 22, 2026

---
## Step 61: Increase Default Notebook Training Log Frequency
- **Role:** Senior Data Engineer (Harsh)
- **Context:** After adding plain-text batch and epoch progress logging to the training script, the notebook launch commands were still using the default `--log_every_batches 25`. For long folds, that still left multi-minute gaps between visible progress lines in the notebook.
- **Fixes Applied:**
    - Updated the Step 55 training command in `UrbanFlow_Training_Server.ipynb` to run with `--log_every_batches 5`.
    - Updated the matching Step 55 training command in `UrbanFlow_Colab_Master.ipynb` to use the same `--log_every_batches 5` setting.
- **Impact:** Notebook-triggered training now emits progress lines five times more frequently by default, making long-running folds visibly active without needing manual command edits.
- **Timestamp:** March 22, 2026

---
## Step 62: Replace Per-Sample Training Loop with True Batched Forward Pass
- **Role:** Senior Data Engineer (Harsh)
- **Context:** Even with good GPU utilization, Step 55 was still slower than it should be because `train_epoch(...)` and `eval_epoch(...)` were looping over each sample inside every batch and calling the model one window at a time. That meant the configured `batch_size` mostly affected Python overhead rather than actual batched GPU execution.
- **Fixes Applied:**
    - Updated `model_training/models.py` so `UrbanFlowSTGNN.forward(...)` accepts either a single `(N, T, D)` window or a batched `(B, N, T, D)` tensor.
    - Reworked graph-level pooling to handle batched windows correctly.
    - Updated `model_training/train_gnn.py` so training and evaluation now call the model once per batch instead of iterating over `for b in range(B)`.
- **Impact:** Step 55 now performs true batched forward/backward passes on the GPU, reducing Python overhead and improving training throughput relative to the previous per-sample loop.
- **Timestamp:** March 22, 2026

---
## Step 63: Add Automatic CUDA OOM Batch-Size Backoff
- **Role:** Senior Data Engineer (Harsh)
- **Context:** After enabling true batched forward passes, the default `batch_size=16` exceeded available VRAM for the Bengaluru graph on the V100 and training failed during backpropagation with a CUDA OOM. The server needed to recover automatically rather than aborting the whole run.
- **Fixes Applied:**
    - Added CUDA OOM detection in `model_training/train_gnn.py`.
    - Added automatic batch-size backoff within an epoch: on OOM, the script halves the batch size, clears CUDA cache, rebuilds dataloaders, and retries the same epoch.
    - Added `--min_batch_size` to cap how far the fallback can shrink.
    - Persisted the effective batch size into resume state so reruns continue with the last stable batch size.
    - Logged OOM retries to the append-only training runtime log.
- **Impact:** Step 55 can now adapt to VRAM limits dynamically and continue training instead of failing outright when the initial batch size is too aggressive.
- **Timestamp:** March 22, 2026

---
## Step 64: Stage Server Training Data Inside the Repo
- **Role:** Senior Data Engineer (Harsh)
- **Context:** The server training notebook was staging fetched Drive data under `/tmp/urbanflow_local`, which made the local cache ephemeral and harder to inspect. The staging area needed to live inside the repo checkout instead.
- **Fixes Applied:**
    - Updated `UrbanFlow_Training_Server.ipynb` to use `REPO_DIR / 'local_stage'` as `LOCAL_STAGE`.
    - Updated the notebook text and fallback path initialization to reflect the repo-local staging directory.
- **Impact:** Server-side Drive fetches now persist inside the repository folder instead of `/tmp`, making staged training inputs easier to inspect and less vulnerable to temporary-directory cleanup.
- **Timestamp:** March 22, 2026

---
## Step 65: Surface Repo-Local Training State Paths in Logs
- **Role:** Senior Data Engineer (Harsh)
- **Context:** After moving server staging into the repo, training artifacts were already being written under `LOCAL_DATA` via `DATA_ROOT`, but that was not obvious from the training logs. Users needed explicit confirmation that checkpoints and resume state were not being written to `/tmp`.
- **Fixes Applied:**
    - Updated `model_training/train_gnn.py` to print the resolved training data root, final artifact directory, resume-state directory, and checkpoint directory at startup.
- **Impact:** Step 55 now shows exactly where checkpoints and resume state are being written, making it clear in the server logs that they live under repo-local staged data rather than temporary storage.
- **Timestamp:** March 22, 2026

---
## Step 66: Add Live Animated Training Dashboard to Server Notebook
- **Role:** Senior Data Engineer (Harsh)
- **Context:** Step 55 had become technically stable and observable through logs, but the user wanted something more visual and engaging to watch while long training runs were in progress.
- **Fixes Applied:**
    - Added `utils/training_viz.py` to render an animated HTML/SVG "Neural Flood Pulse" dashboard.
    - Updated `UrbanFlow_Training_Server.ipynb` to import the dashboard helpers and start a live training panel alongside the resource monitor during Step 55.
    - Wired the dashboard to the training resume directory so it reflects live fold/epoch/checkpoint state from the append-only runtime log and resume metadata.
- **Impact:** The server notebook now shows an actual animated neural-network-style dashboard during training instead of only textual logs and resource snapshots.
- **Timestamp:** March 22, 2026

---
## Step 67: Add Validation-F1 Early Stopping to Training
- **Role:** Senior Data Engineer (Harsh)
- **Context:** The user wanted a practical speedup that did not require redesigning the full training/evaluation protocol. The best near-term lever was to stop each fold once validation F1 stopped improving instead of always running all 30 epochs.
- **Fixes Applied:**
    - Added `--early_stop_patience` and `--early_stop_min_delta` to `model_training/train_gnn.py`.
    - Tracked `best_f1` and `stale_epochs` per fold, with stale-count reset only when validation F1 improves by more than the configured delta.
    - Added early-stop events to the append-only training runtime log.
    - Persisted early-stop state into checkpoints and resume state so restarted runs remain consistent.
- **Impact:** Step 55 can now end unproductive epochs early on a fold-by-fold basis, reducing training time when validation F1 plateaus.
- **Timestamp:** March 22, 2026

---
## Step 68: Replace Decorative Training Viz with Progress-Driven Dashboard
- **Role:** Senior Data Engineer (Harsh)
- **Context:** The first notebook animation looked decorative rather than informative. The user wanted a visualization that actually signified what training was doing in real time.
- **Fixes Applied:**
    - Updated `model_training/train_gnn.py` to append structured `batch_progress` events to the training runtime log during both training and validation.
    - Rebuilt `utils/training_viz.py` so the dashboard reads resume state and runtime-log history to show:
        - live fold/epoch/batch progress
        - current phase (`TRAIN` vs `VAL`)
        - recent validation F1 trend
        - recent train/validation loss trends
        - latest checkpoint and OOM retry count
    - Replaced the old generic pulse with a progress-linked SVG board and real metric traces.
- **Impact:** The server notebook visualization now reflects actual training state and metric movement instead of just a decorative animation.
- **Timestamp:** March 22, 2026

---
## Step 69: Add Dry-Window Downsampling and Dynamic BCE Weighting
- **Role:** Senior Data Engineer (Harsh)
- **Context:** The user proposed a targeted change to address weak F1 by training less on overwhelmingly dry windows and by computing BCE positive-class weight from the actual flood imbalance in each fold instead of relying on a static loss weight.
- **Fixes Applied:**
    - Extended `FloodWindowDataset` in `model_training/train_gnn.py` to support training-only dry-window downsampling via `keep_dry_ratio`.
    - Configured the training split to keep all flood/rain windows and a 10% sample of dry windows, while validation still uses 100% of the windows for honest metrics.
    - Added fold-specific dynamic `pos_weight` calculation for `UrbanFlowLoss`, clamped to `[20.0, 150.0]`.
- **Impact:** Training now spends less time overfitting to dry windows and uses a BCE weighting scheme that matches the real class imbalance of each fold, which should give validation F1 a better chance to improve.
- **Timestamp:** March 23, 2026

---
## Step 70: Introduce Named Training Spaces and Isolated Resume Targets
- **Role:** Senior Data Engineer (Harsh)
- **Context:** The training workflow needed a way to run alternate experiment variants without colliding with the main checkpoint and resume directories. A separate training-space tag was required so fast or exploratory runs could stay isolated from the primary experiment state.
- **Fixes Applied:**
    - Added `--exp_name` support to `model_training/train_gnn.py`.
    - Included `exp_name` in the saved resume config so resume compatibility checks reflect the chosen experiment space.
    - Updated run naming and resume-directory naming so tagged runs write to separate `_resume_<city>_<source>_<exp_name>` paths.
    - Kept `--no_resume` support available for intentionally fresh runs.
- **Impact:** Multiple training variants can now coexist cleanly without overwriting each others checkpoints, runtime logs, or final artifact folders.
- **Timestamp:** March 23, 2026

---
## Step 71: Replace Basic Downsampling with Vectorized Cloudburst Logic
- **Role:** Senior Data Engineer (Harsh)
- **Context:** The first smart-downsampling pass still treated all rainy periods similarly. The training sampler needed a faster and more flood-relevant signal that preferentially preserves windows associated with concentrated heavy-rain events instead of only generic wet hours.
- **Fixes Applied:**
    - Reworked `FloodWindowDataset` in `model_training/train_gnn.py` into a vectorized masking path.
    - Added rain-column discovery from `dyn_cols` so the sampler can detect precipitation/rain channels automatically.
    - Replaced the earlier per-window logic with a cloudburst-oriented mask that preserves flood-positive windows, high-intensity recent-rain windows, and only a subset of easy dry negatives.
    - Kept the dry-window retention control through `keep_dry_ratio` while making the selection logic substantially cheaper.
- **Impact:** Training-set construction now focuses more on extreme-rain contexts and does so with lower Python overhead, which should improve both relevance and runtime of fold preparation.
- **Timestamp:** March 23, 2026

---
## Step 72: Update Server Notebook for Fast Tagged Training Runs
- **Role:** Senior Data Engineer (Harsh)
- **Context:** The server notebook needed to reflect the newer fast-training workflow so long runs could be launched with more informative progress output and a distinct experiment namespace instead of always resuming the primary run.
- **Fixes Applied:**
    - Updated `UrbanFlow_Training_Server.ipynb` to use the fast training command:
      `model_training/train_gnn.py --city {C} --source openmeteo --epochs 30 --log_every_batches 5 --exp_name fast_run --no_resume`
    - Kept the previous pipeline block in the notebook as commented reference under an `OLD PIPELINE` section.
    - Preserved the streamed-command helpers that drive visible progress during setup, fetch, install, and training tasks.
- **Impact:** Server launches now default to an explicitly tagged fast-run path with verbose batch logging, while still keeping the older command visible for comparison and rollback.
- **Timestamp:** March 23, 2026

---
## Step 73: Expand Training Visualization into Spatial Graph and Dashboard Tooling
- **Role:** Senior Data Engineer (Harsh)
- **Context:** The original training monitor was still too lightweight for extended server runs. The visualization layer needed to evolve from a simple progress board into something that could show both live dashboard state and graph-structured model outputs.
- **Fixes Applied:**
    - Expanded `utils/training_viz.py` into a larger visualization helper module.
    - Added PyG graph export support that converts `edge_index` outputs into a NetworkX topological graph and saves rendered spatial-graph figures.
    - Kept and extended the HTML training dashboard rendering path with richer cards, bars, animated topology elements, and run-state summaries.
    - Cleaned out obsolete local cache/config artifacts during the surrounding visualization refactor.
- **Impact:** Training visualization now covers both live dashboard monitoring and saved spatial graph views of model behavior, giving the server workflow a more substantial observability layer.
- **Timestamp:** March 23, 2026


---
## Step 74: Make Training Script Nohup-Friendly for Background Runs
- **Role:** Senior Data Engineer (Harsh)
- **Context:** The training workflow needed to run cleanly under `nohup` on the server without relying on interactive terminal rendering. Background runs also needed better protection against dropped terminals and manual termination so resume state would not be lost.
- **Fixes Applied:**
    - Added `--progress_mode {auto,tqdm,plain}` to `model_training/train_gnn.py`, with auto-selection intended for non-TTY / `nohup` runs.
    - Added line-buffered stdout/stderr configuration so redirected `nohup.out` logs update promptly instead of appearing stalled.
    - Disabled `tqdm` progress bars automatically in plain/non-interactive runs while keeping the existing plain-text batch logs active.
    - Added signal handling for `SIGINT` and `SIGTERM` to persist an `interrupted` resume state and append a `run_interrupted` event to the runtime log before exit.
- **Impact:** `train_gnn.py` can now run more cleanly under `nohup`, produce readable background logs, and preserve resumable state when the process is interrupted.
- **Timestamp:** March 23, 2026


---
## Step 75: Add Geographic H3 Maps and Terminal Training Watcher
- **Role:** Senior Data Engineer (Harsh)
- **Context:** The training visualizations were still split between notebook-only HTML output and static graph figures. The user wanted every validation epoch to emit a real-world H3 flood map and wanted a terminal-friendly watcher for `nohup` runs that continuously surfaces training progress, resource usage, and the newest visualization artifacts.
- **Fixes Applied:**
    - Added `save_geographic_h3_map(...)` to `utils/training_viz.py` using `pydeck`, `pandas`, and H3 cell centers to export interactive 3D H3 flood maps as HTML.
    - Updated `model_training/train_gnn.py` so validation generates both the topological graph image and the geographic H3 map on the first validation batch of each epoch.
    - Passed `hex_ids` into `eval_epoch(...)` so the geographic visualization can align predictions to the original H3 cells.
    - Added `utils/watch_training.py`, a terminal dashboard for `nohup` runs that shows fold/epoch/batch progress, CPU/RAM/GPU usage, and the newest visualization files.
    - Added `pydeck` to `requirements.txt`.
- **Impact:** Background training runs now emit interactive map artifacts per epoch and can be monitored from a plain terminal without relying on the notebook UI.
- **Timestamp:** March 23, 2026

---
## Step 76: Add Notebook-Based Visualization Viewer for Background Training
- **Role:** Senior Data Engineer (Harsh)
- **Context:** The user decided to run `train_gnn.py` under `nohup` directly in the terminal and preferred a separate notebook for installing visualization dependencies and rendering the generated training artifacts, instead of maintaining a terminal watcher.
- **Fixes Applied:**
    - Added `UrbanFlow_Training_Visualizations.ipynb` to install `pydeck` and open the generated graph and H3 map artifacts inline.
    - Added cells to resolve the latest run from the repo-local staged data directory, inspect available visualization files, and render either the latest or a specific epoch.
    - Removed the temporary `utils/watch_training.py` watcher path from the workspace so the notebook-based flow is the only maintained visualization monitor.
- **Impact:** Background training can now stay as a plain `nohup` process while visualization review happens in a dedicated notebook that is easier to use and maintain.
- **Timestamp:** March 23, 2026

---
## Step 77: Bind Visualization Notebook to the Repo Venv
- **Role:** Senior Data Engineer (Harsh)
- **Context:** The new visualization notebook needed to avoid installing `pydeck` into the wrong interpreter. It had to reuse the same repo venv as the server training notebook so rendering dependencies and notebook imports stay consistent.
- **Fixes Applied:**
    - Updated `UrbanFlow_Training_Visualizations.ipynb` to resolve `.venvs/urbanflow-training-server` explicitly.
    - Replaced the notebook-local `%pip` flow with a venv-targeted `subprocess` install path using `VENV_PYTHON -m pip`.
    - Added an interpreter check that warns when the current notebook kernel is not `Python (UrbanFlow Training Server)`.
- **Impact:** The visualization notebook now installs and renders against the same controlled environment as server training, which avoids kernel/package mismatches.
- **Timestamp:** March 23, 2026

---
## Step 78: Convert Visualization Notebook into a Live Training Monitor
- **Role:** Senior Data Engineer (Harsh)
- **Context:** Static artifact viewing was not enough. The user wanted the notebook to show live training status while `train_gnn.py` runs under `nohup`, with ongoing metric/resource updates and the newest generated H3 map inline.
- **Fixes Applied:**
    - Rebuilt `UrbanFlow_Training_Visualizations.ipynb` around a polling monitor flow instead of one-off image rendering cells.
    - Added helper code to read `resume_state.json`, runtime logs, GPU/CPU/RAM usage, and the latest generated H3 map on each refresh cycle.
    - Embedded the existing HTML dashboard from `utils/training_viz.py` and the newest map artifact into a single auto-refreshing notebook panel.
    - Kept the notebook bound to the repo venv so the live viewer uses the same controlled environment as server training.
- **Impact:** The notebook now functions as a live training monitor rather than a static artifact browser, which better matches the `nohup`-based training workflow.
- **Timestamp:** March 23, 2026

---
## Step 79: Make Server Nohup Training Prefer Repo-Local Staged Data
- **Role:** Senior Data Engineer (Harsh)
- **Context:** A `nohup` training run failed because `train_gnn.py` resolved the default repo `data/` directory instead of the staged server cache under `local_stage/data`, which is where the fetched training assets actually live.
- **Fixes Applied:**
    - Updated `data_pipeline/config_utils.py` so `get_data_dir()` now prefers `local_stage/data` automatically on non-Colab runs when that staged directory exists.
    - Kept `DATA_ROOT` as the highest-priority override, so explicit environment configuration still works.
- **Impact:** Server-side `nohup` runs now pick up the staged data cache by default and no longer require a separate `DATA_ROOT` export just to find fetched training inputs.
- **Timestamp:** March 23, 2026

---
## Step 80: Fix Resume Recovery and Restore Backend H3 Map Serving
- **Role:** Senior Data Engineer (Harsh)
- **Context:** The notebook-derived training script had been added as a plain `.py` entrypoint, but resume behavior in `train_gnn.py` was still unsafe when the exact target checkpoint was missing. At the same time, the frontend H3 map was failing because the FastAPI backend was not wiring the prediction router and the route itself still used older H3 APIs.
- **Fixes Applied:**
    - Updated `model_training/train_gnn.py` resume logic to fall back to the latest available checkpoint for the current fold when the requested checkpoint file is missing.
    - Prevented resumed folds from jumping to a later epoch number with freshly reset weights by explicitly restarting from epoch 1 when no usable checkpoint exists.
    - Corrected the persisted `next_epoch` state after each successful epoch so resume targets the next epoch instead of the one that already finished.
    - Updated `UrbanFlow_Training_Server.py` so the live dashboard watches the same `_resume_*_fast_run` directory that the launched training command actually uses.
    - Rewired `backend/app/main.py` to include the API router and enable local frontend CORS.
    - Replaced deprecated H3 calls in `backend/app/api/routes.py` with the installed H3 v4 API and emitted valid closed GeoJSON polygons for Leaflet.
- **Impact:** Training resume is now materially safer for long-running server sessions, and the frontend map can fetch and render H3 polygons again from the backend.
- **Timestamp:** March 24, 2026
- 
---
## Step 94: Stabilize Non-Finite Losses in the Active ST-GNN Training Path
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** The next HPC run no longer crashed on setup, but both train and validation loss drifted to `inf` mid-epoch while F1 remained finite, pointing to a numeric instability in the active loss path rather than a loader failure.
- **Fixes Applied:**
    - Forced the graph-count pooling/head path in `model_training/models.py` to run in `float32` so `global_add_pool(...)` does not overflow under AMP when summing thousands of node embeddings.
    - Clamped `flood_prob` to `[1e-6, 1 - 1e-6]` before `binary_cross_entropy(...)` to avoid infinite BCE from exact `0` or `1` probabilities.
    - Added `summarize_batch_tensors(...)` plus fail-fast non-finite checks in `train_epoch_v2(...)` and `eval_epoch_v2(...)` so the next bad batch raises immediately with tensor-range diagnostics instead of logging `avg_loss=inf` for hundreds of steps.
    - Disabled the graph-count loss term for the current training phase with `w_graph=0.0`, keeping the head present but preventing an unstable auxiliary target from drowning the classifier.
    - Revalidated `model_training/train_gnn.py` and `model_training/models.py` with `py_compile`.
- **Impact:** The active training loop should now be much more resistant to AMP-related overflow, and any remaining numeric issue will surface with a focused diagnostic payload instead of silently corrupting the epoch.
- **Timestamp:** March 24, 2026

---
## Step 81: Add HPC Metrics API and Android Expo Monitor App
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** The project needed a lightweight way to monitor long-running PyTorch ST-GNN training jobs from an Android phone while the training process stays on a remote HPC server. The solution had to support both `resume_state.json` and `training_runtime_log.jsonl`, expose metrics through a public tunnel when needed, and ship as an APK-friendly Expo app.
- **Fixes Applied:**
    - Added `hpc-monitor-api/api.py`, a FastAPI service with open CORS, `/health`, `/metrics`, JSON vs JSONL auto-detection, ngrok startup support, and clean tunnel shutdown handling.
    - Added `hpc-monitor-api/requirements.txt` and `hpc-monitor-api/README.md` with HPC launch steps, ngrok usage, and Android build instructions.
    - Added `hpc-monitor-app/` as a standalone Expo React Native app with persisted URL input, 5-second polling, offline detection after repeated failures, cyberpunk-themed status and metric cards, and loss/F1 history charts.
    - Added app-side null-safe metric normalization so missing keys from the training log never crash the UI.
    - Added `hpc-monitor-app/eas.json` with a `preview` profile configured for `android.buildType = "apk"` so EAS preview builds generate an APK instead of an AAB.
- **Impact:** The training job can now be surfaced through a small phone-friendly monitoring stack without modifying the core trainer, and the mobile client is structured for direct Expo/EAS APK builds.
- **Timestamp:** March 24, 2026

---
## Step 82: Harden Expo Monitor Lifecycle and Validate Build Readiness
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** After the first mobile monitor scaffold landed, the next priority was to make it safer for repeated foreground/background use and to verify whether the environment could actually emit an Android APK.
- **Fixes Applied:**
    - Added cleanup for repeating `Animated.loop(...)` pulses and metric flash animations so they stop on component unmount instead of continuing indefinitely.
    - Guarded the AsyncStorage bootstrap path in `App.js` so it does not attempt state updates after unmount.
    - Upgraded Expo-managed dependency versions to the SDK 53-compatible set recommended by `expo-doctor`.
    - Replaced the earlier charting dependency path with a `victory-native` configuration compatible with the installed Expo SDK, then revalidated the app until `expo-doctor` reported a clean 17/17 pass.
    - Verified that local APK generation is still blocked by environment constraints outside the code itself: no local Android SDK/`adb` installation was found, and `eas build` cannot proceed without an Expo login or `EXPO_TOKEN`.
- **Impact:** The mobile monitor code is now cleaner from a lifecycle/memory perspective and Expo-ready, with the remaining APK blocker isolated to missing build credentials/tooling rather than app defects.
- **Timestamp:** March 24, 2026

---
## Step 83: Add Live Cluster Telemetry and Fix Threshold-Based Validation F1
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** The phone app needed more operational context than the base epoch/loss view, and the current validation F1 signal was misleading because it was effectively being judged at a fixed `0.50` threshold under class imbalance.
- **Fixes Applied:**
    - Extended the mobile monitor normalization/render path so the app can display cluster host, live runtime, current fold, train/validation year split, last event name, and last event timestamp from the API payload.
    - Added a new live telemetry card to the Expo app between the epoch section and batch progress, keeping the existing cyberpunk styling while surfacing HPC execution context in a phone-readable layout.
    - Enriched the Val F1 card subtitle to show the best observed validation F1, the baseline `F1@0.50`, and the selected threshold so low-F1 situations are easier to diagnose from the handset.
    - Fixed the validation metric block in `model_training/train_gnn.py` so baseline metrics are computed correctly, then sweep thresholds from `0.10` to `0.90` and report the best validation F1 instead of relying only on `0.50`.
    - Persisted the selected validation threshold and `f1_at_0_5` into the runtime checkpoint log so the API/app can expose both the optimized and baseline views of model quality.
    - Re-ran syntax validation for `train_gnn.py`, `hpc-monitor-api/api.py`, and `hpc-monitor-app/App.js` after the changes.
- **Impact:** The mobile monitor now reads like a live HPC ops panel instead of a bare metric dashboard, and the reported F1 is more defensible because it reflects threshold selection rather than a single arbitrary cutoff.
- **Timestamp:** March 24, 2026

---
## Step 84: Correct Trainer Export Semantics and Reduce Label/Loss Mismatch
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** A code review of the ST-GNN trainer surfaced several correctness issues: auxiliary heads were being optimized against placeholder zero targets, the graph-count head pooled with the wrong semantics, fold export saved the last fold instead of the best one, and preprocessing was vulnerable to leakage and misleading imputations.
- **Fixes Applied:**
    - Updated `UrbanFlowLoss` usage in the trainer to disable the unsupported hazard/risk losses (`w_mse=0.0`, `w_risk=0.0`) until real labels exist, so those heads no longer spend gradient budget collapsing toward zero.
    - Switched the graph-level pooling path in `model_training/models.py` from `global_mean_pool` to `global_add_pool` so the count head preserves graph scale when predicting flooded-hex totals.
    - Reworked static feature imputation in `load_static_features(...)` to fill numeric gaps with per-column medians and append explicit missingness indicators instead of forcing all missing values to physical zero.
    - Added fold-local dynamic feature standardization using statistics fit only on training years, then applied those statistics before tensor construction to avoid feature-scale imbalance and validation leakage.
    - Raised the default early-stopping patience from `3` to `8` and enabled configurable `DataLoader` workers with pinned memory for better training stability and throughput on GPU machines.
    - Tracked the best fold checkpoint across the CV run and now export `model.pt` from that best checkpoint rather than whatever weights happened to remain in memory after the final fold reset.
    - Preserved the threshold-swept validation F1 output and ensured the trainer still compiles after the refactor.
- **Impact:** The exported model artifact now corresponds to the best observed fold rather than the last trained fold, the loss no longer optimizes unsupported auxiliary targets, and both preprocessing and graph-level prediction semantics are materially safer for future training runs.
- **Timestamp:** March 24, 2026

---
## Step 85: Add Mixed Precision Runtime Path and Non-Blocking Batch Transfers
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** After the correctness pass, the next target was GPU throughput. The notebook-derived train/eval loops still ran in full FP32, kept dead placeholder-target code in the hot path, and did not take advantage of the newly enabled pinned-memory data loading.
- **Fixes Applied:**
    - Added clean `train_epoch_v2(...)` and `eval_epoch_v2(...)` runtime paths in `model_training/train_gnn.py` and switched the main training loop to call them instead of the older notebook-converted functions.
    - Wrapped forward/loss evaluation in CUDA autocast and used `GradScaler` during training so GPU runs can benefit from mixed precision safely.
    - Enabled non-blocking host-to-device transfers for dynamic windows and labels so pinned-memory DataLoader batches can overlap more effectively with compute.
    - Removed the dead placeholder target construction from the active runtime path by routing both train and eval through the shared `build_targets(...)` helper.
    - Preserved the validation threshold sweep and visualization hook in the new eval path so monitoring/log outputs remain compatible with the mobile app and API.
- **Impact:** The active training path is now materially closer to a production GPU loop: less wasted host/device synchronization, proper AMP support, and no dead auxiliary-target logic in the hot path.
- **Timestamp:** March 24, 2026

---
## Step 86: Fix Rain Window Edge Case and Clarify Active Training Semantics
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** A follow-up review identified an off-by-one bug in the cloudburst window logic plus several places where the current training strategy needed clearer in-code intent to avoid future regressions.
- **Fixes Applied:**
    - Corrected the rolling rain window indices in `FloodWindowDataset` so the last eligible timestep is evaluated instead of being skipped.
    - Added an explicit warning when a static feature column is entirely missing and therefore falls back to `0.0` after median imputation fails.
    - Renamed the threshold loop variable in `eval_epoch_v2(...)` to avoid shadowing and make the threshold-sweep logic easier to read.
    - Renamed the older notebook-converted train/eval functions to `_legacy_*_unused` so the active `*_v2` runtime path is unambiguous in the file.
    - Added inline comments documenting three intentional choices: validation keeps all eligible windows, hazard/risk losses are disabled until labels exist, and `model.pt` exports the best epoch from the best fold rather than the final fold.
- **Impact:** The window sampler no longer drops the terminal rain case, and the trainer code now communicates its active semantics much more clearly to future readers.
- **Timestamp:** March 24, 2026

---
## Step 87: Expand Mobile Monitor Into a Live HPC Ops View
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** The phone app already showed core metrics, but the final monitoring pass needed a more operational view so the user could understand cluster state, sync freshness, checkpoint progress, and file health at a glance during long HPC runs.
- **Fixes Applied:**
    - Extended `hpc-monitor-app/App.js` normalization to consume `checkpoint_count`, `batch_size`, `metrics_file`, `server_time`, and `file_found` from the API payload.
    - Added relative-time helpers so the app can display server sync age and last-event age instead of only raw timestamps.
    - Upgraded the live panel into a `CLUSTER LIVE OPS` section that now shows node, runtime, fold, train/val split, last event, event time, event age, and server sync state.
    - Added a separate `RUN STATE` card that surfaces batch size, checkpoint count, and the active metrics file path, plus a visible `FILE MISSING` state if the backend cannot find the requested log source.
    - Revalidated the updated React Native app by parsing `App.js` successfully with Babel.
- **Impact:** The mobile app now behaves more like a remote HPC operations dashboard than a simple metric viewer, which is much closer to the intended final monitoring experience.
- **Timestamp:** March 24, 2026

---
## Step 88: Add Live Event Visualization and Full Epoch Result Browsing
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** The final app stretch required two missing capabilities: a genuinely live visualization of runtime activity and a way to inspect every epoch checkpoint/result instead of only aggregate charts.
- **Fixes Applied:**
    - Extended `hpc-monitor-api/api.py` to emit `recent_events` and `epoch_results` arrays derived from the runtime JSONL log and checkpoint events.
    - Added `LiveTimeline.js` to visualize the latest runtime events as a horizontal colored activity strip.
    - Added `EventFeed.js` to show a readable recent event log with timestamps, epoch IDs, and batch progress.
    - Added `EpochResults.js` with a `SHOW ALL` / `SHOW LATEST` toggle so the phone app can browse all recorded epoch outputs, including train loss, validation loss, F1, selected threshold, and `F1@0.50`.
    - Wired the new payload fields into `App.js` and inserted the new sections into the main screen beneath the batch progress and charts.
    - Revalidated both the Python API and the new React Native files through syntax parsing/compilation.
- **Impact:** The monitor now exposes both live operational activity and full checkpoint history, which makes it much closer to a usable remote training cockpit rather than a static score dashboard.
- **Timestamp:** March 24, 2026

---
## Step 89: Rebuild Updated Android APK Through EAS
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** After the monitoring UI gained the live ops panel, event timeline, event feed, and full epoch browser, a fresh Android artifact was required so the device build matched the latest app code.
- **Fixes Applied:**
    - Revalidated the Expo app config and JSX entry points locally before submitting a new cloud build.
    - Submitted a new `preview` Android build through EAS for the updated `hpc-monitor-app`.
    - Waited for the queued cloud job to finish and captured the resulting APK artifact URL and build ID for direct installation/testing.
- **Impact:** There is now a freshly rebuilt APK corresponding to the latest monitoring UI, so on-device testing can proceed against the new live visualization and epoch-browsing features.
- **Timestamp:** March 24, 2026

---
## Step 90: Fix Overflow Warnings in Training Statistics Pass
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** The HPC run started emitting pandas/numpy overflow warnings during statistics reduction, which pointed to low-precision weather/static values being reduced directly during scaler fitting and median imputation.
- **Fixes Applied:**
    - Updated the static-feature median path in `model_training/train_gnn.py` to compute medians from finite `float64` values instead of relying on the source dtype.
    - Added a `finite_float64(...)` helper and rewired the dynamic scaler fit/apply logic to compute `mean` and `std` in `float64`.
    - Replaced the scaler’s fill/transform path with a NumPy `float64` route so invalid values are handled explicitly before casting back to `float32`.
    - Revalidated the trainer with `py_compile` after the numeric-precision patch.
- **Impact:** The training statistics path is now much less likely to overflow on large or low-precision weather columns, so those runtime warnings should disappear once the updated script is deployed and the run is restarted.
- **Timestamp:** March 24, 2026

---
## Step 91: Persist Step-Level Training Logs From the Server Wrapper
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** The training orchestrator previously streamed subprocess output to the notebook UI but did not persist a per-step log file, which made `FAILED (code 1)` events hard to diagnose after the fact.
- **Fixes Applied:**
    - Extended `run_streamed_command(...)` in `UrbanFlow_Training_Server.py` with an optional `log_path` parameter and tee-style file writing.
    - Updated `TrainingTask.execute()` so each step now writes to `logs/training_steps/step_<NN>.log` and prints that path before execution starts.
    - Revalidated the updated server script with `py_compile`.
- **Impact:** Future Step 55 failures on the HPC server will leave a durable traceback log, making root-cause debugging much faster than relying on the transient streamed notebook output.
- **Timestamp:** March 24, 2026

---
## Step 92: Revert Incorrect Rain-Window Index Patch After Runtime Traceback
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** The persisted Step 55 traceback showed a tensor-shape mismatch inside `FloodWindowDataset` after a prior attempt to extend the rolling rain window to the terminal timestep.
- **Fixes Applied:**
    - Reverted the rolling rain cumsum slice back to `cumsum_rain[seq_len:T] - cumsum_rain[:T - seq_len]`.
    - Restored the matching mask assignment to `rain_mask[seq_len:T]`, which aligns with the dataset’s valid label indices and produces exactly `T - seq_len` windows.
    - Revalidated the trainer with `py_compile` after the fix.
- **Impact:** Step 55 should now get past fold tensor construction again instead of crashing on a size mismatch inside the rain-window filter.
- **Timestamp:** March 24, 2026

---
## Step 93: Fix AMP/BCE Interaction in the Active Training Loop
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** After fold construction succeeded, the next runtime traceback showed `binary_cross_entropy(...)` failing inside the first training step because the loss was being evaluated inside an autocast region.
- **Fixes Applied:**
    - Added a `cast_prediction_dict(...)` helper so the loss sees full `float32` prediction tensors.
    - Narrowed `torch.amp.autocast(...)` to the model forward pass only and moved loss computation outside autocast.
    - Updated the AMP API usage from deprecated `torch.cuda.amp.*` calls to `torch.amp.autocast(...)` and `torch.amp.GradScaler(...)`.
    - Revalidated the trainer with `py_compile` after the AMP patch.
- **Impact:** The active `train_epoch_v2(...)` and `eval_epoch_v2(...)` paths should now run mixed precision safely without tripping BCE’s autocast restrictions on the first batch.
- **Timestamp:** March 24, 2026

---
## Step 96: Add Dedicated Project Guide and Refresh Root README
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** The repo had grown well beyond the original README, and the user asked for a full explanation of the project, training flow, parameters, monitoring stack, and runtime artifacts in a maintainable repo document.
- **Fixes Applied:**
    - Added `docs/PROJECT_GUIDE.md` as a detailed operational guide covering the end-to-end pipeline, model structure, runtime files, resume behavior, training metrics, monitor stack, and current CLI parameters.
    - Rewrote `README.md` into a cleaner front page that points directly to the detailed guide and the most important project entry points.
    - Preserved the repo-specific references to the trainer, model, monitor API, mobile app, notebooks, and developer log so the docs remain actionable instead of generic.
- **Impact:** The project now has a single detailed guide for onboarding and future maintenance, while the root README works as a concise navigation layer instead of trying to hold every detail itself.
- **Timestamp:** March 24, 2026

---
## Step 97: Stream Fold Loading to Avoid Step 55 Host-Side Kills
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** Step 55 continued failing on Fold 8 with exit code `-9` while loading years `2003-2023`, with no Python traceback and almost no GPU memory usage. That pattern pointed away from model execution and toward the fold-construction path materializing too much weather/hazard data in host memory at once.
- **Fixes Applied:**
    - Added fold-loading helpers in `model_training/train_gnn.py` to discover weather feature columns from parquet schema without loading a probe dataframe.
    - Reworked fold tensor construction to stream hazard timestamps, scaler fitting, label loading, and weather loading year-by-year instead of concatenating the full fold into one large pandas dataframe first.
    - Kept the earlier DataLoader safety changes in place so fold cleanup now explicitly shuts down workers before reclaiming tensors.
    - Added more granular per-year progress prints during fold loading so future Step 55 failures can be localized to the exact stage/year in `logs/training_steps/step_55.log`.
- **Impact:** Step 55 should now place much less transient pressure on host memory during later folds, especially Fold 8+, and the persisted step log should now reveal the precise loading phase if a server-side kill still occurs.
- **Timestamp:** March 25, 2026

---
## Step 98: Add Pre-Training Validation Gate and Notebook Audit Suite
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** The training path needed a fail-fast guard so corrupted parquet-backed graph tensors would be caught before GPU allocation or long training runs burned time on invalid data.
- **Fixes Applied:**
    - Added `validate_urban_graph_data(...)` and `audit_urban_graph_data(...)` support in `model_training/train_gnn.py` so the same parquet-to-tensor pipeline can run shape checks, NaN/Inf checks, rainfall sanity checks, graph integrity checks, label audits, and mapping audits before training starts.
    - Updated `UrbanFlow_Training_Server.ipynb` with a dedicated pre-training parameter cell plus a CPU-only audit cell that builds fold tensors, saves a JSON audit report under `logs/pretrain_audits/`, and blocks the training cell unless validation passes.
    - Kept the validation path aligned with the real training loader instead of a notebook-only mock path, so the audit exercises the same fold construction code that Step 55 uses.
- **Impact:** Training can now be stopped early when the staged parquet data is inconsistent, physically invalid, or structurally incomplete, which should prevent wasted GPU sessions and make data-quality issues much easier to diagnose.
- **Timestamp:** April 1, 2026

---
## Step 99: Expand Hydrologic Feature Engineering and Hierarchical Graph Support
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** The data pipeline needed more physically grounded node features and a path toward multi-scale spatial reasoning instead of relying on rainfall-only dynamic signals.
- **Fixes Applied:**
    - Added API (Antecedent Precipitation Index), dynamic SCS-CN runoff features, and TWI helpers in `data_pipeline/map_advanced_features.py`.
    - Extended the dynamic feature discovery and fold tensor build path in `model_training/train_gnn.py` so the new hydrologic features are generated directly from the parquet weather stream during scaler fitting and tensor construction.
    - Added dual-resolution graph support in `data_pipeline/build_surface_edges.py` so the repo can build macro, micro, and cross-resolution H3 edges for future hierarchical message passing experiments.
- **Impact:** UrbanFlow now has stronger physics-informed input features and the graph toolchain is better prepared for hierarchical weather-to-terrain propagation experiments.
- **Timestamp:** April 1, 2026

---
## Step 100: Refactor ST-GNN Architecture and Losses for Stability
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** The model stack needed safer residual behavior, better handling of edge features in GAT mode, and a less brittle objective for extreme flood-class imbalance.
- **Fixes Applied:**
    - Updated `model_training/models.py` so `SpatialBlock` uses a conditional skip projection, normalized edge attributes, and an edge MLP before GAT attention.
    - Added `HierarchicalSpatialBlock` support, focal loss for flood classification, uncertainty-weighted multitask loss terms, and a physics-informed mass conservation penalty.
    - Kept the serving output aligned with the current flood-probability-first objective while making the architecture compatible with future multi-head supervision.
- **Impact:** The ST-GNN is now more numerically stable, more class-imbalance aware, and better aligned with the underlying downhill flow physics.
- **Timestamp:** April 1, 2026

---
## Step 101: Harden the Training Engine for Long HPC Runs
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** The trainer had grown beyond a simple fold loop and needed stronger resume behavior, faster fold reuse, more robust sampling, and better large-graph ergonomics for production-length runs.
- **Fixes Applied:**
    - Added fold tensor caching with raw-data hashing, gradient accumulation, curriculum sampling, SWA support, dev-mode graph slicing, and optional W&B logging in `model_training/train_gnn.py`.
    - Switched early stopping to validation F1, added transfer-learning/freeze controls, and kept graph tensors on CPU until validation passes.
    - Updated `model_training/evaluate_model.py` to support post-training probability calibration and export a reusable isotonic calibrator for deployment.
- **Impact:** Training runs are now cheaper to resume, safer to debug, and better suited for long HPC sessions where fold rebuild cost and silent degradation matter.
- **Timestamp:** April 1, 2026

---
## Step 102: Replace Mock Serving Paths with Real Inference and Monitoring Hooks
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** The backend still had placeholder inference behavior and the monitor API needed production-style auth and streaming updates before it could be treated as a serious serving/control surface.
- **Fixes Applied:**
    - Reworked `backend/app/services/inference.py` to load city-specific weights, resolve active model versions, pull from S3 when needed, and apply stored probability calibration.
    - Replaced the old prediction route flow in `backend/app/api/routes.py` with YAML-backed city resolution, proper 404/500 handling, Redis-backed prediction caching, and an admin label-ingestion endpoint.
    - Upgraded `hpc-monitor-api/api.py` with bearer-token protection for metrics access plus an SSE endpoint for pushed monitor updates.
- **Impact:** The serving stack now behaves much more like a real deployment surface instead of a mock demo path, while the monitor API is safer and more efficient for remote observation.
- **Timestamp:** April 1, 2026

---
## Step 103: Surface Uncertainty Across the Web and Mobile Monitoring UI
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** The frontend and mobile monitor were underusing model uncertainty and still depended on polling-centric assumptions that did not match the improved backend/monitor API behavior.
- **Fixes Applied:**
    - Updated the web map in `frontend/src/components/MapComponent.jsx` to support probability vs. uncertainty view modes, dynamic legends, and uncertainty-aware polygon styling/tooltips.
    - Refreshed `frontend/index.html` and `frontend/src/App.jsx` so the app title and default city flow match the UrbanFlow product direction more closely.
    - Migrated the Expo monitor app to SSE-friendly helpers and stream-driven runtime updates through `hpc-monitor-app/App.js`, `src/api.js`, and `src/usePoller.js`, including token-aware connectivity handling.
- **Impact:** Users can now see both predicted flood risk and model confidence more clearly, and the remote monitor behaves more like a live operations client than a polling dashboard.
- **Timestamp:** April 1, 2026

---
## Step 104: Add Operational Scaffolding for Local Deployment and Data Governance
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** The repo needed a stronger bridge from experimentation to deployment, along with utility scaffolding for drift monitoring, feedback loops, and local environment spin-up.
- **Fixes Applied:**
    - Added `docker-compose.yml`, `backend/Dockerfile`, and `frontend/Dockerfile` so the core stack can be booted locally with Redis and mounted model/config volumes.
    - Added `data_pipeline/drift_monitor.py` and `data_pipeline/outcome_collector.py` as scaffolds for feature-drift checks and human-in-the-loop outcome capture.
    - Expanded `requirements.txt` and added backend smoke coverage to better support the newly introduced calibration, cache, and deployment paths.
- **Impact:** UrbanFlow now has a clearer local deployment story and better repo-level scaffolding for operational monitoring, retraining signals, and post-deployment governance.
- **Timestamp:** April 1, 2026

---
## Step 105: Stream Pre-Training Audit Progress in the Training Notebook
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** The notebook-based pre-training audit was running in a subprocess with buffered output, which made long CPU-bound fold validation look stalled and made it hard to tell which audit stage was consuming time.
- **Fixes Applied:**
    - Updated `UrbanFlow_Training_Server.ipynb` so the audit subprocess streams stdout live instead of waiting for completion before printing notebook output.
    - Added fold-by-fold progress messages for tensor loading, parquet validation stats, tensor validation, audit report generation, and per-fold completion summaries.
    - Kept the audit path CPU-oriented because it validates parquet ingestion and tensor construction without moving tensors onto CUDA or invoking the model-training device path.
- **Impact:** Pre-training validation is now much easier to monitor in real time, especially during long fold builds, while preserving the same fail-fast audit behavior before GPU training begins.
- **Timestamp:** April 2, 2026

---
## Step 106: Split Validation from Training and Add Shared Fold Cache Warm-Up
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** The training notebook had become too slow at startup because validation was rebuilding fold tensors and fitting scaler statistics inline, even though the same CPU-heavy artifacts were needed again during training.
- **Fixes Applied:**
    - Refactored `model_training/train_gnn.py` to support shared scaler-cache and fold-tensor cache helpers, including reusable cache restoration for both training and notebook-driven validation.
    - Reworked `UrbanFlow_Training_Server.ipynb` so it now precomputes and saves shared fold caches first, then starts GPU training only after the cache warm-up step has completed.
    - Created `UrbanFlow_Validation_Server.ipynb` as a dedicated standalone validation notebook that begins by warming the shared caches and then runs the pre-training audit against the cached tensors instead of rebuilding them from scratch.
- **Impact:** CPU-heavy scaler fitting and tensor construction now happen once up front and can be reused across both notebooks, which should make validation reruns and training startup noticeably faster and less repetitive.
- **Timestamp:** April 3, 2026

---
## Step 107: Replace Fold Tensor Caches with Modular Yearly Tensor Caches
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** Fold-level tensor caches were still duplicating the same temporal data across multiple expanding-window splits, which wasted disk and CPU time and made cache warm-up scale poorly as more folds were introduced.
- **Fixes Applied:**
    - Reworked `model_training/train_gnn.py` so the cache system is now modular: one cached static graph file per city and one cached temporal tensor file per year, with per-year summary stats used to fit train-only scalers without rereading parquet weather data.
    - Updated fold assembly in training to load the cached static graph once, aggregate scaler statistics from the requested `train_years`, and then concatenate the requested yearly tensors along the time dimension for both train and validation sets.
    - Refreshed `UrbanFlow_Training_Server.ipynb` and `UrbanFlow_Validation_Server.ipynb` so both notebooks warm the static graph plus yearly tensor caches first, while the validation notebook now audits datasets assembled dynamically from those yearly cache files.
- **Impact:** Temporal data is no longer duplicated per fold, yearly cache reuse is much more storage-efficient, and both audit and training runs should spend far less time rebuilding the same historical sequences.
- **Timestamp:** April 3, 2026

---
## Step 108: Add Live Drive Offload for Training Visualizations
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** The training server was hitting severe disk pressure, and interactive maps plus visualization artifacts created during training were accumulating locally until the final manual sync step.
- **Fixes Applied:**
    - Updated `UrbanFlow_Training_Server.ipynb` so the training cell now starts a background live-offload loop during training.
    - Added periodic `rclone move` handling for completed visualization/map directories under the local experiment output tree, with a final flush at task completion and notebook shutdown.
    - Kept resume-critical checkpoint files local while moving non-critical visual artifacts off the server to reduce storage pressure during long runs.
- **Impact:** Training visualizations should now leave the server continuously instead of waiting for the end-of-run sync step, which helps contain disk usage on space-constrained HPC environments.
- **Timestamp:** April 3, 2026

---
## Step 109: Add Feature-Level Audit Diagnostics for Extreme Scaled Values
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** The standalone validation audit was correctly flagging extreme scaled dynamic values, but its report only surfaced a single fold-wide maximum, which made it hard to tell which feature and which cached year were actually causing the spike.
- **Fixes Applied:**
    - Extended `model_training/train_gnn.py` so validation stats can reconstruct scaled yearly diagnostics from the modular tensor caches and cached scaler stats derived from `train_years`.
    - Enhanced `audit_urban_graph_data(...)` to report the top dynamic features by absolute scaled magnitude and to include the worst feature/year inside the warning text when extreme values are detected.
    - Updated `UrbanFlow_Validation_Server.ipynb` to pass `train_years` into the validation-stats helper and attach the new `scaled_dynamic_diagnostics` block into each audit payload/report.
- **Impact:** Validation now points directly to the offending dynamic channel and year, making it much faster to debug scaling bugs or pathological hydrology features before starting an expensive training run.
- **Timestamp:** April 3, 2026

---
## Step 110: Stabilize Runoff Feature and Add Targeted Year Cache Rebuilds
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** Audit diagnostics showed that the extreme scaled values were coming almost entirely from `runoff_depth_mm`, with only a handful of years producing the pathological spikes. Rebuilding every cache file would have been expensive and unnecessary on the constrained HPC server.
- **Fixes Applied:**
    - Updated `model_training/train_gnn.py` so `runoff_depth_mm` is log-stabilized before it is cached and later scaled, which compresses the heavy hydrologic tail without changing the rest of the dynamic feature pipeline.
    - Added a temporal feature cache version marker to the yearly cache hash so stale yearly tensor/stat files are invalidated automatically when the runoff feature engineering changes, while the static graph cache remains untouched.
    - Extended `precompute_yearly_tensor_caches(...)` plus both server notebooks to support `YEAR_CACHE_REBUILD_YEARS`, allowing only specific years to be recomputed while all other yearly caches restore from disk as usual.
- **Impact:** The unstable runoff channel is now much less likely to dominate z-score scaling, and cache refreshes can be limited to the suspect years instead of forcing a full recache of the entire city timeline.
- **Timestamp:** April 3, 2026

---
## Step 111: Default Validation Notebook to Full Report-First Coverage
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** Before choosing any targeted yearly rebuilds, the safer workflow is to run the validation notebook in a report-first mode that covers the full city timeline and every expanding-window fold.
- **Fixes Applied:**
    - Updated `UrbanFlow_Validation_Server.ipynb` comments and startup prints so the notebook clearly defaults to full-year cache coverage, full-fold auditing, and no targeted rebuild years.
    - Added an explicit validation-mode print so it is obvious at runtime whether the notebook is generating a full report or a sampled one.
- **Impact:** The audit workflow is now less ambiguous, making it easier to collect a complete report first and then decide on the smallest necessary cache/data fix.
- **Timestamp:** April 3, 2026

---
## Step 112: Add Restore-Only Full Report Notebook
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** The user needed a clean audit workflow that generates a full validation report without any hidden repo pulls, data fetches, cache warmups, or cache rebuilds.
- **Fixes Applied:**
    - Created `UrbanFlow_Validation_Report_Only.ipynb` as a separate restore-only audit notebook.
    - Added preflight checks that verify local staged data, the server venv, the static graph cache, and every yearly temporal cache/hash before the report runs.
    - Configured the notebook to abort if any cache is missing or stale instead of rebuilding it, so the run remains strictly report-only.
- **Impact:** There is now a dedicated notebook for generating a full audit report from existing artifacts only, making it safe to inspect current cache health before changing any data or feature engineering.
- **Timestamp:** April 3, 2026

---
## Step 113: Consolidate Back to a Single Validation Notebook
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** The restore-only audit notebook made the validation flow too fragmented. The cleaner workflow is one validation notebook that verifies cache health, rebuilds only missing/stale years when needed, and then runs the full audit.
- **Fixes Applied:**
    - Updated `UrbanFlow_Validation_Server.ipynb` so Cell 5B now checks existing yearly caches first, reports valid/missing/stale years, and selectively rebuilds only the needed years unless a manual override is provided.
    - Kept the full-audit cell gated behind that cache-check step so the notebook has a single clear path: verify, selectively rebuild if needed, then audit all folds.
    - Removed `UrbanFlow_Validation_Report_Only.ipynb` to reduce notebook sprawl and make `UrbanFlow_Validation_Server.ipynb` the single validation entry point again.
- **Impact:** Validation is simpler to operate, avoids unnecessary full recaches, and no longer requires deciding between multiple overlapping audit notebooks.
- **Timestamp:** April 3, 2026

---
## Step 114: Add Low-Disk Cache Cleanup During Validation Prep
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** The HPC server was running under severe disk pressure, so even selective cache rebuilds needed to free obsolete artifacts first instead of briefly storing both stale and fresh copies.
- **Fixes Applied:**
    - Added `YEAR_CACHE_DELETE_STALE_BEFORE_REBUILD` and `YEAR_CACHE_DELETE_LEGACY_FOLD_CACHE` controls to `UrbanFlow_Validation_Server.ipynb`.
    - Updated the cache-prep subprocess to delete stale yearly cache files right before rebuilding those same years, and to optionally remove old `fold_*` cache artifacts that the modular yearly cache system no longer uses.
    - Surfaced deleted-file counts in the notebook output and cache-status manifest so disk-saving behavior is visible during the run.
- **Impact:** Validation prep now reclaims disk from obsolete cache artifacts automatically, which makes selective rebuilds safer on a nearly full server without deleting valid yearly caches that can still be reused.
- **Timestamp:** April 3, 2026

---
## Step 115: Surface Temporal Cache Version in Validation Prep
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** The audit numbers were not changing after a runoff-stabilization patch, so we needed the validation notebook to prove which temporal cache version and runoff cap the HPC runtime was actually importing before any rebuild/audit began.
- **Fixes Applied:**
    - Updated `UrbanFlow_Validation_Server.ipynb` to import `TEMPORAL_FEATURE_CACHE_VERSION` and `RUNOFF_DEPTH_CAP_MM` from `model_training/train_gnn.py`.
    - Added those values to the cache-check subprocess logs and the saved cache-status JSON manifest.
    - Printed both values again in the notebook summary after the subprocess finishes so mismatches are visible immediately in the notebook output.
- **Impact:** HPC validation runs now make the active temporal cache version and runoff cap explicit, which should make stale-code or wrong-branch debugging much faster.
- **Timestamp:** April 5, 2026

---
## Step 116: Remove Cached Runoff Depth from Dynamic Training Features
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** Even after adding a capped `log1p` transform, validation audits showed that `runoff_depth_mm` was still dominating the scaled dynamic tensors while the underlying rainfall, API, and CN channels remained comparatively well-behaved.
- **Fixes Applied:**
    - Updated `model_training/train_gnn.py` to remove `runoff_depth_mm` from the cached yearly dynamic feature set while retaining `precipitation_mm`, `api`, `soil_moisture`, and `cn_dynamic`.
    - Bumped the temporal cache version to `drop_runoff_depth_v3` so existing yearly caches are invalidated automatically when the feature layout changes.
    - Kept hydrologic CN-related computation available where needed, but stopped carrying the unstable derived runoff channel into downstream cached tensors and scaling diagnostics.
- **Impact:** The yearly cache layout is now simpler and less prone to pathological scaling, which should make validation and training focus on the more stable hydrometeorological signals.
- **Timestamp:** April 7, 2026

---
## Step 117: Make Validation Cache Prep Tolerate Optional Runoff Cap Metadata
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** Once `runoff_depth_mm` and its cap constant were removed from the cached feature pipeline, the validation notebook still tried to hard-import `RUNOFF_DEPTH_CAP_MM`, causing cache-check runs to fail before any rebuild could start.
- **Fixes Applied:**
    - Updated `UrbanFlow_Validation_Server.ipynb` so the cache-check subprocess imports `model_training.train_gnn` once and reads `TEMPORAL_FEATURE_CACHE_VERSION` / `RUNOFF_DEPTH_CAP_MM` via `getattr(...)`.
    - Preserved the version-and-cap reporting in notebook logs and the saved cache manifest while allowing `RUNOFF_DEPTH_CAP_MM` to be absent.
    - Kept the rest of the validation cache-check flow unchanged so the notebook still verifies, selectively rebuilds, and then audits in the same order.
- **Impact:** Validation cache prep is now resilient to future feature-pipeline cleanups and no longer breaks just because a previously logged optional constant has been removed.
- **Timestamp:** April 7, 2026

---
## Step 118: Use Affinity-Aware CPU Defaults Across Training and Extraction
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** The HPC environment exposed far more CPU cores than the old hardcoded defaults used by hazard extraction and training workers, which left available server capacity underutilized when the notebooks or scripts did not pass an explicit worker count.
- **Fixes Applied:**
    - Added an affinity-aware available-core helper in the Python pipeline so Linux jobs can respect `os.sched_getaffinity(0)` instead of relying only on `os.cpu_count()`.
    - Updated `data_pipeline/hazard_engine.py` and `model_training/train_gnn.py` defaults to derive worker counts from the available CPU allotment instead of older low fixed values.
    - Refreshed `UrbanFlow_Training_Server.ipynb`, `UrbanFlow_Extraction_Colab.ipynb`, and `UrbanFlow_Colab_Master.ipynb` so they explicitly pass through detected CPU worker counts when launching extraction or training subprocesses.
- **Impact:** Notebook and script launches now align better with the cores actually allocated to the job environment, making CPU-bound preparation stages easier to scale intentionally.
- **Timestamp:** April 7, 2026

---
## Step 119: Parallelize Year-Cache Rebuilds in Controlled Small Batches
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** Rebuilding all stale yearly caches at once created too many idle Python workers and wasted memory, while rebuilding fully serially underused the server. The validation prep step needed a smaller, predictable middle ground.
- **Fixes Applied:**
    - Extended `UrbanFlow_Validation_Server.ipynb` with `YEAR_CACHE_REBUILD_BATCH_SIZE` and `YEAR_CACHE_REBUILD_WORKERS` controls so cache refreshes can be chunked and parallelized intentionally.
    - Reworked the cache-prep subprocess in the validation notebook to rebuild years batch-by-batch and to run a limited number of per-year cache builds concurrently inside each batch.
    - Added explicit notebook/subprocess logging for batch size, worker count, batch membership, and per-year completion so runtime behavior is obvious during long HPC rebuilds.
- **Impact:** Year-cache refreshes can now use a few cores at a time without recreating the earlier “too many idle workers” problem, making the rebuild stage more stable on memory-constrained servers.
- **Timestamp:** April 7, 2026

---
## Step 120: Raise Validation Rebuild Parallelism to Four-at-a-Time
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** After confirming that small-batch rebuilds were much healthier on the HPC server, the next step was to modestly increase throughput without returning to the earlier uncontrolled full-core fanout.
- **Fixes Applied:**
    - Updated `UrbanFlow_Validation_Server.ipynb` defaults to `YEAR_CACHE_REBUILD_BATCH_SIZE = 4` and `YEAR_CACHE_REBUILD_WORKERS = 4`.
    - Kept the same batched rebuild flow and logging so the notebook still makes it clear how many years and workers are active at a time.
- **Impact:** Validation cache prep should now make better use of the server while staying bounded enough to avoid the memory-heavy many-worker pattern seen in earlier runs.
- **Timestamp:** April 7, 2026

---
## Step 121: Scaffold the Cloudflare Edge Platform and Hugging Face Inference Service
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** The web product needed to move beyond the earlier monolithic serving assumptions and adopt the target production split: Cloudflare Pages for UI, a Worker as the only public API boundary, and a private Hugging Face inference surface for heavy model execution.
- **Fixes Applied:**
    - Added a new `cloudflare-worker/` workspace with a Hono-based API entrypoint, request validation, rate limiting, saved-map persistence helpers, Hugging Face proxy client, and initial D1 migration scaffolding.
    - Added a new `hf-inference/` workspace with FastAPI app wiring, auth checks, health/status modeling, artifact access helpers, and a prediction service skeleton designed for yearly modular cache loading.
    - Expanded the web app scaffold in `frontend/` so the repo now has a dedicated edge-oriented frontend surface instead of relying on the older backend/UI assumptions alone.
- **Impact:** UrbanFlow now has a clear production-oriented platform skeleton that separates UI, edge orchestration, and heavyweight inference into the right deployment surfaces.
- **Timestamp:** April 11, 2026

---
## Step 122: Add Edge Deployment Runbooks and Refresh Platform Documentation
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** Once the new edge architecture existed in code, the repo needed deployment guidance that was specific to Cloudflare bindings, Worker secrets, Hugging Face runtime expectations, and the overall end-to-end flow.
- **Fixes Applied:**
    - Updated `README.md` to reflect the new edge-platform direction more clearly.
    - Added `docs/EDGE_DEPLOYMENT.md` with deployment guidance for Pages, Workers, D1, R2, and the Hugging Face inference service.
    - Refreshed `docs/PROJECT_GUIDE.md` so architectural guidance better matches the emerging production split.
- **Impact:** The repo now documents not just how UrbanFlow is trained, but how the production web platform is expected to be deployed and operated.
- **Timestamp:** April 11, 2026

---
## Step 123: Centralize Runtime Configuration for the Web Platform
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** The frontend, Worker, and inference service were all beginning to accumulate repeated city defaults, timing values, prefixes, and deployment toggles, which would make cross-surface changes brittle very quickly.
- **Fixes Applied:**
    - Added `configs/web_platform.json` as a shared runtime configuration source for the web stack.
    - Wired `cloudflare-worker/`, `frontend/`, and `hf-inference/` to read shared config-backed values instead of repeating the same literals in multiple places.
    - Centralized defaults covering city metadata, supported cities, wake-up behavior, map coordinates, storage prefixes, and edge-facing runtime controls.
- **Impact:** Platform behavior is now easier to reason about and safer to update because the main runtime knobs are defined once and consumed consistently across surfaces.
- **Timestamp:** April 11, 2026

---
## Step 124: Add Contract Tests for the Cloudflare Worker Edge API
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** The Worker is the public contract boundary for the platform, so its request validation, cold-start translation, rate limiting, and persistence behavior needed explicit tests before further frontend/backend coupling was added.
- **Fixes Applied:**
    - Added `cloudflare-worker/test/edge.test.mjs` with a lightweight test harness for Worker behavior.
    - Covered payload validation, rate-limiting behavior, and cold-start handling that folds upstream `503`, `504`, and boot-time `429` responses into `202 waking_up` responses for the frontend.
    - Added coverage for saved-map persistence paths so the Worker stores metadata in D1 while using R2 for heavier snapshot payloads.
- **Impact:** The edge API now has automated regression coverage around its most important production behaviors, especially the wake-up and persistence flows the frontend depends on.
- **Timestamp:** April 11, 2026

---
## Step 125: Harden Hugging Face Inference Startup and Add Service-Level Tests
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** The Hugging Face service needed to boot more defensively in constrained environments and remain testable even when heavyweight artifact loading or graph-library imports were unavailable locally.
- **Fixes Applied:**
    - Reworked `hf-inference/hf_inference/app/main.py` and related runtime code so artifact/service initialization is lazy and easier to test safely.
    - Added a test-mode warmup bypass and centralized CPU-safe artifact loading behavior, including explicit `map_location` handling for checkpoint loads.
    - Added pytest coverage for health reporting, bearer-token enforcement, fake-runtime prediction flows, unsupported-city rejection, and timestamp/runtime behavior in `hf-inference/tests/`.
- **Impact:** The inference service is now significantly more resilient during startup and much easier to validate without needing a full production artifact environment every time.
- **Timestamp:** April 11, 2026

---
## Step 126: Switch Inference Artifacts Toward Dataset-Backed Loading and Stronger Runtime Definitions
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** The early inference scaffold still needed more portable artifact-loading behavior and clearer runtime model definitions to support remote serving without depending on the exact HPC filesystem layout.
- **Fixes Applied:**
    - Updated `hf-inference/hf_inference/app/artifact_store.py`, `config.py`, and `service.py` to support a dataset-backed artifact path and stronger startup/runtime handling.
    - Added `hf-inference/hf_inference/app/model_defs.py` so model/runtime definitions are more explicit and portable inside the serving surface.
    - Refined startup/README/env examples so the Hugging Face deployment path is clearer and less tightly coupled to older local assumptions.
- **Impact:** The inference service is better aligned with a real hosted deployment model, where artifacts and model definitions need to be transportable and boot behavior must be more defensive.
- **Timestamp:** April 15, 2026

---
## Step 127: Make the Worker More Resilient to Upstream Wake-Up and Origin Variance
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** The Worker needed to deal more gracefully with real upstream variability from the private inference service, while also supporting a cleaner deployment story across multiple frontend origins.
- **Fixes Applied:**
    - Hardened `cloudflare-worker/src/hfClient.ts` so upstream failures are handled more defensively.
    - Added dynamic CORS allowlist support and related utility/config updates across `cloudflare-worker/src/index.ts`, `utils.ts`, and `wrangler.toml`.
    - Tightened saved-map/config typing and documentation so the Worker is easier to operate across environments.
- **Impact:** The public edge boundary is now better prepared for real wake-up/error conditions and more flexible when the frontend origin or deployment topology changes.
- **Timestamp:** April 15, 2026

---
## Step 128: Route Backend Predictions Through the Worker Wake-Up Contract
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** Even with the Worker and HF service in place, older backend routes still needed to align with the new proxy model so all prediction requests follow the same waking/ready semantics.
- **Fixes Applied:**
    - Reworked `backend/app/api/routes.py` so prediction requests are routed through the Worker-oriented proxy flow.
    - Added support for returning the new `waking_up` style response behavior instead of assuming immediate inference availability.
- **Impact:** Prediction routing is now more consistent across the stack, which reduces architectural drift between the legacy backend surface and the new edge-first serving model.
- **Timestamp:** April 15, 2026

---
## Step 129: Build the Frontend Toward the Cinematic Heatmap-Driven Product Flow
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** The web app needed to evolve from earlier map scaffolding into the intended product flow: a richer spatial dashboard with cinematic transitions, city-aware controls, and a prediction-first visualization model.
- **Fixes Applied:**
    - Expanded `frontend/src/App.jsx` and `frontend/src/App.css` with the newer scene flow, map interactions, and dashboard-oriented UI behavior.
    - Added support for heatmap-centric prediction views, city switching, and updated frontend dependencies/config to support the newer rendering path.
    - Refined the shared platform config to better support the frontend’s evolving runtime needs.
- **Impact:** The frontend is now much closer to the intended product experience and is better aligned with the Cloudflare Worker and inference-service contract it will sit on top of.
- **Timestamp:** April 15, 2026

---
## Step 130: Add Deployment Secret Checklists for the New Edge Stack
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** As the new edge stack solidified, the repo needed explicit secret/reference docs so deployments would not rely on memory or ad hoc environment setup.
- **Fixes Applied:**
    - Added `docs/HF_SPACE_SECRETS_VALUES.md` to capture Hugging Face Space secret requirements.
    - Added `docs/R2_CREDENTIAL_CARDS.md` to capture the Cloudflare R2 credential/reference setup.
    - Refined `docs/EDGE_DEPLOYMENT.md` and `.gitignore` to better support the operational deployment workflow.
- **Impact:** Deployment preparation is now less error-prone because the critical cross-platform secret requirements are documented in one place.
- **Timestamp:** April 15, 2026

---
## Step 131: Prepare Repo-Local Tensor Cache Mirroring from the Jupyter Server
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** The yearly Bengaluru tensor caches needed to be mirrored from the remote Jupyter/HPC environment into the local repo workspace for inspection and future artifact management, but without polluting Git history or requiring large zip archives.
- **Fixes Applied:**
    - Added `data/server_tensor_caches/` to the root `.gitignore` so locally mirrored cache artifacts remain outside version control.
    - Verified key-based SSH access to the Jupyter server and confirmed the remote cache layout under `.cache/training/bengaluru/` plus the saved yearly cache manifest.
    - Established a resumable SCP-based workflow that can download only the missing cache files into the repo-local `data/server_tensor_caches/` path.
- **Impact:** Remote yearly tensor caches can now be mirrored locally in a controlled way without bloating the repository or forcing a one-shot archive download.
- **Timestamp:** April 15, 2026

---
## Step 132: Complete HF Dataset Artifact Upload and Wire Hosted Inference Assets
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** The hosted inference path required the full Bengaluru artifact bundle (model snapshot, static graph, and yearly dynamic caches) to be available from the private Hugging Face dataset source used by the service.
- **Fixes Applied:**
    - Uploaded Bengaluru model and cache artifacts to the private dataset repository under the expected `models/` and `yearly-cache/` paths.
    - Verified dataset file layout alignment with inference runtime key conventions.
    - Confirmed large-file transfer via LFS-backed upload workflow.
- **Impact:** Hosted inference now has access to the full artifact surface required for year-specific prediction loading.
- **Timestamp:** April 15, 2026

---
## Step 133: Harden Cloudflare Worker CORS, Upstream Handling, and Optional R2 Paths
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** Production frontend calls were blocked by static CORS origin settings, while transient upstream states were surfacing as hard failures more often than desired.
- **Fixes Applied:**
    - Added dynamic origin resolution and wildcard-aware allowlist behavior in Worker CORS utilities.
    - Expanded `wrangler.toml` origin configuration to include Pages production and preview domains.
    - Added upstream timeout controls plus defensive wake-up translation behavior for transient inference failures.
    - Made saved-map artifact paths explicitly optional when R2 bindings are not configured.
- **Impact:** Browser requests from deployed Pages domains now pass preflight correctly, and wake-up periods are handled more gracefully at the edge boundary.
- **Timestamp:** April 15, 2026

---
## Step 134: Align Frontend Runtime API Targeting and Replace Mapbox Dependency Path
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** Deployed frontend builds were intermittently attempting local API calls, and the map layer needed to avoid card-gated token requirements.
- **Fixes Applied:**
    - Migrated frontend map rendering to MapLibre-based integration and free style URL usage.
    - Added MapLibre CSS/runtime wiring and dependency updates.
    - Removed localhost default API fallback from deployed runtime config by pinning default API base to the live Worker URL unless explicitly overridden.
    - Redeployed both production and preview Pages branches after verification builds.
- **Impact:** Deployed frontend bundles now target the public Worker endpoint consistently and no longer depend on Mapbox token provisioning.
- **Timestamp:** April 15, 2026

---
## Step 135: Fix HF Runtime Prediction Stability and Root Probe Behavior
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** The Space runtime encountered inference instability (import/tensor-shape/runtime transitions) and root probe requests were generating `404` noise.
- **Fixes Applied:**
    - Added fallback model import support for standalone Space runtime packaging.
    - Corrected dynamic tensor window ordering in prediction flow to match model input expectations.
    - Added a root (`/`) endpoint in the FastAPI app so signed root probes return `200` with service metadata.
    - Restarted Space runtime and validated authenticated `GET /`, `GET /health`, and `POST /predict` behavior.
- **Impact:** Space startup/probe behavior is cleaner, and end-to-end prediction stability improved after runtime alignment fixes.
- **Timestamp:** April 15, 2026

---
## Step 136: Publish Structured Multi-Commit Newarch Update Series
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** The repo needed the day’s platform work captured as reviewable, domain-grouped commits instead of a single mixed change.
- **Fixes Applied:**
    - Created and pushed a multi-commit sequence on `newarch`, grouped by inference service, Worker edge layer, backend proxy integration, frontend UX/map stack, and deployment documentation.
    - Verified remote push completion to GitHub for the updated `newarch` branch head.
    - Kept temporary local upload staging folders out of version control.
- **Impact:** The branch history is now easier to review, cherry-pick, and audit across platform surfaces.
- **Timestamp:** April 15, 2026

---
## Step 137: Record Commit and Deployment Audit Trail for Edge Rollout
- **Role:** Senior Full-Stack MLOps Engineer (Harsh)
- **Context:** The rollout needed an explicit audit entry containing exact commit IDs and active deployment endpoints for reproducibility and operations handoff.
- **Fixes Applied:**
    - Captured GitHub `newarch` commit sequence used for the edge rollout:
        - `e9a0414` (`feat(hf-inference): switch artifacts to HF dataset and harden startup/runtime`)
        - `486eb53` (`feat(worker): add resilient upstream handling and dynamic CORS allowlist`)
        - `ed71485` (`feat(backend): implement predict route via worker proxy with waking response`)
        - `3a2e4d1` (`feat(frontend): cinematic map flow, heatmaps, city switcher, and MapLibre`)
        - `d15ecb6` (`docs(deploy): add edge deployment runbooks and secret checklists`)
        - `c30882d` (`docs(log): update project log through edge platform work`)
    - Captured active edge and frontend deployment endpoints used during verification:
        - Worker API: `https://urbanflow-api.successstairway52.workers.dev`
        - HF Space host: `https://na0xy-urbanflow-inference.hf.space`
        - Frontend production alias: `https://urbanflow-frontend.pages.dev`
        - Frontend preview alias: `https://newarch.urbanflow-frontend.pages.dev`
        - Latest recorded production deployment URL: `https://b94ca271.urbanflow-frontend.pages.dev`
        - Latest recorded preview deployment URL: `https://44814806.urbanflow-frontend.pages.dev`
- **Impact:** Release verification now includes a concrete source-to-runtime audit trail, making support, rollback, and handoff materially easier.
- **Timestamp:** April 15, 2026
