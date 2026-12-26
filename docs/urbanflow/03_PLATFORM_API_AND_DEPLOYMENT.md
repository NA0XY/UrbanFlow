# UrbanFlow Platform API And Deployment

## 1. Hosted Architecture

UrbanFlow separates the public API boundary from private model execution:

```mermaid
flowchart LR
  UI["Frontend"] --> WK["Cloudflare Worker"]
  WK --> D1["Cloudflare D1"]
  WK --> R2["Optional R2 snapshot store"]
  WK --> HF["Private Hugging Face FastAPI runtime"]
  HF --> DS["Private Hugging Face Dataset artifacts"]
```

This split reduces the public attack surface and allows the runtime to warm model and tensor artifacts independently of the frontend.

## 2. Cloudflare Worker

The Worker is implemented in `cloudflare-worker/src/`.

### 2.1 Routes

| Method | Route | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Worker and upstream status |
| `POST` | `/api/predict` | Validated prediction request |
| `POST` | `/api/maps` | Save map metadata and optional artifact |
| `GET` | `/api/maps` | List saved maps |
| `GET` | `/api/maps/:id` | Read saved-map metadata |
| `GET` | `/api/maps/:id/artifact` | Read optional saved snapshot |

### 2.2 Worker Responsibilities

- Validate payloads with Zod.
- Reject unsupported city identifiers.
- Enforce prediction rate limits.
- Inject the private Hugging Face bearer token.
- Convert upstream cold-start and availability failures into frontend-safe responses.
- Store saved-map metadata in D1.
- Use R2 only for optional saved snapshots.
- Apply dynamic CORS configuration.

### 2.3 D1 Schema

`cloudflare-worker/migrations/0001_init.sql` defines:

- `saved_maps`
- `rate_limit_events`
- supporting indexes

No larger application database is established in the audited repository.

## 3. Private Hugging Face Runtime

The FastAPI service is implemented under `hf-inference/hf_inference/app/`.

### 3.1 Responsibilities

- Enforce bearer-token authentication.
- Download model, configuration, static graph, and yearly tensor artifacts from a private Hugging Face Dataset repository.
- Warm the default city.
- Lazily load yearly tensors.
- Run model inference.
- Return compact prediction rows.

### 3.2 Compact Prediction Rows

The runtime returns values shaped conceptually as:

```json
{
  "h3": "H3 cell identifier",
  "p": 0.82,
  "d": 0.31,
  "u": 0.07
}
```

Interpretation:

| Field | Meaning | Confidence |
| --- | --- | --- |
| `h3` | Spatial cell identifier | Strong |
| `p` | Flood-risk probability-like score | Primary supported model output |
| `d` | Hazard or depth-like output | Experimental; do not present as calibrated measured depth |
| `u` | MC-dropout uncertainty-like estimate | Useful model uncertainty indicator |

## 4. Multi-City Limitation

The web-platform configuration advertises multiple city identifiers. However, the audited Hugging Face runtime warms the default city and does not establish equivalent hosted artifact loading for every configured city.

The correct current statement is:

> The platform is multi-city-configurable and Bengaluru-ready. Additional cities require completed artifacts, validation, and runtime loading support before they should appear as production-ready inference options.

## 5. Legacy Local Backend

`backend/` remains useful for local workflows:

- `GET /`
- `GET /api/predict/{city_name}`
- `POST /api/admin/label_event`

The prediction route now proxies the Worker path. Optional Redis caching is supported. The admin event path provides a bearer-protected manual-feedback surface.

This backend should be documented as a local and compatibility layer, not the primary public architecture.

## 6. Frontend Integration Contract

The transitional tracked frontend uses MapLibre and DeckGL to display model outputs and interact with Worker endpoints.

### 6.1 Frontend Responsibilities

- Select a city.
- Request inference.
- Handle Worker cold-start responses.
- Render H3 risk values.
- Save map metadata when requested.
- Clearly label experimental fields.

### 6.2 Replacement Frontend Boundary

The separately developed frontend under `D:\aib\UrbanFlow` is expected to replace or substantially evolve the tracked frontend. The stable contract is therefore:

- Worker base URL;
- prediction request schema;
- compact response rows;
- cold-start behavior;
- saved-map routes;
- supported-city readiness list;
- and visual labeling rules for proxy outputs.

The final replacement frontend should not generate synthetic risk values when the user believes they are viewing model inference.

## 7. Configuration Reference

| File | Responsibility |
| --- | --- |
| `configs/web_platform.json` | Public platform configuration, supported-city declarations, storage prefixes, map settings |
| `cloudflare-worker/wrangler.toml` | Worker bindings and deployment values |
| `hf-inference/hf_inference/app/config.py` | Private runtime environment configuration |
| `.env.example` | Local environment template |
| `docker-compose.yml` | Local compatibility stack |

## 8. Deployment Evolution

Older documents mention R2 model artifacts. The current runtime downloads model artifacts from a private Hugging Face Dataset repository. R2 remains optional for saved map snapshots.

Documentation and deployment checklists should use this corrected model:

```text
Model artifacts: private Hugging Face Dataset
Private compute: Hugging Face FastAPI runtime
Public gateway: Cloudflare Worker
Metadata: Cloudflare D1
Optional saved snapshots: Cloudflare R2
```

## 9. Worker Contract Verification

The local Worker test suite covers:

- invalid payload rejection;
- unsupported-city rejection;
- upstream `429`, `503`, and `504` handling;
- successful private-token forwarding;
- prediction rate limiting;
- and D1 plus R2 saved-map behavior.

At documentation-generation time, all `8` Worker tests passed locally.

