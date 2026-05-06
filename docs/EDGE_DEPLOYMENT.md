# Edge Deployment Guide

This guide describes the production web deployment path for UrbanFlow:

- Cloudflare Pages for the React/Vite frontend
- Cloudflare Workers for the public API gateway
- Cloudflare D1 for saved map metadata and optional rate-limit tracking
- Hugging Face Dataset Hub for model artifacts and yearly tensor caches
- Cloudflare R2 for optional saved map snapshots
- Hugging Face Docker Space for private FastAPI inference

For a quick secret-and-binding checklist, see `docs/R2_CREDENTIAL_CARDS.md`.
For concrete Hugging Face Space secret values, see `docs/HF_SPACE_SECRETS_VALUES.md`.

## Architecture

Request flow:

1. Frontend calls the Cloudflare Worker.
2. Worker validates input, rate limits, and injects the Hugging Face bearer secret.
3. Worker proxies the request to the Hugging Face Space.
4. Hugging Face loads model artifacts from R2 and runs inference.
5. Worker returns the prediction response or a `202 waking_up` cold-start response.

## 1. Frontend (Cloudflare Pages)

Workspace: [frontend](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/frontend)

Required environment variables:

- `VITE_WORKER_API_BASE`
- `VITE_MAPBOX_TOKEN`

Build command:

```bash
cd frontend
npm install
npm run build
```

Deploy the `dist/` output to Cloudflare Pages.

## 2. Cloudflare Worker

Workspace: [cloudflare-worker](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/cloudflare-worker)

Required bindings and secrets:

- D1 database bound as `DB`
- `HF_SECRET_TOKEN`
- `HF_BASE_URL`
- `ALLOWED_ORIGIN`
- Optional: R2 bucket bound as `ARTIFACTS` (required only for `/api/maps` artifact storage)
- optional tuning values in `wrangler.toml`

Local development:

```bash
cd cloudflare-worker
npm install
copy .dev.vars.example .dev.vars
npm run dev
```

Create the D1 schema:

```bash
npx wrangler d1 migrations apply urbanflow-db
```

Deploy:

```bash
npm run deploy
```

For the current Pages project rename, make sure `ALLOWED_ORIGIN` matches the live Pages hostname family, for example:

```toml
ALLOWED_ORIGIN = "http://localhost:5173,https://quantis.pages.dev,https://*.quantis.pages.dev"
```

If Cloudflare Pages environment variables were created under the old project/subdomain, update them in the Pages dashboard so the frontend points at the correct Worker URL after rebuild.

## 3. Hugging Face Inference Space

Workspace: [hf-inference](/D:/Code/Major%20Project/Geospatial-Urban-Flood-Analytics/hf-inference)

Required secrets:

- `HF_SECRET_TOKEN`
- `HF_ARTIFACT_REPO_ID`
- optional `HF_ARTIFACT_REPO_TYPE`, `HF_ARTIFACT_REVISION`, `HF_ARTIFACT_TOKEN`
- optional `MODEL_PREFIX`, `CACHE_PREFIX`, `DEFAULT_CITY`

Expected artifact layout in Hugging Face dataset repo:

- `models/<city>/best_model.pt`
- `models/<city>/config_snapshot.yaml`
- `yearly-cache/<city>/<city>_static_graph.pt`
- `yearly-cache/<city>/<city>_dynamic_<year>.pt`

Local container test:

```bash
docker build -f hf-inference/Dockerfile -t urbanflow-hf .
docker run --env-file hf-inference/.env.example -p 7860:7860 urbanflow-hf
```

## 4. Optional Cloudflare R2 Layout

Recommended prefix when using Worker saved maps:

- `models/<city>/...`
- `yearly-cache/<city>/...`
- `saved-maps/<city>/<year>/<uuid>.json.gz`

Saved map metadata goes to D1; payload blobs go to R2 only.

## 5. Cold Start Behavior

The Worker normalizes Hugging Face warmup responses:

- upstream `503`, `504`, or warmup `429`
- become Worker `202`
- response payload:

```json
{
  "status": "waking_up",
  "retry_in": 5000
}
```

The frontend should keep polling through the Worker only.

## 6. First Deploy Checklist

1. Upload the model artifacts and yearly caches to R2.
2. Create the D1 database and apply the Worker migration.
3. Set Worker secrets and R2 bindings.
4. Set Hugging Face Space secrets for R2 and the shared bearer token.
5. Deploy the Worker.
6. Deploy the frontend with the Worker URL and Mapbox token.
7. Verify:
   - Worker `/health`
   - HF `/health`
   - cold-start `202` loop
   - successful prediction response
   - save-map flow to R2 + D1
