# UrbanFlow Cloudflare Worker

This Worker is the only public API boundary for the web application.

Responsibilities:

- validates frontend prediction requests
- rate limits heavy ML inference calls
- proxies inference requests to the Hugging Face Space
- translates upstream warm-up failures into frontend-friendly `202 waking_up`
- persists saved map metadata in D1
- stores saved map artifacts in R2

Before deployment:

1. Create the D1 database and apply the migration in `migrations/0001_init.sql`.
2. Create the R2 bucket for saved map artifacts.
3. Set the `HF_SECRET_TOKEN` secret with `wrangler secret put HF_SECRET_TOKEN`.
4. Update `wrangler.toml` with the real `database_id`, `bucket_name`, and `HF_BASE_URL`.
