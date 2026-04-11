# UrbanFlow Hugging Face Inference Service

FastAPI inference runtime for the private Hugging Face Docker Space.

Responsibilities:

- boots quickly and reports warmup progress on `/health`
- downloads model and yearly tensor artifacts from Cloudflare R2
- keeps the static graph and the most recently requested yearly tensors in memory
- verifies the shared bearer token before serving predictions
- returns compact flat JSON rows for the Cloudflare Worker proxy

Required environment variables:

- `HF_SECRET_TOKEN`
- `R2_ACCESS_KEY_ID`
- `R2_SECRET_ACCESS_KEY`
- `R2_BUCKET_NAME`
- `R2_ENDPOINT_URL`
- `MODEL_PREFIX` (defaults to `models`)
- `CACHE_PREFIX` (defaults to `yearly-cache`)
- `DEFAULT_CITY` (defaults to `bengaluru`)
