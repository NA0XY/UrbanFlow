# UrbanFlow Hugging Face Inference Service

FastAPI inference runtime for the private Hugging Face Docker Space.

Responsibilities:

- boots quickly and reports warmup progress on `/health`
- downloads model and yearly tensor artifacts from a private Hugging Face Dataset repository
- keeps the static graph and the most recently requested yearly tensors in memory
- verifies the shared bearer token before serving predictions
- returns compact flat JSON rows for the Cloudflare Worker proxy

Required environment variables:

- `HF_SECRET_TOKEN`
- `HF_ARTIFACT_REPO_ID` (example: `your-username/urbanflow-caches`)
- `HF_ARTIFACT_REPO_TYPE` (default: `dataset`)
- `HF_ARTIFACT_REVISION` (default: `main`)
- `HF_ARTIFACT_TOKEN` (optional; defaults to `HF_SECRET_TOKEN`)
- `HF_ARTIFACT_CACHE_DIR` (optional cache path)
- `MODEL_PREFIX` (defaults to `models`)
- `CACHE_PREFIX` (defaults to `yearly-cache`)
- `DEFAULT_CITY` (defaults to `bengaluru`)
- `HF_SKIP_ARTIFACT_WARMUP` (optional test/dev override; set to `1` to skip startup artifact warmup)

Local tests:

```bash
pip install -r hf-inference/requirements-dev.txt
PYTHONPATH=hf-inference:. HF_SECRET_TOKEN=test-secret HF_SKIP_ARTIFACT_WARMUP=1 pytest hf-inference/tests
```
