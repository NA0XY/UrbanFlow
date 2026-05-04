# Hugging Face Space Secrets Values

Use these values in your Hugging Face Docker Space Settings > Secrets.

## Required
- HF_SECRET_TOKEN: use your existing HF token (same one used by Worker)
- HF_ARTIFACT_REPO_ID: NA0XY/urbanflow-caches
- HF_ARTIFACT_REPO_TYPE: dataset
- HF_ARTIFACT_REVISION: main
- HF_ARTIFACT_TOKEN: same as HF_SECRET_TOKEN
- MODEL_PREFIX: models
- CACHE_PREFIX: yearly-cache
- DEFAULT_CITY: bengaluru
- HF_SKIP_ARTIFACT_WARMUP: 0

## Optional
- HF_ARTIFACT_CACHE_DIR: /tmp/urbanflow-hub-cache

## Expected dataset file layout
- models/bengaluru/best_model.pt
- models/bengaluru/config_snapshot.yaml
- yearly-cache/bengaluru/bengaluru_static_graph.pt
- yearly-cache/bengaluru/bengaluru_dynamic_2024.pt

Add more yearly files as needed:
- yearly-cache/bengaluru/bengaluru_dynamic_2020.pt
- yearly-cache/bengaluru/bengaluru_dynamic_2021.pt
- etc.
