# R2 Credential Cards

Use these cards when wiring Cloudflare R2 for both the Worker and the Hugging Face inference Space.

## Card 1: R2 Account Endpoint
- Variable: R2_ENDPOINT_URL
- Needed in: Hugging Face Space secrets
- Format: https://<account-id>.r2.cloudflarestorage.com
- Example: https://abc123def456.r2.cloudflarestorage.com

## Card 2: Access Key ID
- Variable: R2_ACCESS_KEY_ID
- Needed in: Hugging Face Space secrets
- Source: Cloudflare R2 API Tokens / S3-compatible keys

## Card 3: Secret Access Key
- Variable: R2_SECRET_ACCESS_KEY
- Needed in: Hugging Face Space secrets
- Source: Cloudflare R2 API Tokens / S3-compatible keys

## Card 4: Bucket Name
- Variable: R2_BUCKET_NAME
- Needed in: Hugging Face Space secrets and Worker bucket binding
- Recommended value: urbanflow-artifacts

## Card 5: Model Prefix
- Variable: MODEL_PREFIX
- Needed in: Hugging Face Space secrets
- Recommended value: models

## Card 6: Cache Prefix
- Variable: CACHE_PREFIX
- Needed in: Hugging Face Space secrets
- Recommended value: yearly-cache

## Card 7: Worker R2 Binding
- Variable: ARTIFACTS (Wrangler binding)
- Needed in: cloudflare-worker/wrangler.toml
- Field: [[r2_buckets]] bucket_name

## Card 8: Shared Bearer Token
- Variable: HF_SECRET_TOKEN
- Needed in: Cloudflare Worker secret and Hugging Face Space secret
- Rule: must match exactly on both sides

## Quick Validation Checklist
1. HF /health returns status downloading_artifacts or ready.
2. Worker /health returns status ok with correct inference_upstream.
3. Worker /api/predict returns 202 when Space is sleeping.
4. Worker /api/predict returns 200 with flat rows once warm.
5. Saved map flow writes D1 metadata and R2 gzip artifact.
