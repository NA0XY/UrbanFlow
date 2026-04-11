from __future__ import annotations

import os
from pathlib import Path

import boto3

from .config import get_storage_prefix


class ArtifactStore:
    def __init__(self) -> None:
        self.bucket = os.environ["R2_BUCKET_NAME"]
        self.model_prefix = get_storage_prefix("MODEL_PREFIX", "modelPrefix")
        self.cache_prefix = get_storage_prefix("CACHE_PREFIX", "cachePrefix")
        self.client = boto3.client(
            "s3",
            endpoint_url=os.environ["R2_ENDPOINT_URL"],
            aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
            aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
            region_name=os.environ.get("R2_REGION", "auto"),
        )

    def download(self, key: str, destination: Path) -> Path:
        destination.parent.mkdir(parents=True, exist_ok=True)
        self.client.download_file(self.bucket, key, str(destination))
        return destination

    def model_key(self, city: str, filename: str) -> str:
        return f"{self.model_prefix}/{city}/{filename}"

    def cache_key(self, city: str, filename: str) -> str:
        return f"{self.cache_prefix}/{city}/{filename}"
