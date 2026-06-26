from __future__ import annotations

import os
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

from .config import get_storage_prefix


class ArtifactStore:
    def __init__(self) -> None:
        self.repo_id = os.environ["HF_ARTIFACT_REPO_ID"]
        self.repo_type = os.environ.get("HF_ARTIFACT_REPO_TYPE", "dataset")
        self.revision = os.environ.get("HF_ARTIFACT_REVISION")
        self.token = os.environ.get("HF_ARTIFACT_TOKEN") or os.environ.get("HF_SECRET_TOKEN")
        self.hub_cache_dir = Path(os.environ.get("HF_ARTIFACT_CACHE_DIR", "/tmp/urbanflow-hub-cache"))
        self.model_prefix = get_storage_prefix("MODEL_PREFIX", "modelPrefix")
        self.cache_prefix = get_storage_prefix("CACHE_PREFIX", "cachePrefix")

    def download(self, key: str, destination: Path) -> Path:
        destination.parent.mkdir(parents=True, exist_ok=True)
        hub_path = hf_hub_download(
            repo_id=self.repo_id,
            filename=key,
            repo_type=self.repo_type,
            revision=self.revision,
            token=self.token,
            cache_dir=str(self.hub_cache_dir),
        )
        shutil.copy2(hub_path, destination)
        return destination

    def model_key(self, city: str, filename: str) -> str:
        return f"{self.model_prefix}/{city}/{filename}"

    def cache_key(self, city: str, filename: str) -> str:
        return f"{self.cache_prefix}/{city}/{filename}"
