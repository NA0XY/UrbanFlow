from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[3]
PLATFORM_CONFIG_PATH = ROOT_DIR / "configs" / "web_platform.json"

DEFAULT_PLATFORM_CONFIG: dict[str, Any] = {
    "defaultCity": "bengaluru",
    "supportedCities": ["bengaluru", "mumbai", "chennai", "delhi", "hyderabad"],
    "coldStart": {"defaultEstimatedTimeSeconds": 30},
    "storage": {"modelPrefix": "models", "cachePrefix": "yearly-cache"},
}


def _candidate_platform_paths() -> list[Path]:
    this_file = Path(__file__).resolve()
    return [
        PLATFORM_CONFIG_PATH,
        this_file.parents[2] / "configs" / "web_platform.json",
        this_file.parents[1] / "configs" / "web_platform.json",
        Path.cwd() / "configs" / "web_platform.json",
    ]


@lru_cache(maxsize=1)
def load_platform_config() -> dict[str, Any]:
    for candidate in _candidate_platform_paths():
        if candidate.exists():
            with candidate.open("r", encoding="utf-8") as handle:
                return json.load(handle)
    return DEFAULT_PLATFORM_CONFIG


def get_default_city() -> str:
    config = load_platform_config()
    return os.environ.get("DEFAULT_CITY", config["defaultCity"]).lower()


def get_supported_cities() -> list[str]:
    return [city.lower() for city in load_platform_config().get("supportedCities", [])]


def get_default_estimated_time_seconds() -> int:
    config = load_platform_config()
    return int(config.get("coldStart", {}).get("defaultEstimatedTimeSeconds", 30))


def get_storage_prefix(env_key: str, config_key: str) -> str:
    config = load_platform_config()
    return os.environ.get(env_key, config["storage"][config_key])
