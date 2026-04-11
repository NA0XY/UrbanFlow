from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[3]
PLATFORM_CONFIG_PATH = ROOT_DIR / "configs" / "web_platform.json"


@lru_cache(maxsize=1)
def load_platform_config() -> dict[str, Any]:
    with PLATFORM_CONFIG_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def get_default_city() -> str:
    config = load_platform_config()
    return os.environ.get("DEFAULT_CITY", config["defaultCity"]).lower()


def get_supported_cities() -> list[str]:
    return [city.lower() for city in load_platform_config().get("supportedCities", [])]


def get_storage_prefix(env_key: str, config_key: str) -> str:
    config = load_platform_config()
    return os.environ.get(env_key, config["storage"][config_key])
