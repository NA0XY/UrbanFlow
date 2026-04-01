"""
Optional Redis prediction cache.
Falls back gracefully to no-cache if Redis is not available.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)

try:
    import redis

    _redis_client = redis.Redis(
        host=os.environ.get("REDIS_HOST", "localhost"),
        port=int(os.environ.get("REDIS_PORT", "6379")),
        db=int(os.environ.get("REDIS_DB", "0")),
        decode_responses=True,
    )
    _redis_client.ping()
    REDIS_AVAILABLE = True
    logger.info("Redis cache connected.")
except Exception:
    _redis_client = None
    REDIS_AVAILABLE = False
    logger.warning("Redis unavailable. Running without prediction cache.")


def cache_key(city: str, timestamp_hour: str) -> str:
    return f"urbanflow:predict:{city}:{timestamp_hour}"


def get_cached(city: str, timestamp_hour: str) -> Optional[dict]:
    if not REDIS_AVAILABLE:
        return None
    try:
        raw = _redis_client.get(cache_key(city, timestamp_hour))
        return json.loads(raw) if raw else None
    except Exception:
        return None


def set_cached(city: str, timestamp_hour: str, data: dict, ttl_seconds: int = 1800):
    if not REDIS_AVAILABLE:
        return
    try:
        _redis_client.setex(cache_key(city, timestamp_hour), ttl_seconds, json.dumps(data))
    except Exception:
        pass
