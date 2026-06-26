"""
Outcome ingestion utilities for post-deployment flood labels.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path


def fetch_ndma_events(city: str, date_from: datetime, date_to: datetime) -> list:
    """
    Placeholder for NDMA API integration.
    """
    _ = city, date_from, date_to
    return []


def label_event(
    hex_id: str,
    timestamp: str,
    confirmed_flood: bool,
    source: str,
    output_dir: Path,
):
    """
    Manually label a prediction outcome for the retraining queue.
    """
    record = {
        "hex_id": hex_id,
        "timestamp": timestamp,
        "confirmed_flood": confirmed_flood,
        "source": source,
        "labeled_at": datetime.utcnow().isoformat(),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    queue_file = output_dir / "retraining_queue.jsonl"
    with queue_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    print(f"Labeled event for retraining queue: {record}")
