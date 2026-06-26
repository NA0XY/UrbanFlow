from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class RuntimeState:
    status: str = "downloading_artifacts"
    detail: str | None = None
    default_city: str = "bengaluru"
    local_cache_dir: Path = Path("/tmp/urbanflow")
    static_payloads: dict[str, dict[str, Any]] = field(default_factory=dict)
    year_payloads: dict[tuple[str, int], dict[str, Any]] = field(default_factory=dict)
    loaded_years_by_city: dict[str, set[int]] = field(default_factory=dict)
    model_snapshot: dict[str, Any] | None = None
    model: Any = None

    def set_status(self, status: str, detail: str | None = None) -> None:
        self.status = status
        self.detail = detail


runtime_state = RuntimeState()
