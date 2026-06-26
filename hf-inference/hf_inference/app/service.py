from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from fastapi import HTTPException

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from model_training.models import UrbanFlowSTGNN  # noqa: E402
except ModuleNotFoundError:
    # Space deployments can run without the monorepo root; use bundled model defs.
    from .model_defs import UrbanFlowSTGNN

from .artifact_store import ArtifactStore
from .config import get_supported_cities
from .state import runtime_state


def load_torch_artifact(path: Path, *, weights_only: bool = False) -> Any:
    # R2 artifacts are written by our training pipeline; CPU mapping keeps Spaces portable.
    return torch.load(path, map_location=torch.device("cpu"), weights_only=weights_only)


class InferenceRuntime:
    def __init__(self, store: ArtifactStore) -> None:
        self.store = store
        runtime_state.local_cache_dir.mkdir(parents=True, exist_ok=True)

    def _download_model_bundle(self, city: str) -> tuple[Path, Path, Path]:
        model_path = runtime_state.local_cache_dir / city / "best_model.pt"
        config_path = runtime_state.local_cache_dir / city / "config_snapshot.yaml"
        static_path = runtime_state.local_cache_dir / city / f"{city}_static_graph.pt"
        if not model_path.exists():
            self.store.download(self.store.model_key(city, "best_model.pt"), model_path)
        if not config_path.exists():
            self.store.download(self.store.model_key(city, "config_snapshot.yaml"), config_path)
        if not static_path.exists():
            self.store.download(self.store.cache_key(city, f"{city}_static_graph.pt"), static_path)
        return model_path, config_path, static_path

    def _load_snapshot(self, config_path: Path) -> dict[str, Any]:
        with config_path.open("r", encoding="utf-8") as handle:
            return yaml.safe_load(handle) or {}

    def _build_model(self, snapshot: dict[str, Any]) -> UrbanFlowSTGNN:
        return UrbanFlowSTGNN(
            static_dim=int(snapshot.get("static_dim", 0)),
            dynamic_dim=int(snapshot.get("dynamic_dim", 4)),
            hidden_dim=int(snapshot.get("hidden", 128)),
            seq_len=int(snapshot.get("seq_len", 6)),
            use_gat=bool(snapshot.get("use_gat", False)),
            hierarchical=bool(snapshot.get("hierarchical", False)),
        )

    def warm_default_city(self) -> None:
        city = runtime_state.default_city
        model_path, config_path, static_path = self._download_model_bundle(city)
        snapshot = self._load_snapshot(config_path)
        model = self._build_model(snapshot)
        weights = load_torch_artifact(model_path, weights_only=False)
        if isinstance(weights, dict) and "model_state" in weights:
            weights = weights["model_state"]
        model.load_state_dict(weights, strict=False)
        model.eval()

        static_payload = load_torch_artifact(static_path, weights_only=False)
        runtime_state.model = model
        runtime_state.model_snapshot = snapshot
        runtime_state.static_payloads[city] = static_payload
        runtime_state.loaded_years_by_city.setdefault(city, set())

    def ensure_year_loaded(self, city: str, year: int) -> dict[str, Any]:
        cache_key = (city, year)
        if cache_key in runtime_state.year_payloads:
            return runtime_state.year_payloads[cache_key]

        year_path = runtime_state.local_cache_dir / city / f"{city}_dynamic_{year}.pt"
        if not year_path.exists():
            self.store.download(self.store.cache_key(city, f"{city}_dynamic_{year}.pt"), year_path)
        payload = load_torch_artifact(year_path, weights_only=False)
        runtime_state.year_payloads[cache_key] = payload
        runtime_state.loaded_years_by_city.setdefault(city, set()).add(year)
        return payload

    def _resolve_timestamp_index(self, timestamps: list[str], target_timestamp: str, seq_len: int) -> int:
        target_np = np.datetime64(target_timestamp)
        time_values = np.asarray([np.datetime64(ts) for ts in timestamps], dtype="datetime64[ns]")
        candidate_indices = np.nonzero(time_values <= target_np)[0]
        if candidate_indices.size == 0:
            raise HTTPException(status_code=400, detail="Target timestamp is earlier than cached tensor range")
        idx = int(candidate_indices[-1])
        if idx < seq_len:
            raise HTTPException(status_code=400, detail="Insufficient historical context for requested timestamp")
        return idx

    def predict(self, city: str, year: int, target_timestamp: str) -> list[dict[str, float | str]]:
        if runtime_state.status != "ready" or runtime_state.model is None:
            raise HTTPException(status_code=503, detail="Model loading")

        if city not in get_supported_cities():
            raise HTTPException(status_code=400, detail=f"Unsupported city '{city}'")

        static_payload = runtime_state.static_payloads.get(city)
        if static_payload is None:
            raise HTTPException(status_code=404, detail=f"City '{city}' is not loaded")

        year_payload = self.ensure_year_loaded(city, year)
        seq_len = int(runtime_state.model_snapshot.get("seq_len", 6)) if runtime_state.model_snapshot else 6
        timestamps = year_payload["timestamps"]
        idx = self._resolve_timestamp_index(timestamps, target_timestamp, seq_len)

        x_static = static_payload["x_static"].to(torch.float32)
        edge_index = static_payload["edge_index"]
        edge_attr = static_payload.get("edge_attr")
        x_dynamic = year_payload["x_dynamic"].to(torch.float32)
        window_raw = x_dynamic[idx - seq_len:idx]
        if window_raw.dim() != 3:
            raise HTTPException(status_code=500, detail=f"Unexpected x_dynamic window shape: {tuple(window_raw.shape)}")

        # Model expects batched dynamic tensors shaped as (batch, nodes, seq, features).
        window = window_raw.permute(1, 0, 2).unsqueeze(0)

        model = runtime_state.model
        with torch.no_grad():
            preds = model(x_static, window, edge_index, edge_attr)
            flood_prob = preds["flood_prob"].reshape(-1).cpu().numpy()
            hazard_mm = preds.get("hazard_mm", torch.zeros_like(preds["flood_prob"])).reshape(-1).cpu().numpy()

        model.train()
        uncertainty_samples = []
        with torch.no_grad():
            for _ in range(5):
                sample = model(x_static, window, edge_index, edge_attr)["flood_prob"].reshape(-1).cpu().numpy()
                uncertainty_samples.append(sample)
        model.eval()
        uncertainty = np.stack(uncertainty_samples).std(axis=0)

        hex_ids = list(static_payload["hex_ids"])
        return [
            {
                "h3": str(hex_id),
                "p": float(flood_prob[i]),
                "d": float(hazard_mm[i]),
                "u": float(uncertainty[i]),
            }
            for i, hex_id in enumerate(hex_ids)
        ]
