from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import yaml

try:
    from captum.attr import IntegratedGradients
except ImportError:  # pragma: no cover - optional dependency
    IntegratedGradients = None

from model_training.models import UrbanFlowSTGNN

REPO_ROOT = Path(__file__).resolve().parents[3]
WEIGHTS_ROOT = REPO_ROOT / "model_training" / "weights"


class InferenceService:
    def __init__(self, model: Optional[torch.nn.Module] = None, device=None):
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device) if model is not None else None
        self.current_city: Optional[str] = None
        self.calibrator = None
        self.ig = (
            IntegratedGradients(self.model_forward_wrapper)
            if self.model is not None and IntegratedGradients is not None
            else None
        )

    def model_forward_wrapper(self, x_dynamic_seq, x_static, edge_index, edge_attr=None):
        preds = self.model(x_static, x_dynamic_seq, edge_index, edge_attr)
        return preds["flood_prob"]

    def _set_model(self, model: torch.nn.Module) -> None:
        self.model = model.to(self.device)
        self.model.eval()
        self.ig = (
            IntegratedGradients(self.model_forward_wrapper)
            if IntegratedGradients is not None
            else None
        )

    def pull_from_s3_if_missing(self, city: str, local_path: Path):
        if local_path.exists():
            return
        bucket = os.environ.get("URBANFLOW_S3_BUCKET")
        if not bucket:
            return
        try:
            import boto3

            s3 = boto3.client("s3")
            local_path.parent.mkdir(parents=True, exist_ok=True)
            s3.download_file(bucket, f"models/{city}/latest/best_model.pt", str(local_path))
            print(f"OK Downloaded model from S3 for city: {city}")
        except Exception as exc:  # pragma: no cover - network dependent
            print(f"WARN S3 pull failed: {exc}")

    def _resolve_weights_dir(self, city: str) -> Path:
        return WEIGHTS_ROOT / city

    def _resolve_model_path(self, city: str) -> Path:
        weights_dir = self._resolve_weights_dir(city)
        latest_ptr = weights_dir / "latest_model.txt"
        if latest_ptr.exists():
            version = latest_ptr.read_text(encoding="utf-8").strip()
            candidate = weights_dir / version
            if candidate.exists():
                return candidate

        fallback = weights_dir / f"{city}_gat_gru.pth"
        if fallback.exists():
            return fallback

        best_model = weights_dir / "best_model.pt"
        self.pull_from_s3_if_missing(city, best_model)
        return best_model

    def _build_model_from_snapshot(self, city: str) -> UrbanFlowSTGNN:
        weights_dir = self._resolve_weights_dir(city)
        snapshot_path = weights_dir / "config_snapshot.yaml"
        if not snapshot_path.exists():
            raise FileNotFoundError(
                f"Missing model config snapshot for city '{city}' at {snapshot_path}."
            )

        with snapshot_path.open("r", encoding="utf-8") as f:
            snapshot = yaml.safe_load(f) or {}

        feature_cols = snapshot.get("feature_cols", [])
        static_dim = int(snapshot.get("static_dim", len(feature_cols)))
        dynamic_dim = int(snapshot.get("dynamic_dim", len(snapshot.get("dynamic_feature_cols", [])) or 0))
        if dynamic_dim <= 0:
            dynamic_dim = int(snapshot.get("dynamic_feature_count", 0))
        if dynamic_dim <= 0:
            raise ValueError(f"Unable to infer dynamic_dim from {snapshot_path}")

        return UrbanFlowSTGNN(
            static_dim=static_dim,
            dynamic_dim=dynamic_dim,
            hidden_dim=int(snapshot.get("hidden", 128)),
            seq_len=int(snapshot.get("seq_len", 6)),
            use_gat=bool(snapshot.get("use_gat", False)),
            hierarchical=bool(snapshot.get("hierarchical", False)),
        )

    def load_model_for_city(self, city: str):
        model_path = self._resolve_model_path(city)
        if not model_path.exists():
            raise FileNotFoundError(f"No weight file found for city '{city}' at {model_path}")

        if self.model is None or self.current_city != city:
            self._set_model(self._build_model_from_snapshot(city))

        weights = torch.load(model_path, map_location=self.device)
        if isinstance(weights, dict) and "model_state" in weights:
            weights = weights["model_state"]
        self.model.load_state_dict(weights, strict=False)
        self.model.eval()
        self.current_city = city

        calibrator_path = self._resolve_weights_dir(city) / "calibrator.pkl"
        if calibrator_path.exists():
            try:
                import joblib

                self.calibrator = joblib.load(calibrator_path)
            except Exception:
                self.calibrator = None
        else:
            self.calibrator = None

    def predict_with_uncertainty(
        self,
        x_static,
        x_dynamic_seq,
        edge_index,
        edge_attr=None,
        num_samples=10,
    ):
        if self.model is None:
            return None, None

        original_mode = self.model.training
        self.model.train()
        predictions = []

        with torch.no_grad():
            for _ in range(num_samples):
                preds = self.model(
                    x_static.to(self.device),
                    x_dynamic_seq.to(self.device),
                    edge_index.to(self.device),
                    edge_attr.to(self.device) if edge_attr is not None else None,
                )
                predictions.append(preds["flood_prob"].detach().cpu().numpy())

        if not original_mode:
            self.model.eval()

        predictions = np.stack(predictions)
        mean_pred = predictions.mean(axis=0)
        std_pred = predictions.std(axis=0)
        return mean_pred, std_pred

    def attribute_features(self, x_static, x_dynamic_seq, edge_index, edge_attr=None):
        if self.model is None or self.ig is None:
            return None

        self.model.eval()
        x_dynamic_seq = x_dynamic_seq.to(self.device).requires_grad_(True)
        x_static = x_static.to(self.device)
        edge_index = edge_index.to(self.device)
        if edge_attr is not None:
            edge_attr = edge_attr.to(self.device)

        baseline = torch.zeros_like(x_dynamic_seq)
        attributions = self.ig.attribute(
            x_dynamic_seq,
            baseline,
            additional_forward_args=(x_static, edge_index, edge_attr),
            n_steps=50,
        )
        return attributions.cpu().detach().numpy()

    def predict(self, city: str, graph_data, x_static, x_dynamic_seq) -> dict:
        """
        Full inference pass. Returns a dict keyed by hex_id with
        flood_prob (mean), uncertainty (std), and calibrated_prob.
        """
        if self.model is None or self.current_city != city:
            self.load_model_for_city(city)

        if self.model is None:
            raise RuntimeError(f"No model loaded for city: {city}")

        mean_pred, std_pred = self.predict_with_uncertainty(
            x_static=x_static,
            x_dynamic_seq=x_dynamic_seq,
            edge_index=graph_data.edge_index,
            edge_attr=getattr(graph_data, "edge_attr", None),
            num_samples=10,
        )

        if hasattr(self, "calibrator") and self.calibrator is not None:
            calibrated = self.calibrator.transform(mean_pred.flatten())
        else:
            calibrated = mean_pred.flatten()

        hex_ids = list(getattr(graph_data, "hex_ids", [])) or list(
            getattr(graph_data, "hex_id", [])
        )
        if not hex_ids:
            hex_ids = [str(idx) for idx in range(len(mean_pred.flatten()))]

        return {
            "hex_ids": hex_ids,
            "flood_prob": mean_pred.flatten().tolist(),
            "uncertainty": std_pred.flatten().tolist(),
            "calibrated_prob": calibrated.tolist(),
        }
