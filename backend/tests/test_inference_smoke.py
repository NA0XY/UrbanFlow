"""
Smoke tests for the inference pipeline.
Runs a tiny forward pass with a synthetic 10-node graph to catch
weight/architecture mismatches before HPC job submission.
"""

import torch
import pytest

from backend.app.services.inference import InferenceService
from model_training.models import UrbanFlowSTGNN


@pytest.fixture
def tiny_model():
    model = UrbanFlowSTGNN(
        static_dim=6,
        dynamic_dim=4,
        hidden_dim=16,
        num_spatial_layers=1,
        gru_layers=1,
        seq_len=6,
    )
    return model


def test_forward_pass_shape(tiny_model):
    N, T, B = 10, 6, 2
    x_static = torch.randn(N, 6)
    x_dynamic = torch.randn(B, N, T, 4)
    src = torch.arange(N)
    dst = (torch.arange(N) + 1) % N
    edge_index = torch.stack([src, dst])
    edge_attr = torch.rand(N, 1)

    out = tiny_model(x_static, x_dynamic, edge_index, edge_attr)
    assert "flood_prob" in out
    assert out["flood_prob"].shape == (B * N,), (
        f"Expected ({B * N},), got {out['flood_prob'].shape}"
    )


def test_mc_dropout_uncertainty(tiny_model):
    svc = InferenceService(model=tiny_model, device=torch.device("cpu"))
    N, T = 10, 6
    x_static = torch.randn(N, 6)
    x_dynamic = torch.randn(1, N, T, 4)
    src = torch.arange(N)
    dst = (torch.arange(N) + 1) % N
    edge_index = torch.stack([src, dst])

    mean, std = svc.predict_with_uncertainty(x_static, x_dynamic, edge_index, num_samples=5)
    assert mean is not None
    assert std is not None
    assert mean.shape == std.shape
