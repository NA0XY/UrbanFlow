import torch
import numpy as np
from backend.app.services.inference import InferenceService
from model_training.models import UrbanFlowSTGNN

def test_inference_enhancements():
    print("Testing Inference Enhancements (MC Dropout & Integrated Gradients)...")

    # Setup mock dimensions
    static_dim = 10
    dynamic_dim = 2
    hidden_dim = 64
    seq_len = 6
    num_nodes = 50

    # Initialize model
    model = UrbanFlowSTGNN(
        static_dim=static_dim,
        dynamic_dim=dynamic_dim,
        hidden_dim=hidden_dim,
        seq_len=seq_len
    )

    # Initialize service
    service = InferenceService(model=model, device=torch.device("cpu"))

    # Create mock inputs
    x_static = torch.randn(num_nodes, static_dim)
    x_dynamic_seq = torch.randn(num_nodes, seq_len, dynamic_dim)
    edge_index = torch.randint(0, num_nodes, (2, 100))

    # 1. Test MC Dropout
    print("Running MC Dropout inference...")
    mean_pred, std_pred = service.predict_with_uncertainty(
        x_static, x_dynamic_seq, edge_index, num_samples=5
    )

    print(f"Mean prediction shape: {mean_pred.shape}")
    print(f"Std prediction shape: {std_pred.shape}")

    if std_pred.mean() > 0:
        print("✅ MC Dropout verified: non-zero variance detected.")
    else:
        print("⚠️ MC Dropout warning: zero variance detected. Check if dropout layers are active.")

    # 2. Test Integrated Gradients
    print("\nRunning Integrated Gradients attribution...")
    # IG attributes with respect to the first input (x_dynamic_seq)
    attributions = service.attribute_features(x_static, x_dynamic_seq, edge_index)

    print(f"Attributions shape: {attributions.shape}")
    if attributions.shape == x_dynamic_seq.shape:
        print("✅ Integrated Gradients verified: attributions match input shape.")
    else:
        print(f"❌ Integrated Gradients failed: unexpected shape {attributions.shape}")

    print("\nInference test complete.")

if __name__ == "__main__":
    test_inference_enhancements()
