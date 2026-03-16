import torch
import numpy as np
from pathlib import Path
from captum.attr import IntegratedGradients

# Dynamically loads the right .pth file based on city
class InferenceService:
    def __init__(self, model=None, device=None):
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model
        if self.model:
            self.model.to(self.device)
            self.ig = IntegratedGradients(self.model_forward_wrapper)

    def model_forward_wrapper(self, x_dynamic_seq, x_static, edge_index, edge_attr=None):
        """
        Wrapper for Captum to handle multiple inputs.
        Captum attributes with respect to the first argument (x_dynamic_seq).
        """
        preds = self.model(x_static, x_dynamic_seq, edge_index, edge_attr)
        return preds["flood_prob"]

    def predict_with_uncertainty(self, x_static, x_dynamic_seq, edge_index, edge_attr=None, num_samples=10):
        """
        Monte Carlo Dropout inference.
        Enables dropout during inference to get a distribution of predictions.
        """
        if not self.model:
            return None, None

        self.model.train() # Enable dropout layers
        predictions = []

        with torch.no_grad():
            for _ in range(num_samples):
                preds = self.model(x_static.to(self.device),
                                   x_dynamic_seq.to(self.device),
                                   edge_index.to(self.device),
                                   edge_attr.to(self.device) if edge_attr is not None else None)
                predictions.append(preds["flood_prob"].cpu().numpy())

        predictions = np.stack(predictions)
        mean_pred = predictions.mean(axis=0)
        std_pred = predictions.std(axis=0)

        return mean_pred, std_pred

    def attribute_features(self, x_static, x_dynamic_seq, edge_index, edge_attr=None):
        """
        Integrated Gradients for XAI.
        Identifies which dynamic features (Rainfall, etc.) contributed to the flood risk.
        """
        if not self.model:
            return None

        self.model.eval()

        # Prepare inputs for Captum
        x_dynamic_seq = x_dynamic_seq.to(self.device).requires_grad_(True)
        x_static = x_static.to(self.device)
        edge_index = edge_index.to(self.device)
        if edge_attr is not None:
            edge_attr = edge_attr.to(self.device)

        # Baseline is zero rainfall
        baseline = torch.zeros_like(x_dynamic_seq)

        attributions = self.ig.attribute(
            x_dynamic_seq,
            baseline,
            additional_forward_args=(x_static, edge_index, edge_attr),
            n_steps=50
        )

        return attributions.cpu().detach().numpy()

    def predict(self, city, features):
        # Existing placeholder logic
        model_path = f"model_training/weights/{city}/{city}_gat_gru.pth"
        pass
