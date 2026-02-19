# Dynamically loads the right .pth file based on city
class InferenceService:
    def __init__(self):
        pass

    def predict(self, city, features):
        model_path = f"model_training/weights/{city}/{city}_gat_gru.pth"
        # Load model and predict
        pass
