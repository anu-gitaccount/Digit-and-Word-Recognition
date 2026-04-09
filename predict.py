import torch
import torch.nn.functional as F
from model import DigitCNN  # Assuming your CNN class is in model.py
from utils import preprocess_canvas, predict_digit # Your existing imports

class Predictor:
    def __init__(self, model_path="models/digit_model.pth"):
        self.model_path = model_path
        self.device = torch.device("cpu")
        # Do NOT load the model yet!
        self.model = None

    def _load_model(self):
        """Hidden method to load the model only when needed"""
        print(" Loading MNIST Model into RAM...")
        self.model = DigitCNN()
        self.model.load_state_dict(torch.load(self.model_path, map_location=self.device, weights_only=True))
        self.model.to(self.device)
        self.model.eval()

    def predict(self, canvas_image):
        # 1. Check if we need to load the model
        if self.model is None:
            self._load_model()
            
        # 2. Run your existing prediction logic
        processed_image = preprocess_canvas(canvas_image)
        digit, confidence, probs = predict_digit(self.model, processed_image, self.device)
        return digit, confidence, probs