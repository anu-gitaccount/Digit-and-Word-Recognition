import torch
import sys
sys.path.append('.')
from word_predictor import WordPredictor

# Initialize the predictor
predictor = WordPredictor("models/word_weights.pth")

if not predictor.loaded:
    print("FAIL: Model file not found or failed to load.")
else:
    print(f"SUCCESS: Model loaded on device: {predictor.device}")
    print(f"Model state: {predictor.model.training}")