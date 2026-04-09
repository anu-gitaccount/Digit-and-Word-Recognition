import matplotlib
matplotlib.use('Agg') # This tells Matplotlib not to open GUI windows!
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image, ImageOps
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import os

# MNIST normalization values
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081

def preprocess_canvas(canvas_image):
    """Preprocess canvas drawing for MNIST model"""
    # Convert to grayscale and invert (white background, black digits)
    img = ImageOps.grayscale(canvas_image)
    img = ImageOps.invert(img)
    
    # Resize to 28x28
    img = img.resize((28, 28), Image.Resampling.LANCZOS)
    
    # Convert to tensor
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((MNIST_MEAN,), (MNIST_STD,))
    ])
    
    tensor = transform(img).unsqueeze(0)
    return tensor

def predict_digit(model, image_tensor, device):
    """Predict digit from preprocessed image and return full probabilities"""
    model.eval()
    with torch.no_grad():
        image_tensor = image_tensor.to(device)
        output = model(image_tensor)
        
        # Calculate probabilities using Softmax
        probabilities = F.softmax(output, dim=1)
        confidence, predicted = torch.max(probabilities, 1)
        
        # Convert probabilities to a 1D numpy array and scale to percentages (0-100)
        prob_array = probabilities.cpu().numpy()[0] * 100
        
        return predicted.item(), confidence.item() * 100, prob_array

def save_model(model, path="models/digit_model.pth"):
    """Save trained model"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model.state_dict(), path)
    print(f"Model saved to {path}")

def load_model(model_class, path="models/digit_model.pth", device="cpu"):
    """Load trained model"""
    model = model_class()
    if os.path.exists(path):
        model.load_state_dict(torch.load(path, map_location=device))
        model.eval()
        print(f"Model loaded from {path}")
    return model

def create_accuracy_plot(train_losses, train_accs, val_accs, save_path="accuracy_plot.png"):
    """Create training accuracy plot"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    ax1.plot(train_losses)
    ax1.set_title('Training Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.grid(True, alpha=0.3)
    
    ax2.plot(train_accs, label='Training Accuracy')
    ax2.plot(val_accs, label='Validation Accuracy')
    ax2.set_title('Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    return save_path

def create_confusion_matrix(y_true, y_pred, save_path="confusion_matrix.png"):
    """Create confusion matrix heatmap"""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=range(10), yticklabels=range(10))
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    return save_path