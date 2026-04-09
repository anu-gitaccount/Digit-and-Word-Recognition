import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
from model import DigitCNN
from utils import save_model, create_accuracy_plot, create_confusion_matrix
import numpy as np

def train_model(epochs=10, progress_callback=None):
    """Train CNN model on MNIST dataset"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}")
    
    # Data transforms
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    # Load MNIST dataset
    train_dataset = torchvision.datasets.MNIST(
        'data', train=True, download=True, transform=transform
    )
    val_dataset = torchvision.datasets.MNIST(
        'data', train=False, download=True, transform=transform
    )
    
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=1000, shuffle=False)
    
    # Initialize model, loss, optimizer
    model = DigitCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    train_losses, train_accs, val_accs = [], [], []
    all_preds, all_labels = [], []
    
    for epoch in range(epochs):
        # Training phase
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)
        
        # Validation phase
        model.eval()
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                pred = output.argmax(dim=1)
                val_correct += pred.eq(target).sum().item()
                val_total += target.size(0)
                all_preds.extend(pred.cpu().numpy())
                all_labels.extend(target.cpu().numpy())
        
        # Calculate metrics
        train_loss = running_loss / len(train_loader)
        train_acc = 100. * correct / total
        val_acc = 100. * val_correct / val_total
        
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)
        
        if progress_callback:
            progress_callback(epoch, epochs, train_loss, train_acc, val_acc)
        
        print(f'Epoch {epoch+1}/{epochs}:')
        print(f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%')
    
    # Save results
    save_model(model)
    accuracy_plot = create_accuracy_plot(train_losses, train_accs, val_accs)
    confusion_plot = create_confusion_matrix(all_labels, all_preds)
    
    print(f"Final Validation Accuracy: {val_accs[-1]:.2f}%")
    return {
        'train_losses': train_losses,
        'train_accs': train_accs,
        'val_accs': val_accs,
        'accuracy_plot': accuracy_plot,
        'confusion_plot': confusion_plot,
        'final_val_acc': val_accs[-1]
    }   