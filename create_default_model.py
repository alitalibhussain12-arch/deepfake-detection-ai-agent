"""
Script to create a default ResNet-18 model for deepfake detection.
This creates a pretrained ResNet-18 model adapted for binary classification (REAL vs FAKE).
"""

import torch
import torch.nn as nn
from torchvision import models
import os

def create_resnet18_deepfake_model(num_classes=2):
    """
    Create a ResNet-18 model for deepfake detection.
    
    Args:
        num_classes (int): Number of classes (default: 2 for REAL/FAKE)
        
    Returns:
        torch.nn.Module: ResNet-18 model adapted for deepfake detection
    """
    # Load pretrained ResNet-18
    model = models.resnet18(pretrained=True)
    
    # Replace the final fully connected layer for binary classification
    # Original: 512 -> 1000 (ImageNet classes)
    # New: 512 -> num_classes (REAL/FAKE)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    
    return model

def save_model(model, filepath):
    """
    Save the model in TorchScript format for better deployment.
    
    Args:
        model (torch.nn.Module): The model to save
        filepath (str): Path where to save the model
    """
    # Set model to evaluation mode
    model.eval()
    
    # Create example input (batch_size=1, channels=3, height=224, width=224)
    example_input = torch.randn(1, 3, 224, 224)
    
    # Convert to TorchScript
    traced_model = torch.jit.trace(model, example_input)
    
    # Save the TorchScript model
    torch.jit.save(traced_model, filepath)
    print(f"Model saved to {filepath}")

def main():
    """Create and save the default deepfake detection model."""
    print("Creating default ResNet-18 model for deepfake detection...")
    
    # Create the model
    model = create_resnet18_deepfake_model(num_classes=2)
    
    # Save model directory
    model_dir = "models"
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
    
    # Save as TorchScript model
    model_path = os.path.join(model_dir, "deepfake_resnet18.pt")
    save_model(model, model_path)
    
    # Also save as regular PyTorch model
    model_path_pth = os.path.join(model_dir, "deepfake_resnet18.pth")
    torch.save(model.state_dict(), model_path_pth)
    print(f"Model state_dict saved to {model_path_pth}")
    
    print("Default model created successfully!")
    print(f"Model files saved in '{model_dir}' directory.")
    print("\nTo use this model:")
    print(f"  - For TorchScript model: {model_path}")
    print(f"  - For state_dict model: {model_path_pth}")
    print("\nNote: This is a randomly initialized model for demonstration purposes.")
    print("For real deepfake detection, you would need to train it on deepfake datasets.")

if __name__ == "__main__":
    main()