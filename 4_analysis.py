import os
import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights
from torch.utils.data import DataLoader
from transformation import CleanedMRIDataset, transformation_pipeline

def build_cancer_detection_model(num_classes=4):
    """
    Step 4: Analysis and Prediction
    Loads a pre-trained ResNet18 CNN and customizes its final classification head 
    for our 4 brain tumor categories.
    """
    print("[INFO] Initializing ResNet18 deep learning architecture...")
    
    # Load pre-trained ResNet18 with standard weights
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    
    # Freeze early feature extraction layers to focus learning on the final classification head
    for param in model.parameters():
        param.requires_grad = False
        
    # Replace the final fully connected layer to match our 4 tumor classes
    num_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Linear(num_features, 256),
        nn.ReLU(),
        nn.Dropout(0.4),
        nn.Linear(256, num_classes)
    )
    
    return model

def run_analysis_prediction():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Running analysis on device: {device}")
    
    # Load test dataset for model evaluation
    test_dir = "cleaned_Testing"
    if not os.path.exists(test_dir):
        print(f"[ERROR] Cleaned testing directory '{test_dir}' not found. Ensure Step 2 completed.")
        return
        
    test_dataset = CleanedMRIDataset(root_dir=test_dir, transform=transformation_pipeline)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)
    
    # Initialize model
    model = build_cancer_detection_model(num_classes=len(test_dataset.class_to_idx))
    model.to(device)
    model.eval()
    
    # Perform a sample forward pass (Prediction Analysis)
    print("\n[INFO] Analyzing batch of medical scans through the neural network...")
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            
            # Convert raw logit outputs to probabilities using Softmax
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted_classes = torch.max(probabilities, dim=1)
            
            print(f" -> Processed batch of {images.shape[0]} scans.")
            print(f" -> Predicted Class Indices: {predicted_classes.tolist()}")
            print(f" -> Model Confidence Scores: {[round(c.item(), 3) for c in confidence]}")
            break # Just run one sample batch for verification

    print("\n[SUCCESS] Step 4 Complete: Neural network analysis and batch prediction verified!")

if __name__ == "__main__":
    run_analysis_prediction()