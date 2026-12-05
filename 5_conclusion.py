import os
import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights
from torch.utils.data import DataLoader
from transformation import CleanedMRIDataset, transformation_pipeline

def run_diagnostic_conclusion():
    print("[INFO] Starting Step 5: Conclusion / Inference...")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Define class labels matching your dataset folder names
    class_names = ["glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor"]
    
    # Load test dataset
    test_dir = "cleaned_Testing"
    if not os.path.exists(test_dir):
        print(f"[ERROR] '{test_dir}' not found. Ensure cleansing is complete.")
        return
        
    test_dataset = CleanedMRIDataset(root_dir=test_dir, transform=transformation_pipeline)
    test_loader = DataLoader(test_dataset, batch_size=4, shuffle=True)
    
    # Initialize model architecture and set to evaluation mode
    model = resnet18(weights=None)
    num_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Linear(num_features, 256),
        nn.ReLU(),
        nn.Dropout(0.4),
        nn.Linear(256, len(class_names))
    )
    model.to(device)
    model.eval()
    
    # Perform inference and generate diagnostic conclusions
    print("\n--------------------------------------------------")
    print("       AI MEDICAL DIAGNOSTIC CONCLUSION REPORT    ")
    print("--------------------------------------------------")
    
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            
            probabilities = torch.softmax(outputs, dim=1)
            confidences, predicted_indices = torch.max(probabilities, dim=1)
            
            for i in range(images.shape[0]):
                pred_idx = predicted_indices[i].item()
                conf = confidences[i].item() * 100
                actual_idx = labels[i].item()
                
                pred_label = class_names[pred_idx] if pred_idx < len(class_names) else "Unknown"
                actual_label = class_names[actual_idx] if actual_idx < len(class_names) else "Unknown"
                
                # Apply clinical threshold logic for conclusion
                status = "CONFIRMED" if conf > 50.0 else "REVIEW RECOMMENDED"
                
                print(f" -> Scan #{i+1}")
                print(f"    • Predicted Diagnosis : {pred_label.upper()} ({conf:.2f}% Confidence)")
                print(f"    • Actual Label        : {actual_label.upper()}")
                print(f"    • Diagnostic Status   : {status}")
                print("-" * 50)
            break # Evaluate one sample batch for the demo

    print("\n[SUCCESS] Step 5 Complete: Diagnostic inference report generated successfully!")

if __name__ == "__main__":
    run_diagnostic_conclusion()