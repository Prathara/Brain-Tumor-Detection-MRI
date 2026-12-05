import os
import cv2
import numpy as np

def run_data_cleansing():
    """
    Step 2: Data Cleansing Script
    Reads raw MRI images from the Kaggle dataset folders, applies noise reduction 
    (bilateral filter), crops out background air, and isolates the brain Region of Interest (ROI).
    """
    print("[INFO] Starting Step 2: Data Cleansing...")
    
    # Define source folders (where your unzipped Kaggle data lives)
    data_splits = ["Training", "Testing"]
    
    for split in data_splits:
        if not os.path.exists(split):
            print(f"[WARNING] Directory '{split}' not found. Skipping.")
            continue
            
        output_split_dir = f"cleaned_{split}"
        os.makedirs(output_split_dir, exist_ok=True)
        
        classes = os.listdir(split)
        
        for cls in classes:
            cls_path = os.path.join(split, cls)
            if not os.path.isdir(cls_path):
                continue
                
            out_cls_path = os.path.join(output_split_dir, cls)
            os.makedirs(out_cls_path, exist_ok=True)
            
            images = os.listdir(cls_path)
            print(f" -> Cleansing split '{split}', class '{cls}' ({len(images)} images)...")
            
            for img_name in images:
                img_path = os.path.join(cls_path, img_name)
                
                # 1. Read image in grayscale
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                    
                # 2. Cleansing Part A: Noise Reduction (Bilateral Filter)
                # This smooths out scanner grain/noise while strictly protecting tumor edges.
                denoised = cv2.bilateralFilter(img, d=9, sigmaColor=75, sigmaSpace=75)
                
                # 3. Cleansing Part B: Background Removal & Contour Isolation
                # Separates dark background air from the bright brain tissue
                _, thresh = cv2.threshold(denoised, 15, 255, cv2.THRESH_BINARY)
                contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                if contours:
                    # Find the largest contour (the outer head/brain boundary)
                    largest_contour = max(contours, key=cv2.contourArea)
                    x, y, w, h = cv2.boundingRect(largest_contour)
                    
                    # Crop strictly to the brain Region of Interest (ROI)
                    cleaned_roi = denoised[y:y+h, x:x+w]
                else:
                    cleaned_roi = denoised
                    
                # Resize cropped brain to a standard dimension for machine learning
                cleaned_resized = cv2.resize(cleaned_roi, (224, 224))
                
                # Save the cleansed image to the new folder
                output_path = os.path.join(out_cls_path, img_name)
                cv2.imwrite(output_path, cleaned_resized)

    print("\n[SUCCESS] Step 2 Complete: All images have been cleansed, denoised, and cropped to ROI!")

if __name__ == "__main__":
    run_data_cleansing()