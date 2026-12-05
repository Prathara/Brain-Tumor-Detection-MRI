import os
import numpy as np
import cv2
import matplotlib.pyplot as plt

def simulate_and_convert_dicom_slice(output_path="sample_dicom_slice.png"):
    """
    Simulates loading a raw 16-bit clinical medical scan (like DICOM) 
    and converting it into a standardized 8-bit visual slice.
    """
    print("[INFO] Step 1: Ingesting raw high-bit medical scan data...")
    
    # Medical scans often have 16-bit depth (0 to 65535 intensity values)
    # Let's simulate a raw 16-bit synthetic MRI scan matrix
    raw_16bit_scan = np.random.randint(1000, 45000, size=(512, 512), dtype=np.uint16)
    
    print(f" -> Raw Data Shape: {raw_16bit_scan.shape}")
    print(f" -> Raw Data Type: {raw_16bit_scan.dtype}")
    print(f" -> Raw Intensity Range: Min={raw_16bit_scan.min()}, Max={raw_16bit_scan.max()}")

    # --- Conversion Step: 16-bit to 8-bit Normalization ---
    # Neural networks and standard display tools expect 8-bit values [0, 255].
    # We normalize the 16-bit matrix linearly into 8-bit.
    normalized_8bit = cv2.normalize(
        raw_16bit_scan, 
        None, 
        alpha=0, 
        beta=255, 
        norm_type=cv2.NORM_MINMAX, 
        dtype=cv2.CV_8U
    )
    
    print(f" -> Converted 8-bit Shape: {normalized_8bit.shape}")
    print(f" -> Converted Intensity Range: Min={normalized_8bit.min()}, Max={normalized_8bit.max()}")
    
    # Save the converted slice for verification
    cv2.imwrite(output_path, normalized_8bit)
    print(f"[INFO] Successfully converted and saved raw scan slice to {output_path}")
    
    return normalized_8bit

if __name__ == "__main__":
    simulate_and_convert_dicom_slice()