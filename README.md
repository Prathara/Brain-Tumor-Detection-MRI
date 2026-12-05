README.md
# Brain Tumor Detection Using Medical MRI Scans

An end-to-end deep learning and agentic recommendation pipeline built to process medical MRI scans, classify brain tumors, and generate structured diagnostic insights.

## Key Highlights
- **MRI Data Processing Pipeline:** Built modular preprocessing scripts (`convert_raw_mri.py`, `clean_mri.py`) to standardize, clean, and normalize raw medical MRI scan data.
- **Deep Learning & Analysis:** Implemented model training, evaluation, and clinical conclusion workflows (`4_analysis.py`, `5_conclusion.py`) for automated tumor classification.
- **Agentic Recommendation Engine:** Integrated an agentic recommendation module (`6_agentic_recommendation.py`) alongside an interactive web interface (`app.py`) to surface actionable post-analysis recommendations.

## Project Structure
- `app.py` – Application interface for running MRI tumor predictions
- `convert_raw_mri.py` & `clean_mri.py` – Raw MRI image conversion and preprocessing pipeline
- `4_analysis.py` & `5_conclusion.py` – Model evaluation, analysis, and diagnostic summary generation
- `6_agentic_recommendation.py` – Agentic AI recommendation workflow

## Tech Stack
- **Language:** Python
- **Deep Learning & Data:** TensorFlow / Keras, NumPy, Pandas, Matplotlib, Scikit-learn
- **AI Workflow:** Agentic Recommendation Pipeline

## How to Run
1. Clone the repository:
   ```bash
   git clone [https://github.com/Prathara/Brain-Tumor-Detection-MRI.git](https://github.com/Prathara/Brain-Tumor-Detection-MRI.git)
