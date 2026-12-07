# AI-Based Medical Image Analysis System

A research prototype for **four-class brain MRI image classification** using a Convolutional Neural Network (CNN), class-confidence scores, and Grad-CAM visual explanations.

## Classification categories
- Glioma
- Meningioma
- No Tumor
- Pituitary

## Repository structure

```text
AI-Based-Medical-Image-Analysis-System/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── notebooks/
│   └── AI_Based_Medical_Image_Analysis_System.ipynb
└── models/
    └── best_cnn_model.keras   # add your trained model here
```

## Run the Streamlit application

1. Clone this repository.
2. Create and activate a Python virtual environment.
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Place the trained model at `models/best_cnn_model.keras`.
5. Run:

   ```bash
   streamlit run app.py
   ```

The model file and dataset are not currently included. The app cannot make predictions until the compatible trained model is added.

## Notebook

The research notebook documents dataset inspection, duplicate-image checks, leakage-aware splitting, CNN training/evaluation, classification metrics, and Grad-CAM analysis. It was originally developed in Google Colab and contains Google Drive paths and Colab-specific commands; use Google Colab for the original workflow or adapt those paths/commands for another environment.

## Reported evaluation

The notebook includes recorded evaluation metrics and reports. Treat those as results from the experiment recorded in the notebook; do not assume they are independently reproduced by the Streamlit app.

## Dataset and model files

Add only data and model files that you are authorized to redistribute. For large model files, use Git LFS or a trusted model-hosting service and document the download steps here. Do not upload private patient information.

## Medical disclaimer

**Research and educational use only.** This prototype is not a clinically validated diagnostic device. Predictions and Grad-CAM visualizations must not be used as a substitute for assessment by a qualified medical professional.
