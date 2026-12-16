# Multimodal Skin Cancer Classification

### Deep Learning Solutions for Dermatological Image Analysis

![Python](https://img.shields.io/badge/Python-3.x-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-ff4b4b)
![Accuracy](https://img.shields.io/badge/Test%20Accuracy-83.57%25-brightgreen)
![ROC-AUC](https://img.shields.io/badge/Macro%20ROC--AUC-0.9805-brightgreen)

A multimodal deep learning system that classifies **7 types of skin lesions** by combining **dermoscopic images** with **patient metadata** (age, sex and lesion location). The model fuses a **Vision Transformer (ViT)**, a **BiLSTM** and an **Attention** mechanism, and is served through an interactive web application.

> **Disclaimer:** This project is for research and educational purposes only. It is a decision-support prototype and is **not** a substitute for professional medical diagnosis.

---

## Table of Contents

1. [Demo](#demo)
2. [Problem Statement](#problem-statement)
3. [Key Features](#key-features)
4. [Results](#results)
5. [Model Architecture](#model-architecture)
6. [Dataset](#dataset)
7. [Tech Stack](#tech-stack)
8. [Project Structure](#project-structure)
9. [Installation](#installation)
10. [How to Run](#how-to-run)
11. [Limitations and Future Work](#limitations-and-future-work)
12. [References](#references)
13. [Author](#author)

---

## Demo

The web app lets a user upload a skin lesion image, enter patient information (age, sex, lesion localization), and receive a prediction.

![App Screenshot](outputs/app_screenshot.png)

---

## Problem Statement

Skin cancer, including melanoma, is among the most common cancers, and early detection greatly improves outcomes. Dermatologists rely on both the **appearance of a lesion** and **patient context** such as age, sex and body location. Most automated systems use images alone. This project addresses that gap with a **multimodal** model that uses both sources of information, and handles the heavy **class imbalance** found in real dermatology data.

---

## Key Features

- **Multimodal learning:** image features and patient metadata are fused before classification.
- **Hybrid architecture:** pretrained Vision Transformer + BiLSTM + Attention.
- **Robust preprocessing:** hair removal, data augmentation and class-imbalance handling.
- **Explainability utilities** to help interpret model predictions (`utils/explainability.py`).
- **Input image validation** before prediction (`backend/image_validation.py`).
- **Report generation** support in the backend (`backend/report.py`).
- **Interactive Streamlit app** plus a FastAPI backend and a Vite + TypeScript frontend.

---

## Results

Evaluated on a held-out test set of HAM10000:

| Metric | Score |
|---|---|
| **Test Accuracy** | **83.57%** |
| **Macro ROC-AUC** | **0.9805** |

Macro ROC-AUC averages the ROC-AUC of each class equally, so rare classes count as much as common ones. This makes it a stricter and fairer measure than accuracy on an imbalanced dataset. Result figures are available in the [`outputs/`](outputs) folder.

---

## Model Architecture

```
Dermoscopic image ──► Preprocessing (hair removal, augmentation)
                              │
                              ▼
                  Vision Transformer (pretrained)
                              │
                              ▼
                  BiLSTM  ──►  Attention
                              │
                              ▼
                    Image feature vector ──────┐
                                               ├──► Fusion ──► Classifier ──► 7 classes
 Patient metadata (age, sex, localization) ────┘
```

1. **Vision Transformer (ViT):** splits the image into patches and uses self-attention to capture global context.
2. **BiLSTM:** reads the feature sequence in both directions to capture dependencies between regions.
3. **Attention:** weights the most informative features.
4. **Metadata fusion:** patient information is combined with the image features before the final classification layer.

---

## Dataset

**HAM10000 ("Human Against Machine with 10000 training images")** contains 10,015 dermoscopic images across 7 diagnostic categories:

| Code | Class |
|---|---|
| `akiec` | Actinic keratoses and intraepithelial carcinoma |
| `bcc` | Basal cell carcinoma |
| `bkl` | Benign keratosis-like lesions |
| `df` | Dermatofibroma |
| `mel` | Melanoma |
| `nv` | Melanocytic nevi |
| `vasc` | Vascular lesions |

The dataset is heavily imbalanced (melanocytic nevi dominate), which is why imbalance handling and macro-averaged metrics are used.

The raw images are **not included** in this repository because of their size. Download them from the official source: [HAM10000 on Harvard Dataverse](https://doi.org/10.7910/DVN/DBW86T).

---

## Tech Stack

| Area | Tools |
|---|---|
| Language | Python |
| Deep learning | PyTorch, Vision Transformer, BiLSTM, Attention |
| Image processing | OpenCV |
| Web app | Streamlit |
| Backend API | FastAPI, Uvicorn, ReportLab |
| Frontend | Vite, TypeScript |
| Dataset | HAM10000 |

---

## Project Structure

```
Major-project/
├── app.py                # Streamlit web application
├── model.py              # Model definition (ViT + BiLSTM + Attention + metadata fusion)
├── predict.py            # Inference / prediction logic
├── test_model.py         # Quick model test script
├── skinlesion.png        # Sample image
├── test_skin_lesion.png  # Sample test image
├── backend/              # FastAPI backend
│   ├── main.py           # API entry point
│   ├── image_validation.py   # Validates uploaded images
│   ├── report.py         # Report generation
│   └── requirements.txt  # Backend dependencies
├── frontend/             # Vite + TypeScript frontend
│   ├── src/              # Source code
│   ├── public/           # Static assets
│   ├── index.html
│   ├── package.json
│   └── vite.config.ts
├── models/
│   └── multimodal_vit_bilstm_skin_cancer.pth   # Trained weights (Git LFS)
├── utils/
│   └── explainability.py # Model explainability helpers
└── outputs/              # Result figures and evaluation outputs
```

---

## Installation

**1. Clone the repository** (Git LFS is needed to download the model weights):

```bash
git lfs install
git clone https://github.com/anukhairnar30/Major-project.git
cd Major-project
```

If the model file looks tiny after cloning, run `git lfs pull` to download the full ~345 MB weights.

**2. Create a virtual environment (recommended):**

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux
```

**3. Install Python dependencies:**

```bash
pip install -r requirements.txt
pip install -r backend/requirements.txt
```

**4. (Optional) Install frontend dependencies:**

```bash
cd frontend
npm install
```

---

## How to Run

**Streamlit app (main demo):**

```bash
streamlit run app.py
```

Then open the local URL shown in the terminal, upload a skin lesion image, enter the patient details, and view the prediction.

**FastAPI backend (optional):**

```bash
uvicorn backend.main:app --reload
```

**Frontend (optional):**

```bash
cd frontend
npm run dev
```

---

## Limitations and Future Work

- Trained and tested on a single dataset (HAM10000). External validation on other datasets is needed before any real-world use.
- Performance on rare classes can still be improved with more data or stronger imbalance handling.
- Fairness across different skin tones should be evaluated, as HAM10000 has limited diversity.
- Planned improvements: model calibration, deployment with Docker, and a lighter model for faster inference.

---

## References

- Tschandl, P., Rosendahl, C., Kittler, H. (2018). *The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions.* Scientific Data.
- Dosovitskiy, A. et al. (2020). *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.*

---

## Author

**Anushka Khairnar**
B.Tech, Artificial Intelligence and Data Science, Maharashtra Institute of Technology, Aurangabad

- GitHub: [anukhairnar30](https://github.com/anukhairnar30)
- LinkedIn: [Anushka Khairnar](https://www.linkedin.com/in/anushka-khairnar-abb45028b/)
