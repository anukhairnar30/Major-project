# DermaVision AI: Multimodal Skin Cancer Classification

### Deep Learning Solutions for Dermatological Image Analysis

![Python](https://img.shields.io/badge/Python-3.x-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688)
![Vite](https://img.shields.io/badge/Vite%20%2B%20TypeScript-Frontend-646cff)
![Accuracy](https://img.shields.io/badge/Test%20Accuracy-83.57%25-brightgreen)
![ROC-AUC](https://img.shields.io/badge/Macro%20ROC--AUC-0.9805-brightgreen)

DermaVision AI is a full-stack deep learning application that classifies **7 types of skin lesions** by combining **dermoscopic images** with **patient metadata** (age, sex and lesion location). The model fuses a pretrained **Vision Transformer (ViT)**, a **BiLSTM** and an **Attention** mechanism. The app returns the predicted condition, a confidence score, the detected lesion region, an attention heatmap, a full class probability distribution and a downloadable report.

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
11. [Troubleshooting](#troubleshooting)
12. [Limitations and Future Work](#limitations-and-future-work)
13. [References](#references)
14. [Team and Author](#team-and-author)

---

## Demo

### Home page: patient information and image upload

The user enters the patient details (ID, name, age, sex, lesion localization and clinical notes) and uploads a skin lesion image.

![DermaVision home page](outputs/Dermavision_homepage.png)

### Analysis result: predicted condition and confidence

The result page shows the identified condition with a confidence score, the original image, the detected lesion region and the attention heatmap.

![Analysis output](outputs/Output.png)

### Attention heatmap: where the model looks

The heatmap highlights the image regions that influenced the prediction, which makes the model easier to interpret.

![Attention heatmap](outputs/Heatmap_screenshot.png)

### Class probability distribution

The app shows the probability of every one of the 7 classes, not only the top prediction.

![Class probability distribution](outputs/Class_probablities_screenshot.png)

### Generated report

A structured analysis report is generated with the patient information, analysis result, risk level and clinical notes. (The screenshot uses sample data, not a real patient.)

![Generated report](outputs/Report_screenshot.png)

---

## Problem Statement

Skin cancer, including melanoma, is among the most common cancers, and early detection greatly improves outcomes. Dermatologists consider both the **appearance of a lesion** and **patient context** such as age, sex and body location. Most automated systems use images alone. This project addresses that gap with a **multimodal** model that uses both sources of information, and it handles the heavy **class imbalance** found in real dermatology data.

---

## Key Features

- **Multimodal learning:** image features and patient metadata are fused before classification.
- **Hybrid architecture:** pretrained Vision Transformer + BiLSTM + Attention.
- **Robust preprocessing:** hair removal, data augmentation and class-imbalance handling.
- **Explainability:** attention heatmap and detected lesion region (`utils/explainability.py`).
- **Full class probabilities:** confidence for all 7 lesion classes.
- **Input image validation** before prediction (`backend/image_validation.py`).
- **Report generation:** downloadable structured analysis report (`backend/report.py`).
- **Analysis history:** previous analyses can be reviewed in the app.
- **Full-stack app:** FastAPI backend with a Vite + TypeScript frontend, plus a lightweight Streamlit demo.

---

## Results

Evaluated on a held-out test set of HAM10000:

| Metric | Score |
|---|---|
| **Test Accuracy** | **83.57%** |
| **Macro ROC-AUC** | **0.9805** |

Macro ROC-AUC averages the ROC-AUC of each class equally, so rare classes count as much as common ones. This makes it a stricter and fairer measure than accuracy on an imbalanced dataset.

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
| Language | Python, TypeScript |
| Deep learning | PyTorch, Vision Transformer, BiLSTM, Attention |
| Image processing | OpenCV |
| Backend API | FastAPI, Uvicorn, ReportLab |
| Frontend | Vite, TypeScript |
| Lightweight demo | Streamlit |
| Dataset | HAM10000 |

---

## Project Structure

```
Major-project/
├── app.py                # Streamlit demo application
├── model.py              # Model definition and checkpoint loading
├── predict.py            # Inference / prediction logic
├── test_model.py         # Quick model test script
├── requirements.txt      # Python dependencies
├── skinlesion.png        # Sample image
├── test_skin_lesion.png  # Sample test image
├── backend/              # FastAPI backend
│   ├── main.py           # API entry point
│   ├── image_validation.py   # Validates uploaded images
│   ├── report.py         # Report generation
│   └── requirements.txt  # Backend dependencies
├── frontend/             # Vite + TypeScript frontend (DermaVision AI)
│   ├── src/              # Source code
│   ├── public/           # Static assets
│   ├── index.html
│   ├── package.json
│   └── vite.config.ts
├── models/
│   └── multimodal_vit_bilstm_skin_cancer.pth   # Trained weights (Git LFS)
├── utils/
│   └── explainability.py # Heatmap / explainability helpers
└── outputs/              # Screenshots and result images
```

---

## Installation

**Prerequisites:** Python 3.x, Node.js (LTS), Git and Git LFS.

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

**4. Install frontend dependencies:**

```bash
cd frontend
npm install
cd ..
```

---

## How to Run

The full DermaVision AI app needs the **backend** and the **frontend** running at the same time, in two separate terminals.

**Terminal 1: backend (from the project root folder):**

```bash
uvicorn backend.main:app --port 8000
```

Wait for `Application startup complete`.

**Terminal 2: frontend:**

```bash
cd frontend
npm run dev
```

Then open **http://localhost:5173** in your browser, fill in the patient information, upload a skin lesion image and run the analysis.

**Optional: lightweight Streamlit demo:**

```bash
streamlit run app.py
```

---

## Troubleshooting

- **"Failed to fetch" in the app:** the backend is not running. Start Terminal 1 first and check that `http://localhost:8000/docs` opens.
- **`npm` blocked in PowerShell ("running scripts is disabled"):** use Command Prompt, or run `npm.cmd run dev`.
- **Model loading error (`UnpicklingError`, "invalid load key"):** the `.pth` file may be a Git LFS pointer instead of the real file. Run `git lfs pull` and check that the file is about 345 MB.
- **PyTorch 2.6+ loading error:** newer PyTorch versions load checkpoints in a stricter mode. This project loads its own trusted checkpoint with `weights_only=False` in `model.py`. Only load model files from sources you trust.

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

## Team and Author

Developed as a final-year team project by students of B.Tech in Artificial Intelligence and Data Science, Maharashtra Institute of Technology, Aurangabad.

**Repository maintained by Anushka Khairnar**

- GitHub: [anukhairnar30](https://github.com/anukhairnar30)
- LinkedIn: [Anushka Khairnar](https://www.linkedin.com/in/anushka-khairnar-abb45028b/)
