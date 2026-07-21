# Automated Blood Cell Image Enhancement and Classification

Hybrid spatial–frequency domain image processing and machine learning pipeline for classifying peripheral blood cells into 8 classes, combining deep CNN features with classical texture and color descriptors.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1D4p2zao5av19VXqegt7LH9qI0UKPkfPy?usp=sharing)
![Python](https://img.shields.io/badge/-Python-000?&logo=Python)
![TensorFlow](https://img.shields.io/badge/-TensorFlow-000?&logo=TensorFlow)
![Scikit-learn](https://img.shields.io/badge/-Scikit--learn-000?&logo=scikit-learn)
![OpenCV](https://img.shields.io/badge/-OpenCV-000?&logo=opencv&logoColor=white)

---

## Abstract

This project builds an end-to-end pipeline for automated blood cell classification across **8 classes**: Basophil, Eosinophil, Erythroblast, IG (Immature Granulocyte), Lymphocyte, Monocyte, Neutrophil, and Platelet.

**Phase I** enhances raw microscopy images using spatial and frequency-domain techniques — noise removal, contrast enhancement, edge detection, and Fourier-domain filtering — to improve downstream feature extraction. **Phase II** extracts and fuses handcrafted texture/color features with deep CNN features, reduces dimensionality, and benchmarks 10 classifiers across 8 CNN backbones to find the best-performing combination.

**Best result: 86.25% accuracy, AUC-ROC 0.986, Cohen's Kappa 0.843** (SVM + ResNet50 + fused engineered features).

---

## Pipeline Overview

```
Dataset (1,600 images, 8 classes)
        │
        ▼
Phase I — Preprocessing
Resize → Bilateral Filter → CLAHE → Normalization
Noise Removal · Edge Enhancement · Frequency Domain (FFT)
        │
        ▼
Segmentation
Otsu Thresholding → Morphological Cleanup → Distance Transform → Watershed
        │
        ▼
Phase II — Feature Extraction
├── CNN backbones (8): VGG16, VGG19, ResNet50, ResNet101,
│   EfficientNetB0, EfficientNetB3, MobileNetV2, DenseNet121
└── Handcrafted: LBP (256-dim) · GLCM (20-dim) · RGB+HSV histograms (192-dim)
        │
        ▼
Feature Fusion → PCA (100 components) → SelectKBest (k=50, ANOVA F-test)
        │
        ▼
Train/Test Split (80/20, stratified) + Gaussian noise augmentation
        │
        ▼
Classification — 10 classifiers benchmarked
SVM (RBF/Linear) · Random Forest · Extra Trees · Gradient Boosting
KNN (k=5, k=11) · Logistic Regression · Naive Bayes · Decision Tree
        │
        ▼
Evaluation — Accuracy, Precision, Recall, Specificity, F1, AUC-ROC, Kappa
        │
        ▼
Best Model: SVM + ResNet50 + Fused Features
```

---

## Dataset

- **Source**: [Blood Cells Image Dataset](https://www.kaggle.com/datasets/unclesamulus/blood-cells-image-dataset) (Kaggle, via `kagglehub`)
- **Classes (8)**: Basophil, Eosinophil, Erythroblast, IG, Lymphocyte, Monocyte, Neutrophil, Platelet
- **Size used**: 200 images per class (1,600 total), capped for memory constraints on Colab

---

## Phase I — Image Preprocessing

| Technique | Purpose |
|---|---|
| Resize + normalization | Standardize input to 224×224 |
| Gaussian / Median / Bilateral / Mean filtering | Noise removal, with Bilateral giving the best edge-preserving smoothing |
| Histogram Equalization, CLAHE, Gamma correction | Contrast enhancement — CLAHE performed best for local detail |
| Sharpening, Sobel, Laplacian, Prewitt | Edge and structural enhancement |
| FFT low-pass / high-pass filtering | Frequency-domain refinement of image structure |
| Otsu → morphological cleanup → distance transform → Watershed | Individual cell segmentation |

## Phase II — Feature Extraction, Fusion & Classification

**Handcrafted features:**
- **LBP** (Local Binary Pattern) — 256-dim texture descriptor capturing local surface microstructure
- **GLCM** (Gray-Level Co-occurrence Matrix) — 20-dim spatial texture statistics (contrast, dissimilarity, homogeneity, energy, correlation across 4 angles)
- **RGB + HSV color histograms** — 192-dim; recovers stain-color information lost during Phase I grayscale conversion. This was the single largest accuracy driver (+24 points).

**Deep features:** 8 pretrained CNNs (ImageNet weights, frozen, global average pooling) benchmarked as fixed feature extractors — VGG16, VGG19, ResNet50, ResNet101, EfficientNetB0, EfficientNetB3, MobileNetV2, DenseNet121.

**Fusion & reduction:** All feature types concatenated → `StandardScaler` → `PCA` (100 components) → `SelectKBest` (ANOVA F-test, k=50).

**Classifiers benchmarked (10):** SVM (RBF, Linear), Random Forest, Extra Trees, Gradient Boosting, KNN (k=5, k=11), Logistic Regression, Naive Bayes, Decision Tree.

---

## Results

### Best model: SVM + ResNet50 + Fused Features

| Metric | Value |
|---|---|
| Accuracy | **86.25%** |
| Precision | 87.39% |
| Recall / Sensitivity | 86.25% |
| Specificity | 98.04% |
| F1-Score | 86.47% |
| AUC-ROC | **0.986** |
| Cohen's Kappa | **0.843** |

### CNN backbone comparison

ResNet50 produced the strongest features overall, attributed to its residual connections preserving fine-grained morphological detail. VGG16 and EfficientNetB0 converged to similar, slightly lower performance after PCA reduction.

### Per-class AUC-ROC

| Class | AUC |
|---|---|
| Eosinophil, Platelet | 1.00 |
| Basophil, Lymphocyte | 0.99 |
| IG (Immature Granulocyte) | 0.94 (hardest class — morphologically overlaps with mature neutrophils) |

### Key findings

- **Feature fusion was essential** — no single feature type competed with the fused representation.
- **Color was the biggest lever**: recovering RGB+HSV histograms lifted accuracy from ~62% to ~86%, since Phase I's grayscale conversion had discarded diagnostically important stain-color information.
- **IG remains the hardest class**, consistent with clinical literature on immature granulocyte ambiguity.

---

## Tech Stack

- **Languages**: Python
- **Deep Learning**: TensorFlow / Keras (VGG16/19, ResNet50/101, EfficientNetB0/B3, MobileNetV2, DenseNet121)
- **Classical ML**: Scikit-learn (SVM, Random Forest, Extra Trees, Gradient Boosting, KNN, Logistic Regression, Naive Bayes, Decision Tree)
- **Image Processing**: OpenCV, scikit-image (LBP, GLCM, Watershed segmentation)
- **Dimensionality Reduction**: PCA, SelectKBest (ANOVA F-test)
- **Visualization**: Matplotlib, Seaborn, t-SNE

---

## Limitations

- Only 200 images per class were used due to Colab RAM constraints; a full-dataset run would likely improve accuracy further.
- CNN backbones were used as frozen feature extractors only — no domain-specific fine-tuning.
- Phase I's grayscale conversion required reloading original color images separately to recover stain-color features.
- Evaluated on a single dataset; no external validation (e.g. PBC, LISC) was performed.

## Future Work

1. End-to-end fine-tuned CNN (e.g. EfficientNetB3) trained directly on color images with augmentation
2. Vision Transformers (ViT / Swin) for global morphological context
3. Stain normalization (Vahadane / Macenko) for cross-scanner robustness
4. Grad-CAM / SHAP explainability for clinical trust
5. Extension from classification to detection/counting (YOLO / Faster R-CNN)
6. Class-imbalance handling (SMOTE, class-weighted loss) for rare classes like IG and Basophil
7. External validation on other public blood cell datasets

---

## How to Run

1. Open the notebook in Colab: [**Run in Colab**](https://colab.research.google.com/drive/1D4p2zao5av19VXqegt7LH9qI0UKPkfPy?usp=sharing)
2. Run Phase I cells to download the dataset (via `kagglehub`) and generate preprocessed images
3. Run Phase II cells to extract features, fuse them, and train/evaluate all classifiers
4. Final report figures (confusion matrix, ROC curves, t-SNE, comparison tables) are saved as `.png` files and can be downloaded directly from Colab

**Requirements:** `tensorflow`, `scikit-learn`, `scikit-image`, `opencv-python`, `kagglehub`, `matplotlib`, `seaborn`, `pandas`, `numpy`

---

## References

Key methods used in this project are based on:
- Acevedo et al. (2020) — peripheral blood cell recognition with CNNs
- He et al. (2016) — ResNet; Tan & Le (2019) — EfficientNet
- Ojala et al. (2002) — Local Binary Patterns
- Haralick et al. (1973) — GLCM texture features
- Cortes & Vapnik (1995) — SVM; Breiman (2001) — Random Forests
- van der Maaten & Hinton (2008) — t-SNE

Full reference list is included in the notebook.

---

## Author

**Rahma Dawy & Lama Ramy** — AI & Data Science, Egypt-Japan University of Science & Technology
[GitHub](https://github.com/RahmaDawy) · [LinkedIn](https://linkedin.com/in/rahmadawy)
