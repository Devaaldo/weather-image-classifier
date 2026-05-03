# Weather Image Classifier

Multi-class weather image classification using MobileNetV2 transfer learning.
Classifies images into four weather categories: **Cloudy, Rain, Shine, Sunrise**.

**Author:** Akbar Pradana  
**Dicoding ID:** akbarprdna

---

## Dataset

| Property | Value |
|---|---|
| Source | [Multiclass Weather Dataset](https://www.kaggle.com/datasets/pratik2901/multiclass-weather-dataset) (Kaggle, CC BY 4.0) |
| Total images | 1,125 |
| Classes | Cloudy (300), Rain (215), Shine (253), Sunrise (357) |
| Split | 70% train / 15% validation / 15% test |

### Class Distribution

![Class Distribution](figures/class_distribution.png)

### Sample Images

![Sample Images](figures/sample_images.png)

---

## Architecture

Two models are trained and compared:

### Baseline — Custom CNN from Scratch

| Component | Detail |
|---|---|
| Input size | 150 × 150 × 3 |
| Blocks | Conv(32) → Conv(64) → Conv(128) → Conv(256) |
| Head | GlobalAveragePooling2D → Dense(256, relu) → Dropout(0.5) → Dense(4, softmax) |
| Total params | ~11.2M |

### Final Model — MobileNetV2 Transfer Learning

| Component | Detail |
|---|---|
| Backbone | MobileNetV2 (ImageNet pretrained, 2.26M params) |
| Pooling | GlobalAveragePooling2D |
| Head | Dense(512, relu) → BatchNormalization → Dropout(0.4) → Dense(4, softmax) |
| Input size | 224 × 224 × 3 |
| Total params | ~2.92M |

---

## Training Strategy

Two-phase transfer learning:

1. **Phase 1 — Head training:** MobileNetV2 fully frozen, only the classifier head is trained (`lr=1e-3`)
2. **Phase 2 — Fine-tuning:** Top 30 layers of MobileNetV2 unfrozen, continued from best phase 1 checkpoint (`lr=1e-5`)

Callbacks: `EarlyStopping`, `ModelCheckpoint`, `ReduceLROnPlateau`  
Class imbalance handled via `compute_class_weight('balanced')`.

### Training History

![Training History](figures/training_history_mobilenetv2.png)

---

## Results

### Model Comparison

| Model | Input Size | Params | Test Accuracy | Test Loss |
|---|---|---|---|---|
| Baseline CNN (scratch) | 150×150 | 11,203,556 | 84.62% | 0.4958 |
| MobileNetV2 (transfer) | 224×224 | 2,917,956 | 84.62% | 0.3718 |

### Classification Report (MobileNetV2)

| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Cloudy | 0.74 | 0.89 | 0.81 | 45 |
| Rain | 0.93 | 0.76 | 0.83 | 33 |
| Shine | 0.77 | 0.89 | 0.83 | 38 |
| Sunrise | 1.00 | 0.83 | 0.91 | 53 |
| **Macro avg** | **0.86** | **0.84** | **0.84** | 169 |

### Confusion Matrix

![Confusion Matrix](figures/confusion_matrix.png)

### Inference Demo

![Inference Grid](figures/inference_grid.png)

---

## Folder Structure

```
multiclass-weather/
├── dataset/                      # Raw images (download from Kaggle)
│   └── Multi-class Weather Dataset/
│       ├── Cloudy/
│       ├── Rain/
│       ├── Shine/
│       └── Sunrise/
├── figures/                      # All plots saved by the notebook
├── checkpoints/                  # Phase 1 and baseline best weights
├── tflite/
│   ├── model.tflite
│   └── label.txt
├── tfjs_model/                   # TensorFlow.js weights + model.json
├── saved_model/                  # TF SavedModel format
├── best_model.keras              # Primary model artifact
├── class_names.json              # Class index mapping
├── weather-multiclass.ipynb      # Main notebook
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Export Formats

| Format | Path | Notes |
|---|---|---|
| Keras | `best_model.keras` | Primary artifact — Python inference and training continuation |
| SavedModel | `saved_model/` | TF Serving and cloud deployment |
| TF-Lite | `tflite/model.tflite` | Mobile and embedded devices (dynamic quantisation) |
| TensorFlow.js | `tfjs_model/` | Browser and Node.js applications |

> **Note:** SavedModel export requires Python 3.10 or 3.11. On Python 3.12 + TF 2.17 (Windows), a known `_DictWrapper` bug in TF's checkpoint traversal prevents export. Use `best_model.keras` as the primary artifact.

---

## How to Run

```bash
pip install -r requirements.txt
jupyter notebook weather-multiclass.ipynb
```

To restore the model after a kernel restart, run **Section 10 (Reload Model)** in the notebook.
