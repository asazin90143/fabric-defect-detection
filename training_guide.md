# Fabric Defect Model Training Guide

To maximize accuracy using the new Advanced Architecture Frameworks (Ensembling, Hierarchical Models), you must retrain your `.tflite` models with a high-quality, augmented dataset.

## 1. Dataset Structuring
When using MediaPipe Model Maker or TensorFlow Lite Model Maker, your image folder structure is critical.

**For the Hierarchical Router Model (`determineFabricType`):**
```
dataset_router/
├── denim/
│   ├── img1.jpg
│   └── img2.jpg
├── cotton/
└── silk/
```

**For the Defect Classifiers (e.g., `classifierv6.tflite`):**
```
dataset_classifier/
├── hole/
├── stain/
├── tear/
├── thread_error/
└── defect_free/ (Crucial: Include a large set of perfect fabric)
```

## 2. Data Augmentation
To make your models robust against different lighting and factory conditions, you *must* augment your images before or during training.

If using Python (`albumentations` library), apply these transformations:

```python
import albumentations as A

transform = A.Compose([
    A.RandomRotate90(p=0.5),              # Fabric orientation doesn't matter
    A.HorizontalFlip(p=0.5), 
    A.VerticalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.4),    # Simulates factory lighting changes
    A.MotionBlur(p=0.2),                  # Simulates camera movement
    A.GaussNoise(p=0.2),                  # Simulates cheap camera sensors
])
```

## 3. Retraining for Ensembling
When training, run your script twice with different backbone architectures to create the ensemble pair:

**Run 1 (The Shape Detector):** Use `MobileNetV2` or `MobileNetV3`.
**Run 2 (The Texture Specialist):** Use `EfficientNet-Lite0` or `EfficientNet-Lite2`.

Export both to `.tflite` and load them into `app.js`'s `imageClassifier` and `imageClassifierAlt` variables.
