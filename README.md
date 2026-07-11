# Multi-Task-Face-Analysis-Emotion-Gender-and-Age-Detection-with-YOLOv8
# Multi-Task Face Analysis: Emotion, Gender, and Age Detection with YOLOv8

A real-time facial analysis pipeline that detects **emotion**, **gender**, and **age** from a single face using a dual YOLOv8 detector architecture fused with a transfer-learned age regression model. Combines object detection and continuous-value regression into one unified inference pipeline, suitable for webcam or static image input.

## Overview

This project moves beyond single-task facial analysis by combining two independently trained YOLOv8 detectors with a dedicated regression model, fused at inference time using IoU-based bounding box matching. Rather than forcing all three attributes into one oversized classification space, each task uses the modeling approach best suited to it:

- **Emotion** — YOLOv8 object detection across 9 facial expression classes
- **Gender** — YOLOv8 object detection (binary classification with localization)
- **Age** — Continuous regression via a fine-tuned MobileNetV2 backbone, since age is not a discrete category

A fusion layer matches detections from both YOLO models on the same face and produces a single combined label (e.g. `Male, 24yrs, Happy`).

## Architecture

┌─────────────────────┐
                │      Input Frame      │
                └──────────┬───────────┘
           ┌───────────────┴───────────────┐
           ▼                                 ▼
┌─────────────────────┐         ┌─────────────────────┐
│  YOLOv8n — Emotion   │         │  YOLOv8n — Gender    │
│  9-class detection    │         │  2-class detection   │
└──────────┬───────────┘         └──────────┬───────────┘
           │                                 │
           └───────────────┬─────────────────┘
                            ▼
              ┌─────────────────────────┐
              │   IoU-Based Box Fusion    │
              └────────────┬─────────────┘
                            ▼
              ┌─────────────────────────┐
              │  MobileNetV2 Age Regressor│
              │  (on fused face crop)      │
              └────────────┬─────────────┘
                            ▼
              ┌─────────────────────────┐
              │  Combined Label Output      │
              │  "Male, 24yrs, Happy"        │
              └─────────────────────────┘

 ## Datasets

| Task | Dataset | Size | Format |
|---|---|---|---|
| Emotion | [9 Facial Expressions for YOLO](https://www.kaggle.com/datasets/aklimarimi/8-facial-expressions-for-yolo) | ~70,000 images | YOLO detection (bbox + class) |
| Gender / Age | [UTKFace](https://www.kaggle.com/datasets/jangedoo/utkface-new) | ~23,000 images | Filename-encoded labels, synthetic full-frame boxes generated for YOLO training |

## Results

| Model | Metric | Score |
|---|---|---|
| Emotion (YOLOv8n) | mAP50 | 0.8494 |
| Emotion (YOLOv8n) | mAP50-95 | 0.6627 |
| Emotion (YOLOv8n) | Precision | 0.7910 |
| Emotion (YOLOv8n) | Recall | 0.7649 |
| Gender (YOLOv8n) | mAP50 | 0.9825 |
| Gender (YOLOv8n) | Precision | 0.9403 |
| Gender (YOLOv8n) | Recall | 0.9501 |
| Gender (YOLOv8n) | Classification Accuracy | 93.53% |
| Age (MobileNetV2 regressor) | MAE | 2.85 years |
| Age (MobileNetV2 regressor) | Accuracy (±5 years) | 84.37% |
| Age (MobileNetV2 regressor) | Accuracy (±10 years) | 95.89% |

*Note: Gender mAP50-95 equals mAP50 because UTKFace training used a fixed synthetic bounding box geometry (no localization variance) — this metric reflects classification accuracy rather than true detection localization difficulty.*

Full per-class breakdowns and training curves are available in the training notebooks under `notebooks/`.

## Tech Stack

- **Detection:** YOLOv8 (Ultralytics)
- **Regression:** PyTorch, torchvision (MobileNetV2, ImageNet pretrained)
- **Inference:** OpenCV
- **Training environment:** Kaggle (Tesla T4 GPU)

## Project Structure

├── models/
│   ├── emotion_yolov8n_best.pt
│   ├── gender_yolov8n_best.pt
│   └── age_regressor_mobilenetv2.pt
├── notebooks/
│   ├── emotion_detection_yolov8.ipynb
│   └── gender_age_detection.ipynb
├── fusion_inference.py
└── README.md

## Installation

```bash
git clone https://github.com/ShahidAbas/multitask-facial-analysis-yolov8.git
cd multitask-facial-analysis-yolov8
pip install ultralytics torch torchvision opencv-python numpy
```

## Usage

**Real-time webcam inference:**
```bash
python fusion_inference.py --mode webcam
```

**Static image inference:**
```bash
python fusion_inference.py --mode image --source path/to/image.jpg
```

Press `q` to exit the webcam window.

## Methodology Notes

- **Why two YOLO models instead of one:** Merging emotion, gender, and age into a single detection class space (e.g. `male-happy-adult`) creates severe class sparsity and imbalance, since no dataset labels all three attributes on the same faces at scale. Training each attribute on its own well-populated dataset, then fusing at inference time, produces significantly better per-task accuracy.
- **Why age is regression, not detection:** Age is a continuous variable. Bucketing it into detection classes discards precision and creates artificial class boundaries. A regression head trained via transfer learning on a pretrained MobileNetV2 backbone captures fine-grained age cues (skin texture, structure) more effectively than a from-scratch CNN or classification approach.
- **Fusion strategy:** Bounding boxes from the two YOLO detectors are matched via IoU (Intersection over Union) rather than assumed to align perfectly, since each model was trained independently. Unmatched detections are still reported individually rather than discarded.

## Limitations

- Independent detectors can disagree or miss detections on the same face, producing partial labels
- Synthetic full-frame bounding boxes for UTKFace (rather than model-generated ones) limit gender/age localization precision on non-cropped, real-world images
- Age regression accuracy is bounded by UTKFace's demographic distribution and may not generalize evenly across all age ranges

## Future Improvements

- Replace synthetic UTKFace boxes with a dedicated face detector for tighter localization
- Explore a shared-backbone multi-head architecture to reduce inference-time model count
- Expand emotion class coverage and address class imbalance in underperforming categories (disgust, neutral)

## Author

**Shahid Abbas** — Machine Learning & Software Development, HA Technologies (Private) Limited
[GitHub](https://github.com/ShahidAbas) · [LinkedIn](https://linkedin.com/in/shahid-abbas)
