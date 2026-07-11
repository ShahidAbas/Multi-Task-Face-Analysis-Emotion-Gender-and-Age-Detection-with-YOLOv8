"""
Multi-Task Face Analysis — Fusion Inference Pipeline
Combines three trained models (emotion, gender, age) into a single
real-time detection pipeline using IoU-based bounding box fusion.

Usage:
    python fusion_inference.py --mode webcam
    python fusion_inference.py --mode image --source path/to/image.jpg
"""

import argparse
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from ultralytics import YOLO


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
EMOTION_MODEL_PATH = "models/emotion_yolov8n_best.pt"
GENDER_MODEL_PATH = "models/gender_yolov8n_best.pt"
AGE_MODEL_PATH = "models/age_regressor_mobilenetv2.pt"

CONF_THRESHOLD = 0.4
IOU_MATCH_THRESHOLD = 0.3
GENDER_CLASS_NAMES = ["Male", "Female"]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# Age Regressor Architecture (must match training-time definition exactly)
# ---------------------------------------------------------------------------
class AgeRegressor(nn.Module):
    def __init__(self):
        super().__init__()
        backbone = models.mobilenet_v2(weights=None)
        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(1280, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 1)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        return self.regressor(x).squeeze(1)


# ---------------------------------------------------------------------------
# Model Loading
# ---------------------------------------------------------------------------
def load_models():
    # Load both YOLO detectors and the PyTorch age regressor
    emotion_model = YOLO(EMOTION_MODEL_PATH)
    gender_model = YOLO(GENDER_MODEL_PATH)

    age_model = AgeRegressor().to(DEVICE)
    age_model.load_state_dict(torch.load(AGE_MODEL_PATH, map_location=DEVICE))
    age_model.eval()

    return emotion_model, gender_model, age_model


# Preprocessing pipeline matching age model's training-time transform
age_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


# ---------------------------------------------------------------------------
# Fusion Utilities
# ---------------------------------------------------------------------------
def compute_iou(box_a, box_b):
    # Standard IoU between two [x1, y1, x2, y2] boxes
    xa1, ya1, xa2, ya2 = box_a
    xb1, yb1, xb2, yb2 = box_b

    inter_x1, inter_y1 = max(xa1, xb1), max(ya1, yb1)
    inter_x2, inter_y2 = min(xa2, xb2), min(ya2, yb2)
    inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)

    area_a = (xa2 - xa1) * (ya2 - ya1)
    area_b = (xb2 - xb1) * (yb2 - yb1)
    union_area = area_a + area_b - inter_area

    return inter_area / union_area if union_area > 0 else 0.0


def match_detections(emotion_boxes, emotion_labels, gender_boxes, gender_labels):
    # Match each emotion box to the best-overlapping gender box via IoU
    matches = []
    used_gender_idxs = set()

    for e_box, e_label in zip(emotion_boxes, emotion_labels):
        best_iou, best_idx = 0.0, -1
        for i, g_box in enumerate(gender_boxes):
            if i in used_gender_idxs:
                continue
            iou = compute_iou(e_box, g_box)
            if iou > best_iou:
                best_iou, best_idx = iou, i

        if best_iou >= IOU_MATCH_THRESHOLD and best_idx != -1:
            used_gender_idxs.add(best_idx)
            matches.append((e_box, e_label, gender_labels[best_idx]))
        else:
            # No matching gender detection found — emotion box still reported alone
            matches.append((e_box, e_label, None))

    return matches


def predict_age(frame, box, age_model):
    # Crop the face region and run it through the age regressor
    x1, y1, x2, y2 = [max(0, int(v)) for v in box]
    face_crop = frame[y1:y2, x1:x2]

    if face_crop.size == 0:
        return None

    face_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
    tensor = age_transform(face_rgb).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        predicted_age = age_model(tensor).item()

    return round(predicted_age)


# ---------------------------------------------------------------------------
# Frame Processing
# ---------------------------------------------------------------------------
def process_frame(frame, emotion_model, gender_model, age_model):
    # Run both detectors independently on the same frame
    emotion_results = emotion_model.predict(frame, conf=CONF_THRESHOLD, verbose=False)[0]
    gender_results = gender_model.predict(frame, conf=CONF_THRESHOLD, verbose=False)[0]

    emotion_boxes = emotion_results.boxes.xyxy.cpu().numpy()
    emotion_labels = [emotion_model.names[int(c)] for c in emotion_results.boxes.cls]

    gender_boxes = gender_results.boxes.xyxy.cpu().numpy()
    gender_labels = [GENDER_CLASS_NAMES[int(c)] for c in gender_results.boxes.cls]

    matches = match_detections(emotion_boxes, emotion_labels, gender_boxes, gender_labels)

    # Draw one combined label per matched face
    for box, emotion, gender in matches:
        age = predict_age(frame, box, age_model)
        x1, y1, x2, y2 = [int(v) for v in box]

        label_parts = [p for p in [gender, f"{age}yrs" if age else None, emotion] if p]
        label = ", ".join(label_parts)

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, label, (x1, max(y1 - 10, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    return frame


# ---------------------------------------------------------------------------
# Entry Points
# ---------------------------------------------------------------------------
def run_webcam(emotion_model, gender_model, age_model):
    # Open the default webcam and run fusion inference frame by frame
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: could not open webcam.")
        return

    print("Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = process_frame(frame, emotion_model, gender_model, age_model)
        cv2.imshow("Face Analysis — Emotion / Gender / Age", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def run_image(emotion_model, gender_model, age_model, image_path):
    # Run fusion inference on a single static image and display the result
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"Error: could not read image at {image_path}")
        return

    frame = process_frame(frame, emotion_model, gender_model, age_model)
    cv2.imshow("Face Analysis — Emotion / Gender / Age", frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["webcam", "image"], required=True)
    parser.add_argument("--source", type=str, help="Path to image file (required if mode=image)")
    args = parser.parse_args()

    emotion_model, gender_model, age_model = load_models()

    if args.mode == "webcam":
        run_webcam(emotion_model, gender_model, age_model)
    elif args.mode == "image":
        if not args.source:
            raise ValueError("--source is required when mode=image")
        run_image(emotion_model, gender_model, age_model, args.source)
