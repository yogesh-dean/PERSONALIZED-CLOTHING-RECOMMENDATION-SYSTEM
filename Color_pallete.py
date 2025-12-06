#!/usr/bin/env python3
"""
recommend_with_palette_fixed.py

Cleaned & corrected:
- Suppresses noisy warnings (pickle, sklearn, xgboost)
- Robust model input-shape parsing
- Safe class-label handling (string keys / int keys)
- Uses Mediapipe FaceDetection / Pose as context managers
- Optional CLI (argparse) for non-interactive runs
- Safer label-encoder handling
- Defensive checks + clearer error messages
"""

import os
import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
import json
import pickle
import warnings
from collections import deque
from statistics import mode
import pandas as pd
import traceback
import argparse

# ---------------------------
# Warning suppression
# ---------------------------
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
try:
    from absl import logging as absl_logging
    absl_logging.set_verbosity(absl_logging.ERROR)
except Exception:
    pass

warnings.filterwarnings("ignore", category=UserWarning, module="pickle")
warnings.filterwarnings("ignore", category=UserWarning, module="xgboost")
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
warnings.filterwarnings("ignore", category=ImportWarning)

try:
    from sklearn.exceptions import InconsistentVersionWarning
    warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
except ImportError:
    pass

# ---------------------------
# User-editable model paths
# ---------------------------
MODEL_PATHS = {
    "skin_model": r"C:\Users\yogeshwaran\OneDrive\Documents\Desktop\project\jf\Clothing Recommendation\skin_tone_model.h5",
    "class_labels": r"C:\Users\yogeshwaran\OneDrive\Documents\Desktop\project\jf\SkinMeasureTest\class_labels.json",
    "xgb_recommender": r"C:\Users\yogeshwaran\OneDrive\Documents\Desktop\project\jf\SkinMeasureTest\xgb_dress_recommender.pkl",
    "le_dress": r"C:\Users\yogeshwaran\OneDrive\Documents\Desktop\project\jf\Clothing Recommendation\label_encoder_dress.pkl",
    "le_skintone": r"C:\Users\yogeshwaran\OneDrive\Documents\Desktop\project\jf\Clothing Recommendation\label_encoder_skintone.pkl"
}

# ---------------------------
# Utility helpers
# ---------------------------
def clean_path(p: str) -> str:
    if p is None:
        return p
    p = p.strip().replace('"', "").replace("'", "").replace("\\", "/")
    return p

def load_pickle(path):
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception as e:
        raise RuntimeError(f"Error loading pickle file {path}: {e}")

# ---------------------------
# Load Models & Encoders
# ---------------------------
print("Loading models...")

if not os.path.exists(MODEL_PATHS["skin_model"]):
    raise FileNotFoundError(f"Skin model not found: {MODEL_PATHS['skin_model']}")
skin_model = tf.keras.models.load_model(MODEL_PATHS["skin_model"])

# Determine required input image size
MODEL_IMG_SIZE = (224, 224)
try:
    model_input_shape = skin_model.input_shape
    if isinstance(model_input_shape, list):
        model_input_shape = model_input_shape[0]
    if len(model_input_shape) == 4:
        _, h, w, _ = model_input_shape
        MODEL_IMG_SIZE = (int(w) if w else 224, int(h) if h else 224)
    elif len(model_input_shape) == 3:
        h, w, _ = model_input_shape
        MODEL_IMG_SIZE = (int(w) if w else 224, int(h) if h else 224)
except Exception:
    MODEL_IMG_SIZE = (224, 224)

print(f"Skin model expects input size: {MODEL_IMG_SIZE}")

# class labels JSON
if not os.path.exists(MODEL_PATHS["class_labels"]):
    raise FileNotFoundError(f"Class labels JSON not found: {MODEL_PATHS['class_labels']}")
with open(MODEL_PATHS["class_labels"], "r", encoding="utf-8") as f:
    raw_class_labels = json.load(f)

class_labels = {}
numeric_keys = all(str(k).isdigit() for k in raw_class_labels.keys())
if numeric_keys:
    for k, v in raw_class_labels.items():
        try:
            class_labels[int(k)] = v
            class_labels[str(k)] = v
        except Exception:
            class_labels[str(k)] = v
else:
    for k, v in raw_class_labels.items():
        try:
            class_labels[int(v)] = k
            class_labels[str(v)] = k
        except Exception:
            class_labels[k] = v

# XGBoost recommender
if not os.path.exists(MODEL_PATHS["xgb_recommender"]):
    raise FileNotFoundError(f"XGB recommender not found: {MODEL_PATHS['xgb_recommender']}")
model_obj = load_pickle(MODEL_PATHS["xgb_recommender"])
if isinstance(model_obj, dict):
    xgb_model = model_obj.get("model") or model_obj.get("xgb") or model_obj.get("estimator")
    if xgb_model is None:
        raise ValueError("Pickle contains dict but no valid model key found.")
else:
    xgb_model = model_obj

# Label encoders
if os.path.exists(MODEL_PATHS["le_dress"]):
    le_dress = load_pickle(MODEL_PATHS["le_dress"])
else:
    raise FileNotFoundError(f"Label encoder (dress) not found: {MODEL_PATHS['le_dress']}")

if os.path.exists(MODEL_PATHS["le_skintone"]):
    le_skintone = load_pickle(MODEL_PATHS["le_skintone"])
else:
    le_skintone = None

print("Models loaded successfully.")

# ---------------------------
# Mediapipe params
# ---------------------------
MP_MIN_FACE_CONF = 0.6
MP_MIN_POSE_CONF = 0.6
predictions_deque = deque(maxlen=6)

# ---------------------------
# Image preprocess & helpers
# ---------------------------
def preprocess_roi(roi):
    if roi is None or roi.size == 0:
        raise ValueError("Empty ROI provided to preprocess_roi.")
    if len(roi.shape) == 2:
        roi = cv2.cvtColor(roi, cv2.COLOR_GRAY2BGR)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    try:
        v_eq = cv2.equalizeHist(v)
        hsv_eq = cv2.merge([h, s, v_eq])
        roi_eq = cv2.cvtColor(hsv_eq, cv2.COLOR_HSV2BGR)
    except Exception:
        roi_eq = roi.copy()
    img = cv2.resize(roi_eq, MODEL_IMG_SIZE)
    img = img.astype("float32") / 255.0
    return np.expand_dims(img, axis=0)

def detect_face_bbox(image):
    if image is None:
        return None
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    with mp.solutions.face_detection.FaceDetection(model_selection=0, min_detection_confidence=MP_MIN_FACE_CONF) as face_detection:
        results = face_detection.process(rgb)
    if not results or not results.detections:
        return None
    det = results.detections[0]
    bbox_rel = det.location_data.relative_bounding_box
    h, w, _ = image.shape
    x = max(0, int(bbox_rel.xmin * w))
    y = max(0, int(bbox_rel.ymin * h))
    bw = max(1, int(bbox_rel.width * w))
    bh = max(1, int(bbox_rel.height * h))
    pad_x = int(0.15 * bw)
    pad_y = int(0.20 * bh)
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(w, x + bw + pad_x)
    y2 = min(h, y + bh + pad_y)
    return x1, y1, x2 - x1, y2 - y1

def get_skin_tone(image_path):
    image_path = clean_path(image_path)
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")
    bbox = detect_face_bbox(img)
    if not bbox:
        raise ValueError("No face detected in the provided image.")
    x, y, w, h = bbox
    roi = img[y:y+h, x:x+w]
    if roi.size == 0:
        raise ValueError("Extracted face ROI is empty.")
    input_img = preprocess_roi(roi)
    preds = skin_model.predict(input_img, verbose=0)
    class_idx = int(np.argmax(preds, axis=-1)[0])
    predictions_deque.append(class_idx)
    try:
        stable_idx = int(mode(predictions_deque))
    except Exception:
        stable_idx = class_idx
    label = class_labels.get(stable_idx) or class_labels.get(str(stable_idx))
    if label is None:
        label = str(stable_idx)
    return label

# ---------------------------
# Body measurement
# ---------------------------
def get_body_measurements(image_path, height_cm):
    image_path = clean_path(image_path)
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read body image: {image_path}")
    h, w, _ = img.shape
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    with mp.solutions.pose.Pose(static_image_mode=True, min_detection_confidence=MP_MIN_POSE_CONF) as pose:
        results = pose.process(rgb)
    if not results or not results.pose_landmarks:
        raise ValueError("No pose landmarks detected in body image.")
    lm = results.pose_landmarks.landmark

    def to_point(landmark):
        return int(landmark.x * w), int(landmark.y * h)

    l_sh = to_point(lm[mp.solutions.pose.PoseLandmark.LEFT_SHOULDER])
    r_sh = to_point(lm[mp.solutions.pose.PoseLandmark.RIGHT_SHOULDER])
    l_hip = to_point(lm[mp.solutions.pose.PoseLandmark.LEFT_HIP])
    r_hip = to_point(lm[mp.solutions.pose.PoseLandmark.RIGHT_HIP])
    l_ankle = to_point(lm[mp.solutions.pose.PoseLandmark.LEFT_ANKLE])
    r_ankle = to_point(lm[mp.solutions.pose.PoseLandmark.RIGHT_ANKLE])

    top_y = min(l_sh[1], r_sh[1])
    bottom_y = max(l_ankle[1], r_ankle[1])
    pixel_height = max(1, abs(bottom_y - top_y))
    cm_per_pixel = float(height_cm) / float(pixel_height) if pixel_height else 0.0

    shoulder_px = abs(l_sh[0] - r_sh[0])
    hip_px = abs(l_hip[0] - r_hip[0])
    shoulder_cm = shoulder_px * cm_per_pixel
    hip_cm = hip_px * cm_per_pixel

    left_waist_x = min(l_hip[0], l_sh[0], r_sh[0], r_hip[0])
    right_waist_x = max(l_hip[0], l_sh[0], r_sh[0], r_hip[0])
    waist_px = max(1, right_waist_x - left_waist_x)
    waist_cm = waist_px * cm_per_pixel

    return shoulder_cm, waist_cm, hip_cm

# ---------------------------
# Color palettes
# ---------------------------
PALETTES = {
    "Fair": ["#0F4C81", "#FF6F61", "#F4A300", "#6B4226"],
    "Medium": ["#004953", "#FFB347", "#3B3B6D", "#F5F5DC"],
    "Olive": ["#556B2F", "#FF7F50", "#FFD700", "#2E8B57"],
    "Brown": ["#FF6347", "#FFDAB9", "#20B2AA", "#DAA520"],
    "Dark": ["#FFD700", "#00CED1", "#FF4500", "#6A5ACD"]
}

# ---------------------------
# Main flow
# ---------------------------
def run_recommendation(size, skin_image, body_image, garment_type):
    size_to_height = {"S": 160, "M": 165, "L": 170, "XL": 175}
    if size not in size_to_height:
        raise ValueError("Invalid size. Choose from S/M/L/XL.")
    height_cm = size_to_height[size]
    predictions_deque.clear()

    skin_tone = get_skin_tone(skin_image)
    print(f"\n🎨 Detected Skin Tone: {skin_tone}")

    shoulder_cm, waist_cm, hip_cm = get_body_measurements(body_image, height_cm)
    print(f"\n📏 Body Measurements:")
    print(f"  Shoulder: {shoulder_cm:.1f} cm")
    print(f"  Waist:    {waist_cm:.1f} cm")
    print(f"  Hip:      {hip_cm:.1f} cm")

    features = {
        "height_cm": float(height_cm),
        "shoulder_cm": float(shoulder_cm),
        "waist_cm": float(waist_cm),
        "hip_cm": float(hip_cm),
        "waist_to_height": float(waist_cm) / float(height_cm) if height_cm else 0.0,
        "shoulder_to_hip": float(shoulder_cm) / float(hip_cm) if hip_cm else 0.0,
        "waist_minus_hip": float(waist_cm) - float(hip_cm),
        "skintone_encoded": 0
    }

    try:
        if le_skintone is not None and hasattr(le_skintone, "transform"):
            features["skintone_encoded"] = int(le_skintone.transform([skin_tone])[0])
    except Exception:
        for k, v in class_labels.items():
            if isinstance(v, str) and v.lower() == str(skin_tone).lower():
                try:
                    features["skintone_encoded"] = int(k)
                    break
                except Exception:
                    continue

    features["shoulder_to_waist_ratio"] = float(shoulder_cm) / float(waist_cm) if waist_cm else 0.0
    features["hip_to_waist_ratio"] = float(hip_cm) / float(waist_cm) if waist_cm else 0.0

    df = pd.DataFrame([features])
    pred_encoded = xgb_model.predict(df)[0]
    try:
        pred_label = le_dress.inverse_transform([pred_encoded])[0]
    except Exception:
        pred_label = str(pred_encoded)

    print(f"\n👗 Recommended Dress Type: {pred_label}")

    palette_key = None
    if isinstance(skin_tone, str):
        for k in PALETTES.keys():
            if k.lower() == skin_tone.lower():
                palette_key = k
                break
    if not palette_key:
        palette_key = "Medium"
    suggested_colors = PALETTES.get(palette_key, PALETTES["Medium"])
    print(f"\n🎯 Suggested Colors for skin tone '{skin_tone}' and garment '{garment_type}':")
    for c in suggested_colors:
        print(" ", c)

    return {
        "skin_tone": skin_tone,
        "measurements": {"shoulder_cm": shoulder_cm, "waist_cm": waist_cm, "hip_cm": hip_cm},
        "predicted_label": pred_label,
        "colors": suggested_colors
    }

def main():
    parser = argparse.ArgumentParser(description="Clothing recommender (face + body images).")
    parser.add_argument("--size", type=str, help="Size S/M/L/XL (if omitted interactive prompt used)")
    parser.add_argument("--face", type=str, help="Path to face image")
    parser.add_argument("--body", type=str, help="Path to body image")
    parser.add_argument("--garment", type=str, default="TSHIRT", help="Garment type (Tshirt/Shirt/Dress)")
    args = parser.parse_args()

    try:
        if args.size and args.face and args.body:
            size = args.size.strip().upper()
            face_img = clean_path(args.face)
            body_img = clean_path(args.body)
            garment_type = (args.garment or "TSHIRT").strip().upper()
        else:
            print("Clothing Size (S/M/L/XL):")
            size_to_height = {"S": 160, "M": 165, "L": 170, "XL": 175}
            while True:
                size = input("Enter size (S/M/L/XL): ").strip().upper()
                if size in size_to_height:
                    break
                print("Invalid input. Try again.")
            face_img = clean_path(input("Path to face image: ").strip())
            body_img = clean_path(input("Path to full-body image: ").strip())
            garment_type = input("Garment type (Tshirt/Shirt/Dress) [default Tshirt]: ").strip().upper() or "TSHIRT"

        run_recommendation(size, face_img, body_img, garment_type)
        print("\n✅ Done.")
    except Exception:
        print("\n❌ Error occurred:")
        traceback.print_exc()

if __name__ == "__main__":
    main()
