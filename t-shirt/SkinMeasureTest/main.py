import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
import json
import os
import pickle
from collections import deque
from statistics import mode
import pandas as pd

# --- Helper to clean path ---
def clean_path(p):
    return p.strip().replace('"', '').replace("'", "").replace("\\", "/")

# --- Load Skin Tone Classifier ---
skin_model = tf.keras.models.load_model(
    r"C:\Users\yogeshwaran\OneDrive\Documents\Desktop\project\jf\Clothing Recommendation\skin_tone_model.h5"
)
with open(r"C:\Users\yogeshwaran\OneDrive\Documents\Desktop\project\jf\SkinMeasureTest\class_labels.json", "r") as f:
    class_labels = json.load(f)

# --- Load Dress Model and Encoders (handles dict or model directly) ---
with open(r"C:\Users\yogeshwaran\OneDrive\Documents\Desktop\project\jf\SkinMeasureTest\xgb_dress_recommender.pkl", "rb") as f:
    model_obj = pickle.load(f)
    if isinstance(model_obj, dict):
        xgb_model = model_obj.get("model", None)
        if xgb_model is None:
            raise ValueError("Model dictionary does not contain 'model' key.")
    else:
        xgb_model = model_obj

with open(r"C:\Users\yogeshwaran\OneDrive\Documents\Desktop\project\jf\SkinMeasureTest\label_encoder_dress.pkl", "rb") as f:
    le_dress = pickle.load(f)

with open(r"C:\Users\yogeshwaran\OneDrive\Documents\Desktop\project\jf\SkinMeasureTest\label_encoder_skintone.pkl", "rb") as f:
    le_skintone = pickle.load(f)

# --- Initialize Mediapipe ---
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.7)
mp_face = mp.solutions.face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.6)

IMG_SIZE = (128, 128)
predictions_deque = deque(maxlen=10)

# --- Preprocess Skin Image ---
def preprocess_roi(roi):
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    v_eq = cv2.equalizeHist(v)
    hsv_eq = cv2.merge([h, s, v_eq])
    roi_eq = cv2.cvtColor(hsv_eq, cv2.COLOR_HSV2BGR)
    img = cv2.resize(roi_eq, IMG_SIZE)
    img = img.astype("float32") / 255.0
    return np.expand_dims(img, axis=0)

# --- Face Detection ---
def detect_face(image):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = mp_face.process(rgb)
    if results.detections:
        bbox = results.detections[0].location_data.relative_bounding_box
        h, w, _ = image.shape
        x, y = int(bbox.xmin * w), int(bbox.ymin * h)
        width, height = int(bbox.width * w), int(bbox.height * h)
        return x, y, width, height
    return None

# --- Skin Tone Detection ---
def get_skin_tone(image_path):
    print(f"Reading skin image from: {image_path}")
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("Invalid image path for skin tone.")
    bbox = detect_face(img)
    if not bbox:
        raise ValueError("No face detected.")
    x, y, w, h = bbox
    roi = img[y:y+h, x:x+w]
    if roi.size == 0:
        raise ValueError("Invalid face ROI.")
    input_img = preprocess_roi(roi)
    preds = skin_model.predict(input_img, verbose=0)
    class_idx = np.argmax(preds)
    predictions_deque.append(class_idx)
    try:
        stable_idx = mode(predictions_deque)
    except:
        stable_idx = class_idx
    label = class_labels[str(stable_idx)]
    return label

# --- Body Measurement ---
def get_body_measurements(image_path, height_cm):
    print(f"Reading body image from: {image_path}")
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("Invalid image path for body shape.")
    h, w, _ = img.shape
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb)
    if not results.pose_landmarks:
        raise ValueError("No pose landmarks detected.")
    lm = results.pose_landmarks.landmark

    def get_point(idx): return int(lm[idx].x * w), int(lm[idx].y * h)

    l_sh, r_sh = get_point(mp_pose.PoseLandmark.LEFT_SHOULDER), get_point(mp_pose.PoseLandmark.RIGHT_SHOULDER)
    l_hip, r_hip = get_point(mp_pose.PoseLandmark.LEFT_HIP), get_point(mp_pose.PoseLandmark.RIGHT_HIP)
    l_ankle, r_ankle = get_point(mp_pose.PoseLandmark.LEFT_ANKLE), get_point(mp_pose.PoseLandmark.RIGHT_ANKLE)

    pixel_height = abs(min(l_sh[1], r_sh[1]) - max(l_ankle[1], r_ankle[1]))
    if pixel_height == 0:
        raise ValueError("Person not fully visible.")
    cm_per_pixel = height_cm / pixel_height

    shoulder_cm = abs(l_sh[0] - r_sh[0]) * cm_per_pixel
    hip_cm = abs(l_hip[0] - r_hip[0]) * cm_per_pixel
    waist_x_center = ((l_sh[0] + r_sh[0]) // 2 + (l_hip[0] + r_hip[0]) // 2) // 2
    waist_cm = abs(waist_x_center - l_hip[0]) * 2 * cm_per_pixel

    return shoulder_cm, waist_cm, hip_cm

# --- MAIN ---
if __name__ == "__main__":
    print("Clothing Size (S/M/L/XL):")
    size_to_height = {"S": 160, "M": 165, "L": 170, "XL": 175}
    while True:
        size = input("Enter size: ").strip().upper()
        if size in size_to_height:
            height_cm = size_to_height[size]
            break
        print("Invalid input. Try again.")

    skin_image = clean_path(input("Path to face image: "))
    body_image = clean_path(input("Path to full-body image: "))

    try:
        # Step 1: Get Skin Tone
        skin_tone = get_skin_tone(skin_image)
        print(f"\n🎨 Detected Skin Tone: {skin_tone}")

        # Step 2: Body Measurements
        shoulder_cm, waist_cm, hip_cm = get_body_measurements(body_image, height_cm)
        print(f"\n📏 Body Measurements:")
        print(f"  Shoulder: {shoulder_cm:.1f} cm")
        print(f"  Waist:    {waist_cm:.1f} cm")
        print(f"  Hip:      {hip_cm:.1f} cm")

        # Step 3: Feature Engineering
        features = {
            "height_cm": height_cm,
            "shoulder_cm": shoulder_cm,
            "waist_cm": waist_cm,
            "hip_cm": hip_cm,
            "waist_to_height": waist_cm / height_cm,
            "shoulder_to_hip": shoulder_cm / hip_cm,
            "waist_minus_hip": waist_cm - hip_cm,
            "skintone_encoded": le_skintone.transform([skin_tone])[0],
            "shoulder_to_waist_ratio": shoulder_cm / waist_cm,
            "hip_to_waist_ratio": hip_cm / waist_cm
        }

        df = pd.DataFrame([features])
        pred_encoded = xgb_model.predict(df)[0]
        pred_label = le_dress.inverse_transform([pred_encoded])[0]

        print(f"\n👗 Recommended Dress: {pred_label}")

    except Exception as e:
        print(f"\n❌ Error: {e}")
