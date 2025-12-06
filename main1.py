import streamlit as st
import os
import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
import json
import pickle
from collections import deque
from statistics import mode
import pandas as pd
import xgboost as xgb
import warnings
import sys
import traceback

# --- Stderr Suppression for warnings ---
class StderrSuppressor:
    def __init__(self):
        self.original_stderr = sys.stderr
    def write(self, s):
        pass
    def flush(self):
        pass
    def __enter__(self):
        sys.stderr = self
        return self
    def __exit__(self, exc_type, exc_val, exc_tb):
        sys.stderr = self.original_stderr

# --- Suppress TensorFlow and other warnings ---
with StderrSuppressor():
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
    warnings.filterwarnings("ignore")
    try:
        from absl import logging as absl_logging
        absl_logging.set_verbosity(absl_logging.ERROR)
    except ImportError:
        pass

# Get the base directory of the script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# --- Load models and encoders (cached for performance) ---
@st.cache_resource
def load_models_and_encoders():
    try:
        skin_model_path = os.path.join(BASE_DIR, "skin_tone_model.h5")
        class_labels_path = os.path.join(BASE_DIR, "class_labels.json")
        xgb_model_path = os.path.join(BASE_DIR, "xgb_dress_recommender.json")
        le_dress_path = os.path.join(BASE_DIR, "label_encoder_dress.pkl")
        le_skintone_path = os.path.join(BASE_DIR, "label_encoder_skintone.pkl")
        
        skin_model = tf.keras.models.load_model(skin_model_path)
        with open(class_labels_path, "r") as f:
            class_labels = json.load(f)

        xgb_model = xgb.Booster()
        xgb_model.load_model(xgb_model_path)
        with open(le_dress_path, "rb") as f:
            le_dress = pickle.load(f)
        with open(le_skintone_path, "rb") as f:
            le_skintone = pickle.load(f)
        
        return skin_model, class_labels, xgb_model, le_dress, le_skintone
    except Exception as e:
        st.error(f"Error loading models or encoders: {e}")
        st.stop()

# --- Initialize Mediapipe ---
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.7)

# Lazy MediaPipe face detector with fallback
def get_mediapipe_face_detector():
    try:
        fd = mp.solutions.face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.6)
        return fd
    except Exception as e:
        print("Failed to initialize MediaPipe FaceDetection:", e)
        traceback.print_exc()
        return None

# Haar fallback
HAAR_FALLBACK_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
haar_detector = None
if os.path.exists(HAAR_FALLBACK_PATH):
    haar_detector = cv2.CascadeClassifier(HAAR_FALLBACK_PATH)

# --- Preprocess skin image ---
def preprocess_roi(roi, img_size):
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    v_eq = cv2.equalizeHist(v)
    hsv_eq = cv2.merge([h, s, v_eq])
    roi_eq = cv2.cvtColor(hsv_eq, cv2.COLOR_HSV2BGR)
    img = cv2.resize(roi_eq, img_size)
    img = img.astype("float32") / 255.0
    return np.expand_dims(img, axis=0)

# --- Detect face ---
def detect_face(image):
    # Try MediaPipe first
    try:
        fd = get_mediapipe_face_detector()
        if fd is not None:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = fd.process(rgb)
            fd.close()
            if results and results.detections:
                bbox = results.detections[0].location_data.relative_bounding_box
                h_img, w_img, _ = image.shape
                x = max(int(bbox.xmin * w_img), 0)
                y = max(int(bbox.ymin * h_img), 0)
                w = int(bbox.width * w_img)
                h = int(bbox.height * h_img)
                return x, y, w, h
    except Exception as e:
        print("MediaPipe face detection failed:", e)
        traceback.print_exc()

    # Fallback to Haar cascade
    if haar_detector is not None:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = haar_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
        if len(faces) > 0:
            x, y, w, h = faces[0]
            return x, y, w, h

    return None

# --- Get skin tone ---
def get_skin_tone(img_bytes, skin_model, class_labels):
    img_array = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Invalid image file for skin tone.")

    bbox = detect_face(img)
    if not bbox:
        raise ValueError("No face detected in the image.")
    
    x, y, w, h = bbox
    roi = img[y:y + h, x:x + w]
    if roi.size == 0:
        raise ValueError("Invalid face ROI.")
    
    model_input_shape = skin_model.input_shape
    IMG_SIZE = (model_input_shape[1], model_input_shape[2])
    input_img = preprocess_roi(roi, IMG_SIZE)
    preds = skin_model.predict(input_img, verbose=0)
    class_idx = np.argmax(preds)
    
    label = class_labels[str(class_idx)]
    return label

# --- Get body measurements ---
def get_body_measurements(img_bytes, height_cm):
    img_array = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Invalid image file for body shape.")
    
    h, w, _ = img.shape
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb)
    
    if not results.pose_landmarks:
        raise ValueError("No pose landmarks detected. Please use a full-body image.")
    
    lm = results.pose_landmarks.landmark

    def get_point(idx):
        return int(lm[idx].x * w), int(lm[idx].y * h)

    l_sh, r_sh = get_point(mp_pose.PoseLandmark.LEFT_SHOULDER), get_point(mp_pose.PoseLandmark.RIGHT_SHOULDER)
    l_hip, r_hip = get_point(mp_pose.PoseLandmark.LEFT_HIP), get_point(mp_pose.PoseLandmark.RIGHT_HIP)
    l_ankle, r_ankle = get_point(mp_pose.PoseLandmark.LEFT_ANKLE), get_point(mp_pose.PoseLandmark.RIGHT_ANKLE)

    pixel_height = abs(min(l_sh[1], r_sh[1]) - max(l_ankle[1], r_ankle[1]))
    if pixel_height == 0:
        raise ValueError("Person not fully visible in the image.")

    cm_per_pixel = height_cm / pixel_height
    shoulder_cm = abs(l_sh[0] - r_sh[0]) * cm_per_pixel
    hip_width = abs(l_hip[0] - r_hip[0]) * cm_per_pixel
    
    waist_x_center = ((l_sh[0] + r_sh[0]) // 2 + (l_hip[0] + r_hip[0]) // 2) // 2
    waist_width = abs(waist_x_center - l_hip[0]) * 2 * cm_per_pixel
    
    waist_circ = waist_width * 3.14159
    hip_circ = hip_width * 3.14159
    
    return shoulder_cm, waist_circ, hip_circ

# --- Color palettes ---
PALETTES = {
    "Fair": [("Navy Blue", "#000080"), ("Living Coral", "#FF6F61"), ("Saffron", "#F4C430"), ("Dark Brown", "#654321")],
    "Medium": [("Deep Teal", "#014D4E"), ("Warm Apricot", "#FFB347"), ("Indigo", "#4B0082"), ("Beige", "#F5F5DC")],
    "Olive": [("Dark Olive Green", "#556B2F"), ("Coral", "#FF7F50"), ("Gold", "#FFD700"), ("Sea Green", "#2E8B57")],
    "Brown": [("Tomato Red", "#FF6347"), ("Peach Puff", "#FFDAB9"), ("Light Sea Green", "#20B2AA"), ("Goldenrod", "#DAA520")],
    "Dark": [("Gold", "#FFD700"), ("Dark Turquoise", "#00CED1"), ("Orange Red", "#FF4500"), ("Slate Blue", "#6A5ACD")]
}

# --- CORRECTED PATHS ---
def get_image_path(folder, filename):
    return os.path.join(BASE_DIR, folder, filename)

T_SHIRT_IMAGES = {
    "Navy Blue": [get_image_path("Shirts", "navy_blue_shirt_1.jpg"), get_image_path("Shirts", "navy_blue_shirt_2.jpg")],
    "Living Coral": [get_image_path("Shirts", "living_coral_shirt_1.jpg")],
    "Saffron": [get_image_path("Shirts", "saffron_shirt_1.jpg"), get_image_path("Shirts", "saffron_shirt_2.jpeg")],
    "Dark Brown": [get_image_path("Shirts", "dark_brown_shirt_1.jpg")],
    "Deep Teal": [get_image_path("Shirts", "deep_teal_shirt_1.jpg"), get_image_path("Shirts", "deep_teal_shirt_2.jpeg")],
    "Warm Apricot": [get_image_path("Shirts", "warm_apricot_shirt_1.jpg")],
    "Indigo": [get_image_path("Shirts", "indigo_shirt_1.jpg")],
    "Beige": [get_image_path("Shirts", "beige_shirt_1.jpg"), get_image_path("Shirts", "beige_shirt_2.jpg")],
    "Dark Olive Green": [get_image_path("Shirts", "dark_olive_green_shirt_1.jpg")],
    "Coral": [get_image_path("Shirts", "coral_shirt_1.jpg")],
    "Gold": [get_image_path("Shirts", "gold_shirt_1.jpg")],
    "Sea Green": [get_image_path("Shirts", "light_sea_green_shirt_1.jpg")],
    "Tomato Red": [get_image_path("Shirts", "tomato_red_shirt_1.jpg"), get_image_path("Shirts", "tomato_red_shirt_2.jpg")],
    "Peach Puff": [get_image_path("Shirts", "peach_puff_shirt_1.jpg"), get_image_path("Shirts", "peach_puff_shirt_2.jpg")],
    "Light Sea Green": [get_image_path("Shirts", "sea_green_shirt_1.jpg")],
    "Goldenrod": [get_image_path("Shirts", "goldenrod_shirt_1.jpeg")],
    "Dark Turquoise": [get_image_path("Shirts", "dark_turquoise_shirt_1.jpg")],
    "Orange Red": [get_image_path("Shirts", "orange_red_shirt_1.jpg")],
    "Slate Blue": [get_image_path("Shirts", "slate_blue_shirt_1.jpg")]
}
SHIRT_IMAGES = T_SHIRT_IMAGES

# --- Streamlit UI ---
st.set_page_config(page_title="👗 Clothing Recommendation", layout="wide")
st.title("👗 Clothing Recommendation System")

st.markdown("Welcome! Upload a clear face image and a full-body image to get personalized clothing recommendations based on your skin tone and body measurements.")

# Load models and encoders
skin_model, class_labels, xgb_model, le_dress, le_skintone = load_models_and_encoders()

# User Inputs
st.subheader("1. Enter Your Details")
size_options = {"S": 160, "M": 165, "L": 170, "XL": 175}
selected_size_label = st.selectbox("Select your clothing size (S/M/L/XL):", list(size_options.keys()))
height_cm = size_options[selected_size_label]

st.subheader("2. Upload Your Images")
face_image = st.file_uploader("Upload a face image:", type=["jpg", "jpeg", "png"])
body_image = st.file_uploader("Upload a full-body image:", type=["jpg", "jpeg", "png"])

# Initialize session state
if 'results' not in st.session_state:
    st.session_state.results = None

if st.button("Get Recommendations"):
    if not face_image or not body_image:
        st.warning("Please upload both a face image and a full-body image.")
    else:
        with st.spinner("Analyzing images..."):
            try:
                # Get Skin Tone
                skin_tone = get_skin_tone(face_image.read(), skin_model, class_labels)
                
                # Get Body Measurements
                body_image_bytes = body_image.read()
                shoulder_cm, waist_cm, hip_cm = get_body_measurements(body_image_bytes, height_cm)

                # Features for XGBoost model
                features = {
                    "height_cm": height_cm,
                    "shoulder_cm": shoulder_cm,
                    "waist_cm": waist_cm,
                    "hip_cm": hip_cm,
                    "waist_to_height": waist_cm / height_cm if height_cm else 0,
                    "shoulder_to_hip": shoulder_cm / hip_cm if hip_cm else 0,
                    "waist_minus_hip": waist_cm - hip_cm,
                    "skintone_encoded": le_skintone.transform([skin_tone])[0] if skin_tone in le_skintone.classes_ else le_skintone.transform(['Medium'])[0],
                    "shoulder_to_waist_ratio": shoulder_cm / waist_cm if waist_cm else 0,
                    "hip_to_waist_ratio": hip_cm / waist_cm if waist_cm else 0,
                }
                df = pd.DataFrame([features])
                dmatrix = xgb.DMatrix(df)
                
                # Predict dress recommendation
                pred_encoded = int(xgb_model.predict(dmatrix)[0])
                pred_label = le_dress.inverse_transform([pred_encoded])[0]

                # Store results
                st.session_state.results = {
                    'skin_tone': skin_tone,
                    'shoulder_cm': shoulder_cm,
                    'waist_cm': waist_cm,
                    'hip_cm': hip_cm,
                    'pred_label': pred_label
                }

            except Exception as e:
                st.error(f"An error occurred: {e}")
                st.info("Please ensure your images are clear, well-lit, and the full body is visible.")
                st.session_state.results = None

# --- Display results ---
if st.session_state.results:
    results = st.session_state.results
    skin_tone = results['skin_tone']
    shoulder_cm = results['shoulder_cm']
    waist_cm = results['waist_cm']
    hip_cm = results['hip_cm']
    pred_label = results['pred_label']

    st.subheader("✅ Recommendation Results")
    st.metric("🎨 Detected Skin Tone", skin_tone)

    st.subheader("📏 Body Measurements")
    col1, col2, col3 = st.columns(3)
    col1.metric("Shoulder", f"{shoulder_cm:.1f} cm")
    col2.metric("Waist", f"{waist_cm:.1f} cm")
    col3.metric("Hip", f"{hip_cm:.1f} cm")

    st.subheader("👗 Recommended Dress")
    st.info(f"The recommended dress for you is: **{pred_label.upper()}**")

    st.subheader("🎨 Suggested Color Palette")
    palette_key = skin_tone if skin_tone in PALETTES else "Medium"
    suggested_colors = PALETTES[palette_key]
    color_html = ""
    for name, hex_code in suggested_colors:
        color_html += f"""
            <div style="display: flex; align-items: center; margin-bottom: 10px;">
                <div style="width: 50px; height: 50px; background-color: {hex_code}; border-radius: 5px; margin-right: 15px; border: 1px solid #ddd;"></div>
                <p style="margin: 0;">{name} ({hex_code})</p>
            </div>
        """
    st.markdown(color_html, unsafe_allow_html=True)

    st.subheader("👕 Try on a shirt in these colors!")
    images_to_display = {}
    pred_label_lower = pred_label.lower() 

    if "t-shirt" in pred_label_lower:
        images_to_display = T_SHIRT_IMAGES
    elif "shirt" in pred_label_lower:
        images_to_display = SHIRT_IMAGES
    else:
        st.warning("No T-shirt or Shirt recommendation was given.")
    
    if images_to_display:
        selected_color = st.selectbox("Select a color to see a matching shirt:", options=list(images_to_display.keys()))
        if selected_color:
            if selected_color in images_to_display and images_to_display[selected_color]:
                image_paths = images_to_display[selected_color]
                cols = st.columns(len(image_paths)) 
                for i, image_path in enumerate(image_paths):
                    with cols[i]:
                        st.image(image_path, caption=f"A {selected_color} {pred_label}", width=300)
            else:
                st.warning("Sorry, no images found for that color and clothing type.")
