from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import json
import os

# ============================
#  PATHS & CONFIG
# ============================
DATASET_DIR = r"C:\Users\bharathwaj\Desktop\Machine Learning\Project\Datasets\data_skintone"
LABELS_JSON_PATH = r"C:\Users\bharathwaj\Desktop\Machine Learning\Project\SkinMeasureTest\class_labels.json"
MODEL_SAVE_PATH = r"C:\Users\bharathwaj\Desktop\Machine Learning\Project\SkinMeasureTest\skin_tone_model.h5"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10

# ============================
#  DATA PREPARATION
# ============================
datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    validation_split=0.2,  # 20% for validation
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True
)

# Training set
train_data = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training"
)

# Validation set
val_data = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation"
)

# Save label mapping (index → class name)
labels = {v: k for k, v in train_data.class_indices.items()}
with open(LABELS_JSON_PATH, "w") as f:
    json.dump(labels, f)

print(f"✅ Saved class labels to {LABELS_JSON_PATH}")

# ============================
#  MODEL CREATION
# ============================
base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)
)
base_model.trainable = False  # Freeze base model for transfer learning

model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    Dropout(0.3),
    Dense(len(train_data.class_indices), activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# ============================
#  TRAINING
# ============================
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS
)

# ============================
#  SAVE MODEL
# ============================
model.save(MODEL_SAVE_PATH)
print(f"✅ Model saved to {MODEL_SAVE_PATH}")
