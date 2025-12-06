import json
from sklearn.preprocessing import LabelEncoder
import pickle

# Load your JSON file
with open(r"C:\Users\bharathwaj\Desktop\Machine Learning\Project\SkinMeasureTest\class_labels.json", "r") as f:
    skin_tone_mapping = json.load(f)

# Reconstruct the list of labels from the dict
# Sort by key to ensure proper label order
labels = [skin_tone_mapping[str(i)] for i in sorted(map(int, skin_tone_mapping.keys()))]

# Fit the LabelEncoder
le_skintone = LabelEncoder()
le_skintone.fit(labels)

# Save it
with open("label_encoder_skintone.pkl", "wb") as f:
    pickle.dump(le_skintone, f)

print("✅ Saved label_encoder_skintone.pkl")
