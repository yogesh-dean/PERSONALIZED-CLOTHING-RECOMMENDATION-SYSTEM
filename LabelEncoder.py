import pandas as pd
from sklearn.preprocessing import LabelEncoder
import pickle

# Load the dataset
df = pd.read_csv(r"C:\Users\bharathwaj\Desktop\Machine Learning\Project\SkinMeasureTest\augmented_realistic_cloth_balanced.csv")

# Create the label encoder for dress recommendation
le_dress = LabelEncoder()
le_dress.fit(df['recommend_dress'])

# Save the encoder
with open("label_encoder_dress.pkl", "wb") as f:
    pickle.dump(le_dress, f)

print("✅ Saved label_encoder_dress.pkl")
