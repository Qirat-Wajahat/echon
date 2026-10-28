import pandas as pd
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from audio_features import FEATURE_NAMES, extract_features

DATA_DIR = "ml/data/ravdess_data"

emotion_map = {
    "01": "neutral", "02": "calm", "03": "happy", "04": "sad",
    "05": "angry", "06": "fearful", "07": "disgust", "08": "surprised"
}

rows = []
labels = []
file_count = 0

for actor_folder in sorted(os.listdir(DATA_DIR)):
    actor_path = os.path.join(DATA_DIR, actor_folder)
    if not os.path.isdir(actor_path):
        continue
    for filename in os.listdir(actor_path):
        if not filename.endswith(".wav"):
            continue
        emotion_code = filename.split("-")[2]
        emotion = emotion_map.get(emotion_code, "unknown")

        file_path = os.path.join(actor_path, filename)
        features = extract_features(file_path)

        rows.append(features)
        labels.append(emotion)
        file_count += 1

        if file_count % 100 == 0:
            print(f"Processed {file_count} files...")

# Build column names
df = pd.DataFrame(rows, columns=FEATURE_NAMES)
df["emotion"] = labels

df.to_csv("ml/data/features.csv", index=False)
print(f"\nDone! Processed {file_count} files total.")
print(f"Saved to features.csv")
print(df["emotion"].value_counts())