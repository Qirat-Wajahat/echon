import pandas as pd
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from audio_features import FEATURE_NAMES, extract_features

DATA_DIR = "ml/data/urduser"
METADATA_PATH = "ml/data/urduser/metadata_clean.csv"

# Urdu emotion labels -> English labels matching RAVDESS naming
# Only the 6 emotions that exist in BOTH datasets are included.
# "boredom" (بوریت) has no RAVDESS equivalent, so it is intentionally excluded here.
EMOTION_MAP = {
    "غصہ": "angry",
    "خوف": "fearful",
    "ناگواری": "disgust",
    "خوشی": "happy",
    "غیر جانبدار": "neutral",
    "افسردہ": "sad",
    # "بوریت" (boredom) deliberately NOT mapped — excluded from combined model
}

# Urdu emotion label -> folder name on disk
FOLDER_MAP = {
    "غصہ": "Angry", "خوف": "Fear", "ناگواری": "Disgust",
    "خوشی": "Happy", "غیر جانبدار": "Neutral", "افسردہ": "Sad",
    "بوریت": "Boredom",
}

meta = pd.read_csv(METADATA_PATH)

rows = []
labels = []
actor_ids = []
skipped_boredom = 0
file_count = 0
error_count = 0

for _, row in meta.iterrows():
    urdu_emotion = row["emotion"]
    if urdu_emotion not in EMOTION_MAP:
        skipped_boredom += 1
        continue  # skip boredom rows — not part of the combined 6-class model

    folder = FOLDER_MAP[urdu_emotion]
    file_path = os.path.join(DATA_DIR, folder, f"{row['file_name']}.wav")

    if not os.path.exists(file_path):
        print(f"WARNING: file not found: {file_path}")
        error_count += 1
        continue

    try:
        features = extract_features(file_path)
    except Exception as e:
        print(f"WARNING: failed to process {file_path}: {e}")
        error_count += 1
        continue

    rows.append(features)
    labels.append(EMOTION_MAP[urdu_emotion])
    actor_ids.append(f"urdu_actor_{row['actor_id']:02d}")
    file_count += 1

    if file_count % 100 == 0:
        print(f"Processed {file_count} files...")

df = pd.DataFrame(rows, columns=FEATURE_NAMES)
df["emotion"] = labels
df["actor"] = actor_ids
df["language"] = "urdu"
df["dataset"] = "UrduSER"

df.to_csv("ml/data/features_urdu.csv", index=False)

print(f"\nDone! Processed {file_count} files (excluded {skipped_boredom} boredom rows, {error_count} errors).")
print(f"Saved to ml/data/features_urdu.csv")
print(df["emotion"].value_counts())