import pandas as pd

ravdess = pd.read_csv("ml/data/features.csv")
urdu = pd.read_csv("ml/data/features_urdu.csv")

# RAVDESS's original extract_features.py didn't save actor/language/dataset columns,
# so we need to add them here to match urdu's structure before combining.
# Re-derive RAVDESS actor IDs the same way train_model.py does.
import os
actor_ids = []
DATA_DIR = "ml/data/ravdess_data"
for actor_folder in sorted(os.listdir(DATA_DIR)):
    actor_path = os.path.join(DATA_DIR, actor_folder)
    if not os.path.isdir(actor_path):
        continue
    for filename in sorted(os.listdir(actor_path)):
        if filename.endswith(".wav"):
            actor_ids.append(f"ravdess_{actor_folder}")

ravdess["actor"] = actor_ids
ravdess["language"] = "english"
ravdess["dataset"] = "RAVDESS"

# Keep ONLY the 6 emotions that exist in both datasets for the combined model
SHARED_EMOTIONS = ["angry", "fearful", "disgust", "happy", "neutral", "sad"]
ravdess_shared = ravdess[ravdess["emotion"].isin(SHARED_EMOTIONS)].copy()

print(f"RAVDESS: {len(ravdess)} total rows -> {len(ravdess_shared)} rows after keeping only shared emotions")
print(f"Excluded from RAVDESS: {sorted(set(ravdess['emotion']) - set(SHARED_EMOTIONS))}")
print(f"UrduSER: {len(urdu)} rows (already only shared emotions)")

combined = pd.concat([ravdess_shared, urdu], ignore_index=True)

print(f"\nCombined dataset: {len(combined)} total rows")
print("\nBy language:")
print(combined["language"].value_counts())
print("\nBy emotion (combined):")
print(combined["emotion"].value_counts())
print("\nBy emotion x language:")
print(combined.groupby(["language", "emotion"]).size())

combined.to_csv("ml/data/features_combined.csv", index=False)
print("\nSaved to ml/data/features_combined.csv")