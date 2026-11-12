import pandas as pd

ravdess = pd.read_csv("ml/data/features.csv")
urdu = pd.read_csv("ml/data/features_urdu.csv")

if "actor" not in ravdess.columns:
    raise ValueError(
        "features.csv has no actor column. Re-run extract_features.py before "
        "combining datasets so each feature row carries its source actor."
    )

ravdess["actor"] = "ravdess_" + ravdess["actor"].astype(str)
ravdess["language"] = "english"
ravdess["dataset"] = "RAVDESS"

# Keep ONLY the 6 emotions that exist in both datasets for the combined model
SHARED_EMOTIONS = ["angry", "fearful", "disgust", "happy", "neutral", "sad"]
if set(ravdess["emotion"].unique()) - set(
    ["angry", "calm", "disgust", "fearful", "happy", "neutral", "sad", "surprised"]
):
    raise ValueError("RAVDESS contains an unexpected emotion label.")
if set(urdu["emotion"].unique()) != set(SHARED_EMOTIONS):
    raise ValueError("UrduSER labels do not match the expected shared emotion categories.")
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