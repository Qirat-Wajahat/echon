import pandas as pd
import numpy as np
import joblib
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from audio_features import iter_ravdess_files

df = pd.read_csv("ml/data/features.csv")

if "actor" not in df.columns:
    data_dir = "ml/data/ravdess_data"
    legacy_actor_ids = [actor for actor, _, _ in iter_ravdess_files(data_dir)]
    if len(legacy_actor_ids) != len(df):
        raise ValueError(
            "features.csv has no actor column and its row count does not match "
            "the deterministically ordered RAVDESS files. Re-run extract_features.py."
        )
    print("WARNING: legacy features.csv has no actor column; using deterministic legacy alignment.")
    df["actor"] = legacy_actor_ids

feature_cols = [c for c in df.columns if c not in ["emotion", "actor"]]
X = df[feature_cols].values
y = df["emotion"].values
groups = df["actor"].values

# 6-fold cross-validation, split by ACTOR (so no speaker ever appears in both train and test within a fold)
gkf = GroupKFold(n_splits=6)

all_true = []
all_pred = []
fold_accuracies = []

for fold_num, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups), 1):
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = RandomForestClassifier(n_estimators=300, max_depth=15, random_state=42)
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    fold_acc = accuracy_score(y_test, y_pred)
    fold_accuracies.append(fold_acc)
    print(f"Fold {fold_num}: accuracy = {fold_acc:.3f}  (test actors: {sorted(set(groups[test_idx]))})")

    all_true.extend(y_test)
    all_pred.extend(y_pred)

print(f"\n=== CROSS-VALIDATED RESULTS (across all 24 actors) ===")
print(f"Mean accuracy: {np.mean(fold_accuracies):.3f} (+/- {np.std(fold_accuracies):.3f})")
print(f"Overall weighted F1: {f1_score(all_true, all_pred, average='weighted'):.3f}")
print(f"Overall macro F1: {f1_score(all_true, all_pred, average='macro'):.3f}")

print("\nPer-class report (pooled across all folds):")
print(classification_report(all_true, all_pred))

labels_order = sorted(set(all_true))
cm = confusion_matrix(all_true, all_pred, labels=labels_order)
print("Confusion matrix — Labels:", labels_order)
print(cm)


# Train a final model on ALL the data (no held-out actors) — this is the one we'll actually use in the app
final_scaler = StandardScaler()
X_all_scaled = final_scaler.fit_transform(X)

final_model = RandomForestClassifier(n_estimators=300, max_depth=15, random_state=42)
final_model.fit(X_all_scaled, y)

joblib.dump(final_model, "ml/models/audio_emotion_model.pkl")
joblib.dump(final_scaler, "ml/models/audio_scaler.pkl")
print("\nSaved final_model -> audio_emotion_model.pkl")
print("Saved scaler -> audio_scaler.pkl")