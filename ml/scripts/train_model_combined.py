import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

df = pd.read_csv("ml/data/features_combined.csv")

feature_cols = [c for c in df.columns if c not in ["emotion", "actor", "language", "dataset"]]
X = df[feature_cols].values
y = df["emotion"].values
groups = df["actor"].values  # speaker-independent split works across BOTH languages since actor IDs are unique per dataset

gkf = GroupKFold(n_splits=6)

all_true, all_pred, all_lang = [], [], []
fold_accuracies = []

for fold_num, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups), 1):
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    lang_test = df["language"].values[test_idx]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = RandomForestClassifier(n_estimators=300, max_depth=15, random_state=42)
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    fold_acc = accuracy_score(y_test, y_pred)
    fold_accuracies.append(fold_acc)
    print(f"Fold {fold_num}: accuracy = {fold_acc:.3f}")

    all_true.extend(y_test)
    all_pred.extend(y_pred)
    all_lang.extend(lang_test)

print(f"\n=== OVERALL CROSS-VALIDATED RESULTS ===")
print(f"Mean accuracy: {np.mean(fold_accuracies):.3f} (+/- {np.std(fold_accuracies):.3f})")
print(f"Weighted F1: {f1_score(all_true, all_pred, average='weighted'):.3f}")
print(f"Macro F1: {f1_score(all_true, all_pred, average='macro'):.3f}")
print("\nFull classification report:")
print(classification_report(all_true, all_pred))

# --- Critical: per-language breakdown ---
all_true = np.array(all_true)
all_pred = np.array(all_pred)
all_lang = np.array(all_lang)

for lang in ["english", "urdu"]:
    mask = all_lang == lang
    print(f"\n=== {lang.upper()} ONLY (n={mask.sum()}) ===")
    print(f"Accuracy: {accuracy_score(all_true[mask], all_pred[mask]):.3f}")
    print(f"Macro F1: {f1_score(all_true[mask], all_pred[mask], average='macro'):.3f}")
    print(classification_report(all_true[mask], all_pred[mask]))

# Train final model on everything, save SEPARATELY — does not touch your existing baseline
final_scaler = StandardScaler()
X_all_scaled = final_scaler.fit_transform(X)
final_model = RandomForestClassifier(n_estimators=300, max_depth=15, random_state=42)
final_model.fit(X_all_scaled, y)

joblib.dump(final_model, "ml/models/audio_emotion_model_v2_combined.pkl")
joblib.dump(final_scaler, "ml/models/audio_scaler_v2_combined.pkl")
print("\nSaved Model B -> ml/models/audio_emotion_model_v2_combined.pkl")
print("(Your original audio_emotion_model.pkl is untouched)")
