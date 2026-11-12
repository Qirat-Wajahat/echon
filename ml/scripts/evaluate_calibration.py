"""Evaluate audio probability calibration with speaker-independent CV.

The project has no paired audio/text validation set, so this script does not
claim that multimodal fusion probabilities are calibrated.
"""

import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from fusion import SHARED_LABELS


def expected_calibration_error(probabilities, correct, bins=10):
    edges = np.linspace(0.0, 1.0, bins + 1)
    error = 0.0
    for lower, upper in zip(edges[:-1], edges[1:]):
        mask = (probabilities >= lower) & (probabilities < upper)
        if not np.any(mask):
            continue
        error += np.sum(mask) / len(probabilities) * abs(
            np.mean(correct[mask]) - np.mean(probabilities[mask])
        )
    return float(error)


df = pd.read_csv("ml/data/features_combined.csv")
feature_cols = [c for c in df.columns if c not in ["emotion", "actor", "language", "dataset"]]
X = df[feature_cols].values
y = df["emotion"].values
groups = df["actor"].values
gkf = GroupKFold(n_splits=6)
probabilities = []
truth = []

for train_idx, test_idx in gkf.split(X, y, groups):
    scaler = StandardScaler()
    train_x = scaler.fit_transform(X[train_idx])
    test_x = scaler.transform(X[test_idx])
    model = RandomForestClassifier(n_estimators=300, max_depth=15, random_state=42)
    model.fit(train_x, y[train_idx])
    probabilities.extend(model.predict_proba(test_x))
    truth.extend(y[test_idx])

probabilities = np.asarray(probabilities)
truth = np.asarray(truth)
classes = list(model.classes_)
one_hot = np.zeros_like(probabilities)
for i, label in enumerate(truth):
    one_hot[i, classes.index(label)] = 1.0
multiclass_brier = float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))
top_correct = np.asarray(
    [classes[int(np.argmax(probabilities[i]))] == truth[i] for i in range(len(truth))]
)
top_probabilities = np.max(probabilities, axis=1)

print("Audio calibration evaluation (speaker-independent GroupKFold)")
print(f"labels: {SHARED_LABELS}")
print(f"multiclass Brier score: {multiclass_brier:.4f}")
print(f"top-label ECE: {expected_calibration_error(top_probabilities, top_correct):.4f}")
print("Text and paired fusion calibration: NOT VALIDATED (no paired labeled dataset).")
