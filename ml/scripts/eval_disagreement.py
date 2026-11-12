"""How often voice/text disagreement would be raised, and how often it is right.

Paired UrduSER data (3,000 acted clips): speaker-independent audio
probabilities (the clip's speaker held out, same Random Forest configuration
as the deployed model; the deployed model and its files are not touched),
and text analysis of the reference transcript. The acted label is how the
line was *voiced*, so when ECHON says "your voice sounds X", that remark is
correct if X matches the acted label.

Compared
  naive    fusion's conflict_type alone: any top-label difference is raised
  layer    ml.disagreement.interpret_disagreement (valence-aware, reliability-
           gated). Audio quality flags are not available for feature rows, so
           clips are treated as clean: this measures the confidence and
           meaningfulness gates only.

Run from the project root:
    venv\\Scripts\\python.exe ml\\scripts\\eval_disagreement.py
"""

import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from ml.disagreement import VALENCE, interpret_disagreement
from ml.fusion import fuse_predictions
from ml.text_emotion import analyze_text

URDUSER_LABELS = {
    "غصہ": "angry", "خوف": "fearful", "ناگواری": "disgust",
    "خوشی": "happy", "غیر جانبدار": "neutral", "افسردہ": "sad",
}
CLEAN = {"reliability": 1.0, "quality_flags": []}


def main():
    combined = pd.read_csv(os.path.join(PROJECT_ROOT, "ml", "data", "features_combined.csv"))
    cols = [c for c in combined.columns if c not in ("emotion", "actor", "language", "dataset")]
    meta = pd.read_csv(os.path.join(PROJECT_ROOT, "ml", "data", "urduser", "metadata_clean.csv"))
    meta = meta[meta["emotion"].isin(URDUSER_LABELS)].reset_index(drop=True)
    assert len(meta) == (combined["language"] == "urdu").sum()

    X, y, groups = combined[cols].values, combined["emotion"].values, combined["actor"].values
    probs = np.zeros((len(combined), 6))
    classes = None
    for train_idx, test_idx in GroupKFold(n_splits=6).split(X, y, groups):
        scaler = StandardScaler().fit(X[train_idx])
        model = RandomForestClassifier(n_estimators=300, max_depth=15, random_state=42, n_jobs=-1)
        model.fit(scaler.transform(X[train_idx]), y[train_idx])
        classes = list(model.classes_)
        probs[test_idx] = model.predict_proba(scaler.transform(X[test_idx]))
    probs = probs[(combined["language"] == "urdu").values]

    rows = []
    for index, row in meta.iterrows():
        label = URDUSER_LABELS[row["emotion"]]
        audio = dict(zip(classes, probs[index].tolist()))
        text = analyze_text(str(row["transcript"]), whisper_language="ur")
        fusion = fuse_predictions(audio, text["emotions"])
        interp = interpret_disagreement(fusion, audio, text["top_emotion"], text["strength"], CLEAN)
        rows.append({
            "label": label,
            "audio_top": interp["audio_emotion"],
            "text_top": text["top_emotion"],
            "naive_raise": fusion["conflict_type"] == "voice_text_disagreement",
            "layer_raise": interp["should_mention"],
            "meaningful": interp["meaningful"],
            "suppressed": interp["suppressed_reason"],
            "type": interp["disagreement_type"],
        })
        if index % 500 == 0:
            print(f"  {index}/{len(meta)}", flush=True)

    df = pd.DataFrame(rows)
    df["voice_right"] = df["audio_top"] == df["label"]
    df["voice_valence_right"] = df["audio_top"].map(VALENCE) == df["label"].map(VALENCE)

    def summary(mask):
        part = df[mask]
        return {
            "raised": int(mask.sum()),
            "raised_rate": round(float(mask.mean()), 3),
            "voice_label_correct_when_raised": round(float(part["voice_right"].mean()), 3) if len(part) else None,
            "voice_valence_correct_when_raised": round(float(part["voice_valence_right"].mean()), 3) if len(part) else None,
        }

    # A raise is warranted when the voice really did carry a different-valence
    # emotion than the words (acted label valence != text valence).
    warranted = df["label"].map(VALENCE) != df["text_top"].map(VALENCE)
    report = {
        "n": len(df),
        "naive": summary(df["naive_raise"]),
        "layer": summary(df["layer_raise"]),
        "layer_suppressed_reasons": df.loc[df["meaningful"] & ~df["layer_raise"], "suppressed"].value_counts().to_dict(),
        "layer_types_raised": df.loc[df["layer_raise"], "type"].value_counts().to_dict(),
        "warranted_rate": round(float(warranted.mean()), 3),
        "layer_recall_of_warranted": round(float((df["layer_raise"] & warranted).sum() / max(1, warranted.sum())), 3),
        "naive_recall_of_warranted": round(float((df["naive_raise"] & warranted).sum() / max(1, warranted.sum())), 3),
    }
    out = os.path.join(PROJECT_ROOT, "ml", "reports", "disagreement_eval.json")
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
