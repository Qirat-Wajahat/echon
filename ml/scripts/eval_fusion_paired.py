"""Paired voice + text fusion evaluation on UrduSER.

UrduSER provides audio, a reference transcript, and one emotion label per
clip, so it is the project's only paired multimodal data. For every clip:
  audio  - probabilities from a speaker-independent fold model (the clip's
           speaker was held out; trained on RAVDESS + the other UrduSER speakers)
  text   - text_emotion.classify_text on the reference transcript (an upper
           bound for text: real use adds Whisper transcription errors)
  fused  - ml.fusion.fuse_predictions at several audio weights

The label describes how the line was acted, so this measures how well each
signal recovers *vocally expressed* emotion in scripted Urdu drama speech.

Run from the project root:
    venv\\Scripts\\python.exe ml\\scripts\\eval_fusion_paired.py
"""

import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from ml import fusion
from ml.text_emotion import classify_text, detect_text_language

URDUSER_LABELS = {
    "غصہ": "angry", "خوف": "fearful", "ناگواری": "disgust",
    "خوشی": "happy", "غیر جانبدار": "neutral", "افسردہ": "sad",
}


def main():
    combined = pd.read_csv(os.path.join(PROJECT_ROOT, "ml", "data", "features_combined.csv"))
    feature_cols = [c for c in combined.columns if c not in ("emotion", "actor", "language", "dataset")]

    meta = pd.read_csv(os.path.join(PROJECT_ROOT, "ml", "data", "urduser", "metadata_clean.csv"))
    meta = meta[meta["emotion"].isin(URDUSER_LABELS)].reset_index(drop=True)
    urdu = combined[combined["language"] == "urdu"].reset_index(drop=True)
    # features_urdu.csv rows were written in metadata order with boredom skipped.
    assert len(meta) == len(urdu)
    assert (meta["emotion"].map(URDUSER_LABELS) == urdu["emotion"]).all()
    expected_actor = "urdu_actor_" + meta["actor_id"].astype(int).map("{:02d}".format)
    assert (expected_actor == urdu["actor"]).all()

    # Speaker-independent audio probabilities for every UrduSER clip.
    X, y, groups = combined[feature_cols].values, combined["emotion"].values, combined["actor"].values
    is_urdu = (combined["language"] == "urdu").values
    audio_probs = np.zeros((len(combined), 6))
    classes = None
    for train_idx, test_idx in GroupKFold(n_splits=6).split(X, y, groups):
        scaler = StandardScaler().fit(X[train_idx])
        model = RandomForestClassifier(n_estimators=300, max_depth=15, random_state=42, n_jobs=-1)
        model.fit(scaler.transform(X[train_idx]), y[train_idx])
        classes = list(model.classes_)
        audio_probs[test_idx] = model.predict_proba(scaler.transform(X[test_idx]))
    audio_probs = audio_probs[is_urdu]

    rows = []
    for index, row in meta.iterrows():
        transcript = str(row["transcript"])
        language = detect_text_language(transcript, "ur")
        text_scores, text_top, _ = classify_text(transcript, language)
        rows.append({
            "label": URDUSER_LABELS[row["emotion"]],
            "audio": dict(zip(classes, audio_probs[index].tolist())),
            "text": text_scores,
        })

    labels = [r["label"] for r in rows]
    results = {"n": len(rows), "by_audio_weight": {}}
    deployed = (fusion.BASE_AUDIO_WEIGHT, fusion.BASE_TEXT_WEIGHT)
    for audio_weight in (0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0):
        fusion.BASE_AUDIO_WEIGHT, fusion.BASE_TEXT_WEIGHT = audio_weight, 1 - audio_weight
        predicted = [fusion.fuse_predictions(r["audio"], r["text"])["final_emotion"] for r in rows]
        results["by_audio_weight"][str(audio_weight)] = {
            "accuracy": round(float(accuracy_score(labels, predicted)), 3),
            "macro_f1": round(float(f1_score(labels, predicted, average="macro")), 3),
        }

    fusion.BASE_AUDIO_WEIGHT, fusion.BASE_TEXT_WEIGHT = deployed

    audio_top = [max(r["audio"], key=r["audio"].get) for r in rows]
    text_top = [max(r["text"], key=r["text"].get) if r["text"] else None for r in rows]
    disagree = [i for i in range(len(rows)) if audio_top[i] != text_top[i]]
    results["disagreement_rate"] = round(len(disagree) / len(rows), 3)
    results["when_disagreeing_audio_correct"] = round(
        float(np.mean([audio_top[i] == labels[i] for i in disagree])), 3)
    results["when_disagreeing_text_correct"] = round(
        float(np.mean([text_top[i] == labels[i] for i in disagree])), 3)
    results["when_text_is_not_neutral_text_accuracy"] = round(float(np.mean(
        [text_top[i] == labels[i] for i in range(len(rows)) if text_top[i] not in (None, "neutral")])), 3)

    # Which model the deployed fusion follows when the two disagree; with
    # balanced confidence neither should dominate (see ml/fusion.py).
    def follows(temperatures):
        saved = (fusion.AUDIO_TEMPERATURE, fusion.TEXT_TEMPERATURE)
        fusion.AUDIO_TEMPERATURE, fusion.TEXT_TEMPERATURE = temperatures
        fused = [fusion.fuse_predictions(rows[i]["audio"], rows[i]["text"])["final_emotion"] for i in disagree]
        everything = [fusion.fuse_predictions(r["audio"], r["text"])["final_emotion"] for r in rows]
        fusion.AUDIO_TEMPERATURE, fusion.TEXT_TEMPERATURE = saved
        return {
            "accuracy": round(float(accuracy_score(labels, everything)), 3),
            "macro_f1": round(float(f1_score(labels, everything, average="macro")), 3),
            "when_disagreeing_follows_text": round(float(np.mean(
                [f == text_top[i] for f, i in zip(fused, disagree)])), 3),
            "when_disagreeing_follows_audio": round(float(np.mean(
                [f == audio_top[i] for f, i in zip(fused, disagree)])), 3),
        }
    results["deployed_weights"] = {"audio": deployed[0], "text": deployed[1]}
    # The previous fusion: a plain weighted average of the raw scores.
    def plain(r):
        audio, text = fusion._distribution(r["audio"]), fusion._distribution(r["text"])
        mixed = {label: deployed[0] * audio[label] + deployed[1] * text[label] for label in fusion.SHARED_LABELS}
        return max(mixed, key=mixed.get)
    previous = [plain(r) for r in rows]
    results["previous_plain_weighted_average"] = {
        "accuracy": round(float(accuracy_score(labels, previous)), 3),
        "macro_f1": round(float(f1_score(labels, previous, average="macro")), 3),
        "when_disagreeing_follows_text": round(float(np.mean([previous[i] == text_top[i] for i in disagree])), 3),
        "when_disagreeing_follows_audio": round(float(np.mean([previous[i] == audio_top[i] for i in disagree])), 3),
    }
    results["deployed_confidence_balanced"] = {
        "temperatures": {"audio": fusion.AUDIO_TEMPERATURE, "text": fusion.TEXT_TEMPERATURE},
        **follows((fusion.AUDIO_TEMPERATURE, fusion.TEXT_TEMPERATURE)),
    }

    out = os.path.join(PROJECT_ROOT, "ml", "reports", "fusion_paired_eval.json")
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
