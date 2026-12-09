"""Evaluate text language identification and text emotion per language.

Datasets
  author set  ml/data/eval/text_eval.csv - small hand-written set covering
              supported English, Urdu-script, Roman Urdu, and code-switched
              text plus Devanagari ("hindi") rows that must be detected as
              unsupported. This is a regression check, not a benchmark.
  UrduSER     transcripts from ml/data/urduser/metadata_clean.csv (boredom
              excluded). Labels describe how the line was *acted*, so many
              lines carry little emotion in the words alone; treat this as a
              hard, noisy text benchmark.

Decision rules compared
  max_norm    the original rule: max raw sigmoid per shared emotion, renormalized
  threshold   each label's score divided by the model's tuned per-label
              threshold (thresholds.json, as the model card recommends), then
              max per shared emotion
  deployed    text_emotion.classify_text end to end: supported-language check,
              Urdu normalization, then the threshold rule

Run from the project root:
    venv\\Scripts\\python.exe ml\\scripts\\eval_text_emotion.py
"""

import argparse
import json
import os
import sys

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from ml import text_emotion
from ml.urdu_text import normalize_urdu

LABELS = list(text_emotion.SHARED_EMOTIONS)
RULES = ("max_norm", "threshold", "threshold_normalized", "deployed")
# Hindi (Devanagari) rows must be detected as unsupported, never as Urdu.
UNSUPPORTED_LEGACY_LABELS = {"hindi"}
URDUSER_LABELS = {
    "غصہ": "angry", "خوف": "fearful", "ناگواری": "disgust",
    "خوشی": "happy", "غیر جانبدار": "neutral", "افسردہ": "sad",
}


def raw_scores(texts):
    if len(texts) == 0:
        return []
    outputs = text_emotion.text_classifier(list(texts), batch_size=32, truncation=True)
    return [{item["label"]: float(item["score"]) for item in output} for output in outputs]


def decide(scores, rule):
    thresholds = text_emotion.LABEL_THRESHOLDS
    grouped = {label: 0.0 for label in LABELS}
    for label, score in scores.items():
        target = text_emotion.EKMAN_MAPPING.get(label)
        if target is None:
            continue
        value = score / thresholds.get(label, 0.5) if rule == "threshold" else score
        grouped[target] = max(grouped[target], value)
    return max(grouped, key=grouped.get)


def summarize(frame, prediction_column):
    return {
        "n": int(len(frame)),
        "accuracy": round(float(accuracy_score(frame["emotion"], frame[prediction_column])), 3),
        "macro_f1": round(float(f1_score(frame["emotion"], frame[prediction_column],
                                          labels=LABELS, average="macro", zero_division=0)), 3),
        "predicted_distribution": frame[prediction_column].value_counts().to_dict(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--urduser-limit", type=int, default=0, help="0 = all rows")
    parser.add_argument("--out", default=os.path.join(PROJECT_ROOT, "ml", "reports", "text_eval.json"))
    parser.add_argument("--label", default="baseline", help="name stored with the results")
    parser.add_argument("--eval-csv", default=os.path.join(PROJECT_ROOT, "ml", "data", "eval", "text_eval.csv"))
    parser.add_argument("--skip-urduser", action="store_true")
    args = parser.parse_args()

    author = pd.read_csv(args.eval_csv)
    author["note"] = author["note"].fillna("")
    author["expected_language"] = author["language"].replace(
        {label: "unsupported" for label in UNSUPPORTED_LEGACY_LABELS})

    # ---- Language identification on every author row ----
    author["detected"] = [text_emotion.detect_text_language(t) for t in author["text"]]
    lid = {}
    for language, part in author.groupby("expected_language"):
        lid[language] = {
            "n": int(len(part)),
            "accuracy": round(float((part["detected"] == language).mean()), 3),
            "detected_as": part["detected"].value_counts().to_dict(),
        }
    lid_errors = author[author["detected"] != author["expected_language"]][
        ["text", "language", "expected_language", "detected"]]

    # ---- Emotion only where both the expected and detected languages are supported ----
    emotion_rows = author[
        author["expected_language"].isin(text_emotion.TEXT_LANGUAGES)
        & author["detected"].isin(text_emotion.TEXT_LANGUAGES)
        & (~author["note"].str.startswith("lid_edge"))
    ].copy()
    scores = raw_scores(emotion_rows["text"])
    for rule in ("max_norm", "threshold"):
        emotion_rows[rule] = [decide(s, rule) for s in scores]
    urdu_mask = emotion_rows["language"] == "urdu"
    normalized_scores = raw_scores(emotion_rows.loc[urdu_mask, "text"].map(normalize_urdu))
    emotion_rows["threshold_normalized"] = emotion_rows["threshold"]
    emotion_rows.loc[urdu_mask, "threshold_normalized"] = [decide(s, "threshold") for s in normalized_scores]

    emotion_rows["deployed"] = [
        text_emotion.classify_text(text, language)[1]
        for text, language in zip(emotion_rows["text"], emotion_rows["detected"])
    ]
    author_results = {}
    for language, part in emotion_rows.groupby("expected_language"):
        author_results[language] = {rule: summarize(part, rule) for rule in RULES}

    report = {
        "label": args.label,
        "eval_csv": os.path.relpath(args.eval_csv, PROJECT_ROOT),
        "language_identification": lid,
        "language_identification_errors": lid_errors.to_dict("records"),
        "author_set_emotion": author_results,
    }

    print("\nLanguage identification accuracy:")
    for language, row in lid.items():
        print(f"  {language:14s} n={row['n']:3d}  acc={row['accuracy']:.2f}  as={row['detected_as']}")
    print("\nEmotion macro-F1 / accuracy by rule: " + ", ".join(RULES))
    for language, rules in author_results.items():
        print(f"  {language:14s} n={rules['deployed']['n']:4d}  F1 "
              + " / ".join(f"{rules[r]['macro_f1']:.2f}" for r in RULES)
              + "   acc " + " / ".join(f"{rules[r]['accuracy']:.2f}" for r in RULES))

    if not args.skip_urduser:
        report["urduser_emotion"] = evaluate_urduser(args.urduser_limit)
        rules = report["urduser_emotion"]
        print(f"  {'urduser':14s} n={rules['deployed']['n']:4d}  F1 "
              + " / ".join(f"{rules[r]['macro_f1']:.2f}" for r in RULES)
              + "   acc " + " / ".join(f"{rules[r]['accuracy']:.2f}" for r in RULES))
        print(f"  UrduSER deployed predictions: {rules['deployed']['predicted_distribution']}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)


def evaluate_urduser(limit):
    meta = pd.read_csv(os.path.join(PROJECT_ROOT, "ml", "data", "urduser", "metadata_clean.csv"))
    meta = meta[meta["emotion"].isin(URDUSER_LABELS)].dropna(subset=["transcript"]).copy()
    meta["emotion"] = meta["emotion"].map(URDUSER_LABELS)
    if limit:
        meta = meta.groupby("emotion", group_keys=False).head(limit // 6)
    meta["detected"] = [text_emotion.detect_text_language(t, "ur") for t in meta["transcript"]]
    raw_urduser = raw_scores(meta["transcript"])
    normalized_urduser = raw_scores(meta["transcript"].map(normalize_urdu))
    meta["max_norm"] = [decide(s, "max_norm") for s in raw_urduser]
    meta["threshold"] = [decide(s, "threshold") for s in raw_urduser]
    meta["threshold_normalized"] = [decide(s, "threshold") for s in normalized_urduser]
    meta["deployed"] = [text_emotion.classify_text(t, l)[1] for t, l in zip(meta["transcript"], meta["detected"])]
    results = {rule: summarize(meta, rule) for rule in RULES}
    results["language_detected_as"] = meta["detected"].value_counts().to_dict()
    results["confusion_deployed"] = {
        "labels": LABELS,
        "matrix": confusion_matrix(meta["emotion"], meta["deployed"], labels=LABELS).tolist(),
    }
    return results


if __name__ == "__main__":
    main()
