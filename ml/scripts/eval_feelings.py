"""How well the text model's fine labels can be named as feelings.

    python ml/scripts/eval_feelings.py score      # once; keeps the scores
    python ml/scripts/eval_feelings.py report

Uses GoEmotions (Reddit comments labelled by people): thresholds are chosen on
the validation split and measured on the test split. A feeling is only offered
when it is right at least half the time a person reads the same comment
(ml/feelings.py). Results go to ml/reports/feelings_eval.json.
"""

import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
DATA = os.path.join(ROOT, "ml", "data", "external", "goemotions")
LABELS = ["admiration", "amusement", "anger", "annoyance", "approval", "caring", "confusion", "curiosity", "desire",
          "disappointment", "disapproval", "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief", "joy",
          "love", "nervousness", "optimism", "pride", "realization", "relief", "remorse", "sadness", "surprise", "neutral"]
TARGET_PRECISION = 0.55
MIN_FOUND = 5


def score():
    import pyarrow.parquet as pq
    from ml.text_emotion import text_classifier
    for split in ("validation", "test"):
        rows = pq.read_table(os.path.join(DATA, f"{split}.parquet")).to_pylist()
        order = sorted(range(len(rows)), key=lambda i: len(rows[i]["text"]))
        scores = np.zeros((len(rows), len(LABELS)), np.float32)
        truth = np.zeros_like(scores, dtype=bool)
        for i, output in zip(order, text_classifier([rows[i]["text"] for i in order], truncation=True, batch_size=64)):
            for entry in output:
                scores[i, LABELS.index(entry["label"])] = entry["score"]
            truth[i, rows[i]["labels"]] = True
        np.savez_compressed(os.path.join(DATA, f"{split}_scores.npz"), scores=scores, truth=truth)
        print(split, len(rows), flush=True)


def measure(scores, truth, threshold):
    said = scores >= threshold
    hits = int((said & truth).sum())
    return {"precision": round(hits / max(1, int(said.sum())), 3), "recall": round(hits / max(1, int(truth.sum())), 3),
            "said": int(said.sum())}


def report():
    from ml.text_emotion import LABEL_THRESHOLDS
    val, test = (np.load(os.path.join(DATA, f"{s}_scores.npz")) for s in ("validation", "test"))
    results = {}
    for i, label in enumerate(LABELS):
        chosen = None
        for threshold in np.arange(LABEL_THRESHOLDS[label], 0.99, 0.02):
            found = measure(val["scores"][:, i], val["truth"][:, i], threshold)
            if found["said"] < MIN_FOUND:
                break
            if found["precision"] >= TARGET_PRECISION:
                chosen = round(float(threshold), 2)
                break
        results[label] = {"examples": int(test["truth"][:, i].sum()), "model_threshold": LABEL_THRESHOLDS[label],
                          "at_model_threshold": measure(test["scores"][:, i], test["truth"][:, i], LABEL_THRESHOLDS[label]),
                          "threshold": chosen,
                          "test": measure(test["scores"][:, i], test["truth"][:, i], chosen) if chosen else None}
        print(label, results[label])
    with open(os.path.join(ROOT, "ml", "reports", "feelings_eval.json"), "w", encoding="utf-8") as handle:
        json.dump({"data": "GoEmotions simplified, thresholds from validation, results on test",
                   "target_precision": TARGET_PRECISION, "labels": results}, handle, indent=1)


if __name__ == "__main__":
    {"score": score, "report": report}[sys.argv[1]]()
