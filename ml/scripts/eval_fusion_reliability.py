"""Does fusion handle weak or uncertain evidence well? Evidence for fusion fixes.

Paired UrduSER data (3,000 acted clips): speaker-independent audio
probabilities (same Random Forest configuration as the deployed model, the
clip's speaker held out; the deployed model and its files are not touched)
and text analysis of the reference transcript.

Measures
  1. Current fusion (0.6 audio x reliability / 0.4 text) vs variants that use
     reliability information ECHON already computes:
       text_gated    text weight scaled by min(1, text strength) - text below
                     its own model threshold counts proportionally less
       both_gated    also audio weight scaled by min(1, audio top prob / 0.4)
     These are candidates, reported side by side; none is adopted unless it is
     at least as good as the current fusion.
  2. Accuracy of the fused label by fused margin (top minus second) and by
     whether either modality cleared its gate, to see when a label is no
     better than chance and should be shown as "unclear".

    venv\\Scripts\\python.exe ml\\scripts\\eval_fusion_reliability.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from ml.fusion import SHARED_LABELS  # noqa: E402
from ml.text_emotion import analyze_text  # noqa: E402

URDUSER_LABELS = {"غصہ": "angry", "خوف": "fearful", "ناگواری": "disgust",
                  "خوشی": "happy", "غیر جانبدار": "neutral", "افسردہ": "sad"}
AUDIO_GATE = 0.40  # ml/disagreement.py, measured
TEXT_GATE = 1.0    # text model's own threshold


def fuse(audio, text, wa, wt):
    total = wa + wt
    fused = {k: (wa * audio.get(k, 0) + wt * text.get(k, 0)) / total for k in SHARED_LABELS}
    ranked = sorted(fused.values(), reverse=True)
    return max(fused, key=fused.get), ranked[0] - ranked[1], ranked[0]


def main():
    combined = pd.read_csv(PROJECT_ROOT / "ml" / "data" / "features_combined.csv")
    cols = [c for c in combined.columns if c not in ("emotion", "actor", "language", "dataset")]
    meta = pd.read_csv(PROJECT_ROOT / "ml" / "data" / "urduser" / "metadata_clean.csv")
    meta = meta[meta["emotion"].isin(URDUSER_LABELS)].reset_index(drop=True)

    X, y, groups = combined[cols].values, combined["emotion"].values, combined["actor"].values
    probs = np.zeros((len(combined), 6))
    for train_idx, test_idx in GroupKFold(n_splits=6).split(X, y, groups):
        scaler = StandardScaler().fit(X[train_idx])
        model = RandomForestClassifier(n_estimators=300, max_depth=15, random_state=42, n_jobs=-1)
        model.fit(scaler.transform(X[train_idx]), y[train_idx])
        classes = list(model.classes_)
        probs[test_idx] = model.predict_proba(scaler.transform(X[test_idx]))
    probs = probs[(combined["language"] == "urdu").values]

    rows = []
    for i, row in meta.iterrows():
        audio = dict(zip(classes, probs[i].tolist()))
        text = analyze_text(str(row["transcript"]), whisper_language="ur")
        t = {k: text["emotions"].get(k, 0.0) for k in SHARED_LABELS}
        strength = text["strength"] or 0.0
        audio_conf = max(audio.values())
        label = URDUSER_LABELS[row["emotion"]]
        variants = {
            "current": fuse(audio, t, 0.6, 0.4),
            "text_gated": fuse(audio, t, 0.6, 0.4 * min(1.0, strength)),
            "both_gated": fuse(audio, t, 0.6 * min(1.0, audio_conf / AUDIO_GATE), 0.4 * min(1.0, strength)),
            "audio_only": fuse(audio, t, 1.0, 0.0),
        }
        record = {"label": label, "audio_gate": audio_conf >= AUDIO_GATE, "text_gate": strength >= TEXT_GATE}
        for name, (top, margin, top_score) in variants.items():
            record[name] = top
            record[f"{name}_margin"] = margin
        rows.append(record)
        if i % 500 == 0:
            print(f"  {i}/{len(meta)}", flush=True)

    df = pd.DataFrame(rows)
    report = {"n": len(df), "variants": {}}
    for name in ("current", "text_gated", "both_gated", "audio_only"):
        report["variants"][name] = {
            "accuracy": round(float(accuracy_score(df["label"], df[name])), 3),
            "macro_f1": round(float(f1_score(df["label"], df[name], average="macro")), 3),
        }
    bins = [0, 0.02, 0.05, 0.10, 0.20, 1.01]
    df["margin_bin"] = pd.cut(df["current_margin"], bins, right=False)
    report["current_accuracy_by_fused_margin"] = {
        str(b): {"share": round(float(len(g) / len(df)), 3),
                 "accuracy": round(float((g["current"] == g["label"]).mean()), 3) if len(g) else None}
        for b, g in df.groupby("margin_bin", observed=False)}
    report["current_accuracy_by_gates"] = {
        f"audio_gate={a}, text_gate={t}": {
            "share": round(float(len(g) / len(df)), 3),
            "accuracy": round(float((g["current"] == g["label"]).mean()), 3)}
        for (a, t), g in df.groupby(["audio_gate", "text_gate"])}
    report["chance_accuracy"] = round(1 / 6, 3)
    out = PROJECT_ROOT / "ml" / "reports" / "fusion_reliability_eval.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
