"""Paired voice + text fusion evaluation on UrduSER.

UrduSER provides audio, a reference transcript, and one emotion label per
clip, so it is the project's only paired multimodal data. For every clip:
  audio  - probabilities of the voice model from the fold in which the clip's
           speaker was held out (written by train_voice_model.py)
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
from sklearn.metrics import accuracy_score, f1_score

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from ml import fusion
from ml.text_emotion import classify_text, detect_text_language

URDUSER_LABELS = {
    "غصہ": "angry", "خوف": "fearful", "ناگواری": "disgust",
    "خوشی": "happy", "غیر جانبدار": "neutral", "افسردہ": "sad",
}


def main():
    meta = pd.read_csv(os.path.join(PROJECT_ROOT, "ml", "data", "urduser", "metadata_clean.csv"))
    meta = meta[meta["emotion"].isin(URDUSER_LABELS)].reset_index(drop=True)
    from ml.voice_emotion import LABELS as classes
    with np.load(os.path.join(PROJECT_ROOT, "ml", "data", "external", "voice_emb", "out_of_fold.npz")) as data:
        voice = {(str(n), str(l)): p for n, l, p, c in
                 zip(data["name"], data["label"], data["clean"], data["corpus"]) if c == "urduser"}
    audio_probs = np.array([voice[(f"{row['file_name']}.wav", URDUSER_LABELS[row["emotion"]])]
                            for _, row in meta.iterrows()])

    # Reading 3,000 transcripts takes minutes, so the scores are kept. Delete the
    # file (or pass --fresh) after changing the text model.
    cache = os.path.join(PROJECT_ROOT, "ml", "data", "external", "urduser_text_scores.json")
    if os.path.exists(cache) and "--fresh" not in sys.argv:
        with open(cache, encoding="utf-8") as handle:
            text_scores = json.load(handle)
    else:
        text_scores = []
        for transcript in meta["transcript"].astype(str):
            text_scores.append(classify_text(transcript, detect_text_language(transcript, "ur"))[0])
        with open(cache, "w", encoding="utf-8") as handle:
            json.dump(text_scores, handle)
    rows = [{"label": URDUSER_LABELS[emotion], "speaker": speaker, "text": text,
             "audio": dict(zip(classes, audio.tolist()))}
            for emotion, speaker, text, audio in zip(meta["emotion"], meta["actor_id"], text_scores, audio_probs)]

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

    # Settings are compared on half of the speakers and reported on the others.
    half = {"choose": [r for r in rows if r["speaker"] % 2], "report": [r for r in rows if not r["speaker"] % 2]}

    def score(part, audio_t, text_t, audio_weight):
        saved = (fusion.AUDIO_TEMPERATURE, fusion.TEXT_TEMPERATURE, fusion.BASE_AUDIO_WEIGHT, fusion.BASE_TEXT_WEIGHT)
        fusion.AUDIO_TEMPERATURE, fusion.TEXT_TEMPERATURE = audio_t, text_t
        fusion.BASE_AUDIO_WEIGHT, fusion.BASE_TEXT_WEIGHT = audio_weight, 1 - audio_weight
        guesses = [fusion.fuse_predictions(r["audio"], r["text"])["final_emotion"] for r in half[part]]
        fusion.AUDIO_TEMPERATURE, fusion.TEXT_TEMPERATURE, fusion.BASE_AUDIO_WEIGHT, fusion.BASE_TEXT_WEIGHT = saved
        truth = [r["label"] for r in half[part]]
        return [round(float(accuracy_score(truth, guesses)), 3), round(float(f1_score(truth, guesses, average="macro")), 3)]

    results["temperature_choice"] = {
        f"audio_t={a} text_t={t}": {part: score(part, a, t, deployed[0]) for part in half}
        for a in (0.6, 0.8, 1.0) for t in (1.0, 1.5, 2.0, 3.0)}

    out = os.path.join(PROJECT_ROOT, "ml", "reports", "fusion_paired_eval.json")
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
