"""Does each signal help? Face, voice and words on the same real video clips.

Clips: the Urdu/Hindi video-clip set UMED (four emotions; no licence stated, so
it is used for evaluation only and never for training). Each clip is read the
way the app reads a person: expression from the picture, voice emotion from the
sound, text emotion from Whisper's own transcript.

    python ml/scripts/eval_three_signals.py extract --shard 0/2   # slow, once
    python ml/scripts/eval_three_signals.py evaluate              # seconds

Needs requirements-train.txt. The two halves of the clip set are used for
choosing settings ("choose") and for the reported numbers ("report").
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "ml", "scripts"))
UMED = os.path.join(ROOT, "ml", "data", "external", "umed")
CACHE = os.path.join(UMED, "signals")
LABELS = ("angry", "disgust", "fearful", "happy", "neutral", "sad")
NAMES = {"Anger": "angry", "Happy": "happy", "Neutral": "neutral", "Sad": "sad"}
PER_CLASS = 90
FRAMES_PER_SECOND = 6


def clips():
    table = pd.read_csv(os.path.join(UMED, "subset.csv"))
    return pd.concat([part.sample(min(PER_CLASS, len(part)), random_state=0)
                      for _, part in table.groupby("label")]).sort_values("name").reset_index(drop=True)


def extract(args):
    import av
    from faster_whisper import WhisperModel, decode_audio
    from PIL import Image
    import extract_face_features as face
    from ml.voice_embedding import embed, windows
    shard, shards = map(int, args.shard.split("/"))
    whisper = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=args.threads)
    detector = face.landmarker()
    os.makedirs(CACHE, exist_ok=True)
    for index, row in clips().iloc[shard::shards].iterrows():
        out = os.path.join(CACHE, row["name"] + ".npz")
        path = os.path.join(UMED, "videos", row["name"] + ".mp4")
        if os.path.exists(out) or not os.path.exists(path):
            continue
        shapes, points, seen, next_at = [], [], 0, 0.0
        with av.open(path) as video:
            for frame in video.decode(video=0):
                if (frame.time or 0) < next_at:
                    continue
                next_at = (frame.time or 0) + 1 / FRAMES_PER_SECOND
                seen += 1
                image = frame.to_image()
                image.thumbnail((640, 640), Image.BILINEAR)
                found = face.read(detector, np.array(image.convert("RGB")))
                if found:
                    shapes.append(found[0]), points.append(found[1])
        sound = decode_audio(path, sampling_rate=16000)
        parts = windows(sound)
        segments, _ = whisper.transcribe(sound, language="ur", beam_size=1, vad_filter=True,
                                         condition_on_previous_text=False)
        np.savez_compressed(out, shapes=np.float32(shapes), points=np.float16(points), seen=seen,
                            voice=np.float32([embed(whisper, part) for part in parts]),
                            loudness=np.float32([np.sqrt(np.mean(part ** 2)) for part in parts]),
                            text=" ".join(s.text.strip() for s in segments), label=NAMES[row["label"]],
                            names=np.array(face.NAMES))
        if index % 20 == 0:
            print(args.shard, index, flush=True)
    print("done", args.shard, flush=True)


class BrowserFace:
    """frontend/js/face-model.json, with the arithmetic of frontend/js/face.js."""

    def __init__(self):
        with open(os.path.join(ROOT, "frontend", "js", "face-model.json"), encoding="utf-8") as handle:
            self.model = json.load(handle)

    def frames(self, shapes, points, names):
        model = self.model
        x = shapes[:, [names.index(n) for n in model["features"]]]
        if model.get("points"):
            x = np.concatenate([x, points], axis=1)
        x = (x - np.array(model["mean"])) / np.array(model["scale"])
        for depth, layer in enumerate(model["layers"]):
            x = x @ np.array(layer["weights"]) + np.array(layer["bias"])
            if depth < len(model["layers"]) - 1:
                x = np.maximum(0, x)
        x = np.exp((x - x.max(axis=1, keepdims=True)) / model["temperature"])
        x /= x.sum(axis=1, keepdims=True)
        out = np.zeros((len(x), 6))
        for i, label in enumerate(model["labels"]):
            out[:, LABELS.index(model.get("merge", {}).get(label, label))] += x[:, i]
        return out


def clip_face(frames, floor):
    weight = floor + (1 - frames[:, LABELS.index("neutral")])
    return (frames * weight[:, None]).sum(axis=0) / weight.sum()


def evaluate(args):
    from sklearn.metrics import f1_score
    from ml import fusion
    from ml.text_emotion import classify_text
    from ml.voice_emotion import VoiceEmotionModel
    voice_model, browser = VoiceEmotionModel(), BrowserFace()
    rows = []
    for path in sorted(glob.glob(os.path.join(CACHE, "*.npz"))):
        with np.load(path) as data:
            names = [str(n) for n in data["names"]]
            row = {"label": str(data["label"]), "name": os.path.basename(path), "text": {}, "face": {}}
            probabilities = np.average(voice_model.scores(data["voice"]), axis=0, weights=data["loudness"] + 1e-6)
            row["voice"] = {label: float(probabilities[voice_model.labels.index(label)]) for label in LABELS}
            text = str(data["text"])
            if text.strip():
                row["text"] = classify_text(text, "urdu")[0]
            row["coverage"] = len(data["shapes"]) / max(1, int(data["seen"]))
            if len(data["shapes"]) >= 3:
                row["frames"] = browser.frames(data["shapes"], data["points"], names)
            rows.append(row)
    half = {"choose": rows[0::2], "report": rows[1::2]}
    truth = {k: [r["label"] for r in v] for k, v in half.items()}

    def score(part, guess):
        # Only four emotions are labelled, so the best of those four is taken.
        predicted = [guess(r) for r in half[part]]
        known = [(t, p) for t, p in zip(truth[part], predicted) if p]
        t, p = zip(*known)
        return {"clips": len(t), "accuracy": round(float(np.mean([a == b for a, b in zip(t, p)])), 3),
                "macro_f1": round(f1_score(t, p, average="macro", labels=list(NAMES.values())), 3)}

    top = lambda scores: max(NAMES.values(), key=lambda l: scores.get(l, 0)) if scores else None  # noqa: E731

    def with_face(r, floor=0.35):
        return dict(zip(LABELS, clip_face(r["frames"], floor))) if "frames" in r else {}

    report = {"clips": len(rows), "by_emotion": {l: sum(r["label"] == l for r in rows) for l in NAMES.values()},
              "settings": {"weights": [fusion.BASE_AUDIO_WEIGHT, fusion.BASE_TEXT_WEIGHT, fusion.BASE_FACE_WEIGHT],
                           "temperatures": [fusion.AUDIO_TEMPERATURE, fusion.TEXT_TEMPERATURE, fusion.FACE_TEMPERATURE]}}

    def fused(r, use):
        result = fusion.fuse_predictions(r["voice"] if "voice" in use else {}, r["text"] if "text" in use else {},
                                         1.0, with_face(r) if "face" in use else None, r["coverage"])
        return top(result["fused_emotions"]) if result["final_emotion"] else None

    for use in (("text",), ("voice",), ("face",), ("voice", "text"), ("face", "text"), ("voice", "text", "face")):
        report["+".join(use)] = {part: score(part, lambda r: fused(r, use)) for part in half}
    report["face_averaging_floor"] = {str(f): score("choose", lambda r: top(with_face(r, f))) for f in (0.0, 0.1, 0.35, 1.0, 100.0)}
    deployed = fusion.BASE_FACE_WEIGHT
    report["face_weight_choice"] = {}
    for weight in (0.0, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8):
        fusion.BASE_FACE_WEIGHT = weight
        report["face_weight_choice"][str(weight)] = score("choose", lambda r: fused(r, ("voice", "text", "face")))
    fusion.BASE_FACE_WEIGHT = deployed
    print(json.dumps(report, indent=1))
    with open(os.path.join(ROOT, "ml", "reports", "three_signals_eval.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["extract", "evaluate"])
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--threads", type=int, default=3)
    options = parser.parse_args()
    {"extract": extract, "evaluate": evaluate}[options.command](options)
