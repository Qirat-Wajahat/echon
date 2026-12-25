"""Train ECHON's voice-emotion classifier (ml/models/voice_emotion_head.npz).

A regularised linear classifier on the Whisper-encoder voice embeddings written
by extract_voice_embeddings.py. Every number reported is for speakers the model
never heard: all clips of a speaker are in the same fold. Clean and degraded
copies are both trained on and scored separately. Corpora and emotions get
equal total weight, so 7,442 English CREMA-D clips cannot drown out Urdu.

    python ml/scripts/train_voice_model.py --search     # compare settings
    python ml/scripts/train_voice_model.py              # cross-validate, fit, save
"""

import argparse
import glob
import json
import os
import sys
import time
from datetime import date

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from ml.voice_emotion import LABELS, MODEL_PATH  # noqa: E402

EMBEDDINGS = os.path.join(ROOT, "ml", "data", "external", "voice_emb")
REPORT = os.path.join(ROOT, "ml", "reports", "voice_model_v3.json")
OOF = os.path.join(EMBEDDINGS, "out_of_fold.npz")
FOLDS = 5


def load():
    parts = []
    for corpus in ("ravdess", "urduser", "cremad"):
        for path in sorted(glob.glob(os.path.join(EMBEDDINGS, f"{corpus}_[0-9].npz"))):
            with np.load(path) as data:
                parts.append({key: data[key] for key in ("clean", "noisy", "label", "speaker", "name")}
                             | {"corpus": np.full(len(data["label"]), corpus)})
    return {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}


def weights(labels, corpora, urdu_share):
    """Equal weight per (corpus group, emotion); `urdu_share` goes to Urdu."""
    group = np.where(corpora == "urduser", "ur", "en")
    out = np.zeros(len(labels))
    for name, share in (("ur", urdu_share), ("en", 1 - urdu_share)):
        for label in LABELS:
            mask = (group == name) & (labels == label)
            if mask.any():
                out[mask] = share / mask.sum()
    return out * len(labels) / out.sum()


def fit(data, rows, c, urdu_share):
    x = np.concatenate([data["clean"][rows], data["noisy"][rows]])
    y = np.tile(data["label"][rows], 2)
    w = np.tile(weights(data["label"][rows], data["corpus"][rows], urdu_share), 2)
    mean, scale = x.mean(axis=0), x.std(axis=0) + 1e-6
    model = LogisticRegression(C=c, max_iter=400, tol=1e-3).fit((x - mean) / scale, y, sample_weight=w)
    order = [list(model.classes_).index(label) for label in LABELS]
    return mean, scale, model.coef_[order].T.astype(np.float32), model.intercept_[order].astype(np.float32)


def logits(head, x):
    mean, scale, coef, bias = head
    return ((x - mean) / scale) @ coef + bias


def softmax(z, temperature=1.0):
    z = z / temperature
    z = np.exp(z - z.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


def cross_validate(data, c, urdu_share, jobs=2):
    folds = list(GroupKFold(FOLDS).split(data["clean"], groups=data["speaker"]))

    def one(train, test):
        head = fit(data, train, c, urdu_share)
        return test, logits(head, data["clean"][test]), logits(head, data["noisy"][test])

    clean, noisy = np.zeros((len(data["label"]), 6)), np.zeros((len(data["label"]), 6))
    for test, a, b in Parallel(jobs, prefer="threads")(delayed(one)(*fold) for fold in folds):
        clean[test], noisy[test] = a, b
    return clean, noisy


def scores(data, clean, noisy):
    out = {}
    for name in ("urduser", "ravdess", "cremad"):
        mask = data["corpus"] == name
        if mask.any():
            truth = data["label"][mask]
            for kind, z in (("clean", clean), ("noisy", noisy)):
                guess = np.array(LABELS)[z[mask].argmax(axis=1)]
                out[f"{name}_{kind}"] = {"clips": int(mask.sum()), "accuracy": round(float((guess == truth).mean()), 4),
                                         "balanced_accuracy": round(balanced_accuracy_score(truth, guess), 4),
                                         "macro_f1": round(f1_score(truth, guess, average="macro"), 4)}
    return out


def fit_temperature(data, clean, noisy):
    """One temperature for honest confidence, from out-of-fold logits."""
    z, y = np.concatenate([clean, noisy]), np.tile([LABELS.index(label) for label in data["label"]], 2)
    grid = np.arange(0.5, 4.01, 0.05)
    losses = [-np.log(softmax(z, t)[np.arange(len(y)), y] + 1e-9).mean() for t in grid]
    return float(grid[int(np.argmin(losses))])


def calibration_error(probabilities, truth, bins=10):
    top, right = probabilities.max(axis=1), probabilities.argmax(axis=1) == truth
    edges = np.clip((top * bins).astype(int), 0, bins - 1)
    return float(sum(abs(top[edges == b].mean() - right[edges == b].mean()) * (edges == b).mean()
                     for b in range(bins) if (edges == b).any()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--search", action="store_true")
    parser.add_argument("--c", type=float, default=0.001)
    parser.add_argument("--urdu-share", type=float, default=0.5)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    data = load()
    print({name: int((data["corpus"] == name).sum()) for name in np.unique(data["corpus"])}, flush=True)
    if args.search:
        for share in (0.5, 0.65):
            for c in (0.0003, 0.001, 0.003):
                started = time.time()
                result = scores(data, *cross_validate(data, c, share, args.jobs))
                print(f"C={c} urdu={share} {time.time() - started:.0f}s",
                      {k: (v["accuracy"], v["macro_f1"]) for k, v in result.items()}, flush=True)
        return
    clean, noisy = cross_validate(data, args.c, args.urdu_share, args.jobs)
    result = scores(data, clean, noisy)
    temperature = fit_temperature(data, clean, noisy)
    truth = np.array([LABELS.index(label) for label in data["label"]])
    calibration = {"before": round(calibration_error(softmax(clean), truth), 4),
                   "after": round(calibration_error(softmax(clean, temperature), truth), 4)}
    np.savez_compressed(OOF, clean=softmax(clean, temperature), noisy=softmax(noisy, temperature),
                        label=data["label"], corpus=data["corpus"], name=data["name"], speaker=data["speaker"])
    mean, scale, coef, bias = fit(data, np.arange(len(truth)), args.c, args.urdu_share)
    info = {"trained": date.today().isoformat(), "C": args.c, "urdu_share": args.urdu_share,
            "clips": {str(name): int((data["corpus"] == name).sum()) for name in np.unique(data["corpus"])},
            "speakers": int(len(np.unique(data["speaker"]))), "evaluation": f"{FOLDS}-fold, unseen speakers",
            "results": result, "temperature": temperature, "calibration_error": calibration}
    np.savez_compressed(MODEL_PATH, mean=np.float32(mean), scale=np.float32(scale), weights=coef, bias=bias,
                        temperature=temperature, labels=np.array(LABELS), info=json.dumps(info))
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as handle:
        json.dump(info, handle, indent=2)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
