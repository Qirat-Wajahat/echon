"""Train ECHON's facial-expression classifier (frontend/js/face-model.json).

Input: from extract_face_features.py, the facial movements MediaPipe reports and
the shape of the brows, eyes, nose, lips and jaw in the face's own frame.
Output: a one-hidden-layer network small enough to run in the browser on every
camera frame, so no picture ever has to leave the user's device.

Trained on RAF-DB (real-world photos, labelled by ~40 people each) plus FER2013.
"Surprise" is learned as its own class, so that wide eyes are not mistaken for
fear; its share is then counted as neutral, as the text model does with surprise.
Early stopping uses a slice of the training photos; the RAF-DB and FER2013 test
photos are only used for the final numbers.

    python ml/scripts/train_face_model.py
"""

import argparse
import glob
import json
import os
from datetime import date

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, recall_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FEATURES = os.path.join(ROOT, "ml", "data", "external", "face_feat")
MODEL = os.path.join(ROOT, "frontend", "js", "face-model.json")
REPORT = os.path.join(ROOT, "ml", "reports", "face_model.json")
LABELS = ["angry", "disgust", "fearful", "happy", "neutral", "sad"]
CLASSES = LABELS + ["surprise"]
RAF = {1: "surprise", 2: "fearful", 3: "disgust", 4: "happy", 5: "sad", 6: "angry", 7: "neutral"}
FER = {0: "angry", 1: "disgust", 2: "fearful", 3: "happy", 4: "sad", 5: "surprise", 6: "neutral"}


def load(dataset, split):
    shapes, points, labels, names, total = [], [], [], None, 0
    for path in sorted(glob.glob(os.path.join(FEATURES, f"{dataset}_{split}_*.npz"))):
        with np.load(path) as data:
            shapes.append(data["shapes"])
            points.append(np.float32(data["points"]))
            labels.append(data["label"])
            names, total = [str(n) for n in data["names"]], total + int(data["total"])
    mapping = RAF if dataset == "raf_db" else FER
    y = np.array([CLASSES.index(mapping[int(v)]) for v in np.concatenate(labels)])
    return np.concatenate(shapes), np.concatenate(points), y, names, total


def point_pairs(points):
    """For each face point, its mirror twin, found from the average face."""
    mean = points.mean(axis=0).reshape(-1, 3)
    distance = np.linalg.norm(mean[:, None] - mean[None] * [-1, 1, 1], axis=2)
    pairs = distance.argmin(axis=1)
    assert (pairs[pairs] == np.arange(len(pairs))).all() and distance.min(axis=1).max() < 0.05
    return pairs


def mirrored(shapes, points, names, pairs):
    """The same expression in a mirror: left and right swapped."""
    swap = [names.index(n.replace("Left", "#").replace("Right", "Left").replace("#", "Right")) for n in names]
    flipped = points.reshape(len(points), -1, 3)[:, pairs] * np.float32([-1, 1, 1])
    return np.concatenate([shapes[:, swap], flipped.reshape(len(points), -1)], axis=1)


def merge(probabilities):
    out = probabilities[:, :6].copy()
    out[:, LABELS.index("neutral")] += probabilities[:, 6]
    return out


def measure(probabilities, y):
    truth = np.where(y == 6, LABELS.index("neutral"), y)
    guess = merge(probabilities).argmax(axis=1)
    return {"photos": len(y), "accuracy": round(float((guess == truth).mean()), 4),
            "balanced_accuracy": round(recall_score(truth, guess, average="macro"), 4),
            "macro_f1": round(f1_score(truth, guess, average="macro"), 4),
            "recall": dict(zip(LABELS, np.round(recall_score(truth, guess, average=None), 3).tolist())),
            "confusion": confusion_matrix(truth, guess).tolist()}


def train(x, y, w, val, hidden, decay, seed, epochs=24):
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], hidden), torch.nn.ReLU(), torch.nn.Dropout(0.25),
                              torch.nn.Linear(hidden, len(CLASSES)))
    optimiser = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, epochs)
    x, y, w = torch.tensor(x), torch.tensor(y), torch.tensor(w, dtype=torch.float32)
    vx, vy = torch.tensor(val[0]), val[1]
    best, state = -1.0, None
    for _ in range(epochs):
        net.train()
        for rows in torch.randperm(len(x)).split(512):
            loss = torch.nn.functional.cross_entropy(net(x[rows]), y[rows], reduction="none", label_smoothing=0.05)
            optimiser.zero_grad()
            (loss * w[rows]).mean().backward()
            optimiser.step()
        schedule.step()
        net.eval()
        with torch.no_grad():
            score = f1_score(vy, net(vx).argmax(1).numpy(), average="macro")
        if score > best:
            best, state = score, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    net.eval()
    return net, best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--decay", type=float, default=0.05)
    parser.add_argument("--fer-weight", type=float, default=0.35, help="FER2013's labels are noisier than RAF-DB's")
    args = parser.parse_args()
    torch.set_num_threads(2)
    raf_s, raf_p, raf_y, names, _ = load("raf_db", "train")
    fer_s, fer_p, fer_y, fer_names, _ = load("fer2013", "train")
    assert names == fer_names
    keep = [i for i, name in enumerate(names) if name != "_neutral"]
    names = [names[i] for i in keep]
    raf_s, fer_s, pairs = raf_s[:, keep], fer_s[:, keep], point_pairs(raf_p)
    raf_x = np.concatenate([raf_s, raf_p], axis=1)
    rng = np.random.default_rng(0)
    held = rng.random(len(raf_y)) < 0.12
    s, p = np.concatenate([raf_s[~held], fer_s]), np.concatenate([raf_p[~held], fer_p])
    y = np.concatenate([raf_y[~held], fer_y])
    w = np.concatenate([np.ones((~held).sum()), np.full(len(fer_y), args.fer_weight)])
    counts = np.array([w[y == c].sum() for c in range(len(CLASSES))])
    w = w * (counts.sum() / len(CLASSES) / counts[y]) ** 0.6  # partly balance rare expressions
    x = np.concatenate([np.concatenate([s, p], axis=1), mirrored(s, p, names, pairs)])
    y, w = np.tile(y, 2), np.tile(w, 2)
    mean, scale = x.mean(axis=0), x.std(axis=0) + 1e-3
    z = lambda v: np.float32((v - mean) / scale)  # noqa: E731
    val = (z(raf_x[held]), raf_y[held])
    with np.load(glob.glob(os.path.join(FEATURES, "raf_db_train_*.npz"))[0]) as data:
        point_ids = data["point_ids"].tolist()
    net, best = max((train(z(x), y, w, val, args.hidden, args.decay, seed) for seed in range(args.seeds)), key=lambda r: r[1])

    def logits(v):
        with torch.no_grad():
            return net(torch.tensor(z(v))).numpy()

    def soft(v, t):
        v = v / t
        v = np.exp(v - v.max(axis=1, keepdims=True))
        return v / v.sum(axis=1, keepdims=True)

    val_logits = logits(raf_x[held])
    grid = np.arange(0.5, 3.01, 0.05)
    temperature = float(grid[np.argmin([-np.log(soft(val_logits, t)[np.arange(held.sum()), raf_y[held]] + 1e-9).mean()
                                        for t in grid])])
    report = {"trained": date.today().isoformat(), "hidden": args.hidden, "validation_macro_f1_7": round(best, 4),
              "temperature": temperature, "train_photos": {"raf_db": int((~held).sum()), "fer2013": len(fer_y)}}
    for dataset in ("raf_db", "fer2013"):
        ts, tp, ty, _, total = load(dataset, "test")
        tx = np.concatenate([ts[:, keep], tp], axis=1)
        report[f"{dataset}_test"] = measure(soft(logits(tx), temperature), ty) | {"face_found": round(len(ty) / total, 4)}
    first, second = net[0], net[3]
    layers = [{"weights": np.round(layer.weight.detach().numpy().T, 4).tolist(),
               "bias": np.round(layer.bias.detach().numpy(), 4).tolist()} for layer in (first, second)]
    with open(MODEL, "w", encoding="utf-8") as handle:
        json.dump({"about": "ECHON facial-expression classifier; see ml/scripts/train_face_model.py",
                   "features": names, "points": point_ids, "mean": np.round(mean, 5).tolist(), "scale": np.round(scale, 5).tolist(),
                   "layers": layers, "labels": CLASSES, "merge": {"surprise": "neutral"},
                   "temperature": temperature}, handle)
    with open(REPORT, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps({k: ({i: j for i, j in v.items() if i != "confusion"} if isinstance(v, dict) else v)
                      for k, v in report.items()}, indent=1))


if __name__ == "__main__":
    main()
