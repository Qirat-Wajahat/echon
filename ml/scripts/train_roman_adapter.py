"""Teach the text-emotion model Roman Urdu by cross-script distillation.

The base classifier already understands English and Urdu script. Parallel text
gives the same sentence in both forms, so the frozen base model reads the form
it knows (teacher) and the adapter learns to give the same reading for the Roman
form (student). Labelled Hinglish TV dialogue (EDiReF/MaSaC train split) adds
human emotion labels. The adapter is used for Roman Urdu and mixed text only.

    python ml/scripts/train_roman_adapter.py build      # teacher labels (~5 min)
    python ml/scripts/train_roman_adapter.py train      # adapter training
    python ml/scripts/train_roman_adapter.py evaluate   # before/after

Never trained on: ml/data/eval/*.csv and the EDiReF validation split.
"""

import argparse
import csv
import json
import os
import random
import re
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from ml import roman_adapter  # noqa: E402

NAME = "Horizon-Labs/multilingual-emotions-small"
TEXT = os.path.join(ROOT, "ml", "data", "external", "text")
EDIREF = os.path.join(ROOT, "ml", "data", "external", "edireF")
CACHE = os.path.join(TEXT, "distill.npz")
EDIREF_LABELS = {"joy": ["joy"], "anger": ["anger"], "sadness": ["sadness"], "fear": ["fear"],
                 "disgust": ["disgust"], "contempt": ["annoyance", "disapproval"], "surprise": ["surprise"],
                 "neutral": ["neutral"]}
EDIREF_SHARED = {"joy": "happy", "anger": "angry", "sadness": "sad", "fear": "fearful", "disgust": "disgust",
                 "neutral": "neutral"}


def load_model():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    return AutoTokenizer.from_pretrained(NAME), AutoModelForSequenceClassification.from_pretrained(NAME).eval()


def usable(text, low=3, high=32):
    words = str(text).split()
    return low <= len(words) <= high and not re.search(r"https?:|@\w", str(text))


def pairs():
    """(form the teacher understands, Roman form)"""
    out = []
    with open(os.path.join(TEXT, "en_hinglish.json"), encoding="utf-8") as handle:
        for line in handle:
            try:
                item = json.loads(line)["translation"]
            except ValueError:
                continue
            out.append((item["en"], item["hi_ng"], "en"))
    for item in pd.read_parquet(os.path.join(TEXT, "dog.parquet"), columns=["translation"])["translation"]:
        out.append((item["en"], item["hi_en"], "en"))
    for part in ("rup_a.csv", "rup_b.csv"):
        with open(os.path.join(TEXT, part), encoding="utf-8", errors="ignore") as handle:
            for row in list(csv.reader(handle))[2:-1]:
                if len(row) == 2:
                    out.append((row[0], row[1], "ur"))
    seen, kept = set(), []
    for source, roman, lang in out:
        if usable(source) and usable(roman) and not re.search(r"[\u0600-\u06ff\u0900-\u097f]", roman) and \
                roman.lower() not in seen and roman.lower() != source.lower():
            seen.add(roman.lower())
            kept.append((source, roman, lang))
    return kept


@torch.no_grad()
def predict(tokenizer, model, texts, batch=64):
    order = np.argsort([len(t) for t in texts])
    probs = np.zeros((len(texts), model.config.num_labels), dtype=np.float32)
    for start in range(0, len(texts), batch):
        index = order[start:start + batch]
        inputs = tokenizer([texts[i] for i in index], return_tensors="pt", padding=True, truncation=True, max_length=64)
        probs[index] = torch.sigmoid(model(**inputs).logits).numpy()
    return probs


def build(args):
    torch.set_num_threads(args.threads)
    tokenizer, model = load_model()
    rng = random.Random(3)
    data = pairs()
    english, urdu = [d for d in data if d[2] == "en"], [d for d in data if d[2] == "ur"]
    rng.shuffle(english), rng.shuffle(urdu)
    data = english[: int(args.candidates * 0.65)] + urdu[: int(args.candidates * 0.35)]
    print("pairs available", len(english), len(urdu), "scoring", len(data), flush=True)
    started = time.time()
    probs = predict(tokenizer, model, [d[0] for d in data])
    neutral = list(model.config.id2label.values()).index("neutral")
    emotion = np.delete(probs, neutral, axis=1).max(axis=1)
    # Everyday text is mostly neutral: keep every clearly emotional pair and an
    # equal number of the rest, so rare emotions are actually seen.
    strong = np.where(emotion >= 0.35)[0]
    rest = np.random.default_rng(3).permutation(np.where(emotion < 0.35)[0])[: len(strong)]
    keep = np.concatenate([strong, rest])
    np.savez_compressed(CACHE, roman=np.array([data[i][1] for i in keep]), probs=probs[keep])
    print(f"kept {len(keep)} ({len(strong)} emotional) in {time.time() - started:.0f}s", flush=True)


def ediref(split):
    with open(os.path.join(EDIREF, f"{split}.json"), encoding="utf-8") as handle:
        dialogues = json.load(handle)
    dialogues = dialogues if isinstance(dialogues, list) else list(dialogues.values())
    return [(text, emotion) for d in dialogues for text, emotion in zip(d["utterances"], d["emotions"])
            if len(text.split()) >= 2]


def train(args):
    torch.manual_seed(5)
    torch.set_num_threads(args.threads)
    tokenizer, model = load_model()
    label_index = {label: i for i, label in model.config.id2label.items()}
    cache = np.load(CACHE)
    texts, targets, weights = list(cache["roman"]), [row for row in cache["probs"]], [1.0] * len(cache["roman"])
    by_label = {}
    for text, emotion in ediref("train"):
        by_label.setdefault(emotion, []).append(text)
    rng = random.Random(5)
    for emotion, items in by_label.items():
        rng.shuffle(items)
        for text in items[:550]:
            row = np.zeros(len(label_index), dtype=np.float32)
            for label in EDIREF_LABELS[emotion]:
                row[label_index[label]] = 0.8
            texts.append(text), targets.append(row), weights.append(args.label_weight)
    targets, weights = torch.tensor(np.array(targets)), torch.tensor(weights)

    for parameter in model.parameters():
        parameter.requires_grad = False
    layers = roman_adapter.attach(model)
    for layer in layers:
        layer.enabled = True
    parameters = [p for layer in layers for p in (layer.down.weight, layer.up.weight)]
    for parameter in parameters:
        parameter.requires_grad = True
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=0.01)
    size, order = args.batch, []
    generator = np.random.default_rng(5)
    for _ in range(args.epochs):
        # Batches of similar length waste little padding; their order is random.
        jitter = np.array([len(t) for t in texts]) + generator.uniform(-12, 12, len(texts))
        batches = np.array_split(np.argsort(jitter), len(texts) // size)
        generator.shuffle(batches)
        order += list(batches)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.lr, total_steps=len(order), pct_start=0.1)
    print("examples", len(texts), "steps", len(order), flush=True)
    model.train()
    started, running = time.time(), 0.0
    for step, index in enumerate(order, 1):
        inputs = tokenizer([texts[i] for i in index], return_tensors="pt", padding=True, truncation=True, max_length=64)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            model(**inputs).logits, targets[index], reduction="none").sum(1)
        loss = (loss * weights[index]).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step(), schedule.step(), optimizer.zero_grad()
        running += loss.item()
        if step % 50 == 0:
            print(f"step {step}/{len(order)} loss {running / 50:.3f} {time.time() - started:.0f}s", flush=True)
            running = 0.0
    from safetensors.torch import save_file
    out = args.out or roman_adapter.ADAPTER_DIR
    os.makedirs(out, exist_ok=True)
    save_file(roman_adapter.adapter_state(model), os.path.join(out, "adapter.safetensors"))
    with open(os.path.join(out, "training.json"), "w", encoding="utf-8") as handle:
        json.dump({"base_model": NAME, "rank": roman_adapter.RANK, "alpha": roman_adapter.ALPHA,
                   "distillation_pairs": int(len(cache["roman"])), "labelled_examples": len(texts) - len(cache["roman"]),
                   "epochs": args.epochs, "lr": args.lr, "label_weight": args.label_weight,
                   "seconds": round(time.time() - started)}, handle, indent=1)
    print("saved", out, flush=True)


def evaluate(args):
    torch.set_num_threads(args.threads)
    os.environ["ECHON_ROMAN_ADAPTER"] = "0" if args.baseline else "1"
    if args.out:
        roman_adapter.load.__defaults__ = (args.out,)
    from ml import text_emotion as te
    report = {"adapter": bool(te.roman_layers)}
    for name in ("text_eval", "text_eval_heldout"):
        table = pd.read_csv(os.path.join(ROOT, "ml", "data", "eval", f"{name}.csv"))
        table = table[table["emotion"].isin(te.SHARED_EMOTIONS)]
        table = table.assign(predicted=[te.classify_text(t)[1] or "neutral" for t in table["text"]])
        for language, part in table.groupby("language"):
            report[f"{name}/{language}"] = summary(part["emotion"], part["predicted"])
    rows = [(t, EDIREF_SHARED[e]) for t, e in ediref("val") if e in EDIREF_SHARED]
    rng = random.Random(1)
    grouped = {}
    for text, label in rows:
        grouped.setdefault(label, []).append(text)
    balanced = [(t, label) for label, items in sorted(grouped.items()) for t in rng.sample(items, min(60, len(items)))]
    predicted = [te.classify_text(t)[1] or "neutral" for t, _ in balanced]
    report["ediref_val_balanced"] = summary([label for _, label in balanced], predicted)
    print(json.dumps(report, indent=1))
    if args.report:
        with open(os.path.join(ROOT, "ml", "reports", args.report), "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=1)


def summary(true, predicted):
    return {"n": len(true), "accuracy": round(accuracy_score(true, predicted), 3),
            "macro_f1": round(f1_score(true, predicted, average="macro", zero_division=0), 3)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["build", "train", "evaluate"])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--candidates", type=int, default=30000)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--label-weight", type=float, default=1.0)
    parser.add_argument("--out")
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--report")
    arguments = parser.parse_args()
    {"build": build, "train": train, "evaluate": evaluate}[arguments.command](arguments)
