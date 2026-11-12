"""Evaluate the audio emotion model's generalization (no models are saved).

Experiments
  1. Speaker-independent cross-validation (GroupKFold by actor) on the
     combined RAVDESS + UrduSER features: per-language accuracy/macro-F1,
     per-speaker spread, and the train/test gap as an overfitting signal.
  2. Cross-corpus transfer: train on one corpus, test on the other.
  3. Corpus-identity probe: how well the same features predict which corpus a
     clip came from. Near-perfect accuracy means recording conditions are
     strongly encoded and can be confused with emotion.
  4. Train/serve conditions on held-out UrduSER clips, using the fold model
     that never saw their speaker:
       train_path - 22,050 Hz, 3 s from 0.5 s (how training features were made)
       serve_48k  - audio resampled to 48 kHz and read at its native rate, as
                    the API did for browser recordings (sr=None)
       noisy_10db - train_path with white noise at 10 dB SNR

Run from the project root:
    venv\\Scripts\\python.exe ml\\scripts\\eval_audio_model.py --condition-clips 120
"""

import argparse
import json
import os
import sys

import librosa
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from ml.audio_features import WINDOW_SECONDS, extract_features_from_samples

FEATURES_CSV = os.path.join(PROJECT_ROOT, "ml", "data", "features_combined.csv")
URDUSER_DIR = os.path.join(PROJECT_ROOT, "ml", "data", "urduser")
FOLDER_MAP = {
    "angry": "Angry", "fearful": "Fear", "disgust": "Disgust",
    "happy": "Happy", "neutral": "Neutral", "sad": "Sad",
}
URDUSER_LABELS = {
    "غصہ": "angry", "خوف": "fearful", "ناگواری": "disgust",
    "خوشی": "happy", "غیر جانبدار": "neutral", "افسردہ": "sad",
}


def make_model():
    # Same configuration as train_model_combined.py.
    return RandomForestClassifier(n_estimators=300, max_depth=15, random_state=42, n_jobs=-1)


def scores(y_true, y_pred):
    return {
        "n": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 3),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 3),
    }


def cross_validation(df, feature_cols):
    X, y, groups = df[feature_cols].values, df["emotion"].values, df["actor"].values
    predictions = np.empty(len(df), dtype=object)
    train_accuracies, fold_models = [], []
    for train_idx, test_idx in GroupKFold(n_splits=6).split(X, y, groups):
        scaler = StandardScaler().fit(X[train_idx])
        model = make_model().fit(scaler.transform(X[train_idx]), y[train_idx])
        predictions[test_idx] = model.predict(scaler.transform(X[test_idx]))
        train_accuracies.append(accuracy_score(y[train_idx], model.predict(scaler.transform(X[train_idx]))))
        fold_models.append((set(groups[test_idx]), scaler, model))
    df = df.assign(prediction=predictions)

    result = {"overall": scores(df["emotion"], df["prediction"]),
              "mean_train_accuracy": round(float(np.mean(train_accuracies)), 3)}
    for language, part in df.groupby("language"):
        per_speaker = part.groupby("actor").apply(
            lambda g: accuracy_score(g["emotion"], g["prediction"]), include_groups=False)
        result[language] = {
            **scores(part["emotion"], part["prediction"]),
            "majority_baseline_accuracy": round(float(part["emotion"].value_counts(normalize=True).iloc[0]), 3),
            "per_speaker_accuracy_min": round(float(per_speaker.min()), 3),
            "per_speaker_accuracy_max": round(float(per_speaker.max()), 3),
            "per_class_f1": dict(zip(sorted(part["emotion"].unique()),
                                     np.round(f1_score(part["emotion"], part["prediction"], average=None,
                                                       labels=sorted(part["emotion"].unique())), 3).tolist())),
        }
    return result, fold_models


def cross_corpus(df, feature_cols):
    results = {}
    for train_language, test_language in (("english", "urdu"), ("urdu", "english")):
        train, test = df[df["language"] == train_language], df[df["language"] == test_language]
        scaler = StandardScaler().fit(train[feature_cols].values)
        model = make_model().fit(scaler.transform(train[feature_cols].values), train["emotion"].values)
        predicted = model.predict(scaler.transform(test[feature_cols].values))
        results[f"train_{train_language}_test_{test_language}"] = scores(test["emotion"].values, predicted)
    return results


def corpus_probe(df, feature_cols):
    X, y, groups = df[feature_cols].values, df["language"].values, df["actor"].values
    predicted = np.empty(len(df), dtype=object)
    for train_idx, test_idx in GroupKFold(n_splits=6).split(X, y, groups):
        scaler = StandardScaler().fit(X[train_idx])
        model = make_model().fit(scaler.transform(X[train_idx]), y[train_idx])
        predicted[test_idx] = model.predict(scaler.transform(X[test_idx]))
    return {"corpus_identity_accuracy": round(float(accuracy_score(y, predicted)), 3)}


def add_noise(y, snr_db, rng):
    signal_power = np.mean(y ** 2) or 1e-12
    noise = rng.normal(0, np.sqrt(signal_power / (10 ** (snr_db / 10))), size=y.shape)
    return (y + noise).astype(np.float32)


def condition_test(fold_models, clip_count, seed):
    meta = pd.read_csv(os.path.join(URDUSER_DIR, "metadata_clean.csv"))
    meta = meta[meta["emotion"].isin(URDUSER_LABELS) & (meta["duration_sec"] >= 2)].copy()
    meta["label"] = meta["emotion"].map(URDUSER_LABELS)
    meta["actor"] = "urdu_actor_" + meta["actor_id"].astype(int).map("{:02d}".format)
    sample = meta.sample(frac=1, random_state=seed).groupby("label").head(clip_count // 6)

    rng = np.random.default_rng(seed)
    rows = []
    for _, row in sample.iterrows():
        path = os.path.join(URDUSER_DIR, FOLDER_MAP[row["label"]], f"{row['file_name']}.wav")
        fold = next(((s, m) for groups, s, m in fold_models if row["actor"] in groups), None)
        if fold is None or not os.path.exists(path):
            continue
        scaler, model = fold

        y_train, sr_train = librosa.load(path, duration=WINDOW_SECONDS, offset=0.5)
        y_native, sr_native = librosa.load(path, sr=None, duration=WINDOW_SECONDS + 0.5)
        y_48k = librosa.resample(y_native, orig_sr=sr_native, target_sr=48000)[int(0.5 * 48000):]
        variants = {
            "train_path": (y_train, sr_train),
            "serve_48k": (y_48k[: int(WINDOW_SECONDS * 48000)], 48000),
            "noisy_10db": (add_noise(y_train, 10, rng), sr_train),
        }
        record = {"label": row["label"]}
        for name, (audio, sr) in variants.items():
            features = extract_features_from_samples(audio, sr)
            if any(value is None for value in features):
                record[name] = None
                continue
            record[name] = model.predict(scaler.transform([features]))[0]
        rows.append(record)
        print(f"  condition clip {len(rows)}/{len(sample)}", flush=True)

    frame = pd.DataFrame(rows).dropna()
    result = {name: scores(frame["label"], frame[name]) for name in ("train_path", "serve_48k", "noisy_10db")}
    result["agreement_with_train_path"] = {
        name: round(float((frame[name] == frame["train_path"]).mean()), 3) for name in ("serve_48k", "noisy_10db")
    }
    result["serve_48k_predicted_distribution"] = frame["serve_48k"].value_counts().to_dict()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition-clips", type=int, default=120)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--out", default=os.path.join(PROJECT_ROOT, "ml", "reports", "audio_eval.json"))
    args = parser.parse_args()

    df = pd.read_csv(FEATURES_CSV).dropna()
    feature_cols = [c for c in df.columns if c not in ("emotion", "actor", "language", "dataset")]
    df["actor"] = df["actor"].astype(str)

    report = {"class_counts": df.groupby(["language", "emotion"]).size().unstack().to_dict("index")}
    report["cross_validation"], fold_models = cross_validation(df, feature_cols)
    print(json.dumps(report["cross_validation"], indent=2))
    report["cross_corpus"] = cross_corpus(df, feature_cols)
    print(json.dumps(report["cross_corpus"], indent=2))
    report["corpus_probe"] = corpus_probe(df, feature_cols)
    print(json.dumps(report["corpus_probe"], indent=2))
    if args.condition_clips:
        report["conditions_urduser_heldout"] = condition_test(fold_models, args.condition_clips, args.seed)
        print(json.dumps(report["conditions_urduser_heldout"], indent=2))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, default=str)


if __name__ == "__main__":
    main()
