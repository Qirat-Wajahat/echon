"""Extract Whisper-encoder voice embeddings for the emotion training corpora.

Every clip is embedded twice: clean, and once degraded the way a real browser
recording is (background noise at 5-20 dB SNR, narrow microphone band, room
echo), so the classifier learns to look past recording conditions.

    python ml/scripts/extract_voice_embeddings.py --corpus urduser --shard 0/2
Corpora: ravdess, urduser, cremad. Output: ml/data/external/voice_emb/*.npz
"""

import argparse
import io
import os
import sys

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import butter, fftconvolve, sosfilt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from ml.voice_embedding import SAMPLE_RATE, embed  # noqa: E402

DATA = os.path.join(ROOT, "ml", "data")
OUT = os.path.join(DATA, "external", "voice_emb")
RAVDESS = {"01": "neutral", "02": "neutral", "03": "happy", "04": "sad", "05": "angry", "06": "fearful", "07": "disgust"}
CREMA = {"ANG": "angry", "DIS": "disgust", "FEA": "fearful", "HAP": "happy", "NEU": "neutral", "SAD": "sad"}
URDU = {"Angry": "angry", "Disgust": "disgust", "Fear": "fearful", "Happy": "happy", "Neutral": "neutral", "Sad": "sad"}


def ravdess():
    base = os.path.join(DATA, "ravdess_data")
    for actor in sorted(os.listdir(base)):
        folder = os.path.join(base, actor)
        for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
            parts = name.split("-")
            if name.endswith(".wav") and len(parts) == 7 and parts[2] in RAVDESS:
                yield os.path.join(folder, name), RAVDESS[parts[2]], f"ravdess_{parts[6][:2]}", name


def urduser():
    base = os.path.join(DATA, "urduser")
    for folder, label in URDU.items():
        for name in sorted(os.listdir(os.path.join(base, folder))):
            if name.endswith(".wav"):
                yield os.path.join(base, folder, name), label, f"urdu_{int(name.split('_')[0]):02d}", name


def cremad():
    for part in (0, 1):
        table = pd.read_parquet(os.path.join(DATA, "external", "crema_d", f"train{part}.parquet"), columns=["file", "audio"])
        for name, audio in zip(table["file"], table["audio"]):
            stem = os.path.basename(name).split(".")[0]
            speaker, _, emotion = stem.split("_")[:3]
            yield io.BytesIO(audio["bytes"]), CREMA[emotion], f"crema_{speaker}", stem


def degrade(y, rng):
    if rng.random() < 0.5:
        sos = butter(4, [rng.uniform(80, 250), rng.uniform(3400, 7000)], btype="band", fs=SAMPLE_RATE, output="sos")
        y = sosfilt(sos, y)
    if rng.random() < 0.4:
        n = int(SAMPLE_RATE * rng.uniform(0.1, 0.35))
        echo = rng.normal(size=n) * np.exp(-np.linspace(0, 7, n)) * 0.12
        echo[0] = 1.0
        y = fftconvolve(y, echo)[: len(y)]
    noise = rng.normal(size=len(y))
    if rng.random() < 0.6:  # low-heavy noise (fan, traffic) rather than hiss
        noise = sosfilt(butter(1, 500, fs=SAMPLE_RATE, output="sos"), noise)
    power = np.mean(y ** 2) + 1e-12
    noise *= np.sqrt(power / (10 ** (rng.uniform(5, 20) / 10)) / (np.mean(noise ** 2) + 1e-12))
    return (y + noise).astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", choices=["ravdess", "urduser", "cremad"], required=True)
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    shard, shards = map(int, args.shard.split("/"))
    from faster_whisper import WhisperModel
    model = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=args.threads)
    clean, noisy, labels, speakers, names = [], [], [], [], []
    for index, (source, label, speaker, name) in enumerate(globals()[args.corpus]()):
        if index % shards != shard:
            continue
        y, sr = sf.read(source, dtype="float32")
        y = y.mean(axis=1) if y.ndim > 1 else y
        if sr != SAMPLE_RATE:
            y = librosa.resample(y, orig_sr=sr, target_sr=SAMPLE_RATE, res_type="soxr_hq")
        y, _ = librosa.effects.trim(y, top_db=35)
        clean.append(embed(model, y))
        noisy.append(embed(model, degrade(y, np.random.default_rng(index))))
        labels.append(label); speakers.append(speaker); names.append(name)
        if len(names) % 250 == 0:
            print(f"{args.corpus} {args.shard}: {len(names)}", flush=True)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{args.corpus}_{shard}.npz")
    np.savez_compressed(path, clean=np.float32(clean), noisy=np.float32(noisy),
                        label=np.array(labels), speaker=np.array(speakers), name=np.array(names))
    print("saved", path, len(names), flush=True)


if __name__ == "__main__":
    main()
