"""Shared acoustic feature extraction used by training and inference."""

import librosa
import numpy as np
import os
from functools import lru_cache


FEATURE_NAMES = (
    ["rms_mean", "rms_std", "zcr_mean", "zcr_std", "pitch_mean", "pitch_std", "spectral_centroid"]
    + [f"mfcc_{i + 1}_mean" for i in range(13)]
    + [f"mfcc_{i + 1}_std" for i in range(13)]
)
WINDOW_SECONDS = 3.0
WINDOW_HOP_SECONDS = 1.5
# Training features were extracted with librosa's default rate. MFCCs, spectral
# centroid, and zero-crossing rate all change with sample rate, so inference
# must resample to the same rate: reading 48 kHz browser audio at its native
# rate changed the prediction on 54% of held-out clips (ml/reports/audio_eval.json).
TRAINING_SAMPLE_RATE = 22050


def iter_ravdess_files(data_dir: str):
    """Yield RAVDESS files in the canonical actor and filename order."""
    for actor_folder in sorted(os.listdir(data_dir)):
        actor_path = os.path.join(data_dir, actor_folder)
        if not os.path.isdir(actor_path):
            continue
        for filename in sorted(os.listdir(actor_path)):
            if filename.endswith(".wav"):
                yield actor_folder, filename, os.path.join(actor_path, filename)


@lru_cache(maxsize=4)
def _pitch_track(file_path: str, _modified: int, _size: int) -> np.ndarray:
    y, _ = librosa.load(file_path, sr=TRAINING_SAMPLE_RATE, mono=True)
    f0, _, _ = librosa.pyin(y, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C7"))
    return f0


def pitch_track(file_path: str) -> np.ndarray:
    """Pitch over time in Hz (NaN where unvoiced). This is the slowest step of
    reading a recording, so the quality check and the vocal profile share it."""
    info = os.stat(file_path)
    return _pitch_track(file_path, info.st_mtime_ns, info.st_size)


def assess_audio_quality(file_path: str) -> dict:
    """Assess whether an input recording is suitable for acoustic inference."""
    if os.path.getsize(file_path) == 0:
        return {
            "available": False,
            "reliability": 0.0,
            "duration_seconds": 0.0,
            "pitch_available": False,
            "quality_flags": ["empty_recording"],
        }
    y, sr = librosa.load(file_path, sr=TRAINING_SAMPLE_RATE, mono=True)
    sample_count = len(y)
    duration = sample_count / sr if sr else 0.0

    if sample_count == 0 or duration <= 0:
        return {
            "available": False,
            "reliability": 0.0,
            "duration_seconds": 0.0,
            "pitch_available": False,
            "quality_flags": ["empty_recording"],
        }

    flags = []

    if duration < 0.75:
        flags.append("very_short")

    rms = librosa.feature.rms(y=y)[0]
    rms_mean = float(np.mean(rms)) if len(rms) else 0.0
    rms_peak = float(np.max(rms)) if len(rms) else 0.0
    if rms_peak < 0.01 or rms_mean < 0.001:
        flags.append("silent")

    f0 = pitch_track(file_path)
    valid_f0 = f0[~np.isnan(f0)]
    voiced_ratio = len(valid_f0) / len(f0) if len(f0) else 0.0
    pitch_available = len(valid_f0) >= 3 and voiced_ratio >= 0.05
    if not pitch_available:
        flags.append("no_reliable_voiced_frames")

    flatness = librosa.feature.spectral_flatness(y=y)[0]
    zcr = librosa.feature.zero_crossing_rate(y)[0]
    mean_flatness = float(np.mean(flatness)) if len(flatness) else 1.0
    mean_zcr = float(np.mean(zcr)) if len(zcr) else 1.0
    if mean_flatness >= 0.45 and mean_zcr >= 0.35:
        flags.append("extremely_noisy")

    if "silent" in flags:
        reliability = 0.0
    else:
        reliability = 1.0
        if "very_short" in flags:
            reliability *= 0.5
        if "no_reliable_voiced_frames" in flags:
            reliability *= 0.25
        if "extremely_noisy" in flags:
            reliability *= 0.25

    return {
        "available": True,
        "reliability": round(reliability, 3),
        "duration_seconds": round(duration, 3),
        "pitch_available": pitch_available,
        "voiced_frame_ratio": round(voiced_ratio, 3),
        "quality_flags": flags,
    }


def extract_features_from_samples(y: np.ndarray, sr: int) -> list[float | None]:
    """Extract the trained model's 33 features from one audio window."""
    rms = librosa.feature.rms(y=y)[0]
    zcr = librosa.feature.zero_crossing_rate(y)[0]

    f0, _, _ = librosa.pyin(
        y, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C7")
    )
    valid_f0 = f0[~np.isnan(f0)]
    pitch_mean = float(np.mean(valid_f0)) if len(valid_f0) > 0 else None
    pitch_std = float(np.std(valid_f0)) if len(valid_f0) > 0 else None

    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_means = np.mean(mfccs, axis=1)
    mfcc_stds = np.std(mfccs, axis=1)
    spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)[0])

    return (
        [
            np.mean(rms),
            np.std(rms),
            np.mean(zcr),
            np.std(zcr),
            pitch_mean,
            pitch_std,
            spectral_centroid,
        ]
        + list(mfcc_means)
        + list(mfcc_stds)
    )


def extract_features(file_path: str) -> list[float | None]:
    """Extract features from the historical three-second training window."""
    y, sr = librosa.load(file_path, sr=TRAINING_SAMPLE_RATE, duration=WINDOW_SECONDS, offset=0.5)
    return extract_features_from_samples(y, sr)


def extract_variable_length_features(file_path: str) -> list[list[float | None]]:
    """Extract compatible features from overlapping windows across a recording."""
    if os.path.getsize(file_path) == 0:
        return []
    y, sr = librosa.load(file_path, sr=TRAINING_SAMPLE_RATE, mono=True)
    window_size = max(1, int(WINDOW_SECONDS * sr))
    hop_size = max(1, int(WINDOW_HOP_SECONDS * sr))
    if len(y) == 0:
        return []

    if len(y) <= window_size:
        starts = [0]
    else:
        last_start = len(y) - window_size
        starts = list(range(0, last_start + 1, hop_size))
        if starts[-1] != last_start:
            starts.append(last_start)

    windows = []
    for start in starts:
        window = y[start:start + window_size]
        if len(window) < window_size:
            window = np.pad(window, (0, window_size - len(window)))
        windows.append(extract_features_from_samples(window, sr))
    return windows
