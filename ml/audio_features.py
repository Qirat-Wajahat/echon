"""Shared acoustic feature extraction used by training and inference."""

import librosa
import numpy as np


FEATURE_NAMES = (
    ["rms_mean", "rms_std", "zcr_mean", "zcr_std", "pitch_mean", "pitch_std", "spectral_centroid"]
    + [f"mfcc_{i + 1}_mean" for i in range(13)]
    + [f"mfcc_{i + 1}_std" for i in range(13)]
)


def extract_features(file_path: str) -> list[float]:
    """Extract the 33-feature vector used by the trained audio models."""
    y, sr = librosa.load(file_path, duration=3, offset=0.5)

    rms = librosa.feature.rms(y=y)[0]
    zcr = librosa.feature.zero_crossing_rate(y)[0]

    f0, _, _ = librosa.pyin(
        y, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C7")
    )
    valid_f0 = f0[~np.isnan(f0)]
    pitch_mean = np.mean(valid_f0) if len(valid_f0) > 0 else 0
    pitch_std = np.std(valid_f0) if len(valid_f0) > 0 else 0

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
