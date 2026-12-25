"""Voice embeddings from the Whisper encoder ECHON already runs for speech-to-text.

The encoder's output describes *how* something is said (pitch movement, energy,
rhythm, voice quality) as well as what is said. Mean- and std-pooling it over
time gives one 1,536-number vector per stretch of speech, which the small
classifier in ml/voice_emotion.py turns into ECHON's six emotions. Reusing the
loaded model means no extra download or memory on the server.

Shared by training (ml/scripts/extract_voice_embeddings.py) and the backend, so
both see exactly the same numbers.
"""

import math

import numpy as np

SAMPLE_RATE = 16000
# Longer recordings are read in windows of this length and averaged. Training
# clips are 1-6 s long, so windows stay inside the range the classifier saw.
WINDOW_SECONDS = 6.0
MIN_SECONDS = 0.4
EMBEDDING_SIZE = 1536


def normalize_level(audio: np.ndarray) -> np.ndarray:
    """Peak-normalised mono float32, so microphone gain is not mistaken for emotion."""
    audio = np.asarray(audio, dtype=np.float32)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    return audio * (0.9 / peak) if peak > 1e-4 else audio


def encode(whisper_model, audio: np.ndarray):
    """Whisper's encoder output for up to WINDOW_SECONDS of 16 kHz mono audio."""
    audio = normalize_level(audio[: int(WINDOW_SECONDS * SAMPLE_RATE)])
    minimum = int(MIN_SECONDS * SAMPLE_RATE)
    if len(audio) < minimum:
        audio = np.pad(audio, (0, minimum - len(audio)))
    # Exactly the speech's own frames: padding to 30 s (Whisper's usual input)
    # is ~10x slower and would dilute the pooled statistics with silence.
    frames = max(2, 2 * math.ceil(len(audio) / 160 / 2))
    features = whisper_model.feature_extractor(audio, padding=0)[:, :frames]
    if features.shape[1] % 2:
        features = np.pad(features, ((0, 0), (0, 1)), mode="edge")
    return whisper_model.encode(np.ascontiguousarray(features))


def embed(whisper_model, audio: np.ndarray) -> np.ndarray:
    """One pooled embedding for up to WINDOW_SECONDS of 16 kHz mono audio."""
    states = np.array(encode(whisper_model, audio), dtype=np.float32)[0]
    return np.concatenate([states.mean(axis=0), states.std(axis=0)])


def windows(audio: np.ndarray) -> list[np.ndarray]:
    """Consecutive windows covering the recording; a short tail joins the last one."""
    size = int(WINDOW_SECONDS * SAMPLE_RATE)
    if len(audio) <= size:
        return [audio]
    count = math.ceil(len(audio) / size)
    starts = np.linspace(0, len(audio) - size, count).astype(int)
    return [audio[start:start + size] for start in starts]
