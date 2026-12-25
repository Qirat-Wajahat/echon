"""ECHON's voice-emotion classifier (the audio branch).

A small classifier trained by ml/scripts/train_voice_model.py on Whisper-encoder
voice embeddings (ml/voice_embedding.py) of RAVDESS, CREMA-D and UrduSER, with
clean and noisy copies of every clip. It replaces the 33 hand-made features and
Random Forest; see docs/ECHON_multimodal_upgrade.md for the measured comparison.
"""

import json
import os

import numpy as np

from ml.voice_embedding import SAMPLE_RATE, embed, windows

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "voice_emotion_head.npz")
LABELS = ("angry", "disgust", "fearful", "happy", "neutral", "sad")


class VoiceEmotionModel:
    def __init__(self, path: str = MODEL_PATH):
        with np.load(path) as data:
            self.mean, self.scale = data["mean"], data["scale"]
            self.weights, self.bias = data["weights"], data["bias"]
            self.temperature = float(data["temperature"])
            self.labels = tuple(str(label) for label in data["labels"])
            self.info = json.loads(str(data["info"]))
        if set(self.labels) != set(LABELS):
            raise ValueError("Voice model labels do not match ECHON's shared emotions.")

    def scores(self, embeddings: np.ndarray) -> np.ndarray:
        """Emotion probabilities, one row per embedding."""
        logits = ((np.atleast_2d(embeddings) - self.mean) / self.scale) @ self.weights + self.bias
        logits = logits / self.temperature
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        return exp / exp.sum(axis=1, keepdims=True)

    def predict(self, whisper_model, audio: np.ndarray) -> tuple[dict[str, float], int]:
        """(emotion scores, windows read) for 16 kHz mono audio of any length.

        Windows are weighted by loudness, so pauses do not dilute the reading.
        """
        parts = windows(np.asarray(audio, dtype=np.float32))
        probabilities = self.scores(np.stack([embed(whisper_model, part) for part in parts]))
        loudness = np.array([np.sqrt(np.mean(part ** 2)) for part in parts]) + 1e-6
        mean = np.average(probabilities, axis=0, weights=loudness)
        return {label: float(mean[self.labels.index(label)]) for label in LABELS}, len(parts)


__all__ = ["LABELS", "SAMPLE_RATE", "VoiceEmotionModel"]
