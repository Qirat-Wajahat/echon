import librosa
import numpy as np
import joblib
from faster_whisper import WhisperModel
from transformers import pipeline as hf_pipeline
import time
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from ml.audio_features import extract_features

print("Loading models... (this happens once, when the server starts)")

# Build paths relative to THIS file's location, so it works no matter which folder you run uvicorn from
BASE_DIR = os.path.dirname(os.path.abspath(__file__))       # .../backend
PROJECT_ROOT = os.path.dirname(BASE_DIR)                     # .../Text Mining Project
MODELS_DIR = os.path.join(PROJECT_ROOT, "ml", "models")

# Audio model — Model B: bilingual (RAVDESS + UrduSER), 6 shared emotions
audio_model = joblib.load(os.path.join(MODELS_DIR, "audio_emotion_model_v2_combined.pkl"))
audio_scaler = joblib.load(os.path.join(MODELS_DIR, "audio_scaler_v2_combined.pkl"))

# The multilingual small model is substantially faster on CPU than medium and
# still supports Urdu, English, and mixed-language speech.
whisper_model = WhisperModel(
    "small",
    device="cpu",
    compute_type="int8",
    cpu_threads=max(1, min(8, os.cpu_count() or 1)),
)

# Text emotion model
text_classifier = hf_pipeline(
    "text-classification",
    model="j-hartmann/emotion-english-distilroberta-base",
    top_k=None
)

print("All models loaded. Ready.")

LABEL_MAP = {
    "joy": "happy", "sadness": "sad", "anger": "angry",
    "fear": "fearful", "surprise": "surprised", "disgust": "disgust", "neutral": "neutral"
}

def contains_devanagari(text):
    return any("\u0900" <= character <= "\u097f" for character in text)

def transcribe_audio(file_path):
    options = {
        "task": "transcribe",
        "beam_size": 1,
        "best_of": 1,
        "temperature": 0,
        "condition_on_previous_text": False,
        "vad_filter": True,
        "vad_parameters": {"min_silence_duration_ms": 500},
    }
    segments, info = whisper_model.transcribe(file_path, **options)
    transcript = " ".join(segment.text.strip() for segment in segments).strip()

    # If automatic detection produces Devanagari, decode again as Urdu so the
    # transcript remains in the requested Urdu script.
    if info.language == "hi" or contains_devanagari(transcript):
        segments, info = whisper_model.transcribe(file_path, language="ur", **options)
        transcript = " ".join(segment.text.strip() for segment in segments).strip()

    return transcript, info

def compute_vocal_profile(file_path, transcript):
    y, sr = librosa.load(file_path)  # full recording, NOT the trimmed 3s window
    duration = len(y) / sr

    rms = librosa.feature.rms(y=y)[0]
    energy_raw = float(np.mean(rms))

    f0, voiced_flag, voiced_probs = librosa.pyin(
        y, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7')
    )
    valid_f0 = f0[~np.isnan(f0)]
    pitch_raw = float(np.mean(valid_f0)) if len(valid_f0) > 0 else 0
    variation_raw = float(np.std(valid_f0)) if len(valid_f0) > 0 else 0

    word_count = len(transcript.split()) if transcript else 0
    speech_rate_raw = (word_count / duration * 60) if duration > 0 else 0

    silence_threshold = np.max(rms) * 0.15 if len(rms) > 0 and np.max(rms) > 0 else 0
    pause_ratio_raw = float(np.mean(rms < silence_threshold)) if len(rms) > 0 else 0

    def normalize(value, low, high):
        pct = (value - low) / (high - low) * 100
        return round(max(0, min(100, pct)), 1)

    return {
        "pitch": {"value": round(pitch_raw, 1), "unit": "Hz", "percent": normalize(pitch_raw, 80, 300)},
        "energy": {"value": round(energy_raw, 4), "unit": "RMS", "percent": normalize(energy_raw, 0.01, 0.12)},
        "speech_rate": {"value": round(speech_rate_raw), "unit": "wpm", "percent": normalize(speech_rate_raw, 80, 200)},
        "voice_variation": {"value": round(variation_raw, 1), "unit": "Hz std", "percent": normalize(variation_raw, 0, 60)},
        "pauses": {"value": round(pause_ratio_raw * 100, 1), "unit": "% silence", "percent": normalize(pause_ratio_raw, 0, 50)},
    }

def analyze(file_path: str) -> dict:
    """Runs the full pipeline on one audio file and returns a JSON-ready dict."""
    t_start = time.perf_counter()

    # --- Audio branch ---
    t0 = time.perf_counter()
    features = extract_features(file_path)
    features_scaled = audio_scaler.transform([features])
    audio_probs = audio_model.predict_proba(features_scaled)[0]
    audio_results = dict(zip(audio_model.classes_, [float(p) for p in audio_probs]))
    print(f"  [timing] audio branch: {time.perf_counter() - t0:.2f}s")

    # --- Speech-to-text ---
    t0 = time.perf_counter()
    transcript, info = transcribe_audio(file_path)
    print(f"  [timing] transcription: {time.perf_counter() - t0:.2f}s")

    # --- Vocal profile ---
    t0 = time.perf_counter()
    vocal_profile = compute_vocal_profile(file_path, transcript)
    print(f"  [timing] vocal profile: {time.perf_counter() - t0:.2f}s")

    # --- Text branch ---
    t0 = time.perf_counter()
    text_raw = text_classifier(transcript)[0] if transcript else []
    text_results = {r['label']: r['score'] for r in text_raw}
    text_mapped = {LABEL_MAP.get(k, k): v for k, v in text_results.items()}
    print(f"  [timing] text branch: {time.perf_counter() - t0:.2f}s")

    # --- Fusion ---
    AUDIO_WEIGHT = 0.6
    TEXT_WEIGHT = 0.4
    all_labels = set(audio_results.keys()) | set(text_mapped.keys())
    fused = {
        label: AUDIO_WEIGHT * audio_results.get(label, 0) + TEXT_WEIGHT * text_mapped.get(label, 0)
        for label in all_labels
    }
    top_emotion = max(fused, key=fused.get)

    print(f"  [timing] TOTAL: {time.perf_counter() - t_start:.2f}s")

    return {
        "transcript": transcript,
        "language": info.language,
        "language_probability": float(info.language_probability),
        "audio_emotions": audio_results,
        "text_emotions": text_mapped,
        "fused_emotions": fused,
        "final_emotion": top_emotion,
        "final_confidence": fused[top_emotion],
        "vocal_profile": vocal_profile,
    }