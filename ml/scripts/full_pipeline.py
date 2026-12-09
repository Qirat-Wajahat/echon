import joblib
from faster_whisper import WhisperModel
from transformers import pipeline
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from ml.text_emotion import classify_text, detect_text_language, generate_response
from ml.fusion import fuse_predictions
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from ml.audio_features import extract_features

AUDIO_FILE = "ml/samples/happy_voice.wav"

# ---------- 1. AUDIO BRANCH ----------
print("=== AUDIO ANALYSIS ===")
audio_model = joblib.load("ml/models/audio_emotion_model.pkl")
audio_scaler = joblib.load("ml/models/audio_scaler.pkl")

features = extract_features(AUDIO_FILE)
features_scaled = audio_scaler.transform([features])

audio_probs = audio_model.predict_proba(features_scaled)[0]
audio_classes = audio_model.classes_

audio_results = dict(zip(audio_classes, audio_probs))
audio_results_sorted = sorted(audio_results.items(), key=lambda x: x[1], reverse=True)

print("Audio emotion probabilities:")
for label, score in audio_results_sorted:
    print(f"  {label:10s} {score*100:5.1f}%")

# ---------- 2. SPEECH-TO-TEXT ----------
print("\n=== TRANSCRIPTION ===")
whisper_model = WhisperModel("small", device="cpu", compute_type="int8")
segments, info = whisper_model.transcribe(AUDIO_FILE)
transcript = " ".join([s.text for s in segments]).strip()
print(f"Transcript: \"{transcript}\"")

# ---------- 3. TEXT BRANCH ----------
print("\n=== TEXT ANALYSIS ===")
text_results_dict, text_top, text_confidence = classify_text(transcript)
text_results_sorted = sorted(text_results_dict.items(), key=lambda x: x[1], reverse=True)

print("Text emotion probabilities:")
for label, score in text_results_sorted:
    print(f"  {label:10s} {score*100:5.1f}%")

# ---------- 4. FUSION ----------
text_mapped = text_results_dict

fusion = fuse_predictions(audio_results, text_mapped)
fused_sorted = sorted(fusion["fused_emotions"].items(), key=lambda x: x[1], reverse=True)

print("\n=== FUSED RESULT (uncalibrated model score) ===")
for label, score in fused_sorted:
    bar_length = int(score * 30)
    bar = "█" * bar_length + "░" * (30 - bar_length)
    print(f"  {label:10s} {bar} {score*100:.1f}%")

top_emotion, top_score = fused_sorted[0] if fused_sorted else (None, None)
print(f"\nFINAL PREDICTION: {top_emotion.upper() if top_emotion else 'UNAVAILABLE'} "
      f"({top_score*100:.1f}% estimated score)" if top_score is not None else
      "\nFINAL PREDICTION: UNAVAILABLE")
print(f"Conflict: {fusion['conflict_type']} "
      f"(strength={fusion['conflict_strength']})")
print(f"Detected language: {detect_text_language(transcript)}")
print(f"Suggested response: {generate_response(transcript, top_emotion, detect_text_language(transcript))}")