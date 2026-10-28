import joblib
from faster_whisper import WhisperModel
from transformers import pipeline
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from audio_features import extract_features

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
text_classifier = pipeline(
    "text-classification",
    model="j-hartmann/emotion-english-distilroberta-base",
    top_k=None
)
text_results = text_classifier(transcript)[0]
text_results_dict = {r['label']: r['score'] for r in text_results}
text_results_sorted = sorted(text_results_dict.items(), key=lambda x: x[1], reverse=True)

print("Text emotion probabilities:")
for label, score in text_results_sorted:
    print(f"  {label:10s} {score*100:5.1f}%")

# ---------- 4. FUSION ----------
# Map both models' labels onto one shared label set (they use slightly different names)
label_map = {
    "joy": "happy", "sadness": "sad", "anger": "angry",
    "fear": "fearful", "surprise": "surprised", "disgust": "disgust", "neutral": "neutral"
}
text_mapped = {label_map.get(k, k): v for k, v in text_results_dict.items()}

# Combine every label present in either branch
all_labels = set(audio_results.keys()) | set(text_mapped.keys())

AUDIO_WEIGHT = 0.6
TEXT_WEIGHT = 0.4

fused = {}
for label in all_labels:
    a_score = audio_results.get(label, 0)
    t_score = text_mapped.get(label, 0)
    fused[label] = AUDIO_WEIGHT * a_score + TEXT_WEIGHT * t_score

fused_sorted = sorted(fused.items(), key=lambda x: x[1], reverse=True)

print(f"\n=== FUSED RESULT (audio {AUDIO_WEIGHT*100:.0f}% / text {TEXT_WEIGHT*100:.0f}%) ===")
for label, score in fused_sorted:
    bar_length = int(score * 30)
    bar = "█" * bar_length + "░" * (30 - bar_length)
    print(f"  {label:10s} {bar} {score*100:.1f}%")

top_emotion, top_score = fused_sorted[0]
print(f"\nFINAL PREDICTION: {top_emotion.upper()} ({top_score*100:.1f}% confidence)")