import imageio_ffmpeg
import subprocess
import joblib
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from audio_features import extract_features

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SAMPLES_DIR = os.path.join(PROJECT_ROOT, "ml", "samples")
MODELS_DIR = os.path.join(PROJECT_ROOT, "ml", "models")

AUDIO_FILE_M4A = os.path.join(SAMPLES_DIR, "urduNeutral_voice.m4a")
AUDIO_FILE_WAV = os.path.join(SAMPLES_DIR, "urduNeutral_voice.wav")

# Convert m4a -> wav (same trick as before)
ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
subprocess.run([ffmpeg_path, "-y", "-i", AUDIO_FILE_M4A, AUDIO_FILE_WAV], check=True, capture_output=True)
print("Converted to wav.\n")

features = extract_features(AUDIO_FILE_WAV)

def predict_and_print(model_path, scaler_path, label):
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    features_scaled = scaler.transform([features])
    probs = model.predict_proba(features_scaled)[0]
    results = sorted(zip(model.classes_, probs), key=lambda x: x[1], reverse=True)
    print(f"=== {label} ===")
    for emotion, score in results:
        print(f"  {emotion:10s} {score*100:5.1f}%")
    print()

predict_and_print(
    os.path.join(MODELS_DIR, "audio_emotion_model.pkl"),
    os.path.join(MODELS_DIR, "audio_scaler.pkl"),
    "MODEL A (RAVDESS only, English-trained)",
)
predict_and_print(
    os.path.join(MODELS_DIR, "audio_emotion_model_v2_combined.pkl"),
    os.path.join(MODELS_DIR, "audio_scaler_v2_combined.pkl"),
    "MODEL B (RAVDESS + UrduSER, bilingual)",
)