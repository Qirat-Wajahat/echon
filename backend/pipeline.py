import librosa
import numpy as np
import joblib
from faster_whisper import WhisperModel, decode_audio
import time
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from ml.audio_features import (
    FEATURE_NAMES,
    assess_audio_quality,
    extract_variable_length_features,
)
from ml.text_emotion import analyze_text, detect_response_intent, generate_response_plan
from ml.fusion import fuse_predictions
from ml.disagreement import interpret_disagreement
from ml.llm_responder import build_llm_context, generate_reply

print("Loading models... (this happens once, when the server starts)")

# Build paths relative to THIS file's location, so it works no matter which folder you run uvicorn from
BASE_DIR = os.path.dirname(os.path.abspath(__file__))       # .../backend
PROJECT_ROOT = os.path.dirname(BASE_DIR)                     # .../Text Mining Project
MODELS_DIR = os.path.join(PROJECT_ROOT, "ml", "models")

# Audio model — Model B: bilingual (RAVDESS + UrduSER), 6 shared emotions
audio_model = joblib.load(os.path.join(MODELS_DIR, "audio_emotion_model_v2_combined.pkl"))
audio_scaler = joblib.load(os.path.join(MODELS_DIR, "audio_scaler_v2_combined.pkl"))
EXPECTED_AUDIO_LABELS = {"angry", "disgust", "fearful", "happy", "neutral", "sad"}
if audio_model.n_features_in_ != len(FEATURE_NAMES):
    raise ValueError("Audio model feature count does not match the shared feature definition.")
if audio_scaler.n_features_in_ != len(FEATURE_NAMES):
    raise ValueError("Audio scaler feature count does not match the shared feature definition.")
if set(audio_model.classes_) != EXPECTED_AUDIO_LABELS:
    raise ValueError("Audio model labels do not match the bilingual shared emotion categories.")

# The multilingual small model is substantially faster on CPU than medium and
# still supports Urdu, English, and mixed-language speech.
whisper_model = WhisperModel(
    "small",
    device="cpu",
    compute_type="int8",
    cpu_threads=max(1, min(8, os.cpu_count() or 1)),
)

print("All models loaded. Ready.")

CODE_SWITCH_PROMPT = (
    "This is a code-switched English and Urdu conversation. "
    "Preserve English words in Latin script and Urdu words in Urdu script."
)
USE_CODE_SWITCH_PROMPT = False


def detect_spoken_language(audio):
    """Choose between English and Hindustani speech.

    Spoken Urdu and Hindi are close to acoustically identical, and Whisper
    labels much real Urdu speech as Hindi (see ml/reports). Their probabilities
    are therefore pooled, and Hindustani speech is always decoded as Urdu so the
    transcript is Urdu script rather than Devanagari.
    """
    _, _, probabilities = whisper_model.detect_language(audio)
    probabilities = dict(probabilities)
    hindustani = probabilities.get("ur", 0.0) + probabilities.get("hi", 0.0)
    english = probabilities.get("en", 0.0)
    language = "ur" if hindustani >= english else "en"
    return language, max(hindustani, english) / ((hindustani + english) or 1.0)


def transcribe_audio(file_path):
    options = {
        "task": "transcribe",
        "beam_size": 1,
        "best_of": 1,
        # Re-decode at a higher temperature only when the output repeats itself
        # (compression ratio > 2.4). On held-out UrduSER speech this removed
        # repetition loops and cut mean CER from 0.81 to 0.27.
        "temperature": [0.0, 0.2, 0.4, 0.6],
        "compression_ratio_threshold": 2.4,
        "condition_on_previous_text": False,
        "vad_filter": True,
        "vad_parameters": {"min_silence_duration_ms": 500},
    }
    # Off: the prompt's effect on forced-Urdu decoding has not been measured
    # (no code-switched speech test set yet).
    if USE_CODE_SWITCH_PROMPT:
        options["initial_prompt"] = CODE_SWITCH_PROMPT
    audio = decode_audio(file_path, sampling_rate=16000)
    language, language_probability = detect_spoken_language(audio)
    segments, _ = whisper_model.transcribe(audio, language=language, **options)
    transcript = " ".join(segment.text.strip() for segment in segments).strip()

    return transcript, language, language_probability

def compute_vocal_profile(file_path, transcript, audio_quality):
    y, sr = librosa.load(file_path)  # full recording, NOT the trimmed 3s window
    duration = len(y) / sr

    if len(y) == 0 or sr == 0:
        return {
            "pitch": {"value": None, "unit": "Hz", "percent": None, "pitch_available": False},
            "energy": {"value": None, "unit": "RMS", "percent": None},
            "speech_rate": {"value": None, "unit": "wpm", "percent": None},
            "voice_variation": {"value": None, "unit": "Hz std", "percent": None, "pitch_available": False},
            "pauses": {"value": None, "unit": "% silence", "percent": None},
        }

    rms = librosa.feature.rms(y=y)[0]
    energy_raw = float(np.mean(rms))

    if audio_quality["pitch_available"]:
        f0, _, _ = librosa.pyin(
            y, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7')
        )
        valid_f0 = f0[~np.isnan(f0)]
    else:
        valid_f0 = np.array([])
    pitch_available = bool(audio_quality["pitch_available"] and len(valid_f0) > 0)
    pitch_raw = float(np.mean(valid_f0)) if pitch_available else None
    variation_raw = float(np.std(valid_f0)) if pitch_available else None

    word_count = len(transcript.split()) if transcript else 0
    speech_rate_raw = (word_count / duration * 60) if duration > 0 else 0

    silence_threshold = np.max(rms) * 0.15 if len(rms) > 0 and np.max(rms) > 0 else 0
    pause_ratio_raw = float(np.mean(rms < silence_threshold)) if len(rms) > 0 else 0

    def normalize(value, low, high):
        pct = (value - low) / (high - low) * 100
        return round(max(0, min(100, pct)), 1)

    pitch_profile = {
        "value": round(pitch_raw, 1) if pitch_raw is not None else None,
        "unit": "Hz",
        "percent": normalize(pitch_raw, 80, 300) if pitch_raw is not None else None,
        "pitch_available": pitch_available,
    }
    return {
        "pitch": pitch_profile,
        "energy": {"value": round(energy_raw, 4), "unit": "RMS", "percent": normalize(energy_raw, 0.01, 0.12)},
        "speech_rate": {"value": round(speech_rate_raw), "unit": "wpm", "percent": normalize(speech_rate_raw, 80, 200)},
        "voice_variation": {
            "value": round(variation_raw, 1) if variation_raw is not None else None,
            "unit": "Hz std",
            "percent": normalize(variation_raw, 0, 60) if variation_raw is not None else None,
            "pitch_available": pitch_available,
        },
        "pauses": {"value": round(pause_ratio_raw * 100, 1), "unit": "% silence", "percent": normalize(pause_ratio_raw, 0, 50)},
    }

def analyze(file_path: str, history: list[dict] | None = None) -> dict:
    """Runs the full pipeline on one audio file and returns a JSON-ready dict.

    `history` holds earlier chat turns, oldest first, as {"emotion", "response"}
    so the reply can react to how the conversation has been going.
    """
    t_start = time.perf_counter()

    # --- Audio quality and branch ---
    t0 = time.perf_counter()
    audio_quality = assess_audio_quality(file_path)
    audio_quality["window_count"] = 0
    audio_quality["window_strategy"] = "not_used"
    if audio_quality["reliability"] > 0 and audio_quality["pitch_available"]:
        window_features = extract_variable_length_features(file_path)
        valid_windows = [
            features for features in window_features
            if not any(value is None for value in features)
        ]
        if not valid_windows:
            audio_results = {}
            audio_quality["quality_flags"].append("feature_pitch_unavailable")
            audio_quality["pitch_available"] = False
            audio_quality["reliability"] = 0.0
        else:
            features_scaled = audio_scaler.transform(valid_windows)
            window_probs = audio_model.predict_proba(features_scaled)
            audio_probs = np.mean(window_probs, axis=0)
            audio_results = dict(zip(audio_model.classes_, [float(p) for p in audio_probs]))
            audio_quality["window_count"] = len(valid_windows)
            audio_quality["window_strategy"] = "overlap_3s_windows_1_5s_hop"
    else:
        audio_results = {}
        audio_quality["quality_flags"].append("audio_model_unreliable")
    print(f"  [timing] audio branch: {time.perf_counter() - t0:.2f}s")

    # --- Speech-to-text ---
    t0 = time.perf_counter()
    if audio_quality["available"]:
        transcript, language, language_probability = transcribe_audio(file_path)
    else:
        transcript = ""
        language = None
        language_probability = 0.0
    print(f"  [timing] transcription: {time.perf_counter() - t0:.2f}s")

    # --- Vocal profile ---
    t0 = time.perf_counter()
    vocal_profile = compute_vocal_profile(file_path, transcript, audio_quality)
    print(f"  [timing] vocal profile: {time.perf_counter() - t0:.2f}s")

    # --- Text branch ---
    t0 = time.perf_counter()
    text_analysis = analyze_text(transcript, whisper_language=language)
    text_language = text_analysis["language"]
    text_mapped = text_analysis["emotions"]
    text_top = text_analysis["top_emotion"]
    text_confidence = text_analysis["confidence"]
    print(f"  [timing] text branch: {time.perf_counter() - t0:.2f}s")

    fusion = fuse_predictions(
        audio_results,
        text_mapped,
        audio_reliability=audio_quality["reliability"],
    )
    top_emotion = fusion["final_emotion"]
    audio_top = max(audio_results, key=audio_results.get) if audio_results else None

    t0 = time.perf_counter()
    reply, interpretation = build_reply(
        transcript, text_analysis, audio_results, audio_quality, fusion, history)
    print(f"  [timing] reply ({reply['source']}): {time.perf_counter() - t0:.2f}s")

    print(f"  [timing] TOTAL: {time.perf_counter() - t_start:.2f}s")

    return {
        "transcript": transcript,
        "language": language,
        "language_probability": language_probability,
        "text_language": text_language,
        "audio_emotions": audio_results,
        "audio_top_emotion": audio_top,
        "audio_confidence": max(audio_results.values()) if audio_results else None,
        "audio_quality": audio_quality,
        "fusion_weights": fusion["fusion_weights"],
        "fusion_method": fusion["fusion_method"],
        "score_type": fusion["score_type"],
        "calibration_status": fusion["calibration_status"],
        "text_emotions": text_mapped,
        "text_top_emotion": text_top,
        "text_confidence": text_confidence,
        "text_label_policy": "surprise_and_related_labels_are_mapped_to_neutral",
        "signal_agreement": fusion["signal_agreement"],
        "conflict_type": fusion["conflict_type"],
        "conflict_strength": fusion["conflict_strength"],
        "conflict_strength_method": fusion["conflict_strength_method"],
        "fused_emotions": fusion["fused_emotions"],
        "final_emotion": top_emotion,
        "final_confidence": fusion["final_score"],
        "final_score": fusion["final_score"],
        "response": reply["response"],
        "response_strategy": reply["strategy"],
        "response_source": reply["source"],
        "text_analysis": text_analysis_summary(text_analysis),
        "disagreement": interpretation,
        "vocal_profile": vocal_profile,
    }


def text_analysis_summary(text_analysis: dict) -> dict:
    keys = ("response_language", "segments", "strength", "reliable", "secondary_emotions", "signals")
    return {key: text_analysis.get(key) for key in keys}


def build_reply(text, text_analysis, audio_results, audio_quality, fusion, history=None):
    """Interpret voice/text disagreement, plan a reply, and let the LLM phrase it
    when configured. Returns (reply, interpretation)."""
    interpretation = interpret_disagreement(
        fusion,
        audio_results,
        text_analysis["top_emotion"],
        text_analysis["strength"],
        audio_quality=audio_quality,
        history=history,
    )
    plan = generate_response_plan(
        text,
        fusion["final_emotion"],
        text_analysis["response_language"],
        history=history,
        interpretation=interpretation,
        fused_emotions=fusion["fused_emotions"],
    )
    context = build_llm_context(
        text, text_analysis, audio_results, audio_quality, fusion, interpretation,
        detect_response_intent(text), plan)
    return generate_reply(context, plan, history), interpretation


def analyze_text_message(message: str, history: list[dict] | None = None) -> dict:
    """Analyze a typed English, Urdu, Roman Urdu, Hindi, or mixed-language message."""
    text_analysis = analyze_text(message)
    fusion = fuse_predictions({}, text_analysis["emotions"], audio_reliability=0.0)
    reply, interpretation = build_reply(message, text_analysis, {}, None, fusion, history)
    return {
        "message": message,
        "language": text_analysis["language"],
        "text_emotions": text_analysis["emotions"],
        "text_top_emotion": text_analysis["top_emotion"],
        "text_confidence": text_analysis["confidence"],
        "score_type": fusion["score_type"],
        "calibration_status": fusion["calibration_status"],
        "signal_agreement": fusion["signal_agreement"],
        "conflict_type": fusion["conflict_type"],
        "conflict_strength": fusion["conflict_strength"],
        "conflict_strength_method": fusion["conflict_strength_method"],
        "response": reply["response"],
        "response_strategy": reply["strategy"],
        "response_source": reply["source"],
        "text_analysis": text_analysis_summary(text_analysis),
        "disagreement": interpretation,
    }
