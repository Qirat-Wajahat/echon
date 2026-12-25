import os
import sys
import tempfile
import time
import wave

import librosa
import numpy as np
from faster_whisper import WhisperModel, decode_audio

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from ml.audio_features import assess_audio_quality, pitch_track
from ml.voice_emotion import SAMPLE_RATE, VoiceEmotionModel
from ml.mixed_script import recover_english_words
from ml.spoken_english import is_all_english
from ml.whisper_codeswitch import CODE_SWITCH_PROMPT, CODE_SWITCH_STRATEGY, DECODE_OPTIONS
from ml.dialogue import detect_dialogue_act
from ml.feelings import choose_feeling
from ml.text_emotion import analyze_text, detect_response_intent, generate_response_plan
from ml.fusion import fuse_predictions
from ml.disagreement import interpret_disagreement
from ml.llm_responder import build_llm_context, generate_reply, llm_status
from ml import groq_asr

print("Loading models... (this happens once, when the server starts)")

# Build paths relative to THIS file's location, so it works no matter which folder you run uvicorn from
BASE_DIR = os.path.dirname(os.path.abspath(__file__))       # .../backend
PROJECT_ROOT = os.path.dirname(BASE_DIR)                     # .../Text Mining Project

# Voice emotion: a classifier on top of the Whisper encoder loaded below, so
# it needs no second speech model (ml/voice_emotion.py).
voice_model = VoiceEmotionModel()

# The multilingual small model is substantially faster on CPU than medium and
# still supports Urdu, English, and mixed-language speech.
whisper_model = WhisperModel(
    "small",
    device="cpu",
    compute_type="int8",
    cpu_threads=max(1, min(8, os.cpu_count() or 1)),
)

# Whisper small trained further on Urdu (ml/scripts/download_urdu_speech_model.py).
# On UrduSER recordings it gets far fewer words wrong than plain Whisper small
# (ml/reports/urdu_asr_eval.json). It only turns Urdu into text: the
# language is still detected, and the voice still read, by the model above.
URDU_ASR_DIR = os.getenv("ECHON_URDU_ASR_DIR") or os.path.join(PROJECT_ROOT, "ml", "models", "urdu_speech")
urdu_whisper_model = None
if os.path.exists(os.path.join(URDU_ASR_DIR, "model.bin")):
    urdu_whisper_model = WhisperModel(
        URDU_ASR_DIR,
        device="cpu",
        compute_type="int8",
        cpu_threads=max(1, min(8, os.cpu_count() or 1)),
    )

print("All models loaded. Ready.")

# ECHON language policy for speech: English, Urdu, and English–Urdu
# code-switching. Hindi is NOT supported. Whisper's "hi" (and any other
# unsupported label) is never reinterpreted as Urdu and never triggers an
# automatic Urdu re-decode; the transcript is withheld and flagged instead.
SUPPORTED_SPEECH_LANGUAGES = {"en", "ur"}
# What the user can say they spoke: English, Urdu, or Urdu mixed with English
# ("mixed" is decoded as Urdu with the code-switch prompt).
USER_SPOKEN_LANGUAGES = {"en", "ur", "mixed"}
# Below this combined P(en) + P(ur), Whisper is not confident the speech is a
# supported language, so the language is marked uncertain rather than guessed.
MIN_SUPPORTED_LANGUAGE_PROBABILITY = 0.5
# The code-switch decode for "Urdu + English" (ml/whisper_codeswitch.py). Set
# ECHON_CODESWITCH_PROMPT=0 to fall back to the plain forced-Urdu decode.
CODE_SWITCH_ENABLED = os.getenv("ECHON_CODESWITCH_PROMPT", "1") != "0"
# The on-device model (loaded above): always used for automatic detection,
# and for a chosen language whenever Groq speech-to-text is off or unavailable.
LOCAL_ASR_ENGINE = "local_whisper_small"
URDU_ASR_ENGINE = "local_whisper_small_urdu"
# Whisper's own average log-probability below which a segment is flagged as
# uncertain (Whisper's internal fallback threshold is -1.0).
LOW_LOGPROB = -1.0
# Mean (1 - no_speech_prob) below which a transcript is treated as unreliable
# (the same threshold the Groq context has always used).
MIN_TRANSCRIPT_CONFIDENCE = 0.5


def detect_spoken_language(audio):
    """Detect the dominant Whisper language without forcing it on the decode."""
    _, _, probabilities = whisper_model.detect_language(audio)
    probabilities = dict(probabilities)
    detected = max(probabilities, key=probabilities.get)
    probability = float(probabilities.get(detected, 0.0))
    return detected, probability


def has_devanagari(text):
    return any("\u0900" <= character <= "\u097f" for character in text or "")


def normalize_spoken_language(value):
    """User-declared spoken language: "en", "ur", "mixed", or None for automatic."""
    value = (value or "").strip().lower()
    return value if value in USER_SPOKEN_LANGUAGES else None


def assess_speech_language(detected, all_probabilities=None):
    """Decide whether Whisper's automatic detection is a supported language.

    Returns (application_language, reason); application_language is "en",
    "ur", or "uncertain". "hi" is never mapped to "ur": spoken Hindi and Urdu
    are acoustically very close and Whisper small cannot reliably tell them
    apart, so a Hindi detection is reported as uncertain, not guessed.
    """
    if detected not in SUPPORTED_SPEECH_LANGUAGES:
        return "uncertain", f"unsupported_detection_{detected or 'none'}"
    if all_probabilities:
        probabilities = dict(all_probabilities)
        supported_mass = sum(probabilities.get(code, 0.0) for code in SUPPORTED_SPEECH_LANGUAGES)
        if supported_mass < MIN_SUPPORTED_LANGUAGE_PROBABILITY:
            return "uncertain", "low_supported_language_probability"
    return detected, "supported_detection"


def transcribe_audio(file_path, return_stages=False, spoken_language=None):
    """Transcribe speech under ECHON's English/Urdu language policy.

    spoken_language is "en", "ur" (Urdu only) or "mixed" (Urdu with English
    words) when the user explicitly chose the language they spoke, or None for
    automatic detection. A user choice is the only way a decode language is
    forced, and its output is still rejected if it contains Devanagari.
    """
    # Shared with ml/scripts/eval_codeswitch_asr.py so the evaluation measures
    # exactly what runs here (see ml/whisper_codeswitch.py for the reasons).
    options = dict(DECODE_OPTIONS)
    spoken_language = normalize_spoken_language(spoken_language)
    # Which speech-to-text model produced the transcript, and why Groq was not
    # used when it is configured (see ml/groq_asr.py).
    asr = {"engine": LOCAL_ASR_ENGINE, "groq_unavailable": None}

    if spoken_language:
        # The user declared the language; Whisper is not asked to guess it.
        audio = None
        decode_strategy = f"user_selected_{spoken_language}"
        forced = "ur" if spoken_language == "mixed" else spoken_language
        if spoken_language == "mixed":
            audio = decode_audio(file_path, sampling_rate=16000)
            if is_all_english(whisper_model, audio):
                # Written down as Urdu, a fully English sentence loses its words.
                forced = "en"
                decode_strategy = "user_selected_mixed_all_english"
        if decode_strategy == "user_selected_mixed" and CODE_SWITCH_ENABLED:
            # "Urdu + English": Urdu decoding with a code-switched style prompt,
            # so English words are more likely to stay in Latin script. "Urdu"
            # alone is a plain Urdu decode.
            options["initial_prompt"] = CODE_SWITCH_PROMPT
        segments = None
        if spoken_language == "ur" and urdu_whisper_model is not None:
            segments, info = transcribe_urdu(decode_audio(file_path, sampling_rate=16000))
            asr["engine"] = URDU_ASR_ENGINE
        elif groq_asr.groq_asr_status()["enabled"]:
            # Groq's larger Whisper is used only for a language the user chose;
            # any failure or rate limit falls back to the local decode below.
            try:
                segments, info = groq_asr.transcribe(file_path, forced, options.get("initial_prompt"))
                asr["engine"] = f"groq_{groq_asr.asr_model()}"
            except groq_asr.GroqASRUnavailable as reason:
                asr["groq_unavailable"] = str(reason)
                print(f"[transcription] Groq speech-to-text unavailable ({reason}); using local Whisper small")
        if segments is None:
            if audio is None:
                audio = decode_audio(file_path, sampling_rate=16000)
            segments, info = whisper_model.transcribe(audio, language=forced, **options)
        raw_detected_language = None
        application_language = forced
        language_reason = "user_selected"
    else:
        # Whisper's multilingual automatic decoding. Passing a whole recording
        # as language="ur" restricts all English words to the Urdu decode path
        # and can transliterate them as Urdu script. There is deliberately no
        # automatic Urdu re-decode when Whisper detects "hi" or another
        # unsupported language.
        audio = decode_audio(file_path, sampling_rate=16000)
        segments, info = whisper_model.transcribe(audio, **options)
        raw_detected_language = info.language
        decode_strategy = "automatic"
        application_language, language_reason = assess_speech_language(
            info.language, getattr(info, "all_language_probs", None))
        if application_language == "ur" and urdu_whisper_model is not None:
            # Whisper itself heard Urdu. Its own words have not been decoded yet
            # (`segments` is lazy), so only the better model does that work.
            segments, _ = transcribe_urdu(audio)
            asr["engine"] = URDU_ASR_ENGINE
    final_segments = list(segments)
    language_probability = info.language_probability
    raw_transcript = " ".join(segment.text.strip() for segment in final_segments).strip()
    selected_transcript = raw_transcript

    decode_language = info.language
    segment_details = [
        {
            "text": segment.text.strip(),
            "start": getattr(segment, "start", None),
            "end": getattr(segment, "end", None),
            "no_speech_prob": getattr(segment, "no_speech_prob", None),
            "avg_logprob": getattr(segment, "avg_logprob", None),
            "compression_ratio": getattr(segment, "compression_ratio", None),
        }
        for segment in final_segments
    ]
    confidence_values = [
        1.0 - float(segment["no_speech_prob"])
        for segment in segment_details
        if segment["no_speech_prob"] is not None
    ]
    transcription_confidence = (
        sum(confidence_values) / len(confidence_values)
        if confidence_values else None
    )
    if has_devanagari(selected_transcript):
        # Devanagari is Hindi script: never shown, converted, or analysed as Urdu.
        application_language = "unsupported"
        decode_strategy = f"{decode_strategy}_devanagari_rejected"
        language_reason = "devanagari_output"
        transcript = ""
        print("[transcription] Devanagari output rejected; transcript withheld")
    elif application_language == "uncertain":
        # No Urdu re-decode and no relabelling: the transcript is withheld so
        # unconfirmed speech never enters the text-emotion pipeline or Groq.
        decode_strategy = "automatic_language_uncertain"
        transcript = ""
        print(f"[transcription] language not confirmed ({language_reason}); transcript withheld")
    else:
        transcript = recover_english_words(selected_transcript, transcription_confidence)

    if return_stages:
        return (
            transcript,
            application_language,
            language_probability,
            raw_transcript,
            decode_language,
            decode_strategy,
            segment_details,
            transcription_confidence,
            selected_transcript,
            raw_detected_language,
            language_reason,
            asr,
        )
    return transcript, application_language, language_probability


def transcribe_urdu(audio):
    """Urdu speech to text with the Urdu-trained model. Weighing several wordings
    (beam search) made no difference on 120 recordings, so it takes one pass."""
    return urdu_whisper_model.transcribe(audio, language="ur", **DECODE_OPTIONS)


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
        f0 = pitch_track(file_path)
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


def analyze_audio_branch(file_path, audio_quality):
    """How the voice sounds: emotion scores from the voice model, or {} when the
    recording is too poor to read."""
    t0 = time.perf_counter()
    audio_quality["window_count"] = 0
    audio_quality["window_strategy"] = "not_used"
    if audio_quality["reliability"] > 0 and audio_quality["pitch_available"]:
        speech = librosa.effects.trim(decode_audio(file_path, sampling_rate=SAMPLE_RATE), top_db=35)[0]
        audio_results, count = voice_model.predict(whisper_model, speech)
        audio_quality["window_count"] = count
        audio_quality["window_strategy"] = "loudness_weighted_6s_windows"
    else:
        audio_results = {}
        audio_quality["quality_flags"].append("audio_model_unreliable")
    return audio_results, time.perf_counter() - t0


def transcribe_branch(file_path, available, spoken_language=None):
    """Run transcription independently from the audio-emotion branch."""
    t0 = time.perf_counter()
    if available:
        (
            transcript,
            language,
            language_probability,
            raw_transcript,
            decode_language,
            decode_strategy,
            segment_details,
            transcription_confidence,
            selected_transcript,
            raw_detected_language,
            language_reason,
            asr,
        ) = transcribe_audio(file_path, return_stages=True, spoken_language=spoken_language)
    else:
        transcript = ""
        language = None
        language_probability = 0.0
        raw_transcript = ""
        decode_language = None
        decode_strategy = "audio_unavailable"
        segment_details = []
        transcription_confidence = None
        selected_transcript = ""
        raw_detected_language = None
        language_reason = "audio_unavailable"
        asr = {"engine": None, "groq_unavailable": None}
    # Unsupported or unconfirmed output is withheld from every transcript
    # field, so Devanagari is never returned or displayed as Urdu.
    withheld = language in {"uncertain", "unsupported"}
    codeswitch = decode_strategy == "user_selected_mixed" and CODE_SWITCH_ENABLED
    stages = {
        "raw_transcript": "" if withheld else raw_transcript,
        "selected_transcript": "" if withheld else selected_transcript,
        "postprocessed_transcript": transcript,
        "detected_language": language,
        "raw_detected_language": raw_detected_language,
        "decode_language": decode_language,
        "decode_strategy": decode_strategy,
        "language_status": language_reason,
        "segments": [] if withheld else segment_details,
        "confidence": transcription_confidence,
        # Additions (backward compatible): which decode path ran, and the
        # segments Whisper itself was unsure about, so uncertain words are
        # reported instead of being presented as certain.
        "decode_path": CODE_SWITCH_STRATEGY if codeswitch else "standard",
        "asr_engine": asr["engine"],
        "asr_groq_unavailable": asr["groq_unavailable"],
        "uncertain_segments": [] if withheld else [
            index for index, segment in enumerate(segment_details)
            if (segment.get("avg_logprob") is not None and segment["avg_logprob"] < LOW_LOGPROB)
            or (segment.get("no_speech_prob") is not None and segment["no_speech_prob"] > 0.6)],
    }
    return (
        transcript,
        language,
        language_probability,
        stages,
        time.perf_counter() - t0,
    )


def print_fusion_diagnostic(diagnostic):
    """Print the fusion arithmetic for the same request already held in memory."""
    labels = ("angry", "disgust", "fearful", "happy", "neutral", "sad")
    display_names = {
        "angry": "Angry",
        "disgust": "Disgust",
        "fearful": "Fearful",
        "happy": "Happy",
        "neutral": "Neutral",
        "sad": "Sad",
    }
    available = diagnostic.get("available") or {}
    audio_available = available.get("audio", False)
    text_available = available.get("text", False)
    raw_weights = diagnostic.get("raw_weights") or {}
    normalized_weights = diagnostic.get("normalized_weights") or {}
    audio_scores = diagnostic.get("audio_scores")
    text_scores = diagnostic.get("text_scores")
    audio_contributions = diagnostic.get("audio_contributions") or {}
    text_contributions = diagnostic.get("text_contributions") or {}
    fused_scores = diagnostic.get("fused_scores") or {}

    def percent(value):
        return "Unavailable" if value is None else f"{value * 100:.2f}%"

    print("\n[EMOTION FUSION DIAGNOSTIC]")
    print("\n[AUDIO SCORES]")
    for label in labels:
        value = audio_scores.get(label) if audio_available and audio_scores else None
        print(f"{display_names[label]}: {percent(value)}")

    print("\n[TEXT SCORES]")
    for label in labels:
        value = text_scores.get(label) if text_available and text_scores else None
        print(f"{display_names[label]}: {percent(value)}")

    print("\n[FUSION WEIGHTS]")
    raw_audio = raw_weights.get("audio")
    normalized_audio = normalized_weights.get("audio")
    raw_text = raw_weights.get("text")
    normalized_text = normalized_weights.get("text")
    print(
        f"Audio: raw {percent(raw_audio)}, normalized {percent(normalized_audio)}"
    )
    print(
        f"Text: raw {percent(raw_text)}, normalized {percent(normalized_text)}"
    )
    if diagnostic.get("balanced"):
        temperatures = diagnostic.get("temperatures") or {}
        print(f"Confidence balancing: audio T={temperatures.get('audio')}, "
              f"text T={temperatures.get('text')} (contributions use the balanced scores)")

    print("\n[CONTRIBUTIONS AND FUSED SCORES]")
    print("Emotion | Audio | Text | Audio Contribution | Text Contribution | Fused")
    for label in labels:
        audio_score = audio_scores.get(label) if audio_available and audio_scores else None
        text_score = text_scores.get(label) if text_available and text_scores else None
        audio_contribution = (
            audio_contributions.get(label) if audio_available else None
        )
        text_contribution = (
            text_contributions.get(label) if text_available else None
        )
        fused_score = fused_scores.get(label)
        print(
            f"{display_names[label]} | {percent(audio_score)} | {percent(text_score)} "
            f"| {percent(audio_contribution)} | {percent(text_contribution)} "
            f"| {percent(fused_score)}"
        )

    highest = diagnostic.get("highest")
    second = diagnostic.get("second_highest")
    margin = diagnostic.get("margin")
    print("\n[FINAL RESULT]")
    print(
        "Highest emotion: "
        + (
            f"{highest['emotion']} ({percent(highest['score'])})"
            if highest else "Unavailable"
        )
    )
    print(
        "Second-highest emotion: "
        + (
            f"{second['emotion']} ({percent(second['score'])})"
            if second else "Unavailable"
        )
    )
    print(f"Score margin: {percent(margin)}")


def warm_up() -> None:
    """Do the slow first-time work of a voice message (mostly compiling the
    pitch tracker) when the server starts, not when someone talks.
    A made-up tone is used; nothing is kept and nothing is sent anywhere."""
    path = None
    try:
        t = np.arange(int(1.6 * 16000)) / 16000
        tone = sum(np.sin(2 * np.pi * 140 * k * t) / k for k in range(1, 8)) * (0.6 + 0.4 * np.sin(2 * np.pi * 4 * t))
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as handle:
            path = handle.name
        with wave.open(path, "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(16000)
            out.writeframes((tone / np.abs(tone).max() * 12000).astype(np.int16).tobytes())
        t0 = time.perf_counter()
        quality = assess_audio_quality(path)
        analyze_audio_branch(path, quality)
        compute_vocal_profile(path, "", quality)
        print(f"  [timing] voice warm-up: {time.perf_counter() - t0:.2f}s")
    except Exception as error:  # a slow first message is better than no server
        print(f"  [warm-up] skipped: {type(error).__name__}: {error}")
    finally:
        if path and os.path.exists(path):
            os.remove(path)


def text_language_hint(transcript: str, language: str, decode_strategy: str) -> str | None:
    """The speech language passed on to the text reader. "Urdu + English" does
    not say which of the two a sentence is in, and Urdu comes out in Urdu script
    there, so an all-English sentence ("Let's talk freely.") must not be taken
    for Roman Urdu."""
    if transcript.strip() and str(decode_strategy).startswith("user_selected_mixed"):
        return None
    return language


def analyze(file_path: str, history: list[dict] | None = None,
            spoken_language: str | None = None, face: dict | None = None) -> dict:
    """Runs the full pipeline on one audio file and returns a JSON-ready dict.

    `history` holds earlier chat turns, oldest first, as {"emotion", "response"}
    so the reply can react to how the conversation has been going.
    `spoken_language` is the user's explicit choice ("en", "ur" or "mixed"), or None.
    `face` is the browser's expression summary (see face_signal), or None.
    """
    t_start = time.perf_counter()

    # --- Audio quality and branch ---
    t0 = time.perf_counter()
    audio_quality = assess_audio_quality(file_path)
    print(f"  [timing] audio quality: {time.perf_counter() - t0:.2f}s")

    audio_results, audio_elapsed = analyze_audio_branch(file_path, audio_quality)
    (
        transcript,
        language,
        language_probability,
        transcription_stages,
        transcription_elapsed,
    ) = transcribe_branch(file_path, audio_quality["available"], spoken_language)
    print(f"  [timing] audio branch: {audio_elapsed:.2f}s")
    print(f"  [timing] transcription: {transcription_elapsed:.2f}s")

    print(
        "  [whisper transcription] "
        f"raw={ascii(transcription_stages['raw_transcript'])} "
        f"| detected={transcription_stages['detected_language']} "
        f"| raw_detected={transcription_stages['raw_detected_language']} "
        f"| strategy={transcription_stages['decode_strategy']} "
        f"| confidence={transcription_stages['confidence']} "
        f"| final={ascii(transcript)}"
    )

    # --- Vocal profile ---
    t0 = time.perf_counter()
    vocal_profile = compute_vocal_profile(file_path, transcript, audio_quality)
    print(f"  [timing] vocal profile: {time.perf_counter() - t0:.2f}s")

    # --- Text branch ---
    t0 = time.perf_counter()
    dialogue = None
    if language in {"uncertain", "unsupported"}:
        # Unsupported (Devanagari) or unconfirmed speech never enters the
        # text-emotion pipeline, and is never sent to Groq (see NEVER_LLM).
        text_analysis = rejected_text_analysis(language)
    else:
        dialogue = detect_dialogue_act(transcript, history) if transcript.strip() else None
        text_analysis = analyze_text(
            transcript, dialogue=dialogue,
            whisper_language=text_language_hint(transcript, language, transcription_stages["decode_strategy"]))
    text_language = text_analysis["language"]
    text_mapped = text_analysis["emotions"]
    text_top = text_analysis["top_emotion"]
    text_confidence = text_analysis["confidence"]
    print(f"  [timing] text branch: {time.perf_counter() - t0:.2f}s")

    fusion = fuse_predictions(
        audio_results,
        text_mapped,
        audio_reliability=audio_quality["reliability"],
        **face_signal(face),
    )
    print(
        "  [emotion probabilities] "
        + " | ".join(
            f"{emotion}: {fusion['fused_emotions'].get(emotion, 0.0) * 100:.1f}%"
            for emotion in ("angry", "disgust", "fearful", "happy", "neutral", "sad")
        )
    )
    print_fusion_diagnostic(fusion["fusion_diagnostic"])
    top_emotion = fusion["final_emotion"]
    audio_top = max(audio_results, key=audio_results.get) if audio_results else None

    t0 = time.perf_counter()
    feeling = finer_feeling(text_analysis, fusion, face)
    reply, interpretation = build_reply(
        transcript, text_analysis, audio_results, audio_quality, fusion, history,
        transcription_stages=transcription_stages, dialogue=dialogue, feeling=feeling)
    print(f"  [timing] reply ({reply['source']}): {time.perf_counter() - t0:.2f}s")

    print(f"  [timing] TOTAL: {time.perf_counter() - t_start:.2f}s")
    status = speech_status(language, transcript, audio_quality, transcription_stages)
    print(f"  [speech] status={status} duration={audio_quality.get('duration_seconds')}s "
          f"flags={audio_quality.get('quality_flags')} segments={len(transcription_stages['segments'])} "
          f"transcript_chars={len(transcript)}")

    return {
        "speech_status": status,
        "conversation": dialogue_summary(dialogue),
        "transcript": transcript,
        "language": language,
        "language_probability": language_probability,
        "whisper_raw_transcript": transcription_stages["raw_transcript"],
        "whisper_selected_transcript": transcription_stages["selected_transcript"],
        "transcription_postprocessed_transcript": transcription_stages["postprocessed_transcript"],
        "whisper_detected_language": transcription_stages["detected_language"],
        "whisper_raw_detected_language": transcription_stages["raw_detected_language"],
        "whisper_decode_language": transcription_stages["decode_language"],
        "transcription_decode_strategy": transcription_stages["decode_strategy"],
        "transcription_language_status": transcription_stages["language_status"],
        "spoken_language_selected": normalize_spoken_language(spoken_language),
        "whisper_segments": transcription_stages["segments"],
        "transcription_confidence": transcription_stages["confidence"],
        "transcription_engine": transcription_stages.get("asr_engine"),
        "text_language": text_language,
        "audio_emotions": audio_results,
        "audio_top_emotion": audio_top,
        "audio_confidence": max(audio_results.values()) if audio_results else None,
        "audio_quality": audio_quality,
        "fusion_weights": fusion["fusion_weights"],
        "fusion_diagnostic": fusion["fusion_diagnostic"],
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
        "face": face_summary(face, fusion),
        "final_emotion": top_emotion,
        "feeling": feeling,
        "final_confidence": fusion["final_score"],
        "final_score": fusion["final_score"],
        "response": reply["response"],
        "response_strategy": reply["strategy"],
        "response_source": reply["source"],
        "response_generation": reply.get("generation"),
        "reply_emotion": reply["reply_emotion"],
        "text_analysis": text_analysis_summary(text_analysis),
        "disagreement": interpretation,
        "vocal_profile": vocal_profile,
    }


def speech_status(language, transcript, audio_quality, stages) -> str:
    """Why a recording did or did not produce a transcript, for the frontend.

    ok                      transcript available
    unsupported_language    detection pointed to an unsupported language
                            (Whisper "hi" / Devanagari output); the transcript
                            was withheld because Hindi is not supported
    language_not_confirmed  English or Urdu could not be confirmed; withheld
    no_speech               silent, empty, or nothing transcribable
    """
    if transcript.strip():
        return "ok"
    if language == "unsupported":
        return "unsupported_language"
    if language == "uncertain":
        return "language_not_confirmed"
    return "no_speech"


def dialogue_summary(dialogue: dict | None) -> dict | None:
    if not dialogue:
        return None
    keys = ("act", "intent", "relation", "refers_to_previous", "physical_states", "shared_topic_words")
    return {key: dialogue.get(key) for key in keys}


def rejected_text_analysis(language: str) -> dict:
    """Empty text reading for speech that is unsupported or not confirmed."""
    return {
        "language": language,
        "response_language": language,
        "segments": [],
        "emotions": {},
        "top_emotion": None,
        "confidence": None,
        "strength": None,
        "reliable": False,
        "uncertain": True,
        "evidence": "none",
        "secondary_emotions": [],
        "signals": [],
        "model_labels": [],
    }


def text_analysis_summary(text_analysis: dict) -> dict:
    keys = ("response_language", "segments", "strength", "reliable", "uncertain", "evidence", "emotion_support",
            "secondary_emotions", "signals", "model_labels")
    return {key: text_analysis.get(key) for key in keys}


def transcript_is_uncertain(text, transcription_stages):
    """True when a voice transcript should not be answered as if it were
    certain: Whisper's speech confidence is low, or at least half of the
    segments are flagged uncertain (low avg_logprob or high no_speech_prob).
    Typed messages (no transcription stages) are never uncertain."""
    if not transcription_stages or not (text or "").strip():
        return False
    confidence = transcription_stages.get("confidence")
    if confidence is not None and confidence < MIN_TRANSCRIPT_CONFIDENCE:
        return True
    segments = transcription_stages.get("segments") or []
    uncertain = transcription_stages.get("uncertain_segments") or []
    return bool(segments) and len(uncertain) * 2 >= len(segments)


def build_reply(text, text_analysis, audio_results, audio_quality, fusion, history=None,
                transcription_stages=None, dialogue=None, feeling=None):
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
    # The text evidence check applies only when the reply's emotion is the
    # text reading and the voice does not independently agree with it.
    audio_top = max(audio_results, key=audio_results.get) if audio_results else None
    text_led = fusion["final_emotion"] == text_analysis["top_emotion"] and audio_top != fusion["final_emotion"]
    # Unclear speech. Mixed Urdu-English speech is often partly misheard
    # (English words written in Urdu letters), so when Groq is on it first
    # tries to make sense of the words from the conversation, told that the
    # transcript is unreliable. The fixed "please say that again" reply is the
    # fallback when no model answers, or the only option with Groq off.
    uncertain = transcript_is_uncertain(text, transcription_stages)
    let_model_try = uncertain and llm_status()["enabled"]

    def plan_reply(ask_to_repeat):
        return generate_response_plan(
            text,
            fusion["final_emotion"],
            text_analysis["response_language"],
            history=history,
            interpretation=interpretation,
            fused_emotions=fusion["fused_emotions"],
            dialogue=dialogue,
            text_uncertain=bool(text_analysis.get("uncertain")),
            emotion_support=text_analysis.get("emotion_support") if text_led else None,
            transcript_uncertain=ask_to_repeat,
            feeling=feeling,
        )

    plan = plan_reply(uncertain and not let_model_try)
    context = build_llm_context(
        text, text_analysis, audio_results, audio_quality, fusion, interpretation,
        detect_response_intent(text), plan, transcription=transcription_stages, dialogue=dialogue,
        history=history, feeling=feeling)
    reply = generate_reply(context, plan, history)
    if let_model_try and reply["source"] != "llm":
        clarify = plan_reply(True)
        reply = {**reply, "response": clarify["response"], "strategy": clarify["strategy"]}
    # The emotion the reply acted on; the frontend keeps it in the history.
    reply = {**reply, "reply_emotion": plan.get("reply_emotion", fusion["final_emotion"])}
    return reply, interpretation


# Expression readings with fewer frames than this are proportionally less trusted.
FULL_TRUST_FACE_FRAMES = 15


def face_signal(face: dict | None) -> dict:
    """fuse_predictions() arguments for the browser's expression summary:
    {"emotions": six scores, "frames": count, "coverage": share of the time a
    face was visible}. Empty when the camera was off."""
    if not face:
        return {}
    return {"face_scores": face["emotions"],
            "face_reliability": face["coverage"] * min(1.0, face["frames"] / FULL_TRUST_FACE_FRAMES)}


def face_summary(face: dict | None, fusion: dict) -> dict | None:
    if not face or "face_top_emotion" not in fusion:
        return None
    return {"emotions": face["emotions"], "top_emotion": fusion["face_top_emotion"],
            "confidence": fusion["face_confidence"], "agrees": fusion["face_agrees"],
            "coverage": face["coverage"], "frames": face["frames"]}


def finer_feeling(text_analysis: dict, fusion: dict, face: dict | None) -> dict | None:
    """The finer feeling behind the combined emotion (ml/feelings.py), or None."""
    feelings = text_analysis.get("feelings") or {}
    return choose_feeling(fusion["final_emotion"], feelings.get("words", []), feelings.get("model", []),
                          (face or {}).get("surprise", 0.0))


def analyze_text_message(message: str, history: list[dict] | None = None, face: dict | None = None) -> dict:
    """Analyze typed English, Urdu script, Roman Urdu, or English–Urdu mixed
    text. Devanagari (Hindi) is labelled unsupported and gets a fixed reply."""
    dialogue = detect_dialogue_act(message, history)
    text_analysis = analyze_text(message, dialogue=dialogue)
    if text_analysis["language"] not in {"english", "urdu", "roman_urdu", "code_switched"}:
        dialogue = None
    fusion = fuse_predictions({}, text_analysis["emotions"], audio_reliability=0.0, **face_signal(face))
    feeling = finer_feeling(text_analysis, fusion, face)
    reply, interpretation = build_reply(message, text_analysis, {}, None, fusion, history,
                                        dialogue=dialogue, feeling=feeling)
    return {
        "message": message,
        "conversation": dialogue_summary(dialogue),
        "language": text_analysis["language"],
        "face": face_summary(face, fusion),
        "fused_emotions": fusion["fused_emotions"],
        "final_emotion": fusion["final_emotion"],
        "feeling": feeling,
        "final_confidence": fusion["final_score"],
        "text_emotions": text_analysis["emotions"],
        "text_top_emotion": text_analysis["top_emotion"],
        "text_confidence": text_analysis["confidence"],
        "fusion_diagnostic": fusion["fusion_diagnostic"],
        "score_type": fusion["score_type"],
        "calibration_status": fusion["calibration_status"],
        "signal_agreement": fusion["signal_agreement"],
        "conflict_type": fusion["conflict_type"],
        "conflict_strength": fusion["conflict_strength"],
        "conflict_strength_method": fusion["conflict_strength_method"],
        "response": reply["response"],
        "response_strategy": reply["strategy"],
        "response_source": reply["source"],
        "response_generation": reply.get("generation"),
        "reply_emotion": reply["reply_emotion"],
        "text_analysis": text_analysis_summary(text_analysis),
        "disagreement": interpretation,
    }
