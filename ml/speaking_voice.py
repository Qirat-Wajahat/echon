"""ECHON's own speaking voice.

Kokoro-82M (Apache-2.0) runs on this server's CPU, so replies are never sent
anywhere to be spoken. ECHON's voice is its own: a blend of several of Kokoro's
licensed studio voices, not a copy of any person. Delivery follows the mood of
the moment - a little slower and softer when someone is sad or frightened,
brighter when they are happy.

Set-up: python ml/scripts/download_voice_model.py (about 200 MB, once). Without
the files, or with ECHON_TTS_ENABLED=0, the app uses the browser's own voice.
"""

import io
import logging
import os
import re
import threading
from collections import OrderedDict

import numpy as np

from ml import roman_speech

logger = logging.getLogger("echon.voice")

MODEL_DIR = os.getenv("ECHON_TTS_DIR") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "models", "speaking_voice")
# The half-precision file is larger than the int8 one but about three times
# faster on a CPU (measured 2026-12-25: 7.4 s of speech in 3.5 s, against 11.9 s).
MODEL_FILE, VOICES_FILE = "kokoro-v1.0.fp16.onnx", "voices-v1.0.bin"
MAX_CHARS = 700
CACHE_ITEMS = 48

# The blend that makes ECHON's voice, per script.
VOICE_BLEND = {
    "en": {"af_heart": 0.6, "af_bella": 0.25, "af_nicole": 0.15},
    "ur": {"hf_alpha": 0.65, "hf_beta": 0.35},
}
# Kokoro has no Urdu voice, but spoken Urdu and Hindi share their sounds: Urdu
# text gets *Urdu* pronunciation from eSpeak and is voiced by the Hindi voices.
PHONEME_LANGUAGE = {"en": "en-us", "ur": "ur"}
MOOD_SPEED = {"happy": 1.06, "neutral": 1.0, "sad": 0.9, "fearful": 0.91, "angry": 0.95, "disgust": 0.98}

URDU_SCRIPT = re.compile(r"[\u0600-\u06ff]")
RUNS = re.compile(r"[\u0600-\u06ff][\u0600-\u06ff\s\d،۔؟!,.]*|[^\u0600-\u06ff]+")
EMOJI = re.compile(r"[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]")

_lock = threading.Lock()
_engine = None
_styles: dict = {}
_cache: "OrderedDict[tuple, bytes]" = OrderedDict()


def voice_status() -> dict:
    if os.getenv("ECHON_TTS_ENABLED", "1") == "0":
        return {"enabled": False, "reason": "ECHON_TTS_ENABLED is 0"}
    if not all(os.path.exists(os.path.join(MODEL_DIR, name)) for name in (MODEL_FILE, VOICES_FILE)):
        return {"enabled": False, "reason": "voice files are not installed (ml/scripts/download_voice_model.py)"}
    try:
        import kokoro_onnx  # noqa: F401
    except ImportError:
        return {"enabled": False, "reason": "kokoro-onnx is not installed"}
    return {"enabled": True, "reason": "ready"}


def _load():
    global _engine
    if _engine is None:
        import onnxruntime
        from kokoro_onnx import Kokoro
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = max(1, min(4, os.cpu_count() or 1))
        session = onnxruntime.InferenceSession(
            os.path.join(MODEL_DIR, MODEL_FILE), options, providers=["CPUExecutionProvider"])
        _engine = Kokoro.from_session(session, os.path.join(MODEL_DIR, VOICES_FILE))
        for script, blend in VOICE_BLEND.items():
            _styles[script] = sum(_engine.get_voice_style(name) * share for name, share in blend.items())
    return _engine


def warm_up() -> None:
    """Load the voice before anyone needs it; the first use is the slow one."""
    try:
        if voice_status()["enabled"]:
            speak("Hi there.", "english")
            speak("جی ہاں۔", "urdu")
    except Exception:  # speaking is optional: the browser's own voice takes over
        logging.getLogger("echon.speech").exception("speaking voice could not be warmed up")


def speakable(text: str) -> str:
    """The reply as it should be read aloud: no emoji or stray symbols."""
    text = EMOJI.sub("", text or "")
    text = re.sub(r"[*_#`~<>|\[\]{}]", " ", text)
    text = re.sub(r"\b1122\b", "11 22", text)  # "Rescue eleven twenty-two", as people say it
    return re.sub(r"\s+", " ", text).strip()[:MAX_CHARS]


def script_runs(text: str) -> list[tuple[str, str]]:
    """Split mixed text into ("ur"|"en", text) runs, by script."""
    return [("ur" if URDU_SCRIPT.search(match.group()) else "en", match.group().strip())
            for match in RUNS.finditer(text) if match.group().strip()]


def prepare(text: str, language: str) -> list[tuple[str, str]]:
    """The reply as (route, piece) runs: "ur" and "en" are pronounced by
    eSpeak's rules for that language, "ipa" pieces are already sounds."""
    text = speakable(text)
    if not re.search(r"\w", text):
        return []
    if language in {"roman_urdu", "code_switched_roman"} and not URDU_SCRIPT.search(text):
        return roman_speech.routes(text, mixed=language != "roman_urdu")
    return script_runs(text)


def voice_for(runs: list[tuple[str, str]]) -> str:
    """One voice per reply. Switching voices for a single borrowed word sounds
    like two people; the Urdu voice reads English words the way a bilingual
    friend does."""
    letters = {"ur": 0, "en": 0, "ipa": 0}
    for route, piece in runs:
        letters[route] += len(piece)
    urdu = letters["ur"] + letters["ipa"]
    return "ur" if urdu >= 0.25 * (urdu + letters["en"]) else "en"


def phonemes(engine, runs: list[tuple[str, str]]) -> str:
    return " ".join(piece if route == "ipa" else engine.tokenizer.phonemize(piece, PHONEME_LANGUAGE[route])
                    for route, piece in runs)


def speak(text: str, language: str = "english", mood: str = "neutral") -> bytes | None:
    """WAV audio of `text`, or None when there is nothing to say."""
    runs = prepare(text, language)
    if not runs:
        return None
    speed = MOOD_SPEED.get(mood, 1.0)
    key = (tuple(runs), speed)
    with _lock:  # one synthesis at a time keeps a small server responsive
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
        engine = _load()
        sounds = phonemes(engine, runs)
        if not re.search(r"\w", sounds):
            return None
        audio, rate = engine.create(sounds, voice=_styles[voice_for(runs)], speed=speed, is_phonemes=True)
        audio = np.asarray(audio, dtype=np.float32)
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if peak > 0:
            audio = audio * (0.85 / peak)
        import soundfile as sf
        buffer = io.BytesIO()
        sf.write(buffer, audio, rate, format="WAV", subtype="PCM_16")
        _cache[key] = buffer.getvalue()
        while len(_cache) > CACHE_ITEMS:
            _cache.popitem(last=False)
        return _cache[key]
