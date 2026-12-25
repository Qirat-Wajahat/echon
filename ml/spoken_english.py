"""Is a whole recording English? Asked only when the user chose "Urdu + English".

That choice is written down as Urdu with English words kept in English letters
(ml/whisper_codeswitch.py), which is right for mixed speech but turns a fully
English sentence into meaningless Urdu words. So Whisper's own language guess is
read first, in two steps:

1. A quick look at the same short windows as the voice model
   (ml/voice_embedding.py), about 0.2 s. It settles clear cases, and one window
   that is clearly not English is enough to say no, so a recording that starts
   in English and goes on in Urdu stays "Urdu + English".
2. When that is unsure, Whisper's normal 30-second look, which is slower but
   much better at accented English.

Everything else stays "Urdu + English", also when the guess is Hindi, which
Whisper often says for mixed Urdu speech.

The limits were chosen on the development clips of
ml/scripts/eval_spoken_english.py (results in ml/reports/spoken_english_check.json).
"""

import librosa
import numpy as np
from faster_whisper.vad import VadOptions

from ml.voice_embedding import encode, windows
from ml.whisper_codeswitch import DECODE_OPTIONS

CLEARLY_NOT_ENGLISH = 0.05
CLEARLY_ENGLISH = 0.8
MIN_ENGLISH_PROBABILITY = 0.5


def quick_look(whisper_model, speech: np.ndarray) -> float:
    """P(English) in the least English-sounding short window."""
    lowest = 1.0
    for part in windows(speech):
        guesses = whisper_model.model.detect_language(encode(whisper_model, part))[0]
        lowest = min(lowest, dict(guesses).get("<|en|>", 0.0))
        if lowest < CLEARLY_NOT_ENGLISH:
            break  # settled, so the rest is not read
    return float(lowest)


def careful_look(whisper_model, speech: np.ndarray) -> float:
    """P(English) from Whisper's normal look at the first 30 seconds of speech."""
    _, _, guesses = whisper_model.detect_language(
        speech, vad_filter=DECODE_OPTIONS["vad_filter"],
        vad_parameters=VadOptions(**DECODE_OPTIONS["vad_parameters"]))
    return float(dict(guesses).get("en", 0.0))


def is_all_english(whisper_model, audio) -> bool:
    audio = np.asarray(audio, dtype=np.float32)
    if not audio.size:
        return False
    speech = librosa.effects.trim(audio, top_db=35)[0]
    quick = quick_look(whisper_model, speech)
    if quick < CLEARLY_NOT_ENGLISH or quick >= CLEARLY_ENGLISH:
        return quick >= CLEARLY_ENGLISH
    return careful_look(whisper_model, speech) >= MIN_ENGLISH_PROBABILITY
