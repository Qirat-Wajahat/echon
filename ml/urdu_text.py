"""Urdu script normalization and script detection shared by ASR evaluation,
language identification, and text emotion classification."""

import re
import unicodedata

URDU_SCRIPT_RE = re.compile(r"[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]")
DEVANAGARI_RE = re.compile(r"[ऀ-ॿ]")
LATIN_RE = re.compile(r"[A-Za-z]")

# Arabic-presentation and Arabic-language code points that Whisper and some
# keyboards emit for Urdu letters. Mapping them to the Urdu letters keeps the
# tokenizer input consistent with native Urdu text.
_CHAR_MAP = str.maketrans({
    "ي": "ی",  # Arabic yeh -> Farsi/Urdu yeh
    "ى": "ی",  # alef maksura -> Urdu yeh
    "ك": "ک",  # Arabic kaf -> keheh
    "ه": "ہ",  # Arabic heh -> heh goal
    "ۃ": "ہ",  # teh marbuta goal -> heh goal
    "ة": "ہ",  # teh marbuta -> heh goal
    "۔": " ",       # Urdu full stop
    "،": " ",       # Arabic comma
    "؟": " ",       # Arabic question mark
    "ـ": "",        # tatweel
})
# Short-vowel diacritics (zer, zabar, pesh, ...), superscript alef, etc.
_DIACRITICS_RE = re.compile(r"[ً-ٰٟۖ-ۭ]")
_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)


def normalize_urdu(text: str) -> str:
    """Canonical Urdu-script form: NFC, Urdu letter variants, no diacritics."""
    text = unicodedata.normalize("NFC", text or "")
    text = text.translate(_CHAR_MAP)
    text = _DIACRITICS_RE.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_for_comparison(text: str) -> str:
    """Normalization for transcript error rates: also drops punctuation and case."""
    text = normalize_urdu(text).lower()
    text = _PUNCT_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def script_profile(text: str) -> dict[str, int]:
    """Count Urdu/Arabic-script, Devanagari, and Latin letters."""
    text = text or ""
    return {
        "urdu": len(URDU_SCRIPT_RE.findall(text)),
        "devanagari": len(DEVANAGARI_RE.findall(text)),
        "latin": len(LATIN_RE.findall(text)),
    }


def edit_distance(left, right) -> int:
    """Levenshtein distance over two sequences (characters or words)."""
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]
