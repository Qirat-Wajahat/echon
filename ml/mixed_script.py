"""Conservative recovery of English words phoneticized in Urdu script by ASR."""

import re
from dataclasses import dataclass

from ml.roman_urdu import count_markers
from ml.urdu_text import normalize_urdu

_TOKEN_RE = re.compile(r"[\u0621-\u064a\u066e-\u06d3\u0750-\u077f\u08a0-\u08ff]+|[A-Za-z]+(?:['’][A-Za-z]+)*")
_SENTENCE_RE = re.compile(r"(?<=[.!?؟۔\n])")

# Spellings are exact ASR variants, not a general Urdu-to-Latin transliterator.
_FORMS = {
    "laptop": ("لیپ ٹاپ", "لیپٹاپ", "لپ ٹاپ", "لپٹاپ", "لبٹاپ", "لب ٹاپ"),
    "project": ("پروجیکٹ", "پروجیک", "پروڈیکٹ", "پروڈیٹ"),
    "test": ("ٹیسٹ", "ٹیست", "تیست", "ٹسٹ"),
    "testing": ("ٹیسٹنگ", "ٹیسٹینگ", "ٹیسٹگ"),
    "assignment": ("اسائنمنٹ", "ایسائنمنٹ", "اسائمنٹ", "اسائن منٹ"),
    "presentation": ("پریزنٹیشن", "پریزینٹیشن"),
    "teacher": ("ٹیچر",),
    "complete": ("کمپلیٹ",),
    "update": ("اپڈیٹ", "اپ ڈیٹ"),
    "parents": ("پیرنٹس", "پیرینٹس", "پیرنٹز"),
    "advice": ("ایڈوائس", "ایڈوایس", "ایڈوئس"),
    "disappointment": (
        "ڈس اپائنٹمنٹ", "ڈس اپوائنٹمنٹ", "ڈس ایپائنٹمنٹ", "ڈس اپائنٹ منٹ",
    ),
    "university": ("یونیورسٹی",),
    # From the project's own mixed recording (ml/samples/englishUrdu.m4a).
    # Each spelling maps to the English word it sounds like, never a synonym.
    "script": ("اسکریپٹ", "سکرپٹ", "اسکرپٹ", "سکریپٹ"),
    "scripts": ("اسکریپٹس", "سکرپٹس"),
    "transcript": ("ٹرانسکریپٹ", "ترانسکریپٹ"),
    "transcribe": ("ٹرانسکرائب", "ٹرانسکرائیب"),
    "mix": ("مکس",),
    "english": ("انگلش", "انگلیش"),
    "urdu": ("اردو",),
}

_FORM_TO_WORD = {
    tuple(normalize_urdu(form).split()): english
    for english, forms in _FORMS.items()
    for form in forms
}
_FORM_LENGTHS = sorted({len(form) for form in _FORM_TO_WORD}, reverse=True)

_POSSESSIVES = {"اپنا", "اپنے", "اپنی", "میرا", "میرے", "میری"}
_POSTPOSITIONS = {"پر", "میں", "کو", "سے", "کا", "کی", "کے"}
_AUXILIARIES = {
    "کر", "کریں", "کریوں", "کرتا", "کرتی", "کرتے", "کیا", "کرنا",
    "کرنے", "ہوں", "ہے", "تھا", "تھی", "ہیں",
}


@dataclass(frozen=True)
class _Candidate:
    start: int
    end: int
    english: str


def _token_key(token: str) -> str:
    return normalize_urdu(token) if token and "\u0600" <= token[0] <= "\u08ff" else token.casefold()


def _candidates(tokens: list[re.Match]) -> list[_Candidate]:
    found = []
    index = 0
    while index < len(tokens):
        match = None
        for size in _FORM_LENGTHS:
            end = index + size
            if end > len(tokens):
                continue
            form = tuple(_token_key(tokens[pos].group()) for pos in range(index, end))
            english = _FORM_TO_WORD.get(form)
            if english:
                match = _Candidate(index, end, english)
                break
        if match:
            found.append(match)
            index = match.end
        else:
            index += 1
    return found


def _supported(
    candidate: _Candidate,
    tokens: list[re.Match],
    starts: dict[int, str],
    ends: dict[int, str],
    has_english_markers: bool,
) -> bool:
    left = _token_key(tokens[candidate.start - 1].group()) if candidate.start else ""
    right = _token_key(tokens[candidate.end].group()) if candidate.end < len(tokens) else ""
    previous_candidate = ends.get(candidate.start - 1)
    next_candidate = starts.get(candidate.end)
    word = candidate.english

    if word == "laptop":
        return left in _POSSESSIVES and right in {"پر", "میں"}
    if word == "project":
        return left in _POSSESSIVES | {"پر"} and (
            right in _POSTPOSITIONS or next_candidate in {"test", "testing", "complete"}
        )
    if word in {"test", "testing"}:
        return right in _AUXILIARIES or (
            previous_candidate == "project" and right in {"کر", "کیا", "کریں", "کریوں"}
        )
    if word == "assignment":
        return left in _POSSESSIVES and right == "کی"
    if word == "presentation":
        return (left in _POSSESSIVES | {"کی"} and next_candidate == "teacher") or right == "کو"
    if word == "teacher":
        return right == "کو" and previous_candidate == "presentation"
    if word == "complete":
        return previous_candidate == "project" and right in {"کر", "کر کے"}
    if word == "update":
        return right in {"دوں", "دیں", "دیا", "دے", "دوںگی", "دیںگی"} and left in {
            "کو", "آپ", "آپکو",
        }
    if word == "parents":
        return left in _POSSESSIVES and right in {"سے", "کے", "کو"}
    if word == "advice":
        return left in {"کو", "مجھے", "آپکو"} and right in {
            "دو", "دی", "دیں", "دوں", "دیا", "دے", "چاہیے",
        }
    if word == "disappointment":
        return left == "پر" and right in {"ہوئی", "ہوا", "ہوئے"}
    if word == "university":
        return has_english_markers and left in _POSSESSIVES | {"میں"} and right in {
            "سے", "میں", "کی", "کو",
        }
    if word in {"script", "scripts"}:
        return right in {"کو", "میں", "کی", "کا"} and (previous_candidate == "mix" or has_english_markers)
    if word in {"transcript", "transcribe"}:
        return right in {"کرتا", "کرتی", "کرتے", "کر", "کرنا", "کرنے"}
    if word == "mix":
        return next_candidate in {"script", "scripts"}
    if word == "english":
        return right == "اور" and starts.get(candidate.end + 1) == "urdu"
    if word == "urdu":
        return left == "اور" and ends.get(candidate.start - 2) == "english"
    return False


def _recover_sentence(sentence: str) -> str:
    tokens = list(_TOKEN_RE.finditer(sentence))
    if not tokens:
        return sentence

    candidates = _candidates(tokens)
    starts = {candidate.start: candidate.english for candidate in candidates}
    ends = {candidate.end - 1: candidate.english for candidate in candidates}
    _, english_markers = count_markers(sentence)
    replacements = [
        (
            tokens[candidate.start].start(),
            tokens[candidate.end - 1].end(),
            candidate.english.title()
            if candidate.english in {"english", "urdu"}
            else candidate.english,
        )
        for candidate in candidates
        if _supported(candidate, tokens, starts, ends, english_markers > 0)
    ]

    for start, end, replacement in reversed(replacements):
        sentence = sentence[:start] + replacement + sentence[end:]
    return sentence


def recover_english_words(text: str, confidence: float | None) -> str:
    """Restore only exact, context-supported English variants in Urdu script.

    The confidence value is Whisper's existing speech-confidence estimate. If
    it is missing or low, preserve the selected decoder text without guessing.
    """
    if not text or confidence is None or confidence < 0.5:
        return text
    return "".join(_recover_sentence(part) for part in _SENTENCE_RE.split(text))
