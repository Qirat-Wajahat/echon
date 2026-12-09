"""Word-, clause-, and message-level language identification.

Supported languages (the ECHON language policy)
  english              English
  urdu                 Urdu in Urdu script
  roman_urdu           Urdu written in English letters
  code_switched        English mixed with Urdu script, or English mixed with
                       Urdu written in English letters
Hindi is not a supported language. Devanagari text is labelled "unsupported";
it is never converted, transliterated, or relabelled as Urdu. "uncertain"
means the speech language could not be confirmed (for example Whisper
detected Hindi or another unsupported language); it is never resolved to Urdu.

Users switch at sentence or clause boundaries ("I am OK. Lakin aj ka din bohat
hectic tha."), so text is split into clauses and each clause gets its own
label; the message label and reply language are derived from the clauses.

Word evidence
  urdu_script  Arabic-script letters
  devanagari   unsupported script, never an application language
  roman_urdu   unambiguous Roman Urdu words (ml/roman_urdu.py)
  english      English function words and common verbs/adjectives
Words valid in both English and Roman Urdu ("is", "main", "to") count for
neither. English nouns used as loanwords ("job", "exam", "hectic") count for
neither, so "Exam kal hai" stays Roman Urdu: code-switching here means English
grammar alongside Urdu, not borrowed vocabulary.

Limitation: Roman Hindi and Roman Urdu share most everyday vocabulary and
cannot be told apart from Latin text alone; Latin-script Urdu markers are read
as Roman Urdu.

Whisper language hints: only "en" and "ur" are ever used as hints. Any other
Whisper label, including "hi", is ignored here and never selects Urdu.
"""

import re

from ml.roman_urdu import count_markers
from ml.urdu_text import script_profile

SUPPORTED_LANGUAGES = ("english", "urdu", "roman_urdu", "code_switched")
SUPPORTED_WHISPER_HINTS = {"en", "ur"}

# Sentence ends plus contrastive conjunctions: the clause after "but"/"lekin"
# usually carries the speaker's stance, so it is analysed separately.
_SENTENCE_RE = re.compile(r"(?<=[.!?۔؟\n])\s+|[۔؟]")
_CONTRAST_RE = re.compile(
    r"\s*(?:,\s*)?\b(?=(?:but|however|lekin|lakin|laikin|magar)\b)|\s*(?:،\s*)?(?=(?:لیکن|مگر)\s)",
    re.IGNORECASE,
)


def split_clauses(text: str) -> list[str]:
    """Split a message into sentences, then at contrastive conjunctions."""
    clauses = []
    for sentence in _SENTENCE_RE.split(text or ""):
        for clause in _CONTRAST_RE.split(sentence):
            clause = clause.strip(" ,،")
            if re.search(r"\w", clause):
                clauses.append(clause)
    return clauses


def word_evidence(text: str) -> dict[str, int]:
    scripts = script_profile(text)
    roman, english = count_markers(text)
    return {
        "urdu_script": scripts["urdu"],
        "devanagari": scripts["devanagari"],
        "latin": scripts["latin"],
        "roman_urdu": roman,
        "english": english,
    }


def _label(evidence: dict[str, int], whisper_language: str | None = None) -> str:
    hint = whisper_language if whisper_language in SUPPORTED_WHISPER_HINTS else None
    if evidence["devanagari"]:
        return "unsupported"
    if evidence["urdu_script"]:
        if evidence["english"] or evidence["latin"]:
            return "code_switched"
        return "urdu"
    if not evidence["latin"]:
        return "unknown"
    roman, english = evidence["roman_urdu"], evidence["english"]
    if roman == 0 and english == 0:
        # Latin text with no decisive words ("Okay.", "Kia scene"). Only a
        # Whisper "ur" hint reads it as Roman Urdu; "hi" is never a hint.
        return "roman_urdu" if hint == "ur" else "unmarked"
    if roman == 0:
        return "english"
    if english == 0:
        return "roman_urdu"
    smaller, larger = sorted((roman, english))
    if smaller >= 2 or smaller / larger >= 0.25:
        return "code_switched"
    return "roman_urdu" if roman > english else "english"


def segment_languages(text: str, whisper_language: str | None = None) -> list[dict]:
    """Label each clause: english, urdu, roman_urdu, code_switched, unsupported,
    unknown, or unmarked (Latin text with no decisive words, e.g. "Okay.")."""
    return [
        {"text": clause, "language": _label(word_evidence(clause), whisper_language)}
        for clause in split_clauses(text)
    ]


def identify_language(text: str, whisper_language: str | None = None) -> dict:
    """Message-level language, per-clause segments, and the reply language.

    The message is code_switched when it mixes English with Urdu (either
    script) within a clause or across clauses. Unmarked clauses take no side.
    The reply language follows the user's writing system:
      urdu -> urdu, roman_urdu -> roman_urdu,
      English + Urdu script -> code_switched,
      English + Roman Urdu -> code_switched_roman.
    Devanagari is "unsupported" and has no reply language.
    """
    if not text or not text.strip():
        if whisper_language is None:
            language = "unknown"
        else:
            language = {"en": "english", "ur": "urdu"}.get(whisper_language, "uncertain")
        return {"language": language, "response_language": language, "segments": []}

    segments = segment_languages(text, whisper_language)
    decided = {s["language"] for s in segments} - {"unmarked", "unknown"}
    evidence = word_evidence(text)
    whole = _label(evidence, whisper_language)

    if "unsupported" in decided or whole == "unsupported":
        language = "unsupported"
    elif not decided:
        language = "english" if whole == "unmarked" else whole
    elif len(decided) == 1:
        language = decided.pop()
    elif decided <= set(SUPPORTED_LANGUAGES):
        language = "code_switched"
    else:
        language = "unsupported"

    if language == "code_switched":
        response_language = "code_switched" if evidence["urdu_script"] else "code_switched_roman"
    else:
        response_language = language
    return {"language": language, "response_language": response_language, "segments": segments}


def detect_text_language(text: str, whisper_language: str | None = None) -> str:
    """Message-level label: english, urdu, roman_urdu, code_switched,
    unsupported, uncertain, or unknown."""
    return identify_language(text, whisper_language)["language"]
