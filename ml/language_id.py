"""Word-, clause-, and message-level language identification.

ECHON's users write English, Urdu script, Roman Urdu (Urdu in Latin letters),
Hindi (Devanagari), and freely mix them, often switching at sentence or clause
boundaries ("I am OK. Lakin aj k din bhot hectic tha."). One label per message
loses that, so text is split into clauses and each clause gets its own label;
the message label and the reply language are derived from the clauses.

Word evidence
  urdu_script  Arabic-script letters
  devanagari   Hindi script
  roman_urdu   unambiguous Roman Urdu words (ml/roman_urdu.py)
  english      English function words and common verbs/adjectives
Words valid in both English and Roman Urdu ("is", "main", "to") count for
neither. English nouns used as loanwords ("job", "exam", "hectic") count for
neither, so "Exam kal hai" stays Roman Urdu: code-switching here means English
grammar alongside Urdu, not borrowed vocabulary.
"""

import re

from ml.roman_urdu import count_markers
from ml.urdu_text import script_profile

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
    if evidence["devanagari"] > evidence["urdu_script"]:
        return "hindi"
    if evidence["urdu_script"]:
        if evidence["english"] or evidence["latin"] > evidence["urdu_script"]:
            return "code_switched"
        return "urdu"
    if not evidence["latin"]:
        return "unknown"
    roman, english = evidence["roman_urdu"], evidence["english"]
    if roman == 0 and english == 0:
        return "roman_urdu" if whisper_language in {"ur", "hi"} else "unmarked"
    if roman == 0:
        return "english"
    if english == 0:
        return "roman_urdu"
    smaller, larger = sorted((roman, english))
    if smaller >= 2 or smaller / larger >= 0.25:
        return "code_switched"
    return "roman_urdu" if roman > english else "english"


def segment_languages(text: str, whisper_language: str | None = None) -> list[dict]:
    """Label each clause: english, urdu, roman_urdu, code_switched, hindi, or
    unmarked (Latin text with no decisive words, e.g. "Okay.")."""
    return [
        {"text": clause, "language": _label(word_evidence(clause), whisper_language)}
        for clause in split_clauses(text)
    ]


def identify_language(text: str, whisper_language: str | None = None) -> dict:
    """Message-level language, per-clause segments, and the reply language.

    The message is code_switched when it mixes English with Urdu either
    within a clause or across clauses. Unmarked clauses (e.g. "Okay.") take
    no side. The reply language follows the user's dominant writing system:
    Urdu script -> urdu, Latin Urdu with or without English -> roman_urdu or
    code_switched, Hindi -> roman_urdu (readable to Hindi and Urdu readers).
    """
    if not text or not text.strip():
        language = {"en": "english", "ur": "urdu", "hi": "hindi"}.get(whisper_language, "unknown")
        return {"language": language, "response_language": language, "segments": []}

    segments = segment_languages(text, whisper_language)
    decided = {s["language"] for s in segments} - {"unmarked", "unknown"}
    whole = _label(word_evidence(text), whisper_language)

    if not decided:
        language = "english" if whole == "unmarked" else whole
    elif len(decided) == 1:
        language = decided.pop()
    elif decided <= {"english", "roman_urdu", "code_switched"} or decided <= {"english", "urdu", "code_switched"}:
        language = "code_switched"
    else:
        language = whole if whole != "unmarked" else "code_switched"

    evidence = word_evidence(text)
    if language == "hindi":
        response_language = "roman_urdu"
    elif language == "code_switched" and evidence["urdu_script"] > evidence["latin"]:
        response_language = "urdu"
    else:
        response_language = language
    return {"language": language, "response_language": response_language, "segments": segments}


def detect_text_language(text: str, whisper_language: str | None = None) -> str:
    """Message-level label: english, urdu, roman_urdu, code_switched, or hindi."""
    return identify_language(text, whisper_language)["language"]
