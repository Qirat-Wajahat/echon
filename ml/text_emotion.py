"""Multilingual, context-aware text emotion analysis.

The classifier (Horizon-Labs/multilingual-emotions-small) scores 28
GoEmotions labels per text. This module turns those into ECHON's six shared
emotions with three decisions that matter for real conversation:

1. Acceptance and hope are not happiness. The model card's Ekman mapping puts
   approval ("I'm okay"), optimism ("InshaAllah kal sab theek hoga"), caring,
   and desire under joy. Here they are reported as signals and count only as
   half-weight evidence for neutral, so "I am okay. Today was exhausting." is
   not called happy.
2. A message is analysed as a whole and clause by clause (sentences, and the
   parts either side of "but"/"lekin"). A negative clause the model scores
   above its own tuned threshold is kept even when another clause dominates
   the whole-message score.
3. Each supported clause is prepared for the classifier in its own language:
   Urdu normalized, Roman Urdu converted to Urdu script for known words (the
   model never saw Roman Urdu), English left untouched. This prepared form is
   classifier input only; the user's text is never rewritten.

Hindi is not supported: Devanagari ("unsupported") and unconfirmed speech
languages ("uncertain") never reach the classifier.

Scores are uncalibrated model scores, not probabilities of how someone feels.
"""

from transformers import pipeline as hf_pipeline

from ml.language_id import detect_text_language, identify_language  # noqa: F401 (re-export)
from ml.roman_urdu import transliterate_to_urdu
from ml.urdu_text import normalize_urdu

SHARED_EMOTIONS = ("angry", "disgust", "fearful", "happy", "neutral", "sad")
NEGATIVE_EMOTIONS = ("angry", "disgust", "fearful", "sad")
MULTILINGUAL_MODEL = "Horizon-Labs/multilingual-emotions-small"

# The model card's Ekman grouping (surprise-family -> neutral), kept for
# reference and for reproducing earlier evaluations.
EKMAN_MAPPING = {
    "anger": "angry", "annoyance": "angry", "disapproval": "angry",
    "disgust": "disgust",
    "fear": "fearful", "nervousness": "fearful",
    "joy": "happy", "amusement": "happy", "approval": "happy", "excitement": "happy",
    "gratitude": "happy", "love": "happy", "optimism": "happy", "relief": "happy",
    "pride": "happy", "admiration": "happy", "desire": "happy", "caring": "happy",
    "sadness": "sad", "disappointment": "sad", "embarrassment": "sad", "grief": "sad",
    "remorse": "sad",
    "surprise": "neutral", "realization": "neutral", "confusion": "neutral",
    "curiosity": "neutral", "neutral": "neutral",
}
# Appraisal labels: positive stances that are not felt happiness.
APPRAISAL_SIGNALS = {"approval": "acceptance", "optimism": "hope", "caring": "care", "desire": "wish"}
APPRAISAL_TO_NEUTRAL_WEIGHT = 0.5
MODEL_TO_SHARED = {label: emotion for label, emotion in EKMAN_MAPPING.items()
                   if label not in APPRAISAL_SIGNALS}

# Per-label decision thresholds tuned on GoEmotions validation, copied from the
# model's thresholds.json (Apache-2.0). The model card recommends them over a
# flat 0.5; the newest Hub snapshot no longer ships the file, so it lives here.
LABEL_THRESHOLDS = {
    "admiration": 0.4, "amusement": 0.2, "anger": 0.28, "annoyance": 0.16,
    "approval": 0.16, "caring": 0.28, "confusion": 0.16, "curiosity": 0.26,
    "desire": 0.3, "disappointment": 0.16, "disapproval": 0.2, "disgust": 0.32,
    "embarrassment": 0.2, "excitement": 0.18, "fear": 0.2, "gratitude": 0.6,
    "grief": 0.1, "joy": 0.26, "love": 0.5, "nervousness": 0.62,
    "optimism": 0.4, "pride": 0.28, "realization": 0.18, "relief": 0.32,
    "remorse": 0.14, "sadness": 0.34, "surprise": 0.2, "neutral": 0.36,
}
# A score/threshold ratio of 1.0 is the model's own "label present" decision.
PRESENT = 1.0

text_classifier = hf_pipeline(
    "text-classification",
    model=MULTILINGUAL_MODEL,
    top_k=None,
)

TEXT_LANGUAGES = ("english", "urdu", "roman_urdu", "code_switched")


def prepare_for_classifier(text: str, language: str) -> str:
    """Put text into the form the classifier handles best for its language.

    The classifier was trained on native-script Urdu (machine-translated
    GoEmotions) and has never seen Roman Urdu, so known Roman Urdu words are
    converted to Urdu script. In code-switched text only unambiguous Roman Urdu
    words are converted, leaving English words such as "is" or "the" intact.
    Only supported languages are ever passed here.
    """
    if language == "roman_urdu":
        return transliterate_to_urdu(text, include_ambiguous=True)
    if language == "code_switched":
        return normalize_urdu(transliterate_to_urdu(text, include_ambiguous=False))
    if language == "urdu":
        return normalize_urdu(text)
    return text


def _ratios(raw_results) -> dict[str, float]:
    return {r["label"]: float(r["score"]) / LABEL_THRESHOLDS.get(r["label"], 0.5) for r in raw_results}


def _group_scores(ratios: dict[str, float]) -> dict[str, float]:
    """Each shared emotion's strongest label, relative to that label's threshold."""
    grouped = {emotion: 0.0 for emotion in SHARED_EMOTIONS}
    for label, ratio in ratios.items():
        target = MODEL_TO_SHARED.get(label)
        if target is not None:
            grouped[target] = max(grouped[target], ratio)
        elif label in APPRAISAL_SIGNALS:
            grouped["neutral"] = max(grouped["neutral"], ratio * APPRAISAL_TO_NEUTRAL_WEIGHT)
    return grouped


def _signals(ratios: dict[str, float]) -> set[str]:
    return {name for label, name in APPRAISAL_SIGNALS.items() if ratios.get(label, 0.0) >= PRESENT}


def analyze_text(text: str, whisper_language: str | None = None, language: str | None = None) -> dict:
    """Language, per-clause readings, and the combined emotion of a message.

    Returns emotions (normalized, sums to 1), top_emotion, confidence (its
    normalized share), strength (its score relative to the model threshold;
    >= 1.0 means the model itself would call the emotion present), reliable,
    secondary_emotions, signals (hope / acceptance / care / wish /
    mixed_emotions), and segments (each clause with its language and reading).
    """
    info = identify_language(text, whisper_language)
    if info["language"] not in TEXT_LANGUAGES or (
        language is not None and language not in TEXT_LANGUAGES
    ):
        rejected = info["language"] if info["language"] in {"uncertain", "unknown"} else "unsupported"
        return {
            "language": rejected,
            "response_language": rejected,
            "segments": info["segments"],
            "emotions": {},
            "top_emotion": None,
            "confidence": None,
            "strength": None,
            "reliable": False,
            "secondary_emotions": [],
            "signals": [],
        }
    language = language or info["language"]
    empty = {"language": language, "response_language": info["response_language"],
             "segments": info["segments"], "emotions": {}, "top_emotion": None,
             "confidence": None, "strength": None, "reliable": False,
             "secondary_emotions": [], "signals": []}
    if not text or not text.strip():
        return empty

    clauses = info["segments"] if len(info["segments"]) > 1 else []
    inputs = [prepare_for_classifier(text, language)] + [
        prepare_for_classifier(c["text"], c["language"]) for c in clauses]
    outputs = text_classifier(inputs, truncation=True)
    whole_ratios = _ratios(outputs[0])
    combined = _group_scores(whole_ratios)
    signals = _signals(whole_ratios)

    segments = []
    for clause, raw in zip(clauses, outputs[1:]):
        ratios = _ratios(raw)
        grouped = _group_scores(ratios)
        signals |= _signals(ratios)
        top = max(grouped, key=grouped.get)
        segments.append({**clause, "top_emotion": top, "strength": round(grouped[top], 3)})
        for emotion in NEGATIVE_EMOTIONS:
            if grouped[emotion] >= PRESENT:
                combined[emotion] = max(combined[emotion], grouped[emotion])
    if not clauses:
        segments = [{**s} for s in info["segments"]]

    total = sum(combined.values())
    if total <= 0:
        return empty
    emotions = {emotion: score / total for emotion, score in combined.items()}
    top = max(emotions, key=emotions.get)
    present = [e for e in SHARED_EMOTIONS if e != "neutral" and combined[e] >= PRESENT]
    if len(present) >= 2:
        signals.add("mixed_emotions")
    return {
        "language": language,
        "response_language": info["response_language"],
        "segments": segments,
        "emotions": emotions,
        "top_emotion": top,
        "confidence": emotions[top],
        "strength": round(combined[top], 3),
        "reliable": combined[top] >= PRESENT,
        "secondary_emotions": [e for e in present if e != top],
        "signals": sorted(signals),
    }


def classify_text(
    text: str, language: str | None = None
) -> tuple[dict[str, float], str | None, float | None]:
    """(emotions, top_emotion, confidence) — the shape fusion expects."""
    result = analyze_text(text, language=language)
    return result["emotions"], result["top_emotion"], result["confidence"]


# Response generation lives in ml/responses.py; re-exported here so existing
# callers (backend/pipeline.py, scripts) keep importing from text_emotion.
from ml.responses import (  # noqa: E402
    detect_response_intent,
    generate_response,
    generate_response_plan,
)
