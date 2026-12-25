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

4. Conversational moves are not emotions. When ml/dialogue.py identifies a
   short agreement, acknowledgment, thanks, or greeting with no emotion words
   ("hm mujhe bhi yehi lagta hai", "Acha.", "ok thanks"), positive labels such
   as amusement or joy describe conversational tone, so they are reported as a
   "tone" signal and count only as half-weight evidence for neutral, exactly
   like approval. Likewise, in a disagreement without anger words ("no, I don't
   think so"), disapproval is a stance ("disagreement" signal), not anger.
   Negative labels are never suppressed this way.

5. Evidence check (emotion_support). Some labels judge a situation rather
   than name a feeling: admiration, excitement and pride (happy),
   disappointment (sad), disapproval and annoyance (angry). The model gives
   them confidently to plain statements: "aaj office mein bohat kaam tha" ->
   admiration 0.70, "I'm good, just bored" -> disappointment 0.42. When the
   top emotion rests only on such labels and the words themselves do not
   point the same way (ml.dialogue.word_valence: feeling words, "failed",
   "lardai", "got the job" ...), or the words point the other way, the
   reading is "unconfirmed". The emotion and scores are left exactly as the
   model gave them; the reply planner only stops building on that emotion.

Scores are uncalibrated model scores, not probabilities of how someone feels.
`uncertain` is True when the top emotion is below the model's own threshold,
when the two strongest emotions are within UNCERTAIN_MARGIN of each other, or
when the reading rests only on conversational tone.
"""

import contextlib
import re

from transformers import pipeline as hf_pipeline

from ml import roman_adapter
from ml.dialogue import detect_dialogue_act, is_low_emotional_evidence, is_physical_state_only, word_valence
from ml.feelings import FAMILY, model_feelings, named_feelings, names_own_sadness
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
# Normalized shares closer than this are reported as uncertain.
UNCERTAIN_MARGIN = 0.15
# Positive labels that, in a short conversational move with no emotion words,
# describe tone ("hm", "haha ok", "acha") rather than felt happiness.
CONVERSATIONAL_TONE_LABELS = {"joy", "amusement", "excitement", "admiration", "gratitude",
                              "relief", "pride", "love"}
# Low-arousal negative labels the classifier assigns to plain physical-state
# statements ("I'm so tired today" -> sadness 0.39). In a short statement of a
# physical state with no emotion words they are reported as "physical_strain"
# and count as half-weight neutral. Fear, anger, and disgust are never gated.
PHYSICAL_STRAIN_LABELS = {"sadness", "disappointment"}
# Labels that evaluate a situation rather than name a felt emotion (see 5.).
EVALUATIVE_LABELS = {"admiration", "excitement", "pride", "disappointment", "disapproval", "annoyance"}

text_classifier = hf_pipeline(
    "text-classification",
    model=MULTILINGUAL_MODEL,
    top_k=None,
)
# Optional Roman Urdu add-on (ml/roman_adapter.py); empty when not installed.
# Not shipped: it did better on TV dialogue but worse on ECHON's own held-out
# messages (ml/reports/roman_adapter_before.json and _after.json).
roman_layers = roman_adapter.load(text_classifier.model)
ADAPTER_LANGUAGES = {"roman_urdu", "code_switched"}
URDU_SCRIPT_RE = re.compile(r"[\u0600-\u06ff]")


def uses_adapter(text: str, language: str) -> bool:
    """Roman Urdu and mixed text written in English letters go to the adapter."""
    return bool(roman_layers) and language in ADAPTER_LANGUAGES and not URDU_SCRIPT_RE.search(text)


def score_texts(items: list[tuple[str, str]]) -> list:
    """Raw model labels for (text, language) pairs, each by the right reader."""
    results = [None] * len(items)
    groups = {True: [], False: []}
    for index, (text, language) in enumerate(items):
        groups[uses_adapter(text, language)].append(index)
    for roman, indexes in groups.items():
        if not indexes:
            continue
        inputs = [items[i][0] if roman else prepare_for_classifier(*items[i]) for i in indexes]
        with roman_adapter.enabled(roman_layers) if roman else contextlib.nullcontext():
            for i, output in zip(indexes, text_classifier(inputs, truncation=True)):
                results[i] = output
    return results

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


def is_good_news(dialogue: dict | None) -> bool:
    """The user is sharing something good ("I passed!!") and shows no distress."""
    return ((dialogue or {}).get("intent_detail") or {}).get("intent") == "good_news"


def _group_scores(ratios: dict[str, float], stance_labels: frozenset = frozenset(),
                  good_news: bool = False) -> dict[str, float]:
    """Each shared emotion's strongest label, relative to that label's threshold.

    Surprise has no direction of its own and counts as neutral, except in good
    news: "I passed my exam, I can't believe it!" is a happy surprise.
    `stance_labels` are treated like appraisal labels for this message: half-
    weight evidence for neutral instead of evidence for their emotion."""
    grouped = {emotion: 0.0 for emotion in SHARED_EMOTIONS}
    for label, ratio in ratios.items():
        target = "happy" if good_news and label == "surprise" else MODEL_TO_SHARED.get(label)
        if label in stance_labels:
            grouped["neutral"] = max(grouped["neutral"], ratio * APPRAISAL_TO_NEUTRAL_WEIGHT)
        elif target is not None:
            grouped[target] = max(grouped[target], ratio)
        elif label in APPRAISAL_SIGNALS:
            grouped["neutral"] = max(grouped["neutral"], ratio * APPRAISAL_TO_NEUTRAL_WEIGHT)
    return grouped


def _signals(ratios: dict[str, float]) -> set[str]:
    return {name for label, name in APPRAISAL_SIGNALS.items() if ratios.get(label, 0.0) >= PRESENT}


def _stance_labels(dialogue: dict | None) -> frozenset:
    """Labels that describe the message's conversational stance, not emotion."""
    if is_low_emotional_evidence(dialogue):
        return frozenset(CONVERSATIONAL_TONE_LABELS)
    if is_physical_state_only(dialogue):
        return frozenset(PHYSICAL_STRAIN_LABELS)
    if dialogue and dialogue.get("act") == "disagreement" and not dialogue.get("has_anger_words"):
        return frozenset({"disapproval"})
    return frozenset()


def emotion_support(top: str, present_labels: set[str], valence: dict) -> str:
    """How well the message backs its top emotion (module docstring, 5.):
    "not_applicable" (neutral), "words", "labels", "unconfirmed" (only
    evaluative labels, words silent) or "contradicted" (only evaluative or no
    present labels, and the words point the other way)."""
    if top == "neutral":
        return "not_applicable"
    positive = top == "happy"
    same, opposite = (valence["positive"], valence["negative"]) if positive else         (valence["negative"], valence["positive"])
    if same:
        return "words"
    felt = {label for label in present_labels if label not in EVALUATIVE_LABELS}
    if positive and any(MODEL_TO_SHARED.get(label) == "happy" for label in felt):
        return "labels"
    if not positive and any(MODEL_TO_SHARED.get(label) in NEGATIVE_EMOTIONS for label in felt):
        return "labels"
    return "contradicted" if opposite else "unconfirmed"


def _empty_result(language, response_language, segments) -> dict:
    return {"language": language, "response_language": response_language,
            "segments": segments, "emotions": {}, "top_emotion": None,
            "confidence": None, "strength": None, "reliable": False, "uncertain": True,
            "evidence": "none", "emotion_support": "not_applicable", "secondary_emotions": [], "signals": [],
            "model_labels": [], "feelings": {"words": [], "model": []}}


def analyze_text(text: str, whisper_language: str | None = None, language: str | None = None,
                 dialogue: dict | None = None) -> dict:
    """Language, per-clause readings, and the combined emotion of a message.

    Returns emotions (normalized, sums to 1), top_emotion, confidence (its
    normalized share), strength (its score relative to the model threshold;
    >= 1.0 means the model itself would call the emotion present), reliable,
    uncertain, evidence ("model", "conversational_tone", "weak", "none"), emotion_support
    ("words", "labels", "unconfirmed", "contradicted", "not_applicable"; see 5.),
    secondary_emotions, signals (hope / acceptance / care / wish / tone /
    disagreement / mixed_emotions), model_labels (the strongest raw labels for
    diagnostics), feelings (finer feelings the words name and the model hears;
    see ml/feelings.py), and segments (each clause with its language and reading).

    `dialogue` is the ml.dialogue reading of the same message. It only changes
    how positive conversational tone and disapproval-as-stance are counted.
    """
    info = identify_language(text, whisper_language)
    if info["language"] not in TEXT_LANGUAGES or (
        language is not None and language not in TEXT_LANGUAGES
    ):
        rejected = info["language"] if info["language"] in {"uncertain", "unknown"} else "unsupported"
        return _empty_result(rejected, rejected, info["segments"])
    language = language or info["language"]
    empty = _empty_result(language, info["response_language"], info["segments"])
    if not text or not text.strip():
        return empty

    stance = _stance_labels(dialogue)
    clauses = info["segments"] if len(info["segments"]) > 1 else []
    outputs = score_texts([(text, language)] + [(c["text"], c["language"]) for c in clauses])
    whole_ratios = _ratios(outputs[0])
    good_news = is_good_news(dialogue)
    combined = _group_scores(whole_ratios, stance, good_news)
    signals = _signals(whole_ratios)
    model_labels = [
        {"label": r["label"], "score": round(float(r["score"]), 3)}
        for r in sorted(outputs[0], key=lambda r: r["score"], reverse=True)[:5]]

    def stance_signals(ratios):
        found = set()
        if stance & CONVERSATIONAL_TONE_LABELS and any(
                ratios.get(label, 0.0) >= PRESENT for label in CONVERSATIONAL_TONE_LABELS):
            found.add("tone")
        if "disapproval" in stance and ratios.get("disapproval", 0.0) >= PRESENT:
            found.add("disagreement")
        if stance & PHYSICAL_STRAIN_LABELS and any(
                ratios.get(label, 0.0) >= PRESENT for label in PHYSICAL_STRAIN_LABELS):
            found.add("physical_strain")
        return found

    signals |= stance_signals(whole_ratios)
    present_labels = {label for label, ratio in whole_ratios.items() if ratio >= PRESENT and label not in stance}
    segments = []
    for clause, raw in zip(clauses, outputs[1:]):
        ratios = _ratios(raw)
        present_labels |= {label for label, ratio in ratios.items() if ratio >= PRESENT and label not in stance}
        grouped = _group_scores(ratios, stance, good_news)
        signals |= _signals(ratios) | stance_signals(ratios)
        top = max(grouped, key=grouped.get)
        segments.append({**clause, "top_emotion": top, "strength": round(grouped[top], 3)})
        for emotion in NEGATIVE_EMOTIONS:
            if grouped[emotion] >= PRESENT:
                combined[emotion] = max(combined[emotion], grouped[emotion])
    if not clauses:
        segments = [{**s} for s in info["segments"]]

    named = named_feelings(text)
    valence = (dialogue or {}).get("word_valence") or word_valence(text)
    families = {FAMILY[name][0] for name in named}
    if language in {"roman_urdu", "code_switched"} and max(combined, key=combined.get) == "happy" \
            and families and families <= set(NEGATIVE_EMOTIONS) and not valence["positive"]:
        # "Mujhe bohat tanhai mehsoos hoti hai" must not come out as happy. Only
        # where the model is weakest, and only when nothing positive is said: in
        # English the model was right even when it disagreed with such words.
        combined[FAMILY[named[0]][0]], combined["happy"] = combined["happy"], combined["happy"] / 2
    top = max(combined, key=combined.get)
    if top in {"neutral", "happy"} and not valence["positive"] and names_own_sadness(text):
        # "What can I say about the reason for my sorrows?" is phrased as a
        # question, which the model scores as neutral.
        combined["sad"], combined[top] = max(combined[top], PRESENT), combined[top] / 2

    total = sum(combined.values())
    if total <= 0:
        return empty
    emotions = {emotion: score / total for emotion, score in combined.items()}
    top = max(emotions, key=emotions.get)
    present = [e for e in SHARED_EMOTIONS if e != "neutral" and combined[e] >= PRESENT]
    if len(present) >= 2:
        signals.add("mixed_emotions")
    ranked = sorted(emotions.values(), reverse=True)
    reliable = combined[top] >= PRESENT
    close_call = len(ranked) > 1 and ranked[0] - ranked[1] < UNCERTAIN_MARGIN
    if stance and "tone" in signals:
        evidence = "conversational_tone"
    elif stance and "physical_strain" in signals:
        evidence = "physical_state"
    elif not reliable:
        evidence = "weak"
    else:
        evidence = "model"
    # A clause can hold the feeling the whole message blurs. In small talk the
    # model's labels describe tone, so only what the user names counts there.
    heard = {r["label"]: 0.0 for r in outputs[0]}
    for output in outputs:
        for r in output:
            heard[r["label"]] = max(heard.get(r["label"], 0.0), float(r["score"]))
    feelings = {"words": named, "model": [] if stance else model_feelings(heard)}
    return {
        "language": language,
        "response_language": info["response_language"],
        "segments": segments,
        "feelings": feelings,
        "emotions": emotions,
        "top_emotion": top,
        "confidence": emotions[top],
        "strength": round(combined[top], 3),
        "reliable": reliable,
        "uncertain": (not reliable) or close_call or evidence in {"conversational_tone", "physical_state"},
        "evidence": evidence,
        "emotion_support": emotion_support(top, present_labels, valence),
        "secondary_emotions": [e for e in present if e != top],
        "signals": sorted(signals),
        "model_labels": model_labels,
    }


def classify_text(
    text: str, language: str | None = None
) -> tuple[dict[str, float], str | None, float | None]:
    """(emotions, top_emotion, confidence) — the shape fusion expects.

    Uses the same single-message dialogue reading as the deployed pipeline
    (without conversation history, which never changes the emotion anyway)."""
    result = analyze_text(text, language=language, dialogue=detect_dialogue_act(text))
    return result["emotions"], result["top_emotion"], result["confidence"]


# Response generation lives in ml/responses.py; re-exported here so existing
# callers (backend/pipeline.py, scripts) keep importing from text_emotion.
from ml.responses import (  # noqa: E402
    detect_response_intent,
    generate_response,
    generate_response_plan,
)
