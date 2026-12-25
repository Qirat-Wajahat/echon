"""Interpret voice/text emotional disagreement for the conversation layer.

ml/fusion.py already decides whether the top audio and text labels differ
(`conflict_type`, `conflict_strength`). That is too coarse for conversation:
"sad" voice with "angry" words is a difference but not a contradiction, and a
low-confidence or noisy audio reading should never lead to "your voice sounds
sad". This module takes fusion's output plus each modality's reliability and
returns a structured decision: is there a meaningful disagreement, are the
signals reliable enough to mention it, has it already been raised, and which
conversational strategy fits.

Thresholds live in DISAGREEMENT_CONFIG and can be overridden per call:
  min_audio_confidence  0.55  unseen speakers, December 2026 voice model: at
                              top probability >= 0.55, "this voice sounds
                              negative" was right 79% of the time in Urdu and
                              90% in English when negative and other speech are
                              equally common (74% and 85% in noise). At 0.40 it
                              was 72% in Urdu, too low to remark on someone's
                              tone
  min_audio_reliability 1.00  ml.audio_features quality check: any flag
                              (very short, noisy, few voiced frames) blocks
                              voice remarks
  min_text_strength     1.00  the text model's own tuned per-label threshold
  clarification_memory  2     turns after a clarification during which ECHON
                              will not raise the same observation again

Model scores are evidence about how speech *sounds* and what words *express*,
never proof of how someone feels; instructions below say so explicitly.
"""

DISAGREEMENT_CONFIG = {
    "min_audio_confidence": 0.55,
    "min_audio_reliability": 1.00,
    "min_text_strength": 1.00,
    "clarification_memory": 2,
}

VALENCE = {"happy": "positive", "neutral": "neutral",
           "sad": "negative", "angry": "negative", "fearful": "negative", "disgust": "negative"}

CLARIFYING_STRATEGIES = {"gently_clarify", "gently_note"}

# (text valence, voice valence) -> (disagreement type, strategy). Pairs not
# listed (agreement, same-valence differences, positive words said calmly)
# are not meaningful contradictions.
MEANINGFUL = {
    ("positive", "negative"): ("positive_text_negative_voice", "gently_clarify"),
    ("neutral", "negative"): ("neutral_text_negative_voice", "gently_clarify"),
    ("negative", "positive"): ("negative_text_positive_voice", "gently_clarify"),
    ("negative", "neutral"): ("negative_text_calm_voice", "gently_note"),
}

INSTRUCTIONS = {
    "positive_text_negative_voice": (
        "The user's words sound positive while their voice sounds {audio}. Mention this gently and "
        "tentatively (e.g. 'I might be misreading it'), then ask how they are feeling. Do not assume "
        "how they actually feel."),
    "neutral_text_negative_voice": (
        "The user's words are matter-of-fact (e.g. saying they are fine) while their voice sounds "
        "{audio}. Gently and tentatively mention the difference and leave room for them to say more. "
        "Do not insist or assume."),
    "negative_text_positive_voice": (
        "The user describes something {text} while their voice sounds fairly upbeat. Acknowledge what "
        "they said, note tentatively that they sound upbeat, and ask how they feel about it. Do not "
        "assume either signal is the true one."),
    "negative_text_calm_voice": (
        "The user describes something {text} in a calm voice. Respond mainly to what they said; you may "
        "briefly note they sound calm, without implying they are not affected."),
    "acknowledge_clarification": (
        "Earlier you asked about a difference between the user's words and voice. Accept their answer "
        "at face value, do not raise it again, and continue the conversation naturally."),
    "respond_cautiously": (
        "The emotional signals are weak or uncertain. Do not name an emotion; respond to the content "
        "and, if helpful, ask an open question."),
    "normal": "Respond naturally to what the user said.",
}


def _top(scores: dict | None) -> tuple[str | None, float]:
    if not scores:
        return None, 0.0
    label = max(scores, key=scores.get)
    return label, float(scores[label])


def _recent_strategies(history: list[dict] | None, turns: int) -> list[str]:
    return [turn.get("strategy") or "" for turn in (history or [])[-turns:]]


def interpret_disagreement(
    fusion: dict,
    audio_emotions: dict | None,
    text_emotion: str | None,
    text_strength: float | None,
    audio_quality: dict | None = None,
    history: list[dict] | None = None,
    config: dict | None = None,
) -> dict:
    """Decide whether and how a voice/text difference should shape the reply.

    `fusion` is the output of ml.fusion.fuse_predictions. `history` turns may
    carry the `strategy` ECHON used, so an observation the user has already
    answered is not raised again.
    """
    cfg = {**DISAGREEMENT_CONFIG, **(config or {})}
    audio_emotion, audio_confidence = _top(audio_emotions)
    quality = audio_quality or {}
    reliability_value = float(quality.get("reliability", 1.0 if audio_emotions else 0.0))

    reasons = []
    if not audio_emotion:
        reasons.append("audio_unavailable")
    else:
        if reliability_value < cfg["min_audio_reliability"]:
            reasons.append("poor_audio_quality")
        if audio_confidence < cfg["min_audio_confidence"]:
            reasons.append("low_audio_confidence")
    if not text_emotion:
        reasons.append("text_unavailable")
    elif (text_strength or 0.0) < cfg["min_text_strength"]:
        reasons.append("low_text_confidence")
    reliability = "sufficient" if not reasons else reasons[0]

    text_valence = VALENCE.get(text_emotion)
    voice_valence = VALENCE.get(audio_emotion)
    detected = fusion.get("conflict_type") == "voice_text_disagreement"
    disagreement_type, strategy = MEANINGFUL.get((text_valence, voice_valence), (None, "normal"))
    if detected and disagreement_type is None:
        disagreement_type = ("same_valence_difference" if text_valence == voice_valence
                             else "minor_difference")
    meaningful = detected and strategy in CLARIFYING_STRATEGIES

    should_mention = meaningful and reliability == "sufficient"
    suppressed_reason = None
    if meaningful and not should_mention:
        suppressed_reason = reliability
        strategy = "respond_cautiously" if "low_text_confidence" in reasons else "normal"

    recent = _recent_strategies(history, cfg["clarification_memory"])
    if any(s in CLARIFYING_STRATEGIES for s in recent):
        # ECHON already raised a difference. Whatever the user answered, take
        # it at face value instead of challenging them again.
        if should_mention:
            suppressed_reason = "recently_clarified"
        should_mention = False
        if recent and recent[-1] in CLARIFYING_STRATEGIES:
            strategy = "acknowledge_clarification"
        elif strategy in CLARIFYING_STRATEGIES:
            strategy = "normal"

    if strategy == "normal" and not text_emotion and not audio_emotion:
        strategy = "respond_cautiously"

    instruction = INSTRUCTIONS.get(
        disagreement_type if should_mention else strategy, INSTRUCTIONS["normal"]
    ).format(audio=audio_emotion or "", text=text_emotion or "")
    return {
        "disagreement_detected": detected,
        "meaningful": meaningful,
        "disagreement_type": disagreement_type,
        "text_emotion": text_emotion,
        "audio_emotion": audio_emotion,
        "text_strength": round(text_strength, 3) if text_strength is not None else None,
        "audio_confidence": round(audio_confidence, 3) if audio_emotion else None,
        "audio_quality_flags": list(quality.get("quality_flags", [])),
        "reliability": reliability,
        "reliability_reasons": reasons,
        "should_mention": should_mention,
        "suppressed_reason": suppressed_reason,
        "response_strategy": strategy,
        "response_instruction": instruction,
        "thresholds": cfg,
    }
