"""Label-safe fusion and voice/text disagreement analysis."""

import math


SHARED_LABELS = ("angry", "disgust", "fearful", "happy", "neutral", "sad")
BASE_AUDIO_WEIGHT = 0.60
BASE_TEXT_WEIGHT = 0.40


def _distribution(scores: dict[str, float] | None) -> dict[str, float]:
    unknown = set(scores or {}) - set(SHARED_LABELS)
    if unknown:
        raise ValueError(f"Emotion labels are incompatible with the shared schema: {sorted(unknown)}")
    values = {label: max(0.0, float((scores or {}).get(label, 0.0))) for label in SHARED_LABELS}
    total = sum(values.values())
    return {label: value / total for label, value in values.items()} if total else {}


def _top(scores: dict[str, float] | None) -> tuple[str | None, float | None]:
    if not scores:
        return None, None
    label = max(scores, key=scores.get)
    return label, float(scores[label])


def _jensen_shannon(left: dict[str, float], right: dict[str, float]) -> float:
    if not left or not right:
        return 0.0
    midpoint = {label: (left[label] + right[label]) / 2 for label in SHARED_LABELS}

    def kl_divergence(source: dict[str, float]) -> float:
        return sum(
            source[label] * math.log(source[label] / midpoint[label], 2)
            for label in SHARED_LABELS
            if source[label] > 0 and midpoint[label] > 0
        )

    return max(0.0, min(1.0, (kl_divergence(left) + kl_divergence(right)) / 2))


def analyze_conflict(
    audio_scores: dict[str, float] | None,
    text_scores: dict[str, float] | None,
    audio_reliability: float = 1.0,
) -> dict:
    """Classify agreement/disagreement without inferring sarcasm as fact."""
    audio_top, audio_confidence = _top(audio_scores)
    text_top, text_confidence = _top(text_scores)

    if audio_top is None and text_top is None:
        return {
            "signal_agreement": None,
            "conflict_type": "no_modalities",
            "conflict_strength": None,
            "conflict_strength_method": None,
        }
    if audio_top is None:
        return {
            "signal_agreement": None,
            "conflict_type": "audio_missing",
            "conflict_strength": None,
            "conflict_strength_method": None,
        }
    if text_top is None:
        return {
            "signal_agreement": None,
            "conflict_type": "text_missing",
            "conflict_strength": None,
            "conflict_strength_method": None,
        }
    if audio_reliability <= 0:
        return {
            "signal_agreement": None,
            "conflict_type": "audio_unreliable",
            "conflict_strength": None,
            "conflict_strength_method": None,
        }

    agreement = audio_top == text_top
    divergence = _jensen_shannon(_distribution(audio_scores), _distribution(text_scores))
    confidence_factor = min(audio_confidence or 0.0, text_confidence or 0.0)
    strength = round(divergence * confidence_factor, 3)
    return {
        "signal_agreement": agreement,
        "conflict_type": "none" if agreement else "voice_text_disagreement",
        "conflict_strength": strength if not agreement else 0.0,
        "conflict_strength_method": "heuristic_confidence_weighted_jensen_shannon",
    }


def fuse_predictions(
    audio_scores: dict[str, float] | None,
    text_scores: dict[str, float] | None,
    audio_reliability: float = 1.0,
) -> dict:
    """Fuse compatible six-label scores and expose score semantics explicitly."""
    audio = _distribution(audio_scores)
    text = _distribution(text_scores)
    raw_audio_weight = (
        BASE_AUDIO_WEIGHT * max(0.0, min(1.0, audio_reliability))
        if audio else 0.0
    )
    raw_text_weight = BASE_TEXT_WEIGHT if text else 0.0
    audio_weight = raw_audio_weight
    text_weight = raw_text_weight
    total_weight = audio_weight + text_weight
    if total_weight:
        audio_weight /= total_weight
        text_weight /= total_weight

    audio_contributions = {
        label: (audio_weight * audio.get(label, 0.0)) if audio else None
        for label in SHARED_LABELS
    }
    text_contributions = {
        label: (text_weight * text.get(label, 0.0)) if text else None
        for label in SHARED_LABELS
    }
    fused = {
        label: (
            (audio_contributions[label] or 0.0)
            + (text_contributions[label] or 0.0)
        )
        for label in SHARED_LABELS
    }
    top_emotion = max(fused, key=fused.get) if total_weight else None
    ranking = (
        sorted(
            fused.items(),
            key=lambda item: (-item[1], SHARED_LABELS.index(item[0]))
        )
        if total_weight else []
    )
    highest = ranking[0] if ranking else None
    second = ranking[1] if len(ranking) > 1 else None
    conflict = analyze_conflict(audio_scores, text_scores, audio_reliability)
    return {
        "fused_emotions": fused,
        "final_emotion": top_emotion,
        "final_score": fused[top_emotion] if top_emotion else None,
        "score_type": "uncalibrated_model_score",
        "calibration_status": "not_validated_for_paired_multimodal_probability",
        "fusion_method": "reliability_adjusted_fixed_baseline",
        "fusion_weights": {"audio": round(audio_weight, 3), "text": round(text_weight, 3)},
        "fusion_diagnostic": {
            "available": {"audio": bool(audio), "text": bool(text)},
            "raw_weights": {
                "audio": raw_audio_weight,
                "text": raw_text_weight,
            },
            "normalized_weights": {
                "audio": audio_weight,
                "text": text_weight,
            },
            "audio_scores": dict(audio) if audio else None,
            "text_scores": dict(text) if text else None,
            "audio_contributions": audio_contributions,
            "text_contributions": text_contributions,
            "fused_scores": dict(fused),
            "highest": {
                "emotion": highest[0],
                "score": highest[1],
            } if highest else None,
            "second_highest": {
                "emotion": second[0],
                "score": second[1],
            } if second else None,
            "margin": highest[1] - second[1] if highest and second else None,
        },
        **conflict,
    }
