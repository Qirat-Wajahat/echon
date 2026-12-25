"""Label-safe fusion and voice/text disagreement analysis."""

import math


SHARED_LABELS = ("angry", "disgust", "fearful", "happy", "neutral", "sad")
BASE_AUDIO_WEIGHT = 0.60
BASE_TEXT_WEIGHT = 0.40
# The two models score on different scales: the text model is sharp and often
# sure of itself when it is wrong, while the December 2026 voice model's
# confidence is calibrated (it is right about as often as it says). When signals
# are combined each distribution is first rescaled with a temperature
# (p ** (1 / T), renormalised) so their confidence is comparable; the weights
# then decide, and the result is always one of the models' own top readings.
# Measured with ml/scripts/eval_fusion_paired.py on the 3,000 paired UrduSER
# clips, speakers unseen by the voice model: 45.0% correct (32.9% with the
# previous voice model), against 44.7% for the voice and 22.9% for the words
# alone. Sharpening the voice further (T = 0.6) scored 45.6%, but then the words
# decided only 11% of disagreements instead of 22%. Those clips are labelled by
# how a line was acted, which flatters the voice; in a real conversation the
# words carry more, so the more even setting is used.
# A temperature never changes a model's own top emotion or ranking.
AUDIO_TEMPERATURE = 1.0
TEXT_TEMPERATURE = 2.0
# Facial expression, only when the user turned the camera on. It is the weakest
# evidence of the three - a face often shows politeness, concentration or
# nothing at all (Barrett et al., 2019) - so it can tip a close call between
# words and voice but cannot outvote them when they agree.
BASE_FACE_WEIGHT = 0.30
FACE_TEMPERATURE = 1.0


def _distribution(scores: dict[str, float] | None) -> dict[str, float]:
    unknown = set(scores or {}) - set(SHARED_LABELS)
    if unknown:
        raise ValueError(f"Emotion labels are incompatible with the shared schema: {sorted(unknown)}")
    values = {label: max(0.0, float((scores or {}).get(label, 0.0))) for label in SHARED_LABELS}
    total = sum(values.values())
    return {label: value / total for label, value in values.items()} if total else {}


def _balanced(distribution: dict[str, float], temperature: float) -> dict[str, float]:
    """`distribution` rescaled as p ** (1 / temperature), renormalised."""
    if not distribution:
        return {}
    scaled = {label: value ** (1.0 / temperature) for label, value in distribution.items()}
    total = sum(scaled.values())
    return {label: value / total for label, value in scaled.items()}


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
    face_scores: dict[str, float] | None = None,
    face_reliability: float = 1.0,
) -> dict:
    """Fuse compatible six-label scores and expose score semantics explicitly.

    `face_scores` is optional; without it the result is exactly the two-signal
    voice/text fusion."""
    audio = _distribution(audio_scores)
    text = _distribution(text_scores)
    face_reliability = max(0.0, min(1.0, face_reliability))
    face = _distribution(face_scores) if face_reliability > 0 else {}
    raw_audio_weight = (
        BASE_AUDIO_WEIGHT * max(0.0, min(1.0, audio_reliability))
        if audio else 0.0
    )
    raw_text_weight = BASE_TEXT_WEIGHT if text else 0.0
    raw_face_weight = BASE_FACE_WEIGHT * face_reliability if face else 0.0
    audio_weight = raw_audio_weight
    text_weight = raw_text_weight
    face_weight = raw_face_weight
    total_weight = audio_weight + text_weight + face_weight
    if total_weight:
        audio_weight /= total_weight
        text_weight /= total_weight
        face_weight /= total_weight
    # Put both on a comparable scale only when both are combined; a single
    # modality (e.g. a typed message) keeps its own scores unchanged.
    balanced = sum(bool(weight) for weight in (audio_weight, text_weight, face_weight)) > 1
    if balanced:
        audio_in = _balanced(audio, AUDIO_TEMPERATURE)
        text_in = _balanced(text, TEXT_TEMPERATURE)
        face_in = _balanced(face, FACE_TEMPERATURE)
    else:
        audio_in, text_in, face_in = audio, text, face

    audio_contributions = {
        label: (audio_weight * audio_in.get(label, 0.0)) if audio else None
        for label in SHARED_LABELS
    }
    text_contributions = {
        label: (text_weight * text_in.get(label, 0.0)) if text else None
        for label in SHARED_LABELS
    }
    face_contributions = {
        label: (face_weight * face_in.get(label, 0.0)) if face else None
        for label in SHARED_LABELS
    }
    fused = {
        label: (
            (audio_contributions[label] or 0.0)
            + (text_contributions[label] or 0.0)
            + (face_contributions[label] or 0.0)
        )
        for label in SHARED_LABELS
    }
    top_emotion = max(fused, key=fused.get) if total_weight else None
    # When the two disagree, the result is one of their own readings, never a
    # third label that merely came second in both (a calm voice + critical
    # words must not come out as "happy"). When they agree it is that label.
    candidates = None
    if balanced:
        tops = {_top(scores)[0] for scores, weight in
                ((audio_in, audio_weight), (text_in, text_weight), (face_in, face_weight)) if scores and weight}
        candidates = sorted(tops, key=SHARED_LABELS.index)
        top_emotion = max(candidates, key=lambda label: (fused[label], -SHARED_LABELS.index(label)))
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
    face_top, face_confidence = _top(face)
    others = {_top(scores)[0] for scores in (audio, text) if scores}
    extra = {}
    if face:
        extra = {
            "face_top_emotion": face_top,
            "face_confidence": face_confidence,
            "face_agrees": face_top in others if others else None,
        }
    return {
        **extra,
        "fused_emotions": fused,
        "final_emotion": top_emotion,
        "final_score": fused[top_emotion] if top_emotion else None,
        "score_type": "uncalibrated_model_score",
        "calibration_status": "not_validated_for_paired_multimodal_probability",
        "fusion_method": ("confidence_balanced_reliability_adjusted" if balanced
                          else "reliability_adjusted_fixed_baseline"),
        "fusion_weights": {"audio": round(audio_weight, 3), "text": round(text_weight, 3),
                           **({"face": round(face_weight, 3)} if face else {})},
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
            # The scores the weights were applied to (see AUDIO_TEMPERATURE).
            "balanced": balanced,
            "temperatures": {"audio": AUDIO_TEMPERATURE, "text": TEXT_TEMPERATURE} if balanced else None,
            "balanced_audio_scores": dict(audio_in) if balanced else None,
            "balanced_text_scores": dict(text_in) if balanced else None,
            # The labels the result was chosen from (each model's own top).
            "candidates": candidates,
            **({"face": {"scores": dict(face), "raw_weight": raw_face_weight, "weight": face_weight,
                         "contributions": face_contributions}} if face else {}),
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
