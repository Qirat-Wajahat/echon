"""Reconstruct how ECHON fused one recording, from its transcript and scores.

Uses the real text pipeline (ml.text_emotion.analyze_text) and the real fusion
(ml.fusion.fuse_predictions). Given the six scores a user saw, it tests both
readings of them: (a) they were the audio model's probabilities, and (b) they
were the fused scores, in which case the audio distribution that would have
produced them is recovered by inverting the fusion formula.

    venv\\Scripts\\python.exe ml\\scripts\\diagnose_fusion_example.py
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from ml import fusion  # noqa: E402
from ml.text_emotion import analyze_text  # noqa: E402

LABELS = fusion.SHARED_LABELS

EXAMPLES = {
    "4_mixed_happy": {
        "observed": {"angry": 0.219, "neutral": 0.212, "sad": 0.179, "fearful": 0.153,
                     "disgust": 0.130, "happy": 0.108},
        "actual_transcript": "ہمارے پروڈیک کی دمانسٹریشن بہت جانتے ہیں ہمارے کام کو پریشیئت کیا",
        "intended_transcript": "ہمارے project کی demonstration بہت اچھی رہی۔ Teacher نے ہمارے کام کو appreciate کیا۔",
    },
}


def pct(scores):
    return {k: round(scores[k] * 100, 1) for k in sorted(scores, key=scores.get, reverse=True)}


def text_reading(transcript):
    result = analyze_text(transcript, whisper_language="ur")
    return result, {k: result["emotions"].get(k, 0.0) for k in LABELS}


def main():
    report = {}
    for name, example in EXAMPLES.items():
        observed = example["observed"]
        actual, text_actual = text_reading(example["actual_transcript"])
        intended, text_intended = text_reading(example["intended_transcript"])

        # (a) observed = audio probabilities, reliability 1.0
        fused_a = fusion.fuse_predictions(observed, text_actual)
        # (b) observed = fused scores -> invert fused = 0.6*audio + 0.4*text
        wa, wt = fusion.BASE_AUDIO_WEIGHT, fusion.BASE_TEXT_WEIGHT
        implied_audio = {k: (observed[k] - wt * text_actual[k]) / wa for k in LABELS}
        consistent = all(v >= -0.01 for v in implied_audio.values())
        with_intended_text = fusion.fuse_predictions(
            {k: max(0.0, v) for k, v in implied_audio.items()} if consistent else observed,
            text_intended)

        report[name] = {
            "text_from_actual_transcript": {
                "language": actual["language"], "top": actual["top_emotion"],
                "strength": actual["strength"], "reliable": actual["reliable"],
                "signals": actual["signals"], "scores_pct": pct(text_actual)},
            "text_from_intended_transcript": {
                "language": intended["language"], "top": intended["top_emotion"],
                "strength": intended["strength"], "reliable": intended["reliable"],
                "signals": intended["signals"], "scores_pct": pct(text_intended)},
            "reading_a_observed_is_audio": {
                "fused_top": fused_a["final_emotion"], "fused_pct": pct(fused_a["fused_emotions"]),
                "conflict_type": fused_a["conflict_type"]},
            "reading_b_observed_is_fused": {
                "implied_audio_pct": {k: round(v * 100, 1) for k, v in implied_audio.items()},
                "implied_audio_is_a_valid_distribution": consistent,
                "fused_top_if_transcript_were_correct": with_intended_text["final_emotion"],
                "fused_pct_if_transcript_were_correct": pct(with_intended_text["fused_emotions"])},
        }
    out = PROJECT_ROOT / "ml" / "reports" / "fusion_example_diagnosis.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
