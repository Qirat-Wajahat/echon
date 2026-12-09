"""Evaluate mixed-script Whisper decoding and conservative word recovery.

The production pipeline uses automatic decoding only. Unsupported Whisper
detections (including "hi") are marked uncertain and Devanagari output is
rejected; neither is re-decoded as Urdu. The forced-Urdu decode is reported for
comparison (it matches the user-selected "Urdu" path). The legacy prompt is
measured separately and is not used in the production decode.

  default          stratified UrduSER clips (pure Urdu speech) and RAVDESS
                   clips (English): does the prompt hurt plain transcription
                   or leak its own words into transcripts?
  --sample FILE    compare automatic, forced-Urdu, and legacy-prompt decodes
                   on one recording, then apply mixed-script word recovery
  --reference TEXT optional reference for the sample's preservation metrics
  --recordings D   your own recordings: D/*.wav (or .m4a/.webm) plus
                   D/references.csv with columns file,reference written in
                   the target format (Urdu script, English words in Latin).
                   Reports how many English reference words come out in
                   Latin letters, and the error rate.

Note: UrduSER references spell English loanwords in Urdu script ("سوری"), so
a correct Latin "sorry" counts as an error there; Latin words produced are
listed so they can be judged by eye.

    venv\\Scripts\\python.exe ml\\scripts\\eval_mixed_script_transcription.py --per-emotion 6 --english 12
"""

import argparse
import csv
import difflib
import json
import re
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "ml" / "scripts"))

import pipeline  # noqa: E402
from eval_whisper_language import error_rate, sample_ravdess, sample_urduser  # noqa: E402
from ml.mixed_script import recover_english_words  # noqa: E402

LATIN_WORD = re.compile(r"[A-Za-z][A-Za-z']*")
TRANSCRIPT_WORD = re.compile(r"[A-Za-z][A-Za-z']*|[\u0621-\u064a\u066e-\u06d3]+")
CODE_SWITCH_PROMPT = (
    "This is a code-switched English and Urdu conversation. "
    "Preserve English words in Latin script and Urdu words in Urdu script."
)
PROMPT_WORDS = {word.lower() for word in LATIN_WORD.findall(CODE_SWITCH_PROMPT)}
DECODE_OPTIONS = {
    "task": "transcribe",
    "beam_size": 1,
    "best_of": 1,
    "temperature": [0.0, 0.2, 0.4, 0.6],
    "compression_ratio_threshold": 2.4,
    "condition_on_previous_text": False,
    "vad_filter": True,
    "vad_parameters": {"min_silence_duration_ms": 500},
}


def run_clip(path, prompt_on):
    t = time.perf_counter()
    if prompt_on:
        audio = pipeline.decode_audio(str(path), sampling_rate=16000)
        segments, info = pipeline.whisper_model.transcribe(
            audio, **DECODE_OPTIONS, initial_prompt=CODE_SWITCH_PROMPT
        )
        text = " ".join(segment.text.strip() for segment in segments).strip()
        language = info.language
    else:
        text, language, _ = pipeline.transcribe_audio(str(path))
    return text, language, time.perf_counter() - t


def evaluate_sample(path, reference=None):
    """Compare real decode paths and post-processing on one recording."""
    audio = pipeline.decode_audio(str(path), sampling_rate=16000)
    detected_language, language_probability = pipeline.detect_spoken_language(audio)

    def decode(strategy, **kwargs):
        started = time.perf_counter()
        segments, info = pipeline.whisper_model.transcribe(
            audio, **DECODE_OPTIONS, **kwargs
        )
        segments = list(segments)
        text = " ".join(segment.text.strip() for segment in segments).strip()
        confidence_values = [
            1.0 - float(segment.no_speech_prob)
            for segment in segments
            if segment.no_speech_prob is not None
        ]
        return {
            "strategy": strategy,
            "detected_language": info.language,
            "transcript": text,
            "confidence": (
                sum(confidence_values) / len(confidence_values)
                if confidence_values else None
            ),
            "seconds": round(time.perf_counter() - started, 2),
        }

    automatic = decode("automatic")
    forced_urdu = decode("forced_urdu", language="ur")
    prompted = decode("legacy_prompt", initial_prompt=CODE_SWITCH_PROMPT)
    selected = automatic
    selected_strategy = "automatic"
    language_status, _ =pipeline.assess_speech_language(automatic["detected_language"])
    if pipeline.has_devanagari(selected["transcript"]):
        final_transcript = ""
        selected_strategy = "automatic_devanagari_rejected"
    elif language_status == "uncertain":
        final_transcript = ""
        selected_strategy = "automatic_language_uncertain"
    else:
        final_transcript = recover_english_words(
            selected["transcript"], selected["confidence"]
        )

    metrics = {
        "english_words_correctly_preserved": None,
        "urdu_words_correctly_preserved": None,
        "incorrectly_changed_words": None,
    }
    if reference is not None:
        expected_words = TRANSCRIPT_WORD.findall(reference)
        actual_words = TRANSCRIPT_WORD.findall(final_transcript)
        expected_english = [word.lower() for word in LATIN_WORD.findall(reference)]
        actual_english = {word.lower() for word in LATIN_WORD.findall(final_transcript)}
        expected_urdu = {
            word for word in expected_words if not re.fullmatch(r"[A-Za-z][A-Za-z']*", word)
        }
        actual_urdu = {
            word for word in actual_words if not re.fullmatch(r"[A-Za-z][A-Za-z']*", word)
        }
        metrics["english_words_correctly_preserved"] = [
            word for word in expected_english if word in actual_english
        ]
        metrics["urdu_words_correctly_preserved"] = sorted(expected_urdu & actual_urdu)
        metrics["incorrectly_changed_words"] = [
            {"expected": expected_words[i1:i2], "actual": actual_words[j1:j2]}
            for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(
                a=expected_words, b=actual_words, autojunk=False
            ).get_opcodes()
            if tag == "replace"
        ]

    return {
        "file": str(path),
        "reference": reference,
        "detected_language": detected_language,
        "language_probability": language_probability,
        "decoding_strategies": {
            "automatic": automatic,
            "forced_urdu": forced_urdu,
            "legacy_prompt": prompted,
        },
        "selected_decode_strategy": selected_strategy,
        "selected_decode_language": selected["detected_language"],
        "raw_whisper_output": automatic["transcript"],
        "selected_decoder_output": selected["transcript"],
        "post_processed_transcript": final_transcript,
        "final_transcript": final_transcript,
        "transcription_confidence": selected["confidence"],
        "english_words_in_final": LATIN_WORD.findall(final_transcript),
        **metrics,
    }


def leaked(text, reference):
    """Prompt words in the output that the reference does not contain."""
    ref = reference.lower()
    return sorted({w.lower() for w in LATIN_WORD.findall(text)} & PROMPT_WORDS - set(ref.split()))


def benchmark(per_emotion, english, seed):
    clips = sample_urduser(per_emotion, seed) + sample_ravdess(english)
    records = []
    for i, clip in enumerate(clips, 1):
        row = {"expected": clip["expected"], "reference": clip["reference"], "path": clip["path"]}
        unit = "char" if clip["expected"] == "ur" else "word"
        for name, on in (("off", False), ("on", True)):
            text, language, seconds = run_clip(clip["path"], on)
            row[name] = {"text": text, "language": language, "seconds": round(seconds, 2),
                         "error": round(error_rate(clip["reference"], text, unit), 3),
                         "latin_words": LATIN_WORD.findall(text),
                         "prompt_leak": leaked(text, clip["reference"])}
        records.append(row)
        print(f"[{i}/{len(clips)}] {clip['expected']} err off/on "
              f"{row['off']['error']:.2f}/{row['on']['error']:.2f} latin_on={row['on']['latin_words']}",
              flush=True)

    summary = {}
    for expected in ("ur", "en"):
        part = [r for r in records if r["expected"] == expected]
        if not part:
            continue
        s = {"n": len(part)}
        for name in ("off", "on"):
            errors = sorted(r[name]["error"] for r in part)
            s[name] = {
                "error_mean": round(sum(errors) / len(errors), 3),
                "error_median": errors[len(errors) // 2],
                "clips_with_latin_words": sum(bool(r[name]["latin_words"]) for r in part),
                "clips_with_prompt_leak": sum(bool(r[name]["prompt_leak"]) for r in part),
                "seconds_mean": round(sum(r[name]["seconds"] for r in part) / len(part), 2),
            }
        s["latin_words_with_prompt"] = sorted({w for r in part for w in r["on"]["latin_words"]})
        summary[expected] = s
    return {"summary": summary, "records": records}


def recordings(directory):
    directory = Path(directory)
    references = {}
    with open(directory / "references.csv", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            references[row["file"]] = row["reference"]
    records = []
    for name, reference in references.items():
        english = [w.lower() for w in LATIN_WORD.findall(reference)]
        row = {"file": name, "reference": reference}
        for label, on in (("off", False), ("on", True)):
            text, language, seconds = run_clip(directory / name, on)
            produced = {w.lower() for w in LATIN_WORD.findall(text)}
            row[label] = {"text": text, "language": language, "seconds": round(seconds, 2),
                          "english_words_kept_latin": f"{sum(w in produced for w in english)}/{len(english)}",
                          "error": round(error_rate(reference, text, "char"), 3),
                          "prompt_leak": leaked(text, reference)}
        records.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    return {"records": records}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-emotion", type=int, default=6)
    parser.add_argument("--english", type=int, default=12)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--recordings", help="folder with audio files and references.csv")
    parser.add_argument("--sample", help="compare decode paths for one audio file")
    parser.add_argument("--reference", help="optional exact transcript for --sample")
    parser.add_argument("--out", help="write the evaluation JSON to this path")
    args = parser.parse_args()

    if args.sample:
        report = evaluate_sample(args.sample, args.reference)
        name = "mixed_script_sample_eval.json"
    elif args.recordings:
        report, name = recordings(args.recordings), "mixed_script_transcription_recordings.json"
    else:
        report, name = benchmark(args.per_emotion, args.english, args.seed), "mixed_script_transcription_eval.json"
    if not args.sample:
        report["prompt"] = "legacy prompt compared separately; not used by the pipeline"
    out = Path(args.out) if args.out else PROJECT_ROOT / "ml" / "reports" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report.get("summary", {}), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
