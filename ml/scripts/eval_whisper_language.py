"""Evaluate Whisper language identification under ECHON's language policy.

Production (backend/pipeline.py): one automatic decode. Detections other than
"en"/"ur" (including "hi") are marked uncertain and the transcript is
withheld; Devanagari output is rejected. Hindi is never mapped to Urdu and
there is no automatic Urdu re-decode. "current_*" metrics measure that path,
including how often supported speech is withheld as uncertain.

"restricted"/"fallback" metrics measure a forced Urdu decode for comparison
only. It approximates the user-selected "Urdu" path (the user declares the
language); it is not applied automatically.

Data: a stratified UrduSER sample (Urdu speech with reference transcripts,
held-out of nothing - Whisper was never trained by this project) and a RAVDESS
sample (English speech).

Run from the project root:
    venv\\Scripts\\python.exe ml\\scripts\\eval_whisper_language.py --per-emotion 20
"""

import argparse
import json
import os
import sys
import time

import librosa
import pandas as pd
from faster_whisper import WhisperModel

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from ml.urdu_text import edit_distance, normalize_for_comparison, script_profile

URDUSER_DIR = os.path.join(PROJECT_ROOT, "ml", "data", "urduser")
RAVDESS_DIR = os.path.join(PROJECT_ROOT, "ml", "data", "ravdess_data")
FOLDER_MAP = {
    "غصہ": "Angry", "خوف": "Fear", "ناگواری": "Disgust", "خوشی": "Happy",
    "غیر جانبدار": "Neutral", "افسردہ": "Sad", "بوریت": "Boredom",
}
RAVDESS_SENTENCES = {"01": "kids are talking by the door", "02": "dogs are sitting by the door"}
DECODE_OPTIONS = {
    "task": "transcribe",
    "beam_size": 1,
    "best_of": 1,
    "temperature": 0,
    "condition_on_previous_text": False,
    "vad_filter": True,
    "vad_parameters": {"min_silence_duration_ms": 500},
}


# Whisper's standard guard against repetition loops: re-decode at a higher
# temperature when the output compresses too well (i.e. repeats itself).
FALLBACK_OPTIONS = {
    **DECODE_OPTIONS,
    "temperature": [0.0, 0.2, 0.4, 0.6],
    "compression_ratio_threshold": 2.4,
}


def decode(model, audio, language=None, options=DECODE_OPTIONS):
    segments, info = model.transcribe(audio, language=language, **options)
    return " ".join(s.text.strip() for s in segments).strip(), info


def current_strategy(model, audio):
    """Production policy: automatic decode only; unsupported detections and
    Devanagari output are withheld ("" transcript), never re-decoded as Urdu."""
    transcript, info = decode(model, audio, options=FALLBACK_OPTIONS)
    raw_detected = info.language
    final_language = raw_detected
    probabilities = dict(info.all_language_probs or [])
    supported_mass = probabilities.get("en", 0.0) + probabilities.get("ur", 0.0)
    if raw_detected not in {"en", "ur"} or (probabilities and supported_mass < 0.5):
        # Same rule as backend/pipeline.py assess_speech_language.
        final_language, transcript = "uncertain", ""
    elif script_profile(transcript)["devanagari"]:
        final_language, transcript = "unsupported", ""
    return transcript, raw_detected, final_language, 1


CODE_SWITCH_PROMPT = (
    "This is a code-switched English and Urdu conversation. "
    "Preserve English words in Latin script and Urdu words in Urdu script."
)


def deployed_prompt_strategy(model, audio):
    """backend/pipeline.py before this fix: free detection plus an English
    code-switching prompt, with no unsupported-detection -> Urdu fallback."""
    transcript, info = decode(model, audio, options={**DECODE_OPTIONS, "initial_prompt": CODE_SWITCH_PROMPT})
    return transcript, info.language


def run_deployed_only(model, clips, out):
    records = []
    for index, clip in enumerate(clips, 1):
        audio, _ = librosa.load(clip["path"], sr=16000)
        text, language = deployed_prompt_strategy(model, audio)
        scripts = script_profile(text)
        unit = "char" if clip["expected"] == "ur" else "word"
        records.append({**clip, "language": language, "transcript": text,
                        "devanagari": scripts["devanagari"] > 0,
                        "latin_only": scripts["latin"] > 0 and not scripts["urdu"] and not scripts["devanagari"],
                        "error": error_rate(clip["reference"], text, unit)})
        print(f"[{index}/{len(clips)}] {clip['expected']} -> {language}", flush=True)
    df = pd.DataFrame(records)
    summary = {}
    for expected, part in df.groupby("expected"):
        summary[expected] = {
            "n": int(len(part)),
            "detected_language_counts": part["language"].value_counts().to_dict(),
            "devanagari_output_rate": float(part["devanagari"].mean()),
            "latin_only_output_rate": float(part["latin_only"].mean()),
            "error_mean": float(part["error"].mean()),
            "error_median": float(part["error"].median()),
        }
    with open(out, "w", encoding="utf-8") as handle:
        json.dump({"strategy": "deployed_prompt", "summary": summary, "records": records}, handle,
                  ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def supported_language_strategy(model, audio, options=DECODE_OPTIONS):
    """Comparison only (not production): forces an Urdu decode for any
    non-English detection, approximating the user-selected Urdu path."""
    _, _, probs = model.detect_language(audio)
    probs = dict(probs)
    detected = max(probs, key=probs.get)
    english = probs.get("en", 0.0)
    language = detected if detected in {"en", "ur"} else "ur"
    transcript, info = decode(model, audio, language=language, options=options)
    return transcript, language, probs.get("ur", 0.0), english


def sample_urduser(per_emotion, seed):
    meta = pd.read_csv(os.path.join(URDUSER_DIR, "metadata_clean.csv"))
    meta = meta[meta["duration_sec"] >= 1]
    rows = []
    for emotion, group in meta.groupby("emotion"):
        # Spread the sample across actors so one speaker does not dominate.
        shuffled = group.sample(frac=1, random_state=seed)
        shuffled = shuffled.assign(turn=shuffled.groupby("actor_id").cumcount())
        picked = shuffled.sort_values("turn", kind="stable").head(per_emotion)
        for _, row in picked.iterrows():
            path = os.path.join(URDUSER_DIR, FOLDER_MAP[emotion], f"{row['file_name']}.wav")
            if os.path.exists(path):
                rows.append({"path": path, "expected": "ur", "reference": row["transcript"],
                             "speaker": f"urduser_{row['actor_id']}", "emotion": emotion})
    return rows


def sample_ravdess(count):
    rows = []
    for actor in sorted(os.listdir(RAVDESS_DIR)):
        for name in sorted(os.listdir(os.path.join(RAVDESS_DIR, actor)))[::12]:
            statement = name.split("-")[4]
            rows.append({"path": os.path.join(RAVDESS_DIR, actor, name), "expected": "en",
                         "reference": RAVDESS_SENTENCES[statement], "speaker": actor, "emotion": None})
    return rows[:count]


def error_rate(reference, hypothesis, unit):
    ref = normalize_for_comparison(reference)
    hyp = normalize_for_comparison(hypothesis)
    ref_units, hyp_units = (ref.split(), hyp.split()) if unit == "word" else (list(ref), list(hyp))
    return edit_distance(ref_units, hyp_units) / max(1, len(ref_units))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-emotion", type=int, default=20)
    parser.add_argument("--english", type=int, default=40)
    parser.add_argument("--model", default="small")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--deployed-only", action="store_true",
                        help="measure only the pre-fix deployed prompt strategy")
    parser.add_argument("--out", default=os.path.join(PROJECT_ROOT, "ml", "reports", "whisper_language_eval.json"))
    args = parser.parse_args()

    model = WhisperModel(args.model, device="cpu", compute_type="int8",
                         cpu_threads=max(1, min(8, os.cpu_count() or 1)))
    clips = sample_urduser(args.per_emotion, args.seed) + sample_ravdess(args.english)
    if args.deployed_only:
        run_deployed_only(model, clips, args.out)
        return
    records = []
    for index, clip in enumerate(clips, 1):
        audio, _ = librosa.load(clip["path"], sr=16000)
        t0 = time.perf_counter()
        cur_text, cur_detected, cur_final, cur_decodes = current_strategy(model, audio)
        t1 = time.perf_counter()
        res_text, res_language, p_urdu, p_english = supported_language_strategy(model, audio)
        t2 = time.perf_counter()
        fb_text, _, _, _ = supported_language_strategy(model, audio, FALLBACK_OPTIONS)
        t3 = time.perf_counter()
        record = {
            **{k: clip[k] for k in ("path", "expected", "speaker", "emotion", "reference")},
            "current_detected": cur_detected,
            "current_final_language": cur_final,
            "current_decodes": cur_decodes,
            "current_transcript": cur_text,
            "current_devanagari": script_profile(cur_text)["devanagari"] > 0,
            "current_seconds": t1 - t0,
            "restricted_language": res_language,
            "restricted_p_urdu": p_urdu,
            "restricted_p_english": p_english,
            "restricted_transcript": res_text,
            "restricted_devanagari": script_profile(res_text)["devanagari"] > 0,
            "restricted_seconds": t2 - t1,
            "fallback_transcript": fb_text,
            "fallback_seconds": t3 - t2,
        }
        unit = "char" if clip["expected"] == "ur" else "word"
        record["current_error"] = error_rate(clip["reference"], cur_text, unit)
        record["restricted_error"] = error_rate(clip["reference"], res_text, unit)
        record["fallback_error"] = error_rate(clip["reference"], fb_text, unit)
        records.append(record)
        print(f"[{index}/{len(clips)}] {clip['expected']} cur={cur_detected}->{cur_final} "
              f"res={res_language} err {record['current_error']:.2f}/{record['restricted_error']:.2f}"
              f"/{record['fallback_error']:.2f}",
              flush=True)

    df = pd.DataFrame(records)
    summary = {}
    for expected, part in df.groupby("expected"):
        summary[expected] = {
            "n": int(len(part)),
            "speakers": int(part["speaker"].nunique()),
            "current_first_pass_language_counts": part["current_detected"].value_counts().to_dict(),
            "current_unsupported_detector_rate": float(
                (~part["current_detected"].isin({"en", "ur"})).mean()),
            "current_final_language_counts": part["current_final_language"].value_counts().to_dict(),
            "current_devanagari_output_rate": float(part["current_devanagari"].mean()),
            "current_withheld_rate": float(
                part["current_final_language"].isin({"uncertain", "unsupported"}).mean()),
            "current_mean_decodes": float(part["current_decodes"].mean()),
            # Error over clips the policy accepted (withheld clips score 1.0
            # in current_error_mean because their transcript is empty).
            "current_error_mean_accepted": float(
                part.loc[~part["current_final_language"].isin({"uncertain", "unsupported"}),
                         "current_error"].mean()),
            "current_error_mean": float(part["current_error"].mean()),
            "current_seconds_mean": float(part["current_seconds"].mean()),
            "restricted_language_accuracy": float((part["restricted_language"] == expected).mean()),
            "restricted_devanagari_output_rate": float(part["restricted_devanagari"].mean()),
            "restricted_error_mean": float(part["restricted_error"].mean()),
            "restricted_seconds_mean": float(part["restricted_seconds"].mean()),
            "restricted_error_median": float(part["restricted_error"].median()),
            "fallback_error_mean": float(part["fallback_error"].mean()),
            "fallback_error_median": float(part["fallback_error"].median()),
            "fallback_seconds_mean": float(part["fallback_seconds"].mean()),
            "current_error_median": float(part["current_error"].median()),
            "current_runaway_rate": float((part["current_error"] > 1.5).mean()),
            "fallback_runaway_rate": float((part["fallback_error"] > 1.5).mean()),
            "error_unit": "CER (normalized Urdu script)" if expected == "ur" else "WER",
        }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump({"model": args.model, "summary": summary, "records": records}, handle,
                  ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
