"""Compare Whisper decoding strategies on English, Urdu and Urdu-English
code-switched speech.

Categories are scored separately: pure English (RAVDESS), pure Urdu (UrduSER)
and mixed (ml/data/eval/asr_codeswitch: synthetic edge-tts clips plus any real
recordings added to manifest_real.json). Reference format for mixed speech is
ECHON's own: Urdu words in Urdu script, English words in Latin script.

Strategies (decoding options are the pipeline's own; see backend/pipeline.py):
  S0_auto           current automatic mode: language=None, then ECHON's
                    language policy ("hi"/other detections and Devanagari
                    output are withheld -> empty transcript)
  S1_forced_ur      current "Urdu / mixed" selection: language="ur"
  S2_ur_codeswitch  language="ur" + a code-switched initial prompt (Urdu
                    script with English words in Latin script)
  S3_multilingual   language=None with per-segment language detection
                    (faster-whisper multilingual=True), same policy as S0
  S2 on the medium model (--medium) to see whether a larger model is worth it

Metrics per category: WER, CER, English-word preservation (reference Latin
words found in Latin script), Urdu-word preservation, script correctness,
switch-point recognition, missing (deleted) and extra/duplicated words,
withheld rate, latency, real-time factor and process memory.

Use --split dev to choose settings; score --split test once.
    venv/Scripts/python ml/scripts/eval_codeswitch_asr.py --split dev
    venv/Scripts/python ml/scripts/eval_codeswitch_asr.py --split test --medium
"""

import argparse
import difflib
import json
import os
import re
import sys
import time

import psutil
from faster_whisper import WhisperModel, decode_audio

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "ml", "scripts"))

from eval_whisper_language import sample_ravdess, sample_urduser  # noqa: E402
from ml.mixed_script import recover_english_words  # noqa: E402
from ml.urdu_text import edit_distance, normalize_for_comparison  # noqa: E402
from ml.whisper_codeswitch import CODE_SWITCH_PROMPT, DECODE_OPTIONS  # noqa: E402

DATA_DIR = os.path.join(PROJECT_ROOT, "ml", "data", "eval", "asr_codeswitch")
LATIN = re.compile(r"^[a-z0-9']+$")
URDU = re.compile(r"[؀-ۿ]")
DEVANAGARI = re.compile(r"[ऀ-ॿ]")
SUPPORTED = {"en", "ur"}


def script_of(token):
    if DEVANAGARI.search(token):
        return "devanagari"
    if URDU.search(token):
        return "urdu"
    return "latin" if LATIN.match(token) else "other"


def policy(text, info):
    """ECHON's automatic-mode policy (backend/pipeline.py::assess_speech_language)."""
    if DEVANAGARI.search(text):
        return "", "devanagari_rejected"
    if info.language not in SUPPORTED:
        return "", f"withheld_{info.language}"
    probabilities = dict(getattr(info, "all_language_probs", None) or [])
    if probabilities and sum(probabilities.get(c, 0.0) for c in SUPPORTED) < 0.5:
        return "", "withheld_low_probability"
    return text, None


def run_strategy(model, name, audio):
    started = time.perf_counter()
    if name in ("S0_auto", "S3_multilingual"):
        extra = {"multilingual": True} if name == "S3_multilingual" else {}
        segments, info = model.transcribe(audio, **DECODE_OPTIONS, **extra)
        segments = list(segments)
        raw = " ".join(s.text.strip() for s in segments).strip()
        text, withheld = policy(raw, info)
        detected = info.language
    else:
        extra = {"initial_prompt": CODE_SWITCH_PROMPT} if name.startswith("S2") else {}
        segments, info = model.transcribe(audio, language="ur", **DECODE_OPTIONS, **extra)
        segments = list(segments)
        raw = " ".join(s.text.strip() for s in segments).strip()
        text, withheld = (raw, "devanagari_rejected") if DEVANAGARI.search(raw) else (raw, None)
        if withheld:
            text = ""
        detected = "ur(forced)"
    if text:
        # As in the pipeline: confidence = mean(1 - no_speech_prob).
        values = [1.0 - s.no_speech_prob for s in segments if s.no_speech_prob is not None]
        text = recover_english_words(text, sum(values) / len(values) if values else None)
    return {"hypothesis": text, "raw": raw, "withheld": withheld, "detected": detected,
            "latency_s": round(time.perf_counter() - started, 3)}


def score(reference, hypothesis, category):
    ref = normalize_for_comparison(reference).split()
    hyp = normalize_for_comparison(hypothesis).split()
    ref_chars, hyp_chars = list(" ".join(ref)), list(" ".join(hyp))
    result = {
        "wer": edit_distance(ref, hyp) / max(1, len(ref)),
        "cer": edit_distance(ref_chars, hyp_chars) / max(1, len(ref_chars)),
    }
    matcher = difflib.SequenceMatcher(a=ref, b=hyp, autojunk=False)
    matched_ref = set()
    missing = extra = 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            matched_ref.update(range(i1, i2))
        if tag in ("delete", "replace"):
            missing += max(0, (i2 - i1) - (j2 - j1)) if tag == "replace" else i2 - i1
        if tag in ("insert", "replace"):
            extra += max(0, (j2 - j1) - (i2 - i1)) if tag == "replace" else j2 - j1
    result["missing_words"] = missing
    result["extra_words"] = extra
    # Words repeated back to back in the output but not in the reference
    # (Whisper's repetition loops).
    ref_repeats = sum(1 for a, b in zip(ref, ref[1:]) if a == b)
    result["duplicated_words"] = max(0, sum(1 for a, b in zip(hyp, hyp[1:]) if a == b) - ref_repeats)

    def preserved(script):
        wanted = [t for t in ref if script_of(t) == script]
        if not wanted:
            return None
        pool = [t for t in hyp if script_of(t) == script]
        found = 0
        for token in wanted:
            if token in pool:
                pool.remove(token)
                found += 1
        return found / len(wanted)

    result["english_preserved"] = preserved("latin")
    result["urdu_preserved"] = preserved("urdu")
    scripts = {script_of(t) for t in hyp}
    if "devanagari" in scripts or not hyp:
        script_ok = False
    elif category == "english":
        script_ok = "urdu" not in scripts
    elif category == "urdu":
        script_ok = "latin" not in scripts
    else:  # mixed: most English words stay Latin and most Urdu words stay Urdu
        script_ok = (result["english_preserved"] or 0) >= 0.5 and (result["urdu_preserved"] or 0) >= 0.5
    result["script_correct"] = script_ok
    switches = [i for i in range(len(ref) - 1) if {script_of(ref[i]), script_of(ref[i + 1])} == {"latin", "urdu"}]
    result["switch_points"] = len(switches)
    result["switches_recognized"] = sum(1 for i in switches if i in matched_ref and i + 1 in matched_ref)
    return result


def load_clips(split):
    clips = []
    for manifest in ("manifest_synthetic.json", "manifest_real.json"):
        path = os.path.join(DATA_DIR, manifest)
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as handle:
            for row in json.load(handle):
                if row["split"] == split and row.get("reference_verified"):
                    clip_path = os.path.join(DATA_DIR, row["file"])
                    if not os.path.exists(clip_path) or os.path.getsize(clip_path) == 0:
                        print(f"skipping missing/empty clip {row['file']}")
                        continue
                    clips.append({**row, "path": clip_path})
    if split == "test":
        for row in sample_ravdess(12):
            clips.append({"path": row["path"], "reference": row["reference"], "category": "english",
                          "source": "ravdess", "speaker": row["speaker"], "file": os.path.basename(row["path"])})
        for row in sample_urduser(2, seed=11):
            clips.append({"path": row["path"], "reference": row["reference"], "category": "urdu",
                          "source": "urduser", "speaker": row["speaker"], "file": os.path.basename(row["path"])})
    return clips


def summarize(rows):
    summary = {}
    for category in sorted({r["category"] for r in rows}):
        group = [r for r in rows if r["category"] == category]

        def mean(key):
            values = [r[key] for r in group if r.get(key) is not None]
            return round(sum(values) / len(values), 3) if values else None

        switch_total = sum(r["switch_points"] for r in group)
        audio = sum(r["duration_s"] for r in group)
        summary[category] = {
            "clips": len(group), "wer": mean("wer"), "cer": mean("cer"),
            "english_preserved": mean("english_preserved"), "urdu_preserved": mean("urdu_preserved"),
            "script_correct_rate": round(sum(r["script_correct"] for r in group) / len(group), 3),
            "switch_recognition": round(sum(r["switches_recognized"] for r in group) / switch_total, 3)
            if switch_total else None,
            "missing_words": sum(r["missing_words"] for r in group),
            "extra_words": sum(r["extra_words"] for r in group),
            "duplicated_words": sum(r["duplicated_words"] for r in group),
            "withheld_rate": round(sum(bool(r["withheld"]) for r in group) / len(group), 3),
            "mean_latency_s": mean("latency_s"),
            "real_time_factor": round(sum(r["latency_s"] for r in group) / audio, 3) if audio else None,
        }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--strategies", default="S0_auto,S1_forced_ur,S2_ur_codeswitch,S3_multilingual")
    parser.add_argument("--medium", action="store_true", help="also run S2 on the medium model")
    parser.add_argument("--label", default="")
    args = parser.parse_args()

    clips = load_clips(args.split)
    print(f"{len(clips)} clips ({args.split})")
    process = psutil.Process()
    audio = {c["path"]: decode_audio(c["path"], sampling_rate=16000) for c in clips}
    runs = [("small", s) for s in args.strategies.split(",")]
    if args.medium:
        runs.append(("medium", "S2_ur_codeswitch"))
    report = {"split": args.split, "prompt": CODE_SWITCH_PROMPT, "options": DECODE_OPTIONS, "strategies": {}}
    models = {}
    for size, strategy in runs:
        if size not in models:
            before = process.memory_info().rss
            models[size] = WhisperModel(size, device="cpu", compute_type="int8",
                                        cpu_threads=max(1, min(8, os.cpu_count() or 1)))
            loaded = process.memory_info().rss
            print(f"[{size}] model memory +{(loaded - before) / 2**20:.0f} MB")
        key = f"{strategy}" if size == "small" else f"{strategy}_{size}"
        rows = []
        for clip in clips:
            out = run_strategy(models[size], strategy, audio[clip["path"]])
            row = {k: clip[k] for k in ("file", "category", "source", "speaker", "reference")}
            row.update(out)
            row["duration_s"] = round(len(audio[clip["path"]]) / 16000, 2)
            row.update(score(clip["reference"], out["hypothesis"], clip["category"]))
            rows.append(row)
        info = process.memory_info()
        report["strategies"][key] = {
            "model": size, "summary": summarize(rows), "rows": rows,
            "process_rss_mb": round(info.rss / 2**20),
            "peak_working_set_mb": round(getattr(info, "peak_wset", info.rss) / 2**20),
        }
        print(f"== {key} ==")
        for category, values in report["strategies"][key]["summary"].items():
            print(f"  {category}: {json.dumps(values)}")
    name = f"asr_codeswitch_{args.split}{'_' + args.label if args.label else ''}.json"
    out = os.path.join(PROJECT_ROOT, "ml", "reports", name)
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=1)
    print("report:", out)


if __name__ == "__main__":
    main()
