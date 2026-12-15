"""Speech check on the project's own recordings (ml/samples) under each
decoding mode ECHON offers: automatic detection, user-selected Urdu, and
user-selected English.

There are no verified reference transcripts for these samples, so this is a
qualitative, script-level evaluation: for each mode it records Whisper's
detected language and probabilities, the raw and post-processed transcript,
the speech_status the API would return, and the script profile (Urdu-script,
Latin, Devanagari letters). Word error rate needs a reference transcript; add
one per file to REFERENCES to have WER computed.

Run from the project root:
    venv\\Scripts\\python.exe ml\\scripts\\eval_speech_samples.py
"""

import json
import os
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "backend"))
os.environ["ECHON_LLM_ENABLED"] = "0"

import pipeline  # noqa: E402  (loads Whisper)
from faster_whisper import decode_audio  # noqa: E402
from ml.urdu_text import edit_distance, normalize_for_comparison, script_profile  # noqa: E402

SAMPLES_DIR = os.path.join(PROJECT_ROOT, "ml", "samples")
# file name -> verified reference transcript (none verified yet)
REFERENCES: dict[str, str] = {}


def wer(reference, hypothesis):
    ref = normalize_for_comparison(reference).split()
    hyp = normalize_for_comparison(hypothesis).split()
    return round(edit_distance(ref, hyp) / max(1, len(ref)), 3)


def main():
    records = []
    for name in sorted(os.listdir(SAMPLES_DIR)):
        if not name.lower().endswith((".wav", ".m4a")):
            continue
        path = os.path.join(SAMPLES_DIR, name)
        audio = decode_audio(path, sampling_rate=16000)
        _, _, probabilities = pipeline.whisper_model.detect_language(audio)
        top = sorted(probabilities, key=lambda item: item[1], reverse=True)[:4]
        for mode in (None, "ur", "mixed", "en"):
            started = time.perf_counter()
            stages = pipeline.transcribe_audio(path, return_stages=True, spoken_language=mode)
            transcript, language, probability, raw = stages[0], stages[1], stages[2], stages[3]
            quality = {"available": True}
            status = pipeline.speech_status(language, transcript, quality, {})
            withheld = language in {"uncertain", "unsupported"}
            record = {
                "file": name,
                "mode": mode or "auto",
                "seconds": round(time.perf_counter() - started, 2),
                "whisper_top_languages": [(code, round(p, 3)) for code, p in top],
                "application_language": language,
                "language_status": stages[10],
                "speech_status": status,
                # Withheld output is never displayed; only its script is recorded.
                "raw_transcript": None if withheld else raw,
                "final_transcript": transcript,
                "raw_script_profile": script_profile(raw),
                "final_script_profile": script_profile(transcript),
            }
            if name in REFERENCES and transcript:
                record["wer"] = wer(REFERENCES[name], transcript)
            records.append(record)
            print(json.dumps(record, ensure_ascii=False))
    out = os.path.join(PROJECT_ROOT, "ml", "reports", "speech_samples_eval.json")
    with open(out, "w", encoding="utf-8") as handle:
        json.dump({"note": "Qualitative: no verified reference transcripts.", "records": records},
                  handle, ensure_ascii=False, indent=2)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
