"""Does "Urdu + English" recognise a fully English recording, and leave the rest alone?

Reads every clip with the check ECHON uses (ml/spoken_english.py) and reports how
many of each kind are taken for English:
  * English: actors (RAVDESS) and plain sentences in two Pakistani voices;
  * mixed: the code-switch set, which must stay "Urdu + English";
  * mostly English: English sentences with a few Urdu words (the hard case);
  * Urdu: actors (UrduSER), which must stay "Urdu + English".
The limits were chosen on the dev half. The test half is scored, never tuned on.

    venv/Scripts/python ml/scripts/eval_spoken_english.py

Add --extra rows.json for more clips: [{"file", "group", "split", "reference"}].
"""

import argparse
import glob
import json
import multiprocessing
import os
import random
import sys
import time
from unittest.mock import patch

from faster_whisper import WhisperModel, decode_audio

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from ml import spoken_english  # noqa: E402

DATA = os.path.join(ROOT, "ml", "data")
REPORT = os.path.join(ROOT, "ml", "reports", "spoken_english_check.json")
ENGLISH = ("english_accent", "english_ravdess", "english_crema")


def load_clips(extra=None):
    rows = []
    for folder, manifest in (("spoken_english", "manifest.json"), ("asr_codeswitch", "manifest_synthetic.json")):
        base = os.path.join(DATA, "eval", folder)
        for row in json.load(open(os.path.join(base, manifest), encoding="utf-8")):
            rows.append({"file": os.path.join(base, row["file"]), "reference": row["reference"],
                         "group": row.get("group", "mixed"), "split": row["split"]})
    picker = random.Random(7)
    for group, pattern, count in (("english_ravdess", "ravdess_data/**/03-01-*.wav", 24), ("urdu", "urduser/**/*.wav", 36)):
        found = sorted(glob.glob(os.path.join(DATA, pattern), recursive=True))
        for index, path in enumerate(picker.sample(found, min(count, len(found)))):
            rows.append({"file": path, "reference": "", "group": group, "split": "dev" if index % 2 else "test"})
    return rows + (json.load(open(extra, encoding="utf-8")) if extra else [])


model = None


def load_model():
    global model
    model = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=2)


def read(row):
    """Both looks, noted by calling the very check ECHON uses."""
    seen = {}

    def note(name, look):
        def wrapped(*args):
            start = time.perf_counter()
            seen[name] = round(look(*args), 3)
            seen[name + "_seconds"] = round(time.perf_counter() - start, 2)
            return seen[name]
        return wrapped
    audio = decode_audio(row["file"], sampling_rate=16000)
    with patch.object(spoken_english, "quick_look", note("quick", spoken_english.quick_look)), \
            patch.object(spoken_english, "careful_look", note("careful", spoken_english.careful_look)):
        english = spoken_english.is_all_english(model, audio)  # fills `seen`
    return {**row, **seen, "english": english}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--extra")
    with multiprocessing.Pool(2, load_model) as pool:  # two at a time suits a 4-core laptop
        rows = pool.map(read, load_clips(parser.parse_args().extra), chunksize=4)
    report = {"limits": {"clearly_not_english": spoken_english.CLEARLY_NOT_ENGLISH,
                         "clearly_english": spoken_english.CLEARLY_ENGLISH,
                         "careful_look": spoken_english.MIN_ENGLISH_PROBABILITY}, "groups": {}}
    for name in sorted({(row["group"], row["split"]) for row in rows}):
        group = [row for row in rows if (row["group"], row["split"]) == name]
        report["groups"][" / ".join(name)] = numbers = {
            "clips": len(group), "taken_as_english": sum(row["english"] for row in group),
            "needed_the_careful_look": sum("careful" in row for row in group)}
        print(f"{' / '.join(name):26}", numbers)
    for look in ("quick", "careful"):
        times = sorted(row[look + "_seconds"] for row in rows if look in row)
        report[f"median_{look}_seconds"] = times[len(times) // 2] if times else None
        print("median seconds,", look, report[f"median_{look}_seconds"])
    report["surprises"] = [{key: row.get(key) for key in ("group", "split", "quick", "careful", "reference")}
                           for row in rows if row["english"] != (row["group"] in ENGLISH)]
    for row in report["surprises"]:
        print(row)
    with open(REPORT, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
