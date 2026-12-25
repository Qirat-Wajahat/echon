"""Compare Urdu speech-to-text models on real recordings with known transcripts.

    python ml/scripts/eval_urdu_asr.py --model small --clips 60
    python ml/scripts/eval_urdu_asr.py --model ml/data/external/asr/<folder> --beam 5

Clips come from UrduSER (television drama; none of the models was trained on
it), spread evenly over emotions and speakers. Reports word and character error
rates after removing punctuation, diacritics and spelling variants of the same
letter. Results are added to ml/reports/urdu_asr_eval.json.
"""

import argparse
import csv
import json
import os
import random
import re
import sys
import time
import unicodedata

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
FOLDERS = {"غصہ": "Angry", "خوف": "Fearful", "ناگواری": "Disgust", "خوشی": "Happy", "غیر جانبدار": "Neutral", "افسردہ": "Sad"}
SAME = str.maketrans({"ي": "ی", "ى": "ی", "ئ": "ی", "ك": "ک", "ه": "ہ", "ة": "ہ", "ۃ": "ہ", "ۂ": "ہ", "أ": "ا", "إ": "ا", "آ": "ا", "ؤ": "و", "ں": "ن"})


def plain(text):
    text = unicodedata.normalize("NFC", text or "").translate(SAME)
    text = "".join(ch for ch in unicodedata.normalize("NFD", text) if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text)).strip().lower()


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        last, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (x != y))
    return row[-1]


def clips(count):
    with open(os.path.join(ROOT, "ml", "data", "urduser", "metadata_clean.csv"), encoding="utf-8-sig") as handle:
        rows = [r for r in csv.DictReader(handle) if r["emotion"] in FOLDERS and len(plain(r["transcript"]).split()) >= 3]
    random.Random(11).shuffle(rows)
    groups = {}
    for row in rows:  # one from every emotion and speaker, then a second, ...
        path = os.path.join(ROOT, "ml", "data", "urduser", FOLDERS[row["emotion"]], row["file_name"] + ".wav")
        if os.path.exists(path):
            groups.setdefault((row["emotion"], row["actor_id"]), []).append((path, row["transcript"]))
    chosen = [group[i] for i in range(max(map(len, groups.values()))) for group in groups.values() if i < len(group)]
    return chosen[:count]


def main(args):
    from faster_whisper import WhisperModel
    from ml.whisper_codeswitch import DECODE_OPTIONS
    model = WhisperModel(args.model, device="cpu", compute_type="int8", cpu_threads=args.threads)
    options = {**DECODE_OPTIONS, "beam_size": args.beam}
    words = word_errors = letters = letter_errors = 0
    examples, hindi, started = [], 0, time.time()
    chosen = clips(args.clips)
    for path, truth in chosen:
        if args.detect:
            segments, info = model.transcribe(path, **options)
            hindi += info.language != "ur"
        segments, _ = model.transcribe(path, language="ur", **options)
        heard = " ".join(s.text.strip() for s in segments)
        a, b = plain(truth), plain(heard)
        words += len(a.split())
        word_errors += min(distance(a.split(), b.split()), 2 * len(a.split()))
        letters += len(a)
        letter_errors += min(distance(a, b), 2 * len(a))
        examples.append([truth, heard])
    report = {"clips": len(chosen), "beam": args.beam, "word_error_rate": round(word_errors / words, 3),
              "character_error_rate": round(letter_errors / letters, 3),
              "seconds_per_clip": round((time.time() - started) / len(chosen), 2)}
    name = args.name or f"{os.path.basename(args.model.rstrip('/'))} (beam {args.beam})"
    out = os.path.join(ROOT, "ml", "reports", "urdu_asr_eval.json")
    results = {}
    if os.path.exists(out):
        with open(out, encoding="utf-8") as handle:
            results = json.load(handle)
    results[name] = report
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(results, handle, ensure_ascii=False, indent=1)
    print(name, report)
    for truth, heard in examples[: args.show]:
        print("  said ", truth, "\n  heard", heard)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="small")
    parser.add_argument("--name")
    parser.add_argument("--clips", type=int, default=60)
    parser.add_argument("--beam", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--show", type=int, default=0)
    parser.add_argument("--detect", action="store_true")
    main(parser.parse_args())
