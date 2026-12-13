"""Evaluate language identification and contextual text emotion on realistic
multi-sentence messages (ml/data/eval/text_context_eval.csv).

Each row lists every acceptable emotion ("sad|neutral"), because a message
such as "I am okay. Today was exhausting." is honestly ambiguous between them;
what must not happen is e.g. calling it happy. Categories cover hope versus
happiness, negation, positive words with a negative meaning, mixed signals,
short and long messages, in supported English, Urdu script, Roman Urdu, and
English–Urdu mixed text. Rows labelled "hindi" (Devanagari) are expected to be
detected as unsupported: Hindi is not an ECHON language.

Run from the project root:
    venv\\Scripts\\python.exe ml\\scripts\\eval_text_context.py --label after
"""

import argparse
import json
import os
import sys

import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from ml import text_emotion


def predict(text):
    language = text_emotion.detect_text_language(text)
    detailed = getattr(text_emotion, "analyze_text", None)
    if detailed is not None:
        # Same single-message dialogue reading the deployed pipeline uses.
        dialogue = None
        try:
            from ml.dialogue import detect_dialogue_act
            dialogue = detect_dialogue_act(text)
        except ImportError:  # older checkouts, for "before" runs
            pass
        result = detailed(text, dialogue=dialogue) if dialogue is not None else detailed(text)
        return result["language"], result["top_emotion"]
    return language, text_emotion.classify_text(text, language)[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--csv", default=os.path.join(PROJECT_ROOT, "ml", "data", "eval", "text_context_eval.csv"))
    args = parser.parse_args()

    frame = pd.read_csv(args.csv)
    frame["source_language"] = frame["language"]
    frame["language"] = frame["language"].replace({"hindi": "unsupported"})
    predictions = [predict(text) for text in frame["text"]]
    frame["detected"] = [language for language, _ in predictions]
    frame["predicted"] = [emotion for _, emotion in predictions]
    frame["correct"] = [
        expected in text_emotion.TEXT_LANGUAGES and p in a.split("|")
        for expected, p, a in zip(
            frame["language"], frame["predicted"], frame["acceptable"])
    ]
    frame["false_happy"] = [(p == "happy") and ("happy" not in a.split("|"))
                            for p, a in zip(frame["predicted"], frame["acceptable"])]

    def block(part):
        emotion_part = part[part["language"].isin(text_emotion.TEXT_LANGUAGES)]
        return {
            "n": int(len(part)),
            "language_accuracy": round(float(
                (part["detected"] == part["language"]).mean()), 3),
            "emotion_acceptable_accuracy": (
                round(float(emotion_part["correct"].mean()), 3)
                if len(emotion_part) else None
            ),
            "false_happy": int(part["false_happy"].sum()),
        }

    report = {
        "label": args.label,
        "overall": block(frame),
        "by_language": {lang: block(part) for lang, part in frame.groupby("language")},
        "by_category": {cat: block(part) for cat, part in frame.groupby("category")},
        "rows": frame[["text", "language", "source_language", "detected",
                       "acceptable", "predicted", "correct"]].to_dict("records"),
    }
    out = os.path.join(PROJECT_ROOT, "ml", "reports", f"text_context_eval_{args.label}.json")
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)

    print(f"[{args.label}] overall {report['overall']}")
    for name, section in (("language", report["by_language"]), ("category", report["by_category"])):
        for key, row in section.items():
            print(f"  {name:8s} {key:32s} n={row['n']:2d} lid={row['language_accuracy']:.2f} "
                  f"emotion={row['emotion_acceptable_accuracy']:.2f} false_happy={row['false_happy']}")
    misses = frame[~frame["correct"]]
    print("\nMisses:")
    for _, row in misses.iterrows():
        print(f"  [{row['language']}->{row['detected']}] want {row['acceptable']:20s} got {row['predicted']:8s} {row['text'][:70]}")


if __name__ == "__main__":
    main()
