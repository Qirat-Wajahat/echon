"""Conversational emotion labels: export a labelling sheet, then measure the
text-emotion model and its evidence check against human labels.

Why: the text classifier was trained on machine-translated GoEmotions, never
on Roman Urdu or on everyday chat, and ECHON has no human labels for
conversational Urdu / Roman Urdu / mixed messages. The evidence check
(ml/text_emotion.py, emotion_support) was designed from a few dozen observed
mistakes; these labels are how to find out whether it helps.

Only evaluation-set messages are exported (never real users' messages), and
nothing leaves the machine.

    # 1. write the sheet (does not overwrite one that already has labels)
    venv\\Scripts\\python.exe ml\\scripts\\emotion_labels.py export
    # 2. fluent speakers fill in "label" (and optionally "labeller", "note")
    # 3. measure
    venv\\Scripts\\python.exe ml\\scripts\\emotion_labels.py report

Labels: angry, disgust, fearful, happy, neutral, sad, or "unclear". Label
what the writer most likely feels, from this message and the earlier turns
shown with it, not what the message is about. Two labellers per message is
better than one: add a second entry to "labels" rather than overwriting.
"""

import argparse
import json
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

SHEET = os.path.join(PROJECT_ROOT, "ml", "data", "eval", "conversational_emotion_labels.json")
SOURCES = ["local_engine_baseline.json", "long_conversations.json"]
LABELS = {"angry", "disgust", "fearful", "happy", "neutral", "sad", "unclear"}
GUIDE = ("Label what the writer most likely feels, from this message and the earlier turns shown with it. "
         "Use one of: angry, disgust, fearful, happy, neutral, sad, unclear. Add {\"labeller\": <initials>, "
         "\"label\": ...} to \"labels\"; keep earlier labellers' entries. The model columns are for analysis: "
         "please label before looking at them.")


def export():
    from ml.dialogue import detect_dialogue_act
    from ml.text_emotion import analyze_text

    if os.path.exists(SHEET):
        existing = json.load(open(SHEET, encoding="utf-8"))
        if any(item.get("labels") for item in existing["items"]):
            sys.exit(f"{SHEET} already has labels; not overwriting.")
    items = []
    for source in SOURCES:
        data = json.load(open(os.path.join(PROJECT_ROOT, "ml", "data", "eval", source), encoding="utf-8"))
        for conv in data["conversations"]:
            earlier = []
            for index, turn in enumerate(conv["turns"]):
                text = turn["text"]
                reading = analyze_text(text, dialogue=detect_dialogue_act(text))
                items.append({
                    "id": f"{conv['id']}.{index + 1}", "source": source, "language": reading["language"],
                    "earlier_turns": earlier[-3:], "text": text, "labels": [],
                    "model": {"top_emotion": reading["top_emotion"], "strength": reading["strength"],
                              "evidence": reading["evidence"], "emotion_support": reading["emotion_support"],
                              "labels": reading["model_labels"][:3]},
                })
                earlier.append(text)
    # Urdu script, Roman Urdu and mixed first: that is where labels are missing.
    order = {"roman_urdu": 0, "code_switched": 1, "urdu": 2, "english": 3}
    items.sort(key=lambda item: order.get(item["language"], 4))
    json.dump({"_about": __doc__.strip().splitlines()[0], "guide": GUIDE, "items": items},
              open(SHEET, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"wrote {len(items)} messages to {SHEET}")


def majority(labels):
    values = [entry["label"] for entry in labels if entry.get("label") in LABELS]
    if not values:
        return None
    best = max(set(values), key=values.count)
    return best if values.count(best) > len(values) / 2 else "unclear"


def rate(hits):
    hits = list(hits)
    return {"n": len(hits), "accuracy": round(sum(hits) / len(hits), 3) if hits else None}


def report():
    sheet = json.load(open(SHEET, encoding="utf-8"))
    rows = []
    agreement = []
    for item in sheet["items"]:
        gold = majority(item["labels"])
        named = [entry["label"] for entry in item["labels"] if entry.get("label") in LABELS - {"unclear"}]
        if len(named) >= 2:
            agreement.append(len(set(named)) == 1)
        if gold in LABELS - {"unclear"}:
            rows.append((item, gold))
    if not rows:
        sys.exit("No labelled messages yet: fill in \"labels\" in the sheet first.")
    model_ok = lambda item, gold: item["model"]["top_emotion"] == gold  # noqa: E731
    support = {}
    for value in ("words", "labels", "unconfirmed", "contradicted", "not_applicable"):
        group = [(item, gold) for item, gold in rows if item["model"]["emotion_support"] == value]
        support[value] = rate(model_ok(item, gold) for item, gold in group)
    print(json.dumps({
        "labelled_messages": len(rows),
        "labeller_agreement_where_two_or_more": rate(agreement),
        "model_accuracy": rate(model_ok(item, gold) for item, gold in rows),
        "model_accuracy_by_language": {
            language: rate(model_ok(item, gold) for item, gold in rows if item["language"] == language)
            for language in sorted({item["language"] for item, _ in rows})},
        "model_accuracy_by_emotion_support": support,
        "how_to_read": "If the gate works, accuracy is clearly lower for 'unconfirmed'/'contradicted' than for "
                       "'words'/'labels'. If not, the evaluative-label list or the word lists need changing.",
    }, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["export", "report"])
    {"export": export, "report": report}[parser.parse_args().command]()
