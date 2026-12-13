"""Evaluate conversational understanding on hand-labelled messages and
multi-turn conversations (ml/data/eval/conversation_eval.json).

For every message it records the language, the classifier's strongest raw
labels, the six shared scores, the predicted emotion, uncertainty/evidence,
the dialogue act, physical states, and the local planner's strategy, then
compares them with the manually written expectations. Conversations are run
through backend.pipeline.analyze_text_message (the /chat path) with history,
with Groq forced off so the result is local and reproducible.

The same script runs on older checkouts that have no ml/dialogue.py; dialogue
fields are then reported as missing ("before" baseline).

Run from the project root:
    venv\\Scripts\\python.exe ml\\scripts\\eval_conversation.py --label after
"""

import argparse
import json
import os
import sys

os.environ["ECHON_LLM_ENABLED"] = "0"  # never call Groq from an evaluation
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "backend"))

from ml import text_emotion  # noqa: E402

try:
    from ml.dialogue import detect_dialogue_act
except ImportError:  # "before" checkouts
    detect_dialogue_act = None


def analyze_message(text, history=None):
    dialogue = detect_dialogue_act(text, history) if detect_dialogue_act else None
    if dialogue is not None:
        result = text_emotion.analyze_text(text, dialogue=dialogue)
    else:
        result = text_emotion.analyze_text(text)
    return dialogue, result


def accepts(expected, value):
    if isinstance(expected, list):
        return value in expected
    return value == expected


def run_messages(rows):
    records = []
    for row in rows:
        dialogue, result = analyze_message(row["text"])
        act = dialogue["act"] if dialogue else None
        states = dialogue["physical_states"] if dialogue else None
        language = result["language"]
        emotion = result["top_emotion"]
        record = {
            "id": row["id"], "category": row["category"], "input": row["text"],
            "language": language, "expected_language": row["language"],
            "model_labels": result.get("model_labels") or [],
            "six_scores": {k: round(v, 3) for k, v in (result["emotions"] or {}).items()},
            "emotion": emotion, "expected_emotion": row["emotion"],
            "confidence_share": round(result["confidence"], 3) if result["confidence"] is not None else None,
            "strength": result["strength"], "uncertain": result.get("uncertain"),
            "evidence": result.get("evidence"), "signals": result["signals"],
            "act": act, "expected_act": row["act"],
            "states": states, "expected_states": row.get("states", []),
        }
        record["language_ok"] = accepts(row["language"], language)
        record["emotion_ok"] = emotion in row["emotion"]
        record["act_ok"] = (not row["act"]) or act in row["act"]
        record["states_ok"] = states is not None and set(row.get("states", [])) <= set(states)
        records.append(record)
    return records


def run_conversations(conversations):
    from pipeline import analyze_text_message
    records = []
    for conversation in conversations:
        history = []
        for turn in conversation["turns"]:
            if "expect" not in turn:
                dialogue, result = analyze_message(turn["user"], history)
                history.append({"text": turn["user"], "response": turn["assistant"],
                                "emotion": result["top_emotion"], "strategy": None})
                continue
            expect = turn["expect"]
            output = analyze_text_message(turn["user"], history=history)
            conversation_info = output.get("conversation") or {}
            record = {
                "id": conversation["id"], "description": conversation["description"],
                "input": turn["user"], "previous_assistant": history[-1]["response"] if history else None,
                "act": conversation_info.get("act"), "expected_act": expect["act"],
                "relation": conversation_info.get("relation"), "expected_relation": expect["relation"],
                "states": conversation_info.get("physical_states"),
                "emotion": output["text_top_emotion"], "expected_emotion": expect["emotion"],
                "strategy": output["response_strategy"], "local_response": output["response"],
            }
            record["act_ok"] = record["act"] in expect["act"]
            record["relation_ok"] = record["relation"] in expect["relation"]
            record["emotion_ok"] = record["emotion"] in expect["emotion"]
            record["states_ok"] = set(expect.get("states", [])) <= set(record["states"] or [])
            if expect.get("no_question"):
                record["no_question_ok"] = "?" not in output["response"] and "؟" not in output["response"]
            records.append(record)
    return records


def rate(records, key):
    values = [r[key] for r in records if key in r]
    return round(sum(values) / len(values), 3) if values else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--data", default=os.path.join(PROJECT_ROOT, "ml", "data", "eval", "conversation_eval.json"))
    args = parser.parse_args()
    with open(args.data, encoding="utf-8") as handle:
        data = json.load(handle)

    messages = run_messages(data["messages"])
    conversations = run_conversations(data["conversations"])
    false_happy = sum(1 for r in messages if r["emotion"] == "happy" and "happy" not in r["expected_emotion"])
    summary = {
        "messages": {"n": len(messages), "language_accuracy": rate(messages, "language_ok"),
                     "emotion_accuracy": rate(messages, "emotion_ok"), "act_accuracy": rate(messages, "act_ok"),
                     "state_recall": rate(messages, "states_ok"), "false_happy": false_happy},
        "conversations": {"n": len(conversations), "act_accuracy": rate(conversations, "act_ok"),
                          "relation_accuracy": rate(conversations, "relation_ok"),
                          "emotion_accuracy": rate(conversations, "emotion_ok"),
                          "no_question_accuracy": rate(conversations, "no_question_ok")},
    }
    by_category = {}
    for r in messages:
        bucket = by_category.setdefault(r["category"], {"n": 0, "emotion_ok": 0, "act_ok": 0})
        bucket["n"] += 1
        bucket["emotion_ok"] += r["emotion_ok"]
        bucket["act_ok"] += r["act_ok"]
    summary["by_category"] = by_category

    report = {"label": args.label, "dialogue_layer": detect_dialogue_act is not None, "summary": summary,
              "messages": messages, "conversations": conversations}
    out = os.path.join(PROJECT_ROOT, "ml", "reports", f"conversation_eval_{args.label}.json")
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)

    print(json.dumps(summary, indent=2))
    print("\nMessage misses:")
    for r in messages:
        if not (r["language_ok"] and r["emotion_ok"] and r["act_ok"] and r["states_ok"]):
            print(f"  {r['id']} lang={r['language']} emo={r['emotion']} act={r['act']} states={r['states']} "
                  f"| want lang={r['expected_language']} emo={r['expected_emotion']} act={r['expected_act']} "
                  f"| {r['input']}")
    print("\nConversation turns:")
    for r in conversations:
        flags = "".join("." if r.get(k, True) else "x" for k in
                        ("act_ok", "relation_ok", "emotion_ok", "states_ok", "no_question_ok"))
        print(f"  [{flags}] {r['id']}: act={r['act']} relation={r['relation']} emo={r['emotion']} "
              f"strategy={r['strategy']} -> {r['local_response']}")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
