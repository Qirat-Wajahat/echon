"""End-to-end check through backend/pipeline.py with the real models.

1. The three sample recordings through analyze() (Whisper -> language ->
   text emotion -> unchanged audio model -> fusion -> disagreement -> reply).
2. Typed multi-turn conversations through analyze_text_message(), carrying
   history the way the frontend does.

Prints what each stage produced; writes ml/reports/integration_check.json.
Run from the project root (loads all models, takes a minute or two):
    venv\\Scripts\\python.exe ml\\scripts\\run_integration_check.py
"""

import json
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "backend"))
sys.path.insert(0, PROJECT_ROOT)

import pipeline  # noqa: E402

CONVERSATIONS = {
    "english": [
        "I am okay. I will work on it tomorrow. Today was just really exhausting.",
        "I'm disappointed because my university project was rejected. What should I do now?",
        "Thanks, that helps. I'll talk to my supervisor tomorrow.",
    ],
    "urdu": [
        "آج کا دن بہت مشکل تھا، مجھے بہت دکھ ہے۔",
        "ان شاء اللہ کل سب ٹھیک ہو جائے گا۔",
    ],
    "mixed": [
        "I am OK. And I will work on it. Lakin aj k din bhot hectic tha. InshaAllah kal sab theek hoga.",
        "Yaar mujhe samajh nahi aa raha kya karun, deadline kal hai.",
    ],
}


def turn_record(text, result):
    return {
        "input": text,
        "language": result.get("language"),
        "text_language": result.get("text_language", result.get("language")),
        "reply_language": result["text_analysis"]["response_language"],
        "segments": [(s["language"], s["text"]) for s in result["text_analysis"]["segments"]],
        "text_emotion": result.get("text_top_emotion"),
        "text_strength": result["text_analysis"]["strength"],
        "signals": result["text_analysis"]["signals"],
        "audio_emotion": result.get("audio_top_emotion"),
        "audio_confidence": result.get("audio_confidence"),
        "final_emotion": result.get("final_emotion"),
        "disagreement": {k: result["disagreement"][k] for k in (
            "disagreement_type", "reliability", "should_mention", "suppressed_reason", "response_strategy")},
        "strategy": result["response_strategy"],
        "source": result["response_source"],
        "response": result["response"],
    }


def main():
    report = {"recordings": [], "conversations": {}}
    history = []
    for name in ("happy_voice.wav", "urduNeutral_voice.wav", "roman_urdu.wav"):
        result = pipeline.analyze(os.path.join(PROJECT_ROOT, "ml", "samples", name), history=history)
        record = turn_record(result["transcript"], result)
        record["file"] = name
        report["recordings"].append(record)
        history.append({"emotion": result["final_emotion"], "response": result["response"],
                        "text": result["transcript"], "strategy": result["response_strategy"]})

    for name, messages in CONVERSATIONS.items():
        history, turns = [], []
        for text in messages:
            result = pipeline.analyze_text_message(text, history=history)
            turns.append(turn_record(text, result))
            history.append({"emotion": result["text_top_emotion"], "response": result["response"],
                            "text": text, "strategy": result["response_strategy"]})
        report["conversations"][name] = turns

    out = os.path.join(PROJECT_ROOT, "ml", "reports", "integration_check.json")
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    for record in report["recordings"]:
        print(json.dumps(record, ensure_ascii=False))
    for name, turns in report["conversations"].items():
        print(f"--- {name}")
        for record in turns:
            print(json.dumps(record, ensure_ascii=False))


if __name__ == "__main__":
    main()
