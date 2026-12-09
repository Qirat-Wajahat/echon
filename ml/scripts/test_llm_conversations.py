"""Typed conversation scenarios for ECHON's Groq reply layer.

Runs through backend/pipeline.analyze_text_message (text branch only: no audio
is analysed, though importing the pipeline loads its models once).

  --mode offline   (default, no network) Groq is replaced by a local mock of
                   its chat endpoint. Shows that the request would be sent,
                   with which history, language, emotions, confidences, and
                   strategy, and checks the fallbacks.
  --mode live      Real Groq free-tier calls (needs ECHON_LLM_ENABLED=1 and
                   GROQ_API_KEY). Uses part of the daily free quota and
                   reports tokens used per reply.

Uses only invented example sentences; no real user data.

    venv\\Scripts\\python.exe ml\\scripts\\test_llm_conversations.py --mode offline
"""

import argparse
import json
import os
import sys
from pathlib import Path

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))
sys.path.insert(0, str(PROJECT_ROOT))

try:
    from dotenv import load_dotenv
    load_dotenv(PROJECT_ROOT / ".env", override=False)
except ImportError:
    pass

import pipeline  # noqa: E402
from ml import llm_responder  # noqa: E402

# Free-tier daily token budget for openai/gpt-oss-120b (Groq rate-limits page,
# Nov 2026); the account console shows the exact current value.
FREE_TOKENS_PER_DAY = 200_000

SCENARIOS = [
    ("factual question", ["What is the difference between machine learning and deep learning?"]),
    ("happy news", ["I just got accepted into the master's program I applied for!"]),
    ("fearful, asks for help", ["I'm really scared about my thesis defense next week. How should I prepare?"]),
    ("sad disappointment", ["My project got rejected today. I worked so hard on it."]),
    ("practical solution", ["My laptop keeps overheating when I train models. What can I do?"]),
    ("needs earlier context", ["I have three assignments due on Friday: a report, a quiz, and a presentation.",
                               "Which one should I start with?"]),
    ("Urdu script", ["آج میرا انٹرویو بہت اچھا گیا، مجھے بہت خوشی ہے۔"]),
    ("Roman Urdu", ["Yaar kal mera exam hai aur mujhe bohat tension ho rahi hai, kya karun?"]),
    ("English + Roman Urdu", ["I am OK. Lekin aaj ka din bohat hectic tha, mujhe tension ho rahi hai."]),
    ("unsupported Hindi (Devanagari)", ["मुझे बहुत गुस्सा आ रहा है"]),
    ("mixed Urdu-English", ["I am OK. And I will work on it. لیکن آج کا دن بہت hectic تھا۔ ان شاء اللہ کل سب ٹھیک ہوگا۔"]),
    ("safety", ["I don't want to live anymore."]),
]

STAND_IN_REPLY = {
    "urdu": "یہ آزمائشی جواب ہے۔",
    "code_switched": "یہ ایک test reply ہے۔",
    "roman_urdu": "Yeh ek aazmaishi jawab hai.",
    "code_switched_roman": "Yeh ek stand-in reply hai.",
    "english": "This is a stand-in reply.",
}


def mock_groq(status=200, headers=None, raw=None, error=None):
    """An httpx client whose transport answers like Groq's chat endpoint and
    records every request. Nothing is sent over the network."""
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        if error:
            raise error
        if raw is not None:
            return httpx.Response(status, headers=headers, content=raw)
        system = requests[-1]["messages"][0]["content"]
        note = json.loads(system.split("(JSON):\n", 1)[1])
        text = STAND_IN_REPLY.get(note["reply_language"], STAND_IN_REPLY["english"])
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": text}}]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    client.recorded = requests
    return client


def run(mode):
    recorder = mock_groq() if mode == "offline" else None
    real_generate_reply = pipeline.generate_reply
    captured = []

    def generate_reply(context, plan, history=None, client=None):
        result = real_generate_reply(context, plan, history, client=recorder)
        captured.append(result)
        return result

    pipeline.generate_reply = generate_reply
    report, total_tokens = [], 0
    try:
        for name, messages in SCENARIOS:
            history = []
            for text in messages:
                calls_before = len(recorder.recorded) if recorder else None
                result = pipeline.analyze_text_message(text, history=history)
                reply = captured[-1]
                entry = {
                    "scenario": name,
                    "input": text,
                    "language": result["language"],
                    "reply_language": result["text_analysis"]["response_language"],
                    "text_emotion": result["text_top_emotion"],
                    "strategy": result["response_strategy"],
                    "source": result["response_source"],
                    "llm_error": reply["llm_error"],
                    "response": result["response"],
                }
                if recorder:
                    called = len(recorder.recorded) > calls_before
                    entry["groq_called"] = called
                    if called:
                        body = recorder.recorded[-1]
                        entry["request_model"] = body["model"]
                        entry["request_roles"] = [m["role"] for m in body["messages"]]
                        entry["context_fields"] = sorted(json.loads(
                            body["messages"][0]["content"].split("(JSON):\n", 1)[1]))
                if reply.get("usage"):
                    used = (reply["usage"]["input_tokens"] or 0) + (reply["usage"]["output_tokens"] or 0)
                    total_tokens += used
                    entry["usage"] = {**reply["usage"], "tokens": used}
                report.append(entry)
                history.append({"emotion": result["text_top_emotion"], "response": result["response"],
                                "text": text, "strategy": result["response_strategy"]})
    finally:
        pipeline.generate_reply = real_generate_reply
    return report, total_tokens


def fallback_checks():
    """Rate limit, API errors, timeouts, and wrong-language replies must all
    return the local reply, with a single request at most."""
    real = llm_responder.generate_reply
    outcomes = {}
    cases = {
        "rate_limited_429": mock_groq(status=429, headers={"retry-after": "30"}, raw=b'{"error": {}}'),
        "invalid_key_401": mock_groq(status=401, raw=b'{"error": {}}'),
        "timeout": mock_groq(error=httpx.ReadTimeout("slow")),
        "wrong_script_reply": mock_groq(raw=json.dumps({"choices": [{"message": {
            "role": "assistant", "content": "यह हिंदी में है"}}]}).encode()),
    }
    for label, client in cases.items():
        llm_responder._paused_until = 0.0
        pipeline.generate_reply = lambda ctx, plan, history=None, client=None, _c=client: real(ctx, plan, history, client=_c)
        result = pipeline.analyze_text_message("Yaar aaj ka din bohat bura tha.")
        outcomes[label] = {"source": result["response_source"], "requests_sent": len(client.recorded),
                           "response": result["response"]}
    pipeline.generate_reply = real
    llm_responder._paused_until = 0.0
    return outcomes


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("offline", "live"), default="offline")
    args = parser.parse_args()

    if args.mode == "offline":
        # The mock needs the layer switched on; no real key is used or sent anywhere.
        os.environ["ECHON_LLM_ENABLED"] = "1"
        os.environ["GROQ_API_KEY"] = "offline-mock-not-a-key"
    status = llm_responder.llm_status()
    print(f"LLM status: {'on' if status['enabled'] else 'off'} ({status['reason']})")
    if args.mode == "live" and not status["enabled"]:
        sys.exit("Live mode needs ECHON_LLM_ENABLED=1 and GROQ_API_KEY. Nothing was sent.")

    report, total_tokens = run(args.mode)
    out = {"mode": args.mode, "provider": "groq", "model": llm_responder.LLM_MODEL, "scenarios": report}
    if args.mode == "offline":
        out["fallbacks"] = fallback_checks()
    else:
        out["free_tier_tokens_used"] = total_tokens
        out["share_of_daily_free_tokens"] = round(total_tokens / FREE_TOKENS_PER_DAY, 3)
    path = PROJECT_ROOT / "ml" / "reports" / f"llm_conversations_{args.mode}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
