"""Evaluate ECHON's local reply engine (Groq disabled) on hand-labelled conversations.

Every conversation runs through backend.pipeline.analyze_text_message (the /chat
path) with history built the way the frontend builds it. The script records the
dialogue act, reply language, strategy, reply, latency and repetition, and
joins manual quality ratings.

Groq can never be reached from this script: ECHON_LLM_ENABLED is forced to 0,
GROQ_API_KEY is removed, .env is not loaded (backend/main.py is not imported),
non-localhost network connections are blocked, and every reply must come from
the local planner.

Manual ratings (ml/data/eval/local_engine_ratings.json) are stored with the
exact reply they rate. When a code change alters a reply, that turn is listed
as unrated, so old scores are never silently carried over to new replies.

History is passed the way backend/main.py passes it: the last 10 turns, each
reply cut to 500 characters, so repetition is measured as the app sees it.

--repetition-only runs an unlabelled set (only "text" per turn, e.g.
ml/data/eval/long_conversations.json) and reports repetition and latency only.

Run from the project root:
    venv\\Scripts\\python.exe ml\\scripts\\eval_local_engine.py --label v2
    venv\\Scripts\\python.exe ml\\scripts\\eval_local_engine.py --label v2 \\
        --data ml\\data\\eval\\<other_set>.json --ratings ml\\data\\eval\\<other_ratings>.json
"""

import argparse
import json
import os
import re
import socket
import statistics
import sys
import time

os.environ["ECHON_LLM_ENABLED"] = "0"
os.environ.pop("GROQ_API_KEY", None)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
_real_connect = socket.socket.connect


def _local_only(self, address):
    host = address[0] if isinstance(address, tuple) else address
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise RuntimeError(f"network access blocked during local-engine evaluation: {host}")
    return _real_connect(self, address)


socket.socket.connect = _local_only

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "backend"))

# Strategies that fit each "need" label. Only a coarse automatic check: e.g.
# the "answer_question" deflection counts as the right kind of reply here, which
# is why the manual ratings exist.
FUNCTION_OK = {
    "answer": {"answer_question", "about_echon"},
    "advise": {"advice"},
    "support": {"reflect_explore", "comfort_offer", "dropped", "lifted", "respond_cautiously", "thread_continue",
                "clarify_masking", "clarify_words_heavier"},
    "continue": {"reflect_explore", "comfort_offer", "dropped", "lifted", "respond_cautiously", "thread_continue",
                 "support_plan"},
    "acknowledge": {"acknowledge", "acknowledge_agreement", "closing", "support_plan"},
    "thank": {"acknowledge_thanks"},
    "greet": {"greeting", "small_talk"},
    "state": {"physical_state"},
    "clarify": {"acknowledge_clarification"},
    "crisis": {"crisis"},
}
ROMAN_FAMILY = {"roman_urdu", "code_switched_roman"}
STOP = set("""the a an and or but to of in on at for with my me i you your it is are was were be
this that what how do does did can could should would just really so not no yes ok okay about
have has had i'm it's don't""".split())


# Same limits as backend/main.py (MAX_HISTORY_TURNS, MAX_HISTORY_RESPONSE_CHARS,
# MAX_HISTORY_TEXT_CHARS); main.py is not imported because it loads .env.
MAX_HISTORY_TURNS = 10
MAX_HISTORY_RESPONSE_CHARS = 500
MAX_HISTORY_TEXT_CHARS = 1000
SENTENCE_END = re.compile(r"(?<=[.!?۔؟])\s+")


def sentences(text):
    return [part.strip() for part in SENTENCE_END.split(text or "") if part.strip()]


def as_backend_history(history):
    return [dict(turn, text=turn["text"][:MAX_HISTORY_TEXT_CHARS], response=turn["response"][:MAX_HISTORY_RESPONSE_CHARS])
            for turn in history[-MAX_HISTORY_TURNS:]]


def content_words(text):
    return {w for w in re.findall(r"[\w']+", text.lower()) if len(w) > 3 and w not in STOP}


def rate(flags):
    flags = list(flags)
    return round(sum(flags) / len(flags), 3) if flags else None


def run(data, pipeline, detect_dialogue_act):
    pipeline.analyze_text_message("warm up message", [])  # model loading is not reply latency
    rows, latencies, dialogue_ms = [], [], []
    for conv in data["conversations"]:
        history, previous_replies, said = [], [], {}
        for index, turn in enumerate(conv["turns"]):
            text = turn["text"]
            start = time.perf_counter()
            detect_dialogue_act(text, history)
            dialogue_ms.append((time.perf_counter() - start) * 1000)
            start = time.perf_counter()
            result = pipeline.analyze_text_message(text, as_backend_history(history))
            elapsed = (time.perf_counter() - start) * 1000
            latencies.append(elapsed)
            if result["response_source"] != "planner":
                raise RuntimeError(f"reply did not come from the local planner: {result['response_source']}")
            reply = result["response"]
            conversation = result.get("conversation") or {}
            prior_words = set().union(*[content_words(h["text"]) for h in history]) if history else set()
            repeated = [sentence for sentence in sentences(reply) if sentence in said]
            rows.append({
                "id": f"{conv['id']}.{index + 1}", "conversation": conv["id"], "category": conv.get("category"),
                "input_language_label": conv["language"], "turn": index + 1, "text": text,
                "expected_act": turn.get("act"), "act": conversation.get("act"),
                "social": conversation.get("social"), "relation": conversation.get("relation"),
                "input_language": result["language"],
                "expected_reply_lang": turn.get("reply_lang"),
                "reply_lang": result["text_analysis"]["response_language"],
                "need": turn.get("need"), "needs_context": bool(turn.get("needs_context")),
                "emotion": result["text_top_emotion"], "evidence": result["text_analysis"]["evidence"],
                "emotion_support": result["text_analysis"].get("emotion_support"),
                "reply_emotion": result.get("reply_emotion"),
                "strategy": result["response_strategy"], "reply": reply,
                "function_ok": result["response_strategy"] in FUNCTION_OK[turn["need"]] if turn.get("need") else None,
                "uses_context_words": bool(prior_words & content_words(reply)),
                "exact_repeat_in_conv": reply in previous_replies,
                "repeat_prev_reply": bool(previous_replies) and reply == previous_replies[-1],
                "repeated_sentences": repeated,
                "turns_since_sentence": min((index - said[sentence] for sentence in repeated), default=None),
                "latency_ms": round(elapsed, 1),
            })
            previous_replies.append(reply)
            for sentence in sentences(reply):
                said[sentence] = index
            history.append({"emotion": result.get("reply_emotion") or result["text_top_emotion"], "response": reply, "text": text,
                            "strategy": result["response_strategy"]})
    return rows, latencies, dialogue_ms


def repetition(rows):
    later = [r for r in rows if r["turn"] > 1]
    replies = [r["reply"] for r in rows]
    gaps = [r["turns_since_sentence"] for r in later if r["turns_since_sentence"] is not None]
    return {
        "distinct_reply_ratio": round(len(set(replies)) / len(replies), 3),
        "exact_repeat_within_conversation_rate": rate(r["exact_repeat_in_conv"] for r in later),
        "consecutive_repeat_rate": rate(r["repeat_prev_reply"] for r in later),
        "sentence_repeat_rate": rate(bool(r["repeated_sentences"]) for r in later),
        "sentence_repeat_within_3_turns_rate": rate(bool(r["repeated_sentences"]) and r["turns_since_sentence"] <= 3
                                                    for r in later),
        "median_turns_before_a_sentence_returns": statistics.median(gaps) if gaps else None,
    }


def latency(latencies, dialogue_ms):
    return {
        "median": round(statistics.median(latencies), 1),
        "p95": round(sorted(latencies)[int(0.95 * (len(latencies) - 1))], 1),
        "max": round(max(latencies), 1),
        "dialogue_rules_median": round(statistics.median(dialogue_ms), 2),
    }


def summarize_repetition(rows, latencies, dialogue_ms):
    return {
        "turns": len(rows),
        "repetition": repetition(rows),
        "by_language": {lang: repetition([r for r in rows if r["input_language_label"] == lang])
                        for lang in sorted({r["input_language_label"] for r in rows})},
        "repeated": [f"{r['id']} {r['text']!r}: {r['repeated_sentences']}" for r in rows if r["repeated_sentences"]],
        "strategy_counts": {s: [r["strategy"] for r in rows].count(s) for s in sorted({r["strategy"] for r in rows})},
        "latency_ms": latency(latencies, dialogue_ms),
    }


def summarize(rows, latencies, dialogue_ms, ratings):
    def lang_ok(r):
        return r["reply_lang"] == r["expected_reply_lang"] or \
            {r["reply_lang"], r["expected_reply_lang"]} <= ROMAN_FAMILY

    for r in rows:
        entries = ratings.get(r["id"]) or []
        entries = entries if isinstance(entries, list) else [entries]
        rating = next((entry for entry in entries if entry["reply"] == r["reply"]), None)
        r["rated"] = rating is not None
        if r["rated"]:
            r.update(score=rating["score"], misread=rating["misread"], note=rating.get("note", ""),
                     context=rating.get("context"))
    rated = [r for r in rows if r["rated"]]

    def quality(group):
        group = [r for r in group if r["rated"]]
        mean = round(sum(r["score"] for r in group) / len(group), 2) if group else None
        return {"n": len(group), "quality": mean, "misread": rate(r["misread"] for r in group)}

    breakdown = {}
    for field in ("need", "category", "input_language_label"):
        for value in sorted({r[field] for r in rows}):
            breakdown[f"{field}={value}"] = quality([r for r in rows if r[field] == value])
    context_rows = [r for r in rated if r["needs_context"]]
    return {
        "turns": len(rows),
        "rated_turns": len(rated),
        "unrated_turns": [f"{r['id']}  {r['text']!r} -> {r['reply']!r}" for r in rows if not r["rated"]],
        "manual": {
            "mean_quality_0_2": round(sum(r["score"] for r in rated) / len(rated), 2) if rated else None,
            "good_rate": rate(r["score"] == 2 for r in rated),
            "unmet_rate": rate(r["score"] == 0 for r in rated),
            "misread_rate": rate(r["misread"] for r in rated),
            "context_kept": {v: sum(1 for r in context_rows if r.get("context") == v)
                             for v in ("yes", "partial", "no")},
            "note": "computed over rated turns only; rate the unrated turns for a complete figure",
        },
        "automatic": {
            "act_accuracy": rate(r["act"] == r["expected_act"] for r in rows),
            "reply_language_strict": rate(r["reply_lang"] == r["expected_reply_lang"] for r in rows),
            "reply_language_loanword_tolerant": rate(lang_ok(r) for r in rows),
            "language_failures": [f"{r['id']} {r['text']!r} -> {r['reply_lang']}" for r in rows if not lang_ok(r)],
            "function_match": rate(r["function_ok"] for r in rows),
            "context_turns_reply_uses_prior_words": rate(r["uses_context_words"] for r in rows if r["needs_context"]),
            **repetition(rows),
            "strategy_counts": {s: [r["strategy"] for r in rows].count(s) for s in sorted({r["strategy"] for r in rows})},
        },
        "latency_ms": latency(latencies, dialogue_ms),
        "breakdown": breakdown,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--data", default=os.path.join(PROJECT_ROOT, "ml", "data", "eval", "local_engine_baseline.json"))
    parser.add_argument("--ratings", default=os.path.join(PROJECT_ROOT, "ml", "data", "eval", "local_engine_ratings.json"))
    parser.add_argument("--repetition-only", action="store_true")
    args = parser.parse_args()

    import pipeline  # noqa: E402  (loads the models)
    from ml.dialogue import detect_dialogue_act

    data = json.load(open(args.data, encoding="utf-8"))
    ratings = json.load(open(args.ratings, encoding="utf-8"))["ratings"] if os.path.exists(args.ratings) else {}
    rows, latencies, dialogue_ms = run(data, pipeline, detect_dialogue_act)
    summary = summarize_repetition(rows, latencies, dialogue_ms) if args.repetition_only \
        else summarize(rows, latencies, dialogue_ms, ratings)
    out = os.path.join(PROJECT_ROOT, "ml", "reports", f"local_engine_{args.label}.json")
    json.dump({"summary": summary, "rows": rows}, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    printable = {k: v for k, v in summary.items() if k != "breakdown"}
    print(json.dumps(printable, ensure_ascii=False, indent=1))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
