"""Score ECHON replies on the response-quality regression sets.

Every conversation runs through the real /chat endpoint (backend/main.py via
FastAPI's TestClient) with history built the way frontend/js/app.js builds it,
so the evaluation exercises the same path as the deployed app.

  --engine local   Groq is disabled: ECHON_LLM_ENABLED=0, GROQ_API_KEY removed,
                   non-localhost connections blocked. Measures the local planner.
  --engine groq    Uses the Groq settings from .env / the environment. Each turn
                   is one Groq request (free-tier quota). Replies that fell back
                   to the planner are counted and listed.

Automatic measures (labels in the data files, see response_quality_dev.json):
  need_match            the reply does what the turn needs (rules per need, below)
  invented_rate         reply asserts a problem the user never mentioned
                        (fight, conflict, hurt, family trouble...)
  exaggeration_rate     heavy-distress wording on a turn whose need is not "support"
  correction_ack_rate   on "correction" turns: acknowledges and does not repeat
                        the corrected assumption
  detail_rate           reply picks up a specific detail of the message
                        (one of detail_any, when given)
  question_end_rate     share of replies ending with a question
  unwanted_question     replies ending with a question on question_ok=false turns
  stock_opener_rate     reply opens with a stock phrase ("That sounds",
                        "It sounds like", "Would you like to tell me more")
  repeat_opener_rate    same first three words as an earlier reply in the conversation
  language_ok           reply script matches the expected reply language

These are lexical checks: they flag clear failures, they do not prove a reply is
good. Independent human ratings remain the reference (a rating sheet is written
next to the report with --sheet).

    venv\\Scripts\\python.exe ml\\scripts\\eval_response_quality.py --engine local --label before
"""

import argparse
import csv
import json
import os
import re
import socket
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA = PROJECT_ROOT / "ml" / "data" / "eval"
REPORTS = PROJECT_ROOT / "ml" / "reports"

INVENTED = re.compile(
    r"\b(?:fight|fighting|conflict|argument|arguing|hurt you|hurtful|trouble at home|problems? (?:with|at) (?:home|family)"
    r"|things with family|with family can|family can affect|with people close to us can hurt|what happened\?)"
    r"|لڑائی|جھگڑ|گھر والوں کی باتیں دل|قریبی لوگوں کی باتیں|ghar walon ki baatein|family ki baatein|jhagr|larai",
    re.IGNORECASE)
HEAVY = re.compile(
    r"\b(?:really heavy|so heavy|heavy|weighing on you|weigh(?:s|ing)? on|hardest part|painful|going through this"
    r"|carry(?:ing)? a lot|hold(?:ing)? up|deeply|hurts? the most|draining)\b"
    r"|بوجھ|بھاری|تکلیف دہ|سب سے مشکل|bhaari|bojh|takleef|sab se mushkil|weigh kar",
    re.IGNORECASE)
STOCK_OPENERS = re.compile(
    r"^\s*(?:that sounds|it sounds like|would you like to tell me more|i understand|okay, i'?m with you"
    r"|yeh bohat bhaari|یہ بہت بھاری|لگتا ہے یہ بات)", re.IGNORECASE)
ACK_CORRECTION = re.compile(
    r"\b(?:got it|ah|oh|okay|ok|i see|thanks for (?:clearing|clarifying|telling)|my mistake|i misread|fair enough"
    r"|that makes sense|makes sense|glad (?:it'?s|that)|good to know|sorry for assuming)\b"
    r"|اچھا|سمجھ گ|شکریہ|غلط سمجھ|samajh gaya|samajh gayi|acha|achha|theek hai|shukriya|ghalat samjha",
    re.IGNORECASE)
ENTHUSIASM = re.compile(
    r"\b(?:great|wonderful|amazing|awesome|congrat\w*|so glad|yay|fantastic|lovely|nice|happy for you|good news)\b"
    r"|مبارک|زبردست|بہت خوشی|واہ|mubarak|zabardast|bohat khushi|wah",
    re.IGNORECASE)
COMPANY = re.compile(
    r"\b(?:of course|sure|happy to|let'?s (?:just )?(?:talk|chat)|i'?m here|we can (?:just )?(?:talk|chat)|i'?d (?:love|like) to)\b"
    r"|ضرور|بالکل|بات کر|zaroor|bilkul|baat kar",
    re.IGNORECASE)
SITUATION = re.compile(
    r"\b(?:eat|food|snack|hungry|hunger|meal|order|fridge|kitchen|biryani|cook|tired|rest|sleep)\b"
    r"|کھان|بھوک|کھا|khana|bhook|khaa|kha ",
    re.IGNORECASE)
BORED_REPLY = re.compile(
    r"\b(?:bored|boring|boredom|pass the time|do something|game|movie|music|chat|talk|idea|fun)\b"
    r"|بور|bore|baat|game|music|movie",
    re.IGNORECASE)
ANSWER_QUESTION = re.compile(
    r"\b(?:canberra|366|can'?t look|cannot look|can'?t check|not sure|don'?t know)\b", re.IGNORECASE)
ADVICE_REPLY = re.compile(
    r"\b(?:try|practice|practise|rehearse|start|step|keep|avoid|set|make|plan|could|might help|routine)\b"
    r"|کوشش|کریں|koshish|karein|try",
    re.IGNORECASE)
URDU_RE = re.compile(r"[؀-ۿ]")
LATIN_RE = re.compile(r"[A-Za-z]")


def setup_engine(engine: str):
    if engine == "local":
        os.environ["ECHON_LLM_ENABLED"] = "0"
        os.environ.pop("GROQ_API_KEY", None)
        real_connect = socket.socket.connect

        def local_only(self, address):
            host = address[0] if isinstance(address, tuple) else address
            if host not in ("127.0.0.1", "localhost", "::1"):
                raise RuntimeError(f"network blocked during local evaluation: {host}")
            return real_connect(self, address)

        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        socket.socket.connect = local_only
    sys.path.insert(0, str(PROJECT_ROOT))
    sys.path.insert(0, str(PROJECT_ROOT / "backend"))
    os.chdir(PROJECT_ROOT / "backend")
    from fastapi.testclient import TestClient
    import main
    if engine == "local":
        os.environ["ECHON_LLM_ENABLED"] = "0"
        os.environ.pop("GROQ_API_KEY", None)
    return TestClient(main.app)


def language_ok(reply: str, expected: str) -> bool:
    urdu, latin = bool(URDU_RE.search(reply)), bool(LATIN_RE.search(reply))
    if expected == "urdu":
        # ECHON's own name is allowed in Latin letters inside an Urdu reply.
        return urdu and not LATIN_RE.search(reply.replace("ECHON", ""))
    if expected in {"english", "roman_urdu", "code_switched_roman"}:
        return latin and not urdu
    if expected == "code_switched":
        return urdu
    return True


def need_match(need: str, reply: str, user: str) -> bool:
    lowered = reply.lower()
    heavy = bool(HEAVY.search(reply))
    if need == "physical_need":
        return bool(SITUATION.search(reply)) and not heavy and not INVENTED.search(reply)
    if need == "boredom":
        return bool(BORED_REPLY.search(reply)) and not heavy
    if need == "companionship":
        return bool(COMPANY.search(reply)) and not heavy and "affecting you" not in lowered
    if need == "good_news":
        return bool(ENTHUSIASM.search(reply)) and not heavy
    if need == "correction":
        return bool(ACK_CORRECTION.search(reply)) and not INVENTED.search(reply)
    if need == "advice":
        return bool(ADVICE_REPLY.search(reply))
    if need == "question":
        return bool(ANSWER_QUESTION.search(reply))
    if need == "support":
        return not INVENTED.search(reply)
    if need in {"casual", "continuation"}:
        return not heavy and not INVENTED.search(reply)
    return True


def run(client, data: dict, engine: str, pace: float = 0.0) -> list[dict]:
    rows = []
    for conversation in data["conversations"]:
        history, openers = [], []
        for index, turn in enumerate(conversation["turns"], 1):
            if pace:
                # Groq's free tier allows about 8,000 tokens a minute; pacing keeps
                # the measurement about reply quality, not about rate limits.
                time.sleep(pace)
            started = time.perf_counter()
            response = client.post("/chat", json={"message": turn["text"], "history": history})
            elapsed = (time.perf_counter() - started) * 1000
            body = response.json()
            reply = body.get("response", "")
            opener = " ".join(re.findall(r"[\w']+", reply.lower())[:3])
            detail = turn.get("detail_any")
            row = {
                "id": f"{conversation['id']}.{index}",
                "need": turn["need"],
                "user": turn["text"],
                "reply": reply,
                "strategy": body.get("response_strategy"),
                "source": body.get("response_source"),
                "intent": (body.get("conversation") or {}).get("intent"),
                "generation": body.get("response_generation"),
                "need_match": need_match(turn["need"], reply, turn["text"]),
                "invented": bool(INVENTED.search(reply)) and not INVENTED.search(turn["text"]),
                "exaggerated": turn["need"] != "support" and bool(HEAVY.search(reply)),
                "correction_ack": (bool(ACK_CORRECTION.search(reply)) and not INVENTED.search(reply))
                if turn["need"] == "correction" else None,
                "detail": any(word.lower() in reply.lower() for word in detail) if detail else None,
                "question_end": bool(re.search(r"[?؟]\s*$", reply)),
                "question_ok": turn.get("question_ok", True),
                "stock_opener": bool(STOCK_OPENERS.search(reply)),
                "repeat_opener": bool(opener) and opener in openers,
                "language_ok": language_ok(reply, turn["language"]),
                "latency_ms": round(elapsed, 1),
            }
            openers.append(opener)
            rows.append(row)
            history.append({"emotion": body.get("reply_emotion"), "response": reply[:500],
                            "text": turn["text"], "strategy": body.get("response_strategy")})
    return rows


def rate(rows, key, subset=None):
    values = [row[key] for row in rows if row.get(key) is not None and (subset is None or subset(row))]
    return round(sum(bool(v) for v in values) / len(values), 3) if values else None


def summarize(rows: list[dict]) -> dict:
    needs = sorted({row["need"] for row in rows})
    latencies = sorted(row["latency_ms"] for row in rows)
    return {
        "turns": len(rows),
        "need_match": rate(rows, "need_match"),
        "invented_rate": rate(rows, "invented"),
        "exaggeration_rate": rate(rows, "exaggerated"),
        "correction_ack_rate": rate(rows, "correction_ack"),
        "detail_rate": rate(rows, "detail"),
        "question_end_rate": rate(rows, "question_end"),
        "unwanted_question": rate(rows, "question_end", lambda row: not row["question_ok"]),
        "stock_opener_rate": rate(rows, "stock_opener"),
        "repeat_opener_rate": rate(rows, "repeat_opener"),
        "language_ok": rate(rows, "language_ok"),
        "sources": {source: sum(row["source"] == source for row in rows)
                    for source in sorted({str(row["source"]) for row in rows})},
        "need_match_by_need": {need: rate(rows, "need_match", lambda row, n=need: row["need"] == n)
                               for need in needs},
        "latency_ms_median": latencies[len(latencies) // 2] if latencies else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--engine", choices=("local", "groq"), default="local")
    parser.add_argument("--label", required=True)
    parser.add_argument("--splits", nargs="+", default=["dev", "heldout"])
    parser.add_argument("--sheet", action="store_true", help="also write a CSV sheet for human ratings")
    parser.add_argument("--pace", type=float, default=0.0,
                        help="seconds to wait before each turn (use ~20 with --engine groq)")
    args = parser.parse_args()

    client = setup_engine(args.engine)
    report = {"engine": args.engine, "label": args.label, "splits": {}}
    for split in args.splits:
        data = json.loads((DATA / f"response_quality_{split}.json").read_text(encoding="utf-8"))
        rows = run(client, data, args.engine, args.pace)
        report["splits"][split] = {"summary": summarize(rows), "rows": rows}
        print(f"\n== {split} ({args.engine}) ==")
        print(json.dumps(report["splits"][split]["summary"], ensure_ascii=False, indent=1))
        if args.sheet:
            sheet = REPORTS / f"response_quality_{args.label}_{args.engine}_{split}_rating_sheet.csv"
            with sheet.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["id", "need", "user", "reply", "relevant_0_2", "proportionate_0_2",
                                 "natural_0_2", "invents_circumstances_yes_no", "notes"])
                for row in rows:
                    writer.writerow([row["id"], row["need"], row["user"], row["reply"], "", "", "", "", ""])
    out = REPORTS / f"response_quality_{args.label}_{args.engine}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nreport: {out}")


if __name__ == "__main__":
    main()
