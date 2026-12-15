"""Score Groq-hosted Whisper (ml/groq_asr.py) on ECHON's code-switch ASR test split (synthetic
TTS clips, RAVDESS English, UrduSER Urdu) with the same scoring as
ml/scripts/eval_codeswitch_asr.py.

Usage (from the project root; uses one Groq request per clip and strategy, so
mind the free tier's 100 requests a day per Whisper model):
  venv/Scripts/python.exe ml/scripts/eval_groq_asr.py . <out_dir> G_selected_turbo

Each clip's scores are appended to rows.jsonl as soon as they arrive, so the
run can be resumed and watched. Only the synthetic and public-dataset clips
are sent (no user data). The API key is read from .env and never printed."""
import json
import os
import sys
import time

root, out_dir = os.path.abspath(sys.argv[1]), sys.argv[2]
os.makedirs(out_dir, exist_ok=True)
sys.path[:0] = [root, os.path.join(root, "ml", "scripts")]
os.chdir(root)

import httpx
from dotenv import load_dotenv

load_dotenv(os.path.join(root, ".env"))
from eval_codeswitch_asr import load_clips, score, DEVANAGARI  # noqa: E402
from ml.whisper_codeswitch import CODE_SWITCH_PROMPT  # noqa: E402

URL = "https://api.groq.com/openai/v1/audio/transcriptions"
KEY = os.environ["GROQ_API_KEY"]
client = httpx.Client(timeout=60)
rows_path = os.path.join(out_dir, "rows.jsonl")
done = set()
if os.path.exists(rows_path):
    for line in open(rows_path, encoding="utf-8"):
        row = json.loads(line)
        done.add((row["strategy"], row["file"]))


def limits_of(response):
    return {k: v for k, v in response.headers.items() if k.startswith("x-ratelimit") or k == "retry-after"}


def transcribe(path, model, language=None, prompt=None):
    data = {"model": model, "response_format": "verbose_json", "temperature": "0"}
    if language:
        data["language"] = language
    if prompt:
        data["prompt"] = prompt
    for attempt in range(4):
        with open(path, "rb") as handle:
            started = time.perf_counter()
            r = client.post(URL, headers={"Authorization": "Bearer " + KEY}, data=data,
                            files={"file": (os.path.basename(path), handle)})
        latency = time.perf_counter() - started
        if r.status_code == 429:
            wait = float(r.headers.get("retry-after", "20"))
            print(f"  429 from {model}; waiting {wait:.0f}s; {limits_of(r)}", flush=True)
            if wait > 1000:
                raise SystemExit("rate limit wait too long; stopping (resume later)")
            time.sleep(wait + 2)
            continue
        r.raise_for_status()
        body = r.json()
        return body.get("text", "").strip(), body.get("language"), latency, limits_of(r)
    raise SystemExit("still rate limited after retries; stopping (resume later)")


clips = load_clips("test")
strategies = {
    "G_selected_large": lambda c: ("whisper-large-v3", "en" if c["category"] == "english" else "ur",
                                   None if c["category"] == "english" else CODE_SWITCH_PROMPT),
    "G_auto_large": lambda c: ("whisper-large-v3", None, None),
    "G_selected_turbo": lambda c: ("whisper-large-v3-turbo", "en" if c["category"] == "english" else "ur",
                                   None if c["category"] == "english" else CODE_SWITCH_PROMPT),
}
only = sys.argv[3].split(",") if len(sys.argv) > 3 else list(strategies)
last_limits = {}
for name in only:
    choose = strategies[name]
    for index, clip in enumerate(clips, 1):
        if (name, clip["file"]) in done:
            continue
        model, language, prompt = choose(clip)
        text, detected, latency, last_limits = transcribe(clip["path"], model, language, prompt)
        withheld = None
        if DEVANAGARI.search(text):
            withheld, text = "devanagari", ""
        elif language is None and (detected or "").lower() not in ("english", "urdu", "en", "ur"):
            withheld, text = f"detected_{detected}", ""
        row = score(clip["reference"], text, clip["category"])
        row.update(strategy=name, category=clip["category"], withheld=withheld, detected=detected,
                   latency_s=round(latency, 3), file=clip["file"],
                   reference=clip["reference"], hypothesis=text)
        with open(rows_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{name} {index}/{len(clips)} {clip['category']} wer={row['wer']:.2f} "
              f"detected={detected} {latency:.1f}s", flush=True)
        if index in (1, len(clips)):
            print("  limits:", {k: v for k, v in last_limits.items() if "request" in k}, flush=True)
        time.sleep(3.2)  # stay under 20 requests a minute
print("limits after last request:", last_limits, flush=True)
print("DONE", flush=True)
