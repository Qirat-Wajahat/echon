"""Speech-to-text through Groq's hosted Whisper (free tier), used when the user
has said which language they spoke (English, Urdu, or Urdu + English).

Why: on ECHON's code-switch test set (ml/reports/asr_groq_turbo_test.json)
whisper-large-v3-turbo roughly halves local Whisper small's word error rate on
mixed Urdu-English speech (0.12 vs 0.24) and keeps more English words in Latin
script (62% vs 40%), in about a second. Groq's free tier allows each Whisper
model 100 requests a day on this account (read from its rate-limit headers),
so ECHON falls back to local Whisper small whenever Groq is off, paused after
a rate limit, slow, or failing; transcription never depends on Groq.

Privacy: when this is on, the recording itself is sent to Groq (the transcript
already is, for replies). It is off unless ECHON_ASR_PROVIDER=groq. The API key
is read from the environment and never logged; transcripts are not logged."""

from __future__ import annotations

import os
import time
from types import SimpleNamespace

ASR_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
DEFAULT_ASR_MODEL = "whisper-large-v3-turbo"
# Whisper language names in Groq's verbose_json -> ISO codes.
LANGUAGE_CODES = {"english": "en", "urdu": "ur", "hindi": "hi"}

_paused_until = 0.0


class GroqASRUnavailable(Exception):
    """Groq transcription could not be used; the caller decodes locally."""


def asr_model() -> str:
    return os.getenv("ECHON_ASR_GROQ_MODEL", DEFAULT_ASR_MODEL).strip() or DEFAULT_ASR_MODEL


def asr_timeout() -> float:
    try:
        return max(2.0, float(os.getenv("ECHON_ASR_TIMEOUT", "15")))
    except ValueError:
        return 15.0


def paused_seconds() -> int:
    return max(0, int(_paused_until - time.time() + 0.999))


def groq_asr_status() -> dict:
    """Whether Groq transcription is active, and why not. Never includes secrets."""
    if os.getenv("ECHON_ASR_PROVIDER", "local").strip().lower() != "groq":
        return {"enabled": False, "model": asr_model(), "reason": "ECHON_ASR_PROVIDER is not groq"}
    try:
        import httpx  # noqa: F401
    except ImportError:
        return {"enabled": False, "model": asr_model(), "reason": "httpx package not installed"}
    if not os.getenv("GROQ_API_KEY"):
        return {"enabled": False, "model": asr_model(), "reason": "no Groq credentials (GROQ_API_KEY)"}
    reason = f"Groq {asr_model()} for user-selected languages; local Whisper small otherwise"
    if paused_seconds():
        reason += f"; paused {paused_seconds()} s after a free-tier rate limit"
    return {"enabled": True, "model": asr_model(), "reason": reason}


def _http_client(timeout: float):
    import httpx

    return httpx.Client(timeout=timeout)


def language_code(name: str | None) -> str | None:
    if not name:
        return None
    name = name.strip().lower()
    return LANGUAGE_CODES.get(name, name)


def transcribe(file_path: str, language: str, prompt: str | None = None):
    """Transcribe with Groq. Returns (segments, info) shaped like
    faster-whisper's, so the caller applies the same language policy,
    Devanagari rejection and uncertainty checks. Raises GroqASRUnavailable
    when Groq cannot be used for this request."""
    global _paused_until
    if not groq_asr_status()["enabled"]:
        raise GroqASRUnavailable("off")
    if paused_seconds():
        raise GroqASRUnavailable("rate_limited")
    data = {"model": asr_model(), "response_format": "verbose_json", "temperature": "0",
            "language": language}
    if prompt:
        data["prompt"] = prompt
    try:
        with _http_client(asr_timeout()) as client, open(file_path, "rb") as handle:
            response = client.post(
                ASR_URL,
                headers={"Authorization": "Bearer " + os.environ["GROQ_API_KEY"]},
                data=data,
                files={"file": (os.path.basename(file_path), handle)},
            )
    except Exception as error:  # timeout, connection, file
        raise GroqASRUnavailable(type(error).__name__) from None
    if response.status_code == 429:
        try:
            wait = float(response.headers.get("retry-after", "60"))
        except ValueError:
            wait = 60.0
        _paused_until = time.time() + min(max(wait, 1.0), 3600.0)
        raise GroqASRUnavailable("rate_limited")
    if response.status_code != 200:
        raise GroqASRUnavailable(f"http_{response.status_code}")
    try:
        body = response.json()
    except ValueError:
        raise GroqASRUnavailable("bad_response") from None
    raw_segments = body.get("segments") or []
    if not raw_segments and (body.get("text") or "").strip():
        raw_segments = [{"text": body["text"], "start": 0.0, "end": body.get("duration")}]
    segments = [
        SimpleNamespace(
            text=str(segment.get("text") or ""),
            start=segment.get("start"),
            end=segment.get("end"),
            no_speech_prob=segment.get("no_speech_prob"),
            avg_logprob=segment.get("avg_logprob"),
            compression_ratio=segment.get("compression_ratio"),
        )
        for segment in raw_segments
    ]
    info = SimpleNamespace(language=language_code(body.get("language")) or language,
                           language_probability=1.0, all_language_probs=None)
    return segments, info
