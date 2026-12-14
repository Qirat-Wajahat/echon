"""Which Groq model answered, why it switched, and how much each model was used.

Kept by the app itself, for the diagnostics panel and GET /llm/status:

- Per model: the last rate-limit numbers Groq reported in its response
  headers (authoritative for the whole Groq organisation at that moment, so
  they include other apps that share the key), the last outcome, the last
  rate-limit event and which limit it was.
- Application-observed request counts per model: today (UTC) and the last 24
  hours, by outcome. These count only requests this ECHON server sent. They
  are not the Groq account's usage.
- The reply side: which model (or the local planner) wrote the latest reply,
  the last model that succeeded, and when and why the active model last
  switched.

Exactly one request entry is recorded per HTTP request sent to Groq, and one
reply entry per reply. Nothing here holds message text, transcripts, Groq's
error messages, organisation ids or the API key: only model ids, outcomes,
limit types, counts and times.

Groq's daily request limit refills gradually, not at midnight: with a limit
of 100 requests a day, one request comes back about every 14.4 minutes (seen
in this account's headers on 2026-12-14: 22 used requests reported a full
reset in 5h16m48s = 22 x 14.4 min). Groq does not document this.

State lives in memory and, unless ECHON_LLM_USAGE_FILE is set to an empty
string, in a small JSON file (default: the system temp folder). A container
restart or scale-to-zero on Azure starts a fresh file.
"""

import json
import os
import re
import tempfile
import threading
import time
from datetime import datetime, timedelta, timezone

OUTCOMES = ("success", "rejected", "rate_limited", "error")
LIMIT_TYPES = {"RPM": "requests per minute", "RPD": "requests per day",
               "TPM": "tokens per minute", "TPD": "tokens per day"}
DAY_SECONDS = 86400
KEEP_DAYS = 14
LOCAL = "local"

_lock = threading.Lock()
_state: dict | None = None


def _now() -> float:
    return time.time()


def _iso(ts: float | None) -> str | None:
    return datetime.fromtimestamp(ts, timezone.utc).isoformat(timespec="seconds") if ts else None


def _day(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d")


def _usage_file() -> str | None:
    path = os.getenv("ECHON_LLM_USAGE_FILE")
    if path is None:
        return os.path.join(tempfile.gettempdir(), "echon_llm_usage.json")
    return path or None


def _empty() -> dict:
    return {"models": {}, "events": [], "daily": {}, "reply": {}}


def _load() -> dict:
    global _state
    if _state is None:
        _state = _empty()
        path = _usage_file()
        if path and os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as handle:
                    saved = json.load(handle)
                if isinstance(saved, dict):
                    _state.update({key: saved[key] for key in _empty() if key in saved})
            except (OSError, ValueError):
                pass  # a damaged file starts fresh; it only holds counters
    return _state


def _save(state: dict) -> None:
    path = _usage_file()
    if not path:
        return
    try:
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(state, handle)
        os.replace(tmp, path)
    except OSError:
        pass  # counters are diagnostics; never fail a reply over them


def reset(clear_file: bool = False) -> None:
    """Start from nothing (tests)."""
    global _state
    with _lock:
        _state = _empty()
        path = _usage_file()
        if clear_file and path and os.path.exists(path):
            try:
                os.remove(path)
            except OSError:
                pass


# --- Groq's rate-limit information -------------------------------------------

_DURATION = re.compile(r"(\d+(?:\.\d+)?)(ms|h|m|s)")


def parse_duration(value: str | None) -> float | None:
    """Groq's reset headers ("24h0m0s", "2m59.56s", "674ms") in seconds."""
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        pass
    parts = _DURATION.findall(value)
    if not parts:
        return None
    scale = {"h": 3600, "m": 60, "s": 1, "ms": 0.001}
    return round(sum(float(number) * scale[unit] for number, unit in parts), 3)


def _int(value):
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def parse_rate_headers(headers) -> dict:
    """Groq's x-ratelimit-* headers. Per Groq's docs the request numbers are
    per day (RPD) and the token numbers per minute (TPM)."""
    headers = headers or {}
    get = headers.get
    info = {
        "requests_per_day_limit": _int(get("x-ratelimit-limit-requests")),
        "requests_per_day_remaining": _int(get("x-ratelimit-remaining-requests")),
        "requests_full_reset_seconds": parse_duration(get("x-ratelimit-reset-requests")),
        "tokens_per_minute_limit": _int(get("x-ratelimit-limit-tokens")),
        "tokens_per_minute_remaining": _int(get("x-ratelimit-remaining-tokens")),
        "tokens_reset_seconds": parse_duration(get("x-ratelimit-reset-tokens")),
    }
    return {key: value for key, value in info.items() if value is not None}


_LIMIT_IN_MESSAGE = re.compile(r"\((RPM|RPD|TPM|TPD)\)|(requests|tokens) per (minute|day)", re.IGNORECASE)


def limit_type_from_429(message: str | None, rate: dict | None = None) -> str | None:
    """Which limit a 429 was for: RPM, RPD, TPM or TPD, or None if Groq did
    not say. Only the type is kept, never the message (it holds the
    organisation id)."""
    match = _LIMIT_IN_MESSAGE.search(message or "")
    if match:
        if match.group(1):
            return match.group(1).upper()
        return ("R" if match.group(2).lower() == "requests" else "T") + \
            ("PM" if match.group(3).lower() == "minute" else "PD")
    rate = rate or {}
    if rate.get("requests_per_day_remaining") == 0:
        return "RPD"
    if rate.get("tokens_per_minute_remaining") == 0:
        return "TPM"
    return None


# --- Recording ---------------------------------------------------------------

def record_request(model: str, outcome: str, rate: dict | None = None, limit_type: str | None = None,
                   error: str | None = None, pause_seconds: float | None = None, now: float | None = None) -> None:
    """One HTTP request this server sent to Groq. outcome: success (reply
    accepted), rejected (Groq answered but the reply failed ECHON's checks),
    rate_limited (429) or error (anything else, including no connection)."""
    if outcome not in OUTCOMES:
        raise ValueError(f"unknown outcome {outcome}")
    now = now or _now()
    with _lock:
        state = _load()
        entry = state["models"].setdefault(model, {})
        entry.update({"last_request_at": now, "last_outcome": outcome, "last_error": error})
        if rate:
            # A 429 carries only some of the headers: keep the rest from before.
            entry["groq_reported"] = {**(entry.get("groq_reported") or {}), **rate, "observed_at": now}
        if outcome == "success":
            entry["last_success_at"] = now
        if outcome == "rate_limited":
            entry["last_rate_limit"] = {"at": now, "limit_type": limit_type,
                                        "pause_until": now + pause_seconds if pause_seconds else None}
        state["events"].append([now, model, outcome])
        cutoff = now - 2 * DAY_SECONDS
        state["events"] = [event for event in state["events"] if event[0] >= cutoff]
        day = state["daily"].setdefault(_day(now), {}).setdefault(model, dict.fromkeys(OUTCOMES, 0))
        day[outcome] = day.get(outcome, 0) + 1
        for old in sorted(state["daily"])[:-KEEP_DAYS]:
            del state["daily"][old]
        _save(state)


def record_reply(source: str, eligible: bool, reason: str | None = None, now: float | None = None,
                 primary: str | None = None) -> None:
    """One reply. source: the Groq model id that wrote it, or "local".
    eligible: whether Groq could have written it (False for crisis, urgent
    and clarify replies, which are never sent to Groq). Only eligible
    replies change the active model, so a by-design local reply is not
    shown as a switch. reason: why the main model was not used, if it wasn't.
    primary: the main model, so a first reply from anything else counts as a
    switch away from it."""
    now = now or _now()
    with _lock:
        state = _load()
        reply = state["reply"]
        reply["last"] = {"source": source, "at": now, "eligible": eligible, "reason": reason}
        if source != LOCAL:
            reply["last_success"] = {"model": source, "at": now}
        if eligible:
            previous = reply.get("active") or primary
            if previous and previous != source:
                reply["last_switch"] = {"at": now, "from": previous, "to": source, "reason": reason}
            reply["active"] = source
            reply["active_reason"] = reason
        if source == LOCAL:
            day = state["daily"].setdefault(_day(now), {}).setdefault(LOCAL, {"replies": 0})
            day["replies"] = day.get("replies", 0) + 1
        _save(state)


# --- Reading -----------------------------------------------------------------

def last_limit_type(model: str) -> str | None:
    """RPM, RPD, TPM or TPD for the model's last 429, if known."""
    with _lock:
        return ((_load()["models"].get(model) or {}).get("last_rate_limit") or {}).get("limit_type")


def _counts(state: dict, model: str, now: float) -> dict:
    today = dict.fromkeys(OUTCOMES, 0)
    today.update(state["daily"].get(_day(now), {}).get(model, {}))
    last_24h = dict.fromkeys(OUTCOMES, 0)
    for at, name, outcome in state["events"]:
        if name == model and at >= now - DAY_SECONDS:
            last_24h[outcome] += 1
    # Requests that reached Groq and so used its daily request quota.
    for counts in (today, last_24h):
        counts["sent_to_groq"] = counts["success"] + counts["rejected"] + counts["rate_limited"]
    return {"today_utc": today, "last_24h": last_24h}


def model_status(entry: dict, paused_seconds: int, provider_enabled: bool, now: float) -> tuple[str, str]:
    """(status, detail): available, rate_limited, unavailable or unknown."""
    if not provider_enabled:
        return "unavailable", "Groq replies are turned off on this server"
    limit = entry.get("last_rate_limit") or {}
    if paused_seconds:
        kind = LIMIT_TYPES.get(limit.get("limit_type"), "a rate limit")
        return "rate_limited", f"Paused {paused_seconds} s after Groq refused a request ({kind})"
    reported = entry.get("groq_reported") or {}
    if reported.get("requests_per_day_remaining") == 0 and reported.get("requests_per_day_limit"):
        # One request refills every day / limit seconds (see the module note).
        refill = DAY_SECONDS / reported["requests_per_day_limit"]
        if now - reported["observed_at"] < refill:
            return "rate_limited", "Groq reported 0 requests left today; about one comes back every " \
                                   f"{round(refill / 60, 1)} min"
    if entry.get("last_error") in {"http_401", "http_403", "http_404"}:
        return "unavailable", f"Groq refused the last request ({entry['last_error'].replace('_', ' ').upper()})"
    outcome = entry.get("last_outcome")
    if outcome in {"success", "rejected"}:
        return "available", "Last request was answered"
    if outcome == "rate_limited":
        return "unknown", "Rate-limit pause is over; not tried since"
    if outcome == "error":
        return "unknown", f"Last request failed ({entry.get('last_error') or 'error'})"
    return "unknown", "Not used since this server started"


def snapshot(primary: str, backups: list[str], provider_enabled: bool, paused_seconds, now: float | None = None) -> dict:
    """Everything the diagnostics panel shows. paused_seconds(model) gives
    the seconds left on a model's rate-limit pause."""
    now = now or _now()
    with _lock:
        state = _load()
        models = []
        for role, model in [("primary", primary)] + [("backup", name) for name in backups]:
            entry = state["models"].get(model, {})
            status, detail = model_status(entry, paused_seconds(model), provider_enabled, now)
            reported = dict(entry.get("groq_reported") or {})
            if reported:
                reported["observed_at"] = _iso(reported["observed_at"])
            limit = dict(entry.get("last_rate_limit") or {})
            if limit:
                limit["at"] = _iso(limit["at"])
                limit["pause_until"] = _iso(limit.get("pause_until"))
                limit["limit_name"] = LIMIT_TYPES.get(limit.get("limit_type"))
            models.append({
                "model": model, "role": role, "status": status, "status_detail": detail,
                "paused_seconds": paused_seconds(model),
                "last_request_at": _iso(entry.get("last_request_at")),
                "last_success_at": _iso(entry.get("last_success_at")),
                "last_rate_limit": limit or None,
                "groq_reported": reported or None,
                "app_observed": _counts(state, model, now),
            })
        reply = state["reply"]
        active = reply.get("active")
        last = reply.get("last") or {}
        switch = dict(reply.get("last_switch") or {})
        if switch:
            switch["at"] = _iso(switch["at"])
        success = dict(reply.get("last_success") or {})
        if success:
            success["at"] = _iso(success["at"])
        local_today = state["daily"].get(_day(now), {}).get(LOCAL, {}).get("replies", 0)
        return {
            "provider_enabled": provider_enabled,
            "primary_model": primary,
            "backup_models": backups,
            "active_model": active,
            "active_provider": None if active is None else ("local" if active == LOCAL else "groq"),
            "fallback_active": bool(active) and active != primary,
            "fallback_reason": reply.get("active_reason") if active and active != primary else None,
            "last_reply": {"source": last.get("source"), "at": _iso(last.get("at")),
                           "eligible_for_groq": last.get("eligible"), "reason": last.get("reason")} if last else None,
            "last_successful_model": success.get("model"),
            "last_successful_at": success.get("at"),
            "last_switch": switch or None,
            "local_replies_today_utc": local_today,
            "models": models,
            "counts_note": ("Application-observed: requests this ECHON server sent since its usage file "
                            "was started. Not your Groq account's usage, which can include other apps; "
                            "groq_reported values come from Groq's own response headers."),
            "day_boundary": "UTC",
            "generated_at": _iso(now),
        }
