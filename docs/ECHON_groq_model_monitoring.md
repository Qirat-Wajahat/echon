# ECHON: Groq model usage, limits and active-model monitoring

**Status (26 December 2026):** live. The badge and its panel are on the website, and the backend has `/llm/status`. Sections 1 to 8 were written on 14 December and describe that work.

**Changed since:**

- **Backup models never answer someone who is hurting.** When the main model ran out, the smaller backup told a lonely student that hostel loneliness "has its own fun". If the person is sad, angry, afraid or in distress, ECHON now uses its own words. The panel then says "backup models are not used for someone who is hurting".
- **The fallback reason tells what happened with each model.** It used to give one reason for all of them, and once said "every Groq model was rate-limited" when only the main one was out for the day. Now it reads, for example: "openai/gpt-oss-120b was rate-limited (requests per day); openai/gpt-oss-20b answered in the wrong language or alphabet twice; qwen/qwen3.8-27b was rate-limited (tokens per minute)".
- **A reply that fails ECHON's checks is asked for once more,** with the reason, before the next model is tried. This can use one extra request per model. A model that declines to answer is not asked again.
- **Reading the numbers:** "31 of 100 daily requests left" means 69 were used in the last 24 hours, by anything on the same Groq account.
- **There can be several backups,** listed in `ECHON_LLM_FALLBACK_MODELS`. The live site has two: `openai/gpt-oss-20b` and `qwen/qwen3.8-27b`.

## 1. Groq limits for the two models

### Verified for this account

These values come from Groq's own `x-ratelimit-*` response headers on 2026-12-14. I sent one minimal request to each model and printed only the headers.

| | `openai/gpt-oss-120b` (primary) | `openai/gpt-oss-20b` (backup) |
|---|---|---|
| Requests per day (`x-ratelimit-limit-requests`) | **100** | **100** |
| Tokens per minute (`x-ratelimit-limit-tokens`) | **8,000** | **8,000** |
| Requests left at the time | 0 | 78 |
| Time until fully refilled (`x-ratelimit-reset-requests`) | 24h0m0s | 5h16m48s |

**Each model has its own allowance.** At the same moment, one had 0 requests left and the other had 78. So moving to the backup uses the backup's allowance, not the primary's.

**The daily limit refills gradually, not at midnight.** 22 used requests reported a full reset in 5h16m48s, which is exactly 22 × 14.4 minutes. 14.4 minutes is 24 h ÷ 100. So one request comes back about every 14.4 minutes, and a fully used model takes 24 hours to refill completely.

A real 429 seen later confirms this: Groq's `retry-after` for the primary's daily limit was 853 s, about 14.2 minutes. Groq doesn't document how resets work; this is inferred from the account's own headers.

### Published, not verified for this account

Groq's [rate-limits page](https://console.groq.com/docs/rate-limits) lists, for both models: 10 requests per minute, 100 requests per day, 8K tokens per minute and 200K tokens per day. Its markdown version says these are "the base limits for the Developer plan". No free-plan numbers were readable. The headers don't report the per-minute request limit or the per-day token limit, so those two are unverified for this account.

### Other points

- **Your account's limits dashboard was not checked.** [console.groq.com/settings/limits](https://console.groq.com/settings/limits) needs a login, and Chrome isn't signed in to Groq. If you sign in, that page is the authoritative source for all four limits.
- **Limits apply to the whole Groq organisation.** Any other app using the same key draws on the same allowances.
- **Cached tokens don't count** toward the limits, per Groq's docs.
- **Some accounts also have separate input and output token limits**, per Groq's docs.
- **Context and output size:** both models have a 131,072-token context and up to 65,536 output tokens.

### Can the app tell which limit was hit?

- **From the headers:** yes for the daily request limit and the per-minute token limit, and the app now records both.
- **From the 429 response body:** Groq's docs don't describe it. The app looks for the limit type (RPM, RPD, TPM or TPD) in the error message, and otherwise works it out from the headers. Only the type is kept. The message itself names your organisation, so it is never stored or logged.
- **In practice:** the real 429 above was identified as the daily request limit.

## 2. Expected capacity

- **Up to about 200 Groq replies in any 24 hours:** 100 from each model. Each reply uses one request while the primary is available.
- **Once both are used up:** about one reply every 14.4 minutes per model, roughly 8 an hour in total. Everything else gets local replies.
- **Tokens per minute (8,000):** one reply uses about 1–3k tokens, so roughly 3–5 replies a minute per model. That limit rarely matters for one user.
- **Refused requests:** when a model is paused, ECHON doesn't call it. When the pause ends, ECHON tries it once. Whether a refused (429) request counts against the daily limit isn't documented.

## 3. Audit of the code before this change

| Question | Finding |
|---|---|
| Which model handled a request? | Correct per reply: `response_generation.model` names the model on success and is `null` for a local reply. |
| Is the primary rate-limited? | Only an in-memory pause timer, visible as a line of text in `/status`. |
| Is the backup in use, and why? | Not recorded anywhere except the logs. |
| Is the primary retried after its pause? | Yes: every reply tries the primary first once its pause has ended. The pause lasts as long as Groq's `retry-after` says (60 s if missing, at most 1 hour). |
| Is the local fallback in use? | Visible per reply (`path: planner`, `fallback_reason`), with no overall state. |
| Groq's rate-limit headers and 429 body | Ignored. |
| Docstring limits | "30 RPM / 1,000 RPD", which is wrong for this account. Now corrected. |
| State | In one process, which is right for the single uvicorn worker. It resets when the container restarts or scales to zero. |

## 4. What was added

**Recording** (`ml/llm_usage.py`, new):
- **One entry per HTTP request sent to Groq**, with one of four outcomes:
  - `success`: the reply was accepted.
  - `rejected`: Groq answered, but the reply failed ECHON's checks.
  - `rate_limited`: a 429.
  - `error`: anything else, including no connection.
- **One entry per reply:** which model wrote it, or `local`.
- **Kept per model:** the last numbers Groq reported in its headers, the last rate-limit event and which limit it was, and counts for today (UTC) and the last 24 hours.
- **Active model and switches:**
  - Only replies that Groq could have written change the active model. Safety and "please repeat" replies are never sent to Groq, so they don't count as switches.
  - A first reply from the backup counts as a switch away from the primary.
- **Nothing sensitive is stored:** no message text, transcripts, Groq error messages, organisation ids or API key.
- **Storage:** the state is saved to a small JSON file (`ECHON_LLM_USAGE_FILE`, default the system temp folder; empty means memory only), so it survives a local restart. On Azure the file starts fresh whenever the container restarts.

**Status for each model:**

| Status | Meaning |
|---|---|
| `available` | The last request was answered. |
| `rate_limited` | Paused after a 429, or Groq reported 0 requests left within the last 14.4 minutes. |
| `unavailable` | Groq is turned off, or Groq refused with 401, 403 or 404. |
| `unknown` | Not used since the server started, or the pause has ended but the model hasn't been tried since. |

**Backend:**
- `ml/llm_responder.py` records every request and reply. It reads Groq's headers and the limit type from a 429. The tracker can never break a reply.
- `backend/main.py` adds `GET /llm/status`, which is read-only and contains no secrets.

**Frontend** (`index.html`, `app.js`, `style.css`, assets now `?v=6`):
- **A model badge in both headers** (home screen and conversation): green "GPT-OSS 120B", amber "GPT-OSS 20B · backup", or grey "Local replies". Before any reply since the server started, it shows the model that would answer next.
- **Clicking the badge opens the Reply model panel**, which shows:
  - the latest reply's model and provider
  - primary and backup models
  - model status and fallback status
  - the fallback reason
  - the last successful model and the last switch (time, from → to)
  - local replies today
- **The panel has a card for each model**, showing its status and detail, what Groq last reported (requests left of 100, time to full refill, tokens per minute, and when), the last rate limit, and this server's counts for today (UTC) and the last 24 hours.
- **The counts are labelled as application-observed**, not account usage.
- **Each message's details panel** now has a "Reply by" line.

**Tests:**
- `tests/test_llm_model_diagnostics.py` (new) has 16 tests.
- `tests/conftest.py` (new) keeps the tracker in memory during tests.

## 5. How to identify the active model and check recovery

- **In the app:** the badge in the header shows which model wrote the latest reply. Click it for the full panel. Each message's details also show "Reply by".
- **Through the API:**
  - `GET /llm/status` → `active_model`, `fallback_active`, `fallback_reason`, `last_switch`.
  - Per reply, `/chat` and `/analyze` return `response_generation.model`.
- **Has the primary recovered?** Check the primary's card:
  - "Rate-limited" with "paused N min more": still paused.
  - "Unknown — rate-limit pause is over; not tried since": the next reply will try it.
  - "Available": it answered its last request.

  The app only learns that a model has recovered by trying it again, which it does on the first reply after the pause. "Groq reported N of 100 requests left" is the most recent account-wide figure Groq gave.

## 6. What the app can and cannot know

**It can know:**
- which model wrote each reply
- every request this server sent and its outcome
- when and why it switched
- each model's pause
- Groq's own figures for daily requests left, tokens per minute and time to refill, as of the last request to that model

**It cannot know:**
- **Your account's total usage.** Other apps or local runs with the same key count too. The headers show the account-wide figure only at the moment of each request.
- **The per-minute request limit and the per-day token limit,** because the headers don't include them.
- **Anything after a restart on Azure.** Counts and pauses start fresh, because there's no shared persistent storage.
- **Which user caused a switch.** The state is shared by everyone using the same server.

## 7. Verification

**Simulated Groq tests** (`tests/test_llm_model_diagnostics.py`, realistic headers and 429 bodies):
1. The primary works normally.
2. The primary hits its daily limit and the backup takes over, with the switch and the reason recorded.
3. The backup keeps answering while the primary is paused, and the primary isn't called.
4. The primary is selected again after its pause, and the switch back is recorded.
5. Both models are rate-limited and the local fallback is used, with a reason for both "rate-limited" and "paused".
6. The diagnostics name the right model for each of four replies in a row.
7. Each request is counted exactly once: the recorded entries equal the HTTP requests sent.
8. A reply in the wrong script is still rejected, counted as `rejected`, and doesn't switch models.

Also covered:
- safety and clarify replies don't count as switches
- a 401 marks the model unavailable
- Groq being turned off
- no key, organisation id or message text in the status output
- 0 requests left reported as rate-limited
- token numbers kept after a 429
- parsing of Groq's durations and limit types
- counts surviving a restart through the file
- the `/llm/status` endpoint

**Full suite:** 346 passed (330 before), plus 10/10 Node renderer tests.

**Real end-to-end check:** a local backend with real Groq and the local frontend, in the in-app browser.

| Message | What happened |
|---|---|
| 1 | The real primary answered 429 (daily request limit, `retry-after` 853 s). The backup answered. The badge changed to "GPT-OSS 20B · backup", and the panel showed the fallback reason "openai/gpt-oss-120b was rate-limited (requests per day)" and the primary's card with "0 of 100 daily requests left". |
| 2 | The primary answered 429 again. The backup answered, but its reply failed ECHON's checks, so a local reply was used. The panel showed "Local replies", the reason "Groq's reply failed ECHON's checks", and the switch "GPT-OSS 20B → Local replies". The counts matched: primary 2 sent / 2 rate-limited, backup 2 sent / 1 answered / 1 rejected. |

The badge also fits on a 375 px mobile screen.

**Real Groq requests used for all of this:** 6 in total. The primary got 1 for the header check plus 2 that were refused (429). The backup got 3. Nothing was sent just to test the limits.

## 8. Limitations and open points

- **The backup model's reply quality is uneven.** One of its two real replies today was rejected by ECHON's checks. Rejected replies fall back to local replies, which keeps the app safe but means fewer Groq replies.
- **"Next model" before any reply is an estimate.** Before any reply since a restart, the badge shows the model that would be tried next. It may change after the first request, for example if the primary turns out to be at its limit.
- **Per-minute request limit and per-day token limit are unverified.** Only the dashboard (login needed) shows them for this account.
- **Medical replies already exist from earlier work.** This change adds no medical, diagnosis or emergency logic. But the work merged earlier today (PR #3, commit `8f8c519`, live in production) contains an urgent-medical reply that points to 1122 and self-care replies for mild symptoms. They were built for the earlier request for "cautious and proportionate" medical replies. If ECHON should have no medical response logic at all, they need to be removed in a separate change.
