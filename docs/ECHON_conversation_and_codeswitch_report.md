# ECHON: natural replies and Urdu–English code-switched speech

> **Historical report.** It describes ECHON when it was written, and parts have changed since. For ECHON as it is now, see the [project overview](PROJECT_OVERVIEW.md), [models](MODELS_AND_AI.md) and the [multimodal upgrade](ECHON_multimodal_upgrade.md).

This report covers two problems: replies that sounded robotic and assumed problems the user never mentioned, and mixed Urdu–English speech being turned into a single language. For each one it gives the cause, the change, how the change was evaluated, and what is still not verified.

Hardware for all measurements: Windows 11, Intel i5-1145G7, 16 GB RAM, no GPU, Python 3.11.

---

## 1. Root-cause report: robotic and repetitive replies

The reported conversation was replayed through `/chat` with the frontend's history format. It reproduced every reply the user saw. Each cause below was confirmed in the code and by replaying that conversation.

| # | Symptom | Cause (file) |
|---|---|---|
| a | All deployed replies came from templates | The Azure app has no `ECHON_LLM_ENABLED` or `GROQ_API_KEY`; only `ECHON_ALLOWED_ORIGINS` is set. Groq was never called in production, so every reply came from the rule-based planner. |
| b | Groq replies switched back to templates without warning, even locally | The Groq free tier allows about 8,000 tokens per minute. Each request was about 1,400–1,550 input tokens, so after about four requests in a minute Groq returned 429, ECHON paused, and the planner answered. The API response did not say why. |
| c | "Things with family can affect us very deeply" after "my parents went out" | `ml/responses.py`: a topic keyword (parents) plus a negative model label (sad) was enough to choose the `topic_negative` template, even when the user's words contained no sign of distress. |
| d | Hunger and tiredness were treated as sadness | `_conversational_plan` returned nothing whenever the emotion model gave a clear negative label, so physical states were ignored. |
| e | "Can you just chat with me?" got "That sounds like part of what's been weighing on you" | There was no companionship or boredom intent. The dialogue-state tracker continued the earlier "sad thread". |
| f | Corrections ("No, there is no fight") were not accepted | Corrections were handled as generic disagreement, and `thread_is_negative` kept counting the turns the user had just corrected. |
| g | "It didn't affect me in a way of hurting" was read as being unwell | `ml/dialogue.py` physical-state cues ignored negation. |
| h | 85–94% of replies ended in a question | Most planner strategies used a reflect-then-ask structure. |
| i | "You sound a bit lighter" on typed text | The "lifted" rule used voice wording without checking that the message was spoken. |
| j | "woh bas beemar hai" (he is just ill) got "aap ki tabiyat theek nahi" (you are not well) | The physical state was always applied to the user, never to the third person the message was about. |
| k | Groq could repeat the same mistakes | The Groq context carried emotion labels with no intent, no correction history and no sign of whether the words showed distress. The prompt did not forbid invented events or unneeded questions. |

## 2. Architecture

```
/chat or /analyze
  -> text emotion (unchanged model) -> fusion and disagreement (unchanged)
  -> detect_dialogue_act (ml/dialogue.py)       negation-aware physical states
       -> detect_intent (ml/conversation_intent.py)  [NEW]
            intent, distress, corrects_previous, state_subject, event_described
  -> generate_response_plan (ml/responses.py)
       1. social moves (greetings, thanks, agreement)
       2. intent routing [NEW]: correction, companionship, boredom, good_news, alone, physical_need
       3. the existing dialogue-state planner (advice, questions, support, continuation)
  -> build_llm_context + generate_reply (ml/llm_responder.py)
       optional Groq; the planner reply is the fallback; diagnostics recorded in `generation`
  -> API response (existing fields, plus `conversation.intent` and `response_generation`)
```

The intent layer decides what the message is for. This is separate from the emotion model's label. For example, "I'm bored" may be labelled *sad*, but the intent is *boredom*, and boredom calls for a light reply, not emotional support.

**Intents**, checked in priority order:

| Intent | Meaning |
|---|---|
| correction | The user is correcting ECHON's earlier reading. Only possible when there is history. |
| companionship | The user wants to just talk. |
| good_news | The user is sharing good news. |
| advice | The user asks for help with what to do. |
| boredom | The user is bored. |
| question | A factual or direct question. |
| physical_need | Hungry, tired, sleepy, unwell or busy, without words of distress. |
| alone | Being on one's own, without words of distress. |
| support | The user's words show distress. |
| continuation | The message continues the earlier topic. |
| casual | Anything else. |

All of these work in English, Urdu script and Roman Urdu.

## 3. Implementation

| File | Change |
|---|---|
| `ml/conversation_intent.py` (new) | Detects intent and distress, with negation awareness. Detects corrections (denials, negated feelings, clarifications), the subject of a state (the user or someone else), whether a bad event is described, and earlier corrections. |
| `ml/dialogue.py` | Negation handled within a clause for tired, hungry and unwell ("couldn't sleep" still counts as sleep). Added hunger phrases ("nothing to eat", "کھانے کو کچھ نہیں"). Every dialogue reading now includes `intent` and `intent_detail`. |
| `ml/responses.py` | Intent routing in `_intent_plan` for `accept_correction`, `casual_chat`, `boredom`, `share_joy`, `keep_company` and `physical_state` (including about someone else). New phrase banks in all five reply styles. Topic lines such as "Things with family…" now require words of distress. `planned_emotion` treats a negative label on a situational message without distress as neutral. "What happened?" is not asked when the user has already described the event. |
| `ml/dialogue_state.py` | `thread_is_negative` ignores turns up to the user's latest correction. |
| `ml/llm_responder.py` | Rewritten prompt and extended context. `generation` diagnostics and one structured log line per reply. Empty context fields are left out to save tokens. |
| `backend/pipeline.py` | Adds `intent` to `conversation`, history to the LLM context, and `response_generation` to the `/chat` and `/analyze` responses. Adds the code-switch decode path (section 5). |
| `backend/main.py` | No API change. |
| Frontend | No change needed: it shows `response` whatever its source. |

The API changes are additive only. All existing fields keep their names and meaning.

## 4. Groq integration report

**What was checked**

| Item | Local (`.env`) | Deployed (Azure Container Apps) |
|---|---|---|
| Environment loading | `GROQ_API_KEY` set (length 56, never printed); `ECHON_LLM_ENABLED` set | Originally neither was set. Since revision `echon-api--groq12132159`: `ECHON_LLM_ENABLED=1`, and `GROQ_API_KEY` refers to the Azure secret `groq-api-key`, which the owner added in the portal. `/status` shows `llm_replies: true`, model `openai/gpt-oss-120b`. |
| Request sent | Yes: 36 of 36 evaluation turns, using `--pace 20` | Yes: 2 of 2 live test messages |
| Provider success | 36 of 36 with 200 OK, about 1,300–1,400 input tokens | 2 of 2: `path: llm`, `provider_outcome: success`, `validation: passed`, `fallback_reason: null`; 501 ms and 583 ms |
| Validation | Script, language and length checks (`validate_reply`) | Same code |
| Fallback | Mocked tests cover 429, pause, invalid reply, disabled and missing key | Before the key was set: planner, reason `groq_disabled`. Now: not triggered in the tests. |
| Frontend display | The reply text is shown the same way for both sources; the Groq notice depends on `/status` | Same |

**Structured log.** One line per reply, with no message text and no key:

```
reply_generation path=llm llm_enabled=True llm_attempted=True provider_outcome=success validation=passed fallback_reason=None intent=boredom strategy=boredom latency_ms=812.4
```

The same fields are returned in the `response_generation` field. `fallback_reason` is one of:

- `groq_disabled`
- `groq_rate_limited`
- `groq_rate_limit_pause`
- `groq_reply_failed_validation`
- `groq_malformed_response`
- `groq_refused`
- `never_sent_<strategy>`
- `planner_only`

**Context added for Groq**

- `intent`
- `corrects_previous`
- `words_express_distress`
- `state_subject`
- `corrections_in_earlier_turns`: positions of earlier correction turns only. The user's own words stay in the user turns and are never copied into the system message.

**Prompt rules added**

- Never invent events or problems.
- Never contradict an earlier correction.
- Emotion labels are uncertain estimates; do not describe the user as sad when the words show no distress.
- Do not end every reply with a question, and avoid stock openers.
- Answer direct questions first.
- Keep the user's language and script.

**Production configuration (checked 13–14 Dec 2026).** Revision `echon-api--groq12132159` is healthy and takes 100% of traffic. Azure reports image `echon-api:latest`; its digest is `sha256:4dbcd4fc0b77131adeff1794cef4fed2932754d24dedfe0541b66c9d4c1453fb`, matching immutable ACR source tag `57720fa1746bea06f2f0b9fb101045ea0a6ac3e7`. This Azure backend build predates local commit `8f8c519`; it does not contain the current local changes. Earlier wording that attributed this production image to `e6606d3` was incorrect.

The owner created the secret `groq-api-key` in the portal; the key was never handled by the assistant or printed. Azure does not allow capitals or underscores in secret names, so the secret is `groq-api-key` and the container variable is `GROQ_API_KEY=secretref:groq-api-key`. `ECHON_LLM_ENABLED=1` was added. `ECHON_ALLOWED_ORIGINS`, ingress (external, port 7860), scaling (0–1 replicas) and resources (2 CPU / 4 GiB) are unchanged.

Live tests through the deployed `/chat`:

| Message | Intent | Reply | Diagnostics |
|---|---|---|---|
| "Hi! I just finished a nice cup of tea." | casual | "Hey there! A warm cup of tea sounds perfect—what kind did you have?" | `path: llm`, `provider_outcome: success`, `validation: passed` |
| "No I am just bored" (after a hunger turn) | boredom | "Anything fun you feel like doing while you wait?" | `path: llm`, `provider_outcome: success`, `validation: passed` |

Even with the key set, the free tier's tokens-per-minute limit means a fast conversation will sometimes fall back to the planner. `response_generation.fallback_reason` shows `groq_rate_limited` when that happens.

## 5. ASR: Urdu–English code-switching

### Root cause

Whisper assigns **one language token for each 30-second window**, and every word is then decoded in that language's writing style. Results for code-switched speech, from the real `englishUrdu.m4a` sample and from 15 dev clips:

| Mode | What happens |
|---|---|
| Automatic (`language=None`) | Usually detected as `hi`; 14 of 15 dev clips. ECHON's policy correctly withholds Hindi, so the user gets no transcript (93% withheld). |
| "Urdu / mixed" (forced `language="ur"`) | The words are recognised correctly, but English words come out phonetically in Urdu script: پرزنٹیشن for "presentation", لپٹاپ for "laptop", بیٹری for "battery". 0% of English words stayed in Latin script. |
| `recover_english_words` | A roughly 20-word lexicon. It almost never fired. |

So the problem is mainly **script choice, not recognition**: the acoustic model hears the English word, but the decoder spells it in Urdu.

### Strategies compared

All use the pipeline's own decode options.

| ID | Strategy |
|---|---|
| S0 | Current automatic mode, plus ECHON's policy |
| S1 | Current "Urdu / mixed": forced `ur` |
| S2 | Forced `ur` plus a code-switched initial prompt (Urdu script with English words in Latin). **Chosen.** |
| S3 | `multilingual=True`: faster-whisper's per-segment language detection |
| S2-medium | S2 on Whisper medium (already cached; not downloaded for this test) |

The candidates were chosen on the **dev split only**. The prompt was chosen from four candidates, and the selected prompt shares no word with the dev or test sentences (`ml/reports/asr_codeswitch_prompt_selection.json`). An earlier prompt contained "office", which is a test word, so it was rejected.

Dev results (15 synthetic mixed clips, small int8):

| Strategy | WER | CER | English kept in Latin | Urdu kept | Script correct | Switches recognised | Withheld |
|---|---|---|---|---|---|---|---|
| S0 automatic | 0.947 | 0.950 | 0.00 | 0.07 | 0.00 | 0.00 | 93% |
| S1 forced `ur` | 0.316 | 0.382 | 0.00 | 0.95 | 0.00 | 0.00 | 0% |
| S2 forced `ur` + prompt | **0.180** | **0.202** | **0.46** | 0.97 | 0.60 | 0.42 | 0% |
| S3 multilingual | 0.947 | 0.950 | 0.00 | 0.07 | 0.00 | 0.00 | 93% |

### Test results

These are the **held-out test split** results, scored once with no tuning. The split has 58 clips: 32 synthetic mixed clips (16 sentences × 2 voices, none used for the prompt choice), 12 RAVDESS English clips and 14 UrduSER Urdu clips. Source: `ml/reports/asr_codeswitch_test.json`.

**Mixed Urdu–English (32 clips)**

| Strategy | WER | CER | English kept in Latin | Urdu kept | Script correct | Switches recognised | Missing / extra / duplicated words | Withheld | Real-time factor |
|---|---|---|---|---|---|---|---|---|---|
| S0 automatic, current | 1.000 | 1.000 | 0.00 | 0.00 | 0.00 | 0.00 | 268 / 0 / 0 | **100%** | 1.74 |
| S1 forced `ur`, current "Urdu / mixed" | 0.313 | 0.325 | 0.12 | 0.92 | 0.19 | 0.08 | 6 / 2 / 0 | 0% | 0.87 |
| **S2 forced `ur` + code-switch prompt (deployed)** | **0.240** | **0.218** | **0.40** | 0.89 | **0.53** | **0.33** | 10 / 1 / 1 | 0% | 0.89 |
| S3 multilingual (per-segment language detection) | 1.000 | 1.000 | 0.00 | 0.00 | 0.00 | 0.00 | 268 / 0 / 0 | 100% | 1.75 |
| S2 on Whisper medium | 0.134 | 0.107 | 0.68 | 0.93 | 0.81 | 0.66 | 7 / 1 / 0 | 0% | 3.00 |

**Pure Urdu (14 UrduSER clips)**

| Strategy | WER | CER | Urdu kept | Script correct | Withheld |
|---|---|---|---|---|---|
| S0 automatic | 0.641 | 0.453 | 0.42 | 0.79 | 21% |
| S1 forced `ur` | 0.567 | 0.308 | 0.50 | 1.00 | 0% |
| **S2 forced `ur` + prompt** | **0.543** | **0.300** | 0.51 | 1.00 | 0% |
| S2 on medium | 0.398 | 0.222 | 0.64 | 1.00 | 0% |

**Pure English (12 RAVDESS clips)**

| Strategy | WER | CER | Script correct |
|---|---|---|---|
| S0 automatic, used when the user picks "Detect" or "English" | **0.000** | 0.000 | 1.00 |
| S1 forced `ur` | 1.153 | 0.958 | 0.00 |
| S2 forced `ur` + prompt | 1.069 | 0.949 | 0.00 |
| S3 multilingual | 0.000 | 0.000 | 1.00 |

**Cost on this laptop (small int8)**

| | Small | Medium |
|---|---|---|
| Model load (extra process memory) | +332 MB | +804 MB |
| Speed vs S2 on small | — | about 3.4× slower (RTF 3.0 vs 0.89) |

Latency was measured while other work was running on the laptop. Compare strategies within this run; the absolute times are only indicative.

**Interpretation**

- On mixed speech, the deployed S2 path beats the current "Urdu / mixed" decode on every quality measure:
  - WER: 0.313 → 0.240
  - CER: 0.325 → 0.218
  - English words kept in Latin script: 12% → 40%
  - Switch points recognised: 8% → 33%
- S2 is no worse on pure Urdu (WER 0.567 → 0.543) and is about as fast.
- Automatic mode, current behaviour, withholds **every** mixed clip because Whisper labels them `hi`. Per-segment detection (S3) does the same, so it does not fix mixed speech in automatic mode.
- Forcing `ur` on pure English is harmful. This is why the code-switch path applies only when the user chooses "Urdu / mixed"; "Detect" and "English" stay on automatic decoding, which scores WER 0.0 on English.
- Whisper medium with the same prompt is clearly more accurate: mixed WER 0.134, 68% of English kept, Urdu WER 0.398. But it is about 3.4× slower and needs about 0.8 GB more memory. On the deployed 2-vCPU container, a 4-second clip would take more than 10 seconds. It was **not** made the default. It is the best next step if response time allows, for example as an opt-in "accurate mode".

### Integration

- `ml/whisper_codeswitch.py` holds the shared decode options, the prompt and the reasoning behind them.
- `backend/pipeline.py`: when the user picks "Urdu / mixed" (`spoken_language=ur`), the decode adds `initial_prompt`. Everything else stays the same: one decode, segments and timestamps kept, Devanagari rejected, `recover_english_words` applied.
- `transcription_stages` gains `decode_path` (`user_selected_ur_codeswitch` or `standard`) and `uncertain_segments`. Uncertain segments are those where Whisper's `avg_logprob` is below −1.0 or `no_speech_prob` is above 0.6, so unclear speech is reported instead of being presented as certain.
- `decode_strategy` keeps its existing value (`user_selected_ur`).
- Set `ECHON_CODESWITCH_PROMPT=0` to turn the prompt off.
- **Automatic mode is unchanged.** It still runs one decode with `language=None`, and still withholds `hi` and Devanagari. S3 (per-segment detection) was no better than S0, because it detects `hi` on code-switched segments too. Relabelling `hi` as Urdu would break the documented Hindi policy and its tests.
- The transcript passes to text emotion, dialogue intent and the reply exactly as before.

---

## 6. Response-quality evaluation

**Method**

- Data: `ml/data/eval/response_quality_dev.json` (12 conversations, 20 turns) and `response_quality_heldout.json` (12 conversations, 16 turns).
- The held-out split was written **before any code change** and was not used for tuning.
- Every turn goes through the real `/chat` with frontend-style history (`ml/scripts/eval_response_quality.py`).
- `local` runs with the network blocked; `groq` uses the real API, paced at 20 s per turn to stay within the free tier.

**Metrics.** `need_match` is the share of replies that fit what the turn needs. Lower is better for invented, exaggeration, question-ending and stock-opener rates.

| Engine | Split | Phase | need_match | invented | exaggeration | correction acknowledged | uses user's detail | ends with "?" | unwanted question | stock opener | language OK |
|---|---|---|---|---|---|---|---|---|---|---|---|
| local | dev | before | 0.50 | 0.10 | 0.25 | 0.50 | 0.25 | 0.85 | 0.00 | 0.30 | 1.0 |
| local | dev | after | **1.00** | 0.00 | 0.05 | 1.00 | 0.75 | 0.55 | 0.00 | 0.15 | 1.0 |
| local | held-out | before | 0.75 | 0.00 | 0.00 | 1.00 | 0.25 | 0.94 | 1.00 | 0.25 | 1.0 |
| local | held-out | after | **1.00** | 0.00 | 0.00 | 1.00 | 0.58 | 0.56 | 1.00 | 0.13 | 1.0 |
| Groq | dev | before | 0.80 | 0.00 | 0.00 | 0.00 | 0.75 | 0.50 | 0.00 | 0.05 | 1.0 |
| Groq | dev | after | **0.95** | 0.00 | 0.00 | 0.50 | 0.83 | 0.35 | 0.00 | 0.05 | 1.0 |
| Groq | held-out | before | 0.81 | 0.00 | 0.00 | 1.00 | 0.67 | 0.63 | 1.00 | 0.06 | 1.0 |
| Groq | held-out | after | **0.88** | 0.00 | 0.06 | 1.00 | 0.83 | 0.31 | 0.00 | 0.00 | 1.0 |

All 36 Groq turns in both phases came from Groq, with no rate-limit fallback.

**The reported conversation, after the change (local planner):**

1. "…I'm hungry, waiting for the food" → *Being hungry while you wait is no fun. I hope the food arrives soon.*
2. "No, there is no fight…" → *Ah, got it, thanks for clearing that up. I shouldn't have assumed anything was wrong. Hopefully the food gets there soon.*
3. "Can you just chat with me?" → *Of course! We can just talk, you don't have to explain anything. How has your day been so far?*
4. "No I'm just bored" → *Ah, got it. Being stuck with nothing to do gets boring fast. We can chat for a bit, or I can suggest something to pass the time.*
5. Good news → *That's great, I'm glad! Enjoy the time with them.*

**Notes**

- The automatic metrics are keyword rules. Rating sheets for human scoring are written as `ml/reports/response_quality_*_rating_sheet.csv`.
- Some Groq "misses" are rule artefacts. For example, d05.2 acknowledges the correction in Roman Urdu without using one of the matched phrases.
- The held-out "unwanted question" for local after is a single turn.

## 7. Tests

The full suite is `venv/Scripts/python -m pytest tests`. Final result: **285 passed, 0 failed, 0 skipped**, plus 35 passed subtests.

| File | Covers |
|---|---|
| `tests/test_conversation_intent.py` (new) | Intents in three scripts. Correction only when there is history. Negated feelings. Wedding is not good news. Third-person states. Negation cases. The reported conversation replayed turn by turn. Family line only with distress. Correction keeps the earlier need. Someone else's illness is not the user's. The sad thread ends after a correction. Good news in Urdu and Roman Urdu. Reply emotion for situational messages. Fewer question endings. A described event is not asked about again. |
| `tests/test_reply_generation.py` (new) | Groq success, invalid reply, 429 and pause, disabled, missing key (no leak in logs or JSON). Intent and correction context. Prompt rules. Empty fields left out. The real `/chat` endpoint returns `conversation.intent` and `response_generation`. |
| `tests/test_codeswitch_asr.py` (new) | The "Urdu / mixed" path uses the prompt with one decode; timestamps kept; automatic and English modes get no prompt; `hi` still withheld; Devanagari rejected on the code-switch path; uncertain segments flagged; prompt can be turned off; scoring checks for transliteration, missing words and duplicates. |

All existing tests pass unchanged; no assertion was weakened. The baseline before this work was 244 passing tests.

## 8. Limitations and what is not verified

- **Deployed Groq** is verified with 2 live `/chat` requests (both `path: llm`, `success`). The container's application log lines could not be read through `az containerapp logs show`, which returned only the connection message. The proof therefore comes from the sanitized `response_generation` field in the API responses.
- **Groq free tier:** about 4 requests per minute of fast chatting before 429. The fallback is honest and logged, but replies then come from the planner.
- **ASR evaluation data is synthetic** (two clean TTS voices). It shows script behaviour, not accuracy on real speakers, accents, noise or phone microphones. No real code-switched recording with a verified reference exists in the repo. `ml/samples/englishUrdu.m4a` has no checked reference and is shown only as an example. A recording kit is in `ml/data/eval/asr_codeswitch/README.md`.
- **The code-switch prompt keeps fewer than half of English words in Latin script**: 46% on dev and 40% on test. The rest are still written in Urdu script, recognised correctly but in the wrong script. A general back-transliteration step (Urdu-script English words to Latin) was considered and not built: without an Urdu word list to protect real Urdu words, it would risk turning Urdu words into English.
- **Automatic mode still withholds most code-switched speech**, because Whisper labels it `hi`. Users should pick "Urdu / mixed" for mixed speech; the selector already exists.
- **large-v3-turbo was not downloaded** (about 1.6 GB). The medium comparison shows the cost of a larger model on this CPU.
- **Intent detection uses rules** (patterns in three scripts). Unusual phrasing falls back to `casual` and the general planner, not to a wrong emotional reading.
- The audio emotion model, the text emotion model and the PDC benchmark work were not changed.
