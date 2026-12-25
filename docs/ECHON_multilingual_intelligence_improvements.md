# ECHON — Multilingual understanding, conversation context, microphone fix and interface redesign

> **Historical report.** It describes ECHON when it was written, and parts have changed since. For ECHON as it is now, see the [project overview](PROJECT_OVERVIEW.md), [models](MODELS_AND_AI.md) and the [multimodal upgrade](ECHON_multimodal_upgrade.md).

This report covers one round of work on branch `echon-multilingual-conversation`. Everything ran on the
target hardware class (CPU only, no GPU). No model was retrained or replaced, and no paid service was added.
Groq (`openai/gpt-oss-120b`) is still the only optional external LLM, and it never produces emotion scores.

---

## 1. Original problems

| # | Symptom | Example |
|---|---------|---------|
| P1 | Short conversational replies classified as strong emotions | `hm mujha bhi ya hi lagta ha` ("I think so too") → **Happy 79%**, reply "Yeh sun kar waqai acha laga…" |
| P2 | Disagreement read as anger | `no I don't think so` → **Angry** |
| P3 | Physical states (tired, sleepy, neck pain) treated as emotions, generic advice replies | "my neck is hurting" → sadness-style reply |
| P4 | Conversation history did not inform understanding | History reached the planner only as previous emotions; agreement with a previous suggestion was not recognised |
| P5 | Roman Urdu clauses ignored in mixed messages | English + Roman Urdu message labelled plain English |
| P6 | Conversations-page microphone showed "No speech detected" while the homepage mic seemed to work | Mixed English–Urdu voice message in Detect mode |
| P7 | Interface dated, mood dots, missing element (`llmNotice`) referenced in JS, no recording states, `alert()`-style errors | — |

## 2. Root causes (with evidence)

**P1 — a preprocessing bug, not a model failure.** The classifier input is built by transliterating Roman Urdu
into Urdu script (`ml/roman_urdu.py`). `mujha`, `ya`, `ha` were missing from the lexicon, so the model received
the broken hybrid `hm mujha بھی ya ہی لگتا ha`. On that input `Horizon-Labs/multilingual-emotions-small`
returned `amusement 0.589`; amusement's per-label threshold is 0.20, so its ratio was 2.95 and it dominated →
Happy 79%. On correctly normalised input `مجھے بھی یہی لگتا ہے` the same model returned `neutral 0.68`,
`approval 0.16` — i.e. the pretrained model was fine. Replacing it was therefore not justified.

**P1/P2 — tone labels on short replies.** Even with correct input, GoEmotions-style labels such as
`approval`, `amusement`, `disapproval` describe a conversational *stance*, not an emotional state.
`disapproval 0.76` mapped straight to Angry.

**P3 — no notion of physical/situational state.** "Tired", "sleepy", "neck pain" activated
`sadness`/`disappointment`, and the planner treated them as distress.

**P4 — traced end to end.** The frontend sends up to 10 prior completed user turns
`{text, emotion, response, strategy}`, oldest first, current message excluded. The backend validated it, but the
classifier never used it, the local planner used only previous emotions/replies, and Groq saw the last 6 turns
without any structured signal (e.g. "this message agrees with your previous suggestion").

**P6 — not a recording bug.** Identical audio (a known WAV injected through a fake `getUserMedia`) recorded on
both mics produced identical uploads (WebM/Opus, ~78 KB, HTTP 200, full transcript). The real cause:
Urdu or mixed speech in **Detect** mode is frequently detected by Whisper small as `hi`
(the real mixed sample: `hi` p=0.85–0.88; earlier project data: 24/70 UrduSER clips). The Hindi safeguard
correctly withholds Devanagari output → empty transcript → the old frontend printed "No speech detected" for
*every* empty transcript. Confirmed live in the backend log during browser testing:
`source=conversation … Detected language 'hi' with probability 0.88 … status=unsupported_language`.

## 3. Technical decisions and why

| Decision | Alternatives considered | Why this one |
|---|---|---|
| Fix transliteration lexicon (`mujha`, `ya`, `ha`, `yahi`, `sahi`, `thakan`, `neend`, …); ambiguous tokens (`ha`, `ya`, `han`, `hoo`) never count as Urdu evidence for language ID | Retrain / swap emotion model | Evidence showed the model is correct on proper input; no training data or GPU needed |
| Rule-based **dialogue-act layer** (`ml/dialogue.py`) separate from emotion | Fine-tune an intent model; ask Groq to label acts | CPU-cheap (<1 ms), transparent, testable, works offline; Groq must not fabricate analysis |
| **Stance labels** count as half-weight neutral only when the dialogue layer says the message is a short conversational move with no affect words (and `disapproval` only for disagreement without anger words) | Hard-override emotion to neutral | Keeps the model's scores visible and real; context never *decides* emotion, it only discounts tone labels that are not emotions |
| Physical states reported separately (`physical_states`), strain labels discounted only for state-only messages | Treat tired = sad | Matches the requirement to separate emotional, physical and conversational dimensions |
| `uncertain` flag (top-2 margin < 0.15) and `evidence` field (`model` / `conversational_tone` / `physical_state` / `weak` / `none`) | Show a calibrated probability | The scores are uncalibrated; the UI says "relative model scores" and "low signal" instead of implying certainty |
| Speech: keep the Hindi safeguards untouched; add `speech_status` and let the **user** explicitly choose "Urdu or mixed" / "English" to re-transcribe the same recording | Map `hi`→`ur` automatically; force Urdu when `hi` is detected; `initial_prompt` biasing | All automatic options violate the Hindi policy or risk leakage; an explicit user choice is honest and compliant |
| One shared `VoiceRecorder` (`frontend/js/recorder.js`) for both mics | Patch the composer only | Removes the possibility of the two paths drifting apart again |

Hindi policy compliance: `hi` is never treated as Urdu, Devanagari is never accepted, Urdu is never forced
because `hi` was detected, unsupported/uncertain transcripts never reach the text classifier or Groq, the
existing safeguards are unchanged, and the Roman Urdu particle "hi" is handled only by the text lexicon
(it is ambiguous and never counts as language evidence). Re-transcription as Urdu happens only after the user
explicitly says the speech was Urdu or mixed.

## 4. Implementation

**ML / NLP**
- `ml/roman_urdu.py` — lexicon additions above; new ambiguous tokens. ("so" was tried and reverted: it made
  "so gross", "so annoying" look Roman Urdu.)
- `ml/dialogue.py` (new) — `detect_dialogue_act(text, history)` returns act (agreement, disagreement,
  acknowledgment, thanks, greeting, question, advice_request, clarification, emotional_disclosure, information),
  relation to the previous turn (`responds_to_previous`, `continuation`, `refers_to_previous`, `new_topic`, …),
  physical states, affect/anger words, and whether the previous reply was a suggestion or question. Urdu-script
  patterns also cover Roman Urdu because matching runs on the transliterated form. Emotional idioms
  ("sick of", "fed up", "تنگ آ") are stripped before physical-state detection.
- `ml/text_emotion.py` — stance-label grouping, `uncertain`, `evidence`, `model_labels` (top-5 raw labels).
- `ml/responses.py` — conversational strategies (acknowledge agreement/thanks, respond to disagreement,
  physical-state replies) with phrase banks in English, Urdu, Roman Urdu and both code-switched forms; direct
  questions upgrade the intent to answering; conversational strategies are skipped when a clear negative emotion
  is present.
- `ml/llm_responder.py` — Groq context gains `dialogue_act`, `relation_to_previous`, `physical_states`,
  `text_emotion_uncertain`, `text_emotion_evidence`, `previous_reply_was_suggestion`; system prompt says
  physical states are not emotions and not every message is emotional.
- `ml/mixed_script.py` — recovers English words Whisper writes in Urdu script in mixed speech
  (`script(s)`, `transcript`, `mix`), only in supporting context.

**Backend**
- `backend/pipeline.py` — dialogue analysis in both voice and text paths (skipped for unsupported language);
  new response fields `speech_status` (`ok` / `no_speech` / `unsupported_language` / `language_not_confirmed`)
  and `conversation`; one diagnostic log line per recording (status, duration, flags, segment count, transcript
  length — never content).
- `backend/main.py` — optional `client_source` form field (`home` / `conversation`), logged with request id,
  content type, history length, spoken language and converted duration. API structure otherwise unchanged.

**Frontend** (rewritten: `index.html`, `css/style.css`, `js/app.js`, new `js/recorder.js`; no framework)
- Shared recorder: MIME negotiation (webm/ogg/mp4 with matching file extension), 250 ms timeslice, blob built in
  `onstop` before tracks are released, rejection of <0.6 s / <1.2 KB recordings, live RMS level meter, 60 s
  limit, cancel (button or Esc). States idle / requesting / recording / processing / error with inline
  permission-denied guidance; `console.debug("[echon-audio] …")` with sizes and timings only.
- `speech_status` handling: "No speech was detected" only for real silence; language cards with
  "It was Urdu or mixed" / "It was English" (noting that English selection translates Urdu) re-sending the same
  recording; network/server errors shown separately with "Try again"; replies stay directly under their message
  after a retry; empty turns are excluded from history.
- Storage keys unchanged (`echora-chats`, `echora-theme`, `echora-spoken-language`) so existing conversations
  load. `?api=` override accepted only for localhost/127.0.0.1.
- Design: warm earth palette (light `#F6EFE6`/accent `#B4532A`, dark `#1E1510`/accent `#D9733F`), Cormorant
  Garamond + Inter + Noto Naskh Arabic, single stroke-icon sprite, no emojis, no mood dots, no model names on
  the homepage. Compact emotion chip → inline details (message type, language, voice vs words, six bars,
  evidence note) → full analysis dialog (fusion table, weights, vocal profile, audio quality, raw model labels).
  `dir="auto"` + `unicode-bidi: plaintext` for Urdu/mixed text; mobile drawer sidebar; `prefers-reduced-motion`
  respected; visible focus rings; keyboard support for the language control.

## 5. Model changes

None. Same text model, same audio model and features, same Whisper small int8, same six emotions,
same fusion (audio 0.6 / text 0.4). Changes are in input preparation, label grouping and the layers around
the models.

## 6. Evaluation (before → after)

Expected labels were written manually, not produced by the evaluated system. Reports are in `ml/reports/`.

| Set | Metric | Before | After |
|---|---|---|---|
| Existing text eval (author + held-out) | emotion / LID | baseline | **unchanged** (no regressions; code-switched LID 0.90 / 0.87 both before and after) |
| Text-context set | emotion accuracy | 0.771 | 0.812 |
| | false "happy" | 3 | 1 |
| | short-message accuracy | 0.50 | 1.00 |
| Conversation set (dev, 38 msgs / 9 convs — used while developing) | emotion | 0.842 | 1.00 |
| | dialogue act | 0.026 (no such layer) | 1.00 |
| | false happy | 3 | 0 |
| Conversation held-out (20 msgs / 3 convs) | emotion | 0.80 | 1.00 |
| | act — first run | — | **0.90** |
| | act — after post-hoc fixes | — | 1.00 |

The held-out act score of 0.90 is the honest blind number. Two misses ("sounds about right"; Roman
"shukriya") were then fixed, so the 1.00 after that is **not** a blind result. The dev-set 1.00 is also not
evidence of generalisation; the sets are small.

**Speech** (`ml/reports/speech_samples_eval.json`, qualitative — no reference transcripts exist, so no WER):
- English sample: correct in Detect mode.
- Real mixed English–Urdu sample: Detect → `hi` → withheld (now shown as a language card, not "No speech").
  Urdu selected, file input → English words kept in English, Urdu in Urdu script
  ("Right now I'm working on my laptop اور اپنے project کو test …").
  **Through the browser** (echo cancellation + Opus re-encoding), Urdu selected → Whisper returned the whole
  utterance in English letters/English words. Raw and final transcripts were identical, so this is Whisper
  small's behaviour, not ECHON post-processing.
- English selected on Urdu speech → Whisper translates it into English.

## 7. Test results

`pytest tests` → **167 passed**, 13 subtests passed (baseline before this work: 131). No tests were deleted or
weakened. New: `tests/test_dialogue.py`, `tests/test_text_evidence.py`, mixed-script recovery tests,
`SpeechStatusTests` in `tests/test_language_policy.py`.

Browser verification (test servers, Groq disabled): homepage mic and composer mic with injected real
recordings; mixed recording in Detect → language card → "It was Urdu or mixed" → transcript + reply placed
under the message; permission denied → inline guidance, recovers without reload; Roman Urdu agreement →
Neutral with Roman Urdu reply; Urdu script → right-to-left rendering; inline details and full analysis dialog;
light and dark themes; 375 px mobile (no horizontal overflow, drawer works). Only console error: a `/status`
request made before the test backend had finished loading.

## 8. Remaining limitations

- Dialogue acts and physical states are lexicon/rule-based: unseen phrasings, sarcasm and irony are missed.
- Roman Urdu and Roman Hindi are written identically; text cannot tell them apart.
- Whisper small confuses spoken Urdu with Hindi in Detect mode (roughly a third of Urdu clips in project data);
  ECHON now says so and asks, but cannot fix detection itself without a larger model.
- Mixed speech through a real browser microphone may come back fully in English even with Urdu selected.
- English selection on Urdu speech translates silently at the Whisper level; the UI warns about it.
- Without Groq, the local planner cannot answer real informational questions; it acknowledges and redirects.
  (Seen in testing: a mixed "testing my project" message got a generic task-planning reply.)
- Emotion scores remain uncalibrated relative scores; the "low signal" tag is a heuristic margin.
- Recordings are not stored, so language re-tries are possible only in the session that recorded them.
- Evaluation sets are small and partly author-written.

## 9. Final architecture

```
Browser (index.html, recorder.js, app.js)
  ├─ VoiceRecorder (shared) ──► POST /analyze  (file, history, spoken_language, client_source)
  └─ text composer ───────────► POST /chat     (message, history)

backend/main.py  ──►  backend/pipeline.py
   voice: audio quality → faster-whisper small (language policy, Hindi safeguards, mixed-script recovery)
          → speech_status ─┬─ not ok → no text analysis, no reply
                           └─ ok ↓
   text:  language_id (clause level) → roman_urdu transliteration (classifier input only)
          → dialogue.detect_dialogue_act(text, history)        [conversational function, physical state]
          → text_emotion.analyze_text(..., dialogue)           [six emotions, uncertain, evidence]
   audio: existing audio emotion model + vocal profile
   fusion (0.6 / 0.4, unchanged) → disagreement interpretation
   reply: responses.plan_response(... dialogue ...)  or  Groq (llm_responder, validated) when enabled
```
