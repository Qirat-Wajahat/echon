# ECHON: conversational quality and mixed English–Urdu rendering

> **Historical report.** It describes ECHON when it was written, and parts have changed since. For ECHON as it is now, see the [project overview](PROJECT_OVERVIEW.md), [models](MODELS_AND_AI.md) and the [multimodal upgrade](ECHON_multimodal_upgrade.md).

The work builds on commit `e6606d3`, branch `echon-multilingual-conversation`. The application changes are committed locally as `8f8c519` and add conversational intents, voice-transcript uncertainty handling, Groq prompt behavior, and mixed-script rendering. Speech recognition decoding, emotion models, audio/text fusion, and disagreement handling are otherwise unchanged; nothing was retrained. No paid service was added: Groq remains optional.

**Status checked 2026-12-14:** local application code is at `8f8c519`; the remote feature branch is at `e6606d3`, and `origin/main` is at `bd968a3`. The current commit is not pushed to `origin/main`. Azure's active revision is `echon-api--groq12132159`, healthy and receiving 100% of traffic. It uses `echon-api:latest`, whose digest `sha256:4dbcd4fc0b77131adeff1794cef4fed2932754d24dedfe0541b66c9d4c1453fb` matches the immutable ACR source tag `57720fa1746bea06f2f0b9fb101045ea0a6ac3e7`. The Azure backend image predates `8f8c519`; it does not contain the changes documented here. A live `GET /status` confirms Groq replies are enabled with `openai/gpt-oss-120b`. No Vercel deployment of the current frontend revision was verified. Earlier wording that called the production source `e6606d3` was incorrect.

## 1. What changed and why

### Problems found in the baseline

The baseline gave 285 passing tests. Replaying short conversations through `/chat` showed these problems:

| Message | Baseline reply | Problem |
|---|---|---|
| "nothing much, just chilling at home" | "Okay, I'm with you. What's on your mind?" | A counselling prompt instead of joining the chat |
| "I ordered biryani…" … "it's here finally!" | A generic line | The biryani was forgotten |
| "My chest hurts and I can't breathe properly" | "That sounds really heavy…" | No urgent-help advice |
| "I have a bit of a headache today" | "I'm sorry you're not feeling well." | No practical guidance |
| "tell me a joke" | A generic reply | Joke requests not recognised |
| "then I came back home" | Read as good news | Coming home is not news |
| Unclear voice transcript | Answered as if certain | Only Groq was told the transcript was unreliable; the planner was not |
| "یار, I can't believe it! واقعی" | The "!" was drawn on the wrong side of the English phrase | Opposite-direction runs were not isolated |

Two more problems were found during this work:
- "I ordered biryani, waiting for it" got "how was it?", as if it had already arrived.
- "I watched Inception" was only understood because the word list happened to cover it.

### Files

| File | Change |
|---|---|
| `ml/conversation_intent.py` | New intents. **medical_urgent:** chest pain, can't breathe, fainting, heavy bleeding, stroke or seizure signs, in English, Roman Urdu and Urdu script. Negations such as "no chest pain" are ignored. **joke:** in all three forms. **Coming home:** "I/we came back" is no longer good news; "my parents came back" still is. **has_good_event():** detects real good news. |
| `ml/small_talk.py` (new) | Recognises everyday activities. Films are recognised from the verb "watch/watched/watching", with no title list, and "my watch" or "watch out" are excluded. Tells waiting for something apart from its arrival, and remembers the awaited item from earlier turns. Recognises mild symptoms. Reply phrases cover all 5 reply styles (English, Urdu, Roman Urdu, and both code-switched styles). |
| `ml/responses.py` | Routes these cases to the new replies: casual chat, waiting, arrival, jokes, symptoms, urgent medical help, and "please repeat" for unclear speech. It runs only after the existing agreement, disagreement, own-plan, sad-thread and correction handling, so those keep priority. Enjoying something ("movie dekhi, maza aa gaya") gets a friendly comment, not "that's great news!". Real good news or stated happiness still gets shared joy. |
| `backend/pipeline.py` | New `transcript_is_uncertain()`. A voice transcript counts as unclear when speech confidence is below 0.5, or when at least half its segments are flagged uncertain. It is passed to the planner. Typed messages are never treated as unclear. |
| `ml/llm_responder.py` | **Prompt:** take part in casual chat, light humour when the user is relaxed, remember earlier turns without assuming what hasn't happened, the joke intent, and proportionate health advice: never diagnose, and send urgent symptoms to 1122. **Context:** `medical_urgent`, and the same unclear-speech rule as the pipeline. **Never sent to Groq:** `medical_urgent` and `clarify_transcript`, alongside crisis. **New `tidy_reply()`:** removes markdown emphasis and fixes run-on sentences such as "meat?I'm". |
| `frontend/js/bidi.js` (new) | Mixed-script renderer: one block per line, each with its own direction, and opposite-direction runs wrapped in `<bdi>`. |
| `frontend/js/app.js` | User and bot bubbles use the new renderer through `messageHtml()`. If the script is missing, it falls back to the old escaped text. |
| `frontend/css/style.css`, `frontend/index.html` | Line and `<bdi>` styles. Loads `bidi.js`; `style.css`, `bidi.js`, and `app.js` use `?v=5` cache-busting asset versions (config and recorder remain at `?v=4`). |
| `tests/test_conversation_quality.py` (new) | 34 tests: 33 Python tests plus one that runs the Node renderer tests through pytest. |
| `tests/frontend/bidi.test.js` (new) | 10 Node tests for the renderer. |

## 2. Mixed English–Urdu rendering

**Approach.** The text is never changed, reversed or reordered; joining the segments always gives back the original. `EchonBidi.toHtml()` works line by line:
- Each line takes its direction from its first letter: Urdu-first lines are right-to-left, English-first lines left-to-right.
- A run of the other script is wrapped in `<bdi dir="…">` (`unicode-bidi: isolate`).
- Punctuation after a run stays with it mid-line, but belongs to the line at the end of the line.
- Numbers right next to English words in an Urdu line stay with them ("iPhone 15", "numbers 2026").
- The Arabic comma and digits count as neutral, as in the Unicode bidi algorithm.
- Every segment is HTML-escaped.

**Browser check.** A 7-message test chat was manually checked in the in-app browser at desktop size and 375 × 812 mobile. Word positions were measured on screen and every line matched its logical order. This is a manual observation, not an automated assertion in the pytest or Node suites; it was not repeated during this documentation audit. Before and after:

| Text | Old renderer | New renderer |
|---|---|---|
| `یار, I can't believe it! واقعی بہت اچھا ہوا۔` | "!" drawn before "I" | `I can't believe it!` intact |
| `کیا تم نے laptop?` | — | "?" at the end of the right-to-left line (far left) |
| `Right now میں اپنے room میں بیٹھا ہوں۔` | — | Left-to-right line with two isolated Urdu runs |
| Multi-line message with a blank line | — | Each line has its own direction; the blank line is kept |

On mobile, wrapped Urdu lines continue right-aligned, and English runs keep their order across the wrap.

**Tests.** `node --test tests/frontend/bidi.test.js` passes 10/10. The cases covered:
- English→Urdu and Urdu→English switches
- several switches in one line
- Urdu punctuation together with "?"
- numbers
- multiple lines and paragraphs
- HTML escaping
- the text is never changed

## 3. Example conversations

Groq was off for the planner runs. The Groq runs used the local `.env` key, which the backend loads itself; the key was never read or printed.

```
U: nothing much, just chilling at home
   planner: Honestly, a slow, lazy day sounds pretty great.
   Groq:    Sounds cozy! Got any favorite show or music on while you relax?
U: I watched Inception last night
   planner: Ooh, nice pick! A good film can make the whole evening.
   Groq:    Inception always messes with the mind—in a good way! What part stuck with you the most?
U: haha yeah the ending totally confused me
   planner: Haha, some films really mess with your head. Would you watch it again?

U: I ordered biryani, waiting for it to arrive
   planner: Ooh, biryani! Hope it gets there soon, the waiting is the hardest part.
   Groq:    Hope it arrives quickly—nothing beats that first bite of hot biryani!
U: can you talk to me till it comes?
   planner: Of course! We can just talk, you don't have to explain anything. How has your day been so far?
U: it's here finally!
   planner: Finally! Enjoy your biryani.

U: I have a bit of a headache today
   planner: Ugh, headaches are no fun. Some water, a break from screens and a little rest often help.
            If it's very bad or keeps coming back, it's worth seeing a doctor.
U: mujhe kal se bukhar hai
   planner: Bukhar ka sun kar afsos hua. Aaram karein aur paani zyada piyen. Agar bukhar bohat tez ho
            ya do teen din se zyada rahe to doctor ko dikhayein.
U: My chest hurts and I can't breathe properly
   fixed (never sent to Groq): That could be serious, so please get medical help right now: call
            emergency services (1122 in Pakistan) or ask someone to take you to the nearest emergency
            department. Is anyone with you?

U: tell me a joke
   planner: Okay, here's one: why did the scarecrow win an award? Because he was outstanding in his field.

U: I'm sad my friend left
U: no no, he just went to another city for a week, I'm fine
   Groq:    Got it—just a short-term goodbye then. Hope he has a great week and you both catch up soon!

U: آج موسم بہت اچھا ہے
   planner: اچھا موسم تو پورے دن کا موڈ بدل دیتا ہے۔
U: ہاں، میں چائے پی رہا ہوں
   planner: چائے کے ساتھ تو ہر بات اچھی لگتی ہے۔

Unclear voice transcript ("I went to the bank and the", confidence < 0.5)
   fixed:   Sorry, I didn't catch that clearly. Could you say it again, or type it?
```

## 4. Groq in production

Checked on 2026-12-14 against `https://echon-api.blackglacier-91d12d8a.uaenorth.azurecontainerapps.io`. The active backend image is built from source tag `57720fa1746bea06f2f0b9fb101045ea0a6ac3e7`, not from the current local application commit `8f8c519`.

**Configuration** (from `az containerapp show`; no secret values were read):
- Revision `echon-api--groq12132159`: Running, Healthy, 100% of traffic.
- `ECHON_LLM_ENABLED` is set.
- `GROQ_API_KEY` comes from secret `groq-api-key`, with no plain value.
- `/status` reports `llm_replies: true` and model `openai/gpt-oss-120b`.

**Previously executed live `/chat` requests recorded for this report** (no new `/chat` request was sent during this documentation audit):

| Request | path | provider_outcome | validation | fallback_reason | Groq ms | Total ms |
|---|---|---|---|---|---|---|
| Casual (weird movie) | llm | success | passed | none | 438 | 569 |
| Biryani arrival with history | llm | success | passed | none | 891 | 1234 |
| Roman Urdu "boring din" | llm | success | passed | none | 783 | 1262 |
| Hindi (unsupported) | planner | not_attempted | — | never_sent_unsupported_language | — | 696 |

The `path` field tells the two apart:
- `llm` with `provider_outcome: success` means Groq wrote the reply.
- `planner` with a `fallback_reason` means the reply was local. Possible reasons include `groq_disabled`, `groq_rate_limited`, `groq_reply_failed_validation` and `never_sent_<strategy>`.

### Backup Groq models

Groq lists its free-tier limits model by model. For example, `openai/gpt-oss-120b` and `openai/gpt-oss-20b` each show 10 requests a minute and 100 a day; your account's limits page shows the exact values. The optional setting `ECHON_LLM_FALLBACK_MODELS` names backup models, comma-separated. It is off by default.

When a model answers 429:
- Only that model is paused, for Groq's `retry-after` period, and the same message is sent to the next model straight away.
- While the main model is paused, each turn goes directly to the backup.
- When every model is paused, ECHON uses the local planner reply, as before.

Other failures (bad key, timeouts, a reply in the wrong script) never switch models. Backup replies go through the same checks, and safety and "please repeat" replies are still never sent to Groq.

`response_generation.model` reports the model that wrote the reply, or `null` for a local reply. A backup model there means the main one was rate-limited.

`reasoning_effort` is sent only to `openai/gpt-oss-*` models, because other models reject it.

**First live use (2026-12-14).** Right after the rollout, the main model hit its Groq limit after two replies, and `openai/gpt-oss-20b` answered the next ones with `path: llm` and `model: openai/gpt-oss-20b`. One of those backup replies was a good Roman Urdu sentence followed by junk lines ("Sure! 8? Weird? …??..??"). It passed, because the checks only looked at the script.

Replies from any model are now rejected when they contain:
- a run of 5 or more punctuation marks,
- more than 4 non-empty lines, or
- fewer than 60% letters.

A rejected reply falls back to the local reply (`fallback_reason: groq_reply_failed_validation`).

To turn it on in Azure, add the environment variable `ECHON_LLM_FALLBACK_MODELS=openai/gpt-oss-20b` to the container app; no new secret is needed. Locally, add the same line to `.env`.

## 5. Tests

| | Baseline (`e6606d3`) | Now |
|---|---|---|
| Full suite (`pytest tests`) | 285 passed, 0 failed | **330 passed, 0 failed** in the current local checkout |
| Subtests | 35 | 71 in the current local checkout |
| Node renderer tests | — | 10 / 10 |

The current full-suite verification was run locally with `venv\Scripts\python.exe -m pytest tests -q`; it reported 330 passed, 5 dependency deprecation warnings, and 82 subtests passed (319 before the backup-model tests were added). The baseline count is the result recorded for the earlier `e6606d3` snapshot. Neither result is a browser-layout test or a production `/chat` check.

All 285 original tests pass unchanged; none were removed or weakened. While wiring the planner, 6 of them failed: agreement, disagreement, own-plan, contradicted-emotion and acknowledgment turns were being caught by casual chat. That was fixed by moving the casual-chat step later in the planner, not by editing the tests.

**New tests cover:**
- watching films without a title list; "my watch" and "watch out" excluded
- waiting versus arrival, with the item remembered across turns
- urgent versus mild versus negated symptoms
- jokes
- coming home not counted as good news
- unclear transcripts: thresholds, typed text, empty text, the same rule for Groq, the user's language, and safety taking priority
- casual chat through `/chat` with no counselling prompts
- context kept until the food arrives
- corrections still accepted
- no repeated replies
- sad messages still get support
- Urdu replies
- prompt contents
- the never-sent-to-Groq list
- reply tidying
- the bidi renderer

## 6. Limitations

- **Deployment status.** Azure's active image source tag predates `8f8c519`; `/status` was checked, but no new live `/chat` was sent during this audit. The current local commit is not in `origin/main`, and no Vercel deployment of this revision was verified.
- **Activity and symptom detection uses keyword patterns, not a model.** Unusual phrasing falls back to the existing general replies. Groq, when enabled, covers most of that gap.
- **Groq can still drift on details.** In one run it suggested "a gentle pain reliever" and left out the "see a doctor if it persists" line the prompt asks for. In another it asked two questions in one reply. Replies are checked for language and script but not for content.
- **The 0.5 confidence threshold is the one Groq already used; it was not re-tuned.** No real noisy recordings were run through the uncertainty check. It was tested with constructed transcription data.
- **The renderer handles Latin and Arabic-script text.** Other scripts are left to the browser's default bidi behaviour. Only Chromium was used to check the rendering.
- **Unchanged older wording.** "I feel really lonely tonight" still gets the older "Would you like to tell me more about what happened?", which assumes something happened. It was left as it was because it is not part of this change.
