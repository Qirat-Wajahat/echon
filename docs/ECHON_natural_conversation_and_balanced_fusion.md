# ECHON: natural conversation, backup-model script handling and balanced emotion fusion

> **Historical report.** It describes ECHON when it was written, and parts have changed since. For ECHON as it is now, see the [project overview](PROJECT_OVERVIEW.md), [models](MODELS_AND_AI.md) and the [multimodal upgrade](ECHON_multimodal_upgrade.md).

Date: 2026-12-15. Branch: `echon-multilingual-conversation`.

## What was reported

1. Replies felt like a predefined template: not friendly, not humorous, and apparently without the
   context of the earlier conversation.
2. The backup Groq model handled mixed Urdu script and English worse than the primary model.
3. The final (fused) emotion seemed to follow the text emotion model even when the voice model was
   right: fusion looked biased towards text.

## What was found

### Why replies felt templated

Replaying real conversations through the pipeline showed three causes:

- **The fixed local replies.** When no Groq model can answer, ECHON uses its rule-based planner, whose
  replies are fixed phrases ("Okay, I'm with you. What's on your mind?", "That doesn't sound easy. How is
  it sitting with you?"). This happened often:
  - On this account every model allows only 100 requests a day (verified from Groq's
    `x-ratelimit-*` headers).
  - The primary was at 0 remaining.
  - The Qwen model already had 80 of its 100 requests used by something outside ECHON that shares
    the account.
  - Tokens per minute (8,000 per model) were also hit when messages came quickly.
- **A rejected reply went straight to the local template.** A reply that failed ECHON's script check
  (e.g. English or Roman Urdu for an Urdu-script message) was never offered to the next model.
- **The prompt read like an analysis brief.** It described rules and emotion fields but not a personality.
  It also never said how to use the earlier turns without announcing it, and the model saw only the
  last 6 turns.

### Why the backup model was worse at mixed script

`openai/gpt-oss-20b` understands mixed messages, but often *writes* Urdu words in English letters:
- "nerves اور relief ka perfect mix ہوتا ہے"
- "Pizza ka treat! کونسے style ka order kar رہی ہو"

The second reply passed the old check, which only required both scripts to appear. Asked the same
question, `qwen/qwen3.8-27b` answered in English or Roman Urdu. Neither backup could repair a reply in a
separate "rewrite this in Urdu script" request: the 20B returned the text unchanged and Qwen translated
it to English.

### Why fusion followed text

Fusion averaged 60% voice and 40% text, but the two models score on very different scales.

| On the 3,000 paired UrduSER clips | Voice model | Text model |
|---|---|---|
| Average top score | 0.30 | 0.66 |
| Most common top label | angry (22%) | neutral (70%) |

Because of this, a plain average let the sharper text reading override the voice. When the two
disagreed, the result followed text 80% of the time and voice 17%, despite the higher voice weight.

## What changed

### Conversation (`ml/llm_responder.py`, `backend/main.py`, `frontend/js/app.js`)

- **New prompt.** ECHON is a warm, quick-witted friend who:
  - reacts with opinions and light, situational humour (never when the user is hurt, scared,
    grieving or unwell);
  - refers back to earlier turns the way a friend would, without saying it remembers ("Never
    announce that you remember or have context");
  - answers choices directly;
  - reads misheard voice transcripts for their likely meaning.

  All earlier rules are kept unchanged: no invented events, corrections respected, emotion caution,
  health and self-harm guidance, no Hindi or Devanagari. The planner's strategy is now described as a
  hint, not a script.
- **Every reply language has an example** of the expected tone and script, and the reply language is
  repeated as a short final instruction after the user's message. With this, the 20B model wrote
  proper Urdu-script mixes in 3 of 3 turns where it had previously slipped into Roman Urdu.
- **Stricter script check for mixed replies.** A `code_switched` reply is rejected if it contains Urdu
  words in English letters (`ROMAN_URDU_LEAK_WORDS`: ka, hai, kar, …, none of them English words).
- **A rejected reply moves on to the next model** instead of the local template. Network and HTTP errors
  still fall back to the local reply, as before. The diagnostics panel names the reason ("…'s reply
  failed ECHON's checks").
- **More context.** The model now sees the last 12 turns (was 6); the browser sends and the backend
  keeps 16 (was 10); the history size cap is 64 KB (was 40 KB).
- **A third model.** `qwen/qwen3.8-27b` is supported (its thinking is hidden from the reply) and is
  added to production as the last backup: `ECHON_LLM_FALLBACK_MODELS=openai/gpt-oss-20b,qwen/qwen3.8-27b`.
  It adds request and token capacity for English and Roman Urdu chats; for Urdu-script messages the
  script check usually rejects its reply.

### Fusion (`ml/fusion.py`)

When both voice and text are present:

1. Each model's scores are first put on a comparable confidence scale with a temperature
   (`p ** (1/T)`, renormalised): voice T = 0.6 (sharpened), text T = 2.0 (softened). A temperature
   never changes a model's own ranking.
2. The existing reliability-adjusted 60/40 weights are then applied.
3. The result is one of the two models' own top readings. It is never a third label that was merely
   second in both. For example, a calm voice saying critical words can no longer come out as "happy".

Typed messages (text only) and voice with unusable audio keep their own scores unchanged. The
diagnostics include the balanced scores, the temperatures and the candidate labels.

Measured with `ml/scripts/eval_fusion_paired.py` (3,000 UrduSER clips with speaker-held-out voice
models; report in `ml/reports/fusion_paired_eval.json`):

| | Previous (plain average) | Now (balanced) |
|---|---|---|
| When voice and text disagree, result follows text | 79.6% | 51.7% |
| When voice and text disagree, result follows voice | 16.5% | 48.3% |
| Accuracy | 0.300 | 0.329 |
| Macro-F1 | 0.238 | 0.283 |

UrduSER labels describe how each line was *acted*, so the dataset rewards the voice. The balance
point (about half and half) was chosen for neutrality, not to maximise this accuracy.

Sample recordings in `ml/samples`:
- **Agreeing recordings** (`happy_voice.wav` → happy; `urduNeutral_voice.wav` → neutral) are
  unchanged.
- **`roman_urdu.wav`** (a calm voice reviewing someone's work: "this topic is not strong enough") was
  "angry" from the words alone. It is now "neutral", following the voice.

### The text emotion model

Its held-out accuracy is 55% (63% mixed script, 47% Roman Urdu; `ml/reports/model_inventory_text_heldout.json`).
Improving it would need retraining, which is outside this change. The fusion fix makes sure its
readings no longer dominate the voice.

## Conversations after the change (real Groq replies, backup model)

**English, humour and memory**

> **User:** My cat just knocked my coffee onto my laptop
>
> **ECHON:** Sounds like a furry coffee‑conspiracy! Maybe give your laptop a tiny nap‑break and your cat
> a snack instead?
>
> **User:** the laptop survived but my dignity did not
>
> **ECHON:** Nice, at least the laptop's fine—dignity can be a bit more… recyclable, right? …
>
> **User:** anyway should I get a lid for my mug or a new cat
>
> **ECHON:** Go for a mug lid—… you'll keep your coffee (and dignity) safe. …

Before the change, the last two replies were "A good cup of tea makes everything better." and "That
doesn't sound easy. How is it sitting with you?"

**Mixed script**

> **User:** اب میں treat کے لیے pizza order کر رہی ہوں
>
> **ECHON:** Sounds delicious! 🍕 کوئی special topping چن لی ہے یا classic pepperoni؟

Before the change: a rejected Roman Urdu reply, then the local "واہ، delicious لگ رہا ہے!".

## Tests

- 364 Python tests pass (346 before this change), plus 10 frontend bidi tests.
- New file: `tests/test_balanced_fusion_and_replies.py` (15 tests).
- Five existing tests encoded behaviour this change deliberately replaces. They were updated with
  equally strict assertions:
  - a rejected reply now moves on to the next model (two tests);
  - the reply-language reminder now follows the user's message (two tests);
  - the "too large" history case now uses the new size cap plus one byte (one test).

## Limits that remain

- Every model on this Groq account allows 100 requests a day, and something outside ECHON uses the same
  account. When all three are exhausted the fixed local replies return. The badge then shows "Local".
- The 20B model is wordier than the 120B, and its humour is gentler.
- Voice-model probabilities in production are flatter than in the evaluation, because they are
  averaged over 3-second windows. The temperatures were set on the evaluation data.
