# ECHON — Multilingual Understanding, Disagreement Awareness, and Conversational Replies

> **Historical report.** It describes ECHON when it was written, and parts have changed since. For ECHON as it is now, see the [project overview](PROJECT_OVERVIEW.md), [models](MODELS_AND_AI.md) and the [multimodal upgrade](ECHON_multimodal_upgrade.md).

Implementation report, 2026-11-12. Builds on `docs/ECHON_investigation_report.md`.
This is a historical implementation snapshot. Current language support
(see `docs/ECHON_language_policy.md`): English, Urdu script, Roman Urdu, and
English–Urdu code-switching in either script. Hindi is not supported: a
Whisper `hi` detection is marked uncertain (no automatic Urdu fallback) and
Devanagari output is withheld.
Every number below comes from a script that was run; raw outputs are in `ml/reports/`.

## 1. Original architecture

```
browser mic ──> POST /analyze (backend/main.py)
                 └─ pipeline.analyze()
                     ├─ audio quality ─> 33 acoustic features per 3 s window ─> Random Forest  (audio emotion)
                     ├─ Whisper ─> transcript ─> language label ─> mmBERT GoEmotions model    (text emotion)
                     ├─ ml/fusion.py: 0.6·audio·reliability + 0.4·text, conflict_type
                     └─ ml/responses.py: phrase-bank reply
typed text ──> POST /chat ─> same text branch (no audio)
```

## 2. Capabilities found during inspection

- Language at the time of this snapshot: one label per message (english / urdu / roman_urdu / code_switched / hindi).
- Text emotion: whole-message classification, model-card Ekman mapping, tuned thresholds.
- Fusion (`ml/fusion.py`): reliability-weighted average; `conflict_type` =
  `voice_text_disagreement` whenever the top labels differ; `conflict_strength` =
  Jensen–Shannon divergence × the weaker confidence; `audio_unreliable` when audio
  reliability is 0. Modality labels and confidences are returned by the pipeline,
  not by fusion itself.
- Responses: a Helping-Skills-based planner with phrase banks in four language styles.
  No LLM integration.
- Per-window audio predictions exist inside the audio branch but are averaged and not
  exposed.

## 3. Problems found in multilingual processing

| Problem | Type | Evidence |
|---|---|---|
| One label for a whole message; sentence-level switching invisible | language ID | Your example had no per-sentence information |
| Spelling variants missing ("lakin", "k", "InshaAllah") | language ID | Lexicon check |
| Urdu speech decoded as Hindi (fixed in the previous round) | **transcription** | 34% of Urdu clips → Hindi before the fix, 1.4% after |
| Roman Urdu text never seen by the model | text model | Roman Urdu macro-F1 0.24 → 0.43 after transliteration (previous round) |

Transliteration is used **only as classifier input**. The user's text is never
changed, shown back, or translated.

## 4. Problems found in text emotion classification

Measured on a new contextual set (48 realistic messages across 4 language styles,
written before any change was run; `ml/data/eval/text_context_eval.csv`):

- **Hope and acceptance counted as happiness.** The mapping put `approval` ("I'm okay")
  and `optimism` ("InshaAllah kal sab theek hoga"), plus `caring` and `desire`, under
  happy. 12/48 messages were wrongly called happy, and hope-vs-happiness cases were
  right only 25% of the time.
- **Whole-message classification masks clauses.** "Today was just really exhausting"
  scores disappointment at 2.0× the model threshold on its own, but in the full message
  approval wins.
- **Contrast is ignored.** In "Hopefully…, but right now I feel drained" the clause
  after "but" carries the stance.
- **Not fixed (model limits):** sarcasm ("Great, another rejection" → admiration) and
  some negation ("I don't hate my job" → disapproval → angry).

## 5. Existing fusion and disagreement behaviour

Fusion detected *any* label difference, regardless of valence or confidence. On
3,000 paired UrduSER clips (speaker-held-out audio, reference transcripts), that rule
flags **81.5%** of clips, and the voice label is correct in only **27.9%** of those.
The response layer received only the binary `conflict_type`.

## 6. Changes to disagreement interpretation

New `ml/disagreement.py` interprets fusion's output. It does not recompute fusion.

- **Meaningful only when positive/negative direction differs:** positive words + negative voice,
  neutral words + negative voice ("I'm fine"), negative words + upbeat voice,
  negative words + calm voice (soft note only). Sad vs angry, or happy words said calmly,
  are not contradictions.
- **Reliability gates** (configurable in `DISAGREEMENT_CONFIG`, chosen from measurements):
  audio top probability ≥ 0.40 (speaker-independent: 70–74% accurate at that level vs
  30–48% overall), no audio quality flags, and text strength ≥ 1.0 (the text model's own
  tuned threshold).
- **Clarification memory:** after ECHON raises a difference, the next two turns never
  raise it again, and the turn right after accepts the user's answer
  (`acknowledge_clarification`).
- Output per message: `disagreement_detected`, `meaningful`, `disagreement_type`, both
  emotions, `text_strength`, `audio_confidence`, quality flags, `reliability`,
  `reliability_reasons`, `should_mention`, `suppressed_reason`, `response_strategy`,
  `response_instruction`, `thresholds`.
- When audio is unreliable, the reply follows the words, even when the fused emotion was
  voice-driven.

## 7. How emotional information reaches the conversation layer

`pipeline.build_reply()` (used by both `/analyze` and `/chat`):
text analysis + fusion → `interpret_disagreement` → planner (`ml/responses.py`) picks a
strategy and writes a fallback reply → `ml/llm_responder.py` builds the structured
context (message, history, language and segments, text emotion/strength/signals, audio
emotion/reliability/quality flags, fused emotion, disagreement interpretation, strategy,
intent) → the LLM phrases the reply → validation → fallback to the planner reply on any
problem. The API adds `response_source`, `text_analysis`, and `disagreement`; all
existing fields are unchanged.

LLM details (updated 2026-11-15: the paid Claude integration was replaced by Groq's free
tier, the only external provider): opt-in (`ECHON_LLM_ENABLED=1` plus `GROQ_API_KEY`),
model `openai/gpt-oss-120b` at `low` reasoning effort, called over Groq's OpenAI-style
chat endpoint with `httpx` (no extra SDK). Instructions and the analysis go in the single
leading system message and the user's words only in user turns, so transcript text cannot
pose as instructions. On HTTP 429 ECHON pauses Groq for the `retry-after` period instead of
retrying. Crisis and empty-input replies never go to the LLM. Replies are validated for
script, length and emptiness. Enabling it sends transcripts and recent history to Groq.

## 8. How multilingual replies are produced

`identify_language()` sets `response_language` to `english`, `urdu`,
`roman_urdu`, `code_switched` (English + Urdu script), `code_switched_roman`
(English + Roman Urdu), `unsupported` (Devanagari), or `uncertain`
(unconfirmed speech language). The planner and Groq follow only the supported
styles. Unsupported and uncertain input gets a local reply and is never sent to
Groq; the Groq validator rejects Devanagari and enforces the requested script.

## 9. Files created or modified

Created: `ml/language_id.py`, `ml/disagreement.py`, `ml/llm_responder.py`,
`ml/data/eval/text_context_eval.csv`, `ml/scripts/eval_text_context.py`,
`ml/scripts/eval_disagreement.py`, `ml/scripts/run_integration_check.py`,
`tests/test_disagreement.py`, `tests/test_llm_responder.py`, this report.

Modified: `ml/text_emotion.py` (contextual `analyze_text`, appraisal labels, language
re-export), `ml/roman_urdu.py` (Roman Urdu lexicon and classifier-input transliteration), `ml/responses.py`
(interpretation-driven planner, phrases in 3 supported language styles), `backend/pipeline.py`
(text branch and reply only), `backend/main.py` (history `text`/`strategy`, `/chat`
history), `frontend/js/app.js` (sends text and strategy in history),
`ml/scripts/eval_text_emotion.py` (uses `EKMAN_MAPPING` for its legacy rules),
`tests/test_api_security.py`, `tests/test_context_responses.py`,
`tests/test_language_id.py`.

`ml/audio_features.py`: the sample-rate fix was reverted at the start of this task, then
re-applied at your request (see the update at the end of §14), along with its regression
test `tests/test_audio_features.py`.

LLM dependencies: none beyond `httpx` (already installed). The `anthropic` SDK installed
in an earlier round was removed when Groq replaced Claude.

## 10. Key implementation decisions

- **Reuse fusion; interpret, don't recompute.** Disagreement logic sits on fusion's
  output.
- **Precision over recall for personal remarks.** Mentioning a wrong voice reading is
  worse than missing a real one, given the audio model's measured accuracy.
- **Hope ≠ happiness.** Appraisal labels become signals plus half-weight neutral; the
  constants were fixed before evaluation, not tuned to it.
- **Clause-level analysis** uses the model's own threshold as the bar for a clause to
  count.
- **No model replacement.** The text model is good on English and Urdu script; its
  failures are mapping, aggregation and Roman Urdu coverage, which are addressed here.
  Fine-tuning on native Roman Urdu data remains the next step.
- **LLM opt-in with deterministic fallback**, for privacy and to keep the system working
  offline.

## 11. Tests and results (all executed)

- `pytest tests`: **77 passed**. This covers language ID (including phrase level), all 11
  disagreement scenarios you listed, also run in Urdu script and mixed text, response
  planning, the LLM layer with a fake client (request shape, operator note, validation,
  error/refusal fallback, crisis bypass, off by default), and API history validation.
- `ml/scripts/run_integration_check.py`: the real models end to end on 3 recordings and
  3 typed multi-turn conversations (English, Urdu script, mixed). Output is in
  `ml/reports/integration_check.json`.
- `node --check frontend/js/app.js`: OK.
- **Not tested: real LLM replies.** No Groq key is configured here. Groq is tested offline
  with a mocked chat endpoint (`tests/test_llm_responder.py`,
  `ml/scripts/test_llm_conversations.py --mode offline`); only the fallback path ran end to
  end against the real pipeline.

## 12. Before / after (measured)

Contextual text set, 48 messages (`text_context_eval_{before,after}.json`):

| | Before | After |
|---|---|---|
| Acceptable emotion | 62.5% | **77.1%** |
| Wrongly "happy" | 12 | **3** |
| Hope vs happiness | 25% | 88% |
| Mixed signals | 50% | 75% |
| Negation | 67% | 67% |
| Positive words, negative meaning | 62% | 62% |
| Language ID | 95.8% | 95.8% |

By language (acceptable emotion): English 58→83%, Urdu script 67→75%, Roman Urdu
61→69%, mixed 64→82%.

Earlier author sets show no regression: dev Roman Urdu 0.68, English 0.73, Urdu 0.74,
code-switched 0.80 macro-F1; held-out Roman Urdu 0.43, code-switched 0.62.

Disagreement on 3,000 paired UrduSER clips (`disagreement_eval.json`, clean audio
assumed):

| | Any label difference (before) | Interpretation layer (after) |
|---|---|---|
| Raised | 81.5% | 7.5% |
| Voice label correct when raised | 27.9% | 71.9% |
| Voice valence correct when raised | 58.8% | 91.1% |
| Warranted differences caught | 85.7% | 11.2% |

These are better *decisions*, not a more accurate emotion model: the audio and text
models' own accuracy is unchanged.

## 13. Remaining limitations and known failure cases

- Sarcasm and some negation still fail ("Great, another rejection" → happy; "I don't
  hate my job" → angry).
- Bare "Acha"/"اچھا" reads as admiration → happy.
- Code-switching with a single Urdu word inside an English sentence can be labelled
  English ("…exams ache ho gaye and I'm so relieved").
- The disagreement layer catches only 11% of real voice/text differences, because the
  audio model is rarely confident; it is cautious by design.
- Per-window audio agreement is not used: it is computed inside the protected audio
  branch and not exposed.
- The planner fallback picks topics by keyword ("I will work on it" → work worries) and
  ignores the hope signal. The LLM receives both but was not evaluated.
- Fusion weights (0.6/0.4) are unchanged; with low audio confidence the fused label can
  be voice-driven. Replies avoid this; the displayed fused tag does not.
- Disagreement evaluation is on acted speech with clean-audio assumption; real
  conversational data is still needed.

## 14. Audio model protection — confirmation

- `ml/models/*.pkl` (models and scalers): SHA-256 unchanged and identical to the last
  commit.
- `ml/audio_features.py`, `ml/scripts/train_model*.py`,
  `ml/scripts/extract_features*.py`: SHA-256 unchanged since the start of this task.
- The audio branch of `pipeline.analyze()` (quality → features → scaler → model →
  averaging) is byte-identical (SHA-256 `8985593c…` before and after).
- **Disclosure:** in the previous round I changed `ml/audio_features.py` to resample
  browser audio to the training rate (22,050 Hz). That change measurably mattered: the
  sample-rate mismatch changed 54% of held-out predictions. I reverted it at the start
  of this task to honour the new constraint.

### Update after the report: sample-rate fix re-applied (approved by you)

At your request (2026-11-12) the fix is back in `ml/audio_features.py`. Quality checks
and windowed inference now load audio at `TRAINING_SAMPLE_RATE = 22050`, the rate the
training features used. This is the **only** audio change:

- Model and scaler `.pkl` files: unchanged, identical to the last commit.
- Training and feature-extraction scripts: unchanged. Training already used 22,050 Hz,
  so retraining is not needed and training features are unaffected.
- The audio branch of `pipeline.analyze()` is unchanged; only the rate at which
  `ml/audio_features.py` reads the file differs.
- Regression test `tests/test_audio_features.py`: the same audio at 48 kHz and
  22.05 kHz must give features within 10%. Under the old native-rate path they
  differ by up to 583%. 78 tests pass.

The §14 confirmation above therefore no longer holds for `ml/audio_features.py`. It
still holds for the model files, scaler, training scripts, and prediction code.
