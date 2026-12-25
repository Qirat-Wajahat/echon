# ECHON language policy and Hindi exclusion audit

Date: 2026-11-28, updated 2026-12-26. Supersedes the language notes in the earlier
investigation, implementation, and diagnostic reports.

## 1. Policy

Supported:

| Input | Label (`language`) | Reply style (`response_language`) |
|---|---|---|
| English | `english` | `english` |
| Urdu in Urdu script | `urdu` | `urdu` |
| Urdu written in English letters (Roman Urdu) | `roman_urdu` | `roman_urdu` |
| English + Urdu script | `code_switched` | `code_switched` |
| English + Roman Urdu | `code_switched` | `code_switched_roman` |

Not supported:

| Input | Label | What happens |
|---|---|---|
| Devanagari text or transcript (Hindi script) | `unsupported` | Transcript withheld; no text-emotion classifier; no Groq; fixed local reply listing the supported languages |
| Speech whose language Whisper does not confirm as `en`/`ur` (including `hi`) | `uncertain` | Same as above, with a reply asking the user to retry, choose a spoken language, or type |

Hindi is never converted, transliterated, translated, or relabelled as Urdu.
An uncertain detection is never resolved to Urdu.

## 2. Speech recognition (`backend/pipeline.py`)

1. **Detect mode (default).** One automatic Whisper decode. The result is
   accepted only when Whisper's detected language is `en` or `ur` and the
   combined probability of `en` + `ur` is at least 0.5
   (`assess_speech_language`). Otherwise the language is `uncertain`,
   the transcript is withheld, and `transcription_decode_strategy` is
   `automatic_language_uncertain`. There is no automatic Urdu re-decode.
   When Whisper hears Urdu, the Urdu-trained Whisper writes the words.
2. **User-selected language.** The UI offers Detect / English / Urdu /
   Urdu + English (`spoken_language`: `en`, `ur` or `mixed`). This is the only
   way a decode language is forced, and it is the user's declaration, not a
   guess. `hi` is not an accepted value.
   - `ur` uses the Urdu-trained Whisper (25.3% of words wrong on 120 UrduSER
     clips, against 48.0% for plain Whisper small).
   - `en` and `mixed` use Groq's larger Whisper when it is turned on, otherwise
     Whisper small. `mixed` adds a hint that keeps English words in English letters.
   - With `mixed`, ECHON first checks whether the whole recording is English
     (`ml/spoken_english.py`). If it is, it is written down as English
     (`user_selected_mixed_all_english`) and answered in English. On 196 clips it
     recognised all 88 English ones and took none of the 48 mixed and 36 Urdu
     ones for English. A mostly English sentence with a few Urdu words can count
     as English (4 of 24); those Urdu words may then be left out.
3. **Devanagari guard.** In every mode, a transcript containing Devanagari is
   labelled `unsupported` and withheld (`*_devanagari_rejected`).
4. Withheld input clears `transcript`, `whisper_raw_transcript`,
   `whisper_selected_transcript`, and `whisper_segments` in the API response,
   so Devanagari is never returned or displayed. `whisper_raw_detected_language`
   (for example `hi`) and `transcription_language_status` remain as diagnostics.
5. The audio-emotion branch is acoustic and language-independent, so it still
   runs; the reply for withheld input is the fixed local reply.

### Speech-language uncertainty versus transcript uncertainty

Language uncertainty and recognition uncertainty are separate checks. The
language policy above decides whether the transcript may be used at all. For a
non-empty, accepted **voice** transcript, `backend/pipeline.py::transcript_is_uncertain()`
also asks whether its words may have been misheard:

- The transcription-confidence estimate is the mean of `1 - no_speech_prob`
  over Whisper segments that provide that value. A value below `0.5` marks the
  transcript as unclear.
- A segment is flagged when `avg_logprob < -1.0` or `no_speech_prob > 0.6`.
  The transcript is unclear when at least half its segments are flagged.
- The local planner then asks the user to repeat the message or type it,
  rather than answering from potentially misheard words. This check is not
  applied to typed `/chat` input.
- Fixed safety and urgent-medical routes take priority over transcript
  clarification. `medical_urgent` is a limited keyword/pattern route; its
  fixed guidance references 1122 in Pakistan or local emergency services
  elsewhere, and is not diagnosis or comprehensive triage.

These confidence and segment rules are heuristics, not calibrated estimates of
word accuracy. They were tested with constructed transcription-stage data;
the current threshold has not been tuned or validated on a representative set
of real noisy recordings. See the [conversation-quality and bidi report](ECHON_conversation_quality_and_bidi_report.md)
for the implementation and test details.

### Trade-off (measured, not new)

`ml/reports/whisper_language_eval.json` (Whisper small, 70 real UrduSER Urdu
clips, 10 speakers) shows the first-pass detector chose `hi` for 24/70 clips
(34%) and another unsupported language for 4/70 (6%); all 24 English RAVDESS
clips were detected as `en`. Under this policy those ~40% of Urdu clips are
reported as `uncertain` in Detect mode instead of being silently forced to
Urdu. The same report's forced-Urdu decode (mean CER 0.27) approximates the
user-selected Urdu path at the time. The Urdu-trained model added in December
2026 improves the words, not the detection, so Urdu speakers should still
select Urdu.

## 3. Text processing

- `ml/language_id.py` labels clauses and messages. Devanagari anywhere makes
  the message `unsupported`. Only Whisper hints `en`/`ur` are used; `hi` is
  ignored (it gives the same label as no hint).
- `ml/roman_urdu.py` holds the Roman Urdu lexicon. The token `hi` in its
  `AMBIGUOUS` set is the Urdu emphatic particle ("phone hi band kar diya"),
  not a Hindi language code.
- `ml/text_emotion.py` transliterates known Roman Urdu words to Urdu script
  only for the classifier's input; segments and transcripts keep the user's
  words. `unsupported` and `uncertain` input never reaches the classifier.
- `ml/mixed_script.py` (recovering English words Whisper wrote in Urdu
  script) is unchanged and only runs on accepted transcripts.

## 4. Groq and replies

- `NEVER_LLM` includes `unsupported_language` and `uncertain_language`, and
  `generate_reply` also refuses any `reply_language` outside the supported
  styles, so unsupported input is never sent to Groq.
- The system prompt allows English, Urdu (in the user's script), and the
  matching mix; it says "Never write Hindi or Devanagari script, and do not
  translate the user's words." There is no Hindi reply style.
- `validate_reply` rejects any reply containing Devanagari and enforces the
  requested script (Roman styles: Latin only; Urdu: Urdu script only;
  `code_switched`: both).
- `ml/responses.py` has phrase banks for all five supported styles.

## 5. Audit of Hindi-related references

| Location | What it represents | Action |
|---|---|---|
| `backend/pipeline.py` (old) | Whisper `hi`/unsupported → forced `language="ur"` re-decode | **Removed.** Replaced by `uncertain` + optional user-selected language |
| `backend/pipeline.py` `has_devanagari` | Devanagari detector | Kept; used to reject Devanagari in every mode |
| `ml/language_id.py` (old) | Roman Urdu marked unsupported; `hi` hint path | **Changed.** Roman Urdu supported; only `en`/`ur` hints used |
| `ml/urdu_text.py` `script_profile["devanagari"]` | Script counter | Kept (detection only) |
| `ml/roman_urdu.py` `AMBIGUOUS` `"hi"` | Urdu particle | Kept, documented |
| `ml/llm_responder.py` prompt / validator | Devanagari prohibition | Kept and strengthened; Roman styles added |
| `ml/responses.py` | Unsupported reply; Roman phrase banks | Reply text updated; Roman banks restored |
| `frontend/js/app.js`, `index.html` | Language labels; spoken-language selector | Labels for `roman_urdu`/`uncertain`; selector has "Urdu + English" and no Hindi option |
| `ml/data/eval/text_eval.csv`, `text_eval_heldout.csv` rows labelled `hindi` | Devanagari negative test rows | Kept; eval scripts expect `unsupported` |
| `ml/scripts/eval_text_emotion.py`, `eval_text_context.py` | Label mapping | Only `hindi` → `unsupported` (Roman Urdu scored as supported) |
| `ml/scripts/eval_whisper_language.py`, `eval_mixed_script_transcription.py` | "Production" strategy mirrored the Urdu fallback | Updated to the new policy; forced-Urdu kept as a labelled comparison |
| `ml/scripts/test_llm_conversations.py` | Scenario labels | Roman Urdu scenarios supported; Devanagari scenario added |
| `ml/reports/*.json` (e.g. `whisper_language_eval.json`, `text_eval_*.json`) | Historical run outputs with `hi`/`hindi` | Kept unchanged as records of past runs |
| `docs/ECHON_investigation_report.md`, `ECHON_implementation_report.md`, `ECHON_diagnostic_fusion_transcription.md` | Historical descriptions of the Hindi→Urdu decode | Kept as history; headers point here |
| `ml/data/features*.csv` | Matches for "0900" are numeric feature values | Not language-related |

## 6. Limitations

- Whisper small cannot reliably separate spoken Hindi from spoken Urdu. ECHON
  does not claim Hindi detection; it only refuses to treat unconfirmed speech
  as Urdu. Some real Urdu speech will be reported as uncertain in Detect mode.
- A user who selects Urdu while speaking Hindi will get an Urdu-script
  transcript; that is the user's declaration and cannot be detected.
- Roman Hindi and Roman Urdu share most everyday vocabulary and cannot be told
  apart from Latin text; Latin-script Urdu markers are read as Roman Urdu.
- The 0.5 `en`+`ur` probability threshold is a policy choice and was not
  tuned on held-out audio.
