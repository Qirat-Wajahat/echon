# ECHON: Multilingual Emotion Understanding — Investigation and Improvements

> **Historical report.** It describes ECHON when it was written, and parts have changed since. For ECHON as it is now, see the [project overview](PROJECT_OVERVIEW.md), [models](MODELS_AND_AI.md) and the [multimodal upgrade](ECHON_multimodal_upgrade.md).

Date: 2026-11-11. All numbers come from scripts in `ml/scripts/eval_*.py`; raw
outputs are in `ml/reports/`. Every result is speaker-independent (no test
speaker was seen in training) unless stated.

Historical audit snapshot: its language labels and recommendations (including
the Hindi→Urdu decode and Hindi-input replies) describe an earlier system and
are superseded. Current policy: English, Urdu script, Roman Urdu, and
English–Urdu code-switching are supported; Hindi is not, and Whisper `hi` is
never treated as Urdu. See `docs/ECHON_language_policy.md`.

## Evaluation data used

| Data | What it is | Used for |
|---|---|---|
| UrduSER (`ml/data/urduser`) | 3,500 acted Urdu drama clips, 10 speakers, Urdu-script **transcripts** + 7 emotion labels (3,000 after dropping boredom) | Whisper Urdu language ID and CER; Urdu text emotion; paired voice+text fusion; audio |
| RAVDESS | 1,056 acted English clips (24 actors, 2 fixed sentences) | Audio; English Whisper check |
| Author dev set `ml/data/eval/text_eval.csv` | 133 hand-written sentences: English, Urdu script, Roman Urdu, code-switched, Hindi | Language ID and text emotion during development |
| Author held-out set `ml/data/eval/text_eval_heldout.csv` | 65 new sentences written **after** the Roman Urdu lexicon was frozen, different topics and spellings | Unbiased check of the text changes |

The author sets are small and written by one person (me). They are regression
checks with roughly ±0.1 noise in macro-F1, not a benchmark. The UrduSER
labels describe how a line was **acted**; many lines carry little emotion in
the words alone, so text results on it are a hard lower bound.

---

## 1. Why Urdu was interpreted as Hindi or English

Confirmed, two chained causes:

1. **Whisper language detection.** `backend/pipeline.py` let Whisper choose the
   language freely (the earlier Hindi→Urdu re-decode had been removed). On 70
   real UrduSER Urdu clips from 10 speakers, Whisper's detector chose **Hindi
   for 34%**, and Greek/Arabic/French/Tamil for another 6%. Hindi decoding
   writes **Devanagari**: 30% of Urdu transcripts came out in Devanagari and
   6% in Latin only. Spoken Urdu and Hindi are near-identical acoustically, so
   this is expected Whisper behaviour, not a bug in the model.
2. **Text language detection.** `detect_text_language` checked only for Urdu
   script and a few Roman Urdu words. Anything else, including **all**
   Devanagari text, fell through to `"english"` (6/6 Hindi sentences → English).
   Words valid in both languages ("is" = this, "main" = I) also counted as
   English, so Roman Urdu was often called code-switched.

So Urdu speech → Hindi decode → Devanagari transcript → labelled English →
English-language reply.

## 2. Why Urdu emotion recognition is unreliable

Text model (`Horizon-Labs/multilingual-emotions-small`, verified against its
model card):
- mmBERT-small fine-tuned on **machine-translated** GoEmotions (Reddit
  comments) in 35 languages. Urdu is a training language, but only as
  translations; the card reports **no Urdu evaluation** at all, and **Roman
  Urdu is not covered**.
- Measured: Urdu script 0.76 / 0.74 macro-F1 (dev), English 0.73, code-switched
  0.63–0.86, but **Roman Urdu 0.18 (dev) / 0.24 (held-out)**, about chance. The
  tokenizer sees Roman Urdu as unfamiliar Latin text.
- The project ignored the model's tuned per-label thresholds, which the card
  recommends over a flat cut-off.
- On UrduSER transcripts text is at chance (0.16–0.18) and predicts neutral 66%
  of the time: those scripted lines rarely state the emotion in words.

Audio model (Random Forest on 33 hand-crafted features):
- **Overfits**: training accuracy 1.00 vs 0.35 on unseen speakers.
- Urdu macro-F1 **0.30** (accuracy 0.30, per-speaker 0.18–0.38), English 0.46.
- **Does not transfer across corpora**: train English → test Urdu macro-F1 0.07,
  and the reverse 0.08 (chance ≈ 0.17).
- The same features identify the **corpus with 98% accuracy**: they encode
  recording conditions as much as emotion.
- **Train/serve mismatch** (fixed, see §6): training read audio at 22,050 Hz,
  inference at the file's native rate (48 kHz for browser audio). On held-out
  clips this changed the prediction **54%** of the time.
- **Noise**: at 10 dB SNR accuracy fell to 0.13 (below chance).
- Training data is acted speech (two fixed English sentences; scripted drama
  lines), not conversational speech. English `neutral` has half the samples of
  other classes.

## 3. How responses were generated, and their psychological basis

Before: one fixed sentence per (language × emotion), plus an over-broad
"planning" reply triggered by substrings ("اول" inside اولاد "children",
everyday words like کام "work" and پہلے "before"). There was no model, no
use of the message content beyond that, and no psychological grounding. The
reply asserted an emotion even when the prediction was a guess.

Now (`ml/responses.py`): a **response planner** grounded in **Hill's Helping
Skills model**, as operationalized for dialogue by the **ESConv** framework
(Liu et al., ACL 2021): Exploration (reflection of feelings, open questions),
Comforting (affirmation, reassurance), and Action (suggestions, offered only
after exploring and with permission). Decisions:

| Situation | Strategy |
|---|---|
| Self-harm language (EN / Roman / Urdu) | Fixed safety reply: you matter, contact a trusted person or emergency services, "are you safe?" |
| Words calm/positive, voice negative, **voice confident** (Scenario A) | Gentle clarification, no label |
| Words negative, voice calm, voice confident (Scenario E) | "Sounds hard even though you said it calmly — how are you holding up?" |
| Low-confidence voice disagreeing | Follow the words, don't mention the voice |
| Opposite-valence emotions nearly tied | "I want to make sure I understand you…" |
| Positive (Scenario B) | Affirmation (topic-aware, e.g. "That's a real achievement") + open question |
| Negative, first time | Tentative reflection ("it sounds like…") + open question |
| Mood lifted / dropped vs last turn | Notice the shift, ask what changed |
| Third negative turn in a row | Reassurance + *offer* a small step (permission-based) |
| User asks for advice | Explore options together before suggesting |

Replies are rendered in English, Urdu script, Roman Urdu, or code-switched
style matching the input (Scenarios C, D). Hindi input gets Latin-script
replies (readable to Hindi and Urdu readers, never Urdu script for a
Devanagari reader). Recently used phrases are skipped. The voice-confidence
threshold (0.4) is evidence-based: at ≥ 0.4 the audio model was right 70–74%
of the time and its negative calls ~90%, below it 0.30–0.48.

It remains a deterministic planner with phrase banks: it reacts to emotion,
uncertainty, topic, history, and intent, but does not understand free-form
content the way a language model would.

## 4. Are additional datasets needed? Which components?

| Component | Need | Why |
|---|---|---|
| Roman Urdu text emotion | **Yes, highest priority** | Model never saw Roman Urdu; transliteration helps (0.24→0.43) but is a stopgap |
| Code-switched text emotion | Yes | 0.63 held-out; no native code-mixed training data |
| Urdu-script text emotion | Useful for evaluation first | Works on explicit sentences, but no native Urdu evaluation exists |
| English text | No | 0.73 on the author set; model card reports GoEmotions results |
| Audio emotion | **Yes, conversational speech** | Acted data, overfits, no cross-corpus transfer |
| Response generation | Guidelines, not a large dataset | See §5 |
| Evaluation of everything | **Yes: small real paired set** | No natural, conversational, labelled Urdu/English speech exists in the project |

## 5. Recommended model and dataset strategy

1. **Text — fine-tune, don't replace.** Keep the multilingual model (it is
   good on English and Urdu script) and fine-tune it on native Roman Urdu and
   code-mixed data, mapping labels to the six ECHON emotions. Candidates found
   (licences and access to verify before use):
   - Ameer et al. code-mixed Roman Urdu–English SMS (11,914 messages, 12
     emotions incl. anger, disgust, fear, joy, sadness, neutral), described as
     free for research; used in WASSA 2023.
   - Ilyas et al., "Emotion Detection in Code-Mixed Roman Urdu–English Text"
     (ACM TALLIP 2022): 20k sentences, neutral + anger/fear/happy/sad/surprise.
     Public availability not confirmed — contact the authors.
   - Urdu-script evaluation: multi-label Urdu tweets (6,043, Ekman six + no
     emotion, PeerJ CS 2022); FIRE 2022 EmoThreat Urdu (7,800 tweets, Ekman +
     neutral). UNED (52k sentences) lacks disgust.
   - Label compatibility: map surprise → neutral (as now), joy/love → happy;
     drop or map trust/anticipation/optimism carefully.
2. **Audio.** The current features cannot generalize. Recommended: a pretrained
   speech representation (e.g. a multilingual wav2vec2/HuBERT-style encoder)
   with a small classifier, trained on RAVDESS + UrduSER with speaker-held-out
   validation and noise augmentation. Until then, treat audio as a weak,
   confidence-gated signal (done).
3. **Fusion.** Keep the reliability-adjusted fusion. Do not retune weights on
   UrduSER alone (its labels are vocal, so audio wins there: audio-only 0.296
   vs current 0.24 vs text-only 0.18). Treat text "neutral" as absence of
   evidence rather than a vote, and calibrate on a real paired set.
4. **Responses.** Keep the planner as the safety and strategy layer. If an LLM
   is added later, let the planner choose the strategy and language, and let
   the LLM only phrase it, with the crisis path staying deterministic.
   Datasets: ESConv (CC BY-NC 4.0, English, strategy-labelled) and
   EmpatheticDialogues (CC BY-NC 4.0, English) are suitable for
   evaluating/guiding strategy choice — non-commercial academic use only —
   but contain no Urdu, so they guide behaviour, not Urdu phrasing.
5. **Evaluation set to build first:** 100–200 real recordings from consenting
   speakers (English, Urdu, code-switched), with transcripts, self-reported
   emotion, and a "did the reply fit?" rating.

## 6. Changes made

Audio
- `ml/audio_features.py`: inference resampled to the training rate (22,050 Hz)
  for quality checks and windowed features. Regression test:
  `tests/test_audio_features.py`.

Speech-to-text (`backend/pipeline.py`)
- Language detection restricted to English vs Hindustani (P(ur)+P(hi)), one
  decode with `language="ur"` → always Urdu script, never Devanagari.
- Whisper temperature fallback on repetition (compression ratio > 2.4).
- The code-switching prompt is kept but disabled (`USE_CODE_SWITCH_PROMPT`):
  its effect on forced-Urdu decoding is unmeasured.

Text (`ml/text_emotion.py`, new `ml/roman_urdu.py`, `ml/urdu_text.py`)
- Language ID: adds Hindi; script first; ambiguity-aware Roman Urdu vs English;
  code-switching = English function words alongside Roman Urdu (loanwords like
  "job" don't count).
- Urdu normalization (Arabic letter variants, diacritics).
- Roman Urdu → Urdu script for known words before classification.
- Per-label tuned thresholds.

Fusion
- Unchanged weights (see §5). The response layer now ignores voice/text
  disagreements when the voice model is not confident.

Responses
- `ml/responses.py` planner (§3); API returns `response_strategy`.

Supporting
- Eval scripts: `eval_whisper_language.py`, `eval_text_emotion.py`,
  `eval_audio_model.py`, `eval_fusion_paired.py`.
- Tests: 50 passing (`tests/`).
- Old scripts' imports updated to project-root `ml.` imports.

## 7. Results by language and modality

**Speech-to-text, Urdu speech (UrduSER, 70 clips / 10 speakers)**

| Setup | Wrong language | Devanagari output | Mean CER | Median CER | Repetition loops |
|---|---|---|---|---|---|
| Before (deployed) | 40% (34% Hindi) | 30% | 0.90 | 0.39 | – |
| Earlier fallback version | 5.7% | 0% | 0.62 | 0.23 | 2.9% |
| **After** | **1.4%** | **0%** | **0.27** | **0.23** | **0%** |

English speech (RAVDESS, 24 clips / 5 speakers): 100% English, WER 0.00
before and after.

**Text language identification**

| Language | Dev before → after | Held-out before → after |
|---|---|---|
| English | 1.00 → 1.00 | 1.00 → 1.00 (n=1) |
| Urdu script | 1.00 → 1.00 | – |
| Roman Urdu | 0.86 → 1.00 | 0.90 → 1.00 |
| Code-switched | 0.67 → 0.90 | 0.60 → 0.87 |
| Hindi | 0.00 → 1.00 | 0.00 → 1.00 |

**Text emotion (macro-F1)**

| Language | Before | After | Note |
|---|---|---|---|
| English (dev) | 0.73 | 0.73 | |
| Urdu script (dev) | 0.76 | 0.74 | 1 sentence difference |
| Roman Urdu (dev) | 0.18 | 0.67 | optimistic: lexicon written alongside |
| **Roman Urdu (held-out)** | **0.24** | **0.43** | the honest estimate |
| Code-switched (dev / held-out) | 0.86 / 0.63 | 0.80 / 0.62 | no real change |
| UrduSER transcripts (3,000) | 0.16 | 0.18 | words carry little of the acted emotion |

**Audio (speaker-independent)**: Urdu 0.30, English 0.46 macro-F1; cross-corpus
0.07 / 0.08; 54% of predictions changed by the sample-rate mismatch (now
fixed); 10 dB noise accuracy 0.13. No accuracy improvement is claimed for the
audio model itself; the fix removes a deployment error that the measurements
above (taken in training conditions) did not include.

**Paired voice+text (UrduSER, 3,000 clips)**: audio-only 0.296, current
fusion 0.24, text-only 0.18; signals disagree on 82% of clips.

## 8. Remaining limitations and next steps

- Roman Urdu emotion (0.43) is still weak; fine-tuning on native Roman
  Urdu/code-mixed data is the next step (§5.1).
- The audio model is near chance on unseen Urdu speakers and does not transfer
  across corpora; it needs a pretrained speech encoder and conversational data.
- No real conversational, paired, labelled speech exists for evaluation;
  every multimodal result here is on acted speech.
- Code-switched **speech** has no test audio; the forced-Urdu decode will write
  English words in Urdu script. Record a small code-switched test set, then
  decide on `USE_CODE_SWITCH_PROMPT`.
- Roman Hindi and Roman Urdu cannot be told apart from text alone; both get
  Roman replies, which is appropriate for both.
- Responses come from a planner with phrase banks, not open conversation. They
  are strategy-grounded and safe, but cannot discuss specific content.
- The crisis reply names no helpline: add a verified local number to
  `CRISIS_RESOURCE` in `ml/responses.py` before any real deployment.
- `ml/samples/roman_urdu.wav` is detected as English with 93% confidence and
  transcribes fluently as English; it appears to contain English speech.
- Author-written test sets are small; expand with sentences from other people.

## Sources

- Model card: https://huggingface.co/Horizon-Labs/multilingual-emotions-small
- ESConv: Liu et al., "Towards Emotional Support Dialog Systems", ACL 2021 — https://arxiv.org/abs/2106.01144 ; licence (CC BY-NC 4.0): https://huggingface.co/datasets/thu-coai/esconv , https://convokit.cornell.edu/documentation/support.html
- EmpatheticDialogues: https://aclanthology.org/P19-1534/ ; licence: https://huggingface.co/datasets/facebook/empathetic_dialogues
- Code-mixed Roman Urdu–English emotion (Ilyas et al.): https://dl.acm.org/doi/10.1145/3552515
- WASSA 2023 code-mixed shared task (Ameer et al. data): https://aclanthology.org/2023.wassa-1.56
- Multi-label Urdu tweets: https://pmc.ncbi.nlm.nih.gov/articles/PMC9044368/
- FIRE 2022 Urdu emotion: https://ceur-ws.org/Vol-3395/T4-2.pdf
- UNED / contextual Urdu corpus: https://www.researchgate.net/publication/371320559
