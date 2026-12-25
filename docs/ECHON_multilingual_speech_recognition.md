# Mixed Urdu-English speech: model choice, language options and unclear speech

> **Historical report.** It describes ECHON when it was written, and parts have changed since. For ECHON as it is now, see the [project overview](PROJECT_OVERVIEW.md), [models](MODELS_AND_AI.md) and the [multimodal upgrade](ECHON_multimodal_upgrade.md).

## What was wrong

A user spoke mixed Urdu-English about the new UI. ECHON:
- wrote the English words in Urdu letters ("اپسیس" for *obsessed*, "انیمیشنزی" for *animations*);
- answered "please say that again" four times;
- then used a fixed line that invented a "burden".

There were three causes:

1. **Whisper small is weak on code-switched speech.** On the test set, with the code-switch prompt, it got 0.24 WER on mixed speech and kept only 40% of the English words in Latin script.
2. **Detect mode cannot handle mixed speech.** Whisper small labels mixed (and some pure Urdu) speech as Hindi, so ECHON's Hindi policy withholds it. On the test set, 100% of mixed clips and 21% of Urdu clips were withheld. The question that followed offered only "It was Urdu or mixed" or "It was English".
3. **Garbled transcripts are low-confidence**, so every one of them got the fixed "please say that again" reply.

## Model comparison (test split: 32 mixed, 14 Urdu, 12 English clips)

Mixed and Urdu clips are decoded as Urdu with the code-switch prompt. English clips are decoded as English. The full numbers are in `ml/reports/asr_groq_turbo_test.json` and `ml/reports/asr_codeswitch_test.json`.

| Model | Mixed WER | English words kept | Urdu words kept (mixed) | Switch points right | Mixed script correct | Pure Urdu WER | English WER | Latency |
|---|---|---|---|---|---|---|---|---|
| Whisper small, on-server (was deployed) | 0.240 | 40% | 89% | 33% | 53% | 0.543 | 0.00 (Detect mode) | ~3 s CPU |
| Whisper medium, on-server | 0.134 | 68% | 93% | 66% | 81% | 0.398 | — | ~10 s CPU |
| **Groq whisper-large-v3-turbo** | **0.123** | 62% | **96%** | 66% | 72% | 0.421 | **0.00** | **0.7–1.9 s** |
| Groq whisper-large-v3 | not measured | | | | | | | |

**Groq limits observed on this account** (from Groq's rate-limit headers, not assumed):
- Each Whisper model allows **100 requests a day**, refilling about one every 14.4 minutes.
- At about one request every 4 s, short 429s with a 6 s retry-after also appeared.
- The first evaluation run used up whisper-large-v3's daily requests, and its results were lost to output buffering. That model therefore has no scores.

## Decision

**Groq whisper-large-v3-turbo is used when the user chooses the language. On-server Whisper small is the fallback, and is used for Detect.**

- **Accuracy.** Turbo halves small's error on mixed speech, keeps 96% of Urdu words, and is the best on pure Urdu after medium.
- **Speed.** It answers in about a second.
- **Why not medium on the server.** Medium is about as accurate but takes ~10 s per message on this machine's CPU, and would be slower on the 2-vCPU Azure container.
- **Why not turbo alone.** 100 requests a day is too few to rely on for every message. So:
  - transcription falls back to Whisper small when Groq is rate-limited, slow (15 s timeout) or failing;
  - after a 429, Groq is paused for its retry-after time.
- **Why Detect stays on Whisper small.** Turbo's automatic language detection was not measured, and the Hindi policy forbids relabelling a Hindi detection as Urdu.

### Real recordings through the running app

The sample `ml/samples/englishUrdu.m4a` is a real mixed recording.

- **Urdu + English, before:** `Right now، میں لپٹوب پر کامل کرنا رہا ہوں … انگلی شوردوں میں سیسکریپٹ …`
- **Urdu + English, now:** `Right now I'm working on my laptop اور اپنے project کو test کر رہی ہوں کہ وہ English ordo mix scripts کو کیسے transcript کرتا ہے۔`
- **Pure Urdu sample, before:** `ہمتی کہ میں بھی جا رہی ہوں پھر میں کل آگی سے دیکھتیوں۔`
- **Pure Urdu sample, now:** `ٹھیک ہے میں ابھی جا رہی ہوں پھر میں کل آگے سے دیکھتی ہوں`

The UI flow was checked with the same recording fed in as the microphone:
1. Detect withholds it.
2. The card asks Urdu / English / Urdu + English.
3. Choosing Urdu + English re-transcribes it through Groq and remembers the choice.

## Changes

- **Three spoken-language choices** replace "Urdu / mixed": English, Urdu, and Urdu + English.
  - The backend accepts `spoken_language` = `en`, `ur` or `mixed`.
  - `ur` is a plain Urdu decode; `mixed` is the Urdu decode with the code-switch prompt.
  - A saved "ur" from before the split becomes "mixed", which is what it meant.
- **The question after a withheld recording** now asks "Which language did you speak?" with three buttons. The answer is remembered for the next recordings.
- **Groq speech-to-text** (`ml/groq_asr.py`):
  - Off unless `ECHON_ASR_PROVIDER=groq`.
  - The response carries `transcription_engine`.
  - `/status` reports `groq_transcription`, and the privacy note says recordings are sent to Groq.
  - Devanagari output is still rejected, and the key is never logged.
- **Unclear speech.** With Groq replies on, the model first reads an uncertain transcript, guided by a prompt about English words written in Urdu letters. The fixed "please say that again" reply is used only when no model answers, or when Groq is off.
- **`thread_ack` lines** no longer speak of a "burden" or something "weighing on you".

## Hindi policy

Unchanged. Hindi is not a supported language:
- A Hindi detection in Detect mode is still withheld, and never relabelled or re-decoded as Urdu.
- Devanagari output from any model, Groq included, is rejected.

## Limitations

- **Detect mode** still relies on Whisper small, which hears most mixed speech as Hindi. The user is asked once, and the answer is remembered.
- **Groq's free tier** gives 100 transcriptions a day per model, shared with anything else using the account. Past that, quality drops back to Whisper small until requests refill.
- **Turbo still loses some English words.** 38% of the English words in the mixed test clips did not come out as the right Latin word: most were written in Urdu letters, a few were misheard ("order" → "iodine").
- **The test clips are mostly synthetic TTS speech**, and real speakers will vary. whisper-large-v3 was not scored.
- **Production needs `ECHON_ASR_PROVIDER=groq`** set on the Azure container app for any of this to take effect.
