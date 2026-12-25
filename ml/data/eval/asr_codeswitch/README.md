# Urdu–English code-switch ASR evaluation set

> **Since December 2026** pure Urdu speech is written down by a Whisper model trained further on Urdu. It is measured on 120 other recordings by `ml/scripts/eval_urdu_asr.py`; see [the multimodal upgrade](../../../../docs/ECHON_multimodal_upgrade.md). This set is still used for mixed speech.

This set is used by `ml/scripts/eval_codeswitch_asr.py`. It measures how ECHON's Whisper decoding handles code-switched speech, and reports pure English and pure Urdu separately.

## Contents

| Part | Files | Source | Reference |
|---|---|---|---|
| Synthetic mixed speech, `dev` split (8 sentences × 2 voices) | `syn_dev_*.mp3` | Microsoft Edge neural voices `ur-PK-AsadNeural` and `ur-PK-UzmaNeural`, made with `ml/scripts/make_codeswitch_tts.py` | The exact text that was spoken |
| Synthetic mixed speech, `test` split (16 sentences × 2 voices) | `syn_test_*.mp3` | Same voices | The exact text that was spoken |
| Pure English (test only) | RAVDESS clips in `ml/data/ravdess_data` | Real actors | The RAVDESS statement text |
| Pure Urdu (test only) | UrduSER clips in `ml/data/urduser` | Real actors | The UrduSER transcripts |
| Real mixed speech | `manifest_real.json`, not created yet | Your own recordings | Must be checked by a person |

The reference format is the one ECHON uses for mixed speech: Urdu words in Urdu script and English words in Latin script, for example `میں ابھی office سے گھر پہنچا ہوں۔`.

## Rules

- Decoding settings, such as the prompt, are chosen on `dev` only. `test` is scored once for each strategy. Each prompt candidate was tried on `dev` only (`ml/reports/asr_codeswitch_prompt_selection.json`).
- The code-switch prompt shares no words with the dev or test sentences.
- The synthetic clips are clean, studio-quality speech from two TTS voices. They show whether a strategy keeps English in Latin script and Urdu in Urdu script. They do **not** show accuracy on real, noisy speakers with different accents. Real recordings are needed for that.
- `ml/samples/englishUrdu.m4a` is real code-switched speech, but it has no verified reference, so it is reported only as an example and is never scored.

## Adding real recordings (recording kit)

1. Record 10–20 short clips (3–10 s each) on the phone or laptop microphone you use with ECHON. Speak naturally and mix English words into Urdu sentences the way you normally would. Include a few pure-English and pure-Urdu clips. Use at least two speakers if you can.
2. Save the clips in this folder as `real_<speaker>_<nn>.m4a` (or `.wav`).
3. For each clip, write down exactly what was said: Urdu words in Urdu script and English words in Latin script. Have a second person listen and confirm it.
4. Create `manifest_real.json` with one entry per clip:

```json
[
 {"file": "real_a_01.m4a", "reference": "یار آج میرا exam تھا", "category": "mixed",
  "split": "test", "speaker": "a", "source": "real", "reference_verified": true}
]
```

`category` is `mixed`, `english` or `urdu`. Clips with `"reference_verified": false` are skipped. Put a few clips in `dev` only if you plan to change the decoding settings again.

5. Run `venv/Scripts/python ml/scripts/eval_codeswitch_asr.py --split test --label real`.
