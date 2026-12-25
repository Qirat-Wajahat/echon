# ECHON model inventory and evaluation

> **Updated 26 December 2026.** The table below lists the models ECHON uses now. The sections after it are the audit of 14 December 2026, kept because they document the earlier models and tests in detail. Where they say "current", they mean that date.

## Models in use on 26 December 2026

| Model | Kind | Size | Trained by this project | Main result |
|---|---|---:|---|---|
| `ml/models/voice_emotion_head.npz` | Linear classifier on 1,536 numbers from the Whisper-small encoder | 47 KB | Yes: 11,690 clips, 125 speakers | 44.7% Urdu, 63.9% RAVDESS, 65.2% CREMA-D |
| `frontend/js/face-model.json` | Network with one hidden layer of 64 units, on MediaPipe measurements | 613 KB | Yes: 24,440 photos | 73.0% RAF-DB, 58.2% FER2013 |
| MediaPipe Face Landmarker | Finds the face and its movements, in the browser | 3.8 MB | No | Not tested separately |
| `Horizon-Labs/multilingual-emotions-small` | Text model, 28 labels | 563 MB | No | 73% to 80% on development messages; 47% Roman Urdu and 63% mixed on held-out ones |
| faster-whisper `small` | Speech to text, language detection, voice encoder | 484 MB | No | 0% wrong on 12 English clips, 48.0% on 120 Urdu clips |
| `whisper-small-urdu-fyp-v5` | Speech to text for Urdu | 248 MB after conversion | No | 25.3% of words wrong on 120 Urdu clips |
| Silero VAD | Finds speech in a recording | 1.2 MB | No | Not tested separately |
| Kokoro-82M | ECHON's voice | 206 MB | No | Understood by Whisper; not rated by people |
| Groq `openai/gpt-oss-120b`, with two backups | Words the replies (optional) | hosted | No | See section on Groq below |
| Groq `whisper-large-v3-turbo` | Speech to text for chosen English and mixed speech (optional) | hosted | No | 12.3% of words wrong on 32 mixed clips |

**Changed since the audit:** the two Random Forest voice models are no longer loaded; the face model, the Urdu speech model, ECHON's voice and Groq transcription are new. Plain explanations are in [Models and AI](MODELS_AND_AI.md), graphs in [Figures for the report](REPORT_FIGURES.md), and methods in [the multimodal upgrade](ECHON_multimodal_upgrade.md).

# Audit of 14 December 2026

**Audit date:** 2026-12-14
**Scope:** Current repository source, saved model files, evaluation data and reports, and the locally cached pretrained assets used to verify model metadata. No model was trained, fine-tuned, or updated for this audit.

## Executive summary

ECHON uses two project-trained audio-emotion Random Forest artifacts, pretrained Whisper and text-emotion models, a bundled Silero voice-activity detector, an optional Groq-hosted language model, and Microsoft Edge neural TTS voices used only to synthesize ASR evaluation audio. The two Random Forest artifacts have different roles: the combined six-class model is loaded by the current FastAPI backend; the older eight-class model remains in example scripts.

The strongest available audio results are six-fold speaker-grouped cross-validation results, not a held-out evaluation of the final saved audio checkpoint. The final combined checkpoint was trained on the same 4,056 feature rows used in that cross-validation. The text model was evaluated without fitting on the existing 65-row, author-written held-out set; five rows were excluded from emotion scoring for documented reasons. Existing ASR and fusion reports are also available, but their small, acted or synthetic datasets do not establish real-world performance.

No conventional classification metrics are appropriate for the VAD or Groq LLM. VAD has no saved labeled speech-frame evaluation. Groq has small checklist-based conversational-quality and latency results, not an emotion-classification score.

## Inventory counts

Counts refer to distinct model artifacts or model services, not libraries, tokenizers, scalers, feature extractors, or rule-based functions.

| Count | Total | Counting rule |
|---|---:|---|
| Distinct model artifacts or model services | **8** | Two Random Forest checkpoint files, four pretrained model assets (Whisper small and medium, multilingual text classifier, Silero VAD), one hosted Groq model service, and one Edge TTS service entry. |
| Project-trained model artifacts | **2** | The two serialized audio-emotion Random Forest classifiers. Repository scripts show how they are fitted; they do not prove who ran each training job. |
| Pretrained models | **6** | The four pretrained assets above plus the externally hosted GPT-OSS model and Edge TTS voice service. These two service entries are not local checkpoints. |
| Traditional ML models | **2** | Both Random Forest artifacts. |
| Transformer-based models | **4** | Whisper small, Whisper medium, ModernBERT text classifier, and hosted GPT-OSS. |
| LLMs | **1** | Groq-hosted `openai/gpt-oss-120b`. |
| Speech models | **4** | Whisper small, Whisper medium, Silero VAD, and the Edge TTS voice service. |
| Production model roles in the current local code | **5** | Combined audio Random Forest, Whisper small, text classifier, Silero VAD, and optional Groq service. Groq was enabled in the last recorded production status check. |
| Legacy/development-only entries | **3** | The eight-class audio Random Forest, Whisper medium evaluation candidate, and Edge TTS evaluation-data synthesis service. |

Categories overlap. For example, Whisper small is pretrained, transformer-based, a speech model, and a production model. The two Edge TTS voices are listed under one service entry rather than counted as separate model artifacts. Whisper medium is counted because the evaluation script and saved test report show it was used for an evaluation; it is not loaded by the FastAPI backend.

## Model inventory

| Model / identifier | Family and category | Origin and training | Input and output | Size / parameters | Framework and version | Location and use |
|---|---|---|---|---|---|---|
| Combined audio emotion classifier (`audio_emotion_model_v2_combined.pkl`) | scikit-learn `RandomForestClassifier`; traditional ML; six classes | Project training script combines RAVDESS and UrduSER features. No fine-tuning. The script fits 300 trees with `max_depth=15`, `random_state=42`. | 33 scaled acoustic features per window; six labels: `angry`, `disgust`, `fearful`, `happy`, `neutral`, `sad`. | **59,312,281 bytes** on disk; 300 trees; six output classes. | scikit-learn; deployed dependency is pinned to 1.9.0. | [`ml/models/audio_emotion_model_v2_combined.pkl`](../ml/models/audio_emotion_model_v2_combined.pkl). Loaded by [`backend/pipeline.py`](../backend/pipeline.py); current local backend model. Its paired `StandardScaler` is preprocessing, not another model. |
| Legacy audio emotion classifier (`audio_emotion_model.pkl`) | scikit-learn `RandomForestClassifier`; traditional ML; eight classes | Project training script fits on RAVDESS feature rows. No fine-tuning. The script uses the same 300-tree, depth-15 configuration. | 33 scaled acoustic features; saved artifact classes are `angry`, `calm`, `disgust`, `fearful`, `happy`, `neutral`, `sad`, `surprised`. | **27,347,337 bytes** on disk; 300 trees; eight output classes. | scikit-learn; pinned runtime version 1.9.0. | [`ml/models/audio_emotion_model.pkl`](../ml/models/audio_emotion_model.pkl). Used by [`ml/scripts/full_pipeline.py`](../ml/scripts/full_pipeline.py) and comparison/example scripts, not by the current FastAPI pipeline. |
| Whisper `small` (`Systran/faster-whisper-small`) | Multilingual encoder-decoder Transformer; ASR | Pretrained externally; not trained or fine-tuned by ECHON. | Audio to transcript segments and language metadata. The application accepts English and Urdu detections; unsupported or uncertain output may be withheld. | Local cache `model.bin`: **483,546,902 bytes**. Cached snapshot `536b0662742c02347bc0e980a01041f333bce120`; the repository does not pin this revision. | `faster-whisper==1.2.1`, CTranslate2; CPU, `int8`. | Loaded by [`backend/pipeline.py`](../backend/pipeline.py). Also used by legacy and evaluation scripts. Production decoding configuration is in [`ml/whisper_codeswitch.py`](../ml/whisper_codeswitch.py). |
| Whisper `medium` (`Systran/faster-whisper-medium`) | Multilingual encoder-decoder Transformer; ASR | Pretrained externally; not trained or fine-tuned by ECHON. | Same task as Whisper small; an optional larger checkpoint for ASR comparison. | Local cache `model.bin`: **1,527,906,378 bytes**. Cached snapshot `08e178d48790749d25932bbc082711ddcfdfbc4f`; not pinned by repository code. | `faster-whisper==1.2.1`, CTranslate2; CPU, `int8` in the evaluation script. | Loaded only when `--medium` is supplied to [`ml/scripts/eval_codeswitch_asr.py`](../ml/scripts/eval_codeswitch_asr.py). The saved test report contains medium results; it is not a production model. |
| Multilingual text emotion classifier (`Horizon-Labs/multilingual-emotions-small`) | `ModernBertForSequenceClassification` in the local checkpoint config; the model card describes its backbone as mmBERT-small. Pretrained multilingual Transformer. | Pretrained externally. No project fine-tuning or model-weight changes found. The upstream card says training used 43,410 English GoEmotions comments plus machine translations into 35 languages, 442,991 examples total; that dataset is not included in this repository. | Text to 28 GoEmotions label scores, then code maps them to ECHON's six shared emotions. Roman Urdu/code-switched text is prepared using ECHON's language and transliteration rules. | **140,652,316 parameters**, counted from cached safetensors tensor shapes; weight file **562,623,440 bytes**. The local cached `main` snapshot at audit time was `15d0dcbd7a1bf94af6449a98215e479926e97cdd`; the code does not pin a revision. | Hugging Face Transformers; requirements pin Transformers 5.16.1 and Torch 2.14.0. | Loaded at import by [`ml/text_emotion.py`](../ml/text_emotion.py), which is called by [`backend/pipeline.py`](../backend/pipeline.py). Model card: [Horizon-Labs/multilingual-emotions-small](https://huggingface.co/Horizon-Labs/multilingual-emotions-small). |
| Silero VAD v6 (`silero_vad_v6.onnx`) | Pretrained neural voice-activity detector; speech model, not an emotion classifier | Pretrained dependency asset; not project-trained or fine-tuned. | Audio frames to speech-region boundaries used by faster-whisper before decoding. | Bundled local asset: **1,245,151 bytes**. Parameter count is not recorded. | Supplied by `faster-whisper==1.2.1`; ONNX Runtime. | Implicitly loaded from the faster-whisper package assets when `vad_filter=True` in the current transcription configuration. Not a separate project checkpoint. |
| Groq-hosted `openai/gpt-oss-120b` | Hosted generative LLM; Transformer; external model service | OpenAI model served by Groq. ECHON does not train or fine-tune it. No training dataset, exact weights revision, or parameter count is established by this repository. | Structured prompt/context, accepted transcript or typed message, and recent text history to natural-language reply text. It phrases a locally planned response; it does not perform ECHON's emotion classification or ASR. | No local model artifact or repository-verified parameter count. | Groq OpenAI-compatible Chat Completions API; model ID defaults in [`ml/llm_responder.py`](../ml/llm_responder.py). Provider model/version is not pinned beyond the ID. | Optional in local configuration; the last recorded Azure `/status` check reported it enabled. See deployment note below. |
| Microsoft Edge TTS (`ur-PK-AsadNeural`, `ur-PK-UzmaNeural`) | Hosted neural text-to-speech service; development/evaluation speech model | External service used to generate synthetic ASR test clips; not trained or hosted by ECHON. Exact voice-model revisions are not recorded. | Urdu-English mixed text to synthetic speech audio. | No local model weights or parameter count. | `edge-tts` client package; service-side voice versions are not pinned. | Used only by [`ml/scripts/make_codeswitch_tts.py`](../ml/scripts/make_codeswitch_tts.py) to generate the synthetic `dev`/`test` ASR dataset. Not used by the application at runtime. |

### Inventory boundaries and technical notes

- The audio scaler files, [`audio_scaler.pkl`](../ml/models/audio_scaler.pkl) and [`audio_scaler_v2_combined.pkl`](../ml/models/audio_scaler_v2_combined.pkl), are fitted `StandardScaler` preprocessors, not models. Each is 1,359 bytes and expects 33 features.
- Audio features are RMS mean/std, zero-crossing-rate mean/std, pitch mean/std, spectral centroid, and 13 MFCC means plus 13 MFCC standard deviations. Feature definitions and 22,050 Hz training rate are in [`ml/audio_features.py`](../ml/audio_features.py).
- The text checkpoint has 28 output labels: admiration, amusement, anger, annoyance, approval, caring, confusion, curiosity, desire, disappointment, disapproval, disgust, embarrassment, excitement, fear, gratitude, grief, joy, love, nervousness, optimism, pride, realization, relief, remorse, sadness, surprise, and neutral. [`ml/text_emotion.py`](../ml/text_emotion.py) maps these to six ECHON labels using per-label thresholds and contextual rules. These mappings are not additional models, and its scores are not calibrated probabilities of a person's feelings.
- The upstream text-model card reports that its training set consists of GoEmotions plus translations into 35 languages, including Urdu. This establishes translated-language coverage, not native Roman Urdu training or reliable code-switch performance. The card's own benchmark results are upstream results and are not ECHON evaluation results.
- The text-model card says its translations were generated using Qwen3.8-27B. That model was used upstream to build the pretrained model's training corpus; ECHON does not load or call it, so it is not counted as an ECHON model or service.
- The fusion system in [`ml/fusion.py`](../ml/fusion.py) is fixed-weight score combination, not a trained multimodal model. Its base weights are 0.60 audio and 0.40 text; audio contribution is multiplied by audio reliability, then available modality weights are normalized. The code explicitly marks fused scores as uncalibrated.
- Dialogue, medical intent, language identification, transcription-uncertainty handling, and response planning are code-based rules and heuristics, not separate trained models.
- A `j-hartmann/emotion-english-distilroberta-base` model was present in the workstation's Hugging Face cache, but no current source-code load reference was found. It is therefore not counted as used by ECHON. Likewise, imports that are unused by a script do not create a model entry.
- Model-cache byte sizes and snapshot hashes describe this local audit environment, not the deployed container. Whisper and Hugging Face model revisions are not pinned in the application code.

### Production and deployment status

On 14 December 2026 the backend loaded the combined audio classifier, Whisper small, and the text classifier. `vad_filter=True` makes faster-whisper use its packaged Silero VAD asset. Groq is opt-in in local configuration and falls back to the local planner when disabled, unavailable, rate-limited, or invalid.

The last recorded deployment verification is documented in [`ECHON_conversation_quality_and_bidi_report.md`](ECHON_conversation_quality_and_bidi_report.md): on 2026-12-14, Azure revision `echon-api--groq12132159` received 100% traffic and `/status` reported Groq enabled with `openai/gpt-oss-120b`. The deployed image source tag was `57720fa1746bea06f2f0b9fb101045ea0a6ac3e7`, which predates the current local application commit `8f8c519`. Thus this inventory describes the current local source; it does **not** claim that the latest local application changes are deployed. The exact deployed local checkpoint revisions were not verified.

## Evaluation methodology and results

### Audio emotion classifier

The primary saved audio report is [`ml/reports/audio_eval.json`](../ml/reports/audio_eval.json), with a corresponding log at [`ml/reports/audio_eval.log`](../ml/reports/audio_eval.log). Its six-fold `GroupKFold` splits are grouped by actor. Each fold fits a temporary scaler and Random Forest; predictions are out-of-fold by speaker. The final saved combined checkpoint was then fit on all 4,056 feature rows. Consequently, these are results for the fold-fitted training procedure, **not an evaluation of the already-saved final checkpoint on unseen data**.

| Evaluation | Samples | Accuracy | Macro-F1 | Additional saved metrics |
|---|---:|---:|---:|---|
| Pooled six-fold speaker-grouped CV | 4,056 | 0.350 | 0.344 | Mean training accuracy 1.000. |
| English portion of CV | 1,056 | 0.481 | 0.458 | Majority baseline 0.182; speaker accuracy range 0.250–0.750. |
| Urdu portion of CV | 3,000 | 0.304 | 0.296 | Majority baseline 0.167; speaker accuracy range 0.180–0.383. |
| Train English, test Urdu | 3,000 | 0.158 | 0.072 | Cross-corpus transfer. |
| Train Urdu, test English | 1,056 | 0.184 | 0.081 | Cross-corpus transfer. |
| Corpus identity probe | 4,056 | 0.983 | — | Corpus identity is highly recoverable from the features, indicating corpus/recording effects. |

Per-class F1 from the saved cross-validation report:

| Emotion | English F1 (`n=1,056`) | Urdu F1 (`n=3,000`) |
|---|---:|---:|
| angry | 0.616 | 0.571 |
| disgust | 0.521 | 0.205 |
| fearful | 0.520 | 0.212 |
| happy | 0.400 | 0.205 |
| neutral | 0.260 | 0.291 |
| sad | 0.430 | 0.293 |

The report also evaluates 115 UrduSER clips with the fold model that held each clip's speaker out. Training-path features produced accuracy 0.209 / macro-F1 0.199; a 10 dB noise condition produced 0.130 / 0.055. Its `serve_48k` condition produced 0.191 / 0.173, but this tests the earlier native-48-kHz feature mismatch; current feature extraction resamples to the 22,050 Hz training rate. These are condition checks, not a separate final-checkpoint test.

The saved reports do not contain a confusion matrix for the combined model. A matrix cannot be recovered from aggregate metrics alone. Recreating it from the speaker-grouped procedure would fit fold models again; that was deliberately not done for this audit. No clean held-out partition is available to evaluate the final saved combined artifact without training-data leakage.

### Text emotion classifier

The new retrospective text evaluation uses the **current cached pretrained model and current `classify_text()` code**, on `ml/data/eval/text_eval_heldout.csv`. It made predictions only; it did not call `fit()` or update any weights. Sixty examples were scored (30 code-switched and 30 Roman Urdu). Three unsupported-language examples and two rows marked `lid_edge` were excluded from emotion scoring. This is a small, author-written set, not independent real-world validation.

| Metric | Result |
|---|---:|
| Accuracy | 0.5500 |
| Macro precision / recall / F1 | 0.7339 / 0.5500 / 0.5292 |
| Weighted precision / recall / F1 | 0.7339 / 0.5500 / 0.5292 |

| ECHON emotion | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| angry | 0.5833 | 0.7000 | 0.6364 | 10 |
| disgust | 1.0000 | 0.1000 | 0.1818 | 10 |
| fearful | 1.0000 | 0.5000 | 0.6667 | 10 |
| happy | 0.8750 | 0.7000 | 0.7778 | 10 |
| neutral | 0.3448 | 1.0000 | 0.5128 | 10 |
| sad | 0.6000 | 0.3000 | 0.4000 | 10 |

Confusion matrix (rows = reference; columns = prediction; label order `angry`, `disgust`, `fearful`, `happy`, `neutral`, `sad`):

|  | angry | disgust | fearful | happy | neutral | sad |
|---|---:|---:|---:|---:|---:|---:|
| angry | 7 | 0 | 0 | 1 | 2 | 0 |
| disgust | 2 | 1 | 0 | 0 | 6 | 1 |
| fearful | 1 | 0 | 5 | 0 | 3 | 1 |
| happy | 1 | 0 | 0 | 7 | 2 | 0 |
| neutral | 0 | 0 | 0 | 0 | 10 | 0 |
| sad | 1 | 0 | 0 | 0 | 6 | 3 |

The detailed output, including class metrics, confusion matrix, sample counts, model ID, and the dataset caveat, is saved at [`ml/reports/model_inventory_text_heldout.json`](../ml/reports/model_inventory_text_heldout.json).

Other saved text results must be interpreted in their original context:

- [`ml/reports/text_eval_v3_after_heldout.json`](../ml/reports/text_eval_v3_after_heldout.json) reports deployed-rule emotion accuracy/macro-F1 of 0.633/0.623 on 30 code-switched examples and 0.467/0.432 on 30 Roman Urdu examples. It is another author-written regression set, not a naturalistic benchmark.
- [`ml/reports/text_eval_v3_after.json`](../ml/reports/text_eval_v3_after.json) evaluates the development author set and reports language identification and emotion results by language. The 133-row set is not a held-out benchmark.
- The older [`ml/reports/text_eval_baseline.json`](../ml/reports/text_eval_baseline.json) reports 0.226 accuracy and 0.178 macro-F1 for threshold-normalized text classification on 3,000 UrduSER transcripts. Labels describe acted vocal emotion, not necessarily emotion expressed by the transcript's words. It is a historical, difficult/noisy text experiment, not an independent conversational-text test.

The old UrduSER text baseline includes this saved confusion matrix (rows = acted-emotion reference; columns = predicted emotion; same six-label order):

|  | angry | disgust | fearful | happy | neutral | sad |
|---|---:|---:|---:|---:|---:|---:|
| angry | 100 | 0 | 4 | 20 | 354 | 22 |
| disgust | 126 | 0 | 5 | 23 | 327 | 19 |
| fearful | 99 | 2 | 8 | 37 | 308 | 46 |
| happy | 28 | 0 | 2 | 124 | 338 | 8 |
| neutral | 53 | 0 | 3 | 65 | 362 | 17 |
| sad | 71 | 1 | 7 | 45 | 293 | 83 |

This historical matrix belongs to the old threshold-normalized experiment. Do not treat it as the confusion matrix for the current text analysis pipeline.

### Speech recognition: Whisper small and medium

Existing ASR reports contain verified references and word-/character-error calculations. The main test report is [`ml/reports/asr_codeswitch_test.json`](../ml/reports/asr_codeswitch_test.json). It contains 32 synthetic mixed-language test clips from two Microsoft Edge Urdu voices, 12 English RAVDESS clips, and 14 UrduSER Urdu clips. The synthetic set is clean TTS and is not real-world validation. The English RAVDESS clips repeat a small set of statements. Real mixed speech in the repository has no verified transcript and is not scored.

| Model and decode path | Category / samples | WER | CER | Other relevant result |
|---|---|---:|---:|---|
| Whisper small, automatic (`S0_auto`) | English, 12 | 0.000 | 0.000 | 0% withheld. |
| Whisper small, automatic (`S0_auto`) | Urdu, 14 | 0.641 | 0.453 | 21.4% withheld. |
| Whisper small, automatic (`S0_auto`) | Synthetic mixed, 32 | 1.000 | 1.000 | 100% withheld by the supported-language policy. |
| Whisper small, user-selected Urdu with code-switch prompt (`S2_ur_codeswitch`) | Synthetic mixed, 32 | 0.240 | 0.218 | English preservation 0.401; Urdu preservation 0.892; script-correct rate 0.531. |
| Whisper medium, user-selected Urdu with code-switch prompt | Synthetic mixed, 32 | 0.134 | 0.107 | English preservation 0.682; Urdu preservation 0.928; script-correct rate 0.812. Evaluation-only; not the production selection. |
| Whisper small, user-selected Urdu with code-switch prompt | Urdu, 14 | 0.543 | 0.300 | — |
| Whisper medium, user-selected Urdu with code-switch prompt | Urdu, 14 | 0.398 | 0.222 | — |

The prompt comparison in [`ml/reports/asr_codeswitch_prompt_selection.json`](../ml/reports/asr_codeswitch_prompt_selection.json) was selected using the development split. The test report distinguishes automatic mode from the explicit user-selected Urdu/mixed decode path. Do not present the better prompted results as automatic-mode accuracy.

[`ml/reports/whisper_language_eval.json`](../ml/reports/whisper_language_eval.json) and [`ml/reports/whisper_deployed_prompt_eval.json`](../ml/reports/whisper_deployed_prompt_eval.json) preserve additional language-detection, CER/WER, script, latency, and decoding comparisons. These reports are historical local evaluation outputs; their model revisions and run dates are not pinned in the JSON. No new ASR run was needed for this audit because the saved reports include predictions and verified references.

### Silero VAD

The active transcription path enables faster-whisper's `vad_filter=True`; the configured `min_silence_duration_ms` is 500. In the installed faster-whisper 1.2.1 package this loads `silero_vad_v6.onnx`; the default speech threshold is 0.5. VAD identifies speech regions to filter/split audio. It does not classify emotion. The repository has no labeled speech-frame output, precision/recall, false-positive/negative rate, or other VAD performance evaluation, so a VAD accuracy score is **unavailable**.

### Multimodal fusion

The available paired labeled set is UrduSER: 3,000 audio clips, their reference transcripts, and acted emotion labels. The saved fusion reports use speaker-held-out audio fold models, but the text branch reads the **reference transcript**, not Whisper's potentially erroneous transcript. These are paired-modality development results, not an evaluation of the complete deployed audio-to-transcript-to-fusion chain or the final saved audio checkpoint.

| Saved report / method | Audio weight | Samples | Accuracy | Macro-F1 | Context |
|---|---:|---:|---:|---:|---|
| [`fusion_paired_eval.json`](../ml/reports/fusion_paired_eval.json), `S2` fixed-weight result | 0.60 | 3,000 | 0.297 | 0.240 | Text scores from `classify_text()` on reference transcripts. |
| Same report, text-only comparison | 0.00 | 3,000 | 0.226 | 0.178 | Same UrduSER acted-label caveat. |
| Same report, audio-only comparison | 1.00 | 3,000 | 0.304 | 0.296 | Speaker-held-out fold audio predictions. |
| [`fusion_reliability_eval.json`](../ml/reports/fusion_reliability_eval.json), `current` variant | 0.60 | 3,000 | 0.301 | 0.240 | Uses `analyze_text()` and is a separate saved experiment; do not merge its result with the prior row. |
| Same report, audio-only comparison | 1.00 | 3,000 | 0.304 | 0.296 | — |

These reports do not contain confusion matrices. Because the audio predictions were generated by fold-fitted models, recomputing those historical results would require fitting models; that was not done. There is no saved end-to-end evaluation using Whisper-generated text and the final all-data audio checkpoint on unseen speakers. Fused scores are not calibrated probabilities.

### Groq LLM

ECHON calls Groq's OpenAI-compatible chat-completions API with model ID `openai/gpt-oss-120b`. The local planner chooses the response intent/strategy first; the LLM writes permitted wording. The current prompt covers casual conversation, context retention, correction handling, proportionate everyday health advice, emergency language, and script/language restrictions. Fixed crisis, urgent-medical, unsupported/uncertain-language, empty, and unclear-transcript replies bypass Groq. Invalid output, errors, and rate limits fall back to the local planner. API keys are supplied through environment/secret configuration and are not included here.

The saved [`ml/reports/response_quality_after_groq.json`](../ml/reports/response_quality_after_groq.json) contains small checklist-based conversation results:

| Split | Turns | Need match | Invented detail | Exaggeration | Correction acknowledgement | Median latency |
|---|---:|---:|---:|---:|---:|---:|
| Dev | 20 | 0.950 | 0.000 | 0.000 | 0.500 | 750.3 ms |
| Held-out | 16 | 0.875 | 0.000 | 0.062 | 1.000 | 433.9 ms |

All turns in those recorded runs were reported as Groq-sourced. This is a small author-rated conversational checklist, not a model benchmark, factuality guarantee, or general response-quality estimate. The evaluation JSON does not record an exact run date.

### Other saved system-quality and latency measurements

These are useful evidence about ECHON's rule-based and application behavior, but they are not standalone model accuracy:

- [`ml/reports/local_engine_v6.json`](../ml/reports/local_engine_v6.json) contains a 73-turn local conversation evaluation. Its manually rated replies average 1.55/2 quality (good 0.644, unmet 0.096, misread 0.014); automatic act accuracy is 0.836 and function match is 0.945. The recorded local response latency is median 31.6 ms, p95 36.3 ms, max 48.1 ms. These are small, authored conversation tests, not user-population measurements.
- [`ml/reports/text_context_eval_v3_after.json`](../ml/reports/text_context_eval_v3_after.json) evaluates 48 author-written contextual messages: language accuracy 0.958 and acceptable-emotion accuracy 0.812. Its annotations and categories are regression checks, not independent validation.
- [`ml/reports/conversation_eval_v3_after_heldout.json`](../ml/reports/conversation_eval_v3_after_heldout.json) checks 20 messages and three conversations on another small authored set. Its perfect scores on some measures should not be generalized beyond that set.
- [`ml/reports/parallel_benchmark_comparison.json`](../ml/reports/parallel_benchmark_comparison.json) measures whole-request parallel processing, not a model in isolation. Outputs matched in all cases; parallel processing was 1.097x for the short case, 1.108x for medium, and 0.615x for long (slower than sequential).
- [`ml/reports/speech_samples_eval.json`](../ml/reports/speech_samples_eval.json) explicitly has no verified reference transcripts; it is qualitative and cannot support WER/CER. `disagreement_eval.json` and `integration_check.json` similarly measure rule/fusion behavior rather than standalone model performance.

## Metric availability and gaps

| Model / metric | Evidence available | Recalculable from current evidence? | Status and caveat |
|---|---|---|---|
| Combined audio: accuracy, macro-F1, per-class F1 | `audio_eval.json` | Existing aggregate metrics are available; a new confusion matrix requires running fold fitting. | Speaker-grouped CV results exist; final saved artifact has no clean held-out set. Precision, recall, weighted-F1, and its confusion matrix are not saved. |
| Legacy audio model: test metrics and confusion matrix | No verified report for this artifact. | Not without a valid split and model fitting or new held-out data. | Unavailable. Training rows cannot be reused as test performance. |
| Text emotion: per-class precision/recall/F1 and confusion matrix | New `model_inventory_text_heldout.json`; older UrduSER baseline also has a saved confusion matrix. | Yes, using the existing held-out CSV and pretrained model without fitting. | Newly recalculated on a small author-written set; not real-world validation. |
| Whisper: WER/CER and timing | `asr_codeswitch_test.json`, `asr_codeswitch_dev.json`, `whisper_language_eval.json`, `whisper_deployed_prompt_eval.json` | Yes, where references are verified; no fitting required. | Existing results are small, split-specific, partly synthetic/acted. Unreferenced real recordings cannot be scored. |
| Silero VAD: precision/recall or frame-level accuracy | No labeled speech-frame report found. | Not from the current reports. | Unavailable; no emotion-classification metric applies. |
| Fusion: accuracy and macro-F1 | `fusion_paired_eval.json`, `fusion_reliability_eval.json` | Existing aggregate metrics are available. Reproducing OOF audio predictions requires fold fitting. | Historical paired UrduSER results use reference text and fold-fitted audio models; no end-to-end deployed-chain or saved confusion matrix. |
| Groq LLM: response quality and latency | `response_quality_after_groq.json` and supporting rows | Existing checklist summaries and recorded timings are available. | Small author-rated set; no standard accuracy, precision, recall, F1, or confusion matrix exists. |

## Reproduction and safe evaluation commands

Run commands from the repository root in the existing virtual environment. The first command performs pretrained text inference only and writes to a new filename; it does not train or overwrite the saved inventory output:

```powershell
venv\Scripts\python.exe ml\scripts\eval_text_emotion.py `
  --eval-csv ml\data\eval\text_eval_heldout.csv `
  --skip-urduser `
  --label inventory_retrospective `
  --out ml\reports\model_inventory_text_eval_repeat.json
```

The command reproduces the script's held-out language and per-language emotion summaries. The detailed retrospective scores and confusion matrix from this audit are preserved in [`ml/reports/model_inventory_text_heldout.json`](../ml/reports/model_inventory_text_heldout.json).

Whisper inference can be repeated without model fitting. The label creates a separate report file rather than replacing the existing test output:

```powershell
venv\Scripts\python.exe ml\scripts\eval_codeswitch_asr.py `
  --split test `
  --strategies S0_auto,S2_ur_codeswitch `
  --label inventory_repeat
```

Do **not** run `train_model.py`, `train_model_combined.py`, `eval_audio_model.py`, `eval_fusion_paired.py`, or `eval_fusion_reliability.py` merely to reproduce the historical audio/fusion metrics under this no-retraining audit: those procedures call `.fit()` for fold models and may write default report paths. Their existing saved outputs are the evidence used here.

## Evidence files reviewed

### Source, model loading, configuration, and data

- [`backend/pipeline.py`](../backend/pipeline.py)
- [`ml/audio_features.py`](../ml/audio_features.py)
- [`ml/text_emotion.py`](../ml/text_emotion.py)
- [`ml/fusion.py`](../ml/fusion.py)
- [`ml/whisper_codeswitch.py`](../ml/whisper_codeswitch.py)
- [`ml/llm_responder.py`](../ml/llm_responder.py)
- [`ml/scripts/train_model.py`](../ml/scripts/train_model.py)
- [`ml/scripts/train_model_combined.py`](../ml/scripts/train_model_combined.py)
- [`ml/scripts/eval_audio_model.py`](../ml/scripts/eval_audio_model.py)
- [`ml/scripts/eval_text_emotion.py`](../ml/scripts/eval_text_emotion.py)
- [`ml/scripts/eval_whisper_language.py`](../ml/scripts/eval_whisper_language.py)
- [`ml/scripts/eval_codeswitch_asr.py`](../ml/scripts/eval_codeswitch_asr.py)
- [`ml/scripts/eval_fusion_paired.py`](../ml/scripts/eval_fusion_paired.py)
- [`ml/scripts/eval_fusion_reliability.py`](../ml/scripts/eval_fusion_reliability.py)
- [`ml/scripts/make_codeswitch_tts.py`](../ml/scripts/make_codeswitch_tts.py)
- [`ml/scripts/full_pipeline.py`](../ml/scripts/full_pipeline.py)
- [`ml/models/audio_emotion_model.pkl`](../ml/models/audio_emotion_model.pkl)
- [`ml/models/audio_emotion_model_v2_combined.pkl`](../ml/models/audio_emotion_model_v2_combined.pkl)
- [`ml/data/features_combined.csv`](../ml/data/features_combined.csv)
- [`ml/data/eval/text_eval_heldout.csv`](../ml/data/eval/text_eval_heldout.csv)
- [`ml/data/eval/asr_codeswitch/README.md`](../ml/data/eval/asr_codeswitch/README.md)
- [`deploy/huggingface/requirements.txt`](../deploy/huggingface/requirements.txt)
- [`DATASETS.md`](DATASETS.md)
- [`MODELS_AND_AI.md`](MODELS_AND_AI.md)

### Saved evaluation outputs

- Audio: [`audio_eval.json`](../ml/reports/audio_eval.json), [`audio_eval.log`](../ml/reports/audio_eval.log)
- Text: [`text_eval_baseline.json`](../ml/reports/text_eval_baseline.json), [`text_eval_v3_after.json`](../ml/reports/text_eval_v3_after.json), [`text_eval_v3_after_heldout.json`](../ml/reports/text_eval_v3_after_heldout.json), and the newly generated [`model_inventory_text_heldout.json`](../ml/reports/model_inventory_text_heldout.json)
- ASR: [`asr_codeswitch_dev.json`](../ml/reports/asr_codeswitch_dev.json), [`asr_codeswitch_test.json`](../ml/reports/asr_codeswitch_test.json), [`asr_codeswitch_prompt_selection.json`](../ml/reports/asr_codeswitch_prompt_selection.json), [`whisper_language_eval.json`](../ml/reports/whisper_language_eval.json), [`whisper_deployed_prompt_eval.json`](../ml/reports/whisper_deployed_prompt_eval.json)
- Fusion: [`fusion_paired_eval.json`](../ml/reports/fusion_paired_eval.json), [`fusion_reliability_eval.json`](../ml/reports/fusion_reliability_eval.json)
- LLM response checklist: [`response_quality_after_groq.json`](../ml/reports/response_quality_after_groq.json)
- Other application-level evidence: [`local_engine_v6.json`](../ml/reports/local_engine_v6.json), [`text_context_eval_v3_after.json`](../ml/reports/text_context_eval_v3_after.json), [`conversation_eval_v3_after_heldout.json`](../ml/reports/conversation_eval_v3_after_heldout.json), [`parallel_benchmark_comparison.json`](../ml/reports/parallel_benchmark_comparison.json), [`speech_samples_eval.json`](../ml/reports/speech_samples_eval.json), [`disagreement_eval.json`](../ml/reports/disagreement_eval.json), [`integration_check.json`](../ml/reports/integration_check.json)
- Deployment record: [`ECHON_conversation_quality_and_bidi_report.md`](ECHON_conversation_quality_and_bidi_report.md)

## Audit actions and limitations

- No model was retrained, fine-tuned, replaced, or overwritten. No training or model-conversion script was run. The only fresh model evaluation was text inference on the existing held-out set, with no fitting.
- A new report-specific output, [`ml/reports/model_inventory_text_heldout.json`](../ml/reports/model_inventory_text_heldout.json), stores that inference evaluation. No existing evaluation report was overwritten.
- No application code, frontend, backend, configuration, dataset, or model weights were modified for this inventory. The only new files for this task are this Markdown report and the report-specific JSON output.
- Remaining evidence gaps: clean unseen-speaker evaluation of the final saved audio checkpoint; verified legacy-audio metrics; current deployed local checkpoint revisions; real-world, manually verified mixed-language ASR references; labeled VAD evaluation; and end-to-end fusion metrics using Whisper-generated transcripts.
