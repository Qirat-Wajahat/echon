# Models and AI components

## Current models at a glance (December 2026)

| What it does | Model | Where it runs | Measured on people or photos it never saw |
|---|---|---|---|
| Words to emotion | `Horizon-Labs/multilingual-emotions-small` | Backend | see [the multimodal upgrade report](ECHON_multimodal_upgrade.md) |
| Words to finer feelings | the same model's fine labels plus the user's own words, `ml/feelings.py` | Backend | 52% to 97% right per feeling on unseen English comments |
| Voice to emotion | Whisper-small encoder embedding + linear classifier, `ml/models/voice_emotion_head.npz` | Backend | 44.7% Urdu, 63.9% RAVDESS, 65.2% CREMA-D (six emotions; guessing is 17%) |
| Face to expression | MediaPipe Face Landmarker + one-hidden-layer network, `frontend/js/face-model.json` | The user's browser | 73.0% on RAF-DB test photos, 58.2% on FER2013 |
| Combining them | Weighted, confidence-balanced fusion, `ml/fusion.py` | Backend | see the upgrade report |
| Urdu speech to text | `whisper-small-urdu-fyp-v5` (Apache-2.0), Whisper small trained further on Urdu | Backend | 25.3% of words wrong on 120 UrduSER recordings; 48.0% with plain Whisper small |
| Other speech to text, and language detection | faster-whisper `small` (or Groq Whisper for chosen English and mixed speech) | Backend | see the speech-recognition report |
| Writing replies | Groq `openai/gpt-oss-120b`, or ECHON's own planner | Groq / backend | not scored |
| Speaking replies | Kokoro-82M (Apache-2.0) with a blend of its voices, `ml/speaking_voice.py` | Backend | understood by Whisper; not rated by listeners |

The sections below describe the parts that have not changed, and the earlier audio model for reference.

## Inventory summary (before the December 2026 upgrade)

Counts are by distinct model/function in the current repository inventory, not by support library or serialized scaler. The legacy Random Forest remains loaded by an example script, while the combined Random Forest is the backend's deployed audio model.

| Category | Count | Notes |
|---|---:|---|
| Models trained with project datasets | 2 | Two serialized audio Random Forest classifiers; only the combined model is used by the backend. |
| Pretrained models used without project fine-tuning | 3 | Whisper small, a multilingual text-emotion classifier, and Silero VAD used through faster-whisper's VAD filter. |
| External LLM model accessed by API | 1 | Default is `openai/gpt-oss-120b` through Groq; configurable by environment. |
| **Total model entries** | **6** | Includes the legacy audio model and implicit VAD model. Scalers and rule-based modules are not counted as models. |

The repository proves that local training scripts and model artifacts exist; it does not prove who ran each training job or when. “Project-trained” below describes the checked-in training implementation and artifacts, not independently verified authorship.

## 1. Earlier project-trained audio models

| Model/artifact | Type and training | Purpose and use | Input/output | Limitations |
|---|---|---|---|---|
| `audio_emotion_model_v2_combined.pkl` | scikit-learn `RandomForestClassifier`; 300 trees, max depth 15, random state 42. Trained by `ml/scripts/train_model_combined.py` on combined RAVDESS and UrduSER features. | **Replaced** by `voice_emotion_head.npz` and no longer loaded by the backend. | 33 scaled acoustic features per 3-second window; class scores for `angry`, `disgust`, `fearful`, `happy`, `neutral`, `sad`. Window scores are averaged. | Six-fold actor-grouped validation is implemented; final artifact is fit on all combined rows, not a held-out test split. Existing evaluation shows weak generalization and corpus effects. Its `predict_proba` outputs are not calibrated probabilities of a person's emotion. |
| `audio_emotion_model.pkl` | scikit-learn `RandomForestClassifier`; trained by `ml/scripts/train_model.py` on RAVDESS features. The script's original label mapping includes eight classes. | Legacy/example inference artifact loaded by `ml/scripts/full_pipeline.py`; it is not loaded by the current FastAPI pipeline. | Same 33-feature representation; RAVDESS emotion classes from the training feature CSV, including `calm` and `surprised` in addition to shared labels. | Not the active backend model. The checked-in evaluation report documents cross-speaker/corpus limitations for the feature/model approach. |

The corresponding `audio_scaler*.pkl` files are fitted `StandardScaler` preprocessors, not separate emotion models. The deployed model/scaler feature counts and class schema are checked at backend startup.

## 2. Pretrained models

| Model | Type/source | Responsibility | Input/output and use | Important limitations |
|---|---|---|---|---|
| faster-whisper model `small` | Pretrained multilingual Whisper speech-recognition model, loaded through `faster_whisper.WhisperModel` with CPU and `int8` compute in `backend/pipeline.py`. The exact model revision is not pinned in the repository. | Speech-to-text and automatic spoken-language detection for the audio route. | Audio decoded at 16 kHz; returns transcript segments, language metadata, and confidence-related metadata. VAD filtering is enabled. | The code only accepts automatic English/Urdu detections; other or low-supported-probability results are withheld. Urdu speech can be classified as uncertain. User-selected `en`/`ur` forces decoding but does not independently verify the language. |
| `Horizon-Labs/multilingual-emotions-small` | Pretrained multilingual text-classification model invoked using the Hugging Face Transformers `pipeline`. The source module describes it as mmBERT-small; this project does not train or fine-tune it. | Estimates emotion from accepted text or transcription. | Text input, whole-message and selected clause calls; its 28 GoEmotions labels are mapped into six ECHON categories. | Urdu support derives from machine-translated training data; no native Roman Urdu fine-tuning is performed. Scores are not calibrated, and sarcasm, negation, and code-switching remain difficult. Roman Urdu transliteration is a lexicon-based input preparation workaround. |
| Silero VAD (dependency asset) | Pretrained voice activity detection model used implicitly by faster-whisper when `vad_filter=True`. Its ONNX asset is supplied by the installed faster-whisper package, not stored as a separate project model. | Filters non-speech/silent regions during transcription. It is not an emotion classifier or a user-visible output model. | Audio frames to speech-region filtering as part of faster-whisper decoding. | The project does not pin the faster-whisper version or VAD asset revision, so the exact bundled revision is not declared. |

### Text label mapping

The text classifier produces GoEmotions label scores. `ml/text_emotion.py` maps these into `angry`, `disgust`, `fearful`, `happy`, `neutral`, and `sad` using per-label thresholds. Approval, optimism, caring, and desire are also retained as acceptance/hope/care/wish signals and contribute only half-weight evidence to neutral. Surprise-family labels map to neutral. These decisions are code-side mapping and threshold logic, not additional models.

## 3. External LLM

| Model | Provider and mode | Responsibility | Input/output | Limits |
|---|---|---|---|---|
| `openai/gpt-oss-120b` (default) | Called at Groq's OpenAI-compatible chat-completions endpoint from `ml/llm_responder.py` using `httpx`. Enabled only when `ECHON_LLM_ENABLED=1` and a Groq key is present. `ECHON_LLM_MODEL` can override the model ID. | Optional wording for the local planner's strategy. The prompt directs natural casual conversation, context retention without invented events, proportionate everyday health advice, no diagnosis, and urgent-help guidance. The LLM does not classify emotion or perform speech recognition. | Receives the typed message or accepted transcript, recent conversation turns, requested reply language, structured analysis, and planner instruction. Replies are validated for language/script, emptiness, and length. `response_generation` records whether `path` is `llm` or `planner`, the `provider_outcome`, validation result, and fallback reason. | Requires network access and sends message/history/analysis to Groq when enabled. Crisis, urgent-medical, empty, unsupported/uncertain-language, and unclear-transcript replies bypass it. Errors, invalid replies, and rate limits fall back to the planner. Tests are mocked locally; live production evidence is reported separately in [the current implementation report](ECHON_conversation_quality_and_bidi_report.md). |

## 4. Rule-based and non-ML processing

These are important parts of ECHON but are not separate ML models:

- **Audio feature extraction and quality gates** in `ml/audio_features.py`: librosa calculations, pitch estimation, fixed thresholds, and reliability flags.
- **Language and script identification** in `ml/language_id.py`, `ml/roman_urdu.py`, and `ml/urdu_text.py`: script counting, clause splitting, lexical evidence, Urdu normalization, and dictionary transliteration.
- **Mixed-script word recovery** in `ml/mixed_script.py`: exact word-form tables and context rules.
- **Fusion** in `ml/fusion.py`: fixed baseline weights for voice, words and (camera on) face, confidence balancing, reliability adjustment, and Jensen–Shannon-based disagreement strength; no learned fusion model.
- **Disagreement interpretation** in `ml/disagreement.py`: valence mapping, confidence/quality thresholds, and clarification memory.
- **Dialogue and intent analysis** in `ml/dialogue.py` and `ml/conversation_intent.py`: rule-based conversational acts, relation to prior turns, social moves, and bounded intent categories.
- **Conversation-state tracking** in `ml/dialogue_state.py`: topic extraction, recent bot move, emotional thread, follow-up state, and pending-question context.
- **Curated advice** in `ml/advice_library.py`: shared advice-request cues and topic-specific, non-clinical guidance for the local planner.
- **Reply planner** in `ml/responses.py`: crisis/advice/question patterns, topic words, history rules, and multilingual phrase banks.

These components support a conversation prototype. ECHON's emotion outputs must not be used as diagnosis or as proof of a user's internal state.

## Evidence and evaluation

Audio evaluation uses six-fold group validation by actor on combined features. The checked-in `ml/reports/audio_eval.json` reports 0.344 overall macro-F1, 0.296 Urdu macro-F1, and 0.458 English macro-F1 for that evaluation procedure. Those are reported experiment results, not guaranteed runtime accuracy. More dataset and split details are in [Datasets](DATASETS.md).

`ml/scripts/evaluate_calibration.py` evaluates calibration diagnostics for the audio classifier. This does not make the deployed scores calibrated; paired multimodal calibration is still not validated.
