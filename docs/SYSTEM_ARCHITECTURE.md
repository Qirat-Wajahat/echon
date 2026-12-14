# ECHON system architecture

## Overview

ECHON is a static browser frontend plus a Python FastAPI backend. The frontend calls the backend over HTTP on localhost. Model loading and inference happen in the Python process; there is no database or frontend build system. The optional Groq chat-completions API is the only external runtime inference service.

```mermaid
flowchart LR
    Browser["Browser UI<br/>HTML, CSS, JavaScript"]
    LocalHistory["Browser localStorage<br/>messages and history"]
    API["FastAPI<br/>backend/main.py"]
    Upload["Validate upload<br/>FFmpeg to WAV"]
    Audio["Audio quality + 33 features<br/>Random Forest + scaler"]
    ASR["faster-whisper small<br/>transcription + language decision"]
    Recover["Conservative mixed-script<br/>English-word recovery"]
    Language["Language and clause handling<br/>language_id / roman_urdu / urdu_text"]
    Text["Hugging Face text classifier<br/>6 shared emotion scores"]
    Fusion["Reliability-adjusted fusion<br/>ml/fusion.py"]
    Disagree["Disagreement interpretation<br/>ml/disagreement.py"]
    Dialogue["Dialogue acts and intent<br/>ml/dialogue.py<br/>ml/conversation_intent.py"]
    State["Conversation state and topic<br/>ml/dialogue_state.py"]
    Advice["Curated advice library<br/>ml/advice_library.py"]
    Planner["Local response planner<br/>ml/responses.py"]
    LLM["Optional Groq API<br/>gpt-oss-120b"]
    Result["JSON analysis and reply"]

    Browser <--> LocalHistory
    Browser -->|"POST /analyze (multipart)"| API
    Browser -->|"POST /chat (JSON)"| API
    API --> Upload --> Audio
    Upload --> ASR --> Recover --> Language --> Text
    Audio --> Fusion
    Text --> Fusion
    Fusion --> Disagree
    Text --> Dialogue --> State --> Planner
    State --> Advice
    Disagree --> Planner
    Planner -->|"strategy + structured context"| LLM
    LLM -->|"valid generated wording, if enabled"| Result
    Planner -->|"when disabled, skipped, or invalid"| Result
    Result --> API --> Browser
```

## Components and responsibilities

| Component | Responsibility |
|---|---|
| `frontend/index.html`, `frontend/css/style.css`, `frontend/js/app.js`, `frontend/js/bidi.js` | Microphone and text UI, local conversation list, request construction, and transcript/analysis rendering. `bidi.js` assigns direction per line and isolates opposite-direction runs with `<bdi>`; it escapes rather than rewrites message text. Conversations are stored in browser `localStorage`; audio object URLs are kept only in the current page session for retry/playback. |
| `backend/main.py` | FastAPI app, CORS allow-list, request IDs, validation, history limits, audio upload conversion, error responses, `/status`, and HTTP endpoints. Uploads are deleted from the backend temporary directory in a `finally` block. |
| `backend/pipeline.py` | Loads the deployed audio classifier/scaler, Whisper model, and text classifier at server startup. Coordinates audio analysis, transcription, text analysis, fusion, disagreement interpretation, and reply generation. |
| `ml/audio_features.py` | Audio quality checks and 33 feature extraction: RMS and zero-crossing statistics, pitch statistics, spectral centroid, and 13 MFCC means and standard deviations. Inference uses 3-second windows with 1.5-second hops at 22,050 Hz. |
| `ml/language_id.py`, `ml/roman_urdu.py`, `ml/urdu_text.py` | Clause-level language labels, script detection, Urdu normalization, Roman Urdu lexical evidence, and classifier-only Roman Urdu transliteration. |
| `ml/mixed_script.py` | Restores a small set of exact English words that Whisper may have written in Urdu script, only when confidence and local context rules permit it. This is not a general transliterator or translator. |
| `ml/text_emotion.py` | Runs the pretrained multilingual text classifier, maps its outputs into the six shared emotions, handles clauses, and retains appraisal signals such as hope and acceptance. |
| `ml/fusion.py` | Normalizes available modality scores and applies fixed baseline weights, reducing the audio weight according to audio reliability. Also reports whether the top audio/text labels differ. |
| `ml/disagreement.py` | Decides whether a detected difference is meaningful by valence and reliable enough to mention; uses short conversation history to avoid repeating a clarification. |
| `ml/dialogue.py`, `ml/conversation_intent.py`, `ml/small_talk.py` | Identify conversational acts and rule-based intents, including small talk, activities, jokes, waiting/arrival, mild symptoms, urgent-symptom patterns, corrections, and support. These are pattern rules, not general intent or medical classifiers. |
| `ml/dialogue_state.py` | Tracks the active topic, recent bot move, emotional thread, pending questions, and follow-up context across bounded conversation history. |
| `ml/advice_library.py` | Supplies shared advice-request patterns and curated, topic-specific local guidance in supported reply styles. |
| `ml/responses.py` | Deterministic intent/topic/emotion response planner, phrase-bank renderer, and local crisis/unsupported-language responses. |
| `ml/llm_responder.py` | Optional Groq client, conversation and medical-safety prompt, structured context, reply script/length validation, sanitized provider diagnostics, rate-limit pause, and fallback to the planner response. Fixed crisis, urgent-medical, empty, unsupported-language, uncertain-language, and unclear-transcript replies bypass Groq. |

## API endpoints

All endpoints are defined in `backend/main.py`.

| Method and path | Request | Purpose |
|---|---|---|
| `GET /` | None | Health-style response indicating the API is running. |
| `GET /status` | None | Returns whether Groq replies are enabled and the active model name when enabled. Does not expose credentials. |
| `POST /analyze` | `multipart/form-data`: `file` (audio), optional JSON-string `history`, optional `spoken_language` (`en` or `ur`) | Converts and analyzes a recording. Automatic language detection is used when the language is omitted or invalid. |
| `POST /chat` | JSON: `{"message": "...", "history": [...]}` | Analyzes typed text without an audio model or transcription step. |

History is validated and bounded: at most 10 recent turns, with per-field character limits. Requests include an `X-Request-ID`. Errors use an `error` object containing a code, message, and request ID.

`/analyze` accepts listed audio MIME types and suffixes, limits upload size to 10 MiB and recording length to 60 seconds, and runs FFmpeg conversion with a timeout. The exact accepted formats and limits are enforced in `backend/main.py`.

## Data movement and model boundaries

For audio, the decoded WAV feeds two sequential branches: acoustic emotion analysis and speech transcription. A transcript that fails the language/script policy is withheld from the text classifier; the acoustic branch can still yield a result. For accepted transcripts, the text branch performs language-aware preparation and classification. Both modality scores flow into fusion; their label difference is then interpreted separately before choosing a response.

Typed text bypasses upload conversion, audio features, audio classification, and speech recognition. It enters language identification and text emotion analysis, then follows the same fusion interface (with audio absent), disagreement, and response path.

Fusion scores are explicitly identified by the code as uncalibrated model scores. They must not be interpreted as probabilities that the user experiences an emotion. The response layer falls back locally whenever the LLM is disabled, unavailable, disallowed for that strategy/language, rate-limited, or returns invalid wording.

### Safety, uncertainty, and provider diagnostics

For typed input, there is no speech-transcription uncertainty flag. For voice input, `backend/pipeline.py::transcript_is_uncertain()` treats a non-empty transcript as unclear when its speech-confidence estimate is below `0.5`, or at least half of its Whisper segments are uncertain. The confidence estimate is the mean of `1 - no_speech_prob`; a segment is uncertain when `avg_logprob < -1.0` or `no_speech_prob > 0.6`. The local planner asks the user to repeat or type the message rather than answering uncertain words. These are heuristics, not calibrated measures of transcript correctness.

The response planner handles its fixed crisis path first, then `medical_urgent`, then unclear transcription, before ordinary dialogue strategies. Urgent symptom recognition is keyword/pattern based and limited; its fixed guidance references 1122 in Pakistan and local emergency services elsewhere. It is not a diagnosis or comprehensive triage. Fixed safety and clarification strategies are not sent to Groq.

When Groq is used, `response_generation.path` distinguishes `llm` from `planner`; `provider_outcome: success` and `validation: passed` identify accepted provider replies. A local reply includes a fallback reason, or a `never_sent_<strategy>` reason for a deliberately local strategy. These diagnostics contain no API key or message text. Local Groq use is opt-in; production configuration and the verified deployed image are recorded in the [current conversation-quality report](ECHON_conversation_quality_and_bidi_report.md).

## Runtime and external connections

- Local runtime: browser, FastAPI, audio classifier, Whisper, and text classifier.
- Model assets: the model IDs are specified in code, but their download revisions are not pinned in a dependency lockfile.
- Optional external inference: Groq's OpenAI-compatible chat-completions endpoint. If enabled, ECHON sends the user's transcript or typed message, recent text conversation, and structured analysis. Raw audio is not sent to Groq.
- The frontend imports Google Fonts from Google's servers; this affects typography, not inference.

See [the workflow](PROJECT_WORKFLOW.md) for ordered processing steps and [setup and usage](SETUP_AND_USAGE.md) for configuration.
