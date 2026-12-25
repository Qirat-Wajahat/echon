# ECHON

ECHON is a companion you can talk to in English, Urdu or a mix. It listens to **what** you say and **how** you say it: it reads emotion from your words, from your voice and, if you turn the camera on, from your expression, combines them, remembers the conversation, and answers out loud in its own voice. ECHON is a computer program and says so; it is not a therapist.

https://echon-gamma.vercel.app

## Key features

- Accepts microphone recordings or typed messages.
- Supports English, Urdu script, Roman Urdu, and English–Urdu code-switching.
- Transcribes speech, estimates emotion from words and voice, and combines the signals by how much each can be trusted.
- Reads facial expression on the user's own device, only when they turn the camera on. Pictures never leave the browser. Windows laptops with an infrared camera can use that instead.
- Names 22 finer feelings (lonely, guilty, proud, stressed...) on top of the six emotions it combines, and answers the finer one.
- Speaks replies in its own voice (English, Urdu and Roman Urdu) and can hold a hands-free conversation.
- Echo, the character on screen, reacts while listening, thinking and talking. There is an expression-copying game and a breathing exercise.
- Validates feelings before offering advice. When someone says they can't go on, it comforts them and asks gently; an emergency number appears only when there is danger.
- Joins everyday small talk, recognizes activities and joke requests, and keeps context such as what the user is waiting for.
- Tracks dialogue acts, corrections, conversation topics, advice requests, and bounded multi-turn context.
- Uses cautious multilingual replies. Pattern-matched urgent symptoms receive fixed emergency guidance; unclear voice transcripts prompt a repeat instead of a guess.
- Renders mixed English–Urdu message lines with isolated direction runs while preserving the original text.
- Optionally uses Groq to phrase allowed replies; fixed safety and transcript-clarification replies stay local.

Emotion outputs are model estimates, not diagnoses. Symptom recognition is rule-based and is not comprehensive medical triage.

## Technology

Python, FastAPI, vanilla HTML/CSS/JavaScript, faster-whisper, Hugging Face Transformers, MediaPipe (in the browser), Kokoro text-to-speech, librosa, and (optionally) Groq's API.

## Architecture

The browser sends recordings to `POST /analyze` and typed messages to `POST /chat`. The FastAPI backend runs audio, transcription, text-emotion, fusion, and response components in `ml/`. Conversation history is kept in browser storage and sent with each request. See [the workflow](docs/PROJECT_WORKFLOW.md) and [the current conversation-quality and bidi report](docs/ECHON_conversation_quality_and_bidi_report.md) for the latest behavior, thresholds, test evidence, and limitations.

## Run locally

Python 3.10 or later is required by the source syntax. From the project root, activate an environment with the backend dependencies installed, then run:

```powershell
cd backend
uvicorn main:app --reload
```

The first time, also run these from the project root:

```powershell
python ml/scripts/download_voice_model.py
```

```powershell
python ml/scripts/download_urdu_speech_model.py
```

The first gives ECHON its voice (about 200 MB). The second makes it hear Urdu far better (about 970 MB to download, 250 MB kept).

In another terminal:

```powershell
cd frontend
python -m http.server 5500
```

Open <http://127.0.0.1:5500>. See [Setup and usage](docs/SETUP_AND_USAGE.md) for dependency installation and optional Groq configuration.

## Documentation

- [Project overview](docs/PROJECT_OVERVIEW.md)
- [System architecture](docs/SYSTEM_ARCHITECTURE.md)
- [Application workflow](docs/PROJECT_WORKFLOW.md)
- [Models and AI](docs/MODELS_AND_AI.md)
- [Multimodal upgrade: what changed and how it was measured](docs/ECHON_multimodal_upgrade.md)
- [Datasets](docs/DATASETS.md)
- [Setup and usage](docs/SETUP_AND_USAGE.md)

The older investigation and implementation reports in `docs/` record historical findings. Current language handling is described in [the language policy report](docs/ECHON_language_policy.md); historical reports are not a substitute for the current-code documentation above.

## Tests and deployment status

Run the automated tests from the repository root in the project virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pytest tests
node --test "tests/frontend/*.test.js"
```

On 26 December 2026 the working copy passed **445 pytest tests** (plus 265 subtests) and **17 Node tests**. Automated tests do not replace manual browser checks or live production checks; the detailed report distinguishes those evidence types.

As checked on 14 December 2026, the application code is at local commit `8f8c519`, which is not yet on `origin/main`. Azure runs revision `echon-api--groq12132159` on 100% of traffic, using image source tag `57720fa1746bea06f2f0b9fb101045ea0a6ac3e7`; that backend deployment predates the current local code. Its `/status` endpoint reports Groq replies enabled with `openai/gpt-oss-120b`. No Vercel deployment of the current frontend revision was verified. The December 2026 multimodal upgrade is not deployed yet; its image also downloads the speaking voice and the Urdu speech model.
