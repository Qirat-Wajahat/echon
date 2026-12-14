# ECHON

ECHON is a browser-based voice and text conversation prototype that estimates emotion from spoken words and vocal characteristics. It combines a locally trained audio classifier, pretrained speech and text models, and a response planner; an optional Groq-hosted language model can phrase replies.

https://echon-gamma.vercel.app

## Key features

- Accepts microphone recordings or typed messages.
- Supports English, Urdu script, Roman Urdu, and English–Urdu code-switching.
- Transcribes speech, estimates text and voice emotion, and combines available signals.
- Joins everyday small talk, recognizes activities and joke requests, and keeps context such as what the user is waiting for.
- Tracks dialogue acts, corrections, conversation topics, advice requests, and bounded multi-turn context.
- Uses cautious multilingual replies. Pattern-matched urgent symptoms receive fixed emergency guidance; unclear voice transcripts prompt a repeat instead of a guess.
- Renders mixed English–Urdu message lines with isolated direction runs while preserving the original text.
- Optionally uses Groq to phrase allowed replies; fixed safety and transcript-clarification replies stay local.

Emotion outputs are model estimates, not diagnoses. Symptom recognition is rule-based and is not comprehensive medical triage.

## Technology

Python, FastAPI, vanilla HTML/CSS/JavaScript, librosa, scikit-learn, faster-whisper, Hugging Face Transformers, and (optionally) Groq's API.

## Architecture

The browser sends recordings to `POST /analyze` and typed messages to `POST /chat`. The FastAPI backend runs audio, transcription, text-emotion, fusion, and response components in `ml/`. Conversation history is kept in browser storage and sent with each request. See [the workflow](docs/PROJECT_WORKFLOW.md) and [the current conversation-quality and bidi report](docs/ECHON_conversation_quality_and_bidi_report.md) for the latest behavior, thresholds, test evidence, and limitations.

## Run locally

Python 3.10 or later is required by the source syntax. From the project root, activate an environment with the backend dependencies installed, then run:

```powershell
cd backend
uvicorn main:app --reload
```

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
- [Datasets](docs/DATASETS.md)
- [Setup and usage](docs/SETUP_AND_USAGE.md)

The older investigation and implementation reports in `docs/` record historical findings. Current language handling is described in [the language policy report](docs/ECHON_language_policy.md); historical reports are not a substitute for the current-code documentation above.

## Tests and deployment status

Run the automated tests from the repository root in the project virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pytest tests
node --test tests/frontend/bidi.test.js
```

The current checkout passes **319 pytest tests** (including 71 subtests); the standalone bidi suite passes **10 Node tests**. The reported earlier baseline was 285 passing pytest tests. Automated tests do not replace manual browser checks or live production checks; the detailed report distinguishes those evidence types.

As checked on 14 December 2026, the application code is at local commit `8f8c519`, which is not yet on `origin/main`. Azure runs revision `echon-api--groq12132159` on 100% of traffic, using image source tag `57720fa1746bea06f2f0b9fb101045ea0a6ac3e7`; that backend deployment predates the current local code. Its `/status` endpoint reports Groq replies enabled with `openai/gpt-oss-120b`. No Vercel deployment of the current frontend revision was verified.
