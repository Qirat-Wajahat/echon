# ECHON

ECHON is a browser-based voice and text conversation prototype that estimates emotion from spoken words and vocal characteristics. It combines a locally trained audio classifier, pretrained speech and text models, and a response planner; an optional Groq-hosted language model can phrase replies.

https://echon-gamma.vercel.app

## Key features

- Accepts microphone recordings or typed messages.
- Supports English, Urdu script, Roman Urdu, and English–Urdu code-switching.
- Transcribes speech, estimates text and voice emotion, and combines available signals.
- Tracks dialogue acts, conversation topics, advice requests, and bounded multi-turn context for more relevant local replies.
- Uses cautious, multilingual local replies, with optional Groq phrasing.

Emotion outputs are model estimates, not diagnoses.

## Technology

Python, FastAPI, vanilla HTML/CSS/JavaScript, librosa, scikit-learn, faster-whisper, Hugging Face Transformers, and (optionally) Groq's API.

## Architecture

The browser sends recordings to `POST /analyze` and typed messages to `POST /chat`. The FastAPI backend runs audio, transcription, text-emotion, fusion, and response components in `ml/`. Conversation history is kept in browser storage and sent with each request.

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
