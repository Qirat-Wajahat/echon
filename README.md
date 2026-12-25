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

## How it works

![How ECHON works](docs/figures/01_architecture.png)

The page sends recordings to `POST /analyze` and typed messages to `POST /chat`. The backend reads the emotion in the words and voice, adds the expression if the camera is on, and chooses a reply. Conversations are kept in the browser. More in [the architecture](docs/SYSTEM_ARCHITECTURE.md) and [the workflow](docs/PROJECT_WORKFLOW.md).

## Results

| Part, tested on people, recordings or photos it never saw | Result |
|---|---|
| Voice emotion, six emotions (guessing: 17%) | Urdu 44.7%, English 63.9% to 65.2% |
| Facial expression, six emotions | 73.0% on RAF-DB, 58.2% on FER2013 |
| Words wrong in spoken Urdu | 25.3% (48.0% before) |

All graphs, with captions ready for a report, are in [Figures for the report](docs/REPORT_FIGURES.md).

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

| Document | Contents |
|---|---|
| [Project overview](docs/PROJECT_OVERVIEW.md) | What ECHON is, features, results, limitations |
| [System architecture](docs/SYSTEM_ARCHITECTURE.md) | Parts, endpoints, how signals are combined, privacy |
| [Workflow](docs/PROJECT_WORKFLOW.md) | What happens to one message, step by step |
| [Models and AI](docs/MODELS_AND_AI.md) | Every model, what it does, how good it is |
| [Datasets](docs/DATASETS.md) | Data used, sizes, licences |
| [Multimodal upgrade](docs/ECHON_multimodal_upgrade.md) | The December 2026 work and all its measurements |
| [Figures for the report](docs/REPORT_FIGURES.md) | 14 graphs and diagrams with captions |
| [Setup and usage](docs/SETUP_AND_USAGE.md) | Installing, running, settings, publishing |
| [Language policy](docs/ECHON_language_policy.md) | Which languages are accepted and why |
| [Groq monitoring](docs/ECHON_groq_model_monitoring.md) | Reply models, daily limits, what is shown |

The other reports in `docs/` are kept as a history of the project. Each says so at the top.

## Tests

From the repository root:

```powershell
python -m pytest tests
```

```powershell
node --test "tests/frontend/*.test.js"
```

On 26 December 2026: **450 pytest tests** (plus 269 subtests) and **17 Node tests** passed. They do not cover a real microphone, webcam or infrared camera.

## Where it runs

The page is on Vercel and is published from `main`. The backend is an Azure container app. [Setup and usage](docs/SETUP_AND_USAGE.md#publish) explains how to publish a new version. RAVDESS and RAF-DB, used for training, do not allow commercial use; see [Datasets](docs/DATASETS.md).
