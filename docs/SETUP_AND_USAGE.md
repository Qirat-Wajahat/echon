# Setup and usage

## Requirements

- Python **3.10 or later**. The project does not pin a Python patch version.
- A modern browser with microphone support. Use `localhost`/`127.0.0.1`, not a `file://` URL, to enable microphone access.
- Internet access on first startup to download pretrained model assets; internet access for Groq replies if that optional feature is enabled.
- The backend uses CPU inference for faster-whisper `small` with `int8` compute. Model loading may take time at server startup.

There is no checked-in `requirements.txt`, `pyproject.toml`, or lockfile. Package versions are therefore not locked. The commands below install the direct runtime and development packages observed in the code; for reproducible deployments, pin and test versions in a separately maintained dependency manifest.

## Install dependencies (Windows PowerShell)

Run from the repository root:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install fastapi "uvicorn[standard]" python-multipart python-dotenv imageio-ffmpeg librosa joblib numpy scikit-learn faster-whisper transformers torch httpx pandas pytest
```

`python-dotenv` is optional at runtime if settings are supplied directly in the environment. `pandas` and `pytest` are needed for dataset scripts/tests rather than normal web requests. `imageio-ffmpeg` provides the FFmpeg executable used for upload conversion. Transformers and faster-whisper download model assets when first loaded. PyTorch is needed by the Hugging Face text-classification model.

If PowerShell blocks activation, use the Python executable directly instead of changing machine-wide policy:

```powershell
.\.venv\Scripts\python.exe -m pip install fastapi "uvicorn[standard]" python-multipart python-dotenv imageio-ffmpeg librosa joblib numpy scikit-learn faster-whisper transformers torch httpx pandas pytest
```

The `.pkl` files are scikit-learn serialized artifacts. If loading them fails after installing newer package versions, use compatible scikit-learn/numpy versions from the environment in which the artifacts were created; the repository does not record those versions.

## Optional Groq configuration

Local phrase-bank replies work without Groq. To opt in:

1. Copy the example file from the project root:

   ```powershell
   Copy-Item .env.example .env
   ```
2. Edit `.env` and set `GROQ_API_KEY` to a key from your Groq account. Do not commit the `.env` file or paste the key into logs or documentation.
3. Leave `ECHON_LLM_ENABLED=1` to enable the optional feature, or set it to `0` to disable it.

When enabled, transcripts or typed messages, recent conversation turns, and structured emotion/language analysis are sent to Groq. Raw audio is processed locally and is not sent to Groq. Groq errors, rate limits, unsuitable language/strategy, or invalid model replies use the local planner fallback.

Local use is opt-in and defaults to `ECHON_LLM_ENABLED=0`. In the production Azure Container App observed on 14 December 2026, Groq was enabled and `GROQ_API_KEY` referenced the Azure secret `groq-api-key`; the key value was not read or stored in this repository. Fixed crisis, urgent-medical, empty, unsupported/uncertain-language, and unclear-transcript replies are never sent to Groq. The API's `response_generation` diagnostics distinguish `path: llm` with `provider_outcome: success` from a local `planner` response and its fallback reason. See the [deployment and implementation status report](ECHON_conversation_quality_and_bidi_report.md).

## Start the application

Use two PowerShell terminals, both using the same virtual environment.

**Terminal 1 — backend:**

```powershell
.\.venv\Scripts\Activate.ps1
Set-Location backend
uvicorn main:app --reload
```

The API listens at `http://127.0.0.1:8000`. Models load when the backend starts.

**Terminal 2 — static frontend:**

```powershell
.\.venv\Scripts\Activate.ps1
Set-Location frontend
python -m http.server 5500
```

Open <http://127.0.0.1:5500>. The frontend currently has its API URLs configured for `http://127.0.0.1:8000`.

## Use voice input

1. Allow microphone access in the browser.
2. On the landing screen or in a conversation, choose **Detect**, **English**, or **Urdu** as the spoken language. Detect is automatic; selecting English/Urdu tells Whisper which decode language to use.
3. Start and stop recording. Recordings are capped at 60 seconds in the browser and backend.
4. Wait for the backend to validate, convert, transcribe, analyze, and return a reply.

The backend accepts 10 MiB maximum uploads and a defined list of audio formats/MIME types. Unsupported formats, empty recordings, excessive duration, or conversion errors return an API error. In automatic mode, an unconfirmed speech language or Devanagari transcription is withheld instead of being treated as Urdu.

## Use typed text

Choose **Start a text conversation**, type a message, and select **Send**. Supported input includes English, Urdu script, Roman Urdu, and English–Urdu code-switching. Devanagari input is not supported. Each `/chat` request includes recent conversation history from browser storage.

## Configuration reference

Values are read from the process environment; `backend/main.py` optionally loads a project-root `.env` file without overriding environment variables that are already set.

| Variable | Default/meaning |
|---|---|
| `ECHON_LLM_ENABLED` | `0` by default; set to `1` to enable Groq replies. |
| `GROQ_API_KEY` | Required when Groq replies are enabled. Secret; never put the actual value in tracked files. |
| `ECHON_LLM_MODEL` | `openai/gpt-oss-120b`. |
| `ECHON_LLM_REASONING_EFFORT` | `low`; Groq model reasoning effort. |
| `ECHON_LLM_TIMEOUT` | `20` seconds for the HTTP client timeout. |
| `ECHON_LLM_CONNECT_TIMEOUT` | `6` seconds for establishing the Groq connection. |
| `ECHON_ALLOWED_ORIGINS` | Comma-separated CORS origins; defaults to `http://127.0.0.1:5500,http://localhost:5500`. |
| `ECHON_LOG_LEVEL` | `INFO`. |

## Common issues

| Symptom | Check |
|---|---|
| Browser cannot access the microphone | Open the site using `http://127.0.0.1:5500`, grant permission, use a supported browser, and check that another application is not holding the microphone. |
| Browser reports a network/CORS error | Confirm the API is running on port 8000 and the page origin exactly matches an origin in `ECHON_ALLOWED_ORIGINS`. |
| Backend fails at startup while loading models | Check Python package installation and internet access for pretrained assets. Inspect the terminal traceback; the models load during startup. |
| Audio upload is rejected | Check format, MIME type, non-empty recording, 10 MiB limit, 60-second limit, and FFmpeg conversion output. |
| Urdu speech is marked uncertain in Detect mode | Select Urdu as the spoken language and retry. Automatic Whisper language detection can fail to confirm Urdu; selecting Urdu is an explicit user choice, not a guarantee of correct transcription. |
| Groq replies do not appear | Check `ECHON_LLM_ENABLED`, `GROQ_API_KEY`, network access, configured model, and Groq rate limits. The local planner remains the expected fallback. |
| Scikit-learn warns or fails to load a `.pkl` artifact | The repository has no pinned dependency versions; restore compatible scikit-learn/numpy versions rather than retraining or replacing model files. |

## Data and privacy notes

The frontend stores conversation messages/history in this browser's `localStorage`. Backend upload files are written temporarily and removed after request handling. If Groq is enabled, message text/transcripts, recent history, and analysis are sent to that service; configure it only if this data flow is acceptable.

## Run tests

From the repository root, using the project virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pytest tests
node --test tests/frontend/bidi.test.js
```

The current checkout's automated run produced **319 passed** and **71 subtests passed**; the standalone Node renderer suite produced **10/10 passed**. Pytest also invokes the Node suite when Node.js is installed. The earlier 285-test result is a baseline from the previous code snapshot, not the current expected total.

Automated tests do not exercise visual layout on every browser/device or verify the deployed service. The browser checks described in the [conversation-quality and bidi report](ECHON_conversation_quality_and_bidi_report.md) are manual observations; live `/status` and `/chat` checks are reported separately from local automated tests.
