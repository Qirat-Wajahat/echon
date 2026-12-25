# Setup and usage

## Requirements

- Python **3.10 or later**. The project does not pin a Python patch version.
- A modern browser with microphone support. Use `localhost`/`127.0.0.1`, not a `file://` URL, to enable microphone access.
- Internet access on first startup to download pretrained model assets; internet access for Groq replies if that optional feature is enabled.
- The backend uses CPU inference for faster-whisper `small` with `int8` compute. Model loading may take time at server startup.

The pinned runtime versions are in `deploy/huggingface/requirements.txt`. `requirements-train.txt` adds what is only needed to retrain the models.

## Install dependencies (Windows PowerShell)

Run from the repository root:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r deploy/huggingface/requirements.txt pandas pytest
python ml/scripts/download_voice_model.py
python ml/scripts/download_urdu_speech_model.py
```

The last two commands run once. The first downloads ECHON's speaking voice (about 200 MB); without it replies are read by the browser's own voice. The second prepares the Urdu speech-to-text model (about 970 MB to download, 250 MB kept); without it Urdu speech is transcribed by plain Whisper small, which gets about twice as many words wrong.

`python-dotenv` is optional at runtime if settings are supplied directly in the environment. `pandas` and `pytest` are needed for dataset scripts/tests rather than normal web requests. `imageio-ffmpeg` provides the FFmpeg executable used for upload conversion. Transformers and faster-whisper download model assets when first loaded. PyTorch is needed by the Hugging Face text-classification model.

If PowerShell blocks activation, use the Python executable directly instead of changing machine-wide policy:

```powershell
.\.venv\Scripts\python.exe -m pip install -r deploy/huggingface/requirements.txt pandas pytest
```

The deployed voice-emotion model is a plain NumPy file (`ml/models/voice_emotion_head.npz`) and does not depend on a scikit-learn version. The older `.pkl` files are kept for the historical scripts only.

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

## Let ECHON see your expression (optional)

Choose the camera button in a conversation and accept the explanation. The picture is read on your own device by MediaPipe and a small model (`frontend/js/face-model.json`); it is never uploaded or stored. Only a few numbers go with a message: six expression scores, how surprised the face looks, and how long it was visible. Turn the camera off with the same button at any time. "Copy Echo's face" on the home screen uses the same reading as a game.

### Use the infrared camera (Windows laptops with Windows Hello face sign-in)

Browsers cannot reach the infrared camera, so a small helper passes it to ECHON's page on the same computer. Install it once, then keep it running while you chat:

```powershell
python -m pip install -r requirements-infrared.txt
python tools/infrared_camera.py
```

Turn on face reading in ECHON as usual; a message says when the infrared camera is being used. It stays off until then, and goes off again when face reading is turned off. If the helper is not running, ECHON uses the normal camera.

- To use it with ECHON on another address, start the helper with `--site https://your-address` and open `https://your-address/?infrared=on` once. The browser may ask for permission to reach this computer. `?infrared=off` undoes it.
- iPhones do not let websites use the Face ID sensor. ECHON uses the normal front camera there.

## Hear ECHON

The sound button turns spoken replies on or off. "Talk hands-free" keeps a spoken conversation going: ECHON listens, stops when you pause, answers aloud, and listens again.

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
| `ECHON_TTS_ENABLED` | `1`; set to `0` to turn ECHON's own speaking voice off (the browser's voice is used instead). |
| `ECHON_TTS_DIR` | Folder with the speaking-voice files; default `ml/models/speaking_voice`. |
| `ECHON_URDU_ASR_DIR` | Folder with the Urdu speech-to-text model; default `ml/models/urdu_speech`. |
| `ECHON_ROMAN_ADAPTER` | `1`; loads a Roman Urdu add-on for the text model if one has been trained. None is installed by default. |

## Common issues

| Symptom | Check |
|---|---|
| Browser cannot access the microphone | Open the site using `http://127.0.0.1:5500`, grant permission, use a supported browser, and check that another application is not holding the microphone. |
| Browser reports a network/CORS error | Confirm the API is running on port 8000 and the page origin exactly matches an origin in `ECHON_ALLOWED_ORIGINS`. |
| Backend fails at startup while loading models | Check Python package installation and internet access for pretrained assets. Inspect the terminal traceback; the models load during startup. |
| Audio upload is rejected | Check format, MIME type, non-empty recording, 10 MiB limit, 60-second limit, and FFmpeg conversion output. |
| Urdu speech is marked uncertain in Detect mode | Select Urdu as the spoken language and retry. Automatic Whisper language detection can fail to confirm Urdu; selecting Urdu is an explicit user choice, not a guarantee of correct transcription. |
| Groq replies do not appear | Check `ECHON_LLM_ENABLED`, `GROQ_API_KEY`, network access, configured model, and Groq rate limits. The local planner remains the expected fallback. |
| ECHON speaks with a robotic voice, or not in Urdu | The speaking-voice files are missing. Run `python ml/scripts/download_voice_model.py` and restart the backend; `GET /status` shows `speaking_voice: true` when it is ready. |
| Urdu speech is written down badly | The Urdu speech model is missing. Run `python ml/scripts/download_urdu_speech_model.py` and restart the backend. |
| The infrared camera is not used | Start `python tools/infrared_camera.py` before turning on face reading, and allow desktop apps to use the camera in Windows Settings, Privacy & security, Camera. |
| The camera does not start | It needs `https://` or `localhost`, and permission from the icon next to the address bar. |

## Data and privacy notes

The frontend stores conversation messages/history in this browser's `localStorage`. Backend upload files are written temporarily and removed after request handling. If Groq is enabled, message text/transcripts, recent history, and analysis are sent to that service; configure it only if this data flow is acceptable.

## Run tests

From the repository root, using the project virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pytest tests
node --test "tests/frontend/*.test.js"
```

On 26 December 2026 the run produced **445 passed** and **265 subtests passed**; the Node suites produced **17/17 passed**. Pytest also runs some browser scripts when Node.js is installed.

Automated tests do not exercise visual layout on every browser/device or verify the deployed service. The browser checks described in the [conversation-quality and bidi report](ECHON_conversation_quality_and_bidi_report.md) are manual observations; live `/status` and `/chat` checks are reported separately from local automated tests.
