import asyncio
import contextlib
import json
import logging
import math
import os
import re
import subprocess
import threading
import uuid
from pathlib import Path
from typing import Annotated

import imageio_ffmpeg
import librosa
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel

try:
    from dotenv import load_dotenv
except ImportError:  # optional: plain environment variables still work
    load_dotenv = None

# Settings and secrets (e.g. GROQ_API_KEY) come from the environment or
# the git-ignored project .env file. Real environment variables win.
if load_dotenv is not None:
    load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)

from pipeline import analyze, analyze_text_message, warm_up as warm_up_listening  # noqa: E402  (after .env)
from ml.llm_responder import llm_status, model_diagnostics  # noqa: E402
from ml.groq_asr import groq_asr_status  # noqa: E402
from ml import speaking_voice  # noqa: E402



@contextlib.asynccontextmanager
async def lifespan(_app):
    # In the background, so the server answers straight away.
    def warm_up():
        warm_up_listening()
        speaking_voice.warm_up()
    threading.Thread(target=warm_up, daemon=True).start()
    yield


app = FastAPI(title="Emotion Intelligence API", lifespan=lifespan)

logger = logging.getLogger("echon.api")
logging.basicConfig(level=os.getenv("ECHON_LOG_LEVEL", "INFO"))
_llm = llm_status()
logger.info(
    "LLM replies: %s; api_key_detected=%s; model=%s (%s)",
    "on" if _llm["enabled"] else "off",
    bool(os.getenv("GROQ_API_KEY")),
    _llm["model"],
    _llm["reason"],
)

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_RECORDING_SECONDS = 60
ALLOWED_CONTENT_TYPES = {
    "audio/webm", "video/webm", "audio/wav", "audio/x-wav",
    "audio/mpeg", "audio/mp4", "audio/x-m4a", "audio/ogg", "audio/opus",
}
ALLOWED_SUFFIXES = {".webm", ".wav", ".mp3", ".mp4", ".m4a", ".ogg", ".opus"}
MAX_FACE_BYTES = 2_000
MAX_MESSAGE_CHARS = 4_000
MAX_HISTORY_TURNS = 16
MAX_HISTORY_BYTES = 64_000
MAX_HISTORY_RESPONSE_CHARS = 500
MAX_HISTORY_TEXT_CHARS = 1000
HISTORY_STRATEGY_RE = re.compile(r"^[a-z_]{1,40}$")
HISTORY_EMOTIONS = {"angry", "disgust", "fearful", "happy", "neutral", "sad"}
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "ECHON_ALLOWED_ORIGINS",
        "http://127.0.0.1:5500,http://localhost:5500",
    ).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

TEMP_DIR = Path(__file__).resolve().parent / "temp_uploads"
TEMP_DIR.mkdir(exist_ok=True)
FFMPEG_PATH = imageio_ffmpeg.get_ffmpeg_exe()


class ChatMessage(BaseModel):
    message: str
    history: list[dict] | None = None
    face: dict | None = None


class SpeakRequest(BaseModel):
    text: str
    language: str = "english"
    mood: str = "neutral"


def public_error(request_id: str, code: str, message: str, status_code: int):
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "code": code,
                "message": message,
                "request_id": request_id,
            }
        },
        headers={"X-Request-ID": request_id},
    )


@app.middleware("http")
async def request_context(request: Request, call_next):
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id
    try:
        response = await call_next(request)
    except Exception:
        logger.exception("request_id=%s unhandled server error", request_id)
        return public_error(
            request_id,
            "internal_error",
            "The server could not complete the request.",
            500,
        )
    response.headers["X-Request-ID"] = request_id
    return response


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
    logger.warning("request_id=%s request validation failed", request_id)
    return public_error(
        request_id,
        "invalid_request",
        "The request was not valid.",
        422,
    )


async def save_upload(upload: UploadFile, destination: Path, request_id: str):
    if not upload.filename:
        raise ValueError("missing_file")
    suffix = Path(upload.filename).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise ValueError("unsupported_media_type")
    if upload.content_type and upload.content_type.lower() not in ALLOWED_CONTENT_TYPES:
        raise ValueError("unsupported_media_type")

    total = 0
    with destination.open("wb") as buffer:
        while chunk := await upload.read(1024 * 1024):
            total += len(chunk)
            if total > MAX_UPLOAD_BYTES:
                raise OverflowError("upload_too_large")
            buffer.write(chunk)
    if total == 0:
        raise ValueError("empty_upload")
    logger.info("request_id=%s accepted audio upload size=%d", request_id, total)


def parse_history(raw: str | None) -> list[dict]:
    """Validate the chat history sent with a recording: a JSON list of
    {"emotion", "response", "text"?, "strategy"?} turns, oldest first.
    `text` is the user's earlier message (for the reply model's context) and
    `strategy` the reply strategy ECHON used. Only the latest turns are kept."""
    if not raw:
        return []
    if len(raw.encode("utf-8")) > MAX_HISTORY_BYTES:
        raise ValueError("invalid_history")
    try:
        turns = json.loads(raw)
    except json.JSONDecodeError:
        raise ValueError("invalid_history")
    return validate_history(turns)


def validate_history(turns) -> list[dict]:
    if not isinstance(turns, list):
        raise ValueError("invalid_history")

    history = []
    for turn in turns[-MAX_HISTORY_TURNS:]:
        if not isinstance(turn, dict):
            raise ValueError("invalid_history")
        emotion = turn.get("emotion")
        response = turn.get("response", "")
        if emotion is not None and emotion not in HISTORY_EMOTIONS:
            raise ValueError("invalid_history")
        text = turn.get("text", "")
        strategy = turn.get("strategy")
        if not isinstance(response, str) or not isinstance(text, str):
            raise ValueError("invalid_history")
        if strategy is not None and not (isinstance(strategy, str) and HISTORY_STRATEGY_RE.match(strategy)):
            raise ValueError("invalid_history")
        history.append({
            "emotion": emotion,
            "response": response[:MAX_HISTORY_RESPONSE_CHARS],
            "text": text[:MAX_HISTORY_TEXT_CHARS],
            "strategy": strategy,
        })
    return history


def validate_face(face) -> dict | None:
    """The browser's facial-expression summary: six scores and how much of the
    message a face was visible. Pictures are never sent, so none are accepted."""
    if face is None:
        return None
    if not isinstance(face, dict) or not isinstance(face.get("emotions"), dict):
        raise ValueError("invalid_face")
    emotions = face["emotions"]
    numbers = list(emotions.values()) + [face.get("coverage"), face.get("frames")]
    if set(emotions) != HISTORY_EMOTIONS or any(
            isinstance(n, bool) or not isinstance(n, (int, float)) or not math.isfinite(n) or n < 0 for n in numbers):
        raise ValueError("invalid_face")
    if any(value > 1 for value in emotions.values()) or not 0.5 <= sum(emotions.values()) <= 1.5 \
            or face["coverage"] > 1:
        raise ValueError("invalid_face")
    surprise = face.get("surprise", 0.0)
    if isinstance(surprise, bool) or not isinstance(surprise, (int, float)) or not 0 <= surprise <= 1:
        raise ValueError("invalid_face")
    return {"emotions": {label: float(value) for label, value in emotions.items()}, "surprise": float(surprise),
            "coverage": float(face["coverage"]), "frames": int(min(face["frames"], 10_000))}


def parse_face(raw: str | None) -> dict | None:
    if not raw:
        return None
    if len(raw) > MAX_FACE_BYTES:
        raise ValueError("invalid_face")
    try:
        return validate_face(json.loads(raw))
    except json.JSONDecodeError:
        raise ValueError("invalid_face")


@app.get("/")
def root():
    return {"status": "Emotion Intelligence API is running"}


@app.get("/status")
def status():
    """Public feature flags for the frontend (never credentials)."""
    llm = llm_status()
    asr = groq_asr_status()
    return {"llm_replies": llm["enabled"], "llm_model": llm["model"] if llm["enabled"] else None,
            "groq_transcription": asr["enabled"], "transcription_model": asr["model"] if asr["enabled"] else None,
            "speaking_voice": speaking_voice.voice_status()["enabled"]}


@app.get("/llm/status")
def llm_model_status():
    """Which Groq model (or the local planner) wrote the latest reply, each
    model's state, Groq's last reported limits, and application-observed
    request counts. Never includes credentials or message text."""
    return model_diagnostics()


speaking_turn = asyncio.Semaphore(1)  # one synthesis at a time


@app.post("/speak")
async def speak(request: Request, payload: SpeakRequest):
    """ECHON's reply as speech (WAV). 503 tells the browser to use its own voice."""
    request_id = request.state.request_id
    if not payload.text.strip() or len(payload.text) > speaking_voice.MAX_CHARS:
        return public_error(request_id, "invalid_text", "There is nothing to say, or it is too long.", 422)
    if not speaking_voice.voice_status()["enabled"]:
        return public_error(request_id, "voice_unavailable", "ECHON's voice is not installed on this server.", 503)
    try:
        async with speaking_turn:
            # Someone who has already moved on should not hold up the next reply.
            if await request.is_disconnected():
                return Response(status_code=204)
            audio = await run_in_threadpool(speaking_voice.speak, payload.text, payload.language, payload.mood)
    except Exception:
        logger.exception("request_id=%s speech synthesis failed", request_id)
        return public_error(request_id, "voice_failed", "The reply could not be spoken.", 500)
    if not audio:
        return public_error(request_id, "invalid_text", "There is nothing to say.", 422)
    return Response(audio, media_type="audio/wav", headers={"Cache-Control": "no-store"})


@app.post("/analyze")
async def analyze_audio(
    request: Request,
    file: UploadFile | None = File(default=None),
    history: Annotated[str | None, Form()] = None,
    spoken_language: Annotated[str | None, Form()] = None,
    client_source: Annotated[str | None, Form()] = None,
    face: Annotated[str | None, Form()] = None,
):
    """`spoken_language` is optional: "en", "ur" or "mixed" when the user chose the
    language they spoke; anything else (including "hi") means automatic
    detection, which never forces Urdu. `client_source` ("home" or
    "conversation") only labels the diagnostic log line."""
    request_id = request.state.request_id
    source = client_source if client_source in {"home", "conversation"} else "unknown"
    if file is None:
        return public_error(request_id, "missing_file", "Please provide an audio recording.", 400)

    upload_id = str(uuid.uuid4())
    raw_path = TEMP_DIR / f"{upload_id}_raw"
    wav_path = TEMP_DIR / f"{upload_id}.wav"

    try:
        chat_history = parse_history(history)
        face_summary = parse_face(face)
        await save_upload(file, raw_path, request_id)
        # Decoding and the models run in a worker thread: on the event loop, one
        # person's recording would freeze ECHON for everyone else.
        await run_in_threadpool(
            subprocess.run,
            [
                FFMPEG_PATH,
                "-v", "error",
                "-y",
                "-i", str(raw_path),
                str(wav_path),
            ],
            check=True,
            capture_output=True,
            timeout=30,
        )
        duration = librosa.get_duration(path=str(wav_path))
        logger.info(
            "request_id=%s audio source=%s content_type=%s history_turns=%d spoken_language=%s "
            "converted_duration=%.2fs",
            request_id, source, file.content_type, len(chat_history),
            spoken_language or "auto", duration)
        if duration > MAX_RECORDING_SECONDS:
            return public_error(
                request_id,
                "recording_too_long",
                "The recording must be 60 seconds or shorter.",
                413,
            )
        options = {"face": face_summary} if face_summary else {}
        result = await run_in_threadpool(
            analyze, str(wav_path), history=chat_history, spoken_language=spoken_language, **options)
        logger.info(
            "request_id=%s audio result source=%s speech_status=%s language_status=%s",
            request_id, source, result.get("speech_status"),
            result.get("transcription_language_status"))
        return result
    except ValueError as error:
        error_code = str(error)
        messages = {
            "missing_file": (400, "Please provide an audio recording."),
            "unsupported_media_type": (415, "This audio format is not supported."),
            "empty_upload": (400, "The uploaded recording is empty."),
            "invalid_history": (422, "The conversation history was not valid."),
            "invalid_face": (422, "The facial expression summary was not valid."),
        }
        public_code = error_code if error_code in messages else "invalid_audio"
        status_code, message = messages.get(
            error_code,
            (422, "The recording could not be processed."),
        )
        logger.warning("request_id=%s invalid request code=%s", request_id, public_code)
        return public_error(request_id, public_code, message, status_code)
    except OverflowError:
        return public_error(
            request_id,
            "upload_too_large",
            "The recording exceeds the 10 MB limit.",
            413,
        )
    except subprocess.TimeoutExpired:
        logger.warning("request_id=%s audio conversion timed out", request_id)
        return public_error(
            request_id,
            "conversion_timeout",
            "The recording took too long to process.",
            422,
        )
    except subprocess.CalledProcessError:
        logger.warning("request_id=%s audio conversion failed", request_id)
        return public_error(
            request_id,
            "invalid_audio",
            "The recording format is invalid or unsupported.",
            422,
        )
    except Exception:
        logger.exception("request_id=%s audio analysis failed", request_id)
        return public_error(
            request_id,
            "analysis_failed",
            "The recording could not be analyzed.",
            500,
        )
    finally:
        for path in (raw_path, wav_path):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                logger.warning("request_id=%s temporary file cleanup failed", request_id)
        await file.close()


@app.post("/chat")
def chat_message(request: Request, payload: ChatMessage):
    request_id = request.state.request_id
    message = payload.message.strip()
    if not message:
        return public_error(request_id, "empty_message", "Message cannot be empty.", 422)
    if len(message) > MAX_MESSAGE_CHARS:
        return public_error(request_id, "message_too_long", "Please keep a message under 4,000 characters.", 413)
    try:
        history = validate_history(payload.history or [])
    except ValueError:
        return public_error(request_id, "invalid_history", "The conversation history was not valid.", 422)
    try:
        face = validate_face(payload.face)
    except ValueError:
        return public_error(request_id, "invalid_face", "The facial expression summary was not valid.", 422)
    try:
        return analyze_text_message(message, history=history, **({"face": face} if face else {}))
    except Exception:
        logger.exception("request_id=%s chat analysis failed", request_id)
        return public_error(
            request_id,
            "chat_failed",
            "The message could not be analyzed.",
            500,
        )
