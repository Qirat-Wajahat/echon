import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "backend"))
import main


class FakeUpload:
    def __init__(self, content=b"audio", filename="recording.webm", content_type="audio/webm"):
        self.content = content
        self.filename = filename
        self.content_type = content_type
        self.closed = False

    async def read(self, size):
        if not self.content:
            return b""
        chunk, self.content = self.content[:size], self.content[size:]
        return chunk

    async def close(self):
        self.closed = True


def test_upload_rejects_unsupported_extension(tmp_path):
    upload = FakeUpload(filename="recording.exe", content_type="application/octet-stream")
    with pytest.raises(ValueError, match="unsupported_media_type"):
        asyncio.run(main.save_upload(upload, tmp_path / "upload", "request-1"))


def test_upload_rejects_oversized_content(tmp_path):
    upload = FakeUpload(content=b"x" * (main.MAX_UPLOAD_BYTES + 1))
    with pytest.raises(OverflowError, match="upload_too_large"):
        asyncio.run(main.save_upload(upload, tmp_path / "upload", "request-2"))


def test_failed_conversion_returns_safe_error_and_cleans_files(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "TEMP_DIR", tmp_path)

    async def save_upload(upload, destination, request_id):
        destination.write_bytes(b"raw")

    def failed_conversion(*args, **kwargs):
        raise main.subprocess.CalledProcessError(1, "ffmpeg", stderr=b"private ffmpeg detail")

    monkeypatch.setattr(main, "save_upload", save_upload)
    monkeypatch.setattr(main.subprocess, "run", failed_conversion)
    upload = FakeUpload()
    request = SimpleNamespace(state=SimpleNamespace(request_id="request-3"))

    response = asyncio.run(main.analyze_audio(request, upload))

    assert response.status_code == 422
    body = json.loads(response.body)
    assert body["error"]["code"] == "invalid_audio"
    assert "private ffmpeg detail" not in response.body.decode()
    assert not list(tmp_path.iterdir())
    assert upload.closed


def test_history_keeps_latest_valid_turns():
    raw = json.dumps([{"emotion": "sad", "response": "x" * 900}] * (main.MAX_HISTORY_TURNS + 5))
    history = main.parse_history(raw)
    assert len(history) == main.MAX_HISTORY_TURNS
    assert len(history[-1]["response"]) == main.MAX_HISTORY_RESPONSE_CHARS


@pytest.mark.parametrize("raw", [
    "not json",
    json.dumps({"emotion": "sad"}),
    json.dumps([{"emotion": "furious"}]),
    json.dumps([{"emotion": "sad", "response": 3}]),
    json.dumps([{"emotion": "sad", "response": "x" * (main.MAX_HISTORY_BYTES + 1)}]),
])
def test_history_rejects_malformed_input(raw):
    with pytest.raises(ValueError, match="invalid_history"):
        main.parse_history(raw)


def test_invalid_history_returns_structured_error(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "TEMP_DIR", tmp_path)
    upload = FakeUpload()
    request = SimpleNamespace(state=SimpleNamespace(request_id="request-4"))

    response = asyncio.run(main.analyze_audio(request, upload, history="[1]"))

    assert response.status_code == 422
    assert json.loads(response.body)["error"]["code"] == "invalid_history"
    assert not list(tmp_path.iterdir())
    assert upload.closed


def test_history_keeps_text_and_strategy():
    raw = json.dumps([{"emotion": "sad", "response": "ok", "text": "y" * 2000,
                       "strategy": "gently_clarify"}])
    turn = main.parse_history(raw)[0]
    assert turn["strategy"] == "gently_clarify"
    assert len(turn["text"]) == main.MAX_HISTORY_TEXT_CHARS


@pytest.mark.parametrize("strategy", ["<script>", "x" * 41, 5])
def test_history_rejects_bad_strategy(strategy):
    with pytest.raises(ValueError, match="invalid_history"):
        main.validate_history([{"emotion": "sad", "response": "", "strategy": strategy}])


@pytest.mark.parametrize("message", [
    "I feel a little better today.",
    "آج میرا دن اچھا گزرا۔",
    "Aaj mera din acha guzra.",
    "آج I feel بہت اچھا۔",
])
def test_chat_endpoint_passes_typed_text_and_history(monkeypatch, message):
    history = [{"emotion": "sad", "response": "I’m listening.", "text": "I feel low."}]
    request = SimpleNamespace(state=SimpleNamespace(request_id="request-chat"))
    received = {}

    def analyze_text_message(text, history=None):
        received["message"] = text
        received["history"] = history
        return {"message": text, "response": "I’m glad to hear that."}

    monkeypatch.setattr(main, "analyze_text_message", analyze_text_message)

    result = main.chat_message(request, main.ChatMessage(message=message, history=history))

    assert result["message"] == message
    assert received == {
        "message": message,
        "history": [{**history[0], "strategy": None}],
    }


def test_chat_endpoint_rejects_empty_message():
    request = SimpleNamespace(state=SimpleNamespace(request_id="request-chat"))

    result = main.chat_message(request, main.ChatMessage(message="  "))

    assert result.status_code == 422
    assert json.loads(result.body)["error"]["code"] == "empty_message"
