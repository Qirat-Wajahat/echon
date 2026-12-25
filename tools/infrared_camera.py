"""Lets ECHON's page use this laptop's infrared (Windows Hello) camera.

    pip install -r requirements-infrared.txt
    python tools/infrared_camera.py            # keep it open while you chat
    python tools/infrared_camera.py --list     # only names the cameras found

Browsers offer web pages the normal camera only. Windows does let a program on
the computer read the infrared one, so this small helper passes its frames to
ECHON's page, which reads the expression exactly as it does for the normal
camera. Infrared works in a dark room and is not thrown off by coloured light.

Privacy:
  * it listens on this computer only (127.0.0.1) and answers only ECHON's page;
  * the camera is off until face reading is turned on in the page, and goes off
    by itself three seconds after the page stops asking for frames;
  * frames are never written to disk or sent anywhere else. No face is
    identified: this has nothing to do with signing in to Windows.
"""

import argparse
import asyncio
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

import numpy as np

PORT = 8766
IDLE_SECONDS = 3.0
MAX_WIDTH = 640
LOCAL_HOSTS = {"localhost", "127.0.0.1"}


def readable(frame: np.ndarray) -> np.ndarray:
    """Infrared frames are often dark: stretch the contrast and keep them small."""
    if frame.shape[1] > MAX_WIDTH:
        step = -(-frame.shape[1] // MAX_WIDTH)
        frame = frame[::step, ::step]
    low, high = np.percentile(frame, (1, 99))
    if high - low < 8:  # nothing to see
        return np.ascontiguousarray(frame, dtype=np.uint8)
    stretched = (frame.astype(np.float32) - low) * (255.0 / (high - low))
    return np.ascontiguousarray(np.clip(stretched, 0, 255).astype(np.uint8))


def origin_allowed(origin: str | None, extra: set[str]) -> bool:
    """Only ECHON's page: a page served from this computer, or a named site."""
    if not origin:
        return False
    if origin.rstrip("/") in extra:
        return True
    parts = urlsplit(origin)
    return parts.scheme in {"http", "https"} and parts.hostname in LOCAL_HOSTS


class InfraredCamera:
    """The infrared camera through Windows' own camera interface."""

    def __init__(self):
        self.frame = None
        self.capture = self.reader = None
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True).start()

    def _run(self, work, timeout=12):
        return asyncio.run_coroutine_threadsafe(work, self.loop).result(timeout)

    async def _find(self):
        from winrt.windows.media.capture.frames import MediaFrameSourceGroup, MediaFrameSourceKind
        found = []
        for group in await MediaFrameSourceGroup.find_all_async():
            kinds = {info.source_kind for info in group.source_infos}
            for info in group.source_infos:
                if info.source_kind == MediaFrameSourceKind.INFRARED:
                    found.append((len(kinds), group, info))
        # A camera that is only infrared first, so the normal one stays free.
        return sorted(found, key=lambda item: item[0])

    def name(self) -> str | None:
        found = self._run(self._find())
        return found[0][1].display_name if found else None

    async def _open(self):
        from winrt.windows.media.capture import (MediaCapture, MediaCaptureInitializationSettings, MediaCaptureMemoryPreference,
                                                 MediaCaptureSharingMode, StreamingCaptureMode)
        from winrt.windows.media.capture.frames import MediaFrameReaderStartStatus
        found = await self._find()
        if not found:
            raise RuntimeError("no_infrared_camera")
        _, group, info = found[0]
        settings = MediaCaptureInitializationSettings()
        settings.source_group = group
        settings.sharing_mode = MediaCaptureSharingMode.SHARED_READ_ONLY
        settings.memory_preference = MediaCaptureMemoryPreference.CPU
        settings.streaming_capture_mode = StreamingCaptureMode.VIDEO
        capture = MediaCapture()
        try:
            await capture.initialize_with_settings_async(settings)
            reader = await capture.create_frame_reader_async(capture.frame_sources[info.id])
            reader.add_frame_arrived(lambda sender, _: self._arrived(sender))
            if await reader.start_async() != MediaFrameReaderStartStatus.SUCCESS:
                raise RuntimeError("infrared_camera_busy")
        except BaseException:
            capture.close()
            raise
        self.capture, self.reader = capture, reader

    def _arrived(self, reader):
        reference = reader.try_acquire_latest_frame()
        if reference is None:
            return
        try:
            video = reference.video_media_frame
            if video is None or video.software_bitmap is None:
                return
            # The infrared lamp blinks; frames taken while it is off are dark.
            infrared = video.infrared_media_frame
            if infrared is None or infrared.is_illuminated or self.frame is None:
                self.frame = grayscale(video.software_bitmap)
        finally:
            reference.close()

    def open(self):
        self._run(self._open())

    def close(self):
        async def shut():
            reader, capture = self.reader, self.capture
            self.reader = self.capture = self.frame = None
            if reader is not None:
                await reader.stop_async()
                reader.close()
            if capture is not None:
                capture.close()
        self._run(shut())


def grayscale(bitmap) -> np.ndarray:
    """A Windows picture as rows of grey values."""
    from winrt.windows.graphics.imaging import BitmapPixelFormat, SoftwareBitmap
    from winrt.windows.storage.streams import Buffer
    grey = SoftwareBitmap.convert(bitmap, BitmapPixelFormat.GRAY8)
    try:
        width, height = grey.pixel_width, grey.pixel_height
        buffer = Buffer(width * height)
        grey.copy_to_buffer(buffer)
        return np.frombuffer(memoryview(buffer), dtype=np.uint8)[: width * height].reshape(height, width).copy()
    finally:
        grey.close()


class Session:
    """Turns the camera on with the first request and off when requests stop."""

    def __init__(self, camera, idle=IDLE_SECONDS):
        self.camera, self.idle = camera, idle
        self.lock = threading.Lock()
        self.on = False
        self.last = 0.0
        threading.Thread(target=self._watch, daemon=True).start()

    def frame(self, wait=4.0):
        with self.lock:
            self.last = time.monotonic()
            if not self.on:
                self.camera.open()
                self.on = True
                print("Infrared camera on.", flush=True)
        until = time.monotonic() + wait
        while self.camera.frame is None and time.monotonic() < until and self.on:
            time.sleep(0.03)
        self.last = time.monotonic()
        return self.camera.frame

    def stop(self):
        with self.lock:
            if self.on:
                self.on = False
                self.camera.close()
                print("Infrared camera off.", flush=True)

    def _watch(self):
        while True:
            time.sleep(min(0.5, self.idle / 2))
            if self.on and time.monotonic() - self.last > self.idle:
                self.stop()


def make_server(session, name, port=PORT, extra_origins=()):
    extra = {origin.rstrip("/") for origin in extra_origins}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def _refused(self):
            # The Host check stops another site from reaching this helper
            # through a web address that points at this computer.
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            return host not in LOCAL_HOSTS or not origin_allowed(self.headers.get("Origin"), extra)

        def _send(self, status, body=b"", kind="application/json", headers=()):
            self.send_response(status)
            origin = self.headers.get("Origin")
            if origin_allowed(origin, extra):
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Access-Control-Expose-Headers", "X-Width, X-Height")
                self.send_header("Access-Control-Allow-Private-Network", "true")
            self.send_header("Vary", "Origin")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            for key, value in headers:
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self):
            self._send(403 if self._refused() else 204)

        def do_GET(self):
            if self._refused():
                return self._send(403, b'{"error":"not_allowed"}')
            path = urlsplit(self.path).path
            if path == "/status":  # never touches the camera
                return self._send(200, json.dumps({"infrared": bool(name), "camera": name}).encode())
            if path == "/stop":
                session.stop()
                return self._send(200, b"{}")
            if path != "/frame":
                return self._send(404, b'{"error":"not_found"}')
            try:
                frame = session.frame()
            except Exception as error:  # busy, blocked in Windows' privacy settings, unplugged
                print(f"Infrared camera could not start: {error}", flush=True)
                return self._send(503, b'{"error":"infrared_unavailable"}')
            if frame is None:
                return self._send(503, b'{"error":"no_frame"}')
            frame = readable(frame)
            self._send(200, frame.tobytes(), "application/octet-stream",
                       [("X-Width", str(frame.shape[1])), ("X-Height", str(frame.shape[0]))])

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    return server


def main():
    parser = argparse.ArgumentParser(description="Let ECHON's page use this laptop's infrared camera.")
    parser.add_argument("--list", action="store_true", help="only say whether an infrared camera was found")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--site", action="append", default=[], help="also allow ECHON at this address, e.g. https://example.com")
    args = parser.parse_args()
    if sys.platform != "win32":
        sys.exit("This helper is for Windows laptops with an infrared (Windows Hello) camera.")
    try:
        camera = InfraredCamera()
        name = camera.name()
    except ImportError:
        sys.exit("First run: pip install -r requirements-infrared.txt")
    if not name:
        sys.exit("No infrared camera was found. ECHON will use the normal camera.")
    print(f"Found: {name}")
    if args.list:
        return
    session = Session(camera)
    server = make_server(session, name, args.port, args.site)
    for site in args.site:
        print(f"The first time, open {site.rstrip('/')}/?infrared=on so that ECHON looks for this helper.", flush=True)
    print("Ready. Open ECHON and turn on face reading. The camera stays off until then. Press Ctrl+C to quit.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        session.stop()


if __name__ == "__main__":
    main()
