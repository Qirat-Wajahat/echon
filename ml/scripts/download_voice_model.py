"""Download ECHON's speaking voice (Kokoro-82M, Apache-2.0; about 200 MB, once).

    python ml/scripts/download_voice_model.py

The files go to ml/models/speaking_voice/ (git-ignored). Each is checked against
a known SHA-256 before it is used. Only the standard library is needed.
"""

import hashlib
import os
import sys
import urllib.request

BASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
FILES = {
    "kokoro-v1.0.fp16.onnx": "c1610a859f3bdea01107e73e50100685af38fff88f5cd8e5c56df109ec880204",
    "voices-v1.0.bin": "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d",
}
FOLDER = os.getenv("ECHON_TTS_DIR") or os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "speaking_voice")


def digest(path):
    sha = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def main():
    os.makedirs(FOLDER, exist_ok=True)
    for name, expected in FILES.items():
        path = os.path.join(FOLDER, name)
        if os.path.exists(path) and digest(path) == expected:
            print(name, "is already here")
            continue
        print("downloading", name, flush=True)
        urllib.request.urlretrieve(BASE + name, path + ".part")
        if digest(path + ".part") != expected:
            os.remove(path + ".part")
            sys.exit(f"{name} did not match its checksum; nothing was installed.")
        os.replace(path + ".part", path)
    print("ECHON's voice is ready in", FOLDER)


if __name__ == "__main__":
    main()
