from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import shutil
import os
import uuid
import subprocess
import imageio_ffmpeg

from pipeline import analyze

app = FastAPI(title="Emotion Intelligence API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

TEMP_DIR = "temp_uploads"
os.makedirs(TEMP_DIR, exist_ok=True)

FFMPEG_PATH = imageio_ffmpeg.get_ffmpeg_exe()

@app.get("/")
def root():
    return {"status": "Emotion Intelligence API is running"}

@app.post("/analyze")
async def analyze_audio(file: UploadFile = File(...)):
    upload_id = str(uuid.uuid4())
    raw_path = os.path.join(TEMP_DIR, f"{upload_id}_raw")
    wav_path = os.path.join(TEMP_DIR, f"{upload_id}.wav")

    # Save the raw upload exactly as received (could be webm, m4a, wav, anything)
    with open(raw_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        # Always convert to a clean wav first — normalizes any input format
        subprocess.run(
            [FFMPEG_PATH, "-y", "-i", raw_path, wav_path],
            check=True,
            capture_output=True
        )
        result = analyze(wav_path)
        return result
    finally:
        # Privacy-first: delete both temp files after analysis
        if os.path.exists(raw_path):
            os.remove(raw_path)
        if os.path.exists(wav_path):
            os.remove(wav_path)