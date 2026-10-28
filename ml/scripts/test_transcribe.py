from faster_whisper import WhisperModel

# "small" is a good balance of speed and accuracy for a laptop with no GPU
# It'll download automatically the first time (~500MB, one-time only)
print("Loading Whisper model (first run will download it, may take a minute)...")
model = WhisperModel("small", device="cpu", compute_type="int8")

print("Transcribing happy_voice.wav...")
segments, info = model.transcribe("happy_voice.wav")

print(f"Detected language: {info.language} (confidence: {info.language_probability:.2f})")
print("\nTranscript:")

full_text = ""
for segment in segments:
    print(f"[{segment.start:.1f}s -> {segment.end:.1f}s] {segment.text}")
    full_text += segment.text

print(f"\nFull transcript: {full_text.strip()}")