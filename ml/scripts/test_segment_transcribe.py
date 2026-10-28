from faster_whisper import WhisperModel
import librosa
import soundfile as sf
import os

AUDIO_FILE = "ml/samples/roman_urdu.wav"

model = WhisperModel("small", device="cpu", compute_type="int8")

segments, info = model.transcribe(AUDIO_FILE, vad_filter=True, vad_parameters={"min_silence_duration_ms": 300})
segment_list = list(segments)

print(f"Found {len(segment_list)} segments (whole-clip language guess was: {info.language})\n")

y, sr = librosa.load(AUDIO_FILE, sr=16000)

full_transcript_parts = []
for i, seg in enumerate(segment_list):
    start_sample = int(seg.start * sr)
    end_sample = int(seg.end * sr)
    chunk = y[start_sample:end_sample]

    chunk_path = f"ml/samples/_temp_chunk_{i}.wav"
    sf.write(chunk_path, chunk, sr)

    chunk_segments, chunk_info = model.transcribe(chunk_path, beam_size=1)
    chunk_text = " ".join(s.text.strip() for s in chunk_segments)

    print(f"Segment {i} [{seg.start:.1f}s-{seg.end:.1f}s] detected as '{chunk_info.language}': {chunk_text}")
    full_transcript_parts.append(chunk_text)

    os.remove(chunk_path)

print("\nFinal reconstructed transcript:")
print(" ".join(full_transcript_parts))