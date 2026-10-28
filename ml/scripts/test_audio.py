import imageio_ffmpeg # FFmpeg is a tool that can convert and process audio/video formats M4A → WAV.
import subprocess #Python's built-in module for running external programs/commands from Python.
import librosa #Audio-analysis library.
import numpy as np

# Get the path to the bundled ffmpeg executable
ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
print("Using ffmpeg at:", ffmpeg_path)

# Convert roman_urdu.m4a -> roman_urdu.wav directly
subprocess.run([
    ffmpeg_path, "-y", "-i", "roman_urdu.m4a", "roman_urdu.wav"
], check=True)
print("Converted to roman_urdu.wav")

# Now load and analyze the wav
y, sr = librosa.load("roman_urdu.wav")

print("Duration:", len(y) / sr, "seconds")

rms = librosa.feature.rms(y=y)[0]
print("Average energy (RMS):", np.mean(rms))

f0, voiced_flag, voiced_probs = librosa.pyin(
    y, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7')
)
valid_f0 = f0[~np.isnan(f0)]
print("Average pitch (Hz):", np.mean(valid_f0) if len(valid_f0) > 0 else "no pitch detected")

zcr = librosa.feature.zero_crossing_rate(y)[0]
print("Average zero-crossing rate:", np.mean(zcr))

mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
print("MFCC shape:", mfccs.shape)