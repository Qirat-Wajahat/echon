import numpy as np
import soundfile as sf

from ml.audio_features import extract_variable_length_features


def _voice_like(sr, seconds=3.5):
    t = np.arange(int(sr * seconds)) / sr
    pitch = 160 + 20 * np.sin(2 * np.pi * 0.5 * t)
    phase = 2 * np.pi * np.cumsum(pitch) / sr
    signal = sum(np.sin(k * phase) / k for k in range(1, 6)) * 0.2
    return (signal * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)


def test_features_do_not_depend_on_input_sample_rate(tmp_path):
    # Browser recordings arrive at 48 kHz; the model was trained on 22.05 kHz.
    features = {}
    for sr in (48000, 22050):
        path = tmp_path / f"voice_{sr}.wav"
        sf.write(path, _voice_like(sr), sr)
        features[sr] = np.array(extract_variable_length_features(str(path))[0], dtype=float)

    relative = np.abs(features[48000] - features[22050]) / (np.abs(features[22050]) + 1.0)
    assert relative.max() < 0.1


