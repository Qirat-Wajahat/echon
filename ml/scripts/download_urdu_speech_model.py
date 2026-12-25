"""Download the Urdu speech-to-text model and prepare it for ECHON (once).

    python ml/scripts/download_urdu_speech_model.py

Fetches a version of Whisper small that was trained further on Urdu
(abdullah090809/whisper-small-urdu-fyp-v5, Apache-2.0; about 970 MB) and
converts it to the compact form faster-whisper runs (about 250 MB) in
ml/models/urdu_speech/ (git-ignored). Without it ECHON transcribes Urdu with
plain Whisper small, which gets far more words wrong
(ml/reports/urdu_asr_eval.json).
"""

import os
import shutil
import sys
import tempfile

MODEL = "abdullah090809/whisper-small-urdu-fyp-v5"
REVISION = "9993744e"
FOLDER = os.getenv("ECHON_URDU_ASR_DIR") or os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "urdu_speech")
NEEDED = ("model.bin", "config.json", "vocabulary.json", "tokenizer.json", "preprocessor_config.json")


def main(source=None):
    if all(os.path.exists(os.path.join(FOLDER, name)) for name in NEEDED):
        print("The Urdu speech model is already in", FOLDER)
        return
    from ctranslate2.converters import TransformersConverter
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    os.makedirs(os.path.dirname(os.path.abspath(FOLDER)), exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        if source is None:
            revision = HfApi().model_info(MODEL, revision=REVISION).sha
            source = snapshot_download(MODEL, revision=revision, local_dir=os.path.join(work, "source"),
                                       allow_patterns=["*.json", "*.txt", "model.safetensors"],
                                       ignore_patterns=["fyp_artifacts/*"])
        ready = os.path.join(work, "ready")
        TransformersConverter(source, low_cpu_mem_usage=True).convert(ready, quantization="int8")
        # The words and sound settings are those of Whisper small.
        shutil.copy(hf_hub_download("openai/whisper-small", "tokenizer.json"), os.path.join(ready, "tokenizer.json"))
        shutil.copy(os.path.join(source, "preprocessor_config.json"), ready)
        if os.path.isdir(FOLDER):
            shutil.rmtree(FOLDER)
        shutil.copytree(ready, FOLDER)
    print("The Urdu speech model is ready in", FOLDER)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
