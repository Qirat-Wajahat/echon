#!/usr/bin/env bash
# Assemble the files the Hugging Face Space needs into one folder.
# Usage: deploy/huggingface/build_space.sh <output-dir>
# Leaves out ml/data (2.6 GB of training data), reports, scripts, and .env.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="${1:?output directory required}"
rm -rf "$OUT" && mkdir -p "$OUT/backend" "$OUT/ml/models"
cp "$ROOT"/deploy/huggingface/{Dockerfile,requirements.txt,README.md} "$OUT/"
cp "$ROOT"/backend/main.py "$ROOT"/backend/pipeline.py "$OUT/backend/"
cp "$ROOT"/ml/*.py "$OUT/ml/"
cp "$ROOT"/ml/models/voice_emotion_head.npz "$OUT/ml/models/"
# The Roman Urdu adapter is optional: without it the text model runs as before.
if [ -d "$ROOT/ml/models/roman_urdu_adapter" ]; then cp -r "$ROOT/ml/models/roman_urdu_adapter" "$OUT/ml/models/"; fi
# ECHON's speaking voice (200 MB) is downloaded while the image is built.
mkdir -p "$OUT/ml/scripts" && cp "$ROOT"/ml/scripts/download_{voice_model,urdu_speech_model}.py "$OUT/ml/scripts/"
echo "Space files in $OUT:" && (cd "$OUT" && find . -type f | sort)
# For the Azure build repo, also include the GitHub Actions workflow.
mkdir -p "$OUT/.github/workflows" && cp "$ROOT/deploy/azure/build-image.yml" "$OUT/.github/workflows/"
