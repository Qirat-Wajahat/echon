# ECHON backend for a Hugging Face Docker Space (CPU).
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# Spaces run the container as user 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/home/user/.cache/huggingface
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        -r requirements.txt

# Download the Whisper and text-emotion models at build time so the
# Space does not fetch them on every cold start.
RUN python -c "from faster_whisper import WhisperModel; WhisperModel('small', device='cpu', compute_type='int8')" \
 && python -c "from transformers import pipeline; pipeline('text-classification', model='Horizon-Labs/multilingual-emotions-small', top_k=None)"

# ECHON's speaking voice, fetched in its own layer so code changes reuse it.
COPY --chown=user ml/scripts/download_voice_model.py /tmp/voice/scripts/download_voice_model.py
RUN ECHON_TTS_DIR=/home/user/voice python /tmp/voice/scripts/download_voice_model.py
ENV ECHON_TTS_DIR=/home/user/voice

# The Urdu speech-to-text model, downloaded and converted in one layer.
COPY --chown=user ml/scripts/download_urdu_speech_model.py /tmp/urdu/scripts/download_urdu_speech_model.py
RUN ECHON_URDU_ASR_DIR=/home/user/urdu_speech python /tmp/urdu/scripts/download_urdu_speech_model.py
ENV ECHON_URDU_ASR_DIR=/home/user/urdu_speech

COPY --chown=user backend ./backend
COPY --chown=user ml ./ml

WORKDIR /home/user/app/backend
EXPOSE 7860
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]
