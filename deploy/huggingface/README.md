---
title: ECHON API
emoji: 🎙️
colorFrom: red
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
---

Backend of ECHON, a companion that reads emotion from words, voice and (in the browser) facial expression, in English and Urdu.
The frontend is hosted separately on Vercel.

Space settings:
- Variable `ECHON_ALLOWED_ORIGINS`: the frontend's URL(s), comma-separated.
- Optional: variable `ECHON_LLM_ENABLED=1` and secret `GROQ_API_KEY` for replies worded by Groq.
- Optional: variable `ECHON_LLM_FALLBACK_MODELS` for backup reply models, comma-separated.
- Optional: variable `ECHON_ASR_PROVIDER=groq` to transcribe chosen English and mixed speech with Groq.

The image downloads the speaking voice and the Urdu speech model while it is built. It uses about 2.4 GB of memory when running; 4 GB is recommended.
