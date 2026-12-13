---
title: ECHON API
emoji: 🎙️
colorFrom: red
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
---

Backend API for ECHON, a multilingual voice and text emotion conversation prototype.
The frontend is hosted separately on Vercel.

Space settings:
- Variable `ECHON_ALLOWED_ORIGINS`: the frontend's URL(s), comma-separated.
- Optional: variable `ECHON_LLM_ENABLED=1` and secret `GROQ_API_KEY` for Groq-phrased replies.
