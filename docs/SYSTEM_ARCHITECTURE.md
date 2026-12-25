# ECHON system architecture

ECHON has two parts: a web page (plain HTML, CSS and JavaScript, no build step) and a Python FastAPI backend that runs the models. There is no database; conversations stay in the user's browser.

![Architecture](figures/01_architecture.png)

```mermaid
flowchart LR
    Mic["Microphone"] -->|"recording"| API
    Type["Typed text"] --> API
    Cam["Camera or infrared<br/>(optional)"] --> Face["Expression reading<br/>in the browser"]
    Face -->|"a few numbers"| API["FastAPI backend"]
    API --> VoiceEmo["Voice emotion"]
    API --> ASR["Speech to text"]
    ASR --> Text["Emotion from words"]
    API --> Text
    VoiceEmo --> Fusion
    Text --> Fusion["Fusion"]
    Face -.-> Fusion
    Fusion --> Feeling["Finer feeling"]
    Text --> Feeling
    Text --> Meaning["Safety, intent, topic,<br/>earlier turns"]
    Fusion --> Planner["Reply planner"]
    Feeling --> Planner
    Meaning --> Planner
    Planner -->|"if allowed"| Groq["Groq writes the wording"]
    Groq -->|"checked reply"| Reply
    Planner -->|"otherwise"| Reply["Reply"]
    Reply --> Speak["ECHON's voice"]
```

## Frontend

| File | Responsibility |
|---|---|
| `index.html`, `css/style.css` | Layout, light and dark themes, phone to desktop sizes, reduced-motion version |
| `js/app.js` | Conversations, requests, results, saving in the browser |
| `js/recorder.js` | Recording, live level, noticing when someone stops talking |
| `js/voice.js` | Playing ECHON's voice, or the device's own voice as a fallback |
| `js/face.js`, `js/face-model.json`, `vendor/mediapipe` | Reading expression on the device; choosing the infrared or normal camera |
| `js/echo.js`, `js/play.js` | Echo the character; the expression game and breathing exercise |
| `js/bidi.js` | Showing Urdu and English in one line in the right direction |
| `js/config.js` | Address of the backend |

## Backend

| File | Responsibility |
|---|---|
| `backend/main.py` | Endpoints, limits, checks on uploads, converting audio, error messages |
| `backend/pipeline.py` | Loads the models and runs one message from start to finish |
| `ml/audio_features.py` | Checks whether a recording is good enough to use |
| `ml/voice_embedding.py`, `ml/voice_emotion.py` | Emotion from the voice |
| `ml/groq_asr.py`, `ml/whisper_codeswitch.py`, `ml/mixed_script.py` | Speech to text, and restoring English words written in Urdu letters |
| `ml/language_id.py`, `ml/roman_urdu.py`, `ml/urdu_text.py` | Recognising the language and preparing the text |
| `ml/text_emotion.py` | Emotion from words |
| `ml/fusion.py`, `ml/disagreement.py` | Combining signals; deciding whether a difference is worth mentioning |
| `ml/feelings.py`, `ml/feeling_lines.py` | The 22 finer feelings and what to say about them |
| `ml/dialogue.py`, `ml/conversation_intent.py`, `ml/dialogue_state.py`, `ml/small_talk.py` | What the message is doing, what the user wants, and what was said before |
| `ml/responses.py`, `ml/advice_library.py` | Choosing the kind of reply, and ECHON's own phrases |
| `ml/llm_responder.py`, `ml/llm_usage.py` | Asking Groq for the wording, checking it, counting use |
| `ml/speaking_voice.py`, `ml/roman_speech.py` | ECHON's voice and how to pronounce Roman Urdu |
| `tools/infrared_camera.py` | Optional helper on a Windows laptop that passes infrared pictures to the page on the same computer |

## Endpoints

| Request | Sends | Returns |
|---|---|---|
| `GET /` | nothing | That the server is running |
| `GET /status` | nothing | Which optional parts are on: Groq replies, Groq transcription, speaking voice |
| `GET /llm/status` | nothing | Which reply model is answering, and its limits |
| `POST /analyze` | A recording, and optionally `history`, `spoken_language` (`en`, `ur` or `mixed`), `face` | Transcript, readings, reply |
| `POST /chat` | `message`, and optionally `history` and `face` | Readings, reply |
| `POST /speak` | `text`, `language`, `mood` | The reply as sound (WAV) |

**Limits:** recordings up to 10 MB and 60 seconds, messages up to 4,000 characters, 16 earlier turns, 700 characters of speech. Each response carries a request ID. Errors have a code and a plain message.

## How signals are combined

- **Starting weights:** voice 0.60, words 0.40, face 0.30, then scaled to add up to one. The voice's weight falls when the recording is poor. A missing signal is left out.
- **Matching confidence:** the text model is often very sure when it is wrong, so its scores are softened before combining.
- **Result:** one of the six shared emotions, with each signal's own reading kept beside it.
- **Mentioning tone:** ECHON brings up a difference between voice and words only if the voice reading is at least 0.55 confident, the words are clear, and it has not just asked.

## Choosing the reply

1. **Danger or despair** is checked first, from the words. These replies are fixed.
2. **Urgent medical symptoms** next. These replies are fixed too.
3. **An unclear recording** leads to a request to repeat or type.
4. **Everything else** goes to the planner, which uses the intent, the feeling, the topic and earlier turns.

![Safety](figures/02_safety_flow.png)

Groq may then word the planner's choice. Its answer is checked for language, script, length and content, and ECHON's own phrase is used if it fails. When the main Groq model is out of quota, a smaller backup answers, **except when the person is hurting.** Then ECHON uses its own words, because the backup was found to make light of loneliness.

## What leaves the user's device

| Data | Goes to the ECHON server | Goes to Groq (only when turned on) |
|---|---|---|
| Camera pictures | Never | Never |
| Expression numbers | With a message, if the camera is on | Only the name of a clear expression |
| Recording | Yes; deleted after the reply | Only for chosen "English" or "Urdu + English" when Groq transcription is on. Pure Urdu and Detect stay on the server. |
| Message text and recent turns | Yes; not stored | Yes, except for safety, medical and unclear-speech replies |

The live site has both Groq features turned on. Fonts come from Google's servers. The backend answers only the web pages it is configured for.

## Where it runs

- **Frontend:** Vercel, published automatically from the `main` branch.
- **Backend:** one container on Azure Container Apps (2 processors, 4 GB of memory). It sleeps when nobody uses it, so the first request after a break takes longer.
- **When the server starts,** it prepares the listening and speaking parts in the background.

See [Setup and usage](SETUP_AND_USAGE.md) for running and publishing it.
