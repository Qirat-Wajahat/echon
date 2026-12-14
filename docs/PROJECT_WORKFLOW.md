# ECHON application workflow

ECHON has two user input routes: recorded speech and typed text. They converge at text analysis where possible, and then share fusion, disagreement interpretation, response planning, and optional LLM phrasing. Only audio uses acoustic emotion recognition and speech recognition.

## A. Audio input

1. **Record and submit.** The browser requests microphone permission and records WebM through `MediaRecorder`. It stops when the user presses the control or after 60 seconds. It sends a multipart request to `/analyze`, including the recording, recent history, and the selected spoken-language value.
2. **Validate and convert.** The API checks the file name/extension, MIME type, non-empty content, and 10 MiB upload cap. It converts the upload to WAV with bundled FFmpeg, limits conversion time, checks the duration, and removes temporary raw/WAV files after processing.
3. **Assess audio.** `assess_audio_quality` loads mono audio at 22,050 Hz and checks duration, silence, voiced pitch frames, and noise indicators. It provides quality flags and a reliability value.
4. **Estimate vocal emotion.** If the audio is usable and pitch is available, ECHON extracts features from overlapping 3-second windows with a 1.5-second hop, scales them, and averages the trained Random Forest's per-window scores. If quality gates fail, the audio scores are unavailable.
5. **Transcribe and assess language.** faster-whisper `small` decodes the recording. By default the decoded language must be English or Urdu and the combined supported-language probability must be at least 0.5. The user may select English or Urdu to explicitly force that decode. Devanagari output is rejected. Unsupported or uncertain-language transcripts and their segments are withheld.
6. **Assess transcription uncertainty.** For a non-empty accepted voice transcript, `transcript_is_uncertain()` marks it unclear if mean `1 - no_speech_prob` is below `0.5`, or at least half of its Whisper segments have `avg_logprob < -1.0` or `no_speech_prob > 0.6`. This heuristic asks the planner to request a repeat or typed message; it does not treat the words as certain. Typed `/chat` messages have no transcription stage and are never marked unclear by this rule.
7. **Recover selected mixed-script words.** For accepted transcripts only, a constrained lookup may restore exact English words written phonetically in Urdu script. It requires transcription confidence of at least 0.5 and context-specific matches. It does not generally translate or transliterate.
8. **Analyze the text.** The language handler splits text into clauses and identifies English, Urdu script, Roman Urdu, or supported code-switching. Urdu is normalized; known Roman Urdu words may be transliterated for classifier input only. The pretrained text model's labels are grouped into ECHON's six emotion categories. Unsupported text does not enter the classifier.
9. **Fuse signals.** Available audio and text scores are normalized. The base audio weight is 0.60 and the text weight is 0.40; audio's weight is multiplied by its reliability, then available weights are normalized. If audio is unavailable, text is used alone.
10. **Interpret differences.** A separate layer checks whether different top labels imply a meaningful valence difference. It requires reliable audio and sufficiently strong text evidence, and uses prior response strategies to avoid repeatedly raising a difference.
11. **Interpret the conversation move and choose a reply.** `ml/dialogue.py` identifies the conversational act and relation to prior turns; `ml/conversation_intent.py` and `ml/small_talk.py` identify rule-based intents and activities; `ml/dialogue_state.py` tracks topic and conversational state. The planner routes its fixed crisis response first, urgent symptom patterns second, and unclear voice transcripts next; it then handles ordinary intents, emotion, topics, advice, and history. Urgent-symptom recognition is limited keyword matching, not medical triage. The emergency guidance references 1122 in Pakistan or local emergency services elsewhere. If Groq is enabled and allowed, it may phrase permitted replies from structured analysis; fixed safety and clarification replies remain local. `response_generation` reports `path`, `provider_outcome`, validation, and fallback reason.
12. **Return and render results.** The API responds with transcript/language diagnostics, audio and text emotion scores, fusion diagnostics, disagreement interpretation, response text, strategy, and response-generation diagnostics. `frontend/js/bidi.js` assigns direction to each message line, isolates opposite-direction runs with `<bdi>`, and HTML-escapes text without changing its characters. The UI stores the conversation in browser storage.

### Audio path diagram

```mermaid
flowchart TD
    Record["Browser recording"] --> Validate["POST /analyze<br/>validate and convert to WAV"]
    Validate --> Quality["Audio quality and reliability"]
    Quality --> Voice["33 features per overlapping window<br/>scaled Random Forest scores"]
    Validate --> Whisper["Whisper transcription"]
    Whisper --> Policy{"Language and script accepted?"}
    Policy -->|"No"| Withhold["Withhold transcript and segments"]
    Policy -->|"Yes"| Recover["Optional exact mixed-script recovery"]
    Recover --> Text["Language-aware clause/text emotion"]
    Voice --> Fuse["Reliability-adjusted fusion"]
    Text --> Fuse
    Withhold --> AudioOnly["Audio may still be analyzed;<br/>local language response"]
    Fuse --> Difference["Disagreement interpretation"]
    Difference --> Plan["Local response plan"]
    Plan --> Optional["Optional Groq phrasing"]
    Optional --> Reply["Reply and analysis JSON"]
    Plan --> Reply
    AudioOnly --> Reply
```

## B. Typed text input

1. The user types a message in the browser. The frontend creates or updates the conversation and sends `POST /chat` with JSON containing `message` and recent `history`.
2. The API trims and validates the message and history. Empty messages and malformed history return an error.
3. The text pipeline identifies the language and clauses. Devanagari is unsupported; English, Urdu script, Roman Urdu, and supported English–Urdu mixes are accepted.
4. For supported input, the text classifier produces the text-emotion scores. Typed input has no transcript, audio score, or audio-quality assessment.
5. The common fusion interface receives no audio scores and uses text alone. The disagreement layer therefore cannot infer a voice/text difference.
6. The dialogue, intent, and state modules classify the turn and track its topic or relation to earlier turns. The same response planner then examines language, text, emotion, intent, advice, and prior turns. Groq may phrase the plan if configured; otherwise the local response is returned.
7. The frontend stores the user's message and reply in browser `localStorage` and includes eligible earlier turns in later requests.

```mermaid
flowchart LR
    Typed["Typed message"] --> Chat["POST /chat"]
    Chat --> Language["Language and clause handling"]
    Language --> Text["Text emotion"]
    Text --> Fusion["Fusion interface<br/>(text only)"]
    Fusion --> Disagreement["Disagreement handling<br/>(no audio comparison)"]
    Disagreement --> Planner["Local response planner"]
    Planner --> LLM["Optional Groq phrasing"]
    Planner --> Response["Local fallback"]
    LLM --> Result["Response and analysis"]
    Response --> Result
    Result --> Store["Browser conversation history"]
```

## Shared components and differences

| Component | Audio route | Typed route |
|---|---|---|
| Audio validation/conversion | Yes | No |
| Acoustic features and trained audio model | Yes, if quality gates pass | No |
| Whisper transcription and speech-language policy | Yes | No |
| Transcription uncertainty check | Yes; low confidence or at least half uncertain segments can request repetition | No; typed input is not marked transcription-uncertain |
| Text language identification and emotion model | Accepted transcripts only | Supported typed text |
| Fusion | Audio and text where available | Text only |
| Voice/text disagreement | Can be assessed with reliability gates | No voice signal, so no disagreement |
| Reply planner and history | Yes | Yes |
| Optional Groq reply phrasing | Yes, subject to language/strategy checks | Yes, subject to the same checks |
| Mixed English–Urdu line rendering | Yes, where mixed text is displayed | Yes, where mixed text is displayed |

## Conversation history

The frontend stores conversations in `localStorage`; it sends the latest bounded turns with each request. The backend accepts at most 10 history turns and truncates stored text/response fields. History helps the planner detect recent emotional shifts and avoid repeating or re-raising a clarification. It is not persisted in a backend database.
