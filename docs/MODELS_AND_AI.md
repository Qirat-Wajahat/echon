# Models and AI in ECHON

## At a glance

| Job | Model | Trained by this project? | Where it runs |
|---|---|---|---|
| Emotion from words | `Horizon-Labs/multilingual-emotions-small` | No | Backend |
| Emotion from voice | Whisper-small encoder + linear classifier | The classifier | Backend |
| Emotion from the face | MediaPipe Face Landmarker + small network | The network | The user's browser |
| Speech to text, and finding the language | faster-whisper `small` | No | Backend |
| Speech to text for Urdu | `whisper-small-urdu-fyp-v5` | No | Backend |
| Speech to text for chosen English or mixed speech (optional) | Groq `whisper-large-v3-turbo` | No | Groq |
| Finding speech in a recording | Silero VAD, inside faster-whisper | No | Backend |
| Wording replies (optional) | Groq `openai/gpt-oss-120b`, with backups | No | Groq |
| Speaking replies | Kokoro-82M, a blend of its voices | No; the blend is ECHON's | Backend |

Combining signals, finer feelings, safety, conversation and planning are written rules, not trained models.

## How good each one is

All results are on people, recordings or photos the model did not learn from.

| Model | Test | Result |
|---|---|---|
| Voice emotion | UrduSER, 3,000 clips | 44.7% (guessing: 17%) |
| | RAVDESS, 1,248 clips | 63.9% |
| | CREMA-D, 7,442 clips | 65.2% |
| Face | RAF-DB test photos | 73.0% |
| | FER2013 test photos | 58.2% |
| Words | ECHON's messages, 30 per language | English 73%, Urdu 77%, Roman Urdu 73%, mixed 80% |
| | Held-out messages, 30 per language | Roman Urdu 47%, mixed 63% |
| Urdu speech to text | UrduSER, 120 recordings | 25.3% of words wrong (Whisper small: 48.0%) |
| Mixed speech to text | 32 computer-voiced clips | Groq 12.3% of words wrong, Whisper small 24.0% |
| Noticing all-English speech when "Urdu + English" is chosen | 196 clips, 88 of them English | All 88 noticed; none of 48 mixed or 36 Urdu clips mistaken. 40 of the 88 are computer voices |
| Finer feelings from the model | GoEmotions, unseen comments | 52% to 97% right, depending on the feeling |
| Groq replies, ECHON's voice | | No listener or reader study has been done |

The first test of messages was used while building ECHON, so the held-out one is the fairer figure. See [the figures](REPORT_FIGURES.md) for graphs.

## Emotion from voice

- **Input:** speech of any length. Long recordings are read in 6-second pieces, and louder pieces count more.
- **How:** Whisper was trained on a very large amount of speech, so its encoder already describes how a voice sounds. ECHON turns that description into 1,536 numbers and trains one linear classifier on them. The classifier file is 47 KB.
- **Training:** 11,690 clips from 125 speakers (RAVDESS, CREMA-D, UrduSER), clean and with added noise.
- **Testing:** five folds split by speaker, so no speaker is in both training and testing. The final model is then trained on all of them.
- **Confidence:** calibrated. A confidence of 0.6 means roughly a 60% chance of being right.
- **Files:** `ml/voice_emotion.py`, `ml/voice_embedding.py`, `ml/models/voice_emotion_head.npz`. Training: `extract_voice_embeddings.py`, `train_voice_model.py`.

The earlier Random Forest with 33 hand-made sound features scored 30.4% on Urdu. Its `.pkl` files are kept only for the older scripts.

## Emotion from the face

- **Input:** camera pictures, read about nine times a second on the user's device. They are never uploaded.
- **How:** MediaPipe finds the face and measures 51 movements and 122 point positions. A network with one hidden layer of 64 units gives the six emotions and surprise.
- **Training:** 24,440 photos from RAF-DB and FER2013.
- **Weak spots:** fear (36%), and disgust on FER2013's small grey photos (9%).
- **Files:** `frontend/js/face.js`, `frontend/js/face-model.json`. Training: `extract_face_features.py`, `train_face_model.py`.

## Emotion from words

- **Model:** a ready-made multilingual model with 28 GoEmotions labels. It was not trained further.
- **Grouping:** `ml/text_emotion.py` groups the labels into the six emotions, clause by clause. Hope and acceptance are kept as separate signals, so "I hope it gets better" is not read as joy.
- **Roman Urdu:** known words are turned into Urdu script for the model only. A trained add-on was tried and rejected, because it did worse on ECHON's own messages (32.3% against 48.4%).
- **Rules** correct a few clear mistakes, such as "I feel very lonely" in Roman Urdu being read as happy.

## Finer feelings

`ml/feelings.py` names 22 feelings on top of the six emotions. It looks first at what the person says, in English, Urdu or Roman Urdu, and skips denials and other people's feelings. For eleven of them it also trusts the text model's own label, above a limit measured on GoEmotions. A clearly surprised face can add "surprised". The finer feeling never contradicts the combined emotion.

## Speech to text

- **Detect:** Whisper small finds the language, and the Urdu-trained model writes Urdu.
- **Urdu:** always the Urdu-trained model, when it is installed.
- **English, and Urdu + English:** Groq's larger Whisper when it is turned on, otherwise Whisper small.
- **All-English speech with "Urdu + English" chosen:** Whisper small notices it, and it is written down as English. Written down as Urdu, 16 such clips lost every word.
- **Hindi** script is never shown or converted.

Module: `ml/groq_asr.py` and `backend/pipeline.py`. Models: [the Urdu model](https://huggingface.co/abdullah090809/whisper-small-urdu-fyp-v5) (Apache-2.0).

## Wording replies

The planner first decides what kind of reply fits. Groq then writes the words, using the conversation and ECHON's rules, and the answer is checked for language, script, length and readability. A reply that fails is asked for once more, then the next model gets the turn.

- **Never sent to Groq:** replies about danger or despair, urgent medical symptoms, unsupported language and unclear recordings.
- **When the main model is out of quota:** a smaller backup answers ordinary messages. It never answers someone who is sad, angry, afraid or in distress. It once told a lonely student that hostel loneliness "has its own fun". ECHON's own phrases are used instead.
- **Limits:** 100 replies a day per model on the current account. See [Groq monitoring](ECHON_groq_model_monitoring.md).

## ECHON's voice

[Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (Apache-2.0) with a blend of its voices, so ECHON always sounds like the same person. `ml/roman_speech.py` works out how to say Roman Urdu. Whisper could transcribe the speech almost word for word. No people have rated how natural it sounds.

## Combining signals

`ml/fusion.py` starts from voice 0.60, words 0.40 and face 0.30, lowers a signal that is unreliable, and scales the rest to add up to one. The weights were compared on 3,000 paired Urdu clips, where the combination scored 45.0%. They are not learned by a model.

**The combined scores are estimates of what was expressed.** They are not proof of what someone feels, and must not be used as a diagnosis.
