# ECHON project overview

## What ECHON is

ECHON is a companion you can talk to in English, Urdu or a mix of the two. It pays attention to what you say, how you say it and, if you allow the camera, how you look. It remembers the conversation, chooses a fitting reply, and says it aloud in its own voice.

ECHON is a computer program and says so. Its readings of emotion are estimates, not a medical or psychological assessment.

![How ECHON works](figures/01_architecture.png)

## The problem

Most emotion software reads one signal, usually text. But "I'm fine" can mean very different things depending on the voice and face behind it. Software that does notice sadness often answers badly: it gives advice nobody asked for, or shows an emergency number to someone who is only tired.

ECHON aims to:

- read words, voice and face together, and keep each reading visible;
- work in English, Urdu script, Roman Urdu and mixtures of them;
- respond the way research on emotional support recommends: understand first, advise only if wanted;
- stay friendly, natural and sometimes funny, without pretending to be human;
- keep working without a paid AI service.

## Main features

| Feature | What it does |
|---|---|
| Voice and text chat | Record up to 60 seconds, or type. Hands-free mode keeps a spoken conversation going. |
| Emotion from words | Reads 28 labels and groups them into six emotions: angry, disgust, fearful, happy, neutral and sad. |
| Emotion from voice | Reads the same six from how the words were said. |
| Emotion from the face (optional) | Reads expression on the user's own device. Pictures never leave it. Works with an infrared camera on Windows laptops. |
| Combining | Weighs each signal by how far it can be trusted. |
| Finer feelings | Names 22 feelings such as lonely, guilty, proud or stressed, and answers those. |
| Conversation memory | Tracks topic, corrections, earlier turns and what the user asked for. |
| Care | Comforts first. An emergency number appears only when there is danger. |
| Own voice | Speaks English, Urdu and Roman Urdu with one consistent voice. |
| Echo | A drawn character that listens, thinks, talks and reacts. Also an expression game and a breathing exercise. |

## Languages

| Input | Handling |
|---|---|
| English | Supported |
| Urdu in Urdu script | Supported |
| Roman Urdu (Urdu in English letters) | Supported; emotion reading is weakest here |
| English mixed with either form of Urdu | Supported |
| Hindi script (Devanagari) | Not supported; ECHON says so and does not analyse it |
| Speech not recognised as English or Urdu | Not used; ECHON asks the user to choose a language, repeat or type |

See [the language policy](ECHON_language_policy.md).

## Results in brief

Measured on people, recordings or photos the models did not see in training. With six emotions, guessing gives 17%.

| Part | Result |
|---|---|
| Voice emotion, Urdu | 44.7% (30.4% with the earlier model) |
| Voice emotion, English | 63.9% on RAVDESS, 65.2% on CREMA-D |
| Facial expression | 73.0% on RAF-DB, 58.2% on FER2013 |
| Voice, words and face together (four emotions, 180 clips) | 59.4%; guessing gives 25% |
| Words wrong when writing down Urdu speech | 25.3% (48.0% before) |

The graphs are in [Figures for the report](REPORT_FIGURES.md). Methods and details are in [the multimodal upgrade report](ECHON_multimodal_upgrade.md).

## Limitations

- **Urdu voice reading is right less than half the time on its own.** It is a hint that is combined with the words.
- **Most training speech and many training photos are acted.** Expect lower accuracy with everyday emotion.
- **Roman Urdu is the weakest language** for reading emotion: 47% on 30 held-out messages.
- **About one Urdu word in four is misheard** on acted, TV-style speech.
- **Combining three signals was tested on only 180 clips,** so the gain is smaller than the margin of error.
- **Finer feelings depend on the words used,** so unusual wording can be missed.
- **The recognition of danger and of medical symptoms uses written rules.** It can miss unusual wording and is not a clinical check.
- **Groq gives 100 replies a day per model** on the current account. After that ECHON uses its own, less varied phrases.
- **Some training data may not be used commercially.** See [Datasets](DATASETS.md).
- **ECHON is a prototype,** not a therapist or an emergency service.

## More

[Architecture](SYSTEM_ARCHITECTURE.md) · [Workflow](PROJECT_WORKFLOW.md) · [Models](MODELS_AND_AI.md) · [Datasets](DATASETS.md) · [Setup](SETUP_AND_USAGE.md)
