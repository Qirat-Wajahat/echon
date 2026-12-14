# ECHON project overview

## What ECHON is

ECHON is a local web application for conversational voice and text input. It estimates the emotion expressed by a message and, for recordings, the emotion suggested by acoustic features. It uses those estimates and the conversation history to select a supportive reply. Emotion recognition here is an uncertain software estimate, not a medical or psychological assessment.

## Problem and objectives

The project explores whether considering both a person's words and the sound of their voice can give a more useful conversational signal than text alone. It aims to:

- accept either speech or typed text;
- handle English and several English–Urdu writing styles;
- keep audio and text predictions separate, show how fusion was calculated, and treat disagreement cautiously;
- return a usable local response without requiring an external language-model account.

## Main features

- Browser microphone recording, live waveform display, and a 60-second recording cap.
- Typed multi-turn conversations, stored in the browser.
- Speech transcription, language checks, audio-quality assessment, and vocal-profile summaries.
- Six shared emotion labels: `angry`, `disgust`, `fearful`, `happy`, `neutral`, and `sad`.
- Fixed-weight, reliability-adjusted score fusion and a separate disagreement interpreter.
- Rule-based response planning with phrase banks; optional Groq-based reply wording.
- Dialogue-act, intent, topic, and bounded conversation-state tracking for small talk, activities, jokes, waiting/arrival, questions, advice, corrections, and follow-ups.
- Pattern-based urgent-symptom routing and voice-transcription uncertainty handling; unclear voice input prompts the user to repeat, while typed messages are not marked transcription-uncertain.
- Mixed English–Urdu message rendering that isolates opposite-direction text without changing its content.
- A curated local advice library for common student and everyday situations, with repetition-aware reply selection.
- Optional language-selection control for English or Urdu speech.

## Supported input languages

| Input | Current handling |
|---|---|
| English | Supported |
| Urdu in Urdu script | Supported |
| Urdu written in Latin letters (Roman Urdu) | Supported |
| English mixed with Urdu script | Supported |
| English mixed with Roman Urdu | Supported |
| Devanagari text or transcription | Unsupported; text is withheld from emotion analysis and Groq |
| Speech not confirmed as English or Urdu | Marked uncertain; transcription is withheld |

In automatic speech mode, Whisper must identify English or Urdu and the combined English/Urdu language probability must meet the configured threshold. Choosing English or Urdu explicitly is a user declaration that selects the decode language; it does not verify the spoken language. See [the language policy report](ECHON_language_policy.md).

## What is distinctive in this implementation

ECHON does not treat the fused label as a fact about the user. It exposes separate modality readings and uncalibrated fused scores, then gates conversational comments about voice/text differences on audio quality, model confidence, text strength, and recent clarification history. Roman Urdu words are transliterated only for the text classifier; the user's message is not rewritten.

## Current limitations

- Both trained audio classifiers use hand-crafted acoustic features and acted datasets. Evaluation reports show weak generalization, particularly across speakers and corpora.
- The text classifier is pretrained on multilingual, machine-translated GoEmotions data. Roman Urdu support relies on lexicon-based preparation, not Roman Urdu fine-tuning.
- Whisper small may not confirm Urdu speech in automatic mode; such transcripts are withheld rather than guessed. Users can select Urdu.
- Emotion scores and fused scores are not calibrated probabilities of a person's feelings.
- The disagreement layer is deliberately conservative and can miss genuine differences.
- Local replies use fixed phrase banks and lightweight keyword/intent rules. The optional LLM can phrase a reply but is not the safety or emotion-classification layer.
- The self-harm/crisis response is pattern-triggered and not crisis care; no deployment-specific crisis line is configured. A separate urgent-medical route recognizes a limited set of symptom phrases and mentions 1122 in Pakistan or local emergency services elsewhere. Neither route is clinical triage.
- Medical, activity, and conversational intent detection use hand-maintained rules; unfamiliar wording can be missed. The 0.5 transcript-confidence threshold and segment rule are heuristic, not calibrated word-accuracy estimates.
- The optional Groq model requires network access and sends the transcript/message, recent history, and structured analysis to the provider.
- This is a prototype, not a clinical or production support service. Evaluation data is limited and largely acted or author-written.

See [models and AI](MODELS_AND_AI.md), [datasets](DATASETS.md), [setup and usage](SETUP_AND_USAGE.md), and the [current conversation-quality and mixed-script rendering report](ECHON_conversation_quality_and_bidi_report.md) for implementation details and test evidence.
