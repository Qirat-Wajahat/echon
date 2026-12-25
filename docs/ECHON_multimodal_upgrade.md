# ECHON multimodal upgrade (December 2026)

This report covers what changed, how each part was measured, and what still does not work well. Every figure comes from a file in `ml/reports/` that the listed script can write again.

Every graph is also in [Figures for the report](REPORT_FIGURES.md).

## What ECHON does now

![How ECHON works](figures/01_architecture.png)

1. **Words.** The text model reads 28 emotions. For combining with voice and face they are grouped into six: angry, disgust, fearful, happy, neutral and sad. On top of those six, ECHON names 22 finer feelings such as lonely, guilty, proud or stressed.
2. **Voice.** A new voice model listens to how the words were said.
3. **Face (optional).** If the person turns the camera on, their expression is read in the browser. Pictures are never sent or saved; only a few numbers go with the message. On a Windows laptop with an infrared camera, that camera can be used instead.
4. **Fusion.** The available signals are combined. When they disagree, ECHON may gently ask about it, but only if the voice reading is reliable enough.
5. **Reply.** The planner chooses what kind of reply fits, using the conversation so far. Groq words it when available, and ECHON's own phrases are used otherwise.
6. **Speech.** ECHON says the reply in its own voice.

## Results

All figures are for people, recordings or photos the model did not see in training. With six emotions, guessing scores about 17%.

### Understanding spoken Urdu

"Apni udasiyon ka sabab kya sunaun" used to be written down as "حقید عداسوں کا سبت کیا سنہوں گے". It now comes out as "اپنی اداسیوں کا سبب کیا سناؤں گی؟" on a laptop. On the live server the same recording starts with "آپ کی" instead of "اپنی"; the rest is the same, and it is read as sad.

| Speech-to-text model, 120 UrduSER recordings | Words wrong | Letters wrong |
|---|---:|---:|
| Whisper small (before) | 48.0% | 24.9% |
| **Whisper small trained further on Urdu (now)** | **25.3%** | **14.4%** |

- **What changed:** Urdu speech goes to a version of Whisper small trained further on Urdu ([whisper-small-urdu-fyp-v5](https://huggingface.co/abdullah090809/whisper-small-urdu-fyp-v5), Apache-2.0). It is used when Whisper detects Urdu and when the person chooses Urdu.
- **A caution:** the model's page lists other Urdu recordings as its training data and does not mention UrduSER, but it does not fully list what its earlier versions learned from.
- **Weighing five wordings instead of one** gave 25.0%, which is no real difference, so one pass is used.
- **What stayed the same:** English, "Urdu + English" and language detection work as before. Hindi is still never turned into Urdu.
- **Groq's larger Whisper** got 47% of words wrong on the first 10 clips before its daily limit stopped the test, so Urdu now stays on ECHON's own model. English and mixed speech still use Groq when it is on.

![Mistakes in spoken Urdu](figures/10_urdu_speech.png)

- Install: `python ml/scripts/download_urdu_speech_model.py`. Script: `eval_urdu_asr.py`. Report: `urdu_asr_eval.json`.

### Finer feelings

Voices and faces cannot show the difference between lonely and guilty, so six emotions remain the common ground for combining signals. The finer feeling is added on top, and never contradicts the combined emotion.

| Where it comes from | Feelings | How often it is right |
|---|---|---|
| The person says it, in English, Urdu or Roman Urdu | all 22 | they said it; denials ("I'm not lonely") and other people's feelings are skipped |
| The text model hears it | grateful, loving, excited, amused, impressed, surprised, hopeful, disappointed, curious, proud, embarrassed | 52% to 97% of the time on unseen English comments |
| The face shows it | surprised | 85% on RAF-DB, 79% on FER2013 |

- The other eleven (lonely, guilty, hurt, grieving, jealous, nervous, stressed, frustrated, bored, confused, relieved) are only used when the person says so. For six of them the model has a similar label, but it was right too rarely or meant something else.
- ECHON answers the finer feeling: loneliness gets a different reply and question than guilt.
- The percentages are for English. The same labels in Urdu have not been measured.
- Module: `ml/feelings.py`. Script: `eval_feelings.py`. Report: `feelings_eval.json`.

### Voice

| Test set | Earlier model | New model | New model with noise added |
|---|---:|---:|---:|
| UrduSER (Urdu) | 30.4% | **44.7%** | 42.8% |
| RAVDESS (English) | 48.1% | **63.9%** | 56.7% |
| CREMA-D (English) | not measured | **65.2%** | 58.7% |

![Voice results](figures/04_voice_before_after.png)

- **How:** each clip is turned into a 1,536-number summary by the Whisper encoder that ECHON already loads for transcription. A linear classifier reads the emotion from it.
- **Training data:** 11,690 clips from 125 speakers, each used clean and with noise. Folds are split by speaker.
- **Confidence:** calibration error fell from 0.047 to 0.033, so a confidence of 0.6 means roughly a 60% chance of being right.
- **When ECHON may mention someone's tone:** only at a confidence of 0.55 or more. At that level "this voice sounds negative" is right 79% of the time in Urdu and 90% in English when negative and other speech are equally common. It was 72% in Urdu at the earlier limit of 0.40.
- Scripts: `extract_voice_embeddings.py`, `train_voice_model.py`. Report: `voice_model_v3.json`.

### Voice and words together

Measured on 3,000 UrduSER clips that have both a recording and a transcript.

| Reading | Accuracy | Macro-F1 |
|---|---:|---:|
| Words alone | 22.9% | 0.177 |
| Voice alone | 44.7% | 0.445 |
| Both, earlier voice model | 32.9% | |
| **Both, as deployed** | **45.0%** | 0.440 |

A sharper voice setting scored 45.6% but let the words decide only 11% of disagreements instead of 22%. These clips are labelled by how an actor performed a line, which favours the voice. In a real conversation the words matter more, so the more even setting is used.

Script: `eval_fusion_paired.py`. Report: `fusion_paired_eval.json`.

### Face

| Test set | Accuracy | Macro-F1 |
|---|---:|---:|
| RAF-DB test photos | **73.0%** | 0.600 |
| FER2013 test photos | **58.2%** | 0.479 |

- **How:** MediaPipe finds the face and measures 51 movements and the positions of 122 points. A small network turns these into the six emotions. Everything runs in the browser.
- **Strong:** happy (83%) and neutral (81%). **Weak:** fearful (36%), sad (49%) and disgust (49%, and only 9% on FER2013).
- **A larger image model** scored somewhat better on average in a small check, but would have added about 26 MB to the page.
- Scripts: `extract_face_features.py`, `train_face_model.py`. Report: `face_model.json`.

### Infrared camera

- **HP EliteBook and other Windows laptops:** browsers do not offer the infrared camera to web pages, but Windows offers it to programs. `tools/infrared_camera.py` is a small helper that passes its frames to ECHON's page on the same computer. The page uses it by itself when it runs, and the normal camera otherwise.
- **Privacy:** the helper answers only ECHON's page, never stores a frame, and turns the camera off three seconds after the page stops asking.
- **iPhone:** Apple gives the infrared Face ID sensor only to installed apps, not to websites. In Safari, ECHON reads the expression with the normal front camera. Using the sensor would need a separate iPhone app, built on a Mac.
- **Tested** with a stand-in picture, darkened and in grey, which was read correctly. **Not yet tested with the real infrared camera.** The nearest measured figure is 58.2%, on FER2013's grey photos.

### All three signals on real video

Measured on 360 short Urdu/Hindi video clips (UMED) with four emotions, 90 of each. Guessing scores 25%. Half the clips were used to check the settings and the other half for these figures:

| Reading, 180 clips | Accuracy | Macro-F1 |
|---|---:|---:|
| Words | 29.4% | 0.287 |
| Face (163 clips where it was visible) | 44.2% | 0.422 |
| Voice | 57.2% | 0.565 |
| Voice and words | 58.3% | 0.585 |
| **Voice, words and face** | **59.4%** | **0.599** |

![Combining signals](figures/09_three_signals.png)

- **Each added signal helped a little.** With 180 clips the uncertainty is about 7 points either way, so this shows that combining does no harm and probably helps, not by how much.
- **The face's share** (0.30) was compared with others from 0 to 0.8. Anything from 0.2 to 0.8 scored within about 2 points, so it stays modest: a face is a hint.
- Words score low partly because they come from ECHON's own transcript of noisy TV-style clips, and the labels describe the acting.
- Script: `eval_three_signals.py`. Report: `three_signals_eval.json`.

### Roman Urdu text

A trained add-on was tried and **is not used**.

| Held-out test | Current reader | With the add-on |
|---|---:|---:|
| ECHON's own Roman Urdu messages (31) | **48.4%** | 32.3% |
| ECHON's own mixed messages (30) | 63.3% | 63.3% |
| EDiReF TV dialogue, balanced (319) | 27.3% | **36.1%** |

It learned from 9,280 sentence pairs and 3,595 lines of TV dialogue, and got better at that style but worse at the way people write to ECHON. Mixing the two readers did not help either. Reports: `roman_adapter_before.json`, `roman_adapter_after.json`.

Two clear errors were fixed by rule. "Mujhe bohat tanhai mehsoos hoti hai" (I feel very lonely) no longer reads as happy. Someone who speaks of their own sadness as a question, like "apni udasiyon ka sabab kya sunaun", is read as sad and comforted, not told "I can't look that up".

## How ECHON treats people

These rules come from published work on emotional support, and are enforced in `ml/responses.py`, `ml/llm_responder.py` and the tests.

- **Acknowledge the feeling before offering advice.** Validation lowers distress; jumping to solutions often does not. ([Harvard Health](https://www.health.harvard.edu/blog/validation-defusing-intense-emotions-202308142961))
- **Ask whether the person wants ideas or just wants to talk.** Support works best when it matches what was wanted.
- **Never argue with a feeling,** and stay steady when someone is angry or afraid.
- **Treat an expression as a hint.** People scowl when they concentrate and smile when they are uncomfortable. ([Barrett et al., 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6640856)) ECHON never tells someone what they feel from their face.
- **Be honest about being a program.** ECHON does not claim a body, a past or human feelings.
- **Comfort comes before anything else.** "I can't go on anymore" gets consolation and one gentle question: is everything too much, or have there been thoughts of ending your life? There is no emergency number, only a small link to a trained listener. If the answer is "just tired", ECHON stays with that.
- **A number appears only when it is needed:** when someone says they want to die or are not safe, or that a friend might harm themselves. Even then the comfort and the question come first, and 1122 comes last. Asking directly does not plant the idea: a review of 13 studies found no increase in suicidal thoughts. ([Dazzi et al., 2014](https://www.cambridge.org/core/product/FCAEE9E5BC840D76CF10AEBECD921AC9))
- **None of this is playful.** Echo stops smiling and celebrations are off. The link goes to a [directory of helplines in Pakistan](https://findahelpline.com/countries/pk); private numbers are not listed because published sources disagree about them. These replies are fixed and never written by a language model.
- **Someone who is hurting never gets a second-best reply.** Groq's main model allows 100 replies a day. When it ran out, the smaller backup told a lonely student that hostel loneliness "has its own fun". The backup now answers only ordinary messages; ECHON's own words are used for anyone sad, angry, afraid or in distress.

![How ECHON responds to distress](figures/02_safety_flow.png)

## The interface

- Echo is one drawn character that listens, thinks, talks and reacts to the mood. Its colour also sets the mood of the page.
- **Hands-free mode** notices when someone stops talking, answers aloud, then listens again. Tapping Echo interrupts it.
- **Copy Echo's face** teaches four expressions with the camera and explains what each one can and cannot tell you.
- **Breathe with Echo** guides one minute of slow breathing.
- Light and dark themes, phone, tablet and desktop layouts, and a calmer version for people whose device asks for reduced motion.

## ECHON's own voice

ECHON speaks with [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (Apache-2.0), using a blend of its voices. One voice reads the whole reply, including mixed Urdu and English, and `ml/roman_speech.py` works out how to pronounce Roman Urdu.

- **Speed:** 7.4 seconds of speech took 3.5 seconds on a 4-core laptop. The voice loads in the background when the server starts, and so does the slow first step of listening. On the live server the first Urdu voice message after a start took 4.8 seconds instead of 20.8.
- **If the server is slow:** after 9 seconds the device's own voice takes over, if it has one for the language.
- **Checked by** having Whisper transcribe the speech, which it did almost word for word. No people have rated how natural it sounds.
- Install it with `python ml/scripts/download_voice_model.py` (about 200 MB).

## Limitations

- **Urdu voice reading is right less than half the time on its own.** It is a hint that is combined with the words, not a verdict.
- **Most training speech and many training photos are acted or posed.** Everyday emotion is subtler, so expect lower accuracy in real use.
- **Roman Urdu is the weakest language for reading emotion:** about half right on held-out messages. Training for it did not help (see above).
- **About one Urdu word in four is still misheard** on acted TV-style speech, and spoken Urdu can still be taken for Hindi in Detect mode. Choosing "Urdu" avoids that.
- **Finer feelings are found by the words used,** so an unusual way of saying it can be missed.
- **Without Groq, or after its daily limit, replies come from ECHON's own phrases.** They are safe and in the right language but less varied.
- **Not tried by hand yet:** a real infrared camera, and the page on a real iPhone.
- **ECHON is not a therapist or an emergency service.**

## Data and licences

| Source | Used for | Terms |
|---|---|---|
| RAVDESS | Voice training | Non-commercial (CC BY-NC-SA 4.0) |
| CREMA-D | Voice training | Open Database License |
| UrduSER | Voice training | see [DATASETS.md](DATASETS.md) |
| RAF-DB | Face training | Research use only |
| FER2013 | Face training | see [DATASETS.md](DATASETS.md) |
| UMED | Testing only | No licence stated |
| EDiReF | Roman Urdu text (experiment, not used) | No licence stated |
| GoEmotions | Testing the finer feelings | Apache-2.0 |

These terms are fine for coursework and research. **Check them, or retrain without RAVDESS and RAF-DB, before any commercial use.** None of the datasets are in the repository.
