# Figures for the project report

Fourteen figures, ready to use. Each has a caption you can copy, what to say about it, and where the numbers come from. The pictures are in `docs/figures/`.

To draw them again after new measurements: `python ml/scripts/make_report_figures.py`. The numbers are read from the result files in `ml/reports/`, not typed in.

| Report section | Figures |
|---|---|
| System design | 1, 2 |
| Data | 3 |
| Results: voice | 4, 5 |
| Results: face | 6, 7 |
| Results: combining signals | 8, 9 |
| Results: speech to text | 10, 11 |
| Results: words and feelings | 12, 13 |
| Experiments that did not work | 14 |

## Figure 1. System architecture

![Figure 1](figures/01_architecture.png)

**Caption:** *ECHON's architecture. Voice, text and an optional facial expression are read separately, combined, and used with the conversation so far to choose a reply.*

**Say:** Danger and despair are recognised from the words, separately from the combined emotion. The face is read inside the browser, so pictures are never sent.

## Figure 2. Responding to distress

![Figure 2](figures/02_safety_flow.png)

**Caption:** *How ECHON responds to distress. Comfort always comes first; an emergency number appears only when there is danger.*

**Say:** This replaced an earlier version that showed 1122 to anyone who said "I can't go on anymore".

## Figure 3. Training data

![Figure 3](figures/03_training_data.png)

**Caption:** *Data used to train the voice model (11,690 recordings, 125 speakers) and the face model (24,440 photos).*

**Say:** Only about a quarter of the voice data is Urdu, from 10 speakers. This helps explain why Urdu results are lower.

**Source:** `voice_model_v3.json`, `face_model.json`

## Figure 4. Voice emotion before and after

![Figure 4](figures/04_voice_before_after.png)

**Caption:** *Accuracy of voice emotion for speakers the model had never heard, for the earlier and new models, with six emotions.*

**Say:** On Urdu, accuracy rose from 30.4% to 44.7%. The new model loses 2 to 7 points when noise is added. The earlier model was not measured on CREMA-D.

**Source:** `audio_eval.json`, `voice_model_v3.json`

## Figure 5. Where the voice model makes mistakes

![Figure 5](figures/05_voice_confusion.png)

**Caption:** *Confusion matrices for voice emotion on unseen speakers. Each row adds up to 100%.*

**Say:** In Urdu, anger and sadness are recognised best and fear worst (26%). Fear is spread over all the other emotions, so it is not confused with just one.

**Source:** `voice_confusion.json`

## Figure 6. Where the face model makes mistakes

![Figure 6](figures/06_face_confusion.png)

**Caption:** *Confusion matrices for facial expression on test photos. Each row adds up to 100%.*

**Say:** Happy faces are easy (82% to 83%). Subtle expressions are often read as neutral. On small grey photos, disgust is mostly mistaken for anger.

**Source:** `face_model.json`

## Figure 7. Voice and face compared by emotion

![Figure 7](figures/07_emotions_by_signal.png)

**Caption:** *Share of each emotion recognised from the voice (UrduSER) and from the face (RAF-DB).*

**Say:** The signals have different strengths: the face is better for happy and neutral, the voice for sad. That is the reason for combining them. The two test sets differ, so compare the pattern, not the exact heights.

**Source:** `voice_confusion.json`, `face_model.json`

## Figure 8. Choosing the weight of the voice

![Figure 8](figures/08_fusion_weight.png)

**Caption:** *Accuracy on 3,000 Urdu recordings with transcripts, for different shares given to the voice.*

**Say:** Results are nearly flat from 0.6 upwards. ECHON uses 0.6, so that words still count: these recordings are labelled by how a line was acted, which favours the voice.

**Source:** `fusion_paired_eval.json`

## Figure 9. Combining voice, words and face

![Figure 9](figures/09_three_signals.png)

**Caption:** *Accuracy with four emotions on 180 Urdu/Hindi video clips. Lines show the 95% range.*

**Say:** Accuracy rises with each added signal, from 57.2% (voice) to 59.4% (all three). The ranges overlap, so this shows that combining does no harm, but does not prove an improvement.

**Source:** `three_signals_eval.json`

## Figure 10. Understanding spoken Urdu

![Figure 10](figures/10_urdu_speech.png)

**Caption:** *Mistakes when writing down 120 Urdu recordings, before and after changing the speech model. Lower is better.*

**Say:** Wrong words fell from 48.0% to 25.3%. The new model was trained further on Urdu by its publisher, not by this project.

**Source:** `urdu_asr_eval.json`

## Figure 11. Speech engines by language

![Figure 11](figures/11_speech_engines.png)

**Caption:** *Words wrong with Whisper small and Groq's larger Whisper, by language. Lower is better.*

**Say:** Groq halves the mistakes in mixed speech, so ECHON uses it there when it is turned on. This test was run before the Urdu model of Figure 10 was added. The mixed clips are computer voices, so real speech will be harder.

**Source:** `asr_codeswitch_test.json`, `asr_groq_turbo_test.json`

## Figure 12. Finer feelings

![Figure 12](figures/12_finer_feelings.png)

**Caption:** *How often ECHON is right when the text model names a finer feeling, on unseen English comments.*

**Say:** Only feelings that were right more than half the time are used. The other eleven, such as lonely or guilty, are used only when the person says so. The number inside each bar is how often the feeling was heard: proud (11) and embarrassed (25) are the least certain.

**Source:** `feelings_eval.json`

## Figure 13. Emotion from typed messages

![Figure 13](figures/13_text_by_language.png)

**Caption:** *Accuracy of emotion from typed messages, by language, with 30 messages in each group.*

**Say:** The blue bars are the fairer figures, because those messages were kept aside while ECHON was built. Roman Urdu is the hardest. With 30 messages, one message changes the result by 3 points.

**Source:** `text_eval_v4_dev.json`, `text_eval_v4_heldout.json`

## Figure 14. An experiment that did not help

![Figure 14](figures/14_roman_urdu_experiment.png)

**Caption:** *Effect of extra training on Roman Urdu text. The add-on improved on TV dialogue but got worse on messages written to ECHON, so it was not used.*

**Say:** The model learned the style of its training data, not the way people write to ECHON. Reporting this shows that changes were tested before being accepted.

**Source:** `roman_adapter_before.json`, `roman_adapter_after.json`

## Words to use carefully in the report

- **"Accuracy" here is for acted speech and posed or web photos.** Everyday emotion is subtler.
- **Voice figures are for unseen speakers.** Say so, because figures for known speakers are usually higher.
- **Four emotions or six:** Figure 9 uses four (guessing gives 25%). The others use six (guessing gives 17%).
- **No people have tested ECHON's replies or voice in a study.** Do not claim that it improves wellbeing.
