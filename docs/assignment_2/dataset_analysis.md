# ECHON Dataset Analysis Report

> **Written for Assignment 2.** The voice model it mentions (a Random Forest) has since been replaced, and photo and speech datasets have been added. The current list is in [Datasets](../DATASETS.md).

## 1. Project and dataset overview

ECHON is a browser-based prototype that recognises emotion from both speech and written text, combines the available signals, and uses a response planner to prepare a cautious reply. The project needs separate data sources because vocal emotion and textual emotion describe different evidence:

- **Audio datasets** represent emotion in the acoustic signal. They are used to train the local random forest that classifies six shared emotions.
- **Text evaluation datasets** represent emotion in words and context. ECHON uses a pretrained multilingual text classifier and small, local test sets rather than a locally trained text emotion dataset.
- **Conversational annotation data** tests whether contextual human judgments agree with or expose limitations in text-emotion predictions.
- **Metadata and transcripts** connect the Urdu speech clips to their utterance text, actor, recording, and acted-emotion labels.

No model is trained in this report. The data analysis below is based only on files present in the repository.

### 1.1 Dataset inventory

| Dataset or data file | Actual scope in the repository | Main role in ECHON |
|---|---:|---|
| Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS), speech subset | 1,440 WAV files; 24 actors; 8 original emotion categories | English speech for local audio-emotion training and speaker-independent evaluation |
| Urdu Speech Emotion Recognition (UrduSER) corpus | 3,500 WAV files and 3,500 metadata rows; 10 actors; 7 acted emotions | Urdu speech and paired transcripts for local bilingual audio training, text evaluation, and fusion evaluation |
| RAVDESS extracted feature table (`features.csv`) | 1,440 rows, 33 acoustic features plus emotion and actor | Derived RAVDESS training feature data |
| UrduSER extracted feature table (`features_urdu.csv`) | 3,000 rows after excluding boredom, 33 features plus emotion, actor, language, and dataset | Derived Urdu training feature data |
| Combined bilingual feature table (`features_combined.csv`) | 4,056 rows: 1,056 RAVDESS + 3,000 UrduSER | Final table used to train the current combined six-emotion audio model |
| Author text development set (`text_eval.csv`) | 133 examples | Language identification and text-emotion development/regression checks |
| Author text held-out set (`text_eval_heldout.csv`) | 65 examples | Separate text/language held-out regression check |
| Contextual text test set (`text_context_eval.csv`) | 48 examples | Tests negation, mixed signals, positive words with negative meaning, hope, and short/long neutral text |
| Conversational emotion annotation workbook | 153 messages, 42 conversation identifiers, two annotator columns | Human contextual labels for conversational text evaluation |
| UrduSER reference transcripts | 3,000 six-class transcripts corresponding to the retained Urdu audio rows | Difficult/noisy text benchmark and paired voice-text evaluation |

The pretrained text model `Horizon-Labs/multilingual-emotions-small` is a model artifact, not a repository dataset. The JSON report files and local audio recordings under `ml/samples/` are evaluation outputs or examples, not additional training datasets.

## 2. Dataset details

### 2.1 RAVDESS speech subset

- **Official dataset name:** Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS), audio-only speech subset.
- **Original source:** Zenodo, archived as `Audio_Speech_Actors_01-24.zip`. Repository download link: <https://zenodo.org/record/1188976/files/Audio_Speech_Actors_01-24.zip>.
- **Purpose:** Supply acted English speech and acoustic features for ECHON's bilingual local audio classifier.
- **Format:** 1,440 WAV files, organised in `ml/data/ravdess_data/Actor_01` through `Actor_24`.
- **Actors:** 24, with 60 clips per actor.
- **Original labels:** neutral, calm, happy, sad, angry, fearful, disgust, and surprised.
- **Original class counts:** neutral 96; calm 192; happy 192; sad 192; angry 192; fearful 192; disgust 192; surprised 192.
- **Class counts in the combined model:** angry 192, disgust 192, fearful 192, happy 192, neutral 96, and sad 192. Calm and surprised are excluded because UrduSER does not provide matching labels.
- **Language/script:** English, Latin script.
- **Recording metadata:** The filename encodes modality, vocal channel, emotion, emotional intensity, statement, repetition, and actor number. The extracted table retains actor and emotion, but not the complete filename metadata.
- **Sample features:** Each extracted row contains 33 numerical features:
  - RMS mean and standard deviation
  - zero-crossing-rate mean and standard deviation
  - pitch mean and standard deviation
  - spectral centroid
  - 13 MFCC means
  - 13 MFCC standard deviations
- **Preprocessing:** Audio is resampled to 22,050 Hz, converted to mono, and read from offset 0.5 seconds for a historical 3-second training window. Feature extraction is implemented in `ml/audio_features.py`.
- **Known restrictions:** The exact emotional expressions are acted, not spontaneous; the corpus contains only two fixed statements; it is English-only; and calm/surprised are removed from the current shared-label model.

### 2.2 UrduSER

- **Official dataset name:** UrduSER. The repository does not verify a single original upstream download URL.
- **Original source:** The repository contains `UrduSER_Description.xlsx`, a cleaned metadata CSV, an extracted local copy, and an invalid HTML-prefixed `ml/data/urduser.zip`. The source URL is therefore not stated as verified in this report.
- **Purpose:** Supply acted Urdu speech, transcripts, speaker metadata, and paired audio/text examples.
- **Format:** 3,500 WAV files and one 11-column metadata table.
- **Actors:** 10, each with 350 metadata rows and 5 male plus 5 female actors.
- **Gender distribution:** 1,750 male and 1,750 female records.
- **Original labels:** غصہ (anger), خوف (fear), بوریت (boredom), ناگواری (disgust), خوشی (happiness), غیر جانبدار (neutral), and افسردہ (sadness).
- **Original class counts:** 500 in each of the seven emotions.
- **Retained class counts:** 500 each for angry, fearful, disgust, happy, neutral, and sad after boredom is excluded.
- **Language/script:** Urdu, Urdu/Persian-Arabic script in transcripts.
- **Metadata:** transcript, emotion, gender, actor name, actor ID, sample format, sample rate, file format, declared duration, file name, and serial number.
- **Sample features:** The same 33-feature table described for RAVDESS. The metadata also provides a text transcript and acted emotion.
- **Preprocessing:** Metadata whitespace was cleaned and rewritten into `metadata_clean.csv`; boredom rows are excluded from the combined model; audio is resampled and features are extracted using the shared 22,050 Hz, 3-second window.
- **Known restrictions:** The upstream source URL and licence are not verified in the local checkout. The recordings are acted, the emotional label may not be explicit in the words, and the metadata duration field has some values inconsistent with the WAV-based measurements.

### 2.3 Combined and extracted audio feature tables

`features_combined.csv` contains 4,056 rows and 37 columns: 33 numeric feature columns, emotion, actor, language, and dataset. The two source actor namespaces are kept distinct (`ravdess_Actor_XX` and `urdu_actor_XX`) so that cross-validation can group by speaker.

![Combined emotion distribution](figures/combined_emotion_distribution.png)

![Audio language distribution](figures/audio_language_distribution.png)

### 2.4 Author text evaluation data

#### `text_eval.csv`

- **Format:** CSV with `text`, `language`, `emotion`, and `note`.
- **Total:** 133 rows.
- **Emotion counts:** neutral 26; happy 22; sad 22; angry 21; fearful 21; disgust 21.
- **Language counts:** English 32, Urdu script 30, Roman Urdu 35, code-switched 30, and Devanagari/Hindi 6.
- **Purpose:** Development checks for language identification and text emotion.
- **Missing values:** No missing `text`, `language`, or `emotion`; 120 of 133 `note` values are blank.
- **Duplicates:** No exact duplicate records and no duplicate text values.
- **Invalid labels:** None among the six emotion columns.
- **Known limits:** Author-written, small, and used during development rather than as an independent population benchmark.

#### `text_eval_heldout.csv`

- **Format:** CSV with the same four fields.
- **Total:** 65 rows.
- **Emotion counts:** happy 12, angry 11, neutral 11, fearful 11, sad 10, disgust 10.
- **Language counts:** Roman Urdu 31, code-switched 30, Devanagari/Hindi 3, English 1.
- **Purpose:** Held-out language and regression check for later text/language changes.
- **Missing values:** No missing core fields; 60 blank `note` values.
- **Duplicates:** No exact duplicate records or duplicate text values.
- **Invalid labels:** No invalid emotion labels.
- **Known limits:** Small and still an author-written set.

### 2.5 Contextual text evaluation data

`text_context_eval.csv` contains 48 rows with `text`, `language`, `acceptable`, and `category`.

- **Languages:** English 12, Urdu 12, Roman Urdu 13, code-switched 11.
- **Format:** Multiple acceptable emotions are pipe-separated, for example `sad|neutral`.
- **Counts of acceptable emotion annotations:** sad 24, neutral 16, angry 12, happy 12, disgust 4, fearful 4.
- **Missing values:** None.
- **Duplicates:** No exact duplicate records or duplicate text values.
- **Invalid labels:** None of the individual pipe-separated labels are outside the six shared emotions.
- **Purpose:** Evaluate ambiguity and conversational rules such as negation and mixed signals.

### 2.6 Conversational human annotation data

The workbook `ml/data/eval/conversational_emotion_annotations.xlsx`, sheet `Conversation Annotations`, contains 153 messages from 42 conversation identifiers.

- **Language distribution:** English 76, Roman Urdu 42, Urdu 28, code-switched 7.
- **Annotator 1 normalised distribution:** neutral 59, sad 26, disgust 25, fearful 18, angry 13, unclear 7, happy 5.
- **Annotator 2 distribution:** sad 41, neutral 40, unclear 20, angry 19, fearful 18, disgust 13, happy 2.
- **Missing values:** No missing core text or label fields. The optional comments column has 144 blank values.
- **Duplicates:** 14 repeated message text values; no exact row duplicates and no duplicate message IDs.
- **Label quality:** After converting capitalisation and removing two leading hyphen markers, every label is in the permitted set. Raw validation found two A1 entries beginning with `- Angry` or `- Disgust`; these are formatting variants rather than unknown emotion names.
- **Agreement:** 79 of 153 normalised labels agree exactly (51.63%).

The JSON export `conversational_emotion_labels.json` contains the same 153 exported items. At inspection time, none of the items contains human labels; it is an export sheet, while the XLSX is the human-labelled workbook.

## 3. Dataset structure

### 3.1 Audio

RAVDESS files are WAV audio in a 48 kHz, 24-actor folder hierarchy. Direct WAV inspection found durations from 2.936 seconds to 5.272 seconds, with a mean of 3.701 seconds. UrduSER files are 44.1 kHz WAV files. Direct WAV inspection found durations from 0.534 seconds to 18.704 seconds, with a mean of 3.129 seconds.

UrduSER metadata has 32-Bit Float WAV files, 41100 Hz sample rate, and 10 actor IDs. The declared duration field is integer-valued and ranges from 0 to 17 seconds. There are no missing metadata fields, no duplicate metadata rows, no duplicate file names, no missing metadata-linked WAV files, and no extra WAV files outside the 3,500 metadata rows.

The feature extraction code uses librosa. MFCC values describe a short-time spectral shape; 13 coefficients and their standard deviations are stored, along with RMS energy, zero-crossing rate, estimated pitch, and spectral centroid. MFCC and acoustic feature values therefore depend on sample rate. This is why training and inference both resample to 22,050 Hz.

The combined table is not row-aligned to raw audio filenames. It is one derived feature vector per retained clip, plus actor and corpus identity. It also contains no missing numeric values and no infinite values.

### 3.2 Text

The text CSVs store raw or author-written text, an explicit language label, and a conventional emotion label or acceptable labels. The context set also gives a category explaining why the example is ambiguous or contextual.

The text evaluation sets contain no missing core fields and no duplicate examples. Hindi-tagged Devanagari rows are intentionally unsupported rather than reassigned to Urdu. UrduSER transcripts contain native-script Urdu and acted emotion labels. These labels are audio labels, not independent natural-language emotion annotations.

There are 7 repeated UrduSER transcript strings among 3,500 metadata rows. This is a text-level repetition, not a duplicate row; the matching audio files are distinct. The 153 conversational workbook has 14 repeated message texts, as the same short phrases can occur in different conversations or positions.

## 4. Exploratory data analysis

### 4.1 Audio class distributions

| Dataset / table | Emotion | Count | Percentage |
|---|---|---:|---:|
| RAVDESS raw | neutral | 96 | 6.67% |
| RAVDESS raw | calm | 192 | 13.33% |
| RAVDESS raw | happy | 192 | 13.33% |
| RAVDESS raw | sad | 192 | 13.33% |
| RAVDESS raw | angry | 192 | 13.33% |
| RAVDESS raw | fearful | 192 | 13.33% |
| RAVDESS raw | disgust | 192 | 13.33% |
| RAVDESS raw | surprised | 192 | 13.33% |
| UrduSER original | all seven emotions | 500 each | 14.29% each |
| UrduSER retained feature table | each of angry, disgust, fearful, happy, neutral, sad | 500 | 16.67% each |
| Combined feature table | angry, disgust, fearful, happy, sad | 692 each | 17.06% each |
| Combined feature table | neutral | 596 | 14.69% |

The original RAVDESS distribution has one minority label, neutral, at 96 versus 192 in every other category. The UrduSER original and retained distributions are equal. The combined distribution is mildly imbalanced: 96 fewer neutral rows than RAVDESS and 692 vs 596 in the five other shared emotions compared with neutral.

![RAVDESS emotion distribution](figures/ravdess_emotion_distribution.png)

![UrduSER emotion distribution](figures/urdu_emotion_distribution.png)

### 4.2 Language distributions

- RAVDESS feature rows: English 1,056 after shared-label filtering.
- UrduSER feature rows: Urdu 3,000.
- Combined feature rows: Urdu 3,000 (73.96%) and English 1,056 (26.04%).
- Development text set: 32 English, 30 Urdu, 35 Roman Urdu, 30 code-switched, 6 Hindi-tagged.
- Held-out text set: 31 Roman Urdu, 30 code-switched, 1 English, 3 Hindi-tagged.
- Context text set: 13 Roman Urdu, 12 English, 12 Urdu, 11 code-switched.
- Conversation workbook: 76 English, 42 Roman Urdu, 28 Urdu, 7 code-switched.

The combined audio table therefore contains almost three times as many Urdu rows as English rows. This is an actual corpus-size difference, not an assumption.

![Text language distribution](figures/text_language_distribution.png)

![Text emotion distribution](figures/text_emotion_distribution.png)

### 4.3 Missing values and duplicates

| Table | Missing core values | Exact duplicate rows | Other relevant duplication |
|---|---:|---:|---|
| RAVDESS feature table | 0 | 1 duplicate group (2 rows) | None outside feature table |
| UrduSER feature table | 0 | 0 | 7 duplicate transcript strings in metadata |
| Combined feature table | 0 | 1 duplicate group (2 rows) | One row pair for `ravdess_Actor_07`, happy |
| UrduSER metadata | 0 | 0 | No duplicate file names or serial numbers |
| `text_eval.csv` | 0 core values | 0 | 120 blank notes |
| `text_eval_heldout.csv` | 0 core values | 0 | 60 blank notes |
| `text_context_eval.csv` | 0 | 0 | 0 |
| Annotation workbook | 0 core values | 0 | 14 repeated message texts; 144 blank comments |

The exact duplicate RAVDESS feature pair is for `Actor_07`, happy. It could be caused by repeated versions or feature vectors that round to identical values. The raw table does not retain filenames, so the source pair cannot be identified from the feature file alone.

### 4.4 Feature statistics

The following selected statistics are actual values from the extracted tables.

| Table | Feature | Minimum | Mean | Standard deviation | Maximum |
|---|---|---:|---:|---:|---:|
| RAVDESS | rms_mean | 0.000412 | 0.013358 | 0.017164 | 0.135991 |
| RAVDESS | zcr_mean | 0.068664 | 0.225162 | 0.067607 | 0.419235 |
| RAVDESS | pitch_mean | 0.000000 | 282.945717 | 225.442128 | 2049.195098 |
| RAVDESS | spectral_centroid | 1575.840540 | 2810.563089 | 354.127158 | 3908.718429 |
| UrduSER | rms_mean | 0.003643 | 0.113023 | 0.047179 | 0.367030 |
| UrduSER | zcr_mean | 0.021125 | 0.089837 | 0.038168 | 0.325281 |
| UrduSER | pitch_mean | 0.000000 | 234.687189 | 202.282454 | 2061.146369 |
| UrduSER | spectral_centroid | 513.709870 | 1718.740987 | 535.147006 | 4702.753127 |
| Combined | rms_mean | 0.000412 | 0.087706 | 0.059692 | 0.367030 |
| Combined | zcr_mean | 0.021125 | 0.124555 | 0.07538 | 0.419235 |
| Combined | pitch_mean | 0.000000 | 250.167567 | 209.176081 | 2061.146369 |
| Combined | spectral_centroid | 513.709870 | 2004.463575 | 690.283146 | 4702.753127 |

The feature scales differ substantially between RAVDESS and UrduSER. In particular, RMS mean and spectral centroid differ in range and mean. Standardisation is used before training to reduce the effect of feature scale.

![RMS distribution](figures/rms_mean_distribution.png)

![Pitch distribution](figures/pitch_mean_distribution.png)

![Spectral centroid distribution](figures/spectral_centroid_distribution.png)

## 5. Class imbalance investigation

### 5.1 RAVDESS

| Emotion | Count | Percentage |
|---|---:|---:|
| neutral | 96 | 6.67% |
| calm | 192 | 13.33% |
| happy | 192 | 13.33% |
| sad | 192 | 13.33% |
| angry | 192 | 13.33% |
| fearful | 192 | 13.33% |
| disgust | 192 | 13.33% |
| surprised | 192 | 13.33% |

**Result:** Neutral is the minority, while every other original class is the majority of the equal 192-row groups. This is a meaningful 2:1 ratio (96 versus 192), so the original eight-class table has class imbalance. However, neutral is not extremely rare.

After filtering to the six shared classes, neutral remains 96 versus 192 for each retained non-neutral class. This could reduce recall or precision for neutral if a classifier favours the larger classes.

### 5.2 UrduSER

The original seven emotions each contain exactly 500 rows (14.29% each). The retained six emotions each contain exactly 500 rows (16.67% each).

**Result:** There is no class imbalance in the original UrduSER emotion distribution or in the classes passed to the combined model. Under-sampling or oversampling is not justified by emotion-count imbalance in UrduSER.

### 5.3 Combined audio feature table

| Emotion | Count | Percentage |
|---|---:|---:|
| angry | 692 | 17.06% |
| disgust | 692 | 17.06% |
| fearful | 692 | 17.06% |
| happy | 692 | 17.06% |
| sad | 692 | 17.06% |
| neutral | 596 | 14.69% |

**Majority classes:** angry, disgust, fearful, happy, sad. **Minority class:** neutral.

**Result:** The difference is 96 samples, or 13.88% fewer neutral rows than the five 692-row classes. This is mild imbalance. It could still affect neutral-versus-emotion errors, but it is less severe than a highly imbalanced dataset.

### 5.4 Text development sets

The 133-row development set is approximately balanced across its six emotion labels: the largest class is neutral at 26 (19.55%) and the smallest classes are disgust/fearful/angry at 21 (15.79% each). The 65-row held-out set ranges from 10 sad and 10 disgust to 12 happy, with 11 angry, 11 neutral, and 11 fearful. Its largest class is happy at 18.46%; each of the 10-row classes is 15.38%. This is mild and should not be called severe.

The context set has multi-label rows, so counts are not mutually exclusive class labels. Sad appears 24 times and neutral 16; angry/happy 12, disgust/fearful 4. These annotations measure contextual categories rather than a conventional six-way class split.

The conversational workbook is not a balanced gold benchmark: neutral is majority in A1 after normalisation (59), sad is majority in A2 (41), and only 51.63% normalised agreement is observed. The disagreement itself is evidence of label ambiguity, not evidence that one annotator is necessarily wrong.

## 6. Possible balancing techniques

No balancing method is applied in this repository or in this report.

### 6.1 Numerical audio features

- **Random oversampling:** Can duplicate entire feature vectors from neutral or another minority class. It is simple but may duplicate actor-specific patterns. Oversampling is generally less suitable than class weights when the dataset is only mildly imbalanced.
- **Random undersampling:** Could remove rows from four of the 692-row classes in the combined table or neutral-relevant RAVDESS rows, but it would discard valid data and may remove speaker coverage. It is not currently attractive because the minority neutral class is only moderately smaller.
- **Class weights:** This is suitable for the Random Forest and can assign more penalty to neutral errors. It should be configured only during training. Speaker-independent validation must still use actor groups.
- **SMOTE:** SMOTE and related methods operate on numerical feature vectors and can generate synthetic points between similar audio rows. It could be considered for neutral in `features_combined.csv`, but only inside each training fold and with speaker separation. Standardising features before SMOTE is preferable. SMOTE is not applied here.
- **Audio augmentation:** This can create additional variants of raw audio through noise, pitch or gain changes, time stretching, or window variation. It may help recording-condition robustness, but augmentation must preserve the emotion label and must be done only on training audio or training folds. It must not copy the same recording into both training and validation.

### 6.2 Text data

- **Random oversampling:** Can duplicate text examples, but repeated examples add little linguistic diversity and may amplify author-specific wording.
- **Random undersampling:** Discards text examples and is generally unsuitable for small, author-written sets.
- **Class weights:** Useful when a neural text model is fine-tuned or retrained. For ECHON's pretrained classifier, class weights are not currently controlled by these evaluation sets.
- **SMOTE:** Usually inappropriate for raw text strings. It could be applied only to fixed numerical embeddings, not to plain text rows, and with care against mixing unrelated sentences.
- **Text augmentation:** Possible techniques include controlled paraphrasing, back-translation, and synonym substitution. Such techniques are risky for emotion, negation, and mixed-script text, so semantically preserved examples are required. The small author sets are not currently training data.

### 6.3 Validation and test protection

Validation and test data must remain unchanged. Balancing a validation or test set would alter its natural class frequencies and can make performance appear better or more confident than it would be in real use. Oversampling or augmentation must be restricted to the training portion of each cross-validation fold. Speaker, conversation, and duplicate-text checks are also needed so that one speaker or one repeated message does not leak between folds.

## 7. Dataset limitations

The following limitations are supported by repository evidence:

1. **Limited corpus size.** The text development/held-out/context sets contain only 133, 65, and 48 examples. They are appropriate for checks but not broad population benchmarks.
2. **Author dependence.** The text CSVs are author-written and small. The report cannot claim that they represent all speakers or real-world writing styles.
3. **Mixed language coverage is uneven.** The combined audio table has 3,000 Urdu and 1,056 English samples. The text sets cover English, Urdu, Roman Urdu, code-switching, and Hindi-tagged Devanagari, but with small and uneven class/language counts.
4. **Acted audio and limited content.** RAVDESS is acted and uses fixed statements. UrduSER is also an acted emotional-speech corpus. Both can differ from spontaneous conversations.
5. **UrduSER source traceability.** The repository has data and metadata but cannot verify the upstream URL or licence from the local files alone. `urduser.zip` is not a usable archive.
6. **Label quality in UrduSER transcripts.** The transcript label describes the acted voice emotion, not necessarily emotion expressed in the words. This makes it a difficult text benchmark.
7. **Human annotation disagreement.** Two annotators agree in 51.63% of rows after normalisation. Conversational emotion is context-dependent and ambiguous.
8. **Repeated text.** There are 7 duplicate UrduSER transcript strings and 14 repeated message texts in the conversational workbook. They should be considered in deduplicated or grouped splits.
9. **Recording-condition differences.** RAVDESS uses 48 kHz WAV files, while UrduSER uses 44.1 kHz WAV files. The combined features are resampled to 22,050 Hz, but corpus recording quality and acoustic conditions can still encode corpus identity.
10. **Mild neutral imbalance.** RAVDESS neutral and combined-model neutral are minorities. The effect is possible but was not measured as model-performance degradation in this report.
11. **One exact feature-vector duplicate pair.** The RAVDESS and combined feature tables contain one pair of exact duplicate feature vectors for happy/Actor_07. This may indicate recording metadata or feature repetition; without filenames it cannot be resolved from the feature table.
12. **No separate untouched final audio test partition.** The repository trains the final combined model on all 4,056 rows after cross-validation; it does not preserve a separate final test partition. Thus the cross-validation should not be reported as a conventional held-out test result.
13. **Limited real conversation coverage.** Most authored text examples are isolated sentences or short messages. The conversational set provides only 153 items across 42 conversations and is not a large real-user dataset.

Potential data leakage should be controlled, not assumed. The repository uses actor-grouped cross-validation and unique actor names across corpora. For future text splits, conversation ID and repeated message text should be grouped because independent-looking rows can belong to the same speaker or topic.

## 8. References

1. Livingstone, S. R., & Russo, F. A. (2018). “The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS).” *PLOS ONE*, 13(5), e0196391. DOI: <https://doi.org/10.1371/journal.pone.0196391>.
2. RAVDESS Zenodo archive used by the repository: <https://zenodo.org/record/1188976/files/Audio_Speech_Actors_01-24.zip>.
3. McFee, B., Raffel, C., Liang, D., Ellis, D. P. W., McVicar, M., Battenberg, E., & Nieto, O. (2015). “librosa: Audio and Music Signal Analysis in Python.” *Proceedings of the 14th Python in Science Conference*. <https://librosa.org/>.
4. Pedregosa, F., et al. (2011). “Scikit-learn: Machine Learning in Python.” *Journal of Machine Learning Research*, 12, 2825–2830. <https://scikit-learn.org/>.
5. Breiman, L. (2001). “Random Forests.” *Machine Learning*, 45, 5–32. DOI: <https://doi.org/10.1023/A:1010933404324>.
6. Demszky, D., Movshovitz-Attias, D., Ko, J., Cowen, A., Nemade, G., & Ravi, S. (2020). “GoEmotions: A Dataset of Fine-Grained Emotions.” *ACL 2020*. <https://aclanthology.org/2020.acl-main.372/>.
7. Horizon-Labs, “multilingual-emotions-small” model card. <https://huggingface.co/Horizon-Labs/multilingual-emotions-small>.
8. Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., & Sutskever, I. (2023). “Robust Speech Recognition via Large-Scale Weak Supervision.” *ICML*. <https://arxiv.org/abs/2212.04356>.

The repository itself also provides relevant implementation evidence:

- [`docs/DATASETS.md`](../DATASETS.md)
- [`ml/audio_features.py`](../../ml/audio_features.py)
- [`ml/scripts/combine_datasets.py`](../../ml/scripts/combine_datasets.py)
- [`ml/scripts/train_model_combined.py`](../../ml/scripts/train_model_combined.py)
- [`ml/scripts/eval_text_emotion.py`](../../ml/scripts/eval_text_emotion.py)

## 9. Verification summary

The report's main counts were cross-checked against actual repository files:

| Verification item | Actual result |
|---|---:|
| RAVDESS WAV files | 1,440 |
| RAVDESS feature rows | 1,440 |
| UrduSER WAV files | 3,500 |
| UrduSER metadata rows | 3,500 |
| UrduSER retained feature rows | 3,000 |
| Combined feature rows | 4,056 |
| Development text rows | 133 |
| Held-out text rows | 65 |
| Context text rows | 48 |
| Human annotation workbook rows | 153 |
