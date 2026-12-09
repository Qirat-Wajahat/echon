# Datasets

Counts below distinguish the original files/metadata in the working tree from rows used to build the model. Counts were checked against the local WAV files, CSV row counts, dataset-combination scripts, and evaluation CSVs. A file being present does not establish its upstream provenance.

## Audio datasets used for training and paired evaluation

| Dataset | Origin | Original data available here | Samples used for audio training | Labels and language | Processing and split |
|---|---|---:|---:|---|---|
| RAVDESS audio-only speech | `ml/scripts/download_dataset.py` points to the Zenodo file `https://zenodo.org/record/1188976/files/Audio_Speech_Actors_01-24.zip`. The working tree contains 1,440 WAV files and a valid zip with 1,440 WAV entries. | 1,440 acted English speech WAV files from 24 actors; two fixed statements. | `features.csv` contains 1,440 rows. The combined six-class model uses **1,056** rows; 192 each for angry, disgust, fearful, happy, and sad, plus 96 neutral. Calm (192) and surprised (192) are excluded from the combined model because they are not shared with UrduSER. | English; original RAVDESS categories: neutral, calm, happy, sad, angry, fearful, disgust, surprised. Combined classes: angry, disgust, fearful, happy, neutral, sad. | One 3-second segment starting 0.5 seconds into each clip; 33 acoustic features; actor IDs retained. Training script uses six-fold `GroupKFold` by actor for evaluation, then fits the saved final model on all included rows. No separate final test partition is saved. |
| UrduSER | The current tree contains `ml/data/urduser/metadata_clean.csv`, 3,500 WAV files, and `UrduSER_Description.xlsx`. The original upstream download/source URL is **not verified**. `ml/data/urduser.zip` is not a valid ZIP in this checkout (it begins with HTML), so do not use it as an archive. | 3,500 acted Urdu WAV files and 3,500 metadata rows: seven classes with 500 samples each. Metadata includes transcripts, actor IDs, labels, and recording fields. | `features_urdu.csv` contains **3,000** feature rows: 500 for each of angry, fearful, disgust, happy, neutral, and sad. The 500 boredom files are omitted. | Urdu; original labels: anger (`غصہ`), fear (`خوف`), boredom (`بوریت`), disgust (`ناگواری`), happiness (`خوشی`), neutral (`غیر جانبدار`), sadness (`افسردہ`). Boredom is excluded from the common six-label model because RAVDESS has no matching class. | Same 33-feature, 3-second segment method. Six-fold group validation uses actor groups; prefixes keep English and Urdu actor IDs distinct. The combined model is fitted on all retained rows after validation. The dataset also supplies transcripts for text and paired voice/text evaluations; label describes acted vocal emotion, not necessarily the transcript's word-level emotion. |

### Combined audio feature table

`ml/data/features_combined.csv` has **4,056 rows**: 1,056 RAVDESS plus 3,000 UrduSER. It has six shared labels (596 neutral rows; 692 rows for each of the other five labels). Each row has 33 acoustic values plus emotion, actor, language, and source-dataset columns. Feature construction is in `ml/audio_features.py`; combination and excluded labels are explicit in `ml/scripts/combine_datasets.py`.

The 33 acoustic features are RMS mean/std, zero-crossing-rate mean/std, pitch mean/std, spectral centroid, 13 MFCC means, and 13 MFCC standard deviations. Training features use 22,050 Hz. Backend inference resamples to this rate and uses overlapping windows, then averages window predictions.

## Text and transcription evaluation datasets

These small in-repository sets are for evaluation/regression checks; they are not training data for the pretrained text model.

| Dataset/file | Size and content | Labels/purpose | Split and limitations |
|---|---|---|---|
| `ml/data/eval/text_eval.csv` | 133 author-written text examples: 32 English, 30 Urdu-script, 35 Roman Urdu, 30 code-switched, and 6 Devanagari examples tagged `hindi`. | Emotion labels use the six ECHON emotions; Devanagari rows test that unsupported input is rejected. Used for language-ID and text-emotion development checks. | No train/test split. Hand-written by one author; not a representative benchmark. |
| `ml/data/eval/text_eval_heldout.csv` | 65 author-written examples: 31 Roman Urdu, 30 code-switched, 1 English, and 3 Devanagari examples. | Emotion and language regression check for later spelling/topics; Hindi-tagged Devanagari is expected to be unsupported. | A separate held-out author set, written after the Roman Urdu lexicon was frozen according to the existing report. Small and still from one author. |
| `ml/data/eval/text_context_eval.csv` | 48 contextual messages: 12 English, 12 Urdu-script, 13 Roman Urdu, and 11 code-switched. | Multi-label acceptable emotion annotations and categories including hope-not-happiness, negation, mixed signals, positive words with negative meaning, short messages, and neutral long messages. Evaluates contextual text-handling changes. | Evaluation only; no training split. Author-written and small. |
| UrduSER reference transcripts (`metadata_clean.csv`) | 3,000 transcripts from the six non-boredom categories. | Text-emotion and paired fusion evaluation; the same 3,000 clips have corresponding audio features. | Evaluation labels describe acted audio emotion, which may not be expressed in transcript words. Used as a difficult text benchmark, not an independent conversational corpus. |
| RAVDESS reference sentences | Two fixed English sentences repeated across the acted clips. | English ASR checks in `ml/scripts/eval_whisper_language.py`. | Evaluation only; a constrained transcription test, not open-domain speech. |

The evaluation reports in `ml/reports/` are output artifacts, not additional source datasets. The local recordings in `ml/samples/` are examples and test inputs, not training rows. No additional public emotion datasets named in older reports are actually used to train the current runtime models.

## Processing and split summary

- The audio Random Forest is trained on the combined RAVDESS and UrduSER feature table. RAVDESS `calm` and `surprised`, and UrduSER `boredom`, are excluded to align six shared labels.
- Evaluation scripts use six actor-grouped folds to avoid putting the same speaker in both train and validation fold. The final serialized combined model is then trained on all 4,056 rows; there is no separate untouched final test split in the repository.
- Text evaluation scripts use manually labeled CSVs or UrduSER transcripts. The multilingual text model itself is loaded pretrained; these sets are not used to fine-tune it.
- Whisper is pretrained and is only evaluated on samples from the audio corpora; no Whisper training or fine-tuning occurs in this project.
