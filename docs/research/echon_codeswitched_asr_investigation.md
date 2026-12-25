# ECHON: English–Urdu Code-Switched Speech Recognition

> **Historical report.** It describes ECHON when it was written, and parts have changed since. For ECHON as it is now, see the [project overview](../PROJECT_OVERVIEW.md), [models](../MODELS_AND_AI.md) and the [multimodal upgrade](../ECHON_multimodal_upgrade.md).

**Scope:** Read-only investigation of the current speech-to-text path and public ASR research/model documentation. This report recommends an evaluation and architecture; it does not change code, models, data, configuration, or training.

**Status:** This investigation predates integration of the user-selected
Urdu/mixed code-switch prompt. The current implementation adds that prompt to
the whole-recording Urdu decode when the user selects Urdu; it is not a
dedicated code-switch model, automatic switch detector, or per-span decoder.
See the later
[`conversation and code-switch implementation report`](../ECHON_conversation_and_codeswitch_report.md)
for current behavior and evaluation, and
[`the language policy`](../ECHON_language_policy.md) for automatic-mode rules.

## Evidence labels and summary

- **Verified in ECHON:** directly visible in the current repository implementation or its checked-in evaluation outputs.
- **Published/model-card evidence:** claims documented by the cited paper, repository, or model card; not independently reproduced here.
- **Hypothesis:** a plausible explanation to test, not a result established by a reference-transcript benchmark.
- **Recommendation:** proposed future work, not an implemented feature.

### Main conclusion

The strongest verified cause of the reported failure is that ECHON treats language as a **recording-level Whisper decision**, while the product supports English–Urdu speech that can switch languages within a sentence. The decoder is called once for the recording; the result has one `info.language` and `info.language_probability`. ECHON does not obtain a language label for each word or Whisper segment, nor does it route portions of the recording to different language decoders. A forced English or Urdu choice likewise applies to the whole recording.

This explains how one language/script can dominate a mixed clip, and why selecting Urdu can preserve some Latin English while still producing Urdu-script spellings or losing words. The existing text-language classifier and English-word recovery are post-ASR text operations: neither can restore speech that the ASR omitted or misrecognized.

There is **qualitative evidence, not a WER result**: the recorded `englishUrdu.m4a` sample was automatically labelled `hi` with probability about `0.846` and produced Devanagari text that ECHON withheld. A forced-Urdu run kept some English words in Latin script but produced visibly garbled text in the Urdu portion. The sample has no verified reference transcript, so it cannot establish a score or prove the general failure rate.

The recommended architecture is to keep the current English and Urdu routes intact and add a third, explicitly code-switched route only after evaluating a genuinely mixed-language candidate on manually verified recordings. None of the reviewed multilingual model cards proves reliable English–Urdu code-switch transcription merely by listing English and Urdu separately.

## 1. Current ECHON transcription pipeline

### 1.1 Model and decode path

**Verified in ECHON:** [backend/pipeline.py](../../backend/pipeline.py#L46-L49) loads `faster-whisper`'s multilingual `small` checkpoint on CPU with `compute_type="int8"`. [transcribe_audio](../../backend/pipeline.py#L103-L144) decodes the uploaded recording at 16 kHz, with one `transcribe()` call for the whole clip. The decoder options include:

- `task="transcribe"`; no translation task is selected.
- `beam_size=1` and `best_of=1`.
- temperatures `[0.0, 0.2, 0.4, 0.6]` and a compression-ratio fallback threshold of `2.4`.
- `condition_on_previous_text=False`.
- VAD enabled, with a 500 ms minimum silence duration.

These settings are not language-switch detectors. The VAD setting identifies silence, not a change from English to Urdu. The single-beam/single-best settings favor a lightweight decode; whether alternatives or different decoding parameters improve mixed-speech accuracy must be tested rather than assumed. The inline comment that the small model “supports ... mixed-language speech” is not a measured code-switch result.

With automatic selection, the pipeline uses Whisper's one `info.language` as the recording-level detected language. The app language allowlist is `en` and `ur`; unsupported labels, including `hi`, are not converted to Urdu and do not trigger an automatic Urdu retry. Where Whisper supplies its language-probability distribution, ECHON also sums English and Urdu probability mass and marks it uncertain if the sum is below `0.5`. This is a policy gate for the **recording-level prediction**, not a method for identifying the language of every span.

When the user selects English or Urdu, `language=<selection>` is passed to the same full-recording decode. It is not a per-word language hint or a mixed-language mode. The server API accepts `spoken_language` as `en` or `ur`; all other values fall through to automatic detection ([backend/main.py](../../backend/main.py#L195-L202)).

### 1.2 What happens to Whisper segment information

The pipeline materializes Whisper's segment iterator and preserves each segment's text, start/end times, `no_speech_prob`, `avg_logprob`, and `compression_ratio` in the API result. The transcript used downstream is formed by joining segment text with spaces. Segment details are also returned as `whisper_segments` when speech is accepted ([backend/pipeline.py](../../backend/pipeline.py#L144-L159), [backend/pipeline.py](../../backend/pipeline.py#L515-L529)).

Therefore, it is not accurate to say that ECHON discards **all** segment-level information. It retains segment timestamps and selected decoding statistics. However:

1. The pipeline does not request word timestamps, so these are Whisper segment spans, not word-level alignments.
2. No language label is attached to each segment, and ECHON does not run an audio language identifier over each segment.
3. Segment boundaries are not used to re-decode or route a language switch.
4. The full `all_language_probs` distribution is used only during the automatic support check; the API exposes the top language and its probability, not the full distribution.
5. If the language is uncertain or the output contains Devanagari, the transcript is withheld and the returned segment list is empty.

The average of `1 - no_speech_prob` is currently called transcription confidence. `no_speech_prob` is a speech-presence measure, not a calibrated estimate that the words, language, or script are correct. `avg_logprob` is retained but is not used as segment-level language evidence or as a validated word-accuracy confidence score.

### 1.3 Post-ASR language and text handling

**Verified in ECHON:** [ml/language_id.py](../../ml/language_id.py#L64-L73) classifies already-transcribed text using script profile and lexical evidence, including Urdu-script evidence, Roman Urdu markers, and English markers. It can classify clauses as English, Urdu, Roman Urdu, or code-switched, but it does not hear the audio and cannot recover a word omitted by ASR. A text classifier can only label the text it receives.

[ml/mixed_script.py](../../ml/mixed_script.py#L1-L5) is a conservative postprocessor, not an ASR or general transliteration model. It maps a finite list of exact Urdu-script spellings to English words, with contextual guards and a confidence threshold. It may fix known variants such as certain spellings of “project” or “test”; it cannot restore arbitrary missing English vocabulary or reliably infer the original script of every word.

Devanagari output is rejected rather than shown, transliterated, or labelled Urdu. This is aligned with the product policy that Hindi is unsupported. It also means that a mixed clip whose decode emits Devanagari can be withheld as a whole; the current behavior does not salvage English or Urdu spans from that transcript.

### 1.4 Frontend selection and retry behavior

**Verified in ECHON:** [frontend/index.html](../../frontend/index.html#L77-L82) offers Detect, English, and “Urdu / mixed.” [frontend/js/app.js](../../frontend/js/app.js#L148-L153) persists that selection and submits it as `spoken_language` ([frontend/js/app.js](../../frontend/js/app.js#L310-L317)). A retry can submit the same stored audio with an English or Urdu override ([frontend/js/app.js](../../frontend/js/app.js#L385-L392)).

Although the UI label says “Urdu / mixed,” the server receives only `ur`; it applies Urdu decoding to the entire recording. This is a **user-selected global language decode**, not a dedicated code-switching decoder. The recovery notice also claims English mode “translates” Urdu speech. That wording is not evidence that the route performs dependable translation: the backend uses the transcription task and a forced language setting, and the actual output must be judged against a reference transcript.

The unsupported-language notice correctly does not silently map Hindi to Urdu and asks the user to choose. The choice can recover a transcript attempt, but cannot provide per-span language switching.

## 2. Root cause assessment

| Finding | Evidence and consequence | Confidence |
|---|---|---|
| One recording-level language decision governs automatic acceptance | `info.language` and `info.language_probability` are used for the recording. Only `en` and `ur` are accepted; a dominant `hi` result becomes unsupported/uncertain. | **Verified cause** of whole-clip rejection when Whisper selects an unsupported language. |
| Forced `en` or `ur` is global, not segment-specific | The UI and API pass one language code to one full-clip `transcribe()` call. The forced route is not instructed to switch language at word or segment boundaries. | **Verified architectural limitation**; likely contributes to loss or script drift in mixed clips. |
| No audio segment language identification or switch-aware decoding exists | Whisper segment timestamps are retained, but no language-per-segment output is produced or consumed. | **Verified limitation**; direct cause of there being no ECHON mechanism to assign different language treatment to different spans. |
| Automatic language detection can confuse Urdu speech with Hindi | The sample report detects `hi` at `0.8459`, emits Devanagari, and the application rejects the transcript. Hindi and Urdu share substantial spoken vocabulary/phonology, while their standard scripts differ; short, noisy, accented, or mixed audio can make language identification especially ambiguous. | The sample outcome is **verified**; its general prevalence and exact acoustic cause remain **unmeasured**. |
| Mixed words can be lost before text-language classification | The post-ASR classifier and finite English-word recovery see only the decoded transcript. If a word is omitted or heavily distorted, these operations have no acoustic evidence to restore it. | **Verified limitation**; exact contribution to user-observed errors requires references. |
| ASR confidence is not validated for word correctness | Current `confidence` is derived from `1 - no_speech_prob`; this is not an accuracy probability. | **Verified implementation detail**; any use of it to imply transcription reliability is a limitation. |

**Important distinction:** multilingual support means a model can recognize more than one language. It does not by itself establish that the model will preserve English and Urdu in the same utterance, identify switch boundaries, or output both scripts correctly.

## 3. Existing evaluation evidence and gaps

### 3.1 What current evaluations cover

- [ml/scripts/eval_whisper_language.py](../../ml/scripts/eval_whisper_language.py#L1-L17) evaluates a stratified UrduSER Urdu sample and English RAVDESS samples. It compares current automatic behavior and forced-language variants. The test corpus is not an English–Urdu code-switch benchmark.
- [ml/scripts/eval_mixed_script_transcription.py](../../ml/scripts/eval_mixed_script_transcription.py#L1-L21) can compare automatic, forced-Urdu, and legacy-prompt decoding. Its default controls are again UrduSER/RAVDESS. The `--sample` path can accept a reference, and the `--recordings` path accepts a folder and `references.csv`; this makes it a useful harness to extend into a real code-switch evaluation, but the existing default test set does not establish mixed performance.
- [ml/scripts/eval_speech_samples.py](../../ml/scripts/eval_speech_samples.py#L1-L10) explicitly describes its sample outputs as qualitative and notes that no reference transcripts are verified.
- [ml/reports/mixed_script_sample_eval.json](../../ml/reports/mixed_script_sample_eval.json#L1-L34) records one `englishUrdu.m4a` sample with `reference: null`, automatic `hi` detection, and a forced-Urdu transcript containing both scripts but apparent word errors.
- [ml/reports/speech_samples_eval.json](../../ml/reports/speech_samples_eval.json#L1-L17) likewise says “no verified reference transcripts”; it records automatic withholding for the mixed sample and both forced-language outputs.

### 3.2 What can and cannot be concluded

These outputs are useful **failure examples** for designing the next test. They show that the code can select `hi` for the supplied mixed clip, that the policy then withholds the Devanagari output, and that forcing Urdu produces a different transcript. They do **not** show whether the forced transcript is more or less accurate, because there is no human-verified reference. A fluent-looking output, high no-speech-derived confidence, or a favorable script profile cannot substitute for word-level comparison.

No code-switch WER, CER, language-span accuracy, script-preservation rate, or speaker-disjoint result was found in the cited local evaluation files. Do not infer a benchmark score from this single sample.

## 4. Model and approach comparison

The question for each candidate is not merely “does its language list contain English and Urdu?” It is “does published or locally measured evidence show that one decode preserves both languages and scripts during within-utterance switching?”

| Candidate | English and Urdu coverage | Evidence for same-utterance code-switching / script behavior | Footprint, CPU, and Windows | License and assessment |
|---|---|---|---|---|
| **ECHON's current faster-whisper / Whisper small** | Whisper is multilingual and includes English and Urdu. | The ECHON mixed sample demonstrates that output can vary by global decode mode, but has no verified reference. Whisper returns a recording-level language decision here; the current ECHON call has no segment LID or word timestamps. Mixed-script output is possible, not guaranteed. | Already configured for CPU `int8`, which is the strongest known compatibility baseline for this machine. Actual ECHON latency and peak RAM for the user's i5 should still be measured. | Whisper and faster-whisper repositories are MIT-licensed. **Best baseline to retain**, not sufficient evidence to treat mixed speech as solved. |
| **AI4Bharat IndicConformer Urdu / IN-22** | The Urdu checkpoint is Urdu-specific. The 600M multilingual model card lists 22 scheduled Indian languages including Urdu, but not English. Its inference example passes one target language code to the model. | No reviewed model-card evidence establishes English–Urdu switching in a single recording or preservation of English words in Latin script. An Urdu decoder may be useful for the Urdu-only route, but it is not evidence for a bilingual mixed route. The model card reports a Hindi WER of 13.2 on Vaani-Benchmark; that is neither Urdu performance nor code-switch evidence. | The individual Urdu model card describes a 120M-parameter model; the multilingual card describes 600M. Raw FP32 weight lower bounds are roughly 0.48 GB and 2.4 GB respectively, before runtime/activations. The model card uses NeMo/Transformers/ONNX tooling; it does not provide an ECHON-like Intel i5 CPU latency or peak-RAM result. Check Windows dependency support before any future trial. | AI4Bharat's card states MIT, but the Hugging Face model repositories are gated and require accepting access conditions (the multilingual card also asks to share Hugging Face information). Check terms for the exact checkpoint. **Not a code-switch solution as currently documented.** |
| **Qwen3-ASR 0.6B / 1.7B** | The official published supported-language table includes English and Hindi but does **not list Urdu**. | No official support or benchmark evidence found for Urdu–English code-switching. Qwen's multilingual claims cannot be extrapolated to Urdu or to intra-utterance switching. Hindi support is not Urdu support and would conflict with ECHON's policy if treated as a proxy. | Raw FP32 parameter-storage lower bounds are about 2.4 GB (0.6B) and 6.8 GB (1.7B), excluding framework, activations, and other runtime memory. CPU-only latency and peak RAM on a Windows i5 are not established by the published examples. | Model card lists Apache-2.0. **Do not select as an Urdu or mixed-language path without Urdu support and direct evidence.** |
| **Meta MMS-1B-All** | Its model card describes a 1B multilingual ASR model with language adapters and includes English and Urdu among its supported languages. | The documented workflow loads/sets a target-language adapter (e.g. `set_target_lang()` and `load_adapter()`). This is language-conditioned inference; its broad language count and monolingual adapter examples do not demonstrate switching within one clip or preserving both scripts. | One billion parameters imply about 4 GB of FP32 weights alone. Adapter loading, framework, and activations add overhead; CPU speed/RAM on the specified Windows laptop are unverified and likely make it a high-cost comparison. | Checkpoint is CC-BY-NC-4.0 (non-commercial); the model card's evaluation evidence is not an Urdu–English switch benchmark. **Possible research comparator, not first choice for a local consumer route.** |
| **Meta SeamlessM4T v2 large** | The model card lists both English and Urdu among its supported languages. | The multilingual ASR task supports language-specific output; the reviewed model card does not provide evidence that it transcribes a mixed English–Urdu utterance while preserving the original-language words and scripts. It can be a controlled candidate only if its ASR output behavior is explicitly tested, not presumed. | The model has roughly 2.3B parameters (about 9.2 GB for FP32 weights alone); framework/activations add substantially. This is a poor initial fit for 16 GB CPU-only inference absent a measured quantized/CPU configuration. | CC-BY-NC-4.0 (non-commercial). **Low-priority comparison** given license and hardware constraints; not a verified code-switch model. |
| **Urdu code-switch specialist research: Khan et al. (2023)** | Directly studies Urdu call-center speech mixed with English terms/numbers. | Authors report 5.2% WER for their hybrid HMM/CNN-TDNN system across isolated words/numbers and continuous spontaneous speech in noisy and clean conditions. The paper describes a data-centric, call-center/Roman-Urdu setting. The reported aggregate is not directly comparable to ECHON without matching transcript script, normalization, domains, splits, and scoring. It is a preprint; no independently reproduced result or ready-to-use model/data license was verified here. | A traditional hybrid system may be resource-efficient relative to a multi-billion-parameter model, but the preprint does not establish inference speed/RAM for ECHON's Windows setup. | The **paper** is CC-BY-NC-ND-4.0; this is not a license grant for any separate code, dataset, or model weights. **Most directly relevant published research lead**, but not a drop-in package based on the evidence checked. |

#### Hardware estimates: how to interpret them

The parameter-based figures above are arithmetic lower bounds only (`parameter count × bytes per value`, using four bytes for FP32). They do not predict peak process memory, decoding speed, real-time factor, or actual model file size. Quantization can reduce weight storage but can alter speed/accuracy and may not be available in the required Windows/CPU runtime. For this laptop, every future candidate must be measured locally on the same recordings, with peak process memory and elapsed time recorded; no such model benchmark was run for this report.

### 4.1 What published evidence does and does not say

1. **Whisper:** the official Whisper paper and repositories document a broad multilingual model; that is not a guarantee of within-utterance bilingual Urdu/English recognition. ECHON's actual configured call and its one reference-free sample are more relevant to the current behavior than a general language list.
2. **IndicConformer:** the model card establishes Urdu support and a target-language parameter. The reported Hindi benchmark cannot be used as evidence for Urdu, English, or code-switching accuracy.
3. **Qwen3-ASR:** the official language list is a gating issue: Urdu is not listed. A candidate that supports English and Hindi does not meet the stated policy or use case by inference.
4. **MMS / Seamless:** broad language coverage is useful for screening candidates, but the available documentation reviewed does not demonstrate original-script, code-switched Urdu–English ASR. Licensing and footprint also constrain their suitability for ECHON.
5. **Khan et al.:** this is the most directly relevant published work located. Its 5.2% WER is an author-reported result for a particular noisy telephonic/call-center corpus and evaluation setup. It must not be presented as an expected ECHON result or compared without the paper's corpus, normalization, and split details.

## 5. Recommended three-path architecture

**Recommendation — preserve existing functionality and separate the mixed use case.**

| Path | Routing intent | Decoder behavior | Guardrail |
|---|---|---|---|
| **1. English** | User explicitly chooses English, or automatic evidence supports an English-only recording. | Keep ECHON's existing English Whisper route and current response flow. | Do not use this route to translate Urdu or assume all Latin output is English. |
| **2. Urdu** | User explicitly chooses Urdu, or validated evidence supports an Urdu-only recording. | Keep ECHON's existing Urdu Whisper route and current response flow. | A global Urdu decode is for Urdu speech; it is not the mixed path. Preserve the existing no-Hindi-relabeling policy. |
| **3. English–Urdu mixed** | User explicitly chooses “mixed,” or a future calibrated switch detector routes a clip with adequate validated recall. | Use one candidate specifically evaluated for mixed English–Urdu input. Require it to preserve Urdu words in Urdu script and English words in Latin script, or clearly report unsupported/uncertain output. | Do not run two full transcripts and concatenate them. Do not infer “Urdu” from a Hindi prediction. Do not silently rewrite uncertain words. |

### 5.1 Why a third route is preferable to joining two transcripts

Running the entire recording through an English decoder and an Urdu decoder, then joining outputs, creates two hypotheses for the same time spans. Without reliable alignment, arbitration can duplicate words, drop valid words, or combine incompatible scripts. It also doubles inference work on the CPU laptop. Such a system needs a validated alignment and fusion method; simple concatenation is not one.

The first practical mixed-path experiment should be a **single decoder** that has demonstrated bilingual output on the evaluation set. Test the current Whisper automatic decode and any code-switch-specific model as complete transcript candidates. A prompt asking Whisper to preserve both scripts can be one controlled condition, but prompt instructions do not establish that it will do so; ECHON's existing legacy-prompt comparison is reference-free for the supplied mixed sample.

### 5.2 Segment language identification and alignment

Segment-level language identification can be valuable as a diagnostic sidecar: it can measure where the model or detector believes switches occur, help inspect timestamps, and expose dominant-language bias. It should not be presumed to repair ASR text.

If segment labels are ever used to route audio to language-specific decoders, test the difficult cases explicitly: very short switches, English loanwords embedded in Urdu, Roman-Urdu-like pronunciations, pauses, and switch points inside a clause. Over-segmentation can cut phonetic context; under-segmentation recreates the current dominant-language problem. Preserve timestamps and align every resulting word/segment to the original audio. Do not assign word-level certainty from segment-level language probabilities.

For the mixed path, the output contract should retain:

- original audio timestamps and word/segment alignment where supported;
- the exact recognized text and output script for each word;
- decoder/model identifier and explicit/automatic route;
- segment-level language evidence as a separate estimate, with uncertainty;
- any low-confidence or unsupported span without silently correcting it.

Until a mixed-language model passes evaluation, a direct user choice or an “unable to confirm” response is safer than silently forcing a dominant language.

## 6. Controlled evaluation plan

### 6.1 Dataset construction

Prepare one manually verified reference transcript per recording and run **identical audio** through every candidate and decoding condition. Keep train/development/test speakers and conversations disjoint if any model selection, prompt tuning, or fine-tuning is later performed. Do not use test transcripts to tune prompts, thresholds, or postprocessing.

The test set should contain separate, reportable strata:

1. Pure English controls.
2. Pure Urdu controls.
3. English-dominant English–Urdu mixed speech.
4. Urdu-dominant English–Urdu mixed speech.
5. Approximately balanced English–Urdu speech.
6. Short switches (including brief English technical terms inside Urdu and brief Urdu phrases inside English).
7. Longer language spans and switches at sentence/clause boundaries.
8. Multiple speakers, accents, genders/voices as appropriate, speaking rates, formal/informal styles, and clean/noisy recording conditions.

Include both Urdu-script output and English words in Latin script for mixed references. Decide in advance how Roman Urdu, English loanwords, repetitions, fillers, disfluencies, numbers, punctuation, and partial words are represented. Add word-level timestamps and language tags to the reference where segment accuracy is to be measured. At least one bilingual annotator should verify the exact spoken words and script assignments; disagreements should be adjudicated before the references become the scoring gold set.

Do not invent a fixed sample count before estimating speaker diversity and desired uncertainty. Use a development set to refine the annotation guide, then freeze a speaker-disjoint test set. Report the number of recordings, speakers, hours, and counts in each stratum once collected.

### 6.2 Metrics

Report overall results **and separate English, Urdu, and mixed-stratum results**; an aggregate score alone can hide a model that transcribes only the dominant language.

| Measure | Recommended definition/use |
|---|---|
| **WER** | Standard word substitutions + deletions + insertions divided by reference word count. Define normalization and tokenization before scoring. Report per language and per mix-ratio stratum; include macro-average across strata in addition to the pooled score. |
| **CER** | Character error rate under a documented Unicode normalization policy. Report Urdu-script CER separately from Latin-script English CER; do not normalize Urdu and Hindi scripts into one label. |
| **English/Urdu word preservation** | For each reference language, count correctly recognized words and deletions/insertions separately. Report retention/recall and precision as well as WER so that a model that drops all minority-language words cannot look acceptable. |
| **Script preservation** | For correctly aligned reference words, report the proportion of English words emitted in Latin script and Urdu words emitted in Urdu script. Also report wrong-script output separately from lexical errors; script correctness does not make a wrong word correct. |
| **Language-span accuracy** | Compare predicted language labels to word- or span-level reference labels. Report per-language precision/recall/F1 and macro F1; include switch-boundary precision/recall or boundary error with a stated timestamp tolerance. Do not count a whole-clip dominant-language label as segment accuracy. |
| **Latency** | Record model load time, warm transcription time, and audio duration; report real-time factor (processing time/audio duration) and median/p95 over the same clips. Separate cold and warm runs. |
| **Peak RAM** | Measure peak process working set/committed memory on the target Windows laptop, including model load and inference. Record quantization, runtime versions, and model-cache state. |
| **Abstention / unsupported behavior** | Report how often the system correctly asks for clarification or withholds unsupported speech, and how often it incorrectly withholds supported Urdu/mixed speech. Do not improve apparent accuracy by silently treating uncertain Hindi detections as Urdu. |

Use the same text-normalization code and reference conventions for every candidate. For Urdu, preserve script identity and document Unicode normalization (including Arabic presentation forms/diacritics if normalized). For English, document case, punctuation, contractions, and number normalization. Publish both normalized and, where useful, raw-script results so normalization cannot conceal transliteration or script errors.

### 6.3 Candidate comparison procedure

1. Freeze the recordings, annotations, speaker split, normalization, and metrics before comparing models.
2. Run the existing current automatic route, explicit English route, and explicit Urdu route as baselines. Do not silently replace any route.
3. Run each proposed mixed-language candidate on precisely the same mixed clips, with a separate run on pure English/Urdu controls to detect regressions.
4. Keep model version, decoder settings, quantization, prompt, and route fixed and logged for each run. A prompt/decoding tweak counts as a separate candidate.
5. Measure latency and peak RAM on the actual i5/16 GB Windows laptop; report cold and warm conditions.
6. Inspect errors by language ratio, switch duration, speaker, style, and noise. Report examples only with consent and do not use selected anecdotes as the result.
7. Choose a mixed-path candidate only if it improves the predeclared mixed metrics while retaining acceptable pure-language performance and fitting the target hardware. If none meets the requirements, retain a user-confirmation/uncertain outcome instead of claiming success.

## 7. Risks and limitations

- **No objective mixed benchmark yet:** the available local mixed sample has no verified reference; the code-switch failure rate is unknown.
- **Language ID and ASR are distinct tasks:** an utterance-level language guess cannot stand in for word-level LID, and a correct language guess does not ensure a correct transcript.
- **Urdu/Hindi policy:** spoken similarity can cause confusion, but Hindi remains unsupported. A low-confidence `hi` must remain unsupported/uncertain unless the user clarifies; it must not be automatically relabelled Urdu.
- **Script is part of the task:** Urdu-script words, Roman Urdu, and English words written in Latin script should not be collapsed into one generic “Latin/Urdu” score. Define whether ASR output is expected to use Urdu script for Urdu speech and preserve Latin English terms.
- **Text recovery can hallucinate/corrupt:** a dictionary postprocessor can only safely repair known patterns. Expanding it before measuring the raw decoder risks altering valid Urdu words into plausible English.
- **Latency and RAM are unmeasured for candidate models:** parameter counts and published GPU examples are not CPU benchmarks.
- **Licensing:** MIT and Apache-2.0 are permissive licenses, while CC-BY-NC-4.0 restricts commercial use. Paper licensing does not automatically license associated datasets, code, or weights. Verify the exact revision, checkpoint, dependencies, and deployment terms before distribution.
- **Research result transfer:** a call-center model trained/evaluated on telephony and Roman Urdu may not transfer to ECHON's microphones, conversational styles, script expectations, or speaker population.
- **Confidence misuse:** speech-presence confidence, language probability, and lexical correctness are different. Keep them separately named and evaluate calibration against annotated correctness if a confidence score is exposed.

## 8. Phased implementation plan (recommendation only)

### Phase 1 — Establish an independent baseline

Create the bilingual, speaker-disjoint evaluation set and annotations. Run the unchanged ECHON English/Urdu routes on pure-language controls and mixed clips. Report WER/CER, English/Urdu preservation, script preservation, and hardware measurements. This comes first because current sample outputs cannot quantify the error.

### Phase 2 — Compare viable mixed-path candidates

Use the same frozen recordings to test current Whisper automatic decoding, any carefully documented mixed-language prompt condition, and candidates with actual English–Urdu code-switch evidence. Prioritize a candidate only if Urdu is explicitly supported and the model has evidence for mixed utterances. Treat Qwen3-ASR as ineligible until official Urdu support is established; treat IndicConformer as an Urdu path candidate, not an English–Urdu model. Check the call-center preprint's artifacts and evaluation details before deciding whether its system can be reproduced.

### Phase 3 — Validate routing and segment evidence

Compare user-declared routing with any proposed automatic switch detector or segment-level LID. Measure false mixed-route triggers, missed switches, short-span performance, and boundary error. Keep segment-language estimates distinct from recognized words. Only auto-route when validation demonstrates acceptable behavior; otherwise request the user's language choice.

### Phase 4 — Add the third path behind explicit selection

If a model passes the accuracy, preservation, and hardware gates, integrate it as an isolated code-switch route while keeping current English and Urdu routes unchanged. Preserve output timestamps, scripts, and model metadata. Keep the existing unsupported-language policy and abstention behavior.

### Phase 5 — Regression and independent holdout

Repeat pure-English and pure-Urdu controls after integration. Evaluate once on a held-out conversation/speaker set that was not used for model selection, prompt design, thresholds, or postprocessing. Document per-language and per-switch results and the laptop's actual resource use before describing the feature as reliable.

## 9. References

### Project implementation and local evidence

- [backend/pipeline.py](../../backend/pipeline.py) — Whisper loading, decode options, recording-level language gate, segment data, withholding, and response fields.
- [backend/main.py](../../backend/main.py) — `/analyze` input and accepted `spoken_language` values.
- [frontend/index.html](../../frontend/index.html) and [frontend/js/app.js](../../frontend/js/app.js) — language selector, request, retry, and recovery language.
- [ml/language_id.py](../../ml/language_id.py) — text-based script/lexical language classification.
- [ml/mixed_script.py](../../ml/mixed_script.py) — exact-form, context-guarded English-word recovery.
- [ml/scripts/eval_whisper_language.py](../../ml/scripts/eval_whisper_language.py), [ml/scripts/eval_mixed_script_transcription.py](../../ml/scripts/eval_mixed_script_transcription.py), [ml/scripts/eval_speech_samples.py](../../ml/scripts/eval_speech_samples.py) — current evaluation harnesses.
- [ml/reports/mixed_script_sample_eval.json](../../ml/reports/mixed_script_sample_eval.json) and [ml/reports/speech_samples_eval.json](../../ml/reports/speech_samples_eval.json) — qualitative, reference-free mixed-sample evidence.

### Primary model and research sources

1. Radford et al., [“Robust Speech Recognition via Large-Scale Weak Supervision”](https://arxiv.org/abs/2212.04356), Whisper paper. The paper describes multilingual transcription and language identification; it does not establish ECHON's mixed Urdu–English accuracy.
2. [OpenAI Whisper repository](https://github.com/openai/whisper) and [SYSTRAN faster-whisper repository](https://github.com/SYSTRAN/faster-whisper). The latter documents CTranslate2 inference and CPU quantization options. Repository license statements do not replace checkpoint/deployment review.
3. AI4Bharat, [IndicConformer model collection](https://huggingface.co/collections/ai4bharat/indicconformer) and [600M multilingual model card](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual). The model card lists IN-22 languages, a language argument in inference, MIT licensing, gating conditions, and a Hindi benchmark entry; it does not document English–Urdu code-switch evaluation.
4. Qwen, [Qwen3-ASR repository](https://github.com/QwenLM/Qwen3-ASR), [0.6B model card](https://huggingface.co/Qwen/Qwen3-ASR-0.6B), and [technical report](https://arxiv.org/abs/2601.21337). Consult the current official language list; Urdu was not listed in the reviewed version. Do not infer code-switching support from the multilingual claim.
5. Meta, [MMS-1B-All model card](https://huggingface.co/facebook/mms-1b-all) and Pratap et al., [“Scaling Speech Technology to 1,000+ Languages”](https://arxiv.org/abs/2305.13516). The card describes target-language adapter selection; this does not demonstrate within-utterance English–Urdu switching. Model card license is CC-BY-NC-4.0.
6. Meta, [SeamlessM4T v2 large model card](https://huggingface.co/facebook/seamless-m4t-v2-large) and [SeamlessM4T v2 paper](https://arxiv.org/abs/2312.05187). The card lists English and Urdu and CC-BY-NC-4.0; reviewed evidence did not establish mixed-language Urdu–English script-preserving ASR.
7. Khan, Ali & Aziz, [“Code-Switched Urdu ASR for Noisy Telephonic Environment using Data Centric Approach with Hybrid HMM and CNN-TDNN”](https://arxiv.org/abs/2307.12759), 2023 preprint. The paper reports 5.2% WER for its specific data and setup. This result is not an ECHON estimate and should not be compared without checking its corpus, split, script, and scoring conventions. The arXiv article license is CC-BY-NC-ND-4.0.

