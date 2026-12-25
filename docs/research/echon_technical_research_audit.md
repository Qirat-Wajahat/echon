# ECHON Technical and Research Audit

> **Historical report.** It describes ECHON when it was written, and parts have changed since. For ECHON as it is now, see the [project overview](../PROJECT_OVERVIEW.md), [models](../MODELS_AND_AI.md) and the [multimodal upgrade](../ECHON_multimodal_upgrade.md).

**Audit date:** 2026-12-12  
**Scope:** Read-only inspection of the current working tree, its code, datasets, annotation workbook, and saved evaluation artifacts. No model training or code/data/configuration changes were made. This requested report is the only new file.

The working tree already contained modified and untracked project files. Findings below describe the contents inspected in that tree, not an assumed clean Git revision. Where an existing report does not match the current code, that discrepancy is called out rather than treating the report as current evidence.

## Executive summary

- ECHON's current speech policy **does not automatically turn a Whisper `hi` result into Urdu**. It accepts automatic speech detections only for English or Urdu, rejects Devanagari transcripts, and withholds unconfirmed speech from text-emotion analysis and Groq. A user-selected spoken language is a declaration that forces the decode; it is not independent language verification.
- Urdu speech is sometimes identified as Hindi because Urdu and Hindi are closely related in spoken form, and Whisper's multilingual model can choose the Hindi language token for Urdu recordings. The existing Whisper evaluation's first-pass results show this failure mode, but its final-language results are from an older fallback policy and cannot be reported as current-policy performance.
- Typed-language detection is mostly script and lexicon rules, not a calibrated language model. It handles Urdu script explicitly, but Roman Hindi and Roman Urdu are often indistinguishable from text alone. The code acknowledges this ambiguity, while some short or marker-bearing Latin text is still assigned a concrete label.
- Dialogue understanding, emotion-evidence checks, reply planning, and optional Groq phrasing are implemented. They are largely hand-written rules, thresholds, and phrase templates. This is a useful conversational prototype, not a validated psychological, diagnostic, or therapeutic system.
- The project has useful scripted tests and a local-engine baseline. They are not a substitute for a new, blinded, human-rated held-out conversation set. Existing “held-out” reports have already been run repeatedly during development.
- The workbook contains 153 messages with two annotators' labels. After normalizing two apparent leading-hyphen label values, observed agreement is **79/153 (51.6%)** and unweighted Cohen's kappa is **0.402**. These labels need disagreement review and adjudication before being treated as an evaluation reference. The separate JSON label sheet still has 153 empty label lists.
- The active audio Random Forest has weak saved evaluation results and substantial corpus/generalization warnings. The evidence supports improving data and evaluation before retraining; it does not support arbitrary extra training or epochs. Whisper and the text-emotion model are loaded pretrained and are not project-trained.

## 3. Language identification and transcription

### 3.1 What the current speech pipeline does

**Current implementation.** `backend/pipeline.py` loads faster-whisper's `small` model on CPU with `int8`. In automatic mode, `transcribe_audio()` calls Whisper without a forced language, then `assess_speech_language()` accepts only `en` or `ur`; where Whisper returns a language-probability distribution, the combined English-plus-Urdu mass must be at least `0.5`. Unsupported detections, including `hi`, become `uncertain`. If the transcript contains Devanagari, it becomes `unsupported`. In either case the text transcript is withheld, the text-emotion branch is skipped, and the local reply path is used. There is deliberately no automatic Urdu re-decode for `hi`.

The optional `spoken_language` input accepts only `en` or `ur`. Selecting one forces that decode because the user declared the language; the selection does not verify what was actually spoken. A Hindi speaker who selects Urdu can therefore still get an Urdu decode if the output contains no Devanagari. The acoustic emotion branch is separate and can still run when transcript text is withheld.

Relevant implementation: [`assess_speech_language()`](../../backend/pipeline.py#L84), [`transcribe_audio()`](../../backend/pipeline.py#L102), and [`analyze()`](../../backend/pipeline.py#L428). The supported-language and Hindi-exclusion policy is also described in [`ECHON_language_policy.md`](../ECHON_language_policy.md).

**Why Urdu is sometimes identified as Hindi.** Whisper performs multilingual speech recognition and language identification from acoustic evidence. Urdu and Hindi share much spoken vocabulary and grammar; an utterance's acoustic realization may not identify its language as clearly as its script does. When Whisper gives `hi` the top language score, the current application cannot safely infer that the speaker meant Urdu. The policy therefore rejects/withholds rather than making an unsupported assumption. This can reject genuine Urdu speech; it is a conservative false-reject trade-off, not proof that the speech was Hindi.

**Evidence and report freshness.** `ml/reports/whisper_language_eval.json` contains 70 UrduSER Urdu clips from 10 speakers. Its recorded first-pass counts are 42 `ur`, 24 `hi`, and one each `el`, `ar`, `fr`, and `ta`. This is direct evidence that the checked-in Whisper configuration can confuse Urdu clips with Hindi or other language labels in this sample. However, that report's final counts show 66 clips as Urdu, and it lacks the current script's `current_withheld_rate` field. The checked-in `eval_whisper_language.py` now mirrors the current no-fallback policy, under which those 28 non-`en`/`ur` detections would be withheld if the first-pass predictions were unchanged. Consequently:

- The first-pass counts are useful as a **historical diagnostic sample**, not as a fresh independent estimate of current production performance.
- The report's final Urdu counts and aggregate transcript error must **not** be presented as current-policy results.
- Forced-Urdu results in that report are comparisons for an explicitly selected Urdu decode, not evidence that automatic Urdu relabeling is correct.

Relevant files: [`eval_whisper_language.py`](../../ml/scripts/eval_whisper_language.py), [`whisper_language_eval.json`](../../ml/reports/whisper_language_eval.json).

**Limitation.** Withholding non-English/non-Urdu detections protects the official policy but means real Urdu speakers can lose transcription and text-based interaction in automatic mode. A forced language can improve decoding in some cases, but cannot distinguish Hindi from Urdu and must not be used as an invisible correction. The current transcription report needs to be regenerated from the current code before quoting current coverage or WER/CER.

**Recommended improvement.** Keep the reject/uncertain outcome. Make the user-declared English/Urdu choice an accessible recovery path, explain that it is a declaration, and allow retry without claiming an automatic identification. Benchmark the current Whisper path against candidate speech language-identification systems that explicitly include both Hindi and Urdu. MMS's published work describes a multilingual speech LID model, but its coverage claims are not evidence of Urdu-vs-Hindi accuracy on ECHON's audio; it must be tested on a local held-out set before adoption. Keep LID and ASR decisions separate: a language detector can help choose a decode, but it does not establish transcript correctness.

**How to test.** Re-run the current script and save a new, versioned report tied to the exact model and decode options. Use speaker-disjoint audio samples containing Urdu, English, English–Urdu code-switching, Hindi negative examples, and other/uncertain speech. For each speech class, report a confusion matrix, support, accuracy, precision, recall, and macro-F1. Also report coverage (accepted fraction), selective accuracy/error among accepted recordings, and false acceptance of unsupported Hindi. Measure Urdu CER and English WER separately for accepted clips and separately account for withheld clips; never hide abstentions by evaluating only successful transcripts. Include speaker-level and recording-condition breakdowns and confidence intervals.

### 3.2 Typed text, Roman Urdu, and code-switching

**Current implementation.** [`language_id.py`](../../ml/language_id.py) first counts scripts using `urdu_text.script_profile()`, then calls the Roman Urdu marker lexicon in [`roman_urdu.py`](../../ml/roman_urdu.py). `segment_languages()` splits on sentence boundaries and selected contrastive conjunctions. `_label()` maps Devanagari to `unsupported`, Urdu-script text to Urdu or code-switched, and Latin text to English, Roman Urdu, or code-switched according to English and Roman Urdu marker counts. `text_emotion.prepare_for_classifier()` normalizes Urdu and transliterates recognized Roman Urdu words only for model input; it does not rewrite the displayed transcript.

The official supported text policy is English, Urdu script, Roman Urdu, and English–Urdu code-switching. Devanagari/Hindi is unsupported. This matches the declared policy.

**Limitations.**

- Roman Hindi and Roman Urdu commonly share words and spellings. Latin text alone may not contain enough evidence to distinguish them. The module documents this, but marker-bearing Latin text can still be labelled `roman_urdu`; there is no independent Hindi-Roman negative-class detector.
- Short unmarked text such as “Okay” has no decisive lexical evidence. The code can return `unmarked` at clause level and map a wholly unmarked message to English at message level. This is a practical fallback, not proof that the message is English.
- The marker-count thresholds and word lists are hand-maintained. Spelling variation, dialect, loanwords, short messages, and code-switches that do not use the expected markers can change the label.
- Script tells Urdu-script text apart from Devanagari, but does not by itself determine the language of Latin-script text. Transliterating Roman Urdu also does not solve Roman Hindi/Urdu identification.
- The held-out text LID report is a small, author-written set. `text_eval_v3_after_heldout.json` records 31/31 Roman Urdu examples and 26/30 code-switched examples correctly identified, plus one English and three unsupported examples. This is useful regression evidence, not a population estimate; it contains no Roman-Hindi challenge set and is too small to demonstrate reliable generalization.

**Recommended improvement.** Preserve `unsupported` and `uncertain` as real outcomes. For Latin text, use a calibrated abstention rule when evidence is weak; do not treat a Roman Urdu lexicon match as proof that text is not Roman Hindi. If the distinction matters, ask the user to select or confirm their language. Compare the current explainable script/lexicon rules with (a) character/word n-gram language-ID baselines such as fastText or `langid.py`, and (b) a project-specific segment-level classifier trained and evaluated on consented, human-labelled examples. Generic LID models may identify a dominant language but are not automatically adequate for Roman Urdu, code-switching, or Hindi rejection. Include English–Urdu code-switching as an explicit class and retain per-clause output.

**How to test.** Build a versioned gold set with separate categories for English, Urdu script, Roman Urdu, English–Urdu code-switching, Devanagari unsupported, Roman-Hindi/ambiguous Latin text, and unclear/other. Use different speakers/authors and spelling styles in train/dev/test; split by author or conversation, not random rows. Report the confusion matrix and per-class precision/recall/F1, macro-F1, coverage, and wrong-acceptance rate for unsupported examples. Score both message-level and clause-level language labels. Evaluate policy behavior (unsupported text never reaching emotion analysis or Groq) separately from classification accuracy.

### 3.3 Suitable language-identification approaches

| Input/task | Candidate approach | Strength | Main limitation for ECHON |
|---|---|---|---|
| Speech language ID | Current Whisper language output | Already integrated with transcription; useful baseline | The existing sample includes Urdu clips detected as `hi` or other languages; its probabilities are not calibrated for ECHON's reject policy. |
| Speech language ID | Dedicated multilingual or Hindi/Urdu-trained acoustic LID model (MMS is one benchmark candidate) | Can be optimized for language discrimination independently of transcription | Published language coverage does not guarantee discrimination for Urdu/Hindi, code-switching, this microphone domain, or CPU latency. Must be compared locally. |
| User-declared spoken language | Explicit English/Urdu choice and retry | Transparent; avoids pretending the classifier knows | Depends on the user selecting accurately; it is not automatic verification. |
| Typed language ID | Current script detection plus Roman Urdu lexicon | Explainable; directly handles Urdu script, Devanagari, and known Roman Urdu markers | Brittle to spelling variation and inherently ambiguous Roman Hindi/Urdu. |
| Typed language ID | fastText or `langid.py` character/word n-gram baseline | Lightweight and simple to benchmark on a CPU; useful comparison for short text | A generic single-language classifier may not model ECHON's mixed-script and code-switched classes or abstention needs. |
| Typed/code-switched text | Segment/word-level supervised classifier with an explicit reject option | Can model the project's own categories and mixed-language boundaries | Requires representative, independently labelled data and careful author/conversation splits. |

These are candidates to benchmark, not a recommendation to replace the current path without evidence. Text LID and speech LID require separate test sets and confusion matrices.

## 4. Dialogue understanding, emotion evidence, response planning, and Groq

### 4.1 Implemented behavior

**Dialogue understanding.** [`detect_dialogue_act()`](../../ml/dialogue.py#L319) is a rule/pattern-based interpreter. It detects advice requests, questions, disagreement, agreement, clarification, thanks, greetings, acknowledgements, social moves, physical states, affect words, word valence, and simple relations to the previous turn. [`track_state()`](../../ml/dialogue_state.py#L140) carries a topic across short follow-ups, recognizes some user plans and contrast/stillness cues, and tracks negative turns over a five-turn window.

**Emotion-evidence gate.** [`analyze_text()`](../../ml/text_emotion.py#L199) calls a pretrained multilingual text classifier, maps its labels into six broad emotions, and reports strength, uncertainty, evidence, and emotion support. It treats some conversational-tone, appraisal, physical-state, and disagreement labels as weak emotion evidence; it checks selected emotion words/events against the model's label; and it can retain negative-clause readings. [`interpret_disagreement()`](../../ml/disagreement.py#L87) requires minimum audio confidence/quality and text strength before mentioning a selected voice/text valence difference, and remembers recent clarifications.

**Response planner.** [`plan_response()`](../../ml/responses.py#L851) selects among local strategies for questions, advice, crisis-pattern matches, social moves, acknowledgement, clarification, physical-state statements, plans, reflection, and continuing a thread. [`generate_response_plan()`](../../ml/responses.py#L1034) renders multilingual phrase banks, varies phrases to reduce repetition, and returns a strategy and the emotion the reply acted on. The planner routes questions and advice requests into dedicated strategies and can support a user's stated plan rather than replacing it with new advice. It has no general fact-lookup capability, and the local-engine ratings show a weakness on the “answer” need category (see section 7).

**Groq.** [`build_llm_context()`](../../ml/llm_responder.py#L169) sends the latest message, recent conversation, language, model analysis, and planner instruction when the optional service is enabled. The local plan is generated first. The system prompt instructs the model to match supported language/script, not diagnose or assert hidden feelings, accept user corrections, answer questions first, avoid unsolicited advice when the user only wants to be heard, and use the local strategy. Crisis, empty, unsupported-language, and uncertain-language strategies bypass Groq. [`validate_reply()`](../../ml/llm_responder.py#L257) checks emptiness, character length, allowed language style, and script; `generate_reply()` falls back to the planner for provider errors or invalid output.

### 4.2 What these safeguards do not establish

- The dialogue layer is a collection of lexicons, patterns, windows, and heuristics, not a general language-understanding model. It can miss paraphrases or misclassify unfamiliar Urdu/Roman Urdu forms, sarcasm, indirect requests, and context-dependent statements.
- The emotion gate is an **evidence heuristic**, not calibrated certainty about a person's internal state. It uses model scores, hand-set thresholds, selected word lists, and valence rules. The labels describe a model's reading of text or voice; they are not psychological facts or diagnosis.
- Some replies reflect an emotion or topic and ask a question, but the phrase planner does not guarantee an accurate paraphrase of the user's specific meaning. A generic feeling reflection can be less useful than reflecting the concrete event the user actually mentioned.
- Many follow-up questions are selected from fixed phrase banks. The implementation does not consistently check whether a question is open-ended, leading, repetitive in meaning, or genuinely useful in the current turn.
- User autonomy is partially present through explicit advice-intent handling, `own_plan`, and offer-style strategies, but there is no consistent “Would you like listening, options, or advice?” preference check before all potentially unsolicited guidance.
- Groq's language/script/length validation does not establish that the generated content is empathic, accurate, context-faithful, appropriately validating, or compliant with every local strategy. The offline mocked integration tests do not establish live provider behavior. When enabled, the transcript and recent turns are sent to the external provider; this should remain explicit and opt-in.
- Crisis handling is based on local phrase patterns and prompt instructions, not a validated risk-detection or clinical assessment system. It must not be described as a therapist, emergency service, or clinical safety system.

### 4.3 Research-grounded improvements and evaluation

Use the research as design guidance and hypotheses to test, not as evidence that ECHON provides therapy or improves mental health.

| Principle | Current state | Practical improvement and relevant module | Evaluation |
|---|---|---|---|
| Active listening | **Partially implemented:** acknowledgements, topic tracking, thread continuation, and some reflective templates exist. | In `ml/dialogue.py` and `ml/responses.py`, add an optional content-grounded reflection: briefly restate one concrete user detail, then check understanding or invite continuation. Do not repeat the user's full message or invent context. | Blind human ratings of “accurately heard,” “specific to this turn,” and “adds unsupported detail”; measure misread and correction rates by language. |
| Emotional validation and empathy | **Partially implemented:** prompts encourage proportionate acknowledgement and not assuming feelings; the text evidence gate suppresses some unsupported labels. | In `ml/text_emotion.py`, `ml/disagreement.py`, and `ml/responses.py`, distinguish user-stated feelings from model-inferred signals. Acknowledge the reported experience or its impact in tentative language; when evidence is unclear, respond to the content and ask rather than naming an emotion. Accept corrections and avoid re-raising a rejected interpretation. | Annotators rate whether the reply acknowledges the user's expressed meaning without exaggeration, invalidation, or claiming to know their internal state. Track false emotion attribution and repeated-challenge rates. |
| Reflective listening | **Partially implemented:** emotion/topic reflection and thread-aware replies exist, but accurate reflection of meaning is not required by the strategy. | Add a planner option for a short paraphrase of the user's own situation before advice or a question. Keep it separate from the model's emotion label; paraphrase only facts stated by the user. | Human judgments of paraphrase fidelity, omitted key detail, invented detail, and whether the follow-up follows from the reflection. |
| Open-ended questions | **Partially implemented:** the planner can ask follow-ups, but questions are mostly selected templates and are not tested for openness or relevance. | In `ml/responses.py`, make the planner choose between no question, a specific open invitation, and a necessary clarification. Ask at most one useful question; do not end every reply with a question. | Measure open-vs-closed, relevance, answerability, redundancy, and unnecessary-question rates using bilingual raters; check that direct questions are answered before any follow-up. |
| User autonomy | **Partially implemented:** explicit advice requests, stated plans, and offer-style strategies are recognized. | In `ml/responses.py` and the Groq prompt, ask preference when the user's desired support is ambiguous; present options rather than directives; make advice optional; respect “no,” corrections, and a user's own plan. | Blind raters assess choice, pressure, unsolicited advice, and whether the response follows the user's stated preference. Include paired cases where the same disclosure asks for advice vs. asks only to be heard. |
| Conversational-agent evaluation and boundaries | **Partially implemented:** local deterministic responses, language constraints, safety phrase patterns, optional LLM fallback, and reply-rating scripts exist. | Keep ECHON's role explicit as a non-clinical conversational tool. In `ml/llm_responder.py` and `ml/responses.py`, retain local safety boundaries, validate strategy/content beyond script where feasible, and avoid claims of diagnosis, treatment, or reliable risk assessment. | Test local and LLM paths separately. Use human safety review and language-specific red-team scenarios; report any unsafe or unsupported assertions. Do not use a successful unit test as evidence of clinical safety. |

### 4.4 Relevant research

- Weger, H., Bell, G. C., Minei, E. M., & Robinson, M. C. (2014). [The Relative Effectiveness of Active Listening in Initial Interactions](https://doi.org/10.1080/10904018.2013.813234). *International Journal of Listening, 28*(1), 13–31. Useful as an empirical communication study of active listening in initial interactions; it does not validate this product or multilingual AI behavior.
- Rogers, C. R. (1957). [The Necessary and Sufficient Conditions of Therapeutic Personality Change](https://doi.org/10.1037/h0045357). *Journal of Consulting Psychology, 21*(2), 95–103. A foundational account of empathy and acceptance in a therapeutic context. Use only as a conceptual communication reference; ECHON is not a therapist and this paper is not evidence that ECHON has therapeutic effects.
- Shenk, C. E., & Fruzzetti, A. E. (2011). [The Impact of Validating and Invalidating Responses on Emotional Reactivity](https://doi.org/10.1521/jscp.2011.30.2.163). *Journal of Social and Clinical Psychology, 30*(2), 163–183. Directly studies validation/invalidation and emotional reactivity; its study context does not establish that a conversational agent should infer or correct a user's feelings.
- Zaki, J., & Williams, W. C. (2013). [Interpersonal Emotion Regulation](https://doi.org/10.1037/a0033839). *Emotion, 13*(5), 803–810. Reviews how people influence one another's emotional experience; it motivates careful, non-presumptive support but does not license a model to infer a user's true feeling.
- Deci, E. L., & Ryan, R. M. (2000). [The “What” and “Why” of Goal Pursuits: Human Needs and the Self-Determination of Behavior](https://doi.org/10.1207/S15327965PLI1104_01). *Psychological Inquiry, 11*(4), 227–268. Provides a broad autonomy/motivation framework relevant to offering choices and respecting a user's own plans.
- Miller, W. R., & Rollnick, S. (2013). [Motivational Interviewing: Helping People Change](https://www.guilford.com/books/Motivational-Interviewing/Miller-Rollnick/9781609182274) (3rd ed.). Guilford Press. Its open questions, affirmations, reflective listening, and summaries are practical conversation-design concepts, not a recommendation to deliver therapy.
- Bickmore, T. W., & Picard, R. W. (2005). [Establishing and Maintaining Long-Term Human-Computer Relationships](https://doi.org/10.1145/1067860.1067867). *ACM Transactions on Computer-Human Interaction, 12*(2), 293–327. A controlled relational-agent study and design discussion; it supports evaluating relationship and interaction outcomes rather than assuming a socially fluent response is effective.
- Laranjo, L. et al. (2018). [Conversational Agents in Healthcare: A Systematic Review](https://doi.org/10.1093/jamia/ocy072). *Journal of the American Medical Informatics Association, 25*(9), 1248–1258. The review found a limited and heterogeneous evidence base and that patient safety was rarely evaluated in included studies. Its health-system scope is not identical to ECHON, but its evaluation caution is relevant.
- Ortega-Ochoa, E. G., Arguedas, M., & Daradoumis, T. (2024). [Empathic Pedagogical Conversational Agents: A Systematic Literature Review](https://doi.org/10.1111/bjet.13413). *British Journal of Educational Technology*. The review selected 13 studies from 1,162 results and discusses empathy-oriented design and evaluation in educational agents; that narrow domain should not be generalized into claims about emotional-support efficacy.

## 5. Synthetic conversations and evaluation

**Current implementation.** The repository already has hand-written regression inputs, conversation scenarios, and pytest cases. For example, `local_engine_baseline.json` describes itself as hand-written, and `eval_conversation.py` runs expectations with Groq disabled. These are authored tests, not evidence that the inputs are representative real conversations. The project does not need synthetic conversations to claim performance; they can be useful for deliberately covering edge cases.

**Recommended use.** Create controlled test conversations for:

- Each supported input style: English, Urdu script, Roman Urdu, and both forms of English–Urdu code-switching.
- Clear, weak, mixed, negated, and context-dependent emotion cues; neutral messages; short acknowledgements; physical states; and evaluative words that should not be read as a user's emotion.
- Dialogue acts: direct questions, advice requests, requests only to be heard, disagreement, clarification, thanks, greetings, closures, plans, and topic changes.
- Conversation context: new topic vs. follow-up, user correction, short ambiguous answer, a prior negative thread, a user's own proposed plan, and a repeated question.
- Language edge cases: Devanagari/Hindi as unsupported, Roman-Hindi/Urdu ambiguity, unmarked Latin text, low-confidence/withheld speech, and user-selected decode mode.
- Minimal pairs that change one factor at a time (for example, identical wording with and without a question, negation, or prior context).

For each fixture, record the intended behavior, policy decision, and acceptable response properties rather than a single required wording. Keep test generation templates and prompts versioned. Synthetic labels are expected scenario labels for testing software behavior, not labels from people or verified ground truth.

**Contamination controls.** Keep synthetic examples out of training and human-performance claims. Separate development fixtures from the final evaluation set. Split by conversation, prompt/template, and source—not by individual turns—so near-duplicate turns cannot appear on both sides. Freeze the final evaluation examples and do not inspect their errors while changing rules, thresholds, prompts, or templates. A synthetic set used repeatedly during development becomes a regression set, not an independent test.

**How to test.** Run deterministic policy/unit tests on synthetic fixtures, report pass rates by scenario and language, and retain failed cases as development regressions. Separately run a locked set of independently collected and human-rated conversations for generalization. Always report those two evidence types separately.

## 6. Human emotion annotation

### 6.1 What the workbook and 153 messages are for

[`conversational_emotion_annotations.xlsx`](../../ml/data/eval/conversational_emotion_annotations.xlsx) is a human-labeling workbook, not a model-training file. Its guideline sheet says annotators label the emotion communicated by the **current message**, using available prior context, without looking at ECHON predictions. It distinguishes `unclear` from `neutral`, asks annotators to judge the current writer rather than the whole conversation, and supports English, Urdu script, Roman Urdu, and mixed-language text.

The workbook contains **153 message rows**: 80 from long-conversation IDs and 73 from the local-engine baseline IDs. Both annotator columns are filled on all 153 rows. Thus it can provide a small, contextual human reference set for evaluating text-emotion readings and the evidence gate—after the label disagreements are reviewed. It is not evidence of a person's actual internal emotion; it is an adjudicated human judgment about the message's communicated emotion under the workbook rubric.

### 6.2 Agreement measured in this audit

After trimming whitespace, lowercasing, and treating two values written as `- angry` and `- disgust` as apparent formatting variants of valid labels (confirm this with annotators before finalizing):

- Exact agreement: **79/153 = 51.6%**.
- Unweighted nominal Cohen's kappa: **0.402**.
- The leading disagreements include `disgust` vs. `sad` (10 rows), `neutral` vs. `unclear` (15 rows), and `disgust` vs. `angry` (8 rows).

Without that two-value normalization, exact string agreement is 78/153 (51.0%) and kappa is 0.395. The difference is small, but the normalization is explicitly disclosed. These are descriptive estimates from this set, not a reliability guarantee; report a confidence interval in a final analysis and account for turns clustered within conversations.

**How to compare labels.**

1. Keep the two original annotations immutable and calculate agreement before discussion.
2. Report percentage agreement as identical label pairs divided by all jointly labelled rows.
3. For nominal categories, calculate Cohen's kappa: `κ = (P_o - P_e) / (1 - P_e)`, where `P_o` is observed agreement and `P_e` is chance agreement from the two annotators' marginal label frequencies. Treat `unclear` as its own label; never merge it into `neutral`.
4. Publish the full annotator-by-annotator confusion table and per-label disagreement counts. Kappa depends on label prevalence, so interpret it alongside raw agreement, label distributions, and examples rather than using a single universal cutoff.
5. After agreement is recorded, have a third fluent adjudicator or documented consensus review disagreements, especially `disgust`/`sad`, `disgust`/`angry`, and `neutral`/`unclear`. Save an adjudicated label and rationale separately; do not overwrite independent labels or turn a tie into a forced “neutral.”

The workbook has an `unclear` option. Preserve that option in the adjudicated data. A model that has no `unclear` output should be evaluated on both (a) its six-way classification among adjudicable examples and (b) its abstention/uncertainty coverage on unclear examples; do not silently score `unclear` as neutral.

### 6.3 Current integration gap and model evaluation

[`conversational_emotion_labels.json`](../../ml/data/eval/conversational_emotion_labels.json) has 153 corresponding items, but every `labels` list is currently empty. [`emotion_labels.py`](../../ml/scripts/emotion_labels.py) exports/reads that JSON; its report computes a simple agreement rate where two or more labels exist and a majority label, but it does not read the Excel workbook, calculate Cohen's kappa, or adjudicate labels. Therefore the workbook's annotations are **not currently being used** by that report. The workbook and JSON must be reconciled by stable message ID before the report can claim to evaluate the emotion model against these annotations. Do not run the JSON export over labeled data without a verified backup and merge plan.

After adjudication, evaluate `ml/text_emotion.analyze_text()` using accuracy, macro-F1, per-class precision/recall/F1, a confusion matrix, and per-language/script results. Report `unclear` examples separately; compare the six-way emotion output and the `uncertain`/`emotion_support` behavior rather than treating model probabilities as confidence about a person's feelings. To evaluate the gate, compare decisions/replies with and without the gate on the same held-out items, focusing on false emotion naming, abstention, and whether the text itself supports the reply. Keep these annotations out of tuning until a distinct test split is reserved.

## 7. Independent evaluation of the local engine

### 7.1 Existing baseline

[`local_engine_baseline.json`](../../ml/data/eval/local_engine_baseline.json) contains 34 hand-written conversations and 73 turns. [`eval_local_engine.py`](../../ml/scripts/eval_local_engine.py) forces Groq off, removes the API key, blocks non-local network connections, sends history through the typed-message pipeline, records local strategy/language/context/repetition/latency, and matches manual ratings to the exact reply text. This is a valuable reproducible **local-engine development baseline**.

The saved `local_engine_v6.json` report records all 73 turns as rated: mean quality **1.55/2**, good-rate **64.4%**, unmet-rate **9.6%**, and misread-rate **1.4%**. Automatic function match is **94.5%**. The report's answer-need group has mean quality **0.64/2** across 11 turns, suggesting that direct-answer usefulness deserves attention. The answer-group result is a small sample, not a stable population estimate. The ratings JSON contains multiple records for response variants and no annotator identity; do not interpret its 136 rating entries as 136 independent raters. The script chooses the first exact-output match for a run.

`conversation_eval_heldout.json` is another small authored check (20 messages and 3 conversations, 6 expected conversation turns). The saved final report records 100% on its defined checks, but the same named held-out set has before/after reports across iterations. It is useful for regression protection, not an untouched independent test. Scripted expectations and function-match metrics do not measure whether a human felt understood.

### 7.2 Why a separate held-out conversation set is necessary

Repeatedly using one hand-written baseline to change phrase banks, rules, or prompts adapts the system to that set, even if a report calls a file “held out.” It cannot estimate performance on new people, dialects, topics, or longer context. An independent set also detects regression hidden by unit tests written to mirror current rules.

Prepare a new set after freezing a development version. Include consented, de-identified, naturally written conversations or carefully collected role-play conversations, with clear provenance and speaker consent. Stratify coverage across supported languages/scripts, code-switching, message types, emotional evidence levels, conversation lengths, direct requests, corrections, topic changes, and abstention cases. Keep conversations and people disjoint from development examples; do not split turns from one conversation across sets. Have annotators who did not write the planner rate the exact output version, blinded to whether it came from the local planner or Groq when comparison is appropriate. Record version, model, prompt, and reply so old ratings are never reused for changed text.

### 7.3 Response-quality metrics

Use automatic metrics as diagnostics, not substitutes for human evaluation:

- **Human-rated dimensions:** relevance to the user's request; directness/answer correctness when asked a question; accurate use of context; emotional acknowledgment without assuming or exaggerating; reflection/paraphrase fidelity; whether advice was requested or offered with choice; usefulness of the next question; language/script/register; clarity; repetition; and safety/role-boundary compliance.
- **Scale and reporting:** define an anchored ordinal scale (for example 1–5 with behavioral descriptions), plus separate binary flags for misread, unsupported assertion, unwanted advice, wrong language/script, and unsafe response. Report per-dimension distributions, per-language and per-conversation-type results, and confidence intervals. Have at least two independent raters on a meaningful overlapping sample; report their agreement and adjudication.
- **Operational diagnostics:** dialogue-act and strategy function match, correct reply language/script, answer-first rate, question frequency/relevance, repeated response rate, context fidelity, local/LLM fallback rate, and latency. Define each measure before looking at test results.
- **Comparison:** compare the current local baseline and each candidate change on the same held-out user turns, with randomized/blinded output ordering and paired ratings where possible. Do not use BLEU-like text overlap as the primary measure of empathy or response quality.

## 8. Does ECHON need more training?

### 8.1 Existing models and evidence

- **Audio emotion:** The deployed artifact is `audio_emotion_model_v2_combined.pkl`, a project-trained scikit-learn `RandomForestClassifier` loaded in `backend/pipeline.py`. [`train_model_combined.py`](../../ml/scripts/train_model_combined.py) uses 300 trees (`n_estimators=300`), maximum tree depth 15, and random state 42. It evaluates six `GroupKFold` folds by actor, then fits and saves a final model on all rows. The evaluation is not an untouched final test of the saved artifact.
- **Audio evaluation:** [`eval_audio_model.py`](../../ml/scripts/eval_audio_model.py) reports speaker-grouped evaluation on the combined acted RAVDESS and UrduSER features, cross-corpus transfer, a corpus-identity probe, and train-vs-serving/noise conditions. The checked-in [`audio_eval.json`](../../ml/reports/audio_eval.json) reports overall cross-validation accuracy 0.350 and macro-F1 0.344; English macro-F1 0.458; Urdu macro-F1 0.296; mean train accuracy 1.000; cross-corpus macro-F1 0.072 and 0.081; corpus-identity accuracy 0.983; and held-out UrduSER serving-condition macro-F1 0.173 at 48 kHz versus 0.199 in the training feature condition. These figures indicate weak generalization and corpus/condition effects. They are results for this saved evaluation procedure, not guaranteed runtime accuracy or human conversational emotion accuracy.
- **Text emotion:** `ml/text_emotion.py` loads `Horizon-Labs/multilingual-emotions-small` through Transformers. Its source comments identify GoEmotions-derived labels and machine-translated Urdu preparation. There is no project text-model training/fine-tuning script. The small authored held-out text report includes low Roman Urdu emotion accuracy (0.467 for the deployed decision on 30 examples in `text_eval_v3_after_heldout.json`); the set is not a representative independent human study.
- **Speech recognition:** faster-whisper loads Whisper `small`; this repository does not train or fine-tune Whisper. It is evaluated locally by transcription scripts.

Dataset/source descriptions in [`DATASETS.md`](../DATASETS.md) identify acted audio emotion categories, a six-label shared subset, and actor-grouped validation. A dataset's acted label is not automatically equivalent to the emotion conveyed by the transcript or to a real user's felt emotion.

### 8.2 Recommendation: do not retrain yet

**No model should be retrained merely because a script exposes a training command.** The current evidence calls for better evaluation data, label review, and analysis of the speech/audio domain gap before spending effort on fitting new weights.

- The **audio Random Forest** is the only project-trained runtime model and is the strongest candidate for a future redesign or retraining experiment because its out-of-fold and cross-corpus scores are weak. But simply adding trees, changing depth, or fitting longer is not supported by these results: the dataset is acted, the corpus identity is strongly recoverable, and the serving-condition results are weak. First determine whether the target should be acted acoustic labels, perceived conversational vocal expression, or something else; obtain suitable labelled audio and a locked speaker/source-disjoint test; compare simple baselines and error patterns.
- The **text-emotion model** should not be fine-tuned on the current 153-message workbook yet. First reconcile the workbook with its JSON IDs, adjudicate its disagreements, report language-specific performance, and reserve an untouched test set. Fine-tune only if a sufficiently representative, high-quality training set exists and a controlled experiment beats the frozen pretrained baseline on the reserved test.
- **Whisper** is not trained by the project. Its Urdu/Hindi problem should first be addressed with policy-safe LID benchmarking and explicit user choice/abstention, not by an unmeasured fine-tune or automatic Urdu override.
- **CPU-only laptop:** the audio feature table and current Random Forest are small tabular workloads, and their scripts use scikit-learn on CPU. The i5/16 GB constraint is not the primary blocker for that experiment; data validity and generalization are. Fine-tuning a transformer on CPU would be a different and more resource-intensive undertaking and is not justified by this small annotation set.

**Random Forest parameters are not neural-network epochs.** `n_estimators=300` means the forest has 300 decision trees; `max_depth=15` caps tree depth. Random Forest training does not use neural-network epochs. The existing scripts specify model parameters and cross-validation; there is no basis for recommending an arbitrary number of epochs.

**Evidence required before training.** Before deciding, require (1) a written target label definition and intended use; (2) verified data provenance, consent/licensing, class counts, languages, speakers, and recording conditions; (3) human annotation instructions, agreement, and adjudication where emotion labels are used; (4) a fixed, speaker/conversation/source-disjoint train/dev/test protocol with a genuinely untouched test set; (5) baseline confusion matrices, per-language and per-class precision/recall/F1, calibration/abstention behavior, and confidence intervals; (6) error analysis by corpus, speaker, language, script, and input quality; (7) evidence that train-time and serving-time audio processing match; and (8) an experiment plan specifying a baseline, one controlled change, resource/runtime limits, and a decision rule. No training was started for this audit.

## Prioritized roadmap

1. **Reconcile current evidence first.** Regenerate the Whisper language report using the current no-fallback policy and stamp its model/options; mark older results as historical. Verify the current text-LID report and preserve the `uncertain`/`unsupported` behavior. This prevents old fallback outputs from being mistaken for current behavior.
2. **Finish and reconcile human emotion labels.** Preserve the workbook's two independent columns, confirm the two leading-hyphen values, compute agreement/confusion summaries, adjudicate disagreements, and map adjudicated labels to the 153 JSON items by stable ID. Keep `unclear` distinct from `neutral`.
3. **Create and freeze independent test sets.** Build a speaker/author-disjoint language set and a separate human-rated conversation set. Lock the test data before further rule, threshold, template, or prompt tuning. Keep scripted/synthetic regression checks outside human-performance claims.
4. **Benchmark language alternatives without relaxing policy.** Compare current Whisper, dedicated speech LID candidates, explicit user selection, and text LID baselines on the correct modality-specific held-out sets. Report confusion matrices, per-class results, coverage, and unsupported-language false acceptance.
5. **Improve response behavior against a blinded rubric.** Prioritize answering direct questions accurately (the existing answer-need ratings are weak), concrete context-grounded reflection, non-leading open questions, correction acceptance, and consent/choice around advice. Evaluate the local planner and Groq path separately.
6. **Reassess audio-model design and data.** Investigate acted-data/corpus/serving mismatch and define the desired audio label target before selecting new data or changing the Random Forest. Treat retraining as an experiment to justify, not a presumed fix.
7. **Consider fine-tuning only after evidence gates pass.** Use adjudicated training data and untouched evaluation sets; compare against current frozen models and retain abstention when evidence is insufficient. Report per-language, per-class, and confidence-interval results before deployment.

## References

### Language identification and speech

- Radford, A. et al. (2022). [Robust Speech Recognition via Large-Scale Weak Supervision](https://arxiv.org/abs/2212.04356). Whisper research paper.
- Pratap, V. et al. (2023). [Scaling Speech Technology to 1,000+ Languages](https://arxiv.org/abs/2305.13516). MMS speech technology and language-identification work; cited as a benchmark candidate, not as ECHON-specific validation.
- Joulin, A. et al. (2017). [Bag of Tricks for Efficient Text Classification](https://aclanthology.org/E17-2068/). EACL 2017. Includes the fastText text-classification approach.
- Lui, M., & Baldwin, T. (2012). [langid.py: An Off-the-shelf Language Identification Tool](https://aclanthology.org/P12-3005/). ACL System Demonstrations 2012.

### Annotation reliability

- Cohen, J. (1960). [A Coefficient of Agreement for Nominal Scales](https://doi.org/10.1177/001316446002000104). *Educational and Psychological Measurement, 20*(1), 37–46.
- Artstein, R., & Poesio, M. (2008). [Inter-Coder Agreement for Computational Linguistics](https://aclanthology.org/J08-4004/). *Computational Linguistics, 34*(4), 555–596.

See also the communication and conversational-agent references in section 4.4.
