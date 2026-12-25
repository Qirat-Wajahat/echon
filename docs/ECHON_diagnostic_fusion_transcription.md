# ECHON diagnostic: fusion and mixed-script transcription (historical checkpoint)

> **Historical report.** It describes ECHON when it was written, and parts have changed since. For ECHON as it is now, see the [project overview](PROJECT_OVERVIEW.md), [models](MODELS_AND_AI.md) and the [multimodal upgrade](ECHON_multimodal_upgrade.md).

Historical checkpoint from the earlier mixed-script implementation. It is not
an active work log; its "Changes on disk" and "To resume" sections describe the
state at the time this note was saved. It predates
the current supported-language policy (`docs/ECHON_language_policy.md`):
Hindi/Devanagari is unsupported, Whisper `hi` and other unsupported detections
are marked uncertain with no automatic Urdu fallback, and Roman Urdu is
supported. Its `ECHON_MIXED_SCRIPT_PROMPT` flag and default-off recommendation
are obsolete: the current user-selected Urdu/mixed route uses
`ECHON_CODESWITCH_PROMPT` (enabled by default) in
`backend/pipeline.py` / `ml/whisper_codeswitch.py`. For the current route and
its measured limits, see
[`ECHON_conversation_and_codeswitch_report.md`](ECHON_conversation_and_codeswitch_report.md)
and [`ECHON_language_policy.md`](ECHON_language_policy.md).

Saved mid-task (low battery). All code changes listed here are on disk.

## Findings so far
- Groq ConnectError: intermittent network trouble reaching Groq (Python TLS connects
  0.2-3 s usually, sometimes 9-21 s or fails; curl.exe fast). Not the key or code.
  Fixed in ml/llm_responder.py: shared keep-alive client, 6 s connect timeout, one
  reconnect retry on connect failure only (never on 429). 16 LLM tests pass.
- Example 4: the quoted "audio probabilities" are exactly consistent with FUSED scores
  (the log line "[emotion probabilities]" and the modal show fused scores). Implied
  audio was near-flat (top 23%). Garbled transcript -> text angry 33.7% / sad 31.5%,
  strength 0.98 (below the text model's own threshold). Intended mixed-script transcript
  -> text happy 91.8%; fused would be happy 45.6%. See ml/reports/fusion_example_diagnosis.json.
- Fusion variants on 3,000 paired UrduSER clips (ml/reports/fusion_reliability_eval.json):
  gating text or audio weight by reliability gave NO improvement (current 0.240 macro-F1,
  text_gated 0.240, both_gated 0.238) -> do not change fusion weights.
  Fused margin < 0.02 -> accuracy 17.9% (chance 16.7%) on 5% of clips: such labels
  should be shown as "unclear" (example 4 margin was 0.007).
- Transcription root cause: forced language="ur" + Whisper's single language token
  -> English words written phonetically in Urdu script; old code-switch prompt was off
  and instruction-style (Whisper prompts condition style, not instructions); small
  model + greedy decoding causes mishearing.

## Changes on disk
- ml/llm_responder.py: connection handling (above); tests in tests/test_llm_responder.py.
- backend/pipeline.py (transcription lines only; parallel logic untouched):
  example-style MIXED_SCRIPT_PROMPT used only for Urdu decoding, behind
  ECHON_MIXED_SCRIPT_PROMPT (default OFF until measured).
- ml/scripts/diagnose_fusion_example.py, ml/scripts/eval_fusion_reliability.py.

## To resume
1. Write/run ml/scripts/eval_mixed_script_transcription.py: prompt off vs on on UrduSER +
   RAVDESS (CER, prompt leakage); then the user's own mixed recordings.
2. Add "unclear" flag when fused margin < 0.02 (evidence above) + tests.
3. Label fused vs audio vs text scores clearly in log and modal.
4. Full pytest; finish this report.
