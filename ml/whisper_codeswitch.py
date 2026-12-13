"""Whisper settings for ECHON speech decoding, including the Urdu-English
code-switch path.

Why a separate path is needed
-----------------------------
Whisper predicts ONE language token for a whole 30-second window, and every
word after it is decoded in that language's writing style. Urdu-English
code-switched speech therefore comes out in one script:
  * automatic detection often picks "hi" for it (ECHON withholds Hindi), or
    "en" (Urdu words dropped or translated);
  * forcing language="ur" keeps the Urdu, but English words are frequently
    written phonetically in Urdu script ("ٹیسٹ" for "test").
Recognition (which words were said) and script choice (how they are written)
are separate problems: the acoustic model often hears the English word
correctly but the decoder's language context picks Urdu letters for it.

The code-switch path keeps language="ur" (so Urdu is recognised and Hindi is
never selected) and gives the decoder an initial prompt written the way ECHON
represents mixed speech: Urdu in Urdu script, English words in Latin script.
Whisper continues the style of its prompt, so English words are more likely
to stay in Latin script. The prompt is only text context: it does not add
words to the transcript, and it was chosen on the development split of
ml/data/eval/asr_codeswitch only (see ml/scripts/eval_codeswitch_asr.py).

This path is used only when the user selects "Urdu / mixed". Automatic mode is
unchanged: one decode with Whisper's own language detection and ECHON's
English/Urdu policy ("hi" and Devanagari are withheld, never relabelled).
"""

# Pipeline decoding options (backend/pipeline.py::transcribe_audio).
DECODE_OPTIONS = {
    "task": "transcribe",
    "beam_size": 1,
    "best_of": 1,
    # Re-decode at a higher temperature only when the output repeats itself
    # (compression ratio > 2.4). On held-out UrduSER speech this removed
    # repetition loops and cut mean CER from 0.81 to 0.27.
    "temperature": [0.0, 0.2, 0.4, 0.6],
    "compression_ratio_threshold": 2.4,
    "condition_on_previous_text": False,
    "vad_filter": True,
    "vad_parameters": {"min_silence_duration_ms": 500},
}

# Style example for the decoder: everyday Urdu with English words kept in
# Latin script. Chosen on the dev split from four candidates (none, one short
# sentence, this two-sentence prompt, an English-led sentence): on dev it cut
# WER 0.32 -> 0.18 and raised English words kept in Latin script 0% -> 46%
# without adding words. It shares no word with the dev or test sentences
# (ml/reports/asr_codeswitch_prompt_selection.json).
CODE_SWITCH_PROMPT = ("ہاں، آج کافی busy دن تھا، پھر میں نے online class کے بعد email check کی۔ "
                      "Actually، بس سے پہلے میں نے friends کو call کیا اور plan بنایا۔")

CODE_SWITCH_STRATEGY = "user_selected_ur_codeswitch"
