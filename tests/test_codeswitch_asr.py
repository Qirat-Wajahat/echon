"""The Urdu-English code-switch decode path (ml/whisper_codeswitch.py) and its
place in ECHON's speech-language policy. Whisper is replaced by a stub that
records how it was called."""

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parents[1] / "backend"))
import pipeline  # noqa: E402

from ml.whisper_codeswitch import CODE_SWITCH_PROMPT, CODE_SWITCH_STRATEGY  # noqa: E402

sys.path.insert(0, str(Path(__file__).parents[1] / "ml" / "scripts"))
from eval_codeswitch_asr import score  # noqa: E402


def run(detected, text, spoken_language=None, avg_logprob=-0.2, all_english=False):
    calls = []

    def transcribe(audio, language=None, **options):
        calls.append({"language": language, **options})
        info = SimpleNamespace(language=language or detected, language_probability=0.9,
                               all_language_probs=None)
        segments = [SimpleNamespace(text=text, start=0.0, end=2.5, no_speech_prob=0.05,
                                    avg_logprob=avg_logprob, compression_ratio=1.2)]
        return iter(segments), info

    with patch.object(pipeline, "urdu_whisper_model", None), \
            patch.object(pipeline, "is_all_english", return_value=all_english), \
            patch.object(pipeline.whisper_model, "transcribe", side_effect=transcribe), \
            patch.object(pipeline, "decode_audio", return_value=[0.0] * 16000):
        result = pipeline.transcribe_branch("clip.wav", True, spoken_language=spoken_language)
    return result, calls


class CodeSwitchPathTests(unittest.TestCase):
    def test_urdu_english_selection_uses_the_codeswitch_prompt(self):
        (transcript, language, _, stages, _), calls = run("hi", "میں ابھی office سے گھر پہنچا ہوں", "mixed")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["language"], "ur")
        self.assertEqual(calls[0]["initial_prompt"], CODE_SWITCH_PROMPT)
        self.assertEqual(stages["decode_path"], CODE_SWITCH_STRATEGY)
        self.assertEqual(stages["decode_strategy"], "user_selected_mixed")
        self.assertEqual(language, "ur")
        self.assertIn("office", transcript)

    def test_a_fully_english_recording_is_written_down_as_english(self):
        (transcript, language, _, stages, _), calls = run("en", "Let's talk freely.", "mixed", all_english=True)
        self.assertEqual([c["language"] for c in calls], ["en"])
        self.assertNotIn("initial_prompt", calls[0])
        self.assertEqual((transcript, language), ("Let's talk freely.", "en"))
        self.assertEqual(stages["decode_path"], "standard")
        self.assertEqual(stages["decode_strategy"], "user_selected_mixed_all_english")
        self.assertEqual(stages["segments"][0]["end"], 2.5)

    def test_only_the_urdu_english_choice_is_checked_for_english(self):
        for spoken in ("ur", "en", None):
            with self.subTest(spoken=spoken):
                _, calls = run("ur", "میں ٹھیک ہوں", spoken, all_english=True)
                self.assertEqual(calls[0]["language"], spoken)

    def test_urdu_only_selection_is_a_plain_urdu_decode(self):
        (transcript, language, _, stages, _), calls = run("hi", "میں ٹھیک ہوں", "ur")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["language"], "ur")
        self.assertNotIn("initial_prompt", calls[0])
        self.assertEqual(stages["decode_path"], "standard")
        self.assertEqual(stages["decode_strategy"], "user_selected_ur")
        self.assertEqual((language, transcript), ("ur", "میں ٹھیک ہوں"))

    def test_only_the_three_choices_are_accepted(self):
        for value, expected in (("en", "en"), ("UR", "ur"), (" mixed ", "mixed"), ("hi", None), ("", None)):
            with self.subTest(value=value):
                self.assertEqual(pipeline.normalize_spoken_language(value), expected)

    def test_segments_and_timestamps_are_kept(self):
        (_, _, _, stages, _), _ = run("ur", "آج weather بہت nice ہے", "ur")
        self.assertEqual(stages["segments"][0]["start"], 0.0)
        self.assertEqual(stages["segments"][0]["end"], 2.5)

    def test_automatic_and_english_modes_get_no_prompt(self):
        for spoken, detected, text in ((None, "en", "I am fine"), ("en", "en", "I am fine"),
                                       (None, "ur", "میں ٹھیک ہوں")):
            with self.subTest(spoken=spoken, detected=detected):
                (_, _, _, stages, _), calls = run(detected, text, spoken)
                self.assertNotIn("initial_prompt", calls[0])
                self.assertEqual(stages["decode_path"], "standard")

    def test_hindi_detection_is_still_withheld_in_automatic_mode(self):
        (transcript, language, _, stages, _), calls = run("hi", "मैं ठीक हूँ")
        self.assertEqual([c["language"] for c in calls], [None])
        self.assertEqual(transcript, "")
        self.assertIn(language, {"uncertain", "unsupported"})

    def test_devanagari_from_the_codeswitch_path_is_rejected(self):
        (transcript, language, _, stages, _), _ = run("ur", "मैं office गया", "ur")
        self.assertEqual(transcript, "")
        self.assertEqual(language, "unsupported")
        self.assertEqual(stages["segments"], [])

    def test_uncertain_segments_are_flagged(self):
        (_, _, _, stages, _), _ = run("ur", "کچھ unclear سا", "ur", avg_logprob=-1.4)
        self.assertEqual(stages["uncertain_segments"], [0])
        (_, _, _, stages, _), _ = run("ur", "میں ٹھیک ہوں", "ur", avg_logprob=-0.3)
        self.assertEqual(stages["uncertain_segments"], [])

    def test_prompt_can_be_switched_off(self):
        with patch.object(pipeline, "CODE_SWITCH_ENABLED", False):
            (_, _, _, stages, _), calls = run("ur", "میں ٹھیک ہوں", "mixed")
        self.assertNotIn("initial_prompt", calls[0])
        self.assertEqual(stages["decode_path"], "standard")


class ScoringTests(unittest.TestCase):
    def test_perfect_mixed_transcript(self):
        result = score("میں ابھی office سے گھر پہنچا ہوں۔", "میں ابھی office سے گھر پہنچا ہوں", "mixed")
        self.assertEqual(result["wer"], 0)
        self.assertEqual(result["english_preserved"], 1.0)
        self.assertEqual(result["switches_recognized"], result["switch_points"])
        self.assertTrue(result["script_correct"])

    def test_transliterated_english_is_not_preserved(self):
        result = score("میں ابھی office سے گھر پہنچا ہوں", "میں ابھی آفس سے گھر پہنچا ہوں", "mixed")
        self.assertEqual(result["english_preserved"], 0.0)
        self.assertEqual(result["urdu_preserved"], 1.0)
        self.assertFalse(result["script_correct"])

    def test_missing_and_duplicated_words(self):
        result = score("ہماری team نے match جیت لیا", "ہماری team team نے جیت لیا", "mixed")
        self.assertEqual(result["duplicated_words"], 1)
        self.assertGreaterEqual(result["missing_words"], 1)

    def test_devanagari_is_never_script_correct(self):
        self.assertFalse(score("I am fine", "मैं fine", "english")["script_correct"])


if __name__ == "__main__":
    unittest.main()
