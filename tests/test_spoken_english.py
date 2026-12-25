"""The check that "Urdu + English" was in fact all English (ml/spoken_english.py)."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from ml.spoken_english import is_all_english  # noqa: E402

RATE = 16000


def whisper(*quick, careful=0.0):
    """A stand-in Whisper: P(English) for each short window, and for the careful look."""
    asked = []

    def short(states):
        asked.append("quick")
        p = quick[asked.count("quick") - 1]
        return [[("<|hi|>", 1 - p), ("<|en|>", p)]]

    def full(audio, **options):
        asked.append("careful")
        return "en", careful, [("en", careful), ("hi", 1 - careful)]
    return SimpleNamespace(
        feature_extractor=lambda audio, padding: np.zeros((80, len(audio) // 160 + 1), np.float32),
        encode=lambda features: np.zeros((1, features.shape[1] // 2, 768), np.float32),
        detect_language=full, model=SimpleNamespace(detect_language=short)), asked


def voice(seconds):
    return np.sin(np.arange(int(seconds * RATE)) / 20).astype(np.float32)


class SpokenEnglishTests(unittest.TestCase):
    def test_clear_cases_need_only_the_quick_look(self):
        for quick, expected in ((0.98, True), (0.01, False)):
            with self.subTest(quick=quick):
                model, asked = whisper(quick, careful=1 - quick)
                self.assertIs(is_all_english(model, voice(3)), expected)
                self.assertEqual(asked, ["quick"])

    def test_when_unsure_the_careful_look_decides(self):
        for quick, careful, expected in ((0.1, 0.62, True), (0.6, 0.2, False), (0.07, 0.5, True)):
            with self.subTest(quick=quick, careful=careful):
                model, asked = whisper(quick, careful=careful)
                self.assertIs(is_all_english(model, voice(3)), expected)
                self.assertEqual(asked, ["quick", "careful"])

    def test_a_recording_that_switches_to_urdu_is_not_all_english(self):
        model, asked = whisper(0.98, 0.02, 0.99, careful=0.99)
        self.assertFalse(is_all_english(model, voice(17)))
        self.assertEqual(asked, ["quick", "quick"])  # settled, so the rest is not read

    def test_every_window_of_a_long_recording_is_read(self):
        model, asked = whisper(0.98, 0.97, 0.99)
        self.assertTrue(is_all_english(model, voice(17)))
        self.assertEqual(asked, ["quick"] * 3)

    def test_an_empty_recording_is_left_alone(self):
        self.assertFalse(is_all_english(whisper()[0], []))


if __name__ == "__main__":
    unittest.main()
