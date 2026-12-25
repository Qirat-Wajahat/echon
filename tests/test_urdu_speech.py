"""Urdu speech goes to the Urdu-trained model; nothing else changes."""

import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for path in (ROOT, os.path.join(ROOT, "backend")):
    if path not in sys.path:
        sys.path.insert(0, path)

import pipeline  # noqa: E402
from ml import groq_asr  # noqa: E402

URDU = "اپنی اداسیوں کا سبب کیا سناؤں"


def model(language, text, decoded):
    """A stand-in speech model that notes when its words are really decoded."""
    def segments():
        decoded.append(text)
        yield SimpleNamespace(text=text, start=0.0, end=2.0, no_speech_prob=0.05, avg_logprob=-0.3, compression_ratio=1.1)

    def transcribe(audio, language=language, **options):
        return segments(), SimpleNamespace(language=language, language_probability=0.91, all_language_probs=None)
    return SimpleNamespace(transcribe=transcribe)


def run(detected, spoken_language=None, urdu_model=True, groq=False):
    decoded, sent = [], []

    def groq_transcribe(path, language, prompt):
        sent.append(language)
        return model(language, "groq words", decoded).transcribe(None)

    with patch.object(pipeline, "whisper_model", model(detected, "plain words", decoded)), \
            patch.object(pipeline, "urdu_whisper_model", model("ur", URDU, decoded) if urdu_model else None), \
            patch.object(pipeline, "is_all_english", return_value=False), \
            patch.object(pipeline, "decode_audio", return_value=[0.0] * 16000), \
            patch.object(groq_asr, "groq_asr_status", return_value={"enabled": groq}), \
            patch.object(groq_asr, "transcribe", side_effect=groq_transcribe):
        transcript, language, _, stages, _ = pipeline.transcribe_branch("clip.wav", True, spoken_language=spoken_language)
    return SimpleNamespace(transcript=transcript, language=language, engine=stages["asr_engine"], decoded=decoded, sent=sent)


class UrduSpeechTests(unittest.TestCase):
    def test_detected_urdu_is_written_down_by_the_urdu_model_only(self):
        result = run("ur")
        self.assertEqual((result.transcript, result.engine), (URDU, "local_whisper_small_urdu"))
        self.assertEqual(result.decoded, [URDU])  # plain Whisper only named the language

    def test_chosen_urdu_uses_it_even_when_groq_is_on(self):
        result = run("en", "ur", groq=True)
        self.assertEqual((result.transcript, result.sent), (URDU, []))

    def test_english_and_mixed_speech_are_untouched(self):
        self.assertEqual(run("en").transcript, "plain words")
        self.assertEqual(run("en", "en").engine, "local_whisper_small")
        self.assertEqual(run("ur", "mixed").engine, "local_whisper_small")
        self.assertEqual(run("ur", "mixed", groq=True).sent, ["ur"])

    def test_hindi_is_still_never_turned_into_urdu(self):
        result = run("hi")
        self.assertEqual((result.transcript, result.language), ("", "uncertain"))
        self.assertNotIn(URDU, result.decoded)

    def test_without_the_model_everything_works_as_before(self):
        self.assertEqual(run("ur", urdu_model=False).engine, "local_whisper_small")
        self.assertEqual(run("ur", "ur", urdu_model=False, groq=True).sent, ["ur"])



class TextLanguageHintTests(unittest.TestCase):
    def test_urdu_and_english_does_not_push_a_sentence_towards_urdu(self):
        from ml.language_id import identify_language
        for text, expected in (("Sounds perfect, friend.", "english"), ("مجھے نیند آ رہی ہے", "urdu"),
                               ("آج exam تھا", "code_switched"), ("Mujhe neend aa rahi hai", "roman_urdu")):
            with self.subTest(text=text):
                hint = pipeline.text_language_hint(text, "ur", "user_selected_mixed")
                self.assertEqual(identify_language(text, hint)["language"], expected)

    def test_other_choices_keep_their_language(self):
        self.assertEqual(pipeline.text_language_hint("Kia scene", "ur", "user_selected_ur"), "ur")
        self.assertEqual(pipeline.text_language_hint("Hello", "en", "automatic"), "en")
        self.assertEqual(pipeline.text_language_hint(" ", "ur", "user_selected_mixed"), "ur")


class WarmUpTests(unittest.TestCase):
    def test_warm_up_runs_and_leaves_nothing_behind(self):
        import contextlib
        import glob
        import io
        import os
        import tempfile
        before = set(glob.glob(os.path.join(tempfile.gettempdir(), "*.wav")))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            pipeline.warm_up()
        self.assertIn("voice warm-up", out.getvalue())
        self.assertEqual(set(glob.glob(os.path.join(tempfile.gettempdir(), "*.wav"))) - before, set())

    def test_a_failing_warm_up_never_stops_the_server(self):
        with patch.object(pipeline, "assess_audio_quality", side_effect=RuntimeError("no")):
            pipeline.warm_up()


if __name__ == "__main__":
    unittest.main()
