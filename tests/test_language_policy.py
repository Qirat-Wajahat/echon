"""ECHON language policy: English, Urdu script, Roman Urdu, and English–Urdu
code-switching (either script) are supported. Hindi is not supported:
Whisper's "hi" is never treated as Urdu, Devanagari is never presented as an
Urdu transcript, and unsupported or unconfirmed input never reaches the text
emotion classifier or Groq.
"""

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx

sys.path.insert(0, str(Path(__file__).parents[1] / "backend"))

import pipeline  # noqa: E402  (loads the models once, as test_api_security does)
from ml import llm_responder  # noqa: E402
from ml.language_id import identify_language  # noqa: E402
from ml.text_emotion import analyze_text, prepare_for_classifier  # noqa: E402

DEVANAGARI = "मुझे बहुत गुस्सा आ रहा है"
FAKE_CLASSIFIER_OUTPUT = [{"label": "sadness", "score": 0.9}, {"label": "neutral", "score": 0.1}]


def fake_classifier(inputs, truncation=True):
    return [FAKE_CLASSIFIER_OUTPUT for _ in inputs]


def fake_segments(text):
    return [SimpleNamespace(text=text, start=0.0, end=1.0, no_speech_prob=0.05,
                            avg_logprob=-0.2, compression_ratio=1.1)]


def fake_whisper(detected, text, probabilities=None):
    """A Whisper stand-in: automatic decode reports `detected`; a forced decode
    reports the forced language. Records every call's `language` argument."""
    calls = []

    def transcribe(audio, language=None, **options):
        calls.append(language)
        info = SimpleNamespace(
            language=language or detected,
            language_probability=1.0 if language else 0.8,
            all_language_probs=None if language else probabilities,
        )
        return iter(fake_segments(text)), info

    return transcribe, calls


def transcribe_with(detected, text, spoken_language=None, probabilities=None):
    transcribe, calls = fake_whisper(detected, text, probabilities)
    with patch.object(pipeline, "urdu_whisper_model", None), \
            patch.object(pipeline.whisper_model, "transcribe", side_effect=transcribe), \
            patch.object(pipeline, "decode_audio", return_value=[0.0] * 16000):
        result = pipeline.transcribe_audio("clip.wav", return_stages=True,
                                           spoken_language=spoken_language)
    return result, calls


class SupportedTextLanguageTests(unittest.TestCase):
    def assert_supported(self, text, language, response_language):
        info = identify_language(text)
        self.assertEqual(info["language"], language)
        self.assertEqual(info["response_language"], response_language)
        with patch("ml.text_emotion.text_classifier", side_effect=fake_classifier) as classifier:
            result = analyze_text(text)
        classifier.assert_called()
        self.assertEqual(result["language"], language)
        self.assertTrue(result["emotions"])

    def test_1_english_is_accepted(self):
        self.assert_supported("I feel really tired today", "english", "english")

    def test_2_urdu_script_is_accepted(self):
        self.assert_supported("مجھے آج بہت تھکاوٹ محسوس ہو رہی ہے", "urdu", "urdu")

    def test_3_roman_urdu_is_accepted(self):
        self.assert_supported("Mujhe aaj bohat thakawat ho rahi hai", "roman_urdu", "roman_urdu")

    def test_4_english_with_urdu_script_is_accepted(self):
        self.assert_supported("I am OK. لیکن آج کا دن بہت hectic تھا۔",
                              "code_switched", "code_switched")

    def test_5_english_with_roman_urdu_is_accepted(self):
        self.assert_supported("I am OK but aaj ka din bohat hectic tha yaar",
                              "code_switched", "code_switched_roman")

    def test_roman_urdu_message_is_not_rewritten(self):
        text = "Mujhe bohat ghussa aa raha hai"
        with patch("ml.text_emotion.text_classifier", side_effect=fake_classifier):
            result = analyze_text(text)
        # Only the classifier's copy is transliterated; segments keep the user's words.
        self.assertEqual(result["segments"][0]["text"], text)
        self.assertNotEqual(prepare_for_classifier(text, "roman_urdu"), text)

    def test_roman_urdu_particle_hi_is_not_hindi(self):
        # "hi" here is the Urdu emphatic particle, not a Hindi language code.
        self.assertEqual(identify_language("Usne phone hi band kar diya")["language"], "roman_urdu")


class WhisperHindiDetectionTests(unittest.TestCase):
    def test_6_hi_detection_is_not_converted_into_urdu(self):
        result, calls = transcribe_with("hi", "मैं बहुत परेशान हूँ")
        transcript, language, *_rest = result
        # Devanagari output makes it "unsupported"; either way it is not Urdu.
        self.assertIn(language, {"uncertain", "unsupported"})
        self.assertNotEqual(language, "ur")
        self.assertEqual(transcript, "")
        # Exactly one automatic decode; no forced Urdu re-decode.
        self.assertEqual(calls, [None])
        self.assertNotIn("ur", calls)

    def test_6b_hi_detection_with_urdu_script_text_is_still_uncertain(self):
        # Even if a "hi" decode happened to produce Urdu-looking text, the
        # detection is not relabelled as Urdu.
        result, calls = transcribe_with("hi", "میں بہت پریشان ہوں")
        self.assertEqual(result[1], "uncertain")
        self.assertEqual(result[0], "")
        self.assertEqual(calls, [None])

    def test_7_devanagari_output_is_not_a_valid_urdu_transcript(self):
        for spoken in (None, "ur"):
            with self.subTest(spoken_language=spoken):
                result, _ = transcribe_with("ur", "मैं बहुत परेशान हूँ", spoken_language=spoken)
                transcript, language = result[0], result[1]
                self.assertEqual(language, "unsupported")
                self.assertEqual(transcript, "")
                self.assertIn("devanagari_rejected", result[5])

    def test_7b_withheld_transcripts_never_reach_api_fields(self):
        transcribe, _ = fake_whisper("hi", "मैं बहुत परेशान हूँ")
        with patch.object(pipeline, "urdu_whisper_model", None), \
            patch.object(pipeline.whisper_model, "transcribe", side_effect=transcribe), \
                patch.object(pipeline, "decode_audio", return_value=[0.0] * 16000):
            transcript, language, _, stages, _ = pipeline.transcribe_branch("clip.wav", True)
        self.assertEqual(language, "unsupported")
        self.assertEqual(stages["raw_detected_language"], "hi")
        for field in ("raw_transcript", "selected_transcript", "postprocessed_transcript"):
            self.assertEqual(stages[field], "")
        self.assertEqual(stages["segments"], [])

    def test_10_uncertain_detection_does_not_silently_select_urdu(self):
        for detected in ("hi", "ar", "fa", "pa", None):
            with self.subTest(detected=detected):
                result, calls = transcribe_with(detected, "some words")
                self.assertEqual(result[1], "uncertain")
                self.assertEqual(calls, [None])
        # Urdu is the top label, but most probability is on unsupported languages.
        probabilities = [("ur", 0.30), ("hi", 0.28), ("pa", 0.25), ("en", 0.05)]
        result, calls = transcribe_with("ur", "میں ٹھیک ہوں", probabilities=probabilities)
        self.assertEqual(result[1], "uncertain")
        self.assertEqual(calls, [None])

    def test_supported_detections_are_accepted(self):
        result, calls = transcribe_with("ur", "میں ٹھیک ہوں")
        self.assertEqual((result[0], result[1]), ("میں ٹھیک ہوں", "ur"))
        result, calls = transcribe_with("en", "I am fine")
        self.assertEqual((result[0], result[1]), ("I am fine", "en"))
        self.assertEqual(calls, [None])

    def test_user_selected_urdu_is_the_only_forced_urdu_decode(self):
        result, calls = transcribe_with("hi", "میں ٹھیک ہوں", spoken_language="ur")
        self.assertEqual(calls, ["ur"])
        self.assertEqual(result[1], "ur")
        self.assertEqual(result[5], "user_selected_ur")
        # "hi" is not an accepted user choice; it means automatic detection.
        self.assertIsNone(pipeline.normalize_spoken_language("hi"))


def recording_groq_client():
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "یہ جواب ہے۔"}}]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    client.requests = requests
    return client


class UnsupportedSpeechPipelineTests(unittest.TestCase):
    def setUp(self):
        self._saved = {key: os.environ.get(key) for key in ("ECHON_LLM_ENABLED", "GROQ_API_KEY")}
        os.environ["ECHON_LLM_ENABLED"] = "1"
        os.environ["GROQ_API_KEY"] = "test-key-not-real"
        llm_responder._paused_until = 0.0

    def tearDown(self):
        for key, value in self._saved.items():
            os.environ.pop(key, None)
            if value is not None:
                os.environ[key] = value

    def run_pipeline(self, detected, text):
        transcribe, _ = fake_whisper(detected, text)
        client = recording_groq_client()
        quality = {"available": True, "reliability": 0.0, "pitch_available": False,
                   "duration_seconds": 2.0, "quality_flags": []}
        with patch.object(pipeline, "assess_audio_quality", return_value=quality), \
                patch.object(pipeline, "analyze_audio_branch", return_value=({}, 0.0)), \
                patch.object(pipeline, "compute_vocal_profile", return_value={}), \
                patch.object(pipeline, "print_fusion_diagnostic"), \
                patch.object(pipeline, "urdu_whisper_model", None), \
            patch.object(pipeline.whisper_model, "transcribe", side_effect=transcribe), \
                patch.object(pipeline, "decode_audio", return_value=[0.0] * 16000), \
                patch.object(llm_responder, "_http_client", return_value=client), \
                patch("ml.text_emotion.text_classifier", side_effect=fake_classifier) as classifier:
            result = pipeline.analyze("clip.wav")
        return result, classifier, client

    def test_8_and_9_hindi_speech_skips_emotion_pipeline_and_groq(self):
        for detected, text in (("hi", "मैं बहुत परेशान हूँ"), ("ur", "मैं बहुत परेशान हूँ")):
            with self.subTest(detected=detected):
                result, classifier, client = self.run_pipeline(detected, text)
                classifier.assert_not_called()
                self.assertEqual(client.requests, [])
                self.assertEqual(result["text_emotions"], {})
                self.assertIn(result["language"], {"uncertain", "unsupported"})
                self.assertNotEqual(result["language"], "ur")
                self.assertEqual(result["response_source"], "planner")
                self.assertIn(result["response_strategy"],
                              {"uncertain_language", "unsupported_language"})
                for field in ("transcript", "whisper_raw_transcript",
                              "whisper_selected_transcript", "response"):
                    self.assertNotRegex(result[field] or "", r"[ऀ-ॿ]")

    def test_supported_urdu_speech_still_reaches_groq(self):
        result, classifier, client = self.run_pipeline("ur", "آج کا دن بہت مشکل تھا")
        classifier.assert_called()
        self.assertEqual(len(client.requests), 1)
        self.assertEqual(result["response_source"], "llm")

    def test_9_typed_devanagari_is_not_sent_to_groq(self):
        client = recording_groq_client()
        with patch.object(llm_responder, "_http_client", return_value=client), \
                patch("ml.text_emotion.text_classifier", side_effect=fake_classifier) as classifier:
            result = pipeline.analyze_text_message(DEVANAGARI)
        classifier.assert_not_called()
        self.assertEqual(client.requests, [])
        self.assertEqual(result["language"], "unsupported")
        self.assertEqual(result["response_strategy"], "unsupported_language")

    def test_groq_prompt_never_asks_for_hindi_or_translation_into_urdu(self):
        prompt = llm_responder.SYSTEM_PROMPT
        self.assertIn("Never write Hindi or Devanagari", prompt)
        self.assertNotIn("into urdu", prompt.lower())
        self.assertIn("do not translate the user's words", prompt)
        self.assertNotIn("hindi", {key.lower() for key in llm_responder.LANGUAGE_GUIDE})


class SpeechStatusTests(unittest.TestCase):
    """The frontend relies on speech_status to tell "no speech" apart from
    "speech in a language ECHON could not confirm"."""

    def test_transcript_is_ok(self):
        self.assertEqual(pipeline.speech_status("ur", "kuch nahi", {}, {}), "ok")

    def test_unsupported_language_is_not_no_speech(self):
        self.assertEqual(pipeline.speech_status("unsupported", "", {}, {}), "unsupported_language")

    def test_uncertain_language_is_not_confirmed(self):
        self.assertEqual(pipeline.speech_status("uncertain", "", {}, {}), "language_not_confirmed")

    def test_empty_transcript_is_no_speech(self):
        self.assertEqual(pipeline.speech_status("en", "   ", {}, {}), "no_speech")


if __name__ == "__main__":
    unittest.main()
