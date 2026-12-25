"""Groq speech-to-text (ml/groq_asr.py) and its place in transcription
(backend/pipeline.py). Groq is replaced by httpx.MockTransport and local
Whisper by a stub: no network requests are made and no real key is used."""

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx

sys.path.insert(0, str(Path(__file__).parents[1] / "backend"))
import pipeline  # noqa: E402

from ml import groq_asr  # noqa: E402
from ml.whisper_codeswitch import CODE_SWITCH_PROMPT  # noqa: E402

GROQ_ON = {"ECHON_ASR_PROVIDER": "groq", "GROQ_API_KEY": "test-key-not-real"}


def groq_reply(text, language="Urdu", status=200, headers=None, avg_logprob=-0.3):
    requests = []

    def handler(request):
        requests.append(request)
        if status != 200:
            return httpx.Response(status, headers=headers or {}, json={"error": {"message": "limit"}})
        return httpx.Response(200, json={
            "text": text, "language": language, "duration": 2.5,
            "segments": [{"text": text, "start": 0.0, "end": 2.5, "no_speech_prob": 0.02,
                          "avg_logprob": avg_logprob, "compression_ratio": 1.1}]})

    def make_client(timeout):
        return httpx.Client(transport=httpx.MockTransport(handler))

    return make_client, requests


def run(spoken_language, client_factory, env=GROQ_ON, local_text="مقامی متن", all_english=False):
    local_calls = []

    def local_transcribe(audio, language=None, **options):
        local_calls.append({"language": language, **options})
        info = SimpleNamespace(language=language or "en", language_probability=0.9, all_language_probs=None)
        segment = SimpleNamespace(text=local_text, start=0.0, end=2.0, no_speech_prob=0.05,
                                  avg_logprob=-0.4, compression_ratio=1.2)
        return iter([segment]), info

    with patch.dict(os.environ, env, clear=False), \
            patch.object(groq_asr, "_http_client", side_effect=client_factory), \
            patch.object(pipeline, "urdu_whisper_model", None), \
            patch.object(pipeline, "is_all_english", return_value=all_english), \
            patch.object(pipeline.whisper_model, "transcribe", side_effect=local_transcribe), \
            patch.object(pipeline, "decode_audio", return_value=[0.0] * 16000), \
            patch("builtins.open", unittest.mock.mock_open(read_data=b"RIFF")):
        result = pipeline.transcribe_branch("clip.wav", True, spoken_language=spoken_language)
    return result, local_calls


class GroqTranscriptionTests(unittest.TestCase):
    def setUp(self):
        groq_asr._paused_until = 0.0
        os.environ.pop("ECHON_ASR_PROVIDER", None)

    def tearDown(self):
        groq_asr._paused_until = 0.0

    def test_off_by_default(self):
        self.assertFalse(groq_asr.groq_asr_status()["enabled"])
        client, requests = groq_reply("unused")
        (_, _, _, stages, _), local = run("mixed", client, env={})
        self.assertEqual(requests, [])
        self.assertEqual(len(local), 1)
        self.assertEqual(stages["asr_engine"], "local_whisper_small")

    def test_mixed_choice_uses_groq_with_the_codeswitch_prompt(self):
        client, requests = groq_reply("میں نے نئی animations دیکھیں، I am obsessed")
        (transcript, language, _, stages, _), local = run("mixed", client)
        self.assertEqual(local, [])
        self.assertEqual(len(requests), 1)
        body = requests[0].content.decode("utf-8", "replace")
        self.assertIn('name="language"\r\n\r\nur', body)
        self.assertIn(CODE_SWITCH_PROMPT.splitlines()[0][:20], body)
        self.assertIn("whisper-large-v3-turbo", body)
        self.assertEqual(stages["asr_engine"], "groq_whisper-large-v3-turbo")
        self.assertEqual(stages["decode_strategy"], "user_selected_mixed")
        self.assertEqual(language, "ur")
        self.assertIn("animations", transcript)

    def test_mixed_choice_with_only_english_is_one_plain_english_request(self):
        client, requests = groq_reply("Let's talk freely.", language="English")
        (transcript, language, _, _, _), local = run("mixed", client, all_english=True)
        self.assertEqual((len(requests), local), (1, []))
        body = requests[0].content.decode("utf-8", "replace")
        self.assertIn('name="language"\r\n\r\nen', body)
        self.assertNotIn('name="prompt"', body)
        self.assertEqual((transcript, language), ("Let's talk freely.", "en"))

    def test_urdu_choice_is_a_plain_urdu_request(self):
        client, requests = groq_reply("میں ٹھیک ہوں")
        (transcript, language, _, stages, _), _ = run("ur", client)
        body = requests[0].content.decode("utf-8", "replace")
        self.assertIn('name="language"\r\n\r\nur', body)
        self.assertNotIn('name="prompt"', body)
        self.assertEqual((transcript, language), ("میں ٹھیک ہوں", "ur"))

    def test_english_choice(self):
        client, requests = groq_reply("I am fine", language="English")
        (transcript, language, _, _, _), _ = run("en", client)
        self.assertIn('name="language"\r\n\r\nen', requests[0].content.decode("utf-8", "replace"))
        self.assertEqual((transcript, language), ("I am fine", "en"))

    def test_detect_mode_stays_on_local_whisper(self):
        client, requests = groq_reply("unused")
        (_, _, _, stages, _), local = run(None, client)
        self.assertEqual(requests, [])
        self.assertEqual(local[0]["language"], None)
        self.assertEqual(stages["asr_engine"], "local_whisper_small")

    def test_rate_limit_falls_back_and_pauses_groq(self):
        client, requests = groq_reply("", status=429, headers={"retry-after": "864"})
        (transcript, _, _, stages, _), local = run("mixed", client)
        self.assertEqual(len(local), 1)
        self.assertEqual(transcript, "مقامی متن")
        self.assertEqual(stages["asr_engine"], "local_whisper_small")
        self.assertEqual(stages["asr_groq_unavailable"], "rate_limited")
        self.assertGreater(groq_asr.paused_seconds(), 800)
        # While paused, Groq is not asked again.
        (_, _, _, stages, _), _ = run("mixed", client)
        self.assertEqual(len(requests), 1)
        self.assertEqual(stages["asr_groq_unavailable"], "rate_limited")

    def test_errors_and_timeouts_fall_back(self):
        client, _ = groq_reply("", status=500)
        (_, _, _, stages, _), local = run("ur", client)
        self.assertEqual((stages["asr_engine"], stages["asr_groq_unavailable"]), ("local_whisper_small", "http_500"))

        def timeout_client(timeout):
            def handler(request):
                raise httpx.ReadTimeout("slow", request=request)
            return httpx.Client(transport=httpx.MockTransport(handler))

        (_, _, _, stages, _), local = run("ur", timeout_client)
        self.assertEqual(stages["asr_groq_unavailable"], "ReadTimeout")
        self.assertEqual(len(local), 1)

    def test_devanagari_from_groq_is_still_rejected(self):
        client, _ = groq_reply("मैं office गया", language="Hindi")
        (transcript, language, _, stages, _), _ = run("mixed", client)
        self.assertEqual(transcript, "")
        self.assertEqual(language, "unsupported")
        self.assertEqual(stages["segments"], [])

    def test_key_is_never_in_status_or_errors(self):
        with patch.dict(os.environ, GROQ_ON):
            self.assertNotIn("test-key-not-real", str(groq_asr.groq_asr_status()))
        client, _ = groq_reply("", status=401)
        (_, _, _, stages, _), _ = run("ur", client)
        self.assertNotIn("test-key-not-real", str(stages))


class StatusEndpointTests(unittest.TestCase):
    def test_status_reports_groq_transcription_without_secrets(self):
        import main
        from fastapi.testclient import TestClient

        client = TestClient(main.app)
        with patch.dict(os.environ, {"ECHON_ASR_PROVIDER": "local"}):
            self.assertFalse(client.get("/status").json()["groq_transcription"])
        with patch.dict(os.environ, GROQ_ON):
            body = client.get("/status").json()
        self.assertTrue(body["groq_transcription"])
        self.assertEqual(body["transcription_model"], "whisper-large-v3-turbo")
        self.assertNotIn("test-key-not-real", str(body))


if __name__ == "__main__":
    unittest.main()
