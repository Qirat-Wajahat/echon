"""Groq reply layer, tested offline: requests go to an httpx MockTransport,
so nothing leaves the machine and no free-tier quota is used."""

import inspect
import json
import os
import sys
import unittest

import httpx

from ml import llm_responder
from ml.llm_responder import build_llm_context, generate_reply, validate_reply

FAKE_KEY = "gsk_test_not_a_real_key_123"
PLAN = {"response": "That sounds really heavy. What has been the hardest part?",
        "strategy": "reflect_explore"}
TEXT = {"language": "code_switched", "response_language": "code_switched",
        "segments": [{"text": "I am OK.", "language": "english"},
                     {"text": "لیکن آج کا دن بہت hectic تھا۔", "language": "code_switched"}],
        "top_emotion": "sad", "reliable": True, "strength": 1.15,
        "secondary_emotions": [], "signals": ["hope"]}
INTERPRETATION = {"disagreement_detected": True, "disagreement_type": "neutral_text_negative_voice",
                  "should_mention": True, "reliability": "sufficient", "audio_confidence": 0.55,
                  "response_instruction": "Gently mention the difference."}
FUSION = {"final_emotion": "sad", "fused_emotions": {"sad": 0.6, "neutral": 0.4}}
MIXED_REPLY = "یہ واقعی heavy لگ رہا ہے۔ How are you feeling now?"


def context(language="code_switched", message="میں ٹھیک ہوں، but today was hectic."):
    text = {**TEXT, "language": language, "response_language": language}
    return build_llm_context(message, text, {"sad": 0.55, "neutral": 0.45}, {"quality_flags": []},
                             FUSION, INTERPRETATION, "general", PLAN)


def groq_client(reply=MIXED_REPLY, status=200, headers=None, body=None, error=None):
    """An httpx client whose transport answers like Groq's chat endpoint."""
    requests = []

    def handler(request):
        requests.append(request)
        if error:
            raise error
        if body is not None:
            return httpx.Response(status, headers=headers, content=body)
        payload = {"choices": [{"index": 0, "finish_reason": "stop",
                                "message": {"role": "assistant", "content": reply}}],
                   "usage": {"prompt_tokens": 1400, "completion_tokens": 220, "total_tokens": 1620}}
        return httpx.Response(status, headers=headers, json=payload)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    client.requests = requests
    return client


class GroqTestCase(unittest.TestCase):
    def setUp(self):
        self._saved = {k: os.environ.pop(k, None)
                       for k in ("ECHON_LLM_ENABLED", "GROQ_API_KEY", "ECHON_LLM_FALLBACK_MODELS")}
        os.environ["ECHON_LLM_ENABLED"] = "1"
        os.environ["GROQ_API_KEY"] = FAKE_KEY
        llm_responder._paused_until = 0.0

    def tearDown(self):
        for key, value in self._saved.items():
            os.environ.pop(key, None)
            if value is not None:
                os.environ[key] = value
        llm_responder._paused_until = 0.0


class GroqRequestTests(GroqTestCase):
    def test_only_supported_reply_languages_and_scripts_are_accepted(self):
        self.assertTrue(validate_reply("That sounds difficult.", "english"))
        self.assertTrue(validate_reply("یہ واقعی مشکل لگتا ہے۔", "urdu"))
        self.assertTrue(validate_reply("یہ واقعی difficult لگتا ہے۔", "code_switched"))
        self.assertTrue(validate_reply("Aap kaisa mehsoos kar rahe hain?", "roman_urdu"))
        self.assertTrue(validate_reply("Lagta hai din hectic tha, how are you now?",
                                       "code_switched_roman"))
        for language in ("english", "urdu", "roman_urdu", "code_switched", "code_switched_roman"):
            self.assertFalse(validate_reply("आज का दिन कैसा था?", language))
            self.assertFalse(validate_reply("Okay, आज का दिन कैसा था?", language))
        self.assertFalse(validate_reply("آپ کیسے ہیں؟", "roman_urdu"))
        self.assertFalse(validate_reply("Aap kaisa mehsoos kar rahe hain?", "unsupported"))
        self.assertFalse(validate_reply("Aap kaisa mehsoos kar rahe hain?", "hindi"))
        self.assertFalse(validate_reply("یہ اردو جواب ہے۔", "code_switched"))

    def test_low_transcription_confidence_is_exposed_to_llm_context(self):
        transcription = {
            "raw_transcript": "unclear words",
            "decode_strategy": "urdu_fallback",
            "confidence": 0.42,
        }
        result = build_llm_context(
            "unclear words",
            TEXT,
            {"sad": 0.55, "neutral": 0.45},
            {"quality_flags": []},
            FUSION,
            INTERPRETATION,
            "general",
            PLAN,
            transcription=transcription,
        )
        self.assertNotIn("raw_transcript", result)
        self.assertFalse(result["transcription_reliable"])
        self.assertEqual(result["transcription_confidence"], 0.42)

    def test_groq_receives_the_mixed_script_transcript_unchanged(self):
        transcript = "میں اپنے laptop پر project test کر رہی ہوں۔"
        context_data = build_llm_context(
            transcript,
            TEXT,
            {"sad": 0.55, "neutral": 0.45},
            {"quality_flags": []},
            FUSION,
            INTERPRETATION,
            "general",
            PLAN,
            transcription={
                "raw_transcript": "मैं अपने लैपटॉप पर प्रोजेक्ट टेस्ट कर रही हूँ।",
                "decode_strategy": "urdu_fallback",
                "confidence": 0.95,
            },
        )
        client = groq_client()
        generate_reply(context_data, PLAN, client=client)
        messages = json.loads(client.requests[0].content)["messages"]
        # The user's turn is followed only by the reply-language reminder.
        self.assertEqual(messages[-2], {"role": "user", "content": transcript})
        self.assertEqual(messages[-1]["role"], "system")
        self.assertTrue(messages[-1]["content"].startswith("Reply language for this message:"))
        self.assertNotIn(transcript, messages[-1]["content"])
        self.assertNotRegex(messages[0]["content"], r"[\u0900-\u097f]")
        self.assertNotRegex(messages[-1]["content"], r"[\u0900-\u097f]")

    def test_groq_is_called_with_history_and_emotion_context(self):
        client = groq_client()
        history = [{"text": "آج بہت کام تھا", "response": "لگتا ہے آپ تھک گئے ہیں۔",
                    "emotion": "sad", "strategy": "reflect_explore"}]
        result = generate_reply(context(), PLAN, history, client=client)
        self.assertEqual(result["source"], "llm")
        self.assertEqual(result["response"], MIXED_REPLY)
        self.assertEqual(result["usage"], {"input_tokens": 1400, "output_tokens": 220})

        request = client.requests[0]
        self.assertEqual(str(request.url), llm_responder.GROQ_CHAT_URL)
        self.assertEqual(request.headers["authorization"], f"Bearer {FAKE_KEY}")
        body = json.loads(request.content)
        self.assertEqual(body["model"], "openai/gpt-oss-120b")
        self.assertEqual(body["reasoning_effort"], "low")
        roles = [m["role"] for m in body["messages"]]
        self.assertEqual(roles, ["system", "user", "assistant", "user", "system"])
        self.assertEqual(body["messages"][-1]["content"],
                         "Reply language for this message: " + llm_responder.LANGUAGE_GUIDE["code_switched"])
        system = body["messages"][0]["content"]
        for field in ('"text_emotion": "sad"', '"audio_emotion": "sad"', '"audio_confidence": 0.55',
                      '"fused_emotion": "sad"', '"should_mention": true',
                      '"disagreement_type": "neutral_text_negative_voice"',
                      '"reply_language": "code_switched"', '"response_strategy": "reflect_explore"'):
            self.assertIn(field, system)
        self.assertEqual(body["messages"][1]["content"], "آج بہت کام تھا")
        self.assertEqual(body["messages"][-2]["content"], "میں ٹھیک ہوں، but today was hectic.")
        # The user's words stay in user turns, never inside the system message.
        self.assertNotIn("bhot hectic", system.split("JSON):")[0])

    def test_urdu_and_english_replies_are_accepted(self):
        urdu = generate_reply(context("urdu", "آج کا دن بہت مشکل تھا"), PLAN,
                              client=groq_client("یہ سن کر افسوس ہوا۔ کیا ہوا تھا؟"))
        english = generate_reply(context("english", "Today was hard."), PLAN,
                                 client=groq_client("I'm sorry today was rough. What happened?"))
        mixed = generate_reply(context(), PLAN, client=groq_client(MIXED_REPLY))
        self.assertEqual(urdu["source"], "llm")
        self.assertEqual(english["source"], "llm")
        self.assertEqual(mixed["source"], "llm")

    def test_unsupported_script_input_never_reaches_groq(self):
        client = groq_client("آج کا دن کیسا تھا؟")
        unsupported_plan = {
            "response": "I can understand English or Urdu written in Urdu script.",
            "strategy": "unsupported_language",
        }
        result = generate_reply(
            context("unsupported", "मुझे बहुत गुस्सा आ रहा है"),
            unsupported_plan,
            client=client,
        )
        self.assertEqual(result["source"], "planner")
        self.assertEqual(result["response"], unsupported_plan["response"])
        self.assertEqual(client.requests, [])


class GroqFallbackTests(GroqTestCase):
    def test_rate_limit_falls_back_and_pauses_without_retrying(self):
        client = groq_client(status=429, headers={"retry-after": "42"},
                             body=b'{"error": {"message": "Rate limit reached"}}')
        first = generate_reply(context(), PLAN, client=client)
        self.assertEqual(first["source"], "planner")
        self.assertEqual(first["llm_error"], "rate_limited")
        self.assertEqual(len(client.requests), 1)
        second = generate_reply(context(), PLAN, client=client)
        self.assertEqual(second["llm_error"], "rate_limited_paused")
        self.assertEqual(len(client.requests), 1)
        self.assertIn("paused", llm_responder.llm_status()["reason"])

    def test_http_errors_timeouts_and_bad_bodies_fall_back(self):
        cases = {
            "http_401": groq_client(status=401, body=b'{"error": "invalid api key"}'),
            "http_500": groq_client(status=500, body=b"server error"),
            "ReadTimeout": groq_client(error=httpx.ReadTimeout("slow")),
            "ConnectError": groq_client(error=httpx.ConnectError("offline")),
            "malformed_response": groq_client(body=b"not json"),
        }
        for expected, client in cases.items():
            result = generate_reply(context(), PLAN, client=client)
            self.assertEqual(result["source"], "planner", expected)
            self.assertEqual(result["llm_error"], expected)

    def test_refusal_falls_back(self):
        client = groq_client(body=json.dumps({"choices": [{"message": {
            "role": "assistant", "content": None, "refusal": "I can't help with that."}}]}).encode())
        result = generate_reply(context(), PLAN, client=client)
        self.assertEqual(result["llm_error"], "refusal")

    def test_crisis_never_goes_to_groq(self):
        client = groq_client()
        crisis = {"response": "I'm really glad you told me...", "strategy": "crisis"}
        result = generate_reply(context(), crisis, client=client)
        self.assertEqual(result["source"], "planner")
        self.assertEqual(client.requests, [])

    def test_missing_key_or_disabled_means_no_request(self):
        client = groq_client()
        del os.environ["GROQ_API_KEY"]
        status = llm_responder.llm_status()
        self.assertFalse(status["enabled"])
        self.assertIn("GROQ_API_KEY", status["reason"])
        self.assertEqual(generate_reply(context(), PLAN, client=client)["source"], "planner")
        os.environ["GROQ_API_KEY"] = FAKE_KEY
        os.environ["ECHON_LLM_ENABLED"] = "0"
        self.assertEqual(generate_reply(context(), PLAN, client=client)["source"], "planner")
        self.assertEqual(client.requests, [])

    def test_key_never_in_status_results_or_logs(self):
        with self.assertLogs("echon.llm", level="WARNING") as logs:
            result = generate_reply(context(), PLAN,
                                    client=groq_client(status=401, body=b'{"error": "bad key"}'))
        self.assertNotIn(FAKE_KEY, str(llm_responder.llm_status()))
        self.assertNotIn(FAKE_KEY, json.dumps(result))
        self.assertNotIn(FAKE_KEY, "\n".join(logs.output))


class ProviderTests(unittest.TestCase):
    def test_no_anthropic_or_claude_code_remains(self):
        source = inspect.getsource(llm_responder).lower()
        self.assertNotIn("anthropic", source)
        self.assertNotIn("claude", source)
        self.assertNotIn("anthropic", sys.modules)

    def test_context_has_confidences_and_no_template_text(self):
        ctx = context()
        self.assertEqual(ctx["audio_confidence"], 0.55)
        self.assertEqual(ctx["text_emotion_strength"], 1.15)
        self.assertEqual(ctx["fused_emotion_score"], 0.6)
        self.assertIn("is_question", ctx)
        self.assertNotIn(PLAN["response"], str(ctx))

    def test_reply_validation_by_language(self):
        self.assertTrue(validate_reply("آپ کیسا محسوس کر رہے ہیں؟", "urdu"))
        self.assertFalse(validate_reply("How are you feeling?", "urdu"))
        self.assertFalse(validate_reply("Aap kaisa mehsoos kar rahe hain?", "unsupported"))
        self.assertFalse(validate_reply("آپ کیسا محسوس کر رہے ہیں؟", "unsupported"))
        self.assertFalse(validate_reply("x" * 800, "english"))
        self.assertFalse(validate_reply("  ", "english"))


if __name__ == "__main__":
    unittest.main()


class GroqConnectionTests(GroqTestCase):
    def _flaky_client(self, failures, error=None):
        calls = []

        def handler(request):
            calls.append(request)
            if len(calls) <= failures:
                raise error or httpx.ConnectError("connection reset")
            return httpx.Response(200, json={"choices": [{"message": {
                "role": "assistant", "content": MIXED_REPLY}}]})

        client = httpx.Client(transport=httpx.MockTransport(handler))
        client.calls = calls
        return client

    def test_one_failed_connect_is_retried_once(self):
        client = self._flaky_client(failures=1)
        result = generate_reply(context(), PLAN, client=client)
        self.assertEqual(result["source"], "llm")
        self.assertEqual(len(client.calls), 2)

    def test_connect_timeouts_give_up_after_two_attempts(self):
        client = self._flaky_client(failures=5, error=httpx.ConnectTimeout("slow"))
        result = generate_reply(context(), PLAN, client=client)
        self.assertEqual(result["source"], "planner")
        self.assertEqual(result["llm_error"], "ConnectTimeout")
        self.assertEqual(len(client.calls), 2)

    def test_read_timeout_is_not_retried(self):
        client = self._flaky_client(failures=5, error=httpx.ReadTimeout("slow"))
        result = generate_reply(context(), PLAN, client=client)
        self.assertEqual(result["llm_error"], "ReadTimeout")
        self.assertEqual(len(client.calls), 1)

    def test_shared_client_has_short_connect_timeout(self):
        shared = llm_responder._http_client()
        self.assertIs(shared, llm_responder._http_client())
        self.assertEqual(shared.timeout.connect, llm_responder.LLM_CONNECT_TIMEOUT_SECONDS)
