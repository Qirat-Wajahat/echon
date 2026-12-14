"""How a reply was produced (Groq or planner) and what Groq is told: the
`generation` diagnostics, the fallback reasons, the intent/correction context,
and the real /chat path. Groq is mocked with httpx.MockTransport, so nothing
leaves the machine."""

import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import httpx

from ml import llm_responder
from ml.dialogue import detect_dialogue_act
from ml.llm_responder import build_llm_context, generate_reply

FAKE_KEY = "gsk_test_not_a_real_key_456"
TEXT = {"language": "english", "response_language": "english",
        "segments": [{"text": "I'm bored", "language": "english"}],
        "top_emotion": "sad", "reliable": True, "strength": 0.9, "secondary_emotions": [], "signals": []}
INTERPRETATION = {"disagreement_detected": False, "should_mention": False, "reliability": "sufficient"}
FUSION = {"final_emotion": "sad", "fused_emotions": {"sad": 0.6, "neutral": 0.4}}
PLAN = {"response": "Being stuck with nothing to do gets boring fast.", "strategy": "boredom"}
GENERATION_KEYS = {"path", "llm_enabled", "llm_attempted", "provider_outcome", "validation",
                   "fallback_reason", "intent", "strategy", "latency_ms", "model"}


def context(message="No I'm just bored", history=None):
    history = history or []
    dialogue = detect_dialogue_act(message, history)
    return build_llm_context(message, TEXT, {}, {"quality_flags": []}, FUSION, INTERPRETATION,
                             "general", PLAN, dialogue=dialogue, history=history)


def client(reply="Want to just chat for a bit?", status=200, headers=None):
    def handler(request):
        if status != 200:
            return httpx.Response(status, headers=headers, json={"error": {"message": "limit"}})
        return httpx.Response(200, json={
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": reply}}],
            "usage": {"prompt_tokens": 900, "completion_tokens": 40}})
    return httpx.Client(transport=httpx.MockTransport(handler))


class GenerationTests(unittest.TestCase):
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

    def test_success_is_reported(self):
        with self.assertLogs("echon.llm", level="INFO") as logs:
            result = generate_reply(context(), PLAN, client=client())
        generation = result["generation"]
        self.assertEqual(set(generation), GENERATION_KEYS)
        self.assertEqual((generation["path"], generation["provider_outcome"], generation["validation"]),
                         ("llm", "success", "passed"))
        self.assertIsNone(generation["fallback_reason"])
        self.assertEqual(generation["model"], "openai/gpt-oss-120b")
        self.assertEqual(generation["intent"], "boredom")
        joined = "\n".join(logs.output)
        self.assertIn("reply_generation path=llm", joined)
        self.assertNotIn(FAKE_KEY, joined)
        self.assertNotIn("just bored", joined)  # no message content in the logs

    def test_invalid_reply_falls_back_with_reason(self):
        result = generate_reply(context(), PLAN, client=client(reply="आज का दिन कैसा था?"))
        self.assertEqual(result["response"], PLAN["response"])
        generation = result["generation"]
        self.assertEqual((generation["path"], generation["validation"], generation["fallback_reason"]),
                         ("planner", "failed", "groq_reply_failed_validation"))
        self.assertTrue(generation["llm_attempted"])

    def test_rate_limit_falls_back_with_reason(self):
        result = generate_reply(context(), PLAN, client=client(status=429, headers={"retry-after": "2"}))
        self.assertEqual(result["source"], "planner")
        self.assertEqual(result["generation"]["fallback_reason"], "groq_rate_limited")
        # While paused, the next turn is not sent at all.
        paused = generate_reply(context(), PLAN, client=client())
        self.assertFalse(paused["generation"]["llm_attempted"])
        self.assertEqual(paused["generation"]["fallback_reason"], "groq_rate_limit_pause")

    def test_disabled_groq_is_reported(self):
        os.environ["ECHON_LLM_ENABLED"] = "0"
        result = generate_reply(context(), PLAN, client=client())
        generation = result["generation"]
        self.assertEqual((generation["path"], generation["llm_enabled"], generation["llm_attempted"]),
                         ("planner", False, False))
        self.assertEqual(generation["fallback_reason"], "groq_disabled")

    def test_missing_key_is_reported_without_leaking(self):
        os.environ.pop("GROQ_API_KEY")
        result = generate_reply(context(), PLAN, client=client())
        self.assertEqual(result["generation"]["fallback_reason"], "groq_disabled")
        self.assertNotIn(FAKE_KEY, json.dumps(result))


class ContextTests(unittest.TestCase):
    def test_intent_and_distress_reach_groq(self):
        ctx = context()
        self.assertEqual(ctx["intent"], "boredom")
        self.assertFalse(ctx["words_express_distress"])

    def test_earlier_corrections_are_referenced_by_position_only(self):
        history = [
            {"text": "My parents went out", "response": "Things with family can be hard.", "emotion": "sad"},
            {"text": "No, there is no fight, they went to a party", "response": "Got it.",
             "emotion": "neutral", "strategy": "accept_correction"},
        ]
        ctx = context("Can you just chat with me?", history)
        self.assertEqual(ctx["corrections_in_earlier_turns"], [1])
        self.assertNotIn("party", json.dumps(ctx["corrections_in_earlier_turns"]))

    def test_prompt_forbids_inventing_and_contradicting(self):
        prompt = llm_responder.SYSTEM_PROMPT
        self.assertIn("Never invent events", prompt)
        self.assertIn("never contradict them", prompt)
        self.assertIn("Do not end every reply with a question", prompt)

    def test_empty_fields_are_not_sent(self):
        messages = llm_responder._messages(context(), [])
        system = messages[0]["content"]
        self.assertNotIn(": null", system)
        self.assertNotIn(": []", system)


class ChatEndpointTests(unittest.TestCase):
    """The real /chat handler, with Groq turned off (no network)."""

    @classmethod
    def setUpClass(cls):
        from fastapi.testclient import TestClient
        sys.path.insert(0, str(Path(__file__).parents[1] / "backend"))
        import main
        cls.client = TestClient(main.app)

    def test_chat_returns_intent_and_generation(self):
        with mock.patch.dict(os.environ, {"ECHON_LLM_ENABLED": "0"}):
            history = [{"text": "I'm hungry, waiting for food", "emotion": "neutral",
                        "response": "Hope the food arrives soon.", "strategy": "physical_state"}]
            response = self.client.post("/chat", json={"message": "Can you just chat with me?",
                                                       "history": history})
        self.assertEqual(response.status_code, 200)
        body = response.json()
        # Existing fields are unchanged; the new ones are additions.
        for key in ("response", "response_strategy", "response_source", "reply_emotion", "conversation"):
            self.assertIn(key, body)
        self.assertEqual(body["conversation"]["intent"], "companionship")
        self.assertEqual(body["response_strategy"], "casual_chat")
        self.assertEqual(body["response_generation"]["path"], "planner")
        self.assertEqual(body["response_generation"]["fallback_reason"], "groq_disabled")


if __name__ == "__main__":
    unittest.main()
