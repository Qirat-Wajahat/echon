"""LLM reply layer, tested with a fake client (no network, no API cost)."""

import unittest
from types import SimpleNamespace

from ml import llm_responder
from ml.llm_responder import build_llm_context, generate_reply, validate_reply

PLAN = {"response": "That sounds really heavy. What has been the hardest part?",
        "strategy": "reflect_explore"}
TEXT = {"language": "code_switched", "response_language": "code_switched",
        "segments": [{"text": "I am OK.", "language": "english"},
                     {"text": "Lakin aj k din bhot hectic tha.", "language": "roman_urdu"}],
        "top_emotion": "sad", "reliable": True, "secondary_emotions": [], "signals": ["hope"]}
INTERPRETATION = {"disagreement_detected": True, "disagreement_type": "neutral_text_negative_voice",
                  "should_mention": True, "reliability": "sufficient", "audio_confidence": 0.55,
                  "response_instruction": "Gently mention the difference."}


class FakeClient:
    def __init__(self, text="Lagta hai aaj ka din kaafi hectic tha. Ab aap kaisa feel kar rahe hain?",
                 stop_reason="end_turn", error=None):
        self.calls = []
        self._reply = SimpleNamespace(
            stop_reason=stop_reason, content=[SimpleNamespace(type="text", text=text)])
        self._error = error
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self._error:
            raise self._error
        return self._reply


def context():
    return build_llm_context(
        "I am OK. Lakin aj k din bhot hectic tha.", TEXT, {"sad": 0.55, "neutral": 0.45},
        {"quality_flags": []}, {"final_emotion": "sad"}, INTERPRETATION, "general", PLAN)


class LLMResponderTests(unittest.TestCase):
    def test_context_carries_structured_analysis_not_just_one_label(self):
        ctx = context()
        for key in ("user_message", "language", "reply_language", "text_emotion", "audio_emotion",
                    "audio_reliability", "audio_quality_flags", "fused_emotion",
                    "disagreement_detected", "disagreement_type", "should_mention",
                    "response_strategy", "response_instruction", "user_intent"):
            self.assertIn(key, ctx)
        self.assertEqual(ctx["audio_emotion"], "sad")

    def test_request_shape_history_and_operator_note(self):
        client = FakeClient()
        history = [{"text": "Aaj bohat kaam tha", "response": "Lagta hai thak gaye hain.",
                    "emotion": "sad", "strategy": "reflect_explore"}]
        result = generate_reply(context(), PLAN, history, client=client)
        self.assertEqual(result["source"], "llm")
        call = client.calls[0]
        self.assertEqual(call["model"], llm_responder.LLM_MODEL)
        roles = [m["role"] for m in call["messages"]]
        self.assertEqual(roles, ["user", "assistant", "user", "system"])
        self.assertIn('"should_mention": true', call["messages"][-1]["content"])
        self.assertEqual(call["fallbacks"], "default")

    def test_wrong_script_reply_falls_back_to_planner(self):
        client = FakeClient(text="आप कैसा महसूस कर रहे हैं?")
        result = generate_reply(context(), PLAN, client=client)
        self.assertEqual(result["source"], "planner")
        self.assertEqual(result["response"], PLAN["response"])
        self.assertEqual(result["llm_error"], "invalid_reply")

    def test_api_error_and_refusal_fall_back(self):
        for client, reason in ((FakeClient(error=TimeoutError()), "TimeoutError"),
                               (FakeClient(stop_reason="refusal"), "refusal")):
            result = generate_reply(context(), PLAN, client=client)
            self.assertEqual(result["source"], "planner")
            self.assertEqual(result["llm_error"], reason)

    def test_crisis_never_goes_to_the_llm(self):
        client = FakeClient()
        crisis = {"response": "I'm really glad you told me...", "strategy": "crisis"}
        result = generate_reply(context(), crisis, client=client)
        self.assertEqual(result["source"], "planner")
        self.assertEqual(client.calls, [])

    def test_disabled_by_default(self):
        self.assertIsNone(llm_responder._client())

    def test_reply_validation_by_language(self):
        self.assertTrue(validate_reply("آپ کیسا محسوس کر رہے ہیں؟", "urdu"))
        self.assertFalse(validate_reply("How are you feeling?", "urdu"))
        self.assertTrue(validate_reply("Aap kaisa mehsoos kar rahe hain?", "roman_urdu"))
        self.assertFalse(validate_reply("آپ کیسا محسوس کر رہے ہیں؟", "roman_urdu"))
        self.assertFalse(validate_reply("x" * 800, "english"))
        self.assertFalse(validate_reply("  ", "english"))


if __name__ == "__main__":
    unittest.main()
