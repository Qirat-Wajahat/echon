"""Balanced voice/text fusion, and the conversation-layer fixes: whole-chat
context, natural tone, script checks that catch Roman Urdu inside Urdu-script
replies, and models that think before answering."""

import json
import os
import unittest

import httpx

from ml import fusion, llm_responder
from ml.fusion import fuse_predictions
from ml.llm_responder import (
    _messages,
    generate_reply,
    roman_urdu_leaks,
    tidy_reply,
    validate_reply,
)

LABELS = fusion.SHARED_LABELS
FAKE_KEY = "test-key-not-real"


def peaked(top, share):
    rest = (1 - share) / (len(LABELS) - 1)
    return {label: share if label == top else rest for label in LABELS}


class BalancedFusionTests(unittest.TestCase):
    def test_clear_voice_is_no_longer_outvoted_by_flat_looking_words(self):
        # The text model is sharp by nature (0.70 is ordinary for it) and the
        # voice model flat (0.40 is a clear reading for it). Plain averaging
        # let "neutral" words win; balanced fusion follows the clear voice.
        result = fuse_predictions(peaked("angry", 0.40), peaked("neutral", 0.70))
        self.assertEqual(result["final_emotion"], "angry")
        self.assertEqual(result["fusion_method"], "confidence_balanced_reliability_adjusted")
        self.assertTrue(result["fusion_diagnostic"]["balanced"])

    def test_confident_words_still_win_over_an_unsure_voice(self):
        result = fuse_predictions(peaked("angry", 0.30), peaked("happy", 0.95))
        self.assertEqual(result["final_emotion"], "happy")

    def test_neither_model_wins_by_default(self):
        # Both at their own typical confidence: each wins some disagreements.
        voice_wins = fuse_predictions(peaked("sad", 0.45), peaked("happy", 0.55))["final_emotion"]
        text_wins = fuse_predictions(peaked("sad", 0.30), peaked("happy", 0.92))["final_emotion"]
        self.assertEqual((voice_wins, text_wins), ("sad", "happy"))

    def test_the_result_is_always_one_of_the_two_readings(self):
        # Real recording: calm voice (neutral, happy close behind) and critical
        # words (angry, happy second). The compromise "happy" must not win.
        voice = {"angry": 0.15, "disgust": 0.12, "fearful": 0.14, "happy": 0.21, "neutral": 0.22, "sad": 0.16}
        words = {"angry": 0.57, "disgust": 0.05, "fearful": 0.04, "happy": 0.2, "neutral": 0.1, "sad": 0.04}
        result = fuse_predictions(voice, words)
        self.assertIn(result["final_emotion"], {"neutral", "angry"})
        self.assertEqual(result["fusion_diagnostic"]["candidates"], ["angry", "neutral"])
        self.assertAlmostEqual(result["final_score"], result["fused_emotions"][result["final_emotion"]])

    def test_balancing_never_changes_a_models_own_ranking(self):
        audio = {"angry": 0.3, "disgust": 0.1, "fearful": 0.25, "happy": 0.05, "neutral": 0.2, "sad": 0.1}
        for temperature in (fusion.AUDIO_TEMPERATURE, fusion.TEXT_TEMPERATURE):
            scaled = fusion._balanced(fusion._distribution(audio), temperature)
            self.assertEqual(sorted(audio, key=audio.get), sorted(scaled, key=scaled.get))
            self.assertAlmostEqual(sum(scaled.values()), 1.0)

    def test_a_single_modality_keeps_its_own_scores(self):
        text = peaked("happy", 0.7)
        result = fuse_predictions({}, text, audio_reliability=0.0)
        self.assertAlmostEqual(result["fused_emotions"]["happy"], 0.7)
        self.assertFalse(result["fusion_diagnostic"]["balanced"])
        self.assertEqual(result["fusion_method"], "reliability_adjusted_fixed_baseline")

    def test_contributions_still_add_up_to_the_fused_scores(self):
        result = fuse_predictions(peaked("sad", 0.4), peaked("neutral", 0.6))
        diagnostic = result["fusion_diagnostic"]
        for label in LABELS:
            self.assertAlmostEqual(diagnostic["audio_contributions"][label] + diagnostic["text_contributions"][label],
                                   result["fused_emotions"][label])
        self.assertAlmostEqual(sum(result["fused_emotions"].values()), 1.0)


class ScriptCheckTests(unittest.TestCase):
    def test_roman_urdu_inside_an_urdu_script_mix_is_rejected(self):
        # Seen from openai/gpt-oss-20b on a mixed-script message.
        for reply in ("یہ سن کر بہت خوشی ہوئی، nerves اور relief ka perfect mix ہوتا ہے!",
                      "Pizza ka treat! کونسے style ka order kar رہی ہو؟"):
            with self.subTest(reply=reply):
                self.assertTrue(roman_urdu_leaks(reply))
                self.assertFalse(validate_reply(reply, "code_switched"))

    def test_a_proper_mix_still_passes(self):
        reply = "Presentation کے بعد والا relief سب سے best feeling ہوتی ہے!"
        self.assertEqual(roman_urdu_leaks(reply), [])
        self.assertTrue(validate_reply(reply, "code_switched"))

    def test_roman_urdu_replies_are_unaffected(self):
        self.assertTrue(validate_reply("Arey wah, phir to party banti hai!", "roman_urdu"))
        self.assertTrue(validate_reply("Chai pi ke so jao yaar, best combo.", "code_switched_roman"))

    def test_hidden_thinking_never_reaches_the_user(self):
        self.assertEqual(tidy_reply("<think>The user is tired.</think>Chai, phir neend!"), "Chai, phir neend!")
        self.assertEqual(tidy_reply("<think>unfinished thought"), "")


class ConversationContextTests(unittest.TestCase):
    def test_the_model_sees_the_whole_recent_chat(self):
        history = [{"text": f"message {i}", "response": f"reply {i}", "emotion": None, "strategy": None}
                   for i in range(16)]
        messages = _messages({"user_message": "latest", "reply_language": "english"}, history)
        users = [m["content"] for m in messages if m["role"] == "user"]
        self.assertEqual(len(users), llm_responder.HISTORY_TURNS + 1)
        self.assertGreaterEqual(llm_responder.HISTORY_TURNS, 12)
        self.assertEqual(users[-2:], ["message 15", "latest"])

    def test_prompt_asks_for_a_natural_friend_without_announcing_memory(self):
        prompt = llm_responder.SYSTEM_PROMPT
        for phrase in ("Never announce that you remember", "Have a personality", "playful",
                       "misheard words", "hints from a simpler rule-based planner"):
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, prompt)

    def test_every_language_has_an_example(self):
        for language, guide in llm_responder.LANGUAGE_GUIDE.items():
            with self.subTest(language=language):
                self.assertIn("e.g.", guide.replace("Example", "e.g."))


class ModelRequestTests(unittest.TestCase):
    def setUp(self):
        keys = ("ECHON_LLM_ENABLED", "GROQ_API_KEY", "ECHON_LLM_FALLBACK_MODELS")
        self._saved = {key: os.environ.pop(key, None) for key in keys}
        os.environ.update({"ECHON_LLM_ENABLED": "1", "GROQ_API_KEY": FAKE_KEY,
                           "ECHON_LLM_FALLBACK_MODELS": "openai/gpt-oss-20b,qwen/qwen3.8-27b"})
        llm_responder._paused_until = 0.0
        llm_responder._backup_paused_until.clear()

    def tearDown(self):
        for key, value in self._saved.items():
            os.environ.pop(key, None)
            if value is not None:
                os.environ[key] = value
        llm_responder._paused_until = 0.0
        llm_responder._backup_paused_until.clear()

    def test_each_model_family_gets_only_the_settings_it_accepts(self):
        bodies = {}

        def handler(request):
            body = json.loads(request.content)
            bodies[body["model"]] = body
            if body["model"] != "qwen/qwen3.8-27b":
                return httpx.Response(429, headers={"retry-after": "30"}, json={})
            return httpx.Response(200, json={"choices": [{"message": {"content": "Chai first, then sleep."}}]})

        context = {"user_message": "tea or sleep?", "reply_language": "english", "intent": "question"}
        result = generate_reply(context, {"response": "local", "strategy": "advice"},
                                client=httpx.Client(transport=httpx.MockTransport(handler)))
        self.assertEqual(result["generation"]["model"], "qwen/qwen3.8-27b")
        self.assertEqual(result["response"], "Chai first, then sleep.")
        self.assertIn("reasoning_effort", bodies["openai/gpt-oss-120b"])
        self.assertNotIn("reasoning_format", bodies["openai/gpt-oss-120b"])
        self.assertEqual(bodies["qwen/qwen3.8-27b"].get("reasoning_format"), "hidden")
        self.assertNotIn("reasoning_effort", bodies["qwen/qwen3.8-27b"])


if __name__ == "__main__":
    unittest.main()
