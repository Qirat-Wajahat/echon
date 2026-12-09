"""Voice/text disagreement scenarios, run through the real fusion and the
response planner in English, Urdu script, and mixed Urdu-English."""

import unittest

from ml.disagreement import interpret_disagreement
from ml.fusion import fuse_predictions
from ml.responses import generate_response_plan
from ml.urdu_text import script_profile


def dist(top, score=0.7):
    rest = (1 - score) / 5
    return {e: (score if e == top else rest)
            for e in ("angry", "disgust", "fearful", "happy", "neutral", "sad")}


CLEAN = {"reliability": 1.0, "quality_flags": []}


def scenario(text_emotion, audio_emotion, audio_conf=0.6, text_strength=2.0,
             quality=CLEAN, history=None):
    audio = dist(audio_emotion, audio_conf) if audio_emotion else {}
    text = dist(text_emotion)
    fusion = fuse_predictions(audio, text, audio_reliability=quality["reliability"])
    return fusion, interpret_disagreement(
        fusion, audio, text_emotion, text_strength, audio_quality=quality, history=history)


def reply(message, language, fusion, interpretation, history=None):
    return generate_response_plan(
        message, fusion["final_emotion"], language, history=history,
        interpretation=interpretation, fused_emotions=fusion["fused_emotions"])


class DisagreementInterpretationTests(unittest.TestCase):
    def test_1_positive_text_sad_voice_is_gently_clarified(self):
        _, i = scenario("happy", "sad")
        self.assertTrue(i["should_mention"])
        self.assertEqual(i["disagreement_type"], "positive_text_negative_voice")
        self.assertEqual(i["response_strategy"], "gently_clarify")
        self.assertIn("Do not assume", i["response_instruction"])

    def test_2_sad_text_happy_voice(self):
        _, i = scenario("sad", "happy")
        self.assertTrue(i["should_mention"])
        self.assertEqual(i["disagreement_type"], "negative_text_positive_voice")

    def test_3_angry_text_calm_voice_is_a_soft_note(self):
        _, i = scenario("angry", "neutral")
        self.assertEqual(i["disagreement_type"], "negative_text_calm_voice")
        self.assertEqual(i["response_strategy"], "gently_note")

    def test_4_fearful_text_neutral_voice(self):
        _, i = scenario("fearful", "neutral")
        self.assertEqual(i["disagreement_type"], "negative_text_calm_voice")

    def test_5_matching_positive_signals(self):
        _, i = scenario("happy", "happy")
        self.assertFalse(i["disagreement_detected"])
        self.assertEqual(i["response_strategy"], "normal")

    def test_6_matching_negative_signals(self):
        _, i = scenario("sad", "sad")
        self.assertFalse(i["should_mention"])

    def test_different_negative_labels_are_not_a_contradiction(self):
        _, i = scenario("sad", "angry")
        self.assertTrue(i["disagreement_detected"])
        self.assertFalse(i["meaningful"])
        self.assertEqual(i["disagreement_type"], "same_valence_difference")

    def test_positive_words_said_calmly_are_not_a_contradiction(self):
        _, i = scenario("happy", "neutral")
        self.assertFalse(i["meaningful"])

    def test_7_low_audio_confidence_suppresses_mention(self):
        _, i = scenario("happy", "sad", audio_conf=0.3)
        self.assertTrue(i["meaningful"])
        self.assertFalse(i["should_mention"])
        self.assertEqual(i["suppressed_reason"], "low_audio_confidence")

    def test_7b_low_text_confidence_responds_cautiously(self):
        _, i = scenario("happy", "sad", text_strength=0.6)
        self.assertFalse(i["should_mention"])
        self.assertEqual(i["response_strategy"], "respond_cautiously")

    def test_8_poor_audio_quality_suppresses_voice_claims(self):
        noisy = {"reliability": 0.25, "quality_flags": ["extremely_noisy"]}
        fusion, i = scenario("neutral", "sad", quality=noisy)
        self.assertFalse(i["should_mention"])
        self.assertEqual(i["reliability"], "poor_audio_quality")
        plan = reply("I'm fine", "english", fusion, i)
        self.assertNotIn("voice", plan["response"].lower())

    def test_9_no_audio_at_all(self):
        fusion, i = scenario("sad", None)
        self.assertEqual(i["reliability"], "audio_unavailable")
        self.assertFalse(i["should_mention"])

    def test_10_user_clarifies_they_are_fine(self):
        fusion, first = scenario("neutral", "sad")
        asked = reply("I'm fine", "english", fusion, first)
        self.assertEqual(asked["strategy"], "gently_clarify")
        history = [{"emotion": fusion["final_emotion"], "response": asked["response"],
                    "text": "I'm fine", "strategy": asked["strategy"]}]
        # Voice still sounds low on the answer, but ECHON must not challenge again.
        fusion2, second = scenario("neutral", "sad", history=history)
        self.assertFalse(second["should_mention"])
        self.assertEqual(second["suppressed_reason"], "recently_clarified")
        self.assertEqual(second["response_strategy"], "acknowledge_clarification")
        answer = reply("Honestly I'm fine, just tired.", "english", fusion2, second, history)
        self.assertIn("take your word", answer["response"])
        self.assertNotIn("voice", answer["response"].lower())

    def test_11_user_asks_for_practical_advice_after_disagreement(self):
        fusion, i = scenario("sad", "happy")
        self.assertTrue(i["should_mention"])
        plan = reply("My project was rejected. What should I do now?", "english", fusion, i)
        self.assertEqual(plan["strategy"], "advice")
        self.assertIn("next steps", plan["response"])

    def test_disagreement_reply_follows_language(self):
        fusion, i = scenario("happy", "sad")
        urdu = reply("میں بہت خوش ہوں", "urdu", fusion, i)["response"]
        mixed = reply("I'm so happy یار، سب اچھا ہے", "code_switched", fusion, i)["response"]
        self.assertGreater(script_profile(urdu)["urdu"], 0)
        self.assertEqual(script_profile(urdu)["latin"], 0)
        self.assertGreater(script_profile(mixed)["urdu"], 0)
        self.assertGreater(script_profile(mixed)["latin"], 0)
        self.assertIn("wrong", mixed)

    def test_thresholds_are_configurable(self):
        audio = dist("sad", 0.3)
        fusion = fuse_predictions(audio, dist("happy"))
        i = interpret_disagreement(fusion, audio, "happy", 2.0, CLEAN,
                                   config={"min_audio_confidence": 0.25})
        self.assertTrue(i["should_mention"])


if __name__ == "__main__":
    unittest.main()
