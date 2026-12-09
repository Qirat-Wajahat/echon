import unittest

from ml.responses import (
    PHRASES,
    detect_crisis,
    detect_response_intent,
    detect_topic,
    generate_response_plan,
    plan_response,
)


def turn(emotion, response=""):
    return {"emotion": emotion, "response": response}


class ResponsePlanningTests(unittest.TestCase):
    def test_first_negative_turn_reflects_then_explores(self):
        strategy, parts = plan_response("I lost my keys today", "sad")
        self.assertEqual(strategy, "reflect_explore")
        self.assertEqual(parts, [("reflect", "sad"), ("ask", "sad")])

    def test_low_confidence_voice_does_not_steer_the_reply(self):
        # The voice made the fused emotion "sad", but the voice reading was not
        # reliable, so the reply follows the words ("I am fine" -> neutral).
        interpretation = {"text_emotion": "neutral", "reliability_reasons": ["low_audio_confidence"],
                          "response_strategy": "normal", "should_mention": False}
        strategy, parts = plan_response("I am fine", "sad", interpretation=interpretation)
        self.assertEqual(strategy, "reflect_explore")
        self.assertEqual(parts[0], ("reflect", "neutral"))

    def test_scenario_b_happy_acknowledged_without_template_question_only(self):
        plan = generate_response_plan("I got the scholarship", "happy", "english")
        self.assertEqual(plan["strategy"], "reflect_explore")
        self.assertTrue(plan["response"].startswith("That's a real achievement."))

    def test_roman_urdu_input_gets_a_roman_urdu_reply(self):
        plan = generate_response_plan("Mujhe bohat ghussa aa raha hai", "angry", "roman_urdu")
        self.assertNotEqual(plan["strategy"], "unsupported_language")
        self.assertRegex(plan["response"], r"[A-Za-z]")
        self.assertNotRegex(plan["response"], r"[؀-ۿऀ-ॿ]")

    def test_unsupported_reply_names_the_supported_languages(self):
        plan = generate_response_plan("मुझे बहुत गुस्सा आ रहा है", "angry", "unsupported")
        self.assertEqual(plan["strategy"], "unsupported_language")
        self.assertIn("English letters", plan["response"])
        self.assertNotIn("Hindi", plan["response"])

    def test_scenario_d_urdu_reply_is_urdu_script(self):
        plan = generate_response_plan("مجھے بہت دکھ ہے", "sad", "urdu")
        self.assertNotRegex(plan["response"], r"[A-Za-z]")

    def test_close_opposite_emotions_are_uncertain(self):
        strategy, _ = plan_response(
            "hmm okay", "happy", fused_emotions={"happy": 0.34, "sad": 0.31, "neutral": 0.2})
        self.assertEqual(strategy, "respond_cautiously")

    def test_devanagari_input_is_rejected_with_supported_language_prompt(self):
        plan = generate_response_plan("मुझे बहुत गुस्सा आ रहा है", "angry", "unsupported")
        self.assertEqual(plan["strategy"], "unsupported_language")
        self.assertNotRegex(plan["response"], r"[ऀ-ॿ]")

    def test_third_negative_turn_offers_rather_than_imposes_action(self):
        plan = generate_response_plan(
            "still feeling low", "sad", "english", history=[turn("sad"), turn("angry")])
        self.assertEqual(plan["strategy"], "comfort_offer")
        self.assertIn("?", plan["response"])

    def test_mood_shift_is_noticed(self):
        self.assertEqual(plan_response("great news", "happy", [turn("sad")])[0], "lifted")
        self.assertEqual(plan_response("now I'm scared", "fearful", [turn("neutral")])[0], "dropped")

    def test_recent_phrases_are_not_repeated(self):
        first = generate_response_plan("I went to class", "neutral", "english")["response"]
        second = generate_response_plan(
            "I went to class", "neutral", "english", history=[turn("neutral", first)])["response"]
        self.assertNotEqual(first, second)

    def test_recent_topic_line_is_replaced_by_reflection(self):
        first = generate_response_plan("I passed my exam", "happy", "english")["response"]
        second = generate_response_plan(
            "We also won the class quiz", "happy", "english", history=[turn("happy", first)])["response"]
        self.assertNotIn("That's a real achievement.", second)

    def test_crisis_language_overrides_everything(self):
        for text in ("I want to end my life", "mujhe ab jeena nahi chahti", "میں خودکشی کے بارے میں سوچ رہا ہوں"):
            self.assertTrue(detect_crisis(text), text)
            self.assertEqual(plan_response(text, "happy")[0], "crisis")
        self.assertFalse(detect_crisis("this exam is killing me"))

    def test_planning_needs_whole_words_and_non_negative_mood(self):
        self.assertEqual(detect_response_intent("میری اولاد بہت اچھی ہے"), "general")
        self.assertEqual(detect_response_intent("I opened the html file"), "general")
        self.assertEqual(plan_response("I am planning my week but feel awful", "sad")[0], "reflect_explore")

    def test_advice_request_explores_options_first(self):
        self.assertEqual(detect_response_intent("Samajh nahi aa raha kya karun"), "advice")
        self.assertEqual(plan_response("What should I do about my boss", "angry")[0], "advice")

    def test_topic_detection_across_scripts(self):
        self.assertEqual(detect_topic("Kal mera imtihan hai"), "study")
        self.assertEqual(detect_topic("امی کی طبیعت خراب ہے"), "health")
        self.assertIsNone(detect_topic("It is raining"))

    def test_every_language_has_every_phrase_slot(self):
        def keys(node, prefix=()):
            if isinstance(node, dict):
                return {k for key, child in node.items() for k in keys(child, prefix + (key,))}
            return {prefix}
        expected = keys(PHRASES["english"])
        for language in PHRASES:
            self.assertEqual(keys(PHRASES[language]), expected, language)


if __name__ == "__main__":
    unittest.main()
