"""Conversation-state tracker (ml/dialogue_state.py) and the replies that use it."""

import unittest

from ml.dialogue import detect_dialogue_act
from ml.dialogue_state import extract_topic, track_state
from ml.responses import PHRASES, generate_response_plan


def reply(text, emotion, language, history=None):
    dialogue = detect_dialogue_act(text, history or [])
    return generate_response_plan(text, emotion, language, history=history or [], dialogue=dialogue)


def turn(text, emotion="neutral", strategy="reflect_explore", response=""):
    return {"text": text, "emotion": emotion, "strategy": strategy, "response": response}


class TopicExtractionTests(unittest.TestCase):
    def test_english_possessive_is_turned_to_echons_view(self):
        self.assertEqual(extract_topic("My parents always compare me with my cousin")["en"], "your parents")
        self.assertEqual(extract_topic("I have two assignments due on Friday")["en"], "the two assignments")

    def test_english_lookup_subject(self):
        self.assertEqual(extract_topic("What is overfitting?")["en"], "overfitting")
        self.assertEqual(extract_topic("What about dropout?")["en_kind"], "lookup")

    def test_roman_and_urdu_use_oblique_possessive(self):
        self.assertEqual(extract_topic("mera presentation kal hai")["roman"], "aap ke presentation")
        self.assertEqual(extract_topic("میری نیند پوری نہیں ہوتی")["urdu"], "آپ کی نیند")

    def test_no_topic_in_plain_feelings(self):
        self.assertEqual(extract_topic("I'm so done with this"), {})


class StateTrackingTests(unittest.TestCase):
    def test_short_followup_inherits_topic(self):
        history = [turn("no, my supervisor just never replies to my emails", "sad")]
        state = track_state("what should I do?", history)
        self.assertEqual(state["topic"]["en"], "your supervisor")
        self.assertTrue(state["topic_inherited"])
        self.assertTrue(state["thread_negative"])

    def test_long_message_does_not_inherit(self):
        history = [turn("my supervisor never replies")]
        state = track_state("I went for a long walk this evening and it was honestly quite nice", history)
        self.assertFalse(state["topic_inherited"])

    def test_followup_of_unanswered_lookup(self):
        history = [turn("What is overfitting?", strategy="answer_question")]
        self.assertTrue(track_state("How can I avoid it?", history)["followup_of_lookup"])

    def test_still_and_contrast_need_history(self):
        self.assertFalse(track_state("still sad", [])["still"])
        self.assertTrue(track_state("still sad", [turn("x", "sad")])["still"])
        self.assertTrue(track_state("but manager thora strict tha", [turn("x")])["contrast"])

    def test_own_plan(self):
        self.assertEqual(track_state("ok I'll start with the database one", [turn("x")])["own_plan"], "decided")
        self.assertEqual(track_state("maybe I should talk to them", [turn("x")])["own_plan"], "tentative")


class ContextReplyTests(unittest.TestCase):
    def test_advice_followup_names_the_topic(self):
        # A situation without a curated advice entry: the general advice names it.
        history = [turn("no that's not it, my roommate keeps eating my food", "sad")]
        plan = reply("what should I do?", "neutral", "english", history)
        self.assertEqual(plan["strategy"], "advice")
        self.assertIn("your roommate", plan["response"])
        self.assertIn("next steps", plan["response"])

    def test_pronoun_followup_to_lookup_keeps_subject_without_repeating(self):
        first = reply("What is overfitting?", "neutral", "english")
        history = [turn("What is overfitting?", strategy=first["strategy"], response=first["response"])]
        second = reply("How can I avoid it?", "neutral", "english", history)
        self.assertEqual(second["strategy"], "answer_question")
        self.assertIn("overfitting", second["response"])
        self.assertNotEqual(first["response"], second["response"])

    def test_urdu_followup_uses_urdu_topic(self):
        history = [turn("میرا scooter بہت شور کرتا ہے", "sad")]
        plan = reply("اس کو ٹھیک کیسے کروں؟", "neutral", "code_switched", history)
        self.assertIn("آپ کے scooter", plan["response"])

    def test_topic_in_other_script_falls_back_to_plain_phrase(self):
        history = [turn("my supervisor never replies", "sad")]
        plan = reply("kya karun?", "neutral", "roman_urdu", history)
        self.assertNotIn("{topic}", plan["response"])
        self.assertNotIn("supervisor", plan["response"])

    def test_still_sad_is_not_a_fresh_start(self):
        history = [turn("I feel really low today", "sad")]
        plan = reply("still sad", "sad", "english", history)
        self.assertEqual(plan["strategy"], "thread_continue")
        self.assertIn("still", plan["response"])

    def test_new_detail_in_sad_thread_continues_it(self):
        history = [turn("I feel like nobody listens to me at home", "sad")]
        plan = reply("My parents always compare me with my cousin", "neutral", "english", history)
        self.assertEqual(plan["strategy"], "thread_continue")

    def test_users_own_plan_is_supported(self):
        history = [turn("Which one should I start with?", strategy="advice")]
        plan = reply("ok I'll start with the database one", "neutral", "english", history)
        self.assertEqual(plan["strategy"], "support_plan")

    def test_own_plan_does_not_override_distress(self):
        history = [turn("x", "sad")]
        plan = reply("I'll try but I feel hopeless", "sad", "english", history)
        self.assertNotEqual(plan["strategy"], "support_plan")

    def test_clarification_follows_the_correction(self):
        history = [turn("everything is going badly", "sad")]
        plan = reply("I mean the project, not life", "neutral", "english", history)
        self.assertEqual(plan["strategy"], "acknowledge_clarification")
        self.assertIn("the project", plan["response"])

    def test_crisis_still_wins(self):
        history = [turn("my supervisor never replies", "sad")]
        plan = reply("I want to kill myself", "sad", "english", history)
        self.assertEqual(plan["strategy"], "crisis")

    def test_every_topic_phrase_has_a_topic_slot(self):
        for language in PHRASES:
            for key in ("advice_topic", "answer_topic"):
                for option in PHRASES[language][key]:
                    self.assertIn("{topic}", option, (language, key))
            for option in PHRASES[language]["clarified"]["topic"]:
                self.assertIn("{topic}", option, language)


if __name__ == "__main__":
    unittest.main()
