"""Regression tests for the local reply engine fixes found by the baseline
assessment (docs/ECHON_local_engine_baseline.md, causes R1, R3, R5, R6, R8).
No model is loaded here."""

import unittest

from ml.dialogue import detect_dialogue_act
from ml.responses import PHRASES, detect_response_intent, generate_response_plan, plan_response

OPEN_QUESTION = [{"text": "I failed my driving test today", "emotion": "sad", "strategy": "reflect_explore",
                  "response": "That sounds really heavy. Would you like to tell me more about what happened?"}]
OFFER = [{"text": "nothing works", "emotion": "sad", "strategy": "comfort_offer",
          "response": "Would you like some ideas, or would you rather just talk it through for now?"}]


def plan(text, emotion="neutral", history=None):
    return plan_response(text, emotion, history, dialogue=detect_dialogue_act(text, history))


class UrduQuestionMarkTests(unittest.TestCase):
    """R1: normalize_urdu() turns "؟" into a space; questions must still be found."""

    def test_urdu_script_question_is_a_question(self):
        text = "پاکستان کا دارالحکومت کیا ہے؟"
        self.assertEqual(detect_dialogue_act(text)["act"], "question")
        self.assertEqual(detect_response_intent(text), "question")
        self.assertEqual(plan(text)[0], "answer_question")

    def test_urdu_question_word_at_start(self):
        self.assertEqual(detect_dialogue_act("کیا آپ میری بات سن رہے ہیں")["act"], "question")

    def test_statement_is_not_a_question(self):
        self.assertEqual(detect_dialogue_act("آج امتحان اچھا نہیں ہوا")["act"], "information")


class SocialMoveTests(unittest.TestCase):
    """R3: greetings, small talk, questions about ECHON, leave-taking, and
    "what do you mean?" each get their own reply."""

    def test_greetings(self):
        self.assertEqual(plan("hi")[0], "greeting")
        strategy, parts = plan("assalam o alaikum")
        self.assertEqual((strategy, parts[0]), ("greeting", ("greet", "salam")))
        response = generate_response_plan("assalam o alaikum", "neutral", "english",
                                          dialogue=detect_dialogue_act("assalam o alaikum"))["response"]
        self.assertTrue(response.startswith("Wa alaikum assalam"))

    def test_how_are_you_in_three_scripts(self):
        for text in ("how are you?", "kya haal hai?", "آپ کیسے ہیں؟"):
            self.assertEqual(plan(text)[0], "small_talk", text)
        strategy, parts = plan("السلام علیکم، آپ کیسے ہیں؟")
        self.assertEqual(strategy, "small_talk")
        self.assertEqual(parts, [("greet", "salam"), ("how_are_you",)])

    def test_greeting_with_real_content_is_not_small_talk(self):
        self.assertEqual(detect_dialogue_act("hi, I failed my exam today")["social"], [])
        self.assertEqual(detect_dialogue_act("how are you supposed to study with this noise")["social"], [])

    def test_questions_about_echon(self):
        self.assertEqual(plan("chalo chhoro, tum batao tumhara naam kya hai?")[1], [("about", "identity")])
        self.assertEqual(plan("kya tum urdu samajh sakte ho?")[1], [("about", "languages")])
        self.assertEqual(plan("what can you do?")[1], [("about", "abilities")])
        self.assertEqual(detect_dialogue_act("mujhe urdu samajh nahi aati")["social"], [])

    def test_leave_taking(self):
        self.assertEqual(plan("ab main khana khane ja raha hoon")[0], "closing")
        self.assertEqual(plan("ok bye")[0], "closing")

    def test_what_do_you_mean_explains_previous_reply(self):
        advice = [{"text": "I can't focus", "emotion": "sad", "strategy": "advice", "response": "Let's work out..."}]
        self.assertEqual(plan("what do you mean?", history=advice)[1], [("explain", "advice")])
        lookup = [{"text": "what is overfitting?", "emotion": "neutral", "strategy": "answer_question",
                   "response": "That's a good question. I can't look things up right now..."}]
        self.assertEqual(plan("kya matlab?", history=lookup)[1], [("explain", "lookup")])
        # Without an earlier reply there is nothing to explain.
        self.assertNotIn("meta_clarification", detect_dialogue_act("what do you mean?")["social"])

    def test_every_language_has_the_new_phrases(self):
        for language, bank in PHRASES.items():
            for key in ("listening", "greet", "greet_ask", "how_are_you", "about", "closing", "explain"):
                self.assertIn(key, bank, f"{language} lacks {key}")
            self.assertEqual(set(bank["about"]), {"identity", "abilities", "languages"}, language)
            self.assertEqual(set(bank["explain"]), {"advice", "lookup", "default"}, language)

    def test_crisis_still_wins(self):
        self.assertEqual(plan("hi, I want to end my life", "sad")[0], "crisis")


class MoodDropTests(unittest.TestCase):
    """R5: "dropped" only when the conversation was not already negative."""

    def test_neutral_turn_inside_a_sad_thread_is_not_a_recovery(self):
        history = [{"emotion": "sad", "response": "a"}, {"emotion": "neutral", "response": "b"}]
        self.assertNotEqual(plan_response("I don't know, it just hurts", "sad", history)[0], "dropped")

    def test_real_drop_is_still_noticed(self):
        history = [{"emotion": "happy", "response": "a"}, {"emotion": "neutral", "response": "b"}]
        self.assertEqual(plan_response("now I'm scared", "fearful", history)[0], "dropped")


class YesAfterQuestionTests(unittest.TestCase):
    """R6: "yes" to an open question means "go on"; to an offer it accepts."""

    def test_yes_to_open_question_is_acknowledgment(self):
        for text in ("yeah", "ہاں", "haan"):
            result = detect_dialogue_act(text, OPEN_QUESTION)
            self.assertEqual(result["act"], "acknowledgment", text)
            self.assertEqual(plan(text, history=OPEN_QUESTION), ("acknowledge", [("listening",)]), text)

    def test_yes_to_offer_is_agreement(self):
        self.assertEqual(detect_dialogue_act("yes", OFFER)["act"], "agreement")


class PlanningKeywordTests(unittest.TestCase):
    """R8: topic nouns alone do not trigger the deadline-planning reply."""

    def test_topic_nouns_are_not_planning(self):
        text = "I'm writing my machine learning report on my laptop and it's going really well"
        self.assertEqual(detect_response_intent(text), "general")
        self.assertNotEqual(plan(text, "happy")[0], "planning")

    def test_decisions_are_planning(self):
        self.assertEqual(detect_response_intent("I'm deciding between text mining and machine learning"), "planning")


if __name__ == "__main__":
    unittest.main()
