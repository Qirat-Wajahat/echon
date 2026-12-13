"""Advice-request phrases and the curated advice library (ml/advice_library.py)."""

import re
import unittest

from ml.advice_library import ADVICE, LANGUAGE_FIELD, is_advice_request, match_advice
from ml.dialogue import detect_dialogue_act
from ml.responses import detect_response_intent, generate_response_plan

URDU_CHARS = re.compile(r"[؀-ۿ]")


def reply(text, emotion="neutral", language="english", history=None):
    dialogue = detect_dialogue_act(text, history or [])
    return generate_response_plan(text, emotion, language, history=history or [], dialogue=dialogue)


def turn(text, emotion="neutral", strategy="reflect_explore", response=""):
    return {"text": text, "emotion": emotion, "strategy": strategy, "response": response}


class AdviceRequestLexiconTests(unittest.TestCase):
    REQUESTS = [
        "میری نیند پوری نہیں ہوتی، مجھے کیا کرنا چاہیے؟",
        "اچھا یہ بتائیں کہ کون سی کتاب پڑھوں؟",
        "کیا آپ بتا سکتے ہیں کہ CV میں کیا لکھوں؟",
        "mujhe interview ke liye tips chahiye",
        "kaun si kitab parhun?",
        "how to prepare for a viva?",
        "any tips for my first job?",
        "can you suggest some books?",
    ]
    NOT_REQUESTS = [
        "how to say this, I just feel empty",
        "I have no tips for you lol",
        "I read a great book yesterday",
        "mera interview acha gaya!",
        "bata do ke tum kaun ho",
    ]

    def test_requests_are_recognised(self):
        for text in self.REQUESTS:
            self.assertTrue(is_advice_request(text), text)

    def test_ordinary_messages_are_not(self):
        for text in self.NOT_REQUESTS:
            self.assertFalse(is_advice_request(text), text)

    def test_dialogue_act_and_reply_intent_agree(self):
        for text in self.REQUESTS:
            self.assertEqual(detect_dialogue_act(text, [])["act"], "advice_request", text)
            self.assertEqual(detect_response_intent(text), "advice", text)


class LibraryMatchingTests(unittest.TestCase):
    def test_specific_entries_win(self):
        self.assertEqual(match_advice("How do I make my sleep schedule better?"), "sleep")
        self.assertEqual(match_advice("what if they ask about salary in the interview?"), "salary")

    def test_followup_uses_earlier_messages(self):
        earlier = ["I have two assignments due on Friday and I haven't started either."]
        self.assertEqual(match_advice("Which one should I start with?", earlier), "deadlines")

    def test_no_match_without_a_known_situation(self):
        self.assertIsNone(match_advice("My project was rejected. What should I do now?"))

    def test_every_entry_has_text_in_every_reply_language(self):
        for entry in ADVICE:
            for language, field in LANGUAGE_FIELD.items():
                self.assertTrue(entry[field], (entry["key"], language))
            for text in entry["english"] + entry["roman"]:
                self.assertIsNone(URDU_CHARS.search(text), entry["key"])
            for text in entry["urdu_script"]:
                self.assertTrue(URDU_CHARS.search(text), entry["key"])


class LibraryReplyTests(unittest.TestCase):
    def test_urdu_advice_request_gets_urdu_advice(self):
        plan = reply("میری نیند پوری نہیں ہوتی، مجھے کیا کرنا چاہیے؟", language="urdu")
        self.assertEqual(plan["strategy"], "advice")
        self.assertIn("نیند", plan["response"])

    def test_followup_advice_uses_the_thread(self):
        history = [turn("no that's not it, my supervisor just never replies to my emails", "sad")]
        plan = reply("what should I do?", history=history)
        self.assertIn("follow-up", plan["response"])

    def test_salary_question_inside_interview_thread(self):
        first = reply("mujhe interview ke liye tips chahiye", language="roman_urdu")
        history = [turn("mujhe interview ke liye tips chahiye", strategy=first["strategy"], response=first["response"])]
        plan = reply("aur agar woh salary ka poochen to?", language="roman_urdu", history=history)
        self.assertEqual(plan["strategy"], "advice")
        self.assertIn("salary", plan["response"])

    def test_negative_emotion_is_reflected_before_advice(self):
        plan = reply("mera presentation kal hai aur mujhe bohat ghabrahat ho rahi hai, kya karun?",
                     emotion="fearful", language="roman_urdu")
        self.assertIn("Presentation ki ghabrahat", plan["response"])
        self.assertFalse(plan["response"].startswith("Presentation"))

    def test_first_person_question_about_a_known_situation_is_advice(self):
        # FIRST_PERSON once held backspace characters instead of \b and never
        # matched English or Roman Urdu; this pins the fix.
        from ml.responses import FIRST_PERSON
        self.assertTrue(FIRST_PERSON.search("what if they ask about my salary"))
        self.assertTrue(FIRST_PERSON.search("agar woh salary ka poochen"))
        plan = reply("what if they ask about my salary?")
        self.assertEqual(plan["strategy"], "advice")

    def test_technical_howto_is_not_given_life_advice(self):
        plan = reply("mujhe python mein list sort karni hai, kaise karun?", language="roman_urdu")
        self.assertEqual(plan["strategy"], "answer_question")

    def test_same_advice_is_not_repeated(self):
        first = reply("How do I sleep better?")
        history = [turn("How do I sleep better?", strategy="advice", response=first["response"])]
        second = reply("any other tips for sleeping better?", history=history)
        self.assertNotEqual(first["response"], second["response"])

    def test_crisis_still_wins(self):
        plan = reply("I can't sleep and I want to kill myself, what should I do?", emotion="sad")
        self.assertEqual(plan["strategy"], "crisis")


if __name__ == "__main__":
    unittest.main()
