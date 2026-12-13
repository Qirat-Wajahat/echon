"""Emotion evidence check (plan step 6): word valence, emotion_support, and
how the reply planner uses it. The model's own reading is never changed."""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ml", "scripts"))

from emotion_labels import majority  # noqa: E402
from ml.dialogue import detect_dialogue_act, word_valence  # noqa: E402
from ml.responses import generate_response_plan, planned_emotion  # noqa: E402
from ml.text_emotion import analyze_text, emotion_support  # noqa: E402

SILENT = {"positive": False, "negative": False}
NEGATIVE = {"positive": False, "negative": True}
POSITIVE = {"positive": True, "negative": False}


def reply(text, emotion, support, language="english", history=None):
    dialogue = detect_dialogue_act(text, history or [])
    return generate_response_plan(text, emotion, language, history=history or [], dialogue=dialogue,
                                  emotion_support=support)


class WordValenceTests(unittest.TestCase):
    def test_feeling_words_and_events(self):
        self.assertTrue(word_valence("I failed my driving test today")["negative"])
        self.assertTrue(word_valence("aaj mood bohat off hai")["negative"])
        self.assertTrue(word_valence("آج گھر میں بہت لڑائی ہوئی")["negative"])
        self.assertTrue(word_valence("I'm not doing well")["negative"])
        self.assertTrue(word_valence("My sister is getting married next month!")["positive"])
        self.assertTrue(word_valence("aaj main bohat khush hoon")["positive"])

    def test_plain_statements_are_silent(self):
        for text in ("aaj office mein bohat kaam tha", "work has been crazy this week", "میرا laptop بہت slow ہو گیا ہے"):
            self.assertEqual(word_valence(text), SILENT, text)


class EmotionSupportRuleTests(unittest.TestCase):
    def test_evaluative_label_alone_is_unconfirmed(self):
        self.assertEqual(emotion_support("happy", {"admiration"}, SILENT), "unconfirmed")
        self.assertEqual(emotion_support("sad", {"disappointment"}, SILENT), "unconfirmed")
        self.assertEqual(emotion_support("angry", {"disapproval", "annoyance"}, SILENT), "unconfirmed")

    def test_words_or_felt_labels_confirm(self):
        self.assertEqual(emotion_support("sad", {"disappointment"}, NEGATIVE), "words")
        self.assertEqual(emotion_support("sad", {"disappointment", "sadness"}, SILENT), "labels")
        self.assertEqual(emotion_support("happy", {"joy"}, SILENT), "labels")
        self.assertEqual(emotion_support("fearful", {"fear"}, SILENT), "labels")

    def test_words_pointing_the_other_way_contradict(self):
        self.assertEqual(emotion_support("happy", {"pride"}, NEGATIVE), "contradicted")
        self.assertEqual(emotion_support("sad", set(), POSITIVE), "contradicted")
        # A felt label still wins over opposite words ("I passed but I cried").
        self.assertEqual(emotion_support("sad", {"sadness"}, POSITIVE), "labels")

    def test_neutral_is_not_checked(self):
        self.assertEqual(emotion_support("neutral", set(), SILENT), "not_applicable")


class ModelReadingTests(unittest.TestCase):
    """The misreadings found in the assessment; the model output is unchanged."""

    def check(self, text, top, support):
        result = analyze_text(text, dialogue=detect_dialogue_act(text))
        self.assertEqual((result["top_emotion"], result["emotion_support"]), (top, support), text)

    def test_known_misreadings_are_flagged(self):
        self.check("aaj office mein bohat kaam tha", "happy", "unconfirmed")
        self.check("I'm good, just bored", "sad", "unconfirmed")
        self.check("I'm so done with this", "happy", "contradicted")

    def test_backed_readings_are_kept(self):
        self.check("I failed my driving test today", "sad", "words")
        self.check("yaar mujhe results ki bohat tension hai", "sad", "words")


class PlannerTests(unittest.TestCase):
    def test_planned_emotion(self):
        self.assertEqual(planned_emotion("happy", "unconfirmed"), "neutral")
        self.assertEqual(planned_emotion("sad", "unconfirmed"), "sad")
        self.assertEqual(planned_emotion("happy", "contradicted"), "neutral")
        self.assertEqual(planned_emotion("sad", "words"), "sad")
        self.assertEqual(planned_emotion("happy", None), "happy")

    def test_unconfirmed_positive_is_not_celebrated(self):
        plan = reply("aaj office mein bohat kaam tha", "happy", "unconfirmed", "roman_urdu")
        self.assertNotIn("kamyabi", plan["response"])
        self.assertEqual(plan["reply_emotion"], "neutral")

    def test_unconfirmed_negative_is_reflected_gently(self):
        plan = reply("I can't focus on studying at all", "angry", "unconfirmed")
        self.assertEqual(plan["strategy"], "reflect_explore")
        self.assertNotIn("frustrating", plan["response"])
        self.assertEqual(plan["reply_emotion"], "angry")

    def test_contradicted_positive_follows_the_words(self):
        plan = reply("I'm so done with this", "happy", "contradicted")
        self.assertNotIn("lovely", plan["response"])
        self.assertIn("easy", plan["response"])

    def test_no_mood_shift_line_on_unconfirmed_reading(self):
        history = [{"text": "had lunch with friends", "emotion": "happy", "strategy": "reflect_explore",
                    "response": "That sounds really lovely."}]
        plan = reply("I'm good, just bored", "sad", "unconfirmed", history=history)
        self.assertNotEqual(plan["strategy"], "dropped")

    def test_confirmed_reading_is_unchanged(self):
        confirmed = reply("I failed my driving test today", "sad", "words")
        unchecked = reply("I failed my driving test today", "sad", None)
        self.assertEqual(confirmed["response"], unchecked["response"])

    def test_crisis_ignores_the_gate(self):
        plan = reply("I want to kill myself", "happy", "contradicted")
        self.assertEqual(plan["strategy"], "crisis")


class LabelSheetTests(unittest.TestCase):
    def test_majority_label(self):
        self.assertEqual(majority([{"label": "sad"}, {"label": "sad"}, {"label": "angry"}]), "sad")
        self.assertEqual(majority([{"label": "sad"}, {"label": "angry"}]), "unclear")
        self.assertIsNone(majority([]))


if __name__ == "__main__":
    unittest.main()
