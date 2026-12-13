"""Repetition control (plan step 5): least-recently-used wording over the
whole history the backend keeps, and negative threads that survive a few
neutral "yeah"/"ok" turns."""

import re
import unittest

from ml.dialogue import detect_dialogue_act
from ml.dialogue_state import thread_is_negative
from ml.responses import PHRASES, _said_at, generate_response_plan

SENTENCE_END = re.compile(r"(?<=[.!?۔؟])\s+")
BACKEND_RESPONSE_CHARS = 500  # backend/main.py MAX_HISTORY_RESPONSE_CHARS
BACKEND_HISTORY_TURNS = 10    # backend/main.py MAX_HISTORY_TURNS


def talk(turns, language):
    """Run (text, emotion) turns through the planner with history kept the
    way backend/main.py keeps it; returns the replies."""
    history, replies = [], []
    for text, emotion in turns:
        window = [dict(turn, response=turn["response"][:BACKEND_RESPONSE_CHARS])
                  for turn in history[-BACKEND_HISTORY_TURNS:]]
        dialogue = detect_dialogue_act(text, window)
        plan = generate_response_plan(text, emotion, language, history=window, dialogue=dialogue)
        replies.append(plan["response"])
        history.append({"text": text, "emotion": emotion, "response": plan["response"], "strategy": plan["strategy"]})
    return replies, history


def repeated_sentences(replies):
    seen, repeats = set(), []
    for reply in replies:
        parts = [part for part in SENTENCE_END.split(reply) if part.strip()]
        repeats += [part for part in parts if part in seen]
        seen |= set(parts)
    return repeats


SAD_ENGLISH = [("I failed my statistics exam", "sad"), ("I studied so hard for it", "neutral"),
               ("I feel so stupid", "sad"), ("everyone else in my class passed", "neutral"),
               ("yeah", "neutral"), ("my parents don't know yet", "neutral"),
               ("I'm scared to tell them", "fearful"), ("ok", "neutral"),
               ("I just feel really low", "sad"), ("still feel bad", "sad")]
SAD_ROMAN = [("yaar mujhe bohat tension ho rahi hai", "fearful"), ("kal result aana hai", "neutral"),
             ("agar marks kam aaye to", "fearful"), ("abbu bohat naraz honge", "sad"), ("haan", "neutral"),
             ("bas dar lag raha hai", "fearful"), ("acha", "neutral"), ("pata nahi kya hoga", "fearful"),
             ("mujhe bohat bura lag raha hai", "sad"), ("abhi bhi tension hai", "fearful")]
SAD_URDU = [("آج گھر میں بہت لڑائی ہوئی", "sad"), ("امی اور ابو بہت غصے میں تھے", "neutral"),
            ("مجھے بہت دکھ ہوا", "sad"), ("میں اپنے کمرے میں بیٹھا رہا", "neutral"), ("جی", "neutral"),
            ("یہ اکثر ہوتا ہے", "neutral"), ("میں بہت اداس ہوں", "sad"), ("ٹھیک ہے", "neutral"),
            ("بس دل بہت اداس ہے", "sad"), ("اب بھی اداس ہوں", "sad")]


class LongConversationTests(unittest.TestCase):
    def test_no_sentence_repeats_in_ten_turns(self):
        for turns, language in ((SAD_ENGLISH, "english"), (SAD_ROMAN, "roman_urdu"), (SAD_URDU, "urdu")):
            replies, _ = talk(turns, language)
            self.assertEqual(repeated_sentences(replies), [], language)

    def test_acknowledgments_do_not_repeat(self):
        turns = [("I had a rough day", "sad")] + [(word, "neutral") for word in ("ok", "yeah", "hmm", "ok", "yeah")]
        replies, _ = talk(turns, "english")
        self.assertEqual(len(set(replies[1:])), len(replies[1:]))

    def test_no_mood_shift_line_inside_a_sad_thread(self):
        _, history = talk(SAD_ENGLISH, "english")
        self.assertNotIn("dropped", [turn["strategy"] for turn in history])

    def test_mood_shift_still_noticed_in_a_calm_conversation(self):
        turns = [("I went to the market today", "neutral"), ("bought some fruit", "neutral"),
                 ("now I'm really worried about tomorrow", "fearful")]
        _, history = talk(turns, "english")
        self.assertEqual(history[-1]["strategy"], "dropped")


class SelectionTests(unittest.TestCase):
    def test_least_recently_used_wording_is_chosen(self):
        options = PHRASES["english"]["acknowledge"]
        history = [{"text": "ok", "emotion": "neutral", "strategy": "acknowledge", "response": option}
                   for option in options]  # oldest first: options[0] was used longest ago
        plan = generate_response_plan("ok", "neutral", "english", history=history,
                                      dialogue=detect_dialogue_act("ok", history))
        self.assertEqual(plan["response"], options[0])

    def test_phrase_counts_as_said_even_when_reply_was_cut(self):
        # A long advice paragraph after a short reflection runs past the 500
        # characters the backend keeps; its opening is still recognised.
        advice = "Let's work out a plan for this step by step. " * 15
        stored = ("That sounds worrying. " + advice)[:BACKEND_RESPONSE_CHARS]
        self.assertNotIn(advice, stored)
        self.assertEqual(_said_at(advice, ["Hello.", stored]), 1)

    def test_every_language_has_at_least_four_reflect_and_ask_wordings(self):
        for language in PHRASES:
            for part in ("reflect", "ask"):
                for emotion, options in PHRASES[language][part].items():
                    self.assertGreaterEqual(len(options), 4, (language, part, emotion))
                    self.assertEqual(len(options), len(set(options)), (language, part, emotion))


class ThreadTests(unittest.TestCase):
    def test_thread_survives_acknowledgments(self):
        history = [{"emotion": "sad"}, {"emotion": "neutral"}, {"emotion": "neutral"}, {"emotion": "neutral"}]
        self.assertTrue(thread_is_negative(history))

    def test_thread_ends_after_happy_turn_or_long_calm(self):
        self.assertFalse(thread_is_negative([{"emotion": "sad"}, {"emotion": "happy"}, {"emotion": "neutral"}]))
        self.assertFalse(thread_is_negative([{"emotion": "sad"}] + [{"emotion": "neutral"}] * 5))


if __name__ == "__main__":
    unittest.main()
