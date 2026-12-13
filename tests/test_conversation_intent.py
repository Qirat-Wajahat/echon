"""Regression tests for conversational intent, corrections, negation and the
planner replies chosen from them (ml/conversation_intent.py, ml/dialogue.py,
ml/responses.py, ml/dialogue_state.py).

The conversation in ConversationRegressionTests is the one reported from the
deployed app, where ECHON invented a family problem, ignored a correction and
answered "can we just chat" with "That sounds like part of what's been
weighing on you"."""

import unittest

from ml.conversation_intent import detect_intent, earlier_corrections, is_correction_text
from ml.dialogue import detect_dialogue_act, physical_states
from ml.dialogue_state import thread_is_negative
from ml.responses import generate_response_plan, planned_emotion

STOCK_LINES = ("weighing on you", "Things with family", "affect us very deeply", "You sound a bit lighter")


def turn(text, emotion="neutral", response="Okay.", strategy=None):
    return {"text": text, "emotion": emotion, "response": response, "strategy": strategy}


def intent_of(text, history=None):
    return detect_dialogue_act(text, history or [])["intent"]


def reply(text, emotion="neutral", language="english", history=None, support=None):
    history = history or []
    dialogue = detect_dialogue_act(text, history)
    return generate_response_plan(text, emotion, language, history=history, dialogue=dialogue,
                                  emotion_support=support)


class IntentTests(unittest.TestCase):
    def test_intents_of_typical_messages(self):
        cases = {
            "My parents went out and I'm hungry": "physical_need",
            "Can you just chat with me?": "companionship",
            "mujhe bohat boriyat ho rahi hai": "boredom",
            "I'm so bored, nothing to do": "boredom",
            "I got the internship!": "good_news",
            "میرا رزلٹ آ گیا، میں پاس ہو گئی!": "good_news",
            "How should I prepare for my presentation?": "advice",
            "What is the capital of Australia?": "question",
            "I feel really low and nobody listens to me": "support",
            "I'm home alone today": "alone",
            "I watched a movie today": "casual",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(intent_of(text), expected)

    def test_companionship_in_urdu_and_roman_urdu(self):
        self.assertEqual(intent_of("bas mujh se baatein karo"), "companionship")
        self.assertEqual(intent_of("بس مجھ سے باتیں کرو"), "companionship")

    def test_correction_needs_history(self):
        history = [turn("My parents went out", "sad", "Things with family can affect us very deeply.")]
        self.assertEqual(intent_of("No, there is no fight, they just went to a party", history), "correction")
        self.assertNotEqual(intent_of("No, there is no fight, they just went to a party"), "correction")

    def test_negated_feeling_is_a_correction(self):
        history = [turn("I'm alone at home", "sad", "That sounds hard. How is that affecting you?")]
        text = "Well, it didn't affect me in a way of hurting, but yeah, I'm alone"
        detail = detect_dialogue_act(text, history)["intent_detail"]
        self.assertEqual(detail["intent"], "correction")
        self.assertFalse(detail["distress"])

    def test_wedding_mention_is_not_good_news_by_itself(self):
        self.assertNotEqual(intent_of("Everyone went to a wedding and I'm stuck at home"), "good_news")

    def test_third_person_state_is_about_someone_else(self):
        history = [turn("ammi ki tabiyat theek nahi", "sad", "Allah unhein sehat de.")]
        detail = detect_intent("nahi nahi koi masla nahi hai, woh bas beemar hai",
                               detect_dialogue_act("nahi nahi koi masla nahi hai, woh bas beemar hai", history),
                               history)
        self.assertEqual(detail["intent"], "correction")
        self.assertEqual(detail["state_subject"], "other")

    def test_correction_text_and_earlier_corrections(self):
        self.assertTrue(is_correction_text("No, that's not what I meant"))
        self.assertFalse(is_correction_text("I had a great day"))
        history = [turn("hi"), turn("No, that's not what I meant", strategy="accept_correction"), turn("ok")]
        self.assertEqual(len(earlier_corrections(history)), 1)


class NegationTests(unittest.TestCase):
    def test_negated_physical_states_are_ignored(self):
        self.assertEqual(physical_states("Well, it didn't affect me in a way of hurting, but yeah, I'm alone"), [])
        self.assertEqual(physical_states("I am not tired"), [])
        self.assertEqual(physical_states("I'm not hungry, just tired"), ["tired"])

    def test_real_states_still_detected(self):
        self.assertIn("unwell", physical_states("my head is hurting"))
        self.assertIn("hungry", physical_states("I have not eaten and I am hungry"))
        self.assertIn("sleep", physical_states("I could not sleep last night"))
        self.assertIn("hungry", physical_states("Nothing to eat in the fridge"))
        self.assertIn("sleep", physical_states("mujhe neend nahi aa rahi"))


class ConversationRegressionTests(unittest.TestCase):
    """The reported conversation, replayed turn by turn through the planner."""

    def test_reported_conversation(self):
        history = []
        script = [
            ("My parents went out with my siblings and I'm hungry, waiting for the food", "sad",
             "physical_state", ("hungry", "food")),
            ("No, there is no fight. They just went to a party", "neutral", "accept_correction", ("got it",)),
            ("Can you just chat with me?", "sad", "casual_chat", ("just talk",)),
            ("No I'm just bored", "sad", "boredom", ("bor",)),
            ("They brought me pizza! I'm so happy", "happy", "share_joy", ("great",)),
        ]
        for text, emotion, strategy, expected_words in script:
            with self.subTest(text=text):
                plan = reply(text, emotion, history=history)
                self.assertEqual(plan["strategy"], strategy)
                for word in expected_words:
                    self.assertIn(word, plan["response"].lower())
                for line in STOCK_LINES:
                    self.assertNotIn(line, plan["response"])
                history.append(turn(text, plan["reply_emotion"], plan["response"], plan["strategy"]))

    def test_parents_plus_sad_label_is_not_a_family_problem(self):
        plan = reply("My parents went out for dinner", "sad")
        self.assertNotIn("family", plan["response"].lower())

    def test_family_line_still_used_with_words_of_distress(self):
        plan = reply("I had a horrible fight with my parents and I feel awful", "sad")
        self.assertEqual(plan["strategy"], "reflect_explore")

    def test_correction_keeps_the_earlier_physical_need(self):
        history = [turn("I'm hungry and waiting for food", "sad", "Things with family can affect us very deeply.")]
        plan = reply("No, nothing is wrong at home", "neutral", history=history)
        self.assertEqual(plan["strategy"], "accept_correction")
        self.assertIn("food", plan["response"].lower())

    def test_someone_elses_illness_is_not_the_users(self):
        history = [turn("ammi ki tabiyat theek nahi", "sad", "Allah unhein sehat de.")]
        plan = reply("nahi nahi koi masla nahi hai, woh bas beemar hai", "neutral", "roman_urdu", history)
        self.assertNotIn("aap ki tabiyat", plan["response"].lower())
        self.assertIn("unhein", plan["response"])

    def test_after_a_correction_the_old_sad_thread_ends(self):
        history = [turn("I feel lonely", "sad", "That sounds hard."),
                   turn("No, I'm not sad, just bored", "neutral", "Got it.", "accept_correction")]
        self.assertFalse(thread_is_negative(history))
        # Without the correction the sad thread is still open.
        self.assertTrue(thread_is_negative(history[:1] + [turn("ok", "neutral")]))

    def test_good_news_replies_match_the_language(self):
        self.assertIn("مبارک", reply("میرا رزلٹ آ گیا، میں پاس ہو گئی!", "happy", "urdu")["response"])
        self.assertIn("mubarak", reply("mera result aa gaya, main pass ho gayi!", "happy",
                                       "roman_urdu")["response"].lower())

    def test_situational_messages_do_not_get_a_negative_reply_emotion(self):
        for text in ("I'm bored", "Can you just chat with me?", "I'm hungry"):
            with self.subTest(text=text):
                self.assertEqual(reply(text, "sad")["reply_emotion"], "neutral")
        self.assertEqual(reply("I feel awful and so alone", "sad")["reply_emotion"], "sad")

    def test_planned_emotion_without_intent_is_unchanged(self):
        self.assertEqual(planned_emotion("sad", None), "sad")
        self.assertEqual(planned_emotion("sad", None, {"intent": "boredom", "distress": True}), "sad")
        self.assertEqual(planned_emotion("sad", None, {"intent": "boredom", "distress": False}), "neutral")

    def test_casual_and_companionship_replies_do_not_all_end_with_questions(self):
        texts = ["I'm bored", "I'm hungry", "I got the job!", "I'm home alone today", "They brought pizza, yay!"]
        endings = [reply(text, "neutral")["response"].rstrip().endswith("?") for text in texts]
        self.assertLess(sum(endings), len(texts) / 2)

    def test_described_bad_event_is_not_asked_about_again(self):
        plan = reply("I failed my driving test today and I feel terrible", "sad")
        self.assertNotIn("what happened", plan["response"].lower())


if __name__ == "__main__":
    unittest.main()
