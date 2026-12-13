"""Conversational function, physical state, and relation to earlier turns
(ml/dialogue.py), and how they reach the planner. No model is loaded here."""

import unittest

from ml.dialogue import (
    detect_dialogue_act,
    is_low_emotional_evidence,
    is_physical_state_only,
    physical_states,
)
from ml.language_id import identify_language
from ml.responses import PHRASES, generate_response_plan, plan_response
from ml.roman_urdu import transliterate_to_urdu

SUGGESTION = [{"text": "I'm getting tired.", "response": "Maybe take a short break and stretch.",
               "emotion": "neutral"}]


class DialogueActTests(unittest.TestCase):
    def test_reported_roman_urdu_agreement(self):
        result = detect_dialogue_act("hm mujha bhi ya hi lagta ha", SUGGESTION)
        self.assertEqual(result["act"], "agreement")
        self.assertEqual(result["relation"], "responds_to_previous")
        self.assertTrue(result["previous_suggestion"])
        self.assertTrue(is_low_emotional_evidence(result))

    def test_agreement_in_every_script(self):
        for text in ("Hmm, I think so too.", "مجھے بھی یہی لگتا ہے", "haan aap sahi keh rahe ho",
                     "yeah that sounds about right"):
            self.assertEqual(detect_dialogue_act(text)["act"], "agreement", text)

    def test_disagreement_but_not_no_idea(self):
        for text in ("no I don't think so", "nahi yaar aisa nahi hai", "نہیں، ایسا نہیں ہے"):
            self.assertEqual(detect_dialogue_act(text)["act"], "disagreement", text)
        self.assertNotEqual(detect_dialogue_act("no idea, honestly")["act"], "disagreement")
        self.assertNotEqual(detect_dialogue_act("nahi pata")["act"], "disagreement")

    def test_short_acknowledgments(self):
        for text in ("Acha.", "اچھا۔", "ok", "theek hai", "hmm okay", "ٹھیک ہے"):
            self.assertEqual(detect_dialogue_act(text)["act"], "acknowledgment", text)

    def test_bare_yes_after_a_suggestion_is_agreement(self):
        self.assertEqual(detect_dialogue_act("yes", SUGGESTION)["act"], "agreement")
        self.assertEqual(detect_dialogue_act("yes")["act"], "acknowledgment")

    def test_questions_without_question_mark(self):
        result = detect_dialogue_act(
            "but now its 12:56am already, mujha so hi jana chahiya, what you said.", SUGGESTION)
        self.assertEqual(result["act"], "question")
        self.assertEqual(result["relation"], "refers_to_previous")
        self.assertIn("sleep", result["physical_states"])

    def test_topic_change_after_emotional_turn(self):
        history = [{"text": "I feel really sad about my grandmother.",
                    "response": "That sounds really heavy.", "emotion": "sad"}]
        result = detect_dialogue_act("Can you explain what a Python dictionary is used for?", history)
        self.assertEqual(result["act"], "question")
        self.assertEqual(result["relation"], "new_topic")

    def test_emotion_words_keep_emotional_evidence(self):
        self.assertFalse(is_low_emotional_evidence(detect_dialogue_act("ok but I'm really upset")))
        self.assertFalse(is_low_emotional_evidence(detect_dialogue_act("Thank you so much, this made my whole week")))


class PhysicalStateTests(unittest.TestCase):
    def test_states_across_scripts(self):
        self.assertEqual(physical_states("I'm so tired today."), ["tired"])
        self.assertIn("sleep", physical_states("mujhe bohat neend aa rahi hai"))
        self.assertIn("hungry", physical_states("I'm hungry"))
        self.assertIn("unwell", physical_states("My neck is hurting"))
        self.assertIn("tired", physical_states("میں بہت تھک گئی ہوں"))

    def test_idioms_are_not_physical_states(self):
        self.assertEqual(physical_states("I am sick of being ignored"), [])
        self.assertFalse(is_physical_state_only(detect_dialogue_act("I'm tired of everything")))

    def test_plain_state_is_state_only(self):
        self.assertTrue(is_physical_state_only(detect_dialogue_act("I'm so tired today.")))


class LexiconTests(unittest.TestCase):
    def test_informal_spellings_are_transliterated(self):
        self.assertEqual(transliterate_to_urdu("hm mujha bhi ya hi lagta ha"), "hm مجھے بھی یہ ہی لگتا ہے")

    def test_ambiguous_informal_words_do_not_change_language(self):
        # "so", "ha", "ya" must not turn English into Roman Urdu.
        self.assertEqual(identify_language("haha ya that was so funny")["language"], "english")
        self.assertEqual(identify_language("Kitchen mein cockroaches everywhere so gross")["language"],
                         "code_switched")

    def test_reported_mixed_message_is_code_switched(self):
        info = identify_language("but now its 12:56am already, mujha so hi jana chahiya, what you said.")
        self.assertEqual(info["language"], "code_switched")
        self.assertEqual(info["response_language"], "code_switched_roman")

    def test_devanagari_still_unsupported(self):
        self.assertEqual(identify_language("मुझे भी यही लगता है")["language"], "unsupported")


class ConversationalPlanningTests(unittest.TestCase):
    def test_agreement_gets_a_short_reply_without_a_question(self):
        dialogue = detect_dialogue_act("hm mujha bhi ya hi lagta ha", SUGGESTION)
        plan = generate_response_plan("hm mujha bhi ya hi lagta ha", "neutral", "roman_urdu",
                                      history=SUGGESTION, dialogue=dialogue)
        self.assertEqual(plan["strategy"], "acknowledge_agreement")
        self.assertNotIn("?", plan["response"])

    def test_disagreement_is_accepted(self):
        dialogue = detect_dialogue_act("No, I don't think that will work", SUGGESTION)
        strategy, _ = plan_response("No, I don't think that will work", "neutral", SUGGESTION,
                                    dialogue=dialogue)
        self.assertEqual(strategy, "respond_disagreement")

    def test_physical_state_is_acknowledged_not_treated_as_sadness(self):
        dialogue = detect_dialogue_act("I'm so tired today.")
        strategy, parts = plan_response("I'm so tired today.", "neutral", dialogue=dialogue)
        self.assertEqual((strategy, parts), ("physical_state", [("state", "tired")]))

    def test_clear_negative_emotion_is_not_reduced_to_acknowledgment(self):
        dialogue = detect_dialogue_act("ok")
        strategy, _ = plan_response("ok", "sad", dialogue=dialogue, text_uncertain=False)
        self.assertNotEqual(strategy, "acknowledge")

    def test_question_without_mark_is_answered(self):
        text = "but now its 12:56am already, mujha so hi jana chahiya, what you said."
        dialogue = detect_dialogue_act(text, SUGGESTION)
        self.assertEqual(plan_response(text, "neutral", SUGGESTION, dialogue=dialogue)[0], "answer_question")

    def test_new_phrase_slots_exist_in_every_language(self):
        for language in PHRASES:
            for slot in ("agree_ack", "acknowledge", "thanks_reply", "disagree_ack", "state"):
                self.assertIn(slot, PHRASES[language], language)


if __name__ == "__main__":
    unittest.main()
