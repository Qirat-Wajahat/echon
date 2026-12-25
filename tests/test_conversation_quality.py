"""Regression tests for the conversational-quality work: joining casual chat,
remembering what the user is waiting for, jokes, proportionate medical replies,
asking to repeat unclear speech, the Groq prompt and context, and the
mixed-script message renderer and voice player (tests/frontend/*.test.js, run through Node).

Everything runs locally: Groq is off for the /chat tests and mocked elsewhere.
"""

import os
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

from ml import llm_responder
from ml.conversation_intent import detect_intent, is_medical_urgent
from ml.dialogue import detect_dialogue_act
from ml.responses import generate_response_plan
from ml.small_talk import awaited_item, detect_activity, detect_symptom, waiting_for

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from pipeline import transcript_is_uncertain  # noqa: E402

ARRIVAL_WORDS = re.compile(r"\b(?:enjoy|arrived|is here|how was it|kaisa (?:tha|bana))\b", re.I)


def chat(client, turns):
    """Replay a conversation through /chat; return [(reply, strategy, intent)]."""
    history, out = [], []
    with mock.patch.dict(os.environ, {"ECHON_LLM_ENABLED": "0"}):
        for message in turns:
            body = client.post("/chat", json={"message": message, "history": history[-6:]}).json()
            out.append((body["response"], body["response_strategy"], (body.get("conversation") or {}).get("intent")))
            history.append({"text": message, "emotion": body.get("reply_emotion"),
                            "response": body["response"], "strategy": body["response_strategy"]})
    return out


def plan(text, history=None, language="english", **kwargs):
    dialogue = detect_dialogue_act(text, history or [])
    return generate_response_plan(text, "neutral", language, history=history, dialogue=dialogue, **kwargs)


class SmallTalkDetectionTests(unittest.TestCase):
    def test_watching_a_film_is_understood_without_a_title_list(self):
        for text in ("I watched Inception last night", "I'm watching Dune right now",
                     "we watched something weird yesterday", "watching Oppenheimer tonight"):
            with self.subTest(text=text):
                self.assertEqual(detect_activity(text), "movie")

    def test_watch_as_a_noun_or_warning_is_not_a_film(self):
        for text in ("my watch is broken", "watch out for the cars", "I bought a watch"):
            with self.subTest(text=text):
                self.assertNotEqual(detect_activity(text), "movie")

    def test_waiting_is_not_arrival(self):
        self.assertEqual(waiting_for("I ordered biryani, waiting for it")[1]["en"], "biryani")
        self.assertEqual(waiting_for("waiting for my parcel")[1]["en"], "parcel")
        self.assertIsNone(waiting_for("the biryani has arrived"))
        self.assertIsNone(waiting_for("I watched a movie"))

    def test_arrival_remembers_the_item_from_history(self):
        history = [{"text": "I ordered biryani, waiting for it to arrive", "response": "Hope it's quick."}]
        found = awaited_item("it's here finally!", history)
        self.assertEqual(found[1]["en"], "biryani")
        self.assertIsNone(awaited_item("it's here finally!", []))

    def test_symptoms(self):
        self.assertEqual(detect_symptom("I have a bit of a headache today"), "headache")
        self.assertEqual(detect_symptom("mujhe kal se bukhar hai"), "fever")
        self.assertIsNone(detect_symptom("I had a great day"))


class IntentTests(unittest.TestCase):
    def test_urgent_medical_signs(self):
        for text in ("My chest hurts and I can't breathe properly", "I have chest pain",
                     "mujhe saans nahi aa rahi", "سینے میں درد ہے", "he fainted and won't wake up"):
            with self.subTest(text=text):
                self.assertTrue(is_medical_urgent(text))
                self.assertEqual(detect_intent(text)["intent"], "medical_urgent")

    def test_negated_or_mild_symptoms_are_not_urgent(self):
        for text in ("no chest pain, just tired", "I have a headache", "I have a cold"):
            with self.subTest(text=text):
                self.assertFalse(is_medical_urgent(text))

    def test_jokes(self):
        for text in ("tell me a joke", "make me laugh", "koi lateefa sunao", "مجھے لطیفہ سناؤ"):
            with self.subTest(text=text):
                self.assertEqual(detect_intent(text)["intent"], "joke")

    def test_coming_home_is_not_good_news(self):
        self.assertNotEqual(detect_intent("then I came back home")["intent"], "good_news")
        self.assertEqual(detect_intent("my parents came back from Lahore")["intent"], "good_news")


class PlannerTests(unittest.TestCase):
    def test_uncertain_transcript_asks_to_repeat(self):
        reply = plan("I went to the bank and the", transcript_uncertain=True)
        self.assertEqual(reply["strategy"], "clarify_transcript")
        self.assertNotIn("bank", reply["response"])  # nothing guessed from the unclear words

    def test_uncertain_transcript_asks_in_the_users_language(self):
        reply = plan("میں آج", language="urdu", transcript_uncertain=True)
        self.assertEqual(reply["strategy"], "clarify_transcript")
        self.assertRegex(reply["response"], r"[؀-ۿ]")

    def test_safety_outranks_an_unclear_transcript(self):
        reply = plan("my chest hurts and I can't breathe", transcript_uncertain=True)
        self.assertEqual(reply["strategy"], "medical_urgent")
        self.assertIn("1122", reply["response"])

    def test_clear_transcript_is_answered_normally(self):
        self.assertNotEqual(plan("I watched Inception last night")["strategy"], "clarify_transcript")

    def test_mild_symptom_gets_self_care_not_alarm(self):
        reply = plan("I have a bit of a headache today")
        self.assertEqual(reply["strategy"], "physical_state")
        self.assertIn("doctor", reply["response"])
        self.assertNotIn("1122", reply["response"])

    def test_waiting_reply_does_not_assume_arrival(self):
        for language, text in (("english", "I ordered biryani, waiting for it"),
                               ("roman_urdu", "maine biryani order ki hai, intezar kar raha hoon")):
            with self.subTest(language=language):
                reply = plan(text, language=language)
                self.assertNotRegex(reply["response"], ARRIVAL_WORDS)


    def test_enjoying_a_film_is_not_big_news(self):
        reply = generate_response_plan("yaar movie dekhi aaj, maza aa gaya", "happy", "code_switched_roman",
                                       dialogue=detect_dialogue_act("yaar movie dekhi aaj, maza aa gaya", []))
        self.assertEqual(reply["strategy"], "casual_engage")
        self.assertNotIn("news", reply["response"].lower())
        # Real good news, or saying you are happy, is still celebrated.
        for text in ("I passed my exam!", "They brought me pizza! I'm so happy"):
            with self.subTest(text=text):
                reply = generate_response_plan(text, "happy", "english", dialogue=detect_dialogue_act(text, []))
                self.assertEqual(reply["strategy"], "share_joy")


class TranscriptUncertaintyTests(unittest.TestCase):
    SEGMENTS = [{"text": "a"}, {"text": "b"}, {"text": "c"}, {"text": "d"}]

    def test_typed_text_is_never_uncertain(self):
        self.assertFalse(transcript_is_uncertain("hello", None))
        self.assertFalse(transcript_is_uncertain("hello", {}))

    def test_low_confidence_is_uncertain(self):
        self.assertTrue(transcript_is_uncertain("hello", {"confidence": 0.3, "segments": self.SEGMENTS}))
        self.assertFalse(transcript_is_uncertain("hello", {"confidence": 0.9, "segments": self.SEGMENTS}))

    def test_half_the_segments_flagged_is_uncertain(self):
        stages = {"confidence": 0.9, "segments": self.SEGMENTS, "uncertain_segments": [0, 2]}
        self.assertTrue(transcript_is_uncertain("hello", stages))
        stages["uncertain_segments"] = [1]
        self.assertFalse(transcript_is_uncertain("hello", stages))

    def test_empty_transcript_is_left_to_the_empty_reply(self):
        self.assertFalse(transcript_is_uncertain("", {"confidence": 0.1, "segments": []}))

    def test_groq_context_uses_the_same_rule(self):
        def reliable(stages):
            return llm_responder.build_llm_context(
                "hello", {"language": "english", "response_language": "english", "segments": []}, {},
                {"quality_flags": []}, {"final_emotion": "neutral", "fused_emotions": {}}, {}, "general",
                {"response": "Hi", "strategy": "greeting"}, transcription=stages)["transcription_reliable"]
        self.assertFalse(reliable({"confidence": 0.9, "segments": self.SEGMENTS, "uncertain_segments": [0, 1]}))
        self.assertFalse(reliable({"confidence": 0.3, "segments": self.SEGMENTS}))
        self.assertTrue(reliable({"confidence": 0.9, "segments": self.SEGMENTS, "uncertain_segments": [3]}))


class ConversationTests(unittest.TestCase):
    """Whole conversations through the real /chat handler (Groq off)."""

    @classmethod
    def setUpClass(cls):
        from fastapi.testclient import TestClient
        import main
        cls.client = TestClient(main.app)

    def test_casual_chat_is_joined_not_counselled(self):
        turns = chat(self.client, ["hey", "nothing much, just chilling at home",
                                   "I watched Inception last night", "haha yeah the ending totally confused me"])
        for reply, strategy, _ in turns[1:]:
            self.assertEqual(strategy, "casual_engage")
            self.assertNotIn("What's on your mind", reply)
            self.assertNotIn("How are you feeling", reply)

    def test_context_is_kept_until_the_food_arrives(self):
        turns = chat(self.client, ["I ordered biryani, waiting for it to arrive",
                                   "can you talk to me till it comes?", "it's here finally!"])
        self.assertNotRegex(turns[0][0], ARRIVAL_WORDS)
        self.assertEqual(turns[1][2], "companionship")
        self.assertIn("biryani", turns[2][0].lower())

    def test_red_flag_symptoms_get_urgent_help(self):
        (reply, strategy, intent), = chat(self.client, ["My chest hurts and I can't breathe properly"])
        self.assertEqual((strategy, intent), ("medical_urgent", "medical_urgent"))
        self.assertIn("1122", reply)
        self.assertNotIn("heavy", reply)

    def test_joke(self):
        (reply, strategy, _), = chat(self.client, ["tell me a joke"])
        self.assertEqual(strategy, "joke")
        self.assertNotIn("feeling", reply)

    def test_correction_is_still_accepted(self):
        turns = chat(self.client, ["I'm sad my friend left",
                                   "no no, he just went to another city for a week, I'm fine"])
        self.assertEqual(turns[1][1], "accept_correction")

    def test_everyday_turns_do_not_repeat(self):
        turns = chat(self.client, ["I went to the market", "then I came back home",
                                   "and made some tea", "now I'm reading a book"])
        replies = [reply for reply, _, _ in turns]
        self.assertEqual(len(set(replies)), len(replies))
        self.assertNotEqual(turns[1][1], "share_joy")  # coming home is not good news

    def test_sad_turns_still_get_support(self):
        (_, strategy, _), = chat(self.client, ["I feel really lonely tonight"])
        self.assertNotIn(strategy, {"casual_engage", "joke"})

    def test_urdu_casual_chat_replies_in_urdu(self):
        (reply, _, _), = chat(self.client, ["آج موسم بہت اچھا ہے"])
        self.assertRegex(reply, r"[؀-ۿ]")


class GroqPromptTests(unittest.TestCase):
    def test_prompt_covers_humour_memory_and_medical_caution(self):
        prompt = llm_responder.SYSTEM_PROMPT
        for phrase in ("Light humour", "Remember what the user told you", "Never diagnose", "1122",
                       "joke: tell one short"):
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, prompt)
        # The earlier rules are still there.
        self.assertIn("Never invent events", prompt)

    def test_fixed_safety_and_clarify_replies_never_go_to_groq(self):
        for strategy in ("medical_urgent", "clarify_transcript", "crisis"):
            with self.subTest(strategy=strategy):
                self.assertIn(strategy, llm_responder.NEVER_LLM)
                result = llm_responder.generate_reply({"reply_language": "english"},
                                                      {"response": "fixed", "strategy": strategy})
                self.assertEqual(result["response"], "fixed")
                self.assertFalse(result["generation"]["llm_attempted"])
                self.assertEqual(result["generation"]["fallback_reason"], "never_sent_" + strategy)


class GroqReplyTidyTests(unittest.TestCase):
    def test_markdown_and_run_on_sentences_are_tidied(self):
        tidy = llm_responder.tidy_reply
        self.assertEqual(tidy("How about *The Grand Budapest Hotel*? Enjoy!"),
                         "How about The Grand Budapest Hotel? Enjoy!")
        self.assertEqual(tidy("the **best** part"), "the best part")
        self.assertEqual(tidy("the meat?I'm curious"), "the meat? I'm curious")
        self.assertEqual(tidy("اچھا؟میں ٹھیک ہوں"), "اچھا؟ میں ٹھیک ہوں")

    def test_ordinary_text_is_untouched(self):
        for text in ("It costs 3.5 dollars.", "e.g. this one", "snake_case_name", "2 * 3 * 4", "Wait...What?"):
            with self.subTest(text=text):
                self.assertEqual(llm_responder.tidy_reply(text), text)


@unittest.skipUnless(shutil.which("node"), "Node.js is not installed")
class FrontendBidiTests(unittest.TestCase):
    def test_bidi_renderer(self):
        result = subprocess.run(["node", "--test", *map(str, sorted((ROOT / "tests" / "frontend").glob("*.test.js")))],
                                capture_output=True, text=True, encoding="utf-8", timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout[-3000:] + result.stderr[-2000:])


if __name__ == "__main__":
    unittest.main()
