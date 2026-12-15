"""Unclear voice transcripts and the spoken-language choices (backend/pipeline.py).

Mixed Urdu-English speech is often partly misheard, so with Groq on the model
first tries to understand it from the conversation; the fixed "please say that
again" reply is used only when no model answers, or when Groq is off. Groq and
the planner are replaced by stubs here: no network requests are made."""

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parents[1] / "backend"))
import pipeline  # noqa: E402

from ml import llm_responder  # noqa: E402
from ml.responses import PHRASES  # noqa: E402

FUSION = {"final_emotion": "happy", "fused_emotions": {"happy": 0.8, "neutral": 0.2}}
TEXT = {"top_emotion": "happy", "strength": 0.8, "response_language": "code_switched",
        "language": "code_switched"}
UNCLEAR = {"confidence": 0.3, "segments": [{"avg_logprob": -1.3}], "uncertain_segments": [0]}
CLEAR = {"confidence": 0.9, "segments": [{"avg_logprob": -0.2}], "uncertain_segments": []}


def build(stages, groq_enabled, llm_reply):
    seen = {}

    def fake_generate(context, plan, history):
        seen["strategy"] = plan["strategy"]
        return llm_reply(plan)

    with mock.patch.object(pipeline, "llm_status", return_value={"enabled": groq_enabled}), \
            mock.patch.object(pipeline, "generate_reply", side_effect=fake_generate), \
            mock.patch.object(pipeline, "interpret_disagreement", return_value={}):
        reply, _ = pipeline.build_reply("مجھے یہ نئی اینیمیشنز بہت پسند ہیں", TEXT, {"happy": 0.7}, {},
                                        FUSION, history=[], transcription_stages=stages)
    return reply, seen["strategy"]


def llm_answer(plan):
    return {"response": "Haha, glad the animations won you over!", "strategy": plan["strategy"],
            "source": "llm"}


def local_answer(plan):
    return {"response": plan["response"], "strategy": plan["strategy"], "source": "planner"}


class UnclearSpeechTests(unittest.TestCase):
    def test_groq_gets_to_read_an_unclear_transcript_first(self):
        reply, planned = build(UNCLEAR, True, llm_answer)
        self.assertNotEqual(planned, "clarify_transcript")
        self.assertEqual(reply["source"], "llm")
        self.assertIn("animations", reply["response"])

    def test_asks_to_repeat_when_no_model_answers(self):
        reply, _ = build(UNCLEAR, True, local_answer)
        self.assertEqual(reply["strategy"], "clarify_transcript")
        self.assertIn(reply["response"], sum((v for v in (
            PHRASES[lang]["clarify_transcript"] for lang in PHRASES if "clarify_transcript" in PHRASES[lang])), []))

    def test_asks_to_repeat_when_groq_is_off(self):
        reply, planned = build(UNCLEAR, False, local_answer)
        self.assertEqual(planned, "clarify_transcript")
        self.assertEqual(reply["strategy"], "clarify_transcript")

    def test_clear_speech_is_unchanged(self):
        reply, planned = build(CLEAR, True, local_answer)
        self.assertNotEqual(planned, "clarify_transcript")
        self.assertNotEqual(reply["strategy"], "clarify_transcript")

    def test_prompt_explains_english_words_in_urdu_letters(self):
        prompt = " ".join(llm_responder.SYSTEM_PROMPT.split())
        self.assertIn("English words are often written in Urdu letters", prompt)
        self.assertIn("reply to the most likely meaning", prompt)


class TemplateTests(unittest.TestCase):
    def test_thread_ack_no_longer_invents_a_burden(self):
        for language, phrases in PHRASES.items():
            for line in phrases.get("thread_ack", []):
                with self.subTest(language=language, line=line):
                    for invented in ("بوجھ", "bojh", "weighing on you"):
                        self.assertNotIn(invented, line)


if __name__ == "__main__":
    unittest.main()
