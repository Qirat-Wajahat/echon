"""Backup Groq models (ECHON_LLM_FALLBACK_MODELS): when the main model is
rate-limited, the next model answers; each model has its own pause; when every
model is limited, the local reply is used. Offline: Groq is an httpx
MockTransport, so no quota is used."""

import json
import os
import unittest

import httpx

from ml import llm_responder
from ml.llm_responder import build_llm_context, generate_reply

FAKE_KEY = "gsk_test_not_a_real_key_789"
MAIN = "openai/gpt-oss-120b"
BACKUP = "openai/gpt-oss-20b"
PLAN = {"response": "Being stuck with nothing to do gets boring fast.", "strategy": "boredom"}
TEXT = {"language": "english", "response_language": "english",
        "segments": [{"text": "I'm bored", "language": "english"}],
        "top_emotion": "neutral", "reliable": True, "strength": 0.9, "secondary_emotions": [], "signals": []}
CONTEXT = build_llm_context("I'm bored", TEXT, {}, {"quality_flags": []},
                            {"final_emotion": "neutral", "fused_emotions": {}}, {}, "general", PLAN)


def groq(limited=(), reply="Want to just chat for a bit?", retry_after="30"):
    """Mock Groq: models in `limited` answer 429, the rest answer `reply`."""
    requests = []

    def handler(request):
        model = json.loads(request.content)["model"]
        requests.append(model)
        if model in limited:
            return httpx.Response(429, headers={"retry-after": retry_after},
                                  json={"error": {"message": "Rate limit reached"}})
        return httpx.Response(200, json={
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": reply}}],
            "usage": {"prompt_tokens": 900, "completion_tokens": 40}})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    client.models = requests
    return client


class FallbackModelTests(unittest.TestCase):
    def setUp(self):
        keys = ("ECHON_LLM_ENABLED", "GROQ_API_KEY", "ECHON_LLM_FALLBACK_MODELS")
        self._saved = {key: os.environ.pop(key, None) for key in keys}
        os.environ.update({"ECHON_LLM_ENABLED": "1", "GROQ_API_KEY": FAKE_KEY,
                           "ECHON_LLM_FALLBACK_MODELS": BACKUP})
        llm_responder._paused_until = 0.0
        llm_responder._backup_paused_until.clear()

    def tearDown(self):
        for key, value in self._saved.items():
            os.environ.pop(key, None)
            if value is not None:
                os.environ[key] = value
        llm_responder._paused_until = 0.0
        llm_responder._backup_paused_until.clear()

    def test_main_model_is_used_when_it_has_quota(self):
        client = groq()
        result = generate_reply(CONTEXT, PLAN, client=client)
        self.assertEqual(client.models, [MAIN])
        self.assertEqual((result["source"], result["generation"]["model"]), ("llm", MAIN))

    def test_backup_answers_when_main_is_rate_limited(self):
        client = groq(limited={MAIN})
        result = generate_reply(CONTEXT, PLAN, client=client)
        self.assertEqual(client.models, [MAIN, BACKUP])
        generation = result["generation"]
        self.assertEqual((generation["path"], generation["provider_outcome"], generation["model"]),
                         ("llm", "success", BACKUP))
        self.assertIsNone(generation["fallback_reason"])
        # While the main model is paused, the next turn goes straight to the backup.
        result = generate_reply(CONTEXT, PLAN, client=client)
        self.assertEqual(client.models, [MAIN, BACKUP, BACKUP])
        self.assertEqual(result["generation"]["model"], BACKUP)
        self.assertIn(f"{MAIN} paused", llm_responder.llm_status()["reason"])

    def test_all_models_limited_falls_back_to_the_local_reply(self):
        client = groq(limited={MAIN, BACKUP})
        result = generate_reply(CONTEXT, PLAN, client=client)
        self.assertEqual(client.models, [MAIN, BACKUP])
        self.assertEqual(result["response"], PLAN["response"])
        generation = result["generation"]
        self.assertEqual((generation["path"], generation["fallback_reason"], generation["model"]),
                         ("planner", "groq_rate_limited", None))
        # Both paused: nothing is sent on the next turn.
        result = generate_reply(CONTEXT, PLAN, client=client)
        self.assertEqual(client.models, [MAIN, BACKUP])
        self.assertEqual(result["generation"]["fallback_reason"], "groq_rate_limit_pause")
        self.assertFalse(result["generation"]["llm_attempted"])

    def test_main_model_is_used_again_after_its_pause(self):
        client = groq(limited={MAIN})
        generate_reply(CONTEXT, PLAN, client=client)
        llm_responder._paused_until = 0.0  # the main model's pause has run out
        healthy = groq()
        result = generate_reply(CONTEXT, PLAN, client=healthy)
        self.assertEqual(healthy.models, [MAIN])
        self.assertEqual(result["generation"]["model"], MAIN)

    def test_other_failures_do_not_switch_models(self):
        def handler(request):
            return httpx.Response(401, json={"error": {"message": "invalid api key"}})
        client = httpx.Client(transport=httpx.MockTransport(handler))
        result = generate_reply(CONTEXT, PLAN, client=client)
        self.assertEqual(result["generation"]["fallback_reason"], "groq_http_401")

    def test_someone_who_is_hurting_never_gets_the_backup_model(self):
        plan = {"response": "Tanhai bohat chubhti hai.", "strategy": "reflect_explore"}
        for changes in ({"fused_emotion": "sad"}, {"words_express_distress": True}, {"recent_safety_concern": True},
                        {"recent_safety_concern": True, "response_strategy": "answer_question"}):
            with self.subTest(changes=changes):
                llm_responder._paused_until = 0.0
                client = groq(limited={MAIN})
                result = generate_reply({**CONTEXT, **changes}, plan, client=client)
                self.assertEqual(client.models, [MAIN])
                self.assertEqual((result["source"], result["response"]), ("planner", plan["response"]))
                self.assertEqual(result["generation"]["fallback_reason"], "own_words_for_someone_hurting")

    def test_someone_who_is_hurting_still_gets_the_main_model(self):
        client = groq()
        result = generate_reply({**CONTEXT, "fused_emotion": "sad"}, PLAN, client=client)
        self.assertEqual((client.models, result["source"]), ([MAIN], "llm"))

    def test_a_factual_question_may_still_use_the_backup(self):
        client = groq(limited={MAIN})
        result = generate_reply({**CONTEXT, "fused_emotion": "angry", "response_strategy": "answer_question"}, PLAN, client=client)
        self.assertEqual((client.models, result["source"]), ([MAIN, BACKUP], "llm"))

    def test_a_rejected_reply_moves_on_to_the_backup(self):
        # A reply in the wrong script used to drop straight to the local
        # template; the backup now gets the turn instead.
        def handler(request):
            model = json.loads(request.content)["model"]
            content = "आज का दिन कैसा था?" if model == MAIN else "Boredom ka ilaaj: ek ghanta chai aur gappein?"
            return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})
        result = generate_reply(CONTEXT, PLAN, client=httpx.Client(transport=httpx.MockTransport(handler)))
        self.assertEqual(result["generation"]["model"], BACKUP)
        self.assertEqual(result["response"], "Boredom ka ilaaj: ek ghanta chai aur gappein?")

    def test_every_model_rejected_falls_back_to_the_local_reply(self):
        invalid = groq(reply="आज का दिन कैसा था?")
        result = generate_reply(CONTEXT, PLAN, client=invalid)
        self.assertEqual(invalid.models, [MAIN, MAIN, BACKUP, BACKUP])  # each is asked once more
        self.assertEqual(result["response"], PLAN["response"])
        self.assertEqual(result["generation"]["fallback_reason"], "groq_reply_failed_validation")

    def test_a_rejected_reply_is_asked_for_once_more_with_the_reason(self):
        sent = []

        def handler(request):
            sent.append(json.loads(request.content))
            content = "یہ تو بہت مزے کی بات ہے" if len(sent) == 1 else "Want to just chat for a bit?"
            return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})
        result = generate_reply(CONTEXT, PLAN, client=httpx.Client(transport=httpx.MockTransport(handler)))
        self.assertEqual([body["model"] for body in sent], [MAIN, MAIN])
        self.assertEqual((result["source"], result["response"]), ("llm", "Want to just chat for a bit?"))
        self.assertIn("in the wrong language or alphabet", sent[1]["messages"][-1]["content"])
        self.assertEqual(sent[1]["messages"][:-1], sent[0]["messages"])
        self.assertFalse([key for key in result if key.startswith("_")])

    def test_a_refusal_is_not_asked_again(self):
        sent = []

        def handler(request):
            sent.append(json.loads(request.content)["model"])
            return httpx.Response(200, json={"choices": [{"message": {"content": "", "refusal": "no"}}]})
        result = generate_reply(CONTEXT, PLAN, client=httpx.Client(transport=httpx.MockTransport(handler)))
        self.assertEqual(sent, [MAIN, BACKUP])
        self.assertEqual(result["generation"]["fallback_reason"], "groq_refused")

    def test_backup_reply_is_validated_like_the_main_one(self):
        def handler(request):
            model = json.loads(request.content)["model"]
            if model == MAIN:
                return httpx.Response(429, headers={"retry-after": "30"}, json={})
            return httpx.Response(200, json={"choices": [{"message": {"content": "आज का दिन कैसा था?"}}]})
        result = generate_reply(CONTEXT, PLAN, client=httpx.Client(transport=httpx.MockTransport(handler)))
        self.assertEqual(result["response"], PLAN["response"])
        self.assertEqual(result["generation"]["fallback_reason"], "groq_reply_failed_validation")

    def test_degenerate_backup_output_falls_back_to_the_local_reply(self):
        # Seen in production from openai/gpt-oss-20b: a good sentence followed
        # by junk lines. Its script is valid, so only the degenerate check stops it.
        junk = ("Oh! Boring din, yaar. Kuch naya karne ka plan hai?\n\nSure! 8?\n\n\n\nWeird?\n\n"
                "We want?\u2026...?..?.. *...\u2026..... \n\n..??..??..?.. \n\n\u2014 ?? ..?????...???...")
        client = groq(limited={MAIN}, reply=junk)
        result = generate_reply(CONTEXT, PLAN, client=client)
        self.assertEqual(result["response"], PLAN["response"])
        self.assertEqual(result["generation"]["fallback_reason"], "groq_reply_failed_validation")

    def test_ordinary_replies_are_not_degenerate(self):
        for reply in ("Why don't scientists trust atoms?  \nBecause they make up everything! \U0001F604",
                      "ہاں، واقعی خوشگوار دن ہے۔ باہر نکلنے کا خیال کیا ہے؟",
                      "یہ واقعی heavy لگ رہا ہے۔ How are you feeling now?",
                      "Hmm... that's a tough one. What do you think?", "Wow!!! That's amazing news!",
                      "It's 3:30 now, so maybe a 20-min nap?"):
            with self.subTest(reply=reply):
                self.assertFalse(llm_responder.looks_degenerate(reply))
        for reply in ("..??..??..?..", "?!?!?! ??", "a\nb\nc\nd\ne", "12345 678 !!", ""):
            with self.subTest(reply=reply):
                self.assertTrue(llm_responder.looks_degenerate(reply))

    def test_reasoning_effort_is_sent_only_to_gpt_oss_models(self):
        os.environ["ECHON_LLM_FALLBACK_MODELS"] = "llama-3.1-8b-instant"
        bodies = []

        def handler(request):
            body = json.loads(request.content)
            bodies.append(body)
            if body["model"] == MAIN:
                return httpx.Response(429, headers={"retry-after": "30"}, json={})
            return httpx.Response(200, json={"choices": [{"message": {"content": "Sure, let's chat!"}}]})
        result = generate_reply(CONTEXT, PLAN, client=httpx.Client(transport=httpx.MockTransport(handler)))
        self.assertEqual(result["generation"]["model"], "llama-3.1-8b-instant")
        self.assertEqual(bodies[0]["reasoning_effort"], "low")
        self.assertNotIn("reasoning_effort", bodies[1])

    def test_setting_is_parsed_and_off_by_default(self):
        os.environ["ECHON_LLM_FALLBACK_MODELS"] = f" {BACKUP}, ,{MAIN},{BACKUP},llama-3.1-8b-instant "
        self.assertEqual(llm_responder.fallback_models(), [BACKUP, "llama-3.1-8b-instant"])
        os.environ.pop("ECHON_LLM_FALLBACK_MODELS")
        self.assertEqual(llm_responder.fallback_models(), [])
        client = groq(limited={MAIN})
        result = generate_reply(CONTEXT, PLAN, client=client)
        self.assertEqual(client.models, [MAIN])  # no backup configured: no second request
        self.assertEqual(result["generation"]["fallback_reason"], "groq_rate_limited")

    def test_status_names_backups_without_secrets(self):
        status = llm_responder.llm_status()
        self.assertIn(f"backup models {BACKUP}", status["reason"])
        self.assertEqual(status["model"], MAIN)
        self.assertNotIn(FAKE_KEY, str(status))


if __name__ == "__main__":
    unittest.main()
