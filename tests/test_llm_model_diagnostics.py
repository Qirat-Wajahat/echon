"""Model diagnostics (ml/llm_usage.py, GET /llm/status): which model answered,
switches between the primary and backup models, local fallback, Groq's
reported limits and application-observed counts. Groq is an httpx
MockTransport that answers like the real API (headers and 429 bodies), so no
quota is used."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import httpx

from ml import llm_responder, llm_usage
from ml.llm_responder import build_llm_context, generate_reply

FAKE_KEY = "gsk_test_not_a_real_key_321"
MAIN = "openai/gpt-oss-120b"
BACKUP = "openai/gpt-oss-20b"
ORG = "org_01testorganisation"
PLAN = {"response": "Being stuck with nothing to do gets boring fast.", "strategy": "boredom"}
TEXT = {"language": "english", "response_language": "english",
        "segments": [{"text": "I'm bored", "language": "english"}],
        "top_emotion": "neutral", "reliable": True, "strength": 0.9, "secondary_emotions": [], "signals": []}
CONTEXT = build_llm_context("I'm bored", TEXT, {}, {"quality_flags": []},
                            {"final_emotion": "neutral", "fused_emotions": {}}, {}, "general", PLAN)


def headers(remaining=78, reset="5h16m48s"):
    return {"x-ratelimit-limit-requests": "100", "x-ratelimit-remaining-requests": str(remaining),
            "x-ratelimit-reset-requests": reset, "x-ratelimit-limit-tokens": "8000",
            "x-ratelimit-remaining-tokens": "7910", "x-ratelimit-reset-tokens": "674ms"}


class FakeGroq:
    """Answers per model: "ok", "rpd" (429 on requests per day), "tpm" (429 on
    tokens per minute), "junk" (a reply that fails validation) or "auth" (401)."""

    def __init__(self, **behaviour):
        self.behaviour = behaviour
        self.sent = []

    def handler(self, request):
        model = json.loads(request.content)["model"]
        self.sent.append(model)
        kind = self.behaviour.get(model, "ok")
        if kind in {"rpd", "tpm"}:
            limit = "requests per day (RPD): Limit 100, Used 100" if kind == "rpd" else \
                "tokens per minute (TPM): Limit 8000, Used 7990"
            return httpx.Response(429, headers={**headers(0 if kind == "rpd" else 50, "24h0m0s"),
                                                "retry-after": "864" if kind == "rpd" else "7"},
                                  json={"error": {"message": f"Rate limit reached for model `{model}` in organization "
                                                             f"`{ORG}` service tier `on_demand` on {limit}, Requested 1. "
                                                             "Please try again in 14m24s.",
                                                  "type": "requests", "code": "rate_limit_exceeded"}})
        if kind == "auth":
            return httpx.Response(401, json={"error": {"message": "Invalid API Key"}})
        reply = "आज का दिन कैसा था?" if kind == "junk" else "Want to just chat for a bit?"
        return httpx.Response(200, headers=headers(), json={
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": reply}}],
            "usage": {"prompt_tokens": 900, "completion_tokens": 40}})

    def client(self):
        return httpx.Client(transport=httpx.MockTransport(self.handler))


class DiagnosticsTestCase(unittest.TestCase):
    def setUp(self):
        keys = ("ECHON_LLM_ENABLED", "GROQ_API_KEY", "ECHON_LLM_FALLBACK_MODELS", "ECHON_LLM_USAGE_FILE")
        self._saved = {key: os.environ.pop(key, None) for key in keys}
        os.environ.update({"ECHON_LLM_ENABLED": "1", "GROQ_API_KEY": FAKE_KEY,
                           "ECHON_LLM_FALLBACK_MODELS": BACKUP, "ECHON_LLM_USAGE_FILE": ""})
        self._clear_pauses()
        llm_usage.reset()

    def tearDown(self):
        for key, value in self._saved.items():
            os.environ.pop(key, None)
            if value is not None:
                os.environ[key] = value
        self._clear_pauses()
        llm_usage.reset()

    @staticmethod
    def _clear_pauses():
        llm_responder._paused_until = 0.0
        llm_responder._backup_paused_until.clear()

    def reply(self, groq, plan=PLAN):
        return generate_reply(CONTEXT, plan, client=groq.client())

    def status(self):
        return llm_responder.model_diagnostics()

    def model(self, snapshot, name):
        return next(entry for entry in snapshot["models"] if entry["model"] == name)


class ModelSwitchingTests(DiagnosticsTestCase):
    def test_1_primary_works_normally(self):
        groq = FakeGroq()
        result = self.reply(groq)
        snap = self.status()
        self.assertEqual(result["generation"]["model"], MAIN)
        self.assertEqual((snap["active_model"], snap["active_provider"], snap["fallback_active"]),
                         (MAIN, "groq", False))
        self.assertEqual(snap["last_successful_model"], MAIN)
        main = self.model(snap, MAIN)
        self.assertEqual(main["status"], "available")
        self.assertEqual(main["groq_reported"]["requests_per_day_limit"], 100)
        self.assertEqual(main["groq_reported"]["requests_per_day_remaining"], 78)
        self.assertEqual(main["groq_reported"]["requests_full_reset_seconds"], 18_000 + 16 * 60 + 48)
        self.assertEqual(main["app_observed"]["today_utc"]["success"], 1)
        self.assertEqual(self.model(snap, BACKUP)["status"], "unknown")

    def test_2_and_3_backup_takes_over_and_continues_while_primary_is_paused(self):
        groq = FakeGroq(**{MAIN: "rpd"})
        first = self.reply(groq)
        self.assertEqual(groq.sent, [MAIN, BACKUP])
        self.assertEqual(first["generation"]["model"], BACKUP)
        snap = self.status()
        self.assertEqual((snap["active_model"], snap["fallback_active"]), (BACKUP, True))
        self.assertEqual(snap["fallback_reason"], f"{MAIN} was rate-limited (requests per day)")
        main = self.model(snap, MAIN)
        self.assertEqual(main["status"], "rate_limited")
        self.assertEqual(main["last_rate_limit"]["limit_type"], "RPD")
        self.assertGreater(main["paused_seconds"], 800)
        # Next turns go straight to the backup.
        self.assertEqual((snap["last_switch"]["from"], snap["last_switch"]["to"]), (MAIN, BACKUP))
        second = self.reply(groq)
        self.assertEqual(groq.sent, [MAIN, BACKUP, BACKUP])
        self.assertEqual(second["generation"]["model"], BACKUP)
        snap = self.status()
        self.assertEqual(snap["fallback_reason"], f"{MAIN} was rate-limited (requests per day)")
        self.assertEqual(self.model(snap, BACKUP)["app_observed"]["today_utc"]["success"], 2)

    def test_4_primary_is_selected_again_after_its_pause(self):
        groq = FakeGroq(**{MAIN: "rpd"})
        self.reply(groq)
        llm_responder._paused_until = 0.0  # the pause has run out
        groq.behaviour[MAIN] = "ok"
        result = self.reply(groq)
        self.assertEqual(result["generation"]["model"], MAIN)
        snap = self.status()
        self.assertEqual((snap["active_model"], snap["fallback_active"], snap["fallback_reason"]),
                         (MAIN, False, None))
        self.assertEqual((snap["last_switch"]["from"], snap["last_switch"]["to"]), (BACKUP, MAIN))
        self.assertEqual(self.model(snap, MAIN)["status"], "available")

    def test_5_both_unavailable_falls_back_to_local(self):
        groq = FakeGroq(**{MAIN: "rpd", BACKUP: "tpm"})
        result = self.reply(groq)
        self.assertEqual((result["source"], result["generation"]["model"]), ("planner", None))
        snap = self.status()
        self.assertEqual((snap["active_model"], snap["active_provider"], snap["fallback_active"]),
                         ("local", "local", True))
        self.assertEqual(snap["fallback_reason"], f"{MAIN} was rate-limited (requests per day); "
                                                  f"{BACKUP} was rate-limited (tokens per minute)")
        self.assertEqual(self.model(snap, BACKUP)["last_rate_limit"]["limit_type"], "TPM")
        self.assertEqual(snap["local_replies_today_utc"], 1)
        # Both paused: nothing is sent, and the reason says so.
        self.reply(groq)
        self.assertEqual(groq.sent, [MAIN, BACKUP])
        self.assertEqual(self.status()["fallback_reason"], f"{MAIN} was rate-limited (requests per day); "
                                                           f"{BACKUP} was rate-limited (tokens per minute)")

    def test_6_diagnostics_name_the_model_that_wrote_each_reply(self):
        groq = FakeGroq()
        sequence = []
        for kind in ("ok", "rpd", None, "ok"):
            if kind == "ok":
                self._clear_pauses()
                groq.behaviour[MAIN] = "ok"
            elif kind == "rpd":
                groq.behaviour[MAIN] = "rpd"
            result = self.reply(groq)
            sequence.append((result["generation"]["model"], self.status()["active_model"]))
        self.assertEqual(sequence, [(MAIN, MAIN), (BACKUP, BACKUP), (BACKUP, BACKUP), (MAIN, MAIN)])

    def test_7_each_request_is_counted_once(self):
        groq = FakeGroq(**{MAIN: "rpd"})
        for _ in range(3):
            self.reply(groq)
        llm_responder._paused_until = 0.0
        groq.behaviour[MAIN] = "ok"
        self.reply(groq)
        snap = self.status()
        counted = sum(entry["app_observed"]["last_24h"][outcome] for entry in snap["models"]
                      for outcome in llm_usage.OUTCOMES)
        self.assertEqual(counted, len(groq.sent))  # 5 requests: main 429, backup x3, main ok
        main = self.model(snap, MAIN)["app_observed"]["today_utc"]
        backup = self.model(snap, BACKUP)["app_observed"]["today_utc"]
        self.assertEqual((main["rate_limited"], main["success"], backup["success"]), (1, 1, 3))
        self.assertEqual(main["sent_to_groq"], 2)

    def test_8_validation_still_applies_and_is_counted_as_rejected(self):
        groq = FakeGroq(**{MAIN: "junk", BACKUP: "junk"})
        result = self.reply(groq)
        self.assertEqual(result["response"], PLAN["response"])
        self.assertEqual(groq.sent, [MAIN, MAIN, BACKUP, BACKUP])  # asked once more, moves on, then local
        snap = self.status()
        self.assertEqual(self.model(snap, MAIN)["app_observed"]["today_utc"]["rejected"], 2)
        self.assertEqual(self.model(snap, BACKUP)["app_observed"]["today_utc"]["rejected"], 2)
        self.assertEqual(snap["fallback_reason"], f"{MAIN} answered in the wrong language or alphabet twice; "
                                                  f"{BACKUP} answered in the wrong language or alphabet twice")

    def test_8c_the_reason_tells_what_happened_with_each_model(self):
        # Live on 26 December 2026: only the main model was out for the day, but
        # the panel said "every Groq model was rate-limited".
        third = "qwen/qwen3.8-27b"
        os.environ["ECHON_LLM_FALLBACK_MODELS"] = f"{BACKUP},{third}"
        groq = FakeGroq(**{MAIN: "rpd", BACKUP: "junk", third: "tpm"})
        result = self.reply(groq)
        self.assertEqual(groq.sent, [MAIN, BACKUP, BACKUP, third])
        self.assertEqual(result["response"], PLAN["response"])
        self.assertEqual(self.status()["fallback_reason"],
                         f"{MAIN} was rate-limited (requests per day); "
                         f"{BACKUP} answered in the wrong language or alphabet twice; "
                         f"{third} was rate-limited (tokens per minute)")
        self.assertEqual(result["generation"]["fallback_reason"], "groq_reply_failed_validation")

    def test_8b_backup_answers_when_the_primary_reply_is_rejected(self):
        groq = FakeGroq(**{MAIN: "junk"})
        result = self.reply(groq)
        self.assertEqual(groq.sent, [MAIN, MAIN, BACKUP])
        self.assertEqual(result["generation"]["model"], BACKUP)
        snap = self.status()
        self.assertEqual(snap["active_model"], BACKUP)
        self.assertEqual(snap["fallback_reason"], f"{MAIN} answered in the wrong language or alphabet twice")
        self.assertEqual(self.model(snap, MAIN)["app_observed"]["today_utc"]["rejected"], 2)

    def test_replies_that_never_go_to_groq_do_not_count_as_a_switch(self):
        groq = FakeGroq()
        self.reply(groq)
        self.reply(groq, {"response": "Please say that again.", "strategy": "clarify_transcript"})
        snap = self.status()
        self.assertEqual(snap["active_model"], MAIN)
        self.assertIsNone(snap["last_switch"])
        self.assertEqual(snap["last_reply"]["source"], "local")
        self.assertFalse(snap["last_reply"]["eligible_for_groq"])

    def test_auth_failure_marks_model_unavailable(self):
        self.reply(FakeGroq(**{MAIN: "auth"}))
        snap = self.status()
        self.assertEqual(self.model(snap, MAIN)["status"], "unavailable")
        self.assertEqual(snap["fallback_reason"], "Groq answered HTTP 401")

    def test_groq_off_is_reported(self):
        os.environ["ECHON_LLM_ENABLED"] = "0"
        self.reply(FakeGroq())
        snap = self.status()
        self.assertFalse(snap["provider_enabled"])
        self.assertEqual({entry["status"] for entry in snap["models"]}, {"unavailable"})
        self.assertEqual(snap["active_model"], "local")


class PrivacyAndParsingTests(DiagnosticsTestCase):
    def test_no_key_org_or_message_text_is_kept(self):
        self.reply(FakeGroq(**{MAIN: "rpd"}))
        dumped = json.dumps(self.status())
        for secret in (FAKE_KEY, ORG, "I'm bored", "Rate limit reached", "Want to just chat"):
            with self.subTest(secret=secret):
                self.assertNotIn(secret, dumped)

    def test_zero_requests_left_is_shown_as_rate_limited(self):
        llm_usage.record_request(MAIN, "success", rate=llm_usage.parse_rate_headers(headers(0, "24h0m0s")))
        snap = self.status()
        self.assertEqual(self.model(snap, MAIN)["status"], "rate_limited")
        self.assertIn("14.4 min", self.model(snap, MAIN)["status_detail"])

    def test_a_429_keeps_the_token_numbers_reported_earlier(self):
        llm_usage.record_request(MAIN, "success", rate=llm_usage.parse_rate_headers(headers(5)))
        llm_usage.record_request(MAIN, "rate_limited", rate={"requests_per_day_remaining": 0}, limit_type="RPD")
        reported = self.model(self.status(), MAIN)["groq_reported"]
        self.assertEqual((reported["requests_per_day_remaining"], reported["tokens_per_minute_limit"]), (0, 8000))

    def test_header_and_message_parsing(self):
        self.assertEqual(llm_usage.parse_duration("24h0m0s"), 86400)
        self.assertEqual(llm_usage.parse_duration("2m59.56s"), 179.56)
        self.assertEqual(llm_usage.parse_duration("674ms"), 0.674)
        self.assertEqual(llm_usage.parse_duration("7"), 7)
        self.assertIsNone(llm_usage.parse_duration(""))
        self.assertEqual(llm_usage.limit_type_from_429("... on tokens per minute (TPM): Limit 8000"), "TPM")
        self.assertEqual(llm_usage.limit_type_from_429("... on requests per day: Limit 100"), "RPD")
        self.assertEqual(llm_usage.limit_type_from_429("slow down", {"requests_per_day_remaining": 0}), "RPD")
        self.assertIsNone(llm_usage.limit_type_from_429(None, {}))

    def test_counts_survive_a_restart_through_the_usage_file(self):
        with tempfile.TemporaryDirectory() as folder:
            os.environ["ECHON_LLM_USAGE_FILE"] = str(Path(folder) / "usage.json")
            llm_usage.reset()
            self.reply(FakeGroq())
            llm_usage._state = None  # as after a restart: read back from the file
            snap = self.status()
            self.assertEqual(self.model(snap, MAIN)["app_observed"]["today_utc"]["success"], 1)
            self.assertEqual(snap["active_model"], MAIN)
            llm_usage.reset()


class StatusEndpointTests(DiagnosticsTestCase):
    @classmethod
    def setUpClass(cls):
        from fastapi.testclient import TestClient
        sys.path.insert(0, str(Path(__file__).parents[1] / "backend"))
        import main
        cls.client = TestClient(main.app)

    def test_endpoint_reports_models_without_secrets(self):
        self.reply(FakeGroq(**{MAIN: "rpd"}))
        response = self.client.get("/llm/status")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual((body["primary_model"], body["backup_models"], body["active_model"]),
                         (MAIN, [BACKUP], BACKUP))
        self.assertIn("Application-observed", body["counts_note"])
        self.assertNotIn(FAKE_KEY, response.text)
        self.assertNotIn(ORG, response.text)


if __name__ == "__main__":
    unittest.main()
