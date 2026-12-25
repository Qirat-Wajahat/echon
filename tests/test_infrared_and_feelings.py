"""The infrared camera helper (with a stand-in camera) and finer feelings."""

import http.client
import os
import sys
import threading
import time
import unittest
from collections import defaultdict
from unittest.mock import patch

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for path in (ROOT, os.path.join(ROOT, "backend"), os.path.join(ROOT, "tools")):
    if path not in sys.path:
        sys.path.insert(0, path)

import infrared_camera as infrared  # noqa: E402
import main  # noqa: E402
import pipeline  # noqa: E402
from ml import feelings, llm_responder  # noqa: E402
from ml.feeling_lines import FEELING_LINES, FEELING_QUESTIONS  # noqa: E402
from ml.responses import PHRASES, generate_response_plan  # noqa: E402

PAGE = "http://localhost:5500"


class StandInCamera:
    def __init__(self, fails=False):
        self.frame, self.fails, self.opened, self.closed = None, fails, 0, 0

    def open(self):
        if self.fails:
            raise RuntimeError("busy")
        self.opened += 1
        self.frame = np.tile(np.arange(20, 60, dtype=np.uint8), (30, 1))

    def close(self):
        self.closed += 1
        self.frame = None


class InfraredHelperTests(unittest.TestCase):
    def serve(self, camera, idle=0.4, sites=()):
        server = infrared.make_server(infrared.Session(camera, idle), "Test camera", port=0, extra_origins=sites)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server.server_address[1]

    def get(self, port, path, origin=PAGE, host=None):
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        headers = {**({"Origin": origin} if origin else {}), "Host": host or f"127.0.0.1:{port}"}
        connection.request("GET", path, headers=headers)
        reply = connection.getresponse()
        return reply.status, dict(reply.getheaders()), reply.read()

    def test_only_echons_page_is_answered_and_others_never_start_the_camera(self):
        camera = StandInCamera()
        port = self.serve(camera, sites=["https://echon.example/"])
        for origin, host in ((None, None), ("https://evil.example", None), ("http://localhost.evil.example", None),
                             ("null", None), (PAGE, "evil.example")):
            with self.subTest(origin=origin, host=host):
                status, headers, _ = self.get(port, "/frame", origin, host)
                self.assertEqual(status, 403)
        self.assertEqual(camera.opened, 0)
        self.assertEqual(self.get(port, "/frame", "https://echon.example")[0], 200)

    def test_asking_whether_there_is_a_camera_does_not_turn_it_on(self):
        camera = StandInCamera()
        status, _, body = self.get(self.serve(camera), "/status")
        self.assertEqual((status, camera.opened), (200, 0))
        self.assertIn(b'"infrared": true', body)

    def test_frames_arrive_readable_and_the_camera_goes_off_by_itself(self):
        camera = StandInCamera()
        port = self.serve(camera)
        status, headers, body = self.get(port, "/frame")
        self.assertEqual((status, headers["X-Width"], headers["X-Height"], len(body)), (200, "40", "30", 1200))
        self.assertEqual((min(body), max(body)), (0, 255))  # a dark picture is brightened
        self.assertEqual(headers["Cache-Control"], "no-store")
        time.sleep(1.2)
        self.assertEqual((camera.opened, camera.closed, camera.frame), (1, 1, None))

    def test_a_busy_camera_is_reported_so_the_page_can_use_the_normal_one(self):
        self.assertEqual(self.get(self.serve(StandInCamera(fails=True)), "/frame")[0], 503)


class FinerFeelingTests(unittest.TestCase):
    def test_what_people_say_about_themselves(self):
        cases = {"I feel so lonely these days": "lonely", "main akeli mehsoos kar rahi hoon": "lonely", "بہت تنہائی ہے": "lonely",
                 "it was all my fault": "guilty", "mujhe jalan hoti hai": "jealous", "ghabrahat ho rahi hai": "nervous",
                 "مجھے بہت ٹینشن ہے": "stressed", "my grandmother passed away": "grieving", "دل ٹوٹ گیا": "hurt",
                 "I'm proud of my brother": "proud", "mujhe apni behen par fakhar hai": "proud", "my boss yelled and it was humiliating": "embarrassed"}
        for text, feeling in cases.items():
            with self.subTest(text=ascii(text)):
                self.assertEqual(feelings.named_feelings(text)[:1], [feeling])

    def test_denials_and_other_people_do_not_count(self):
        for text in ("I'm not lonely", "main akeli nahi hoon", "my sister is so nervous", "are you bored?", "tension mat lo",
                     "I live alone", "he was embarrassed", "my friend is jealous of me", "my phone died",
                     "stress and anxiety often cause bad dreams at night", "pait mein jalan ho rahi hai"):
            with self.subTest(text=text):
                self.assertEqual(feelings.named_feelings(text), [])

    def test_roman_urdu_loneliness_is_not_read_as_happiness(self):
        result = pipeline.analyze_text("yaar mujhe bohat tanhai mehsoos hoti hai hostel mein")
        self.assertEqual(result["top_emotion"], "sad")

    def test_a_feeling_never_contradicts_the_combined_emotion(self):
        self.assertIsNone(feelings.choose_feeling("happy", ["lonely"], ["disappointed"]))
        self.assertEqual(feelings.choose_feeling("sad", [], ["amused", "disappointed"])["name"], "disappointed")
        self.assertIsNone(feelings.choose_feeling(None, ["lonely"], []))

    def test_surprise_can_come_from_the_face(self):
        self.assertEqual(feelings.choose_feeling("neutral", [], [], 0.8), {"name": "surprised", "family": "neutral", "source": "face"})
        self.assertIsNone(feelings.choose_feeling("neutral", [], [], 0.4))
        self.assertIsNone(feelings.choose_feeling("sad", [], [], 0.9))

    def test_every_feeling_has_a_line_in_every_language(self):
        self.assertEqual(set(FEELING_LINES), set(PHRASES))
        self.assertEqual(set(FEELING_QUESTIONS), set(PHRASES))
        for language, lines in FEELING_LINES.items():
            self.assertEqual(set(lines), set(feelings.FEELINGS), language)
        self.assertLessEqual({f for f, _ in feelings.MODEL_FEELINGS.values()} | set(feelings.WORDS), set(feelings.FEELINGS))

    def test_the_reply_answers_the_feeling_once(self):
        lonely = {"name": "lonely", "source": "words"}
        first = generate_response_plan("I feel so lonely", "sad", "english", feeling=lonely)
        self.assertIn("lonely", first["response"])
        self.assertNotIn("what happened", first["response"].lower())
        again = generate_response_plan("still so lonely", "sad", "english", feeling=lonely,
                                       history=[{"text": "I feel so lonely", "emotion": "sad", **first}])
        self.assertNotEqual(again["response"], first["response"])

    def test_loneliness_behind_despair_is_answered(self):
        history = [{"text": "I can't go on", "emotion": "sad", "response": "...", "strategy": "crisis_comfort"}]
        for language, thanks in (("english", "Thank you for telling me."), ("urdu", "بتانے کا شکریہ۔"), ("roman_urdu", "Batane ka shukriya.")):
            with self.subTest(language=language):
                reply = generate_response_plan("no, I just feel so lonely", "sad", language, history,
                                               feeling={"name": "lonely", "source": "words"})
                self.assertEqual(reply["strategy"], "crisis_listen")
                self.assertEqual(reply["response"], f"{thanks} {FEELING_LINES[language]['lonely']} {FEELING_QUESTIONS[language]['lonely']}")

    def test_it_reaches_the_screen_and_the_language_model(self):
        with patch.dict(os.environ, {"ECHON_LLM_ENABLED": "0"}):
            result = pipeline.analyze_text_message("I feel so lonely these days")
        self.assertEqual(result["feeling"], {"name": "lonely", "family": "sad", "source": "words"})
        context = llm_responder.build_llm_context("x", {}, {}, None, {}, {}, "", {}, feeling={"name": "proud", "source": "model"})
        self.assertEqual((context["feeling"], context["feeling_named_by_user"]), ("proud", None))

    def test_speaking_of_ones_own_sorrow_is_heard_as_sadness(self):
        for text in ("اپنی اداسیوں کا سبب کیا سناؤں گی؟", "apni udasiyon ka sabab kya sunaun",
                     "What can I say about the reason for my sadness?"):
            with self.subTest(text=text), patch.dict(os.environ, {"ECHON_LLM_ENABLED": "0"}):
                result = pipeline.analyze_text_message(text)
                self.assertEqual(result["text_top_emotion"], "sad")
                # Not "good question, I can't look that up".
                self.assertNotEqual(result["response_strategy"], "answer_question")

    def test_somebody_elses_or_past_sorrow_is_not_the_users(self):
        from ml.feelings import names_own_sadness
        for text in ("us ne apni udasi ka bataya", "اس نے اپنی اداسی کا سبب بتایا", "meri udasi khatam ho gayi",
                     "my sadness is gone", "udasi wala gana laga do", "this movie is about sadness", "I have no sadness"):
            with self.subTest(text=text):
                self.assertFalse(names_own_sadness(text))
        self.assertTrue(names_own_sadness("meri udasi khatam nahi hoti"))

    def test_a_voice_message_gets_a_finer_feeling_too(self):
        quality = {"available": True, "reliability": 0.0, "pitch_available": False, "duration_seconds": 2.0, "quality_flags": []}
        stages = defaultdict(lambda: None, segments=[])
        spoken = ("I feel so lonely these days", "en", 0.9, stages, 0.1)
        with patch.dict(os.environ, {"ECHON_LLM_ENABLED": "0"}), \
                patch.object(pipeline, "assess_audio_quality", return_value=quality), \
                patch.object(pipeline, "analyze_audio_branch", return_value=({}, 0.0)), \
                patch.object(pipeline, "compute_vocal_profile", return_value={}), \
                patch.object(pipeline, "transcribe_branch", return_value=spoken):
            result = pipeline.analyze("clip.wav")
        self.assertEqual(result["feeling"]["name"], "lonely")
        self.assertIn("lonely", result["response"])

    def test_the_page_may_send_how_surprised_a_face_looks(self):
        face = {"emotions": dict.fromkeys(("angry", "disgust", "fearful", "happy", "sad"), 0.0) | {"neutral": 1.0},
                "coverage": 1, "frames": 20}
        self.assertEqual(main.validate_face(face)["surprise"], 0.0)  # older pages do not send it
        self.assertEqual(main.validate_face({**face, "surprise": 0.7})["surprise"], 0.7)
        for bad in (1.2, -0.1, "0.5", True, float("nan")):
            with self.assertRaises(ValueError):
                main.validate_face({**face, "surprise": bad})


if __name__ == "__main__":
    unittest.main()
