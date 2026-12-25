"""Face signal, ECHON's speaking voice, the voice model, and safety replies."""

import asyncio
import io
import json
import re
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

from ml import fusion, llm_responder, speaking_voice, voice_embedding  # noqa: E402
from ml.responses import (CRISIS_RESOURCE, PHRASES, detect_crisis, generate_response_plan,  # noqa: E402
                          recent_crisis)

LABELS = fusion.SHARED_LABELS


def reading(**scores):
    rest = (1 - sum(scores.values())) / (6 - len(scores))
    return {label: scores.get(label, rest) for label in LABELS}


class FaceFusionTests(unittest.TestCase):
    def test_without_a_camera_nothing_changes(self):
        voice, text = reading(sad=0.6), reading(happy=0.7)
        plain = fusion.fuse_predictions(voice, text, 0.8)
        self.assertEqual(plain, fusion.fuse_predictions(voice, text, 0.8, None))
        self.assertNotIn("face_top_emotion", plain)
        # A face that was never visible is the same as no camera.
        self.assertEqual(plain, fusion.fuse_predictions(voice, text, 0.8, reading(angry=0.9), 0.0))

    def test_a_face_cannot_outvote_words_and_voice_that_agree(self):
        result = fusion.fuse_predictions(reading(sad=0.6), reading(sad=0.7), 1.0, reading(happy=0.95), 1.0)
        self.assertEqual(result["final_emotion"], "sad")
        self.assertFalse(result["face_agrees"])

    def test_the_face_is_the_weakest_signal(self):
        weights = fusion.fuse_predictions(reading(sad=0.5), reading(sad=0.5), 1.0, reading(sad=0.5), 1.0)["fusion_weights"]
        self.assertLess(weights["face"], min(weights["audio"], weights["text"]))
        self.assertAlmostEqual(sum(weights.values()), 1.0, places=2)

    def test_scores_stay_a_distribution_with_three_signals(self):
        fused = fusion.fuse_predictions(reading(sad=0.4), reading(angry=0.4), 0.7, reading(fearful=0.5), 0.6)
        self.assertAlmostEqual(sum(fused["fused_emotions"].values()), 1.0, places=3)


class FaceInputTests(unittest.TestCase):
    good = {"emotions": reading(happy=0.8), "frames": 20, "coverage": 0.9}

    def parse(self, value):
        import main
        return main.parse_face(json.dumps(value))

    def test_a_summary_is_accepted_and_missing_is_fine(self):
        import main
        self.assertEqual(self.parse(self.good)["frames"], 20)
        self.assertIsNone(main.parse_face(None))
        self.assertIsNone(main.parse_face(""))

    def test_anything_else_is_rejected(self):
        bad = [[], "face", {}, {**self.good, "coverage": 2}, {**self.good, "frames": -1},
               {**self.good, "frames": True}, {**self.good, "emotions": {"happy": 1.0}},
               {**self.good, "emotions": {**reading(happy=0.8), "sad": 9}},
               {**self.good, "emotions": {**reading(happy=0.8), "sad": "x"}},
               {**self.good, "emotions": {**reading(happy=0.8), "bored": 0.1}}]
        for value in bad:
            with self.subTest(value=str(value)[:60]), self.assertRaisesRegex(ValueError, "invalid_face"):
                self.parse(value)
        import main
        for raw in ("not json", "NaN", '{"emotions": NaN}', "x" * (main.MAX_FACE_BYTES + 1)):
            with self.subTest(raw=raw[:20]), self.assertRaisesRegex(ValueError, "invalid_face"):
                main.parse_face(raw)

    def test_pictures_are_never_part_of_a_request(self):
        source = (ROOT / "frontend" / "js" / "face.js").read_text(encoding="utf-8")
        for call in ("toDataURL", "toBlob", "MediaRecorder", "XMLHttpRequest", "WebSocket", "sendBeacon", "RTCPeer",
                     "method:", "body:"):
            self.assertNotIn(call, source)
        # It only ever asks: this computer's infrared helper, and ECHON's own files.
        self.assertIn('const INFRARED = "http://127.0.0.1:8766";', source)
        self.assertEqual(set(re.findall(r"fetch\(([^,)]+)", source)),
                         {"`${INFRARED}/status`", "`${INFRARED}/frame`", "`${INFRARED}/stop`", 'new URL("js/face-model.json"'})


class BrowserFaceModelTests(unittest.TestCase):
    """The browser must compute what the model was trained on."""

    def test_javascript_matches_python(self):
        model_path = ROOT / "frontend" / "js" / "face-model.json"
        model = json.loads(model_path.read_text(encoding="utf-8"))
        rng = np.random.default_rng(4)
        landmarks = rng.random((478, 3))
        shapes = {name: float(v) for name, v in zip(model["features"], rng.random(len(model["features"])))}
        script = f"""
          global.window = {{}}; global.document = {{ baseURI: "http://localhost/" }};
          require({json.dumps(str(ROOT / 'frontend' / 'js' / 'face.js'))});
          const model = require({json.dumps(str(model_path))});
          const input = JSON.parse(require("fs").readFileSync(0, "utf8"));
          console.log(JSON.stringify(window.EchonFace._test.classify(model, input.shapes, input.landmarks, 640, 480)));
        """
        payload = json.dumps({"shapes": shapes, "landmarks": [dict(zip("xyz", p)) for p in landmarks.tolist()]})
        done = subprocess.run(["node", "-e", script], input=payload, capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)
        browser = json.loads(done.stdout)

        points = landmarks * [640, 480, 640]
        left, right = points[33], points[263]
        unit = np.linalg.norm(right - left)
        x_axis = (right - left) / unit
        down = points[2] - points[168]
        y_axis = down - x_axis * down.dot(x_axis)
        y_axis /= np.linalg.norm(y_axis)
        axes = np.stack([x_axis, y_axis, np.cross(x_axis, y_axis)])
        x = np.concatenate([[shapes[n] for n in model["features"]],
                            ((points[model["points"]] - (left + right) / 2) @ axes.T / unit).reshape(-1)])
        x = (x - model["mean"]) / np.array(model["scale"])
        for depth, layer in enumerate(model["layers"]):
            x = x @ np.array(layer["weights"]) + layer["bias"]
            x = np.maximum(0, x) if depth < len(model["layers"]) - 1 else x
        x = np.exp((x - x.max()) / model["temperature"])
        expected = {label: 0.0 for label in LABELS}
        for label, value in zip(model["labels"], x / x.sum()):
            expected[model["merge"].get(label, label)] += value
        for label in LABELS:
            self.assertAlmostEqual(browser[label], expected[label], places=5)


class VoiceModelTests(unittest.TestCase):
    def test_saved_model_reads_any_embedding(self):
        from ml.voice_emotion import VoiceEmotionModel
        model = VoiceEmotionModel()
        scores = model.scores(np.random.default_rng(0).normal(size=(3, voice_embedding.EMBEDDING_SIZE)))
        self.assertEqual(scores.shape, (3, 6))
        np.testing.assert_allclose(scores.sum(axis=1), 1.0, rtol=1e-5)
        self.assertIn("unseen speakers", model.info["evaluation"])

    def test_long_recordings_are_read_in_full(self):
        rate = voice_embedding.SAMPLE_RATE
        audio = np.arange(20 * rate, dtype=np.float32)
        parts = voice_embedding.windows(audio)
        self.assertTrue(all(len(p) == voice_embedding.WINDOW_SECONDS * rate for p in parts))
        self.assertEqual((parts[0][0], parts[-1][-1]), (audio[0], audio[-1]))
        for before, after in zip(parts, parts[1:]):
            self.assertLessEqual(after[0], before[-1] + 1)
        self.assertEqual(len(voice_embedding.windows(audio[: 2 * rate])), 1)

    def test_microphone_volume_does_not_matter(self):
        tone = np.sin(np.linspace(0, 900, 16000)).astype(np.float32)
        np.testing.assert_allclose(voice_embedding.normalize_level(tone * 0.02),
                                   voice_embedding.normalize_level(tone * 0.7), atol=1e-5)
        self.assertEqual(float(np.abs(voice_embedding.normalize_level(np.zeros(10))).max()), 0.0)


class SpeakingVoiceTests(unittest.TestCase):
    def test_each_script_gets_its_own_voice(self):
        runs = speaking_voice.script_runs("مجھے presentation دینی ہے۔")
        self.assertEqual([script for script, _ in runs], ["ur", "en", "ur"])

    def test_symbols_and_emoji_are_not_read_aloud(self):
        self.assertEqual(speaking_voice.speakable("**Yay** 🎉 you did it"), "Yay you did it")
        self.assertEqual(speaking_voice.prepare("🎉 ...", "english"), [])

    def test_roman_urdu_is_spoken_as_urdu(self):
        runs = speaking_voice.prepare("aap kaise hain", "roman_urdu")
        self.assertEqual({script for script, _ in runs}, {"ur"})

    def endpoint(self, **patches):
        import main
        gone = patches.pop("gone", False)

        async def is_disconnected():
            return gone
        request = SimpleNamespace(state=SimpleNamespace(request_id="r"), is_disconnected=is_disconnected)
        payload = main.SpeakRequest(text=patches.pop("text", "hello"), language="english", mood="sad")
        with mock.patch.multiple(main.speaking_voice, **patches):
            return asyncio.run(main.speak(request, payload))

    def test_endpoint_answers_with_audio_or_a_clear_error(self):
        ready = mock.Mock(return_value={"enabled": True})
        ok = self.endpoint(voice_status=ready, speak=mock.Mock(return_value=b"RIFF"))
        self.assertEqual((ok.status_code, ok.media_type), (200, "audio/wav"))
        off = self.endpoint(voice_status=mock.Mock(return_value={"enabled": False}))
        self.assertEqual(off.status_code, 503)
        broken = self.endpoint(voice_status=ready, speak=mock.Mock(side_effect=RuntimeError("private detail")))
        self.assertEqual(broken.status_code, 500)
        self.assertNotIn(b"private detail", broken.body)
        self.assertEqual(self.endpoint(text="  ", voice_status=ready).status_code, 422)

    def test_a_broken_voice_does_not_stop_the_server_starting(self):
        with mock.patch.object(speaking_voice, "voice_status", return_value={"enabled": True}), \
                mock.patch.object(speaking_voice, "speak", side_effect=RuntimeError("bad model")), \
                self.assertLogs("echon.speech", "ERROR"):
            speaking_voice.warm_up()

    def test_a_reply_nobody_waits_for_is_not_synthesised(self):
        speak = mock.Mock(return_value=b"RIFF")
        self.endpoint(gone=True, voice_status=mock.Mock(return_value={"enabled": True}), speak=speak)
        speak.assert_not_called()

    def test_echon_speaks_of_itself_in_one_gender(self):
        for language, bank in PHRASES.items():
            # In jokes, other people speak.
            text = json.dumps({k: v for k, v in bank.items() if "joke" not in k}, ensure_ascii=False)
            with self.subTest(language=language):
                self.assertNotRegex(text, r"(تا|رہا) ہوں|\b\w+ta hoon\b|\braha hoon\b|سمجھ گیا|\bsamajh gaya\b")


class RomanSpeechTests(unittest.TestCase):
    def routes(self, text, mixed=True):
        from ml.roman_speech import routes
        return routes(text, mixed)

    def test_shared_spellings_follow_their_neighbours(self):
        self.assertEqual(self.routes("Do you want to go?"), [("en", "Do you want to go?")])
        self.assertEqual([r for r, _ in self.routes("chai pi ke so jao, so what?")], ["ur", "en"])
        self.assertEqual([r for r, _ in self.routes("Do din baad exam hai")], ["ur", "en", "ur"])

    def test_unknown_words_are_sounded_out_not_read_as_english(self):
        from ml.roman_speech import sound_out
        self.assertEqual(self.routes("khichdi", mixed=False)[0][0], "ipa")
        self.assertEqual(sound_out("khichdi").replace("ˈ", ""), "kʰɪʧdiː")

    def test_one_voice_reads_the_whole_reply(self):
        self.assertEqual(speaking_voice.voice_for(speaking_voice.prepare("Presentation کیسی گئی؟", "code_switched")), "ur")
        self.assertEqual(speaking_voice.voice_for(speaking_voice.prepare("How was it, yaar? Tell me everything", "code_switched_roman")), "en")


class NotTalkingTests(unittest.TestCase):
    def test_being_ignored_is_not_a_request_to_chat(self):
        from ml.dialogue import detect_dialogue_act
        def intent(text):
            return detect_dialogue_act(text, None)["intent_detail"]["intent"]
        for text in ("mera dost mujh se baat nahi kar raha, bohat bura lag raha hai", "she won't talk to me anymore",
                     "nobody talks to me", "وہ مجھ سے بات نہیں کر رہی"):
            with self.subTest(text=ascii(text)):
                self.assertNotEqual(intent(text), "companionship")
        for text in ("can you talk to me", "mujh se baat karo", "مجھ سے بات کرو", "just chat with me"):
            with self.subTest(text=ascii(text)):
                self.assertEqual(intent(text), "companionship")


class GoodNewsTests(unittest.TestCase):
    def test_happy_surprise_is_happy_but_plain_surprise_is_not(self):
        from ml.text_emotion import _group_scores
        ratios = {"surprise": 2.0, "neutral": 0.6, "joy": 0.8}
        glad, plain = _group_scores(ratios, good_news=True), _group_scores(ratios)
        self.assertEqual(max(glad, key=glad.get), "happy")
        self.assertEqual(max(plain, key=plain.get), "neutral")


class EverydayNewsTests(unittest.TestCase):
    def intent(self, text):
        from ml.dialogue import detect_dialogue_act
        return detect_dialogue_act(text, None)["intent_detail"]["intent"]

    def test_finishing_something_is_good_news_but_not_yet_is_not(self):
        for text in ("I finally finished my project after two weeks", "I passed my exam", "we completed our final report"):
            with self.subTest(text=text):
                self.assertEqual(self.intent(text), "good_news")
        for text in ("I haven't finished my project", "I have not passed yet", "I still haven't got a job"):
            with self.subTest(text=text):
                self.assertNotEqual(self.intent(text), "good_news")

    def test_a_trip_is_not_a_deadline(self):
        from ml.responses import detect_response_intent
        self.assertEqual(detect_response_intent("we are planning a trip to Hunza"), "general")
        self.assertEqual(detect_response_intent("I need to plan my week"), "planning")

    def test_echon_does_not_ask_what_was_just_said(self):
        for language, bank in PHRASES.items():
            with self.subTest(language=language):
                self.assertNotRegex(" ".join(bank["ask"]["neutral"]), r"on your mind|chal raha|چل رہا")


class ListeningTests(unittest.TestCase):
    def test_completely_is_not_a_yes(self):
        from ml.dialogue import detect_dialogue_act
        for text, agrees in (("aaj viva tha aur main bilkul blank ho gayi", False), ("main bilkul akeli hoon", False),
                             ("haan bilkul", True), ("bilkul theek", True), ("بالکل", True), ("yeh bilkul sahi hai", True)):
            with self.subTest(text=ascii(text)):
                self.assertEqual(detect_dialogue_act(text, None)["act"] == "agreement", agrees)

    def test_tips_are_held_back_until_someone_asks(self):
        from ml.llm_responder import listening_note
        hurt = listening_note({"intent": "support", "words_express_distress": True, "response_strategy": "reflect_explore"})
        self.assertIn("give none", hurt)
        self.assertIn("exact thing that happened", hurt)
        self.assertEqual(listening_note({"intent": "advice", "words_express_distress": True}), "")
        self.assertEqual(listening_note({"intent": "casual", "is_question": True}), "")
        self.assertEqual(listening_note({"intent": "support", "response_strategy": "comfort_offer"}), "")

    def test_urdu_jokes_are_hand_written_and_do_not_repeat(self):
        from ml.dialogue import detect_dialogue_act
        from ml.responses import generate_response_plan
        from ml import llm_responder
        history = []
        for _ in range(6):
            plan = generate_response_plan("koi joke sunao", "neutral", "roman_urdu", history=history,
                                          dialogue=detect_dialogue_act("koi joke sunao", history))
            self.assertEqual(plan["strategy"], "joke")
            self.assertNotIn(plan["response"], [turn["response"] for turn in history])
            result = llm_responder._generate_reply({"reply_language": "roman_urdu"}, plan, history, client=mock.Mock())
            self.assertEqual((result["source"], result["llm_error"]), ("planner", None))
            history.append({"text": "koi joke sunao", "emotion": "neutral", **plan})


class RomanAdapterTests(unittest.TestCase):
    def test_only_roman_text_uses_it(self):
        from ml import text_emotion
        self.assertFalse(text_emotion.uses_adapter("I am happy", "english"))
        self.assertFalse(text_emotion.uses_adapter("میں خوش ہوں", "urdu"))
        self.assertFalse(text_emotion.uses_adapter("میں happy ہوں", "code_switched"))


SAFE_WORDS = ["this exam is killing me", "I'm dying of laughter", "I cut myself shaving", "I'm dead lol",
              "I don't want to wake up early", "mar gayi hans hans ke", "I can't live without chai", "I killed it today"]
RISK_WORDS = ["I want to end my life", "I’m tired of living", "everyone would be better off without me",
              "mera jeene ka dil nahi karta", "میں مرنا چاہتی ہوں", "kash main mar jaun", "my friend wants to kill himself"]


class SafetyTests(unittest.TestCase):
    def reply(self, text, history=None, language="english"):
        return generate_response_plan(text, "sad", language, history)

    def test_real_risk_is_noticed_and_figures_of_speech_are_not(self):
        for text in RISK_WORDS:
            with self.subTest(text=ascii(text)):
                self.assertTrue(detect_crisis(text))
        for text in SAFE_WORDS:
            with self.subTest(text=text):
                self.assertFalse(detect_crisis(text))

    def test_every_language_points_to_emergency_help(self):
        for language in PHRASES:
            with self.subTest(language=language):
                reply = self.reply("I want to end my life", language=language)["response"]
                self.assertIn("1122", reply)
                self.assertIn(CRISIS_RESOURCE[language], reply)
                self.assertLessEqual(len(reply), speaking_voice.MAX_CHARS)

    def test_despair_is_comforted_before_anything_else(self):
        cases = {"english": "Honestly, I feel like I can't go on anymore", "urdu": "اب اور نہیں ہوتا",
                 "roman_urdu": "ab aur nahi hota", "code_switched_roman": "life se tang aa gayi hoon",
                 "code_switched": "میں life سے tired ہوں، ہمت نہیں رہی"}
        for language, text in cases.items():
            with self.subTest(language=language):
                reply = self.reply(text, language=language)
                self.assertEqual(reply["strategy"], "crisis_comfort")
                self.assertNotRegex(reply["response"], r"1122|emergency|ایمرجنسی")
                self.assertRegex(reply["response"], r"sorry|afsos|افسوس")

    def test_ordinary_sadness_never_becomes_an_alarm(self):
        for text in ("I'm really sad today", "I failed my exam and I feel awful", "my cat died yesterday", "I cried all night",
                     "mera dil bohat udaas hai", "آج بہت اداس ہوں", "I can't go on a trip this year", "I'm tired",
                     "mujh se yeh sawal nahi ho raha", "garmi bardasht nahi hoti", "what's the point of this meeting"):
            with self.subTest(text=ascii(text)):
                reply = self.reply(text)
                self.assertFalse(reply["strategy"].startswith("crisis"))
                self.assertNotIn("1122", reply["response"])

    def test_the_answer_decides_what_happens_next(self):
        text = "I can't go on anymore"
        history = [{"text": text, "emotion": "sad", **self.reply(text)}]
        for answer in ("no, I'm just tired of everything", "everything is too much", "nahi, bas thak gayi hoon", "نہیں"):
            with self.subTest(answer=ascii(answer)):
                self.assertEqual(self.reply(answer, history)["strategy"], "crisis_listen")
        for answer in ("both", "yes", "sometimes I have those thoughts", "I don't know", "haan, khayal aate hain", "I want to die"):
            with self.subTest(answer=ascii(answer)):
                reply = self.reply(answer, history)
                self.assertEqual(reply["strategy"], "crisis")
                self.assertIn("1122", reply["response"])
        self.assertEqual(self.reply(text, history)["strategy"], "crisis_stay")  # not asked twice

    def test_no_is_never_answered_with_small_talk(self):
        first = self.reply("I want to end my life")
        history = [{"text": "I want to end my life", "emotion": "sad", **first}]
        for answer in ("no", "not really", "I don't know", "nahi", "نہیں"):
            with self.subTest(answer=ascii(answer)):
                second = self.reply(answer, history)
                self.assertEqual(second["strategy"], "crisis")
                self.assertIn("1122", second["response"])
                self.assertNotEqual(second["response"], first["response"])
        self.assertEqual(self.reply("yes I'm safe", history)["strategy"], "crisis_checkin")

    def test_the_same_safety_words_are_not_repeated(self):
        history, seen = [], set()
        for _ in range(2):
            plan = self.reply("I want to die", history)
            history.append({"text": "I want to die", "emotion": "sad", **plan})
            seen.add(plan["response"])
        self.assertEqual(len(seen), 2)

    def test_worry_about_a_friend_gets_help_for_helping(self):
        reply = self.reply("my friend wants to kill himself")
        self.assertEqual(reply["strategy"], "crisis")
        self.assertIn("ask them", reply["response"])

    def test_the_chat_stays_gentle_afterwards(self):
        history = [{"text": "x", "response": "y", "strategy": "crisis"}, {"text": "ok", "response": "z", "strategy": None}]
        self.assertTrue(recent_crisis(history))
        self.assertFalse(recent_crisis(history[1:]))
        self.assertLessEqual({"crisis", "crisis_checkin", "crisis_comfort", "crisis_listen", "crisis_stay"},
                             llm_responder.NEVER_LLM)


class ReplyContextTests(unittest.TestCase):
    def context(self, face, history=None):
        fused = fusion.fuse_predictions({}, reading(sad=0.5), 0.0, face, 1.0)
        return llm_responder.build_llm_context("hello", {"response_language": "english"}, None, None, fused, {},
                                               "general", {"strategy": "x"}, history=history)

    def test_only_a_clear_face_is_mentioned_to_the_reply_model(self):
        clear = self.context(reading(happy=0.8))
        self.assertEqual((clear["face_expression"], clear["face_differs"]), ("happy", True))
        self.assertIsNone(self.context(reading(happy=0.3))["face_expression"])
        self.assertIsNone(self.context(None)["face_expression"])

    def test_the_prompt_teaches_validation_and_honesty(self):
        prompt = " ".join(llm_responder.SYSTEM_PROMPT.split())
        for phrase in ("Feeling understood comes before fixing", "ask whether they want ideas or just want to talk",
                       "never comment on how they look", "a computer program, not a person", "no jokes"):
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, prompt)
        # Groq's free tier allows 8,000 tokens a minute.
        self.assertLess(len(llm_responder.SYSTEM_PROMPT), 9500)


if __name__ == "__main__":
    unittest.main()
