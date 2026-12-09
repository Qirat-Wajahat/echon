import unittest

from ml.text_emotion import detect_response_intent, detect_text_language, generate_response


class MultilingualResponseTests(unittest.TestCase):
    def test_mixed_script_is_code_switched(self):
        text = "right now I'm working on my laptop, اور میں سوچ رہی تھی"
        self.assertEqual(detect_text_language(text), "code_switched")

    def test_planning_response_preserves_code_switching(self):
        text = "right now I'm working on my laptop, اور میں سوچ رہی تھی"
        self.assertEqual(detect_response_intent(text), "planning")
        response = generate_response(text, "neutral", "code_switched")
        self.assertIn("deadline", response)
        self.assertIn("شروع", response)
        self.assertRegex(response, r"[A-Za-z]")

    def test_urdu_response_uses_urdu_template(self):
        response = generate_response("میں کام کے بارے میں سوچ رہی ہوں", "neutral", "urdu")
        self.assertIn("آخری تاریخ", response)


if __name__ == "__main__":
    unittest.main()
