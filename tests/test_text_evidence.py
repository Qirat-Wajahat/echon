"""Text-emotion evidence gating with the real classifier (loads the model)."""

import unittest

from ml.dialogue import detect_dialogue_act
from ml.text_emotion import analyze_text


def read(text, history=None):
    return analyze_text(text, dialogue=detect_dialogue_act(text, history))


class EvidenceTests(unittest.TestCase):
    def test_reported_agreement_is_not_happy(self):
        result = read("hm mujha bhi ya hi lagta ha")
        self.assertEqual(result["language"], "roman_urdu")
        self.assertNotEqual(result["top_emotion"], "happy")

    def test_short_acknowledgment_is_not_happy(self):
        for text in ("Acha.", "اچھا۔", "ok thanks"):
            self.assertEqual(read(text)["top_emotion"], "neutral", text)

    def test_disagreement_without_anger_is_not_angry(self):
        result = read("no I don't think so")
        self.assertEqual(result["top_emotion"], "neutral")
        self.assertIn("disagreement", result["signals"])

    def test_disagreement_with_anger_words_stays_angry(self):
        self.assertEqual(read("I am furious, no I don't agree")["top_emotion"], "angry")

    def test_real_amusement_and_gratitude_stay_happy(self):
        self.assertEqual(read("haha that was so funny")["top_emotion"], "happy")
        self.assertEqual(read("Thank you so much, this honestly made my whole week")["top_emotion"], "happy")

    def test_plain_tiredness_is_a_state_not_sadness(self):
        result = read("I'm so tired today.")
        self.assertEqual(result["top_emotion"], "neutral")
        self.assertEqual(result["evidence"], "physical_state")
        self.assertTrue(result["uncertain"])

    def test_emotional_exhaustion_keeps_its_emotion(self):
        self.assertEqual(read("I'm tired of everything")["top_emotion"], "sad")

    def test_raw_labels_are_exposed_for_diagnostics(self):
        labels = read("I finally got the internship, I'm so happy!")["model_labels"]
        self.assertTrue(labels and {"label", "score"} <= set(labels[0]))

    def test_hindi_never_reaches_the_classifier(self):
        result = read("मुझे भी यही लगता है")
        self.assertEqual(result["language"], "unsupported")
        self.assertIsNone(result["top_emotion"])


if __name__ == "__main__":
    unittest.main()
