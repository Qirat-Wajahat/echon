import unittest

from ml.fusion import analyze_conflict, fuse_predictions


class FusionTests(unittest.TestCase):
    def test_agreement(self):
        result = fuse_predictions({"happy": 0.9}, {"happy": 0.8})
        self.assertTrue(result["signal_agreement"])
        self.assertEqual(result["conflict_type"], "none")
        self.assertEqual(result["conflict_strength"], 0.0)

    def test_disagreement_has_strength(self):
        result = fuse_predictions({"sad": 0.9}, {"happy": 0.8})
        self.assertFalse(result["signal_agreement"])
        self.assertEqual(result["conflict_type"], "voice_text_disagreement")
        self.assertGreater(result["conflict_strength"], 0)

    def test_unreliable_audio_is_not_called_a_conflict(self):
        result = analyze_conflict({"sad": 0.9}, {"happy": 0.8}, audio_reliability=0)
        self.assertIsNone(result["signal_agreement"])
        self.assertEqual(result["conflict_type"], "audio_unreliable")
        self.assertIsNone(result["conflict_strength"])

    def test_missing_modalities(self):
        self.assertEqual(fuse_predictions({}, {"happy": 1})["conflict_type"], "audio_missing")
        self.assertEqual(fuse_predictions({"sad": 1}, {})["conflict_type"], "text_missing")

    def test_low_confidence_disagreement_is_weaker(self):
        strong = fuse_predictions({"sad": 0.95}, {"happy": 0.95})
        weak = fuse_predictions({"sad": 0.55}, {"happy": 0.55})
        self.assertGreater(strong["conflict_strength"], weak["conflict_strength"])


if __name__ == "__main__":
    unittest.main()
