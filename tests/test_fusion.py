import unittest

from ml.fusion import analyze_conflict, fuse_predictions


class FusionTests(unittest.TestCase):
    def test_diagnostic_contributions_match_fused_scores(self):
        result = fuse_predictions(
            {
                "angry": 0.2,
                "disgust": 0.1,
                "fearful": 0.3,
                "happy": 0.1,
                "neutral": 0.2,
                "sad": 0.1,
            },
            {
                "angry": 0.1,
                "disgust": 0.1,
                "fearful": 0.1,
                "happy": 0.1,
                "neutral": 0.5,
                "sad": 0.1,
            },
            audio_reliability=1.0,
        )
        diagnostic = result["fusion_diagnostic"]
        self.assertEqual(diagnostic["raw_weights"]["audio"], 0.6)
        self.assertEqual(diagnostic["raw_weights"]["text"], 0.4)
        self.assertAlmostEqual(diagnostic["normalized_weights"]["audio"], 0.6)
        self.assertAlmostEqual(diagnostic["normalized_weights"]["text"], 0.4)

        for emotion in ("angry", "disgust", "fearful", "happy", "neutral", "sad"):
            combined = (
                diagnostic["audio_contributions"][emotion]
                + diagnostic["text_contributions"][emotion]
            )
            self.assertAlmostEqual(combined, diagnostic["fused_scores"][emotion])
            self.assertAlmostEqual(combined, result["fused_emotions"][emotion])

        self.assertAlmostEqual(sum(diagnostic["fused_scores"].values()), 1.0)
        self.assertEqual(result["final_emotion"], diagnostic["highest"]["emotion"])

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

    def test_diagnostic_quality_reliability_reweights_audio_and_text(self):
        result = fuse_predictions(
            {"angry": 1.0},
            {"neutral": 1.0},
            audio_reliability=0.5,
        )
        diagnostic = result["fusion_diagnostic"]
        self.assertAlmostEqual(diagnostic["raw_weights"]["audio"], 0.3)
        self.assertAlmostEqual(diagnostic["raw_weights"]["text"], 0.4)
        self.assertAlmostEqual(diagnostic["normalized_weights"]["audio"], 3.0 / 7.0)
        self.assertAlmostEqual(diagnostic["normalized_weights"]["text"], 4.0 / 7.0)
        self.assertAlmostEqual(
            diagnostic["normalized_weights"]["audio"]
            + diagnostic["normalized_weights"]["text"],
            1.0,
        )

    def test_diagnostic_marks_missing_audio_as_unavailable(self):
        result = fuse_predictions(
            {},
            {"neutral": 1.0},
            audio_reliability=0.0,
        )
        diagnostic = result["fusion_diagnostic"]
        self.assertFalse(diagnostic["available"]["audio"])
        self.assertTrue(diagnostic["available"]["text"])
        self.assertIsNone(diagnostic["audio_scores"])
        self.assertIsNone(diagnostic["audio_contributions"]["neutral"])
        self.assertEqual(diagnostic["normalized_weights"]["audio"], 0.0)
        self.assertEqual(diagnostic["normalized_weights"]["text"], 1.0)


if __name__ == "__main__":
    unittest.main()
