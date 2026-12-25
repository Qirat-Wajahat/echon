import unittest

from ml.roman_urdu import AMBIGUOUS
from ml.text_emotion import (
    TEXT_LANGUAGES,
    analyze_text,
    detect_text_language,
    identify_language,
    prepare_for_classifier,
)
from ml.urdu_text import normalize_urdu


class LanguageIdentificationTests(unittest.TestCase):
    def test_devanagari_is_unsupported(self):
        self.assertEqual(detect_text_language("मुझे बहुत गुस्सा आ रहा है"), "unsupported")

    def test_urdu_script_is_urdu(self):
        self.assertEqual(detect_text_language("مجھے اپنی امی کی بہت یاد آ رہی ہے"), "urdu")

    def test_roman_urdu_is_supported(self):
        self.assertEqual(detect_text_language("Is waqt main ghar par hoon"), "roman_urdu")

    def test_english_with_ambiguous_words(self):
        self.assertEqual(detect_text_language("Main road is closed today"), "english")

    def test_roman_urdu_with_english_loanwords_stays_roman_urdu(self):
        self.assertEqual(detect_text_language("Kitchen mein har taraf cockroach thay"), "roman_urdu")

    def test_whisper_hi_hint_does_not_override_urdu_script(self):
        result = identify_language("میں گھر جا رہا ہوں", whisper_language="hi")
        self.assertEqual(result["language"], "urdu")
        self.assertEqual(result["response_language"], "urdu")

    def test_empty_text_with_hi_hint_is_uncertain_not_urdu(self):
        from ml.language_id import identify_language
        self.assertEqual(identify_language("", whisper_language="hi")["language"], "uncertain")

    def test_devanagari_is_not_sent_to_the_emotion_classifier(self):
        from unittest.mock import patch
        with patch("ml.text_emotion.text_classifier") as classifier:
            result = analyze_text("मुझे बहुत गुस्सा आ रहा है")
        self.assertEqual(result["language"], "unsupported")
        self.assertEqual(result["emotions"], {})
        classifier.assert_not_called()

    def test_supported_language_set_is_closed(self):
        self.assertEqual(TEXT_LANGUAGES, ("english", "urdu", "roman_urdu", "code_switched"))

    def test_english_and_urdu_script_make_code_switching(self):
        self.assertEqual(detect_text_language("I don't know کیوں، آج low feel ہو رہا ہے"),
                         "code_switched")

    def test_urdu_script_with_english_is_code_switched(self):
        self.assertEqual(detect_text_language("دل بہت اداس ہے I just want to be alone"), "code_switched")

    def test_urdu_script_with_english_loanword_is_code_switched(self):
        self.assertEqual(
            detect_text_language("میں اپنے Parents سے disappointed ہوں"),
            "code_switched",
        )

    def test_unmarked_latin_uses_only_a_supported_whisper_hint(self):
        self.assertEqual(detect_text_language("Kia scene", whisper_language="ur"), "roman_urdu")
        # A Whisper "hi" hint is ignored: it gives the same label as no hint.
        for text in ("Okay.", "Kia scene", "Hmm, scene", "Main road is closed today"):
            self.assertEqual(detect_text_language(text, whisper_language="hi"),
                             detect_text_language(text))
        self.assertEqual(detect_text_language("Okay.", whisper_language="hi"), "english")

    def test_a_short_english_sentence_is_never_roman_urdu(self):
        for hint in ("ur", "en", None):
            with self.subTest(hint=hint):
                self.assertEqual(identify_language("Let's talk freely.", hint)["response_language"], "english")


class TextPreparationTests(unittest.TestCase):
    def test_code_switched_keeps_ambiguous_english_words(self):
        prepared = prepare_for_classifier("I am so angry the bus is late یار", "code_switched")
        for word in ("the", "is"):
            self.assertIn(word, AMBIGUOUS)
            self.assertIn(word, prepared.split())
        self.assertIn("یار", prepared)

    def test_arabic_letter_variants_normalize_to_urdu(self):
        self.assertEqual(normalize_urdu("كيا"), "کیا")
        self.assertEqual(normalize_urdu("مُجھے"), "مجھے")


class PhraseLevelLanguageTests(unittest.TestCase):
    def test_user_example_is_mixed_with_per_sentence_labels(self):
        from ml.language_id import identify_language
        result = identify_language(
            "I am OK. And I will work on it. لیکن آج کا دن بہت hectic تھا۔ ان شاء اللہ کل سب ٹھیک ہوگا۔")
        self.assertEqual(result["language"], "code_switched")
        self.assertEqual(result["response_language"], "code_switched")
        self.assertEqual([s["language"] for s in result["segments"]],
                         ["english", "english", "code_switched", "urdu"])

    def test_contrast_clauses_are_split(self):
        from ml.language_id import split_clauses
        self.assertEqual(split_clauses("Hopefully it gets better, but right now I feel drained."),
                         ["Hopefully it gets better", "but right now I feel drained."])

    def test_unmarked_short_message_takes_no_side(self):
        from ml.language_id import identify_language
        self.assertEqual(identify_language("Okay.")["language"], "english")

    def test_devanagari_has_no_supported_response_language(self):
        from ml.language_id import identify_language
        self.assertEqual(identify_language("मुझे डर लग रहा है")["response_language"], "unsupported")


if __name__ == "__main__":
    unittest.main()
