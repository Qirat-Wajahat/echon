import unittest

from ml.roman_urdu import AMBIGUOUS, transliterate_to_urdu
from ml.text_emotion import detect_text_language, prepare_for_classifier
from ml.urdu_text import normalize_urdu


class LanguageIdentificationTests(unittest.TestCase):
    def test_devanagari_is_hindi_not_english(self):
        self.assertEqual(detect_text_language("मुझे बहुत गुस्सा आ रहा है"), "hindi")

    def test_urdu_script_is_urdu(self):
        self.assertEqual(detect_text_language("مجھے اپنی امی کی بہت یاد آ رہی ہے"), "urdu")

    def test_roman_urdu_with_ambiguous_words(self):
        # "is" (this) and "main" (I) must not make this English or code-switched.
        self.assertEqual(detect_text_language("Is waqt main ghar par hoon"), "roman_urdu")

    def test_english_with_ambiguous_words(self):
        self.assertEqual(detect_text_language("Main road is closed today"), "english")

    def test_roman_urdu_with_english_loanwords_stays_roman_urdu(self):
        self.assertEqual(detect_text_language("Kitchen mein har taraf cockroach thay"), "roman_urdu")

    def test_english_clauses_make_code_switched(self):
        self.assertEqual(detect_text_language("I don't know kyun but aaj bohat low feel ho raha hai"),
                         "code_switched")

    def test_urdu_script_with_english_is_code_switched(self):
        self.assertEqual(detect_text_language("دل بہت اداس ہے I just want to be alone"), "code_switched")

    def test_unmarked_latin_uses_whisper_hint(self):
        self.assertEqual(detect_text_language("Kia scene", whisper_language="ur"), "roman_urdu")


class TextPreparationTests(unittest.TestCase):
    def test_roman_urdu_known_words_become_urdu_script(self):
        self.assertEqual(transliterate_to_urdu("Mujhe bohat ghussa hai"), "مجھے بہت غصہ ہے")

    def test_unknown_words_are_kept(self):
        self.assertEqual(transliterate_to_urdu("Mujhe scholarship mili"), "مجھے scholarship ملی")

    def test_code_switched_keeps_ambiguous_english_words(self):
        prepared = prepare_for_classifier("I am so angry the bus is late yaar", "code_switched")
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
            "I am OK. And I will work on it. Lakin aj k din bhot hectic tha. InshaAllah kal sab theek hoga.")
        self.assertEqual(result["language"], "code_switched")
        self.assertEqual(result["response_language"], "code_switched")
        self.assertEqual([s["language"] for s in result["segments"]],
                         ["english", "english", "roman_urdu", "roman_urdu"])

    def test_contrast_clauses_are_split(self):
        from ml.language_id import split_clauses
        self.assertEqual(split_clauses("Hopefully it gets better, but right now I feel drained."),
                         ["Hopefully it gets better", "but right now I feel drained."])

    def test_unmarked_short_message_takes_no_side(self):
        from ml.language_id import identify_language
        self.assertEqual(identify_language("Okay.")["language"], "english")

    def test_hindi_reply_language_is_latin(self):
        from ml.language_id import identify_language
        self.assertEqual(identify_language("मुझे डर लग रहा है")["response_language"], "roman_urdu")


if __name__ == "__main__":
    unittest.main()
