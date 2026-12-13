import unittest

from ml.mixed_script import recover_english_words


class MixedScriptRecoveryTests(unittest.TestCase):
    def test_real_mixed_recording_words(self):
        # Whisper output for ml/samples/englishUrdu.m4a decoded as Urdu (beam 5).
        source = "Right now I am working on my laptop اور اپنے پروڈیٹ کو ٹیست کریوں کہ وہ مکس اسکریپٹس کو کیسے ٹرانسکریپٹ کرتا ہے"
        expected = "Right now I am working on my laptop اور اپنے project کو test کریوں کہ وہ mix scripts کو کیسے transcript کرتا ہے"
        self.assertEqual(recover_english_words(source, 0.95), expected)

    def test_script_words_need_context(self):
        # Without English context or "mix", a lone script word is left alone.
        source = "وہ اسکریپٹ کو پڑھ رہی ہے"
        self.assertEqual(recover_english_words(source, 0.95), source)

    def test_technical_words_keep_english_script(self):
        source = "میں اپنے لیپٹاپ پر پروجیکٹ ٹیست کر رہی ہوں۔"
        expected = "میں اپنے laptop پر project test کر رہی ہوں۔"
        self.assertEqual(recover_english_words(source, 0.95), expected)

    def test_nouns_are_recovered_with_urdu_grammar_as_context(self):
        source = "میں نے اپنے اسائنمنٹ کی پریزنٹیشن ٹیچر کو دکھائی۔"
        expected = "میں نے اپنے assignment کی presentation teacher کو دکھائی۔"
        self.assertEqual(recover_english_words(source, 0.95), expected)

    def test_verbs_are_recovered_without_rewriting_the_rest(self):
        source = "میں اپنا پروجیکٹ کمپلیٹ کر کے آپ کو اپڈیٹ دوں گی۔"
        expected = "میں اپنا project complete کر کے آپ کو update دوں گی۔"
        self.assertEqual(recover_english_words(source, 0.95), expected)

    def test_multiple_switches_in_one_sentence_are_recovered_independently(self):
        source = "میں نے اپنے پروجیکٹ پر ٹیسٹ کیا اور اپنی پریزنٹیشن ٹیچر کو دکھائی۔"
        expected = "میں نے اپنے project پر test کیا اور اپنی presentation teacher کو دکھائی۔"
        self.assertEqual(recover_english_words(source, 0.95), expected)

    def test_testing_parents_advice_and_contextual_university(self):
        cases = (
            ("میں اپنے لیپٹاپ پر ٹیسٹنگ کر رہی ہوں۔",
             "میں اپنے laptop پر testing کر رہی ہوں۔"),
            ("میں اپنے پیرنٹس سے بات کروں گی۔",
             "میں اپنے parents سے بات کروں گی۔"),
            ("میں آپ کو ایڈوائس دوں گی۔",
             "میں آپ کو advice دوں گی۔"),
            ("Today میں اپنی یونیورسٹی سے واپس آئی۔",
             "Today میں اپنی university سے واپس آئی۔"),
        )
        for source, expected in cases:
            with self.subTest(source=source):
                self.assertEqual(recover_english_words(source, 0.95), expected)

    def test_emotion_word_is_recovered_in_urdu_context(self):
        source = "مجھے اس بات پر ڈس اپائنٹمنٹ ہوئی لیکن میں دوبارہ کوشش کروں گی۔"
        expected = "مجھے اس بات پر disappointment ہوئی لیکن میں دوبارہ کوشش کروں گی۔"
        self.assertEqual(recover_english_words(source, 0.95), expected)

    def test_urdu_only_sentence_and_university_spelling_are_preserved(self):
        source = "آج میں یونیورسٹی سے واپس آئی اور پھر اپنا کام مکمل کیا۔"
        self.assertEqual(recover_english_words(source, 0.95), source)

    def test_english_only_sentence_is_unchanged(self):
        source = "Today I am testing my speech recognition project on my laptop."
        self.assertEqual(recover_english_words(source, 0.95), source)

    def test_low_or_missing_confidence_preserves_the_original(self):
        source = "میں اپنے لیپٹاپ پر پروجیکٹ ٹیسٹ کر رہی ہوں۔"
        self.assertEqual(recover_english_words(source, 0.42), source)
        self.assertEqual(recover_english_words(source, None), source)

    def test_unmatched_phonetic_text_is_not_transliterated(self):
        source = "یہ میرے استاد ہیں۔"
        self.assertEqual(recover_english_words(source, 0.95), source)

    def test_english_and_urdu_names_need_paired_context(self):
        source = "میں انگلش اور اردو سیکھ رہی ہوں۔"
        expected = "میں English اور Urdu سیکھ رہی ہوں۔"
        self.assertEqual(recover_english_words(source, 0.95), expected)


if __name__ == "__main__":
    unittest.main()
