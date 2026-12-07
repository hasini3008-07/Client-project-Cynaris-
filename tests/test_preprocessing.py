"""Tests for text preprocessing pipeline."""
import sys, os, unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


class TestTextCleaner(unittest.TestCase):
    def setUp(self):
        from src.preprocessing.text_cleaner import (
            clean_text, remove_html, remove_urls, remove_special_chars,
        )
        self.clean_text = clean_text
        self.remove_html = remove_html
        self.remove_urls = remove_urls
        self.remove_special_chars = remove_special_chars

    def test_remove_html(self):
        result = self.remove_html("<b>Hello</b> World")
        self.assertNotIn("<b>", result)
        self.assertIn("Hello", result)

    def test_remove_urls(self):
        result = self.remove_urls("Visit https://example.com for more")
        self.assertNotIn("https", result)

    def test_lowercase(self):
        result = self.clean_text("HELLO WORLD")
        self.assertEqual(result, "hello world")

    def test_special_chars_removed(self):
        result = self.remove_special_chars("Price: ₹500!")
        self.assertNotIn("₹", result)
        self.assertNotIn("!", result)

    def test_whitespace_normalised(self):
        from src.preprocessing.text_cleaner import normalize_whitespace
        result = normalize_whitespace("hello   world  ")
        self.assertEqual(result, "hello world")

    def test_non_string_input(self):
        result = self.clean_text(12345)
        self.assertIsInstance(result, str)


class TestTextPreprocessor(unittest.TestCase):
    def setUp(self):
        from src.preprocessing.text_preprocessor import preprocess_text
        self.preprocess = preprocess_text

    def test_stopwords_removed(self):
        result = self.preprocess("this is a simple test")
        # "this", "is", "a" are stopwords
        for sw in ["this", "is"]:
            self.assertNotIn(sw, result.split())

    def test_non_empty_output(self):
        result = self.preprocess("Wireless Bluetooth Headphones with noise cancellation")
        self.assertGreater(len(result), 0)

    def test_lemmatisation(self):
        result = self.preprocess("running shoes are designed for runners")
        # "runners" → "runner", "designed" → "design"
        self.assertIn("runner", result)

    def test_empty_string(self):
        result = self.preprocess("")
        self.assertIsInstance(result, str)


if __name__ == "__main__":
    unittest.main()
