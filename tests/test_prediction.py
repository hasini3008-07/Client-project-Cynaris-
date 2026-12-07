"""Tests for all 12 category predictions plus edge cases."""
import sys, os, unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from config.settings import CATEGORIES


CATEGORY_SAMPLES = {
    "Electronics":           ("Smart LED TV 55 inch",           "4K Ultra HD smart TV with HDR and built-in streaming apps"),
    "Fashion":               ("Men Cotton Formal Shirt",         "Slim fit cotton shirt for office and casual wear"),
    "Home & Kitchen":        ("Pressure Cooker 5 Litre",         "Stainless steel pressure cooker with safety valve"),
    "Books":                 ("Data Science Handbook",            "Comprehensive guide to data analysis with Python"),
    "Beauty & Personal Care":("Moisturising Face Cream SPF30",   "Lightweight daily moisturiser with sun protection"),
    "Sports & Outdoors":     ("Cricket Bat English Willow",      "Full size cricket bat for professional matches"),
    "Toys & Games":          ("LEGO Building Blocks Set",        "400-piece building blocks for children aged 6 and above"),
    "Health & Wellness":     ("Multivitamin Tablets",            "Daily multivitamin supplement with Vitamin C and D"),
    "Automotive":            ("Car Seat Cover Set",              "Universal fit polyester seat covers for all car models"),
    "Grocery & Food":        ("Basmati Rice 5kg Premium",        "Long grain aged basmati rice from Dehradun"),
    "Office Supplies":       ("A4 Printing Paper 500 sheets",    "80gsm white copy paper for laser and inkjet printers"),
    "Pet Supplies":          ("Dog Leash Nylon Adjustable",      "Strong nylon leash with padded handle for medium dogs"),
}


class TestAllCategories(unittest.TestCase):
    def setUp(self):
        from backend.services.prediction_service import predict
        self.predict = predict

    def _run_prediction(self, title, desc):
        result = self.predict(title, desc)
        self.assertIn("predicted_category", result)
        self.assertIn(result["predicted_category"], CATEGORIES)
        self.assertGreater(result["confidence"], 0)
        return result

    def test_electronics(self):
        t, d = CATEGORY_SAMPLES["Electronics"]
        self._run_prediction(t, d)

    def test_fashion(self):
        t, d = CATEGORY_SAMPLES["Fashion"]
        self._run_prediction(t, d)

    def test_home_kitchen(self):
        t, d = CATEGORY_SAMPLES["Home & Kitchen"]
        self._run_prediction(t, d)

    def test_books(self):
        t, d = CATEGORY_SAMPLES["Books"]
        self._run_prediction(t, d)

    def test_beauty(self):
        t, d = CATEGORY_SAMPLES["Beauty & Personal Care"]
        self._run_prediction(t, d)

    def test_sports(self):
        t, d = CATEGORY_SAMPLES["Sports & Outdoors"]
        self._run_prediction(t, d)

    def test_toys(self):
        t, d = CATEGORY_SAMPLES["Toys & Games"]
        self._run_prediction(t, d)

    def test_health(self):
        t, d = CATEGORY_SAMPLES["Health & Wellness"]
        self._run_prediction(t, d)

    def test_automotive(self):
        t, d = CATEGORY_SAMPLES["Automotive"]
        self._run_prediction(t, d)

    def test_grocery(self):
        t, d = CATEGORY_SAMPLES["Grocery & Food"]
        self._run_prediction(t, d)

    def test_office(self):
        t, d = CATEGORY_SAMPLES["Office Supplies"]
        self._run_prediction(t, d)

    def test_pet(self):
        t, d = CATEGORY_SAMPLES["Pet Supplies"]
        self._run_prediction(t, d)

    def test_unicode_input(self):
        self._run_prediction("Bluetooth Speaker ₹999", "Portable speaker with 10W output")

    def test_very_short_input(self):
        self._run_prediction("book", "")

    def test_only_title(self):
        result = self._run_prediction("Samsung Galaxy Phone", "")
        self.assertIn("predicted_category", result)


if __name__ == "__main__":
    unittest.main()
