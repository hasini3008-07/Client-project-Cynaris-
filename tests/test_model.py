"""Tests for model loading and prediction."""
import sys, os, unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


class TestModelLoading(unittest.TestCase):
    def test_model_files_exist(self):
        from config.settings import MODELS_DIR
        latest = os.path.join(MODELS_DIR, "latest")
        self.assertTrue(os.path.isdir(latest), "latest/ model dir missing")
        model_files = [f for f in os.listdir(latest) if f.startswith("model_") and f.endswith(".joblib")]
        vec_files   = [f for f in os.listdir(latest) if f.startswith("tfidf_") and f.endswith(".joblib")]
        self.assertGreater(len(model_files), 0, "No model .joblib found")
        self.assertGreater(len(vec_files),   0, "No vectorizer .joblib found")

    def test_metadata_exists(self):
        from config.settings import MODEL_METADATA_DIR
        meta_path = os.path.join(MODEL_METADATA_DIR, "metadata_latest.json")
        self.assertTrue(os.path.exists(meta_path), "metadata_latest.json missing")

    def test_metadata_has_required_keys(self):
        import json
        from config.settings import MODEL_METADATA_DIR
        meta_path = os.path.join(MODEL_METADATA_DIR, "metadata_latest.json")
        with open(meta_path) as f:
            meta = json.load(f)
        for key in ["version", "model_name", "test_metrics", "categories"]:
            self.assertIn(key, meta, f"Key '{key}' missing from metadata")

    def test_test_accuracy_above_threshold(self):
        import json
        from config.settings import MODEL_METADATA_DIR, MIN_ACCURACY
        meta_path = os.path.join(MODEL_METADATA_DIR, "metadata_latest.json")
        with open(meta_path) as f:
            meta = json.load(f)
        acc = meta["test_metrics"]["accuracy"]
        self.assertGreaterEqual(acc, MIN_ACCURACY,
            f"Test accuracy {acc:.4f} < threshold {MIN_ACCURACY}")

    def test_12_categories(self):
        import json
        from config.settings import MODEL_METADATA_DIR
        meta_path = os.path.join(MODEL_METADATA_DIR, "metadata_latest.json")
        with open(meta_path) as f:
            meta = json.load(f)
        self.assertEqual(len(meta["categories"]), 12)


class TestPrediction(unittest.TestCase):
    def test_basic_prediction(self):
        from backend.services.prediction_service import predict
        result = predict("Wireless Bluetooth Headphones", "30-hour battery life noise cancellation")
        self.assertIn("predicted_category", result)
        self.assertIn("confidence", result)
        self.assertIn("top3", result)
        self.assertIsInstance(result["confidence"], float)
        self.assertGreater(result["confidence"], 0)

    def test_top3_has_3_entries(self):
        from backend.services.prediction_service import predict
        result = predict("Running Shoes", "Lightweight athletic footwear")
        self.assertLessEqual(len(result["top3"]), 3)

    def test_empty_input_raises(self):
        from backend.services.prediction_service import predict
        with self.assertRaises(ValueError):
            predict("", "")

    def test_predicted_category_is_known(self):
        from backend.services.prediction_service import predict
        from config.settings import CATEGORIES
        result = predict("Stainless Steel Cookware", "10-piece kitchen set with non-stick coating")
        self.assertIn(result["predicted_category"], CATEGORIES)


if __name__ == "__main__":
    unittest.main()
