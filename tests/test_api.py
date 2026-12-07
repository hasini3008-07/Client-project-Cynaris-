"""Tests for Flask API endpoints."""
import sys, os, unittest, json

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


class TestPredictionAPI(unittest.TestCase):
    def setUp(self):
        from backend.app import create_app
        self.app = create_app()
        self.client = self.app.test_client()

    def test_health_check(self):
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        d = json.loads(r.data)
        self.assertEqual(d["status"], "ok")

    def test_predict_valid(self):
        r = self.client.post(
            "/api/predict",
            json={"title": "Wireless Bluetooth Headphones", "description": "30-hour battery noise cancellation"},
            content_type="application/json",
        )
        self.assertEqual(r.status_code, 200)
        d = json.loads(r.data)
        self.assertTrue(d["success"])
        self.assertIn("predicted_category", d["result"])

    def test_predict_empty_input(self):
        r = self.client.post("/api/predict", json={"title": "", "description": ""},
                             content_type="application/json")
        self.assertEqual(r.status_code, 400)
        d = json.loads(r.data)
        self.assertIn("error", d)

    def test_predict_no_body(self):
        r = self.client.post("/api/predict", content_type="application/json")
        self.assertIn(r.status_code, [400, 500])

    def test_history_endpoint(self):
        r = self.client.get("/api/history")
        self.assertEqual(r.status_code, 200)
        d = json.loads(r.data)
        self.assertIn("history", d)

    def test_model_metadata(self):
        r = self.client.get("/api/model/metadata?version=latest")
        self.assertEqual(r.status_code, 200)
        d = json.loads(r.data)
        self.assertIn("version", d)

    def test_dashboard_stats(self):
        r = self.client.get("/api/dashboard/stats")
        self.assertEqual(r.status_code, 200)
        d = json.loads(r.data)
        self.assertIn("test_accuracy", d)

    def test_model_versions(self):
        r = self.client.get("/api/model/versions")
        self.assertEqual(r.status_code, 200)
        d = json.loads(r.data)
        self.assertIn("versions", d)
        self.assertGreater(len(d["versions"]), 0)


if __name__ == "__main__":
    unittest.main()
