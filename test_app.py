"""Flask web uygulaması ve girdi doğrulama testleri."""

import unittest

from app import app, metadata


class WineAppTestCase(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()
        self.sample_0 = {k: str(v) for k, v in metadata["sample_examples"]["class_0"].items()}
        self.sample_1 = {k: str(v) for k, v in metadata["sample_examples"]["class_1"].items()}
        self.sample_2 = {k: str(v) for k, v in metadata["sample_examples"]["class_2"].items()}

    def test_home_page_loads_all_features(self):
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)
        for feat in metadata["features"]:
            self.assertIn(f'name="{feat["name"]}"', html)

    def test_health_endpoint(self):
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["status"], "ok")

    def test_valid_form_predictions(self):
        for cls_key, sample in [
            ("class_0", self.sample_0),
            ("class_1", self.sample_1),
            ("class_2", self.sample_2),
        ]:
            resp = self.client.post("/", data=sample)
            self.assertEqual(resp.status_code, 200)
            html = resp.get_data(as_text=True)
            expected_name = metadata["class_descriptions"][cls_key]["display_name"]
            self.assertIn("Tahmin Edilen Sınıf", html)
            self.assertIn(expected_name, html)
            self.assertIn("Sınıf Olasılık Dağılımı", html)

    def test_turkish_decimal_comma_accepted(self):
        payload = dict(self.sample_0)
        payload["alcohol"] = payload["alcohol"].replace(".", ",")
        resp = self.client.post("/", data=payload)
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)
        self.assertIn("Tahmin Edilen Sınıf", html)
        self.assertNotIn("Doğrulama Hatası", html)

    def test_missing_and_invalid_form_inputs_show_errors(self):
        bad_payload = dict(self.sample_0)
        bad_payload["alcohol"] = ""
        bad_payload["malic_acid"] = "abc"
        bad_payload["proline"] = "999999"
        bad_payload["hue"] = "nan"

        resp = self.client.post("/", data=bad_payload)
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)
        self.assertIn("Doğrulama Hatası", html)
        self.assertIn("boş bırakılamaz", html)
        self.assertIn("geçerli bir sayı olmalıdır", html)
        self.assertIn("arasında olmalıdır", html)
        self.assertIn("sonlu bir sayı olmalıdır", html)

    def test_api_predict_valid(self):
        resp = self.client.post("/api/predict", json=metadata["sample_examples"]["class_0"])
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["prediction"]["predicted_class_key"], "class_0")
        self.assertEqual(len(data["prediction"]["probabilities"]), 3)
        total_pct = sum(p["probability_percent"] for p in data["prediction"]["probabilities"])
        self.assertAlmostEqual(total_pct, 100.0, delta=0.1)

    def test_api_predict_invalid_returns_400(self):
        resp = self.client.post("/api/predict", json={"alcohol": "not-a-number"})
        self.assertEqual(resp.status_code, 400)
        data = resp.get_json()
        self.assertIn("field_errors", data)
        self.assertIn("alcohol", data["field_errors"])
        self.assertIn("proline", data["field_errors"])


if __name__ == "__main__":
    unittest.main()
