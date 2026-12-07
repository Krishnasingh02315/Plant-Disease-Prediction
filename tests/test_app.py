import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

import app as app_module


class AppTestCase(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.original_database = app_module.app.config["DATABASE"]
        self.original_upload_folder = app_module.app.config["UPLOAD_FOLDER"]
        app_module.app.config["DATABASE"] = str(Path(self.temp_dir.name) / "test.sqlite3")
        app_module.app.config["UPLOAD_FOLDER"] = str(Path(self.temp_dir.name) / "uploads")
        Path(app_module.app.config["UPLOAD_FOLDER"]).mkdir()
        app_module.init_db()
        self.client = app_module.app.test_client()
        self.client.get("/")
        with self.client.session_transaction() as browser_session:
            self.csrf_token = browser_session["csrf_token"]

    def tearDown(self):
        app_module.app.config["DATABASE"] = self.original_database
        app_module.app.config["UPLOAD_FOLDER"] = self.original_upload_folder
        self.temp_dir.cleanup()

    def post_data(self, **data):
        return {"csrf_token": self.csrf_token, **data}

    def make_image(self, image_format="PNG"):
        image = Image.new("RGB", (224, 224), "green")
        buffer = io.BytesIO()
        image.save(buffer, format=image_format)
        buffer.seek(0)
        return buffer

    def post_prediction(self, probabilities, filename="plant.png", follow_redirects=False):
        image_buffer = self.make_image()
        try:
            with patch.object(
                app_module.model,
                "predict",
                return_value=np.array([probabilities]),
            ):
                return self.client.post(
                    "/predict",
                    data=self.post_data(file=(image_buffer, filename)),
                    content_type="multipart/form-data",
                    follow_redirects=follow_redirects,
                )
        finally:
            image_buffer.close()

    def test_home_page_includes_dashboard_sections(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Plant Disease AI", response.data)
        self.assertIn(b"Total predictions", response.data)
        self.assertIn(b"Prediction history", response.data)
        self.assertIn(b"Model comparison", response.data)
        self.assertIn(b'id="analytics"', response.data)

    def test_health_endpoint(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["status"], "ok")
        self.assertEqual(response.get_json()["classes"], 38)
        self.assertEqual(response.get_json()["model"], "EfficientNetB0")

    def test_missing_file(self):
        response = self.client.post("/predict", data=self.post_data())
        self.assertEqual(response.status_code, 400)

    def test_missing_csrf_token_rejected(self):
        response = self.client.post("/history/1/delete")
        self.assertEqual(response.status_code, 400)

    def test_invalid_extension(self):
        response = self.client.post(
            "/predict",
            data=self.post_data(file=(io.BytesIO(b"not an image"), "plant.txt")),
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 400)

    def test_invalid_image_content(self):
        response = self.client.post(
            "/predict",
            data=self.post_data(file=(io.BytesIO(b"not an image"), "plant.jpg")),
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 400)

    def test_upload_over_size_limit_is_rejected(self):
        response = self.client.post(
            "/predict",
            data=b"x",
            content_type="multipart/form-data",
            environ_overrides={"CONTENT_LENGTH": str(5 * 1024 * 1024 + 1)},
        )
        self.assertEqual(response.status_code, 413)
        self.assertIn(b"maximum file size is 5 MB", response.data)

    def test_valid_prediction_is_saved_and_can_be_reopened(self):
        probabilities = np.zeros(len(app_module.class_names), dtype=np.float32)
        probabilities[0] = 0.82
        probabilities[1] = 0.10
        response = self.post_prediction(probabilities, follow_redirects=True)

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Apple - Apple scab", response.data)
        self.assertIn(b"82.00%", response.data)
        self.assertIn(b"Top 3 predictions", response.data)
        self.assertIn(b"Symptoms to look for", response.data)
        self.assertIn(b"Recommended next steps", response.data)

        with app_module.get_db_connection() as connection:
            row = connection.execute("SELECT id, filename FROM predictions").fetchone()
        self.assertIsNotNone(row)
        self.assertTrue((Path(app_module.app.config["UPLOAD_FOLDER"]) / row["filename"]).exists())
        detail = self.client.get(f"/history/{row['id']}")
        self.assertEqual(detail.status_code, 200)
        self.assertIn(b"Apple - Apple scab", detail.data)

    def test_history_filters_and_pdf_report(self):
        probabilities = np.zeros(len(app_module.class_names), dtype=np.float32)
        probabilities[3] = 0.9
        self.post_prediction(probabilities, filename="leaf.png")
        with app_module.get_db_connection() as connection:
            prediction_id = connection.execute("SELECT id FROM predictions").fetchone()["id"]

        filtered = self.client.get("/?plant=Apple&disease=healthy")
        self.assertEqual(filtered.status_code, 200)
        self.assertIn(b"Apple - healthy", filtered.data)
        report = self.client.get(f"/history/{prediction_id}/report")
        self.assertEqual(report.status_code, 200)
        self.assertEqual(report.mimetype, "application/pdf")
        self.assertTrue(report.data.startswith(b"%PDF"))

    def test_delete_removes_history_and_uploaded_image(self):
        probabilities = np.zeros(len(app_module.class_names), dtype=np.float32)
        probabilities[0] = 1.0
        self.post_prediction(probabilities, filename="leaf.png")
        with app_module.get_db_connection() as connection:
            row = connection.execute("SELECT id, filename FROM predictions").fetchone()
        image_path = Path(app_module.app.config["UPLOAD_FOLDER"]) / row["filename"]
        self.assertTrue(image_path.exists())

        response = self.client.post(
            f"/history/{row['id']}/delete",
            data=self.post_data(),
        )
        self.assertEqual(response.status_code, 302)
        self.assertFalse(image_path.exists())
        with app_module.get_db_connection() as connection:
            count = connection.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        self.assertEqual(count, 0)

    def test_security_headers_are_set(self):
        response = self.client.get("/")
        self.assertEqual(response.headers["X-Content-Type-Options"], "nosniff")
        self.assertEqual(response.headers["X-Frame-Options"], "DENY")
        self.assertIn("Content-Security-Policy", response.headers)


if __name__ == "__main__":
    unittest.main()
