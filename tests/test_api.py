import base64
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.main import (
    MAX_UPLOAD_BYTES,
    HealthResponse,
    ProcessResponse,
    app,
)


class APIEndpointTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.cleaned = np.full((24, 32), 127, dtype=np.uint8)
        self.overlay = np.zeros((24, 32, 3), dtype=np.uint8)
        self.pipeline_result = {
            "mode": "otsu",
            "selected_method": "otsu",
            "selector": {"warped": False, "i_illum": 0.12, "eta": None},
            "engine": "tesseract",
            "lang": "eng",
            "ocr_items": [[[1, 2, 10, 12], "Hi", 0.9]],
            "ocr_count": 1,
            "plain_text": "Hi",
            "markdown": "Hi",
            "layout_json": '{"blocks":[]}',
            "timings_ms": {
                "preprocess": 1.0,
                "binarize_or_select": 2.0,
                "ocr": 3.0,
                "layout": 4.0,
                "total": 10.0,
            },
        }
        self.synthetic_png = self.encode_test_image()

    @staticmethod
    def encode_test_image():
        image = np.full((40, 50, 3), 255, dtype=np.uint8)
        cv2.putText(
            image,
            "API",
            (2, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 0),
            2,
        )
        ok, encoded = cv2.imencode(".png", image)
        if not ok:
            raise RuntimeError("Could not encode synthetic test image.")
        return encoded.tobytes()

    def test_health_returns_response_model(self):
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        parsed = HealthResponse.model_validate(response.json())
        self.assertEqual(parsed.status, "ok")
        self.assertIn("auto", parsed.available_modes)
        self.assertIn("hybrid_cascade", parsed.available_modes)
        self.assertIn("tur+eng", parsed.language_options)
        self.assertIsInstance(parsed.tesseract_languages, list)

    def test_health_stays_available_when_tesseract_runtime_is_missing(self):
        with patch(
            "app.main.pytesseract.get_languages",
            side_effect=FileNotFoundError("tesseract"),
        ):
            response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        parsed = HealthResponse.model_validate(response.json())
        self.assertEqual(parsed.status, "ok")
        self.assertFalse(parsed.tesseract_available)
        self.assertEqual(parsed.tesseract_languages, [])

    def test_process_returns_validated_payload_and_base64_png_images(self):
        with patch(
            "app.main.process_document",
            return_value=(self.cleaned, self.overlay, self.pipeline_result),
        ) as process_document:
            response = self.client.post(
                "/api/process",
                files={"file": ("sample.png", self.synthetic_png, "image/png")},
                data={"mode": "otsu", "lang": "eng"},
            )

        self.assertEqual(response.status_code, 200, response.text)
        parsed = ProcessResponse.model_validate(response.json())
        self.assertEqual(parsed.selected_method, "otsu")
        self.assertEqual(parsed.plain_text, "Hi")
        self.assertEqual(parsed.ocr_items[0][1], "Hi")
        self.assertEqual(parsed.timings_ms.total, 10.0)
        self.assertEqual(
            cv2.imdecode(
                np.frombuffer(
                    base64.b64decode(parsed.cleaned_img_base64), dtype=np.uint8
                ),
                cv2.IMREAD_GRAYSCALE,
            ).shape,
            self.cleaned.shape,
        )
        decoded_overlay = cv2.imdecode(
            np.frombuffer(
                base64.b64decode(parsed.overlay_img_base64), dtype=np.uint8
            ),
            cv2.IMREAD_COLOR,
        )
        self.assertEqual(decoded_overlay.shape, self.overlay.shape)
        process_document.assert_called_once()
        self.assertEqual(process_document.call_args.kwargs, {"mode": "otsu", "lang": "eng"})

    def test_empty_upload_returns_400(self):
        response = self.client.post(
            "/api/process",
            files={"file": ("empty.png", b"", "image/png")},
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["detail"], "Uploaded file is empty.")

    def test_non_image_content_type_returns_415(self):
        response = self.client.post(
            "/api/process",
            files={"file": ("sample.txt", b"not an image", "text/plain")},
        )
        self.assertEqual(response.status_code, 415)
        self.assertIn("image content type", response.json()["detail"])

    def test_corrupt_image_bytes_return_400(self):
        response = self.client.post(
            "/api/process",
            files={"file": ("corrupt.png", b"not an image", "image/png")},
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("image bytes are invalid", response.json()["detail"])

    def test_oversized_upload_returns_413(self):
        response = self.client.post(
            "/api/process",
            files={
                "file": (
                    "large.png",
                    b"x" * (MAX_UPLOAD_BYTES + 1),
                    "image/png",
                )
            },
        )
        self.assertEqual(response.status_code, 413)
        self.assertIn("10 MB", response.json()["detail"])

    def test_pipeline_value_error_returns_clean_400(self):
        with patch(
            "app.main.process_document",
            side_effect=ValueError("Unknown mode 'invalid'."),
        ):
            response = self.client.post(
                "/api/process",
                files={"file": ("sample.png", self.synthetic_png, "image/png")},
                data={"mode": "invalid"},
            )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json(), {"detail": "Unknown mode 'invalid'."})
        self.assertNotIn("Traceback", response.text)

    def test_openapi_lists_both_api_routes(self):
        response = self.client.get("/openapi.json")
        self.assertEqual(response.status_code, 200)
        paths = response.json()["paths"]
        self.assertIn("/api/health", paths)
        self.assertIn("/api/process", paths)


if __name__ == "__main__":
    unittest.main()
