import json
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import pytesseract

from src.pipeline import process_document


def sample_image(height=60, width=90):
    image = np.full((height, width, 3), 255, dtype=np.uint8)
    cv2.putText(
        image,
        "TEST",
        (5, min(height - 5, 40)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 0),
        2,
    )
    return image


def fake_preprocess(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), {
        "warped": False,
        "i_illum": 0.12,
    }


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.ocr_result = [[[5, 5, 40, 25], "TEST", 0.95]]

    def run_with_mocks(self, image=None, mode="otsu", lang="tur+eng"):
        image = image if image is not None else sample_image()
        with (
            patch("src.pipeline.preprocess_image", side_effect=fake_preprocess),
            patch("src.pipeline.run_ocr", return_value=self.ocr_result),
        ):
            return process_document(image, mode=mode, lang=lang)

    def test_return_tuple_and_overlay_share_cleaned_image_dimensions(self):
        cleaned, overlay, result = self.run_with_mocks()
        self.assertEqual(len((cleaned, overlay, result)), 3)
        self.assertEqual(cleaned.ndim, 2)
        self.assertEqual(overlay.shape, (*cleaned.shape, 3))
        self.assertEqual(overlay.dtype, np.uint8)

    def test_result_is_json_serializable_and_contains_stage_timings(self):
        _, _, result = self.run_with_mocks()
        json.dumps(result)
        self.assertEqual(result["plain_text"], "TEST")
        self.assertIn("TEST", result["markdown"])
        self.assertIn('"blocks"', result["layout_json"])
        self.assertEqual(
            set(result["timings_ms"]),
            {"preprocess", "binarize_or_select", "ocr", "layout", "total"},
        )
        self.assertTrue(all(value >= 0 for value in result["timings_ms"].values()))

    def test_auto_mode_uses_selector_route(self):
        image = sample_image()
        with (
            patch("src.pipeline.preprocess_image", side_effect=fake_preprocess),
            patch("src.pipeline.compute_otsu_eta", return_value=0.8),
            patch("src.pipeline.choose_binarizer", return_value="adaptive") as choose,
            patch("src.pipeline.run_ocr", return_value=self.ocr_result),
        ):
            _, _, result = process_document(image, mode="auto")
        choose.assert_called_once()
        self.assertEqual(result["selected_method"], "adaptive")
        self.assertEqual(result["selector"]["eta"], 0.8)

    def test_explicit_classical_mode_selects_requested_binarizer(self):
        _, _, result = self.run_with_mocks(mode="sauvola")
        self.assertEqual(result["mode"], "sauvola")
        self.assertEqual(result["selected_method"], "sauvola")
        self.assertIsNone(result["selector"]["eta"])

    def test_tur_plus_eng_is_passed_through_to_ocr(self):
        image = sample_image()
        with (
            patch("src.pipeline.preprocess_image", side_effect=fake_preprocess),
            patch("src.pipeline.run_ocr", return_value=self.ocr_result) as run_ocr,
        ):
            _, _, result = process_document(image, mode="otsu", lang="tur+eng")
        run_ocr.assert_called_once_with(
            unittest.mock.ANY,
            engine="tesseract",
            lang="tur+eng",
        )
        self.assertEqual(result["lang"], "tur+eng")

    def test_mixed_language_request_is_rejected_by_ocr_adapter(self):
        with patch("src.pipeline.preprocess_image", side_effect=fake_preprocess):
            with self.assertRaisesRegex(ValueError, "must be requested separately"):
                process_document(sample_image(), mode="otsu", lang="tur+eng+amh")

    def test_rejects_empty_invalid_images_and_unknown_modes(self):
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            process_document(np.empty((0, 0, 3), dtype=np.uint8))
        with self.assertRaisesRegex(ValueError, "shape"):
            process_document(np.zeros((20, 20), dtype=np.uint8))
        with self.assertRaisesRegex(ValueError, "Unknown mode"):
            process_document(sample_image(), mode="deep")

    def test_real_classical_and_tesseract_smoke_when_english_is_installed(self):
        if "eng" not in set(pytesseract.get_languages(config="")):
            self.skipTest("Tesseract English language pack is not installed.")
        image = np.full((100, 320, 3), 255, dtype=np.uint8)
        cv2.putText(
            image,
            "TEST",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            2,
            (0, 0, 0),
            3,
        )
        cleaned, overlay, result = process_document(
            image, mode="otsu", lang="eng"
        )
        self.assertEqual(cleaned.ndim, 2)
        self.assertEqual(overlay.shape, (*cleaned.shape, 3))
        self.assertEqual(result["engine"], "tesseract")
        self.assertEqual(result["lang"], "eng")
        self.assertGreater(result["ocr_count"], 0)


if __name__ == "__main__":
    unittest.main()
