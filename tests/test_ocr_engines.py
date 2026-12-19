import sys
import types
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import pytesseract

from src.ocr_engines import run_ocr


class OCRInputValidationTests(unittest.TestCase):
    def test_rejects_mixed_script_tesseract_languages(self):
        image = np.zeros((20, 20), dtype=np.uint8)
        for language in ("tur+eng+amh", "tur+amh"):
            with self.subTest(language=language):
                with self.assertRaisesRegex(ValueError, "must be requested separately"):
                    run_ocr(image, "tesseract", language)

    def test_easyocr_rejects_amharic(self):
        image = np.zeros((20, 20), dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "supports Latin only"):
            run_ocr(image, "easyocr", "amh")

    def test_missing_tesseract_language_pack_has_clear_error(self):
        image = np.zeros((20, 20), dtype=np.uint8)
        with patch("src.ocr_engines.pytesseract.get_languages", return_value=["eng"]):
            with self.assertRaisesRegex(RuntimeError, "amh"):
                run_ocr(image, "tesseract", "amh")

    def test_rejects_empty_and_invalid_images(self):
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            run_ocr(np.array([], dtype=np.uint8), "tesseract", "eng")
        with self.assertRaisesRegex(ValueError, "2D grayscale or 3-channel BGR"):
            run_ocr(np.zeros((10, 10, 4), dtype=np.uint8), "tesseract", "eng")

    def test_rejects_unknown_engine(self):
        with self.assertRaisesRegex(ValueError, "Unknown OCR engine"):
            run_ocr(np.zeros((10, 10), dtype=np.uint8), "unknown", "eng")


class TesseractAdapterTests(unittest.TestCase):
    def test_normalizes_tesseract_rows_and_skips_blank_placeholders(self):
        image = np.zeros((30, 40), dtype=np.uint8)
        data = {
            "text": ["  Hello ", "", "placeholder", "world"],
            "conf": ["87.5", "90", "-1", "101"],
            "left": ["2", "0", "0", "10"],
            "top": ["3", "0", "0", "12"],
            "width": ["8", "0", "0", "5"],
            "height": ["6", "0", "0", "4"],
        }
        with (
            patch("src.ocr_engines.pytesseract.get_languages", return_value=["eng"]),
            patch(
                "src.ocr_engines.pytesseract.image_to_data",
                return_value=data,
            ) as image_to_data,
        ):
            results = run_ocr(image, "tesseract", "eng")

        self.assertEqual(
            results,
            [
                [[2, 3, 10, 9], "Hello", 0.875],
                [[10, 12, 15, 16], "world", 1.0],
            ],
        )
        self.assertEqual(
            image_to_data.call_args.kwargs["output_type"],
            pytesseract.Output.DICT,
        )

    def test_missing_tesseract_pack_prevents_ocr_call(self):
        image = np.zeros((20, 20), dtype=np.uint8)
        with (
            patch("src.ocr_engines.pytesseract.get_languages", return_value=["tur"]),
            patch("src.ocr_engines.pytesseract.image_to_data") as image_to_data,
        ):
            with self.assertRaisesRegex(RuntimeError, "eng"):
                run_ocr(image, "tesseract", "tur+eng")
        image_to_data.assert_not_called()

    def test_real_tesseract_smoke_test_when_english_is_installed(self):
        installed = set(pytesseract.get_languages(config=""))
        if "eng" not in installed:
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
        results = run_ocr(image, "tesseract", "eng")
        self.assertTrue(results)
        bbox, text, confidence = results[0]
        self.assertEqual(len(bbox), 4)
        self.assertIsInstance(text, str)
        self.assertGreaterEqual(confidence, 0.0)
        self.assertLessEqual(confidence, 1.0)


class EasyOCRAdapterTests(unittest.TestCase):
    def test_normalizes_mocked_easyocr_detections(self):
        image = np.zeros((40, 50, 3), dtype=np.uint8)

        class FakeReader:
            def __init__(self, languages, gpu):
                self.languages = languages
                self.gpu = gpu

            def readtext(self, input_image, detail):
                self.assertions = (input_image, detail)
                return [
                    ([[10.2, 5.1], [20.4, 5.1], [20.4, 14.8], [10.2, 14.8]], " word ", 0.92),
                    ([[1, 1], [4, 1], [4, 5], [1, 5]], "   ", 0.8),
                ]

        fake_easyocr = types.SimpleNamespace(Reader=FakeReader)
        with patch.dict(sys.modules, {"easyocr": fake_easyocr}):
            results = run_ocr(image, "easyocr", "tr+en")
        self.assertEqual(results, [[[10, 5, 21, 15], "word", 0.92]])

    def test_accepts_turkish_english_alias_and_normalizes_output(self):
        image = np.zeros((40, 50), dtype=np.uint8)

        class FakeReader:
            def __init__(self, languages, gpu):
                self.languages = languages
                self.gpu = gpu

            def readtext(self, input_image, detail):
                return [([[0, 0], [5, 0], [5, 8], [0, 8]], "Merhaba", 0.8)]

        with patch.dict(sys.modules, {"easyocr": types.SimpleNamespace(Reader=FakeReader)}):
            self.assertEqual(
                run_ocr(image, "easyocr", "tur+eng"),
                [[[0, 0, 5, 8], "Merhaba", 0.8]],
            )

    def test_missing_easyocr_has_helpful_import_error(self):
        image = np.zeros((20, 20), dtype=np.uint8)
        with patch.dict(sys.modules, {"easyocr": None}):
            with self.assertRaisesRegex(ImportError, "not installed"):
                run_ocr(image, "easyocr", "tr+en")


if __name__ == "__main__":
    unittest.main()
