import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from src.dl_deshadow import DocShadowONNX
from src.dl_segment import YoloDocSegmenter
from src.pipeline import process_document


class FakeTensor:
    def __init__(self, name):
        self.name = name


class FakeSession:
    def __init__(self, outputs):
        self.outputs = outputs
        self.last_feed = None

    def get_inputs(self):
        return [FakeTensor("input")]

    def get_outputs(self):
        return [FakeTensor("output0"), FakeTensor("output1")]

    def run(self, names, feed):
        self.last_feed = feed
        return self.outputs


def yolo_outputs(confidence=0.95):
    predictions = np.zeros((1, 37, 8400), dtype=np.float32)
    predictions[0, 0, 0] = 320
    predictions[0, 1, 0] = 320
    predictions[0, 2, 0] = 620
    predictions[0, 3, 0] = 340
    predictions[0, 4, 0] = confidence
    predictions[0, 5, 0] = 1.0
    prototypes = np.full((1, 32, 160, 160), -10.0, dtype=np.float32)
    prototypes[0, 0, 40:120, 20:140] = 10.0
    return predictions, prototypes


def yolo_v5_outputs(objectness=0.9, class_score=0.8):
    predictions = np.zeros((1, 8400, 38), dtype=np.float32)
    predictions[0, 0, :4] = (320, 320, 620, 340)
    predictions[0, 0, 4] = objectness
    predictions[0, 0, 5] = class_score
    predictions[0, 0, 6] = 1.0
    _, prototypes = yolo_outputs()
    return predictions, prototypes


class YoloDocSegmenterTests(unittest.TestCase):
    def create_segmenter(self, outputs, model_name="fake.onnx"):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        model = Path(directory.name) / model_name
        model.touch()
        session = FakeSession(outputs)
        ort = types.SimpleNamespace(
            InferenceSession=lambda *args, **kwargs: session
        )
        with patch("src.dl_segment.importlib.import_module", return_value=ort):
            segmenter = YoloDocSegmenter(model)
        return segmenter, session

    def test_valid_mask_returns_warped_page_and_metadata(self):
        segmenter, session = self.create_segmenter(yolo_outputs())
        image = np.full((240, 320, 3), 255, dtype=np.uint8)
        warped, metadata = segmenter.segment(image)

        self.assertTrue(metadata["warped"])
        self.assertEqual(metadata["reason"], "segmented")
        self.assertGreaterEqual(metadata["mask_area_ratio"], 0.10)
        self.assertLessEqual(metadata["mask_area_ratio"], 0.98)
        self.assertAlmostEqual(metadata["confidence"], 0.95, places=6)
        self.assertGreaterEqual(metadata["inference_ms"], 0.0)
        self.assertEqual(warped.ndim, 3)
        self.assertEqual(session.last_feed["input"].shape, (1, 3, 640, 640))
        self.assertEqual(session.last_feed["input"].dtype, np.float32)
        self.assertGreaterEqual(float(session.last_feed["input"].min()), 0.0)
        self.assertLessEqual(float(session.last_feed["input"].max()), 1.0)

    def test_yolov5_rows_layout_multiplies_objectness_and_class_score(self):
        segmenter, _ = self.create_segmenter(
            yolo_v5_outputs(), model_name="yolov5n_seg.onnx"
        )
        image = np.full((240, 320, 3), 255, dtype=np.uint8)
        warped, metadata = segmenter.segment(image)
        self.assertEqual(segmenter.model_variant, "yolov5n")
        self.assertTrue(metadata["warped"])
        self.assertAlmostEqual(metadata["confidence"], 0.72, places=6)
        self.assertEqual(warped.ndim, 3)

    def test_yolov8_anchor_free_layout_decodes_channel_first_output(self):
        segmenter, _ = self.create_segmenter(
            yolo_outputs(), model_name="yolov8n_seg.onnx"
        )
        image = np.full((240, 320, 3), 255, dtype=np.uint8)
        warped, metadata = segmenter.segment(image)
        self.assertEqual(segmenter.model_variant, "yolov8n")
        self.assertTrue(metadata["warped"])
        self.assertAlmostEqual(metadata["confidence"], 0.95, places=6)
        self.assertEqual(warped.ndim, 3)

    def test_low_confidence_returns_original_with_reason(self):
        segmenter, _ = self.create_segmenter(yolo_outputs(confidence=0.1))
        image = np.full((240, 320, 3), 127, dtype=np.uint8)
        result, metadata = segmenter.segment(image)
        self.assertFalse(metadata["warped"])
        self.assertEqual(metadata["reason"], "confidence_below_threshold")
        np.testing.assert_array_equal(result, image)

    def test_mask_covering_nearly_all_pixels_falls_back_safely(self):
        outputs = list(yolo_outputs())
        outputs[0][0, :4, 0] = (320, 320, 640, 640)
        outputs[1][0, 0, :, :] = 10.0
        segmenter, _ = self.create_segmenter(outputs)
        image = np.full((240, 320, 3), 127, dtype=np.uint8)
        result, metadata = segmenter.segment(image)
        self.assertFalse(metadata["warped"])
        self.assertEqual(metadata["reason"], "mask_area_out_of_range")
        self.assertGreater(metadata["mask_area_ratio"], 0.98)
        np.testing.assert_array_equal(result, image)

    def test_missing_model_and_missing_onnxruntime_are_clear(self):
        with self.assertRaisesRegex(FileNotFoundError, "model not found"):
            YoloDocSegmenter("missing-yolo-model.onnx")

        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "fake.onnx"
            model.touch()
            with patch(
                "src.dl_segment.importlib.import_module",
                side_effect=ModuleNotFoundError(
                    "No module named 'onnxruntime'", name="onnxruntime"
                ),
            ):
                with self.assertRaisesRegex(ImportError, "requires onnxruntime"):
                    YoloDocSegmenter(model)


class DocShadowONNXTests(unittest.TestCase):
    def create_model(self, image, output_value=None):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        model_path = Path(directory.name) / "fake.onnx"
        model_path.touch()

        class ImageSession(FakeSession):
            def __init__(self):
                self.last_feed = None

            def get_outputs(self):
                return [FakeTensor("result")]

            def run(self, names, feed):
                self.last_feed = feed
                if output_value is None:
                    return [feed["input"].copy()]
                return [np.full_like(feed["input"], output_value)]

        session = ImageSession()
        ort = types.SimpleNamespace(
            InferenceSession=lambda *args, **kwargs: session
        )
        with patch("src.dl_deshadow.importlib.import_module", return_value=ort):
            model = DocShadowONNX(model_path, max_side=64)
        return model, session

    def test_pads_to_multiple_32_unpads_and_returns_bgr_uint8(self):
        image = np.zeros((40, 50, 3), dtype=np.uint8)
        image[:, :, 0] = 25
        image[:, :, 1] = 120
        image[:, :, 2] = 230
        model, session = self.create_model(image)

        restored, metadata = model.enhance(image)
        tensor = session.last_feed["input"]
        self.assertEqual(restored.shape, image.shape)
        self.assertEqual(restored.dtype, np.uint8)
        self.assertEqual(tensor.shape, (1, 3, 64, 64))
        self.assertEqual(metadata["proc_shape"], [64, 64])
        self.assertEqual(metadata["padding_multiple"], 32)
        self.assertGreaterEqual(metadata["inference_ms"], 0.0)
        self.assertLessEqual(int(restored.max()), 255)
        self.assertTrue(np.allclose(restored, image, atol=1))

    def test_downscales_then_restores_original_dimensions(self):
        image = np.full((100, 160, 3), 90, dtype=np.uint8)
        model, session = self.create_model(image)
        restored, metadata = model.enhance(image)
        self.assertEqual(restored.shape, image.shape)
        self.assertEqual(session.last_feed["input"].shape, (1, 3, 64, 64))
        self.assertEqual(metadata["proc_shape"], [64, 64])

    def test_full_resolution_illumination_ratio_preserves_original_ink_detail(self):
        image = np.full((120, 180, 3), 140, dtype=np.uint8)
        image[:, 89:92] = 0
        model, session = self.create_model(image, output_value=0.8)

        restored, metadata = model.enhance(image, preserve_full_res=True)

        self.assertEqual(restored.shape, image.shape)
        self.assertTrue(metadata["preserve_full_res"])
        self.assertLess(int(restored[:, 90].max()), 5)
        self.assertGreater(int(restored[:, 30].mean()), 180)
        self.assertEqual(session.last_feed["input"].shape, (1, 3, 64, 64))

    def test_missing_model_and_missing_onnxruntime_are_clear(self):
        with self.assertRaisesRegex(FileNotFoundError, "model not found"):
            DocShadowONNX("missing-docshadow-model.onnx")

        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "fake.onnx"
            model_path.touch()
            with patch(
                "src.dl_deshadow.importlib.import_module",
                side_effect=ModuleNotFoundError(
                    "No module named 'onnxruntime'", name="onnxruntime"
                ),
            ):
                with self.assertRaisesRegex(ImportError, "requires onnxruntime"):
                    DocShadowONNX(model_path)


class DeepPipelineRoutingTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((100, 120, 3), 255, dtype=np.uint8)
        self.gray = np.full((100, 120), 230, dtype=np.uint8)
        self.ocr_items = [[[10, 10, 50, 30], "test", 0.9]]

    def test_dl_yolo_classical_routes_through_segmenter_and_selector(self):
        segmenter = types.SimpleNamespace(
            segment=lambda image: (
                image.copy(),
                {"warped": True, "confidence": 0.9, "inference_ms": 2.0},
            )
        )
        with (
            patch("src.pipeline._get_yolo_segmenter", return_value=segmenter),
            patch(
                "src.pipeline.preprocess_image",
                return_value=(self.gray.copy(), {"i_illum": 0.1}),
            ),
            patch("src.pipeline.run_ocr", return_value=self.ocr_items),
        ):
            cleaned, overlay, result = process_document(
                self.image, mode="dl_yolo_classical", lang="eng"
            )
        self.assertEqual(cleaned.shape, self.gray.shape)
        self.assertEqual(overlay.shape, (*self.gray.shape, 3))
        self.assertEqual(result["mode"], "dl_yolo_classical")
        self.assertIn(result["selected_method"], {"otsu", "adaptive"})
        self.assertTrue(result["selector"]["warped"])
        self.assertIn("yolo", result["dl_metadata"])

    def test_dl_docshadow_routes_through_segmenter_and_deshadow_model(self):
        segmenter = types.SimpleNamespace(
            segment=lambda image: (
                image.copy(),
                {"warped": False, "reason": "low score", "inference_ms": 1.0},
            )
        )
        deshadow = types.SimpleNamespace(
            enhance=lambda image, **kwargs: (
                image.copy(),
                {"inference_ms": 3.0, "proc_shape": [100, 120]},
            )
        )
        with (
            patch("src.pipeline._get_yolo_segmenter", return_value=segmenter),
            patch("src.pipeline._get_docshadow_model", return_value=deshadow),
            patch(
                "src.pipeline.preprocess_image",
                return_value=(self.gray.copy(), {"i_illum": 0.2}),
            ),
            patch("src.pipeline.run_ocr", return_value=self.ocr_items),
        ):
            cleaned, overlay, result = process_document(
                self.image, mode="dl_docshadow", lang="eng"
            )
        self.assertEqual(cleaned.shape, self.gray.shape)
        self.assertEqual(overlay.shape, (*self.gray.shape, 3))
        self.assertEqual(result["selected_method"], "docshadow_onnx")
        self.assertIn("docshadow", result["dl_metadata"])


if __name__ == "__main__":
    unittest.main()
