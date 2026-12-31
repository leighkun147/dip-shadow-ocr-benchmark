import json
import types
import unittest
from unittest.mock import patch

import numpy as np

from src.hybrid_cascade import (
    FEATURE_NAMES,
    ROUTER_FEATURE_NAMES,
    derive_sauvola_window,
    extract_dip_features,
    feature_vector,
)
from src.pipeline import process_document


def feature_fixture(
    *,
    eta=0.4,
    i_illum=0.8,
    gradient_mean=0.2,
    gradient_p95=0.3,
    blur_var=100.0,
    stroke_w=2.0,
    dark_blob_ratio=0.0,
):
    return {
        "eta": eta,
        "i_illum": i_illum,
        "shadow_grad": {"mean": gradient_mean, "p95": gradient_p95},
        "blur_var": blur_var,
        "stroke_w": stroke_w,
        "dark_blob_ratio": dark_blob_ratio,
    }


class DIPFeatureTests(unittest.TestCase):
    def test_feature_extractor_returns_six_finite_features_and_gradient_stats(self):
        image = np.full((120, 180), 245, dtype=np.uint8)
        image[25:100:10, 20:160] = 15
        features = extract_dip_features(image)
        self.assertEqual(set(features), set(FEATURE_NAMES))
        self.assertEqual(len(feature_vector(features)), 6)
        self.assertTrue(all(np.isfinite(value) for value in feature_vector(features)))
        self.assertEqual(set(features["shadow_grad"]), {"mean", "p95"})
        self.assertGreaterEqual(features["i_illum"], 0.0)
        self.assertLessEqual(features["i_illum"], 1.0)
        self.assertGreaterEqual(features["dark_blob_ratio"], 0.0)

    def test_router_vector_uses_only_shadow_and_illumination_features(self):
        features = feature_fixture()
        features.update({"residual_illum": 0.1, "stain_ratio": 0.02})
        baseline = feature_vector(features)
        changed_non_router_features = {
            **features,
            "blur_var": 0.0,
            "stroke_w": 100.0,
        }
        self.assertEqual(feature_vector(changed_non_router_features), baseline)
        self.assertEqual(len(baseline), len(ROUTER_FEATURE_NAMES))
        self.assertNotIn("blur_var", ROUTER_FEATURE_NAMES)
        self.assertNotIn("stroke_w", ROUTER_FEATURE_NAMES)

    def test_stroke_adaptive_sauvola_window_is_odd_and_clamped_to_page(self):
        self.assertEqual(derive_sauvola_window(0.0, (6, 12)), 3)
        self.assertEqual(derive_sauvola_window(100.0, (8, 12)), 7)
        with self.assertRaisesRegex(ValueError, "too small"):
            derive_sauvola_window(1.0, (2, 20))


class HybridCascadeTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((100, 120, 3), 255, dtype=np.uint8)
        self.gray = np.full((100, 120), 220, dtype=np.uint8)
        self.classical_item = [[[5, 5, 35, 25], "classical text", 0.5]]
        self.docshadow_item = [[[5, 5, 35, 25], "restored text", 0.9]]

    def run_cascade(
        self,
        classical_confidence=0.5,
        docshadow_confidence=0.9,
        classical_text="classical text",
        docshadow_text="restored text",
    ):
        class_items = [[[5, 5, 35, 25], classical_text, classical_confidence]]
        ds_items = [[[5, 5, 35, 25], docshadow_text, docshadow_confidence]]
        segmenter = types.SimpleNamespace(
            model_variant="yolo11n",
            segment=lambda image: (
                image.copy(),
                {"warped": False, "reason": "low score"},
            ),
        )
        deshadow = types.SimpleNamespace(
            enhance=lambda image, **kwargs: (
                image.copy(),
                {"inference_ms": 1.0},
            )
        )
        with (
            patch("src.pipeline.safe_perspective_warp", return_value=(self.image, False)),
            patch("src.pipeline._segmenter_for_model", return_value=segmenter),
            patch(
                "src.pipeline.preprocess_image",
                return_value=(self.gray.copy(), {"i_illum": 0.4}),
            ),
            patch(
                "src.pipeline.extract_dip_features",
                return_value=feature_fixture(),
            ),
            patch("src.pipeline.dark_blob_ratio", return_value=0.02),
            patch("src.pipeline.residual_illumination", return_value=0.2),
            patch("src.pipeline.predict_docshadow_wins", return_value=None),
            patch(
                "src.pipeline.apply_binarizer",
                side_effect=lambda image, method, **kwargs: image.copy(),
            ),
            patch(
                "src.pipeline.run_ocr",
                side_effect=[class_items, ds_items],
            ),
            patch("src.pipeline._get_docshadow_model", return_value=deshadow) as get_ds,
        ):
            result = process_document(self.image, mode="hybrid_cascade", lang="eng")
        return (*result, get_ds)

    def test_escalates_on_shadow_and_keeps_docshadow_only_with_higher_confidence(self):
        cleaned, overlay, result, get_ds = self.run_cascade()
        trace = result["cascade_trace"]
        get_ds.assert_called_once()
        self.assertTrue(trace["docshadow_called"])
        self.assertEqual(trace["warp_lane"], "yolo_yolo11n")
        self.assertEqual(trace["winner"], "docshadow")
        self.assertEqual(result["ocr_items"][0][1], "restored text")
        self.assertEqual(overlay.shape, (*cleaned.shape, 3))
        self.assertEqual(set(trace["features"]), set(FEATURE_NAMES))
        json.dumps(result)

    def test_confidence_safety_lock_keeps_classical_result_on_tie_or_regression(self):
        _, _, result, get_ds = self.run_cascade(
            classical_confidence=0.75,
            docshadow_confidence=0.75,
        )
        trace = result["cascade_trace"]
        get_ds.assert_called_once()
        self.assertTrue(trace["docshadow_called"])
        self.assertEqual(trace["winner"], "classical")
        self.assertEqual(result["ocr_items"][0][1], "classical text")

    def test_coverage_lock_rejects_high_confidence_output_that_drops_most_text(self):
        _, _, result, get_ds = self.run_cascade(
            classical_confidence=0.70,
            docshadow_confidence=0.99,
            classical_text="a complete line with many readable words",
            docshadow_text="word",
        )
        trace = result["cascade_trace"]
        self.assertEqual(trace["winner"], "classical")
        self.assertGreater(trace["conf_ds"], trace["conf_cls"])
        self.assertLess(trace["chars_ds"], 0.85 * trace["chars_cls"])
        self.assertLess(trace["score_ds"], trace["score_cls"])
        get_ds.assert_called_once()

    def test_classical_geometry_success_does_not_invoke_yolo_fallback(self):
        segmenter = types.SimpleNamespace(
            segment=lambda image: self.fail("YOLO should not run after classical warp")
        )
        clean_features = feature_fixture(
            eta=0.9,
            i_illum=0.05,
            gradient_mean=0.0,
            gradient_p95=0.0,
            blur_var=100.0,
            dark_blob_ratio=0.0,
        )
        with (
            patch("src.pipeline.safe_perspective_warp", return_value=(self.image, True)),
            patch("src.pipeline._segmenter_for_model", return_value=segmenter),
            patch(
                "src.pipeline.preprocess_image",
                return_value=(self.gray.copy(), {"i_illum": 0.05}),
            ),
            patch("src.pipeline.extract_dip_features", return_value=clean_features),
            patch("src.pipeline.dark_blob_ratio", return_value=0.0),
            patch("src.pipeline.residual_illumination", return_value=0.01),
            patch("src.pipeline.predict_docshadow_wins", return_value=None),
            patch("src.pipeline.apply_binarizer", return_value=self.gray.copy()),
            patch("src.pipeline.run_ocr", return_value=self.classical_item),
        ):
            _, _, result = process_document(self.image, mode="hybrid_cascade", lang="eng")
        self.assertEqual(result["cascade_trace"]["warp_lane"], "classical")
        self.assertFalse(result["cascade_trace"]["docshadow_called"])

    def test_low_blur_variance_vetoes_docshadow_escalation(self):
        blurred_features = feature_fixture(blur_var=10.0)
        with (
            patch("src.pipeline.safe_perspective_warp", return_value=(self.image, True)),
            patch(
                "src.pipeline.preprocess_image",
                return_value=(self.gray.copy(), {"i_illum": 0.4}),
            ),
            patch("src.pipeline.extract_dip_features", return_value=blurred_features),
            patch("src.pipeline.dark_blob_ratio", return_value=0.02),
            patch("src.pipeline.residual_illumination", return_value=0.2),
            patch("src.pipeline.predict_docshadow_wins", return_value=True),
            patch("src.pipeline.apply_binarizer", return_value=self.gray.copy()),
            patch("src.pipeline.run_ocr", return_value=self.classical_item),
            patch("src.pipeline._get_docshadow_model") as get_ds,
        ):
            _, _, result = process_document(self.image, mode="hybrid_cascade", lang="eng")
        self.assertTrue(result["cascade_trace"]["severely_blurred"])
        self.assertFalse(result["cascade_trace"]["docshadow_called"])
        get_ds.assert_not_called()

    def test_clean_lighting_fast_path_skips_router_and_docshadow(self):
        clean_features = feature_fixture(eta=0.8, i_illum=0.2, blur_var=100.0)
        confident_items = [[[5, 5, 35, 25], "clear clean text", 0.9]]
        with (
            patch("src.pipeline.safe_perspective_warp", return_value=(self.image, True)),
            patch(
                "src.pipeline.preprocess_image",
                return_value=(self.gray.copy(), {"i_illum": 0.2}),
            ),
            patch("src.pipeline.extract_dip_features", return_value=clean_features),
            patch("src.pipeline.dark_blob_ratio", return_value=0.0),
            patch("src.pipeline.residual_illumination", return_value=0.1),
            patch("src.pipeline.predict_docshadow_wins") as predict,
            patch("src.pipeline.apply_binarizer", return_value=self.gray.copy()),
            patch("src.pipeline.run_ocr", return_value=confident_items),
            patch("src.pipeline._get_docshadow_model") as get_ds,
        ):
            _, _, result = process_document(self.image, mode="hybrid_cascade", lang="eng")
        self.assertTrue(result["cascade_trace"]["clean_lighting_fast_path"])
        self.assertFalse(result["cascade_trace"]["docshadow_called"])
        predict.assert_not_called()
        get_ds.assert_not_called()

    def test_hybrid_classical_lane_matches_auto_binarization_on_clean_input(self):
        clean_features = feature_fixture(eta=0.8, i_illum=0.1, blur_var=100.0)
        binarize_calls = []
        confident_items = [[[5, 5, 35, 25], "clean readable content", 0.9]]

        def fake_binarizer(image, method, **kwargs):
            binarize_calls.append(method)
            return np.full_like(image, 0 if method == "adaptive" else 255)

        with (
            patch("src.pipeline.safe_perspective_warp", return_value=(self.image, True)),
            patch(
                "src.pipeline.preprocess_image",
                return_value=(
                    self.gray.copy(),
                    {"i_illum": 0.1, "warped": True},
                ),
            ),
            patch("src.pipeline.extract_dip_features", return_value=clean_features),
            patch("src.pipeline.dark_blob_ratio", return_value=0.0),
            patch("src.pipeline.residual_illumination", return_value=0.1),
            patch("src.pipeline.predict_docshadow_wins") as predict,
            patch("src.pipeline.apply_binarizer", side_effect=fake_binarizer),
            patch("src.pipeline.run_ocr", return_value=confident_items),
            patch("src.pipeline._get_docshadow_model") as get_ds,
        ):
            auto_cleaned, _, auto_result = process_document(
                self.image, mode="auto", lang="eng"
            )
            hybrid_cleaned, _, hybrid_result = process_document(
                self.image, mode="hybrid_cascade", lang="eng"
            )
        self.assertEqual(hybrid_result["selected_method"], auto_result["selected_method"])
        np.testing.assert_array_equal(hybrid_cleaned, auto_cleaned)
        self.assertEqual(binarize_calls[0], binarize_calls[1])
        self.assertTrue(hybrid_result["cascade_trace"]["clean_lighting_fast_path"])
        predict.assert_not_called()
        get_ds.assert_not_called()


if __name__ == "__main__":
    unittest.main()
