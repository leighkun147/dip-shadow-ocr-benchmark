import unittest

import numpy as np

from scripts.build_final_bundle import (
    CONDITION_ORDER,
    EXPECTED_PAGE_COUNT,
    EXPECTED_PAGES_PER_CONDITION,
    MODES,
    _round_metrics,
    _validate_blind_manifest,
    _validate_race_a,
)
from scripts.run_race_b import _is_clean


class FinalBundleTests(unittest.TestCase):
    def test_numeric_csv_fields_are_normalized_and_empty_fields_are_null(self):
        parsed = _round_metrics(
            {
                "count": "28",
                "cer": "37.23",
                "tder": "",
                "variant": "yolo11n",
                "model_size_mb": 11.69,
            }
        )
        self.assertEqual(
            parsed,
            {
                "count": 28,
                "cer": 37.23,
                "tder": None,
                "variant": "yolo11n",
                "model_size_mb": 11.69,
            },
        )

    def valid_race_summary(self):
        summary = [
            {
                "mode": mode,
                "breakdown": "overall",
                "mean_cer_pct": "37.23",
                "failed_warp_count": "0",
                "page_count": str(EXPECTED_PAGE_COUNT),
            }
            for mode in MODES
        ]
        summary.extend(
            {
                "mode": mode,
                "breakdown": "condition",
                "group": condition,
                "page_count": str(EXPECTED_PAGES_PER_CONDITION),
            }
            for condition in CONDITION_ORDER
            for mode in MODES
        )
        return summary

    def test_blind_manifest_requires_42_balanced_rows_across_all_six_conditions(self):
        rows = [
            {"condition": condition}
            for condition in CONDITION_ORDER
            for _ in range(EXPECTED_PAGES_PER_CONDITION)
        ]
        _validate_blind_manifest(rows)
        with self.assertRaisesRegex(ValueError, "42 pages balanced"):
            _validate_blind_manifest(rows[:-1])
        with self.assertRaisesRegex(ValueError, "42 pages balanced"):
            _validate_blind_manifest(
                [*rows[:-1], {"condition": "unknown"}]
            )

    def test_race_a_validation_requires_all_six_condition_rows_and_42_pages(self):
        summary = self.valid_race_summary()
        _validate_race_a(summary, EXPECTED_PAGE_COUNT * len(MODES))
        missing_wood = [
            row for row in summary
            if not (row["breakdown"] == "condition" and row["group"] == "wood_tilt")
        ]
        with self.assertRaisesRegex(AssertionError, "wood_tilt"):
            _validate_race_a(missing_wood, EXPECTED_PAGE_COUNT * len(MODES))
        with self.assertRaisesRegex(ValueError, "expected 210 records"):
            _validate_race_a(summary, 209)

    def test_race_a_validation_checks_seven_pages_per_mode_condition(self):
        summary = self.valid_race_summary()
        summary = [
            {**row, "page_count": "6"}
            if row["breakdown"] == "condition"
            and row["group"] == "wood_flat"
            and row["mode"] == "ai_only"
            else row
            for row in summary
        ]
        with self.assertRaisesRegex(AssertionError, "wood_flat/ai_only"):
            _validate_race_a(summary, EXPECTED_PAGE_COUNT * len(MODES))

    def test_race_a_validation_rejects_noncondition_group_breakdown(self):
        summary = self.valid_race_summary()
        summary = [
            {**row, "group": "tilt"}
            if row["breakdown"] == "condition" and row["group"] == "wood_tilt"
            else row
            for row in summary
        ]
        with self.assertRaisesRegex(AssertionError, "condition breakdown"):
            _validate_race_a(
                summary,
                EXPECTED_PAGE_COUNT * len(MODES),
            )

    def test_race_b_never_classifies_wood_conditions_as_clean_from_white_background(self):
        white_image = np.full((32, 32, 3), 255, dtype=np.uint8)
        self.assertFalse(_is_clean(white_image, {}, "P1_en_wood_flat.jpg"))
        self.assertFalse(_is_clean(white_image, {}, "P1_en_wood_tilt.jpg"))
        self.assertTrue(_is_clean(white_image, {}, "P1_en_clean.jpg"))

if __name__ == "__main__":
    unittest.main()
