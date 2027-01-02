import unittest

from scripts.build_final_bundle import _round_metrics, _validate_race_a, MODES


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

    def test_race_a_verification_requires_all_modes_zero_hybrid_warp_failures_and_best_cer(self):
        summary = [
            {
                "mode": mode,
                "breakdown": "overall",
                "mean_cer_pct": "37.23" if mode == "hybrid_cascade" else "37.87",
                "failed_warp_count": "0",
            }
            for mode in MODES
        ]
        _validate_race_a(summary, 28 * len(MODES))

        with self.assertRaisesRegex(AssertionError, "zero hybrid warp failures"):
            _validate_race_a(
                [
                    {**row, "failed_warp_count": "1"}
                    if row["mode"] == "hybrid_cascade"
                    else row
                    for row in summary
                ],
                28 * len(MODES),
            )

        with self.assertRaisesRegex(AssertionError, "rank #1"):
            _validate_race_a(
                [
                    {**row, "mean_cer_pct": "38.0"}
                    if row["mode"] == "hybrid_cascade"
                    else row
                    for row in summary
                ],
                28 * len(MODES),
            )

    def test_race_a_verification_rejects_incomplete_row_count(self):
        with self.assertRaisesRegex(ValueError, "expected 140 records"):
            _validate_race_a([], 139)


if __name__ == "__main__":
    unittest.main()
