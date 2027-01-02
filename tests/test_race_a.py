import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from scripts.run_race_a import (
    CONDITION_ORDER,
    MODE_ORDER,
    _normalize_condition,
    _summary_rows,
    run_benchmark,
)


class RaceATests(unittest.TestCase):
    def test_condition_normalization_and_summary_include_both_wood_conditions(self):
        self.assertEqual(_normalize_condition("wood_flat"), "wood_flat")
        self.assertEqual(_normalize_condition("wood_tilt"), "wood_tilt")
        records = [
            {
                "mode": mode,
                "condition": condition,
                "lang": "eng",
                "cer_pct": 1.0,
                "tder_pct": None,
                "warp_success": True,
                "docshadow_called": False,
                "preprocess_ms": 1.0,
                "ocr_ms": 2.0,
                "total_ms": 3.0,
                "cpu_ms": 3.0,
            }
            for condition in CONDITION_ORDER
            for mode in MODE_ORDER
        ]
        rows = _summary_rows(records)
        conditions = {
            row["group"]
            for row in rows
            if row["breakdown"] == "condition"
        }
        self.assertEqual(conditions, set(CONDITION_ORDER))

    def create_manifest(self, root: Path) -> Path:
        image_dir = root / "images"
        ground_truth_dir = root / "gt"
        image_dir.mkdir()
        ground_truth_dir.mkdir()
        rows = [
            ("en", "eng", "clean", "test"),
            ("tr", "tur", "soft_ramp", "çağrı"),
            ("am", "amh", "hard", "የሰነድ"),
            ("mix", "mix", "tilt", "İzmir çağrı"),
        ]
        manifest_path = root / "manifest.csv"
        with manifest_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(("image_path", "gt_path", "lang", "condition"))
            for name, lang, condition, reference in rows:
                image_path = image_dir / f"{name}.png"
                ground_truth_path = ground_truth_dir / f"{name}.txt"
                cv2.imwrite(
                    str(image_path),
                    np.full((32, 48, 3), 255, dtype=np.uint8),
                )
                ground_truth_path.write_text(reference, encoding="utf-8")
                writer.writerow(
                    (
                        f"images/{image_path.name}",
                        f"gt/{ground_truth_path.name}",
                        lang,
                        condition,
                    )
                )
        return manifest_path

    @staticmethod
    def fake_pipeline_result(mode):
        return (
            np.zeros((32, 48), dtype=np.uint8),
            np.zeros((32, 48, 3), dtype=np.uint8),
            {
                "plain_text": "test",
                "selected_method": mode,
                "selector": {"warped": False},
                "cascade_trace": {
                    "docshadow_called": mode == "hybrid_cascade",
                    "warp_lane": "yolo_yolo11n",
                    "winner": "classical",
                    "stage_timings_ms": {
                        "shadow_gate": 4.0,
                        "docshadow": 5.0,
                    },
                },
                "timings_ms": {
                    "preprocess": 10.0,
                    "binarize_or_select": 3.0,
                    "ocr": 20.0,
                    "layout": 2.0,
                    "total": 40.0,
                },
            },
        )

    def test_runs_five_modes_and_writes_per_page_and_grouped_summary_csvs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = self.create_manifest(root)
            output_dir = root / "outputs"
            pipeline_modes = []

            def fake_process(_image, **kwargs):
                pipeline_modes.append(kwargs["mode"])
                return self.fake_pipeline_result(kwargs["mode"])

            with (
                patch("scripts.run_race_a.process_document", side_effect=fake_process),
                patch(
                    "scripts.run_race_a.run_ocr",
                    side_effect=[
                        [[[0, 0, 10, 10], "test", 0.9]],
                        [[[0, 0, 10, 10], "cagri", 0.9]],
                        [[[0, 0, 10, 10], "የሰነድ", 0.9]],
                        [[[0, 0, 10, 10], "Izmir cagrı", 0.9]],
                    ],
                ),
            ):
                per_page_path, summary_path, summary = run_benchmark(
                    manifest, output_dir
                )

            self.assertEqual(pipeline_modes.count("auto"), 4)
            self.assertEqual(pipeline_modes.count("sauvola"), 4)
            self.assertEqual(pipeline_modes.count("dl_docshadow"), 4)
            self.assertEqual(pipeline_modes.count("hybrid_cascade"), 4)
            with per_page_path.open(newline="", encoding="utf-8") as handle:
                pages = list(csv.DictReader(handle))
            self.assertEqual(len(pages), 4 * len(MODE_ORDER))
            self.assertTrue(all(Path(path).is_file() for path in (per_page_path, summary_path)))
            self.assertTrue(
                {"preprocess_ms", "ocr_ms", "total_ms", "cpu_ms"}.issubset(pages[0])
            )
            turkish_page = next(
                row for row in pages if row["lang"] == "tur" and row["mode"] == "raw"
            )
            self.assertEqual(turkish_page["condition"], "soft")
            self.assertEqual(float(turkish_page["preprocess_ms"]), 0.0)
            self.assertGreater(float(turkish_page["ocr_ms"]), 0.0)
            hybrid_page = next(
                row
                for row in pages
                if row["lang"] == "eng" and row["mode"] == "hybrid_cascade"
            )
            self.assertEqual(float(hybrid_page["preprocess_ms"]), 22.0)
            self.assertEqual(float(hybrid_page["ocr_ms"]), 20.0)
            self.assertEqual(float(hybrid_page["total_ms"]), 40.0)
            overall = {
                row["mode"]: row for row in summary if row["breakdown"] == "overall"
            }
            self.assertEqual(set(overall), set(MODE_ORDER))
            self.assertEqual(overall["ai_only"]["docshadow_escalation_rate_pct"], 100.0)
            self.assertEqual(
                overall["classical_auto"]["failed_warp_count"], 4
            )
            self.assertEqual(overall["classical_auto"]["mean_preprocess_ms"], 13.0)
            self.assertEqual(overall["classical_auto"]["mean_ocr_ms"], 20.0)
            self.assertEqual(overall["classical_auto"]["mean_total_ms"], 40.0)
            language_rows = [
                row for row in summary if row["breakdown"] == "language"
            ]
            self.assertTrue(
                {row["group"] for row in language_rows} >= {"eng", "tur", "amh", "mix"}
            )
            self.assertGreater(float(turkish_page["tder_pct"]), 0.0)

    def test_balanced_limit_keeps_each_language_and_maps_soft_ramp_condition(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = self.create_manifest(root)
            # The balanced selector keeps at most one row per language.
            with patch("scripts.run_race_a.process_document") as process:
                process.return_value = self.fake_pipeline_result("auto")
                with patch(
                    "scripts.run_race_a.run_ocr",
                    return_value=[[[0, 0, 10, 10], "test", 0.9]],
                ):
                    per_page_path, _, _ = run_benchmark(
                        manifest,
                        root / "output",
                        limit_per_language=1,
                    )
            with per_page_path.open(newline="", encoding="utf-8") as handle:
                pages = list(csv.DictReader(handle))
            self.assertEqual(len(pages), 4 * len(MODE_ORDER))
            self.assertEqual(process.call_count, 4 * (len(MODE_ORDER) - 1))


if __name__ == "__main__":
    unittest.main()
