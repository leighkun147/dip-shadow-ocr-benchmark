import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import joblib
import numpy as np

from scripts import generate_synthetic
from scripts import train_router
from scripts.train_router import train_router as fit_router
from src.metrics import compute_cer_wer, compute_turkish_char_error
from src.hybrid_cascade import ROUTER_FEATURE_NAMES


ROOT = Path(__file__).resolve().parents[1]


class SyntheticGeneratorTests(unittest.TestCase):
    def test_amharic_font_is_discoverable_and_renders_fidel_glyphs(self):
        font_path = generate_synthetic.discover_ethiopic_font()
        self.assertTrue(font_path.is_file())
        text = (ROOT / "data" / "raw_texts" / "am_sample.txt").read_text(
            encoding="utf-8"
        )
        image = generate_synthetic.render_clean_page(
            text, "amh", width=300, height=424, font_path=font_path
        )
        self.assertEqual(image.shape, (424, 300, 3))
        self.assertGreater(np.count_nonzero(image < 245), 100)

    def test_missing_ethiopic_font_fails_loudly(self):
        with (
            patch.object(generate_synthetic.subprocess, "run", side_effect=FileNotFoundError),
            patch.object(generate_synthetic, "ETHIOPIC_FONT_FALLBACKS", ()),
            self.assertRaisesRegex(RuntimeError, "No Ethiopic font"),
        ):
            generate_synthetic.discover_ethiopic_font()

    def test_camera_capture_simulation_is_mild_and_deterministic(self):
        page = generate_synthetic.render_clean_page(
            "A realistic text page with thin strokes.",
            "eng",
            width=300,
            height=424,
        )
        captured = generate_synthetic.simulate_camera_capture(page)
        repeated = generate_synthetic.simulate_camera_capture(page)
        self.assertEqual(captured.shape, page.shape)
        self.assertEqual(captured.dtype, np.uint8)
        self.assertFalse(np.array_equal(captured, page))
        np.testing.assert_array_equal(captured, repeated)

    def test_generation_writes_exact_manifest_severities_and_ground_truth(self):
        turkish_text = (
            ROOT / "data" / "raw_texts" / "tr_sample.txt"
        ).read_text(encoding="utf-8")
        self.assertTrue(all(character in turkish_text for character in "çğıöşüİ"))
        amharic_text = (
            ROOT / "data" / "raw_texts" / "am_sample.txt"
        ).read_text(encoding="utf-8")
        self.assertTrue(any("\u1200" <= character <= "\u137f" for character in amharic_text))
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            manifest = generate_synthetic.generate_dataset(
                output_dir, width=450, height=636
            )
            with manifest.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 57)
            for lang, filename in generate_synthetic.TEXT_FILES.items():
                lang_rows = [row for row in rows if row["lang"] == lang]
                self.assertEqual(len(lang_rows), 19)
                self.assertEqual(
                    {
                        float(row["severity"])
                        for row in lang_rows
                        if row["shadow_type"] == "soft_ramp"
                    },
                    set(generate_synthetic.SEVERITIES),
                )
                self.assertEqual(
                    {
                        float(row["severity"])
                        for row in lang_rows
                        if row["shadow_type"] == "hard_cast"
                    },
                    set(generate_synthetic.SEVERITIES),
                )
                expected_text = (
                    ROOT / "data" / "raw_texts" / filename
                ).read_text(encoding="utf-8")
                for row in lang_rows:
                    image_path = output_dir / row["image_path"]
                    gt_path = output_dir / row["gt_path"]
                    self.assertTrue(image_path.is_file())
                    self.assertEqual(gt_path.read_text(encoding="utf-8"), expected_text)
                    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                    self.assertEqual(image.shape, (636, 450, 3))


class SyntheticMetricsAndRouterTests(unittest.TestCase):
    def test_clean_lighting_labels_classical_even_if_docshadow_cer_is_lower(self):
        self.assertEqual(train_router._router_target(0.1, 0.2, 0.30, 0.15), 0)
        self.assertEqual(train_router._router_target(0.1, 0.2, 0.31, 0.15), 1)

    def test_utf8_turkish_and_amharic_cer_and_turkish_tder(self):
        turkish_reference = "İzmir'de çağrı, çığ ve ölçüm var."
        turkish_hypothesis = "Izmir'de cagri, cig ve olcum var."
        cer, _ = compute_cer_wer(turkish_reference, turkish_hypothesis)
        self.assertGreater(cer, 0.0)
        self.assertGreater(
            compute_turkish_char_error(turkish_reference, turkish_hypothesis),
            0.0,
        )

        amharic_reference = "የሰነድ ምስል ጥላን ያስወግዳል።"
        amharic_hypothesis = "የሰነድ ምስል ጥላ ያስወግዳል።"
        amharic_cer, _ = compute_cer_wer(amharic_reference, amharic_hypothesis)
        self.assertGreater(amharic_cer, 0.0)
        self.assertIsNone(compute_turkish_char_error(amharic_reference, amharic_hypothesis))

    def test_router_training_saves_a_bounded_interpretable_tree(self):
        features = [
            [0.1, index / 20, index / 10, index / 100, index / 20, index / 100]
            for index in range(20)
        ]
        labels = [int(index >= 10) for index in range(20)]
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "shadow_router_tree.joblib"
            classifier, rules = fit_router(features, labels, model_path)
            self.assertTrue(model_path.is_file())
            loaded = joblib.load(model_path)
            self.assertEqual(loaded.get_depth(), classifier.get_depth())
            self.assertLessEqual(classifier.get_depth(), 3)
            self.assertTrue(any(name in rules for name in ROUTER_FEATURE_NAMES))
            self.assertIn("class: 1", rules)
            self.assertNotIn("blur_var", rules)
            self.assertNotIn("stroke_w", rules)
            self.assertEqual(len(ROUTER_FEATURE_NAMES), 6)
            self.assertEqual(classifier.min_samples_leaf, 5)
            self.assertEqual(classifier.class_weight, "balanced")

    def test_router_training_rejects_blind_real_photo_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            blind_dir = root / "data" / "real_blind_40"
            blind_dir.mkdir(parents=True)
            with patch.object(train_router, "REAL_BLIND_DIR", blind_dir):
                with self.assertRaisesRegex(ValueError, "evaluation leakage"):
                    train_router._reject_real_blind_path(blind_dir / "images" / "p.jpg")
                train_router._reject_real_blind_path(root / "data" / "synthetic" / "p.png")


if __name__ == "__main__":
    unittest.main()
