import unittest

import cv2
import numpy as np

from src.metrics import (
    GEEZ_CONSONANT_ORDERS,
    GEEZ_TOP_BAR_PAIRS,
    align_image_pair,
    compute_cer_wer,
    compute_geez_top_bar_error,
    compute_geez_vowel_order_error,
    compute_gfer,
    compute_psnr,
    compute_ssim,
    compute_turkish_char_error,
    count_geez_characters,
    count_turkish_characters,
    normalize_amharic_homophones,
    normalize_text,
)


class TurkishMetricsTests(unittest.TestCase):
    def test_normalize_text_applies_nfc_before_collapsing_whitespace(self):
        self.assertEqual(normalize_text("  I\u0307\tc\u0327  "), "İ ç")

    def test_cer_wer_treat_nfc_equivalent_text_as_equal(self):
        self.assertEqual(compute_cer_wer("İ", "I\u0307"), (0.0, 0.0))

    def test_count_turkish_characters_counts_pair_members(self):
        self.assertEqual(
            count_turkish_characters("İıİcçc"),
            {"İ": 2, "ı": 1, "c": 2, "ç": 1},
        )

    def test_tder_counts_direct_confusion_pair_flips(self):
        reference = "iı Iİ cç gğ oö sş uü"
        hypothesis = "ıi İI çc ğg öo şs üu"
        self.assertEqual(compute_turkish_char_error(reference, hypothesis), 1.0)

    def test_tder_aligns_diacritic_substitutions_when_text_lengths_differ(self):
        self.assertEqual(compute_turkish_char_error("a ı b", "a i bx"), 1.0)

    def test_tder_counts_diacritic_deletions_and_substitutions(self):
        self.assertEqual(compute_turkish_char_error("iı", "x"), 1.0)

    def test_tder_is_zero_for_identical_turkish_text(self):
        self.assertEqual(compute_turkish_char_error("çağrı İZMİR", "çağrı İZMİR"), 0.0)

    def test_tder_penalizes_all_diacritics_when_ocr_output_is_empty(self):
        self.assertEqual(compute_turkish_char_error("şöför", ""), 1.0)

    def test_tder_counts_only_the_diacritic_that_was_substituted(self):
        self.assertAlmostEqual(
            compute_turkish_char_error("şöför", "şoför"),
            1.0 / 3.0,
        )

    def test_tder_returns_none_without_pair_characters_in_reference(self):
        self.assertIsNone(compute_turkish_char_error("xyz", "xyz"))


class GeezMetricsTests(unittest.TestCase):
    def test_explicit_consonant_table_has_seven_orders_per_family(self):
        self.assertTrue(GEEZ_CONSONANT_ORDERS)
        self.assertTrue(all(len(orders) == 7 for orders in GEEZ_CONSONANT_ORDERS.values()))

    def test_count_geez_characters_counts_only_table_characters(self):
        self.assertEqual(count_geez_characters("ሀሁሀabc"), {"ሀ": 2, "ሁ": 1})

    def test_vowel_order_error_counts_same_family_order_changes(self):
        self.assertEqual(compute_geez_vowel_order_error("ለሉ", "ሉለ"), 1.0)
        self.assertEqual(compute_geez_vowel_order_error("ለ", "ሸ"), 0.0)

    def test_top_bar_error_matches_all_corresponding_orders(self):
        for left, right in GEEZ_TOP_BAR_PAIRS:
            left_orders = GEEZ_CONSONANT_ORDERS[left]
            right_orders = GEEZ_CONSONANT_ORDERS[right]
            for left_char, right_char in zip(left_orders, right_orders):
                with self.subTest(left=left_char, right=right_char):
                    self.assertEqual(
                        compute_geez_top_bar_error(left_char, right_char), 1.0
                    )

    def test_combined_gfer_counts_vowel_and_top_bar_flips(self):
        self.assertEqual(compute_gfer("ለሰ", "ሉሸ"), 1.0)

    def test_geez_metrics_align_equal_length_replacements_with_insertions(self):
        self.assertEqual(compute_gfer("ለ ሰ", "ሉ ሸx"), 0.5)

    def test_geez_metrics_return_none_without_matching_reference_characters(self):
        self.assertIsNone(compute_geez_vowel_order_error("abc", "ለ"))
        self.assertIsNone(compute_geez_top_bar_error("ለ", "ሉ"))
        self.assertIsNone(compute_gfer("abc", "ለ"))

    def test_homophone_normalization_is_opt_in(self):
        self.assertEqual(normalize_amharic_homophones("ሐ ኀ ሠ ዐ ፀ"), "ሀ ሀ ሰ አ ጸ")
        self.assertEqual(compute_cer_wer("ሀ", "ሐ"), (1.0, 1.0))
        self.assertEqual(
            compute_cer_wer(
                normalize_amharic_homophones("ሀ"),
                normalize_amharic_homophones("ሐ"),
            ),
            (0.0, 0.0),
        )


class ImageMetricTests(unittest.TestCase):
    @staticmethod
    def make_page_image():
        image = np.full((128, 128), 45, dtype=np.uint8)
        image[8:120, 10:118] = 238
        cv2.rectangle(image, (18, 18), (110, 108), 210, 1)
        for y in (28, 42, 56, 70, 84, 98):
            cv2.line(image, (26, y), (100, y), 35, 2)
        for x, y in ((35, 32), (63, 46), (45, 60), (78, 74), (53, 88)):
            cv2.rectangle(image, (x, y), (x + 7, y + 5), 20, -1)
        cv2.circle(image, (94, 92), 4, 25, -1)
        return image

    def test_identical_images_have_perfect_ssim_and_infinite_psnr(self):
        image = self.make_page_image()
        self.assertEqual(compute_ssim(image, image.copy()), 1.0)
        self.assertEqual(compute_psnr(image, image.copy()), float("inf"))

    def test_darkened_noisy_image_has_lower_psnr_and_ssim(self):
        reference = self.make_page_image()
        rng = np.random.default_rng(42)
        noise = rng.normal(0, 7, reference.shape)
        degraded = np.clip(reference * 0.8 + noise, 0, 255).astype(np.uint8)
        self.assertLess(compute_psnr(reference, degraded), compute_psnr(reference, reference))
        self.assertLess(compute_ssim(reference, degraded), compute_ssim(reference, reference))

    def test_metrics_convert_bgr_and_grayscale_consistently(self):
        reference = self.make_page_image()
        color = cv2.cvtColor(reference, cv2.COLOR_GRAY2BGR)
        self.assertEqual(compute_psnr(reference, color), float("inf"))
        self.assertEqual(compute_ssim(reference, color), 1.0)

    def test_alignment_improves_psnr_and_ssim_for_shifted_rotated_target(self):
        reference = self.make_page_image()
        transform = cv2.getRotationMatrix2D((64, 64), 2.0, 1.0)
        transform[:, 2] += (4.0, -3.0)
        target = cv2.warpAffine(
            reference,
            transform,
            (128, 128),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=45,
        )

        aligned, aligned_ok, score = align_image_pair(reference, target)

        self.assertTrue(aligned_ok)
        self.assertIsNotNone(score)
        self.assertGreater(compute_psnr(reference, aligned), compute_psnr(reference, target))
        self.assertGreater(compute_ssim(reference, aligned), compute_ssim(reference, target))

    def test_alignment_failure_and_shape_mismatch_are_reported(self):
        blank = np.zeros((32, 32), dtype=np.uint8)
        aligned, aligned_ok, score = align_image_pair(blank, blank.copy())
        self.assertFalse(aligned_ok)
        self.assertIsNone(score)
        np.testing.assert_array_equal(aligned, blank)

        target = np.zeros((30, 32), dtype=np.uint8)
        aligned, aligned_ok, score = align_image_pair(blank, target)
        self.assertFalse(aligned_ok)
        self.assertIsNone(score)
        self.assertIs(aligned, target)

    def test_image_metrics_reject_mismatched_shapes(self):
        image = self.make_page_image()
        smaller = image[:64, :64]
        with self.assertRaisesRegex(ValueError, "matching grayscale shapes"):
            compute_psnr(image, smaller)
        with self.assertRaisesRegex(ValueError, "matching grayscale shapes"):
            compute_ssim(image, smaller)


if __name__ == "__main__":
    unittest.main()
