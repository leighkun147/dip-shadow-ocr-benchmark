import unittest

from src.metrics import (
    GEEZ_CONSONANT_ORDERS,
    GEEZ_TOP_BAR_PAIRS,
    compute_cer_wer,
    compute_geez_top_bar_error,
    compute_geez_vowel_order_error,
    compute_gfer,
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

    def test_tder_aligns_pair_flip_when_text_lengths_differ(self):
        self.assertEqual(compute_turkish_char_error("a i b", "a ı bx"), 1.0)

    def test_tder_ignores_non_pair_substitutions_and_deletions(self):
        self.assertEqual(compute_turkish_char_error("iı", "x"), 0.0)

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


if __name__ == "__main__":
    unittest.main()
