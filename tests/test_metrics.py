import unittest

from src.metrics import (
    compute_cer_wer,
    compute_turkish_char_error,
    count_turkish_characters,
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


if __name__ == "__main__":
    unittest.main()
