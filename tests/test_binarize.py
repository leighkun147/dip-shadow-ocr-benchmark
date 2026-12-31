import unittest

import cv2
import numpy as np
from skimage.filters import threshold_sauvola

from src.binarize import binarize_sauvola


class SauvolaTests(unittest.TestCase):
    def test_cv2_implementation_preserves_sauvola_thresholds_at_edges(self):
        rng = np.random.default_rng(42)
        image = rng.integers(0, 256, size=(83, 101), dtype=np.uint8)
        for window_size in (3, 15, 31):
            with self.subTest(window_size=window_size):
                expected_threshold = threshold_sauvola(
                    image, window_size=window_size, k=0.2, r=128.0
                )
                expected = np.where(image > expected_threshold, 255, 0).astype(
                    np.uint8
                )
                actual = binarize_sauvola(image, window_size=window_size)
                np.testing.assert_array_equal(actual, expected)


if __name__ == "__main__":
    unittest.main()
