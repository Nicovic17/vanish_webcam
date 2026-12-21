import unittest

import numpy as np

from local_app.blending import blend
from local_app import vanish_cam as app


class BlendTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.fg = rng.integers(0, 256, (40, 60, 3), dtype=np.uint8)
        self.bg = rng.integers(0, 256, (40, 60, 3), dtype=np.uint8)

    def test_matches_float_formula_within_one_level(self):
        alpha = np.random.default_rng(4).random((40, 60)).astype(np.float32)
        expected = self.fg * alpha[:, :, None] + self.bg * (1 - alpha[:, :, None])
        for shape in ((40, 60), (40, 60, 1)):
            result = blend(self.fg, self.bg, alpha.reshape(shape))
            self.assertEqual(result.dtype, np.uint8)
            self.assertLessEqual(np.abs(result - expected).max(), 1.0)

    def test_extremes_are_exact_and_alpha_is_clipped(self):
        np.testing.assert_array_equal(blend(self.fg, self.bg, np.ones((40, 60), np.float32)), self.fg)
        np.testing.assert_array_equal(blend(self.fg, self.bg, np.zeros((40, 60), np.float32)), self.bg)
        np.testing.assert_array_equal(blend(self.fg, self.bg, np.full((40, 60), 3.0, np.float32)), self.fg)
        np.testing.assert_array_equal(blend(self.fg, self.bg, 0.0), self.bg)

    def test_works_on_frame_regions(self):
        frame = np.zeros((100, 100, 3), np.uint8)
        region = frame[10:50, 20:80]
        region[:] = blend(self.fg, region, np.ones((40, 60), np.float32))
        np.testing.assert_array_equal(frame[10:50, 20:80], self.fg)


class BackgroundTests(unittest.TestCase):
    def test_median_ignores_someone_walking_through(self):
        empty = np.full((8, 8, 3), 50, np.uint8)
        walker = empty.copy()
        walker[2:6, 2:6] = 220
        samples = [empty] * 5 + [walker] * 2
        np.testing.assert_array_equal(app.median_background(samples), empty)
        np.testing.assert_array_equal(app.median_background([walker]), walker)


if __name__ == "__main__":
    unittest.main()
