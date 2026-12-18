"""Unit tests for the smoothing pipeline: mask refinement/tracking, exposure
matching, background capture and the dissolve renderer."""

import unittest

import numpy as np

try:
    from local_app import vanish_cam as app
except ImportError:  # flat layout of this fork
    import vanish_cam as app


def textured(height=48, width=64, seed=0):
    return np.random.default_rng(seed).integers(40, 200, (height, width, 3), dtype=np.uint8)


class RefineMaskTests(unittest.TestCase):
    def test_confident_body_is_opaque_and_background_is_clear(self):
        raw = np.zeros((9, 16), np.float32)
        raw[:, 8:] = 0.9
        mask = app.refine_mask(raw, 160, 90)
        self.assertGreater(mask[45, 150], 0.99)
        self.assertLess(mask[45, 5], 0.01)

    def test_curve_is_monotonic(self):
        values = np.linspace(0, 1, 50, dtype=np.float32)[None, :].repeat(4, 0)
        mask = app.refine_mask(values, 200, 16)
        self.assertTrue(np.all(np.diff(mask[8]) >= -1e-6))


class MaskTrackerTests(unittest.TestCase):
    def test_static_picture_damps_model_flicker(self):
        frame = textured()
        tracker = app.MaskTracker()
        high, low = np.full((48, 64), 0.9, np.float32), np.full((48, 64), 0.1, np.float32)
        tracker.update(high, frame)
        out = tracker.update(low, frame.copy())
        self.assertGreater(float(out.mean()), 0.5)  # moved only part of the way to 0.1

    def test_moving_picture_takes_the_fresh_mask(self):
        tracker = app.MaskTracker()
        dark, bright = np.zeros((48, 64, 3), np.uint8), np.full((48, 64, 3), 200, np.uint8)
        tracker.update(np.ones((48, 64), np.float32), dark)
        fresh = np.zeros((48, 64), np.float32)
        out = tracker.update(fresh, bright)
        np.testing.assert_allclose(out, fresh, atol=1e-5)

    def test_reset_and_size_change_restart_from_fresh_mask(self):
        tracker = app.MaskTracker()
        frame = textured()
        tracker.update(np.ones((48, 64), np.float32), frame)
        tracker.reset()
        fresh = np.zeros((48, 64), np.float32)
        np.testing.assert_array_equal(tracker.update(fresh, frame), fresh)
        small = np.zeros((24, 32), np.float32)
        self.assertEqual(tracker.update(small, textured(24, 32)).shape, (24, 32))


class MatchExposureTests(unittest.TestCase):
    def test_background_follows_a_brighter_live_feed(self):
        background = np.full((120, 160, 3), 100, np.uint8)
        frame = np.full((120, 160, 3), 110, np.uint8)
        mask = np.zeros((120, 160), np.float32)
        mask[30:90, 60:100] = 1.0
        matched = app.match_exposure(background, frame, mask)
        self.assertAlmostEqual(float(matched.mean()), 110.0, delta=1.5)

    def test_no_usable_background_pixels_keeps_the_original(self):
        background = np.full((120, 160, 3), 100, np.uint8)
        frame = np.full((120, 160, 3), 130, np.uint8)
        self.assertIs(app.match_exposure(background, frame, np.ones((120, 160), np.float32)), background)

    def test_unchanged_exposure_is_a_no_op(self):
        background = textured(120, 160)
        mask = np.zeros((120, 160), np.float32)
        self.assertIs(app.match_exposure(background, background.copy(), mask), background)


class BackgroundCaptureTests(unittest.TestCase):
    def feed(self, capture, frames, start=0.0, step=1 / 30):
        for index, frame in enumerate(frames):
            capture.add(start + index * step, frame)

    def test_still_scene_is_ready_at_once(self):
        capture = app.BackgroundCapture()
        base = textured(72, 96)
        self.feed(capture, [base.copy() for _ in range(20)])
        self.assertTrue(capture.ready(0.0))
        np.testing.assert_array_equal(capture.build(), base)

    def test_person_leaving_is_excluded_and_capture_waits_for_stillness(self):
        capture = app.BackgroundCapture()
        base = textured(72, 96)
        walking = []
        for step in range(12):  # a block sweeping across the picture
            frame = base.copy()
            frame[10:60, step * 6:step * 6 + 24] = 250
            walking.append(frame)
        self.feed(capture, walking)
        self.assertFalse(capture.ready(0.0))  # still moving
        self.feed(capture, [base.copy() for _ in range(10)], start=12 / 30)
        self.assertFalse(capture.ready(0.3))  # only ~0.3 s still so far
        self.feed(capture, [base.copy() for _ in range(10)], start=22 / 30)
        self.assertTrue(capture.ready(0.7))
        np.testing.assert_array_equal(capture.build(), base)  # no trace of the block

    def test_endless_movement_gives_up_after_the_extra_time(self):
        capture = app.BackgroundCapture()
        base = textured(72, 96)
        frames = []
        for step in range(30):
            frame = base.copy()
            frame[10:60, (step * 7) % 70:(step * 7) % 70 + 24] = 250
            frames.append(frame)
        self.feed(capture, frames)
        self.assertFalse(capture.ready(app.BACKGROUND_MAX_EXTRA_SECONDS - 0.1))
        self.assertTrue(capture.ready(app.BACKGROUND_MAX_EXTRA_SECONDS))
        self.assertIsNotNone(capture.build())

    def test_empty_capture_has_no_background(self):
        capture = app.BackgroundCapture()
        self.assertTrue(capture.ready(0.0))
        self.assertIsNone(capture.build())


class DissolveTests(unittest.TestCase):
    def setUp(self):
        self.height, self.width = 60, 80
        self.frame = textured(self.height, self.width, 1)
        self.background = textured(self.height, self.width, 2)
        self.field, self.sparkle = app.make_dissolve_fields(self.height, self.width)

    def test_first_frame_is_the_live_feed(self):
        mask = np.ones((self.height, self.width), np.float32)
        out = app.apply_dissolve(self.frame, self.background, mask, 0.0, self.field, self.sparkle, 1.0)
        np.testing.assert_array_equal(out, self.frame)

    def test_lead_in_fades_to_the_stored_background_outside_the_body(self):
        mask = np.zeros((self.height, self.width), np.float32)
        mask[20:40, 30:50] = 1.0
        half = app.apply_dissolve(self.frame, self.background, mask, 0.01, self.field, self.sparkle, 0.5)
        full = app.apply_dissolve(self.frame, self.background, mask, 0.01, self.field, self.sparkle, 0.0)
        np.testing.assert_array_equal(full[0, 0], self.background[0, 0])
        expected = (self.frame[0, 0].astype(float) + self.background[0, 0]) / 2
        np.testing.assert_allclose(half[0, 0], expected, atol=1.0)

    def test_sparkles_do_not_pop_when_the_mask_crosses_the_old_threshold(self):
        # The old glow switched on/off at mask > 0.48; frame-to-frame mask noise
        # around that value must now change the picture only slightly.
        body = np.zeros((self.height, self.width), np.float32)
        body[:] = 1.0
        outs = []
        for value in (0.46, 0.50):
            mask = body * value
            outs.append(app.apply_dissolve(self.frame, self.background, mask, 0.5,
                                           self.field, np.full_like(self.sparkle, 0.9)).astype(int))
        self.assertLess(np.abs(outs[0] - outs[1]).max(), 40)

    def test_completed_dissolve_is_exactly_the_background(self):
        mask = np.ones((self.height, self.width), np.float32)
        out = app.apply_dissolve(self.frame, self.background, mask, 1.0, self.field, self.sparkle)
        np.testing.assert_array_equal(out, self.background)

    def test_front_is_narrower_than_before(self):
        # Semi-transparent share of the frame at mid dissolve (the "ghost" look).
        white = np.full((200, 200, 3), 255, np.uint8)
        black = np.zeros_like(white)
        field, _ = app.make_dissolve_fields(200, 200)
        out = app.apply_dissolve(white, black, np.ones((200, 200), np.float32), 0.5, field,
                                 np.zeros((200, 200), np.float32))
        alpha = out[:, :, 0] / 255.0
        translucent = float(((alpha > 0.15) & (alpha < 0.85)).mean())
        self.assertLess(translucent, 0.10)  # 0.079 now, 0.121 with the old +-0.09 band


if __name__ == "__main__":
    unittest.main()
