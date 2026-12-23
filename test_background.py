"""The background must never contain the person who is about to vanish."""

import threading
import unittest

import numpy as np

from local_app import vanish_cam as app
from local_app.itachi_cam import background as room
from local_app.itachi_cam.blend import blend

WIDTH, HEIGHT = 320, 180
FACE = (0.40, 0.20, 0.60, 0.55)


def empty_room(rng):
    x = np.linspace(60, 180, WIDTH, dtype=np.float32)[None, :, None]
    picture = np.repeat(np.repeat(x, HEIGHT, 0), 3, 2)
    return np.clip(picture + rng.normal(0, 2, picture.shape), 0, 255).astype(np.uint8)


def with_person(picture, shift=0):
    picture = picture.copy()
    picture[int(HEIGHT * .2):, int(WIDTH * .38) + shift:int(WIDTH * .62) + shift] = (40, 60, 230)
    return picture


class Scene:
    """Play a list of (seconds, frame maker, face, coverage) at 30 frames per second."""

    def __init__(self):
        self.rng = np.random.default_rng(4)
        self.person = (None, 0.0)
        self.capture = room.BackgroundCapture(lambda frame: self.person)
        self.now = 0.0

    def play(self, seconds, person=False, face=None, coverage=0.0, moving=False):
        self.person = (face, coverage)
        for index in range(round(seconds * 30)):
            picture = empty_room(self.rng)
            if person:
                picture = with_person(picture, (index * 3) % 40 if moving else 0)
            self.now += 1 / 30
            result = self.capture.update(picture, self.now)
            if result is not None:
                return result
        return None


class BackgroundCaptureTests(unittest.TestCase):
    def assert_empty(self, background):
        self.assertIsNotNone(background)
        expected = empty_room(np.random.default_rng(9)).astype(int)
        self.assertLess(np.abs(background.astype(int) - expected).max(), 14)

    def test_waits_as_long_as_the_person_stays(self):
        scene = Scene()
        self.assertIsNone(scene.play(40, person=True, face=FACE, coverage=0.2))
        self.assertEqual(scene.capture.status, room.VISIBLE)

    def test_takes_the_empty_room_soon_after_the_person_leaves(self):
        scene = Scene()
        self.assertIsNone(scene.play(5, person=True, face=FACE, coverage=0.2))
        left_at = scene.now
        self.assert_empty(scene.play(5))
        self.assertLess(scene.now - left_at, 2.0)

    def test_hidden_face_is_not_an_empty_room(self):
        scene = Scene()
        self.assertIsNone(scene.play(3, person=True, face=FACE, coverage=0.2))
        self.assertIsNone(scene.play(20, person=True, coverage=0.2))
        self.assertEqual(scene.capture.status, room.VISIBLE)

    def test_furniture_taken_for_a_person_only_delays_the_capture(self):
        scene = Scene()
        self.assertIsNone(scene.play(3, person=True, face=FACE, coverage=0.5))
        self.assertIsNone(scene.play(3.5, coverage=0.4))
        self.assert_empty(scene.play(2, coverage=0.4))

    def test_movement_restarts_the_window(self):
        scene = Scene()
        self.assertIsNone(scene.play(6, person=True, moving=True))
        self.assertEqual(scene.capture.status, room.MOVING)
        self.assert_empty(scene.play(2))

    def test_blinking_lights_do_not_prevent_the_capture(self):
        capture = room.BackgroundCapture(lambda frame: (None, 0.0))
        rng = np.random.default_rng(2)
        taken = None
        for index in range(60):
            picture = empty_room(rng)
            if index // 6 % 2:
                picture[20:44, 250:280] = 255  # 1.25% of the frame.
            taken = capture.update(picture, index / 30)
            if taken is not None:
                break
        self.assertIsNotNone(taken)

    def test_can_be_forced_and_reset(self):
        scene = Scene()
        scene.play(3, person=True, face=FACE, coverage=0.2)
        scene.capture.force()
        self.assertIsNotNone(scene.play(2, person=True, face=FACE, coverage=0.2))
        scene.capture.reset()
        self.assertIsNone(scene.play(5, person=True, face=FACE, coverage=0.2))


class BlendTests(unittest.TestCase):
    def test_matches_the_floating_point_formula(self):
        rng = np.random.default_rng(1)
        person, background = rng.integers(0, 256, (2, 60, 80, 3), dtype=np.uint8)
        alpha = rng.random((60, 80), np.float32)
        alpha[:10], alpha[10:20] = 0.0, 1.0
        exact = person * alpha[:, :, None] + background * (1.0 - alpha[:, :, None])
        result = blend(person, background, alpha)
        self.assertLessEqual(np.abs(result - exact).max(), 1.0)
        np.testing.assert_array_equal(result[:10], background[:10])
        np.testing.assert_array_equal(result[10:20], person[10:20])


class RecognitionWorkerTests(unittest.TestCase):
    def test_slow_recognition_never_blocks_and_reports_once(self):
        release = threading.Event()
        worker = app.RecognitionWorker(lambda ms: release.wait(5) and ms)
        try:
            worker.submit("context", 7)
            self.assertFalse(worker.idle)
            self.assertIsNone(worker.poll())
            release.set()
            worker.pending[0].result(5)
            self.assertEqual(worker.poll(), (7, "context"))
            self.assertTrue(worker.idle)
            self.assertIsNone(worker.poll())
        finally:
            release.set()
            worker.close()

    def test_errors_reach_the_video_loop(self):
        def fail():
            raise RuntimeError("model failed")
        worker = app.RecognitionWorker(fail)
        try:
            worker.submit(None)
            worker.pending[0].exception(5)
            with self.assertRaisesRegex(RuntimeError, "model failed"):
                worker.poll()
        finally:
            worker.close()


if __name__ == "__main__":
    unittest.main()
