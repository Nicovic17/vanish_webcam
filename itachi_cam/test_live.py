"""Regression checks for camera recovery, the chest seal, and live phase transitions."""

import queue
import tempfile
import time
import unittest
from contextlib import ExitStack, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from . import camera, main, tracking


class FrameGrabberTests(unittest.TestCase):
    def test_timeout_returns_no_new_frame_and_capture_recovers(self):
        incoming = queue.Queue()
        cap = MagicMock()

        def read():
            try:
                return incoming.get(timeout=0.01)
            except queue.Empty:
                return False, None

        cap.read.side_effect = read
        grabber = main.FrameGrabber(cap)
        try:
            frame = np.full((12, 16, 3), 100, np.uint8)
            incoming.put((True, frame))
            received, serial = grabber.read(0)
            self.assertIs(received, frame)
            self.assertEqual(grabber.read(serial, 0.03), (None, serial))
            deadline = time.monotonic() + 2
            while not grabber.failed and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertTrue(grabber.failed)
            incoming.put((True, frame))
            received, new_serial = grabber.read(serial)
            self.assertIs(received, frame)
            self.assertGreater(new_serial, serial)
            self.assertFalse(grabber.failed)
        finally:
            self.assertTrue(grabber.close())
        cap.release.assert_called_once()

    def test_dark_textured_image_is_not_a_black_signal(self):
        dark = np.tile(np.arange(9, 17, dtype=np.uint8).repeat(8), (64, 1))
        image = np.repeat(dark[:, :, None], 3, axis=2)
        self.assertFalse(camera.is_black(image))
        self.assertTrue(camera.is_black(np.zeros_like(image)))
        self.assertTrue(camera.is_black(np.full_like(image, 16)))

    def test_mac_fallback_releases_the_black_capture_before_retrying(self):
        first, second = MagicMock(), MagicMock()
        black, real = np.zeros((16, 16, 3), np.uint8), np.full((16, 16, 3), 90, np.uint8)

        def open_capture(index, backend, fourcc, width, height, fps):
            if backend == cv2.CAP_AVFOUNDATION:
                return first
            first.release.assert_called_once()
            return second

        with patch.object(camera, "WINDOWS", False), patch.object(camera, "MACOS", True), \
             patch.object(camera, "_open", side_effect=open_capture), \
             patch.object(camera, "_probe", side_effect=[(black, False), (real, True)]):
            opened = camera.open_camera(0, 1280, 720, 30)
        self.assertIs(opened.cap, second)
        self.assertFalse(opened.black)


def hand_points(cx, cy, side=1, width=320, height=240):
    points = np.repeat([[cx, cy]], 21, axis=0).astype(float)
    points[0] = (cx, cy + 24)
    points[5] = (cx + side * 10, cy + 2)
    points[9] = (cx, cy - 5)
    points[13] = (cx - side * 5, cy + 2)
    points[17] = (cx - side * 10, cy + 6)
    for i in (4, 8, 12, 16, 20):
        points[i] = (cx + side * 16, cy - 18)
    return [SimpleNamespace(x=x / width, y=y / height) for x, y in points]


class SealTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((240, 320), np.float32)
        self.mask[25:, 80:240] = 1

    def test_close_hands_at_chest_pass_but_separated_and_off_center_do_not(self):
        left, right = hand_points(138, 133), hand_points(182, 133, -1)
        self.assertTrue(tracking.hands_touch_at_chest([left, right], self.mask))
        self.assertFalse(tracking.hands_touch_at_chest([left], self.mask))
        separated = hand_points(230, 133, -1)
        self.assertFalse(tracking.hands_touch_at_chest([left, separated], self.mask))
        self.assertFalse(tracking.hands_touch_at_chest(
            [hand_points(138, 20), hand_points(182, 20, -1)], self.mask))

    def test_distinct_hands_from_video_and_crop_can_complete_a_seal(self):
        left, right = hand_points(138, 133), hand_points(182, 133, -1)
        # Crop around the test mask: x=40..280, y=51..240.
        crop_right = [SimpleNamespace(x=(p.x * 320 - 40) / 240,
                                      y=(p.y * 240 - 51) / 189) for p in right]
        side = lambda name: [SimpleNamespace(category_name=name, score=0.9)]
        video = MagicMock()
        video.detect_for_video.return_value = SimpleNamespace(hand_landmarks=[left], handedness=[side("Left")])
        alternate = MagicMock()
        alternate.detect.side_effect = [
            SimpleNamespace(hand_landmarks=[crop_right], handedness=[side("Right")]),
            SimpleNamespace(hand_landmarks=[], handedness=[]),
        ]
        with patch.object(tracking.vision.HandLandmarker, "create_from_options",
                          side_effect=[video, alternate]):
            seal = tracking.HandSeal()
        image = tracking.to_mp(np.full((240, 320, 3), 100, np.uint8))
        self.assertTrue(seal(image, 100, self.mask))
        self.assertEqual(seal.last_hand_count, 2)

    def test_rotated_retry_maps_landmarks_back_to_the_chest(self):
        hands = [hand_points(138, 133), hand_points(182, 133, -1)]
        rotated = [[SimpleNamespace(x=(p.y * 240 - 51) / 189,
                                    y=1 - (p.x * 320 - 40) / 240) for p in hand] for hand in hands]
        empty = SimpleNamespace(hand_landmarks=[], handedness=[])
        video, alternate = MagicMock(), MagicMock()
        video.detect_for_video.return_value = empty
        alternate.detect.side_effect = [empty, SimpleNamespace(hand_landmarks=rotated, handedness=[])]
        with patch.object(tracking.vision.HandLandmarker, "create_from_options",
                          side_effect=[video, alternate]):
            seal = tracking.HandSeal()
        image = tracking.to_mp(np.full((240, 320, 3), 100, np.uint8))
        self.assertTrue(seal(image, 100, self.mask))

    def test_gate_only_rearms_after_the_seal_is_released(self):
        gate = tracking.GestureGate()
        self.assertTrue(gate.update(True, 0.0))
        self.assertFalse(gate.update(True, 1.0))
        self.assertFalse(gate.update(False, 2.0))
        self.assertFalse(gate.update(True, 2.2))
        self.assertFalse(gate.update(False, 3.0))
        self.assertFalse(gate.update(False, 3.5))
        self.assertTrue(gate.update(True, 3.6))


class SegmenterTests(unittest.TestCase):
    def test_static_dropout_is_damped_but_moving_edge_follows_the_frame(self):
        raw = np.zeros((288, 512), np.float32)
        raw[60:260, 60:180] = 1
        frame = np.full((144, 256, 3), 150, np.uint8)
        frame[30:130, 30:90] = 40
        task = MagicMock()
        task.segment_for_video.side_effect = [
            SimpleNamespace(confidence_masks=[SimpleNamespace(numpy_view=lambda r=r: r)])
            for r in (raw, np.zeros_like(raw), np.roll(raw, 160, axis=1))
        ]
        with patch.object(tracking.vision.ImageSegmenter, "create_from_options", return_value=task):
            seg = tracking.Segmenter()
        seg(frame, 0, 256, 144)
        mask, removal = seg(frame, 33, 256, 144)
        self.assertGreater(mask[80, 60], 0.95)
        self.assertGreater(removal[80, 60], 0.95)
        moved = np.full_like(frame, 150)
        moved[30:130, 110:170] = 40
        mask, _ = seg(moved, 66, 256, 144)
        self.assertLess(mask[80, 60], 0.05)
        self.assertGreater(mask[80, 140], 0.95)


class LiveLoopTests(unittest.TestCase):
    def test_fresh_frames_calibrate_and_both_seals_complete_the_cycle(self):
        clock = SimpleNamespace(now=0.0)
        frame = np.full((144, 256, 3), 120, np.uint8)
        mask = np.ones(frame.shape[:2], np.float32)
        grabber = MagicMock()

        def read(serial, timeout):
            clock.now += 0.1
            if 3.75 < clock.now < 3.85:
                # A single timeout must not be treated as a new calibration sample.
                return None, serial
            return frame, serial + 1

        grabber.read.side_effect = read
        renderer = MagicMock()
        renderer.ctx.error = "GL_NO_ERROR"
        renderer.composite.return_value = frame
        effect = MagicMock()
        effect.render.return_value = frame
        segmenter = MagicMock(return_value=(mask, mask))
        hands = MagicMock(side_effect=lambda *args: 4.4 <= clock.now < 4.8 or 10.3 <= clock.now < 10.7)
        hands.last_hand_count = 2
        statuses = []
        args = main.parse_args(["--camera", "0", "--no-sound", "--no-virtual-camera"])
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack, redirect_stdout(StringIO()):
            state_log = Path(tmp) / "state.log"
            patches = {
                "STATE_LOG": state_log,
                "SoundPlayer": MagicMock(),
                "open_camera": MagicMock(return_value=camera.OpenedCamera(MagicMock(), frame, "fake", False)),
                "FrameGrabber": MagicMock(return_value=grabber),
                "Renderer": MagicMock(return_value=renderer),
                "Segmenter": MagicMock(return_value=segmenter),
                "HandSeal": MagicMock(return_value=hands),
                "EyeTracker": MagicMock(return_value=MagicMock(face_center=None)),
                "open_virtual_camera": MagicMock(return_value=None),
                "ItachiEffect": MagicMock(return_value=effect),
                "hud": MagicMock(side_effect=lambda image, text: statuses.append((clock.now, text)) or image),
            }
            for name, value in patches.items():
                stack.enter_context(patch.object(main, name, value))
            stack.enter_context(patch.object(main.time, "perf_counter", side_effect=lambda: clock.now))
            for name in ("namedWindow", "resizeWindow", "imshow", "destroyAllWindows"):
                stack.enter_context(patch.object(cv2, name))
            stack.enter_context(patch.object(cv2, "getWindowProperty", return_value=1))
            stack.enter_context(patch.object(cv2, "waitKey", side_effect=lambda _: ord("q") if clock.now >= 15 else -1))
            self.assertEqual(main.run(args), 0)
            entries = state_log.read_text().splitlines()
        self.assertEqual([entry.split("phase=")[1].split()[0] for entry in entries],
                         ["calibrating", "ready", "disappearing", "vanished", "appearing", "ready"])
        self.assertIn("gesture=HandSeal", entries[2])
        self.assertIn("gesture=HandSeal", entries[4])
        first_ready = next(t for t, status in statuses if status.startswith("READY"))
        self.assertTrue(4.0 <= first_ready <= 4.2, first_ready)
        self.assertTrue(any(text.startswith("INVISIBLE") for _, text in statuses))
        self.assertTrue(any(text.startswith("NO SIGNAL") for _, text in statuses))
        renderer.upload_plate.assert_called_once()
        self.assertGreater(effect.render.call_count, 80)
        self.assertGreater(renderer.ctx.__enter__.call_count, 80)


if __name__ == "__main__":
    unittest.main()
