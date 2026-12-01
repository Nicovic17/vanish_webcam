import argparse
import sys
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np

from local_app import vanish_cam as app


def arguments(**overrides):
    values = dict(
        camera=0, width=960, height=540, fps=30.0, fullscreen=False,
        no_mirror=True, virtual_camera=None, virtual_backend=None, virtual_device=None,
        gesture_debug=False, mode="naruto",
    )
    values.update(overrides)
    return argparse.Namespace(**values)


def drawn_texts(call_under_test):
    texts = []
    def record(image, text, origin, font, scale, color, thickness=1, *rest):
        width = app.cv2.getTextSize(text, font, scale, thickness)[0][0]
        texts.append((image.shape[1], text, origin[0], width))
    with patch.object(app.cv2, "putText", side_effect=record):
        call_under_test()
    return texts


class VirtualCameraTests(unittest.TestCase):
    def test_bgr_format_and_actual_frame_dimensions(self):
        camera = Mock(device="OBS Virtual Camera")
        module = SimpleNamespace(Camera=Mock(return_value=camera), PixelFormat=SimpleNamespace(BGR="BGR"))
        with patch.dict("sys.modules", pyvirtualcam=module):
            self.assertIs(app.open_virtual_camera(arguments(), 640, 480), camera)
        module.Camera.assert_called_once_with(
            width=640, height=480, fps=30.0, fmt="BGR", backend=None, device=None,
        )

    def test_unavailable_driver_auto_falls_back_but_explicit_mode_fails(self):
        module = SimpleNamespace(Camera=Mock(side_effect=RuntimeError("driver missing")),
                                 PixelFormat=SimpleNamespace(BGR="BGR"))
        with patch.dict("sys.modules", pyvirtualcam=module), patch("builtins.print"):
            self.assertIsNone(app.open_virtual_camera(arguments(), 640, 480))
            for options in (dict(virtual_camera=True), dict(virtual_backend="obs")):
                with self.assertRaisesRegex(RuntimeError, "driver missing"):
                    app.open_virtual_camera(arguments(**options), 640, 480)

    def test_disabled_camera_does_not_open_device(self):
        module = SimpleNamespace(Camera=Mock())
        with patch.dict("sys.modules", pyvirtualcam=module):
            self.assertIsNone(app.open_virtual_camera(arguments(virtual_camera=False), 640, 480))
        module.Camera.assert_not_called()

    def test_send_preserves_colors_and_handles_noncontiguous_frames(self):
        camera = Mock(width=40, height=24)
        frame = np.zeros((24, 40, 3), np.uint8)
        frame[:] = (10, 70, 200)  # BGR: do not swap red and blue.
        app.send_virtual_frame(camera, frame[:, ::-1])
        sent = camera.send.call_args.args[0]
        self.assertTrue(sent.flags.c_contiguous)
        np.testing.assert_array_equal(sent, frame)

    def test_send_resizes_if_input_resolution_changes(self):
        camera = Mock(width=40, height=24)
        app.send_virtual_frame(camera, np.full((48, 80, 3), 42, np.uint8))
        sent = camera.send.call_args.args[0]
        self.assertEqual(sent.shape, (24, 40, 3))
        self.assertTrue((sent == 42).all())


class MenuTests(unittest.TestCase):
    def test_menu_is_english_and_fits(self):
        with patch.object(app.cv2, "namedWindow"), patch.object(app.cv2, "setMouseCallback"), \
             patch.object(app.cv2, "imshow"), patch.object(app.cv2, "destroyWindow"), \
             patch.object(app.cv2, "waitKey", return_value=ord("1")), \
             patch.object(app.cv2, "getWindowProperty", return_value=1):
            texts = drawn_texts(app.choose_mode)
        self.assertEqual([text for _, text, _, _ in texts], [
            "CHOOSE YOUR VANISH", "1  NARUTO VANISH", "Palms together  /  smoke and log",
            "2  GOKU", "Two fingers on forehead  /  adjustable hold time",
        ])
        for window_width, text, left, width in texts:
            self.assertLessEqual(left + width, window_width - 65, text)

    def test_camera_picker_text_fits(self):
        camera = Mock()
        camera.read.return_value = (True, np.zeros((24, 40, 3), np.uint8))
        for opened in (camera, RuntimeError("missing")):
            with self.subTest(opened=opened), \
                 patch.object(app, "open_camera", side_effect=(opened,)), \
                 patch.object(app.cv2, "namedWindow"), patch.object(app.cv2, "setMouseCallback"), \
                 patch.object(app.cv2, "imshow"), patch.object(app.cv2, "destroyWindow"), \
                 patch.object(app.cv2, "getWindowProperty", return_value=1), \
                 patch.object(app.cv2, "waitKey", side_effect=(27,)):
                texts = drawn_texts(app.choose_camera)
            self.assertNotEqual([], texts)
            for window_width, text, left, width in texts:
                self.assertLessEqual(left + width, window_width - 70, text)
            drawn = [text for _, text, _, _ in texts]
            self.assertIn("CHOOSE THE WEBCAM", drawn)
            self.assertIn("USE THIS WEBCAM", drawn)

    def test_removed_modes_are_rejected_on_command_line(self):
        for mode in ("normal", "particles", "itachi"):
            with self.subTest(mode=mode), \
                 patch.object(sys, "argv", ["vanish_cam.py", "--mode", mode]), \
                 patch("sys.stderr"), self.assertRaises(SystemExit):
                app.parse_args()

    def test_camera_selector_previews_and_switches_devices(self):
        cameras = [Mock(), Mock()]
        for camera in cameras:
            camera.read.return_value = (True, np.zeros((24, 40, 3), np.uint8))
        with patch.object(app, "open_camera", side_effect=cameras) as opening, \
             patch.object(app.cv2, "namedWindow"), \
             patch.object(app.cv2, "setMouseCallback"), \
             patch.object(app.cv2, "imshow"), \
             patch.object(app.cv2, "destroyWindow"), \
             patch.object(app.cv2, "getWindowProperty", return_value=1), \
             patch.object(app.cv2, "waitKey", side_effect=(ord("1"), 13)):
            self.assertEqual(app.choose_camera(), 1)
        opening.assert_has_calls((call(0, 640, 360), call(1, 640, 360)))
        for camera in cameras:
            camera.release.assert_called_once()

    def test_camera_selector_waits_for_an_available_device(self):
        camera = Mock()
        camera.read.return_value = (True, np.zeros((24, 40, 3), np.uint8))
        with patch.object(app, "open_camera", side_effect=(RuntimeError("missing"), camera)), \
             patch.object(app.cv2, "namedWindow"), \
             patch.object(app.cv2, "setMouseCallback"), \
             patch.object(app.cv2, "imshow"), \
             patch.object(app.cv2, "destroyWindow"), \
             patch.object(app.cv2, "getWindowProperty", return_value=1), \
             patch.object(app.cv2, "waitKey", side_effect=(13, ord("1"), 13)):
            self.assertEqual(app.choose_camera(), 1)
        camera.release.assert_called_once()

    def test_camera_selector_waits_for_first_preview_frame(self):
        camera = Mock()
        camera.read.side_effect = (
            (False, None),
            (True, np.zeros((24, 40, 3), np.uint8)),
        )
        with patch.object(app, "open_camera", return_value=camera), \
             patch.object(app.cv2, "namedWindow"), \
             patch.object(app.cv2, "setMouseCallback"), \
             patch.object(app.cv2, "imshow"), \
             patch.object(app.cv2, "destroyWindow"), \
             patch.object(app.cv2, "getWindowProperty", return_value=1), \
             patch.object(app.cv2, "waitKey", side_effect=(13, 13)):
            self.assertEqual(app.choose_camera(), 0)
        self.assertEqual(camera.read.call_count, 2)
        camera.release.assert_called_once()

    def test_run_uses_selected_camera_when_not_set_on_command_line(self):
        args = arguments(mode="goku", camera=None)
        with patch.object(app, "parse_args", return_value=args), \
             patch.object(app, "choose_camera", return_value=2) as menu, \
             patch.object(app, "choose_goku_delay", return_value=0.5), \
             patch.object(app, "run_camera", return_value=0) as camera:
            self.assertEqual(app.run(), 0)
        menu.assert_called_once_with(mirror=False)
        self.assertEqual(camera.call_args.args[0].camera, 2)
        self.assertEqual(camera.call_args.args[0].goku_delay, 0.5)

    def test_run_opens_menu_when_mode_not_given(self):
        with patch.object(app, "parse_args", return_value=arguments(mode=None)), \
             patch.object(app, "choose_mode", return_value="naruto") as menu, \
             patch.object(app, "run_camera", return_value=0) as camera:
            self.assertEqual(app.run(), 0)
        menu.assert_called_once_with()
        self.assertEqual(camera.call_args.args[2], "naruto")

    def test_goku_can_be_selected_with_two(self):
        with patch.object(app.cv2, "namedWindow"), patch.object(app.cv2, "setMouseCallback"), \
             patch.object(app.cv2, "imshow"), patch.object(app.cv2, "destroyWindow"), \
             patch.object(app.cv2, "waitKey", return_value=ord("2")), \
             patch.object(app.cv2, "getWindowProperty", return_value=1):
            self.assertEqual(app.choose_mode(), "goku")

    def test_removed_menu_keys_are_ignored(self):
        with patch.object(app.cv2, "namedWindow"), patch.object(app.cv2, "setMouseCallback"), \
             patch.object(app.cv2, "imshow"), patch.object(app.cv2, "destroyWindow"), \
             patch.object(app.cv2, "waitKey", side_effect=[ord("3"), ord("4"), ord("5"), ord("1")]) as key, \
             patch.object(app.cv2, "getWindowProperty", return_value=1):
            self.assertEqual(app.choose_mode(), "naruto")
        self.assertEqual(key.call_count, 4)


class VideoLoopTests(unittest.TestCase):
    def run_mock_video(self, send_error=None):
        times = (0.0, 3.6, 4.1, 4.3, 4.5)  # Calibration ends on frame 2; 3-4 look for palms.
        clock = [0.0]
        frames = [np.full((24, 40, 3), color, np.uint8) for color in (10, 40, 80, 120, 160)]
        reads = iter(zip(times, frames))

        def read_frame():
            clock[0], frame = next(reads)
            return True, frame

        capture = Mock()
        capture.read.side_effect = read_frame
        segmenter, recognizer = Mock(), Mock()
        recognizer.recognize_joined_hands.return_value = False
        camera = Mock(width=40, height=24)
        camera.send.side_effect = send_error
        sound = Mock()
        displayed = []
        with ExitStack() as mocks:
            mocks.enter_context(patch.object(app, "parse_args", return_value=arguments()))
            mocks.enter_context(patch.object(app, "download_models"))
            mocks.enter_context(patch.object(app, "open_camera", return_value=capture))
            mocks.enter_context(patch.object(app, "create_tasks", return_value=(segmenter, recognizer)))
            mocks.enter_context(patch.object(app, "VanishSound", return_value=sound))
            opening = mocks.enter_context(patch.object(app, "open_virtual_camera", return_value=camera))
            mocks.enter_context(patch.object(app.time, "perf_counter", side_effect=lambda: clock[0]))
            mocks.enter_context(patch.object(app.cv2, "namedWindow"))
            mocks.enter_context(patch.object(app.cv2, "resizeWindow"))
            destroy = mocks.enter_context(patch.object(app.cv2, "destroyAllWindows"))
            mocks.enter_context(patch.object(app.cv2, "imshow", side_effect=lambda name, frame: displayed.append(frame.copy())))
            mocks.enter_context(patch.object(app.cv2, "waitKey", side_effect=(0, 0, 0, 0, ord("q"))))
            mocks.enter_context(patch.object(app.cv2, "putText", side_effect=AssertionError("Overlay forbidden")))
            mocks.enter_context(patch("builtins.print"))
            if send_error is None:
                self.assertEqual(app.run(), 0)
            else:
                with self.assertRaisesRegex(RuntimeError, "send failed"):
                    app.run()
            opening.assert_called_once()
            self.assertEqual(opening.call_args.args[1:], (40, 24))
            capture.release.assert_called_once()
            segmenter.close.assert_called_once()
            recognizer.close.assert_called_once()
            camera.close.assert_called_once()
            destroy.assert_called_once()
        return frames, camera, displayed, recognizer, sound

    def test_preview_and_virtual_output_are_clean_while_calibrating_and_ready(self):
        frames, camera, displayed, recognizer, sound = self.run_mock_video()
        self.assertEqual(len(displayed), 5)
        self.assertEqual(camera.send.call_count, 5)
        for sent, preview in zip(camera.send.call_args_list, displayed):
            np.testing.assert_array_equal(sent.args[0], preview)
        for frame, preview in zip(frames, displayed):
            np.testing.assert_array_equal(preview, frame)
        recognizer.recognize_joined_hands.assert_called()
        sound.play.assert_not_called()

    def test_all_devices_close_on_send_error(self):
        self.run_mock_video(send_error=RuntimeError("send failed"))

    def test_goku_vanishes_and_reappears_only_after_one_second_holds(self):
        first_hold = tuple(4.3 + index * 0.101 for index in range(11))
        second_hold = tuple(6.4 + index * 0.101 for index in range(11))
        times = (0.1, 4.1) + first_hold + (5.4, 5.64, 5.8, 6.2) \
            + second_hold + (7.5, 7.74, 7.9)
        clock = [0.0]
        frames = [np.full((80, 120, 3), 40 if i < 2 else 160, np.uint8)
                  for i in range(len(times))]
        capture = Mock()
        cursor = [0]

        def read_frame():
            index = cursor[0]
            cursor[0] += 1
            clock[0] = times[index]
            return True, frames[index]

        capture.read.side_effect = read_frame
        segmenter = Mock()
        recognizer = Mock()
        recognizer.recognize_pose.side_effect = (
            [True] * 11 + [False] * 2 + [True] * 11 + [False]
        )
        camera = Mock(width=120, height=80)
        sound = Mock()
        mask = np.zeros((80, 120), np.float32)
        mask[10:70, 30:90] = 1.0
        displayed = []
        keys = [0] * len(times)
        keys[2] = ord("v")  # Manual activation is forbidden in Goku mode.
        keys[14] = ord("r")  # Manual return is forbidden too.
        keys[-1] = ord("q")
        with ExitStack() as mocks:
            mocks.enter_context(patch.object(app, "download_models"))
            mocks.enter_context(patch.object(app, "open_camera", return_value=capture))
            mocks.enter_context(patch.object(app, "create_tasks", return_value=(segmenter, recognizer)))
            mocks.enter_context(patch.object(app, "open_virtual_camera", return_value=camera))
            masks = mocks.enter_context(patch.object(app, "person_mask", return_value=mask))
            sound_factory = mocks.enter_context(patch.object(app, "VanishSound", return_value=sound))
            mocks.enter_context(patch.object(app.time, "perf_counter", side_effect=lambda: clock[0]))
            mocks.enter_context(patch.object(app.cv2, "namedWindow"))
            mocks.enter_context(patch.object(app.cv2, "resizeWindow"))
            mocks.enter_context(patch.object(app.cv2, "destroyAllWindows"))
            mocks.enter_context(patch.object(app.cv2, "imshow", side_effect=lambda name, frame: displayed.append(frame.copy())))
            mocks.enter_context(patch.object(app.cv2, "waitKey", side_effect=keys))
            printed = mocks.enter_context(patch("builtins.print"))
            with ExitStack() as resources:
                self.assertEqual(app.run_camera(arguments(mode="goku"), resources, "goku"), 0)

        self.assertEqual(masks.call_count, 2)
        sound_factory.assert_called_once_with(app.TELEPORT_SOUND_PATH)
        self.assertEqual(sound.play.call_count, 2)
        countdown = [call.args[0] for call in printed.call_args_list
                     if call.args and call.args[0].startswith("[Goku] ")]
        self.assertEqual(countdown, [
            "[Goku] Vanish in 1...",
            "[Goku] Vanish!",
            "[Goku] Reappear in 1...",
            "[Goku] Reappear!",
        ])
        np.testing.assert_array_equal(displayed[2], frames[2])
        np.testing.assert_array_equal(displayed[14], frames[1])
        np.testing.assert_array_equal(displayed[16], frames[1])
        np.testing.assert_array_equal(displayed[29][40, 60], frames[29][40, 60])
        for sent, preview in zip(camera.send.call_args_list, displayed):
            np.testing.assert_array_equal(sent.args[0], preview)


if __name__ == "__main__":
    unittest.main()
