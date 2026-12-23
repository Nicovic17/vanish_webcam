"""macOS support, checked on any OS by simulating the Mac code paths."""

import argparse
import importlib
import json
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from local_app import vanish_cam as app

ROOT = Path(__file__).resolve().parent


def itachi_module(name):
    return importlib.import_module(app.itachi_app().__package__ + "." + name)


class MacCameraTests(unittest.TestCase):
    def test_vanish_cam_opens_the_webcam_with_avfoundation(self):
        capture = MagicMock()
        capture.isOpened.return_value = True
        with patch.object(app.platform, "system", return_value="Darwin"), \
             patch.object(app.cv2, "VideoCapture", return_value=capture) as video:
            app.open_camera(1, 960, 540)
        video.assert_called_once_with(1, app.cv2.CAP_AVFOUNDATION)

    def test_falls_back_to_the_default_backend(self):
        closed, opened = MagicMock(), MagicMock()
        closed.isOpened.return_value, opened.isOpened.return_value = False, True
        with patch.object(app.platform, "system", return_value="Darwin"), \
             patch.object(app.cv2, "VideoCapture", side_effect=[closed, opened]) as video:
            app.open_camera(0, 960, 540)
        self.assertEqual(video.call_args_list[1].args, (0,))
        closed.release.assert_called_once()

    def test_itachi_engine_tries_avfoundation_first(self):
        webcam = itachi_module("camera")
        with patch.object(webcam, "WINDOWS", False), patch.object(webcam, "MACOS", True):
            self.assertEqual(webcam._strategies()[0][1], webcam.cv2.CAP_AVFOUNDATION)

    def list_on_mac(self, output=None, error=None):
        webcam = itachi_module("camera")
        found = MagicMock(stdout=output)
        with patch.object(webcam, "WINDOWS", False), patch.object(webcam, "MACOS", True), \
             patch.object(webcam.subprocess, "run", return_value=found, side_effect=error), \
             patch("builtins.print"):
            return webcam, webcam.list_cameras()

    def test_cameras_follow_opencv_order_and_the_app_output_is_never_the_input(self):
        # OpenCV sorts by unique ID, system_profiler does not.
        webcam, cameras = self.list_on_mac(json.dumps({"SPCameraDataType": [
            {"_name": "FaceTime HD Camera", "spcamera_unique-id": "F0000000"},
            {"_name": "OBS Virtual Camera", "spcamera_unique-id": "7626645E"},
        ]}))
        self.assertEqual([camera.name for camera in cameras], ["OBS Virtual Camera", "FaceTime HD Camera"])
        self.assertEqual(webcam.default_camera(cameras), 1)
        self.assertEqual(webcam.real_camera(cameras, 0), 1)
        self.assertEqual(webcam.real_camera(cameras, 1), 1)
        self.assertEqual(webcam.real_camera(cameras, 5), 5)

    def test_unknown_camera_names_do_not_stop_the_app(self):
        for output, error in (("not json", None), ("{}", None), (None, OSError("missing"))):
            webcam, cameras = self.list_on_mac(output, error)
            self.assertEqual(cameras, [])
            self.assertEqual(webcam.real_camera(cameras, 0), 0)

    def test_run_moves_from_the_virtual_output_to_the_real_webcam(self):
        webcam = itachi_module("camera")
        cameras = [webcam.CameraInfo(0, "OBS Virtual Camera"), webcam.CameraInfo(1, "FaceTime HD Camera")]
        for virtual, expected in ((None, 1), (False, 0)):
            args = argparse.Namespace(mode="normal", camera=0, no_mirror=False, virtual_camera=virtual)
            with patch.object(app, "parse_args", return_value=args), patch.object(app, "macos"), \
                 patch.object(app.webcam, "list_cameras", return_value=cameras), \
                 patch.object(app, "run_camera", return_value=0) as video, patch("builtins.print"):
                self.assertEqual(app.run(), 0)
            self.assertEqual(video.call_args.args[0].camera, expected)

    def test_virtual_camera_help_points_to_obs_and_the_mac_launcher(self):
        with patch.object(app.platform, "system", return_value="Darwin"):
            text = app.virtual_camera_help(RuntimeError("x"))
        self.assertIn("OBS Studio 30", text)
        self.assertIn("AVVIA_LOCALE.command", text)
        self.assertNotIn("Unity", text)


class MacIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.macos = itachi_module("macos")
        for name, value in (("MACOS", True),):
            patcher = patch.object(self.macos, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_waits_for_the_answer_to_the_camera_question(self):
        macos, ask = self.macos, MagicMock()
        answers = [macos.NOT_DETERMINED] * 3 + [macos.AUTHORIZED]
        with patch.object(macos, "camera_status", side_effect=answers), \
             patch.object(macos.time, "sleep"), patch("builtins.print"):
            macos.wait_for_camera_permission(ask)
        ask.assert_called_once()

    def test_denied_camera_explains_where_to_allow_it(self):
        macos, ask = self.macos, MagicMock()
        with patch.object(macos, "camera_status", return_value=macos.DENIED), \
             self.assertRaisesRegex(RuntimeError, "Privacy & Security > Camera"):
            macos.wait_for_camera_permission(ask)
        ask.assert_not_called()

    def test_unknown_permission_does_not_stop_the_app(self):
        with patch.object(self.macos, "camera_status", side_effect=OSError("missing")), \
             patch("builtins.print"):
            self.macos.wait_for_camera_permission(MagicMock())

    def drawn(self, visible, active, virtual_camera, frames=30):
        pacer = self.macos.PreviewPacer()

        def look():
            pacer.visible, pacer.active = visible, active
        with patch.object(pacer, "_look", side_effect=look):
            return sum(pacer.due(index / 30, virtual_camera) for index in range(frames))

    def test_preview_is_drawn_only_as_often_as_it_is_useful(self):
        self.assertEqual(self.drawn(True, True, True), 30)
        self.assertEqual(self.drawn(False, True, True), 30)
        self.assertEqual(self.drawn(True, False, True), 10)
        self.assertEqual(self.drawn(False, False, True), 2)    # Slow, but never frozen.
        for visible in (True, False):                          # The window itself may be shared.
            self.assertEqual(self.drawn(visible, False, False), 30)

    def test_preview_is_always_drawn_when_macos_cannot_tell(self):
        pacer = self.macos.PreviewPacer()
        with patch.object(pacer, "_look", side_effect=OSError("missing")):
            self.assertTrue(all(pacer.due(index / 30, True) for index in range(30)))


class MacSoundTests(unittest.TestCase):
    def test_itachi_sound_uses_pygame_outside_windows(self):
        audio = itachi_module("audio")
        with patch.object(audio.sys, "platform", "darwin"):
            player = audio.SoundPlayer(True)
        try:
            if not player.available:
                self.skipTest("no audio device")
            self.assertIsNotNone(player.mixer)
            self.assertEqual(set(player.sounds), {"appear", "disappear"})
            player.play("disappear")
            player.stop()
            player.enabled = False          # mute switch (M)
            player.play("appear")
        finally:
            player.close()
        self.assertIsNone(player.mixer)

    def test_sound_can_be_turned_off(self):
        audio = itachi_module("audio")
        player = audio.SoundPlayer(False)
        self.assertFalse(player.enabled or player.available)
        player.play("appear")
        player.close()


class MacLauncherTests(unittest.TestCase):
    def test_scripts_are_unix_shell_scripts(self):
        for name in ("AVVIA_LOCALE.command", "AVVIA_OBS.command", "AVVIA_VIRTUAL.command"):
            data = (ROOT / name).read_bytes()
            self.assertTrue(data.startswith(b"#!/bin/bash\n"), name)
            self.assertNotIn(b"\r\n", data, name)

    def test_launcher_checks_apple_silicon_and_installs_requirements(self):
        text = (ROOT / "AVVIA_LOCALE.command").read_text(encoding="utf-8")
        self.assertIn('uname -m)" != "arm64"', text)
        self.assertIn("pip install -r requirements.txt", text)
        self.assertIn('cmp -s requirements.txt "$INSTALLED"', text)
        self.assertIn('vanish_cam.py "$@"', text)

    def test_windows_only_packages_are_skipped_on_mac(self):
        lines = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        mediapipe = [line for line in lines if line.startswith("mediapipe")]
        self.assertTrue(any('==1.2.3; sys_platform == "darwin"' in line for line in mediapipe))
        pygrabber = [line for line in lines if line.startswith("pygrabber")]
        self.assertEqual(len(pygrabber), 1)
        self.assertIn('sys_platform == "win32"', pygrabber[0])


if __name__ == "__main__":
    unittest.main()
