"""macOS support, checked on any OS by simulating the Mac code paths."""

import argparse
import importlib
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

    def test_itachi_engine_tries_avfoundation_first_and_needs_no_pygrabber(self):
        webcam = itachi_module("camera")
        with patch.object(webcam, "WINDOWS", False), patch.object(webcam, "MACOS", True):
            strategies = webcam._strategies()
            self.assertEqual(webcam.list_cameras(), [])
        self.assertEqual(strategies[0][1], webcam.cv2.CAP_AVFOUNDATION)

    def test_virtual_camera_help_points_to_obs_and_the_mac_launcher(self):
        with patch.object(app.platform, "system", return_value="Darwin"):
            text = app.virtual_camera_help(RuntimeError("x"))
        self.assertIn("OBS Studio 30", text)
        self.assertIn("AVVIA_LOCALE.command", text)
        self.assertNotIn("Unity", text)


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
        self.assertIn('vanish_cam.py "$@"', text)

    def test_windows_only_packages_are_skipped_on_mac(self):
        lines = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        pygrabber = [line for line in lines if line.startswith("pygrabber")]
        self.assertEqual(len(pygrabber), 1)
        self.assertIn('sys_platform == "win32"', pygrabber[0])


if __name__ == "__main__":
    unittest.main()
