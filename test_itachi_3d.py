"""Itachi uses the 3D engine in itachi_cam/ (OpenGL crows), not the old 2D sprites."""

import argparse
import importlib
import unittest
from unittest.mock import MagicMock, patch

from local_app import vanish_cam as app


def vanish_args(**overrides):
    values = dict(camera=2, width=960, height=540, fps=30.0, no_mirror=False, fullscreen=False,
                  gesture_debug=False, virtual_camera=None, virtual_backend=None, virtual_device=None,
                  mode="itachi", self_test=False)
    values.update(overrides)
    return argparse.Namespace(**values)


class Itachi3DTests(unittest.TestCase):
    def setUp(self):
        mac = patch.object(app, "macos")  # Never ask for the real camera.
        mac.start()
        self.addCleanup(mac.stop)

    def test_engine_uses_this_apps_models(self):
        engine = app.itachi_app()
        tracking = importlib.import_module(engine.__package__ + ".tracking")
        self.assertEqual(tracking.SEGMENTER_MODEL, app.SEGMENTER_MODEL)
        self.assertEqual(tracking.HAND_MODEL, app.HAND_MODEL)
        self.assertEqual(tracking.FACE_MODEL, app.ITACHI_FACE_MODEL)
        self.assertTrue(app.HAND_MODEL.is_file())
        self.assertTrue(app.ITACHI_FACE_MODEL.is_file())

    def test_options_are_mapped_and_default_size_is_720p(self):
        options = app.itachi_args(vanish_args(no_mirror=True, fullscreen=True, gesture_debug=True,
                                              virtual_camera=False, virtual_backend="obs",
                                              virtual_device="OBS Virtual Camera", fps=25.0))
        self.assertEqual((options.width, options.height), (1280, 720))
        self.assertEqual(options.camera, 2)
        self.assertEqual(options.fps, 25.0)
        self.assertTrue(options.no_mirror and options.fullscreen and options.gesture_debug)
        self.assertIs(options.virtual_camera, False)
        self.assertEqual((options.virtual_backend, options.virtual_device), ("obs", "OBS Virtual Camera"))
        self.assertEqual(options.quality, "high")
        custom = app.itachi_args(vanish_args(width=1920, height=1080))
        self.assertEqual((custom.width, custom.height), (1920, 1080))

    def test_run_routes_itachi_to_the_3d_engine_with_the_guard(self):
        guard, modes = MagicMock(), []
        with patch.object(app, "parse_args", return_value=vanish_args()), \
             patch.object(app, "edition_modes", return_value=app.ALL_MODES), \
             patch.object(app, "run_camera") as run_camera, \
             patch.object(app, "download_models") as download, \
             patch.object(app.itachi_app(), "run", return_value=0) as engine_run:
            self.assertEqual(app.run(guard=guard, on_mode=modes.append), 0)
        run_camera.assert_not_called()
        download.assert_called_once_with("itachi")
        engine_run.assert_called_once()
        self.assertIs(engine_run.call_args.kwargs["guard"], guard)
        self.assertEqual(engine_run.call_args.kwargs["window"], app.WINDOW_NAME)
        self.assertEqual(modes, ["itachi"])
        guard.assert_called()

    def test_other_modes_keep_the_classic_loop(self):
        with patch.object(app, "parse_args", return_value=vanish_args(mode="naruto")), \
             patch.object(app, "edition_modes", return_value=app.ALL_MODES), \
             patch.object(app, "run_camera", return_value=0) as run_camera, \
             patch.object(app, "run_itachi") as run_itachi:
            self.assertEqual(app.run(), 0)
        run_camera.assert_called_once()
        run_itachi.assert_not_called()

    def test_old_2d_effect_is_gone(self):
        self.assertFalse((app.APP_DIR / "itachi_effect.py").exists())
        self.assertFalse(hasattr(app, "ItachiCrowEffect"))


if __name__ == "__main__":
    unittest.main()
