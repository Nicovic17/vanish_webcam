"""Small macOS integrations through the Objective-C runtime (no extra packages).

Every function does nothing on other systems and never stops the app.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import subprocess
import sys
import time

MACOS = sys.platform == "darwin"
READY_SOUND = "/System/Library/Sounds/Glass.aiff"
# NSActivityUserInitiated | NSActivityLatencyCritical
_ACTIVITY = 0x00FFFFFF | 0xFF00000000
_activity = None
_WINDOW_VISIBLE = 1 << 1        # NSWindowOcclusionStateVisible
NOT_DETERMINED, RESTRICTED, DENIED, AUTHORIZED = range(4)  # AVAuthorizationStatus
PERMISSION_HELP = ("macOS does not let this app use the camera. Open System Settings > Privacy & "
                   "Security > Camera, turn on Terminal (or the app you started VanishCam from), "
                   "then start it again.")


def _send(target, selector: str, *args, types=(), result=ctypes.c_void_p):
    objc = ctypes.CDLL(ctypes.util.find_library("objc"))
    objc.sel_registerName.restype = ctypes.c_void_p
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    call = ctypes.CFUNCTYPE(result, ctypes.c_void_p, ctypes.c_void_p, *types)(("objc_msgSend", objc))
    return call(target, objc.sel_registerName(selector.encode()), *args)


def _class(name: str):
    objc = ctypes.CDLL(ctypes.util.find_library("objc"))
    objc.objc_getClass.restype = ctypes.c_void_p
    objc.objc_getClass.argtypes = [ctypes.c_char_p]
    return objc.objc_getClass(name.encode())


def bring_to_front() -> None:
    """Give the window the keyboard: started from a terminal it does not get it."""
    if not MACOS:
        return
    try:
        app = _send(_class("NSApplication"), "sharedApplication")
        _send(app, "activateIgnoringOtherApps:", True, types=(ctypes.c_bool,), result=None)
    except Exception as error:  # noqa: BLE001 - only a convenience
        print(f"[macOS] Window not brought to the front: {error}")


def stay_responsive() -> None:
    """Keep App Nap away while the preview is hidden behind the video call."""
    global _activity
    if not MACOS or _activity is not None:
        return
    try:
        reason = _send(_class("NSString"), "stringWithUTF8String:", b"VanishCam video",
                       types=(ctypes.c_char_p,))
        info = _send(_class("NSProcessInfo"), "processInfo")
        token = _send(info, "beginActivityWithOptions:reason:", _ACTIVITY, reason,
                      types=(ctypes.c_uint64, ctypes.c_void_p))
        _activity = _send(token, "retain")
    except Exception as error:  # noqa: BLE001
        print(f"[macOS] App Nap not disabled: {error}")


def play_ready_sound() -> None:
    """Whoever left the frame cannot read the screen: tell them they can return."""
    if not MACOS:
        return
    try:
        subprocess.Popen(["/usr/bin/afplay", READY_SOUND], stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        pass


def camera_status() -> int:
    """AVFoundation's camera authorisation for the app that started this process."""
    ctypes.CDLL("/System/Library/Frameworks/AVFoundation.framework/AVFoundation")
    video = _send(_class("NSString"), "stringWithUTF8String:", b"vide", types=(ctypes.c_char_p,))
    return _send(_class("AVCaptureDevice"), "authorizationStatusForMediaType:", video,
                 types=(ctypes.c_void_p,), result=ctypes.c_long)


def wait_for_camera_permission(ask, seconds: float = 60.0) -> None:
    """Wait for the answer to macOS's question: OpenCV asks it and gives up at once.

    ``ask`` tries to open a camera, which shows the question the first time."""
    if not MACOS:
        return
    try:
        status = camera_status()
    except Exception as error:  # noqa: BLE001 - opening the camera will tell
        print(f"[macOS] Camera permission unknown: {error}")
        return
    if status == NOT_DETERMINED:
        print("[macOS] Allow the camera in the window that macOS is showing...")
        ask()
        deadline = time.monotonic() + seconds
        while (status := camera_status()) == NOT_DETERMINED and time.monotonic() < deadline:
            time.sleep(0.2)
    if status != AUTHORIZED:
        raise RuntimeError(PERMISSION_HELP)


def warn_if_obs_is_open() -> None:
    """OBS and VanishCam cannot feed the same virtual camera: the call gets black."""
    if not MACOS:
        return
    try:
        found = subprocess.run(["/usr/bin/pgrep", "-x", "OBS"], capture_output=True, timeout=2)
    except (OSError, subprocess.SubprocessError):
        return
    if found.returncode == 0:
        print("[Webcam] OBS is open: if the call shows a black image, press Stop Virtual Camera "
              "in OBS or close it.")


class PreviewPacer:
    """Draw the preview less often while the call is in front of it.

    Drawing the window costs about as much CPU as all the video work. Without a virtual
    camera the window itself may be shared, even when covered, so it is always drawn."""

    CHECK_SECONDS = 0.25
    BACKGROUND_SECONDS = 0.10
    HIDDEN_SECONDS = 0.50       # Never stops: macOS is not always right about hidden windows.

    def __init__(self) -> None:
        self.visible = self.active = True
        self.last_check = self.last_drawn = float("-inf")

    def _look(self) -> None:
        app = _send(_class("NSApplication"), "sharedApplication")
        self.active = bool(_send(app, "isActive", result=ctypes.c_bool))
        windows = _send(app, "windows")
        count = _send(windows, "count", result=ctypes.c_ulong)
        states = [_send(_send(windows, "objectAtIndex:", index, types=(ctypes.c_ulong,)),
                        "occlusionState", result=ctypes.c_ulong) for index in range(count)]
        self.visible = not states or any(state & _WINDOW_VISIBLE for state in states)

    def due(self, now: float, virtual_camera: bool) -> bool:
        if not MACOS or not virtual_camera:
            return True
        if now - self.last_check >= self.CHECK_SECONDS:
            self.last_check = now
            try:
                self._look()
            except Exception:  # noqa: BLE001 - when in doubt, draw
                self.visible = self.active = True
        interval = (0.0 if self.active else self.BACKGROUND_SECONDS if self.visible
                    else self.HIDDEN_SECONDS)
        if now - self.last_drawn < interval - 0.005:
            return False
        self.last_drawn = now
        return True
