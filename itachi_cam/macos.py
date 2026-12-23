"""Small macOS integrations through the Objective-C runtime (no extra packages).

Every function does nothing on other systems and never stops the app.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import subprocess
import sys

MACOS = sys.platform == "darwin"
READY_SOUND = "/System/Library/Sounds/Glass.aiff"
# NSActivityUserInitiated | NSActivityLatencyCritical
_ACTIVITY = 0x00FFFFFF | 0xFF00000000
_activity = None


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
        print(f"[macOS] Finestra non portata in primo piano: {error}")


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
        print(f"[macOS] App Nap non disattivato: {error}")


def play_ready_sound() -> None:
    """Whoever left the frame cannot read the screen: tell them they can return."""
    if not MACOS:
        return
    try:
        subprocess.Popen(["/usr/bin/afplay", READY_SOUND], stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        pass
