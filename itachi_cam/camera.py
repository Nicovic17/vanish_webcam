"""Webcam discovery and robust opening (Windows and macOS).

Problems seen on other PCs and handled here:
- black frames: camera used by another app, Windows privacy switch off, laptop
  privacy shutter/F-key, or a DirectShow format (MJPG/720p) the driver accepts but
  never fills. We try several backend/format combinations and keep the first one
  that delivers a real image;
- the wrong device: index 0 may be a virtual camera (OBS Virtual Camera, NVIDIA
  Broadcast...). Choosing "OBS Virtual Camera" as input while the app writes to it
  creates a black feedback loop, so it is flagged.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

WINDOWS = platform.system() == "Windows"
MACOS = platform.system() == "Darwin"
VIRTUAL_HINTS = ("virtual", "obs", "broadcast", "unity video", "snap camera", "xsplit",
                 "manycam", "droidcam", "camo", "lsvcam", "streamlabs", "nvidia")
OUTPUT_HINTS = ("obs virtual camera", "unity video capture")
BLACK_LEVEL = 16          # brightest pixel below this -> the camera sends no picture

PRIVACY_HELP = ((
    " 2) macOS blocks the camera: System Settings > Privacy & Security > Camera >",
    "    allow Terminal (or the app you launched this from), then restart it;",
) if MACOS else (
    " 2) Windows blocks the camera: Settings > Privacy & security > Camera >",
    "    turn on 'Camera access' and 'Let desktop apps access your camera';",
))

BLACK_HELP = (
    "The webcam is sending a BLACK image. Common causes:",
    " 1) the webcam is already in use by another app (Zoom, Teams, Discord, browser, OBS): close it;",
    *PRIVACY_HELP,
    " 3) lens cover or privacy key (laptops: the F key with a crossed-out camera);",
    " 4) a virtual webcam is selected (e.g. OBS Virtual Camera): choose your real one.",
)


@dataclass
class CameraInfo:
    index: int
    name: str

    @property
    def virtual(self) -> bool:
        low = self.name.lower()
        return any(hint in low for hint in VIRTUAL_HINTS)

    @property
    def is_output(self) -> bool:
        """The device this app itself writes to: reading it loops our own output."""
        low = self.name.lower()
        return any(hint in low for hint in OUTPUT_HINTS)

    @property
    def label(self) -> str:
        return f"{self.index}: {self.name}" + ("  (virtual)" if self.virtual else "")


def list_cameras(limit: int = 10) -> list[CameraInfo]:
    """Device names in OpenCV's index order (empty if unknown)."""
    if MACOS:
        return _list_mac_cameras()[:limit]
    if not WINDOWS:
        return []
    try:
        from pygrabber.dshow_graph import FilterGraph
        names = FilterGraph().get_input_devices()
    except Exception as error:  # noqa: BLE001 - names are a convenience only
        print(f"[Webcam] Device names not available: {error}")
        return []
    return [CameraInfo(i, str(name)) for i, name in enumerate(names[:limit])]


def _list_mac_cameras() -> list[CameraInfo]:
    """OpenCV sorts AVFoundation devices by unique ID, so installing OBS can move
    the built-in webcam from index 0 to 1: names are the only reliable guide."""
    try:
        found = subprocess.run(["/usr/sbin/system_profiler", "-json", "SPCameraDataType"],
                               capture_output=True, timeout=5, check=True).stdout
        devices = json.loads(found)["SPCameraDataType"]
        devices = sorted(devices, key=lambda item: item["spcamera_unique-id"])
        return [CameraInfo(i, str(item["_name"])) for i, item in enumerate(devices)]
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as error:
        print(f"[Webcam] Device names not available: {error}")
        return []


def describe(cameras: list[CameraInfo], index: int) -> str:
    for cam in cameras:
        if cam.index == index:
            return cam.label
    return f"{index}"


def default_camera(cameras: list[CameraInfo]) -> int:
    """First real (non-virtual) webcam, else 0."""
    for cam in cameras:
        if not cam.virtual:
            return cam.index
    return 0


def real_camera(cameras: list[CameraInfo], index: int) -> int:
    """Replace the app's own output with a real webcam when ``index`` points to it."""
    chosen = next((cam for cam in cameras if cam.index == index), None)
    if chosen is None or not chosen.is_output:
        return index
    return next((cam.index for cam in cameras if not cam.virtual), index)


def is_black(frame: np.ndarray | None) -> bool:
    if frame is None or frame.size == 0:
        return True
    small = frame[::8, ::8]
    return int(small.max()) < BLACK_LEVEL


def _strategies():
    if WINDOWS:
        return (("DirectShow MJPG", cv2.CAP_DSHOW, "MJPG"),
                ("DirectShow", cv2.CAP_DSHOW, None),
                ("Media Foundation", cv2.CAP_MSMF, None))
    if MACOS:
        return (("AVFoundation", cv2.CAP_AVFOUNDATION, None),
                ("default", cv2.CAP_ANY, None))
    return (("default", cv2.CAP_ANY, None),)


def _open(index: int, backend: int, fourcc: str | None, width: int, height: int, fps: float):
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap.release()
        return None
    if fourcc:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def _probe(cap, seconds: float):
    """Read for up to ``seconds``; return (last frame, got a real image)."""
    deadline = time.perf_counter() + seconds
    frame = None
    while time.perf_counter() < deadline:
        ok, current = cap.read()
        if ok and current is not None:
            frame = current
            if not is_black(frame):
                return frame, True
        else:
            time.sleep(0.03)
    return frame, False


class OpenedCamera:
    def __init__(self, cap, frame, method: str, black: bool) -> None:
        self.cap, self.frame, self.method, self.black = cap, frame, method, black


def open_camera(index: int, width: int, height: int, fps: float, skip: int = 0,
                probe_seconds: float = 2.5) -> OpenedCamera:
    """Try backend/format combinations (starting at ``skip``) until one gives a
    real image. If all are black, return the first that produced frames at all."""
    fallback: OpenedCamera | None = None
    strategies = _strategies()
    for name, backend, fourcc in strategies[skip:] + strategies[:skip]:
        cap = _open(index, backend, fourcc, width, height, fps)
        if cap is None:
            print(f"[Webcam] {index} via {name}: cannot open.")
            continue
        frame, real = _probe(cap, probe_seconds)
        if real:
            h, w = frame.shape[:2]
            print(f"[Webcam] {index} via {name}: ok {w}x{h}.")
            if fallback is not None:
                fallback.cap.release()
            return OpenedCamera(cap, frame, name, False)
        if frame is None:
            print(f"[Webcam] {index} via {name}: no frames.")
            cap.release()
        elif fallback is None:
            print(f"[Webcam] {index} via {name}: black image, trying another mode.")
            fallback = OpenedCamera(cap, frame, name, True)
        else:
            print(f"[Webcam] {index} via {name}: black image.")
            cap.release()
    if fallback is not None:
        return fallback
    raise RuntimeError(f"Webcam {index} not available: is it connected? Is another app using it?")


def setup_log(app_name: str = "ItachiCam") -> Path | None:
    """In the EXE, mirror console output to %LOCALAPPDATA%/<app>/itachi.log so a
    user can send it, and stop Windows 'QuickEdit' from freezing the app when the
    console window is clicked."""
    if not getattr(sys, "frozen", False):
        return None
    _disable_quick_edit()
    folder = Path(os.environ.get("LOCALAPPDATA", Path.home())) / app_name
    try:
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "itachi.log"
        log = path.open("w", encoding="utf-8", buffering=1)
    except OSError:
        return None
    sys.stdout = _Tee(sys.stdout, log)
    sys.stderr = _Tee(sys.stderr, log)
    print(f"[Log] {time.strftime('%Y-%m-%d %H:%M:%S')}  {platform.platform()}  "
          f"OpenCV {cv2.__version__}")
    return path


class _Tee:
    def __init__(self, *streams) -> None:
        self.streams = [s for s in streams if s is not None]

    def write(self, data):
        for stream in self.streams:
            try:
                stream.write(data)
                stream.flush()
            except (OSError, ValueError):
                pass
        return len(data)

    def flush(self):
        for stream in self.streams:
            try:
                stream.flush()
            except (OSError, ValueError):
                pass

    def isatty(self) -> bool:
        return False


def _disable_quick_edit() -> None:
    """A click inside the console starts a text selection that suspends every
    print() until Esc is pressed: the video would look frozen."""
    if not WINDOWS:
        return
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-10)  # STD_INPUT_HANDLE
        mode = ctypes.c_uint32()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            enable_quick_edit, enable_extended = 0x0040, 0x0080
            kernel32.SetConsoleMode(handle, (mode.value & ~enable_quick_edit) | enable_extended)
    except Exception:  # noqa: BLE001 - cosmetic safeguard
        pass
