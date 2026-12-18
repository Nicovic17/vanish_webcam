"""Webcam locale: dissolvenza avviata dal gesto con indice e medio a V.

Itachi usa il motore 3D del pacchetto ``itachi_cam`` (stormo di corvi in OpenGL)."""

from __future__ import annotations

import argparse
import os
import platform
import sys
import time
import urllib.error
import urllib.request
from collections import deque
from dataclasses import dataclass, replace
from contextlib import ExitStack
from pathlib import Path

if __name__ == "__main__" and not getattr(sys, "frozen", False):
    from mediapipe_log_filter import needs_filter, run_local_filtered
    if needs_filter(sys.argv[1:]):
        raise SystemExit(run_local_filtered(Path(__file__).resolve(), sys.argv[1:]))

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

try:
    from .goku_settings import choose_goku_delay
    from .goku_effect import (
        GokuGestureGate, GokuPoseRecognizer, GokuTeleport, HOLD_SECONDS,
        TELEPORT_SECONDS,
    )
    from .particles_effect import PARTICLE_SECONDS, ParticleEffect
    from .naruto_effect import (
        EFFECT_SECONDS, LOG_PATH, joined_hands_from_landmarks, landed_log_anchor,
        load_log, overlay_log, render_substitution, substitution_anchor,
    )
    from .vanish_sound import SOUND_PATH, TELEPORT_SOUND_PATH, VanishSound
except ImportError:
    from goku_settings import choose_goku_delay
    from goku_effect import (
        GokuGestureGate, GokuPoseRecognizer, GokuTeleport, HOLD_SECONDS,
        TELEPORT_SECONDS,
    )
    from particles_effect import PARTICLE_SECONDS, ParticleEffect
    from naruto_effect import (
        EFFECT_SECONDS, LOG_PATH, joined_hands_from_landmarks, landed_log_anchor,
        load_log, overlay_log, render_substitution, substitution_anchor,
    )
    from vanish_sound import SOUND_PATH, TELEPORT_SOUND_PATH, VanishSound


APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "models"
WINDOW_NAME = "Webcam - Anteprima"

SEGMENTER_MODEL = MODEL_DIR / "selfie_segmenter_landscape.tflite"
GESTURE_MODEL = MODEL_DIR / "gesture_recognizer.task"
HAND_MODEL = APP_DIR / "hand_landmarker.task"
FACE_MODEL = MODEL_DIR / "blaze_face_short_range.tflite"
# Itachi 3D: Face Landmarker for the Sharingan on the real eyes (same file as itachi_cam/models).
ITACHI_FACE_MODEL = APP_DIR / "face_landmarker.task"
ALL_MODES = ("normal", "naruto", "particles", "goku", "itachi")
EDITION_MODES = {
    "full": ALL_MODES,
    "naruto": ("naruto",),
    "goku": ("goku",),
    "normal_particles": ("normal", "particles"),
}


def edition_modes(edition_file: Path | None = None) -> tuple[str, ...]:
    """Limit a packaged EXE to the modes listed in its bundled edition file."""
    edition_file = edition_file or APP_DIR / "edition.txt"
    if not edition_file.is_file():
        if getattr(sys, "frozen", False):
            raise RuntimeError("Configurazione dell'edizione non trovata nell'EXE.")
        return ALL_MODES
    edition = edition_file.read_text(encoding="utf-8").strip()
    if edition not in EDITION_MODES:
        raise RuntimeError(f"Edizione non riconosciuta: {edition}")
    return EDITION_MODES[edition]

MODEL_URLS = {
    SEGMENTER_MODEL: (
        "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
        "selfie_segmenter_landscape/float16/latest/"
        "selfie_segmenter_landscape.tflite"
    ),
    GESTURE_MODEL: (
        "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/"
        "gesture_recognizer/float16/1/gesture_recognizer.task"
    ),
    FACE_MODEL: (
        "https://storage.googleapis.com/mediapipe-models/face_detector/"
        "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
    ),
}

CALIBRATION_SECONDS = 4.0
# Background capture: median over the tail of the calibration, restricted to the
# still part of it. Anything that moves in the window is waited out (bounded).
BACKGROUND_SAMPLE_SECONDS = 1.2
BACKGROUND_MAX_SAMPLES = 40
BACKGROUND_STILL_SECONDS = 0.5
BACKGROUND_MAX_EXTRA_SECONDS = 3.0
BACKGROUND_MOTION_LEVEL = 12      # grey-level change of an 8x8 block that counts as motion
BACKGROUND_MOTION_FRACTION = 0.002  # share of blocks that must change to call it movement
VANISH_SECONDS = 4.5
GESTURE_INTERVAL_SECONDS = 0.14

# Silhouette: segment every frame while dissolving (the model costs ~2 ms), so the
# mask is never older than the frame it is composited onto.
MASK_REFRESH_SECONDS = 0.0
MASK_BLUR_SIGMA = 2.0
MASK_LOW, MASK_HIGH = 0.12, 0.70    # confidence range -> alpha 0..1 (over-coverage is cheap, bites are not)
MASK_STILL_WEIGHT = 0.25            # weight of the fresh mask where the picture is static
DISSOLVE_BAND = 0.045                # half width of the semi-transparent dissolve front
LEAD_IN_SECONDS = 0.35              # live feed -> stored background crossfade at trigger


@dataclass
class AppState:
    phase: str = "calibrating"
    calibration_started: float = 0.0
    vanish_started: float | None = None
    last_gesture_check: float = 0.0
    last_frame_at: float = 0.0
    fps_ema: float = 0.0
    gesture_label: str = '-'
    phase_logged: str = ''
    fullscreen: bool = False


def positive_fps(value: str) -> float:
    fps = float(value)
    if not np.isfinite(fps) or not 1 <= fps <= 120:
        raise argparse.ArgumentTypeError("Gli FPS devono essere compresi tra 1 e 120.")
    return fps


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scegli un effetto di sparizione per la webcam."
    )
    parser.add_argument(
        "--camera", type=int, default=None,
        help="Indice della webcam; se omesso, scegli la webcam nel menu iniziale",
    )
    parser.add_argument("--width", type=int, default=960, help="Larghezza video")
    parser.add_argument("--height", type=int, default=540, help="Altezza video")
    parser.add_argument(
        "--fullscreen", action="store_true", help="Avvia a schermo intero"
    )
    parser.add_argument(
        "--no-mirror", action="store_true", help="Non specchiare la webcam"
    )
    parser.add_argument("--fps", type=positive_fps, default=30.0, help="max FPS dell'uscita virtuale (default: 30)")
    parser.add_argument(
        "--virtual-camera", action=argparse.BooleanOptionalAction, default=None,
        help="Richiede la webcam virtuale; per default si attiva se disponibile. --no-virtual-camera la disattiva",
    )
    parser.add_argument(
        "--virtual-backend", choices=("obs", "unitycapture", "v4l2loopback"),
        help="Driver della webcam virtuale da usare",
    )
    parser.add_argument("--virtual-device", help="Nome del dispositivo virtuale da usare")
    parser.add_argument(
        "--mode", choices=edition_modes(),
        help="Skip the start menu and launch the chosen mode directly",
    )
    parser.add_argument(
        "--gesture-debug", action="store_true",
        help="Print recognition state in terminal (no text in video)",
    )
    parser.add_argument("--self-test", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args()


def choose_mode(available: tuple[str, ...] | None = None, guard=None) -> str | None:
    """Simple keyboard/mouse menu shown before the clean camera feed."""
    available = available or edition_modes()
    display_modes = available
    title = "Choose effect"
    selected = [None]
    compact = len(display_modes) > 6
    row_step = 94 if len(display_modes) > 5 else 115
    card_height = 80 if compact else row_step - 16 if len(display_modes) > 5 else 94
    rows = (len(display_modes) + 1) // 2 if compact else len(display_modes)
    window = np.zeros((120 + rows * row_step + 25, 700, 3), dtype=np.uint8)
    window[:] = (26, 29, 34)
    cv2.putText(window, "CHOOSE YOUR VANISH", (68, 88),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (236, 239, 242), 2, cv2.LINE_AA)
    labels = {
        "normal": ("NORMAL VANISH", "V sign  /  fade out"),
        "naruto": ("NARUTO VANISH", "Hands together  /  log and smoke"),
        "particles": ("PARTICLES", "V sign  /  particles in the wind"),
        "goku": ("GOKU", "Two fingers to forehead  /  custom timer"),
        "itachi": ("ITACHI UCHIHA DISAPPEAR", "Hands to chest  /  3D crows and Sharingan"),
    }
    buttons = tuple(
        (mode, f"{index}  {labels[mode][0]}", labels[mode][1],
         (65 + ((index - 1) % 2) * 294 if compact else 65),
         120 + ((index - 1) // 2 if compact else index - 1) * row_step)
        for index, mode in enumerate(display_modes, 1)
    )
    for mode, heading, detail, left, top in buttons:
        disabled = mode not in available
        if disabled:
            heading = labels[mode][0]
            detail = "Coming soon"
        right = left + (277 if compact else 570)
        cv2.rectangle(window, (left, top), (right, top + card_height),
                      (35, 38, 43) if disabled else (48, 54, 62), -1, cv2.LINE_AA)
        cv2.rectangle(window, (left, top), (right, top + card_height),
                      (66, 71, 78) if disabled else (111, 142, 153), 2, cv2.LINE_AA)
        cv2.putText(window, heading, (left + 18, top + 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45 if compact else 0.77,
                    (115, 120, 128) if disabled else (240, 245, 247), 2, cv2.LINE_AA)
        cv2.putText(window, detail, (left + 18, top + 62),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.37 if compact else 0.53,
                    (135, 141, 150) if disabled else (179, 195, 201), 1, cv2.LINE_AA)

    def on_mouse(event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONUP:
            for mode, _, _, left, top in buttons:
                right = left + (277 if compact else 570)
                if mode in available and left <= x <= right and top <= y <= top + card_height:
                    selected[0] = mode

    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(title, on_mouse)
    try:
        while selected[0] is None:
            if guard:
                guard()
            cv2.imshow(title, window)
            key = cv2.waitKey(30) & 0xFF
            if ord("1") <= key < ord("1") + len(display_modes):
                candidate = display_modes[key - ord("1")]
                if candidate in available:
                    selected[0] = candidate
            elif key in (ord("q"), 27):
                return None
            if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                return None
        return selected[0]
    finally:
        cv2.destroyWindow(title)


def choose_camera(initial_index: int = 0, mirror: bool = True, guard=None) -> int | None:
    """Preview camera indices 0-9 before opening the clean video output."""
    title = "Choose webcam"
    selected = [max(0, min(9, initial_index))]
    confirmed = [False]
    opened_index = None
    capture = None
    preview_ready = False
    read_failures = 0

    def on_mouse(event, x, y, flags, userdata):
        if event != cv2.EVENT_LBUTTONUP or not 472 <= y <= 535:
            return
        if 70 <= x <= 165:
            selected[0] = max(0, selected[0] - 1)
        elif 180 <= x <= 275:
            selected[0] = min(9, selected[0] + 1)
        elif 445 <= x <= 710 and preview_ready:
            confirmed[0] = True

    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(title, on_mouse)
    try:
        while True:
            if guard:
                guard()
            if selected[0] != opened_index:
                if capture is not None:
                    capture.release()
                try:
                    capture = open_camera(selected[0], 640, 360)
                except RuntimeError:
                    capture = None
                opened_index = selected[0]
                preview_ready = False
                read_failures = 0

            window = np.full((560, 780, 3), (26, 29, 34), dtype=np.uint8)
            cv2.putText(window, "CHOOSE YOUR WEBCAM", (70, 59),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.86, (236, 239, 242), 2, cv2.LINE_AA)
            cv2.putText(window, "0-9 or A/D switch  |  ENTER confirm  |  R retry", (70, 82),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.43, (179, 195, 201), 1, cv2.LINE_AA)
            cv2.rectangle(window, (69, 94), (711, 456), (111, 142, 153), 2)
            if capture is not None:
                ok, frame = capture.read()
                if ok:
                    if mirror:
                        frame = cv2.flip(frame, 1)
                    window[95:455, 70:710] = cv2.resize(frame, (640, 360))
                    preview_ready = True
                    read_failures = 0
                else:
                    read_failures += 1
                    if read_failures >= 10:
                        capture.release()
                        capture = None
                        preview_ready = False
            if not preview_ready:
                message = ("Waiting for webcam signal..." if capture is not None
                           else "No signal from this webcam")
                cv2.putText(window, message, (125, 277),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.72, (179, 195, 201), 2, cv2.LINE_AA)

            for left, right, label in ((70, 165, "-"), (180, 275, "+")):
                cv2.rectangle(window, (left, 472), (right, 535), (48, 54, 62), -1)
                cv2.rectangle(window, (left, 472), (right, 535), (111, 142, 153), 2)
                cv2.putText(window, label, (left + 35, 516), cv2.FONT_HERSHEY_SIMPLEX,
                            1.0, (240, 245, 247), 2, cv2.LINE_AA)
            cv2.putText(window, f"CAM {selected[0]}", (302, 514),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.72, (240, 245, 247), 2, cv2.LINE_AA)
            button_color = (78, 132, 124) if preview_ready else (48, 54, 62)
            cv2.rectangle(window, (445, 472), (710, 535), button_color, -1)
            cv2.putText(window, "USE THIS WEBCAM", (464, 511),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.57, (240, 245, 247), 2, cv2.LINE_AA)
            if guard:
                guard()
            cv2.imshow(title, window)

            key = cv2.waitKey(30) & 0xFF
            if ord("0") <= key <= ord("9"):
                selected[0] = key - ord("0")
            elif key in (ord("a"), ord("A")):
                selected[0] = max(0, selected[0] - 1)
            elif key in (ord("d"), ord("D")):
                selected[0] = min(9, selected[0] + 1)
            elif key in (ord("r"), ord("R")):
                opened_index = None
            elif key in (10, 13) and preview_ready:
                confirmed[0] = True
            elif key in (ord("q"), 27):
                return None
            if confirmed[0] and preview_ready:
                return selected[0]
            if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                return None
    finally:
        if capture is not None:
            capture.release()
        cv2.destroyWindow(title)


def open_virtual_camera(args: argparse.Namespace, width: int, height: int):
    if args.virtual_camera is False:
        return None
    try:
        import pyvirtualcam

        camera = pyvirtualcam.Camera(
            width=width, height=height, fps=args.fps,
            fmt=pyvirtualcam.PixelFormat.BGR,
            backend=args.virtual_backend, device=args.virtual_device,
        )
    except (ImportError, RuntimeError, OSError, ValueError) as error:
        message = virtual_camera_help(error)
        if args.virtual_camera is True or args.virtual_backend or args.virtual_device:
            raise RuntimeError(message) from error
        print(f"[Webcam] {message}\n[Webcam] Continuing with local preview.")
        return None
    print(f"[Webcam] Virtual output active: {camera.device} ({width}x{height}, {args.fps:g} max FPS)")
    return camera


def virtual_camera_help(error: Exception) -> str:
    if platform.system() == "Darwin":
        return ("Virtual webcam unavailable. Install OBS Studio 30 or later, "
                "start 'Start Virtual Camera' once in OBS to install it, then stop it. "
                "Launch from START.command to install pyvirtualcam. "
                f"Detail: {error}")
    return ("Virtual webcam unavailable. Install OBS Studio (with the "
            "OBS Virtual Camera driver) or Unity Capture. If using OBS Virtual Camera, "
            "stop 'Start Virtual Camera' in OBS. "
            "Launch from START.bat to install pyvirtualcam. "
            f"Detail: {error}")


def send_virtual_frame(camera, frame: np.ndarray) -> None:
    if frame.shape[:2] != (camera.height, camera.width):
        frame = cv2.resize(frame, (camera.width, camera.height), interpolation=cv2.INTER_LINEAR)
    camera.send(np.ascontiguousarray(frame))


def download_models(mode: str = "normal") -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for destination, url in MODEL_URLS.items():
        if mode in ("naruto", "goku", "itachi") and destination == GESTURE_MODEL:
            continue
        if mode != "goku" and destination == FACE_MODEL:
            continue
        if destination.exists() and destination.stat().st_size > 100_000:
            continue

        temporary = destination.with_suffix(destination.suffix + ".part")
        print(f"[VanishCam] Downloading {destination.name}...")
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": "Vanish-Lab/1.0"}
            )
            with urllib.request.urlopen(request, timeout=60) as response:
                total = int(response.headers.get("Content-Length", 0))
                received = 0
                with temporary.open("wb") as output:
                    while chunk := response.read(1024 * 256):
                        output.write(chunk)
                        received += len(chunk)
                        if total:
                            percent = int(received * 100 / total)
                            print(f"\r  {percent:3d}%", end="", flush=True)
            print()
            os.replace(temporary, destination)
        except (OSError, urllib.error.URLError) as error:
            temporary.unlink(missing_ok=True)
            raise RuntimeError(
                "Cannot download MediaPipe models. "
                "Check your internet connection and retry."
            ) from error


def open_camera(index: int, width: int, height: int) -> cv2.VideoCapture:
    backend = {"Windows": cv2.CAP_DSHOW, "Darwin": cv2.CAP_AVFOUNDATION}.get(platform.system())
    if backend is not None:
        capture = cv2.VideoCapture(index, backend)
        if not capture.isOpened():
            capture.release()
            capture = cv2.VideoCapture(index)
    else:
        capture = cv2.VideoCapture(index)

    if not capture.isOpened():
        raise RuntimeError(
            f"Webcam {index} unavailable. Close other apps or try --camera 1."
        )

    capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return capture


def create_tasks(mode: str = "normal") -> tuple[
    vision.ImageSegmenter,
    MultiViewGestureRecognizer | MultiViewHandLandmarker | GokuPoseRecognizer,
]:
    segmenter_options = vision.ImageSegmenterOptions(
        base_options=python.BaseOptions(model_asset_path=str(SEGMENTER_MODEL), delegate=python.BaseOptions.Delegate.CPU),
        running_mode=vision.RunningMode.VIDEO,
        output_confidence_masks=True,
        output_category_mask=False,
    )
    if mode == "goku":
        if not HAND_MODEL.is_file() or not FACE_MODEL.is_file():
            raise RuntimeError("Hand or face models missing for Goku.")
        hand_options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(HAND_MODEL), delegate=python.BaseOptions.Delegate.CPU),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.35,
            min_hand_presence_confidence=0.35,
            min_tracking_confidence=0.45,
        )
        face_options = vision.FaceDetectorOptions(
            base_options=python.BaseOptions(model_asset_path=str(FACE_MODEL), delegate=python.BaseOptions.Delegate.CPU),
            running_mode=vision.RunningMode.VIDEO,
            min_detection_confidence=0.5,
        )
        segmenter = vision.ImageSegmenter.create_from_options(segmenter_options)
        try:
            hands = vision.HandLandmarker.create_from_options(hand_options)
            try:
                fallback_hands = vision.HandLandmarker.create_from_options(
                    replace(hand_options, running_mode=vision.RunningMode.IMAGE)
                )
                try:
                    face = vision.FaceDetector.create_from_options(face_options)
                except Exception:
                    fallback_hands.close()
                    raise
            except Exception:
                hands.close()
                raise
        except Exception:
            segmenter.close()
            raise
        return segmenter, GokuPoseRecognizer(hands, face, fallback_hands)
    if mode == "naruto":
        if not HAND_MODEL.is_file():
            raise RuntimeError(f"Hand model not found: {HAND_MODEL}")
        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(HAND_MODEL), delegate=python.BaseOptions.Delegate.CPU),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.35,
            min_hand_presence_confidence=0.35,
            min_tracking_confidence=0.45,
        )
        task_class = vision.HandLandmarker
        wrapper_class = MultiViewHandLandmarker
    else:
        classifier_options = mp.tasks.components.processors.ClassifierOptions(
            score_threshold=0.55,
            category_allowlist=["Victory"],
        )
        options = vision.GestureRecognizerOptions(
            base_options=python.BaseOptions(model_asset_path=str(GESTURE_MODEL), delegate=python.BaseOptions.Delegate.CPU),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.35,
            min_hand_presence_confidence=0.35,
            min_tracking_confidence=0.5,
            canned_gesture_classifier_options=classifier_options,
        )
        task_class = vision.GestureRecognizer
        wrapper_class = MultiViewGestureRecognizer

    segmenter = vision.ImageSegmenter.create_from_options(segmenter_options)
    try:
        primary = task_class.create_from_options(options)
        try:
            alternate = task_class.create_from_options(
                replace(options, running_mode=vision.RunningMode.IMAGE)
            )
        except Exception:
            primary.close()
            raise
    except Exception:
        segmenter.close()
        raise
    return segmenter, wrapper_class(primary, alternate)


def smoothstep(edge0: float, edge1: float, values: np.ndarray) -> np.ndarray:
    values = np.clip((values - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return values * values * (3.0 - 2.0 * values)


def ease_in_out_cubic(value: float) -> float:
    if value < 0.5:
        return 4.0 * value * value * value
    return 1.0 - ((-2.0 * value + 2.0) ** 3) / 2.0


def make_dissolve_fields(height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(7391)
    y, x = np.mgrid[0:height, 0:width]
    y_normal = y.astype(np.float32) / max(height - 1, 1)
    x_normal = x.astype(np.float32) / max(width - 1, 1)
    low_noise = rng.random((max(2, height // 10), max(2, width // 10)), dtype=np.float32)
    low_noise = cv2.resize(low_noise, (width, height), interpolation=cv2.INTER_CUBIC)
    fine_noise = rng.random((height, width), dtype=np.float32)
    field = (
        (1.0 - y_normal) * 0.72
        + low_noise * 0.17
        + fine_noise * 0.08
        + np.sin(x_normal * 18.0) * 0.025
    )
    return np.clip(field, 0.0, 1.0), fine_noise


def refine_mask(raw: np.ndarray, width: int, height: int) -> np.ndarray:
    """Model confidence -> alpha at frame size. Pushes mid-range confidence to 0/1
    so a body that hovers around 0.5 does not turn semi-transparent and flicker."""
    resized = cv2.resize(raw, (width, height), interpolation=cv2.INTER_LINEAR)
    resized = cv2.GaussianBlur(resized, (0, 0), sigmaX=MASK_BLUR_SIGMA, sigmaY=MASK_BLUR_SIGMA)
    return smoothstep(MASK_LOW, MASK_HIGH, resized)


def person_mask(
    segmenter: vision.ImageSegmenter,
    image: mp.Image,
    timestamp_ms: int,
    width: int,
    height: int,
) -> np.ndarray:
    result = segmenter.segment_for_video(image, timestamp_ms)
    if not result.confidence_masks:
        return np.zeros((height, width), dtype=np.float32)
    raw = np.squeeze(result.confidence_masks[0].numpy_view()).astype(np.float32)
    return refine_mask(raw, width, height)


class MaskTracker:
    """Temporal smoothing that only acts where the picture is static.

    The mask is composited onto the live frame, so a mask that lags a moving body
    bites chunks out of it. Where nothing moves the model only flickers, so there
    the fresh mask is averaged with the previous one; where pixels change the
    fresh mask is taken as is."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.mask: np.ndarray | None = None
        self._small: np.ndarray | None = None

    def update(self, fresh: np.ndarray, frame: np.ndarray) -> np.ndarray:
        height, width = fresh.shape
        small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
                           (max(1, width // 8), max(1, height // 8)), interpolation=cv2.INTER_AREA)
        previous, previous_small = self.mask, self._small
        self._small = small
        if (previous is None or previous.shape != fresh.shape
                or previous_small is None or previous_small.shape != small.shape):
            self.mask = fresh
            return fresh
        moving = cv2.dilate(cv2.absdiff(small, previous_small), np.ones((5, 5), np.uint8))
        weight = np.clip((moving.astype(np.float32) - 4.0) / 10.0, 0.0, 1.0)
        weight = MASK_STILL_WEIGHT + (1.0 - MASK_STILL_WEIGHT) * weight
        weight = cv2.resize(weight, (width, height), interpolation=cv2.INTER_LINEAR)
        self.mask = previous + weight * (fresh - previous)
        return self.mask


def match_exposure(background: np.ndarray, frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Scale the stored background to the live exposure.

    Camera auto exposure/white balance moves when a person steps in, so the
    calibration image no longer matches the live feed and the output jumps when
    the dissolve starts. Gains come from pixels far from the person, per channel."""
    step = 4
    near = cv2.dilate((mask[::step, ::step] > 0.02).astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
    bg_small = background[::step, ::step].astype(np.float32)
    live_small = frame[::step, ::step].astype(np.float32)
    usable = (~near) & (bg_small.min(axis=2) > 24) & (live_small.max(axis=2) < 245)
    if usable.sum() < 500 or usable.mean() < 0.10:
        return background
    gains = np.array([float(np.median(live_small[:, :, c][usable] / bg_small[:, :, c][usable]))
                      for c in range(3)])
    gains = np.clip(gains, 0.8, 1.25)
    if np.abs(gains - 1.0).max() < 0.01:
        return background
    return cv2.multiply(background, (*gains.tolist(), 0.0), dtype=cv2.CV_8U)


class BackgroundCapture:
    """Collect calibration frames; build the median from a still scene.

    Frames whose picture changed (somebody still walking out, a door, a hand) end
    the "still" run. The background is built only from the frames after the last
    movement, so a body that is still leaving cannot bake into it."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.items: deque = deque(maxlen=BACKGROUND_MAX_SAMPLES)  # (time, frame, moved)
        self._small: np.ndarray | None = None

    def add(self, when: float, frame: np.ndarray) -> None:
        small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
                           (max(1, frame.shape[1] // 8), max(1, frame.shape[0] // 8)),
                           interpolation=cv2.INTER_AREA)
        moved = False
        if self._small is not None and self._small.shape == small.shape:
            changed = cv2.absdiff(small, self._small) > BACKGROUND_MOTION_LEVEL
            moved = float(changed.mean()) > BACKGROUND_MOTION_FRACTION
        self._small = small
        self.items.append((when, frame.copy(), moved))

    def _still_run(self) -> list:
        run: list = []
        for item in self.items:
            run = [] if item[2] else run + [item]
        return run

    def is_moving(self) -> bool:
        return any(item[2] for item in self.items)

    def ready(self, overtime: float) -> bool:
        """``overtime`` = seconds since the nominal end of calibration."""
        if not self.items:
            return True
        if not self.is_moving():
            return True
        run = self._still_run()
        still = run[-1][0] - run[0][0] if len(run) > 1 else 0.0
        return still >= BACKGROUND_STILL_SECONDS or overtime >= BACKGROUND_MAX_EXTRA_SECONDS

    def build(self) -> np.ndarray | None:
        run = self._still_run()
        frames = [item[1] for item in (run if len(run) >= 3 else self.items)]
        if not frames:
            return None
        return np.median(np.stack(frames, axis=0), axis=0).astype(np.uint8)


def alpha_composite(person: np.ndarray, background: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    alpha_3 = alpha[:, :, None]
    return (
        person.astype(np.float32) * alpha_3
        + background.astype(np.float32) * (1.0 - alpha_3)
    ).astype(np.uint8)


def apply_dissolve(
    frame: np.ndarray,
    background: np.ndarray,
    mask: np.ndarray,
    progress: float,
    field: np.ndarray,
    sparkle_noise: np.ndarray,
    live_blend: float = 0.0,
) -> np.ndarray:
    """``live_blend`` (1 -> 0) fades from the raw live feed into the stored
    background during the first moments, so the trigger frame does not pop."""
    if progress <= 0.002:
        return _blend_live(alpha_composite(frame, background, mask), frame, live_blend)
    if progress >= 0.999:
        return background.copy()

    points = cv2.findNonZero((mask > 0.01).astype(np.uint8))
    if points is None:
        return _blend_live(background.copy(), frame, live_blend)
    x, y, width, height = cv2.boundingRect(points)
    left, top = max(0, x - 18), max(0, y - 18)
    right = min(mask.shape[1], x + width + 18)
    bottom = min(mask.shape[0], y + height + 18)
    area = np.s_[top:bottom, left:right]
    mask = mask[area]
    field = field[area]
    sparkle_noise = sparkle_noise[area]
    eased = ease_in_out_cubic(progress)
    survival = smoothstep(eased - DISSOLVE_BAND, eased + DISSOLVE_BAND, field)
    alpha = mask * survival
    output = alpha_composite(frame[area], background[area], alpha)
    # Sparkles on the dissolve front. Every term is continuous, so a mask value
    # hovering near a threshold cannot switch a sparkle on and off between frames.
    edge = (
        np.clip(1.0 - np.abs(field - eased) / 0.022, 0.0, 1.0)
        * smoothstep(0.35, 0.60, mask)
        * smoothstep(0.50, 0.58, sparkle_noise)
    )
    glow = cv2.GaussianBlur(edge, (0, 0), sigmaX=5.0, sigmaY=5.0)
    glow = np.clip(glow * 5.0 + edge, 0.0, 1.0)[:, :, None]
    cyan = np.full_like(output, (255, 228, 92), dtype=np.uint8)
    result = np.clip(
        output.astype(np.float32) * (1.0 - glow * 0.45)
        + cyan.astype(np.float32) * glow * 0.45,
        0,
        255,
    ).astype(np.uint8)
    canvas = background.copy()
    canvas[area] = result
    return _blend_live(canvas, frame, live_blend)


def _blend_live(canvas: np.ndarray, frame: np.ndarray, live_blend: float) -> np.ndarray:
    if live_blend <= 0.004:
        return canvas
    return cv2.addWeighted(canvas, 1.0 - live_blend, frame, live_blend, 0.0)


def victory_landmark_score(points: np.ndarray) -> float:
    """Riconosci indice e medio distesi usando distanze 3D, non l'orientamento."""
    if points.shape != (21, 3) or not np.isfinite(points).all():
        return 0.0

    straightness = []
    extended = []
    folded = []
    lengths = []
    # MCP, PIP, DIP e punta: indice, medio, anulare, mignolo.
    for index, base in enumerate((5, 9, 13, 17)):
        finger = points[base : base + 4]
        length = float(np.linalg.norm(np.diff(finger, axis=0), axis=1).sum())
        if length < 1e-6:
            if index < 2:
                return 0.0
            straightness.append(0.0)
            lengths.append(0.0)
            extended.append(False)
            folded.append(True)
            continue
        ratio = float(np.linalg.norm(finger[3] - finger[0])) / length
        tip_distance = float(np.linalg.norm(finger[3] - points[0]))
        joint_distance = float(np.linalg.norm(finger[1] - points[0]))
        straightness.append(ratio)
        lengths.append(length)
        extended.append(ratio >= 0.82 and tip_distance > joint_distance * 1.10)
        folded.append(ratio < 0.78 or tip_distance <= joint_distance * 1.05)

    # Di lato le dita ripiegate possono apparire dritte ma molto corte:
    # non pretendere articolazioni ben visibili per anulare e mignolo.
    reference_length = min(lengths[:2])
    for index, base in ((2, 13), (3, 17)):
        reach = float(np.linalg.norm(points[base + 3] - points[base]))
        folded[index] = folded[index] or reach < reference_length * 0.65
    if not (extended[0] and extended[1] and folded[2] and folded[3]):
        return 0.0
    # Le due punte devono essere separate; il pollice puo' restare nascosto.
    separation = float(np.linalg.norm(points[8] - points[12]))
    if separation < min(lengths[:2]) * 0.20:
        return 0.0
    # Qualita' geometrica delle dita distese, non probabilita' del classificatore.
    return float(np.clip(min(straightness[:2]), 0.0, 1.0))


def classify_gesture_result(
    result: vision.GestureRecognizerResult,
    image: mp.Image,
) -> tuple[str, float]:
    # I landmark vengono restituiti anche quando il classificatore non riconosce
    # "Victory" (ad esempio con il dorso della mano rivolto alla webcam).
    for landmarks in result.hand_world_landmarks:
        points = np.array([(point.x, point.y, point.z) for point in landmarks])
        score = victory_landmark_score(points)
        if score:
            return "Victory", score
    # Controlla SEMPRE anche la geometria visibile: la profondita' stimata
    # puo' essere imprecisa quando palmo e dita piegate sono nascosti.
    for landmarks in result.hand_landmarks:
        points = np.array([(point.x * image.width, point.y * image.height, 0.0)
                           for point in landmarks])
        score = victory_landmark_score(points)
        if score:
            return "Victory", score
    for categories in result.gestures:
        for category in categories:
            if category.category_name == "Victory" and category.score >= 0.45:
                return "Victory", float(category.score)
    if result.hand_landmarks or result.hand_world_landmarks:
        return "Hand_Detected", 0.0
    return "No_Hand", 0.0


class MultiViewGestureRecognizer:
    """Riprova la rilevazione su fotogrammi ruotati senza alterare il tracking."""

    def __init__(self, primary, alternate):
        self.primary = primary
        self.alternate = alternate
        self.preferred_rotation: int | None = None
        self.preferred_crop: str | None = None
        self.next_retry_ms = 0
        self.retry_cursor = 0

    def recognize_gesture(self, image: mp.Image, timestamp_ms: int) -> tuple[str, float]:
        result = self.primary.recognize_for_video(image, timestamp_ms)
        best = classify_gesture_result(result, image)
        if best[0] == "Victory":
            self.preferred_rotation = None
            self.preferred_crop = None
            return best
        if timestamp_ms < self.next_retry_ms:
            return best

        # IMAGE forza una nuova rilevazione; il modello VIDEO resta sul frame
        # originale. Evita timestamp/tracking incoerenti tra rotazioni diverse.
        rgb = image.numpy_view()
        height, width = rgb.shape[:2]
        # Il palmo nella posa laterale e' spesso troppo piccolo nel frame
        # completo. I due ritagli inferiori si sovrappongono e coprono entrambe
        # le mani, anche quando l'immagine e' specchiata.
        crops = {
            "full": rgb,
            "lower_left": rgb[int(height * 0.28):, :int(width * 0.78)],
            "lower_right": rgb[int(height * 0.28):, int(width * 0.22):],
        }
        views = [("full", rotation) for rotation in (0, 1, 3, 2)]
        views += [(crop, rotation) for crop in ("lower_left", "lower_right")
                  for rotation in (0, 1, 3)]
        preferred = (self.preferred_crop, self.preferred_rotation)
        selected = []
        if preferred in views:
            selected.append(preferred)
        # Spread the expensive IMAGE attempts over successive video frames.
        while len(selected) < 3:
            view = views[self.retry_cursor % len(views)]
            self.retry_cursor += 1
            if view not in selected:
                selected.append(view)
        for crop, rotation in selected:
            rotated = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(np.rot90(crops[crop], rotation)),
            )
            result = self.alternate.recognize(rotated)
            candidate = classify_gesture_result(result, rotated)
            if candidate[0] == "Victory":
                self.preferred_rotation = rotation
                self.preferred_crop = crop
                self.next_retry_ms = timestamp_ms + int(GESTURE_INTERVAL_SECONDS * 1000)
                return candidate
            if candidate[0] == "Hand_Detected":
                best = candidate
        self.preferred_rotation = None
        self.preferred_crop = None
        self.next_retry_ms = timestamp_ms + int(GESTURE_INTERVAL_SECONDS * 1000)
        return best

    def close(self) -> None:
        try:
            self.primary.close()
        finally:
            self.alternate.close()


class MultiViewHandLandmarker:
    """Track two hands in video and retry difficult views with the hand model."""

    def __init__(self, primary, alternate):
        self.primary = primary
        self.alternate = alternate
        self.preferred_view: tuple[str, int] | None = None
        self.next_retry_ms = 0
        self.last_hand_count = 0
        self.retry_cursor = 0

    def recognize_joined_hands(self, image: mp.Image, timestamp_ms: int) -> bool:
        result = self.primary.detect_for_video(image, timestamp_ms)
        self.last_hand_count = len(result.hand_landmarks)
        if joined_hands_from_landmarks(result.hand_landmarks, image.width, image.height):
            self.preferred_view = None
            return True
        if timestamp_ms < self.next_retry_ms:
            return False

        rgb = image.numpy_view()
        height, width = rgb.shape[:2]
        views = {
            "full": rgb,
            "center": rgb[int(height * 0.18):, int(width * 0.12):int(width * 0.88)],
            "lower_left": rgb[int(height * 0.22):, :int(width * 0.78)],
            "lower_right": rgb[int(height * 0.22):, int(width * 0.22):],
        }
        attempts = [("full", rotation) for rotation in (1, 3, 2)]
        attempts += [("center", rotation) for rotation in (0, 1, 3)]
        attempts += [("lower_left", 0), ("lower_right", 0)]
        selected = []
        if self.preferred_view in attempts:
            selected.append(self.preferred_view)
        while len(selected) < 2:
            view = attempts[self.retry_cursor % len(attempts)]
            self.retry_cursor += 1
            if view not in selected:
                selected.append(view)
        for crop, rotation in selected:
            rotated = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(np.rot90(views[crop], rotation)),
            )
            result = self.alternate.detect(rotated)
            self.last_hand_count = max(self.last_hand_count, len(result.hand_landmarks))
            if joined_hands_from_landmarks(result.hand_landmarks, rotated.width, rotated.height):
                self.preferred_view = (crop, rotation)
                self.next_retry_ms = timestamp_ms + 90
                return True
        self.preferred_view = None
        self.next_retry_ms = timestamp_ms + 80
        return False

    def close(self) -> None:
        try:
            self.primary.close()
        finally:
            self.alternate.close()


def recognize_gesture(
    recognizer: MultiViewGestureRecognizer,
    image: mp.Image,
    timestamp_ms: int,
) -> tuple[str, float]:
    if isinstance(recognizer, MultiViewGestureRecognizer):
        return recognizer.recognize_gesture(image, timestamp_ms)
    return classify_gesture_result(recognizer.recognize_for_video(image, timestamp_ms), image)


def start_vanish_on_gesture(state: AppState, name: str, score: float, now: float) -> bool:
    """Avvia la dissolvenza al primo riconoscimento affidabile della V."""
    if state.phase == "ready" and name == "Victory" and score >= 0.45:
        state.phase = "vanishing"
        state.vanish_started = now
        return True
    return False


def start_naruto_on_join(state: AppState, joined: bool, now: float) -> bool:
    if state.phase == "ready" and joined:
        state.phase = "naruto_vanishing"
        state.vanish_started = now
        return True
    return False


def set_fullscreen(enabled: bool) -> None:
    mode = cv2.WINDOW_FULLSCREEN if enabled else cv2.WINDOW_NORMAL
    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, mode)


def self_test() -> int:
    """Check bundled resources and model initialization without opening a webcam."""
    modes = edition_modes()
    required = [SEGMENTER_MODEL]
    if any(mode in modes for mode in ("normal", "particles")):
        required.append(GESTURE_MODEL)
    if any(mode in modes for mode in ("naruto", "goku", "itachi")):
        required.append(HAND_MODEL)
    if "goku" in modes:
        required.extend((FACE_MODEL, TELEPORT_SOUND_PATH))
    if "itachi" in modes:
        required.append(ITACHI_FACE_MODEL)
    if "naruto" in modes:
        required.extend((LOG_PATH, SOUND_PATH))
    missing = [path.name for path in required if not path.is_file()]
    if missing:
        raise RuntimeError(f"Missing resources: {', '.join(missing)}")
    if "naruto" in modes:
        load_log()
    for sound_path in (SOUND_PATH, TELEPORT_SOUND_PATH):
        if sound_path not in required:
            continue
        sound = VanishSound(sound_path)
        sound.close()
    for mode in modes:
        if mode == "itachi":
            itachi_app().self_test()
            continue
        segmenter, recognizer = create_tasks(mode)
        try:
            recognizer.close()
        finally:
            segmenter.close()
    print("[Webcam] Self-test done: models, assets and audio present.")
    return 0


def run(guard=None, on_mode=None) -> int:
    """``guard`` (optional) is called before every frame and may raise to stop;
    ``on_mode`` (optional) receives the chosen effect."""
    args = parse_args()
    if getattr(args, "self_test", False):
        return self_test()
    available = edition_modes()
    check = guard
    mode = args.mode or (available[0] if len(available) == 1 else (
        choose_mode(available, guard=check) if check else choose_mode(available)))
    if mode is None:
        return 0
    if on_mode is not None:
        on_mode(mode)
    if args.camera is None:
        args.camera = (choose_camera(mirror=not args.no_mirror, guard=check)
                       if check else choose_camera(mirror=not args.no_mirror))
        if args.camera is None:
            return 0
    if mode == "goku":
        args.goku_delay = choose_goku_delay(guard=check) if check else choose_goku_delay()
        if args.goku_delay is None:
            return 0
    if mode == "itachi":
        if check:
            check()
        return run_itachi(args, check)
    with ExitStack() as resources:
        if check:
            check()
            return run_camera(args, resources, mode, guard)
        return run_camera(args, resources, mode)


def itachi_app():
    """Import the 3D Itachi engine only when needed (OpenGL, extra models).

    It shares this app's MediaPipe models instead of keeping its own copies."""
    try:
        from .itachi_cam import main as itachi_main, tracking
    except ImportError:
        from itachi_cam import main as itachi_main, tracking
    tracking.SEGMENTER_MODEL = SEGMENTER_MODEL
    tracking.HAND_MODEL = HAND_MODEL
    tracking.FACE_MODEL = ITACHI_FACE_MODEL
    return itachi_main


def itachi_args(args: argparse.Namespace) -> argparse.Namespace:
    """Map VanishCam options onto the Itachi engine's; keep 1280x720 as its default size."""
    options = itachi_app().parse_args([])
    if (args.width, args.height) != (960, 540):
        options.width, options.height = args.width, args.height
    for name in ("camera", "fps", "no_mirror", "fullscreen", "gesture_debug",
                 "virtual_camera", "virtual_backend", "virtual_device"):
        setattr(options, name, getattr(args, name))
    return options


def run_itachi(args: argparse.Namespace, guard=None) -> int:
    """Itachi 3D: same window title and virtual camera as the other effects."""
    download_models("itachi")
    return itachi_app().run(itachi_args(args), guard=guard, window=WINDOW_NAME)


def run_camera(args: argparse.Namespace, resources: ExitStack, mode: str, guard=None) -> int:
    download_models(mode)
    capture = open_camera(args.camera, args.width, args.height)
    resources.callback(capture.release)
    capture.set(cv2.CAP_PROP_FPS, args.fps)
    segmenter, recognizer = create_tasks(mode)
    resources.callback(segmenter.close)
    resources.callback(recognizer.close)
    log_sprite = load_log() if mode == "naruto" else None
    sound_path = {"naruto": SOUND_PATH, "goku": TELEPORT_SOUND_PATH}.get(mode)
    vanish_sound = VanishSound(sound_path) if sound_path is not None else None
    if vanish_sound is not None:
        resources.callback(vanish_sound.close)
    resources.callback(cv2.destroyAllWindows)
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, args.width, args.height)

    state = AppState(
        calibration_started=time.perf_counter(), fullscreen=args.fullscreen
    )
    if state.fullscreen:
        set_fullscreen(True)

    background: np.ndarray | None = None
    background_capture = BackgroundCapture()
    calibration_waiting = False
    effect_background: np.ndarray | None = None
    mask_tracker = MaskTracker()
    last_mask: np.ndarray | None = None
    last_mask_at = float("-inf")
    dissolve_field: np.ndarray | None = None
    sparkle_noise: np.ndarray | None = None
    log_anchor: tuple[int, int, int] | None = None
    log_cache: dict[int, np.ndarray] = {}
    vanished_frame: np.ndarray | None = None
    particle_effect: ParticleEffect | None = None
    goku_effect: GokuTeleport | None = None
    goku_delay = getattr(args,"goku_delay",HOLD_SECONDS)
    goku_gate = GokuGestureGate(hold_seconds=goku_delay) if mode == "goku" else None
    goku_countdown_remaining: float | None = None
    virtual_camera = None
    virtual_camera_initialized = False
    calibration_remaining = None
    last_gesture_report = 0.0
    started = time.perf_counter()
    print("[Webcam] Step out of frame for 4 seconds: capturing background.")
    if mode == "goku":
        print(f"[Webcam] Goku: two fingers together on forehead for {goku_delay:g} seconds to vanish or reappear. "
              "Rilascia la posa prima di ripetere il gesto.")
        print("[Webcam] Keys: SPACE new background, F fullscreen, Q quit.")
    else:
        print("[Webcam] Keys in window: SPACE new background, "
              "R riappari, V svanisci, F fullscreen, Q esci.")

    try:
        while True:
            if guard is not None:
                guard()
            ok, camera_frame = capture.read()
            if not ok:
                raise RuntimeError("Webcam stopped returning frames.")

            if not args.no_mirror:
                camera_frame = cv2.flip(camera_frame, 1)

            height, width = camera_frame.shape[:2]
            if not virtual_camera_initialized:
                virtual_camera = open_virtual_camera(args, width, height)
                virtual_camera_initialized = True
                if virtual_camera is not None:
                    resources.callback(virtual_camera.close)
            if mode == "normal" and (dissolve_field is None or dissolve_field.shape != (height, width)):
                dissolve_field, sparkle_noise = make_dissolve_fields(height, width)
            now = time.perf_counter()

            elapsed_ms = int((now - started) * 1000)
            mp_image = None

            if (mode == "goku" and background is not None
                    and state.phase in ("ready", "vanished")
                    and now - state.last_gesture_check >= 0.10):
                state.last_gesture_check = now
                rgb = cv2.cvtColor(camera_frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                pose = recognizer.recognize_pose(mp_image, elapsed_ms)
                if args.gesture_debug and now - last_gesture_report >= 1.0:
                    held = 0.0 if goku_gate.hold_started is None else now - goku_gate.hold_started
                    print(f"[Goku] faces={recognizer.last_face_count}, "
                          f"mani={recognizer.last_hand_count}, posa={pose}, "
                          f"tenuta={held:.2f}/{goku_gate.hold_seconds:g} s")
                    last_gesture_report = now
                if goku_gate.update(pose, now):
                    action = "Riapparizione" if state.phase == "vanished" else "Sparizione"
                    print(f"[Goku] {action}!")
                    goku_countdown_remaining = None
                    mask = person_mask(segmenter, mp_image, elapsed_ms, width, height)
                    goku_effect = GokuTeleport(camera_frame, background, mask)
                    appearing = state.phase == "vanished"
                    state.phase = "goku_appearing" if appearing else "goku_vanishing"
                    state.vanish_started = time.perf_counter()
                    vanish_sound.play()
                elif pose and goku_gate.armed and goku_gate.hold_started is not None:
                    left = goku_gate.hold_seconds - (now - goku_gate.hold_started)
                    remaining = (max(.1,float(np.ceil(left*10)/10)) if goku_gate.hold_seconds < 1
                                 else max(1,int(np.ceil(left))))
                    if remaining != goku_countdown_remaining:
                        action = "Riapparizione" if state.phase == "vanished" else "Sparizione"
                        print(f"[Goku] {action} tra {remaining:g}...")
                        goku_countdown_remaining = remaining
                elif goku_gate.hold_started is None:
                    goku_countdown_remaining = None

            if state.phase == "calibrating":
                elapsed = now - state.calibration_started
                remaining = max(0, int(np.ceil(CALIBRATION_SECONDS - elapsed)))
                if remaining != calibration_remaining:
                    print(f"[Webcam] Capturing background: {remaining} seconds.")
                    calibration_remaining = remaining
                if elapsed >= CALIBRATION_SECONDS - BACKGROUND_SAMPLE_SECONDS:
                    background_capture.add(now, camera_frame)
                if elapsed >= CALIBRATION_SECONDS:
                    if background_capture.ready(elapsed - CALIBRATION_SECONDS):
                        background = background_capture.build()
                        if background is None:
                            background = camera_frame.copy()
                        background_capture.reset()
                        calibration_waiting = False
                        state.phase = "ready"
                        print("[Webcam] Background ready. You can step back into frame.")
                    elif not calibration_waiting:
                        calibration_waiting = True
                        print("[Webcam] Movement in the background capture: "
                              "hold still / stay out of frame...")
                display = camera_frame

            elif background is None:
                state.phase = "calibrating"
                state.calibration_started = now
                display = camera_frame

            elif mode == "goku" and state.phase in ("goku_vanishing", "goku_appearing"):
                appearing = state.phase == "goku_appearing"
                age = time.perf_counter() - state.vanish_started
                display = goku_effect.render(background, age, appearing)
                if age >= TELEPORT_SECONDS:
                    state.phase = "ready" if appearing else "vanished"
                    vanished_frame = None if appearing else background.copy()

            elif state.phase == "vanished":
                if vanished_frame is None:
                    vanished_frame = background.copy()
                    if mode == "naruto" and log_anchor is not None:
                        overlay_log(vanished_frame, log_sprite, landed_log_anchor(log_anchor, height),
                                    cache=log_cache)
                display = vanished_frame

            else:
                mask = last_mask
                if (
                    state.phase == "ready"
                    and mode != "goku"
                    and now - state.last_gesture_check >=
                    (0.08 if mode == "naruto" else GESTURE_INTERVAL_SECONDS)
                ):
                    state.last_gesture_check = now
                    rgb = cv2.cvtColor(camera_frame, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    if mode != "naruto":
                        name, score = recognize_gesture(recognizer, mp_image, elapsed_ms)
                        state.gesture_label = f'{name} {score:.2f}'
                        if args.gesture_debug and now - last_gesture_report >= 1.0:
                            print(
                                f"[Gesto] {name}, valore={score:.2f}, "
                                f"ritaglio={recognizer.preferred_crop or 'full'}, "
                                f"rotazione={recognizer.preferred_rotation or 0}"
                            )
                            last_gesture_report = now
                        start_vanish_on_gesture(state, name, score, now)
                    else:
                        joined = recognizer.recognize_joined_hands(mp_image, elapsed_ms)
                        if args.gesture_debug and now - last_gesture_report >= 1.0:
                            print(f"[Hands] detected={recognizer.last_hand_count}, "
                                  f"unite={joined}, vista={recognizer.preferred_view or 'full'}")
                            last_gesture_report = now
                        if start_naruto_on_join(state, joined, time.perf_counter()):
                            vanish_sound.play()

                if state.phase in ("vanishing", "naruto_vanishing"):
                    # Normal tracks the silhouette every frame. Particles captures
                    # it once; Naruto needs it only while the person is visible.
                    needs_mask = (
                        (mode == "normal" and (mask is None or now - last_mask_at >= MASK_REFRESH_SECONDS))
                        or (mode == "particles" and particle_effect is None)
                        or (mode == "naruto" and (log_anchor is None or now - state.vanish_started < 0.13))
                    )
                    if needs_mask:
                        if mp_image is None:
                            rgb = cv2.cvtColor(camera_frame, cv2.COLOR_BGR2RGB)
                            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                        new_mask = person_mask(segmenter, mp_image, elapsed_ms, width, height)
                        if mode == "normal":
                            mask = mask_tracker.update(new_mask, camera_frame)
                        elif last_mask is None or last_mask.shape != new_mask.shape:
                            mask = new_mask
                        else:
                            mask = np.clip(0.55 * new_mask + 0.45 * last_mask, 0.0, 1.0)
                        last_mask = mask
                        last_mask_at = now
                    if mode == "naruto" and log_anchor is None:
                        log_anchor = substitution_anchor(mask)

                if mode == "naruto" and state.phase == "naruto_vanishing":
                    age = max(0.04, time.perf_counter() - state.vanish_started)
                    display = render_substitution(
                        camera_frame, background, mask, log_sprite, log_anchor, age, log_cache
                    )
                    if age >= EFFECT_SECONDS:
                        state.phase = "vanished"
                        vanished_frame = display
                elif mode == "particles" and state.phase == "vanishing":
                    if particle_effect is None:
                        particle_effect = ParticleEffect(camera_frame, mask)
                    age = time.perf_counter() - state.vanish_started
                    display = particle_effect.render(background, age)
                    if age >= PARTICLE_SECONDS:
                        state.phase = "vanished"
                        vanished_frame = display
                elif state.phase == "ready":
                    display = camera_frame
                else:
                    progress = 0.0
                    live_blend = 0.0
                    if state.phase == "vanishing" and state.vanish_started is not None:
                        age = time.perf_counter() - state.vanish_started
                        raw_progress = min(1.0, age / VANISH_SECONDS)
                        progress = raw_progress * raw_progress * (3.0 - 2.0 * raw_progress)
                        lead = min(1.0, max(0.0, age / LEAD_IN_SECONDS))
                        live_blend = 1.0 - lead * lead * (3.0 - 2.0 * lead)
                        if progress >= 1.0:
                            state.phase = "vanished"
                    if effect_background is None:
                        effect_background = match_exposure(background, camera_frame, mask)
                    display = apply_dissolve(
                        camera_frame, effect_background, mask, progress, dissolve_field,
                        sparkle_noise, live_blend,
                    )
                    if state.phase == "vanished":
                        vanished_frame = display

            if guard is not None:
                guard()
            if virtual_camera is not None:
                send_virtual_frame(virtual_camera, display)
            if state.phase != state.phase_logged:
                state.phase_logged = state.phase
                with open('/Users/danyarkham/muse/lab/vanishcam-en/state.log','a') as fh:
                    fh.write(f"{time.strftime('%H:%M:%S')} mode={mode} phase={state.phase} gesture={state.gesture_label}\n")
            fps_now = 1.0 / max(1e-6, time.perf_counter() - state.last_frame_at) if state.last_frame_at else 0.0
            state.last_frame_at = time.perf_counter()
            state.fps_ema = fps_now if not state.fps_ema else 0.9 * state.fps_ema + 0.1 * fps_now
            cv2.putText(display, f"{mode} {state.fps_ema:.0f} fps {state.phase} {state.gesture_label}", (12, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(display, "SPACE reset background   V vanish   R reappear   F fullscreen   Q quit",
                        (12, display.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (140, 255, 170), 2, cv2.LINE_AA)
            cv2.imshow(WINDOW_NAME, display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                state.phase = "calibrating"
                state.calibration_started = now
                state.vanish_started = None
                log_anchor = None
                last_mask = None
                last_mask_at = float("-inf")
                mask_tracker.reset()
                effect_background = None
                vanished_frame = None
                particle_effect = None
                goku_effect = None
                if goku_gate is not None:
                    goku_gate.reset()
                    goku_countdown_remaining = None
                background_capture.reset()
                calibration_waiting = False
                calibration_remaining = None
                print("[Webcam] Step out of frame for 4 seconds: capturing new background.")
            elif key == ord("r"):
                if background is not None and mode != "goku":
                    state.phase = "ready"
                    state.vanish_started = None
                    vanished_frame = None
                    log_anchor = None
                    last_mask = None
                    last_mask_at = float("-inf")
                    mask_tracker.reset()
                    effect_background = None
                    particle_effect = None
            elif key == ord("v") and background is not None and mode != "goku":
                state.phase = "naruto_vanishing" if mode == "naruto" else "vanishing"
                state.vanish_started = time.perf_counter()
                if mode == "naruto":
                    vanish_sound.play()
                    log_anchor = None
                vanished_frame = None
                particle_effect = None
                last_mask = None
                last_mask_at = float("-inf")
                mask_tracker.reset()
                effect_background = None
            elif key == ord("f"):
                state.fullscreen = not state.fullscreen
                set_fullscreen(state.fullscreen)
            if virtual_camera is not None:
                virtual_camera.sleep_until_next_frame()
    finally:
        resources.close()

    return 0


def main() -> int:
    try:
        return run()
    except KeyboardInterrupt:
        return 0
    except Exception as error:
        print(f"\n[VanishCam] ERROR: {error}", file=sys.stderr)
        return 1

if __name__ == "__main__":
    raise SystemExit(main())
