"""MediaPipe trackers: person segmentation, chest hand seal and iris/eyelids."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_DIR = Path(__file__).resolve().parent / "models"
SEGMENTER_MODEL = MODEL_DIR / "selfie_segmenter_landscape.tflite"
HAND_MODEL = MODEL_DIR / "hand_landmarker.task"
FACE_MODEL = MODEL_DIR / "face_landmarker.task"

# FaceMesh indices: eye corners, mid upper/lower lid, iris centre and ring.
EYES = (
    dict(corners=(33, 133), upper=159, lower=145),
    dict(corners=(362, 263), upper=386, lower=374),
)
IRISES = ((468, (469, 470, 471, 472)), (473, (474, 475, 476, 477)))


class _Clock:
    """Strictly increasing millisecond timestamps for VIDEO-mode tasks."""

    def __init__(self) -> None:
        self.last = -1

    def __call__(self, ms: int) -> int:
        self.last = max(ms, self.last + 1)
        return self.last


def to_mp(frame_bgr: np.ndarray) -> mp.Image:
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))


class Segmenter:
    def __init__(self) -> None:
        options = vision.ImageSegmenterOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(SEGMENTER_MODEL), delegate=mp_python.BaseOptions.Delegate.CPU),
            running_mode=vision.RunningMode.VIDEO,
            output_confidence_masks=True, output_category_mask=False)
        self.task = vision.ImageSegmenter.create_from_options(options)
        self.clock = _Clock()
        self.history: list[np.ndarray] = []

    def __call__(self, frame_bgr: np.ndarray, ms: int, width: int, height: int,
                 dilate_frac: float = 0.035) -> tuple[np.ndarray, np.ndarray]:
        # MediaPipe returns masks at input resolution (upscaled on the CPU),
        # so segment a small copy and upscale the mask ourselves.
        sw = 512
        sh = max(16, round(sw * height / width))
        small_rgb = cv2.cvtColor(cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=small_rgb)
        result = self.task.segment_for_video(image, self.clock(ms))
        if not result.confidence_masks:
            small = np.zeros((sh, sw), np.float32)
        else:
            small = np.squeeze(result.confidence_masks[0].numpy_view()).astype(np.float32)
        # Low-res temporal max (3 frames) hides one-frame segmentation dropouts
        # in the clean plate; the body mask itself stays sharp and current.
        self.history = (self.history + [small])[-3:]
        steady = np.max(np.stack(self.history), axis=0)
        sh, sw = small.shape
        k = max(3, int(round(sw * dilate_frac)) * 2 + 1)
        dil = cv2.dilate((steady > 0.25).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        dil = cv2.GaussianBlur(dil.astype(np.float32), (0, 0), k / 4)
        dil = np.clip(dil * 1.6, 0, 1)
        soft = np.clip((cv2.GaussianBlur(small, (0, 0), 0.7) - 0.15) / 0.65, 0.0, 1.0)
        dil = np.maximum(dil, soft)
        mask = cv2.resize(soft, (width, height), interpolation=cv2.INTER_LINEAR)
        dil = cv2.resize(dil, (width, height), interpolation=cv2.INTER_LINEAR)
        return mask, dil

    def close(self) -> None:
        self.task.close()


# ------------------------------------------------------------------ gesture
def _largest_person(mask: np.ndarray):
    binary = (mask > 0.48).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    if count < 2:
        return None
    comp = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, area = (int(v) for v in stats[comp])
    if area < mask.size * 0.025 or w < 20 or h < 35:
        return None
    return x, y, w, h


def hands_touch_at_chest(hands, mask: np.ndarray) -> bool:
    """Two touching hands in front of the middle of the torso."""
    if len(hands) != 2 or any(len(h) != 21 for h in hands):
        return False
    person = _largest_person(mask)
    if person is None:
        return False
    x, y, width, height = person
    fh, fw = mask.shape
    pts = [np.asarray([(p.x * fw, p.y * fh) for p in hand], np.float32) for hand in hands]
    if not all(np.isfinite(p).all() for p in pts):
        return False
    sizes = [max(float(np.linalg.norm(p[9] - p[0])), float(np.linalg.norm(p[5] - p[17]))) for p in pts]
    if min(sizes) < 10 or max(sizes) > min(sizes) * 2.5:
        return False
    size = sum(sizes) * 0.5
    palms = [p[[0, 5, 9, 13, 17]].mean(axis=0) for p in pts]
    center = (palms[0] + palms[1]) * 0.5
    if (abs(center[0] - (x + width * 0.5)) > max(width * 0.23, height * 0.17)
            or not y + height * 0.19 <= center[1] <= y + height * 0.85):
        return False
    if np.linalg.norm(palms[0] - palms[1]) > size * 1.45:
        return False
    contact = [4, 5, 8, 9, 12, 13, 16, 17, 20]
    distances = np.linalg.norm(pts[0][contact, None] - pts[1][None, contact], axis=2)
    return float(np.min(distances)) <= size * 0.48


class HandSeal:
    """Hand landmarks (VIDEO) with a cropped IMAGE retry for overlapping hands."""

    def __init__(self) -> None:
        opts = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(HAND_MODEL), delegate=mp_python.BaseOptions.Delegate.CPU),
            running_mode=vision.RunningMode.VIDEO, num_hands=2,
            min_hand_detection_confidence=0.35, min_hand_presence_confidence=0.35,
            min_tracking_confidence=0.45)
        self.video = vision.HandLandmarker.create_from_options(opts)
        self.image = vision.HandLandmarker.create_from_options(
            replace(opts, running_mode=vision.RunningMode.IMAGE))
        self.clock = _Clock()
        self.next_retry = 0
        self.last_hand_count = 0

    def __call__(self, image: mp.Image, ms: int, mask: np.ndarray) -> bool:
        hands = self.video.detect_for_video(image, self.clock(ms)).hand_landmarks
        self.last_hand_count = len(hands)
        if hands_touch_at_chest(hands, mask):
            return True
        if ms < self.next_retry:
            return False
        self.next_retry = ms + 170
        rgb = image.numpy_view()
        x1, x2 = round(image.width * 0.18), round(image.width * 0.82)
        y1, y2 = round(image.height * 0.16), round(image.height * 0.95)
        crop = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb[y1:y2, x1:x2]))
        found = self.image.detect(crop).hand_landmarks
        self.last_hand_count = max(self.last_hand_count, len(found))
        mapped = [[SimpleNamespace(x=(x1 + p.x * crop.width) / image.width,
                                   y=(y1 + p.y * crop.height) / image.height) for p in hand] for hand in found]
        return hands_touch_at_chest(mapped, mask)

    def close(self) -> None:
        self.video.close()
        self.image.close()


@dataclass
class GestureGate:
    """Fire once per seal; the hands must part for a moment before re-arming."""

    armed: bool = True
    release_started: float | None = None

    def update(self, pose: bool, now: float) -> bool:
        if not pose:
            if self.release_started is None:
                self.release_started = now
            if now - self.release_started >= 0.3:
                self.armed = True
            return False
        self.release_started = None
        if self.armed:
            self.armed = False
            return True
        return False

    def reset(self, armed: bool = False) -> None:
        self.armed = armed
        self.release_started = None


# --------------------------------------------------------------------- eyes
class EyeTracker:
    def __init__(self) -> None:
        opts = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(FACE_MODEL), delegate=mp_python.BaseOptions.Delegate.CPU),
            running_mode=vision.RunningMode.VIDEO, num_faces=1,
            min_face_detection_confidence=0.4, min_face_presence_confidence=0.4,
            min_tracking_confidence=0.4)
        self.task = vision.FaceLandmarker.create_from_options(opts)
        self.clock = _Clock()
        self.smoothed: list[dict] | None = None
        self.face_center: tuple[float, float] | None = None
        self.misses = 0

    def __call__(self, image: mp.Image, ms: int) -> list[dict] | None:
        result = self.task.detect_for_video(image, self.clock(ms))
        if not result.face_landmarks or len(result.face_landmarks[0]) < 478:
            self.misses += 1
            if self.misses > 4:
                self.smoothed = None
                self.face_center = None
            return self.smoothed
        self.misses = 0
        w, h = image.width, image.height
        lm = np.array([(p.x * w, p.y * h) for p in result.face_landmarks[0]], np.float32)
        self.face_center = tuple(float(v) for v in lm[[1, 4, 6, 168]].mean(0))
        eyes = []
        irises = [(lm[c], np.mean(np.linalg.norm(lm[list(r)] - lm[c], axis=1))) for c, r in IRISES]
        for spec in EYES:
            a, b = lm[spec["corners"][0]], lm[spec["corners"][1]]
            if a[0] > b[0]:
                a, b = b, a
            center = (a + b) * 0.5
            angle = math.atan2(b[1] - a[1], b[0] - a[0])
            ca, sa = math.cos(angle), math.sin(angle)

            def local_y(p):
                q = p - center
                return -sa * q[0] + ca * q[1]

            upper = max(1.5, -local_y(lm[spec["upper"]]) * 1.12)
            lower = max(1.5, local_y(lm[spec["lower"]]) * 1.12)
            iris_c, iris_r = min(irises, key=lambda it: float(np.linalg.norm(it[0] - center)))
            eyes.append(dict(iris=(float(iris_c[0]), float(iris_c[1])), radius=float(iris_r) * 1.08,
                             center=(float(center[0]), float(center[1])),
                             half_width=float(np.linalg.norm(b - a) * 0.5 * 1.04),
                             angle=float(angle), upper=float(upper), lower=float(lower)))
        if self.smoothed is not None and len(self.smoothed) == len(eyes):
            k = 0.55
            for old, new in zip(self.smoothed, eyes):
                for key, value in new.items():
                    if isinstance(value, tuple):
                        new[key] = tuple(o * (1 - k) + v * k for o, v in zip(old[key], value))
                    else:
                        new[key] = old[key] * (1 - k) + value * k
        self.smoothed = eyes
        return eyes

    def close(self) -> None:
        self.task.close()
