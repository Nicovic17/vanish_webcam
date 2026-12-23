"""Capture the empty room: wait until the person has really left the frame.

A timer alone photographs whoever is still sitting there, and the effect then
"vanishes" them into a still picture of themselves. Here the background is taken
only from a window of frames where nobody is visible and nothing moves.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

VISIBLE, MOVING, SETTLING = "visible", "moving", "settling"

WARMUP_SECONDS = 1.0      # exposure and white balance settle after opening
SETTLE_SECONDS = 1.2      # empty and still for this long: take the background
# The segmenter sometimes calls a sofa a person. Without a face, and once the
# place where the face was has changed, a longer still window is enough.
DOUBTFUL_SECONDS = 4.0
CHECK_SECONDS = 0.10
PERSON_FRACTION = 0.02    # share of the frame the segmenter may call "person"
PIXEL_CHANGE = 14         # 0-255, on the reduced frame
# Blinking lights or a curtain stay below this; a person at a desk is far above.
MOVING_FRACTION = 0.02
FACE_CHANGED_FRACTION = 0.35
SMALL = (160, 90)
MODEL_SIZE = (512, 288)


def changed_fraction(first: np.ndarray, second: np.ndarray) -> float:
    if first.size == 0:
        return 0.0
    return float((cv2.absdiff(first, second).max(axis=2) > PIXEL_CHANGE).mean())


class PersonDetector:
    """Face box (0-1 coordinates) and share of the frame covered by a person."""

    def __init__(self, segmenter_model: Path, face_model: Path) -> None:
        self.segmenter = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(segmenter_model)),
            running_mode=vision.RunningMode.IMAGE,
            output_confidence_masks=True, output_category_mask=False))
        try:
            self.faces = vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(face_model)),
                running_mode=vision.RunningMode.IMAGE, min_detection_confidence=0.35))
        except Exception:
            self.segmenter.close()
            raise

    def __call__(self, frame_bgr: np.ndarray):
        small = cv2.resize(frame_bgr, MODEL_SIZE, interpolation=cv2.INTER_AREA)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        face = None
        found = self.faces.detect(image).detections
        if found:
            box = max((item.bounding_box for item in found), key=lambda item: item.width * item.height)
            face = (box.origin_x / MODEL_SIZE[0], box.origin_y / MODEL_SIZE[1],
                    (box.origin_x + box.width) / MODEL_SIZE[0], (box.origin_y + box.height) / MODEL_SIZE[1])
        masks = self.segmenter.segment(image).confidence_masks
        coverage = float((masks[0].numpy_view() > 0.5).mean()) if masks else 0.0
        return face, coverage

    def close(self) -> None:
        try:
            self.segmenter.close()
        finally:
            self.faces.close()


class BackgroundCapture:
    """Feed every frame to ``update``; it returns the background once it is safe."""

    def __init__(self, detect_person) -> None:
        self.detect_person = detect_person
        self.reset()

    def reset(self) -> None:
        self.status = SETTLING
        self.started: float | None = None
        self.last_check = float("-inf")
        self.seen: tuple[np.ndarray, tuple[slice, slice]] | None = None
        self.forced = False
        self._restart(None, 0.0)

    def force(self) -> None:
        """Accept the next still window even if somebody seems to be there (posters, TVs)."""
        self.forced = True

    def _restart(self, small: np.ndarray | None, now: float) -> None:
        self.anchor, self.window_started = small, now
        self.total: np.ndarray | None = None
        self.count = 0

    def _face_place_changed(self, small: np.ndarray) -> bool:
        if self.seen is None:
            return True
        picture, area = self.seen
        return changed_fraction(picture[area], small[area]) >= FACE_CHANGED_FRACTION

    def update(self, frame: np.ndarray, now: float) -> np.ndarray | None:
        if self.started is None:
            self.started = now
        small = cv2.resize(frame, SMALL, interpolation=cv2.INTER_AREA)
        # Compare with the start of the window, so slow movements add up.
        if self.anchor is None or changed_fraction(self.anchor, small) > MOVING_FRACTION:
            if self.anchor is not None and self.status != VISIBLE:
                self.status = MOVING
            self._restart(small, now)
        if self.total is None or self.total.shape != frame.shape:
            self.total, self.count = np.zeros(frame.shape, np.float32), 0
        cv2.accumulate(frame, self.total)
        self.count += 1

        if now - self.last_check < CHECK_SECONDS:
            return None
        self.last_check = now
        face, coverage = self.detect_person(frame)
        still_for = now - self.window_started
        needed = SETTLE_SECONDS
        if not self.forced:
            if face is not None:
                height, width = small.shape[:2]
                area = (slice(max(0, int(face[1] * height)), max(1, int(np.ceil(face[3] * height)))),
                        slice(max(0, int(face[0] * width)), max(1, int(np.ceil(face[2] * width)))))
                self.seen = (small, area)
                self.status = VISIBLE
                self._restart(small, now)
                return None
            if coverage > PERSON_FRACTION:
                if not self._face_place_changed(small):
                    self.status = VISIBLE
                    self._restart(small, now)
                    return None
                needed = DOUBTFUL_SECONDS
        self.status = SETTLING if still_for >= CHECK_SECONDS else MOVING
        if still_for < needed or now - self.started < WARMUP_SECONDS or self.count < 5:
            return None
        # The room is still, so the mean is as sharp as one frame but less noisy.
        return np.rint(self.total / self.count).astype(np.uint8)
