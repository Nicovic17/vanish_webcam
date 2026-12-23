"""Two-finger forehead trigger and a brief comic-style teleport effect."""

from __future__ import annotations

from dataclasses import dataclass
import math
from types import SimpleNamespace

import cv2
import mediapipe as mp
import numpy as np

try:
    from .itachi_cam.blend import blend
except ImportError:
    from itachi_cam.blend import blend


HOLD_SECONDS = 1.0
TELEPORT_SECONDS = 0.25
SNAP_SECONDS = 0.045
# A hand on the forehead is often lost for a few frames: keep the hold alive.
TRACKING_GRACE_SECONDS = 0.5
# The hand also hides the face: reuse its last position for this long.
FACE_MEMORY_MS = 1000
HAND_RETRY_MS = 100
IDLE_HAND_RETRY_MS = 250   # No hand in sight: the second look can be rarer.


@dataclass(frozen=True)
class PoseLimits:
    # Fingertips pressed on the forehead bend a little, so index and middle only
    # need to be mostly extended; ring and pinky reject the pose when fully open.
    extended: float = 0.62
    open: float = 0.80
    tip_gap_palms: float = 0.65
    alignment: float = 0.75
    # With a fringe the fingertips rest on the hair, well above the face box.
    forehead_top: float = 0.40
    forehead_bottom: float = 0.46
    forehead_side: float = 0.18


START_LIMITS = PoseLimits()
# The landmarks of a still hand jitter: once the pose has been recognised, a
# slightly less exact one keeps it going instead of restarting the countdown.
KEEP_LIMITS = PoseLimits(extended=0.50, open=0.92, tip_gap_palms=0.85, alignment=0.60,
                         forehead_top=0.60, forehead_bottom=0.56, forehead_side=0.30)
KEEP_MS = 400


def _finger_straight(points: np.ndarray, joints: tuple[int, int, int, int], ratio: float) -> bool:
    chain = points[list(joints)]
    length = np.linalg.norm(np.diff(chain, axis=0), axis=1).sum()
    return length > 1e-6 and np.linalg.norm(chain[-1] - chain[0]) / length > ratio


def fingers_on_forehead(hands, faces, width: int, height: int,
                        limits: PoseLimits = START_LIMITS) -> bool:
    """Match joined, extended index/middle fingertips to a detected forehead."""
    return forehead_pose_problem(hands, faces, width, height, limits) is None


def forehead_pose_problem(hands, faces, width: int, height: int,
                          limits: PoseLimits = START_LIMITS) -> str | None:
    """Why the pose is not accepted (shown by --gesture-debug), or None if it is."""
    if not faces:
        return "face not visible"
    if not hands:
        return "hand not visible"
    problem = "hand too small"
    for hand in hands:
        if len(hand) != 21:
            continue
        points = np.asarray([(p.x * width, p.y * height) for p in hand], np.float32)
        if not np.isfinite(points).all():
            continue
        palm = max(np.linalg.norm(points[5] - points[17]),
                   np.linalg.norm(points[0] - points[9]))
        if palm < 10:
            continue
        if not (_finger_straight(points, (5, 6, 7, 8), limits.extended)
                and _finger_straight(points, (9, 10, 11, 12), limits.extended)):
            problem = "index and middle bent"
            continue
        if (_finger_straight(points, (13, 14, 15, 16), limits.open)
                or _finger_straight(points, (17, 18, 19, 20), limits.open)):
            problem = "ring or pinky open"
            continue
        if np.linalg.norm(points[8] - points[12]) > palm * limits.tip_gap_palms:
            problem = "index and middle apart"
            continue
        index_direction = points[8] - points[5]
        middle_direction = points[12] - points[9]
        alignment = np.dot(index_direction, middle_direction) / max(
            np.linalg.norm(index_direction) * np.linalg.norm(middle_direction), 1e-6,
        )
        if alignment < limits.alignment:
            problem = "index and middle apart"
            continue
        problem = "fingers off the forehead"
        for x, y, face_width, face_height in faces:
            if face_width < 30 or face_height < 30:
                continue
            # BlazeFace's box encloses the upper face; allow some room at
            # the hairline and temples for either hand and camera mirroring.
            forehead = (
                x - limits.forehead_side * face_width, x + (1 + limits.forehead_side) * face_width,
                y - limits.forehead_top * face_height, y + limits.forehead_bottom * face_height,
            )
            tips = points[[8, 12]]
            if (np.all((tips[:, 0] >= forehead[0]) & (tips[:, 0] <= forehead[1]))
                    and np.all((tips[:, 1] >= forehead[2]) & (tips[:, 1] <= forehead[3]))):
                return None
    return problem


@dataclass
class GokuGestureGate:
    """Require a sustained pose and a deliberate release before the next use."""

    armed: bool = True
    hold_started: float | None = None
    last_seen: float | None = None
    release_started: float | None = None
    hold_seconds: float = HOLD_SECONDS

    def __post_init__(self):
        if not math.isfinite(self.hold_seconds) or self.hold_seconds <= 0:
            raise ValueError('Il tempo di mantenimento deve essere positivo e finito.')

    def update(self, pose: bool, now: float) -> bool:
        if not pose:
            if self.release_started is None:
                self.release_started = now
            if now - self.release_started >= 0.35:
                self.armed = True
            if self.last_seen is None or now - self.last_seen > TRACKING_GRACE_SECONDS:
                self.hold_started = None
            return False

        self.release_started = None
        if not self.armed:
            return False
        if self.last_seen is not None and now - self.last_seen > TRACKING_GRACE_SECONDS:
            self.hold_started = None
        if self.hold_started is None:
            self.hold_started = now
        self.last_seen = now
        if now < self.hold_started + self.hold_seconds:
            return False
        self.armed = False
        self.hold_started = None
        return True

    def reset(self) -> None:
        self.armed = True
        self.hold_started = None
        self.last_seen = None
        self.release_started = None


class GokuPoseRecognizer:
    def __init__(self, hand_detector, face_detector, fallback_hand_detector=None):
        self.hand_detector = hand_detector
        self.face_detector = face_detector
        self.fallback_hand_detector = fallback_hand_detector
        self.last_hand_count = 0
        self.last_face_count = 0
        self.last_problem: str | None = None
        self._faces = []
        self._face_seen_ms = -1000
        self._next_retry_ms = 0
        self._pose_ms: int | None = None

    def recognize_pose(self, image, timestamp_ms: int) -> bool:
        keeping = self._pose_ms is not None and timestamp_ms - self._pose_ms <= KEEP_MS
        found = self._find_pose(image, timestamp_ms, KEEP_LIMITS if keeping else START_LIMITS)
        self._pose_ms = timestamp_ms if found else self._pose_ms
        return found

    def _find_pose(self, image, timestamp_ms: int, limits: PoseLimits) -> bool:
        detected = self.face_detector.detect_for_video(image, timestamp_ms).detections
        self.last_face_count = len(detected)
        if detected:
            self._faces = [
                (box.origin_x, box.origin_y, box.width, box.height)
                for detection in detected
                for box in (detection.bounding_box,)
            ]
            self._face_seen_ms = timestamp_ms
        elif timestamp_ms - self._face_seen_ms > FACE_MEMORY_MS:
            self._faces = []
        if not self._faces:
            self.last_hand_count = 0
            self.last_problem = "face not visible"
            return False
        hands = self.hand_detector.detect_for_video(image, timestamp_ms).hand_landmarks
        self.last_hand_count = len(hands)
        self.last_problem = forehead_pose_problem(hands, self._faces, image.width, image.height, limits)
        if self.last_problem is None:
            return True
        if self.fallback_hand_detector is None or timestamp_ms < self._next_retry_ms:
            return False
        x, y, width, height = max(self._faces, key=lambda face: face[2] * face[3])
        left = max(0, round(x - width * 0.55))
        top = max(0, round(y - height * 0.40))
        right = min(image.width, round(x + width * 1.55))
        bottom = min(image.height, round(y + height * 1.60))
        if right - left < 32 or bottom - top < 32:
            return False
        crop = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(image.numpy_view()[top:bottom, left:right]),
        )
        recovered = self.fallback_hand_detector.detect(crop).hand_landmarks
        self.last_hand_count = max(self.last_hand_count, len(recovered))
        self._next_retry_ms = timestamp_ms + (
            HAND_RETRY_MS if self.last_hand_count else IDLE_HAND_RETRY_MS)
        mapped = [
            [SimpleNamespace(
                x=(left + point.x * crop.width) / image.width,
                y=(top + point.y * crop.height) / image.height,
            ) for point in hand]
            for hand in recovered
        ]
        if mapped:
            self.last_problem = forehead_pose_problem(
                mapped, self._faces, image.width, image.height, limits)
        return self.last_problem is None

    def close(self) -> None:
        try:
            self.hand_detector.close()
        finally:
            try:
                if self.fallback_hand_detector is not None:
                    self.fallback_hand_detector.close()
            finally:
                self.face_detector.close()


class GokuTeleport:
    """One sharp cut framed by animated vertical ink and light streaks."""

    def __init__(self, frame: np.ndarray, background: np.ndarray, mask: np.ndarray):
        self.visible = background.copy()
        self.ghost = background.copy()
        self.streaks = []
        self.streak_area = None
        points = cv2.findNonZero((mask > 0.04).astype(np.uint8))
        if points is None:
            return
        x, y, width, height = cv2.boundingRect(points)
        frame_height, frame_width = frame.shape[:2]
        pad_x = max(5, round(width * 0.10))
        pad_y = max(5, round(height * 0.18))
        self.streak_area = (
            max(0, x - pad_x), max(0, y - pad_y),
            min(frame_width, x + width + pad_x),
            min(frame_height, y + height + pad_y),
        )
        # Fixed per teleport: the streaks move, but do not flicker between frames.
        rng = np.random.default_rng(1616)
        count = max(14, min(38, round(width / 12)))
        for index, center in enumerate(np.linspace(x, x + width - 1, count)):
            line_x = int(round(center + rng.uniform(-0.18, 0.18) * width / count))
            start_y = int(round(y + height * rng.uniform(-0.12, 0.67)))
            length = max(9, int(round(height * rng.uniform(0.28, 0.80))))
            if index % 5 == 0:
                start_y = int(round(y - height * rng.uniform(0.08, 0.20)))
                length = int(round(height * rng.uniform(0.85, 1.10)))
            self.streaks.append((line_x, start_y, length, 2 if index % 6 == 0 else 1,
                                 index % 4 == 0))
        area = np.s_[y:y + height, x:x + width]
        self.visible[area] = blend(frame[area], background[area], mask[area])
        outline = cv2.morphologyEx(
            (mask > 0.42).astype(np.uint8), cv2.MORPH_GRADIENT,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        )
        shifted = np.zeros_like(outline)
        shifted[:, 5:] = outline[:, :-5]
        # Saturated additions limited to the outline.
        cv2.add(self.ghost, (78, 67, 42, 0), dst=self.ghost, mask=shifted)
        cv2.add(self.visible, (45, 35, 20, 0), dst=self.visible, mask=outline)

    def render(self, background: np.ndarray, age: float, appearing: bool) -> np.ndarray:
        if age >= TELEPORT_SECONDS:
            return self.visible if appearing else background
        # The subject still changes in a single cut; the comic streaks begin
        # before it and linger briefly over either the ghost or the body.
        base = (self.ghost if age < SNAP_SECONDS else self.visible) if appearing else (
            self.visible if age < SNAP_SECONDS else self.ghost
        )
        if not self.streaks or self.streak_area is None:
            return base
        strength = (0.72 + 0.28 * max(0.0, age) / SNAP_SECONDS) if age < SNAP_SECONDS else (
            max(0.0, (TELEPORT_SECONDS - age) / (TELEPORT_SECONDS - SNAP_SECONDS))
        )
        left, top, right, bottom = self.streak_area
        output = base.copy()
        region = output[top:bottom, left:right]
        ink = region.copy()
        drift = round((age / TELEPORT_SECONDS) * min(18, (bottom - top) * 0.10))
        direction = -1 if appearing else 1
        for line_x, start_y, length, thickness, dark in self.streaks:
            x_pos = line_x - left
            y_pos = start_y - top + direction * drift
            end_y = y_pos + length
            if dark:
                cv2.line(ink, (x_pos, y_pos), (x_pos, end_y),
                         (42, 45, 52), thickness, cv2.LINE_AA)
            else:
                # An ink edge and an off-white center read as a drawn speed line.
                cv2.line(ink, (x_pos + 2, y_pos + 3), (x_pos + 2, end_y - 2),
                         (62, 64, 69), thickness, cv2.LINE_AA)
                cv2.line(ink, (x_pos, y_pos), (x_pos, end_y),
                         (237, 246, 255), thickness, cv2.LINE_AA)
        cv2.addWeighted(ink, strength, region, 1.0 - strength, 0, dst=region)
        return output
