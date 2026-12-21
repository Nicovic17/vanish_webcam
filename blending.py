"""Fast per-pixel alpha blending shared by every effect.

``cv2.blendLinear`` does in ~0.3 ms what the float32 NumPy expression
``fg * a + bg * (1 - a)`` does in ~10 ms on a 1280x720 frame (M1), and the
results differ by at most one level because OpenCV rounds instead of
truncating.
"""

from __future__ import annotations

import cv2
import numpy as np


def blend(foreground: np.ndarray, background: np.ndarray, alpha) -> np.ndarray:
    """Return ``foreground * alpha + background * (1 - alpha)`` as uint8.

    ``alpha`` is a 2D (or HxWx1) float map in [0, 1], or a scalar.
    """
    foreground = np.ascontiguousarray(foreground)
    background = np.ascontiguousarray(background)
    if np.isscalar(alpha):
        weight = float(np.clip(alpha, 0.0, 1.0))
        return cv2.addWeighted(foreground, weight, background, 1.0 - weight, 0.0)
    alpha = np.asarray(alpha, dtype=np.float32)
    if alpha.ndim == 3:
        alpha = alpha[:, :, 0]
    alpha = np.ascontiguousarray(np.clip(alpha, 0.0, 1.0))
    return cv2.blendLinear(foreground, background, alpha, 1.0 - alpha)
