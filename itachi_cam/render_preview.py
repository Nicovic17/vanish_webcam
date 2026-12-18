"""Render the effect offline (no webcam) to an MP4 and a contact sheet.

    python render_preview.py                      # synthetic person
    python render_preview.py --image me.jpg       # your photo (person auto-segmented)
    python render_preview.py --appear             # reverse (crows gather)
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import cv2
import numpy as np

try:
    from .effect import QUALITY, TOTAL, APPEAR_SPEED, ItachiEffect
except ImportError:
    from effect import QUALITY, TOTAL, APPEAR_SPEED, ItachiEffect
try:
    from .renderer import Renderer
except ImportError:
    from renderer import Renderer

HERE = Path(__file__).resolve().parent


def synthetic_scene(w: int, h: int):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    room = np.zeros((h, w, 3), np.float32)
    wall = np.array([0.62, 0.68, 0.72])  # BGR, warm beige wall
    room[:] = wall * (0.75 + 0.35 * (1 - yy / h))[..., None]
    lamp = np.exp(-(((xx - w * 0.8) / (w * 0.25)) ** 2 + ((yy - h * 0.2) / (h * 0.4)) ** 2))
    room += lamp[..., None] * np.array([0.10, 0.18, 0.25])
    cv2.rectangle(room, (int(w * 0.06), int(h * 0.18)), (int(w * 0.24), int(h * 1.0)), (0.32, 0.40, 0.48), -1)
    cv2.rectangle(room, (int(w * 0.70), int(h * 0.52)), (int(w * 0.98), int(h * 0.56)), (0.25, 0.30, 0.36), -1)
    for i, c in enumerate([(0.2, 0.3, 0.7), (0.6, 0.4, 0.2), (0.3, 0.6, 0.3)]):
        x = int(w * (0.73 + 0.06 * i))
        cv2.rectangle(room, (x, int(h * 0.40)), (x + int(w * 0.04), int(h * 0.52)), c, -1)
    room = np.clip(room * 255, 0, 255).astype(np.uint8)
    room = cv2.GaussianBlur(room, (0, 0), 1.0)

    person = room.copy()
    mask = np.zeros((h, w), np.uint8)
    cx = w // 2
    # torso + shoulders (dark akatsuki-ish coat)
    pts = np.array([[cx - 0.24 * w, h], [cx - 0.22 * w, 0.72 * h], [cx - 0.16 * w, 0.58 * h],
                    [cx - 0.05 * w, 0.53 * h], [cx + 0.05 * w, 0.53 * h], [cx + 0.16 * w, 0.58 * h],
                    [cx + 0.22 * w, 0.72 * h], [cx + 0.24 * w, h]], np.int32)
    cv2.fillPoly(mask, [pts], 255)
    cv2.fillPoly(person, [pts], (58, 52, 48))
    # neck
    cv2.rectangle(mask, (cx - int(0.035 * w), int(0.44 * h)), (cx + int(0.035 * w), int(0.56 * h)), 255, -1)
    cv2.rectangle(person, (cx - int(0.035 * w), int(0.44 * h)), (cx + int(0.035 * w), int(0.56 * h)), (120, 150, 200), -1)
    # head
    head_c = (cx, int(0.33 * h))
    axes = (int(0.075 * w), int(0.16 * h))
    cv2.ellipse(mask, head_c, axes, 0, 0, 360, 255, -1)
    cv2.ellipse(person, head_c, axes, 0, 0, 360, (140, 170, 215), -1)
    cv2.ellipse(person, (cx, int(0.24 * h)), (int(0.082 * w), int(0.10 * h)), 0, 180, 360, (25, 22, 22), -1)
    cv2.ellipse(mask, (cx, int(0.24 * h)), (int(0.082 * w), int(0.10 * h)), 0, 180, 360, 255, -1)
    # shirt collar / red clouds hint
    cv2.ellipse(person, (cx - int(0.13 * w), int(0.80 * h)), (40, 22), 0, 0, 360, (40, 30, 170), -1)
    cv2.ellipse(person, (cx + int(0.12 * w), int(0.68 * h)), (36, 20), 0, 0, 360, (40, 30, 170), -1)
    eyes = []
    for sx in (-1, 1):
        ec = (cx + sx * int(0.033 * w), int(0.33 * h))
        cv2.ellipse(person, ec, (int(0.019 * w), int(0.012 * h)), 0, 0, 360, (225, 228, 235), -1)
        cv2.circle(person, ec, int(0.011 * h), (40, 50, 70), -1)
        cv2.circle(person, ec, int(0.005 * h), (10, 10, 10), -1)
        eyes.append(dict(iris=(float(ec[0]), float(ec[1])), radius=0.011 * h, center=(float(ec[0]), float(ec[1])),
                         half_width=0.019 * w, angle=0.0, upper=0.012 * h, lower=0.012 * h))
    person = cv2.GaussianBlur(person, (0, 0), 0.8)
    maskf = cv2.GaussianBlur(mask.astype(np.float32) / 255, (0, 0), 1.5)
    return person, room, maskf, eyes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=float, default=30)
    ap.add_argument("--quality", default="high", choices=QUALITY)
    ap.add_argument("--appear", action="store_true")
    ap.add_argument("--flash", action="store_true", help="Enable the optional red Tsukuyomi strobe")
    ap.add_argument("--out", default=str(HERE / "preview"))
    ap.add_argument("--sheet-times", default="0.2,0.62,0.95,1.15,1.35,1.6,1.9,2.4,3.2,4.2")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    w, h = args.width, args.height
    frame, plate, mask, eyes = synthetic_scene(w, h)
    q = QUALITY[args.quality]
    r = Renderer(w, h, q.supersample, q.msaa, q.motion_samples)
    r.upload_plate(plate)
    fx = ItachiEffect(r, frame, mask, q, face_center=eyes[0]["center"] and
                      ((eyes[0]["center"][0] + eyes[1]["center"][0]) / 2, eyes[0]["center"][1]), seed=args.seed)
    dil = cv2.GaussianBlur(cv2.dilate((mask > 0.3).astype(np.uint8), np.ones((31, 31), np.uint8)).astype(np.float32), (0, 0), 6)
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    direction = -1.0 if args.appear else 1.0
    duration = TOTAL / (APPEAR_SPEED if args.appear else 1.0)
    writer = cv2.VideoWriter(str(out / ("appear.mp4" if args.appear else "disappear.mp4")),
                             cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
    n_frames = int(duration * args.fps) + int(args.fps * 0.5)
    pre = int(args.fps * 0.5)
    timings = []
    for i in range(-pre, n_frames):
        age = max(0.0, i / args.fps)
        tau = TOTAL - age * APPEAR_SPEED if args.appear else age
        t0 = time.perf_counter()
        if i < 0:
            img = frame if not args.appear else plate
        else:
            img = fx.render(tau, direction, frame, mask, dil, eyes, True, args.flash, age, args.fps)
        timings.append(time.perf_counter() - t0)
        writer.write(img)
    writer.release()
    tiles = []
    for t in [float(v) for v in args.sheet_times.split(",")]:
        img = fx.render(t, direction, frame, mask, dil, eyes, True, args.flash, t, args.fps)
        img = img.copy()
        cv2.putText(img, f"t={t:.2f}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 255), 3)
        cv2.imwrite(str(out / f"frame_{t:.2f}.png"), img)
        tiles.append(cv2.resize(img, (w // 2, h // 2)))
    while len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]
    cv2.imwrite(str(out / "sheet.png"), np.vstack(rows))
    timings = np.array(timings[pre + 1:]) * 1000
    print(f"render ms: mean {timings.mean():.1f}  p95 {np.percentile(timings, 95):.1f}  max {timings.max():.1f}")
    print(f"crows {len(fx.crow['t0'])}  feathers {len(fx.feather['t0'])}  depth {fx.depth:.2f} m")


if __name__ == "__main__":
    main()
