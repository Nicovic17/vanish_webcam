"""Extra headless measurements: dissolve translucency, per-mode render cost, calibration cost.

    python bench/bench_extras.py [--code-dir DIR]
"""
import argparse, sys, time
from pathlib import Path
import numpy as np, cv2

parser = argparse.ArgumentParser()
parser.add_argument("--code-dir", default=str(Path(__file__).resolve().parent.parent))
options = parser.parse_args()
sys.path.insert(0, options.code_dir)
import vanish_cam as vc
from particles_effect import ParticleEffect, PARTICLE_SECONDS
from naruto_effect import render_substitution, load_log, EFFECT_SECONDS
from goku_effect import GokuTeleport, TELEPORT_SECONDS

H, W = 540, 960
rng = np.random.default_rng(3)
frame = (rng.random((H, W, 3)) * 255).astype(np.uint8)
bg = (rng.random((H, W, 3)) * 255).astype(np.uint8)
mask = np.zeros((H, W), np.float32)
cv2.ellipse(mask, (480, 300), (130, 230), 0, 0, 360, 1.0, -1)
mask = cv2.GaussianBlur(mask, (0, 0), 3)


def stats(xs):
    xs = np.array(xs)
    return f"mean {xs.mean():6.2f}  p95 {np.percentile(xs, 95):6.2f}  max {xs.max():6.2f} ms"

# 1) translucency of the dissolve front (share of body pixels with 0.15 < alpha < 0.85)
field, _ = vc.make_dissolve_fields(H, W)
white, black = np.full((H, W, 3), 255, np.uint8), np.zeros((H, W, 3), np.uint8)
print("dissolve translucency (share of full-frame pixels with 0.15<alpha<0.85):")
for p in (0.2, 0.35, 0.5, 0.65, 0.8):
    out = vc.apply_dissolve(white, black, np.ones((H, W), np.float32), p, field, np.zeros((H, W), np.float32))
    alpha = out[:, :, 0] / 255.0
    print(f"  progress {p:.2f}: {((alpha > 0.15) & (alpha < 0.85)).mean() * 100:5.1f} %")

# 2) render cost per mode (pure render; no camera, no imshow)
print("render cost per frame (offline, 960x540):")
times = []
for _ in range(40):
    t = time.perf_counter()
    vc.apply_dissolve(frame, bg, mask, 0.5, field, np.zeros((H, W), np.float32))
    times.append((time.perf_counter() - t) * 1000)
print("  normal   apply_dissolve        ", stats(times[5:]))
effect = ParticleEffect(frame, mask, seed=1)
times = []
for age in np.linspace(0.05, PARTICLE_SECONDS - 0.05, 60):
    t = time.perf_counter(); effect.render(bg, float(age)); times.append((time.perf_counter() - t) * 1000)
print("  particles ParticleEffect.render", stats(times))
sprite = load_log()
anchor = (480, 300, 300)
times = []
for age in np.linspace(0.04, EFFECT_SECONDS - 0.04, 60):
    t = time.perf_counter(); render_substitution(frame, bg, mask, sprite, anchor, float(age), {}); times.append((time.perf_counter() - t) * 1000)
print("  naruto   render_substitution   ", stats(times))
tele = GokuTeleport(frame, bg, mask)
times = []
for age in np.linspace(0.02, TELEPORT_SECONDS - 0.02, 60):
    t = time.perf_counter(); tele.render(bg, float(age), False); times.append((time.perf_counter() - t) * 1000)
print("  goku     GokuTeleport.render   ", stats(times))

# 3) calibration cost
print("calibration cost:")
if hasattr(vc, "BackgroundCapture"):
    cap = vc.BackgroundCapture()
    times = []
    for i in range(36):
        t = time.perf_counter(); cap.add(i / 30, frame); times.append((time.perf_counter() - t) * 1000)
    print("  per-frame add (last 1.2 s)    ", stats(times))
    t = time.perf_counter(); cap.build(); print(f"  build median of {len(cap.items)} frames        {(time.perf_counter() - t) * 1000:6.1f} ms (one-time)")
else:
    stack = np.stack([frame] * 18, axis=0)
    t = time.perf_counter(); np.median(stack, axis=0); print(f"  median of 18 frames            {(time.perf_counter() - t) * 1000:6.1f} ms (one-time)")
