---
kind: code
surface_id: tidak-ada
basis: HEAD
jalur_sentuh:
  - vanish_cam.py
  - particles_effect.py
  - naruto_effect.py
  - goku_effect.py
artifact: /Users/danyarkham/muse/lab/vanishcam-en/REPORT.md
---

K1: Read this brief fully before you act. Work only inside the task scope below.

# Task: make VanishCam vanish animation smooth, kill ghosting and blinking

## Context

English fork of Nicovic17/vanish_webcam at ~/muse/lab/vanishcam-en on this Mac.
Stack pinned: Python 3.10 (.venv310), mediapipe 0.10.21, opencv 4.10, numpy<2.
MediaPipe 1.0.1 crashes on macOS Metal graph creation, do not upgrade it.
All BaseOptions force CPU delegate, keep that.

User verdict after live test: app no longer crashes, but the vanish animation
still ghosts and blinks, not smooth at all. A first host-side patch already
landed: mask EMA smoothing 0.55 new / 0.45 previous in the main loop,
person_mask blur sigma 3.0 and threshold (x-0.08)/0.75, dissolve survival band
widened to +-0.09, glow strength 0.8 to 0.45. User still sees ghosting.
Your job is the real fix, not another knob tweak without evidence.

## Investigate first, with measurements

1. Frame pacing: main loop uses cv2.waitKey(1), no FPS cap unless virtual
   camera sleeps. Measure actual loop FPS and frame-time variance headless
   with synthetic frames. Uneven pacing reads as blinking.
2. Mask cadence vs display: normal mode refreshes mask at 20 Hz while
   display runs uncapped, EMA on top can lag and ghost behind motion.
   Quantify mask age at display time.
3. Background capture: median of last 18 samples in final 0.55 s of 4 s
   calibration. If user still moving, ghost bakes in. Consider longer sample
   window, per-pixel temporal median over more frames, or stability check.
4. Dissolve rendering: apply_dissolve field, survival band, sparkle edge,
   alpha composite against background. Check for alpha flicker where mask
   hovers mid-range, and for double-image from EMA mask trailing the body.
5. Other modes share the loop: particles captures mask once, naruto renders
   substitution, goku teleport. Check each for the same pacing/ghost causes.

## Required outcome

- Animation visually smooth at steady frame rate, no ghost trail, no blink,
  in normal mode first, other modes not regressed.
- Keep gesture triggers, calibration flow, keys, English UI strings.
- No new dependencies. No mediapipe upgrade. No commit, no deploy.
- Headless proof: a small benchmark script or inline measurements in
  REPORT.md showing frame-time mean/p95 before and after, mask age, and
  a synthetic moving-silhouette test quantifying ghost pixels (alpha where
  silhouette already left) before and after. Numbers, not adjectives.
- If a cause needs the real camera to confirm, say so plainly in REPORT.md
  and state exactly what the user should look for.

## Deliverable

Code changes in the working tree plus REPORT.md at the artifact path:
root causes found with evidence, changes made per file, measurements
before/after, remaining risks, how to run: ./START.command

K21: Before finishing, re-read this brief and verify every required outcome
is either done with evidence in REPORT.md or explicitly listed as not done.
