---
kind: code
surface_id: tidak-ada
basis: HEAD
jalur_sentuh:
  - itachi_cam
  - vanish_cam.py
artifact: /Users/danyarkham/muse/lab/vanishcam-en/REPORT-ITACHI.md
---

K1: Read this brief fully before you act. Work only inside the task scope below.

# Task: fix Itachi crow mode live on macOS, prove it with recorded frames

## Context

English fork at ~/muse/lab/vanishcam-en, Python 3.10 (.venv310 symlink),
mediapipe 0.10.21 CPU delegate everywhere. Normal mode works live, user
confirmed 18 Dec 2026 19:21 WIB: calibrating 19:20:09, ready 19:20:15,
vanishing Victory 0.96 at 19:20:25 in state.log.

Itachi mode is broken live, user verdict repeatedly: crow effect does not
appear, or appears with blinking/ghosting. Direct launch used:
.venv310/bin/python vanish_cam.py --mode itachi --camera 0 --gesture-debug
Log itachi.log shows models load, GL Apple M4, then no "[Itachi] Background
ready" line and no [Debug] hands lines. Calibration may never complete, or
stdout is buffered through tee, or the loop stalls before ready. A host-side
mask damping patch already landed in itachi_cam/tracking.py Segmenter
(0.6/0.4 temporal EMA, smoothstep curve, blur 1.2). User still says not
working. Do not assume that patch helped.

Upstream issue Nicovic17/vanish_webcam#15 confirms macOS path: AVFoundation
capture, CPU delegate. Both already in use.

## Required outcome

1. Diagnose from code and logs why Itachi never reaches ready or never
   triggers live. Check calibration flow in itachi_cam/main.py, FrameGrabber
   stall/black detection, camera open modes in itachi_cam/camera.py,
   HandSeal gate thresholds in itachi_cam/tracking.py, stdout buffering.
2. Fix so: calibration completes in about 4 s, READY status shows, hands
   together at chest triggers crow disappearance, animation smooth with no
   blink/ghost at silhouette edge, reappear works.
3. Visual proof, not only numbers: render recorded frames or a clip from the
   actual Itachi effect pipeline (crow renderer + mask path) before/after,
   saved as proof-itachi.gif and proof-itachi-sheet.png in the workdir.
   Synthetic silhouette is acceptable for the renderer proof; state plainly
   what still needs the real camera.
4. Add phase logging to state.log for Itachi like normal mode has, so the
   host can verify calibrating/ready/disappearing transitions remotely.
5. No mediapipe upgrade, no new dependencies, no commit, no deploy.
   Keep English UI. Do not regress normal mode.

## Deliverable

Code changes in working tree, proof files, REPORT-ITACHI.md at artifact path:
root cause with evidence, changes per file, proof description, exact launch
command, what user should see step by step, remaining risks.

K21: Before finishing, re-read this brief and verify every required outcome
is done with evidence or explicitly listed as not done.
