# VanishCam (English fork)

Webcam disappearance effects: Normal Vanish, Naruto, Particles, Goku, Itachi.
Fork of Nicovic17/vanish_webcam, translated to English and fixed for macOS.

## Run (macOS Apple Silicon)

Double-click `START.command`, or in Terminal:

    ./START.command
    ./START.command --mode naruto

First run creates `.venv310` (Python 3.10) and installs pinned dependencies.
macOS may ask camera permission for Terminal: allow it in
System Settings > Privacy & Security > Camera.

## How to use

1. Pick an effect (click or number keys).
2. Pick your webcam, click the green USE THIS WEBCAM button (or Enter).
3. Step out of frame for 4 seconds while it captures the empty background.
4. Step back in and trigger: V sign (Normal/Particles), hands together
   (Naruto), two fingers to forehead (Goku), hands to chest (Itachi).
5. Keys: SPACE recapture background, F fullscreen, Q quit.

## macOS crash fix

MediaPipe 1.0.1 on macOS aborts when creating hand/gesture/face graphs:
`graph_service.h Check failed: service_ Service is unavailable` (Metal),
even with CPU delegate. Working stack is pinned in `requirements-macos.txt`:
Python 3.10, mediapipe 0.10.21, opencv 4.10, numpy<2. All BaseOptions also
force CPU delegate.
