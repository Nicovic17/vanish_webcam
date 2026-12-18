# VanishCam, English fork for Apple Silicon

![Platform](https://img.shields.io/badge/platform-macOS%20Apple%20Silicon-black)
![Python](https://img.shields.io/badge/python-3.10-blue)
![MediaPipe](https://img.shields.io/badge/mediapipe-0.10.21-orange)
![License](https://img.shields.io/badge/license-see%20upstream-lightgrey)

Make a hand sign, dissolve into a flock of crows, teleport, or vanish like a ninja. VanishCam reads your webcam, captures the empty room behind you, then composites you out of existence in real time.

This is an English fork of [Nicovic17/vanish_webcam](https://github.com/Nicovic17/vanish_webcam), rebuilt so it actually runs on Apple Silicon Macs. Upstream is Italian and Windows-first; on an M-series Mac it crashed on webcam confirm, blinked and ghosted in Normal mode, and the Itachi crow mode never reached READY. All three are fixed here and verified live on an M4 Mac mini. The fixes are offered upstream in [PR #17](https://github.com/Nicovic17/vanish_webcam/pull/17), related to [issue #15](https://github.com/Nicovic17/vanish_webcam/issues/15).

## Effects

| Mode | Trigger | What happens |
|---|---|---|
| Normal | V sign | You dissolve away, sparkle front, room stays |
| Particles | V sign | You burst into particles |
| Naruto | Hands joined | Substitution log, smoke, gone |
| Goku | Two fingers to forehead | Instant transmission teleport |
| Itachi | Hands together at chest | You scatter into a flock of 3D crows |

## Quick start, macOS

```bash
git clone https://github.com/hematenergi/vanish_webcam.git
cd vanish_webcam
./START.command
```

`START.command` creates a pinned Python 3.10 venv on first run (mediapipe 0.10.21, opencv-contrib 4.10, numpy under 2), then opens the effect picker. Pick an effect, pick your webcam, click **USE THIS WEBCAM**, step out of frame for 4 seconds while the background is captured, step back in, and make the trigger sign.

Skip the menu and launch a mode directly:

```bash
.venv310/bin/python -u vanish_cam.py --mode itachi --camera 0
.venv310/bin/python -u vanish_cam.py --mode normal --camera 0
```

## Keys

| Key | Action |
|---|---|
| `SPACE` | Reset background, recalibrate |
| `V` | Vanish now, no gesture needed |
| `R` | Reappear |
| `F` | Fullscreen |
| `Q` | Quit |

The same hints stay on screen while the app runs, with live mode, fps, phase, and gesture score in Normal mode.

## Use it in Google Meet, Zoom, Teams

VanishCam sends its output to a virtual camera. On macOS that means OBS Virtual Camera:

1. Install [OBS](https://obsproject.com) and approve its camera extension in System Settings when macOS asks.
2. Start VanishCam with the OBS backend:

```bash
.venv310/bin/python -u vanish_cam.py --mode itachi --camera 0 --virtual-camera --virtual-backend obs
```

3. In Meet, Zoom, or Teams, choose **OBS Virtual Camera** as your camera.

Use a physical webcam as VanishCam input. Never feed OBS Virtual Camera back into VanishCam, that is a feedback loop. Photo Booth generally only lists physical cameras, so record locally instead of expecting the virtual camera there.

## What was broken on Apple Silicon, and the fix

**Crash on webcam confirm.** mediapipe 1.0.1 aborts in `graph_service.h`, Metal service unavailable, when creating hand, gesture, and face graphs, even with CPU delegate on the segmenter. Fix: pin mediapipe 0.10.21, opencv-contrib 4.10, numpy under 2, force CPU delegate on every `BaseOptions`. Every mode creates its tasks cleanly.

**Normal mode blink and ghost.** The person mask refreshed at 20 Hz against 30 fps frames, so alternate frames composited a stale mask that bit chunks out of the moving body. Fix: segment every frame, the model costs about 2 ms, temporal smoothing only where the picture is static, smoothstep mask curve, exposure match plus a 0.35 s crossfade at the trigger so the room does not pop, and background capture that samples the last 1.2 s using only frames after the last movement, so a person still leaving frame is not baked into the plate. Measured headless: mask age 16.5 ms to 0, blink pixels 8,144 to 1,556 per frame in fast motion, visible ghost 122 to 4 px.

**Itachi crow mode never worked.** Stale frames and a stuck failed flag in the frame grabber, black-frame detection too coarse, chest-seal geometry so strict every log sample was `seal=False`, a built-in red strobe, shader double-mix ghosting the silhouette, GL context not rebound after MediaPipe, and stdout buffering hiding the READY line. All fixed, with phase logging to `state.log` so calibrating, ready, disappearing, vanished, and appearing are visible from outside the window. Silhouette ghost error 9.41 to 0.20, strobe peak 112 to 6.4 in the render proof.

Full reports and proof sheets live in the repo: `REPORT.md`, `REPORT-ITACHI.md`, `proof-itachi-sheet.png`.

## Troubleshooting

- **Effect never triggers.** Watch the status line. It must say READY first. If calibration stalls, step fully out of frame, keep the background still, or press `SPACE` to recalibrate. `V` triggers vanish manually and isolates gesture problems from renderer problems.
- **Ghost outline after vanishing.** Your background plate caught you in it. Press `SPACE`, step out for the full 4 seconds, step back in.
- **Blink at the body edge.** More light helps the segmenter. Low light can drop the camera to 15 fps by itself, no code fixes that.
- **Black image.** Close Zoom, Teams, and OBS previews holding the camera, check macOS camera privacy permission for Terminal.

## Credits

Original project, effects, and models: [Nicovic17/vanish_webcam](https://github.com/Nicovic17/vanish_webcam). This fork adds the English UI, the Apple Silicon fixes above, on-screen key hints, and phase logging. If upstream merges the fixes, use upstream.
