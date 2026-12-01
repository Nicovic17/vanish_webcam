# VanishCam: Naruto and Goku webcam effects

Two webcam disappearance effects, Naruto and Goku, run from source. This is a local copy of [Nicovic17/vanish_webcam](https://github.com/Nicovic17/vanish_webcam).

## ☕ Buy me a coffee

If you like this project and want to support it, you can buy me a coffee through [PayPal](https://paypal.me/nicovic17) or [Revolut](https://revolut.me/nicoauriemma).

## Privacy

Video is processed on your computer. It is neither recorded nor sent to a server. The preview window and virtual camera show only the video and effects, without overlaid menus, instructions, or text.

## Running

### macOS

```bash
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python vanish_cam.py
```

### Windows

Double-click `START_LOCAL.bat`. The launcher runs `local_app\vanish_cam.py` from the parent folder, so the project folder must be named `local_app`. It creates its own virtual environment and installs the requirements on first run.

### Using the app

1. In the start menu, choose **Naruto** or **Goku** with the mouse or keys `1` and `2`.
2. Choose your webcam in the preview, then confirm with the button or `Enter`.
   Goku then asks how long to hold the gesture to disappear or reappear: press `Enter` for the default 1 second, or type a positive decimal such as `0.5` or `0.1` (`0,5` also works). Cancel stops the launch.
3. Step out of the camera frame for 4 seconds while the empty background is captured.

To skip the menu, pass the mode:

```bash
.venv/bin/python vanish_cam.py --mode naruto
.venv/bin/python vanish_cam.py --mode goku
```

## The effects

**Naruto:** Bring your palms together in front of the webcam, with your fingers side by side rather than interlaced. Keep both hands visible. As soon as the gesture is recognized, you vanish in a cloud of smoke and a wooden log appears, falls, and remains visible until you press `R`. `assets/vanish.MP3` plays through your speakers when the disappearance starts, including when triggered with `V`. You can trigger it again after pressing `R`.

**Goku:** Hold your index and middle fingers straight and together against your forehead for the selected time (default 1 second). Animated vertical comic-style lines run across your silhouette just before you teleport away and linger briefly afterward. To reappear, lower your hand, then repeat the gesture for the same time. If you break the pose, the countdown starts over. `assets/teleport.MP3` plays on both disappearance and reappearance. The terminal shows the countdown for each gesture. The `V` and `R` keys are ignored in this mode: the gesture is the only way to disappear and reappear.

## Controls

- `SPACE`: capture a new background.
- `R` (Naruto): make the person reappear.
- `V` (Naruto): vanish without the gesture.
- `F`: toggle fullscreen.
- `Q` or `ESC`: quit and release the cameras.

You can change the camera, resolution, and maximum virtual-output FPS:

```bash
.venv/bin/python vanish_cam.py --camera 1 --width 1280 --height 720 --fps 30
```

Other flags: `--fullscreen` starts in fullscreen, `--no-mirror` disables the mirrored preview.

To troubleshoot gesture recognition without adding text to the video, pass `--gesture-debug`. Diagnostic information appears only in the terminal.

## Virtual camera and OBS

If [OBS Studio](https://obsproject.com/) is installed, the app automatically tries to open **OBS Virtual Camera**; the terminal shows the device name. Select **OBS Virtual Camera** in the app that will receive the video (for example Google Meet). OBS's virtual camera must be stopped while this app is producing its output.

- `--virtual-camera` requires a virtual camera (the app fails if none opens); `--no-virtual-camera` turns it off. On Windows, `START_VIRTUAL.bat` passes `--virtual-camera`.
- On macOS, install the OBS Virtual Camera once: start it in OBS, approve the system extension when macOS asks, then stop it.
- To use the effect in an OBS scene instead, run `START_OBS.bat` on Windows or `.venv/bin/python vanish_cam.py --no-virtual-camera` on macOS (no virtual camera), add a **Window Capture** source, select **Webcam - Preview**, and start the virtual camera from OBS.
- `--virtual-backend {obs,unitycapture,v4l2loopback}` picks another backend, and `--virtual-device` names the device. For example, with [Unity Capture](https://github.com/schellingb/UnityCapture):

```bat
START_VIRTUAL.bat --virtual-backend unitycapture
```

OBS has only one virtual camera. Do not use it as both an OBS input and output at the same time. See the [pyvirtualcam documentation](https://github.com/letmaik/pyvirtualcam#supported-virtual-cameras).

## Visual assets

The [wooden log](assets/substitution_log.png) is an original illustration generated with ImageGen using a supplied image as a visual reference. Smoke is drawn in real time by `naruto_effect.py` so it follows the person's position and scales with the video.

Goku mode uses the [MediaPipe BlazeFace short-range model](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/tasks/web/vision/README.md) to estimate the forehead position and `hand_landmarker.task` to track the fingers; Naruto also uses `hand_landmarker.task`. The teleport's visual trace is drawn in code, without anime frames.
