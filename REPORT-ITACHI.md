# Itachi crow mode — macOS fix and visual evidence

18 Dec 2026 · `vanishcam-en` · Python 3.10.22 / MediaPipe 0.10.21 / OpenCV 4.10.0 / ModernGL 5.13.0

**Status — code fixed and verified through a synthetic live loop and actual crow rendering. The physical Mac camera pass is still pending.** The session running this task has no macOS camera authorization and no native OpenGL window-system connection. The original normal-mode work in `vanish_cam.py` has been preserved.

## 1. Diagnosis

The available `itachi.log` was updated at 19:22:42 WIB, after the incomplete output described in the brief. These lines capture the relevant sequence.

```text
[Webcam] 0 via AVFoundation: ok 1280x720.
[Itachi] GPU: Apple M4  quality high
[Debug] calibrating 29.4 fps
[Itachi] Background ready. Step back in and join your hands at your chest to vanish.
[Debug] hands=2 seal=False
[Itachi] Karasu Bunshin!
[Itachi] The crows gather...
```

That run reached READY and entered both animation phases. Its periodic hand reports are all `seal=False`. The old logging combined keyboard and seal activation, leaving chest-seal success and actual crow visibility unverified. The 19:21:31 MediaPipe startup lines show the Apple M4 GL context and XNNPACK CPU delegate. The missing READY line in the earlier partial log is consistent with the non-interactive Python stdout buffer. `launch-itachi.command` pipes through `tee` without `-u`, and `camera.setup_log()` only enables a flushing tee for frozen EXEs.

| Area | Defect or observation | Evidence and confidence |
|---|---|---|
| Camera / calibration | The frame reader returned the previous frame when its wait timed out. It also retained `failed=True` after a successful read. A missing signal could stall or contaminate calibration. Mac had two opening strategies, while retry logic assumed three, and the first black capture stayed open during fallback. The `<16` brightest-pixel test also classified textured low-light frames as black. | Demonstrable code defects. The available host log shows an instance of successful capture. These defects could explain intermittent calibration failure, and the precise cause of the earlier run remains uncertain. |
| Chest seal | Old detector required both hands in one VIDEO or fixed crop result, retried at 170 ms, and rejected palm separation greater than 1.45 palm sizes. Contact tolerance was 0.48 palm sizes. Overlapping hands and different framing can fail these gates. | The recorded host debug samples had zero, one, and two hands but no positive seal. Geometry and alternate-view regression tests now exercise the failure cases. Physical detector accuracy is still unmeasured. |
| Blinking | The original live animation enables two crimson strobe pulses at 0.60–0.66 s and 0.72–0.755 s. Hard rim and shake zoom thresholds could also pop between frames. | Reproduced in the left column at 1.13 s of the proof sequence. |
| Ghost silhouette | The old shader first mixed live video with the calibrated background using the dilated mask, then mixed live body back using `m * keep`. At the soft edge, the plate could leak through before any release. A stale exposure also left a visible person-shaped patch after vanishing. Unconditional temporal EMA could trail a moving silhouette. | Reproduced using the same moving silhouette and exposure change before and after. Visual proof and measured differences below. |
| Missing/blank crow render | Renderer context was created before MediaPipe and the preview, then used without making it current again. A different current GL context is a plausible macOS failure because MediaPipe creates GL contexts even with CPU inference. | Native wrong-context failure could not be reproduced in the sandbox. The installed Darwin glcontext binary's context manager calls `CGLGetCurrentContext` and `CGLSetCurrentContext` on enter and restores the previous context on exit. The renderer is now explicitly bound for every live GL operation, with errors checked at readback. |

## 2. Working-tree changes

| File | Change |
|---|---|
| `itachi_cam/camera.py` | Detect flat near-black signals while allowing textured dark scenes. Try AVFoundation at the requested format, then native default format on macOS. Release a black capture before opening another mode and reject invalid/empty frames. |
| `itachi_cam/main.py` | Line-buffer stdout and print initialization milestones. Read only new frame serials, recover after a good frame, bound reopen attempts using the available modes, and keep the prior display when input is lost. Recalibration uses a bounded median of fresh nonblack frames and requires at least three samples. Show READY on the completion frame. Log each phase and trigger source to `state.log`, reset the gesture gate when effect construction fails, reuse fresh masks, pause animation during loss, and explicitly bind the renderer context. Report the number of generated crows. Disable the intentional strobe by default. |
| `itachi_cam/tracking.py` | Motion-adaptive mask EMA (fresh confidence where the image moves, damped confidence when still), retaining the three-frame conservative removal mask. Reset history on recalibration. Broaden the chest and contact geometry while still requiring two hand detections. Retry a person-relative torso crop and alternating sideways views, and combine distinct opposite-handed detections from the same frame when necessary. Rearm only after 0.45 s of release. |
| `itachi_cam/shaders.py` and `renderer.py` | Use the undisturbed live feed until the release front arrives, then mix the clean plate once using the conservative removal mask. Match per-channel plate exposure to room pixels away from the silhouette. Smooth the ink rim and shake zoom, widen release feathering to 0.12 s and fade grain with the effect grade. Validate GL readback errors. |
| `itachi_cam/render_preview.py` and `test_live.py` | Offline preview now defaults to the same flash-free rendering (`--flash` is opt-in). Added nine regression tests for stall recovery, dark vs black input, retry ownership, seal geometry/rotation/multi-view merging, gate release, moving-mask tracking, and the complete live phase loop. |

The change uses the existing dependencies and MediaPipe version. All edits are local working-tree changes. The existing uncommitted normal-mode changes in `vanish_cam.py` were preserved. UI status and error messages remain in English.

## 3. Recorded renderer proof

The two requested files are in this working directory.

- [proof-itachi.gif](proof-itachi.gif) — 161 before/after frame pairs, 15 fps simulated input, approximately 10.7 seconds, 1006 × 396. Left is the pre-task code including the existing 0.6/0.4 host mask damping patch. Right is the fixed code with the live default (flash disabled).
- [proof-itachi-sheet.png](proof-itachi-sheet.png) — nine time-matched rows, 1006 × 2831. It includes the original flash, ink and crow release, flying crows, the invisible room with a magnified former-silhouette crop, the reverse gathering and the restored live frame.

Both were rendered from `itachi_cam.render_preview.synthetic_scene`, `Segmenter.__call__`, `ItachiEffect` and the actual `Renderer` meshes/instancing, release map, motion-blur accumulation and compositor shader. Inputs were deterministic 480 × 270 synthetic BGR frames at medium quality, moving the silhouette horizontally by ±13 pixels, with a 6% step in exposure, low-resolution seeded uncertainty and an intermittent low-confidence border. The MediaPipe confidence-mask output was simulated, and the real mask postprocessing was run on each frame. Crow seed was 7 for both sides. The forward timeline ran for five seconds, followed by the invisible hold, reverse timeline and normal live frame.

CGL was unavailable in this sandbox (`cannot choose pixel format`, `invalid CoreGraphics connection`). I used the existing ANGLE/SwiftShader software EGL implementation in Obsidian's installed Electron framework for the proof. This used the repository's renderer with a temporary test-only GLES adapter. It used GLSL ES 310 headers plus precision declarations, equivalent `glClearDepthf`, framebuffer resolve and RGBA readback (RGB extracted). The crow geometry, animation, masks, shader math and compositor were the real code. The adapter ran outside the application using the installed software renderer. Every recorded render completed without a GL error. The physical webcam and Apple M4 rendering FPS still require host verification.

The following measurements use the unquantized rendered frames and 8-bit color values per channel (lower is better).

| Same synthetic input | Before | After |
|---|---:|---:|
| First rendered trigger frame, silhouette-edge error versus live input | 7.06 | 0.00 |
| Invisible hold, soft silhouette-edge error versus exposure-matched empty room | 9.41 | 0.20 |
| Invisible hold, body-core error versus empty room | 8.54 | 0.18 |
| Invisible hold, outside-person error versus empty room | 1.91 | 0.21 |
| Peak consecutive-frame change outside the person during the original strobe window | 112.14 | 6.44 |

Edge pixels have synthetic true alpha 0.05–0.95. The core has alpha >0.90. The invisible comparison covers time 5.50–6.20 s. The strobe comparison uses the maximum mean absolute frame-to-frame change of pixels outside the body at times 1.00–1.35 s. Visual inspection of the GIF and sheet confirms that the before/after sheet shows the bright-room halo disappearing and the original red flash being removed, with the crows, ink transformation and reappearance visible on the right.

## 4. Verification and environment limits

- `MPLCONFIGDIR=/tmp/itachi-mpl .venv310/bin/python -m unittest -v itachi_cam.test_live test_smooth itachi_cam.test_shaders` — 29 tests, 28 passed, one skipped (native OpenGL context unavailable). The normal-mode smoothing tests all passed.
- Additional integration run with actual `main.run`, `Renderer`, `Segmenter` mask postprocessing, and `HandSeal` geometry using a synthetic frame source and simulated MediaPipe mask/landmark results — 226 output frames, both chest gestures recognized, 42/43 crows in the two effects, all six phase transitions. Invisible frame MAE versus the empty room was 0.13. The reappeared frame MAE versus the live synthetic frame was 0.00. Calibration and gesture times used a simulated clock. The unit loop test additionally verified the first READY HUD at 4.0–4.2 s despite a stale-frame timeout.
- The full suite with the flat checkout temporarily aliased as `local_app` ran 109 tests, 100 passed, seven failed, two skipped. The isolated pre-task baseline (HEAD Itachi code plus the existing working normal code and `test_smooth.py`) had 100 tests, 91 passed, the same seven failures, and two skips. Existing failures concern virtual-camera help text, the old Victory confidence threshold, and five normal/Naruto/Goku/particles preview/virtual-output tests that reject the earlier host HUD/dissolve changes. The failure sets matched and `git diff --check` passed. The initial full-suite run appended test-only entries to `state.log`. I restored its original nine normal-mode lines (488 bytes) and isolated later mock logs.
- Physical camera probe and the requested direct launcher were attempted. AVFoundation reported `OpenCV: camera access has been denied` and the native default fallback also could not open. A native `moderngl.create_standalone_context(require=330)` returned `cannot choose pixel format`. MediaPipe CPU task initialization also failed because its image preprocessing graph requires `kGpuService` and an NSOpenGL pixel format. Thus the real camera gesture, native CGL rendering, live 720p frame rate, and physical reappearance could not be verified in this session. No camera footage was captured or stored.

The simulated integration log used a temporary file with the same `gesture` field as the real log.

```text
mode=itachi phase=calibrating gesture=-
mode=itachi phase=ready gesture=-
mode=itachi phase=disappearing gesture=HandSeal
mode=itachi phase=vanished gesture=-
mode=itachi phase=appearing gesture=HandSeal
mode=itachi phase=ready gesture=-
```

## 5. Host live acceptance

Use a Terminal session already authorized for camera access. Quit the previous instance if it is still holding the camera. Run this command from the workdir.

```sh
cd /Users/danyarkham/muse/lab/vanishcam-en
.venv310/bin/python -u vanish_cam.py --mode itachi --camera 0 --gesture-debug --no-virtual-camera 2>&1 | tee -a itachi.log
```

A second terminal can monitor `tail -f /Users/danyarkham/muse/lab/vanishcam-en/state.log`.

1. Step out when `CAPTURING BACKGROUND` appears. With fresh usable input, the countdown takes approximately 4 seconds from calibration start. The preview shows `READY: hands together at chest (or V) to vanish` and the log appends `phase=ready`.
2. Step back in. Keep both hands visible at chest height, touch palms or fingertips together, and hold briefly. Debug should print `hands=2 seal=True`, then `phase=disappearing gesture=HandSeal` and `Crow renderer: … crows.`
3. The eyes and plumage transform, the body disperses into black 3D crows at about 0.86–1.8 s, and the flock/feathers finish at ~5 s. The old crimson strobe is disabled. The clean room remains under `INVISIBLE` and `phase=vanished`.
4. Separate the hands for at least 0.45 s, then join them again. `phase=appearing gesture=HandSeal` should appear. Crows gather and the live person returns in about four seconds, followed by `phase=ready`.
5. To isolate renderer behavior during the camera pass, press `V` while READY or `R` while INVISIBLE. The state log identifies these as `keyboard_v` or `keyboard_r`. Space recalibrates, Q exits. If the camera stalls or sends a black image, the preview shows the signal status and logs the bounded retry. Calibration advances only on fresh frames.

### Remaining risks

MediaPipe can still miss both palms when they completely occlude one another. A rapidly moving body may outrun its trigger-time crow release map. A moving camera, contaminated background or spatial lighting change can still produce background seams. Native 720p high-quality rendering latency and zero visible ghosting with real moving hair/clothing need the actual Mac camera pass.

## K21 — brief completion check

| Requested outcome | Evidence / status |
|---|---|
| Diagnose calibration, FrameGrabber, camera strategies, HandSeal thresholds, stdout | Completed with log/code evidence and regression coverage above. The exact cause of the earlier missing line is not provable from the incomplete historical log. |
| ~4 s READY, chest-seal disappear, smooth crows, reappear | Verified in simulated camera loop plus actual software renderer and mask path. Physical host camera acceptance remains pending because access and native GL are denied in this session. |
| Before/after frames saved to requested GIF and PNG | Completed, both files rendered and visually inspected. |
| Itachi phase logging | Implemented and tested, including trigger source. Real host transitions will append to the existing `state.log` when launched. |
| Existing version/dependencies, local edits, normal mode, English UI | Completed. Existing normal code left intact, baseline-vs-after suite has the same seven pre-existing failures. New Itachi regressions pass. |
