# VanishCam: smooth vanish, no ghost, no blink

Basis: `HEAD` (9f80ae4, includes the first host-side smoothing patch). Nothing committed, nothing deployed.
Run it: `./START.command` (pick Normal, step out for the background capture, make a V sign).

**Verdict.** Headless: the main causes are found, fixed, and measured. Not proven: how it looks on the real camera with the real segmenter. That needs one live test (checklist at the end).

## What was measured, and how

`bench/bench_smooth.py` drives the real `run_camera()` loop at 30 fps real time with:

- a fake camera rendering a synthetic moving silhouette (ground truth known per frame, sensor noise sigma 2, optional exposure drift),
- a stand-in segmenter (background subtraction + flickering soft confidence; costs the loop the 1.7 ms measured for the real `selfie_segmenter`),
- stubbed `imshow`/`waitKey` that record every displayed frame and its timestamp.

Each displayed frame is compared with an oracle render (true background + ground-truth mask, same dissolve function). Four scenarios, 3 runs each, medians below: `steady` (slow sway), `fast` (about 750 px/s peak), `ae_shift` (auto-exposure +7% when the person enters), `late_exit` (person still leaving the frame during the last 1 s of calibration).

"Before" = `git archive HEAD`, same script. Raw numbers: `bench/results_before.json`, `bench/results_after.json`. Reproduce:

```
git archive HEAD | tar -x -C /tmp/vc_before
.venv310/bin/python bench/bench_smooth.py --repeat 3 --code-dir /tmp/vc_before --out bench/results_before.json
.venv310/bin/python bench/bench_smooth.py --repeat 3 --out bench/results_after.json
.venv310/bin/python bench/bench_smooth.py --report bench/results_before.json bench/results_after.json
.venv310/bin/python bench/bench_extras.py [--code-dir DIR]   # translucency, per-mode render cost, calibration cost
```

## Root causes (with evidence)

1. **Silhouette refreshed at 20 Hz while frames arrive at 30 Hz (main cause).** `needs_mask` only re-segmented when `now - last_mask_at >= 0.05`, so every other frame was composited with a mask from the previous frame, plus an EMA that lagged further. The mask is applied to the live frame, so a lagging mask does not draw a trail. It bites chunks out of the moving body (alpha 0 where the body already is) and the bites switch on and off as the mask catches up. That is the blink.
   - Evidence: mask age mean 16.5 ms, p95 33.3 ms (only 55 segmentations in 107 vanish frames). Body-bite pixels 579 (steady) and 1772 (fast) per frame. Alpha outside the silhouette (the "alpha where the silhouette already left" number): 6.3% (steady) and 20.7% (fast) of body area.
   - The model costs 1.7 ms (3 ms with post-processing), so the throttle saved nothing.
   - Ablation (virtual clock, table below): putting only the 20 Hz refresh back into the new code undoes 100% (steady) and 85% (fast) of the body-bite gain, and 33% / 44% of the blink gain.
2. **Uneven per-frame work gave uneven frame times.** Mask frames carried segmentation, EMA and blur; the frames in between did not. Frame time mean is 33.1 ms (camera-bound), but std 5.5 ms and p95 38.5 ms (steady). No dropped or duplicated frames. This reads as judder.
3. **Background capture baked the leaving person in.** 18 frames from the last 0.55 s, no motion check. `late_exit`: 55,091 px of the stored background differed from the true background by more than 24 levels, so a body-shaped ghost sat in the background for the whole session (visible ghost 55,150 px per frame).
4. **Pop at the trigger frame.** On the first vanish frame everything outside the body switched from the live feed to the static calibration image. With a 7% auto-exposure shift that is 7.5 grey levels over the whole frame in one frame (8.6 in `late_exit`); even with no exposure change it is 1.7 (sensor noise disappearing). The halo around the body also carried the mismatch (7.9 levels in `ae_shift`).
5. **Hard thresholds in the renderer.** Sparkle edge used `mask > 0.48` and a `field` band test, so a mask value hovering near 0.48 toggled sparkle pixels frame to frame. The linear mask curve `(x-0.08)/0.75` left a body at confidence about 0.5 semi-transparent. The front was +-0.09 wide: 12.6% of the frame is semi-transparent at mid-dissolve, a band the eye reads as a ghost.
6. **Other modes.** Particles, Naruto and Goku capture the mask once at the trigger, so there is no stale-mask blink. Their render cost per frame (offline, 960x540): particles 1.5 ms mean / 2.9 ms p95, Naruto 8.3 / 9.8 ms, Goku 0.24 ms, all far under the 33 ms budget, so no pacing cause. They share cause 4 (trigger pop) but I did not change them (see "Not done").

## Changes

`vanish_cam.py` (only source file changed; `particles_effect.py`, `naruto_effect.py`, `goku_effect.py` needed no change):

- `MASK_REFRESH_SECONDS = 0.0`: normal mode segments every frame while dissolving.
- `refine_mask()` (split out of `person_mask`): smoothstep curve (0.12 to 0.70) instead of a linear ramp, blur sigma 2.0. A body at mid confidence goes opaque; over-coverage is nearly free because the mask is applied to the live frame, bites are not.
- `MaskTracker`: temporal smoothing only where the picture is static (frame difference at 1/8 resolution). Where pixels move the fresh mask is used as is, so there is no lag. Replaces the fixed 0.55/0.45 EMA in normal mode. Other modes keep the old EMA.
- `match_exposure()`: per-channel gain from pixels far from the body, computed once at the start of the vanish, applied to the stored background for that vanish.
- `apply_dissolve()`: front half-width 0.09 to 0.06 (`DISSOLVE_BAND`); sparkle edge is now continuous (no mask or noise hard threshold); new optional `live_blend` argument (default 0, so old callers are unchanged).
- Lead-in: 0.35 s crossfade from the live feed to the stored background after the trigger (`LEAD_IN_SECONDS`).
- `BackgroundCapture`: samples the last 1.2 s (up to 40 frames, was 0.55 s / 18). Frames where the picture moved end the "still" run; the median uses only frames after the last movement. If movement is still going at the end of the 4 s, calibration waits until 0.5 s of stillness, at most 3 s extra, then uses what it has. Prints one English line while waiting: `[Webcam] Movement in the background capture: hold still / stay out of frame...`.
- Reset of tracker, exposure-matched background and mask on SPACE, R and V.

Unchanged on purpose: gesture triggers, 4 s calibration flow (only extended on movement), keys, CPU delegate on every `BaseOptions`, mediapipe 0.10.21, no new dependencies.

New files: `bench/bench_smooth.py`, `bench/bench_extras.py`, `bench/results_{before,after}.json`, `test_smooth.py` (17 tests: mask curve, tracker, exposure match, background capture incl. leaving-person and give-up path, dissolve lead-in/continuity/translucency).

## Before and after (real time, 30 fps camera, median of 3 runs, 107 vanish frames per run)

| metric | steady before | steady after | fast before | fast after |
|---|---:|---:|---:|---:|
| frame time mean (ms) | 33.14 | 33.03 | 33.11 | 33.02 |
| frame time p95 (ms) | 38.50 | 34.30 | 38.87 | 34.09 |
| frame time std (ms) | 5.49 | 1.85 | 5.01 | 1.86 |
| dropped / duplicate frames | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| work per frame mean / p95 (ms) | 13.0 / 16.1 | 14.0 / 15.5 | 12.7 / 16.6 | 13.9 / 15.3 |
| mask age mean / p95 (ms) | 16.5 / 33.3 | 0 / 0 | 16.5 / 33.3 | 0 / 0 |
| segmentations per run | 55 | 108 | 55 | 108 |
| alpha outside silhouette, share of body (mean) | 6.3% | 1.4% | 20.7% | 1.3% |
| silhouette not covered by mask, share of body (mean) | 9.3% | 1.7% | 23.8% | 1.8% |
| visible ghost px (mean / p95) | 63 / 292 | 5 / 29 | 122 / 817 | 4 / 24 |
| body-bite px (mean) | 579 | 135 | 1772 | 206 |
| blink px per frame (mean / p95) | 3265 / 10386 | 1309 / 3656 | 8144 / 28519 | 1556 / 4073 |

| metric | ae_shift before | ae_shift after | late_exit before | late_exit after |
|---|---:|---:|---:|---:|
| trigger pop (grey levels, first frame) | 7.48 | 0 (spread over 0.35 s) | 8.58 | 0 |
| halo error vs true background at live exposure | 7.91 | 0.69 | 1.92 | 1.87 |
| background px baked wrong (>24 levels) | 0 | 0 | 55,091 | 0 |
| visible ghost px (mean) | 66 | 11 | 55,151 | 5 |
| blink px per frame (mean) | 3274 | 1457 | 3241 | 1286 |
| frame time p95 / std (ms) | 38.2 / 4.7 | 34.1 / 2.1 | 38.5 / 4.8 | 34.3 / 2.0 |

Definitions: "visible ghost px" = pixels outside the dilated true silhouette that differ from the true background by more than 24 levels. "Body bite" = pixels where the oracle shows body (>24 levels from the background) but the output shows background. "Blink px" = pixels whose error against the oracle switches on/off between consecutive frames. Work per frame is read-to-imshow in the loop and excludes `imshow`/`waitKey`.

Dissolve translucency (share of the whole frame with alpha between 0.15 and 0.85, full-frame mask, `bench_extras.py`): at progress 0.35 / 0.50 / 0.65, before 9.8 / 12.6 / 7.6%, after 6.6 / 8.4 / 5.1%.

Calibration cost: median over 36 frames takes 92 ms once at the end (was 50 ms for 18). Per-frame sample cost 1.8 ms during the last 1.2 s.

### Ablation (virtual clock, mean px per frame: body bite / blink / ghost)

| config | steady | fast |
|---|---|---|
| before (HEAD) | 550 / 3149 / 57 | 1825 / 8102 / 123 |
| after (all changes) | 135 / 1261 / 6 | 207 / 1522 / 4 |
| 20 Hz refresh put back | 558 / 1886 / 24 | 1582 / 4450 / 50 |
| no static damping (weight 1.0) | 217 / 1447 / 6 | 243 / 1606 / 4 |
| mask curve 0.22 / 0.78 | 306 / 1919 / 2 | 444 / 2556 / 1 |
| dissolve band 0.09 | 137 / 1254 / 6 | 209 / 1514 / 4 |

Reading: the refresh rate is the dominant cause for bites in the fast case (cause 1); static damping and the mask curve each add a smaller gain. The band width does not change bite/blink; it changes only the look (translucency above), so treat `DISSOLVE_BAND` as a taste setting.

## Verification

- `test_smooth.py` 17 tests OK. Negative controls: `DISSOLVE_BAND=0.09` fails the translucency test; `MASK_STILL_WEIGHT=1.0` fails the static-damping test.
- Existing suites (via a test-only shim in `/tmp` that maps the upstream `local_app` import to this flat layout): `test_video_output` 19, `test_vanish_cam` 17, `test_naruto_effect` 11, `test_goku_effect` 11, `test_goku_settings` 6, `test_particles_effect` 2, `test_itachi_3d` 5, all OK. `test_macos` has 1 failure that was already there: it expects `AVVIA_LOCALE.command` in the virtual-camera help text, which the English fork replaced with `START.command`. Not touched.
- `vanish_cam.py --self-test` passes (models, assets, audio, Itachi).

## Not done / remaining risks

- **Not tested on the real camera or the real segmenter.** The stand-in model's noise (sigma 0.12 on uncertain pixels, confidence capped at 0.9) is my assumption. `MASK_LOW`/`MASK_HIGH` were chosen on it with `--set` sweeps (lower and wider is better on the stand-in: 0.22/0.78 gave 306 bite px steady, 0.12/0.70 gave 121); the sweep output was not saved. If the real model leaves holes in the body, adjust those two constants first.
- `imshow` + `waitKey(1)` cost and real camera delivery jitter are not in the frame-time numbers. In low light the camera may drop to 15 fps by itself; no code change can fix that.
- Exposure match and lead-in are normal mode only. Particles, Naruto and Goku still switch from live feed to the stored background at the trigger, so they show the same pop when auto exposure moved (not measured there; same mechanism). Gain is frozen at the trigger; exposure that keeps moving during the 3.6 s is not tracked.
- Background capture only detects movement. A person standing still in frame during the 4 s still gets baked in (same as before). A moving background (monitor, fan, window) makes calibration wait the full extra 3 s (7 s total) and prints the waiting line.
- `DISSOLVE_BAND` 0.09 to 0.06 makes the front crisper and less see-through. If that looks too hard, raise it; bite/blink do not depend on it.
- Not run: `./START.command` itself (needs the camera permission and a GUI window; this was a headless job). `launch-smooth.out` in the repo root was there before and is untouched.
- Steering: no daily note written; this repo (`~/muse/lab`) has no Steering Context group file.

## What the user should look for on the real camera

1. After the V sign, wave an arm quickly during the dissolve: no piece of arm or torso should drop out and come back.
2. First 0.35 s after the V sign: no flash or tint change in the room outside the body.
3. Calibration: walk out of frame during the last second. The terminal should print the "Movement in the background capture" line once, then "Background ready"; no body outline remains after the vanish.
4. Mid-dissolve (around 1.5 s): is the front too see-through or too hard? That one is `DISSOLVE_BAND`.
5. If it still blinks: note whether it is on the body edge, inside the body (then `MASK_LOW`/`MASK_HIGH`), or the whole picture (then camera fps or auto exposure).

## Brief check (K21)

| required outcome | status |
|---|---|
| Smooth at steady rate, no ghost trail, no blink, normal mode first | Done headless with numbers above; real camera not confirmed (listed) |
| Other modes not regressed | Done: their code is unchanged except the shared mask curve; suites pass; render cost measured |
| Gesture triggers, calibration flow, keys, English UI strings kept | Done (one new English line added; calibration only extends on movement) |
| No new dependencies, no mediapipe upgrade, CPU delegate kept, no commit, no deploy | Done |
| Frame-time mean/p95 before and after | Done |
| Mask age before and after | Done |
| Synthetic moving-silhouette ghost test before and after | Done |
| Investigate items 1 to 5 | Done (1 frame pacing, 2 mask age, 3 background, 4 dissolve, 5 other modes) |
| Cause needing the real camera stated plainly | Done (section above) |
