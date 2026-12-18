"""Headless benchmark for the VanishCam "normal" vanish animation.

It drives the REAL main loop (``vanish_cam.run_camera``) with:
  * a fake camera that renders a synthetic moving silhouette with known ground truth,
  * a fake segmenter (background subtraction on the frame it receives + temporally
    independent, spatially correlated confidence noise, to imitate model flicker),
  * stubbed cv2 window calls that record every displayed frame and its timestamp.

Run the same script against two code trees to compare them::

    git archive HEAD | tar -x -C /tmp/vc_before          # baseline
    .venv310/bin/python bench/bench_smooth.py --code-dir /tmp/vc_before --out before.json
    .venv310/bin/python bench/bench_smooth.py --out after.json
    .venv310/bin/python bench/bench_smooth.py --report before.json after.json

Limits (see REPORT.md): the segmenter is a stand-in, the camera is synthetic, and
cv2.imshow/waitKey cost is not included. Real camera confirmation is still needed.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

W, H, FPS = 960, 540, 30.0
DT = 1.0 / FPS
VANISH_SECONDS = 3.6
THRESH = 24  # max-channel difference (0-255) that counts as a visible pixel


# --------------------------------------------------------------------------- scene
class Scene:
    """Static background + moving "person" with exact ground truth."""

    def __init__(self, scenario: str):
        self.scenario = scenario
        rng = np.random.default_rng(11)
        y, x = np.mgrid[0:H, 0:W].astype(np.float32)
        base = np.stack([
            110 + 40 * x / W, 120 + 30 * y / H, 150 - 30 * x / W,
        ], axis=-1)
        blobs = cv2.resize(rng.random((9, 16, 3), dtype=np.float32), (W, H),
                           interpolation=cv2.INTER_CUBIC)
        checker = (((x // 24).astype(int) + (y // 24).astype(int)) % 2)[..., None] * 14.0
        self.bg = np.clip(base + (blobs - 0.5) * 70 + checker, 0, 255).astype(np.uint8)
        # Sensor noise pool (cycled): sigma 2 grey levels.
        self.noisy = [
            np.clip(self.bg.astype(np.float32) + rng.normal(0, 2.0, self.bg.shape), 0, 255).astype(np.uint8)
            for _ in range(24)
        ]
        stripes = (np.sin(x / 9.0) * 0.5 + 0.5)[..., None]
        self.texture = np.clip(
            np.array((200, 70, 60), np.float32) * stripes
            + np.array((40, 90, 210), np.float32) * (1 - stripes), 0, 255).astype(np.uint8)
        # Timeline (scene seconds == loop seconds; the loop starts at t=0).
        if scenario == "late_exit":
            self.exit_start, self.enter_t, self.v_t = 3.0, 6.0, 7.0
        else:
            self.exit_start, self.enter_t, self.v_t = None, 4.2, 5.0
        self.end_t = self.v_t + VANISH_SECONDS + 0.6
        self.fast = scenario == "fast"
        self.gain_end = 0.07 if scenario == "ae_shift" else 0.0

    def cx(self, t: float) -> float | None:
        if self.exit_start is not None and t < self.enter_t:
            if t < self.exit_start:
                return None if t < 0 else 700.0  # present from the start, standing
            return 700.0 + 250.0 * (t - self.exit_start)
        if t < self.enter_t:
            return None
        if t < self.enter_t + 0.8:
            return -150.0 + (480.0 + 150.0) * (t - self.enter_t) / 0.8
        if t < self.v_t:
            return 480.0
        s = t - self.v_t
        if self.fast:
            return 480.0 + 150.0 * np.sin(2 * np.pi * 0.8 * s)
        return 480.0 + 40.0 * np.sin(2 * np.pi * 0.5 * s)

    def gt(self, idx: int) -> np.ndarray:
        t = idx * DT
        mask = np.zeros((H, W), np.uint8)
        cx = self.cx(t)
        if cx is None:
            return mask
        cx = int(round(cx))
        cv2.ellipse(mask, (cx, 330), (80, 150), 0, 0, 360, 255, -1)
        cv2.circle(mask, (cx, 150), 45, 255, -1)
        cv2.rectangle(mask, (cx - 50, 440), (cx + 50, H - 1), 255, -1)
        cv2.line(mask, (cx - 70, 235), (cx - 120, 400), 255, 34)
        ang = 1.2 + 0.7 * np.sin(2 * np.pi * 2.5 * t)
        hand = (int(cx + 70 + 150 * np.cos(ang)), int(235 + 150 * np.sin(ang)))
        cv2.line(mask, (cx + 70, 235), hand, 255, 34)
        return mask

    def gain(self, t: float) -> float:
        return 1.0 + self.gain_end * float(np.clip((t - self.enter_t) / 0.5, 0, 1))

    def render(self, idx: int) -> np.ndarray:
        frame = self.noisy[idx % len(self.noisy)].copy()
        mask = self.gt(idx)
        if mask.any():
            cv2.copyTo(self.texture, mask, frame)
        g = self.gain(idx * DT)
        if g != 1.0:
            frame = cv2.multiply(frame, (g, g * 0.985, g * 0.97, 0), dtype=cv2.CV_8U)
        return frame


# ------------------------------------------------------------------ fake hardware
class Clock:
    """Real wall clock, or a virtual clock driven by the fake camera."""

    def __init__(self, realtime: bool):
        self.realtime = realtime
        self.virtual = 0.0

    def now(self) -> float:
        return self._real() if self.realtime else self.virtual

    _real = staticmethod(time.perf_counter)  # captured before any patching


class FakeCapture:
    def __init__(self, scene: Scene, clock: Clock, log: dict):
        self.scene, self.clock, self.log = scene, clock, log
        self.t0: float | None = None
        self.last_idx = -1
        self.released = False

    def read(self):
        if self.t0 is None:
            self.t0 = self.clock.now()
        if self.clock.realtime:
            while True:
                idx = int((self.clock.now() - self.t0) / DT)
                if idx > self.last_idx:
                    break
                time.sleep(0.0005)
        else:
            idx = self.last_idx + 1
            self.clock.virtual = self.t0 + idx * DT + 0.002
        frame = self.scene.render(idx)
        self.last_idx = idx
        self.log["read_t"] = self.clock.now()
        return True, frame

    def set(self, *_):
        return True

    def release(self):
        self.released = True


class FakeSegmenter:
    """Background-subtraction "model" with flickering soft confidence.

    Confidence for every frame is computed up front from the frame the camera will
    deliver, so the stand-in costs the loop only the measured 1.7 ms of the real
    selfie_segmenter (sleep), not the cost of the simulation itself."""

    def __init__(self, scene: Scene, cap, noise: float = 0.12):
        self.cap = cap
        rng = np.random.default_rng(5)
        bg_small = cv2.resize(scene.bg, (256, 144), interpolation=cv2.INTER_AREA).astype(np.int16)
        self.conf: dict[int, np.ndarray] = {}
        for idx in range(int(scene.end_t * FPS) + 40):
            rgb_like = scene.render(idx)  # BGR, same as the camera frame
            small = cv2.resize(rgb_like, (256, 144), interpolation=cv2.INTER_AREA).astype(np.int16)
            diff = np.abs(small - bg_small).max(axis=2).astype(np.float32)
            conf = np.clip((diff - 12.0) / 40.0, 0.0, 1.0) * 0.9
            conf = cv2.GaussianBlur(conf, (0, 0), 1.3)
            field = cv2.resize(rng.normal(0, 1, (36, 64)).astype(np.float32), (256, 144),
                               interpolation=cv2.INTER_CUBIC)
            # Noise only where the model is unsure (edges / mid confidence), like a real net.
            unsure = 4.0 * conf * (1.0 - conf) + 0.15 * (conf > 0.3)
            self.conf[idx] = np.clip(conf + field * noise * unsure * 2.0, 0.0, 1.0)[:, :, None]

    def segment_for_video(self, image, timestamp_ms):
        time.sleep(0.0017)  # measured real selfie_segmenter cost on this Mac (1.7 ms)
        conf = self.conf[self.cap.last_idx]
        mask = type("M", (), {"numpy_view": lambda self_, c=conf: c})()
        return type("R", (), {"confidence_masks": [mask]})()

    def close(self):
        pass


class FakeRecognizer:
    last_hand_count = 0
    preferred_crop = None
    preferred_rotation = None

    def close(self):
        pass


# ------------------------------------------------------------------------ one run
def run_scenario(code_dir: Path, scenario: str, realtime: bool, overrides: dict | None = None) -> dict:
    sys.path.insert(0, str(code_dir))
    for name in [n for n in sys.modules if n in (
            "vanish_cam", "goku_effect", "goku_settings", "naruto_effect",
            "particles_effect", "vanish_sound", "mediapipe_log_filter")]:
        del sys.modules[name]
    import vanish_cam as vc  # noqa: E402  (code under test)

    for name, value in (overrides or {}).items():
        if not hasattr(vc, name):
            raise SystemExit(f"--set {name}: not a constant in {code_dir}")
        setattr(vc, name, value)
    scene = Scene(scenario)
    clock = Clock(realtime)
    log: dict = {"read_t": 0.0}
    cap = FakeCapture(scene, clock, log)
    seg = FakeSegmenter(scene, cap)
    displays: list[dict] = []
    segment_calls: list[int] = []
    dissolve_calls: list[dict] = []
    state = {"v_sent": False, "t_v": None, "pending_v_check": True}

    original_apply = vc.apply_dissolve
    original_person_mask = vc.person_mask
    field, sparkle = vc.make_dissolve_fields(H, W)
    gt_cache: dict[int, np.ndarray] = {}

    def gt_of(idx):
        if idx not in gt_cache:
            gt_cache[idx] = scene.gt(idx)
        return gt_cache[idx]

    def person_mask_spy(segmenter, image, ts, width, height):
        segment_calls.append(cap.last_idx)
        return original_person_mask(segmenter, image, ts, width, height)

    def apply_spy(frame, background, mask, progress, fld, spk, *a, **k):
        idx = cap.last_idx
        gt = gt_of(idx) > 127
        dil = cv2.dilate(gt.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        ero = cv2.erode(gt.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        body = max(1, int(gt.sum()))
        dissolve_calls.append({
            "idx": idx,
            "mask_ghost": float((mask * (~dil)).sum() / body),   # alpha mass outside silhouette
            "mask_miss": float(np.clip(ero.astype(np.float32) - mask, 0, 1).sum() / body),
            "bg_bad_px": int((np.abs(background.astype(np.int16) - scene.bg.astype(np.int16)).max(axis=2) > THRESH).sum()),
        })
        return original_apply(frame, background, mask, progress, fld, spk, *a, **k)

    def imshow(_name, frame):
        t = clock.now()
        displays.append({"t": t, "idx": cap.last_idx,
                         "work_ms": (t - log["read_t"]) * 1000.0,
                         "frame": frame.copy()})

    def wait_key(_ms):
        t = clock.now()
        base = cap.t0 if cap.t0 is not None else t
        if not state["v_sent"] and t - base >= scene.v_t:
            state["v_sent"] = True
            state["t_v"] = t
            return ord("v")
        if t - base >= scene.end_t:
            return ord("q")
        return -1

    args = argparse.Namespace(
        camera=0, width=W, height=H, fps=FPS, fullscreen=False, no_mirror=True,
        virtual_camera=False, virtual_backend=None, virtual_device=None,
        gesture_debug=False, mode="normal",
    )
    printed = io.StringIO()
    with contextlib.ExitStack() as mocks:
        mocks.enter_context(patch.object(vc, "download_models"))
        mocks.enter_context(patch.object(vc, "open_camera", return_value=cap))
        mocks.enter_context(patch.object(vc, "create_tasks", return_value=(seg, FakeRecognizer())))
        mocks.enter_context(patch.object(vc, "open_virtual_camera", return_value=None))
        mocks.enter_context(patch.object(vc, "recognize_gesture", return_value=("No_Hand", 0.0)))
        mocks.enter_context(patch.object(vc, "person_mask", person_mask_spy))
        mocks.enter_context(patch.object(vc, "apply_dissolve", apply_spy))
        mocks.enter_context(patch.object(vc.cv2, "namedWindow"))
        mocks.enter_context(patch.object(vc.cv2, "resizeWindow"))
        mocks.enter_context(patch.object(vc.cv2, "destroyAllWindows"))
        mocks.enter_context(patch.object(vc.cv2, "imshow", imshow))
        mocks.enter_context(patch.object(vc.cv2, "waitKey", wait_key))
        if not realtime:
            mocks.enter_context(patch.object(vc.time, "perf_counter", clock.now))
        mocks.enter_context(contextlib.redirect_stdout(printed))
        with contextlib.ExitStack() as resources:
            vc.run_camera(args, resources, "normal")
    sys.path.remove(str(code_dir))

    return analyse(vc, scene, displays, dissolve_calls, segment_calls, state["t_v"], field, sparkle,
                   original_apply, gt_of, realtime, printed.getvalue())


# --------------------------------------------------------------------- analysis
def pct(values, q):
    return float(np.percentile(values, q)) if len(values) else float("nan")


def analyse(vc, scene, displays, dissolve_calls, segment_calls, t_v, field, sparkle,
            apply_fn, gt_of, realtime, printed) -> dict:
    out: dict = {"frames_displayed": len(displays)}
    # vanish-phase displays
    vanish = [d for d in displays if t_v is not None and d["t"] > t_v]
    for d in vanish:
        d["p"] = min(1.0, (d["t"] - t_v) / VANISH_SECONDS)
    active = [d for d in vanish if 0.0 < d["p"] < 1.0]
    out["vanish_frames"] = len(active)

    # --- pacing (real-time only is meaningful for intervals)
    if realtime and len(active) > 3:
        iv = np.diff([d["t"] for d in active]) * 1000.0
        out["frame_ms_mean"] = float(iv.mean())
        out["frame_ms_p95"] = pct(iv, 95)
        out["frame_ms_p99"] = pct(iv, 99)
        out["frame_ms_std"] = float(iv.std())
        out["frame_ms_max"] = float(iv.max())
        step = np.diff([d["idx"] for d in active])
        out["dup_frames"] = int((step == 0).sum())
        out["skipped_frames"] = int((step > 1).sum())
        out["fps_effective"] = float(1000.0 / iv.mean())
    out["work_ms_mean"] = float(np.mean([d["work_ms"] for d in active])) if active else float("nan")
    out["work_ms_p95"] = pct([d["work_ms"] for d in active], 95)

    # --- mask age: frames since the last segmentation, at each displayed vanish frame
    ages = []
    for d in active:
        prior = [i for i in segment_calls if i <= d["idx"]]
        ages.append((d["idx"] - prior[-1]) * DT * 1000.0 if prior else float("nan"))
    out["mask_age_ms_mean"] = float(np.nanmean(ages)) if ages else float("nan")
    out["mask_age_ms_p95"] = pct([a for a in ages if a == a], 95)
    out["segmentations"] = len([i for i in segment_calls if i is not None])

    # --- mask quality inside the dissolve (what the user looks at)
    if dissolve_calls:
        dc = [c for c in dissolve_calls if c["idx"] >= (active[0]["idx"] if active else 0)]
        out["mask_ghost_frac_mean"] = float(np.mean([c["mask_ghost"] for c in dc]))
        out["mask_ghost_frac_p95"] = pct([c["mask_ghost"] for c in dc], 95)
        out["mask_miss_frac_mean"] = float(np.mean([c["mask_miss"] for c in dc]))
        out["mask_miss_frac_p95"] = pct([c["mask_miss"] for c in dc], 95)
        out["bg_baked_px"] = int(dissolve_calls[-1]["bg_bad_px"])

    # --- visible quality vs oracle (true bg + ground-truth mask on the same live frame)
    ghost, miss, halo, toggles = [], [], [], []
    prev_err = None
    bg_true = scene.bg
    kern = np.ones((5, 5), np.uint8)
    wide = np.ones((61, 61), np.uint8)
    for d in active:
        gt = (gt_of(d["idx"]) > 127).astype(np.uint8)
        live = scene.render(d["idx"])
        ideal = apply_fn(live, bg_true, gt.astype(np.float32), d["p"], field, sparkle)
        disp = d["frame"].astype(np.int16)
        dil = cv2.dilate(gt, kern) > 0
        ring = (cv2.dilate(gt, wide) > 0) & ~(cv2.dilate(gt, np.ones((7, 7), np.uint8)) > 0)
        err_bg = np.abs(disp - bg_true.astype(np.int16)).max(axis=2)
        ideal_i = ideal.astype(np.int16)
        err_ideal_bg = np.abs(ideal_i - bg_true.astype(np.int16)).max(axis=2)
        ghost.append(int(((err_bg > THRESH) & ~dil).sum()))
        miss.append(int(((err_ideal_bg > THRESH) & (err_bg <= THRESH // 2)).sum()))
        # Reference for the halo ring = true background at the CURRENT exposure.
        g = scene.gain(d["idx"] * DT)
        live_bg = cv2.multiply(bg_true, (g, g * 0.985, g * 0.97, 0), dtype=cv2.CV_8U).astype(np.int16)
        halo.append(float(np.abs(disp - live_bg).mean(axis=2)[ring].mean()) if ring.any() else 0.0)
        # Blink = pixels whose error vs the ideal render flips on/off between frames.
        err = np.abs(disp - ideal_i).max(axis=2) > THRESH
        if prev_err is not None:
            toggles.append(int((err ^ prev_err).sum()))
        prev_err = err
    if active:
        body = float((gt_of(active[len(active) // 2]["idx"]) > 127).sum())
        out["body_px"] = body
        out["ghost_px_mean"] = float(np.mean(ghost)); out["ghost_px_p95"] = pct(ghost, 95)
        out["miss_px_mean"] = float(np.mean(miss)); out["miss_px_p95"] = pct(miss, 95)
        out["halo_L1_mean"] = float(np.mean(halo))
        out["blink_px_mean"] = float(np.mean(toggles))
        out["blink_px_p95"] = pct(toggles, 95)
        out["err_vs_ideal_px_mean"] = float(np.mean([int(g) for g in miss]) + np.mean(ghost))

    # --- trigger pop: how far the first vanish frame departs from the live frame outside the person
    first = next((d for d in displays if t_v is not None and d["t"] > t_v), None)
    if first is not None:
        live = scene.render(first["idx"]).astype(np.int16)
        gt = (gt_of(first["idx"]) > 127).astype(np.uint8)
        far = cv2.dilate(gt, np.ones((41, 41), np.uint8)) == 0
        diff = np.abs(first["frame"].astype(np.int16) - live).mean(axis=2)
        out["trigger_pop_L1"] = float(diff[far].mean())
    out["calibration_messages"] = [l for l in printed.splitlines() if "Movement" in l or "still" in l.lower()][:3]
    return out


# ------------------------------------------------------------------------ cli
def report(before_path: str, after_path: str) -> None:
    before, after = json.load(open(before_path)), json.load(open(after_path))
    keys = [
        ("frame_ms_mean", "frame time mean (ms)"), ("frame_ms_p95", "frame time p95 (ms)"),
        ("frame_ms_std", "frame time std (ms)"), ("dup_frames", "duplicate frames"),
        ("skipped_frames", "skipped frames"), ("work_ms_mean", "work per frame mean (ms)"),
        ("work_ms_p95", "work per frame p95 (ms)"), ("mask_age_ms_mean", "mask age mean (ms)"),
        ("mask_age_ms_p95", "mask age p95 (ms)"), ("segmentations", "segmentations / run"),
        ("mask_ghost_frac_mean", "mask alpha outside silhouette / body (mean)"),
        ("mask_miss_frac_mean", "silhouette not covered by mask / body (mean)"),
        ("ghost_px_mean", "visible ghost px (mean)"), ("ghost_px_p95", "visible ghost px (p95)"),
        ("miss_px_mean", "body bite px (mean)"), ("halo_L1_mean", "halo error vs true bg (grey levels)"),
        ("blink_px_mean", "blink px / frame (mean)"), ("blink_px_p95", "blink px / frame (p95)"),
        ("trigger_pop_L1", "trigger pop (grey levels)"), ("bg_baked_px", "background px baked wrong"),
    ]
    for scenario in before:
        print(f"\n### {scenario}\n\n| metric | before | after |\n|---|---:|---:|")
        for key, label in keys:
            b, a = before[scenario].get(key), after[scenario].get(key)
            if b is None and a is None:
                continue
            fmt = lambda v: "n/a" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))
            print(f"| {label} | {fmt(b)} | {fmt(a)} |")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--code-dir", default=str(Path(__file__).resolve().parent.parent))
    parser.add_argument("--out")
    parser.add_argument("--scenarios", default="slow,fast,ae_shift,late_exit")
    parser.add_argument("--repeat", type=int, default=1, help="runs per scenario; metrics are medians")
    parser.add_argument("--virtual", action="store_true", help="virtual clock (fast, no pacing numbers)")
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                        help="override a module constant, e.g. MASK_REFRESH_SECONDS=0.05 (ablations)")
    parser.add_argument("--report", nargs=2, metavar=("BEFORE", "AFTER"))
    options = parser.parse_args()
    if options.report:
        report(*options.report)
        return 0
    overrides = {k: float(v) for k, v in (item.split("=", 1) for item in options.set)}
    results = {}
    for scenario in options.scenarios.split(","):
        scenario = {"slow": "steady"}.get(scenario, scenario)
        t = time.time()
        runs = [run_scenario(Path(options.code_dir), scenario, realtime=not options.virtual,
                             overrides=overrides) for _ in range(options.repeat)]
        merged = {}
        for key in runs[0]:
            values = [r.get(key) for r in runs]
            if all(isinstance(v, (int, float)) for v in values):
                merged[key] = float(np.median(values)) if len(values) > 1 else values[0]
                if len(values) > 1:
                    merged[key + "__worst"] = float(max(values))
            else:
                merged[key] = values[0]
        merged["_runs"] = len(runs)
        results[scenario] = merged
        print(f"[bench] {scenario}: done in {time.time() - t:.1f}s", file=sys.stderr)
    text = json.dumps(results, indent=1)
    if options.out:
        Path(options.out).write_text(text)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
