"""Itachi Cam: disappear into a murder of 3D crows on your webcam.

Gesture: touch your hands together in front of your chest (like the original
VanishCam Itachi mode). Same gesture again to reappear as the crows gather.
Output: preview window + virtual camera (OBS Virtual Camera / Unity Capture).
"""

from __future__ import annotations

import os

os.environ.setdefault("GLOG_minloglevel", "2")       # quieter MediaPipe logs
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import argparse
import sys
import threading
import time
from time import monotonic as _monotonic

import cv2
import numpy as np

try:
    from .audio import SoundPlayer
except ImportError:
    from audio import SoundPlayer
try:
    from .effect import APPEAR_SPEED, BURST, QUALITY, TOTAL, ItachiEffect
except ImportError:
    from effect import APPEAR_SPEED, BURST, QUALITY, TOTAL, ItachiEffect
try:
    from .renderer import Renderer
except ImportError:
    from renderer import Renderer
try:
    from .tracking import EyeTracker, GestureGate, HandSeal, Segmenter, to_mp
except ImportError:
    from tracking import EyeTracker, GestureGate, HandSeal, Segmenter, to_mp
try:
    from . import camera as webcam
except ImportError:
    import camera as webcam

WINDOW = "Itachi Cam"
CALIBRATION_SECONDS = 4.0
SAMPLE_SECONDS = 0.6


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Itachi effect: vanish into a flock of 3D crows.")
    ap.add_argument("--camera", type=int, default=None, help="Webcam index (if omitted: selection menu)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--quality", choices=tuple(QUALITY), default="high",
                    help="low/medium for integrated GPUs, high (default), ultra")
    ap.add_argument("--no-mirror", action="store_true", help="Do not mirror the webcam")
    ap.add_argument("--virtual-camera", action=argparse.BooleanOptionalAction, default=None,
                    help="Require (or with --no-virtual-camera disable) the virtual camera")
    ap.add_argument("--virtual-backend", choices=("obs", "unitycapture"), default=None)
    ap.add_argument("--virtual-device", default=None)
    ap.add_argument("--virtual-width", type=int, default=None,
                    help="Virtual camera output width (default: at least 1280x720; 0 = match webcam)")
    ap.add_argument("--virtual-height", type=int, default=None,
                    help="Virtual camera output height (default: at least 1280x720; 0 = match webcam)")
    ap.add_argument("--static-plate", action="store_true",
                    help="Show only the captured background (default: live room, person removed)")
    ap.add_argument("--no-sound", action="store_true")
    ap.add_argument("--no-flash", action="store_true", help="Disable the red Tsukuyomi flash")
    ap.add_argument("--no-hud", action="store_true", help="No text in the preview")
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--gesture-debug", action="store_true")
    ap.add_argument("--self-test", action="store_true", help="Check GPU, models and audio without a webcam")
    return ap.parse_args(argv)


def self_test() -> int:
    """GPU, models and audio check without a webcam."""
    try:
        from .render_preview import synthetic_scene
    except ImportError:
        from render_preview import synthetic_scene
    person, room, mask, eyes = synthetic_scene(1280, 720)
    q = QUALITY["high"]
    renderer = Renderer(1280, 720, q.supersample, q.msaa, q.motion_samples)
    print(f"[Test] GPU: {renderer.ctx.info['GL_RENDERER']}")
    renderer.upload_plate(room)
    seg, hands, eyes_tracker = Segmenter(), HandSeal(), EyeTracker()
    m, d = seg(person, 0, 1280, 720)
    hands(to_mp(person), 0, m)
    eyes_tracker(to_mp(person), 0)
    fx = ItachiEffect(renderer, person, mask, q, None)
    start = time.perf_counter()
    for i in range(30):
        fx.render(0.8 + i * 0.05, 1.0, person, mask, d, eyes, True, True, 0.0, 30.0)
    print(f"[Test] Rendering: {(time.perf_counter() - start) / 30 * 1000:.1f} ms/frame")
    SoundPlayer(True).close()
    for task in (seg, hands, eyes_tracker, renderer):
        task.close()
    print("[Test] All good: models, GPU and audio ready.")
    return 0


def open_camera(index: int, width: int, height: int, fps: float, skip: int = 0) -> webcam.OpenedCamera:
    return webcam.open_camera(index, width, height, fps, skip=skip)


class FrameGrabber:
    """Reads the webcam on a thread and always hands out the newest frame,
    so a slow effect frame never makes the video lag behind reality."""

    def __init__(self, cap: cv2.VideoCapture) -> None:
        self.cap = cap
        self.cond = threading.Condition()
        self.frame = None
        self.serial = 0
        self.failed = False
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self) -> None:
        misses = 0
        while self.running:
            ok, frame = self.cap.read()
            with self.cond:
                if ok:
                    misses = 0
                    self.frame = frame
                    self.serial += 1
                else:
                    misses += 1
                    self.failed = misses > 30
                self.cond.notify_all()
            if not ok:
                time.sleep(0.01)

    def read(self, last_serial: int, timeout: float = 2.0):
        with self.cond:
            self.cond.wait_for(lambda: self.serial != last_serial or self.failed or not self.running, timeout)
            if self.failed or self.frame is None:
                return None, last_serial
            return self.frame, self.serial

    def close(self) -> None:
        self.running = False
        self.thread.join(timeout=1.0)
        self.cap.release()


def choose_camera(mirror: bool, guard=None, output_active: bool = True) -> int | None:
    """Live preview of the webcams (named on Windows): +/- or 0-9 to switch,
    Enter to confirm. Flags black images and the app's own virtual output."""
    title = "Choose your webcam"
    cameras = webcam.list_cameras()
    for cam in cameras:
        print(f"[Webcam] Found {cam.label}")
    names = {cam.index: cam for cam in cameras}
    selected, opened, cap, ready, black = webcam.default_camera(cameras), None, None, False, False
    last = max(9, len(cameras) - 1)
    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    try:
        while True:
            if guard:
                guard()
            info = names.get(selected)
            loop_output = bool(info and info.is_output and output_active)
            if selected != opened:
                if cap is not None:
                    cap.release()
                cap, ready, black = None, False, False
                wait = np.full((520, 680, 3), (18, 16, 20), np.uint8)
                cv2.putText(wait, "Opening webcam...", (230, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            (200, 200, 210), 2, cv2.LINE_AA)
                cv2.imshow(title, wait)
                cv2.waitKey(1)
                if not loop_output:
                    try:
                        cap = webcam.open_camera(selected, 640, 360, 30, probe_seconds=1.2).cap
                    except RuntimeError:
                        cap = None
                opened = selected
            canvas = np.full((520, 680, 3), (18, 16, 20), np.uint8)
            if cap is not None:
                ok, frame = cap.read()
                if ok:
                    frame = cv2.flip(frame, 1) if mirror else frame
                    canvas[20:380, 20:660] = cv2.resize(frame, (640, 360))
                    ready, black = True, webcam.is_black(frame)
            red, grey = (70, 70, 235), (200, 200, 210)
            if loop_output:
                lines = ("This is the app's OUTPUT (virtual camera):", "pick your real webcam with + / -")
            elif not ready:
                lines = ("No signal from this webcam", "")
            elif black:
                lines = ("BLACK IMAGE: webcam used by another app,", "camera privacy or lens cover? (see console)")
            else:
                lines = ()
            for row, text in enumerate(lines):
                cv2.putText(canvas, text, (40, 180 + row * 34), cv2.FONT_HERSHEY_SIMPLEX, 0.7, red, 2, cv2.LINE_AA)
            name = info.label if info else f"CAM {selected}"
            cv2.putText(canvas, name[:48], (24, 418), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (240, 240, 245), 2, cv2.LINE_AA)
            cv2.putText(canvas, "[+/-  0-9] switch   ENTER confirm   Q quit", (24, 470),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, grey, 1, cv2.LINE_AA)
            cv2.imshow(title, canvas)
            key = cv2.waitKey(30) & 0xFF
            if ord("0") <= key <= ord("9"):
                selected = key - ord("0")
            elif key in (ord("+"), ord("d")):
                selected = min(last, selected + 1)
            elif key in (ord("-"), ord("a")):
                selected = max(0, selected - 1)
            elif key in (10, 13) and ready and not loop_output:
                if black:
                    print("\n".join(webcam.BLACK_HELP))
                return selected
            elif key in (27, ord("q")):
                return None
            if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                return None
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyWindow(title)


def _even_dim(value: float) -> int:
    rounded = max(2, int(round(value)))
    return rounded - (rounded % 2)


def resolve_virtual_size(args, width: int, height: int) -> tuple[int, int]:
    req_w = getattr(args, "virtual_width", None)
    req_h = getattr(args, "virtual_height", None)
    if req_w == 0 or req_h == 0:
        return width, height
    if req_w is not None and req_h is not None:
        return _even_dim(req_w), _even_dim(req_h)
    if req_w is not None:
        return _even_dim(req_w), _even_dim(req_w * height / max(1, width))
    if req_h is not None:
        return _even_dim(req_h * width / max(1, height)), _even_dim(req_h)
    if width < 1280 or height < 720:
        return 1280, 720
    return _even_dim(width), _even_dim(height)


def format_virtual_frame(frame: np.ndarray, target_width: int, target_height: int) -> np.ndarray:
    src_h, src_w = frame.shape[:2]
    if (src_w, src_h) == (target_width, target_height):
        return np.ascontiguousarray(frame)
    if abs((src_w / max(1, src_h)) - (target_width / max(1, target_height))) <= 0.02:
        return np.ascontiguousarray(cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_LINEAR))
    scale = min(target_width / max(1, src_w), target_height / max(1, src_h))
    fit_w = max(1, int(round(src_w * scale)))
    fit_h = max(1, int(round(src_h * scale)))
    resized = cv2.resize(frame, (fit_w, fit_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((target_height, target_width, 3), dtype=frame.dtype)
    left = (target_width - fit_w) // 2
    top = (target_height - fit_h) // 2
    canvas[top : top + fit_h, left : left + fit_w] = resized
    return canvas


class VirtualCameraKeepalive:
    """Thread-safe wrapper that keeps sending the latest frame if rendering stalls."""

    def __init__(self, camera, fps: float) -> None:
        self.camera = camera
        self.fps = max(1.0, float(fps))
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.last_frame: np.ndarray | None = None
        self.last_sent = 0.0
        self.stale_after = max(0.08, 2.0 / self.fps)
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def send(self, frame: np.ndarray) -> None:
        prepared = format_virtual_frame(frame, self.camera.width, self.camera.height)
        with self.lock:
            self.last_frame = prepared
            self.last_sent = _monotonic()
            self.camera.send(prepared)

    def _loop(self) -> None:
        interval = 1.0 / self.fps
        while not self.stop_event.wait(interval):
            with self.lock:
                if self.last_frame is None or _monotonic() - self.last_sent < self.stale_after:
                    continue
                try:
                    self.camera.send(self.last_frame)
                    self.last_sent = _monotonic()
                except Exception:  # noqa: BLE001
                    return

    def close(self) -> None:
        self.stop_event.set()
        self.thread.join(timeout=1.0)
        with self.lock:
            self.camera.close()


def open_virtual_camera(args, width: int, height: int):
    if args.virtual_camera is False:
        return None
    try:
        import pyvirtualcam
        cam = pyvirtualcam.Camera(width=width, height=height, fps=args.fps, fmt=pyvirtualcam.PixelFormat.BGR,
                                  backend=args.virtual_backend, device=args.virtual_device)
    except Exception as error:  # noqa: BLE001 - report any backend failure
        message = ("Virtual camera not available. Install OBS Studio (OBS Virtual Camera driver) "
                   "and make sure 'Start Virtual Camera' in OBS is STOPPED. "
                   f"Details: {error}")
        if args.virtual_camera or args.virtual_backend or args.virtual_device:
            raise RuntimeError(message) from error
        print(f"[Itachi] {message}\n[Itachi] Continuing with the preview only.")
        return None
    print(f"[Itachi] Virtual camera active: {cam.device} ({width}x{height} @ {args.fps:g} FPS)")
    return cam


def hud(img: np.ndarray, text: str, color=(220, 220, 230)) -> np.ndarray:
    """Status line for the preview window only (never sent to the virtual camera)."""
    out = img.copy()
    scale = out.shape[0] / 720 * 0.8
    org = (int(22 * scale / 0.8), out.shape[0] - int(24 * scale / 0.8))
    thick = max(1, round(scale * 2))
    cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)
    return out


def run(args: argparse.Namespace, guard=None, window: str = WINDOW) -> int:
    """Main loop. ``guard`` (optional) is called before every frame and may raise to stop."""
    output_active = args.virtual_camera is not False
    if args.camera is None:
        args.camera = choose_camera(not args.no_mirror, guard, output_active)
        if args.camera is None:
            return 0
    cameras = webcam.list_cameras()
    chosen = next((cam for cam in cameras if cam.index == args.camera), None)
    if chosen is not None and chosen.is_output and output_active:
        raise RuntimeError(f"Webcam {chosen.label} is this app's virtual output: reading it gives "
                           "a black image. Choose your real webcam (or use --no-virtual-camera).")
    quality = QUALITY[args.quality]
    sound = SoundPlayer(not args.no_sound)
    opened = open_camera(args.camera, args.width, args.height, args.fps)
    frame = opened.frame
    height, width = frame.shape[:2]
    print(f"[Itachi] Webcam {webcam.describe(cameras, args.camera)}: {width}x{height} via {opened.method}")
    if opened.black:
        print("\n".join(webcam.BLACK_HELP))

    grabber = FrameGrabber(opened.cap)
    last_frame = frame
    reopen_skip, last_reopen = 1, time.perf_counter()
    black_since: float | None = None
    last_new_frame = time.perf_counter()
    warned_black = False
    serial = 0
    renderer = Renderer(width, height, quality.supersample, quality.msaa, quality.motion_samples)
    print(f"[Itachi] GPU: {renderer.ctx.info['GL_RENDERER']}  quality {args.quality}")
    segmenter, hands, eyes_tracker = Segmenter(), HandSeal(), EyeTracker()
    v_width, v_height = resolve_virtual_size(args, width, height)
    raw_vcam = open_virtual_camera(args, v_width, v_height)
    vcam = VirtualCameraKeepalive(raw_vcam, args.fps) if raw_vcam is not None else None
    gate = GestureGate()

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, min(width, 1280), min(height, 720))
    fullscreen = args.fullscreen
    if fullscreen:
        cv2.setWindowProperty(window, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    phase = "calibrating"
    phase_started = time.perf_counter()
    samples: list[np.ndarray] = []
    plate: np.ndarray | None = None
    effect: ItachiEffect | None = None
    mask = dilated = None
    last_check = 0.0
    last_debug = 0.0
    show_hud = not args.no_hud
    t_start = time.perf_counter()
    fps_est = args.fps
    last_frame_t = t_start
    print(f"[Itachi] Step out of the frame for {CALIBRATION_SECONDS:g} seconds: capturing the background.")

    def start_effect(appearing: bool, frame_bgr: np.ndarray, now_ms: int) -> bool:
        nonlocal effect, phase, phase_started, mask, dilated
        mask, dilated = segmenter(frame_bgr, now_ms, width, height)
        eyes_tracker(to_mp(frame_bgr), now_ms)
        try:
            effect = ItachiEffect(renderer, frame_bgr, mask, quality, eyes_tracker.face_center)
        except ValueError as error:
            print(f"[Itachi] {error}.")
            return False
        phase = "appearing" if appearing else "disappearing"
        phase_started = time.perf_counter()
        sound.play("appear" if appearing else "disappear")
        print("[Itachi] The crows gather..." if appearing else "[Itachi] Karasu Bunshin!")
        return True

    try:
        while True:
            previous = serial
            frame, serial = grabber.read(serial, timeout=0.5)
            tick = time.perf_counter()
            lost = frame is None            # the driver stopped returning frames
            if lost:
                if reopen_skip >= 3 and tick - last_reopen > 4.0:
                    raise RuntimeError("The webcam stopped sending images in every mode. "
                                       + " ".join(line.strip() for line in webcam.BLACK_HELP))
                frame, serial = last_frame, previous
            else:
                last_frame = frame
                if serial != previous:
                    last_new_frame = tick
            black = webcam.is_black(frame)
            black_since = (black_since or tick) if black else None
            stalled = lost or tick - last_new_frame > 3.0
            problem = stalled or (black_since is not None and tick - black_since > 3.0)
            if problem and not warned_black:
                warned_black = True
                print("[Webcam] No new image for 3 seconds." if stalled
                      else "\n".join(webcam.BLACK_HELP))
            if problem and reopen_skip < 3 and tick - last_reopen > 4.0:
                print(f"[Webcam] Reopening the webcam in another mode ({reopen_skip + 1}/3)...")
                grabber.close()
                reopened = open_camera(args.camera, args.width, args.height, args.fps, skip=reopen_skip)
                grabber, serial = FrameGrabber(reopened.cap), 0
                reopen_skip, last_reopen = reopen_skip + 1, time.perf_counter()
                last_new_frame, black_since, stalled = last_reopen, None, False
                frame, black = reopened.frame, reopened.black
                last_frame = frame
                print(f"[Webcam] Mode {reopened.method}: {'still black' if black else 'image ok'}.")
            if not args.no_mirror:
                frame = cv2.flip(frame, 1)
            if frame.shape[:2] != (height, width):
                frame = cv2.resize(frame, (width, height))
            now = time.perf_counter()
            dt = now - last_frame_t
            last_frame_t = now
            if dt > 0:
                fps_est = fps_est * 0.9 + 0.1 / dt
            ms = int((now - t_start) * 1000)
            status = ""

            if phase == "calibrating":
                if black or stalled:
                    phase_started = now
                    samples.clear()
                elapsed = now - phase_started
                if elapsed >= CALIBRATION_SECONDS - SAMPLE_SECONDS:
                    samples.append(frame.copy())
                if elapsed >= CALIBRATION_SECONDS:
                    plate = np.median(np.stack(samples[-20:]), axis=0).astype(np.uint8)
                    samples.clear()
                    renderer.upload_plate(plate)
                    phase = "ready"
                    gate.reset(armed=True)
                    print("[Itachi] Background ready. Step back in and join your hands at your chest to vanish.")
                output = frame
                status = f"CAPTURING BACKGROUND: step out of the frame ({max(0.0, CALIBRATION_SECONDS - elapsed):.0f})"
                if stalled:
                    status = "NO SIGNAL from the webcam: check the connection (details in the console)"
                elif black:
                    status = "BLACK IMAGE: close Zoom/Teams/OBS, check camera privacy (console)"

            elif phase in ("ready", "vanished"):
                need_check = now - last_check >= 0.085
                if phase == "vanished" or need_check:
                    mask, dilated = segmenter(frame, ms, width, height)
                    if need_check:
                        last_check = now
                        pose = hands(to_mp(frame), ms, mask)
                        if args.gesture_debug and now - last_debug > 1.0:
                            last_debug = now
                            print(f"[Debug] hands={hands.last_hand_count} seal={pose}")
                        if gate.update(pose, now):
                            start_effect(phase == "vanished", frame, ms + 1)
                if phase == "ready":
                    output = frame
                    status = "READY: hands together at chest (or V) to vanish"
                elif phase == "vanished":
                    renderer.upload_frame(frame, mask, dilated)
                    renderer.render_birds([])
                    output = renderer.composite(effect.uniforms(TOTAL + 1, None, not args.static_plate, False, now)
                                                if effect else _plate_uniforms(not args.static_plate, now))
                    status = "INVISIBLE: hands together at chest (or R) to reappear"
                else:
                    output = frame

            if phase in ("disappearing", "appearing"):
                appearing = phase == "appearing"
                age = now - phase_started
                tau = TOTAL - age * APPEAR_SPEED if appearing else age
                mask, dilated = segmenter(frame, ms, width, height)
                eyes = eyes_tracker(to_mp(frame), ms) if tau < BURST[1] + 0.15 else None
                output = effect.render(tau, -1.0 if appearing else 1.0, frame, mask, dilated, eyes,
                                       not args.static_plate, not args.no_flash, now - t_start, fps_est)
                status = ""
                if (appearing and tau <= 0) or (not appearing and tau >= TOTAL):
                    phase = "ready" if appearing else "vanished"
                    gate.reset(armed=False)
                    if appearing:
                        output = frame
                        effect = None

            if guard:
                guard()
            if vcam is not None:
                vcam.send(output)
            cv2.imshow(window, hud(output, status) if show_hud and status else output)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord(" "):
                phase, phase_started, effect = "calibrating", now, None
                samples.clear()
                sound.stop()
                print("[Itachi] New background: step out of the frame.")
            elif key == ord("v") and phase == "ready":
                start_effect(False, frame, ms + 1)
            elif key == ord("r") and phase == "vanished":
                start_effect(True, frame, ms + 1)
            elif key == ord("f"):
                fullscreen = not fullscreen
                cv2.setWindowProperty(window, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
            elif key == ord("h"):
                show_hud = not show_hud
            elif key == ord("m"):
                sound.enabled = not sound.enabled and sound.available
                print(f"[Itachi] Audio {'on' if sound.enabled else 'muted'}")
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            if args.gesture_debug and now - last_debug > 2.0 and phase != "ready":
                last_debug = now
                print(f"[Debug] {phase} {fps_est:.1f} fps")
    finally:
        sound.close()
        grabber.close()
        if vcam is not None:
            vcam.close()
        segmenter.close()
        hands.close()
        eyes_tracker.close()
        renderer.close()
        cv2.destroyAllWindows()
    return 0


def _plate_uniforms(live_plate: bool, now: float) -> dict:
    return {"u_tau": 1e3, "u_ink_lead": 0.4, "u_grade": 0.0, "u_flash": 0.0, "u_eye_on": 0.0,
            "u_eye_morph": 0.0, "u_eye_spin": 0.0, "u_live_plate": 1.0 if live_plate else 0.0,
            "u_time": now % 100.0, "u_shake_x": 0.0, "u_shake_y": 0.0, "u_chroma": 0.0}


def main(argv=None) -> int:
    args = parse_args(argv)
    log_path = webcam.setup_log("ItachiCam")
    if log_path is not None:
        print(f"[Log] Log file: {log_path}")
    try:
        if args.self_test:
            return self_test()
        return run(args)
    except KeyboardInterrupt:
        return 0
    except Exception as error:  # noqa: BLE001
        print(f"\n[Itachi] ERROR: {error}", file=sys.stderr)
        if getattr(sys, "frozen", False):
            show_error(str(error), log_path)
        return 1


def show_error(message: str, log_path) -> None:
    """In the EXE the console closes with the process: show the error in a window."""
    try:
        import tkinter as tk
        from tkinter import messagebox
        root = tk.Tk()
        root.withdraw()
        detail = f"\n\nFull log to send for support:\n{log_path}" if log_path else ""
        messagebox.showerror("Itachi Cam", f"{message}{detail}", parent=root)
        root.destroy()
    except Exception:  # noqa: BLE001 - never mask the original error
        pass


if __name__ == "__main__":
    raise SystemExit(main())
