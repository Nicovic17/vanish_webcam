"""Itachi crow-clone dispersal: timeline, crow flight, feathers, body release.

The effect is a pure function of a timeline value ``tau`` (seconds). The
disappearance plays tau forward; the reappearance plays it backwards, so the
crows converge, fold their wings and turn back into the body. Crow
orientation and wing beats always follow real time, so birds fly forwards in
both directions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

try:
    from .renderer import Camera, Renderer
except ImportError:
    from renderer import Camera, Renderer

# ---------------------------------------------------------------- timeline (s)
EYE_RAMP = (0.05, 0.30)        # Sharingan fades in on the real eyes
MORPH = (0.30, 0.58)           # tomoe -> Mangekyo
FLASHES = ((0.60, 0.66, 1.0), (0.72, 0.755, 0.75))   # Tsukuyomi strobes
BURST = (0.86, 1.80)           # body tears into crows, edges first, eyes last
INK_LEAD = 0.42                # plumage spreads this long before release
TOTAL = 5.0                    # feathers settle; then the clean plate remains
APPEAR_SPEED = 1.25            # reappearance plays the timeline faster


def smoothstep(a: float, b: float, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _pulse(x: float, a: float, b: float) -> float:
    if x < a or x > b:
        return 0.0
    return math.sin(math.pi * (x - a) / (b - a))


@dataclass
class Quality:
    supersample: int = 2
    msaa: int = 4
    motion_samples: int = 4
    crow_factor: float = 1.0
    feather_factor: float = 1.0


QUALITY = {
    "low": Quality(1, 4, 2, 0.6, 0.5),
    "medium": Quality(1, 8, 4, 0.85, 0.8),
    "high": Quality(2, 4, 6, 1.0, 1.0),
    "ultra": Quality(2, 8, 8, 1.25, 1.4),
}


def _bezier(p0, p1, p2, p3, t):
    t = t[:, None]
    u = 1.0 - t
    return u ** 3 * p0 + 3 * u * u * t * p1 + 3 * u * t * t * p2 + t ** 3 * p3


def _basis_from_forward(forward: np.ndarray, roll: np.ndarray) -> np.ndarray:
    """Rotation matrices (N,3,3) whose +Z follows ``forward`` with bank ``roll``."""
    f = forward / np.maximum(np.linalg.norm(forward, axis=1, keepdims=True), 1e-6)
    world_up = np.array([0.0, 1.0, 0.0], np.float32)
    right = np.cross(world_up, f)
    bad = np.linalg.norm(right, axis=1) < 1e-4
    right[bad] = np.array([1.0, 0.0, 0.0])
    right /= np.linalg.norm(right, axis=1, keepdims=True)
    up = np.cross(f, right)
    c, s = np.cos(roll)[:, None], np.sin(roll)[:, None]
    right2 = right * c + up * s
    up2 = up * c - right * s
    return np.stack([right2, up2, f], axis=2)  # columns


def _pack(rot: np.ndarray, scale: np.ndarray, pos: np.ndarray, flap: np.ndarray,
          tint: np.ndarray, extra: np.ndarray) -> np.ndarray:
    n = len(pos)
    model = np.zeros((n, 4, 4), np.float32)
    model[:, :3, :3] = rot * scale[:, None, None]
    model[:, :3, 3] = pos
    model[:, 3, 3] = 1.0
    cols = model.transpose(0, 2, 1).reshape(n, 16)
    return np.hstack([cols, flap, tint, extra]).astype(np.float32)


def _euler(yaw, pitch, roll) -> np.ndarray:
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)
    n = len(yaw)
    ry = np.zeros((n, 3, 3)); ry[:, 0, 0] = cy; ry[:, 0, 2] = sy; ry[:, 1, 1] = 1; ry[:, 2, 0] = -sy; ry[:, 2, 2] = cy
    rx = np.zeros((n, 3, 3)); rx[:, 0, 0] = 1; rx[:, 1, 1] = cp; rx[:, 1, 2] = -sp; rx[:, 2, 1] = sp; rx[:, 2, 2] = cp
    rz = np.zeros((n, 3, 3)); rz[:, 0, 0] = cr; rz[:, 0, 1] = -sr; rz[:, 1, 0] = sr; rz[:, 1, 1] = cr; rz[:, 2, 2] = 1
    return ry @ rx @ rz


class ItachiEffect:
    """One crow dispersal (or gathering) built from a frame and person mask."""

    def __init__(self, renderer: Renderer, frame: np.ndarray, mask: np.ndarray,
                 quality: Quality, face_center: tuple[float, float] | None = None,
                 seed: int | None = None) -> None:
        self.r = renderer
        self.cam: Camera = renderer.camera
        self.h, self.w = mask.shape
        rng = np.random.default_rng(seed)
        self.rng = rng
        binary = (mask > 0.5).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
        if count < 2:
            raise ValueError("No person in the frame")
        areas = stats[1:, cv2.CC_STAT_AREA]
        keep = 1 + np.flatnonzero(areas >= max(areas.max() * 0.08, mask.size * 0.004))
        binary = np.isin(labels, keep).astype(np.uint8)
        if binary.sum() < mask.size * 0.02:
            raise ValueError("Silhouette too small")
        ys, xs = np.nonzero(binary)
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        self.bounds = (int(x0), int(y0), int(x1 - x0 + 1), int(y1 - y0 + 1))
        body_w_px = float(np.percentile(xs, 95) - np.percentile(xs, 5))
        # Assume ~0.48 m of visible shoulders/torso to place the body in depth.
        frame_w_at_1m = 2 * self.cam.tan_x
        self.depth = float(np.clip(0.48 / max(body_w_px / self.w * frame_w_at_1m, 1e-3), 0.7, 4.0))
        self.metre_per_px = frame_w_at_1m * self.depth / self.w
        body_w_m = body_w_px * self.metre_per_px
        area_m2 = binary.sum() * self.metre_per_px ** 2

        # -------- release order: edges first, core next, eyes last
        dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
        order = (dist / max(dist.max(), 1.0)) ** 0.55
        if face_center is None:
            face_center = (float(np.median(xs[ys < y0 + (y1 - y0) * 0.2])) if np.any(ys < y0 + (y1 - y0) * 0.2)
                           else (x0 + x1) / 2, y0 + (y1 - y0) * 0.12)
        self.face_center = face_center
        fy, fx = np.mgrid[0:self.h, 0:self.w]
        face_r = max(body_w_px * 0.22, 20.0)
        face_d = np.hypot(fx - face_center[0], fy - face_center[1]) / face_r
        order = np.maximum(order, np.clip(1.15 - face_d * 0.45, 0, 1) * (face_d < 1.6))

        n_crows = int(np.clip(area_m2 / 0.0042, 45, 120) * quality.crow_factor)
        weights = (binary.astype(np.float32) * (0.6 + dist / max(dist.max(), 1))).ravel()
        weights /= weights.sum()
        picks = rng.choice(weights.size, n_crows, replace=False, p=weights)
        py, px = np.divmod(picks, self.w)
        base = (BURST[0] + (BURST[1] - BURST[0]) * order).astype(np.float32)
        launch = base[py, px] + rng.uniform(-0.05, 0.05, n_crows)
        launch = np.clip(launch, BURST[0], BURST[1])

        # Voronoi territories: each crow carries away the patch around it.
        scale = 4
        sh, sw = (self.h + scale - 1) // scale, (self.w + scale - 1) // scale
        seeds = np.full((sh, sw), 255, np.uint8)
        seeds[py // scale, px // scale] = 0
        _, vlabels = cv2.distanceTransformWithLabels(seeds, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        label_of_seed = vlabels[py // scale, px // scale]
        lut = np.zeros(vlabels.max() + 1, np.float32)
        lut[label_of_seed] = launch
        territory = cv2.resize(lut[vlabels], (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        # Smooth outside-in front, broken into the patches each bird carries off.
        release = np.where(binary > 0, 0.55 * base + 0.45 * np.minimum(territory, base + 0.25), territory)
        release = cv2.GaussianBlur(release.astype(np.float32), (0, 0), 2.0)
        self.release = np.clip(release, BURST[0] - 0.02, BURST[1] + 0.06).astype(np.float32)

        # -------- crows
        depth = self.depth + rng.uniform(-0.06, 0.10, n_crows) * self.depth
        p0 = self.cam.unproject(px.astype(np.float32), py.astype(np.float32), depth)
        center = self.cam.unproject(np.array([xs.mean()]), np.array([ys.mean()]), np.array([self.depth]))[0]
        out = p0 - center
        out[:, 2] = 0
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-3)
        D = self.depth
        tx, ty = self.cam.tan_x, self.cam.tan_y

        cat = rng.choice(4, n_crows, p=[0.40, 0.24, 0.18, 0.18])  # side, up, toward, away
        heroes = np.zeros(n_crows, bool)
        toward_idx = np.flatnonzero(cat == 2)
        hero_count = min(4, len(toward_idx))
        if hero_count:
            # Heroes: the latest-launching "toward" birds; they skim the lens.
            heroes[toward_idx[np.argsort(-launch[toward_idx])[:hero_count]]] = True
        p3 = np.zeros_like(p0)
        dur = np.zeros(n_crows, np.float32)
        side = np.sign(out[:, 0] + rng.uniform(-0.25, 0.25, n_crows))
        side[side == 0] = 1
        for i in range(n_crows):
            if cat[i] == 0:
                z = D * rng.uniform(0.8, 1.9)
                p3[i] = (side[i] * (tx * z * 1.25 + 0.5 * D), p0[i, 1] + D * rng.uniform(-0.1, 0.7), -z)
                dur[i] = rng.uniform(1.0, 1.55)
            elif cat[i] == 1:
                z = D * rng.uniform(0.7, 1.6)
                p3[i] = (p0[i, 0] + out[i, 0] * D * rng.uniform(0.2, 1.1), ty * z * 1.3 + 0.4 * D, -z)
                dur[i] = rng.uniform(1.0, 1.5)
            elif cat[i] == 2:
                lateral = rng.uniform(0.10, 0.22) if heroes[i] else rng.uniform(0.25, 0.65)
                p3[i] = (side[i] * lateral * D, rng.uniform(-0.15, 0.35) * D, 0.6)
                dur[i] = rng.uniform(0.55, 0.75) if heroes[i] else rng.uniform(0.75, 1.05)
            else:
                z = D * rng.uniform(3.0, 6.0)
                p3[i] = (out[i, 0] * D * rng.uniform(0.6, 2.4), D * rng.uniform(0.6, 2.2), -z)
                dur[i] = rng.uniform(1.6, 2.2)
        burst_out = out * (D * rng.uniform(0.12, 0.32, n_crows))[:, None]
        p1 = p0 + burst_out + np.stack([
            np.zeros(n_crows), D * rng.uniform(0.04, 0.22, n_crows), D * rng.uniform(-0.05, 0.25, n_crows)], 1)
        bend = rng.normal(0, 0.28 * D, (n_crows, 3))
        bend[:, 2] *= 0.5
        p2 = p1 + (p3 - p1) * rng.uniform(0.45, 0.7, n_crows)[:, None] + bend
        size = np.where(rng.random(n_crows) < 0.55, rng.uniform(0.55, 0.85, n_crows),
                        rng.uniform(0.36, 0.55, n_crows)) * body_w_m / 0.95
        size[heroes] = body_w_m * rng.uniform(0.75, 0.9, hero_count) / 0.95
        # Tint: each bird starts out wearing the colour of the patch it was.
        # Darkened, desaturated so skin-coloured birds never read as ghosts.
        tint = cv2.GaussianBlur(frame, (0, 0), 6)[py, px][:, ::-1].astype(np.float32) / 255.0
        tint = (tint * 0.6 + tint.mean(1, keepdims=True) * 0.4) * 0.55

        self.crow = dict(p0=p0, p1=p1, p2=p2, p3=p3, t0=launch.astype(np.float32), dur=dur,
                         freq=rng.uniform(5.2, 7.2, n_crows), phase=rng.uniform(0, 1, n_crows),
                         size=size.astype(np.float32), hero=heroes, cat=cat, tint=tint,
                         out=out)

        # -------- feathers
        n_body = int(85 * quality.feather_factor)
        n_drop = int(45 * quality.feather_factor)
        picks = rng.choice(weights.size, n_body, replace=True, p=weights)
        fy_, fx_ = np.divmod(picks, self.w)
        fdepth = self.depth * (1 + rng.uniform(-0.08, 0.05, n_body))
        f_p0 = self.cam.unproject(fx_.astype(np.float32), fy_.astype(np.float32), fdepth)
        f_t0 = self.release[fy_, fx_] + rng.uniform(-0.04, 0.10, n_body)
        f_out = f_p0 - center
        f_out[:, 2] = 0
        f_out /= np.maximum(np.linalg.norm(f_out, axis=1, keepdims=True), 1e-3)
        f_v0 = (f_out * rng.uniform(0.3, 1.4, n_body)[:, None]
                + np.stack([rng.normal(0, 0.25, n_body), rng.uniform(0.1, 1.1, n_body),
                            rng.uniform(-0.3, 0.9, n_body)], 1)) * (D / 1.6)
        # Feathers shed by crows in flight.
        src = rng.integers(0, n_crows, n_drop)
        frac = rng.uniform(0.05, 0.45, n_drop)
        c = self.crow
        e = self._ease(frac)
        d_p0 = _bezier(c["p0"][src], c["p1"][src], c["p2"][src], c["p3"][src], e)
        d_p1 = _bezier(c["p0"][src], c["p1"][src], c["p2"][src], c["p3"][src], self._ease(frac + 0.01))
        d_v0 = (d_p1 - d_p0) / (0.01 * c["dur"][src][:, None]) * 0.22
        d_t0 = c["t0"][src] + frac * c["dur"][src]
        n_f = n_body + n_drop
        self.feather = dict(
            p0=np.vstack([f_p0, d_p0]).astype(np.float32),
            v0=np.vstack([f_v0, d_v0]).astype(np.float32),
            t0=np.concatenate([f_t0, d_t0]).astype(np.float32),
            k=rng.uniform(2.2, 4.0, n_f), vt=rng.uniform(0.16, 0.34, n_f) * (D / 1.6),
            amp=rng.uniform(0.03, 0.10, n_f) * (D / 1.6), omega=rng.uniform(2.6, 5.5, n_f),
            phase=rng.uniform(0, 2 * math.pi, n_f), yaw=rng.uniform(0, 2 * math.pi, n_f),
            spin=rng.normal(0, 2.2, n_f), pitch=rng.uniform(-0.6, 0.6, n_f),
            tumble=rng.normal(0, 7.0, n_f),
            size=(rng.uniform(0.028, 0.07, n_f) * body_w_m / 0.48 * np.where(rng.random(n_f) < 0.12, 2.2, 1.0)),
            fade=rng.uniform(TOTAL - 1.3, TOTAL - 0.15, n_f),
        )
        renderer.upload_release(self.release)

    # ----------------------------------------------------------------- crows
    @staticmethod
    def _ease(s):
        s = np.clip(s, 0, 1)
        return s * (0.3 + 0.7 * s)

    def _crow_pos(self, tau: float, idx: np.ndarray) -> np.ndarray:
        c = self.crow
        s = (tau - c["t0"][idx]) / c["dur"][idx]
        return _bezier(c["p0"][idx], c["p1"][idx], c["p2"][idx], c["p3"][idx], self._ease(s))

    def crows_at(self, tau: float, direction: float) -> np.ndarray:
        c = self.crow
        age = tau - c["t0"]
        active = np.flatnonzero((age >= 0) & (age <= c["dur"]))
        if len(active) == 0:
            return np.zeros((0, 28), np.float32)
        dt = 1 / 240
        pos = self._crow_pos(tau, active)
        before = self._crow_pos(tau - dt, active)
        after = self._crow_pos(tau + dt, active)
        vel = (after - before) / (2 * dt) * direction
        acc = (after - 2 * pos + before) / (dt * dt)
        speed = np.linalg.norm(vel, axis=1)
        a_age = age[active]
        # Birds that have barely left the body face outwards, chest up.
        launch_dir = c["out"][active] * 0.6 + np.array([0, 0.75, 0.25])
        if direction < 0:
            launch_dir = -launch_dir
        blend = smoothstep(0.0, 0.12, a_age)[:, None]
        fwd = vel / np.maximum(speed[:, None], 1e-4)
        fwd = fwd * blend + launch_dir / np.linalg.norm(launch_dir, axis=1, keepdims=True) * (1 - blend)
        right = np.cross(np.array([0.0, 1.0, 0.0]), fwd)
        right /= np.maximum(np.linalg.norm(right, axis=1, keepdims=True), 1e-4)
        lateral = np.sum(acc * right, axis=1)
        roll = np.clip(np.arctan2(lateral, 9.8 * self.depth) * 1.3, -1.0, 1.0)
        rot = _basis_from_forward(fwd, roll)

        # Wing beat (real time always runs forwards).
        real_t = a_age if direction > 0 else (c["dur"][active] - a_age)
        w = 2 * math.pi * (c["phase"][active] + c["freq"][active] * (tau * direction))
        open_k = smoothstep(0.0, 0.20, a_age)
        shoulder = (0.12 + 0.88 * np.cos(w)) * open_k + (-1.25) * (1 - open_k)
        hand = (0.40 * np.cos(w - 1.1) - 0.05) * open_k + 0.3 * (1 - open_k)
        sweep = 0.62 * np.maximum(0.0, -np.sin(w)) * open_k + 1.35 * (1 - open_k)
        tail = 0.12 * np.sin(w) - 0.15 * np.clip(acc[:, 1] / 30, -1, 1)
        pos = pos + rot[:, :, 1] * (0.012 * np.sin(w) * c["size"][active])[:, None]

        pop = 0.6 + 0.4 * smoothstep(0.0, 0.16, a_age)
        size = c["size"][active] * pop
        emerge = (1 - smoothstep(0.0, np.where(c["hero"][active], 0.06, 0.16), a_age)) * 0.8
        tint = np.hstack([c["tint"][active], emerge[:, None]])
        s = a_age / c["dur"][active]
        fade = np.where(c["cat"][active] == 3, 1 - smoothstep(0.8, 1.0, s), 1.0)
        extra = np.stack([c["hero"][active].astype(np.float32), fade,
                          np.zeros_like(fade), np.zeros_like(fade)], 1)
        flap = np.stack([shoulder, hand, sweep, tail], 1)
        del real_t
        return _pack(rot, size, pos, flap, tint, extra)

    # --------------------------------------------------------------- feathers
    def feathers_at(self, tau: float) -> np.ndarray:
        f = self.feather
        tt = tau - f["t0"]
        active = np.flatnonzero((tt >= 0) & (tau < f["fade"] + 0.4))
        if len(active) == 0:
            return np.zeros((0, 28), np.float32)
        tt = tt[active]
        k = f["k"][active]
        decay = (1 - np.exp(-k * tt)) / k
        pos = f["p0"][active] + f["v0"][active] * decay[:, None]
        pos[:, 1] -= f["vt"][active] * (tt - decay)
        ramp = np.minimum(1.0, tt * 1.5)
        ph = f["omega"][active] * tt + f["phase"][active]
        pos[:, 0] += f["amp"][active] * np.sin(ph) * ramp
        pos[:, 2] += f["amp"][active] * 0.6 * np.cos(ph) * ramp
        pos[:, 1] += f["amp"][active] * 0.35 * np.abs(np.cos(ph)) * ramp
        tumble = f["tumble"][active] * (1 - np.exp(-1.8 * tt)) / 1.8
        yaw = f["yaw"][active] + f["spin"][active] * tt + tumble * 0.5
        pitch = f["pitch"][active] + 0.35 * np.sin(0.7 * ph) + tumble
        roll = 0.95 * np.sin(ph) * ramp
        rot = _euler(yaw, pitch, roll)
        opacity = np.clip(tt * 20, 0, 1) * (1 - smoothstep(f["fade"][active], f["fade"][active] + 0.4, tau))
        n = len(active)
        zeros = np.zeros(n, np.float32)
        tint = np.zeros((n, 4), np.float32)
        extra = np.stack([zeros, opacity, zeros, zeros], 1)
        return _pack(rot, f["size"][active], pos, np.zeros((n, 4), np.float32), tint, extra)

    # ----------------------------------------------------------------- frame
    def uniforms(self, tau: float, eyes: list[dict] | None, live_plate: bool, flash: bool,
                 wall_time: float) -> dict:
        eye_on = float(smoothstep(*EYE_RAMP, tau))
        u = {
            "u_tau": float(tau),
            "u_ink_lead": INK_LEAD,
            "u_grade": float(smoothstep(0.05, 0.6, tau) * (1 - smoothstep(3.0, 4.6, tau))),
            "u_flash": float(max(_pulse(tau, a, b) * s for a, b, s in FLASHES)) if flash else 0.0,
            "u_eye_on": eye_on,
            "u_eye_morph": float(smoothstep(*MORPH, tau)),
            "u_eye_spin": float(-(2 * math.pi * 1.6 * smoothstep(0.05, 0.62, tau) + 0.35 * tau)),
            "u_live_plate": 1.0 if live_plate else 0.0,
            "u_time": float(wall_time % 100.0),
        }
        shake = math.exp(-max(0.0, tau - BURST[0]) * 5.0) * smoothstep(BURST[0] - 0.02, BURST[0] + 0.03, tau)
        shake *= 1 - smoothstep(BURST[1], BURST[1] + 0.5, tau)
        u["u_shake_x"] = float(0.006 * shake * math.sin(tau * 71.0))
        u["u_shake_y"] = float(0.005 * shake * math.cos(tau * 57.0))
        u["u_chroma"] = float(0.006 * shake)
        eye_arr = np.zeros((2, 4), np.float32)
        lid_arr = np.zeros((2, 4), np.float32)
        lid_h = np.zeros((2, 2), np.float32)
        for i, eye in enumerate((eyes or [])[:2]):
            eye_arr[i] = (*eye["iris"], eye["radius"], 1.0)
            lid_arr[i] = (*eye["center"], eye["half_width"], eye["angle"])
            lid_h[i] = (eye["upper"], eye["lower"])
        u["u_eye"] = eye_arr
        u["u_lid"] = lid_arr
        u["u_lid_h"] = lid_h
        return u

    def render(self, tau: float, direction: float, frame: np.ndarray, mask: np.ndarray,
               dilated: np.ndarray, eyes, live_plate: bool, flash: bool, wall_time: float,
               fps: float) -> np.ndarray:
        r = self.r
        r.upload_frame(frame, mask, dilated)
        shutter = 0.45 / max(fps, 1.0)
        n = r.motion_samples
        if n > 1 and np.any(self.crow["cat"] == 2):
            # Birds skimming the lens move hundreds of pixels per frame: add
            # sub-frames while they are close so the blur stays continuous.
            c = self.crow
            near = (c["cat"] == 2) & (tau >= c["t0"]) & (tau <= c["t0"] + c["dur"])
            if np.any(near) and np.min(self._crow_pos(tau, np.flatnonzero(near))[:, 2]) > -0.55 * self.depth:
                n = max(n, 14)
        subframes = []
        for i in range(n):
            offset = (i / max(n - 1, 1) - 0.5) * shutter if n > 1 else 0.0
            t = tau + offset * direction
            subframes.append((self.crows_at(t, direction), self.feathers_at(t)))
        r.render_birds(subframes)
        return r.composite(self.uniforms(tau, eyes, live_plate, flash, wall_time))
