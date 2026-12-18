"""Procedural, rigged 3D crow and loose-feather meshes.

Everything is built in code (no external model files), in metres, using the
crow's own frame: +Z forward (beak), +Y up, +X towards the bird's left wing.
Real carrion crows are ~0.47 m long with a ~1 m wingspan; the base mesh uses
those proportions and instances scale it.

Vertex layout (11 floats):
    position (3) | normal (3) | uv (2) | bone (1) | material (1) | side (1)

Bones animated in the vertex shader:
    0 body/head (rigid)   1 arm wing (shoulder hinge)   2 hand wing (wrist hinge)
    5 tail (pitch)
Materials:
    0 glossy body plumage   1 contour / secondary / tail feather card
    2 emarginated primary feather card ("finger" feathers)
    3 beak and feet          4 eye
"""

from __future__ import annotations

import math

import numpy as np


SHOULDER = np.array([0.034, 0.028, 0.035], np.float32)
WRIST = np.array([0.235, 0.030, 0.030], np.float32)
TAIL_ROOT = np.array([0.0, 0.006, -0.125], np.float32)

BODY, ARM, HAND, TAIL = 0, 1, 2, 5
M_BODY, M_FEATHER, M_PRIMARY, M_BEAK, M_EYE = 0, 1, 2, 3, 4


class MeshBuilder:
    def __init__(self) -> None:
        self.vertices: list[np.ndarray] = []
        self.indices: list[np.ndarray] = []
        self.count = 0

    def add(self, positions, normals, uvs, bone, material, faces, side=0.0) -> None:
        positions = np.asarray(positions, np.float32).reshape(-1, 3)
        normals = np.asarray(normals, np.float32).reshape(-1, 3)
        uvs = np.asarray(uvs, np.float32).reshape(-1, 2)
        n = len(positions)
        extra = np.empty((n, 3), np.float32)
        extra[:, 0] = bone
        extra[:, 1] = material
        extra[:, 2] = side
        self.vertices.append(np.hstack((positions, normals, uvs, extra)))
        self.indices.append(np.asarray(faces, np.int32).reshape(-1, 3) + self.count)
        self.count += n

    def build(self) -> tuple[np.ndarray, np.ndarray]:
        return (np.ascontiguousarray(np.vstack(self.vertices), np.float32),
                np.ascontiguousarray(np.vstack(self.indices), np.int32))


def _grid_faces(nu: int, nv: int) -> np.ndarray:
    i, j = np.meshgrid(np.arange(nu - 1), np.arange(nv - 1), indexing="ij")
    a = (i * nv + j).ravel()
    b = a + nv
    return np.stack([np.stack([a, b, a + 1], 1), np.stack([a + 1, b, b + 1], 1)], 1).reshape(-1, 3)


def _normalize(v: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    out = v / np.maximum(length, 1e-9)
    if fallback is not None:
        bad = (length[..., 0] < 1e-7)
        out[bad] = fallback[bad]
    return out


def _surface(builder, points, center, bone, material, side=0.0, flip=False):
    """Grid surface with normals from finite differences (radial fallback)."""
    nu, nv = points.shape[:2]
    du = np.gradient(points, axis=0)
    dv = np.gradient(points, axis=1)
    normal = np.cross(du, dv)
    if flip:
        normal = -normal
    radial = _normalize(points - center)
    normal = _normalize(normal, radial)
    # Keep normals pointing outwards for closed shapes.
    outward = np.sign(np.sum(normal * (points - center), axis=-1, keepdims=True))
    outward[outward == 0] = 1
    normal = normal * outward
    u, v = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv), indexing="ij")
    builder.add(points.reshape(-1, 3), normal.reshape(-1, 3),
                np.stack([u, v], -1).reshape(-1, 2), bone, material, _grid_faces(nu, nv), side)


def _body(builder: MeshBuilder) -> None:
    nu, nv = 34, 26
    t = np.linspace(0, 1, nu)[:, None]          # tail -> chest
    a = np.linspace(0, 2 * math.pi, nv)[None, :]
    z = -0.135 + 0.285 * t
    # Teardrop profile: deep chest, slim rump, neck narrows into the head.
    profile = np.sin(np.pi * np.clip(t, 0, 1) ** 0.72) ** 0.78
    profile *= 1.0 - 0.32 * np.clip((t - 0.78) / 0.22, 0, 1) ** 2
    rx = 0.056 * profile
    ry = 0.062 * profile
    y = -0.004 - 0.012 * np.sin(np.pi * t)       # slightly deeper belly
    pts = np.stack(np.broadcast_arrays(rx * np.cos(a), y + ry * np.sin(a), z + 0 * a), -1)
    _surface(builder, pts.astype(np.float32), np.array([0, 0, 0.0], np.float32), BODY, M_BODY)

    # Head: slightly elongated, flat-crowned sphere.
    center = np.array([0.0, 0.042, 0.172], np.float32)
    lat = np.linspace(0, math.pi, 18)[:, None]
    lon = np.linspace(0, 2 * math.pi, 24)[None, :]
    x = 0.042 * np.sin(lat) * np.cos(lon)
    yy = 0.040 * np.cos(lat)
    zz = 0.052 * np.sin(lat) * np.sin(lon)
    yy = np.where(yy > 0.02, 0.02 + (yy - 0.02) * 0.6, yy)  # flatter crown
    pts = np.stack(np.broadcast_arrays(x, yy, zz), -1) + center
    _surface(builder, pts.astype(np.float32), center, BODY, M_BODY)

    # Neck bridge between body and head.
    nu2 = 10
    s = np.linspace(0, 1, nu2)[:, None]
    zc = 0.105 + 0.07 * s
    yc = 0.012 + 0.025 * s
    r = 0.044 - 0.003 * np.sin(np.pi * s)
    pts = np.stack(np.broadcast_arrays(r * np.cos(lon), yc + r * 1.05 * np.sin(lon), zc + 0 * lon), -1)
    _surface(builder, pts.astype(np.float32), np.array([0, 0.03, 0.14], np.float32), BODY, M_BODY)

    # Heavy, slightly arched crow beak.
    nb = 14
    s = np.linspace(0, 1, nb)[:, None]
    base = np.array([0.0, 0.030, 0.200], np.float32)
    length = 0.068
    w = 0.0125 * (1 - s) ** 0.85 + 0.0008
    h = 0.0145 * (1 - s) ** 0.75 + 0.0008
    curve = -0.016 * s ** 2.2
    zz = base[2] + length * s
    pts = np.stack(np.broadcast_arrays(w * np.cos(lon), base[1] + curve + h * np.sin(lon) - 0.003 * s,
                                       zz + 0 * lon), -1)
    _surface(builder, pts.astype(np.float32), np.array([0, 0.028, 0.23], np.float32), BODY, M_BEAK)
    # Nasal bristles: a darker feathered cap over the beak base.
    pts = np.stack(np.broadcast_arrays(w * 1.12 * np.cos(lon), base[1] + curve + h * 1.12 * np.sin(lon),
                                       zz + 0 * lon), -1)[:5]
    _surface(builder, pts.astype(np.float32), np.array([0, 0.03, 0.21], np.float32), BODY, M_BODY)

    # Eyes.
    for sx in (-1.0, 1.0):
        c = np.array([0.031 * sx, 0.048, 0.188], np.float32)
        la = np.linspace(0, math.pi, 8)[:, None]
        lo = np.linspace(0, 2 * math.pi, 10)[None, :]
        r = 0.0068
        pts = np.stack(np.broadcast_arrays(r * np.sin(la) * np.cos(lo), r * np.cos(la),
                                           r * np.sin(la) * np.sin(lo)), -1) + c
        _surface(builder, pts.astype(np.float32), c, BODY, M_EYE)

    # Tucked feet (visible on low-angle passes).
    for sx in (-1.0, 1.0):
        c = np.array([0.018 * sx, -0.05, -0.045], np.float32)
        s = np.linspace(0, 1, 6)[:, None]
        r = 0.0055 * (1 - 0.5 * s)
        pts = np.stack(np.broadcast_arrays(c[0] + r * np.cos(lon), c[1] - 0.004 * s + r * np.sin(lon),
                                           c[2] - 0.05 * s + 0 * lon), -1)
        _surface(builder, pts.astype(np.float32), c + np.array([0, 0, -0.025], np.float32), BODY, M_BEAK)


def _card(builder, root, direction, up, length, width, bend, bone, material, side,
          twist=0.0, segments=6) -> None:
    """Curved feather card: u along the shaft, v across the vane (-1..1)."""
    direction = direction / np.linalg.norm(direction)
    across = np.cross(up, direction)
    across /= np.linalg.norm(across)
    normal = np.cross(direction, across)
    rows_p, rows_n, rows_uv = [], [], []
    for i in range(segments + 1):
        u = i / segments
        # Feathers droop towards the tip and twist slightly along their length.
        center = root + direction * length * u - normal * bend * length * u * u
        ang = twist * u
        acr = across * math.cos(ang) + normal * math.sin(ang)
        nrm = normal * math.cos(ang) - across * math.sin(ang)
        tangent = direction - normal * 2 * bend * u
        nrm = np.cross(tangent, acr)
        nrm /= np.linalg.norm(nrm)
        for v in (-1.0, 1.0):
            rows_p.append(center + acr * (width * 0.5) * v)
            rows_n.append(nrm)
            rows_uv.append((u, v))
    faces = _grid_faces(segments + 1, 2)
    builder.add(np.array(rows_p), np.array(rows_n), np.array(rows_uv), bone, material, faces, side)


def _wing(builder: MeshBuilder, sx: float) -> None:
    """One wing; sx=+1 for the +X wing, -1 mirrors it."""
    m = np.array([sx, 1.0, 1.0], np.float32)
    up = np.array([0, 1.0, 0], np.float32)

    # Arm coverts: a cambered surface from shoulder to wrist.
    nu, nv = 12, 7
    s = np.linspace(0, 1, nu)[:, None]
    c = np.linspace(0, 1, nv)[None, :]
    x = SHOULDER[0] + (WRIST[0] - SHOULDER[0]) * s
    lead = 0.048 - 0.012 * s
    trail = -0.050 + 0.018 * s
    z = lead + (trail - lead) * c
    y = 0.028 + 0.012 * np.sin(np.pi * c) * (1 - 0.4 * s) - 0.006 * s
    pts = np.stack(np.broadcast_arrays(x, y, z), -1) * m
    _surface(builder, pts.astype(np.float32), np.array([0.13 * sx, -0.2, 0.0], np.float32),
             ARM, M_BODY, side=sx)

    # Secondaries along the trailing edge of the arm.
    count = 11
    for k in range(count):
        f = k / (count - 1)
        root = np.array([0.048 + 0.178 * f, 0.026, -0.030 + 0.012 * f], np.float32)
        angle = math.radians(-6 + 16 * f)  # fan slightly outwards
        direction = np.array([math.sin(angle), -0.04, -math.cos(angle)], np.float32)
        length = 0.150 - 0.012 * f
        _card(builder, root * m, direction * m, up, length, 0.064, 0.06, ARM, M_FEATHER, sx,
              twist=0.10 * sx)
    # Lesser coverts overlapping the secondaries' roots (layered look).
    for k in range(9):
        f = k / 8
        root = np.array([0.055 + 0.16 * f, 0.034, 0.0], np.float32)
        direction = np.array([0.05, -0.03, -1.0], np.float32)
        _card(builder, root * m, direction * m, up, 0.075, 0.045, 0.05, ARM, M_FEATHER, sx)

    # Hand coverts.
    nu, nv = 7, 6
    s = np.linspace(0, 1, nu)[:, None]
    c = np.linspace(0, 1, nv)[None, :]
    x = WRIST[0] + 0.085 * s
    lead = 0.034 - 0.030 * s
    trail = -0.040 - 0.004 * s
    z = lead + (trail - lead) * c
    y = 0.030 + 0.009 * np.sin(np.pi * c) - 0.004 * s
    pts = np.stack(np.broadcast_arrays(x, y, z), -1) * m
    _surface(builder, pts.astype(np.float32), np.array([0.27 * sx, -0.2, 0.0], np.float32),
             HAND, M_BODY, side=sx)

    # Primaries: ten fanned flight feathers, the outer six splayed as fingers.
    count = 10
    for k in range(count):
        f = k / (count - 1)
        root = np.array([WRIST[0] + 0.012 + 0.07 * f, 0.029, -0.010 + 0.016 * f], np.float32)
        angle = math.radians(14 + 70 * f ** 0.9)  # inner point back, outer point outwards
        direction = np.array([math.sin(angle), -0.02, -math.cos(angle)], np.float32)
        length = 0.175 + 0.085 * math.sin(math.pi * min(1.0, f * 1.12)) ** 0.8
        if k == count - 1:
            length *= 0.78
        width = 0.060 - 0.012 * f
        material = M_PRIMARY if f > 0.35 else M_FEATHER
        _card(builder, root * m, direction * m, up, length, width, 0.09, HAND, material, sx,
              twist=-0.25 * f * sx)


def _tail(builder: MeshBuilder) -> None:
    up = np.array([0, 1.0, 0], np.float32)
    count = 12
    for k in range(count):
        f = k / (count - 1) * 2 - 1
        angle = math.radians(24 * f)
        direction = np.array([math.sin(angle), -0.05, -math.cos(angle)], np.float32)
        length = 0.20 - 0.025 * abs(f) ** 1.5  # rounded crow tail
        root = TAIL_ROOT + np.array([0.014 * f, 0.002 * (1 - abs(f)), 0.0], np.float32)
        _card(builder, root, direction, up, length, 0.062, 0.03, TAIL, M_FEATHER,
              1.0 if f >= 0 else -1.0)
    # Upper tail coverts.
    for k in range(5):
        f = k / 4 * 2 - 1
        direction = np.array([0.15 * f, 0.02, -1.0], np.float32)
        _card(builder, TAIL_ROOT + np.array([0.01 * f, 0.02, 0.03], np.float32), direction, up,
              0.09, 0.045, 0.02, TAIL, M_FEATHER, 0.0)


def build_crow() -> tuple[np.ndarray, np.ndarray]:
    builder = MeshBuilder()
    _body(builder)
    _wing(builder, 1.0)
    _wing(builder, -1.0)
    _tail(builder)
    return builder.build()


def build_feather() -> tuple[np.ndarray, np.ndarray]:
    """A single loose contour feather, 1 unit long along +Z."""
    builder = MeshBuilder()
    _card(builder, np.array([0, 0, -0.5], np.float32), np.array([0, 0, 1.0], np.float32),
          np.array([0, 1.0, 0], np.float32), 1.0, 0.24, 0.12, BODY, M_FEATHER, 0.0,
          twist=0.35, segments=8)
    return builder.build()


if __name__ == "__main__":
    v, i = build_crow()
    print("crow", v.shape, i.shape)
    v, i = build_feather()
    print("feather", v.shape, i.shape)
