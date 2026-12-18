"""Off-screen OpenGL renderer: 3D crows, feathers, motion blur and compositing."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import moderngl
import numpy as np

try:
    from .crow_mesh import build_crow, build_feather
except ImportError:
    from crow_mesh import build_crow, build_feather
try:
    from .shaders import ACCUM_FS, COMPOSITE_FS, CROW_FS, CROW_VS, QUAD_VS
except ImportError:
    from shaders import ACCUM_FS, COMPOSITE_FS, CROW_FS, CROW_VS, QUAD_VS

INSTANCE_FLOATS = 28  # model (16) + flap (4) + tint (4) + extra (4)


@dataclass
class Camera:
    """Pinhole camera matching the webcam: eye at origin looking down -Z."""

    width: int
    height: int
    fov_y_deg: float = 46.0
    near: float = 0.03
    far: float = 60.0

    @property
    def tan_y(self) -> float:
        return math.tan(math.radians(self.fov_y_deg) * 0.5)

    @property
    def tan_x(self) -> float:
        return self.tan_y * self.width / self.height

    def projection(self) -> np.ndarray:
        f = 1.0 / self.tan_y
        aspect = self.width / self.height
        n, fa = self.near, self.far
        proj = np.array([
            [f / aspect, 0, 0, 0],
            [0, f, 0, 0],
            [0, 0, (fa + n) / (n - fa), 2 * fa * n / (n - fa)],
            [0, 0, -1, 0],
        ], np.float32)
        # Image rows run top-down; flipping Y makes glReadPixels return them
        # in that order with no extra copy.
        proj[1] *= -1
        return proj

    def unproject(self, px: np.ndarray, py: np.ndarray, depth: np.ndarray) -> np.ndarray:
        x = ((px + 0.5) / self.width * 2 - 1) * self.tan_x * depth
        y = -((py + 0.5) / self.height * 2 - 1) * self.tan_y * depth
        return np.stack([x, y, -depth], -1).astype(np.float32)

    def project(self, points: np.ndarray) -> np.ndarray:
        z = np.maximum(-points[..., 2], 1e-4)
        px = (points[..., 0] / (z * self.tan_x) + 1) * 0.5 * self.width
        py = (-points[..., 1] / (z * self.tan_y) + 1) * 0.5 * self.height
        return np.stack([px, py], -1)


def make_noise(size: int = 512, seed: int = 9) -> np.ndarray:
    """Tiling RG noise: r = fbm blobs, g = feather-like directional streaks."""
    rng = np.random.default_rng(seed)
    fbm = np.zeros((size, size), np.float32)
    amp = 1.0
    for octave in range(6):
        cells = 4 * 2 ** octave
        layer = rng.random((cells, cells)).astype(np.float32)
        layer = np.tile(layer, (3, 3))
        layer = cv2.resize(layer, (size * 3, size * 3), interpolation=cv2.INTER_CUBIC)[size:2 * size, size:2 * size]
        fbm += layer * amp
        amp *= 0.55
    fbm = (fbm - fbm.min()) / (np.ptp(fbm) + 1e-6)
    streak = rng.random((size, size)).astype(np.float32)
    streak = np.tile(streak, (3, 3))
    kernel = cv2.getGaussianKernel(41, 12)
    streak = cv2.filter2D(streak, -1, kernel @ np.ones((1, 3), np.float32) / 3)  # vertical smear
    streak = cv2.GaussianBlur(streak, (0, 0), 1.6)[size:2 * size, size:2 * size]
    streak = (streak - streak.min()) / (np.ptp(streak) + 1e-6)
    streak = np.clip((streak - 0.5) * 1.8 + 0.5, 0, 1) * 0.6 + fbm * 0.4
    return np.dstack([fbm, streak]).astype(np.float32)


class Renderer:
    def __init__(self, width: int, height: int, supersample: int = 2, msaa: int = 4,
                 motion_samples: int = 4) -> None:
        self.width, self.height = width, height
        self.ss = max(1, int(supersample))
        self.motion_samples = max(1, int(motion_samples))
        self.camera = Camera(width, height)
        self.ctx = moderngl.create_standalone_context(require=330)
        ctx = self.ctx
        samples = min(msaa, ctx.max_samples)

        self.crow_prog = ctx.program(vertex_shader=CROW_VS, fragment_shader=CROW_FS)
        self.accum_prog = ctx.program(vertex_shader=QUAD_VS, fragment_shader=ACCUM_FS)
        self.comp_prog = ctx.program(vertex_shader=QUAD_VS, fragment_shader=COMPOSITE_FS)

        quad = np.array([-1, -1, 1, -1, -1, 1, 1, 1], np.float32)
        self.quad_vbo = ctx.buffer(quad.tobytes())
        self.accum_vao = ctx.vertex_array(self.accum_prog, [(self.quad_vbo, "2f", "in_pos")])
        self.comp_vao = ctx.vertex_array(self.comp_prog, [(self.quad_vbo, "2f", "in_pos")])

        self.instance_capacity = 1024
        self.meshes = {}
        for name, (verts, idx) in (("crow", build_crow()), ("feather", build_feather())):
            vbo = ctx.buffer(verts.tobytes())
            ibo = ctx.buffer(idx.tobytes())
            inst = ctx.buffer(reserve=self.instance_capacity * INSTANCE_FLOATS * 4, dynamic=True)
            vao = ctx.vertex_array(self.crow_prog, [
                (vbo, "3f 3f 2f 3f", "in_pos", "in_nrm", "in_uv", "in_info"),
                (inst, "4f 4f 4f 4f 4f 4f 4f/i", "i_m0", "i_m1", "i_m2", "i_m3",
                 "i_flap", "i_tint", "i_extra"),
            ], index_buffer=ibo)
            self.meshes[name] = (vao, inst)

        sw, sh = width * self.ss, height * self.ss
        self.msaa_fbo = ctx.framebuffer(
            color_attachments=[ctx.renderbuffer((sw, sh), 4, samples=samples)],
            depth_attachment=ctx.depth_renderbuffer((sw, sh), samples=samples))
        self.resolve_tex = ctx.texture((sw, sh), 4)
        self.resolve_fbo = ctx.framebuffer(color_attachments=[self.resolve_tex])
        self.accum_tex = ctx.texture((sw, sh), 4, dtype="f2")
        self.accum_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.accum_fbo = ctx.framebuffer(color_attachments=[self.accum_tex])
        self.out_tex = ctx.texture((width, height), 4)
        self.out_fbo = ctx.framebuffer(color_attachments=[self.out_tex])

        def tex(components, dtype="f1"):
            t = ctx.texture((width, height), components, dtype=dtype)
            t.filter = (moderngl.LINEAR, moderngl.LINEAR)
            t.repeat_x = t.repeat_y = False
            return t

        self.cam_tex = tex(3)
        self.plate_tex = tex(3)
        self.mask_tex = tex(2)
        self.release_tex = tex(1, "f4")
        self.env_tex = ctx.texture((96, 54), 3)
        self.env_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        noise = make_noise()
        self.noise_tex = ctx.texture(noise.shape[1::-1], 2, noise.tobytes(), dtype="f4")
        self.noise_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.noise_tex.build_mipmaps()
        self.noise_tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)

        self.crow_prog["u_proj"].write(self.camera.projection().T.copy().tobytes())
        self.crow_prog["u_res"].value = (float(sw), float(sh))
        self.crow_prog["u_env"].value = 0
        self.crow_prog["u_sheen"].value = 1.0
        self.set_lighting(np.array([0.5, 0.5, 0.5], np.float32))
        for name, unit in (("u_cam", 0), ("u_plate", 1), ("u_mask", 2), ("u_release", 3),
                           ("u_birds", 4), ("u_noise", 5)):
            self.comp_prog[name].value = unit
        self.comp_prog["u_res"].value = (float(width), float(height))
        self.comp_prog["u_plate_gain"].value = (1.0, 1.0, 1.0)
        self.plate_small = None
        self.plate_gain = None
        self.accum_prog["u_tex"].value = 0

    # ------------------------------------------------------------------ inputs
    def set_lighting(self, plate_bgr_mean_top: np.ndarray, plate_bgr_mean_bottom=None) -> None:
        top = np.asarray(plate_bgr_mean_top, np.float32)[::-1]
        bottom = top if plate_bgr_mean_bottom is None else np.asarray(plate_bgr_mean_bottom, np.float32)[::-1]
        key = np.clip(top * 1.6 + 0.25, 0.4, 1.4)
        self.crow_prog["u_light_dir"].value = (-0.35, 0.85, 0.45)
        self.crow_prog["u_light_col"].value = tuple(float(v) for v in key)
        self.crow_prog["u_sky"].value = tuple(float(v) for v in top * 0.9)
        self.crow_prog["u_ground"].value = tuple(float(v) for v in bottom * 0.5)

    def upload_plate(self, plate_bgr: np.ndarray) -> None:
        self.plate_tex.write(np.ascontiguousarray(plate_bgr).tobytes())
        small = cv2.resize(plate_bgr, (96, 54), interpolation=cv2.INTER_AREA)
        self.plate_small = small.astype(np.float32)
        self.plate_gain = None
        small = cv2.GaussianBlur(small, (0, 0), 3)
        self.env_tex.write(np.ascontiguousarray(small[:, :, ::-1]).tobytes())
        f = plate_bgr.astype(np.float32) / 255.0
        h = f.shape[0]
        self.set_lighting(f[: h // 2].mean((0, 1)), f[h // 2:].mean((0, 1)))

    def upload_frame(self, frame_bgr: np.ndarray, mask: np.ndarray, dilated: np.ndarray) -> None:
        self.cam_tex.write(np.ascontiguousarray(frame_bgr).tobytes())
        packed = np.dstack((np.clip(mask, 0, 1), np.clip(dilated, 0, 1)))
        self.mask_tex.write(np.ascontiguousarray((packed * 255).astype(np.uint8)).tobytes())
        # Auto-exposure and white balance may change when a person steps in.
        # Match the clean plate from room pixels away from the moving silhouette.
        if self.plate_small is not None:
            live = cv2.resize(frame_bgr, (96, 54), interpolation=cv2.INTER_AREA).astype(np.float32)
            near = cv2.resize(dilated, (96, 54), interpolation=cv2.INTER_AREA)
            near = cv2.dilate(near, np.ones((5, 5), np.uint8))
            usable = (near < 0.02) & (self.plate_small.min(axis=2) > 24) & (live.max(axis=2) < 245)
            if usable.sum() >= 500:
                gain = np.clip(np.median(live[usable] / self.plate_small[usable], axis=0), 0.8, 1.25)
                self.plate_gain = gain if self.plate_gain is None else 0.85 * self.plate_gain + 0.15 * gain
            gain = self.plate_gain if self.plate_gain is not None else np.ones(3)
            self.comp_prog["u_plate_gain"].value = tuple(float(v) for v in gain[::-1])

    def upload_release(self, release: np.ndarray) -> None:
        self.release_tex.write(np.ascontiguousarray(release.astype(np.float32)).tobytes())

    # ------------------------------------------------------------------ render
    def _draw_instances(self, name: str, data: np.ndarray) -> None:
        if data is None or len(data) == 0:
            return
        vao, inst = self.meshes[name]
        count = len(data)
        if count > self.instance_capacity:
            data = data[: self.instance_capacity]
            count = self.instance_capacity
        inst.write(np.ascontiguousarray(data, np.float32).tobytes())
        vao.render(moderngl.TRIANGLES, instances=count)

    def render_birds(self, subframes: list[tuple[np.ndarray, np.ndarray]]) -> bool:
        """Accumulate motion-blurred crows+feathers. Returns False if empty."""
        ctx = self.ctx
        self.accum_fbo.use()
        ctx.clear(0, 0, 0, 0)
        if not any(len(c) or len(f) for c, f in subframes):
            return False
        weight = 1.0 / len(subframes)
        for crows, feathers in subframes:
            self.msaa_fbo.use()
            ctx.clear(0, 0, 0, 0, depth=1.0)
            ctx.enable(moderngl.DEPTH_TEST | moderngl.BLEND)
            ctx.disable(moderngl.CULL_FACE)
            ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
            self.env_tex.use(0)
            self._draw_instances("crow", crows)
            self._draw_instances("feather", feathers)
            ctx.copy_framebuffer(self.resolve_fbo, self.msaa_fbo)
            self.accum_fbo.use()
            ctx.disable(moderngl.DEPTH_TEST)
            ctx.enable(moderngl.BLEND)
            ctx.blend_func = moderngl.ONE, moderngl.ONE
            self.resolve_tex.use(0)
            self.accum_prog["u_weight"].value = weight
            self.accum_vao.render(moderngl.TRIANGLE_STRIP)
        ctx.disable(moderngl.BLEND)
        return True

    def composite(self, uniforms: dict) -> np.ndarray:
        ctx = self.ctx
        self.out_fbo.use()
        ctx.disable(moderngl.DEPTH_TEST | moderngl.BLEND)
        self.cam_tex.use(0)
        self.plate_tex.use(1)
        self.mask_tex.use(2)
        self.release_tex.use(3)
        self.accum_tex.use(4)
        self.noise_tex.use(5)
        prog = self.comp_prog
        for key, value in uniforms.items():
            if key in prog:
                member = prog[key]
                if isinstance(value, np.ndarray):
                    member.write(np.ascontiguousarray(value, np.float32).tobytes())
                else:
                    member.value = value
        self.comp_vao.render(moderngl.TRIANGLE_STRIP)
        data = self.out_fbo.read(components=3, alignment=1)
        error = ctx.error
        if error != "GL_NO_ERROR":
            raise RuntimeError(f"Itachi rendering failed: {error}")
        return np.frombuffer(data, np.uint8).reshape(self.height, self.width, 3)

    def close(self) -> None:
        try:
            self.ctx.release()
        except Exception:
            pass
