"""Procedurally synthesised soundtrack, timed to the effect timeline.

Generated once into ``cache/`` as WAV and played asynchronously with
``winsound`` on Windows and the pygame mixer on macOS/Linux. Drop your own ``assets/disappear.wav``
or ``assets/appear.wav`` to override either track.
"""

from __future__ import annotations

import os
import sys
import wave
from pathlib import Path

import numpy as np

try:
    from .effect import APPEAR_SPEED, BURST, TOTAL
except ImportError:
    from effect import APPEAR_SPEED, BURST, TOTAL

SR = 44100
HERE = Path(__file__).resolve().parent
# In the EXE the bundle folder is temporary: keep generated audio per user.
CACHE = (Path(os.environ.get("LOCALAPPDATA", Path.home())) / "ItachiCam" / "cache"
         if getattr(sys, "frozen", False) else HERE / "cache")
ASSETS = HERE / "assets"
VERSION = 3


def _filter(x: np.ndarray, gain) -> np.ndarray:
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(len(x), 1 / SR)
    return np.fft.irfft(spec * gain(freqs), len(x))


def _band(lo: float, hi: float, order: float = 2.0):
    def gain(f):
        f = np.maximum(f, 1.0)
        return 1 / np.sqrt(1 + (lo / f) ** (2 * order)) / np.sqrt(1 + (f / hi) ** (2 * order))
    return gain


def _env(n: int, attack: float, release: float) -> np.ndarray:
    t = np.arange(n) / SR
    dur = n / SR
    a = np.clip(t / max(attack, 1e-4), 0, 1)
    r = np.clip((dur - t) / max(release, 1e-4), 0, 1)
    return a * a * (3 - 2 * a) * r ** 1.5


def caw(rng, f0: float = 540.0, dur: float = 0.42) -> np.ndarray:
    """A harsh, nasal crow 'kraaa': rough pulse source through beak formants."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    contour = f0 * (1 + 0.08 * np.clip(t / 0.05, 0, 1)) * (1 - 0.20 * t / dur)
    wobble = _filter(rng.normal(0, 1, n), _band(1, 18))
    contour *= 1 + 0.025 * wobble / (np.std(wobble) + 1e-9)
    phase = np.cumsum(contour) / SR
    src = 2 * (phase % 1.0) - 1
    src = np.tanh(3.0 * src) + 0.6 * np.sign(np.sin(2 * np.pi * phase)) * 0.4
    growl = 1 + 0.6 * np.sin(2 * np.pi * rng.uniform(70, 95) * t)        # vocal roughness
    src = src * growl + rng.normal(0, 0.35, n)
    formants = np.array([1150, 1750, 2650, 3550]) * rng.uniform(0.92, 1.08)
    widths = np.array([170, 230, 320, 420])
    amps = np.array([1.0, 0.85, 0.55, 0.3])

    def gain(f):
        g = 0.04 + sum(a * np.exp(-0.5 * ((f - F) / B) ** 2) for F, B, a in zip(formants, widths, amps))
        return g * (f > 300)

    out = _filter(src, gain) * _env(n, 0.018, dur * 0.45)
    return out / (np.abs(out).max() + 1e-9)


def flap_grain(rng) -> np.ndarray:
    n = int(0.045 * SR)
    t = np.arange(n) / SR
    env = (1 - np.exp(-t / 0.003)) * np.exp(-t / 0.012)
    return _filter(rng.normal(0, 1, n), _band(220, 2600, 1.5)) * env


def whoosh(rng, dur: float, rise: float, fall: float, bright: float = 1.0) -> np.ndarray:
    n = int(dur * SR)
    noise = rng.normal(0, 1, n)
    low = _filter(noise, _band(90, 700))
    high = _filter(noise, _band(600, 5200 * bright))
    t = np.arange(n) / SR
    peak = rise
    shape = np.where(t < peak, (t / peak) ** 2.2, np.exp(-(t - peak) / fall))
    mix = np.clip(shape, 0, 1)
    out = (low * (0.6 + 0.4 * (1 - mix)) + high * mix) * shape
    return out / (np.abs(out).max() + 1e-9)


def boom(rng, dur: float = 1.4) -> np.ndarray:
    n = int(dur * SR)
    t = np.arange(n) / SR
    freq = 38 + 42 * np.exp(-t / 0.12)
    body = np.sin(2 * np.pi * np.cumsum(freq) / SR) * np.exp(-t / 0.45)
    thud = _filter(rng.normal(0, 1, n), _band(30, 400)) * np.exp(-t / 0.06)
    out = body + 0.5 * thud / (np.abs(thud).max() + 1e-9)
    return out / (np.abs(out).max() + 1e-9)


def shing(rng, dur: float = 1.6, base: float = 1320.0) -> np.ndarray:
    n = int(dur * SR)
    t = np.arange(n) / SR
    out = np.zeros(n)
    for ratio, decay, amp in ((1.0, 0.9, 1.0), (1.5, 0.7, 0.6), (2.25, 0.55, 0.45),
                              (3.14, 0.4, 0.3), (4.24, 0.3, 0.2)):
        vib = 1 + 0.003 * np.sin(2 * np.pi * 5.5 * t)
        out += amp * np.sin(2 * np.pi * base * ratio * vib * t + rng.uniform(0, 6)) * np.exp(-t / decay)
    swell = _filter(rng.normal(0, 1, n), _band(3000, 12000)) * np.exp(-t / 0.05)
    out = out * (1 - np.exp(-t / 0.004)) + 0.35 * swell / (np.abs(swell).max() + 1e-9)
    return out / (np.abs(out).max() + 1e-9)


def reverb(stereo: np.ndarray, rng, mix: float = 0.25, length: float = 1.3) -> np.ndarray:
    n = int(length * SR)
    t = np.arange(n) / SR
    out = stereo.copy()
    for ch in range(2):
        ir = rng.normal(0, 1, n) * np.exp(-t / 0.32)
        ir = _filter(ir, _band(120, 6000))
        ir /= np.sqrt(np.sum(ir ** 2)) + 1e-9
        size = len(stereo) + n
        wet = np.fft.irfft(np.fft.rfft(stereo[:, ch], size) * np.fft.rfft(ir, size), size)[: len(stereo)]
        out[:, ch] += wet * mix
    return out


class Mixer:
    def __init__(self, dur: float) -> None:
        self.buf = np.zeros((int(dur * SR) + SR, 2))

    def add(self, clip: np.ndarray, at: float, gain: float = 1.0, pan: float = 0.0) -> None:
        start = int(max(0.0, at) * SR)
        clip = clip[: max(0, len(self.buf) - start)]
        left = np.cos((pan + 1) * np.pi / 4)
        right = np.sin((pan + 1) * np.pi / 4)
        self.buf[start:start + len(clip), 0] += clip * gain * left * 1.41
        self.buf[start:start + len(clip), 1] += clip * gain * right * 1.41

    def flutter(self, rng, start: float, end: float, birds: int, gain: float, converge: bool = False) -> None:
        grain = flap_grain(rng)
        span = end - start
        for _ in range(birds):
            rate = rng.uniform(5.0, 7.8)
            b0 = start + rng.uniform(0, span * 0.45)
            b1 = b0 + rng.uniform(0.5, span * 0.8)
            pan = rng.uniform(-1, 1)
            t = b0
            while t < min(b1, end):
                pos = (t - start) / span
                level = (pos if converge else 1 - pos) ** 0.8 * rng.uniform(0.5, 1.0)
                self.add(grain, t, gain * level, pan * (1 - pos if converge else pos))
                t += 1 / rate * rng.uniform(0.9, 1.1)

    def render(self, rng) -> np.ndarray:
        out = reverb(self.buf, rng)
        peak = np.abs(out).max() + 1e-9
        return np.tanh(out / peak * 1.4) * 0.92


def disappear_track(rng) -> np.ndarray:
    m = Mixer(TOTAL + 0.5)
    m.add(shing(rng), 0.05, 0.55)
    m.add(boom(rng, 0.6), 0.60, 0.35)                    # Tsukuyomi strobe
    m.add(whoosh(rng, 1.6, BURST[0] - 0.45, 0.35), 0.45, 0.8)
    m.add(boom(rng), BURST[0], 1.0)
    m.flutter(rng, BURST[0] - 0.02, 3.2, 46, 0.55)
    m.add(whoosh(rng, 1.4, 0.06, 0.5, 1.3), BURST[0] + 0.05, 0.55, -0.3)
    for at, f0, pan, gain in ((1.05, 520, -0.6, 0.85), (1.32, 610, 0.55, 0.8), (1.52, 600, 0.6, 0.6),
                              (1.85, 470, 0.0, 0.55), (2.35, 560, 0.8, 0.35), (2.9, 500, -0.8, 0.25)):
        m.add(caw(rng, f0, rng.uniform(0.33, 0.5)), at, gain, pan)
    return m.render(rng)


def appear_track(rng) -> np.ndarray:
    dur = TOTAL / APPEAR_SPEED

    def real(tau: float) -> float:
        return (TOTAL - tau) / APPEAR_SPEED

    m = Mixer(dur + 0.5)
    m.add(whoosh(rng, real(BURST[0]) + 0.1, real(BURST[0]) - 0.05, 0.1, 0.8), 0.0, 0.45)
    m.flutter(rng, real(3.4), real(BURST[0]) + 0.05, 46, 0.55, converge=True)
    for tau, f0, pan, gain in ((2.6, 500, 0.7, 0.35), (2.0, 560, -0.6, 0.55), (1.45, 600, 0.3, 0.75)):
        m.add(caw(rng, f0, rng.uniform(0.33, 0.45)), real(tau), gain, pan)
    rev = whoosh(rng, 0.9, 0.85, 0.05)
    m.add(rev, real(BURST[0]) - 0.85, 0.8)
    m.add(boom(rng), real(BURST[0]) + 0.02, 0.9)
    m.add(shing(rng, 1.4, 990.0), real(0.62), 0.4)
    return m.render(rng)


def _write(path: Path, stereo: np.ndarray) -> None:
    pcm = (np.clip(stereo, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def ensure_tracks() -> dict[str, Path]:
    CACHE.mkdir(parents=True, exist_ok=True)
    tracks = {}
    for name, builder in (("disappear", disappear_track), ("appear", appear_track)):
        custom = ASSETS / f"{name}.wav"
        if custom.is_file():
            tracks[name] = custom
            continue
        path = CACHE / f"{name}_v{VERSION}.wav"
        if not path.is_file():
            _write(path, builder(np.random.default_rng(20 + len(name))))
        tracks[name] = path
    return tracks


class SoundPlayer:
    """``available`` says whether sound can play here; ``enabled`` is the mute switch."""

    def __init__(self, enabled: bool = True) -> None:
        self.available = False
        self.enabled = False
        self.tracks: dict[str, Path] = {}
        self.mixer = None
        self.sounds = {}
        self.owns_mixer = False
        if not enabled:
            return
        self.tracks = ensure_tracks()
        if sys.platform == "win32":
            self.available = True
        else:
            try:
                os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
                from pygame import mixer
                self.owns_mixer = mixer.get_init() is None
                if self.owns_mixer:
                    mixer.init(frequency=SR, size=-16, channels=2, buffer=512)
                self.sounds = {name: mixer.Sound(str(path)) for name, path in self.tracks.items()}
                self.mixer = mixer
                self.available = True
            except Exception as error:  # noqa: BLE001 - the effect runs without sound
                print(f"[Audio] Sound disabled: {error}")
                self.close()
        self.enabled = self.available

    def play(self, name: str) -> None:
        if not self.enabled or name not in self.tracks:
            return
        if self.mixer is not None:
            self.stop()
            self.sounds[name].play()
            return
        import winsound
        winsound.PlaySound(str(self.tracks[name]),
                           winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)

    def stop(self) -> None:
        if self.mixer is not None:
            for sound in self.sounds.values():
                sound.stop()
        elif self.available:
            import winsound
            winsound.PlaySound(None, winsound.SND_PURGE)

    def close(self) -> None:
        if self.mixer is not None:
            self.stop()
        if self.owns_mixer and self.mixer is not None:
            self.mixer.quit()
        self.mixer, self.sounds, self.owns_mixer = None, {}, False


if __name__ == "__main__":
    import time
    t = time.perf_counter()
    for p in CACHE.glob("*.wav"):
        p.unlink()
    print(ensure_tracks(), f"{time.perf_counter() - t:.2f}s")
