import os

import numpy as np
import soundfile as sf
from scipy.ndimage import gaussian_filter1d

SR = 22050


def _resonator(x, f, bw):
    r = np.exp(-np.pi * bw / SR)
    theta = 2 * np.pi * f / SR
    b = np.array([1 - r])
    a = np.array([1.0, -2 * r * np.cos(theta), r * r])
    from scipy.signal import lfilter
    return lfilter(b, a, x)


def _syllable_env(dur, rng):
    n = int(dur * SR)
    env = np.zeros(n)
    t = 0.0
    while t < dur:
        sl = min(rng.uniform(0.18, 0.42), dur - t)
        if sl <= 0.02:
            break
        i0, i1 = int(t * SR), int((t + sl) * SR)
        m = i1 - i0
        tt = np.linspace(0, 1, max(m, 2))
        shape = np.clip(np.minimum(tt * 8, (1 - tt) * 4), 0, 1) ** 0.8
        env[i0:i1] = np.maximum(env[i0:i1], shape * rng.uniform(0.6, 1.0))
        t += sl + rng.uniform(0.03, 0.16)
    return env


def make_voice(path, f0_base, f0_drift, formants, breath=0.006, jitter=0.01,
               vibrato_depth=0.015, seed=1, dur=5.0):
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    t = np.arange(n) / SR

    drift = np.cumsum(rng.normal(0, 1, n))
    drift = gaussian_filter1d(drift, sigma=int(0.8 * SR))
    drift = drift / (np.max(np.abs(drift)) + 1e-9) * f0_drift

    vib_phase = rng.uniform(0, 2 * np.pi)
    j = gaussian_filter1d(rng.normal(0, 1, n), sigma=int(0.04 * SR))
    micro_jitter = j / (np.std(j) + 1e-9) * jitter * f0_base

    inst_f0 = f0_base + drift + vibrato_depth * f0_base * np.sin(2 * np.pi * 5.3 * t + vib_phase)
    inst_f0 += micro_jitter
    phase = 2 * np.pi * np.cumsum(inst_f0) / SR
    source = ((phase / (2 * np.pi)) % 1.0) * 2 - 1
    source = np.sign(source) * (np.abs(source) ** 0.35)

    y = source.copy()
    for fi, bw in zip(formants, [80, 110, 150, 220]):
        y = _resonator(y, fi, bw)
    y = np.append(y[1:] - 0.95 * y[:-1], 0)

    noise = rng.normal(0, 1, n)
    for fi, bw in zip(formants[:2], [300, 400]):
        noise = _resonator(noise, fi, bw)
    y = y / (np.max(np.abs(y)) + 1e-9) + noise * breath

    env = _syllable_env(dur, rng)
    y = y * env
    fade = int(0.05 * SR)
    y[:fade] *= np.linspace(0, 1, fade)
    y[-fade:] *= np.linspace(1, 0, fade)
    y = 0.35 * y / (np.max(np.abs(y)) + 1e-9)

    sf.write(path, y.astype(np.float32), SR)
    print(f"生成 {path}：f0≈{f0_base}Hz, F={list(map(int, formants))}, breath={breath}")


def main():
    out = os.path.join(os.path.dirname(__file__), "test_audio")
    os.makedirs(out, exist_ok=True)

    make_voice(os.path.join(out, "male_real.wav"), 118, 10, [480, 1420, 2520, 3400],
               breath=0.004, jitter=0.012, seed=11)
    make_voice(os.path.join(out, "female_real.wav"), 212, 14, [555, 1660, 2900, 3980],
               breath=0.007, jitter=0.015, seed=22)
    make_voice(os.path.join(out, "fake_female_mtf.wav"), 228, 20, [505, 1500, 2560, 3460],
               breath=0.02, jitter=0.03, vibrato_depth=0.03, seed=33)
    make_voice(os.path.join(out, "fake_male_ftm.wav"), 100, 8, [550, 1640, 2860, 3930],
               breath=0.008, jitter=0.025, seed=44)


if __name__ == "__main__":
    main()
