"""Procedural textures for the table and distractors: smooth noise, wood grain, stripes, checker, speckle."""
from pathlib import Path

import numpy as np
from PIL import Image

N, S = 96, 512
out = Path("data/textures"); out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)
yy, xx = np.mgrid[0:S, 0:S] / S


def noise(octaves=4):
    acc = np.zeros((S, S))
    for o in range(octaves):
        k = 4 * 2 ** o
        g = rng.random((k + 1, k + 1))
        img = np.asarray(Image.fromarray((g * 255).astype(np.uint8)).resize((S, S), Image.BICUBIC), float) / 255
        acc += img / 2 ** o
    return (acc - acc.min()) / (np.ptp(acc) + 1e-9)


def palette():
    c = rng.random((2, 3))
    if rng.random() < 0.5:
        c = c * 0.5 + rng.random() * 0.5
    return c


for i in range(N):
    kind = i % 5
    c0, c1 = palette()
    if kind == 0:
        t = noise()
    elif kind == 1:
        t = 0.5 + 0.5 * np.sin((xx * rng.uniform(20, 60) + noise(3) * rng.uniform(3, 10)) * np.pi)
    elif kind == 2:
        a = rng.uniform(0, np.pi)
        t = (np.sin((np.cos(a) * xx + np.sin(a) * yy) * rng.uniform(10, 80) * np.pi) > 0).astype(float)
    elif kind == 3:
        k = rng.integers(4, 24)
        t = ((np.floor(xx * k) + np.floor(yy * k)) % 2).astype(float)
    else:
        t = noise(2) * 0.5 + (rng.random((S, S)) > 0.97) * 0.5
    img = c0[None, None] * (1 - t[..., None]) + c1[None, None] * t[..., None]
    Image.fromarray((img * 255).clip(0, 255).astype(np.uint8)).save(out / f"tex_{i:03d}.png")
print(N, "textures")
