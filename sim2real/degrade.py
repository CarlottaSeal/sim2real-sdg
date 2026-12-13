"""Camera-style image degradations applied after rendering (labels unchanged). numpy + PIL only."""
import io

import numpy as np
from PIL import Image, ImageFilter


def _u(rng, r):
    return float(rng.uniform(r[0], r[1]))


def degrade(img, cfg, rng):
    """img: HxWx3 uint8. Returns (uint8 image, dict of what was applied)."""
    applied = {}
    H, W = img.shape[:2]
    pil = Image.fromarray(img)
    if rng.random() < cfg["downscale_prob"]:
        f = _u(rng, cfg["downscale_factor"])
        pil = pil.resize((max(8, int(W / f)), max(8, int(H / f))), Image.BILINEAR).resize((W, H), Image.BILINEAR)
        applied["downscale"] = round(f, 2)
    if rng.random() < cfg["blur_prob"]:
        s = _u(rng, cfg["blur_sigma_px"])
        pil = pil.filter(ImageFilter.GaussianBlur(s))
        applied["blur"] = round(s, 2)
    x = np.asarray(pil, np.float32) / 255.0
    if rng.random() < cfg["motion_blur_prob"]:
        L = max(2, int(round(_u(rng, cfg["motion_blur_px"]))))
        a = rng.uniform(0, np.pi)
        k = np.zeros((L * 2 + 1, L * 2 + 1), np.float32)
        for t in np.linspace(-L, L, 4 * L + 1):
            k[int(round(L + t * np.sin(a))), int(round(L + t * np.cos(a)))] = 1
        k /= k.sum()
        pad = np.pad(x, ((L, L), (L, L), (0, 0)), mode="edge")
        out = np.zeros_like(x)
        for dy, dx in zip(*np.nonzero(k)):
            out += k[dy, dx] * pad[dy:dy + H, dx:dx + W]
        x = out
        applied["motion_blur"] = L
    wb = cfg["wb_shift"]
    if wb > 0:
        g = 1 + rng.uniform(-wb, wb, 3)
        x = x * g[None, None]
        applied["wb"] = [round(v, 3) for v in g]
    c = _u(rng, cfg["contrast"])
    gm = _u(rng, cfg["gamma"])
    x = np.clip((x - 0.5) * c + 0.5, 0, 1) ** gm
    applied["contrast"], applied["gamma"] = round(c, 3), round(gm, 3)
    n = _u(rng, cfg["noise_std"])
    if n > 0:
        x = x + rng.normal(0, n, x.shape).astype(np.float32)
        applied["noise"] = round(n, 4)
    out = (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)
    q = int(round(_u(rng, cfg["jpeg_quality"])))
    if q < 95:
        buf = io.BytesIO()
        Image.fromarray(out).save(buf, "JPEG", quality=q)
        out = np.asarray(Image.open(buf).convert("RGB"))
        applied["jpeg"] = q
    return out, applied
