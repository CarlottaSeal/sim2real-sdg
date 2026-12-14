"""Render close tabletop views from a trained 3DGS model, for use as real backgrounds.

Run with the neural-rendering-cuda venv (it has the gaussian-splatting rasterizer):
  python scripts/m4_render_bg.py <model_dir> <out_dir> --n 1500 --seed 0

Cameras: a training camera is moved toward the point the training cameras look at (fraction t), then aimed at a
jittered point near that centre with the scene's up vector. hfov matches the DR config range. Views with holes
(opacity coverage below 0.97) are dropped.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

GS = Path(r"C:\Github\neural-rendering-cuda\third_party\gaussian-splatting")
sys.path.insert(0, str(GS))
from gaussian_renderer import render  # noqa: E402
from scene.cameras import MiniCam  # noqa: E402
from scene.gaussian_model import GaussianModel  # noqa: E402
from utils.graphics_utils import getProjectionMatrix  # noqa: E402

import diff_gaussian_rasterization  # noqa: E402

SEP = getattr(diff_gaussian_rasterization, "SEPARATE_SH", False)
W, H = 640, 480


class Pipe:
    debug = False
    antialiasing = False
    compute_cov3D_python = False
    convert_SHs_python = False


def converge(eyes, fwds):
    """Least-squares point closest to all camera axes."""
    A, b = np.zeros((3, 3)), np.zeros(3)
    for e, f in zip(eyes, fwds):
        P = np.eye(3) - np.outer(f, f)
        A += P
        b += P @ e
    return np.linalg.solve(A, b)


def w2c_look(eye, target, up):
    z = target - eye; z /= np.linalg.norm(z)
    x = np.cross(z, up); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    M = np.eye(4)
    M[:3, :3] = np.stack([x, y, z])
    M[:3, 3] = -M[:3, :3] @ eye
    return M


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hfov", type=float, nargs=2, default=[45, 65])
    ap.add_argument("--t", type=float, nargs=2, default=[0.25, 0.7])
    a = ap.parse_args()

    model, out = Path(a.model), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cams = json.loads((model / "cameras.json").read_text())
    eyes = np.array([c["position"] for c in cams])
    Rc2w = np.array([c["rotation"] for c in cams])  # columns = camera x, y, z in world (OpenCV)
    fwds = Rc2w[:, :, 2]
    up = -Rc2w[:, :, 1].mean(0); up /= np.linalg.norm(up)
    centre = converge(eyes, fwds)
    radius = np.median(np.linalg.norm(eyes - centre, axis=1))

    it = max(int(p.name.split("_")[-1]) for p in (model / "point_cloud").iterdir())
    pc = GaussianModel(3)
    pc.load_ply(str(model / "point_cloud" / f"iteration_{it}" / "point_cloud.ply"))
    black = torch.zeros(3, device="cuda"); white = torch.ones(3, device="cuda")

    rng = np.random.default_rng(a.seed)
    kept, tried, log = 0, 0, []
    with torch.no_grad():
        while kept < a.n and tried < a.n * 5:
            tried += 1
            i = rng.integers(len(cams))
            eye = eyes[i] + rng.uniform(*a.t) * (centre - eyes[i])
            target = centre + rng.normal(0, 0.15 * radius, 3)
            hfov = math.radians(rng.uniform(*a.hfov))
            vfov = 2 * math.atan(math.tan(hfov / 2) * H / W)
            V = torch.tensor(w2c_look(eye, target, up), dtype=torch.float32).T.cuda()
            P = getProjectionMatrix(0.01, 100.0, hfov, vfov).T.cuda()
            cam = MiniCam(W, H, vfov, hfov, 0.01, 100.0, V, V @ P)
            i0 = render(cam, pc, Pipe, black, separate_sh=SEP)["render"].clamp(0, 1)
            i1 = render(cam, pc, Pipe, white, separate_sh=SEP)["render"].clamp(0, 1)
            alpha = 1 - (i1 - i0).mean(0)
            if alpha.mean().item() < 0.97 or (alpha < 0.5).float().mean().item() > 0.01:
                continue
            img = (i0.permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8)
            Image.fromarray(img).save(out / f"{kept:05d}.jpg", quality=92)
            log.append({"i": kept, "src_cam": int(i), "hfov": math.degrees(hfov)})
            kept += 1
    (out / "views.json").write_text(json.dumps({"kept": kept, "tried": tried, "views": log}))
    print(f"{model.name}: kept {kept}/{tried}")
