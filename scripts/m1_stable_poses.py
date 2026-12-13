"""Stable resting poses per HOPE model (trimesh quasi-static), kept if probability >= 2%."""
import json
from pathlib import Path

import numpy as np
import trimesh

from sim2real.bop import NAMES

out = {}
for i, name in enumerate(NAMES, 1):
    m = trimesh.load(f"data/bop/models/obj_{i:06d}.ply", process=False)
    m.apply_scale(1e-3)
    T, p = trimesh.poses.compute_stable_poses(m, n_samples=4, threshold=0.0)
    keep = p >= 0.02
    T, p = T[keep], p[keep] / p[keep].sum()
    rec = []
    for t, q in zip(T, p):
        v = m.vertices @ t[:3, :3].T + t[:3, 3]
        rec.append({"T": t.tolist(), "p": float(q), "zmin": float(v[:, 2].min()),
                    "r_xy": float(np.linalg.norm(v[:, :2] - v[:, :2].mean(0), axis=1).max())})
    out[f"obj_{i:06d}"] = rec
    print(f"{name:18s} {len(p)} poses  top {np.round(p[:4], 2)}")
Path("data/usd/stable_poses.json").write_text(json.dumps(out))
