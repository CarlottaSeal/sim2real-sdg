import json
from pathlib import Path
import numpy as np
from PIL import Image
from sim2real.visib import sample_points

root = Path("data/hope_video_dl/hope_video"); md = Path("data/hope_video_dl/meshes/eval")
pts = {}
for scene in sorted(root.iterdir()):
    ratios, diffs = [], []
    for jf in sorted(scene.glob("[0-9][0-9][0-9][0-9].json"))[::20]:
        d = json.loads(jf.read_text()); K = np.array(d["camera"]["intrinsics"])
        dep = np.asarray(Image.open(jf.with_name(jf.stem + "_depth.png")), np.float64) / 10
        for o in d["objects"]:
            if o["class"] not in pts: pts[o["class"]] = sample_points(md / f"{o['class']}.obj", 20000)
            T = np.array(o["pose"]); pc = pts[o["class"]] @ T[:3, :3].T + T[:3, 3]
            uv = (pc[:, :2] / pc[:, 2:]) @ K[:2, :2].T + K[:2, 2]
            u, v = uv[:, 0].astype(int), uv[:, 1].astype(int)
            ok = (u >= 0) & (u < 640) & (v >= 0) & (v < 480)
            m = dep[v[ok], u[ok]]; z = pc[ok, 2]; g = m > 0
            if g.sum() < 50: continue
            ratios.append(np.median(m[g] / z[g])); diffs.append(np.percentile(z[g] - m[g], 10))
    print(scene.name, f"meas/rendered median {np.median(ratios):.3f}  p10(z-meas) {np.median(diffs):+.2f} cm")
