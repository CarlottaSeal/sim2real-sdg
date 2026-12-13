"""Run the splat renderer on BOP HOPE val poses and compare with BOP's own bbox_visib / visib_fract."""
import json
from pathlib import Path

import sys

import numpy as np
from PIL import Image

from sim2real.visib import box_iou, modal_boxes, sample_points

root = Path("data/bop")
pts = {i: sample_points(root / f"models/obj_{i:06d}.ply") for i in range(1, 29)}
ious, dvis, worst = [], [], []
for scene in sorted((root / "val").iterdir()):
    gt = json.loads((scene / "scene_gt.json").read_text())
    info = json.loads((scene / "scene_gt_info.json").read_text())
    cam = json.loads((scene / "scene_camera.json").read_text())
    for k in gt:
        K = np.array(cam[k]["cam_K"]).reshape(3, 3)
        objs = []
        for g in gt[k]:
            T = np.eye(4)
            T[:3, :3] = np.array(g["cam_R_m2c"]).reshape(3, 3)
            T[:3, 3] = g["cam_t_m2c"]
            objs.append((pts[g["obj_id"]], T))
        d = None
        if "--depth" in sys.argv:
            d = np.asarray(Image.open(scene / "depth" / f"{int(k):06d}.png"), np.float64) * cam[k]["depth_scale"]
        res = modal_boxes(objs, K, 1920, 1080, depth_img=d)
        for (box, _, vf), inf, g in zip(res, info[k], gt[k]):
            if inf["visib_fract"] <= 0 or box is None:
                continue
            iou = box_iou(box, inf["bbox_visib"])
            ious.append(iou)
            dvis.append(vf - inf["visib_fract"])
            worst.append((iou, scene.name, k, g["obj_id"], round(inf["visib_fract"], 2)))
ious = np.array(ious)
print(f"{len(ious)} boxes  IoU vs bbox_visib: median {np.median(ious):.3f}  p5 {np.percentile(ious, 5):.3f}  "
      f"<0.9: {(ious < 0.9).mean():.1%}  <0.75: {(ious < 0.75).mean():.1%}")
print(f"visib_fract error: median {np.median(dvis):+.3f}  mean |err| {np.mean(np.abs(dvis)):.3f}")
for w in sorted(worst)[:8]:
    print("  worst", w)
