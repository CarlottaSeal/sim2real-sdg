"""Distribution summaries shared by the synthetic training set and the dev labels."""
import json
from pathlib import Path

import numpy as np

VIS = [("0.1-0.3", 0.1, 0.3), ("0.3-0.6", 0.3, 0.6), ("0.6-0.9", 0.6, 0.9), ("0.9-1", 0.9, 1.01)]
SIZE = [("<48", 0, 48), ("48-96", 48, 96), ("96-192", 96, 192), (">=192", 192, 1e9)]


def _summ(vis, size, per_img):
    vis, size = np.asarray(vis), np.asarray(size)
    frac = lambda m: round(float(m.mean()), 3)
    return {"boxes_per_image": round(float(np.mean(per_img)), 2),
            "visibility_fraction": {k: frac((vis >= a) & (vis < b)) for k, a, b in VIS},
            "box_size_px_fraction": {k: frac((size >= a) & (size < b)) for k, a, b in SIZE}}


def synthetic(syn_dir, min_visib=0.1):
    vis, size, per = [], [], []
    for line in (Path(syn_dir) / "boxes.jsonl").read_text().splitlines():
        b = [x for x in json.loads(line)["boxes"] if x["visib"] >= min_visib]
        per.append(len(b))
        vis += [x["visib"] for x in b]
        size += [np.sqrt(x["box"][2] * x["box"][3]) for x in b]
    return _summ(vis, size, per)


def coco(gt):
    a = [x for x in gt["annotations"] if not x.get("ignore", 0)]
    per = np.bincount([x["image_id"] for x in a], minlength=len(gt["images"]) + 1)[1:]
    return _summ([x["visib_fract"] for x in a], [np.sqrt(x["bbox"][2] * x["bbox"][3]) for x in a], per)
