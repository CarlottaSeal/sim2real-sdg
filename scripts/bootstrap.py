"""Scene-level bootstrap interval for mAP: resample whole scenes (not images), seeds pooled by averaging."""
import argparse
import json
from pathlib import Path

import numpy as np

from sim2real.evaluate import evaluate

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--set", default="test", choices=["dev", "test"])
ap.add_argument("--boots", type=int, default=300)
a = ap.parse_args()

gt = json.loads(Path({"dev": "out/gt/hope_video.json", "test": "out/gt/bop_val.json"}[a.set]).read_text())
dets = [json.loads((Path("out/runs") / r / f"dets_{a.set}.json").read_text()) for r in a.runs]
scenes = sorted({im["scene"] for im in gt["images"]})
ims_of = {s: [im for im in gt["images"] if im["scene"] == s] for s in scenes}
ann_of, det_of = {}, [{} for _ in dets]
for x in gt["annotations"]:
    ann_of.setdefault(x["image_id"], []).append(x)
for k, D in enumerate(dets):
    for d in D:
        det_of[k].setdefault(d["image_id"], []).append(d)


def resampled(pick):
    images, anns, ds = [], [], [[] for _ in dets]
    for s in pick:
        for im in ims_of[s]:
            nid = len(images) + 1
            images.append({**im, "id": nid})
            for x in ann_of.get(im["id"], []):
                anns.append({**x, "id": len(anns) + 1, "image_id": nid})
            for k in range(len(dets)):
                ds[k] += [{**d, "image_id": nid} for d in det_of[k].get(im["id"], [])]
    g = {"images": images, "annotations": anns, "categories": gt["categories"]}
    return np.mean([evaluate(g, d)["mAP"] for d in ds])


rng = np.random.default_rng(0)
point = resampled(scenes)
boots = [resampled(rng.choice(scenes, len(scenes))) for _ in range(a.boots)]
lo, hi = np.percentile(boots, [2.5, 97.5])
print(f"{a.set} mAP (mean of {len(a.runs)} seeds) {point:.3f}, 95% scene-bootstrap [{lo:.3f}, {hi:.3f}] over {len(scenes)} scenes")
