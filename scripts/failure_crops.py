"""Contact sheet of dev GT boxes that a run got wrong, for one outcome / class pair."""
import argparse
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw

from sim2real.diagnose import _iou_matrix

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--gt-class", required=True)
ap.add_argument("--pred-class", help="wrong-class crops predicted as this; omit for misses")
ap.add_argument("--n", type=int, default=24)
ap.add_argument("--out")
a = ap.parse_args()

gt = json.loads(Path("out/gt/hope_video.json").read_text())
dets = json.loads((Path("out/runs") / a.run / "dets_dev.json").read_text())
names = {c["id"]: c["name"] for c in gt["categories"]}
ids = {v: k for k, v in names.items()}
ims = {im["id"]: im for im in gt["images"]}
by = {}
for d in dets:
    if d["score"] >= 0.25:
        by.setdefault(d["image_id"], []).append(d)
picks = []
for g in gt["annotations"]:
    if g["category_id"] != ids[a.gt_class] or g.get("ignore"):
        continue
    D = by.get(g["image_id"], [])
    M = _iou_matrix([g["bbox"]], [d["bbox"] for d in D])[0] if D else []
    hit = any(M[j] >= 0.5 and D[j]["category_id"] == g["category_id"] for j in range(len(D)))
    if hit:
        continue
    if a.pred_class:
        if any(M[j] >= 0.5 and names[D[j]["category_id"]] == a.pred_class for j in range(len(D))):
            picks.append(g)
    elif not any(M[j] >= 0.5 for j in range(len(D))):
        picks.append(g)
random.seed(0)
picks = random.sample(picks, min(a.n, len(picks)))
T = 128
sheet = Image.new("RGB", (T * 8, T * ((len(picks) + 7) // 8)))
for k, g in enumerate(picks):
    im = Image.open(ims[g["image_id"]]["file_name"]).convert("RGB")
    x, y, w, h = g["bbox"]; p = 0.15 * max(w, h)
    c = im.crop((x - p, y - p, x + w + p, y + h + p)).resize((T, T))
    ImageDraw.Draw(c).text((2, 2), f"v{g['visib_fract']:.2f}", fill=(255, 255, 0))
    sheet.paste(c, ((k % 8) * T, (k // 8) * T))
out = a.out or f"out/runs/{a.run}/crops_{a.gt_class}_{a.pred_class or 'missed'}.jpg"
sheet.save(out)
print(len(picks), "crops ->", out)
