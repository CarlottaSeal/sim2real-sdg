import json
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw

gt = json.loads(Path(sys.argv[1]).read_text())
out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
names = {c["id"]: c["name"] for c in gt["categories"]}
by_img = {}
for a in gt["annotations"]:
    by_img.setdefault(a["image_id"], []).append(a)
random.seed(int(sys.argv[3]) if len(sys.argv) > 3 else 0)
for im in random.sample(gt["images"], 6):
    img = Image.open(im["file_name"]).convert("RGB")
    d = ImageDraw.Draw(img)
    for a in by_img.get(im["id"], []):
        x, y, w, h = a["bbox"]
        if "bbox_amodal" in a and a["bbox_amodal"]:
            ax, ay, aw, ah = a["bbox_amodal"]
            d.rectangle([ax, ay, ax + aw, ay + ah], outline=(90, 90, 255))
        d.rectangle([x, y, x + w, y + h], outline=(0, 255, 0), width=2)
        d.text((x + 2, y + 2), f"{names[a['category_id']]} {a['visib_fract']:.2f}", fill=(255, 255, 0))
    img.save(out / f"{im['scene']}_{im['id']}.jpg")
