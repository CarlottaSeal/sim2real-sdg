"""Draw YOLO labels on a few synthetic images into a contact sheet."""
import sys
from pathlib import Path

from PIL import Image, ImageDraw

from sim2real.bop import NAMES

d = Path(sys.argv[1]); out = Path(sys.argv[2]); k = int(sys.argv[3]) if len(sys.argv) > 3 else 6
ims = sorted((d / "images").glob("*.jpg"))[:k]
tiles = []
for p in ims:
    im = Image.open(p).convert("RGB"); W, H = im.size; dr = ImageDraw.Draw(im)
    for line in (d / "labels" / (p.stem + ".txt")).read_text().splitlines():
        c, cx, cy, w, h = line.split(); c = int(c)
        cx, cy, w, h = float(cx) * W, float(cy) * H, float(w) * W, float(h) * H
        dr.rectangle([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], outline=(0, 255, 0), width=2)
        dr.text((cx - w / 2 + 2, cy - h / 2 + 2), NAMES[c], fill=(255, 255, 0))
    tiles.append(im)
cols = 3; rows = (len(tiles) + cols - 1) // cols
sheet = Image.new("RGB", (W * cols, H * rows))
for i, t in enumerate(tiles):
    sheet.paste(t, ((i % cols) * W, (i // cols) * H))
sheet.save(out)
