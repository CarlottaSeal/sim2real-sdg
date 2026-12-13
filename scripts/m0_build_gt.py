import json
from pathlib import Path

from sim2real.bop import load_split
from sim2real.hope_video import load

out = Path("out/gt")
out.mkdir(parents=True, exist_ok=True)
for name, gt in [("bop_val", load_split("data/bop/val")),
                 ("hope_video", load("data/hope_video_dl/hope_video", "data/hope_video_dl/meshes/eval"))]:
    (out / f"{name}.json").write_text(json.dumps(gt))
    n = len(gt["annotations"])
    print(f"{name}: {len(gt['images'])} images, {n} boxes, "
          f"{len({a['category_id'] for a in gt['annotations']})} classes, "
          f"{sum(a['visib_fract'] < 0.5 for a in gt['annotations']) / n:.1%} under half visible")
