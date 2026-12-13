"""Evaluator sanity checks on a built GT file: GT-as-prediction must score 1.0."""
import json
import random
import sys
from pathlib import Path

from sim2real.evaluate import evaluate

for path in sys.argv[1:]:
    gt = json.loads(Path(path).read_text())
    anns = gt["annotations"]
    seen = sorted({x["category_id"] for x in anns})
    print(f"{Path(path).stem}: {len(gt['images'])} images, {len(anns)} boxes "
          f"({sum(a.get('ignore', 0) for a in anns)} ignored, <10% visible), {len(seen)}/28 classes")
    perfect = [{"image_id": x["image_id"], "category_id": x["category_id"], "bbox": x["bbox"], "score": 1.0}
               for x in anns]
    r = evaluate(gt, perfect)
    print(f"  GT as prediction:        mAP {r['mAP']:.4f}  AP50 {r['AP50']:.4f}")
    assert abs(r["mAP"] - 1.0) < 1e-6
    shifted = [dict(d, bbox=[d["bbox"][0] + 0.3 * d["bbox"][2], *d["bbox"][1:]]) for d in perfect]
    r = evaluate(gt, shifted)
    print(f"  boxes shifted 30% of w:  mAP {r['mAP']:.4f}  AP50 {r['AP50']:.4f}")
    random.seed(0)
    r = evaluate(gt, random.sample(perfect, len(perfect) // 2))
    print(f"  half the boxes dropped:  mAP {r['mAP']:.4f}")
    r = evaluate(gt, [dict(d, category_id=d["category_id"] % 28 + 1) for d in perfect])
    print(f"  every class off by one:  mAP {r['mAP']:.4f}")
