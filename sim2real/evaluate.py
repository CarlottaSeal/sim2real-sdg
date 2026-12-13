import contextlib
import io

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def _coco(d):
    c = COCO()
    c.dataset = d
    with contextlib.redirect_stdout(io.StringIO()):
        c.createIndex()
    return c


def evaluate(gt, dets):
    """gt: COCO dict; dets: list of {image_id, category_id, bbox, score}.
    Returns overall mAP / AP50 and per-class mAP."""
    cg = _coco(gt)
    if not dets:
        return {"mAP": 0.0, "AP50": 0.0, "per_class": {}}
    with contextlib.redirect_stdout(io.StringIO()):
        cd = cg.loadRes(dets)
        e = COCOeval(cg, cd, "bbox")
        e.evaluate()
        e.accumulate()
        e.summarize()
    prec = e.eval["precision"]  # T x R x K x A x M
    per_class = {}
    for k, cat in enumerate(e.params.catIds):
        p = prec[:, :, k, 0, -1]
        p = p[p > -1]
        if p.size:
            per_class[cg.cats[cat]["name"]] = float(p.mean())
    return {"mAP": float(e.stats[0]), "AP50": float(e.stats[1]), "per_class": per_class}
