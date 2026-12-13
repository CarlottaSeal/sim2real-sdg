"""Diagnostics for one or more finished runs on the dev set; several runs -> mean and spread per headline number."""
import json
import sys
from pathlib import Path

import numpy as np

from sim2real.diagnose import diagnose

gt = json.loads(Path("out/gt/hope_video.json").read_text())
reports = []
for run in sys.argv[1:]:
    d = diagnose(gt, json.loads((Path("out/runs") / run / "dets_dev.json").read_text()))
    (Path("out/runs") / run / "diag_dev.json").write_text(json.dumps(d, indent=1))
    reports.append(d)
    print(f"{run}: mAP {d['mAP']:.3f}  AP50 {d['AP50']:.3f}  recall@0.25 {d['recall']:.3f}  "
          f"outcomes {d['gt_outcomes']}  FP {d['false_positives']}")
if len(reports) > 1:
    for k in ["mAP", "AP50", "recall"]:
        v = np.array([r[k] for r in reports])
        print(f"{k}: {v.mean():.3f} +- {v.std(ddof=1):.3f}")
d = reports[0]
for key in ["recall_by_visibility", "recall_by_box_size_px", "recall_by_scene"]:
    print(key, {k: v["recall"] for k, v in d[key].items()})
print("worst classes", [(c, v["AP"]) for c, v in list(d["per_class"].items())[:8]])
print("best classes", [(c, v["AP"]) for c, v in list(d["per_class"].items())[-5:]])
print("confusions", [(x["gt"], x["pred"], x["n"]) for x in d["top_confusions"]])
