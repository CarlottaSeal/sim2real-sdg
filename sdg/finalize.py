"""meta.jsonl -> YOLO labels. Box = Replicator tight box; visibility = splat z-buffer over the posed HOPE meshes.

Also reports agreement between the splat projection and Replicator's boxes on unoccluded objects,
which checks the camera and pose conventions written by the generator.
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim2real.visib import box_iou, modal_boxes, sample_points  # noqa: E402

NAMES = [f"obj_{i:06d}" for i in range(1, 29)]
PTS = None


def _init():
    global PTS
    PTS = {n: sample_points(f"data/bop/models/{n}.ply", 50_000) * 1e-3 for n in NAMES}


def _frame(line):
    m = json.loads(line)
    K = np.array(m["K"])
    Tcw = np.linalg.inv(np.array(m["T_world_cam"]))
    names = list(m["poses"])
    W, H = int(2 * K[0, 2]), int(2 * K[1, 2])
    res = modal_boxes([(PTS[n], Tcw @ np.array(m["poses"][n])) for n in names], K, W, H)
    rows, info, agree = [], [], []
    for n, (splat_box, _, vf) in zip(names, res):
        rb = m["boxes"].get(n)
        if rb is None:
            if splat_box is not None and vf > 0.5 and splat_box[2] * splat_box[3] > 400:
                agree.append(-1.0)  # clearly in view but no box from Replicator
            continue
        x0, y0, x1, y1 = max(rb[0], 0), max(rb[1], 0), min(rb[2], W), min(rb[3], H)
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        if vf > 0.98 and splat_box is not None:
            agree.append(box_iou(splat_box, [x0, y0, x1 - x0, y1 - y0]))
        info.append({"cls": NAMES.index(n), "box": [x0, y0, x1 - x0, y1 - y0], "visib": round(vf, 3)})
        if vf >= ARGS.min_visib:
            rows.append(f"{NAMES.index(n)} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
    return m["image"], rows, info, agree


ap = argparse.ArgumentParser()
ap.add_argument("dir")
ap.add_argument("--min-visib", type=float, default=0.1)
ARGS = ap.parse_args()

if __name__ == "__main__":
    d = Path(ARGS.dir)
    (d / "labels").mkdir(exist_ok=True)
    lines = (d / "meta.jsonl").read_text().splitlines()
    agree, n_box, n_kept, vis = [], 0, 0, []
    with Pool(8, initializer=_init) as pool, open(d / "boxes.jsonl", "w") as fb:
        for stem, rows, info, a in pool.imap(_frame, lines, chunksize=16):
            (d / "labels" / f"{stem}.txt").write_text("\n".join(rows))
            fb.write(json.dumps({"image": stem, "boxes": info}) + "\n")
            agree += a; n_box += len(info); n_kept += len(rows); vis += [b["visib"] for b in info]
    agree, vis = np.array(agree), np.array(vis)
    missing = int((agree < 0).sum()); agree = agree[agree >= 0]
    print(f"{len(lines)} images, {n_box} boxes, {n_kept} kept (visib >= {ARGS.min_visib}), "
          f"{(vis < 0.5).mean():.1%} under half visible")
    print(f"splat vs Replicator box on unoccluded objects: median IoU {np.median(agree):.3f}, "
          f"p5 {np.percentile(agree, 5):.3f}  (n={len(agree)}); in view but no box: {missing}")
