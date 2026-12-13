"""Fixed detector recipe (YOLO11s, COCO-pretrained) and prediction into the COCO evaluator format."""
import json
from pathlib import Path

from sim2real.bop import NAMES

RECIPE = dict(model="yolo11s.pt", imgsz=640, epochs=30, batch=32, fliplr=0.0, mosaic=1.0,
              close_mosaic=5, workers=8, cos_lr=True, patience=0, plots=False)


def make_split(syn_dir, holdout=500):
    """Writes train/val list files and the dataset yaml; val is a synthetic holdout used only for logging."""
    d = Path(syn_dir).resolve()
    ims = sorted(str(p) for p in (d / "images").glob("*.jpg"))
    (d / "train.txt").write_text("\n".join(ims[holdout:]))
    (d / "val.txt").write_text("\n".join(ims[:holdout]))
    y = d / "data.yaml"
    y.write_text(json.dumps({"path": str(d), "train": str(d / "train.txt"), "val": str(d / "val.txt"),
                             "names": {i: n for i, n in enumerate(NAMES)}}))
    return y


def train(syn_dir, out_dir, seed, **over):
    from ultralytics import YOLO
    cfg = {**RECIPE, **over}
    model = YOLO(cfg.pop("model"))
    model.train(data=str(make_split(syn_dir)), project=str(Path(out_dir).resolve().parent),
                name=Path(out_dir).name, exist_ok=True, seed=seed, deterministic=False, **cfg)
    return Path(out_dir) / "weights" / "last.pt"


def predict(weights, gt, imgsz=640, conf=0.001, batch=16):
    """Runs the model over every image of a COCO-style GT dict, returns COCO detections."""
    from ultralytics import YOLO
    model = YOLO(str(weights))
    ims = gt["images"]
    dets = []
    for i in range(0, len(ims), batch):
        chunk = ims[i:i + batch]
        for im, r in zip(chunk, model.predict([x["file_name"] for x in chunk], imgsz=imgsz, conf=conf,
                                              iou=0.6, max_det=100, verbose=False)):
            b = r.boxes
            for (x0, y0, x1, y1), c, s in zip(b.xyxy.tolist(), b.cls.tolist(), b.conf.tolist()):
                dets.append({"image_id": im["id"], "category_id": int(c) + 1,
                             "bbox": [x0, y0, x1 - x0, y1 - y0], "score": float(s)})
    return dets
