import json
from pathlib import Path

import numpy as np
from PIL import Image

from sim2real.bop import IGNORE_VISIB, NAMES, categories
from sim2real.visib import modal_boxes, sample_points

ALIASES = {"MacaroniAndCheese": "Macaroni&Cheese", "PeasAndCarrots": "Peas&Carrots"}


def load(root, mesh_dir, depth_rel=0.12, min_visib=0.0, n_points=50_000, scenes=None, stride=1):
    """HOPE-Video -> COCO dict with modal boxes rendered from the GT poses (cm).
    Sensor depth here reads 5-8% short of the posed meshes (worse in scenes 4-9), so the
    clutter test uses a relative tolerance; it only catches large foreground occluders."""
    root, mesh_dir = Path(root), Path(mesh_dir)
    pts = {}
    images, anns = [], []
    for scene in sorted(p for p in root.iterdir() if p.is_dir() and (scenes is None or p.name in scenes)):
        for jf in sorted(scene.glob("[0-9][0-9][0-9][0-9].json"))[::stride]:
            d = json.loads(jf.read_text())
            cam = d["camera"]
            K = np.array(cam["intrinsics"], np.float64)
            W, H = cam["width"], cam["height"]
            depth = np.asarray(Image.open(jf.with_name(jf.stem + "_depth.png")), np.float64) / 10.0
            objs, cats = [], []
            for o in d["objects"]:
                if o["class"] not in pts:
                    pts[o["class"]] = sample_points(mesh_dir / f"{o['class']}.obj", n_points)
                objs.append((pts[o["class"]], np.array(o["pose"], np.float64)))
                cats.append(NAMES.index(ALIASES.get(o["class"], o["class"])) + 1)
            img_id = len(images) + 1
            images.append({"id": img_id, "file_name": str(jf.with_name(jf.stem + "_rgb.jpg")),
                           "scene": scene.name, "width": W, "height": H})
            for (box, amodal, vf), c in zip(modal_boxes(objs, K, W, H, depth_img=depth, depth_tol=1.0, depth_rel=depth_rel), cats):
                if box is None or vf <= min_visib:
                    continue
                anns.append({"id": len(anns) + 1, "image_id": img_id, "category_id": c,
                             "bbox": box, "bbox_amodal": amodal, "area": box[2] * box[3],
                             "iscrowd": 0, "ignore": int(vf < IGNORE_VISIB), "visib_fract": vf})
    return {"images": images, "annotations": anns, "categories": categories()}
