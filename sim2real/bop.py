import json
from pathlib import Path

NAMES = [
    "AlphabetSoup", "BBQSauce", "Butter", "Cherries", "ChocolatePudding", "Cookies",
    "Corn", "CreamCheese", "GranolaBars", "GreenBeans", "Ketchup", "Macaroni&Cheese",
    "Mayo", "Milk", "Mushrooms", "Mustard", "OrangeJuice", "Parmesan", "Peaches",
    "Peas&Carrots", "Pineapple", "Popcorn", "Raisins", "SaladDressing", "Spaghetti",
    "TomatoSauce", "Tuna", "Yogurt",
]


IGNORE_VISIB = 0.1  # boxes less visible than this neither count as misses nor as hits


def categories():
    return [{"id": i + 1, "name": n} for i, n in enumerate(NAMES)]


def load_split(split_dir, min_visib=0.0):
    """BOP split -> COCO dict. Boxes are bbox_visib (modal), category = obj_id."""
    split_dir = Path(split_dir)
    images, anns = [], []
    for scene in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        gt = json.loads((scene / "scene_gt.json").read_text())
        info = json.loads((scene / "scene_gt_info.json").read_text())
        for im_key in sorted(gt, key=int):
            rgb = next((scene / "rgb").glob(f"{int(im_key):06d}.*"))
            img_id = len(images) + 1
            images.append({"id": img_id, "file_name": str(rgb), "scene": scene.name,
                           "width": None, "height": None})
            for g, inf in zip(gt[im_key], info[im_key]):
                x, y, w, h = inf["bbox_visib"]
                if w <= 0 or h <= 0 or inf["visib_fract"] <= min_visib:
                    continue
                anns.append({"id": len(anns) + 1, "image_id": img_id,
                             "category_id": g["obj_id"], "bbox": [x, y, w, h],
                             "area": w * h, "iscrowd": 0, "ignore": int(inf["visib_fract"] < IGNORE_VISIB),
                             "visib_fract": inf["visib_fract"]})
    _fill_sizes(images)
    return {"images": images, "annotations": anns, "categories": categories()}


def _fill_sizes(images):
    from PIL import Image
    for im in images:
        with Image.open(im["file_name"]) as f:
            im["width"], im["height"] = f.size
