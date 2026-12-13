"""Smoke test: all 28 HOPE objects on a grid, one RGB frame + tight 2D boxes."""
import sys
from pathlib import Path

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})

import numpy as np
import omni.replicator.core as rep
import omni.usd
from PIL import Image
from pxr import Gf, UsdGeom

root = Path(__file__).resolve().parents[1]
out = root / "out" / "smoke"
out.mkdir(parents=True, exist_ok=True)

omni.usd.get_context().new_stage()
stage = omni.usd.get_context().get_stage()
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
rep.orchestrator.set_capture_on_play(False)

rep.functional.create.xform(name="World")
rep.functional.create.dome_light(intensity=1000, parent="/World", name="Dome")
for i in range(28):
    p = stage.DefinePrim(f"/World/obj_{i + 1:06d}", "Xform")
    p.GetReferences().AddReference(str(root / "data" / "usd" / f"obj_{i + 1:06d}.usd"))
    x = UsdGeom.Xformable(p)
    x.ClearXformOpOrder()
    x.AddTranslateOp().Set(Gf.Vec3d((i % 7 - 3) * 0.2, (i // 7 - 1.5) * 0.25, 0))
    rep.functional.modify.semantics(p, {"class": f"obj_{i + 1:06d}"}, mode="add")

cam = rep.functional.create.camera(position=(0, -1.1, 1.3), look_at=(0, 0, 0), parent="/World", name="Cam")
rp = rep.create.render_product(cam.GetPath(), (640, 480))
rgb = rep.annotators.get("rgb"); rgb.attach(rp)
bb = rep.annotators.get("bounding_box_2d_tight"); bb.attach(rp)

for _ in range(3):
    rep.orchestrator.step()
img = rgb.get_data()
Image.fromarray(img[..., :3]).save(out / "grid.png")
d = bb.get_data()
print("bbox dtype:", d["data"].dtype)
print("n boxes:", len(d["data"]), "info keys:", list(d["info"].keys()))
print("idToLabels sample:", list(d["info"]["idToLabels"].items())[:3])
print("first rows:", d["data"][:3])
rep.orchestrator.wait_until_complete()
app.close()
