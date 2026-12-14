"""Replicator SDG for the 28 HOPE objects on a tabletop.

Writes images plus meta.jsonl (sampled parameters, camera, object poses, raw tight boxes) to --out.
Labels are made afterwards by sdg/finalize.py, which adds per-object visibility.
Run with the Isaac Sim 6.2 python:  python sdg/generate.py --config configs/dr_v0.json --n 1000 --out out/syn/a1
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--n", type=int, required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--bg_dir", help="real background images (M4); used when cfg real_bg_prob > 0")
args = ap.parse_args()

from sim2real.degrade import degrade
from sim2real.dr_schema import validate

cfg = json.loads(Path(args.config).read_text())
errs = validate(cfg)
if errs:
    sys.exit("invalid config:\n  " + "\n  ".join(errs))

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})

import numpy as np
import omni.replicator.core as rep
import omni.usd
from PIL import Image, ImageFilter
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt

W, H = cfg["image"]
rng = np.random.default_rng(args.seed)
rng_img = np.random.default_rng(args.seed + 100_000)  # separate stream: degradations never shift scene sampling
rng_bg = np.random.default_rng(args.seed + 200_000)  # and backgrounds shift neither
bg_prob = cfg.get("real_bg_prob", 0.0)
bgs = sorted(str(p) for p in Path(args.bg_dir).rglob("*.jpg")) if bg_prob > 0 else []
if bg_prob > 0 and not bgs:
    sys.exit("real_bg_prob > 0 needs --bg_dir with .jpg images")
out = Path(args.out)
(out / "images").mkdir(parents=True, exist_ok=True)
(out / "config.json").write_text(json.dumps(cfg, indent=2))

usd_dir = ROOT / "data" / "usd"
stable = json.loads((usd_dir / "stable_poses.json").read_text())
textures = sorted(str(p) for p in (ROOT / "data" / "textures").glob("*.png"))
NAMES = [f"obj_{i:06d}" for i in range(1, 29)]


def U(r):
    return float(rng.uniform(r[0], r[1]))


def I(r):
    return int(rng.integers(r[0], r[1] + 1))


def set_matrix(prim, M):
    """M: 4x4 numpy, column-vector convention."""
    x = UsdGeom.Xformable(prim)
    ops = x.GetOrderedXformOps()
    if len(ops) != 1 or ops[0].GetOpType() != UsdGeom.XformOp.TypeTransform:
        x.ClearXformOpOrder()
        x.AddTransformOp()
    x.GetOrderedXformOps()[0].Set(Gf.Matrix4d(M.T.tolist()))


def show(prim, on):
    im = UsdGeom.Imageable(prim)
    im.MakeVisible() if on else im.MakeInvisible()


def preview_material(path, texture=None):
    mat = UsdShade.Material.Define(stage, path)
    pbr = UsdShade.Shader.Define(stage, f"{path}/pbr")
    pbr.CreateIdAttr("UsdPreviewSurface")
    pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.6)
    pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.5, 0.5, 0.5))
    tex = None
    if texture is not None:
        rd = UsdShade.Shader.Define(stage, f"{path}/st")
        rd.CreateIdAttr("UsdPrimvarReader_float2")
        rd.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        tex = UsdShade.Shader.Define(stage, f"{path}/tex")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(texture)
        tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(rd.ConnectableAPI(), "result")
        tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    mat.CreateSurfaceOutput().ConnectToSource(pbr.ConnectableAPI(), "surface")
    return mat, pbr, tex


# ---------------------------------------------------------------- scene
omni.usd.get_context().new_stage()
stage = omni.usd.get_context().get_stage()
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
rep.orchestrator.set_capture_on_play(False)
stage.DefinePrim("/World", "Xform")

dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
points = [UsdLux.SphereLight.Define(stage, f"/World/Point{i}") for i in range(4)]

# table: a 3 m quad with UVs we rescale per frame
table = UsdGeom.Mesh.Define(stage, "/World/Table")
table.CreatePointsAttr([(-1.5, -1.5, 0), (1.5, -1.5, 0), (1.5, 1.5, 0), (-1.5, 1.5, 0)])
table.CreateFaceVertexCountsAttr([4])
table.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
table.CreateNormalsAttr([(0, 0, 1)] * 4)
table.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
table_st = UsdGeom.PrimvarsAPI(table).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
table_mat, table_pbr, table_tex = preview_material("/World/Looks/Table", textures[0])
UsdShade.MaterialBindingAPI.Apply(table.GetPrim()).Bind(table_mat)
table_tex_pbr_input = table_pbr.GetInput("diffuseColor")

objs, obj_pbr = [], []
for name in NAMES:
    p = stage.DefinePrim(f"/World/{name}", "Xform")
    p.GetReferences().AddReference(str(usd_dir / f"{name}.usd"))
    rep.functional.modify.semantics(p, {"class": name}, mode="add")
    objs.append(p)
    obj_pbr.append(UsdShade.Shader.Get(stage, f"/World/{name}/mat/pbr"))

shapes = ["cube", "cylinder", "sphere", "cone", "capsule"]
distractors = []
for i in range(15):
    kind = shapes[i % len(shapes)]
    prim = getattr(rep.functional.create, kind)(parent="/World", name=f"Distractor{i}")
    prim = stage.GetPrimAtPath(prim.GetPath()) if hasattr(prim, "GetPath") else prim
    mat, pbr, tex = preview_material(f"/World/Looks/D{i}", textures[i])
    for q in Usd.PrimRange(prim):
        if q.IsA(UsdGeom.Gprim):
            UsdShade.MaterialBindingAPI.Apply(q).Bind(mat, UsdShade.Tokens.strongerThanDescendants)
    rep.functional.modify.semantics(prim, {"class": "distractor"}, mode="add")
    distractors.append((prim, pbr, tex))

cam = rep.functional.create.camera(position=(0, -1, 1), look_at=(0, 0, 0), parent="/World", name="Cam")
cam = stage.GetPrimAtPath(cam.GetPath()) if hasattr(cam, "GetPath") else cam
cam_api = UsdGeom.Camera(cam)
cam_api.GetHorizontalApertureAttr().Set(20.955)
cam_api.GetVerticalApertureAttr().Set(20.955 * H / W)
cam_api.GetClippingRangeAttr().Set(Gf.Vec2f(0.01, 100))

rp = rep.create.render_product(cam.GetPath(), (W, H))
ann_rgb = rep.annotators.get("rgb"); ann_rgb.attach(rp)
ann_tight = rep.annotators.get("bounding_box_2d_tight"); ann_tight.attach(rp)
if bg_prob > 0:
    ann_seg = rep.annotators.get("semantic_segmentation"); ann_seg.attach(rp)
    FG = set(NAMES) | {"distractor"}


def composite(img):
    """Everything that is not an object or a distractor (table, sky) is replaced by a real background view."""
    seg = ann_seg.get_data()
    ids = [int(k) for k, v in seg["info"]["idToLabels"].items() if v.get("class") in FG]
    m = np.isin(seg["data"].reshape(H, W), ids).astype(np.float32)
    m = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.7)), np.float32)[..., None] / 255
    k = int(rng_bg.integers(len(bgs)))
    bg = np.asarray(Image.open(bgs[k]).convert("RGB").resize((W, H)), np.float32)
    if rng_bg.random() < 0.5:
        bg = bg[:, ::-1]
    return (m * img + (1 - m) * bg + 0.5).astype(np.uint8), Path(bgs[k]).parent.name + "/" + Path(bgs[k]).name


def look_at(eye, target):
    z = eye - target
    z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1.0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, y, z, eye
    return M


def rotz(a):
    c, s = math.cos(a), math.sin(a)
    M = np.eye(4)
    M[:2, :2] = [[c, -s], [s, c]]
    return M


def sample_pose(name):
    poses = stable[name]
    p = np.array([q["p"] for q in poses])
    p = (1 - cfg["pose_uniform_mix"]) * p + cfg["pose_uniform_mix"] / len(p)
    return poses[rng.choice(len(poses), p=p / p.sum())]


def place(n_obj):
    """Non-overlapping footprints inside the placement square; returns [(index, 4x4, r_xy)].
    With cluster_prob an object is put against an already placed one, which is what creates occlusion."""
    ext = cfg["placement_half_extent_m"]
    gap = cfg["placement_gap_m"]
    chosen = rng.choice(28, n_obj, replace=False)
    placed = []
    for idx in chosen:
        sp = sample_pose(NAMES[idx])
        for _ in range(50):
            if cfg["cluster_prob"] > 0 and placed and rng.random() < cfg["cluster_prob"]:
                q = placed[rng.integers(len(placed))]
                a = rng.uniform(0, 2 * math.pi)
                xy = q[1][:2, 3] + (sp["r_xy"] + q[2] + gap + 0.002) * np.array([math.cos(a), math.sin(a)])
            else:
                xy = rng.uniform(-ext, ext, 2)
            if all(np.linalg.norm(xy - q[1][:2, 3]) > sp["r_xy"] + q[2] + gap for q in placed):
                M = rotz(rng.uniform(0, 2 * math.pi)) @ np.array(sp["T"])
                M[:2, 3] += xy
                placed.append((idx, M, sp["r_xy"]))
                break
    return placed


def randomize():
    meta = {}
    placed = place(I(cfg["objects_per_image"]))
    used = {i for i, _, _ in placed}
    for i, M, _ in placed:
        set_matrix(objs[i], M)
        obj_pbr[i].GetInput("roughness").Set(U(cfg["object_roughness"]))
    # unused objects are parked far away rather than hidden: toggling visibility leaves
    # the bbox annotator's instance -> label mapping stale for later frames
    for i, p in enumerate(objs):
        if i not in used:
            M = np.eye(4)
            M[:3, 3] = [50 + 2 * i, 50, -50]
            set_matrix(p, M)
    meta["objects"] = [NAMES[i] for i, _, _ in placed]

    ext = cfg["placement_half_extent_m"]
    nd = I(cfg["distractors"])
    taken = [(M[:2, 3], r) for _, M, r in placed]
    for k, (prim, pbr, tex) in enumerate(distractors):
        on = k < nd
        show(prim, on)
        if not on:
            continue
        s = U(cfg["distractor_size_m"])
        for _ in range(30):
            xy = rng.uniform(-ext * 1.6, ext * 1.6, 2)
            if all(np.linalg.norm(xy - c) > r + s for c, r in taken):
                break
        taken.append((xy, s))
        # primitives are 1 unit (cube edge / sphere diameter etc. ~ 1 m in a meter stage)
        M = rotz(rng.uniform(0, 2 * math.pi))
        M[:3, :3] *= s
        M[:3, 3] = [xy[0], xy[1], s / 2]
        set_matrix(prim, M)
        col = pbr.GetInput("diffuseColor")
        if rng.random() < 0.5:
            tex.GetInput("file").Set(textures[rng.integers(len(textures))])
            col.ConnectToSource(tex.ConnectableAPI(), "rgb")
        else:
            col.DisconnectSource()
            col.Set(Gf.Vec3f(*rng.random(3).tolist()))
        pbr.GetInput("roughness").Set(float(rng.uniform(0.2, 0.9)))

    textured = rng.random() < cfg["table_textured_prob"]
    if textured:
        table_tex.GetInput("file").Set(textures[rng.integers(len(textures))])
        table_tex_pbr_input.ConnectToSource(table_tex.ConnectableAPI(), "rgb")
    else:
        table_tex_pbr_input.DisconnectSource()
        table_tex_pbr_input.Set(Gf.Vec3f(*rng.random(3).tolist()))
    k = U(cfg["table_uv_scale"])
    off = rng.random(2)
    table_st.Set(Vt.Vec2fArray([(off[0], off[1]), (off[0] + k, off[1]), (off[0] + k, off[1] + k), (off[0], off[1] + k)]))
    table_pbr.GetInput("roughness").Set(float(rng.uniform(0.3, 1.0)))

    tint = 1 - cfg["dome_tint"] * rng.random(3)
    dome.GetIntensityAttr().Set(U(cfg["dome_intensity"]))
    dome.GetColorAttr().Set(Gf.Vec3f(*tint.tolist()))
    npl = I(cfg["point_lights"])
    for k, L in enumerate(points):
        show(L.GetPrim(), k < npl)
        if k < npl:
            el, az, d = rng.uniform(0.4, 1.4), rng.uniform(0, 2 * math.pi), rng.uniform(0.5, 2.0)
            UsdGeom.XformCommonAPI(L).SetTranslate(Gf.Vec3d(d * math.cos(el) * math.cos(az),
                                                            d * math.cos(el) * math.sin(az), d * math.sin(el)))
            L.GetIntensityAttr().Set(U(cfg["point_intensity"]))
            L.GetRadiusAttr().Set(U(cfg["point_radius_m"]))
            L.GetColorAttr().Set(Gf.Vec3f(*(1 - 0.3 * rng.random(3)).tolist()))

    d, el, az = U(cfg["cam_distance_m"]), math.radians(U(cfg["cam_elevation_deg"])), rng.uniform(0, 2 * math.pi)
    centre = np.mean([M[:3, 3] for _, M, _ in placed], 0) if placed else np.zeros(3)
    target = centre + np.r_[rng.uniform(-1, 1, 2) * cfg["lookat_jitter_m"], 0.03]
    eye = target + d * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    set_matrix(cam, look_at(eye, target))
    hfov = U(cfg["cam_hfov_deg"])
    cam_api.GetFocalLengthAttr().Set(20.955 / 2 / math.tan(math.radians(hfov) / 2))
    f = W / 2 / math.tan(math.radians(hfov) / 2)
    cv = look_at(eye, target) @ np.diag([1.0, -1, -1, 1])  # USD camera (-Z fwd, +Y up) -> OpenCV
    meta["K"] = [[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]]
    meta["T_world_cam"] = cv.tolist()
    meta["poses"] = {NAMES[i]: M.tolist() for i, M, _ in placed}
    meta.update(cam_distance=d, cam_elev=math.degrees(el), hfov=hfov, table_textured=bool(textured), distractors=nd,
                point_lights=npl)
    return meta


def raw_boxes():
    """Tight boxes (visible pixels, so distractor occlusion is included), x0 y0 x1 y1 exclusive."""
    tight = ann_tight.get_data()
    names_t = {int(k): v["class"] for k, v in tight["info"]["idToLabels"].items()}
    out = {}
    for r in tight["data"]:
        name = names_t.get(int(r["semanticId"]))
        if name in NAMES:
            out[name] = [int(r["x_min"]), int(r["y_min"]), int(r["x_max"]) + 1, int(r["y_max"]) + 1]
    return out


# warm-up so textures and shaders are resident before timing
randomize()
for _ in range(10):
    rep.orchestrator.step(rt_subframes=cfg["rt_subframes"])

t0 = time.time()
with open(out / "meta.jsonl", "w") as fm:
    for f in range(args.n):
        meta = randomize()
        rep.orchestrator.step(rt_subframes=cfg["rt_subframes"])
        img = ann_rgb.get_data()[..., :3]
        if bg_prob > 0 and rng_bg.random() < bg_prob:
            img, meta["real_bg"] = composite(img)
        img, deg = degrade(img, cfg, rng_img)
        meta["degrade"] = deg
        stem = f"{args.seed:03d}_{f:06d}"
        Image.fromarray(img).save(out / "images" / f"{stem}.jpg", quality=92)
        fm.write(json.dumps({"image": stem, **meta, "boxes": raw_boxes()}) + "\n")
        if (f + 1) % 50 == 0:
            rate = (f + 1) / (time.time() - t0) * 3600
            print(f"[gen] {f + 1}/{args.n}  {rate:.0f} images/hour", flush=True)
dt = time.time() - t0
print(f"[gen] done {args.n} images in {dt:.0f}s = {args.n / dt * 3600:.0f} images/hour", flush=True)
(out / "timing.json").write_text(json.dumps({"n": args.n, "seconds": dt, "rt_subframes": cfg["rt_subframes"]}))
rep.orchestrator.wait_until_complete()
app.close()
