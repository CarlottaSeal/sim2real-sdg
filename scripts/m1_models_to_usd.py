"""BOP HOPE PLY models (mm, per-vertex UV + PNG texture) -> one USD per object, meters, Y-up kept as in BOP."""
import shutil
from pathlib import Path

import numpy as np
import trimesh
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

from sim2real.bop import NAMES

src = Path("data/bop/models")
dst = Path("data/usd")
dst.mkdir(parents=True, exist_ok=True)
for i, name in enumerate(NAMES, 1):
    m = trimesh.load(src / f"obj_{i:06d}.ply", process=False)
    tex = dst / f"obj_{i:06d}.png"
    shutil.copy(src / f"obj_{i:06d}.png", tex)

    path = dst / f"obj_{i:06d}.usd"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/obj")
    stage.SetDefaultPrim(root.GetPrim())

    mesh = UsdGeom.Mesh.Define(stage, "/obj/mesh")
    v = m.vertices * 1e-3
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(v.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(m.faces)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(m.faces.reshape(-1).astype(np.int32)))
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(m.vertex_normals.astype(np.float32)))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    lo, hi = v.min(0), v.max(0)
    mesh.CreateExtentAttr([Gf.Vec3f(*lo), Gf.Vec3f(*hi)])
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    st.Set(Vt.Vec2fArray.FromNumpy(m.visual.uv.astype(np.float32)))

    mat = UsdShade.Material.Define(stage, "/obj/mat")
    pbr = UsdShade.Shader.Define(stage, "/obj/mat/pbr")
    pbr.CreateIdAttr("UsdPreviewSurface")
    pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.5)
    pbr.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    reader = UsdShade.Shader.Define(stage, "/obj/mat/st")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    img = UsdShade.Shader.Define(stage, "/obj/mat/tex")
    img.CreateIdAttr("UsdUVTexture")
    img.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(f"./{tex.name}")
    img.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    img.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
    img.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(img.ConnectableAPI(), "rgb")
    mat.CreateSurfaceOutput().ConnectToSource(pbr.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    stage.GetRootLayer().Save()
    print(f"{name:18s} {len(m.faces):6d} faces  size {np.round((hi - lo) * 100, 1)} cm")
