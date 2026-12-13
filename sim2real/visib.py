"""Modal 2D boxes from posed meshes: splat dense surface samples into a shared z-buffer."""
import numpy as np
import trimesh


def sample_points(mesh_path, n=200_000, seed=0):
    m = trimesh.load(mesh_path, force="mesh")
    pts, _ = trimesh.sample.sample_surface(m, n, seed=seed)
    return np.ascontiguousarray(pts, dtype=np.float64)


def modal_boxes(objs, K, width, height, splat=2, depth_img=None, depth_tol=15.0, depth_rel=0.0):
    """objs: list of (points Nx3 in model frame, 4x4 model->camera pose).
    depth_img: measured depth (same units as poses, 0 = missing); a sample behind the
    measured surface by more than depth_tol + depth_rel * z is treated as occluded by unmodelled clutter.
    Returns per object (bbox_visib [x,y,w,h] or None, bbox_obj, visib_fract)."""
    flat, depth, owner = [], [], []
    amodal, totals = [], []
    for i, (pts, T) in enumerate(objs):
        pc = pts @ T[:3, :3].T + T[:3, 3]
        pc = pc[pc[:, 2] > 1e-6]
        uv = pc[:, :2] / pc[:, 2:3] @ K[:2, :2].T + K[:2, 2]
        u = np.floor(uv[:, 0]).astype(np.int64)
        v = np.floor(uv[:, 1]).astype(np.int64)
        inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
        if inside.any():
            amodal.append([u[inside].min(), v[inside].min(), u[inside].max() + 1, v[inside].max() + 1])
        else:
            amodal.append(None)
        for du in range(splat):
            for dv in range(splat):
                uu, vv = u + du, v + dv
                ok = (uu >= 0) & (uu < width) & (vv >= 0) & (vv < height)
                flat.append(vv[ok] * width + uu[ok])
                depth.append(pc[ok, 2])
                owner.append(np.full(ok.sum(), i, np.int32))
    if not flat:
        return [(None, None, 0.0)] * len(objs)
    flat, depth, owner = map(np.concatenate, (flat, depth, owner))

    # per-object footprint without occlusion
    alone = np.unique(owner.astype(np.int64) * (width * height) + flat)
    tot = np.bincount((alone // (width * height)).astype(np.int64), minlength=len(objs))

    order = np.lexsort((depth, flat))
    first = np.ones(len(order), bool)
    first[1:] = flat[order][1:] != flat[order][:-1]
    vis_pix, vis_own = flat[order][first], owner[order][first]
    if depth_img is not None:
        meas = depth_img.reshape(-1)[vis_pix]
        z = depth[order][first]
        keep = (meas <= 0) | (z <= meas + depth_tol + depth_rel * z)
        vis_pix, vis_own = vis_pix[keep], vis_own[keep]

    out = []
    for i in range(len(objs)):
        p = vis_pix[vis_own == i]
        if p.size == 0 or amodal[i] is None:
            out.append((None, None if amodal[i] is None else _xywh(amodal[i]), 0.0))
            continue
        ys, xs = p // width, p % width
        out.append(([int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)],
                    _xywh(amodal[i]), float(p.size / max(tot[i], 1))))
    return out


def _xywh(b):
    return [int(b[0]), int(b[1]), int(b[2] - b[0]), int(b[3] - b[1])]


def box_iou(a, b):
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)
