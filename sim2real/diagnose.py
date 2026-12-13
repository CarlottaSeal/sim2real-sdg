"""Compact, numeric failure diagnostics on a real set: the agent's input, so everything is short and countable."""
from collections import Counter, defaultdict

import numpy as np

from sim2real.evaluate import evaluate


def _iou_matrix(a, b):
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    a, b = np.asarray(a, float), np.asarray(b, float)
    ax1, ay1, bx1, by1 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax1[:, None], bx1[None]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(ay1[:, None], by1[None]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = iw * ih
    return inter / (a[:, 2:].prod(1)[:, None] + b[:, 2:].prod(1)[None] - inter + 1e-9)


def diagnose(gt, dets, score_thr=0.25, iou_thr=0.5):
    names = {c["id"]: c["name"] for c in gt["categories"]}
    scene_of = {im["id"]: im.get("scene", "") for im in gt["images"]}
    g_by, d_by = defaultdict(list), defaultdict(list)
    for a in gt["annotations"]:
        g_by[a["image_id"]].append(a)
    for d in dets:
        if d["score"] >= score_thr:
            d_by[d["image_id"]].append(d)

    outcome = []          # per GT: (visib, size, scene, cls, kind)
    fp = Counter()        # unmatched detections by kind
    confusion = Counter()
    for img_id in scene_of:
        G = [a for a in g_by[img_id] if not a.get("ignore", 0)]
        D = sorted(d_by[img_id], key=lambda d: -d["score"])
        M = _iou_matrix([g["bbox"] for g in G], [d["bbox"] for d in D])
        used = set()
        matched = [False] * len(G)
        for j, d in enumerate(D):  # greedy same-class matching by score
            cands = [i for i, g in enumerate(G) if not matched[i] and g["category_id"] == d["category_id"] and M[i, j] >= iou_thr]
            if cands:
                i = max(cands, key=lambda i: M[i, j])
                matched[i] = True
                used.add(j)
        for i, g in enumerate(G):
            if matched[i]:
                kind = "hit"
            else:
                js = np.argsort(-M[i]) if len(D) else []
                kind = "missed"
                for j in js:
                    if M[i, j] >= iou_thr and D[j]["category_id"] != g["category_id"]:
                        kind = "wrong_class"
                        confusion[(names[g["category_id"]], names[D[j]["category_id"]])] += 1
                        break
                    if 0.1 <= M[i, j] and D[j]["category_id"] == g["category_id"]:
                        kind = "mislocalized"
                        break
            outcome.append((g.get("visib_fract", 1.0), np.sqrt(g["bbox"][2] * g["bbox"][3]), scene_of[img_id],
                            names[g["category_id"]], kind))
        for j, d in enumerate(D):
            if j in used:
                continue
            best = M[:, j].max() if len(G) else 0.0
            fp["background" if best < 0.1 else "near_object"] += 1

    o = np.array(outcome, dtype=object)
    hit = o[:, 4] == "hit"

    def rec(mask):
        return {"n": int(mask.sum()), "recall": round(float(hit[mask].mean()), 3) if mask.any() else None}

    vis, size = o[:, 0].astype(float), o[:, 1].astype(float)
    r = evaluate(gt, dets)
    per_class = {}
    for c in sorted(set(o[:, 3])):
        m = o[:, 3] == c
        per_class[c] = {"AP": round(r["per_class"].get(c, 0.0), 3), **rec(m)}
    return {
        "mAP": round(r["mAP"], 4), "AP50": round(r["AP50"], 4),
        "operating_point": {"score": score_thr, "iou": iou_thr},
        "recall": round(float(hit.mean()), 3),
        "gt_outcomes": dict(Counter(o[:, 4])),
        "false_positives": dict(fp),
        "recall_by_visibility": {k: rec(m) for k, m in [("0.1-0.3", vis < 0.3), ("0.3-0.6", (vis >= 0.3) & (vis < 0.6)),
                                                         ("0.6-0.9", (vis >= 0.6) & (vis < 0.9)), ("0.9-1", vis >= 0.9)]},
        "recall_by_box_size_px": {k: rec(m) for k, m in [("<48", size < 48), ("48-96", (size >= 48) & (size < 96)),
                                                          ("96-192", (size >= 96) & (size < 192)), (">=192", size >= 192)]},
        "recall_by_scene": {s: rec(o[:, 2] == s) for s in sorted(set(o[:, 2]))},
        "per_class": dict(sorted(per_class.items(), key=lambda kv: kv[1]["AP"])),
        "top_confusions": [{"gt": a, "pred": b, "n": n} for (a, b), n in confusion.most_common(8)],
    }
