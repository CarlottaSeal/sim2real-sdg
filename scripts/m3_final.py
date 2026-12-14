"""M3 final: best dev round per arm -> 3 seeds -> dev + test once -> paired scene bootstrap of the differences.

Round choice uses the seed-0 dev score from the search, so the dev numbers of the chosen rounds are biased
upward (best of 6); test is untouched by the choice.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sim2real.evaluate import evaluate  # noqa: E402

PY = str(ROOT / ".venv" / "Scripts" / "python.exe")
GT = {"dev": ROOT / "out/gt/hope_video.json", "test": ROOT / "out/gt/bop_val.json"}
BOOTS = 300


def best_round(arm):
    rs = [json.loads(p.read_text()) for p in sorted((ROOT / "out/m3" / arm).glob("round_*/result.json"))]
    return max(rs, key=lambda x: x["dev_mAP"])


def runs_for(arm, r):
    if r == 0:
        return "out/syn/a1_v0", ["a1_s0", "a1_s1", "a1_s2"]
    base = f"m3_{arm}_r{r}"
    return f"out/syn/{base}", [base, f"{base}_s1", f"{base}_s2"]


def ensure(syn, run, seed):
    d = ROOT / "out/runs" / run
    if (d / "dets_test.json").exists():
        return
    subprocess.run([PY, "scripts/train_eval.py", syn, "--run", run, "--seed", str(seed), "--test"],
                   cwd=ROOT, check=True, env={**__import__("os").environ, "PYTHONPATH": str(ROOT)})


def paired(groups, split):
    """groups: name -> list of run names. Same scene resample for every group in each draw."""
    gt = json.loads(GT[split].read_text())
    scenes = sorted({im["scene"] for im in gt["images"]})
    ims_of = {s: [im for im in gt["images"] if im["scene"] == s] for s in scenes}
    ann_of = {}
    for x in gt["annotations"]:
        ann_of.setdefault(x["image_id"], []).append(x)
    det_of = {}
    for g, runs in groups.items():
        for r in runs:
            m = {}
            for d in json.loads((ROOT / "out/runs" / r / f"dets_{split}.json").read_text()):
                m.setdefault(d["image_id"], []).append(d)
            det_of[r] = m

    def score(pick):
        images, anns, ds = [], [], {r: [] for r in det_of}
        for s in pick:
            for im in ims_of[s]:
                nid = len(images) + 1
                images.append({**im, "id": nid})
                for x in ann_of.get(im["id"], []):
                    anns.append({**x, "id": len(anns) + 1, "image_id": nid})
                for r in det_of:
                    ds[r] += [{**d, "image_id": nid} for d in det_of[r].get(im["id"], [])]
        g = {"images": images, "annotations": anns, "categories": gt["categories"]}
        per = {r: evaluate(g, ds[r])["mAP"] for r in det_of}
        return {name: float(np.mean([per[r] for r in runs])) for name, runs in groups.items()}

    point = score(scenes)
    rng = np.random.default_rng(0)
    boots = [score(rng.choice(scenes, len(scenes))) for _ in range(BOOTS)]
    return point, boots, len(scenes)


if __name__ == "__main__":
    groups, picked = {"a1": ["a1_s0", "a1_s1", "a1_s2"]}, {}
    for arm in ["a3", "a2"]:
        b = best_round(arm)
        syn, runs = runs_for(arm, b["round"])
        for seed, run in enumerate(runs):
            ensure(syn, run, seed)
        groups[arm] = runs
        picked[arm] = b["round"]
    out = {"picked_round": picked, "groups": groups}
    for split in ["dev", "test"]:
        point, boots, n = paired(groups, split)
        res = {"n_scenes": n, "mAP": {}, "diff": {}}
        for g in groups:
            per_seed = [json.loads((ROOT / "out/runs" / r / f"metrics_{split}.json").read_text())["mAP"] for r in groups[g]]
            lo, hi = np.percentile([b[g] for b in boots], [2.5, 97.5])
            res["mAP"][g] = {"mean": point[g], "seed_sd": float(np.std(per_seed, ddof=1)), "ci95": [lo, hi]}
        for x, y in [("a2", "a3"), ("a2", "a1"), ("a3", "a1")]:
            d = [b[x] - b[y] for b in boots]
            lo, hi = np.percentile(d, [2.5, 97.5])
            res["diff"][f"{x}-{y}"] = {"point": point[x] - point[y], "ci95": [lo, hi],
                                       "p_le_0": float(np.mean(np.array(d) <= 0))}
        out[split] = res
        print(split, json.dumps(res, indent=1))
    (ROOT / "out/m3/final.json").write_text(json.dumps(out, indent=1))
