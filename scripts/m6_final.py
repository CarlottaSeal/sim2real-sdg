"""M6: agent vs random search over 3 independent searches per arm (rep 0 = the M3 search, reps 1-2 new).
Each search's best dev round gets 3 training seeds and one test evaluation. Test only: the paired scene bootstrap
draws the same scenes for every run, and reports the agent-minus-random difference pooled over searches and per
search."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from m3_final import ensure, paired  # noqa: E402
from m3_search import arm_dir_of, name_of  # noqa: E402

REPS = [0, 1, 2]


def best_round(arm, rep):
    rs = [json.loads(p.read_text()) for p in sorted(arm_dir_of(arm, rep).glob("round_*/result.json"))]
    assert len(rs) == 6, (arm, rep, len(rs))
    return max(rs, key=lambda x: x["dev_mAP"])


def runs_for(arm, rep, r):
    if r == 0:
        return "out/syn/a1_v0", ["a1_s0", "a1_s1", "a1_s2"]
    base = name_of(arm, r, rep)
    return f"out/syn/{base}", [base, f"{base}_s1", f"{base}_s2"]


if __name__ == "__main__":
    groups, picked = {}, {}
    for rep in REPS:
        for arm in ["a3", "a2"]:
            b = best_round(arm, rep)
            syn, runs = runs_for(arm, rep, b["round"])
            for seed, run in enumerate(runs):
                ensure(syn, run, seed)
            groups[f"{arm}_rep{rep}"] = runs
            picked[f"{arm}_rep{rep}"] = {"round": b["round"], "dev_mAP_seed0": b["dev_mAP"]}
    for arm in ["a3", "a2"]:
        groups[arm] = [r for rep in REPS for r in groups[f"{arm}_rep{rep}"]]
    point, boots, n = paired(groups, "test")
    res = {"picked": picked, "n_scenes": n, "mAP": {}, "diff": {}}
    for g in groups:
        lo, hi = np.percentile([b[g] for b in boots], [2.5, 97.5])
        res["mAP"][g] = {"mean": point[g], "ci95": [lo, hi]}
    for key in ["", *[f"_rep{rep}" for rep in REPS]]:
        d = [b[f"a2{key}"] - b[f"a3{key}"] for b in boots]
        lo, hi = np.percentile(d, [2.5, 97.5])
        res["diff"][f"a2{key}-a3{key}"] = {"point": point[f"a2{key}"] - point[f"a3{key}"], "ci95": [lo, hi],
                                           "p_le_0": float(np.mean(np.array(d) <= 0))}
    print(json.dumps(res, indent=1), flush=True)
    (ROOT / "out/m6").mkdir(exist_ok=True)
    (ROOT / "out/m6/final.json").write_text(json.dumps(res, indent=1))
