"""M4: B1 (agent's best config + real 3DGS backgrounds on half the images) vs B0 (same config, same generation seed,
procedural backgrounds only = the M3 A2 runs). Paired scene bootstrap on dev and test."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from m3_final import paired  # noqa: E402

GROUPS = {"b0": ["m3_a2_r5", "m3_a2_r5_s1", "m3_a2_r5_s2"], "b1": ["m4_b1_s0", "m4_b1_s1", "m4_b1_s2"]}

if __name__ == "__main__":
    out = {"groups": GROUPS}
    for split in ["dev", "test"]:
        point, boots, n = paired(GROUPS, split)
        res = {"n_scenes": n, "mAP": {}}
        for g, runs in GROUPS.items():
            per = [json.loads((ROOT / "out/runs" / r / f"metrics_{split}.json").read_text())["mAP"] for r in runs]
            lo, hi = np.percentile([b[g] for b in boots], [2.5, 97.5])
            res["mAP"][g] = {"mean": point[g], "seed_sd": float(np.std(per, ddof=1)), "ci95": [lo, hi]}
        d = [b["b1"] - b["b0"] for b in boots]
        lo, hi = np.percentile(d, [2.5, 97.5])
        res["b1-b0"] = {"point": point["b1"] - point["b0"], "ci95": [lo, hi], "p_le_0": float(np.mean(np.array(d) <= 0))}
        out[split] = res
        print(split, json.dumps(res, indent=1), flush=True)
    (ROOT / "out/m4/compare.json").write_text(json.dumps(out, indent=1))
