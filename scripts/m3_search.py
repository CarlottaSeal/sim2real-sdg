"""M3: agent (a2) vs random-edit control (a3), interleaved, k rounds each, resumable.

Round 0 for both arms is the A1 baseline (configs/dr_v0.json, out/syn/a1_v0, run a1_s0).
Round r: proposal applied to the arm's best config so far -> 10k images (generation seed r, shared
by both arms) -> train seed 0 -> dev mAP + diagnostics. Nothing here reads the test set.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sim2real import stats  # noqa: E402
from sim2real.diagnose import diagnose  # noqa: E402
from sim2real.search import agent_prompt, apply, call_agent, random_proposal  # noqa: E402

ISAAC_PY = r"C:\Github\visual-dr-manipulation\.venv312\Scripts\python.exe"
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")
ENV = {"PYTHONPATH": str(ROOT)}
N_IMAGES = 10_000


def sh(cmd, log):
    import os
    with open(log, "a", encoding="utf-8") as f:
        r = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env={**os.environ, **ENV})
    if r.returncode:
        raise RuntimeError(f"failed ({r.returncode}): {' '.join(map(str, cmd))}, see {log}")


def load_round(arm_dir, r):
    d = arm_dir / f"round_{r}"
    return json.loads((d / "result.json").read_text()) if (d / "result.json").exists() else None


def arm_dir_of(arm, rep):
    return ROOT / "out" / "m3" / (f"rep{rep}" if rep else "") / arm


def name_of(arm, r, rep):
    return f"m3_{f'rep{rep}_' if rep else ''}{arm}_r{r}"


def run_round(arm, r, k, dev_gt, propose_only=False, rep=0):
    """rep 0 is the original search; repeats get their own directories, generation seeds and random draws."""
    arm_dir = arm_dir_of(arm, rep)
    d = arm_dir / f"round_{r}"; d.mkdir(parents=True, exist_ok=True)
    if (d / "result.json").exists():
        return
    rounds = [load_round(arm_dir, i) for i in range(r)]
    best = max(rounds, key=lambda x: x["dev_mAP"])

    if not (d / "config.json").exists():
        if arm == "a3":
            prop = random_proposal(best["config"], np.random.default_rng(1000 + 100 * rep + r))
        else:
            history = [{"round": x["round"], "changes": x["changes"], "rationale": x["rationale"],
                        "dev_mAP": x["dev_mAP"], "dev_AP50": x["dev_AP50"], "dev_recall": x["dev_recall"]} for x in rounds]
            prev = rounds[-1]
            st = {"training_set_of_latest_round": prev["train_stats"], "dev_labels": stats.coco(dev_gt)}
            prompt = agent_prompt(best["config"], prev["diag"], st, history, k - r + 1)
            prop = call_agent(prompt, d / "agent", cfg=best["config"])
        cfg, errs = apply(best["config"], prop["changes"])
        assert not errs, errs
        (d / "proposal.json").write_text(json.dumps({**prop, "base_round": best["round"]}, indent=1))
        (d / "config.json").write_text(json.dumps(cfg, indent=1))
    if propose_only:
        return
    prop = json.loads((d / "proposal.json").read_text())
    cfg = json.loads((d / "config.json").read_text())

    syn = ROOT / "out" / "syn" / name_of(arm, r, rep)
    log = d / "log.txt"
    if not (syn / "boxes.jsonl").exists():
        sh([ISAAC_PY, "sdg/generate.py", "--config", str(d / "config.json"), "--n", str(N_IMAGES),
            "--out", str(syn), "--seed", str(100 * rep + r)], log)
        sh([PY, "sdg/finalize.py", str(syn)], log)
    run = name_of(arm, r, rep)
    if not (ROOT / "out" / "runs" / run / "metrics_dev.json").exists():
        sh([PY, "scripts/train_eval.py", str(syn), "--run", run, "--seed", "0"], log)
    diag = diagnose(dev_gt, json.loads((ROOT / "out" / "runs" / run / "dets_dev.json").read_text()))
    res = {"round": r, "arm": arm, "changes": prop["changes"], "rationale": prop["rationale"],
           "analysis": prop["analysis"], "base_round": prop["base_round"], "config": cfg,
           "dev_mAP": diag["mAP"], "dev_AP50": diag["AP50"], "dev_recall": diag["recall"],
           "diag": diag, "train_stats": stats.synthetic(syn), "agent_meta": prop.get("_meta")}
    (d / "result.json").write_text(json.dumps(res, indent=1))
    print(f"[m3] rep {rep} {arm} round {r}: dev mAP {diag['mAP']:.3f} (best so far {max(best['dev_mAP'], diag['mAP']):.3f}) "
          f"changes {prop['changes']}", flush=True)


def seed_round0(arm, dev_gt, rep=0):
    d = arm_dir_of(arm, rep) / "round_0"; d.mkdir(parents=True, exist_ok=True)
    if (d / "result.json").exists():
        return
    diag = json.loads((ROOT / "out" / "runs" / "a1_s0" / "diag_dev.json").read_text())
    res = {"round": 0, "arm": arm, "changes": {}, "rationale": "hand-set baseline DR v0", "analysis": "",
           "base_round": None, "config": json.loads((ROOT / "configs" / "dr_v0.json").read_text()),
           "dev_mAP": diag["mAP"], "dev_AP50": diag["AP50"], "dev_recall": diag["recall"], "diag": diag,
           "train_stats": stats.synthetic(ROOT / "out" / "syn" / "a1_v0"), "agent_meta": None}
    (d / "result.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--arms", nargs="+", default=["a3", "a2"])
    ap.add_argument("--only-propose", action="store_true", help="write round-1 proposals and stop (dry run)")
    ap.add_argument("--reps", type=int, nargs="+", default=[0], help="independent repeats of the whole search")
    a = ap.parse_args()
    dev_gt = json.loads((ROOT / "out" / "gt" / "hope_video.json").read_text())
    for rep in a.reps:
        for arm in a.arms:
            seed_round0(arm, dev_gt, rep)
        for r in range(1, a.rounds + 1):
            for arm in a.arms:
                run_round(arm, r, a.rounds, dev_gt, propose_only=a.only_propose, rep=rep)
            if a.only_propose:
                break
