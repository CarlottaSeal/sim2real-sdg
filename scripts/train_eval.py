"""Train one seed on a synthetic set, then evaluate on the real dev set (and on test only with --test)."""
import argparse
import json
from pathlib import Path

from sim2real.detector import predict, train
from sim2real.evaluate import evaluate

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("syn")
    ap.add_argument("--run", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--test", action="store_true", help="also score the held-out test set (final numbers only)")
    a = ap.parse_args()

    run = Path("out/runs") / a.run
    w = run / "weights" / "last.pt"
    if not w.exists():
        w = train(a.syn, run, a.seed, **({"epochs": a.epochs} if a.epochs else {}))
    sets = [("dev", "out/gt/hope_video.json")] + ([("test", "out/gt/bop_val.json")] if a.test else [])
    for name, gt_path in sets:
        gt = json.loads(Path(gt_path).read_text())
        dets = predict(w, gt)
        (run / f"dets_{name}.json").write_text(json.dumps(dets))
        r = evaluate(gt, dets)
        (run / f"metrics_{name}.json").write_text(json.dumps(r, indent=1))
        print(f"[{a.run}] {name}: mAP {r['mAP']:.3f}  AP50 {r['AP50']:.3f}")


if __name__ == "__main__":
    main()
