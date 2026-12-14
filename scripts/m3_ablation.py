"""Leave-one-group-out ablation of the agent's best config (a2 round 5): revert one group of parameters to
DR v0, regenerate with the same generation seed, train seed 0, score dev only. Compared against m3_a2_r5 (seed 0)."""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sim2real.dr_schema import validate  # noqa: E402

ISAAC_PY = r"C:\Github\visual-dr-manipulation\.venv312\Scripts\python.exe"
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")
GROUPS = {
    "clutter": ["objects_per_image", "cluster_prob", "distractors", "distractor_size_m"],
    "camera": ["cam_distance_m", "cam_hfov_deg"],
    "light_material": ["object_roughness", "dome_intensity", "dome_tint", "point_lights", "point_intensity",
                       "point_radius_m", "table_textured_prob", "table_uv_scale"],
    "sensor": ["downscale_prob", "downscale_factor", "blur_prob", "blur_sigma_px", "motion_blur_prob",
               "motion_blur_px", "wb_shift", "contrast", "gamma", "noise_std", "jpeg_quality"],
}
SEED = 5


def sh(cmd, log):
    with open(log, "a", encoding="utf-8") as f:
        subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=True,
                       env={**os.environ, "PYTHONPATH": str(ROOT)})


if __name__ == "__main__":
    v0 = json.loads((ROOT / "configs/dr_v0.json").read_text())
    best = json.loads((ROOT / "out/m3/a2/round_5/config.json").read_text())
    changed = {k for k in best if best[k] != v0.get(k)}
    assert changed == {k for g in GROUPS.values() for k in g}, changed ^ {k for g in GROUPS.values() for k in g}
    out = {"full": json.loads((ROOT / "out/runs/m3_a2_r5/metrics_dev.json").read_text())["mAP"]}
    d = ROOT / "out/m3/ablation"; d.mkdir(parents=True, exist_ok=True)
    for g, keys in GROUPS.items():
        cfg = {**best, **{k: v0[k] for k in keys}}
        assert not validate(cfg)
        (d / f"no_{g}.json").write_text(json.dumps(cfg, indent=1))
        syn, run, log = ROOT / f"out/syn/abl_no_{g}", f"abl_no_{g}", d / f"no_{g}.log"
        if not (syn / "boxes.jsonl").exists():
            sh([ISAAC_PY, "sdg/generate.py", "--config", str(d / f"no_{g}.json"), "--n", "10000",
                "--out", str(syn), "--seed", str(SEED)], log)
            sh([PY, "sdg/finalize.py", str(syn)], log)
        if not (ROOT / "out/runs" / run / "metrics_dev.json").exists():
            sh([PY, "scripts/train_eval.py", str(syn), "--run", run, "--seed", "0"], log)
        out[f"no_{g}"] = json.loads((ROOT / "out/runs" / run / "metrics_dev.json").read_text())["mAP"]
        print(f"[abl] no_{g}: dev mAP {out[f'no_{g}']:.3f} (full {out['full']:.3f}, delta {out[f'no_{g}'] - out['full']:+.3f})", flush=True)
        (ROOT / "out/m3/ablation.json").write_text(json.dumps(out, indent=1))
