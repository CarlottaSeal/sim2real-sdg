"""Next-config proposals for the M3 search: the LLM agent (A2) and the random-edit control (A3)."""
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from sim2real.dr_schema import FIXED, SCHEMA, validate

ROOT = Path(__file__).resolve().parents[1]
MEANING = {
    "objects_per_image": "number of HOPE objects placed per image",
    "placement_half_extent_m": "objects are placed inside a square of this half size on the table",
    "pose_uniform_mix": "0 = rest poses by physical stability (mostly lying flat), 1 = all stable rest poses equally likely",
    "object_roughness": "material roughness of the objects",
    "cam_distance_m": "camera distance to the look-at point",
    "cam_elevation_deg": "camera elevation above the table plane (90 = straight down)",
    "cam_hfov_deg": "horizontal field of view",
    "lookat_jitter_m": "random offset of the look-at point from the object centroid",
    "dome_intensity": "ambient dome light intensity",
    "dome_tint": "random colour tint of the dome light (0 = white)",
    "point_lights": "number of sphere lights",
    "point_intensity": "sphere light intensity",
    "point_radius_m": "sphere light radius (larger = softer shadows)",
    "table_textured_prob": "probability the table has a procedural texture instead of a flat colour",
    "table_uv_scale": "texture tiling on the table",
    "distractors": "number of primitive distractor shapes (cubes, cylinders, spheres, cones, capsules)",
    "distractor_size_m": "distractor size",
    "cluster_prob": "probability an object is placed touching an already placed object (creates occlusion when viewed obliquely)",
    "placement_gap_m": "minimum gap between object footprints",
    "downscale_prob": "probability of rendering detail loss by downscaling then upscaling the image",
    "downscale_factor": "downscale factor",
    "blur_prob": "probability of Gaussian blur",
    "blur_sigma_px": "Gaussian blur sigma in pixels",
    "motion_blur_prob": "probability of linear motion blur",
    "motion_blur_px": "motion blur half length in pixels",
    "wb_shift": "max per-channel white balance gain deviation",
    "contrast": "contrast multiplier around mid grey",
    "gamma": "gamma applied after contrast",
    "noise_std": "Gaussian sensor noise std (image in [0, 1])",
    "jpeg_quality": "JPEG quality of an extra compression pass (>= 95 means none)",
}
SCHEMA_OUT = {
    "type": "object",
    "properties": {
        "analysis": {"type": "string"},
        "changes": {"type": "object", "description": "parameter name -> new value (number, or [min, max] for range parameters)"},
        "rationale": {"type": "string"},
    },
    "required": ["analysis", "changes", "rationale"],
    "additionalProperties": False,
}


def apply(cfg, changes):
    new = dict(cfg)
    new.update(changes)
    errs = [f"{k}: not a tunable parameter" for k in changes if k in FIXED]
    return new, errs + validate(new)


def random_proposal(cfg, rng, n_params=3):
    """Control: n_params parameters, chosen at random, set to random values inside their bounds."""
    changes = {}
    for k in rng.choice(sorted(SCHEMA), n_params, replace=False):
        kind, lo, hi = SCHEMA[k]
        if kind == "int_range":
            v = sorted(int(x) for x in rng.integers(lo, hi + 1, 2)); changes[k] = v
        elif kind == "float_range":
            v = sorted(float(round(x, 3)) for x in rng.uniform(lo, hi, 2)); changes[k] = v
        else:
            changes[k] = float(round(rng.uniform(lo, hi), 3))
    return {"analysis": "random control", "changes": changes, "rationale": "random"}


def agent_prompt(cfg, diag, stats, history, rounds_left):
    schema = {k: {"kind": v[0], "min": v[1], "max": v[2], "meaning": MEANING[k]} for k, v in SCHEMA.items()}
    tunable = {k: v for k, v in cfg.items() if k not in FIXED}
    return "\n\n".join([
        f"Rounds left including the next one: {rounds_left}.",
        "Schema:\n" + json.dumps(schema, indent=1),
        "Current config:\n" + json.dumps(tunable, indent=1),
        "History (oldest first):\n" + json.dumps(history, indent=1),
        "Latest dev diagnostics:\n" + json.dumps(diag, indent=1),
        "Training set vs dev label statistics:\n" + json.dumps(stats, indent=1),
        "Propose the next config.",
    ])


def call_agent(prompt, log_dir, model="claude-opus-5-5", effort="high", retries=2, cfg=None):
    """claude -p with no tools, a fixed system prompt and schema-constrained output. Logs every exchange."""
    log_dir = Path(log_dir); log_dir.mkdir(parents=True, exist_ok=True)
    system = (ROOT / "prompts" / "agent_system.md").read_text()
    empty = log_dir / "_cwd"; empty.mkdir(exist_ok=True)
    msg = prompt
    for attempt in range(retries + 1):
        (log_dir / f"prompt_{attempt}.txt").write_text(msg, encoding="utf-8")
        t0 = time.time()
        r = subprocess.run(["claude", "-p", "--tools", "", "--strict-mcp-config", "--no-session-persistence",
                            "--model", model, "--effort", effort, "--system-prompt", system,
                            "--json-schema", json.dumps(SCHEMA_OUT), "--output-format", "json"],
                           input=msg, capture_output=True, text=True, encoding="utf-8", cwd=empty, timeout=1800)
        (log_dir / f"response_{attempt}.json").write_text(r.stdout or r.stderr, encoding="utf-8")
        out = json.loads(r.stdout)
        if out.get("is_error"):
            raise RuntimeError(out.get("result"))
        prop = out["structured_output"]
        prop["_meta"] = {"model": list(out.get("modelUsage", {"?": 0}))[0], "effort": effort, "attempt": attempt,
                         "seconds": round(time.time() - t0, 1), "usage": out.get("usage", {})}
        _, errs = apply(cfg, prop["changes"])
        if not errs:
            return prop
        msg = prompt + "\n\nYour previous proposal was rejected:\n" + json.dumps(prop["changes"]) + \
            "\nErrors:\n" + "\n".join(errs) + "\nPropose again."
    raise RuntimeError(f"agent proposals invalid after {retries + 1} attempts: {errs}")
