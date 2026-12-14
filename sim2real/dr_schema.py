"""Bounds for every DR parameter: the generator, random search and the agent all validate against this."""
SCHEMA = {
    "objects_per_image": ("int_range", 1, 20),
    "placement_half_extent_m": ("float", 0.1, 0.6),
    "pose_uniform_mix": ("float", 0.0, 1.0),
    "object_roughness": ("float_range", 0.05, 1.0),
    "cam_distance_m": ("float_range", 0.25, 1.5),
    "cam_elevation_deg": ("float_range", 5, 89),
    "cam_hfov_deg": ("float_range", 35, 90),
    "lookat_jitter_m": ("float", 0.0, 0.3),
    "dome_intensity": ("float_range", 50, 5000),
    "dome_tint": ("float", 0.0, 1.0),
    "point_lights": ("int_range", 0, 4),
    "point_intensity": ("float_range", 100, 100000),
    "point_radius_m": ("float_range", 0.005, 1.0),
    "table_textured_prob": ("float", 0.0, 1.0),
    "table_uv_scale": ("float_range", 0.25, 20),
    "distractors": ("int_range", 0, 15),
    "distractor_size_m": ("float_range", 0.01, 0.3),
    # clutter: probability that an object is placed touching an already placed one, and the gap kept between footprints
    "cluster_prob": ("float", 0.0, 1.0),
    "placement_gap_m": ("float", 0.0, 0.1),
    # camera-style degradations, applied after rendering
    "downscale_prob": ("float", 0.0, 1.0),
    "downscale_factor": ("float_range", 1.0, 4.0),
    "blur_prob": ("float", 0.0, 1.0),
    "blur_sigma_px": ("float_range", 0.0, 4.0),
    "motion_blur_prob": ("float", 0.0, 1.0),
    "motion_blur_px": ("float_range", 1.0, 15.0),
    "wb_shift": ("float", 0.0, 0.4),
    "contrast": ("float_range", 0.4, 1.5),
    "gamma": ("float_range", 0.5, 2.0),
    "noise_std": ("float_range", 0.0, 0.1),
    "jpeg_quality": ("float_range", 20, 100),
}
FIXED = {"image", "rt_subframes", "real_bg_prob"}  # real_bg_prob: M4 only, not searched


def validate(cfg):
    """Returns a list of error strings; empty means valid."""
    errs = []
    for k, v in cfg.items():
        if k in FIXED:
            continue
        if k not in SCHEMA:
            errs.append(f"{k}: unknown parameter")
            continue
        kind, lo, hi = SCHEMA[k]
        vals = v if kind.endswith("range") else [v]
        if kind.endswith("range") and (not isinstance(v, list) or len(v) != 2 or v[0] > v[1]):
            errs.append(f"{k}: must be [min, max] with min <= max")
            continue
        if kind.startswith("int") and any(int(x) != x for x in vals):
            errs.append(f"{k}: must be integers")
        for x in vals:
            if not lo <= x <= hi:
                errs.append(f"{k}: {x} outside [{lo}, {hi}]")
    for k in SCHEMA:
        if k not in cfg:
            errs.append(f"{k}: missing")
    return errs
