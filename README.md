# sim2real-sdg

A detector trained only on Isaac Sim Replicator images, measured on real photos of the 28 HOPE grocery objects.
The project finds where the synthetic-to-real gap comes from, then tests two ways of closing it: an LLM agent that
reads failure diagnostics and edits the generator config, and real backgrounds reconstructed with 3D Gaussian
Splatting.

![test mAP per arm](docs/figs/results.png)

| Arm | What changes | Test mAP (3 seeds) |
| --- | --- | --- |
| A1 | Hand-set domain randomization (DR v0) | 0.554 ± 0.009 |
| A3 | Random search over the DR config, 5 rounds | 0.595 ± 0.015 |
| A2 | Agent search over the DR config, 5 rounds | **0.631 ± 0.016** |
| B1 | A2's config, real 3DGS backgrounds on half the images | 0.652 ± 0.009 |

Paired differences on the test set (scene bootstrap, 95% interval):

| Comparison | Test mAP difference |
| --- | --- |
| Agent vs random search (A2 − A3) | +0.036 [0.014, 0.064] |
| Agent vs DR v0 (A2 − A1) | +0.077 [0.035, 0.122] |
| Real backgrounds (B1 − A2) | +0.021 [−0.012, 0.045] |

The agent beats the random-search control by a margin the bootstrap separates from zero. Real backgrounds point the
same way but do not clear zero with 10 test scenes.

## Setup

- **Objects:** the 28 textured BOP HOPE meshes, converted to USD, dropped in stable resting poses.
- **Generator:** Isaac Sim 6.2 with Replicator, headless, path-traced at 640×480. 10k images take 15–25 minutes on one
  RTX 5070 Ti. Every image is randomized in object set and pose, distractor primitives, table texture, dome and point
  lights, camera distance, elevation and field of view. A post-render step applies camera-style degradations:
  downscaling, Gaussian and motion blur, white-balance shift, contrast, gamma, noise and JPEG compression.
- **Labels:** modal (visible-part) boxes. Replicator's occlusion ratio was always −1 in this version, so visibility
  comes from a point-splat z-buffer of the posed meshes. Checked against BOP's own visible boxes, it matches with a
  median IoU of 0.963.
- **Detector:** YOLO11s from COCO weights, 640 px, 30 epochs, no horizontal flips (labels are text).
- **Dev set (real):** HOPE-Video, 10 scenes, 2038 frames, 16,590 boxes. All tuning and every agent input comes from
  here.
- **Test set (real):** BOP HOPE validation, 10 scenes × 5 lightings, 50 images, 920 boxes. Scored once per final
  model and never used for a decision.
- **Intervals:** images within a scene are not independent, so intervals resample whole scenes. Arm comparisons
  resample the same scenes for both arms and report the interval of the difference.

![synthetic and real samples](docs/figs/samples.png)

## Where the gap was

DR v0 scores 0.986 mAP on held-out synthetic images and 0.516 on real dev. Diagnostics on dev split the misses:

- **Occlusion.** Recall drops to 0.05 for objects 10–30% visible, and only 0.7% of DR v0 boxes were under half
  visible.
- **Small objects.** Recall is 0.14 for boxes under 48 px.
- **Confusions.** About 10% of dev objects (1,699) are boxed with the wrong class, mostly cans seen from the top. All
  HOPE cans share the same lid, so part of this is not fixable from appearance.
- **Image quality.** Real frames are blurry, noisy and low in contrast; DR v0 renders were clean.

## Agent search

Each round generates 10k images from a config, trains one seed, scores real dev, and hands the results to the
proposer. Both arms start from DR v0 and always edit their best config so far. Within a round, both arms use the same
generation seed and training seed.

- **Agent (A2):** Claude, run through Claude Code in headless mode (`claude -p`) with every tool disabled, a fixed
  system prompt (`prompts/agent_system.md`) and a JSON-schema output of analysis, changes and rationale. It sees the
  current config with bounds and meanings, dev diagnostics (recall by visibility, size and scene, per-class AP, top
  confusions, false-positive types), dev label statistics next to the last training set's statistics, and the history
  of changes and scores. It never sees test. Out-of-bounds proposals go back to it with the validation errors. Each
  call took about 20 s; prompts and responses are kept in `out/m3/a2/round_*/agent/`.
- **Random search (A3):** each round sets 3 random parameters uniformly within their bounds.

![dev mAP per round](docs/figs/search.png)

The agent's first proposal attacked occlusion, object size and image quality at once and reached 0.626. Pushing
geometry harder in round 2 lost ground. The agent then restored the round-1 geometry and changed only appearance,
reaching 0.681 and 0.686. Random search found its best round (0.613) when it turned on motion blur. Its last draw put
the camera 1.3–1.5 m away and collapsed to 0.044.

### Which changes mattered

Starting from the agent's best config, one group of parameters at a time was reverted to DR v0, with the same
generation and training seeds (dev only):

![ablation](docs/figs/ablation.png)

Sensor degradation carries most of the gain. Lighting and clutter add about 0.02 each, and the camera changes show no
effect on their own. The four drops add to 0.124, less than the 0.163 gain over DR v0, so the groups also help each
other.

![qualitative](docs/figs/qualitative.png)

*A real dev frame chosen as the one where the agent's config gains the most correct detections, so it shows the
best case rather than a typical one.*

## Real backgrounds

Four indoor scenes from Mip-NeRF 360 (counter, kitchen, room, bonsai) were trained with 3DGS for 30k iterations each.
1500 close views per scene were rendered from training cameras pushed 25–70% of the way toward the scene centre, and
views with holes were dropped. In B1, half of the generated images have every pixel that is not an object or a
distractor replaced by one of these views, before the degradations are applied. The swap draws from its own random
stream, so B1 shares A2's scenes, boxes and degradations image for image. Only the backgrounds differ.

The result is +0.021 test mAP [−0.012, 0.045] and +0.003 on dev. This version has clear limits:

- Composited objects lose their contact shadows, and their lighting does not match the background.
- The scenes are public captures, not matched to the dev tabletops. Room is shot from seat height, and kitchen and
  bonsai often show a large central object.

## Limitations

- **One search per arm.** The comparison is one agent run against one random run; another random draw could land
  higher or lower.
- **Selection bias on dev.** Each arm's final config is the best of six seed-0 dev scores, so its dev numbers are
  optimistic. The test numbers are not affected by the choice.
- **Small test set.** 10 independent scenes give intervals of about ±0.1 mAP per arm. Paired differences are tighter
  but still wide.

## Layout

| Path | What it holds |
| --- | --- |
| `sdg/generate.py` | Replicator scene and per-image randomization (run with Isaac Sim's Python) |
| `sdg/finalize.py` | Modal boxes and YOLO labels from the generator's poses |
| `sim2real/` | GT loading, visibility, evaluation, diagnostics, degradations, config schema, agent and random proposals |
| `scripts/m0_*`, `m1_*` | Data download, ground truth, USD conversion, stable poses, textures |
| `scripts/train_eval.py` | Train one seed and score dev (and test with `--test`) |
| `scripts/m3_search.py` | The agent and random-search loop (resumable) |
| `scripts/m3_final.py`, `m3_ablation.py` | 3-seed finals with paired bootstrap; leave-one-group-out ablation |
| `scripts/m4_render_bg.py`, `m4_compare.py` | 3DGS background views; B1 vs B0 comparison |
| `scripts/m5_figures.py` | The figures above |
| `configs/` | DR v0 and the M4 config; the searched configs are under `out/m3/` |

`data/` and `out/` are not in the repository. The 3DGS training uses the
[graphdeco-inria gaussian-splatting](https://github.com/graphdeco-inria/gaussian-splatting) code.

## Data sources

- [HOPE dataset](https://github.com/swtyree/hope-dataset) (HOPE-Video, object meshes)
- [BOP benchmark, HOPE](https://bop.felk.cvut.cz/datasets/) (validation images and ground truth)
- [Mip-NeRF 360 scenes](https://jonbarron.info/mipnerf360/) (background captures)

The sample and qualitative figures include downsized frames from HOPE-Video and views rendered from Mip-NeRF 360
captures; those images belong to their authors.
