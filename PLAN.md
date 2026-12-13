# sim2real-sdg: plan

Synthetic data from Isaac Sim Replicator, evaluated on real images. Detect the 28 HOPE grocery objects in real photos with a detector trained only on synthetic data, find where the gap is, and test two ways of closing it: an LLM agent that edits the randomization config from failure diagnostics, and real backgrounds reconstructed with 3D Gaussian Splatting.

Everything runs on one RTX 5070 Ti (16 GB), Windows 11, 31 GB RAM. Nothing here needs a rented GPU.

## Questions

1. How far does a detector trained only on Replicator data get on real HOPE images, and which failures make up the gap (object, occlusion, lighting, size, confusion between similar objects)?
2. Does an LLM agent that reads those diagnostics and edits the generator config close more of the gap than a random-search control with the same number of rounds and images?
3. Do real backgrounds (3DGS reconstructions of real tabletops) help more than procedurally randomized ones, at the same image count?

## Data

| Role | Source | Use |
|---|---|---|
| Object models | BOP HOPE `models` (28 textured meshes) | Loaded into Replicator |
| Dev set (real) | HOPE-Video, 10 sequences, ~2000 frames | Diagnostics, agent feedback, all tuning |
| Test set (real) | BOP HOPE validation images (public GT) | Final numbers only |
| Real backgrounds | Own phone captures of tabletops, reconstructed with 3DGS | Arm B1 |

2D box ground truth comes from projecting the meshes with the GT poses and intrinsics; where BOP provides visible masks, boxes are taken from those (modal boxes).

**Red line.** The agent and every tuning decision see the dev set only. The test set is evaluated once for the baseline and once per final model. Anything tuned on the test set is reported as such or dropped.

## Experiment arms

All arms in a comparison get the same number of synthetic images and the same detector training budget, with 3 training seeds each.

| Arm | Generator config | Question |
|---|---|---|
| A1 | Hand-set Replicator DR, v0 | Baseline |
| A2 | A1, then k rounds of agent edits | 2 |
| A3 | A1, then k rounds of random edits within the same parameter space | 2 (control) |
| B1 | A1's config, backgrounds rendered from 3DGS reconstructions | 3 |
| B0 | A1's config, same count, procedural backgrounds only | 3 (control, = A1 resampled) |

The random-search control is not optional. The shoulder study in visual-dr-manipulation showed that without an equal-compute control a method's gain can look three times larger than it is.

## Agent (A2)

- LLM with tool calling through the Claude API. The model id and per-run cost are fixed and logged at the start of M3.
- Tools: `get_diagnostics(round)`, `get_config()`, `propose_config(changes, rationale)`, `launch_round()`. `propose_config` validates every change against a schema with hard bounds; invalid changes are rejected with the reason, not clamped silently.
- The agent never sees test images or test metrics.
- Every round logs the diagnostics shown, the proposed changes, the rationale, and the dev result, so the run can be audited and replayed.
- Budget: k rounds (target k = 4-6), fixed before the run.

## Diagnostics (M2)

Per round, on the dev set:

- COCO mAP@[.5:.95] and AP50, overall and per object.
- Recall split by visible fraction (occlusion), box size, and lighting where labeled.
- Error breakdown: missed, mislocalized, wrong class, background false positive.
- Confusion pairs between visually similar objects.
- A few worst-case crops per category saved as images.

These double as the agent's input, so they have to be compact and numeric, with crops as optional evidence.

## Milestones

| | Work | Done when |
|---|---|---|
| M0 | Download BOP HOPE and HOPE-Video; check the HOPE-Video GT format; box GT from poses; split; eval script on GT-as-prediction gives mAP 1.0 | Dev and test loaders and the evaluator pass sanity checks |
| M1 | Replicator scene: 28 HOPE meshes, table, lights, camera, DR v0; writer outputs RGB + tight 2D boxes + instance masks; measure images per hour | 10k images generated; render throughput known |
| M2 | Detector training (start with an off-the-shelf YOLO-class model, fixed recipe); A1 on dev and test, 3 seeds; diagnostics report | Baseline numbers with seed spread; a written account of where the gap is |
| M3 | Agent loop (A2) and random-search control (A3), same k and images | A2 vs A3 on dev, then once on test |
| M4 | Capture 5-10 real tabletops, train 3DGS, render background views; B1 vs B0 | Background comparison on dev, then test |
| M5 | README with figures, report, interview notes | Repo public |
| M6 (stretch) | 6D pose on the same data, or a photoreal pass (Stable Diffusion + ControlNet locally, or Cosmos on a rented GPU) | Only if M0-M5 are done |

Each round of generate → train → evaluate should stay under about an hour, or the agent loop can't run enough rounds. M1 measures whether that holds; if not, the image count per round comes down before anything else changes.

## Risks

- **HOPE-Video GT.** If its poses are not usable as 2D boxes, the dev set becomes a split of BOP HOPE validation by scene, which makes both sets smaller.
- **Small test set.** About 50 scenes. Report seed spread and bootstrap intervals over images, and don't read differences inside them.
- **Mesh and texture quality.** Toy-grocery textures are printed packaging; if the meshes render poorly, the gap will be dominated by appearance, which is fine to report but limits what the agent can fix.
- **Agent overfits the dev set.** Same mechanism as tuning on test, one level up. The test set catches it; report the dev-test difference per arm.
- **Replicator API changes.** Isaac Sim 6.2 ships omni.replicator.core 1.13 and the isaacsim.replicator.* extensions; examples written for older versions may not run as-is.
- **3DGS backgrounds vs objects.** Compositing rendered objects onto rendered backgrounds needs consistent camera and lighting. Start with 2D compositing from matched views; importing reconstructions into Isaac Sim through NuRec is a later option, not a dependency.

## Out of scope

- Real robot, grasping.
- Training any large generative model.
- Cosmos models locally: the Transfer2.5-2B model card lists 65.4 GB of VRAM, and Cosmos 3 Nano's local mode was tested on Linux with ~128 GB of system RAM.
