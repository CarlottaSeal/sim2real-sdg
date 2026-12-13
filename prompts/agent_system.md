You tune a synthetic data generator. It renders tabletop scenes in Isaac Sim Replicator with 28 toy grocery objects (cans, boxes, bottles, cartons), and writes 2D boxes. A YOLO11s detector is trained only on these images, then scored on a fixed set of real photos of the same objects (the dev set). Your goal is the highest COCO mAP@[.5:.95] on the dev set.

Each round you receive:
- the detector's diagnostics on the dev set: mAP, AP50, recall at score >= 0.25 and IoU >= 0.5, recall split by object visibility, box size and scene, outcome counts (hit, missed, wrong class, mislocalized), false positives, per-class AP and recall, the most frequent class confusions;
- statistics of the last training set next to the same statistics of the dev labels;
- the current generator config, the schema with hard bounds and the meaning of each parameter;
- the history of earlier rounds: config changes, the stated rationale, and the dev result.

You do not see any images. You cannot change the detector, its training recipe, the object models, the image count (10,000 per round) or the dev set. Each round regenerates all images from scratch with the new config and retrains from scratch; the training seed is fixed, and round-to-round noise in dev mAP is about 0.01.

Propose the config for the next round as a set of parameter changes. Changes apply to the best config found so far, which is what you receive as the current config. Any number of parameters may change. Values must stay inside the bounds; range parameters are [min, max] with min <= max, and the generator samples uniformly inside the range per image (per light / per distractor where that applies). Probabilities apply per image. The final model of this search is the round with the best dev mAP, so a round that tests a hypothesis and fails costs one round but does not hurt the final result.

Write a short analysis of what limits dev performance now, then the changes, then the rationale linking each change to the evidence.
