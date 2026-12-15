"""README figures: docs/figs/{results,search,ablation,samples,qualitative}.png."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
import sys  # noqa: E402
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "docs" / "figs"
OUT.mkdir(parents=True, exist_ok=True)
BLUE, GREY, LIGHT, TEXT, TEXT2 = "#257de0", "#9a9a9a", "#d0d0d0", "#191919", "#666666"
GOOD, BAD = "#0aac23", "#dc3c3d"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": LIGHT, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False})


def _dev_mean(runs):
    return float(np.mean([json.loads((ROOT / "out/runs" / r / "metrics_dev.json").read_text())["mAP"] for r in runs]))


def results():
    """Agent minus random search, per search and pooled: test difference with its paired interval, dev beside it."""
    m6 = json.loads((ROOT / "out/m6/final.json").read_text())
    from m6_final import runs_for  # noqa: E402
    rows = []
    for rep in [0, 1, 2]:
        dev = [_dev_mean(runs_for(arm, rep, m6["picked"][f"{arm}_rep{rep}"]["round"])[1]) for arm in ["a3", "a2"]]
        rows.append((f"search {rep + 1}", m6["diff"][f"a2_rep{rep}-a3_rep{rep}"], dev[1] - dev[0]))
    devs = [d for _, _, d in rows]
    rows.append(("pooled, 3 searches", m6["diff"]["a2-a3"], float(np.mean(devs))))
    fig, ax = plt.subplots(figsize=(7, 2.9), dpi=150)
    for i, (name, d, dv) in enumerate(rows):
        c = BLUE if name.startswith("pooled") else GREY
        ax.plot(d["ci95"], [i, i], color=c, lw=2, solid_capstyle="round")
        ax.plot(d["point"], i, "o", color=c, ms=8, mec="white", mew=2)
        ax.plot(dv, i, "D", ms=6, mfc="white", mec=TEXT2, mew=1.5)
        ax.text(0.118, i, f"{d['point']:+.3f}", va="center", ha="right", color=TEXT, fontsize=9)
        ax.text(0.148, i, f"{dv:+.3f}", va="center", ha="right", color=TEXT2, fontsize=9)
    ax.text(0.118, -0.75, "test", ha="right", color=TEXT, fontsize=9, fontweight="bold")
    ax.text(0.148, -0.75, "dev", ha="right", color=TEXT2, fontsize=9, fontweight="bold")
    ax.axvline(0, color=TEXT2, lw=1)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis(); ax.set_ylim(len(rows) - 0.5, -1.0)
    ax.set_xlim(-0.06, 0.15)
    ax.set_xticks([-0.05, -0.025, 0, 0.025, 0.05, 0.075, 0.1])
    ax.set_xlabel("agent minus random search, mAP\n(dot and line: test with paired 95% interval; diamond: dev, 3 seeds)")
    ax.grid(axis="x", color="#efefef")
    fig.suptitle("The agent wins on dev in every search; on test the pooled gain is within noise", x=0.01, ha="left",
                 color=TEXT, fontsize=11)
    fig.tight_layout(); fig.savefig(OUT / "results.png"); plt.close(fig)


def search():
    fig, ax = plt.subplots(figsize=(7, 3.2), dpi=150)
    base = None
    for arm, c, label in [("a3", GREY, "random search"), ("a2", BLUE, "agent")]:
        rs = [json.loads((ROOT / f"out/m3/{arm}/round_{r}/result.json").read_text()) for r in range(6)]
        x, y = [r["round"] for r in rs], [r["dev_mAP"] for r in rs]
        base = y[0]
        ok = [i for i in range(6) if y[i] >= 0.5]
        ax.plot([x[i] for i in ok], [y[i] for i in ok], color=c, lw=2, marker="o", ms=5, mec="white", mew=1.5)
        for i in range(6):
            if y[i] < 0.5:
                ax.annotate(f"{y[i]:.3f}, off scale\n(camera 1.3–1.5 m)", xy=(x[i], 0.503), xytext=(x[i], 0.565), ha="center",
                            color=TEXT2, fontsize=8, arrowprops=dict(arrowstyle="-|>", color=c, ls="--"))
        best = max(range(6), key=lambda i: y[i])
        ax.plot(x[best], y[best], "o", color=c, ms=10, mec="white", mew=2)
        ax.text(x[best], y[best] + 0.008, f"{y[best]:.3f}", ha="center", color=TEXT, fontsize=9)
        lx = 1 if arm == "a2" else 3
        ax.text(lx, y[lx] + (0.012 if arm == "a2" else -0.022), label, color=c if arm == "a2" else TEXT2, fontweight="bold", ha="center")
    ax.axhline(base, color=TEXT2, ls=":", lw=1)
    ax.text(0.1, base - 0.009, f"DR v0 {base:.3f}", color=TEXT2, fontsize=8)
    ax.set_ylim(0.5, 0.71); ax.set_xlim(-0.2, 5.6)
    ax.set_xticks(range(6), [f"round {i}" for i in range(6)])
    ax.set_ylabel("dev mAP (HOPE-Video), seed 0")
    ax.grid(axis="y", color="#efefef")
    ax.set_title("Each round: 10k images, train, score on real dev, propose the next config", loc="left", color=TEXT, fontsize=11)
    fig.tight_layout(); fig.savefig(OUT / "search.png"); plt.close(fig)


def ablation():
    a = json.loads((ROOT / "out/m3/ablation.json").read_text())
    rows = sorted([(k[3:], v - a["full"]) for k, v in a.items() if k != "full"], key=lambda t: t[1])
    names = {"sensor": "sensor degradation", "light_material": "lighting + material", "clutter": "clutter + occlusion",
             "camera": "camera distance + FOV"}
    fig, ax = plt.subplots(figsize=(7, 2.5), dpi=150)
    for i, (k, d) in enumerate(rows):
        ax.barh(i, d, color=BLUE if i == 0 else GREY, height=0.55)
        ax.text(d - 0.002, i, f"{d:+.3f}", va="center", ha="right", color=TEXT, fontsize=9)
    ax.axvspan(-0.01, 0.01, color="#f3f3f3", zorder=0)
    ax.text(0.012, 3, "grey band:\nseed noise ±0.01", va="center", color=TEXT2, fontsize=8)
    ax.set_yticks(range(len(rows)), [names[k] for k, _ in rows])
    ax.invert_yaxis(); ax.set_xlim(-0.095, 0.04); ax.axvline(0, color=TEXT2, lw=1)
    ax.set_xlabel(f"dev mAP change when the group is reverted to DR v0 (full config {a['full']:.3f})")
    ax.set_title("Most of the agent's gain comes from sensor degradation", loc="left", color=TEXT, fontsize=11)
    fig.tight_layout(); fig.savefig(OUT / "ablation.png"); plt.close(fig)


def samples():
    dev = json.loads((ROOT / "out/gt/hope_video.json").read_text())
    tiles = [("DR v0", ROOT / "out/syn/a1_v0/images/000_000001.jpg"),
             ("agent round 5", ROOT / "out/syn/m3_a2_r5/images/005_000001.jpg"),
             ("agent round 5 + 3DGS background", ROOT / "out/syn/m4_b1/images/005_000001.jpg"),
             ("real dev frame (HOPE-Video)", ROOT / dev["images"][900]["file_name"].replace("\\", "/"))]
    fig, axs = plt.subplots(1, 4, figsize=(12, 2.6), dpi=150)
    for ax, (t, p) in zip(axs, tiles):
        ax.imshow(Image.open(p).convert("RGB").resize((640, 480)))
        ax.set_title(t, fontsize=9, color=TEXT); ax.axis("off")
    fig.tight_layout(); fig.savefig(OUT / "samples.png"); plt.close(fig)


def _iou(a, b):
    ax0, ay0, aw, ah = a; bx0, by0, bw, bh = b
    iw = max(0, min(ax0 + aw, bx0 + bw) - max(ax0, bx0)); ih = max(0, min(ay0 + ah, by0 + bh) - max(ay0, by0))
    return iw * ih / (aw * ah + bw * bh - iw * ih + 1e-9)


def qualitative(thr=0.5):
    gt = json.loads((ROOT / "out/gt/hope_video.json").read_text())
    names = {c["id"]: c["name"] for c in gt["categories"]}
    anns = {}
    for a in gt["annotations"]:
        if not a["ignore"]:
            anns.setdefault(a["image_id"], []).append(a)

    def per_image(run):
        d = {}
        for x in json.loads((ROOT / "out/runs" / run / "dets_dev.json").read_text()):
            if x["score"] >= thr:
                d.setdefault(x["image_id"], []).append(x)
        return d

    def hits(dets, g):
        return [any(_iou(x["bbox"], a["bbox"]) >= 0.5 and x["category_id"] == a["category_id"] for a in g) for x in dets]

    A, B = per_image("a1_s0"), per_image("m3_a2_r5")
    score = {i: sum(hits(B.get(i, []), g)) - sum(hits(A.get(i, []), g)) for i, g in anns.items() if len(g) >= 6}
    img_id = max(score, key=score.get)
    im = next(i for i in gt["images"] if i["id"] == img_id)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.9), dpi=150)
    for ax, (title, D) in zip(axs, [("DR v0 (A1)", A), ("agent round 5 (A2)", B)]):
        img = Image.open(ROOT / im["file_name"].replace("\\", "/")).convert("RGB")
        dr = ImageDraw.Draw(img)
        dets, ok = D.get(img_id, []), hits(D.get(img_id, []), anns[img_id])
        for x, h in zip(dets, ok):
            x0, y0, w, hh = x["bbox"]
            dr.rectangle([x0, y0, x0 + w, y0 + hh], outline=GOOD if h else BAD, width=3)
            dr.text((x0 + 3, y0 + 2), names[x["category_id"]], fill=GOOD if h else BAD)
        ax.imshow(img); ax.axis("off")
        ax.set_title(f"{title}: {sum(ok)} correct, {len(ok) - sum(ok)} wrong of {len(anns[img_id])} objects", fontsize=9, color=TEXT)
    fig.text(0.01, 0.01, f"Real dev frame {im['scene']}, detections with score ≥ {thr}. Green = right class and IoU ≥ 0.5; red = wrong.",
             fontsize=8, color=TEXT2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96)); fig.savefig(OUT / "qualitative.png"); plt.close(fig)
    print("qualitative:", im["file_name"], score[img_id])


if __name__ == "__main__":
    results(); search(); ablation(); samples(); qualitative()
