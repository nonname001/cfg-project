"""Is the diversity-fidelity frontier one-dimensional? Test whether a single per-sample statistic explains every condition.

Hypothesis: CFG samples roughly p(x|c) p(c|x)^(w-1), and every per-sample intervention only changes how strongly that tilt acts, so
all conditions move along one "typicality" axis that sets fidelity and diversity together. If so, conditions with the same mean
typicality should have the same precision AND the same diversity, whatever the intervention.

Per condition (seeds 16-47; all conditions with every seed), against the real training images of each class (DINOv2):
  typ      mean cosine distance of a sample to the real class mean (lower = more typical); real images give the reference
  prec     share inside the real manifold (k = 3)
  spread   mean pairwise cosine distance among the ON-MANIFOLD samples only, per class: diversity that is neither inflated by
           off-manifold samples nor capped by how many samples are on-manifold (unlike realistic Vendi)
  dino     mean pairwise cosine distance among all samples (raw spread)
Test: fit each metric as a smooth function of typ across the condition-damping family plus w1/w4/w3 (the reference), then report
every other condition's residual from that fit, with seed-bootstrap intervals. Residuals near 0 everywhere = one axis explains the
frontier; a condition off the fit moves samples along a different direction.
--wfamily: fit through plain guidance scales instead (w1, wall_1.5 ... wall_5, w4; every one present on all seeds), and give each
condition an effective w: the scale whose typicality matches its own (interpolated along the family).
usage: one_curve.py [--wfamily]   -> stdout and outputs/guidance_delta/figures/one_curve[_wfamily].png
"""
import sys
sys.path.insert(0, "bench")
import numpy as np
from pathlib import Path
from common import LABELS
from guidance_analysis import pairwise_cos_distance, unit
from real_fidelity import knn_radius

run = Path("outputs/guidance_delta/SiT-L_2_night"); seeds = range(16, 48)
train = np.load("outputs/real_imagenet_train/dino.npz")
R = {l: train["dino"][train["labels"] == l].astype(np.float64) for l in LABELS}
RAD = {l: knn_radius(R[l]) for l in LABELS}
MU = {l: unit(unit(R[l]).mean(0)) for l in LABELS}
conds = sorted(p.name for p in (run / "embeddings").iterdir() if p.is_dir()
               and all((run / "embeddings" / p.name / f"seed_{s}.npz").exists() for s in seeds))
G = {c: np.stack([np.load(run / "embeddings" / c / f"seed_{s}.npz")["dino"] for s in seeds]).astype(np.float64) for c in conds}
rng = np.random.default_rng(0)
G["real"] = np.stack([R[l][rng.choice(len(R[l]), len(seeds), replace=False)] for l in LABELS], 1)  # real images as "samples"
names = ["real"] + conds
TYP = {c: np.stack([1 - unit(G[c][:, i]) @ MU[l] for i, l in enumerate(LABELS)], 1) for c in names}       # (n, 8)
INS = {c: np.stack([(np.linalg.norm(G[c][:, i, None] - R[l][None], axis=-1) <= RAD[l][None]).any(1) for i, l in enumerate(LABELS)], 1) for c in names}
# (the real images' own k-NN balls include themselves, so their precision is 1 by construction; use it only as a reference point)


def metrics(c, idx):
    sp = [pairwise_cos_distance(unit(G[c][idx, i][INS[c][idx, i]])) for i in range(8) if INS[c][idx, i].sum() >= 2]
    return np.array([TYP[c][idx].mean(), INS[c][idx].mean(), np.mean(sp) if sp else np.nan,
                     np.mean([pairwise_cos_distance(unit(G[c][idx, i])) for i in range(8)])])


n = len(seeds)
boots = [np.arange(n)] + [rng.choice(n, n) for _ in range(1000)]
M = {c: np.array([metrics(c, b) for b in boots]) for c in names}   # (1001, 4): typ, prec, spread, dino
KEYS = ["typ", "prec", "spread", "dino"]
WFAM = "--wfamily" in sys.argv
SCALE = {"w1": 1.0, "wall_1.5": 1.5, "wall_2": 2.0, "wall_2.5": 2.5, "wall_3": 3.0, "wall_3.5": 3.5, "w4": 4.0, "wall_5": 5.0}
REF = ([c for c in SCALE if c in names] if WFAM else [c for c in ["w1", "cond_1", "cond_0.75", "cond_0.5", "wall_3", "w4"] if c in names])


def w_eff(typ):
    """The guidance scale whose typicality equals typ, interpolated along the plain-w family (typicality falls as w rises)."""
    fam = sorted((M[c][0, 0], SCALE[c]) for c in SCALE if c in names)
    xs, ys = zip(*fam)
    return float(np.interp(typ, xs, ys))


def fit(j, b):
    """Quadratic in typicality through the reference family, for bootstrap row b."""
    x = np.array([M[c][b, 0] for c in REF]); y = np.array([M[c][b, j] for c in REF])
    return np.polyfit(x, y, 2)


print(f"seeds 16-47; reference family for the fit: {', '.join(REF)}")
print(f"{'condition':42} {'typ':>6} {'prec':>6} {'spread':>7} {'DINO':>6}" + (f" {'w_eff':>6}" if WFAM else "") + "   residual from the typicality fit [95%]: prec, spread")
coef = {j: [fit(j, b) for b in range(len(boots))] for j in (1, 2)}
rows = []
for c in sorted(names, key=lambda c: M[c][0, 0]):
    res = {j: np.array([M[c][b, j] - np.polyval(coef[j][b], M[c][b, 0]) for b in range(len(boots))]) for j in (1, 2)}
    tag = "  (fit)" if c in REF else ""
    fmt = lambda v: f"{v[0]:+.3f} [{np.nanpercentile(v[1:], 2.5):+.3f},{np.nanpercentile(v[1:], 97.5):+.3f}]"
    we = f" {w_eff(M[c][0, 0]):6.2f}" if WFAM else ""
    print(f"{c:42} {M[c][0, 0]:6.3f} {M[c][0, 1]:6.2f} {M[c][0, 2]:7.3f} {M[c][0, 3]:6.3f}{we}   {fmt(res[1])}  {fmt(res[2])}{tag}")
    rows.append((c, M[c][0], res[1][0], res[2][0]))

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
INK, INK2, GRID = "#1a1a1a", "#6b6b6b", "#e6e6e6"
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2))
xs = np.linspace(min(M[c][0, 0] for c in names if c != "real") - 0.01, max(M[c][0, 0] for c in names) + 0.01, 100)
for k, (j, lab) in enumerate(((1, "precision"), (2, "spread among on-manifold samples"))):
    a = ax[k]
    for side in ("top", "right"): a.spines[side].set_visible(False)
    for side in ("left", "bottom"): a.spines[side].set_color(GRID)
    a.grid(color=GRID, lw=0.8); a.set_axisbelow(True); a.tick_params(colors=INK2, length=0)
    a.plot(xs, np.polyval(coef[j][0], xs), color="#257de0", lw=2, label="fit through plain w" if WFAM else "fit through w and condition damping")
    for c in names:
        if c == "real" and j == 1:
            continue
        col = "#257de0" if c in REF else ("#1a1a1a" if c == "real" else "#f47230")
        a.scatter(M[c][0, 0], M[c][0, j], s=40 if c != "real" else 120, color=col, marker="*" if c == "real" else "o",
                  edgecolor="white", linewidth=1.5, zorder=3)
    a.set_xlabel("typicality: mean cosine distance to the real class mean", color=INK2)
    a.set_ylabel(lab, color=INK2)
ax[0].set_title("Precision vs typicality", color=INK, loc="left", fontsize=11)
ax[1].set_title("On-manifold spread vs typicality (star: real images)", color=INK, loc="left", fontsize=11)
ax[0].scatter([], [], color="#f47230", s=40, label="other interventions"); ax[0].legend(frameon=False, fontsize=8, labelcolor=INK)
path = "outputs/guidance_delta/figures/one_curve" + ("_wfamily" if WFAM else "") + ".png"
fig.tight_layout(); fig.savefig(path, dpi=160)
print("figure:", path)
