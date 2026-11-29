"""Causal test of the mid-block shared class code: conditions vs w4 on the same seeds (paired).

Per condition (DINOv2, against the 1,300 training images per class): typicality (mean cosine distance to the real class mean),
precision (k = 3), on-manifold spread (pairwise cosine distance among realistic samples), centre offset from the real class
centre, spread around its own centre, and effective number of K = 8 subclusters among realistic samples. Differences from w4:
per-sample means (typicality, precision) by paired seed bootstrap; set-level measures by paired half-samples scaled by 1/sqrt(2).
usage: latecode_compare.py <seed_lo> <seed_hi> cond ...
"""
import sys
sys.path.insert(0, "bench")
import numpy as np
from pathlib import Path
from common import LABELS
from guidance_analysis import pairwise_cos_distance, unit
from real_fidelity import knn_radius

lo, hi = int(sys.argv[1]), int(sys.argv[2]); conds = ["w4"] + [c for c in sys.argv[3:] if c != "w4"]
run = Path("outputs/guidance_delta/SiT-L_2_night"); seeds = range(lo, hi + 1); n = len(seeds)
tab = np.load("outputs/guidance_delta/analysis/subclusters_k8.npz")
train = np.load("outputs/real_imagenet_train/dino.npz")
R = {l: train["dino"][train["labels"] == l].astype(np.float64) for l in LABELS}; RAD = {l: knn_radius(R[l]) for l in LABELS}
MU = {l: unit(R[l]).mean(0) for l in LABELS}
G = {c: np.stack([np.load(run / "embeddings" / c / f"seed_{s}.npz")["dino"] for s in seeds]).astype(np.float64) for c in conds}
INS = {c: np.stack([(np.linalg.norm(G[c][:, i, None] - R[l][None], axis=-1) <= RAD[l][None]).any(1) for i, l in enumerate(LABELS)], 1) for c in conds}
TYP = {c: np.stack([1 - unit(G[c][:, i]) @ (MU[l] / np.linalg.norm(MU[l])) for i, l in enumerate(LABELS)], 1) for c in conds}


def setlevel(c, idx):
    sp, off, own, eff = [], [], [], []
    for i, l in enumerate(LABELS):
        U = unit(G[c][idx, i]); ins = INS[c][idx, i]
        if ins.sum() >= 2: sp.append(pairwise_cos_distance(U[ins]))
        off.append(np.linalg.norm(U.mean(0) - MU[l])); own.append(np.sqrt(((U - U.mean(0)) ** 2).sum(1).mean()))
        s = np.argmax(U[ins] @ tab[f"centroids_{l}"].T, 1); q = np.bincount(s, minlength=8) / max(len(s), 1)
        eff.append(np.exp(-(q[q > 0] * np.log(q[q > 0])).sum()) if len(s) else 0.0)
    return np.array([np.mean(sp), np.mean(off), np.mean(own), np.mean(eff)])


rng = np.random.default_rng(0)
boots = [rng.choice(n, n) for _ in range(1000)]
halves = [np.sort(rng.permutation(n)[: n // 2]) for _ in range(1000)]
full = {c: setlevel(c, np.arange(n)) for c in conds}
H = {c: np.array([setlevel(c, h) for h in halves]) for c in conds}
print(f"seeds {lo}-{hi}; differences from w4 [95%]")
print(f"{'':34} {'typicality':>22} {'precision':>22} {'on-manifold spread':>22} {'centre offset':>20} {'own spread':>20} {'subclusters':>20}")
for c in conds:
    def per(A):
        v = A[c].mean() - A["w4"].mean(); b = [A[c][x].mean() - A["w4"][x].mean() for x in boots]
        return f"{A[c].mean():.3f} ({v:+.3f} [{np.percentile(b, 2.5):+.3f},{np.percentile(b, 97.5):+.3f}])" if c != "w4" else f"{A[c].mean():.3f}"
    def st(j):
        if c == "w4": return f"{full[c][j]:.3f}"
        h = H[c][:, j] - H["w4"][:, j]; v = (h - h.mean()) / np.sqrt(2) + full[c][j] - full["w4"][j]
        return f"{full[c][j]:.3f} ({full[c][j] - full['w4'][j]:+.3f} [{np.percentile(v, 2.5):+.2f},{np.percentile(v, 97.5):+.2f}])"
    print(f"{c:34} {per(TYP):>22} {per({k: v.astype(float) for k, v in INS.items()}):>22} {st(0):>22} {st(1):>20} {st(2):>20} {st(3):>20}")
