"""Split the real-vs-generated gap into the model's noise-to-image map and guidance, using inverted real images (invert_real.py).

Sets of images per class (DINOv2 embeddings), all with the same count per class (the images inverted, n per class):
  real            the validation images themselves
  inv_w1          w = 1 from each real image's recovered noise (reconstruction; should match real)
  inv_w4          w = 4 from the same noise: guidance applied to a real image's own starting point
  gen_w4, gen_w1  w = 4 / w = 1 from random noise (seeds 16..16+n-1 of SiT-L_2_night): what the model normally produces
Per set: precision against the 1,300 training images, offset of the class centre from the real training centre, spread around its
own centre, on-manifold spread, effective number of K = 8 subclusters used and the share in the most-used one.
The decomposition reads off the rows: real -> inv_w4 is what guidance does to real content; inv_w4 -> gen_w4 is what remains, the
difference between the noise the model is given and the noise real images correspond to (the model's noise-to-image map).
Per image: does guidance keep the real image's subcluster, as a function of how common that subcluster is among real images; and
how atypical (mean square, low-band share) the recovered noise of images from rare vs common subclusters is.
Intervals: 1000 random half-samples of the images (offset, spread and subcluster counts depend on the whole set, so a bootstrap's
duplicates would bias them), centered on the full-sample value and scaled by 1/sqrt(2).
usage: invert_analysis.py [--k 8]
"""
import sys
sys.path.insert(0, "bench")
import numpy as np
from pathlib import Path
from common import LABELS
from guidance_analysis import pairwise_cos_distance, unit
from real_fidelity import knn_radius

K = 8
O = Path("outputs/guidance_delta"); INV = O / "SiT-L_2_invert"
imgs = sorted(int(p.stem.split("_")[1]) for p in (INV / "embeddings" / "inv_w4").glob("seed_*.npz"))
n = len(imgs)
tab = np.load(O / "analysis" / f"subclusters_k{K}.npz")
train = np.load("outputs/real_imagenet_train/dino.npz"); val = np.load("outputs/real_imagenet_val/dino.npz")
TR = {l: train["dino"][train["labels"] == l].astype(np.float64) for l in LABELS}; RAD = {l: knn_radius(TR[l]) for l in LABELS}
MU = {l: unit(TR[l]).mean(0) for l in LABELS}
emb = lambda run, c, seeds: np.stack([np.load(run / "embeddings" / c / f"seed_{s}.npz")["dino"] for s in seeds]).astype(np.float64)
S = {"real": np.stack([val["dino"][val["labels"] == l][imgs] for l in LABELS], 1).astype(np.float64),
     "inv_w1": emb(INV, "inv_w1", imgs), "inv_w4": emb(INV, "inv_w4", imgs),
     "gen_w4": emb(O / "SiT-L_2_night", "w4", range(16, 16 + n)), "gen_w1": emb(O / "SiT-L_2_night", "w1", range(16, 16 + n))}
INS = {c: np.stack([(np.linalg.norm(X[:, i, None] - TR[l][None], axis=-1) <= RAD[l][None]).any(1) for i, l in enumerate(LABELS)], 1) for c, X in S.items()}
SUB = {c: np.stack([np.argmax(unit(X[:, i]) @ tab[f"centroids_{l}"].T, 1) for i, l in enumerate(LABELS)], 1) for c, X in S.items()}


def stats(c, idx):
    X, out = S[c], []
    off, spr, osp, eff, top = [], [], [], [], []
    for i, l in enumerate(LABELS):
        U = unit(X[idx, i]); m = U.mean(0)
        off.append(np.linalg.norm(m - MU[l])); spr.append(np.sqrt(((U - m) ** 2).sum(1).mean()))
        ins = INS[c][idx, i]
        if ins.sum() >= 2: osp.append(pairwise_cos_distance(U[ins]))
        q = np.bincount(SUB[c][idx, i], minlength=K) / len(idx)
        eff.append(np.exp(-(q[q > 0] * np.log(q[q > 0])).sum())); top.append(q.max())
    return np.array([INS[c][idx].mean(), np.mean(off), np.mean(spr), np.mean(osp), np.mean(eff), np.mean(top)])


rng = np.random.default_rng(0)
boots = [np.arange(n)] + [np.sort(rng.permutation(n)[: n // 2]) for _ in range(1000)]
KEYS = ["precision", "centre offset", "spread", "on-manifold spread", "subclusters used", "top share"]
B = {c: np.array([stats(c, b) for b in boots]) for c in S}
print(f"{n} images per class (validation images 0-{imgs[-1]}); generated sets use seeds 16-{15 + n}")
print(f"{'':8}" + "".join(f"{k:>22}" for k in KEYS))
for c in S:
    dev = lambda j: (B[c][1:, j] - B[c][1:, j].mean()) / np.sqrt(2) + B[c][0, j]
    print(f"{c:8}" + "".join(f"{B[c][0, j]:>10.3f} [{np.percentile(dev(j), 2.5):.2f},{np.percentile(dev(j), 97.5):.2f}]" for j in range(len(KEYS))))
print("\nreconstruction check (inv_w1 vs real, per image): DINO cosine",
      f"{np.mean([(unit(S['inv_w1'][:, i]) * unit(S['real'][:, i])).sum(1).mean() for i in range(8)]):.3f}")

# Per image: does guidance keep a real image's subcluster, by how common that subcluster is among real images?
share_of = np.stack([tab[f"share_{l}"][SUB["real"][:, i]] for i, l in enumerate(LABELS)], 1)  # real share of each image's subcluster
keep = SUB["inv_w4"] == SUB["real"]
dom = np.stack([SUB["inv_w4"][:, i] == np.argmax(tab[f"share_{l}"]) for i, l in enumerate(LABELS)], 1)
print("\nguidance applied to real images' own noise, by the commonness of the image's real subcluster (tertiles of real share):")
edges = np.quantile(share_of, [0, 1 / 3, 2 / 3, 1])
for a, b, name in ((edges[0], edges[1], "rare"), (edges[1], edges[2], "middle"), (edges[2], edges[3] + 1e-9, "common")):
    m = (share_of >= a) & (share_of < b)
    print(f"   {name:7} subclusters (real share {a:.2f}-{b:.2f}, {m.sum()} images): kept their subcluster {keep[m].mean():.2f}, "
          f"moved to the class's dominant subcluster {dom[m & ~keep].mean() if (m & ~keep).any() else float('nan'):.2f} of those that moved")

# Recovered noise: atypical for images from rare subclusters?
noise = [np.load(INV / "noise" / f"image_{j}.npz") for j in imgs]
ms = np.stack([z["ms"] for z in noise]); low = np.stack([z["low"] for z in noise])  # (n, 8)
print("\nrecovered noise (Gaussian: mean square 1, low-band share 0.048):")
for a, b, name in ((edges[0], edges[1], "rare"), (edges[1], edges[2], "middle"), (edges[2], edges[3] + 1e-9, "common")):
    m = (share_of >= a) & (share_of < b)
    print(f"   {name:7}: mean square {ms[m].mean():.3f}, low-band share {low[m].mean():.4f}")
print(f"   correlation across images of the subcluster's real share with mean square {np.corrcoef(share_of.ravel(), ms.ravel())[0, 1]:+.2f}, "
      f"with low-band share {np.corrcoef(share_of.ravel(), low.ravel())[0, 1]:+.2f}")
