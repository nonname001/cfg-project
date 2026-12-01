"""When does the generated class distribution drift away from the real one? Centre offset of the predicted clean image over time.

Generated: DINOv2 embeddings of x_hat at every step of the 16-seed run (w = 1 and w = 4, seeds 0-15; rows 0-48 of
analysis/embeddings/w*_seed_*.npz, row 49 the final image). Real reference at the same t: invert_real.py's xhat_t<t>, the model's
one-step prediction from real validation images noised to t with fresh noise. Comparing x_hat with x_hat at the same t avoids
comparing a blurry prediction with a sharp photograph.
Per t, per class: offset between the generated and the real-derived centre (unit embeddings), against the offset of same-size
random subsets of the real-derived set (sampling noise); and each set's spread around its own centre. At t = 1, the final images
against the real images themselves.
usage: offset_over_t.py
"""
import sys
sys.path.insert(0, "bench")
import numpy as np
from pathlib import Path
from common import LABELS
from guidance_analysis import unit

O = Path("outputs/guidance_delta"); INV = O / "SiT-L_2_invert"
imgs = sorted(int(p.stem.split("_")[1]) for p in (INV / "embeddings" / "xhat_t0.1").glob("seed_*.npz"))
TS = [0.1, 0.2, 0.3, 0.4, 0.6, 0.8]
GEN = {w: np.stack([np.load(O / "SiT-L_2_16seeds" / "analysis" / "embeddings" / f"{w}_seed_{s}.npz")["dino"] for s in range(16)]).astype(np.float64)
       for w in ("w1", "w4")}  # (16 seeds, 50 rows, 8 classes, 768)
val = np.load("outputs/real_imagenet_val/dino.npz")
rng = np.random.default_rng(0)


def offset_spread(G, Rr):
    """G: (16, 8, D) generated, Rr: (n, 8, D) real-derived. Per-class means of: offset, noise baseline, spreads."""
    off, base, sg, sr = [], [], [], []
    for i in range(8):
        g, r = unit(G[:, i]), unit(Rr[:, i]); mr = r.mean(0)
        off.append(np.linalg.norm(g.mean(0) - mr))
        base.append(np.mean([np.linalg.norm(r[rng.choice(len(r), len(g), replace=len(g) > len(r))].mean(0) - mr) for _ in range(200)]))
        sg.append(np.sqrt(((g - g.mean(0)) ** 2).sum(1).mean())); sr.append(np.sqrt(((r - mr) ** 2).sum(1).mean()))
    return np.mean(off), np.mean(base), np.mean(sg), np.mean(sr)


print(f"real-derived x_hat from {len(imgs)} validation images per class; generated from 16 seeds")
print(f"{'t':>5} {'w1: offset':>11} {'w4: offset':>11} {'noise':>7}   {'spread w1':>9} {'spread w4':>9} {'spread real':>11}")
for t in TS + [1.0]:
    if t < 1:
        Rr = np.stack([np.load(INV / "embeddings" / f"xhat_t{t:g}" / f"seed_{j}.npz")["dino"] for j in imgs]).astype(np.float64)
        k = int(round(t * 49))
    else:
        Rr = np.stack([val["dino"][val["labels"] == l][imgs] for l in LABELS], 1).astype(np.float64); k = 49
    r1, r4 = offset_spread(GEN["w1"][:, k], Rr), offset_spread(GEN["w4"][:, k], Rr)
    print(f"{t:5.2f} {r1[0]:11.3f} {r4[0]:11.3f} {r1[1]:7.3f}   {r1[2]:9.3f} {r4[2]:9.3f} {r1[3]:11.3f}")
