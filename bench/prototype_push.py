"""Does the guidance vector point every sample toward the class prototype? (mechanistic hypothesis H1)

H1: SiT receives the class only through adaLN, and its class signal is largely the same for every sample (sections 12.2, 14.4).
Then Delta = f_cond - f_uncond contains a sample-independent "prototype" direction, and guidance multiplies it by w - 1 for every
sample: samples near the prototype barely move, samples in rare modes are pulled toward it.

Data: the 16-seed run's unguided (w = 1) trajectories, which store Delta and x_hat at every step without having been moved by it,
so Delta here is what guidance WOULD add from each state. Each sample's mode is its final image's real subcluster (K = 8) at w = 1,
and whether guidance moves it is read from the same seed's w = 4 final image.
Per sample i and step k:
  shared    fraction of ||Delta_ik||^2 along the class's mean Delta at step k (leave-one-out over the other 15 seeds)
  to_dom    cosine between Delta_ik and (mu_dom - x_hat_ik), mu_dom = mean real latent of the class's dominant subcluster
  to_own    cosine between Delta_ik and (mu_own - x_hat_ik), mu_own = mean real latent of the sample's own w1 subcluster
            (both from the validation latents; subclusters with fewer than 3 validation images are skipped for to_own)
  rel       ||Delta_ik|| / ||f_cond,ik||: how hard guidance pushes this sample relative to its own velocity
Compared between samples already in the dominant subcluster at w1, samples guidance moves INTO it (w1 elsewhere, w4 dominant),
and samples it leaves elsewhere. Guided channels only (the 3 channels CFG acts on).
usage: prototype_push.py
"""
import sys
sys.path.insert(0, "bench")
import numpy as np
from pathlib import Path
from common import GUIDED_CHANNELS, LABELS
from guidance_analysis import unit

O = Path("outputs/guidance_delta"); RUN = O / "SiT-L_2_16seeds"; SEEDS = range(16)
tab = np.load(O / "analysis" / "subclusters_k8.npz"); lat = np.load(O / "analysis" / "val_latents.npz")
STEPS = [3, 6, 10, 15, 20, 28, 35]
sub = {}
for w in ("w1", "w4"):
    D = np.stack([np.load(RUN / "analysis" / "embeddings" / f"{w}_seed_{s}.npz")["dino"][-1] for s in SEEDS]).astype(np.float64)
    sub[w] = np.stack([np.argmax(unit(D[:, i]) @ tab[f"centroids_{l}"].T, 1) for i, l in enumerate(LABELS)], 1)  # (16, 8)
dom = np.array([np.argmax(tab[f"share_{l}"]) for l in LABELS])
group = np.where(sub["w1"] == dom, "already dominant", np.where(sub["w4"] == dom, "moved to dominant", "kept elsewhere"))
proto = {}
for i, l in enumerate(LABELS):
    z = lat[f"z_{l}"][:, :GUIDED_CHANNELS].reshape(len(lat[f"z_{l}"]), -1).astype(np.float64); vs = tab[f"val_sub_{l}"]
    proto[l] = {k: z[vs == k].mean(0) for k in range(8) if (vs == k).sum() >= 3}
res = {g: {m: {k: [] for k in STEPS} for m in ("shared", "to_dom", "to_own", "rel")} for g in np.unique(group)}
traj = [np.load(RUN / "w1" / f"seed_{s}" / "trajectory.npz") for s in SEEDS]
for k in STEPS:
    Dk = np.stack([t["delta"][k][:, :GUIDED_CHANNELS] for t in traj]).reshape(16, 8, -1).astype(np.float64)
    Xk = np.stack([t["x_hat"][k][:, :GUIDED_CHANNELS] for t in traj]).reshape(16, 8, -1).astype(np.float64)
    Fk = np.stack([t["f_cond"][k][:, :GUIDED_CHANNELS] for t in traj]).reshape(16, 8, -1).astype(np.float64)
    for i, l in enumerate(LABELS):
        for s in range(16):
            d = Dk[s, i]; m = np.delete(Dk[:, i], s, 0).mean(0)
            g = group[s, i]
            res[g]["shared"][k].append((d @ m) ** 2 / (d @ d) / (m @ m))
            if dom[i] in proto[l]:
                v = proto[l][dom[i]] - Xk[s, i]; res[g]["to_dom"][k].append(d @ v / np.linalg.norm(d) / np.linalg.norm(v))
            if sub["w1"][s, i] in proto[l]:
                v = proto[l][sub["w1"][s, i]] - Xk[s, i]; res[g]["to_own"][k].append(d @ v / np.linalg.norm(d) / np.linalg.norm(v))
            res[g]["rel"][k].append(np.linalg.norm(d) / np.linalg.norm(Fk[s, i]))
print("samples per group:", {g: int((group == g).sum()) for g in np.unique(group)})
for m, title in (("shared", "share of ||Delta||^2 along the class's mean Delta"), ("to_dom", "cos(Delta, toward the dominant subcluster's prototype)"),
                 ("to_own", "cos(Delta, toward the sample's own w1 subcluster's prototype)"), ("rel", "||Delta|| / ||f_cond||")):
    print(f"\n{title}")
    print(f"   {'s_t':>5}" + "".join(f"{g:>20}" for g in res))
    for k in STEPS:
        print(f"   {k / 49:5.2f}" + "".join(f"{np.mean(res[g][m][k]) if res[g][m][k] else float('nan'):20.3f}" for g in res))
