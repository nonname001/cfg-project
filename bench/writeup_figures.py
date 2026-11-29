"""Figures for the final writeup (outputs/guidance_delta/figures/writeup_*.png).

A  one_path      centre offset of each condition's class distribution from the real one vs spread around its own centre
                 (DINOv2, seeds 16-47): plain guidance scales as a line, interventions as markers, real images as the target
B  inversion     guidance applied to real images' own noise (invert_real.py): on-manifold spread and subclusters used per set,
                 and how often guidance keeps a real image's subcluster, by how common that subcluster is
C  mechanism     shared fraction of the class signal inside the network (cond - uncond tokens, middle and late blocks; w4,
                 seeds 0-15, cond_tokens.py) against the shared fraction of the output Delta (latent), over sampling time
Palette: the reference categorical order (validated with the dataviz validator); one axis per panel; direct labels.
usage: writeup_figures.py
"""
import contextlib, csv, io, sys
sys.path.insert(0, "bench")
import numpy as np
from pathlib import Path
from common import GUIDED_CHANNELS, LABELS
from guidance_analysis import unit

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
O = Path("outputs/guidance_delta"); FIG = O / "figures"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#1a1a1a", "#6b6b6b", "#e6e6e6"


def style(a):
    for side in ("top", "right"): a.spines[side].set_visible(False)
    for side in ("left", "bottom"): a.spines[side].set_color(GRID)
    a.grid(color=GRID, lw=0.8); a.set_axisbelow(True); a.tick_params(colors=INK2, length=0)


train = np.load("outputs/real_imagenet_train/dino.npz")
R = {l: unit(train["dino"][train["labels"] == l].astype(np.float64)) for l in LABELS}

# ---- A: one path
run, seeds = O / "SiT-L_2_night", range(16, 48)
SCALES = [("w1", 1), ("wall_1.5", 1.5), ("wall_2", 2), ("wall_2.5", 2.5), ("wall_3", 3), ("wall_3.5", 3.5), ("w4", 4), ("wall_5", 5)]
OTHERS = {"cond_0.5": "cond 0.5", "cond_0.75": "cond 0.75", "cond_1": "cond 1", "score_1": "score damping",
          "gstart_0.12": "guidance from t = 0.12", "scalar_1": "guidance after t = 0.3", "tfeat_1.3333": "tfeat"}


def offset_spread(c):
    U = np.stack([unit(np.load(run / "embeddings" / c / f"seed_{s}.npz")["dino"].astype(np.float64)) for s in seeds])
    o, s_ = [], []
    for i, l in enumerate(LABELS):
        m = U[:, i].mean(0); o.append(np.linalg.norm(m - R[l].mean(0))); s_.append(np.sqrt(((U[:, i] - m) ** 2).sum(1).mean()))
    return np.mean(o), np.mean(s_)


rng = np.random.default_rng(0)
real_pt = np.mean([[np.linalg.norm(R[l][idx].mean(0) - R[l].mean(0)), np.sqrt(((R[l][idx] - R[l][idx].mean(0)) ** 2).sum(1).mean())]
                   for l in LABELS for idx in [rng.choice(len(R[l]), 32, replace=False)]], 0)
P = {c: offset_spread(c) for c, _ in SCALES}; Q = {c: offset_spread(c) for c in OTHERS}
fig, ax = plt.subplots(figsize=(6.4, 4.6)); style(ax)
xs, ys = zip(*[P[c] for c, _ in SCALES])
ax.plot(xs, ys, color=BLUE, lw=2, zorder=2, label="plain guidance, w = 1 to 5")
ax.scatter(xs, ys, s=36, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3)
WOFF = {1: (6, -3), 2: (-6, 6), 3: (6, 6), 4: (6, -3), 5: (6, -3)}
for c, w in SCALES:
    if w in WOFF:
        dx, dy = WOFF[w]
        ax.annotate(f"w = {w:g}", P[c], xytext=(dx, dy), textcoords="offset points", fontsize=8, color=INK, ha="right" if dx < 0 else "left")
ax.scatter(*zip(*Q.values()), s=48, color=ORANGE, marker="s", edgecolor="white", linewidth=1.5, zorder=4, label="interventions")
OFF = {"cond_1": (6, 4), "cond_0.75": (6, 6), "scalar_1": (-8, -2), "tfeat_1.3333": (6, 2)}
LEAD = {"cond_0.5": (0.29, 0.585), "score_1": (0.29, 0.56), "gstart_0.12": (0.29, 0.535)}  # crowded: text in open space
for c, name in OTHERS.items():
    if c in LEAD:
        ax.annotate(name, Q[c], xytext=LEAD[c], textcoords="data", fontsize=8, color=INK, va="center",
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6, shrinkA=2, shrinkB=5))
    else:
        dx, dy = OFF[c]
        ax.annotate(name, Q[c], xytext=(dx, dy), textcoords="offset points", fontsize=8, color=INK, ha="right" if dx < 0 else "left")
ax.scatter(*real_pt, s=160, marker="*", color=INK, zorder=5)
ax.annotate("real images (offset = sampling noise)", real_pt, xytext=(8, -3), textcoords="offset points", fontsize=8, color=INK)
ax.set_xlabel("offset of the class centre from the real one (DINOv2)", color=INK2)
ax.set_ylabel("spread around the class's own centre", color=INK2)
ax.set_title("Every intervention moves along one path, none toward the real point", color=INK, loc="left", fontsize=11)
ax.legend(frameon=False, fontsize=8, loc="lower left", labelcolor=INK)
fig.tight_layout(); fig.savefig(FIG / "writeup_one_path.png", dpi=170); plt.close(fig)

# ---- B: inversion
with contextlib.redirect_stdout(io.StringIO()):
    import invert_analysis as ia  # computes B (bootstrap rows), keep rates, etc. on import
SETS = [("real", "real images"), ("inv_w1", "w = 1 from real\nimages' noise"), ("inv_w4", "w = 4 from real\nimages' noise"), ("gen_w4", "w = 4 from\nrandom noise")]
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9))
for a in ax: style(a)
j_sp = ia.KEYS.index("on-manifold spread")
vals = [ia.B[c][0, j_sp] for c, _ in SETS]
ax[0].bar(range(len(SETS)), vals, width=0.65, color=[INK, "#9c9c9c", ORANGE, ORANGE], edgecolor="white", linewidth=2)
for x, v in enumerate(vals): ax[0].annotate(f"{v:.2f}", (x, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, color=INK)
ax[0].set_xticks(range(len(SETS))); ax[0].set_xticklabels([n for _, n in SETS], fontsize=8, color=INK2)
ax[0].set_ylabel("spread among realistic images (DINOv2)", color=INK2)
ax[0].set_title("Guidance collapses real images' own noise just the same", color=INK, loc="left", fontsize=10)
share_of = np.stack([ia.tab[f"share_{l}"][ia.SUB["real"][:, i]] for i, l in enumerate(LABELS)], 1)
keep = ia.SUB["inv_w4"] == ia.SUB["real"]
edges = np.quantile(share_of, [0, 1 / 3, 2 / 3, 1])
rates, labs = [], []
for a_, b_, name in ((edges[0], edges[1], "rare"), (edges[1], edges[2], "middle"), (edges[2], edges[3] + 1e-9, "common")):
    m = (share_of >= a_) & (share_of < b_); rates.append(keep[m].mean()); labs.append(f"{name}\n({a_:.2f}-{min(b_, edges[3]):.2f} of real)")
ax[1].bar(range(3), rates, width=0.6, color=ORANGE, edgecolor="white", linewidth=2)
for x, v in enumerate(rates): ax[1].annotate(f"{v:.2f}", (x, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, color=INK)
ax[1].set_xticks(range(3)); ax[1].set_xticklabels(labs, fontsize=8, color=INK2); ax[1].set_ylim(0, 1)
ax[1].set_ylabel("share of real images whose subcluster\nguidance keeps (w = 4 from their noise)", color=INK2)
ax[1].set_title("Guidance erases rare modes", color=INK, loc="left", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "writeup_inversion.png", dpi=170); plt.close(fig)

# ---- C: mechanism
rows = list(csv.DictReader(open(O / "SiT-L_2_tokens" / "analysis" / "cond_tokens.csv")))
steps = sorted({int(r["step"]) for r in rows})
tt = np.array(steps) / 49
grp = lambda bs: [np.mean([float(r["shared"]) for r in rows if int(r["block"]) in bs and int(r["step"]) == s]) for s in steps]
mid, late = grp(range(8, 15)), grp(range(16, 24))
traj = [np.load(O / "SiT-L_2_16seeds" / "w4" / f"seed_{s}" / "trajectory.npz")["delta"][:, :, :GUIDED_CHANNELS] for s in range(16)]
D = np.stack(traj).reshape(16, 49, 8, -1).astype(np.float64)
ks = list(range(0, 40, 2))
out_shared = [np.mean([((D[:, k, i].mean(0)) ** 2).sum() / (D[:, k, i] ** 2).sum(1).mean() for i in range(8)]) for k in ks]
fig, ax = plt.subplots(figsize=(6.4, 4.2)); style(ax)
ax.axvspan(0.2, 0.6, color="#f2f2f2", zorder=0)
ax.annotate("semantic diversity collapses", (0.4, 0.93), ha="center", fontsize=8, color=INK2)
ax.plot(tt, mid, color=BLUE, lw=2, marker="o", ms=4, label="class signal, middle blocks 8-14")
ax.plot(tt, late, color=AQUA, lw=2, marker="o", ms=4, label="class signal, late blocks 16-23")
ax.plot(np.array(ks) / 49, out_shared, color=ORANGE, lw=2, label="output guidance vector (latent)")
ax.axhline(1 / 16, color=INK2, lw=0.8, ls=":"); ax.annotate("chance (16 seeds)", (0.62, 1 / 16), xytext=(0, 3), textcoords="offset points", fontsize=8, color=INK2)
ax.set_xlabel("sampling time t (0 = noise, 1 = image)", color=INK2); ax.set_ylabel("share identical across seeds", color=INK2)
ax.set_ylim(0, 1); ax.set_xlim(0, 0.8)
ax.set_title("The class code stays shared inside the network", color=INK, loc="left", fontsize=11)
ax.legend(frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1.0, 0.42), labelcolor=INK)
fig.tight_layout(); fig.savefig(FIG / "writeup_mechanism.png", dpi=170); plt.close(fig)
print("figures: writeup_one_path.png, writeup_inversion.png, writeup_mechanism.png")
