"""Figure for RESULTS 12.2: where the class push is written (figures/class_push_where.png, and a PDF copy in paper/figures).

A  token level (cond_tokens.csv; w = 4, seeds 0-15, early window t < 0.3, blocks 8-23, mean over classes and steps): share of
   the push d = cond - uncond that is identical across seeds, and share of the seeds' own variation (unconditional activations
   centred over seeds) lying in the push's top-16 directions
B  adaLN modulation (cond_circuit.csv; patched in all blocks, one chunk at a time; site: output guidance vector; mean of
   t = 0.06, 0.16, 0.29): share of the shared push vs of the seed-specific push each chunk carries
C  attention heads (head_circuit.csv; attribution patching, same site and steps): every head's shared vs seed-specific share
Palette: a blue / orange / aqua / yellow categorical order (BLUE, ORANGE, AQUA, YELLOW below).
usage: fig_class_push.py   (from the project root)
"""
import csv, shutil
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

O = Path("outputs/guidance_delta"); FIG = O / "figures"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#1a1a1a", "#6b6b6b", "#e6e6e6"
SITE = "out"


def style(a):
    for side in ("top", "right"): a.spines[side].set_visible(False)
    for side in ("left", "bottom"): a.spines[side].set_color(GRID)
    a.grid(color=GRID, lw=0.8); a.set_axisbelow(True); a.tick_params(colors=INK2, length=0, labelsize=8)


fig, ax = plt.subplots(1, 3, figsize=(11, 3.3), gridspec_kw=dict(width_ratios=[1.15, 1.1, 1]))
for a in ax: style(a)

# ---- A: token level
rows = [r for r in csv.DictReader(open(O / "SiT-L_2_tokens/analysis/cond_tokens.csv")) if float(r["t"]) < 0.3 and r["shared"] not in ("", "nan")]
blocks = sorted({int(r["block"]) for r in rows})
m = lambda key: [np.mean([float(r[key]) for r in rows if int(r["block"]) == b]) for b in blocks]
LAB = {"shared": ("class push identical across seeds", (8.2, 0.68)),
       "overlap16": ("seed-to-seed variation lying in\nthe push's top-16 directions", (12.2, 0.33))}
for key, col in (("shared", BLUE), ("overlap16", YELLOW)):
    ax[0].plot(blocks, m(key), color=col, lw=2, marker="o", ms=3.5)
    ax[0].annotate(LAB[key][0], LAB[key][1], fontsize=7.5, color=INK)
ax[0].axhline(1 / 16, color=INK2, lw=0.8, ls=":")
ax[0].annotate("chance for \"identical\" (1/16)", (23, 1 / 16), xytext=(0, -10), textcoords="offset points", fontsize=7, color=INK2, ha="right")
ax[0].set_ylim(0, 0.75); ax[0].set_xticks(range(8, 24, 2))
ax[0].set_xlabel("block", color=INK2, fontsize=8.5); ax[0].set_ylabel("share", color=INK2, fontsize=8.5)
ax[0].set_title("A  Shared code, off the axes seeds differ in", color=INK, loc="left", fontsize=10)

# ---- B: adaLN chunks
CH = ["shift_msa", "scale_msa", "gate_msa", "shift_mlp", "scale_mlp", "gate_mlp"]
NAMES = ["shift\nattn", "scale\nattn", "gate\nattn", "shift\nMLP", "scale\nMLP", "gate\nMLP"]
circ = [r for r in csv.DictReader(open(O / "SiT-L_2_16seeds/analysis/cond_circuit.csv")) if r["site"] == SITE]
sh = [np.mean([float(r["shared"]) for r in circ if r["config"] == "all:" + c]) for c in CH]
sp = [np.mean([float(r["specific"]) for r in circ if r["config"] == "all:" + c]) for c in CH]
x = np.arange(len(CH)); wd = 0.38
ax[1].bar(x - wd / 2, sh, wd, color=BLUE, edgecolor="white", linewidth=1.5, label="shared push")
ax[1].bar(x + wd / 2, sp, wd, color=ORANGE, edgecolor="white", linewidth=1.5, label="seed-specific push")
ax[1].set_xticks(x); ax[1].set_xticklabels(NAMES, fontsize=7.5, color=INK2)
ax[1].set_ylabel("share carried (patched in all blocks)", color=INK2, fontsize=8.5)
ax[1].legend(frameon=False, fontsize=7.5, loc="upper left", labelcolor=INK)
ax[1].set_title("B  Spread over modulation parameters", color=INK, loc="left", fontsize=10)

# ---- C: heads
heads = [r for r in csv.DictReader(open(O / "SiT-L_2_16seeds/analysis/head_circuit.csv")) if r["site"] == SITE]
S = np.zeros((24, 16)); P = np.zeros((24, 16))
for r in heads:
    S[int(r["block"]), int(r["head"])] += float(r["shared"]) / 3; P[int(r["block"]), int(r["head"])] += float(r["specific"]) / 3
lim = max(abs(S).max(), abs(P).max()) * 1.1
ax[2].plot([-lim, lim], [-lim, lim], color=INK2, lw=0.8, ls=":")
ax[2].annotate("equal shares", (lim * 0.95, lim * 0.95), xytext=(-2, -10), textcoords="offset points", fontsize=7, color=INK2, ha="right")
ax[2].scatter(P.ravel(), S.ravel(), s=12, color=BLUE, alpha=0.6, edgecolor="white", linewidth=0.4)
ax[2].set_xlim(-lim, lim); ax[2].set_ylim(-lim, lim)
for f_ in (ax[2].set_xticks, ax[2].set_yticks): f_([-0.06, -0.03, 0, 0.03, 0.06])
ax[2].annotate("each dot: one of 384 heads", (-lim * 0.95, lim * 0.85), fontsize=7.5, color=INK)
ax[2].set_xlabel("share of seed-specific push", color=INK2, fontsize=8.5); ax[2].set_ylabel("share of shared push", color=INK2, fontsize=8.5)
ax[2].set_title("C  No collapse-specific head", color=INK, loc="left", fontsize=10)

fig.tight_layout(w_pad=2.5)
fig.savefig(FIG / "class_push_where.png", dpi=200); fig.savefig(FIG / "class_push_where.pdf")
shutil.copy(FIG / "class_push_where.pdf", "paper/figures/class_push_where.pdf")
print("max |head share|: shared %.3f, specific %.3f" % (abs(S).max(), abs(P).max()))
print("figure: outputs/guidance_delta/figures/class_push_where.png (+ paper/figures/class_push_where.pdf)")
