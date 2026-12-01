"""Draw every Part 3 figure and table (comparison with CFG and existing methods) from the CSV files in research/data/ (written by make_data.py).

To change the look, edit STYLE and COLORS below, or the one function that draws a figure. Each function reads only
its own CSV, so you can also load those files into any other plotting tool.
Outputs go to research/figures/ as PNG, plus Markdown tables (table_*.md).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA, FIGS = HERE / "data", HERE / "figures"

STYLE = {
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "legend.frameon": False,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
}
CFG_COLOR = "0.35"  # grey for the CFG w sweep
COLORS = {  # other methods; anything missing gets the next colour of the default cycle
    "Score (ours)": "#d62728",
    "Condition (ours)": "#9467bd",
    "Score + Condition (ours)": "#ff7f0e",
    "APG": "#1f77b4",
    "FDG": "#2ca02c",
    "Guidance interval": "#17becf",
    "CADS": "#8c564b",
    "Score + APG (ours)": "#e377c2",
    "Score + CADS (ours)": "#bcbd22",
    "Score + late cutoff (ours)": "#7f7f7f",
}
MARKERS = {"ours": "*", "baseline": "o"}


def save(fig, name):
    fig.savefig(FIGS / f"{name}.png")
    plt.close(fig)
    print("figure", name)


def color(label, i=0):
    return COLORS.get(label, f"C{i % 10}")


def w_colors(ws):
    """One colour per guidance weight, light (w = 1) to dark (largest w)."""
    return dict(zip(ws, plt.cm.viridis_r(np.linspace(0.1, 0.95, len(ws)))))


def tradeoff(ax, d, x, y, xlabel, ylabel, setting=False):
    """CFG sweep as a line, every other row as a point (stars for ours); setting=True also writes the setting."""
    cfg = d[d.kind == "cfg"]
    ax.plot(cfg[x], cfg[y], "-o", color=CFG_COLOR, ms=4, label="CFG (w sweep)")
    for _, r in cfg.iterrows():
        ax.annotate(r.label[4:], (r[x], r[y]), fontsize=7, color=CFG_COLOR, xytext=(4, -8), textcoords="offset points")
    seen = set()
    for i, (_, r) in enumerate(d[d.kind != "cfg"].iterrows()):
        ax.plot(r[x], r[y], MARKERS[r.kind], color=color(r.label, i), ms=12 if r.kind == "ours" else 7, mec="k",
                mew=0.5, label=None if r.label in seen else r.label)
        seen.add(r.label)
        if setting:
            ax.annotate(r.setting, (r[x], r[y]), fontsize=6, xytext=(4, 3), textcoords="offset points")
    ax.set(xlabel=xlabel, ylabel=ylabel)


IMAGENET_PANELS = [("inception_score", "recall", "IS → (quality)", "Recall → (coverage)"),
                   ("inception_score", "vendi", "IS → (quality)", "within-class Vendi, DINOv2 →"),
                   ("fid", "recall", "← FID", "Recall →"),
                   ("precision", "recall", "Precision → (fidelity)", "Recall → (coverage)")]


def fig_final():
    d = pd.read_csv(DATA / "p3_final.csv")
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for a, p in zip(axes.flat, IMAGENET_PANELS):
        tradeoff(a, d, *p)
    axes[1, 0].invert_xaxis()  # better FID to the right, like the other panels
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"SiT-XL/2, ImageNet 256, {d.n_images.iloc[0]} images (all 1000 classes), tuned settings; "
                 "up and right is better")
    save(fig, "fig3_1_final")


SWEEP_COLORS = {"CFG": CFG_COLOR, "Score λ=0.5 (ours)": "#ff9896", "Score λ=1 (ours)": "#d62728"}


def fig_sweep():
    """Score curves (w = 2, 3, 4) against the CFG curve; the tuned baselines as points for reference."""
    d = pd.read_csv(DATA / "p3_sweep.csv")
    base = pd.read_csv(DATA / "p3_final.csv").query("kind == 'baseline'")
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for a, (x, y, xlabel, ylabel) in zip(axes.flat, IMAGENET_PANELS):
        for label, c in d.groupby("label", sort=False):
            a.plot(c[x], c[y], "-o" if label == "CFG" else "-*", color=SWEEP_COLORS.get(label), ms=5 if label == "CFG"
                   else 11, mec="k", mew=0.4, label="CFG (w sweep)" if label == "CFG" else label)
            for _, r in c.iterrows():
                a.annotate(f"w={r.w:g}", (r[x], r[y]), fontsize=6, xytext=(4, -8), textcoords="offset points")
        for i, (_, r) in enumerate(base.iterrows()):
            a.plot(r[x], r[y], "o", color=color(r.label, i), ms=6, mec="k", mew=0.4, label=r.label)
        a.set(xlabel=xlabel, ylabel=ylabel)
    axes[1, 0].invert_xaxis()
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f"Score at w = 2, 3, 4 vs the CFG w sweep, {d.n_images.iloc[0]} images; up and right is better")
    save(fig, "fig3_4_sweep")


SWEEP_ROWS = [("inception_score", "recall", "Recall →"), ("inception_score", "vendi", "within-class Vendi →"),
              ("precision", "recall", "Recall →")]


def fig_sweep_methods():
    """One column per method: its w sweep (w = 3, 4, 6) against CFG (grey) and Score λ=1 (red, for reference)."""
    d = pd.read_csv(DATA / "p3_sweep_methods.csv")
    ref = {"CFG": (CFG_COLOR, "-o", 4), "Score λ=1 (ours)": (COLORS["Score (ours)"], "-*", 9)}
    others = sorted((m for m in d.label.unique() if m not in ref), key=lambda m: ("ours" not in m, m))
    fig, axes = plt.subplots(len(SWEEP_ROWS), len(others), figsize=(3.3 * len(others), 3.1 * len(SWEEP_ROWS)),
                             sharex="row", sharey="row", squeeze=False)
    for col, method in enumerate(others):
        for row, (x, y, ylabel) in enumerate(SWEEP_ROWS):
            a = axes[row, col]
            for label, (c, style, ms) in ref.items():
                r = d[d.label == label]
                a.plot(r[x], r[y], style, color=c, ms=ms, lw=1, alpha=0.8, mec="k", mew=0.3, label=label)
            r = d[d.label == method]
            a.plot(r[x], r[y], "-*" if "ours" in method else "-s", color=color(method), ms=9 if "ours" in method else 6,
                   lw=2, mec="k", mew=0.4, label=method)
            for _, p in r.iterrows():
                a.annotate(f"w={p.w:g}", (p[x], p[y]), fontsize=7, xytext=(4, 3), textcoords="offset points")
            a.set_xlabel("Precision → (fidelity)" if x == "precision" else "IS → (quality)")
            if col == 0:
                a.set_ylabel(ylabel)
        axes[0, col].set_title(method)
        axes[0, col].legend(fontsize=7, loc="lower left")
    fig.suptitle(f"Each method at several w (setting tuned at w = 4) vs CFG and Score, {int(d.n_images.iloc[0])} images; "
                 "up and right is better")
    save(fig, "fig3_5_sweep_methods")


def fig_tuning():
    d = pd.read_csv(DATA / "p3_tuning.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    tradeoff(axes[0], d, "inception_score", "precision", "IS →", "Precision →", setting=True)
    tradeoff(axes[1], d, "inception_score", "recall", "IS →", "Recall →", setting=True)
    axes[1].legend(fontsize=7, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.suptitle(f"Tuning: every setting tried, {d.n_images.iloc[0]} images (1 per class)")
    save(fig, "fig3_2_tuning")


def fig_8class():
    d = pd.read_csv(DATA / "p3_8class.csv")
    d = d[~d.method.str.startswith("cads")]  # old CADS code (null embedding not noised) degraded images
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    tradeoff(ax[0], d, "p_target", "layout_V_low", "classifier confidence p_target →", "layout diversity V_low →")
    tradeoff(ax[1], d, "p_target", "vendi_dino", "classifier confidence p_target →", "within-class Vendi, DINOv2 →")
    ax[0].legend(fontsize=8)
    fig.suptitle("SiT-XL/2, 8 classes × 8 seeds, default settings")
    save(fig, "fig3_3_8class")


def fig_spread_over_time():
    d = pd.read_csv(DATA / "p3_spread_over_time.csv")
    cols = w_colors(sorted(d.w.unique()))
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    for w, g in d.groupby("w"):
        ax[0].plot(g.t, g.V_low, color=cols[w], label=f"w = {w:g}")
        ax[1].plot(g.t, g.V_all, color=cols[w])
    for a in ax:
        a.axvspan(0.1, 0.3, color="0.85", zorder=0)
    ax[0].set(xlabel="t", ylabel="within-class spread of x̂, low frequencies", title="Layout diversity is set by t ≈ 0.3")
    ax[1].set(xlabel="t", ylabel="within-class spread of x̂, all frequencies", title="All frequencies")
    ax[0].legend()
    save(fig, "fig3_6_spread_over_time")


def markdown(t, fmt):
    rows = [list(t.columns), ["---"] * len(t.columns)]
    rows += [[v if isinstance(v, str) else format(v, fmt) for v in r] for r in t.itertuples(index=False)]
    return "\n".join("| " + " | ".join(r) + " |" for r in rows) + "\n"


def table(csv, cols, fmt, name):
    t = pd.read_csv(DATA / csv)[list(cols)].rename(columns=cols).astype(object).fillna("")
    (FIGS / name).write_text(markdown(t, fmt), encoding="utf-8")
    print("table", name)


def tables():
    metrics = {"fid": "FID ↓", "inception_score": "IS ↑", "precision": "Precision ↑", "recall": "Recall ↑",
               "vendi": "Vendi ↑"}
    table("p3_final.csv", {"label": "Method", "setting": "Setting", **metrics}, ".4g", "table_final.md")
    table("p3_tuning.csv", {"label": "Method", "setting": "Setting", "fid": "FID ↓", "inception_score": "IS ↑",
                            "precision": "Precision ↑", "recall": "Recall ↑", "gain": "Gain ↑"}, ".4g",
          "table_tuning.md")
    table("p3_matched_quality.csv", {"label": "Method (vs CFG at the same IS)", "setting": "Setting",
                                     "fid_diff": "ΔFID ↓", "precision_diff": "ΔPrecision ↑",
                                     "recall_diff": "ΔRecall ↑", "vendi_diff": "ΔVendi ↑"}, "+.3f",
          "table_matched_is.md")


if __name__ == "__main__":
    plt.rcParams.update(STYLE)
    FIGS.mkdir(exist_ok=True)
    fig_8class()
    fig_spread_over_time()
    if (DATA / "p3_final.csv").exists():  # written once part3_compare/run_all.py has finished
        fig_tuning()
        fig_final()
        tables()
    if (DATA / "p3_sweep.csv").exists():
        fig_sweep()
        table("p3_sweep.csv", {"label": "Curve", "w": "w", "fid": "FID ↓", "inception_score": "IS ↑",
                               "precision": "Precision ↑", "recall": "Recall ↑", "vendi": "Vendi ↑"}, ".4g",
              "table_sweep.md")
    if (DATA / "p3_sweep_methods.csv").exists():
        fig_sweep_methods()
        table("p3_sweep_methods.csv", {"label": "Curve", "w": "w", "fid": "FID ↓", "inception_score": "IS ↑",
                                       "precision": "Precision ↑", "recall": "Recall ↑", "vendi": "Vendi ↑"}, ".4g",
              "table_sweep_methods.md")
