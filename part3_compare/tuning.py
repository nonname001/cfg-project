"""What gets compared, the hyperparameters tried for each method, and the rule that picks one setting per method.

Rule: compare every setting with the CFG w-sweep at the same quality. The CFG curve is interpolated to the
setting's Inception Score (IS rises monotonically with w, so "CFG at this IS" is well defined; FID is not, since it
is lowest at w = 1.5 and rises on both sides). A setting scores
    gain = (Precision - Precision_CFG) + (Recall - Recall_CFG)       at the same IS,
so it must be better than CFG on fidelity plus coverage, not just trade one for the other. Settings with IS outside
the CFG range cannot be matched and are not picked. The same rule tunes our methods and the baselines.
"""
import numpy as np

import methods

BASIS = "basis=runs/score_basis_1000_s8.npz"  # fit_score.py --classes 0-999 --seeds 0-7
CFG = ["cfg_w1.5", "cfg_w2", "cfg_w3", "cfg_w4", "cfg_w6"]
# Everything uses w = 4 unless the method fixes its own scale; first entry = the method's default.
GRID = {
    "Score (ours)": [f"score:{BASIS}", f"score:lam=0.5,{BASIS}", f"score:t_end=0.2,{BASIS}"],
    "Condition (ours)": ["cond", "cond:lam=0.25"],
    "Score + Condition (ours)": [f"score_cond:{BASIS}", f"score_cond:lam=0.5,{BASIS}"],
    "APG": ["apg", "apg:r=2.5"],
    "Guidance interval": ["interval", "interval:lo=0.3,hi=0.9"],
    # The paper's schedule (noise for tau > 0.5) erases the class on SiT's linear path, so also try later windows.
    "CADS": ["cads", "cads:s=0.05", "cads:tau1=0.7,tau2=0.9", "cads:tau1=0.8,tau2=0.95",
             "cads:tau1=0.8,tau2=0.95,s=0.05"],
    "FDG": ["fdg", "fdg:w_high=6"],
    # Score stacked on a baseline (methods.ScorePlus): Score acts only early, the baseline everywhere.
    "Score + APG (ours)": [f"score_apg:{BASIS}", f"score_apg:lam=0.5,{BASIS}"],
    "Score + CADS (ours)": [f"score_cads:{BASIS}", f"score_cads:lam=0.5,{BASIS}"],
    "Score + late cutoff (ours)": [f"score_interval:{BASIS}", f"score_interval:hi=0.8,{BASIS}"],
}


# Score at several w, to compare whole curves with the CFG sweep (each method's single point above sits at a
# different place on the CFG curve). The w = 4 entries are the settings already in GRID.
SWEEP = {
    "Score λ=0.5 (ours)": [f"score:w=2,lam=0.5,{BASIS}", f"score:w=3,lam=0.5,{BASIS}", f"score:lam=0.5,{BASIS}"],
    "Score λ=1 (ours)": [f"score:w=2,{BASIS}", f"score:w=3,{BASIS}", f"score:{BASIS}"],
}


# Every other method at several w, each at the setting chosen at w = 4 (runs/fid/chosen.json), so the curves can be
# compared with CFG and with Score over the same range of quality. FDG's guidance weight is w_high (w_low = 1).
CADS_SET = "tau1=0.8,tau2=0.95,s=0.05"
METHOD_SWEEP = {
    "Score λ=1 (ours)": [f"score:w=2,{BASIS}", f"score:w=3,{BASIS}", f"score:{BASIS}", f"score:w=6,{BASIS}"],
    "Condition (ours)": ["cond:w=3,lam=0.25", "cond:lam=0.25", "cond:w=6,lam=0.25"],
    "APG": ["apg:w=3", "apg", "apg:w=6"],
    "CADS": [f"cads:w=3,{CADS_SET}", f"cads:{CADS_SET}", f"cads:w=6,{CADS_SET}"],
    "FDG": ["fdg:w_high=3", "fdg", "fdg:w_high=6"],
    "Guidance interval": ["interval:w=3,lo=0.3,hi=0.9", "interval:lo=0.3,hi=0.9", "interval:w=6,lo=0.3,hi=0.9"],
}


def cfg_at_same_is(rows):
    """For each row, the CFG Precision and Recall at that row's IS (NaN outside the CFG range)."""
    cfg = sorted((r for r in rows if r["method"] in CFG), key=lambda r: r["inception_score"])
    is_, p, r = (np.array([c[k] for c in cfg]) for k in ("inception_score", "precision", "recall"))
    out = []
    for row in rows:
        x = row["inception_score"]
        inside = is_[0] <= x <= is_[-1]
        out.append((np.interp(x, is_, p) if inside else np.nan, np.interp(x, is_, r) if inside else np.nan))
    return out


def choose(rows):
    """rows: fid_eval rows of the CFG sweep and every GRID setting. Returns ({method: spec}, rows with gain added)."""
    for row, (p, r) in zip(rows, cfg_at_same_is(rows)):
        row["precision_cfg"], row["recall_cfg"] = p, r
        row["gain"] = row["precision"] - p + row["recall"] - r
    by_folder = {row["method"]: row for row in rows}
    chosen = {}
    for name, specs in GRID.items():
        scored = [(by_folder[methods.folder_name(s)]["gain"], s) for s in specs]
        valid = [(g, s) for g, s in scored if np.isfinite(g)]
        chosen[name] = max(valid)[1] if valid else specs[0]  # nothing comparable: keep the default
    for row in rows:
        row["chosen"] = any(methods.folder_name(s) == row["method"] for s in chosen.values())
    return chosen, rows
