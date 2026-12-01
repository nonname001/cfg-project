"""Collect every result the report uses into small, tidy CSV files in research/data/.

Run this again whenever a new result lands (for example after part3_compare/run_all.py finishes); then run
make_figures.py. Each CSV feeds one figure or table, so the figures can be restyled without recomputing.

Only Part 3 (the comparison with CFG and existing methods) lives here; Parts 1 and 2 are in bench/, outputs/ and paper/.
Sources:
  part3_compare/runs/fid/tuning_1000.csv, metrics_3000.csv, sweep_*.csv   SiT-XL/2, all 1000 classes
  part3_compare/runs/main/metrics.csv, over_time.csv                       SiT-XL/2, 8 seeds x 8 classes
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "part3_compare"))
import methods  # noqa: E402  (part3_compare/ is not a package)
import tuning  # noqa: E402
XL8 = ROOT / "part3_compare/runs/main"
FID = ROOT / "part3_compare/runs/fid"
OUT = Path(__file__).resolve().parent / "data"


def save(df, name):
    df.to_csv(OUT / name, index=False, float_format="%.6g")
    print(f"{name:32s} {len(df):5d} rows")


def labeller():
    """Folder name -> (label, kind, setting), from the tuning grid in part3_compare/tuning.py."""
    known = {methods.folder_name(s): (name, s.partition(":")[2].replace(tuning.BASIS, "").strip(",") or "default")
             for name, specs in tuning.GRID.items() for s in specs}
    known.update({"score": ("Score (ours)", "default"), "linear": ("Linear schedule", "default")})  # 8-class run

    def label(folder):
        if folder.startswith("cfg_w"):
            return f"CFG w={folder[5:]}", "cfg", ""
        name, setting = known.get(folder, (folder, ""))
        return name, "ours" if "ours" in name else "baseline", setting
    return label


def add_labels(df, label):
    df[["label", "kind", "setting"]] = df.method.apply(lambda m: pd.Series(label(m)))
    df["order"] = [float(m[5:]) if m.startswith("cfg_w") else (10 if k == "ours" else 20)
                   for m, k in zip(df.method, df.kind)]
    return df.sort_values(["order", "label", "setting"]).drop(columns="order")


def matched_is(df, metrics=("fid", "precision", "recall", "vendi")):
    """Each non-CFG row minus the CFG curve interpolated to the same IS (IS rises monotonically with w)."""
    cfg = df[df.kind == "cfg"].sort_values("inception_score")
    rows = []
    for _, m in df[df.kind != "cfg"].iterrows():
        row = {"label": m.label, "setting": m.setting, "kind": m.kind, "inception_score": m.inception_score,
               "inside_cfg_range": cfg.inception_score.min() <= m.inception_score <= cfg.inception_score.max()}
        for k in metrics:
            ref = float(np.interp(m.inception_score, cfg.inception_score, cfg[k]))
            row[k], row[f"{k}_cfg"], row[f"{k}_diff"] = m[k], ref, m[k] - ref
        rows.append(row)
    return pd.DataFrame(rows)


def sweep(df, groups):
    """Rows of a w sweep (groups: tuning.SWEEP or tuning.METHOD_SWEEP) with a curve label and the guidance weight w."""
    curve = {methods.folder_name(s): name for name, specs in groups.items() for s in specs}
    df.insert(1, "label", [("CFG" if m.startswith("cfg_w") else curve[m]) for m in df.method])
    # w=, or w_high= for FDG; folders without either use the default w = 4
    found = [re.search(r"[_,]w(?:_high)?=([\d.]+)", m.replace("cfg_w", "cfg_w=")) for m in df.method]
    df.insert(2, "w", [float(f.group(1)) if f else 4.0 for f in found])
    return df.sort_values(["label", "w"])


def part3():
    label = labeller()
    if (FID / "tuning_1000.csv").exists():
        save(add_labels(pd.read_csv(FID / "tuning_1000.csv"), label), "p3_tuning.csv")
    if (FID / "metrics_3000.csv").exists() and (FID / "chosen.json").exists():
        final = add_labels(pd.read_csv(FID / "metrics_3000.csv"), label)
        save(final, "p3_final.csv")
        save(matched_is(final), "p3_matched_quality.csv")
    if (FID / "sweep_3000.csv").exists():
        save(sweep(pd.read_csv(FID / "sweep_3000.csv"), tuning.SWEEP), "p3_sweep.csv")
    if (FID / "sweep_methods_3000.csv").exists():
        save(sweep(pd.read_csv(FID / "sweep_methods_3000.csv"), tuning.METHOD_SWEEP), "p3_sweep_methods.csv")
    old = FID / "metrics_10000.csv"  # earlier run: default settings only, 10 images per class
    if old.exists():
        save(add_labels(pd.read_csv(old).rename(columns={"vendi_dino": "vendi"}), label), "p3_imagenet_10k_defaults.csv")
    small = add_labels(pd.read_csv(XL8 / "metrics.csv"), label)
    small.loc[small.method.str.startswith("cads"), "setting"] += " (old CADS code: null embedding not noised)"
    save(small, "p3_8class.csv")

    s = pd.read_csv(XL8 / "over_time.csv")  # within-class spread of x_hat over sampling time, CFG w sweep
    s = s[s.method.str.startswith("cfg_w")].copy()
    s.insert(0, "w", s.pop("method").str[5:].astype(float))
    save(s[["w", "t", "V_all", "V_low"]], "p3_spread_over_time.csv")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    part3()
