"""Score the methods of a fid_sample.py run on the first N images: FID, IS, Precision, Recall, within-class Vendi.

usage: python fid_eval.py --n 3000 [--methods cfg_w4 apg ...]      (default: every method with N images)
From the command line it writes <run>/metrics_<N>_subset.csv (with --methods) or metrics_<N>_all.csv, leaving
run_all.py's metrics_<N>.csv alone. Vendi needs at least 2 images per class, so it is left empty for N = 1000.
FID/IS/P/R follow ADM's evaluator; the PyTorch port matches ADM's TensorFlow code to < 0.01 FID (see README).
"""
import argparse
from pathlib import Path

import numpy as np

import methods
from common import CLASSES, write_csv
from features import method_features, reference
from metrics import frechet, inception_score, precision_recall, stats, vendi

RUN = Path(__file__).parent / "runs" / "fid"


def score(folder, n, ref, device="cuda"):
    f = method_features(folder, n, device)
    precision, recall = precision_recall(ref["pool"], f["pool"], device)
    per_class = n // CLASSES >= 2
    return dict(method=folder.name, n_images=n,
                fid=frechet(*stats(f["pool"]), ref["mu"], ref["sigma"]),
                inception_score=inception_score(f["logits"]),
                precision=precision, recall=recall,
                vendi=np.mean([vendi(f["dino"][f["labels"] == c]) for c in range(CLASSES)]) if per_class else np.nan)


def evaluate(specs, n, run=RUN, device="cuda", out=None):
    """Rows of metrics for the given method specs (or folder names); also written to out (default <run>/metrics_<N>.csv)."""
    ref = reference(device)
    rows = []
    for spec in specs:
        rows.append(score(run / methods.folder_name(spec), n, ref, device))
        r = rows[-1]
        print(f"{r['method']:45s} FID {r['fid']:6.2f}  IS {r['inception_score']:6.1f}  P {r['precision']:.3f}  "
              f"R {r['recall']:.3f}  Vendi {r['vendi']:.3f}", flush=True)
    write_csv(rows, out or run / f"metrics_{n}.csv")
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=3000)
    p.add_argument("--methods", nargs="*", help="method specs; default: every folder with N images")
    p.add_argument("--run", default=str(RUN))
    a = p.parse_args()
    run = Path(a.run)
    if a.methods:  # a subset goes to its own file, so run_all.py's metrics_<N>.csv is never overwritten
        evaluate(a.methods, a.n, run, out=run / f"metrics_{a.n}_subset.csv")
    else:
        evaluate(sorted(d.name for d in run.iterdir() if (d / f"shard_{a.n // CLASSES - 1:02d}.npz").exists()),
                 a.n, run, out=run / f"metrics_{a.n}_all.csv")


if __name__ == "__main__":
    main()
