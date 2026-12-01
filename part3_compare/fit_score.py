"""Fit the per-class shared guidance directions that the `score` method removes.

For each class, average Delta = v_c - v_u (guided channels) over the calibration seeds at every step with t < t_end,
at w = 4 and w = 1 (an intervened trajectory lies between the two). Seed-specific parts cancel in the average; the
top-k right singular vectors of the stacked means span the shared part. Only the early steps are sampled.

usage: python fit_score.py [--seeds 0-15] [--rank 3] [--t-end 0.3]              the 8 classes of common.LABELS
       python fit_score.py --classes 0-999 --bf16 --out runs/score_basis_1000.npz  all 1000 ImageNet classes
Seed s gives class labels[i] the noise row i of initial_noise(s, len(labels)), the same noise sample.py uses for the
8 classes. Calibration seeds must differ from evaluation seeds; methods.Score refuses an overlap.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from common import DEFAULT_WEIGHTS, GUIDED_CHANNELS, LABELS, initial_noise, load_model, parse_seeds, sample
from methods import CFG


class Recorder(CFG):
    """Plain CFG that keeps Delta at every step."""

    def start(self, model, labels, seed):
        super().start(model, labels, seed)
        self.deltas = []

    def guide(self, v_c, v_u, x, t):
        self.deltas.append((v_c - v_u)[:, :GUIDED_CHANNELS].flatten(1).cpu().double())  # MPS has no float64
        return super().guide(v_c, v_u, x, t)


def mean_delta(model, w, seeds, labels, batch, t_end, bf16):
    """Delta averaged over seeds: (steps, classes, 3072), float64."""
    total = 0
    for seed in seeds:
        noise = initial_noise(seed, len(labels))
        chunks = []
        for i in range(0, len(labels), batch):
            rec = Recorder(w)
            sample(model, rec, seed, labels[i:i + batch], stop_at=t_end, noise=noise[i:i + batch], record=False,
                   bf16=bf16)
            chunks.append(torch.stack(rec.deltas))  # (steps, chunk, 3072)
        total = total + torch.cat(chunks, dim=1)
        print(f"w={w} seed {seed}: {len(rec.deltas)} steps, {len(labels)} classes", flush=True)
    return total / len(seeds)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", default=["0-15"])
    p.add_argument("--rank", type=int, default=3)
    p.add_argument("--t-end", type=float, default=0.3)
    p.add_argument("--classes", nargs="+", default=None, help="class labels, e.g. 0-999; default common.LABELS")
    p.add_argument("--batch", type=int, default=125, help="classes per forward pass")
    p.add_argument("--bf16", action="store_true", help="run the network under bfloat16 autocast")
    p.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    p.add_argument("--out", default=str(Path(__file__).parent / "runs" / "score_basis.npz"))
    a = p.parse_args()

    torch.set_grad_enabled(False)
    seeds = parse_seeds(a.seeds)
    labels = parse_seeds(a.classes) if a.classes else LABELS  # same "lo-hi" syntax as seeds
    model = load_model(a.weights)
    means = [mean_delta(model, w, seeds, labels, a.batch, a.t_end, a.bf16) for w in (4.0, 1.0)]
    stacked = torch.cat(means).numpy()  # (2 * steps, classes, 3072)
    basis, share = [], []
    for c in range(len(labels)):
        _, sv, vt = np.linalg.svd(stacked[:, c], full_matrices=False)
        basis.append(vt[: a.rank])
        share.append((sv[: a.rank] ** 2).sum() / (sv ** 2).sum())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, basis=np.stack(basis).astype(np.float32), labels=np.array(labels), seeds=np.array(seeds),
             rank=a.rank, t_end=a.t_end, bf16=a.bf16)
    share = np.array(share)
    print(f"saved {a.out}; variance of the mean Delta captured by rank {a.rank}: "
          f"min {share.min():.3f}, median {np.median(share):.3f}, max {share.max():.3f}")


if __name__ == "__main__":
    main()
