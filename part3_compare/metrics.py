"""Metrics on feature arrays (no models here). FID / IS / Precision / Recall follow ADM's evaluator.py.

  fid              Frechet distance between Gaussians fitted to Inception pool_3 features
  inception_score  exp(E KL(p(y|x) || p(y))) on the unbiased Inception logits, 5000-image splits
  precision_recall improved P&R (k = 3 nearest-neighbour manifolds), squared distances in float16 as ADM
  vendi            effective number of distinct images, from cosine similarities (within one class)
  mss              mean pairwise cosine similarity (within one class; lower = more diverse)
"""
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import linalg

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bench.guidance_analysis import mean_pairwise_cos, vendi as _vendi  # noqa: E402  (same definitions as Parts 1-2)


def stats(feats):
    feats = feats.astype(np.float64)
    return feats.mean(0), np.cov(feats, rowvar=False)


def frechet(mu1, sigma1, mu2, sigma2, eps=1e-6):
    covmean = linalg.sqrtm(sigma1.dot(sigma2))
    if not np.isfinite(covmean).all():
        offset = np.eye(len(sigma1)) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
    diff = mu1 - mu2
    return float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * np.trace(covmean.real))


def inception_score(logits, split=5000):
    p = torch.from_numpy(logits).double().softmax(-1).numpy()
    scores = []
    for i in range(0, len(p), split):
        part = p[i:i + split]
        kl = (part * (np.log(part) - np.log(part.mean(0, keepdims=True)))).sum(1).mean()
        scores.append(np.exp(kl))
    return float(np.mean(scores))


def _sq_dist(a, b):
    """Squared Euclidean distances, float16 like ADM (float32 if float16 overflows)."""
    def d(a, b):
        return (a.pow(2).sum(1, keepdim=True) - 2 * a @ b.T + b.pow(2).sum(1)).clamp_min(0)
    out = d(a.half(), b.half())
    return out.float() if torch.isfinite(out).all() else d(a.float(), b.float())


def _radii(feats, k=3, block=5000):
    """Squared distance to the k-th nearest neighbour (the point itself is neighbour 0)."""
    return torch.cat([_sq_dist(feats[i:i + block], feats).kthvalue(k + 1, dim=1).values
                      for i in range(0, len(feats), block)])


def _share_inside(points, centres, radii, block=5000):
    inside = [(_sq_dist(points[i:i + block], centres) <= radii).any(1) for i in range(0, len(points), block)]
    return float(torch.cat(inside).float().mean())


def precision_recall(ref, sample, device="cuda"):
    """Precision: share of samples inside the reference manifold. Recall: share of references inside the samples'."""
    ref, sample = (torch.from_numpy(x).float().to(device) for x in (ref, sample))
    return _share_inside(sample, ref, _radii(ref)), _share_inside(ref, sample, _radii(sample))


def vendi(feats):
    """exp(entropy of the eigenvalues of K / n), K = cosine similarity: 1 (all identical) .. n (all different)."""
    return _vendi(feats.astype(np.float64))


def mss(feats):
    """Mean cosine similarity over distinct pairs (lower = more diverse)."""
    return mean_pairwise_cos(feats.astype(np.float64))
