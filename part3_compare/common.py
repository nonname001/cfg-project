"""Shared pieces: classes, noise, model loading, one Euler sampler that every guidance method plugs into, CSV output.

Sampling matches SiT's own `Sampler.sample_ode(sampling_method="euler")` with `model.forward_with_cfg`: a fixed grid of
STEPS points on t in [0, 1] (t = 0 is noise, t = 1 is data), so STEPS - 1 model calls, and guidance on the first
GUIDED_CHANNELS latent channels only.
"""
import csv
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sit"))  # the unmodified upstream SiT code
sys.path.insert(0, str(ROOT))
# The 8 classes, the null label, model loading and the seed noise are shared with bench/ (Parts 1-2), so every part uses
# the same classes in the same order and the same noise per seed.
from bench.common import GUIDED_CHANNELS, LABEL_NAMES, LABELS, NULL_CLASS  # noqa: E402,F401
from bench.common import load_model as _load_weights  # noqa: E402

CLASSES = 1000  # ImageNet classes; label 1000 is the null class
STEPS = 50  # grid points; Euler makes STEPS - 1 = 49 model calls
N_RECORD = 25  # steps at which x_hat is saved (every other step; dense enough to resolve the early t < 0.3 window)
DEFAULT_WEIGHTS = ROOT / "pretrained_models" / "SiT-XL-2-256x256.pt"
VAE = "stabilityai/sd-vae-ft-mse"  # SiT's sample.py default
LATENT_SCALE = 0.18215


def default_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_model(weights=DEFAULT_WEIGHTS, name="SiT-XL/2", device=None):
    """bench.common.load_model with this part's defaults (SiT-XL/2, best available device)."""
    return _load_weights(name, str(weights), device or default_device())


def initial_noise(seed, n=len(LABELS)):
    """Noise depends only on the seed (CPU generator), so every method starts from identical noise.
    For n = 8 this equals bench.common.initial_noise(seed); n is free here for other label lists."""
    return torch.randn(n, 4, 32, 32, generator=torch.Generator().manual_seed(seed))


def record_steps(calls):
    return sorted(set(np.linspace(0, calls - 1, N_RECORD).round().astype(int).tolist()))


@torch.no_grad()
def sample(model, method, seed, labels=LABELS, steps=STEPS, stop_at=None, noise=None, record=True, bf16=False):
    """Sample one batch (one image per label) with a guidance method.

    Returns final latents (n, 4, 32, 32), x_hat at N_RECORD steps (k, n, 4, 32, 32) and their times.
    stop_at: end early once t >= stop_at (fit_score.py only needs the early steps).
    noise:   starting noise (n, 4, 32, 32); default initial_noise(seed, n).
    record:  False skips saving x_hat (large runs).
    bf16:    run the network under bfloat16 autocast; the guidance arithmetic stays float32.
    """
    device = next(model.parameters()).device
    n = len(labels)
    x = (initial_noise(seed, n) if noise is None else noise).to(device)
    y = torch.tensor(list(labels) + [NULL_CLASS] * n, device=device)
    grid = torch.linspace(0, 1, steps).tolist()
    keep = record_steps(steps - 1) if record else []
    xhat, times = [], []
    method.start(model, labels, seed)
    try:
        for k in range(steps - 1):
            t = grid[k]
            if stop_at is not None and t >= stop_at:
                break
            method.set_time(t)  # hooks inside the forward pass (CADS, condition) read the current time
            # model(...) goes through nn.Module.__call__, so forward hooks on model.y_embedder fire.
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                out = model(torch.cat([x, x]), torch.full((2 * n,), t, device=device), y).float()
            v = method.guide(out[:n], out[n:], x, t)
            if k in keep:
                xhat.append((x + (1 - t) * v).cpu())  # predicted clean latent on the linear path
                times.append(t)
            x = x + (grid[k + 1] - t) * v
    finally:
        method.stop()
    return dict(final=x.cpu().numpy(), xhat=torch.stack(xhat).numpy().astype(np.float16) if xhat else None,
                t=np.array(times))


def parse_seeds(items):
    """['100-103', '7'] -> [100, 101, 102, 103, 7]"""
    seeds = []
    for item in items:
        lo, _, hi = item.partition("-")
        seeds += list(range(int(lo), int(hi) + 1)) if hi else [int(lo)]
    return seeds


def write_csv(rows, path):
    """rows: list of dicts with the same keys."""
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
