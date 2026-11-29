"""Run SiT backwards from real images to noise, then forwards again, to split the real-vs-generated gap into model and guidance.

For each of the 50 ImageNet validation images per class (VAE latents from ref_steer.py --encode), batched as 8 rows = one image of
each class ("seed" j = image index j):
  invert    Euler on SiT's own time grid t_k = k/49, run backwards from the image (t = 1) to noise (t = 0) with the plain
            conditional model (w = 1), each step solving x_k + dt v(x_k, t_k) = x_{k+1} by fixed-point iteration (exact inverse)
  inv_w1    forward sampling from the recovered noise at w = 1: should reconstruct the image (checks the inversion)
  inv_w4    forward sampling from the same noise at w = 4: what guidance does to a real image's own starting point
  noise     statistics of each recovered noise: mean square (Gaussian: 1), low-band energy share (Gaussian: 196/4096), per channel
            mean and std. Real images from modes the model under-weights should invert to atypical noise.
  xhat_t<t> the model's one-step prediction of the clean image from the real image noised to time t with FRESH noise,
            x_t = t z + (1 - t) eps, x_hat = x_t + (1 - t) v(x_t): the real-image reference for generated x_hat at the same t
Folders follow the guidance_intervene.py layout (<out>/<condition>/seed_<j>.npz with "final"), so embed_light.py can embed them.
Only the conditional branch is run for w = 1 (batch 8); w = 4 uses forward_with_cfg (batch 16). Peak memory ~4 GB.
usage: invert_real.py --weights <file> --out <dir> [--images 0 1 ...]
"""
import argparse, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "bench")
from common import GUIDED_CHANNELS, LABELS, NULL_CLASS, array_sha256, load_model

STEPS = 50
FIXED_POINT_ITERS = 4  # per reverse step; see invert below
XHAT_T = [0.1, 0.2, 0.3, 0.4, 0.6, 0.8]
LOW = None


def low_share(e):
    """Share of each latent's energy in the low band (<= 4 cycles), per sample."""
    global LOW
    if LOW is None:
        f = np.fft.fftfreq(32, 1 / 32); LOW = np.hypot(*np.meshgrid(f, f, indexing="ij")) <= 4
    F = np.abs(np.fft.fft2(e)) ** 2
    return (F * LOW).sum((-3, -2, -1)) / F.sum((-3, -2, -1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True); p.add_argument("--out", required=True)
    p.add_argument("--images", type=int, nargs="+", default=list(range(50))); p.add_argument("--device", default="mps")
    a = p.parse_args()
    torch.set_grad_enabled(False)
    dev, n = a.device, len(LABELS)
    lat = np.load("outputs/guidance_delta/analysis/val_latents.npz")
    model = load_model("SiT-L/2", a.weights, dev)
    t = torch.linspace(0, 1, STEPS, device=dev)
    y = torch.tensor(LABELS, device=dev)
    y2 = torch.tensor(LABELS + [NULL_CLASS] * n, device=dev)
    v1 = lambda x, s: model.forward(x, torch.full((n,), float(s), device=dev), y)  # w = 1: conditional branch only

    def v4(x, s):
        out = model.forward_with_cfg(torch.cat([x, x]), torch.full((2 * n,), float(s), device=dev), y2, 4.0)
        return out[:n]

    def forward(x, vel):
        for k in range(STEPS - 1):
            x = x + (t[k + 1] - t[k]) * vel(x, t[k])
        return x

    out = Path(a.out)
    for j in a.images:
        done = out / "inv_w4" / f"seed_{j}.npz"
        if done.exists():
            continue
        start = time.perf_counter()
        z = torch.from_numpy(np.stack([lat[f"z_{l}"][j] for l in LABELS])).to(dev)  # (8, 4, 32, 32)
        x = z.clone()
        for k in range(STEPS - 2, -1, -1):
            # Solve x_k + dt v(x_k, t_k) = x_{k+1} for x_k by fixed-point iteration, so the inversion exactly undoes the forward
            # Euler step (the plain mirror step, which evaluates v at x_{k+1}, left 20% reconstruction error).
            target, dt = x, t[k + 1] - t[k]
            for _ in range(FIXED_POINT_ITERS):
                x = target - dt * v1(x, t[k])
        eps = x
        rec = forward(eps.clone(), v1)
        g4 = forward(eps.clone(), v4)
        e = eps.cpu().numpy().astype(np.float64)
        stats = dict(ms=(e ** 2).mean((1, 2, 3)), low=low_share(e), ch_mean=e.mean((2, 3)), ch_std=e.std((2, 3)),
                     rec_err=((rec - z) ** 2).mean((1, 2, 3)).sqrt().cpu().numpy() / (z ** 2).mean((1, 2, 3)).sqrt().cpu().numpy())
        gen = torch.Generator().manual_seed(777_000 + j)
        fresh = torch.randn(n, 4, 32, 32, generator=gen).to(dev)
        xh = {}
        for s in XHAT_T:
            xt = s * z + (1 - s) * fresh
            xh[s] = (xt + (1 - s) * v1(xt, s)).float().cpu().numpy()
        for name, arr in [("inv_w1", rec), ("inv_w4", g4)] + [(f"xhat_t{s:g}", torch.from_numpy(v)) for s, v in xh.items()]:
            path = out / name / f"seed_{j}.npz"; path.parent.mkdir(parents=True, exist_ok=True)
            f = arr.float().cpu().numpy()
            np.savez(path.with_suffix(".tmp.npz"), seed=j, final=f, final_sha256=array_sha256(f))
            path.with_suffix(".tmp.npz").rename(path)
        (out / "noise").mkdir(parents=True, exist_ok=True)
        np.savez(out / "noise" / f"image_{j}.npz", eps=e.astype(np.float32), **stats)
        torch.mps.empty_cache()
        print(f"image {j}: {time.perf_counter() - start:.1f}s, reconstruction error {stats['rec_err'].mean():.3f}, "
              f"noise mean square {stats['ms'].mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
