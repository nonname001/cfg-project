"""When does guidance erase a real image's mode? Regenerate inverted real images with guidance in one window only.

From each real image's recovered noise (invert_real.py, <out>/noise/image_<j>.npz), sample forwards with the guidance scale set by
time: w = 4 inside the window, w = 1 outside (SiT's Euler grid, forward_with_cfg, as in invert_real.py's inv_w4):
  inv_after0.3    guidance only for s_t >= 0.3
  inv_after0.12   guidance only for s_t >= 0.12
  inv_before0.3   guidance only for s_t < 0.3
Output in the same layout (<out>/<condition>/seed_<j>.npz), for embed_light.py and invert_analysis-style comparison: which window
keeps rare-mode images in their subcluster, and at what precision.
usage: invert_regen.py --weights <file> --out <inversion run> [--images 0 ...]
"""
import argparse, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "bench")
from common import LABELS, NULL_CLASS, array_sha256, load_model

WINDOWS = {"inv_after0.3": (0.3, 1.01), "inv_after0.12": (0.12, 1.01), "inv_before0.3": (0.0, 0.3)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True); p.add_argument("--out", required=True)
    p.add_argument("--images", type=int, nargs="+", default=list(range(24))); p.add_argument("--device", default="mps")
    a = p.parse_args()
    torch.set_grad_enabled(False)
    dev, n = a.device, len(LABELS)
    model = load_model("SiT-L/2", a.weights, dev)
    t = torch.linspace(0, 1, 50, device=dev)
    y2 = torch.tensor(LABELS + [NULL_CLASS] * n, device=dev)
    out = Path(a.out)
    for j in a.images:
        eps = torch.from_numpy(np.load(out / "noise" / f"image_{j}.npz")["eps"]).to(dev)
        for name, (lo, hi) in WINDOWS.items():
            path = out / name / f"seed_{j}.npz"
            if path.exists():
                continue
            start = time.perf_counter()
            x = eps.clone()
            for k in range(49):
                s = float(t[k]); w = 4.0 if lo <= s < hi else 1.0
                v = model.forward_with_cfg(torch.cat([x, x]), torch.full((2 * n,), s, device=dev), y2, w)[:n]
                x = x + (t[k + 1] - t[k]) * v
            f = x.float().cpu().numpy()
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path.with_suffix(".tmp.npz"), seed=j, final=f, final_sha256=array_sha256(f)); path.with_suffix(".tmp.npz").rename(path)
            torch.mps.empty_cache()
            print(f"{name} image {j}: {time.perf_counter() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
