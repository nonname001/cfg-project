"""Decode and embed final latents with only the VAE, DINOv2 and CLIP: a lighter stand-in for guidance_intervene_eval.py --embed.

Same images, same embeddings (guidance_embed.decode_and_embed) and same output layout (<run>/embeddings/<condition>/seed_<n>.npz with
dino and clip), without the ImageNet classifier and sample grids, and with the GPU cache released after every batch. p_target is
not computed (stored as NaN); every analysis that reads p_target needs the full eval embedder instead.
usage: embed_light.py --run <dir> [--conditions c ...]
"""
import argparse, sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "bench")
from guidance_embed import decode_and_embed, load_models

CHUNK = 2  # latents decoded at once: the VAE decoder's activations at 256 px dominate memory
p = argparse.ArgumentParser(); p.add_argument("--run", required=True); p.add_argument("--conditions", nargs="*"); p.add_argument("--device", default="mps")
a = p.parse_args()
torch.set_grad_enabled(False)
run = Path(a.run)
vae, dino, clip = load_models(a.device)
n = 0
for path in sorted(run.glob("*/seed_*.npz")):
    if path.name.endswith(".tmp.npz") or (a.conditions and path.parent.name not in a.conditions):
        continue
    target = run / "embeddings" / path.parent.name / path.name
    if target.exists():
        continue
    target.parent.mkdir(parents=True, exist_ok=True)
    z = torch.from_numpy(np.load(path)["final"]).to(a.device)
    parts = [decode_and_embed(vae, dino, clip, z[i:i + CHUNK])[2:] for i in range(0, len(z), CHUNK)]  # 8 at once peaked at 6.7 GB
    d, c = np.concatenate([x[0] for x in parts]), np.concatenate([x[1] for x in parts])
    np.savez(target.with_suffix(".tmp.npz"), dino=d, clip=c, p_target=np.full(len(d), np.nan, np.float32))
    target.with_suffix(".tmp.npz").rename(target)
    torch.mps.empty_cache()
    n += 1
print(f"embedded {n} files", flush=True)
