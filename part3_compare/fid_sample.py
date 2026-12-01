"""Class-balanced samples over all 1000 ImageNet classes, as uint8 images, for fid_eval.py.

usage: python fid_sample.py --methods cfg_w4 apg score:basis=runs/score_basis_1000_s8.npz --n 3000

Image g (g = 0 .. N-1) has class g % 1000 and noise from its own CPU generator with seed EVAL_SEED + g, so every
method starts from identical noise (paired comparison) and a larger N only adds images. EVAL_SEED is far above the
calibration seeds of fit_score.py (0-15).

Output per method, <out>/<method folder>/shard_<j>.npz: images j*1000 .. j*1000+999 (one per class, classes in
order), key arr_0, (1000, 256, 256, 3) uint8. Finished shards are skipped and files are written under a temporary
name first, so a stopped run resumes cleanly. One output folder uses one network precision (manifest.json).
Speed (RTX 5070 Ti Laptop, bf16, batch 125): 1000 images in about 12 minutes.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import methods
from common import CLASSES, DEFAULT_WEIGHTS, LATENT_SCALE, STEPS, VAE, load_model, sample

OUT = Path(__file__).parent / "runs" / "fid"
EVAL_SEED = 1_000_000


def noise_for(images):
    """Starting noise for image ids `images`, one CPU generator per image."""
    return torch.stack([torch.randn(4, 32, 32, generator=torch.Generator().manual_seed(EVAL_SEED + g)) for g in images])


def to_uint8(vae, latents, chunk=16):
    """Latents -> uint8 images (n, 256, 256, 3), the same conversion as SiT's sample_ddp.py."""
    out = []
    for z in latents.split(chunk):
        x = vae.decode(z / LATENT_SCALE).sample
        out.append(torch.clamp(127.5 * x + 128.0, 0, 255).permute(0, 2, 3, 1).to("cpu", dtype=torch.uint8))
    return torch.cat(out).numpy()


def make_shard(model, vae, spec, j, batch, bf16):
    """The 1000 images of per-class index j: one per class, classes in order."""
    images = []
    for c0 in range(0, CLASSES, batch):
        labels = list(range(c0, min(c0 + batch, CLASSES)))
        ids = [j * CLASSES + c for c in labels]
        result = sample(model, methods.build(spec), EVAL_SEED + ids[0], labels, noise=noise_for(ids), record=False,
                        bf16=bf16)
        latents = torch.from_numpy(result["final"])
        assert torch.isfinite(latents).all(), f"non-finite latents: {spec} shard {j}"
        images.append(to_uint8(vae, latents.to(vae.device)))
    return np.concatenate(images)


def load_generator(weights=DEFAULT_WEIGHTS, precision="bf16", out=OUT):
    """SiT + VAE, after checking that `out` was not sampled at another precision."""
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = precision != "fp32"
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.json"
    if manifest.exists():
        old = json.loads(manifest.read_text())["precision"]
        assert old == precision, f"{out} was sampled with {old}; use the same precision"
    manifest.write_text(json.dumps(dict(weights=Path(weights).name, steps=STEPS, precision=precision, vae=VAE,
                                        eval_seed=EVAL_SEED, torch=torch.__version__), indent=2))
    from diffusers.models import AutoencoderKL
    model = load_model(weights)
    vae = AutoencoderKL.from_pretrained(VAE).to(model.pos_embed.device).eval()
    return model, vae, precision == "bf16"


def sample_method(generator, spec, n, out=OUT, batch=125):
    """Make sure <out>/<method>/ holds the first n images (n a multiple of 1000)."""
    model, vae, bf16 = generator
    folder = out / methods.folder_name(spec)
    folder.mkdir(exist_ok=True)
    for j in range(n // CLASSES):
        path = folder / f"shard_{j:02d}.npz"
        if path.exists():
            continue
        start = time.perf_counter()
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez(tmp, arr_0=make_shard(model, vae, spec, j, batch, bf16))
        tmp.replace(path)
        sec = time.perf_counter() - start
        print(f"{spec:45s} shard {j:2d}: {sec:6.1f}s, {CLASSES / sec:.2f} images/s", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--methods", nargs="+", required=True, help="method specs, e.g. cfg_w4 apg:r=2.5")
    p.add_argument("--n", type=int, default=3000, help="total images, a multiple of 1000")
    p.add_argument("--out", default=str(OUT))
    p.add_argument("--precision", choices=["fp32", "tf32", "bf16"], default="bf16")
    p.add_argument("--batch", type=int, default=125, help="images per forward pass (each runs twice for CFG)")
    a = p.parse_args()
    assert a.n % CLASSES == 0, "--n must be a multiple of 1000 (class-balanced)"
    for spec in a.methods:
        methods.build(spec)  # fail fast on a bad spec before loading the model
    generator = load_generator(precision=a.precision, out=Path(a.out))
    for spec in a.methods:
        sample_method(generator, spec, a.n, Path(a.out), a.batch)


if __name__ == "__main__":
    main()
