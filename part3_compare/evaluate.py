"""Decode, embed and score a sample.py run (8 classes): final diversity and quality per method, and diversity over time.

usage: python evaluate.py --run runs/main [--grid-class 0]
Writes into the run folder:
  metrics.csv        per method: within-class diversity (Vendi, MSS on DINOv2; MSS on CLIP; layout spread V_low)
                     and quality (classifier confidence in the target class, top-1), with 90% subsampling intervals
  over_time.csv      per method and recorded step: scale-free spread V of x_hat (all frequencies and low frequencies)
  samples.png        with --grid-class c: one row of images of class c per method
Figures of these numbers are drawn by research/make_figures.py. Embeddings are cached next to each batch
(embed_seed_<n>.npz), so rerunning is cheap. Every diversity number is computed within a class (across seeds) and
then averaged over the classes.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from common import LABEL_NAMES, LABELS, LATENT_SCALE, VAE, default_device, write_csv
from metrics import mss, vendi

DINO = ("vit_base_patch14_dinov2.lvd142m", dict(num_classes=0, img_size=224))
CLIP = ("vit_base_patch16_clip_224.openai", dict(num_classes=0))
CLASSIFIER = ("vit_base_patch16_224.augreg2_in21k_ft_in1k", {})
LOW_CUTOFF = 4  # radial frequency (cycles per 32-pixel latent) below which a pattern counts as layout
N_SUB, SUB_FRAC = 500, 0.8


# ---------------------------------------------------------------- statistics

def spread_v(x):
    """Scale-free spread: variance / mean squared norm = 1 - ||mean||^2 / mean ||x_i||^2. x: (samples, dim)."""
    x = x.astype(np.float64)
    return float(1 - (x.mean(0) ** 2).sum() / (x ** 2).sum(1).mean())


def low_band(latents):
    """Low-pass (radius <= LOW_CUTOFF) of latents (..., 4, 32, 32), flattened."""
    f = np.fft.fftfreq(32, 1 / 32)
    mask = np.hypot(*np.meshgrid(f, f, indexing="ij")) <= LOW_CUTOFF
    low = np.fft.ifft2(np.fft.fft2(latents.astype(np.float64), axes=(-2, -1)) * mask, axes=(-2, -1)).real
    return low.reshape(*latents.shape[:-3], -1)


# ---------------------------------------------------------------- models

def encoder(name, kwargs, device):
    """A timm feature extractor: images in [0, 1], (n, 3, 256, 256) -> features (n, d)."""
    import timm
    model = timm.create_model(name, pretrained=True, **kwargs).to(device).eval()
    cfg = timm.data.resolve_data_config({}, model=model)
    mean = torch.tensor(cfg["mean"], device=device).view(1, 3, 1, 1)
    std = torch.tensor(cfg["std"], device=device).view(1, 3, 1, 1)
    # the model's own input size (DINOv2's pretrained config says 518 even when built with img_size=224)
    size = model.patch_embed.img_size[0] if hasattr(model, "patch_embed") else cfg["input_size"][-1]

    def run(images):
        # antialiased resize runs on CPU: MPS does not implement it
        small = F.interpolate(images.cpu(), size=size, mode="bicubic", antialias=True).clamp(0, 1).to(device)
        return model((small - mean) / std).float()
    return run


def load_decoder(device):
    from diffusers.models import AutoencoderKL
    vae = AutoencoderKL.from_pretrained(VAE).to(device).eval()
    return lambda z: ((vae.decode(z / LATENT_SCALE).sample + 1) / 2).clamp(0, 1)


@torch.no_grad()
def embed_run(run, device):
    models = None
    labels = torch.tensor(LABELS, device=device)
    for path in sorted(run.glob("*/seed_*.npz")):
        target = path.with_name(path.name.replace("seed_", "embed_seed_"))
        if path.name.endswith(".tmp.npz") or target.exists():
            continue
        models = models or (load_decoder(device), encoder(*DINO, device), encoder(*CLIP, device),
                            encoder(*CLASSIFIER, device))
        decode, dino, clip, classifier = models
        images = decode(torch.from_numpy(np.load(path)["final"]).to(device))
        prob = classifier(images).softmax(-1)
        out = dict(dino=dino(images).cpu().numpy(), clip=clip(images).cpu().numpy(),
                   p_target=prob[torch.arange(len(labels)), labels].cpu().numpy(),
                   top1=(prob.argmax(-1) == labels).cpu().numpy())
        tmp = target.with_name(target.stem + ".tmp.npz")
        np.savez(tmp, **out)
        tmp.rename(target)
        print("embedded", path.parent.name, path.stem, flush=True)


def load_run(run):
    """{method: dict of arrays with seeds on axis 0}, restricted to seeds present for every method."""
    found = {d.name: {int(p.stem.split("_")[1]) for p in d.glob("seed_*.npz") if not p.name.endswith(".tmp.npz")}
             for d in sorted(run.iterdir()) if d.is_dir()}
    found = {k: v for k, v in found.items() if v}
    seeds = sorted(set.intersection(*found.values()))
    data = {}
    for method in found:
        batches = [np.load(run / method / f"seed_{s}.npz") for s in seeds]
        embeds = [np.load(run / method / f"embed_seed_{s}.npz") for s in seeds]
        data[method] = dict(final=np.stack([b["final"] for b in batches]), xhat=np.stack([b["xhat"] for b in batches]),
                            t=batches[0]["t"], **{k: np.stack([e[k] for e in embeds]) for k in embeds[0].files})
    return data, seeds


# ---------------------------------------------------------------- metrics

def final_metrics(d, idx):
    classes = range(len(LABELS))
    return dict(
        vendi_dino=np.mean([vendi(d["dino"][idx, c]) for c in classes]),
        mss_dino=np.mean([mss(d["dino"][idx, c]) for c in classes]),
        mss_clip=np.mean([mss(d["clip"][idx, c]) for c in classes]),
        layout_V_low=np.mean([spread_v(low_band(d["final"][idx, c])) for c in classes]),
        p_target=float(d["p_target"][idx].mean()), top1=float(d["top1"][idx].mean()))


def over_time(d):
    rows = []
    for k, t in enumerate(d["t"]):
        x = d["xhat"][:, k].astype(np.float64)  # (seeds, classes, 4, 32, 32)
        rows.append(dict(step=k, t=float(t),
                         V_all=np.mean([spread_v(x[:, c].reshape(len(x), -1)) for c in range(x.shape[1])]),
                         V_low=np.mean([spread_v(low_band(x[:, c])) for c in range(x.shape[1])])))
    return rows


def subsets(n_seeds, seed=0):
    """N_SUB random subsets of SUB_FRAC of the seeds, the same for every method."""
    rng = np.random.default_rng(seed)
    n_sub = max(2, int(round(SUB_FRAC * n_seeds)))
    return [np.sort(rng.choice(n_seeds, n_sub, replace=False)) for _ in range(N_SUB)]


def with_intervals(d, n_seeds, subs_idx):
    """final_metrics on all seeds, plus 90% intervals from the subsets."""
    point = final_metrics(d, np.arange(n_seeds))
    subs = [final_metrics(d, idx) for idx in subs_idx]
    row = dict(point)
    for key in point:
        # Vendi and spread depend on sample size, so subsample values are biased; keep the spread of the
        # subsample distribution but centre it on the full-sample estimate.
        lo, med, hi = np.percentile([s[key] for s in subs], [5, 50, 95])
        row[f"{key}_lo"], row[f"{key}_hi"] = point[key] - (med - lo), point[key] + (hi - med)
    return row


# ---------------------------------------------------------------- image grid

@torch.no_grad()
def plot_samples(data, seeds, c, device, path, per_row=8):
    import matplotlib.pyplot as plt
    decode = load_decoder(device)
    rows = []
    for d in data.values():
        img = decode(torch.from_numpy(d["final"][:per_row, c]).to(device))
        img = F.interpolate(img.cpu(), size=128, mode="bilinear", antialias=True)
        rows.append(np.concatenate(list(img.permute(0, 2, 3, 1).numpy()), axis=1))
    fig, ax = plt.subplots(figsize=(per_row * 1.2, len(rows) * 1.25), dpi=150)
    ax.imshow(np.concatenate(rows, axis=0))
    ax.set_yticks([64 + 128 * i for i in range(len(rows))], list(data))
    ax.set_xticks([])
    ax.set_title(f"{LABEL_NAMES[c]}, seeds {seeds[:per_row]}", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--device", default=None)
    p.add_argument("--grid-class", type=int, default=None, help="class index (0-7) for samples.png")
    a = p.parse_args()

    torch.set_grad_enabled(False)
    run, device = Path(a.run), a.device or default_device()
    embed_run(run, device)
    data, seeds = load_run(run)
    print(f"{len(data)} methods, {len(seeds)} shared seeds")

    subs = subsets(len(seeds))
    rows = [dict(method=m, n_seeds=len(seeds), **with_intervals(d, len(seeds), subs)) for m, d in data.items()]
    write_csv(rows, run / "metrics.csv")
    write_csv([dict(method=m, **r) for m, d in data.items() for r in over_time(d)], run / "over_time.csv")
    if a.grid_class is not None:
        plot_samples(data, seeds, a.grid_class, device, run / "samples.png")

    width = max(len(r["method"]) for r in rows)
    print(f"{'method':{width}s}  vendi  mss_dino  mss_clip  V_low  p_target  top1")
    for r in rows:
        print(f"{r['method']:{width}s}  {r['vendi_dino']:5.2f}  {r['mss_dino']:8.3f}  {r['mss_clip']:8.3f}  "
              f"{r['layout_V_low']:5.3f}  {r['p_target']:8.3f}  {r['top1']:4.2f}")


if __name__ == "__main__":
    main()
