"""Image features for the ImageNet evaluation, cached next to the images they come from.

  pool    Inception-v3 pool_3 (2048-d), the TF weights ADM uses (torch-fidelity port)  -> FID, Precision, Recall
  logits  Inception unbiased logits (1008)                                              -> IS
  dino    DINOv2 ViT-B/14 (768-d)                                                       -> within-class Vendi

Shard j of a method (fid_sample.py) gets features_<j>.npz beside shard_<j>.npz; the reference batch gets
ref_features.npz beside it.
"""
import numpy as np
import torch

from common import CLASSES, ROOT
from evaluate import DINO, encoder

REF_BATCH = ROOT / "pretrained_models" / "fid" / "VIRTUAL_imagenet256_labeled.npz"
_models = {}


@torch.no_grad()
def extract(images, device, batch=200):
    """uint8 images (n, 256, 256, 3) -> dict of feature arrays."""
    if device not in _models:
        from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
        inception = FeatureExtractorInceptionV3("inception-v3-compat", ["2048", "logits_unbiased"]).to(device).eval()
        _models[device] = inception, encoder(*DINO, device)
    inception, dino = _models[device]
    out = dict(pool=[], logits=[], dino=[])
    for i in range(0, len(images), batch):
        x = torch.from_numpy(images[i:i + batch]).to(device).permute(0, 3, 1, 2)  # uint8 (b, 3, 256, 256)
        pool, logits = inception(x)
        out["pool"].append(pool.double().cpu())
        out["logits"].append(logits.double().cpu())
        out["dino"].append(dino(x.float() / 255).cpu())
    return {k: torch.cat(v).numpy() for k, v in out.items()}


def cached(cache, images_fn, device):
    """Load features from `cache`, or compute them from images_fn() and save (temporary name first)."""
    if not cache.exists():
        tmp = cache.with_name(cache.stem + ".tmp.npz")
        np.savez(tmp, **extract(images_fn(), device))
        tmp.replace(cache)
    return dict(np.load(cache))


def method_features(folder, n, device):
    """Features of the first n images of a method; image g has class g % 1000."""
    parts = [cached(folder / f"features_{j:02d}.npz", lambda j=j: np.load(folder / f"shard_{j:02d}.npz")["arr_0"], device)
             for j in range(n // CLASSES)]
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    out["labels"] = np.arange(n) % CLASSES
    return out


def reference(device):
    """ADM reference batch: precomputed Inception statistics (mu, sigma) and our features of its 10,000 images."""
    ref = np.load(REF_BATCH)
    feats = cached(REF_BATCH.with_name("ref_features.npz"), lambda: ref["arr_0"], device)
    return dict(mu=ref["mu"], sigma=ref["sigma"], **feats)
