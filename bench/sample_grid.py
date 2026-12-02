"""One image comparing guidance conditions on the same seeds and class: rows = conditions, columns = seeds.

Decodes the saved final latents (no sampling) with SiT's VAE, two at a time to keep memory low. Default: golden retriever,
seeds 16-23; w = 1, w = 4, scalar / score / condition damping (night run) and score + condition mixes (mech run).
usage: sample_grid.py [--cls 0] [--seeds 16 ... 23] [--out outputs/guidance_delta/figures/golden_retriever_16-23.jpg]
"""
import argparse, sys
sys.path.insert(0, "bench")
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from common import LABEL_NAMES
from guidance_embed import LATENT_SCALE, VAE
from diffusers.models import AutoencoderKL

O = Path("outputs/guidance_delta")
ROWS = [  # (label, run, condition)
    ("w = 1 (no guidance)", "SiT-L_2_night", "w1"),
    ("w = 4", "SiT-L_2_night", "w4"),
    ("scalar damping\n(w = 1 before t = 0.3)", "SiT-L_2_night", "scalar_1"),
    ("score damping", "SiT-L_2_night", "score_1"),
    ("condition damping 0.5", "SiT-L_2_night", "cond_0.5"),
    ("condition damping 0.75", "SiT-L_2_night", "cond_0.75"),
    ("condition damping 1", "SiT-L_2_night", "cond_1"),
    ("score + condition 0.25", "SiT-L_2_mech", "score_1+cond_0.25"),
    ("score + condition 0.5", "SiT-L_2_mech", "score_1+cond_0.5"),
]


def final(run, cond, seed):
    d = O / run / cond
    p = d / f"seed_{seed}.npz" if (d / f"seed_{seed}.npz").exists() else d / f"seed_{seed}" / "trajectory.npz"
    return np.load(p)["final"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cls", type=int, default=0); p.add_argument("--seeds", type=int, nargs="+", default=list(range(16, 24)))
    p.add_argument("--out", default=None); p.add_argument("--device", default="mps")
    a = p.parse_args()
    out = Path(a.out or O / "figures" / f"{LABEL_NAMES[a.cls].replace(' ', '_')}_{a.seeds[0]}-{a.seeds[-1]}.jpg")
    torch.set_grad_enabled(False)
    vae = AutoencoderKL.from_pretrained(VAE).to(a.device).eval()
    S, LW, TH = 256, 300, 40  # tile size, label column width, header height
    grid = Image.new("RGB", (LW + S * len(a.seeds), TH + S * len(ROWS)), "white")
    draw = ImageDraw.Draw(grid)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 22)
    except OSError:
        font = ImageFont.load_default()
    for j, s in enumerate(a.seeds):
        draw.text((LW + j * S + S // 2, TH // 2), f"seed {s}", fill="#1a1a1a", font=font, anchor="mm")
    for i, (label, run, cond) in enumerate(ROWS):
        z = np.stack([final(run, cond, s)[a.cls] for s in a.seeds])
        for c in range(0, len(z), 2):
            x = torch.from_numpy(z[c:c + 2]).float().to(a.device)
            img = ((vae.decode(x / LATENT_SCALE).sample + 1) / 2).clamp(0, 1)
            for k, im in enumerate((img.permute(0, 2, 3, 1).cpu().numpy() * 255).round().astype(np.uint8)):
                grid.paste(Image.fromarray(im), (LW + (c + k) * S, TH + i * S))
            torch.mps.empty_cache() if a.device == "mps" else None
        draw.multiline_text((LW - 14, TH + i * S + S // 2), label, fill="#1a1a1a", font=font, anchor="rm", align="right")
        print(f"{label.splitlines()[0]} done", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    grid.save(out, quality=92)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
