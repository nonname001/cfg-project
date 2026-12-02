# Classifier-free guidance in SiT: code for the report

This project studies **classifier-free guidance (CFG)** in SiT, a class-conditional image generator: where in sampling and
where in the network guidance removes within-class diversity, and whether damping it early can restore diversity while keeping
fidelity. The report is `paper/final_report.tex` (built as `paper/final_report.pdf`). [RESULTS.md](RESULTS.md) is the longer
lab notebook of every experiment run along the way.

`bench/` contains only the code that produces the report's results. All commands run from the project root with the
project's virtual environment, `.venv/bin/python`.

## What produces what

| Report item | Data | Scripts |
|---|---|---|
| Figure 2: shared guidance over time | 16-seed run (seeds 0–15) | `guidance_analysis.py` → `alignment_shared.csv`; `guidance_figures.py` → `02_alignment_within_class.png` |
| Figure 3: the diversity–fidelity curve | night run (seeds 16–47) + real training images | `guidance_intervene.py`, `guidance_intervene_eval.py --embed`, `real_fidelity.py --fetch-train`; `one_curve.py --wfamily` |
| Figure 4: golden retriever samples | night and mechanistic runs | `sample_grid.py` → `figures/golden_retriever_16-23.jpg` |
| Table 1: low-band shared / seed-specific patching | patch run (seeds 0–15) | `patch_sweep.py --split-only`, `patch_analysis.py` → `patch.csv` |
| Figure 5: where the class push is written | token run, 16-seed run | (A) `cond_tokens.py`, (B) `cond_circuit.py`, (C) `head_circuit.py`; plotted by `fig_class_push.py` |
| Table 2: guidance in one window only | night run (seeds 16–47) + real training images | `window_fidelity.py` |
| Table 3: commitment when guidance switches | switch run (seeds 0–15) | `switch_sweep.py`, `switch_analysis.py` → `switch.csv` |

**Not produced by code in this repository.** Figure 6 (null class in one layer at a time, `paper/figures/layer_null_energy.png`)
and the appendix comparison with APG, CADS, FDG and the guidance interval (`paper/figures/baseline_comparison.png`) were made
with teammates' code. The block-ablation experiment of `colab/cfg_colab.ipynb` (Experiment 4) runs `guidance_block_ablate.py`,
which the notebook loads from a zip rather than from this repository. Figure 1 (the SiT schematic) is drawn in
`paper/figures/sit_schematic.tex`.

## Layout

| Path | What it is |
|---|---|
| `sit/` | The upstream SiT repository at commit `cbde832`, **unmodified**. Every script imports its model and sampler from here. |
| `bench/` | This project's code (described below). |
| `colab/` | A Colab notebook for follow-up interventions (guidance interval sweep, shuffled push, block ablation). |
| `paper/` | The report and its figures. |
| `pretrained_models/` | Model weights (see [Weights](#weights)). |
| `outputs/guidance_delta/` | Each run's manifest, per-batch metadata, result tables and figures (see [Outputs](#outputs)). |

Clone with the SiT submodule:

```sh
git clone --recurse-submodules https://github.com/nonname001/cfg-project.git
```

Not included, because of size or licensing (see `.gitignore`): the raw experiment arrays (`.npz`, `.npy`, about 130 GB),
the model weights, the ImageNet images and their embeddings, and the decoded samples and DINOv2/CLIP embeddings derived from
the raw arrays. Regenerate them with the commands below; each batch's `metadata.json` records the SHA-256 of its noise and final
latents, so a rerun can be checked against them. The one array included is
`outputs/guidance_delta/SiT-L_2_16seeds/analysis/intervention_tables.npz`, the per-class subspaces score damping needs.

## Weights

| File | Source | SHA-256 |
|---|---|---|
| `pretrained_models/SiT-L-2-256_BiliSakura_2f02393/transformer.safetensors` | Community upload, [BiliSakura/SiT-diffusers](https://huggingface.co/BiliSakura/SiT-diffusers), pinned to revision `2f02393a3079dfa6210c10302cc927f59d2cb142`. The SiT authors only released XL/2. | `fd3c19ec1a7675f5648f5200acf4f1a94ae6a44ff5ff81a1011de8242d12edd6` |

All experiments use SiT-L/2. To fetch it:

```sh
mkdir -p pretrained_models/SiT-L-2-256_BiliSakura_2f02393
curl -fL -o pretrained_models/SiT-L-2-256_BiliSakura_2f02393/transformer.safetensors \
  "https://huggingface.co/BiliSakura/SiT-diffusers/resolve/2f02393a3079dfa6210c10302cc927f59d2cb142/SiT-L-2-256/transformer/diffusion_pytorch_model.safetensors"
shasum -a 256 pretrained_models/SiT-L-2-256_BiliSakura_2f02393/transformer.safetensors
```

Only the `.safetensors` weights are used; the repo's own pipeline code (`trust_remote_code`) is never run.

## How the code hooks into SiT without editing it

SiT samples by integrating a velocity field from noise (t = 0) to data (t = 1). With CFG, `model.forward_with_cfg`
runs the network on a doubled batch (8 conditional rows, 8 rows with the "null" class) and mixes the two outputs.
The scripts observe and change this in three ways, none of which edit `sit/`:

1. **Replace `model.forward` on the instance.** `forward_with_cfg` calls `self.forward(...)` directly, so ordinary
   PyTorch forward hooks never see it. A wrapper assigned to `model.forward` records the conditional output
   `f_cond` and the unconditional output `f_uncond` at every step, then deletes itself afterwards.
2. **Forward hooks** on `model.blocks[i]` record each transformer block's output, on `model.y_embedder` change the class
   embedding (condition damping), and on the adaLN modulation and attention heads patch the class dependence.
3. **Wrap the function the sampler integrates**, to adjust the guided velocity after the model has run (scalar and score
   damping) or to switch guidance off outside a window.

Sampling always uses SiT's own `Sampler.sample_ode` with a **fixed-step Euler** solver, 50 grid points, so 49
model calls. SiT's default solver (dopri5) is adaptive, which would make "step k" ill-defined.

## Scripts

| Script | What it does |
|---|---|
| `common.py` | Shared constants (the 8 classes, null class, guided channels) and helpers: model loading, the per-seed initial noise, hashing. |
| `guidance_capture.py` | Samples batches and stores, per batch, `trajectory.npz` (s_t, f_cond, f_uncond, Δ, initial noise, final latents) and `pooled.npy` (every block's output averaged over the 256 image tokens). Options: several w values (`--ws`), a guidance window (`--window lo hi`), named interventions (`--conditions`), and `--token-steps k ...` to also store every block's unpooled output at those steps. Rerunning skips finished batches. |
| `guidance_embed.py` | Decodes final latents with the SD VAE and embeds them with DINOv2 ViT-B/14 and CLIP ViT-B/16. |
| `guidance_analysis.py` | `stats`: within-class pairwise cosine and shared proportion S of Δ, f_cond, f_uncond. Also the statistics helpers the other scripts import. |
| `guidance_figures.py` | Figure 2 from `alignment_shared.csv`. |
| `guidance_window.py` | Helpers for early/late window effects (layout band split, bootstrap intervals) imported by the analysis scripts. |
| `guidance_intervene.py` | The interventions (scalar, score and condition damping, delayed guidance starts and the other variants on the curve), saving final latents only. `--build-tables` fits the per-class subspaces score damping needs; `--build-token-tables` fits the token bases of `tfeat`. Its docstring defines every condition. |
| `guidance_intervene_eval.py` | `--embed`: decodes, embeds and classifies every sample of a run. |
| `real_fidelity.py` | `--fetch-train` embeds the 1,300 ImageNet training images per class (gated dataset; needs a Hugging Face login; only embeddings are kept, ~147 GB streamed). Precision and the real-image reference of Figure 3 and Table 2 come from these. |
| `one_curve.py` | Figure 3: precision and on-manifold spread against typicality for every condition of the night run on seeds 16–47; `--wfamily` adds the plain-guidance curve. |
| `window_fidelity.py` | Table 2: precision, semantic diversity and typicality for w = 1, early-only, late-only and w = 4. |
| `switch_sweep.py`, `switch_analysis.py` | Table 3: restart the saved trajectories at step k under the other guidance scale, then place each result between the seed's w = 1 and w = 4 outcomes (commitment). |
| `patch_sweep.py`, `patch_analysis.py` | Table 1: patch the shared or seed-specific part of w = 4's low band into the w = 1 run at step k, then measure commitment. |
| `cond_tokens.py` | Figure 5A: per block and step, how shared across seeds the token-level class push is, and how much seed variation lies in its top directions. Also writes the `tfeat` token bases. |
| `cond_circuit.py` | Figure 5B: activation patching of each adaLN modulation chunk on saved w = 4 states. |
| `head_circuit.py` | Figure 5C: attribution patching of all 384 attention heads, checked by exact patching of the top heads. |
| `fig_class_push.py` | Plots Figure 5 from the three CSVs above. |
| `sample_grid.py` | Figure 4: decodes saved final latents into a conditions × seeds grid. |

## Reproducing each result

`W` is the SiT-L/2 weights path and `SRC` a free-text note on where the weights came from (recorded in the manifest). Keep
the machine awake for long runs (`caffeinate -i ...`).

```sh
W=pretrained_models/SiT-L-2-256_BiliSakura_2f02393/transformer.safetensors
O=outputs/guidance_delta
T=$O/SiT-L_2_16seeds/analysis/intervention_tables.npz
TT=$O/SiT-L_2_tokens/analysis/token_tables.npz
```

**16-seed run and Figure 2** (w = 4 and w = 1, seeds 0–15; also the states that Figure 5B/C, Table 1 and Table 3 start from)

```sh
.venv/bin/python bench/guidance_capture.py --weights $W --weights-source "$SRC" --out $O/SiT-L_2_16seeds --seeds $(seq 0 15)
.venv/bin/python bench/guidance_embed.py --run $O/SiT-L_2_16seeds
.venv/bin/python bench/guidance_analysis.py --run $O/SiT-L_2_16seeds
.venv/bin/python bench/guidance_figures.py --run $O/SiT-L_2_16seeds
```

**Real-image reference** (1,300 training images per class; needs `hf auth login` with access to `ILSVRC/imagenet-1k`)

```sh
.venv/bin/python bench/real_fidelity.py --fetch-train --real outputs/real_imagenet_train
```

**Figure 5: where the class push is written**

```sh
.venv/bin/python bench/guidance_capture.py --weights $W --weights-source "$SRC" --out $O/SiT-L_2_tokens --seeds $(seq 0 15) \
  --ws 4 --token-steps 0 3 5 8 11 14 27
.venv/bin/python bench/cond_tokens.py --run $O/SiT-L_2_tokens
.venv/bin/python bench/guidance_intervene.py --build-token-tables --calibration $O/SiT-L_2_tokens --token-tables $TT
.venv/bin/python bench/cond_circuit.py --run $O/SiT-L_2_16seeds --weights $W --out $O/SiT-L_2_16seeds/analysis/cond_circuit.csv
.venv/bin/python bench/head_circuit.py --run $O/SiT-L_2_16seeds --weights $W --out $O/SiT-L_2_16seeds/analysis/head_circuit
.venv/bin/python bench/fig_class_push.py
```

**Figure 3 and Table 2: the night run** (seeds 16–47; tables fit on seeds 0–15, and the script refuses overlapping seeds)

```sh
.venv/bin/python bench/guidance_intervene.py --build-tables --calibration $O/SiT-L_2_16seeds --tables $T
.venv/bin/python bench/guidance_intervene.py --tables $T --token-tables $TT --weights $W --out $O/SiT-L_2_night \
  --seeds $(seq 16 47) --conditions w1 w4 wall_1.5 wall_2 wall_2.5 wall_3 wall_3.5 wall_5 scalar_1 late_1 score_1 \
  cond_0.5 cond_0.75 cond_1 gstart_0.06 gstart_0.12 gstart_0.2 ...   # every condition folder in SiT-L_2_night
.venv/bin/python bench/guidance_intervene_eval.py --run $O/SiT-L_2_night --embed
.venv/bin/python bench/one_curve.py --wfamily
.venv/bin/python bench/window_fidelity.py $O/SiT-L_2_night 16 47
```

`one_curve.py` uses every condition in `SiT-L_2_night` that has all of seeds 16–47; `late_1` is early-only guidance and
`scalar_1` late-only guidance in Table 2.

**Figure 4: sample grid** (needs the night run and the score + condition mixes of the mechanistic run)

```sh
.venv/bin/python bench/guidance_capture.py --weights $W --weights-source "$SRC" --out $O/SiT-L_2_mech --tables $T --seeds $(seq 16 31) \
  --conditions w4 score_1+cond_0.25 score_1+cond_0.5
.venv/bin/python bench/sample_grid.py
```

**Table 3: commitment when guidance switches**

```sh
.venv/bin/python bench/switch_sweep.py --run $O/SiT-L_2_16seeds --weights $W --out $O/SiT-L_2_switch --seeds $(seq 0 15) --ks 3 6 10 15 20 28
.venv/bin/python bench/guidance_intervene_eval.py --run $O/SiT-L_2_switch --embed
.venv/bin/python bench/switch_analysis.py $O/SiT-L_2_switch
```

Steps 3, 6, 10, 15, 20 and 28 are t = 0.06, 0.12, 0.20, 0.31, 0.41 and 0.57.

**Table 1: low-band patching**

```sh
.venv/bin/python bench/patch_sweep.py --run $O/SiT-L_2_16seeds --weights $W --out $O/SiT-L_2_patch --seeds $(seq 0 15) --ks 5 12 20 \
  --directions r1 --split-only
.venv/bin/python bench/guidance_intervene_eval.py --run $O/SiT-L_2_patch --embed
.venv/bin/python bench/patch_analysis.py $O/SiT-L_2_patch
```

Steps 5, 12 and 20 are t = 0.10, 0.24 and 0.41.

## Outputs

| Folder | Contents |
|---|---|
| `SiT-L_2_16seeds/` | `w4/` and `w1/` (16 seeds each), `manifest.json`, and `analysis/` (CSV tables, figures, intervention tables, `cond_circuit.csv`, `head_circuit.csv`) |
| `SiT-L_2_tokens/` | w = 4, seeds 0–15, unpooled activations of all 24 blocks at 7 steps; `analysis/cond_tokens.csv` and `token_tables.npz` |
| `SiT-L_2_night/` | Seeds 16–47: plain guidance at eight scales and every intervention on the diversity–fidelity curve |
| `SiT-L_2_mech/` | Seeds 16–31: score + condition damping mixes |
| `SiT-L_2_switch/`, `SiT-L_2_patch/` | Switch and patch runs from the saved 16-seed states, with `analysis/switch.csv` and `analysis/patch.csv` |
| `figures/` | `class_push_where.png`, `golden_retriever_16-23.jpg`, `one_curve_wfamily.png` |
| `paired_tests/` | Text outputs of the analyses, e.g. `one_curve_wfamily_16_47.txt` |
| `night_notes.md` | Timestamped log of the experiments, with every interval |

These folders also hold runs, tables and figures from earlier analyses that are not in the report (see RESULTS.md); the code
that made them has been removed.

**Reproducibility record.** Every run folder has a `manifest.json` with the model, weights hash, class labels, guidance
settings, sampler, device, `sit/` commit and package versions. Every batch has a `metadata.json` with its seed, condition
and the SHA-256 of its initial noise and final latents. Noise comes from `torch.Generator().manual_seed(seed)` on CPU, so it
does not depend on the device.

**Array conventions.** Time `s_t` runs from 0 (noise) to 1 (data). In `trajectory.npz`, arrays have axes
`(step, class, channel, 32, 32)`. In `pooled.npy`, the branch axis is 0 = conditional, 1 = unconditional.

## Requirements

Python 3.12 with torch 2.15, torchvision 0.29, torchdiffeq 0.2.5, diffusers 0.42, timm 1.0.31, numpy 2.5,
safetensors 0.8 and matplotlib 3.11; `real_fidelity.py --fetch-train` also needs pyarrow (26.0) and a Hugging Face login with
access to the gated `ILSVRC/imagenet-1k` dataset. The VAE (`stabilityai/sd-vae-ft-mse`), DINOv2, CLIP and the ImageNet
classifier (`vit_base_patch16_224.augreg2_in21k_ft_in1k`) download from Hugging Face on first use.
