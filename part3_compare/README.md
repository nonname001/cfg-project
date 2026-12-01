# Part 3: comparison with CFG and existing methods (SiT-XL/2)

Compares guidance methods that aim to recover diversity on SiT-XL/2, all running on one shared sampling loop, and measures
when diversity is lost during sampling. Nothing in `sit/` is modified.
The 8 classes, the null label, model loading and the seed noise come from `bench/common.py`, and the within-class Vendi
and MSS from `bench/guidance_analysis.py`, so Parts 1–3 share one definition of each; nothing in `bench/` is modified.

## Files

| File | Purpose |
|---|---|
| `common.py` | Re-exports the shared pieces of `bench/common.py`; the Euler sampling loop shared by every method, CSV output |
| `methods.py` | All guidance methods (one small class each), plus `METHODS`, the table of method names and default parameters |
| `fit_score.py` | Fits each class's shared direction for our score method (runs only the first 30% of sampling) |
| `sample.py` | 8 classes: samples every method for every seed; saves the final latents and x̂ at 25 time points |
| `evaluate.py` | 8 classes: decodes, extracts features, computes metrics; writes 2 CSV files (and an image grid) |
| **ImageNet comparison** | |
| `run_all.py` | The whole comparison in one resumable command: tune every method, pick one setting each, final evaluation, Score w sweep, w sweep of every method |
| `tuning.py` | What is compared, the hyperparameters tried per method, and the rule that picks one setting |
| `fid_sample.py` | Class-balanced samples over all 1000 classes (1000 images per shard, one per class), paired noise |
| `features.py` | Inception and DINOv2 features of the samples and the reference batch, cached per shard |
| `metrics.py` | FID, IS, Precision/Recall (ADM definitions) on feature arrays; Vendi and MSS from `bench/guidance_analysis.py` |
| `fid_eval.py` | Applies `metrics.py` to the first N images of each method; on its own writes `metrics_<N>_subset.csv` / `_all.csv` |
| `pack_npz.py` | Packs shards into one ADM-format npz, only for the cross-check with ADM's own evaluator |

## Methods

`w` follows SiT's convention: w = 1 means no guidance. The reference strength is w = 4.

| Name | Method | Default parameters | Notes |
|---|---|---|---|
| `cfg_w1` … `cfg_w4` | Plain CFG, w sweep | w = 1, 1.5, 2, 3, 4 | Reference curve for the quality–diversity trade-off |
| `interval` | Guidance Interval | w = 4 for t ∈ [0.50, 0.75) | Interval converted from the paper's DiT result; tuned on SiT in `tuning.py` |
| `linear` | Increasing schedule (Schedulers paper) | w(t) = 1 + 2t(w−1) | Mean w equals 4 |
| `cads` | CADS: annealed noise on the class embedding early in sampling | τ1=0.5, τ2=0.9, s=0.1, ψ=1 | Paper's w=4 values (its Fig. 8). Class and null embeddings both noised, fresh noise each step (Algorithm 1) |
| `apg` | APG: projection, clipping and negative momentum on x̂ | η=0, r=5, β=−0.5 | Paper's DiT values; r tuned in `tuning.py` |
| `fdg` | FDG: separate w for low and high frequencies | w_low=1, w_high=4 | One-level Laplacian pyramid (2× average pool, bilinear upsample) |
| `score` | Ours: remove the class-shared direction early | λ=1, t<0.3, rank 3 | Run `fit_score.py` first |
| `cond` | Ours: pull the class embedding toward null early | λ=0.5, t<0.3 | |
| `score_cond` | Ours: both at once | score λ=1, condition λ=0.25, t<0.3 | |
| `score_apg`, `score_cads`, `score_interval` | Ours stacked on a baseline (`ScorePlus`): the baseline's guidance, minus Score's correction for t < 0.3 | score λ=1; CADS τ1=0.8, τ2=0.95, s=0.05; interval t ∈ [0, 0.9) | With λ = 0 each equals its baseline |

Parameters can be overridden on the command line, e.g. `interval:lo=0.4,hi=0.8` or `apg:r=2.5`. Each spec is saved in
its own folder, so parameter sweeps are easy.

## Setup

```bash
pip install timm "diffusers==0.35.2" "huggingface-hub<1.0" torchdiffeq
```

The latest `diffusers` upgrades `huggingface-hub` to 1.x or later, which conflicts with the installed `transformers 4.x`,
so it is pinned to 0.35.2. Tested with PyTorch 2.7.1 (Mac MPS), timm 1.0.31 and diffusers 0.35.2.

```bash
mkdir -p pretrained_models && curl -fL -o pretrained_models/SiT-XL-2-256x256.pt "https://www.dl.dropboxusercontent.com/scl/fi/as9oeomcbub47de5g4be0/SiT-XL-2-256.pt?rlkey=uxzxmpicu46coq3msb17b9ofa&dl=0"
```

The weights go in `pretrained_models/` at the project root (about 2.7 GB; the link comes from `sit/download.py`).
Evaluation downloads the VAE, DINOv2, CLIP and the classifier from Hugging Face automatically.

## Running (from `part3_compare/`)

```bash
python fit_score.py --seeds 0-15
```

```bash
python sample.py --methods cfg_w1 cfg_w1.5 cfg_w2 cfg_w3 cfg_w4 interval linear cads cads:s=0.05 apg fdg score cond --seeds 100-107
```

```bash
python evaluate.py --run runs/main --grid-class 0
```

- Fitting uses seeds 0–15 and evaluation uses seeds from 100 up; the code refuses any overlap.
- Each batch is one image for each of the 8 classes. 13 methods × 8 seeds = 104 batches, about 1 minute each on an
  Apple-silicon Mac. Start with 8 seeds to see the trend, then go to 32: rerunning `sample.py --seeds 100-131` skips
  finished batches.
- Stopping midway never leaves a corrupt file; just rerun to continue.

## Outputs (`runs/main/`)

| File | Contents |
|---|---|
| `metrics.csv` | Per method: within-class diversity (Vendi and MSS on DINOv2, MSS on CLIP, layout diversity V_low) and quality (classifier confidence in the target class, top-1), with 90% subsample intervals |
| `over_time.csv` | Per method, the within-class spread of x̂ at 25 time points (all frequencies and low frequencies) |
| `samples.png` | With `--grid-class c`: one row per method, showing samples of class c |

Figures of these numbers are drawn in `research/` (`fig3_6_spread_over_time`, `fig3_3_8class`).

All diversity metrics are computed within each class (across seeds) first, then averaged over the 8 classes. Intervals
come from repeatedly drawing 80% of the seeds. Vendi and spread shrink with sample size, so each interval keeps the
width of the subsample distribution but is centred on the full-sample estimate. Treat them as approximate.

## First results (8 seeds, `runs/main`)

- Layout diversity is settled by about t ≈ 0.2–0.3; the CFG curves separate in this window and stay flat afterwards.
- `score` recovers layout diversity (V_low 0.73, above w = 1) at w = 4 quality, but not semantic diversity: DINOv2
  Vendi and MSS stay at the w = 4 level. `fdg` and `linear` show the same pattern, more weakly.
- `interval` and `cond` lie on the CFG curve, so they act like a smaller w. `apg` is slightly below it.
- `cads` degraded images (p_target 0.45 at s = 0.15). Cause found later: the code noised only the class embedding,
  while the paper (Algorithm 1) also noises the null embedding; CFG then amplified a random direction. Fixed in
  `methods.py`; these 8-class CADS numbers are from the old code.

## ImageNet comparison (all 1000 classes): `python run_all.py`

The 8-class runs measure diversity but have no standard quality metric (`p_target` saturates). This part samples all
1000 classes, scores them against ADM's ImageNet reference batch, and tunes every method with the same rule.

### What runs (about 22 h from scratch on an RTX 5070 Ti Laptop GPU; resumable)

| Stage | What | Output in `runs/fid/` |
|---|---|---|
| 1. tune | CFG w = 1.5, 2, 3, 4, 6 and every setting in `tuning.GRID`, 1000 images each (1 per class) | `tuning_1000.csv` |
| 2. pick | One setting per method, by the rule below | `chosen.json` |
| 3. final | CFG sweep + the picked settings, 3000 images each (3 per class) | `metrics_3000.csv` |
| 4. sweep | Score λ = 0.5 and 1 at w = 2, 3, 4 (`tuning.SWEEP`), 3000 images each | `sweep_3000.csv` |
| 5. method sweep | Every method at w = 3, 4, 6 with its tuned setting (`tuning.METHOD_SWEEP`; FDG varies w_high), 3000 images each | `sweep_methods_3000.csv` |

Tuning grid (w = 4 everywhere; first entry is the default):

| Method | Settings tried |
|---|---|
| Score (ours) | λ = 1; λ = 0.5; λ = 1 with t_end = 0.2 (default t_end = 0.3) |
| Condition (ours) | λ = 0.5; λ = 0.25 |
| Score + Condition (ours) | score λ = 1 + condition λ = 0.25; score λ = 0.5 + condition λ = 0.25 |
| APG | r = 5; r = 2.5 |
| Guidance interval | t ∈ [0.5, 0.75); t ∈ [0.3, 0.9) |
| CADS | s = 0.1; s = 0.05 (τ1 = 0.5, τ2 = 0.9, ψ = 1: the paper's values for w = 4); τ1/τ2 = 0.7/0.9; 0.8/0.95; 0.8/0.95 with s = 0.05. The paper's window wipes out the class on SiT (IS 68), so later windows were added |
| FDG | w_high = 4; w_high = 6 (w_low = 1) |
| Score + APG / + CADS (ours) | score λ = 1; λ = 0.5 |
| Score + late cutoff (ours) | no guidance for t ≥ 0.9; t ≥ 0.8 |

**Selection rule** (`tuning.py`): a setting is compared with the CFG curve interpolated to the same Inception Score
(IS rises monotonically with w; FID does not) and scored by gain = ΔPrecision + ΔRecall. The highest gain wins, so
a setting must beat CFG on fidelity plus coverage rather than trade one for the other. The same rule tunes our
methods and the baselines.

### Metrics

| Column | Meaning | Why |
|---|---|---|
| `fid` | Inception pool_3 Fréchet distance to the reference statistics | Standard overall quality + coverage |
| `inception_score` | ADM's IS (unbiased logits) | Quality axis for matching methods (monotonic in w) |
| `precision` | Share of samples inside the reference manifold (k = 3) | Fidelity |
| `recall` | Share of reference images inside the samples' manifold (k = 3) | Coverage (diversity across the dataset) |
| `vendi` | Within-class Vendi score of DINOv2 features, averaged over classes | Diversity within a class, which is what CFG removes; needs ≥ 2 images per class, so final stage only |

FID/IS/P/R follow ADM's evaluator; the PyTorch port matched ADM's TensorFlow code on 1000 images (FID 42.357 vs
42.361, IS 467.5 vs 467.3, P 0.919 vs 0.918, R 0.8213 vs 0.8216). Absolute values depend on N (fewer images: higher
FID and Recall, lower Vendi), so compare methods only at the same N. Our FID is not comparable to the SiT paper's 2.06
(250-step SDE, cfg = 1.5, 50k images); we use the 50-step Euler ODE.

### Details

- **Paired noise.** Image g has class g % 1000 and noise seed 1,000,000 + g, so all methods start from the same
  noise and the first 1000 images of stage 3 are the stage-1 images. Calibration seeds of `fit_score.py` (0–15) never
  repeat this noise.
- **Precision.** bfloat16 autocast for the network, float32 guidance arithmetic (bf16 vs fp32: median 1.1/255 per
  pixel on 32 images, 3.2× faster). `manifest.json` records it and `fid_sample.py` refuses a mismatch.
- **Speed.** 1000 images in about 12 min at batch 125 (about 6 GB). Close other GPU programs: when Windows runs out of
  GPU memory it silently spills into system memory and sampling becomes several times slower.
- **Score basis.** `python fit_score.py --classes 0-999 --seeds 0-7 --bf16 --out runs/score_basis_1000_s8.npz`
  (about 30 min) fits one rank-3 projector per class; `Score` looks rows up by label.

### Setup

On Windows with an RTX 50xx GPU, install the CUDA 12.8 build of PyTorch **after** the other packages
(`torch-fidelity` otherwise pulls in the CPU build):

```bash
pip install timm "diffusers==0.35.2" "huggingface-hub<1.0" torchdiffeq scipy matplotlib pandas torch-fidelity
pip install --force-reinstall --no-deps torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

Reference batch (2.0 GB, 10,000 ImageNet training images with their Inception statistics):

```bash
curl -fL -o ../pretrained_models/fid/VIRTUAL_imagenet256_labeled.npz https://openaipublic.blob.core.windows.net/diffusion/jul-2021/ref_batches/imagenet/256/VIRTUAL_imagenet256_labeled.npz
```

### Cross-check against ADM's original evaluator

ADM's `evaluator.py` needs TensorFlow (CPU build on Windows, own venv: `pip install tensorflow-cpu "scipy==1.15.3"
requests tqdm`, and `ml_dtypes==0.5.1` if Smart App Control blocks a DLL). Pack a method, then run it from the folder
that holds `classify_image_graph_def.pb`:

```bash
python pack_npz.py runs/fid/cfg_w4 --n 1000
```

```bash
python evaluator.py VIRTUAL_imagenet256_labeled.npz ../../part3_compare/runs/fid/cfg_w4/samples_1000.npz
```

Figures and tables for the report are made in `research/` (`make_data.py`, then `make_figures.py`).

