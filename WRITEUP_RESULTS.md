# Why classifier-free guidance collapses diversity in SiT: results for the writeup

Model: SiT-L/2 (ImageNet 256, community weights), 8 classes, Euler ODE sampler (49 steps) unless stated. Diversity and fidelity
are measured in DINOv2 space against the real ImageNet training images of each class (1,300 per class). Detailed logs:
`outputs/guidance_delta/night_notes.md` (sessions 4-10); longer notebook draft: `RESULTS_14_draft.md`.

## Measures

| Measure | Definition | Why |
|---|---|---|
| precision | share of samples inside the real-image manifold (k = 3 nearest-neighbour balls; Kynkäänniemi et al.) | fidelity |
| on-manifold spread | mean pairwise cosine distance among the *realistic* samples only | diversity that is neither inflated by off-manifold samples nor capped by precision |
| typicality | mean cosine distance of a sample to the real class mean | how concentrated samples are around the class centre |
| centre offset / own spread | distance between a set's mean embedding and the real class mean; RMS distance to its own mean | where the generated class sits, and how wide it is |
| subclusters used | exp(entropy) of the share of samples in each of K = 8 k-means clusters of the real images | how many real modes are covered |

Intervals: paired seed bootstrap for per-sample averages; paired half-samples (scaled by 1/√2) for set-level measures, which a
bootstrap's duplicates would bias. Mean pairwise distance and Vendi reward off-manifold spread: w = 1 scores as *more* diverse than
real photos (0.655 vs 0.494) with only 26% of its samples realistic, which is why the measures above are used.

## Claim 1. The gap to real diversity is made by guidance, not by the model's noise-to-image map

Real validation images were inverted to their starting noise (Euler backwards with fixed-point steps: an exact inverse, w = 1
reconstruction error 0.3% RMS, DINOv2 cosine 0.952) and regenerated. 24 images per class (192); `bench/invert_real.py`,
`bench/invert_analysis.py`, `paired_tests/invert_analysis.txt`; **figure `figures/writeup_inversion.png`**.

| | precision | centre offset | own spread | on-manifold spread | subclusters used | share in top subcluster |
|---|---|---|---|---|---|---|
| real images | 0.85 | 0.153 | 0.662 | 0.446 [0.42, 0.47] | 5.58 | 0.33 |
| w = 1 from real images' noise | 0.71 | 0.167 | 0.679 | 0.483 | 5.87 | 0.31 |
| **w = 4 from real images' noise** | 0.78 | **0.300** | **0.457** | **0.218** [0.20, 0.23] | **3.36** | **0.52** |
| w = 4 from random noise | 0.71 | 0.293 | 0.467 | 0.220 [0.20, 0.23] | 3.33 | 0.50 |
| w = 1 from random noise | 0.28 | 0.386 | 0.787 | 0.689 | 5.68 | 0.32 |

- Starting from the exact noise of real images, guidance produces the same collapsed distribution as from random noise. The
  same noises at w = 1 reproduce real diversity.
- **Guidance erases rare modes, image by image.** It keeps the real subcluster of 75% of images from common subclusters but only
  24% from rare ones (tertiles of real share; middle 41%).
- The model can represent rare modes: their recovered noise is Gaussian-like (mean square ≈ 1.05, low-band share ≈ 0.047 for
  rare, middle and common alike; correlation with rarity ≈ 0) and they reconstruct at w = 1.
- A separate weakness of the unguided model: random noise at w = 1 gives 28% realistic samples vs 71% from real images' noise,
  although both look Gaussian by these statistics.

- **Which phase erases rare modes** (`bench/invert_regen.py`, `paired_tests/invert_windows.txt`; the same real images' noise
  with guidance in one window only):

  | Guidance only … | precision | rare kept | middle kept | common kept | subclusters |
  |---|---|---|---|---|---|
  | never (w = 1) | 0.71 | 0.90 | 0.81 | 0.92 | 5.87 |
  | before t = 0.3 | 0.47 | 0.29 [0.18, 0.40] | 0.43 | 0.75 | 4.01 |
  | after t = 0.12 | 0.80 | 0.25 [0.16, 0.37] | 0.49 | 0.83 | 3.93 |
  | after t = 0.3 | 0.76 | 0.39 [0.26, 0.53] | 0.69 | 0.88 | 4.44 |
  | always (w = 4) | 0.78 | 0.24 | 0.41 | 0.75 | 3.36 |

  Either phase alone erases most rare modes (early ~90% of the loss, late ~75%); skipping the first 12% of guidance saves none.

## Claim 2. Guidance concentrates samples on each class's dominant real mode

Seeds 16-47 (32 per class); `paired_tests/subclusters_k8.txt`, `subcluster_bias_16_47.txt`, `subcluster_occupancy_16_47.txt`.

- w = 4 puts half its samples in one subcluster (top share 0.49 vs real 0.29) and its realistic samples cover 2.9 subclusters vs
  5.8 for real samples of the same size.
- Guidance does not amplify the unguided model's preference; it replaces it: w = 4's most-used subcluster holds 22% of real
  images, 10% of w = 1 samples and 53% of w = 4 samples. (The unguided model's own favourite, 7% of real images, falls to 5%.)
- Subclusters themselves are weak in DINOv2 space (silhouette 0.16-0.44 at K = 2, 0.1-0.17 at K ≥ 3): "modes" here are regions
  of a continuum.

## Claim 3. When: layout before t ≈ 0.2; semantic contraction t ≈ 0.2-0.6; rare modes lost in either phase

- **Switch sweep** (16 seeds, 128 samples; `bench/switch_sweep.py`, `paired_tests/switch.txt`): guidance before t = 0.31 alone
  gives 0.95 [0.95, 0.96] of w = 4's layout; guidance starting only at t = 0.31 still moves semantics 0.65 [0.63, 0.66] of the way
  to the w = 4 outcome, from t = 0.57 still 0.35.
- **Predicted-image spread over time** (`bench/offset_over_t.py`, `paired_tests/offset_over_t.txt`): w = 4's predicted clean
  image has the same DINOv2 spread as predictions from real images noised to the same t until t ≈ 0.2, then collapses (0.58 vs
  0.75 at t = 0.3, 0.46 vs 0.68 by t = 0.6).
- **Subcluster choice**: half made by t ≈ 0.12, but guidance only after t = 0.31 still moves a third of samples into their w = 4
  subcluster (`paired_tests/subcluster_commit.txt`).
- **Only the first ~6% of guidance is free to drop** for diversity (seeds 16-47; it saves no rare real modes, Claim 1): skipping it keeps w = 4's precision (0.73) and adds +0.27
  [+0.04, +0.51] realistic distinct images per 32; later starts cost precision at the curve's rate.

## Claim 4. Mechanism: class-conditioned modulation carries a shared class code, rendered per sample, that supplies both realism and contraction

**figure `figures/writeup_mechanism.png`**.

- **The output guidance vector Δ is shared across seeds only early.** In latent space, the share of Δ along its class's mean
  direction is 0.66-0.74 at t = 0.06, 0.13 at t = 0.2, ~0 after t = 0.4 (`bench/prototype_push.py`). The early shared part is the
  "class mean minus overall mean" push that sets layout; score damping removes exactly it.
- **Inside the network the class signal stays shared.** The class signal (conditional minus unconditional token activations) in
  blocks 8-14 is 44-57% identical across 16 seeds at t = 0.55 (chance 6%); a rank-16 subspace fit on 8 seeds captures 57-70% of
  it on the other 8. Late blocks 16-23 become sample-specific (22-31%). (`paired_tests/class_signal_shared_over_t.txt`)
- **adaLN is the only route for the class**, and its modulation depends on the class and time but not on the image: its shift
  component is a sample-independent vector added to every token.
- **Causal test** (seeds 16-47, vs w = 4; `bench/latecode_compare.py`, `paired_tests/mechanism_causal_16_47.txt`): removing the
  class's shared rank-16 subspace in blocks 8-15 only after t = 0.3 widens the realistic samples (on-manifold spread +0.050
  [+0.03, +0.07]) about twice as much as removing another class's subspace (+0.027 [+0.01, +0.04]), barely changes which modes are
  used (subclusters +0.31 n.s., centre offset 0.000), and costs precision (−0.25; control −0.20).
- **Which part of the modulation carries it** (new `mafter_1` option in `guidance_intervene.py`: remove the class dependence of
  adaLN modulation only after t = 0.3; vs w = 4; `paired_tests/mechanism_causal_16_47.txt`, 32 seeds; late blocks
  `paired_tests/adaln_mid_vs_late_16_31.txt`, 16 seeds):

  | Removed after t = 0.3 | precision | on-manifold spread | centre offset | subclusters |
  |---|---|---|---|---|
  | blocks 8-15, adaLN shifts only (sample-independent, additive) | −0.10 | +0.002 (n.s.) | −0.005 | +0.19 |
  | blocks 8-15, all adaLN class dependence | −0.30 | **+0.093** [+0.06, +0.13] | −0.002 | +0.54 [+0.12, +0.89] |
  | blocks 16-23, all adaLN class dependence (16 seeds) | −0.46 | +0.144 [+0.11, +0.20] | +0.011 | −0.37 |
  | blocks 8-15, shared rank-16 class code | −0.25 | +0.050 [+0.03, +0.07] | −0.000 | +0.31 |
  | blocks 8-15, wrong class's rank-16 subspace (control) | −0.20 | +0.027 [+0.01, +0.04] | −0.006 | +0.25 |
  | *for comparison: no guidance before t = 0.3* | −0.22 | +0.106 | **−0.078** | **+1.26** |

  The additive shift is not the carrier; the multiplicative class modulation (scale and gate, whose effect depends on each
  token's content) is. Removing it in the middle or the late blocks trades diversity for precision at the same rate (≈ 0.31
  on-manifold spread per unit precision), and both replicate on fresh seeds 32-47 (middle blocks).

**Reading.** Guidance pulls samples toward the dominant mode in both phases. Early (t < 0.3) the output's shared push does it most
efficiently and also fixes layout; later, the class-conditioned scale and gate of the middle and late blocks carry a class code that
is largely shared across samples (rendered by the late blocks into a different latent edit per image) and that contracts samples
within, and partly across, modes. The same conditioning supplies realism: weakening it anywhere trades diversity for precision at
one rate, which is the mechanistic reason every intervention lies on one curve. Real images' rare modes are erased by either phase
alone (Claim 1).

## Claim 5. Why every intervention lies on one curve

`bench/one_curve.py --wfamily`, `paired_tests/one_curve_wfamily_16_47.txt`; seeds 16-47; reference: plain w = 1, 1.5, 2, 2.5, 3,
3.5, 4, 5. **Figures `figures/writeup_one_path.png`, `figures/one_curve_wfamily.png`, `figures/frontier_realistic_16-61.png`.**

- **Diversity is one-dimensional.** At equal typicality, every intervention has plain guidance's on-manifold spread (|residual|
  ≤ 0.03), i.e. each is equivalent to plain guidance at an effective w: score damping ≈ 2.8, guidance from t = 0.12 ≈ 2.85,
  cond 0.5 ≈ 2.6, cond 0.75 ≈ 2.0.
- **Precision has a second ingredient: late guidance.** Interventions that weaken only early guidance (keeping w = 4 after
  t = 0.3) are more precise than plain w at equal typicality: cond 0.75 +0.13 [+0.07, +0.19], cond 1 +0.13 [+0.08, +0.18], tfeat
  +0.12, guidance from t = 0.2 +0.06 [+0.01, +0.12]. Removing or scrambling late guidance costs: guidance early only −0.08
  [−0.14, −0.02], swapped seed-specific part −0.08 [−0.13, −0.02].
- **On realistic diversity, no method beats the condition-damping curve** (46 seeds, 16-61; intervals ±0.4 distinct images per
  32): score damping +0.23 [−0.19, +0.61], guidance from t = 0.2 +0.19, from t = 0.12 +0.14. Robust to the manifold radius (k = 5).
- **In centre offset vs spread, all conditions lie on plain w's path**, which reaches its smallest offset (0.22) near w ≈ 2 and
  never approaches real images (0.12 = sampling noise): no amount of tilt removes the generated class's displacement.
- Early fidelity leans on the sample-specific part of Δ (removing it early costs 0.25 precision retention; removing the shared
  part 0.09; another seed's sample-specific part is worse than none, 0.33; seeds 16-47).

## Alternatives ruled out

| Alternative | Test | Result |
|---|---|---|
| The VAE compresses diversity | 400 real images through encode + decode; rescaled guided latents | diversity unchanged (DINO 0.473 → 0.490); rescaling w = 4 latents to w = 1's size: 0.244 → 0.242 |
| Deterministic sampling | SiT's SDE sampler, 100 steps, same noise per condition | guidance keeps 0.39 (SDE) vs 0.38 (ODE) of w = 1's semantic diversity; score damping the same |
| Attention routing | attention summaries, every block/head/step | in the collapse window seeds do not attend to more similar places (blocks 8-15: +0.004 [−0.000, +0.009]) |
| A small circuit or extra feature directions | heads, adaLN chunks, blocks (RESULTS 12); condition damping's extra late-block directions | distributed; ablating the extra directions: DINO recovery −0.02 [−0.06, +0.01], same as control |
| Gaussian class structure | exact Gaussian CFG dynamics fit to the model's own samples | not identifiable from 48 samples per class (predicted ratio 0.64-1.00 across covariance choices) |
| Steering to real subclusters | DINO-centroid gradient; low-band reference replacement | gradient: no effect (hit rate 0.25 vs 0.28); reference: hit 0.38 vs 0.12 but precision 0.66 → 0.53, no realistic diversity gained |

## Caveats

- One model (SiT-L/2), w = 4, 8 classes, 16-64 seeds per comparison. Precision varies a lot between 16-seed sets; several
  readings changed when seeds were pooled (noted in the logs). Claims above use pooled seeds where available.
- Inversion uses 24 validation images per class and the 50-step Euler sampler; w = 4 offsets over time use a w = 1 reference.
- Token-level sharedness comes from one w = 4 run (seeds 0-15) at 7 time points.
- DINOv2 is the only feature space for the realistic measures (CLIP for the earlier diversity numbers agrees).
