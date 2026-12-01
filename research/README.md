# Part 3: comparison with CFG and existing methods (SiT-XL/2)

This folder holds only the Part 3 results (our comparison). Parts 1 and 2 (where diversity is lost, and the
interventions) are our teammate's work: code in `bench/`, results in `outputs/`, `RESULTS.md` and `paper/`; they are not
repeated here.

Every figure and table is made from CSV files by two scripts, so restyling never needs a rerun of the experiments:

```
python make_data.py      # collect data from part3_compare/runs/ -> data/*.csv (rerun when new results land)
python make_figures.py   # data/*.csv -> figures/*.png, table_*.md (STYLE/COLORS at the top control the look)
```

The code, the experiment stages, the tuning grid and the metric definitions are described in `part3_compare/README.md`.
Notation: t ∈ [0, 1], t = 0 is noise and t = 1 is the image; Δ = v_cond − v_uncond; CFG is v = v_uncond + w·Δ, so w = 1
means no guidance. All comparisons use the same initial noise (paired), so differences come only from the method.

---

## ImageNet, all 1000 classes

SiT-XL/2, 50-step Euler ODE, bf16, paired noise, one resumable command (`part3_compare/run_all.py`). Stages: tuning
(N = 1000, `table_tuning.md`, `fig3_2_tuning`), final evaluation of the picked settings (N = 3000, `table_final.md`,
`fig3_1_final`), Score w sweep (N = 3000, `table_sweep.md`, `fig3_4_sweep`) and a w sweep of every method (N = 3000,
`table_sweep_methods.md`, `fig3_5_sweep_methods`).

### 3.1 Whole curve: Score vs CFG (main result)

![](figures/fig3_4_sweep.png)

Grey is CFG (w = 1.5–6), red is Score (dark λ = 1, light λ = 0.5; each point labelled with w), dots are the tuned
baselines. Above or to the right of a curve is better.

**Against CFG at the same IS** (`data/p3_sweep.csv`):

| Score | w | IS | ΔFID ↓ | ΔPrecision ↑ | ΔRecall ↑ | ΔVendi ↑ |
|---|---|---|---|---|---|---|
| λ = 1 | 2 | 331 | −0.4 | −0.015 | +0.012 | +0.014 |
| λ = 1 | 3 | 423 | −1.0 | −0.013 | +0.026 | +0.031 |
| λ = 1 | 4 | 463 | −0.9 | −0.015 | +0.022 | +0.040 |
| λ = 0.5 | 2 | 346 | −0.4 | −0.009 | +0.011 | +0.014 |
| λ = 0.5 | 3 | 442 | −0.9 | −0.009 | +0.016 | +0.020 |
| λ = 0.5 | 4 | 475 | −0.8 | +0.007 | +0.005 | +0.017 |

**Findings**

- **Score lies above the CFG curve at every w**: at the same IS it has lower FID and higher Recall and Vendi, at all
  three quality levels. Larger λ gives more diversity.
- The cost is a slightly lower Precision (about −0.01); only λ = 0.5, w = 4 also raises Precision.
- **High quality (IS > 450) is where Score is strongest**: λ = 1, w = 4 gains ΔVendi +0.040, similar to Guidance
  interval (+0.042), but loses only 0.015 Precision (interval: 0.036) and keeps IS at 463 (interval: 398).
- At medium quality, Guidance interval, CADS and FDG sit above the Score curve: more diversity, but a larger
  Precision loss.
- Here each baseline is a single point at w = 4; their behaviour at larger w is in 3.2.

### 3.2 Every method swept over w (`fig3_5_sweep_methods`, `table_sweep_methods.md`)

![](figures/fig3_5_sweep_methods.png)

One column per method (colour), each sampled at w = 3, 4, 6 with the setting tuned at w = 4 (FDG varies w_high),
against CFG (grey) and Score λ = 1 (red stars). Rows: IS–Recall, IS–Vendi, Precision–Recall; up and right is better.

| Method | IS at w = 6 | Against Score at the same IS (ΔP / ΔR / ΔVendi) |
|---|---|---|
| CFG | 496 | Score w = 6 vs CFG w = 6: P −0.015, R +0.035, Vendi +0.09, FID −2.7 |
| APG | 492 | +0.036 / −0.015 / −0.022 (IS 492) |
| Condition (ours) | 459 | From w = 4 to 6, IS rises only 8 and Recall drops 0.018 |
| CADS | 455 | −0.040 / +0.016 / +0.020 (IS 455; Score interpolated between w = 3 and 4) |
| Guidance interval | 454 | −0.032 / +0.027 / +0.049 (IS 454) |
| FDG | 429 | Cannot reach Score's IS of 463 at w = 4 |

**Findings**

- **Only Score and APG reach IS ≈ 490**; CADS, Guidance interval and Condition stop at IS 455–459 at w = 6, and FDG
  at 429.
- **At IS ≈ 492 Score and APG trade off**: APG has higher Precision (0.922 vs 0.886), Score higher Recall and Vendi
  (0.797 vs 0.782, 1.956 vs 1.934), with the same FID (20.5 vs 20.7). By ΔP + ΔR APG is ahead by 0.021; Score does not
  beat APG.
- **At IS ≈ 455 CADS and Guidance interval lean further towards diversity**: Recall 0.016–0.027 higher than Score,
  Precision 0.032–0.040 lower. By ΔP + ΔR interval ties with Score (−0.005) and CADS is 0.024 lower. At the same
  Precision (≈ 0.86) interval's Recall is about 0.012 above Score's.
- **Condition only suits medium w**; at w = 6 it falls back to near the CFG curve.

### 3.3 One setting per method (`fig3_1_final`)

![](figures/fig3_1_final.png)

**Against CFG at the same IS** (`table_matched_is.md`):

| Method | Picked setting | IS | ΔFID ↓ | ΔPrecision ↑ | ΔRecall ↑ | ΔVendi ↑ |
|---|---|---|---|---|---|---|
| **Score (ours)** | λ=0.5 | 475 | −0.80 | **+0.007** | +0.005 | +0.017 |
| **Condition (ours)** | λ=0.25 | 451 | +0.01 | −0.009 | +0.017 | +0.011 |
| **Score + Condition (ours)** | default | 417 | −1.11 | −0.018 | +0.020 | +0.022 |
| **Score + APG (ours)** | λ=0.5 | 409 | −1.21 | −0.024 | +0.029 | +0.021 |
| **Score + CADS (ours)** | λ=0.5 | 397 | −0.85 | −0.054 | +0.032 | +0.042 |
| **Score + late cutoff (ours)** | w = 1 for t ≥ 0.8 | 453 | −0.77 | −0.012 | +0.022 | +0.033 |
| APG | default | 438 | −0.78 | −0.002 | +0.021 | +0.010 |
| CADS | τ1=0.8, τ2=0.95, s=0.05 | 417 | −1.34 | −0.046 | +0.037 | **+0.062** |
| FDG | default | 373 | −0.94 | −0.024 | +0.027 | +0.022 |
| Guidance interval | lo=0.3, hi=0.9 | 398 | **−1.86** | −0.036 | **+0.040** | +0.042 |

- Every method lies above the CFG curve (higher Recall and Vendi at the same IS).
- **Combining is not additive**: Score and APG / CADS all weaken guidance, so stacking them lowers IS and Precision
  together without more diversity than the baseline alone. Score + CADS is worse than CADS alone.
- With one point per method, the points land at different places on the CFG curve (IS 373 to 475), and above IS 450 the
  CFG Recall curve is flat, so single-point comparisons understate Score; see 3.1 and 3.2 for whole curves.
- The tuning rule looks only at ΔP + ΔR; at N = 1000 settings differ by about 0.01, close to noise, and it picked the
  most conservative Score (λ = 0.5).

### 3.4 All results (`table_final.md`, `table_sweep.md`; w = 3 and 6 for every method in `table_sweep_methods.md`)

| Method | Setting | FID ↓ | IS ↑ | Precision ↑ | Recall ↑ | Vendi ↑ |
|---|---|---|---|---|---|---|
| CFG w=1.5 | | 12.45 | 258.6 | 0.810 | 0.809 | 2.369 |
| CFG w=2 | | 13.17 | 352.4 | 0.873 | 0.803 | 2.204 |
| CFG w=3 | | 17.95 | 447.1 | 0.909 | 0.775 | 2.020 |
| CFG w=4 | | 20.54 | 477.2 | 0.910 | 0.772 | 1.939 |
| CFG w=6 | | 23.26 | 496.1 | 0.901 | 0.762 | 1.867 |
| Score (ours) | λ=1, w=2 | 12.19 | 330.9 | 0.845 | 0.816 | 2.256 |
| Score (ours) | λ=1, w=3 | 15.62 | 422.8 | 0.887 | 0.808 | 2.098 |
| Score (ours) | λ=1, w=4 | 18.28 | 463.0 | 0.895 | 0.796 | 2.017 |
| Score (ours) | λ=0.5, w=2 | 12.64 | 346.3 | 0.860 | 0.814 | 2.229 |
| Score (ours) | λ=0.5, w=3 | 16.65 | 441.5 | 0.898 | 0.793 | 2.050 |
| Score (ours) | λ=0.5, w=4 | 19.55 | 475.0 | 0.918 | 0.777 | 1.962 |
| Condition (ours) | λ=0.25 | 18.29 | 451.0 | 0.900 | 0.792 | 2.020 |
| Score + Condition (ours) | default | 15.34 | 417.4 | 0.879 | 0.803 | 2.099 |
| Score + APG (ours) | λ=0.5 | 14.82 | 409.1 | 0.870 | 0.815 | 2.115 |
| Score + CADS (ours) | λ=0.5 | 14.58 | 397.4 | 0.836 | 0.822 | 2.158 |
| Score + late cutoff (ours) | t ≥ 0.8 | 17.69 | 453.0 | 0.897 | 0.796 | 2.037 |
| APG | default | 16.72 | 438.2 | 0.904 | 0.799 | 2.047 |
| CADS | τ1=0.8, τ2=0.95, s=0.05 | 15.10 | 417.3 | 0.852 | 0.820 | 2.140 |
| FDG | default | 13.26 | 372.8 | 0.857 | 0.824 | 2.186 |
| Guidance interval | lo=0.3, hi=0.9 | 13.58 | 397.5 | 0.854 | 0.830 | 2.158 |

### 3.5 Tuning (`table_tuning.md`)

![](figures/fig3_2_tuning.png)

With the paper's parameters (τ1 = 0.5, τ2 = 0.9, s = 0.1) CADS reaches IS 68 only: on SiT's linear path the class is
settled within the first ~30% of steps, and the paper's window makes the condition almost pure noise during that time
(the class embeddings have a standard deviation of about 0.057, below s = 0.1). Moving the noising window to τ > 0.8
(t < 0.2) restores normal behaviour. Our implementation noises both the class and the null embedding (the paper's
Algorithm 1).

### 3.6 8-class comparison (SiT-XL/2, 8 seeds × 8 classes)

![](figures/fig3_3_8class.png)

![](figures/fig3_6_spread_over_time.png)

- The within-class low-frequency (layout) spread of different w separates at **t ≈ 0.1–0.3** and stays flat afterwards
  (`part3_compare/runs/main/over_time.csv`).
- Score's layout diversity is V_low = 0.73 (above no guidance) at the same classifier confidence as w = 4, but its
  DINOv2 Vendi stays at the w = 4 level.
- CADS here is the old code (null embedding not noised), kept only for the record.

### 3.7 Caveats

- One run at N = 3000, without confidence intervals; ΔPrecision and ΔRecall differences around 0.01 need a larger N or a
  paired bootstrap to confirm.
- Baselines were tuned at w = 4 only and keep that setting in the w sweep (3.2); retuning at w = 6 might help them.
- Our teammate's Parts 1 and 2 mostly use SiT-L/2; this part uses the official SiT-XL/2.
- FID comparability and the effect of N on the numbers: see "Metrics" in `part3_compare/README.md`.

---

## Files

| Path | Contents |
|---|---|
| `make_data.py` | Collects data from `part3_compare/runs/` |
| `make_figures.py` | Draws every figure and writes the tables; `STYLE` and `COLORS` at the top control the look |
| `data/p3_tuning.csv` | Tuning stage (N = 1000): metrics of every setting, the CFG value at the same IS, gain, whether picked |
| `data/p3_final.csv` | Final evaluation (N = 3000), all metrics |
| `data/p3_matched_quality.csv` | Each method minus CFG at the same IS |
| `data/p3_sweep.csv` | Score (λ = 0.5, 1) at w = 2, 3, 4, plus the CFG curve |
| `data/p3_sweep_methods.csv` | Every method at w = 3, 4, 6 (columns label, w), plus the CFG curve |
| `data/p3_imagenet_10k_defaults.csv` | Earlier N = 10k run (default settings, untuned), kept as a supplement |
| `data/p3_8class.csv` | 8-class comparison |
| `data/p3_spread_over_time.csv` | 8 classes: within-class spread of x̂ over t for each w (all and low frequencies) |
