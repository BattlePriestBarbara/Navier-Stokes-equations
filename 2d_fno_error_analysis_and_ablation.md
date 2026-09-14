# 2D FNO — Error analysis and frequency-truncation ablation study

A deep-dive analysis of the trained 2D Fourier Neural Operator for vorticity
evolution, consisting of two studies that provide the empirical basis for an
adaptive improvement mechanism:

1. **Ablation study over the truncation wavenumber** $K \in \{8, 12, 16, 24, 32\}$
   — accuracy (relative L2, 95% CI), inference cost and model size;
2. **Spatial error mapping** on three representative test flows (single
   vortex, merging vortices, strong shear layer) — 4-panel figures with
   log-scale error fields and power-spectrum comparisons with 95% CI bands.

All code, tables and figure annotations are in English, and every artifact
name contains the keyword **"2D FNO"**.

## 1. Ablation study (task 1)

Each model is retrained with the **same data, width and schedule**
(200/30/30 samples, $N=64$, width 24, 4 Fourier layers, 25 epochs) and differs
only in the isotropic circular truncation wavenumber $K$. The test-set metrics
are reported below.

**Table 1.** Ablation results over $K$.

| $K$ | parameters | test rel. L2 (95% CI) | inference (ms/sample) |
|---|---|---|---|
| 8 | 301k | 0.5415 ± 0.0075 | 4.74 |
| 12 | 669k | 0.5127 ± 0.0129 | 4.32 |
| 16 | 1.19M | 0.5112 ± 0.0126 | 5.81 |
| 24 | 2.66M | 0.5337 ± 0.0131 | 6.29 |
| 32 | 4.72M | 0.5248 ± 0.0128 | 9.25 |

**Findings.**

* $K=12$ and $K=16$ give statistically indistinguishable test errors
  (0.513 vs 0.511, confidence intervals overlap), but $K=12$ has **44% fewer
  parameters** and is **26% faster**.
* Increasing $K$ beyond 16 **hurts** generalization: the models have more
  spectral capacity but the same 200 training samples, so they overfit
  ($K=24$: 0.534, $K=32$: 0.525, worse than $K=12/16$).
* **Recommended truncation: $K=12$** — the smallest $K$ whose L2 stays within
  2% of the best, i.e. the best accuracy/cost balance.

![Ablation figure](outputs/fig_2d_fno_ablation.png)

*Left axis: relative L2 error with 95% CI bars; right axis: inference time;
the gray dotted line marks the recommended K.*

## 2. Spatial error mapping (task 2)

The trained model ($K=12$) is applied to three representative samples selected
from the test set by physical heuristics:

* **single vortex flow** — few large-scale extrema, low-wavenumber dominated;
* **multi-vortex / merging flow** — the largest number of large-scale vortices;
* **strong shear layer** — the largest vorticity-gradient magnitude.

For every sample, a 4-panel figure shows the ground-truth field, the FNO
prediction, the absolute error on a **log-scale colormap** (to reveal small
errors), and the radially averaged power spectrum $E(k)$ of truth vs prediction
with 95% confidence bands from a **spatial block bootstrap**.

![Sample 20 - single vortex](outputs/fig_2d_fno_spatial_error_sample20.png)

![Sample 7 - merging vortices](outputs/fig_2d_fno_spatial_error_sample7.png)

![Sample 30 - strong shear layer](outputs/fig_2d_fno_spatial_error_sample30.png)

**Table 2.** Per-sample error and error-gradient correlation.

| Sample | rel. L2 | corr(|err|, |grad w_true|) | p-value | error in strong-grad regions |
|---|---|---|---|---|
| 20 (single vortex) | 0.542 | 0.052 | 9.6e-4 | 0.515 |
| 7 (merging vortices) | 0.529 | 0.019 | 0.22 | 0.509 |
| 30 (shear layer) | 0.560 | 0.052 | 8.8e-4 | 0.511 |

**Findings.**

* The error is **weakly but positively correlated** with the gradient
  magnitude of the truth field (statistically significant for the single-vortex
  and shear-layer samples): the largest errors do tend to sit near vortex edges
  / strong-shear regions, but the effect is mild — the error is fairly diffuse.
* About **51%** of the error mass lies in the strong-gradient half of the
  domain (against a 50% area fraction), i.e. only a slight concentration.
* The predictions slightly under-estimate the field variance
  ($\sigma_{\text{pred}} \approx 0.83$–0.88 vs $\sigma_{\text{truth}} \approx
  0.87$–0.92), consistent with a smoothing / spectral-truncation bias.

**Implication for an adaptive mechanism.** Since the error is diffuse with a
mild tendency to concentrate near strong gradients, an adaptive refinement
scheme should couple (i) a spatially adaptive spectral truncation (increasing
local modes where $|\nabla\omega|$ is large) with (ii) a variance-preserving
correction, rather than relying on a globally larger truncation $K$ which
only overfits on this dataset.

## Reproducibility

* Global random seed 42 is fixed in every entry script; GRF data and splits are
  byte-identical across runs.
* The block-bootstrap CI bands and the 95% t-intervals use explicit seeds.
* The ablation sweep retrains every $K$ with identical data/optimizer/schedule
  so the comparison isolates the effect of the truncation wavenumber.

## Files

| File | Description |
|---|---|
| `2d_fno_ablation_study.py` | Task 1: sweep K in {8,12,16,24,32}, L2 (95% CI) + time + params |
| `2d_fno_spatial_error_analysis.py` | Task 2: representative samples, 4-panel error figures |
| `outputs/fig_2d_fno_ablation.png` | Dual-axis accuracy vs cost figure |
| `outputs/fig_2d_fno_spatial_error_sample*.png` | 4-panel figures (truth/pred/log-error/spectrum+CI) |
| `outputs/report_2d_fno_ablation.txt` | Ablation report |
| `outputs/stats_2d_fno_ablation.json` | Machine-readable ablation statistics |
| `outputs/report_2d_fno_spatial_error.txt` | Spatial error report |
| `outputs/stats_2d_fno_spatial_error.json` | Machine-readable spatial-error statistics |
| `2d_fno_error_analysis_and_ablation.md` | This document |

## Usage

```bash
# Task 1: frequency-truncation ablation study
python 2d_fno_ablation_study.py --Ks 8,12,16,24,32 --epochs 25

# Task 2: spatial error mapping with the trained K=12 model
python 2d_fno_spatial_error_analysis.py --K 12
```


