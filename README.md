# Navier Stokes Gaussian Random Fields

A reproducible, PyTorch-based initial-condition generator for 2D incompressible
Navier–Stokes simulations and Fourier Neural Operator (FNO) benchmarks. This
repository **initializes isotropic Gaussian Random Fields (GRF) in the Fourier
domain as the very first step of every run**, in line with the project rules
documented in `.clinerules`.

## Overview

Before any Navier–Stokes dataset generation, FNO training/test, or error
analysis pipeline, the first step is the initialization of a Gaussian Random
Field (GRF). The sampled field serves as:

- a scalar initial vorticity condition $\omega(x, y)$ for the 2D
  vorticity–streamfunction formulation;
- the basis for a divergence-free velocity field $\mathbf{u} = \nabla^\perp \psi$
  obtained from a GRF streamfunction $\psi$.

All code, data files, and figure annotations are written in **English**, and
every artifact name contains the keyword
**"Navier Stokes Gaussian Random Fields"** (abbreviated **NSGRF**).

## Key features

- **Fourier-domain GRF sampling** with the isotropic energy spectrum

  $$S(k) = \left(k^2 + \tau^2\right)^{-\alpha}, \qquad k = \sqrt{k_x^2 + k_y^2}$$

- **Normalized wavenumbers** $k = 2\pi f$, explicit handling of the
  zero-frequency ($k = 0$) mode, and isotropic circular truncation
  $k_x^2 + k_y^2 \le K^2$
- **Divergence-free velocity** via the streamfunction identity
  $\mathbf{u} = \nabla^\perp \psi$ computed with spectral derivatives
  ($\nabla \cdot \mathbf{u} = 0$ in exact arithmetic)
- **95% confidence intervals** for all power-spectrum diagnostics, including a
  fully vectorized **spatial block bootstrap** for spatially autocorrelated
  2D fields
- **100% reproducibility**: a global seed fixed in the entry script plus a
  non-reusable seed stream
- **Fully vectorized / batched** sampling with PyTorch native operators — no
  Python-level loops inside the core sampling

## Methodology

### Gaussian Random Field initialization (highest priority)

Every pipeline starts by initializing the GRF:

1. Draw standard-normal white noise in physical space: $\xi \sim \mathcal{N}(0, 1)$.
2. Transform to the Fourier domain: $\hat{\xi} = \mathcal{F}[\xi]$.
3. Multiply by the amplitude spectrum $\sqrt{S(k)}$ with

   $$S(k) = \left(k^2 + \tau^2\right)^{-\alpha}, \qquad k = \sqrt{k_x^2 + k_y^2},$$

   apply the isotropic circular truncation $k_x^2 + k_y^2 \le K^2$, and keep the
   $k = 0$ mode finite so that no DC drift is introduced.
4. Transform back to physical space and take the real part.

The spectrum is scaled analytically so that the sampled fields have a target
standard deviation ($\sigma_{\text{target}} = 1.0$ by default).

### Divergence-free velocity (streamfunction formulation)

The streamfunction is sampled as $\psi \sim \mathrm{GRF}$; the velocity field is

$$\mathbf{u} = \nabla^\perp \psi = \left(\frac{\partial \psi}{\partial y},\, -\frac{\partial \psi}{\partial x}\right),$$

computed with spectral derivatives. This guarantees $\nabla \cdot \mathbf{u} = 0$
up to floating-point round-off.

### Statistical inference

All error/spectral evaluations include **95% confidence intervals**:

- a finite-sample $t$-interval across the batch of fields;
- a **spatial block bootstrap** interval, which resamples spatial blocks
  (default $16 \times 16$) with replacement — accounting for the spatial
  autocorrelation of 2D fields.

## Project structure

```text
navier-stokes/
├── .clinerules                                        # coding & physics rules (highest priority: GRF first)
├── README.md                                          # project documentation
├── LICENSE                                            # MIT license
├── CITATION.cff                                       # citation metadata (CFF 1.2.0)
├── requirements.txt                                   # pinned Python dependencies
├── navier_stokes_gaussian_random_fields.py            # NSGRF generator entry script
├── pseudo_spectral_method_navier_stokes_solver.py     # Pseudo-spectral NS solver + validation studies
├── pseudo_spectral_method_navier_stokes_research.md   # research note for the pseudo-spectral study
├── numerical_solution_navier_stokes_grf.py            # Numerical Solution example (GRF -> NS)
├── numerical_solution_navier_stokes_grf_example.md    # example documentation for the numerical solution
├── 2d_fno_model.py                                    # 2D FNO model (Lifting / Fourier / Projection)
├── 2d_fno_ground_truth_generator.py                   # 2D FNO ground-truth dataset (GRF -> NS solver)
├── 2d_fno_train.py                                    # 2D FNO training + evaluation (L2, spectrum, PDF)
├── 2d_fno_ablation_study.py                           # 2D FNO truncation-K ablation study (task 1)
├── 2d_fno_spatial_error_analysis.py                   # 2D FNO spatial error mapping (task 2)
├── 2d_fno_github_documentation.md                     # 2D FNO documentation for GitHub
├── 2d_fno_error_analysis_and_ablation.md              # ablation + error analysis report
└── outputs/                                           # English-named data, figures, reports
    ├── data_navier_stokes_gaussian_random_fields_samples.pt
    ├── fig_navier_stokes_gaussian_random_fields_samples.png
    ├── fig_navier_stokes_gaussian_random_fields_spectrum.png
    ├── fig_navier_stokes_gaussian_random_fields_streamfunction_velocity.png
    ├── report_navier_stokes_gaussian_random_fields.txt
    ├── stats_navier_stokes_gaussian_random_fields.json
    ├── data_pseudo_spectral_method_results.pt
    ├── fig_pseudo_spectral_method_*.png
    ├── report_pseudo_spectral_method.txt
    ├── stats_pseudo_spectral_method.json
    ├── data_numerical_solution_navier_stokes_grf.pt
    ├── fig_numerical_solution_grf_*.png
    ├── report_numerical_solution_navier_stokes_grf.txt
    ├── stats_numerical_solution_navier_stokes_grf.json
    ├── data_2d_fno_ground_truth.pt
    ├── model_2d_fno.pt
    ├── fig_2d_fno_*.png
    ├── report_2d_fno.txt
    └── stats_2d_fno.json
```

## Requirements

- Python >= 3.10
- PyTorch >= 2.0
- NumPy
- SciPy
- Matplotlib

The minimum versions are pinned in `requirements.txt`.

## Installation

```bash
# Clone the repository
git clone https://github.com/BattlePriestBarbara/Navier-Stokes-equations.git
cd Navier-Stokes-equations

# Install dependencies
pip install -r requirements.txt
```

Optionally, isolate the environment first:

```bash
# Optional: create and activate an isolated environment
conda create -n nsgrf python=3.10 -y
conda activate nsgrf

# then install the pinned dependencies
pip install -r requirements.txt
```

`requirements.txt` pins:

```text
torch>=2.0.0
numpy>=1.21.0
scipy>=1.7.0
matplotlib>=3.5.0
```

`pip install -r requirements.txt` installs the CPU build of PyTorch from PyPI by
default. For CUDA/GPU wheels, install PyTorch first following
<https://pytorch.org/get-started/locally/> and then run the command above; the
code selects the device automatically (`DEVICE`, CPU or CUDA).

Verify the installation with a default Gaussian Random Field run (all artifacts
are written to `outputs/`):

```bash
python navier_stokes_gaussian_random_fields.py
```

## Usage

```bash
# default: N=128, batch=4, alpha=2.5, tau=7.0, std target=1.0
python navier_stokes_gaussian_random_fields.py

# custom configuration
python navier_stokes_gaussian_random_fields.py \
    --grid-size 256 \
    --batch-size 8 \
    --alpha 3.0 \
    --tau 5.0 \
    --cutoff-fraction 0.6 \
    --std-target 1.0 \
    --n-bootstrap 500 \
    --block-size 16 \
    --outdir outputs
```

All command-line options:

| Option | Default | Description |
|---|---|---|
| `--grid-size` | `128` | Grid points per axis $N$ |
| `--domain-length` | `2*pi` | Physical domain length $L$ |
| `--batch-size` | `4` | Number of GRF fields to draw |
| `--alpha` | `2.5` | Smoothness exponent of the spectrum |
| `--tau` | `7.0` | Scale parameter of the spectrum |
| `--cutoff-fraction` | `0.75` | Circular truncation as a fraction of the Nyquist wavenumber |
| `--std-target` | `1.0` | Target field standard deviation |
| `--n-bootstrap` | `200` | Spatial block bootstrap replicates |
| `--block-size` | `16` | Spatial block size for the bootstrap |
| `--outdir` | `outputs` | Output directory |

## Outputs & results

The script produces the following English-named artifacts inside `outputs/`:

| Artifact | Description |
|---|---|
| `data_..._samples.pt` | PyTorch batch of GRF fields, streamfunction, divergence-free velocity, per-field power spectrum, and run parameters |
| `fig_..._samples.png` | Sample GRF scalar fields $\phi(x, y)$ |
| `fig_..._spectrum.png` | Theoretical vs empirical radially-averaged power spectrum with 95% CI ($t$-interval and spatial block bootstrap) |
| `fig_..._streamfunction_velocity.png` | Streamfunction, velocity arrows, and vorticity field |
| `report_..._txt` | Plain-text run report (parameters, statistics, CIs, divergence check) |
| `stats_..._json` | Machine-readable statistics |

### Example figures

**GRF sample fields**

![GRF sample fields](outputs/fig_navier_stokes_gaussian_random_fields_samples.png)

**Power spectrum with 95% confidence intervals**

![Power spectrum](outputs/fig_navier_stokes_gaussian_random_fields_spectrum.png)

**Divergence-free velocity from streamfunction**

![Streamfunction velocity](outputs/fig_navier_stokes_gaussian_random_fields_streamfunction_velocity.png)

### Validation highlights (seed 42)

- Field standard deviation: **0.994** (target 1.0)
- Field mean: **-6.0e-4** (no DC drift)
- Max $\lvert\nabla \cdot \mathbf{u}\rvert$: **~1.6e-4 … 1.9e-4** (float32 FFT
  round-off; zero in exact arithmetic)
- Empirical spectrum matches theory over $k \in [2.1,\, 47.4]$
- Byte-identical results across repeated runs (100% reproducible)

## Reproducibility

- The global random seed is fixed in the entry script (`GLOBAL_SEED = 42`).
- A `SeedStream` guarantees that a random state is **never reused**; each
  sampling call consumes a fresh derived seed, so train/validation/test splits
  remain reproducible.
- All stochastic operations use PyTorch generators with explicit seeds.

## Roadmap

- [x] 2D Navier–Stokes pseudo-spectral solver (vorticity–streamfunction
  formulation) with 3/2-rule dealiasing — see
  `pseudo_spectral_method_navier_stokes_solver.py` and
  `pseudo_spectral_method_navier_stokes_research.md`
- [x] Numerical Solution example: GRF data -> Navier-Stokes integration — see
  `numerical_solution_navier_stokes_grf.py` and
  `numerical_solution_navier_stokes_grf_example.md`
- [x] 2D Fourier Neural Operator (FNO) for vorticity evolution — see
  `2d_fno_model.py`, `2d_fno_train.py` and `2d_fno_github_documentation.md`
- [x] FNO truncation ablation study (K = 8/12/16/24/32) — see
  `2d_fno_ablation_study.py` and `2d_fno_error_analysis_and_ablation.md`
- [x] Spatial error mapping (single vortex / merging / shear layer) — see
  `2d_fno_spatial_error_analysis.py`
- [ ] Adaptive spectral-truncation mechanism motivated by the ablation and
  spatial-error findings
- [ ] Spatial block bootstrap for spatially correlated error statistics
  (already scaffolded in this repository)

## Citation

If you use this software in your research, please cite it as:

```bibtex
@software{yu2026navierstokes,
  title     = {Navier-Stokes Gaussian Random Fields},
  author    = {Xinhang Yu},
  year      = {2026},
  version   = {0.1.0},
  license   = {MIT},
  url       = {https://github.com/BattlePriestBarbara/Navier-Stokes-equations},
  note      = {Fourier-domain GRF sampling, pseudo-spectral Navier-Stokes solver,
               and Fourier Neural Operator implementation}
}
```

Machine-readable citation metadata is also provided in
[`CITATION.cff`](CITATION.cff), which GitHub uses for the "Cite this repository"
button.

## License

MIT License. See `LICENSE` for details.

## Acknowledgements

This project follows the research conventions for computational fluid dynamics
and neural operators: Gaussian Random Field initialization first, spectral
(instead of finite-difference) sampling, dealiasing-aware nonlinear terms, and
uncertainty quantification with 95% confidence intervals.


