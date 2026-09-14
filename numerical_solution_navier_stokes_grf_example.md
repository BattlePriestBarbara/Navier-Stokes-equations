# Numerical Solution of the Navier-Stokes equations from Gaussian Random Field data

A complete, reproducible **numerical solution example** for the 2D incompressible
Navier-Stokes equations, initialized with Gaussian Random Field (GRF) data. The
initial vorticity fields are read from the data file produced by
`navier_stokes_gaussian_random_fields.py`, and the equations are integrated with
the dealiased Fourier pseudo-spectral method. Every artifact name carries the
keyword **"Numerical Solution"**, and all tables and figure annotations are in
English.

## Workflow

```text
navier_stokes_gaussian_random_fields.py            (GRF data, initialized FIRST)
        |
        v
data_navier_stokes_gaussian_random_fields_samples.pt
        |
        v
numerical_solution_navier_stokes_grf.py            (numerical solution)
        |
        +--> fig_numerical_solution_grf_*.png      (English figures)
        +--> report / stats / data .txt .json .pt
```

## Governing equations

In the vorticity-streamfunction formulation on a doubly periodic domain
$[0,2\pi)^2$,

$$
\frac{\partial\omega}{\partial t} + (\mathbf{u}\cdot\nabla)\,\omega
= \nu\,\nabla^2\omega,
\qquad
\nabla^2\psi = -\omega,
\qquad
\mathbf{u} = \nabla^\perp\psi,
$$

with the initial vorticity field $\omega_0(x,y)$ taken from the GRF data
$\omega_0 \sim \mathrm{GRF}$ with spectrum
$S(k)=(k^2+\tau^2)^{-\alpha}$, $\alpha=2.5$, $\tau=7$.

## Numerical method

* Fourier pseudo-spectral spatial discretization (all derivatives in the
  spectral domain, spectral Poisson solve);
* 3/2-rule padded dealiasing for the nonlinear advection term;
* explicit RK4 time stepping with a CFL-adaptive step that also respects the
  explicit-diffusion stability bound;
* divergence-free velocity $\mathbf{u}=\nabla^\perp\psi$ by construction.

## Example setup

| Parameter | Value |
|---|---|
| grid size $N$ | 128 |
| domain length $L$ | $2\pi$ |
| viscosity $\nu$ | 0.001 |
| final time $T$ | 5.0 |
| CFL number | 0.5 |
| number of GRF initial fields | 4 |
| random seed | 42 |

## Results

### Initial condition (GRF data)

The first GRF field is used as the initial vorticity, together with the
induced velocity field $\mathbf{u}=\nabla^\perp\psi$.

![GRF initial condition](outputs/fig_numerical_solution_grf_initial_condition.png)

### Vorticity evolution

Four snapshots of the numerical solution show the advection and (weak)
diffusion of the vorticity field.

![Vorticity evolution](outputs/fig_numerical_solution_grf_vorticity_evolution.png)

### Kinetic energy and enstrophy

For the viscous case the kinetic energy and enstrophy decay monotonically;
enstrophy decays faster because of its $k^2$ weighting.

![Conservation](outputs/fig_numerical_solution_grf_conservation.png)

### Power-spectrum evolution

The radial vorticity power spectrum at several times shows the transfer of
vorticity to smaller scales and the dissipation of the highest wavenumbers.

![Spectrum evolution](outputs/fig_numerical_solution_grf_spectrum_evolution.png)

### Final state

The final vorticity field and velocity field at $T=5$.

![Final state](outputs/fig_numerical_solution_grf_final_state.png)

### Batch statistics (all 4 GRF initial fields)

Each GRF field is integrated to $T=5$; the table reports the fraction of the
initial kinetic energy and enstrophy that survives at the final time.

**Table 1.** Batch statistics over all GRF initial fields.

| field | E(T)/E(0) | Z(T)/Z(0) | steps |
|---|---|---|---|
| 1 | 0.9091 | 0.5769 | 133 |
| 2 | 0.8987 | 0.5825 | 139 |
| 3 | 0.9445 | 0.5979 | 192 |
| 4 | 0.9344 | 0.5705 | 161 |
| mean ± 95% CI | 0.9217 ± 0.0340 | 0.5820 ± 0.0186 | — |

Over $T=5$ at $\nu=0.001$ the kinetic energy decays to about **92%** and the
enstrophy to about **58%** of their initial values, consistent with the
physical expectation that enstrophy is dissipated faster than energy.

## Reproducibility

* The GRF data file is generated once with a fixed global seed (`42`) by
  `navier_stokes_gaussian_random_fields.py`; the numerical solution script
  merely **loads** that data, so the initial conditions are byte-identical
  across runs.
* Every final time step is capped so the integration stops exactly at $T$.
* All stochastic operations use explicit PyTorch generators.

## Files

| File | Description |
|---|---|
| `numerical_solution_navier_stokes_grf.py` | Numerical solution entry script |
| `outputs/report_numerical_solution_navier_stokes_grf.txt` | Plain-text run report |
| `outputs/stats_numerical_solution_navier_stokes_grf.json` | Machine-readable statistics |
| `outputs/data_numerical_solution_navier_stokes_grf.pt` | Tensors: fields, histories, snapshots, spectra |
| `outputs/fig_numerical_solution_grf_*.png` | Figures (all annotations in English) |
| `numerical_solution_navier_stokes_grf_example.md` | This example document |

## How to reproduce

```bash
# 1) generate the Gaussian Random Field data (already done, fixed seed)
python navier_stokes_gaussian_random_fields.py

# 2) solve the Navier-Stokes equations from the GRF data
python numerical_solution_navier_stokes_grf.py

# custom parameters
python numerical_solution_navier_stokes_grf.py --nu 0.01 --T 3.0 --N 128
```

