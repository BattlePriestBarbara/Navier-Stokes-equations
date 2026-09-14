# Pseudo-spectral method for the 2D incompressible Navier-Stokes equations

A research note and empirical validation of a Fourier **pseudo-spectral method**
for the 2D incompressible Navier-Stokes equations in the vorticity-streamfunction
formulation. Every artifact (script, data, figure, table, report) carries the
keyword **"Pseudo-spectral method"** in its name, and all annotations are in
English.

## Abstract

We implement and validate a dealiased Fourier pseudo-spectral solver for

$$
\frac{\partial \omega}{\partial t} + (\mathbf{u}\cdot\nabla)\,\omega
= \nu\,\nabla^2\omega + F,
\qquad
\nabla^2\psi = -\omega,
\qquad
\mathbf{u} = \nabla^\perp\psi =
\left(\frac{\partial\psi}{\partial y},\, -\frac{\partial\psi}{\partial x}\right),
$$

on a doubly periodic domain $[0,L)^2$. The solver is validated against the
analytic Taylor-Green vortex decay (machine precision), a spectral
grid-convergence study on smooth Gaussian Random Field (GRF) initial
conditions, conservation of the inviscid invariants, and a comparison of the
advection term with and without the 3/2-rule dealiasing.

## Governing equations and formulation

For the 2D incompressible Navier-Stokes equations, the vorticity
$\omega = \nabla\times\mathbf{u}$ satisfies the transport equation above.
Because the flow is two-dimensional and incompressible, the velocity is
completely described by the streamfunction $\psi$ via
$\mathbf{u} = \nabla^\perp\psi$; the Poisson equation
$\nabla^2\psi = -\omega$ closes the system. This formulation enforces
$\nabla\cdot\mathbf{u} = 0$ by construction.

## Numerical scheme

### Pseudo-spectral spatial discretization

Every spatial derivative is taken in the Fourier domain:

* $\partial_x \to \mathrm{i}k_x$, $\partial_y \to \mathrm{i}k_y$, with the
  normalized wavenumbers $k = 2\pi f$ built from `torch.fft.fftfreq`;
* the spectral Poisson solve is exact: $\hat\psi = -\hat\omega/k^2$ for
  $k^2 > 0$ and $\hat\psi(0)=0$;
* the velocity is $\hat u = \mathrm{i}k_y\hat\psi$,
  $\hat v = -\mathrm{i}k_x\hat\psi$, giving $\nabla\cdot\mathbf{u}=0$ up to
  round-off.

### 3/2-rule dealiasing

The nonlinear advection $J = \mathbf{u}\cdot\nabla\omega$ is evaluated on a
grid padded to $M = 3N/2$ points per direction:

1. pad the spectra of $u$, $v$, $\partial_x\omega$, $\partial_y\omega$
   (positive frequencies at the start, negative frequencies folded to the end;
   the Nyquist row/column is dropped to preserve Hermitian symmetry);
2. transform to physical space with the amplitude-preserving rescaling
   $(M/N)^2$;
3. multiply $u\,\partial_x\omega + v\,\partial_y\omega$ on the $3N/2$ grid;
4. transform back and truncate to the resolved modes $|k|\le N/2$ with the
   rescaling $(N/M)^2$, so that the Fourier coefficients match the $N$-grid
   convention.

This removes the aliasing error that would otherwise fold the product's
high-wavenumber content back into the resolved band.

### Time integration

Explicit **RK4** in the Fourier domain with a CFL-adaptive time step that
honors both the advection bound ($\Delta t \le \mathrm{CFL}\,\Delta x /
\max|\mathbf{u}|$) and the RK4 explicit-diffusion stability bound for the
largest resolved (diagonal corner) mode,
$\Delta t \le 2.7853\,/\,(\nu k_{\max}^2)$. The final step is capped so that
the integration ends exactly at the requested final time.

### Initial conditions: Gaussian Random Field first

Following the project rule, the Gaussian Random Field (GRF) is initialized
**first** in the Fourier domain with the isotropic spectrum
$S(k)=(k^2+\tau^2)^{-\alpha}$, circular truncation $k\le K$, analytic
amplitude scaling to a target standard deviation, and a global fixed seed.

## Empirical validation

### 1. Taylor-Green vortex decay (analytic benchmark)

The Taylor-Green vortex $\omega_0 = 2\cos(x)\cos(y)$ has the exact decaying
solution $\omega(t) = 2\cos(x)\cos(y)\,e^{-2\nu t}$ (the advection term
vanishes identically for this single-mode field). Table 1 reports the error
after $T=2$ at $\nu=0.05$ together with 95% confidence intervals of the mean
absolute error field obtained by a **spatial block bootstrap**.

**Table 1.** Taylor-Green benchmark at $T=2$, $\nu=0.05$.

| $N$ | steps | $dt$ | max error | rel. L2 | mean \|err\| | 95% CI [lo, hi] |
|---|---|---|---|---|---|---|
| 32 | 19 | 0.102 | 2.38e-07 | 7.83e-08 | 4.38e-08 | [3.92e-08, 4.80e-08] |
| 64 | 74 | 0.014 | 4.77e-07 | 2.19e-07 | 1.36e-07 | [1.15e-07, 1.57e-07] |
| 128 | 295 | 0.001 | 7.15e-07 | 2.90e-07 | 1.86e-07 | [1.59e-07, 2.13e-07] |

All three resolutions reach the float32 round-off floor (~1e-7), proving the
solver is exact to machine precision for this benchmark.

![Taylor-Green validation](outputs/fig_pseudo_spectral_method_taylor_green_validation.png)

### 2. Spectral grid convergence (GRF initial condition)

Because the Taylor-Green field is a single Fourier mode, a finer grid cannot
reduce the (already round-off-level) error. To demonstrate the **spectral**
(exponential) convergence of the discretization, a smooth GRF initial condition
(modest cutoff, resolved on every tested grid) is integrated at $N=32,64,128$
and compared against the finest-grid reference. Table 2 shows the relative L2
error, which drops by a factor ~530 when $N$ doubles from 32 to 64.

**Table 2.** Grid convergence on a GRF initial condition ($T=2$, $\nu=0.01$).

| $N$ | rel. L2 error vs finest reference |
|---|---|
| 32 | 7.31e-03 |
| 64 | 1.37e-05 |
| 128 | 0 (reference) |

![GRF grid convergence](outputs/fig_pseudo_spectral_method_grid_convergence_grf.png)

For completeness, the Taylor-Green "convergence" plot (errors pinned at the
round-off floor) is also included.

![Taylor-Green convergence](outputs/fig_pseudo_spectral_method_grid_convergence.png)

### 3. Inviscid invariants (GRF initial condition, $\nu=0$)

For the inviscid equation, kinetic energy $E$ and enstrophy $Z$ are conserved
by the continuous dynamics. The dealiased solver conserves $E$ to **2.3e-4**
(0.023%) and $Z$ to **3.5e-2** (3.5%) over $T=3$; the residual enstrophy drift
reflects the enstrophy cascade to the grid scale, which a truncated system
cannot resolve.

![Inviscid conservation](outputs/fig_pseudo_spectral_method_inviscid_conservation.png)

### 4. Dealiasing study (3/2 rule)

The same GRF flow is integrated with and without the 3/2-rule dealiasing.
Table 3 quantifies the benefit of dealiasing on the conservation of energy.

**Table 3.** Maximum kinetic-energy drift over $T=2$ (inviscid).

| configuration | max \|E(t)/E(0) − 1\| |
|---|---|
| with 3/2-rule dealiasing | 9.46e-05 |
| without dealiasing | 8.17e-04 |

The dealiased run conserves energy about **8.6× better** than the aliased run.

![Dealiasing study](outputs/fig_pseudo_spectral_method_dealiasing_study.png)

### 5. Viscous evolution from a GRF initial condition

Finally, a viscous run ($\nu=0.01$) from a GRF initial vorticity field shows
the expected smoothing of small scales by diffusion.

![Vorticity evolution](outputs/fig_pseudo_spectral_method_vorticity_evolution.png)

## Reproducibility

* The global random seed is fixed in the entry script (`GLOBAL_SEED = 42`); a
  `SeedStream` guarantees a random state is never reused.
* The GRF initial condition is sampled **first** (project rule), so every
  downstream statistic inherits the same fixed randomness.
* Every final time step is capped so the integration ends exactly at the
  requested $T$; all error metrics are therefore computed at identical final
  times.
* All stochastic operations use explicit PyTorch generators.

## Implementation files

| File | Description |
|---|---|
| `pseudo_spectral_method_navier_stokes_solver.py` | Entry script: solver + all validation studies |
| `outputs/report_pseudo_spectral_method.txt` | Plain-text run report (this document's numbers) |
| `outputs/stats_pseudo_spectral_method.json` | Machine-readable statistics |
| `outputs/data_pseudo_spectral_method_results.pt` | Tensors: GRF, Taylor-Green fields, histories, spectra |
| `outputs/fig_pseudo_spectral_method_*.png` | Figures (all annotations in English) |
| `pseudo_spectral_method_navier_stokes_research.md` | This research note |

## Conclusions

1. The dealiased Fourier pseudo-spectral solver reproduces the analytic
   Taylor-Green decay to **float32 machine precision** (~1e-7) at every
   tested resolution.
2. The GRF grid-convergence study confirms **spectral (exponential)
   convergence**: the relative L2 error falls by ~530× when the grid is
   doubled.
3. The inviscid invariants are conserved to 0.023% (energy) and 3.5%
   (enstrophy) with dealiasing; the residual drift is the expected signature
   of the enstrophy cascade at finite resolution.
4. The 3/2-rule dealiasing improves energy conservation by ~8.6× compared
   with the aliased product, confirming that the padded dealiasing removes the
   spurious high-wavenumber feedback.

## References

* Gottlieb, D. & Orszag, S. A., *Numerical Analysis of Spectral Methods*, SIAM, 1977.
* Canuto, C., Hussaini, M. Y., Quarteroni, A. & Zang, T. A., *Spectral Methods
  in Fluid Dynamics*, Springer, 1988.
* Orszag, S. A., "On the elimination of aliasing in finite-difference schemes
  by filtering high-wavenumber components," *J. Atmos. Sci.*, 28, 1971.
* Li, Z., Kovachki, N., Azizzadenesheli, K. et al., "Fourier Neural Operator
  for parametric partial differential equations," ICLR, 2021.


