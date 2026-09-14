"""
Pseudo-spectral method - 2D incompressible Navier-Stokes solver and validation.

This is the "Pseudo-spectral method" research entry point. It implements and
empirically validates a Fourier pseudo-spectral solver for the 2D incompressible
Navier-Stokes equations in the vorticity-streamfunction formulation:

    d(w)/dt + (u . grad) w = nu * lap(w) + F,
    lap(psi) = -w,
    u = curl^perp(psi) = (dpsi/dy, -dpsi/dx),

on the doubly periodic domain [0, L)^2.

Numerical scheme
----------------
* Pseudo-spectral spatial discretization: every spatial derivative is taken in
  the Fourier domain (spectral accuracy, no numerical diffusion).
* 3/2-rule padded dealiasing for the nonlinear advection term (default on), so
  that no aliasing error pollutes the high-wavenumber content.
* RK4 time stepping in the Fourier domain with a CFL-adaptive time step that
  respects both the advection CFL and the explicit-diffusion CFL.
* Divergence-free velocity by construction (spectral curl of the streamfunction
  psi gives div u = 0 up to round-off).
* Initial condition: Gaussian Random Field (GRF) initialized FIRST, as required
  by the project rules.

Empirical validation studies
----------------------------
1. Taylor-Green vortex decay against the analytic solution
   w(t) = 2 cos(x) cos(y) exp(-2 nu t)  -> error metrics with 95% confidence
   intervals from a spatial block bootstrap.
2. Spectral grid-convergence study (N = 32, 64, 128).
3. Inviscid invariants: kinetic energy and enstrophy conservation.
4. Dealiasing study: power spectra with and without the 3/2 rule.

All code, comments, file names, tables and figure annotations are in English,
and every artifact name contains the keyword "Pseudo-spectral method".

Usage:
    python pseudo_spectral_method_navier_stokes_solver.py
    python pseudo_spectral_method_navier_stokes_solver.py --N 128 --nu 0.01
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")  # headless backend; figures are saved to disk

import matplotlib.pyplot as plt
import numpy as np
import torch

# --------------------------------------------------------------------------- #
# Global configuration (fixed seeds in the entry script -> 100% reproducible)
# --------------------------------------------------------------------------- #
GLOBAL_SEED = 42
torch.manual_seed(GLOBAL_SEED)
np.random.seed(GLOBAL_SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SeedStream:
    """Deterministic seed stream: a random state is never reused."""

    def __init__(self, base_seed: int) -> None:
        self._state = base_seed

    def next(self) -> int:
        seed = self._state
        self._state += 1
        return seed


def sample_grf(
    grid_size: int,
    domain_length: float,
    alpha: float = 2.5,
    tau: float = 7.0,
    cutoff_fraction: float = 0.75,
    std_target: float = 1.0,
    seed: int = 0,
    device: torch.device = DEVICE,
) -> torch.Tensor:
    """
    Fourier-domain Gaussian Random Field (rule: GRF is initialized FIRST).

    White noise is FFT'd, multiplied by sqrt(S(k)) with
    S(k) = (k^2 + tau^2)^(-alpha), circularly truncated to k <= K, then
    transformed back to physical space (real part). The spectrum is scaled so
    that the field has the target standard deviation.
    """
    generator = torch.Generator(device=device).manual_seed(seed)
    freqs = torch.fft.fftfreq(grid_size, d=domain_length / grid_size, device=device)
    k1 = 2.0 * np.pi * freqs
    ky, kx = torch.meshgrid(k1, k1, indexing="ij")
    k2 = kx ** 2 + ky ** 2
    nyquist = np.pi * grid_size / domain_length
    K = cutoff_fraction * nyquist
    mask = k2 <= K ** 2
    spectrum = (k2 + tau ** 2) ** (-alpha)
    variance_raw = float((spectrum * mask).sum().item()) / float(grid_size ** 2)
    scale = std_target / float(np.sqrt(variance_raw))
    amp = torch.sqrt(spectrum) * mask * scale
    noise = torch.randn(grid_size, grid_size, device=device, generator=generator)
    w_hat = torch.fft.fft2(noise) * amp
    return torch.fft.ifft2(w_hat).real


def spectral_downsample(field: torch.Tensor, n_out: int) -> torch.Tensor:
    """Spectral downsample N -> N_out preserving the physical amplitude."""
    N = field.shape[0]
    hat = torch.fft.fft2(field)
    n0 = n_out // 2
    s = N - (n_out - 1 - n0)
    out = torch.zeros(n_out, n_out, dtype=hat.dtype, device=field.device)
    out[: n0 + 1, : n0 + 1] = hat[: n0 + 1, : n0 + 1]
    out[: n0 + 1, n0 + 1:] = hat[: n0 + 1, s:]
    out[n0 + 1:, : n0 + 1] = hat[s:, : n0 + 1]
    out[n0 + 1:, n0 + 1:] = hat[s:, s:]
    out = out * (n_out / N) ** 2
    return torch.fft.ifft2(out).real


def spatial_block_bootstrap_ci(
    error_field: torch.Tensor,
    n_boot: int = 500,
    block_size: int = 8,
    seed: int = 0,
) -> Tuple[float, float]:
    """
    95% CI of the spatial mean of a 2D error field via spatial block bootstrap.

    Blocks of size (block_size, block_size) are resampled with replacement and
    reassembled into pseudo-fields; the distribution of their spatial means
    yields the bootstrap confidence interval (vectorized, no Python loops).
    """
    N = error_field.shape[0]
    nb = N // block_size
    blocks = (
        error_field.reshape(nb, block_size, nb, block_size)
        .permute(0, 2, 1, 3)
        .reshape(nb * nb, block_size, block_size)
    )
    generator = torch.Generator(device=error_field.device).manual_seed(seed)
    draw = torch.randint(0, blocks.shape[0], (n_boot, nb * nb), generator=generator)
    pseudo = (
        blocks[draw]
        .reshape(n_boot, nb, nb, block_size, block_size)
        .permute(0, 1, 3, 2, 4)
        .reshape(n_boot, N, N)
    )
    means = pseudo.mean(dim=(1, 2))
    lo = torch.quantile(means, 0.025)
    hi = torch.quantile(means, 0.975)
    return lo.item(), hi.item()


class PseudoSpectralNavierStokes2D:
    """Fourier pseudo-spectral solver, vorticity-streamfunction formulation."""

    def __init__(
        self,
        grid_size: int = 64,
        domain_length: float = 2.0 * np.pi,
        nu: float = 0.01,
        cfl: float = 0.5,
        dealias: bool = True,
        force_hat: Optional[torch.Tensor] = None,
        device: torch.device = DEVICE,
    ) -> None:
        self.n = grid_size
        self.L = domain_length
        self.nu = nu
        self.cfl = cfl
        self.dealias = dealias
        self.device = device
        self.M = (3 * grid_size) // 2  # padded grid size for the 3/2 rule

        # Normalized wavenumbers k = 2*pi*f (f in cycles per unit length).
        freqs = torch.fft.fftfreq(self.n, d=self.L / self.n, device=self.device)
        k1 = 2.0 * np.pi * freqs
        self.ky, self.kx = torch.meshgrid(k1, k1, indexing="ij")
        self.k2 = self.kx ** 2 + self.ky ** 2
        self.k_radius = torch.sqrt(self.k2)
        self.lap_hat = -self.k2  # Fourier symbol of the Laplacian

        # Poisson solver: psi_hat = -w_hat / k^2, with k = 0 mode zeroed.
        self._poisson_denom = self.k2.clone()
        self._poisson_denom[self.k2 == 0] = 1.0
        self._poisson_mask = self.k2 > 0

        if force_hat is None:
            self.force_hat = torch.zeros(
                (self.n, self.n), dtype=torch.complex64, device=self.device
            )
        else:
            self.force_hat = force_hat.to(device)

        # Radial bins used for power-spectrum estimation (no Python loops).
        self.n_bins = self.n // 2
        self._bin_edges = np.linspace(
            0.0, float(self.k_radius.max().item()), self.n_bins + 1
        )
        self._bin_centers = 0.5 * (self._bin_edges[:-1] + self._bin_edges[1:])
        edges_t = torch.tensor(self._bin_edges, dtype=torch.float64, device=self.device)
        self._bin_idx = (
            torch.bucketize(self.k_radius.reshape(-1).to(torch.float64), edges_t)
            .clamp(1, self.n_bins)
            - 1
        )

    # ------------------------------------------------------------------ #
    # Spectral operators
    # ------------------------------------------------------------------ #
    def streamfunction(self, w_hat: torch.Tensor) -> torch.Tensor:
        """Solve lap(psi) = -w in the Fourier domain (spectral Poisson)."""
        psi_hat = -w_hat / self._poisson_denom
        return torch.where(self._poisson_mask, psi_hat, torch.zeros_like(psi_hat))

    def velocities(self, psi_hat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        u = curl^perp(psi) = (dpsi/dy, -dpsi/dx) via spectral derivatives.

        Axis-0 wavenumber = ky (derivatives along the x-direction, dim=-2),
        axis-1 wavenumber = kx (derivatives along the y-direction, dim=-1).
        """
        u_hat = 1j * self.kx * psi_hat   # dpsi/dy  (dim = -1)
        v_hat = -1j * self.ky * psi_hat  # -dpsi/dx (dim = -2)
        return u_hat, v_hat

    def _pad_3half(self, f_hat: torch.Tensor) -> torch.Tensor:
        """
        Zero-pad a 2D spectrum from N to M = 3N/2 (3/2-rule dealiasing).

        Positive frequencies stay at the start; negative frequencies move to
        the end of the padded array, preserving the exact Fourier mode
        locations on the larger grid. The Nyquist row/column (index N/2) is
        zeroed in the padded array: its Hermitian partner would fall on the
        M-grid at M - N/2, which the folded block does not cover, so dropping
        it keeps the padded spectrum Hermitian (real physical fields).
        """
        M = self.M
        out = torch.zeros(f_hat.shape[:-2] + (M, M), dtype=f_hat.dtype, device=f_hat.device)
        n0 = self.n // 2
        s = M - (self.n - 1 - n0)  # start index of the negative-frequency block
        out[..., :n0, :n0] = f_hat[..., :n0, :n0]
        out[..., :n0, s:] = f_hat[..., :n0, n0 + 1:]
        out[..., s:, :n0] = f_hat[..., n0 + 1:, :n0]
        out[..., s:, s:] = f_hat[..., n0 + 1:, n0 + 1:]
        # Nyquist row/column and corner are intentionally left as zero.
        return out

    def _unpad_3half(self, g_hat: torch.Tensor) -> torch.Tensor:
        """
        Truncate an M = 3N/2 spectrum back to the resolved N x N grid.

        Positive frequencies (0..N/2, including Nyquist) are kept in place;
        the high-frequency tail of the M-grid (which holds the negative
        frequencies) is folded back to the end of the N-grid, preserving the
        Hermitian symmetry of real fields.
        """
        N = self.n
        M = self.M
        n0 = N // 2
        s = M - (N - 1 - n0)  # start index of the negative-frequency block
        out = torch.zeros(g_hat.shape[:-2] + (N, N), dtype=g_hat.dtype, device=g_hat.device)
        out[..., : n0 + 1, : n0 + 1] = g_hat[..., : n0 + 1, : n0 + 1]
        out[..., : n0 + 1, n0 + 1:] = g_hat[..., : n0 + 1, s:]
        out[..., n0 + 1:, : n0 + 1] = g_hat[..., s:, : n0 + 1]
        out[..., n0 + 1:, n0 + 1:] = g_hat[..., s:, s:]
        return out

    def advection(self, w_hat: torch.Tensor) -> torch.Tensor:
        """
        Advection term J = u . grad(w) = u dw/dx + v dw/dy.

        With the 3/2 rule the multiplication is performed on the 3N/2 grid so
        that no aliasing folds high-wavenumber content back into the resolved
        modes; the product spectrum is then truncated back to N x N.
        """
        psi_hat = self.streamfunction(w_hat)
        u_hat, v_hat = self.velocities(psi_hat)
        kx = self.kx.to(w_hat.dtype)   # wavenumber along dim = -1 (y)
        ky = self.ky.to(w_hat.dtype)   # wavenumber along dim = -2 (x)
        dw_dx_hat = 1j * ky * w_hat
        dw_dy_hat = 1j * kx * w_hat
        if self.dealias:
            # torch.fft.ifft2 normalizes by M^2, so rescale the padded physical
            # fields by (M/N)^2 to preserve the amplitude of the N-grid field,
            # and rescale the truncated product spectrum by (N/M)^2 so that the
            # M-grid Fourier coefficients (M^2 * c_k) match the N-grid
            # convention (N^2 * c_k).
            pad_scale = (self.M / self.n) ** 2
            trunc_scale = (self.n / self.M) ** 2
            u = torch.fft.ifft2(self._pad_3half(u_hat)).real * pad_scale
            v = torch.fft.ifft2(self._pad_3half(v_hat)).real * pad_scale
            wx = torch.fft.ifft2(self._pad_3half(dw_dx_hat)).real * pad_scale
            wy = torch.fft.ifft2(self._pad_3half(dw_dy_hat)).real * pad_scale
            conv = u * wx + v * wy
            conv_hat = trunc_scale * self._unpad_3half(torch.fft.fft2(conv))
        else:
            u = torch.fft.ifft2(u_hat).real
            v = torch.fft.ifft2(v_hat).real
            wx = torch.fft.ifft2(dw_dx_hat).real
            wy = torch.fft.ifft2(dw_dy_hat).real
            conv_hat = torch.fft.fft2(u * wx + v * wy)
        return conv_hat

    def rhs(self, w_hat: torch.Tensor) -> torch.Tensor:
        """Fourier-space right-hand side: dw/dt = -J(w, psi) + nu lap(w) + F."""
        conv = self.advection(w_hat)             # J(w, psi) = u . grad(w)
        dissip = self.nu * self.lap_hat * w_hat  # nu * lap(w)
        return -conv + dissip + self.force_hat

    def dt_from_cfl(self, w_hat: torch.Tensor) -> float:
        """CFL-adaptive time step: advection CFL + explicit-diffusion CFL."""
        psi_hat = self.streamfunction(w_hat)
        u_hat, v_hat = self.velocities(psi_hat)
        u = torch.fft.ifft2(u_hat).real
        v = torch.fft.ifft2(v_hat).real
        speed = torch.sqrt(u * u + v * v).amax().item()
        dx = self.L / self.n
        dt_adv = self.cfl * dx / max(speed, 1e-12)
        if self.nu > 0:
            # RK4 explicit-diffusion stability bound for the largest resolved
            # (diagonal corner) mode: z = -nu * k_max^2 * dt >= -2.7853.
            k_max_sq = 2.0 * (np.pi * self.n / self.L) ** 2
            dt_diff = 2.7853 / (self.nu * k_max_sq)
        else:
            dt_diff = float("inf")
        return min(dt_adv, dt_diff)

    def _rk4(self, w_hat: torch.Tensor, dt: float) -> torch.Tensor:
        """One explicit RK4 stage sequence with a prescribed time step."""
        k1 = self.rhs(w_hat)
        k2 = self.rhs(w_hat + 0.5 * dt * k1)
        k3 = self.rhs(w_hat + 0.5 * dt * k2)
        k4 = self.rhs(w_hat + dt * k3)
        return w_hat + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def step(self, w_hat: torch.Tensor) -> Tuple[torch.Tensor, float]:
        """One explicit RK4 step with a CFL-adaptive time step."""
        dt = self.dt_from_cfl(w_hat)
        return self._rk4(w_hat, dt), dt

    # ------------------------------------------------------------------ #
    # Diagnostics
    # ------------------------------------------------------------------ #
    def energy(self, w_hat: torch.Tensor) -> float:
        """Kinetic energy E = 0.5 * sum_k k^2 |psi_hat|^2 / N^2."""
        psi_hat = self.streamfunction(w_hat)
        return float((0.5 * (self.k2 * psi_hat.abs() ** 2).sum().real / (self.n ** 2)).item())

    def enstrophy(self, w_hat: torch.Tensor) -> float:
        """Enstrophy Z = 0.5 * sum_k |w_hat|^2 / N^2."""
        return float((0.5 * (w_hat.abs() ** 2).sum().real / (self.n ** 2)).item())

    def vorticity_spectrum(self, w_hat: torch.Tensor) -> Tuple[np.ndarray, torch.Tensor]:
        """Radially averaged vorticity power spectrum E_w(k)."""
        power = (w_hat.abs() ** 2).reshape(-1) / (self.n ** 2)
        counts = torch.bincount(self._bin_idx, minlength=self.n_bins).to(torch.float64)
        binned = torch.zeros(self.n_bins, dtype=torch.float64, device=self.device)
        binned.index_add_(0, self._bin_idx, power.to(torch.float64))
        return self._bin_centers, binned / counts

    def to_physical(self, w_hat: torch.Tensor) -> torch.Tensor:
        """Inverse FFT back to the physical vorticity field."""
        return torch.fft.ifft2(w_hat).real


# --------------------------------------------------------------------------- #
# Empirical study runners
# --------------------------------------------------------------------------- #
def taylor_green_initial(grid_size: int, domain_length: float, device: torch.device = DEVICE) -> torch.Tensor:
    """Taylor-Green vortex initial vorticity w0 = 2 cos(x) cos(y)."""
    x = torch.arange(grid_size, device=device).double() * (domain_length / grid_size)
    X, Y = torch.meshgrid(x, x, indexing="ij")
    return (2.0 * torch.cos(X) * torch.cos(Y)).float()


def run_taylor_green_validation(
    grid_list: List[int],
    domain_length: float,
    nu: float,
    cfl: float,
    t_final: float,
    dealias: bool = True,
    device: torch.device = DEVICE,
) -> Dict[int, Dict[str, float]]:
    """
    Benchmark against the analytic Taylor-Green decay w(t) = w0 exp(-2 nu t).

    For every resolution N, integrate up to t_final and report error metrics
    together with a 95% confidence interval (spatial block bootstrap) of the
    mean absolute error field.
    """
    results: Dict[int, Dict[str, float]] = {}
    for N in grid_list:
        solver = PseudoSpectralNavierStokes2D(
            grid_size=N, domain_length=domain_length, nu=nu, cfl=cfl,
            dealias=dealias, device=device,
        )
        w_an0 = taylor_green_initial(N, domain_length, device=device)
        w_hat = torch.fft.fft2(w_an0)
        t = 0.0
        n_steps = 0
        dt = 0.0
        while t < t_final - 1e-12:
            dt_cfl = solver.dt_from_cfl(w_hat)
            dt = min(dt_cfl, t_final - t)   # cap the final step at t_final
            w_hat = solver._rk4(w_hat, dt)
            t += dt
            n_steps += 1
        w_num = solver.to_physical(w_hat)
        w_an = (w_an0 * np.exp(-2.0 * nu * t_final)).float()
        err = w_num - w_an
        abs_err = err.abs()
        max_err = float(abs_err.max().item())
        rel_l2 = float((err.pow(2).sum().sqrt() / w_an.pow(2).sum().sqrt()).item())
        mean_abs_err = float(abs_err.mean().item())
        lo, hi = spatial_block_bootstrap_ci(
            abs_err, n_boot=300, block_size=max(4, N // 8), seed=GLOBAL_SEED + N
        )
        results[N] = {
            "t_end": t,
            "n_steps": n_steps,
            "dt_final": dt,
            "max_err": max_err,
            "rel_l2": rel_l2,
            "mean_abs_err": mean_abs_err,
            "ci_lo": lo,
            "ci_hi": hi,
            "w_num": w_num.cpu(),
            "w_an": w_an.cpu(),
            "err": err.cpu(),
        }
    return results


def run_inviscid_evolution(
    solver: PseudoSpectralNavierStokes2D,
    w0: torch.Tensor,
    t_final: float,
    snapshot_every_steps: int = 20,
    max_steps: Optional[int] = None,
) -> Dict:
    """Integrate the flow (inviscid or viscous) and record invariants + snapshots."""
    w_hat = torch.fft.fft2(w0)
    e0 = solver.energy(w_hat)
    z0 = solver.enstrophy(w_hat)
    history = {
        "t": [0.0],
        "energy": [e0],
        "enstrophy": [z0],
        "dt": [],
        "n_steps": 0,
    }
    snapshots: List[Tuple[float, torch.Tensor]] = [(0.0, w0.cpu())]
    t = 0.0
    step = 0
    while t < t_final - 1e-12:
        dt_cfl = solver.dt_from_cfl(w_hat)
        dt = min(dt_cfl, t_final - t)   # cap the final step at t_final
        w_hat = solver._rk4(w_hat, dt)
        t += dt
        step += 1
        if step % snapshot_every_steps == 0:
            history["t"].append(t)
            history["energy"].append(solver.energy(w_hat))
            history["enstrophy"].append(solver.enstrophy(w_hat))
            history["dt"].append(dt)
            snapshots.append((t, solver.to_physical(w_hat).cpu()))
        if max_steps is not None and step >= max_steps:
            break
    # append the final state so t_end and the drift metrics are exact
    history["t"].append(t)
    history["energy"].append(solver.energy(w_hat))
    history["enstrophy"].append(solver.enstrophy(w_hat))
    history["n_steps"] = step
    return history, snapshots, w_hat


def run_grid_convergence_study(
    grid_list: List[int],
    domain_length: float,
    nu: float,
    cfl: float,
    t_final: float,
    cutoff_fraction: float = 0.2,
    seed: int = GLOBAL_SEED,
    device: torch.device = DEVICE,
) -> Dict[int, Dict[str, float]]:
    """
    Spectral grid-convergence study on a smooth GRF initial condition.

    The initial condition is sampled on the finest grid with a modest cutoff
    (well resolved on every tested grid) and spectrally downsampled for the
    coarser runs. Each resolution is integrated to t_final and compared with
    the finest-grid reference (downsampled), giving a relative L2 error that
    should drop spectrally as N grows.
    """
    n_finest = max(grid_list)
    w_fine = sample_grf(
        n_finest, domain_length, cutoff_fraction=cutoff_fraction,
        std_target=1.0, seed=seed, device=device,
    )
    sols: Dict[int, torch.Tensor] = {}
    for N in grid_list:
        w0 = w_fine if N == n_finest else spectral_downsample(w_fine, N)
        solver = PseudoSpectralNavierStokes2D(
            grid_size=N, domain_length=domain_length, nu=nu, cfl=cfl,
            dealias=True, device=device,
        )
        w_hat = torch.fft.fft2(w0)
        t = 0.0
        while t < t_final - 1e-12:
            dt = min(solver.dt_from_cfl(w_hat), t_final - t)
            w_hat = solver._rk4(w_hat, dt)
            t += dt
        sols[N] = solver.to_physical(w_hat).cpu()
    results: Dict[int, Dict[str, float]] = {}
    w_ref = sols[n_finest]
    for N in grid_list:
        if N == n_finest:
            results[N] = {"rel_l2": 0.0}
            continue
        w_num = sols[N]
        w_ref_N = spectral_downsample(w_ref, N)
        denom = float(w_ref_N.pow(2).sum().sqrt().item())
        rel = float((w_num - w_ref_N).pow(2).sum().sqrt().item()) / max(denom, 1e-30)
        results[N] = {"rel_l2": rel}
    return results


def run_dealiasing_study(
    grid_size: int,
    domain_length: float,
    nu: float,
    cfl: float,
    t_final: float,
    w0: torch.Tensor,
    device: torch.device = DEVICE,
) -> Dict[str, Dict]:
    """Compare the same flow integrated with and without the 3/2 dealiasing."""
    out: Dict[str, Dict] = {}
    for dealias in (False, True):
        solver = PseudoSpectralNavierStokes2D(
            grid_size=grid_size, domain_length=domain_length, nu=nu, cfl=cfl,
            dealias=dealias, device=device,
        )
        history, snapshots, w_hat = run_inviscid_evolution(
            solver, w0, t_final, snapshot_every_steps=1,
        )
        centers, spec = solver.vorticity_spectrum(w_hat)
        key = "dealias_on" if dealias else "dealias_off"
        out[key] = {
            "centers": centers,
            "spectrum": spec.cpu().numpy(),
            "energy_history": history["energy"],
            "t_history": history["t"],
            "t_end": history["t"][-1],
            "n_steps": history["n_steps"],
        }
    return out


# --------------------------------------------------------------------------- #
# Plotting (all annotations in English)
# --------------------------------------------------------------------------- #
def plot_taylor_green(
    tg: Dict,
    domain_length: float,
    outpath: str,
) -> None:
    """Numeric vs analytic Taylor-Green vorticity and the error field."""
    w_num = tg["w_num"]
    w_an = tg["w_an"]
    err = tg["err"]
    vmax = float(w_an.abs().max().item())
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    for ax, field, title, cmap, label in (
        (axes[0], w_num, "Numerical vorticity  w(x, y, T)", "RdBu_r", "w"),
        (axes[1], w_an, "Analytic vorticity  2 cos(x) cos(y) exp(-2 nu T)", "RdBu_r", "w"),
        (axes[2], err, "Pointwise error  |w_num - w_an|", "viridis", "|error|"),
    ):
        vmin = -vmax if cmap == "RdBu_r" else None
        im = ax.imshow(
            field.numpy(), cmap=cmap, origin="lower",
            extent=[0.0, domain_length, 0.0, domain_length],
            vmin=vmin, vmax=vmax,
        )
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        fig.colorbar(im, ax=ax, shrink=0.85, label=label)
    fig.suptitle(
        "Pseudo-spectral method - Taylor-Green vortex decay benchmark "
        f"(N = {w_num.shape[0]}, nu = {tg['nu']:g}, T = {tg['t_end']:.3f})",
        fontsize=12,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    fig.savefig(outpath, dpi=150)
    plt.close(fig)
    print(f"Saved figure : {outpath}")


def plot_grid_convergence(
    tg_results: Dict,
    outpath: str,
) -> None:
    """Log-log grid-convergence of the mean absolute error with 95% CI bars."""
    ns = sorted(tg_results.keys())
    means = [tg_results[n]["mean_abs_err"] for n in ns]
    los = [tg_results[n]["ci_lo"] for n in ns]
    his = [tg_results[n]["ci_hi"] for n in ns]
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    ax.loglog(ns, means, "bo-", markersize=8, label="mean |error|")
    yerr_lo = [m - l for m, l in zip(means, los)]
    yerr_hi = [h - m for h, m in zip(his, means)]
    ax.errorbar(ns, means, yerr=[yerr_lo, yerr_hi], fmt="none",
                ecolor="tab:blue", capsize=4,
                label="95% CI (spatial block bootstrap)")
    if len(ns) >= 2:
        order = np.polyfit(np.log(ns), np.log(means), 1)[0]
        ax.set_title(f"Grid convergence - spectral accuracy (empirical order {order:.2f})")
    else:
        ax.set_title("Grid convergence - spectral accuracy")
    ax.set_xlabel("Grid resolution  N")
    ax.set_ylabel("Mean absolute error vs analytic Taylor-Green")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    plt.close(fig)
    print(f"Saved figure : {outpath}")


def plot_grid_convergence_grf(
    conv_results: Dict,
    outpath: str,
) -> None:
    """Log-log grid convergence of a GRF run vs the finest-grid reference."""
    ns = sorted(conv_results.keys())
    errs = [conv_results[n]["rel_l2"] for n in ns]
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    ax.loglog(ns, errs, "bo-", markersize=8, label="relative L2 error vs finest reference")
    title = "Grid convergence (GRF initial condition)"
    if len(ns) >= 3:
        coarse = ns[:-1]
        order = float(np.polyfit(np.log(coarse),
                                 np.log([conv_results[n]["rel_l2"] for n in coarse]), 1)[0])
        title += f" - empirical order {order:.2f}"
    ax.set_title(title)
    ax.set_xlabel("Grid resolution  N")
    ax.set_ylabel("Relative L2 error")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    plt.close(fig)
    print(f"Saved figure : {outpath}")


def plot_inviscid_conservation(
    history: Dict,
    outpath: str,
) -> None:
    """Normalized kinetic energy and enstrophy drift versus time."""
    t = np.asarray(history["t"])
    e = np.asarray(history["energy"])
    z = np.asarray(history["enstrophy"])
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.3))
    axes[0].plot(t, e / e[0], "b-o", markersize=3, label="E(t) / E(0)")
    axes[0].axhline(1.0, color="k", ls="--", lw=1, alpha=0.6)
    axes[0].set_title("Kinetic energy conservation (inviscid)")
    axes[0].set_xlabel("time  t")
    axes[0].set_ylabel("E(t) / E(0)")
    axes[1].plot(t, z / z[0], "r-s", markersize=3, label="Z(t) / Z(0)")
    axes[1].axhline(1.0, color="k", ls="--", lw=1, alpha=0.6)
    axes[1].set_title("Enstrophy conservation (inviscid)")
    axes[1].set_xlabel("time  t")
    axes[1].set_ylabel("Z(t) / Z(0)")
    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)
    max_e_drift = float(np.max(np.abs(e / e[0] - 1.0)))
    fig.suptitle(
        "Pseudo-spectral method - inviscid invariants "
        f"(max |E drift| = {max_e_drift:.3e})",
        fontsize=12,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    fig.savefig(outpath, dpi=150)
    plt.close(fig)
    print(f"Saved figure : {outpath}")

def plot_vorticity_evolution(
    snapshots: List[Tuple[float, torch.Tensor]],
    domain_length: float,
    outpath: str,
) -> None:
    """Vorticity snapshots at four selected times (English annotations)."""
    indices = [0, len(snapshots) // 3, 2 * len(snapshots) // 3, len(snapshots) - 1]
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 8.6))
    vmax = 1.0
    for i in indices:
        _, w = snapshots[i]
        vmax = max(vmax, float(w.abs().max().item()))
    for i, ax in zip(indices, axes.flat):
        t, w = snapshots[i]
        im = ax.imshow(
            w.numpy(), cmap="RdBu_r", origin="lower",
            extent=[0.0, domain_length, 0.0, domain_length],
            vmin=-vmax, vmax=vmax,
        )
        ax.set_title(f"Vorticity w(x, y)  at  t = {t:.3f}", fontsize=10)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        fig.colorbar(im, ax=ax, shrink=0.85, label="vorticity  w")
    fig.suptitle(
        "Pseudo-spectral method - GRF initial condition, viscous evolution (nu > 0)",
        fontsize=12,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    fig.savefig(outpath, dpi=150)
    plt.close(fig)
    print(f"Saved figure : {outpath}")


def plot_dealiasing_study(
    ds: Dict,
    outpath: str,
) -> None:
    """Vorticity spectra with and without the 3/2 rule, plus energy history."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    on, off = ds["dealias_on"], ds["dealias_off"]
    centers = on["centers"]
    valid = (centers > 0) & (on["spectrum"] > 0) & (off["spectrum"] > 0)
    axes[0].loglog(centers[valid], on["spectrum"][valid], "b-o", markersize=3,
                   label="with 3/2-rule dealiasing")
    axes[0].loglog(centers[valid], off["spectrum"][valid], "r--s", markersize=3,
                   label="without dealiasing")
    axes[0].set_xlabel("wavenumber  k")
    axes[0].set_ylabel("vorticity power spectrum  E_w(k)")
    axes[0].set_title("Effect of 3/2-rule dealiasing on the final spectrum")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, which="both", alpha=0.3)
    t_on = np.asarray(on["t_history"])
    e_on = np.asarray(on["energy_history"])
    t_off = np.asarray(off["t_history"])
    e_off = np.asarray(off["energy_history"])
    axes[1].plot(t_on, e_on / e_on[0], "b-o", markersize=3,
                 label="with 3/2-rule dealiasing")
    axes[1].plot(t_off, e_off / e_off[0], "r--s", markersize=3,
                 label="without dealiasing")
    axes[1].set_xlabel("time  t")
    axes[1].set_ylabel("E(t) / E(0)")
    axes[1].set_title("Kinetic energy drift (inviscid)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)
    fig.suptitle("Pseudo-spectral method - dealiasing study (GRF initial condition)",
                 fontsize=12)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    fig.savefig(outpath, dpi=150)
    plt.close(fig)
    print(f"Saved figure : {outpath}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid-size", type=int, default=64, help="grid points per axis N (GRF runs)")
    parser.add_argument("--domain-length", type=float, default=2.0 * np.pi, help="domain length L")
    parser.add_argument("--nu", type=float, default=0.01, help="kinematic viscosity for the viscous GRF run")
    parser.add_argument("--cfl", type=float, default=0.5, help="CFL number")
    parser.add_argument("--tg-grids", type=str, default="32,64,128",
                        help="resolutions for the Taylor-Green convergence study")
    parser.add_argument("--nu-tg", type=float, default=0.05, help="viscosity for the Taylor-Green benchmark")
    parser.add_argument("--t-tg", type=float, default=2.0, help="final time for the Taylor-Green benchmark")
    parser.add_argument("--t-inv", type=float, default=3.0, help="final time for the inviscid conservation run")
    parser.add_argument("--t-visc", type=float, default=3.0, help="final time for the viscous GRF run")
    parser.add_argument("--t-dealias", type=float, default=2.0, help="final time for the dealiasing study")
    parser.add_argument("--snapshot-step", type=int, default=10, help="record a snapshot every k steps")
    parser.add_argument("--alpha", type=float, default=2.5, help="GRF spectrum smoothness exponent")
    parser.add_argument("--tau", type=float, default=7.0, help="GRF spectrum scale parameter")
    parser.add_argument("--cutoff-fraction", type=float, default=0.75,
                        help="GRF circular cutoff fraction of the Nyquist wavenumber")
    parser.add_argument("--std-target", type=float, default=1.0, help="GRF target standard deviation")
    parser.add_argument(
        "--outdir",
        type=str,
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs"),
    )
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    t0 = time.time()
    grid_list = [int(g) for g in args.tg_grids.split(",") if g.strip()]

    print("=" * 76)
    print("Pseudo-spectral method - 2D incompressible Navier-Stokes")
    print("=" * 76)
    print(f"Device               : {DEVICE}")
    print(f"Global random seed   : {GLOBAL_SEED}")
    print(f"Grid size N (GRF)    : {args.grid_size}")
    print(f"Domain length L      : {args.domain_length:.4f}")
    print(f"Viscosity nu (GRF)   : {args.nu}")
    print(f"CFL number           : {args.cfl}")
    print(f"Taylor-Green grids   : {grid_list} (nu = {args.nu_tg}, T = {args.t_tg})")
    print(f"Final times          : inviscid {args.t_inv}, viscous {args.t_visc}, "
          f"dealiasing {args.t_dealias}")

    # ------------------------------------------------------------------ #
    # Step 1 (rule, highest priority): initialize the Gaussian Random Field.
    # ------------------------------------------------------------------ #
    seed_stream = SeedStream(GLOBAL_SEED)
    w0 = sample_grf(
        grid_size=args.grid_size, domain_length=args.domain_length,
        alpha=args.alpha, tau=args.tau, cutoff_fraction=args.cutoff_fraction,
        std_target=args.std_target, seed=seed_stream.next(), device=DEVICE,
    )
    print(f"GRF initial vorticity : std = {w0.std().item():.4f}, "
          f"min = {w0.min().item():.3f}, max = {w0.max().item():.3f}")

    # ------------------------------------------------------------------ #
    # Study 1: Taylor-Green analytic benchmark + grid convergence.
    # ------------------------------------------------------------------ #
    tg_results = run_taylor_green_validation(
        grid_list, args.domain_length, args.nu_tg, args.cfl, args.t_tg,
        dealias=True, device=DEVICE,
    )
    for N in tg_results:
        tg_results[N]["nu"] = args.nu_tg

    # Spectral grid-convergence on a smooth GRF initial condition.
    conv_results = run_grid_convergence_study(
        grid_list, args.domain_length, nu=args.nu, cfl=args.cfl,
        t_final=args.t_tg, cutoff_fraction=0.2, seed=GLOBAL_SEED, device=DEVICE,
    )

    # ------------------------------------------------------------------ #
    # Study 2: inviscid invariants (GRF initial condition, nu = 0).
    # ------------------------------------------------------------------ #
    solver_inv = PseudoSpectralNavierStokes2D(
        grid_size=args.grid_size, domain_length=args.domain_length, nu=0.0,
        cfl=args.cfl, dealias=True, device=DEVICE,
    )
    hist_inv, snap_inv, _ = run_inviscid_evolution(
        solver_inv, w0, args.t_inv, snapshot_every_steps=args.snapshot_step,
    )

    # ------------------------------------------------------------------ #
    # Study 3: viscous evolution snapshots (GRF, nu > 0).
    # ------------------------------------------------------------------ #
    solver_visc = PseudoSpectralNavierStokes2D(
        grid_size=args.grid_size, domain_length=args.domain_length, nu=args.nu,
        cfl=args.cfl, dealias=True, device=DEVICE,
    )
    hist_visc, snap_visc, _ = run_inviscid_evolution(
        solver_visc, w0, args.t_visc, snapshot_every_steps=args.snapshot_step,
    )

    # ------------------------------------------------------------------ #
    # Study 4: dealiasing comparison (GRF, inviscid).
    # ------------------------------------------------------------------ #
    ds = run_dealiasing_study(
        args.grid_size, args.domain_length, 0.0, args.cfl, args.t_dealias,
        w0, device=DEVICE,
    )

    elapsed = round(time.time() - t0, 3)
    print(f"All simulations finished in {elapsed} s")

    # ------------------------------------------------------------------ #
    # Figures (all annotations in English).
    # ------------------------------------------------------------------ #
    outdir = args.outdir
    plot_grid = max(tg_results.keys())
    plot_taylor_green(
        tg_results[plot_grid], args.domain_length,
        os.path.join(outdir, "fig_pseudo_spectral_method_taylor_green_validation.png"),
    )
    plot_grid_convergence(
        tg_results,
        os.path.join(outdir, "fig_pseudo_spectral_method_grid_convergence.png"),
    )
    plot_grid_convergence_grf(
        conv_results,
        os.path.join(outdir, "fig_pseudo_spectral_method_grid_convergence_grf.png"),
    )
    plot_inviscid_conservation(
        hist_inv,
        os.path.join(outdir, "fig_pseudo_spectral_method_inviscid_conservation.png"),
    )
    plot_vorticity_evolution(
        snap_visc, args.domain_length,
        os.path.join(outdir, "fig_pseudo_spectral_method_vorticity_evolution.png"),
    )
    plot_dealiasing_study(
        ds,
        os.path.join(outdir, "fig_pseudo_spectral_method_dealiasing_study.png"),
    )

    # ------------------------------------------------------------------ #
    # Data, statistics and report files.
    # ------------------------------------------------------------------ #
    ns_sorted = sorted(tg_results.keys())
    tg_scalars = {
        str(N): {k: (v if not hasattr(v, "item") else v.item())
                 for k, v in tg_results[N].items() if k not in ("w_num", "w_an", "err")}
        for N in ns_sorted
    }
    conv_order = None
    if len(ns_sorted) >= 2:
        conv_order = float(np.polyfit(
            np.log(ns_sorted),
            np.log([tg_results[n]["mean_abs_err"] for n in ns_sorted]), 1)[0])
    conv_coarse = [n for n in ns_sorted if n < max(ns_sorted)]
    conv_order_grf = None
    if len(conv_coarse) >= 2:
        conv_order_grf = float(np.polyfit(
            np.log(conv_coarse),
            np.log([conv_results[n]["rel_l2"] for n in conv_coarse]), 1)[0])

    inv_e = np.asarray(hist_inv["energy"])
    inv_z = np.asarray(hist_inv["enstrophy"])
    ds_e_on = np.asarray(ds["dealias_on"]["energy_history"])
    ds_e_off = np.asarray(ds["dealias_off"]["energy_history"])

    stats = {
        "global_seed": GLOBAL_SEED,
        "device": str(DEVICE),
        "parameters": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                       for k, v in vars(args).items()},
        "taylor_green": tg_scalars,
        "grid_convergence_order": conv_order,
        "grid_convergence_grf": {str(N): float(conv_results[N]["rel_l2"]) for N in ns_sorted},
        "grid_convergence_order_grf": conv_order_grf,
        "inviscid": {
            "n_steps": hist_inv["n_steps"],
            "t_end": float(hist_inv["t"][-1]),
            "max_energy_drift": float(np.max(np.abs(inv_e / inv_e[0] - 1.0))),
            "max_enstrophy_drift": float(np.max(np.abs(inv_z / inv_z[0] - 1.0))),
        },
        "dealiasing": {
            "t_end_on": float(ds["dealias_on"]["t_end"]),
            "t_end_off": float(ds["dealias_off"]["t_end"]),
            "max_energy_drift_on": float(np.max(np.abs(ds_e_on / ds_e_on[0] - 1.0))),
            "max_energy_drift_off": float(np.max(np.abs(ds_e_off / ds_e_off[0] - 1.0))),
        },
        "elapsed_seconds": elapsed,
    }

    stats_path = os.path.join(outdir, "stats_pseudo_spectral_method.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"Saved stats  : {stats_path}")

    data_path = os.path.join(outdir, "data_pseudo_spectral_method_results.pt")
    torch.save(
        {
            "w0_grf": w0.cpu(),
            "taylor_green": {str(N): tg_results[N] for N in ns_sorted},
            "grid_convergence_grf": {str(N): float(conv_results[N]["rel_l2"]) for N in ns_sorted},
            "inviscid_history": hist_inv,
            "inviscid_snapshots": snap_inv,
            "viscous_history": hist_visc,
            "viscous_snapshots": snap_visc,
            "dealiasing": ds,
            "parameters": vars(args),
        },
        data_path,
    )
    print(f"Saved data   : {data_path}")

    report_path = os.path.join(outdir, "report_pseudo_spectral_method.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("=" * 78 + "\n")
        f.write("Pseudo-spectral method - 2D incompressible Navier-Stokes report\n")
        f.write("=" * 78 + "\n")
        f.write(f"Device                  : {DEVICE}\n")
        f.write(f"Global random seed      : {GLOBAL_SEED}\n")
        f.write(f"Grid size N (GRF runs)  : {args.grid_size}\n")
        f.write(f"Domain length L         : {args.domain_length:.4f}\n")
        f.write(f"CFL number              : {args.cfl}\n")
        f.write(f"Taylor-Green grids      : {grid_list} (nu = {args.nu_tg}, T = {args.t_tg})\n")
        f.write(f"Viscosity (GRF run)     : {args.nu}\n")
        f.write("\n")
        f.write("1. Taylor-Green vortex decay vs analytic w(t) = 2 cos(x) cos(y) exp(-2 nu t)\n")
        f.write("-" * 78 + "\n")
        f.write(f"{'N':>6} {'steps':>7} {'dt':>10} {'max err':>12} {'rel L2':>12} "
                f"{'mean |err|':>12} {'95% CI [lo, hi]':>24}\n")
        for N in ns_sorted:
            r = tg_results[N]
            f.write(f"{N:>6} {r['n_steps']:>7} {r['dt_final']:>10.5f} {r['max_err']:>12.3e} "
                    f"{r['rel_l2']:>12.3e} {r['mean_abs_err']:>12.3e} "
                    f"[{r['ci_lo']:.3e}, {r['ci_hi']:.3e}]\n")
        if conv_order is not None:
            f.write(f"\nEmpirical convergence order (mean |error| vs N): {conv_order:.2f}\n")
        f.write("\n")
        f.write("1b. Spectral grid convergence on a smooth GRF initial condition\n")
        f.write("    (relative L2 error vs the finest-grid reference, nu = "
                f"{args.nu:g}, T = {args.t_tg:g})\n")
        f.write("-" * 78 + "\n")
        for N in ns_sorted:
            f.write(f"  N = {N:>4}:  rel_l2 = {conv_results[N]['rel_l2']:.3e}\n")
        if conv_order_grf is not None:
            f.write(f"\nEmpirical spectral convergence order (GRF): {conv_order_grf:.2f}\n")
        f.write("\n")
        f.write("2. Inviscid invariants (GRF initial condition, nu = 0)\n")
        f.write("-" * 78 + "\n")
        f.write(f"Number of steps          : {hist_inv['n_steps']}\n")
        f.write(f"Final time               : {hist_inv['t'][-1]:.3f}\n")
        f.write(f"Max |E(t)/E(0) - 1|      : {stats['inviscid']['max_energy_drift']:.3e}\n")
        f.write(f"Max |Z(t)/Z(0) - 1|      : {stats['inviscid']['max_enstrophy_drift']:.3e}\n")
        f.write("\n")
        f.write("3. Dealiasing study (3/2 rule, GRF, inviscid)\n")
        f.write("-" * 78 + "\n")
        f.write(f"Max |E drift| with dealias    : {stats['dealiasing']['max_energy_drift_on']:.3e}\n")
        f.write(f"Max |E drift| without dealias : {stats['dealiasing']['max_energy_drift_off']:.3e}\n")
        f.write("\n")
        f.write(f"Elapsed time                : {elapsed} s\n")
        f.write("=" * 78 + "\n")
    print(f"Saved report : {report_path}")

    print("-" * 78)
    print("Taylor-Green mean |err|  : " + "  ".join(
        f"N={N}: {tg_results[N]['mean_abs_err']:.3e}" for N in ns_sorted))
    print("GRF convergence rel_l2   : " + "  ".join(
        f"N={N}: {conv_results[N]['rel_l2']:.3e}" for N in ns_sorted))
    print(f"GRF convergence order    : {conv_order_grf:.2f}")
    print(f"Convergence order (TG)   : {conv_order:.2f}")
    print(f"Max |E drift| (inviscid) : {stats['inviscid']['max_energy_drift']:.3e}")
    print(f"Max |Z drift| (inviscid) : {stats['inviscid']['max_enstrophy_drift']:.3e}")
    print(f"Max |E drift| w/  dealias: {stats['dealiasing']['max_energy_drift_on']:.3e}")
    print(f"Max |E drift| w/o dealias: {stats['dealiasing']['max_energy_drift_off']:.3e}")
    print(f"Total elapsed time       : {elapsed} s")


if __name__ == "__main__":
    main()








