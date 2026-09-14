"""
Navier Stokes Gaussian Random Fields - initial Gaussian Random Field generator.

Entry script that FIRST initializes isotropic Gaussian Random Fields (GRF) in
the Fourier domain and then produces, from those fields:

    * GRF sample fields phi(x, y) (the scalar initial condition for the
      2D incompressible Navier-Stokes vorticity equation);
    * a divergence-free velocity field from the streamfunction psi ~ GRF,
      u = curl^perp(psi) = (dpsi/dy, -dpsi/dx), computed with spectral
      derivatives;
    * power-spectrum diagnostics with 95% confidence intervals, including a
      spatial block bootstrap for spatially correlated 2D fields;
    * figures and data files (every file name and figure annotation is in
      English, per the project rules).

Sampling recipe (project rule, highest priority):
    1. Gaussian Random Field initialization always comes FIRST.
    2. Sample in the Fourier domain: FFT of standard-normal white noise,
       multiply by the isotropic energy spectrum
       S(k) = (k^2 + tau^2)^(-alpha) with k = sqrt(kx^2 + ky^2),
       then IFFT back to physical space and take the real part.
    3. Normalized wavenumbers k = 2*pi*f, explicit k = 0 (DC) mode handling,
       isotropic circular truncation kx^2 + ky^2 <= K^2.
    4. Global random seed is fixed in this entry script; the SeedStream class
       guarantees a random state is never reused (reproducible splits).
    5. All sampling is vectorized / batched with PyTorch native operators;
       no Python-level for loops inside the core sampling.

Usage:
    python navier_stokes_gaussian_random_fields.py
    python navier_stokes_gaussian_random_fields.py --grid-size 128 --batch-size 8
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Tuple

import matplotlib

matplotlib.use("Agg")  # headless backend; figures are saved to disk

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import stats as scipy_stats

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


class GaussianRandomField:
    """
    Isotropic Gaussian Random Field sampled in the Fourier domain.

    Parameters
    ----------
    grid_size : int
        Number of grid points along each spatial axis (N).
    domain_length : float
        Physical domain length L (default 2*pi).
    alpha : float
        Smoothness exponent of the spectrum S(k) = (k^2 + tau^2)^(-alpha).
    tau : float
        Scale parameter of the energy spectrum.
    cutoff_fraction : float
        Fraction of the Nyquist wavenumber for the isotropic circular
        truncation, K = cutoff_fraction * pi * N / L.
    std_target : float
        The spectrum is scaled analytically so that E[std(field)] equals this
        target value (default 1.0).
    device : torch.device
        Device used for all tensor operations.
    """

    def __init__(
        self,
        grid_size: int = 128,
        domain_length: float = 2.0 * np.pi,
        alpha: float = 2.5,
        tau: float = 7.0,
        cutoff_fraction: float = 0.75,
        std_target: float = 1.0,
        device: torch.device = DEVICE,
    ) -> None:
        self.n = grid_size
        self.L = domain_length
        self.alpha = alpha
        self.tau = tau
        self.device = device

        # Normalized wavenumbers k = 2*pi*f (f in cycles per unit length).
        freqs = torch.fft.fftfreq(self.n, d=self.L / self.n, device=self.device)
        k1 = 2.0 * np.pi * freqs
        self.ky, self.kx = torch.meshgrid(k1, k1, indexing="ij")
        self.k_squared = self.kx ** 2 + self.ky ** 2
        self.k_radius = torch.sqrt(self.k_squared)

        # Isotropic circular truncation kx^2 + ky^2 <= K^2.
        self.nyquist = np.pi * self.n / self.L
        self.K = cutoff_fraction * self.nyquist
        self._mask = self.k_squared <= self.K ** 2

        # Isotropic energy spectrum; the k = 0 (DC) mode is included and takes
        # the finite value tau^(-2*alpha) so no DC drift is introduced.
        spectrum = (self.k_squared + self.tau ** 2) ** (-self.alpha)

        # Analytic amplitude scaling so that E[field variance] == std_target^2.
        self.variance_raw = float((spectrum * self._mask).sum().item()) / float(self.n ** 2)
        self.scale = std_target / float(np.sqrt(self.variance_raw))
        self._amp = torch.sqrt(spectrum) * self._mask * self.scale

        # Radial bins used for power-spectrum estimation (no Python loops).
        self.n_bins = self.n // 2
        self._bin_edges = np.linspace(0.0, float(self.k_radius.max().item()), self.n_bins + 1)
        self._bin_centers = 0.5 * (self._bin_edges[:-1] + self._bin_edges[1:])
        edges_t = torch.tensor(self._bin_edges, dtype=torch.float64, device=self.device)
        self._bin_idx = (
            torch.bucketize(self.k_radius.reshape(-1).to(torch.float64), edges_t)
            .clamp(1, self.n_bins)
            - 1
        )

    def sample(self, batch_size: int, seed: int) -> torch.Tensor:
        """Draw `batch_size` independent GRF fields, shape (B, N, N)."""
        generator = torch.Generator(device=self.device).manual_seed(seed)
        noise = torch.randn(batch_size, self.n, self.n, device=self.device, generator=generator)
        noise_hat = torch.fft.fft2(noise)               # step 2: FFT of white noise
        field_hat = noise_hat * self._amp               # step 3: spectrum + truncation
        field = torch.fft.ifft2(field_hat).real         # step 4: IFFT -> real part
        return field

    def sample_streamfunction_velocity(
        self, batch_size: int, seed: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        psi ~ GRF and u = curl^perp(psi) = (dpsi/dy, -dpsi/dx).

        The spectral curl guarantees a divergence-free velocity field up to
        machine precision: div u = d(ux)/dx + d(uy)/dy = 0 by construction.
        """
        psi = self.sample(batch_size, seed)
        psi_hat = torch.fft.fft2(psi)
        kx = self.kx.to(psi_hat.dtype)
        ky = self.ky.to(psi_hat.dtype)
        ux = torch.fft.ifft2(1j * ky * psi_hat).real
        uy = torch.fft.ifft2(-1j * kx * psi_hat).real
        return psi, ux, uy

    def theoretical_spectrum(self) -> Tuple[np.ndarray, np.ndarray]:
        """Analytic radially-averaged spectrum (scaled), evaluated on the bins."""
        centers = self._bin_centers
        theory = (centers ** 2 + self.tau ** 2) ** (-self.alpha) * (self.scale ** 2)
        theory[centers > self.K] = np.nan
        return centers, theory


def radial_power_spectrum(grf: GaussianRandomField, fields: torch.Tensor):
    """Per-field radially averaged power spectrum, shape (B, n_bins)."""
    B, n, _ = fields.shape
    f_hat = torch.fft.fft2(fields)
    power = (f_hat.abs() ** 2) / (n ** 2)              # per-mode power, E[.]=S(k)
    flat = power.reshape(B, -1).to(torch.float64)
    counts = torch.bincount(grf._bin_idx, minlength=grf.n_bins).to(torch.float64)
    binned = torch.zeros(B, grf.n_bins, dtype=torch.float64, device=grf.device)
    # index_add_ along dim=1 requires a 1-D index vector (shared bin mapping
    # for every row of the batch); duplicate bins accumulate correctly.
    binned.index_add_(1, grf._bin_idx, flat)
    E = binned / counts
    return grf._bin_centers, E


def t_interval_ci(E: torch.Tensor, alpha_ci: float = 0.05):
    """Batch-mean spectrum with a 95% t-interval (finite-sample correction)."""
    B = E.shape[0]
    mean = E.mean(dim=0)
    se = E.std(dim=0, unbiased=True) / float(np.sqrt(B))
    t_crit = scipy_stats.t.ppf(1.0 - alpha_ci / 2.0, df=B - 1)
    lo = mean - t_crit * se
    hi = mean + t_crit * se
    return mean, lo, hi


def spatial_block_bootstrap_spectrum(
    grf: GaussianRandomField,
    fields: torch.Tensor,
    n_boot: int = 200,
    block_size: int = 16,
    seed: int = 0,
):
    """
    95% CI via spatial block bootstrap (for spatially autocorrelated 2D fields).

    All (block_size x block_size) blocks are pooled across the batch, resampled
    with replacement and reassembled into pseudo-fields; the radial spectrum of
    every pseudo-field forms the bootstrap distribution (fully vectorized).
    """
    B, n, _ = fields.shape
    nb = n // block_size
    blocks = (
        fields.reshape(B, nb, block_size, nb, block_size)
        .permute(0, 1, 3, 2, 4)
        .reshape(B * nb * nb, block_size, block_size)
    )
    generator = torch.Generator(device=fields.device).manual_seed(seed)
    draw = torch.randint(0, blocks.shape[0], (n_boot, nb * nb), generator=generator)
    pseudo = (
        blocks[draw]
        .reshape(n_boot, nb, nb, block_size, block_size)
        .permute(0, 1, 3, 2, 4)
        .reshape(n_boot, n, n)
    )
    centers, E = radial_power_spectrum(grf, pseudo)
    lo = E.quantile(dim=0, q=0.025)
    hi = E.quantile(dim=0, q=0.975)
    return centers, lo, hi


def max_divergence(grf: GaussianRandomField, ux: torch.Tensor, uy: torch.Tensor) -> torch.Tensor:
    """Maximum absolute |div u| per sample using spectral derivatives."""
    kx = grf.kx.to(ux.dtype)
    ky = grf.ky.to(ux.dtype)
    div_hat = (1j * kx)[None] * torch.fft.fft2(ux) + (1j * ky)[None] * torch.fft.fft2(uy)
    div = torch.fft.ifft2(div_hat).real
    return div.abs().amax(dim=(1, 2))


def spectral_laplacian(grf: GaussianRandomField, field: torch.Tensor) -> torch.Tensor:
    """Laplacian computed with spectral derivatives (vectorized)."""
    f_hat = torch.fft.fft2(field)
    lap_hat = -grf.k_squared.to(field.dtype) * f_hat
    return torch.fft.ifft2(lap_hat).real


def plot_samples(
    grf: GaussianRandomField,
    fields: torch.Tensor,
    outpath: str,
    title: str,
) -> None:
    """Figure of GRF sample fields with English annotations."""
    B, n, _ = fields.shape
    ncols = 3 if B >= 3 else B
    nrows = int(np.ceil(B / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.6 * nrows), squeeze=False)
    vmax = float(fields.abs().max().item())
    for i in range(B):
        ax = axes.flat[i]
        im = ax.imshow(
            fields[i].cpu().numpy(),
            cmap="RdBu_r",
            vmin=-vmax,
            vmax=vmax,
            origin="lower",
            extent=[0.0, grf.L, 0.0, grf.L],
        )
        ax.set_title(f"GRF sample {i + 1}", fontsize=10)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        fig.colorbar(im, ax=ax, shrink=0.85, label="field  phi(x, y)")
    for j in range(B, nrows * ncols):
        axes.flat[j].axis("off")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    fig.savefig(outpath, dpi=150)
    plt.close(fig)
    print(f"Saved figure : {outpath}")


def plot_spectrum(
    centers: np.ndarray,
    E: np.ndarray,
    theory: np.ndarray,
    ci_lo: np.ndarray,
    ci_hi: np.ndarray,
    boot_lo: np.ndarray,
    boot_hi: np.ndarray,
    outpath: str,
    title: str,
) -> None:
    """Log-log power spectrum figure with theoretical curve and 95% CI bands."""
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.loglog(
        centers,
        theory,
        "k-",
        linewidth=2.0,
        label="theoretical  S(k) = (k^2 + tau^2)^(-alpha)",
    )
    mean = E.mean(axis=0)
    ax.loglog(centers, mean, "b-o", markersize=3, linewidth=1.2, label="empirical mean E(k)")
    ax.fill_between(centers, ci_lo, ci_hi, color="tab:blue", alpha=0.25, label="95% CI (t-interval)")
    ax.fill_between(centers, boot_lo, boot_hi, color="tab:orange", alpha=0.35, label="95% CI (spatial block bootstrap)")
    ax.set_xlabel("wavenumber  k")
    ax.set_ylabel("power spectrum  E(k)")
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    plt.close(fig)
    print(f"Saved figure : {outpath}")


def plot_streamfunction_velocity(
    grf: GaussianRandomField,
    psi: torch.Tensor,
    ux: torch.Tensor,
    uy: torch.Tensor,
    div_max: torch.Tensor,
    outpath: str,
    title: str,
) -> None:
    """Streamfunction, divergence-free velocity and vorticity figure."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))

    # Left panel: streamfunction psi ~ GRF.
    ax = axes[0]
    p = psi[0].cpu().numpy()
    im = ax.imshow(p, cmap="viridis", origin="lower", extent=[0.0, grf.L, 0.0, grf.L])
    ax.contour(p, levels=12, colors="k", linewidths=0.4)
    ax.set_title("streamfunction  psi ~ GRF")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.colorbar(im, ax=ax, shrink=0.9, label="psi(x, y)")

    # Right panel: velocity arrows over the vorticity omega = laplacian(psi).
    ax = axes[1]
    vort = spectral_laplacian(grf, psi[0:1])[0].cpu().numpy()
    vmax = float(np.abs(vort).max())
    im = ax.imshow(
        vort,
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
        origin="lower",
        extent=[0.0, grf.L, 0.0, grf.L],
    )
    stride = max(1, grf.n // 16)
    x = np.linspace(0.0, grf.L, grf.n)
    y = np.linspace(0.0, grf.L, grf.n)
    xx, yy = np.meshgrid(x, y, indexing="ij")
    ax.quiver(
        xx[::stride, ::stride],
        yy[::stride, ::stride],
        ux[0, ::stride, ::stride].cpu().numpy(),
        uy[0, ::stride, ::stride].cpu().numpy(),
        color="white",
        alpha=0.9,
        width=0.003,
    )
    ax.set_title("velocity  u = curl^perp(psi)  over  vorticity  omega = lap(psi)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.colorbar(im, ax=ax, shrink=0.9, label="vorticity  omega(x, y)")

    fig.suptitle(f"{title}  |  max |div u| = {float(div_max.max().item()):.3e}", fontsize=11)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    fig.savefig(outpath, dpi=150)
    plt.close(fig)
    print(f"Saved figure : {outpath}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid-size", type=int, default=128, help="grid points per axis N")
    parser.add_argument("--domain-length", type=float, default=2.0 * np.pi, help="domain length L")
    parser.add_argument("--batch-size", type=int, default=4, help="number of GRF fields")
    parser.add_argument("--alpha", type=float, default=2.5, help="spectrum smoothness exponent")
    parser.add_argument("--tau", type=float, default=7.0, help="spectrum scale parameter")
    parser.add_argument("--cutoff-fraction", type=float, default=0.75, help="circular truncation fraction of Nyquist")
    parser.add_argument("--std-target", type=float, default=1.0, help="target field standard deviation")
    parser.add_argument("--n-bootstrap", type=int, default=200, help="spatial block bootstrap replicates")
    parser.add_argument("--block-size", type=int, default=16, help="spatial block size for bootstrap")
    parser.add_argument(
        "--outdir",
        type=str,
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs"),
    )
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    t0 = time.time()

    print("=" * 76)
    print("Navier Stokes Gaussian Random Fields - GRF generation")
    print("=" * 76)
    print(f"Device               : {DEVICE}")
    print(f"Global random seed   : {GLOBAL_SEED}")
    print(f"Grid size N          : {args.grid_size}")
    print(f"Domain length L      : {args.domain_length:.4f}")
    print(f"alpha (smoothness)   : {args.alpha}")
    print(f"tau (scale)          : {args.tau}")
    print(f"Circular cutoff K    : {args.cutoff_fraction * np.pi * args.grid_size / args.domain_length:.4f}")
    print(f"Target std           : {args.std_target}")

    # ------------------------------------------------------------------ #
    # Step 1 (rule, highest priority): initialize the Gaussian Random Field
    # in the Fourier domain BEFORE any field is generated.
    # ------------------------------------------------------------------ #
    grf = GaussianRandomField(
        grid_size=args.grid_size,
        domain_length=args.domain_length,
        alpha=args.alpha,
        tau=args.tau,
        cutoff_fraction=args.cutoff_fraction,
        std_target=args.std_target,
        device=DEVICE,
    )
    print(f"Raw std (unscaled)   : {np.sqrt(grf.variance_raw):.6e}  (analytic scale = {grf.scale:.4e})")

    # Each sampling call consumes a fresh seed from the stream (never reused).
    seed_stream = SeedStream(GLOBAL_SEED)

    # GRF scalar fields (initial vorticity-type condition).
    fields = grf.sample(args.batch_size, seed_stream.next())

    # Divergence-free velocity from streamfunction psi ~ GRF.
    psi, ux, uy = grf.sample_streamfunction_velocity(args.batch_size, seed_stream.next())

    # Divergence check (spectral), expected at machine precision.
    div_max = max_divergence(grf, ux, uy)

    # Power-spectrum diagnostics with 95% confidence intervals.
    centers, E = radial_power_spectrum(grf, fields)
    mean_spec, ci_lo, ci_hi = t_interval_ci(E)
    _, theory = grf.theoretical_spectrum()
    _, boot_lo, boot_hi = spatial_block_bootstrap_spectrum(
        grf, fields, n_boot=args.n_bootstrap, block_size=args.block_size, seed=GLOBAL_SEED + 10_000
    )

    # Restrict statistics / plotting to k <= K (beyond the cutoff E == 0).
    sel = (centers <= grf.K) & (centers >= centers[1])
    sel_t = torch.from_numpy(sel)
    centers_s = centers[sel]
    E_s = E[:, sel_t]
    theory_s = theory[sel]
    ci_lo_s, ci_hi_s = ci_lo[sel_t], ci_hi[sel_t]
    boot_lo_s, boot_hi_s = boot_lo[sel_t], boot_hi[sel_t]
    mean_spec_s = mean_spec[sel_t]

    # ------------------------------------------------------------------ #
    # Save data (English file names, PyTorch tensors + parameters).
    # ------------------------------------------------------------------ #
    data_path = os.path.join(args.outdir, "data_navier_stokes_gaussian_random_fields_samples.pt")
    torch.save(
        {
            "fields": fields.cpu(),
            "streamfunction": psi.cpu(),
            "velocity_u": ux.cpu(),
            "velocity_v": uy.cpu(),
            "max_divergence": div_max.cpu(),
            "spectrum_bin_centers": centers,
            "spectrum_per_field": E.cpu(),
            "parameters": vars(args),
        },
        data_path,
    )
    print(f"Saved data   : {data_path}")

    # ------------------------------------------------------------------ #
    # Figures (all annotations in English).
    # ------------------------------------------------------------------ #
    plot_samples(
        grf,
        fields,
        os.path.join(args.outdir, "fig_navier_stokes_gaussian_random_fields_samples.png"),
        f"Gaussian Random Field samples  |  alpha = {args.alpha}, tau = {args.tau}, K = {grf.K:.2f}",
    )
    plot_spectrum(
        centers_s,
        E_s.numpy(),
        theory_s,
        ci_lo_s.numpy(),
        ci_hi_s.numpy(),
        boot_lo_s.numpy(),
        boot_hi_s.numpy(),
        os.path.join(args.outdir, "fig_navier_stokes_gaussian_random_fields_spectrum.png"),
        "Power spectrum of the Gaussian Random Field (95% confidence intervals)",
    )
    plot_streamfunction_velocity(
        grf,
        psi,
        ux,
        uy,
        div_max,
        os.path.join(args.outdir, "fig_navier_stokes_gaussian_random_fields_streamfunction_velocity.png"),
        "Divergence-free velocity from streamfunction psi ~ GRF",
    )

    # ------------------------------------------------------------------ #
    # Summary statistics and report files.
    # ------------------------------------------------------------------ #
    stats = {
        "global_seed": GLOBAL_SEED,
        "device": str(DEVICE),
        "parameters": {
            k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in vars(args).items()
        },
        "fields": {
            "shape": list(fields.shape),
            "mean": float(fields.mean().item()),
            "std": float(fields.std().item()),
            "min": float(fields.min().item()),
            "max": float(fields.max().item()),
        },
        "velocity": {
            "max_abs_ux": float(ux.abs().max().item()),
            "max_abs_uy": float(uy.abs().max().item()),
            "max_divergence_per_sample": div_max.cpu().tolist(),
        },
        "spectrum": {
            "k_min": float(centers_s.min()),
            "k_max": float(centers_s.max()),
            "mean_spectrum_first_bin": float(mean_spec_s[0].item()),
            "mean_spectrum_last_bin": float(mean_spec_s[-1].item()),
        },
        "elapsed_seconds": round(time.time() - t0, 3),
    }

    stats_path = os.path.join(args.outdir, "stats_navier_stokes_gaussian_random_fields.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"Saved stats  : {stats_path}")

    report_path = os.path.join(args.outdir, "report_navier_stokes_gaussian_random_fields.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("=" * 76 + "\n")
        f.write("Navier Stokes Gaussian Random Fields - GRF generation report\n")
        f.write("=" * 76 + "\n")
        f.write(f"Device                  : {DEVICE}\n")
        f.write(f"Global random seed      : {GLOBAL_SEED}\n")
        f.write(f"Grid size N             : {args.grid_size}\n")
        f.write(f"Domain length L         : {args.domain_length:.4f}\n")
        f.write(f"alpha (smoothness)      : {args.alpha}\n")
        f.write(f"tau (scale)             : {args.tau}\n")
        f.write(f"Circular cutoff K       : {grf.K:.4f}\n")
        f.write(f"Target std              : {args.std_target}\n")
        f.write(f"Batch size              : {args.batch_size}\n")
        f.write("\n")
        f.write(f"Field shape             : {tuple(fields.shape)}\n")
        f.write(f"Field mean / std        : {stats['fields']['mean']:.6e} / {stats['fields']['std']:.6e}\n")
        f.write(f"Field min / max         : {stats['fields']['min']:.6e} / {stats['fields']['max']:.6e}\n")
        f.write("\n")
        f.write(f"Max |div u| per sample  : {[f'{v:.3e}' for v in div_max.cpu().tolist()]}\n")
        f.write("  (spectral curl of the streamfunction -> divergence-free up to machine precision)\n")
        f.write("\n")
        f.write(
            f"95% CI (t-interval)      , k = {centers_s[0]:.3f} : "
            f"[{ci_lo_s[0].item():.6e}, {ci_hi_s[0].item():.6e}]\n"
        )
        f.write(
            f"95% CI (t-interval)      , k = {centers_s[-1]:.3f} : "
            f"[{ci_lo_s[-1].item():.6e}, {ci_hi_s[-1].item():.6e}]\n"
        )
        f.write(
            f"95% CI (block bootstrap) , k = {centers_s[0]:.3f} : "
            f"[{boot_lo_s[0].item():.6e}, {boot_hi_s[0].item():.6e}]\n"
        )
        f.write(
            f"95% CI (block bootstrap) , k = {centers_s[-1]:.3f} : "
            f"[{boot_lo_s[-1].item():.6e}, {boot_hi_s[-1].item():.6e}]\n"
        )
        f.write(f"Elapsed time            : {stats['elapsed_seconds']} s\n")
        f.write("=" * 76 + "\n")
    print(f"Saved report : {report_path}")

    print("-" * 76)
    print(f"Field  mean = {stats['fields']['mean']:.6e}   std = {stats['fields']['std']:.6e}")
    print(f"        min = {stats['fields']['min']:.6e}   max = {stats['fields']['max']:.6e}")
    print(f"Max |div u| per sample = {[f'{v:.3e}' for v in div_max.cpu().tolist()]}")
    print(f"Mean spectrum at k = {centers_s[0]:.3f} : {mean_spec_s[0].item():.6e}")
    print(f"Mean spectrum at k = {centers_s[-1]:.3f} : {mean_spec_s[-1].item():.6e}")
    print(f"Total elapsed time : {stats['elapsed_seconds']} s")


if __name__ == "__main__":
    main()





