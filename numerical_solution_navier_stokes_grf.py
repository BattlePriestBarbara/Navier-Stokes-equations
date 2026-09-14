"""
Numerical Solution of the Navier-Stokes equations from Gaussian Random Field data.

This example solves the 2D incompressible Navier-Stokes equations using the
dealiased Fourier pseudo-spectral method, with the initial vorticity field
loaded from the Gaussian Random Field (GRF) data produced by
`navier_stokes_gaussian_random_fields.py`.

Workflow (project rule: the Gaussian Random Field is initialized FIRST):
    1. Load GRF data (`.pt`) -> initial vorticity fields w0(x, y).
    2. Integrate the vorticity-streamfunction formulation
           d(w)/dt + (u . grad) w = nu * lap(w),   lap(psi) = -w,
           u = curl^perp(psi) = (dpsi/dy, -dpsi/dx),
       with the dealiased pseudo-spectral method (3/2 rule), RK4 time stepping
       and a CFL-adaptive time step.
    3. Post-process: vorticity snapshots, velocity fields, kinetic energy and
       enstrophy histories, power-spectrum evolution, and batch statistics over
       all GRF initial fields with 95% confidence intervals.

All code comments, file names, tables and figure annotations are in English,
and every artifact name contains the keyword "Numerical Solution".

Usage:
    python numerical_solution_navier_stokes_grf.py
    python numerical_solution_navier_stokes_grf.py --nu 0.001 --T 5.0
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
from scipy import stats as scipy_stats

# Reuse the validated pseudo-spectral solver (file name carries the
# "Pseudo-spectral method" keyword; imports keep the project conventions).
from pseudo_spectral_method_navier_stokes_solver import (
    DEVICE,
    GLOBAL_SEED,
    PseudoSpectralNavierStokes2D,
)

# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
def load_grf_data(data_path: str) -> Dict:
    """Load the GRF data file written by the NSGRF generator."""
    data = torch.load(data_path, map_location="cpu", weights_only=False)
    return {
        "fields": data["fields"],
        "parameters": data["parameters"],
    }


def run_numerical_solution(
    solver: PseudoSpectralNavierStokes2D,
    w0: torch.Tensor,
    t_final: float,
    snapshot_every_steps: int = 10,
    spectrum_every_steps: int = 10,
) -> Dict:
    """
    Integrate the Navier-Stokes equation from a GRF initial field.

    Returns the time history (energy, enstrophy), physical vorticity
    snapshots, the final field, and a few radial power spectra.
    """
    w_hat = torch.fft.fft2(w0)
    e0 = solver.energy(w_hat)
    z0 = solver.enstrophy(w_hat)
    history = {
        "t": [0.0],
        "energy": [e0],
        "enstrophy": [z0],
    }
    snapshots: List[Tuple[float, torch.Tensor]] = [(0.0, w0.cpu())]
    spectra: List[Tuple[float, np.ndarray, np.ndarray]] = []
    centers, spec0 = solver.vorticity_spectrum(w_hat)
    spectra.append((0.0, centers, spec0.cpu().numpy()))
    t = 0.0
    step = 0
    while t < t_final - 1e-12:
        dt = min(solver.dt_from_cfl(w_hat), t_final - t)
        w_hat = solver._rk4(w_hat, dt)
        t += dt
        step += 1
        if step % snapshot_every_steps == 0:
            history["t"].append(t)
            history["energy"].append(solver.energy(w_hat))
            history["enstrophy"].append(solver.enstrophy(w_hat))
            snapshots.append((t, solver.to_physical(w_hat).cpu()))
            centers, spec = solver.vorticity_spectrum(w_hat)
            spectra.append((t, centers, spec.cpu().numpy()))
    history["t"].append(t)
    history["energy"].append(solver.energy(w_hat))
    history["enstrophy"].append(solver.enstrophy(w_hat))
    history["n_steps"] = step
    history["dt"] = dt
    return {
        "history": history,
        "snapshots": snapshots,
        "spectra": spectra,
        "final_w_hat": w_hat.cpu(),
        "final_field": solver.to_physical(w_hat).cpu(),
    }


# --------------------------------------------------------------------------- #
# Plotting (all annotations in English)
# --------------------------------------------------------------------------- #
def _velocity_field(solver: PseudoSpectralNavierStokes2D, w0: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Physical velocity (u, v) from the streamfunction of w0."""
    psi_hat = solver.streamfunction(torch.fft.fft2(w0))
    u_hat, v_hat = solver.velocities(psi_hat)
    return torch.fft.ifft2(u_hat).real, torch.fft.ifft2(v_hat).real


def plot_initial_condition(
    solver: PseudoSpectralNavierStokes2D,
    w0: torch.Tensor,
    outpath: str,
) -> None:
    """GRF initial vorticity field with the induced velocity vectors."""
    u, v = _velocity_field(solver, w0)
    vmax = float(w0.abs().max().item())
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    im = ax.imshow(
        w0.numpy(), cmap="RdBu_r", origin="lower",
        extent=[0.0, solver.L, 0.0, solver.L],
        vmin=-vmax, vmax=vmax,
    )
    stride = max(1, solver.n // 16)
    x = np.linspace(0.0, solver.L, solver.n)
    y = np.linspace(0.0, solver.L, solver.n)
    xx, yy = np.meshgrid(x, y, indexing="ij")
    ax.quiver(
        xx[::stride, ::stride], yy[::stride, ::stride],
        u[::stride, ::stride].numpy(), v[::stride, ::stride].numpy(),
        color="white", alpha=0.9, width=0.003,
    )
    ax.set_title("Numerical Solution - GRF initial vorticity w0(x, y) with velocity u = curl^perp(psi)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.colorbar(im, ax=ax, shrink=0.9, label="vorticity  w0")
    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    plt.close(fig)
    print(f"Saved figure : {outpath}")


def plot_vorticity_evolution(
    snapshots: List[Tuple[float, torch.Tensor]],
    domain_length: float,
    outpath: str,
) -> None:
    """Four vorticity snapshots of the numerical solution (English titles)."""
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
        ax.set_title(f"Numerical solution w(x, y) at t = {t:.3f}", fontsize=10)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        fig.colorbar(im, ax=ax, shrink=0.85, label="vorticity  w")
    fig.suptitle("Numerical Solution - Navier-Stokes evolution from a GRF initial condition",
                 fontsize=12)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    fig.savefig(outpath, dpi=150)
    plt.close(fig)
    print(f"Saved figure : {outpath}")

def plot_conservation(
    history: Dict,
    outpath: str,
    nu: float,
) -> None:
    """Normalized kinetic energy and enstrophy vs time (viscous decay)."""
    t = np.asarray(history["t"])
    e = np.asarray(history["energy"])
    z = np.asarray(history["enstrophy"])
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.3))
    axes[0].plot(t, e / e[0], "b-o", markersize=3, label="E(t) / E(0)")
    axes[0].axhline(1.0, color="k", ls="--", lw=1, alpha=0.6)
    axes[0].set_title("Kinetic energy (viscous decay)")
    axes[0].set_xlabel("time  t")
    axes[0].set_ylabel("E(t) / E(0)")
    axes[1].plot(t, z / z[0], "r-s", markersize=3, label="Z(t) / Z(0)")
    axes[1].axhline(1.0, color="k", ls="--", lw=1, alpha=0.6)
    axes[1].set_title("Enstrophy (viscous decay)")
    axes[1].set_xlabel("time  t")
    axes[1].set_ylabel("Z(t) / Z(0)")
    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)
    fig.suptitle(
        f"Numerical Solution - NS invariants vs time (nu = {nu:g}, T = {t[-1]:.3f})",
        fontsize=12,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    fig.savefig(outpath, dpi=150)
    plt.close(fig)
    print(f"Saved figure : {outpath}")


def plot_spectrum_evolution(
    spectra: List[Tuple[float, np.ndarray, np.ndarray]],
    outpath: str,
) -> None:
    """Radial vorticity power spectra at several times (log-log)."""
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for t, centers, spec in spectra:
        valid = (centers > 0) & (spec > 0)
        ax.loglog(centers[valid], spec[valid], "o-", markersize=3,
                  label=f"t = {t:.3f}")
    ax.set_xlabel("wavenumber  k")
    ax.set_ylabel("vorticity power spectrum  E_w(k)")
    ax.set_title("Numerical Solution - power-spectrum evolution (GRF initial condition)")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    plt.close(fig)
    print(f"Saved figure : {outpath}")


def plot_final_state(
    solver: PseudoSpectralNavierStokes2D,
    final_field: torch.Tensor,
    outpath: str,
) -> None:
    """Final vorticity field and the induced velocity field."""
    u, v = _velocity_field(solver, final_field)
    vmax = float(final_field.abs().max().item())
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    im = ax.imshow(
        final_field.numpy(), cmap="RdBu_r", origin="lower",
        extent=[0.0, solver.L, 0.0, solver.L],
        vmin=-vmax, vmax=vmax,
    )
    stride = max(1, solver.n // 16)
    x = np.linspace(0.0, solver.L, solver.n)
    y = np.linspace(0.0, solver.L, solver.n)
    xx, yy = np.meshgrid(x, y, indexing="ij")
    ax.quiver(
        xx[::stride, ::stride], yy[::stride, ::stride],
        u[::stride, ::stride].numpy(), v[::stride, ::stride].numpy(),
        color="white", alpha=0.9, width=0.003,
    )
    ax.set_title("Numerical Solution - final vorticity w(x, y, T) with velocity field")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.colorbar(im, ax=ax, shrink=0.9, label="vorticity  w")
    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    plt.close(fig)
    print(f"Saved figure : {outpath}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--N", type=int, default=128, help="grid points per axis")
    parser.add_argument("--domain-length", type=float, default=2.0 * np.pi, help="domain length L")
    parser.add_argument("--nu", type=float, default=0.001, help="kinematic viscosity")
    parser.add_argument("--T", type=float, default=5.0, help="final time")
    parser.add_argument("--cfl", type=float, default=0.5, help="CFL number")
    parser.add_argument("--snapshot-step", type=int, default=10, help="record snapshots every k steps")
    parser.add_argument(
        "--grf-data",
        type=str,
        default=os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "outputs",
            "data_navier_stokes_gaussian_random_fields_samples.pt",
        ),
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs"),
    )
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    t0 = time.time()

    print("=" * 76)
    print("Numerical Solution - Navier-Stokes from Gaussian Random Field data")
    print("=" * 76)
    print(f"Device               : {DEVICE}")
    print(f"Global random seed   : {GLOBAL_SEED}")
    print(f"Grid size N          : {args.N}")
    print(f"Domain length L      : {args.domain_length:.4f}")
    print(f"Viscosity nu         : {args.nu}")
    print(f"Final time T         : {args.T}")
    print(f"GRF data file        : {args.grf_data}")

    # ------------------------------------------------------------------ #
    # Step 1 (rule, highest priority): GRF data provides the initial field.
    # ------------------------------------------------------------------ #
    grf_data = load_grf_data(args.grf_data)
    fields = grf_data["fields"]
    n_batch = fields.shape[0]
    print(f"Loaded GRF fields    : {tuple(fields.shape)} (std = {fields.std().item():.4f})")
    if fields.shape[-1] != args.N:
        raise ValueError(
            f"GRF grid {fields.shape[-1]} does not match --N {args.N}; "
            "re-generate the GRF data at the requested resolution."
        )

    # ------------------------------------------------------------------ #
    # Step 2: solve the Navier-Stokes equations for every GRF initial field.
    # ------------------------------------------------------------------ #
    solver = PseudoSpectralNavierStokes2D(
        grid_size=args.N, domain_length=args.domain_length, nu=args.nu,
        cfl=args.cfl, dealias=True, device=DEVICE,
    )
    batch_stats = []
    for i in range(n_batch):
        res = run_numerical_solution(
            solver, fields[i], args.T, snapshot_every_steps=args.snapshot_step,
        )
        e0 = res["history"]["energy"][0]
        z0 = res["history"]["enstrophy"][0]
        eT = res["history"]["energy"][-1]
        zT = res["history"]["enstrophy"][-1]
        batch_stats.append({
            "e_final_over_e0": eT / e0,
            "z_final_over_z0": zT / z0,
            "n_steps": res["history"]["n_steps"],
        })

    # ------------------------------------------------------------------ #
    # Step 3: detailed analysis on the first GRF field.
    # ------------------------------------------------------------------ #
    detail = run_numerical_solution(
        solver, fields[0], args.T, snapshot_every_steps=args.snapshot_step,
    )
    history = detail["history"]
    elapsed = round(time.time() - t0, 3)
    print(f"All {n_batch} Navier-Stokes runs finished in {elapsed} s")

    # Batch statistics with 95% t-interval confidence intervals.
    e_final = np.asarray([b["e_final_over_e0"] for b in batch_stats])
    z_final = np.asarray([b["z_final_over_z0"] for b in batch_stats])
    t_crit = scipy_stats.t.ppf(0.975, df=n_batch - 1)
    e_mean = float(e_final.mean())
    e_ci = float(t_crit * e_final.std(ddof=1) / np.sqrt(n_batch)) if n_batch > 1 else 0.0
    z_mean = float(z_final.mean())
    z_ci = float(t_crit * z_final.std(ddof=1) / np.sqrt(n_batch)) if n_batch > 1 else 0.0

    # ------------------------------------------------------------------ #
    # Figures (all annotations in English).
    # ------------------------------------------------------------------ #
    outdir = args.outdir
    plot_initial_condition(
        solver, fields[0],
        os.path.join(outdir, "fig_numerical_solution_grf_initial_condition.png"),
    )
    plot_vorticity_evolution(
        detail["snapshots"], args.domain_length,
        os.path.join(outdir, "fig_numerical_solution_grf_vorticity_evolution.png"),
    )
    plot_conservation(
        history,
        os.path.join(outdir, "fig_numerical_solution_grf_conservation.png"),
        args.nu,
    )
    plot_spectrum_evolution(
        detail["spectra"],
        os.path.join(outdir, "fig_numerical_solution_grf_spectrum_evolution.png"),
    )
    plot_final_state(
        solver, detail["final_field"],
        os.path.join(outdir, "fig_numerical_solution_grf_final_state.png"),
    )

    # ------------------------------------------------------------------ #
    # Data, statistics and report files.
    # ------------------------------------------------------------------ #
    stats = {
        "global_seed": GLOBAL_SEED,
        "device": str(DEVICE),
        "parameters": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                       for k, v in vars(args).items()},
        "initial_grf": {
            "shape": list(fields.shape),
            "std": float(fields.std().item()),
            "min": float(fields.min().item()),
            "max": float(fields.max().item()),
        },
        "batch": {
            "n_fields": n_batch,
            "e_final_over_e0": [float(v) for v in e_final],
            "z_final_over_z0": [float(v) for v in z_final],
            "e_final_over_e0_mean": e_mean,
            "e_final_over_e0_ci": e_ci,
            "z_final_over_z0_mean": z_mean,
            "z_final_over_z0_ci": z_ci,
        },
        "detailed_run": {
            "n_steps": history["n_steps"],
            "t_end": float(history["t"][-1]),
            "dt": float(history["dt"]),
            "e_final_over_e0": float(history["energy"][-1] / history["energy"][0]),
            "z_final_over_z0": float(history["enstrophy"][-1] / history["enstrophy"][0]),
        },
        "elapsed_seconds": elapsed,
    }

    stats_path = os.path.join(outdir, "stats_numerical_solution_navier_stokes_grf.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"Saved stats  : {stats_path}")

    data_path = os.path.join(outdir, "data_numerical_solution_navier_stokes_grf.pt")
    torch.save(
        {
            "initial_grf_fields": fields,
            "batch_stats": batch_stats,
            "detailed_history": history,
            "detailed_snapshots": detail["snapshots"],
            "detailed_spectra": [(t, c, s) for t, c, s in detail["spectra"]],
            "final_field": detail["final_field"],
            "parameters": vars(args),
        },
        data_path,
    )
    print(f"Saved data   : {data_path}")

    report_path = os.path.join(outdir, "report_numerical_solution_navier_stokes_grf.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("=" * 78 + "\n")
        f.write("Numerical Solution of Navier-Stokes from Gaussian Random Field data\n")
        f.write("=" * 78 + "\n")
        f.write(f"Device                  : {DEVICE}\n")
        f.write(f"Global random seed      : {GLOBAL_SEED}\n")
        f.write(f"Grid size N             : {args.N}\n")
        f.write(f"Domain length L         : {args.domain_length:.4f}\n")
        f.write(f"Viscosity nu            : {args.nu}\n")
        f.write(f"Final time T            : {args.T}\n")
        f.write(f"Number of GRF fields    : {n_batch}\n")
        f.write("\n")
        f.write("1. Initial conditions (Gaussian Random Field data)\n")
        f.write("-" * 78 + "\n")
        f.write(f"  shape                  : {tuple(fields.shape)}\n")
        f.write(f"  std / min / max        : {stats['initial_grf']['std']:.4f} / "
                f"{stats['initial_grf']['min']:.3f} / {stats['initial_grf']['max']:.3f}\n")
        f.write("\n")
        f.write("2. Numerical solution (dealiased pseudo-spectral, RK4, CFL-adaptive dt)\n")
        f.write("-" * 78 + "\n")
        f.write(f"  steps / dt / t_end     : {history['n_steps']} / {history['dt']:.5f} / "
                f"{history['t'][-1]:.3f}\n")
        f.write(f"  E(T)/E(0) (field 1)    : {stats['detailed_run']['e_final_over_e0']:.6f}\n")
        f.write(f"  Z(T)/Z(0) (field 1)    : {stats['detailed_run']['z_final_over_z0']:.6f}\n")
        f.write("\n")
        f.write("3. Batch statistics over all GRF initial fields (95% t-interval CI)\n")
        f.write("-" * 78 + "\n")
        f.write(f"{'field':>6} {'E(T)/E(0)':>14} {'Z(T)/Z(0)':>14} {'steps':>7}\n")
        for i, b in enumerate(batch_stats):
            f.write(f"{i + 1:>6} {b['e_final_over_e0']:>14.6f} {b['z_final_over_z0']:>14.6f} "
                    f"{b['n_steps']:>7}\n")
        f.write(f"\n  mean E(T)/E(0)         : {e_mean:.6f} ± {e_ci:.6f} (95% CI)\n")
        f.write(f"  mean Z(T)/Z(0)         : {z_mean:.6f} ± {z_ci:.6f} (95% CI)\n")
        f.write("\n")
        f.write(f"Elapsed time            : {elapsed} s\n")
        f.write("=" * 78 + "\n")
    print(f"Saved report : {report_path}")

    print("-" * 78)
    print("Detailed run (field 1):")
    print(f"  E(T)/E(0) = {stats['detailed_run']['e_final_over_e0']:.6f}   "
          f"Z(T)/Z(0) = {stats['detailed_run']['z_final_over_z0']:.6f}")
    print(f"Batch mean E(T)/E(0) = {e_mean:.6f} ± {e_ci:.6f} (95% CI)")
    print(f"Batch mean Z(T)/Z(0) = {z_mean:.6f} ± {z_ci:.6f} (95% CI)")
    print(f"Total elapsed time   : {elapsed} s")


if __name__ == "__main__":
    main()




