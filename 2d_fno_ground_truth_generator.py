"""
2D FNO - Ground Truth data generator for vorticity evolution prediction.

Generates supervised training pairs for the 2D Fourier Neural Operator:

    input  : initial vorticity field  w0(x, y) = w(x, y, t=0)
    target : final vorticity field    wT(x, y) = w(x, y, t=T)

following the project rule (GRF initialized FIRST): every initial field is a
Gaussian Random Field sampled in the Fourier domain, and the ground-truth
target is produced by the validated dealiased pseudo-spectral Navier-Stokes
solver.

All code comments, file names and figure annotations are in English, and every
artifact name contains the keyword "2D FNO".

Outputs (saved to --outdir):
    data_2d_fno_ground_truth.pt   tensors: x_train, y_train, x_val, y_val,
                                  x_test, y_test + parameters

Usage:
    python 2d_fno_ground_truth_generator.py
    python 2d_fno_ground_truth_generator.py --N 64 --T 1.5 --n-train 100
"""

from __future__ import annotations

import argparse
import os
import time
from typing import Tuple

import numpy as np
import torch

from pseudo_spectral_method_navier_stokes_solver import (
    DEVICE,
    GLOBAL_SEED,
    PseudoSpectralNavierStokes2D,
    SeedStream,
    sample_grf,
)


def solve_to_final(
    solver: PseudoSpectralNavierStokes2D,
    w0: torch.Tensor,
    t_final: float,
) -> torch.Tensor:
    """Integrate the Navier-Stokes equation from w0 to t_final."""
    w_hat = torch.fft.fft2(w0)
    t = 0.0
    while t < t_final - 1e-12:
        dt = min(solver.dt_from_cfl(w_hat), t_final - t)
        w_hat = solver._rk4(w_hat, dt)
        t += dt
    return solver.to_physical(w_hat)


def generate_split(
    solver: PseudoSpectralNavierStokes2D,
    n_samples: int,
    t_final: float,
    seed_stream: SeedStream,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate n_samples (w0, wT) pairs from GRF initial conditions."""
    n = solver.n
    x = torch.empty(n_samples, n, n, dtype=torch.float32)
    y = torch.empty(n_samples, n, n, dtype=torch.float32)
    for i in range(n_samples):
        w0 = sample_grf(
            grid_size=solver.n,
            domain_length=solver.L,
            std_target=1.0,
            seed=seed_stream.next(),
            device=solver.device,
        )
        wT = solve_to_final(solver, w0, t_final)
        x[i] = w0.cpu()
        y[i] = wT.cpu()
    return x, y


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--N", type=int, default=64, help="grid points per axis")
    parser.add_argument("--domain-length", type=float, default=2.0 * np.pi)
    parser.add_argument("--nu", type=float, default=0.001, help="kinematic viscosity")
    parser.add_argument("--T", type=float, default=1.5, help="final time for the targets")
    parser.add_argument("--cfl", type=float, default=0.5)
    parser.add_argument("--n-train", type=int, default=100)
    parser.add_argument("--n-val", type=int, default=20)
    parser.add_argument("--n-test", type=int, default=20)
    parser.add_argument(
        "--outdir",
        type=str,
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs"),
    )
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    t0 = time.time()

    print("=" * 76)
    print("2D FNO - Ground Truth data generator (GRF initial conditions)")
    print("=" * 76)
    print(f"Device               : {DEVICE}")
    print(f"Global random seed   : {GLOBAL_SEED}")
    print(f"Grid size N          : {args.N}")
    print(f"Viscosity nu         : {args.nu}")
    print(f"Final time T         : {args.T}")
    print(f"Samples (train/val/test): {args.n_train} / {args.n_val} / {args.n_test}")

    # Step 1 (rule, highest priority): fixed seed stream, GRF first.
    seed_stream = SeedStream(GLOBAL_SEED)
    solver = PseudoSpectralNavierStokes2D(
        grid_size=args.N, domain_length=args.domain_length, nu=args.nu,
        cfl=args.cfl, dealias=True, device=DEVICE,
    )

    print("Generating training split ...")
    x_train, y_train = generate_split(solver, args.n_train, args.T, seed_stream)
    print("Generating validation split ...")
    x_val, y_val = generate_split(solver, args.n_val, args.T, seed_stream)
    print("Generating test split ...")
    x_test, y_test = generate_split(solver, args.n_test, args.T, seed_stream)

    elapsed = round(time.time() - t0, 3)
    data_path = os.path.join(args.outdir, "data_2d_fno_ground_truth.pt")
    torch.save(
        {
            "x_train": x_train,
            "y_train": y_train,
            "x_val": x_val,
            "y_val": y_val,
            "x_test": x_test,
            "y_test": y_test,
            "parameters": vars(args),
        },
        data_path,
    )
    print(f"Saved data   : {data_path}")
    print(f"Shapes       : train {tuple(x_train.shape)}  val {tuple(x_val.shape)}  "
          f"test {tuple(x_test.shape)}")
    print(f"Input std    : train {x_train.std().item():.4f}   "
          f"target std: train {y_train.std().item():.4f}")
    print(f"Total time   : {elapsed} s")


if __name__ == "__main__":
    main()
