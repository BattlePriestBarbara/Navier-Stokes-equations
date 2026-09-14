"""
2D FNO - ablation study over the frequency-truncation wavenumber K.

For every K in {8, 12, 16, 24, 32} the FNO2d model is retrained (same data,
same width, same schedule) and evaluated on the held-out test set:

    * pointwise relative L2 error  (mean and 95% CI over the test samples);
    * inference time               (ms per sample, batched forward passes);
    * number of trainable parameters.

A combined figure plots the relative L2 error (left axis, with error bars)
against the inference time (right axis) as a function of K, highlighting the
best accuracy/cost trade-off.

All code comments, file names and figure annotations are in English, and every
artifact name contains the keyword "2D FNO".

Usage:
    python 2d_fno_ablation_study.py
    python 2d_fno_ablation_study.py --Ks 8,12,16,24,32 --epochs 25
"""

from __future__ import annotations

import argparse
import json
import os
import time
from importlib import import_module

import matplotlib

matplotlib.use("Agg")  # headless backend; figures are saved to disk

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import stats as scipy_stats

# Modules whose names start with a digit are imported dynamically.
fno_train = import_module("2d_fno_train")
model_mod = import_module("2d_fno_model")
FNO2d = model_mod.FNO2d
load_data = fno_train.load_data
normalize_with_train = fno_train.normalize_with_train
train_model = fno_train.train_model
VorticityDataset = fno_train.VorticityDataset

GLOBAL_SEED = 42
torch.manual_seed(GLOBAL_SEED)
np.random.seed(GLOBAL_SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def evaluate_model(
    model: torch.nn.Module,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    y_mean: float,
    y_std: float,
) -> Dict:
    """Per-sample relative L2 error (mean + 95% t-interval)."""
    model.eval()
    with torch.no_grad():
        pred = model(x_test.unsqueeze(1).float().to(DEVICE)).cpu().squeeze(1)
    pred_phys = pred * y_std + y_mean
    rel = torch.sqrt(
        ((pred_phys - y_test) ** 2).sum(dim=(1, 2))
        / (y_test ** 2).sum(dim=(1, 2))
    ).numpy()
    n = len(rel)
    mean = float(rel.mean())
    ci = float(
        scipy_stats.t.ppf(0.975, df=n - 1) * rel.std(ddof=1) / np.sqrt(n)
    )
    return mean, ci, rel


def measure_inference_time(
    model: torch.nn.Module,
    x_test: torch.Tensor,
    reps: int = 5,
) -> float:
    """Mean inference time in ms per test sample (batched, vectorized)."""
    model.eval()
    xb = x_test.unsqueeze(1).float().to(DEVICE)
    with torch.no_grad():
        for _ in range(2):  # warm-up
            model(xb[:10])
        t0 = time.perf_counter()
        for _ in range(reps):
            model(xb)
        total = (time.perf_counter() - t0) / (reps * len(x_test))
    return total * 1000.0  # ms per sample


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--Ks", type=str, default="8,12,16,24,32",
                        help="truncation wavenumbers to sweep")
    parser.add_argument("--width", type=int, default=24)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--domain-length", type=float, default=2.0 * np.pi)
    parser.add_argument(
        "--data",
        type=str,
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "outputs", "data_2d_fno_ground_truth.pt"),
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs"),
    )
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    t0 = time.time()
    Ks = [int(k) for k in args.Ks.split(",") if k.strip()]

    print("=" * 76)
    print("2D FNO - ablation study over truncation wavenumber K")
    print("=" * 76)
    print(f"Ks                   : {Ks}")
    print(f"Width / layers       : {args.width} / {args.n_layers}")
    print(f"Epochs / batch / lr  : {args.epochs} / {args.batch_size} / {args.lr}")

    # Load and normalize the ground-truth data (same splits as training).
    x_train, y_train, x_val, y_val, x_test, y_test, gen_params = load_data(args.data)
    x_train, y_train, x_val, y_val, x_test, y_test, stats = normalize_with_train(
        x_train, y_train, x_val, y_val, x_test, y_test
    )
    y_mean, y_std = stats[2], stats[3]
    n = x_train.shape[-1]
    train_loader = torch.utils.data.DataLoader(
        VorticityDataset(x_train, y_train), batch_size=args.batch_size, shuffle=True
    )
    val_loader = torch.utils.data.DataLoader(
        VorticityDataset(x_val, y_val), batch_size=args.batch_size, shuffle=False
    )

    results = []
    for K in Ks:
        print(f"\n--- K = {K} ---")
        model = FNO2d(
            modes=K, width=args.width, n_layers=args.n_layers,
            in_channels=1, out_channels=1,
            domain_length=args.domain_length, grid_size=n,
        ).to(DEVICE)
        params = model.num_params()
        print(f"  trainable parameters : {params}")

        train_model(
            model, train_loader, val_loader,
            epochs=args.epochs, lr=args.lr, weight_decay=1e-4,
        )

        l2_mean, l2_ci, rel = evaluate_model(model, x_test, y_test, y_mean, y_std)
        ms = measure_inference_time(model, x_test)
        print(f"  test rel L2 = {l2_mean:.4f} +/- {l2_ci:.4f} (95% CI), "
              f"inference = {ms:.3f} ms/sample")
        results.append({
            "K": K,
            "params": params,
            "rel_l2": l2_mean,
            "rel_l2_ci": l2_ci,
            "inference_ms": ms,
            "per_sample_rel_l2": rel.tolist(),
        })

    # ------------------------------------------------------------------ #
    # Figure: dual-axis accuracy vs cost.
    # ------------------------------------------------------------------ #
    kk = [r["K"] for r in results]
    l2 = [r["rel_l2"] for r in results]
    ci = [r["rel_l2_ci"] for r in results]
    ms = [r["inference_ms"] for r in results]
    fig, ax1 = plt.subplots(figsize=(8.5, 5.2))
    ax1.errorbar(kk, l2, yerr=ci, fmt="bo-", markersize=7, capsize=4,
                 label="relative L2 error (95% CI)")
    ax1.set_xlabel("truncation wavenumber  K")
    ax1.set_ylabel("relative L2 error", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(kk)
    ax1.set_xticklabels([str(k) for k in kk])
    ax1.grid(True, which="both", alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(kk, ms, "r--s", markersize=7, label="inference time (ms/sample)")
    ax2.set_ylabel("inference time (ms per sample)", color="tab:red")
    ax2.tick_params(axis="y", labelcolor="tab:red")
    # Best accuracy/cost balance: the smallest K whose L2 stays within 2% of
    # the best L2 achieved across the sweep (plateau rule).
    best_l2 = min(l2)
    best_k = kk[0]
    for k_val, l2_val in zip(kk, l2):
        if l2_val <= best_l2 * 1.02:
            best_k = k_val
            break
    if len(kk) >= 2:
        ax1.axvline(best_k, color="gray", ls=":", lw=1)
    ax1.set_title(f"2D FNO - truncation K ablation: accuracy vs cost "
                  f"(recommended K = {best_k})")
    fig.tight_layout()
    outpath = os.path.join(args.outdir, "fig_2d_fno_ablation.png")
    fig.savefig(outpath, dpi=150)
    plt.close(fig)
    print(f"Saved figure : {outpath}")
    # ------------------------------------------------------------------ #
    # Save statistics and report.
    # ------------------------------------------------------------------ #
    elapsed = round(time.time() - t0, 3)
    stats_dict = {
        "global_seed": GLOBAL_SEED,
        "device": str(DEVICE),
        "parameters": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                       for k, v in vars(args).items()},
        "results": results,
        "recommended_K": best_k,
        "elapsed_seconds": elapsed,
    }
    stats_path = os.path.join(args.outdir, "stats_2d_fno_ablation.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats_dict, f, indent=2)
    print(f"Saved stats  : {stats_path}")

    report_path = os.path.join(args.outdir, "report_2d_fno_ablation.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("=" * 78 + "\n")
        f.write("2D FNO - truncation K ablation study report\n")
        f.write("=" * 78 + "\n")
        f.write(f"Width / layers          : {args.width} / {args.n_layers}\n")
        f.write(f"Epochs / batch / lr     : {args.epochs} / {args.batch_size} / {args.lr}\n")
        f.write("\n")
        f.write(f"{'K':>4} {'params':>10} {'rel L2':>10} {'95% CI':>12} "
                f"{'time (ms)':>12}\n")
        f.write("-" * 78 + "\n")
        for r in results:
            f.write(f"{r['K']:>4} {r['params']:>10} {r['rel_l2']:>10.4f} "
                    f"+/-{r['rel_l2_ci']:<9.4f} {r['inference_ms']:>11.3f}\n")
        f.write(f"\nRecommended K (best accuracy/cost balance): {best_k}\n")
        f.write(f"\nElapsed time            : {elapsed} s\n")
        f.write("=" * 78 + "\n")
    print(f"Saved report : {report_path}")
    print("-" * 78)
    for r in results:
        print(f"K = {r['K']:>3}:  rel L2 = {r['rel_l2']:.4f} +/- {r['rel_l2_ci']:.4f}  "
              f"params = {r['params']}  time = {r['inference_ms']:.3f} ms")
    print(f"Recommended K = {best_k}")
    print(f"Total elapsed time : {elapsed} s")


if __name__ == "__main__":
    main()


