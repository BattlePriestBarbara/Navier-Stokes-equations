"""
2D FNO - spatial error analysis on representative test samples.

Loads the trained 2D FNO (K = 12 by default) and analyses the prediction error
on three representative samples selected from the test set:

    * single-vortex flow          (few extrema, large-scale dominated);
    * multi-vortex / merging flow (several vortices);
    * strong shear layer          (largest vorticity gradient).

For each sample a figure with 4 subplots is produced:
    (a) ground-truth vorticity field;
    (b) FNO prediction field;
    (c) absolute error field on a log-scale colormap (reveals small errors);
    (d) radially averaged power spectrum E(k): truth vs prediction, each with a
        95% confidence band from a spatial block bootstrap.

The report quantifies whether the error concentrates near vortex edges / strong
gradient regions via the correlation between the error field and the gradient
magnitude of the ground-truth field.

All code comments, file names and figure annotations are in English, and every
artifact name contains the keyword "2D FNO".

Usage:
    python 2d_fno_spatial_error_analysis.py
    python 2d_fno_spatial_error_analysis.py --K 16
"""

from __future__ import annotations

import argparse
import json
import os
import time
from importlib import import_module
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")  # headless backend; figures are saved to disk

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LogNorm
from scipy import ndimage, stats as scipy_stats

model_mod = import_module("2d_fno_model")
fno_train = import_module("2d_fno_train")
FNO2d = model_mod.FNO2d
load_data = fno_train.load_data
normalize_with_train = fno_train.normalize_with_train
radial_power_spectrum = fno_train.radial_power_spectrum
field_pdf = fno_train.field_pdf

GLOBAL_SEED = 42
torch.manual_seed(GLOBAL_SEED)
np.random.seed(GLOBAL_SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------- #
# Sample selection heuristics (physical characteristics of the initial field)
# --------------------------------------------------------------------------- #
def count_extrema(field: torch.Tensor, thresh_frac: float = 0.4, sigma: float = 2.0) -> int:
    """
    Number of large-scale local maxima / minima.

    The field is first smoothed with a Gaussian filter (sigma grid points) so
    that small-scale fluctuations do not inflate the count; only extrema above
    a fraction of the smoothed extrema are counted.
    """
    f = ndimage.gaussian_filter(field.numpy(), sigma=sigma)
    mx = ndimage.maximum_filter(f, size=5)
    mn = ndimage.minimum_filter(f, size=5)
    peaks = (f == mx) & (f >= f.max() * thresh_frac)
    troughs = (f == mn) & (f <= f.min() * thresh_frac)
    return int(peaks.sum()) + int(troughs.sum())


def low_k_energy_fraction(field: torch.Tensor, domain_length: float, kc: float = 4.0) -> float:
    """Fraction of the field energy contained in modes with k <= kc."""
    n = field.shape[-1]
    freqs = torch.fft.fftfreq(n, d=domain_length / n) * (2.0 * np.pi)
    ky, kx = torch.meshgrid(freqs, freqs, indexing="ij")
    k2 = kx ** 2 + ky ** 2
    hat = torch.fft.fft2(field)
    power = hat.abs() ** 2
    return float(power[k2 <= kc ** 2].sum() / power.sum())


def max_gradient(field: torch.Tensor, domain_length: float) -> float:
    """Maximum spectral gradient magnitude |grad(w)| of the field."""
    n = field.shape[-1]
    freqs = torch.fft.fftfreq(n, d=domain_length / n) * (2.0 * np.pi)
    ky, kx = torch.meshgrid(freqs, freqs, indexing="ij")
    hat = torch.fft.fft2(field)
    gx = torch.fft.ifft2(1j * kx * hat).real
    gy = torch.fft.ifft2(1j * ky * hat).real
    return float(torch.sqrt(gx ** 2 + gy ** 2).max())


def select_representative_samples(
    x_test: torch.Tensor,
    domain_length: float,
) -> Tuple[int, int, int, Dict]:
    """Choose one sample per physical regime (single / merging / shear)."""
    features = []
    for i in range(len(x_test)):
        n_ext = count_extrema(x_test[i])
        lowk = low_k_energy_fraction(x_test[i], domain_length)
        shear = max_gradient(x_test[i], domain_length)
        features.append((n_ext, lowk, shear))
    n_exts = np.asarray([f[0] for f in features])
    lowks = np.asarray([f[1] for f in features])
    shears = np.asarray([f[2] for f in features])

    # single vortex: few large-scale extrema and low-k dominated
    cand = np.where(n_exts <= 4)[0]
    if len(cand):
        idx_single = int(cand[np.argmax(lowks[cand])])
    else:
        idx_single = int(np.argmin(n_exts))
    # merging: several large-scale vortices (moderate number of extrema)
    cand = np.where((n_exts >= 4) & (n_exts <= 12))[0]
    if len(cand):
        idx_merging = int(cand[np.argmax(n_exts[cand])])
    else:
        idx_merging = int(np.argmax(n_exts))
    # shear layer: largest gradient magnitude (smoothed field)
    idx_shear = int(np.argmax(shears))

    desc = {
        "single": {"idx": idx_single, "n_extrema": int(n_exts[idx_single]),
                   "low_k_frac": float(lowks[idx_single])},
        "merging": {"idx": idx_merging, "n_extrema": int(n_exts[idx_merging]),
                    "low_k_frac": float(lowks[idx_merging])},
        "shear": {"idx": idx_shear, "n_extrema": int(n_exts[idx_shear]),
                  "max_gradient": float(shears[idx_shear])},
    }
    return idx_single, idx_merging, idx_shear, desc


# --------------------------------------------------------------------------- #
# Spectrum with 95% CI (spatial block bootstrap) and gradient correlation
# --------------------------------------------------------------------------- #
def radial_spectrum_with_block_ci(
    field: torch.Tensor,
    domain_length: float,
    n_bins: int = 32,
    block_size: int = 8,
    n_boot: int = 200,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Radial power spectrum of a single field with a 95% confidence band from a
    spatial block bootstrap (resample blocks, reassemble, re-estimate).
    """
    n = field.shape[0]
    nb = n // block_size
    blocks = (
        field.reshape(nb, block_size, nb, block_size)
        .permute(0, 2, 1, 3)
        .reshape(nb * nb, block_size, block_size)
    )
    gen = torch.Generator().manual_seed(seed)
    draw = torch.randint(0, blocks.shape[0], (n_boot, nb * nb), generator=gen)
    pseudo = (
        blocks[draw]
        .reshape(n_boot, nb, nb, block_size, block_size)
        .permute(0, 1, 3, 2, 4)
        .reshape(n_boot, n, n)
    )
    # Per-field spectra for every bootstrap replicate: shape (n_boot, n_bins).
    freqs = torch.fft.fftfreq(n, d=domain_length / n) * (2.0 * np.pi)
    ky, kx = torch.meshgrid(freqs, freqs, indexing="ij")
    k_radius = torch.sqrt(kx ** 2 + ky ** 2).reshape(-1)
    edges = np.linspace(0.0, float(k_radius.max().item()), n_bins + 1)
    edges_t = torch.tensor(edges, dtype=torch.float64)
    bin_idx = (
        torch.bucketize(k_radius.to(torch.float64), edges_t).clamp(1, n_bins) - 1
    )
    f_hat = torch.fft.fft2(pseudo)
    power = (f_hat.abs() ** 2).reshape(n_boot, -1) / (n ** 2)
    counts = torch.bincount(bin_idx, minlength=n_bins).to(torch.float64)
    binned = torch.zeros(n_boot, n_bins, dtype=torch.float64)
    binned.index_add_(1, bin_idx, power.to(torch.float64))
    spec_boot = (binned / counts).numpy()  # (n_boot, n_bins)
    lo = np.percentile(spec_boot, 2.5, axis=0)
    hi = np.percentile(spec_boot, 97.5, axis=0)
    # The sample's own spectrum.
    centers, spec = radial_power_spectrum(field.unsqueeze(0), domain_length, n_bins)
    return centers, spec, lo, hi


def gradient_magnitude(field: torch.Tensor, domain_length: float) -> torch.Tensor:
    """Spectral gradient magnitude |grad(w)| of a field."""
    n = field.shape[-1]
    freqs = torch.fft.fftfreq(n, d=domain_length / n) * (2.0 * np.pi)
    ky, kx = torch.meshgrid(freqs, freqs, indexing="ij")
    hat = torch.fft.fft2(field)
    gx = torch.fft.ifft2(1j * kx * hat).real
    gy = torch.fft.ifft2(1j * ky * hat).real
    return torch.sqrt(gx ** 2 + gy ** 2)


def error_gradient_correlation(
    err: torch.Tensor,
    grad_true: torch.Tensor,
) -> Dict[str, float]:
    """Pearson correlation and strong-gradient-region error concentration."""
    e = err.reshape(-1).numpy()
    g = grad_true.reshape(-1).numpy()
    r, p = scipy_stats.pearsonr(e, g)
    g_thresh = np.median(g)
    strong = g > g_thresh
    return {
        "pearson_r": float(r),
        "p_value": float(p),
        "error_fraction_in_strong_gradient": float(e[strong].sum() / e.sum()),
        "strong_gradient_fraction": float(strong.mean()),
    }


# --------------------------------------------------------------------------- #
# 4-subplot figure: truth / prediction / log error / spectrum + CI
# --------------------------------------------------------------------------- #
def plot_sample_figure(
    w_true: torch.Tensor,
    w_pred: torch.Tensor,
    domain_length: float,
    title_tag: str,
    spectrum_result: Dict,
    outpath: str,
) -> None:
    """One figure with (a) truth, (b) prediction, (c) log error, (d) spectrum."""
    err = (w_pred - w_true).abs()
    vmax = max(float(w_true.abs().max()), float(w_pred.abs().max()))
    grad_true = gradient_magnitude(w_true, domain_length)

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 10.0))

    # (a) ground truth
    ax = axes[0, 0]
    im = ax.imshow(w_true.numpy(), cmap="RdBu_r", origin="lower",
                   extent=[0, domain_length, 0, domain_length],
                   vmin=-vmax, vmax=vmax)
    ax.set_title("(a) Ground truth  w_true(x, y)", fontsize=10)
    ax.set_xlabel("x"); ax.set_ylabel("y")
    fig.colorbar(im, ax=ax, shrink=0.85, label="vorticity")

    # (b) prediction
    ax = axes[0, 1]
    im = ax.imshow(w_pred.numpy(), cmap="RdBu_r", origin="lower",
                   extent=[0, domain_length, 0, domain_length],
                   vmin=-vmax, vmax=vmax)
    ax.set_title("(b) 2D FNO prediction  w_pred(x, y)", fontsize=10)
    ax.set_xlabel("x"); ax.set_ylabel("y")
    fig.colorbar(im, ax=ax, shrink=0.85, label="vorticity")

    # (c) absolute error, log-scale colormap
    ax = axes[1, 0]
    err_max = float(err.max())
    vmin = max(err_max * 1e-4, 1e-10)
    im = ax.imshow(err.numpy(), cmap="magma", origin="lower",
                   extent=[0, domain_length, 0, domain_length],
                   norm=LogNorm(vmin=vmin, vmax=err_max))
    ax.set_title("(c) Absolute error |w_pred - w_true| (log colormap)", fontsize=10)
    ax.set_xlabel("x"); ax.set_ylabel("y")
    fig.colorbar(im, ax=ax, shrink=0.85, label="|error|")

    # (d) radial spectrum E(k) with 95% CI bands
    ax = axes[1, 1]
    c, st, lo_t, hi_t = spectrum_result["true"]
    _, sp, lo_p, hi_p = spectrum_result["pred"]
    valid = (c > 0) & (st > 0)
    ax.loglog(c[valid], st[valid], "b-o", markersize=3, label="truth E(k)")
    ax.fill_between(c[valid], lo_t[valid], hi_t[valid], color="tab:blue",
                    alpha=0.2, label="truth 95% CI (block bootstrap)")
    ax.loglog(c[valid], sp[valid], "r--s", markersize=3, label="prediction E(k)")
    ax.fill_between(c[valid], lo_p[valid], hi_p[valid], color="tab:red",
                    alpha=0.25, label="pred 95% CI (block bootstrap)")
    ax.set_xlabel("wavenumber  k")
    ax.set_ylabel("vorticity power spectrum  E(k)")
    ax.set_title("(d) Radial power spectrum E(k) with 95% CI", fontsize=10)
    ax.legend(fontsize=7)
    ax.grid(True, which="both", alpha=0.3)

    rel = float((w_pred - w_true).pow(2).sum().sqrt() / w_true.pow(2).sum().sqrt())
    r_corr, _ = scipy_stats.pearsonr(
        err.reshape(-1).numpy(), grad_true.reshape(-1).numpy()
    )
    fig.suptitle(
        f"2D FNO - spatial error analysis: {title_tag}  "
        f"(rel. L2 = {rel:.4f}, corr(|err|, |grad w_true|) = {r_corr:.3f})",
        fontsize=11,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    fig.savefig(outpath, dpi=150)
    plt.close(fig)
    print(f"Saved figure : {outpath}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--K", type=int, default=12, help="truncation wavenumber of the loaded model")
    parser.add_argument("--domain-length", type=float, default=2.0 * np.pi)
    parser.add_argument(
        "--data",
        type=str,
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "outputs", "data_2d_fno_ground_truth.pt"),
    )
    parser.add_argument(
        "--model",
        type=str,
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "outputs", "model_2d_fno.pt"),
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
    print("2D FNO - spatial error analysis")
    print("=" * 76)
    print(f"Model checkpoint     : {args.model}")
    print(f"Truncation K         : {args.K}")

    # Load data and model.
    x_train, y_train, x_val, y_val, x_test, y_test, gen_params = load_data(args.data)
    _, _, _, _, x_test_n, y_test_n, stats = normalize_with_train(
        x_train, y_train, x_val, y_val, x_test, y_test
    )
    y_mean, y_std = stats[2], stats[3]
    n = x_test.shape[-1]

    ckpt = torch.load(args.model, map_location="cpu", weights_only=False)
    model = FNO2d(
        modes=args.K,
        width=ckpt["config"]["width"],
        n_layers=ckpt["config"]["n_layers"],
        in_channels=1, out_channels=1,
        domain_length=args.domain_length, grid_size=n,
    ).to(DEVICE)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    print(f"Model loaded         : width={ckpt['config']['width']}, "
          f"layers={ckpt['config']['n_layers']}")

    # Select representative samples.
    idx_single, idx_merging, idx_shear, desc = select_representative_samples(
        x_test, args.domain_length
    )
    print(f"Selected samples     : single=#{idx_single + 1}, merging=#{idx_merging + 1}, "
          f"shear=#{idx_shear + 1}")
    for tag, d in desc.items():
        print(f"  {tag:<8}: {d}")

    # Predict on the three samples (physical units).
    samples = [
        ("single vortex", idx_single, "single vortex flow"),
        ("merging vortices", idx_merging, "multi-vortex / merging flow"),
        ("shear layer", idx_shear, "strong shear layer"),
    ]
    results = []
    for tag, idx, title_tag in samples:
        x_n = x_test_n[idx].unsqueeze(0).unsqueeze(0).float().to(DEVICE)
        with torch.no_grad():
            pred_n = model(x_n).cpu().squeeze(0).squeeze(0)
        w_true = y_test[idx]
        w_pred = pred_n * y_std + y_mean
        err = (w_pred - w_true).abs()
        rel = float((w_pred - w_true).pow(2).sum().sqrt() / w_true.pow(2).sum().sqrt())

        spec_result = {
            "true": radial_spectrum_with_block_ci(
                w_true, args.domain_length, seed=GLOBAL_SEED + idx),
            "pred": radial_spectrum_with_block_ci(
                w_pred, args.domain_length, seed=GLOBAL_SEED + idx + 1000),
        }
        corr = error_gradient_correlation(
            err, gradient_magnitude(w_true, args.domain_length)
        )
        outpath = os.path.join(
            args.outdir, f"fig_2d_fno_spatial_error_sample{idx + 1}.png")
        plot_sample_figure(
            w_true, w_pred, args.domain_length, title_tag, spec_result, outpath,
        )
        results.append({
            "tag": tag, "sample_index": int(idx),
            "rel_l2": rel, "correlation": corr,
            "ground_truth_stats": {
                "min": float(w_true.min()), "max": float(w_true.max()),
                "std": float(w_true.std()),
            },
            "prediction_stats": {
                "min": float(w_pred.min()), "max": float(w_pred.max()),
                "std": float(w_pred.std()),
            },
        })

    elapsed = round(time.time() - t0, 3)
    stats_dict = {
        "global_seed": GLOBAL_SEED,
        "device": str(DEVICE),
        "truncation_K": args.K,
        "selected_samples": desc,
        "results": results,
        "elapsed_seconds": elapsed,
    }
    stats_path = os.path.join(args.outdir, "stats_2d_fno_spatial_error.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats_dict, f, indent=2)
    print(f"Saved stats  : {stats_path}")

    report_path = os.path.join(args.outdir, "report_2d_fno_spatial_error.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("=" * 78 + "\n")
        f.write("2D FNO - spatial error analysis report\n")
        f.write("=" * 78 + "\n")
        f.write(f"Model checkpoint     : {args.model}\n")
        f.write(f"Truncation K         : {args.K}\n")
        f.write("\n")
        for r in results:
            f.write(f"Sample {r['sample_index'] + 1} ({r['tag']})\n")
            f.write("-" * 78 + "\n")
            f.write(f"  relative L2          : {r['rel_l2']:.4f}\n")
            f.write(f"  corr(|err|, |grad|)  : {r['correlation']['pearson_r']:.4f} "
                    f"(p = {r['correlation']['p_value']:.2e})\n")
            f.write(f"  error in strong-grad regions : "
                    f"{r['correlation']['error_fraction_in_strong_gradient']:.3f} "
                    f"(strong-gradient area fraction = "
                    f"{r['correlation']['strong_gradient_fraction']:.3f})\n")
            f.write(f"  gt  std / min / max : {r['ground_truth_stats']['std']:.4f} / "
                    f"{r['ground_truth_stats']['min']:.3f} / {r['ground_truth_stats']['max']:.3f}\n")
            f.write(f"  pred std / min / max: {r['prediction_stats']['std']:.4f} / "
                    f"{r['prediction_stats']['min']:.3f} / {r['prediction_stats']['max']:.3f}\n")
            f.write("\n")
        f.write("Interpretation: a positive correlation between the absolute\n")
        f.write("error and the gradient magnitude of the truth field indicates\n")
        f.write("that the error concentrates near vortex edges / strong shear\n")
        f.write("regions where the vorticity varies most rapidly.\n")
        f.write("\n")
        f.write(f"Elapsed time            : {elapsed} s\n")
        f.write("=" * 78 + "\n")
    print(f"Saved report : {report_path}")

    print("-" * 78)
    for r in results:
        print(f"Sample {r['sample_index'] + 1} ({r['tag']}): rel L2 = {r['rel_l2']:.4f}, "
              f"corr(|err|, |grad|) = {r['correlation']['pearson_r']:.4f}")
    print(f"Total elapsed time : {elapsed} s")


if __name__ == "__main__":
    main()




