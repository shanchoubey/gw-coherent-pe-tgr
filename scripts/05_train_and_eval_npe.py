#!/usr/bin/env python3
"""Stage 5 runner: SVD compression, PyTorch NPE training, P-P calibration, and real GW150914 benchmark."""

import argparse
import time
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import corner

from gw_tgr import load_config
from gw_tgr.data import load_event_data
from gw_tgr.inference import PARAM_NAMES, add_derived_parameters, compute_jsd_1d
from gw_tgr.sbi_npe import (
    NPE_PARAM_NAMES,
    sample_npe_prior,
    whiten_fd_strain,
    generate_whitened_waveforms,
    SVDCompressor,
    ConditionalNormalizingFlow,
    train_npe_flow,
    compute_pp_calibration,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 5: PyTorch SVD-NPE on GW150914.")
    parser.add_argument("--config", default="configs/gw150914.yaml")
    parser.add_argument("--n-svd", type=int, default=4000, help="Waveforms for SVD basis")
    parser.add_argument("--n-train", type=int, default=20000, help="Training waveforms (augmented on the fly)")
    parser.add_argument("--n-test", type=int, default=500, help="Held-out injections for P-P test")
    parser.add_argument("--k-basis", type=int, default=128, help="SVD basis vectors per detector")
    parser.add_argument("--epochs", type=int, default=60)
    args = parser.parse_args()

    cfg = load_config(args.config)
    event = cfg["event_name"]
    out_dir = Path("results") / f"stage5_npe_{event}"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running Stage 5 NPE on device: {device}")

    data_dict = load_event_data(cfg)

    # Load Stage 3 dynesty posterior to anchor fixed extrinsic parameters & benchmark real-event overlay
    stage3_npz = Path("results") / f"stage3_{event}" / f"{event}_dynesty_posterior.npz"
    if not stage3_npz.exists():
        raise FileNotFoundError(f"Missing {stage3_npz}. Run Stage 3 real-event PE first.")
    s3 = np.load(stage3_npz)
    dyn_samples = s3["samples"]
    ml_theta = s3["ml_theta"]
    fixed_ext = {
        "cos_iota": float(ml_theta[PARAM_NAMES.index("cos_iota")]),
        "ra": float(ml_theta[PARAM_NAMES.index("ra")]),
        "sin_dec": float(ml_theta[PARAM_NAMES.index("sin_dec")]),
        "psi": float(ml_theta[PARAM_NAMES.index("psi")]),
        "geocent_time": float(cfg["gps_time"]),
    }

    rng = np.random.default_rng(42)

    # 1. Fit Truncated SVD basis & verify mismatch < 1e-4
    print(f"\n[1/4] Generating {args.n_svd} waveforms for SVD basis (K={args.k_basis})...")
    th_svd = sample_npe_prior(args.n_svd, rng)
    wf_svd, masks = generate_whitened_waveforms(th_svd, data_dict, fixed_ext, seed=101)
    svd = SVDCompressor(k_basis=args.k_basis)
    svd.fit(wf_svd)

    th_val_svd = sample_npe_prior(400, rng)
    wf_val_svd, _ = generate_whitened_waveforms(th_val_svd, data_dict, fixed_ext, seed=102)
    k_grid = [16, 32, 64, 96, 128]
    mm = svd.reconstruction_mismatches(wf_val_svd, k_grid)
    med_mm = [float(np.median(mm[k])) for k in k_grid]
    p99_mm = [float(np.percentile(mm[k], 99)) for k in k_grid]
    print(f"SVD K={args.k_basis} validation mismatch: median = {med_mm[-1]:.2e}, 99th pct = {p99_mm[-1]:.2e}")

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.semilogy(k_grid, med_mm, "o-", lw=1.8, label="Median mismatch")
    ax.semilogy(k_grid, p99_mm, "s--", lw=1.6, label="99th percentile mismatch")
    ax.axhline(1e-4, color="crimson", ls=":", lw=1.4, label=r"Target ($10^{-4}$)")
    ax.set_xlabel("Number of SVD Basis Vectors $K$")
    ax.set_ylabel("Reconstruction Mismatch")
    ax.set_title(f"{event}: SVD Reduced-Order Waveform Compression [20–512 Hz]")
    ax.grid(True, which="both", ls=":", alpha=0.4)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "01_svd_reconstruction_accuracy.png", dpi=200)
    plt.close(fig)

    # 2. Precompute SVD projections for training, validation, and P-P test sets
    n_val = 1000
    n_total = args.n_train + n_val + args.n_test
    print(f"\n[2/4] Generating & projecting {n_total} waveforms...")
    t_gen = time.perf_counter()
    all_thetas = sample_npe_prior(n_total, rng)
    wf_all, _ = generate_whitened_waveforms(all_thetas, data_dict, fixed_ext, seed=202)
    x_all = svd.project(wf_all)
    print(f"Generated & projected {n_total} waveforms in {time.perf_counter() - t_gen:.1f} s (input dim = {x_all.shape[1]})")

    th_tr, x_tr = all_thetas[: args.n_train], x_all[: args.n_train]
    th_va, x_va = all_thetas[args.n_train : args.n_train + n_val], x_all[args.n_train : args.n_train + n_val]
    th_te, x_te = all_thetas[args.n_train + n_val :], x_all[args.n_train + n_val :]

    # 3. Train Conditional Normalizing Flow
    print(f"\n[3/4] Training PyTorch Conditional Normalizing Flow ({args.epochs} epochs)...")
    model = ConditionalNormalizingFlow(theta_dim=5, input_dim=x_all.shape[1])
    t_tr = time.perf_counter()
    train_npe_flow(model, th_tr, x_tr, th_va, x_va, epochs=args.epochs, device=device)
    print(f"Training completed in {time.perf_counter() - t_tr:.1f} s.")
    torch.save(model.state_dict(), out_dir / "npe_flow.pt")

    # 4A. P-P Calibration Plot on 500 held-out synthetic injections
    print(f"\n[4/4] Running P-P Calibration ({args.n_test} injections x 2,000 draws)...")
    ranks, ks_pvals = compute_pp_calibration(model, th_te, x_te, n_draws=2000, device=device)

    p_grid = np.linspace(0.0, 1.0, 200)
    fig, ax = plt.subplots(figsize=(6.0, 5.6))
    for n_sig, alpha in [(1, 0.28), (2, 0.16), (3, 0.08)]:
        band = n_sig * np.sqrt(p_grid * (1.0 - p_grid) / args.n_test)
        ax.fill_between(p_grid, np.clip(p_grid - band, 0, 1), np.clip(p_grid + band, 0, 1),
                        color="gray", alpha=alpha)
    ax.plot([0, 1], [0, 1], "k--", lw=1.2)

    pretty = [r"$\mathcal{M}_c$", r"$q$", r"$\chi_{\rm eff}$", r"$d_L$", r"$\Delta t_c$"]
    for j, (name, lbl) in enumerate(zip(NPE_PARAM_NAMES, pretty)):
        emp = np.array([np.mean(ranks[:, j] <= p) for p in p_grid])
        ax.plot(p_grid, emp, lw=1.7, label=f"{lbl} (KS $p={ks_pvals[name]:.2f}$)")
        print(f"  P-P KS p-value ({name:20s}) = {ks_pvals[name]:.3f}")

    ax.set_xlabel("Credible Level $p$")
    ax.set_ylabel("Empirical Fraction in Credible Interval")
    ax.set_title(f"{event} NPE Simulation-Based Calibration (N={args.n_test})")
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "02_pp_calibration_plot.png", dpi=200)
    plt.close(fig)

    # 4B. Zero-Shot Real GW150914 Benchmark vs. Stage 3 dynesty
    real_whitened = {
        ifo: whiten_fd_strain(
            data_dict[ifo].strain_fd, data_dict[ifo].psd,
            data_dict[ifo].duration, masks[ifo], window_norm=data_dict[ifo].window_norm,
        )[None, :]
        for ifo in data_dict
    }
    x_real = svd.project(real_whitened)[0]
    x_real_t = torch.as_tensor(x_real, dtype=torch.float32, device=device)

    t0_inf = time.perf_counter()
    npe_real_samples = model.sample(x_real_t, n_samples=10000).cpu().numpy()
    dt_inf = time.perf_counter() - t0_inf

    # Extract matching 5 parameters from Stage 3 dynesty posterior
    d_dyn = add_derived_parameters(dyn_samples)
    dyn_5d = np.column_stack([
        d_dyn["chirp_mass"],
        d_dyn["mass_ratio"],
        d_dyn["chi_eff"],
        d_dyn["luminosity_distance"],
        d_dyn["geocent_time"] - float(cfg["gps_time"]),
    ])

    print(f"\n=== Zero-Shot Real {event} Benchmark ===")
    print(f"PyTorch NPE inference (10,000 samples): {dt_inf:.4f} s (speedup vs ~120s dynesty: ~{120.0 / max(dt_inf, 1e-4):.0f}x)")
    for j, name in enumerate(NPE_PARAM_NAMES):
        jsd = compute_jsd_1d(dyn_5d[:, j], npe_real_samples[:, j])
        print(f"  {name:20s}: NPE med={np.median(npe_real_samples[:, j]):.4f} | dynesty med={np.median(dyn_5d[:, j]):.4f} | JSD={jsd:.4f} bits")

    labels = [r"$\mathcal{M}_c\,[M_\odot]$", r"$q$", r"$\chi_{\rm eff}$", r"$d_L\,[\mathrm{Mpc}]$", r"$\Delta t_c\,[\mathrm{s}]$"]
    fig = corner.corner(
        dyn_5d, labels=labels, color="#1f77b4", bins=35, smooth=1.0,
        levels=(0.68, 0.90), plot_datapoints=False, fill_contours=True,
        hist_kwargs={"density": True, "lw": 1.6},
    )
    corner.corner(
        npe_real_samples, fig=fig, color="#d62728", bins=35, smooth=1.0,
        levels=(0.68, 0.90), plot_datapoints=False, fill_contours=False,
        hist_kwargs={"density": True, "lw": 1.6, "ls": "--"},
    )
    fig.suptitle(f"Real {event}: dynesty (blue) vs. Zero-Shot PyTorch NPE (red, {dt_inf:.3f} s)", y=1.01, fontsize=11.5)
    fig.savefig(out_dir / f"03_npe_vs_dynesty_{event}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved all Stage 5 plots to {out_dir}/")


if __name__ == "__main__":
    main()
