#!/usr/bin/env python3
"""Stage 1 runner: fetch real LVK data, estimate Welch PSDs, and generate diagnostic plots."""

import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm
from pycbc.psd import aLIGOZeroDetHighPower

from gw_tgr import load_config
from gw_tgr.data import load_event_data, whiten_and_bandpass, gaussianity_audit


def plot_asds(data_dict: dict, out_dir: Path, event_name: str) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    colors = {"H1": "#1f77b4", "L1": "#d62728", "V1": "#2ca02c"}

    first_det = next(iter(data_dict.values()))
    freqs = first_det.freqs
    df = freqs[1] - freqs[0]
    aligo_psd = aLIGOZeroDetHighPower(len(freqs), df, 15.0)
    mask_ref = (freqs >= 15.0) & (freqs <= 1024.0)
    ax.loglog(freqs[mask_ref], np.sqrt(aligo_psd.numpy()[mask_ref]),
              color="black", ls="--", lw=1.6, label="aLIGO Zero-Det High Power (Design)")

    for ifo, det in data_dict.items():
        mask = (det.freqs >= 15.0) & (det.freqs <= 1024.0)
        ax.loglog(det.freqs[mask], np.sqrt(det.psd[mask]),
                  color=colors.get(ifo, "gray"), lw=1.2, alpha=0.85, label=f"{ifo} Median-Welch ASD")

    ax.set_xlim(15, 1024)
    ax.set_ylim(1e-24, 1e-19)
    ax.set_xlabel("Frequency [Hz]")
    ax.set_ylabel(r"Amplitude Spectral Density $\sqrt{S_n(f)}$ [Hz$^{-1/2}$]")
    ax.set_title(f"{event_name}: Measured Detector ASDs vs. aLIGO Design Sensitivity")
    ax.grid(True, which="both", ls=":", alpha=0.4)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "01_asd_comparison.png", dpi=200)
    plt.close(fig)


def plot_whitened_overlay(data_dict: dict, out_dir: Path, event_name: str) -> None:
    if "H1" not in data_dict or "L1" not in data_dict:
        return

    t_h1, h1_w = whiten_and_bandpass(data_dict["H1"], f_low=30.0, f_high=350.0)
    t_l1, l1_w = whiten_and_bandpass(data_dict["L1"], f_low=30.0, f_high=350.0)

    # Known approximate L1->H1 time shift and sign flip for GW150914 visual alignment
    dt_shift = 0.0069 if event_name == "GW150914" else 0.0
    sign_l1 = -1.0 if event_name == "GW150914" else 1.0

    fig, ax = plt.subplots(figsize=(9.0, 4.0))
    ax.plot(t_h1, h1_w, color="#1f77b4", lw=1.4, label="H1 whitened [30–350 Hz]")
    label_l1 = (
        f"L1 shifted (+{dt_shift*1e3:.1f} ms) & inverted"
        if event_name == "GW150914"
        else "L1 whitened [30–350 Hz]"
    )
    ax.plot(t_l1 + dt_shift, sign_l1 * l1_w, color="#d62728", lw=1.2, alpha=0.85, label=label_l1)

    ax.set_xlim(-0.15, 0.05)
    ax.set_xlabel(f"Time relative to merger GPS {data_dict['H1'].t_merger} [s]")
    ax.set_ylabel(r"Whitened Strain [$\sigma$]")
    ax.set_title(f"{event_name}: Whitened & Bandpassed H1–L1 Strain Overlay")
    ax.grid(True, ls=":", alpha=0.4)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "02_whitened_strain_overlay.png", dpi=200)
    plt.close(fig)


def plot_q_transforms(data_dict: dict, out_dir: Path, event_name: str) -> None:
    n_det = len(data_dict)
    fig, axes = plt.subplots(1, n_det, figsize=(5.2 * n_det, 4.2), sharey=True)
    if n_det == 1:
        axes = [axes]

    for ax, (ifo, det) in zip(axes, data_dict.items()):
        qspec = det.strain_ts.q_transform(
            frange=(20, 500),
            qrange=(4, 64),
            outseg=(det.t_merger - 0.3, det.t_merger + 0.1),
        )
        times = qspec.times.value - det.t_merger
        freqs = qspec.frequencies.value
        pcm = ax.pcolormesh(times, freqs, qspec.value.T, shading="auto", cmap="viridis", vmin=0, vmax=25)
        ax.set_yscale("log")
        ax.set_ylim(20, 500)
        ax.set_xlabel("Time relative to merger [s]")
        ax.set_title(f"{event_name} — {ifo}")
        fig.colorbar(pcm, ax=ax, label="Normalized Energy")

    axes[0].set_ylabel("Frequency [Hz]")
    fig.tight_layout()
    fig.savefig(out_dir / "03_q_transforms.png", dpi=200)
    plt.close(fig)


def plot_gaussianity(data_dict: dict, out_dir: Path, event_name: str) -> None:
    n_det = len(data_dict)
    fig, axes = plt.subplots(1, n_det, figsize=(5.0 * n_det, 4.2), sharey=True)
    if n_det == 1:
        axes = [axes]

    x_grid = np.linspace(-4.5, 4.5, 300)
    for ax, (ifo, det) in zip(axes, data_dict.items()):
        audit = gaussianity_audit(det)
        print(
            f"[{event_name} {ifo}] Gaussianity KS test ({audit['n_chunks']} chunks): "
            f"Re(std={audit['std_re']:.3f}, KS={audit['ks_stat_re']:.4f}, p={audit['p_val_re']:.3f}) | "
            f"Im(std={audit['std_im']:.3f}, KS={audit['ks_stat_im']:.4f}, p={audit['p_val_im']:.3f})"
        )
        ax.hist(audit["real"], bins=60, range=(-4.5, 4.5), density=True,
                alpha=0.5, color="#1f77b4", label=f"Re (std={audit['std_re']:.2f})")
        ax.hist(audit["imag"], bins=60, range=(-4.5, 4.5), density=True,
                alpha=0.5, color="#ff7f0e", label=f"Im (std={audit['std_im']:.2f})")
        ax.plot(x_grid, norm.pdf(x_grid), "k--", lw=1.6, label=r"$\mathcal{N}(0, 1)$")
        ax.set_xlabel(r"Whitened Fourier Mode $\tilde{n}(f)/\sqrt{w_{\rm norm} T S_n(f)/4}$")
        ax.set_title(f"{ifo} (KS={audit['ks_stat_re']:.3f}, p={audit['p_val_re']:.2f})")
        ax.legend(frameon=False, fontsize=8.5)
        ax.grid(True, ls=":", alpha=0.4)

    axes[0].set_ylabel("Probability Density")
    fig.suptitle(f"{event_name}: Off-Source Noise Gaussianity Audit [30–512 Hz]", y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "04_gaussianity_audit.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1: Fetch GWOSC data and run noise diagnostics.")
    parser.add_argument("--config", default="configs/gw150914.yaml", help="Path to event YAML config")
    args = parser.parse_args()

    cfg = load_config(args.config)
    event_name = cfg["event_name"]
    out_dir = Path("results") / f"stage1_{event_name}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {event_name} data for detectors {cfg['detectors']}...")
    data_dict = load_event_data(cfg)

    plot_asds(data_dict, out_dir, event_name)
    plot_whitened_overlay(data_dict, out_dir, event_name)
    plot_q_transforms(data_dict, out_dir, event_name)
    plot_gaussianity(data_dict, out_dir, event_name)
    print(f"Saved all Stage 1 plots to {out_dir}/")


if __name__ == "__main__":
    main()
