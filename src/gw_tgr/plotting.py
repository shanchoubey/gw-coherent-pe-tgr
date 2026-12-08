"""Publication-grade plotting helpers for Stages 3, 4, and 5."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import corner

from gw_tgr.inference import PARAM_NAMES


def _draw_cov_ellipse(ax, mean_x, mean_y, cov_2x2, color="crimson"):
    """Overlay 68% and 90% 2D Fisher covariance ellipses."""
    eigvals, eigvecs = np.linalg.eigh(cov_2x2)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = eigvecs[:, order]
    angle = np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0]))

    for n_sig, ls in [(1.515, "-"), (2.447, "--")]:
        width, height = 2.0 * n_sig * np.sqrt(eigvals)
        ell = Ellipse(
            xy=(mean_x, mean_y),
            width=width,
            height=height,
            angle=angle,
            edgecolor=color,
            facecolor="none",
            lw=1.6,
            ls=ls,
        )
        ax.add_patch(ell)


def plot_corner_comparison(
    dynesty_samples: np.ndarray,
    out_path: str | Path,
    emcee_samples: np.ndarray | None = None,
    fisher_mean: np.ndarray | None = None,
    fisher_cov: np.ndarray | None = None,
    truths: dict | None = None,
    title: str = "",
) -> None:
    """Corner plot on (M_c, q, d_L, cos_iota, chi_1z) with optional emcee + Fisher ellipses."""
    plot_cols = ["chirp_mass", "mass_ratio", "luminosity_distance", "cos_iota", "chi_1z"]
    labels = [r"$\mathcal{M}_c\,[M_\odot]$", r"$q$", r"$d_L\,[\mathrm{Mpc}]$", r"$\cos\iota$", r"$\chi_{1z}$"]
    idxs = [PARAM_NAMES.index(c) for c in plot_cols]
    truth_vals = [truths[c] for c in plot_cols] if truths is not None else None

    fig = corner.corner(
        dynesty_samples[:, idxs],
        labels=labels,
        color="#1f77b4",
        bins=35,
        smooth=1.0,
        levels=(0.68, 0.90),
        plot_datapoints=False,
        fill_contours=True,
        truths=truth_vals,
        truth_color="black",
        hist_kwargs={"density": True, "lw": 1.6},
    )

    if emcee_samples is not None:
        corner.corner(
            emcee_samples[:, idxs],
            fig=fig,
            color="#ff7f0e",
            bins=35,
            smooth=1.0,
            levels=(0.68, 0.90),
            plot_datapoints=False,
            fill_contours=False,
            hist_kwargs={"density": True, "lw": 1.3, "ls": "--"},
        )

    if fisher_mean is not None and fisher_cov is not None:
        n_dim = len(idxs)
        axes = np.array(fig.axes).reshape((n_dim, n_dim))
        for r in range(n_dim):
            for c in range(r):
                i_x, i_y = idxs[c], idxs[r]
                sub_cov = fisher_cov[np.ix_([i_x, i_y], [i_x, i_y])]
                _draw_cov_ellipse(axes[r, c], fisher_mean[i_x], fisher_mean[i_y], sub_cov, color="crimson")

    if title:
        fig.suptitle(title, y=1.01, fontsize=12)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_skymap_comparison(
    ra_2det: np.ndarray,
    sin_dec_2det: np.ndarray,
    area_2det: float,
    ra_3det: np.ndarray,
    sin_dec_3det: np.ndarray,
    area_3det: float,
    out_path: str | Path,
    event_name: str = "GW170814",
) -> None:
    """Mollweide sky localization comparison: 2-detector (H1+L1) vs 3-detector (H1+L1+V1)."""
    fig = plt.figure(figsize=(10.5, 4.8))

    for sub, (ra, sdec, area, label, cmap) in enumerate([
        (ra_2det, sin_dec_2det, area_2det, f"H1+L1 (90% area = {area_2det:.0f} deg$^2$)", "Blues"),
        (ra_3det, sin_dec_3det, area_3det, f"H1+L1+V1 (90% area = {area_3det:.0f} deg$^2$)", "Reds"),
    ], start=1):
        ax = fig.add_subplot(1, 2, sub, projection="mollweide")
        lon = np.where(ra > np.pi, ra - 2.0 * np.pi, ra)
        lat = np.arcsin(np.clip(sdec, -1.0, 1.0))
        ax.hexbin(lon, lat, gridsize=45, cmap=cmap, mincnt=1)
        ax.grid(True, ls=":", alpha=0.5)
        ax.set_title(f"{event_name}: {label}", fontsize=10.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
