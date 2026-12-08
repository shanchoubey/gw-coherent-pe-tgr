"""Stage 4: NR remnant fits (M_f, a_f), Kerr ISCO frequency, IMR consistency, and Savage-Dickey."""

from __future__ import annotations

import numpy as np
from scipy.stats import gaussian_kde
import lal

MTSUN_SI = lal.MTSUN_SI


def kerr_isco_radius(spin: np.ndarray | float) -> np.ndarray:
    """Exact Bardeen-Press-Teukolsky (1972) Kerr ISCO radius r_ISCO / M for spin a in [-1, 1]."""
    a = np.clip(np.asarray(spin, dtype=np.float64), -0.999999, 0.999999)
    z1 = 1.0 + (1.0 - a**2) ** (1.0 / 3.0) * ((1.0 + a) ** (1.0 / 3.0) + (1.0 - a) ** (1.0 / 3.0))
    z2 = np.sqrt(3.0 * a**2 + z1**2)
    return 3.0 + z2 - np.sign(a) * np.sqrt((3.0 - z1) * (3.0 + z1 + 2.0 * z2))


def kerr_isco_frequency(final_mass_msun: float, final_spin: float) -> float:
    """GW frequency (2 * f_orb) at the remnant Kerr ISCO [Hz]."""
    r_isco = float(kerr_isco_radius(final_spin))
    return float(1.0 / (np.pi * float(final_mass_msun) * MTSUN_SI * (r_isco ** 1.5 + float(final_spin))))


def nr_remnant_final_mass_spin(
    m1: np.ndarray | float,
    m2: np.ndarray | float,
    chi_1z: np.ndarray | float,
    chi_2z: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray]:
    """Aligned-spin NR remnant fits for final mass M_f [M_sun] and dimensionless spin a_f.

    Equal-mass non-spinning limit: M_f / M = 0.95162, a_f = 0.68646.
    """
    m1 = np.asarray(m1, dtype=np.float64)
    m2 = np.asarray(m2, dtype=np.float64)
    chi_1z = np.asarray(chi_1z, dtype=np.float64)
    chi_2z = np.asarray(chi_2z, dtype=np.float64)

    mtot = m1 + m2
    eta = (m1 * m2) / (mtot**2)
    a_tot = (m1**2 * chi_1z + m2**2 * chi_2z) / (mtot**2)
    a_tilde = (m1**2 * chi_1z + m2**2 * chi_2z) / (m1**2 + m2**2)

    # Final dimensionless spin a_f (Rezzolla et al. 2008, PRD 78, 044002)
    s4, s5 = -0.1229, 0.4537
    t0, t2, t3 = -2.8904, -3.5171, 2.5763
    a_f = a_tot + eta * (
        2.0 * np.sqrt(3.0)
        + t2 * eta
        + t3 * eta**2
        + s4 * a_tot**2
        + (s5 * eta + t0 + 2.0) * a_tot
    )
    a_f = np.clip(a_f, -0.998, 0.998)

    # Radiated energy E_rad / M (Barausse-Morozova-Rezzolla 2012, Eq. 18, updated p0 = 0.04838)
    r_isco = kerr_isco_radius(a_tilde)
    e_isco = np.sqrt(1.0 - 2.0 / (3.0 * r_isco))
    p0, p1 = 0.04838, 0.01707
    e_rad = (1.0 - e_isco) * eta + 4.0 * eta**2 * (4.0 * p0 + 16.0 * p1 * a_tilde * (a_tilde + 1.0) + e_isco - 1.0)
    m_f = mtot * (1.0 - e_rad)

    return m_f, a_f


def compute_imr_consistency_posterior(
    mf_insp: np.ndarray,
    af_insp: np.ndarray,
    mf_post: np.ndarray,
    af_post: np.ndarray,
    mf_prior_a: np.ndarray,
    af_prior_a: np.ndarray,
    mf_prior_b: np.ndarray,
    af_prior_b: np.ndarray,
    grid_lim: float = 1.0,
    n_grid: int = 120,
) -> dict:
    """Compute prior-reweighted 2D posterior P(epsilon, sigma | d) and GR quantile at (0, 0)."""
    rng = np.random.default_rng(42)
    n_pairs = min(8000, len(mf_insp) * 4, len(mf_post) * 4)

    idx_i = rng.integers(0, len(mf_insp), size=n_pairs)
    idx_p = rng.integers(0, len(mf_post), size=n_pairs)
    eps_post = 2.0 * (mf_insp[idx_i] - mf_post[idx_p]) / (mf_insp[idx_i] + mf_post[idx_p])
    sig_post = 2.0 * (af_insp[idx_i] - af_post[idx_p]) / (af_insp[idx_i] + af_post[idx_p])

    eps_prior = 2.0 * (mf_prior_a - mf_prior_b) / (mf_prior_a + mf_prior_b)
    sig_prior = 2.0 * (af_prior_a - af_prior_b) / (af_prior_a + af_prior_b)

    m_post = np.isfinite(eps_post) & np.isfinite(sig_post) & (np.abs(eps_post) < 1.8) & (np.abs(sig_post) < 1.8)
    m_prior = np.isfinite(eps_prior) & np.isfinite(sig_prior) & (np.abs(eps_prior) < 1.8) & (np.abs(sig_prior) < 1.8)

    kde_raw = gaussian_kde(np.vstack([eps_post[m_post], sig_post[m_post]]))
    kde_prior = gaussian_kde(np.vstack([eps_prior[m_prior], sig_prior[m_prior]]))

    g = np.linspace(-grid_lim, grid_lim, n_grid)
    ee, ss = np.meshgrid(g, g)
    pts = np.vstack([ee.ravel(), ss.ravel()])

    p_raw = kde_raw(pts).reshape(ee.shape)
    p_prior = np.maximum(kde_prior(pts).reshape(ee.shape), 1e-6)
    p_reweighted = p_raw / p_prior
    p_reweighted /= np.sum(p_reweighted)

    p_at_gr = float(kde_raw([0.0, 0.0])[0] / max(kde_prior([0.0, 0.0])[0], 1e-6))
    p_at_gr_norm = p_at_gr / float(np.sum(p_raw / p_prior))
    gr_quantile = float(np.sum(p_reweighted[p_reweighted >= p_at_gr_norm]))

    return {
        "grid_eps": ee,
        "grid_sig": ss,
        "posterior_2d": p_reweighted,
        "gr_quantile": gr_quantile,
        "eps_samples": eps_post[m_post],
        "sig_samples": sig_post[m_post],
    }


def savage_dickey_log_bayes_factor(
    delta_phi_samples: np.ndarray,
    prior_min: float = -5.0,
    prior_max: float = 5.0,
) -> float:
    """Compute ln B^(non-GR)_GR = ln[ pi(0) / p(0 | d, H_non-GR) ] via KDE at delta_phi_k = 0."""
    prior_at_0 = 1.0 / (prior_max - prior_min)
    kde = gaussian_kde(delta_phi_samples)
    post_at_0 = max(float(kde(0.0)[0]), 1e-300)
    return float(np.log(prior_at_0) - np.log(post_at_0))
