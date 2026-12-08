"""Stage 3: Bayesian PE (dynesty + emcee), injection-recovery, sky area, and Fisher audit."""

from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import multiprocessing as mp
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import jensenshannon
from scipy.stats import gaussian_kde
import emcee
import dynesty

from gw_tgr.likelihood import CoherentLikelihood
from gw_tgr.waveforms import (
    chirp_mass_q_to_component_masses,
    generate_fd_polarizations,
    project_to_detector,
)

PARAM_NAMES = [
    "chirp_mass",
    "mass_ratio",
    "chi_1z",
    "chi_2z",
    "luminosity_distance",
    "cos_iota",
    "ra",
    "sin_dec",
    "psi",
    "geocent_time",
]


class PriorSpec:
    """Astrophysical prior with exact inverse-CDF transform (dynesty) and log-density (emcee)."""

    def __init__(self, cfg: dict):
        p = cfg["priors"]
        t0 = float(cfg["gps_time"])
        dt = float(p["geocent_time_window"])

        self.bounds = {
            "chirp_mass": tuple(map(float, p["chirp_mass"])),
            "mass_ratio": tuple(map(float, p["mass_ratio"])),
            "chi_1z": tuple(map(float, p["chi_1z"])),
            "chi_2z": tuple(map(float, p["chi_2z"])),
            "luminosity_distance": tuple(map(float, p["luminosity_distance"])),
            "cos_iota": tuple(map(float, p["cos_iota"])),
            "ra": tuple(map(float, p["ra"])),
            "sin_dec": tuple(map(float, p["sin_dec"])),
            "psi": tuple(map(float, p["psi"])),
            "geocent_time": (t0 - dt, t0 + dt),
        }

        # Precompute exact 1D inverse-CDF lookup for p(q) propto (1+q)^(1/5) * q^(-6/5)
        q_lo, q_hi = self.bounds["mass_ratio"]
        self._q_grid = np.linspace(q_lo, q_hi, 4096)
        q_pdf = (1.0 + self._q_grid) ** 0.2 * self._q_grid ** (-1.2)
        q_cdf = np.cumsum(0.5 * (q_pdf[:-1] + q_pdf[1:]) * np.diff(self._q_grid))
        self._q_cdf = np.concatenate([[0.0], q_cdf / q_cdf[-1]])

    def vector_to_dict(self, theta: np.ndarray) -> dict:
        return {name: float(val) for name, val in zip(PARAM_NAMES, theta)}

    def dict_to_vector(self, params: dict) -> np.ndarray:
        return np.array([float(params[name]) for name in PARAM_NAMES], dtype=np.float64)

    def prior_transform(self, u: np.ndarray) -> np.ndarray:
        """Map unit hypercube u in [0, 1]^10 to physical parameters."""
        theta = np.empty(10, dtype=np.float64)

        # p(M_c) propto M_c -> analytical inverse CDF
        mc_lo, mc_hi = self.bounds["chirp_mass"]
        theta[0] = np.sqrt(mc_lo**2 + u[0] * (mc_hi**2 - mc_lo**2))

        # p(q) propto (1+q)^(1/5) q^(-6/5) -> inverse CDF
        theta[1] = np.interp(u[1], self._q_cdf, self._q_grid)

        # Uniform spins
        for idx, name in [(2, "chi_1z"), (3, "chi_2z")]:
            lo, hi = self.bounds[name]
            theta[idx] = lo + u[idx] * (hi - lo)

        # p(d_L) propto d_L^2 -> analytical inverse CDF
        d_lo, d_hi = self.bounds["luminosity_distance"]
        theta[4] = (d_lo**3 + u[4] * (d_hi**3 - d_lo**3)) ** (1.0 / 3.0)

        # Uniform inclination, sky, polarization, geocenter time
        for idx, name in [(5, "cos_iota"), (6, "ra"), (7, "sin_dec"), (8, "psi"), (9, "geocent_time")]:
            lo, hi = self.bounds[name]
            theta[idx] = lo + u[idx] * (hi - lo)

        return theta

    def log_prior(self, theta: np.ndarray) -> float:
        """Unnormalized log-prior density matching prior_transform."""
        for val, name in zip(theta, PARAM_NAMES):
            lo, hi = self.bounds[name]
            if not (lo <= val <= hi):
                return -np.inf

        mc, q, dl = theta[0], theta[1], theta[4]
        return float(np.log(mc) + 0.2 * np.log(1.0 + q) - 1.2 * np.log(q) + 2.0 * np.log(dl))


# --- Optional spawn-safe worker globals (used only when n_workers > 1) ---
_WORKER_LIKE: CoherentLikelihood | None = None
_WORKER_PRIOR: PriorSpec | None = None


def _init_worker(like: CoherentLikelihood, prior: PriorSpec) -> None:
    global _WORKER_LIKE, _WORKER_PRIOR
    _WORKER_LIKE = like
    _WORKER_PRIOR = prior


def _worker_log_like(theta: np.ndarray) -> float:
    return _WORKER_LIKE.log_likelihood_ratio(_WORKER_PRIOR.vector_to_dict(theta))


def _worker_prior_transform(u: np.ndarray) -> np.ndarray:
    return _WORKER_PRIOR.prior_transform(u)


def _worker_log_prob(theta: np.ndarray) -> float:
    lp = _WORKER_PRIOR.log_prior(theta)
    if not np.isfinite(lp):
        return -np.inf
    return lp + _WORKER_LIKE.log_likelihood_ratio(_WORKER_PRIOR.vector_to_dict(theta))


def run_dynesty(
    likelihood: CoherentLikelihood,
    prior: PriorSpec,
    nlive: int = 300,
    dlogz: float = 0.1,
    walks: int = 25,
    n_workers: int = 1,
    seed: int = 42,
) -> dict:
    """Run dynesty NestedSampler (rwalk) and return equal-weight posterior samples & evidence."""
    rstate = np.random.default_rng(seed)

    if n_workers <= 1:
        def log_like(theta: np.ndarray) -> float:
            return likelihood.log_likelihood_ratio(prior.vector_to_dict(theta))

        sampler = dynesty.NestedSampler(
            log_like,
            prior.prior_transform,
            ndim=len(PARAM_NAMES),
            nlive=nlive,
            bound="multi",
            sample="rwalk",
            walks=walks,
            rstate=rstate,
        )
        sampler.run_nested(dlogz=dlogz, print_progress=True)
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=n_workers, initializer=_init_worker, initargs=(likelihood, prior)) as pool:
            sampler = dynesty.NestedSampler(
                _worker_log_like,
                _worker_prior_transform,
                ndim=len(PARAM_NAMES),
                nlive=nlive,
                bound="multi",
                sample="rwalk",
                walks=walks,
                pool=pool,
                queue_size=n_workers,
                rstate=rstate,
            )
            sampler.run_nested(dlogz=dlogz, print_progress=True)

    res = sampler.results
    samples = res.samples_equal(rstate=rstate)
    best_idx = int(np.argmax(res.logl))

    return {
        "samples": samples,
        "logz": float(res.logz[-1]),
        "logz_err": float(res.logzerr[-1]),
        "ml_theta": res.samples[best_idx],
        "max_logl": float(res.logl[best_idx]),
    }


def run_emcee(
    likelihood: CoherentLikelihood,
    prior: PriorSpec,
    init_center: np.ndarray,
    nwalkers: int = 64,
    max_steps: int = 4000,
    check_every: int = 1000,
    n_workers: int = 1,
    seed: int = 42,
) -> dict:
    """Run emcee ensemble MCMC initialized near MAP/ML, checking autocorr convergence."""
    rng = np.random.default_rng(seed)
    ndim = len(PARAM_NAMES)

    scales = np.array([0.05, 0.02, 0.02, 0.02, 5.0, 0.02, 0.01, 0.01, 0.02, 1e-4])
    p0 = np.empty((nwalkers, ndim), dtype=np.float64)
    for w in range(nwalkers):
        trial = init_center + rng.normal(0.0, scales)
        for j, name in enumerate(PARAM_NAMES):
            lo, hi = prior.bounds[name]
            trial[j] = np.clip(trial[j], lo + 1e-6, hi - 1e-6)
        p0[w] = trial

    def _run_loop(sampler):
        state = p0
        tau_max = np.nan
        converged = False
        for step in range(check_every, max_steps + 1, check_every):
            state = sampler.run_mcmc(state, check_every, progress=True)
            tau = sampler.get_autocorr_time(quiet=True)
            tau_max = float(np.nanmax(tau))
            if np.all(np.isfinite(tau)) and step > 50.0 * tau_max:
                print(f"emcee converged at {step} steps (max tau = {tau_max:.1f}, N > 50*tau).")
                converged = True
                break
        return tau_max, converged

    if n_workers <= 1:
        def log_prob(theta: np.ndarray) -> float:
            lp = prior.log_prior(theta)
            if not np.isfinite(lp):
                return -np.inf
            return lp + likelihood.log_likelihood_ratio(prior.vector_to_dict(theta))

        sampler = emcee.EnsembleSampler(nwalkers, ndim, log_prob)
        tau_max, converged = _run_loop(sampler)
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=n_workers, initializer=_init_worker, initargs=(likelihood, prior)) as pool:
            sampler = emcee.EnsembleSampler(nwalkers, ndim, _worker_log_prob, pool=pool)
            tau_max, converged = _run_loop(sampler)

    burn = int(min(sampler.iteration // 2, max(200, 2 * tau_max if np.isfinite(tau_max) else 500)))
    thin = int(max(1, tau_max / 2)) if np.isfinite(tau_max) else 1
    chain = sampler.get_chain(discard=burn, thin=thin, flat=True)

    return {
        "samples": chain,
        "tau_max": tau_max,
        "converged": converged,
        "n_steps": int(sampler.iteration),
    }


def add_derived_parameters(samples: np.ndarray) -> dict[str, np.ndarray]:
    """Return dictionary of sampled + derived physical parameters (m1, m2, M_tot, chi_eff)."""
    out = {name: samples[:, i] for i, name in enumerate(PARAM_NAMES)}
    m1, m2 = chirp_mass_q_to_component_masses(out["chirp_mass"], out["mass_ratio"])
    out["mass_1"] = m1
    out["mass_2"] = m2
    out["total_mass"] = m1 + m2
    out["chi_eff"] = (m1 * out["chi_1z"] + m2 * out["chi_2z"]) / (m1 + m2)
    return out


def summarize_posterior(samples_dict: dict[str, np.ndarray], keys: list[str] | None = None) -> dict:
    """Compute medians and 90% equal-tailed credible intervals."""
    keys = keys or ["chirp_mass", "mass_ratio", "total_mass", "chi_eff", "luminosity_distance"]
    summary = {}
    for k in keys:
        med, lo, hi = np.percentile(samples_dict[k], [50.0, 5.0, 95.0])
        summary[k] = (float(med), float(lo - med), float(hi - med))
    return summary


def compute_fisher_matrix(
    likelihood: CoherentLikelihood,
    ml_theta: np.ndarray,
    prior: PriorSpec,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 10D Fisher Information Matrix Gamma_ab = sum_k <d_a h_k | d_b h_k>_k at ML point."""
    def neg_logl(theta):
        if not np.isfinite(prior.log_prior(theta)):
            return 1e12
        return -likelihood.log_likelihood_ratio(prior.vector_to_dict(theta))

    opt = minimize(neg_logl, ml_theta, method="Nelder-Mead", options={"maxiter": 400})
    theta0 = opt.x if opt.fun < neg_logl(ml_theta) else ml_theta

    eps_step = np.array([1e-3, 1e-4, 1e-4, 1e-4, 1e-2, 1e-4, 1e-4, 1e-4, 1e-4, 1e-6])
    ndim = len(PARAM_NAMES)

    def network_waveform(theta: np.ndarray) -> dict[str, np.ndarray]:
        p = prior.vector_to_dict(theta)
        hp, hc = generate_fd_polarizations(
            freqs=likelihood.freqs,
            chirp_mass=p["chirp_mass"],
            mass_ratio=p["mass_ratio"],
            chi_1z=p["chi_1z"],
            chi_2z=p["chi_2z"],
            luminosity_distance=p["luminosity_distance"],
            iota=float(np.arccos(np.clip(p["cos_iota"], -1.0, 1.0))),
            phi_c=0.0,
            f_min=likelihood.f_min,
            f_max=likelihood.f_max,
            f_ref=likelihood.f_ref,
            approximant=likelihood.approximant,
        )
        dec = float(np.arcsin(np.clip(p["sin_dec"], -1.0, 1.0)))
        out = {}
        for ifo in likelihood.ifos:
            det = likelihood.detectors_data[ifo]
            h_k = project_to_detector(
                hp, hc, likelihood.freqs, likelihood.geometries[ifo],
                ra=p["ra"], dec=dec, psi=p["psi"],
                geocent_time=p["geocent_time"], t_start=det.t_start,
            )
            out[ifo] = h_k[likelihood.masks[ifo]]
        return out

    derivs = []
    for a in range(ndim):
        tp, tm = theta0.copy(), theta0.copy()
        tp[a] += eps_step[a]
        tm[a] -= eps_step[a]
        hp_map, hm_map = network_waveform(tp), network_waveform(tm)
        d_a = {ifo: (hp_map[ifo] - hm_map[ifo]) / (2.0 * eps_step[a]) for ifo in likelihood.ifos}
        derivs.append(d_a)

    gamma = np.zeros((ndim, ndim), dtype=np.float64)
    for a in range(ndim):
        for b in range(a, ndim):
            val = 0.0
            for ifo in likelihood.ifos:
                w = likelihood.inv_psd[ifo]
                val += float(np.sum(np.real(np.conj(derivs[a][ifo]) * derivs[b][ifo]) * w))
            gamma[a, b] = gamma[b, a] = val

    cov = np.linalg.pinv(gamma, rcond=1e-12)
    return theta0, cov


def compute_jsd_1d(samples_a: np.ndarray, samples_b: np.ndarray, n_grid: int = 512) -> float:
    """Compute base-2 Jensen-Shannon divergence (bits, in [0, 1]) between two 1D sample sets."""
    lo = min(np.min(samples_a), np.min(samples_b))
    hi = max(np.max(samples_a), np.max(samples_b))
    grid = np.linspace(lo, hi, n_grid)
    pa = gaussian_kde(samples_a)(grid) + 1e-12
    pb = gaussian_kde(samples_b)(grid) + 1e-12
    pa /= np.sum(pa)
    pb /= np.sum(pb)
    return float(jensenshannon(pa, pb, base=2.0) ** 2)


def compute_sky_area_90(ra_samples: np.ndarray, sin_dec_samples: np.ndarray, n_ra: int = 180, n_dec: int = 90) -> float:
    """Estimate 90% credible sky area [deg^2] using equal-area (ra, sin_dec) binning."""
    hist, _, _ = np.histogram2d(
        ra_samples, sin_dec_samples,
        bins=[n_ra, n_dec],
        range=[[0.0, 2.0 * np.pi], [-1.0, 1.0]],
    )
    probs = np.sort(hist.ravel())[::-1]
    probs /= np.sum(probs)
    cdf = np.cumsum(probs)
    n_cells_90 = int(np.searchsorted(cdf, 0.90) + 1)
    cell_area_deg2 = 41252.96125 / (n_ra * n_dec)
    return float(n_cells_90 * cell_area_deg2)
