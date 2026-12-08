#!/usr/bin/env python3
"""Stage 3 runner: injection-recovery, real-event PE, 2-vs-3 det sky map, and Fisher audit."""

import argparse
from pathlib import Path
import numpy as np

from gw_tgr import load_config
from gw_tgr.data import DetectorData, load_event_data
from gw_tgr.detector import DetectorGeometry
from gw_tgr.likelihood import CoherentLikelihood
from gw_tgr.waveforms import generate_fd_polarizations, project_to_detector
from gw_tgr.inference import (
    PARAM_NAMES,
    PriorSpec,
    run_dynesty,
    run_emcee,
    add_derived_parameters,
    summarize_posterior,
    compute_fisher_matrix,
    compute_jsd_1d,
    compute_sky_area_90,
)
from gw_tgr.plotting import plot_corner_comparison, plot_skymap_comparison


def run_injection_recovery(cfg: dict, out_dir: Path, nlive: int, dlogz: float, run_mcmc: bool, workers: int) -> None:
    print("\n=== Step 3A: Closed-Loop Injection-Recovery (GW150914-like) ===")
    data_dict = load_event_data(cfg)
    prior = PriorSpec(cfg)

    truth = {
        "chirp_mass": 30.9,
        "mass_ratio": 0.85,
        "chi_1z": 0.15,
        "chi_2z": -0.05,
        "luminosity_distance": 440.0,
        "cos_iota": 0.85,
        "ra": 1.95,
        "sin_dec": -0.95,
        "psi": 1.1,
        "geocent_time": float(cfg["gps_time"]),
    }

    hp, hc = generate_fd_polarizations(
        freqs=next(iter(data_dict.values())).freqs,
        chirp_mass=truth["chirp_mass"],
        mass_ratio=truth["mass_ratio"],
        chi_1z=truth["chi_1z"],
        chi_2z=truth["chi_2z"],
        luminosity_distance=truth["luminosity_distance"],
        iota=float(np.arccos(truth["cos_iota"])),
        phi_c=0.4,
        f_min=cfg["f_min"],
        f_max=cfg["f_max"],
        approximant=cfg["waveform_approximant"],
    )

    inj_data = {}
    for ifo, det in data_dict.items():
        geom = DetectorGeometry(ifo)
        h_k = project_to_detector(
            hp, hc, det.freqs, geom,
            ra=truth["ra"], dec=float(np.arcsin(truth["sin_dec"])),
            psi=truth["psi"], geocent_time=truth["geocent_time"], t_start=det.t_start,
        )
        inj_data[ifo] = DetectorData(
            ifo=ifo, t_merger=det.t_merger, t_start=det.t_start, duration=det.duration,
            sample_rate=det.sample_rate, dt=det.dt, strain_ts=det.strain_ts,
            offsource_ts=det.offsource_ts, freqs=det.freqs, strain_fd=h_k,
            psd=det.psd, psd_fs=det.psd_fs, window=det.window, window_norm=1.0,
        )

    like = CoherentLikelihood(inj_data, f_min=cfg["f_min"], f_max=cfg["f_max"], approximant=cfg["waveform_approximant"])
    print(f"Injected optimal network SNR: {like.optimal_snr(truth):.2f}")

    dyn = run_dynesty(like, prior, nlive=nlive, dlogz=dlogz, n_workers=workers)
    emcee_samples = None
    if run_mcmc:
        mc = run_emcee(like, prior, dyn["ml_theta"], nwalkers=cfg["sampler"]["emcee_nwalkers"], n_workers=workers)
        emcee_samples = mc["samples"]

    derived = add_derived_parameters(dyn["samples"])
    summary = summarize_posterior(derived)
    for k, (med, lo, hi) in summary.items():
        print(f"  {k:20s}: {med:.3f} ({lo:+.3f} / {hi:+.3f})")

    plot_corner_comparison(
        dyn["samples"], out_dir / "01_injection_recovery_corner.png",
        emcee_samples=emcee_samples, truths=truth,
        title=f"{cfg['event_name']} Closed-Loop Injection Recovery",
    )


def run_real_and_fisher(cfg: dict, out_dir: Path, nlive: int, dlogz: float, run_mcmc: bool, workers: int) -> None:
    event = cfg["event_name"]
    print(f"\n=== Steps 3B & 3C: Real-Event PE + Fisher Audit ({event}) ===")
    data_dict = load_event_data(cfg)
    prior = PriorSpec(cfg)
    like = CoherentLikelihood(data_dict, f_min=cfg["f_min"], f_max=cfg["f_max"], approximant=cfg["waveform_approximant"])

    dyn = run_dynesty(like, prior, nlive=nlive, dlogz=dlogz, n_workers=workers)
    np.savez(out_dir / f"{event}_dynesty_posterior.npz", samples=dyn["samples"], ml_theta=dyn["ml_theta"], logz=dyn["logz"])
    print(f"[{event}] dynesty ln Z = {dyn['logz']:.2f} +/- {dyn['logz_err']:.2f}")

    emcee_samples = None
    if run_mcmc:
        mc = run_emcee(like, prior, dyn["ml_theta"], nwalkers=cfg["sampler"]["emcee_nwalkers"], n_workers=workers)
        emcee_samples = mc["samples"]

    derived = add_derived_parameters(dyn["samples"])
    summary = summarize_posterior(derived)
    print(f"[{event}] Recovered medians & 90% CIs:")
    for k, (med, lo, hi) in summary.items():
        print(f"  {k:20s}: {med:.3f} ({lo:+.3f} / {hi:+.3f})")

    theta_ml, cov_fisher = compute_fisher_matrix(like, dyn["ml_theta"], prior)
    rng = np.random.default_rng(123)
    fisher_draws = rng.multivariate_normal(theta_ml, cov_fisher, size=len(dyn["samples"]))

    print(f"[{event}] Fisher vs. dynesty Jensen-Shannon Divergence (bits):")
    for col in ["chirp_mass", "mass_ratio", "luminosity_distance", "cos_iota", "chi_1z"]:
        idx = PARAM_NAMES.index(col)
        jsd = compute_jsd_1d(dyn["samples"][:, idx], fisher_draws[:, idx])
        print(f"  JSD({col:20s}) = {jsd:.4f} bits")

    plot_corner_comparison(
        dyn["samples"], out_dir / f"{event}_pe_vs_fisher_corner.png",
        emcee_samples=emcee_samples, fisher_mean=theta_ml, fisher_cov=cov_fisher,
        title=f"{event}: dynesty (blue) vs. emcee (orange) vs. Fisher (red)",
    )


def run_skymap_2v3(cfg: dict, out_dir: Path, nlive: int, dlogz: float, workers: int) -> None:
    print("\n=== Step 3B (GW170814): 2-Detector vs. 3-Detector Sky Localization ===")
    full_data = load_event_data(cfg)
    prior = PriorSpec(cfg)

    like_2 = CoherentLikelihood({k: full_data[k] for k in ["H1", "L1"]}, f_min=cfg["f_min"], f_max=cfg["f_max"])
    dyn_2 = run_dynesty(like_2, prior, nlive=nlive, dlogz=dlogz, n_workers=workers)

    like_3 = CoherentLikelihood(full_data, f_min=cfg["f_min"], f_max=cfg["f_max"])
    dyn_3 = run_dynesty(like_3, prior, nlive=nlive, dlogz=dlogz, n_workers=workers)

    ra_idx, sdec_idx = PARAM_NAMES.index("ra"), PARAM_NAMES.index("sin_dec")
    area_2 = compute_sky_area_90(dyn_2["samples"][:, ra_idx], dyn_2["samples"][:, sdec_idx])
    area_3 = compute_sky_area_90(dyn_3["samples"][:, ra_idx], dyn_3["samples"][:, sdec_idx])
    print(f"GW170814 90% sky area: H1+L1 = {area_2:.1f} deg^2 -> H1+L1+V1 = {area_3:.1f} deg^2")

    plot_skymap_comparison(
        dyn_2["samples"][:, ra_idx], dyn_2["samples"][:, sdec_idx], area_2,
        dyn_3["samples"][:, ra_idx], dyn_3["samples"][:, sdec_idx], area_3,
        out_dir / "GW170814_skymap_2det_vs_3det.png",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3: Bayesian PE & Fisher Audit.")
    parser.add_argument("--config", default="configs/gw150914.yaml")
    parser.add_argument("--mode", choices=["injection", "real", "sky", "all"], default="real")
    parser.add_argument("--nlive", type=int, default=300, help="dynesty live points (default: 300)")
    parser.add_argument("--dlogz", type=float, default=0.1, help="dynesty stopping criterion")
    parser.add_argument("--workers", type=int, default=1, help="Number of CPU workers (default: 1, safest on WSL2)")
    parser.add_argument("--no-emcee", action="store_true", help="Skip emcee")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = Path("results") / f"stage3_{cfg['event_name']}"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode in ("injection", "all"):
        run_injection_recovery(cfg, out_dir, args.nlive, args.dlogz, run_mcmc=not args.no_emcee, workers=args.workers)
    if args.mode in ("real", "all"):
        run_real_and_fisher(cfg, out_dir, args.nlive, args.dlogz, run_mcmc=not args.no_emcee, workers=args.workers)
    if args.mode == "sky":
        run_skymap_2v3(cfg, out_dir, args.nlive, args.dlogz, workers=args.workers)


if __name__ == "__main__":
    main()
