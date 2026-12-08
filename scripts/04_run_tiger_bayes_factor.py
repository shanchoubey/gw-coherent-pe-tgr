#!/usr/bin/env python3
"""Stage 4B: Parameterized PN Phase Test (TIGER/ppE), Bayes Factors & Savage-Dickey Cross-Check."""

import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import dynesty

from gw_tgr import load_config
from gw_tgr.data import DetectorData, load_event_data
from gw_tgr.detector import DetectorGeometry
from gw_tgr.likelihood import CoherentLikelihood
from gw_tgr.waveforms import generate_fd_polarizations, project_to_detector
from gw_tgr.inference import PriorSpec, run_dynesty
from gw_tgr.tgr import savage_dickey_log_bayes_factor


def run_non_gr_dynesty(
    likelihood: CoherentLikelihood,
    prior: PriorSpec,
    dphi_bounds: tuple[float, float] = (-5.0, 5.0),
    nlive: int = 250,
    dlogz: float = 0.2,
    seed: int = 42,
) -> dict:
    """11D dynesty run sampling standard 10 BBH parameters + delta_phi_k."""
    rstate = np.random.default_rng(seed)
    lo, hi = dphi_bounds

    def prior_transform_11d(u: np.ndarray) -> np.ndarray:
        theta10 = prior.prior_transform(u[:10])
        dphi = lo + u[10] * (hi - lo)
        return np.append(theta10, dphi)

    def log_like_11d(theta11: np.ndarray) -> float:
        p = prior.vector_to_dict(theta11[:10])
        p["delta_phi_k"] = float(theta11[10])
        return likelihood.log_likelihood_ratio(p)

    sampler = dynesty.NestedSampler(
        log_like_11d,
        prior_transform_11d,
        ndim=11,
        nlive=nlive,
        bound="multi",
        sample="rwalk",
        walks=25,
        rstate=rstate,
    )
    sampler.run_nested(dlogz=dlogz, print_progress=True)
    res = sampler.results
    return {
        "samples": res.samples_equal(rstate=rstate),
        "logz": float(res.logz[-1]),
        "logz_err": float(res.logzerr[-1]),
    }


def make_nongr_injection(cfg: dict, data_dict: dict, pn_order: int, delta_phi_true: float, target_snr: float = 20.0) -> dict:
    """Create a zero-noise GW151226-like non-GR injection auto-scaled to target_snr."""
    truth = {
        "chirp_mass": 9.7,
        "mass_ratio": 0.65,
        "chi_1z": 0.2,
        "chi_2z": 0.0,
        "luminosity_distance": 300.0,
        "cos_iota": 0.9,
        "ra": 3.5,
        "sin_dec": 0.5,
        "psi": 0.6,
        "geocent_time": float(cfg["gps_time"]),
        "delta_phi_k": delta_phi_true,
    }
    # Auto-scale luminosity_distance so injected network SNR == target_snr
    tmp_like = CoherentLikelihood(data_dict, f_min=cfg["f_min"], f_max=cfg["f_max"], pn_order=pn_order)
    snr0 = tmp_like.optimal_snr(truth)
    truth["luminosity_distance"] = float(np.clip(truth["luminosity_distance"] * (snr0 / target_snr), 80.0, 1200.0))
    print(f"Auto-scaled non-GR injection: d_L = {truth['luminosity_distance']:.1f} Mpc, SNR = {tmp_like.optimal_snr(truth):.2f}")

    freqs = next(iter(data_dict.values())).freqs
    hp, hc = generate_fd_polarizations(
        freqs, truth["chirp_mass"], truth["mass_ratio"], truth["chi_1z"], truth["chi_2z"],
        truth["luminosity_distance"], float(np.arccos(truth["cos_iota"])), phi_c=0.3,
        f_min=cfg["f_min"], f_max=cfg["f_max"], approximant=cfg["waveform_approximant"],
        pn_order=pn_order, delta_phi_k=delta_phi_true,
    )
    inj_data = {}
    for ifo, det in data_dict.items():
        geom = DetectorGeometry(ifo)
        h_k = project_to_detector(
            hp, hc, det.freqs, geom, truth["ra"], float(np.arcsin(truth["sin_dec"])),
            truth["psi"], truth["geocent_time"], det.t_start,
        )
        inj_data[ifo] = DetectorData(
            ifo=ifo, t_merger=det.t_merger, t_start=det.t_start, duration=det.duration,
            sample_rate=det.sample_rate, dt=det.dt, strain_ts=det.strain_ts,
            offsource_ts=det.offsource_ts, freqs=det.freqs, strain_fd=h_k,
            psd=det.psd, psd_fs=det.psd_fs, window=det.window, window_norm=1.0,
        )
    return inj_data


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4B: TIGER/ppE PN Test & Bayes Factors.")
    parser.add_argument("--config", default="configs/gw151226.yaml")
    parser.add_argument("--pn-order", type=int, default=3, choices=[0, 3])
    parser.add_argument("--nlive", type=int, default=250)
    parser.add_argument("--dlogz", type=float, default=0.2)
    args = parser.parse_args()

    cfg = load_config(args.config)
    event = cfg["event_name"]
    out_dir = Path("results") / f"stage4_tiger_{event}"
    out_dir.mkdir(parents=True, exist_ok=True)

    data_dict = load_event_data(cfg)
    prior = PriorSpec(cfg)

    print(f"\n=== Real {event} (k={args.pn_order} PN test): H_GR vs H_non-GR ===")
    like_gr = CoherentLikelihood(data_dict, f_min=cfg["f_min"], f_max=cfg["f_max"], pn_order=None)
    like_ng = CoherentLikelihood(data_dict, f_min=cfg["f_min"], f_max=cfg["f_max"], pn_order=args.pn_order)

    res_gr = run_dynesty(like_gr, prior, nlive=args.nlive, dlogz=args.dlogz)
    res_ng = run_non_gr_dynesty(like_ng, prior, dphi_bounds=(-5.0, 5.0), nlive=args.nlive, dlogz=args.dlogz)

    dphi_real = res_ng["samples"][:, 10]
    ln_b_dyn = res_ng["logz"] - res_gr["logz"]
    ln_b_sd = savage_dickey_log_bayes_factor(dphi_real, -5.0, 5.0)
    med, lo, hi = np.percentile(dphi_real, [50.0, 5.0, 95.0])

    print(f"\n[Real {event}] delta_phi_{args.pn_order} = {med:.3f} ({lo - med:+.3f} / {hi - med:+.3f}) [90% CI]")
    print(f"[Real {event}] dynesty ln B^(non-GR)_GR       = {ln_b_dyn:+.2f}")
    print(f"[Real {event}] Savage-Dickey ln B^(non-GR)_GR = {ln_b_sd:+.2f}")

    print(f"\n=== Synthetic Non-GR Injection (delta_phi_{args.pn_order} = 0.5, SNR = 20) ===")
    inj_data = make_nongr_injection(cfg, data_dict, args.pn_order, delta_phi_true=0.5, target_snr=20.0)
    like_inj_gr = CoherentLikelihood(inj_data, f_min=cfg["f_min"], f_max=cfg["f_max"], pn_order=None)
    like_inj_ng = CoherentLikelihood(inj_data, f_min=cfg["f_min"], f_max=cfg["f_max"], pn_order=args.pn_order)

    inj_gr = run_dynesty(like_inj_gr, prior, nlive=args.nlive, dlogz=args.dlogz)
    inj_ng = run_non_gr_dynesty(like_inj_ng, prior, dphi_bounds=(-5.0, 5.0), nlive=args.nlive, dlogz=args.dlogz)
    ln_b_inj = inj_ng["logz"] - inj_gr["logz"]
    dphi_inj = inj_ng["samples"][:, 10]
    print(f"[Non-GR Injection] Recovered delta_phi_{args.pn_order} = {np.median(dphi_inj):.3f} | ln B = {ln_b_inj:+.2f}")

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.2))
    axes[0].hist(dphi_real, bins=40, density=True, alpha=0.7, color="#1f77b4")
    axes[0].axvline(0.0, color="crimson", ls="--", lw=1.6, label=r"GR ($\delta\hat{\varphi}=0$)")
    axes[0].set_xlabel(rf"$\delta\hat{{\varphi}}_{args.pn_order}$")
    axes[0].set_ylabel("Posterior Density")
    axes[0].set_title(f"Real {event}: $\\ln\\mathcal{{B}} = {ln_b_dyn:+.2f}$ (SD: {ln_b_sd:+.2f})")
    axes[0].legend(frameon=False)

    axes[1].hist(dphi_inj, bins=40, density=True, alpha=0.7, color="#2ca02c")
    axes[1].axvline(0.0, color="crimson", ls="--", lw=1.6, label="GR (0)")
    axes[1].axvline(0.5, color="black", ls="-", lw=1.6, label="Injected (0.5)")
    axes[1].set_xlabel(rf"$\delta\hat{{\varphi}}_{args.pn_order}$")
    axes[1].set_title(f"Synthetic Non-GR Injection: $\\ln\\mathcal{{B}} = {ln_b_inj:+.2f}$")
    axes[1].legend(frameon=False)

    fig.tight_layout()
    fig.savefig(out_dir / f"{event}_tiger_pn{args.pn_order}_posterior.png", dpi=200)
    plt.close(fig)
    print(f"Saved TIGER plot to {out_dir / f'{event}_tiger_pn{args.pn_order}_posterior.png'}")


if __name__ == "__main__":
    main()
