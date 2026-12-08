#!/usr/bin/env python3
"""Stage 4A: Inspiral-Merger-Ringdown (IMR) Consistency Test on real GW150914 data."""

import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gw_tgr import load_config
from gw_tgr.data import load_event_data
from gw_tgr.likelihood import CoherentLikelihood
from gw_tgr.inference import PriorSpec, run_dynesty, add_derived_parameters
from gw_tgr.tgr import (
    nr_remnant_final_mass_spin,
    kerr_isco_frequency,
    compute_imr_consistency_posterior,
)


def _contour_levels(prob_2d: np.ndarray, creds=(0.68, 0.90)) -> list[float]:
    flat = np.sort(prob_2d.ravel())[::-1]
    cdf = np.cumsum(flat)
    return [float(flat[np.searchsorted(cdf, c)]) for c in creds]


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4A: IMR Consistency Test on GW150914.")
    parser.add_argument("--config", default="configs/gw150914.yaml")
    parser.add_argument("--nlive", type=int, default=250)
    parser.add_argument("--dlogz", type=float, default=0.2)
    args = parser.parse_args()

    cfg = load_config(args.config)
    event = cfg["event_name"]
    out_dir = Path("results") / f"stage4_imr_{event}"
    out_dir.mkdir(parents=True, exist_ok=True)

    stage3_npz = Path("results") / f"stage3_{event}" / f"{event}_dynesty_posterior.npz"
    if stage3_npz.exists():
        full_samples = np.load(stage3_npz)["samples"]
        full_d = add_derived_parameters(full_samples)
        mf_full, af_full = nr_remnant_final_mass_spin(
            full_d["mass_1"], full_d["mass_2"], full_d["chi_1z"], full_d["chi_2z"]
        )
        mf_med, af_med = float(np.median(mf_full)), float(np.median(af_full))
        f_cut = kerr_isco_frequency(mf_med, af_med)
        print(f"Full-band {event} remnant: M_f = {mf_med:.2f} M_sun, a_f = {af_med:.3f} -> f_cut = {f_cut:.1f} Hz")
    else:
        f_cut = float(cfg.get("f_cut", 132.0))
        print(f"Using config f_cut = {f_cut:.1f} Hz")

    data_dict = load_event_data(cfg)
    prior = PriorSpec(cfg)

    print(f"\n--- Running Inspiral-only PE: [{cfg['f_min']}, {f_cut:.1f}] Hz ---")
    like_insp = CoherentLikelihood(data_dict, f_min=cfg["f_min"], f_max=f_cut, approximant=cfg["waveform_approximant"])
    res_insp = run_dynesty(like_insp, prior, nlive=args.nlive, dlogz=args.dlogz)

    print(f"\n--- Running Post-inspiral PE: [{f_cut:.1f}, {cfg['f_max']}] Hz ---")
    like_post = CoherentLikelihood(data_dict, f_min=f_cut, f_max=cfg["f_max"], approximant=cfg["waveform_approximant"])
    res_post = run_dynesty(like_post, prior, nlive=args.nlive, dlogz=args.dlogz)

    d_insp = add_derived_parameters(res_insp["samples"])
    d_post = add_derived_parameters(res_post["samples"])
    mf_insp, af_insp = nr_remnant_final_mass_spin(d_insp["mass_1"], d_insp["mass_2"], d_insp["chi_1z"], d_insp["chi_2z"])
    mf_post, af_post = nr_remnant_final_mass_spin(d_post["mass_1"], d_post["mass_2"], d_post["chi_1z"], d_post["chi_2z"])

    print(f"Inspiral remnant:      M_f = {np.median(mf_insp):.2f} M_sun, a_f = {np.median(af_insp):.3f}")
    print(f"Post-inspiral remnant: M_f = {np.median(mf_post):.2f} M_sun, a_f = {np.median(af_post):.3f}")

    rng = np.random.default_rng(7)
    u_a, u_b = rng.uniform(0, 1, size=(6000, 10)), rng.uniform(0, 1, size=(6000, 10))
    pr_a = add_derived_parameters(np.array([prior.prior_transform(r) for r in u_a]))
    pr_b = add_derived_parameters(np.array([prior.prior_transform(r) for r in u_b]))
    mf_pa, af_pa = nr_remnant_final_mass_spin(pr_a["mass_1"], pr_a["mass_2"], pr_a["chi_1z"], pr_a["chi_2z"])
    mf_pb, af_pb = nr_remnant_final_mass_spin(pr_b["mass_1"], pr_b["mass_2"], pr_b["chi_1z"], pr_b["chi_2z"])

    imr = compute_imr_consistency_posterior(
        mf_insp, af_insp, mf_post, af_post, mf_pa, af_pa, mf_pb, af_pb
    )
    print(f"\nIMR Consistency Test ({event}): GR (0, 0) quantile = {100.0 * imr['gr_quantile']:.1f}% (consistent with GR if < 90%)")

    levels = sorted(_contour_levels(imr["posterior_2d"], creds=(0.68, 0.90)))
    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    ax.contourf(imr["grid_eps"], imr["grid_sig"], imr["posterior_2d"],
                levels=[levels[0], levels[1], imr["posterior_2d"].max()],
                colors=["#a6cee3", "#1f78b4"], alpha=0.65)
    ax.contour(imr["grid_eps"], imr["grid_sig"], imr["posterior_2d"],
               levels=levels, colors=["#1f78b4", "#08306b"], linestyles=["--", "-"], linewidths=1.8)
    ax.axhline(0.0, color="gray", ls=":", lw=1.0)
    ax.axvline(0.0, color="gray", ls=":", lw=1.0)
    ax.plot(0.0, 0.0, marker="+", color="crimson", ms=12, mew=2.2, label="GR prediction (0, 0)")
    ax.set_xlabel(r"$\epsilon \equiv \Delta M_f / \bar{M}_f$")
    ax.set_ylabel(r"$\sigma \equiv \Delta a_f / \bar{a}_f$")
    ax.set_title(f"{event} IMR Consistency Test ($f_{{\\rm cut}}={f_cut:.0f}$ Hz, GR quantile = {100*imr['gr_quantile']:.1f}%)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / f"{event}_imr_consistency_2d.png", dpi=200)
    plt.close(fig)
    print(f"Saved IMR contour plot to {out_dir / f'{event}_imr_consistency_2d.png'}")


if __name__ == "__main__":
    main()
