"""Unit tests verifying CoherentLikelihood against numerical quadrature and Bilby."""

import numpy as np
from scipy.special import logsumexp
import bilby
from gwpy.timeseries import TimeSeries
from gwpy.frequencyseries import FrequencySeries

from gw_tgr.data import DetectorData
from gw_tgr.likelihood import CoherentLikelihood
from gw_tgr.waveforms import chirp_mass_q_to_component_masses


def _make_synthetic_dataset(duration=4.0, sample_rate=2048, gps_time=1126259462.4):
    """Create a synthetic H1+L1 dataset with Bilby's aLIGO PSD for exact cross-validation."""
    t_start = gps_time - 2.0
    n_samples = int(duration * sample_rate)
    dt = 1.0 / sample_rate
    freqs = np.fft.rfftfreq(n_samples, d=dt)

    bilby_ifos = bilby.gw.detector.InterferometerList(["H1", "L1"])
    bilby_ifos.set_strain_data_from_zero_noise(
        sampling_frequency=sample_rate,
        duration=duration,
        start_time=t_start,
    )

    waveform_generator = bilby.gw.WaveformGenerator(
        duration=duration,
        sampling_frequency=sample_rate,
        frequency_domain_source_model=bilby.gw.source.lal_binary_black_hole,
        waveform_arguments=dict(
            waveform_approximant="IMRPhenomD",
            reference_frequency=20.0,
            minimum_frequency=20.0,
        ),
    )

    m1, m2 = chirp_mass_q_to_component_masses(30.9, 0.85)
    inj = dict(
        mass_1=m1,
        mass_2=m2,
        a_1=0.1,
        a_2=-0.05,
        tilt_1=0.0,
        tilt_2=0.0,
        phi_12=0.0,
        phi_jl=0.0,
        luminosity_distance=1300.0,
        theta_jn=0.5,
        psi=1.2,
        phase=0.8,
        geocent_time=gps_time,
        ra=1.95,
        dec=-1.27,
    )
    bilby_ifos.inject_signal(waveform_generator=waveform_generator, parameters=inj)

    custom_data = {}
    for ifo_obj in bilby_ifos:
        ifo_obj.minimum_frequency = 20.0
        ifo_obj.maximum_frequency = 1024.0
        psd_arr = ifo_obj.power_spectral_density_array
        fd_strain = ifo_obj.frequency_domain_strain
        dummy_ts = TimeSeries(np.zeros(n_samples), t0=t_start, sample_rate=sample_rate)
        psd_fs = FrequencySeries(psd_arr, frequencies=freqs)
        custom_data[ifo_obj.name] = DetectorData(
            ifo=ifo_obj.name,
            t_merger=gps_time,
            t_start=t_start,
            duration=duration,
            sample_rate=float(sample_rate),
            dt=dt,
            strain_ts=dummy_ts,
            offsource_ts=dummy_ts,
            freqs=freqs,
            strain_fd=fd_strain,
            psd=psd_arr,
            psd_fs=psd_fs,
            window=np.ones(n_samples),
            window_norm=1.0,
        )

    custom_params = dict(
        chirp_mass=30.9,
        mass_ratio=0.85,
        chi_1z=0.1,
        chi_2z=-0.05,
        luminosity_distance=1300.0,
        iota=0.5,
        phi_c=0.8,
        psi=1.2,
        ra=1.95,
        dec=-1.27,
        geocent_time=gps_time,
    )
    return custom_data, bilby_ifos, waveform_generator, custom_params, inj


def test_phase_marginalization_vs_quadrature():
    custom_data, _, _, params, _ = _make_synthetic_dataset()
    like_exact = CoherentLikelihood(custom_data, phase_marginalization=False)
    like_marg = CoherentLikelihood(custom_data, phase_marginalization=True)

    ln_l_analytical = like_marg.log_likelihood_ratio(params)

    # Dense uniform quadrature over phi_c in [0, 2*pi) to resolve high-SNR peak
    phi_grid = np.linspace(0.0, 2.0 * np.pi, 4096, endpoint=False)
    d_inner_h_0, h_inner_h = like_exact._compute_inner_products(dict(params, phi_c=0.0))
    # For dominant (2,2)-mode aligned-spin IMRPhenomD, h(phi_c) = h(0) * exp(-2i * phi_c)
    ln_ls = np.real(d_inner_h_0 * np.exp(-2j * phi_grid)) - 0.5 * h_inner_h
    ln_l_quad = float(logsumexp(ln_ls) - np.log(len(phi_grid)))

    assert abs(ln_l_analytical - ln_l_quad) < 1e-8, (
        f"Phase marginalization mismatch: {ln_l_analytical} vs {ln_l_quad}"
    )


def test_likelihood_matches_bilby():
    custom_data, bilby_ifos, wg, custom_params, bilby_params = _make_synthetic_dataset()

    bilby_like = bilby.gw.likelihood.GravitationalWaveTransient(
        interferometers=bilby_ifos,
        waveform_generator=wg,
        phase_marginalization=False,
    )
    ln_l_bilby = bilby_like.log_likelihood_ratio(bilby_params)

    custom_like = CoherentLikelihood(custom_data, phase_marginalization=False)
    ln_l_custom = custom_like.log_likelihood_ratio(custom_params)

    assert abs(ln_l_custom - ln_l_bilby) < 1e-6, (
        f"Unmarginalized logL mismatch: custom={ln_l_custom} vs bilby={ln_l_bilby}"
    )


def test_optimal_snr_distance_scaling():
    custom_data, _, _, params, _ = _make_synthetic_dataset()
    like = CoherentLikelihood(custom_data, phase_marginalization=True)

    snr_1 = like.optimal_snr(params)
    snr_2 = like.optimal_snr(dict(params, luminosity_distance=2.0 * params["luminosity_distance"]))

    assert snr_1 > 10.0
    assert abs(snr_1 / snr_2 - 2.0) < 1e-12
