"""Stage 2 (and Stage 4 hook): Full IMR frequency-domain waveform generation & detector projection."""

from __future__ import annotations

import numpy as np
import lal
import lalsimulation as lalsim

from gw_tgr.detector import DetectorGeometry

MSUN_SI = lal.MSUN_SI
MPC_SI = 1e6 * lal.PC_SI


def chirp_mass_q_to_component_masses(chirp_mass: float, mass_ratio: float) -> tuple[float, float]:
    """Convert detector-frame (M_c, q = m2/m1 <= 1) to component masses (m1, m2) in M_sun."""
    m1 = chirp_mass * (1.0 + mass_ratio) ** 0.2 * mass_ratio ** (-0.6)
    m2 = mass_ratio * m1
    return float(m1), float(m2)


def generate_fd_polarizations(
    freqs: np.ndarray,
    chirp_mass: float,
    mass_ratio: float,
    chi_1z: float,
    chi_2z: float,
    luminosity_distance: float,
    iota: float,
    phi_c: float = 0.0,
    f_min: float = 20.0,
    f_max: float = 1024.0,
    f_ref: float = 20.0,
    approximant: str = "IMRPhenomD",
) -> tuple[np.ndarray, np.ndarray]:
    """Generate aligned-spin IMR frequency-domain polarizations (h_+(f), h_x(f)) on `freqs`."""
    m1, m2 = chirp_mass_q_to_component_masses(chirp_mass, mass_ratio)
    delta_f = float(freqs[1] - freqs[0])
    approx_enum = lalsim.GetApproximantFromString(approximant)

    hp_lal, hc_lal = lalsim.SimInspiralChooseFDWaveform(
        m1 * MSUN_SI,
        m2 * MSUN_SI,
        0.0, 0.0, float(chi_1z),
        0.0, 0.0, float(chi_2z),
        float(luminosity_distance) * MPC_SI,
        float(iota),
        float(phi_c),
        0.0,  # longAscNodes
        0.0,  # eccentricity
        0.0,  # meanPerAno
        delta_f,
        float(f_min),
        float(f_max),
        float(f_ref),
        None,
        approx_enum,
    )

    hp = np.zeros(len(freqs), dtype=np.complex128)
    hc = np.zeros(len(freqs), dtype=np.complex128)
    n_copy = min(len(freqs), hp_lal.data.length)
    hp[:n_copy] = hp_lal.data.data[:n_copy]
    hc[:n_copy] = hc_lal.data.data[:n_copy]
    return hp, hc


def project_to_detector(
    hp: np.ndarray,
    hc: np.ndarray,
    freqs: np.ndarray,
    detector: DetectorGeometry,
    ra: float,
    dec: float,
    psi: float,
    geocent_time: float,
    t_start: float,
) -> np.ndarray:
    """Project (h_+, h_x) onto a detector including antenna pattern and Earth-rotation time shift."""
    f_plus, f_cross = detector.antenna_pattern(ra, dec, psi, geocent_time)
    dt_geo = detector.time_delay_from_earth_center(ra, dec, geocent_time)
    dt_total = (geocent_time + dt_geo) - t_start
    phase_shift = np.exp(-2j * np.pi * freqs * dt_total)
    return (f_plus * hp + f_cross * hc) * phase_shift
