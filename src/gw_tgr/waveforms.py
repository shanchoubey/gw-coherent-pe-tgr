"""Stages 2 & 4: Full IMR frequency-domain waveform generation, ppE/TIGER phase deviations & projection."""

from __future__ import annotations

import numpy as np
import lal
import lalsimulation as lalsim

from gw_tgr.detector import DetectorGeometry

MSUN_SI = lal.MSUN_SI
MPC_SI = 1e6 * lal.PC_SI
MTSUN_SI = lal.MTSUN_SI  # G * M_sun / c^3 [s]

_PN_GR_COEFFS = {
    0: 1.0,            # 0PN quadrupole flux
    3: -16.0 * np.pi,  # 1.5PN tail term
}


def chirp_mass_q_to_component_masses(chirp_mass, mass_ratio):
    """Convert detector-frame (M_c, q = m2/m1 <= 1) to component masses (m1, m2) in M_sun."""
    m1 = chirp_mass * (1.0 + mass_ratio) ** 0.2 * mass_ratio ** (-0.6)
    m2 = mass_ratio * m1
    return m1, m2


def tiger_phase_deviation(
    freqs: np.ndarray,
    chirp_mass: float,
    total_mass: float,
    pn_order: int,
    delta_phi_k: float,
) -> np.ndarray:
    """Compute tapered TIGER/ppE inspiral phase deviation delta_Psi_k(f)."""
    if delta_phi_k == 0.0:
        return np.zeros_like(freqs, dtype=np.float64)
    if pn_order not in _PN_GR_COEFFS:
        raise ValueError(f"Unsupported PN order k={pn_order}. Supported: {list(_PN_GR_COEFFS)}")

    phi_k_gr = _PN_GR_COEFFS[pn_order]
    mc_sec = float(chirp_mass) * MTSUN_SI
    mtot_sec = float(total_mass) * MTSUN_SI

    # Smooth taper to zero at IMRPhenomD inspiral-to-intermediate transition (G M f / c^3 = 0.018)
    f_trans = 0.018 / mtot_sec
    df_taper = 0.15 * f_trans

    dpsi = np.zeros_like(freqs, dtype=np.float64)
    pos = freqs > 0.0
    f = freqs[pos]
    taper = 0.5 * (1.0 - np.tanh((f - f_trans) / df_taper))
    dpsi[pos] = (
        (3.0 / (128.0 * (np.pi * mc_sec * f) ** (5.0 / 3.0)))
        * phi_k_gr
        * float(delta_phi_k)
        * (np.pi * mtot_sec * f) ** (pn_order / 3.0)
        * taper
    )
    return dpsi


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
    pn_order: int | None = None,
    delta_phi_k: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate aligned-spin IMR polarizations (h_+(f), h_x(f)), with optional TIGER phase shift."""
    m1, m2 = chirp_mass_q_to_component_masses(float(chirp_mass), float(mass_ratio))
    delta_f = float(freqs[1] - freqs[0])
    approx_enum = lalsim.GetApproximantFromString(approximant)

    hp_lal, hc_lal = lalsim.SimInspiralChooseFDWaveform(
        float(m1) * MSUN_SI,
        float(m2) * MSUN_SI,
        0.0, 0.0, float(chi_1z),
        0.0, 0.0, float(chi_2z),
        float(luminosity_distance) * MPC_SI,
        float(iota),
        float(phi_c),
        0.0, 0.0, 0.0,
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

    if pn_order is not None and delta_phi_k != 0.0:
        dpsi = tiger_phase_deviation(freqs, chirp_mass, m1 + m2, pn_order, delta_phi_k)
        factor = np.exp(1j * dpsi)
        hp *= factor
        hc *= factor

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
