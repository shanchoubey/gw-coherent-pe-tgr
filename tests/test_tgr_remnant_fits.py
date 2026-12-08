"""Unit tests for NR remnant fits, Kerr ISCO frequency, and TIGER GR limit."""

import numpy as np
from gw_tgr.tgr import nr_remnant_final_mass_spin, kerr_isco_frequency
from gw_tgr.waveforms import generate_fd_polarizations


def test_equal_mass_nonspinning_remnant():
    m_f, a_f = nr_remnant_final_mass_spin(0.5, 0.5, 0.0, 0.0)
    assert abs(float(m_f) - 0.9516) < 2e-4, f"Unexpected M_f/M: {m_f}"
    assert abs(float(a_f) - 0.6865) < 2e-4, f"Unexpected a_f: {a_f}"


def test_gw150914_kerr_isco_frequency():
    f_cut = kerr_isco_frequency(67.5, 0.68)
    assert 125.0 < f_cut < 140.0, f"Unexpected GW150914 f_ISCO: {f_cut}"


def test_tiger_reduces_to_gr_at_zero():
    freqs = np.fft.rfftfreq(4 * 2048, d=1.0 / 2048.0)
    hp_gr, hc_gr = generate_fd_polarizations(
        freqs, 9.7, 0.6, 0.1, 0.1, 440.0, 0.5, phi_c=0.0, pn_order=None, delta_phi_k=0.0
    )
    hp_0, hc_0 = generate_fd_polarizations(
        freqs, 9.7, 0.6, 0.1, 0.1, 440.0, 0.5, phi_c=0.0, pn_order=3, delta_phi_k=0.0
    )
    assert np.allclose(hp_gr, hp_0, atol=0.0, rtol=0.0)
    assert np.allclose(hc_gr, hc_0, atol=0.0, rtol=0.0)
