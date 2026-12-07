"""Unit tests verifying custom detector geometry against LALSuite (< 1e-12) and PyCBC."""

import numpy as np
import pytest
import lal
from pycbc.detector import Detector as PyCBCDetector

from gw_tgr.detector import DetectorGeometry


@pytest.mark.parametrize("ifo", ["H1", "L1", "V1"])
def test_antenna_pattern_and_time_delay_vs_pycbc_and_lal(ifo):
    custom_det = DetectorGeometry(ifo)
    pycbc_det = PyCBCDetector(ifo)

    rng = np.random.default_rng(42)
    gps_times = [1126259462.4, 1135136350.6, 1186741861.5]

    for gps in gps_times:
        gmst_lal = lal.GreenwichMeanSiderealTime(gps)
        gmst_pycbc = pycbc_det.gmst_estimate(gps)

        for _ in range(5):
            ra = rng.uniform(0.0, 2.0 * np.pi)
            dec = np.arcsin(rng.uniform(-1.0, 1.0))
            psi = rng.uniform(0.0, np.pi)

            # 1. Machine-precision check vs. LALSuite (< 1e-12)
            fp_l, fc_l = custom_det.antenna_pattern(ra, dec, psi, gps)
            fp_lal, fc_lal = lal.ComputeDetAMResponse(custom_det.response, ra, dec, psi, gmst_lal)
            dt_l = custom_det.time_delay_from_earth_center(ra, dec, gps)
            dt_lal = lal.TimeDelayFromEarthCenter(custom_det.location, ra, dec, gps)

            assert abs(fp_l - fp_lal) < 1e-12
            assert abs(fc_l - fc_lal) < 1e-12
            assert abs(dt_l - dt_lal) < 1e-12

            # 2. Cross-check vs. PyCBC (LAL CachedDetectors response is REAL4 ~1e-7 vs PyCBC float64)
            fp_p, fc_p = custom_det.antenna_pattern(ra, dec, psi, gps, gmst=gmst_pycbc)
            fp_ref, fc_ref = pycbc_det.antenna_pattern(ra, dec, psi, gps)
            dt_p = custom_det.time_delay_from_earth_center(ra, dec, gps, gmst=gmst_pycbc)
            dt_ref = pycbc_det.time_delay_from_earth_center(ra, dec, gps)

            assert abs(fp_p - fp_ref) < 1e-6
            assert abs(fc_p - fc_ref) < 1e-6
            assert abs(dt_p - dt_ref) < 1e-10
