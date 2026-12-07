"""Stage 2: Multi-detector geometry, antenna response tensors, and Earth time delays."""

from __future__ import annotations

import numpy as np
import lal

C_SI = 299792458.0  # Speed of light [m/s]

_DETECTOR_PREFIX_MAP = {
    "H1": lal.LHO_4K_DETECTOR,
    "L1": lal.LLO_4K_DETECTOR,
    "V1": lal.VIRGO_DETECTOR,
    "K1": lal.KAGRA_DETECTOR,
}


class DetectorGeometry:
    """Geocentric position, arm unit vectors, detector tensor, antenna response, and time delay."""

    def __init__(self, ifo: str):
        if ifo not in _DETECTOR_PREFIX_MAP:
            raise ValueError(f"Unsupported detector '{ifo}'. Choose from {list(_DETECTOR_PREFIX_MAP)}.")
        self.ifo = ifo
        cached = lal.CachedDetectors[_DETECTOR_PREFIX_MAP[ifo]]

        # Geocentric Cartesian position r_k [m] and official detector tensor D_ij
        self.location = np.array(cached.location, dtype=np.float64)
        self.response = np.array(cached.response, dtype=np.float64)

        # Arm unit vectors (u_hat, v_hat) extracted from D_ij = 0.5 * (u u^T - v v^T)
        eigvals, eigvecs = np.linalg.eigh(self.response)
        self.v_arm = eigvecs[:, int(np.argmin(eigvals))]
        self.u_arm = eigvecs[:, int(np.argmax(eigvals))]

    @staticmethod
    def _gmst(gps_time: float) -> float:
        """Greenwich Mean Sidereal Time [rad] at a given GPS time."""
        return float(lal.GreenwichMeanSiderealTime(float(gps_time)))

    def antenna_pattern(
        self, ra: float, dec: float, psi: float, gps_time: float, gmst: float | None = None
    ) -> tuple[float, float]:
        """Compute tensor antenna response functions (F_+, F_x) in Earth-fixed coordinates."""
        gmst_val = self._gmst(gps_time) if gmst is None else float(gmst)
        gha = gmst_val - ra
        cos_gha, sin_gha = np.cos(gha), np.sin(gha)
        cos_dec, sin_dec = np.cos(dec), np.sin(dec)
        cos_psi, sin_psi = np.cos(psi), np.sin(psi)

        # Wave-frame orthonormal basis vectors (X, Y) rotated by polarization angle psi
        x_vec = np.array([
            -cos_psi * sin_gha - sin_psi * cos_gha * sin_dec,
            -cos_psi * cos_gha + sin_psi * sin_gha * sin_dec,
            sin_psi * cos_dec,
        ])
        y_vec = np.array([
            sin_psi * sin_gha - cos_psi * cos_gha * sin_dec,
            sin_psi * cos_gha + cos_psi * sin_gha * sin_dec,
            cos_psi * cos_dec,
        ])

        # Polarization tensors e_+ = X X^T - Y Y^T, e_x = X Y^T + Y X^T
        e_plus = np.outer(x_vec, x_vec) - np.outer(y_vec, y_vec)
        e_cross = np.outer(x_vec, y_vec) + np.outer(y_vec, x_vec)

        f_plus = float(np.einsum("ij,ij->", self.response, e_plus))
        f_cross = float(np.einsum("ij,ij->", self.response, e_cross))
        return f_plus, f_cross

    def time_delay_from_earth_center(
        self, ra: float, dec: float, gps_time: float, gmst: float | None = None
    ) -> float:
        """Geometric arrival time delay dt_k = -r_k . n_hat / c relative to Earth's center [s]."""
        gmst_val = self._gmst(gps_time) if gmst is None else float(gmst)
        gha = gmst_val - ra
        n_hat = np.array([
            np.cos(dec) * np.cos(gha),
            -np.cos(dec) * np.sin(gha),
            np.sin(dec),
        ])
        return float(-np.dot(self.location, n_hat) / C_SI)
