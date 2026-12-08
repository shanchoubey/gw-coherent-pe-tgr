"""Stage 2 & 4: Coherent multi-detector Whittle log-likelihood and analytical phase marginalization."""

from __future__ import annotations

import numpy as np
from scipy.special import ive

from gw_tgr.data import DetectorData
from gw_tgr.detector import DetectorGeometry
from gw_tgr.waveforms import generate_fd_polarizations, project_to_detector


def log_i0(x: float) -> float:
    """Overflow-safe evaluation of ln(I_0(x)) = x + ln(ive(0, x)) for x >= 0."""
    x = float(x)
    return x + float(np.log(ive(0, x)))


class CoherentLikelihood:
    """Coherent multi-detector frequency-domain Whittle log-likelihood engine."""

    def __init__(
        self,
        detectors_data: dict[str, DetectorData],
        f_min: float = 20.0,
        f_max: float = 1024.0,
        f_ref: float = 20.0,
        approximant: str = "IMRPhenomD",
        phase_marginalization: bool = True,
        pn_order: int | None = None,
    ):
        self.detectors_data = detectors_data
        self.ifos = list(detectors_data.keys())
        self.geometries = {ifo: DetectorGeometry(ifo) for ifo in self.ifos}
        self.f_min = float(f_min)
        self.f_max = float(f_max)
        self.f_ref = float(f_ref)
        self.approximant = approximant
        self.phase_marginalization = phase_marginalization
        self.pn_order = pn_order

        first = detectors_data[self.ifos[0]]
        self.freqs = first.freqs
        self.duration = first.duration
        self.masks = {}
        self.inv_psd = {}
        self.data_masked = {}

        for ifo, det in detectors_data.items():
            mask = (det.freqs >= self.f_min) & (det.freqs <= self.f_max) & (det.freqs > 0) & (det.psd > 0)
            self.masks[ifo] = mask
            self.inv_psd[ifo] = 4.0 / (det.duration * det.psd[mask])
            self.data_masked[ifo] = det.strain_fd[mask]

    def _compute_inner_products(self, params: dict) -> tuple[complex, float]:
        """Compute summed complex <d|h>_C and real <h|h> across the detector network."""
        phi_c = 0.0 if self.phase_marginalization else float(params.get("phi_c", 0.0))
        iota = float(params["iota"]) if "iota" in params else float(np.arccos(params["cos_iota"]))

        hp, hc = generate_fd_polarizations(
            freqs=self.freqs,
            chirp_mass=float(params["chirp_mass"]),
            mass_ratio=float(params["mass_ratio"]),
            chi_1z=float(params["chi_1z"]),
            chi_2z=float(params["chi_2z"]),
            luminosity_distance=float(params["luminosity_distance"]),
            iota=iota,
            phi_c=phi_c,
            f_min=min(self.f_min, 20.0),
            f_max=self.f_max,
            f_ref=self.f_ref,
            approximant=self.approximant,
            pn_order=self.pn_order,
            delta_phi_k=float(params.get("delta_phi_k", 0.0)),
        )

        ra = float(params["ra"])
        dec = float(params["dec"]) if "dec" in params else float(np.arcsin(params["sin_dec"]))
        psi = float(params["psi"])
        geocent_time = float(params["geocent_time"])

        d_inner_h_complex = 0.0 + 0.0j
        h_inner_h = 0.0

        for ifo in self.ifos:
            det = self.detectors_data[ifo]
            h_k = project_to_detector(
                hp, hc, self.freqs, self.geometries[ifo],
                ra=ra, dec=dec, psi=psi,
                geocent_time=geocent_time, t_start=det.t_start,
            )
            mask = self.masks[ifo]
            hk_m = h_k[mask]
            w = self.inv_psd[ifo]

            d_inner_h_complex += complex(np.sum(np.conj(self.data_masked[ifo]) * hk_m * w))
            h_inner_h += float(np.sum((hk_m.real**2 + hk_m.imag**2) * w))

        return d_inner_h_complex, h_inner_h

    def log_likelihood_ratio(self, params: dict) -> float:
        """Evaluate coherent log-likelihood ratio ln Lambda (phase-marginalized or exact)."""
        d_inner_h_c, h_inner_h = self._compute_inner_products(params)
        if self.phase_marginalization:
            return -0.5 * h_inner_h + log_i0(abs(d_inner_h_c))
        return float(d_inner_h_c.real - 0.5 * h_inner_h)

    def optimal_snr(self, params: dict) -> float:
        """Network optimal SNR sqrt(sum_k <h_k | h_k>)."""
        _, h_inner_h = self._compute_inner_products(params)
        return float(np.sqrt(max(h_inner_h, 0.0)))
