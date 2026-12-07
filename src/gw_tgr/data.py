"""Stage 1: Real LVK data ingestion, Welch PSD estimation, whitening, and noise diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.signal.windows import tukey
from scipy.stats import kstest
from gwpy.timeseries import TimeSeries
from gwpy.frequencyseries import FrequencySeries


@dataclass
class DetectorData:
    """Container for a single interferometer's time- and frequency-domain data."""

    ifo: str
    t_merger: float
    t_start: float
    duration: float
    sample_rate: float
    dt: float
    strain_ts: TimeSeries
    offsource_ts: TimeSeries
    freqs: np.ndarray
    strain_fd: np.ndarray
    psd: np.ndarray
    psd_fs: FrequencySeries
    window: np.ndarray
    window_norm: float


def _fetch_or_load(ifo: str, start: float, end: float, sample_rate: int, cache_path: Path) -> TimeSeries:
    """Fetch open GWOSC strain data (4096 Hz native), resample, and cache locally as HDF5."""
    if cache_path.exists():
        return TimeSeries.read(cache_path, format="hdf5")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    ts = TimeSeries.fetch_open_data(ifo, start, end, cache=True)
    if int(round(ts.sample_rate.value)) != int(sample_rate):
        ts = ts.resample(sample_rate)
    ts.write(cache_path, format="hdf5", overwrite=True)
    return ts


def fetch_detector_data(cfg: dict, ifo: str, cache_dir: str | Path = "data") -> DetectorData:
    """Fetch analysis + off-source segments, estimate median-Welch PSD, and compute windowed FFT."""
    event = cfg["event_name"]
    t_merger = float(cfg["gps_time"])
    duration = float(cfg["duration"])
    post_trigger = float(cfg["post_trigger_duration"])
    sample_rate = int(cfg["sample_rate"])
    psd_duration = float(cfg["psd_duration"])
    psd_offset = float(cfg["psd_offset"])
    roll_off = float(cfg["tukey_roll_off"])

    t_end = t_merger + post_trigger
    t_start = t_end - duration

    psd_end = t_start - psd_offset
    psd_start = psd_end - psd_duration

    cache_dir = Path(cache_dir)
    analysis_path = cache_dir / f"{event}_{ifo}_analysis_{int(duration)}s.hdf5"
    offsource_path = cache_dir / f"{event}_{ifo}_offsource_{int(psd_duration)}s.hdf5"

    strain_ts = _fetch_or_load(ifo, t_start, t_end, sample_rate, analysis_path)
    offsource_ts = _fetch_or_load(ifo, psd_start, psd_end, sample_rate, offsource_path)

    # Tukey alpha is the fraction of BOTH tapered ends combined: 2 * roll_off / duration
    alpha = 2.0 * roll_off / duration

    # Median-Welch PSD (gwpy automatically corrects the ln(2) median bias)
    psd_fs = offsource_ts.psd(
        fftlength=duration,
        overlap=duration / 2.0,
        window=("tukey", alpha),
        method="median",
    )

    n_samples = len(strain_ts)
    dt = 1.0 / sample_rate
    window = tukey(n_samples, alpha=alpha)
    window_norm = float(np.mean(window**2))

    # One-sided windowed FFT matching continuous Fourier transform convention
    strain_fd = np.fft.rfft(strain_ts.value * window) * dt
    freqs = np.fft.rfftfreq(n_samples, d=dt)

    # Ensure PSD aligns with FFT frequency grid
    psd_vals = np.interp(freqs, psd_fs.frequencies.value, psd_fs.value)

    return DetectorData(
        ifo=ifo,
        t_merger=t_merger,
        t_start=t_start,
        duration=duration,
        sample_rate=float(sample_rate),
        dt=dt,
        strain_ts=strain_ts,
        offsource_ts=offsource_ts,
        freqs=freqs,
        strain_fd=strain_fd,
        psd=psd_vals,
        psd_fs=psd_fs,
        window=window,
        window_norm=window_norm,
    )


def load_event_data(cfg: dict, cache_dir: str | Path = "data") -> dict[str, DetectorData]:
    """Load DetectorData for all interferometers listed in an event config."""
    return {ifo: fetch_detector_data(cfg, ifo, cache_dir=cache_dir) for ifo in cfg["detectors"]}


def whiten_and_bandpass(
    det: DetectorData,
    f_low: float = 30.0,
    f_high: float = 350.0,
    f_min_whiten: float = 15.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Whiten strain into unit-variance sigma units and zero-phase bandpass to [f_low, f_high] Hz."""
    mask = (det.freqs >= f_min_whiten) & (det.psd > 0)
    d_white_fd = np.zeros_like(det.strain_fd, dtype=np.complex128)
    d_white_fd[mask] = det.strain_fd[mask] / np.sqrt(det.psd[mask] / (2.0 * det.dt))

    n_samples = len(det.strain_ts)
    d_white_td = np.fft.irfft(d_white_fd, n=n_samples) / det.dt

    sos = butter(4, [f_low, f_high], btype="bandpass", fs=det.sample_rate, output="sos")
    d_bp = sosfiltfilt(sos, d_white_td)

    times_rel = det.strain_ts.times.value - det.t_merger
    return times_rel, d_bp


def gaussianity_audit(
    det: DetectorData,
    f_low: float = 30.0,
    f_high: float = 512.0,
    max_chunks: int = 32,
) -> dict:
    """Check whether whitened off-source Fourier modes follow N(0, 1) via a KS test."""
    n_chunk = len(det.window)
    raw = det.offsource_ts.value
    n_available = len(raw) // n_chunk
    n_use = min(n_available, max_chunks)

    band = (det.freqs >= f_low) & (det.freqs <= f_high) & (det.psd > 0)
    scale = np.sqrt(det.window_norm * det.duration * det.psd[band] / 4.0)

    re_list, im_list = [], []
    for i in range(n_use):
        seg = raw[i * n_chunk : (i + 1) * n_chunk]
        fd = np.fft.rfft(seg * det.window) * det.dt
        z = fd[band] / scale
        re_list.append(z.real)
        im_list.append(z.imag)

    re_vals = np.concatenate(re_list)
    im_vals = np.concatenate(im_list)

    ks_re = kstest(re_vals, "norm")
    ks_im = kstest(im_vals, "norm")

    return {
        "real": re_vals,
        "imag": im_vals,
        "ks_stat_re": float(ks_re.statistic),
        "p_val_re": float(ks_re.pvalue),
        "ks_stat_im": float(ks_im.statistic),
        "p_val_im": float(ks_im.pvalue),
        "std_re": float(np.std(re_vals)),
        "std_im": float(np.std(im_vals)),
        "n_chunks": n_use,
    }
