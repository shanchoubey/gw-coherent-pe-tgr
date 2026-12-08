# gw-coherent-pe-tgr

**Coherent Multi-Detector Bayesian Parameter Estimation, Strong-Field Tests of General Relativity, and Amortized Neural Posterior Estimation on Real LIGO--Virgo Data**

[[https://github.com/shanchoubey26-debug/gw-coherent-pe-tgr/actions/workflows/ci.yml/badge.svg]](https://github.com/shanchoubey26-debug/gw-coherent-pe-tgr/actions/workflows/ci.yml)

## Overview

`gw-coherent-pe-tgr` is a modular, config-driven scientific Python package implementing an end-to-end gravitational-wave (GW) inference and strong-field General Relativity (GR) testing pipeline on real LIGO--Virgo--KAGRA (LVK) open strain data (GWOSC):

- **Stage 1 -- Real LVK Data & Noise Diagnostics (`data.py`):** Cached GWOSC HDF5 ingestion, median-Welch PSD estimation (Tukey windowing, ln(2) bias correction), whitening, constant-Q spectrograms, and off-source Fourier-mode Gaussianity KS tests.
- **Stage 2 -- Coherent Likelihood Engine (`detector.py`, `waveforms.py`, `likelihood.py`):** Multi-detector antenna response tensors (F+, Fx), Earth-rotation arrival delays, `IMRPhenomD` frequency-domain waveforms, coherent Whittle log-likelihood, and overflow-safe Bessel-I0 analytical phase marginalization validated against **LALSuite** (< 1e-12), **PyCBC**, quadrature (< 1e-8), and **Bilby** (< 1e-6).
- **Stage 3 -- Bayesian PE & Fisher Audit (`inference.py`, `plotting.py`):** Full 10D `dynesty` Nested Sampling + `emcee` MCMC on **GW150914**, **GW151226**, and **GW170814**, 2-detector vs. 3-detector Mollweide sky localization, and a quantitative Fisher Matrix vs. Bayesian posterior Jensen--Shannon divergence (JSD) audit.
- **Stage 4 -- Strong-Field Tests of GR (`tgr.py`):** Inspiral--Merger--Ringdown (IMR) consistency test on **GW150914** (f_cut ~ 132 Hz, induced-prior reweighted contours) and parameterized 1.5PN phase tests (TIGER/ppE) on **GW151226** with nested-sampling Bayes factors cross-checked via the Savage--Dickey density ratio.
- **Stage 5 -- Amortized Neural Posterior Estimation (`sbi_npe.py`):** Truncated SVD reduced-order strain compression (K=128, mismatch < 1e-4) + pure-PyTorch Conditional Normalizing Flow with exact on-the-fly CN(0, I) SVD noise augmentation, validated via 500-injection P--P calibration and zero-shot real-GW150914 inference.

## Key Quantitative Results

| Benchmark | Metric | Result |
| :--- | :--- | :--- |
| **GW150914 Noise Audit** | Off-source whitened mode std (H1 / L1) | `0.988-1.006` (Gaussian N(0,1)) |
| **Likelihood Validation** | Custom vs. Bilby (`GravitationalWaveTransient`) | `< 1e-6` (rel. err < 1e-9) |
| **GW151226 Real PE** | Detector-frame M_c, M_tot, chi_eff | `9.64 M_sun`, `23.3 M_sun`, `+0.145` |
| **Fisher Breakdown Audit** | JSD(cos iota): GW150914 vs. GW151226 | `0.28 bits` -> `0.91 bits` |
| **GW170814 Sky Map** | 90% credible sky area: H1+L1 -> H1+L1+V1 | `285.2 deg^2` -> `45.8 deg^2` (>6x reduction) |
| **TIGER 1.5PN Test** | Real GW151226 vs. Non-GR injection (dphi_3=0.5) | ln B < 0 (GR) vs. recovered `0.500`, ln B = `+85.14` |
| **PyTorch SVD-NPE** | P--P KS p-values (500 injections) & inference speed | p in `[0.21, 0.67]`; `0.24 s` for 10,000 samples |

## Quickstart & Reproduction

    mamba env create -f environment.yml
    mamba activate gw-tgr
    pip install "numpy<2" torch
    pip install --no-deps -e .
    pytest
    python scripts/01_fetch_and_inspect.py --config configs/gw150914.yaml
    python scripts/02_run_pe_benchmark.py --config configs/gw150914.yaml --mode real --nlive 300
    python scripts/02_run_pe_benchmark.py --config configs/gw151226.yaml --mode real --nlive 300 --no-emcee
    python scripts/02_run_pe_benchmark.py --config configs/gw170814.yaml --mode sky --nlive 250
    python scripts/03_run_imr_test.py --config configs/gw150914.yaml --nlive 250
    python scripts/04_run_tiger_bayes_factor.py --config configs/gw151226.yaml --pn-order 3 --nlive 250
    python scripts/05_train_and_eval_npe.py --config configs/gw150914.yaml
