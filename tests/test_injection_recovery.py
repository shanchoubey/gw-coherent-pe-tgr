"""Fast end-to-end unit tests for PriorSpec consistency and peak-likelihood injection recovery."""

import numpy as np
from gw_tgr import load_config
from gw_tgr.inference import PriorSpec, PARAM_NAMES
from test_likelihood import _make_synthetic_dataset
from gw_tgr.likelihood import CoherentLikelihood


def test_prior_transform_within_bounds():
    cfg = load_config("configs/gw150914.yaml")
    prior = PriorSpec(cfg)
    rng = np.random.default_rng(123)

    for _ in range(50):
        u = rng.uniform(0.01, 0.99, size=len(PARAM_NAMES))
        theta = prior.prior_transform(u)
        assert np.isfinite(prior.log_prior(theta)), "Prior transform produced out-of-bounds sample"


def test_likelihood_peaks_at_injected_truth():
    custom_data, _, _, truth, _ = _make_synthetic_dataset()
    like = CoherentLikelihood(custom_data, phase_marginalization=True)

    ll_true = like.log_likelihood_ratio(truth)
    ll_shifted_mc = like.log_likelihood_ratio(dict(truth, chirp_mass=truth["chirp_mass"] + 1.5))
    ll_shifted_tc = like.log_likelihood_ratio(dict(truth, geocent_time=truth["geocent_time"] + 0.01))

    assert ll_true > ll_shifted_mc + 20.0
    assert ll_true > ll_shifted_tc + 20.0
