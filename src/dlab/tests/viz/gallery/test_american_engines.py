"""Tests for the M04 gallery chart ``american_engines`` (dlab.viz._gallery.american_engines).

Goldens, independent of the code under test: the European put by the Black-Scholes formula written here with
scipy's normal CDF; the American put by a CRR lattice written here in numpy (backward induction with the
early-exercise max, odd / even step average), which shares no code with ``dlab.models.binomial``.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import norm

from dlab.core.result import validate_measure
from dlab.tests._helpers import assert_close, assert_mc_within
from dlab.viz._gallery.american_engines import (
    GlAmericanEnginesData, gl_american_engines_data, plot_gl_american_engines,
)


def _bs_put(S, K, T, r, q, sigma):
    S = np.asarray(S, dtype=float)
    sd = sigma * math.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / sd
    return K * math.exp(-r * T) * norm.cdf(-(d1 - sd)) - S * math.exp(-q * T) * norm.cdf(-d1)


def _crr_american_put(S, K, T, r, q, sigma, n):
    """Plain CRR American put (u = e^{sigma sqrt(dt)}), one spot."""
    dt = T / n
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    p = (math.exp((r - q) * dt) - d) / (u - d)
    disc = math.exp(-r * dt)
    j = np.arange(n + 1)
    v = np.maximum(K - S * u ** (n - 2 * j), 0.0)
    for k in range(n - 1, -1, -1):
        j = np.arange(k + 1)
        v = disc * (p * v[:-1] + (1.0 - p) * v[1:])
        v = np.maximum(v, K - S * u ** (k - 2 * j))
    return float(v[0])


def _crr_avg(S, K, T, r, q, sigma, n):
    return 0.5 * (_crr_american_put(S, K, T, r, q, sigma, n) + _crr_american_put(S, K, T, r, q, sigma, n + 1))


@pytest.fixture(scope="module")
def d() -> GlAmericanEnginesData:
    return gl_american_engines_data()


def test_measures_units_and_shapes(d):
    n = d.spots.size
    assert n == 9 and d.value.shape == (len(d.engines), n) == d.error.shape == d.premium.shape
    assert d.engines == ("crr", "fd_projection", "fd_psor", "baw", "bjs", "bjs2002", "lsm")
    assert set(d.measures["value"]) == {"Q", "Q-model:lsm"}
    assert d.measures["reference"] == ("Q",) and d.measures["lsm_stderr"] == ("Q-model:lsm",)
    for labels in d.measures.values():
        for lab in labels:
            validate_measure(lab)
    for name in ("spots", "value", "premium", "error", "reference", "european", "lsm_stderr", "run_time", "K"):
        assert d.units[name]
    assert not d.value.flags.writeable
    assert_close(d.spots, 100.0 * np.linspace(0.7, 1.3, 9), rtol=1e-14)


def test_european_matches_closed_form(d):
    assert_close(d.european, _bs_put(d.spots, d.K, d.T, d.r, d.q, d.sigma), rtol=1e-12, atol=1e-12,
                 label="Black-Scholes put")


def test_reference_matches_independent_lattice(d):
    want = np.array([_crr_avg(s, d.K, d.T, d.r, d.q, d.sigma, 400) for s in d.spots])
    # an independent 400/401-step lattice is within ~3e-3 of the 2000/2001-step reference
    assert_close(d.reference, want, atol=4e-3, label="reference vs independent CRR")
    want_fine = _crr_avg(d.spots[4], d.K, d.T, d.r, d.q, d.sigma, 2000)
    assert_close(d.reference[4], want_fine, atol=1e-9, label="reference at S = K, same step counts")


def test_engines_agree_with_the_reference(d):
    i = {e: k for k, e in enumerate(d.engines)}
    for eng in ("crr", "fd_projection", "fd_psor"):          # convergent numerical schemes
        assert_close(d.value[i[eng]], d.reference, atol=0.02, label=eng)
    for eng in ("baw", "bjs", "bjs2002"):                    # analytic approximations: about 0.1 at sigma 0.3
        assert_close(d.value[i[eng]], d.reference, atol=0.2, label=eng)
    # BJS 1993 is a lower bound (flat exercise boundary), 2002 improves on it
    assert np.all(d.value[i["bjs"]] <= d.reference + 1e-3)
    assert np.all(d.value[i["bjs2002"]] >= d.value[i["bjs"]] - 1e-12)
    # LSM: out-of-sample, low-biased by about 0.006-0.009 at 50 dates (lsm docstring): floor 0.01
    assert_mc_within(d.value[i["lsm"]], d.lsm_stderr, d.reference, n_tests=d.spots.size, abs_floor=0.01,
                     label="LSM vs reference")
    assert_close(d.error, d.value - d.reference, atol=1e-15)
    assert_close(d.max_abs_error, np.max(np.abs(d.error), axis=1), atol=1e-15)


def test_premium_is_american_minus_european(d):
    assert_close(d.premium, d.value - d.european, atol=1e-15)
    assert np.all(d.reference - d.european > 0.0)             # r > 0: early exercise of the put has value
    assert np.all(d.reference >= np.maximum(d.K - d.spots, 0.0) - 1e-12)


def test_no_premium_when_rates_are_zero():
    # r = 0, q = 0: never optimal to exercise a put early, so every engine is the European price
    z = gl_american_engines_data(r=0.0, spots=(90.0, 100.0, 110.0), lsm_paths=500, reference_steps=600)
    eu = _bs_put(z.spots, 100.0, 1.0, 0.0, 0.0, 0.3)
    assert_close(z.reference, eu, atol=5e-3)
    i = {e: k for k, e in enumerate(z.engines)}
    for eng in ("baw", "bjs", "bjs2002"):
        assert_close(z.value[i[eng]], eu, atol=1e-6, label=eng)


def test_seed_reproducible_and_independent():
    kw = dict(spots=(90.0, 110.0), lsm_paths=300, reference_steps=600)
    a, b = gl_american_engines_data(seed=3, **kw), gl_american_engines_data(seed=3, **kw)
    assert_close(a.value, b.value, atol=1e-15, rtol=1e-15)
    assert_close(a.lsm_stderr, b.lsm_stderr, atol=1e-15, rtol=1e-15)
    c = gl_american_engines_data(seed=4, **kw)
    assert np.all(np.abs(c.value[-1] - a.value[-1]) > 1e-12)
    g = gl_american_engines_data(seed=np.random.default_rng(3), **kw)
    assert g.diagnostics["seed"] == "generator"


@pytest.mark.parametrize("kw", [{"K": 0.0}, {"T": -1.0}, {"sigma": 0.0}, {"r": float("nan")}, {"q": "x"},
                                {"spots": (100.0,)}, {"spots": (110.0, 100.0)}, {"spots": (-1.0, 100.0)},
                                {"lsm_paths": 10}, {"lsm_paths": 4000.0}, {"crr_steps": 5},
                                {"reference_steps": 100}, {"seed": -1}])
def test_invalid_input_raises(kw):
    with pytest.raises(ValueError):
        gl_american_engines_data(**kw)


def test_render(d):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plot_gl_american_engines(d)
    try:
        axes = fig.get_axes()
        assert len(axes) == 4
        for ax in axes:
            assert ax.get_xlabel() and ax.get_ylabel() and ax.get_title()
    finally:
        plt.close(fig)
