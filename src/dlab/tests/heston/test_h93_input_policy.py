"""Input policy of the Heston-93 utilities (Phase 8 contract §5.2 H93-G13; §0.2 D-inf, bools; §0.5 R1).

``log_return_cumulants`` and ``log_return_density`` need Q-labelled parameters (a "P" HestonParams raises naming
params), refuse ±inf and NaN in their scalar contract terms (T, r, q, radius, quad_tol), refuse bools wherever a
number is required, need integer counts (n ≥ 1, n_fft, max_nodes) and follow R1 for the density over x (NaN in x
propagates per cell; ±inf in x raises naming x).

Sources: Phase 8 contract §0.2 (D-inf), §0.5 (R1 scope), §5.1, §5.2 H93-G13.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.models import heston as H

T = 0.5
P = H.HESTON93_TABLE1


class _Duck:
    def __init__(self, measure):
        self.kappa, self.theta, self.xi, self.rho, self.v0 = 2.0, 0.01, 0.1, 0.0, 0.01
        self.measure = measure


@pytest.mark.parametrize("fn", ("cumulants", "density"))
def test_p_labelled_params_raise_naming_params(fn):
    p_params = P.to_p(0.5, provenance="test")
    call = ((lambda p: H.log_return_cumulants(T, params=p)) if fn == "cumulants"
            else (lambda p: H.log_return_density(0.0, T, params=p)))
    for bad in (p_params, _Duck("P")):
        with pytest.raises(ValueError, match="params"):
            call(bad)
    with pytest.raises(ValueError, match="params"):
        call(None)
    assert np.isfinite(call(_Duck("Q-model:heston")).variance if fn == "cumulants"
                       else call(_Duck("Q-model:heston")).pdf)


@pytest.mark.parametrize("name", ("T", "r", "q"))
@pytest.mark.parametrize("bad", (np.inf, -np.inf, np.nan, True, "0.5", np.array([0.5, 0.5])))
def test_scalar_terms_refuse_inf_nan_bools_and_arrays(name, bad):
    kw = {"T": T, "r": 0.0, "q": 0.0}
    kw[name] = bad
    with pytest.raises(ValueError, match=name):
        H.log_return_cumulants(kw.pop("T"), params=P, **kw)
    kw = {"T": T, "r": 0.0, "q": 0.0}
    kw[name] = bad
    with pytest.raises(ValueError, match=name):
        H.log_return_density(0.0, kw.pop("T"), params=P, **kw)


@pytest.mark.parametrize("bad", (0.0, -0.5))
def test_nonpositive_maturity_raises(bad):
    with pytest.raises(ValueError, match="T"):
        H.log_return_cumulants(bad, params=P)
    with pytest.raises(ValueError, match="T"):
        H.log_return_density(0.0, bad, params=P)


@pytest.mark.parametrize("bad", (0, -1, 1.0, 2.5, True, None, "4"))
def test_n_must_be_an_integer_at_least_one(bad):
    with pytest.raises(ValueError, match="n"):
        H.log_return_cumulants(T, params=P, n=bad)


@pytest.mark.parametrize("kw", ({"n_fft": 8, "n": 4}, {"n_fft": 256.0}, {"n_fft": True}, {"n_fft": 2}))
def test_n_fft_must_be_an_integer_above_twice_n(kw):
    with pytest.raises(ValueError, match="n_fft"):
        H.log_return_cumulants(T, params=P, **kw)


@pytest.mark.parametrize("bad", (0.0, -0.5, np.inf, np.nan, True))
def test_radius_must_be_finite_and_positive(bad):
    with pytest.raises(ValueError, match="radius"):
        H.log_return_cumulants(T, params=P, radius=bad)


@pytest.mark.parametrize("bad", (np.inf, -np.inf))
def test_density_refuses_infinite_x(bad):
    with pytest.raises(ValueError, match="x"):
        H.log_return_density(np.array([0.0, bad]), T, params=P)


def test_density_refuses_bool_and_text_x():
    with pytest.raises(ValueError, match="x"):
        H.log_return_density(True, T, params=P)
    with pytest.raises(ValueError, match="x"):
        H.log_return_density(np.array([True, False]), T, params=P)
    with pytest.raises(ValueError, match="x"):
        H.log_return_density("0.1", T, params=P)


@pytest.mark.parametrize("kw,name", (({"quad_tol": 0.0}, "quad_tol"), ({"quad_tol": -1e-12}, "quad_tol"),
                                     ({"quad_tol": np.nan}, "quad_tol"), ({"quad_tol": True}, "quad_tol"),
                                     ({"max_nodes": 100.0}, "max_nodes"), ({"max_nodes": 0}, "max_nodes"),
                                     ({"max_nodes": True}, "max_nodes")))
def test_density_controls_are_validated(kw, name):
    with pytest.raises(ValueError, match=name):
        H.log_return_density(0.0, T, params=P, **kw)


def test_nan_x_propagates_per_cell():
    res = H.log_return_density(np.array([np.nan, 0.0]), T, params=P)
    assert np.isnan(res.pdf[0]) and np.isfinite(res.pdf[1])
    s = H.log_return_density(np.nan, T, params=P)
    assert isinstance(s.pdf, float) and np.isnan(s.pdf) and s.diagnostics["code"] == "nan_input"


def test_n_too_large_for_n_fft_names_both_arguments():
    """Regression R3-HV-06: n = 200 with the default n_fft 256 is the caller's n; the message names n and n_fft."""
    with pytest.raises(ValueError, match=r"n = 200.*n_fft"):
        H.log_return_cumulants(0.5, params=H.HESTON93_TABLE1, n=200)
