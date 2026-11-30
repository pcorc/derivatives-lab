"""Input policy of the Phase 7 Heston additions (contract §4.2 "input policy", §0.2 D-inf).

price_grid: +/-inf raises naming the argument; NaN propagates cell by cell (test_price_grid.py); bools
are refused where a number is required; kappa, theta, xi, rho live in ``params`` (array fields refused by
HestonParams); a "P" HestonParams raises naming params.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.models import heston
from dlab.models.heston import HestonParams

P = HestonParams(kappa=2.0, theta=0.04, xi=0.4, rho=-0.7, v0=0.04)
ARGS = dict(S=100.0, K=np.array([90.0, 110.0]), T=0.5, r=0.03, q=0.01)


def _call(**kw):
    a = dict(ARGS)
    extra = {k: kw.pop(k) for k in list(kw) if k not in a}
    a.update(kw)
    extra.setdefault("params", P)
    return heston.price_grid(a["S"], a["K"], a["T"], a["r"], a["q"], extra.pop("right", "call"), **extra)


@pytest.mark.parametrize("name", ["S", "K", "T", "r", "q"])
@pytest.mark.parametrize("bad", [math.inf, -math.inf])
def test_inf_raises_naming_the_argument(name, bad):
    label = {"S": "S", "K": "K", "T": "T", "r": "r", "q": "q"}[name]
    val = np.array([1.0, bad]) if name != "K" else np.array([100.0, bad])
    with pytest.raises(ValueError, match=rf"\b{label}\b"):
        _call(**{name: val})


@pytest.mark.parametrize("bad", [math.inf, -math.inf])
def test_inf_v0_raises(bad):
    with pytest.raises(ValueError, match="v0"):
        _call(v0=np.array([0.04, bad]))


@pytest.mark.parametrize("name, bad", [("S", -1.0), ("K", 0.0), ("K", -5.0), ("T", -0.1)])
def test_domain_errors(name, bad):
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        _call(**{name: bad})


@pytest.mark.parametrize("bad", [0.0, -0.01])
def test_nonpositive_v0_raises(bad):
    with pytest.raises(ValueError, match="v0"):
        _call(v0=np.array([0.04, bad]))


@pytest.mark.parametrize("name", ["S", "K", "T", "r", "q", "v0"])
def test_bools_and_non_numbers_refused(name):
    for bad in (True, "100", None if name != "v0" else "x"):
        with pytest.raises(ValueError, match=rf"\b{name}\b"):
            _call(**{name: bad})


def test_right_validation():
    with pytest.raises(ValueError, match="right"):
        _call(right="straddle")
    with pytest.raises(ValueError, match="right"):
        _call(right=np.array(["call", "Put"]))
    with pytest.raises(ValueError, match="right"):
        _call(right=1)


def test_shapes_must_broadcast():
    with pytest.raises(ValueError):
        heston.price_grid(np.ones(3) * 100.0, np.array([90.0, 110.0]), 0.5, 0.03, 0.0, "call", params=P)


def test_params_validation():
    with pytest.raises(ValueError, match="params"):
        _call(params=None)
    with pytest.raises(ValueError, match="params"):
        _call(params=dict(kappa=2.0, theta=0.04, xi=0.4, rho=-0.7, v0=0.04))
    with pytest.raises(ValueError, match="params"):
        _call(params=P.to_p(-0.3, provenance=None))
    with pytest.raises(TypeError):
        heston.price_grid(100.0, 100.0, 0.5, 0.03, 0.0, "call")            # params is required

    class BadDuck:
        kappa, theta, xi, rho, v0 = 2.0, 0.04, 0.4, 1.5, 0.04
    with pytest.raises(ValueError, match="rho"):
        _call(params=BadDuck())

    class ArrDuck:
        kappa, theta, xi, rho, v0 = np.array([2.0, 3.0]), 0.04, 0.4, -0.7, 0.04
    with pytest.raises(ValueError, match="kappa"):
        _call(params=ArrDuck())


def test_quadrature_controls_validated():
    for bad in (0.0, 1e-3, -1e-12, math.nan):
        with pytest.raises(ValueError, match="quad_tol"):
            _call(quad_tol=bad)
    for bad in (10, 2.5, True, math.inf):
        with pytest.raises(ValueError, match="max_nodes"):
            _call(max_nodes=bad)


# ---------------------------------------------------------------------------
# G3 / G3b functions: vega_report, long_maturity_atm_vol, simulate_paths, price_mc_vr
# ---------------------------------------------------------------------------

def test_p_labelled_params_raise_in_every_q_function():
    pp = P.to_p(0.4, provenance="test")
    with pytest.raises(ValueError, match="params"):
        heston.price_grid(100.0, 100.0, 0.5, 0.03, 0.0, params=pp, greeks=True)
    with pytest.raises(ValueError, match="params"):
        heston.vega_report(100.0, 100.0, 0.5, 0.03, 0.0, params=pp)
    with pytest.raises(ValueError, match="params"):
        heston.long_maturity_atm_vol(pp)
    with pytest.raises(ValueError, match="params"):
        heston.price_mc_vr(100.0, 100.0, 0.5, 0.03, 0.0, params=pp, n_paths=10, n_steps=2)


@pytest.mark.parametrize("name", ["S", "K", "T", "r", "q"])
def test_inf_raises_in_greeks_and_report(name):
    val = np.array([1.0, math.inf]) if name != "K" else np.array([100.0, -math.inf])
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        _call(greeks=True, **{name: val})
    a = dict(ARGS)
    a[name] = val
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        heston.vega_report(a["S"], a["K"], a["T"], a["r"], a["q"], params=P)


def test_nan_cells_propagate_with_greeks_and_report():
    res = _call(K=np.array([90.0, np.nan]), greeks=True)
    assert np.isfinite(res.price[0]) and np.isnan(res.price[1])
    assert np.isnan(res.greeks.vega[1]) and np.isfinite(res.greeks.vega[0])
    rep = heston.vega_report(100.0, np.array([np.nan, 100.0]), 0.5, 0.03, 0.01, params=P, include_bs_vega=True)
    assert np.isnan(rep.dv0[0]) and np.isnan(rep.model_iv[0]) and np.isfinite(rep.model_iv[1])


def test_array_model_parameters_are_refused():
    for name in ("kappa", "theta", "xi", "rho", "v0"):
        kw = P.as_kwargs()
        kw[name] = np.array([kw[name], kw[name]])
        with pytest.raises(ValueError, match=name):
            HestonParams(**kw)


def test_unknown_estimator_and_store_raise():
    with pytest.raises(ValueError, match="estimator"):
        heston.price_mc_vr(100.0, 100.0, 0.5, 0.03, 0.0, params=P, estimator="qe")
    with pytest.raises(ValueError, match="store"):
        heston.simulate_paths(P, 100.0, 0.5, 4, 10, mu=0.0, lam=0.0, store="paths")
    assert heston.MC_ESTIMATORS == ("plain", "cv_terminal", "conditional", "conditional_cv")
    assert heston.PATH_STORE == ("terminal", "full")
