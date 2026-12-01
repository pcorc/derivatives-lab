"""dlab.greeks.numerical over the non-closed-form engines (contract §5 acceptance).

References are independent of the bump engine: dlab.greeks.bsm (closed form) where the engine
must reproduce Black-Scholes (European lattices / PDE, Merton at lam = 0, American calls with
q = 0, where early exercise is never optimal), and each engine's own analytic Greeks where it has
them (Heston CF delta / gamma / sqrt(v0)-vega, Merton series Greeks). Tolerances are documented
per engine in the numerical.py module docstring (measured errors with >= 3x margin).
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from dlab.greeks import bsm
from dlab.greeks.numerical import BumpConfig, numerical_greeks
from dlab.models import approximations, heston, merton
from dlab.tests._helpers import assert_close

S3 = np.array([90.0, 100.0, 110.0])
FIRST = ("delta", "gamma", "vega", "theta", "rho", "epsilon")


def _check(g, ref, tols, label):
    for f, (atol, rtol) in tols.items():
        assert_close(getattr(g, f), getattr(ref, f), atol=atol, rtol=rtol, label=f"{label} {f}")


# ----------------------------------------------------------------- European lattices / PDE

# (atol, rtol) per field, about 3x the measured worst error over these 12 cells (S 90/100/110,
# T 0.25/1, call/put; K = 100, r = 5%, q = 2%, sigma = 25%):
#   LR 501:  delta 1.1e-7, gamma 7.6e-7, vega 1.1e-5, theta 3.3e-6, rho 1.1e-5, epsilon 1.1e-5
#   CRR 501: delta 4.3e-4, gamma 1.4e-4 (0.5%), vega 0.47 (3.3%), theta 0.23 (5.2%), rho 9.1e-3,
#            epsilon 6.9e-3 -- the CRR odd/even and strike-position oscillation itself
#   FDM:     delta 1.1e-4, gamma 4.8e-5, vega 0.13 (0.45%), theta 3.1e-2 (0.7%), rho 1.8e-3,
#            epsilon 1.5e-3 -- vega / theta re-solve on a domain whose half-width moves with
#            sigma sqrt(T) (finite_difference.price exposes no way to freeze it)
# LR gamma is a finite difference of lattice prices: Linux CI measures 3.3e-6 at T 0.25 (Windows 7.6e-7)
TOL_LR = {"delta": (5e-7, 0), "gamma": (1e-5, 0), "vega": (5e-5, 0), "theta": (1e-5, 0),
          "rho": (5e-5, 0), "epsilon": (5e-5, 0)}
TOL_FD = {"delta": (3.5e-4, 0), "gamma": (1.5e-4, 0), "vega": (0.4, 0), "theta": (0.1, 0),
          "rho": (6e-3, 0), "epsilon": (5e-3, 0)}
TOL_CRR = {"delta": (1.5e-3, 0), "gamma": (5e-4, 0), "vega": (1.5, 0), "theta": (0.75, 0),
           "rho": (3e-2, 0), "epsilon": (2.5e-2, 0)}


@pytest.mark.parametrize("right", ["call", "put"])
@pytest.mark.parametrize("T", [0.25, 1.0])
@pytest.mark.parametrize("model,kw,tol", [
    ("binomial", {"method": "lr"}, TOL_LR),
    ("binomial", {"method": "crr"}, TOL_CRR),
    ("finite_difference", {}, TOL_FD),
])
def test_european_engines_match_bsm(model, kw, tol, T, right):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        g = numerical_greeks(model, S3, 100.0, T, 0.05, 0.25, 0.02, right, model_kwargs=kw)
    ref = bsm.greeks(S3, 100.0, T, 0.05, 0.25, 0.02, right, order=1)
    _check(g, ref, tol, f"{model}{kw}")
    assert g.extras["diagnostics"]["measure"] == "Q"


def test_lr_second_order_greeks_match_bsm():
    g = numerical_greeks("binomial", S3, 100.0, 1.0, 0.05, 0.25, 0.02, "put",
                         names=("vanna", "volga", "charm", "veta"), model_kwargs={"method": "lr"})
    ref = bsm.greeks(S3, 100.0, 1.0, 0.05, 0.25, 0.02, "put", order=2)
    _check(g, ref, {"vanna": (2e-4, 1e-2), "volga": (5e-2, 1e-2), "charm": (2e-4, 1e-2),
                    "veta": (5e-2, 1e-2)}, "lr")


def test_crr_spot_step_is_lattice_aware():
    """CRR is piecewise linear in S between node crossings: a 1e-4 S step reads gamma 0 there.
    The default step is max(1e-4, 2 sigma sqrt(T/steps)) S (recorded per cell)."""
    g = numerical_greeks("binomial", 100.0, 100.0, 1.0, 0.05, 0.25, 0.02, "put",
                         names=("gamma",))
    hS = g.extras["diagnostics"]["h_S"]
    assert_close(hS, 100.0 * 2 * 0.25 * np.sqrt(1.0 / 501), rtol=1e-12)
    g_small = numerical_greeks("binomial", 100.0, 100.0, 1.0, 0.05, 0.25, 0.02, "put",
                               names=("gamma",), bumps=BumpConfig(spot_rel=1e-4))
    ref = bsm.greeks(100.0, 100.0, 1.0, 0.05, 0.25, 0.02, "put").gamma
    assert abs(g_small.gamma - ref) > 0.5 * ref       # the trap the default avoids
    assert abs(g.gamma - ref) < 0.03 * ref


def test_fdm_spot_step_and_grid_follow_the_base_solve():
    """FDM: the base solve's grid (n_space, n_time) is reused on every bump leg (no auto-grid
    jump between legs) and the spot step is 2 dx of that grid."""
    g = numerical_greeks("finite_difference", 100.0, 100.0, 1.0, 0.05, 0.25, 0.02, "put",
                         names=("delta", "gamma"))
    d = g.extras["diagnostics"]
    assert d["grid"]["n_space"] >= 401 and d["grid"]["n_time"] >= 200
    assert_close(d["h_S"], 100.0 * 2 * d["grid"]["dx"], rtol=1e-12)


# --------------------------------------------------------------------------- American engines

TOL_AM_CALL = {
    "baw": {f: (1e-6, 1e-5) for f in FIRST},
    "bjs": {f: (1e-6, 1e-5) for f in FIRST},
    "binomial": TOL_LR,
    "finite_difference": TOL_FD,
}


@pytest.mark.parametrize("model", ["baw", "bjs", "binomial", "finite_difference"])
def test_american_call_without_dividends_equals_european_bsm(model):
    kw = {"method": "lr"} if model == "binomial" else {}
    style = None if model in ("baw", "bjs") else "american"
    g = numerical_greeks(model, S3, 100.0, 0.75, 0.04, 0.3, 0.0, "call", style=style,
                         names=("delta", "gamma", "vega", "theta", "rho"), model_kwargs=kw)
    ref = bsm.greeks(S3, 100.0, 0.75, 0.04, 0.3, 0.0, "call", order=1)
    tol = {f: v for f, v in TOL_AM_CALL[model].items() if f != "epsilon"}
    _check(g, ref, tol, model)


@pytest.mark.parametrize("method", ["baw", "bjs"])
def test_american_put_approximation_matches_its_own_greeks(method):
    """Engine-internal Greeks of approximations.price (its own steps / closed forms) vs the
    generic engine: same function, different stencils."""
    K = np.array([90.0, 100.0, 110.0])      # approximations vectorize over K only
    own = approximations.price(100.0, K, 1.0, 0.05, 0.25, 0.02, "put", method=method,
                               greeks=True).greeks
    g = numerical_greeks(method, 100.0, K, 1.0, 0.05, 0.25, 0.02, "put",
                         names=("delta", "gamma", "vega", "theta", "rho"))
    # measured: relative 1e-13 (delta, theta, rho: the same central stencils), gamma 1.3e-9,
    # vega 1.4e-7
    _check(g, own, {"delta": (1e-9, 1e-8), "gamma": (1e-8, 1e-6), "vega": (1e-6, 1e-6),
                    "theta": (1e-8, 1e-8), "rho": (1e-8, 1e-8)}, method)


def test_american_put_lattice_and_pde_agree():
    """Cross-engine: LR binomial (2001 steps) vs Crank-Nicolson FDM, American put."""
    kw = dict(S=S3, K=100.0, T=1.0, r=0.06, sigma=0.3, q=0.0, right="put", style="american")
    g_lr = numerical_greeks("binomial", **kw, names=("delta", "gamma", "vega", "theta", "rho"),
                            model_kwargs={"method": "lr", "steps": 2001})
    g_fd = numerical_greeks("finite_difference", **kw,
                            names=("delta", "gamma", "vega", "theta", "rho"))
    # measured: delta 3.8e-4, gamma 4.2e-4 (2.2%), vega 0.11, theta 1.6e-2, rho 4.8e-2
    _check(g_fd, g_lr, {"delta": (1.2e-3, 0), "gamma": (1.3e-3, 0), "vega": (0.35, 0),
                        "theta": (5e-2, 0), "rho": (0.15, 0)}, "am put fd vs lr")


# --------------------------------------------------------------------------- Merton


def test_merton_lam_zero_equals_bsm_every_field():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        g = numerical_greeks("merton", S3, 100.0, 0.5, 0.03, 0.22, 0.01, "put", names="all",
                             model_kwargs=dict(lam=0.0, mu_j=-0.1, delta=0.2))
    ref = bsm.greeks(S3, 100.0, 0.5, 0.03, 0.22, 0.01, "put", order=3)
    for f in ("delta", "gamma", "vega", "theta", "rho", "epsilon"):
        assert_close(getattr(g, f), getattr(ref, f), atol=1e-7, rtol=1e-5, label=f)
    for f in ("vanna", "volga", "charm", "veta"):
        assert_close(getattr(g, f), getattr(ref, f), atol=1e-5, rtol=1e-4, label=f)
    for f in ("speed", "zomma", "color", "ultima"):
        assert_close(getattr(g, f), getattr(ref, f), atol=1e-3, rtol=1e-2, label=f)
    assert g.extras["diagnostics"]["measure"] == "Q-model:merton"


@pytest.mark.parametrize("right", ["call", "put"])
def test_merton_matches_series_greeks(right):
    kw = dict(lam=0.4, mu_j=-0.1, delta=0.15)
    own = merton.price(S3[1], np.array([90.0, 100.0, 115.0]), 0.8, 0.03, 0.2, 0.01, right,
                       greeks=True, **kw).greeks
    g = numerical_greeks("merton", S3[1], np.array([90.0, 100.0, 115.0]), 0.8, 0.03, 0.2, 0.01,
                         right, names=("delta", "gamma", "vega", "theta", "rho"),
                         model_kwargs=kw)
    _check(g, own, {"delta": (1e-7, 1e-6), "gamma": (1e-7, 1e-5), "vega": (1e-5, 1e-6),
                    "theta": (1e-5, 1e-5), "rho": (1e-5, 1e-6)}, "merton")


# --------------------------------------------------------------------------- Heston

HKW = dict(kappa=2.0, theta=0.04, xi=0.3, rho=-0.6)


@pytest.mark.parametrize("right", ["call", "put"])
def test_heston_matches_cf_greeks_and_labels_sqrt_v0(right):
    v0 = 0.05
    K = np.array([85.0, 100.0, 120.0])
    own = heston.price(100.0, K, 1.0, 0.03, 0.01, right, v0=v0, greeks=True, **HKW).greeks
    g = numerical_greeks("heston", 100.0, K, 1.0, 0.03, np.sqrt(v0), 0.01, right,
                         names=("delta", "gamma", "vega", "theta", "rho"), model_kwargs=HKW)
    assert g.vega_kind == "sqrt_v0"
    d = g.extras["diagnostics"]
    assert d["measure"] == "Q-model:heston" and d["model_id"] == "heston"
    _check(g, own, {"delta": (1e-7, 1e-6), "gamma": (1e-6, 1e-4), "vega": (1e-5, 1e-6),
                    "theta": (1e-5, 1e-5), "rho": (1e-5, 1e-6)}, "heston")


def test_heston_mixed_partial_symmetry():
    """vanna from the 4-point stencil vs d(vega)/dS from independently computed numerical vegas
    (sigma slot = sqrt(v0))."""
    sv = np.sqrt(0.05)
    g = numerical_greeks("heston", 100.0, 105.0, 0.7, 0.03, sv, 0.01, "call",
                         names=("vanna", "veta", "charm"), model_kwargs=HKW)

    def first(field, **over):
        a = dict(S=100.0, K=105.0, T=0.7, r=0.03, sigma=sv, q=0.01, right="call")
        a.update(over)
        return getattr(numerical_greeks("heston", **a, names=(field,), model_kwargs=HKW), field)

    h, k = 0.1, 1e-3
    vanna_b = (first("vega", S=100.0 + h) - first("vega", S=100.0 - h)) / (2 * h)
    vanna_c = (first("delta", sigma=sv + k) - first("delta", sigma=sv - k)) / (2 * k)
    assert_close(g.vanna, vanna_b, rtol=2e-4, atol=1e-6)
    assert_close(g.vanna, vanna_c, rtol=2e-4, atol=1e-6)
    hT = 1e-3
    charm_b = (first("theta", S=100.0 + h) - first("theta", S=100.0 - h)) / (2 * h)
    charm_c = -(first("delta", T=0.7 + hT) - first("delta", T=0.7 - hT)) / (2 * hT)
    assert_close(g.charm, charm_b, rtol=1e-3, atol=1e-6)
    assert_close(g.charm, charm_c, rtol=1e-3, atol=1e-6)


def test_heston_requires_positive_sigma_slot():
    with pytest.raises(ValueError):
        numerical_greeks("heston", 100.0, 100.0, 1.0, 0.03, 0.0, 0.0, model_kwargs=HKW)
