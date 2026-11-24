"""dlab.greeks.numerical — API, input policy, R1 shapes, BumpConfig, adapters (contract §5).

Golden values here are closed forms of trivial callables (linear / quadratic prices) or the
independent BSM oracle; nothing is taken from the code under test.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from dlab._util.validate import central_bump
from dlab.core.result import FIRST_ORDER, GREEK_FIELDS, GreekVector, PricingResult
from dlab.greeks import numerical as ng
from dlab.greeks.numerical import BumpConfig, numerical_greeks
from dlab.tests._helpers import assert_close
from dlab.tests.greeks import _bsm_oracle as orc

MKT = dict(S=100.0, K=100.0, T=0.5, r=0.03, sigma=0.25, q=0.01)


def _bs(**over):
    a = dict(MKT)
    a.update(over)
    return a


# --------------------------------------------------------------------------- API surface


def test_public_names_and_models():
    assert set(ng.MODELS) >= {"black_scholes", "binomial", "finite_difference", "monte_carlo",
                              "baw", "bjs", "merton", "heston"}
    assert ng.DEFAULT_NAMES == FIRST_ORDER


def test_default_names_are_first_order_only():
    g = numerical_greeks("black_scholes", **_bs())
    assert isinstance(g, GreekVector)
    for f in FIRST_ORDER:
        assert isinstance(getattr(g, f), float), f
    for f in GREEK_FIELDS:
        if f not in FIRST_ORDER:
            assert getattr(g, f) is None, f
    assert g.vega_kind == "sigma"
    # b-fixed rho = rho + epsilon (ERRATA GV-02 / MS-15) when both are computed
    assert_close(g.extras["rho_b"], g.rho + g.epsilon, atol=1e-12, rtol=1e-12)
    # base price reported and equal to the oracle
    assert_close(g.extras["price"], orc.price(100.0, 100.0, 0.5, 0.03, 0.25, 0.01, "call"),
                 rtol=1e-12, atol=1e-12)


def test_names_all_and_single_string():
    g = numerical_greeks("black_scholes", **_bs(), names="all")
    for f in GREEK_FIELDS:
        assert isinstance(getattr(g, f), float), f
    g1 = numerical_greeks("black_scholes", **_bs(), names="vanna")
    assert g1.vanna is not None and g1.delta is None


@pytest.mark.parametrize("bad", [("delta", "foo"), ("vega", "rho_b"), (), "", 3, ("delta", 1)])
def test_unknown_names_raise(bad):
    with pytest.raises(ValueError, match="names"):
        numerical_greeks("black_scholes", **_bs(), names=bad)


def test_unknown_model_raises():
    with pytest.raises(ValueError, match="model"):
        numerical_greeks("garch", **_bs())
    with pytest.raises(ValueError, match="model"):
        numerical_greeks(3.0, **_bs())


def test_diagnostics_record_model_measure_bumps():
    g = numerical_greeks("black_scholes", **_bs())
    d = g.extras["diagnostics"]
    assert d["model_id"] == "black_scholes"
    assert d["measure"] == "Q"
    assert d["method"] == "central_difference"
    assert d["richardson"] is False
    assert d["h_sigma"] == pytest.approx(1e-4)
    assert d["h_r"] == pytest.approx(1e-4) and d["h_q"] == pytest.approx(1e-4)
    assert_close(d["h_S"], 1e-4 * 100.0, rtol=1e-12)
    # ERRATA MS-27: h_T = min(max(1e-4, 1e-3 T), 0.01 T)
    assert_close(d["h_T"], min(max(1e-4, 1e-3 * 0.5), 0.01 * 0.5), rtol=1e-12)
    assert d["warnings"] == []
    assert d["n_pricer_calls"] >= 11


# --------------------------------------------------------------------------- style / kwargs


@pytest.mark.parametrize("model", ["black_scholes", "monte_carlo", "merton", "heston"])
def test_european_only_models_reject_american(model):
    kw = {"merton": dict(lam=0.3, mu_j=-0.05, delta=0.1),
          "heston": dict(kappa=2.0, theta=0.04, xi=0.3, rho=-0.5)}.get(model, {})
    with pytest.raises(ValueError, match="American|american"):
        numerical_greeks(model, **_bs(), style="american", model_kwargs=kw)


@pytest.mark.parametrize("model", ["baw", "bjs"])
def test_american_only_models_reject_european(model):
    with pytest.raises(ValueError, match="American|american"):
        numerical_greeks(model, **_bs(), style="european")


def test_bad_style_raises():
    with pytest.raises(ValueError, match="style"):
        numerical_greeks("binomial", **_bs(), style="bermudan")


@pytest.mark.parametrize("key", ["S", "K", "sigma", "right", "greeks", "seed", "style"])
def test_reserved_model_kwargs_raise(key):
    with pytest.raises(ValueError, match=key):
        numerical_greeks("binomial", **_bs(), model_kwargs={key: 1})


def test_model_kwargs_must_be_mapping():
    with pytest.raises(ValueError, match="model_kwargs"):
        numerical_greeks("binomial", **_bs(), model_kwargs=[("steps", 101)])


def test_heston_requires_params_and_rejects_v0():
    with pytest.raises(ValueError, match="kappa"):
        numerical_greeks("heston", **_bs(), model_kwargs=dict(theta=0.04, xi=0.3, rho=-0.5))
    with pytest.raises(ValueError, match="v0"):
        numerical_greeks("heston", **_bs(),
                         model_kwargs=dict(kappa=2.0, theta=0.04, xi=0.3, rho=-0.5, v0=0.04))


def test_merton_requires_params():
    with pytest.raises(ValueError, match="lam"):
        numerical_greeks("merton", **_bs(), model_kwargs=dict(mu_j=-0.05, delta=0.1))


@pytest.mark.parametrize("model", ["baw", "bjs"])
def test_approximation_method_is_fixed_by_model_name(model):
    with pytest.raises(ValueError, match="method"):
        numerical_greeks(model, **_bs(), model_kwargs={"method": "bjs"})


# --------------------------------------------------------------------------- input policy


@pytest.mark.parametrize("arg,label", [("S", "spot S"), ("K", "strike K"),
                                       ("T", "time to expiry T"), ("sigma", "volatility sigma"),
                                       ("r", "rate r"), ("q", "dividend yield q")])
@pytest.mark.parametrize("val", [np.inf, -np.inf])
def test_inf_raises_naming_argument(arg, label, val):
    with pytest.raises(ValueError, match=label):
        numerical_greeks("black_scholes", **_bs(**{arg: val}))


@pytest.mark.parametrize("arg", ["S", "K", "T", "r", "sigma", "q"])
def test_none_and_strings_raise_naming_argument(arg):
    with pytest.raises(ValueError, match=arg):
        numerical_greeks("black_scholes", **_bs(**{arg: None}))
    with pytest.raises(ValueError, match=arg):
        numerical_greeks("black_scholes", **_bs(**{arg: "abc"}))


@pytest.mark.parametrize("arg,val", [("S", -1.0), ("K", 0.0), ("T", -0.1), ("sigma", -0.2)])
def test_domain_violations_raise(arg, val):
    with pytest.raises(ValueError):
        numerical_greeks("black_scholes", **_bs(**{arg: val}))


@pytest.mark.parametrize("right", ["Call", "", None, ["call", "straddle"]])
def test_bad_right_raises(right):
    with pytest.raises(ValueError, match="right"):
        numerical_greeks("black_scholes", **_bs(), right=right)


@pytest.mark.parametrize("model", ["black_scholes", "binomial", "baw", "merton"])
def test_nan_cell_propagates_without_warning_and_spares_others(model):
    kw = {"merton": dict(lam=0.3, mu_j=-0.05, delta=0.1)}.get(model, {})
    K = np.array([90.0, np.nan, 110.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        g = numerical_greeks(model, 100.0, K, 0.5, 0.03, 0.25, 0.01, "put", model_kwargs=kw)
    for f in FIRST_ORDER:
        v = getattr(g, f)
        assert v.shape == (3,)
        assert np.isnan(v[1]) and np.all(np.isfinite(v[[0, 2]])), f
    assert g.extras["diagnostics"]["warnings"] == []


def test_all_nan_scalar_returns_nan_floats():
    g = numerical_greeks("black_scholes", **_bs(S=np.nan))
    for f in FIRST_ORDER:
        v = getattr(g, f)
        assert isinstance(v, float) and math.isnan(v)


# --------------------------------------------------------------------------- R1 shapes


def test_r1_scalar_inputs_give_python_floats():
    g = numerical_greeks("black_scholes", **_bs(), names="all")
    for f in GREEK_FIELDS:
        assert type(getattr(g, f)) is float, f
    assert type(g.extras["price"]) is float
    assert type(g.extras["rho_b"]) is float


def test_r1_zero_d_array_counts_as_scalar():
    g = numerical_greeks("black_scholes", np.float64(100.0), np.array(100.0), 0.5, 0.03, 0.25)
    assert type(g.delta) is float


@pytest.mark.parametrize("model", ["black_scholes", "binomial", "merton", "baw"])
def test_r1_shape_one_stays_shape_one(model):
    kw = {"merton": dict(lam=0.3, mu_j=-0.05, delta=0.1)}.get(model, {})
    g = numerical_greeks(model, 100.0, np.array([100.0]), 0.5, 0.03, 0.25, 0.0, "put",
                         model_kwargs=kw)
    for f in FIRST_ORDER:
        v = getattr(g, f)
        assert isinstance(v, np.ndarray) and v.shape == (1,), f
    assert g.extras["price"].shape == (1,)


def test_r1_broadcast_shape_2d_and_loop_adapter_matches_bs():
    S = np.array([[90.0], [100.0], [110.0]])        # (3, 1)
    K = np.array([95.0, 105.0])                     # (2,)
    g_bs = numerical_greeks("black_scholes", S, K, 0.5, 0.03, 0.25, 0.01, "put")
    # merton with lam = 0 is Black-Scholes; it vectorizes over K only, so this exercises the
    # loop adapter over the (S, T, r, sigma, q) cells
    g_m = numerical_greeks("merton", S, K, 0.5, 0.03, 0.25, 0.01, "put",
                           model_kwargs=dict(lam=0.0, mu_j=0.0, delta=0.0))
    for f in FIRST_ORDER:
        assert getattr(g_bs, f).shape == (3, 2)
        assert getattr(g_m, f).shape == (3, 2)
        assert_close(getattr(g_m, f), getattr(g_bs, f), atol=1e-7, rtol=1e-7, label=f)
    assert g_m.extras["price"].shape == (3, 2)
    assert g_m.extras["diagnostics"]["h_S"].shape == (3, 2)


def test_array_right_broadcasts_mixed_book():
    right = np.array(["call", "put", "call"])
    K = np.array([90.0, 100.0, 110.0])
    for model in ("black_scholes", "binomial"):
        g = numerical_greeks(model, 100.0, K, 0.5, 0.03, 0.25, 0.01, right,
                             model_kwargs={"method": "lr"} if model == "binomial" else None)
        for i, rt in enumerate(right):
            gi = numerical_greeks(model, 100.0, K[i], 0.5, 0.03, 0.25, 0.01, str(rt),
                                  model_kwargs={"method": "lr"} if model == "binomial" else None)
            assert_close(g.delta[i], gi.delta, atol=1e-12, rtol=1e-12)
            assert_close(g.vega[i], gi.vega, atol=1e-10, rtol=1e-10)


def test_r1_right_list_makes_array_mode():
    g = numerical_greeks("black_scholes", 100.0, 100.0, 0.5, 0.03, 0.25, 0.0, ["put"])
    assert isinstance(g.delta, np.ndarray) and g.delta.shape == (1,)


# --------------------------------------------------------------------------- BumpConfig


def test_bumpconfig_defaults_match_contract():
    b = BumpConfig()
    assert b.spot_rel is None            # model default: 1e-4 S (MC 1e-2 S; lattices: grid-aware)
    assert b.sigma_abs == pytest.approx(1e-4)
    assert b.rate_abs == pytest.approx(1e-4) and b.div_abs == pytest.approx(1e-4)
    assert (b.t_floor, b.t_rel, b.t_cap) == pytest.approx((1e-4, 1e-3, 0.01))
    assert b.richardson is False
    assert b.mc_batches >= 10
    T = np.array([1e-3, 0.02, 0.1, 1.0, 30.0])
    assert_close(b.h_T(T), np.minimum(np.maximum(1e-4, 1e-3 * T), 0.01 * T), rtol=1e-15)


@pytest.mark.parametrize("field,val", [("spot_rel", 0.0), ("spot_rel", -1e-4), ("spot_rel", 0.3),
                                       ("sigma_abs", 0.0), ("sigma_abs", np.nan),
                                       ("rate_abs", np.inf), ("div_abs", -1.0),
                                       ("t_floor", 0.0), ("t_rel", -1.0), ("t_cap", 0.25),
                                       ("t_cap", 0.0), ("mc_batches", 1), ("mc_batches", 2.5),
                                       ("mc_batches", True), ("richardson", 1),
                                       ("check_rtol", 0.0), ("check_atol", -1.0)])
def test_bumpconfig_validation(field, val):
    with pytest.raises(ValueError, match=field):
        BumpConfig(**{field: val})


def test_bumps_must_be_bumpconfig():
    with pytest.raises(ValueError, match="bumps"):
        numerical_greeks("black_scholes", **_bs(), bumps={"spot_rel": 1e-4})


def test_bumpconfig_is_frozen():
    with pytest.raises(Exception):
        BumpConfig().sigma_abs = 1.0  # type: ignore[misc]


# --------------------------------------------------------------------------- callable adapter


def _bs_callable(S, K, T, r, sigma, q, right, **kw):
    return orc.price(S, K, T, r, sigma, q, right)


def test_callable_adapter_matches_named_bs():
    g_c = numerical_greeks(_bs_callable, **_bs(), names="all")
    g_n = numerical_greeks("black_scholes", **_bs(), names="all")
    for f in GREEK_FIELDS:
        assert_close(getattr(g_c, f), getattr(g_n, f), atol=1e-6, rtol=1e-5, label=f)
    assert g_c.extras["diagnostics"]["measure"] == "Q"
    assert g_c.extras["diagnostics"]["model_id"].startswith("callable:")


def test_callable_receives_kwargs_and_style():
    seen = {}

    def f(S, K, T, r, sigma, q, right, **kw):
        seen.update(kw)
        return orc.price(S, K, T, r, sigma, q, right)

    numerical_greeks(f, **_bs(), style="european", model_kwargs={"tag": 7})
    assert seen == {"tag": 7, "style": "european"}


def test_callable_pricingresult_carries_measure_and_vega_kind():
    def f(S, K, T, r, sigma, q, right, **kw):
        return PricingResult(orc.price(S, K, T, r, sigma, q, right), measure="Q-model:toy",
                             model_id="toy")

    g = numerical_greeks(f, **_bs(), vega_kind="normal_sigma")
    assert g.extras["diagnostics"]["measure"] == "Q-model:toy"
    assert g.extras["diagnostics"]["model_id"] == "toy"
    assert g.vega_kind == "normal_sigma"


def test_vega_kind_only_for_callables_and_validated():
    with pytest.raises(ValueError, match="vega_kind"):
        numerical_greeks("black_scholes", **_bs(), vega_kind="sqrt_v0")
    with pytest.raises(ValueError, match="vega_kind"):
        numerical_greeks(_bs_callable, **_bs(), vega_kind="lognormal")


def test_callable_wrong_shape_raises():
    def f(S, K, T, r, sigma, q, right, **kw):
        return np.zeros(7)

    with pytest.raises(ValueError, match="shape"):
        numerical_greeks(f, 100.0, np.array([90.0, 100.0]), 0.5, 0.03, 0.25)


def test_first_derivative_divides_by_step_actually_taken():
    """Exactly evaluable linear callables (V = 4 x, a power-of-two scaling) with steps so small
    that x +/- h is quantized: dividing by the nominal 2h would be off by ~1e-4..1e-3; dividing
    by the width actually taken (as dlab._util.validate.central_bump) is exact."""
    b = BumpConfig(spot_rel=1e-13, sigma_abs=1e-13, rate_abs=1e-13, div_abs=1e-13)
    pick = {"delta": lambda S, sigma, r, q: S, "vega": lambda S, sigma, r, q: sigma,
            "rho": lambda S, sigma, r, q: r, "epsilon": lambda S, sigma, r, q: q}
    for name, sel in pick.items():
        def f(S, K, T, r, sigma, q, right, _sel=sel, **kw):
            return 4.0 * _sel(S, sigma, r, q) + 0.0 * K

        g = numerical_greeks(f, 1.0, 1.0, 0.5, 0.3, 0.3, 0.3, bumps=b, names=(name,))
        assert_close(getattr(g, name), 4.0, rtol=1e-12, label=name)
    # the nominal 2h is measurably different from the width central_bump reports
    up, dn, width = central_bump(1.0, 1e-13)
    assert abs(width - 2e-13) / 2e-13 > 1e-5


def test_quadratic_callable_second_and_mixed_derivatives_exact():
    """V = a S^2 + b S sigma + c sigma^2 + d S T: central stencils are exact for quadratics."""
    def f(S, K, T, r, sigma, q, right, **kw):
        return 0.5 * S**2 + 3.0 * S * sigma + 2.0 * sigma**2 - 4.0 * S * T + 0.0 * K

    g = numerical_greeks(f, 10.0, 10.0, 0.5, 0.0, 0.2, names="all",
                         bumps=BumpConfig(spot_rel=1e-3, sigma_abs=1e-3))
    assert_close(g.gamma, 1.0, rtol=1e-7)
    assert_close(g.vanna, 3.0, rtol=1e-7)
    assert_close(g.volga, 4.0, rtol=1e-7)
    assert_close(g.charm, 4.0, rtol=1e-7)      # d delta/dt = -d(S + 3 sigma - 4 T)/dT = 4
    assert_close(g.delta, 10.0 + 0.6 - 2.0, rtol=1e-9)
    assert_close(g.theta, 40.0, rtol=1e-9)     # -dV/dT = 4 S
    for f3 in ("speed", "zomma", "color", "ultima", "veta"):
        assert abs(getattr(g, f3)) < 1e-3, f3


def test_non_mc_models_ignore_seed_without_recording_it():
    g = numerical_greeks("black_scholes", **_bs(), seed=123)
    assert "seed" not in g.extras["diagnostics"]
    assert "stderr" not in g.extras
