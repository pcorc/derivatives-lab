"""Input policy, R1 shapes and ``SABRParams`` of ``dlab.vol.sabr`` (contract SB9, §6.2 "input policy"; G5a).

R1 shapes (all-0-d → Python floats, ndim ≥ 1 → arrays of the broadcast shape, (1,) stays (1,)); F ≤ 0 or
K ≤ 0 raise naming the argument and shifted SABR as deferred; ±inf raises naming the argument; NaN → NaN with
code ``"nan_input"``; ρ = ±1, β ∉ [0, 1], α ≤ 0, ν < 0, T < 0, σ_ATM ≤ 0 and bools raise; unknown delta
convention / right raise; no RuntimeWarning on an extreme grid.

Sources: Phase 7 contract §0.1 R1, §0.2 D-inf, §0.3 SB2, SB4, SB9, SB12, §0.5 (dataclasses), §6.2.
"""
from __future__ import annotations

import dataclasses
import warnings

import numpy as np
import pytest

from dlab.vol import sabr

# (F, T, r, alpha, beta, rho, nu) of the MS-09 set
F2, T2, R2, A2, B2, RHO2, NU2 = 0.05, 2.0, 0.0, 0.03, 0.5, -0.3, 0.4


def _vol(**kw):
    args = dict(K=0.04, F=F2, T=T2, alpha=A2, beta=B2, rho=RHO2, nu=NU2)
    args.update(kw)
    return sabr.hagan_vol(**args, return_info=True)


def _px(**kw):
    args = dict(F=F2, K=0.04, T=T2, r=R2, alpha=A2, beta=B2, rho=RHO2, nu=NU2)
    args.update(kw)
    return sabr.price(**args)


def _atm(**kw):
    args = dict(F=F2, T=T2, alpha=A2, beta=B2, rho=RHO2, nu=NU2)
    args.update(kw)
    return sabr.hagan_atm_vol(**args)


def _alpha(**kw):
    args = dict(sigma_atm=0.137, F=F2, T=T2, beta=B2, rho=RHO2, nu=NU2)
    args.update(kw)
    return sabr.alpha_from_atm(**args, return_info=True)


# ------------------------------------------------------------------------------------------------ R1
def test_r1_scalars_give_python_floats():
    vol, info = _vol()
    assert type(vol) is float and type(info["code"]) is str and type(info["correction_factor"]) is float
    assert type(_atm()) is float
    a, ainfo = _alpha()
    assert type(a) is float and type(ainfo["code"]) is str and type(ainfo["branch_max"]) is float
    res = _px()
    assert type(res.price) is float
    assert type(res.diagnostics["sigma_b"]) is float and type(res.diagnostics["codes"]) is str
    # numpy scalars count as 0-d
    assert type(sabr.hagan_vol(np.float64(0.04), F2, T2, A2, B2, RHO2, NU2)) is float


def test_r1_one_element_arrays_stay_arrays():
    vol, info = _vol(K=np.array([0.04]))
    assert isinstance(vol, np.ndarray) and vol.shape == (1,) and info["code"].shape == (1,)
    assert _atm(T=np.array([T2])).shape == (1,)
    a, ainfo = _alpha(sigma_atm=np.array([0.137]))
    assert a.shape == (1,) and ainfo["code"].shape == (1,) and ainfo["roots"].shape == (1,)
    res = _px(K=[0.04])
    assert res.price.shape == (1,) and res.diagnostics["sigma_b"].shape == (1,)


@pytest.mark.parametrize("name", ["K", "F", "T", "alpha", "beta", "rho", "nu"])
def test_r1_every_argument_broadcasts_in_hagan_vol(name):
    base = dict(K=0.04, F=F2, T=T2, alpha=A2, beta=B2, rho=RHO2, nu=NU2)
    vals = np.array([base[name], base[name]])[:, None] * np.ones((2, 3)) if name != "rho" else \
        np.array([[RHO2], [0.1]]) * np.ones((2, 3))
    vol, info = _vol(**{name: vals})
    assert vol.shape == (2, 3) and info["code"].shape == (2, 3)
    scalar = sabr.hagan_vol(**{**base, name: float(vals[1, 0])})
    assert abs(vol[1, 0] - scalar) <= 1e-15 * scalar


@pytest.mark.parametrize("name", ["F", "K", "T", "r", "alpha", "beta", "rho", "nu"])
def test_r1_every_argument_broadcasts_in_price(name):
    base = dict(F=F2, K=0.04, T=T2, r=R2, alpha=A2, beta=B2, rho=RHO2, nu=NU2)
    kw = {"K": np.array([0.04, 0.05, 0.06])}
    kw[name] = np.full((2, 1), base[name])
    res = _px(**kw)
    assert res.price.shape == ((2, 1) if name == "K" else (2, 3))
    assert res.diagnostics["codes"].shape == res.price.shape


# ------------------------------------------------------------------------------- domain and D-inf
@pytest.mark.parametrize("fn", [_vol, _px, _atm, _alpha])
@pytest.mark.parametrize("value", [0.0, -0.01])
def test_nonpositive_forward_raises_naming_F_and_shifted_sabr(fn, value):
    with pytest.raises(ValueError, match=r"(?s)\bF\b.*shifted SABR"):
        fn(F=value)


@pytest.mark.parametrize("fn", [_vol, _px])
@pytest.mark.parametrize("value", [0.0, -1.0, np.array([0.04, 0.0])])
def test_nonpositive_strike_raises_naming_K_and_shifted_sabr(fn, value):
    with pytest.raises(ValueError, match=r"(?s)\bK\b.*shifted SABR"):
        fn(K=value)


@pytest.mark.parametrize("fn, names", [
    (_vol, ("K", "F", "T", "alpha", "beta", "rho", "nu")),
    (_px, ("F", "K", "T", "r", "alpha", "beta", "rho", "nu")),
    (_atm, ("F", "T", "alpha", "beta", "rho", "nu")),
    (_alpha, ("sigma_atm", "F", "T", "beta", "rho", "nu")),
])
@pytest.mark.parametrize("inf", [np.inf, -np.inf])
def test_infinite_inputs_raise_naming_the_argument(fn, names, inf):
    for name in names:
        with pytest.raises(ValueError, match=rf"\b{name}\b"):
            fn(**{name: inf})
        with pytest.raises(ValueError, match=rf"\b{name}\b"):
            fn(**{name: np.array([0.5, inf])})


@pytest.mark.parametrize("fn, names", [
    (_vol, ("K", "F", "T", "alpha", "beta", "rho", "nu")),
    (_px, ("F", "K", "T", "r", "alpha", "beta", "rho", "nu")),
    (_atm, ("F", "T", "alpha", "beta", "rho", "nu")),
    (_alpha, ("sigma_atm", "F", "T", "beta", "rho", "nu")),
])
def test_bools_are_refused(fn, names):
    for name in names:
        with pytest.raises(ValueError, match=rf"\b{name}\b"):
            fn(**{name: True})


@pytest.mark.parametrize("name, value", [
    ("rho", 1.0), ("rho", -1.0), ("rho", 1.5), ("beta", -0.1), ("beta", 1.1), ("alpha", 0.0), ("alpha", -0.1),
    ("nu", -1e-9), ("T", -1e-9)])
def test_out_of_domain_parameters_raise_naming_the_argument(name, value):
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        _vol(**{name: value})
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        _px(**{name: np.array([{"rho": 0.0, "beta": 0.5, "alpha": 0.03, "nu": 0.4, "T": 1.0}[name], value])})
    if name != "alpha":
        with pytest.raises(ValueError, match=rf"\b{name}\b"):
            _alpha(**{name: value})


@pytest.mark.parametrize("value", [0.0, -0.1])
def test_nonpositive_sigma_atm_raises(value):
    with pytest.raises(ValueError, match=r"\bsigma_atm\b"):
        _alpha(sigma_atm=value)


def test_non_numeric_and_none_raise_naming_the_argument():
    with pytest.raises(ValueError, match=r"\bnu\b"):
        _vol(nu=None)
    with pytest.raises(ValueError, match=r"\bK\b"):
        _px(K="100")


def test_boundary_values_are_valid():
    """β = 0 and 1, ν = 0, T = 0 and ρ close to ±1 are inside the domain."""
    for kw in ({"beta": 0.0}, {"beta": 1.0}, {"nu": 0.0}, {"T": 0.0}, {"rho": 0.999999}, {"rho": -0.999999}):
        vol, info = _vol(**kw)
        assert np.isfinite(vol) and info["code"] == "ok", kw


# ----------------------------------------------------------------------------------------------- NaN
@pytest.mark.parametrize("name", ["K", "F", "T", "alpha", "beta", "rho", "nu"])
def test_nan_propagates_cell_by_cell_in_hagan_vol(name):
    base = dict(K=0.04, F=F2, T=T2, alpha=A2, beta=B2, rho=RHO2, nu=NU2)
    vol, info = _vol(**{name: np.array([base[name], np.nan])})
    assert np.isfinite(vol[0]) and np.isnan(vol[1])
    assert info["code"].tolist() == ["ok", "nan_input"] and info["n_nan_input"] == 1


@pytest.mark.parametrize("name", ["F", "K", "T", "r", "alpha", "beta", "rho", "nu"])
def test_nan_propagates_cell_by_cell_in_price(name):
    base = dict(F=F2, K=0.04, T=T2, r=R2, alpha=A2, beta=B2, rho=RHO2, nu=NU2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = _px(**{name: np.array([base[name], np.nan])})
    assert np.isfinite(res.price[0]) and np.isnan(res.price[1])
    assert res.diagnostics["codes"].tolist() == ["ok", "nan_input"]


@pytest.mark.parametrize("name", ["sigma_atm", "F", "T", "beta", "rho", "nu"])
def test_nan_propagates_cell_by_cell_in_alpha_from_atm(name):
    base = dict(sigma_atm=0.137, F=F2, T=T2, beta=B2, rho=RHO2, nu=NU2)
    a, info = _alpha(**{name: np.array([base[name], np.nan])})
    assert np.isfinite(a[0]) and np.isnan(a[1])
    assert info["code"].tolist() == ["ok", "nan_input"]


def test_nan_scalar_in_atm_vol():
    assert np.isnan(_atm(alpha=np.nan))


# ----------------------------------------------------------------------------------------- keywords
def test_unknown_delta_convention_right_and_greeks_flag_raise():
    with pytest.raises(ValueError, match="delta_convention"):
        _px(delta_convention="sticky_delta")
    with pytest.raises(ValueError, match="right"):
        _px(right="straddle")
    with pytest.raises(ValueError, match="greeks"):
        _px(greeks="yes")
    for conv in sabr.DELTA_CONVENTIONS:
        assert _px(delta_convention=conv).diagnostics["delta_convention"] == conv


def test_no_runtime_warning_on_an_extreme_grid():
    """No RuntimeWarning from any branch of every ``np.where`` (SB3), even at extreme strikes and the
    breakdown region."""
    K = np.concatenate([np.geomspace(1e-300, 1e300, 61), [1.0]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for beta, rho, nu, T in ((0.0, -0.999, 5.0, 30.0), (0.5, 0.999, 0.0, 0.0), (1.0, -0.9, 1.5, 10.0),
                                 (0.3, 0.0, 2.0, 1.0)):
            vol, info = sabr.hagan_vol(K, 1.0, T, 0.2, beta, rho, nu, return_info=True)
            assert set(info["code"].tolist()) <= {"ok", "hagan_expansion_breakdown"}
            assert np.all(np.isnan(vol) == (info["code"] == "hagan_expansion_breakdown"))
            sabr.price(1.0, K, T, 0.03, 0.2, beta, rho, nu)
            sabr.hagan_atm_vol(K, T, 0.2, beta, rho, nu)
            sabr.alpha_from_atm(np.array([1e-8, 0.2, 50.0]), 1.0, T, beta, rho, nu)


# ------------------------------------------------------------------------------------------ params
def test_sabr_params_is_a_validated_value_type():
    p = sabr.SABRParams(alpha=0.03, beta=1, rho=-0.3, nu=0.4)
    assert type(p.beta) is float and p.beta == pytest.approx(1.0, abs=1e-15)
    assert p.as_kwargs() == {"alpha": 0.03, "beta": 1.0, "rho": -0.3, "nu": 0.4}
    assert p == sabr.SABRParams(alpha=0.03, beta=1.0, rho=-0.3, nu=0.4)
    assert hash(p) == hash(sabr.SABRParams(alpha=0.03, beta=1.0, rho=-0.3, nu=0.4))
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.alpha = 0.1  # type: ignore[misc]
    with pytest.raises(TypeError):
        sabr.SABRParams(0.03, 0.5, -0.3, 0.4)  # type: ignore[misc]  (keyword-only)
    assert sabr.SABRParams(alpha=np.float64(0.03), beta=0.0, rho=0.0, nu=0.0).nu == 0.0


@pytest.mark.parametrize("field, value", [
    ("alpha", 0.0), ("alpha", np.nan), ("alpha", np.inf), ("beta", 1.5), ("beta", True), ("beta", None),
    ("beta", "0.5"), ("rho", 1.0), ("rho", -1.0), ("nu", -0.1), ("nu", np.nan), ("nu", np.array([0.4]))])
def test_sabr_params_refuses_invalid_fields(field, value):
    kw = {"alpha": 0.03, "beta": 0.5, "rho": -0.3, "nu": 0.4, field: value}
    with pytest.raises(ValueError, match=rf"\b{field}\b"):
        sabr.SABRParams(**kw)


# ------------------------------------------------------------------------------------ Greeks and risks (G5)
GREEK_FIELDS = ("delta", "gamma", "vega", "theta", "rho")


def test_r1_greeks_and_risks_shapes():
    g = _px(greeks=True).greeks
    assert all(type(getattr(g, f)) is float for f in GREEK_FIELDS)
    assert all(type(v) is float for v in g.extras.values())
    g1 = _px(K=np.array([0.04]), greeks=True).greeks
    assert all(getattr(g1, f).shape == (1,) for f in GREEK_FIELDS)
    assert all(v.shape == (1,) for v in g1.extras.values())
    g2 = _px(K=np.array([[0.04], [0.05]]), T=np.array([1.0, 2.0, 3.0]), greeks=True).greeks
    assert all(getattr(g2, f).shape == (2, 3) for f in GREEK_FIELDS)
    assert all(v.shape == (2, 3) for v in g2.extras.values())
    rk = sabr.sabr_risks(F2, np.array([[0.04], [0.05]]), np.array([1.0, 2.0]), R2, A2, B2, RHO2, NU2, hold="atm")
    assert rk.rho_risk.shape == (2, 2) and rk.deltas["atm_fixed"].shape == (2, 2)
    assert rk.diagnostics["codes"].shape == (2, 2)


def test_greeks_with_array_right_broadcast():
    res = _px(K=np.array([0.04, 0.06]), right=np.array([["call"], ["put"]]), greeks=True)
    g = res.greeks
    assert g.delta.shape == (2, 2) and g.extras["delta_bartlett"].shape == (2, 2)
    diff = g.delta[0] - g.delta[1]                                   # call − put = DF = 1 (r = 0)
    assert np.all(np.abs(diff - 1.0) <= 1e-12), diff


@pytest.mark.parametrize("name", ["F", "K", "T", "r", "alpha", "beta", "rho", "nu"])
def test_nan_propagates_cell_by_cell_in_greeks_and_risks(name):
    base = dict(F=F2, K=0.04, T=T2, r=R2, alpha=A2, beta=B2, rho=RHO2, nu=NU2)
    base[name] = np.array([base[name], np.nan])
    res = sabr.price(**base, greeks=True)
    for f in ("delta", "vega", "theta"):
        v = getattr(res.greeks, f)
        assert np.isfinite(v[0]) and np.isnan(v[1]), f
    assert np.isfinite(res.greeks.gamma[0]) and np.isnan(res.greeks.gamma[1])
    rk = sabr.sabr_risks(**base)
    assert np.isfinite(rk.rho_risk[0]) and np.isnan(rk.rho_risk[1])
    assert rk.diagnostics["codes"].tolist() == ["ok", "nan_input"]


@pytest.mark.parametrize("hold", sabr.RISK_HOLDS)
def test_risks_input_policy(hold):
    with pytest.raises(ValueError, match="forward F"):
        sabr.sabr_risks(-1.0, 0.04, T2, R2, A2, B2, RHO2, NU2, hold=hold)
    with pytest.raises(ValueError, match="K"):
        sabr.sabr_risks(F2, np.inf, T2, R2, A2, B2, RHO2, NU2, hold=hold)
    with pytest.raises(ValueError, match="rho"):
        sabr.sabr_risks(F2, 0.04, T2, R2, A2, B2, 1.0, NU2, hold=hold)
    with pytest.raises(ValueError, match="right"):
        sabr.sabr_risks(F2, 0.04, T2, R2, A2, B2, RHO2, NU2, "straddle", hold=hold)
    with pytest.raises(ValueError, match="right"):
        sabr.sabr_risks(F2, 0.04, T2, R2, A2, B2, RHO2, NU2, np.array(["call", "bad"]), hold=hold)


def test_no_runtime_warning_from_greeks_on_an_extreme_grid():
    """Greeks and risks at extreme strikes, at ρ next to ±1, ν = 0 and in the breakdown region: no RuntimeWarning
    (SB3, VF4 pattern); breakdown cells are NaN."""
    K = np.concatenate([np.geomspace(1e-30, 1e30, 31), [1.0]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for beta, rho, nu, T in ((0.0, -0.99995, 5.0, 30.0), (0.5, 0.99995, 0.0, 0.0), (1.0, -0.9, 1.5, 10.0),
                                 (0.3, 0.0, 2.0, 1.0)):
            for conv in sabr.DELTA_CONVENTIONS:
                sabr.price(1.0, K, T, 0.03, 0.2, beta, rho, nu, "put", True, delta_convention=conv)
            for hold in sabr.RISK_HOLDS:
                sabr.sabr_risks(1.0, K, T, 0.03, 0.2, beta, rho, nu, hold=hold)


def test_nu_zero_uses_a_one_sided_step():
    """ν = 0: the ν bump stays ≥ 0 (one-sided), so nu_risk is finite."""
    res = sabr.price(100.0, np.array([80.0, 100.0, 120.0]), 1.0, 0.03, 0.2, 1.0, -0.5, 0.0, greeks=True)
    assert np.all(np.isfinite(res.greeks.extras["nu_risk"]))
    assert np.all(np.isfinite(res.greeks.extras["rho_risk"]))
