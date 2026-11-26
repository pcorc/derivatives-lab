"""Acceptance tests of ``dlab.greeks.shadow.shadow_greeks`` and ``ShadowGreeks`` (Phase 6 contract §9.2,
§9.3 G8, "FD identity", G9, "shadow input policy"; GS6).

Delta_sh = Delta + (s/S) vega and Gamma_sh = Gamma + 2 (s/S) vanna + (s/S)^2 volga are the exact total
derivatives of V(S, sigma0 + s (S - S0)/S0) at S0 (linear in dS/S0); along the log path the second
derivative is Gamma_sh - s vega / S^2; the eta coefficient of the second-order expansion is
vanna + (s/S) volga, not the spec's vanna alone (ERRATA GV-05).

Golden values: ``dlab.tests._p6_oracle.greeks_ladder`` (own BSM to second order, ``shadow_greeks``,
``shadow_fd`` central differences of its own BS price, ``eta_fd``, ``display``), computed inside the
tests; the library Greeks enter only as inputs.

Sources: Phase 6 interface contract §0.3 GS6, §0.5 (labels, R1), §9.2, §9.3; SPEC_GREEKS §3.6, §6 A5;
ERRATA GV-05, HP-28.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from dlab.core.result import GreekVector
from dlab.greeks import bsm
from dlab.greeks import shadow as SH
from dlab.greeks.units import ConventionSet, DisplayGreeks, from_display
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import greeks_ladder as O

G8 = O.GOLDENS["G8"].setup
S0, K, T, R, SIG, Q = G8["S"], G8["K"], G8["T"], G8["r"], G8["sigma"], G8["q"]
BETAS = tuple(G8["betas"])
BASE = ("delta", "gamma", "vega", "vanna", "volga")


def _lib(right, S=S0, order=2):
    return bsm.price(S, K, T, R, SIG, Q, right, greeks=True, order=order).greeks


def _orc(right, S=S0):
    return O.bs_greeks(S, K, T, R, SIG, Q, right)


# --------------------------------------------------------------------------------------------- #
# G8: closed forms vs the oracle
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("right", ["call", "put"])
@pytest.mark.parametrize("beta", BETAS)
def test_g8_shadow_greeks_match_the_oracle(right, beta):
    """G8 (S = K = 100, tau .25, r .05, q .02, sigma .2): Delta_sh and Gamma_sh at beta -0.8 / -2.0 / +0.5
    equal the oracle's closed forms on the oracle's own base Greeks (rtol 1e-12); the base Greeks are
    carried through unchanged."""
    o = _orc(right)
    sh = SH.shadow_greeks(_lib(right), spot=S0, beta=beta)
    want = O.shadow_greeks(o["delta"], o["gamma"], o["vega"], o["vanna"], o["volga"], spot=S0,
                           beta=beta)
    assert_close(sh.delta_shadow, want["delta_shadow"], rtol=1e-12)
    assert_close(sh.gamma_shadow, want["gamma_shadow"], rtol=1e-12)
    assert_close(sh.diagnostics["eta_coefficient"], want["eta_coefficient"], rtol=1e-12)
    assert_close(sh.diagnostics["log_path_gamma"], want["log_path_gamma"], rtol=1e-12)
    for f in BASE:
        assert_close(getattr(sh, f), o[f], rtol=1e-12, label=f)
    assert_close(sh.beta, beta, rtol=1e-15)
    assert_close(sh.spot, S0, rtol=1e-15)
    g = O.GOLDENS["G8"].values
    assert_close(sh.delta_shadow, g["shadow"][right][beta]["delta_shadow"], rtol=1e-11)
    assert_close(sh.gamma_shadow, g["shadow"][right][beta]["gamma_shadow"], rtol=1e-11)


def test_g8_base_greeks_equal_the_golden_inputs():
    g = O.GOLDENS["G8"].values["base"]
    for right in ("call", "put"):
        lib = _lib(right)
        for f in BASE:
            assert_close(getattr(lib, f), g[right][f], rtol=1e-12, label=f"{right} {f}")


# --------------------------------------------------------------------------------------------- #
# FD identity: total derivatives along sigma(S)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("right", ["call", "put"])
@pytest.mark.parametrize("beta", BETAS)
def test_shadow_greeks_are_the_total_derivatives_along_sigma_of_s(right, beta):
    """Central differences (h 1e-3) of the oracle's V(S, sigma0 + beta (S - S0)/S0) at S0 equal
    Delta_sh and Gamma_sh (atol 1e-7; measured <= 2.1e-9 / 3.2e-8); along sigma0 + beta ln(S/S0) the
    second difference equals Gamma_sh - beta vega / S^2 (the log path, atol 1e-7)."""
    sh = SH.shadow_greeks(_lib(right), spot=S0, beta=beta)
    d1, d2 = O.shadow_fd(S0, K, T, R, SIG, Q, right, beta, path="linear", h=G8["h"])
    assert_close(sh.delta_shadow, d1, atol=1e-7)
    assert_close(sh.gamma_shadow, d2, atol=1e-7)
    l1, l2 = O.shadow_fd(S0, K, T, R, SIG, Q, right, beta, path="log", h=G8["h"])
    assert_close(sh.diagnostics["log_path_gamma"], l2, atol=1e-7)
    assert_close(sh.delta_shadow, l1, atol=1e-7)           # first derivative: both paths agree
    # the log-path gamma is not Gamma_sh (the difference beta vega / S^2 is material)
    assert abs(sh.gamma_shadow - sh.diagnostics["log_path_gamma"]) > 1e-4


@pytest.mark.parametrize("beta", BETAS)
def test_put_and_call_shadow_deltas_differ_by_the_dividend_discount(beta):
    """Vega, vanna, volga and gamma are equal for a call and a put, so Delta_sh(call) - Delta_sh(put) =
    e^{-q tau} (parity) and the shadow gammas are equal."""
    c = SH.shadow_greeks(_lib("call"), spot=S0, beta=beta)
    p = SH.shadow_greeks(_lib("put"), spot=S0, beta=beta)
    assert_close(c.delta_shadow - p.delta_shadow, math.exp(-Q * T), rtol=1e-13)
    assert_close(c.gamma_shadow, p.gamma_shadow, rtol=1e-13)


def test_zero_beta_gives_the_plain_greeks():
    lib = _lib("call")
    sh = SH.shadow_greeks(lib, spot=S0, beta=0.0)
    assert_close(sh.delta_shadow, lib.delta, rtol=1e-15)
    assert_close(sh.gamma_shadow, lib.gamma, rtol=1e-15)
    assert_close(sh.diagnostics["eta_coefficient"], lib.vanna, rtol=1e-15)


# --------------------------------------------------------------------------------------------- #
# G9: the eta coefficient (GV-05)
# --------------------------------------------------------------------------------------------- #
def test_g9_eta_coefficient_is_vanna_plus_beta_over_s_volga():
    """G9: vanna + (beta/S) volga = -0.05169458 at beta -0.8 equals the mixed central difference
    d2V / (dS d eta) of V(S0 + dS, sigma0 + beta dS/S0 + eta) (atol 1e-5; FD -0.05169534); the spec's
    vanna alone (-0.04923293) misses it by 2.5e-3 (ERRATA GV-05)."""
    s = O.GOLDENS["G9"].setup
    sh = SH.shadow_greeks(_lib(s["right"]), spot=s["S"], beta=s["beta"])
    fd = O.eta_fd(s["S"], s["K"], s["T"], s["r"], s["sigma"], s["q"], s["right"], s["beta"],
                  h=s["h"], e=s["e"])
    eta = sh.diagnostics["eta_coefficient"]
    assert_close(eta, fd, atol=1e-5)
    assert_close(eta, O.GOLDENS["G9"].values["eta_coefficient"], rtol=1e-11)
    assert abs(eta - sh.vanna) > 2e-3                     # the vanna-alone coefficient is off
    assert abs(sh.vanna - fd) > 2e-3
    assert "GV-05" in sh.diagnostics["gv05_note"]


# --------------------------------------------------------------------------------------------- #
# R1 shapes, broadcasting, SpotVolBeta input
# --------------------------------------------------------------------------------------------- #
def test_r1_scalars_give_floats():
    sh = SH.shadow_greeks(_lib("call"), spot=S0, beta=-0.8)
    for name in ("delta_shadow", "gamma_shadow", "delta", "gamma", "vega", "vanna", "volga", "beta",
                 "spot"):
        assert isinstance(getattr(sh, name), float), name
    assert isinstance(sh.diagnostics["eta_coefficient"], float)


def test_r1_broadcasts_greek_arrays_spot_and_beta():
    S = np.array([90.0, 100.0, 110.0])
    lib = bsm.price(S, K, T, R, SIG, Q, "call", greeks=True, order=2).greeks
    b = np.array([[-0.8], [0.5]])
    sh = SH.shadow_greeks(lib, spot=S, beta=b)
    assert sh.delta_shadow.shape == (2, 3) and sh.gamma_shadow.shape == (2, 3)
    o = _orc("call", S)
    for i, beta in enumerate((-0.8, 0.5)):
        w = O.shadow_greeks(o["delta"], o["gamma"], o["vega"], o["vanna"], o["volga"], spot=S,
                            beta=beta)
        assert_close(sh.delta_shadow[i], w["delta_shadow"], rtol=1e-12)
        assert_close(sh.gamma_shadow[i], w["gamma_shadow"], rtol=1e-12)
        assert_close(sh.diagnostics["eta_coefficient"][i], w["eta_coefficient"], rtol=1e-12)
    for name in ("delta_shadow", "gamma_shadow", "beta", "spot"):
        arr = getattr(sh, name)
        assert not arr.flags.writeable
        with pytest.raises(ValueError):
            arr[0, 0] = 1.0
    one = SH.shadow_greeks(_lib("call"), spot=S0, beta=np.array([-0.8]))
    assert one.delta_shadow.shape == (1,)                  # (1,) stays (1,)


def test_spot_vol_beta_input_uses_latest_and_carries_its_provenance():
    spot, iv = O.synthetic_spot_iv(300, -0.8, seed=7)
    svb = SH.trailing_spot_vol_beta(spot, iv, window=60, iv_tag="fixed_strike")
    sh = SH.shadow_greeks(_lib("call"), spot=S0, beta=svb)
    ref = SH.shadow_greeks(_lib("call"), spot=S0, beta=svb.latest)
    assert_close(sh.delta_shadow, ref.delta_shadow, rtol=1e-15)
    assert_close(sh.beta, svb.latest, rtol=1e-15)
    p = sh.beta_provenance
    assert p["source"] == "SpotVolBeta" and p["iv_tag"] == "fixed_strike"
    assert p["estimator"] == "rolling_ols" and p["point_in_time"] is True
    assert p["latest_index"] == svb.latest_index and p["measure"] == "P"
    given = SH.shadow_greeks(_lib("call"), spot=S0, beta=-0.8).beta_provenance
    assert given["source"] == "given"


# --------------------------------------------------------------------------------------------- #
# labels, units, display
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("gm", ["Q", "Q-model:quote_ladder_sticky_strike", "Q-model-free"])
def test_mixed_labels(gm):
    """delta / gamma / vega / vanna / volga -> (greeks_measure,); beta -> ("P",); the shadow fields ->
    (greeks_measure, "P") (contract §0.5; owner question 5)."""
    sh = SH.shadow_greeks(_lib("call"), spot=S0, beta=-0.8, greeks_measure=gm)
    assert dict(sh.measures) == {"delta": (gm,), "gamma": (gm,), "vega": (gm,), "vanna": (gm,),
                                 "volga": (gm,), "beta": ("P",), "delta_shadow": (gm, "P"),
                                 "gamma_shadow": (gm, "P")}
    assert sh.diagnostics["measures"]["eta_coefficient"] == (gm, "P")
    assert sh.vol_basis == "bs_iv"
    assert set(sh.units) >= {"delta_shadow", "gamma_shadow", "beta"}
    assert "per unit simple return" in sh.units["beta"]
    assert "total derivative" in sh.units["gamma_shadow"]


def test_display_goes_through_units_with_the_shadow_delta_and_gamma():
    sh = SH.shadow_greeks(_lib("call"), spot=S0, beta=-0.8)
    conv = ConventionSet()
    d = sh.to_display(quantity=-10.0, multiplier=100.0, conventions=conv)
    want = O.display({"delta": sh.delta_shadow, "gamma": sh.gamma_shadow, "vega": sh.vega,
                      "vanna": sh.vanna, "volga": sh.volga}, spot=S0, units=-1000.0)
    for k in ("delta_units", "delta_dollars", "gamma_units", "gamma_pnl_1pct", "vega", "vanna",
              "volga"):
        assert_close(d[k], want[k], rtol=1e-13, label=k)


@pytest.mark.parametrize("gamma_conv, gamma_key", [("pnl_1pct", "gamma_pnl_1pct"),
                                                     ("cash_1pct", "cash_gamma_1pct")])
@pytest.mark.parametrize("gm", ["Q", "Q-model:heston"])
def test_display_values_carry_the_mixed_label_of_their_source(gm, gamma_conv, gamma_key):
    """Review R5-01: every display key carries a measure label (AGENTS hard rule; contract §9.2
    "labelled with the mixed tuple", §0.5). Expected labels written out from the contract table, not
    read from the code: delta / gamma display keys come from Delta_sh / Gamma_sh -> (gm, "P"); vega,
    vanna, volga keys are unchanged Q Greeks -> (gm,)."""
    sh = SH.shadow_greeks(_lib("call"), spot=S0, beta=-0.8, greeks_measure=gm)
    conv = ConventionSet(futures_multiplier=50.0, gamma=gamma_conv)
    d = sh.to_display(quantity=-10.0, multiplier=100.0, conventions=conv)
    mixed, plain = (gm, "P"), (gm,)
    want = {"delta_units": mixed, "delta_dollars": mixed, "delta_futures": mixed,
            "gamma_units": mixed, gamma_key: mixed, "gamma_futures_1pct": mixed, "vega": plain,
            "vanna": plain, "vanna_futures": plain, "volga": plain}
    assert set(d.values) == set(want)
    assert dict(d.measures) == want
    with pytest.raises(TypeError):
        d.measures["vega"] = ("P",)
    assert str(mixed) in repr(d)
    assert isinstance(d, DisplayGreeks)                       # still a DisplayGreeks: round trip
    back = from_display(d)
    assert_close(back.delta, sh.delta_shadow, rtol=1e-13, label="delta round trip")
    assert_close(back.gamma, sh.gamma_shadow, rtol=1e-13, label="gamma round trip")


def test_shadow_display_refuses_missing_or_malformed_labels():
    """ShadowDisplayGreeks validates its labels: exactly one label tuple per display key, each a
    non-empty tuple of valid measure labels (no silent unlabelled value)."""
    d = SH.shadow_greeks(_lib("call"), spot=S0, beta=-0.8).to_display()
    base = dict(spot=d.spot, quantity=d.quantity, multiplier=d.multiplier,
                conventions=d.conventions, vega_kind=d.vega_kind)
    full = dict(d.measures)
    SH.ShadowDisplayGreeks(d.values, **base, measures=full)               # the valid case
    short = {k: v for k, v in full.items() if k != "vega"}
    with pytest.raises(ValueError, match="measures"):
        SH.ShadowDisplayGreeks(d.values, **base, measures=short)
    with pytest.raises(ValueError, match="measures"):
        SH.ShadowDisplayGreeks(d.values, **base, measures={**full, "vega": ()})
    with pytest.raises(ValueError):
        SH.ShadowDisplayGreeks(d.values, **base, measures={**full, "vega": ("nonsense",)})


def test_result_is_frozen_and_identity_compared():
    sh = SH.shadow_greeks(_lib("call"), spot=S0, beta=-0.8)
    with pytest.raises(dataclasses.FrozenInstanceError):
        sh.beta = 1.0
    with pytest.raises(TypeError):
        sh.measures["beta"] = ("Q",)
    again = SH.shadow_greeks(_lib("call"), spot=S0, beta=-0.8)
    assert sh != again and sh == sh


# --------------------------------------------------------------------------------------------- #
# input policy
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("missing", ["vanna", "volga", "vega", "delta", "gamma"])
def test_missing_greek_raises_naming_the_field(missing):
    full = {f: getattr(_lib("call"), f) for f in BASE}
    full[missing] = None
    gv = GreekVector(**full)
    with pytest.raises(ValueError, match=rf"greeks\.{missing}\b"):
        SH.shadow_greeks(gv, spot=S0, beta=-0.8)
    with pytest.raises(ValueError, match=r"greeks\.vanna"):
        SH.shadow_greeks(_lib("call", order=1), spot=S0, beta=-0.8)     # order 1: no vanna


def test_vega_kind_and_vol_basis_refusals():
    lib = _lib("call")
    for vk in ("sqrt_v0", "normal_sigma"):
        gv = dataclasses.replace(lib, vega_kind=vk)
        with pytest.raises(ValueError, match="vega_kind"):
            SH.shadow_greeks(gv, spot=S0, beta=-0.8)
    for vb in ("model:heston:sqrt_v0", "model:merton:sigma", "model:law:laplace:sigma", None):
        with pytest.raises(ValueError, match="vol_basis"):
            SH.shadow_greeks(lib, spot=S0, beta=-0.8, vol_basis=vb)


@pytest.mark.parametrize("kw, name", [
    ({"greeks": "delta"}, "greeks"),
    ({"spot": 0.0}, "spot"),
    ({"spot": -1.0}, "spot"),
    ({"spot": np.inf}, "spot"),
    ({"spot": True}, "spot"),
    ({"beta": np.inf}, "beta"),
    ({"beta": True}, "beta"),
    ({"beta": None}, "beta"),
    ({"beta": "x"}, "beta"),
    ({"greeks_measure": "P"}, "greeks_measure"),
    ({"greeks_measure": "traded"}, "greeks_measure"),
    ({"greeks_measure": "P-forecast:garch11-normal"}, "greeks_measure"),
    ({"greeks_measure": 1}, "greeks_measure"),
])
def test_shadow_input_policy(kw, name):
    args = {"greeks": _lib("call"), "spot": S0, "beta": -0.8}
    args.update(kw)
    g = args.pop("greeks")
    with pytest.raises(ValueError, match=rf"(^|[^\w.]){name}\b"):
        SH.shadow_greeks(g, **args)


def test_nan_propagates_cell_by_cell():
    sh = SH.shadow_greeks(_lib("call"), spot=np.array([S0, np.nan]), beta=-0.8)
    assert np.isnan(sh.delta_shadow[1]) and np.isfinite(sh.delta_shadow[0])
    sh = SH.shadow_greeks(_lib("call"), spot=S0, beta=np.array([-0.8, np.nan]))
    assert np.isnan(sh.gamma_shadow[1]) and np.isfinite(sh.gamma_shadow[0])


def test_beta_without_a_finite_estimate_is_refused():
    spot, iv = O.synthetic_spot_iv(80, -0.8, seed=3)
    iv = np.where(np.arange(iv.size) % 2 == 0, iv, np.nan)            # every pair has a NaN leg
    svb = SH.trailing_spot_vol_beta(spot, iv, window=20)
    assert math.isnan(svb.latest) and svb.latest_index == -1
    with pytest.raises(ValueError, match="beta"):
        SH.shadow_greeks(_lib("call"), spot=S0, beta=svb)


def test_module_docstring():
    doc = SH.__doc__
    for text in ("GV-05", "GV-30", "HP-28", "[X]", "Sources:", "Limitations", "log path",
                 "point in time", "beta[k - 1]", "dlab.greeks.units", "R1"):
        assert text in doc, text
    for name in ("shadow_greeks", "trailing_spot_vol_beta"):
        assert getattr(SH, name).__doc__
