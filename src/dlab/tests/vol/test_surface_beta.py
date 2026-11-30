"""``dlab.vol.surface``: smile dynamics and the skew-implied spot-vol beta (Phase 7 contract §2.2 row
SF-G9 "smile dynamics (GV-30)"; SF10).

Goldens: the oracle's ``smile_dynamics_beta``, ``log_moneyness_skew_sigma`` (the LogMoneynessSkew form,
sigma = .16 - .088 ln(K/F)), ``sfg9_skew`` (the exact skew -slope atm and the PCHIP / natural-cubic
skews from the same 41 nodes), and in-test scipy interpolants on the slice nodes. The chain is built
with ``data.synthetic.bs_chain`` (a Phase 2 API).

Sources: SPEC_GREEKS §3.6 via ERRATA GV-30; Phase 6 contract §14 (deferral); contract SF10.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.interpolate import PchipInterpolator

from dlab.data.synthetic import bs_chain
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import surface as O
from dlab.vol.surface import SMILE_DYNAMICS, SkewBeta, build_surface, skew_spot_vol_beta, smile_dynamics_beta

S, R, Q = 100.0, 0.03, 0.01
TAU = O.SFG9["tau"]


@pytest.mark.parametrize("rule", O.SMILE_RULES)
def test_sfg9_smile_dynamics_beta_kernel(rule):
    """SF-G9: smile_dynamics_beta(-0.088, rule) = 0 / +0.088 / -0.088 (oracle) for sticky strike /
    moneyness / local vol."""
    skew = O.SFG9["skew_input"]
    expect = O.compute_golden("SF-G9")["beta_input"][rule]
    got = smile_dynamics_beta(skew, rule)
    assert isinstance(got, float)
    assert_close(got, expect, rtol=1e-12, atol=1e-300)
    assert_close(got, {"sticky_strike": 0.0, "sticky_moneyness": 0.088,
                       "sticky_local_vol": -0.088}[rule], rtol=1e-12, atol=1e-300)


def test_smile_dynamics_beta_r1_nan_and_rule_validation():
    assert set(SMILE_DYNAMICS) == set(O.SMILE_RULES)
    x = np.array([[-0.1, 0.0, np.nan]])
    for rule in SMILE_DYNAMICS:
        out = smile_dynamics_beta(x, rule)
        assert out.shape == (1, 3)
        assert math.isnan(out[0, 2])
        assert_close(out[0, :2], O.smile_dynamics_beta(x[0, :2], rule), rtol=1e-15, atol=1e-300)
    assert smile_dynamics_beta(np.array([0.1]), "sticky_strike").shape == (1,)
    with pytest.raises(ValueError, match="rule"):
        smile_dynamics_beta(-0.088, "sticky_delta")
    with pytest.raises(ValueError, match="rule"):
        smile_dynamics_beta(-0.088, None)
    with pytest.raises(ValueError, match="skew"):
        smile_dynamics_beta(np.inf, "sticky_strike")


@pytest.fixture(scope="module")
def skew_surface():
    """sigma = .16 - .088 ln(K/F), tau .5, 41 strikes K = F (1 + x), x = linspace(-.2, .2, 41)."""
    F = S * math.exp((R - Q) * TAU)
    x = np.linspace(-O.SFG9["half_width"], O.SFG9["half_width"], O.SFG9["n_strikes"])

    def sigma(K, tau):
        return O.log_moneyness_skew_sigma(K, S * np.exp((R - Q) * tau))

    snap = bs_chain(S, R, Q, sigma, [TAU], F * (1.0 + x), rel_spread=0.02)
    return {"F": F, "pchip": build_surface(snap), "cubic": build_surface(snap, interpolation="cubic")}


@pytest.mark.parametrize("kind", ["pchip", "cubic"])
@pytest.mark.parametrize("rule", O.SMILE_RULES)
def test_sfg9_skew_spot_vol_beta_at_the_forward(skew_surface, kind, rule):
    """SF-G9: skew at F = -0.088 (rtol 2e-3; the interpolant's slope from 41 nodes, equal to the
    oracle's same-interpolant skew to 1e-8), beta = smile_dynamics_beta(skew, rule) (rtol 1e-12)."""
    g = O.compute_golden("SF-G9")
    surf = skew_surface[kind]
    sb = skew_spot_vol_beta(surf, TAU, rule=rule)
    assert isinstance(sb, SkewBeta)
    assert sb.rule == rule
    assert_close(sb.k, 0.0, atol=1e-15)
    assert_close(sb.K, skew_surface["F"], rtol=1e-12)
    assert_close(sb.tau, TAU, rtol=1e-15)
    assert_close(sb.skew, g["skew_exact"], rtol=2e-3)
    assert_close(sb.skew, g[f"skew_{kind}"], rtol=1e-8)
    assert_close(sb.beta, float(O.smile_dynamics_beta(sb.skew, rule)), rtol=1e-12, atol=1e-300)
    assert sb.measures["skew"] == ("Q-model-free",)
    assert set(sb.units) >= {"skew", "beta"}


def test_skew_at_a_given_strike_equals_the_slice_interpolant_slope(skew_surface):
    """skew = w'(k)/(2 sigma tau) at K from the slice interpolant (scipy PCHIP on the slice nodes)."""
    surf = skew_surface["pchip"]
    s = surf.slices[0]
    K = 0.93 * skew_surface["F"]
    sb = skew_spot_vol_beta(surf, TAU, rule="sticky_moneyness", K=K)
    p = PchipInterpolator(s.k, s.w)
    k = math.log(K / s.F)
    expect = float(O.skew_from_w(p(k, 1), math.sqrt(float(p(k)) / TAU), TAU))
    assert_close(sb.skew, expect, rtol=1e-12)
    assert_close(sb.beta, -expect, rtol=1e-12)
    assert_close(sb.skew, -0.088, rtol=5e-3)


def test_skew_spot_vol_beta_validation(skew_surface):
    surf = skew_surface["pchip"]
    with pytest.raises(ValueError, match="rule"):
        skew_spot_vol_beta(surf, TAU)                        # rule is required: no default
    with pytest.raises(ValueError, match="rule"):
        skew_spot_vol_beta(surf, TAU, rule="sticky_delta")
    with pytest.raises(ValueError, match="tau"):
        skew_spot_vol_beta(surf, 0.3, rule="sticky_strike")  # not a slice tau
    with pytest.raises(ValueError, match="K"):
        skew_spot_vol_beta(surf, TAU, rule="sticky_strike", K=10.0)   # outside the strike range
    with pytest.raises(ValueError, match="K"):
        skew_spot_vol_beta(surf, TAU, rule="sticky_strike", K=-1.0)
    with pytest.raises(ValueError, match="surface"):
        skew_spot_vol_beta("not a surface", TAU, rule="sticky_strike")
