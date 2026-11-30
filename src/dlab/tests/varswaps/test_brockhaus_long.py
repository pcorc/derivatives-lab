"""Brockhaus-Long Taylor strike ``brockhaus_long`` [H] (contract §10.1 VC4, VC-G2; ERRATA VS-08).

K_vol ~ K_var - Var(sigma_R^2) / (8 K_var^3) in vol pts / var pts^2. Goldens: the ``_p7_oracle.varswap``
formula with the exact CIR Var X (VC-G2), the oracle sd(X)/E(X) and taylor_unreliable flags, and the sign
grid check BL <= exact + 1e-7 vol pts (BL is not a one-sided bound: VS-08 clarification).

Sources: Phase 7 interface contract §0.3 VC4, VC7, §0.5 (BrockhausLong labels), §10.2 VC-G2; SPEC_variance_
swaps §3.7; catalog VS.C11; ERRATA VS-08, VS-20.
"""
from __future__ import annotations

import dataclasses
import math

import pytest

from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import varswap as O
from dlab.varswaps import convexity as C

BASE = dict(kappa=2.0, theta=0.04, v0=0.04, T=1.0)


@pytest.mark.parametrize("k_var,var", [(20.0, 0.0), (20.0, 1234.5), (24.8, 1e5), (5.0, 7.0)])
def test_formula_matches_the_oracle(k_var, var):
    r = C.brockhaus_long(k_var, var)
    assert_close(r.k_vol, O.brockhaus_long(k_var, var), rtol=1e-14, atol=1e-14)
    assert_close(r.adjustment, var / (8.0 * k_var**3), rtol=1e-14, atol=1e-300)
    assert_close(r.sd_over_mean, math.sqrt(var) / k_var**2, rtol=1e-14, atol=1e-300)


@pytest.mark.parametrize("i,xi", list(enumerate(O.VC_G1_XI)))
def test_vc_g2_with_the_exact_variance(i, xi):
    ref = O.brockhaus_long_heston(xi=xi, **BASE)
    mo = C.integrated_variance_moments(xi=xi, **BASE)
    var_pts2 = mo.var_x * 1e8                               # var pts^2 = (1e4)^2 x decimal variance^2
    r = C.brockhaus_long(100.0 * math.sqrt(mo.e_x), var_pts2)
    assert_close(r.k_vol, ref["k_vol_bl"], rtol=1e-9)
    assert_close(r.sd_over_mean, ref["sd_over_mean"], rtol=1e-12)
    assert r.taylor_unreliable is ref["taylor_unreliable"]
    assert r.taylor_unreliable is (xi >= 0.4)               # VC-G2: unreliable from xi .4


@pytest.mark.slow
def test_bl_is_below_exact_up_to_1e_7_on_the_sign_grid():
    """VC-G2 sign grid (kappa {1, 2}, v0 {.04, .09}, T {.25, 1}, all VC-G1 xi): BL <= exact + 1e-7."""
    for (kappa, theta, v0, T) in O.VC_G2_SIGN_GRID:
        for xi in O.VC_G1_XI:
            r = C.vol_swap_strike(T, kappa=kappa, theta=theta, xi=xi, v0=v0)
            assert r.brockhaus_long <= r.k_vol + 1e-7, (kappa, v0, T, xi, r.brockhaus_long - r.k_vol)


def test_bl_is_below_exact_on_a_reduced_grid():
    """Non-slow reduction of the sign grid, including the cell where BL exceeds exact by ~2e-8."""
    for (kappa, v0, T) in ((1.0, 0.09, 0.25), (2.0, 0.04, 1.0)):
        for xi in (0.05, 0.1, 0.8):
            r = C.vol_swap_strike(T, kappa=kappa, theta=0.04, xi=xi, v0=v0)
            assert r.brockhaus_long <= r.k_vol + 1e-7


def test_labels_tag_and_model_dependence():
    r = C.brockhaus_long(20.0, 100.0)
    assert r.model_dependent is True and r.tag == "[H]"
    assert r.measures["k_vol"] == ("Q-model:heston",)
    assert set(r.measures) <= {"k_vol", "adjustment", "sd_over_mean"}
    for f in ("k_vol", "adjustment", "sd_over_mean"):
        assert f in r.units and type(getattr(r, f)) is float
    mixed = C.brockhaus_long(20.0, 100.0, k_var_measure="Q-model-free", var_measure="Q-model:heston")
    assert mixed.measures["k_vol"] == ("Q-model-free", "Q-model:heston")
    assert not hasattr(mixed, "measure")
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.k_vol = 1.0                                       # type: ignore[misc]


@pytest.mark.parametrize("kw,name", [
    (dict(k_var=0.0, var_sigma2=1.0), "k_var"),
    (dict(k_var=-1.0, var_sigma2=1.0), "k_var"),
    (dict(k_var=math.inf, var_sigma2=1.0), "k_var"),
    (dict(k_var=math.nan, var_sigma2=1.0), "k_var"),
    (dict(k_var=True, var_sigma2=1.0), "k_var"),
    (dict(k_var=None, var_sigma2=1.0), "k_var"),
    (dict(k_var=20.0, var_sigma2=-1.0), "var_sigma2"),
    (dict(k_var=20.0, var_sigma2=-math.inf), "var_sigma2"),
    (dict(k_var=20.0, var_sigma2=None), "var_sigma2"),
    (dict(k_var=[20.0], var_sigma2=1.0), "k_var"),
    (dict(k_var=20.0, var_sigma2=1.0, k_var_measure="Q-model: heston"), "k_var_measure"),
    (dict(k_var=20.0, var_sigma2=1.0, var_measure="nonsense"), "var_measure"),
])
def test_input_policy(kw, name):
    with pytest.raises(ValueError, match=name):
        C.brockhaus_long(**kw)
