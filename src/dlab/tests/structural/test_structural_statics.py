"""Paper comparative statics of the corporate-liability lens (ERRATA BS-12; contract §9.3 "Statics").

Black-Scholes (1973) pp. 649-652: as the face F rises (V fixed), the debt value rises by a smaller
percentage (D/F strictly decreasing, elasticity (F/D) dD/dF < 1) and value moves from bondholders to
stockholders. ERRATA BS-12: the ratio test D(F2)/D(F1) < F2/F1 is asserted only where V N(-d1) > 1e-10 V
at both ends (riskless debt has D/F = e^{-rT} to rounding); dD/dF = e^{-rT} N(d2) is NOT < 1 in general
(1.339016 at V 100, F 50, T 10, r -3%, sigma 5%), so it is never asserted. Signs and masked properties are
asserted, never counts (BS-15/BS-12 clarification).

Sources: ERRATA BS-12 (+ clarification), BS-15; SPEC_black_scholes_1973 v1 §3.5, §9.5; v2 §3.7, §6.3;
catalog BS.C10; Phase 5 interface contract §9.3.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from dlab.structural.bs1973 import structural_value
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close
from dlab.tests.structural.test_structural_numerics import R_GRID, S_GRID, T_GRID, bs25_grid

V0 = 100.0
F_STEPS = np.geomspace(5.0, 2000.0, 60)


@pytest.fixture(scope="module")
def face_sweep():
    """F in geomspace(5, 2000, 60) at V 100 on the BS-25 (T, r, sigma) grid: 480 x 59 = 28,320 F-steps."""
    F, T, r, s = np.meshgrid(F_STEPS, T_GRID, R_GRID, S_GRID, indexing="ij")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = structural_value(V0, F, T, r, s, greeks=True)
    return F, T, r, s, res


def test_debt_per_unit_face_strictly_decreasing_where_debt_is_risky(face_sweep):
    F, T, r, s, res = face_sweep
    D = res.debt
    assert (F.shape[0] - 1) * F[0].size == 28_320
    risky = V0 * res.greeks["dD_dV"] > 1e-10 * V0           # V N(-d1) > 1e-10 V
    both = risky[1:] & risky[:-1]
    ratio_D = D[1:] / D[:-1]
    ratio_F = F[1:] / F[:-1]
    assert both.sum() > 10_000
    assert np.all(ratio_D[both] < ratio_F[both]), int((ratio_D[both] >= ratio_F[both]).sum())
    # everywhere (riskless cells included) the weak form holds with rounding slack
    slack = 1e-12 * np.maximum(V0, F[1:])
    assert np.all(D[1:] / F[1:] <= D[:-1] / F[:-1] + slack / F[1:])
    # elasticity (F/D) dD/dF < 1 is the paper's "smaller percentage" (<= 1 + rounding everywhere)
    el = res.greeks["elasticity_D_F"]
    assert np.all(el <= 1.0 + 1e-12)
    assert np.all(el[risky] < 1.0)


def test_debt_rises_and_equity_falls_with_face(face_sweep):
    F, T, r, s, res = face_sweep
    slack = 1e-12 * np.maximum(V0, F[1:])
    assert np.all(res.debt[1:] - res.debt[:-1] >= -slack), float((res.debt[1:] - res.debt[:-1]).min())
    assert np.all(res.equity[1:] - res.equity[:-1] <= slack)
    assert np.all(res.greeks["dD_dF"] >= 0.0)


def test_dD_dF_can_exceed_one_with_negative_rates():
    """Derived (ERRATA BS-12): dD/dF = e^{-rT} N(d2) = 1.339016 at V 100, F 50, T 10, r -3%, sigma 5%."""
    res = structural_value(100.0, 50.0, 10.0, -0.03, 0.05, greeks=True)
    assert_close(res.greeks["dD_dF"], O.structural(100.0, 50.0, 10.0, -0.03, 0.05)["dD_dF"], rtol=1e-10)
    assert_close(res.greeks["dD_dF"], 1.339016, rtol=1e-6, label="printed")
    assert res.greeks["dD_dF"] > 1.0


def test_equity_convex_in_firm_value():
    """E is a call on V: divided second differences on a geometric V grid are >= -slack."""
    Vs = np.geomspace(1.0, 2000.0, 80)
    V, T, r, s = np.meshgrid(Vs, T_GRID, R_GRID, S_GRID, indexing="ij")
    E = structural_value(V, 100.0, T, r, s).equity
    h1 = Vs[1:-1] - Vs[:-2]
    h2 = Vs[2:] - Vs[1:-1]
    sh = (slice(None),) + (None,) * 3
    d1 = (E[1:-1] - E[:-2]) / h1[sh]
    d2 = (E[2:] - E[1:-1]) / h2[sh]
    second = (d2 - d1) / (0.5 * (h1 + h2))[sh]
    slack = 1e-12 * np.maximum(Vs[2:], 100.0)[sh] / (h1 * h2)[sh]
    assert np.all(second >= -slack), float((second + slack).min())
    # E increasing in V with slope N(d1) in [0, 1]
    assert np.all(d1 >= -1e-12) and np.all(d1 <= 1.0 + 1e-9)


def test_discount_bounded_by_riskless_debt_on_bs25_grid():
    """0 <= discount <= F e^{-rT}; the maximum ratio on the BS-25 grid equals the oracle's (0.999876)."""
    V, T, r, s = bs25_grid()
    res = structural_value(V, 100.0, T, r, s)
    ratio = res.default_discount / res.riskless_debt
    assert np.all(ratio >= 0.0) and np.all(ratio <= 1.0)
    ref = O.structural(V, 100.0, T, r, s)
    assert_close(ratio.max(), (ref["default_discount"] / ref["riskless_debt"]).max(), rtol=1e-12)
    assert_close(ratio.max(), 0.999876, rtol=1e-6, label="printed max")


def test_higher_asset_volatility_moves_value_to_stockholders():
    """At fixed V and F, E increases and D decreases in sigma_V (vega of the call on assets >= 0)."""
    s = np.linspace(0.01, 1.5, 120)
    for V in (40.0, 100.0, 300.0):
        res = structural_value(V, 100.0, 5.0, 0.03, s)
        slack = 1e-12 * max(V, 100.0)
        assert np.all(np.diff(res.equity) >= -slack)
        assert np.all(np.diff(res.debt) <= slack)
