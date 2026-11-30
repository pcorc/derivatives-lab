"""``statarb.cointegration.cointegration_gate`` (Phase 8 contract §0.3 SA6, §6.1, §6.2 SA-G15).

Golden: the P6 oracle Engle-Granger (``_p8_oracle.statarb.eg_gate_reference`` → ``_p6_oracle.econ``): the planted
pair (y = 5 + 1.5x + AR(1) .8 noise, seed 11, n 1000) is tradeable; independent walks (default_rng(2), 1500) are not
(legacy EG stat at lag 1: 0.3705; autolag AIC picks lag 0, stat 0.333). Static in-sample screen:
``point_in_time=False``.

Sources: Phase 8 interface contract §0.3 SA6, §6.1, §6.2 SA-G15; Engle & Granger (1987); MacKinnon (1994, 2010).
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.statarb.cointegration import GateResult, cointegration_gate
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import statarb as O


@pytest.mark.parametrize("fixture,tradeable", [("coint_level100_fixture", True), ("walks_fixture", False)])
def test_sa_g15_gate(fixture, tradeable):
    y, x = getattr(O, fixture)()
    g = cointegration_gate(y, x)
    ref = O.eg_gate_reference(y, x)
    assert isinstance(g, GateResult)
    assert g.tradeable is tradeable is ref["tradeable"]
    assert_close(g.stat, ref["stat"], rtol=1e-10, label="stat")
    assert_close(g.pvalue, ref["pvalue"], rtol=1e-8, atol=1e-300, label="pvalue")
    for lev in ("1%", "5%", "10%"):
        assert_close(g.crit[lev], ref["crit"][lev], rtol=1e-12)
    assert g.usedlag == ref["usedlag"]
    assert g.point_in_time is False and g.measure == "P"
    assert_close(g.level, 0.05, rtol=1e-15)


def test_stored_statistics():
    v = O.GOLDENS["SA-G15"].values
    y, x = O.walks_fixture()
    assert_close(cointegration_gate(y, x).stat, v["walks_stat_aic"], rtol=1e-10)
    y, x = O.coint_level100_fixture()
    g = cointegration_gate(y, x)
    assert_close(g.stat, v["coint_stat_aic"], rtol=1e-10)
    assert_close(g.beta, O.legacy_ols_hedge_ratio(y, x)["beta"], rtol=1e-12)


def test_level_and_trend_options():
    y, x = O.coint_level100_fixture()
    g = cointegration_gate(y, x, level=1e-6)
    assert g.tradeable is bool(g.pvalue < 1e-6)
    gt = cointegration_gate(y, x, trend="ct", autolag=None)
    ref = O.eg_gate_reference(y, x, trend="ct", autolag=None)
    assert_close(gt.stat, ref["stat"], rtol=1e-10)
    assert gt.trend == "ct"


def test_input_policy():
    y, x = O.coint_level100_fixture()
    for bad in (0.0, 1.0, -0.1, True, float("nan")):
        with pytest.raises(ValueError, match="level"):
            cointegration_gate(y, x, level=bad)
    with pytest.raises(ValueError, match="trend"):
        cointegration_gate(y, x, trend="n")
    with pytest.raises(ValueError, match="x"):
        cointegration_gate(y, np.where(x > 110, np.inf, x))
    with pytest.raises(ValueError):
        GateResult(tradeable=True, level=0.05, stat=-4.0, pvalue=0.01, crit={}, usedlag=0, alpha=0.0, beta=1.0,
                   trend="c", nobs=10, point_in_time=True)
