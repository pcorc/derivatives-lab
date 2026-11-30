"""Financing of the VaR report (Phase 8 contract §10.2 VR-G10; VR7).

Rules: ``financing`` is required (a missing keyword is a TypeError; anything but "none" / "premium" raises naming
``financing``); "premium" adds the component −base_value·(e^{r·horizon_years} − 1) (oracle ``financing_premium``,
rtol 1e-12) to every scenario, so P&L, VaR, ES and the Taylor VaRs shift by exactly that constant while the VaR CI
width, the ES SE and the Taylor errors are unchanged; "none" books 0.0 and is flagged
``financing_booked=False``; transaction costs are declared 0.0 in both cases.

Golden sources: ``dlab.tests._p8_oracle.risk.financing_premium`` and the oracle BS base value.

Sources: Phase 8 interface contract §0.3 VR7, §10.2 VR-G10; conventions §7 (explicit financing inputs).
"""
from __future__ import annotations

import pytest

from dlab.exposure.p_scenarios import var_report
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import risk as O
from dlab.tests.risk.test_shock_adapters import call_book, garch_sample, snapshot


@pytest.fixture(scope="module")
def pair():
    s = garch_sample(1, 3000, seed=21)
    book = call_book(n=10.0)
    snap = snapshot(r=0.05)
    return (var_report(book, snap, s, financing="none"), var_report(book, snap, s, financing="premium"))


def test_premium_component_is_the_oracle_identity(pair):
    none, prem = pair
    b = O.VR_G3_BOOK
    base = 10.0 * O.bs_price(b["S0"], b["K"], b["T"], 0.05, b["iv"], b["q"])
    assert_close(prem.base_value, base, rtol=1e-12)
    want = O.financing_premium(base, 0.05, b["h"])
    assert_close(prem.financing_component, want, rtol=1e-12)
    assert prem.financing_component < 0.0
    assert prem.diagnostics["financing_booked"] is True and none.diagnostics["financing_booked"] is False
    assert_close(none.financing_component, 0.0, atol=1e-300)
    assert none.financing == "none" and prem.financing == "premium"
    for r in pair:
        assert_close(r.transaction_costs, 0.0, atol=1e-300)
        assert r.diagnostics["transaction_costs_declared"] == 0.0


def test_premium_shifts_every_estimate_by_the_component(pair):
    none, prem = pair
    f = prem.financing_component
    assert_close(prem.pnl, none.pnl + f, rtol=1e-14, atol=1e-14)
    for a in prem.alpha:
        assert_close(prem.var[a], none.var[a] - f, rtol=1e-12)
        assert_close(prem.es[a], none.es[a] - f, rtol=1e-12)
        assert_close(prem.var_ci[a][1] - prem.var_ci[a][0], none.var_ci[a][1] - none.var_ci[a][0], rtol=1e-9)
        assert_close(prem.es_se[a], none.es_se[a], rtol=1e-9)
        for lev in ("A", "B"):
            assert_close(prem.var_taylor[lev][a], none.var_taylor[lev][a] - f, rtol=1e-12)
            assert_close(prem.taylor_error[lev][a], none.taylor_error[lev][a], rtol=1e-8, atol=1e-12)


@pytest.mark.parametrize("bad", [None, "", "premiums", "None", True, 0])
def test_financing_must_be_declared(bad):
    s = garch_sample(1, 10)
    with pytest.raises(ValueError, match="financing"):
        var_report(call_book(), snapshot(), s, financing=bad)
    with pytest.raises(TypeError):
        var_report(call_book(), snapshot(), s)                     # noqa: the keyword is required
