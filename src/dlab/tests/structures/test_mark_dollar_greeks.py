"""Dollar Greeks of the daily mark (catalog DO.C10; Phase 4 interface contract §7, S8, §2.5).

Greeks are opt-in (``greeks=False`` default; the AGENTS rule beats SPEC §5.2's greeks=True, §15
#10). Raw package Greeks are sum side_i g_i per share in the engine's vega_kind; dollar Greeks
come ONLY from ``dlab.exposure.aggregate`` on the structure Book (``dlab.greeks.units`` display
scaling; nothing is scaled in ``dlab.structures``) and use the ERRATA DO-22 keys (delta_dollars,
gamma_pnl_1pct, cash_gamma_1pct, vega, theta, rho, rho_b, epsilon; never gamma_usd).

F5 (Ticket B, 206 contracts, N = 20,600; spot 745.38; T 307/365; skew (.155, .55, .09)):
delta 0.584192; delta_dollars 8,970,160.86; gamma_pnl_1pct -788.49; vega -19,234.89 per vol
point; theta +1,476.68 per calendar day. Goldens: the oracle Greeks x N with the hand
arithmetic (rtol 1e-10), the printed numbers at 1e-7.

Sources: Phase 4 interface contract §7, §0.3 S8, §2.5 (units["vega"] names the vega_kind), §3.1;
SPEC §3.6; catalog DO.C10; ERRATA DO-05, DO-22, HP-28, GV-02.
"""
from __future__ import annotations

import math

import pytest

from dlab.greeks.units import ConventionSet
from dlab.structures import _schema as SC
from dlab.structures import mark as MK
from dlab.tests import _p4_oracle as O
from dlab.tests import _p4_structures as P4
from dlab.tests._helpers import assert_close

F5 = O.F5
TB = O.TICKET_B
T_F5 = 307 / 365
S = F5["spot"]
N = TB["contracts"] * O.CONTRACT_MULTIPLIER


@pytest.fixture(scope="module")
def tb():
    return P4.ticket_b()


@pytest.fixture(scope="module")
def f5p():
    return P4.f5_pricer()


def oracle_f5_greeks():
    F = O.forward(S, F5["r"], F5["q"], T_F5)
    sk = F5["skew"]
    sig = [O.skew(k, sk["atm"], sk["slope"], sk["floor"], F) for k in TB["strikes"]]
    return O.package_greeks(S, TB["strikes"], TB["rights"], TB["sides"], T_F5, F5["r"], F5["q"],
                            sig)


@pytest.mark.replication
def test_f5_dollar_greeks_vs_hand_arithmetic(tb, f5p):
    """F5 (approximate replication): package Greeks vs the oracle (rtol 1e-10); dollar keys = the
    hand arithmetic on the oracle Greeks x N (rtol 1e-10); the printed contract numbers (1e-7);
    exposure raw_net delta = N x package delta."""
    res = MK.mark_structure(tb, f5p, valuation=P4.F5_VALUATION, greeks=True)
    og = oracle_f5_greeks()
    g = res.greeks
    for f in ("delta", "gamma", "vega", "theta", "rho", "epsilon"):
        assert_close(getattr(g, f), og[f], rtol=1e-10, label=f)
        assert_close(getattr(g, f), O.F5_PACKAGE[f], rtol=1e-10, label=f)
    assert_close(g.extras["rho_b"], og["rho_b"], rtol=1e-10)
    assert_close(g.delta, 0.584192, atol=1e-6)
    assert g.vega_kind == "sigma"
    dg = res.dollar_greeks
    assert set(dg) == set(SC.DOLLAR_KEYS) - {"cash_gamma_1pct"}
    assert_close(dg["delta_dollars"], og["delta"] * S * N, rtol=1e-10)
    assert_close(dg["gamma_pnl_1pct"], 0.5 * og["gamma"] * (0.01 * S) ** 2 * N, rtol=1e-10)
    assert_close(dg["vega"], og["vega"] * 0.01 * N, rtol=1e-10)
    assert_close(dg["theta"], og["theta"] / 365.0 * N, rtol=1e-10)
    assert_close(dg["rho"], og["rho"] * 0.01 * N, rtol=1e-10)
    assert_close(dg["rho_b"], og["rho_b"] * 0.01 * N, rtol=1e-10)
    assert_close(dg["epsilon"], og["epsilon"] * 0.01 * N, rtol=1e-10)
    assert_close(dg["delta_dollars"], 8_970_160.86, rtol=1e-7)
    assert_close(dg["gamma_pnl_1pct"], -788.49, rtol=1e-5)
    assert_close(dg["vega"], -19_234.89, rtol=1e-7)
    assert_close(dg["theta"], 1_476.68, rtol=1e-6)
    assert_close(res.exposure.table("structure").raw_net["delta"], N * g.delta, rtol=1e-12)
    assert res.diagnostics["missing_dollar_keys"] == ()
    assert all(type(v) is float for v in dg.values())


def test_dollar_greeks_follow_the_conventions(tb, f5p):
    """Display scaling lives in dlab.greeks.units: a 252-day theta basis and cash gamma change the
    dollar keys only through the ConventionSet passed in."""
    og = oracle_f5_greeks()
    r252 = MK.mark_structure(tb, f5p, valuation=P4.F5_VALUATION, greeks=True,
                             conventions=ConventionSet(time_basis=252))
    assert_close(r252.dollar_greeks["theta"], og["theta"] / 252.0 * N, rtol=1e-10)
    assert "252" in r252.units["dollar_greeks.theta"] or "trading" in \
        r252.units["dollar_greeks.theta"]
    rc = MK.mark_structure(tb, f5p, valuation=P4.F5_VALUATION, greeks=True,
                           conventions=ConventionSet(gamma="cash_1pct"))
    assert "gamma_pnl_1pct" not in rc.dollar_greeks
    assert_close(rc.dollar_greeks["cash_gamma_1pct"], og["gamma"] * S ** 2 * 0.01 * N,
                 rtol=1e-10)
    assert "dollar_greeks.cash_gamma_1pct" in rc.units


def test_greeks_are_opt_in(tb, f5p):
    """greeks=False is the default (S8; owner question §15 #10): no Greeks, no dollar Greeks, no
    exposure, and no measure entries for them."""
    res = MK.mark_structure(tb, f5p, valuation=P4.F5_VALUATION)
    assert res.greeks is None and res.dollar_greeks is None and res.exposure is None
    assert "greeks" not in res.measures and "dollar_greeks" not in res.measures


def test_units_name_the_vega_kind_and_no_gamma_usd(tb, f5p):
    """units["vega"] (raw) and units["dollar_greeks.vega"] name sigma for BS and sqrt(v0) for
    Heston (ERRATA HP-28); no key anywhere matches gamma_usd (ERRATA DO-22)."""
    bs = MK.mark_structure(tb, f5p, valuation=P4.F5_VALUATION, greeks=True)
    assert "sigma" in bs.units["vega"] and "vol point" in bs.units["dollar_greeks.vega"]
    he = MK.mark_structure(tb, P4.t1_pricers()["heston"].with_market(T=T_F5),
                           valuation=P4.F5_VALUATION, greeks=True)
    assert he.vega_kind == "sqrt_v0" and he.greeks.vega_kind == "sqrt_v0"
    assert "sqrt_v0" in he.units["vega"] and "sqrt_v0" in he.units["dollar_greeks.vega"]
    for res in (bs, he):
        keys = list(res.dollar_greeks) + list(res.units) + list(res.measures) + \
            list(res.outcome) + list(res.diagnostics)
        assert not any("gamma_usd" in k for k in keys)


@pytest.mark.parametrize("name", ["crr801", "fdm301", "merton", "heston"])
def test_greeks_on_non_bs_engines(tb, name):
    """Lattice, PDE, Merton and Heston marks with greeks=True populate greeks and dollar_greeks
    with their own vega_kind; missing keys are listed, never filled; values are not compared
    across engines and never summed (S8)."""
    p = P4.t1_pricers()[name].with_market(T=T_F5)
    res = MK.mark_structure(tb, p, valuation=P4.F5_VALUATION, greeks=True)
    assert res.greeks is not None and res.dollar_greeks is not None and res.exposure is not None
    assert set(res.dollar_greeks) <= set(SC.DOLLAR_KEYS) and "delta_dollars" in res.dollar_greeks
    missing = res.diagnostics["missing_dollar_keys"]
    assert isinstance(missing, tuple)
    for k, v in res.dollar_greeks.items():
        assert (k in missing) == math.isnan(v), k
    assert 0.3 < res.greeks.delta < 0.9
    assert_close(res.dollar_greeks["delta_dollars"], res.greeks.delta * S * N, rtol=1e-12)
    assert res.measures["dollar_greeks"] == (p.measure,)
    assert res.greeks.vega_kind == p.vega_kind
    print(f"\n{name}: delta {res.greeks.delta:.6f}, vega ({res.vega_kind}) {res.greeks.vega:.4f}; "
          f"missing dollar keys {missing}")
