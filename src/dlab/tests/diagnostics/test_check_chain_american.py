"""check_chain on American marks (contract §8.2 "American", §8.3 GV-ME-21 ... GV-ME-24).

Wave-1 part (this file, hand-built and oracle-lattice marks): the American check set B2, B4, B5,
weak slopes (-1 <= dF/dK <= 0, 0 <= dG/dK <= 1), B10, the dividend-adjusted bracket
F - S + K P <= G <= F - S c + K (ERRATA ME-09, ME-14; with discrete dividends
F - S + K + PV(D)), the MS-28 upper bounds and the B18 premium warning; the European-only checks
are skipped with reason "european_only". The bracket needs non-negative rates and carry (its
replication argument holds K in cash and the stock); it is skipped per expiry otherwise.

Wave 2 (after gate G6, same file): American chains from the dlab CRR and escrowed lattices (zero
findings, with European marks from the same tree for B5 / B8 / B18; the legacy report flags
``european_put_call_parity`` on them, contract §8.3), the router-based B8 check (F = f where
``dlab.models.exercise.route`` says EUROPEAN_EXACT: Theorem 2, ME-26, Eq. 12 per strike), the B18
gate, the American weak slope at negative rates (bound max_t P(0, t), not 1: a regression found
on these chains, ERRATA ME-27) and ``check_snapshot`` on an American snapshot.

Goldens: ``_p5_oracle.GOLDENS["GV-ME-21-25"]`` and ``["GV-ME-15-19"]`` (oracle CRR-5000 /
escrowed CRR-4000, contract Appendix A), ``_p5_oracle.bs`` / ``crr``; never the code under test.
Lattice chains are like-with-like on one tree: the theorems hold there exactly (up to rounding),
so the default model floor 1e-10 S applies.
"""
from __future__ import annotations

import dataclasses
import math
import warnings

import numpy as np
import pytest

from dlab.core.curves import DiscountCurve, DividendSchedule, NegativeForwardWarning
from dlab.diagnostics.rational_bounds import check_chain, check_snapshot, rational_bounds_report
from dlab.models import binomial, exercise
from dlab.tests import _p5_oracle as orc
from dlab.tests._helpers import assert_close

G = orc.GOLDENS["GV-ME-21-25"].values


def _ids(rep):
    return {f.check_id for f in rep.findings}


# --------------------------------------------------------------------------------------------- #
# ME-09 bracket (GV-ME-21) and discrete dividends (GV-ME-22)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.replication
@pytest.mark.parametrize("key", list(G["me09"]))
def test_me09_bracket_adjusted_passes_undivided_fails(key):
    """Replication (exact, oracle CRR-5000 values): the spec bracket G <= F - S + K is violated by
    correct prices when q > 0; the dividend-adjusted F - S e^{-qT} + K holds."""
    S, K, T, r, q, sig = key
    v = G["me09"][key]
    F, Gp = v["F"], v["G"]
    assert_close(F - S * math.exp(-q * T) + K, v["adjusted_upper"], rtol=1e-12, label="adjusted")
    assert Gp > v["spec_upper"]
    rep = check_chain(S, [K], T, [F], [Gp], r=r, q=q, style="american")
    assert "B16.american_bracket" in rep.checks_run
    assert "B16.american_bracket" not in _ids(rep)
    assert rep.passed, rep.findings
    # undivided bracket: the same marks against q = 0 fail the upper side
    rep0 = check_chain(S, [K], T, [F], [Gp], r=r, q=0.0, style="american")
    br = [f for f in rep0.findings if f.check_id == "B16.american_bracket"]
    assert len(br) == 1 and br[0].severity == "ERROR"
    assert_close(br[0].magnitude, Gp - v["spec_upper"], rtol=1e-9, label="undivided excess")


@pytest.mark.replication
def test_discrete_dividend_bracket_gv_me_22():
    """Replication (exact, oracle escrowed CRR-4000): (100, 100, 1, r 1%, sigma 20%, D 1.5 at
    .25/.5/.75): F 6.4608, G 9.6881, PV 4.4776: F - S + K + PV = 10.9383 holds; F - S + K = 6.4608
    is violated."""
    v = G["discrete_bracket"]
    divs = DividendSchedule([0.25, 0.5, 0.75], [1.5, 1.5, 1.5])
    assert_close(float(divs.pv(1.0, 0.01)), v["PV"], rtol=1e-12, label="PV(D)")
    rep = check_chain(100.0, [100.0], 1.0, [v["F"]], [v["G"]], r=0.01, dividends=divs,
                      style="american")
    assert "B16.american_bracket" in rep.checks_run and rep.passed, rep.findings
    rep0 = check_chain(100.0, [100.0], 1.0, [v["F"]], [v["G"]], r=0.01, style="american")
    assert "B16.american_bracket" in _ids(rep0)


def test_bracket_lower_side_detected():
    S, K, T, r, q = 100.0, 100.0, 1.0, 0.05, 0.0
    F = orc.bs(S, K, T, r, 0.2, q)
    lower = F - S + K * math.exp(-r * T)
    rep = check_chain(S, [K], T, [F], [lower - 1e-3], r=r, q=q, style="american")
    assert "B16.american_bracket" in _ids(rep)


def test_bracket_gate_avoids_a_false_positive_at_negative_rate():
    """Why the bracket is gated: oracle CRR-1000 American marks at (100, 200, 5, r -5%, 80%)
    are F 44.748879 (> f 44.407857: early exercise pays when r < 0) and G 201.205890, so
    F - S + K P = 201.553962 > G. Correct prices would fail the ungated lower bracket by 0.348."""
    F = orc.crr(100.0, 200.0, 5.0, -0.05, 0.8, 0.0, "call", american=True, n=1000)
    Gp = orc.crr(100.0, 200.0, 5.0, -0.05, 0.8, 0.0, "put", american=True, n=1000)
    assert F - 100.0 + 200.0 * math.exp(0.25) - Gp > 0.3
    rep = check_chain(100.0, [200.0], 5.0, [F], [Gp], r=-0.05, style="american")
    assert rep.passed, rep.findings
    assert dict(rep.checks_skipped)["B16.american_bracket"].startswith("negative_rate_or_carry")


def test_bracket_skipped_with_negative_rate_or_carry():
    """r < 0 (or q < 0): the bracket's cash-and-stock replication fails, so it is skipped."""
    rep = check_chain(100.0, [100.0], 1.0, [10.0], [10.0], r=-0.01, q=0.0, style="american")
    assert dict(rep.checks_skipped)["B16.american_bracket"].startswith("negative_rate_or_carry")
    rep = check_chain(100.0, [100.0], 1.0, [10.0], [10.0], r=0.01, q=-0.02, style="american")
    assert dict(rep.checks_skipped)["B16.american_bracket"].startswith("negative_rate_or_carry")


# --------------------------------------------------------------------------------------------- #
# weak slopes (GV-ME-23)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.replication
def test_weak_slopes_gv_me_23():
    """Replication (exact): deep-ITM American put S 50, K 100/101, T 1, r 5%: 50 / 51 (slope +1 >
    e^{-rT}); American call S 150, K 100/101, r 1%, q 6%: 50 / 49 (slope -1 < -e^{-rT}). Not flagged
    in American mode (weak form); flagged by the European B11."""
    pv, cv = G["weak_slopes"]["put"], G["weak_slopes"]["call"]
    rep = check_chain(50.0, [100.0, 101.0], 1.0, None, list(pv), r=0.05, style="american")
    assert "B11.put_slope" in rep.checks_run and "B11.put_slope" not in _ids(rep)
    rep = check_chain(50.0, [100.0, 101.0], 1.0, None, list(pv), r=0.05)
    assert "B11.put_slope" in _ids(rep)
    rep = check_chain(150.0, [100.0, 101.0], 1.0, list(cv), None, r=0.01, q=0.06,
                      style="american")
    assert "B11.call_slope" not in _ids(rep)
    rep = check_chain(150.0, [100.0, 101.0], 1.0, list(cv), None, r=0.01, q=0.06)
    assert "B11.call_slope" in _ids(rep)


def test_weak_slope_violation_detected():
    rep = check_chain(50.0, [100.0, 101.0], 1.0, None, [50.0, 51.5], r=0.05, style="american")
    f = [x for x in rep.findings if x.check_id == "B11.put_slope"]
    assert len(f) == 1 and f[0].strike_indices == (0, 1)
    assert_close(f[0].magnitude, 0.5, rtol=1e-9, label="weak slope excess")


# --------------------------------------------------------------------------------------------- #
# MS-28 upper bounds and B18 (GV-ME-24)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.replication
def test_ms28_negative_carry_bounds_gv_me_24():
    """Replication (exact): European put (100, 200, 5, r -5%, 80%) 201.212940 > K and call
    (100, 50, 5, r 5%, q -10%, 20%) 125.937962 > S are also the American values on a lattice;
    MS-28's K max(1, e^{-rT}) and S max(1, e^{-qT}) do not flag them."""
    g = G["ms28"]
    put = orc.bs(100.0, 200.0, 5.0, -0.05, 0.8, 0.0, "put")
    call = orc.bs(100.0, 50.0, 5.0, 0.05, 0.2, -0.10, "call")
    assert_close([put, call], [g["eu_put"], g["eu_call"]], rtol=1e-12, label="MS-28 values")
    rep = check_chain(100.0, [200.0], 5.0, None, [put], r=-0.05, style="american")
    assert "MS28.american_upper" in rep.checks_run and rep.passed, rep.findings
    rep = check_chain(100.0, [50.0], 5.0, [call], None, r=0.05, q=-0.10, style="american")
    assert "MS28.american_upper" in rep.checks_run and rep.passed, rep.findings
    # above the MS-28 bound: flagged
    bound = 200.0 * math.exp(0.25)
    rep = check_chain(100.0, [200.0], 5.0, None, [bound + 1e-3], r=-0.05, style="american")
    assert "MS28.american_upper" in _ids(rep)


@pytest.mark.replication
def test_b18_premium_gv_me_24():
    """Replication (exact): oracle CRR-5000 American put premium over BS at (90, 100, 1, 5%, 30%) is
    0.922705 (ITM, r > 0): not flagged; a pricer returning G = g there gets a B18 WARNING only.
    At S = K (0.516693) the put is not ITM, so B18 does not apply."""
    p_eu = orc.bs(90.0, 100.0, 1.0, 0.05, 0.3, 0.0, "put")
    p_am = p_eu + G["b18_premia"][1]
    kw = dict(r=0.05, style="american", european_puts=[p_eu])
    rep = check_chain(90.0, [100.0], 1.0, None, [p_am], **kw)
    assert "B18.american_put_premium" in rep.checks_run and rep.passed, rep.findings
    rep = check_chain(90.0, [100.0], 1.0, None, [p_eu], **kw)
    b18 = [f for f in rep.findings if f.check_id == "B18.american_put_premium"]
    assert len(b18) == 1 and b18[0].severity == "WARNING" and rep.n_errors == 0
    # r = 0: Theorem 13 needs r > 0 -> not evaluated
    rep = check_chain(90.0, [100.0], 1.0, None, [p_eu], r=0.0, style="american",
                      european_puts=[p_eu])
    assert "B18.american_put_premium" not in _ids(rep)


# --------------------------------------------------------------------------------------------- #
# B2, B4, B5 and the European-only skips
# --------------------------------------------------------------------------------------------- #
def test_b2_intrinsic():
    rep = check_chain(150.0, [100.0], 1.0, [49.0], None, r=0.01, q=0.06, style="american")
    assert {(f.check_id, f.strike_indices) for f in rep.findings} == {
        ("B2.american_intrinsic", (0,))}


def test_b4_maturity_across_expiries_at_common_strikes():
    """Expiries [2, 1] (unsorted) with strikes {90, 100} and {100, 110}: the 2-year call at K = 100
    below the 1-year one is flagged; findings name the longer expiry and (short, long) indices."""
    rep = check_chain(100.0, [[90.0, 100.0], [100.0, 110.0]], [2.0, 1.0],
                      [[15.0, 9.0], [10.0, 6.0]], None, r=0.05, style="american")
    b4 = [f for f in rep.findings if f.check_id == "B4.maturity"]
    assert len(b4) == 1
    assert b4[0].expiry_index == 0 and b4[0].strike_indices == (0, 1)
    assert_close(b4[0].magnitude, 1.0, rtol=1e-12, label="B4 excess")
    rep = check_chain(100.0, [[100.0]], [1.0], [[10.0]], None, r=0.05, style="american")
    assert dict(rep.checks_skipped)["B4.maturity"] == "single_expiry"


def test_b5_american_below_european():
    C = orc.bs(100.0, 100.0, 1.0, 0.05, 0.2, 0.0)
    rep = check_chain(100.0, [100.0], 1.0, [C - 1e-3], None, r=0.05, style="american",
                      european_calls=[C])
    assert "B5.american_ge_european" in _ids(rep)
    rep = check_chain(100.0, [100.0], 1.0, [C], None, r=0.05, style="american")
    assert dict(rep.checks_skipped)["B5.american_ge_european"] == "no_european_marks"


def test_american_skips_european_only_checks():
    K = np.array([90.0, 100.0, 110.0])
    C = orc.bs(100.0, K, 1.0, 0.05, 0.2, 0.0)
    P = np.maximum(orc.bs(100.0, K, 1.0, 0.05, 0.2, 0.0, "put"), K - 100.0) + 0.1
    rep = check_chain(100.0, K, 1.0, C, P, r=0.05, style="american")
    skipped = dict(rep.checks_skipped)
    for cid in ("B3.call_lower", "B3.put_lower", "B7.call_upper", "B17.put_upper", "B16.parity"):
        assert skipped[cid] == "european_only", cid
    assert skipped["B8.european_exact"] == "no_european_marks"
    assert rep.style == "american"


# --------------------------------------------------------------------------------------------- #
# wave 2: dlab lattices against the oracle goldens (ME-09 bracket, GV-ME-22)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.replication
@pytest.mark.parametrize("key", list(G["me09"]))
def test_dlab_crr_reproduces_oracle_me09_and_bracket(key):
    """Replication (exact): the dlab CRR-5000 American call and put at the GV-ME-21 markets equal
    the oracle's CRR-5000 (same lattice; measured 4.7e-13 relative); on the dlab marks the
    dividend-adjusted bracket passes and the undivided one (spec, ERRATA ME-09 / ME-14) fails."""
    S, K, T, r, q, sig = key
    v = G["me09"][key]
    F = binomial.price(S, K, T, r, sig, q, "call", style="american", steps=5000).price
    Gp = binomial.price(S, K, T, r, sig, q, "put", style="american", steps=5000).price
    assert_close([F, Gp], [v["F"], v["G"]], rtol=1e-10, label="dlab CRR-5000 vs oracle")
    rep = check_chain(S, [K], T, [F], [Gp], r=r, q=q, style="american", measure="Q")
    assert "B16.american_bracket" in rep.checks_run and rep.passed, rep.findings
    rep0 = check_chain(S, [K], T, [F], [Gp], r=r, q=0.0, style="american", measure="Q")
    assert {f.check_id for f in rep0.findings} == {"B16.american_bracket"}


@pytest.mark.replication
def test_escrowed_lattice_reproduces_oracle_gv_me_22_and_bracket():
    """Replication (exact): ``exercise.escrowed_binomial_price`` at 4000 steps equals the oracle's
    escrowed CRR-4000 (F 6.4608, G 9.6881; same §7.3 conventions); F - S + K + PV(D) holds on the
    dlab marks, F - S + K fails."""
    v = G["discrete_bracket"]
    divs = DividendSchedule([0.25, 0.5, 0.75], [1.5, 1.5, 1.5])
    kw = dict(dividends=divs, steps=4000)
    F = exercise.escrowed_binomial_price(100.0, 100.0, 1.0, 0.01, 0.2, "call", "american", **kw)
    Gp = exercise.escrowed_binomial_price(100.0, 100.0, 1.0, 0.01, 0.2, "put", "american", **kw)
    assert_close([F.price, Gp.price], [v["F"], v["G"]], rtol=1e-10, label="escrowed CRR-4000")
    rep = check_chain(100.0, [100.0], 1.0, [F.price], [Gp.price], r=0.01, dividends=divs,
                      style="american", measure="Q")
    assert "B16.american_bracket" in rep.checks_run and rep.passed, rep.findings
    rep0 = check_chain(100.0, [100.0], 1.0, [F.price], [Gp.price], r=0.01, style="american")
    assert "B16.american_bracket" in _ids(rep0)


# --------------------------------------------------------------------------------------------- #
# wave 2: whole American chains from the dlab CRR lattice (European marks on the same tree)
# --------------------------------------------------------------------------------------------- #
LS, LSIG, LSTEPS = 100.0, 0.2, 401
LK = np.arange(70.0, 140.0, 5.0)
LTAUS = (0.25, 0.5, 1.0)
#: name: (r, q, rights the router sends to EUROPEAN_EXACT, B18 runs, bracket runs, legacy parity)
LATTICE_CASES = {
    "r1_q6": (0.01, 0.06, (), False, True, True),           # GV-ME-21 market (ME-09)
    "r5_q0": (0.05, 0.0, ("call",), True, True, True),      # Theorem 2 calls
    "r0_q0": (0.0, 0.0, ("call", "put"), False, True, False),  # ME-26: both gates hold at r = 0
    "rm2_qm3": (-0.02, -0.03, ("call",), False, False, True),  # ME-26: q <= r < 0 calls exact
}


def _crr_marks(r, q, style, right):
    return [np.asarray(binomial.price(LS, LK, t, r, LSIG, q, right, style=style,
                                      steps=LSTEPS).price) for t in LTAUS]


@pytest.mark.parametrize("case", list(LATTICE_CASES))
def test_crr_american_chain_zero_findings(case):
    """dlab CRR-401 American chains (14 strikes x 3 expiries) with European marks from the same
    tree: zero findings (contract §8.3, incl. the q > 0 market of GV-ME-21). B8 runs exactly where
    ``exercise.route`` says EUROPEAN_EXACT (wiring: the report's router counts equal direct route
    calls); the bracket is gated off at negative rates; B18 needs r > 0 and a strike in the money
    relative to the short-maturity exercise boundary K min(1, r/q) (r 1%, q 6%: K/6, so no strike
    of this chain qualifies and the lattice premium is 0.0). The legacy European report flags
    ``european_put_call_parity`` on these American marks wherever early exercise has value
    (measured), and the negative-rate chain is the regression case of the American weak slope
    (bound max_t P(0, t) = e^{0.02 tau} > 1, ERRATA ME-27)."""
    r, q, exact_rights, b18, bracket, legacy_parity = LATTICE_CASES[case]
    F, f = _crr_marks(r, q, "american", "call"), _crr_marks(r, q, "european", "call")
    Gp, g = _crr_marks(r, q, "american", "put"), _crr_marks(r, q, "european", "put")
    rep = check_chain(LS, [LK] * 3, list(LTAUS), F, Gp, r=r, q=q, style="american",
                      european_calls=f, european_puts=g, measure="Q")
    assert rep.passed, rep.findings[:5]
    run, skipped = set(rep.checks_run), dict(rep.checks_skipped)
    assert {"B1.nonneg", "B2.american_intrinsic", "B4.maturity", "B5.american_ge_european",
            "B6.call_monotone", "B6.put_monotone", "B10.call_convex", "B10.put_convex",
            "B11.call_slope", "B11.put_slope", "MS28.american_upper"} <= run
    assert ("B16.american_bracket" in run) is bracket
    assert ("B18.american_put_premium" in run) is b18
    # B8 and the router (wiring: the same decisions as direct route calls)
    routes = {w: exercise.route(w, 100.0, 1.0, r=r, q=q).route for w in ("call", "put")}
    assert {w for w, x in routes.items() if x == "EUROPEAN_EXACT"} == set(exact_rights)
    if b18:   # B18 runs only where the router cannot rule out early exercise of the put
        assert routes["put"] == "NUMERICAL_REQUIRED"
    router = rep.diagnostics["router"]
    for w in ("call", "put"):
        n_exact = LK.size * len(LTAUS) if w in exact_rights else 0
        assert router[w].get("EUROPEAN_EXACT", 0) == n_exact, (w, router)
    if exact_rights:
        assert "B8.european_exact" in run
        assert rep.diagnostics["n_comparisons"]["B8.european_exact"] == \
            len(exact_rights) * LK.size * len(LTAUS)
    else:
        assert skipped["B8.european_exact"].startswith("no_european_exact_route")
    legacy = [rational_bounds_report(LK, F[e], Gp[e], LS, t, r, q)["violations"]
              for e, t in enumerate(LTAUS)]
    assert all(("european_put_call_parity" in v) is legacy_parity for v in legacy), legacy


#: escrowed chain: GV-ME-22 dividends; the 0.5 expiry has an ex-date AT expiry (B18 gated there)
EK = np.arange(85.0, 125.0, 5.0)
ETAUS = (0.5, 1.0)
EDIVS = DividendSchedule([0.25, 0.5, 0.75], [1.5, 1.5, 1.5])


def _escrow_marks(S, K, taus, r, sigma, divs, style, right, steps=LSTEPS):
    return [np.array([exercise.escrowed_binomial_price(S, k, t, r, sigma, right, style,
                                                       dividends=divs, steps=steps).price
                      for k in K]) for t in taus]


def test_escrowed_american_chain_zero_findings():
    """Escrowed CRR-401 American chain (8 strikes x expiries 0.5, 1; D 1.5 at .25 / .5 / .75,
    r 1%, sigma 20%) with European marks from the same tree: zero findings. The bracket uses
    + PV(D) (ME-09); B8 finds no EUROPEAN_EXACT cell (Eq. 12 fails before the .75 ex-date:
    PV 1.5 > K (1 - P(.75, 1))); B18 is gated at the 0.5 expiry, whose last ex-date is AT expiry
    (the American put equals the European there on the lattice: premium 0.0 measured) and runs at
    expiry 1. The legacy report flags european_put_call_parity at both expiries (measured)."""
    r = 0.01
    m = {(st, w): _escrow_marks(LS, EK, ETAUS, r, LSIG, EDIVS, st, w)
         for st in ("american", "european") for w in ("call", "put")}
    rep = check_chain(LS, [EK] * 2, list(ETAUS), m["american", "call"], m["american", "put"],
                      r=r, dividends=EDIVS, style="american",
                      european_calls=m["european", "call"], european_puts=m["european", "put"],
                      measure="Q")
    assert rep.passed, rep.findings[:5]
    assert {"B16.american_bracket", "B18.american_put_premium", "B5.american_ge_european",
            "MS28.american_upper", "B4.maturity"} <= set(rep.checks_run)
    assert dict(rep.checks_skipped)["B8.european_exact"].startswith("no_european_exact_route")
    part = [p for p in rep.diagnostics["partial_skips"]
            if p["check_id"] == "B18.american_put_premium"]
    assert [(p["expiry_index"], p["reason"]) for p in part] == [(0, "dividend_at_expiry")]
    assert_close(m["american", "put"][0], m["european", "put"][0], atol=1e-12 * LS, rtol=0.0,
                 label="no put premium with an ex-date at expiry")
    legacy = [rational_bounds_report(EK, m["american", "call"][e], m["american", "put"][e], LS, t,
                                     r, 0.0)["violations"] for e, t in enumerate(ETAUS)]
    assert all("european_put_call_parity" in v for v in legacy), legacy


# --------------------------------------------------------------------------------------------- #
# wave 2: B8 via the router
# --------------------------------------------------------------------------------------------- #
GM = orc.GOLDENS["GV-ME-15-19"].values


@pytest.mark.replication
def test_b8_escrowed_lattice_routes_per_strike_gv_me_15():
    """Replication (exact router inputs, GV-ME-15 variant): S 150, T 1, r 5%, sigma 30%, D 3.
    Ex-date .25: Eq. 12 just before it needs 3 < K (1 - P(.25, 1)) = K x 0.0368 (0.75-year
    golden 3.6806 at K 100): K 80 fails (NUMERICAL_REQUIRED, lattice premium 0.0165), K 90-110
    pass, so B8 compares exactly 3 strikes and passes on the escrowed lattice; a planted
    American > European at K 100 is flagged, at K 80 it is not (not EUROPEAN_EXACT there).
    Ex-date .99 (ME-06): every strike NUMERICAL_REQUIRED, B8 skipped."""
    assert_close(100.0 * -math.expm1(-0.05 * 0.75), GM["div_025_K_1mP075"], rtol=1e-12,
                 label="K (1 - P(.75))")
    K = np.array([80.0, 90.0, 100.0, 110.0])
    divs = DividendSchedule([0.25], [3.0])
    F = _escrow_marks(150.0, K, (1.0,), 0.05, 0.3, divs, "american", "call", steps=501)[0]
    f = _escrow_marks(150.0, K, (1.0,), 0.05, 0.3, divs, "european", "call", steps=501)[0]
    kw = dict(r=0.05, dividends=divs, style="american", european_calls=f, measure="Q")
    rep = check_chain(150.0, K, 1.0, F, None, **kw)
    assert rep.passed, rep.findings
    assert rep.diagnostics["n_comparisons"]["B8.european_exact"] == 3
    assert rep.diagnostics["router"]["call"] == {"EUROPEAN_EXACT": 3, "NUMERICAL_REQUIRED": 1}
    assert rep.diagnostics["router"]["rules"] == {"eq12": 4}
    for j, flagged in ((2, True), (0, False)):
        Fp = F.copy()
        Fp[j] += 0.01
        b8 = [x for x in check_chain(150.0, K, 1.0, Fp, None, **kw).findings
              if x.check_id == "B8.european_exact"]
        assert (len(b8) == 1) is flagged
        if flagged:
            assert b8[0].strike_indices == (j,) and "eq12" in b8[0].detail
            assert_close(b8[0].magnitude, 0.01, rtol=1e-9, label="B8 excess")
    late = DividendSchedule([0.99], [3.0])
    Fl = _escrow_marks(150.0, K, (1.0,), 0.05, 0.3, late, "american", "call", steps=501)[0]
    fl = _escrow_marks(150.0, K, (1.0,), 0.05, 0.3, late, "european", "call", steps=501)[0]
    rep = check_chain(150.0, K, 1.0, Fl, None, r=0.05, dividends=late, style="american",
                      european_calls=fl, measure="Q")
    assert rep.passed and "B8.european_exact" not in rep.checks_run
    assert dict(rep.checks_skipped)["B8.european_exact"].startswith("no_european_exact_route")


def _planted(K, T, r, q, bump=0.01, j=1):
    f = np.asarray(orc.bs(100.0, K, T, r, 0.2, q), dtype=float)
    F = f.copy()
    F[j] += bump
    return F, f


def test_b8_detects_american_above_european_where_exact():
    """One violating input for B8: an American call above the European one with q = 0, r 5%
    (Theorem 2: F = f). The same marks with q 6% are not compared (the router cannot rule out
    early exercise); normal family and carry factors skip B8 with their reasons."""
    K = np.array([90.0, 100.0, 110.0])
    F, f = _planted(K, 1.0, 0.05, 0.0)
    rep = check_chain(100.0, K, 1.0, F, None, r=0.05, style="american", european_calls=f)
    b8 = [x for x in rep.findings if x.check_id == "B8.european_exact"]
    assert len(b8) == 1 and b8[0].strike_indices == (1,) and b8[0].severity == "ERROR"
    assert "theorem2" in b8[0].detail
    assert_close(b8[0].magnitude, 0.01, rtol=1e-9, label="B8 excess")
    assert {x.check_id for x in rep.findings} == {"B8.european_exact"}
    rep = check_chain(100.0, K, 1.0, F, None, r=0.05, q=0.06, style="american",
                      european_calls=f)
    assert rep.passed
    assert dict(rep.checks_skipped)["B8.european_exact"].startswith("no_european_exact_route")
    rep = check_chain(100.0, K, 1.0, F, None, r=0.05, style="american", european_calls=f,
                      model_family="normal")
    assert dict(rep.checks_skipped)["B8.european_exact"].startswith("lognormal_only")
    rep = check_chain(100.0, K, 1.0, F, None, r=0.05, carry=[1.0], style="american",
                      european_calls=f)
    assert dict(rep.checks_skipped)["B8.european_exact"].startswith("carry_factors_only")


def test_b8_with_discount_factor_arrays_and_curves():
    """Per-expiry discount factors are routed on the log-linear curve through them: expiries 1, 2
    with DF 0.95, 0.97 have a negative forward on [1, 2], so P(1, 2) = 1.021 > 1 and only the
    first expiry is EUROPEAN_EXACT (ERRATA ME-08, ME-16). No warning escapes check_chain. The
    same through a pillar DiscountCurve (forwards 8% then -3%, GV-ME-16 shape)."""
    K = np.array([90.0, 100.0, 110.0])
    F1, f1 = _planted(K, 1.0, 0.05, 0.0)
    F2, f2 = _planted(K, 2.0, 0.05, 0.0)
    kw = dict(style="american", european_calls=[f1, f2])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rep = check_chain(100.0, [K, K], [1.0, 2.0], [F1, F2], None,
                          discount=np.array([0.95, 0.97]), **kw)
    b8 = [x for x in rep.findings if x.check_id == "B8.european_exact"]
    assert [(x.expiry_index, x.strike_indices) for x in b8] == [(0, (1,))]
    assert rep.diagnostics["router"]["call"] == {"EUROPEAN_EXACT": 3, "NUMERICAL_REQUIRED": 3}
    with pytest.warns(NegativeForwardWarning):
        curve = DiscountCurve.from_discount_factors([1.0, 2.0], [math.exp(-0.08),
                                                                 math.exp(-0.08 + 0.03)])
    assert_close(float(curve.fwd_df(1.0, 2.0)), GM["me08_P12"], rtol=1e-12, label="P(1, 2)")
    rep = check_chain(100.0, [K, K], [1.0, 2.0], [F1, F2], None, discount=curve, **kw)
    b8 = [x for x in rep.findings if x.check_id == "B8.european_exact"]
    assert [(x.expiry_index, x.strike_indices) for x in b8] == [(0, (1,))]


# --------------------------------------------------------------------------------------------- #
# wave 2: B18 gate and the American weak slope at negative rates
# --------------------------------------------------------------------------------------------- #
def test_b18_needs_moneyness_inside_the_short_maturity_boundary():
    """B18 (Theorem 13, [H]) applies to puts in the money relative to the exercise boundary's
    tau -> 0 limit K min(1, r/q) (Kim 1990). r 1%, q 6%, K 130: K r/q = 21.7 < S = 100, so the
    early-exercise premium is negligible (oracle CRR-2000 American - European 0.0 here) and a
    pricer with G = g is not suspect; with q 0.5% the limit is K, the put is in the money and
    G = g gets the WARNING."""
    K = [130.0]
    for q, flagged in ((0.06, False), (0.005, True)):
        g = float(orc.bs(100.0, 130.0, 1.0, 0.01, 0.2, q, "put"))
        if not flagged:
            prem = orc.crr(100.0, 130.0, 1.0, 0.01, 0.2, q, "put", n=2000) - \
                orc.crr(100.0, 130.0, 1.0, 0.01, 0.2, q, "put", american=False, n=2000)
            assert abs(prem) <= 1e-12 * 100.0
        rep = check_chain(100.0, K, 1.0, None, [max(g, 30.0)], r=0.01, q=q, style="american",
                          european_puts=[max(g, 30.0)])
        b18 = [x for x in rep.findings if x.check_id == "B18.american_put_premium"]
        assert (len(b18) == 1) is flagged, rep.findings
        if not flagged:
            assert dict(rep.checks_skipped)["B18.american_put_premium"].startswith(
                "gate_r_positive_itm")


@pytest.mark.replication
def test_american_weak_slope_bound_is_max_discount_factor():
    """Regression (found on the r -2%, q -3% CRR chain; ERRATA ME-27): the American weak
    slope bound is max_{t <= tau} P(0, t), not 1. With q <= r < 0 the American call equals the
    European one (ME-26; oracle CRR-2000 American - European 0.0) and its slope over K 50/55 is
    -1.019353 < -1 (bound -e^{0.02} = -1.020201); the put mirror (r -3%, q -2%, K 150/155) has
    slope +1.018092 > 1 (bound e^{0.03}). Correct prices are not flagged; a slope beyond
    max P is."""
    K = np.array([50.0, 55.0])
    f = np.asarray(orc.bs(100.0, K, 1.0, -0.02, 0.2, -0.03), dtype=float)
    F = np.array([orc.crr(100.0, k, 1.0, -0.02, 0.2, -0.03, "call", n=2000) for k in K])
    E = np.array([orc.crr(100.0, k, 1.0, -0.02, 0.2, -0.03, "call", american=False, n=2000)
                  for k in K])
    assert_close(F, E, atol=1e-12 * 100.0, rtol=0.0, label="ME-26: American = European")
    assert np.diff(f)[0] / 5.0 < -1.0 - 0.019
    rep = check_chain(100.0, K, 1.0, f, None, r=-0.02, q=-0.03, style="american")
    assert "B11.call_slope" in rep.checks_run and rep.passed, rep.findings
    bad = np.array([f[0], f[0] - 5.0 * 1.03])
    rep = check_chain(100.0, K, 1.0, bad, None, r=-0.02, q=-0.03, style="american")
    assert "B11.call_slope" in _ids(rep)
    Kp = np.array([150.0, 155.0])
    g = np.asarray(orc.bs(100.0, Kp, 1.0, -0.03, 0.2, -0.02, "put"), dtype=float)
    assert np.diff(g)[0] / 5.0 > 1.0 + 0.018
    rep = check_chain(100.0, Kp, 1.0, None, g, r=-0.03, q=-0.02, style="american")
    assert "B11.put_slope" in rep.checks_run and rep.passed, rep.findings


# --------------------------------------------------------------------------------------------- #
# wave 2: check_snapshot on an American snapshot
# --------------------------------------------------------------------------------------------- #
def test_check_snapshot_american_lattice_snapshot():
    """An American OptionChainSnapshot whose mids are dlab CRR-401 American values (r 1%, q 6%;
    1% half-spreads): zero findings in market mode; the American check set runs (bracket, MS-28,
    weak slopes, B4); B5 / B8 / B18 are skipped "no_european_marks" (a snapshot has none)."""
    from dlab.data.synthetic import bs_chain

    r, q = 0.01, 0.06
    base = bs_chain(LS, r, q, LSIG, list(LTAUS), LK)
    mid = np.array([binomial.price(LS, k, t, r, LSIG, q, w, style="american", steps=LSTEPS).price
                    for k, t, w in zip(base.K, base.tau, base.right)])
    snap = dataclasses.replace(base, bid=mid * 0.99, ask=mid * 1.01, mid=mid, style="american")
    rep = check_snapshot(snap)
    assert rep.passed, rep.findings[:5]
    assert rep.style == "american" and rep.measure == "traded"
    assert {"B16.american_bracket", "MS28.american_upper", "B11.call_slope",
            "B4.maturity"} <= set(rep.checks_run)
    skipped = dict(rep.checks_skipped)
    for cid in ("B5.american_ge_european", "B8.european_exact", "B18.american_put_premium"):
        assert skipped[cid] == "no_european_marks", cid
