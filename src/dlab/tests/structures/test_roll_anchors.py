"""``dlab.structures.roll.solve_plug``: the T1 anchors and the budget identity (contract §6, §10).

Battery items owned here (contract §10):
* item 1  ``test_invariant_01_budget_identity_every_pricer`` (invariant, tier T0): for every T1
  pricer plus the Ticket-B D6 mock at spot = ref, |package_value - m ref| <= 1e-8 ref on the Book
  path (``price_structure``) and |budget_residual| <= 1e-8 ref on the adapter path. At xtol 1e-6
  the residual bound is |dC/dK| xtol = 0.214369 x 1e-6 = 2.1e-7, far below 1e-8 ref = 7.45e-6
  (ERRATA DO-12). The independent golden of the identity is the T4 recovery in test_roll.py.
* item 11 ``test_invariant_11_t1_anchors`` (replication): the seven mock engines against the
  independent oracle (``dlab.tests._p4_oracle.oracle_solve_plug`` at runtime, xtol 1e-12, with
  the oracle's own BS / CRR / LR / PDE / Merton series / Lewis Heston), |dcap| <= 1e-8 and the
  4-dp strings (S15). Replication tags (contract Appendix A):

  | engine | plug | cap | tag |
  |---|---|---|---|
  | bs_flat | 866.267118 | 16.2182% | R-exact |
  | crr801 | 866.196911 | 16.2088% | method-exact (ERRATA DO-02: CRR, not LR) |
  | lr801 | 866.267129 | 16.2182% | control |
  | fdm301 | 866.279184 | 16.2198% | approximate, grid-dependent (oracle PDE = same recipe) |
  | bs_skew | 862.2231188 | 15.6756% | R-exact |
  | merton | 862.825872 | 15.7565% | R-exact (sigma_d variance matched, [H]) |
  | heston | 848.306606 | 13.8086% | corrected (ERRATA DO-01: not 23.6158%) |

  The Merton row is asserted twice: with the unrounded ``variance_matched_sigma`` (15.756510%)
  and with the plan's sigma_d = 0.1055936 (15.756512%, the DO-02 identity); both round to
  15.7565%.

Also pinned: the full mock-skew and flat-16% solves (plug, cap, c*, fixed, budget, P_a, P_b;
contract §6 "Mock skew" / "Mock flat 16%"), |cap - oracle| <= 1e-8 and |plug - oracle| <= 1e-5.

Goldens: ``_p4_oracle`` only (runtime solves; its constants are cross-checked, never the source of
a dlab number). Inputs: ``dlab.tests._p4_structures`` (fixture pricers and terms).

Sources: Phase 4 interface contract §6 (acceptance), §10 items 1 and 11, §0.3 S15, Appendix A
G1-G6, G27; SPEC §3.3, §4 T1, §9 items 1 and 11; catalog DO.C08; ERRATA DO-01, DO-02, DO-12,
DO-14, DO-15, DO-26, MC9.
"""
from __future__ import annotations

import math

import pytest

from dlab.structures import _schema as SC
from dlab.structures import pricing as PR
from dlab.structures import roll as RL
from dlab.tests import _p4_oracle as O
from dlab.tests import _p4_structures as P4
from dlab.tests._helpers import assert_close

S0, R, Q, T = O.MOCK["spot"], O.MOCK["r"], O.MOCK["q"], O.MOCK["T"]
M = O.MOCK["multiplier"]
SK = O.MOCK["skew"]
ME = dict(O.MOCK["merton"])
HES = dict(O.MOCK["heston"])
ENGINES = ("bs_flat", "crr801", "lr801", "fdm301", "bs_skew", "merton", "heston")
FOUR_DP = {"bs_flat": "16.2182", "crr801": "16.2088", "lr801": "16.2182", "fdm301": "16.2198",
           "bs_skew": "15.6756", "merton": "15.7565", "heston": "13.8086"}


def merton_sigma() -> float:
    return O.variance_matched_sigma(0.16, lam=ME["lam"], mu_j=ME["mu_j"], delta=ME["delta"])


def oracle_price_fn(name: str, *, merton_sigma_d: float | None = None):
    """Independent per-share price function price_fn(K, cp) of the oracle for a T1 engine."""
    if name == "bs_flat":
        return lambda K, cp: O.bs(S0, K, T, R, Q, 0.16, cp)
    if name == "crr801":
        return lambda K, cp: O.crr(S0, K, T, R, Q, 0.16, 801, cp)
    if name == "lr801":
        return lambda K, cp: O.lr(S0, K, T, R, Q, 0.16, 801, cp)
    if name == "fdm301":
        return lambda K, cp: O.fdm(S0, K, T, R, Q, 0.16, cp, 301, 200)
    if name == "bs_skew":
        return lambda K, cp: O.bs(S0, K, T, R, Q,
                                  O.skew(K, SK["atm"], SK["slope"], SK["floor"], O.MOCK_F0), cp)
    if name == "merton":
        sd = merton_sigma() if merton_sigma_d is None else merton_sigma_d
        return lambda K, cp: O.merton_series(S0, K, T, R, Q, sd, ME["lam"], ME["mu_j"],
                                             ME["delta"], cp)
    if name == "heston":
        return lambda K, cp: O.heston_lewis(S0, K, T, R, Q, **HES, cp=cp)
    raise KeyError(name)


_ORACLE: dict = {}


def oracle_solve(name: str, **kw) -> dict:
    """Runtime oracle solve on the mock (cached per module run)."""
    key = (name, tuple(sorted(kw.items())))
    if key not in _ORACLE:
        _ORACLE[key] = O.oracle_solve_plug(oracle_price_fn(name, **kw), S0, M)
    return _ORACLE[key]


# --------------------------------------------------------------------------------------------- #
# the two BS mock solves in full (contract §6 "Mock skew", "Mock flat 16%")
# --------------------------------------------------------------------------------------------- #
@pytest.mark.replication
def test_mock_skew_solve_in_full():
    """R-exact: plug 862.2231188, cap 0.156756444784 (both bases: L = ref), c* 14.78406176, fixed
    751.89034376, budget 737.106282, P_a 36.88783434, P_b 14.48647285."""
    r = RL.solve_plug(P4.ticket_a_mock(), P4.t1_pricers()["bs_skew"])
    o = oracle_solve("bs_skew")
    assert_close(r.cap_vs_level, o["cap_vs_level"], atol=1e-8)
    assert_close(r.cap_vs_reference, o["cap_vs_reference"], atol=1e-8)
    assert_close(r.cap_vs_level, r.cap_vs_reference, rtol=1e-15)        # L = ref on the mock
    assert_close(r.plug_strike, o["plug"], atol=1e-5)
    assert f"{100.0 * r.cap_vs_level:.4f}" == "15.6756"
    assert_close(r.required_credit, o["c_star"], atol=1e-9)
    assert_close(r.fixed_cost, o["fixed"], atol=1e-9)
    assert_close(r.budget, M * S0, rtol=1e-15)
    assert_close(r.budget, O.MOCK_BUDGET, rtol=1e-15)
    fx = r.diagnostics["fixed_legs"]
    assert fx["roles"] == ("deep", "buffer_start", "buffer_end")
    assert_close(fx["strikes"], (o["K_d"], o["K_a"], o["K_b"]), rtol=1e-15)
    assert_close(fx["prices"], (o["C_d"], o["P_a"], o["P_b"]), atol=1e-9)
    # the oracle's stored constants agree with its runtime solve (oracle self-consistency)
    for k in ("plug", "c_star", "fixed", "P_a", "P_b"):
        assert_close(o[k], O.T1["bs_skew"][k], rtol=1e-12, label=k)
    assert f"{r.plug_strike:.4f}" == "862.2231"                    # 862.2231188 (1e-5 above)
    assert f"{r.required_credit:.8f}" == "14.78406176"             # plug-independent
    assert f"{fx['prices'][1]:.8f}" == "36.88783434" and f"{fx['prices'][2]:.8f}" == "14.48647285"


@pytest.mark.replication
def test_mock_flat_solve_in_full():
    """R-exact: plug 866.267118, cap 0.1621818641, c* 16.368483, fixed 753.474765."""
    r = RL.solve_plug(P4.ticket_a_mock(), P4.t1_pricers()["bs_flat"])
    o = oracle_solve("bs_flat")
    assert_close(r.cap_vs_level, o["cap_vs_level"], atol=1e-8)
    assert_close(r.plug_strike, o["plug"], atol=1e-5)
    assert_close(r.required_credit, o["c_star"], atol=1e-9)
    assert_close(r.fixed_cost, o["fixed"], atol=1e-9)
    assert f"{100.0 * r.cap_vs_level:.4f}" == "16.2182"
    assert_close(r.plug_strike, O.T1["bs_flat"]["plug"], atol=1e-5)  # 866.267118
    assert f"{r.plug_strike:.4f}" == "866.2671"
    assert f"{r.required_credit:.6f}" == "16.368483" and f"{r.fixed_cost:.6f}" == "753.474765"


# --------------------------------------------------------------------------------------------- #
# item 11: T1 anchors
# --------------------------------------------------------------------------------------------- #
@pytest.mark.replication
@pytest.mark.parametrize("name", ENGINES)
def test_invariant_11_t1_anchors(name):
    """T1 rows vs the runtime oracle (|dcap| <= 1e-8; plug 1e-5) plus the 4-dp strings. Exact
    replications except FDM (approximate: grid-dependent, the oracle runs the same 301x200 recipe
    one strike per call) and Heston (corrected, DO-01: the Lewis oracle; the legacy 23.6158% is
    never pinned)."""
    pricer = P4.t1_pricers()[name]
    r = RL.solve_plug(P4.ticket_a_mock(), pricer)
    o = oracle_solve(name)
    assert_close(r.cap_vs_level, o["cap_vs_level"], atol=1e-8, label=name)
    assert_close(r.cap_vs_reference, o["cap_vs_reference"], atol=1e-8, label=name)
    assert_close(r.plug_strike, o["plug"], atol=1e-5, label=name)
    assert_close(r.required_credit, o["c_star"], atol=1e-7, label=name)
    assert f"{100.0 * r.cap_vs_level:.4f}" == FOUR_DP[name]
    assert_close(o["cap_vs_level"], O.T1[name]["cap"], atol=1e-12)      # oracle constants agree
    # the deep leg is checked (S5) and passes for every T1 engine
    assert r.deep_leg_ok is True and r.diagnostics["deep_leg"]["ok"] is True
    assert r.pricer_name == name and r.pricer_kind == pricer.kind
    assert r.measure == pricer.measure and r.model_id == pricer.model_id
    if name == "heston":
        # corrected (DO-01): far below the legacy artifact 23.6158%, below the marks cap
        assert r.cap_vs_level < O.T1["bs_skew"]["cap"] < \
            O.T1_INFORMATIONAL["heston_legacy_gl160"]["cap"]


@pytest.mark.replication
def test_invariant_11_t1_merton_plan_sigma_identity():
    """DO-02 identity: Merton at the plan's sigma_d = 0.1055936 gives 0.15756512 (oracle), the
    unrounded variance-matched sigma 0.15756510; both round to 15.7565%."""
    base = P4.t1_pricers()["merton"]
    assert_close(base.sigma, merton_sigma(), rtol=1e-14)
    assert_close(base.sigma, O.MERTON_SIGMA_DIFF, rtol=1e-14)
    p = PR.MertonPricer(spot=S0, r=R, q=Q, T=T, sigma=0.1055936, lam=ME["lam"],
                        mu_j=ME["mu_j"], delta=ME["delta"], name="merton_plan")
    r = RL.solve_plug(P4.ticket_a_mock(), p)
    o = oracle_solve("merton", merton_sigma_d=0.1055936)
    assert_close(r.cap_vs_level, o["cap_vs_level"], atol=1e-8)
    assert_close(o["cap_vs_level"], O.T1["merton_sigma_0_1055936"]["cap"], atol=1e-12)
    assert_close(r.cap_vs_level, 0.15756512, atol=1e-8)
    r0 = RL.solve_plug(P4.ticket_a_mock(), base)
    o0 = oracle_solve("merton")
    assert_close(r0.cap_vs_level, 0.15756510, atol=1e-8)
    # the rounding of sigma_d moves the cap by +2.2e-8 (oracle difference, 1e-9)
    assert_close(r.cap_vs_level - r0.cap_vs_level, o["cap_vs_level"] - o0["cap_vs_level"],
                 atol=1e-9)
    assert f"{100.0 * r.cap_vs_level:.4f}" == f"{100.0 * r0.cap_vs_level:.4f}" == "15.7565"


# --------------------------------------------------------------------------------------------- #
# item 1: budget identity
# --------------------------------------------------------------------------------------------- #
def _item1_cases():
    return [*ENGINES, "ticket_b_d6"]


@pytest.mark.invariant
@pytest.mark.parametrize("name", _item1_cases())
def test_invariant_01_budget_identity_every_pricer(name):
    """|package_value - m ref| <= 1e-8 ref (Book path) and |budget_residual| <= 1e-8 ref (adapter
    path) for every T1 pricer and the Ticket-B D6 mock at spot = ref = 734.53."""
    if name == "ticket_b_d6":
        terms = P4.ticket_b_terms()
        pricer = P4.ticket_b_d6_pricer(terms.reference)
    else:
        terms, pricer = P4.ticket_a_mock(), P4.t1_pricers()[name]
    r = RL.solve_plug(terms, pricer)
    ref = terms.reference
    tol = SC.BUDGET_RTOL * ref
    assert_close(r.budget, terms.multiplier * ref, rtol=1e-15)
    assert abs(r.package_value - terms.multiplier * ref) <= tol
    assert abs(r.diagnostics["budget_residual"]) <= tol
    assert abs(r.diagnostics["budget_residual_book"]) <= tol
    assert_close(r.diagnostics["budget_residual_book"], r.package_value - r.budget,
                 atol=1e-12 * ref)
    # the DO-12 bound at xtol 1e-6: |dC/dK| <= 1, so the residual is <= xtol (measured <= 2.1e-7)
    assert abs(r.diagnostics["budget_residual"]) <= r.diagnostics["xtol"]
    # Book path = adapter path leg by leg (wiring: same engine, same inputs)
    assert r.diagnostics["book_path_max_abs_diff"] <= 1e-9 * ref
    print(f"\n{name}: budget residual adapter {r.diagnostics['budget_residual']:.3e}, book "
          f"{r.diagnostics['budget_residual_book']:.3e}, book-vs-adapter "
          f"{r.diagnostics['book_path_max_abs_diff']:.3e}")


def test_budget_identity_holds_off_reference_spot():
    """S1: the identity holds for any pricing spot (Ticket-B D6 mock at spot 739.17 != ref)."""
    terms = P4.ticket_b_terms()
    r = RL.solve_plug(terms, P4.ticket_b_d6_pricer(739.17))
    assert r.spot == pytest.approx(739.17, rel=1e-15) and r.spot != terms.reference
    assert abs(r.package_value - terms.multiplier * terms.reference) <= \
        SC.BUDGET_RTOL * terms.reference
    assert math.isfinite(r.cap_vs_level) and math.isfinite(r.cap_vs_reference)
