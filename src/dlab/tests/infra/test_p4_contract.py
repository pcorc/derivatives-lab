"""Phase 4 exit criteria, end to end (lead integration acceptance test).

IMPLEMENTATION_PLAN.md Phase 4 exit: "T1 anchors (Heston 13.8086% corrected), method rows within
5 bp, T2 Jacobian, F1/F2 anchors, the 11-item invariant battery". This file asserts those
criteria, and the cross-cutting owner decisions and lead defaults of the Phase 4 interface
contract, from the contract text alone:

1. T1 anchors (item 11; ERRATA DO-01, DO-02): BS flat 16.2182%, CRR-801 16.2088%, LR-801 control,
   FDM 301x200 per strike 16.2198%, BS skew 15.6756%, Merton 15.7565% (sigma_d variance-matched and
   the plan's 0.1055936), Heston 13.8086% with plug 848.31 (corrected).
2. Method rows within 5 bp of BS flat (item 8; DO-21), and the single criterion.
3. T2 leg-bump Jacobian (items 4 and 11; DO-03 bump semantics).
4. F1 / F2 anchors (DO-08, DO-09): BS 7.1433, Merton 9.1557, Heston 6.7993; LR(201) - BS < 1e-5.
5. Budget identity (item 1) and T4 known-plug recovery.
6. D6: strikes off the strike level L, both cap bases (level primary), budget m x reference, the
   pricing spot separate from both (S1).
7. D7: the cash sleeve (1 - m) ref e^{(r_s - e) t}, its rate source, the NAV and the inception
   identity NAV = ref at a spot != ref.
8. DO-04 corrected plateaus and bounds (static r_s = 0 and D7), payoff slopes.
9. Deep-leg guard (S5, DO-26): exact BS reference for bs_iv engines (genuine deep put passes),
   negligibility / arbitrage / vs_reference refusals before any cap, the flag path; S7 deep IV.
10. Existence diagnoses (DO-06) and marks safety (item 10, S6) by typed attributes.
11. Point-in-time clock and the T3 grid (S3, DO-25): t_elapsed path = valuation path; base value.

Independence: every golden is printed in the contract or recomputed at runtime here from the
independent oracle ``tests/_p4_oracle.py`` (own BSM / CRR / LR / PDE / Merton series; Heston by the
repo Lewis oracle; ``oracle_solve_plug``) or plain ``math``. Terms, structures, marks and pricers
are built here from the contract's numbers through the public constructors (not from
``dlab.structures.fixtures`` or ``tests/_p4_structures.py``), and the library is reached only
through the package exports (``dlab.structures``, ``dlab.viz``), so the file also checks the G7
wiring. It needs neither matplotlib nor pandas and runs in a few seconds.

Replication tags (contract Appendix A): T1 BS flat / skew / Merton / T2 / F1 / F2 R-exact; CRR /
LR R-exact (method); FDM approximate (grid-dependent); Heston corrected (DO-01); D6 / D7 / T3
derived.

Sources: Phase 4 interface contract §0.1 (D6, D7), §0.3 (S1, S2, S3, S5, S6, S7, S15), §0.4,
§2-§10, Appendix A (G1-G35); IMPLEMENTATION_PLAN.md §4 Phase 4 exit, §5.1; ERRATA DO-01, DO-02,
DO-03, DO-04, DO-05, DO-06, DO-08, DO-09, DO-11, DO-13, DO-16, DO-21, DO-24, DO-25, DO-26, MC8,
MC9.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from dlab import structures as S
from dlab import viz as V
from dlab.models import heston as heston_engine
from dlab.structures import _schema as SC
from dlab.tests import _p4_oracle as O
from dlab.tests._helpers import assert_close

# ============================================================================ contract inputs
# shared mock (contract §1.4; PROPOSED): S0 = ref = L = pricing spot; T = 1.0 (term_years)
S0, R, Q, T1Y, M = 745.38, 0.042, 0.0118, 1.0, 0.9889
F0 = S0 * math.exp((R - Q) * T1Y)                        # frozen skew forward 768.2338319210
SKEW = dict(atm=0.16, slope=0.55, floor=0.09)
MERTON = dict(lam=0.5, mu_j=-0.08, delta=0.15)
HESTON = dict(kappa=2.0, theta=0.0256, xi=0.5, rho=-0.7, v0=0.0256)
HESTON_ALT = dict(kappa=1.0, theta=0.04, xi=1.0, rho=-0.9, v0=0.04)   # fat left tail (DO-26)
MKT = dict(spot=S0, r=R, q=Q, T=T1Y)
K_D = 0.01 * S0
# Ticket B (OBSERVED; L = 739.17 INFERRED, DO-11) and the F5 mark (INFERRED)
TB_STRIKES = (7.39, 739.17, 665.25, 865.49)
TB_RIGHTS = ("call", "put", "put", "call")
TB_SIDES = (1, 1, -1, -1)
TB_REF, TB_L, TB_CONTRACTS = 734.53, 739.17, 206
F5_VAL, F5_T, F5_T_ELAPSED = "2026-07-18", 307 / 365, 60 / 365
F5_SKEW = dict(atm=0.155, slope=0.55, floor=0.09)
F5_FWD = S0 * math.exp((R - Q) * F5_T)


def mock_terms(**kw) -> S.BufferCapTerms:
    args = dict(reference=S0, multiplier=M, contracts=15997, trade_date="2026-07-17",
                expiry="2027-07-16", term_years=1.0)
    args.update(kw)
    return S.BufferCapTerms(**args)


def ticket_b_terms() -> S.BufferCapTerms:
    return S.BufferCapTerms(reference=TB_REF, strike_setting_level=TB_L, multiplier=M,
                            contracts=TB_CONTRACTS, trade_date="2026-05-19",
                            expiry="2027-05-21")


def ticket_b() -> S.SetStructure:
    return S.SetStructure.from_dollar_strikes(
        deep=TB_STRIKES[0], buffer_start=TB_STRIKES[1], buffer_end=TB_STRIKES[2],
        cap=TB_STRIKES[3], reference=TB_REF, strike_setting_level=TB_L, multiplier=M,
        contracts=TB_CONTRACTS, trade_date="2026-05-19", expiry="2027-05-21")


def skew_marks(forward=F0, **kw) -> S.LogMoneynessSkew:
    return S.LogMoneynessSkew(**{**SKEW, **kw}, forward=forward)


def t1_pricers() -> dict[str, object]:
    sig_d = S.variance_matched_sigma(0.16, **MERTON)
    return {
        "bs_flat": S.BSMarksPricer(**MKT, marks=S.FlatVol(0.16), name="bs_flat"),
        "crr801": S.LatticePricer(**MKT, sigma=0.16, steps=801, method="crr", name="crr801"),
        "lr801": S.LatticePricer(**MKT, sigma=0.16, steps=801, method="lr", name="lr801"),
        "fdm301": S.FDMPricer(**MKT, sigma=0.16, n_space=301, n_time=200, name="fdm301"),
        "bs_skew": S.BSMarksPricer(**MKT, marks=skew_marks(), name="bs_skew"),
        "merton": S.MertonPricer(**MKT, sigma=sig_d, **MERTON, name="merton"),
        "heston": S.HestonPricer(**MKT, **HESTON, name="heston"),
    }


# oracle price functions price_fn(K, cp) for oracle_solve_plug (cp = +1 call, -1 put)
def _oracle_fn(name: str, sig_d: float | None = None):
    if name == "bs_flat":
        return lambda K, cp: O.bs(S0, K, T1Y, R, Q, 0.16, cp)
    if name == "crr801":
        return lambda K, cp: O.crr(S0, K, T1Y, R, Q, 0.16, 801, cp)
    if name == "lr801":
        return lambda K, cp: O.lr(S0, K, T1Y, R, Q, 0.16, 801, cp)
    if name == "fdm301":
        return lambda K, cp: O.fdm(S0, K, T1Y, R, Q, 0.16, cp, n_space=301, n_time=200)
    if name == "bs_skew":
        return lambda K, cp: O.bs(S0, K, T1Y, R, Q, O.skew(K, **SKEW, F=F0), cp)
    if name == "merton":
        s = O.variance_matched_sigma(0.16, **MERTON) if sig_d is None else sig_d
        return lambda K, cp: O.merton_series(S0, K, T1Y, R, Q, s, MERTON["lam"], MERTON["mu_j"],
                                             MERTON["delta"], cp)
    if name == "heston":
        return lambda K, cp: O.heston_lewis(S0, K, T1Y, R, Q, *HESTON.values(), cp=cp)
    raise KeyError(name)


#: contract §6 T1 table (printed digits) and the 4-dp strings (S15)
T1_PRINTED = {
    "bs_flat": (866.267118, 0.1621818641, "16.2182"),
    "crr801": (866.196911, 0.162087674, "16.2088"),
    "lr801": (866.267129, 0.16218188, "16.2182"),
    "fdm301": (866.279184, 0.162198052, "16.2198"),
    "bs_skew": (862.2231188, 0.156756444784, "15.6756"),
    "merton": (862.825872, 0.157565097, "15.7565"),
    "heston": (848.306606, 0.138086086, "13.8086"),
}


def _printed_tol(x: float) -> float:
    """Half a unit in the last printed digit of ``x`` (as printed by the contract)."""
    text = repr(x)
    dp = len(text.split(".")[1]) if "." in text else 0
    return 0.5 * 10.0 ** (-dp)


@pytest.fixture(scope="module")
def t1():
    """dlab solves (default xtol) and oracle solves (xtol 1e-12) of the seven T1 engines."""
    terms = mock_terms()
    pricers = t1_pricers()
    out = {}
    for name, p in pricers.items():
        out[name] = (S.solve_plug(terms, p), O.oracle_solve_plug(_oracle_fn(name), S0, M))
    return out


# ============================================================================ 1. T1 anchors
@pytest.mark.replication
@pytest.mark.parametrize("name", list(T1_PRINTED))
def test_t1_anchors_vs_oracle_and_contract(t1, name):
    """R-exact (BS flat, skew, Merton; CRR / LR as methods), approximate (FDM, grid-dependent),
    corrected (Heston, DO-01): |dcap| <= 1e-8 and |dplug| <= 1e-5 vs the runtime oracle; the
    contract's printed plug and cap to their printed digits; the 4-dp string (S15)."""
    r, o = t1[name]
    plug, cap, pct = T1_PRINTED[name]
    assert_close(r.cap_vs_level, o["cap_vs_level"], atol=1e-8, label=f"{name} cap")
    assert_close(r.plug_strike, o["plug"], atol=1e-5, label=f"{name} plug")
    assert_close(r.cap_vs_level, r.cap_vs_reference, atol=1e-15)        # L = ref on the mock
    assert_close(r.plug_strike, plug, atol=_printed_tol(plug) + 2 * SC.DEFAULT_XTOL)
    assert_close(o["cap_vs_level"], cap, atol=_printed_tol(cap) + 1e-12)
    assert f"{100.0 * r.cap_vs_level:.4f}" == pct, (name, r.cap_vs_level)
    assert r.deep_leg_ok is True
    deep = r.diagnostics["deep_leg"]
    exp_ref = "bs_closed_form" if r.vol_basis == "bs_iv" else "forward_intrinsic"
    assert deep["reference"] == exp_ref and deep["ok"] is True
    assert_close(deep["forward_intrinsic"], 729.4889822720, atol=1e-10)
    assert_close(deep["forward_intrinsic"], O.forward_intrinsic(S0, K_D, T1Y, R, Q), rtol=1e-14)


def test_t1_heston_corrected_plug_and_merton_identities(t1):
    r, _ = t1["heston"]
    assert f"{r.plug_strike:.2f}" == "848.31" and r.measure == "Q-model:heston"
    assert r.vega_kind == "sqrt_v0"
    # the legacy GL-160 artifact (23.615758%) is never what the corrected engine reports
    assert abs(r.cap_vs_level - 0.23615758) > 0.09
    # Merton sigma_d: variance-matched (MC9) and the plan's 0.1055936 (DO-02 identity)
    sig_d = S.variance_matched_sigma(0.16, **MERTON)
    assert_close(sig_d, 0.10559356041, rtol=1e-11)
    assert_close(sig_d, O.variance_matched_sigma(0.16, **MERTON), rtol=1e-15)
    p2 = S.MertonPricer(**MKT, sigma=0.1055936, **MERTON, name="merton_plan_sigma")
    r2 = S.solve_plug(mock_terms(), p2)
    o2 = O.oracle_solve_plug(_oracle_fn("merton", 0.1055936), S0, M)
    assert_close(r2.cap_vs_level, o2["cap_vs_level"], atol=1e-8)
    assert_close(o2["cap_vs_level"], 0.15756512, atol=5e-9)
    assert f"{100.0 * r2.cap_vs_level:.4f}" == "15.7565"


def test_t1_credit_decomposition_flat_and_skew(t1):
    """G1 / G2: c* = fixed - budget; fixed = C(K_d) + P(K_a) - P(K_b) priced once."""
    flat, _ = t1["bs_flat"]
    assert_close([flat.required_credit, flat.fixed_cost], [16.368483, 753.474765], atol=5e-7)
    skew, o = t1["bs_skew"]
    assert_close([skew.required_credit, skew.fixed_cost], [14.78406176, 751.89034376], atol=5e-9)
    assert_close([skew.fixed_cost, skew.required_credit], [o["fixed"], o["c_star"]], atol=1e-10)
    assert_close([o["P_a"], o["P_b"]], [36.88783434, 14.48647285], atol=5e-9)
    assert_close(skew.budget, M * S0, rtol=1e-15)
    assert_close(skew.budget, 737.106282, atol=5e-7)


# ============================================================================ 2. method rows
def test_method_rows_within_5bp_single_criterion():
    """Item 8 (DO-21): CRR -0.94 bp, LR +0.0002 bp, FDM +0.16 bp vs a BS-flat solve at the row's
    own sigma (1e-4 bp vs the oracle); method_check passes with a >= 4 bp margin. A tighter
    tolerance fails exactly the rows beyond it (single criterion |dcap| < tol, no |dK| rule)."""
    terms = mock_terms()
    p = t1_pricers()
    table = S.compare_engines(terms, {k: p[k] for k in ("bs_flat", "crr801", "lr801", "fdm301")},
                              smile_strikes=[S0])
    rows = {row.name: row for row in table.rows}
    flat = O.oracle_solve_plug(_oracle_fn("bs_flat"), S0, M)["cap_vs_level"]
    printed = {"crr801": -0.94, "lr801": 0.0002, "fdm301": 0.16}
    for name, bp in printed.items():
        o = O.oracle_solve_plug(_oracle_fn(name), S0, M)["cap_vs_level"]
        assert rows[name].kind == "method-check" and rows[name].measure == "Q"
        assert_close(rows[name].dcap_bp_vs_bs_flat, (o - flat) / SC.BP, atol=1e-4, label=name)
        assert_close(rows[name].dcap_bp_vs_bs_flat, bp, atol=0.005 if abs(bp) > 0.01 else 5e-5)
    assert math.isnan(rows["bs_flat"].dcap_bp_vs_bs_flat)          # a model row is not checked
    mc = S.method_check(table)
    assert mc.passed
    assert_close([mc.tol_bp, SC.METHOD_CHECK_BP], [5.0, 5.0], rtol=1e-15)
    assert mc.max_abs_bp < 1.0 and SC.METHOD_CHECK_BP - mc.max_abs_bp >= 4.0
    tight = S.method_check(table, tol_bp=0.5)
    assert not tight.passed and tuple(tight.failures) == ("crr801",)


# ============================================================================ 3. T2 Jacobian
def _t2_oracle(role: str | None) -> float:
    """Oracle T2 cap with +0.01 vol on one role (DO-03): a fixed leg at its own strike only;
    "cap" for every trial strike of the short call; None = parallel (all four)."""
    Kd, Ka, Kb = 0.01 * S0, 1.0 * S0, 0.9 * S0

    def fn(K, cp):
        s = O.skew(K, **SKEW, F=F0)
        hit = {"deep": cp == 1 and K == Kd, "buffer_start": cp == -1 and K == Ka,
               "buffer_end": cp == -1 and K == Kb, "cap": cp == 1 and K != Kd}
        bump = role is None or hit[role]
        return O.bs(S0, K, T1Y, R, Q, s + (0.01 if bump else 0.0), cp)

    return O.oracle_solve_plug(fn, S0, M)["cap_vs_level"]


@pytest.mark.replication
def test_t2_leg_bump_jacobian():
    """Items 4 and 11 (R-exact): base 15.675644%; bumped deep 15.675644 / buffer_start 14.015418 /
    buffer_end 17.025119 / cap 17.143854; parallel 16.626082 (|dcap| <= 1e-8 vs the oracle);
    signs put_a down, put_b up, call up, deep |dcap| < 1e-6; 4-dp strings (S15)."""
    jac = S.leg_bump_jacobian(mock_terms(), skew_marks(), **MKT)
    assert tuple(jac.roles) == SC.LEG_ROLES and jac.basis == "cap_vs_level"
    base = O.oracle_solve_plug(_oracle_fn("bs_skew"), S0, M)["cap_vs_level"]
    assert_close(jac.cap_base, base, atol=1e-8)
    oracle = [_t2_oracle(role) for role in SC.LEG_ROLES]
    assert_close(jac.cap_bumped, oracle, atol=1e-8)
    assert_close(jac.parallel_cap, _t2_oracle(None), atol=1e-8)
    assert_close(jac.cap_bumped, [0.15675644, 0.14015418, 0.17025119, 0.17143854], atol=1e-8)
    assert_close(jac.parallel_cap, 0.16626082, atol=1e-8)
    assert [f"{100.0 * c:.4f}" for c in jac.cap_bumped[1:]] == ["14.0154", "17.0251", "17.1439"]
    d = dict(zip(jac.roles, jac.dcap))
    assert abs(d["deep"]) < 1e-6
    assert d["buffer_start"] < 0.0 < d["buffer_end"] and d["cap"] > 0.0
    assert_close([d["buffer_start"], d["buffer_end"], d["cap"]],
                 [-0.01660226, 0.01349475, 0.01468210], atol=1e-8)


# ============================================================================ 4. F1 / F2
F1 = dict(S=100.0, K=105.0, T=0.5, r=0.05, q=0.01, sigma=0.22)            # SPEC
F2_MKT = dict(S=100.0, K=100.0, T=0.5, r=0.05, q=0.01)                    # INFERRED (DO-09)


@pytest.mark.replication
def test_f1_binomial_anchor():
    """F1 (R-exact, DO-08): LR(201) - BS = -7.406702e-6 (|.| < 1e-5), CRR(201) - BS = +4.043070e-3,
    signed and vs the oracle lattices; CRR order ~ -1, LR order ~ -2 over odd n 11..401."""
    d = V.binomial_convergence_data(params=F1)
    bs = O.bs(100.0, 105.0, 0.5, 0.05, 0.01, 0.22, 1)
    assert_close(d.bs, bs, rtol=1e-13)
    assert_close(bs, 4.9125167407, atol=5e-11)
    assert int(d.anchor_steps) == 201
    assert_close(d.lr_error_at_anchor, O.lr(100.0, 105.0, 0.5, 0.05, 0.01, 0.22, 201, 1) - bs,
                 atol=1e-9)
    assert_close(d.crr_error_at_anchor, O.crr(100.0, 105.0, 0.5, 0.05, 0.01, 0.22, 201, 1) - bs,
                 atol=1e-7)
    assert_close([d.lr_error_at_anchor, d.crr_error_at_anchor], [-7.406702e-6, 4.043070e-3],
                 atol=5e-12 + 5e-10)
    assert abs(d.lr_error_at_anchor) < 1e-5 and d.anchor_holds
    assert -1.2 < d.crr_slope < -0.8 and -2.2 < d.lr_slope < -1.8


@pytest.mark.replication
def test_f2_three_dynamics_atm_anchors():
    """F2 (R-exact at the DO-09 market): BS 22% 7.143268427414, Merton 9.155656795338, Heston
    6.799271139612 through the structures adapters, vs the oracle (BS closed form, Merton series,
    Heston Lewis); 4-dp strings 7.1433 / 9.1557 / 6.7993; the F2 plot data agree."""
    mkt = dict(spot=100.0, r=0.05, q=0.01, T=0.5)
    mer = dict(sigma=0.22, lam=0.75, mu_j=-0.10, delta=0.25)
    hes = dict(kappa=2.0, theta=0.05, xi=0.6, rho=-0.7, v0=0.0484)
    got = {
        "bs": S.BSMarksPricer(**mkt, marks=S.FlatVol(0.22)).price(100.0, "call"),
        "merton": S.MertonPricer(**mkt, **mer).price(100.0, "call"),
        "heston": S.HestonPricer(**mkt, **hes).price(100.0, "call"),
    }
    oracle = {
        "bs": O.bs(100.0, 100.0, 0.5, 0.05, 0.01, 0.22, 1),
        "merton": O.merton_series(100.0, 100.0, 0.5, 0.05, 0.01, 0.22, 0.75, -0.10, 0.25, 1),
        "heston": O.heston_lewis(100.0, 100.0, 0.5, 0.05, 0.01, *hes.values(), cp=1),
    }
    assert_close(got["bs"], oracle["bs"], rtol=1e-12)
    assert_close(got["merton"], oracle["merton"], atol=1e-10)
    assert_close(got["heston"], oracle["heston"], atol=1e-9)
    assert_close([oracle["bs"], oracle["merton"], oracle["heston"]],
                 [7.143268427414, 9.155656795338, 6.799271139612], atol=1e-12)
    assert [f"{got[k]:.4f}" for k in ("bs", "merton", "heston")] == ["7.1433", "9.1557", "6.7993"]
    params = {**F2_MKT, "bs": {"sigma": 0.22}, "merton": mer, "heston": hes}
    d = V.dynamics_smile_data(params=params, ratios=(0.9, 1.0, 1.1))
    assert_close([d.atm_price[k] for k in ("bs", "merton", "heston")],
                 [oracle["bs"], oracle["merton"], oracle["heston"]], atol=1e-9)
    assert dict(d.measures) == {"bs": ("Q",), "merton": ("Q-model:merton",),
                                "heston": ("Q-model:heston",)}


# ============================================================================ 5. budget identity
def test_budget_identity_every_t1_pricer(t1):
    """Item 1: |package - m ref| <= 1e-8 ref (Book path) and the adapter-path residual too."""
    for name, (r, _) in t1.items():
        assert abs(r.package_value - M * S0) <= SC.BUDGET_RTOL * S0, name
        assert abs(r.diagnostics["budget_residual"]) <= SC.BUDGET_RTOL * S0, name
        assert_close(r.required_credit, r.fixed_cost - r.budget, atol=1e-12, label=name)
        assert len(r.blotter) == 4 and tuple(row.role for row in r.blotter) == SC.LEG_ROLES


def test_t4_known_plug_recovery():
    """T4 (plan §5.1): plant K* = 1.15 L, m* from the oracle's own prices (independent of dlab);
    the solve recovers K* within 2 xtol and cap 15% within 1e-8."""
    fn = _oracle_fn("bs_skew")
    k_star = 1.15 * S0
    fixed = fn(K_D, 1) + fn(S0, -1) - fn(0.9 * S0, -1)
    m_star = (fixed - fn(k_star, 1)) / S0
    assert_close(m_star, 0.9874110424, atol=5e-11)
    r = S.solve_plug(mock_terms(multiplier=m_star), t1_pricers()["bs_skew"])
    assert abs(r.plug_strike - k_star) <= 2 * SC.DEFAULT_XTOL
    assert_close(r.cap_vs_level, 0.15, atol=1e-8)
    assert abs(r.package_value - m_star * S0) <= SC.BUDGET_RTOL * S0


# ============================================================================ 6. D6
@pytest.mark.parametrize("spot,plug,cap_l,cap_r", [
    (734.53, "845.8980", "14.4389", "15.1618"),
    (739.17, "836.4707", "13.1635", "13.8784"),
])
def test_d6_strike_level_and_both_cap_bases(spot, plug, cap_l, cap_r):
    """D6 (contract §0.4 DO-24 / DO-11 table): Ticket-B terms, strikes off L = 739.17, budget
    m x 734.53, T 367/365 by dates, mock skew with F = spot e^{(r - q)T}; plug and both caps vs
    the runtime oracle (1e-8) and the printed 4-dp table; the pricing spot is recorded apart from
    ref and L (S1)."""
    terms = ticket_b_terms()
    T, clock = terms.term()
    assert_close(T, 367 / 365, rtol=1e-12)
    assert clock == "dates"
    assert_close([leg.strike for leg in terms.fixed_legs()],
                 [0.01 * TB_L, 1.0 * TB_L, 0.9 * TB_L], rtol=1e-12)
    fwd = spot * math.exp((R - Q) * T)
    p = S.BSMarksPricer(spot=spot, r=R, q=Q, T=T, marks=skew_marks(forward=fwd), name="d6")
    r = S.solve_plug(terms, p)
    o = O.oracle_solve_plug(lambda K, cp: O.bs(spot, K, T, R, Q, O.skew(K, **SKEW, F=fwd), cp),
                            TB_REF, M, level=TB_L)
    assert_close(r.plug_strike, o["plug"], atol=1e-5)
    assert_close([r.cap_vs_level, r.cap_vs_reference], [o["cap_vs_level"], o["cap_vs_reference"]],
                 atol=1e-8)
    assert_close([r.cap_vs_level, r.cap_vs_reference],
                 [r.plug_strike / TB_L - 1.0, r.plug_strike / TB_REF - 1.0], rtol=1e-14)
    assert f"{r.plug_strike:.4f}" == plug
    assert (f"{100 * r.cap_vs_level:.4f}", f"{100 * r.cap_vs_reference:.4f}") == (cap_l, cap_r)
    assert_close(r.budget, M * TB_REF, rtol=1e-15)                    # m x ref, not m x L
    d = r.diagnostics
    assert_close([d["spot"], d["reference"], d["strike_setting_level"]], [spot, TB_REF, TB_L],
                 rtol=1e-15)
    assert SC.CAP_BASES[0] == "strike_level"                          # level primary
    assert abs(r.package_value - M * TB_REF) <= SC.BUDGET_RTOL * TB_REF


def test_d6_ticket_b_observed_caps():
    """G19: cap vs ref 17.8291%, vs L 17.0894% (a 73.96 bp gap), exact arithmetic."""
    tb = ticket_b()
    assert_close(tb.cap_vs_reference, 865.49 / 734.53 - 1.0, rtol=1e-12)
    assert_close(tb.cap_vs_level, 865.49 / 739.17 - 1.0, rtol=1e-12)
    assert_close([tb.cap_vs_reference, tb.cap_vs_level], [0.178291, 0.170894], atol=5e-7)
    assert_close((tb.cap_vs_reference - tb.cap_vs_level) / SC.BP, 73.96, atol=5e-3)


# ============================================================================ 7. D7
def test_d7_sleeve_rate_source_and_nav():
    """D7 / S2: sleeve (1 - m) ref e^{(r_s - e) t}; r_s defaults to the pricing rate
    ("pricing_rate"), a structure sleeve_rate wins ("terms"); F5 NAV = package + sleeve (§7)."""
    assert_close(S.sleeve_value(reference=S0, multiplier=M, t=1.0, rate=R),
                 (1 - M) * S0 * math.exp(R), rtol=1e-12)
    assert_close(S.sleeve_value(reference=S0, multiplier=M, t=1.0, rate=R), 8.62861482,
                 atol=5e-9)
    assert_close(S.sleeve_value(reference=S0, multiplier=M, t=0.5, rate=R, expense_rate=0.01),
                 (1 - M) * S0 * math.exp((R - 0.01) * 0.5), rtol=1e-12)
    with pytest.raises(ValueError):
        S.sleeve_value(reference=S0, multiplier=M, t=-0.1, rate=R)
    tb = ticket_b()
    f5 = S.BSMarksPricer(spot=S0, r=R, q=Q, T=F5_T, marks=S.LogMoneynessSkew(**F5_SKEW,
                                                                             forward=F5_FWD))
    mk = S.mark_structure(tb, f5, valuation=F5_VAL)
    sig = [O.skew(K, **F5_SKEW, F=F5_FWD) for K in TB_STRIKES]
    pkg = O.package_value(S0, TB_STRIKES, TB_RIGHTS, TB_SIDES, F5_T, R, Q, sig)
    sleeve = O.sleeve(TB_REF, M, F5_T_ELAPSED, R)
    assert_close(mk.package_value_share, pkg, rtol=1e-10)
    assert_close(mk.sleeve_per_share, sleeve, rtol=1e-12)
    assert mk.sleeve_rate_source == "pricing_rate"
    assert_close(mk.sleeve_rate, R, rtol=1e-15)
    assert_close(mk.fund_nav_per_ref_share, pkg + sleeve, rtol=1e-10)
    assert_close([mk.package_value_share, mk.sleeve_per_share, mk.fund_nav_per_ref_share],
                 [741.508065, 8.209769, 749.717834], atol=5e-7)
    N = TB_CONTRACTS * SC.CONTRACT_MULTIPLIER
    assert_close([mk.options_nav_usd, mk.cash_sleeve_usd], [pkg * N, sleeve * N], rtol=1e-10)
    assert_close([mk.options_nav_usd, mk.cash_sleeve_usd], [15_275_066.13, 169_121.24],
                 atol=5e-3)
    assert_close(mk.fund_nav_usd, mk.options_nav_usd + mk.cash_sleeve_usd, rtol=1e-14)
    assert mk.measures["fund_nav_usd"] == ("Q", "traded")
    assert mk.measures["cash_sleeve_usd"] == ("traded",)
    # static sleeve: the structure's sleeve_rate = 0 wins over the pricing rate
    st = S.mark_structure(dataclasses.replace(tb, sleeve_rate=0.0), f5, valuation=F5_VAL)
    assert st.sleeve_rate_source == "terms"
    assert_close([st.sleeve_per_share, st.fund_nav_per_ref_share], [8.153283, 749.661348],
                 atol=5e-7)
    assert_close(st.sleeve_per_share, (1 - M) * TB_REF, rtol=1e-12)


def test_d7_inception_identity_at_a_spot_other_than_the_reference():
    """S1 / item 6: Ticket-B D6 mock at spot 739.17 != ref 734.53: package = m ref and NAV per
    reference share = ref (D7 sleeve at t = 0), both within 1e-8 ref."""
    terms = ticket_b_terms()
    T, _ = terms.term()
    fwd = 739.17 * math.exp((R - Q) * T)
    p = S.BSMarksPricer(spot=739.17, r=R, q=Q, T=T, marks=skew_marks(forward=fwd))
    r = S.solve_plug(terms, p)
    mk = S.mark_structure(r.structure, p, valuation="2026-05-19", t_elapsed=0.0)
    assert abs(mk.package_value_share - M * TB_REF) <= 1e-8 * TB_REF
    assert abs(mk.fund_nav_per_ref_share - TB_REF) <= 1e-8 * TB_REF
    assert_close(mk.t_elapsed, 0.0, atol=1e-15)
    assert mk.deep_leg_ok is True


# ============================================================================ 8. DO-04 bounds
@pytest.mark.parametrize("sleeve_rate,printed", [
    (0.0, (0.15785644, 0.00110000, 0.10110000)),       # static r_s = e = 0 (DO-04)
    (None, (0.15833257, 0.00157613, 0.10157613)),      # D7: r_s = r = 4.2%, T 1
])
def test_do04_plateaus_and_bounds_mock(t1, sleeve_rate, printed):
    """DO-04 under D7 on the solved mock-skew structure: upside (K_c - K_d + sleeve_T)/ref - 1,
    buffer (K_a - K_d + sleeve_T)/ref - 1, shift (K_a - K_b - K_d + sleeve_T)/ref; the fund-return
    upper bound is cap + (1 - m) e^{(r_s - e)T} - K_d/ref, not the spec's cap + (1 - m)."""
    r, _ = t1["bs_skew"]
    st = r.structure if sleeve_rate is None else dataclasses.replace(r.structure,
                                                                     sleeve_rate=sleeve_rate)
    grid = np.linspace(0.3 * S0, 1.6 * S0, 2001)
    pp = S.payoff_profile(st, S_T=grid, pricing_rate=R)
    rs = R if sleeve_rate is None else 0.0
    sleeve_T = O.sleeve(S0, M, T1Y, rs)
    K = [float(k) for k in st.strikes]
    exp = O.plateaus(K[0], K[1], K[2], K[3], S0, sleeve_T)
    assert_close(pp.sleeve_T, sleeve_T, rtol=1e-12)
    for key in ("upside", "buffer", "shift_below_buffer_end"):
        assert_close(pp.plateaus[key], exp[key], rtol=1e-12, label=key)
    assert_close([pp.plateaus["upside"], pp.plateaus["buffer"],
                  pp.plateaus["shift_below_buffer_end"]], printed, atol=1e-8)
    upper = r.cap_vs_reference + (1 - M) * math.exp(rs * T1Y) - K[0] / S0
    assert_close(float(np.max(pp.fund_return)), upper, atol=1e-12)
    assert abs(upper - (r.cap_vs_reference + (1 - M))) > 5e-3        # the spec's bound is wrong
    nav = O.nav_T(grid, K, ("call", "put", "put", "call"), (1, 1, -1, -1), sleeve_T)
    assert_close(pp.nav_T, nav, rtol=1e-12)
    above = grid >= K[2]
    lo = pp.plateaus["shift_below_buffer_end"] + (K[2] / S0 - 1.0)
    fr = pp.fund_return[above]
    assert np.all(fr >= lo - 1e-12) and np.all(fr <= pp.plateaus["upside"] + 1e-12)
    assert pp.measures["nav_T"] == ("Q-model-free", "traded")


def test_do04_ticket_b_plateaus_static_and_d7():
    """Ticket B at its actual strikes: static 17.933002 / 0.735611 / 10.167493%; D7 over 367/365
    (sleeve_T 8.50497091) 17.980882 / 0.783490 / 10.215372%; FD slopes in {0, 1} off the kinks."""
    tb = ticket_b()
    grid = np.linspace(0.3 * TB_REF, 1.6 * TB_REF, 2001)
    for rate, printed in ((0.0, (0.17933002, 0.00735611, 0.10167493)),
                          (R, (0.17980882, 0.00783490, 0.10215372))):
        pp = S.payoff_profile(dataclasses.replace(tb, sleeve_rate=rate), S_T=grid)
        assert_close(pp.sleeve_T, O.sleeve(TB_REF, M, 367 / 365, rate), rtol=1e-12)
        exp = O.plateaus(*TB_STRIKES, TB_REF, pp.sleeve_T)
        got = [pp.plateaus[k] for k in ("upside", "buffer", "shift_below_buffer_end")]
        assert_close(got, [exp["upside"], exp["buffer"], exp["shift_below_buffer_end"]],
                     rtol=1e-12)
        assert_close(got, printed, atol=1e-8)
    assert_close(O.sleeve(TB_REF, M, 367 / 365, R), 8.50497091, atol=5e-9)
    slope = np.diff(pp.nav_T) / np.diff(grid)
    straddle = np.zeros(slope.size, bool)
    for k in TB_STRIKES:
        straddle |= (grid[:-1] < k) & (grid[1:] > k)
    dev = np.minimum(np.abs(slope[~straddle]), np.abs(slope[~straddle] - 1.0))
    assert float(np.max(dev)) <= 1e-12


# ============================================================================ 9. deep-leg guard
@dataclasses.dataclass(frozen=True, kw_only=True)
class _LegacyHeston(S.HestonPricer):
    """NEGATIVE CONTROL (test-local): the legacy fixed 160-node Gauss-Legendre rule on (0, 200]
    (ERRATA DO-01), which prices the deep call below forward intrinsic."""

    def price(self, K, right, *, role=None):
        Ka = np.asarray(K, dtype=float)
        res = heston_engine.price(self.spot, np.atleast_1d(Ka), self.T, self.r, q=self.q,
                                  right=right, kappa=self.kappa, theta=self.theta, xi=self.xi,
                                  rho=self.rho, v0=self.v0, u_max=200.0, n_nodes=160)
        out = np.asarray(res.price, dtype=float).reshape(Ka.shape)
        return float(out) if Ka.ndim == 0 else out


def test_deep_leg_guard_exact_reference_for_bs_iv_engines():
    """S5 / DO-26: a genuine deep put passes on bs_iv engines (exact BS reference): mock skew at
    slope 1 (sigma(K_d) 0.901659, deep put 1.4794e-6 > 1e-6) solves to 15.3695%; FDM sigma .6 at
    301x200 is outside the validated domain and is refused (kind "vs_reference")."""
    p = S.BSMarksPricer(**MKT, marks=skew_marks(slope=1.0))
    chk = S.deep_leg_check(p, K_D)
    sig = O.skew(K_D, **{**SKEW, "slope": 1.0}, F=F0)
    fi = O.forward_intrinsic(S0, K_D, T1Y, R, Q)
    assert chk.ok and chk.reference == "bs_closed_form" and chk.kind is None
    assert_close(chk.sigma_ref, sig, rtol=1e-12)
    assert_close(sig, 0.901659, atol=5e-7)
    assert_close(chk.deep_put_value, O.bs(S0, K_D, T1Y, R, Q, sig, 1) - fi, atol=1e-10)
    assert_close(chk.deep_put_value, 1.4794e-6, atol=5e-11)
    assert chk.deep_put_value > SC.DEEP_LEG_ATOL and abs(chk.residual) <= 1e-12
    r = S.solve_plug(mock_terms(), p)
    o = O.oracle_solve_plug(lambda K, cp: O.bs(S0, K, T1Y, R, Q,
                                               O.skew(K, **{**SKEW, "slope": 1.0}, F=F0), cp),
                            S0, M)
    assert_close(r.cap_vs_level, o["cap_vs_level"], atol=1e-8)
    assert f"{100 * r.cap_vs_level:.4f}" == "15.3695" and r.deep_leg_ok
    fdm = S.FDMPricer(**MKT, sigma=0.6, n_space=301, n_time=200)
    c = S.deep_leg_check(fdm, K_D)
    resid = O.fdm(S0, K_D, T1Y, R, Q, 0.6, 1, n_space=301, n_time=200) - O.bs(S0, K_D, T1Y, R, Q,
                                                                              0.6, 1)
    assert not c.ok and c.kind == "vs_reference" and c.reference == "bs_closed_form"
    assert_close(c.residual, resid, atol=1e-6)
    assert_close(c.residual, -1.338641e-2, atol=1e-6)
    assert abs(c.residual) > SC.DEEP_LEG_RTOL_GRID * S0
    with pytest.raises(SC.DeepLegError) as ei:
        S.solve_plug(mock_terms(), fdm)
    assert ei.value.kind == "vs_reference"


def test_deep_leg_guard_model_engines_refuse_before_any_cap():
    """S5 / DO-26 negligibility assumption for Merton / Heston: a positive residual (true model put
    value; Heston kappa 1, theta .04, xi 1, rho -.9, v0 .04: +1.4712e-5 by the Lewis oracle) is
    refused with kind "negligibility" before any existence check; the legacy GL-160 rule gives
    -8.0345 (kind "arbitrage"); on_deep_leg="flag" records and continues."""
    fi = O.forward_intrinsic(S0, K_D, T1Y, R, Q)
    alt = S.HestonPricer(**MKT, **HESTON_ALT, name="heston_alt")
    true_put = O.heston_lewis(S0, K_D, T1Y, R, Q, *HESTON_ALT.values(), cp=1) - fi
    assert_close(true_put, 1.4712e-5, atol=5e-10)
    for m in (M, 1.01):                                      # 1.01 would be existence case "a"
        with pytest.raises(SC.DeepLegError) as ei:
            S.solve_plug(mock_terms(multiplier=m), alt)
        e = ei.value
        assert isinstance(e, ValueError) and e.kind == "negligibility"
        assert e.check["reference"] == "forward_intrinsic"
        assert_close(e.check["residual"], true_put, atol=1e-10)
    flagged = S.solve_plug(mock_terms(), alt, on_deep_leg="flag")
    assert flagged.deep_leg_ok is False and flagged.diagnostics["deep_leg"]["ok"] is False
    assert abs(flagged.package_value - M * S0) <= SC.BUDGET_RTOL * S0
    legacy = _LegacyHeston(**MKT, **HESTON, name="heston_gl160")
    with pytest.raises(SC.DeepLegError) as ei:
        S.solve_plug(mock_terms(), legacy)
    assert ei.value.kind == "arbitrage"
    assert_close(ei.value.check["residual"], -8.0345, atol=1e-4)


def test_deep_leg_iv_is_suppressed_in_the_blotter(t1):
    """S7: the deep leg's iv is None under every engine, iv_code "deep_leg_suppressed"; the raw
    engine code is kept (BS: "at_lower_bound")."""
    for name, (r, _) in t1.items():
        deep = r.blotter[0]
        assert deep.role == "deep" and deep.iv is None, name
        assert deep.iv_code == SC.IV_CODE_DEEP_SUPPRESSED == "deep_leg_suppressed", name
        if name in ("bs_flat", "bs_skew"):
            assert deep.iv_engine_code == "at_lower_bound", name
    skew, _ = t1["bs_skew"]
    put_a = skew.blotter[1]
    assert put_a.iv_code == "ok"
    assert_close(put_a.iv, O.skew(S0, **SKEW, F=F0), atol=1e-10)
    assert_close(put_a.iv, 0.1626576, atol=5e-8)


# ============================================================================ 10. existence, S6
def test_existence_diagnoses_and_marks_safety_by_attribute():
    """DO-06 (typed, never by message): m 1.01 case "a" (threshold 1.00873426), m 0.01 case "b",
    m 0.93 case "c" (c* 58.6869 > C(1.01 S0) 54.7662251); slope -3 marks refused by the S6 grid
    with max increase +1.0355e-2."""
    p = t1_pricers()["bs_skew"]
    for m, case in ((1.01, "a"), (0.01, "b"), (0.93, "c")):
        with pytest.raises(SC.PlugExistenceError) as ei:
            S.solve_plug(mock_terms(multiplier=m), p)
        assert isinstance(ei.value, ValueError) and ei.value.case == case, (m, ei.value.case)
    fn = _oracle_fn("bs_skew")
    fixed = fn(K_D, 1) + fn(S0, -1) - fn(0.9 * S0, -1)
    assert_close(fixed / S0, 1.00873426, atol=5e-9)                  # case "a" threshold m
    assert_close([fixed - 0.93 * S0, fn(1.01 * S0, 1)], [58.6869, 54.7662251], atol=5e-5)
    bad = S.BSMarksPricer(**MKT, marks=skew_marks(slope=-3.0))
    with pytest.raises(SC.MarksArbitrageError) as ei:
        S.solve_plug(mock_terms(), bad)
    assert_close(ei.value.max_increase, 1.0355e-2, rtol=1e-3)
    assert 1.01 * S0 <= ei.value.at_K <= 3.0 * S0


def test_clock_mismatch_raises():
    """S3: Ticket A by dates (364/365) with a pricer at T = 1.0 raises ClockError."""
    terms = mock_terms(term_years=None)
    assert_close(terms.term()[0], 364 / 365, rtol=1e-12)
    with pytest.raises(SC.ClockError):
        S.solve_plug(terms, t1_pricers()["bs_skew"])


# ============================================================================ 11. clock and T3
def test_point_in_time_clock_and_t3_grid():
    """S3 / §2.3 / DO-25: the t_elapsed path equals the valuation path cell by cell; the base is the
    options NAV at tau = 307/365 (15,275,066.13 USD, not the 15,183,278.87 a trade-stamped book
    would give); the T3 cells match the oracle grid (rtol 1e-10) and every row has
    P&L(dv -3) > P&L(0) > P&L(+3)."""
    tb = ticket_b()
    f5 = S.BSMarksPricer(spot=S0, r=R, q=Q, T=F5_T, marks=S.LogMoneynessSkew(**F5_SKEW,
                                                                             forward=F5_FWD))
    g1 = S.structure_scenario_grid(tb, f5, valuation=F5_VAL)
    g2 = S.structure_scenario_grid(tb, f5, t_elapsed=F5_T_ELAPSED)
    assert_close(g2.options_pnl_usd, g1.options_pnl_usd, rtol=1e-14, atol=1e-6)
    sig = [O.skew(K, **F5_SKEW, F=F5_FWD) for K in TB_STRIKES]
    o = O.t3_grid(TB_STRIKES, TB_RIGHTS, TB_SIDES, contracts=TB_CONTRACTS, spot=S0, T=F5_T, r=R,
                  q=Q, sigmas=sig, spot_shocks=SC.T3_SPOT_SHOCKS, vol_shocks=SC.T3_VOL_SHOCKS)
    assert_close(g1.base_options_value_usd, o["base_value"], rtol=1e-12)
    assert_close(g1.base_options_value_usd, 15_275_066.13, atol=5e-3)
    stamped = O.t3_grid(TB_STRIKES, TB_RIGHTS, TB_SIDES, contracts=TB_CONTRACTS, spot=S0,
                        T=367 / 365, r=R, q=Q, sigmas=sig, spot_shocks=(0.0,),
                        vol_shocks=(0.0,))["base_value"]
    assert abs(g1.base_options_value_usd - stamped) > 9e4             # -91,787.27 if mis-stamped
    pnl = g1.options_pnl_usd
    assert pnl.shape == (7, 3)
    assert_close(pnl, o["pnl"], rtol=1e-10, atol=1e-12 * abs(o["base_value"]))
    assert_close(pnl[0], [-926_618.38, -962_191.94, -1_015_302.64], atol=5e-3)
    assert abs(pnl[3, 1]) <= 1e-12 * sum(abs(n) * O.bs(S0, K, F5_T, R, Q, s, cp) for n, K, s, cp
                                         in zip(o["units"], TB_STRIKES, sig, TB_RIGHTS))
    assert np.all(pnl[:, 0] > pnl[:, 1]) and np.all(pnl[:, 1] > pnl[:, 2])
    assert g1.vol_move == SC.VOL_MOVE == "sticky_strike"
    assert g1.measures["nav"] == ("Q", "traded")
