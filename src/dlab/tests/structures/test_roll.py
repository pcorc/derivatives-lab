"""``dlab.structures.roll.solve_plug``: validation, clock, result assembly, the marks spy, T4
recovery, Greeks and the deep-leg ordering (contract §6).

* Validation (step 1). ``terms`` / ``pricer`` types; the bracket chain 0 < deep_ratio <
  buffer_end < buffer_start < bracket[0] < bracket[1] <= 10 (the default buffer_start = 1.00
  passes: regression for the revision-1 blocker that required 1 < buffer_start); xtol, greeks,
  order, conventions and on_deep_leg; the S3 clock (|pricer.T - T_term| <= 1e-12, ClockError
  "mismatch" naming both; pricer.T > 1e-12, else "no_time_value").
* Ticket A by dates (T 364/365; informational, S3): with mock_skew(T=364/365) the cap is 15.623342%
  (runtime oracle, 1e-8); a pricer at T = 1.0 raises ClockError.
* Result assembly (step 11): RollResult fields, the Book-path package value and blotter, labels,
  units and the diagnostics keys of contract §6.
* Marks spy (contract §5 acceptance; SPEC §3.4, §6.1 performance): a recording VolMarks shows that
  every trial strike of the short call is priced at its own sigma(K) (no cached scalar vol), and
  that K_d, K_a and K_b are each priced exactly once before brentq and never inside the objective.
  The phase markers are test-side wrappers (the pricer's ``price``, and ``roll.deep_leg_check`` /
  ``roll.price_structure`` patched), not API.
* T4 known-plug recovery (``test_known_plug_recovery_every_pricer``; plan §5.1 tier T4): plant
  K* = 1.15 L, set m* = (fixed - C(K*)) / ref from the same pricer (input construction; the golden
  is the planted K*), solve, and recover K* within 2 xtol, cap_vs_level 0.15 within 1e-8 and the
  budget m* ref within 1e-8 ref. Oracle check of the construction: BS skew m* 0.9874110424 ->
  857.187000; D6 m* 0.9934165221 -> 850.045500.
* Greeks (S8, opt-in): mock-skew package Greeks per share vs the oracle's per-leg Greeks x side at
  the returned structure (rtol 1e-9; V 737.106282, delta 0.546303, gamma -0.00173293, vega
  -147.685025 per 1.00 sigma, theta +30.122914 per year, rho -329.903080); Ticket-A dollar Greeks
  (15,997 contracts) vs the hand arithmetic on the oracle Greeks (rtol 1e-12); non-BS engines
  (Heston, CRR-801) populate greeks and dollar_greeks with their own vega_kind, never summed.
* Deep-leg ordering (S5; ERRATA DO-01, DO-26): the deep-leg check runs before the existence
  checks; the legacy GL-160 Heston (test-local negative control, legacy on both the adapter and
  the Book spec) raises DeepLegError kind "arbitrage" by default and, with on_deep_leg="flag",
  returns with deep_leg_ok False and the residual -8.0345 recorded (its cap is reported, never
  pinned); the Heston negligibility pricer raises kind "negligibility" before a case-"a" budget.

Goldens: ``dlab.tests._p4_oracle`` (runtime solves, BS Greeks, Lewis Heston) and integer-day
arithmetic; never dlab.structures. Wiring tests are named so or say so.

Sources: Phase 4 interface contract §6 (steps 1-11, diagnostics, acceptance), §5 acceptance
(marks spy), §0.3 S1, S3, S5, S6, S8, §10 (T4), Appendix A G11, G21, G32; SPEC §3.3, §3.4, §3.6,
§5.2 roll.py, §5.4, §6.1; catalog DO.C08, DO.C10; ERRATA DO-01, DO-02, DO-05, DO-06, DO-12, DO-22,
DO-26, HP-28.
"""
from __future__ import annotations

import dataclasses
import math
import pickle
import time

import numpy as np
import pytest

from dlab.exposure.pricing import PricerSpec
from dlab.greeks.units import ConventionSet
from dlab.models import heston
from dlab.structures import _schema as SC
from dlab.structures import marks as MK
from dlab.structures import pricing as PR
from dlab.structures import roll as RL
from dlab.structures.definitions import BufferCapTerms, LegRow, RollResult, SetStructure
from dlab.tests import _p4_oracle as O
from dlab.tests import _p4_structures as P4
from dlab.tests._helpers import assert_close

S0, R, Q, T = O.MOCK["spot"], O.MOCK["r"], O.MOCK["q"], O.MOCK["T"]
M = O.MOCK["multiplier"]
SK = O.MOCK["skew"]
HES = dict(O.MOCK["heston"])
HES_ALT = dict(kappa=1.0, theta=0.04, xi=1.0, rho=-0.9, v0=0.04)
MKT = dict(spot=S0, r=R, q=Q, T=T)
ENGINES = ("bs_flat", "crr801", "lr801", "fdm301", "bs_skew", "merton", "heston")


def mock_terms(**changes) -> BufferCapTerms:
    return dataclasses.replace(P4.ticket_a_mock(), **changes)


def bs_skew():
    return P4.t1_pricers()["bs_skew"]


def oracle_skew_fn(spot=S0, T_=T, F=None):
    F = O.forward(spot, R, Q, T_) if F is None else F
    return lambda K, cp: O.bs(spot, K, T_, R, Q,
                              O.skew(K, SK["atm"], SK["slope"], SK["floor"], F), cp)


# --------------------------------------------------------------------------------------------- #
# validation (step 1)
# --------------------------------------------------------------------------------------------- #
def test_default_terms_validate_regression_revision_1():
    """buffer_start = 1.00 (the default) with the default bracket solves; revision 1's
    '1 < buffer_start' rule rejected every fixture."""
    t = P4.ticket_a_mock()
    assert t.buffer_start == pytest.approx(1.0, rel=1e-15)
    r = RL.solve_plug(t, bs_skew())
    assert isinstance(r, RollResult) and math.isfinite(r.cap_vs_level)


def test_bracket_below_buffer_start_raises_naming_both():
    with pytest.raises(ValueError) as ei:
        RL.solve_plug(P4.ticket_a_mock(), bs_skew(), bracket=(1.00, 3.0))
    assert "bracket[0]" in str(ei.value) and "buffer_start" in str(ei.value)


@pytest.mark.parametrize("bracket", [(1.01, 11.0), (2.0, 1.5), (1.01,), (1.01, 3.0, 4.0),
                                     (math.nan, 3.0), (1.01, math.inf), "13", None])
def test_invalid_brackets_raise(bracket):
    with pytest.raises(ValueError, match="bracket"):
        RL.solve_plug(P4.ticket_a_mock(), bs_skew(), bracket=bracket)


def test_buffer_start_below_one_is_valid():
    """Any positive buffer_start below bracket[0] is valid (contract §6 step 1)."""
    t = mock_terms(buffer_start=0.95, buffer_end=0.85)
    r = RL.solve_plug(t, bs_skew())
    fn = oracle_skew_fn()
    o = O.oracle_solve_plug(fn, S0, M, ratios=(0.01, 0.95, 0.85))
    assert_close(r.cap_vs_level, o["cap_vs_level"], atol=1e-8)


@pytest.mark.parametrize("kw,match", [
    ({"xtol": 0.0}, "xtol"), ({"xtol": -1e-6}, "xtol"), ({"xtol": math.nan}, "xtol"),
    ({"xtol": math.inf}, "xtol"), ({"xtol": True}, "xtol"),
    ({"greeks": "yes"}, "greeks"), ({"greeks": 1}, "greeks"),
    ({"order": 4}, "order"), ({"order": 1.0}, "order"), ({"order": 2}, "order"),
    ({"conventions": "365"}, "conventions"),
    ({"on_deep_leg": "warn"}, "on_deep_leg"), ({"on_deep_leg": None}, "on_deep_leg"),
])
def test_invalid_options_raise(kw, match):
    with pytest.raises(ValueError, match=match):
        RL.solve_plug(P4.ticket_a_mock(), bs_skew(), **kw)


def test_invalid_terms_and_pricer_types_raise():
    with pytest.raises(ValueError, match="terms"):
        RL.solve_plug(P4.ticket_b(), bs_skew())                    # a SetStructure, not terms
    with pytest.raises(ValueError, match="pricer"):
        RL.solve_plug(P4.ticket_a_mock(), object())
    with pytest.raises(ValueError, match="pricer"):
        RL.solve_plug(P4.ticket_a_mock(), MK.FlatVol(0.16))         # marks, not a pricer


# --------------------------------------------------------------------------------------------- #
# the S3 clock
# --------------------------------------------------------------------------------------------- #
def test_ticket_a_by_dates_with_pricer_at_T1_raises_clock_mismatch():
    t = P4.ticket_a_dates()
    T_term, clock = t.term()
    assert clock == "dates"
    assert_close(T_term, 364 / 365, rtol=1e-12)                     # integer-day arithmetic
    with pytest.raises(SC.ClockError) as ei:
        RL.solve_plug(t, bs_skew())                                  # pricer T = 1.0
    e = ei.value
    assert e.kind == "mismatch" and e.clock == "dates"
    assert_close(e.values["pricer_T"], 1.0, rtol=1e-15)
    assert_close(e.values["T_term"], 364 / 365, rtol=1e-12)
    assert isinstance(e, ValueError)


def test_ticket_a_by_dates_informational_cap():
    """S3 informational: pricer T = 364/365 and mock_skew(T=364/365) (F re-anchored) give
    15.623342% (oracle); F frozen at the T = 1 forward would give 15.624013% (documented)."""
    from dlab.structures import fixtures as FX

    T_d = 364 / 365
    p = PR.BSMarksPricer(spot=S0, r=R, q=Q, T=P4.ticket_a_dates().term()[0],
                         marks=FX.mock_skew(T=T_d), name="ticket_a_dates")
    r = RL.solve_plug(P4.ticket_a_dates(), p)
    o = O.oracle_solve_plug(oracle_skew_fn(T_=T_d), S0, M)
    assert_close(r.cap_vs_level, o["cap_vs_level"], atol=1e-8)
    assert_close(r.cap_vs_level, O.TICKET_A_DATES_CAP["reanchored"], atol=1e-8)
    assert f"{100.0 * r.cap_vs_level:.4f}" == "15.6233"            # 15.623342% (1e-8 above)
    assert r.diagnostics["T_source"] == "dates"
    frozen = O.oracle_solve_plug(oracle_skew_fn(T_=T_d, F=O.MOCK_F0), S0, M)
    assert_close(frozen["cap_vs_level"], O.TICKET_A_DATES_CAP["frozen_T1_forward"], atol=1e-10)


def test_no_time_value_raises():
    t = mock_terms(term_years=1e-13)
    p = PR.BSMarksPricer(spot=S0, r=R, q=Q, T=1e-13, marks=MK.FlatVol(0.16))
    with pytest.raises(SC.ClockError) as ei:
        RL.solve_plug(t, p)
    assert ei.value.kind == "no_time_value"
    assert "no time value" in str(ei.value)


# --------------------------------------------------------------------------------------------- #
# result assembly (step 11)
# --------------------------------------------------------------------------------------------- #
DIAG_KEYS = ("bracket_ratios", "bracket", "expanded", "iterations", "function_calls", "xtol",
             "budget_residual", "budget_residual_book", "deep_leg", "monotonicity_check",
             "probes", "pricer_name", "pricer_kind", "marks_name", "spot", "reference",
             "strike_setting_level", "T_source", "book_path_max_abs_diff")


def test_roll_result_assembly_labels_units_and_diagnostics():
    terms, pricer = P4.ticket_a_mock(), bs_skew()
    r = RL.solve_plug(terms, pricer)
    # structure = SetStructure.from_terms(terms, K_plug)
    assert isinstance(r.structure, SetStructure)
    want = SetStructure.from_terms(terms, r.plug_strike)
    assert_close(r.structure.strikes, want.strikes, rtol=1e-15)
    assert tuple(r.structure.sides) == (1, 1, -1, -1)
    assert r.terms is terms and r.pricer is pricer
    # caps on both bases from the plug (D6)
    assert_close(r.cap_vs_level, r.plug_strike / terms.level - 1.0, rtol=1e-14)
    assert_close(r.cap_vs_reference, r.plug_strike / terms.reference - 1.0, rtol=1e-14)
    assert_close(r.required_credit, r.fixed_cost - r.budget, atol=1e-12 * S0)
    # the market and labels are the pricer's (S1: the spot is never the terms' reference)
    assert (r.spot, r.r, r.q, r.T) == pytest.approx((pricer.spot, pricer.r, pricer.q, pricer.T),
                                                    rel=1e-15)
    assert (r.measure, r.model_id, r.vega_kind, r.vol_basis) == \
        ("Q", "black_scholes", "sigma", "bs_iv")
    assert (r.pricer_name, r.pricer_kind) == ("bs_skew", "model")
    assert r.deep_leg_ok is True
    # S8: Greeks are opt-in
    assert r.greeks is None and r.dollar_greeks is None and r.exposure is None
    # blotter (Book path): four rows in role order; package value = fsum(side x value)
    assert len(r.blotter) == 4 and all(isinstance(x, LegRow) for x in r.blotter)
    assert tuple(x.role for x in r.blotter) == SC.LEG_ROLES
    assert r.blotter[0].iv is None and r.blotter[0].iv_code == SC.IV_CODE_DEEP_SUPPRESSED
    assert r.blotter[0].iv_engine_code == "at_lower_bound"
    assert_close(r.package_value, math.fsum(x.side * x.price for x in r.blotter), atol=1e-12)
    for row in r.blotter[1:]:
        assert_close(row.iv, row.vol_input, atol=1e-10)              # IV round-trips sigma(K)
    assert_close(r.blotter[3].strike, r.plug_strike, rtol=1e-15)
    assert_close(r.blotter[3].value_usd,
                 -r.blotter[3].price * terms.contracts * SC.CONTRACT_MULTIPLIER, rtol=1e-15)
    # diagnostics (contract §6 keys)
    d = r.diagnostics
    for k in DIAG_KEYS:
        assert k in d, k
    assert_close(d["bracket_ratios"], SC.DEFAULT_BRACKET, rtol=1e-15)
    assert_close(d["bracket"], (1.01 * S0, 3.0 * S0), rtol=1e-15)
    assert d["expanded"] is False
    assert isinstance(d["iterations"], int) and isinstance(d["function_calls"], int)
    assert 3 <= d["function_calls"] <= 60 and d["iterations"] >= 1
    assert d["xtol"] == pytest.approx(SC.DEFAULT_XTOL, rel=1e-15)
    assert d["marks_name"] == "log_moneyness_skew"
    assert d["pricer_name"] == "bs_skew" and d["pricer_kind"] == "model"
    assert d["T_source"] == "term_years"
    assert type(d["deep_leg"]) is dict and d["deep_leg"]["ok"] is True
    assert d["deep_leg"]["reference"] == "bs_closed_form"
    assert_close(d["deep_leg"]["forward_intrinsic"], O.MOCK_FORWARD_INTRINSIC, rtol=1e-15)
    mc = d["monotonicity_check"]
    assert mc["method"] == "grid-400" and len(mc["ranges"]) == 1
    assert set(d["probes"]) >= {"K", "C", "g"}
    assert_close(d["probes"]["K"], (1.01 * S0, 0.5 * (1.01 + 3.0) * S0, 3.0 * S0), rtol=1e-15)
    pickle.loads(pickle.dumps(dict(d["deep_leg"])))                  # plain, picklable
    # units: an entry for every numeric field; vega names the engine's vega_kind
    for f in dataclasses.fields(r):
        v = getattr(r, f.name)
        if isinstance(v, float):
            assert isinstance(r.units.get(f.name), str) and r.units[f.name], f.name
    assert "vega_kind 'sigma'" in r.units["vega"]
    # read-only
    with pytest.raises(TypeError):
        r.diagnostics["x"] = 1                                       # type: ignore[index]
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.plug_strike = 0.0                                          # type: ignore[misc]


def test_wiring_flat_pricer_uses_probes_only():
    r = RL.solve_plug(P4.ticket_a_mock(), P4.t1_pricers()["bs_flat"])
    mc = r.diagnostics["monotonicity_check"]
    assert mc["method"] == "probes-3" and mc["points"] == 3
    assert r.diagnostics["marks_name"] == "flat"
    lat = RL.solve_plug(P4.ticket_a_mock(), P4.t1_pricers()["crr801"])
    assert lat.diagnostics["monotonicity_check"]["method"] == "probes-3"
    assert lat.diagnostics["marks_name"] is None


# --------------------------------------------------------------------------------------------- #
# marks spy (contract §5 acceptance)
# --------------------------------------------------------------------------------------------- #
class SpyMarks:
    """TEST-LOCAL recording VolMarks: logs (phase, K) for every strike it is asked for."""

    def __init__(self, base, state):
        self.base = base
        self.state = state
        self.name = "spy"

    def __call__(self, K):
        for k in np.atleast_1d(np.asarray(K, dtype=float)).ravel().tolist():
            self.state["log"].append((self.state["phase"], k))
        return self.base(K)

    def shifted(self, dv):
        return self.base.shifted(dv)


@dataclasses.dataclass(frozen=True, kw_only=True)
class PhasedPricer(PR.BSMarksPricer):
    """TEST-LOCAL: tags each price call of the solve phase ("fixed" for the three fixed roles,
    "trial" for scalar role-"cap" calls, "grid" for the S6 array call)."""

    def price(self, K, right, *, role=None):
        st = self.marks.state
        if st["phase"] != "solve":
            return super().price(K, right, role=role)
        if role in ("deep", "buffer_start", "buffer_end"):
            sub = "fixed"
        elif np.ndim(K) == 0:
            sub = "trial"
            st["trials"].append(float(K))
        else:
            sub = "grid"
        st["phase"] = sub
        try:
            return super().price(K, right, role=role)
        finally:
            st["phase"] = "solve"


def test_marks_spy_trial_strikes_queried_and_fixed_legs_priced_once(monkeypatch):
    state = {"phase": "idle", "log": [], "trials": []}
    marks = SpyMarks(MK.LogMoneynessSkew(atm=0.16, slope=0.55, floor=0.09, forward=O.MOCK_F0),
                     state)
    p = PhasedPricer(**MKT, marks=marks, name="spy")
    assert p.has_marks is True

    def phased(fn, name):
        def wrapper(*a, **kw):
            prev = state["phase"]
            state["phase"] = name
            try:
                return fn(*a, **kw)
            finally:
                state["phase"] = prev
        return wrapper

    monkeypatch.setattr(RL, "deep_leg_check", phased(RL.deep_leg_check, "deep_check"))
    monkeypatch.setattr(RL, "price_structure", phased(RL.price_structure, "book"))
    state["phase"] = "solve"
    r = RL.solve_plug(P4.ticket_a_mock(), p)
    state["phase"] = "idle"
    log = state["log"]
    K_d, K_a, K_b = 0.01 * S0, 1.00 * S0, 0.90 * S0
    # (1) every trial strike of the short call is in the marks log, at its own phase
    trial_log = sorted(k for ph, k in log if ph == "trial")
    assert trial_log == sorted(state["trials"])
    assert len(state["trials"]) >= r.diagnostics["function_calls"]
    assert any(k == pytest.approx(r.plug_strike, abs=1e-6) for k in state["trials"])
    # (2) K_d, K_a, K_b exactly once each, before brentq starts, never inside the objective
    fixed = [k for ph, k in log if ph == "fixed"]
    assert len(fixed) == 3
    assert_close(fixed, (K_d, K_a, K_b), rtol=1e-15)
    first_trial = next(i for i, (ph, _) in enumerate(log) if ph == "trial")
    last_fixed = max(i for i, (ph, _) in enumerate(log) if ph == "fixed")
    assert last_fixed < first_trial
    for kf in (K_d, K_a, K_b):
        assert not any(abs(k - kf) <= 1e-9 for k in trial_log)
    # (3) the S6 grid and the Book path are separate phases (excluded from the counts)
    assert sum(1 for ph, _ in log if ph == "grid") == SC.MONOTONICITY_POINTS
    assert sum(1 for ph, _ in log if ph == "book") >= 4
    assert sum(1 for ph, _ in log if ph == "deep_check") >= 1
    assert all(ph in ("fixed", "trial", "grid", "book", "deep_check") for ph, _ in log)
    # the S5 re-query (deep_leg_check's own price and leg_sigma) touches K_d only, and its price
    # is the C_d used in `fixed` (review R3-06; roll refuses a mismatch)
    assert_close([k for ph, k in log if ph == "deep_check"], K_d, rtol=1e-15)
    assert_close(r.diagnostics["deep_leg"]["price"], r.diagnostics["fixed_legs"]["prices"][0],
                 rtol=1e-15)
    o = O.oracle_solve_plug(oracle_skew_fn(), S0, M)
    assert_close(r.cap_vs_level, o["cap_vs_level"], atol=1e-8)


# --------------------------------------------------------------------------------------------- #
# T4: known-plug recovery
# --------------------------------------------------------------------------------------------- #
def _setup(name):
    if name == "ticket_b_d6":
        return P4.ticket_b_terms(), P4.ticket_b_d6_pricer(739.17)
    return P4.ticket_a_mock(), P4.t1_pricers()[name]


def _m_star(terms, price):
    """m* = (fixed - C(1.15 L)) / ref with ``price(K, right, role)``."""
    kd, ka, kb = (leg.strike for leg in terms.fixed_legs())
    fixed = price(kd, "call", "deep") + price(ka, "put", "buffer_start") - \
        price(kb, "put", "buffer_end")
    return (fixed - price(1.15 * terms.level, "call", "cap")) / terms.reference


@pytest.mark.parametrize("name", [*ENGINES, "ticket_b_d6"])
def test_known_plug_recovery_every_pricer(name):
    terms0, pricer = _setup(name)
    K_star = 1.15 * terms0.level
    m_star = _m_star(terms0, lambda K, right, role: pricer.price(K, right, role=role))
    terms = dataclasses.replace(terms0, multiplier=m_star)
    r = RL.solve_plug(terms, pricer)
    assert abs(r.plug_strike - K_star) <= 2.0 * SC.DEFAULT_XTOL, (name, r.plug_strike - K_star)
    assert abs(r.cap_vs_level - 0.15) <= 1e-8
    assert abs(r.package_value - m_star * terms0.reference) <= 1e-8 * terms0.reference
    print(f"\nT4 {name}: m* {m_star:.10f}, |K - K*| {abs(r.plug_strike - K_star):.2e}")


@pytest.mark.parametrize("name", ["bs_skew", "ticket_b_d6"])
def test_known_plug_recovery_construction_vs_oracle(name):
    """The T4 construction checked with oracle prices: m* 0.9874110424 (BS skew) and 0.9934165221
    (D6 at 739.17); the oracle solve with m* recovers 857.187000 / 850.045500."""
    terms0, pricer = _setup(name)
    if name == "bs_skew":
        fn = oracle_skew_fn()
    else:
        T_b = 367 / 365
        fn = oracle_skew_fn(spot=739.17, T_=T_b)
    m_or = _m_star(terms0, lambda K, right, role: fn(K, 1 if right == "call" else -1))
    m_dl = _m_star(terms0, lambda K, right, role: pricer.price(K, right, role=role))
    key = "bs_skew" if name == "bs_skew" else "ticket_b_d6_739.17"
    assert_close(m_or, O.T4_M_STAR[key], rtol=1e-12)
    assert_close(m_dl, m_or, rtol=1e-12)
    assert f"{m_or:.10f}" == {"bs_skew": "0.9874110424", "ticket_b_d6": "0.9934165221"}[name]
    o = O.oracle_solve_plug(fn, terms0.reference, m_or, level=terms0.level)
    assert_close(o["plug"], 1.15 * terms0.level, atol=1e-8)
    assert f"{o['plug']:.6f}" == {"bs_skew": "857.187000", "ticket_b_d6": "850.045500"}[name]


# --------------------------------------------------------------------------------------------- #
# Greeks (S8; opt-in)
# --------------------------------------------------------------------------------------------- #
def _oracle_package_greeks(structure):
    K = structure.strikes.tolist()
    sig = [O.skew(k, SK["atm"], SK["slope"], SK["floor"], O.MOCK_F0) for k in K]
    return O.package_greeks(S0, K, structure.rights.tolist(), structure.sides.tolist(), T, R, Q,
                            sig)


def test_inception_package_greeks_mock_skew():
    r = RL.solve_plug(P4.ticket_a_mock(), bs_skew(), greeks=True)
    og = _oracle_package_greeks(r.structure)
    g = r.greeks
    assert g.vega_kind == "sigma"
    for f in ("delta", "gamma", "vega", "theta", "rho", "epsilon"):
        assert_close(getattr(g, f), og[f], rtol=1e-9, label=f)
    assert_close(g.extras["rho_b"], og["rho_b"], rtol=1e-9)
    assert_close(r.package_value, og["price"], rtol=1e-12)
    # the printed inception values (G11; oracle constants at the oracle plug, 1e-6 relative)
    for f in ("price", "delta", "gamma", "vega", "theta", "rho"):
        assert_close(og[f], O.INCEPTION_GREEKS["bs_skew"][f], rtol=1e-6, label=f)
    # printed digits robust to the xtol 1e-6 plug error (vega / theta / rho move by up to
    # ~3.5e-7 per 1e-6 of plug, so their 6-dp strings are documentation only)
    assert f"{g.delta:.6f}" == "0.546303" and f"{g.gamma:.8f}" == "-0.00173293"
    assert f"{g.vega:.4f}" == "-147.6850" and f"{g.theta:.4f}" == "30.1229"
    assert f"{g.rho:.4f}" == "-329.9031" and f"{r.package_value:.6f}" == "737.106282"


def test_inception_dollar_greeks_ticket_a_contracts():
    """Ticket A: 15,997 contracts (N = 1,599,700) at S 745.38; dollar Greeks from
    exposure.aggregate only (ERRATA DO-22 keys) vs the hand arithmetic on the oracle Greeks."""
    terms = P4.ticket_a_mock()
    N = terms.contracts * O.CONTRACT_MULTIPLIER
    assert N == pytest.approx(1_599_700.0, rel=1e-15)
    r = RL.solve_plug(terms, bs_skew(), greeks=True)
    og = _oracle_package_greeks(r.structure)
    dg = r.dollar_greeks
    assert set(dg) <= set(SC.DOLLAR_KEYS)
    assert_close(dg["delta_dollars"], og["delta"] * S0 * N, rtol=1e-12)
    assert_close(dg["gamma_pnl_1pct"], 0.5 * og["gamma"] * (0.01 * S0) ** 2 * N, rtol=1e-12)
    assert_close(dg["vega"], og["vega"] * 0.01 * N, rtol=1e-12)
    assert_close(dg["theta"], og["theta"] / 365.0 * N, rtol=1e-12)
    # the contract's printed numbers (computed at the oracle plug; rtol 1e-7 covers the xtol 1e-6
    # plug error, the binding check is the rtol 1e-12 hand arithmetic above)
    assert_close(dg["delta_dollars"], 651_402_961.54, rtol=1e-7)
    assert_close(dg["gamma_pnl_1pct"], -77_009.807, rtol=1e-7)
    assert_close(dg["vega"], -2_362_517.34, rtol=1e-7)
    assert_close(dg["theta"], 132_020.89, rtol=1e-7)
    assert not any(k.startswith("gamma_usd") for k in dg)
    assert_close(r.exposure.table("structure").raw_net["delta"], N * r.greeks.delta, rtol=1e-12)
    rc = RL.solve_plug(terms, bs_skew(), greeks=True, conventions=ConventionSet(gamma="cash_1pct"))
    ogc = _oracle_package_greeks(rc.structure)
    assert_close(rc.dollar_greeks["cash_gamma_1pct"], ogc["gamma"] * S0 ** 2 * 0.01 * N,
                 rtol=1e-12)
    assert_close(rc.dollar_greeks["cash_gamma_1pct"], -15_401_961.35, rtol=1e-7)
    assert "gamma_pnl_1pct" not in rc.dollar_greeks
    assert "dollar_greeks.vega" in r.units and "vol point" in r.units["dollar_greeks.vega"]


@pytest.mark.parametrize("name", ["heston", "crr801"])
def test_greeks_on_non_bs_engines(name):
    """Heston and CRR-801 solve with greeks=True; greeks / dollar_greeks are populated with
    missing keys listed; vega units name the engine's vega_kind (Heston sqrt(v0), HP-28; CRR
    sigma). Values are not compared across engines and never summed (S8)."""
    p = P4.t1_pricers()[name]
    r = RL.solve_plug(P4.ticket_a_mock(), p, greeks=True)
    assert r.greeks is not None and r.dollar_greeks is not None and r.exposure is not None
    assert r.greeks.vega_kind == p.vega_kind == r.vega_kind
    assert math.isfinite(r.greeks.delta) and 0.3 < r.greeks.delta < 0.8
    assert set(r.dollar_greeks) <= set(SC.DOLLAR_KEYS) and "delta_dollars" in r.dollar_greeks
    missing = r.diagnostics["missing_dollar_keys"]
    assert isinstance(missing, tuple)
    for k, v in r.dollar_greeks.items():
        assert (k in missing) == math.isnan(v), k
    if name == "heston":
        assert r.vega_kind == "sqrt_v0"
        assert "sqrt_v0" in r.units["vega"] and "sqrt(v0)" in r.units["vega"]
        assert "sqrt_v0" in r.units["dollar_greeks.vega"]
    else:
        assert r.vega_kind == "sigma" and "vega_kind 'sigma'" in r.units["vega"]
    print(f"\n{name} greeks: delta {r.greeks.delta:.6f}, vega {r.greeks.vega:.4f} "
          f"({r.vega_kind}); missing dollar keys {missing}")


# --------------------------------------------------------------------------------------------- #
# deep-leg ordering (S5)
# --------------------------------------------------------------------------------------------- #
@dataclasses.dataclass(frozen=True, kw_only=True)
class LegacyHestonPricer(PR.HestonPricer):
    """NEGATIVE CONTROL (test-local; never in dlab/structures): the legacy fixed 160-node
    Gauss-Legendre rule on (0, 200] (ERRATA DO-01), on BOTH paths: the adapter's price and the
    PricerSpec the Book path prices with, so the solve's Book-path post-check is consistent."""

    def price(self, K, right, *, role=None):
        Ka = np.asarray(K, dtype=float)
        res = heston.price(self.spot, np.atleast_1d(Ka), self.T, self.r, q=self.q, right=right,
                           kappa=self.kappa, theta=self.theta, xi=self.xi, rho=self.rho,
                           v0=self.v0, u_max=200.0, n_nodes=160)
        out = np.asarray(res.price, dtype=float).reshape(Ka.shape)
        return float(out) if Ka.ndim == 0 else out

    def pricer_spec(self):
        return PricerSpec("heston", {"kappa": self.kappa, "theta": self.theta, "xi": self.xi,
                                     "rho": self.rho, "v0": self.v0, "u_max": 200.0,
                                     "n_nodes": 160})


def test_deep_leg_legacy_heston_raises_arbitrage_before_any_cap():
    p = LegacyHestonPricer(**MKT, **HES, name="heston_gl160")
    with pytest.raises(SC.DeepLegError) as ei:
        RL.solve_plug(P4.ticket_a_mock(), p)
    e = ei.value
    assert e.kind == "arbitrage" and e.pricer == "heston_gl160"
    assert_close(e.check["residual"], -8.0345, atol=1e-4)
    gl = O.heston_gp(S0, 0.01 * S0, T, R, Q, **HES, cp=1, quad="gl", n_nodes=160, u_max=200.0)
    assert_close(e.check["price"], gl, atol=1e-8)
    assert e.check["reference"] == "forward_intrinsic"
    # ordering: even a case-"a" budget raises the deep-leg error first
    with pytest.raises(SC.DeepLegError):
        RL.solve_plug(mock_terms(multiplier=1.01), p)


def test_deep_leg_flag_records_and_continues():
    p = LegacyHestonPricer(**MKT, **HES, name="heston_gl160")
    r = RL.solve_plug(P4.ticket_a_mock(), p, on_deep_leg="flag")
    assert r.deep_leg_ok is False
    d = r.diagnostics["deep_leg"]
    assert d["ok"] is False and d["kind"] == "arbitrage"
    assert_close(d["residual"], -8.0345, atol=1e-4)
    assert r.diagnostics["on_deep_leg"] == "flag"
    # the flagged cap is reported (finite) but never pinned (G6)
    assert math.isfinite(r.cap_vs_level)
    assert abs(r.package_value - r.budget) <= SC.BUDGET_RTOL * S0
    print(f"\nflagged legacy-Heston cap {100.0 * r.cap_vs_level:.4f}% (reported, never pinned)")
    # a passing pricer under "flag" reports deep_leg_ok True
    ok = RL.solve_plug(P4.ticket_a_mock(), bs_skew(), on_deep_leg="flag")
    assert ok.deep_leg_ok is True


def test_deep_leg_negligibility_raises_before_existence():
    """Heston kappa 1, theta .04, xi 1, rho -.9, v0 .04: the true deep put 1.4712e-5 exceeds the
    negligibility tolerance (kind "negligibility"); with m = 1.01 (case "a") the deep-leg error
    still comes first."""
    p = PR.HestonPricer(**MKT, **HES_ALT, name="heston_alt")
    for t in (P4.ticket_a_mock(), mock_terms(multiplier=1.01)):
        with pytest.raises(SC.DeepLegError) as ei:
            RL.solve_plug(t, p)
        assert ei.value.kind == "negligibility"
        want = O.heston_lewis(S0, 0.01 * S0, T, R, Q, **HES_ALT) - \
            O.forward_intrinsic(S0, 0.01 * S0, T, R, Q)
        assert_close(ei.value.check["residual"], want, atol=1e-10)


def test_deep_leg_fdm_outside_validated_domain_refused():
    p = PR.FDMPricer(**MKT, sigma=0.6, n_space=301, n_time=200, name="fdm_sigma_60")
    with pytest.raises(SC.DeepLegError) as ei:
        RL.solve_plug(P4.ticket_a_mock(), p)
    assert ei.value.kind == "vs_reference"
    assert_close(ei.value.check["residual"], O.DEEP_PUT["fdm301_sigma_0.6"], atol=1e-6)


# --------------------------------------------------------------------------------------------- #
# performance (reported, not asserted; contract §6, G28)
# --------------------------------------------------------------------------------------------- #
def test_report_solve_timings():
    terms = P4.ticket_a_mock()
    pricers = P4.t1_pricers()
    lines = []
    for name, p in pricers.items():
        best = math.inf
        for _ in range(2):
            t0 = time.perf_counter()
            r = RL.solve_plug(terms, p)
            best = min(best, time.perf_counter() - t0)
        t0 = time.perf_counter()
        RL.solve_plug(terms, p, greeks=True)
        tg = time.perf_counter() - t0
        lines.append(f"{name:8s} {best * 1e3:7.1f} ms ({tg * 1e3:7.1f} ms with Greeks), "
                     f"brentq calls {r.diagnostics['function_calls']}")
    print("\nsolve_plug timings (contract: BS skew 2.5-7 ms; CRR 64-71 (160); FDM 73-86 (185); "
          "Merton 5.6; Heston 28.5-40 (115)):\n" + "\n".join(lines))
