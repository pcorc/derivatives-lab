"""``dlab.structures.roll.solve_plug`` edge cases (SPEC §6.1 "r ~ 0 and very small T"; contract
§6 acceptance "Edge cases", G31).

Setup: the Ticket-A mock terms with ``term_years = T`` (m .9889, ref = L = spot = 745.38) and marks
``LogMoneynessSkew.at_forward(atm .16, slope .55, floor .09, spot 745.38, r, q, T)`` (F re-anchored
at the case's r, q, T). Values vs the runtime oracle (1e-8 in cap; derived):

| case | result |
|---|---|
| r = 0, q = 0, T 1 | plug 788.464159, cap 5.780160%; budget identity <= 1e-8 ref |
| r = 0, q = .0118, T 1 | plug 798.615945, cap 7.142121% |
| r = q = .03, T 1 | plug 887.732589, cap 19.097989% |
| T = 7/365 | PlugExistenceError case "c" (c* 7.031180 > C(1.01 S0) 3.662123); no bracket error |
| T = 91/365 | cap 2.700586% |

NaN handling (contract §6 steps 2, 6, 8; "solve_plug never returns a root it could not verify"):
a test-local wrapper of ``BSMarksPricer(FlatVol(0.16))`` (has_marks False) that returns NaN for
role-"cap" strikes in (860, 870) (the flat plug is 866.267, outside the three probes at K_lo,
(K_lo + K_hi)/2 and K_hi) makes g raise "pricer returned NaN at K=..." inside brentq; a NaN at K_a
raises at step 2 naming the role; a NaN met by the S6 grid or by a probe raises the same error.

Refusal paths (review R3-02, R3-06; each test kills the mutant that removes its guard):
* step 10: a flat pricer whose cap call jumps down by 1 at 866 (C stays decreasing) makes brentq
  bracket a non-root; the adapter post-check raises "budget identity failed";
* step 11: a CRR-801 adapter whose Book spec says 51 steps raises "Book-path budget identity
  failed" (|package - budget| 0.278);
* step 6 for engines without marks: a bump in C(K) at the mid probe or at K_hi raises
  MarksArbitrageError with ``.grid`` (K_lo, K_hi), ``.at_K`` the probe and ``.max_increase`` the
  oracle BS plus bump;
* step 9: a brentq result with converged False raises (brentq wrapped);
* step 3: a deep leg that prices differently on the S5 re-query is refused (the checked price
  must be the C_d used in ``fixed``), and for every T1 engine the two agree (wiring).
Test-local pricers live here, never in dlab/structures.

Sources: Phase 4 interface contract §6 (steps 2, 6, 8, 10; acceptance "Edge cases"), Appendix A
G31; SPEC §6.1 (edge cases), §8 Phase 2 (edge-case coverage); ERRATA DO-06, DO-23.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from dlab.exposure.pricing import PricerSpec
from dlab.structures import _schema as SC
from dlab.structures import marks as MK
from dlab.structures import pricing as PR
from dlab.structures import roll as RL
from dlab.tests import _p4_oracle as O
from dlab.tests import _p4_structures as P4
from dlab.tests._helpers import assert_close

S0 = O.MOCK["spot"]
M = O.MOCK["multiplier"]
SK = O.MOCK["skew"]
R0, Q0 = O.MOCK["r"], O.MOCK["q"]


def case(r: float, q: float, T: float):
    terms = dataclasses.replace(P4.ticket_a_mock(), term_years=T)
    marks = MK.LogMoneynessSkew.at_forward(atm=SK["atm"], slope=SK["slope"], floor=SK["floor"],
                                           spot=S0, r=r, q=q, T=T)
    pricer = PR.BSMarksPricer(spot=S0, r=r, q=q, T=T, marks=marks, name="edge")
    F = O.forward(S0, r, q, T)

    def fn(K, cp):
        return O.bs(S0, K, T, r, q, O.skew(K, SK["atm"], SK["slope"], SK["floor"], F), cp)
    return terms, pricer, fn


@pytest.mark.parametrize("label,r,q,T,plug,cap", [
    ("r0_q0_T1", 0.0, 0.0, 1.0, "788.4642", "5.7802"),          # 788.464159, 5.780160%
    ("r0_q0118_T1", 0.0, 0.0118, 1.0, "798.6159", "7.1421"),    # 798.615945, 7.142121%
    ("r03_q03_T1", 0.03, 0.03, 1.0, "887.7326", "19.0980"),     # 887.732589, 19.097989%
    ("T91d", R0, Q0, 91 / 365, None, "2.7006"),                 # 2.700586%
])
def test_edge_case_solves(label, r, q, T, plug, cap):
    """The 6-dp contract values are documentation (7.142121% lies 7e-11 in cap from a 6-dp
    rounding boundary, inside the xtol 1e-6 solve error): the binding checks are 1e-8 in cap and
    1e-5 in plug vs the runtime oracle, plus 4-dp strings (S15)."""
    terms, pricer, fn = case(r, q, T)
    res = RL.solve_plug(terms, pricer)
    o = O.oracle_solve_plug(fn, S0, M)
    assert_close(res.cap_vs_level, o["cap_vs_level"], atol=1e-8, label=label)
    assert_close(res.plug_strike, o["plug"], atol=1e-5, label=label)
    assert_close(res.cap_vs_level, O.EDGE_CASES[label]["cap"], atol=1e-8, label=label)
    assert abs(res.package_value - M * S0) <= SC.BUDGET_RTOL * S0
    assert abs(res.diagnostics["budget_residual"]) <= SC.BUDGET_RTOL * S0
    assert f"{100.0 * res.cap_vs_level:.4f}" == cap
    if plug is not None:
        assert f"{res.plug_strike:.4f}" == plug
        assert_close(res.plug_strike, O.EDGE_CASES[label]["plug"], atol=1e-5)
    assert res.deep_leg_ok is True


def test_edge_case_one_week_is_case_c_not_a_bracket_error():
    """T = 7/365: the required credit 7.031180 exceeds C(1.01 S0) = 3.662123 (oracle), so the plug
    lies below the lower bracket: PlugExistenceError case "c", never a brentq sign error or NaN."""
    terms, pricer, fn = case(R0, Q0, 7 / 365)
    with pytest.raises(SC.PlugExistenceError) as ei:
        RL.solve_plug(terms, pricer)
    e = ei.value
    assert e.case == "c"
    fixed = fn(0.01 * S0, 1) + fn(S0, -1) - fn(0.9 * S0, -1)
    assert_close(e.c_star, fixed - M * S0, atol=1e-9)
    assert_close(e.c_star, O.EDGE_CASES["T7d"]["c_star"], atol=1e-9)
    assert_close(e.threshold, fn(1.01 * S0, 1), atol=1e-9)
    assert_close(e.threshold, O.EDGE_CASES["T7d"]["C_lower_bracket"], atol=1e-9)
    assert f"{e.c_star:.6f}" == "7.031180" and f"{e.threshold:.6f}" == "3.662123"
    assert math.isfinite(e.c_star) and math.isfinite(e.threshold)


# --------------------------------------------------------------------------------------------- #
# NaN inside the solve (test-local pricers)
# --------------------------------------------------------------------------------------------- #
@dataclasses.dataclass(frozen=True, kw_only=True)
class NaNWindowPricer(PR.BSMarksPricer):
    """TEST-LOCAL: a BS-marks pricer that returns NaN for role ``nan_role`` at strikes inside
    (lo, hi), for scalar calls (``scalar=True``) and/or array calls (``array=True``)."""

    lo: float = 860.0
    hi: float = 870.0
    nan_role: str = "cap"
    scalar: bool = True
    array: bool = True

    def price(self, K, right, *, role=None):
        out = super().price(K, right, role=role)
        if role != self.nan_role:
            return out
        Ka = np.asarray(K, dtype=float)
        mask = (Ka > self.lo) & (Ka < self.hi)
        if Ka.ndim == 0:
            return math.nan if (self.scalar and bool(mask)) else out
        if not self.array:
            return out
        out = np.array(out, dtype=float)
        out[mask] = np.nan
        return out


MKT = dict(spot=S0, r=R0, q=Q0, T=1.0)


def test_nan_inside_brentq_raises_and_never_returns_a_root():
    p = NaNWindowPricer(**MKT, marks=MK.FlatVol(0.16), name="nan_window")
    assert p.has_marks is False
    plain = RL.solve_plug(P4.ticket_a_mock(), PR.BSMarksPricer(**MKT, marks=MK.FlatVol(0.16)))
    assert 860.0 < plain.plug_strike < 870.0
    probes = plain.diagnostics["probes"]["K"]
    assert all(not (860.0 < k < 870.0) for k in probes)          # the probes miss the window
    with pytest.raises(ValueError, match="pricer returned NaN at K=") as ei:
        RL.solve_plug(P4.ticket_a_mock(), p)
    assert isinstance(ei.value, SC.StructureError)
    assert any(entry.name == "brentq" for entry in ei.traceback), \
        "the NaN must be met inside brentq's objective g"


def test_nan_at_buffer_start_raises_at_step_2():
    p = NaNWindowPricer(**MKT, marks=MK.FlatVol(0.16), lo=S0 - 1.0, hi=S0 + 1.0,
                        nan_role="buffer_start", name="nan_ka")
    with pytest.raises(ValueError, match="pricer returned NaN at K=") as ei:
        RL.solve_plug(P4.ticket_a_mock(), p)
    assert "buffer_start" in str(ei.value)
    assert not any(entry.name == "brentq" for entry in ei.traceback)


@pytest.mark.parametrize("engine", ["fdm_sigma_0.01", "heston_T_1e-7"])
def test_nan_deep_leg_error_quotes_the_engine_cause(engine):
    """Review R2-F2 (cross-area, roll): a NaN from the WRAPPED ENGINE at the deep leg raises at
    step 2 (before the S5 check); the error now quotes the engine's own diagnostic texts (the
    PDE cell-Peclet refusal, the Heston quadrature non-convergence) instead of only "check the
    engine diagnostics"."""
    if engine == "fdm_sigma_0.01":
        T = 1.0
        p = PR.FDMPricer(spot=S0, r=R0, q=Q0, T=T, sigma=0.01, n_space=301, n_time=200)
        cause = "Peclet"
    else:
        T = 1e-7
        p = PR.HestonPricer(spot=S0, r=R0, q=Q0, T=T, kappa=2.0, theta=0.0256, xi=0.5,
                            rho=-0.7, v0=0.0256)
        cause = "quadrature did not reach quad_tol"
    terms = dataclasses.replace(P4.ticket_a_mock(), term_years=T)
    assert math.isnan(p.price(terms.fixed_legs()[0].strike, "call", role="deep"))
    with pytest.raises(SC.StructureError, match="pricer returned NaN at K=") as ei:
        RL.solve_plug(terms, p)
    msg = str(ei.value)
    assert "role 'deep'" in msg and cause in msg and "engine diagnostics:" in msg
    assert not isinstance(ei.value, SC.DeepLegError)              # step 2, before the S5 check


def test_nan_from_a_test_local_pricer_names_no_engine_text():
    """A NaN from a pricer that overrides ``price`` (not the wrapped engine) keeps the generic
    advice: the engine itself reports nothing for that strike."""
    p = NaNWindowPricer(**MKT, marks=MK.FlatVol(0.16), lo=S0 - 1.0, hi=S0 + 1.0,
                        nan_role="buffer_start", name="nan_ka")
    with pytest.raises(ValueError, match="pricer returned NaN at K=") as ei:
        RL.solve_plug(P4.ticket_a_mock(), p)
    assert "engine diagnostics:" not in str(ei.value)


def test_nan_in_the_s6_grid_raises():
    """A strike-dependent marks pricer whose ARRAY prices are NaN on part of the bracket: the S6
    grid meets it and raises the step-2 NaN error (scalar calls stay finite)."""
    marks = MK.LogMoneynessSkew(atm=0.16, slope=0.55, floor=0.09, forward=O.MOCK_F0)
    p = NaNWindowPricer(**MKT, marks=marks, lo=1000.0, hi=1010.0, scalar=False, name="nan_grid")
    assert p.has_marks is True
    with pytest.raises(ValueError, match="pricer returned NaN at K=") as ei:
        RL.solve_plug(P4.ticket_a_mock(), p)
    assert isinstance(ei.value, SC.StructureError)
    assert not any(entry.name == "brentq" for entry in ei.traceback)


@pytest.mark.parametrize("where", ["mid", "hi"])
def test_nan_at_a_probe_raises(where):
    K_lo, K_hi = 1.01 * S0, 3.0 * S0
    k = {"mid": 0.5 * (K_lo + K_hi), "hi": K_hi}[where]
    p = NaNWindowPricer(**MKT, marks=MK.FlatVol(0.16), lo=k - 1e-6, hi=k + 1e-6,
                        name="nan_probe")
    with pytest.raises(ValueError, match="pricer returned NaN at K=") as ei:
        RL.solve_plug(P4.ticket_a_mock(), p)
    assert not any(entry.name == "brentq" for entry in ei.traceback)


# --------------------------------------------------------------------------------------------- #
# refusal paths: "solve_plug never returns a root it could not verify" (review R3-02, R3-06)
# --------------------------------------------------------------------------------------------- #
@dataclasses.dataclass(frozen=True, kw_only=True)
class JumpPricer(PR.BSMarksPricer):
    """TEST-LOCAL: flat BS whose role-"cap" call jumps DOWN by ``jump`` at ``K_jump`` (C stays
    decreasing, so the probes pass, but g has no zero: brentq brackets the jump)."""

    K_jump: float = 866.0
    jump: float = 1.0

    def price(self, K, right, *, role=None):
        out = super().price(K, right, role=role)
        if role != "cap":
            return out
        Ka = np.asarray(K, dtype=float)
        shifted = np.asarray(out, dtype=float) + np.where(Ka < self.K_jump, 0.5, -0.5) * self.jump
        return float(shifted) if Ka.ndim == 0 else shifted


def test_step_10_post_check_refuses_a_bracketed_non_root():
    """Step 10: the flat-16% plug is 866.267 (oracle), so g jumps from g_bs(866) - 0.5 < 0 to
    g_bs(866) + 0.5 > 0 at K_jump = 866: brentq converges to the jump, |g| ~ 0.44 > 1e-8 ref and
    the adapter post-check raises (never the Book-path check, never a returned root)."""
    fn = lambda K, cp: O.bs(S0, K, 1.0, R0, Q0, 0.16, cp)              # noqa: E731
    o = O.oracle_solve_plug(fn, S0, M)
    assert 866.0 < o["plug"] < 866.5
    fixed = fn(0.01 * S0, 1) + fn(S0, -1) - fn(0.9 * S0, -1)
    g_bs = fixed - fn(866.0, 1) - M * S0
    assert g_bs - 0.5 < 0.0 < g_bs + 0.5
    p = JumpPricer(**MKT, marks=MK.FlatVol(0.16), name="jump")
    assert p.has_marks is False
    with pytest.raises(SC.StructureError, match="^budget identity failed at K_plug=") as ei:
        RL.solve_plug(P4.ticket_a_mock(), p)
    assert "Book-path" not in str(ei.value)
    assert not any(entry.name == "brentq" for entry in ei.traceback)


@dataclasses.dataclass(frozen=True, kw_only=True)
class CoarseSpecLattice(PR.LatticePricer):
    """TEST-LOCAL: a CRR-801 adapter whose Book spec says 51 steps (the Book path then prices
    differently from the adapter)."""

    def pricer_spec(self):
        return PricerSpec("binomial", {"steps": 51, "method": "crr"})


def test_step_11_book_path_post_check_refuses_a_spec_mismatch():
    """Step 11: the adapter solve passes the step-10 check, but the Book path (CRR 51 steps)
    reprices the package 0.278 away from the budget: "Book-path budget identity failed"."""
    p = CoarseSpecLattice(**MKT, sigma=0.16, steps=801, method="crr", name="coarse_spec")
    with pytest.raises(SC.StructureError, match="^Book-path budget identity failed") as ei:
        RL.solve_plug(P4.ticket_a_mock(), p)
    assert any(entry.name == "solve_plug" for entry in ei.traceback)
    # the same adapter with its own (801-step) spec solves: the mismatch is the cause
    ok = RL.solve_plug(P4.ticket_a_mock(), PR.LatticePricer(**MKT, sigma=0.16, steps=801,
                                                            method="crr"))
    assert abs(ok.package_value - ok.budget) <= SC.BUDGET_RTOL * S0


@dataclasses.dataclass(frozen=True, kw_only=True)
class BumpPricer(PR.BSMarksPricer):
    """TEST-LOCAL: flat BS (no strike-dependent marks: probes only) whose role-"cap" call carries
    a Gaussian bump amp x exp(-((K - center) / 20)^2), i.e. call-spread arbitrage."""

    center: float = 0.0
    amp: float = 0.0

    def bump(self, K):
        return self.amp * np.exp(-((np.asarray(K, dtype=float) - self.center) / 20.0) ** 2)

    def price(self, K, right, *, role=None):
        out = super().price(K, right, role=role)
        if role != "cap":
            return out
        b = np.asarray(out, dtype=float) + self.bump(K)
        return float(b) if np.ndim(K) == 0 else b


@pytest.mark.parametrize("where,amp,j", [("mid", 100.0, 0), ("hi", 1.0, 1)])
def test_probe_refusal_for_engines_without_marks(where, amp, j):
    """Step 6 for has_marks False: the 3 probes at K_lo, mid, K_hi refuse an increase of C above
    1e-12 L, wherever it is (first increment at "mid", second at "hi"). Expected max increase:
    oracle BS plus the test-local bump."""
    K3 = (1.01 * S0, 0.5 * (1.01 + 3.0) * S0, 3.0 * S0)
    center = K3[1] if where == "mid" else K3[2]
    p = BumpPricer(**MKT, marks=MK.FlatVol(0.16), center=center, amp=amp, name="bumpy")
    assert p.has_marks is False
    C = [O.bs(S0, k, 1.0, R0, Q0, 0.16, 1) + float(p.bump(k)) for k in K3]
    inc = (C[1] - C[0], C[2] - C[1])
    assert inc[j] > 0.0 > inc[1 - j]
    with pytest.raises(SC.MarksArbitrageError) as ei:
        RL.solve_plug(P4.ticket_a_mock(), p)
    e = ei.value
    assert_close(e.grid, (K3[0], K3[2]), rtol=1e-15)
    assert_close(e.at_K, K3[j + 1], rtol=1e-15)
    assert_close(e.max_increase, inc[j], atol=1e-9)
    assert e.max_increase > SC.MONOTONICITY_RTOL * S0


def test_brentq_non_convergence_raises(monkeypatch):
    """Step 9: a brentq result with converged False is refused (StructureError), never returned
    (scipy's brentq is wrapped so that it reports non-convergence)."""
    import types
    real = RL.brentq

    def not_converged(f, a, b, **kw):
        x, _ = real(f, a, b, **kw)
        return x, types.SimpleNamespace(converged=False, flag="convergence error",
                                        iterations=100, function_calls=102)

    monkeypatch.setattr(RL, "brentq", not_converged)
    with pytest.raises(SC.StructureError, match="^brentq did not converge"):
        RL.solve_plug(P4.ticket_a_mock(), P4.t1_pricers()["bs_skew"])


@dataclasses.dataclass(frozen=True, kw_only=True)
class DriftingDeepPricer(PR.BSMarksPricer):
    """TEST-LOCAL: a non-deterministic deep leg; the n-th role-"deep" query returns C + (n - 1)
    x ``drift`` (the drift stays inside the 1e-6 deep-leg tolerance)."""

    drift: float = 1e-7
    state: dict = dataclasses.field(default_factory=dict, compare=False)

    def price(self, K, right, *, role=None):
        out = super().price(K, right, role=role)
        if role != "deep":
            return out
        n = self.state["n"] = self.state.get("n", 0) + 1
        return out + (n - 1) * self.drift


def test_deep_leg_check_must_price_the_leg_used_in_the_solve():
    """Review R3-06: the S5 check re-queries C(K_d) (``pricing.deep_leg_check``). The checked
    price must be the price that enters ``fixed``; an engine that answers differently the second
    time is refused instead of solving on an unchecked number."""
    p = DriftingDeepPricer(**MKT, marks=MK.FlatVol(0.16), name="drifting")
    with pytest.raises(SC.StructureError, match="deep-leg check priced") as ei:
        RL.solve_plug(P4.ticket_a_mock(), p)
    assert not isinstance(ei.value, SC.DeepLegError)
    assert p.state["n"] == 2


@pytest.mark.parametrize("name", ["bs_flat", "crr801", "fdm301", "bs_skew", "merton", "heston"])
def test_wiring_deep_leg_check_price_is_the_fixed_leg_price(name):
    """Wiring (pairs with the T1 anchors in test_roll_anchors.py): for every T1 engine the S5
    record's price is the C_d that enters ``fixed`` (rtol 1e-15)."""
    r = RL.solve_plug(P4.ticket_a_mock(), P4.t1_pricers()[name])
    d = r.diagnostics
    assert_close(d["deep_leg"]["price"], d["fixed_legs"]["prices"][0], rtol=1e-15)
