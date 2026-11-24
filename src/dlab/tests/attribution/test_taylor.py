"""Behaviour tests for ``dlab.attribution.taylor`` (Phase 3 interface contract §6; catalog GP.C07, GV.C07).

Covers the API surface of the single Taylor engine: the components of every level, the exclusive avg
mode (ERRATA GP-04 / GP-13 / GP-25), the missing-Greek rule, the HP-28 vega_kind guard, R1 shapes,
grid broadcasting, labels (measure, units, truncation text verbatim) and ``bsm_theta_tt``. Every Greek
fed to the kernel comes from the independent oracle ``dlab.tests._p3_oracle`` (or is typed in), never
from the code under test. Order (slope) tests are in test_taylor_order.py, goldens in
test_taylor_golden.py.

Sources: Phase 3 interface contract §6, §0.4; SPEC_GREEK_PNL_ATTRIBUTION §3.6, §6 A4;
SPEC_GREEKS_DISTRIBUTIONS §3.4; ERRATA GP-04, GP-13, GP-16, GP-25, HP-28, GP-10/GP-15.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.attribution import _schema
from dlab.attribution import taylor as T
from dlab.core.result import GreekVector, validate_measure
from dlab.tests import _p3_oracle as O
from dlab.tests._helpers import assert_close

# --------------------------------------------------------------------------------------------- #
# helpers (Greeks from the independent oracle)
# --------------------------------------------------------------------------------------------- #
_FIELDS = ("epsilon", "vanna", "volga", "charm", "veta", "speed", "zomma", "color", "ultima")


def oracle_gv(S, K, tau, r, sigma, q=0.0, right="call", *, vega_kind="sigma"):
    d = O.greeks(S, K, tau, r, sigma, q, right)
    gv = GreekVector(d["delta"], d["gamma"], d["vega"], d["theta"], d["rho"], {"rho_b": d["rho_b"]},
                     vega_kind=vega_kind, **{f: d[f] for f in _FIELDS})
    return gv, d


P0 = dict(S=100.0, K=95.0, tau=0.5, r=0.05, sigma=0.3, q=0.02)   # a regular point (no Greek ~ 0)

CONTRACT_TRUNCATION = {
    "A": ("O(‖Δx‖²) on joint moves; O(ΔS³) for pure spot moves (Δσ=Δt=Δr=Δq=0) and under diffusive "
          "scaling Δt∝ΔS² with Δσ=Δr=Δq=0; O(Δt²) for pure time moves"),
    "B": ("O(‖(ΔS,Δσ)‖³) along (S,σ) with Δt=Δr=Δq=0; second order otherwise (omits veta·ΔσΔt, "
          "½Θ_tt·Δt², rate and dividend cross terms)"),
    "B+": "O(‖(ΔS,Δσ,Δt)‖³) with Δr=Δq=0 (complete second order in S, σ, t)",
    "avg": "trapezoid rule on ∫∇V·dx: O(‖Δx‖³) on joint moves of (S, σ, t, r, q)",
}
CONTRACT_DELTA_CONVEXITY = "gamma + ½vanna + ½charm + ½(∂Δ/∂r)ΔSΔr + ½(∂Δ/∂q)ΔSΔq (GP-25)"

LEVEL_A = ("delta", "gamma", "vega", "theta")
LEVEL_B = LEVEL_A + ("rho", "epsilon", "vanna", "volga", "charm")
LEVEL_BP = LEVEL_B + ("veta", "theta_tt")
AVG = ("delta", "vega", "theta", "rho", "epsilon")

MOVE = dict(dS=1.7, dsigma=0.012, dt=3 / 365, dr=0.001, dq=-0.0005)


# --------------------------------------------------------------------------------------------- #
# constants and labels
# --------------------------------------------------------------------------------------------- #
def test_reexports_schema_constants():
    assert T.TAYLOR_LEVELS is _schema.TAYLOR_LEVELS
    assert T.GREEK_EVAL is _schema.GREEK_EVAL


def test_truncation_labels_verbatim():
    assert dict(T.TRUNCATION) == CONTRACT_TRUNCATION
    assert T.DELTA_CONVEXITY_LABEL == CONTRACT_DELTA_CONVEXITY


@pytest.mark.parametrize("level", ["A", "B", "B+"])
def test_components_per_level_in_order(level):
    g, d = oracle_gv(**P0)
    kw = dict(theta_tt=d["theta_tt"]) if level == "B+" else {}
    tt = T.taylor_terms(g, **MOVE, N=3.0, level=level, **kw)
    expect = {"A": LEVEL_A, "B": LEVEL_B, "B+": LEVEL_BP}[level]
    assert tuple(tt.components) == expect
    assert tt.level == level and tt.greek_eval == "t0"
    assert tt.truncation == CONTRACT_TRUNCATION[level]
    assert tt.uses_t1_information is False and tt.point_in_time is True
    assert tt.missing == ()
    assert dict(tt.info) == {}
    # every component from the table of contract §6 (N applied, Greeks raw), typed formulas
    N, dS, ds, dt, dr, dq = 3.0, MOVE["dS"], MOVE["dsigma"], MOVE["dt"], MOVE["dr"], MOVE["dq"]
    formulas = {
        "delta": N * d["delta"] * dS, "gamma": N * 0.5 * d["gamma"] * dS**2,
        "vega": N * d["vega"] * ds, "theta": N * d["theta"] * dt,
        "rho": N * d["rho"] * dr, "epsilon": N * d["epsilon"] * dq,
        "vanna": N * d["vanna"] * dS * ds, "volga": N * 0.5 * d["volga"] * ds**2,
        "charm": N * d["charm"] * dS * dt, "veta": N * d["veta"] * ds * dt,
        "theta_tt": N * 0.5 * d["theta_tt"] * dt**2,
    }
    for name, value in tt.components.items():
        assert isinstance(value, float)
        assert_close(value, formulas[name], rtol=1e-14, atol=1e-16, label=name)
    assert_close(tt.total, sum(formulas[c] for c in expect), rtol=1e-14, label="total")
    assert isinstance(tt.total, float)


def test_default_level_is_B():
    g, _ = oracle_gv(**P0)
    tt = T.taylor_terms(g, **MOVE)
    assert tt.level == "B" and tuple(tt.components) == LEVEL_B


def test_labels_measure_units():
    g, d = oracle_gv(**P0)
    tt = T.taylor_terms(g, **MOVE, measure="Q-model:merton")
    assert tt.measure == "Q-model:merton"
    validate_measure(tt.measure)
    for c in tt.components:
        assert tt.units[c] == "currency (N applied)"
    assert tt.units["total"] == "currency (N applied)"
    for move in ("dS", "dsigma", "dt", "dr", "dq", "N"):
        assert isinstance(tt.units[move], str) and tt.units[move]
    assert "ACT/365F" in tt.units["dt"]
    with pytest.raises(ValueError, match="measure"):
        T.taylor_terms(g, **MOVE, measure="risk-neutral")
    ga = T.taylor_terms(g, **MOVE, level=None, greek_eval="avg", g1=g)
    assert ga.units["delta_convexity"].startswith("currency (N applied)")
    assert CONTRACT_DELTA_CONVEXITY in ga.units["delta_convexity"]


def test_result_is_read_only():
    g, _ = oracle_gv(**P0)
    tt = T.taylor_terms(g, **MOVE)
    with pytest.raises(TypeError):
        tt.components["delta"] = 0.0          # read-only mapping
    with pytest.raises(AttributeError):
        tt.total = 0.0                         # frozen dataclass


# --------------------------------------------------------------------------------------------- #
# zero move and linearity (catalog GP.C07 acceptance)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("level", ["A", "B", "B+"])
def test_zero_move_only_time_terms(level):
    g, d = oracle_gv(**P0)
    kw = dict(theta_tt=d["theta_tt"]) if level == "B+" else {}
    tt = T.taylor_terms(g, dS=0.0, dsigma=0.0, dt=2 / 365, dr=0.0, dq=0.0, N=10.0, level=level, **kw)
    scale = 10.0 * max(abs(d["value"]), abs(d["theta"]))
    live = {"theta"} | ({"theta_tt"} if level == "B+" else set())
    for name, value in tt.components.items():
        if name in live:
            assert abs(value) > 1e-6, name
        else:
            assert abs(value) <= 1e-15 * scale, name
    assert_close(tt.components["theta"], 10.0 * d["theta"] * 2 / 365, rtol=1e-14)


@pytest.mark.parametrize("level", ["A", "B", "B+"])
def test_linearity_short_is_minus_long(level):
    g, d = oracle_gv(**P0)
    kw = dict(theta_tt=d["theta_tt"]) if level == "B+" else {}
    lng = T.taylor_terms(g, **MOVE, N=7.0, level=level, **kw)
    sht = T.taylor_terms(g, **MOVE, N=-7.0, level=level, **kw)
    dbl = T.taylor_terms(g, **MOVE, N=14.0, level=level, **kw)
    for c in lng.components:
        assert_close(sht.components[c], -lng.components[c], rtol=1e-15, atol=1e-300, label=c)
        assert_close(dbl.components[c], 2.0 * lng.components[c], rtol=1e-15, atol=1e-300, label=c)
    assert_close(sht.total, -lng.total, rtol=1e-14)
    assert_close(dbl.total, 2.0 * lng.total, rtol=1e-14)


# --------------------------------------------------------------------------------------------- #
# avg mode (GP-04, GP-13, GP-25)
# --------------------------------------------------------------------------------------------- #
def test_avg_mode_components_and_flags():
    g0, d0 = oracle_gv(**P0)
    p1 = dict(P0, S=P0["S"] + MOVE["dS"], sigma=P0["sigma"] + MOVE["dsigma"], tau=P0["tau"] - MOVE["dt"],
              r=P0["r"] + MOVE["dr"], q=P0["q"] + MOVE["dq"])
    g1, d1 = oracle_gv(**p1)
    tt = T.taylor_terms(g0, **MOVE, N=2.0, level=None, greek_eval="avg", g1=g1)
    assert tuple(tt.components) == AVG
    assert tt.level is None and tt.greek_eval == "avg"
    assert tt.truncation == CONTRACT_TRUNCATION["avg"]
    assert tt.uses_t1_information is True and tt.point_in_time is False
    move_of = {"delta": "dS", "vega": "dsigma", "theta": "dt", "rho": "dr", "epsilon": "dq"}
    for c, m in move_of.items():
        assert_close(tt.components[c], 2.0 * 0.5 * (d0[c] + d1[c]) * MOVE[m], rtol=1e-14, label=c)
    assert tuple(tt.info) == ("delta_convexity",)
    assert_close(tt.info["delta_convexity"], 2.0 * 0.5 * (d1["delta"] - d0["delta"]) * MOVE["dS"],
                 rtol=1e-13)
    # the info quantity is never summed
    assert_close(tt.total, sum(tt.components.values()), rtol=1e-15)


@pytest.mark.parametrize("level", ["A", "B", "B+"])
def test_avg_with_any_level_raises(level):
    g, d = oracle_gv(**P0)
    with pytest.raises(ValueError, match="GP-04"):
        T.taylor_terms(g, **MOVE, level=level, greek_eval="avg", g1=g)


def test_combination_rules():
    g, d = oracle_gv(**P0)
    with pytest.raises(ValueError, match="g1"):                   # avg needs g1
        T.taylor_terms(g, **MOVE, level=None, greek_eval="avg")
    with pytest.raises(ValueError, match="level"):                # t0 needs a level
        T.taylor_terms(g, **MOVE, level=None, greek_eval="t0")
    with pytest.raises(ValueError, match="g1"):                   # g1 only for avg
        T.taylor_terms(g, **MOVE, level="B", g1=g)
    with pytest.raises(ValueError, match="theta_tt"):             # B+ requires Θ_tt
        T.taylor_terms(g, **MOVE, level="B+")
    with pytest.raises(ValueError, match="theta_tt"):             # Θ_tt only for B+
        T.taylor_terms(g, **MOVE, level="B", theta_tt=d["theta_tt"])
    with pytest.raises(ValueError, match="level"):
        T.taylor_terms(g, **MOVE, level="C")
    with pytest.raises(ValueError, match="greek_eval"):
        T.taylor_terms(g, **MOVE, greek_eval="t1")
    with pytest.raises(ValueError, match="GreekVector"):
        T.taylor_terms({"delta": 0.5}, **MOVE)
    with pytest.raises(ValueError, match="GreekVector"):
        T.taylor_terms(g, **MOVE, level=None, greek_eval="avg", g1={"delta": 0.5})


# --------------------------------------------------------------------------------------------- #
# vega_kind guard (HP-28)
# --------------------------------------------------------------------------------------------- #
def test_vega_kind_guard():
    g, _ = oracle_gv(**P0, vega_kind="sqrt_v0")
    with pytest.raises(ValueError, match="HP-28"):
        T.taylor_terms(g, **MOVE)
    with pytest.raises(ValueError, match="HP-28"):
        T.taylor_terms(g, dS=np.array([1.0, 2.0]), dsigma=np.array([0.0, 0.01]), dt=0.0)
    # no vol move: allowed, and the result reports the kind
    tt = T.taylor_terms(g, dS=1.0, dsigma=0.0, dt=1 / 365)
    assert tt.vega_kind == "sqrt_v0"
    assert tt.components["vega"] == 0.0 and np.isfinite(tt.total)
    gs, _ = oracle_gv(**P0)
    assert T.taylor_terms(gs, **MOVE).vega_kind == "sigma"
    # avg: both ends must share the kind
    with pytest.raises(ValueError, match="vega_kind"):
        T.taylor_terms(gs, dS=1.0, dsigma=0.0, dt=0.01, level=None, greek_eval="avg", g1=g)


# --------------------------------------------------------------------------------------------- #
# missing Greeks ("needed" = required by the level AND move product nonzero)
# --------------------------------------------------------------------------------------------- #
def _binomial_like():
    """Raw Greeks of an analytic CRR engine: no epsilon, vanna, volga, charm (dlab binomial)."""
    g, d = oracle_gv(**P0)
    return GreekVector(g.delta, g.gamma, g.vega, g.theta, g.rho), d


def test_missing_greeks_not_needed_is_zero():
    g, d = _binomial_like()
    tt = T.taylor_terms(g, dS=2.0, dsigma=0.0, dt=0.0, dr=0.001, dq=0.0, N=5.0, level="B")
    assert tt.missing == ()
    assert np.isfinite(tt.total)
    for c in ("epsilon", "vanna", "volga", "charm"):
        assert tt.components[c] == 0.0
    expect = 5.0 * (d["delta"] * 2.0 + 0.5 * d["gamma"] * 4.0 + d["rho"] * 0.001)
    assert_close(tt.total, expect, rtol=1e-14)


def test_missing_greeks_needed_is_nan_and_listed():
    g, _ = _binomial_like()
    tt = T.taylor_terms(g, dS=2.0, dsigma=0.01, dt=0.0, level="B")
    assert np.isnan(tt.components["vanna"]) and np.isnan(tt.components["volga"])
    assert np.isnan(tt.total)
    assert set(tt.missing) == {"vanna", "volga"}
    assert np.isfinite(tt.components["vega"]) and tt.components["charm"] == 0.0
    tt2 = T.taylor_terms(g, dS=2.0, dsigma=0.0, dt=1 / 365, dq=0.001, level="B")
    assert set(tt2.missing) == {"charm", "epsilon"}
    assert np.isnan(tt2.components["charm"]) and np.isnan(tt2.components["epsilon"])
    # Level A does not need them at all
    tt3 = T.taylor_terms(g, dS=2.0, dsigma=0.01, dt=1 / 365, dq=0.001, level="A")
    assert tt3.missing == () and np.isfinite(tt3.total)


def test_missing_greeks_per_cell():
    g, d = _binomial_like()
    dsig = np.array([0.0, 0.01, 0.0, -0.02])
    tt = T.taylor_terms(g, dS=1.0, dsigma=dsig, dt=0.0, level="B")
    assert tt.missing == ("vanna", "volga")
    assert np.array_equal(np.isnan(tt.total), dsig != 0)
    assert np.all(tt.components["vanna"][dsig == 0] == 0.0)
    # a NaN move with a missing Greek is NaN (unknown product) and counts as needed
    tt2 = T.taylor_terms(g, dS=1.0, dsigma=np.array([0.0, np.nan]), dt=0.0, level="B")
    assert np.isnan(tt2.total[1]) and np.isfinite(tt2.total[0])
    assert "vanna" in tt2.missing


def test_present_nan_greek_is_never_treated_as_not_needed():
    g, d = oracle_gv(**P0)
    g.gamma = np.nan                          # e.g. an R2 Dirac cell (gamma = NaN)
    tt = T.taylor_terms(g, dS=0.0, dsigma=0.0, dt=1 / 365, level="A")
    assert np.isnan(tt.components["gamma"]) and np.isnan(tt.total)
    assert tt.missing == ()


def test_missing_in_avg_mode():
    g0, _ = oracle_gv(**P0)
    g1, _ = oracle_gv(**dict(P0, S=101.0))
    g1.rho = None
    tt = T.taylor_terms(g0, dS=1.0, dsigma=0.0, dt=0.0, dr=0.0, level=None, greek_eval="avg", g1=g1)
    assert tt.components["rho"] == 0.0 and tt.missing == ()
    tt2 = T.taylor_terms(g0, dS=1.0, dsigma=0.0, dt=0.0, dr=0.001, level=None, greek_eval="avg", g1=g1)
    assert np.isnan(tt2.components["rho"]) and tt2.missing == ("rho",)


# --------------------------------------------------------------------------------------------- #
# shapes (R1) and broadcasting
# --------------------------------------------------------------------------------------------- #
def test_r1_scalar_and_array_shapes():
    g, d = oracle_gv(**P0)
    tt = T.taylor_terms(g, **MOVE)
    assert isinstance(tt.total, float)
    assert all(isinstance(v, float) for v in tt.components.values())
    one = T.taylor_terms(g, **dict(MOVE, dS=np.array([1.7])))
    assert isinstance(one.total, np.ndarray) and one.total.shape == (1,)
    assert all(np.shape(v) == (1,) for v in one.components.values())
    assert_close(one.total, tt.total, rtol=1e-15)


def test_book_and_grid_broadcasting():
    S = np.array([100.0, 100.0, 100.0])
    K = np.array([90.0, 100.0, 110.0])
    right = np.array(["call", "put", "call"])
    g, d = oracle_gv(S, K, 0.5, 0.05, 0.25, 0.02, right)
    N = np.array([100.0, -50.0, 200.0])
    ds = np.array([-0.05, 0.0, 0.05])[:, None]               # (3 cells, 1)
    dv = np.array([0.02, 0.0, -0.01])[:, None]
    tt = T.taylor_terms(g, dS=S * ds, dsigma=dv, dt=0.0, N=N, level="B")
    assert tt.total.shape == (3, 3)
    for i in range(3):
        gi, _ = oracle_gv(S, K, 0.5, 0.05, 0.25, 0.02, right)
        row = T.taylor_terms(gi, dS=S * ds[i, 0], dsigma=float(dv[i, 0]), dt=0.0, N=N, level="B")
        assert_close(tt.total[i], row.total, rtol=1e-15, atol=1e-12)
    # centre cell: exactly zero move -> exactly 0 P&L
    assert np.all(tt.total[1] == 0.0)
    with pytest.raises(ValueError, match="broadcast"):
        T.taylor_terms(g, dS=np.ones(2), dsigma=0.0, dt=0.0, N=N)


# --------------------------------------------------------------------------------------------- #
# input policy
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", ["dS", "dsigma", "dt", "dr", "dq", "N"])
def test_inf_moves_raise(name):
    g, _ = oracle_gv(**P0)
    kw = dict(MOVE, N=1.0)
    kw[name] = np.inf
    with pytest.raises(ValueError, match=name):
        T.taylor_terms(g, **kw)


def test_invalid_moves_raise():
    g, _ = oracle_gv(**P0)
    with pytest.raises(ValueError, match="dt"):
        T.taylor_terms(g, dS=1.0, dsigma=0.0, dt=-1 / 365)
    with pytest.raises(ValueError, match="dS"):
        T.taylor_terms(g, dS=None, dsigma=0.0, dt=0.0)
    with pytest.raises(ValueError, match="dS"):
        T.taylor_terms(g, dS="1", dsigma=0.0, dt=0.0)
    with pytest.raises(ValueError, match="N"):
        T.taylor_terms(g, dS=1.0, dsigma=0.0, dt=0.0, N=True)


@pytest.mark.parametrize("field", ["delta", "gamma", "vega", "theta", "rho", "epsilon", "vanna", "volga",
                                   "charm", "veta"])
@pytest.mark.parametrize("value", [np.inf, -np.inf])
def test_inf_greek_raises_naming_it(field, value):
    """R1-03 (D-inf): ±inf in a Greek is invalid input, whether or not its move product is 0."""
    g, d = oracle_gv(**P0)
    setattr(g, field, value)
    with pytest.raises(ValueError, match=f"g0.{field}"):
        T.taylor_terms(g, **MOVE, level="B+", theta_tt=d["theta_tt"])
    with pytest.raises(ValueError, match=f"g0.{field}"):            # move product 0 for most fields
        T.taylor_terms(g, dS=0.0, dsigma=0.0, dt=1 / 365, level="B+", theta_tt=d["theta_tt"])
    # an array Greek with one ±inf cell, and the avg mode's g1
    g2, _ = oracle_gv(**P0)
    setattr(g2, field, np.array([getattr(g2, field), value]))
    with pytest.raises(ValueError, match=f"g0.{field}"):
        T.taylor_terms(g2, **MOVE, level="B+", theta_tt=d["theta_tt"])
    if field in ("delta", "vega", "theta", "rho", "epsilon"):
        g0, _ = oracle_gv(**P0)
        with pytest.raises(ValueError, match=f"g1.{field}"):
            T.taylor_terms(g0, **MOVE, level=None, greek_eval="avg", g1=g)


@pytest.mark.parametrize("value", [np.inf, -np.inf])
def test_inf_theta_tt_raises(value):
    """R1-03 (D-inf): theta_tt = ±inf raises naming it (it was accepted and gave total = ±inf)."""
    g, _ = oracle_gv(**P0)
    with pytest.raises(ValueError, match="theta_tt"):
        T.taylor_terms(g, dS=1.0, dsigma=0.0, dt=1 / 365, level="B+", theta_tt=value)
    with pytest.raises(ValueError, match="theta_tt"):
        T.taylor_terms(g, dS=1.0, dsigma=0.0, dt=0.0, level="B+", theta_tt=np.array([1.0, value]))
    # NaN still propagates as a missing cell
    tt = T.taylor_terms(g, dS=1.0, dsigma=0.0, dt=1 / 365, level="B+", theta_tt=np.nan)
    assert np.isnan(tt.components["theta_tt"]) and np.isnan(tt.total) and tt.missing == ()


def test_measure_must_be_a_pricer_label():
    """R1-04: Taylor components are model (Greek) quantities: a P label raises (P and Q are never
    mixed, contract §0.4); the pricer labels pass through."""
    g, _ = oracle_gv(**P0)
    for bad in ("P", "P-forecast:garch"):
        with pytest.raises(ValueError, match="measure"):
            T.taylor_terms(g, **MOVE, measure=bad)
    for ok in ("Q", "Q-model:merton", "Q-model-free"):
        assert T.taylor_terms(g, **MOVE, measure=ok).measure == ok


def test_measure_traded_is_not_a_pricer_label():
    """R1-04 (integration): "traded" labels observed marks, spots and cash (ERRATA GP-27); Greek-based
    Taylor components carry the pricer's Q label, and a callable PricerSpec may declare only a Q label,
    so "traded" raises like P."""
    g, _ = oracle_gv(**P0)
    with pytest.raises(ValueError, match="traded"):
        T.taylor_terms(g, **MOVE, measure="traded")


def test_nan_move_propagates():
    g, _ = oracle_gv(**P0)
    tt = T.taylor_terms(g, dS=np.nan, dsigma=0.0, dt=0.0, level="A")
    assert np.isnan(tt.total) and np.isnan(tt.components["delta"])
    assert tt.components["vega"] == 0.0


# --------------------------------------------------------------------------------------------- #
# bsm_theta_tt (central tau difference, GP-10 / GP-15)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("pt", [
    (100.0, 100.0, 0.25, 0.05, 0.2, 0.02, "call"),
    (100.0, 95.0, 0.5, 0.05, 0.3, 0.02, "put"),
    (49.0, 50.0, 20 / 52, 0.05, 0.2, 0.0, "call"),
    (100.0, 100.0, 0.138793726912051, 0.0, 0.540370243444252, 0.0, "call"),
    (100.0, 120.0, 2.0, -0.01, 0.35, 0.03, "put"),
])
def test_bsm_theta_tt_matches_exact_pde_form(pt):
    S, K, tau, r, sig, q, right = pt
    got = T.bsm_theta_tt(S, K, tau, r, sig, q, right)
    exact = O.theta_tt_pde(S, K, tau, r, sig, q, right)
    assert isinstance(got, float)
    assert_close(got, exact, rtol=1e-7, atol=1e-9 * S)


def test_bsm_theta_tt_accuracy_is_truncation_dominated():
    """R1-09: the documented accuracy. The O(h²) truncation term dominates rounding: relative error
    ≈ c·(h/τ)² against the exact PDE form (oracle), c of order 1 near the money. Measured (mpmath
    60-digit d²V/dτ² agrees with the oracle PDE form to ~1e-15): 2.49e-8 at τ = 0.05 ATM, 5.29e-8 at
    τ = 0.1 (put K = 90), 4.91e-5 at τ = 0.005 (put K = 90), 6.30e-3 for τ ≤ 1e-4 (h = τ/10)."""
    cases = [  # (S, K, tau, r, sigma, q, right), (lower, upper) bound on the relative error
        ((100.0, 100.0, 0.05, 0.04, 0.3, 0.01, "call"), (1e-9, 1e-7)),
        ((100.0, 90.0, 0.1, 0.04, 0.3, 0.01, "put"), (1e-9, 1e-7)),
        ((100.0, 90.0, 0.005, 0.04, 0.3, 0.01, "put"), (1e-6, 1e-4)),
        ((100.0, 100.0, 1e-4, 0.05, 0.2, 0.02, "call"), (1e-3, 2e-2)),
        ((100.0, 100.0, 1e-5, 0.05, 0.2, 0.02, "call"), (1e-3, 2e-2)),
    ]
    for pt, (lo, hi) in cases:
        got = T.bsm_theta_tt(*pt)
        exact = O.theta_tt_pde(*pt)
        rel = abs(got - exact) / abs(exact)
        print(f"bsm_theta_tt tau={pt[2]:g} K={pt[1]:g} {pt[6]}: relative error {rel:.3e}")
        assert lo <= rel <= hi, (pt, rel)


def test_bsm_theta_tt_shapes_and_edges():
    tau = np.array([0.0, 0.25, 1.0, np.nan])
    got = T.bsm_theta_tt(100.0, 100.0, tau, 0.05, 0.2, 0.0, np.array(["call", "put", "call", "put"]))
    assert got.shape == (4,)
    assert np.isnan(got[0]) and np.isnan(got[3])
    exact = O.theta_tt_pde(100.0, 100.0, tau[1:3], 0.05, 0.2, 0.0, np.array(["put", "call"]))
    assert_close(got[1:3], exact, rtol=1e-7)
    one = T.bsm_theta_tt(100.0, 100.0, np.array([0.25]), 0.05, 0.2)
    assert one.shape == (1,)
    assert np.isnan(T.bsm_theta_tt(100.0, 100.0, 0.0, 0.05, 0.2))
    assert np.isnan(T.bsm_theta_tt(100.0, 100.0, 1e-12, 0.05, 0.2))   # stencil leaves the live region
    with pytest.raises(ValueError):
        T.bsm_theta_tt(100.0, 100.0, -0.1, 0.05, 0.2)
    with pytest.raises(ValueError):
        T.bsm_theta_tt(100.0, 100.0, np.inf, 0.05, 0.2)
    with pytest.raises(ValueError):
        T.bsm_theta_tt(100.0, -1.0, 0.25, 0.05, 0.2)


def test_b_plus_theta_tt_array_broadcast():
    S = np.array([100.0, 100.0])
    g, d = oracle_gv(S, np.array([95.0, 105.0]), 0.5, 0.05, 0.3, 0.02)
    th = T.bsm_theta_tt(S, np.array([95.0, 105.0]), 0.5, 0.05, 0.3, 0.02)
    tt = T.taylor_terms(g, dS=1.0, dsigma=0.01, dt=5 / 365, level="B+", theta_tt=th)
    assert tt.total.shape == (2,)
    assert_close(tt.components["theta_tt"], 0.5 * d["theta_tt"] * (5 / 365) ** 2, rtol=1e-6)
