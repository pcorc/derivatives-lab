"""Tests for ``dlab.attribution.states`` (contract §7): FactorStates and factor_states.

Factor states are the per-position market states at t0 and t1 (S, tau, sigma, r, q, marks) that every
revaluation method prices. Goldens: the snapshot inputs themselves (read back exactly) and the
independent oracle ``tests/_p3_oracle`` (marks and the oracle implied vol of a mark, SPEC §6 A4).

Sources: Phase 3 interface contract §0.2 (L1, L4a, L7, L10), §7 (factor_states, A4 missing IV,
model-parameter rows), §9.3 (routing of tau1 <= 0 rows); SPEC_GREEK_PNL_ATTRIBUTION §3.1, §3.7,
§3.11, §6 A4; catalog GP.C08; ERRATA GP-11, GP-27, HP-28.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from dlab.attribution import _schema
from dlab.attribution.states import FACTOR_COMPONENT, FACTORS, FactorStates, factor_states
from dlab.core.daycount import DAYS_PER_YEAR
from dlab.core.snapshot import MarketSnapshot
from dlab.exposure.book import Book
from dlab.exposure.pricing import PricerSpec, PricingPolicy
from dlab.tests import _p3_books as B
from dlab.tests import _p3_oracle as O
from dlab.tests._helpers import assert_close

DT = 1.0 / DAYS_PER_YEAR


# --------------------------------------------------------------------------------------------- #
# local fixtures
# --------------------------------------------------------------------------------------------- #
def _one_option_book(*, pid="G1", iid="G-C-95", right="call", K=95.0, tau0=0.5, style="european",
                     as_of=B.T_THU, und="G", qty=1.0, mult=1.0, expiry_at=True):
    at = B.instant_after(as_of, tau0) if expiry_at else None
    return Book.from_arrays(position_id=[pid], instrument_id=[iid], underlying_id=und,
                            quantity=qty, multiplier=mult, as_of=as_of, right=right, style=style,
                            strike=K, expiry=tau0 if not expiry_at else np.nan, expiry_at=[at])


def _snap(as_of, *, S=100.0, r=0.05, q=0.02, iv=None, marks=None, und="G", borrow=None):
    return MarketSnapshot(as_of, {und: S}, r, div_yield={und: q}, implied_vol=iv or {},
                          option_mark=marks or {}, borrow=borrow or {}, source="test_states")


def _mixed_book(as_of=B.T_THU):
    """BS European call, CRR American put, Merton call, Heston call and shares on "M"."""
    at = B.instant_after(as_of, 0.5)
    return Book.from_arrays(
        position_id=["BS", "AM", "ME", "HE", "SH"], instrument_id=["M-BS", "M-AM", "M-ME", "M-HE", "M-SH"],
        underlying_id="M", quantity=[1.0, -2.0, 3.0, 1.0, 50.0], as_of=as_of,
        kind=["option"] * 4 + ["equity"], right=["call", "put", "call", "call", ""],
        style=["european", "american", "european", "european", "european"],
        strike=[100.0, 95.0, 105.0, 100.0, np.nan], expiry=np.nan, expiry_at=[at] * 4 + [None])


def _mixed_policy():
    return PricingPolicy(american=PricerSpec("binomial", {"steps": 101}),
                         by_position={"ME": B.merton_spec(), "HE": B.heston_spec()})


def _mixed_snaps(iv0=0.2, iv1=0.21):
    ivs0 = {"M-BS": iv0, "M-AM": iv0 + 0.01, "M-ME": 0.33, "M-HE": 0.44}
    ivs1 = {"M-BS": iv1, "M-AM": iv1 + 0.01, "M-ME": 0.55, "M-HE": 0.66}
    return (_snap(B.T_THU, S=100.0, r=0.03, q=0.01, iv=ivs0, und="M"),
            _snap(B.T_FRI, S=101.0, r=0.031, q=0.011, iv=ivs1, und="M"))


# --------------------------------------------------------------------------------------------- #
# re-exports
# --------------------------------------------------------------------------------------------- #
def test_factor_names_are_the_schema_objects():
    assert FACTORS is _schema.FACTORS
    assert FACTOR_COMPONENT is _schema.FACTOR_COMPONENT
    assert FACTORS == ("t", "S", "sigma", "r", "q")


# --------------------------------------------------------------------------------------------- #
# the four-leg structure, Thu -> Fri (expiry_at instants)
# --------------------------------------------------------------------------------------------- #
def test_four_leg_states_read_back_the_snapshots():
    book = B.four_leg_book(B.T_THU)
    s0, s1 = B.four_leg_snapshots()
    st = factor_states(book, s0, s1)
    assert isinstance(st, FactorStates)
    assert_close(st.dt, DT, rtol=1e-15)
    assert isinstance(st.dt, float)
    assert st.tau_source == "expiry_at" and st.iv_source == "snapshot"
    opt = np.arange(4)
    eq = 4
    t0, t1 = B.FOUR_LEG_T0, B.FOUR_LEG_T1
    for name, a, b in (("S", st.S0, st.S1), ("sigma", st.sigma0, st.sigma1), ("r", st.r0, st.r1),
                       ("q", st.q0, st.q1)):
        assert a.shape == (5,) and b.shape == (5,) and a.dtype == np.float64
        assert_close(a[opt], t0[name], rtol=1e-15, label=name)
        assert_close(b[opt], t1[name], rtol=1e-15, label=name)
    assert_close(st.tau0[opt], 1.0, rtol=1e-15)
    assert_close(st.tau1[opt], 1.0 - DT, rtol=1e-14)
    # equity row: S only; its marks are the spot (traded); unused factors NaN
    assert_close(st.S0[eq], 100.0, rtol=1e-15)
    assert_close(st.S1[eq], 100.3, rtol=1e-15)
    for a in (st.tau0, st.tau1, st.sigma0, st.sigma1, st.r0, st.r1, st.q0, st.q1):
        assert np.isnan(a[eq])
    assert_close(st.mark0[eq], 100.0, rtol=1e-15)
    assert_close(st.mark1[eq], 100.3, rtol=1e-15)
    # option marks come from the snapshots
    for i, (_, iid, right, K, _) in enumerate(B.FOUR_LEG_LEGS):
        assert_close(st.mark0[i], s0.option_mark[iid], rtol=1e-15)
        assert_close(st.mark1[i], s1.option_mark[iid], rtol=1e-15)
    assert st.vol_basis.tolist() == ["bs_iv"] * 4 + [""]
    for name in ("model_state_frozen", "iv_failed0", "iv_failed1", "iv_from_mark0", "iv_from_mark1",
                 "iv_ill_posed", "iv_not_self_consistent"):
        a = getattr(st, name)
        assert a.dtype == bool and a.shape == (5,) and not a.any(), name
    assert st.iv_codes0.tolist() == [""] * 5 and st.iv_codes1.tolist() == [""] * 5


def test_moves_and_state():
    book = B.four_leg_book(B.T_THU)
    st = factor_states(book, *B.four_leg_snapshots())
    mv = st.moves()
    assert set(mv) == {"dS", "dsigma", "dt", "dr", "dq"}
    assert isinstance(mv["dt"], float)
    assert_close(mv["dt"], DT, rtol=1e-15)
    assert_close(mv["dS"][:4], 0.3, rtol=1e-12)
    assert_close(mv["dsigma"][:4], 0.001, rtol=1e-12)
    assert_close(mv["dr"][:4], 0.0001, rtol=1e-10)
    assert_close(mv["dq"][:4], 0.0001, rtol=1e-10)
    # at_t1 (m, 5) in FACTORS order -> (m, n) arrays picking the t0 / t1 value per factor
    at = np.array([[False] * 5, [True] * 5, [False, True, False, False, False],
                   [True, False, True, False, True]])
    s = st.state(at)
    assert set(s) == {"S", "tau", "sigma", "r", "q"}
    for k in s:
        assert s[k].shape == (4, 5)
    pairs = {"t": ("tau0", "tau1"), "S": ("S0", "S1"), "sigma": ("sigma0", "sigma1"),
             "r": ("r0", "r1"), "q": ("q0", "q1")}
    key = {"t": "tau", "S": "S", "sigma": "sigma", "r": "r", "q": "q"}
    for row in range(4):
        for j, f in enumerate(FACTORS):
            a0, a1 = (getattr(st, n) for n in pairs[f])
            np.testing.assert_array_equal(s[key[f]][row], a1 if at[row, j] else a0)


@pytest.mark.parametrize("bad", [np.zeros((2, 4), bool), np.zeros(5, bool), np.zeros((2, 5)),
                                 [[0, 1, 0, 1, 0]], np.zeros((0, 5), bool)])
def test_state_rejects_bad_masks(bad):
    st = factor_states(B.four_leg_book(B.T_THU), *B.four_leg_snapshots())
    with pytest.raises(ValueError, match="at_t1"):
        st.state(bad)


def test_moved_per_factor_ignores_unused_equity_factors():
    st = factor_states(B.four_leg_book(B.T_THU), *B.four_leg_snapshots())
    mv = st.moved()
    assert tuple(mv) == FACTORS
    for f in FACTORS:
        assert mv[f].dtype == bool and mv[f].shape == (5,)
        assert mv[f][:4].all(), f
    assert mv["S"][4] and not any(mv[f][4] for f in ("t", "sigma", "r", "q"))


# --------------------------------------------------------------------------------------------- #
# tau sources (L7)
# --------------------------------------------------------------------------------------------- #
def test_roll_tau_source_uses_option_expiry_and_rolls_by_dt():
    book = B.hull_book(B.T_THU)                       # year-fraction expiry, no expiry_at
    s0 = B.hull_snapshot(B.T_THU)
    s1 = B.hull_snapshot(B.T_FRI)
    with pytest.raises(ValueError, match="expiry_at"):
        factor_states(book, s0, s1)                   # default tau_source="expiry_at"
    st = factor_states(book, s0, s1, tau_source="roll")
    assert st.tau_source == "roll"
    assert_close(st.tau0, B.HULL["T"], rtol=1e-15)
    assert_close(st.tau1, st.tau0 - st.dt, rtol=1e-15)


def test_expiry_at_source_tau_is_year_fraction_to_the_instant():
    book = _one_option_book(tau0=0.5)
    st = factor_states(book, _snap(B.T_THU, iv={"G-C-95": 0.3}), _snap(B.T_FRI, iv={"G-C-95": 0.31}))
    assert_close(st.tau0, 0.5, rtol=1e-15)
    assert_close(st.tau1, 0.5 - DT, rtol=1e-14)


@pytest.mark.parametrize("bad", ["auto", "option.expiry", "", None])
def test_invalid_tau_source_raises(bad):
    with pytest.raises(ValueError, match="tau_source"):
        factor_states(B.four_leg_book(B.T_THU), *B.four_leg_snapshots(), tau_source=bad)


@pytest.mark.parametrize("bad", ["marks", "", None])
def test_invalid_iv_mode_raises(bad):
    with pytest.raises(ValueError, match="iv"):
        factor_states(B.four_leg_book(B.T_THU), *B.four_leg_snapshots(), iv=bad)


def test_t1_not_after_t0_raises():
    s0, s1 = B.four_leg_snapshots()
    with pytest.raises(ValueError, match="t1 must be after t0"):
        factor_states(B.four_leg_book(B.T_THU), s1, s0)
    with pytest.raises(ValueError, match="t1 must be after t0"):
        factor_states(B.four_leg_book(B.T_THU), s0, s0)


def test_option_expired_at_or_before_t0_raises():
    book = _one_option_book(tau0=0.5, as_of=B.T_THU)
    late0 = _snap(B.instant_after(B.T_THU, 0.5), iv={"G-C-95": 0.3})
    late1 = _snap(B.instant_after(B.T_THU, 0.6), iv={"G-C-95": 0.3})
    with pytest.raises(ValueError, match="G1"):
        factor_states(book, late0, late1)


def test_rows_with_tau1_nonpositive_are_returned_without_t1_iv_or_mark():
    # an option expiring between t0 and t1: no IV and no mark at t1 is not an error (the caller
    # routes it to the expiry bucket, contract §9.3); sigma1 is NaN and no IV flag is set.
    book = _one_option_book(tau0=0.5 * DT)
    s0 = _snap(B.T_THU, iv={"G-C-95": 0.3},
               marks={"G-C-95": O.price(100.0, 95.0, 0.5 * DT, 0.05, 0.3, 0.02, "call")})
    s1 = _snap(B.T_FRI)
    for iv in ("snapshot", "self_consistent"):
        st = factor_states(book, s0, s1, iv=iv)
        assert st.tau1[0] < 0.0
        assert np.isnan(st.sigma1[0]) and np.isnan(st.mark1[0])
        assert not (st.iv_failed1.any() or st.iv_from_mark1.any())
        assert st.iv_codes1[0] == ""
    st = factor_states(book, s0, s1, need_marks=True)     # t1 mark not needed for an expiring row
    assert np.isnan(st.mark1[0])


def test_events_book_with_an_option_expiring_exactly_at_t1():
    ev = B.events_case()
    st = factor_states(ev.book0, ev.snap0, ev.snap1)
    i = ev.book0.position_id.tolist().index("EV-EXP")
    assert abs(st.tau1[i]) <= 1e-15
    assert np.isfinite(st.tau0).sum() == ev.book0.n - 1


# --------------------------------------------------------------------------------------------- #
# missing inputs (L10: raise naming ids)
# --------------------------------------------------------------------------------------------- #
def test_missing_spot_raises_naming_the_underlying():
    book = _one_option_book()
    s0 = _snap(B.T_THU, iv={"G-C-95": 0.3})
    s1 = _snap(B.T_FRI, iv={"G-C-95": 0.3}, und="OTHER")
    with pytest.raises(ValueError, match="'G'"):
        factor_states(book, s0, s1)


def test_missing_q_raises_for_option_rows_only():
    book = _one_option_book()
    s0 = MarketSnapshot(B.T_THU, {"G": 100.0}, 0.05, implied_vol={"G-C-95": 0.3})
    s1 = _snap(B.T_FRI, iv={"G-C-95": 0.3})
    with pytest.raises(ValueError, match="div_yield"):
        factor_states(book, s0, s1)
    eq = Book.from_arrays(position_id=["E1"], instrument_id=["E-SH"], underlying_id="E", quantity=10.0,
                          as_of=B.T_THU, kind="equity", right="", strike=np.nan, expiry=np.nan)
    st = factor_states(eq, MarketSnapshot(B.T_THU, {"E": 50.0}, 0.05),
                       MarketSnapshot(B.T_FRI, {"E": 51.0}, 0.05))
    assert_close(st.S1 - st.S0, 1.0, rtol=1e-14)
    assert np.isnan(st.q0[0])


def test_borrow_adds_to_q():
    book = _one_option_book()
    st = factor_states(book, _snap(B.T_THU, iv={"G-C-95": 0.3}, borrow={"G": 0.004}),
                       _snap(B.T_FRI, iv={"G-C-95": 0.3}))
    assert_close(st.q0, 0.024, rtol=1e-14)
    assert_close(st.q1, 0.02, rtol=1e-15)


def test_need_marks_requires_marks_at_both_dates():
    book = _one_option_book()
    s0 = _snap(B.T_THU, iv={"G-C-95": 0.3}, marks={"G-C-95": 10.0})
    s1 = _snap(B.T_FRI, iv={"G-C-95": 0.3})
    st = factor_states(book, s0, s1)                    # marks optional by default -> NaN
    assert_close(st.mark0, 10.0, rtol=1e-15)
    assert np.isnan(st.mark1[0])
    with pytest.raises(ValueError, match="G-C-95"):
        factor_states(book, s0, s1, need_marks=True)
    with pytest.raises(ValueError, match="G-C-95"):
        factor_states(book, s1, _snap(B.T_MON, iv={"G-C-95": 0.3}, marks={"G-C-95": 9.0}),
                      need_marks=True)


def test_missing_iv_of_a_bs_european_row_is_solved_from_the_mark_A4():
    book = _one_option_book()
    mark1 = O.price(101.0, 95.0, 0.5 - DT, 0.05, 0.31, 0.02, "call")
    s0 = _snap(B.T_THU, iv={"G-C-95": 0.3})
    s1 = _snap(B.T_FRI, S=101.0, marks={"G-C-95": mark1})
    st = factor_states(book, s0, s1)
    ref = O.implied_vol(mark1, 101.0, 95.0, st.tau1[0], 0.05, 0.02, "call")
    assert_close(st.sigma1, ref, rtol=1e-10)
    assert_close(st.sigma1, 0.31, rtol=1e-9)
    assert st.iv_from_mark1.tolist() == [True] and not st.iv_from_mark0.any()
    assert st.iv_codes1.tolist() == ["ok"] and st.iv_codes0.tolist() == [""]
    assert not st.iv_failed1.any()
    # a stored NaN IV is missing too
    st2 = factor_states(book, s0, _snap(B.T_FRI, S=101.0, iv={"G-C-95": np.nan},
                                        marks={"G-C-95": mark1}))
    assert_close(st2.sigma1, ref, rtol=1e-10)
    assert st2.iv_from_mark1[0]
    # the t0 side works the same way
    mark0 = O.price(100.0, 95.0, 0.5, 0.05, 0.3, 0.02, "call")
    st3 = factor_states(book, _snap(B.T_THU, marks={"G-C-95": mark0}), _snap(B.T_FRI, iv={"G-C-95": 0.3}))
    assert_close(st3.sigma0, 0.3, rtol=1e-9)
    assert st3.iv_from_mark0[0] and not st3.iv_from_mark1[0]


def test_missing_iv_without_a_mark_raises_naming_the_id():
    book = _one_option_book()
    with pytest.raises(ValueError, match="G-C-95"):
        factor_states(book, _snap(B.T_THU, iv={"G-C-95": 0.3}), _snap(B.T_FRI))


def test_missing_iv_of_an_american_row_raises():
    book = _one_option_book(style="american", right="put")
    pol = PricingPolicy(american=PricerSpec("binomial", {"steps": 101}))
    mark = 5.0
    with pytest.raises(ValueError, match="G-C-95"):
        factor_states(book, _snap(B.T_THU, iv={"G-C-95": 0.3}),
                      _snap(B.T_FRI, marks={"G-C-95": mark}), policy=pol)


def test_failed_iv_solve_from_mark_sets_iv_failed_never_zero():
    book = _one_option_book(K=80.0)
    s0 = _snap(B.T_THU, iv={"G-C-95": 0.3})
    below = 0.5 * (100.0 * np.exp(-0.02 * (0.5 - DT)) - 80.0 * np.exp(-0.05 * (0.5 - DT)))
    st = factor_states(book, s0, _snap(B.T_FRI, marks={"G-C-95": below}))
    assert np.isnan(st.sigma1[0])
    assert st.iv_failed1[0] and st.iv_from_mark1[0] and not st.iv_failed0[0]
    assert st.iv_codes1[0] == "below_lower_bound"


def test_nan_iv_on_a_row_that_cannot_be_solved_is_flagged_failed():
    book = _one_option_book(style="american", right="put")
    pol = PricingPolicy(american=PricerSpec("binomial", {"steps": 101}))
    st = factor_states(book, _snap(B.T_THU, iv={"G-C-95": 0.3}),
                       _snap(B.T_FRI, iv={"G-C-95": np.nan}), policy=pol)
    assert np.isnan(st.sigma1[0]) and st.iv_failed1[0] and not st.iv_from_mark1[0]
    assert st.iv_codes1[0] != "" and st.iv_codes0[0] == ""


# --------------------------------------------------------------------------------------------- #
# model-parameter vol states (L4a)
# --------------------------------------------------------------------------------------------- #
def test_model_parameter_rows_are_frozen_and_never_read_snapshot_ivs():
    book = _mixed_book()
    st = factor_states(book, *_mixed_snaps(), policy=_mixed_policy())
    assert st.vol_basis.tolist() == ["bs_iv", "bs_iv", "model:merton:sigma", "model:heston:sqrt_v0", ""]
    assert st.model_state_frozen.tolist() == [False, False, True, True, False]
    assert_close(st.sigma0[2], B.MERTON_PARAMS["sigma"], rtol=1e-15)
    assert_close(st.sigma0[3], np.sqrt(B.HESTON_PARAMS["v0"]), rtol=1e-15)
    np.testing.assert_array_equal(st.sigma0[2:4], st.sigma1[2:4])
    assert_close(st.moves()["dsigma"][2:4], 0.0, atol=1e-300)
    assert_close(st.sigma0[:2], [0.2, 0.21], rtol=1e-15)
    assert_close(st.sigma1[:2], [0.21, 0.22], rtol=1e-15)
    # snapshot IVs of model rows are never read: removing them changes nothing, raises nothing
    s0, s1 = _mixed_snaps()
    strip = {k: v for k, v in s0.implied_vol.items() if k in ("M-BS", "M-AM")}
    strip1 = {k: v for k, v in s1.implied_vol.items() if k in ("M-BS", "M-AM")}
    s0b = MarketSnapshot(s0.as_of, s0.spot, s0.rate, div_yield=s0.div_yield, implied_vol=strip)
    s1b = MarketSnapshot(s1.as_of, s1.spot, s1.rate, div_yield=s1.div_yield, implied_vol=strip1)
    st2 = factor_states(book, s0b, s1b, policy=_mixed_policy())
    np.testing.assert_array_equal(st2.sigma0[2:4], st.sigma0[2:4])


# --------------------------------------------------------------------------------------------- #
# self-consistent mode (SPEC §3.7)
# --------------------------------------------------------------------------------------------- #
def test_self_consistent_mode_solves_bs_european_rows_and_flags_the_others():
    book = _mixed_book()
    s0, s1 = _mixed_snaps()
    tau0, tau1 = 0.5, 0.5 - DT
    m0 = O.price(100.0, 100.0, tau0, 0.03, 0.25, 0.01, "call")
    m1 = O.price(101.0, 100.0, tau1, 0.031, 0.26, 0.011, "call")
    s0 = dataclasses.replace(s0, option_mark={"M-BS": m0, "M-AM": 3.0})
    s1 = dataclasses.replace(s1, option_mark={"M-BS": m1, "M-AM": 2.9})
    st = factor_states(book, s0, s1, policy=_mixed_policy(), iv="self_consistent")
    assert st.iv_source == "self_consistent"
    assert_close(st.sigma0[0], 0.25, rtol=1e-9)
    assert_close(st.sigma1[0], 0.26, rtol=1e-9)
    assert st.iv_codes0[0] == "ok" and st.iv_codes1[0] == "ok"
    # CRR American row keeps the snapshot IV and is flagged
    assert_close(st.sigma0[1], 0.21, rtol=1e-15)
    assert st.iv_not_self_consistent.tolist() == [False, True, False, False, False]
    assert not st.iv_from_mark0.any() and not st.iv_from_mark1.any()
    assert st.model_state_frozen.tolist() == [False, False, True, True, False]


def test_self_consistent_mode_needs_the_marks():
    book = _one_option_book()
    with pytest.raises(ValueError, match="G-C-95"):
        factor_states(book, _snap(B.T_THU, iv={"G-C-95": 0.3}), _snap(B.T_FRI, iv={"G-C-95": 0.3}),
                      iv="self_consistent")


def test_low_vega_solve_sets_iv_ill_posed_with_a_finite_sigma():
    book = _one_option_book(K=130.0, tau0=6.0 * DT)
    tau1 = 5.0 * DT
    m0 = O.price(100.0, 130.0, 6.0 * DT, 0.05, 0.3, 0.02, "call")
    m1 = O.price(100.0, 130.0, tau1, 0.05, 0.3, 0.02, "call")
    st = factor_states(book, _snap(B.T_THU, marks={"G-C-95": m0}), _snap(B.T_FRI, marks={"G-C-95": m1}),
                       iv="self_consistent")
    assert st.iv_codes1[0] == "low_vega" and st.iv_ill_posed[0]
    assert np.isfinite(st.sigma1[0]) and not st.iv_failed1[0]


# --------------------------------------------------------------------------------------------- #
# shapes, select, validation of the dataclass
# --------------------------------------------------------------------------------------------- #
def test_one_position_book_returns_shape_1_arrays():
    st = factor_states(_one_option_book(), _snap(B.T_THU, iv={"G-C-95": 0.3}),
                       _snap(B.T_FRI, iv={"G-C-95": 0.31}))
    for f in dataclasses.fields(st):
        v = getattr(st, f.name)
        if isinstance(v, np.ndarray):
            assert v.shape == (1,), f.name
    assert st.n == 1


def test_select_keeps_rows_consistent():
    book = B.four_leg_book(B.T_THU)
    st = factor_states(book, *B.four_leg_snapshots())
    sub = st.select(np.array([True, False, True, False, True]))
    assert sub.n == 3 and sub.dt == st.dt
    np.testing.assert_array_equal(sub.S1, st.S1[[0, 2, 4]])
    np.testing.assert_array_equal(sub.vol_basis, st.vol_basis[[0, 2, 4]])
    sub2 = st.select([1, 3])
    np.testing.assert_array_equal(sub2.tau1, st.tau1[[1, 3]])
    with pytest.raises(ValueError):
        st.select(np.zeros(5, bool))


def test_arrays_are_read_only():
    st = factor_states(B.four_leg_book(B.T_THU), *B.four_leg_snapshots())
    with pytest.raises(ValueError):
        st.S0[0] = 1.0


def test_factorstates_validates_on_construction():
    st = factor_states(B.four_leg_book(B.T_THU), *B.four_leg_snapshots())
    with pytest.raises(ValueError, match="dt"):
        dataclasses.replace(st, dt=0.0)
    with pytest.raises(ValueError, match="S1"):
        dataclasses.replace(st, S1=st.S1[:3])
    with pytest.raises(ValueError, match="tau_source"):
        dataclasses.replace(st, tau_source="auto")
    with pytest.raises(ValueError, match="iv_failed0"):
        dataclasses.replace(st, iv_failed0=st.S0)
    # a synthetic variant (e.g. a null time factor) is allowed: tau1 = tau0
    st2 = dataclasses.replace(st, tau1=st.tau0)
    assert not st2.moved()["t"].any()


def test_units_and_diagnostics():
    st = factor_states(B.four_leg_book(B.T_THU), *B.four_leg_snapshots())
    for k in ("S0", "tau0", "sigma0", "r0", "q0", "mark0", "dt"):
        assert k in st.units
    assert st.diagnostics["as_of0"] == np.datetime64("2026-11-19T21:00:00", "us")
    assert "source0" in st.diagnostics


def test_position_ids_and_as_of_mismatch_are_recorded():
    """Review R2-F4 / R2-F2: the states carry the book's position ids (kept in step by select) and
    list the rows whose book as_of differs from snap0's (under "roll" their tau0 would be stale)."""
    book = B.hull_book(B.T_THU)
    st = factor_states(book, B.hull_snapshot(B.T_THU), B.hull_snapshot(B.T_FRI), tau_source="roll")
    assert st.position_id.tolist() == book.position_id.tolist()
    assert st.select([1, 0]).position_id.tolist() == book.position_id[[1, 0]].tolist()
    assert st.diagnostics["as_of_mismatch"] == []
    late = B.hull_book(B.T_FRI)                     # built a day after snap0
    st2 = factor_states(late, B.hull_snapshot(B.T_THU), B.hull_snapshot(B.T_MON), tau_source="roll")
    assert st2.diagnostics["as_of_mismatch"] == late.position_id.tolist()
