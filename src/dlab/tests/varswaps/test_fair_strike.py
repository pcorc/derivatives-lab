"""Tests for ``dlab.varswaps.fair_strike`` (Phase 5 contract §4.4, §4.6; decisions V5, V7, V8, V10).

The fair strike wraps the single MFIV implementation of ``dlab.measures`` (``mfiv_from_prices`` /
``mfiv_term_structure``) with the one x1e4 adapter (ERRATA VS-13) and the basis reconciliation of
the calendar-year strip to the realized session basis (ERRATA VS-04, VS-12):

    var_points = 1e4 sigma^2_MF tau_cal A / N_rem,   basis_ratio = tau_cal A / N_rem.

Goldens: ``_p5_oracle`` G08 (sigma^2_strip .04, tau_cal 30/365, N_rem 21, A 252 -> 394.5205479452
var pts, 19.8625413265 vol pts, -1.369863% vs the naive 400, inverse mismatch +1.388889%), G12 /
G17 / G18 (strip values, flat-edge truncation and the fixed-forward monotonicity step on market
G11), the oracle CBOE strip ``bs_strip`` / ``strip`` and ``basis_fair_strike_pts``. Wrapper vs
wrapped comparisons are wiring tests (``test_wiring_*``), each paired with an oracle value check.

Sources: SPEC_variance_swaps §3.3, §3.4, §6.3, §9; catalog VS.C04, VS.C06; ERRATA VS-04, VS-12,
VS-13, VS-14, VS-18, HP-09; contract §0.3 V5, V7, V8, V10, §0.5, §3.4 (parity-gate "raise"
clause), §4.4, §4.6.
"""
from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from types import MappingProxyType

import numpy as np
import pytest

from dlab import measures
from dlab.data import synthetic
from dlab.data.schemas import OptionChainSnapshot
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close
from dlab.varswaps import fair_strike as fs_mod
from dlab.varswaps.conventions import VarSwapTerms, expected_observations
from dlab.varswaps.fair_strike import (
    FairStrike, fair_strike_from_chain, fair_strike_from_mfiv, fair_strike_from_prices,
)
from dlab.varswaps.mtm import mark_variance_swap

S, T, R, Q, SIG = (O.G11[k] for k in ("S", "T", "r", "q", "sigma"))
F_G11 = O.GOLDENS["G11"].values["F"]
DF_G11 = math.exp(-R * T)
G8 = O.GOLDENS["G08"].values
G12 = O.GOLDENS["G12"].values
G17 = O.GOLDENS["G17"].values
G18 = O.GOLDENS["G18"].values
A = 252
N_HALF = 126                         # tau_cal .5 x A 252 / N_rem 126 = basis ratio 1 exactly
NUMERIC_FIELDS = ("variance_decimal", "var_points_strip", "var_points", "vol_points", "tau_cal",
                  "A", "N_rem", "basis_ratio")


def _bs_legs(K, T_=T):
    """Oracle BS call and put prices (market G11) at strikes K and tenor T_."""
    K = np.asarray(K, float)
    return O.bs(S, K, T_, R, SIG, Q, "call"), O.bs(S, K, T_, R, SIG, Q, "put")


def _grid(lo, hi, dK):
    return np.arange(lo, hi, dK)


def _chain_legs(chain, tau, K):
    """(call mids, put mids) of ``chain`` at expiry ``tau`` for strikes K (in K's order)."""
    out = []
    for right in ("call", "put"):
        m = (chain.tau == tau) & (chain.right == right)
        lookup = dict(zip(chain.K[m].tolist(), chain.mid[m].tolist()))
        out.append(np.array([lookup[k] for k in np.asarray(K, float).tolist()]))
    return out


def _rebuild(chain, **arrays):
    fields = dict(tau=chain.tau, K=chain.K, right=chain.right, bid=chain.bid, ask=chain.ask,
                  mid=chain.mid)
    fields.update(arrays)
    return OptionChainSnapshot(chain.asof, chain.underlying, chain.S, fields["tau"], fields["K"],
                               fields["right"], fields["bid"], fields["ask"], r=chain.r, q=chain.q,
                               mid=fields["mid"], F=chain.F, style=chain.style)


def _same_fair(a: FairStrike, b: FairStrike, rtol=1e-14):
    for name in ("variance_decimal", "var_points_strip", "var_points", "vol_points", "tau_cal",
                 "basis_ratio"):
        assert_close(getattr(a, name), getattr(b, name), rtol=rtol, label=name)
    assert a.A == b.A and a.N_rem == b.N_rem
    assert a.measure == b.measure


def _planted(implied_variance, T_):
    """An MFIVResult with planted ``implied_variance`` and ``T`` (synthetic-recovery input built
    with the code under test; the planted value is the golden)."""
    K = _grid(80.0, 125.0, 5.0)
    C, P = _bs_legs(K)
    base = measures.mfiv_from_prices(K, C, P, T=T, F=F_G11, DF=DF_G11)
    return dataclasses.replace(base, implied_variance=implied_variance, T=T_)


# --------------------------------------------------------------------------------------------- #
# the x1e4 adapter and the basis reconciliation
# --------------------------------------------------------------------------------------------- #
def test_wiring_from_mfiv_is_the_1e4_adapter():
    """Wiring (contract §4.6 'Fair-strike adapter'): var_points_strip = 1e4 x the measures output
    (rtol 1e-14); variance_decimal, tau_cal and the label pass through; the MFIVResult is kept."""
    K = _grid(50.0, 200.0, 5.0)
    C, P = _bs_legs(K)
    m = measures.mfiv_from_prices(K, C, P, T=T, F=F_G11, DF=DF_G11)
    fs = fair_strike_from_mfiv(m, N_rem=N_HALF)
    assert_close(fs.var_points_strip, O.VAR_PTS * m.implied_variance, rtol=1e-14, label="x1e4")
    assert_close(fs.variance_decimal, m.implied_variance, rtol=1e-15)
    assert_close(fs.tau_cal, m.T, rtol=1e-15)
    assert fs.mfiv is m
    assert fs.measure == m.measures["implied_variance"][0] == "Q-model-free"
    assert fs.A == A and fs.N_rem == N_HALF
    assert_close(fs.basis_ratio, 1.0, rtol=1e-15)
    assert_close(fs.var_points, fs.var_points_strip, rtol=1e-15)


@pytest.mark.replication
def test_fair_strike_from_prices_matches_oracle_strip_g12():
    """Exact replication of the oracle CBOE strip (G12, market G11, arange(50, 200, 5)): the
    adapter output is 1e4 x 0.04085333182285992 var pts (rtol 1e-10, cross-implementation)."""
    K = _grid(50.0, 200.0, 5.0)
    C, P = _bs_legs(K)
    fs = fair_strike_from_prices(K, C, P, T_cal=T, F=F_G11, DF=DF_G11, N_rem=N_HALF)
    golden = G12[(50.0, 200.0, 5.0)]
    assert_close(fs.var_points_strip, O.VAR_PTS * golden, rtol=1e-10, label="G12 x 1e4")
    assert_close(fs.variance_decimal, golden, rtol=1e-10)
    assert_close(fs.var_points, O.basis_fair_strike_pts(golden, T, N_HALF, A=A), rtol=1e-10)
    assert_close(fs.vol_points, math.sqrt(O.VAR_PTS * golden), rtol=1e-10)


@pytest.mark.replication
def test_basis_reconciliation_g08():
    """Exact replication of G08 (VS-04, VS-12): sigma^2_strip .04, tau_cal 30/365, N_rem 21,
    A 252 -> 394.5205479452 var pts (19.8625413265 vol pts); -1.369863% vs the naive 400; the
    inverse mismatch (21/252)/(30/365) - 1 = +1.388889% (rtol 1e-12)."""
    tau = 30.0 / 365.0
    fs = fair_strike_from_mfiv(_planted(0.04, tau), N_rem=21, A=A)
    assert_close(fs.var_points, G8["basis_var_pts"], rtol=1e-12, label="G08 var pts")
    assert_close(fs.vol_points, G8["basis_vol_pts"], rtol=1e-12, label="G08 vol pts")
    assert_close(fs.var_points, O.basis_fair_strike_pts(0.04, tau, 21, A=A), rtol=1e-14)
    assert_close(fs.var_points_strip, 400.0, rtol=1e-15)
    assert_close(fs.variance_decimal, 0.04, rtol=1e-15)
    assert_close(fs.basis_ratio, tau * 252 / 21, rtol=1e-15)
    assert_close(fs.tau_cal, tau, rtol=1e-15)
    d = fs.diagnostics
    assert_close(d["naive_relative_difference"], G8["vs_naive"], rtol=1e-12)
    assert_close(d["naive_relative_difference"], -0.01369863013698630, rtol=1e-12)
    assert_close(d["inverse_mismatch"], G8["inverse_mismatch"], rtol=1e-12)
    assert_close(d["inverse_mismatch"], 0.01388888888888889, rtol=1e-12)
    assert "basis_ratio_unusual" not in d["flags"]


def test_realized_basis_strike_depends_only_on_total_variance():
    """VS-12 asymmetric check: the same option prices stripped with the calendar tenor 30/365 and
    with the session tenor 21/252 give the same realized-basis strike (the strip's 2/T cancels:
    var_points = 1e4 (sigma^2 T) A / N_rem), while the per-year strip values differ by the tenor
    ratio. On the session tenor the basis ratio is 1, so var_points = var_points_strip."""
    tau_cal, tau_ses = 30.0 / 365.0, 21.0 / 252.0
    K = _grid(80.0, 125.0, 1.0)
    C, P = _bs_legs(K, tau_cal)
    F = S * math.exp((R - Q) * tau_cal)
    DF = math.exp(-R * tau_cal)
    cal = fair_strike_from_prices(K, C, P, T_cal=tau_cal, F=F, DF=DF, N_rem=21)
    ses = fair_strike_from_prices(K, C, P, T_cal=tau_ses, F=F, DF=DF, N_rem=21)
    assert_close(cal.var_points, ses.var_points, rtol=1e-13, label="realized basis invariant")
    assert_close(cal.variance_decimal * tau_cal, ses.variance_decimal * tau_ses, rtol=1e-13)
    assert_close(ses.basis_ratio, 1.0, rtol=1e-15)
    assert_close(ses.var_points, ses.var_points_strip, rtol=1e-15)
    # oracle: the strip on the calendar tenor, converted to the realized basis
    ref = O.strip(K, C, P, F, tau_cal, DF=DF)[0]
    assert_close(cal.var_points, O.basis_fair_strike_pts(ref, tau_cal, 21, A=A), rtol=1e-10)
    # naive (calendar) strike overstates the realized-basis strike here: ratio < 1
    assert cal.var_points < cal.var_points_strip


def test_holiday_list_sets_n_rem_and_scales_the_strike():
    """V10: N_rem = expected_observations(start, end, holidays) (session closes in (start, end]);
    a holiday removes one session and scales the realized-basis strike by 21/20 exactly."""
    start, end = "2026-01-02", "2026-02-02"
    n21 = expected_observations(start, end)
    n20 = expected_observations(start, end, ["2026-01-19"])
    assert n21 == int(np.busday_count("2026-01-03", "2026-02-03")) == 21
    assert n20 == 20
    tau = 31.0 / 365.0
    m = _planted(0.0425, tau)
    f21 = fair_strike_from_mfiv(m, N_rem=n21)
    f20 = fair_strike_from_mfiv(m, N_rem=n20)
    assert_close(f20.var_points / f21.var_points, 21.0 / 20.0, rtol=1e-14)
    assert_close(f20.var_points, O.basis_fair_strike_pts(0.0425, tau, 20), rtol=1e-14)
    assert_close(f20.var_points_strip, f21.var_points_strip, rtol=1e-15)


def test_flat_vol_convergence_two_sided():
    """Spec §6.3 / §9 acceptance (two-sided per VS-14): on flat-vol BS chains the fair strike tends
    to sigma^2 = 400 var pts (20 vol pts) as the grid densifies and widens; each value is the
    oracle strip x 1e4 (G12, rtol 1e-10). Coarse spacing biases HIGH (+8.5 var pts at dK 5)."""
    grids = ((50.0, 200.0, 5.0), (20.0, 400.0, 0.5), (1.0, 1000.0, 0.1))
    errs = []
    for g in grids:
        K = _grid(*g)
        C, P = _bs_legs(K)
        fs = fair_strike_from_prices(K, C, P, T_cal=T, F=F_G11, DF=DF_G11, N_rem=N_HALF)
        assert_close(fs.var_points_strip, O.VAR_PTS * G12[g], rtol=1e-10, label=str(g))
        assert_close(fs.vol_points, math.sqrt(O.VAR_PTS * G12[g]), rtol=1e-10)
        errs.append(fs.var_points - O.VAR_PTS * SIG**2)
    assert errs[0] > 0.0                                       # dK 5 biases high (VS-14)
    assert abs(errs[0]) > abs(errs[1]) > abs(errs[2])
    assert abs(errs[2]) < 5e-3                                  # 400.0032 var pts (G12 x 1e4)
    assert_close(fs.vol_points, O.VOL_PTS * SIG, rtol=1e-5)


def test_monotone_in_an_otm_price_at_fixed_forward_g18():
    """VS-18 (catalog VS.C04 acceptance): with F exogenous, raising the put at 80 by 0.01 raises the
    fair strike by 1e4 x 1.602055e-5 var pts on the strip basis (G18, rtol 1e-9), times the basis
    ratio on the realized basis."""
    K = _grid(50.0, 200.0, 2.5)
    C, P = _bs_legs(K)
    P2 = P.copy()
    P2[K == 80.0] += 0.01
    tau, n_rem = T, 120
    a = fair_strike_from_prices(K, C, P, T_cal=tau, F=F_G11, DF=DF_G11, N_rem=n_rem)
    b = fair_strike_from_prices(K, C, P2, T_cal=tau, F=F_G11, DF=DF_G11, N_rem=n_rem)
    step = O.VAR_PTS * G18["delta_sigma2"]
    assert_close(b.var_points_strip - a.var_points_strip, step, rtol=1e-9, label="G18 strip")
    assert_close(b.var_points - a.var_points, step * tau * A / n_rem, rtol=1e-9, label="G18 basis")
    assert b.vol_points > a.vol_points


# --------------------------------------------------------------------------------------------- #
# chain path
# --------------------------------------------------------------------------------------------- #
def test_wiring_chain_equals_prices_path_and_oracle():
    """Wiring: ``fair_strike_from_chain`` on a noise-free ``bs_chain`` (three expiries, tau .5
    selected) equals ``fair_strike_from_prices`` on the same mids with the snapshot's F and DF
    (rtol 1e-14); oracle: the realized-basis strike equals ``basis_fair_strike_pts`` of the oracle
    strip on its own BS prices (rtol 1e-10)."""
    K = _grid(50.0, 200.0, 2.5)
    chain = synthetic.bs_chain(S, R, Q, SIG, [0.25, T, 1.0], K)
    fs = fair_strike_from_chain(chain, tau=T, N_rem=120)
    rows = chain.tau == T
    F, DF = float(chain.forward()[rows][0]), float(chain.discount_factor()[rows][0])
    C, P = _chain_legs(chain, T, K)
    ref = fair_strike_from_prices(K, C, P, T_cal=T, F=F, DF=DF, N_rem=120)
    _same_fair(fs, ref)
    assert_close(fs.mfiv.strikes, K, rtol=1e-15)
    assert fs.mfiv.forward_source == "snapshot"
    golden = O.bs_strip(K, S, T, R, Q, SIG)[0]
    assert_close(fs.var_points, O.basis_fair_strike_pts(golden, T, 120, A=A), rtol=1e-10)
    d = fs.diagnostics
    assert d["source"] == "chain"
    assert_close(d["tau"], T, rtol=1e-15)
    assert d["chain"]["parity_n_breach"] == 0 and d["chain"]["parity_n_pairs"] == K.size
    assert d["chain"]["n_zero_bid_excluded"] == {"put": 0, "call": 0}
    assert d["chain_settings"]["parity_gate"] == "flag"
    assert d["snapshot_asof"] == str(chain.asof) and d["underlying"] == chain.underlying


def test_chain_pipeline_to_an_at_the_money_mark_v0_is_zero():
    """Point-in-time pipeline: a 31-day chain at the synthetic asof (2026-01-02) expiring
    2026-02-02, N_rem from the session calendar (21), fair strike -> VarSwapTerms struck at it ->
    ``mark_variance_swap`` at n_t = 0 is worth 0 (spec §9 'V_0 = 0 at fair strike'), with the
    remaining leg labelled with the fair strike's measure."""
    tau = 31.0 / 365.0
    chain = synthetic.bs_chain(S, R, Q, SIG, [tau], _grid(70.0, 130.0, 1.0))
    n_rem = expected_observations("2026-01-02", "2026-02-02")
    fs = fair_strike_from_chain(chain, tau=tau, N_rem=n_rem)
    golden = O.bs_strip(_grid(70.0, 130.0, 1.0), S, tau, R, Q, SIG)[0]
    assert_close(fs.var_points, O.basis_fair_strike_pts(golden, tau, n_rem, A=A), rtol=1e-10)
    terms = VarSwapTerms(strike_vol_pts=fs.vol_points, notional_vega=100_000.0, N_exp=n_rem)
    DF = math.exp(-R * tau)
    mark = mark_variance_swap(terms, realized_elapsed=0.0, n_elapsed=0,
                              fair_var_pts_remaining=fs.var_points, discount=DF,
                              fair_measure=fs.measure)
    assert_close(mark.value, 0.0, atol=1e-9 * terms.N_var, label="V_0 at the fair strike")
    assert mark.measures["remaining_leg"] == (fs.measure,)


def test_chain_american_guard():
    """Contract §4.6: an American snapshot raises ValueError naming allow_american; with
    allow_american=True the strip runs and the flag american_quotes_european_strip is carried."""
    chain = synthetic.bs_chain(S, R, Q, SIG, [T], _grid(60.0, 150.0, 5.0))
    am = dataclasses.replace(chain, style="american")
    with pytest.raises(ValueError, match="allow_american"):
        fair_strike_from_chain(am, tau=T, N_rem=N_HALF)
    fs = fair_strike_from_chain(am, tau=T, N_rem=N_HALF, allow_american=True)
    assert "american_quotes_european_strip" in fs.diagnostics["flags"]
    eu = fair_strike_from_chain(chain, tau=T, N_rem=N_HALF)
    assert "american_quotes_european_strip" not in eu.diagnostics["flags"]
    assert_close(fs.var_points, eu.var_points, rtol=1e-14)
    with pytest.raises(ValueError, match="allow_american"):
        fair_strike_from_chain(am, tau=T, N_rem=N_HALF, allow_american="yes")


def _corrupted(K, bad_K=110.0):
    chain = synthetic.bs_chain(S, R, Q, SIG, [T], K)
    i = (chain.K == bad_K) & (chain.right == "call")
    shift = np.where(i, 0.5, 0.0)
    return _rebuild(chain, bid=chain.bid + shift, ask=chain.ask + shift, mid=chain.mid + shift)


def test_chain_parity_gate_raise_flag_drop():
    """Contract §3.4 parity-gate row, the fair-strike clause: one corrupted call mid (+0.50 at
    K = 110). "raise" -> ValueError naming the status parity_breach; "flag" -> the strike is used
    and the breach is reported; "drop" -> K = 110 is excluded and the result equals the prices
    path without it (wiring)."""
    K = _grid(50.0, 200.0, 2.5)
    bad = _corrupted(K)
    with pytest.raises(ValueError, match="parity_breach"):
        fair_strike_from_chain(bad, tau=T, N_rem=N_HALF, parity_gate="raise")
    flag = fair_strike_from_chain(bad, tau=T, N_rem=N_HALF)
    assert flag.diagnostics["chain"]["parity_n_breach"] == 1
    assert 110.0 in flag.mfiv.strikes
    drop = fair_strike_from_chain(bad, tau=T, N_rem=N_HALF, parity_gate="drop")
    assert 110.0 not in drop.mfiv.strikes
    assert drop.diagnostics["chain"]["parity_n_dropped"] == 1
    keep = K != 110.0
    C, P = _chain_legs(bad, T, K[keep])
    ref = fair_strike_from_prices(K[keep], C, P, T_cal=T, F=float(bad.forward()[0]),
                                  DF=float(bad.discount_factor()[0]), N_rem=N_HALF)
    _same_fair(drop, ref)
    # the corrupted call raises the flagged strike (an OTM call above K0 got dearer)
    assert flag.var_points > drop.var_points


@pytest.mark.parametrize("case, status", [
    ("few", "too_few_strikes"), ("unbracketed", "forward_not_bracketed"), ("empty", "no_quotes"),
])
def test_chain_non_ok_status_raises_naming_it(case, status):
    """Contract §4.4: a non-"ok" expiry status raises ValueError naming the status (the term
    structure itself records NaN plus the status and never raises)."""
    K = {"few": np.array([95.0, 100.0, 105.0]), "unbracketed": _grid(110.0, 150.0, 5.0),
         "empty": _grid(80.0, 125.0, 5.0)}[case]
    chain = synthetic.bs_chain(S, R, Q, SIG, [T], K)
    if case == "empty":
        nan = np.full(chain.n, np.nan)
        chain = _rebuild(chain, bid=nan, ask=nan, mid=nan)
    assert list(measures.mfiv_term_structure(chain).status) == [status]
    with pytest.raises(ValueError, match=status):
        fair_strike_from_chain(chain, tau=T, N_rem=N_HALF)


def test_chain_parity_forward_unavailable_raises_naming_it():
    """forward="parity" on an expiry whose OLS fit has one matched pair: the term-structure status
    is forward_unavailable (NaN there); the fair strike raises naming it."""
    K = _grid(60.0, 150.0, 5.0)
    chain = synthetic.bs_chain(S, R, Q, SIG, [T], K)
    thin = chain.subset(~((chain.right == "put") & (chain.K != 100.0)))
    assert list(measures.mfiv_term_structure(thin, forward="parity").status) == ["forward_unavailable"]
    with pytest.raises(ValueError, match="forward_unavailable"):
        fair_strike_from_chain(thin, tau=T, N_rem=N_HALF, forward="parity")


def test_chain_forward_and_filters_pass_through():
    """The chain keywords reach ``mfiv_term_structure`` unchanged: a float forward, the parity
    forward and a ``filters`` refusal (drop_zero_bid is forced off on the MFIV chain path)."""
    K = _grid(60.0, 150.0, 2.5)
    chain = synthetic.bs_chain(S, R, Q, SIG, [T], K)
    flt = fair_strike_from_chain(chain, tau=T, N_rem=N_HALF, forward=101.0)
    assert flt.mfiv.forward_source == "float"
    assert_close(flt.mfiv.F, 101.0, rtol=1e-15)
    C, P = _chain_legs(chain, T, K)
    ref = fair_strike_from_prices(K, C, P, T_cal=T, F=101.0, DF=float(chain.discount_factor()[0]),
                                  N_rem=N_HALF)
    _same_fair(flt, ref)
    par = fair_strike_from_chain(chain, tau=T, N_rem=N_HALF, forward="parity")
    assert par.mfiv.forward_source == "parity"
    assert_close(par.mfiv.F, F_G11, rtol=1e-10)
    with pytest.raises(ValueError):
        fair_strike_from_chain(chain, tau=T, N_rem=N_HALF, filters={"drop_zero_bid": True})


@pytest.mark.parametrize("tau", [0.3, -0.5, 0.0, math.inf, math.nan, True, None, "0.5", [0.5]])
def test_chain_tau_must_be_an_expiry(tau):
    chain = synthetic.bs_chain(S, R, Q, SIG, [0.25, T], _grid(60.0, 150.0, 5.0))
    with pytest.raises(ValueError, match="tau"):
        fair_strike_from_chain(chain, tau=tau, N_rem=N_HALF)


def test_chain_snapshot_type():
    with pytest.raises(ValueError, match="snapshot"):
        fair_strike_from_chain({"K": [100.0]}, tau=T, N_rem=N_HALF)


# --------------------------------------------------------------------------------------------- #
# labels, NaN and sign policy, result type
# --------------------------------------------------------------------------------------------- #
def test_labels_follow_the_mfiv_implied_variance_label():
    """Contract §0.5: FairStrike.measure is the MFIV implied-variance label: "Q-model-free", or
    "Q-model:bs_flat_edge" with wing_extrapolation="flat_edge_vol", on every route. The extrapolated
    value is the strip minus the flat-edge truncation estimate (oracle G12 - G17, rtol 1e-6)."""
    K = _grid(85.0, 116.0, 1.0)
    C, P = _bs_legs(K)
    plain = fair_strike_from_prices(K, C, P, T_cal=T, F=F_G11, DF=DF_G11, N_rem=N_HALF)
    ext = fair_strike_from_prices(K, C, P, T_cal=T, F=F_G11, DF=DF_G11, N_rem=N_HALF,
                                  wing_extrapolation="flat_edge_vol")
    assert plain.measure == "Q-model-free"
    assert ext.measure == "Q-model:bs_flat_edge"
    assert not hasattr(ext, "measures")
    golden = G12[(85.0, 116.0, 1.0)] - G17[(85.0, 116.0, 1.0)]["flat_edge"]
    assert_close(ext.variance_decimal, golden, rtol=1e-6, label="strip - flat-edge truncation")
    assert_close(ext.variance_decimal, ext.mfiv.strip_variance - ext.mfiv.truncation_estimate,
                 rtol=1e-15)
    assert_close(plain.variance_decimal, G12[(85.0, 116.0, 1.0)], rtol=1e-10)
    chain = synthetic.bs_chain(S, R, Q, SIG, [T], K)
    assert fair_strike_from_chain(chain, tau=T, N_rem=N_HALF).measure == "Q-model-free"
    assert fair_strike_from_chain(chain, tau=T, N_rem=N_HALF,
                                  wing_extrapolation="flat_edge_vol").measure == "Q-model:bs_flat_edge"
    assert fair_strike_from_mfiv(ext.mfiv, N_rem=N_HALF).measure == "Q-model:bs_flat_edge"


def test_nan_price_propagates_without_raising():
    """L10: a NaN selected price gives the MFIV status nan_in_strip; the fair strike is NaN (var
    and vol points) with that reason, not an exception and not a plausible number."""
    K = _grid(80.0, 125.0, 2.5)
    C, P = _bs_legs(K)
    C[K == 115.0] = np.nan
    fs = fair_strike_from_prices(K, C, P, T_cal=T, F=F_G11, DF=DF_G11, N_rem=N_HALF)
    assert math.isnan(fs.var_points) and math.isnan(fs.vol_points)
    assert math.isnan(fs.var_points_strip) and math.isnan(fs.variance_decimal)
    assert fs.diagnostics["mfiv_status"] == "nan_in_strip"
    assert "nan_in_strip" in fs.diagnostics["reason"]
    assert "fair_variance_nan" in fs.diagnostics["flags"]
    assert fs.measure == "Q-model-free"


def test_negative_fair_variance_keeps_the_sign_and_gives_nan_vol():
    """A negative strip (possible on a coarse, badly centred grid) stays signed in var pts with
    flag negative_fair_variance; its square root is NaN with a reason (never 0 or abs)."""
    fs = fair_strike_from_mfiv(_planted(-1e-4, T), N_rem=N_HALF)
    assert_close(fs.var_points, -1.0, rtol=1e-14)
    assert math.isnan(fs.vol_points)
    assert "negative_fair_variance" in fs.diagnostics["flags"]
    assert "negative" in fs.diagnostics["reason"]


def test_basis_ratio_unusual_flag():
    """A tenor in days (T_cal 30 with N_rem 21: ratio 360) is flagged basis_ratio_unusual; the
    flag is a diagnostic only (the realized-basis strike is unchanged because the strip's 2/T
    cancels); ordinary ratios (21 sessions in 30 days; Fri -> Tue over a holiday) are not."""
    m_days = _planted(0.04 * (30.0 / 365.0) / 30.0, 30.0)
    m_years = _planted(0.04, 30.0 / 365.0)
    days = fair_strike_from_mfiv(m_days, N_rem=21)
    years = fair_strike_from_mfiv(m_years, N_rem=21)
    assert "basis_ratio_unusual" in days.diagnostics["flags"]
    assert "basis_ratio_unusual" not in years.diagnostics["flags"]
    assert_close(days.var_points, years.var_points, rtol=1e-13)
    weekend = fair_strike_from_mfiv(_planted(0.04, 4.0 / 365.0), N_rem=1)
    assert "basis_ratio_unusual" not in weekend.diagnostics["flags"]


def test_diagnostics_content():
    """Catalog VS.C04 outputs: K0, strike range, edge shares; the assumption text (weekend and
    holiday variance carried by the next session); the strip errors converted to realized-basis
    var pts with their labels (wiring on the MFIV fields)."""
    K = _grid(60.0, 160.0, 2.0)
    C, P = _bs_legs(K)
    fs = fair_strike_from_prices(K, C, P, T_cal=T, F=F_G11, DF=DF_G11, N_rem=120)
    d, m = fs.diagnostics, fs.mfiv
    assert d["source"] == "prices"
    assert_close(d["K0"], m.K0, rtol=1e-15)
    assert_close(d["K0"], 100.0, rtol=1e-15)
    assert_close(d["strike_min"], 60.0, rtol=1e-15)
    assert_close(d["strike_max"], 158.0, rtol=1e-15)
    assert d["n_strikes"] == K.size
    for k in ("coverage_lo", "coverage_hi", "edge_share_lo", "edge_share_hi", "F", "DF"):
        assert_close(d[k], getattr(m, k), rtol=1e-15, label=k)
    assert "weekend" in d["assumption"] and "holiday" in d["assumption"]
    err = d["error_var_points"]
    assert_close(err["truncation"], O.VAR_PTS * m.truncation_estimate * fs.basis_ratio, rtol=1e-14)
    assert_close(err["discretization"], O.VAR_PTS * m.discretization_estimate * fs.basis_ratio,
                 rtol=1e-14)
    assert d["error_measures"] == {"truncation": "Q-model:bs_flat_edge",
                                   "discretization": "Q-model-free"}
    # oracle: the flat-edge truncation and Richardson estimates of G17 on this grid
    g = G17[(60.0, 160.0, 2.0)]
    assert_close(err["truncation"], O.VAR_PTS * g["flat_edge"] * fs.basis_ratio, rtol=1e-6)
    assert_close(err["discretization"], O.VAR_PTS * g["richardson"] * fs.basis_ratio, rtol=1e-6)
    assert d["reason"] is None


def test_result_type_contract():
    """FairStrike: frozen, kw_only, eq=False (a result type, §0.5); Python floats, int A and N_rem;
    a units entry for every numeric field; one valid ``measure`` and no ``measures``; read-only
    mappings (nested too); flags a tuple."""
    K = _grid(80.0, 125.0, 5.0)
    C, P = _bs_legs(K)
    fs = fair_strike_from_prices(K, C, P, T_cal=T, F=F_G11, DF=DF_G11, N_rem=np.int64(N_HALF),
                                 A=np.int32(A))
    params = FairStrike.__dataclass_params__
    assert params.frozen and not params.eq
    with pytest.raises(dataclasses.FrozenInstanceError):
        fs.var_points = 1.0
    for name in NUMERIC_FIELDS:
        v = getattr(fs, name)
        assert type(v) is (int if name in ("A", "N_rem") else float), (name, type(v))
        assert name in fs.units, name
    assert "mfiv" in fs.units and isinstance(fs.mfiv, measures.MFIVResult)
    assert fs.measure == "Q-model-free"
    assert isinstance(fs.units, MappingProxyType) and isinstance(fs.diagnostics, MappingProxyType)
    assert isinstance(fs.diagnostics["flags"], tuple)
    for v in fs.diagnostics.values():
        if isinstance(v, Mapping):
            assert isinstance(v, MappingProxyType)
    with pytest.raises(TypeError):
        fs.diagnostics["reason"] = "x"
    with pytest.raises(TypeError):
        FairStrike(0.04)                                      # kw_only


def test_wiring_prices_path_delegates_to_measures_once(monkeypatch):
    """V5: the fair strike never re-implements the strip. ``fair_strike_from_prices`` calls
    ``dlab.measures.mfiv_from_prices`` exactly once with T = T_cal and the caller's F, DF and wing
    policy; the chain route calls ``mfiv_term_structure`` for the one selected expiry."""
    assert fs_mod.mfiv_from_prices is measures.mfiv_from_prices
    assert fs_mod.mfiv_term_structure is measures.mfiv_term_structure
    calls = []

    def spy(*args, **kw):
        calls.append(kw)
        return measures.mfiv_from_prices(*args, **kw)

    monkeypatch.setattr(fs_mod, "mfiv_from_prices", spy)
    K = _grid(80.0, 125.0, 5.0)
    C, P = _bs_legs(K)
    fair_strike_from_prices(K, C, P, T_cal=0.25, F=F_G11, DF=DF_G11, N_rem=63,
                            wing_extrapolation="flat_edge_vol")
    assert len(calls) == 1
    kw0 = calls[0]
    assert set(kw0) == {"T", "F", "DF", "wing_extrapolation"}
    assert_close([kw0["T"], kw0["F"], kw0["DF"]], [0.25, F_G11, DF_G11], rtol=1e-15)
    assert kw0["wing_extrapolation"] == "flat_edge_vol"

    ts_calls = []

    def ts_spy(snapshot, **kw):
        ts_calls.append(kw)
        return measures.mfiv_term_structure(snapshot, **kw)

    monkeypatch.setattr(fs_mod, "mfiv_term_structure", ts_spy)
    chain = synthetic.bs_chain(S, R, Q, SIG, [0.25, T], K)
    fair_strike_from_chain(chain, tau=T, N_rem=N_HALF, parity_k=1.5, zero_bid_stop=3)
    assert len(ts_calls) == 1
    kw = ts_calls[0]
    assert_close(np.asarray(kw["taus"], float), [T], rtol=1e-15)
    assert_close(kw["parity_k"], 1.5, rtol=1e-15)
    assert kw["zero_bid_stop"] == 3


def test_frozen_signatures():
    """Contract §4.4 signatures (frozen; later additions may only append keyword-only arguments)."""
    import inspect

    from dlab.varswaps.conventions import DEFAULT_ANNUALIZATION

    P_, K_ = inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY
    E = inspect.Parameter.empty
    expected = {
        fair_strike_from_mfiv: [("mfiv", P_, E), ("N_rem", K_, E), ("A", K_, DEFAULT_ANNUALIZATION)],
        fair_strike_from_prices: [
            ("K", P_, E), ("call_prices", P_, E), ("put_prices", P_, None), ("T_cal", K_, E),
            ("F", K_, E), ("DF", K_, E), ("N_rem", K_, E), ("A", K_, DEFAULT_ANNUALIZATION),
            ("wing_extrapolation", K_, "none")],
        fair_strike_from_chain: [
            ("snapshot", P_, E), ("tau", K_, E), ("N_rem", K_, E), ("A", K_, DEFAULT_ANNUALIZATION),
            ("forward", K_, "snapshot"), ("filters", K_, None), ("zero_bid_stop", K_, 2),
            ("wing_extrapolation", K_, "none"), ("allow_american", K_, False),
            ("parity_gate", K_, "flag"), ("parity_k", K_, 1.0), ("max_rel_spread", K_, None)],
    }
    for fn, params in expected.items():
        got = [(p.name, p.kind, p.default) for p in inspect.signature(fn).parameters.values()]
        assert [(n, k) for n, k, _ in got] == [(n, k) for n, k, _ in params], fn.__name__
        for (n, _, d), (_, _, d_exp) in zip(got, params):
            assert type(d) is type(d_exp), (fn.__name__, n, d)
            if isinstance(d_exp, float):
                assert_close(d, d_exp, rtol=1e-15, label=f"{fn.__name__}.{n}")
            else:
                assert d is d_exp or d == d_exp, (fn.__name__, n, d)
    assert [f.name for f in dataclasses.fields(FairStrike)] == [
        "variance_decimal", "var_points_strip", "var_points", "vol_points", "tau_cal", "A", "N_rem",
        "basis_ratio", "mfiv", "measure", "units", "diagnostics"]


# --------------------------------------------------------------------------------------------- #
# input policy
# --------------------------------------------------------------------------------------------- #
_BAD_COUNTS =[0, -1, 2.5, True, None, "21", math.inf, math.nan, np.float64(21.0)]


@pytest.mark.parametrize("bad", _BAD_COUNTS)
def test_n_rem_must_be_a_positive_integer(bad):
    m = _planted(0.04, T)
    with pytest.raises(ValueError, match="N_rem"):
        fair_strike_from_mfiv(m, N_rem=bad)
    K = _grid(80.0, 125.0, 5.0)
    C, P = _bs_legs(K)
    with pytest.raises(ValueError, match="N_rem"):
        fair_strike_from_prices(K, C, P, T_cal=T, F=F_G11, DF=DF_G11, N_rem=bad)
    chain = synthetic.bs_chain(S, R, Q, SIG, [T], K)
    with pytest.raises(ValueError, match="N_rem"):
        fair_strike_from_chain(chain, tau=T, N_rem=bad)


@pytest.mark.parametrize("bad", [0, -252, 252.0, False, None])
def test_annualization_must_be_a_positive_integer(bad):
    with pytest.raises(ValueError, match=r"\bA\b"):
        fair_strike_from_mfiv(_planted(0.04, T), N_rem=N_HALF, A=bad)
    K = _grid(80.0, 125.0, 5.0)
    chain = synthetic.bs_chain(S, R, Q, SIG, [T], K)
    with pytest.raises(ValueError, match=r"\bA\b"):
        fair_strike_from_chain(chain, tau=T, N_rem=N_HALF, A=bad)


@pytest.mark.parametrize("name, bad", [
    ("T_cal", 0.0), ("T_cal", -0.5), ("T_cal", math.inf), ("T_cal", math.nan), ("T_cal", True),
    ("T_cal", None), ("F", 0.0), ("F", math.inf), ("F", -math.inf), ("F", math.nan),
    ("DF", 0.0), ("DF", -1.0), ("DF", math.inf), ("DF", None),
])
def test_prices_path_scalar_inputs(name, bad):
    """D-inf and the strip's scalar inputs, refused naming the argument of this signature."""
    K = _grid(80.0, 125.0, 5.0)
    C, P = _bs_legs(K)
    kw = dict(T_cal=T, F=F_G11, DF=DF_G11, N_rem=N_HALF)
    kw[name] = bad
    with pytest.raises(ValueError, match=name):
        fair_strike_from_prices(K, C, P, **kw)


def test_prices_path_delegated_array_validation():
    """Strike and price arrays are validated by ``dlab.measures`` (one strip implementation): inf
    prices, a non-bracketing grid (HP-09) and too few strikes raise ValueError (message text is
    the measures module's and is not matched here)."""
    K = _grid(80.0, 125.0, 5.0)
    C, P = _bs_legs(K)
    bad = C.copy()
    bad[3] = np.inf
    for args in ((K, bad, P), (K + 30.0, C, P), (K[:4], C[:4], P[:4])):
        with pytest.raises(ValueError):
            fair_strike_from_prices(*args, T_cal=T, F=F_G11, DF=DF_G11, N_rem=N_HALF)


@pytest.mark.parametrize("bad", ["flat", None, 1])
def test_wing_policy_is_validated(bad):
    K = _grid(80.0, 125.0, 5.0)
    C, P = _bs_legs(K)
    with pytest.raises(ValueError, match="wing_extrapolation"):
        fair_strike_from_prices(K, C, P, T_cal=T, F=F_G11, DF=DF_G11, N_rem=N_HALF,
                                wing_extrapolation=bad)
    chain = synthetic.bs_chain(S, R, Q, SIG, [T], K)
    with pytest.raises(ValueError, match="wing_extrapolation"):
        fair_strike_from_chain(chain, tau=T, N_rem=N_HALF, wing_extrapolation=bad)


@pytest.mark.parametrize("bad", [None, 0.04, {"implied_variance": 0.04}])
def test_from_mfiv_needs_an_mfiv_result(bad):
    with pytest.raises(ValueError, match="mfiv"):
        fair_strike_from_mfiv(bad, N_rem=N_HALF)


def test_from_mfiv_refuses_a_term_structure():
    chain = synthetic.bs_chain(S, R, Q, SIG, [T], _grid(60.0, 150.0, 5.0))
    ts = measures.mfiv_term_structure(chain)
    with pytest.raises(ValueError, match="mfiv"):
        fair_strike_from_mfiv(ts, N_rem=N_HALF)
