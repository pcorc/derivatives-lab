"""OptionChainSnapshot: schema validation, forward precedence, put-call-parity forward fit and
quote filters (catalog VS.C06; IMPLEMENTATION_PLAN §2.4; ERRATA VS-23, ME-15, VS-18).

Golden values come from closed forms (F = S e^{(r-q) tau}, DF = e^{-r tau}) and from chains built
directly from the parity identity C - P = DF (F - K) (no pricer involved), never from the code
under test.
"""
from __future__ import annotations

import dataclasses
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from dlab.data import (
    OptionChainSnapshot,
    ParityForwardFit,
    QuoteFilterResult,
    filter_quotes,
)
from dlab.tests._helpers import assert_close

ASOF = np.datetime64("2026-11-20T21:00:00")


def _parity_chain(F_by_tau, DF_by_tau, strikes, *, put_level=None, noise=None, S=100.0,
                  r=0.05, q=0.01, spread=0.10, **kw):
    """Chain whose mids satisfy C - P = DF (F - K) (+ optional per-pair noise) exactly."""
    taus, Ks, rights, mids = [], [], [], []
    for j, (tau, F) in enumerate(F_by_tau.items()):
        DF = DF_by_tau[tau]
        for i, K in enumerate(strikes):
            p = (put_level if put_level is not None
                 else 2.0 + 0.1 * i + j + max(DF * (K - F), 0.0))   # keeps both mids > 0
            c = p + DF * (F - K) + (0.0 if noise is None else noise[j][i])
            for right, m in (("call", c), ("put", p)):
                taus.append(tau)
                Ks.append(K)
                rights.append(right)
                mids.append(m)
    mids = np.array(mids)
    return OptionChainSnapshot(ASOF, "TEST", S, np.array(taus), np.array(Ks), np.array(rights),
                               mids - spread / 2, mids + spread / 2, r=r, q=q, **kw)


def _simple(n=4, **over):
    base = dict(asof=ASOF, underlying="TEST", S=100.0, tau=np.full(n, 0.5),
                K=np.repeat([95.0, 105.0], n // 2), right=np.array(["call", "put"] * (n // 2)),
                bid=np.full(n, 1.0), ask=np.full(n, 1.2), r=0.03, q=0.01)
    base.update(over)
    return OptionChainSnapshot(**base)


# ---------------------------------------------------------------- construction / validation

def test_snapshot_normalizes_arrays_and_computes_mid():
    snap = _simple()
    assert snap.n == 4
    assert snap.asof.dtype == np.dtype("datetime64[us]")
    for name in ("tau", "K", "bid", "ask", "mid", "r", "q"):
        a = getattr(snap, name)
        assert isinstance(a, np.ndarray) and a.dtype == np.float64 and a.shape == (4,), name
        assert not a.flags.writeable, f"{name} must be read-only (frozen snapshot)"
    assert_close(snap.mid, 1.1, atol=1e-15)
    assert snap.right.tolist() == ["call", "put", "call", "put"]
    assert snap.multiplier == 100.0 and snap.style == "european" and snap.F is None
    with pytest.raises(dataclasses.FrozenInstanceError):
        snap.S = 1.0  # type: ignore[misc]


def test_snapshot_copies_its_inputs():
    K = np.array([95.0, 95.0, 105.0, 105.0])
    snap = _simple(K=K)
    K[0] = 1.0
    assert snap.K[0] == 95.0


def test_snapshot_asof_timezone_handling():
    aware = datetime(2026, 11, 20, 16, 0, tzinfo=timezone(timedelta(hours=-5)))  # 16:00 EST
    snap = _simple(asof=aware)
    assert snap.asof == np.datetime64("2026-11-20T21:00:00")
    assert _simple(asof="2026-11-20T21:00:00Z").asof == np.datetime64("2026-11-20T21:00:00")
    assert _simple(asof="2026-11-20T16:00:00-05:00").asof == np.datetime64("2026-11-20T21:00")
    assert _simple(asof=datetime(2026, 11, 20, 21)).asof == np.datetime64("2026-11-20T21:00")


@pytest.mark.parametrize("bad, match", [
    (np.datetime64("NaT", "us"), "asof"),
    (np.datetime64("2026-11-20"), "time of day"),
    ("2026-11-20", "time of day"),
    ("not a date", "asof"),
    (1.5, "asof"),
    (None, "asof"),
])
def test_snapshot_rejects_bad_asof(bad, match):
    with pytest.raises(ValueError, match=match):
        _simple(asof=bad)


@pytest.mark.parametrize("field, value, match", [
    ("S", 0.0, "S"),
    ("S", np.inf, "S"),
    ("S", np.nan, "S"),
    ("S", np.array([100.0, 101.0]), "S"),
    ("tau", np.array([0.5, 0.5, 0.0, 0.5]), "tau"),
    ("tau", np.array([0.5, 0.5, np.nan, 0.5]), "tau"),
    ("K", np.array([95.0, 95.0, -1.0, 105.0]), "K"),
    ("K", np.array([95.0, 95.0, np.inf, 105.0]), "K"),
    ("bid", np.array([1.0, -0.05, 1.0, 1.0]), "bid"),
    ("ask", np.array([1.0, np.inf, 1.0, 1.0]), "ask"),
    ("bid", np.array([1.0, 1.0, 1.0]), "length"),
    ("right", np.array(["call", "PUT", "call", "put"]), "right"),
    ("right", np.array(["call", "put", "call", None], dtype=object), "right"),
    ("r", np.nan, "r"),
    ("q", np.inf, "q"),
    ("r", np.array([0.01, 0.02]), "r"),
    ("underlying", "", "underlying"),
    ("underlying", 5, "underlying"),
    ("style", "bermudan", "style"),
    ("multiplier", 0.0, "multiplier"),
    ("F", np.array([100.0, 100.0, -1.0, 100.0]), "F"),
    ("mid", np.array([1.0, 1.0, np.inf, 1.0]), "mid"),
    ("bid", np.array([[1.0, 1.0], [1.0, 1.0]]), "1-D"),
    ("K", None, "K"),
])
def test_snapshot_validation_raises(field, value, match):
    with pytest.raises(ValueError, match=match):
        _simple(**{field: value})


def test_snapshot_rejects_duplicate_quotes():
    with pytest.raises(ValueError, match="duplicate"):
        _simple(K=np.array([95.0, 95.0, 95.0, 105.0]),
                right=np.array(["call", "put", "call", "put"]))


def test_snapshot_missing_quotes_and_crossed_quotes_are_data_not_errors():
    """NaN marks a missing quote, and a crossed quote is a data-quality issue for the filter."""
    snap = _simple(bid=np.array([np.nan, 1.3, 1.0, 1.0]), ask=np.array([1.2, 1.2, 1.2, 1.2]))
    assert np.isnan(snap.mid[0])
    assert_close(snap.mid[1], 1.25, atol=1e-15)


def test_snapshot_empty_chain_is_allowed():
    e = np.array([])
    snap = OptionChainSnapshot(ASOF, "X", 100.0, e, e, np.array([], dtype=str), e, e, r=0.0, q=0.0)
    assert snap.n == 0 and snap.expiries.size == 0


def test_forward_precedence_vs23():
    """VS-23: a supplied (e.g. parity-implied) F wins per row; S e^{(r-q) tau} is the fallback."""
    tau = np.array([0.25, 0.25, 1.0, 1.0])
    snap = _simple(tau=tau, r=np.array([0.02, 0.02, 0.04, 0.04]), q=0.01,
                   F=np.array([np.nan, np.nan, 103.0, 103.0]))
    expected = np.array([100 * np.exp(0.01 * 0.25)] * 2 + [103.0, 103.0])
    assert_close(snap.forward(), expected, rtol=1e-15)
    assert_close(snap.discount_factor(), np.exp(-np.array([0.02, 0.02, 0.04, 0.04]) * tau),
                 rtol=1e-15)
    assert_close(snap.expiries, [0.25, 1.0], rtol=1e-15)


# ---------------------------------------------------------------- parity forward fit

def test_parity_forward_recovers_F_and_DF_on_an_exact_parity_chain():
    F = {0.1: 101.234, 0.5: 98.7654, 2.0: 110.5}
    DF = {0.1: 0.9950, 0.5: 0.97, 2.0: 0.91}
    strikes = np.linspace(80.0, 130.0, 11)
    fit = _parity_chain(F, DF, strikes).parity_forward()
    assert isinstance(fit, ParityForwardFit)
    assert fit.measure == "Q-model-free"
    assert_close(fit.tau, [0.1, 0.5, 2.0], rtol=1e-15)
    assert_close(fit.F, list(F.values()), rtol=1e-12)
    assert_close(fit.DF, list(DF.values()), rtol=1e-12)
    assert_close(fit.r_implied, -np.log(list(DF.values())) / np.array([0.1, 0.5, 2.0]),
                 rtol=1e-10)
    assert fit.n_pairs.tolist() == [11, 11, 11]
    assert fit.status.tolist() == ["ok", "ok", "ok"]
    assert np.all(fit.resid_sd < 1e-12)
    assert np.all(fit.max_abs_resid < 1e-12)


def test_parity_forward_residual_sd_and_standard_errors_match_ols_oracle():
    """Noisy parity chain: F, DF, resid_sd and SEs equal an independent normal-equations OLS."""
    rng = np.random.default_rng(7)
    strikes = np.linspace(85.0, 115.0, 13)
    noise = [rng.normal(0.0, 0.02, strikes.size)]
    fit = _parity_chain({0.75: 101.0}, {0.75: 0.96}, strikes, noise=noise).parity_forward()
    y = 0.96 * (101.0 - strikes) + noise[0]                 # C - P by construction
    X = np.column_stack([np.ones_like(strikes), strikes])
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    res = y - X @ beta
    s2 = res @ res / (strikes.size - 2)
    cov = s2 * XtX_inv
    df_hat = -beta[1]
    F_hat = beta[0] / df_hat
    # delta method for F = a / (-b)
    g = np.array([1.0 / df_hat, beta[0] / df_hat**2])
    se_F = np.sqrt(g @ cov @ g)
    assert_close(fit.DF, df_hat, rtol=1e-10)
    assert_close(fit.F, F_hat, rtol=1e-10)
    assert_close(fit.resid_sd, np.sqrt(s2), rtol=1e-8)
    assert_close(fit.se_DF, np.sqrt(cov[1, 1]), rtol=1e-8)
    assert_close(fit.se_F, se_F, rtol=1e-8)
    assert_close(fit.max_abs_resid, np.max(np.abs(res)), rtol=1e-8)
    # the fit recovers the truth within a few standard errors
    assert abs(fit.F[0] - 101.0) < 4 * fit.se_F[0]
    assert abs(fit.DF[0] - 0.96) < 4 * fit.se_DF[0]


def test_parity_forward_nan_and_diagnostic_when_fewer_than_two_pairs():
    strikes = np.array([90.0, 100.0, 110.0])
    snap = _parity_chain({0.25: 100.5, 1.0: 102.0}, {0.25: 0.99, 1.0: 0.95}, strikes)
    # remove the puts of the 0.25 expiry except one -> one matched pair
    keep = ~((snap.tau == 0.25) & (snap.right == "put") & (snap.K > 90.0))
    fit = snap.subset(keep).parity_forward()
    assert fit.n_pairs.tolist() == [1, 3]
    assert np.isnan(fit.F[0]) and np.isnan(fit.DF[0]) and np.isnan(fit.resid_sd[0])
    assert fit.status[0] == "insufficient_pairs"
    assert any("0.25" in w and "pairs" in w for w in fit.diagnostics["warnings"])
    assert_close(fit.F[1], 102.0, rtol=1e-12)


def test_parity_forward_two_pairs_is_exact_with_nan_residual_sd():
    fit = _parity_chain({0.5: 100.0}, {0.5: 0.98}, np.array([95.0, 105.0])).parity_forward()
    assert fit.n_pairs[0] == 2 and fit.status[0] == "ok"
    assert_close(fit.F, 100.0, rtol=1e-12)
    assert np.isnan(fit.resid_sd[0]) and np.isnan(fit.se_F[0])


def test_parity_forward_ignores_rows_without_a_two_sided_mid():
    strikes = np.array([90.0, 95.0, 100.0, 105.0, 110.0])
    snap = _parity_chain({0.5: 101.0}, {0.5: 0.975}, strikes)
    bid = snap.bid.copy()
    bid[0] = np.nan                                # call at K=90 loses its mid
    fit = dataclasses.replace(snap, bid=bid, mid=None).parity_forward()
    assert fit.n_pairs[0] == 4
    assert_close(fit.F, 101.0, rtol=1e-12)


def test_parity_forward_mask_restricts_the_pairs():
    strikes = np.array([90.0, 95.0, 100.0, 105.0, 110.0])
    snap = _parity_chain({0.5: 101.0}, {0.5: 0.975}, strikes)
    fit = snap.parity_forward(mask=snap.K <= 100.0)
    assert fit.n_pairs[0] == 3


def test_parity_forward_flags_nonpositive_discount_factor():
    """Mids with C - P increasing in K imply DF <= 0: NaN + status, never a silent number."""
    strikes = np.array([90.0, 100.0, 110.0])
    fit = _parity_chain({0.5: 100.0}, {0.5: -0.5}, strikes).parity_forward()
    assert np.isnan(fit.F[0]) and np.isnan(fit.DF[0])
    assert fit.status[0] == "nonpositive_df"
    assert fit.diagnostics["warnings"]


def test_parity_forward_rejects_american_unless_allowed():
    snap = _parity_chain({0.5: 100.0}, {0.5: 0.98}, np.array([90.0, 100.0, 110.0]),
                         style="american")
    with pytest.raises(ValueError, match="American"):
        snap.parity_forward()
    fit = snap.parity_forward(allow_american=True)
    assert any("American" in w for w in fit.diagnostics["warnings"])


def test_with_parity_forward_fills_F_and_forward_uses_it():
    snap = _parity_chain({0.5: 101.5, 1.0: 99.0}, {0.5: 0.98, 1.0: 0.96},
                         np.array([90.0, 100.0, 110.0]))
    filled = snap.with_parity_forward()
    assert filled.F is not None
    assert_close(filled.forward(), np.where(snap.tau == 0.5, 101.5, 99.0), rtol=1e-12)
    assert snap.F is None   # the original is unchanged (frozen)


def test_parity_residuals_with_the_snapshot_forward_me15():
    """ME-15: the residual carries the dividend carry (uses F = S e^{(r-q) tau}, not S)."""
    S, r, q, tau = 100.0, 0.05, 0.03, 1.0
    F = S * np.exp((r - q) * tau)
    DF = np.exp(-r * tau)
    snap = _parity_chain({tau: F}, {tau: DF}, np.array([90.0, 100.0, 110.0]), S=S, r=r, q=q)
    res = snap.parity_residuals()
    assert_close(res["residual"], 0.0, atol=1e-12)
    assert_close(res["K"], [90.0, 100.0, 110.0], rtol=1e-15)
    # without carry the residual would be S(1 - e^{-q tau}) ~ 2.96: make sure it is not that
    assert np.all(np.abs(res["residual"]) < 1e-9 * S)


# ---------------------------------------------------------------- quote filters

def _filter_chain():
    # rows:          0     1     2      3      4     5     6     7
    bid = np.array([1.00, 0.00, 2.00, np.nan, 0.50, 1.00, 0.04, 3.00])
    ask = np.array([1.10, 0.10, 1.90, 1.00,   1.50, 1.05, 0.06, 3.20])
    n = bid.size
    K = 80.0 + 5.0 * np.arange(n)
    return OptionChainSnapshot(ASOF, "T", 100.0, np.full(n, 0.5), K, np.array(["call"] * n),
                               bid, ask, r=0.0, q=0.0)


def test_filter_quotes_rules_and_counts():
    snap = _filter_chain()
    out = snap.filter_quotes(max_rel_spread=0.5, min_price=0.05)
    assert isinstance(out, QuoteFilterResult)
    d = out.diagnostics
    # row 1 zero bid; row 2 crossed; row 3 missing; row 4 rel spread 1.0/1.0 = 1.0 > 0.5;
    # row 6: mid 0.05 is not below 0.05, rel spread 0.02/0.05 = 0.4 -> kept
    # (row 1 also fails wide_spread: 0.10 / 0.05 = 2.0; counts are per rule, not exclusive)
    assert d["counts"] == {"missing_quote": 1, "zero_bid": 1, "crossed": 1,
                           "mid_outside_quote": 0, "wide_spread": 2, "below_min_price": 0}
    assert out.keep.tolist() == [True, False, False, False, False, True, True, True]
    assert d["n_in"] == 8 and d["n_out"] == 4 and d["n_removed"] == 4
    assert sum(d["removed_by_first_rule"].values()) == d["n_removed"]
    assert out.snapshot.n == 4
    assert_close(out.snapshot.K, [80.0, 105.0, 110.0, 115.0], rtol=1e-15)
    assert d["rules"]["max_rel_spread"] == 0.5 and d["rules"]["min_price"] == 0.05
    for rule, flags in out.flags.items():
        assert flags.dtype == bool and flags.shape == (8,), rule
        assert int(flags.sum()) == d["counts"][rule]


def test_filter_quotes_counts_are_not_exclusive_but_attribution_is():
    """A zero-bid row with a wide spread counts under both rules; first-rule attribution once."""
    snap = _filter_chain()
    out = filter_quotes(snap, max_rel_spread=0.5, min_price=0.08)
    d = out.diagnostics
    assert d["counts"]["wide_spread"] == 2          # rows 1 (0.1 / 0.05) and 4
    assert d["counts"]["below_min_price"] == 2      # rows 1 (0.05) and 6 (0.05)
    assert d["removed_by_first_rule"]["zero_bid"] == 1
    assert d["removed_by_first_rule"]["below_min_price"] == 1   # row 6 only
    assert d["n_removed"] == 5


def test_filter_quotes_rules_can_be_disabled():
    snap = _filter_chain()
    out = snap.filter_quotes(drop_zero_bid=False, drop_crossed=False, max_rel_spread=None,
                             min_price=0.0, drop_missing=False)
    assert out.keep.all() and out.diagnostics["n_removed"] == 0
    # disabled rules are still counted (informational), but remove nothing
    assert out.diagnostics["counts"]["crossed"] == 1


@pytest.mark.parametrize("kw", [dict(max_rel_spread=-0.1), dict(max_rel_spread=np.inf),
                                dict(min_price=-1.0), dict(min_price=np.nan)])
def test_filter_quotes_rejects_bad_thresholds(kw):
    with pytest.raises(ValueError):
        _filter_chain().filter_quotes(**kw)


def test_filter_then_parity_forward_pipeline():
    """The filtered snapshot feeds parity_forward; a crossed junk quote no longer biases F."""
    strikes = np.linspace(90.0, 110.0, 5)
    snap = _parity_chain({0.5: 101.0}, {0.5: 0.975}, strikes)
    bid, ask = snap.bid.copy(), snap.ask.copy()
    bid[0], ask[0] = 50.0, 1.0                     # crossed garbage on the K=90 call
    dirty = dataclasses.replace(snap, bid=bid, ask=ask, mid=None)
    assert abs(dirty.parity_forward().F[0] - 101.0) > 1e-3
    clean = dirty.filter_quotes()
    assert clean.diagnostics["counts"]["crossed"] == 1
    assert_close(clean.snapshot.parity_forward().F, 101.0, rtol=1e-12)


# ------------------------------------------------------------------ Phase 2 review fix round

def _mid_chain(mid):
    bid = np.array([1.00, 1.00, 1.00, 2.00, np.nan, 1.00])
    ask = np.array([1.20, 1.20, 1.20, 1.90, 1.20, 1.00])
    n = bid.size
    return OptionChainSnapshot(ASOF, "T", 100.0, np.full(n, 0.5), 80.0 + 5.0 * np.arange(n),
                               np.array(["call"] * n), bid, ask, r=0.0, q=0.0, mid=mid)


def test_filter_quotes_flags_a_supplied_mid_outside_the_quote():
    """Review m6: a supplied mid below the bid or above the ask is flagged ('mid_outside_quote'),
    counted and removed by default; the snapshot itself never raises for it."""
    # rows: 0 inside; 1 below bid; 2 above ask; 3 crossed (rule left to 'crossed');
    #       4 missing bid (NaN never fails); 5 locked with mid == bid == ask (inside)
    mid = np.array([1.10, 0.90, 1.30, 5.00, 1.10, 1.00])
    snap = _mid_chain(mid)                              # must not raise
    out = snap.filter_quotes(max_rel_spread=None)
    d = out.diagnostics
    assert "mid_outside_quote" in d["rule_order"]
    assert d["counts"]["mid_outside_quote"] == 2
    assert out.flags["mid_outside_quote"].tolist() == [False, True, True, False, False, False]
    assert d["removed_by_first_rule"]["mid_outside_quote"] == 2
    assert out.keep.tolist() == [True, False, False, False, False, True]
    assert d["rules"]["drop_mid_outside"] is True
    # disabled: still counted, removes nothing by itself
    off = snap.filter_quotes(max_rel_spread=None, drop_mid_outside=False)
    assert off.diagnostics["counts"]["mid_outside_quote"] == 2
    assert off.keep.tolist() == [True, True, True, False, False, True]
    # the default mid (bid + ask) / 2 is never outside a non-crossed quote
    assert _mid_chain(None).filter_quotes().diagnostics["counts"]["mid_outside_quote"] == 0


def test_snapshot_diagnostics_must_be_a_mapping_and_are_copied():
    import pickle

    snap = _mid_chain(None)
    assert snap.diagnostics == {}
    given = {"source": "unit-test"}
    tagged = dataclasses.replace(snap, diagnostics=given)
    given["source"] = "changed later"
    assert tagged.diagnostics["source"] == "unit-test"
    again = pickle.loads(pickle.dumps(tagged))
    assert again.diagnostics == {"source": "unit-test"} and again.n == tagged.n
    with pytest.raises(ValueError, match="diagnostics"):
        dataclasses.replace(snap, diagnostics=["not", "a", "mapping"])
