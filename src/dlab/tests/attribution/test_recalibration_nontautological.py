"""Recalibration decomposition, non-tautological checks (Phase 7 contract §7.2 RC-G2; ERRATA HP-14).

ERRATA HP-14: a decomposition whose buckets are defined as differences of the same revaluations always
telescopes, so "market + calibration = total" proves nothing. These tests check properties that a wrong
decomposition would fail:

(1) params1 = params0 -> the calibration component is 0 in both orders;
(2) market1 = market0 -> the market component is 0 in both orders;
(3) the order gap is the cross effect -d2G/dS dv0 . dS . dv0 to first order (relative error <= 0.2 at
    (dS, dv0) = (0.5, 1e-3), and the error halves when both moves halve);
(4) the Taylor explanation of the calibration component at (m1, p0) has a second-order residual (ratio
    per halving of the parameter move in [3.5, 4.5]) and its partials equal the oracle's.

References (gap, predicted cross term, partials, residuals) come from ``dlab.tests._p7_oracle.heston``
(independent Lewis / Gauss-Legendre pricer; ``GOLDENS["RC-G2"]``), never from the library.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.attribution.recalibration import MarketState, recalibration_decomposition
from dlab.models.heston import HestonParams
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import heston as oh
from dlab.tests.attribution.test_recalibration import A0, rc_markets, rc_params, rc_positions

GOLD = oh.GOLDENS["RC-G2"].values
SCALES = (1.0, 0.5, 0.25)
DP_FULL = dict(zip(oh.PARAM_NAMES, (0.3, 0.0, 0.0, 0.05, 0.005)))


# --------------------------------------------------------------------------------------------- #
# (1), (2) zero buckets
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("greek", ["price", "delta", "gamma", "vega_sqrt_v0", "theta", "dv0"])
def test_unchanged_params_give_zero_calibration_component(greek):
    m0, m1 = rc_markets()
    p0, _ = rc_params()
    same = HestonParams(**p0.as_kwargs())                # an equal, distinct object
    r = recalibration_decomposition(rc_positions(), m0, m1, p0, same, greeks=greek, taylor=False)
    atol = 1e-15 * float(np.max(np.abs(np.concatenate([r.G00[greek], r.G11[greek]]))))
    for split in (r.market_first, r.calibration_first, r.shapley):
        assert_close(split[greek]["calibration"], np.zeros(3), atol=atol, rtol=0.0)
    assert_close(r.market_first[greek]["market"], r.total[greek], atol=atol, rtol=0.0)
    assert_close(r.order_gap[greek], np.zeros(3), atol=atol, rtol=0.0)
    assert np.max(np.abs(r.total[greek])) > 1e3 * atol     # the market move is real


@pytest.mark.parametrize("greek", ["price", "delta", "gamma", "vega_sqrt_v0", "theta", "dv0"])
def test_unchanged_market_gives_zero_market_component(greek):
    m0, _ = rc_markets()
    same = MarketState(S=m0.S, r=m0.r, q=m0.q, asof=m0.asof)
    p0, p1 = rc_params()
    r = recalibration_decomposition(rc_positions(), m0, same, p0, p1, greeks=greek, taylor=False)
    atol = 1e-15 * float(np.max(np.abs(np.concatenate([r.G00[greek], r.G11[greek]]))))
    for split in (r.market_first, r.calibration_first, r.shapley):
        assert_close(split[greek]["market"], np.zeros(3), atol=atol, rtol=0.0)
    assert_close(r.market_first[greek]["calibration"], r.total[greek], atol=atol, rtol=0.0)
    assert np.max(np.abs(r.total[greek])) > 1e3 * atol


# --------------------------------------------------------------------------------------------- #
# (3) order gap = cross effect
# --------------------------------------------------------------------------------------------- #
def _gap_ladder(greek: str) -> list[np.ndarray]:
    p0, _ = rc_params()
    out = []
    for row in GOLD[f"order_gap_{greek}"]:
        m0 = MarketState(S=100.0, r=oh.RC_R, q=oh.RC_Q, asof=A0)
        m1 = MarketState(S=100.0 + row["dS"], r=oh.RC_R, q=oh.RC_Q, asof=A0)
        p1 = p0.replace(v0=p0.v0 + row["dv0"])
        r = recalibration_decomposition(rc_positions(), m0, m1, p0, p1, greeks=greek, taylor=False)
        out.append(np.asarray(r.order_gap[greek]))
    return out


@pytest.mark.parametrize("greek", ["price", "delta"])
def test_order_gap_is_the_cross_effect_to_first_order(greek):
    ladder = GOLD[f"order_gap_{greek}"]
    gaps = _gap_ladder(greek)
    rel = []
    for row, gap in zip(ladder, gaps):
        # the library gap equals the oracle's four-corner gap (delta: analytic vs the oracle's FD)
        assert_close(gap, np.array(row["gap"]), rtol=1e-5 if greek == "delta" else 1e-7,
                     label=f"gap dS={row['dS']}")
        pred = np.array(row["predicted"])                 # -d2G/dS dv0 . dS . dv0 (oracle)
        rel.append(np.abs(gap / pred - 1.0))
    assert np.max(rel[0]) <= 0.2, rel[0]
    for a, b in zip(rel[:-1], rel[1:]):
        ratio = a / b
        assert np.all((ratio >= 1.5) & (ratio <= 2.5)), ratio


# --------------------------------------------------------------------------------------------- #
# (4) Taylor explanation at (m1, p0)
# --------------------------------------------------------------------------------------------- #
def _taylor_run(scale: float, greeks=("price",)):
    m0, m1 = rc_markets()
    p0, _ = rc_params()
    p1 = p0.replace(**{n: getattr(p0, n) + scale * DP_FULL[n] for n in oh.PARAM_NAMES})
    return recalibration_decomposition(rc_positions(), m0, m1, p0, p1, greeks=greeks)


def test_taylor_partials_equal_the_oracle_derivatives():
    r = _taylor_run(1.0)
    for n in oh.PARAM_NAMES:
        if DP_FULL[n] == 0.0:
            assert_close(r.taylor_terms["price"][n], np.zeros(3), atol=1e-15)
            continue
        partial = np.asarray(r.taylor_terms["price"][n]) / DP_FULL[n]
        assert_close(partial, np.array(GOLD["derivatives_m1_p0"][n]), rtol=2e-6, label=n)


def test_taylor_residual_at_full_move():
    r = _taylor_run(1.0)
    row = GOLD["taylor_rows"][0]
    atol = 2e-6 * np.array(row["abs_terms"])
    assert_close(r.market_first["price"]["calibration"], np.array(row["calibration"]), rtol=1e-9)
    resid = np.asarray(r.taylor_residual["price"])
    assert np.all(np.abs(resid - np.array(row["residual"])) <= atol), (resid, row["residual"], atol)
    # the residual is defined against the market-first calibration component
    assert_close(resid, np.asarray(r.market_first["price"]["calibration"]) - np.asarray(r.taylor["price"]),
                 rtol=1e-15, atol=1e-18)
    # the residual is a genuine second-order remainder, well below the first-order explanation
    assert np.all(np.abs(resid) < 0.15 * np.abs(r.taylor["price"]))


def test_taylor_residual_is_second_order():
    res = [np.asarray(_taylor_run(s).taylor_residual["price"]) for s in SCALES]
    for a, b in zip(res[:-1], res[1:]):
        ratio = a / b
        assert np.all((ratio >= 3.5) & (ratio <= 4.5)), ratio
    # and the oracle ladder agrees on the ratios to 1e-3 relative
    for lib, gold in zip([res[0] / res[1], res[1] / res[2]], GOLD["residual_ratios"]):
        assert_close(lib, np.array(gold), rtol=1e-3)


def test_taylor_of_a_non_price_greek_is_second_order():
    """Delta's partials come from central parameter bumps through price_grid (HE5 steps): the
    residual still shrinks about 4x per halving (looser band: FD of an FD-free delta, [3.0, 5.0])."""
    res = [np.asarray(_taylor_run(s, greeks=("delta",)).taylor_residual["delta"]) for s in SCALES]
    for a, b in zip(res[:-1], res[1:]):
        ratio = a / b
        assert np.all((ratio >= 3.0) & (ratio <= 5.0)), ratio
