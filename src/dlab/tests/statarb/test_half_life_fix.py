"""SA1 ``statarb.half_life`` fix (Phase 8 contract §0.3 SA1, §6.2 SA-G12).

The legacy (7d54a27) ``half_life`` regresses Δu_t on u_{t-1} with a constant and returns −ln 2/ln(1 + β), +inf when
β ≥ 0. With b_AR = 1 + β (the AR(1) slope of u_t on u_{t-1}, the same least-squares fit) the SA1 rule is:

* b_AR ≥ 1 → +inf (legacy kept: ``hedge_ratio_report["spread_half_life_bars"]`` on a non-mean-reverting spread
  stays inf);
* b_AR ≤ 0 → NaN with no RuntimeWarning (legacy warned at b_AR < 0 and returned a plausible 0.0 at b_AR = 0);
* otherwise −ln 2/ln b_AR bars (unchanged up to rounding).

The slope is computed as ``cointegration.ou_from_ar1`` does (one shared AR(1) fit), then mapped by the wrapper.
Goldens: ``_p8_oracle.statarb.half_life_sa1`` (``scipy.stats.linregress``) and the frozen ``legacy_half_life``;
X2 hand golden 0.542619820996 bars (SA-G8 / SA-G12).

Sources: Phase 8 interface contract §0.3 SA1, §6.2 SA-G8, SA-G12; ERRATA MC15; catalog MS.C32.
"""
from __future__ import annotations

import inspect
import math
import warnings

import numpy as np
import pytest

from dlab.statarb.hedge_ratios import half_life, hedge_ratio_report
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import statarb as O

G12 = O.GOLDENS["SA-G12"].values


def test_x2_hand_golden_is_unchanged():
    X2 = np.array(O._X2)
    assert_close(half_life(X2), O.half_life_sa1(X2), rtol=1e-12)
    assert_close(half_life(X2), G12["half_life_X2"], rtol=1e-12, label="printed 0.542619820996")
    assert_close(half_life(X2), O.legacy_half_life(X2), rtol=1e-12, label="legacy")


def test_negative_slope_returns_nan_without_a_warning():
    X1 = np.array(O._X1)                                     # b_AR = −0.6619
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        hl = half_life(X1)
    assert math.isnan(hl) and math.isnan(O.half_life_sa1(X1))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(RuntimeWarning):
            O.legacy_half_life(X1)                           # the legacy defect warned


def test_zero_slope_returns_nan_not_a_plausible_zero():
    """b_AR = 0 exactly (lag pairs (0,1), (1,1), (1,0), (0,0) twice: zero centred cross-moment): legacy
    −ln 2/ln(1 + β) with β ≈ −1 gives a tiny, plausible-looking half-life."""
    X = np.array([0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0])
    assert abs(O.ar1_fit(X)[1]) <= 1e-15                     # the oracle slope is 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        hl = half_life(X)
        assert math.isnan(O.half_life_sa1(X))
    assert math.isnan(hl)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        leg = O.legacy_half_life(X)
    assert leg < 0.1                                         # the legacy plausible wrong number


def test_non_mean_reverting_spreads_keep_plus_inf():
    y, x = O.walks_fixture()
    resid = O.legacy_ols_hedge_ratio(y, x)["residuals"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert half_life(resid) == math.inf == G12["walks_half_life"]
        X = O.explosive_ar1_fixture()
        assert half_life(X) == math.inf == G12["explosive_half_life"] == O.half_life_sa1(X)
        rep = hedge_ratio_report(y, x, window=60)
    assert rep["spread_half_life_bars"] == math.inf


@pytest.mark.parametrize("fixture", ["coint_level100_fixture", "high_level2000_fixture"])
def test_report_half_life_unchanged_on_cointegrated_fixtures(fixture):
    y, x = getattr(O, fixture)()
    rep = hedge_ratio_report(y, x, window=60)
    leg = O.legacy_half_life(O.legacy_ols_hedge_ratio(y, x)["residuals"])
    assert math.isfinite(leg)
    assert_close(rep["spread_half_life_bars"], leg, rtol=1e-12)
    assert_close(rep["spread_half_life_bars"], O.LEGACY_7D54A27[fixture.replace("_fixture", "")]["half_life"],
                 rtol=1e-11)


def test_ou_recovery_series_matches_the_oracle():
    X = O.simulate_ou_exact(5000, 25.2, 0.02, 0.5, 11)
    assert_close(half_life(X), O.half_life_sa1(X), rtol=1e-12)
    assert_close(half_life(X), O.legacy_half_life(X), rtol=1e-12)


def test_signature_and_return_type():
    assert list(inspect.signature(half_life).parameters) == ["spread"]
    assert type(half_life(np.array(O._X2))) is float
    assert type(half_life(np.array(O._X1))) is float


def test_wiring_half_life_uses_the_shared_ar1_fit(monkeypatch):
    from dlab.statarb import cointegration as C

    calls = []
    real = C._ar1_fit

    def spy(X, *args, **kwargs):
        calls.append(np.array(X, copy=True))
        return real(X, *args, **kwargs)

    monkeypatch.setattr(C, "_ar1_fit", spy)
    X2 = np.array(O._X2)
    half_life(X2)
    assert len(calls) == 1 and np.array_equal(calls[0], X2)
