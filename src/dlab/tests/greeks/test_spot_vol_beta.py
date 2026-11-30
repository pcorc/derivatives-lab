"""Acceptance tests of ``dlab.greeks.shadow.trailing_spot_vol_beta`` and ``SpotVolBeta`` (Phase 6 contract
§9.2, §9.3 G10; GS7; conventions §7 point in time).

Pairs j = 1..n-1: ret_j = S_j / S_{j-1} - 1, dsig_j = iv_j - iv_{j-1}; beta[k] (return index) is the OLS
slope of dsig on ret over (k - window, k], held from close k + 1 (a signal on that bar uses beta[k - 1]).

Golden values: ``dlab.tests._p6_oracle.greeks_ladder`` (a loop-form trailing OLS, ``full_sample_beta``,
``zero_change_runs``, the reader's synthetic design ``synthetic_spot_iv``) and the econometrics oracle's
matrix OLS with a Newey-West HAC (``_p6_oracle.econ.ols_matrix``), computed in the tests. The planted
beta is the golden of the recovery tests; ``statarb.rolling_ols`` is a wiring cross-check.

Sources: Phase 6 interface contract §0.3 GS7, §0.5 (PIT rule (6)), §9.2, §9.3 G10; SPEC_GREEKS §3.6,
§6 A5; ERRATA GV-30.
"""
from __future__ import annotations

import dataclasses
import math
import warnings

import numpy as np
import pytest

from dlab.data.schemas import PriceSeries
from dlab.greeks import shadow as SH
# Phase 8 G5a-start: statarb.rolling_ols now delegates to econometrics.rolling_ols (EC7), so the wiring cross-check
# is the frozen legacy loop (7d54a27) of the Phase 8 oracle, otherwise it would be tautological
from dlab.tests._p8_oracle.statarb import legacy_rolling_ols as statarb_rolling_ols
from dlab.tests._helpers import assert_close, independent_seeds
from dlab.tests._p6_oracle import econ as E
from dlab.tests._p6_oracle import greeks_ladder as O

G10 = O.GOLDENS["G10"]
N_RET = G10.setup["n_returns"]
BETA = G10.setup["beta"]
W = G10.setup["window"]
T0 = G10.setup["t0"]


def _data(n=N_RET, seed=G10.setup["seed"], **kw):
    return O.synthetic_spot_iv(n, BETA, seed=seed, **kw)


def _same_nan_and_close(a, b, *, rtol=0.0, atol=0.0, label=""):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert np.array_equal(np.isnan(a), np.isnan(b)), f"{label}: NaN patterns differ"
    ok = ~np.isnan(a)
    assert_close(a[ok], b[ok], rtol=rtol, atol=atol, label=label)


# --------------------------------------------------------------------------------------------- #
# G10: recovery, oracle agreement, point in time
# --------------------------------------------------------------------------------------------- #
def test_g10_noiseless_recovery_and_first_valid_index():
    """eta = 0: dsig = 0.0002 - 0.8 ret exactly, so every full window recovers beta = -0.8 (max error
    <= 1e-12; measured 3e-15) and alpha = 0.0002; the first valid index is window - 1."""
    spot, iv = _data(eta_sd=0.0)
    b = SH.trailing_spot_vol_beta(spot, iv, window=W)
    assert b.beta.shape == (N_RET,)
    assert np.isnan(b.beta[:W - 1]).all() and np.isfinite(b.beta[W - 1:]).all()
    assert_close(b.beta[W - 1:], BETA, atol=1e-12)
    assert_close(b.alpha[W - 1:], G10.setup["drift"], atol=1e-13)
    assert b.diagnostics["first_valid_index"] == W - 1 == G10.values["first_valid_index"]
    assert b.latest_index == N_RET - 1
    assert_close(b.latest, BETA, atol=1e-12)


@pytest.mark.parametrize("fit_intercept", [True, False])
@pytest.mark.parametrize("window, min_obs", [(60, None), (250, None), (60, 40)])
def test_trailing_beta_matches_the_loop_oracle(fit_intercept, window, min_obs):
    spot, iv = _data()
    spot = spot.copy()
    spot[[100, 300]] = np.nan                                  # four NaN pairs, dropped per window
    b = SH.trailing_spot_vol_beta(spot, iv, window=window, min_obs=min_obs,
                                  fit_intercept=fit_intercept)
    o = O.trailing_spot_vol_beta(spot, iv, window=window, min_obs=min_obs,
                                 fit_intercept=fit_intercept)
    full = slice(window - 1, None)                             # NaN before the first full window
    assert np.isnan(b.beta[:window - 1]).all() and np.isnan(b.n_obs[:window - 1]).all()
    _same_nan_and_close(b.beta[full], o["beta"][full], rtol=1e-12, atol=1e-14, label="beta")
    _same_nan_and_close(b.alpha[full], o["alpha"][full], rtol=1e-11, atol=1e-15, label="alpha")
    _same_nan_and_close(b.se[full], o["se"][full], rtol=1e-11, label="se")
    assert_close(b.n_obs[full], o["n_obs"][full], atol=1e-12)
    assert b.diagnostics["n_nan_pairs"] == 4
    assert b.window == window and b.min_obs == (window if min_obs is None else min_obs)
    assert b.fit_intercept is fit_intercept


def test_wiring_equals_statarb_rolling_ols():
    """Wiring: with an intercept on clean data the beta equals statarb's loop ``rolling_ols`` of dsig
    on ret (rtol 1e-12)."""
    spot, iv = _data()
    b = SH.trailing_spot_vol_beta(spot, iv, window=W)
    ret = spot[1:] / spot[:-1] - 1.0
    dsig = iv[1:] - iv[:-1]
    ref = statarb_rolling_ols(dsig, ret, window=W)
    _same_nan_and_close(b.beta, ref["beta"], rtol=1e-12, label="beta")
    _same_nan_and_close(b.alpha, ref["alpha"], rtol=1e-10, atol=1e-15, label="alpha")


def test_future_perturbation_leaves_earlier_betas_unchanged():
    """PIT rule (6): change every close after t0 + 1 (return index > t0): beta[:t0 + 1] identical
    (atol 1e-15, rtol 0), beta[t0 + 1] changes. The golden's perturbation (ret[t0 + 1:] x 3,
    dsig[t0 + 1:] + 0.05) moves beta[501] by the oracle's own amount."""
    spot, iv = _data()
    b = SH.trailing_spot_vol_beta(spot, iv, window=W)
    rng = np.random.default_rng(99)
    spot2, iv2 = spot.copy(), iv.copy()
    spot2[T0 + 2:] = spot[T0 + 1] * np.cumprod(1.0 + 0.03 * rng.standard_normal(N_RET - T0 - 1))
    iv2[T0 + 2:] = iv[T0 + 1] + np.cumsum(0.02 * rng.standard_normal(N_RET - T0 - 1))
    b2 = SH.trailing_spot_vol_beta(spot2, iv2, window=W)
    assert_close(b2.beta[W - 1:T0 + 1], b.beta[W - 1:T0 + 1], atol=1e-15, rtol=0.0)
    assert_close(b2.se[W - 1:T0 + 1], b.se[W - 1:T0 + 1], atol=1e-15, rtol=0.0)
    assert np.isnan(b2.beta[:W - 1]).all()
    assert abs(b2.beta[T0 + 1] - b.beta[T0 + 1]) > 1e-6
    # the golden's perturbation in return space
    rng = np.random.default_rng(G10.setup["seed"])
    ret = G10.setup["ret_sd"] * rng.standard_normal(N_RET)
    eta = G10.setup["eta_sd"] * rng.standard_normal(N_RET)
    dsig = G10.setup["drift"] + BETA * ret + eta
    ret[T0 + 1:] *= 3.0
    dsig[T0 + 1:] += 0.05
    sp = 100.0 * np.concatenate(([1.0], np.cumprod(1.0 + ret)))
    vv = 0.2 + np.concatenate(([0.0], np.cumsum(dsig)))
    b3 = SH.trailing_spot_vol_beta(sp, vv, window=W)
    o3 = O.trailing_spot_vol_beta(sp, vv, window=W)
    assert_close(b3.beta[W - 1:T0 + 1], b.beta[W - 1:T0 + 1], atol=1e-15, rtol=0.0)
    assert_close(b3.beta[T0 + 1] - b.beta[T0 + 1],
                 o3["beta"][T0 + 1] - O.trailing_spot_vol_beta(spot, iv, window=W)["beta"][T0 + 1],
                 rtol=1e-9)
    assert_close(abs(b3.beta[T0 + 1] - b.beta[T0 + 1]), G10.values["perturbation_change_at_501"],
                 rtol=1e-9)


def test_append_leaves_earlier_betas_unchanged():
    spot, iv = _data()
    b = SH.trailing_spot_vol_beta(spot, iv, window=W)
    more_s, more_v = O.synthetic_spot_iv(100, BETA, seed=5, S0=float(spot[-1]), iv0=float(iv[-1]))
    b2 = SH.trailing_spot_vol_beta(np.concatenate((spot, more_s[1:])),
                                   np.concatenate((iv, more_v[1:])), window=W)
    assert b2.beta.size == N_RET + 100
    assert_close(b2.beta[W - 1:N_RET], b.beta[W - 1:], atol=1e-15, rtol=0.0)
    assert_close(b2.alpha[W - 1:N_RET], b.alpha[W - 1:], atol=1e-15, rtol=0.0)


def test_noisy_recovery_within_4_se_on_non_overlapping_windows():
    """n 1000, ret ~ N(0, .01^2), eta ~ N(0, .005^2), dsig = 0.0002 - 0.8 ret + eta, window 60: on the 16
    non-overlapping windows of each of 5 independent seeds, |beta - (-0.8)| <= 4 SE (classical slope SE;
    family-wise false-failure rate about 80 x 1e-4)."""
    idx = np.arange(W - 1, N_RET, W)
    for seed in independent_seeds(5):
        spot, iv = _data(seed=seed, iv0=5.0)                   # level only: keeps every IV >= 0
        b = SH.trailing_spot_vol_beta(spot, iv, window=W)
        dev = np.abs(b.beta[idx] - BETA)
        assert np.all(dev <= 4.0 * b.se[idx]), (seed, float(np.max(dev / b.se[idx])))
        assert_close(b.se[idx], O.trailing_spot_vol_beta(spot, iv, window=W)["se"][idx],
                     rtol=1e-11)


def test_full_sample_lookahead_is_one_regression_labelled_not_point_in_time():
    spot, iv = _data()
    b = SH.trailing_spot_vol_beta(spot, iv, window=W, lookahead="full_sample")
    want = O.full_sample_beta(spot, iv)
    assert_close(b.beta, want, rtol=1e-12)
    assert_close(b.latest, G10.values["full_sample_beta"], rtol=1e-11)
    assert b.point_in_time is False and b.lookahead == "full_sample"
    assert b.provenance["point_in_time"] is False and b.provenance["lookahead"] == "full_sample"
    assert "look-ahead" in b.diagnostics["lookahead_note"]
    assert b.window == N_RET
    pit = SH.trailing_spot_vol_beta(spot, iv, window=W)
    assert pit.point_in_time is True and pit.lookahead is None


# --------------------------------------------------------------------------------------------- #
# HAC standard errors
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("fit_intercept", [True, False])
def test_hac_se_equals_the_oracle_newey_west_per_window(fit_intercept):
    spot, iv = _data(n=160)
    b = SH.trailing_spot_vol_beta(spot, iv, window=W, hac=True, fit_intercept=fit_intercept)
    c = SH.trailing_spot_vol_beta(spot, iv, window=W, fit_intercept=fit_intercept)
    _same_nan_and_close(b.beta, c.beta, rtol=1e-15, label="beta unchanged")
    ret = spot[1:] / spot[:-1] - 1.0
    dsig = iv[1:] - iv[:-1]
    for k in (W - 1, 100, 159):
        x = ret[k - W + 1:k + 1]
        X = np.column_stack((np.ones(W), x)) if fit_intercept else x[:, None]
        o = E.ols_matrix(dsig[k - W + 1:k + 1], X, cov="HAC")
        assert_close(b.se[k], o["bse"][-1], rtol=1e-10, label=f"se[{k}]")
    assert b.diagnostics["se_kind"].startswith("HAC")
    assert b.provenance["se_kind"].startswith("HAC") and c.provenance["se_kind"] == "classical"
    f = SH.trailing_spot_vol_beta(spot, iv, window=W, hac=True, lookahead="full_sample",
                                  fit_intercept=fit_intercept)
    X = np.column_stack((np.ones(ret.size), ret)) if fit_intercept else ret[:, None]
    assert_close(f.se, E.ols_matrix(dsig, X, cov="HAC")["bse"][-1], rtol=1e-10)


# --------------------------------------------------------------------------------------------- #
# dates, stale IV runs, iv_tag
# --------------------------------------------------------------------------------------------- #
def _dates(n, start="2026-01-02"):
    return np.datetime64(start, "D") + np.arange(n)


def test_dates_must_be_identical_else_iv_is_named():
    spot, iv = _data(n=120)
    d = _dates(121)
    b = SH.trailing_spot_vol_beta(spot, iv, dates=(d, d), window=W)
    assert np.array_equal(b.dates, d[1:].astype("datetime64[us]"))
    assert b.provenance["sample_end"] == str(d[-1].astype("datetime64[us]"))
    assert b.provenance["latest_date"] == str(b.dates[b.latest_index])
    one = SH.trailing_spot_vol_beta(spot, iv, dates=d, window=W)
    _same_nan_and_close(one.beta, b.beta, rtol=1e-15, label="one dates array")
    d2 = d.astype("datetime64[us]")
    d2[50] = d2[50] + np.timedelta64(1, "h")
    with pytest.raises(ValueError, match=r"(^|[^\w.])iv\b"):
        SH.trailing_spot_vol_beta(spot, iv, dates=(d, d2), window=W)
    # dated series carry their own dates
    ps = PriceSeries(d, spot)
    pv = PriceSeries(d, iv)
    s = SH.trailing_spot_vol_beta(ps, pv, window=W)
    _same_nan_and_close(s.beta, b.beta, rtol=1e-15, label="series")
    with pytest.raises(ValueError, match=r"(^|[^\w.])iv\b"):
        SH.trailing_spot_vol_beta(ps, PriceSeries(_dates(121, "2026-01-03"), iv), window=W)
    assert SH.trailing_spot_vol_beta(spot, iv, window=W).dates is None


def test_stale_iv_runs_are_counted_and_warn():
    spot, iv = _data(n=200)
    iv = iv.copy()
    iv[101:107] = iv[100]                                     # six pairs of exactly unchanged IV
    with pytest.warns(UserWarning, match="unchanged"):
        b = SH.trailing_spot_vol_beta(spot, iv, window=W)
    count, longest = O.zero_change_runs(iv)
    assert (count, longest) == (1, 6)
    assert dict(b.diagnostics["zero_dsig_runs"]) == {"count": count, "longest": longest}
    assert any("unchanged" in w for w in b.diagnostics["warnings"])
    iv4 = iv.copy()
    iv4[105:107] = iv4[105:107] + 1e-4                        # break it into runs of 4 and 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        b4 = SH.trailing_spot_vol_beta(spot, iv4, window=W)
    assert dict(b4.diagnostics["zero_dsig_runs"]) == dict(zip(("count", "longest"),
                                                              O.zero_change_runs(iv4)))
    assert b4.diagnostics["warnings"] == ()


@pytest.mark.parametrize("run, warns", [(5, True), (4, False)])
def test_stale_iv_warning_threshold_is_exactly_five_pairs(run, warns):
    """GS7 boundary (contract §0.3, §9.2; review R5-04): a run of exactly 5 unchanged-IV pairs
    warns, 4 does not.
    Setting iv[101:101+run] = iv[100] makes `run` consecutive zero changes (pairs 100->101, ...);
    the expected count and length are this hand construction, not the code's diagnostics."""
    spot, iv = _data(n=200)
    iv = iv.copy()
    iv[101:101 + run] = iv[100]
    assert int(np.sum(np.diff(iv) == 0.0)) == run              # the noise series has no other ties
    if warns:
        with pytest.warns(UserWarning, match="unchanged"):
            b = SH.trailing_spot_vol_beta(spot, iv, window=W)
        assert any("unchanged" in w for w in b.diagnostics["warnings"])
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            b = SH.trailing_spot_vol_beta(spot, iv, window=W)
        assert b.diagnostics["warnings"] == ()
    assert dict(b.diagnostics["zero_dsig_runs"]) == {"count": 1, "longest": run}


@pytest.mark.parametrize("tag", SH.IV_TAGS)
def test_iv_tag_is_recorded(tag):
    spot, iv = _data(n=100)
    b = SH.trailing_spot_vol_beta(spot, iv, window=W, iv_tag=tag)
    assert b.provenance["iv_tag"] == tag
    assert b.provenance["estimator"] == "rolling_ols" and b.provenance["return_kind"] == "simple"
    assert b.return_kind == "simple"
    if tag == "atm_constant_maturity":
        assert "GV-30" in b.diagnostics["iv_tag_note"]


# --------------------------------------------------------------------------------------------- #
# result object and input policy
# --------------------------------------------------------------------------------------------- #
def test_result_object_contract():
    spot, iv = _data(n=100)
    b = SH.trailing_spot_vol_beta(spot, iv, window=W)
    assert b.measure == "P"
    assert set(b.units) >= {"beta", "alpha", "se", "n_obs"}
    for arr in (b.beta, b.alpha, b.se, b.n_obs):
        assert not arr.flags.writeable
        with pytest.raises(ValueError):
            arr[0] = 1.0
    assert isinstance(b.latest, float) and isinstance(b.latest_index, int)
    with pytest.raises(dataclasses.FrozenInstanceError):
        b.window = 3
    with pytest.raises(TypeError):
        b.provenance["iv_tag"] = "x"
    assert "beta[k-1]" in b.diagnostics["signal_note"]
    again = SH.trailing_spot_vol_beta(spot, iv, window=W)
    assert b != again and b == b


@pytest.mark.parametrize("kw, name", [
    ({"spot": [100.0]}, "spot"),
    ({"spot": [[100.0, 101.0]]}, "spot"),
    ({"spot": "100"}, "spot"),
    ({"spot": [True, False]}, "spot"),
    ({"spot": [100.0, 0.0, 101.0]}, "spot"),
    ({"spot": [100.0, np.inf, 101.0]}, "spot"),
    ({"iv": [0.2, 0.21]}, "iv"),
    ({"iv": [0.2, -0.01, 0.2]}, "iv"),
    ({"iv": [0.2, np.inf, 0.2]}, "iv"),
    ({"window": 1}, "window"),
    ({"window": 60.0}, "window"),
    ({"window": True}, "window"),
    ({"window": 3}, "window"),                    # longer than the 2 pairs
    ({"min_obs": 1}, "min_obs"),
    ({"min_obs": 3}, "min_obs"),
    ({"fit_intercept": 1}, "fit_intercept"),
    ({"hac": "yes"}, "hac"),
    ({"lookahead": "paper"}, "lookahead"),
    ({"iv_tag": "sticky_delta"}, "iv_tag"),
    ({"dates": ["2026-01-02", "2026-01-01", "2026-01-05"]}, "dates"),
    ({"dates": ["2026-01-02", "2026-01-05"]}, "dates"),
])
def test_input_policy(kw, name):
    args = {"spot": [100.0, 101.0, 99.0], "iv": [0.2, 0.21, 0.22], "window": 2,
            "fit_intercept": False}
    args.update(kw)
    s, v = args.pop("spot"), args.pop("iv")
    with pytest.raises(ValueError, match=rf"(^|[^\w.]){name}\b"):
        SH.trailing_spot_vol_beta(s, v, **args)


def test_q_labelled_series_is_refused():
    d = _dates(3)
    with pytest.raises(ValueError, match="spot"):
        SH.trailing_spot_vol_beta(PriceSeries(d, [100.0, 101.0, 99.0], measure="Q"),
                                  [0.2, 0.21, 0.22], window=2, fit_intercept=False)


def test_constant_spot_window_is_nan_not_an_error():
    spot = np.full(80, 100.0)
    iv = 0.2 + 0.001 * np.arange(80)
    b = SH.trailing_spot_vol_beta(spot, iv, window=20)
    assert np.isnan(b.beta).all() and math.isnan(b.latest) and b.latest_index == -1
    assert b.diagnostics["var_x_zero"] == 80 - 20
