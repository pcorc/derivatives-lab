"""``statarb.cointegration.rolling_s_score`` and ``rolling_eigenportfolio_returns`` (Phase 8 contract §0.3 SA6,
§6.1, §6.2 SA-G13).

Goldens: the oracle per-t loop ``_p8_oracle.statarb.rolling_s_score_loop`` (lstsq residuals, ``linregress`` AR(1))
and the single-window ``s_score_window``; the AL identity s_T = −m/σ_eq (seed 3, W 60: 1.099369023588; rtol 1e-12);
NaN before the first full window (row window − 1 is the first valid row); point-in-time: a future perturbation
after t0 leaves s[:t0 + 1] bit-identical and appending bars leaves earlier outputs bit-identical
(``assert_array_equal``: identity of computation, not a golden).

``rolling_eigenportfolio_returns``: each row equals R[t] · Q_t of the oracle's corr-PCA on the window (t − W, t]
aligned to the previous window, NaN before row window − 1; point-in-time likewise.

Sources: Phase 8 interface contract §0.3 SA3, SA6, §0.5 point-in-time (1), §6.1, §6.2 SA-G13, SA-G18; ERRATA MS-39.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.statarb.cointegration import RollingSScore, rolling_eigenportfolio_returns, rolling_s_score
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import statarb as O


def _panel(T=140, N=3, seed=17):
    rng = np.random.default_rng(seed)
    F = 0.01 * rng.standard_normal((T, 2))
    R = 0.0002 + F @ np.array([[1.0, 0.5, -0.3], [0.2, -0.8, 1.1]])[:, :N] + 0.01 * rng.standard_normal((T, N))
    return R, F


def test_sa_g13_single_window_identity():
    r, f = O.al_window_fixture()
    res = rolling_s_score(r, f, window=60)
    assert isinstance(res, RollingSScore) and res.s.shape == (60, 1)
    assert np.isnan(res.s[:59]).all() and res.codes[59, 0] == "ok"
    ref = O.s_score_window(r, f)
    assert_close(res.s[59, 0], O.GOLDENS["SA-G13"].values["s_T"], rtol=1e-12, label="stored s_T")
    assert_close(res.s[59, 0], ref["s"], rtol=1e-12, label="vs oracle window")
    assert_close(res.s[59, 0], -res.m[59, 0] / res.sigma_eq[59, 0], rtol=1e-12, label="s_T = −m/σ_eq")
    assert res.diagnostics["max_abs_X_last"] < 1e-14


def test_equals_the_oracle_loop():
    R, F = _panel()
    W = 30
    res = rolling_s_score(R, F, window=W)
    ref = O.rolling_s_score_loop(R, F, window=W)
    for key in ("s", "kappa", "m", "sigma_eq", "b"):
        got, want = np.asarray(getattr(res, key)), ref[key]
        assert np.array_equal(np.isnan(got), np.isnan(want)), key
        m = ~np.isnan(want)
        assert_close(got[m], want[m], rtol=1e-9, atol=1e-14, label=key)
    assert np.array_equal(res.codes, ref["codes"].astype(str))
    assert res.window == W and res.measure == "P" and res.point_in_time is True
    assert "act" in res.signal_note and res.diagnostics["first_valid_index"] == W - 1


def test_point_in_time_perturbation_and_append_are_bit_identical():
    R, F = _panel(T=160)
    W, t0 = 30, 90
    base = rolling_s_score(R, F, window=W)
    rng = np.random.default_rng(3)
    R2, F2 = R.copy(), F.copy()
    R2[t0 + 1:] += rng.standard_normal((R.shape[0] - t0 - 1, R.shape[1]))
    F2[t0 + 1:] *= 3.0
    pert = rolling_s_score(R2, F2, window=W)
    for key in ("s", "kappa", "m", "sigma_eq", "b"):
        np.testing.assert_array_equal(np.asarray(getattr(pert, key))[: t0 + 1],
                                      np.asarray(getattr(base, key))[: t0 + 1])
    assert not np.allclose(pert.s[t0 + 1], base.s[t0 + 1], equal_nan=True)
    short = rolling_s_score(R[:60], F[:60], window=W)
    longer = rolling_s_score(R[:160], F[:160], window=W)          # 100 bars appended
    for key in ("s", "kappa", "b"):
        np.testing.assert_array_equal(np.asarray(getattr(longer, key))[:60], np.asarray(getattr(short, key)))


def test_dt_and_ddof_are_passed_through():
    r, f = O.al_window_fixture()
    a = rolling_s_score(r, f, window=60, ddof=0)
    ref = O.s_score_window(r, f, ddof=0)
    assert_close(a.s[59, 0], ref["s"], rtol=1e-11)
    b = rolling_s_score(r, f, window=60, dt=1 / 52)
    c = rolling_s_score(r, f, window=60)
    assert_close(b.kappa[59, 0], c.kappa[59, 0] * 52 / 252, rtol=1e-14)


def test_rolling_eigenportfolio_returns_matches_a_loop_and_is_point_in_time():
    R = O.planted_factor_returns(90, 12, 2, 0.6, 21)[0] * 0.01
    W, k = 40, 2
    F, al = rolling_eigenportfolio_returns(R, window=W, k=k)
    assert F.shape == (90, 2) and np.isnan(F[: W - 1]).all() and np.isfinite(F[W - 1:]).all()
    assert len(al) == 90 and all(a is None for a in al[:W]) and al[W] is not None
    V_prev = None
    for t in range(W - 1, 90):
        p = O.corr_pca(R[t - W + 1:t + 1])
        V, Q = p["vectors"][:, :k], O.al_weights(p["vectors"][:, :k], p["sd"])
        if V_prev is not None:
            a = O.align_eigenvectors(V_prev, V)
            V, Q = a["aligned"], Q[:, a["order"]] * a["signs"]
        assert_close(F[t], R[t] @ Q, rtol=1e-9, atol=1e-13, label=f"F[{t}]")
        V_prev = V
    R2 = R.copy()
    R2[70:] *= -2.0
    F2, _ = rolling_eigenportfolio_returns(R2, window=W, k=k)
    np.testing.assert_array_equal(F2[:70], F[:70])
    assert not F.flags.writeable


def test_input_policy():
    R, F = _panel()
    with pytest.raises(ValueError, match="window"):
        rolling_s_score(R, F, window=1)
    with pytest.raises(ValueError, match="window"):
        rolling_s_score(R, F, window=4)                         # k + 3 = 5 needed
    with pytest.raises(ValueError, match="window"):
        rolling_s_score(R, F, window=141)
    with pytest.raises(ValueError, match="window"):
        rolling_s_score(R, F, window=30.0)
    with pytest.raises(ValueError, match="R"):
        rolling_s_score(np.where(R > 0.02, np.nan, R), F, window=30)
    with pytest.raises(ValueError, match="F"):
        rolling_s_score(R, np.where(F > 0.02, np.inf, F), window=30)
    with pytest.raises(ValueError, match="one row per row"):
        rolling_s_score(R, F[:-1], window=30)
    with pytest.raises(ValueError, match="dt"):
        rolling_s_score(R, F, window=30, dt=0.0)
    with pytest.raises(ValueError, match="k"):
        rolling_eigenportfolio_returns(R, window=30, k=4)
    with pytest.raises(ValueError, match="k"):
        rolling_eigenportfolio_returns(R, window=30, k=0)
    with pytest.raises(ValueError, match="window"):
        rolling_eigenportfolio_returns(R, window=200, k=1)
