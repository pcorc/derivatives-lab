"""Point-in-time Kalman hedge ratio (plan Phase 1, TR-P1-04; ERRATA MS-24).

Defects covered (IMPLEMENTATION_PLAN §1.2, "H" row for statarb/hedge_ratios.py):

1. look-ahead: the old ``KalmanHedgeRatio.fit`` set beta0 and R from a full-sample regression of
   dy on dx, so the filtered output at t = 0 depended on data at t = n - 1;
2. same-bar leakage: beta_{t|t} uses y_t, so a bar-t signal built from it leaks; the one-step
   predicted state (alpha_{t|t-1}, beta_{t|t-1}) must be exposed;
3. MS-24: the gain path depends on (Q/R, P0/R), not on Q/R alone.

Review round (p1_review r0): degenerate burn-in R (flat y) must not silently mis-scale the z-score;
missing observations after the burn-in use the predict-only Kalman step (NaN in the burn-in or any
inf raises); appending data leaves earlier outputs unchanged (n_init independent of the sample
length); lookahead='full_sample' rejects an explicit n_init and reports its alpha0 window; the
rolling-OLS same-bar caveat is documented.

Golden values come from the simulated truth, from model-free Kalman identities, or from an
independent batch Gaussian-conditioning oracle written below (no recursion shared with the code).
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

import dlab.statarb.hedge_ratios as hr_module
from dlab.statarb import KalmanHedgeRatio, hedge_ratio_report, ols_hedge_ratio, rolling_ols
from dlab.tests._helpers import assert_close, independent_seeds

N_INIT = 60  # the documented default burn-in length
PER_T_KEYS = ("alpha", "beta", "innovations", "innovation_var",
              "alpha_pred", "beta_pred", "spread_pred", "zscore_pred")


# ---------------------------------------------------------------------------
# data and independent oracles
# ---------------------------------------------------------------------------

def _pair(n: int, rng: np.random.Generator, *, beta: float = 1.7, alpha: float = 5.0,
          phi: float = 0.92, x0: float = 100.0, x_step: float = 1.0, noise: float = 1.0):
    """Cointegrated pair: x a random walk, y = alpha + beta x + OU spread."""
    x = x0 + np.cumsum(rng.standard_normal(n) * x_step)
    e = rng.standard_normal(n) * noise
    u = np.zeros(n)
    for t in range(1, n):
        u[t] = phi * u[t - 1] + e[t]
    return alpha + beta * x + u, x


def _burn_in_init(y, x, n_init):
    """Point-in-time initial state from y[:n_init], x[:n_init] only (the documented estimator):
    beta0 = sum(dx dy)/sum(dx^2); R = 0.5 var(dy - beta0 dx, ddof=1); alpha0 = ybar - beta0 xbar."""
    yb, xb = np.asarray(y[:n_init], float), np.asarray(x[:n_init], float)
    dy, dx = np.diff(yb), np.diff(xb)
    b0 = float(np.sum(dx * dy) / np.sum(dx * dx))
    R = 0.5 * float(np.var(dy - b0 * dx, ddof=1))
    a0 = float(np.mean(yb) - b0 * np.mean(xb))
    return a0, b0, R


def _oracle_gaussian_conditioning(y, x, m0, P0, Q, R, observed=None):
    """Filtered E[theta_k | y_obs, j <= k], predicted E[theta_k | y_obs, j < k] and
    Var(y_k | y_obs, j < k) by direct conditioning of the joint Gaussian (theta, y) -- no Kalman
    recursion. ``observed`` (bool mask, default all True) drops missing bars from every
    conditioning set; pvar is NaN at a missing bar.

    theta_0 ~ N(m0, P0 + Q), theta_k = theta_{k-1} + w_k, w ~ N(0, Q)
      => Cov(theta_i, theta_j) = P0 + (min(i, j) + 1) Q;
    y_k = [1, x_k] theta_k + e_k, e ~ N(0, R).
    """
    y = np.asarray(y, float)
    T = y.size
    obs = np.ones(T, bool) if observed is None else np.asarray(observed, bool)
    xx = np.where(obs, np.asarray(x, float), 0.0)       # x at a missing bar is never used
    yy = np.where(obs, y, 0.0)
    H = np.column_stack([np.ones(T), xx])
    idx = np.arange(T)
    mins = np.minimum.outer(idx, idx) + 1.0
    C = P0[None, None, :, :] + mins[:, :, None, None] * Q[None, None, :, :]
    Cyy = np.einsum("ia,ijab,jb->ij", H, C, H) + R * np.eye(T)
    Cty = np.einsum("kjab,jb->kja", C, H)
    resid = yy - H @ m0
    filt = np.empty((T, 2))
    pred = np.empty((T, 2))
    pvar = np.full(T, np.nan)
    for k in range(T):
        s = np.flatnonzero(obs[: k + 1])
        filt[k] = m0 + (Cty[k, s].T @ np.linalg.solve(Cyy[np.ix_(s, s)], resid[s])
                        if s.size else 0.0)
        s = np.flatnonzero(obs[:k])
        if s.size:
            pred[k] = m0 + Cty[k, s].T @ np.linalg.solve(Cyy[np.ix_(s, s)], resid[s])
            c = Cyy[k, s]
            v = Cyy[k, k] - c @ np.linalg.solve(Cyy[np.ix_(s, s)], c)
        else:
            pred[k] = m0
            v = Cyy[k, k]
        if obs[k]:
            pvar[k] = v
    return filt, pred, pvar


def _assert_same_prefix(a, b, t0, label):
    """Outputs at t <= t0 agree to 1e-12 (identical NaN pattern, then values)."""
    a = np.asarray(a, float)[: t0 + 1]
    b = np.asarray(b, float)[: t0 + 1]
    na, nb = np.isnan(a), np.isnan(b)
    assert np.array_equal(na, nb), f"{label}: NaN pattern differs at t <= {t0}"
    if (~na).any():
        assert_close(a[~na], b[~na], atol=1e-12, rtol=1e-12, label=f"{label} (t <= {t0})")


# ---------------------------------------------------------------------------
# defect 1: look-ahead in the initialization
# ---------------------------------------------------------------------------

@pytest.mark.invariant
@pytest.mark.parametrize("t0", [0, 30, N_INIT - 1, N_INIT, N_INIT + 17, 250])
def test_future_perturbation_leaves_past_outputs_unchanged(t0):
    """Defect 1 (TR-P1-04): every output at t <= t0 is unchanged when data after t0 is replaced.
    For t0 < n_init - 1 the perturbation reaches into the burn-in, so only the (all-NaN) prefix
    is compared."""
    g_data, g_noise = independent_seeds(2, base=11)
    y, x = _pair(400, g_data)
    y2, x2 = y.copy(), x.copy()
    k = y.size - t0 - 1
    y2[t0 + 1:] = 1e3 * g_noise.standard_normal(k)
    x2[t0 + 1:] = 1e3 * g_noise.standard_normal(k)
    a = KalmanHedgeRatio(q_scale=1e-5).fit(y, x)
    b = KalmanHedgeRatio(q_scale=1e-5).fit(y2, x2)
    for key in PER_T_KEYS:
        _assert_same_prefix(a[key], b[key], t0, key)
        if t0 < N_INIT:
            assert np.all(np.isnan(a[key][: t0 + 1])), f"{key}: burn-in prefix must be NaN"
    if t0 < N_INIT - 1:
        return
    # the burn-in quantities are known at t = n_init - 1 and must not move either
    assert_close(a["R"], b["R"], atol=1e-15, rtol=1e-12, label="R")
    for key in ("alpha0", "beta0", "R"):
        assert_close(a["init"][key], b["init"][key], atol=1e-15, rtol=1e-12, label=f"init {key}")


@pytest.mark.invariant
@pytest.mark.parametrize("n_init", [8, N_INIT])
def test_appending_data_leaves_earlier_outputs_unchanged(n_init):
    """Review r0[2]: n_init is never a function of the sample length, so fitting a prefix
    y[:m], x[:m] reproduces the first m outputs of the full fit exactly (append invariance).
    A length-dependent burn-in (e.g. the legacy alpha0 window max(8, min(60, n // 5))) fails this
    although it passes the fixed-length future-perturbation test."""
    (g,) = independent_seeds(1, base=16)
    y, x = _pair(400, g)
    full = KalmanHedgeRatio(n_init=n_init).fit(y, x)
    for m in (n_init + 1, n_init + 2, 2 * n_init + 3, 150, 299):
        part = KalmanHedgeRatio(n_init=n_init).fit(y[:m], x[:m])
        for key in PER_T_KEYS:
            assert np.asarray(part[key]).shape == (m,)
            _assert_same_prefix(part[key], full[key], m - 1, f"{key} (m={m})")
        for key in ("alpha0", "beta0", "R"):
            assert_close(part["init"][key], full["init"][key], atol=1e-15, rtol=1e-12,
                         label=f"init {key} (m={m})")
        assert part["init"]["window"] == full["init"]["window"] == (0, n_init)


@pytest.mark.invariant
def test_full_sample_init_requires_flag_and_is_labelled_lookahead():
    """Defect 1: the legacy full-sample initialization survives only behind lookahead='full_sample',
    is labelled as look-ahead, and does leak (its early outputs move with future data)."""
    g_data, g_noise = independent_seeds(2, base=12)
    y, x = _pair(400, g_data)
    default = KalmanHedgeRatio().fit(y, x)
    assert default["lookahead"] is None and default["point_in_time"] is True
    leaky = KalmanHedgeRatio(lookahead="full_sample").fit(y, x)
    assert leaky["lookahead"] == "full_sample" and leaky["point_in_time"] is False
    assert np.all(np.isfinite(leaky["beta"]))          # starts at t = 0 by construction
    y2, x2 = y.copy(), x.copy()
    y2[200:] = 1e3 * g_noise.standard_normal(200)
    x2[200:] = 1e3 * g_noise.standard_normal(200)
    leaky2 = KalmanHedgeRatio(lookahead="full_sample").fit(y2, x2)
    assert np.max(np.abs(leaky["beta"][:10] - leaky2["beta"][:10])) > 1e-3


def test_full_sample_mode_rejects_n_init_and_reports_alpha0_window():
    """Review r0[5]: n_init has no meaning under lookahead='full_sample' and must not be silently
    ignored; the init block reports the beta0/R window (full sample) and the alpha0 window (the
    legacy leading window w = max(8, min(60, n // 5))) separately."""
    with pytest.raises(ValueError, match="n_init is not used with lookahead='full_sample'"):
        KalmanHedgeRatio(n_init=100, lookahead="full_sample")
    with pytest.raises(ValueError, match="n_init is not used with lookahead='full_sample'"):
        KalmanHedgeRatio(n_init=60, lookahead="full_sample")
    (g,) = independent_seeds(1, base=17)
    n = 200
    y, x = _pair(n, g)
    out = KalmanHedgeRatio(lookahead="full_sample").fit(y, x)
    w = max(8, min(60, n // 5))                         # = 40 here, distinct from n_init = 60
    dy, dx = np.diff(y), np.diff(x)
    b0 = float(np.sum(dx * dy) / np.sum(dx * dx))
    a0 = float(np.mean(y[:w]) - b0 * np.mean(x[:w]))
    assert out["n_init"] is None and out["first_valid"] == 0
    assert out["init"]["window"] == (0, n)
    assert out["init"]["alpha0_window"] == (0, w)
    assert_close(out["init"]["beta0"], b0, atol=1e-12, rtol=1e-12, label="beta0 (full sample)")
    assert_close(out["init"]["alpha0"], a0, atol=1e-10, rtol=1e-12, label="alpha0 (leading w)")
    pit = KalmanHedgeRatio().fit(y, x)
    assert pit["init"]["window"] == pit["init"]["alpha0_window"] == (0, N_INIT)
    assert KalmanHedgeRatio(lookahead="full_sample").n_init is None


def test_burn_in_rows_are_nan_then_finite():
    """Defect 1: no filtered or predicted estimate exists before the burn-in ends."""
    (g,) = independent_seeds(1, base=13)
    y, x = _pair(300, g)
    for n_init in (8, N_INIT, 137):
        out = KalmanHedgeRatio(n_init=n_init).fit(y, x)
        assert out["n_init"] == n_init and out["first_valid"] == n_init
        for key in PER_T_KEYS:
            arr = np.asarray(out[key])
            assert arr.shape == y.shape, key
            assert np.all(np.isnan(arr[:n_init])), f"{key}: burn-in rows must be NaN"
            assert np.all(np.isfinite(arr[n_init:])), f"{key}: post-burn-in rows must be finite"
    assert KalmanHedgeRatio().n_init == N_INIT


def test_burn_in_init_uses_only_the_burn_in_window():
    """Defect 1: (alpha0, beta0, R) equal the window estimator on y[:n_init], x[:n_init] only."""
    (g,) = independent_seeds(1, base=14)
    y, x = _pair(500, g)
    for n_init in (20, N_INIT):
        out = KalmanHedgeRatio(n_init=n_init).fit(y, x)
        a0, b0, R = _burn_in_init(y, x, n_init)
        assert_close(out["init"]["alpha0"], a0, atol=1e-10, rtol=1e-12, label="alpha0")
        assert_close(out["init"]["beta0"], b0, atol=1e-12, rtol=1e-12, label="beta0")
        assert_close(out["init"]["R"], R, atol=1e-14, rtol=1e-12, label="R")
        assert_close(out["R"], R, atol=1e-14, rtol=1e-12, label="R used")
        assert out["init"]["window"] == (0, n_init)
        # the first prediction is the burn-in state itself
        assert_close(out["beta_pred"][n_init], b0, atol=1e-12, rtol=1e-12,
                     label="beta_pred[n_init]")
        assert_close(out["alpha_pred"][n_init], a0, atol=1e-10, rtol=1e-12,
                     label="alpha_pred[n_init]")


def test_user_R_override_is_kept():
    """Defect 1: a user-supplied R replaces the burn-in R (the override survives the fix)."""
    (g,) = independent_seeds(1, base=15)
    y, x = _pair(200, g)
    out = KalmanHedgeRatio(R=0.37).fit(y, x)
    assert_close(out["R"], 0.37, atol=1e-15, rtol=1e-15, label="R override")
    assert out["init"]["R_source"] == "user"
    assert KalmanHedgeRatio().fit(y, x)["init"]["R_source"] == "burn-in"


# ---------------------------------------------------------------------------
# defect 2: same-bar leakage -> one-step-predicted state
# ---------------------------------------------------------------------------

@pytest.mark.invariant
def test_predicted_state_ignores_same_bar_data():
    """Defect 2: alpha_pred[t], beta_pred[t] do not move when y[t], x[t] are perturbed;
    the filtered beta[t] does (that is the same-bar leak)."""
    (g,) = independent_seeds(1, base=21)
    y, x = _pair(300, g)
    t1 = 150
    y2, x2 = y.copy(), x.copy()
    y2[t1] += 5.0
    x2[t1] += 3.0
    a = KalmanHedgeRatio().fit(y, x)
    b = KalmanHedgeRatio().fit(y2, x2)
    for key in ("alpha_pred", "beta_pred"):
        _assert_same_prefix(a[key], b[key], t1, key)
    for key in ("alpha", "beta"):
        _assert_same_prefix(a[key], b[key], t1 - 1, key)
    assert abs(a["beta"][t1] - b["beta"][t1]) > 1e-6


@pytest.mark.invariant
def test_prediction_is_previous_filtered_state():
    """Defect 2: random-walk transition (F = I) => theta_{t+1|t} = theta_{t|t}; the predicted
    spread is y_t - alpha_pred_t - beta_pred_t x_t and equals the innovation."""
    (g,) = independent_seeds(1, base=22)
    y, x = _pair(300, g)
    out = KalmanHedgeRatio(q_scale=(1e-6, 1e-4)).fit(y, x)
    nxt = slice(N_INIT + 1, None)
    prv = slice(N_INIT, -1)
    assert_close(out["beta_pred"][nxt], out["beta"][prv], atol=1e-14, rtol=1e-14, label="beta_pred")
    assert_close(out["alpha_pred"][nxt], out["alpha"][prv], atol=1e-12, rtol=1e-14,
                 label="alpha_pred")
    v = y - out["alpha_pred"] - out["beta_pred"] * x
    s = slice(N_INIT, None)
    assert_close(out["spread_pred"][s], v[s], atol=1e-9, rtol=1e-12, label="spread_pred")
    assert_close(out["innovations"][s], v[s], atol=1e-9, rtol=1e-12, label="innovations")
    z = v / np.sqrt(out["innovation_var"])
    assert_close(out["zscore_pred"][s], z[s], atol=1e-9, rtol=1e-12, label="zscore_pred")


@pytest.mark.invariant
def test_filtered_residual_is_shrunk_innovation():
    """Defect 2: y_t - alpha_{t|t} - beta_{t|t} x_t = (R / S_t) v_t, mechanically shrunk toward 0 --
    why a bar-t spread built from the filtered state is not a valid signal."""
    (g,) = independent_seeds(1, base=23)
    y, x = _pair(300, g)
    out = KalmanHedgeRatio().fit(y, x)
    post = (y - out["alpha"] - out["beta"] * x)[N_INIT:]
    shrunk = (out["innovations"] * out["R"] / out["innovation_var"])[N_INIT:]
    assert_close(post, shrunk, atol=1e-8, rtol=1e-8, label="posterior residual")
    assert np.all(np.abs(post) <= np.abs(out["innovations"][N_INIT:]) + 1e-12)


# ---------------------------------------------------------------------------
# cross-validation against an independent oracle
# ---------------------------------------------------------------------------

@pytest.mark.crossval
@pytest.mark.parametrize("q_scale", [0.0, (1e-4, 1e-3)])
def test_filter_matches_gaussian_conditioning_oracle(q_scale):
    """Filtered/predicted states and innovation variances equal batch Gaussian conditioning
    (q_scale = 0 is the static Bayesian regression limit)."""
    (g,) = independent_seeds(1, base=31)
    n_init, T = 30, 40
    y, x = _pair(n_init + T, g, beta=1.5, alpha=1.0, x0=10.0, x_step=0.5, noise=0.3)
    p0_scale = 1e3
    out = KalmanHedgeRatio(q_scale=q_scale, n_init=n_init, p0_scale=p0_scale).fit(y, x)
    a0, b0, R = _burn_in_init(y, x, n_init)
    qs = np.broadcast_to(np.asarray(q_scale, float), (2,))
    filt, pred, pvar = _oracle_gaussian_conditioning(
        y[n_init:], x[n_init:], np.array([a0, b0]), p0_scale * R * np.eye(2), np.diag(qs * R), R)
    s = slice(n_init, None)
    # observed agreement ~1e-10 (alpha) / ~1e-11 (beta); tolerances leave ~100x headroom
    assert_close(out["alpha"][s], filt[:, 0], atol=1e-8, rtol=1e-8, label="alpha_filt")
    assert_close(out["beta"][s], filt[:, 1], atol=1e-8, rtol=1e-8, label="beta_filt")
    assert_close(out["alpha_pred"][s], pred[:, 0], atol=1e-8, rtol=1e-8, label="alpha_pred")
    assert_close(out["beta_pred"][s], pred[:, 1], atol=1e-8, rtol=1e-8, label="beta_pred")
    assert_close(out["innovation_var"][s], pvar, atol=1e-9, rtol=1e-7, label="innovation_var")


# ---------------------------------------------------------------------------
# defect 3: MS-24 -- the gain depends on (Q/R, P0/R)
# ---------------------------------------------------------------------------

@pytest.mark.invariant
def test_ms24_state_path_invariant_to_R_level_when_P0_scales_with_R():
    """MS-24: with Q = q R and P0 = p0 R the gains depend only on (q, p0), so rescaling R leaves
    every state path unchanged and scales the innovation variance by the same factor."""
    (g,) = independent_seeds(1, base=41)
    y, x = _pair(300, g)
    lo = KalmanHedgeRatio(R=0.2).fit(y, x)
    hi = KalmanHedgeRatio(R=20.0).fit(y, x)
    s = slice(N_INIT, None)
    for key in ("alpha", "beta", "alpha_pred", "beta_pred"):
        assert_close(hi[key][s], lo[key][s], atol=1e-9, rtol=1e-9, label=key)
    assert_close(hi["innovation_var"][s] / lo["innovation_var"][s], 100.0, rtol=1e-9,
                 label="innovation_var ratio")


@pytest.mark.invariant
def test_ms24_gain_path_depends_on_P0_over_R():
    """MS-24: at fixed Q/R the path still moves with P0/R (p0_scale); and, re-verified with the
    independent oracle, an absolute (R-free) P0 makes the path depend on R at fixed Q/R."""
    (g,) = independent_seeds(1, base=42)
    y, x = _pair(300, g)
    wide = KalmanHedgeRatio(p0_scale=1e3).fit(y, x)
    tight = KalmanHedgeRatio(p0_scale=1e-2).fit(y, x)
    early = slice(N_INIT, N_INIT + 20)
    assert np.max(np.abs(wide["beta"][early] - tight["beta"][early])) > 1e-3
    # oracle check of the erratum itself: P0 fixed at 10*I, Q/R fixed at 1e-4
    a0, b0, _ = _burn_in_init(y, x, N_INIT)
    yy, xx = y[N_INIT:N_INIT + 30], x[N_INIT:N_INIT + 30]
    m0, P0 = np.array([a0, b0]), 10.0 * np.eye(2)
    f1, _, _ = _oracle_gaussian_conditioning(yy, xx, m0, P0, 1e-4 * 0.5 * np.eye(2), 0.5)
    f2, _, _ = _oracle_gaussian_conditioning(yy, xx, m0, P0, 1e-4 * 50.0 * np.eye(2), 50.0)
    assert np.max(np.abs(f1[:, 1] - f2[:, 1])) > 1e-3
    doc = KalmanHedgeRatio.__doc__
    assert "MS-24" in doc and "P0/R" in doc
    assert "no-look-ahead initialization" not in doc


# ---------------------------------------------------------------------------
# tracking still works after the burn-in
# ---------------------------------------------------------------------------

def test_drifting_beta_tracked_after_burn_in():
    """Defect 1 fix keeps the filter useful: a linearly drifting beta (1 -> 2) is tracked by the
    filtered and by the tradeable predicted beta, and both beat frozen OLS at the end."""
    rng = np.random.default_rng(3)                      # the legacy scenario, truth known
    n = 2000
    x = np.cumsum(rng.standard_normal(n)) + 200.0
    beta_path = np.linspace(1.0, 2.0, n)
    y = 3.0 + beta_path * x + rng.standard_normal(n) * 0.5
    out = KalmanHedgeRatio(q_scale=(1e-9, 1e-4)).fit(y, x)
    truth_tail = beta_path[-200:].mean()
    static = ols_hedge_ratio(y, x, cointegration_test=False).beta
    for key in ("beta", "beta_pred"):
        tail = out[key][-200:].mean()
        assert abs(tail - truth_tail) < 0.05, (key, tail, truth_tail)
        assert abs(tail - 2.0) < abs(static - 2.0)
        rmse = float(np.sqrt(np.mean((out[key][500:] - beta_path[500:]) ** 2)))
        assert rmse < 0.05, (key, rmse)


# ---------------------------------------------------------------------------
# input policy and the report
# ---------------------------------------------------------------------------

def test_input_validation():
    """Invalid configuration or data raises ValueError (no silent failure)."""
    (g,) = independent_seeds(1, base=51)
    y, x = _pair(100, g)
    with pytest.raises(ValueError, match=r"n_init=100 must be < len\(y\)=100"):
        KalmanHedgeRatio(n_init=100).fit(y, x)        # nothing left to filter
    with pytest.raises(ValueError, match=r"n_init=150 must be < len\(y\)=100"):
        KalmanHedgeRatio(n_init=150).fit(y, x)
    for bad in (60.5, True, "60"):
        with pytest.raises(ValueError, match="n_init must be an integer"):
            KalmanHedgeRatio(n_init=bad)
    for bad in (7, 0, -5):
        with pytest.raises(ValueError, match="n_init must be >= 8"):
            KalmanHedgeRatio(n_init=bad)
    for bad in ("paper", True, "full"):
        with pytest.raises(ValueError, match="lookahead must be None"):
            KalmanHedgeRatio(lookahead=bad)
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="R must be a finite positive number"):
            KalmanHedgeRatio(R=bad)
        with pytest.raises(ValueError, match="p0_scale must be a finite positive number"):
            KalmanHedgeRatio(p0_scale=bad)
    for bad in (-1e-5, (1e-5, -1e-5), (1e-5, 1e-5, 1e-5), float("nan")):
        with pytest.raises(ValueError, match="q_scale must be a finite non-negative"):
            KalmanHedgeRatio(q_scale=bad)
    with pytest.raises(ValueError, match="equal length"):
        KalmanHedgeRatio().fit(y, x[:-1])


def test_flat_burn_in_raises_instead_of_misscaling_zscores():
    """Review r0[0]: y flat over the burn-in makes the burn-in R estimate 0. Flooring it at 1e-12
    left the state paths intact (MS-24) but inflated innovation_var^-1/2 and zscore_pred by
    ~sqrt(R_true / 1e-12) for the whole series (median |z| ~ 7.6e5 in the review). fit() must
    raise and ask for an explicit R; with R= the filter runs and the z-scores are O(1)."""
    (g,) = independent_seeds(1, base=54)
    y, x = _pair(600, g)
    y[:N_INIT] = y[0]                                   # stale / forward-filled pre-listing quote
    with pytest.raises(ValueError, match=r"burn-in R estimate is degenerate.*pass an explicit R="):
        KalmanHedgeRatio().fit(y, x)
    flat = np.full(300, 7.0)                            # flat over the whole full-sample window
    with pytest.raises(ValueError, match="burn-in R estimate is degenerate"):
        KalmanHedgeRatio(lookahead="full_sample").fit(flat, x[:300])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = KalmanHedgeRatio(R=0.5).fit(y, x)
    assert out["init"]["R_source"] == "user"
    assert out["init"]["R_burn_in_degenerate"] is True
    assert_close(out["init"]["R_burn_in"], 0.0, atol=1e-12, rtol=0.0, label="raw burn-in R")
    z = out["zscore_pred"][N_INIT:]
    assert np.all(np.isfinite(z))
    # spread sd = 1 / sqrt(1 - 0.92^2) ~ 2.55 against R = 0.5: |z| of order a few, not 1e5
    assert float(np.median(np.abs(z))) < 5.0, float(np.median(np.abs(z)))
    ok = KalmanHedgeRatio().fit(*_pair(600, independent_seeds(1, base=55)[0]))
    assert ok["init"]["R_burn_in_degenerate"] is False


@pytest.mark.crossval
def test_missing_observations_after_burn_in_predict_only():
    """Review r0[1]: a NaN in y or x after the burn-in is a missing observation -- the standard
    Kalman step is prediction only (no update): at that bar the filtered state equals the
    predicted state, the innovation outputs are NaN, and the filter continues. Golden values:
    batch Gaussian conditioning on the observed bars only (independent of the recursion)."""
    (g,) = independent_seeds(1, base=33)
    n_init, T = 30, 40
    y, x = _pair(n_init + T, g, beta=1.5, alpha=1.0, x0=10.0, x_step=0.5, noise=0.3)
    gaps_y = [n_init, n_init + 5, n_init + 6, n_init + 20, n_init + T - 1]
    gaps_x = [n_init + 12]
    y[gaps_y] = np.nan
    x[gaps_x] = np.nan
    missing = np.zeros(y.size, bool)
    missing[gaps_y + gaps_x] = True
    q_scale, p0_scale = (1e-4, 1e-3), 1e3
    with warnings.catch_warnings():
        warnings.simplefilter("error")                  # no RuntimeWarning from the NaN bars
        out = KalmanHedgeRatio(q_scale=q_scale, n_init=n_init, p0_scale=p0_scale).fit(y, x)
    assert out["n_missing"] == missing.sum()
    assert np.array_equal(out["missing"], missing)
    s = slice(n_init, None)
    for key in ("innovations", "innovation_var", "spread_pred", "zscore_pred"):
        assert np.array_equal(np.isnan(out[key][s]), missing[s]), key
    for key in ("alpha", "beta", "alpha_pred", "beta_pred"):
        assert np.all(np.isfinite(out[key][s])), key
    gaps = np.flatnonzero(missing)
    for key in ("alpha", "beta"):
        assert_close(out[key][gaps], out[f"{key}_pred"][gaps], atol=1e-14, rtol=1e-14,
                     label=f"{key} at a missing bar = predicted")
    a0, b0, R = _burn_in_init(y, x, n_init)
    filt, pred, pvar = _oracle_gaussian_conditioning(
        y[s], x[s], np.array([a0, b0]), p0_scale * R * np.eye(2), np.diag(np.array(q_scale) * R),
        R, observed=~missing[s])
    assert_close(out["alpha"][s], filt[:, 0], atol=1e-8, rtol=1e-8, label="alpha_filt")
    assert_close(out["beta"][s], filt[:, 1], atol=1e-8, rtol=1e-8, label="beta_filt")
    assert_close(out["alpha_pred"][s], pred[:, 0], atol=1e-8, rtol=1e-8, label="alpha_pred")
    assert_close(out["beta_pred"][s], pred[:, 1], atol=1e-8, rtol=1e-8, label="beta_pred")
    obs = ~missing[s]
    assert_close(out["innovation_var"][s][obs], pvar[obs], atol=1e-9, rtol=1e-7,
                 label="innovation_var")
    # no missing data -> the mask is all False
    clean = KalmanHedgeRatio(n_init=n_init).fit(*_pair(n_init + T, g))
    assert clean["n_missing"] == 0 and not clean["missing"].any()


def test_nan_in_burn_in_or_any_inf_raises():
    """Review r0[1]: the burn-in must be complete (its NaN would poison alpha0/beta0/R, and was
    misreported as 'x constant'), inf is never a missing-data marker, and under
    lookahead='full_sample' the init window is the whole sample."""
    (g,) = independent_seeds(1, base=56)
    y, x = _pair(200, g)
    for name, idx in (("y", 0), ("y", 10), ("x", 10), ("x", N_INIT - 1)):
        yy, xx = y.copy(), x.copy()
        (yy if name == "y" else xx)[idx] = np.nan
        with pytest.raises(ValueError, match=r"burn-in window \[0, 60\) contains NaN"):
            KalmanHedgeRatio().fit(yy, xx)
    for name, idx, val in (("y", 150, np.inf), ("x", 5, -np.inf), ("x", 199, np.inf)):
        yy, xx = y.copy(), x.copy()
        (yy if name == "y" else xx)[idx] = val
        with pytest.raises(ValueError, match="must not contain inf"):
            KalmanHedgeRatio().fit(yy, xx)
        with pytest.raises(ValueError, match="must not contain inf"):
            KalmanHedgeRatio(R=0.5).fit(yy, xx)
    yy = y.copy()
    yy[150] = np.nan
    with pytest.raises(ValueError, match="lookahead='full_sample'.*contains NaN"):
        KalmanHedgeRatio(lookahead="full_sample").fit(yy, x)
    KalmanHedgeRatio().fit(yy, x)                       # point-in-time: a missing bar, no raise


@pytest.mark.invariant
def test_rolling_ols_beta_t_uses_same_bar_and_is_documented():
    """Review r0[8]: rolling_ols beta[t] is fitted on [t - w + 1, t], which includes y_t -- the same
    same-bar caveat as the filtered Kalman beta. beta[t - 1] is the bar-t signal hedge."""
    (g,) = independent_seeds(1, base=57)
    y, x = _pair(200, g)
    t1 = 120
    y2 = y.copy()
    y2[t1] += 5.0
    a, b = rolling_ols(y, x, window=60), rolling_ols(y2, x, window=60)
    _assert_same_prefix(a["beta"], b["beta"], t1 - 1, "rolling beta")
    assert abs(a["beta"][t1] - b["beta"][t1]) > 1e-6
    for doc in (rolling_ols.__doc__, hr_module.__doc__):
        assert "same-bar" in doc and "beta[t-1]" in doc


def test_output_labels():
    """Results carry a measure label and the point-in-time metadata."""
    (g,) = independent_seeds(1, base=52)
    y, x = _pair(200, g)
    out = KalmanHedgeRatio().fit(y, x)
    assert out["measure"] == "P"
    assert out["lookahead"] is None and out["point_in_time"] is True
    assert "beta_pred" in out["signal_note"]


def test_hedge_ratio_report_uses_point_in_time_kalman():
    """hedge_ratio_report still runs; kalman_last is the last point-in-time filtered state."""
    (g,) = independent_seeds(1, base=53)
    y, x = _pair(1500, g)
    rep = hedge_ratio_report(y, x, window=100)
    kf = KalmanHedgeRatio(q_scale=1e-5).fit(y, x)
    assert_close(rep["kalman_last"]["beta"], kf["beta"][-1], atol=1e-14, rtol=1e-14, label="beta")
    assert_close(rep["kalman_last"]["alpha"], kf["alpha"][-1], atol=1e-12, rtol=1e-14,
                 label="alpha")
    assert rep["kalman_last"]["point_in_time"] is True
    assert rep["kalman_last"]["n_init"] == N_INIT
    assert abs(rep["kalman_last"]["beta"] - 1.7) < 0.1
    rep2 = hedge_ratio_report(y, x, window=100, n_init=250)
    assert rep2["kalman_last"]["n_init"] == 250
    for k in ("ols", "rolling_ols_last", "kalman_last", "quantile", "tls", "spread_half_life_bars"):
        assert k in rep
