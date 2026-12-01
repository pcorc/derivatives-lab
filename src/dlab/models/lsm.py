"""Longstaff-Schwartz least-squares Monte Carlo (LSM) for American and Bermudan vanillas under GBM.

Purpose: price an early-exercise call or put by simulation, estimating the continuation value at each
exercise date by a least-squares regression of realised discounted cash flows on basis functions of the
spot (Longstaff and Schwartz 2001). Catalog MS.C23 (paper_replication): regression on in-the-money paths
only, polynomial / weighted-Laguerre basis. Results carry a standard error, the regression rank per date
and an exercise-boundary estimate per date.

Dynamics and grid (exact GBM, ``dlab.models.monte_carlo.gbm_paths``): dt = T / n_steps, t_k = k dt,
    S_{t_k} = S exp(sum_{j<=k} [(r - q - sigma^2/2) dt + sigma sqrt(dt) Z_j]),   Z_j iid N(0, 1).
The exercise dates are t_1 .. t_n (n = n_steps; the last is T). ``style="bermudan"`` is exactly that
contract. ``style="american"`` is approximated by the same n dates plus exercise at t = 0 (the price is
max(intrinsic, estimate)); the gap to the continuous-exercise value shrinks as n grows and is a
discretisation bias of the contract, not of the regression (about 0.006-0.009 below the American put at
50 dates per year in the Longstaff-Schwartz Table 1 cells). ``style="european"`` never exercises early:
the estimator is the plain discounted-payoff Monte Carlo mean e^{-rT} mean(payoff(S_T)).

Backward induction (paper section 2; payoff h(S) = max(w (S - K), 0), w = +1 call / -1 put):
    Y = h(S_{t_n});  for k = n-1 .. 1:  Y <- e^{-r dt} Y;
        on the paths with h(S_{t_k}) > 0 only:  beta_k = argmin || Y - A(x) beta ||^2,  x = S_{t_k} / K,
        C_k(x) = A(x) beta_k;  exercise where h(S_{t_k}) > C_k(x): Y <- h(S_{t_k}) there.
Basis A(x) (1 + degree columns, on the normalised moneyness x = S / K):
    "laguerre"  (paper eq. 2-3, weighted):  1, e^{-x/2} L_0(x), ..., e^{-x/2} L_{degree-1}(x),
                L_0 = 1, L_1 = 1 - x, L_{m+1} = ((2m + 1 - x) L_m - m L_{m-1}) / (m + 1)
                (degree = 3 is the paper's constant plus three weighted Laguerre polynomials);
    "monomial"  1, x, ..., x^degree;
    "chebyshev" T_0(z), ..., T_degree(z), z = 2 (x - lo_k) / (hi_k - lo_k) - 1, [lo_k, hi_k] the range
                of x over the in-the-money training paths at t_k (kept with beta_k).
Least squares: ``numpy.linalg.lstsq`` on the design matrix with unit-norm columns (beta rescaled back),
so the fit is stable for high degrees; the numerical rank of each fit is reported. A date with fewer
than 2 (1 + degree) in-the-money training paths is not regressed (no exercise there; reported).

Estimators. The stopping rule tau = min{t_k : h(S_{t_k}) > 0 and h(S_{t_k}) > C_k(S_{t_k} / K)} (tau = T
if none) is evaluated forward; per path the sample is e^{-r tau} h(S_tau).
    out_of_sample=True (default): beta_k are fitted on n_paths training paths and the price is the mean
        over an independent set of n_paths pricing paths (drawn after the training set from the same
        generator). Any fixed stopping rule is feasible, so this estimator is LOW-BIASED for the
        discrete-date (Bermudan) value: E[price] <= true value (Glasserman 2004 section 8.6).
    out_of_sample=False: the paper's in-sample estimate (the same paths fit and price). The regression
        sees each path's future, so it is biased upward relative to the out-of-sample price; against
        the true value its sign is not fixed (the suboptimal rule pulls it down).
Both values are in ``diagnostics`` (``in_sample_price`` / ``out_of_sample_price``) when
``out_of_sample=True``. The standard error is that of the per-path samples (pair averages under
antithetic sampling, effective n_paths / 2); it treats beta as fixed, so for the in-sample price it
ignores the dependence between the fit and the paths.

Greeks (opt-in; delta and gamma only, raw calculus): common-random-number central differences in S with
the exercise rule FROZEN at the base fit, h_S = 0.01 S for delta and 0.05 S for gamma: the pricing
paths are rescaled to S +/- h (exact under GBM, same normals) and re-evaluated with the same beta_k:
    delta = (V(S + h) - V(S - h)) / (2 h),   gamma = (V(S + h) - 2 V(S) + V(S - h)) / h^2,
per-path differences give the standard errors (``diagnostics["greeks_stderr"]``). For "american" each
bumped value takes the same t = 0 decision as the price, V(s) = max(h(s), frozen-rule estimate at s)
(a bump that lands in the exercise region uses the constant h(s); ``diagnostics["greeks_t0_exercise_at"]``
lists such bumped spots). Freezing the rule is
the standard LSM sensitivity estimator: by the envelope argument the first-order effect of re-optimising
the rule vanishes, so delta has only the O(h^2) bump bias; gamma also misses the (second-order) change
of the rule and its per-path differences jump at the boundary, so its SE is large. vega, theta, rho are
not computed (None).

Deterministic cells (S = 0, sigma <= 1e-12, T <= 1e-12, the black_scholes thresholds) simulate nothing:
european gives black_scholes's limits, american ``binomial.price``'s American limits (deterministic
optimal exercise), bermudan max_k e^{-r t_k} h(S e^{(r - q) t_k}) over t_k = k T / n (k = 1 .. n; T = 0:
h(S)); SE 0. When early exercise is never optimal (call with q <= min(r, 0), put with r <= min(q, 0);
ERRATA ME-26 gate, ``binomial._no_early_exercise``) american and bermudan are priced as european on the
same paths (``diagnostics["no_early_exercise"]``).

Inputs (conventions section 5): every numeric input is a scalar (not vectorised; arrays raise). ValueError
for S < 0, K <= 0, T < 0, sigma < 0, +/-inf anywhere, an unknown right / style / basis, degree not an
integer in 1..12, n_steps not an integer >= 1, n_paths not an integer >= 2 (>= 4 with antithetic), a
non-bool antithetic / out_of_sample / greeks and an invalid seed (``dlab._util.rng.make_rng``). A NaN
input gives NaN price, stderr and Greeks plus ``diagnostics["error"]``; so does a simulation that leaves
the floating-point range (overflowing paths, discount factor e^{-rT}, regression inputs or estimate).

Units: S, K currency; T years (ACT/365F); r, q, sigma annualised decimals; delta per unit spot, gamma
per unit spot squared. Measure ``"Q-model:lsm"`` (risk-neutral GBM, LSM estimator), model_id ``"lsm"``.

Sources: Longstaff and Schwartz (2001), Rev. Financial Studies 14(1), section 2 (algorithm; ITM-only
regression), eq. (2)-(3) (weighted Laguerre basis), section 3 / Table 1 (American put, S 36-44, K 40,
r 0.06, sigma 0.2 / 0.4, T 1 / 2, 50 exercise dates per year, 100,000 paths, antithetic); Glasserman
(2004) Monte Carlo Methods in Financial Engineering, section 8.6 (regression estimators, low/high bias);
catalog MS.C23; ERRATA ME-26 (no-early-exercise gate). Table 1's finite-difference column is not used as
a golden directly: an independent CRR lattice with the same 50 dates per year reproduces it (the tests).

Limitations: scalar inputs only; GBM only; the "american" style is the n-date Bermudan plus t = 0
exercise (raise n_steps for a closer American value); the out-of-sample price is a lower bound only up to
Monte Carlo noise and its low bias grows with fewer paths, fewer dates or a poorer basis (against the
50-per-year Bermudan lattice on the 20 Table 1 cells with 100,000 paths, degree 3: mean 0.007, worst
0.016); no upper (dual) bound; memory is two (n_paths, n_steps)
float64 arrays (80 MB at the defaults); gamma by frozen-rule finite differences is noisy; Greeks other than
delta and gamma are not provided; an odd n_paths with antithetic sampling simulates n_paths - 1 paths.
"""
from __future__ import annotations

import math

import numpy as np

from .._util.rng import DEFAULT_SEED, make_rng
from .._util.validate import check_lognormal_inputs, check_right
from ..core.result import GreekVector, PricingResult
from . import binomial
from . import black_scholes as bs
from .binomial import _no_early_exercise
from .monte_carlo import _check_count, _scalars, gbm_paths

__all__ = ["price", "STYLES", "BASES", "MEASURE"]

STYLES: tuple[str, ...] = ("european", "american", "bermudan")
BASES: tuple[str, ...] = ("laguerre", "monomial", "chebyshev")
MEASURE = "Q-model:lsm"
_MODEL_ID = "lsm"
_TINY = 1e-12           # deterministic thresholds on sigma and T (black_scholes's)
_MAX_DEGREE = 12
_H_DELTA = 1e-2         # relative spot bump for delta
_H_GAMMA = 5e-2         # relative spot bump for gamma


class _NonFinite(ArithmeticError):
    """Simulated paths, regression inputs or discount factors left the floating-point range."""


# --------------------------------------------------------------------------------------------------
# validation helpers
# --------------------------------------------------------------------------------------------------

def _check_flag(name: str, x) -> bool:
    if not isinstance(x, (bool, np.bool_)):
        raise ValueError(f"{name} must be a bool, got {x!r}")
    return bool(x)


def _check_choice(name: str, x, choices: tuple[str, ...]) -> str:
    if not isinstance(x, str) or x not in choices:
        raise ValueError(f"{name} must be one of {choices}, got {x!r}")
    return x


# --------------------------------------------------------------------------------------------------
# regression basis
# --------------------------------------------------------------------------------------------------

def _design(x: np.ndarray, basis: str, degree: int, span: tuple[float, float] | None) -> np.ndarray:
    """Design matrix (len(x), 1 + degree) of the basis on normalised moneyness x = S / K."""
    m = x.shape[0]
    A = np.empty((m, degree + 1))
    A[:, 0] = 1.0
    if basis == "monomial":
        for j in range(1, degree + 1):
            A[:, j] = A[:, j - 1] * x
    elif basis == "laguerre":
        wgt = np.exp(-0.5 * x)
        l_prev, l_cur = np.ones(m), 1.0 - x
        A[:, 1] = wgt
        for j in range(1, degree):       # column j + 1 holds e^{-x/2} L_j
            A[:, j + 1] = wgt * l_cur
            l_prev, l_cur = l_cur, ((2 * j + 1 - x) * l_cur - j * l_prev) / (j + 1)
    else:  # chebyshev on the training ITM range
        lo, hi = span
        z = 2.0 * (x - lo) / (hi - lo) - 1.0
        A[:, 1] = z
        for j in range(2, degree + 1):
            A[:, j] = 2.0 * z * A[:, j - 1] - A[:, j - 2]
    return A


def _payoff(X: np.ndarray, K: float, w: float) -> np.ndarray:
    return np.maximum(w * (X - K), 0.0)


# --------------------------------------------------------------------------------------------------
# fit (backward induction on the training paths) and forward evaluation of the stopping rule
# --------------------------------------------------------------------------------------------------

def _fit(X: np.ndarray, K: float, r: float, dt: float, w: float, basis: str, degree: int):
    """Backward induction on training paths X (M, n). Returns per-date (beta, span) lists, ranks,
    in-the-money counts and the path-based boundary estimate (S units)."""
    M, n = X.shape
    ncol = degree + 1
    disc = math.exp(-r * dt)
    betas: list[np.ndarray | None] = [None] * n
    spans: list[tuple[float, float] | None] = [None] * n
    ranks = np.full(n, -1, dtype=int)
    n_itm = np.zeros(n, dtype=int)
    boundary = np.full(n, np.nan)
    boundary[n - 1] = K
    Y = _payoff(X[:, n - 1], K, w)
    n_itm[n - 1] = int(np.count_nonzero(Y > 0.0))
    for k in range(n - 2, -1, -1):
        Y *= disc
        h = _payoff(X[:, k], K, w)
        itm = np.flatnonzero(h > 0.0)
        n_itm[k] = itm.size
        if itm.size < 2 * ncol:
            continue
        x = X[itm, k] / K
        span = None
        if basis == "chebyshev":
            lo, hi = float(x.min()), float(x.max())
            span = (lo, hi if hi > lo else lo + 1.0)
        A = _design(x, basis, degree, span)
        if not (np.isfinite(A).all() and np.isfinite(Y[itm]).all()):
            raise _NonFinite("non-finite regression inputs")
        scale = np.sqrt(np.einsum("ij,ij->j", A, A))
        scale[scale == 0.0] = 1.0
        coef, _, rank, _ = np.linalg.lstsq(A / scale, Y[itm], rcond=None)
        beta = coef / scale
        cont = A @ beta
        ex = itm[h[itm] > cont]
        Y[ex] = h[ex]
        betas[k], spans[k], ranks[k] = beta, span, int(rank)
        if ex.size:
            boundary[k] = float(X[ex, k].max() if w < 0 else X[ex, k].min())
    return betas, spans, ranks, n_itm, boundary


def _evaluate(X: np.ndarray, K: float, r: float, dt: float, w: float, basis: str, degree: int,
              betas, spans, early: bool) -> tuple[np.ndarray, np.ndarray]:
    """Per-path discounted cash flow of the stopping rule (beta_k fixed) on paths X (M, n); also the
    exercise date index per path (n - 1 = held to expiry, exercised there or expired)."""
    M, n = X.shape
    cf = np.zeros(M)
    when = np.full(M, n - 1, dtype=int)
    alive = np.ones(M, dtype=bool)
    if early:
        for k in range(n - 1):
            beta = betas[k]
            if beta is None:
                continue
            h = _payoff(X[:, k], K, w)
            cand = np.flatnonzero(alive & (h > 0.0))
            if cand.size == 0:
                continue
            cont = _design(X[cand, k] / K, basis, degree, spans[k]) @ beta
            ex = cand[h[cand] > cont]
            cf[ex] = math.exp(-r * (k + 1) * dt) * h[ex]
            when[ex] = k
            alive[ex] = False
    cf[alive] = math.exp(-r * n * dt) * _payoff(X[alive, n - 1], K, w)
    return cf, when


def _pair(x: np.ndarray, antithetic: bool) -> np.ndarray:
    if antithetic:
        half = x.shape[0] // 2
        return 0.5 * (x[:half] + x[half:])
    return x


def _mean_se(x: np.ndarray) -> tuple[float, float]:
    return float(x.mean()), float(x.std(ddof=1) / math.sqrt(x.shape[0]))


# --------------------------------------------------------------------------------------------------
# deterministic cells
# --------------------------------------------------------------------------------------------------

def _bermudan_deterministic(S, K, T, r, q, w, n):
    """max_k e^{-r t_k} h(S e^{(r - q) t_k}), t_k = k T / n, k = 1..n; delta of the maximising date
    (w e^{-q t_k} in the money, else 0), gamma 0 (a kink between dates is not flagged)."""
    t = T * np.arange(1, n + 1) / n
    vals = np.exp(-r * t) * np.maximum(w * (S * np.exp((r - q) * t) - K), 0.0)
    k = int(np.argmax(vals))
    v = float(vals[k])
    delta = w * math.exp(-q * t[k]) if v > 0.0 else 0.0
    return v, delta, 0.0


def _deterministic(S, K, T, r, sigma, q, right, style, n_steps, greeks, diag):
    w = 1.0 if right == "call" else -1.0
    diag["sampling"] = "deterministic_limit"
    if style == "bermudan":
        px, d, g = _bermudan_deterministic(S, K, T, r, q, w, n_steps)
        diag["deterministic_limit"] = ("S = 0, sigma <= 1e-12 or T <= 1e-12: deterministic path; "
                                       "best of the n discounted exercise-date payoffs, SE 0")
    else:
        if style == "american":
            ref = binomial.price(S, K, T, r, sigma, q, right=right, style="american", greeks=greeks)
            src = "binomial.price American limits (deterministic optimal exercise)"
        else:
            ref = bs.price(S, K, T, r, sigma, q, right=right, greeks=greeks)
            src = "black_scholes limits"
        px = float(ref.price)
        d = float(ref.greeks.delta) if greeks else None
        g = float(ref.greeks.gamma) if greeks else None
        diag["deterministic_limit"] = (f"S = 0, sigma <= 1e-12 or T <= 1e-12: {src}, SE 0")
        if ref.diagnostics.get("warnings"):
            diag["warnings"] = list(ref.diagnostics["warnings"])
    gv = None
    if greeks:
        gv = GreekVector(delta=d, gamma=g)
        diag["greeks_stderr"] = {"delta": 0.0 if not math.isnan(d) else math.nan,
                                 "gamma": 0.0 if not math.isnan(g) else math.nan}
        diag["greeks_method"] = {"delta": "closed_form_limit", "gamma": "closed_form_limit"}
    return PricingResult(px, gv, stderr=0.0 if not math.isnan(px) else math.nan, diagnostics=diag,
                         measure=MEASURE, model_id=_MODEL_ID)


# --------------------------------------------------------------------------------------------------
# public pricer
# --------------------------------------------------------------------------------------------------

def price(
    S,
    K,
    T,
    r,
    sigma,
    q=0.0,
    right: str = "put",
    style: str = "american",
    n_paths: int = 100_000,
    n_steps: int = 50,
    basis: str = "laguerre",
    degree: int = 3,
    antithetic: bool = True,
    seed=DEFAULT_SEED,
    out_of_sample: bool = True,
    greeks: bool = False,
) -> PricingResult:
    """Longstaff-Schwartz LSM price of an American / Bermudan (or European) call or put under GBM.

    ``n_steps`` exercise dates t_k = k T / n_steps (k = 1 .. n_steps); ``style="american"`` adds
    exercise at t = 0. ``out_of_sample=True`` fits the regression on one path set and prices on an
    independent one (low-biased); ``False`` gives the paper's in-sample estimate. ``seed`` defaults to
    ``DEFAULT_SEED`` (reproducible); ``None`` draws fresh entropy, recorded in ``diagnostics["seed"]``.
    Greeks (``greeks=True``): delta and gamma by frozen-rule CRN central differences, with standard
    errors in ``diagnostics["greeks_stderr"]``. Scalar inputs only; returns Python floats. Measure
    ``"Q-model:lsm"``, model_id ``"lsm"``. See the module docstring for the equations and diagnostics.
    """
    check_right(right)
    _check_choice("style", style, STYLES)
    _check_choice("basis", basis, BASES)
    S, K, T, r, sigma, q = _scalars("lsm.price", S=S, K=K, T=T, r=r, sigma=sigma, q=q)
    check_lognormal_inputs(S=S, K=K, T=T, sigma=sigma, r=r, q=q)
    degree = _check_count("degree", degree, 1)
    if degree > _MAX_DEGREE:
        raise ValueError(f"degree must be <= {_MAX_DEGREE}, got {degree}")
    n_steps = _check_count("n_steps", n_steps, 1)
    antithetic = _check_flag("antithetic", antithetic)
    out_of_sample = _check_flag("out_of_sample", out_of_sample)
    greeks = _check_flag("greeks", greeks)
    n_paths = _check_count("n_paths", n_paths, 4 if antithetic else 2)
    rng, seed_info = make_rng(seed)
    n_sim = 2 * (n_paths // 2) if antithetic else n_paths
    diag: dict = {"model": "lsm", "style": style, "basis": basis, "degree": degree,
                  "n_basis": degree + 1, "n_paths": n_sim, "n_effective": n_sim // 2 if antithetic
                  else n_sim, "n_steps": n_steps, "n_exercise_dates": n_steps,
                  "antithetic": antithetic, "out_of_sample": out_of_sample,
                  "sampling": "exact_gbm_paths", "measure": MEASURE, **seed_info}

    if math.isnan(S) or math.isnan(K) or math.isnan(T) or math.isnan(r) or math.isnan(sigma) \
            or math.isnan(q):
        diag["error"] = "NaN input"
        gv = GreekVector(delta=math.nan, gamma=math.nan) if greeks else None
        if greeks:
            diag["greeks_stderr"] = {"delta": math.nan, "gamma": math.nan}
        return PricingResult(math.nan, gv, stderr=math.nan, diagnostics=diag, measure=MEASURE,
                             model_id=_MODEL_ID)
    if S == 0.0 or sigma <= _TINY or T <= _TINY:
        return _deterministic(S, K, T, r, sigma, q, right, style, n_steps, greeks, diag)

    base = dict(diag)   # what the result reports if the simulation leaves the float range
    try:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            return _simulate(S, K, T, r, sigma, q, right, style, n_steps, basis, degree, antithetic,
                             out_of_sample, greeks, n_sim, rng, diag)
    except (_NonFinite, OverflowError, np.linalg.LinAlgError) as exc:
        return _nonfinite_result(base, greeks, exc)


def _nonfinite_result(diag: dict, greeks: bool, exc: Exception) -> PricingResult:
    """Unreachable numerics: NaN price, stderr and Greeks plus a diagnostic (never a partial number)."""
    diag["error"] = (f"non-finite estimate (overflow in the simulated paths, the discount factors or "
                     f"the regression: {type(exc).__name__}: {exc})")
    gv = None
    if greeks:
        gv = GreekVector(delta=math.nan, gamma=math.nan)
        diag["greeks_stderr"] = {"delta": math.nan, "gamma": math.nan}
    return PricingResult(math.nan, gv, stderr=math.nan, diagnostics=diag, measure=MEASURE,
                         model_id=_MODEL_ID)


def _paths(T, r, q, sigma, n_sim, n_steps, rng, antithetic) -> np.ndarray:
    G = gbm_paths(1.0, T, r, q, sigma, n_sim, n_steps, rng, antithetic)
    if not np.isfinite(G).all():
        raise _NonFinite("simulated growth paths overflow")
    return G


def _simulate(S, K, T, r, sigma, q, right, style, n_steps, basis, degree, antithetic, out_of_sample,
              greeks, n_sim, rng, diag) -> PricingResult:
    """The simulation body of ``price`` (inputs validated, not deterministic, not NaN)."""
    math.exp(-r * T)    # the largest discount factor used (any r): OverflowError -> NaN result
    w = 1.0 if right == "call" else -1.0
    dt = T / n_steps
    early = style != "european"
    if early and _no_early_exercise(right, r, q):
        early = False
        diag["no_early_exercise"] = ("early exercise is never optimal (call q <= min(r, 0) / put "
                                     "r <= min(q, 0); ERRATA ME-26): priced as european")

    # growth paths G = S_t / S on the exercise grid (M, n); paths for spot s are s * G (exact)
    G_train = _paths(T, r, q, sigma, n_sim, n_steps, rng, antithetic)
    betas: list = [None] * n_steps
    spans: list = [None] * n_steps
    if early:
        betas, spans, ranks, n_itm, boundary = _fit(S * G_train, K, r, dt, w, basis, degree)
        fitted = ranks >= 0
        diag["regression_rank"] = ranks
        diag["regression_rank_min"] = int(ranks[fitted].min()) if fitted.any() else -1
        diag["n_itm"] = n_itm
        diag["dates_without_regression"] = int(n_steps - 1 - fitted[:-1].sum())
        diag["exercise_times"] = dt * np.arange(1, n_steps + 1)
        diag["exercise_boundary"] = boundary
        diag["exercise_boundary_method"] = (
            "path-based: per date the largest (put) / smallest (call) spot among training paths "
            "the fitted rule exercises; NaN where none; K at expiry")
        if fitted.any() and diag["regression_rank_min"] < degree + 1:
            diag.setdefault("warnings", []).append(
                f"rank-deficient regression at {int((ranks[fitted] < degree + 1).sum())} date(s) "
                f"(min rank {diag['regression_rank_min']} of {degree + 1} columns)")

    def run(G, spot):
        return _evaluate(spot * G, K, r, dt, w, basis, degree, betas, spans, early)

    cf_in, when_in = run(G_train, S)
    p_in, se_in = _mean_se(_pair(cf_in, antithetic))
    if out_of_sample and early:
        G_price = _paths(T, r, q, sigma, n_sim, n_steps, rng, antithetic)
        cf, when = run(G_price, S)
        px, se = _mean_se(_pair(cf, antithetic))
        diag["in_sample_price"], diag["in_sample_stderr"] = p_in, se_in
        diag["out_of_sample_price"], diag["out_of_sample_stderr"] = px, se
        diag["estimator"] = "out_of_sample (low-biased)"
    else:
        G_price = G_train
        cf, when = cf_in, when_in
        px, se = p_in, se_in
        diag["estimator"] = "in_sample" if early else "discounted_payoff_mc"
        if early:
            diag["in_sample_price"], diag["in_sample_stderr"] = p_in, se_in
    if early:
        diag["early_exercise_fraction"] = float(np.mean(when < n_steps - 1))

    exercised_now = False
    if style == "american":
        intrinsic = max(w * (S - K), 0.0)
        if intrinsic > px:
            exercised_now = True
            diag["exercised_at_t0"] = True
            diag["continuation_estimate"] = px
            px, se = intrinsic, 0.0

    gv = None
    if greeks:
        if exercised_now:
            gv = GreekVector(delta=w, gamma=0.0)
            diag["greeks_stderr"] = {"delta": 0.0, "gamma": 0.0}
            diag["greeks_method"] = {"delta": "exercised_at_t0", "gamma": "exercised_at_t0"}
        else:
            est, ses = {}, {}
            hd, hg = _H_DELTA * S, _H_GAMMA * S
            t0_bumps: list[float] = []

            def bumped(spot):
                """Per-path value at a bumped spot under the frozen rule; for "american" the same
                t = 0 decision as the reported price (exercise now if intrinsic > estimate)."""
                cf_b, _ = run(G_price, spot)
                if style == "american":
                    intr = max(w * (spot - K), 0.0)
                    if intr > float(cf_b.mean()):
                        t0_bumps.append(spot)
                        cf_b = np.full_like(cf_b, intr)
                return cf_b

            up, dn = bumped(S + hd), bumped(S - hd)
            est["delta"], ses["delta"] = _mean_se(_pair((up - dn) / (2.0 * hd), antithetic))
            del up, dn
            up, dn = bumped(S + hg), bumped(S - hg)
            est["gamma"], ses["gamma"] = _mean_se(_pair((up - 2.0 * cf + dn) / (hg * hg),
                                                        antithetic))
            gv = GreekVector(delta=est["delta"], gamma=est["gamma"])
            diag["greeks_stderr"] = ses
            diag["greeks_method"] = {
                "delta": f"crn_fd_frozen_rule(h_S={hd:.4g})",
                "gamma": f"crn_fd_frozen_rule(h_S={hg:.4g})"}
            if t0_bumps:
                diag["greeks_t0_exercise_at"] = t0_bumps

    if not (math.isfinite(px) and math.isfinite(se)):
        raise _NonFinite("non-finite price or standard error")
    if greeks and not all(math.isfinite(v) for v in (gv.delta, gv.gamma)):
        raise _NonFinite("non-finite Greeks")
    return PricingResult(px, gv, stderr=se, diagnostics=diag, measure=MEASURE, model_id=_MODEL_ID)
