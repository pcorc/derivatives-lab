"""Black-Scholes (1973) warrant valuation with dilution: the general rule [X], the paper's doubling case
[R-exact] and the observed-equity closed form [R-exact].

Purpose
    A firm has n shares and m warrants, each converting 1:1 into a new share at the stated strike K. Black
    & Scholes (1973, p. 648) value the warrants as options on the firm's equity (all stock plus all
    warrants) at a scaled strike, with sigma the volatility of total equity, not of the stock. When the
    warrants are exercised, each receives (A_T + m K)/(n + m) - K = A_T/(n + m) - lam K, A = n S + m W the
    total equity value, so (degree-one homogeneity of the call)

        W = BS(A/(n + m), lam K) = lam BS(S + (m/n) W, K),   lam = n/(n + m)        (ERRATA BS-02, BS-13)

    The scale factor is the existing holders' fraction lam (never the warrant holders' m/(n + m): BS-13).
    Given only the stock price S, W sits on both sides: a fixed point. Because sigma is the volatility of
    total equity, the stock itself is then not lognormal (S = (A - m W)/n); this is the paper's
    construction, not a lognormal-stock model.

Public API
    warrant_price(S, K, T, r, sigma, *, n_shares, n_warrants) -> WarrantResult              [X]
        the general rule; vectorized Newton; model_id "bs1973:warrant"
    warrant_price_doubling(S, K, T, r, sigma) -> WarrantResult                               [R-exact]
        the paper's case m = n: W = 1/2 BS(S + W, K) = BS((S + W)/2, K/2) ("an option on a share of
        equity at half the stated strike"; never v1's 1/2 BS((S + W)/2, K/2), ERRATA BS-01);
        model_id "bs1973:warrant_doubling"
    warrant_price_from_equity(A, K, T, r, sigma, *, n_shares, n_warrants) -> WarrantResult   [R-exact]
        closed form W = BS(A/(n + m), lam K) when the total equity value A = n S + m W is observed (no
        fixed point); model_id "bs1973:warrant_equity"
    WarrantResult  frozen, eq=False: price, lam, iterations, residual, kappa, cond, measure "Q", model_id,
                   units, diagnostics (codes per cell)
    Distinct from the Merton (1973) perpetual callable warrant (Eq. 62),
    ``dlab.models.perpetuals.callable_warrant_perpetual``, which has no dilution.

Solver (decision C5; ERRATA BS-02)
    g(W) = W - lam BS(S + a W, K), a = m/n; g'(W) = 1 - (m/(n + m)) N(d1(S + a W)), evaluated as
    lam + (m/(n + m)) (1 - N(d1)) > 0. g is increasing and concave and the start W0 = lam BS(S, K) has
    g(W0) <= 0, so Newton increases monotonically to the root (no oscillation; damping would only slow
    it). Newton works on h = g/lam, h'(W) = 1 + a N(-d1) >= 1, so |W - W*| <= |h(W)|: a verified error
    bound. h is evaluated per cell in the better-conditioned of two algebraically equal forms, the call
    form (W - lam BS)/lam or the put-parity form W - S + K e^{-rT} - put(S + a W, K) (BS = x - K e^{-rT}
    + put; the T -> 0 branch of bsm uses K). In the money at large m/n the call form cancels its leading
    W terms: g' ~ lam = 1/(1 + m/n), so its rounding (~eps W) becomes a value error ~eps W (1 + m/n),
    and the contract's absolute residual test |W - f(W)| <= 1e-12 S alone admits errors up to
    1e-12 S (1 + m/n) (review finding R4-01: m/n 1e11, S = K = 10 returned 7.6e-7 for 0.4877 with code
    "ok"). A cell is accepted once a verified iterate meets BOTH the contract's residual test and
    |h| <= 1e-12 S (so |W - W*| <= 1e-12 S whatever m/n), or, where the strike is far above the spot
    with very large m/n and sigma sqrt(T), |h| at the rounding floor of its evaluation (32 eps times
    the magnitude of the evaluated terms; counted in ``n_rounding_floor`` and warned; never met on the
    contract's grids). After acceptance at most ``_POLISH`` = 2 further verified Newton steps refine the
    value (the absolute bound alone leaves a relative error up to ~8e-9 where W << S: S 10, K 10, m/n 1,
    sigma .01, T 1, r -2%), stopping early once the predicted correction |h|/h' is at rounding level
    (4 eps W), |h| is at its rounding floor, or |h| stops falling; the iterate with the smallest |h| is
    returned (deviation from the contract's plain "stop on the residual", recorded at G8 and extended
    in the R4-01 fix; it makes the contract's rtol 1e-10 against Brent hold). At most ``_MAX_ITER`` = 50
    Newton steps (the test hook): a cell that has not been accepted by then is NaN with code
    ``no_convergence`` (never a plausible value), and so are its residual, kappa and cond. The plain
    fixed-point iteration contracts with modulus kappa = (m/(n + m)) N(d1) and needs ~1e4 steps at
    m/n = 1e3 (BS-02); this Newton needs at most 12 steps on the contract's 540-cell stress grid
    (S {1, 5, 9.5, 10, 20, 100}, K 10, m/n {1e-6, .1, 1, 1e3, 1e6}, sigma {.01, .3, 2}, T {.01, 1, 30},
    r {-2%, 5%}; |W - W*| <= 5.5e-15 S there against an independent solve of the same fixed point in
    u = S + a W) and at most 19 on random cells up to m/n 1e15. The doubling case runs the same Newton on
    the paper form f(W) = BS((S + W)/2, K/2) (h = 2 g, h' in [1, 2]). m = 0 gives BS(S, K) exactly (the
    start value is the root).

Outputs
    kappa = f'(W) at the solution ((m/(n + m)) N(d1); 1/2 N(d1) for the doubling case) and cond =
    1/(1 - kappa): a residual eps moves the value by about eps cond. For the observed-equity route there
    is no equation to solve (iterations 0, residual 0.0); its kappa and cond are those of the equivalent
    stock-price fixed point at the same solution. Codes per cell (``diagnostics["codes"]``): "ok",
    "no_convergence", "nan_input", "overflow" (a BSM value beyond the float range, e.g. r T < -709.78,
    or K e^{-rT} overflowing). ``diagnostics["n_rounding_floor"]``: "ok" cells accepted at the rounding
    floor (verified bound above 1e-12 S; listed in ``warnings``).

Units
    S, K, A, W: currency (W per warrant). T years (ACT/365F); r continuous, sigma decimal annualized:
    sigma is the volatility of total equity (stock + warrants). n_shares, n_warrants: counts (only m/n
    matters). Raw values only; no display scaling here.

Input policy
    ValueError naming the argument for S < 0 (A < 0), K <= 0, T < 0, sigma < 0, +/-inf in any market input
    (r included), None or non-numeric input; n_shares and n_warrants must be finite real scalars with
    n_shares > 0 and n_warrants >= 0 (NaN refused: contract terms). NaN in S / A, K, T, r, sigma
    propagates per cell (code "nan_input"). S = 0 gives 0. Results follow R1 (all-0-d input: Python
    floats, ``iterations`` a Python int, the code a str; otherwise read-only arrays of the broadcast
    shape). No RuntimeWarning on any valid cell.

Sources: Black & Scholes (1973) p. 648 (warrants) and formula (13); SPEC_black_scholes_1973 v1 §3.5,
    §3.7, §6.3, §9.5; v2 §3.8, §3.10, §6.4, §8 Phase 3; catalog BS.C11, BS.C16; ERRATA BS-01, BS-02,
    BS-13, BS-18 (W only non-increasing in m), BS-22 (the m -> 0 limit is first order in m/n);
    IMPLEMENTATION_PLAN §4 Phase 5 bullet 7; Phase 5 interface contract §0.3 C5, §0.5, §9.

Limitations
    * q = 0 European calls only (the paper's rule); one warrant per share; no warrant Greeks, non-1:1
      conversion or American (early-exercise) warrants (contract §13).
    * The general m/n rule is the paper's "similar modification", not printed in the paper ([X]).
    * sigma must be the volatility of total equity; plugging the stock's volatility is a modelling error
      this module cannot detect.
    * The acceptance tolerance is absolute (|W - W*| <= 1e-12 S, verified); the refinement steps bring
      far-out-of-the-money warrants (W << S) to about 1e-10 relative or better on the stress grid, but a
      warrant whose value is below the BSM's own relative rounding (deep OTM, ~1e-13 relative there)
      cannot be resolved further.
    * Where K e^{-rT} is far above S (e.g. >~ 100 S) with very large m/n and sigma sqrt(T), neither
      residual form can be evaluated to 1e-12 S: such cells are accepted at the rounding floor and
      counted in ``n_rounding_floor`` (measured: W = S there, where BS(x, K) = x to float precision).
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

from .._util.arrays import all_scalar, as_float_array
from .._util.validate import check_finite_or_nan
from ..core.result import validate_measure
from ..core.snapshot import EMPTY
from ..greeks import bsm

__all__ = ["warrant_price", "warrant_price_doubling", "warrant_price_from_equity", "WarrantResult"]

#: Newton step cap (contract §9.1; tests monkeypatch it to provoke ``no_convergence``)
_MAX_ITER = 50
#: tolerance relative to S: a cell is accepted once a verified |W - f(W)| <= _RES_TOL * S and a verified
#: error bound |h| (h = g / (1 - beta mult), see ``_newton``) <= max(_RES_TOL * S, rounding floor)
_RES_TOL = 1e-12
#: rounding floor of the error bound: _FLOOR times the magnitude of the terms h is evaluated from
_FLOOR = 32.0 * float(np.finfo(float).eps)
#: refinement stop: the predicted Newton correction |g|/g' is at rounding level relative to W
_FINE = 4.0 * float(np.finfo(float).eps)
#: at most this many verified refinement steps after the residual test is first met
_POLISH = 2
#: bsm's documented degenerate thresholds (sigma <= 1e-12: forward moneyness; T <= 1e-12: expiry)
_TINY = 1e-12
_SIGMA_TEXT = ("sigma is the volatility of total equity (stock + warrants), annualized decimal; the stock "
               "itself is then not lognormal")
_FLOAT_FIELDS = ("price", "residual", "kappa", "cond")

_UNITS: Mapping[str, str] = MappingProxyType({
    "price": "currency per warrant (stock-price units); one warrant converts 1:1 at K; " + _SIGMA_TEXT,
    "lam": "dimensionless: n/(n + m), the existing shareholders' fraction of post-exercise equity",
    "iterations": "count of Newton steps to the returned iterate (int; 0 when the start value is the "
                  "solution, and for the closed form)",
    "residual": "currency: |W - f(W)| at the returned W (f the fixed-point map); <= 1e-12 S on success; "
                "0.0 for the observed-equity closed form",
    "kappa": "dimensionless: f'(W) = (m/(n + m)) N(d1) at the solution, the fixed point's contraction "
             "modulus (1/2 N(d1) for the doubling case)",
    "cond": "dimensionless: 1/(1 - kappa), the amplification of a residual into a value error",
})


def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


def _freeze_float(x: Any) -> Any:
    if isinstance(x, np.ndarray):
        a = np.array(x, dtype=np.float64)
        a.flags.writeable = False
        return a
    if isinstance(x, np.generic):
        return float(x)
    return x


def _freeze_any(x: Any) -> Any:
    if isinstance(x, np.ndarray):
        a = np.array(x)
        a.flags.writeable = False
        return a
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    return x


@dataclass(frozen=True, kw_only=True, eq=False)
class WarrantResult:
    """Per-warrant value under dilution with the solver's evidence (``warrant_price*``). Values follow R1;
    ``lam`` = n/(n + m) is a float; ``diagnostics["codes"]`` holds a status code per cell."""

    price: Any
    lam: float
    iterations: Any
    residual: Any
    kappa: Any
    cond: Any
    measure: str = "Q"
    model_id: str
    units: Mapping[str, str] = field(default_factory=lambda: EMPTY)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        put = object.__setattr__
        put(self, "measure", validate_measure(self.measure))
        if not (isinstance(self.model_id, str) and self.model_id):
            raise ValueError(f"WarrantResult.model_id must be a non-empty string, got {_short(self.model_id)}")
        for name in _FLOAT_FIELDS:
            put(self, name, _freeze_float(getattr(self, name)))
        put(self, "lam", float(self.lam))
        put(self, "iterations", _freeze_any(self.iterations))
        put(self, "units", MappingProxyType(dict(self.units)))
        put(self, "diagnostics", MappingProxyType({k: _freeze_any(v)
                                                   for k, v in dict(self.diagnostics).items()}))


# --------------------------------------------------------------------------- input handling

_LABELS = {"S": "stock price S", "A": "equity value A", "K": "strike K", "T": "time to expiry T",
           "r": "rate r", "sigma": "equity volatility sigma"}


def _market(first_key: str, first, K, T, r, sigma) -> tuple[bool, tuple[int, ...], list[np.ndarray]]:
    """Validate and broadcast (first, K, T, r, sigma); returns (R1 scalar flag, shape, raveled cells)."""
    scalar = all_scalar(first, K, T, r, sigma)
    arrs = []
    for key, x in ((first_key, first), ("K", K), ("T", T), ("r", r), ("sigma", sigma)):
        a = as_float_array(x, _LABELS[key])
        check_finite_or_nan(**{_LABELS[key]: a})
        arrs.append(a)
    X, Ka, Ta, _, sa = arrs
    with np.errstate(invalid="ignore"):
        if np.any(X < 0.0):
            raise ValueError(f"{_LABELS[first_key]} must be >= 0 ({first_key} = 0 gives 0)")
        if np.any(Ka <= 0.0):
            raise ValueError("strike K must be > 0")
        if np.any(Ta < 0.0):
            raise ValueError("time to expiry T must be >= 0 (T = 0 returns the exercise value)")
        if np.any(sa < 0.0):
            raise ValueError("equity volatility sigma must be >= 0 (sigma = 0 returns the "
                             "deterministic limit)")
    shape = np.broadcast_shapes(*(a.shape for a in arrs))
    cells = [np.array(np.broadcast_to(a, shape), dtype=np.float64).reshape(-1) for a in arrs]
    return scalar, shape, cells


def _count(x: Any, name: str, *, positive: bool) -> float:
    """A finite real scalar count: > 0 (``positive``) or >= 0; NaN refused (a contract term)."""
    if np.ndim(x) != 0:
        raise ValueError(f"{name} must be a scalar (one share structure per call), got {_short(x)}")
    v = float(as_float_array(x, name))
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite (NaN and +/-inf are not valid counts), got {v!r}")
    if positive and not v > 0.0:
        raise ValueError(f"{name} must be > 0, got {v!r}")
    if not positive and not v >= 0.0:
        raise ValueError(f"{name} must be >= 0, got {v!r}")
    return v


def _dilution(n_shares: Any, n_warrants: Any) -> tuple[float, float, float, float, float]:
    """(n, m, a = m/n, lam = n/(n+m), kap = m/(n+m)) with the float-range checks."""
    n = _count(n_shares, "n_shares", positive=True)
    m = _count(n_warrants, "n_warrants", positive=False)
    tot = n + m
    a = m / n
    lam, kap = n / tot, m / tot
    if not (math.isfinite(tot) and math.isfinite(a) and lam > 0.0):
        raise ValueError(f"n_warrants / n_shares = {m!r} / {n!r} is outside the float range")
    return n, m, a, lam, kap


def _cells_out(x: np.ndarray, scalar: bool, shape: tuple[int, ...]) -> Any:
    if scalar:
        v = x.reshape(-1)[0]
        return v.item() if isinstance(v, np.generic) else v
    a = np.array(x).reshape(shape)
    a.flags.writeable = False
    return a


# --------------------------------------------------------------------------- the solver

def _bsm(x, K, T, r, s, right: str, greeks: bool):
    """BSM value (q = 0) from the single owner ``dlab.greeks.bsm``. A strike K e^{-rT} beyond the float
    range (e^{-rT} finite) overflows outside bsm's own errstate; bsm returns NaN there and the caller
    codes the cell "overflow", so numpy's RuntimeWarning is silenced (no warning on any valid cell)."""
    with np.errstate(over="ignore", invalid="ignore"):
        return bsm.price(x, K, T, r, s, 0.0, right, greeks=greeks)


def _call(x, K, T, r, s):
    """BSM call value and N(d1) (q = 0)."""
    res = _bsm(x, K, T, r, s, "call", True)
    return res.price, res.greeks.delta


def _put(x, K, T, r, s):
    """BSM put value (q = 0)."""
    return _bsm(x, K, T, r, s, "put", False).price


def _newton(S, Kf, T, r, s, *, mult: float, alpha: float, beta: float, mb: float, one_minus: float):
    """Solve W = mult BS(alpha S + beta W, Kf) per cell (raveled arrays).

    g(W) = W - mult BS(x, Kf), x = alpha S + beta W; g'(W) = one_minus + mb (1 - N(d1)) with mb = mult
    beta, one_minus = 1 - mb. The Newton step works on h = g / one_minus, h' = 1 + (mb / one_minus)
    (1 - N(d1)) >= 1, so |W - W*| <= |h(W)| (mean value theorem): |h| is a verified error bound. h is
    evaluated per cell in the better-conditioned of two algebraically equal forms:
        call form  h = (W - mult C) / one_minus
        put form   h = W - (mult / one_minus) (alpha S - Kd + P)     (put-call parity C = x - Kd + P)
    with Kd the discounted strike bsm uses in that cell (Kf e^{-rT}; Kf in its T -> 0 branch). Deep in
    the money at large dilution the call form cancels its leading W terms (W - lam (S + a W - Kd) =
    lam (W - S + Kd)): its rounding (~eps W) divided by g' ~ lam leaves an error ~eps W (1 + m/n), and the
    absolute residual test |g| <= 1e-12 S alone admits errors up to 1e-12 S (1 + m/n) (review finding
    R4-01: m/n 1e11, S = K = 10 gave 7.6e-7 for 0.4877, coded "ok"). The put form performs that
    cancellation exactly. The form with the smaller magnitude of evaluated terms (``est``) is used.

    A cell is accepted once a verified iterate meets |g| <= _RES_TOL S (the contract's test) AND
    |h| <= max(_RES_TOL S, _FLOOR est) (the error bound; the second term is the rounding floor of the
    evaluation, reached only for strikes far above the spot, e.g. K e^{-rT} >~ 100 S with large m/n
    and sigma sqrt(T)). After that, at most ``_POLISH`` further Newton steps refine it, stopping early
    when the predicted correction |h|/h' is at rounding level (<= _FINE W) or |h| no longer falls. The
    returned W is the accepted iterate with the smallest |h|. A cell that never meets the test within
    ``_MAX_ITER`` steps is "no_convergence" (NaN). Returns (W, iterations, residual |g|, N(d1) at the
    solution, codes, floor) with ``floor`` True where the accepted |h| exceeds 1e-12 S (the rounding-
    floor branch: the verified bound is then only _FLOOR est)."""
    n = S.size
    nan_in = np.isnan(S) | np.isnan(Kf) | np.isnan(T) | np.isnan(r) | np.isnan(s)
    W = np.full(n, np.nan)
    best_W = np.full(n, np.nan)
    best_h = np.full(n, np.inf)
    best_res = np.full(n, np.nan)
    best_N1 = np.full(n, np.nan)
    iters = np.zeros(n, dtype=np.int64)
    prev = np.full(n, np.inf)
    first_met = np.full(n, -1, dtype=np.int64)
    codes = np.where(nan_in, "nan_input", "no_convergence").astype("<U14")
    tol = _RES_TOL * S
    ratio = mult / one_minus
    slope = mb / one_minus
    # the discounted strike bsm uses (its expiry branch, sigma > 1e-12 and T <= 1e-12 with x > 0, takes
    # values at T = 0, so parity there holds with Kf itself; x = alpha S + beta W > 0 when S > 0)
    with np.errstate(over="ignore", invalid="ignore"):
        Kd = np.where((T <= _TINY) & (s > _TINY) & (S > 0.0), Kf, Kf * np.exp(-r * T))
    max_iter = int(_MAX_ITER)                 # read at call time (test hook)
    idx = np.flatnonzero(~nan_in)
    if idx.size:
        C0, _ = _call(alpha * S[idx], Kf[idx], T[idx], r[idx], s[idx])
        W[idx] = mult * C0                    # W0 = lam BS(S, K): g(W0) <= 0
    for k in range(max_iter + 1):
        if idx.size == 0:
            break
        Wk, Si, Ki, Kdi = W[idx], S[idx], Kf[idx], Kd[idx]
        x = alpha * Si + beta * Wk
        C, D1 = _call(x, Ki, T[idx], r[idx], s[idx])
        P = _put(x, Ki, T[idx], r[idx], s[idx])
        with np.errstate(over="ignore", invalid="ignore"):
            g_call = Wk - mult * C
            h_put = Wk - ratio * (alpha * Si - Kdi + P)
            Nm1 = 1.0 - D1
            KN2 = np.maximum(Kdi - P - x * Nm1, 0.0)          # ~ Kd N(d2), for the magnitudes only
            # Kd e^{-rT} beyond the float range: the put is NaN; the call is then NaN too (an
            # "overflow" cell) except at x = 0, where C = 0 exactly and no strike term enters
            KN2 = np.where(np.isfinite(KN2), KN2, 0.0)
            est_call = (np.abs(Wk) + mult * (2.0 * x * D1 + KN2)) / one_minus
            est_put = np.abs(Wk) + ratio * (alpha * Si + Kdi + (Kdi - KN2) + 2.0 * x * Nm1)
            use_put = (mb > 0.0) & np.isfinite(h_put) & np.isfinite(est_put) & (est_put < est_call)
            h = np.where(use_put, h_put, g_call / one_minus)
            est = np.where(use_put, est_put, est_call)
        ah = np.abs(h)
        ag = one_minus * ah                   # |W - f(W)|, the contract's residual
        broken = ~np.isfinite(g_call)         # a BSM value beyond the float range (bsm: NaN)
        with np.errstate(invalid="ignore"):
            met = ~broken & (ag <= tol[idx]) & (ah <= np.maximum(tol[idx], _FLOOR * est))
        better = met & (ah < best_h[idx])
        up = idx[better]
        best_W[up], best_h[up], best_res[up] = Wk[better], ah[better], ag[better]
        best_N1[up], iters[up] = D1[better], k
        newly = met & (first_met[idx] < 0)
        first_met[idx[newly]] = k
        with np.errstate(invalid="ignore"):
            hp = 1.0 + slope * Nm1            # h' >= 1
            # predicted correction |h|/h' at rounding level relative to W, or |h| at the rounding
            # floor of its own evaluation (a further step would only move W within that noise)
            fine = (ah <= _FINE * Wk * hp) | (ah <= _FLOOR * est)
            stalled = ah >= prev[idx]         # the verified error bound stopped falling
        polished = (first_met[idx] >= 0) & (k - first_met[idx] >= _POLISH)
        prev[idx] = ah
        lost = broken & ~np.isfinite(best_h[idx])
        codes[idx[lost]] = "overflow"
        iters[idx[lost]] = k
        stop = (np.isfinite(best_h[idx]) & (fine | stalled | polished)) | broken
        keep = ~stop
        idx, h, hp = idx[keep], h[keep], hp[keep]
        if idx.size == 0 or k == max_iter:
            break
        W[idx] = W[idx] - h / hp
    accepted = np.isfinite(best_h)
    codes = np.where(accepted, "ok", codes)
    iters = np.where(codes == "no_convergence", max_iter, iters)
    resid = np.where(accepted, best_res, np.nan)
    with np.errstate(invalid="ignore"):
        floor = accepted & (best_h > tol)
    return best_W, iters, resid, best_N1, codes, floor


def _finish(W, iters, resid, N1, codes, *, mb: float, one_minus: float, lam: float, model_id: str,
            scalar: bool, shape: tuple[int, ...], extra: Mapping[str, Any], method: str,
            floor: np.ndarray | None = None) -> WarrantResult:
    ok = codes == "ok"
    kappa = np.where(ok, mb * N1, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        cond = np.where(ok, 1.0 / (one_minus + mb * (1.0 - N1)), np.nan)
    resid = np.where(ok, resid, np.nan)
    n_fail = int(np.count_nonzero(codes == "no_convergence"))
    n_ovf = int(np.count_nonzero(codes == "overflow"))
    n_floor = 0 if floor is None else int(np.count_nonzero(floor))
    warns = []
    if n_fail:
        warns.append(f"{n_fail} cell(s) did not meet |W - f(W)| <= {_RES_TOL:g} S within {int(_MAX_ITER)} "
                     "Newton steps: price NaN, code no_convergence")
    if n_ovf:
        warns.append(f"{n_ovf} cell(s) have a BSM value beyond the float range (e.g. r T < -709.78): "
                     "price NaN, code overflow")
    if n_floor:
        warns.append(f"{n_floor} cell(s) were accepted at the rounding floor of the residual evaluation: "
                     f"their verified error bound exceeds {_RES_TOL:g} S (strikes far above the spot with "
                     "very large m/n and sigma sqrt(T); the value is the float64 solution, its error "
                     "cannot be verified below that floor)")
    diag = {
        "codes": _cells_out(codes, scalar, shape), "method": method,
        "n_no_convergence": n_fail, "n_overflow": n_ovf,
        "n_nan_input": int(np.count_nonzero(codes == "nan_input")),
        "n_rounding_floor": n_floor,
        "max_iter": int(_MAX_ITER), "residual_tol_rel": _RES_TOL, "sigma": _SIGMA_TEXT,
        **extra, "warnings": tuple(warns),
    }
    return WarrantResult(
        price=_cells_out(W, scalar, shape), lam=lam, iterations=_cells_out(iters, scalar, shape),
        residual=_cells_out(resid, scalar, shape), kappa=_cells_out(kappa, scalar, shape),
        cond=_cells_out(cond, scalar, shape), model_id=model_id, units=_UNITS, diagnostics=diag)


# --------------------------------------------------------------------------- public functions

def warrant_price(S, K, T, r, sigma, *, n_shares, n_warrants) -> WarrantResult:
    """[X] Per-warrant value under general dilution: the fixed point W = lam BS(S + (m/n) W, K),
    lam = n/(n + m) (equivalently BS((n S + m W)/(n + m), lam K); ERRATA BS-02, BS-13).

    S stock price >= 0, K stated strike > 0 (currency); T years; r continuous rate; sigma the volatility
    of total equity (stock + warrants); ``n_shares`` (> 0) and ``n_warrants`` (>= 0) are scalar counts
    (only m/n matters). Vectorized Newton from W0 = lam BS(S, K): accepted on the verified residual test
    |W - f(W)| <= 1e-12 S together with the verified error bound |W - W*| <= 1e-12 S (put-parity form of
    the residual deep in the money; review finding R4-01), then refined by at most 2 verified steps
    (module docstring); at most ``_MAX_ITER`` = 50 steps; a non-converged cell is NaN with code
    ``no_convergence``. m = 0 gives BS(S, K) exactly. Returns a ``WarrantResult`` (model_id
    "bs1973:warrant"; measure "Q")."""
    n, m, a, lam, kap = _dilution(n_shares, n_warrants)
    scalar, shape, (S_, K_, T_, r_, s_) = _market("S", S, K, T, r, sigma)
    W, it, res, N1, codes, floor = _newton(S_, K_, T_, r_, s_, mult=lam, alpha=1.0, beta=a, mb=kap,
                                           one_minus=lam)
    return _finish(W, it, res, N1, codes, mb=kap, one_minus=lam, lam=lam, model_id="bs1973:warrant",
                   scalar=scalar, shape=shape, method="newton", floor=floor,
                   extra={"n_shares": n, "n_warrants": m, "m_over_n": a})


def warrant_price_doubling(S, K, T, r, sigma) -> WarrantResult:
    """[R-exact] The paper's doubling case (m = n, exercise doubles the share count; Black & Scholes 1973,
    p. 648): the warrant is an option on a share of equity at half the stated strike,
    W = BS((S + W)/2, K/2) = 1/2 BS(S + W, K) (ERRATA BS-01: never 1/2 BS((S + W)/2, K/2)).

    Solved by the same Newton as ``warrant_price`` on the paper form; sigma is the volatility of total
    equity. Returns a ``WarrantResult`` (lam 0.5, model_id "bs1973:warrant_doubling", measure "Q")."""
    scalar, shape, (S_, K_, T_, r_, s_) = _market("S", S, K, T, r, sigma)
    half = 0.5
    W, it, res, N1, codes, floor = _newton(S_, half * K_, T_, r_, s_, mult=1.0, alpha=half, beta=half,
                                           mb=half, one_minus=half)
    return _finish(W, it, res, N1, codes, mb=half, one_minus=half, lam=half,
                   model_id="bs1973:warrant_doubling", scalar=scalar, shape=shape, method="newton",
                   floor=floor, extra={"n_shares": 1.0, "n_warrants": 1.0, "m_over_n": 1.0})


def warrant_price_from_equity(A, K, T, r, sigma, *, n_shares, n_warrants) -> WarrantResult:
    """[R-exact] Closed form when the total equity value A = n S + m W (all stock plus all warrants) is
    observed: W = BS(A/(n + m), lam K), lam = n/(n + m) (ERRATA BS-01, BS-02, BS-13). No fixed point is
    solved (iterations 0, residual 0.0); kappa and cond are those of the equivalent stock-price fixed
    point at this solution. sigma is the volatility of total equity. Returns a ``WarrantResult``
    (model_id "bs1973:warrant_equity", measure "Q")."""
    n, m, a, lam, kap = _dilution(n_shares, n_warrants)
    scalar, shape, (A_, K_, T_, r_, s_) = _market("A", A, K, T, r, sigma)
    tot = n + m
    C, D1 = _call(A_ / tot, lam * K_, T_, r_, s_)
    nan_in = np.isnan(A_) | np.isnan(K_) | np.isnan(T_) | np.isnan(r_) | np.isnan(s_)
    broken = ~nan_in & ~np.isfinite(C)
    codes = np.where(nan_in, "nan_input", np.where(broken, "overflow", "ok")).astype("<U14")
    ok = codes == "ok"
    W = np.where(ok, C, np.nan)
    resid = np.where(ok, 0.0, np.nan)
    iters = np.zeros(A_.size, dtype=np.int64)
    return _finish(W, iters, resid, D1, codes, mb=kap, one_minus=lam, lam=lam,
                   model_id="bs1973:warrant_equity", scalar=scalar, shape=shape, method="closed_form",
                   extra={"n_shares": n, "n_warrants": m, "m_over_n": a})
