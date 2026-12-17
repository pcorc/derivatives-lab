"""QMLE driver and standard errors of the GARCH family (private to ``dlab.volforecast``) [M].

Purpose
    The quasi-maximum-likelihood estimator behind ``garch.fit`` (Phase 6 contract VF4, VF5, VF16, §5.3). The
    optimizer, the deterministic start grid and the Hessian / sandwich helpers are private to this module (there
    is no ``dlab._util.optim``; P7 calibration may promote them). ``qmle(returns, spec, *, init, cov_type)`` is
    the driver; its signature is internal (contract §5.3).

Algorithm (VF4)
    1. Scale: x = r/s with s the RMS of the sample (of r − r̄ when ``mean="constant"``); a constant series
       (zero sample variance, any constant: ptp(r) = 0) raises naming ``returns``, and so does a constant |r|
       under ``mean="zero"`` (both leave the likelihood flat along ω = c²(1 − Σα − Σβ), unidentified).
       Natural parameters θ_x on the scaled data: ω_x = ω/s², μ_x = μ/s; α, γ, β, ν unchanged.
    2. Backcast (VF3), fixed once on the scaled data: ``recursions.backcast`` of x (zero mean) or of x − x̄ (constant
       mean: the residuals at the starting μ, held fixed while μ is optimized, as the ``arch`` package does);
       ``init="sample_var"``: the mean square of the same residuals.
    3. Objective: the MEAN negative log-likelihood −(1/n) Σ ℓ_t(θ_x) on the scaled data, evaluated inside
       ``np.errstate(all="ignore")``. It returns the finite penalty ``_PENALTY`` = 1e12 when any σ² ≤ 0, any term
       is non-finite or θ_x is not finite (never ±inf or NaN, which SLSQP's line search cannot use).
    4. Bounds (scaled): ω ≥ 1e-12, α ∈ [0, 1], γ ∈ [−1, 2], β ∈ [0, 1], ν ∈ [2.05, 500], μ free. Linear
       constraints as ``scipy.optimize.LinearConstraint`` (analytic Jacobian): α + κ⁻γ + β ≤ 1 − 1e-6
       (κ⁻ = E[z²·1(z<0)], ERRATA GV-07) and α_i + γ_i ≥ 0.
    5. Deterministic start grid (no seed): persistence P₀ ∈ {0.90, 0.97, 0.995} × α-share α/(α+β) ∈ {0.05, 0.10,
       0.20} (× γ₀ ∈ {0, α₀} for GJR, β₀ = P₀ − α₀ − κ⁻γ₀) × ν₀ ∈ {5, 10} for t; ARCH(p) (q = 0): Σα₀ ∈ {0.1, 0.3,
       0.5, 0.7, 0.9}; lag coefficients split evenly over the lags; ω₀ = max(1e-4, 1 − P₀) (variance targeting on
       unit-variance data); μ₀ = x̄. The two starts with the best objective are optimized by
       ``scipy.optimize.minimize(method="SLSQP")`` (ftol 1e-10, maxiter 500); the best converged one wins (else the
       best one, flagged ``converged=False`` with the optimizer message).
    6. Warning safety (binding; G10 runs ``-W error::RuntimeWarning``): every ``minimize`` call runs under
       ``warnings.catch_warnings(record=True)`` with ``simplefilter("always")``; each captured message is counted in
       ``optimizer_warnings`` (message → count; scipy 1.11's "Values in x were outside bounds during a minimize
       step, clipping to bounds" is expected) and none is re-raised.
    7. The optimum is projected onto the box (clip) and onto α_i + γ_i ≥ 0 (SLSQP may return −1e-17), then mapped
       back: θ = D⊙θ_x (ω·s², μ·s); ℓ_dec = ℓ_x − n ln s, ℓ_x = Σ ℓ_t at the projected optimum (exactly scale
       equivariant; ERRATA GV-10 generalized).

Standard errors (VF5)
    On the scaled problem at θ̂_x, mapped back by cov_dec = cov_x ⊙ (D D'):
    * Hessian of Σℓ_t by four-point central differences, step h_i = 1e-4·max(|θ_i|, 1e-3), Richardson-extrapolated
      (4H(h) − H(2h))/3 (removes the O(h²) truncation error, ≈ 2e-5 relative on the SEs without it). The floor is
      1 for μ, whose scale on x is the unit RMS: a step relative to |μ| ≪ 1 divides the rounding of Σℓ_t by a
      tiny h² (SE(μ) was off by 1e-5 to 3e-3 relative for |μ| ≤ 6e-3);
    * non-robust: (−H)⁻¹ (inverse observed information); robust (Bollerslev-Wooldridge): H⁻¹ J H⁻¹ with
      J = Σ_t g_t g_t', g_t the per-observation scores by central differences (step 1e-5·max(|θ_i|, 1e-3),
      floor 1 for μ);
    * every evaluation inside ``np.errstate(all="ignore")``; a non-finite stencil value or a −H that is not positive
      definite gives NaN SEs with ``se_status`` naming the reason (never a silent number).

Units
    Scaled quantities are dimensionless (x has unit RMS); the returned parameters are natural decimal units (ω
    decimal² per session, μ decimal per session, α, γ, β dimensionless, ν degrees of freedom), the
    log-likelihood is on decimal returns (nats), the backcast decimal² per session, s decimal per session.

Sources: Phase 6 interface contract §0.3 VF3, VF4, VF5, VF16, §5.3, §5.4; SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §3.9
    (QMLE), §6 A11 (multistart, backcast, ν > 2.05; the softplus / L-BFGS-B recipe is replaced, contract §15 Q1),
    §7.2 P8 / P9; specs/COMPONENT_CATALOG.md GV.C17; IMPLEMENTATION_PLAN.md §7 (own QMLE, `arch` as oracle only);
    ERRATA GV-07 (κ⁻ in the persistence constraint), GV-10 (scale map), GV-27 (optimizer-stopping agreement).
    Tag [M].

Limitations
    The optimum is the optimizer's best point: scipy 1.11 and 1.18 SLSQP stop at different points (≈ 1e-5
    relative in ω), so agreement statements are log-likelihood and SE-band statements, never parameter identities
    at 1e-10 (contract §13.4). Finite-difference SEs (≈ 1e-6 relative after the Richardson step;
    more for an α or γ near 0, whose step shrinks with it). The persistence
    constraint keeps fits strictly stationary (P ≤ 1 − 1e-6); IGARCH is not estimated (EWMA is the fixed-λ
    integrated model). Boundary solutions (α̂ = 0, ν̂ at 500) are flagged; their SEs are not asymptotically valid.
    Only the exactly degenerate samples above are refused; a near-degenerate one (e.g. ±c alternating under
    ``mean="constant"``) is fitted and shows up as ``se_status="hessian_not_negative_definite"`` with NaN SEs.
"""
from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
from scipy import optimize

from .innovations import _terms_unchecked
from .recursions import _backcast, _garch_path

__all__: list[str] = []

#: finite objective penalty in scaled units (VF4; never +inf / NaN)
_PENALTY = 1e12
#: the persistence constraint α + κ⁻γ + β ≤ 1 − _PERSISTENCE_MARGIN (VF4)
_PERSISTENCE_MARGIN = 1e-6
_SLSQP_FTOL = 1e-10
_SLSQP_MAXITER = 500
#: number of best grid starts that are optimized (contract §5.3)
_N_BEST = 2
#: a scaled parameter within this distance of a bound is flagged ``boundary`` (contract §5.3)
_BOUNDARY_TOL = 1e-6
_HESS_REL_STEP = 1e-4
_SCORE_REL_STEP = 1e-5
_STEP_FLOOR = 1e-3
_OMEGA_LOWER = 1e-12
_GAMMA_BOUNDS = (-1.0, 2.0)
_NU_BOUNDS = (2.05, 500.0)
#: stated sample-size floor of a QMLE fit (contract VF4)
MIN_OBS = 100
INITS: tuple[str, ...] = ("backcast", "sample_var")

#: the optimizer entry point (a module attribute so the warning-safety test can wrap it)
_minimize = optimize.minimize


class _Problem:
    """The scaled QMLE problem of one sample and one spec (module docstring, steps 1–4)."""

    def __init__(self, r: np.ndarray, spec: Any, *, init: str, kappa: float):
        self.spec = spec
        self.names = spec.param_names
        self.dist = spec.dist
        self.constant = spec.mean == "constant"
        self.kappa = float(kappa)
        self.n = int(r.size)
        # Zero sample variance (any constant, not only 0) leaves the QMLE unidentified: with r_t = c every
        # (omega, alpha, beta) on omega = c^2 (1 - alpha - beta) fits equally (SPEC_GREEKS §6 edge cases; review
        # R3-VF-02). Under the zero mean the same holds whenever r_t^2 is constant (|r_t| = c).
        if float(np.ptp(r)) == 0.0:
            raise ValueError("returns is a constant series (zero sample variance): the QMLE is unidentified")
        if not self.constant and float(np.ptp(np.abs(r))) == 0.0:
            raise ValueError("returns has constant |r_t| (constant squared returns) under mean='zero': the "
                             "variance dynamics are unidentified")
        mu0 =float(np.mean(r)) if self.constant else 0.0
        s = float(np.sqrt(np.mean((r - mu0) ** 2)))
        if not (s > 0.0 and math.isfinite(s)):
            raise ValueError("returns is a constant series (RMS of the residuals is 0): the QMLE is undefined")
        self.s = s
        self.x = r / s
        self.mu0_x = mu0 / s
        resid0 = self.x - np.mean(self.x) if self.constant else self.x
        self.bc_x = _backcast(resid0) if init == "backcast" else float(np.mean(resid0 * resid0))
        self.D = np.ones(len(self.names))
        self.D[self.names.index("omega")] = s * s
        if self.constant:
            self.D[self.names.index("mu")] = s
        idx = {nm: i for i, nm in enumerate(self.names)}
        self.i_mu = idx.get("mu")
        self.i_omega = idx["omega"]
        self.i_alpha = [idx[f"alpha[{i}]"] for i in range(1, spec.p + 1)]
        self.i_gamma = [idx[f"gamma[{i}]"] for i in range(1, spec.o + 1)]
        self.i_beta = [idx[f"beta[{j}]"] for j in range(1, spec.q + 1)]
        self.i_nu = idx.get("nu")

    # ---------------------------------------------------------------------------------- likelihood
    def terms(self, th: np.ndarray) -> np.ndarray | None:
        """ℓ_t on the scaled data at θ_x, or None when σ² ≤ 0 / non-finite or ν ≤ 2 (callers hold errstate)."""
        if not np.all(np.isfinite(th)):
            return None
        eps = self.x - th[self.i_mu] if self.constant else self.x
        path = _garch_path(eps, float(th[self.i_omega]), th[self.i_alpha], th[self.i_gamma], th[self.i_beta],
                           self.bc_x)
        s2 = path[:-1]
        if not np.all(s2 > 0.0) or not np.all(np.isfinite(s2)):
            return None
        nu = None
        if self.i_nu is not None:
            nu = float(th[self.i_nu])
            if not nu > 2.0:
                return None
        return _terms_unchecked(eps, s2, self.dist, nu)

    def objective(self, th: Any) -> float:
        """Mean negative log-likelihood (scaled), or the finite ``_PENALTY`` (VF4); never warns."""
        with np.errstate(all="ignore"):
            v = self.terms(np.asarray(th, dtype=np.float64))
            if v is None or not np.all(np.isfinite(v)):
                return _PENALTY
            return float(-np.mean(v))

    def loglik_scaled(self, th: np.ndarray) -> float:
        with np.errstate(all="ignore"):
            v = self.terms(th)
            return math.nan if v is None else float(np.sum(v))

    # ---------------------------------------------------------------------------------- feasible set
    def bounds(self) -> list[tuple[float | None, float | None]]:
        out: list[tuple[float | None, float | None]] = []
        for nm in self.names:
            if nm == "mu":
                out.append((None, None))
            elif nm == "omega":
                out.append((_OMEGA_LOWER, None))
            elif nm == "nu":
                out.append(_NU_BOUNDS)
            elif nm.startswith("gamma"):
                out.append(_GAMMA_BOUNDS)
            else:
                out.append((0.0, 1.0))
        return out

    def persistence_row(self) -> np.ndarray:
        row = np.zeros(len(self.names))
        row[self.i_alpha] = 1.0
        row[self.i_beta] = 1.0
        row[self.i_gamma] = self.kappa
        return row

    def constraints(self) -> list[optimize.LinearConstraint]:
        k = len(self.names)
        cons = [optimize.LinearConstraint(self.persistence_row()[None, :], -np.inf, 1.0 - _PERSISTENCE_MARGIN)]
        for ia, ig in zip(self.i_alpha, self.i_gamma):
            row = np.zeros(k)
            row[ia] = row[ig] = 1.0
            cons.append(optimize.LinearConstraint(row[None, :], 0.0, np.inf))
        return cons

    def project(self, th: np.ndarray) -> np.ndarray:
        """Clip onto the box and onto α_i + γ_i ≥ 0 (removes SLSQP's −1e-17 overshoots)."""
        out = th.copy()
        for i, (lo, hi) in enumerate(self.bounds()):
            if lo is not None:
                out[i] = max(out[i], lo)
            if hi is not None:
                out[i] = min(out[i], hi)
        for ia, ig in zip(self.i_alpha, self.i_gamma):
            if out[ia] + out[ig] < 0.0:
                out[ig] = -out[ia]
        return out

    # ---------------------------------------------------------------------------------- start grid
    def start_grid(self) -> list[np.ndarray]:
        spec, kap = self.spec, self.kappa
        combos: list[tuple[float, float, float]] = []
        if spec.q == 0:
            for at in (0.1, 0.3, 0.5, 0.7, 0.9):
                for gt in ((0.0, at) if spec.o else (0.0,)):
                    if at + kap * gt <= 0.995:
                        combos.append((at, gt, 0.0))
        else:
            for p0 in (0.90, 0.97, 0.995):
                for share in (0.05, 0.10, 0.20):
                    a0 = share * p0
                    for gt in ((0.0, a0) if spec.o else (0.0,)):
                        combos.append((a0, gt, p0 - a0 - kap * gt))
        out = []
        for at, gt, bt in combos:
            pers = at + kap * gt + bt
            for nu0 in ((5.0, 10.0) if spec.dist == "t" else (None,)):
                th = np.empty(len(self.names))
                if self.i_mu is not None:
                    th[self.i_mu] = self.mu0_x
                th[self.i_omega] = max(1e-4, 1.0 - pers)
                th[self.i_alpha] = at / spec.p
                if spec.o:
                    th[self.i_gamma] = gt / spec.o
                if spec.q:
                    th[self.i_beta] = bt / spec.q
                if self.i_nu is not None:
                    th[self.i_nu] = nu0
                out.append(th)
        return out

    def boundary(self, th: np.ndarray) -> dict[str, bool]:
        flags = {}
        for nm, v, (lo, hi) in zip(self.names, th, self.bounds()):
            at_lo = lo is not None and v - lo <= _BOUNDARY_TOL
            at_hi = hi is not None and hi - v <= _BOUNDARY_TOL
            flags[nm] = bool(at_lo or at_hi)
        return flags


def _optimize(prob: _Problem) -> dict[str, Any]:
    starts = prob.start_grid()
    values = [prob.objective(s0) for s0 in starts]
    order = np.argsort(values, kind="stable")[:_N_BEST]
    bounds, cons = prob.bounds(), prob.constraints()
    caught: dict[str, int] = {}
    best = None
    for i in order:
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            res = _minimize(prob.objective, starts[i], method="SLSQP", bounds=bounds, constraints=cons,
                            options={"ftol": _SLSQP_FTOL, "maxiter": _SLSQP_MAXITER})
        for w in rec:
            key = f"{w.category.__name__}: {w.message}"
            caught[key] = caught.get(key, 0) + 1
        fun = float(res.fun)
        ok = bool(res.success) and math.isfinite(fun) and fun < _PENALTY
        if best is None or (ok and not best["ok"]) or (ok == best["ok"] and fun < best["fun"]):
            best = {"res": res, "ok": ok, "fun": fun, "start": starts[i]}
    assert best is not None
    return {**best, "n_starts": len(starts), "optimizer_warnings": caught}


def _hessian(f, th: np.ndarray, h: np.ndarray) -> np.ndarray:
    k = th.size
    H = np.empty((k, k))
    for i in range(k):
        for j in range(i, k):
            ei = np.zeros(k)
            ei[i] = h[i]
            ej = np.zeros(k)
            ej[j] = h[j]
            H[i, j] = H[j, i] = (f(th + ei + ej) - f(th + ei - ej) - f(th - ei + ej) + f(th - ei - ej)) \
                / (4.0 * h[i] * h[j])
    return H


def _standard_errors(prob: _Problem, th: np.ndarray) -> dict[str, Any]:
    """VF5 standard errors at the scaled optimum ``th`` (module docstring), mapped back to natural units."""
    k = th.size
    nan_map = {nm: math.nan for nm in prob.names}
    nan_cov = np.full((k, k), np.nan)
    out = {"se_nonrobust": nan_map, "se_robust": dict(nan_map), "cov_nonrobust": nan_cov,
           "cov_robust": nan_cov.copy(), "se_status": "ok", "hessian_min_eig": math.nan}

    def f(t: np.ndarray) -> float:
        v = prob.terms(t)
        return math.nan if v is None else float(np.sum(v))

    floor = np.full(k, _STEP_FLOOR)
    if prob.i_mu is not None:
        floor[prob.i_mu] = 1.0                 # μ_x lives on the unit RMS of x, not on |μ_x|
    with np.errstate(all="ignore"):
        h = _HESS_REL_STEP * np.maximum(np.abs(th), floor)
        H = (4.0 * _hessian(f, th, h) - _hessian(f, th, 2.0 * h)) / 3.0
        hs = _SCORE_REL_STEP * np.maximum(np.abs(th), floor)
        cols = []
        for i in range(k):
            e = np.zeros(k)
            e[i] = hs[i]
            up, dn = prob.terms(th + e), prob.terms(th - e)
            if up is None or dn is None:
                cols = None
                break
            cols.append((up - dn) / (2.0 * hs[i]))
    if not np.all(np.isfinite(H)) or cols is None:
        out["se_status"] = "nonfinite_likelihood_near_optimum"
        return out
    G = np.column_stack(cols)
    if not np.all(np.isfinite(G)):
        out["se_status"] = "nonfinite_likelihood_near_optimum"
        return out
    neg_h = -0.5 * (H + H.T)
    eig = np.linalg.eigvalsh(neg_h)
    out["hessian_min_eig"] = float(eig[0])
    if not eig[0] > 0.0:
        out["se_status"] = "hessian_not_negative_definite"
        return out
    h_inv = np.linalg.inv(neg_h)
    dd = np.outer(prob.D, prob.D)
    cov_nr = h_inv * dd
    cov_r = (h_inv @ (G.T @ G) @ h_inv) * dd
    with np.errstate(invalid="ignore"):
        se_nr = np.sqrt(np.where(np.diag(cov_nr) >= 0.0, np.diag(cov_nr), np.nan))
        se_r = np.sqrt(np.where(np.diag(cov_r) >= 0.0, np.diag(cov_r), np.nan))
    out.update(se_nonrobust=dict(zip(prob.names, se_nr.tolist())), se_robust=dict(zip(prob.names, se_r.tolist())),
               cov_nonrobust=cov_nr, cov_robust=cov_r)
    return out


def qmle(returns: np.ndarray, spec: Any, *, init: str = "backcast", kappa: float = 0.5,
         with_se: bool = True) -> dict[str, Any]:
    """Fit ``spec`` to the decimal returns ``returns`` (a finite 1-D float array, validated by the caller).

    Returns a dict: params (name → decimal), theta_scaled, start (name → scaled start), scale, backcast (decimal),
    backcast_scaled, loglik (decimal), loglik_scaled, k, n, aic, bic, converged, message, nit, n_starts,
    optimizer_warnings, boundary (name → bool), persistence, and (``with_se``, the default) the
    ``_standard_errors`` keys; ``with_se=False`` (forecaster refits, which never use SEs) skips them and sets
    ``se_status`` to ``"not_computed"``."""
    r = np.asarray(returns, dtype=np.float64)
    if init not in INITS:
        raise ValueError(f"init must be one of {INITS}, got {init!r}")
    prob = _Problem(r, spec, init=init, kappa=kappa)
    opt = _optimize(prob)
    res = opt["res"]
    th_x = prob.project(np.asarray(res.x, dtype=np.float64))
    ll_x = prob.loglik_scaled(th_x)
    ll = ll_x - prob.n * math.log(prob.s)
    k = len(prob.names)
    th = th_x * prob.D
    out = {
        "params": dict(zip(prob.names, th.tolist())),
        "theta_scaled": th_x,
        "start": dict(zip(prob.names, np.asarray(opt["start"]).tolist())),
        "scale": prob.s,
        "backcast": prob.bc_x * prob.s * prob.s,
        "backcast_scaled": prob.bc_x,
        "loglik": ll,
        "loglik_scaled": ll_x,
        "k": k,
        "n": prob.n,
        "aic": -2.0 * ll + 2.0 * k,
        "bic": -2.0 * ll + k * math.log(prob.n),
        "converged": bool(opt["ok"]) and math.isfinite(ll),
        "message": str(res.message),
        "nit": int(getattr(res, "nit", -1)),
        "n_starts": opt["n_starts"],
        "optimizer_warnings": opt["optimizer_warnings"],
        "boundary": prob.boundary(th_x),
        "persistence": float(prob.persistence_row() @ th_x),
        "param_names": tuple(prob.names),
    }
    if with_se:
        out.update(_standard_errors(prob, th_x))
    else:
        out["se_status"] = "not_computed"
    return out
