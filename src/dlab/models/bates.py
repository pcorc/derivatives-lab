"""Bates (1996) stochastic volatility with lognormal jumps (SVJ) — catalog MS.C21.

Purpose: European calls and puts under the Bates model by characteristic-function integration,
reusing the Heston engine of ``dlab.models.heston`` (trap-free, cancellation-free CF; adaptive,
self-checking composite Gauss-Legendre quadrature; Gil-Pelaez P1/P2 assembly; Greeks on the base
nodes), plus a Monte Carlo cross-check (full-truncation Euler variance and asset legs with exact
terminal compound-Poisson jumps). Vectorized over K only: S, T, r, q and the model parameters are
scalars (ValueError otherwise). Measure label ``Q-model:bates``.

Model (risk-neutral; Heston parameters already starred, jump parameters under Q):

    dS/S = (r - q - lam m) dt + sqrt(v) dW1 + (J - 1) dN,    ln J ~ Normal(mu_j, delta^2),
    dv   = kappa (theta - v) dt + xi sqrt(v) dW2,            d<W1, W2> = rho dt,
    N ~ Poisson(lam) independent of (W1, W2) and of the jump sizes,  m = E[J - 1] = e^{mu_j + delta^2/2} - 1.

Characteristic function of x = ln(S_T / F), F = S e^{(r - q) T} (independence of the jump part):

    phi(z) = phi_H(z) * phi_J(z),
    log phi_J(z) = lam T (exp(i z mu_j - delta^2 z^2 / 2) - 1) - i z lam m T,

phi_H the Heston CF of ``heston._log_cf_x`` (module docstring there; ERRATA HP-02, HP-18, HP-24).
exp(w) - 1 is evaluated with the cancellation-free complex expm1 of the Heston module and m with
math.expm1, so the compensator is exact to rounding: phi(-i) = 1 (E[S_T] = F) and |phi(u)| <= 1,
|phi(u - i)| <= 1 hold for the jump factor alone (Re log phi_J(u - i) = lam T (e^{mu_j + delta^2/2
- delta^2 u^2/2} cos(.) - 1 - m) <= 0). Pricing as in Heston:

    P1 = 1/2 + (1/pi) Int_0^inf Im[e^{iuk} phi(u - i)] / u du,  P2 = 1/2 + (1/pi) Int_0^inf Im[e^{iuk} phi(u)] / u du,
    Call = S e^{-qT} P1 - K e^{-rT} P2,  Put = K e^{-rT} (1 - P2) - S e^{-qT} (1 - P1),  k = ln(F / K).

Quadrature: the adaptive rule of ``heston.price`` with three changes. (1) u_max is chosen on the
HESTON CF alone: |phi_J| <= 1 on both integration lines, so the Heston integrand modulus is an
envelope of the Bates one and its tail bound stays valid (the jump factor does not decay at all
when delta = 0, which would break a numerical decay-rate search). At xi = 0 the large-u
exponential decay term of the starting guess is dropped (it divides by xi). (2) The panel width
uses max |d log phi_H / du| on the probe grid plus the analytic bound of the jump phase rate
lam T [max(1, 1 + m)(|mu_j| + delta^2 + delta e^{-1/2}) + |m|] over both lines (|e^w| <= 1 on the
real line, <= 1 + m on u - i), so jump oscillations narrower than the probe spacing are still
resolved. (3) Head depth is Heston's (HP-18): under the share measure the
jumps are a compound Poisson with intensity lam (1 + m) and log-jump mean mu_j + delta^2, which adds
no near-zero peak. The convergence check (panel bisection + tail bound + CF modulus bound), the NaN
threshold max(1e-7, quad_tol) (S e^{-qT} + K e^{-rT}) and every diagnostic key are Heston's.
At lam = 0 the jump factor is skipped, so for xi > 0 the node set and price equal
``heston.price``'s (at xi = 0 heston.price uses its Black-Scholes closed form, Bates the CF; they
agree to ~1e-13).

Greeks (opt-in, raw calculus; docs/conventions.md §2): delta = e^{-qT} P1 (call),
-e^{-qT} (1 - P1) (put), analytic (homogeneity of degree one in (S, K)). Gamma, vega, theta, rho
and the extras are central differences on the SAME quadrature nodes as the base price, with
Heston's steps (``central_bump``, step actually taken in the denominator). Units: vega =
dV/d(sqrt v0) per 1.00 of spot vol (``vega_kind = "sqrt_v0"``, not a Black-Scholes vega); theta =
dV/dt per calendar year; rho = dV/dr per 1.00 (q fixed); extras dv0, dtheta (per 1.00 of
variance), dxi, drho, dkappa (Heston), dlam (per 1.00 of jumps per year), dmu_j (per 1.00 of log
jump mean), ddelta (per 1.00 of log jump std). dlam and ddelta are one-sided at lam = 0 / delta = 0
(lower leg clipped at the boundary; absolute step floor 1e-6).

Units: S, K currency; T years (ACT/365F); r, q continuous annual decimals; v0, theta annualised
variances; xi per sqrt(year); kappa, lam per year; mu_j, delta in log-return units.

Input policy: ``params`` is a Q-labelled ``HestonParams`` (or duck-typed object with kappa, theta,
xi, rho, v0; a "P" label raises). lam >= 0, delta >= 0, all finite or NaN (+/-inf raises naming the
argument); arrays for S, T, r, q, lam, mu_j, delta raise. NaN in S, T, r, q, lam, mu_j or delta
gives NaN prices (and Greeks) with ``diagnostics["error"] = "NaN input"``; a NaN strike is NaN in
its own cell. A mean jump m whose lam (1 + m) T overflows (mu_j + delta^2/2 beyond ~700) is
unreachable numerically: NaN prices plus ``diagnostics["error"]``. T <= 1e-12 returns the payoff
(gamma NaN at S = K, theta NaN); S = 0 returns call 0, put K e^{-rT}.

Limitations:
- European only; calls and puts share one integral pair, so parity is a wiring check only (HP-23).
- The u_max envelope ignores the extra decay from delta > 0, so very jump-heavy, low-diffusion
  sets use more nodes than needed (correct, slower). Very short T with tiny v0 and xi needs many
  panels (as for Heston); strikes beyond ``max_nodes`` come back NaN with a diagnostic.
- The error estimate covers prices, not Greeks (finite differences inherit the price accuracy).
- ``price_mc`` is biased where full-truncation Euler is (Feller violated, coarse steps); a warning is
  added when 2 kappa theta < xi^2. Jumps are sampled exactly at T (they enter x additively and are
  independent of the diffusion), so the jump leg itself has no discretisation bias.
- Worthless options can come back O(1e-14 S) negative from rounding; prices are not clipped.

Sources: Bates (1996) "Jumps and stochastic volatility: exchange rate processes implicit in
Deutsche Mark options", RFS 9(1), CF of the SVJ log price (appendix); Heston (1993) eqs. 17-18, 27;
Merton (1976) eq. 19 (jump CF / series limit); Albrecher et al. (2007); Gil-Pelaez (1951); Lewis
(2001) (test oracle); catalog MS.C21 (acceptance: lam = 0 -> Heston, xi -> 0 with v0 = theta =
sigma^2 -> Merton); ERRATA HP-02, HP-13, HP-18, HP-23, HP-24, HP-28, MS-27, DO-01.
"""
from __future__ import annotations

import math

import numpy as np

from .._util.arrays import as_float_array
from .._util.rng import DEFAULT_SEED, make_rng
from .._util.validate import (
    central_bump,
    check_finite_or_nan,
    check_lognormal_inputs,
    check_right,
)
from ..core.result import GreekVector, PricingResult
from . import heston as _h
from .monte_carlo import _check_count, _r1, _strikes

__all__ = ["price", "price_mc", "log_cf"]

_MEASURE = "Q-model:bates"
_VEGA_KIND = "sqrt_v0"
_EXTRAS = ("dv0", "dtheta", "dxi", "drho", "dkappa", "dlam", "dmu_j", "ddelta")
_STEP_FLOOR = 1e-6
_UNITS = dict(_h._UNITS)
_UNITS.update({
    "dlam": "dV/dlam per 1.00 of jump intensity (jumps per year)",
    "dmu_j": "dV/dmu_j per 1.00 of mean log jump size",
    "ddelta": "dV/ddelta per 1.00 of log jump standard deviation",
})
_PNAMES = ("kappa", "theta", "xi", "rho", "v0", "lam", "mu_j", "delta")


# ---------------------------------------------------------------------------
# characteristic function
# ---------------------------------------------------------------------------

def _log_cf_jump(z, tau, lam, mu_j, delta, m) -> np.ndarray:
    """log phi_J(z) = lam tau (e^{i z mu_j - delta^2 z^2/2} - 1) - i z lam m tau (cancellation-free)."""
    z = np.atleast_1d(np.asarray(z, dtype=complex))
    iz = 1j * z
    w = iz * mu_j - 0.5 * delta * delta * (z * z)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        return lam * tau * (_h._cexpm1(w) - iz * m)


def _log_cf(z, tau, p) -> np.ndarray:
    """log phi(z) of x = ln(S_T/F); p = (kappa, theta, xi, rho, v0, lam, mu_j, delta)."""
    out = _h._log_cf_x(z, tau, *p[:5])
    lam, mu_j, delta = p[5:]
    if lam != 0.0:
        out = out + _log_cf_jump(z, tau, lam, mu_j, delta, math.expm1(mu_j + 0.5 * delta * delta))
    return out


def log_cf(z, T, kappa, theta, xi, rho, v0, lam, mu_j, delta) -> np.ndarray:
    """log E[exp(i z x)], x = ln(S_T / F), under Bates (complex z array; 1-D complex array out).

    Public for tests and for calibration / density tools. No input validation beyond numpy's."""
    return _log_cf(z, float(T), (kappa, theta, xi, rho, v0, lam, mu_j, delta))


# ---------------------------------------------------------------------------
# quadrature (Heston's adaptive rule with the Bates CF)
# ---------------------------------------------------------------------------

def _integrals(k, u, wu, T, p, cf_check=False):
    """As ``heston._integrals`` with the Bates CF (one CF pass per node set, cached over strikes)."""
    phi1 = np.exp(_log_cf(u - 1j, T, p))
    phi2 = np.exp(_log_cf(u, T, p))
    wr = wu / u
    a = np.stack([wr * phi1.real, wr * phi2.real], axis=1)
    b = np.stack([wr * phi1.imag, wr * phi2.imag], axis=1)
    out = np.full((k.size, 2), np.nan)
    fin = np.flatnonzero(np.isfinite(k))
    step = max(1, _h._CHUNK // max(u.size, 1))
    for i0 in range(0, fin.size, step):
        idx = fin[i0:i0 + step]
        arg = np.outer(k[idx], u)
        out[idx] = np.sin(arg) @ a + np.cos(arg) @ b
    out /= np.pi
    if not cf_check:
        return out
    excess = np.maximum(np.array([np.max(np.abs(phi1)), np.max(np.abs(phi2))]) - 1.0, 0.0)
    return out, excess * (np.sum(wr) / np.pi), float(np.max(excess))


def _choose_umax(T, p5, tol):
    """``heston._choose_umax`` on the Heston envelope (|phi_J| <= 1), safe at xi = 0."""
    kappa, theta, xi, rho, v0 = p5
    log_tol = math.log(0.1 * tol)
    L = -log_tol
    u0 = math.sqrt(2.0 * L / _h._int_var(kappa, theta, v0, T))
    if xi > 0.0:
        u0 = max(u0, L / (math.sqrt(1.0 - rho * rho) * (v0 + kappa * theta * T) / xi))
    grid = u0 * 1.25 ** np.arange(-24, 48)
    lg = np.maximum(_h._log_cf_x(grid, T, *p5).real, _h._log_cf_x(grid - 1j, T, *p5).real) - np.log(grid)
    rate = -np.diff(lg) / np.diff(grid)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_tail = np.where(rate > 0, lg[:-1] - np.log(np.pi * np.where(rate > 0, rate, 1.0)), np.inf)
    ok = (lg[:-1] <= log_tol) & (log_tail <= log_tol)
    if not ok[-1]:
        return None, math.nan
    bad = np.flatnonzero(~ok)
    j = 0 if bad.size == 0 else int(bad[-1]) + 1
    return float(grid[j]), float(math.exp(log_tail[j]))


def _cf_rate(T, p, u_max) -> float:
    """Heston probe rate (``heston._cf_rate``) plus the analytic bound of the jump phase rate."""
    rate = _h._cf_rate(T, p[:5], u_max)
    lam, mu_j, delta = p[5:]
    if lam != 0.0:
        m = math.expm1(mu_j + 0.5 * delta * delta)
        # |e^w| <= 1 on the P2 line (real u) and <= 1 + m on the P1 line (u - i): max(1, 1 + m)
        rate += lam * T * (max(1.0, 1.0 + m) * (abs(mu_j) + delta * delta + delta * math.exp(-0.5))
                           + abs(m))
    return rate


def _adaptive(S, K, T, r, q, p, quad_tol, max_nodes):
    """``heston._adaptive`` with the Bates CF. Returns (I (nK, 2), u, w, info)."""
    k = np.log(S / K) + (r - q) * T
    info = {"quadrature": "adaptive_composite_gauss_legendre", "cf_modulus_excess": math.nan}
    nan_out = np.full((K.size, 2), np.nan)
    levels = _h._head_levels(T, p[:5])
    if levels > _h._MAX_HEAD_LEVELS:
        kmrx = p[0] - p[3] * p[2]
        info.update(u_max=math.nan, n_nodes=0, n_refinements=0, error_by_strike=np.full(K.size, np.inf),
                    failure=f"|kappa - rho*xi| * T = {-kmrx * T:.4g} is beyond the resolvable HP-18 range "
                            f"({_h._MAX_HEAD_DEFICIT:g})")
        return nan_out, None, None, info
    u_max, tail = _choose_umax(T, p[:5], quad_tol)
    if u_max is None:
        info.update(u_max=math.nan, n_nodes=0, n_refinements=0, error_by_strike=np.full(K.size, np.inf),
                    failure="characteristic function does not decay below tolerance on the u_max "
                            "search ladder")
        return nan_out, None, None, info
    fin = np.isfinite(k)
    kmax = float(np.max(np.abs(k[fin]))) if np.any(fin) else 0.0
    h_target = _h._PANEL_PHASE / max(kmax + _cf_rate(T, p, u_max), 1e-300)
    edges = _h._initial_edges(u_max, h_target, max_nodes, levels)
    u, w = _h._nodes(edges)
    I, cfb, cfx = _integrals(k, u, w, T, p, cf_check=True)
    scale_q, scale_r = S * math.exp(-q * T), K * math.exp(-r * T)
    est = np.full(K.size, np.inf)
    n_ref = 0
    while n_ref < _h._MAX_REFINE:
        fine = _h._split(edges)
        if _h._N_GL * (fine.size - 1) > max_nodes:
            break
        uf, wf = _h._nodes(fine)
        If, cfb_f, cfx_f = _integrals(k, uf, wf, T, p, cf_check=True)
        n_ref += 1
        dI = np.abs(If - I)
        cfb, cfx = np.maximum(cfb, cfb_f), max(cfx, cfx_f)
        est = (scale_q * (dI[:, 0] + cfb[0]) + scale_r * (dI[:, 1] + cfb[1]) + tail * (scale_q + scale_r))
        edges, u, w, I = fine, uf, wf, If
        if np.all(est[fin] <= quad_tol * (scale_q + scale_r[fin])):
            break
    info.update(u_max=u_max, n_nodes=int(u.size), n_refinements=n_ref, error_by_strike=est,
                tail_estimate=tail * (scale_q + scale_r), cf_modulus_excess=cfx, head_levels=levels)
    return I, u, w, info


def _value(S, K, T, r, q, p, right, nodes):
    """Price on a FIXED node set (Greek revaluations)."""
    k = np.log(S / K) + (r - q) * T
    I = _integrals(k, nodes[0], nodes[1], T, p)
    return _h._assemble(S, K, T, r, q, right, I=I)[0]


# ---------------------------------------------------------------------------
# Greeks
# ---------------------------------------------------------------------------

def _greeks(S, K, T, r, q, p, right, nodes, px, P1, Q1):
    dq = math.exp(-q * T)
    delta_g = dq * P1 if right == "call" else -dq * Q1
    base = dict(zip(_PNAMES, p))
    kappa, theta, xi, rho, v0, lam, mu_j, jd = p

    def rev(S_=S, T_=T, r_=r, **kw):
        pp = dict(base)
        pp.update(kw)
        return _value(S_, K, T_, r_, q, tuple(pp[n] for n in _PNAMES), right, nodes)

    hS = S * min(1e-4, 1e-2 * math.sqrt(_h._int_var(kappa, theta, v0, T)))
    s_up, s_dn, _ = central_bump(S, hS, lower=0.5 * S)
    hu, hd = s_up - S, S - s_dn
    gamma = 2.0 * ((rev(S_=s_up) - px) / hu - (px - rev(S_=s_dn)) / hd) / (hu + hd)

    sv = math.sqrt(v0)
    a, b, wdt = central_bump(sv, 1e-3 * sv, lower=0.5 * sv)
    vega = (rev(v0=a * a) - rev(v0=b * b)) / wdt
    a, b, wdt = central_bump(T, 1e-3 * T, lower=0.5 * T)       # h_T = 1e-3 T <= 0.01 T (MS-27)
    theta_g = -(rev(T_=a) - rev(T_=b)) / wdt
    a, b, wdt = central_bump(r, 1e-4)
    rho_g = (rev(r_=a) - rev(r_=b)) / wdt

    def d_param(name, x, h, lower=None, upper=None):
        up, dn, width = central_bump(x, h, lower=lower, upper=upper)
        return (rev(**{name: up}) - rev(**{name: dn})) / width

    extras = {
        "dv0": d_param("v0", v0, min(1e-4, 1e-2 * v0), 0.5 * v0),
        "dtheta": d_param("theta", theta, min(1e-4, 1e-2 * theta), 0.5 * theta),
        "dxi": d_param("xi", xi, max(min(1e-4, 1e-2 * xi), _STEP_FLOOR), 0.0),
        "drho": d_param("rho", rho, min(1e-4, 0.25 * (1.0 - abs(rho))),
                        -1.0 + 0.5 * (1.0 + rho), 1.0 - 0.5 * (1.0 - rho)),
        "dkappa": d_param("kappa", kappa, min(1e-4, 1e-2 * kappa), 0.5 * kappa),
        "dlam": d_param("lam", lam, max(min(1e-4, 1e-2 * lam), _STEP_FLOOR), 0.0),
        "dmu_j": d_param("mu_j", mu_j, 1e-4),
        "ddelta": d_param("delta", jd, max(min(1e-4, 1e-2 * jd), _STEP_FLOOR), 0.0),
    }
    return GreekVector(delta=delta_g, gamma=gamma, vega=vega, theta=theta_g, rho=rho_g, extras=extras,
                       vega_kind=_VEGA_KIND)


def _const_greeks(n, delta, theta, rho, fill=0.0):
    z = np.full(n, fill)
    return GreekVector(delta=delta, gamma=z.copy(), vega=z.copy(), theta=theta, rho=rho,
                       extras={k: z.copy() for k in _EXTRAS}, vega_kind=_VEGA_KIND)


def _nan_greeks(n):
    nan = np.full(n, np.nan)
    return _const_greeks(n, nan.copy(), nan.copy(), nan.copy(), fill=np.nan)


def _greeks_where_priced(S, K, T, r, q, p, right, nodes, px, P1, Q1):
    n = K.size
    gv = _nan_greeks(n)
    ok = np.flatnonzero(np.isfinite(px))
    if ok.size == 0 or nodes is None:
        return gv
    sub = _greeks(S, K[ok], T, r, q, p, right, nodes, px[ok], P1[ok], Q1[ok])
    for f in ("delta", "gamma", "vega", "theta", "rho"):
        getattr(gv, f)[ok] = getattr(sub, f)
    for name in _EXTRAS:
        gv.extras[name][ok] = sub.extras[name]
    return gv


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------

def _validate(fn, S, K, T, r, q, right, params, lam, mu_j, delta):
    """Common input checks. Returns (S, T, r, q, lam, mu_j, delta floats, HestonParams, K, K_shape)."""
    check_right(right)
    named = dict(S=S, T=T, r=r, q=q, lam=lam, mu_j=mu_j, delta=delta)
    for name, v in named.items():
        if isinstance(v, (bool, np.bool_)) or isinstance(v, str):
            raise ValueError(f"{name} must be a real number, got {v!r}")
        if np.ndim(v) != 0:
            raise ValueError(f"bates.{fn} is vectorized over K only: {name} must be a scalar "
                             f"(got shape {np.shape(v)})")
    vals = {k: float(as_float_array(v, k)) for k, v in named.items()}
    check_lognormal_inputs(S=vals["S"], T=vals["T"], r=vals["r"], q=vals["q"])
    check_finite_or_nan(lam=vals["lam"], mu_j=vals["mu_j"], delta=vals["delta"])
    if vals["lam"] < 0.0:
        raise ValueError(f"lam (jump intensity) must be >= 0, got {vals['lam']!r}")
    if vals["delta"] < 0.0:
        raise ValueError(f"delta (log jump std) must be >= 0, got {vals['delta']!r}")
    hp = _h._grid_params(params)
    K, K_shape = _strikes(K)
    check_lognormal_inputs(K=K)
    return vals, hp, K, K_shape


def _jump_scale(lam, mu_j, delta, T):
    """(m, error or None): m = e^{mu_j + delta^2/2} - 1; error when lam (1 + m) T is not finite."""
    with np.errstate(over="ignore"):
        try:
            m = math.expm1(mu_j + 0.5 * delta * delta)
        except OverflowError:
            m = math.inf
    if not math.isfinite(m) or not math.isfinite(lam * (1.0 + m) * T) or mu_j + 0.5 * delta * delta > 700.0:
        return m, (f"mean gross jump e^(mu_j + delta^2/2) = e^{mu_j + 0.5 * delta * delta:.6g} overflows "
                   "the jump compensator: price not computable")
    return m, None


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------

def price(S, K, T, r, q=0.0, right: str = "call", *, params, lam, mu_j, delta, greeks: bool = False,
          quad_tol: float = _h._QUAD_TOL, max_nodes: int = _h._MAX_NODES) -> PricingResult:
    """European option under Bates (1996) by CF integration. Vectorized over K only.

    ``params``: Q-labelled ``HestonParams`` (kappa, theta, xi, rho, v0); ``lam`` jump intensity per year
    (>= 0), ``mu_j`` mean and ``delta`` (>= 0) standard deviation of the log jump size. ``quad_tol`` is the
    target price error relative to S e^{-qT} + K e^{-rT} (in (0, 1e-4]); strikes above max(1e-7,
    quad_tol) of that scale are NaN. Returns ``PricingResult`` with measure ``"Q-model:bates"``,
    model_id ``"bates"``, R1 shapes. See the module docstring for equations, units and limitations.
    """
    vals, hp, K, K_shape = _validate("price", S, K, T, r, q, right, params, lam, mu_j, delta)
    S, T, r, q, lam, mu_j, delta = (vals[k] for k in ("S", "T", "r", "q", "lam", "mu_j", "delta"))
    if not 0.0 < quad_tol <= 1e-4:
        raise ValueError("quad_tol must be in (0, 1e-4]")
    max_nodes = _check_count("max_nodes", max_nodes, 8 * _h._N_GL)
    p = (hp.kappa, hp.theta, hp.xi, hp.rho, hp.v0, lam, mu_j, delta)
    feller, feller_ok = _h._feller(hp.kappa, hp.theta, hp.xi)
    kmrx = hp.kappa - hp.rho * hp.xi
    diag = {
        "model": "bates_cf", "measure": _MEASURE, "method": "gil_pelaez_p1p2",
        "feller_2kt_minus_xi2": feller, "feller_satisfied": feller_ok,
        "kappa_minus_rho_xi": kmrx, "kappa_minus_rho_xi_negative": bool(kmrx < 0.0),
        "lam": lam, "mu_j": mu_j, "delta": delta, "jump_mean_m": math.nan,
        "vega_kind": _VEGA_KIND, "sensitivity_units": dict(_UNITS), "warnings": [],
        "quad_tol": quad_tol, "quad_nan_threshold": _h._hard_tol(quad_tol),
        "quad_converged": None, "quad_error_estimate": math.nan, "u_max": math.nan, "n_nodes": 0,
        "n_refinements": 0, "nan_strikes": 0, "cf_modulus_excess": math.nan,
    }
    n = K.size
    dq, dr = math.exp(-q * T), math.exp(-r * T)
    gv = None
    label = dict(measure=_MEASURE, model_id="bates")

    def nan_result(msg):
        diag.update(error=msg, quadrature="nan_input")
        px_ = np.full(n, np.nan)
        return _r1(PricingResult(px_, _nan_greeks(n) if greeks else None, diagnostics=diag, **label),
                   K_shape)

    if any(math.isnan(x) for x in (S, T, r, q, lam, mu_j, delta)):
        return nan_result("NaN input")
    m, err = _jump_scale(lam, mu_j, delta, T)
    if err is not None:
        return nan_result(err)
    diag["jump_mean_m"] = m
    diag["lam_share_measure"] = lam * (1.0 + m)
    if kmrx < 0.0:
        diag["warnings"].append(
            f"kappa - rho*xi = {kmrx:.6g} < 0: P1 integrand peaks near u ~ exp(-|kappa - rho*xi| T) "
            "(ERRATA HP-18); resolved by deeper graded head panels, check quad_error_estimate")

    if T <= _h._T_EXPIRY:
        sign = 1.0 if right == "call" else -1.0
        px = np.maximum(sign * (S - K), 0.0)
        diag.update(quadrature="payoff_T0", note="T->0 intrinsic")
        if greeks:
            itm = np.where(sign * (S - K) > 0, 1.0, np.where(S == K, 0.5, 0.0))
            gv = _const_greeks(n, sign * itm, np.full(n, np.nan), np.zeros(n))
            diag["warnings"].append("theta is undefined at expiry: reported as NaN")
            at_k = S == K
            if np.any(at_k):
                gv.gamma = np.where(at_k, np.nan, gv.gamma)
                diag["warnings"].append("T = 0 at S = K: gamma is a Dirac mass at the payoff kink (NaN)")
    elif S == 0.0:
        px = np.zeros(n) if right == "call" else K * dr
        px = np.where(np.isnan(K), np.nan, px)
        diag["quadrature"] = "limit_S0"
        if greeks:
            if right == "call":
                gv = _const_greeks(n, np.zeros(n), np.zeros(n), np.zeros(n))
            else:
                gv = _const_greeks(n, np.full(n, -dq), r * K * dr, -T * K * dr)
    else:
        I, u, w, info = _adaptive(S, K, T, r, q, p, quad_tol, int(max_nodes))
        est = info["error_by_strike"]
        I, bad, scale = _h._screen(I, est, S, K, T, r, q, quad_tol)
        finite_k = np.isfinite(K)
        nodes = None if u is None else (u, w)
        px, P1, Q1 = _h._assemble(S, K, T, r, q, right, I=I)
        nan_strikes = int(np.count_nonzero(bad))
        conv = bool("failure" not in info and nan_strikes == 0
                    and np.all(est[finite_k] <= quad_tol * scale[finite_k]))
        est_f = est[finite_k]
        cfx = info["cf_modulus_excess"]
        diag.update(quadrature=info["quadrature"], u_max=info["u_max"], n_nodes=info["n_nodes"],
                    n_refinements=info["n_refinements"], quad_converged=conv, nan_strikes=nan_strikes,
                    quad_error_estimate=float(np.max(est_f)) if est_f.size else 0.0,
                    quad_error_estimate_by_strike=est, cf_modulus_excess=cfx)
        if "head_levels" in info:
            diag["head_levels"] = info["head_levels"]
        if "failure" in info:
            diag["warnings"].append(f"{info['failure']}: all prices NaN")
        elif not conv:
            diag["warnings"].append(
                f"quadrature did not reach quad_tol={quad_tol:g} within max_nodes={int(max_nodes)}: max "
                f"error estimate {diag['quad_error_estimate']:.3g}; {nan_strikes} strike(s) above the NaN "
                f"threshold returned as NaN")
        if cfx > _h._CF_EXCESS_WARN:
            diag["warnings"].append(f"characteristic function evaluation error detected: max |phi| - 1 = "
                                    f"{cfx:.3g}; its bound is included in quad_error_estimate")
        if greeks:
            gv = _greeks_where_priced(S, K, T, r, q, p, right, nodes, px, P1, Q1)
            diag["greeks_nodes"] = "same quadrature nodes as the base price"

    if greeks:
        gv = _h._mask_greeks(gv, np.isnan(px))
    res = PricingResult(px, gv, diagnostics=diag, **label)
    return _r1(res, K_shape, ("quad_error_estimate_by_strike",))


def price_mc(S, K, T, r, q=0.0, right: str = "call", *, params, lam, mu_j, delta, n_paths: int = 40_000,
             n_steps: int = 64, seed=DEFAULT_SEED) -> PricingResult:
    """Monte Carlo cross-check: full-truncation Euler Heston legs plus exact terminal jumps.

    v_{t+dt} = v_t + kappa (theta - v_t^+) dt + xi sqrt(v_t^+ dt) Z_v,
    x_{t+dt} = x_t + (r - q - v_t^+/2) dt + sqrt(v_t^+ dt) Z_s,   corr(Z_s, Z_v) = rho,
    x_T += N mu_j + delta sqrt(N) Z_J - lam m T,   N ~ Poisson(lam T)
    (the sum of N iid Normal(mu_j, delta^2) log jumps, sampled exactly; jumps are independent of the
    diffusion and enter x additively). Vectorized over K only. ``seed`` per R3 (``make_rng``; default
    ``DEFAULT_SEED``). NaN inputs give NaN price and stderr with ``diagnostics["error"]``; T <= 1e-12
    returns the payoff with SE 0. Measure ``"Q-model:bates"``, model_id ``"bates_mc"``.
    """
    vals, hp, K, K_shape = _validate("price_mc", S, K, T, r, q, right, params, lam, mu_j, delta)
    S, T, r, q, lam, mu_j, delta = (vals[k] for k in ("S", "T", "r", "q", "lam", "mu_j", "delta"))
    n_paths = _check_count("n_paths", n_paths, 2)
    n_steps = _check_count("n_steps", n_steps, 1)
    rng, seed_info = make_rng(seed)
    kappa, theta, xi, rho, v0 = hp.kappa, hp.theta, hp.xi, hp.rho, hp.v0
    feller, feller_ok = _h._feller(kappa, theta, xi)
    diag = {"model": "bates_mc", "measure": _MEASURE, "scheme": "full_truncation_euler+exact_terminal_jumps",
            "n_paths": n_paths, "n_steps": n_steps, "feller_2kt_minus_xi2": feller,
            "feller_satisfied": feller_ok, "warnings": [], **seed_info}
    label = dict(measure=_MEASURE, model_id="bates_mc")

    def nan_result(msg):
        nan = np.full(K.shape, np.nan)
        diag["error"] = msg
        return _r1(PricingResult(nan, stderr=nan.copy(), diagnostics=diag, **label), K_shape)

    if any(math.isnan(x) for x in (S, T, r, q, lam, mu_j, delta)):
        return nan_result("NaN input")
    m, err = _jump_scale(lam, mu_j, delta, T)
    if err is not None:
        return nan_result(err)
    sign = 1.0 if right == "call" else -1.0
    if T <= _h._T_EXPIRY:
        px = np.maximum(sign * (S - K), 0.0)
        diag.update(sampling="deterministic_limit", note="T->0 payoff (no simulation)")
        se = np.where(np.isnan(px), np.nan, 0.0)
        return _r1(PricingResult(px, stderr=se, diagnostics=diag, **label), K_shape)
    dt = T / n_steps
    sqdt = math.sqrt(dt)
    x = np.full(n_paths, math.log(S)) if S > 0 else np.full(n_paths, -np.inf)
    v = np.full(n_paths, v0)
    srho = math.sqrt(1.0 - rho * rho)
    for _ in range(n_steps):
        vp = np.maximum(v, 0.0)
        Zs = rng.standard_normal(n_paths)
        Zv = rho * Zs + srho * rng.standard_normal(n_paths)
        x = x + (r - q - 0.5 * vp) * dt + np.sqrt(vp) * sqdt * Zs
        v = v + kappa * (theta - vp) * dt + xi * np.sqrt(vp) * sqdt * Zv
    N = rng.poisson(lam * T, n_paths)
    x = x + N * mu_j + delta * np.sqrt(N) * rng.standard_normal(n_paths) - lam * m * T
    ST = np.exp(x)
    pay = math.exp(-r * T) * np.maximum(sign * (ST[:, None] - K[None, :]), 0.0)
    px = pay.mean(axis=0)
    se = pay.std(axis=0, ddof=1) / math.sqrt(n_paths)
    if not feller_ok:
        diag["warnings"].append(
            f"Feller condition violated (2 kappa theta = {2.0 * kappa * theta:.6g} < xi^2 = {xi * xi:.6g}): "
            "full-truncation Euler is biased here; use more steps or the CF price as the reference")
    diag["mean_jumps_per_path"] = float(np.mean(N))
    return _r1(PricingResult(px, stderr=se, diagnostics=diag, **label), K_shape)
