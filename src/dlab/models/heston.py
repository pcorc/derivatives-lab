"""Heston (1993) stochastic volatility — Model 6.

Semi-closed-form pricer via the characteristic function, in the "little
Heston trap"-free formulation (Albrecher et al. / Schoutens): the branch with
e^{-d tau} decaying, numerically stable for long maturities.

    d  = sqrt((rho*xi*i*u - kappa)^2 + xi^2 (i*u + u^2))
    g2 = (kappa - rho*xi*i*u - d) / (kappa - rho*xi*i*u + d)
    C  = i*u*(r-q)*tau + (kappa*theta/xi^2) * ((kappa - rho*xi*i*u - d)*tau
             - 2*ln((1 - g2 e^{-d tau}) / (1 - g2)))
    D  = ((kappa - rho*xi*i*u - d)/xi^2) * (1 - e^{-d tau})/(1 - g2 e^{-d tau})
    cf(u) = exp(i*u*ln S + C + D*v0)

    P2 = 1/2 + (1/pi) Int_0^inf Re[e^{-i u ln K} cf(u) / (i u)] du
    P1 = 1/2 + (1/pi) Int_0^inf Re[e^{-i u ln K} cf(u - i) / (i u cf(-i))] du,
         cf(-i) = forward = S e^{(r-q)tau}
    Call = S e^{-q tau} P1 - K e^{-r tau} P2;   put by parity.

Parameters are RISK-NEUTRAL (kappa*, theta*): the vol risk premium lambda is
already absorbed (Heston Eq. 27); options cannot identify it separately.

Implementation notes carried from the paper review (§1.5b) and bug catalog:
- Fixed Gauss-Legendre nodes on (0, U]; the CF is evaluated ONCE per node and
  CACHED across the whole strike vector (footnote-3 caching — the integrand
  factorizes as e^{-i u ln K} * cf(u)).
- Greeks (opt-in): delta = e^{-q tau} P1 analytically; gamma by CRN spot bump;
  "vega" reported as dV/d(sqrt v0) (spot-vol bump), with the four-coordinate
  vol-surface decomposition {dv0, dtheta, dxi, drho, dkappa} in extras —
  flat vega is a lossy summary of Heston's surface risk.
- MC cross-check: full-truncation Euler; the ASSET leg uses the SIMULATED
  v_t (bug catalog #9 — the critical reference bug used constant v0), and
  variance positivity is handled by scheme, not np.abs (bug #10).
"""
from __future__ import annotations

import numpy as np

from ..core.result import GreekVector, PricingResult

_U_MAX = 200.0
_N_NODES = 160


def _cf_lnS(u: np.ndarray, tau, S, r, q, kappa, theta, xi, rho, v0):
    """Trap-free Heston characteristic function of ln S_T. u may be complex."""
    iu = 1j * u
    beta = kappa - rho * xi * iu
    d = np.sqrt(beta**2 + xi**2 * (iu + u**2))
    g2 = (beta - d) / (beta + d)
    edt = np.exp(-d * tau)
    C = iu * (r - q) * tau + (kappa * theta / xi**2) * (
        (beta - d) * tau - 2.0 * np.log((1.0 - g2 * edt) / (1.0 - g2))
    )
    D = ((beta - d) / xi**2) * (1.0 - edt) / (1.0 - g2 * edt)
    return np.exp(iu * np.log(S) + C + D * v0)


def _p1_p2(S, K, tau, r, q, kappa, theta, xi, rho, v0, u_max=_U_MAX, n_nodes=_N_NODES):
    """Both risk-neutral probabilities for a strike VECTOR, one CF pass."""
    x, w = np.polynomial.legendre.leggauss(n_nodes)
    u = 0.5 * u_max * (x + 1.0)          # map [-1,1] -> (0, u_max)
    wu = 0.5 * u_max * w
    cf_u = _cf_lnS(u, tau, S, r, q, kappa, theta, xi, rho, v0)            # cache
    cf_um_i = _cf_lnS(u - 1j, tau, S, r, q, kappa, theta, xi, rho, v0)    # cache
    fwd = S * np.exp((r - q) * tau)      # = cf(-i)
    lnK = np.log(np.atleast_1d(K))[:, None]                              # (nK,1)
    kern = np.exp(-1j * u[None, :] * lnK)                                # (nK,nu)
    integ2 = np.real(kern * (cf_u / (1j * u))[None, :])
    integ1 = np.real(kern * (cf_um_i / (1j * u * fwd))[None, :])
    P2 = 0.5 + (integ2 @ wu) / np.pi
    P1 = 0.5 + (integ1 @ wu) / np.pi
    return P1, P2


def price(
    S,
    K,
    T,
    r,
    q=0.0,
    right: str = "call",
    kappa: float = 2.0,
    theta: float = 0.04,
    xi: float = 0.4,
    rho: float = -0.7,
    v0: float = 0.04,
    greeks: bool = False,
    u_max: float = _U_MAX,
    n_nodes: int = _N_NODES,
) -> PricingResult:
    """European option under Heston via CF integration. Vectorized over K."""
    if right not in ("call", "put"):
        raise ValueError("right must be 'call' or 'put'")
    if min(kappa, theta, xi, v0) <= 0 or not (-1.0 < rho < 1.0):
        raise ValueError("require kappa, theta, xi, v0 > 0 and -1 < rho < 1")
    K = np.atleast_1d(np.asarray(K, dtype=float))
    S, T, r, q = (float(x) for x in (S, T, r, q))
    if T <= 1e-12:
        sign = 1.0 if right == "call" else -1.0
        px = np.maximum(sign * (S - K), 0.0)
        res = PricingResult(px, diagnostics={"model": "heston_cf", "note": "T->0 intrinsic"})
        return _maybe_scalar(res, K)

    P1, P2 = _p1_p2(S, K, T, r, q, kappa, theta, xi, rho, v0, u_max, n_nodes)
    df_r, df_q = np.exp(-r * T), np.exp(-q * T)
    call = S * df_q * P1 - K * df_r * P2
    px = call if right == "call" else call - S * df_q + K * df_r  # parity

    feller = 2.0 * kappa * theta - xi**2
    diag = {"model": "heston_cf", "n_nodes": n_nodes, "u_max": u_max,
            "feller_2kt_minus_xi2": feller,
            "feller_satisfied": bool(feller >= 0.0)}

    gv = None
    if greeks:
        delta = df_q * P1 if right == "call" else df_q * (P1 - 1.0)
        hS = 1e-4 * S

        def rev(**kw):
            args = dict(S=S, K=K, T=T, r=r, q=q, right=right, kappa=kappa,
                        theta=theta, xi=xi, rho=rho, v0=v0,
                        u_max=u_max, n_nodes=n_nodes)
            args.update(kw)
            return np.asarray(price(**args).price)

        gamma = (rev(S=S + hS) - 2 * px + rev(S=S - hS)) / hS**2
        # vega := dV / d(sqrt v0): bump spot vol
        sv = np.sqrt(v0)
        hv = max(1e-4, 1e-3 * sv)
        vega = (rev(v0=(sv + hv) ** 2) - rev(v0=max(sv - hv, 1e-6) ** 2)) / (2 * hv)
        hT_ = max(1e-4, 1e-3 * T)
        theta_g = -(rev(T=T + hT_) - rev(T=max(T - hT_, 1e-8))) / (2 * hT_)
        hr = 1e-4
        rho_g = (rev(r=r + hr) - rev(r=r - hr)) / (2 * hr)
        # four-coordinate vol-surface decomposition (paper review §1.5b)
        hp = 1e-4
        extras = {
            "dv0": (rev(v0=v0 + hp) - rev(v0=max(v0 - hp, 1e-8))) / (2 * hp),
            "dtheta": (rev(theta=theta + hp) - rev(theta=max(theta - hp, 1e-8))) / (2 * hp),
            "dxi": (rev(xi=xi + hp) - rev(xi=max(xi - hp, 1e-8))) / (2 * hp),
            "drho": (rev(rho=min(rho + hp, 0.999)) - rev(rho=max(rho - hp, -0.999))) / (2 * hp),
            "dkappa": (rev(kappa=kappa + hp) - rev(kappa=max(kappa - hp, 1e-8))) / (2 * hp),
        }
        gv = GreekVector(delta=delta, gamma=gamma, vega=vega, theta=theta_g,
                         rho=rho_g, extras=extras)

    res = PricingResult(px, gv, diagnostics=diag)
    return _maybe_scalar(res, K)


def price_mc(
    S,
    K,
    T,
    r,
    q=0.0,
    right: str = "call",
    kappa: float = 2.0,
    theta: float = 0.04,
    xi: float = 0.4,
    rho: float = -0.7,
    v0: float = 0.04,
    n_paths: int = 40_000,
    n_steps: int = 64,
    seed=None,
) -> PricingResult:
    """Full-truncation Euler Monte Carlo (independent cross-check for the CF).

    v_{t+dt} = v_t + kappa (theta - v_t^+) dt + xi sqrt(v_t^+ dt) Z_v
    x_{t+dt} = x_t + (r - q - v_t^+/2) dt + sqrt(v_t^+ dt) Z_s
    with corr(Z_s, Z_v) = rho. The asset leg uses the SIMULATED v_t^+.
    """
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    K = np.atleast_1d(np.asarray(K, dtype=float))
    S, T, r, q = (float(x) for x in (S, T, r, q))
    dt = T / n_steps
    sqdt = np.sqrt(dt)
    x = np.full(n_paths, np.log(S))
    v = np.full(n_paths, v0)
    neg_frac = 0.0
    for _ in range(n_steps):
        vp = np.maximum(v, 0.0)
        neg_frac += float(np.mean(v < 0.0))
        Zs = rng.standard_normal(n_paths)
        Zp = rng.standard_normal(n_paths)
        Zv = rho * Zs + np.sqrt(1.0 - rho**2) * Zp
        x = x + (r - q - 0.5 * vp) * dt + np.sqrt(vp) * sqdt * Zs
        v = v + kappa * (theta - vp) * dt + xi * np.sqrt(vp) * sqdt * Zv
    ST = np.exp(x)
    sign = 1.0 if right == "call" else -1.0
    pay = np.exp(-r * T) * np.maximum(sign * (ST[:, None] - K[None, :]), 0.0)
    px = pay.mean(axis=0)
    se = pay.std(axis=0, ddof=1) / np.sqrt(n_paths)
    res = PricingResult(
        px, stderr=se,
        diagnostics={"model": "heston_mc", "scheme": "full_truncation_euler",
                     "n_paths": n_paths, "n_steps": n_steps,
                     "mean_negative_variance_fraction": neg_frac / n_steps},
    )
    return _maybe_scalar(res, K)


def _maybe_scalar(res: PricingResult, K: np.ndarray) -> PricingResult:
    if K.size == 1:
        res.price = float(np.asarray(res.price).ravel()[0])
        if res.stderr is not None:
            res.stderr = float(np.asarray(res.stderr).ravel()[0])
        if res.greeks is not None:
            for f in ("delta", "gamma", "vega", "theta", "rho"):
                v = getattr(res.greeks, f)
                if v is not None:
                    setattr(res.greeks, f, float(np.asarray(v).ravel()[0]))
            res.greeks.extras = {k: float(np.asarray(v).ravel()[0]) for k, v in res.greeks.extras.items()}
    return res
