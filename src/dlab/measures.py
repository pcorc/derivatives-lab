"""P vs. Q, made computable — the quantitative bridges of
docs/p-vs-q-measures.md.

The organizing identity (doc §3.1, Radon-Nikodym):

    q(state) = p(state) * fear(state)

so "evaluating P versus Q" is: recover q from option prices, supply p from a
real-world model, and take the ratio. Three bridges, in increasing
aggregation:

1. POINTWISE — `q_density_from_calls` (Breeden-Litzenberger, doc §7.1:
   q(K) = e^{rT} d2C/dK2), `p_density_lognormal` (your P-side view: GARCH
   vol + a drift you must own), `fear_ratio` (q/p, the empirical
   Radon-Nikodym derivative, plus the SDF e^{-rT} q/p).
2. INTEGRATED — `model_free_implied_variance` (log-contract / VIX-style
   E^Q[variance] from a strip, doc §4.3's assumption-free Q leg) and
   `variance_risk_premium` (that minus a P-forecast).
3. PARAMETRIC — `heston_p_to_q` / `heston_q_to_p` (Heston Eq. 27:
   kappa* = kappa + lambda, theta* = kappa*theta/(kappa + lambda) — the
   wedge written in the model's own coordinates, doc §4.4).

Provenance discipline (doc §9.4.4): every returned dict labels which measure
each number lives under. A column of vols where some are implied (Q) and
some are forecast (P) is a bug factory.

Identification caveat (doc §7.1): prices hand you q — never p and fear
separately. The p you pass in here is an ASSUMPTION (or a time-series
estimate); the fear ratio inherits all of its error. That is not a flaw of
the code; it is the theorem.
"""
from __future__ import annotations

import numpy as np

from ._util.compat import trapezoid

__all__ = [
    "q_density_from_calls",
    "p_density_lognormal",
    "fear_ratio",
    "model_free_implied_variance",
    "variance_risk_premium",
    "heston_p_to_q",
    "heston_q_to_p",
]


# ---------------------------------------------------------------------------
# 1. pointwise: densities and the fear ratio
# ---------------------------------------------------------------------------

def q_density_from_calls(K, call_prices, T, r, S=np.nan, q=0.0):
    """Breeden-Litzenberger: the risk-neutral density of S_T off a call strip.

        q(K) = e^{rT} * d2C/dK2                       (doc §7.1)

    Parameters: K ascending strike grid (>= 3 points), call_prices same
    shape, T, r; S and dividend yield q are optional and only used for the
    forward-mean diagnostic.

    Returns dict:
        strikes   — interior strikes where the density is defined (K[1:-1])
        density   — q(K) at those strikes (measure: Q)
        mass      — trapezoid integral of the density (should be ~1 if the
                    strip spans the distribution)
        mean      — trapezoid E^Q[S_T] over the grid (should be ~forward)
        forward   — S e^{(r-q)T} if S given, else nan
        min_density — most negative density value; materially negative
                    entries = butterfly arbitrage in the inputs (cross-check
                    with dlab.diagnostics.rational_bounds_report)
    """
    K = np.asarray(K, dtype=float).ravel()
    C = np.asarray(call_prices, dtype=float).ravel()
    if K.size != C.size or K.size < 3:
        raise ValueError("need >= 3 aligned strikes and call prices")
    if np.any(np.diff(K) <= 0):
        raise ValueError("strikes must be strictly ascending")
    if T <= 0:
        raise ValueError("T must be positive")

    h = np.diff(K)
    if np.allclose(h, h[0], rtol=1e-9, atol=0.0):
        # uniform grid: classic second central difference
        d2 = (C[2:] - 2.0 * C[1:-1] + C[:-2]) / h[0] ** 2
    else:
        # non-uniform: exact 3-point second-derivative weights
        hl, hr = h[:-1], h[1:]
        d2 = 2.0 * (hl * C[2:] - (hl + hr) * C[1:-1] + hr * C[:-2]) / (
            hl * hr * (hl + hr)
        )
    dens = np.exp(r * T) * d2
    Ki = K[1:-1]
    mass = float(trapezoid(dens, Ki))
    mean = float(trapezoid(Ki * dens, Ki))
    fwd = float(S * np.exp((r - q) * T)) if np.isfinite(S) else np.nan
    return {
        "strikes": Ki,
        "density": dens,
        "measure": "Q",
        "mass": mass,
        "mean": mean,
        "forward": fwd,
        "min_density": float(dens.min()),
    }


def p_density_lognormal(x, S, T, mu, sigma):
    """A real-world (P-measure) lognormal density for S_T under GBM.

        ln S_T ~ N( ln S + (mu - sigma^2/2) T,  sigma^2 T )

    `mu` is the arithmetic drift of the PRICE (total expected return minus
    dividend yield): E^P[S_T] = S e^{mu T}. `sigma` is your P-side vol — in
    this project, typically the GARCH-repo forecast, not an implied vol.
    Passing mu = r - q_div reproduces the Q-density of the same diffusion,
    which is exactly the doc's point: for a given diffusion the measures
    differ ONLY in drift (Girsanov, doc §3.2).

    Returns the density evaluated at x (measure: P — or Q if you fed it the
    risk-neutral drift; you own the label).
    """
    x = np.asarray(x, dtype=float)
    if T <= 0 or sigma <= 0 or S <= 0:
        raise ValueError("need T > 0, sigma > 0, S > 0")
    s = sigma * np.sqrt(T)
    m = np.log(S) + (mu - 0.5 * sigma**2) * T
    out = np.zeros_like(x, dtype=float)
    pos = x > 0
    z = (np.log(x[pos]) - m) / s
    out[pos] = np.exp(-0.5 * z**2) / (x[pos] * s * np.sqrt(2.0 * np.pi))
    return out


def fear_ratio(x, q_density, p_density, T=None, r=None):
    """The pointwise measure change: fear(x) = q(x) / p(x)  (doc §3.1).

    This is the empirical Radon-Nikodym derivative dQ/dP projected onto S_T.
    Where it exceeds 1, the market prices those states as MORE likely than
    your P-model says they are — it is paying up for them (crash states,
    classically). E^P[dQ/dP] = 1 by construction; the trapezoid check of
    that identity over your grid is returned so truncation/misalignment is
    visible rather than silent.

    If T and r are given, also returns the (projected) stochastic discount
    factor  sdf(x) = e^{-rT} q(x)/p(x)  — state prices per unit P-probability.

    Identification warning (doc §7.1): the split of q into p x fear is not
    unique; this function computes the fear implied BY YOUR p. Change the
    drift you fed `p_density_lognormal` and the fear curve shifts. That
    sensitivity is the joint-unidentifiability theorem showing up in code.
    """
    x = np.asarray(x, dtype=float).ravel()
    qd = np.asarray(q_density, dtype=float).ravel()
    pd = np.asarray(p_density, dtype=float).ravel()
    if not (x.size == qd.size == pd.size):
        raise ValueError("x, q_density, p_density must be aligned")
    tiny = max(pd.max(), 0.0) * 1e-12
    rn = np.where(pd > tiny, qd / np.where(pd > tiny, pd, 1.0), np.nan)
    ep_check = float(trapezoid(np.where(np.isnan(rn), 0.0, rn) * pd, x))
    out = {
        "radon_nikodym": rn,
        "measure": "dQ/dP (dimensionless reweighting)",
        "ep_expectation_check": ep_check,   # ~1 if grid spans both densities
        "note": "fear > 1: market over-weights the state vs your P-model",
    }
    if T is not None and r is not None:
        out["sdf"] = np.exp(-r * T) * rn
    return out


# ---------------------------------------------------------------------------
# 2. integrated: model-free implied variance and the VRP
# ---------------------------------------------------------------------------

def model_free_implied_variance(K, call_prices, S, T, r, q=0.0,
                                put_prices=None):
    """E^Q[annualized variance] from an option strip — the log-contract /
    VIX-style construction (doc §4.3's assumption-free Q leg):

        sigma_MF^2 = (2/T) SUM_i  DK_i/K_i^2 * e^{rT} * Q(K_i)
                     - (1/T) (F/K0 - 1)^2

    with Q(K) the OUT-OF-THE-MONEY option at K (puts below K0, calls above,
    the average at K0), K0 the largest strike <= forward, and DK_i central
    strike spacing. Puts are synthesized via European parity if not given.

    Exact for continuous paths (for Black-Scholes dynamics it returns
    sigma^2); a finite strip biases it LOW — the coverage diagnostics say
    how much of the wings you are missing.

    Returns dict with implied_variance (annualized, measure: Q),
    implied_vol, K0, forward, coverage_lo = K_min/F, coverage_hi = K_max/F,
    n_strikes.
    """
    K = np.asarray(K, dtype=float).ravel()
    C = np.asarray(call_prices, dtype=float).ravel()
    if K.size != C.size or K.size < 5:
        raise ValueError("need >= 5 aligned strikes and call prices")
    if np.any(np.diff(K) <= 0):
        raise ValueError("strikes must be strictly ascending")
    if T <= 0:
        raise ValueError("T must be positive")
    df_r, df_q = np.exp(-r * T), np.exp(-q * T)
    F = S * df_q / df_r
    if put_prices is None:
        P = C - S * df_q + K * df_r          # European parity
    else:
        P = np.asarray(put_prices, dtype=float).ravel()
        if P.size != K.size:
            raise ValueError("put_prices must align with strikes")

    below = K <= F
    K0 = float(K[below][-1]) if np.any(below) else float(K[0])
    otm = np.where(K < K0, P, np.where(K > K0, C, 0.5 * (C + P)))

    dK = np.empty_like(K)
    dK[1:-1] = 0.5 * (K[2:] - K[:-2])
    dK[0] = K[1] - K[0]
    dK[-1] = K[-1] - K[-2]

    total = float(np.sum(dK / K**2 * otm)) * np.exp(r * T)
    var = (2.0 / T) * total - (1.0 / T) * (F / K0 - 1.0) ** 2
    return {
        "implied_variance": var,
        "implied_vol": float(np.sqrt(max(var, 0.0))),
        "measure": "Q",
        "forward": F,
        "K0": K0,
        "coverage_lo": float(K[0] / F),
        "coverage_hi": float(K[-1] / F),
        "n_strikes": int(K.size),
        "note": "finite strip biases variance low; check coverage",
    }


def variance_risk_premium(implied_variance, forecast_variance):
    """VRP = E^Q[var] - E^P[var]  (doc §4.1, §4.3):

        [ model-free implied variance ]  -  [ P-forecast of realized variance ]

    Feed the first argument from `model_free_implied_variance` (Q leg,
    nearly assumption-free) and the second from the GARCH repo (P leg —
    where ALL the model assumptions now live, clearly labeled). Positive
    premium: options are pricing more variance than your forecast expects —
    short-vol collects it on average and pays for it in the left tail.

    Both inputs annualized variances. Returns the premium in variance units
    and in vol points (100 x (sqrt Q - sqrt P)), with provenance labels.
    Caveat baked in from doc §4.2/§7.4: the number is premium + your model
    misspecification + noise, fused; and the tail component is conditioned
    on the disasters not yet in sample.
    """
    iv = float(implied_variance)
    fv = float(forecast_variance)
    if iv < 0 or fv < 0:
        raise ValueError("variances must be non-negative")
    return {
        "vrp_variance": iv - fv,
        "vrp_vol_points": 100.0 * (np.sqrt(iv) - np.sqrt(fv)),
        "implied_vol_Q": float(np.sqrt(iv)),
        "forecast_vol_P": float(np.sqrt(fv)),
        "provenance": {"implied_variance": "Q (option strip)",
                       "forecast_variance": "P (time-series forecast)"},
        "note": ("gap = premium + model misspecification + noise (doc §4.2); "
                 "tail component unidentified in quiet samples (peso, §7.3)"),
    }


# ---------------------------------------------------------------------------
# 3. parametric: Heston Eq. 27 — the wedge in the model's own coordinates
# ---------------------------------------------------------------------------

def heston_p_to_q(kappa, theta, lam, xi=None):
    """P-measure CIR variance parameters -> risk-neutral (starred) ones.

        kappa* = kappa + lambda        theta* = kappa * theta / (kappa + lambda)

    (Heston 1993 Eq. 27.) With lambda < 0 — the equity case — kappa* < kappa
    and theta* > theta: under Q, volatility reverts MORE SLOWLY toward a
    HIGHER long-run level than it really does. That raised ceiling and
    slowed decay literally IS the fear, written in the parameters (doc §4.4).
    Note kappa* theta* = kappa theta: the measure change preserves the
    product (the CIR drift's constant term), a useful invariant check.

    Returns ``two_kappa_theta_Q`` = 2 kappa* theta*, which is only the LEFT side
    of the Feller condition 2 kappa* theta* >= xi^2 (this key was previously,
    and wrongly, named ``feller_Q``). Pass the vol-of-vol ``xi`` to also get
    ``feller_Q_margin`` = 2 kappa* theta* - xi^2 and ``feller_Q_satisfied``.
    Because xi is unchanged by Girsanov and kappa* theta* = kappa theta, the
    margin is the same under P and Q.
    """
    kappa, theta, lam = float(kappa), float(theta), float(lam)
    ks = kappa + lam
    if ks <= 0:
        raise ValueError("require kappa + lambda > 0 (Q-side mean reversion)")
    out = {"kappa_star": ks, "theta_star": kappa * theta / ks,
           "measure": "Q", "lam": lam}
    out["two_kappa_theta_Q"] = 2.0 * out["kappa_star"] * out["theta_star"]
    if xi is not None:
        xi = float(xi)
        if xi < 0:
            raise ValueError("xi (vol-of-vol) must be >= 0")
        lhs, rhs = out["two_kappa_theta_Q"], xi * xi
        margin = lhs - rhs
        out["feller_Q_margin"] = margin
        # inclusive boundary up to float rounding, the same rule as dlab.models.heston._feller
        # (2*2*0.04 - 0.4**2 = -2.8e-17 in float64 must count as satisfied)
        out["feller_Q_satisfied"] = bool(margin >= -1e-12 * max(lhs, rhs))
    return out


def heston_q_to_p(kappa_star, theta_star, lam):
    """Risk-neutral (calibrated) CIR parameters -> P-measure ones, GIVEN lam.

        kappa = kappa* - lambda        theta = kappa* theta* / (kappa* - lambda)

    lambda cannot come from option prices: options identify only the starred
    pair; time series identifies only the unstarred pair; lambda is the
    wedge and neither side alone can see it (doc §4.4). Supply it from a
    P-side estimate (e.g., GARCH-repo dynamics vs the calibrated surface),
    and label the result accordingly.
    """
    kappa_star, theta_star, lam = float(kappa_star), float(theta_star), float(lam)
    kp = kappa_star - lam
    if kp <= 0:
        raise ValueError("require kappa* - lambda > 0 (P-side mean reversion)")
    return {"kappa": kp, "theta": kappa_star * theta_star / kp,
            "measure": "P", "lam": lam}
