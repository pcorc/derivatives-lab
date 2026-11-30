"""Independent golden oracle for the Track A identification lab (Phase 8 contract §1.4, sub-gate G0-ident;
unblocks B6 ``attribution.panel`` / ``identification`` / ``synthetic``).

Purpose
    Every golden of contract §7.2 (ID-G3, ID-G4, ID-G5, ID-G7, ID-G8) comes from this module (or from in-test
    scipy), never from ``dlab.attribution`` or ``dlab.greeks``. It is a plain numpy / scipy port of the reader
    script ``p8_design/greeks_labs/track_a.py`` (and of the ``greeks`` function of ``g_bsm.py`` it imports),
    with a scalar loop form of every world generator, explicit-loop multiple-testing procedures, an own
    least-squares / Newey-West HAC reference and the analytic Bonferroni power. Validated by
    ``tests/infra/test_p8_oracle_ident.py``.

Model and equations (trading clock: 1 session = 1/A year, A = 252 sessions; 78 five-minute steps a session)
    Greeks       generalized BSM with cost of carry b = r - q (cp = +1 call, -1 put), tau in years:
                 d1 = [ln(S/K) + (b + sigma^2/2) tau] / (sigma sqrt tau), d2 = d1 - sigma sqrt tau;
                 V, Delta, Gamma, vega (per 1.00 sigma), theta = dV/dt per year, vanna, volga, charm, veta,
                 speed, zomma, color, ultima (raw calculus, the Haug forms of g_bsm.py).
    Shadow       Gamma_sh = Gamma + 2 (s/S) Vanna + (s/S)^2 Volga (spec §3.6; ERRATA GV-05: exact as the
                 second derivative along sigma(S) only for the linear rule dsigma = s dS / S0).
    BS world     (R1, ID-G3) n contracts, S0/K ~ U(lo, hi), tau ~ uniform choice of {10, 30, 90}/A, one GBM
                 step of length h: S1 = S0 exp((mu - sigma^2/2) h + sigma sqrt(h) z); dV = V(S1, tau - h) - V0;
                 R1 = OLS (no intercept) of dV on [Delta dS, 1/2 Gamma dS^2, Theta h] (the vega column is
                 absent: dsigma = 0 makes it rank-deficient, ERRATA GV-12); optional higher-order columns
                 [speed dS^3/6, charm dS h, 1/2 color dS^2 h] (their coefficients are not 1: documented only).
    Linear world (R2 / R6, ID-G4) dsigma = s dS/S0 (+ eta); per bucket (K/S0, tau) the delta-hedged P&L,
                 after removing the known vega and theta terms, is regressed through the origin on
                 x = 1/2 dS^2: Gamma_hat = sum(x (dV - Delta dS - vega dsigma - Theta dt)) / sum(x^2). This is
                 spec §3.7's y - vega dsigma - Theta dt at r = 0; with carry the spec form (financed
                 y = dV - Delta dS - r (V0 - Delta S0) dt) counts the financing twice, since BSM Theta already
                 carries r V - b S Delta (ERRATA GP-03; review R4-IG-01).
                 Gamma_hat -> Gamma_sh as the moves shrink; Corr_B(Gamma_hat, Gamma_BS) < Corr_B(Gamma_hat,
                 Gamma_sh) is the R6 statement (correlation / relative bands, never z-bands: the higher-order
                 remainder bias dominates the SE).
    MC world     (ID-G5) ret = sigma0 sqrt(h) N(0, 1), dsigma = s ret + eta, eta ~ N(0, (0.005 sqrt(h A))^2)
                 (0.5 vol points per session); n draws per bucket from one Generator in bucket order.
    Testing      z_B(m, alpha) = Phi^-1(1 - alpha/(2m)); Bonferroni power at delta = beta/SE:
                 Phi(delta - z_B) + Phi(-delta - z_B); FWER of m0 independent null two-sided tests at z_B:
                 1 - (1 - alpha/m)^m0 (normal law) or with the t(df) tail; Bonferroni (p <= alpha/m), Holm
                 step-down (p_(i) <= alpha/(m - i + 1) until the first failure), Benjamini-Hochberg step-up
                 (largest i with p_(i) <= q i / m); adjusted p: min(1, m p), Holm cumulative max of
                 (m - i + 1) p_(i), BH reverse cumulative min of m p_(i) / i, capped at 1.
    Planted      (ID-G8) per replication, per bucket x ~ N(0, 1) (n_obs), e ~ N(0, 1) (n_obs), y = beta x + e
                 with beta = delta / sqrt(n_obs) on the first n_planted buckets and 0 elsewhere; OLS through the
                 origin with classical SE (df n_obs - 1); reject when |t| > z_B(n_buckets, alpha).
    OLS / HAC    beta by ``numpy.linalg.lstsq``; classical cov s^2 (X'X)^-1, s^2 = RSS/(n - k); Newey-West
                 cov (X'X)^-1 S (X'X)^-1 with S = Gamma_0 + sum_{l=1..L} (1 - l/(L + 1)) (Gamma_l + Gamma_l'),
                 Gamma_l = sum_t (x_t u_t)(x_{t-l} u_{t-l})' (Bartlett, lag-sum form; optional n/(n - k)).

Stream layout (replays the reader bit for bit)
    BS world: ``rng = default_rng(seed)`` per horizon, then ``rng.uniform(lo, hi, n)``, ``rng.choice(taus, n)``,
    ``rng.standard_normal(n)``. MC linear world: one ``default_rng(seed)`` for all horizons (in the order given),
    per bucket (moneyness-major, then tau) ``standard_normal(n)`` for the return then ``standard_normal(n)`` for
    eta. Planted: one ``default_rng(seed)``; per replication ``standard_normal((B, n))`` for x then for e.
    The library worlds (``attribution.synthetic``) use their own R3 streams, so builders compare with these
    values inside the contract's bands, never same-seed.

Goldens
    ``GOLDENS`` maps ID-G3, ID-G4, ID-G5, ID-G7, ID-G8 to a ``Golden`` holding the inputs (``setup``),
    full-precision values computed with this module on numpy 2.5.5 / scipy 1.18.1, the provenance label
    (contract Appendix A), ERRATA ids and the contract section. Stored by recomputation:
    ``tests/infra/test_p8_oracle_ident.py`` replays every value on both venvs (rtol 1e-11 on betas,
    correlations and Gamma values; atol 1e-12 on differences such as max|beta - 1|) and checks the contract's
    printed digits at their own precision (documentation).

Sources: Phase 8 interface contract §0.3 ID1-ID8, §1.4, §7 (ID-G3 ... ID-G8), Appendix A, Appendix B
    (``greeks_labs/track_a.py``, ``g_bsm.py``); SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §3.6, §3.7 R1-R6, §6 A5-A6,
    §9.1; catalog GV.C08, GV.C10, GV.C11; ERRATA GV-05, GV-12, GV-14, GV-30.

Limitations
    The BS world is one exact GBM step per pair (no intraday path, no overnight gap, no bid-ask noise): it
    documents the R1 bands, it is not the library's multi-step world. The linear world uses r = q = 0 for every
    golden; r, q are accepted (b = r - q, the financed y of contract §7.1) but no golden depends on them. The
    contract's "t(n - k) value ~ 0.0308" (ID-G8) is ``fwer_t(9, 15, .05, df=499)`` = 0.03095 here (the
    reader's t-stat uses df n_obs - 1); both lie inside the MC band. Scalar loop forms are O(n) Python loops
    (≈ 10 µs per observation): test oracles, not estimators.
"""
from __future__ import annotations

import math
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import t as student_t

__all__ = [
    "SESSIONS_PER_YEAR", "STEPS_PER_SESSION", "HORIZONS", "TAUS_SESSIONS", "LINEAR_MONEYNESS", "LINEAR_MOVES",
    "P20", "MULTIPLE_TESTING",
    "bs_greeks", "bs_greeks_scalar", "shadow_gamma",
    "bs_world_draws", "bs_world_pairs", "bs_world_pairs_loop", "r1_design", "r1_bs_world",
    "linear_world", "linear_world_loop", "linear_world_mc",
    "ols_lstsq", "hac_meat", "ols_hac", "corr",
    "z_B", "bonferroni_power", "fwer_normal", "fwer_t",
    "bonferroni", "holm", "bh", "adjust",
    "planted_exposure_sample", "planted_size_power",
    "Golden", "GOLDENS", "APPENDIX_A_ROWS", "G4_CELL",
]

#: trading clock of the synthetic worlds (contract ID3; core.daycount.SESSIONS_PER_YEAR, not imported)
SESSIONS_PER_YEAR = 252.0
#: five-minute steps per 6.5-hour session
STEPS_PER_SESSION = 78
#: horizon name -> length in years on the trading clock (reader's H)
HORIZONS = MappingProxyType({
    "5min": 1.0 / (SESSIONS_PER_YEAR * STEPS_PER_SESSION),
    "1h": 12.0 / (SESSIONS_PER_YEAR * STEPS_PER_SESSION),
    "1d": 1.0 / SESSIONS_PER_YEAR,
})
TAUS_SESSIONS = (10.0, 30.0, 90.0)
LINEAR_MONEYNESS = (0.90, 0.95, 1.00, 1.05, 1.10)
#: relative spot moves of the deterministic linear world: +-{.25, .5, 1, 1.5, 2} %
LINEAR_MOVES = (-0.0025, -0.005, -0.01, -0.015, -0.02, 0.0025, 0.005, 0.01, 0.015, 0.02)
#: the 20 p-value example of ID-G7 (Benjamini-Hochberg 1995 style)
P20 = (0.0001, 0.0008, 0.0039, 0.0041, 0.0042, 0.006, 0.0074, 0.0205, 0.0212, 0.0216, 0.0222, 0.0251,
       0.0269, 0.0345, 0.0459, 0.3240, 0.4262, 0.5719, 0.6528, 0.7590)
MULTIPLE_TESTING = ("bonferroni", "holm", "bh")

_SQ2 = math.sqrt(2.0)
_SQ2PI = math.sqrt(2.0 * math.pi)


def _ro(d: Mapping[Any, Any]) -> Mapping[Any, Any]:
    """Read-only copy, nested mappings included; arrays become read-only copies."""
    out = {}
    for k, v in d.items():
        if isinstance(v, Mapping):
            v = _ro(v)
        elif isinstance(v, np.ndarray):
            v = v.copy()
            v.setflags(write=False)
        out[k] = v
    return MappingProxyType(out)


# --------------------------------------------------------------------------------------------- #
# A. Greeks (own generalized BSM; vector and scalar forms)
# --------------------------------------------------------------------------------------------- #
_GREEK_KEYS = ("V", "delta", "gamma", "vega", "theta", "vanna", "volga", "charm", "veta", "speed", "zomma",
               "color", "ultima", "d1", "d2")


def bs_greeks(S, K, tau, r, b, sigma, cp: int = 1) -> dict[str, np.ndarray]:
    """Generalized BSM value and raw Greeks to third order (port of g_bsm.greeks), broadcast over inputs.

    Needs S, K, tau, sigma > 0 (no degenerate branches: an oracle for the regular domain). theta = dV/dt per
    year; vega, vanna, volga per 1.00 sigma; b the cost of carry (b = r - q)."""
    if cp not in (1, -1):
        raise ValueError("cp must be +1 or -1")
    S, K, tau, r, b, sig = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (S, K, tau, r, b, sigma)))
    st = sig * np.sqrt(tau)
    d1 = (np.log(S / K) + (b + 0.5 * sig ** 2) * tau) / st
    d2 = d1 - st
    eb = np.exp((b - r) * tau)
    df = np.exp(-r * tau)
    p = np.exp(-0.5 * d1 * d1) / _SQ2PI
    V = cp * (S * eb * ndtr(cp * d1) - K * df * ndtr(cp * d2))
    delta = eb * ndtr(d1) if cp == 1 else eb * (ndtr(d1) - 1.0)
    gamma = eb * p / (S * st)
    vega = S * eb * p * np.sqrt(tau)
    if cp == 1:
        theta = -S * eb * p * sig / (2 * np.sqrt(tau)) - (b - r) * S * eb * ndtr(d1) - r * K * df * ndtr(d2)
        charm = -eb * (p * (b / st - d2 / (2 * tau)) + (b - r) * ndtr(d1))
    else:
        theta = -S * eb * p * sig / (2 * np.sqrt(tau)) + (b - r) * S * eb * ndtr(-d1) + r * K * df * ndtr(-d2)
        charm = -eb * (p * (b / st - d2 / (2 * tau)) - (b - r) * ndtr(-d1))
    vanna = -eb * p * d2 / sig
    volga = vega * d1 * d2 / sig
    veta = vega * ((r - b) + b * d1 / st - (1 + d1 * d2) / (2 * tau))
    speed = -gamma / S * (1 + d1 / st)
    zomma = gamma * (d1 * d2 - 1) / sig
    color = gamma * ((r - b) + b * d1 / st + (1 - d1 * d2) / (2 * tau))
    ultima = vega / sig ** 2 * (d1 ** 2 * d2 ** 2 - d1 ** 2 - d2 ** 2 - d1 * d2)
    return dict(V=V, delta=delta, gamma=gamma, vega=vega, theta=theta, vanna=vanna, volga=volga, charm=charm,
                veta=veta, speed=speed, zomma=zomma, color=color, ultima=ultima, d1=d1, d2=d2)


def _ncdf(x: float) -> float:
    return 0.5 * math.erfc(-x / _SQ2)


def bs_greeks_scalar(S: float, K: float, tau: float, r: float, b: float, sigma: float,
                     cp: int = 1) -> dict[str, float]:
    """Scalar loop-form twin of ``bs_greeks`` (math module only: erfc for N, exp for n). Same keys."""
    if cp not in (1, -1):
        raise ValueError("cp must be +1 or -1")
    st = sigma * math.sqrt(tau)
    d1 = (math.log(S / K) + (b + 0.5 * sigma * sigma) * tau) / st
    d2 = d1 - st
    eb = math.exp((b - r) * tau)
    df = math.exp(-r * tau)
    p = math.exp(-0.5 * d1 * d1) / _SQ2PI
    N1, N2 = _ncdf(cp * d1), _ncdf(cp * d2)
    V = cp * (S * eb * N1 - K * df * N2)
    delta = cp * eb * N1
    gamma = eb * p / (S * st)
    vega = S * eb * p * math.sqrt(tau)
    theta = -S * eb * p * sigma / (2.0 * math.sqrt(tau)) - cp * (b - r) * S * eb * N1 - cp * r * K * df * N2
    charm = -eb * (p * (b / st - d2 / (2.0 * tau)) + cp * (b - r) * N1)
    vanna = -eb * p * d2 / sigma
    volga = vega * d1 * d2 / sigma
    veta = vega * ((r - b) + b * d1 / st - (1.0 + d1 * d2) / (2.0 * tau))
    speed = -gamma / S * (1.0 + d1 / st)
    zomma = gamma * (d1 * d2 - 1.0) / sigma
    color = gamma * ((r - b) + b * d1 / st + (1.0 - d1 * d2) / (2.0 * tau))
    ultima = vega / (sigma * sigma) * (d1 * d1 * d2 * d2 - d1 * d1 - d2 * d2 - d1 * d2)
    return dict(V=V, delta=delta, gamma=gamma, vega=vega, theta=theta, vanna=vanna, volga=volga, charm=charm,
                veta=veta, speed=speed, zomma=zomma, color=color, ultima=ultima, d1=d1, d2=d2)


def shadow_gamma(gamma, vanna, volga, s, S):
    """Gamma_sh = Gamma + 2 (s/S) Vanna + (s/S)^2 Volga (spec §3.6; ERRATA GV-05)."""
    k = np.asarray(s, dtype=float) / np.asarray(S, dtype=float)
    return np.asarray(gamma) + 2.0 * k * np.asarray(vanna) + k * k * np.asarray(volga)


# --------------------------------------------------------------------------------------------- #
# B. R1 noiseless BS world (ID-G3)
# --------------------------------------------------------------------------------------------- #
def _horizon(h) -> float:
    if isinstance(h, str):
        if h not in HORIZONS:
            raise ValueError(f"horizon must be one of {tuple(HORIZONS)} or a positive year fraction")
        return float(HORIZONS[h])
    h = float(h)
    if not (h > 0.0 and math.isfinite(h)):
        raise ValueError("horizon must be positive and finite")
    return h


def bs_world_draws(n: int, *, seed=12345, moneyness_range: Sequence[float] = (0.9, 1.1),
                   taus_sessions: Sequence[float] = TAUS_SESSIONS) -> dict[str, np.ndarray]:
    """The reader's three draws in order: u = S0/K ~ U(lo, hi), tau (years) by ``choice``, z ~ N(0, 1)."""
    if int(n) < 1:
        raise ValueError("n must be >= 1")
    rng = np.random.default_rng(seed)
    lo, hi = (float(x) for x in moneyness_range)
    u = rng.uniform(lo, hi, int(n))
    tau = rng.choice(np.asarray(taus_sessions, dtype=float) / SESSIONS_PER_YEAR, int(n))
    z = rng.standard_normal(int(n))
    return {"u": u, "tau": tau, "z": z}


def bs_world_pairs(*, sigma: float = 0.2, horizon="1d", n: int = 20000, seed=12345, S0: float = 100.0,
                   mu: float = 0.0, r: float = 0.0, q: float = 0.0,
                   moneyness_range: Sequence[float] = (0.9, 1.1),
                   taus_sessions: Sequence[float] = TAUS_SESSIONS) -> dict[str, Any]:
    """Pairs of the constant-sigma BS world over one horizon (vector form).

    Returns K, tau, h, S1, dS, dV, y (= dV - Delta dS - r (V0 - Delta S0) h) and the t0 Greeks (delta,
    gamma, vega, theta, speed, charm, color, V0). iv is sigma exactly (dsigma = 0)."""
    h = _horizon(horizon)
    dr = bs_world_draws(n, seed=seed, moneyness_range=moneyness_range, taus_sessions=taus_sessions)
    K = S0 / dr["u"]
    tau = dr["tau"]
    if np.any(tau - h <= 0.0):
        raise ValueError("horizon must be shorter than every tau")
    S1 = S0 * np.exp((mu - 0.5 * sigma ** 2) * h + sigma * np.sqrt(h) * dr["z"])
    b = r - q
    g0 = bs_greeks(S0, K, tau, r, b, sigma)
    V1 = bs_greeks(S1, K, tau - h, r, b, sigma)["V"]
    dS = S1 - S0
    dV = V1 - g0["V"]
    y = dV - g0["delta"] * dS - r * (g0["V"] - g0["delta"] * S0) * h
    out = {"K": K, "tau": tau, "h": h, "S0": float(S0), "S1": S1, "dS": dS, "dV": dV, "y": y, "V0": g0["V"]}
    for k in ("delta", "gamma", "vega", "theta", "speed", "charm", "color"):
        out[k] = g0[k]
    return out


def bs_world_pairs_loop(*, sigma: float = 0.2, horizon="1d", n: int = 20000, seed=12345, S0: float = 100.0,
                        mu: float = 0.0, r: float = 0.0, q: float = 0.0,
                        moneyness_range: Sequence[float] = (0.9, 1.1),
                        taus_sessions: Sequence[float] = TAUS_SESSIONS) -> dict[str, Any]:
    """Loop form of ``bs_world_pairs``: same draws, one scalar ``bs_greeks_scalar`` pair per observation."""
    h = _horizon(horizon)
    dr = bs_world_draws(n, seed=seed, moneyness_range=moneyness_range, taus_sessions=taus_sessions)
    keys = ("K", "tau", "S1", "dS", "dV", "y", "V0", "delta", "gamma", "vega", "theta", "speed", "charm",
            "color")
    out = {k: np.empty(int(n)) for k in keys}
    b = r - q
    for i in range(int(n)):
        K = S0 / float(dr["u"][i])
        tau = float(dr["tau"][i])
        if tau - h <= 0.0:
            raise ValueError("horizon must be shorter than every tau")
        S1 = S0 * math.exp((mu - 0.5 * sigma * sigma) * h + sigma * math.sqrt(h) * float(dr["z"][i]))
        g0 = bs_greeks_scalar(S0, K, tau, r, b, sigma)
        V1 = bs_greeks_scalar(S1, K, tau - h, r, b, sigma)["V"]
        dS = S1 - S0
        dV = V1 - g0["V"]
        row = {"K": K, "tau": tau, "S1": S1, "dS": dS, "dV": dV,
               "y": dV - g0["delta"] * dS - r * (g0["V"] - g0["delta"] * S0) * h, "V0": g0["V"]}
        for k in ("delta", "gamma", "vega", "theta", "speed", "charm", "color"):
            row[k] = g0[k]
        for k in keys:
            out[k][i] = row[k]
    out["h"] = h
    out["S0"] = float(S0)
    return out


def r1_design(pairs: Mapping[str, Any], *, include_higher_order: bool = False) -> np.ndarray:
    """R1 columns without the vega column (GV-12): [Delta dS, 1/2 Gamma dS^2, Theta h] (+ speed dS^3/6,
    charm dS h, 1/2 color dS^2 h)."""
    dS, h = pairs["dS"], pairs["h"]
    cols = [pairs["delta"] * dS, 0.5 * pairs["gamma"] * dS ** 2, pairs["theta"] * h]
    if include_higher_order:
        cols += [pairs["speed"] * dS ** 3 / 6.0, pairs["charm"] * dS * h, 0.5 * pairs["color"] * dS ** 2 * h]
    return np.column_stack(cols)


def r1_bs_world(*, sigma: float = 0.2, horizon="1d", n: int = 20000, seed=12345,
                include_higher_order: bool = False, **world) -> dict[str, Any]:
    """R1 in the noiseless BS world: lstsq betas of dV on ``r1_design`` and max|beta_{1..3} - 1|."""
    pairs = bs_world_pairs(sigma=sigma, horizon=horizon, n=n, seed=seed, **world)
    X = r1_design(pairs, include_higher_order=include_higher_order)
    beta = ols_lstsq(pairs["dV"], X)["params"]
    return {"beta": beta, "max_abs_dev": float(np.max(np.abs(beta[:3] - 1.0))),
            "columns": ("delta", "gamma", "theta") + (("speed", "charm", "color") if include_higher_order
                                                      else ())}


# --------------------------------------------------------------------------------------------- #
# C. Linear spot-vol world (ID-G4 deterministic, ID-G5 MC)
# --------------------------------------------------------------------------------------------- #
def _bucket_estimate(g0: Mapping[str, Any], dS, dsig, V1, S0: float, r: float, dt: float) -> dict[str, Any]:
    """R2 bucket slope on 1/2 dS^2. ``y`` is the contract's financed hedged P&L (returned for reference); the
    residual is the unfinanced dV - Delta dS - vega dsigma - Theta dt, because BSM Theta already carries the
    carry r V - b S Delta (ERRATA GP-03) and subtracting it from the financed y counts the financing twice
    (review R4-IG-01, ERRATA GV-35; identical to the spec form at r = 0)."""
    y = V1 - g0["V"] - g0["delta"] * dS - r * (g0["V"] - g0["delta"] * S0) * dt
    resid = V1 - g0["V"] - g0["delta"] * dS - g0["vega"] * dsig - g0["theta"] * dt
    x = 0.5 * dS ** 2
    gh = float(np.sum(resid * x) / np.sum(x * x))
    e = resid - gh * x
    se = float(np.sqrt(np.sum(e * e) / (dS.size - 1) / np.sum(x * x)))
    return {"gamma_hat": gh, "se": se, "y": y}


def linear_world(*, s: float = -0.8, sigma0: float = 0.18, S0: float = 100.0,
                 moves: Sequence[float] = LINEAR_MOVES, moneyness: Sequence[float] = LINEAR_MONEYNESS,
                 taus_sessions: Sequence[float] = TAUS_SESSIONS, dt: float = 1.0 / SESSIONS_PER_YEAR,
                 r: float = 0.0, q: float = 0.0) -> dict[str, Any]:
    """Deterministic linear spot-vol world (eta = 0), vector form over the moves of each bucket.

    Buckets are moneyness-major (K/S0), then tau (sessions). Returns gamma_bs, gamma_sh, gamma_hat (B,),
    se, keys ((K/S0, tau_sessions), ...), corr_bs = Corr_B(gamma_hat, gamma_bs), corr_sh."""
    x = np.asarray(moves, dtype=float)
    dS = S0 * x
    dsig = s * dS / S0
    b = r - q
    keys, gb, gs, gh, se = [], [], [], [], []
    for m in moneyness:
        for ns in taus_sessions:
            tau = float(ns) / SESSIONS_PER_YEAR
            K = S0 * float(m)
            g0 = {k: float(v) for k, v in bs_greeks(S0, K, tau, r, b, sigma0).items()}
            V1 = bs_greeks(S0 + dS, K, tau - dt, r, b, sigma0 + dsig)["V"]
            est = _bucket_estimate(g0, dS, dsig, V1, S0, r, dt)
            keys.append((float(m), float(ns)))
            gb.append(g0["gamma"])
            gs.append(float(shadow_gamma(g0["gamma"], g0["vanna"], g0["volga"], s, S0)))
            gh.append(est["gamma_hat"])
            se.append(est["se"])
    gb, gs, gh, se = (np.array(v) for v in (gb, gs, gh, se))
    return {"keys": tuple(keys), "gamma_bs": gb, "gamma_sh": gs, "gamma_hat": gh, "se": se,
            "corr_bs": corr(gh, gb), "corr_sh": corr(gh, gs)}


def linear_world_loop(*, s: float = -0.8, sigma0: float = 0.18, S0: float = 100.0,
                      moves: Sequence[float] = LINEAR_MOVES, moneyness: Sequence[float] = LINEAR_MONEYNESS,
                      taus_sessions: Sequence[float] = TAUS_SESSIONS, dt: float = 1.0 / SESSIONS_PER_YEAR,
                      r: float = 0.0, q: float = 0.0) -> dict[str, Any]:
    """Loop form of ``linear_world``: scalar Greeks, explicit sums over the moves of each bucket."""
    b = r - q
    keys, gb, gs, gh = [], [], [], []
    for m in moneyness:
        for ns in taus_sessions:
            tau = float(ns) / SESSIONS_PER_YEAR
            K = S0 * float(m)
            g0 = bs_greeks_scalar(S0, K, tau, r, b, sigma0)
            num = den = 0.0
            for x in moves:
                dS = S0 * float(x)
                dsig = s * dS / S0
                V1 = bs_greeks_scalar(S0 + dS, K, tau - dt, r, b, sigma0 + dsig)["V"]
                y = V1 - g0["V"] - g0["delta"] * dS - r * (g0["V"] - g0["delta"] * S0) * dt
                res = y - g0["vega"] * dsig - g0["theta"] * dt
                xx = 0.5 * dS * dS
                num += res * xx
                den += xx * xx
            k = s / S0
            keys.append((float(m), float(ns)))
            gb.append(g0["gamma"])
            gs.append(g0["gamma"] + 2.0 * k * g0["vanna"] + k * k * g0["volga"])
            gh.append(num / den)
    gb, gs, gh = (np.array(v) for v in (gb, gs, gh))
    return {"keys": tuple(keys), "gamma_bs": gb, "gamma_sh": gs, "gamma_hat": gh,
            "corr_bs": corr(gh, gb), "corr_sh": corr(gh, gs)}


def linear_world_mc(*, s: float = -0.8, sigma0: float = 0.18, S0: float = 100.0, eta_vp: float = 0.5,
                    n: int = 4000, seed=7, horizons: Sequence[str] = ("1h", "1d"),
                    moneyness: Sequence[float] = LINEAR_MONEYNESS,
                    taus_sessions: Sequence[float] = TAUS_SESSIONS) -> dict[str, Any]:
    """MC linear world (ID-G5): per horizon, per bucket n draws; eta sd = eta_vp vol points per session
    scaled by sqrt(h A). One Generator for all horizons, in the order given (the reader's stream)."""
    if int(n) < 2:
        raise ValueError("n must be >= 2")
    rng = np.random.default_rng(seed)
    eta_sd_session = eta_vp / 100.0
    out = {}
    for hname in horizons:
        h = _horizon(hname)
        keys, gb, gs, gh, se = [], [], [], [], []
        for m in moneyness:
            for ns in taus_sessions:
                tau = float(ns) / SESSIONS_PER_YEAR
                K = S0 * float(m)
                g0 = {k: float(v) for k, v in bs_greeks(S0, K, tau, 0.0, 0.0, sigma0).items()}
                ret = sigma0 * np.sqrt(h) * rng.standard_normal(int(n))
                dS = S0 * ret
                dsig = s * ret + eta_sd_session * np.sqrt(h * SESSIONS_PER_YEAR) * rng.standard_normal(int(n))
                V1 = bs_greeks(S0 + dS, K, tau - h, 0.0, 0.0, sigma0 + dsig)["V"]
                est = _bucket_estimate(g0, dS, dsig, V1, S0, 0.0, h)
                keys.append((float(m), float(ns)))
                gb.append(g0["gamma"])
                gs.append(float(shadow_gamma(g0["gamma"], g0["vanna"], g0["volga"], s, S0)))
                gh.append(est["gamma_hat"])
                se.append(est["se"])
        gb, gs, gh, se = (np.array(v) for v in (gb, gs, gh, se))
        out[hname] = {"keys": tuple(keys), "gamma_bs": gb, "gamma_sh": gs, "gamma_hat": gh, "se": se,
                      "corr_bs": corr(gh, gb), "corr_sh": corr(gh, gs),
                      "max_abs_z_sh": float(np.max(np.abs((gh - gs) / se))),
                      "max_abs_z_bs": float(np.max(np.abs((gh - gb) / se)))}
    return out


def corr(a, b) -> float:
    """Pearson correlation by explicit centred sums."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape or a.ndim != 1 or a.size < 2:
        raise ValueError("corr needs two 1-D arrays of the same length >= 2")
    da, db = a - a.mean(), b - b.mean()
    return float(np.sum(da * db) / math.sqrt(float(np.sum(da * da)) * float(np.sum(db * db))))


# --------------------------------------------------------------------------------------------- #
# D. OLS / HAC references
# --------------------------------------------------------------------------------------------- #
def ols_lstsq(y, X) -> dict[str, Any]:
    """beta by ``numpy.linalg.lstsq``; residuals; classical cov s^2 (X'X)^-1 with s^2 = RSS/(n - k)."""
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    if y.ndim != 1 or X.shape[0] != y.size:
        raise ValueError("y must be 1-D with one row of X per observation")
    n, k = X.shape
    if n <= k:
        raise ValueError("need more observations than columns")
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    u = y - X @ beta
    s2 = float(u @ u) / (n - k)
    XtXi = np.linalg.inv(X.T @ X)
    cov = s2 * XtXi
    return {"params": beta, "resid": u, "s2": s2, "cov": cov, "bse": np.sqrt(np.diag(cov)), "df_resid": n - k,
            "XtXi": XtXi}


def hac_meat(X, u, lags: int) -> np.ndarray:
    """Newey-West meat S = Gamma_0 + sum_{l=1..L} (1 - l/(L+1)) (Gamma_l + Gamma_l'), lag-sum form (not / n)."""
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    u = np.asarray(u, dtype=float)
    L = int(lags)
    if L < 0:
        raise ValueError("lags must be >= 0")
    Z = X * u[:, None]
    S = Z.T @ Z
    for lag in range(1, min(L, Z.shape[0] - 1) + 1):
        G = Z[lag:].T @ Z[:-lag]
        S = S + (1.0 - lag / (L + 1.0)) * (G + G.T)
    return S


def ols_hac(y, X, lags: int, *, small_sample: bool = False) -> dict[str, Any]:
    """OLS with the Newey-West sandwich cov (Bartlett, ``lags``); optional n/(n - k) factor."""
    o = ols_lstsq(y, X)
    Xm = np.asarray(X, dtype=float)
    if Xm.ndim == 1:
        Xm = Xm[:, None]
    n, k = Xm.shape
    cov = o["XtXi"] @ hac_meat(Xm, o["resid"], lags) @ o["XtXi"]
    if small_sample:
        cov = cov * (n / (n - k))
    return {**o, "cov": cov, "bse": np.sqrt(np.diag(cov)), "lags": int(lags)}


# --------------------------------------------------------------------------------------------- #
# E. multiple testing and power
# --------------------------------------------------------------------------------------------- #
def _alpha(alpha: float) -> float:
    a = float(alpha)
    if not (0.0 < a < 1.0):
        raise ValueError("alpha must lie in (0, 1)")
    return a


def z_B(m: int, alpha: float = 0.05) -> float:
    """Two-sided Bonferroni z: Phi^-1(1 - alpha/(2m))."""
    if int(m) < 1:
        raise ValueError("m must be >= 1")
    return float(-ndtri(_alpha(alpha) / (2.0 * int(m))))


def bonferroni_power(delta, m: int, alpha: float = 0.05):
    """Phi(delta - z_B) + Phi(-delta - z_B) (two-sided Bonferroni power at delta = beta/SE); R1 shapes."""
    zb = z_B(m, alpha)
    d = np.asarray(delta, dtype=float)
    p = ndtr(d - zb) + ndtr(-d - zb)
    return float(p) if np.ndim(delta) == 0 else p


def fwer_normal(m_null: int, m: int, alpha: float = 0.05) -> float:
    """FWER of m_null independent two-sided normal tests at z_B(m, alpha): 1 - (1 - alpha/m)^m_null."""
    return float(1.0 - (1.0 - _alpha(alpha) / int(m)) ** int(m_null))


def fwer_t(m_null: int, m: int, alpha: float = 0.05, df: float = 499.0) -> float:
    """As ``fwer_normal`` with t(df)-distributed statistics compared with the normal z_B(m, alpha)."""
    size = 2.0 * float(student_t.sf(z_B(m, alpha), df))
    return float(1.0 - (1.0 - size) ** int(m_null))


def _pvec(p) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    if p.ndim != 1 or p.size < 1 or not np.all(np.isfinite(p)) or np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("p must be a non-empty 1-D array of p-values in [0, 1]")
    return p


def bonferroni(p, alpha: float = 0.05) -> dict[str, Any]:
    """Reject p_i <= alpha/m; adjusted min(1, m p_i). Explicit loop."""
    p = _pvec(p)
    a = _alpha(alpha)
    m = p.size
    adj = np.empty(m)
    rej = np.zeros(m, dtype=bool)
    for i in range(m):
        adj[i] = min(1.0, m * p[i])
        rej[i] = p[i] <= a / m
    return {"method": "bonferroni", "m": m, "alpha": a, "adjusted": adj, "reject": rej,
            "n_reject": int(rej.sum()), "z_B": z_B(m, a)}


def holm(p, alpha: float = 0.05) -> dict[str, Any]:
    """Holm step-down: walk the sorted p; reject while p_(i) <= alpha/(m - i + 1). Adjusted p by a running max
    of (m - i + 1) p_(i), capped at 1. Explicit loop."""
    p = _pvec(p)
    a = _alpha(alpha)
    m = p.size
    order = sorted(range(m), key=lambda j: (p[j], j))
    adj = np.empty(m)
    rej = np.zeros(m, dtype=bool)
    running = 0.0
    still = True
    for rank, j in enumerate(order):                     # rank 0 .. m-1 -> i = rank + 1
        running = max(running, min(1.0, (m - rank) * p[j]))
        adj[j] = running
        if still and p[j] <= a / (m - rank):
            rej[j] = True
        else:
            still = False
    return {"method": "holm", "m": m, "alpha": a, "adjusted": adj, "reject": rej, "n_reject": int(rej.sum()),
            "z_B": z_B(m, a)}


def bh(p, alpha: float = 0.05) -> dict[str, Any]:
    """Benjamini-Hochberg step-up at level q = alpha: k = max{i : p_(i) <= q i/m}; reject the k smallest.
    Adjusted p: running min from the top of m p_(i)/i, capped at 1. Explicit loop."""
    p = _pvec(p)
    a = _alpha(alpha)
    m = p.size
    order = sorted(range(m), key=lambda j: (p[j], j))
    kmax = 0
    for rank, j in enumerate(order):
        if p[j] <= a * (rank + 1) / m:
            kmax = rank + 1
    rej = np.zeros(m, dtype=bool)
    for rank in range(kmax):
        rej[order[rank]] = True
    adj = np.empty(m)
    running = 1.0
    for rank in range(m - 1, -1, -1):
        j = order[rank]
        running = min(running, m * p[j] / (rank + 1))
        adj[j] = running
    return {"method": "bh", "m": m, "alpha": a, "adjusted": adj, "reject": rej, "n_reject": int(rej.sum()),
            "z_B": z_B(m, a)}


def adjust(p, method: str = "bonferroni", alpha: float = 0.05) -> dict[str, Any]:
    """Dispatch to ``bonferroni`` / ``holm`` / ``bh``."""
    if method not in MULTIPLE_TESTING:
        raise ValueError(f"method must be one of {MULTIPLE_TESTING}")
    return {"bonferroni": bonferroni, "holm": holm, "bh": bh}[method](p, alpha)


# --------------------------------------------------------------------------------------------- #
# F. planted exposures (ID-G8)
# --------------------------------------------------------------------------------------------- #
def planted_exposure_sample(loadings, n_per_bucket: int, noise_sd: float, rng) -> dict[str, np.ndarray]:
    """y_{B,t} = sum_k c_{kB} x_{k,B,t} + noise_sd e_{B,t}; loadings (B, k); x (B, n, k) then e (B, n), both
    standard normal from ``rng`` (an int seed or a Generator), in that order."""
    c = np.asarray(loadings, dtype=float)
    if c.ndim == 1:
        c = c[:, None]
    if c.ndim != 2 or not np.all(np.isfinite(c)):
        raise ValueError("loadings must be a finite (B, k) array")
    if int(n_per_bucket) < 2 or not (float(noise_sd) >= 0.0):
        raise ValueError("n_per_bucket must be >= 2 and noise_sd >= 0")
    g = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
    B, k = c.shape
    x = g.standard_normal((B, int(n_per_bucket), k))
    e = g.standard_normal((B, int(n_per_bucket)))
    y = np.einsum("bnk,bk->bn", x, c) + float(noise_sd) * e
    return {"x": x, "y": y, "e": e, "loadings": c}


def planted_size_power(*, reps: int = 2000, n_buckets: int = 15, n_obs: int = 500, n_planted: int = 6,
                       delta: float = 4.0, alpha: float = 0.05, seed=2026) -> dict[str, Any]:
    """The reader's planted-exposure MC: per replication x then e of shape (B, n_obs), beta = delta/sqrt(n_obs)
    on the first n_planted buckets; OLS through the origin, classical SE (df n_obs - 1); reject |t| > z_B(B).

    Returns fwer (any rejection among the null buckets), fwer_se, power per bucket, power_planted (mean over
    the planted buckets), power_se, and the references fwer_ref (normal law), fwer_se_ref (binomial SE at
    fwer_ref), fwer_ref_t (t(n_obs - 1) law) and power_ref (normal law)."""
    if not (0 <= int(n_planted) < int(n_buckets)):
        raise ValueError("need 0 <= n_planted < n_buckets")
    rng = np.random.default_rng(seed)
    nb, nobs = int(n_buckets), int(n_obs)
    zb = z_B(nb, alpha)
    btrue = np.where(np.arange(nb) < int(n_planted), float(delta) / math.sqrt(nobs), 0.0)
    fw = 0
    cnt = np.zeros(nb)
    for _ in range(int(reps)):
        x = rng.standard_normal((nb, nobs))
        e = rng.standard_normal((nb, nobs))
        y = btrue[:, None] * x + e
        bh_ = (x * y).sum(1) / (x * x).sum(1)
        res = y - bh_[:, None] * x
        se_ = np.sqrt((res ** 2).sum(1) / (nobs - 1) / (x * x).sum(1))
        rej = np.abs(bh_ / se_) > zb
        fw += bool(rej[int(n_planted):].any())
        cnt += rej
    fwer = fw / int(reps)
    pw = cnt / int(reps)
    pp = float(pw[:int(n_planted)].mean()) if int(n_planted) else float("nan")
    m0 = nb - int(n_planted)
    ref = fwer_normal(m0, nb, alpha)
    return {"fwer": float(fwer), "fwer_se": math.sqrt(fwer * (1.0 - fwer) / int(reps)),
            "fwer_se_ref": math.sqrt(ref * (1.0 - ref) / int(reps)), "power": pw,
            "power_planted": pp, "power_se": math.sqrt(pp * (1.0 - pp) / (int(reps) * max(int(n_planted), 1))),
            "fwer_ref": ref, "fwer_ref_t": fwer_t(m0, nb, alpha, df=nobs - 1),
            "power_ref": bonferroni_power(float(delta), nb, alpha), "z_B": zb, "reps": int(reps)}


# --------------------------------------------------------------------------------------------- #
# G. goldens
# --------------------------------------------------------------------------------------------- #
class Golden:
    """One Appendix A / §7.2 row of this domain: ``setup`` (inputs), ``values`` (full-precision results computed
    once with this module), the provenance ``label``, ``errata`` ids, the contract section ``where`` and a
    ``note``."""

    __slots__ = ("id", "setup", "values", "label", "errata", "where", "note")

    def __init__(self, id: str, setup: Mapping[str, Any], values: Mapping[Any, Any], label: str,
                 errata: Sequence[str] = (), where: str = "", note: str = ""):
        self.id = id
        self.setup = _ro(setup)
        self.values = _ro(values)
        self.label = label
        self.errata = tuple(errata)
        self.where = where
        self.note = note

    def __repr__(self) -> str:
        return f"Golden({self.id!r}, label={self.label!r}, errata={self.errata!r})"


#: contract Appendix A rows of this domain -> the GOLDENS ids that carry them
APPENDIX_A_ROWS = _ro({"ID-G3": ("ID-G3",), "ID-G4 / G5": ("ID-G4", "ID-G5"), "ID-G7": ("ID-G7",),
                       "ID-G8 (§7.2)": ("ID-G8",)})

# Values below were computed with the functions above (numpy 2.5.5 / scipy 1.18.1) and are replayed on both
# venvs by tests/infra/test_p8_oracle_ident.py.
_ID_G3_VALUES = {'5min': {'beta': (0.9999890759940597, 1.000052887098485, 0.9999228901358421),
          'max_abs_dev': 7.710986415787602e-05,
          'beta_higher_order': (1.0000000121609074,
                                1.0000046133828056,
                                1.0000122562382736,
                                1.0031999578953301,
                                1.0024985489280207,
                                0.04001827174268322)},
 '1h': {'beta': (0.9998678731422683, 1.0002657755064754, 0.9998132744922893),
        'max_abs_dev': 0.0002657755064754408,
        'beta_higher_order': (1.0000005148970452,
                              1.000048057350028,
                              1.0001424106574104,
                              1.0114063800444706,
                              1.0089029192061016,
                              0.04128572701350562)},
 '1d': {'beta': (0.9991226328779538, 1.0010586977942046, 0.9998898423964735),
        'max_abs_dev': 0.0010586977942046438,
        'beta_higher_order': (1.0000088338609958,
                              1.0001948922374682,
                              1.0008351979187333,
                              1.030682930364251,
                              1.023870867580945,
                              0.043053226882823446)}}
_ID_G4_VALUES = {'corr_bs': 0.8646764196031456,
 'corr_sh': 0.9993791594744508,
 'gamma_bs': (0.0014078072562282325,
              0.014445759162775055,
              0.021746702989279842,
              0.038973898783437856,
              0.04449497358167743,
              0.032216422787187754,
              0.11124180671785373,
              0.06420484646455545,
              0.037032957814384766,
              0.045166654585616944,
              0.0483222938121936,
              0.03423823828182112,
              0.0034098997152632073,
              0.020742283435441555,
              0.026231042215567577),
 'gamma_sh': (0.00302691411321535,
              0.03089366310070269,
              0.04574905966233046,
              0.058546136956903826,
              0.0663284114557782,
              0.04690134514402661,
              0.1106052311545132,
              0.06309947486297383,
              0.03510391859957996,
              0.027443667288257208,
              0.028805651657171503,
              0.019215926559561322,
              0.00111337859683266,
              0.006534228158879366,
              0.007348527922595192),
 'gamma_hat': (0.0027648564305220225,
               0.02999836710141719,
               0.04546181782831865,
               0.055735521391882335,
               0.06579173065404179,
               0.047007923687362535,
               0.11317065888829442,
               0.0638654178625559,
               0.035411953370076354,
               0.02791290816302014,
               0.02933318749566962,
               0.01944627596154017,
               0.0010976002957004095,
               0.00663791107365101,
               0.0074434990512873885),
 'se': (0.00026160095094863685,
        0.0006796518987143072,
        0.0008778547530294681,
        0.0020479115271333317,
        0.0017306223110129897,
        0.0014195446034143738,
        0.0037490618534343333,
        0.002173783335417986,
        0.0012573876975190475,
        0.0012418325736172462,
        0.0006976144651226082,
        0.0006797879722365914,
        0.00021945155219400654,
        0.0002638501875398621,
        0.00021431757581378652)}
_ID_G5_VALUES = {'1h': {'corr_bs': 0.8556076936363967,
        'corr_sh': 0.9999589585292089,
        'max_abs_z_sh': 8.767293921121592,
        'max_abs_z_bs': 248.15997800589622,
        'gamma_hat': (0.003136448157527536,
                      0.03082729636302488,
                      0.045926907909588505,
                      0.058256440367051694,
                      0.06613367514666994,
                      0.04683431150135537,
                      0.11131361435236913,
                      0.062999402474875,
                      0.03512402347178425,
                      0.027846151299434994,
                      0.02902065141119967,
                      0.01945558172615963,
                      0.001197801319922859,
                      0.006978586486606557,
                      0.007723237311956391),
        'se': (1.7012719976332123e-05,
               9.975189396236185e-05,
               0.0001527592398238275,
               0.00013218530409981995,
               0.00012256292587087042,
               8.637554800310914e-05,
               8.61656060609044e-05,
               5.04511928835442e-05,
               3.135305772430777e-05,
               8.628669309773436e-05,
               8.804864216979329e-05,
               6.947505270894967e-05,
               9.629279438985515e-06,
               5.546300035740644e-05,
               7.524210753359407e-05)},
 '1d': {'corr_bs': 0.8657721124712972,
        'corr_sh': 0.9991774998087788,
        'max_abs_z_sh': 16.553702315810636,
        'max_abs_z_bs': 236.71626741619534,
        'gamma_hat': (0.003489888894932804,
                      0.029779699689960925,
                      0.04606506245697194,
                      0.05532162260771959,
                      0.06509498165370196,
                      0.04714777258140837,
                      0.11234469495627986,
                      0.06420351214718621,
                      0.03555682826190194,
                      0.028611496499133155,
                      0.029537439578618242,
                      0.01969065515208764,
                      0.0011873215760649916,
                      0.006929568106598144,
                      0.007972926208602918),
        'se': (3.943366737725214e-05,
               0.00011780423779068853,
               0.00015664715122716511,
               0.00019479112815170438,
               0.0001483282118828457,
               0.00011377422450773219,
               0.00020177993604122285,
               0.00012499765120072104,
               7.570626619046485e-05,
               0.00013001720727732626,
               0.00010824512909849384,
               8.296558116696761e-05,
               1.2754733237425317e-05,
               5.835135658234188e-05,
               7.787262250160955e-05)}}
_ID_G7_VALUES = {'z_B': {(9, 0.05): 2.7729212946086617,
         (15, 0.05): 2.935199468866706,
         (15, 0.01): 3.4029328353853043,
         (45, 0.05): 3.2607674884205213},
 'power_m15_a05': {2.0: 0.17484315644601472,
                   3.0: 0.5258335921885585,
                   4.0: 0.856516897627076,
                   5.0: 0.980529061201664},
 'fwer_independent': {(9, 0.05): 0.04890317281799017,
                      (15, 0.05): 0.04885001789563237,
                      (15, 0.01): 0.009953467878914046,
                      (45, 0.05): 0.048797017760272676},
 'bonferroni': {'n_reject': 2,
                'adjusted': (0.002,
                             0.016,
                             0.078,
                             0.082,
                             0.08399999999999999,
                             0.12,
                             0.14800000000000002,
                             0.41000000000000003,
                             0.424,
                             0.43200000000000005,
                             0.444,
                             0.502,
                             0.538,
                             0.6900000000000001,
                             0.918,
                             1.0,
                             1.0,
                             1.0,
                             1.0,
                             1.0)},
 'holm': {'n_reject': 2,
          'adjusted': (0.002,
                       0.0152,
                       0.0702,
                       0.0702,
                       0.0702,
                       0.09,
                       0.1036,
                       0.2665,
                       0.2665,
                       0.2665,
                       0.2665,
                       0.2665,
                       0.2665,
                       0.2665,
                       0.27540000000000003,
                       1.0,
                       1.0,
                       1.0,
                       1.0,
                       1.0)},
 'bh': {'n_reject': 14,
        'adjusted': (0.002,
                     0.008,
                     0.0168,
                     0.0168,
                     0.0168,
                     0.02,
                     0.021142857142857147,
                     0.040363636363636365,
                     0.040363636363636365,
                     0.040363636363636365,
                     0.040363636363636365,
                     0.04138461538461539,
                     0.04138461538461539,
                     0.04928571428571429,
                     0.061200000000000004,
                     0.405,
                     0.5014117647058824,
                     0.6354444444444444,
                     0.6871578947368422,
                     0.759)}}
_ID_G8_VALUES = {'fwer': 0.0335,
 'fwer_se': 0.004023540107914919,
 'fwer_se_ref': 0.0037899045065646142,
 'power_planted': 0.8579166666666667,
 'power_se': 0.0031871572982076863,
 'fwer_ref': 0.029603095607292018,
 'fwer_ref_t': 0.030948999301949942,
 'power_ref': 0.856516897627076,
 'z_B': 2.935199468866706,
 'power': (0.844,
           0.8525,
           0.868,
           0.8665,
           0.856,
           0.8605,
           0.007,
           0.003,
           0.0035,
           0.0025,
           0.0045,
           0.0035,
           0.002,
           0.0025,
           0.005)}

#: the ID-G4 cell the contract prints: (K/S0, tau sessions); locate it with ``linear_world()["keys"]``
G4_CELL = (1.0, 30.0)

GOLDENS = _ro({
    "ID-G3": Golden(
        "ID-G3",
        {"sigma": 0.2, "r": 0.0, "q": 0.0, "mu": 0.0, "S0": 100.0, "S0_over_K": (0.9, 1.1),
         "taus_sessions": TAUS_SESSIONS, "n": 20000, "seed": 12345, "horizons": tuple(HORIZONS),
         "clock": "trading", "columns": ("delta", "gamma", "theta"),
         "higher_order_columns": ("speed", "charm", "color")},
        _ID_G3_VALUES, "own (GV-12 clarification)", ("GV-12",), "§0.3 ID4, §7.2",
        "r1_bs_world per horizon (one GBM step, seed re-used per horizon): lstsq betas of dV on [Delta dS, "
        "1/2 Gamma dS^2, Theta h] (vega dropped, GV-12) and max|beta - 1|; the higher-order fit's speed / "
        "charm / color coefficients are documentation only (not asserted, §7.2); the library world is "
        "multi-step on its own streams, so these values document the per-horizon bands"),
    "ID-G4": Golden(
        "ID-G4",
        {"s": -0.8, "sigma0": 0.18, "S0": 100.0, "eta": 0.0, "dt_sessions": 1.0, "r": 0.0, "q": 0.0,
         "moves": LINEAR_MOVES, "moneyness": LINEAR_MONEYNESS, "taus_sessions": TAUS_SESSIONS,
         "bucket_order": "moneyness-major, then tau", "cell": G4_CELL},
        _ID_G4_VALUES, "own", ("GV-05", "GV-30"), "§0.3 ID5, §7.2",
        "linear_world: per bucket Gamma_BS, Gamma_sh (s = -0.8) and the through-origin Gamma_hat with its "
        "classical SE; Corr_B(Gamma_hat, Gamma_BS) and Corr_B(Gamma_hat, Gamma_sh)"),
    "ID-G5": Golden(
        "ID-G5",
        {"s": -0.8, "sigma0": 0.18, "S0": 100.0, "eta_vp_per_session": 0.5, "n_per_bucket": 4000, "seed": 7,
         "horizons": ("1h", "1d"), "moneyness": LINEAR_MONEYNESS, "taus_sessions": TAUS_SESSIONS},
        _ID_G5_VALUES, "own (MC)", ("GV-05",), "§0.3 ID5, §7.2",
        "linear_world_mc: per horizon correlations, Gamma_hat and SE per bucket, max |z| of Gamma_hat vs "
        "Gamma_sh and vs Gamma_BS (documentation: the remainder bias dominates the SE, so no z-band is "
        "asserted, ID5)"),
    "ID-G7": Golden(
        "ID-G7",
        {"p_values": P20, "alpha": 0.05, "power_m": 15, "power_alpha": 0.05},
        _ID_G7_VALUES, "own (z_B(15, .05) = _p6_oracle z_B_fit)", (), "§0.3 ID6, §7.2",
        "z_B(m, alpha), Bonferroni power at delta 2 / 3 / 4 / 5 (m 15, alpha .05), FWER of m independent "
        "tests at alpha/m, and the Bonferroni / Holm / BH rejection counts and adjusted p (input order) on P20"),
    "ID-G8": Golden(
        "ID-G8",
        {"reps": 2000, "n_buckets": 15, "n_obs": 500, "n_planted": 6, "delta": 4.0, "alpha": 0.05,
         "seed": 2026, "cov": "classical (through the origin, df n_obs - 1)"},
        _ID_G8_VALUES, "own (MC)", (), "§7.2",
        "planted_size_power: FWER over the 9 null buckets and power over the 6 planted ones, with the "
        "normal-law references (fwer_ref = 1 - (1 - .05/15)^9, power_ref = bonferroni_power(4, 15)), the "
        "t(499) FWER (0.03095; the contract's '~0.0308') and binomial SEs"),
})
