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
2. INTEGRATED — model-free implied variance (log-contract / VIX-style
   E^Q[variance] from a strip, doc §4.3's assumption-free Q leg: the Phase 5
   MFIV engine below, with the legacy `model_free_implied_variance` dict API on
   top of it) and `variance_risk_premium` (that minus a P-forecast).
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

Model-free implied variance (Phase 5; one implementation, plan §1.5, contract V5) [M]
    Strip core (CBOE / VIX discrete estimator; ERRATA VS-03, VS-16, HP-09):
        sigma^2_strip = sum_i c_i - (1/T)(F/K0 - 1)^2,   c_i = (2/T) dK_i Q(K_i) / (K_i^2 DF)
    K0 = the largest strike <= F (a grid that does not bracket F, K[0] <= F <= K[-1], raises:
    ERRATA HP-09 clarification; the pre-Phase-5 code silently used K0 = K[0]); Q(K) the
    present-value OTM price: the put below K0, the call above, (C + P)/2 at K0; dK_i =
    (K_{i+1} - K_{i-1})/2 inside and the full one-sided gap at both ends. F and DF are exogenous
    (ERRATA VS-18, VS-23): the strip is monotone in every OTM price only at a fixed forward.
    The ATM term is the second-order form of -(2/T)[x - ln(1 + x)], x = F/K0 - 1.
    Two signed error diagnostics, always reported and never mixed (ERRATA HP-20, VS-14):
    * ``truncation_estimate`` [H] (label "Q-model:bs_flat_edge"): the Black prices at the edge
      implied vols integrated over the uncovered wings (covered cells end at K_0 - dK_0/2 and
      K_n + dK_n/2):  -(2/(T DF)) [int_0^{K_lo} P_B(K; s_lo)/K^2 dK + int_{K_hi}^inf C_B(K; s_hi)/K^2 dK]
      (``dlab.greeks.bsm.black76`` prices, one vectorized call per resolution on a composite
      Gauss-Legendre rule in log-strike, K = K_hi e^{s t} / K_lo e^{-s t}, s = sigma sqrt(T),
      accepted when halving the panels moves it by <= max(1e-16, 1e-12 |value|), else scipy quad
      as before; ``diagnostics["truncation_quad"]["method"]`` names which; review R1-PM-06; edge
      IVs by ``dlab.vol.implied``). It is <= 0: wing truncation biases the strip LOW. Exact under
      flat vol; under a skew it underestimates (about 12% on the tested skew).
    * ``discretization_estimate`` [X]: the edge-consistent Richardson estimate
      [(s2_2h - extra) - s2_h]/3 on the odd sub-grid Ko (Ko = K for an odd count; K[:-1] if
      F <= K[-2], else K[1:]) and its every-other-strike grid, with
      extra = (2/(T DF)) [Q(Ko_0) (h_0/2)/Ko_0^2 + Q(Ko_n) (h_n/2)/Ko_n^2] removing the coarse
      grid's extra half cells (the raw Richardson mixes in truncation and is never reported).
      Coarse spacing biases the strip HIGH at O(dK^2). The coarse grid picks its own K0 (one
      strike below the fine K0 when that sits at an odd index of Ko), whose ITM call an OTM-only
      chain does not quote: a K0 leg missing in the Richardson pair (NaN while the other leg is
      finite) is completed by parity at the exogenous (F, DF), C = P + DF (F - K) or
      P = C - DF (F - K), for the pair only (``diagnostics["discretization_parity_legs"]``); when
      the reported strip is one-sided at K0 (chain flag ``k0_one_sided``) its exact offset from
      the completed fine strip, +/-(dK_0/T)(F - K0)/K0^2, is added back, so the estimate is the
      signed error of the strip actually reported (review R1-PM-01). A NaN strip gives a NaN
      estimate with reason "nan_in_strip".
    ``wing_extrapolation="flat_edge_vol"`` adds the truncation estimate (implied_variance =
    strip - truncation_estimate) and relabels the total "Q-model:bs_flat_edge" (a model-dependent
    component makes the sum model-dependent); the default "none" keeps it model-free. A NaN
    truncation estimate then makes the total NaN with status "truncation_unavailable" (never "ok";
    review R1-PM-08; appended to ``MFIV_STATUS``).
    Chain path (``mfiv_term_structure``; normative order, contract V7): quote filter with the
    spread rule OFF -> put-call parity gate (``dlab.exposure.quality.parity_quality``) -> forward
    -> K0 and OTM selection -> CBOE zero-bid walk -> optional spread rule on bid > 0 rows ->
    strip. Total-variance interpolation sigma^2_t tau_t = w1 sigma1^2 tau1 + w2 sigma2^2 tau2 [X].
    Continuous cross-check ``log_contract_variance`` (ERRATA VS-02; target continuous QV, exact
    only for continuous paths, VS-09). ``algorithm_e`` [M] chains BL density -> MFIV -> fear ratio
    on one expiry (SPEC_DEFINED_OUTCOME §6.5).

Units
    Prices and strikes in currency (present-value option prices); T in years (ACT/365F, as
    passed; CBOE uses minutes / 525,600, the same basis); F currency; DF dimensionless.
    ``implied_variance``, ``strip_variance``, contributions and both error estimates: decimal
    variance per year of the T passed (sigma^2_MF; never var pts: the 1e4 factor lives only in
    ``dlab.varswaps``, ERRATA VS-13). ``implied_vol`` decimal per sqrt(year).

Measure labels (docs/conventions.md §4)
    MFIV values "Q-model-free" (Phase 5 behaviour change: the legacy "Q" label is now
    "Q-model-free"); the truncation estimate and an extrapolated total "Q-model:bs_flat_edge";
    ``MFIVResult`` mixes them, so it carries ``measures`` (field -> labels) and no ``measure``.
    Input grids (strikes, dK, otm_price as supplied, T, F, DF) carry units only.
    ``log_contract_variance``: the caller's Q label of the price callable. ``algorithm_e``: BL
    density, mass and mean "Q"; P density "P-forecast:lognormal" (the user's assumed mu_p,
    sigma_p); fear ratio and SDF ("Q", "P-forecast:lognormal") (ratios, never sums).

Sources: SPEC_heston_pq_box_rates §6 A7, §7 item 7, §9; SPEC_variance_swaps §3.3-§3.4, §6.3, §9;
    SPEC_DEFINED_OUTCOME_STRUCTURES §6.5 (Algorithm E); IMPLEMENTATION_PLAN §1.5, §2.4, §4 Phase 5;
    COMPONENT_CATALOG HP.C10, VS.C04, VS.C05, VS.C06, DO.C19; ERRATA VS-02, VS-03, VS-09, VS-10,
    VS-13, VS-14, VS-16, VS-18, VS-23, HP-09, HP-20, ME-15; Phase 5 interface contract §3 (V5-V7);
    docs/conventions.md §4; Cboe VIX white paper (strike selection, K0 average, zero-bid rule).

Limitations
    * The strip needs >= 5 strictly ascending strikes bracketing F; F and DF are inputs. CBOE's
      min |C - P| forward, the Treasury CMT rate spline, minute-based T and the 30-day VIX
      scaling are not built in (the chain path offers the snapshot, OLS-parity or a float
      forward; a worked example passes the paper's own T, R and F).
    * The truncation estimate is a heuristic [H] (flat Black vol beyond each edge): exact under
      flat vol, low under a skew; the discretization estimate is a heuristic on non-uniform
      grids (flag ``nonuniform_grid``). Neither is added to the model-free value unless asked.
    * The discretization estimate depends on where F sits in the grid (review R1-PM-03): the
      error of the K0 node cell (where the K0-split integrand jumps by DF (F - K)/K^2) and the
      cubic remainder of the second-order ATM term, about -(2/(3T))(F/K0 - 1)^3, depend on K0,
      which differs between the fine and the coarse grid (with a shared K0 the remainder cancels
      in the pair but not in the strip). The error is not a pure O(dK^2) term, so the estimate
      OVER-states the true error on phase-unfavourable grids.
      Measured on G11 (S 100, T .5, sigma .2) over a full 2 dK cycle of grid offsets: est/true in
      [0.997, 1.206] at dK 5 (dK/F 5%), <= 1.097 at dK 2.5, <= 1.079 at dK 2, <= 1.040 at dK 1,
      <= 1.019 at dK 0.5 (never meaningfully low). The contract's 5% acceptance holds on its rows
      ([50, 200) dK 5: 1.002; [60, 160) dK 2: 1.033); tests pin the bound 1.25 at dK 5 and
      1.05 at dK 1 (``tests/measures/test_mfiv_discretization_legs.py``).
    * Parity-synthesized puts (``put_prices=None``) amplify call-price noise by 1/K^2 in the put
      wing (ERRATA VS-10: a Heston chain priced by characteristic function gave MFIV 0.488 with
      K < 20); pass directly priced puts when you can.
    * No minimum open-interest filter (``OptionChainSnapshot`` has no OI field; VS.C06). The
      chain path treats American quotes as European only on request (flag), and the parity gate
      is then not applicable. Within one expiry the snapshot's r and forward must be constant
      (a supplied F on some rows and NaN on others raises).
    * Cost (review R1-PM-06, measured 2026-11-24 on the project machine, numpy 2 / 1.26): about
      1.5-7 ms per strip (``model_free_implied_variance`` or ``mfiv_from_prices``, 9 to 760
      strikes), dominated by the two edge implied-vol inversions and four vectorized
      ``bsm.black76`` calls on ~1,400-1,800 Gauss-Legendre nodes per wing; a 12-expiry
      ``mfiv_term_structure`` about 0.06-0.08 s. (The pre-fix scalar quad cost 17-73 ms per
      strip; the pre-Phase-5 legacy function, which reported no error estimates, 0.05 ms.) The
      scipy quad fallback, when taken, costs the old ~260 scalar pricer calls.
"""
from __future__ import annotations

import functools
import math
import numbers
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

from ._util.compat import trapezoid
from .core.result import validate_measure

__all__ = [
    "q_density_from_calls",
    "p_density_lognormal",
    "fear_ratio",
    "model_free_implied_variance",
    "variance_risk_premium",
    "heston_p_to_q",
    "heston_q_to_p",
    "mfiv_from_prices",
    "MFIVResult",
    "mfiv_term_structure",
    "MFIVTermStructure",
    "interpolate_total_variance",
    "log_contract_variance",
    "QuadratureVariance",
    "algorithm_e",
    "AlgorithmEResult",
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

#: wing policies of the MFIV strip ("none" keeps the estimator model-free; contract V6)
WING_POLICIES = ("none", "flat_edge_vol")
#: chain forward sources (or a float, single-expiry calls only; contract §3.3 step 4)
FORWARD_SOURCES = ("snapshot", "parity")
#: per-expiry status codes of the chain path. "forward_unavailable" (an OLS parity fit that is
#: not "ok") and "truncation_unavailable" (wing "flat_edge_vol" with a NaN truncation estimate, so
#: a NaN extrapolated total; review R1-PM-08) are appended to the contract's six codes (reported
#: deviations; the contract gives no code for those cases)
MFIV_STATUS = ("ok", "forward_not_bracketed", "too_few_strikes", "nan_in_strip", "no_quotes",
               "parity_breach", "forward_unavailable", "truncation_unavailable")
#: put-call parity gate actions of the chain path (contract V7 step 2)
PARITY_GATES = ("flag", "drop", "raise")

#: Q-model labels of the MFIV values (docs/conventions.md §4; contract §0.5)
MODEL_FREE = "Q-model-free"
FLAT_EDGE = "Q-model:bs_flat_edge"

_MIN_STRIKES = 5
_NONUNIFORM_TOL = 1e-9                   # max/min spacing ratio above 1 + this -> nonuniform_grid
_TRUNC_EPSABS = 1e-16                    # wing quad absolute tolerance (contract §3.2)
_GL_ORDER = 8                            # Gauss-Legendre nodes per panel (wing integrals, R1-PM-06)
_GL_PANEL = 0.5                          # panel width in t (units of the edge s = sigma sqrt(T))
_GL_TAIL = 40.0                          # unit-normal tail length beyond the edge's Black d
_GL_RTOL = 1e-12                         # accept when halving the panels moves the value by less
_GL_MAX_NODES = 20_000                   # beyond this the scipy quad fallback is used
_USABLE_EDGE_CODES = ("ok", "low_vega", "at_lower_bound")
_CHAIN_FILTER_KEYS = ("drop_missing", "drop_crossed", "drop_mid_outside", "min_price")
_FORCED_FILTER_KEYS = {
    "drop_zero_bid": ("the CBOE zero-bid walk replaces it (zero_bid_stop); drop_zero_bid is forced "
                      "to False on the MFIV chain path"),
    "max_rel_spread": ("the spread rule would delete every zero-bid row before the CBOE walk "
                       "(contract V7); pass the keyword max_rel_spread instead, which applies to "
                       "bid > 0 rows after the walk"),
}

_LEGACY_NOTE = ("a finite strip has two signed errors, reported separately in result: wing "
                "truncation biases the variance LOW (result.truncation_estimate <= 0) and coarse "
                "strike spacing biases it HIGH at O(dK^2) (result.discretization_estimate; ERRATA "
                "VS-14, HP-20); check coverage_lo / coverage_hi")

_MFIV_UNITS = {
    "implied_variance": "decimal variance per year of T (sigma^2_MF, annualized over the T passed)",
    "implied_vol": "decimal volatility per sqrt(year) (sqrt(max(implied_variance, 0)))",
    "strip_variance": "decimal variance per year of T (sum of contributions - atm_correction)",
    "T": "years (ACT/365F, as passed)",
    "F": "currency (forward price of the underlying for expiry T)",
    "DF": "dimensionless (discount factor to T)",
    "K0": "currency (largest strike <= F)",
    "forward_source": "text label (S_exp_carry | supplied | snapshot | parity | float)",
    "strikes": "currency (strikes used, ascending)",
    "otm_price": "currency (present-value OTM price Q(K): put below K0, call above, average at K0)",
    "otm_right": "text label per strike (put | call | avg)",
    "dK": "currency (strike spacing: central inside, full one-sided gap at both ends)",
    "contributions": "decimal variance per year of T per strike, c_i = (2/T) dK_i Q_i/(K_i^2 DF)",
    "atm_correction": "decimal variance per year of T, (1/T)(F/K0 - 1)^2",
    "put_wing_total": "decimal variance per year of T (sum of c_i below K0)",
    "call_wing_total": "decimal variance per year of T (sum of c_i above K0)",
    "k0_contribution": "decimal variance per year of T (c at K0)",
    "edge_share_lo": "dimensionless fraction (c_0 / sum c)",
    "edge_share_hi": "dimensionless fraction (c_n / sum c)",
    "truncation_estimate": "decimal variance per year of T (signed error of the strip, <= 0)",
    "discretization_estimate": ("decimal variance per year of T (signed error of the strip; "
                                "Richardson heuristic that depends on F's position in the grid: up "
                                "to +21% over the true error at dK/F 5%, +4% at 1%; see "
                                "Limitations)"),
    "wing_extrapolation": "text label (none | flat_edge_vol)",
    "coverage_lo": "dimensionless (K_min / F)",
    "coverage_hi": "dimensionless (K_max / F)",
    "n_strikes": "count",
}

_TS_UNITS = {
    "tau": "years (ACT/365F expiries, ascending)",
    "implied_variance": "decimal variance per year of tau (NaN where status != ok)",
    "total_variance": "decimal variance (implied_variance * tau)",
    "status": "text code per expiry (MFIV_STATUS)",
    "results": "MFIVResult per expiry (None where the expiry failed before the strip)",
}


# ---------------------------------------------------------------------- helpers: freezing, input
def _ro(x: Any, dtype: Any = float) -> np.ndarray:
    a = np.array(x, dtype=dtype, copy=True)
    a.setflags(write=False)
    return a


def _freeze(obj: Any) -> Any:
    """Read-only deep copy of a diagnostics tree: mappings -> MappingProxyType, lists / tuples ->
    tuples, ndarrays -> read-only copies; everything else as is."""
    if isinstance(obj, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in obj.items()})
    if isinstance(obj, (list, tuple)):
        return tuple(_freeze(v) for v in obj)
    if isinstance(obj, np.ndarray):
        a = obj.copy()
        a.setflags(write=False)
        return a
    return obj


def _labels(measures: Mapping[str, Any]) -> Mapping[str, tuple[str, ...]]:
    out = {}
    for k, v in measures.items():
        labs = (v,) if isinstance(v, str) else tuple(v)
        if not labs:
            raise ValueError(f"measures[{k!r}] must name at least one label")
        out[k] = tuple(validate_measure(lab) for lab in labs)
    return MappingProxyType(out)


def _real(x: Any, name: str, *, lower: float | None = None, strict: bool = False) -> float:
    """A finite real scalar (bools refused) with an optional lower bound; ValueError names it."""
    if x is None or isinstance(x, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite real number, got {x!r}")
    try:
        a = np.asarray(x, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a finite real number, got {x!r}") from None
    if a.ndim != 0:
        raise ValueError(f"{name} must be a scalar, got shape {a.shape}")
    v = float(a)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {v!r}")
    if lower is not None and (v <= lower if strict else v < lower):
        raise ValueError(f"{name} must be {'>' if strict else '>='} {lower:g}, got {v!r}")
    return v


def _strikes(K: Any) -> np.ndarray:
    try:
        k = np.array(K, dtype=float, copy=True)
    except (TypeError, ValueError):
        raise ValueError(f"strike K must be a 1-D array of real strikes, got {K!r}") from None
    if k.ndim != 1:
        raise ValueError(f"strike K must be a 1-D array, got shape {k.shape}")
    if k.size < _MIN_STRIKES:
        raise ValueError(f"strike K needs >= {_MIN_STRIKES} strikes, got {k.size}")
    if not np.all(np.isfinite(k)):
        raise ValueError("strike K must be finite (no NaN or inf)")
    if np.any(k <= 0.0):
        raise ValueError(f"strike K must be > 0, got {float(k.min())!r}")
    if np.any(np.diff(k) <= 0.0):
        i = int(np.flatnonzero(np.diff(k) <= 0.0)[0])
        raise ValueError(f"strike K must be strictly ascending (dlab never sorts silently): "
                         f"{k[i]!r} is followed by {k[i + 1]!r} at index {i + 1}")
    return k


def _prices(x: Any, name: str, n: int) -> np.ndarray:
    """1-D price array aligned with the strikes: NaN allowed (missing), inf refused. A negative
    finite price is accepted (numerical engines leave round-off such as -3.2e-13 on deep OTM
    characteristic-function prices) and flagged ``negative_otm_price`` when the strip selects it."""
    try:
        a = np.array(x, dtype=float, copy=True)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a 1-D array of real prices, got {x!r}") from None
    if a.ndim != 1 or a.size != n:
        raise ValueError(f"{name} must be a 1-D array aligned with the {n} strikes, got shape "
                         f"{a.shape}")
    if np.any(np.isinf(a)):
        raise ValueError(f"{name} must be finite or NaN (missing), got inf")
    return a


def _legacy_ravel(x: Any) -> Any:
    """The pre-Phase-5 ``np.asarray(x, dtype=float).ravel()`` of the legacy dict API (column vectors
    (n, 1) were accepted; review R1-PM-04). Anything that does not convert is passed through so the
    strict validators raise their ValueError naming the argument."""
    try:
        a = np.asarray(x, dtype=float)
    except (TypeError, ValueError):
        return x
    return a.ravel() if a.ndim > 1 else x


def _wing(wing: Any) -> str:
    if not (isinstance(wing, str) and wing in WING_POLICIES):
        raise ValueError(f"wing_extrapolation must be one of {WING_POLICIES}, got {wing!r}")
    return wing


# ---------------------------------------------------------------------- strip core
def _strip_parts(K: np.ndarray, C: np.ndarray, P: np.ndarray, T: float, F: float, DF: float,
                 *, one_sided_k0: bool) -> dict[str, Any]:
    """CBOE strip with every intermediate (contract §3.2). K brackets F (checked by callers)."""
    n = K.size
    i0 = int(np.searchsorted(K, F, side="right")) - 1          # K[i0] <= F < K[i0 + 1]
    K0 = float(K[i0])
    idx = np.arange(n)
    Q = np.where(idx < i0, P, np.where(idx > i0, C, 0.5 * (C + P)))
    rights = np.where(idx < i0, "put", np.where(idx > i0, "call", "avg")).astype("<U4")
    one_sided = False
    if one_sided_k0 and (math.isnan(C[i0]) != math.isnan(P[i0])):
        use_call = math.isnan(P[i0])
        Q[i0] = C[i0] if use_call else P[i0]
        rights[i0] = "call" if use_call else "put"
        one_sided = True
    dK = np.empty(n)
    dK[1:-1] = 0.5 * (K[2:] - K[:-2])
    dK[0] = K[1] - K[0]
    dK[-1] = K[-1] - K[-2]
    contributions = (2.0 / T) * dK * Q / (K**2 * DF)
    atm = (1.0 / T) * (F / K0 - 1.0) ** 2
    return {"i0": i0, "K0": K0, "Q": Q, "rights": rights, "dK": dK,
            "contributions": contributions, "atm": float(atm),
            "var": float(contributions.sum() - atm), "one_sided": one_sided}


def _quad(f: Callable[[float], float], a: float, b: float, *, epsabs: float,
          epsrel: float = 1.49e-8, limit: int = 800) -> tuple[float, float, int, str | None]:
    from scipy import integrate

    out = integrate.quad(f, a, b, limit=limit, epsabs=epsabs, epsrel=epsrel, full_output=1)
    msg = out[3] if len(out) > 3 else None
    return float(out[0]), float(out[1]), int(out[2]["neval"]), msg


def _edge_iv(price: float, right: str, K: float, *, T: float, F: float, DF: float
             ) -> tuple[float, str]:
    from .vol.implied import implied_vol

    r_eff = -math.log(DF) / T
    iv, info = implied_vol(price, F * DF, K, T, r_eff, 0.0, right, return_info=True)
    return float(np.asarray(iv).reshape(-1)[0]), str(np.asarray(info["code"]).reshape(-1)[0])


@functools.lru_cache(maxsize=1)
def _gl_base() -> tuple[np.ndarray, np.ndarray]:
    """The _GL_ORDER-point Gauss-Legendre rule on [-1, 1] (computed once; read-only)."""
    x, w = np.polynomial.legendre.leggauss(_GL_ORDER)
    x.setflags(write=False)
    w.setflags(write=False)
    return x, w


def _gl_nodes(length: float, width: float) -> tuple[np.ndarray, np.ndarray] | None:
    """Composite Gauss-Legendre nodes and weights on [0, length] with panels of at most ``width``
    (None if the node count would exceed _GL_MAX_NODES)."""
    n_pan = max(1, int(math.ceil(length / width)))
    if n_pan * _GL_ORDER > _GL_MAX_NODES:
        return None
    x, w = _gl_base()
    edges = np.linspace(0.0, length, n_pan + 1)
    half = 0.5 * np.diff(edges)
    mid = 0.5 * (edges[1:] + edges[:-1])
    return (mid[:, None] + half[:, None] * x[None, :]).ravel(), (half[:, None] * w[None, :]).ravel()


def _wing_gauss_legendre(edge: str, bound: float, sigma: float, *, F: float, T: float,
                         r_eff: float) -> tuple[float, float, int] | None:
    """One flat-edge wing integral on fixed composite Gauss-Legendre nodes, vectorized over one
    ``bsm.black76`` call per resolution (review R1-PM-06):

        hi: int_{K_hi}^inf C(K)/K^2 dK = int_0^L C(K) s/K dt,  K = K_hi e^{s t}
        lo: int_0^{K_lo}   P(K)/K^2 dK = int_0^L P(K) s/K dt,  K = K_lo e^{-s t}

    with s = sigma sqrt(T). In t the Black d of the wing moves by -1 per unit, so the integrand
    decays like a unit normal density and is below 1e-300 of its scale beyond L = d_0 + 40
    (d_0 = d1 at K_hi, or -d2 at K_lo, both <= s/2). Panels of width 0.5/max(1, s) with 8 nodes
    each; the result is accepted only if halving the panels changes it by at most
    max(1e-16, 1e-12 |value|). Returns (value, |fine - coarse|, n nodes) or None (caller falls back
    to scipy quad)."""
    from .greeks import bsm

    s = sigma * math.sqrt(T)
    if not (math.isfinite(s) and s > 0.0 and bound > 0.0):
        return None
    if edge == "hi":
        d0, right, sign = math.log(F / bound) / s + 0.5 * s, "call", 1.0
    else:
        d0, right, sign = math.log(bound / F) / s + 0.5 * s, "put", -1.0
    length = max(d0 + _GL_TAIL, 1.0)
    width = _GL_PANEL / max(1.0, s)
    vals, n_nodes = [], 0
    for w_panel in (width, 0.5 * width):
        rule = _gl_nodes(length, w_panel)
        if rule is None:
            return None
        t, wt = rule
        with np.errstate(over="ignore", under="ignore"):
            k = bound * np.exp(sign * s * t)
        if not (np.all(np.isfinite(k)) and np.all(k > 0.0)):
            return None
        price = np.asarray(bsm.black76(F, k, T, r_eff, sigma, right).price, dtype=float)
        g = price * (s / k)
        if not np.all(np.isfinite(g)):
            return None
        vals.append(float(np.dot(wt, g)))
        n_nodes += t.size
    coarse, fine = vals
    err = abs(fine - coarse)
    if err > max(_TRUNC_EPSABS, _GL_RTOL * abs(fine)):
        return None
    return fine, err, n_nodes


def _truncation_estimate(K: np.ndarray, C: np.ndarray, P: np.ndarray, parts: Mapping[str, Any],
                         *, T: float, F: float, DF: float) -> dict[str, Any]:
    """Flat-edge-IV truncation estimate [H] (contract §3.2, V6)."""
    from .greeks import bsm

    n, i0, dK = K.size, parts["i0"], parts["dK"]
    r_eff = -math.log(DF) / T
    bounds = {"lo": K[0] - 0.5 * dK[0], "hi": K[-1] + 0.5 * dK[-1]}
    edge_iv: dict[str, Any] = {}
    flags: list[str] = []
    reason = None
    for edge, j, first, second in (("lo", 0, "put", "call"), ("hi", n - 1, "call", "put")):
        legs = {"put": float(P[j]), "call": float(C[j])}
        right = first
        if j == i0 and not math.isfinite(legs[first]) and math.isfinite(legs[second]):
            right = second                    # K0 at the edge: the other leg has the same Black IV
        price = legs[right]
        sigma, code = _edge_iv(price, right, float(K[j]), T=T, F=F, DF=DF)
        needed = not (edge == "lo" and bounds["lo"] <= 0.0)
        edge_iv[edge] = {"K": float(K[j]), "right": right, "price": price, "sigma": sigma,
                         "code": code, "bound": float(bounds[edge]), "wing_needed": needed}
        if not needed:
            continue
        if code == "low_vega":
            flags.append("edge_iv_low_vega")
        elif code == "at_lower_bound":
            flags.append("edge_price_at_bound")
        elif code not in _USABLE_EDGE_CODES and reason is None:
            reason = (f"{edge} edge (K={float(K[j])!r}, {right} price {price!r}): implied vol code "
                      f"{code}; the flat-edge truncation estimate needs a finite edge vol")
    quad_info: dict[str, Any] = {"abserr": {}, "neval": {}, "messages": {}, "method": {}}
    if reason is not None:
        return {"estimate": math.nan, "edge_iv": edge_iv, "flags": flags, "reason": reason,
                "quad": quad_info}

    wings = {}
    for edge, right in (("lo", "put"), ("hi", "call")):
        e = edge_iv[edge]
        if not e["wing_needed"] or e["code"] == "at_lower_bound":
            wings[edge] = 0.0
            continue
        s = e["sigma"]
        gl = _wing_gauss_legendre(edge, float(bounds[edge]), s, F=F, T=T, r_eff=r_eff)
        if gl is not None:
            wings[edge], quad_info["abserr"][edge], quad_info["neval"][edge] = gl
            quad_info["method"][edge] = "gauss_legendre"
            continue

        def f(k: float, _s: float = s, _right: str = right) -> float:
            return float(bsm.black76(F, k, T, r_eff, _s, _right).price) / (k * k)

        a, b = (0.0, bounds["lo"]) if edge == "lo" else (bounds["hi"], math.inf)
        val, err, neval, msg = _quad(f, a, b, epsabs=_TRUNC_EPSABS)
        wings[edge] = val
        quad_info["abserr"][edge] = err
        quad_info["neval"][edge] = neval
        quad_info["method"][edge] = "quad"
        if msg is not None:
            quad_info["messages"][edge] = msg
    estimate = -2.0 / (T * DF) * (wings["lo"] + wings["hi"])
    return {"estimate": float(estimate), "edge_iv": edge_iv, "flags": flags, "reason": None,
            "quad": quad_info, "wing_integrals": wings}


def _parity_k0_legs(Ko: np.ndarray, Co: np.ndarray, Po: np.ndarray, *, F: float, DF: float
                    ) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Complete a missing leg at the fine K0 and at the coarse grid's own K0 of the Richardson pair
    by parity at the exogenous (F, DF): C = P + DF (F - K), P = C - DF (F - K) (review R1-PM-01).
    Only a leg that is NaN while the other one is finite is filled; the reported strip never sees
    these values."""
    i0 = int(np.searchsorted(Ko, F, side="right")) - 1
    i0c = 2 * (int(np.searchsorted(Ko[::2], F, side="right")) - 1)
    C, P = Co, Po
    done: list[dict[str, Any]] = []
    for j in sorted({i0, i0c}):
        c, p = float(C[j]), float(P[j])
        if math.isnan(c) == math.isnan(p):
            continue
        if C is Co:
            C, P = Co.copy(), Po.copy()
        if math.isnan(c):
            C[j] = p + DF * (F - float(Ko[j]))
            done.append({"K": float(Ko[j]), "leg": "call"})
        else:
            P[j] = c - DF * (F - float(Ko[j]))
            done.append({"K": float(Ko[j]), "leg": "put"})
    return C, P, done


def _discretization_estimate(K: np.ndarray, C: np.ndarray, P: np.ndarray, *, T: float, F: float,
                             DF: float, one_sided_k0: bool
                             ) -> tuple[float, str, str | None, list[dict[str, Any]]]:
    """Edge-consistent Richardson estimate [X] (contract §3.2) of the signed error of the reported
    strip. A K0 leg missing in the Richardson pair is completed by parity at (F, DF) (the coarse
    grid picks its own K0, whose ITM call an OTM-only chain does not quote); when the reported fine
    strip is one-sided at K0 (chain flag ``k0_one_sided``) its exact offset from the completed fine
    strip is added back. Returns (estimate, sub-grid label, reason or None, completed legs)."""
    n = K.size
    if n % 2:
        sl, label = slice(0, n), "K"
    elif F <= K[-2]:
        sl, label = slice(0, n - 1), "K[:-1]"
    else:
        sl, label = slice(1, n), "K[1:]"     # dropping the last strike would remove the only K >= F
    Ko, Co, Po = K[sl], C[sl], P[sl]
    if not (Ko[0] <= F <= Ko[-1]):
        return math.nan, label, "subgrid_not_bracketed", []
    if Ko[::2].size < _MIN_STRIKES:
        return math.nan, label, "subgrid_too_small", []
    reported = _strip_parts(Ko, Co, Po, T, F, DF, one_sided_k0=one_sided_k0)
    if not math.isfinite(reported["var"]):
        return math.nan, label, "nan_in_strip", []
    Cp, Pp, completed = _parity_k0_legs(Ko, Co, Po, F=F, DF=DF)
    fine = reported if not completed else _strip_parts(Ko, Cp, Pp, T, F, DF, one_sided_k0=False)
    coarse = _strip_parts(Ko[::2], Cp[::2], Pp[::2], T, F, DF, one_sided_k0=False)
    h0, h1 = Ko[1] - Ko[0], Ko[-1] - Ko[-2]
    Q2 = coarse["Q"]
    extra = 2.0 / (T * DF) * (Q2[0] * (0.5 * h0) / Ko[0] ** 2 + Q2[-1] * (0.5 * h1) / Ko[-1] ** 2)
    est = float(((coarse["var"] - extra) - fine["var"]) / 3.0)
    if fine is not reported:
        est += reported["var"] - fine["var"]   # exact one-sided K0 offset of the reported strip
    return est, label, (None if math.isfinite(est) else "coarse_strip_nan"), completed


def _mfiv(K: np.ndarray, C: np.ndarray, P: np.ndarray, *, T: float, F: float, DF: float,
          wing: str, forward_source: str, puts_from_parity: bool, one_sided_k0: bool = False,
          extra_flags: tuple[str, ...] = (), extra_diag: Mapping[str, Any] | None = None
          ) -> "MFIVResult":
    """The one strip implementation behind every MFIV entry point (inputs already validated)."""
    if not (K[0] <= F <= K[-1]):
        raise ValueError(f"forward F={F!r} is not bracketed by the strike grid "
                         f"[{float(K[0])!r}, {float(K[-1])!r}]: K0 is the largest strike <= F, so "
                         "K[0] <= F <= K[-1] is required (ERRATA HP-09; the pre-Phase-5 code "
                         "silently used K0 = K[0])")
    parts = _strip_parts(K, C, P, T, F, DF, one_sided_k0=one_sided_k0)
    c, i0 = parts["contributions"], parts["i0"]
    strip = parts["var"]
    flags = list(extra_flags)
    if puts_from_parity:
        flags.append("puts_from_parity")
    if parts["one_sided"]:
        flags.append("k0_one_sided")
    spacing = np.diff(K)
    ratio = float(spacing.max() / spacing.min())
    if ratio > 1.0 + _NONUNIFORM_TOL:
        flags.append("nonuniform_grid")

    neg = parts["Q"] < 0.0                            # NaN compares False
    n_neg = int(neg.sum())
    if n_neg:
        flags.append("negative_otm_price")
    status, nan_reason = "ok", None
    if not math.isfinite(strip):
        bad = K[~np.isfinite(parts["Q"])]
        status = "nan_in_strip"
        nan_reason = (f"NaN selected OTM price at strike(s) {[float(k) for k in bad[:10]]}"
                      f"{' ...' if bad.size > 10 else ''}: the strip is NaN (no raise, no silent "
                      "drop)")

    trunc = _truncation_estimate(K, C, P, parts, T=T, F=F, DF=DF)
    for flag in trunc["flags"]:                       # one entry per flag (both edges may set it)
        if flag not in flags:
            flags.append(flag)
    disc, sub_label, disc_reason, disc_legs = _discretization_estimate(
        K, C, P, T=T, F=F, DF=DF, one_sided_k0=one_sided_k0)

    if wing == "none":
        iv, label = strip, MODEL_FREE
    else:
        iv, label = strip - trunc["estimate"], FLAT_EDGE
        if status == "ok" and not math.isfinite(iv):
            # review R1-PM-08: an extrapolated total that is NaN is never status "ok"
            status = "truncation_unavailable"
            nan_reason = (f"wing_extrapolation='flat_edge_vol' needs a finite truncation estimate: "
                          f"{trunc['reason']} (the model-free strip_variance is still reported)")
    if math.isfinite(iv) and iv < 0.0:
        flags.append("negative_implied_variance")
    vol = math.sqrt(iv) if iv >= 0.0 else (0.0 if math.isfinite(iv) else math.nan)

    with np.errstate(divide="ignore", invalid="ignore"):
        total = float(c.sum())
        share_lo = float(c[0] / total) if total != 0.0 else math.nan
        share_hi = float(c[-1] / total) if total != 0.0 else math.nan

    diagnostics: dict[str, Any] = {
        "status": status,
        "nan_reason": nan_reason,
        "flags": flags,
        "edge_iv": trunc["edge_iv"],
        "truncation_reason": trunc["reason"],
        "truncation_quad": trunc["quad"],
        "discretization_subgrid": sub_label,
        "discretization_reason": disc_reason,
        "discretization_parity_legs": tuple(disc_legs),
        "spacing_ratio": ratio,
        "n_negative_otm_price": n_neg,
        "min_negative_otm_price": float(parts["Q"][neg].min()) if n_neg else None,
        "equation": "sigma^2 = sum_i (2/T) dK_i Q(K_i)/(K_i^2 DF) - (1/T)(F/K0 - 1)^2",
    }
    if extra_diag:
        diagnostics.update(extra_diag)
        diagnostics["flags"] = flags
    measures = {name: (MODEL_FREE,) for name in (
        "strip_variance", "contributions", "atm_correction", "put_wing_total", "call_wing_total",
        "k0_contribution", "edge_share_lo", "edge_share_hi", "discretization_estimate")}
    measures["truncation_estimate"] = (FLAT_EDGE,)
    measures["implied_variance"] = measures["implied_vol"] = (label,)
    return MFIVResult(
        implied_variance=float(iv), implied_vol=float(vol), strip_variance=strip, T=float(T),
        F=float(F), DF=float(DF), K0=parts["K0"], forward_source=forward_source, strikes=K,
        otm_price=parts["Q"], otm_right=parts["rights"], dK=parts["dK"], contributions=c,
        atm_correction=parts["atm"], put_wing_total=float(c[:i0].sum()),
        call_wing_total=float(c[i0 + 1:].sum()), k0_contribution=float(c[i0]),
        edge_share_lo=share_lo, edge_share_hi=share_hi, truncation_estimate=trunc["estimate"],
        discretization_estimate=disc, wing_extrapolation=wing,
        coverage_lo=float(K[0] / F), coverage_hi=float(K[-1] / F), n_strikes=int(K.size),
        measures=measures, units=_MFIV_UNITS, diagnostics=diagnostics)


@dataclass(frozen=True, kw_only=True, eq=False)
class MFIVResult:
    """Model-free implied variance of one expiry with its error diagnostics (contract §3.1).

    ``implied_variance`` = ``strip_variance`` (wing "none", label "Q-model-free") or
    ``strip_variance - truncation_estimate`` (wing "flat_edge_vol", "Q-model:bs_flat_edge").
    ``strip_variance`` = sum(contributions) - atm_correction, always model-free. Arrays (strikes,
    otm_price, otm_right, dK, contributions) are read-only, one entry per strike used; scalars are
    Python floats. ``measures`` maps each value field to its label(s) (mixed result: no
    ``measure``); ``units`` names the unit of every field. ``diagnostics``: ``status`` ("ok",
    "nan_in_strip", or "truncation_unavailable" when wing "flat_edge_vol" meets a NaN truncation
    estimate so the extrapolated total is NaN), ``nan_reason``, ``flags`` (puts_from_parity,
    nonuniform_grid, k0_one_sided,
    edge_iv_low_vega, edge_price_at_bound, negative_otm_price, negative_implied_variance and the
    chain flags american_quotes_european_strip, parity_gate_not_applicable_american,
    k0_zero_bid, k0_wide_spread),
    ``edge_iv`` (per edge: K, right, price, sigma, code), ``truncation_reason``,
    ``truncation_quad`` (per wing: method "gauss_legendre" or "quad", abserr, neval),
    ``discretization_subgrid`` / ``discretization_reason`` / ``discretization_parity_legs`` (K0
    legs completed by parity for the Richardson pair, each {"K", "leg"}), and on the chain path the
    filter,
    parity-gate and CBOE-walk counts. Read-only (frozen; mappings are MappingProxyType).
    """

    implied_variance: float
    implied_vol: float
    strip_variance: float
    T: float
    F: float
    DF: float
    K0: float
    forward_source: str
    strikes: np.ndarray
    otm_price: np.ndarray
    otm_right: np.ndarray
    dK: np.ndarray
    contributions: np.ndarray
    atm_correction: float
    put_wing_total: float
    call_wing_total: float
    k0_contribution: float
    edge_share_lo: float
    edge_share_hi: float
    truncation_estimate: float
    discretization_estimate: float
    wing_extrapolation: str
    coverage_lo: float
    coverage_hi: float
    n_strikes: int
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        for name in ("strikes", "otm_price", "dK", "contributions"):
            object.__setattr__(self, name, _ro(getattr(self, name)))
        object.__setattr__(self, "otm_right", _ro(self.otm_right, dtype="<U4"))
        object.__setattr__(self, "measures", _labels(self.measures))
        object.__setattr__(self, "units", MappingProxyType(dict(self.units)))
        object.__setattr__(self, "diagnostics", _freeze(dict(self.diagnostics)))


def mfiv_from_prices(K, call_prices, put_prices=None, *, T, F, DF, wing_extrapolation="none"
                     ) -> MFIVResult:
    """Model-free implied variance of one expiry from a strike strip [M] (contract §3.1, §3.2).

        sigma^2 = sum_i (2/T) dK_i Q(K_i) / (K_i^2 DF) - (1/T)(F/K0 - 1)^2

    K0 = largest strike <= F; Q = put below K0, call above, (C + P)/2 at K0; dK central inside,
    the full one-sided gap at both ends (ERRATA VS-03, VS-16, HP-09).

    Parameters
    ----------
    K : 1-D strictly ascending strikes (>= 5, finite, > 0) that bracket F (K[0] <= F <= K[-1];
        otherwise ValueError naming the forward).
    call_prices, put_prices : present-value prices aligned with K (NaN = missing; inf raises; a
        negative finite price, e.g. -3.2e-13 round-off of a characteristic-function engine, is
        used as given and flagged ``negative_otm_price`` when selected, with its count and minimum
        in diagnostics). ``put_prices=None`` synthesizes puts by parity
        P = C - DF (F - K) and sets flag ``puts_from_parity``. Hazard (ERRATA VS-10): parity puts
        amplify call-price noise by 1/K^2 in the put wing (a Heston chain priced by
        characteristic function gave MFIV 0.488 with K < 20); pass directly priced puts when you
        can.
    T : years (> 0), the tenor that annualizes the result.
    F, DF : exogenous forward (> 0) and discount factor (> 0), both required (ERRATA VS-18,
        VS-23): monotonicity in each OTM price holds only at a fixed forward.
    wing_extrapolation : "none" (default; model-free) or "flat_edge_vol" (adds the truncation
        estimate and relabels "Q-model:bs_flat_edge").

    Returns an ``MFIVResult`` with the truncation estimate ([H], flat edge Black vol) and the
    edge-consistent Richardson discretization estimate ([X]) always reported, separately
    (ERRATA HP-20, VS-14). A NaN selected price gives a NaN strip with diagnostics status
    "nan_in_strip" (no raise). Decimal variance per year of T; never var pts (ERRATA VS-13).

    Sources: SPEC_variance_swaps §3.4; SPEC_heston_pq_box_rates §6 A7; catalog HP.C10, VS.C04;
    ERRATA VS-03, VS-10, VS-13, VS-14, VS-16, VS-18, VS-23, HP-09, HP-20; contract §3.2.
    """
    K = _strikes(K)
    C = _prices(call_prices, "call_prices", K.size)
    T = _real(T, "T", lower=0.0, strict=True)
    F = _real(F, "forward F", lower=0.0, strict=True)
    DF = _real(DF, "discount factor DF", lower=0.0, strict=True)
    wing = _wing(wing_extrapolation)
    parity = put_prices is None
    P = C - DF * (F - K) if parity else _prices(put_prices, "put_prices", K.size)
    return _mfiv(K, C, P, T=T, F=F, DF=DF, wing=wing, forward_source="supplied",
                 puts_from_parity=parity)


def model_free_implied_variance(K, call_prices, S, T, r, q=0.0, put_prices=None, *, F=None,
                                DF=None, wing_extrapolation="none"):
    """E^Q[annualized variance] from an option strip — the log-contract /
    VIX-style construction (doc §4.3's assumption-free Q leg). LEGACY dict API
    (positional signature unchanged); it delegates to the one Phase 5
    implementation (``mfiv_from_prices``'s strip core, contract V5):

        sigma_MF^2 = (2/T) SUM_i  DK_i/K_i^2 * e^{rT} * Q(K_i)
                     - (1/T) (F/K0 - 1)^2

    with Q(K) the OUT-OF-THE-MONEY option at K (puts below K0, calls above,
    the average at K0), K0 the largest strike <= forward, and DK_i central
    strike spacing (the full one-sided gap at both ends). Defaults as before:
    F = S e^{-qT} / e^{-rT}, DF = e^{-rT}, and puts synthesized by European
    parity P = C - S e^{-qT} + K e^{-rT} (the verbatim pre-P5 arithmetic,
    used only when F and DF are both None). With F or DF given the parity puts
    use the one (F, DF) pair the strip divides by, P = C - DF (F - K) (F
    defaulting to the carry forward): pre-fix, DF alone mixed e^{-rT} puts
    with a DF-discounted strip (review R1-PM-02). K, call_prices and
    put_prices are ravelled first, as the pre-P5 function did, so column
    vectors (n, 1) work (review R1-PM-04).

    Exact for continuous paths in the continuum limit (for Black-Scholes
    dynamics it returns sigma^2). A finite strip has two signed errors that
    the returned ``result`` reports separately: wing truncation (bias low,
    ``truncation_estimate``) and strike spacing (bias high at O(dK^2),
    ``discretization_estimate``) (ERRATA VS-14, HP-20).

    Phase 5 behaviour changes (CHANGELOG): the label is "Q-model-free" (or
    "Q-model:bs_flat_edge" with ``wing_extrapolation="flat_edge_vol"``); a
    grid that does not bracket F (K[0] <= F <= K[-1]) raises ValueError (it
    silently used K0 = K[0] before, ERRATA HP-09 clarification), including a
    grid entirely below F (it returned a K0 = K[-1] strip before);
    ``implied_variance`` is a Python float.

    Returns dict: implied_variance (decimal, per year of T), implied_vol,
    measure, forward, K0, coverage_lo = K_min/F, coverage_hi = K_max/F,
    n_strikes, note, and ``result`` (the full ``MFIVResult``).

    Sources: SPEC_variance_swaps §3.4; catalog HP.C10, VS.C04; ERRATA VS-03,
    VS-14, VS-16, HP-09, HP-20; contract §3.1 (V5).
    """
    K = _strikes(_legacy_ravel(K))                         # pre-P5 .ravel() semantics (R1-PM-04)
    C = _prices(_legacy_ravel(call_prices), "call_prices", K.size)
    S = _real(S, "spot S", lower=0.0, strict=True)
    T = _real(T, "T", lower=0.0, strict=True)
    r = _real(r, "rate r")
    q = _real(q, "dividend yield q")
    wing = _wing(wing_extrapolation)
    df_r, df_q = np.exp(-r * T), np.exp(-q * T)           # the pre-Phase-5 arithmetic, verbatim
    if F is None:
        F_val, source = float(S * df_q / df_r), "S_exp_carry"
    else:
        F_val, source = _real(F, "forward F", lower=0.0, strict=True), "supplied"
    DF_val = float(df_r) if DF is None else _real(DF, "discount factor DF", lower=0.0, strict=True)
    parity = put_prices is None
    if not parity:
        P = _prices(_legacy_ravel(put_prices), "put_prices", K.size)
    elif F is None and DF is None:
        P = C - S * df_q + K * df_r                         # European parity, as before
    else:
        P = C - DF_val * (F_val - K)       # one (F, DF) pair for puts and strip (R1-PM-02)
    res = _mfiv(K, C, P, T=T, F=F_val, DF=DF_val, wing=wing, forward_source=source,
                puts_from_parity=parity)
    return {
        "implied_variance": res.implied_variance,
        "implied_vol": res.implied_vol,
        "measure": res.measures["implied_variance"][0],
        "forward": res.F,
        "K0": res.K0,
        "coverage_lo": res.coverage_lo,
        "coverage_hi": res.coverage_hi,
        "n_strikes": res.n_strikes,
        "note": _LEGACY_NOTE,
        "result": res,
    }


# ---------------------------------------------------------------------- chain path
@dataclass(frozen=True, kw_only=True, eq=False)
class MFIVTermStructure:
    """MFIV per expiry of one chain snapshot (contract §3.1, §3.3).

    ``tau`` ascending; ``implied_variance`` NaN exactly where ``status`` != "ok" (an extrapolated
    total that is NaN has status "truncation_unavailable", review R1-PM-08; its result's
    ``truncation_reason`` names the edge); ``total_variance`` = implied_variance * tau; ``status``
    codes from ``MFIV_STATUS``; ``results`` the per-expiry ``MFIVResult`` (None for an expiry that
    failed before the strip; kept for "nan_in_strip" and "truncation_unavailable").
    ``measures``: implied_variance and total_variance carry the per-expiry implied-variance label
    (one wing policy per call). ``diagnostics["expiries"]``: per-expiry filter, parity-gate,
    forward and CBOE-walk counts. Arrays read-only, mappings read-only.
    """

    tau: np.ndarray
    implied_variance: np.ndarray
    total_variance: np.ndarray
    status: np.ndarray
    results: tuple
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        tau = _ro(self.tau)
        n = tau.size
        if tau.ndim != 1:
            raise ValueError(f"tau must be 1-D, got shape {tau.shape}")
        for name in ("implied_variance", "total_variance"):
            a = _ro(getattr(self, name))
            if a.shape != (n,):
                raise ValueError(f"{name} must have shape ({n},) like tau, got {a.shape}")
            object.__setattr__(self, name, a)
        status = _ro([str(s) for s in np.asarray(self.status, dtype=object).reshape(-1)], dtype=str)
        if status.shape != (n,):
            raise ValueError(f"status must have shape ({n},) like tau, got {status.shape}")
        results = tuple(self.results)
        if len(results) != n:
            raise ValueError(f"results must hold one entry per expiry ({n}), got {len(results)}")
        object.__setattr__(self, "tau", tau)
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "results", results)
        object.__setattr__(self, "measures", _labels(self.measures))
        object.__setattr__(self, "units", MappingProxyType(dict(self.units)))
        object.__setattr__(self, "diagnostics", _freeze(dict(self.diagnostics)))


def _check_bool(x: Any, name: str) -> bool:
    if not isinstance(x, (bool, np.bool_)):
        raise ValueError(f"{name} must be a bool, got {x!r}")
    return bool(x)


def _check_filters(filters: Any) -> dict[str, Any]:
    if filters is None:
        return {}
    if not isinstance(filters, Mapping):
        raise ValueError(f"filters must be a mapping of filter_quotes keyword arguments (or None), "
                         f"got {type(filters).__name__}")
    out = {}
    for key, value in filters.items():
        if key in _FORCED_FILTER_KEYS:
            raise ValueError(f"filters[{key!r}] is not allowed on the MFIV chain path: "
                             f"{_FORCED_FILTER_KEYS[key]}")
        if key not in _CHAIN_FILTER_KEYS:
            raise ValueError(f"filters: unknown key {key!r}; allowed keys are {_CHAIN_FILTER_KEYS}")
        out[key] = (_real(value, "filters['min_price']", lower=0.0) if key == "min_price"
                    else _check_bool(value, f"filters[{key!r}]"))
    return out


def _check_stop(x: Any) -> int:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, numbers.Integral) or int(x) < 1:
        raise ValueError(f"zero_bid_stop must be an integer >= 1 (consecutive zero bids that end "
                         f"a wing), got {x!r}")
    return int(x)


def _check_forward_arg(forward: Any) -> str | float:
    if isinstance(forward, str):
        if forward not in FORWARD_SOURCES:
            raise ValueError(f"forward must be one of {FORWARD_SOURCES} or a positive float, got "
                             f"{forward!r}")
        return forward
    try:
        return _real(forward, "forward", lower=0.0, strict=True)
    except ValueError as exc:
        raise ValueError(f"forward must be one of {FORWARD_SOURCES} or a positive finite float "
                         f"(single-expiry calls only): {exc}") from None


def _constant(values: np.ndarray, what: str, tau: float) -> float:
    v = float(values[0])
    if not np.all(values == v):
        raise ValueError(f"snapshot {what} must be constant within an expiry (tau={tau!r}): got "
                         f"values from {float(values.min())!r} to {float(values.max())!r}")
    return v


def _walk(order: np.ndarray, mids: np.ndarray, bids: np.ndarray, stop: int
          ) -> tuple[list[int], int, int, int]:
    """CBOE zero-bid walk over one wing (``order`` = strike indices moving out from K0): returns
    (kept indices, n zero-bid excluded, n truncated beyond the stop, n without an OTM quote)."""
    kept: list[int] = []
    n_zero = n_trunc = n_none = 0
    run = 0
    stopped = False
    for j in order:
        if not math.isfinite(mids[j]):
            n_none += 1
            continue
        if stopped:
            n_trunc += 1
            continue
        if bids[j] <= 0.0:
            n_zero += 1
            run += 1
            if run >= stop:
                stopped = True
            continue
        run = 0
        kept.append(int(j))
    return kept, n_zero, n_trunc, n_none


def mfiv_term_structure(snapshot, *, taus=None, forward="snapshot", filters=None, zero_bid_stop=2,
                        wing_extrapolation="none", allow_american=False, parity_gate="flag",
                        parity_k=1.0, max_rel_spread=None) -> MFIVTermStructure:
    """MFIV per expiry of an ``OptionChainSnapshot`` [M] (contract §3.3, normative order V7).

    1. An American snapshot raises unless ``allow_american=True`` (then flag
       ``american_quotes_european_strip``).
    2. ``filter_quotes(drop_zero_bid=False, max_rel_spread=None, **filters)``: the missing,
       crossed and mid-outside rules (and ``min_price`` if set). The spread rule is OFF here: at
       bid = 0 it reads ask > 0.25 ask (default 0.5), so it would delete every zero-bid row
       before the CBOE walk. ``filters`` may set drop_missing, drop_crossed, drop_mid_outside,
       min_price; drop_zero_bid or max_rel_spread inside it raises ValueError naming the key.
    3. Put-call parity gate per expiry on the step-2 survivors with
       ``dlab.exposure.quality.parity_quality(..., forward="chain", k=parity_k, floor_rel=1e-6)``
       (tol = max(1e-6 S, k sum of half-spreads); residual C - P - DF (F - K) with the snapshot
       forward; its VS-18 warning is passed through). ``parity_gate``: "flag" reports only
       (default), "drop" removes both legs at every breaching strike, "raise" gives the expiry
       status "parity_breach". American quotes are never breaches (flag
       ``parity_gate_not_applicable_american``).
    4. Forward per expiry: "snapshot" (supplied F, else S e^{(r-q) tau}; ERRATA VS-23),
       "parity" (OLS fit ``parity_forward`` on the expiry's surviving rows; a fit that is not
       "ok" gives status "forward_unavailable"; the fitted DF goes to diagnostics only) or a
       float (single-expiry calls only). DF = the snapshot's e^{-r tau}.
    5. K0 = the largest strike <= F among strikes with a finite mid; OTM side per strike; at K0
       both legs (the available mid alone, flag ``k0_one_sided``, if one is missing).
    6. CBOE zero-bid walk: moving out from K0 over each wing's OTM quotes in strike order,
       zero-bid strikes are excluded and after ``zero_bid_stop`` consecutive zero bids everything
       further out is excluded (strikes without an OTM quote are skipped and counted; the K0
       legs are not walked: CBOE always uses both).
    7. Optional spread rule ``max_rel_spread`` (default None = off; CBOE has none) on the
       surviving wing quotes (all have bid > 0): ask - bid > max_rel_spread (bid + ask)/2 drops
       the strike. The K0 legs are exempt (flag ``k0_wide_spread`` if they would fail).
    8. Strip (``mfiv_from_prices`` core) on the survivors, both legs of each strike passed.

    A failing expiry (not bracketed, < 5 strikes, no quotes, parity breach under "raise", parity
    forward unavailable, a NaN selected price, or a NaN truncation estimate under
    ``wing_extrapolation="flat_edge_vol"``: "truncation_unavailable") gets NaN and its status; the
    call does not raise (sweep rule). Invalid
    arguments raise ValueError naming them. Open interest is not filtered (no OI field; VS.C06).

    Sources: SPEC_variance_swaps §3.4, §6.3, §9 (parity data-quality gate); catalog VS.C04,
    VS.C06, HP.C10; ERRATA VS-18, VS-23, ME-15, HP-09; contract §3.3 (V7), §14 #30.
    """
    from .data.schemas import OptionChainSnapshot

    if not isinstance(snapshot, OptionChainSnapshot):
        raise ValueError(f"snapshot must be an OptionChainSnapshot, got {type(snapshot).__name__}")
    allow_american = _check_bool(allow_american, "allow_american")
    wing = _wing(wing_extrapolation)
    if not (isinstance(parity_gate, str) and parity_gate in PARITY_GATES):
        raise ValueError(f"parity_gate must be one of {PARITY_GATES}, got {parity_gate!r}")
    parity_k = _real(parity_k, "parity_k", lower=0.0)
    stop = _check_stop(zero_bid_stop)
    if max_rel_spread is not None:
        max_rel_spread = _real(max_rel_spread, "max_rel_spread", lower=0.0)
    flt = _check_filters(filters)
    fwd = _check_forward_arg(forward)
    american = snapshot.style == "american"
    if american and not allow_american:
        raise ValueError("snapshot style is american: the MFIV strip assumes European options "
                         "(early-exercise premia bias it); pass allow_american=True to strip the "
                         "quotes anyway (flag american_quotes_european_strip)")

    expiries = snapshot.expiries
    if taus is None:
        sel_taus = expiries
    else:
        try:
            t = np.array(taus, dtype=float, copy=True).reshape(-1)
        except (TypeError, ValueError):
            raise ValueError(f"taus must be expiries (years) of the snapshot, got {taus!r}") from None
        if t.size == 0 or np.unique(t).size != t.size:
            raise ValueError("taus must be a non-empty list of distinct expiries of the snapshot")
        missing = t[~np.isin(t, expiries)]
        if missing.size:
            raise ValueError(f"taus {missing.tolist()} are not expiries of the snapshot (exact "
                             f"match required; expiries: {expiries.tolist()})")
        sel_taus = np.sort(t)
    if not isinstance(fwd, str) and sel_taus.size != 1:
        raise ValueError(f"forward as a float applies to single-expiry calls only ({sel_taus.size} "
                         "expiries selected): use 'snapshot' or 'parity', or select one tau")

    fq = snapshot.filter_quotes(drop_zero_bid=False, max_rel_spread=None, **flt)
    filt, keep = fq.snapshot, fq.keep
    pq_fn = None
    base_flags = ["american_quotes_european_strip"] if american else []

    statuses, ivs, results, exp_diags = [], [], [], []
    for tau in sel_taus.tolist():
        rows_all = snapshot.tau == tau
        d: dict[str, Any] = {
            "tau": tau,
            "filter_n_in": int(rows_all.sum()),
            "filter_n_out": int((rows_all & keep).sum()),
            "filter_counts": {rule: int((flag & rows_all).sum()) for rule, flag in fq.flags.items()},
            "parity_n_pairs": 0, "parity_n_breach": 0, "parity_n_dropped": 0,
            "parity_max_abs": math.nan, "parity_status_counts": {}, "parity_warnings": [],
            "n_zero_bid_excluded": {"put": 0, "call": 0},
            "n_truncated_beyond_stop": {"put": 0, "call": 0},
            "n_no_otm_quote": {"put": 0, "call": 0},
            "n_wide_spread_excluded": 0,
        }
        flags = list(base_flags)
        status, res = "ok", None
        rows = filt.tau == tau
        if not rows.any():
            status = "no_quotes"
        else:
            if pq_fn is None:
                from .exposure.quality import parity_quality as pq_fn
            pq = pq_fn(filt, k=parity_k, floor_rel=1e-6, mask=rows, forward="chain")
            d.update(parity_n_pairs=int(pq.n_pairs), parity_n_breach=int(pq.n_breach),
                     parity_max_abs=float(pq.max_abs),
                     parity_status_counts=dict(pq.diagnostics["status_counts"]),
                     parity_warnings=list(pq.diagnostics["warnings"]))
            if american:
                flags.append("parity_gate_not_applicable_american")
            if parity_gate == "raise" and pq.n_breach > 0:
                status = "parity_breach"
            elif parity_gate == "drop" and pq.n_breach > 0:
                bad_K = np.unique(np.asarray(pq.K)[np.asarray(pq.breach, dtype=bool)])
                rows = rows & ~np.isin(filt.K, bad_K)
                d["parity_n_dropped"] = int(bad_K.size)
        if status == "ok":
            status, res = _chain_expiry(filt, rows, tau, fwd, wing, stop, max_rel_spread,
                                        allow_american, d, flags)
        d["status"] = status
        d["flags"] = flags
        statuses.append(status)
        ivs.append(res.implied_variance if (res is not None and status == "ok") else math.nan)
        results.append(res if status in ("ok", "nan_in_strip", "truncation_unavailable") else None)
        exp_diags.append(d)

    label = FLAT_EDGE if wing == "flat_edge_vol" else MODEL_FREE
    iv = np.asarray(ivs, dtype=float)
    diagnostics = {
        "expiries": exp_diags,
        "forward": fwd if isinstance(fwd, str) else "float",
        "filters": {"drop_zero_bid": False, "max_rel_spread": None, **flt},
        "filter_diagnostics": {k: fq.diagnostics[k] for k in ("n_in", "n_out", "n_removed")},
        "parity_gate": parity_gate, "parity_k": parity_k, "zero_bid_stop": stop,
        "max_rel_spread": max_rel_spread, "wing_extrapolation": wing, "style": snapshot.style,
        "status_counts": {s: statuses.count(s) for s in MFIV_STATUS if s in statuses},
        "order": ("filter_quotes (spread rule off)", "parity gate", "forward", "K0 / OTM",
                  "CBOE zero-bid walk", "spread rule on bid > 0 rows", "strip"),
    }
    return MFIVTermStructure(
        tau=sel_taus, implied_variance=iv, total_variance=iv * sel_taus,
        status=np.array(statuses, dtype=str), results=tuple(results),
        measures={"implied_variance": (label,), "total_variance": (label,)}, units=_TS_UNITS,
        diagnostics=diagnostics)


def _chain_expiry(filt, rows: np.ndarray, tau: float, fwd: str | float, wing: str, stop: int,
                  max_rel_spread: float | None, allow_american: bool, d: dict[str, Any],
                  flags: list[str]) -> tuple[str, MFIVResult | None]:
    """Steps 4-8 of the chain path for one expiry (``rows``: its surviving rows)."""
    if not rows.any():
        return "no_quotes", None
    DF = _constant(filt.discount_factor()[rows], "discount factor e^{-r tau}", tau)
    if fwd == "snapshot":
        F = _constant(filt.forward()[rows], "forward (supplied F or S e^{(r-q) tau})", tau)
        source = "snapshot"
    elif fwd == "parity":
        fit = filt.parity_forward(mask=rows, allow_american=allow_american)
        e = int(np.flatnonzero(fit.tau == tau)[0])
        d["parity_fit_status"] = str(fit.status[e])
        d["parity_fit_DF"] = float(fit.DF[e])
        d["parity_fit_F"] = float(fit.F[e])
        d["parity_fit_n_pairs"] = int(fit.n_pairs[e])
        if fit.status[e] != "ok":
            return "forward_unavailable", None
        F, source = float(fit.F[e]), "parity"
    else:
        F, source = float(fwd), "float"
    d["F"], d["DF"], d["forward_source"] = F, DF, source

    idx = np.flatnonzero(rows)
    ks = np.unique(filt.K[idx])
    legs = {right: {f: np.full(ks.size, np.nan) for f in ("mid", "bid", "ask")}
            for right in ("call", "put")}
    pos = np.searchsorted(ks, filt.K[idx])
    for j, i in zip(pos.tolist(), idx.tolist()):
        leg = legs[str(filt.right[i])]
        leg["mid"][j], leg["bid"][j], leg["ask"][j] = filt.mid[i], filt.bid[i], filt.ask[i]
    cm, pm = legs["call"]["mid"], legs["put"]["mid"]
    avail = np.isfinite(cm) | np.isfinite(pm)
    below = np.flatnonzero(avail & (ks <= F))
    if below.size == 0:
        return "forward_not_bracketed", None
    i0 = int(below[-1])
    d["K0"] = float(ks[i0])

    put_kept, nz_p, nt_p, nn_p = _walk(np.arange(i0 - 1, -1, -1), pm, legs["put"]["bid"], stop)
    call_kept, nz_c, nt_c, nn_c = _walk(np.arange(i0 + 1, ks.size), cm, legs["call"]["bid"], stop)
    d["n_zero_bid_excluded"] = {"put": nz_p, "call": nz_c}
    d["n_truncated_beyond_stop"] = {"put": nt_p, "call": nt_c}
    d["n_no_otm_quote"] = {"put": nn_p, "call": nn_c}
    if np.any(legs["call"]["bid"][i0] <= 0.0) or np.any(legs["put"]["bid"][i0] <= 0.0):
        flags.append("k0_zero_bid")

    if max_rel_spread is not None:
        def wide(right: str, j: int) -> bool:
            b, a = legs[right]["bid"][j], legs[right]["ask"][j]
            return bool(b > 0.0 and (a - b) > max_rel_spread * 0.5 * (b + a))

        n_put, n_call = len(put_kept), len(call_kept)
        put_kept = [j for j in put_kept if not wide("put", j)]
        call_kept = [j for j in call_kept if not wide("call", j)]
        d["n_wide_spread_excluded"] = (n_put - len(put_kept)) + (n_call - len(call_kept))
        if wide("call", i0) or wide("put", i0):
            flags.append("k0_wide_spread")

    sel = np.array(sorted(put_kept + [i0] + call_kept), dtype=np.intp)
    K = ks[sel]
    d["n_strikes"] = int(K.size)
    if K[-1] < F:
        return "forward_not_bracketed", None
    if K.size < _MIN_STRIKES:
        return "too_few_strikes", None
    res = _mfiv(K, cm[sel], pm[sel], T=float(tau), F=F, DF=DF, wing=wing, forward_source=source,
                puts_from_parity=False, one_sided_k0=True, extra_flags=tuple(flags),
                extra_diag={k: v for k, v in d.items() if k not in ("tau",)})
    flags[:] = list(res.diagnostics["flags"])
    return str(res.diagnostics["status"]), res


def interpolate_total_variance(term, tau_target) -> float:
    """Linear interpolation in total variance between the two expiries around ``tau_target`` [X]:

        sigma^2_t tau_t = w1 sigma1^2 tau1 + w2 sigma2^2 tau2,  w1 = (tau2 - tau_t)/(tau2 - tau1),
        w2 = 1 - w1;  returns sigma^2_t (decimal variance per year of tau_t)

    (the CBOE 30-day step before its N_365/N_30 scaling). ``tau_target`` on an expiry returns
    that expiry's variance. Outside [tau_min, tau_max] raises ValueError (no extrapolation); an
    expiry it needs that is not "ok" (or not finite) raises ValueError naming its status. The
    result is a Python float carrying the term structure's implied-variance label
    (``term.measures["implied_variance"]``).

    Sources: Cboe VIX white paper (interpolation of T sigma^2); SPEC_heston_pq_box_rates §6 A7;
    contract §3.1, §14 #9.
    """
    if not isinstance(term, MFIVTermStructure):
        raise ValueError(f"term must be an MFIVTermStructure, got {type(term).__name__}")
    t = _real(tau_target, "tau_target", lower=0.0, strict=True)
    taus = term.tau
    if taus.size == 0 or not (taus[0] <= t <= taus[-1]):
        raise ValueError(f"tau_target={t!r} is outside the term structure's expiries "
                         f"[{float(taus[0]) if taus.size else math.nan!r}, "
                         f"{float(taus[-1]) if taus.size else math.nan!r}]: extrapolation is not "
                         "supported")

    def value(i: int) -> float:
        v = float(term.implied_variance[i])
        if term.status[i] != "ok" or not math.isfinite(v):
            raise ValueError(f"expiry tau={float(taus[i])!r} has status {str(term.status[i])!r} "
                             f"(implied variance {v!r}); it cannot be used for interpolation")
        return v

    exact = np.flatnonzero(taus == t)
    if exact.size:
        return value(int(exact[0]))
    j = int(np.searchsorted(taus, t))                 # taus[j - 1] < t < taus[j]
    t1, t2 = float(taus[j - 1]), float(taus[j])
    v1, v2 = value(j - 1), value(j)
    w1 = (t2 - t) / (t2 - t1)
    return float((w1 * v1 * t1 + (1.0 - w1) * v2 * t2) / t)


# ---------------------------------------------------------------------- continuous quadrature
@dataclass(frozen=True, kw_only=True, eq=False)
class QuadratureVariance:
    """Continuous log-contract variance by quadrature (``log_contract_variance``): ``variance``
    (decimal per year of T), ``abserr`` (quad error bound, same unit), ``measure`` (the caller's
    Q label of the prices), ``units``, ``diagnostics`` (the two raw integrals, evaluation counts,
    quad messages)."""

    variance: float
    abserr: float
    measure: str
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "measure", validate_measure(self.measure))
        object.__setattr__(self, "units", MappingProxyType(dict(self.units)))
        object.__setattr__(self, "diagnostics", _freeze(dict(self.diagnostics)))


def log_contract_variance(otm_price, *, F, T, DF, measure, epsabs=1e-14, epsrel=1e-12
                          ) -> QuadratureVariance:
    """Continuous model-free (log-contract) variance by adaptive quadrature [M] (catalog VS.C05):

        sigma^2 = (2/(T DF)) [ int_0^F P(K)/K^2 dK + int_F^inf C(K)/K^2 dK ]

    ``otm_price(K)`` returns the present-value OTM price at strike K (the put below F, the call
    above; a float or a one-element array; a non-finite value raises ValueError naming
    ``otm_price``). F, T, DF > 0 finite. ``measure`` is the caller's risk-neutral label of those
    prices ("Q", "Q-model-free" or "Q-model:<id>"; anything else raises). The target is the
    continuous quadratic variation (ERRATA VS-02: P, C are present-value prices that 1/DF carries
    forward); it equals E^Q[(1/T) int sigma^2 dt] only for continuous paths (with Merton jumps it
    gives sigma^2 + 2 lam (m - 1 - mu_J), ERRATA VS-09). The cross-check of the discrete strip on
    model prices; market-quote smiles wait for ``vol.surface`` (P7).

    Sources: SPEC_variance_swaps §3.3, §6.3; catalog VS.C05; ERRATA VS-02, VS-09; contract §3.1.
    """
    if not callable(otm_price):
        raise ValueError(f"otm_price must be a callable K -> present-value OTM price, got "
                         f"{type(otm_price).__name__}")
    F = _real(F, "forward F", lower=0.0, strict=True)
    T = _real(T, "T", lower=0.0, strict=True)
    DF = _real(DF, "discount factor DF", lower=0.0, strict=True)
    label = validate_measure(measure)
    if not (label in ("Q", MODEL_FREE) or label.startswith("Q-model:")):
        raise ValueError(f"measure must be a risk-neutral label of the prices ('Q', "
                         f"'Q-model-free' or 'Q-model:<id>'), got {label!r}")
    epsabs = _real(epsabs, "epsabs", lower=0.0)
    epsrel = _real(epsrel, "epsrel", lower=0.0, strict=True)

    def f(k: float) -> float:
        a = np.asarray(otm_price(k), dtype=float)
        if a.size != 1:
            raise ValueError(f"otm_price must return one price per strike, got shape {a.shape} "
                             f"at K={k!r}")
        v = float(a.reshape(-1)[0])
        if not math.isfinite(v):
            raise ValueError(f"otm_price returned a non-finite price {v!r} at K={k!r}")
        return v / (k * k)

    put, e_put, n_put, m_put = _quad(f, 0.0, F, epsabs=epsabs, epsrel=epsrel, limit=500)
    call, e_call, n_call, m_call = _quad(f, F, math.inf, epsabs=epsabs, epsrel=epsrel, limit=500)
    g = 2.0 / (T * DF)
    return QuadratureVariance(
        variance=float(g * (put + call)), abserr=float(g * (e_put + e_call)), measure=label,
        units={"variance": "decimal variance per year of T", "abserr": "decimal variance per "
               "year of T (quad error bound)"},
        diagnostics={"put_integral": put, "call_integral": call, "put_abserr": e_put,
                     "call_abserr": e_call, "neval": {"put": n_put, "call": n_call},
                     "quad_messages": {k: v for k, v in (("put", m_put), ("call", m_call)) if v},
                     "F": F, "T": T, "DF": DF, "epsabs": epsabs, "epsrel": epsrel,
                     "equation": "(2/(T DF)) [int_0^F P/K^2 dK + int_F^inf C/K^2 dK]",
                     "target": "continuous quadratic variation (exact only without jumps; VS-02)"})


# ---------------------------------------------------------------------- Algorithm E
@dataclass(frozen=True, kw_only=True, eq=False)
class AlgorithmEResult:
    """Algorithm E on one expiry (``algorithm_e``): Breeden-Litzenberger density at the interior
    strikes (``strikes`` = ``x``), its mass and mean vs ``forward``, the ``MFIVResult``, the
    lognormal P-forecast density, the fear ratio q/p and the SDF e^{-rT} q/p. Mixed labels
    (``measures``, no ``measure``); arrays read-only."""

    strikes: np.ndarray
    q_density: np.ndarray
    bl_mass: float
    bl_mean: float
    forward: float
    mfiv: MFIVResult
    x: np.ndarray
    p_density: np.ndarray
    fear_ratio: np.ndarray
    sdf: np.ndarray
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        for name in ("strikes", "q_density", "x", "p_density", "fear_ratio", "sdf"):
            object.__setattr__(self, name, _ro(getattr(self, name)))
        object.__setattr__(self, "measures", _labels(self.measures))
        object.__setattr__(self, "units", MappingProxyType(dict(self.units)))
        object.__setattr__(self, "diagnostics", _freeze(dict(self.diagnostics)))


def algorithm_e(K, call_prices, *, S, T, r, q=0.0, mu_p, sigma_p, put_prices=None, F=None
                ) -> AlgorithmEResult:
    """Algorithm E: the measures pipeline on one expiry of a call strip [M] (DO.C19):
    ``q_density_from_calls`` (q(K) = e^{rT} d2C/dK2: mass, mean vs forward) ->
    ``mfiv_from_prices`` (F = the supplied forward, else S e^{(r-q)T}; DF = e^{-rT}; puts by
    parity unless given) -> ``p_density_lognormal(x, S, T, mu_p, sigma_p)`` at the BL strikes ->
    ``fear_ratio`` (q/p and the SDF e^{-rT} q/p).

    ``mu_p`` (price drift, decimal per year) and ``sigma_p`` (> 0) are the user's P-forecast
    inputs, required with no default (the P leg is an assumption: the P density is labelled
    "P-forecast:lognormal", the fear ratio and SDF ("Q", "P-forecast:lognormal")). S > 0, T > 0,
    r, q finite; F > 0 if given. The density needs a dense strip (it is a second difference);
    the MFIV needs >= 5 strikes bracketing F. Identification (doc §7.1): the fear ratio is the
    one implied BY the supplied p; change mu_p and it moves.

    Sources: SPEC_DEFINED_OUTCOME_STRUCTURES §6.5 (Algorithm E); catalog DO.C19; docs/
    p-vs-q-measures.md §3.1, §7.1; contract §3.1, §0.5.
    """
    S = _real(S, "spot S", lower=0.0, strict=True)
    T = _real(T, "T", lower=0.0, strict=True)
    r = _real(r, "rate r")
    q = _real(q, "dividend yield q")
    mu_p = _real(mu_p, "mu_p")
    sigma_p = _real(sigma_p, "sigma_p", lower=0.0, strict=True)
    if F is None:
        F_val, source = S * math.exp((r - q) * T), "S_exp_carry"
    else:
        F_val, source = _real(F, "forward F", lower=0.0, strict=True), "supplied"
    DF = math.exp(-r * T)
    Ka = _strikes(K)
    C = _prices(call_prices, "call_prices", Ka.size)
    parity = put_prices is None
    P = C - DF * (F_val - Ka) if parity else _prices(put_prices, "put_prices", Ka.size)
    mf = _mfiv(Ka, C, P, T=T, F=F_val, DF=DF, wing="none", forward_source=source,
               puts_from_parity=parity)
    bl = q_density_from_calls(Ka, C, T, r, S=S, q=q)
    x = np.asarray(bl["strikes"], dtype=float)
    qd = np.asarray(bl["density"], dtype=float)
    pd = p_density_lognormal(x, S, T, mu_p, sigma_p)
    fr = fear_ratio(x, qd, pd, T=T, r=r)
    mfiv_labels = tuple(dict.fromkeys(lab for labs in mf.measures.values() for lab in labs))
    measures = {"q_density": ("Q",), "bl_mass": ("Q",), "bl_mean": ("Q",), "mfiv": mfiv_labels,
                "p_density": ("P-forecast:lognormal",),
                "fear_ratio": ("Q", "P-forecast:lognormal"), "sdf": ("Q", "P-forecast:lognormal")}
    units = {
        "strikes": "currency (interior strikes K[1:-1] where the BL density is defined)",
        "q_density": "probability density per currency unit of S_T",
        "bl_mass": "dimensionless (trapezoid integral of q; ~1 on a covering strip)",
        "bl_mean": "currency (trapezoid E^Q[S_T]; ~forward on a covering strip)",
        "forward": "currency (the forward used by the MFIV: supplied F or S e^{(r-q)T})",
        "mfiv": "MFIVResult (see its units)",
        "x": "currency (states S_T = the BL strikes)",
        "p_density": "probability density per currency unit of S_T",
        "fear_ratio": "dimensionless (q/p; NaN where p is negligible)",
        "sdf": "dimensionless per unit P-probability (e^{-rT} q/p)",
    }
    diagnostics = {
        "ep_expectation_check": fr["ep_expectation_check"],
        "min_density": bl["min_density"],
        "n_negative_density": int(np.sum(qd < 0.0)),
        "bl_forward_from_S": bl["forward"],
        "forward_source": source,
        "mu_p": mu_p, "sigma_p": sigma_p,
        "mfiv_status": mf.diagnostics["status"],
        "note": ("the P density is the user's assumption (P-forecast); the fear ratio is the one "
                 "implied by that p (joint unidentifiability, doc §7.1)"),
    }
    return AlgorithmEResult(
        strikes=x, q_density=qd, bl_mass=float(bl["mass"]), bl_mean=float(bl["mean"]),
        forward=float(F_val), mfiv=mf, x=x, p_density=pd, fear_ratio=fr["radon_nikodym"],
        sdf=fr["sdf"], measures=measures, units=units, diagnostics=diagnostics)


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
