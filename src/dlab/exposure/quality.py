"""Put-call parity quality of an option chain: a mark-quality diagnostic on matched European pairs.

Purpose
    Flag bad marks, unhandled dividends / carry and early-exercise premia by checking European
    put-call parity on every matched (tau, K) call/put pair of an ``OptionChainSnapshot``
    (SPEC_black_scholes_1973 §3.6 "parity diagnostic", v2 §6.2; catalog BS.C15, ME.C12 B16 parity
    only). It is a data-quality check, not a pricer: nothing here is fitted or priced.

Equations (per matched pair at (tau, K); C, P the call / put mids; r, q the chain's per-row,
exogenous continuous rate and yield; S the chain spot)
    forward="carry" (default; ``chain.F`` is ignored):
        eps = C - P - (S e^{-q tau} - K e^{-r tau})                  (BS 1973 eq. 25 with carry)
    forward="chain":
        eps = C - P - DF (F - K),  DF = e^{-r tau},  F = chain.forward()  (VS-23: supplied F, else
        the S e^{(r-q) tau} fallback). If F is parity-implied from the same quotes the check is
        tautological (ERRATA VS-18); the result records that warning.
    Tolerance (the half-width of the executable synthetic-forward band; BS v2 §6.2 / §7 #3):
        tol = max(floor_rel S, k (hs_C + hs_P)),  hs = (ask - bid)/2 per leg;
        tol = floor_rel S when a bid or ask is NaN ("spread_unavailable"); NaN for crossed and
        missing pairs (no band).
    breach = |eps| > tol, evaluated only for pairs that are not missing, american or crossed.
    Per expiry (the evaluated pairs of that tau): mean eps and the OLS line eps = a + b K
    (centred strikes for conditioning; a is the value at K = 0). A wrong q shows up as an
    intercept a = -S (1 - e^{-q tau}) with b = 0; a wrong r as a slope b = e^{-r' tau} - e^{-r tau}.
    a, b are NaN with fewer than 2 evaluated strikes (``expiry_n`` says how many).

Status (one label per pair; precedence high -> low)
    missing            a NaN mid in either leg, or legs whose r or q differ (exact equality of the
                       chain's per-row values; listed in ``diagnostics["rq_mismatch"]``), or, with
                       forward="chain", legs whose forward() differs (``diagnostics["f_mismatch"]``)
    american           the chain style is American: parity is only a bracket there (ERRATA ME-09,
                       MS-28); the dividend-adjusted bracket belongs to Phase 5. Never a breach.
    crossed            bid > ask in either leg (no band)
    spread_unavailable NaN bid or ask in either leg (mids supplied): tol = the floor. Evaluated, so
                       ``breach`` may be True while the status stays "spread_unavailable".
    breach             |eps| > tol
    ok                 |eps| <= tol
    Counts: n_pairs = every matched pair (NaN mids included); n_breach = sum(breach);
    n_american = #american; n_excluded = #missing + #crossed (data-quality exclusions), so
    n_pairs = n_evaluated + n_american + n_excluded. ``diagnostics["status_counts"]`` has all six.
    max_abs / median_abs are taken over the evaluated pairs only (an explicit mask; the count left
    out is ``diagnostics["n_summary_excluded"]``); NaN when no pair is evaluated.

Units
    eps, tol, mids, K, max_abs, median_abs, expiry intercept / mean: currency per unit of underlying
    (option premium per share); tau, expiry_tau: years (the chain's ACT/365F year fractions); r, q:
    continuously compounded annual decimals; df and expiry_slope: dimensionless. ``units`` states
    every field.

Measure label
    "traded": the residual is built from traded quotes and exogenous inputs (owner question §14 #8;
    alternative "Q-model-free"). Nothing here is a model value.

Pairing
    ``chain.matched_pairs(mask, finite_only=False)`` (dlab.data.schemas; the one pairing code):
    pairs at equal (tau, K), sorted by (tau, K), NaN mids included so they can be counted.

Sources: SPEC_black_scholes_1973 §3.6 (parity residual), §6.4; SPEC_black_scholes_1973_v2 §6.2
    (mark-quality algorithm, American exclusion, "report q used"), §7 #3 (tol = max(abs_floor,
    k x spread)); SPEC_MERTON_1973_RATIONAL_OPTION_PRICING B16 (parity, European only); catalog
    BS.C15, ME.C12 (parity only); Phase 3 interface contract §5; ERRATA ME-15 (carry in the parity
    residual), VS-18 (parity-implied F is tautological), VS-23 (F as a chain input with the
    S e^{(r-q) tau} fallback), GP-17 (relative tolerance 1e-12 (S + K max(tau, 1)) for exact
    model pairs), ME-09 / MS-28 (American bounds need carry terms: not checked here).

Limitations
    * American chains are not checked at all (status "american"); the dividend-adjusted American
      bracket (ME-09, MS-28) is Phase 5 work.
    * Continuous r and q per row only; discrete dividends must come in through a supplied F
      (forward="chain"), which then must be exogenous to be a real check (VS-18).
    * The spread tolerance is the executable band of the quotes, not a calibrated desk threshold
      (spec §7: tolerance calibration on real tickets is unresolved); ``k`` and ``floor_rel``
      are the knobs.
    * The per-expiry OLS is unweighted and needs >= 2 evaluated strikes; it describes the residual
      pattern, it is not a forward fit (``OptionChainSnapshot.parity_forward`` is).
    * Expiries are grouped by exact equality of tau (the chain schema's rule).
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

from ..core.result import validate_measure
from ..data.schemas import OptionChainSnapshot

__all__ = ["QUALITY_STATUS", "ParityQuality", "parity_quality"]

#: per-pair status labels, in display order (precedence is described in the module docstring)
QUALITY_STATUS = ("ok", "breach", "american", "spread_unavailable", "crossed", "missing")

_FORWARDS = ("carry", "chain")
_VS18_WARNING = ("forward='chain': if F is parity-implied from the same quotes, the check is "
                 "tautological (VS-18); pass an exogenous forward for a real check")

_ARRAY_FIELDS = ("tau", "K", "call_mid", "put_mid", "residual", "tol", "r", "q", "df", "status",
                 "breach", "expiry_tau", "expiry_mean_residual", "expiry_intercept",
                 "expiry_slope", "expiry_n")


def _units(forward: str) -> Mapping[str, str]:
    px = "currency per unit of underlying (option premium per share)"
    eq = ("C - P - (S e^{-q tau} - K e^{-r tau})" if forward == "carry"
          else "C - P - DF (F - K), F = chain.forward(), DF = e^{-r tau}")
    return MappingProxyType({
        "tau": "years to expiry (the chain's ACT/365F year fraction)",
        "K": "currency per unit of underlying (strike)",
        "call_mid": f"{px}: call mid (traded quote)",
        "put_mid": f"{px}: put mid (traded quote)",
        "residual": f"{px}: parity residual eps = {eq}",
        "tol": f"{px}: max(floor_rel*S, k*(hs_C + hs_P)), hs = (ask - bid)/2; the floor when a "
               "bid/ask is NaN; NaN for crossed and missing pairs",
        "r": "continuously compounded annual decimal (the chain's per-row r; NaN on a leg "
             "mismatch)",
        "q": "continuously compounded annual decimal (the chain's per-row q, i.e. the q used; NaN "
             "on a leg mismatch)",
        "df": "dimensionless discount factor e^{-r tau}",
        "status": f"str, one of {QUALITY_STATUS}",
        "breach": "bool: |residual| > tol on evaluated pairs (not missing, american or crossed)",
        "n_pairs": "count of matched call/put pairs (NaN mids included)",
        "n_breach": "count of pairs with breach = True",
        "n_american": "count of pairs with status 'american' (not checked)",
        "n_excluded": "count of pairs excluded for data quality (status 'missing' or 'crossed')",
        "max_abs": f"{px}: max |residual| over the evaluated pairs (NaN if none)",
        "median_abs": f"{px}: median |residual| over the evaluated pairs (NaN if none)",
        "expiry_tau": "years to expiry (sorted unique tau of the matched pairs)",
        "expiry_mean_residual": f"{px}: mean residual of the evaluated pairs of the expiry",
        "expiry_intercept": f"{px}: OLS intercept a in eps = a + b K (eps at K = 0); NaN with "
                            "< 2 evaluated strikes",
        "expiry_slope": "dimensionless (currency per unit of strike): OLS slope b in "
                        "eps = a + b K; NaN with < 2 evaluated strikes",
        "expiry_n": "count of evaluated pairs of the expiry (int64)",
    })


@dataclass(frozen=True)
class ParityQuality:
    """Result of ``parity_quality`` (see the module docstring for equations and statuses).

    Per matched pair (arrays, read-only, sorted by (tau, K)): ``tau, K, call_mid, put_mid,
    residual, tol, r, q, df, status, breach``. Summary: ``n_pairs, n_breach, n_american,
    n_excluded`` (int), ``max_abs, median_abs`` (float, evaluated pairs only). Per expiry:
    ``expiry_tau, expiry_mean_residual, expiry_intercept, expiry_slope, expiry_n``.
    ``forward_source`` is "carry" (S e^{(r-q) tau} from the exogenous r, q) or "chain".
    ``diagnostics``: call_idx / put_idx (chain rows of each pair), status_counts, n_evaluated,
    n_summary_excluded, rq_mismatch, f_mismatch, warnings and the parameters used.
    """

    tau: np.ndarray
    K: np.ndarray
    call_mid: np.ndarray
    put_mid: np.ndarray
    residual: np.ndarray
    tol: np.ndarray
    r: np.ndarray
    q: np.ndarray
    df: np.ndarray
    status: np.ndarray
    breach: np.ndarray
    n_pairs: int
    n_breach: int
    n_american: int
    n_excluded: int
    max_abs: float
    median_abs: float
    expiry_tau: np.ndarray
    expiry_mean_residual: np.ndarray
    expiry_intercept: np.ndarray
    expiry_slope: np.ndarray
    expiry_n: np.ndarray
    forward_source: str
    units: Mapping[str, str]
    diagnostics: dict
    measure: str = "traded"

    def __post_init__(self) -> None:
        object.__setattr__(self, "measure", validate_measure(self.measure))
        if self.forward_source not in _FORWARDS:
            raise ValueError(f"forward_source must be one of {_FORWARDS}, got "
                             f"{self.forward_source!r}")
        if not isinstance(self.units, Mapping):
            raise ValueError("units must be a mapping of field -> unit text")
        object.__setattr__(self, "units", MappingProxyType(dict(self.units)))
        for name in _ARRAY_FIELDS:
            a = np.array(getattr(self, name), copy=True)
            a.setflags(write=False)
            object.__setattr__(self, name, a)


def _real(x: Any, name: str) -> float:
    """A finite real number >= 0 (bool, None, str, NaN and inf raise)."""
    if isinstance(x, (bool, np.bool_)) or x is None or isinstance(x, (str, bytes)):
        raise ValueError(f"{name} must be a finite real number >= 0, got {x!r}")
    try:
        v = float(x)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a finite real number >= 0, got {x!r}") from None
    if np.ndim(x) != 0 or not np.isfinite(v) or v < 0.0:
        raise ValueError(f"{name} must be a finite real number >= 0, got {x!r}")
    return v


def parity_quality(chain: OptionChainSnapshot, *, k: float = 1.0, floor_rel: float = 1e-6,
                   mask: Any = None, forward: str = "carry") -> ParityQuality:
    """Put-call parity residual, spread-aware tolerance and status of every matched pair.

    ``chain``: an ``OptionChainSnapshot``. ``k`` >= 0 scales the summed half-spreads;
    ``floor_rel`` >= 0 sets the absolute floor floor_rel * S; ``mask`` (bool, one per chain row)
    restricts the rows considered; ``forward`` is "carry" (default; S e^{-q tau} - K e^{-r tau}
    from the chain's exogenous r, q, ignoring ``chain.F``) or "chain" (DF (F - K) with
    ``chain.forward()``; records the VS-18 warning). Invalid input raises ValueError. Returns a
    ``ParityQuality`` (measure "traded"); see the module docstring.
    """
    if not isinstance(chain, OptionChainSnapshot):
        raise ValueError(f"chain must be an OptionChainSnapshot, got {type(chain).__name__}")
    k = _real(k, "k")
    floor_rel = _real(floor_rel, "floor_rel")
    if not (isinstance(forward, str) and forward in _FORWARDS):
        raise ValueError(f"forward must be one of {_FORWARDS}, got {forward!r}")

    ci, pi = chain.matched_pairs(mask, finite_only=False)
    ci = np.asarray(ci, dtype=np.int64).reshape(-1)
    pi = np.asarray(pi, dtype=np.int64).reshape(-1)
    n = int(ci.size)
    S = float(chain.S)
    floor = floor_rel * S
    warnings: list[str] = []
    if forward == "chain":
        warnings.append(_VS18_WARNING)
    if n == 0:
        warnings.append("no matched call/put pairs (same tau and K) in the selected rows")

    tau, K = chain.tau[ci], chain.K[ci]
    C, P = chain.mid[ci], chain.mid[pi]
    r_c, r_p, q_c, q_p = chain.r[ci], chain.r[pi], chain.q[ci], chain.q[pi]
    rq_bad = (r_c != r_p) | (q_c != q_p)
    r = np.where(rq_bad, np.nan, r_c)
    q = np.where(rq_bad, np.nan, q_c)
    df = np.exp(-r * tau)
    if forward == "carry":
        F_c = F_p = np.full(n, np.nan)            # not used (and never reported as a mismatch)
        f_bad = np.zeros(n, dtype=bool)
        resid = C - P - (S * np.exp(-q * tau) - K * df)
    else:
        F_all = chain.forward()
        F_c, F_p = F_all[ci], F_all[pi]
        f_bad = ~(F_c == F_p)
        resid = C - P - df * (np.where(f_bad, np.nan, F_c) - K)

    bid_c, ask_c, bid_p, ask_p = chain.bid[ci], chain.ask[ci], chain.bid[pi], chain.ask[pi]
    missing = np.isnan(C) | np.isnan(P) | rq_bad | f_bad
    resid = np.where(missing, np.nan, resid)
    american = np.full(n, chain.style == "american") & ~missing
    crossed = ((bid_c > ask_c) | (bid_p > ask_p)) & ~missing & ~american
    no_spread = np.isnan(bid_c) | np.isnan(ask_c) | np.isnan(bid_p) | np.isnan(ask_p)
    spread_na = no_spread & ~missing & ~american & ~crossed
    evaluated = ~missing & ~american & ~crossed

    half = 0.5 * (ask_c - bid_c) + 0.5 * (ask_p - bid_p)
    tol = np.where(no_spread, floor, np.maximum(floor, k * half))
    tol = np.where(missing | ((bid_c > ask_c) | (bid_p > ask_p)), np.nan, tol)
    breach = evaluated & (np.abs(resid) > tol)

    status = np.full(n, "ok", dtype="<U18")
    status[breach] = "breach"
    status[spread_na] = "spread_unavailable"
    status[crossed] = "crossed"
    status[american] = "american"
    status[missing] = "missing"

    n_eval = int(evaluated.sum())
    abs_eval = np.abs(resid[evaluated])
    max_abs = float(abs_eval.max()) if n_eval else float("nan")
    median_abs = float(np.median(abs_eval)) if n_eval else float("nan")

    expiry_tau = np.unique(tau)
    m_e = int(expiry_tau.size)
    e_mean = np.full(m_e, np.nan)
    e_a = np.full(m_e, np.nan)
    e_b = np.full(m_e, np.nan)
    e_n = np.zeros(m_e, dtype=np.int64)
    for e, te in enumerate(expiry_tau):
        sel = evaluated & (tau == te)
        m = int(sel.sum())
        e_n[e] = m
        if m == 0:
            continue
        y, x = resid[sel], K[sel]
        ybar = float(y.mean())
        e_mean[e] = ybar
        if m >= 2:
            xbar = float(x.mean())
            xc = x - xbar
            sxx = float(xc @ xc)
            if sxx > 0.0:                         # strikes are unique within an expiry
                b = float(xc @ (y - ybar)) / sxx
                e_b[e] = b
                e_a[e] = ybar - b * xbar

    counts = {s: int((status == s).sum()) for s in QUALITY_STATUS}
    diagnostics = {
        "call_idx": ci, "put_idx": pi,
        "status_counts": counts,
        "n_evaluated": n_eval,
        "n_summary_excluded": n - n_eval,
        "rq_mismatch": [
            {"tau": float(tau[i]), "K": float(K[i]), "r_call": float(r_c[i]),
             "r_put": float(r_p[i]), "q_call": float(q_c[i]), "q_put": float(q_p[i])}
            for i in np.flatnonzero(rq_bad)],
        "f_mismatch": [
            {"tau": float(tau[i]), "K": float(K[i]), "F_call": float(F_c[i]),
             "F_put": float(F_p[i])} for i in np.flatnonzero(f_bad)],
        "warnings": warnings,
        "k": k, "floor_rel": floor_rel, "floor": floor, "spot": S,
        "style": chain.style, "underlying": chain.underlying,
        "equation": ("eps = C - P - (S e^{-q tau} - K e^{-r tau})" if forward == "carry"
                     else "eps = C - P - DF (F - K), DF = e^{-r tau}"),
        "tolerance": "max(floor_rel*S, k*(hs_C + hs_P)), hs = (ask - bid)/2",
    }
    return ParityQuality(
        tau, K, C, P, resid, tol, r, q, df, status, breach,
        n, int(breach.sum()), int(american.sum()), int((missing | crossed).sum()),
        max_abs, median_abs,
        expiry_tau, e_mean, e_a, e_b, e_n,
        forward, _units(forward), diagnostics, "traded")
