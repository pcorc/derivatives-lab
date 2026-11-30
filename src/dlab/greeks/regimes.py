"""Vega-vs-gamma regimes: the flip heuristic, the G3 dominance map and the G4 regime timeline. [HEUR]

Purpose [H]
    The "vega-to-gamma flip" of SPEC_GREEKS §3.5.3 compares the typical one-period gamma P&L of a
    delta-hedged option with its typical one-period vega P&L. It is the authors' heuristic, not a result of the
    source material (ERRATA GV-04): it compares a mean with a standard deviation (or, with ``basis="sd_vs_sd"``,
    a standard deviation with a standard deviation) and ignores Corr(dS, dsigma). Every object here carries the
    tag ``[HEUR]``. ``regime_timeline`` builds the G4 figure data (|volga|, |vanna|, |charm| in display units
    versus sessions to expiry) and REPORTS whether the "months out volga, weeks out vanna, last sessions charm"
    narrative holds; it never asserts it (GR4, ERRATA GV-34).

Equations (A sessions per year, dt = 1/A years per session, vp the vol-point size of the ConventionSet)
    sigma_sigma = vp d sqrt(A)                         d = daily s.d. of implied-vol changes in vol points
    R = (1/2)|Gamma| S^2 sigma^2 dt / (|nu| sigma_sigma sqrt(dt))      basis "mean_vs_sd" (the spec's form)
    R_sd = sqrt(2) R                                                   basis "sd_vs_sd" (GV-04(a): the s.d. of
                                                                       the hedged gamma-minus-theta P&L is
                                                                       sqrt 2 times its mean scale)
    single option: nu = Gamma S^2 sigma tau, so R = sigma sqrt(dt) / (2 tau sigma_sigma) (strike independent)
    tau* = sigma sqrt(dt) / (2 sigma_sigma) years (x sqrt 2 for sd_vs_sd); in sessions tau* A = sigma/(2 vp d)
    = 9/d at sigma .18; Helvia's "about 4 sessions" corresponds to d = 2.25 (3.18 under sd_vs_sd).
    R > 1: gamma P&L dominates (below the flip); R < 1: vega P&L dominates. A position's R uses the position's
    Gamma and nu (each scaled by its signed units) and ONE declared diffusion sigma in the numerator; it is a
    plane in (S, tau) only for flat-sigma, common-expiry positions (GV-04(c) clarification: a 7400 / 7600 call
    spread at 4 sessions has R = 1 at every S; per-leg sigma or a calendar does not).
    nu == 0 (a zero position, or Greeks underflowed to 0 in the far wings) gives NaN plus a diagnostic count
    ("zero_vega"), never a plausible number.

G4 timeline (GR4, GV-34)
    Curves: |display| of volga, vanna and charm at fixed spot S (or, with ``band``, the band maximum
    M(n) = max over S' in the band of |display|), over the declared ``sessions`` grid. Display values come only
    from ``dlab.greeks.units.to_display`` with the caller's ConventionSet (vanna / charm become
    ``vanna_futures`` / ``charm_futures`` when ``conventions.futures_multiplier`` is set; charm is per day or
    per session by ``conventions.time_basis``). Normalization: each curve over sessions >= ``floor_sessions``
    (default 1 session) divided by its own maximum there; below the floor the normalized value is NaN and the
    dominant label is "below_floor". The band-max |charm| grows like 1/tau (GV-03), so its own-max
    normalization is set by the floor (GV-34(a)). ``narrative_supported`` = (argmax volga >= 2 x argmax vanna)
    and (argmax vanna > argmax charm) is a [HEUR] reading reported in the result, never asserted; under
    single-option flat-sigma BSM the volga and vanna peaks coincide (ratio 0.94-1.04, GV-34(b)), so it is False.

Units
    sessions: trading sessions to expiry, tau = sessions / A (A = ``sessions_per_year``, default
    ``dlab.core.daycount.SESSIONS_PER_YEAR``; a trading-time replication clock, ERRATA GV-15); d: vol points per
    session (vp from ``ConventionSet.vol_point``: 0.01 by default, so d = 2.25 means 2.25 vol points); sigma,
    sigma_sigma: decimal per sqrt(year); dt, tau: years; R: dimensionless; Gamma: per unit spot^2, nu per 1.00
    sigma (raw calculus, AGENTS.md). Timeline curves: the display units of ``dlab.greeks.units`` (named in
    ``RegimeTimeline.units``).

Labels (contract §0.5)
    The kernels return plain numbers (R1). ``RegimeMap``: R, flip_line, dominance -> ("Q", "P"): Q Greeks
    weighed by a declared P assumption (sigma_sigma, the vol-of-implied-vol). ``RegimeTimeline``: display Greeks
    of the pricer only -> ``measure`` = the Greeks' label ("Q"); no P input enters it.

Shapes
    R1 for ``flip_ratio``, ``flip_tau``, ``sigma_sigma_from_d`` (all-0-d input -> Python float; any ndim >= 1 ->
    float64 array of the broadcast shape). ``regime_map`` / ``regime_timeline`` return frozen result objects
    (outside R1) with read-only arrays and Python-float scalars. ``RegimeMap.R`` has shape (n_sessions, n_S)
    (rows sessions, columns spot).

Signatures (deviation (18))
    ``regime_map(S_grid, K, r, sigma, q=0.0, right="call", *, sessions_grid, d, ...)`` and
    ``regime_timeline(S, K, r, sigma, q=0.0, right="call", *, sessions, ...)`` have no T argument: the sessions
    axis (remaining sessions to expiry) replaces it, and (S, K, r, sigma, q, right) keep the frozen relative
    order with the T slot removed.

Input policy
    D-inf: +/-inf raises ValueError naming the argument; bools are refused wherever a number is required; NaN
    propagates per cell in the kernels; contract terms (``dt``, ``d``, ``basis``, grids, K, sigma) refuse NaN.
    ``sigma_sigma`` must be > 0 and ``S`` > 0; ``sigma`` >= 0 in the kernels, > 0 in the map / timeline.

Sources: SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §3.2, §3.3, §3.5.3, §4.2, §4.5 (G3, G4); catalog GV.C05;
    IMPLEMENTATION_PLAN §4 Phase 8 (regimes GV.C05 with the G3 / G4 flip map, moved from Phase 6 by deviation
    25); Phase 8 interface contract §0.3 GR1, GR4, §0.5, §8.1, §8.2; ERRATA GV-03, GV-04 (incl. the Phase 8
    GV-04(c) clarification), GV-15, GV-34.

Limitations
    * [HEUR] throughout: the flip compares a mean with an s.d. (or s.d. with s.d.), ignores Corr(dS, dsigma),
      the smile and any vol-of-vol term structure; d = 2.25 vol points per session is high for ATM SPX IV, so
      the 4-session match with Helvia is weak evidence (GV-04).
    * Single option in ``regime_map`` (one strike, one expiry); a position's R comes from ``flip_ratio`` on the
      position's summed Gamma and nu (e.g. from ``option_surface`` / ``book_surface`` raw fields with
      ``y_axis="sessions"``); there is no position flip *line* solver.
    * Flat sigma (sticky strike) and the trading-time clock tau = sessions / A (GV-15).
    * The timeline narrative is reported, never asserted (GV-34); the band maximum uses a fixed 401-point band
      unless an explicit spot grid is passed as ``band``.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

from .._util.arrays import all_scalar, as_real_array, to_output
from ..core.daycount import SESSIONS_PER_YEAR
from ..core.result import GreekVector, validate_measure
from . import bsm as _bsm
from . import units as _units
from .units import ConventionSet

__all__ = [
    "FLIP_BASES", "TAG", "sigma_sigma_from_d", "flip_ratio", "flip_tau",
    "RegimeMap", "regime_map", "RegimeTimeline", "regime_timeline",
]

#: flip-ratio bases (GR1): the spec's mean-vs-s.d. form and the s.d.-vs-s.d. form (factor sqrt 2, GV-04(a))
FLIP_BASES = ("mean_vs_sd", "sd_vs_sd")
#: provenance tag of every regimes object (contract §0.5 tag table)
TAG = "[HEUR]"

_BAND_POINTS = 401
_TRIO = ("volga", "vanna", "charm")
_HEUR_NOTE = ("[HEUR] flip heuristic of SPEC_GREEKS §3.5.3 (authors' own, not from the source): mean of the "
              "gamma P&L vs s.d. of the vega P&L (basis mean_vs_sd) or s.d. vs s.d. (sd_vs_sd, x sqrt 2); "
              "ignores Corr(dS, dsigma) and the smile; a plane in (S, tau) only for flat-sigma common-expiry "
              "positions (ERRATA GV-04, GV-04(c))")
_NARRATIVE_NOTE = ("reported, not asserted (ERRATA GV-34): under single-option flat-sigma BSM |volga| and "
                   "|vanna| peak at about the same sessions to expiry (argmax ratio 0.94-1.04), so 'months volga, "
                   "weeks vanna' is not reproduced; 'charm last' is. The band-max |charm| grows like 1/tau "
                   "(GV-03), so its own-max normalization is set by the declared session floor (GV-34(a)). "
                   "Rule: argmax volga >= 2 x argmax vanna and argmax vanna > argmax charm")
_CLOCK_NOTE = ("trading-time clock: tau = sessions / A (ERRATA GV-15); a desk book over real dates prices on "
               "ACT/365F year fractions")


# --------------------------------------------------------------------------------------------- #
# validation helpers
# --------------------------------------------------------------------------------------------- #
def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


def _ro(a: Any, dtype: Any = np.float64) -> np.ndarray:
    out = np.array(a, dtype=dtype)
    out.flags.writeable = False
    return out


def _freeze(x: Any) -> Any:
    if isinstance(x, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in x.items()})
    if isinstance(x, (list, tuple)):
        return tuple(_freeze(v) for v in x)
    if isinstance(x, np.ndarray):
        return _ro(x, x.dtype)
    return x


def _arr(x: Any, name: str) -> np.ndarray:
    """A real array (bools refused, D-inf: +/-inf raises naming the argument; NaN passes)."""
    if isinstance(x, str) or x is None:
        raise ValueError(f"{name} must be a real number or array, got {_short(x)}")
    a = as_real_array(x, name)
    if np.isinf(a).any():
        raise ValueError(f"{name} must be finite or NaN (D-inf: +/-inf is refused), got {_short(x)}")
    return a


def _scalar(x: Any, name: str, *, lo: float | None = None, lo_open: bool = False,
            what: str = "a finite real number") -> float:
    """A finite real scalar contract term (bools, arrays, NaN and +/-inf refused), optionally bounded below."""
    if isinstance(x, str) or x is None or isinstance(x, (bool, np.bool_)):
        raise ValueError(f"{name} must be {what}, got {_short(x)}")
    a = as_real_array(x, name)
    if a.ndim != 0:
        raise ValueError(f"{name} must be a scalar ({what}), got shape {a.shape}")
    v = float(a)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be {what}, got {v!r}")
    if lo is not None and (v <= lo if lo_open else v < lo):
        raise ValueError(f"{name} must be {what} {'>' if lo_open else '>='} {lo:g}, got {v!r}")
    return v


def _grid(x: Any, name: str, *, minimum: int = 2) -> np.ndarray:
    """A 1-D grid of finite values > 0, strictly increasing, with at least ``minimum`` points."""
    if isinstance(x, str) or x is None or isinstance(x, (bool, np.bool_)):
        raise ValueError(f"{name} must be a 1-D array of finite numbers > 0, got {_short(x)}")
    a = as_real_array(x, name)
    if a.ndim != 1 or a.size < minimum:
        raise ValueError(f"{name} must be a 1-D array of at least {minimum} points, got shape {a.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be finite (NaN / inf are not grid points), got {_short(a.tolist())}")
    if np.any(a <= 0.0):
        raise ValueError(f"{name} must be > 0, got {_short(a.tolist())}")
    if np.any(np.diff(a) <= 0.0):
        raise ValueError(f"{name} must be strictly increasing, got {_short(a.tolist())}")
    return np.array(a, dtype=np.float64)


def _basis(basis: Any) -> float:
    if not (isinstance(basis, str) and basis in FLIP_BASES):
        raise ValueError(f"basis must be one of {FLIP_BASES}, got {_short(basis)}")
    return 1.0 if basis == "mean_vs_sd" else math.sqrt(2.0)


def _conventions(c: Any) -> ConventionSet:
    if not isinstance(c, ConventionSet):
        raise ValueError(f"conventions must be a dlab.greeks.units.ConventionSet, got {type(c).__name__}")
    return c


def _right(right: Any) -> str:
    if not (isinstance(right, str) and right in ("call", "put")):
        raise ValueError(f"right must be 'call' or 'put', got {_short(right)}")
    return right


def _positive_cells(a: np.ndarray, name: str, *, strict: bool) -> None:
    with np.errstate(invalid="ignore"):
        bad = (a <= 0.0) if strict else (a < 0.0)
    if bad.any():
        raise ValueError(f"{name} must be {'> 0' if strict else '>= 0'} (NaN marks a missing cell), got "
                         f"{_short(a[bad].ravel()[0])}")


# --------------------------------------------------------------------------------------------- #
# kernels (R1)
# --------------------------------------------------------------------------------------------- #
def sigma_sigma_from_d(d, *, sessions_per_year=SESSIONS_PER_YEAR, conventions=ConventionSet()):
    """Annualized vol-of-implied-vol from d vol points per session: sigma_sigma = vp d sqrt(A).

    d: daily (per-session) s.d. of implied-vol changes in vol points (>= 0; NaN propagates); vp =
    ``conventions.vol_point`` (0.01 by default; the only vol-point source, GR1); A = ``sessions_per_year``.
    R1 shapes; decimal vol per sqrt(year)."""
    c = _conventions(conventions)
    A = _scalar(sessions_per_year, "sessions_per_year", lo=0.0, lo_open=True,
                what="a finite number of sessions per year")
    a = _arr(d, "d")
    _positive_cells(a, "d", strict=False)
    out = a * c.vol_point * math.sqrt(A)
    return to_output(out, all_scalar(d), shape=None if np.ndim(d) == 0 else a.shape)


def flip_ratio(gamma, vega, S, sigma, *, sigma_sigma, dt, basis="mean_vs_sd"):
    """R = (1/2)|Gamma| S^2 sigma^2 dt / (|nu| sigma_sigma sqrt(dt)), x sqrt 2 for ``basis="sd_vs_sd"``.

    gamma, vega: raw Gamma (per unit spot^2) and nu (per 1.00 sigma) of an option or a position (any sign;
    absolute values are used); S > 0; sigma >= 0 the declared diffusion vol (decimal annualized); sigma_sigma > 0
    the annualized vol of implied vol (``sigma_sigma_from_d``); dt > 0 the period in years (a scalar contract
    term). nu == 0 -> NaN (no vega P&L to compare). R1 over gamma, vega, S, sigma, sigma_sigma. [HEUR]"""
    f = _basis(basis)
    h = _scalar(dt, "dt", lo=0.0, lo_open=True, what="a finite period in years")
    G = _arr(gamma, "gamma")
    nu = _arr(vega, "vega")
    SS = _arr(S, "S")
    sig = _arr(sigma, "sigma")
    ss = _arr(sigma_sigma, "sigma_sigma")
    _positive_cells(SS, "S", strict=True)
    _positive_cells(sig, "sigma", strict=False)
    _positive_cells(ss, "sigma_sigma", strict=True)
    try:
        G, nu, SS, sig, ss = np.broadcast_arrays(G, nu, SS, sig, ss)
    except ValueError:
        raise ValueError("gamma, vega, S, sigma and sigma_sigma do not broadcast to a common shape: "
                         f"{[np.shape(x) for x in (gamma, vega, S, sigma, sigma_sigma)]}") from None
    with np.errstate(all="ignore"):
        num = 0.5 * np.abs(G) * SS * SS * sig * sig * h
        den = np.abs(nu) * ss * math.sqrt(h)
        out = f * num / den
    out = np.where(den == 0.0, np.nan, out)
    scalar = all_scalar(gamma, vega, S, sigma, sigma_sigma)
    return to_output(out, scalar, shape=None if scalar else out.shape)


def flip_tau(sigma, *, sigma_sigma, dt, basis="mean_vs_sd"):
    """Flip time tau* = sigma sqrt(dt) / (2 sigma_sigma) in years (x sqrt 2 for ``basis="sd_vs_sd"``): the tau at
    which a single option's R equals 1 (strike independent under BSM). sigma >= 0, sigma_sigma > 0, dt > 0.
    R1 over sigma and sigma_sigma; multiply by A for sessions. [HEUR]"""
    f = _basis(basis)
    h = _scalar(dt, "dt", lo=0.0, lo_open=True, what="a finite period in years")
    sig = _arr(sigma, "sigma")
    ss = _arr(sigma_sigma, "sigma_sigma")
    _positive_cells(sig, "sigma", strict=False)
    _positive_cells(ss, "sigma_sigma", strict=True)
    try:
        sig, ss = np.broadcast_arrays(sig, ss)
    except ValueError:
        raise ValueError(f"sigma and sigma_sigma do not broadcast: {np.shape(sigma)} vs "
                         f"{np.shape(sigma_sigma)}") from None
    with np.errstate(all="ignore"):
        out = f * sig * math.sqrt(h) / (2.0 * ss)
    scalar = all_scalar(sigma, sigma_sigma)
    return to_output(out, scalar, shape=None if scalar else out.shape)


# --------------------------------------------------------------------------------------------- #
# G3 map
# --------------------------------------------------------------------------------------------- #
def _labels_map(fields: Mapping[str, Any]) -> Mapping[str, tuple[str, ...]]:
    if not isinstance(fields, Mapping) or not fields:
        raise ValueError(f"measures must be a non-empty mapping field -> labels, got {_short(fields)}")
    out = {}
    for k, labs in fields.items():
        labs = (labs,) if isinstance(labs, str) else tuple(labs)
        if not labs:
            raise ValueError(f"measures[{k!r}] is empty")
        out[k] = tuple(validate_measure(x) for x in labs)
    return MappingProxyType(out)


@dataclass(frozen=True, kw_only=True, eq=False)
class RegimeMap:
    """G3 vega-vs-gamma dominance map of one option (module docstring). [HEUR]

    S_grid (n_S,), y_grid (n_y,) sessions to expiry; R (n_y, n_S) the flip ratio (rows sessions, columns
    spot; NaN where nu == 0); flip_line (n_S,) the flip sessions per spot column (constant for one option;
    NaN in a column where R is NaN throughout); flip_sessions the closed-form tau* in sessions (NaN when the
    position has N = 0 units); dominance (n_y, n_S) int8: +1 gamma dominates (R > 1),
    -1 vega dominates (R < 1), 0 undefined (NaN R or R == 1). Mixed labels in ``measures``; units per field."""

    S_grid: np.ndarray
    y_grid: np.ndarray
    R: np.ndarray
    flip_line: np.ndarray
    flip_sessions: float
    dominance: np.ndarray
    basis: str
    sigma_sigma: float
    d: float
    tag: str
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        set_ = object.__setattr__
        S = _grid(self.S_grid, "RegimeMap.S_grid", minimum=1)
        y = _grid(self.y_grid, "RegimeMap.y_grid", minimum=1)
        Rv = np.asarray(self.R, dtype=np.float64)
        dom = np.asarray(self.dominance)
        if Rv.shape != (y.size, S.size) or dom.shape != Rv.shape:
            raise ValueError(f"RegimeMap.R and dominance must have shape (n_y, n_S) = {(y.size, S.size)}, got "
                             f"{Rv.shape} and {dom.shape}")
        fl = np.asarray(self.flip_line, dtype=np.float64)
        if fl.shape != (S.size,):
            raise ValueError(f"RegimeMap.flip_line must have shape ({S.size},), got {fl.shape}")
        _basis(self.basis)
        set_(self, "S_grid", _ro(S))
        set_(self, "y_grid", _ro(y))
        set_(self, "R", _ro(Rv))
        set_(self, "flip_line", _ro(fl))
        set_(self, "dominance", _ro(dom, np.int8))
        set_(self, "flip_sessions", float(self.flip_sessions))
        set_(self, "sigma_sigma", float(self.sigma_sigma))
        set_(self, "d", float(self.d))
        set_(self, "measures", _labels_map(self.measures))
        set_(self, "units", _freeze(dict(self.units)))
        set_(self, "diagnostics", _freeze(dict(self.diagnostics)))


def regime_map(S_grid, K, r, sigma, q=0.0, right="call", *, sessions_grid, d, quantity=1.0, multiplier=1.0,
               basis="mean_vs_sd", sessions_per_year=SESSIONS_PER_YEAR) -> RegimeMap:
    """G3 map R(sessions, S) of one European option (generalized BSM, ``dlab.greeks.bsm``). [HEUR]

    S_grid: spot levels (> 0, increasing); K, r, sigma (> 0), q: scalars; right "call" / "put"; sessions_grid:
    remaining sessions to expiry (> 0, increasing), tau = sessions / A; d: vol points per session (> 0, scalar;
    sigma_sigma = ``sigma_sigma_from_d(d, sessions_per_year=A)``); quantity x multiplier the signed units N (R
    is scale free; N = 0 gives NaN everywhere, flagged); basis one of ``FLIP_BASES``; A = ``sessions_per_year``.
    No T argument (deviation (18)). Returns a ``RegimeMap`` (outside R1)."""
    S = _grid(S_grid, "S_grid")
    K = _scalar(K, "K", lo=0.0, lo_open=True, what="a finite strike")
    r = _scalar(r, "r", what="a finite rate (decimal annualized)")
    sig = _scalar(sigma, "sigma", lo=0.0, lo_open=True, what="a finite BS implied vol (decimal)")
    q = _scalar(q, "q", what="a finite yield (decimal annualized)")
    right = _right(right)
    y = _grid(sessions_grid, "sessions_grid", minimum=1)
    dd = _scalar(d, "d", lo=0.0, lo_open=True, what="a finite number of vol points per session")
    n_units = _scalar(quantity, "quantity", what="a finite signed number of contracts")
    mult = _scalar(multiplier, "multiplier", lo=0.0, lo_open=True, what="a finite contract multiplier")
    _basis(basis)
    A = _scalar(sessions_per_year, "sessions_per_year", lo=0.0, lo_open=True,
                what="a finite number of sessions per year")
    N = n_units * mult
    dt = 1.0 / A
    tau = y / A
    res = _bsm.price(S[None, :], K, tau[:, None], r, sig, q, right, greeks=True, order=1)
    g = res.greeks
    gm = validate_measure(res.measure)
    G = N * np.asarray(g.gamma, dtype=np.float64)
    nu = N * np.asarray(g.vega, dtype=np.float64)
    ss = float(sigma_sigma_from_d(dd, sessions_per_year=A))
    R = flip_ratio(G, nu, np.broadcast_to(S[None, :], G.shape), sig, sigma_sigma=ss, dt=dt, basis=basis)
    flip_years = float(flip_tau(sig, sigma_sigma=ss, dt=dt, basis=basis))
    flip_sessions = flip_years * A if N != 0.0 else math.nan       # N = 0: no Greeks, no flip (R4-IG-04)
    # the flip line exists only where R is defined: a column with no finite R (N = 0, or Gamma / nu
    # underflowed in a far wing) gets NaN plus a count, never the closed-form value (R4-IG-04)
    col_ok = np.any(np.isfinite(R), axis=0)
    flip_line = np.where(col_ok, flip_sessions, math.nan)
    n_undef = int(np.count_nonzero(~col_ok))
    dominance = np.zeros(R.shape, dtype=np.int8)
    with np.errstate(invalid="ignore"):
        dominance[R > 1.0] = 1
        dominance[R < 1.0] = -1
    n_nan = int(np.count_nonzero(np.isnan(R)))
    closed = (_basis(basis) * sig * math.sqrt(dt)) / (2.0 * tau * ss)
    fin = np.isfinite(R)
    dev = float(np.max(np.abs(R[fin] / np.broadcast_to(closed[:, None], R.shape)[fin] - 1.0))) if fin.any() \
        else math.nan
    units = {
        "S_grid": "spot: currency per share of the underlying",
        "y_grid": f"sessions to expiry (tau = sessions / A, A = {A:g} sessions per year; trading-time clock)",
        "R": "dimensionless flip ratio (gamma P&L scale / vega P&L scale); > 1 gamma dominates",
        "flip_line": "sessions to expiry where R = 1 (per spot column; NaN where R is undefined in the column)",
        "flip_sessions": "sessions to expiry where R = 1 (closed form, strike independent; NaN when N = 0)",
        "dominance": "int8: +1 gamma dominates (R > 1), -1 vega dominates (R < 1), 0 undefined",
        "sigma_sigma": "decimal implied vol per sqrt(year) (vol of implied vol; declared P assumption)",
        "d": "vol points of implied vol per session (vol point = conventions vol_point, 0.01)",
    }
    labels = (gm, "P")
    diagnostics = {
        "heuristic_note": _HEUR_NOTE, "clock_note": _CLOCK_NOTE, "basis": basis, "dt": dt,
        "sessions_per_year": A, "K": K, "r": r, "q": q, "sigma": sig, "right": right, "quantity": n_units,
        "multiplier": mult, "signed_units": N, "greeks_measure": gm, "flip_years": flip_years,
        "nan_cells": {"zero_vega": n_nan} if n_nan else {},
        "flip_line_undefined_columns": n_undef,
        "flip_line_note": ("flip_line = the closed-form tau* in every spot column with a finite R; NaN in a column "
                           "where R is undefined throughout (nu == 0), and flip_sessions NaN when N == 0"),
        "R_closed_form": closed, "max_rel_dev_from_closed_form": dev,
        "sigma_sigma_label": "P (declared assumption: vol of implied vol)",
    }
    return RegimeMap(S_grid=S, y_grid=y, R=R, flip_line=flip_line,
                     flip_sessions=flip_sessions, dominance=dominance, basis=basis, sigma_sigma=ss, d=dd,
                     tag=TAG, measures={"R": labels, "flip_line": labels, "dominance": labels},
                     units=units, diagnostics=diagnostics)


# --------------------------------------------------------------------------------------------- #
# G4 timeline
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True, eq=False)
class RegimeTimeline:
    """G4 regime timeline (module docstring). [HEUR]

    sessions (n,); curves / normalized: read-only mappings "volga" / "vanna" / "charm" -> (n,) arrays of
    |display| values and their own-max normalization over sessions >= floor (NaN below); keys: the display
    keys used; argmax_index / argmax_sessions / max_value: per Greek, over sessions >= floor (index into
    ``sessions``); dominant (n,) the Greek with the largest normalized value ("below_floor" under the floor);
    mode "fixed_spot" | "band_max"; band_spots (the band's spot grid, or the single spot); narrative_supported:
    the reported [HEUR] reading (never asserted, GV-34). ``measure`` = the Greeks' label."""

    sessions: np.ndarray
    keys: tuple[str, ...]
    curves: Mapping[str, np.ndarray]
    normalized: Mapping[str, np.ndarray]
    argmax_index: Mapping[str, int]
    argmax_sessions: Mapping[str, float]
    max_value: Mapping[str, float]
    dominant: np.ndarray
    floor_sessions: float
    session_range: tuple[float, float]
    mode: str
    band_spots: np.ndarray
    narrative_supported: bool
    tag: str
    measure: str
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        set_ = object.__setattr__
        n = _grid(self.sessions, "RegimeTimeline.sessions")
        for name in ("curves", "normalized"):
            m = getattr(self, name)
            if set(m) != set(_TRIO):
                raise ValueError(f"RegimeTimeline.{name} must map {_TRIO}, got {sorted(m)}")
            arrs = {k: np.asarray(m[k], dtype=np.float64) for k in _TRIO}
            if any(a.shape != n.shape for a in arrs.values()):
                raise ValueError(f"RegimeTimeline.{name} arrays must have shape {n.shape}")
            set_(self, name, MappingProxyType({k: _ro(v) for k, v in arrs.items()}))
        dom = np.asarray(self.dominant, dtype=str)
        if dom.shape != n.shape:
            raise ValueError(f"RegimeTimeline.dominant must have shape {n.shape}, got {dom.shape}")
        if self.mode not in ("fixed_spot", "band_max"):
            raise ValueError(f"RegimeTimeline.mode must be 'fixed_spot' or 'band_max', got {_short(self.mode)}")
        validate_measure(self.measure)
        set_(self, "sessions", _ro(n))
        set_(self, "dominant", _ro(dom, dom.dtype))
        set_(self, "band_spots", _ro(self.band_spots))
        set_(self, "keys", tuple(self.keys))
        set_(self, "argmax_index", MappingProxyType({k: int(v) for k, v in self.argmax_index.items()}))
        set_(self, "argmax_sessions", MappingProxyType({k: float(v) for k, v in self.argmax_sessions.items()}))
        set_(self, "max_value", MappingProxyType({k: float(v) for k, v in self.max_value.items()}))
        set_(self, "floor_sessions", float(self.floor_sessions))
        set_(self, "session_range", (float(self.session_range[0]), float(self.session_range[1])))
        set_(self, "narrative_supported", bool(self.narrative_supported))
        set_(self, "units", _freeze(dict(self.units)))
        set_(self, "diagnostics", _freeze(dict(self.diagnostics)))


def _band(band: Any, S: float) -> np.ndarray | None:
    if band is None:
        return None
    if isinstance(band, str) or isinstance(band, (bool, np.bool_)):
        raise ValueError(f"band must be None, a half-width k in (0, 1) or a 1-D spot grid, got {_short(band)}")
    if np.ndim(band) == 0:
        k = _scalar(band, "band", lo=0.0, lo_open=True, what="a half-width k in (0, 1) (ATM +/- k)")
        if k >= 1.0:
            raise ValueError(f"band must be a half-width k in (0, 1) (S' in [S(1 - k), S(1 + k)]), got {k!r}")
        return np.linspace(S * (1.0 - k), S * (1.0 + k), _BAND_POINTS)
    return _grid(band, "band")


def regime_timeline(S, K, r, sigma, q=0.0, right="call", *, sessions, floor_sessions=1.0, band=None,
                    quantity=1.0, multiplier=1.0, conventions=ConventionSet()) -> RegimeTimeline:
    """G4 timeline: |volga|, |vanna|, |charm| in display units versus sessions to expiry. [HEUR]

    S: the spot (> 0); K, r, sigma (> 0), q, right as in ``regime_map``; sessions: the declared grid (> 0,
    increasing, >= 2 points), tau = sessions / ``dlab.core.daycount.SESSIONS_PER_YEAR``; floor_sessions: the
    declared floor (> 0, <= max(sessions); default 1 session) below which nothing is normalized or ranked;
    band: None (fixed spot S), a half-width k in (0, 1) (the band maximum over 401 spots in [S(1 - k),
    S(1 + k)]) or an explicit 1-D spot grid; quantity x multiplier: the signed units (quantity != 0);
    conventions: the display ConventionSet (futures keys when ``futures_multiplier`` is set; charm per day or
    session by ``time_basis``). No T argument (deviation (18)). Returns a ``RegimeTimeline``."""
    S = _scalar(S, "S", lo=0.0, lo_open=True, what="a finite spot")
    K = _scalar(K, "K", lo=0.0, lo_open=True, what="a finite strike")
    r = _scalar(r, "r", what="a finite rate (decimal annualized)")
    sig = _scalar(sigma, "sigma", lo=0.0, lo_open=True, what="a finite BS implied vol (decimal)")
    q = _scalar(q, "q", what="a finite yield (decimal annualized)")
    right = _right(right)
    n = _grid(sessions, "sessions")
    floor = _scalar(floor_sessions, "floor_sessions", lo=0.0, lo_open=True, what="a finite number of sessions")
    if floor > float(n[-1]):
        raise ValueError(f"floor_sessions = {floor!r} exceeds the last session of the grid ({float(n[-1])!r}): "
                         "nothing would be normalized")
    spots = _band(band, S)
    n_units = _scalar(quantity, "quantity", what="a finite nonzero signed number of contracts")
    if n_units == 0.0:
        raise ValueError("quantity must be nonzero: a zero position has no timeline (every curve is 0)")
    mult = _scalar(multiplier, "multiplier", lo=0.0, lo_open=True, what="a finite contract multiplier")
    c = _conventions(conventions)
    A = float(SESSIONS_PER_YEAR)
    futures = c.futures_multiplier is not None
    keys = ("volga", "vanna_futures" if futures else "vanna", "charm_futures" if futures else "charm")
    spot_axis = np.array([S]) if spots is None else spots
    res = _bsm.price(spot_axis[:, None], K, (n / A)[None, :], r, sig, q, right, greeks=True, order=2)
    g = res.greeks
    gm = validate_measure(res.measure)
    gv = GreekVector(vanna=g.vanna, volga=g.volga, charm=g.charm, vega_kind="sigma")
    disp = _units.to_display(gv, spot=spot_axis[:, None], quantity=n_units, multiplier=mult, conventions=c)
    curves: dict[str, np.ndarray] = {}
    normalized: dict[str, np.ndarray] = {}
    arg_i: dict[str, int] = {}
    arg_s: dict[str, float] = {}
    mx: dict[str, float] = {}
    live = n >= floor
    i0 = int(np.flatnonzero(live)[0])
    for name, key in zip(_TRIO, keys):
        a = np.abs(np.broadcast_to(np.asarray(disp[key], dtype=np.float64), (spot_axis.size, n.size)))
        curve = a.max(axis=0) if spots is not None else a[0]
        curves[name] = curve
        k = i0 + int(np.argmax(curve[live]))
        arg_i[name], arg_s[name], mx[name] = k, float(n[k]), float(curve[k])
        with np.errstate(all="ignore"):
            normalized[name] = np.where(live, curve / curve[k], np.nan)
    stack = np.vstack([normalized[nm] for nm in _TRIO])
    dominant = np.full(n.size, "below_floor", dtype="<U11")
    if live.any():
        dominant[live] = np.array(_TRIO)[np.argmax(stack[:, live], axis=0)]
    ratio = arg_s["volga"] / arg_s["vanna"]
    narrative = bool(arg_s["volga"] >= 2.0 * arg_s["vanna"] and arg_s["vanna"] > arg_s["charm"])
    du = _units.display_units(c, "sigma")
    where = "band maximum over the spot band" if spots is not None else f"at spot S = {S:g}"
    units = {
        "sessions": f"sessions to expiry (tau = sessions / {A:g}; trading-time clock, ERRATA GV-15)",
        "volga": f"|{keys[0]}| {where}: {du[keys[0]]}",
        "vanna": f"|{keys[1]}| {where}: {du[keys[1]]}",
        "charm": f"|{keys[2]}| {where}: {du[keys[2]]}",
        "normalized": "dimensionless: curve / its own max over sessions >= floor (NaN below the floor)",
        "floor_sessions": "sessions (declared floor)",
        "argmax_sessions": "sessions to expiry of each curve's max over sessions >= floor",
        "max_value": "each curve's max, in the curve's display unit",
        "band_spots": "spot levels (currency per share) the curves are taken over",
        "session_range": "(floor, last session) of the declared range",
    }
    diagnostics = {
        "narrative_note": _NARRATIVE_NOTE, "clock_note": _CLOCK_NOTE, "volga_vanna_argmax_ratio": ratio,
        "K": K, "r": r, "q": q, "sigma": sig, "right": right, "S": S, "quantity": n_units, "multiplier": mult,
        "signed_units": n_units * mult, "sessions_per_year": A, "greeks_measure": gm,
        "conventions": repr(c), "n_below_floor": int(np.count_nonzero(~live)),
        "band_points": int(spot_axis.size) if spots is not None else 0,
    }
    return RegimeTimeline(sessions=n, keys=keys, curves=curves, normalized=normalized, argmax_index=arg_i,
                          argmax_sessions=arg_s, max_value=mx, dominant=dominant, floor_sessions=floor,
                          session_range=(floor, float(n[-1])),
                          mode="band_max" if spots is not None else "fixed_spot", band_spots=spot_axis,
                          narrative_supported=narrative, tag=TAG, measure=gm, units=units,
                          diagnostics=diagnostics)
