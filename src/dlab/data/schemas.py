"""Common data interfaces: option chains, price / return / realized-variance series, book rows.

Purpose
    Typed, validated, immutable containers (frozen dataclasses holding read-only numpy arrays)
    that every data-consuming module shares (IMPLEMENTATION_PLAN §2.4): MFIV, variance swaps,
    surface, calibration, bounds and quote quality read ``OptionChainSnapshot``; realized
    variance, GARCH and hedge ratios read ``PriceSeries`` / ``ReturnSeries``; rough vol and VRP
    read ``RVSeries``; exposure, attribution and structures (Phase 3) read ``BookRow``. numpy
    inside; the pandas adapters live only in ``dlab.data.io``.

Units and conventions (docs/conventions.md §1, §4)
    * Times: every timestamp is a UTC instant stored as ``numpy.datetime64[us]`` (numpy datetimes
      are timezone-naive, so the stored value IS the UTC wall time). A timezone-aware
      ``datetime`` (or a pandas Timestamp) is converted to UTC; an ISO string may carry ``Z`` or
      an offset; a naive ``datetime`` / ``datetime64`` is taken to be UTC already. ``asof`` /
      ``as_of`` must include a time of day (a date-only value raises: an EOD snapshot is e.g.
      16:00 New York = 21:00Z in winter). Series dates may be date-only (``datetime64[D]``).
    * ``tau``: year fraction to expiry, ACT/365F calendar time (``dlab.core.daycount`` computes it
      from dates). ``r``, ``q``: continuously compounded annual decimals. Prices in currency units
      per unit of underlying (per share); ``multiplier`` converts to per-contract.
    * Returns: decimal LOG returns (0.01 = +1.005% simple). Realized variance: per-period (daily)
      UNANNUALIZED variance of log returns, tagged with its estimator.
    * Measure labels: chain quotes and observed prices are ``"traded"``; returns and realized
      variance are ``"P"``; the parity forward fit is ``"Q-model-free"``; ``BookRow.beta_u`` is a
      ``"P"`` (or ``"P-forecast:<model>"``) quantity with mandatory provenance.

OptionChainSnapshot (catalog VS.C06)
    One row per quote: (tau, K, right, bid, ask, mid) plus snapshot scalars (asof, underlying, S,
    multiplier, style) and per-row or scalar r, q and optional F.
    * Missing quotes are NaN (bid / ask / mid); crossed or zero bids and a supplied mid outside
      [bid, ask] are data-quality issues handled by ``filter_quotes``, not schema errors. ``mid``
      defaults to (bid + ask)/2.
    * ``diagnostics``: a provenance dict (a copy of what was passed; e.g. the seed of a synthetic
      chain, R3). It is informational and never used in a computation.
    * ``forward()``: a supplied F wins row by row (e.g. parity-implied, ERRATA VS-23); otherwise the
      continuous-yield fallback S e^{(r - q) tau}. ``discount_factor()`` = e^{-r tau}.
    * ``parity_forward()``: per expiry, OLS of y = C_mid - P_mid on matched call/put pairs at the
      same strike, y = a + b K with DF = -b and F = a / DF (European put-call parity
      C - P = DF (F - K), which carries the dividend / carry term through F, ERRATA ME-15). Computed
      on centred strikes (y = a0 + b (K - Kbar), F = a0 / DF + Kbar) for conditioning. Reports
      n_pairs, residual sd sqrt(SSR / (m - 2)), delta-method standard errors of F and DF, the max
      absolute residual and the implied continuous rate -ln(DF)/tau. Fewer than 2 pairs -> F, DF
      NaN, status "insufficient_pairs" and a warning; DF <= 0 -> NaN, status "nonpositive_df" and a
      warning; exactly 2 pairs -> exact fit with NaN residual sd / standard errors.
    * ``filter_quotes()``: rule-based quote filter with per-rule counts (see the method).

Sources: IMPLEMENTATION_PLAN.md §2.4 (common data interfaces), §4 Phase 2; Phase 2 interface
    contract §8; specs/COMPONENT_CATALOG.md VS.C06 (chain schema + quote filtering; parity residual
    C - P - e^{-rT}(F - K)); ERRATA VS-23 (F as a chain input, S e^{(r-q)T} fallback), ME-15 (parity
    must include carry), VS-18 (a parity-implied F moves with quotes: consumers needing an exogenous
    forward pass F explicitly), BS-golden parity tolerance note (BS section, reader-flagged: market
    mids need a spread-aware tolerance - hence residual sd / max residual are reported, no hard
    gate); docs/conventions.md §1, §4, §7; Phase 2 substrate review m4 (snapshot provenance), m5
    (one UTC string parser, ``dlab.core.daycount.parse_iso_utc``), m6 (``mid_outside_quote`` rule).

Limitations
    * Expiries are grouped by exact equality of ``tau`` (rows of one expiry must carry bitwise-equal
      tau, as they do when computed from one expiry date and one asof).
    * ``parity_forward`` is ordinary (unweighted) OLS on mids; it does not down-weight wide quotes
      or iterate on outliers - run ``filter_quotes`` first. American quotes violate the parity
      equality (early-exercise premium) and are refused unless ``allow_american=True``.
    * Duplicate (tau, K, right) rows (e.g. two option roots with the same expiry time) are rejected;
      split such chains by root before building a snapshot.
    * The percent / annualization guards on ``ReturnSeries`` (max |r| > 1) and ``RVSeries`` (median
      daily variance > 0.01, i.e. > 10% daily vol) are heuristics; ``allow_large=True`` disables
      them.
    * ``BookRow.instrument`` accepts a ``dlab.core.Option`` or None (shares of the underlying);
      Phase 3 widens this to the Instrument protocol.
"""
from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import KW_ONLY, dataclass, field
from datetime import date, datetime, timezone
from typing import Any, ClassVar

import numpy as np

from .._util.arrays import as_float_array
from ..core.daycount import parse_iso_utc
from ..core.instruments import Option
from ..core.result import validate_measure

__all__ = [
    "OptionChainSnapshot", "ParityForwardFit", "QuoteFilterResult", "filter_quotes",
    "PriceSeries", "ReturnSeries", "RVSeries", "BookRow",
    "FILTER_RULES", "PARITY_STATUS", "to_utc_instant", "to_utc_dates",
]

_RIGHTS = ("call", "put")
_STYLES = ("european", "american")
_DATE_UNITS = ("Y", "M", "W", "D")

#: quote-filter rules in evaluation / attribution order
FILTER_RULES = ("missing_quote", "zero_bid", "crossed", "mid_outside_quote", "wide_spread",
                "below_min_price")
#: per-expiry status codes of ``ParityForwardFit.status``
PARITY_STATUS = ("ok", "insufficient_pairs", "nonpositive_df")

#: |log return| above this is taken to be a percent / mis-scaled series unless allow_large=True
RETURN_GUARD = 1.0
#: median daily variance above this (10% daily vol) is taken to be annualized unless allow_large
RV_DAILY_GUARD = 0.01


# =============================================================================== time helpers

def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


def _parse_one(x: Any, name: str) -> tuple[np.datetime64, bool]:
    """One timestamp -> (UTC datetime64, date_only)."""
    if isinstance(x, np.datetime64):
        if np.isnat(x):
            raise ValueError(f"{name} must not be NaT")
        unit = np.datetime_data(x.dtype)[0]
        if unit == "generic":
            raise ValueError(f"{name} must be a datetime64 with a unit, got {_short(x)}")
        if unit in _DATE_UNITS:
            return x.astype("datetime64[D]"), True
        return x.astype("datetime64[us]"), False
    if isinstance(x, str):
        return parse_iso_utc(x, name)        # the one UTC string parser (shared with daycount)
    if isinstance(x, datetime):              # includes pandas.Timestamp
        if x.tzinfo is not None and x.utcoffset() is not None:
            x = x.astimezone(timezone.utc)
        x = x.replace(tzinfo=None)
        return np.datetime64(x, "us"), False
    if isinstance(x, date):
        return np.datetime64(x, "D"), True
    raise ValueError(f"{name} must be a datetime, numpy datetime64 or ISO-8601 string, "
                     f"got {_short(x)}")


def to_utc_instant(x: Any, name: str = "asof") -> np.datetime64:
    """A single UTC instant as ``datetime64[us]``; a date without a time of day raises."""
    if isinstance(x, np.ndarray) and x.ndim == 0:
        x = x[()]
    value, date_only = _parse_one(x, name)
    if date_only:
        raise ValueError(f"{name} must include a time of day (UTC), got the date-only value "
                         f"{_short(x)}; e.g. '2026-11-20T21:00:00Z' for the 16:00 New York close")
    return value


def to_utc_dates(dates: Any, name: str = "dates") -> np.ndarray:
    """1-D, NaT-free, strictly increasing datetime64 array (``[D]`` if all date-only, else
    ``[us]``)."""
    if dates is None:
        raise ValueError(f"{name} is required (got None)")
    arr = np.asarray(dates)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1-D array of dates, got shape {arr.shape}")
    if arr.size == 0:
        out = np.array([], dtype="datetime64[D]")
    elif arr.dtype.kind == "M":
        unit = np.datetime_data(arr.dtype)[0]
        out = arr.astype("datetime64[D]" if unit in _DATE_UNITS else "datetime64[us]")
    elif arr.dtype.kind in "OUS":
        parsed = [_parse_one(x, f"{name}[{i}]") for i, x in enumerate(arr.tolist())]
        unit = "D" if all(d for _, d in parsed) else "us"
        out = np.array([p for p, _ in parsed], dtype=f"datetime64[{unit}]")
    else:
        raise ValueError(f"{name} must hold dates / datetimes (datetime64, datetime, ISO strings), "
                         f"got dtype {arr.dtype}")
    if np.isnat(out).any():
        raise ValueError(f"{name} must not contain NaT (first at index "
                         f"{int(np.flatnonzero(np.isnat(out))[0])})")
    if out.size > 1:
        bad = ~(out[1:] > out[:-1])
        if bad.any():
            i = int(np.flatnonzero(bad)[0])
            raise ValueError(f"{name} must be strictly increasing (sorted and unique; dlab never "
                             f"sorts silently): {out[i]} is followed by {out[i + 1]} at index "
                             f"{i + 1}")
    return out


# =============================================================================== array helpers

def _ro(a: np.ndarray) -> np.ndarray:
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


def _vec(x: Any, name: str, n: int | None, *, allow_nan: bool, lower: float | None = None,
         strict: bool = False, what: str = "one value per quote") -> np.ndarray:
    """1-D float array of length n (if given): no inf; NaN only if allowed; > / >= lower."""
    if x is None:
        raise ValueError(f"{name} is required (got None)")
    a = as_float_array(x, name)
    if a.ndim != 1:
        raise ValueError(f"{name} must be a 1-D array ({what}), got shape {a.shape}")
    if n is not None and a.size != n:
        raise ValueError(f"{name} has length {a.size}, expected length {n} ({what})")
    _check_values(a, name, allow_nan=allow_nan, lower=lower, strict=strict)
    return a


def _check_values(a: np.ndarray, name: str, *, allow_nan: bool, lower: float | None,
                  strict: bool) -> None:
    if np.isinf(a).any():
        raise ValueError(f"{name} must be finite{' or NaN (missing)' if allow_nan else ''}, "
                         "got inf")
    if not allow_nan and np.isnan(a).any():
        raise ValueError(f"{name} must be finite (NaN is not allowed here), got NaN")
    if lower is not None:
        with np.errstate(invalid="ignore"):
            bad = (a <= lower) if strict else (a < lower)
        if bad.any():
            i = int(np.flatnonzero(bad.ravel())[0])
            raise ValueError(f"{name} must be {'>' if strict else '>='} {lower:g}, got "
                             f"{float(a.ravel()[i])!r} at index {i}")


def _scalar(x: Any, name: str, *, lower: float | None = None, strict: bool = False) -> float:
    if x is None:
        raise ValueError(f"{name} is required (got None)")
    if isinstance(x, (bool, np.bool_)):
        raise ValueError(f"{name} must be a real number, got {x!r}")
    a = as_float_array(x, name)
    if a.ndim != 0:
        raise ValueError(f"{name} must be a scalar, got shape {a.shape}")
    _check_values(a, name, allow_nan=False, lower=lower, strict=strict)
    return float(a)


def _per_row(x: Any, name: str, n: int, *, allow_nan: bool, lower: float | None = None,
             strict: bool = False) -> np.ndarray:
    """Scalar or length-n array -> length-n float array."""
    if x is None:
        raise ValueError(f"{name} is required (got None)")
    a = as_float_array(x, name)
    if a.ndim == 0:
        a = np.full(n, float(a))
    elif a.ndim != 1 or a.size != n:
        raise ValueError(f"{name} must be a scalar or have length {n} (one value per quote), "
                         f"got shape {a.shape}")
    _check_values(a, name, allow_nan=allow_nan, lower=lower, strict=strict)
    return a


def _opt_str(x: Any, name: str, *, required: bool) -> str | None:
    if x is None and not required:
        return None
    if not (isinstance(x, str) and x.strip()):
        raise ValueError(f"{name} must be a non-empty string{'' if required else ' or None'}, "
                         f"got {_short(x)}")
    return x


def _set(obj: Any, **kw: Any) -> None:
    for k, v in kw.items():
        object.__setattr__(obj, k, v)


# =============================================================================== chain snapshot

@dataclass(frozen=True, slots=True)
class ParityForwardFit:
    """Per-expiry put-call-parity fit C - P = DF (F - K) (``OptionChainSnapshot.parity_forward``).

    Arrays have one entry per expiry (sorted ``tau``). ``status`` in ``PARITY_STATUS``; F, DF,
    r_implied and the standard errors are NaN unless status == "ok" (resid_sd / se need >= 3 pairs).
    """

    tau: np.ndarray
    F: np.ndarray
    DF: np.ndarray
    r_implied: np.ndarray
    n_pairs: np.ndarray
    resid_sd: np.ndarray
    se_F: np.ndarray
    se_DF: np.ndarray
    max_abs_resid: np.ndarray
    status: np.ndarray
    diagnostics: dict[str, Any] = field(default_factory=dict)
    measure: str = "Q-model-free"

    def forward_for(self, tau: Any) -> np.ndarray:
        """Fitted F for each entry of ``tau`` (NaN where the expiry is absent or not "ok")."""
        t = np.atleast_1d(np.asarray(tau, dtype=float))
        out = np.full(t.shape, np.nan)
        for e, te in enumerate(self.tau):
            out[t == te] = self.F[e]
        return out


@dataclass(frozen=True, slots=True)
class QuoteFilterResult:
    """Output of ``filter_quotes``: the kept rows, the keep mask, per-rule flags and counts."""

    snapshot: "OptionChainSnapshot"
    keep: np.ndarray
    flags: dict[str, np.ndarray]
    diagnostics: dict[str, Any]


@dataclass(frozen=True, slots=True)
class OptionChainSnapshot:
    """One option chain at one instant (see the module docstring for units and rules).

    Positional: ``asof, underlying, S, tau, K, right, bid, ask``; keyword-only: ``r``, ``q``
    (required: scalar or one per row), ``mid`` (default (bid + ask)/2), ``F`` (optional forward,
    scalar or per row, NaN = unknown), ``multiplier`` (default 100), ``style`` ("european"),
    ``diagnostics`` (provenance mapping, stored as a copy; e.g. ``bs_chain`` records the seed it
    used, R3). ``subset`` / ``filter_quotes`` / ``with_parity_forward`` carry it over.
    """

    asof: Any
    underlying: str
    S: float
    tau: Any
    K: Any
    right: Any
    bid: Any
    ask: Any
    _: KW_ONLY
    r: Any
    q: Any
    mid: Any = None
    F: Any = None
    multiplier: float = 100.0
    style: str = "european"
    diagnostics: Any = field(default_factory=dict)

    MEASURE: ClassVar[str] = "traded"

    def __post_init__(self) -> None:
        asof = to_utc_instant(self.asof, "asof")
        underlying = _opt_str(self.underlying, "underlying", required=True)
        S = _scalar(self.S, "spot S", lower=0.0, strict=True)
        tau = _vec(self.tau, "tau", None, allow_nan=False, lower=0.0, strict=True)
        n = tau.size
        K = _vec(self.K, "strike K", n, allow_nan=False, lower=0.0, strict=True)
        right = self._check_right(self.right, n)
        bid = _vec(self.bid, "bid", n, allow_nan=True, lower=0.0)
        ask = _vec(self.ask, "ask", n, allow_nan=True, lower=0.0)
        if self.mid is None:
            mid = 0.5 * (bid + ask)
        else:
            mid = _vec(self.mid, "mid", n, allow_nan=True, lower=0.0)
        r = _per_row(self.r, "r", n, allow_nan=False)
        q = _per_row(self.q, "q", n, allow_nan=False)
        F = None if self.F is None else _per_row(self.F, "F", n, allow_nan=True, lower=0.0,
                                                 strict=True)
        mult = _scalar(self.multiplier, "multiplier", lower=0.0, strict=True)
        if self.style not in _STYLES:
            raise ValueError(f"style must be one of {_STYLES}, got {self.style!r}")
        if not isinstance(self.diagnostics, Mapping):
            raise ValueError("diagnostics must be a mapping (provenance such as the seed of a "
                             f"synthetic chain), got {type(self.diagnostics).__name__}")
        diagnostics = dict(self.diagnostics)         # a copy: the caller's dict stays separate
        if n > 1:
            order = np.lexsort((right, K, tau))
            same = ((tau[order][1:] == tau[order][:-1]) & (K[order][1:] == K[order][:-1])
                    & (right[order][1:] == right[order][:-1]))
            if same.any():
                i = int(order[1:][np.flatnonzero(same)[0]])
                raise ValueError(f"duplicate quote (tau={tau[i]!r}, K={K[i]!r}, "
                                 f"right={right[i]!r}): one row per (tau, K, right)")
        _set(self, asof=asof, underlying=underlying, S=S, tau=_ro(tau), K=_ro(K),
             right=_ro(right), bid=_ro(bid), ask=_ro(ask), mid=_ro(mid), r=_ro(r), q=_ro(q),
             F=None if F is None else _ro(F), multiplier=mult, diagnostics=diagnostics)

    @staticmethod
    def _check_right(right: Any, n: int) -> np.ndarray:
        if right is None:
            raise ValueError("right is required (got None)")
        arr = np.asarray(right, dtype=object)
        if arr.ndim != 1 or arr.size != n:
            raise ValueError(f"right must be a 1-D array of length {n} ('call' / 'put' per "
                             f"quote), got shape {arr.shape}")
        for i, x in enumerate(arr.tolist()):
            if not (isinstance(x, str) and x in _RIGHTS):
                raise ValueError(f"right must be 'call' or 'put' in every row, got {x!r} at "
                                 f"index {i}")
        return np.array(arr.tolist(), dtype="<U4")

    # ------------------------------------------------------------------ basic views
    @property
    def n(self) -> int:
        """Number of quotes (rows)."""
        return int(self.tau.size)

    def __len__(self) -> int:
        return self.n

    @property
    def expiries(self) -> np.ndarray:
        """Sorted unique ``tau`` values (one per expiry)."""
        return np.unique(self.tau)

    def forward(self) -> np.ndarray:
        """Per-row forward: supplied F where given (not NaN), else S e^{(r - q) tau} (VS-23)."""
        fallback = self.S * np.exp((self.r - self.q) * self.tau)
        if self.F is None:
            return fallback
        return np.where(np.isnan(self.F), fallback, self.F)

    def discount_factor(self) -> np.ndarray:
        """Per-row discount factor e^{-r tau} from the snapshot's r."""
        return np.exp(-self.r * self.tau)

    def _mask(self, mask: Any) -> np.ndarray:
        if mask is None:
            return np.ones(self.n, dtype=bool)
        m = np.asarray(mask)
        if m.dtype != bool or m.shape != (self.n,):
            raise ValueError(f"mask must be a boolean array of shape ({self.n},), got dtype "
                             f"{m.dtype} and shape {m.shape}")
        return m

    def subset(self, rows: Any) -> "OptionChainSnapshot":
        """New snapshot with the rows selected by a boolean mask or an integer index array."""
        idx = np.asarray(rows)
        if idx.dtype == bool:
            idx = np.flatnonzero(self._mask(idx))
        elif idx.dtype.kind not in "iu" or idx.ndim != 1:
            raise ValueError("rows must be a boolean mask or a 1-D integer index array")
        return OptionChainSnapshot(
            self.asof, self.underlying, self.S, self.tau[idx], self.K[idx], self.right[idx],
            self.bid[idx], self.ask[idx], r=self.r[idx], q=self.q[idx], mid=self.mid[idx],
            F=None if self.F is None else self.F[idx], multiplier=self.multiplier,
            style=self.style, diagnostics=self.diagnostics)

    # ------------------------------------------------------------------ parity
    def _matched_pairs(self, mask: Any) -> tuple[np.ndarray, np.ndarray]:
        """(call_idx, put_idx) of call/put pairs at the same (tau, K), both mids finite."""
        ok = np.isfinite(self.mid) & self._mask(mask)
        calls = {(float(self.tau[i]), float(self.K[i])): int(i)
                 for i in np.flatnonzero(ok & (self.right == "call"))}
        ci, pi = [], []
        for j in np.flatnonzero(ok & (self.right == "put")):
            i = calls.get((float(self.tau[j]), float(self.K[j])))
            if i is not None:
                ci.append(i)
                pi.append(int(j))
        ci_a, pi_a = np.array(ci, dtype=int), np.array(pi, dtype=int)
        order = np.lexsort((self.K[ci_a], self.tau[ci_a]))
        return ci_a[order], pi_a[order]

    def parity_residuals(self, mask: Any = None) -> dict[str, np.ndarray]:
        """Parity residual C - P - DF (F - K) per matched pair using the snapshot's own forward
        (``forward()``) and DF = e^{-r tau} (an exogenous-forward data-quality check; ME-15 carry
        included through F). Returns arrays ``tau, K, call_mid, put_mid, residual``."""
        ci, pi = self._matched_pairs(mask)
        F, DF = self.forward()[ci], self.discount_factor()[ci]
        C, P = self.mid[ci], self.mid[pi]
        return {"tau": self.tau[ci], "K": self.K[ci], "call_mid": C, "put_mid": P,
                "residual": C - P - DF * (F - self.K[ci])}

    def parity_forward(self, mask: Any = None, *, allow_american: bool = False
                       ) -> ParityForwardFit:
        """Per-expiry OLS fit of C - P = DF (F - K) on matched call/put mids (module docstring).

        ``mask`` (boolean, one per row) restricts the rows used, e.g. ``filter_quotes(...).keep``.
        Raises ValueError for an American-style snapshot unless ``allow_american=True`` (then the
        fit is returned with a warning: parity is only an inequality for American options).
        """
        warnings: list[str] = []
        if self.style == "american":
            if not allow_american:
                raise ValueError("put-call parity is an equality only for European options; this "
                                 "snapshot is American (pass allow_american=True to fit anyway)")
            warnings.append("American quotes: the early-exercise premium biases the parity fit")
        ci, pi = self._matched_pairs(mask)
        taus = self.expiries
        m_e = taus.size
        out = {k: np.full(m_e, np.nan) for k in
               ("F", "DF", "r_implied", "resid_sd", "se_F", "se_DF", "max_abs_resid")}
        n_pairs = np.zeros(m_e, dtype=int)
        status = np.empty(m_e, dtype="<U18")
        pair_tau = self.tau[ci]
        y_all = self.mid[ci] - self.mid[pi]
        K_all = self.K[ci]
        for e, t in enumerate(taus):
            sel = pair_tau == t
            K, y = K_all[sel], y_all[sel]
            m = int(K.size)
            n_pairs[e] = m
            if m < 2:
                status[e] = "insufficient_pairs"
                warnings.append(f"expiry tau={t:.6g}: only {m} matched call/put pairs with "
                                "two-sided mids; the parity fit needs >= 2 (F, DF set to NaN)")
                continue
            Kbar = K.mean()
            x = K - Kbar
            Sxx = float(x @ x)
            b = float(x @ y) / Sxx
            a0 = float(y.mean())
            resid = y - (a0 + b * x)
            out["max_abs_resid"][e] = np.max(np.abs(resid))
            if m > 2:
                s2 = float(resid @ resid) / (m - 2)
                out["resid_sd"][e] = np.sqrt(s2)
            DF = -b
            if not DF > 0.0:
                status[e] = "nonpositive_df"
                warnings.append(f"expiry tau={t:.6g}: fitted discount factor {DF:.6g} <= 0 "
                                "(C - P does not decrease in K); F, DF set to NaN")
                continue
            status[e] = "ok"
            out["DF"][e] = DF
            out["F"][e] = a0 / DF + Kbar
            out["r_implied"][e] = -np.log(DF) / t
            if m > 2:
                var_b, var_a0 = s2 / Sxx, s2 / m          # centred design: cov(a0, b) = 0
                out["se_DF"][e] = np.sqrt(var_b)
                out["se_F"][e] = np.sqrt(var_a0 / DF**2 + (a0 / DF**2) ** 2 * var_b)
        diagnostics = {
            "method": "ols per expiry on centred strikes",
            "equation": "C_mid - P_mid = DF * (F - K)",
            "n_expiries": int(m_e),
            "n_pairs_total": int(ci.size),
            "warnings": warnings,
        }
        return ParityForwardFit(_ro(taus), *(_ro(out[k]) for k in ("F", "DF", "r_implied")),
                                _ro(n_pairs), _ro(out["resid_sd"]), _ro(out["se_F"]),
                                _ro(out["se_DF"]), _ro(out["max_abs_resid"]), _ro(status),
                                diagnostics)

    def with_parity_forward(self, fit: ParityForwardFit | None = None, **kwargs: Any
                            ) -> "OptionChainSnapshot":
        """New snapshot whose ``F`` holds the parity-implied forward of each row's expiry.

        ``fit`` defaults to ``self.parity_forward(**kwargs)``. Where the fit is not "ok" the
        snapshot's existing F (if any) is kept, else NaN (so ``forward()`` falls back to
        S e^{(r - q) tau}).
        """
        if fit is None:
            fit = self.parity_forward(**kwargs)
        F_new = fit.forward_for(self.tau)
        if self.F is not None:
            F_new = np.where(np.isnan(F_new), self.F, F_new)
        return dataclasses.replace(self, F=F_new)

    # ------------------------------------------------------------------ quote filters
    def filter_quotes(self, *, drop_missing: bool = True, drop_zero_bid: bool = True,
                      drop_crossed: bool = True, max_rel_spread: float | None = 0.5,
                      min_price: float = 0.0, drop_mid_outside: bool = True
                      ) -> QuoteFilterResult:
        """Rule-based quote filter; returns the kept rows plus per-rule flags and counts.

        Rules (evaluated on every row; a row may fail several; NaN never fails a comparison):

        ============== ========================================================== =============
        rule           fails when                                                  removes if
        ============== ========================================================== =============
        missing_quote  bid or ask is NaN                                           drop_missing
        zero_bid       bid <= 0 (no bid: the CBOE zero-bid rule)                    drop_zero_bid
        crossed        bid > ask (a locked quote bid == ask is not crossed)         drop_crossed
        mid_outside_quote                                                           drop_mid_outside
                       bid <= ask and (mid < bid or mid > ask): the supplied mid
                       lies outside a non-crossed quote (the default (bid + ask)/2
                       never does; crossed rows are left to the crossed rule;
                       exact comparison, no tolerance)
        wide_spread   ask - bid > max_rel_spread * (bid + ask)/2                  max_rel_spread
                       (relative spread vs the quote midpoint)                     is not None
        below_min_price mid < min_price (the snapshot's mid)                        min_price > 0
        ============== ========================================================== =============

        The snapshot never raises for a mid outside its quote (data-quality issue, not a schema
        error): it is counted here and removed by default.

        ``diagnostics``: ``counts`` (rows failing each rule, evaluated whether or not the rule
        removes; a disabled threshold rule counts 0), ``removed_by_first_rule`` (each removed row
        attributed once, to its first removing rule in ``FILTER_RULES`` order; sums to
        ``n_removed``), ``n_in``, ``n_out``, ``n_removed``, ``n_locked`` (bid == ask,
        informational), ``rules`` (the parameters used) and ``rule_order``.
        """
        if max_rel_spread is not None:
            max_rel_spread = _scalar(max_rel_spread, "max_rel_spread", lower=0.0)
        min_price = _scalar(min_price, "min_price", lower=0.0)
        bid, ask = self.bid, self.ask
        with np.errstate(invalid="ignore"):
            flags = {
                "missing_quote": np.isnan(bid) | np.isnan(ask),
                "zero_bid": bid <= 0.0,
                "crossed": bid > ask,
                "mid_outside_quote": (bid <= ask) & ((self.mid < bid) | (self.mid > ask)),
                "wide_spread": ((ask - bid) > max_rel_spread * 0.5 * (bid + ask)
                                if max_rel_spread is not None else np.zeros(self.n, bool)),
                "below_min_price": self.mid < min_price,
            }
            locked = bid == ask
        active = {"missing_quote": drop_missing, "zero_bid": drop_zero_bid,
                  "crossed": drop_crossed, "mid_outside_quote": drop_mid_outside,
                  "wide_spread": max_rel_spread is not None,
                  "below_min_price": min_price > 0.0}
        removed = np.zeros(self.n, dtype=bool)
        first: dict[str, int] = {}
        for rule in FILTER_RULES:
            hit = flags[rule] & active[rule]
            first[rule] = int((hit & ~removed).sum())
            removed |= hit
        keep = ~removed
        diagnostics = {
            "n_in": self.n, "n_out": int(keep.sum()), "n_removed": int(removed.sum()),
            "counts": {rule: int(flags[rule].sum()) for rule in FILTER_RULES},
            "removed_by_first_rule": first,
            "n_locked": int(locked.sum()),
            "rules": {"drop_missing": drop_missing, "drop_zero_bid": drop_zero_bid,
                      "drop_crossed": drop_crossed, "drop_mid_outside": drop_mid_outside,
                      "max_rel_spread": max_rel_spread, "min_price": min_price},
            "rule_order": FILTER_RULES,
        }
        for v in flags.values():
            v.setflags(write=False)
        keep.setflags(write=False)
        return QuoteFilterResult(self.subset(keep), keep, flags, diagnostics)


def filter_quotes(snapshot: OptionChainSnapshot, **kwargs: Any) -> QuoteFilterResult:
    """Function form of ``OptionChainSnapshot.filter_quotes`` (same keyword arguments)."""
    if not isinstance(snapshot, OptionChainSnapshot):
        raise ValueError(f"snapshot must be an OptionChainSnapshot, got {type(snapshot).__name__}")
    return snapshot.filter_quotes(**kwargs)


# =============================================================================== series

def _series_values(values: Any, n: int, name: str = "values") -> np.ndarray:
    if values is None:
        raise ValueError(f"{name} is required (got None)")
    return _vec(values, name, n, allow_nan=False, what="one value per date")


@dataclass(frozen=True, slots=True)
class PriceSeries:
    """Prices (> 0, finite) on strictly increasing UTC dates. ``measure``: "traded" (observed,
    default) or e.g. "P" for simulated real-world paths."""

    dates: Any
    values: Any
    name: str | None = None
    measure: str = "traded"

    def __post_init__(self) -> None:
        d = to_utc_dates(self.dates)
        v = _series_values(self.values, d.size)
        _check_values(v, "values (prices)", allow_nan=False, lower=0.0, strict=True)
        _set(self, dates=_ro(d), values=_ro(v), name=_opt_str(self.name, "name", required=False),
             measure=validate_measure(self.measure))

    @property
    def n(self) -> int:
        return int(self.values.size)

    def __len__(self) -> int:
        return self.n

    def log_returns(self) -> "ReturnSeries":
        """Decimal log returns ln(P_t / P_{t-1}) dated at the end of each period. The measure is
        "P" for traded prices, else inherited (e.g. "Q" for risk-neutral simulated paths)."""
        measure = "P" if self.measure == "traded" else self.measure
        return ReturnSeries(self.dates[1:], np.diff(np.log(self.values)), name=self.name,
                            measure=measure, allow_large=True)


@dataclass(frozen=True, slots=True)
class ReturnSeries:
    """Decimal log returns (finite) on strictly increasing UTC dates (the period END date).

    ``kind`` is always "log" (stated, not configurable). A series with max |r| > 1.0 (a move
    beyond e^{+/-1} in one period) is rejected as probably percent-scaled unless
    ``allow_large=True``.
    """

    dates: Any
    values: Any
    name: str | None = None
    measure: str = "P"
    kind: str = "log"
    allow_large: bool = False

    def __post_init__(self) -> None:
        d = to_utc_dates(self.dates)
        v = _series_values(self.values, d.size)
        if self.kind != "log":
            raise ValueError(f"kind must be 'log' (decimal log returns), got {self.kind!r}")
        if not self.allow_large and v.size and np.max(np.abs(v)) > RETURN_GUARD:
            i = int(np.argmax(np.abs(v)))
            raise ValueError(f"|log return| = {abs(v[i]):.4g} > {RETURN_GUARD} at index {i}: the "
                             "values look like percent returns; pass decimals (0.01 = 1%) or set "
                             "allow_large=True")
        _set(self, dates=_ro(d), values=_ro(v), name=_opt_str(self.name, "name", required=False),
             measure=validate_measure(self.measure), allow_large=bool(self.allow_large))

    @property
    def n(self) -> int:
        return int(self.values.size)

    def __len__(self) -> int:
        return self.n

    def squared(self) -> "RVSeries":
        """Squared log returns as a per-period (daily for daily returns) unannualized variance
        series, estimator tag "squared_log_return"."""
        return RVSeries(self.dates, self.values**2, "squared_log_return", name=self.name,
                        measure=self.measure, allow_large=True)


@dataclass(frozen=True, slots=True)
class RVSeries:
    """Daily UNANNUALIZED realized variance (finite, >= 0) with a mandatory estimator tag.

    A median value above 0.01 (10% daily vol) is rejected as probably annualized unless
    ``allow_large=True``.
    """

    dates: Any
    values: Any
    estimator: str
    name: str | None = None
    measure: str = "P"
    allow_large: bool = False

    annualized: ClassVar[bool] = False

    def __post_init__(self) -> None:
        d = to_utc_dates(self.dates)
        v = _series_values(self.values, d.size)
        _check_values(v, "values (variance)", allow_nan=False, lower=0.0, strict=False)
        est = _opt_str(self.estimator, "estimator", required=True)
        if not self.allow_large and v.size and np.median(v) > RV_DAILY_GUARD:
            raise ValueError(f"median daily variance {np.median(v):.4g} > {RV_DAILY_GUARD} (10% "
                             "daily vol): the values look annualized; RVSeries holds daily "
                             "unannualized variance (set allow_large=True to override)")
        _set(self, dates=_ro(d), values=_ro(v), estimator=est,
             name=_opt_str(self.name, "name", required=False),
             measure=validate_measure(self.measure), allow_large=bool(self.allow_large))

    @property
    def n(self) -> int:
        return int(self.values.size)

    def __len__(self) -> int:
        return self.n


# =============================================================================== book row

@dataclass(frozen=True, slots=True)
class BookRow:
    """One signed holding in a book (IMPLEMENTATION_PLAN §2.4; consumed by Phase 3 exposure).

    ``instrument``: a ``dlab.core.Option`` or None (shares of the underlying). ``quantity``:
    signed number of contracts / shares (+ long). ``multiplier``: defaults to the option's own
    multiplier (a conflicting value raises) or 1.0 for shares. ``as_of``: UTC instant.
    ``beta_u``: optional beta of the instrument's underlying to the book's reference underlying, a
    "P" (or "P-forecast:<model>") quantity that requires ``beta_source`` provenance text.
    """

    instrument: Option | None
    quantity: float
    _: KW_ONLY
    instrument_id: str
    underlying_id: str
    as_of: Any
    multiplier: float | None = None
    fund_id: str | None = None
    structure_id: str | None = None
    beta_u: float | None = None
    beta_source: str | None = None
    beta_measure: str = "P"

    def __post_init__(self) -> None:
        inst = self.instrument
        if inst is not None and not isinstance(inst, Option):
            raise ValueError("instrument must be a dlab.core.Option or None (shares of the "
                             f"underlying), got {_short(inst)}")
        qty = _scalar(self.quantity, "quantity")
        if inst is not None:
            m = float(inst.multiplier)
            if self.multiplier is not None:
                given = _scalar(self.multiplier, "multiplier", lower=0.0, strict=True)
                if abs(given - m) > 1e-12 * m:
                    raise ValueError(f"multiplier {given!r} conflicts with the instrument's "
                                     f"multiplier {m!r}")
        else:
            m = (1.0 if self.multiplier is None
                 else _scalar(self.multiplier, "multiplier", lower=0.0, strict=True))
        beta = None if self.beta_u is None else _scalar(self.beta_u, "beta_u")
        src = _opt_str(self.beta_source, "beta_source", required=False)
        if beta is not None and src is None:
            raise ValueError("beta_u needs provenance: pass beta_source (estimator, window, "
                             "estimation date), e.g. 'rolling_ols:252d:2026-11-19'")
        try:
            bm = validate_measure(self.beta_measure)
        except ValueError as exc:
            raise ValueError(f"beta_measure: {exc}") from None
        if not bm.startswith("P"):
            raise ValueError(f"beta_measure must be 'P' or 'P-forecast:<model>' (a real-world "
                             f"quantity), got {bm!r}")
        _set(self, quantity=qty, multiplier=m,
             instrument_id=_opt_str(self.instrument_id, "instrument_id", required=True),
             underlying_id=_opt_str(self.underlying_id, "underlying_id", required=True),
             fund_id=_opt_str(self.fund_id, "fund_id", required=False),
             structure_id=_opt_str(self.structure_id, "structure_id", required=False),
             as_of=to_utc_instant(self.as_of, "as_of"), beta_u=beta, beta_source=src,
             beta_measure=bm)

    @property
    def units(self) -> float:
        """Signed underlying-equivalent units of the contract count: quantity x multiplier."""
        return self.quantity * self.multiplier
