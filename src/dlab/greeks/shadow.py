"""Shadow (smile-adjusted) Delta and Gamma under a spot-vol beta, and the trailing point-in-time beta.

Purpose [X]
    If implied vol co-moves with spot, sigma(S) = sigma0 + s (S - S0)/S0 (s the spot-vol beta: absolute
    vol per unit simple return; s < 0 is the leverage effect), the total derivatives of the BS value
    V(S, sigma(S)) are the shadow Greeks of SPEC_GREEKS §3.6:

        Delta_sh = Delta + (s/S) vega
        Gamma_sh = Gamma + 2 (s/S) vanna + (s/S)^2 volga

    exactly, at S = S0, along the path that is linear in dS/S0 (GS6). Along the log path
    sigma0 + s ln(S/S0) the second total derivative is Gamma_sh - s vega / S^2 (reported as
    ``diagnostics["log_path_gamma"]``). Substituting dsigma = s dS/S + eta into the second-order
    expansion gives the eta coefficient (vega + [vanna + (s/S) volga] dS) eta: the spec's
    (vega + vanna dS) leaves out the volga cross term (ERRATA GV-05; the helper value
    vanna + (s/S) volga is ``diagnostics["eta_coefficient"]``). That shadow gamma explains the
    S6 negative correlations is a hypothesis for the synthetic lab, not a result (GV-05).

    ``trailing_spot_vol_beta`` estimates s from history, point in time: pairs j = 1..n-1 with the
    simple return ret_j = S_j / S_{j-1} - 1 and dsig_j = iv_j - iv_{j-1}; beta[j] (return index
    k = j - 1) is the OLS slope of dsig on ret over the trailing pairs (k - window, k], computed by
    ``dlab.econometrics.regression.rolling_ols`` (the single rolling OLS; imported inside the
    function, GS4). beta[k] uses data through close k + 1 and is the value to HOLD from that close: a
    signal formed on bar k + 1 uses beta[k - 1] (the statarb rule). ``lookahead="full_sample"`` runs one
    regression on every pair and labels the result ``point_in_time=False`` (a diagnostic, never a
    signal; GS7, conventions §7).

Input rules (GS7, spec §3.6)
    * spot and iv must be aligned on the same closes: when both carry dates (``dates=(spot_dates,
      iv_dates)``, or ``dlab.data`` series with ``.dates``) they must be identical, else ValueError
      naming ``iv``; one ``dates`` array applies to both.
    * Exactly unchanged IV (dsig = 0: stale quotes) biases beta toward 0: the number of maximal zero
      runs and the longest run (in pairs) are ``diagnostics["zero_dsig_runs"]``, with a UserWarning
      (also listed in ``diagnostics["warnings"]``) when the longest run is >= 5 pairs.
    * ``iv_tag`` names what the IV series is: "fixed_strike" (one contract's IV: the s that
      Delta_sh / Gamma_sh assume, since vega and vanna are fixed-strike derivatives);
      "atm_constant_maturity" (a sticky-moneyness beta: the ATM IV slides along the smile as spot
      moves, so under a downward skew it differs from the fixed-strike s; sticky-delta even gives the
      opposite sign to the leverage s < 0 and sticky strike gives 0, ERRATA GV-30); "unspecified"
      (recorded as such). Skew-implied betas are Phase 7 (GV-30).
    * NaN pairs are dropped per window and counted (spot NaN or iv NaN); +/-inf, spot <= 0 and
      iv < 0 raise. Fewer than ``min_obs`` (default ``window``) valid pairs or var(ret) = 0 in a
      window gives NaN.

Labels and units
    ``SpotVolBeta`` is "P" (statistical inference on observed history; its provenance names the
    estimator, window, return kind, iv_tag and sample end). ``ShadowGreeks`` mixes labels (contract
    §0.5): delta, gamma, vega, vanna, volga -> (greeks_measure,); beta -> ("P",); delta_shadow,
    gamma_shadow -> (greeks_measure, "P"): a Q sensitivity moved along a P co-movement (owner
    question 5 of the Phase 6 contract). beta is absolute vol (decimal) per unit simple return
    (beta = -0.8: +0.8 vol point per -1% move); Delta_sh in price units per unit of spot, Gamma_sh per
    unit of spot squared (raw calculus, ``dlab.core.result.GREEK_UNITS``). Display of shadow values
    goes only through ``dlab.greeks.units.to_display`` on a GreekVector whose delta / gamma are the
    shadow values (``ShadowGreeks.to_display`` returns a ``ShadowDisplayGreeks`` whose
    ``measures`` maps each display key to its label), so those numbers carry the mixed label above.

Shapes
    ``shadow_greeks`` follows R1: every input 0-d -> Python floats; otherwise read-only arrays of the
    broadcast shape of the Greeks, spot and beta. ``SpotVolBeta`` is a result object (outside R1):
    read-only (n - 1,) arrays in return index and Python-float scalars.

Sources: SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §3.6 (vega contamination, shadow Greeks), §6 A5 (beta by
    rolling OLS of dsigma on dS/S), §7.2 P11; catalog GV.C08; IMPLEMENTATION_PLAN §2.2 greeks/shadow.py,
    §4 Phase 6 (trailing spot-vol beta); Phase 6 interface contract §0.3 GS6, GS7, §0.5, §9.2;
    conventions §7 (point in time); ERRATA GV-05, GV-30, HP-28.

Limitations
    * Linear-in-dS/S0 path only for Delta_sh / Gamma_sh (the log-path gamma is a diagnostic); one beta
      per call (no term structure of betas across expiries).
    * vega_kind "sigma" on vol_basis "bs_iv" only: a Heston sqrt(v0) or Merton diffusion-sigma vega
      does not move with a BS-IV beta (HP-28).
    * The trailing beta is a classical OLS slope; its SE is classical (``hac=True``: Newey-West,
      Bartlett kernel, NW94 lag per window, computed by one ``econometrics.regression.ols`` call per
      window, about 1 ms each). The beta of a short window is noisy (SE ~ sd(eta) / (sd(ret)
      sqrt(window))), and stale IVs bias it toward 0.
    * Shadow Greeks inside surfaces and the R6 shadow-gamma test are Phase 8.
"""
from __future__ import annotations

import math
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

from .._util.arrays import as_float_array
from ..core.result import GreekVector, validate_measure
from . import units as _units
from .units import ConventionSet

__all__ = ["IV_TAGS", "LOOKAHEADS", "SpotVolBeta", "ShadowGreeks", "trailing_spot_vol_beta",
           "shadow_greeks"]

#: semantics of the IV series a beta is estimated from (GS7; ERRATA GV-30)
IV_TAGS = ("fixed_strike", "atm_constant_maturity", "unspecified")
#: accepted lookahead modes (None = point in time)
LOOKAHEADS = (None, "full_sample")

_ZERO_RUN_WARN = 5
_REQUIRED = ("delta", "gamma", "vega", "vanna", "volga")
_SIGNAL_NOTE = ("beta[k] (return index; pair k+1 ends at close k+1) uses the pairs (k - window, k] and "
                "is the value to hold from close k+1; a signal formed on that bar uses beta[k-1]")
_IV_TAG_NOTES = {
    "fixed_strike": ("dsig of one fixed-strike contract's IV: the s that Delta_sh / Gamma_sh "
                     "assume (vega, vanna, volga are fixed-strike derivatives)"),
    "atm_constant_maturity": ("dsig of an ATM constant-maturity IV: a sticky-moneyness beta; it "
                              "differs from the fixed-strike s under a skew (sticky-delta gives the "
                              "opposite sign to the leverage s < 0, sticky strike gives 0; ERRATA "
                              "GV-30)"),
    "unspecified": "IV semantics not stated by the caller (recorded as such)",
}
_BETA_UNITS = MappingProxyType({
    "beta": "absolute vol (decimal) per unit simple return (-0.8: +0.8 vol point per -1% move)",
    "alpha": "absolute vol change (decimal) per pair (the regression intercept; 0 without one)",
    "se": "standard error of beta, same unit as beta",
    "n_obs": "valid (finite) pairs in the window",
    "latest": "the last finite beta, same unit as beta (held from its close)",
    "latest_index": "index of the pair that produced latest",
    "window": "pairs per trailing window",
    "min_obs": "minimum valid pairs for a beta",
})


def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


def _ro(a: Any) -> np.ndarray:
    out = np.array(a, dtype=np.float64)
    out.flags.writeable = False
    return out


def _freeze(x: Any) -> Any:
    if isinstance(x, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in x.items()})
    if isinstance(x, (list, tuple)):
        return tuple(_freeze(v) for v in x)
    if isinstance(x, np.ndarray):
        a = np.array(x)
        a.flags.writeable = False
        return a
    return x


def _is_bool(x: Any) -> bool:
    if isinstance(x, (bool, np.bool_)):
        return True
    try:
        return np.asarray(x).dtype.kind == "b"
    except (TypeError, ValueError):
        return False


def _int_arg(x: Any, name: str, *, lo: int) -> int:
    if _is_bool(x) or not isinstance(x, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {lo}, got {_short(x)}")
    if int(x) < lo:
        raise ValueError(f"{name} must be an integer >= {lo}, got {int(x)}")
    return int(x)


def _bool_arg(x: Any, name: str) -> bool:
    if not isinstance(x, (bool, np.bool_)):
        raise ValueError(f"{name} must be a bool, got {_short(x)}")
    return bool(x)


# --------------------------------------------------------------------------------------------- #
# trailing spot-vol beta
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True, eq=False)
class SpotVolBeta:
    """Trailing spot-vol beta in return index (module docstring). ``beta``, ``alpha``, ``se``,
    ``n_obs``: read-only (n - 1,) arrays, NaN before the first full window; ``dates``: the closing
    date of each pair (or None); ``latest`` / ``latest_index``: the last finite beta and its return
    index (-1 and NaN when none). Label "P" (provenance in ``provenance``)."""

    beta: np.ndarray
    alpha: np.ndarray
    se: np.ndarray
    n_obs: np.ndarray
    dates: np.ndarray | None
    latest: float
    latest_index: int
    window: int
    min_obs: int
    fit_intercept: bool
    return_kind: str
    point_in_time: bool
    lookahead: str | None
    provenance: Mapping[str, Any]
    measure: str
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        if validate_measure(self.measure) != "P":
            raise ValueError(f"SpotVolBeta.measure must be 'P' (a statistic of observed history), "
                             f"got {self.measure!r}")
        if self.lookahead not in LOOKAHEADS:
            raise ValueError(f"SpotVolBeta.lookahead must be one of {LOOKAHEADS}, got "
                             f"{_short(self.lookahead)}")
        if bool(self.point_in_time) and self.lookahead is not None:
            raise ValueError("SpotVolBeta.point_in_time must be False under a lookahead mode")
        arrays = {}
        for name in ("beta", "alpha", "se", "n_obs"):
            a = as_float_array(getattr(self, name), f"SpotVolBeta.{name}")
            if a.ndim != 1:
                raise ValueError(f"SpotVolBeta.{name} must be 1-D, got shape {a.shape}")
            arrays[name] = a
        m = arrays["beta"].size
        if any(a.size != m for a in arrays.values()):
            raise ValueError("SpotVolBeta arrays must share one length (n - 1 pairs)")
        for name, a in arrays.items():
            object.__setattr__(self, name, _ro(a))
        if self.dates is not None:
            d = np.array(self.dates)
            if d.shape != (m,):
                raise ValueError(f"SpotVolBeta.dates must have shape ({m},), got {d.shape}")
            d.flags.writeable = False
            object.__setattr__(self, "dates", d)
        object.__setattr__(self, "latest", float(self.latest))
        object.__setattr__(self, "latest_index", int(self.latest_index))
        object.__setattr__(self, "point_in_time", bool(self.point_in_time))
        object.__setattr__(self, "provenance", _freeze(self.provenance))
        object.__setattr__(self, "units", _freeze(self.units))
        object.__setattr__(self, "diagnostics", _freeze(self.diagnostics))


def _unwrap(x: Any, name: str) -> tuple[Any, Any, str | None]:
    """(values, dates or None, label or None) of an array or a ``dlab.data`` series."""
    if hasattr(x, "dates") and hasattr(x, "values"):
        label = getattr(x, "measure", None)
        if label is not None and label not in ("traded", "P"):
            raise ValueError(f"{name} is labelled {label!r}: a spot-vol beta is a P statistic of "
                             "observed history ('traded' or 'P' series only)")
        return x.values, x.dates, label
    return x, None, None


def _series(x: Any, name: str) -> np.ndarray:
    if isinstance(x, str) or _is_bool(x):
        raise ValueError(f"{name} must be a 1-D array of numbers, got {_short(x)}")
    a = as_float_array(x, name)
    if a.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {a.shape}")
    if np.isinf(a).any():
        raise ValueError(f"{name} must be finite or NaN (+/-inf is not a valid level; NaN marks a "
                         "missing close)")
    return np.array(a, dtype=np.float64)


def _date_array(d: Any, name: str, n: int) -> np.ndarray:
    try:
        a = np.asarray(d)
        if a.dtype.kind != "M":
            a = np.array(d, dtype="datetime64[us]")
        a = a.astype("datetime64[us]")
    except (TypeError, ValueError):
        raise ValueError(f"{name} must hold dates (datetime64, datetime or ISO strings), got "
                         f"{_short(d)}") from None
    if a.ndim != 1 or a.size != n:
        raise ValueError(f"{name} must be 1-D with one date per close ({n}), got shape {a.shape}")
    if np.isnat(a).any():
        raise ValueError(f"{name} must not contain NaT")
    if a.size > 1 and not np.all(a[1:] > a[:-1]):
        raise ValueError(f"{name} must be strictly increasing")
    return a


def _zero_runs(dsig: np.ndarray) -> tuple[int, int]:
    """(number of maximal runs of exactly zero dsig, longest run in pairs); NaN breaks a run."""
    z = np.concatenate(([False], dsig == 0.0, [False]))
    edges = np.flatnonzero(z[1:] != z[:-1])
    if edges.size == 0:
        return 0, 0
    lengths = edges[1::2] - edges[0::2]
    return int(lengths.size), int(lengths.max())


def trailing_spot_vol_beta(spot, iv, *, dates=None, window=60, min_obs=None, fit_intercept=True,
                           hac=False, lookahead=None, iv_tag="unspecified") -> SpotVolBeta:
    """Trailing OLS slope of dsig_j = iv_j - iv_{j-1} on the simple return ret_j = S_j / S_{j-1} - 1
    over the return window (k - window, k] (module docstring; GS7).

    spot, iv: 1-D arrays of closes (or ``dlab.data`` series); dates: None, one (n,) date array for
    both, or (spot_dates, iv_dates) which must be identical (else ValueError naming ``iv``); window:
    pairs per regression (an integer in [p + 1, n - 1], p = 2 with an intercept, 1 without); min_obs:
    valid pairs required (default ``window``); hac: Newey-West SE instead of the classical one;
    lookahead: None (point in time) or "full_sample" (one regression on every pair; labelled
    ``point_in_time=False``); iv_tag: one of ``IV_TAGS``. Returns a ``SpotVolBeta``.
    """
    from ..econometrics.regression import ols, rolling_ols

    s_raw, s_dates, _ = _unwrap(spot, "spot")
    v_raw, v_dates, _ = _unwrap(iv, "iv")
    S = _series(s_raw, "spot")
    V = _series(v_raw, "iv")
    n = S.size
    if n < 2:
        raise ValueError(f"spot must hold at least 2 closes (one pair), got {n}")
    if V.size != n:
        raise ValueError(f"iv must have one value per spot close ({n}), got {V.size}")
    with np.errstate(invalid="ignore"):
        if np.any(S <= 0.0):
            raise ValueError("spot must be > 0 (NaN marks a missing close)")
        if np.any(V < 0.0):
            raise ValueError("iv must be >= 0 (decimal implied vol; NaN marks a missing close)")
    if dates is not None:
        if isinstance(dates, tuple) and len(dates) == 2 and all(np.ndim(d) == 1 for d in dates):
            d_s, d_v = dates
            s_dates = d_s if s_dates is None else s_dates
            v_dates = d_v if v_dates is None else v_dates
            if not (s_dates is d_s and v_dates is d_v):
                raise ValueError("dates: pass either (spot_dates, iv_dates) or dated series, not "
                                 "both")
        else:
            if s_dates is not None or v_dates is not None:
                raise ValueError("dates: the inputs are dated series already; pass dates=None")
            s_dates = v_dates = dates
    sd = None if s_dates is None else _date_array(s_dates, "dates (spot)", n)
    vd = None if v_dates is None else _date_array(v_dates, "dates (iv)", n)
    if sd is not None and vd is not None and not np.array_equal(sd, vd):
        k = int(np.flatnonzero(sd != vd)[0])
        raise ValueError(f"iv dates differ from the spot dates (first at index {k}: spot {sd[k]}, "
                         f"iv {vd[k]}): spot and iv must be aligned on the same closes (GS7)")
    d_all = sd if sd is not None else vd
    fit_intercept = _bool_arg(fit_intercept, "fit_intercept")
    hac = _bool_arg(hac, "hac")
    if lookahead not in LOOKAHEADS:
        raise ValueError(f"lookahead must be one of {LOOKAHEADS}, got {_short(lookahead)}")
    if not (isinstance(iv_tag, str) and iv_tag in IV_TAGS):
        raise ValueError(f"iv_tag must be one of {IV_TAGS}, got {_short(iv_tag)}")
    p = 2 if fit_intercept else 1
    w = _int_arg(window, "window", lo=p + 1)
    mo = None if min_obs is None else _int_arg(min_obs, "min_obs", lo=p + 1)
    with np.errstate(invalid="ignore"):
        ret = S[1:] / S[:-1] - 1.0
        dsig = V[1:] - V[:-1]
    m = ret.size
    if lookahead is None:
        ro = rolling_ols(dsig, ret, window=w, min_obs=mo, fit_intercept=fit_intercept)
        beta, alpha, se, n_obs = (np.array(a) for a in (ro.beta, ro.alpha, ro.se_beta, ro.n_obs))
        estimator = "rolling_ols"
    else:                         # one regression on every pair: the requested window is not used
        mo_full = p + 1 if mo is None else mo
        ro = rolling_ols(dsig, ret, window=m, min_obs=mo_full, fit_intercept=fit_intercept)
        beta, alpha, se, n_obs = (np.full(m, float(a[-1]))
                                  for a in (ro.beta, ro.alpha, ro.se_beta, ro.n_obs))
        w, mo = m, mo_full
        estimator = "rolling_ols (full sample: one regression on every pair)"
    se_kind = "classical"
    hac_lags: list[int] = []
    if hac:
        se_kind = "HAC (Newey-West, Bartlett kernel, NW94 lag per window)"
        if lookahead is None:
            idx = np.flatnonzero(np.isfinite(beta))
            for k in idx.tolist():
                lo = k - w + 1
                res = ols(dsig[lo:k + 1], ret[lo:k + 1], add_constant=fit_intercept, cov="HAC",
                          missing="drop")
                se[k] = float(res.bse[-1])
                hac_lags.append(int(res.lags))
        elif math.isfinite(float(beta[-1])):
            res = ols(dsig, ret, add_constant=fit_intercept, cov="HAC", missing="drop")
            se[:] = float(res.bse[-1])
            hac_lags.append(int(res.lags))
    finite = np.flatnonzero(np.isfinite(beta))
    latest_index = int(finite[-1]) if finite.size else -1
    latest = float(beta[latest_index]) if finite.size else math.nan
    count, longest = _zero_runs(dsig)
    msgs: list[str] = []
    if longest >= _ZERO_RUN_WARN:
        msg = (f"iv has {count} run(s) of exactly unchanged values, the longest {longest} pairs "
               f"(>= {_ZERO_RUN_WARN}): stale quotes bias the spot-vol beta toward 0 (GS7)")
        msgs.append(msg)
        warnings.warn(msg, UserWarning, stacklevel=2)
    pair_dates = None if d_all is None else d_all[1:]
    if d_all is not None:
        sample_end: Any = str(d_all[-1])
    else:
        sample_end = n - 1
    point_in_time = lookahead is None
    provenance = {
        "estimator": estimator, "window": w, "min_obs": int(ro.min_obs),
        "return_kind": "simple", "iv_tag": iv_tag, "sample_end": sample_end,
        "fit_intercept": fit_intercept, "se_kind": se_kind, "lookahead": lookahead,
        "point_in_time": point_in_time, "latest_index": latest_index,
        "latest_date": None if (pair_dates is None or latest_index < 0)
        else str(pair_dates[latest_index]),
    }
    rd = ro.diagnostics
    diagnostics = {
        "n_pairs": m, "n_nan_pairs": int(rd["n_nan_pairs"]), "var_x_zero": int(rd["var_x_zero"]),
        "n_insufficient": int(rd["n_insufficient"]),
        "first_valid_index": rd["first_valid_index"] if point_in_time else
        (latest_index if latest_index >= 0 else None),
        "zero_dsig_runs": {"count": count, "longest": longest}, "warnings": tuple(msgs),
        "se_kind": se_kind, "hac_lags": tuple(hac_lags), "signal_note": _SIGNAL_NOTE,
        "iv_tag_note": _IV_TAG_NOTES[iv_tag],
        "lookahead_note": None if point_in_time else
        "full-sample beta (look-ahead): a diagnostic, never a point-in-time signal",
    }
    return SpotVolBeta(beta=beta, alpha=alpha, se=se, n_obs=n_obs, dates=pair_dates,
                       latest=latest, latest_index=latest_index, window=w, min_obs=int(ro.min_obs),
                       fit_intercept=fit_intercept, return_kind="simple",
                       point_in_time=point_in_time, lookahead=lookahead, provenance=provenance,
                       measure="P", units=_BETA_UNITS, diagnostics=diagnostics)


# --------------------------------------------------------------------------------------------- #
# shadow Greeks
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, eq=False, repr=False)
class ShadowDisplayGreeks(_units.DisplayGreeks):
    """A ``dlab.greeks.units.DisplayGreeks`` that also carries a measure label per display key
    (``measures``: display key -> label tuple). Returned by ``ShadowGreeks.to_display``: the delta /
    gamma keys scale Delta_sh / Gamma_sh, a Q sensitivity moved along a P co-movement, so they carry
    ``(greeks_measure, "P")``; vega / vanna / volga keys carry ``(greeks_measure,)`` (contract
    §0.5, §9.2). Everything else (``from_display``, ``with_units``, units) is the base class's."""

    measures: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        super().__post_init__()
        if not isinstance(self.measures, Mapping):
            raise ValueError(f"measures must be a mapping of display key -> label tuple, got "
                             f"{type(self.measures).__name__}")
        if set(self.measures) != set(self.values):
            raise ValueError(f"measures must label exactly the display keys {sorted(self.values)}, "
                             f"got {sorted(self.measures)}")
        clean: dict[str, tuple[str, ...]] = {}
        for key in self.values:
            lab = self.measures[key]
            if not (isinstance(lab, tuple) and lab and all(isinstance(x, str) for x in lab)):
                raise ValueError(f"measures[{key!r}] must be a non-empty tuple of labels, got "
                                 f"{_short(lab)}")
            clean[key] = tuple(validate_measure(x) for x in lab)
        object.__setattr__(self, "measures", MappingProxyType(clean))

    def __repr__(self) -> str:
        body = ", ".join(f"{k}={v!r} [{self.units[k]}] {self.measures[k]}"
                         for k, v in self.values.items())
        return (f"ShadowDisplayGreeks({body}; spot={self.spot!r}, quantity={self.quantity!r}, "
                f"multiplier={self.multiplier!r}, vega_kind={self.vega_kind!r}, "
                f"conventions={self.conventions!r})")


@dataclass(frozen=True, kw_only=True, eq=False)
class ShadowGreeks:
    """Shadow Delta / Gamma and their inputs (module docstring). Values follow R1 (Python floats for
    all-0-d input, else read-only arrays of the broadcast shape). Mixed labels in ``measures``."""

    delta_shadow: Any
    gamma_shadow: Any
    delta: Any
    gamma: Any
    vega: Any
    vanna: Any
    volga: Any
    beta: Any
    spot: Any
    vol_basis: str
    beta_provenance: Mapping[str, Any]
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        for name in ("delta_shadow", "gamma_shadow", "delta", "gamma", "vega", "vanna", "volga",
                     "beta", "spot"):
            v = getattr(self, name)
            if isinstance(v, np.ndarray):
                object.__setattr__(self, name, _ro(v))
        object.__setattr__(self, "beta_provenance", _freeze(self.beta_provenance))
        object.__setattr__(self, "measures", _freeze(self.measures))
        object.__setattr__(self, "units", _freeze(self.units))
        object.__setattr__(self, "diagnostics", _freeze(self.diagnostics))

    def to_display(self, *, quantity: Any = 1.0, multiplier: Any = 1.0,
                   conventions: ConventionSet = ConventionSet()) -> ShadowDisplayGreeks:
        """``dlab.greeks.units.to_display`` of a GreekVector whose delta / gamma are the SHADOW values
        (vega, vanna, volga unchanged), returned as a ``ShadowDisplayGreeks``: its ``measures`` maps
        each delta / gamma display key to ``self.measures["delta_shadow"]`` / ``["gamma_shadow"]``
        (the mixed (Q, P) label) and each vega / vanna / volga key to that Greek's label."""
        gv = GreekVector(delta=self.delta_shadow, gamma=self.gamma_shadow, vega=self.vega,
                         vanna=self.vanna, volga=self.volga, vega_kind="sigma")
        d = _units.to_display(gv, spot=self.spot, quantity=quantity, multiplier=multiplier,
                              conventions=conventions)
        src_label = {"delta": "delta_shadow", "gamma": "gamma_shadow", "vega": "vega",
                     "vanna": "vanna", "volga": "volga"}
        measures = {k: self.measures[src_label[_units.DISPLAY_SOURCES[k]]] for k in d.values}
        return ShadowDisplayGreeks(d.values, spot=d.spot, quantity=d.quantity,
                                   multiplier=d.multiplier, conventions=d.conventions,
                                   vega_kind=d.vega_kind, measures=measures)


def _greek(greeks: GreekVector, name: str) -> np.ndarray:
    v = getattr(greeks, name)
    if v is None:
        raise ValueError(f"greeks.{name} is required: shadow Greeks need delta, gamma, vega, vanna "
                         "and volga (bsm order >= 2); it is None")
    a = as_float_array(v, f"greeks.{name}")
    if np.isinf(a).any():
        raise ValueError(f"greeks.{name} must be finite or NaN, got inf")
    return a


def shadow_greeks(greeks, *, spot, beta, greeks_measure="Q", vol_basis="bs_iv") -> ShadowGreeks:
    """Delta_sh = Delta + (s/S) vega and Gamma_sh = Gamma + 2 (s/S) vanna + (s/S)^2 volga (s = beta).

    greeks: a GreekVector with delta, gamma, vega, vanna, volga (order >= 2; a missing field raises
    naming it), ``vega_kind="sigma"``; vol_basis: "bs_iv" only (a model-parameter vol basis raises,
    HP-28); spot: > 0 (scalar or array); beta: a float, an array (broadcast) or a ``SpotVolBeta``
    (its ``latest``); greeks_measure: the pricer's Q label of the Greeks. R1 shapes. Diagnostics:
    ``eta_coefficient`` = vanna + (s/S) volga (GV-05) and ``log_path_gamma`` = Gamma_sh - s vega / S^2.
    """
    if not isinstance(greeks, GreekVector):
        raise ValueError(f"greeks must be a dlab.core.GreekVector of raw Greeks, got "
                         f"{type(greeks).__name__}")
    if greeks.vega_kind != "sigma":
        raise ValueError(f"greeks.vega_kind must be 'sigma' (a BS implied-vol vega that a spot-vol "
                         f"beta can move), got {greeks.vega_kind!r} (ERRATA HP-28)")
    if not (isinstance(vol_basis, str) and vol_basis == "bs_iv"):
        raise ValueError(f"vol_basis must be 'bs_iv': a spot-vol beta moves the BS implied vol, not "
                         f"a model parameter such as {_short(vol_basis)} (contract L11, ERRATA "
                         "HP-28)")
    if not isinstance(greeks_measure, str):
        raise ValueError(f"greeks_measure must be a Q label string, got {_short(greeks_measure)}")
    gm = validate_measure(greeks_measure)
    if not (gm == "Q" or gm.startswith("Q-model")):
        raise ValueError(f"greeks_measure must be a pricing (Q) label ('Q', 'Q-model:<id>', "
                         f"'Q-model-free'), got {gm!r}")
    g = {name: _greek(greeks, name) for name in _REQUIRED}
    if _is_bool(spot):
        raise ValueError(f"spot must be a real number > 0, got the boolean {_short(spot)}")
    S = as_float_array(spot, "spot")
    if np.isinf(S).any():
        raise ValueError("spot must be finite or NaN, got inf")
    with np.errstate(invalid="ignore"):
        if np.any(S <= 0.0):
            raise ValueError("spot must be > 0 (NaN marks a missing value)")
    if isinstance(beta, SpotVolBeta):
        if not math.isfinite(beta.latest):
            raise ValueError("beta: the SpotVolBeta holds no finite estimate (latest is NaN)")
        b = np.asarray(beta.latest, dtype=np.float64)
        prov = {"source": "SpotVolBeta", "latest": beta.latest, **dict(beta.provenance),
                "measure": beta.measure}
        scalar_beta = True
    else:
        if _is_bool(beta) or beta is None:
            raise ValueError(f"beta must be a real number, an array or a SpotVolBeta, got "
                             f"{_short(beta)}")
        b = as_float_array(beta, "beta")
        if np.isinf(b).any():
            raise ValueError("beta must be finite or NaN, got inf")
        prov = {"source": "given", "kind": "scalar" if b.ndim == 0 else "array",
                "point_in_time": None}
        scalar_beta = b.ndim == 0
    scalar = scalar_beta and S.ndim == 0 and all(a.ndim == 0 for a in g.values())
    try:
        arrs = np.broadcast_arrays(g["delta"], g["gamma"], g["vega"], g["vanna"], g["volga"], S, b)
    except ValueError:
        raise ValueError("greeks, spot and beta do not broadcast to a common shape: "
                         f"{[a.shape for a in (*g.values(), S, b)]}") from None
    D, G, Ve, Va, Vo, SS, B = (np.array(a, dtype=np.float64) for a in arrs)
    k = B / SS
    d_sh = D + k * Ve
    g_sh = G + 2.0 * k * Va + k * k * Vo
    eta = Va + k * Vo
    log_g = g_sh - B * Ve / (SS * SS)

    def out(a: np.ndarray) -> Any:
        return float(a.reshape(-1)[0]) if scalar else a

    measures = {"delta": (gm,), "gamma": (gm,), "vega": (gm,), "vanna": (gm,), "volga": (gm,),
                "beta": ("P",), "delta_shadow": (gm, "P"), "gamma_shadow": (gm, "P")}
    units = {
        "delta_shadow": ("dV/dS along sigma(S) = sigma0 + beta (S - S0)/S0 (total derivative at "
                         "S0): price units per 1 unit of spot"),
        "gamma_shadow": ("d2V/dS2 along sigma(S) = sigma0 + beta (S - S0)/S0 (total derivative at "
                         "S0): price units per (1 unit of spot)^2"),
        "delta": "dV/dS: price units per 1 unit of spot",
        "gamma": "d2V/dS2: price units per (1 unit of spot)^2",
        "vega": "dV/dsigma: price units per 1.00 of the BS implied vol",
        "vanna": "d2V/dS dsigma: price units per unit of spot per 1.00 of the BS implied vol",
        "volga": "d2V/dsigma2: price units per (1.00 of the BS implied vol)^2",
        "beta": _BETA_UNITS["beta"],
        "spot": "currency per share of the underlying",
    }
    diagnostics = {
        "eta_coefficient": out(eta), "log_path_gamma": out(log_g),
        "path": "linear in dS/S0: sigma(S) = sigma0 + beta (S - S0)/S0 (GS6)",
        "gv05_note": ("eta coefficient (vega + [vanna + (beta/S) volga] dS) eta; the spec's "
                      "(vega + vanna dS) omits the volga cross term (ERRATA GV-05)"),
        "log_path_note": "along sigma0 + beta ln(S/S0): d2V/dS2 = gamma_shadow - beta vega / S^2",
        "measures": {"eta_coefficient": (gm, "P"), "log_path_gamma": (gm, "P")},
        "greeks_measure": gm, "vega_kind": "sigma",
    }
    return ShadowGreeks(delta_shadow=out(d_sh), gamma_shadow=out(g_sh), delta=out(D), gamma=out(G),
                        vega=out(Ve), vanna=out(Va), volga=out(Vo), beta=out(B), spot=out(SS),
                        vol_basis="bs_iv", beta_provenance=prov, measures=measures, units=units,
                        diagnostics=diagnostics)
