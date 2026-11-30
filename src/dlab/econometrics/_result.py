"""``StatTestResult``: the frozen result of every statistical test in ``dlab.econometrics`` [M].

Purpose
    One tidy result type (SPEC_DERIVATIVES_LAB §6.10: "statistic, p-value, lags, conclusion string") for
    the time-series tests of ``timeseries_tests`` (ADF, KPSS, Ljung-Box / Box-Pierce, ARCH-LM,
    Engle-Granger) and the Wald test of ``regression.wald_test`` (Phase 6 contract §3.1, EC8). It lives in
    this private module so ``regression`` and ``timeseries_tests`` both import it without importing each
    other (contract §3; recorded deviation from the four-file layout of IMPLEMENTATION_PLAN §2.2). The
    package re-exports it at gate G10. The class is not called ``TestResult``: pytest would try to collect
    a ``Test*`` class imported into a test module (EC8).

Fields (keyword-only; contract §3.1)
    name              one of ``STAT_TEST_NAMES``: "adf", "kpss", "ljung_box", "box_pierce", "arch_lm",
                      "engle_granger", "wald".
    statistic         the test statistic, a Python float.
    pvalue            the p-value in [0, 1], a Python float.
    critical_values   read-only mapping significance level -> critical value on the scale of
                      ``statistic``; keys are levels written "<number>%" with 0 < number < 100 ("1%", "2.5%",
                      "5%", "10%"); insertion order kept; values finite Python floats. Default ``EMPTY``
                      (Ljung-Box, ARCH-LM and Wald report none).
    lags              int >= 0 (ADF: the lag used; KPSS: the long-run-variance lag; Ljung-Box: h; ARCH-LM:
                      q) or None (Wald).
    nobs              int >= 1: observations used by the statistic (the final test regression for ADF / EG).
    regression        the deterministic terms, constrained by ``name`` (``REGRESSIONS``): "n" / "c" / "ct"
                      for "adf"; "c" / "ct" for "kpss" and "engle_granger" (the cointegrating regression's
                      trend); None for the others.
    null_hypothesis   non-empty text. None (default) -> the standard text of ``NULL_HYPOTHESES`` for
                      (name, regression); a caller may state a more specific one.
    conclusion_5pct   derived from ``pvalue`` (rule below). None (default) -> derived; a given value must
                      equal the derived one, else ValueError naming ``conclusion_5pct``.
    measure           the label of the tested series (contract §0.5, EC8): inherited from a ``ReturnSeries`` /
                      ``PriceSeries.log_returns()`` / ``RVSeries`` input, ``"P"`` for raw arrays (default),
                      e.g. ``"Q"`` on Q-simulated paths. ``"traded"`` is refused: inference on observed data
                      is P, so a ``PriceSeries`` tested as levels gives ``"P"``; the test functions map the
                      label and the result refuses ``"traded"`` so the rule cannot be skipped silently.
    units             read-only mapping field -> unit text; the defaults (``UNITS``) cover every numeric
                      field and are updated by the given entries (any str key: a test may add units for its
                      diagnostics entries).
    diagnostics       read-only deep copy (mappings -> ``MappingProxyType``, lists / tuples -> tuples, sets ->
                      frozensets, arrays -> read-only copies); str keys. ``diagnostics["code"]`` (a non-empty
                      str, or a tuple whose first non-empty str is the reason) is REQUIRED when ``statistic``
                      or ``pvalue`` is NaN.

Conclusion rule (EC8; the only equation here)
    conclusion_5pct = "reject H0 at 5%"         if pvalue <  0.05
                      "do not reject H0 at 5%"  if pvalue >= 0.05
                      "undetermined at 5% (p-value is NaN)"   if pvalue is NaN (with a reason code)
    Strict inequality: a statistic strictly beyond its critical value rejects, the rule of statarb's
    ``cointegrated_5pct`` (``adf_stat < crit``); p = 0.05 exactly does not reject.

Units
    Test statistics are dimensionless (contract §0.5): a t-ratio for "adf" / "engle_granger", the KPSS eta
    (partial-sum variance ratio), chi-square statistics for "ljung_box", "box_pierce", "arch_lm" (LM form)
    and "wald". ``pvalue`` is a probability. ``critical_values`` are on the statistic's scale, keyed by
    significance level. ``lags`` count observations of the input series; ``nobs`` counts observations.

Validation (contract §0.2 D-inf, §0.5; AGENTS "no silent failure")
    Every field is checked at construction and a ValueError names the field. ``statistic`` and ``pvalue``
    accept Python / numpy reals and 0-d arrays; bools, None, strings, complex numbers and arrays of size other
    than one are refused; +/-inf raises. NaN is allowed only with ``diagnostics["code"]``, and a NaN
    ``statistic`` forces a NaN ``pvalue`` (a p-value without a statistic would be a plausible-looking wrong
    number). ``lags`` / ``nobs`` accept Python / numpy ints (bools and floats refused). ``measure`` goes
    through ``dlab.core.result.validate_measure``. The object is outside R1: it is a result object whose
    scalars are Python floats and ints (contract §0.1 R1).

    The dataclass is ``frozen=True, kw_only=True, eq=False`` (identity equality and hashing, the rule for
    every result type, §0.5). ``as_dict()`` returns a plain-dict copy (``StatTestResult(**r.as_dict())``
    rebuilds and re-validates it); pickling and ``copy`` / ``deepcopy`` go through the same route, so the
    ``MappingProxyType`` fields do not block them.

Sources: Phase 6 interface contract §0.1 (R1), §0.2 (D-inf, D-measure), §0.3 EC1, EC8, §0.5 (label table row
    "StatTestResult", dataclass rules), §3, §3.1, §3.2 (test_stat_test_result.py; "labels" row), §12 deviation
    (2); SPEC_DERIVATIVES_LAB §3.10, §6.10 (tidy results with a conclusion string);
    specs/COMPONENT_CATALOG.md MS.C29, GV.C22; IMPLEMENTATION_PLAN.md §1.5, §2.2; docs/conventions.md §4
    (measure labels). ERRATA: none apply to the schema itself (the tests that fill it cite theirs).

Limitations
    * The conclusion follows the p-value, which is authoritative (EC8). For ADF and Engle-Granger the p-value
      (MacKinnon 1994) and the critical values (MacKinnon 2010) are two separate response surfaces that agree
      at the tabulated levels only to about 2e-4 in p (G-MACK self-consistency), so within that band around
      the 5% critical value ``statistic < critical_values["5%"]`` and ``conclusion_5pct`` can disagree. A KPSS
      p-value clamped to the table range [0.01, 0.10] (flagged by the test in ``diagnostics``) still gives the
      right conclusion, because the clamp never crosses 0.05.
    * ``dataclasses.replace`` re-validates. Changing ``pvalue`` keeps the old ``conclusion_5pct``, which then
      disagrees and raises: pass ``conclusion_5pct=None`` with the new p-value to re-derive it.
    * Only the 5% conclusion is stored; other levels are read from ``pvalue``.
    * The per-name ``regression`` sets follow the Phase 6 scope (MacKinnon tables for "n" / "c" / "ct" with
      N = 1 and "c" / "ct" with N = 2, EC5); a new test or trend term extends ``STAT_TEST_NAMES`` /
      ``REGRESSIONS`` here.
"""
from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, fields, field
from types import MappingProxyType
from typing import Any

import numpy as np

from ..core.result import validate_measure
from ..core.snapshot import EMPTY

__all__ = ["StatTestResult"]

#: test names of contract §3.1
STAT_TEST_NAMES: tuple[str, ...] = ("adf", "kpss", "ljung_box", "box_pierce", "arch_lm", "engle_granger",
                                    "wald")
#: allowed ``regression`` values per test name (None: the test has no deterministic-term choice)
REGRESSIONS: Mapping[str, tuple[str | None, ...]] = MappingProxyType({
    "adf": ("n", "c", "ct"),
    "kpss": ("c", "ct"),
    "engle_granger": ("c", "ct"),
    "ljung_box": (None,),
    "box_pierce": (None,),
    "arch_lm": (None,),
    "wald": (None,),
})
#: the significance level of ``conclusion_5pct`` (reject iff pvalue < SIGNIFICANCE_5PCT)
SIGNIFICANCE_5PCT = 0.05
CONCLUSION_REJECT = "reject H0 at 5%"
CONCLUSION_DO_NOT_REJECT = "do not reject H0 at 5%"
CONCLUSION_UNDETERMINED = "undetermined at 5% (p-value is NaN)"
CONCLUSIONS: tuple[str, ...] = (CONCLUSION_REJECT, CONCLUSION_DO_NOT_REJECT, CONCLUSION_UNDETERMINED)

_LB_NULL = "no autocorrelation at lags 1..h (rho_1 = ... = rho_h = 0)"
#: default null hypotheses, keyed by (name, regression)
NULL_HYPOTHESES: Mapping[tuple[str, str | None], str] = MappingProxyType({
    **{("adf", reg): "the series has a unit root (rho = 0 in the ADF regression)"
       for reg in ("n", "c", "ct")},
    ("kpss", "c"): "the series is level stationary",
    ("kpss", "ct"): "the series is trend stationary",
    **{("engle_granger", reg): "no cointegration (the cointegrating-regression residual has a unit root)"
       for reg in ("c", "ct")},
    ("ljung_box", None): _LB_NULL,
    ("box_pierce", None): _LB_NULL,
    ("arch_lm", None): "no ARCH effects (the coefficients of e_{t-1}^2 .. e_{t-q}^2 in the auxiliary "
                       "regression of e_t^2 are all 0)",
    ("wald", None): "R beta = r (the linear restrictions hold)",
})
#: default unit texts; every numeric field has one (contract §0.5, §11 labels test)
UNITS: Mapping[str, str] = MappingProxyType({
    "statistic": "dimensionless test statistic (t-ratio for adf / engle_granger; KPSS eta; chi-square for "
                 "ljung_box / box_pierce / arch_lm / wald)",
    "pvalue": "probability in [0, 1] under H0 (dimensionless)",
    "critical_values": "same scale as statistic, keyed by significance level ('5%' = 0.05)",
    "lags": "number of lags, in observations of the input series",
    "nobs": "number of observations used by the statistic",
})

_LEVEL = re.compile(r"[0-9]+(?:\.[0-9]+)?%")


# --------------------------------------------------------------------------------------------- #
# validation helpers
# --------------------------------------------------------------------------------------------- #
def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


def _is_bool(x: Any) -> bool:
    return isinstance(x, (bool, np.bool_))


def _real(x: Any, name: str) -> float:
    """A real scalar as a Python float (NaN passes; +/-inf, bools, None, str, complex, arrays refused)."""
    if isinstance(x, np.ndarray) and x.ndim == 0:
        x = x[()]
    if x is None or _is_bool(x) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a real number, got {_short(x)}")
    v = float(x)
    if math.isinf(v):
        raise ValueError(f"{name} must not be +/-inf (contract §0.2 D-inf), got {v!r}")
    return v


def _int(x: Any, name: str, *, lower: int) -> int:
    """A Python int >= lower (numpy integers accepted; bools and floats refused)."""
    if _is_bool(x) or not isinstance(x, (int, np.integer)):
        raise ValueError(f"{name} must be an int >= {lower}, got {_short(x)}")
    v = int(x)
    if v < lower:
        raise ValueError(f"{name} must be an int >= {lower}, got {v}")
    return v


def _critical_values(m: Any) -> Mapping[str, float]:
    if not isinstance(m, Mapping):
        raise ValueError(f"critical_values must be a mapping level -> value such as {{'5%': -2.86}} "
                         f"(EMPTY where none), got {_short(m)}")
    out: dict[str, float] = {}
    for k, v in m.items():
        ok = isinstance(k, str) and _LEVEL.fullmatch(k) is not None and 0.0 < float(k[:-1]) < 100.0
        if not ok:
            raise ValueError(f"critical_values keys must be significance levels written '<number>%' with "
                             f"0 < number < 100 (e.g. '1%', '2.5%', '5%', '10%'), got {k!r}")
        val = _real(v, f"critical_values[{k!r}]")
        if math.isnan(val):
            raise ValueError(f"critical_values[{k!r}] must be finite (omit a level that has no value), "
                             f"got nan")
        out[k] = val
    return MappingProxyType(out)


def _freeze(x: Any) -> Any:
    """Read-only deep copy: mappings -> MappingProxyType, lists / tuples -> tuples, sets -> frozensets,
    ndarrays -> read-only copies; everything else as is."""
    if isinstance(x, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in x.items()})
    if isinstance(x, (list, tuple)):
        return tuple(_freeze(v) for v in x)
    if isinstance(x, (set, frozenset)):
        return frozenset(x)
    if isinstance(x, np.ndarray):
        a = x.copy()
        a.setflags(write=False)
        return a
    return x


def _thaw(x: Any) -> Any:
    """Plain copy of a frozen tree: mappings -> dicts, tuples -> tuples, ndarrays -> writable copies."""
    if isinstance(x, Mapping):
        return {k: _thaw(v) for k, v in x.items()}
    if isinstance(x, tuple):
        return tuple(_thaw(v) for v in x)
    if isinstance(x, np.ndarray):
        return x.copy()
    return x


def _diagnostics(d: Any) -> Mapping[str, Any]:
    if not isinstance(d, Mapping):
        raise ValueError(f"diagnostics must be a mapping with str keys, got {_short(d)}")
    for k in d:
        if not isinstance(k, str):
            raise ValueError(f"diagnostics keys must be str, got {k!r}")
    return _freeze(d)


def _reason_code(diag: Mapping[str, Any]) -> str | None:
    """The reason code: a non-empty str, or the first non-empty str of a tuple of codes."""
    c = diag.get("code")
    if isinstance(c, str):
        return c or None
    if isinstance(c, tuple):
        for e in c:
            if isinstance(e, str) and e:
                return e
    return None


def _units(given: Any) -> Mapping[str, str]:
    if not isinstance(given, Mapping):
        raise ValueError(f"units must be a mapping str -> str, got {_short(given)}")
    out = dict(UNITS)
    for k, v in given.items():
        if not isinstance(k, str) or not k:
            raise ValueError(f"units keys must be non-empty str, got {k!r}")
        if not isinstance(v, str) or not v.strip():
            raise ValueError(f"units[{k!r}] must be a non-empty str, got {_short(v)}")
        out[k] = v
    return MappingProxyType(out)


def _conclusion(p: float) -> str:
    if math.isnan(p):
        return CONCLUSION_UNDETERMINED
    return CONCLUSION_REJECT if p < SIGNIFICANCE_5PCT else CONCLUSION_DO_NOT_REJECT


def _rebuild(state: dict[str, Any]) -> StatTestResult:
    """Pickle / copy support: rebuild (and re-validate) from ``as_dict()``."""
    return StatTestResult(**state)


# --------------------------------------------------------------------------------------------- #
# the result type
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True, eq=False)
class StatTestResult:
    """Result of one statistical test (contract §3.1, EC8); see the module docstring for every field.

    ``conclusion_5pct`` is "reject H0 at 5%" iff ``pvalue < 0.05``, "do not reject H0 at 5%" otherwise,
    and "undetermined at 5% (p-value is NaN)" for a NaN p-value (allowed only with ``diagnostics["code"]``).
    ``measure`` is the tested series' label (default "P"; "traded" refused: inference on observed data is P).
    """

    name: str
    statistic: float
    pvalue: float
    critical_values: Mapping[str, float] = field(default_factory=lambda: EMPTY)
    lags: int | None
    nobs: int
    regression: str | None
    null_hypothesis: str | None = None
    conclusion_5pct: str | None = None
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: EMPTY)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        put = object.__setattr__
        name = self.name
        if not isinstance(name, str) or name not in STAT_TEST_NAMES:
            raise ValueError(f"name must be one of {STAT_TEST_NAMES}, got {_short(name)}")
        regression = self.regression
        allowed = REGRESSIONS[name]
        if not (regression is None or isinstance(regression, str)) or regression not in allowed:
            raise ValueError(f"regression must be one of {allowed} for name {name!r}, got "
                             f"{_short(regression)}")

        diagnostics = _diagnostics(self.diagnostics)
        put(self, "diagnostics", diagnostics)
        statistic = _real(self.statistic, "statistic")
        pvalue = _real(self.pvalue, "pvalue")
        if not math.isnan(pvalue) and not 0.0 <= pvalue <= 1.0:
            raise ValueError(f"pvalue must lie in [0, 1], got {pvalue!r}")
        if math.isnan(statistic) and not math.isnan(pvalue):
            raise ValueError(f"pvalue must be NaN when statistic is NaN (a p-value without a statistic), "
                             f"got {pvalue!r}")
        if (math.isnan(statistic) or math.isnan(pvalue)) and _reason_code(diagnostics) is None:
            which = "statistic" if math.isnan(statistic) else "pvalue"
            raise ValueError(f"{which} is NaN: diagnostics['code'] must name the reason (a non-empty str; "
                             f"AGENTS: no silent failure), got {_short(diagnostics.get('code'))}")
        put(self, "statistic", statistic)
        put(self, "pvalue", pvalue)

        put(self, "critical_values", _critical_values(self.critical_values))
        if self.lags is not None:
            put(self, "lags", _int(self.lags, "lags", lower=0))
        put(self, "nobs", _int(self.nobs, "nobs", lower=1))

        null = self.null_hypothesis
        if null is None:
            null = NULL_HYPOTHESES[(name, regression)]
        elif not isinstance(null, str) or not null.strip():
            raise ValueError(f"null_hypothesis must be a non-empty str (or None for the standard text), "
                             f"got {_short(null)}")
        put(self, "null_hypothesis", null)

        derived = _conclusion(pvalue)
        given = self.conclusion_5pct
        if given is not None and given != derived:
            raise ValueError(f"conclusion_5pct must agree with pvalue vs 0.05 (contract EC8): pvalue "
                             f"{pvalue!r} gives {derived!r}, got {_short(given)} (pass None to derive it)")
        put(self, "conclusion_5pct", derived)

        measure = validate_measure(self.measure)
        if measure == "traded":
            raise ValueError("measure 'traded' is not a test label: statistical inference on observed data "
                             "is P (contract EC8); a PriceSeries tested as levels gives measure='P'")
        put(self, "measure", measure)
        put(self, "units", _units(self.units))

    def as_dict(self) -> dict[str, Any]:
        """A plain-dict copy of every field (nested mappings as dicts, arrays as writable copies);
        ``StatTestResult(**r.as_dict())`` rebuilds and re-validates the result."""
        return {f.name: _thaw(getattr(self, f.name)) for f in fields(self)}

    def __reduce__(self) -> tuple[Any, tuple[dict[str, Any]]]:
        return (_rebuild, (self.as_dict(),))
