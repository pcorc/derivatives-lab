"""Greek P&L figures: F3 sign table, F4 value curve, F5 waterfall and the Taylor-error heat map.

Purpose
    The infographic behind SPEC_GREEK_PNL_ATTRIBUTION shows a "Greeks at a Glance" sign table (F3),
    a schematic value curve with tangent deltas (F4) and the combined P&L approximation (F5). This
    module computes the data those figures need, from dlab's own pricer and attribution engine, as
    pure-numpy objects that carry a measure label, units and a caption stating every parameter;
    the ``plot_*`` functions only draw them (matplotlib, the [plot] extra). No number in a figure
    is typed in by hand (SPEC §8 Phase 4 acceptance).

API (contract §11)
    COMPONENT_COLORS                 re-export of ``dlab.viz._style.COMPONENT_COLORS`` (the same object)
    F3_GREEKS = ("delta", "gamma", "vega", "theta")       the F3 rows
    TYPICAL_SIGNS                    right -> {greek: ±1}: the printed F3 column (call), textbook (put)
    COUNTEREXAMPLE_CELLS             the SPEC §4.3 caveat cells (contract §11 parameters)
    F4_LABELS                        the three F4 annotation texts, verbatim (OBSERVED)
    sign_table_data(*, moneyness=(0.8,0.9,1.0,1.1,1.2), maturities=(1/12,0.25,0.5,1.0), r=0.05,
                    q=0.0, sigma=0.2, right="call", counterexamples=True) -> SignTable
    value_curve_data(*, K=100.0, sigma=INFERRED_SIGMA, tau=INFERRED_TAU, r=0.0, q=0.0,
                     spots=(85.0, 100.0, 115.0), s_range=(0.6, 1.4), n=241) -> ValueCurve
    waterfall_data(result, *, position_id=None, by=None, group=None, method=None) -> Waterfall
    plot_sign_table(table, *, ax=None) -> Figure                       (F3)
    plot_value_curve(curve, *, greeks_panel=True) -> Figure            (F4)
    plot_waterfall(wf, *, ax=None, title=None) -> Figure               (F5)
    plot_taylor_error_heatmap(grid, *, ax=None, relative=False) -> Figure
    save_figure(fig, path) -> pathlib.Path
    Every plot function returns the matplotlib Figure it drew on (``ax.figure`` when ``ax`` is
    given). Without ``ax`` it creates the figure through pyplot and draws the data object's caption
    under the plot; with ``ax`` the caller owns the layout and the caption (``.caption``).

F5 waterfall (SPEC §4.5 [PROPOSED] reproduction; contract §11, §9.1)
    ``waterfall_data`` reads the explain, residual and actual rows of ONE method block (default
    ``result.config.method``; a cross-check block holds held positions only) for one position
    (``position_id``), one group (``by`` = id fields, ``group`` = their labels, e.g.
    ``by="structure_id", group="4LEG"``) or every held position (neither). Bars in role order:
    the explain components in row order (the method's order: Taylor terms; or the step-wise order;
    Shapley time, spot, vol, rate, div; "full" = the single component "other"), then the residual,
    then the total (= actual). Each bar is the math.fsum of its rows, so
        Σ explain bars + residual = total   (rel 1e-12 of Σ|bars|; recorded in diagnostics)
    because every position's residual row is actual − Σ explain. A NaN row makes its bar NaN (L10:
    never filled); the explained sum, the running total after it and (by construction) the residual
    are then NaN, ``complete`` is False, and ``plot_waterfall`` draws every finite bar from zero (no
    running total) with "n/a" on the missing ones. Event and cash rows (trades, expiries, financing)
    are not bars: they explain changes of quantity, not the held P&L (``result.totals`` has them).

Taylor error heat map
    ``plot_taylor_error_heatmap`` draws ``GridResult.error`` = P&L − Taylor (same sign as an
    attribution residual) over relative spot shocks (rows) × absolute vol shocks (columns), on a
    symmetric diverging scale centred at 0; ``relative=True`` draws error / |P&L|, n/a where
    |P&L| <= 1e-12 · max|P&L| (the centre cell has P&L = 0 exactly). NaN cells (σ + dv < 0, engine
    failure, missing Greek) are drawn as "n/a" and counted in the caption.

Equations (generalized Black-Scholes-Merton, ``dlab.greeks.bsm``; τ in years, b = r − q, w = ±1)
    F3: on the grid S = m·K (K = 100, m in ``moneyness``) × τ in ``maturities``, the raw Greeks
        Δ = w e^{−qτ} N(w d1), Γ = e^{−qτ} φ(d1)/(Sσ√τ), ν = S e^{−qτ} φ(d1) √τ,
        Θ = −S e^{−qτ} φ(d1) σ/(2√τ) + w[q S e^{−qτ} N(w d1) − r K e^{−rτ} N(w d2)]   (per year)
        and their exact signs sign(x) ∈ {+1, −1, 0} (NaN where x is not finite). A cell is atypical
        where a finite sign differs from the typical column: the printed F3 "Typical Sign (Long Call)"
        (+, +, +, −), or the textbook long put (−, +, +, −). The SPEC §4.3 caveat is ESTABLISHED: with
        q > r a deep-ITM call has Θ > 0 (S 150, K 100, τ 1, r .01, q .08, σ .2: Θ = +8.587432/yr), and
        with r > 0 so does a deep-ITM put (S 50, K 100, τ 1, r .05, q 0, σ .2: Θ = +4.738419/yr).
    F4: the call value V(S) on S ∈ [s_lo·K, s_hi·K] (n points), Δ(S) and Γ(S); at each marked spot
        S_i the tangent line T_i(S) = V(S_i) + Δ(S_i)(S − S_i). The curve is convex (Γ > 0), so
        V(S) ≥ T_i(S), with equality at S_i. The σ → 0 lower bound is
        max(S e^{−qτ} − K e^{−rτ}, 0), and Δ tends to e^{−qτ} as S → ∞ (``asymptotic_slope``),
        which the schematic F4 drawing does not show (SPEC §4.4).

Parameters (ERRATA GP-05, GP-06)
    The infographic prints no σ, τ, r or q. F4 defaults to the GP-05 step-1 inference from the
    printed Greeks, σ = √0.292 = 0.540370, τ = 0.075/σ = 0.138794 y (``dlab.attribution.infographic.
    INFERRED_SIGMA`` / ``INFERRED_TAU``; r = q = 0, S = K = 100). These are illustrative display
    inputs, not market parameters. The GP-06 joint solve gives σ = 0.525317, τ = 0.142771 instead
    (the printed set is jointly inconsistent). The F4 caption says "illustrative; original is
    schematic (σ = 0.54037, τ = 0.13879 y inferred per §4.7, r = q = 0)" by default. It is generated
    from the inputs, so other parameters are captioned "assumed".

Units
    Prices and S, K in currency per unit of underlying; Greeks raw calculus
    (``dlab.core.result.GREEK_UNITS``: vega per 1.00 σ, theta per calendar year), one long option
    (N = 1); τ in years (ACT/365F); σ, r, q decimals per year. No display scaling happens here
    (``dlab.greeks.units`` owns it). Every object has a ``units`` mapping for its numeric fields.

Measure
    ``SignTable`` and ``ValueCurve`` are model values of the Black-Scholes pricer: measure "Q".
    ``Waterfall`` copies the labels of its source rows (``measures``: their union; ``bar_measures``:
    per bar), e.g. ("Q", "traded") for options plus shares, or a "traded" total under
    ``actual_source="marks"``. The heat map shows a GridResult in its own ``measures``.

Import rules (contract §11)
    The module level imports only the standard library, numpy and dlab, so this module imports
    without matplotlib (the numpy-1.26 CI venv proves it), and ``dlab/__init__`` never imports
    ``dlab.viz``. Plot functions and ``save_figure`` load matplotlib inside themselves through
    ``dlab._util.compat.require_extra`` (an ImportError naming the [plot] extra when absent).
    Styling comes from ``dlab.viz._style`` (``RC_PARAMS`` in an ``rc_context``, component colours).

Sources: Phase 3 interface contract §11, §9.1, §0.4, §12.2; SPEC_GREEK_PNL_ATTRIBUTION §4.3 (F3),
    §4.4 (F4), §4.5 (F5), §4.7, §8 Phase 4 (heat map; "every chart regenerates from code and
    fixtures"); specs/COMPONENT_CATALOG.md GP.C18; IMPLEMENTATION_PLAN.md §4 Phase 3 bullet 3, §8;
    ERRATA GP-05, GP-06, GP-16 (Taylor truncation shown on the heat map), GP-26. Tags: F3 and F4 are
    paper replications of the figures' statements [R-qualitative]; the F5 waterfall and the heat map
    are the SPEC's [PROPOSED] reproductions; the counterexample cells, atypical marks, intrinsic
    bound, asymptote and the missing-bar layout are project additions [X].

Limitations
    * F3 uses K = 100 and moneyness = S/K. Signs do not depend on that scale (V is homogeneous of
      degree 1 in (S, K)), but the values do.
    * Inputs must lie in the regular domain: τ > 0, σ > 0, S > 0. A degenerate cell (σ ≤ 1e-12,
      τ ≤ 1e-12) would show the pricer's limit values, which F3 and F4 do not illustrate. NaN
      parameters raise rather than propagate, because they are figure settings, not data cells.
    * A sign is reported as computed in floating point. A Greek at an exact zero crossing (e.g. a
      put Θ where rK e^{−rτ} N(−d2) balances the decay term) can take either sign at the rounding
      level. The tests assert signs only on grids whose Θ is resolvable.
    * F4 is a long European call only, as in the infographic. The three-label assignment (lowest
      spot "Lower Δ", highest "Higher Δ", the others "Positive Γ") is an interpretation of a figure
      without numbers.
    * The waterfall shows held-position P&L (explain / residual / actual) of one method block; it
      sums rows of different measure labels exactly as ``AttributionResult.totals`` does (options
      "Q" plus shares "traded"), and records the labels rather than refusing them.
    * Plot layout is tuned for the default data sizes (5 x 4 sign grid, ≤ 19 waterfall bars, ≤ 20 x
      20 heat-map cells with values printed in the cells); larger inputs draw but may crowd.
    * The heat map needs a GridResult with a common relative spot-shock axis and a Taylor surface
      (taylor_level "A", "B" or "B+"); per-underlying spot shocks and scenario lists raise.
    * Colours are the validated placeholder palette of ``dlab.viz._style`` (the infographic's own
      four colours are not in the spec); light surface only.
    * Figures are created through pyplot (so ``plt.show()`` works); the caller closes them
      (``plt.close(fig)``). PNG output is byte-for-byte reproducible for a given matplotlib version.
"""
from __future__ import annotations

import math
import os
import pathlib
import textwrap
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from .._util.arrays import as_float_array
from .._util.compat import require_extra
from ..attribution._schema import flag_names as _flag_names
from ..attribution.infographic import INFERRED_SIGMA, INFERRED_TAU
from ..attribution.result import ID_FIELDS, METHODS, AttributionResult
from ..core.daycount import DAYS_PER_YEAR
from ..core.result import GREEK_UNITS, validate_measure
from ..greeks import bsm as _bsm
from ..greeks.units import ConventionSet
from ._style import (COMPONENT_COLORS, CURVE_COLORS, INK, MISSING_SYMBOL, RC_PARAMS, SIGN_COLORS,
                     SIGN_SYMBOLS, component_color)

__all__ = [
    "COMPONENT_COLORS", "F3_GREEKS", "TYPICAL_SIGNS", "SIGN_TABLE_STRIKE", "COUNTEREXAMPLE_CELLS",
    "F4_LABELS", "SignCell", "SignTable", "sign_table_data", "ValueCurve", "value_curve_data",
    "Waterfall", "waterfall_data", "plot_sign_table", "plot_value_curve", "plot_waterfall",
    "plot_taylor_error_heatmap", "save_figure",
]

_MEASURE = "Q"
_RIGHTS = ("call", "put")
EMPTY: Mapping[str, Any] = MappingProxyType({})

#: the four Greeks of the F3 table, in its row order
F3_GREEKS: tuple[str, ...] = ("delta", "gamma", "vega", "theta")

#: typical signs of one long option: the printed F3 column (call) and the textbook long put
TYPICAL_SIGNS: Mapping[str, Mapping[str, int]] = MappingProxyType({
    "call": MappingProxyType({"delta": 1, "gamma": 1, "vega": 1, "theta": -1}),
    "put": MappingProxyType({"delta": -1, "gamma": 1, "vega": 1, "theta": -1}),
})
_TYPICAL_SOURCE = MappingProxyType({
    "call": "F3 'Typical Sign (Long Call)' (OBSERVED, SPEC §4.3)",
    "put": "textbook long put (ESTABLISHED; F3 prints only the long call)",
})

#: strike of the F3 grid (moneyness = S/K)
SIGN_TABLE_STRIKE: float = 100.0

#: SPEC §4.3 caveat cells (ESTABLISHED; parameters from contract §11), computed by sign_table_data
COUNTEREXAMPLE_CELLS: tuple[Mapping[str, Any], ...] = (
    MappingProxyType({"label": "deep-ITM call, q > r", "right": "call", "S": 150.0, "K": 100.0,
                      "tau": 1.0, "r": 0.01, "q": 0.08, "sigma": 0.2,
                      "note": "with a large dividend yield a deep in-the-money European call gains "
                              "value as time passes: Θ > 0 (SPEC §4.3 caveat)"}),
    MappingProxyType({"label": "deep-ITM put, r > 0", "right": "put", "S": 50.0, "K": 100.0,
                      "tau": 1.0, "r": 0.05, "q": 0.0, "sigma": 0.2,
                      "note": "with r > 0 a deep in-the-money European put gains value as time "
                              "passes: Θ > 0 (SPEC §4.3 caveat)"}),
)

#: the three F4 annotations, verbatim (SPEC §4.4, OBSERVED)
F4_LABELS: tuple[str, ...] = ("Lower Δ (less sensitivity)", "Higher Δ (after a price rise)",
                              "Positive Γ (Δ increases as S rises)")
_ONE_POINT_LABEL = "Δ = slope of the tangent"

_INFERRED = "inferred per §4.7"

_UNIT_PRICE = "currency per unit of underlying"
_UNIT_SIGMA = "Black-Scholes volatility, decimal per year^0.5 (1.00 = 100 vol points)"
_UNIT_TAU = "years to expiry (ACT/365F)"
_UNIT_R = "continuous rate, decimal per year"
_UNIT_Q = "continuous dividend yield, decimal per year"

_SIGN_UNITS: Mapping[str, str] = MappingProxyType({
    "values": "raw Black-Scholes Greeks of one long option (N = 1), per unit of underlying; "
              "see the per-Greek keys",
    "signs": "dimensionless: sign of the computed Greek, +1, -1, 0 (exact zero) or NaN (not finite)",
    "atypical": "bool: the finite computed sign differs from the typical column",
    "typical": "dimensionless: +1 / -1",
    "moneyness": "dimensionless: S/K",
    "maturities": _UNIT_TAU,
    "spot": f"{_UNIT_PRICE} (S = moneyness x K)",
    "K": _UNIT_PRICE,
    "sigma": _UNIT_SIGMA,
    "r": _UNIT_R,
    "q": _UNIT_Q,
    **{g: GREEK_UNITS[g] for g in F3_GREEKS},
})

_CURVE_UNITS: Mapping[str, str] = MappingProxyType({
    "S": f"{_UNIT_PRICE} (spot grid)",
    "value": f"{_UNIT_PRICE}: value of one long call (N = 1)",
    "delta": GREEK_UNITS["delta"],
    "gamma": GREEK_UNITS["gamma"],
    "intrinsic": f"{_UNIT_PRICE}: max(S e^(-q tau) - K e^(-r tau), 0), the sigma -> 0 lower bound",
    "spots": f"{_UNIT_PRICE} (marked points)",
    "spot_value": f"{_UNIT_PRICE}: value of one long call at the marked points",
    "spot_delta": GREEK_UNITS["delta"],
    "spot_gamma": GREEK_UNITS["gamma"],
    "tangents": f"{_UNIT_PRICE}: V(S_i) + delta(S_i) (S - S_i); row i = marked point i, columns = S",
    "K": _UNIT_PRICE,
    "sigma": _UNIT_SIGMA,
    "tau": _UNIT_TAU,
    "r": _UNIT_R,
    "q": _UNIT_Q,
    "asymptotic_slope": "dimensionless: limit of delta as S -> infinity, e^(-q tau)",
})


# --------------------------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------------------------- #
def _ro(x: Any, dtype: Any = np.float64) -> np.ndarray:
    """A read-only copy."""
    a = np.array(x, dtype=dtype, copy=True)
    a.setflags(write=False)
    return a


def _freeze(x: Any) -> Any:
    """Read-only copy of nested dicts (dict -> MappingProxyType, list -> tuple)."""
    if isinstance(x, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in x.items()})
    if isinstance(x, list):
        return tuple(_freeze(v) for v in x)
    return x


def _is_bool(x: Any) -> bool:
    return isinstance(x, (bool, np.bool_)) or (isinstance(x, np.ndarray) and x.dtype.kind == "b")


def _scalar(x: Any, name: str, *, positive: bool = False) -> float:
    """A finite real scalar (bool, None, str and arrays raise ValueError naming ``name``)."""
    if _is_bool(x):
        raise ValueError(f"{name} must be a finite real number, got the bool {x!r}")
    a = as_float_array(x, name)
    if a.ndim != 0:
        raise ValueError(f"{name} must be a scalar, got shape {a.shape}")
    v = float(a)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite (a figure setting, not a data cell), got {v!r}")
    if positive and not v > 0.0:
        raise ValueError(f"{name} must be > 0, got {v!r}")
    return v


def _vector(x: Any, name: str) -> np.ndarray:
    """A non-empty 1-D array of finite values > 0 (a scalar counts as one element)."""
    if _is_bool(x):
        raise ValueError(f"{name} must hold finite real numbers > 0, got {x!r}")
    a = as_float_array(x, name)
    if a.ndim > 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {a.shape}")
    a = np.atleast_1d(a)
    if a.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be finite (NaN and inf are not figure settings), got {a.tolist()}")
    if not np.all(a > 0.0):
        raise ValueError(f"{name} must be > 0, got {a.tolist()}")
    return np.array(a, dtype=np.float64, copy=True)


def _right(right: Any) -> str:
    if not isinstance(right, str) or right not in _RIGHTS:
        raise ValueError(f"right must be 'call' or 'put', got {right!r}")
    return right


def _fmt_list(a: np.ndarray) -> str:
    return ", ".join(f"{float(x):.4g}" for x in a)


def _signs(values: np.ndarray) -> np.ndarray:
    """np.sign with NaN kept NaN and −0.0 normalised to 0.0."""
    s = np.sign(values)
    return s + 0.0


# --------------------------------------------------------------------------------------------- #
# F3 sign table
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SignCell:
    """One stand-alone F3 cell (a SPEC §4.3 counterexample) with its own parameters.

    ``values`` raw Greeks (``GREEK_UNITS``), ``signs`` their signs (+1.0 / −1.0 / 0.0 / NaN),
    ``typical`` the typical column for ``right``, ``atypical`` the Greeks whose finite sign differs
    from it. One long option per unit of underlying; measure "Q".
    """

    label: str
    right: str
    S: float
    K: float
    tau: float
    r: float
    q: float
    sigma: float
    values: Mapping[str, float]
    signs: Mapping[str, float]
    typical: Mapping[str, int]
    atypical: tuple[str, ...]
    note: str
    measure: str = _MEASURE

    def __post_init__(self) -> None:
        _right(self.right)
        object.__setattr__(self, "measure", validate_measure(self.measure))
        for name in ("values", "signs", "typical"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))
        object.__setattr__(self, "atypical", tuple(self.atypical))


@dataclass(frozen=True)
class SignTable:
    """F3 "Greeks at a Glance": signs of computed Black-Scholes Greeks on a moneyness × maturity grid.

    Arrays per Greek have shape (len(moneyness), len(maturities)): ``values`` (raw Greeks),
    ``signs`` (+1.0 / −1.0 / 0.0, NaN where the Greek is not finite) and ``atypical`` (bool: the
    finite sign differs from ``typical``). ``counterexamples`` holds the SPEC §4.3 caveat cells (empty
    when not requested). Arrays and mappings are read-only. Measure "Q"; ``units`` covers every
    numeric field; ``caption`` states every parameter.
    """

    greeks: tuple[str, ...]
    right: str
    K: float
    moneyness: np.ndarray
    maturities: np.ndarray
    spot: np.ndarray
    r: float
    q: float
    sigma: float
    values: Mapping[str, np.ndarray]
    signs: Mapping[str, np.ndarray]
    atypical: Mapping[str, np.ndarray]
    typical: Mapping[str, int]
    typical_source: str
    counterexamples: tuple[SignCell, ...]
    caption: str
    measure: str = _MEASURE
    units: Mapping[str, str] = field(default_factory=lambda: _SIGN_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        greeks = tuple(self.greeks)
        object.__setattr__(self, "greeks", greeks)
        _right(self.right)
        object.__setattr__(self, "measure", validate_measure(self.measure))
        for name in ("moneyness", "maturities", "spot"):
            object.__setattr__(self, name, _ro(getattr(self, name)))
        shape = (self.moneyness.size, self.maturities.size)
        for name, dtype in (("values", np.float64), ("signs", np.float64), ("atypical", bool)):
            src = getattr(self, name)
            if set(src) != set(greeks):
                raise ValueError(f"SignTable.{name} must have exactly the keys {greeks}, got {tuple(src)}")
            arrays = {g: _ro(src[g], dtype) for g in greeks}
            bad = [g for g, a in arrays.items() if a.shape != shape]
            if bad:
                raise ValueError(f"SignTable.{name}: arrays for {bad} do not have the grid shape {shape}")
            object.__setattr__(self, name, MappingProxyType(arrays))
        object.__setattr__(self, "typical", MappingProxyType(dict(self.typical)))
        object.__setattr__(self, "counterexamples", tuple(self.counterexamples))
        object.__setattr__(self, "units", MappingProxyType(dict(self.units)))
        object.__setattr__(self, "diagnostics", _freeze(dict(self.diagnostics)))

    def symbols(self, greek: str) -> np.ndarray:
        """The sign glyphs of one Greek ("+", "−", "0"; ``MISSING_SYMBOL`` where not finite)."""
        if greek not in self.greeks:
            raise ValueError(f"greek must be one of {self.greeks}, got {greek!r}")
        s = self.signs[greek]
        out = np.full(s.shape, MISSING_SYMBOL, dtype=object)
        out[s > 0] = SIGN_SYMBOLS[1]
        out[s < 0] = SIGN_SYMBOLS[-1]
        out[s == 0] = SIGN_SYMBOLS[0]
        return out

    @property
    def n_atypical(self) -> int:
        """Number of grid cells (over every Greek) whose sign differs from the typical column."""
        return int(sum(int(self.atypical[g].sum()) for g in self.greeks))


def _sign_cell(spec: Mapping[str, Any]) -> SignCell:
    right = spec["right"]
    res = _bsm.price(spec["S"], spec["K"], spec["tau"], spec["r"], spec["sigma"], spec["q"], right,
                     greeks=True, order=1)
    values = {g: float(getattr(res.greeks, g)) for g in F3_GREEKS}
    signs = {g: float(_signs(np.float64(v))) for g, v in values.items()}
    typical = TYPICAL_SIGNS[right]
    atypical = tuple(g for g in F3_GREEKS if math.isfinite(signs[g]) and signs[g] != typical[g])
    return SignCell(label=spec["label"], right=right, S=spec["S"], K=spec["K"], tau=spec["tau"],
                    r=spec["r"], q=spec["q"], sigma=spec["sigma"], values=values, signs=signs,
                    typical=typical, atypical=atypical, note=spec["note"])


def sign_table_data(*, moneyness=(0.8, 0.9, 1.0, 1.1, 1.2), maturities=(1 / 12, 0.25, 0.5, 1.0), r=0.05,
                    q=0.0, sigma=0.2, right="call", counterexamples=True) -> SignTable:
    """F3 plot data: signs of computed Black-Scholes Δ, Γ, ν, Θ of one long option on a grid.

    The grid is S = moneyness × K (K = ``SIGN_TABLE_STRIKE`` = 100) by τ = ``maturities`` (years),
    at one (r, q, σ) and one ``right``. Every cell carries the exact sign of the Greek
    ``dlab.greeks.bsm`` computes, not an assumed "typical" sign. Cells whose sign differs from the
    typical column are marked in ``atypical``. With ``counterexamples=True`` the two SPEC §4.3
    caveat cells (``COUNTEREXAMPLE_CELLS``: deep-ITM call with q > r and deep-ITM put with r > 0,
    both Θ > 0) are added with their own parameters.

    Raises ValueError for an empty, multi-dimensional, non-finite or non-positive ``moneyness`` /
    ``maturities``, a non-finite r or q, σ ≤ 0 (or non-finite), an unknown ``right`` and a
    non-bool ``counterexamples``.
    """
    m = _vector(moneyness, "moneyness")
    T = _vector(maturities, "maturities")
    r = _scalar(r, "r")
    q = _scalar(q, "q")
    sigma = _scalar(sigma, "sigma", positive=True)
    right = _right(right)
    if not isinstance(counterexamples, (bool, np.bool_)):
        raise ValueError(f"counterexamples must be True or False, got {counterexamples!r}")
    counterexamples = bool(counterexamples)

    K = SIGN_TABLE_STRIKE
    S = m * K
    shape = (m.size, T.size)
    res = _bsm.price(S[:, None], K, T[None, :], r, sigma, q, right, greeks=True, order=1)
    values = {g: np.broadcast_to(np.asarray(getattr(res.greeks, g), dtype=np.float64), shape)
              for g in F3_GREEKS}
    typical = TYPICAL_SIGNS[right]
    signs = {g: _signs(v) for g, v in values.items()}
    atypical = {g: np.isfinite(s) & (s != typical[g]) for g, s in signs.items()}
    n_atyp = {g: int(a.sum()) for g, a in atypical.items()}
    n_bad = {g: int((~np.isfinite(v)).sum()) for g, v in values.items()}
    cells = tuple(_sign_cell(c) for c in COUNTEREXAMPLE_CELLS) if counterexamples else ()

    caption = (f"F3 signs of computed Black-Scholes Greeks (Δ, Γ, ν, Θ) of one long European {right}: "
               f"K = {K:g}, S/K ∈ {{{_fmt_list(m)}}}, τ ∈ {{{_fmt_list(T)}}} y, σ = {sigma:g}, "
               f"r = {r:g}, q = {q:g}; typical column: {_TYPICAL_SOURCE[right]}; "
               f"{sum(n_atyp.values())} grid cell(s) differ from it")
    if cells:
        caption += "; counterexample cells: " + "; ".join(
            f"{c.label} (S = {c.S:g}, K = {c.K:g}, τ = {c.tau:g} y, σ = {c.sigma:g}, r = {c.r:g}, "
            f"q = {c.q:g}) has Θ = {c.values['theta']:+.6g}/yr" for c in cells)

    diagnostics = {
        "engine": "dlab.greeks.bsm.price(greeks=True, order=1)",
        "bsm": dict(res.diagnostics),
        "n_atypical": n_atyp,
        "n_non_finite": n_bad,
    }
    return SignTable(greeks=F3_GREEKS, right=right, K=K, moneyness=m, maturities=T, spot=S, r=r, q=q,
                     sigma=sigma, values=values, signs=signs, atypical=atypical, typical=typical,
                     typical_source=_TYPICAL_SOURCE[right], counterexamples=cells, caption=caption,
                     diagnostics=diagnostics)


# --------------------------------------------------------------------------------------------- #
# F4 value curve
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ValueCurve:
    """F4 "Delta & Gamma in Action (Call Option)": value curve, tangent deltas, Δ and Γ panels.

    Grid arrays (n,): ``S``, ``value``, ``delta``, ``gamma``, ``intrinsic`` (σ → 0 lower bound).
    Marked points (k,): ``spots``, ``spot_value``, ``spot_delta``, ``spot_gamma``, with ``labels``
    (F4 texts) and ``tangents`` (k, n), the tangent line of each point evaluated on the grid. One
    long European call per unit of underlying; measure "Q". ``parameter_source`` is "inferred per
    §4.7" (both σ and τ are the GP-05 inferred values), "assumed" (neither) or "mixed". Arrays and
    mappings are read-only.
    """

    S: np.ndarray
    value: np.ndarray
    delta: np.ndarray
    gamma: np.ndarray
    intrinsic: np.ndarray
    spots: np.ndarray
    spot_value: np.ndarray
    spot_delta: np.ndarray
    spot_gamma: np.ndarray
    tangents: np.ndarray
    labels: tuple[str, ...]
    K: float
    sigma: float
    tau: float
    r: float
    q: float
    asymptotic_slope: float
    parameter_source: str
    caption: str
    right: str = "call"
    measure: str = _MEASURE
    units: Mapping[str, str] = field(default_factory=lambda: _CURVE_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _right(self.right)
        object.__setattr__(self, "measure", validate_measure(self.measure))
        n, k = np.size(self.S), np.size(self.spots)
        for name in ("S", "value", "delta", "gamma", "intrinsic"):
            a = _ro(getattr(self, name))
            if a.shape != (n,):
                raise ValueError(f"ValueCurve.{name} must have shape ({n},), got {a.shape}")
            object.__setattr__(self, name, a)
        for name in ("spots", "spot_value", "spot_delta", "spot_gamma"):
            a = _ro(getattr(self, name))
            if a.shape != (k,):
                raise ValueError(f"ValueCurve.{name} must have shape ({k},), got {a.shape}")
            object.__setattr__(self, name, a)
        tangents = _ro(self.tangents)
        if tangents.shape != (k, n):
            raise ValueError(f"ValueCurve.tangents must have shape ({k}, {n}), got {tangents.shape}")
        object.__setattr__(self, "tangents", tangents)
        labels = tuple(self.labels)
        if len(labels) != k:
            raise ValueError(f"ValueCurve.labels must have one label per spot ({k}), got {len(labels)}")
        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "units", MappingProxyType(dict(self.units)))
        object.__setattr__(self, "diagnostics", _freeze(dict(self.diagnostics)))


def _s_range(s_range: Any) -> tuple[float, float]:
    if isinstance(s_range, (str, bytes)) or _is_bool(s_range):
        raise ValueError(f"s_range must be a pair (lo, hi) with 0 < lo < hi, got {s_range!r}")
    a = as_float_array(s_range, "s_range")
    if a.shape != (2,):
        raise ValueError(f"s_range must be a pair (lo, hi) of multiples of K, got shape {a.shape}")
    lo, hi = float(a[0]), float(a[1])
    if not (math.isfinite(lo) and math.isfinite(hi) and 0.0 < lo < hi):
        raise ValueError(f"s_range must be finite with 0 < lo < hi, got ({lo!r}, {hi!r})")
    return lo, hi


def _count(n: Any, name: str, minimum: int) -> int:
    if _is_bool(n) or not isinstance(n, (int, np.integer)):
        raise ValueError(f"{name} must be an int >= {minimum}, got {n!r}")
    if int(n) < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {int(n)}")
    return int(n)


def _f4_labels(k: int) -> tuple[str, ...]:
    lower, higher, gamma = F4_LABELS
    if k == 1:
        return (_ONE_POINT_LABEL,)
    return (lower,) + (gamma,) * (k - 2) + (higher,)


def value_curve_data(*, K=100.0, sigma=INFERRED_SIGMA, tau=INFERRED_TAU, r=0.0, q=0.0,
                     spots=(85.0, 100.0, 115.0), s_range=(0.6, 1.4), n=241) -> ValueCurve:
    """F4 plot data: a long call's value curve with tangent deltas at ``spots`` and Δ, Γ panels.

    S runs over ``n`` evenly spaced points on [s_range[0]·K, s_range[1]·K]. V, Δ, Γ come from
    ``dlab.greeks.bsm`` at (K, τ, r, σ, q). Each marked spot S_i gets its tangent
    V(S_i) + Δ(S_i)(S − S_i) on the whole grid, and the F4 label by rank: the lowest spot "Lower Δ
    (less sensitivity)", the highest "Higher Δ (after a price rise)", any others "Positive Γ (Δ
    increases as S rises)". The defaults are the GP-05 inferred parameters, captioned
    "illustrative; original is schematic (σ = 0.54037, τ = 0.13879 y inferred per §4.7, r = q = 0)".

    Raises ValueError for K, σ or τ ≤ 0 or non-finite, non-finite r or q, spots that are empty,
    not 1-D, not finite, not strictly increasing or outside [s_range[0]·K, s_range[1]·K], an
    s_range that is not a finite pair 0 < lo < hi, and n not an int ≥ 3.
    """
    K = _scalar(K, "K", positive=True)
    sigma = _scalar(sigma, "sigma", positive=True)
    tau = _scalar(tau, "tau", positive=True)
    r = _scalar(r, "r")
    q = _scalar(q, "q")
    lo, hi = _s_range(s_range)
    n = _count(n, "n", 3)
    pts = _vector(spots, "spots")
    if pts.size > 1 and not np.all(np.diff(pts) > 0.0):
        raise ValueError(f"spots must be strictly increasing, got {pts.tolist()}")
    s_lo, s_hi = lo * K, hi * K
    if np.any(pts < s_lo) or np.any(pts > s_hi):
        raise ValueError(f"spots must lie within s_range x K = [{s_lo:g}, {s_hi:g}], got {pts.tolist()}")

    S = np.linspace(s_lo, s_hi, n)
    curve = _bsm.price(S, K, tau, r, sigma, q, "call", greeks=True, order=1)
    marks = _bsm.price(pts, K, tau, r, sigma, q, "call", greeks=True, order=1)
    value = np.asarray(curve.price, dtype=np.float64)
    spot_value = np.asarray(marks.price, dtype=np.float64)
    spot_delta = np.asarray(marks.greeks.delta, dtype=np.float64)
    tangents = spot_value[:, None] + spot_delta[:, None] * (S[None, :] - pts[:, None])
    intrinsic = np.maximum(S * math.exp(-q * tau) - K * math.exp(-r * tau), 0.0)

    inf_s, inf_t = sigma == INFERRED_SIGMA, tau == INFERRED_TAU
    if inf_s and inf_t:
        params, source = f"σ = {sigma:.5f}, τ = {tau:.5f} y {_INFERRED}", _INFERRED
    else:
        params = (f"σ = {sigma:.5f} ({_INFERRED if inf_s else 'assumed'}), "
                  f"τ = {tau:.5f} y ({_INFERRED if inf_t else 'assumed'})")
        source = "mixed" if (inf_s or inf_t) else "assumed"
    rq = f"r = q = {r:g}" if r == q else f"r = {r:g}, q = {q:g}"
    caption = (f"F4 value of one long European call (K = {K:g}) over S ∈ [{s_lo:g}, {s_hi:g}] "
               f"({n} points) with tangent lines of slope Δ at S = {', '.join(f'{s:g}' for s in pts)} "
               f"and Δ, Γ panels: illustrative; original is schematic ({params}, {rq})")

    arrays = {"value": value, "delta": curve.greeks.delta, "gamma": curve.greeks.gamma}
    diagnostics = {
        "engine": "dlab.greeks.bsm.price(greeks=True, order=1)",
        "bsm_curve": dict(curve.diagnostics),
        "bsm_spots": dict(marks.diagnostics),
        "n_non_finite": {k: int((~np.isfinite(np.asarray(v, dtype=np.float64))).sum())
                         for k, v in arrays.items()},
    }
    return ValueCurve(S=S, value=value, delta=curve.greeks.delta, gamma=curve.greeks.gamma,
                      intrinsic=intrinsic, spots=pts, spot_value=spot_value, spot_delta=spot_delta,
                      spot_gamma=marks.greeks.gamma, tangents=tangents, labels=_f4_labels(pts.size), K=K,
                      sigma=sigma, tau=tau, r=r, q=q, asymptotic_slope=math.exp(-q * tau),
                      parameter_source=source, caption=caption, diagnostics=diagnostics)


# --------------------------------------------------------------------------------------------- #
# F5 waterfall
# --------------------------------------------------------------------------------------------- #
_HELD_ROLES = ("explain", "residual", "actual")
_CURRENCY = "currency for the whole selection (N = n·M applied)"

_WATERFALL_UNITS: Mapping[str, str] = MappingProxyType({
    "values": f"{_CURRENCY}: Σ of the explain rows of each component (math.fsum; NaN if a row is NaN)",
    "residual": f"{_CURRENCY}: Σ of the residual rows (actual − Σ explain per position)",
    "total": f"{_CURRENCY}: Σ of the actual rows (the P&L being explained)",
    "explained": f"{_CURRENCY}: Σ values",
    "cumulative": f"{_CURRENCY}: running total before / after each explain bar (cumulative[0] = 0; "
                  "NaN from a missing bar on)",
    "bar_values": f"{_CURRENCY}: values, then residual, then total (one per entry of bars)",
    "n_rows": "count of result rows summed into each bar",
    "n_missing": "count of NaN result rows in each bar",
    "n_positions": "count of held positions in the selection",
    "dt": "years, ACT/365F calendar (period_start -> period_end)",
    "period_start": "UTC instant, datetime64[us] (t0)",
    "period_end": "UTC instant, datetime64[us] (t1)",
    "flags": "uint32 bitmask over dlab.attribution._schema.FLAGS: OR of the source rows' flags",
})


@dataclass(frozen=True)
class Waterfall:
    """F5 attribution waterfall of one method block for one selection of held positions.

    ``components`` / ``values`` (k,): the explain bars in row order; ``residual``, ``total`` (=
    actual) and ``explained`` (= Σ values) are Python floats; ``cumulative`` (k+1,) the running
    total (cumulative[0] = 0); ``bars`` = components + ("residual", "total") with ``bar_values``,
    ``colors`` (``dlab.viz._style.component_color``), ``n_rows`` and ``n_missing`` per bar.
    ``measures`` is the union of the source rows' labels and ``bar_measures`` the labels per bar.
    Arrays and mappings are read-only; see the module docstring for the identity and NaN rule.
    """

    components: tuple[str, ...]
    values: np.ndarray
    residual: float
    total: float
    explained: float
    cumulative: np.ndarray
    bars: tuple[str, ...]
    bar_values: np.ndarray
    colors: tuple[str, ...]
    n_rows: np.ndarray
    n_missing: np.ndarray
    method: str
    level: str | None
    greek_eval: str | None
    truncation: str | None
    actual_source: str
    label: str
    by: tuple[str, ...]
    group: tuple[str, ...]
    position_ids: tuple[str, ...]
    period_start: np.datetime64
    period_end: np.datetime64
    dt: float
    flags: int
    flag_names: tuple[str, ...]
    measures: tuple[str, ...]
    bar_measures: tuple[tuple[str, ...], ...]
    caption: str
    units: Mapping[str, str] = field(default_factory=lambda: _WATERFALL_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        comps = tuple(self.components)
        k = len(comps)
        bars = tuple(self.bars)
        if bars != comps + ("residual", "total"):
            raise ValueError(f"Waterfall.bars must be components + ('residual', 'total'), got {bars}")
        for name, shape, dtype in (("values", (k,), np.float64), ("cumulative", (k + 1,), np.float64),
                                   ("bar_values", (k + 2,), np.float64), ("n_rows", (k + 2,), np.int64),
                                   ("n_missing", (k + 2,), np.int64)):
            a = _ro(getattr(self, name), dtype)
            if a.shape != shape:
                raise ValueError(f"Waterfall.{name} must have shape {shape}, got {a.shape}")
            object.__setattr__(self, name, a)
        if len(tuple(self.colors)) != k + 2 or len(tuple(self.bar_measures)) != k + 2:
            raise ValueError("Waterfall.colors and bar_measures need one entry per bar")
        for name in ("residual", "total", "explained", "dt"):
            object.__setattr__(self, name, float(getattr(self, name)))
        object.__setattr__(self, "bars", bars)
        for name in ("components", "colors", "by", "group", "position_ids", "flag_names"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        measures = tuple(validate_measure(m) for m in self.measures)
        object.__setattr__(self, "measures", measures)
        object.__setattr__(self, "bar_measures",
                           tuple(tuple(validate_measure(m) for m in ms) for ms in self.bar_measures))
        object.__setattr__(self, "flags", int(self.flags))
        object.__setattr__(self, "units", MappingProxyType(dict(self.units)))
        object.__setattr__(self, "diagnostics", _freeze(dict(self.diagnostics)))

    @property
    def n_positions(self) -> int:
        """Number of held positions in the selection."""
        return len(self.position_ids)

    @property
    def complete(self) -> bool:
        """True when every bar is finite (no missing row): the bars float on the running total."""
        return bool(np.isfinite(self.bar_values).all())


def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


def _signed(v: float, digits: int = 4) -> str:
    """A signed number with a typographic minus: 4 significant digits, thousands-grouped when large."""
    v = float(v)
    if not math.isfinite(v):
        return MISSING_SYMBOL
    v += 0.0                                                   # -0.0 -> +0
    text = f"{v:+,.0f}" if abs(v) >= 10.0 ** digits else f"{v:+.{digits}g}"
    return text.replace("-", "−")


def _instant_text(t: np.datetime64) -> str:
    return str(np.datetime_as_string(np.datetime64(t, "m"), unit="m")) + "Z"


def _wf_method(result: AttributionResult, method: Any) -> str:
    m = result.config.method if method is None else method
    if not isinstance(m, str) or m not in METHODS:
        raise ValueError(f"method must be None or one of {METHODS}, got {_short(m)}")
    if m not in result.config.methods:
        raise ValueError(f"method {m!r} was not run in this result; its methods are {result.config.methods}")
    return m


def _wf_selection(position_id: Any, by: Any, group: Any) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """(keys, labels) of the selection: one position, one group of ``by``, or the whole book."""
    if position_id is not None:
        if by is not None or group is not None:
            raise ValueError("pass either position_id or by / group, not both (position_id=p is by="
                             "('position_id',), group=(p,))")
        if not isinstance(position_id, str) or not position_id:
            raise ValueError(f"position_id must be a non-empty str, got {_short(position_id)}")
        return ("position_id",), (position_id,)
    if by is None:
        if group is not None:
            raise ValueError(f"group={_short(group)} needs by (the id fields that define the group)")
        return (), ()
    if isinstance(by, str):
        keys: tuple = (by,)
    else:
        try:
            keys = tuple(by)
        except TypeError:
            raise ValueError(f"by must be an id field or a tuple of them from {ID_FIELDS}, got {_short(by)}") \
                from None
    for k in keys:
        if not isinstance(k, str) or k not in ID_FIELDS:
            raise ValueError(f"by: {_short(k)} is not a group key; choose from {ID_FIELDS}")
    if len(set(keys)) != len(keys):
        raise ValueError(f"by has a duplicate key: {keys}")
    if group is None:
        if keys:
            raise ValueError(f"group must name one group of by={keys} (one label per key)")
        return (), ()
    if isinstance(group, str):
        labels: tuple = (group,)
    else:
        try:
            labels = tuple(group)
        except TypeError:
            raise ValueError(f"group must be a str or a tuple of str labels, got {_short(group)}") from None
    for v in labels:
        if not isinstance(v, str):
            raise ValueError(f"group labels must be str, got {_short(v)}")
    if len(labels) != len(keys):
        raise ValueError(f"group {labels} must have one label per by key {keys}")
    return keys, labels


def _wf_label(keys: tuple[str, ...], labels: tuple[str, ...]) -> str:
    if keys == ("position_id",):
        return f"position {labels[0]}"
    if not keys:
        return "all held positions"
    return ", ".join(f"{k} = {v}" for k, v in zip(keys, labels))


def _wf_no_rows(result: AttributionResult, method: str, keys: tuple[str, ...], labels: tuple[str, ...]) -> None:
    if keys == ("position_id",):
        pid = labels[0]
        present = result.position_id == pid
        if present.any():
            roles = sorted(set(result.role[present].tolist()))
            raise ValueError(f"position_id {pid!r} was not held over the period (method {method!r}): it has only "
                             f"{roles} rows; opened, closed and expired quantities are event rows "
                             "(see AttributionResult.totals)")
        raise ValueError(f"position_id {pid!r} is not in this result")
    held = (result.method == method) & np.isin(result.role, _HELD_ROLES)
    avail = sorted({tuple(str(getattr(result, k)[i]) for k in keys) for i in np.flatnonzero(held)})
    shown = ", ".join("/".join(a) for a in avail[:10]) + (f" (+{len(avail) - 10} more)" if len(avail) > 10 else "")
    raise ValueError(f"no held rows of method {method!r} for {_wf_label(keys, labels)}; groups of {keys}: "
                     f"{shown or 'none'}")


def waterfall_data(result, *, position_id=None, by=None, group=None, method=None) -> Waterfall:
    """F5 plot data: the attribution waterfall of one method block for a position, a group or the book.

    Bars in role order: the explain components (row order of the method block), the residual and
    the total (= actual). ``position_id`` selects one held position; ``by`` (an id field or a tuple
    of them: position_id, instrument_id, underlying_id, fund_id, structure_id) with ``group`` (its
    label, or one label per key) selects one group; neither selects every held position. ``method``
    defaults to ``result.config.method`` and must be a method the result ran. Σ bars + residual =
    total holds to rounding (``diagnostics["identity_gap"]``, ``["identity_scale"]``).

    Raises ValueError for a non-AttributionResult, both ``position_id`` and ``by``/``group``, ``by``
    without ``group`` (or the reverse), an unknown key, a label count that differs from the keys,
    a method not run, and a selection without held rows (e.g. a position that was only opened,
    closed or expired in the period, or the cash line).
    """
    if not isinstance(result, AttributionResult):
        raise ValueError(f"result must be a dlab.attribution.result.AttributionResult, got {type(result).__name__}")
    m = _wf_method(result, method)
    keys, labels = _wf_selection(position_id, by, group)
    sel = (result.method == m) & np.isin(result.role, _HELD_ROLES)
    for k, v in zip(keys, labels):
        sel &= getattr(result, k) == v
    idx = np.flatnonzero(sel)
    if idx.size == 0:
        _wf_no_rows(result, m, keys, labels)
    role, comp = result.role[idx], result.component[idx]
    val, meas = result.value[idx], result.measure[idx]
    explain, resid, actual = role == "explain", role == "residual", role == "actual"
    if not (explain.any() and resid.any() and actual.any()):
        raise ValueError(f"{_wf_label(keys, labels)}: method {m!r} lacks explain, residual or actual rows (a "
                         "malformed result)")

    components = tuple(dict.fromkeys(comp[explain].tolist()))
    masks = [explain & (comp == c) for c in components] + [resid, actual]
    bar_values = np.array([math.fsum(val[mk].tolist()) for mk in masks], dtype=np.float64)
    n_rows = np.array([int(mk.sum()) for mk in masks], dtype=np.int64)
    n_missing = np.array([int(np.isnan(val[mk]).sum()) for mk in masks], dtype=np.int64)
    bar_measures = tuple(tuple(sorted(set(meas[mk].tolist()))) for mk in masks)
    k = len(components)
    values = bar_values[:k]
    residual, total = float(bar_values[k]), float(bar_values[k + 1])
    explained = math.fsum(values.tolist())
    cumulative = np.array([math.fsum(values[:i].tolist()) for i in range(k + 1)], dtype=np.float64)
    position_ids = tuple(dict.fromkeys(result.position_id[idx[actual]].tolist()))
    flags = int(np.bitwise_or.reduce(result.flags[idx])) if idx.size else 0
    names = _flag_names(np.uint32(flags))
    measures = tuple(sorted(set(meas.tolist())))
    colors = tuple(component_color(c) for c in components) + (component_color("residual"),
                                                               component_color("total"))
    gap = math.fsum([explained, residual, -total])
    scale = math.fsum(np.abs(values).tolist()) + abs(residual) + abs(total)

    cfg = result.config
    level = cfg.level if m == "taylor" else None
    greek_eval = cfg.greek_eval if m == "taylor" else None
    truncation = result.truncation if m == "taylor" else None
    label = _wf_label(keys, labels)
    n = len(position_ids)
    if m == "taylor":
        how = (f"Taylor Level {level}, Greeks at {greek_eval}" if level is not None
               else f"Taylor, Greeks averaged over t0 and t1 ({greek_eval})")
        how += f"; truncation {truncation}"
    elif m == "full":
        how = "full revaluation booked as the single component 'other'"
    else:
        how = f"revaluation, factor order {cfg.step_order if m == 'stepwise' else cfg.factors}"
    days = result.dt * DAYS_PER_YEAR
    actual_text = ("full model revaluation N(V1 − V0)" if cfg.actual_source == "model"
                   else "mark to mark N(mark1 − mark0)")
    caption = (f"F5 P&L attribution waterfall of {label} ({n} position{'s' if n != 1 else ''}), method {m} "
               f"({how}); actual = {cfg.actual_source} ({actual_text}); period {_instant_text(result.period_start)}"
               f" → {_instant_text(result.period_end)} (Δt = {days:.6g} calendar day{'s' if days != 1 else ''} "
               f"= {result.dt:.6g} y, ACT/365F); explained {_signed(explained, 6)} + residual "
               f"{_signed(residual, 6)} = total {_signed(total, 6)} (currency, N applied); measures "
               f"{', '.join(measures)}")
    missing = [b for b, nm in zip(components + ("residual", "total"), n_missing) if nm]
    if missing:
        caption += f"; missing (NaN, never filled): {', '.join(missing)}"
    if names:
        caption += f"; flags: {', '.join(names)}"

    diagnostics = {"identity_gap": gap, "identity_scale": scale, "source_rows": int(idx.size),
                   "roles": _HELD_ROLES, "methods_run": cfg.methods}
    return Waterfall(components=components, values=values, residual=residual, total=total, explained=explained,
                     cumulative=cumulative, bars=components + ("residual", "total"), bar_values=bar_values,
                     colors=colors, n_rows=n_rows, n_missing=n_missing, method=m, level=level,
                     greek_eval=greek_eval, truncation=truncation, actual_source=cfg.actual_source, label=label,
                     by=keys, group=labels, position_ids=position_ids, period_start=result.period_start,
                     period_end=result.period_end, dt=result.dt, flags=flags, flag_names=names,
                     measures=measures, bar_measures=bar_measures, caption=caption, diagnostics=diagnostics)


# --------------------------------------------------------------------------------------------- #
# plotting (matplotlib through require_extra; never at import time)
# --------------------------------------------------------------------------------------------- #
_CAPTION_FONT = 7.5
_CAPTION_LINE_IN = _CAPTION_FONT * 1.45 / 72.0      # caption line height, inches
_DPI = 150


def _pyplot() -> Any:
    return require_extra("matplotlib.pyplot")


def _wrap(text: str, width_in: float) -> str:
    """Wrap a caption to the figure width (about 0.58 em per glyph of DejaVu Sans)."""
    chars = max(40, int((width_in - 0.35) * 72.0 / (0.58 * _CAPTION_FONT)))
    return textwrap.fill(text, width=chars, break_long_words=False, break_on_hyphens=False)


def _figure(plt: Any, width: float, main_height: float, caption: str) -> tuple[Any, Any]:
    """(figure, plot subfigure): a constrained-layout figure split into a plot subfigure and a caption
    subfigure below it. The caption lives in its own subfigure, so its width never squeezes the plot
    layout, and it stays inside the saved tight bounding box."""
    wrapped = _wrap(caption, width)
    cap_h = (wrapped.count("\n") + 1) * _CAPTION_LINE_IN + 0.15
    fig = plt.figure(figsize=(width, main_height + cap_h), layout="constrained")
    main, cap = fig.subfigures(2, 1, height_ratios=[main_height, cap_h])
    cap.text(0.012, 0.92, wrapped, ha="left", va="top", fontsize=_CAPTION_FONT, color=INK["secondary"],
             gid="caption", parse_math=False)
    return fig, main


def _ink_on(rgba: Any) -> str:
    """Primary ink on light fills, surface ink on dark fills (relative luminance threshold)."""
    r, g, b = rgba[:3]
    return INK["primary"] if 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.5 else INK["surface"]


def _require_bool(x: Any, name: str) -> bool:
    if not isinstance(x, (bool, np.bool_)):
        raise ValueError(f"{name} must be True or False, got {_short(x)}")
    return bool(x)


_GREEK_HEAD = MappingProxyType({"delta": "Δ  delta", "gamma": "Γ  gamma", "vega": "ν  vega", "theta": "Θ  theta"})


def _symbol(sign: float) -> str:
    if not math.isfinite(sign):
        return MISSING_SYMBOL
    return SIGN_SYMBOLS[int(np.sign(sign))]


def _draw_sign_cell(ax: Any, patches: Any, x: float, y: float, w: float, symbol: str, atypical: bool, text: str,
               gid: str, glyph_gid: str, fontsize: float) -> None:
    missing = symbol == MISSING_SYMBOL
    face = SIGN_COLORS[symbol]
    edge = INK["primary"] if atypical else (INK["muted"] if missing else face)
    rect = patches.Rectangle((x + 0.05, y + 0.05), w - 0.1, 0.9, facecolor=face, edgecolor=edge,
                             linewidth=2.2 if atypical else 0.8, hatch="///" if missing else None, zorder=2)
    rect.set_gid(gid)
    ax.add_patch(rect)
    ink = INK["surface"] if symbol in (SIGN_SYMBOLS[1], SIGN_SYMBOLS[-1]) else INK["primary"]
    ax.text(x + w / 2.0, y + 0.5, text, ha="center", va="center", fontsize=fontsize, weight="bold", color=ink,
            zorder=3, gid=glyph_gid, parse_math=False)


def plot_sign_table(table, *, ax=None):
    """Draw F3 "Greeks at a Glance": one block per Greek (moneyness rows × maturity columns).

    Each cell shows the computed sign glyph on its sign colour (``SIGN_COLORS``); cells whose sign
    differs from the typical column are outlined; non-finite cells are hatched "n/a". The SPEC §4.3
    counterexample cells are drawn below with their own parameters. Returns the Figure.
    """
    plt = _pyplot()
    patches = require_extra("matplotlib.patches")
    if not isinstance(table, SignTable):
        raise ValueError(f"table must be a SignTable (from sign_table_data), got {type(table).__name__}")
    greeks, m, n = table.greeks, table.moneyness.size, table.maturities.size
    cells = table.counterexamples
    gap, label_w = 0.6, 3.4
    ce_rows = (1.7 + len(cells)) if cells else 0.0
    height_units = 2.0 + m + ce_rows + 1.2
    width_units = label_w + len(greeks) * n + (len(greeks) - 1) * gap
    unit = 0.42

    def x0(b: int) -> float:
        return label_w + b * (n + gap)

    with plt.rc_context(dict(RC_PARAMS)):
        if ax is None:
            fig, main = _figure(plt, width_units * unit + 0.5, height_units * unit + 0.5, table.caption)
            ax = main.add_subplot()
        else:
            fig = ax.figure
        ax.set_axis_off()
        for b, g in enumerate(greeks):
            ax.text(x0(b) + n / 2.0, 0.5, f"{_GREEK_HEAD.get(g, g)}   (typical {SIGN_SYMBOLS[table.typical[g]]})",
                    ha="center", va="center", fontsize=9.5, weight="bold", color=INK["primary"], parse_math=False)
            for j, tau in enumerate(table.maturities):
                ax.text(x0(b) + j + 0.5, 1.5, f"{tau:.3g}", ha="center", va="center", fontsize=7.5,
                        color=INK["secondary"])
        ax.text(label_w - 0.2, 1.5, "τ (years) →", ha="right", va="center", fontsize=7.5, color=INK["secondary"],
                parse_math=False)
        ax.text(label_w - 0.2, 0.5, f"long {table.right}", ha="right", va="center", fontsize=8.5,
                color=INK["secondary"], parse_math=False)
        for i, mny in enumerate(table.moneyness):
            ax.text(label_w - 0.2, 2.5 + i, f"S/K = {mny:.3g}", ha="right", va="center", fontsize=8,
                    color=INK["secondary"])
        for b, g in enumerate(greeks):
            sym = table.symbols(g)
            for i in range(m):
                for j in range(n):
                    s = str(sym[i, j])
                    _draw_sign_cell(ax, patches, x0(b) + j, 2.0 + i, 1.0, s, bool(table.atypical[g][i, j]), s,
                               f"cell:{g}:{i}:{j}", f"glyph:{g}:{i}:{j}", 11.0)
        y = 2.0 + m
        if cells:
            ax.text(0.0, y + 0.85, "SPEC §4.3 caveat cells (own parameters and right, outlined against that "
                    "right's typical column; raw Greek values)", ha="left", va="center", fontsize=8.5,
                    weight="bold", color=INK["primary"], parse_math=False)
            for c, cell in enumerate(cells):
                yc = y + 1.7 + c
                ax.text(label_w - 0.2, yc + 0.5, cell.label, ha="right", va="center", fontsize=8,
                        color=INK["secondary"], parse_math=False)
                for b, g in enumerate(greeks):
                    s = _symbol(cell.signs[g])
                    _draw_sign_cell(ax, patches, x0(b), yc, float(n), s, g in cell.atypical,
                               f"{s}  {_signed(cell.values[g], 4)}", f"counterexample:{c}:{g}",
                               f"ceglyph:{c}:{g}", 9.0)
            y += ce_rows
        ax.text(0.0, y + 0.7, f"{SIGN_SYMBOLS[1]} positive   {SIGN_SYMBOLS[-1]} negative   {SIGN_SYMBOLS[0]} zero   "
                f"{MISSING_SYMBOL} not finite   outlined: sign differs from the typical column "
                f"({table.typical_source})", ha="left", va="center", fontsize=7.5, color=INK["secondary"],
                parse_math=False)
        ax.set_xlim(0.0, width_units)
        ax.set_ylim(height_units, 0.0)
        ax.set_title(f"Greeks at a Glance (F3): signs of computed Black-Scholes Greeks, long {table.right}",
                     loc="left")
    return fig


def plot_value_curve(curve, *, greeks_panel=True):
    """Draw F4 "Delta & Gamma in Action (Call Option)": V(S) with tangent lines of slope Δ.

    The main panel shows the value curve, the σ → 0 bound, a tangent segment at each marked spot and
    the F4 labels; ``greeks_panel=True`` adds Δ(S) (with its asymptote e^{−qτ}) and Γ(S) panels.
    The caption (``curve.caption``) states the parameters and that the original is schematic.
    Returns the Figure.
    """
    plt = _pyplot()
    if not isinstance(curve, ValueCurve):
        raise ValueError(f"curve must be a ValueCurve (from value_curve_data), got {type(curve).__name__}")
    panel = _require_bool(greeks_panel, "greeks_panel")
    S, spots = curve.S, curve.spots
    with plt.rc_context(dict(RC_PARAMS)):
        if panel:
            fig, main = _figure(plt, 10.5, 5.2, curve.caption)
            gs = main.add_gridspec(2, 2, width_ratios=[1.55, 1.0])
            ax = main.add_subplot(gs[0:2, 0])
            axd = main.add_subplot(gs[0, 1])
            axg = main.add_subplot(gs[1, 1], sharex=axd)
        else:
            fig, main = _figure(plt, 7.0, 4.8, curve.caption)
            ax = main.add_subplot()
        ax.plot(S, curve.value, color=CURVE_COLORS["value"], lw=2.2, zorder=3, gid="line:value",
                label="option value V(S)")
        ax.plot(S, curve.intrinsic, color=CURVE_COLORS["intrinsic"], lw=1.0, ls=(0, (4, 3)), zorder=2,
                gid="line:intrinsic", label="σ → 0 bound max(S e^(−qτ) − K e^(−rτ), 0)")
        half = 0.16 * (S[-1] - S[0])
        for i, s in enumerate(spots):
            xs = np.array([max(S[0], s - half), min(S[-1], s + half)])
            ys = curve.spot_value[i] + curve.spot_delta[i] * (xs - s)
            ax.plot(xs, ys, color=CURVE_COLORS["tangent"], lw=1.6, zorder=3.5, gid=f"line:tangent:{i}",
                    solid_capstyle="round", label="tangent at a marked S (slope Δ)" if i == 0 else None)
            ax.plot([s], [curve.spot_value[i]], "o", color=CURVE_COLORS["point"], ms=6.5, mec=INK["surface"],
                    mew=1.2, zorder=4, gid=f"line:point:{i}")
            ax.annotate(f"{curve.labels[i]}\nΔ = {curve.spot_delta[i]:.3f}", xy=(s, curve.spot_value[i]),
                        xytext=(-14, 22), textcoords="offset points", ha="right", va="bottom", fontsize=8,
                        color=INK["secondary"], gid=f"label:{i}", parse_math=False,
                        arrowprops={"arrowstyle": "-", "color": INK["muted"], "lw": 0.7})
        ax.axvline(curve.K, color=INK["grid"], lw=1.0, zorder=1)
        ax.annotate(f"K = {curve.K:g}", xy=(curve.K, 0.0), xycoords=("data", "axes fraction"), xytext=(3, 4),
                    textcoords="offset points", fontsize=7.5, color=INK["muted"])
        ax.set_xlim(S[0], S[-1])
        ax.set_xlabel("underlying price S")
        ax.set_ylabel("option value V (per unit of underlying)")
        ax.set_title("Delta & Gamma in Action (Call Option)", loc="left")
        ax.legend(loc="upper left")
        if panel:
            axd.plot(S, curve.delta, color=CURVE_COLORS["delta"], gid="line:delta")
            axd.plot(spots, curve.spot_delta, "o", color=CURVE_COLORS["delta"], ms=5, mec=INK["surface"],
                     gid="line:delta-points")
            axd.axhline(curve.asymptotic_slope, color=INK["muted"], lw=0.9, ls=(0, (4, 3)), gid="line:asymptote")
            axd.annotate(f"asymptote e^(−qτ) = {curve.asymptotic_slope:.4g}", xy=(S[0], curve.asymptotic_slope),
                         xytext=(2, -3), textcoords="offset points", va="top", fontsize=7.5, color=INK["muted"],
                         parse_math=False)
            axd.set_ylim(0.0, 1.08 * curve.asymptotic_slope)
            axd.set_ylabel("Δ = ∂V/∂S")
            axd.set_title("Δ rises with S (the slope of V)", loc="left", fontsize=9.5)
            axd.tick_params(labelbottom=False)
            axg.plot(S, curve.gamma, color=CURVE_COLORS["gamma"], gid="line:gamma")
            axg.plot(spots, curve.spot_gamma, "o", color=CURVE_COLORS["gamma"], ms=5, mec=INK["surface"],
                     gid="line:gamma-points")
            axg.set_ylim(bottom=0.0)
            axg.set_ylabel("Γ = ∂²V/∂S²")
            axg.set_xlabel("underlying price S")
            axg.set_title("Γ > 0: Δ increases as S rises", loc="left", fontsize=9.5)
    return fig


def plot_waterfall(wf, *, ax=None, title=None):
    """Draw the F5 waterfall: explain bars floating on the running total, the residual, the total.

    Every bar carries its name (tick label) and value (label at its end) in the component colour
    (``wf.colors``). If a bar is missing (NaN), every finite bar is drawn from zero (no running
    total exists) and the missing ones are labelled "n/a". ``title`` defaults to the selection and
    method. Returns the Figure.
    """
    plt = _pyplot()
    if not isinstance(wf, Waterfall):
        raise ValueError(f"wf must be a Waterfall (from waterfall_data), got {type(wf).__name__}")
    if title is not None and not isinstance(title, str):
        raise ValueError(f"title must be a str or None, got {_short(title)}")
    nb, k = len(wf.bars), len(wf.components)
    vals = wf.bar_values
    floating = wf.complete
    bottoms = np.r_[wf.cumulative[:k], wf.explained, 0.0] if floating else np.zeros(nb)
    x = np.arange(nb, dtype=np.float64)
    width = 0.62
    with plt.rc_context(dict(RC_PARAMS)):
        if ax is None:
            fig, main = _figure(plt, max(6.5, 0.78 * nb + 2.2), 4.6, wf.caption)
            ax = main.add_subplot()
        else:
            fig = ax.figure
        ax.axhline(0.0, color=INK["baseline"], lw=0.9, zorder=1)
        for i, name in enumerate(wf.bars):
            v = float(vals[i])
            if not math.isfinite(v):
                ax.annotate(MISSING_SYMBOL, xy=(x[i], 0.0), xytext=(0, 3), textcoords="offset points",
                            ha="center", va="bottom", fontsize=7.5, color=INK["muted"], gid=f"value:{i}:{name}")
                continue
            patch = ax.bar(x[i], v, bottom=bottoms[i], width=width, color=wf.colors[i],
                           edgecolor=INK["surface"], linewidth=0.6, zorder=2).patches[0]
            patch.set_gid(f"bar:{i}:{name}")
            up = v >= 0.0
            ax.annotate(_signed(v), xy=(x[i], bottoms[i] + v), xytext=(0, 3 if up else -3),
                        textcoords="offset points", ha="center", va="bottom" if up else "top", fontsize=7.5,
                        color=INK["primary"], gid=f"value:{i}:{name}", parse_math=False)
        if floating:
            tops = bottoms + vals
            for i in range(nb - 1):
                ax.plot([x[i] + width / 2.0, x[i + 1] - width / 2.0], [tops[i], tops[i]], color=INK["muted"],
                        lw=0.7, ls=(0, (2, 2)), zorder=1)
        else:
            ax.text(0.01, 0.98, "missing component(s) (n/a): bars drawn from zero, no running total",
                    transform=ax.transAxes, ha="left", va="top", fontsize=7.5, color=INK["secondary"])
        ax.set_xticks(x)
        rotate = nb > 7
        ax.set_xticklabels(list(wf.bars), rotation=35 if rotate else 0, ha="right" if rotate else "center")
        ax.set_xlim(-0.6, nb - 0.4)
        ax.grid(axis="x", visible=False)
        # explicit limits: the floating bars' bottoms are sticky edges, which would cancel any margin
        ends = np.r_[0.0, bottoms, bottoms + vals]
        ends = ends[np.isfinite(ends)]
        lo, hi = float(ends.min()), float(ends.max())           # ends include 0, so lo <= 0 <= hi
        if hi > lo:
            pad = 0.14 * (hi - lo)
            ax.set_ylim(lo - pad if lo < 0.0 else 0.0, hi + pad if hi > 0.0 else 0.0)
        else:                                                    # every bar is exactly 0
            ax.set_ylim(-1.0, 1.0)
        ax.set_ylabel("P&L (currency, N applied)")
        how = wf.method + (f", Level {wf.level}" if wf.level else "")
        ax.set_title(title if title is not None else f"P&L attribution (F5): {wf.label} · {how}", loc="left")
    return fig


def _heat_text(v: float, relative: bool) -> str:
    if not math.isfinite(v):
        return MISSING_SYMBOL
    text = f"{v:+.1%}" if relative else f"{v + 0.0:.3g}"
    return text.replace("-", "−")


def plot_taylor_error_heatmap(grid, *, ax=None, relative=False):
    """Draw the Taylor-vs-revaluation error surface of a ``revalue_grid`` result.

    Cells are ``grid.error`` = P&L − Taylor (currency, N applied) over spot shocks (rows, relative)
    × vol shocks (columns, absolute, in vol points), or with ``relative=True`` error / |P&L| (n/a
    where |P&L| <= 1e-12·max|P&L|). The colour scale is diverging and symmetric about 0; NaN cells
    are "n/a" and counted in the caption. Returns the Figure.
    """
    plt = _pyplot()
    mcolors = require_extra("matplotlib.colors")
    from ..exposure.scenarios import GridResult          # lazy: keeps ``import dlab.viz.attribution`` light
    if not isinstance(grid, GridResult):
        raise ValueError(f"grid must be a dlab.exposure.scenarios.GridResult (from revalue_grid), got "
                         f"{type(grid).__name__}")
    rel = _require_bool(relative, "relative")
    if grid.error is None or grid.taylor_level == "none":
        raise ValueError("grid has no Taylor surface (taylor_level='none'): run revalue_grid with taylor_level "
                         "'A', 'B' or 'B+'")
    spot = np.asarray(grid.spot_shocks, dtype=np.float64)
    if spot.ndim != 1:
        raise ValueError("grid has per-underlying spot shocks (shape (n_u, L)), which have no single spot axis; "
                         "plot a grid with common relative spot shocks")
    vol = np.asarray(grid.vol_shocks, dtype=np.float64)
    err = np.asarray(grid.error, dtype=np.float64)
    pnl = np.asarray(grid.pnl, dtype=np.float64)
    if rel:
        mag = np.abs(pnl)
        finite = mag[np.isfinite(mag)]
        floor = 1e-12 * float(finite.max()) if finite.size else math.inf
        data = np.full(err.shape, np.nan)
        ok = mag > floor
        data[ok] = err[ok] / mag[ok]
    else:
        data = err
    finite = data[np.isfinite(data)]
    span = float(np.max(np.abs(finite))) if finite.size else 0.0
    span = span if span > 0.0 else 1.0
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "dlab_diverging", [SIGN_COLORS[SIGN_SYMBOLS[-1]], INK["neutral"], SIGN_COLORS[SIGN_SYMBOLS[1]]]
    ).with_extremes(bad=INK["surface"])
    norm = mcolors.Normalize(vmin=-span, vmax=span)
    n_s, n_v = data.shape
    vp = ConventionSet().vol_point
    level = grid.taylor_level
    n_inv, n_eng = int(np.sum(grid.n_invalid)), int(np.sum(grid.n_engine_error))
    n_nan = int(np.sum(~np.isfinite(data)))
    trunc = grid.diagnostics.get("truncation") if isinstance(grid.diagnostics, Mapping) else None
    n_pos = len(np.atleast_1d(grid.diagnostics.get("base_values", ()))) if isinstance(grid.diagnostics, Mapping) \
        else 0
    caption = (f"Taylor-vs-revaluation error: full revaluation P&L minus the Level {level} Taylor approximation at "
               f"the base Greeks (error = P&L − Taylor, the sign of an attribution residual)"
               f"{', relative to |P&L| (n/a where |P&L| <= 1e-12·max|P&L|)' if rel else ', currency, N applied'}; "
               f"{n_pos} position(s), base value {_signed(grid.base_value, 6)}; spot shocks "
               f"{_heat_text(spot.min(), True)} … {_heat_text(spot.max(), True)} relative ({n_s}), vol shocks "
               f"{_signed(vol.min() / vp, 3)} … {_signed(vol.max() / vp, 3)} vol points absolute ({n_v}), "
               f"{grid.vol_move}; horizon {grid.horizon:g} y; shock source {grid.shock_source}; measures "
               f"{', '.join(grid.measures)}; n/a cells {n_nan} (position-cells with σ + dv < 0: n_invalid "
               f"{n_inv}; engine failures: n_engine_error {n_eng})"
               + (f"; truncation {trunc}" if isinstance(trunc, str) else ""))
    with plt.rc_context(dict(RC_PARAMS)):
        if ax is None:
            fig, main = _figure(plt, max(6.8, 0.62 * n_v + 3.0), max(4.6, 0.42 * n_s + 1.6), caption)
            ax = main.add_subplot()
        else:
            fig = ax.figure
        img = ax.imshow(np.ma.masked_invalid(data), cmap=cmap, norm=norm, origin="lower", aspect="auto",
                        interpolation="nearest")
        img.set_gid("heatmap")
        if n_s * n_v <= 400:
            size = max(5.5, min(8.0, 72.0 / max(n_s, n_v)))
            for i in range(n_s):
                for j in range(n_v):
                    v = float(data[i, j])
                    color = _ink_on(cmap(norm(v))) if math.isfinite(v) else INK["muted"]
                    ax.text(j, i, _heat_text(v, rel), ha="center", va="center", fontsize=size, color=color,
                            gid=f"cellvalue:{i}:{j}", parse_math=False)
        ax.set_xticks(np.arange(n_v))
        ax.set_xticklabels([_signed(dv / vp, 3) if dv != 0.0 else "0" for dv in vol])
        ax.set_yticks(np.arange(n_s))
        ax.set_yticklabels([_heat_text(ds, True) if ds != 0.0 else "0" for ds in spot])
        ax.set_xlabel(f"vol shock (absolute, vol points of {vp:g})")
        ax.set_ylabel("spot shock (relative)")
        ax.grid(False)
        bar = ax.figure.colorbar(img, ax=ax, shrink=0.92)
        bar.set_label("relative error (P&L − Taylor) / |P&L|" if rel
                      else "Taylor error = P&L − Taylor (currency, N applied)")
        if rel:
            bar.ax.yaxis.set_major_formatter(require_extra("matplotlib.ticker").PercentFormatter(1.0))
        ax.set_title(f"Taylor Level {level} error over spot × vol shocks", loc="left")
    return fig


def save_figure(fig, path) -> pathlib.Path:
    """Save ``fig`` to ``path`` (format from the suffix; parent directories created) and return the
    resolved path. PNG at 150 dpi with a tight bounding box on the figure's surface colour; PDF / SVG
    without creation dates, so output is reproducible. The caller keeps (and closes) the figure.
    """
    require_extra("matplotlib.pyplot")
    mfigure = require_extra("matplotlib.figure")
    if not isinstance(fig, mfigure.Figure):
        raise ValueError(f"fig must be a matplotlib Figure, got {type(fig).__name__}")
    if not isinstance(path, (str, os.PathLike)):
        raise ValueError(f"path must be a str or path-like, got {_short(path)}")
    p = pathlib.Path(path)
    fmt = p.suffix[1:].lower()
    if not fmt:
        raise ValueError(f"path must end in a file suffix naming the format (e.g. '.png'), got {str(p)!r}")
    supported = fig.canvas.get_supported_filetypes()
    if fmt not in supported:
        raise ValueError(f"unsupported figure format {fmt!r}; supported: {sorted(supported)}")
    p.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"pdf": {"CreationDate": None}, "svg": {"Date": None}}.get(fmt)
    fig.savefig(p, format=fmt, dpi=_DPI, bbox_inches="tight", facecolor=fig.get_facecolor(), metadata=metadata)
    return p.resolve()
