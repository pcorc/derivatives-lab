"""Track D figures D1-D4: variance-matched law densities, price differences, smiles and Greeks.

Purpose
    Show what changes when the terminal log price X = ln(S_T/F) = μ + sZ follows a non-normal
    standardized shape law Z at a common σ (variance-matched, shape-only comparison; SPEC_GREEKS
    §4.5 D1-D4): the cause (D1, the densities of X, linear and log-y), effect 1 (D2, the OTM price
    difference against Black-Scholes across strikes), effect 2 (D3, the implied-vol smile) and
    effect 3 (D4, the Greek profiles Δ, Γ, scale-vega, vanna, volga, charm). Every plotted number
    comes from ``dlab.distributions`` at run time (``compare_laws`` for D1-D3, ``law_price`` and
    ``dlab.greeks.numerical.numerical_greeks`` for D4) and is held in a pure-numpy data object with
    a computed caption, measure labels and units; no number is typed in by hand.

API (Phase 6 interface contract §4.5; names carry the prefix ``law_``)
    plot data (pure numpy; frozen, eq=False; caption, ``measures``, ``units``, ``diagnostics``):
    law_density_data(laws=None, *, S=100.0, T=0.5, r=0.03, sigma=0.2, q=0.01, points=401)
        -> LawDensityData                                                              (D1) [M]
    law_price_diff_data(laws=None, *, S=100.0, K=None, T=0.5, r=0.03, sigma=0.2, q=0.01)
        -> LawPriceDiffData                                                            (D2) [M]
    law_smile_data(laws=None, *, S=100.0, K=None, T=0.5, r=0.03, sigma=0.2, q=0.01)
        -> LawSmileData                                                                (D3) [M]
    law_greek_profile_data(laws=None, *, S=None, K=100.0, T=0.5, r=0.03, sigma=0.2, q=0.01,
                           right="call") -> LawGreekProfileData                   (D4) [M] / [H]
    figures (matplotlib through ``dlab._util.compat.require_extra``, only inside these calls; save
    with ``dlab.viz.attribution.save_figure``):
    plot_law_densities(d, *, log_y=False, ax=None) -> Figure        (D1 linear, or log-y)
    plot_law_price_diff(d) -> Figure                                (D2: difference and ratio panels)
    plot_law_smiles(d, *, ax=None) -> Figure                        (D3)
    plot_law_greek_profiles(d) -> Figure                            (D4: six panels)
    ``notebooks/distributions_lab.py`` writes D1_densities.png, D1_densities_log.png,
    D2_price_diff.png, D3_smiles.png and D4_greek_profiles.png to ``$DLAB_FIGURE_DIR`` or
    ``docs/figures/distributions/``.

Laws and market (contract §4.5)
    ``laws=None`` takes the four Track D Phase 1 laws: Normal, Laplace (scale 1/√2), the truncated t
    (ν 4, c 10; reading B) and the Poisson-normal mixture built ``from_merton(λ 1, μ_J −0.05, δ 0.1,
    σ_d 0.2, T)`` at the figure's horizon T. The market defaults to M0 (S 100, T 0.5, r 0.03,
    q 0.01, σ 0.2). **Which σ:** every law is priced at the common σ passed in (variance-matched),
    Black-Scholes at the same σ; the mixture is therefore compared at the common σ, not at its
    Merton σ_total = √(σ_d² + λ(μ_J² + δ²)). Each caption says "common σ (variance-matched)", states
    σ and, when a mixture is present, its σ_total that is *not* used.

Equations (F = S e^{(r−q)T}, DF = e^{−rT}, s = σ√T, k = ln(K/F); contract §4.2-§4.3)
    D1: f_X(x) = f_Z((x − μ)/s)/s, μ = −ln M_Z(s), on x ∈ [−8s, 8s] (``compare_laws``); the Normal
        law's f_X is the Black-Scholes lognormal density of ln(S_T/F).
    D2: OTM_law(K) − OTM_BS(K) at the common σ (the OTM option: call for K ≥ F, else put; the call
        and put differences are equal by parity) and the ratio OTM_law/OTM_BS (log scale).
    D3: IV_law(K) = BS⁻¹(OTM_law(K)) (``dlab.vol.implied_vol`` on the OTM option); IV_BS = σ.
    D4: Δ, Γ and the scale-vega ∂V/∂σ at fixed law shape analytic (``law_price(greeks=True)``,
        claim M6); vanna ∂²V/∂S∂σ, volga ∂²V/∂σ² and charm ∂Δ/∂t (= −∂Δ/∂T, per calendar year) by
        central finite differences of the deterministic-node law price
        (``numerical_greeks(law_price, ..., model_kwargs={"law": law})``), all at fixed law shape.

Units
    Strikes, spots, prices and price differences: currency per unit of underlying; x and k:
    dimensionless log-moneyness; densities per unit of x; implied vols decimal annualized
    (ACT/365F) per 1.00 of σ; Greeks raw calculus (``dlab.core.result.GREEK_UNITS``; vega per 1.00
    of the law σ, ``vega_kind="sigma"``; charm per calendar year). Display scaling exists only in
    ``dlab.greeks.units`` and is not applied here. Every object has a ``units`` entry for every
    numeric field.

Labels (contract §0.5)
    The data objects are mixed: ``measures[field]`` lists the row labels "Q-model:law:<name>" (one
    per law, an assumed terminal law under Q); D2 / D3 differences carry the law labels plus "Q"
    (the Black-Scholes reference); the Black-Scholes OTM row of D2 is ("Q",). The figure legends
    show "Q-model:law:<name>" for every law.

Colours (``dlab.viz._style``; dataviz method)
    The Normal law is the Black-Scholes reference and is drawn in secondary ink; the other laws take
    the categorical slots in fixed order (blue, orange, aqua, ...; never cycled), the same hue for a
    law in D1-D4. Figures are static: every plotted number is in the data object (the table view),
    and the notebook prints the key rows.

Import rules (contract §1.3, §11; Phase 3 §11)
    The module level imports only the standard library, numpy and dlab (never matplotlib or
    pandas); matplotlib loads through ``require_extra`` inside the ``plot_*`` functions only;
    ``dlab/__init__`` never imports viz. The private helpers ``_check_law`` (pricing) and
    ``_row_names`` (smile) are B3's own; the sealing / validation helpers are those of
    ``dlab.viz.bs1973`` (one validation policy across the figure modules).

Sources: Phase 6 interface contract §0.3 DL6, DL8, DL9, §0.5 (labels, units), §4.2, §4.3, §4.5;
    SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §4.5 (D1-D4), §8 Phase 1 ("Renders; legend shows measure
    label"), §9.6; specs/COMPONENT_CATALOG.md GV.C15 (law comparison runner); ERRATA GV-29 (the
    largest absolute D2 difference is at the money; only relative differences peak in the wings),
    GV-28 (strike-relative accuracy of wing prices and IVs), GV-11 (the mixture is Merton only at
    σ_total), GV-06 (Laplace closed form), M6 (Greek formulas). Tags: [M] plot data (law pricer,
    smiles); [H] the shape-fixed charm / vanna / volga of the law pricer.

Limitations
    * One market per figure (scalar S, T, r, σ, q); D4 profiles one strike and one right.
    * D4 vanna / volga / charm are finite differences (central, the ``numerical_greeks`` default
      steps): about 1e-7 relative off the Laplace peak, and O(h) near the Laplace density kink
      x = μ, where the second σ-derivatives jump (one grid point of the default profile).
    * Shape-fixed Greeks: θ-type derivatives (charm) keep the law shape fixed when T moves; for the
      mixture that is not Merton's charm (DL7).
    * Settings are figure settings: NaN and ±inf raise instead of propagating; strike and spot
      grids must be strictly increasing and > 0.
    * Static figures (no hover layer); colours validated for the light surface only.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

from .._util.compat import trapezoid
from ..core.result import GREEK_UNITS
from .bs1973 import (
    EMPTY,
    _count,
    _plot_kit,
    _require_data,
    _scalar,
    _seal,
    _single_axes,
    _vector,
)

__all__ = [
    "LawDensityData", "law_density_data", "LawPriceDiffData", "law_price_diff_data",
    "LawSmileData", "law_smile_data", "LawGreekProfileData", "law_greek_profile_data",
    "plot_law_densities", "plot_law_price_diff", "plot_law_smiles", "plot_law_greek_profiles",
]

#: the D4 Greeks in panel order: analytic first (law_price greeks=True), then finite differences
GREEK_PROFILE_NAMES: tuple[str, ...] = ("delta", "gamma", "vega", "vanna", "volga", "charm")
_ANALYTIC = ("delta", "gamma", "vega")
_NUMERICAL = ("vanna", "volga", "charm")
#: the Phase 1 mixture of contract §4.5 (Merton parameters; horizon = the figure's T)
_MIXTURE = MappingProxyType({"lam": 1.0, "mu_j": -0.05, "delta": 0.1, "sigma_d": 0.2})
_DENSITY_HALF_WIDTH = 8.0                       # D1 grid x ∈ [−8s, 8s] (compare_laws)
_MAX_POINTS = 100_000                           # compare_laws density_points bound
_NORMAL = "normal"
_BS_ROW = "black_scholes"
_PRICE = "currency per unit of underlying"
_SIGMA_UNIT = "decimal annualized volatility (ACT/365F), per 1.00"
_MARKET_UNITS = {
    "S": "currency (spot)",
    "T": "years to expiry (ACT/365F)",
    "r": "continuous rate, decimal per year",
    "q": "continuous dividend yield, decimal per year",
    "sigma": f"{_SIGMA_UNIT}: the common σ every law (and Black-Scholes) is priced at",
    "forward": "currency: F = S e^{(r−q)T}",
    "s": "dimensionless: s = σ√T, the sd of X = ln(S_T/F) under every law",
}


# --------------------------------------------------------------------------------------------- #
# shared helpers
# --------------------------------------------------------------------------------------------- #
def _default_laws(T: float) -> tuple[Any, ...]:
    """The four Track D Phase 1 laws (contract §4.5), the mixture at horizon ``T``."""
    from ..distributions.laws import Laplace, Normal, PoissonNormalMixture, TruncatedStudentT

    return (Normal(), Laplace(), TruncatedStudentT(nu=4.0, truncation_sd=10.0),
            PoissonNormalMixture.from_merton(_MIXTURE["lam"], _MIXTURE["mu_j"],
                                             _MIXTURE["delta"], _MIXTURE["sigma_d"], T))


def _laws(laws: Any, T: float) -> tuple[Any, ...]:
    """``None`` -> the default laws at horizon T; else a non-empty sequence of law instances."""
    if laws is None:
        return _default_laws(T)
    if isinstance(laws, (str, bytes)) or not isinstance(laws, Sequence) or len(laws) == 0:
        raise ValueError(f"laws must be None or a non-empty sequence of StandardizedLaw "
                         f"instances, got {laws!r}")
    from ..distributions.pricing import _check_law

    return tuple(_check_law(law) for law in laws)


def _market(S: Any, T: Any, r: Any, sigma: Any, q: Any) -> tuple[float, ...]:
    """Scalar figure settings: S, T, σ finite and > 0; r, q finite (ValueError naming each)."""
    return (_scalar(S, "S", positive=True), _scalar(T, "T", positive=True), _scalar(r, "r"),
            _scalar(sigma, "sigma", positive=True), _scalar(q, "q"))


def _grid(x: Any, name: str) -> np.ndarray:
    """A strictly increasing 1-D grid of finite values > 0 (a plot axis; ValueError naming it)."""
    a = _vector(x, name)
    if not np.all(a > 0.0):
        raise ValueError(f"{name} must be > 0, got {a.tolist()}")
    if not np.all(np.diff(a) > 0.0):
        raise ValueError(f"{name} must be strictly increasing (a plot axis), got {a.tolist()}")
    return a


def _title(law: Any) -> str:
    """A readable law name with its parameters (legend text, before the measure label)."""
    p = dict(law.params)
    if law.name == _NORMAL:
        return "Normal (≡ Black-Scholes)"
    if law.name == "laplace":
        return "Laplace"
    if law.name == "t_trunc":
        return f"truncated t (ν {p['nu']:g}, c {p['truncation_sd']:g})"
    if law.name == "poisson_normal_mixture":
        return (f"Merton mixture (λ {_g(p['lam'])}, μ_J {_g(p['mu_j'])}, δ {_g(p['delta'])}, "
                f"σ_d {_g(p['sigma_d'])})")
    return str(law.name)


def _g(x: float) -> str:
    """``:g`` with a typographic minus (legend text)."""
    return f"{x:g}".replace("-", "\u2212")


def _legend(law: Any, label: str) -> str:
    return f"{_title(law)}: {label}"


def _sigma_text(sigma: float, T: float, laws: Sequence[Any]) -> str:
    """The "which σ" statement every caption carries (contract §4.5)."""
    text = (f"common σ (variance-matched): every law priced at σ = {sigma:g} "
            f"(s = σ√T = {sigma * math.sqrt(T):.6g}), Black-Scholes at the same σ")
    for law in laws:
        if law.name == "poisson_normal_mixture":
            p = dict(law.params)
            text += (f"; the mixture (Merton shape λ {p['lam']:g}, μ_J {p['mu_j']:g}, "
                     f"δ {p['delta']:g}, σ_d {p['sigma_d']:g}, horizon {p['horizon']:g} y) is at "
                     f"the common σ {sigma:g}, not its σ_total {float(law.sigma_total):.6g} "
                     f"(ERRATA GV-11)")
    return text


def _market_text(S: float, T: float, r: float, q: float, F: float) -> str:
    return f"S {S:g}, T {T:g} y, r {r:g}, q {q:g} (F {F:.6g})"


def _forward(S: float, T: float, r: float, q: float) -> float:
    return S * math.exp((r - q) * T)


def _row_labels(laws: Sequence[Any]) -> tuple[str, ...]:
    return tuple(f"Q-model:law:{law.name}" for law in laws)


def _diff_labels(row_labels: Sequence[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys((*row_labels, "Q")))


def _compare(laws: Sequence[Any], S: float, K: np.ndarray, T: float, r: float, sigma: float,
             q: float, points: int = 401):
    """The law comparison runner (``dlab.distributions.compare_laws``; Black-Scholes row last)."""
    from ..distributions.smile import compare_laws

    return compare_laws(list(laws), S, K, T, r, sigma, q, include_bs=True, density_points=points)


def _str_array(x: Any) -> np.ndarray:
    a = np.array(x, dtype=str)
    a.setflags(write=False)
    return a


def _seal_rows(obj: Any, arrays: Sequence[str], floats: Sequence[str], names: str = "law_names",
               *, str_arrays: Sequence[str] = ()) -> None:
    """Seal a plot-data object (``_seal``) plus its string arrays and tuple fields."""
    for name in str_arrays:
        object.__setattr__(obj, name, _str_array(getattr(obj, name)))
    for name in (names, "legend_labels"):
        object.__setattr__(obj, name, tuple(str(x) for x in getattr(obj, name)))
    _seal(obj, arrays, floats)
    L = len(getattr(obj, names))
    if len(obj.legend_labels) != L:
        raise ValueError(f"{type(obj).__name__}: one legend label per law needed")


# --------------------------------------------------------------------------------------------- #
# D1: densities
# --------------------------------------------------------------------------------------------- #
_D1_UNITS: Mapping[str, str] = MappingProxyType({
    **_MARKET_UNITS,
    "x": "dimensionless: x = ln(S_T/F) (grid on [−8s, 8s])",
    "density": "probability density of X per unit of x; row j = law j",
    "mu": "dimensionless: μ = −ln M_Z(s), each law's martingale correction (E e^X = 1)",
    "mass_on_grid": "dimensionless: trapezoid ∫ f_X dx over the grid (1 minus the mass beyond ±8s)",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class LawDensityData:
    """D1: densities f_X of X = ln(S_T/F) per law at the common σ (linear and log-y figures).

    Arrays: ``x`` (m,); ``density`` (L, m), row j = law j; ``mu`` and ``mass_on_grid`` (L,).
    ``law_names`` (the ``compare_laws`` row names) and ``legend_labels`` (law and its measure label)
    per law. Scalars S, T, r, q, sigma, forward, s. Mixed ``measures`` (row labels). Read-only.
    """

    x: np.ndarray
    density: np.ndarray
    mu: np.ndarray
    mass_on_grid: np.ndarray
    law_names: tuple[str, ...]
    legend_labels: tuple[str, ...]
    S: float
    T: float
    r: float
    q: float
    sigma: float
    forward: float
    s: float
    caption: str
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str] = field(default_factory=lambda: _D1_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal_rows(self, ("x", "density", "mu", "mass_on_grid"),
                   ("S", "T", "r", "q", "sigma", "forward", "s"))
        L, m = len(self.law_names), self.x.size
        if self.x.ndim != 1 or self.density.shape != (L, m) or self.mu.shape != (L,) \
                or self.mass_on_grid.shape != (L,):
            raise ValueError(f"LawDensityData: x (m,), density (L, m), mu and mass_on_grid (L,) "
                             f"needed for L = {L} laws")


def law_density_data(laws=None, *, S=100.0, T=0.5, r=0.03, sigma=0.2, q=0.01,
                     points=401) -> LawDensityData:
    """D1 plot data: the density of X = ln(S_T/F) under each law at the common σ.

    ``laws=None`` uses the four Phase 1 laws (module docstring); S, T, σ > 0 and r, q finite
    scalars; ``points`` an integer grid size in [3, 100000] on x ∈ [−8s, 8s]. The densities are
    ``compare_laws(...).density`` (the runner; their rows do not depend on the strikes). Raises
    ValueError naming the argument; an inadmissible law raises ``InadmissibleLawError``.
    """
    S, T, r, sigma, q = _market(S, T, r, sigma, q)
    m = _count(points, "points", minimum=3)
    if m > _MAX_POINTS:
        raise ValueError(f"points must be an int in [3, {_MAX_POINTS}], got {points!r}")
    laws = _laws(laws, T)
    F = _forward(S, T, r, q)
    c = _compare(laws, S, np.array([F]), T, r, sigma, q, m)
    L = len(laws)
    x = np.asarray(c.density_x, dtype=np.float64)
    dens = np.asarray(c.density, dtype=np.float64)[:L]
    names = c.law_names[:L]
    mu = np.array([float(c.diagnostics["mu_by_law"][nm]) for nm in names])
    mass = np.array([trapezoid(row, x) for row in dens])
    labels = _row_labels(laws)
    s = float(c.diagnostics["s"])
    caption = (
        f"D1 (Track D, cause): densities of X = ln(S_T/F) = μ + sZ under {L} standardized laws, "
        f"each with its own martingale correction μ = −ln M_Z(s) "
        f"({'; '.join(f'{nm} {v:.6g}' for nm, v in zip(names, mu))}), on x ∈ [−{_DENSITY_HALF_WIDTH:g}s, "
        f"{_DENSITY_HALF_WIDTH:g}s] ({m} points; mass on the grid "
        f"{float(np.min(mass)):.6g} to {float(np.max(mass)):.6g}); {_sigma_text(sigma, T, laws)}; "
        f"{_market_text(S, T, r, q, F)}; the Normal law is the Black-Scholes lognormal")
    diagnostics = {
        "runner": "dlab.distributions.compare_laws (density rows)",
        "runner_caption": c.diagnostics["caption"],
        "law_params": {nm: dict(law.params) for nm, law in zip(names, laws)},
        "sigma_by_law": {nm: sigma for nm in names},
        "n_nonpositive": {nm: int(np.count_nonzero(row <= 0.0)) for nm, row in zip(names, dens)},
        "variance_matched": True,
        "tag": "M (laws, compare_laws)",
    }
    return LawDensityData(
        x=x, density=dens, mu=mu, mass_on_grid=mass, law_names=names,
        legend_labels=tuple(_legend(law, lab) for law, lab in zip(laws, labels)), S=S, T=T, r=r,
        q=q, sigma=sigma, forward=F, s=s, caption=caption,
        measures={"density": labels, "mu": labels, "mass_on_grid": labels},
        diagnostics=diagnostics)


# --------------------------------------------------------------------------------------------- #
# D2: price difference vs Black-Scholes
# --------------------------------------------------------------------------------------------- #
_D2_UNITS: Mapping[str, str] = MappingProxyType({
    **_MARKET_UNITS,
    "strikes": "currency (strike grid)",
    "k": "dimensionless: k = ln(K/F)",
    "otm_right": "option right of otm_price and bs_otm per strike ('call' for K ≥ F, else 'put')",
    "otm_price": f"{_PRICE}: the law's OTM price (call for K ≥ F, else put); row j = law j",
    "bs_otm": f"{_PRICE}: the Black-Scholes OTM price at the common σ",
    "price_diff": f"{_PRICE}: OTM_law − OTM_BS (D2; equal for the call and the put by parity)",
    "price_ratio": "dimensionless: OTM_law / OTM_BS (relative D2; 1 = Black-Scholes)",
    "largest_abs_strike": "currency: the strike of the largest |price_diff| per law",
    "largest_abs_diff": f"{_PRICE}: the signed price_diff at largest_abs_strike per law",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class LawPriceDiffData:
    """D2: OTM price under each law minus Black-Scholes at the common σ, across strikes.

    Arrays: ``strikes``, ``k``, ``bs_otm``, ``otm_right`` (n,); ``otm_price``, ``price_diff``,
    ``price_ratio`` (L, n); per law (L,): ``largest_abs_strike``, ``largest_abs_diff``. Scalars S, T,
    r, q, sigma, forward, s. Mixed ``measures``. Read-only.
    """

    strikes: np.ndarray
    k: np.ndarray
    otm_right: np.ndarray
    otm_price: np.ndarray
    bs_otm: np.ndarray
    price_diff: np.ndarray
    price_ratio: np.ndarray
    largest_abs_strike: np.ndarray
    largest_abs_diff: np.ndarray
    law_names: tuple[str, ...]
    legend_labels: tuple[str, ...]
    S: float
    T: float
    r: float
    q: float
    sigma: float
    forward: float
    s: float
    caption: str
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str] = field(default_factory=lambda: _D2_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal_rows(self, ("strikes", "k", "otm_price", "bs_otm", "price_diff", "price_ratio",
                          "largest_abs_strike", "largest_abs_diff"),
                   ("S", "T", "r", "q", "sigma", "forward", "s"), str_arrays=("otm_right",))
        L, n = len(self.law_names), self.strikes.size
        rows = ("otm_price", "price_diff", "price_ratio")
        if any(getattr(self, f).shape != (L, n) for f in rows) or any(
                getattr(self, f).shape != (n,) for f in ("k", "bs_otm", "otm_right")) or any(
                getattr(self, f).shape != (L,) for f in ("largest_abs_strike", "largest_abs_diff")):
            raise ValueError(f"LawPriceDiffData: rows (L, n), strike arrays (n,) and per-law arrays "
                             f"(L,) needed for L = {L}, n = {n}")


def _strike_grid(K: Any, S: float, name: str = "K") -> tuple[np.ndarray, str]:
    if K is None:
        return np.arange(60, 161) * (S / 100.0), "default: 101 strikes K = S·j/100, j = 60..160"
    return _grid(K, name), "caller"


def law_price_diff_data(laws=None, *, S=100.0, K=None, T=0.5, r=0.03, sigma=0.2,
                        q=0.01) -> LawPriceDiffData:
    """D2 plot data: OTM_law − OTM_BS (and the ratio OTM_law/OTM_BS) per law across strikes.

    ``K=None`` uses 101 strikes S·j/100, j = 60..160 (K 60, 61, ..., 160 at S 100); otherwise a
    strictly increasing array of strikes > 0. Values are ``compare_laws(...)`` rows (the runner):
    ``otm_price`` per law, the Black-Scholes row, ``price_diff_vs_bs``. Raises ValueError naming the
    argument.
    """
    S, T, r, sigma, q = _market(S, T, r, sigma, q)
    K, grid_note = _strike_grid(K, S)
    laws = _laws(laws, T)
    F = _forward(S, T, r, q)
    c = _compare(laws, S, K, T, r, sigma, q)
    L = len(laws)
    otm = np.asarray(c.otm_price, dtype=np.float64)
    bs_otm = otm[L]
    diff = np.asarray(c.price_diff_vs_bs, dtype=np.float64)[:L]
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(bs_otm > 0.0, otm[:L] / bs_otm, np.nan)
    idx = np.argmax(np.abs(diff), axis=1)
    big_K = c.strikes[idx]
    big_d = diff[np.arange(L), idx]
    names = c.law_names[:L]
    labels = _row_labels(laws)
    rights = np.where(K >= F, "call", "put")
    finite = [row[np.isfinite(row)] for row in ratio]
    span = [(float(np.min(v)), float(np.max(v))) if v.size else (math.nan, math.nan)
            for v in finite]
    caption = (
        f"D2 (Track D, effect 1): OTM price under each law minus Black-Scholes at the same σ, "
        f"{K.size} strikes K ∈ [{K[0]:g}, {K[-1]:g}] (call for K ≥ F, put below; the call and put "
        f"differences are equal by parity); largest |law − BS| per law: "
        f"{'; '.join(f'{nm} {d:+.6g} at K {k:g}' for nm, d, k in zip(names, big_d, big_K))}; "
        f"lower panel the ratio OTM_law/OTM_BS on a log scale, range per law "
        f"{'; '.join(f'{nm} {lo:.4g} to {hi:.4g}' for nm, (lo, hi) in zip(names, span))} "
        f"(ERRATA GV-29: the absolute difference peaks at the money, only the relative one in "
        f"the wings); "
        f"{_sigma_text(sigma, T, laws)}; {_market_text(S, T, r, q, F)}")
    diagnostics = {
        "runner": "dlab.distributions.compare_laws (otm_price, price_diff_vs_bs, BS row)",
        "runner_caption": c.diagnostics["caption"],
        "law_params": {nm: dict(law.params) for nm, law in zip(names, laws)},
        "sigma_by_law": {nm: sigma for nm in names},
        "code_counts": {nm: c.diagnostics["code_counts"][nm] for nm in (*names, _BS_ROW)},
        "strike_grid": grid_note,
        "variance_matched": True,
        "tag": "M (law pricer; compare_laws)",
    }
    diff_labels = _diff_labels(labels)
    return LawPriceDiffData(
        strikes=K, k=np.asarray(c.k), otm_right=rights, otm_price=otm[:L], bs_otm=bs_otm,
        price_diff=diff, price_ratio=ratio, largest_abs_strike=big_K, largest_abs_diff=big_d,
        law_names=names, legend_labels=tuple(_legend(law, lab) for law, lab in zip(laws, labels)),
        S=S, T=T, r=r, q=q, sigma=sigma, forward=F, s=float(c.diagnostics["s"]), caption=caption,
        measures={"otm_price": labels, "bs_otm": ("Q",), "price_diff": diff_labels,
                  "price_ratio": diff_labels, "largest_abs_diff": diff_labels},
        diagnostics=diagnostics)


# --------------------------------------------------------------------------------------------- #
# D3: smiles
# --------------------------------------------------------------------------------------------- #
_D3_UNITS: Mapping[str, str] = MappingProxyType({
    **_MARKET_UNITS,
    "strikes": "currency (strike grid)",
    "k": "dimensionless: k = ln(K/F) (the smile's x axis)",
    "iv": f"{_SIGMA_UNIT}: Black-Scholes implied vol of the law's OTM price; row j = law j",
    "iv_diff": f"{_SIGMA_UNIT}: IV_law − σ (D3 against the flat Black-Scholes smile)",
    "codes": "reason code (dlab.vol.implied codes plus 'below_price_floor'); row j = law j",
    "atm_k": "dimensionless: the grid k nearest 0 (where atm_iv is read)",
    "atm_iv": f"{_SIGMA_UNIT}: IV at atm_k per law",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class LawSmileData:
    """D3: Black-Scholes implied-vol smile of each law's OTM prices at the common σ.

    Arrays: ``strikes``, ``k`` (n,); ``iv``, ``iv_diff``, ``codes`` (L, n) (NaN IV with code
    ``below_price_floor`` where the OTM price is ≤ 1e-14·F); ``atm_iv`` (L,) at the grid point
    ``atm_k`` nearest k = 0. Scalars S, T, r, q, sigma (the flat BS smile), forward, s, atm_k.
    Mixed ``measures``. Read-only.
    """

    strikes: np.ndarray
    k: np.ndarray
    iv: np.ndarray
    iv_diff: np.ndarray
    codes: np.ndarray
    atm_iv: np.ndarray
    atm_k: float
    law_names: tuple[str, ...]
    legend_labels: tuple[str, ...]
    S: float
    T: float
    r: float
    q: float
    sigma: float
    forward: float
    s: float
    caption: str
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str] = field(default_factory=lambda: _D3_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal_rows(self, ("strikes", "k", "iv", "iv_diff", "atm_iv"),
                   ("atm_k", "S", "T", "r", "q", "sigma", "forward", "s"), str_arrays=("codes",))
        L, n = len(self.law_names), self.strikes.size
        if any(getattr(self, f).shape != (L, n) for f in ("iv", "iv_diff", "codes")) \
                or self.k.shape != (n,) or self.atm_iv.shape != (L,):
            raise ValueError(f"LawSmileData: rows (L, n), k (n,) and atm_iv (L,) needed for "
                             f"L = {L}, n = {n}")


def _k_text(k: float) -> str:
    """Caption text for a log-moneyness: rounding residue |k| < 1e-12 (F e^0 / F) prints as 0."""
    return "0" if abs(k) < 1e-12 else f"{k:.3g}"


def law_smile_data(laws=None, *, S=100.0, K=None, T=0.5, r=0.03, sigma=0.2,
                   q=0.01) -> LawSmileData:
    """D3 plot data: the implied-vol smile of each law at the common σ.

    ``K=None`` uses 81 strikes K = F e^k, k = j/100 for j = −40..40 (so k = ±0.3, ±0.2, ±0.1, 0
    are grid points); otherwise a strictly increasing array of strikes > 0. Values are the
    ``compare_laws(...).iv`` rows (the runner; ``dlab.vol.implied_vol`` on the OTM option, prices
    ≤ 1e-14·F masked). Raises ValueError naming the argument.
    """
    S, T, r, sigma, q = _market(S, T, r, sigma, q)
    F = _forward(S, T, r, q)
    if K is None:
        K = F * np.exp(np.arange(-40, 41) / 100.0)
        grid_note = "default: 81 strikes K = F e^k, k = j/100, j = −40..40"
    else:
        K, grid_note = _grid(K, "K"), "caller"
    laws = _laws(laws, T)
    c = _compare(laws, S, K, T, r, sigma, q)
    L = len(laws)
    iv = np.asarray(c.iv, dtype=np.float64)[:L]
    d3 = np.asarray(c.iv_diff_vs_bs, dtype=np.float64)[:L]
    codes = np.asarray(c.codes)[:L]
    k = np.asarray(c.k, dtype=np.float64)
    j0 = int(np.argmin(np.abs(k)))
    names = c.law_names[:L]
    labels = _row_labels(laws)
    lo = [float(np.min(row[np.isfinite(row)])) if np.isfinite(row).any() else math.nan
          for row in iv]
    n_floor = {nm: int(np.count_nonzero(row == "below_price_floor")) for nm, row in zip(names, codes)}
    caption = (
        f"D3 (Track D, effect 2): Black-Scholes implied vol of each law's OTM price (call for "
        f"K ≥ F, put below) vs k = ln(K/F) ∈ [{k[0]:.3g}, {k[-1]:.3g}] ({K.size} strikes); IV at "
        f"k = {_k_text(float(k[j0]))}: "
        f"{'; '.join(f'{nm} {v:.6f}' for nm, v in zip(names, iv[:, j0]))}; "
        f"lowest IV per law {'; '.join(f'{nm} {v:.6f}' for nm, v in zip(names, lo))}; the "
        f"Black-Scholes smile is flat at σ (ERRATA GV-29: ATM IV below σ, wings above for the "
        f"fat-tailed symmetric laws); OTM prices ≤ 1e-14·F are masked "
        f"({sum(n_floor.values())} cells); {_sigma_text(sigma, T, laws)}; "
        f"{_market_text(S, T, r, q, F)}")
    diagnostics = {
        "runner": "dlab.distributions.compare_laws (iv, codes, iv_diff_vs_bs)",
        "runner_caption": c.diagnostics["caption"],
        "law_params": {nm: dict(law.params) for nm, law in zip(names, laws)},
        "sigma_by_law": {nm: sigma for nm in names},
        "code_counts": {nm: c.diagnostics["code_counts"][nm] for nm in names},
        "n_below_price_floor": n_floor,
        "strike_grid": grid_note,
        "iv_method": "dlab.vol.implied_vol(return_info=True) on the OTM option (DL8)",
        "variance_matched": True,
        "tag": "M (smiles; compare_laws)",
    }
    return LawSmileData(
        strikes=K, k=k, iv=iv, iv_diff=d3, codes=codes, atm_iv=iv[:, j0], atm_k=float(k[j0]),
        law_names=names, legend_labels=tuple(_legend(law, lab) for law, lab in zip(laws, labels)),
        S=S, T=T, r=r, q=q, sigma=sigma, forward=F, s=float(c.diagnostics["s"]), caption=caption,
        measures={"iv": labels, "codes": labels, "atm_iv": labels,
                  "iv_diff": _diff_labels(labels)},
        diagnostics=diagnostics)


# --------------------------------------------------------------------------------------------- #
# D4: Greek profiles
# --------------------------------------------------------------------------------------------- #
def _greek_unit(name: str) -> str:
    base = GREEK_UNITS[name]
    if name in ("vega", "vanna", "volga"):
        base += "; the volatility is the law σ at fixed law shape (vega_kind 'sigma')"
    return f"{base}; row j = law j (raw calculus, no display scaling)"


_D4_UNITS: Mapping[str, str] = MappingProxyType({
    **{k: v for k, v in _MARKET_UNITS.items() if k not in ("S", "forward")},
    "S": "currency (spot grid, the profile's x axis)",
    "K": "currency: the strike of the profiled option",
    **{g: _greek_unit(g) for g in GREEK_PROFILE_NAMES},
})


@dataclass(frozen=True, kw_only=True, eq=False)
class LawGreekProfileData:
    """D4: Greek profiles vs spot per law (Δ, Γ, scale-vega analytic; vanna, volga, charm by FD).

    Arrays: ``S`` (n,); ``delta``, ``gamma``, ``vega``, ``vanna``, ``volga``, ``charm`` (L, n),
    row j = law j. Scalars K, T, r, q, sigma, s = σ√T; ``right``. ``greek_names`` lists the panel
    order. Mixed ``measures`` (row labels). Read-only.
    """

    S: np.ndarray
    delta: np.ndarray
    gamma: np.ndarray
    vega: np.ndarray
    vanna: np.ndarray
    volga: np.ndarray
    charm: np.ndarray
    K: float
    right: str
    greek_names: tuple[str, ...]
    law_names: tuple[str, ...]
    legend_labels: tuple[str, ...]
    T: float
    r: float
    q: float
    sigma: float
    s: float
    caption: str
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str] = field(default_factory=lambda: _D4_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        object.__setattr__(self, "greek_names", tuple(str(g) for g in self.greek_names))
        _seal_rows(self, ("S", *GREEK_PROFILE_NAMES), ("K", "T", "r", "q", "sigma", "s"))
        if self.right not in ("call", "put"):
            raise ValueError(f"LawGreekProfileData.right must be 'call' or 'put', got {self.right!r}")
        L, n = len(self.law_names), self.S.size
        if self.S.ndim != 1 or any(getattr(self, g).shape != (L, n) for g in GREEK_PROFILE_NAMES):
            raise ValueError(f"LawGreekProfileData: S (n,) and Greek rows (L, n) needed for L = {L}")


def law_greek_profile_data(laws=None, *, S=None, K=100.0, T=0.5, r=0.03, sigma=0.2, q=0.01,
                           right="call") -> LawGreekProfileData:
    """D4 plot data: Δ, Γ, scale-vega, vanna, volga and charm vs spot per law at the common σ.

    ``S=None`` uses 101 spots K·j/100, j = 60..160; otherwise a strictly increasing array of spots
    > 0. ``K`` > 0, ``right`` "call" or "put". Δ, Γ and vega come from
    ``law_price(S, K, ..., law=law, greeks=True)``; vanna, volga and charm from
    ``numerical_greeks(law_price, ..., names=("vanna", "volga", "charm"),
    model_kwargs={"law": law})`` (central differences of the deterministic-node price at fixed law
    shape; the default steps). Raises ValueError naming the argument.
    """
    K = _scalar(K, "K", positive=True)
    T, sigma = _scalar(T, "T", positive=True), _scalar(sigma, "sigma", positive=True)
    r, q = _scalar(r, "r"), _scalar(q, "q")
    if S is None:
        grid = np.arange(60, 161) * (K / 100.0)
        grid_note = "default: 101 spots S = K·j/100, j = 60..160"
    else:
        grid, grid_note = _grid(S, "S"), "caller"
    if not (isinstance(right, str) and right in ("call", "put")):
        raise ValueError(f"right must be 'call' or 'put', got {right!r}")
    laws = _laws(laws, T)
    from ..distributions.pricing import law_price
    from ..distributions.smile import _row_names
    from ..greeks.numerical import numerical_greeks

    names = _row_names(laws)
    labels = _row_labels(laws)
    rows: dict[str, list[np.ndarray]] = {g: [] for g in GREEK_PROFILE_NAMES}
    fd_diag: dict[str, Any] = {}
    warn: list[str] = []
    for law, nm in zip(laws, names):
        res = law_price(grid, K, T, r, sigma, q, right, law=law, greeks=True)
        for g in _ANALYTIC:
            rows[g].append(np.asarray(getattr(res.greeks, g), dtype=np.float64).reshape(grid.shape))
        num = numerical_greeks(law_price, grid, K, T, r, sigma, q, right, names=_NUMERICAL,
                               model_kwargs={"law": law})
        for g in _NUMERICAL:
            rows[g].append(np.asarray(getattr(num, g), dtype=np.float64).reshape(grid.shape))
        nd = num.extras["diagnostics"]
        fd_diag[nm] = {"measure": nd.get("measure"), "model_id": nd.get("model_id"),
                       "vega_kind": nd.get("vega_kind"), "warnings": tuple(nd.get("warnings", ())),
                       "n_pricer_calls": nd.get("n_pricer_calls")}
        warn.extend(f"{nm}: {t}" for t in res.diagnostics.get("warnings", ()))
        warn.extend(f"{nm} (finite differences): {t}" for t in nd.get("warnings", ()))
        if res.measure != f"Q-model:law:{law.name}" or nd.get("measure") != res.measure:
            raise ValueError(f"law {nm}: the pricer labels disagree ({res.measure!r}, "
                             f"{nd.get('measure')!r})")
    greeks = {g: np.vstack(v) for g, v in rows.items()}
    caption = (
        f"D4 (Track D, effect 3): Greek profiles of a European {right} K {K:g}, T {T:g} y vs spot "
        f"S ∈ [{grid[0]:g}, {grid[-1]:g}] ({grid.size} points) per law: Δ, Γ and the scale-vega "
        f"∂V/∂σ at fixed law shape analytic (law_price greeks=True; vega per 1.00 of σ); vanna, "
        f"volga and charm (∂Δ/∂t per calendar year) by central finite differences of the "
        f"deterministic-node law price (dlab.greeks.numerical.numerical_greeks), all at fixed law "
        f"shape (for the mixture not Merton's Greeks, DL7); raw Greeks (display scaling only in "
        f"dlab.greeks.units); Γ at S = K: "
        f"{'; '.join(f'{nm} {_at(grid, row, K):.6g}' for nm, row in zip(names, greeks['gamma']))}; "
        f"{_sigma_text(sigma, T, laws)}; r {r:g}, q {q:g}")
    diagnostics = {
        "greek_method": {**{g: "analytic: law_price(greeks=True) (claim M6)" for g in _ANALYTIC},
                         **{g: "numerical_greeks(law_price, model_kwargs={'law': law}) central "
                               "differences, default steps" for g in _NUMERICAL}},
        "vega_kind": "sigma",
        "vega_definition": "law_sigma: d/dsigma of the variance-matched return sd at fixed law shape",
        "vol_basis": {nm: f"model:law:{law.name}:sigma" for nm, law in zip(names, laws)},
        "shape_fixed_greeks": True,
        "finite_differences": fd_diag,
        "law_params": {nm: dict(law.params) for nm, law in zip(names, laws)},
        "sigma_by_law": {nm: sigma for nm in names},
        "spot_grid": grid_note,
        "warnings": tuple(warn),
        "tag": "M (law pricer) / H (shape-fixed FD Greeks)",
    }
    return LawGreekProfileData(
        S=grid, **greeks, K=K, right=right, greek_names=GREEK_PROFILE_NAMES, law_names=names,
        legend_labels=tuple(_legend(law, lab) for law, lab in zip(laws, labels)), T=T, r=r, q=q,
        sigma=sigma, s=sigma * math.sqrt(T), caption=caption,
        measures={g: labels for g in GREEK_PROFILE_NAMES}, diagnostics=diagnostics)


def _at(grid: np.ndarray, row: np.ndarray, x: float) -> float:
    """The row value at the grid point nearest ``x`` (NaN when no point is within 1e-9 of it)."""
    i = int(np.argmin(np.abs(grid - x)))
    return float(row[i]) if abs(grid[i] - x) <= 1e-9 * max(1.0, abs(x)) else math.nan


# --------------------------------------------------------------------------------------------- #
# plots (matplotlib through require_extra inside each function; never at import time)
# --------------------------------------------------------------------------------------------- #
def _row_colors(names: Sequence[str], PALETTE: Sequence[str], INK: Mapping[str, str]) -> list[str]:
    """Normal law (the Black-Scholes reference) in secondary ink; the other laws take the
    categorical slots in fixed order (never cycled)."""
    others = [nm for nm in names if nm != _NORMAL]
    if len(others) > len(PALETTE):
        raise ValueError(f"at most {len(PALETTE)} non-normal laws can be coloured (hues are never "
                         f"cycled); got {len(others)}")
    slot = iter(PALETTE)
    return [INK["secondary"] if nm == _NORMAL else next(slot) for nm in names]


def _law_lines(ax: Any, x: np.ndarray, rows: np.ndarray, d: Any, colors: Sequence[str],
               kind: str, *, mask_nonpositive: bool = False) -> None:
    for j, (row, color) in enumerate(zip(rows, colors)):
        y = np.where(row > 0.0, row, np.nan) if mask_nonpositive else row
        normal = d.law_names[j] == _NORMAL
        ax.plot(x, y, color=color, lw=1.4 if normal else 2.0, ls=(0, (5, 3)) if normal else "-",
                zorder=2 if normal else 3, gid=f"line:{kind}:{j}", label=d.legend_labels[j])


def plot_law_densities(d, *, log_y=False, ax=None):
    """Draw D1: the density of X per law (Normal = Black-Scholes, dashed secondary ink; the other
    laws in the categorical slots), linear or with ``log_y=True`` a log y axis (non-positive
    values are not drawn). With ``ax=None`` a captioned figure is created. Returns the Figure."""
    _require_data(d, LawDensityData, "law_density_data")
    if not isinstance(log_y, (bool, np.bool_)):
        raise ValueError(f"log_y must be True or False, got {log_y!r}")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    colors = _row_colors(d.law_names, PALETTE, INK)
    with plt.rc_context(dict(RC)):
        fig, ax = _single_axes(plt, figure, ax, 7.2, 4.6, d.caption)
        _law_lines(ax, d.x, d.density, d, colors, "density", mask_nonpositive=bool(log_y))
        ax.axvline(0.0, color=INK["grid"], lw=1.0, zorder=0)
        ax.set_xlim(float(d.x[0]), float(d.x[-1]))
        if log_y:
            ax.set_yscale("log")
        else:
            ax.set_ylim(0.0, 1.08 * float(np.max(d.density)))
        ax.set_xlabel("x = ln(S_T / F)")
        ax.set_ylabel("density f_X(x)" + (" (log scale)" if log_y else ""))
        ax.set_title("D1 · variance-matched densities of X" + (" (log y)" if log_y else ""),
                     loc="left")
        ax.legend(loc="lower center" if log_y else "upper right")
    return fig


def plot_law_price_diff(d):
    """Draw D2: OTM_law − OTM_BS per law (upper panel; zero line) and the ratio OTM_law/OTM_BS on
    a log scale (lower panel; line at 1), against the strike, with the forward marked. Returns the
    captioned Figure."""
    _require_data(d, LawPriceDiffData, "law_price_diff_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    colors = _row_colors(d.law_names, PALETTE, INK)
    with plt.rc_context(dict(RC)):
        fig, main = figure(plt, 7.2, 6.4, d.caption)
        top, bottom = main.subplots(2, 1, sharex=True)
        top.axhline(0.0, color=INK["baseline"], lw=1.0, zorder=1)
        bottom.axhline(1.0, color=INK["baseline"], lw=1.0, zorder=1)
        for ax in (top, bottom):
            ax.axvline(d.forward, color=INK["grid"], lw=1.0, zorder=0)
        _law_lines(top, d.strikes, d.price_diff, d, colors, "diff")
        _law_lines(bottom, d.strikes, d.price_ratio, d, colors, "ratio", mask_nonpositive=True)
        bottom.set_yscale("log")
        top.annotate(f"F = {d.forward:.4g}", xy=(d.forward, 1.0), xycoords=("data", "axes fraction"),
                     xytext=(3, -4), textcoords="offset points", va="top", fontsize=7.5,
                     color=INK["muted"], gid="label:forward")
        top.set_ylabel("OTM price: law − Black-Scholes")
        bottom.set_ylabel("OTM price: law / BS (log scale)")
        bottom.set_xlabel("strike K")
        bottom.set_xlim(float(d.strikes[0]), float(d.strikes[-1]))
        top.set_title("D2 · price difference vs Black-Scholes at the same σ", loc="left")
        # below the panels (as D4): inside the upper panel it covered the ATM trough (R2-DIST-6)
        handles, labels = top.get_legend_handles_labels()
        main.legend(handles, labels, loc="outside lower center", ncols=2, fontsize=7.5)
    return fig


def plot_law_smiles(d, *, ax=None):
    """Draw D3: the implied-vol smile per law against k = ln(K/F) (the Normal law is flat at σ,
    the Black-Scholes smile); masked cells (below the price floor) leave gaps. With ``ax=None`` a
    captioned figure is created. Returns the Figure."""
    _require_data(d, LawSmileData, "law_smile_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    colors = _row_colors(d.law_names, PALETTE, INK)
    with plt.rc_context(dict(RC)):
        fig, ax = _single_axes(plt, figure, ax, 7.2, 4.6, d.caption)
        ax.axvline(0.0, color=INK["grid"], lw=1.0, zorder=0)
        _law_lines(ax, d.k, d.iv, d, colors, "iv")
        ax.set_xlim(float(d.k[0]), float(d.k[-1]))
        ax.set_xlabel("log-moneyness k = ln(K / F)")
        ax.set_ylabel("Black-Scholes implied vol (decimal)")
        ax.set_title(f"D3 · implied-vol smiles (Black-Scholes flat at σ = {d.sigma:g})", loc="left")
        ax.legend(loc="upper center")
    return fig


_GREEK_AXIS = MappingProxyType({
    "delta": "Δ  (per unit of spot)",
    "gamma": "Γ  (per unit of spot²)",
    "vega": "scale-vega ∂V/∂σ  (per 1.00 σ)",
    "vanna": "vanna ∂²V/∂S∂σ",
    "volga": "volga ∂²V/∂σ²",
    "charm": "charm ∂Δ/∂t  (per year)",
})


def plot_law_greek_profiles(d):
    """Draw D4: six panels (Δ, Γ, scale-vega, vanna, volga, charm) vs spot per law, the strike
    marked; one legend below the panels. Returns the captioned Figure."""
    _require_data(d, LawGreekProfileData, "law_greek_profile_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    colors = _row_colors(d.law_names, PALETTE, INK)
    with plt.rc_context(dict(RC)):
        fig, main = figure(plt, 10.0, 6.2, d.caption)
        axes = main.subplots(2, 3, sharex=True)
        for ax, g in zip(axes.flat, d.greek_names):
            ax.axhline(0.0, color=INK["baseline"], lw=0.8, zorder=1)
            ax.axvline(d.K, color=INK["grid"], lw=1.0, zorder=0)
            _law_lines(ax, d.S, getattr(d, g), d, colors, g)
            ax.set_title(_GREEK_AXIS[g], loc="left", fontsize=9.0)
            ax.set_xlim(float(d.S[0]), float(d.S[-1]))
        for ax in axes[1]:
            ax.set_xlabel("spot S")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        main.legend(handles, labels, loc="outside lower center", ncols=2, fontsize=7.5)
        main.suptitle(f"D4 · Greek profiles per law ({d.right}, K {d.K:g}, T {d.T:g} y)",
                      x=0.01, ha="left", fontsize=11.0, color=INK["primary"])
    return fig
