"""Heston (1993) replication figures (Phase 8): caption anchors and Figs 1-4 as plot data plus plots.

Purpose
    Representative outputs of the Heston (1993) replication (contract §5.1; catalog HP.C03, HP.C17): the Table 1
    caption anchors (sd of the log return, the matched Black-Scholes ATM value, the Heston ATM value and the
    7.10%-as-annual-vol negative control), Fig 1 (log-return densities for rho -0.5 / 0 / +0.5), Fig 2 (Heston
    minus matched Black-Scholes call value against the spot for rho -0.5 / +0.5), Fig 3 (densities for vol-of-vol
    xi 0 / 0.2 / 0.4) and Fig 4 (the value difference for xi 0.1 / 0.2 at rho 0). Every plotted number comes from
    the library function it illustrates (``heston.log_return_cumulants``, ``heston.log_return_density``,
    ``heston.price_grid``, ``black_scholes.price``, ``vol.implied_vol``); nothing is typed in by hand.
    ``notebooks/heston1993.py`` builds the four figures.

API (contract §5.1; prefix ``h93_``; frozen, eq=False data objects)
    H93_CASES                         case name -> overrides of ``HESTON93_TABLE1`` ("rho-0.5", "rho0", "rho+0.5",
                                      "xi0", "xi0.2", "xi0.4"); H93_CASE_LABELS case -> legend text
    h93_anchor_data() -> H93AnchorData                       caption anchors (HP-05, HP-06) [R-exact]
    h93_fig1_data(*, z=None) -> H93Fig1Data                  Fig 1 densities, raw and standardized; tails [R-approx]
    h93_fig2_data(*, S_grid=None) -> H93DiffCurveData        Fig 2 Heston - matched BS, rho -0.5 / +0.5 [R-approx]
    h93_fig3_data(*, z=None) -> H93Fig3Data                  Fig 3 densities for xi 0 / 0.2 / 0.4; IV symmetry
    h93_fig4_data(*, S_grid=None) -> H93DiffCurveData        Fig 4 Heston - matched BS, xi 0.1 / 0.2 [R-approx]
    plot_h93_fig1(d), plot_h93_fig2(d), plot_h93_fig3(d), plot_h93_fig4(d): matplotlib through ``require_extra``
    inside each call; save with ``dlab.viz.attribution.save_figure``.

Equations
    x = ln(S_T/S_0); kappa_n its cumulants; sd = sqrt(kappa_2) over the life (not annualized); z = (x - kappa_1)/sd;
    the standardized density is sd p(kappa_1 + sd z) (unit variance; HP-07: the figure axis is z in [-4.5, 4.5],
    stated on the plot). Matched annual Black-Scholes vol sigma_m = sd / sqrt(T) (HP-05); the Fig 2 / Fig 4
    curves are C_Heston(S) - C_BS(S; sigma_m) on S in [70, 140] step 0.5, K 100 (one ``price_grid`` call per
    curve). Tails: P(z < -2.5), P(z > 2.5) by 16-point Gauss-Legendre panels of the density on z in [2.5, 30].
    IV symmetry (rho = 0; HP-03, HP-25): Black-Scholes implied vols at K = F e^{+k} and F e^{-k} coincide; the
    density itself is not symmetric (kappa_1 < 0, small negative skew) and is never asserted to be.

Units
    Prices per share; S, K per share; x a decimal log return over the life; densities per unit of x (raw) or per
    unit of z (standardized, dimensionless); sd and sd_percent over the life; matched vols decimal per sqrt(year);
    tail masses probabilities. Every data object has a ``units`` entry for every numeric field.

Measures
    Every data object is "Q-model:heston" (the Black-Scholes comparison values are Q prices at a matched vol,
    plotted for the Heston replication; H93-2).

Assumptions
    Table 1 of the paper (kappa 2, theta 0.01, xi 0.1, rho 0, v0 0.01, T 0.5, r = q = 0, K 100) with S = 100
    assumed (not printed; implied by the anchors and the Fig 2 / 4 spot axis). The Fig 4 print "12.82" is read as
    the matched-BS ATM value 2.82 (HP-06; unverifiable until a clean copy of the paper).

Import rules
    Module level: standard library, numpy and private helpers of ``dlab.viz.bs1973``; ``dlab.models`` and
    ``dlab.vol`` load inside the builders; matplotlib only inside the plot functions.

Sources: Phase 8 interface contract §0.3 H93-2 ... H93-5, FG1, FG2, §5.1, §5.2 H93-G7 ... H93-G11;
    SPEC_heston_pq_box_rates §4.0-§4.4, §8 Phase 4, §9 Group 3; catalog HP.C03, HP.C17; Heston (1993) Table 1,
    Figs 1-4; ERRATA HP-03, HP-05, HP-06, HP-07, HP-08, HP-24, HP-25, HP-34. Tag [R-approx] (figures, qualitative
    per HP-08) / [R-exact] (anchors).

Limitations
    * Figures 1-4 are reproduced qualitatively (HP-08): extremes, sign changes and ATM gaps are computed, not
      read off the paper's plots; the paper copy in hand is not clean (Fig 4 "12.82").
    * Static figures (no hover layer); every plotted number is in the data object.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

from .bs1973 import EMPTY, _hues, _plot_kit, _require_data, _seal, _vector

__all__ = [
    "H93_CASES", "H93_CASE_LABELS",
    "H93AnchorData", "h93_anchor_data",
    "H93Fig1Data", "h93_fig1_data", "plot_h93_fig1",
    "H93DiffCurveData", "h93_fig2_data", "plot_h93_fig2", "h93_fig4_data", "plot_h93_fig4",
    "H93Fig3Data", "h93_fig3_data", "plot_h93_fig3",
]

_MEASURE = "Q-model:heston"
#: case name -> overrides of HESTON93_TABLE1 (the paper's figure cases)
H93_CASES: Mapping[str, Mapping[str, float]] = MappingProxyType({
    "rho-0.5": MappingProxyType({"rho": -0.5}),
    "rho0": MappingProxyType({}),
    "rho+0.5": MappingProxyType({"rho": 0.5}),
    "xi0": MappingProxyType({"xi": 0.0}),
    "xi0.2": MappingProxyType({"xi": 0.2}),
    "xi0.4": MappingProxyType({"xi": 0.4}),
})
H93_CASE_LABELS: Mapping[str, str] = MappingProxyType({
    "rho-0.5": "ρ = −0.5", "rho0": "ρ = 0 (ξ = 0.1)", "rho+0.5": "ρ = +0.5",
    "xi0": "ξ = 0 (lognormal)", "xi0.2": "ξ = 0.2", "xi0.4": "ξ = 0.4",
})
_ANCHOR_CASES = ("rho-0.5", "rho+0.5", "rho0", "xi0.2", "xi0.4")
_ANCHOR_FIGURE = ("Fig 2", "Fig 2", "Fig 4", "Fig 4", "Fig 3")
_FIG1_CASES = ("rho-0.5", "rho0", "rho+0.5")
_FIG3_CASES = ("xi0", "xi0.2", "xi0.4")
_Z_DEFAULT_N = 181
_Z_HALF_WIDTH = 4.5
_TAIL_C = 2.5
_TAIL_Z_MAX = 30.0
_TAIL_PANELS = 40
_NEG_CONTROL_VOL = 0.0710          # the Fig 2 caption "7.10%" misread as an annual vol (HP-05)
_IV_K = (0.05, 0.1, 0.2)
_S_LO, _S_HI, _S_STEP = 70.0, 140.0, 0.5

_CUR = "currency per share"
_SETUP = ("Heston (1993) Table 1: κ 2, θ 0.01, ξ 0.1, ρ 0, v0 0.01, T 0.5 years, r = q = 0, K 100; "
          "S = 100 assumed (not printed in the paper)")


def _table1(case: str):
    from ..models import heston

    return heston.HESTON93_TABLE1.replace(**dict(H93_CASES[case]))


def _market() -> Mapping[str, float]:
    from ..models import heston

    return heston.HESTON93_MARKET


def _cum(case: str):
    from ..models import heston

    return heston.log_return_cumulants(_market()["T"], params=_table1(case))


def _bs_call(S, K, T, r, q, sigma):
    from ..models import black_scholes

    return np.asarray(black_scholes.price(S, K, T, r, sigma, q, "call").price, dtype=float)


def _z_grid(z) -> np.ndarray:
    if z is None:
        return np.linspace(-_Z_HALF_WIDTH, _Z_HALF_WIDTH, _Z_DEFAULT_N)
    return _vector(z, "z")


def _s_grid(S_grid) -> np.ndarray:
    if S_grid is None:
        n = int(round((_S_HI - _S_LO) / _S_STEP))
        return _S_LO + _S_STEP * np.arange(n + 1)
    S = _vector(S_grid, "S_grid")
    if not np.all(S > 0.0):
        raise ValueError(f"S_grid must hold positive spots, got {S.tolist()}")
    if S.size > 1 and not np.all(np.diff(S) > 0.0):
        raise ValueError(f"S_grid must be strictly increasing (sign-change intervals and the right wing are read "
                         f"along it), got {S.tolist()}")
    return S


# ------------------------------------------------------------------------------------------------ anchors
_ANCHOR_UNITS = MappingProxyType({
    "sd": "decimal log return, sd(ln S_T/S_0) over the 6-month life (not annualized)",
    "sd_percent": "percent of the log return over the life (the caption's '7.10%')",
    "matched_vol": "Black-Scholes vol matched to sd, decimal per sqrt(year) (= sd / sqrt(T))",
    "bs_matched_atm": _CUR + " (Black-Scholes ATM call at matched_vol)",
    "heston_atm": _CUR + " (Heston ATM call, price_grid)",
    "negative_control_vol": "decimal per sqrt(year) (the caption sd misread as an annual vol)",
    "negative_control": _CUR + " (Black-Scholes ATM call at negative_control_vol)",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class H93AnchorData:
    """Caption anchors of Heston (1993) Figs 2-4 (contract H93-3; ERRATA HP-05, HP-06).

    ``cases`` (5: rho -0.5, rho +0.5, rho 0 / xi 0.1, xi 0.2, xi 0.4) and ``figures`` (the figure each belongs to);
    ``sd``, ``sd_percent``, ``matched_vol``, ``bs_matched_atm``, ``heston_atm`` (5,); ``percent_strings`` and
    ``dollar_strings`` (the caption prints, 2 decimals); ``negative_control_vol`` 0.0710 and ``negative_control``
    (Black-Scholes ATM at that vol read as annual: about $2.00, not $2.83). Measure "Q-model:heston". Read-only.
    """

    cases: tuple[str, ...]
    figures: tuple[str, ...]
    sd: np.ndarray
    sd_percent: np.ndarray
    matched_vol: np.ndarray
    bs_matched_atm: np.ndarray
    heston_atm: np.ndarray
    percent_strings: tuple[str, ...]
    dollar_strings: tuple[str, ...]
    negative_control_vol: float
    negative_control: float
    caption: str
    measure: str = _MEASURE
    units: Mapping[str, str] = field(default_factory=lambda: _ANCHOR_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("sd", "sd_percent", "matched_vol", "bs_matched_atm", "heston_atm"),
              ("negative_control_vol", "negative_control"))


def h93_anchor_data() -> H93AnchorData:
    """Caption anchors (contract H93-3, H93-G7): for each case sd = sqrt(kappa_2) of x = ln(S_T/S_0) over the
    life (``log_return_cumulants``), matched vol sd/sqrt(T), the Black-Scholes ATM call at that vol, the Heston ATM
    call (``price_grid``), and the negative control (7.10% fed to Black-Scholes as an annual vol). Deterministic;
    no seed. Outside R1 (result object)."""
    from ..models import heston

    m = _market()
    sd, mv, bs, hes = [], [], [], []
    for case in _ANCHOR_CASES:
        s = math.sqrt(_cum(case).variance)
        sig = s / math.sqrt(m["T"])
        sd.append(s)
        mv.append(sig)
        bs.append(float(_bs_call(m["S"], m["K"], m["T"], m["r"], m["q"], sig)))
        hes.append(float(heston.price_grid(m["S"], m["K"], m["T"], m["r"], m["q"], params=_table1(case)).price))
    sd_a = np.array(sd)
    neg = float(_bs_call(m["S"], m["K"], m["T"], m["r"], m["q"], _NEG_CONTROL_VOL))
    pct = tuple(f"{100.0 * s:.2f}" for s in sd)
    usd = tuple(f"{b:.2f}" for b in bs)
    rows = "; ".join(f"{H93_CASE_LABELS[c]}: sd {p}%, matched BS ATM ${u}, Heston ATM ${h:.2f}"
                     for c, p, u, h in zip(_ANCHOR_CASES, pct, usd, hes))
    caption = (f"Heston (1993) caption anchors. {rows}. The caption percentages are sd(ln S_T/S_0) over the "
               f"6-month life, not annual vols (matched annual vol = sd/√T ≈ {mv[0]:.4f}); the dollar values are "
               f"Black-Scholes ATM prices at the matched vol, not Heston prices (ERRATA HP-05). Negative control: "
               f"{100 * _NEG_CONTROL_VOL:.2f}% read as an annual vol gives ${neg:.2f}. The Fig 4 print '12.82' is "
               f"read as 2.82 (HP-06; unverifiable until a clean copy). {_SETUP}. Measure Q-model:heston.")
    return H93AnchorData(cases=_ANCHOR_CASES, figures=_ANCHOR_FIGURE, sd=sd_a, sd_percent=100.0 * sd_a,
                         matched_vol=np.array(mv), bs_matched_atm=np.array(bs), heston_atm=np.array(hes),
                         percent_strings=pct, dollar_strings=usd, negative_control_vol=_NEG_CONTROL_VOL,
                         negative_control=neg, caption=caption)


# ------------------------------------------------------------------------------------------------ densities
_DENS_UNITS = {
    "z": "standardized log return (x - kappa_1)/sd, dimensionless",
    "x": "decimal log return ln(S_T/S_0) over the life (raw axis)",
    "pdf": "probability density per unit of x",
    "standardized": "probability density per unit of z (sd * pdf; unit variance)",
    "normal": "standard normal density per unit of z (reference)",
    "mean": "decimal log return over the life (kappa_1)",
    "sd": "decimal log return over the life (sqrt(kappa_2); not annualized)",
    "skewness": "dimensionless",
    "excess_kurtosis": "dimensionless",
}


def _density_rows(cases, z):
    """(mean, sd, skew, exkurt, x, pdf) per case on the standardized grid z (one density call per case)."""
    from ..models import heston

    T = _market()["T"]
    out = {k: [] for k in ("mean", "sd", "skew", "exk", "x", "pdf", "code")}
    for case in cases:
        c = _cum(case)
        sd = math.sqrt(c.variance)
        x = c.mean + sd * z
        d = heston.log_return_density(x, T, params=_table1(case))
        out["mean"].append(c.mean)
        out["sd"].append(sd)
        out["skew"].append(c.skewness)
        out["exk"].append(c.excess_kurtosis)
        out["x"].append(x)
        out["pdf"].append(np.asarray(d.pdf, dtype=float))
        out["code"].append(tuple(sorted(set(np.asarray(d.diagnostics["code"]).ravel().tolist()))))
    return out


@dataclass(frozen=True, kw_only=True, eq=False)
class H93Fig1Data:
    """Fig 1 of Heston (1993): log-return densities for rho -0.5 / 0 / +0.5 (xi 0.1), raw and standardized.

    ``cases`` (3); ``z`` (n,) the plotted standardized axis (default [-4.5, 4.5], HP-07); ``x``, ``pdf``,
    ``standardized`` (3, n); ``normal`` (n,) the N(0, 1) reference; ``mean``, ``sd``, ``skewness``,
    ``excess_kurtosis`` (3,); ``tail_left``, ``tail_right`` (3,) = P(z < -tail_c), P(z > tail_c); ``tail_c``
    2.5. Measure "Q-model:heston". Read-only.
    """

    cases: tuple[str, ...]
    z: np.ndarray
    x: np.ndarray
    pdf: np.ndarray
    standardized: np.ndarray
    normal: np.ndarray
    mean: np.ndarray
    sd: np.ndarray
    skewness: np.ndarray
    excess_kurtosis: np.ndarray
    tail_left: np.ndarray
    tail_right: np.ndarray
    tail_c: float
    caption: str
    measure: str = _MEASURE
    units: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({
        **_DENS_UNITS, "tail_left": "probability P(z < -tail_c)", "tail_right": "probability P(z > tail_c)",
        "tail_c": "standard deviations"}))
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("z", "x", "pdf", "standardized", "normal", "mean", "sd", "skewness", "excess_kurtosis",
                     "tail_left", "tail_right"), ("tail_c",))


def _tails(case: str, mean: float, sd: float) -> tuple[float, float]:
    """(P(z < -c), P(z > c)) by 16-point Gauss-Legendre panels of the library density on z in [c, 30]."""
    from ..models import heston

    gx, gw = np.polynomial.legendre.leggauss(16)
    edges = np.linspace(_TAIL_C, _TAIL_Z_MAX, _TAIL_PANELS + 1)
    mid, half = 0.5 * (edges[1:] + edges[:-1]), 0.5 * (edges[1:] - edges[:-1])
    zz = (mid[:, None] + half[:, None] * gx[None, :]).ravel()
    ww = (half[:, None] * gw[None, :]).ravel()
    x = mean + sd * np.concatenate((-zz, zz))
    pdf = np.asarray(heston.log_return_density(x, _market()["T"], params=_table1(case)).pdf, dtype=float)
    std = sd * pdf
    return float(std[:zz.size] @ ww), float(std[zz.size:] @ ww)


def _normal(z: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def h93_fig1_data(*, z=None) -> H93Fig1Data:
    """Fig 1 data (contract §5.1; H93-4, H93-G8): for rho in {-0.5, 0, +0.5} (xi 0.1) the density of x =
    ln(S_T/S_0) on x = kappa_1 + sd z (``log_return_density``), its standardized form sd p, the cumulant moments,
    and the tail masses beyond +/-2.5 sd. ``z``: the standardized grid (1-D, finite; default 181 points on
    [-4.5, 4.5]). Deterministic; outside R1."""
    zg = _z_grid(z)
    rows = _density_rows(_FIG1_CASES, zg)
    tails = [_tails(c, m, s) for c, m, s in zip(_FIG1_CASES, rows["mean"], rows["sd"])]
    pdf = np.array(rows["pdf"])
    sd = np.array(rows["sd"])
    desc = "; ".join(f"{H93_CASE_LABELS[c]}: skew {sk:+.3f}, excess kurtosis {ek:.3f}, tails {lo:.4f} / {hi:.4f}"
                     for c, sk, ek, (lo, hi) in zip(_FIG1_CASES, rows["skew"], rows["exk"], tails))
    caption = (f"Heston (1993) Fig 1: density of the 6-month log return x = ln(S_T/S_0) for three correlations, "
               f"standardized: the plot shows sd·p against z = (x − κ1)/sd on [−4.5, 4.5] (ERRATA HP-07; the "
               f"raw x arrays are in the data), with N(0, 1) dashed. Negative ρ fattens the left tail, positive "
               f"ρ the right. {desc} (tail = P(z < −2.5) / P(z > 2.5)). {_SETUP}. Densities by Fourier "
               f"inversion of the Heston CF; measure Q-model:heston.")
    return H93Fig1Data(cases=_FIG1_CASES, z=zg, x=np.array(rows["x"]), pdf=pdf, standardized=sd[:, None] * pdf,
                       normal=_normal(zg), mean=np.array(rows["mean"]), sd=sd, skewness=np.array(rows["skew"]),
                       excess_kurtosis=np.array(rows["exk"]), tail_left=np.array([t[0] for t in tails]),
                       tail_right=np.array([t[1] for t in tails]), tail_c=_TAIL_C, caption=caption,
                       diagnostics={"density_codes": tuple(rows["code"])})


@dataclass(frozen=True, kw_only=True, eq=False)
class H93Fig3Data:
    """Fig 3 of Heston (1993): standardized log-return densities for xi 0 / 0.2 / 0.4 (rho 0) and the rho = 0
    implied-vol symmetry in k (HP-03, HP-25).

    ``cases`` (3); ``z`` (n,); ``x``, ``pdf``, ``standardized`` (3, n); ``normal`` (n,); ``mean``, ``sd``,
    ``skewness``, ``excess_kurtosis``, ``at_z0`` (3,) = sd p at z = 0 (the contract's "peak"; not the mode);
    ``iv_case`` "xi0.4"; ``iv_k`` (3,) log-moneyness k = ln(K/F); ``iv_plus``, ``iv_minus`` (3,) Black-Scholes
    implied vols at K = F e^{+k} and F e^{-k}. Measure "Q-model:heston". Read-only.
    """

    cases: tuple[str, ...]
    z: np.ndarray
    x: np.ndarray
    pdf: np.ndarray
    standardized: np.ndarray
    normal: np.ndarray
    mean: np.ndarray
    sd: np.ndarray
    skewness: np.ndarray
    excess_kurtosis: np.ndarray
    at_z0: np.ndarray
    iv_case: str
    iv_k: np.ndarray
    iv_plus: np.ndarray
    iv_minus: np.ndarray
    caption: str
    measure: str = _MEASURE
    units: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({
        **_DENS_UNITS, "at_z0": "probability density per unit of z at z = 0",
        "iv_k": "log-moneyness k = ln(K/F)", "iv_plus": "Black-Scholes implied vol, decimal per sqrt(year)",
        "iv_minus": "Black-Scholes implied vol, decimal per sqrt(year)"}))
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("z", "x", "pdf", "standardized", "normal", "mean", "sd", "skewness", "excess_kurtosis",
                     "at_z0", "iv_k", "iv_plus", "iv_minus"), ())


def _iv_symmetry(case: str):
    """Black-Scholes IVs of Heston prices at K = F e^{+k} and F e^{-k} (OTM side: calls above F, puts below)."""
    from ..models import heston
    from ..vol.implied import implied_vol

    m = _market()
    F = m["S"] * math.exp((m["r"] - m["q"]) * m["T"])
    k = np.array(_IV_K)
    up, dn = F * np.exp(k), F * np.exp(-k)
    p = _table1(case)
    calls = np.asarray(heston.price_grid(m["S"], up, m["T"], m["r"], m["q"], "call", params=p).price, dtype=float)
    puts = np.asarray(heston.price_grid(m["S"], dn, m["T"], m["r"], m["q"], "put", params=p).price, dtype=float)
    iv_up = np.array([float(implied_vol(c, m["S"], K, m["T"], m["r"], m["q"], "call")) for c, K in zip(calls, up)])
    iv_dn = np.array([float(implied_vol(c, m["S"], K, m["T"], m["r"], m["q"], "put")) for c, K in zip(puts, dn)])
    return k, iv_up, iv_dn


def h93_fig3_data(*, z=None) -> H93Fig3Data:
    """Fig 3 data (contract §5.1; H93-4, H93-G10): for xi in {0, 0.2, 0.4} (rho 0) the density and its
    standardized form on x = kappa_1 + sd z (xi = 0 is exactly N(kappa_1, kappa_2), HP-24), sd p at z = 0, and
    the rho = 0 implied-vol symmetry at xi 0.4 (k 0.05, 0.1, 0.2; HP-03, HP-25: assert IV symmetry in k, never
    density symmetry). ``z`` as ``h93_fig1_data``. Deterministic; outside R1."""
    zg = _z_grid(z)
    rows = _density_rows(_FIG3_CASES, zg)
    pdf = np.array(rows["pdf"])
    sd = np.array(rows["sd"])
    at0 = []
    for case, mean, s in zip(_FIG3_CASES, rows["mean"], rows["sd"]):
        from ..models import heston

        at0.append(s * float(heston.log_return_density(mean, _market()["T"], params=_table1(case)).pdf))
    k, iv_up, iv_dn = _iv_symmetry("xi0.4")
    desc = "; ".join(f"{H93_CASE_LABELS[c]}: sd·p(z = 0) {a:.4f}, excess kurtosis {ek:.3f}"
                     for c, a, ek in zip(_FIG3_CASES, at0, rows["exk"]))
    gap = float(np.max(np.abs(iv_up - iv_dn)))
    caption = (f"Heston (1993) Fig 3: standardized density sd·p of the 6-month log return against z = (x − κ1)/sd "
               f"for vol-of-vol ξ 0, 0.2, 0.4 at ρ = 0 (ξ = 0 is exactly normal, dashed reference). Higher ξ "
               f"sharpens the peak and fattens both tails. {desc}. The density is not exactly symmetric at ρ = 0 "
               f"(skew {rows['skew'][2]:+.3f} at ξ 0.4; ERRATA HP-03, HP-25); the exact property is implied-vol "
               f"symmetry in k = ln(K/F): max |iv(k) − iv(−k)| = {gap:.1e} at ξ 0.4, k 0.05 / 0.1 / 0.2. {_SETUP}. "
               f"Measure Q-model:heston.")
    return H93Fig3Data(cases=_FIG3_CASES, z=zg, x=np.array(rows["x"]), pdf=pdf, standardized=sd[:, None] * pdf,
                       normal=_normal(zg), mean=np.array(rows["mean"]), sd=sd, skewness=np.array(rows["skew"]),
                       excess_kurtosis=np.array(rows["exk"]), at_z0=np.array(at0), iv_case="xi0.4", iv_k=k,
                       iv_plus=iv_up, iv_minus=iv_dn, caption=caption,
                       diagnostics={"density_codes": tuple(rows["code"])})


# ------------------------------------------------------------------------------------------------ Figs 2 and 4
_DIFF_UNITS = MappingProxyType({
    "S": "spot, " + _CUR, "K": "strike, " + _CUR, "T": "years (ACT/365F)", "r": "continuous rate, decimal per year",
    "q": "continuous dividend yield, decimal per year", "heston": _CUR + " (Heston call, price_grid)",
    "bs": _CUR + " (Black-Scholes call at matched_vol)", "diff": _CUR + " (heston - bs)",
    "matched_vol": "decimal per sqrt(year) (sd / sqrt(T))", "sd_percent": "percent of the log return over the life",
    "min": _CUR, "max": _CUR, "atm": _CUR + " (diff at S = K)", "argmin_S": _CUR, "argmax_S": _CUR,
    "right_wing_max": _CUR + " (max diff over S >= K)", "right_wing_argmax_S": _CUR,
})


@dataclass(frozen=True, kw_only=True, eq=False)
class H93DiffCurveData:
    """Heston minus matched Black-Scholes call value against the spot (Figs 2 and 4 of Heston 1993; HP-08).

    ``figure`` ("Fig 2" or "Fig 4"); ``cases`` (m); ``S`` (n,); K, T, r, q; ``heston``, ``bs``, ``diff`` (m, n);
    ``matched_vol``, ``sd_percent`` (m,); features per case: ``min`` / ``argmin_S``, ``max`` / ``argmax_S``,
    ``atm`` (diff at S = K), ``right_wing_max`` / ``right_wing_argmax_S`` (over S >= K) (m,), ``sign_changes``
    (per case, the grid intervals (S_i, S_{i+1}] where diff changes sign). Measure "Q-model:heston". Read-only.
    """

    figure: str
    cases: tuple[str, ...]
    S: np.ndarray
    K: float
    T: float
    r: float
    q: float
    heston: np.ndarray
    bs: np.ndarray
    diff: np.ndarray
    matched_vol: np.ndarray
    sd_percent: np.ndarray
    min: np.ndarray
    argmin_S: np.ndarray
    max: np.ndarray
    argmax_S: np.ndarray
    atm: np.ndarray
    right_wing_max: np.ndarray
    right_wing_argmax_S: np.ndarray
    sign_changes: tuple[tuple[tuple[float, float], ...], ...]
    caption: str
    measure: str = _MEASURE
    units: Mapping[str, str] = field(default_factory=lambda: _DIFF_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("S", "heston", "bs", "diff", "matched_vol", "sd_percent", "min", "argmin_S", "max", "argmax_S",
                     "atm", "right_wing_max", "right_wing_argmax_S"), ("K", "T", "r", "q"))


def _diff_curves(figure: str, cases: tuple[str, ...], S_grid, what: str) -> H93DiffCurveData:
    from ..models import heston

    m = _market()
    S = _s_grid(S_grid)
    hes, bs, mv, pct, atm = [], [], [], [], []
    on_grid = np.flatnonzero(S == m["K"])
    atm_source = "grid" if on_grid.size else "extra_evaluation_at_K"
    for case in cases:
        sd = math.sqrt(_cum(case).variance)
        sig = sd / math.sqrt(m["T"])
        res = heston.price_grid(S, m["K"], m["T"], m["r"], m["q"], params=_table1(case))   # one call per curve
        hes.append(np.asarray(res.price, dtype=float).reshape(S.shape))
        bs.append(_bs_call(S, m["K"], m["T"], m["r"], m["q"], sig).reshape(S.shape))
        if not on_grid.size:                       # ATM is the diff at S = K exactly (R3-HV-03), never a neighbour
            h_k = float(np.asarray(heston.price_grid(m["K"], m["K"], m["T"], m["r"], m["q"],
                                                     params=_table1(case)).price, dtype=float))
            b_k = float(_bs_call(m["K"], m["K"], m["T"], m["r"], m["q"], sig))
            atm.append(h_k - b_k)
        mv.append(sig)
        pct.append(100.0 * sd)
    hes_a, bs_a = np.array(hes), np.array(bs)
    diff = hes_a - bs_a
    feats: dict[str, list] = {k: [] for k in ("min", "argmin_S", "max", "argmax_S", "atm", "rw", "rwS", "sc")}
    right = S >= m["K"]
    for row in diff:
        i_min, i_max = int(np.argmin(row)), int(np.argmax(row))
        feats["min"].append(row[i_min])
        feats["argmin_S"].append(S[i_min])
        feats["max"].append(row[i_max])
        feats["argmax_S"].append(S[i_max])
        feats["atm"].append(row[int(on_grid[0])] if on_grid.size else atm[len(feats["atm"])])
        if np.any(right):
            j = int(np.flatnonzero(right)[np.argmax(row[right])])
            feats["rw"].append(row[j])
            feats["rwS"].append(S[j])
        else:
            feats["rw"].append(math.nan)
            feats["rwS"].append(math.nan)
        sgn = np.sign(row)
        idx = np.flatnonzero(sgn[1:] != sgn[:-1])
        feats["sc"].append(tuple((float(S[i]), float(S[i + 1])) for i in idx))
    desc = "; ".join(
        f"{H93_CASE_LABELS[c]} (matched sd {p:.2f}%): min {lo:+.4f} at S {sl:g}, max {hi:+.4f} at S {sh:g}, "
        f"ATM {a:+.4f}, sign changes {', '.join(f'({x0:g}, {x1:g}]' for x0, x1 in sc) or 'none'}"
        for c, p, lo, sl, hi, sh, a, sc in zip(cases, pct, feats["min"], feats["argmin_S"], feats["max"],
                                              feats["argmax_S"], feats["atm"], feats["sc"]))
    caption = (f"Heston (1993) {figure}: Heston call value minus the Black-Scholes value at the matched vol "
               f"(sd of the 6-month log return / √T) against the spot, {what}. {desc}. Curves are reproduced "
               f"qualitatively (ERRATA HP-08: they are not mirror images and the ATM gap is not zero). {_SETUP}. "
               f"Heston by price_grid, one call per curve; measure Q-model:heston.")
    return H93DiffCurveData(figure=figure, cases=cases, S=S, K=m["K"], T=m["T"], r=m["r"], q=m["q"], heston=hes_a,
                            bs=bs_a, diff=diff, matched_vol=np.array(mv), sd_percent=np.array(pct),
                            min=np.array(feats["min"]), argmin_S=np.array(feats["argmin_S"]),
                            max=np.array(feats["max"]), argmax_S=np.array(feats["argmax_S"]),
                            atm=np.array(feats["atm"]), right_wing_max=np.array(feats["rw"]),
                            right_wing_argmax_S=np.array(feats["rwS"]), sign_changes=tuple(feats["sc"]),
                            caption=caption, diagnostics={"atm_source": atm_source})


def h93_fig2_data(*, S_grid=None) -> H93DiffCurveData:
    """Fig 2 data (contract §5.1; H93-G9, HP-08): Heston - matched Black-Scholes call value for rho -0.5 and +0.5
    (xi 0.1) on ``S_grid`` (1-D, finite, positive, strictly increasing, else ValueError naming S_grid; default
    70 ... 140 step 0.5), with extremes, the ATM gap and the sign-change intervals. The ATM gap is the diff at
    S = K exactly: the grid value when K is on the grid, else one extra Heston and BS evaluation at S = K
    (``diagnostics["atm_source"]``). Deterministic; outside R1."""
    return _diff_curves("Fig 2", ("rho-0.5", "rho+0.5"), S_grid,
                        "for correlation ρ −0.5 and +0.5 (ξ 0.1): negative ρ overprices out-of-the-money calls "
                        "and underprices in-the-money ones relative to Black-Scholes, positive ρ the reverse")


def h93_fig4_data(*, S_grid=None) -> H93DiffCurveData:
    """Fig 4 data (contract §5.1; H93-G11, HP-06, HP-08): Heston - matched Black-Scholes call value for vol-of-vol
    xi 0.1 and 0.2 at rho 0 on ``S_grid`` (as ``h93_fig2_data``). Deterministic; outside R1."""
    return _diff_curves("Fig 4", ("rho0", "xi0.2"), S_grid,
                        "for vol-of-vol ξ 0.1 and 0.2 at ρ = 0: the fatter tails lower the at-the-money value and "
                        "raise far in- and out-of-the-money values")


# ------------------------------------------------------------------------------------------------ plots
def _density_plot(d, cls, maker, title):
    _require_data(d, cls, maker)
    plt, figure, PALETTE, INK, RC = _plot_kit()
    hues = _hues(PALETTE, len(d.cases), "cases")
    with plt.rc_context(dict(RC)):
        fig, main = figure(plt, 9.6, 4.2, d.caption)
        ax, axl = main.subplots(1, 2)
        for a, log in ((ax, False), (axl, True)):
            a.plot(d.z, d.normal, color=INK["muted"], lw=1.0, ls=(0, (4, 3)), gid="line:normal" if not log else
                   "line:normal:log", label="N(0, 1)")
            for j, case in enumerate(d.cases):
                a.plot(d.z, d.standardized[j], color=hues[j], lw=1.4, label=H93_CASE_LABELS[case],
                       gid=f"line:density:{j}" if not log else f"line:density:log:{j}")
            a.set_xlabel("standardized log return z = (x − κ1)/sd")
            a.set_xlim(float(d.z[0]), float(d.z[-1]))
        ax.set_ylabel("density sd·p per unit z")
        ax.set_title(title, loc="left")
        axl.set_yscale("log")
        pos = d.standardized[d.standardized > 0]
        if pos.size:
            axl.set_ylim(max(float(pos.min()) * 0.5, 1e-7), float(d.standardized.max()) * 2.0)
        axl.set_title("log scale: the tails", loc="left")
        ax.legend(frameon=False)
    return fig


def plot_h93_fig1(d):
    """Draw Fig 1 (``H93Fig1Data``): standardized densities for the three correlations in series slots 1-3,
    N(0, 1) dashed (muted ink), linear and log panels. Returns the Figure (caption = ``d.caption``)."""
    return _density_plot(d, H93Fig1Data, "h93_fig1_data", "Fig 1: correlation and skew")


def plot_h93_fig3(d):
    """Draw Fig 3 (``H93Fig3Data``): standardized densities for xi 0 / 0.2 / 0.4 in series slots 1-3, N(0, 1)
    dashed, linear and log panels. Returns the Figure (caption = ``d.caption``)."""
    return _density_plot(d, H93Fig3Data, "h93_fig3_data", "Fig 3: vol-of-vol and kurtosis")


def _diff_plot(d, title):
    _require_data(d, H93DiffCurveData, "h93_fig2_data / h93_fig4_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    hues = _hues(PALETTE, len(d.cases), "cases")
    with plt.rc_context(dict(RC)):
        fig, main = figure(plt, 7.2, 4.4, d.caption)
        ax = main.add_subplot()
        ax.axhline(0.0, color=INK["baseline"], lw=0.8, gid="line:zero")
        ax.axvline(d.K, color=INK["muted"], lw=0.8, ls=(0, (2, 2)), gid="line:strike")
        for j, case in enumerate(d.cases):
            ax.plot(d.S, d.diff[j], color=hues[j], lw=1.5, gid=f"line:diff:{j}",
                    label=f"{H93_CASE_LABELS[case]} (matched sd {d.sd_percent[j]:.2f}%)")
        ax.set_xlabel("spot S (K = 100)")
        ax.set_ylabel("Heston − Black-Scholes call value, $ per share")
        ax.set_title(title, loc="left")
        ax.set_xlim(float(d.S[0]), float(d.S[-1]))
        ax.legend(frameon=False)
    return fig


def plot_h93_fig2(d):
    """Draw Fig 2 (``H93DiffCurveData`` from ``h93_fig2_data``): the difference curves in series slots 1-2, the
    zero line and the strike. Returns the Figure (caption = ``d.caption``)."""
    return _diff_plot(d, "Fig 2: correlation")


def plot_h93_fig4(d):
    """Draw Fig 4 (``H93DiffCurveData`` from ``h93_fig4_data``): as ``plot_h93_fig2``. Returns the Figure."""
    return _diff_plot(d, "Fig 4: vol-of-vol")

