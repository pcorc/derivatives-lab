"""Black-Scholes (1973) corporate liabilities: levered equity, risky pure-discount debt, the default-risk
discount and the implied credit spread, from firm-level inputs (V, F, T, r, sigma_V).

Purpose
    A reference implementation of the paper's corporate-liability results (Black & Scholes 1973,
    pp. 649-652; owner question §14 #33): the equity of a firm with one pure-discount debt issue is a
    European call on the firm's assets struck at the face value, and the debt is the assets minus that
    call. V and sigma_V are model inputs: they are not observable for a real firm, and the classic
    (E, sigma_E) -> (V, sigma_V) inversion is Merton (1974) territory, out of scope here. Coupon bonds make
    the equity a compound option, for which formula (13) cannot be used even as an approximation; they are
    refused (``CompoundOptionError``, decision C4). [R-exact]: equity, debt, default discount (paper
    formula (13) with x = V, c = F). [X]: the credit spread (our convenience output, always shipped;
    owner question §14 #31) and the opt-in sensitivities.

Public API
    structural_value(V, F, T, r, sigma, *, coupons=None, greeks=False) -> StructuralResult
    StructuralResult  frozen, eq=False: equity, debt, default_discount, credit_spread, riskless_debt
                      (R1: Python floats for all-0-d input, else read-only arrays of the broadcast shape),
                      greeks (read-only mapping or None), measure "Q", model_id "bs1973:structural",
                      units, diagnostics
    CompoundOptionError(ValueError)  raised for any coupon specification; ``.coupons`` is the object given

Equations (q = 0; d1 = [ln(V/F) + (r + sigma^2/2) T]/(sigma sqrt T), d2 = d1 - sigma sqrt T; N, phi the
standard normal cdf, pdf; F e^{-rT} the riskless debt value)
    E        = BS_call(V, F) = V N(d1) - F e^{-rT} N(d2)                   (paper formula (13))
    discount = BS_put(V, F)  = F e^{-rT} N(-d2) - V N(-d1)   >= 0           (computed directly; BS-15)
    D        = F e^{-rT} N(d2) + V N(-d1)                                   (a sum of non-negative terms;
               never V - E (negative discounts in the riskless region) nor F e^{-rT} - put (no relative
               accuracy for a deeply insolvent firm); ERRATA BS-15, BS-25)
    s        = -log1p(-discount / (F e^{-rT})) / T   if discount <= F e^{-rT}/2
             = -ln(D / (F e^{-rT})) / T              otherwise              ([X]; ERRATA BS-25, M15)
             = (ln(F e^{-rT}) - ln D) / T, ln D = logaddexp(ln(F e^{-rT}) + ln N(d2), ln V + ln N(-d1))
                                                     when D or D/(F e^{-rT}) is below the normal float
                                                     range (log space; review finding R4-03)
    Identities: E + D = V; discount = F e^{-rT} - D (tested, not used to compute anything).
    Sensitivities (``greeks=True``, raw calculus): dE_dV = N(d1); dD_dV = N(-d1) (evaluated as N(-d1),
    never 1 - N(d1); BS-19); dD_dF = e^{-rT} N(d2) (> 1 is possible for r < 0; BS-12); gamma_E =
    phi(d1)/(V sigma sqrt T); elasticity_D_F = (F/D) dD/dF (< 1: the paper's "debt rises by a smaller
    percentage than the face"); q_default = N(-d2), the risk-neutral (Q) probability that V_T < F.
    The BSM call and put, N(d1) and N(-d1) and the degenerate branches come from ``dlab.greeks.bsm`` (the
    single owner of the BSM math, with the same 1e-12 sigma and T thresholds); N(d2), N(-d2) are ndtr of
    ``bsm.d2`` in live cells.

Limits (decision C3; every limit cell is exact and free of RuntimeWarnings)
    V = 0                 E 0, D 0, discount F e^{-rT}, spread +inf (the exact limit; counted in
                          ``n_spread_infinite`` and reported in ``warnings``)
    T = 0 (T <= 1e-12)    values at T = 0 as in ``bsm``: E (V - F)+, D min(V, F), discount (F - V)+,
                          spread 0 if V > F, else +inf (V = F included: the spread diverges like
                          sigma phi(0)/sqrt(T)); flagged
    sigma_V = 0 (<= 1e-12)  forward moneyness: E (V - F e^{-rT})+, D min(V, F e^{-rT}), discount
                          (F e^{-rT} - V)+ (ERRATA BS-06: it does not vanish for an insolvent firm),
                          spread max(-ln(V / (F e^{-rT})), 0)/T; the indicators are 1/2 at the forward kink
                          V = F e^{-rT}, where gamma_E is NaN (a Dirac mass, owner rule R2)
    Negative r is allowed. e^{-rT} or F e^{-rT} beyond the float range (r T < -709.78, or F e^{-rT} >
    1.8e308): NaN plus ``n_overflow``. F e^{-rT} underflowing to 0 (r T > ~745): credit_spread NaN plus
    ``n_riskless_underflow``.
    D below the normal float range in a live cell (sigma sqrt(T) >~ 75 at V/F ~ 1, or V subnormal): the
    exact D > 0, so this is not the V = 0 limit. D is exp(ln D) (correctly rounded; the direct sum
    underflows early because scipy's ndtr flushes subnormal results to 0), the spread and
    elasticity_D_F are computed in log space and stay finite; counted in ``n_debt_subnormal`` and
    reported in ``warnings`` (review finding R4-03: sigma 50 used to give spread +inf with the V = 0
    warning; the true spread is 313.302628610). dD_dV and dD_dF are bsm / ndtr values (0 where those
    flush).

Units
    V, F, E, D, discount, riskless debt: currency (the same unit for all). T: years (ACT/365F). r, sigma:
    decimal annualized (continuous r). credit_spread: decimal per year, continuously compounded, over r.
    Sensitivities: see ``StructuralResult.units``. Display scaling lives only in ``dlab.greeks.units``.

Input policy
    ValueError naming the argument for V < 0, F <= 0, T < 0, sigma < 0, +/-inf in any input (r included),
    None, non-numeric input, a non-bool ``greeks``; ``CompoundOptionError`` for any ``coupons`` other
    than None or an empty container (checked first). NaN propagates cell by cell (riskless_debt depends
    only on F, T, r). No RuntimeWarning on any valid cell (including F e^{-rT} overflowing with e^{-rT}
    finite, which used to warn from bsm: review finding R4-04).

Diagnostics
    warnings (tuple of str), n_spread_infinite, n_zero_firm_value, n_zero_vol_limit, n_expiry_limit,
    n_overflow, n_riskless_underflow, n_spread_log1p / n_spread_log_ratio (the spread route per cell),
    n_spread_log_space (the log-ratio cells evaluated in log space), n_debt_subnormal (live cells with
    D below the normal float range), limits_used (tuple of the limit names present),
    model_assumptions.

Sources: Black & Scholes (1973) formula (13), pp. 649-652 (docs/papers/1973-black-scholes-pricing-of-
    options.md); SPEC_black_scholes_1973 v1 §1.3, §3.5, §3.7, §6.2, §9.1, §9.5; v2 §3.7, §3.10, §6.3,
    §7, §9.2.8; catalog BS.C10, BS.C12, BS.C16; ERRATA BS-06, BS-12, BS-15, BS-19, BS-25 (Phase 5
    addition), M15 (the two printed spread forms are algebraically equivalent; numerics per BS-25);
    IMPLEMENTATION_PLAN §4 Phase 5 bullet 7; Phase 5 interface contract §0.3 C1-C4, §0.5, §9.

Limitations
    * Pure-discount debt only; one debt class; no payout yield on the assets (q_V, and with it the paper's
      "larger dividends favour stockholders" static, is deferred: contract §13, owner question §14 #33).
    * V and sigma_V are inputs; no structural inversion from equity data (Merton 1974).
    * Expiry-limit cells (sigma > 1e-12, 0 < T <= 1e-12) take their values at T = 0 like ``bsm`` (so
      E + D = V exactly), while riskless_debt stays F e^{-rT} (a relative gap of at most |r| 1e-12), and
      their spread uses the T = 0 rule (+inf for V <= F although the exact value at such T is finite and
      of order 1e12).
    * The credit spread is a model output under Q (risk-neutral), not a market spread.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np
from scipy.special import log_ndtr, ndtr

from .._util.arrays import all_scalar, as_float_array
from .._util.validate import check_finite_or_nan
from ..core.result import validate_measure
from ..core.snapshot import EMPTY
from ..greeks import bsm

__all__ = ["structural_value", "StructuralResult", "CompoundOptionError"]

#: bsm's documented degenerate thresholds (sigma <= 1e-12: forward moneyness; T <= 1e-12: expiry)
_TINY = 1e-12
#: smallest normal float64: below it a value has lost relative accuracy (subnormal) or is 0
_NORMAL_MIN = float(np.finfo(np.float64).tiny)
_LABELS = {"V": "firm value V", "F": "debt face value F", "T": "time to maturity T", "r": "rate r",
           "sigma": "asset volatility sigma"}
_VALUE_FIELDS = ("equity", "debt", "default_discount", "credit_spread", "riskless_debt")
GREEK_KEYS = ("dE_dV", "dD_dV", "dD_dF", "gamma_E", "q_default", "elasticity_D_F")

_UNITS: Mapping[str, str] = MappingProxyType({
    "equity": "currency (unit of V and F): equity value E = European call on the firm's assets",
    "debt": "currency: market value D of the pure-discount debt (F e^{-rT} N(d2) + V N(-d1))",
    "default_discount": "currency: riskless debt value minus risky debt value = European put on the "
                        "assets, BS_put(V, F)",
    "credit_spread": "decimal per year, continuously compounded, over the riskless rate r (a Q-model "
                     "output, not a market spread)",
    "riskless_debt": "currency: F e^{-rT}, the value of riskless debt with the same face",
    "greeks": "mapping of raw-calculus sensitivities (opt-in); units per key below",
    "dE_dV": "dE/dV = N(d1): currency of equity per 1 currency of firm value (dimensionless)",
    "dD_dV": "dD/dV = N(-d1): currency of debt per 1 currency of firm value (dimensionless)",
    "dD_dF": "dD/dF = e^{-rT} N(d2): currency of debt value per 1 currency of face (dimensionless)",
    "gamma_E": "d2E/dV2 = phi(d1)/(V sigma sqrt T): per 1 currency of firm value",
    "q_default": "N(-d2): risk-neutral (Q) probability that V_T < F (dimensionless probability, not a "
                 "sensitivity)",
    "elasticity_D_F": "(F/D) dD/dF: percent change of D per 1 percent change of F (dimensionless)",
})


class CompoundOptionError(ValueError):
    """Coupon-paying debt was supplied: the equity is then a compound option, out of scope (decision C4).

    ``coupons`` holds the object that was passed. Subclass of ValueError."""

    def __init__(self, coupons: Any):
        self.coupons = coupons
        text = repr(coupons)
        if len(text) > 80:
            text = text[:77] + "..."
        super().__init__(
            f"coupons={text}: coupon-paying debt makes the equity a compound option (an option on an "
            "option on the firm's assets); Black & Scholes (1973, p. 651) show that formula (13) cannot "
            "be used there even as an approximation, because the variance of an option's return is not "
            "constant. dlab.structural values pure-discount debt only (coupons=None); compound-option "
            "valuation of coupon debt (Merton (1974), Geske (1979)) is out of scope.")


def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


def _freeze(x: Any) -> Any:
    """Result cell values: ndarrays become read-only float copies; numpy scalars Python floats."""
    if isinstance(x, np.ndarray):
        a = np.array(x, dtype=np.float64)
        a.flags.writeable = False
        return a
    if isinstance(x, np.generic):
        return float(x)
    return x


@dataclass(frozen=True, kw_only=True, eq=False)
class StructuralResult:
    """Equity, risky debt, default discount, credit spread and riskless debt of a firm with one
    pure-discount debt issue (``structural_value``). Values follow R1; ``greeks`` is a read-only
    mapping (opt-in) or None; ``measure`` "Q" (risk-neutral model values)."""

    equity: Any
    debt: Any
    default_discount: Any
    credit_spread: Any
    riskless_debt: Any
    greeks: Mapping[str, Any] | None = None
    measure: str = "Q"
    model_id: str = "bs1973:structural"
    units: Mapping[str, str] = field(default_factory=lambda: EMPTY)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        put = object.__setattr__
        put(self, "measure", validate_measure(self.measure))
        if not (isinstance(self.model_id, str) and self.model_id):
            raise ValueError(f"StructuralResult.model_id must be a non-empty string, got "
                             f"{_short(self.model_id)}")
        for name in _VALUE_FIELDS:
            put(self, name, _freeze(getattr(self, name)))
        if self.greeks is not None:
            put(self, "greeks", MappingProxyType({str(k): _freeze(v)
                                                  for k, v in dict(self.greeks).items()}))
        put(self, "units", MappingProxyType(dict(self.units)))
        put(self, "diagnostics", MappingProxyType(dict(self.diagnostics)))


# --------------------------------------------------------------------------- input handling

def _refuse_coupons(coupons: Any) -> None:
    """None or an empty container is a pure-discount bond; anything else raises (decision C4)."""
    if coupons is None:
        return
    if not isinstance(coupons, (str, bytes)):
        try:
            if len(coupons) == 0:
                return
        except TypeError:
            pass
    raise CompoundOptionError(coupons)


def _check_flag(value: Any, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be True or False, got {_short(value)}")
    return bool(value)


def _inputs(V, F, T, r, sigma) -> tuple[np.ndarray, ...]:
    """Validate (None, non-numeric, D-inf, domain) naming the argument; NaN passes."""
    arrs = []
    for key, x in (("V", V), ("F", F), ("T", T), ("r", r), ("sigma", sigma)):
        a = as_float_array(x, _LABELS[key])
        check_finite_or_nan(**{_LABELS[key]: a})
        arrs.append(a)
    Va, Fa, Ta, ra, sa = arrs
    with np.errstate(invalid="ignore"):
        if np.any(Va < 0.0):
            raise ValueError("firm value V must be >= 0 (V = 0 returns the limit values)")
        if np.any(Fa <= 0.0):
            raise ValueError("debt face value F must be > 0")
        if np.any(Ta < 0.0):
            raise ValueError("time to maturity T must be >= 0 (T = 0 returns the maturity values)")
        if np.any(sa < 0.0):
            raise ValueError("asset volatility sigma must be >= 0 (sigma = 0 returns the "
                             "forward-moneyness limits)")
    return Va, Fa, Ta, ra, sa


def _out(x: np.ndarray, scalar: bool, shape: tuple[int, ...]) -> Any:
    """R1 for one per-cell output computed on raveled cells."""
    if scalar:
        return float(x.reshape(-1)[0])
    a = np.array(x, dtype=np.float64).reshape(shape)
    a.flags.writeable = False
    return a


# --------------------------------------------------------------------------- the math

def _evaluate(V, F, T, r, s, want_greeks: bool) -> tuple[dict, dict | None, dict]:
    """All outputs on 1-d cell arrays (validated, broadcast, raveled)."""
    nan_in = np.isnan(V) | np.isnan(F) | np.isnan(T) | np.isnan(r) | np.isnan(s)
    with np.errstate(over="ignore", invalid="ignore"):
        df = np.exp(-r * T)
        FD = F * df
        # F e^{-rT} beyond the float range with e^{-rT} finite overflows outside bsm's own errstate;
        # bsm returns NaN there and such cells are reported below (n_overflow), so numpy's
        # RuntimeWarning is silenced (review finding R4-04: no RuntimeWarning on any valid cell)
        call = bsm.price(V, F, T, r, s, 0.0, "call", greeks=True)
        putr = bsm.price(V, F, T, r, s, 0.0, "put", greeks=True)
    E, disc = call.price, putr.price
    Nd1 = call.greeks.delta                       # N(d1) in live cells; the indicator in limit cells
    Nmd1 = -putr.greeks.delta + 0.0               # N(-d1), evaluated directly (BS-19)
    gamma = call.greeks.gamma

    # cells whose value is beyond the float range (e^{-rT} or F e^{-rT} overflowing; bsm sanitized NaN)
    ovf = ~nan_in & (~np.isfinite(df) | ~np.isfinite(FD) | np.isnan(E) | np.isnan(disc))
    bad = nan_in | ovf
    ok = ~bad
    with np.errstate(invalid="ignore"):
        zero_firm = ok & (V == 0.0)
        zero_vol = ok & (s <= _TINY)
        flat = zero_firm | zero_vol
        expired = ok & ~flat & (T <= _TINY)
    live = ok & ~flat & ~expired

    # N(d2), N(-d2): ndtr of bsm's d2 in live cells (bit-identical to the d2 inside bsm.price there);
    # in every limit cell d1 and d2 tend to the same +/-inf (or 0 at a kink), so N(d2) = N(d1)
    with np.errstate(over="ignore", invalid="ignore"):
        d2 = bsm.d2(V, F, T, r, s, 0.0)
    Nd2 = np.where(live, ndtr(d2), Nd1)
    Nmd2 = np.where(live, ndtr(-d2), Nmd1)

    # expiry-limit cells take their values at T = 0 (as bsm): riskless value of the face is F there
    df_eff = np.where(expired, 1.0, df)
    FD_eff = np.where(expired, F, FD)
    with np.errstate(over="ignore", invalid="ignore"):
        D = FD_eff * Nd2 + V * Nmd1               # direct sum of non-negative terms (BS-15, BS-25)
    D = np.where(bad, np.nan, D)

    # credit spread ([X]; BS-25 numerics)
    at_zero = ok & (expired | (T == 0.0))         # T = 0 rule: 0 if V > F, else +inf
    fd_zero = ok & ~at_zero & (FD == 0.0)         # F e^{-rT} underflowed: not representable
    # D = 0 exactly only at V = 0 (the exact limit); a live cell's D > 0 even when it underflows
    d_zero = ok & ~at_zero & ~fd_zero & ~live & (D == 0.0)
    route = ok & ~at_zero & ~fd_zero & ~d_zero
    use_l1p = route & (disc <= 0.5 * FD)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        s_l1p = -np.log1p(-disc / FD) / T
        ratio = D / FD
        s_log = -np.log(ratio) / T
    # log space (review finding R4-03): D or D / (F e^{-rT}) below the normal float range (0 or
    # subnormal) has lost its relative accuracy; the spread is then (ln(F e^{-rT}) - ln D)/T with
    # ln D = logaddexp(ln(F e^{-rT}) + ln N(d2), ln V + ln N(-d1)) in live cells (scipy log_ndtr)
    # and ln D = ln V or ln(F e^{-rT}) in the sigma = 0 limit (where D is exact)
    log_space = route & ~use_l1p & ((D < _NORMAL_MIN) | (ratio < _NORMAL_MIN))
    ls_live = log_space & live
    debt_subnormal = live & (D < _NORMAL_MIN)     # the exact D > 0 is below the normal float range
    ln_D = np.full(V.shape, np.nan)
    ln_FD = np.full(V.shape, np.nan)
    ln_FDN2 = np.full(V.shape, np.nan)
    if np.any(log_space):
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            ln_FD = np.log(F) - r * T
            d1 = bsm.d1(V, F, T, r, s, 0.0)
            ln_FDN2 = ln_FD + log_ndtr(d2)
            ln_live = np.logaddexp(ln_FDN2, np.log(V) + log_ndtr(-d1))
            ln_D = np.where(ls_live, ln_live, np.log(D))
            s_ls = (ln_FD - ln_D) / T
            # the direct sum underflows early (scipy's ndtr flushes subnormal results to 0): take D
            # itself from ln D there, the correctly rounded float64 value (0 only below 4.9e-324)
            D = np.where(debt_subnormal & ls_live, np.exp(ln_D), D)
        s_log = np.where(log_space, s_ls, s_log)
    spread = np.where(use_l1p, s_l1p, s_log) + 0.0
    with np.errstate(invalid="ignore"):
        spread = np.where(at_zero, np.where(V > F, 0.0, np.inf), spread)
    spread = np.where(d_zero, np.inf, spread)
    spread = np.where(bad | fd_zero, np.nan, spread)

    riskless = np.where(ovf, np.nan, FD)
    values = {"equity": np.where(bad, np.nan, E), "debt": D,
              "default_discount": np.where(bad, np.nan, disc), "credit_spread": spread,
              "riskless_debt": riskless}

    greeks = None
    if want_greeks:
        with np.errstate(invalid="ignore", divide="ignore", over="ignore", under="ignore"):
            dDdF = df_eff * Nd2
            elast = np.where(D > 0.0, FD_eff * Nd2 / D, 0.0)   # V = 0: D = 0 and the limit is 0
            # D below the normal float range in a live cell: the ratio in log space (R4-03)
            elast = np.where(ls_live, np.exp(ln_FDN2 - ln_D), elast)
        greeks = {"dE_dV": Nd1, "dD_dV": Nmd1, "dD_dF": dDdF, "gamma_E": gamma, "q_default": Nmd2,
                  "elasticity_D_F": elast}
        greeks = {k: np.where(bad, np.nan, v) + 0.0 for k, v in greeks.items()}

    n_inf = int(np.count_nonzero(np.isinf(spread)))
    counts = {
        "n_spread_infinite": n_inf,
        "n_zero_firm_value": int(np.count_nonzero(zero_firm)),
        "n_zero_vol_limit": int(np.count_nonzero(zero_vol)),
        "n_expiry_limit": int(np.count_nonzero(expired)),
        "n_overflow": int(np.count_nonzero(ovf)),
        "n_riskless_underflow": int(np.count_nonzero(fd_zero)),
        "n_spread_log1p": int(np.count_nonzero(use_l1p)),
        "n_spread_log_ratio": int(np.count_nonzero(route & ~use_l1p)),
        "n_spread_log_space": int(np.count_nonzero(log_space)),
        "n_debt_subnormal": int(np.count_nonzero(debt_subnormal)),
    }
    warns = []
    if n_inf:
        warns.append(f"{n_inf} cell(s) have an infinite credit spread: the exact limit at V = 0 "
                     "(D = 0) or at T = 0 with V <= F")
    if counts["n_debt_subnormal"]:
        warns.append(f"{counts['n_debt_subnormal']} cell(s) have a debt value below the normal float "
                     "range (D is 0 or subnormal while the exact D > 0: sigma sqrt(T) very large or V "
                     "tiny); debt is the correctly rounded float64 value of the exact D, and "
                     "credit_spread and elasticity_D_F are computed in log space (finite)")
    if counts["n_overflow"]:
        warns.append(f"{counts['n_overflow']} cell(s) have e^{{-rT}} or F e^{{-rT}} beyond the float "
                     "range (|r T| > ~709); every value of those cells is NaN")
    if counts["n_riskless_underflow"]:
        warns.append(f"{counts['n_riskless_underflow']} cell(s) have F e^{{-rT}} underflowing to 0 "
                     "(r T > ~745): the credit spread is not representable and is NaN")
    if want_greeks:
        n_dirac = int(np.count_nonzero(ok & np.isnan(gamma)))
        if n_dirac:
            warns.append(f"{n_dirac} cell(s) sit on a kink (sigma = 0 at V = F e^{{-rT}}, or T = 0 at "
                         "V = F): gamma_E is a Dirac mass and is NaN (R2); N(d1), N(d2) use the half "
                         "convention there")
    limits = tuple(name for name, n in (("zero_firm_value", counts["n_zero_firm_value"]),
                                        ("zero_volatility", counts["n_zero_vol_limit"]),
                                        ("expiry", counts["n_expiry_limit"])) if n)
    diag = {**counts, "limits_used": limits, "warnings": tuple(warns)}
    return values, greeks, diag


# --------------------------------------------------------------------------- public function

def structural_value(V, F, T, r, sigma, *, coupons=None, greeks=False) -> StructuralResult:
    """Equity, risky pure-discount debt, default discount and credit spread of a levered firm
    (Black & Scholes 1973, pp. 649-652).

    [R-exact] E = BS_call(V, F) (formula (13) with x = V, c = F); D = F e^{-rT} N(d2) + V N(-d1); default
    discount = BS_put(V, F) = F e^{-rT} - D. [X] credit spread s = -log1p(-discount/(F e^{-rT}))/T when
    discount <= F e^{-rT}/2, else -ln(D/(F e^{-rT}))/T (ERRATA BS-25). Opt-in sensitivities (``greeks=True``):
    dE_dV, dD_dV, dD_dF, gamma_E, q_default (Q probability N(-d2)), elasticity_D_F.

    Parameters: V firm (asset) value >= 0, F debt face > 0 (currency); T years >= 0; r continuous rate
    (any sign); sigma asset-return volatility >= 0 (decimal). V and sigma_V are not observable for a real
    firm; the (E, sigma_E) -> (V, sigma_V) inversion is out of scope (Merton 1974). ``coupons``: None or
    an empty container (pure-discount debt); anything else raises ``CompoundOptionError`` because coupon
    debt makes the equity a compound option (decision C4). Limits per the module docstring (C3).

    Returns a ``StructuralResult`` (R1 shapes, measure "Q", model_id "bs1973:structural")."""
    _refuse_coupons(coupons)
    want = _check_flag(greeks, "greeks")
    scalar = all_scalar(V, F, T, r, sigma)
    arrs = _inputs(V, F, T, r, sigma)
    shape = np.broadcast_shapes(*(a.shape for a in arrs))
    cells = [np.array(np.broadcast_to(a, shape), dtype=np.float64).reshape(-1) for a in arrs]
    values, g, diag = _evaluate(*cells, want)
    out = {k: _out(v, scalar, shape) for k, v in values.items()}
    gout = None if g is None else {k: _out(v, scalar, shape) for k, v in g.items()}
    return StructuralResult(**out, greeks=gout, units=_UNITS,
                            diagnostics={**diag, "model_assumptions": (
                                "pure-discount debt; constant r; lognormal firm value with constant "
                                "sigma_V; no payouts before maturity (q_V = 0)")})
