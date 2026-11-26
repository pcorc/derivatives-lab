"""Law smiles and the variance-matched law comparison (Track D D1–D3 data).

Purpose
    Turn law prices into Black-Scholes implied-vol smiles (``law_smile``, ``smile_from_prices``) and compare
    several standardized laws at a common σ against Black-Scholes (``compare_laws``: densities of X (D1), price
    differences (D2), IV differences (D3)). The figures themselves are drawn by ``dlab.viz.distributions``
    (wave 3); this module is pure numpy / scipy.

API
    law_smile(law, S, K, T, r, sigma, q=0.0, *, price_floor_rel=1e-14) -> LawSmile
    smile_from_prices(otm_price, S, K, T, r, q=0.0, *, otm_right, measure, price_floor_rel=1e-14) -> LawSmile
    compare_laws(laws, S, K, T, r, sigma, q=0.0, *, include_bs=True, density_points=401) -> LawComparison
    LawSmile(strikes, k, otm_price, otm_right, iv, codes, measure, units, diagnostics)
    LawComparison(strikes, k, law_names, otm_price, call, put, iv, codes, price_diff_vs_bs, iv_diff_vs_bs,
                  density_x, density, measures, units, diagnostics)

Equations
    k = ln(K/F), F = S e^{(r−q)T}; the OTM option is the call for K ≥ F, else the put; IV = the BS σ that
    reproduces the OTM price (``dlab.vol.implied_vol(..., return_info=True)``; it is not R1 — a one-element
    array collapses to a float — so the result is unpacked and reshaped here, contract DL8). An OTM price
    ≤ ``price_floor_rel``·F (default 1e-14, including the exact zeros beyond the truncated-t support) has no
    meaningful IV: NaN with code ``below_price_floor``. ``low_vega`` IVs stay finite and flagged (ERRATA BS-10).
    D1: f_X(x) = f_Z((x − μ)/s)/s with s = σ√T, μ = −ln M_Z(s) on x ∈ [−8s, 8s] (BS: the normal law);
    D2: OTM_law − OTM_BS (= call and put differences by parity, both priced at the common σ);
    D3: IV_law − σ (the BS IV at σ is σ).

Which σ (contract §4.3)
    ``compare_laws`` prices every law at the **common** σ passed in (variance-matched, shape-only comparison);
    a ``PoissonNormalMixture`` built ``from_merton`` is therefore compared at the common σ, not at its
    ``sigma_total``. ``diagnostics["sigma_by_law"]`` states the σ used per row. ``law_smile`` prices at the σ
    it is given (the Merton-consistent mixture smile passes ``sigma_total``).

Units and labels
    strikes, prices: currency; k dimensionless; iv decimal annualized (ACT/365F) per 1.00 of σ; densities per
    unit of x. A smile inherits the label of the price it inverts: ``LawSmile.measure`` is
    "Q-model:law:<name>" for ``law_smile`` and the given ``measure`` for ``smile_from_prices``.
    ``LawComparison`` is mixed: ``measures[field]`` lists the row labels ("Q-model:law:<name>" per law, "Q" for
    the Black-Scholes row) and, for the D2 / D3 differences, the law labels plus "Q".

Shapes
    R1 is re-applied here: all-0-d inputs give Python floats (``otm_right`` and ``codes`` strings); any ndim ≥ 1
    gives read-only arrays of the broadcast shape (a shape-(1,) K stays (1,)). ``compare_laws`` takes scalar
    S, T, r, σ, q and a 1-D K (n,): rows are (L, n), densities (L, m). Result types are frozen, ``eq=False``,
    with read-only arrays and mappings.

Input policy
    As ``law_price`` (ValueError naming the argument; D-inf); ``measure`` must be a valid label; ``otm_right``
    must be the OTM side of each strike (call for K ≥ F, put for K < F; a strike within 1e-12 of the forward
    in log-moneyness may carry either); ``price_floor_rel`` finite in [0, 1e-3]; ``laws`` a non-empty sequence
    of ``StandardizedLaw``; ``density_points`` an int in [3, 100000]. Duplicate law names are disambiguated
    in ``law_names`` by their parameters.

Tags
    [M] smiles, compare_laws.

Sources: Phase 6 interface contract §0.3 DL8, §0.5 (labels), §4.3, §4.4 (smiles, smile shape, compare_laws
rows), §4.5; SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §3.8 (implied vol), §4.5 D1–D3, §9.6; catalog GV.C15;
ERRATA GV-29 (ATM IV is lower, wings higher: the largest absolute D2 difference is at the money), GV-28
(wing IVs need strike-relative accuracy), BS-10 (low_vega).

Limitations
    IVs inherit the price accuracy: relative price errors ε give IV errors ε·price/vega, so the deep wings below
    the floor are masked rather than inverted. ``compare_laws`` is a one-market table (scalar S, T, r, σ, q).
    No smile surfaces (P7).
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

from .._util.arrays import all_scalar, as_float_array
from .._util.validate import check_lognormal_inputs
from ..core.result import validate_measure
from ..greeks import bsm
from ..vol.implied import implied_vol
from .pricing import _check_law, _log_moneyness, _right_sign, law_price

__all__ = ["LawSmile", "LawComparison", "law_smile", "smile_from_prices", "compare_laws",
           "BELOW_PRICE_FLOOR"]

#: code of an OTM price at or below price_floor_rel * F (no meaningful implied vol)
BELOW_PRICE_FLOOR = "below_price_floor"
_KINK_TOL = 1e-12                  # |k| below which either right is accepted as the OTM side
_BS_NAME = "black_scholes"

_SMILE_UNITS = MappingProxyType({
    "strikes": "currency",
    "k": "ln(K/F), dimensionless (F = S e^{(r-q)T})",
    "otm_price": "currency per unit of underlying (the OTM option: call for K >= F, else put)",
    "otm_right": "option right of otm_price",
    "iv": "Black-Scholes implied vol, decimal annualized (ACT/365F), per 1.00 of sigma",
    "codes": "reason code (dlab.vol.implied REASON_CODES plus 'below_price_floor')",
})


def _ro_array(a: Any, dtype=None) -> np.ndarray:
    out = np.array(a, dtype=dtype)
    out.setflags(write=False)
    return out


def _ro_map(d: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType({k: _ro_map(v) if isinstance(v, Mapping) else v for k, v in d.items()})


def _r1(a: np.ndarray, scalar: bool, kind: str = "f") -> Any:
    """R1 for smile fields: scalars → Python float / str; arrays → read-only copies."""
    if scalar:
        v = np.asarray(a).reshape(-1)[0]
        return str(v) if kind == "U" else float(v)
    return _ro_array(a, dtype=None if kind == "U" else np.float64)


@dataclass(frozen=True, kw_only=True, eq=False)
class LawSmile:
    """Implied-vol smile of OTM prices (one label: the label of the inverted prices)."""

    strikes: Any
    k: Any
    otm_price: Any
    otm_right: Any
    iv: Any
    codes: Any
    measure: str
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        validate_measure(self.measure)


@dataclass(frozen=True, kw_only=True, eq=False)
class LawComparison:
    """Laws compared at a common σ with Black-Scholes (mixed labels in ``measures``)."""

    strikes: np.ndarray
    k: np.ndarray
    law_names: tuple[str, ...]
    otm_price: np.ndarray
    call: np.ndarray
    put: np.ndarray
    iv: np.ndarray
    codes: np.ndarray
    price_diff_vs_bs: np.ndarray
    iv_diff_vs_bs: np.ndarray
    density_x: np.ndarray
    density: np.ndarray
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        for labels in self.measures.values():
            for label in labels:
                validate_measure(label)


# --------------------------------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------------------------------- #
def _check_floor(x: Any) -> float:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise ValueError(f"price_floor_rel must be a real number in [0, 1e-3], got {x!r}")
    v = float(x)
    if not (math.isfinite(v) and 0.0 <= v <= 1e-3):
        raise ValueError(f"price_floor_rel must be a real number in [0, 1e-3], got {v!r}")
    return v


def _forward(S: np.ndarray, T: np.ndarray, r: np.ndarray, q: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore", invalid="ignore"):
        return S * np.exp((r - q) * T)


def _invert(price, S, K, T, r, q, w, F, floor_rel, shape):
    """IV and codes of OTM prices (flat arrays), reshaped to ``shape``."""
    rights = np.where(w > 0.0, "call", "put")
    if price.size == 0:
        return np.zeros(shape), np.zeros(shape, dtype="<U20"), np.zeros(shape)
    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        iv, info = implied_vol(price, S, K, T, r, q, rights, return_info=True)
    iv = np.asarray(iv, dtype=np.float64).reshape(-1)          # implied_vol is not R1: unpack (DL8)
    codes = np.asarray(info["code"]).reshape(-1).astype("<U20")
    vega = np.asarray(info["vega"], dtype=np.float64).reshape(-1)
    with np.errstate(invalid="ignore"):
        low = price <= floor_rel * F
    iv = np.where(low, np.nan, iv)
    codes = np.where(low, BELOW_PRICE_FLOOR, codes)
    vega = np.where(low, np.nan, vega)
    return iv.reshape(shape), codes.reshape(shape), vega.reshape(shape)


def _code_counts(codes: np.ndarray) -> Mapping[str, int]:
    vals, counts = np.unique(np.asarray(codes).reshape(-1), return_counts=True)
    return MappingProxyType({str(v): int(c) for v, c in zip(vals, counts)})


def _smile(price, S, K, T, r, q, w, scalar, shape, measure, floor_rel, extra_diag, law_codes=None):
    F = _forward(S, T, r, q)
    with np.errstate(invalid="ignore", divide="ignore"):
        k = -(_log_moneyness(S, K) + (r - q) * T)
    iv, codes, vega = _invert(price, S, K, T, r, q, w, F, floor_rel, shape)
    if law_codes is not None:
        lc = np.asarray(law_codes).reshape(shape)
        codes = np.where(lc == "tail_bound_exceeded", lc, codes)
    diag = {"forward": _r1(F.reshape(shape), scalar), "price_floor_rel": floor_rel,
            "n_below_price_floor": int(np.count_nonzero(codes == BELOW_PRICE_FLOOR)),
            "code_counts": _code_counts(codes), "vega": _r1(vega, scalar),
            "iv_method": "dlab.vol.implied_vol(return_info=True) on the OTM option, reshaped to R1 (DL8)",
            **extra_diag}
    rights = np.where(w > 0.0, "call", "put").reshape(shape)
    return LawSmile(strikes=_r1(K.reshape(shape), scalar), k=_r1(k.reshape(shape), scalar),
                    otm_price=_r1(price.reshape(shape), scalar), otm_right=_r1(rights, scalar, "U"),
                    iv=_r1(iv, scalar), codes=_r1(codes, scalar, "U"), measure=measure, units=_SMILE_UNITS,
                    diagnostics=_ro_map(diag))


def _inputs(S, K, T, r, q, extra=()):
    S, K, T, r, q = (as_float_array(x, n) for x, n in ((S, "S"), (K, "K"), (T, "T"), (r, "r"), (q, "q")))
    check_lognormal_inputs(S=S, K=K, T=T, r=r, q=q)
    return S, K, T, r, q


# --------------------------------------------------------------------------------------------------- #
# public API
# --------------------------------------------------------------------------------------------------- #
def smile_from_prices(otm_price, S, K, T, r, q=0.0, *, otm_right, measure, price_floor_rel=1e-14) -> LawSmile:
    """BS implied vols of given OTM prices (any pricer); the smile carries the prices' ``measure``.

    ``otm_right`` ("call" / "put" or an array of them) must be the OTM side of each strike (call for K ≥ F).
    Prices ≤ ``price_floor_rel``·F are NaN with code ``below_price_floor``. R1 shapes (module docstring).
    """
    measure = validate_measure(measure)
    floor = _check_floor(price_floor_rel)
    scalar = all_scalar(otm_price, S, K, T, r, q, otm_right)
    w = _right_sign(otm_right)
    price = as_float_array(otm_price, "otm_price")
    if np.isinf(price).any():
        raise ValueError("otm_price must be finite or NaN (+/-inf is not a valid input; NaN marks a missing "
                         "value and propagates)")
    S, K, T, r, q = _inputs(S, K, T, r, q)
    try:
        arrs = np.broadcast_arrays(price, S, K, T, r, q, w)
    except ValueError:
        raise ValueError("otm_price, S, K, T, r, q and otm_right do not broadcast to one shape") from None
    shape = arrs[0].shape
    price, S, K, T, r, q, w = (np.array(a, dtype=np.float64).reshape(-1) for a in arrs)
    with np.errstate(invalid="ignore", divide="ignore"):
        k = -(_log_moneyness(S, K) + (r - q) * T)
        wrong = (np.abs(k) > _KINK_TOL) & (((k >= 0.0) & (w < 0.0)) | ((k < 0.0) & (w > 0.0)))
    if wrong.any():
        raise ValueError(f"otm_right must be the out-of-the-money side of each strike (call for K >= F, put "
                         f"for K < F); {int(wrong.sum())} cell(s) carry the in-the-money right")
    return _smile(price, S, K, T, r, q, w, scalar, shape, measure, floor,
                  {"source": "smile_from_prices"})


def law_smile(law, S, K, T, r, sigma, q=0.0, *, price_floor_rel=1e-14) -> LawSmile:
    """Implied-vol smile of ``law`` priced by ``law_price`` at σ (the OTM option at each strike).

    Returns a ``LawSmile`` labelled "Q-model:law:<name>" (the label of the inverted prices); R1 shapes.
    """
    law = _check_law(law)
    floor = _check_floor(price_floor_rel)
    scalar = all_scalar(S, K, T, r, sigma, q)
    S_, K_, T_, r_, q_ = _inputs(S, K, T, r, q)
    sig = as_float_array(sigma, "sigma")
    try:
        arrs = np.broadcast_arrays(S_, K_, T_, r_, sig, q_)
    except ValueError:
        raise ValueError("S, K, T, r, sigma and q do not broadcast to one shape") from None
    shape = arrs[0].shape
    S_, K_, T_, r_, sig, q_ = (np.array(a, dtype=np.float64).reshape(-1) for a in arrs)
    F = _forward(S_, T_, r_, q_)
    with np.errstate(invalid="ignore"):
        w = np.where(K_ >= F, 1.0, -1.0)
    rights = np.where(w > 0.0, "call", "put")
    if scalar:
        res = law_price(float(S_[0]), float(K_[0]), float(T_[0]), float(r_[0]), float(sig[0]), float(q_[0]),
                        str(rights[0]), law=law)
        price = np.array([res.price], dtype=np.float64)
        law_codes = np.array([res.diagnostics["code"]])
    else:
        res = law_price(S_, K_, T_, r_, sig, q_, rights, law=law)
        price = np.asarray(res.price, dtype=np.float64).reshape(-1)
        law_codes = np.asarray(res.diagnostics["code"]).reshape(-1)
    extra = {"source": "law_smile", "law": law.name, "law_params": dict(law.params),
             "sigma": _r1(sig.reshape(shape), scalar), "price_method": res.diagnostics["method"],
             "model_id": res.model_id}
    for key in ("truncation_sensitive", "law_horizon_mismatch", "warnings"):
        if key in res.diagnostics:
            v = res.diagnostics[key]
            extra[key] = tuple(v) if isinstance(v, list) else v
    return _smile(price, S_, K_, T_, r_, q_, w, scalar, shape, res.measure, floor, extra, law_codes)


def _row_names(laws: Sequence[Any]) -> tuple[str, ...]:
    names = [law.name for law in laws]
    out = []
    for law, nm in zip(laws, names):
        if names.count(nm) > 1:
            par = ",".join(f"{k}={v:g}" for k, v in law.params.items())
            out.append(f"{nm}({par})")
        else:
            out.append(nm)
    if len(set(out)) != len(out):
        raise ValueError(f"laws must be distinct (duplicate laws: {out})")
    return tuple(out)


def _scalar_input(x: Any, name: str) -> float:
    a = as_float_array(x, name)
    if a.ndim != 0:
        raise ValueError(f"{name} must be a scalar for compare_laws (a one-market table), got shape {a.shape}")
    return float(a)


def compare_laws(laws, S, K, T, r, sigma, q=0.0, *, include_bs=True, density_points=401) -> LawComparison:
    """Price every law at the common σ (variance-matched) and compare with Black-Scholes at the same σ.

    Rows follow ``laws`` (plus a "black_scholes" row when ``include_bs``); D2 = OTM_law − OTM_BS and
    D3 = IV_law − σ are always computed against BS. Scalar S, T, r, σ, q; K 1-D (module docstring).
    """
    if isinstance(laws, (str, bytes)) or not isinstance(laws, Sequence) or len(laws) == 0:
        raise ValueError(f"laws must be a non-empty sequence of StandardizedLaw instances, got {laws!r}")
    laws = [_check_law(law) for law in laws]
    if not isinstance(include_bs, (bool, np.bool_)):
        raise ValueError(f"include_bs must be True or False, got {include_bs!r}")
    if isinstance(density_points, (bool, np.bool_)) or not isinstance(density_points, (int, np.integer)) \
            or not 3 <= int(density_points) <= 100_000:
        raise ValueError(f"density_points must be an int in [3, 100000], got {density_points!r}")
    S_, T_, r_, sig, q_ = (_scalar_input(x, n) for x, n in ((S, "S"), (T, "T"), (r, "r"), (sigma, "sigma"),
                                                           (q, "q")))
    K_ = as_float_array(K, "K")
    if K_.ndim > 1:
        raise ValueError(f"K must be a 1-D array of strikes for compare_laws, got shape {K_.shape}")
    K_ = np.atleast_1d(K_).astype(np.float64)
    check_lognormal_inputs(S=S_, K=K_, T=T_, sigma=sig, r=r_, q=q_)
    if not (np.isfinite(K_).all() and math.isfinite(S_) and S_ > 0.0 and T_ > 0.0 and sig > 0.0
            and math.isfinite(T_) and math.isfinite(sig) and math.isfinite(r_) and math.isfinite(q_)):
        raise ValueError("compare_laws needs S > 0, T > 0, sigma > 0 and finite (non-NaN) inputs")
    n = K_.size
    F = S_ * math.exp((r_ - q_) * T_)
    DF = math.exp(-r_ * T_)
    fwd = S_ * math.exp(-q_ * T_) - K_ * DF
    w = np.where(K_ >= F, 1.0, -1.0)
    rights = np.where(w > 0.0, "call", "put")
    side = w > 0.0
    k = -(_log_moneyness(np.full(n, S_), K_) + (r_ - q_) * T_)
    s = sig * math.sqrt(T_)
    m = int(density_points)
    x = np.linspace(-8.0 * s, 8.0 * s, m)

    names = _row_names(laws)
    rows_otm, rows_iv, rows_codes, rows_dens, labels, mus, warn = [], [], [], [], [], {}, []
    for law, nm in zip(laws, names):
        res = law_price(S_, K_, T_, r_, sig, q_, rights, law=law)
        otm = np.asarray(res.price, dtype=np.float64)
        sm = _smile(otm, np.full(n, S_), K_, np.full(n, T_), np.full(n, r_), np.full(n, q_), w, False, (n,),
                    res.measure, 1e-14, {}, res.diagnostics["code"])
        mu = -float(law.log_mgf(s))
        with np.errstate(under="ignore"):
            dens = np.asarray(law.pdf((x - mu) / s), dtype=np.float64) / s
        rows_otm.append(otm)
        rows_iv.append(np.asarray(sm.iv))
        rows_codes.append(np.asarray(sm.codes))
        rows_dens.append(dens)
        labels.append(res.measure)
        mus[nm] = mu
        warn.extend(f"{nm}: {t}" for t in res.diagnostics.get("warnings", ()))
    bres = bsm.price(S_, K_, T_, r_, sig, q_, rights)
    otm_bs = np.asarray(bres.price, dtype=np.float64)
    law_labels = tuple(labels)
    if include_bs:
        sm = _smile(otm_bs, np.full(n, S_), K_, np.full(n, T_), np.full(n, r_), np.full(n, q_), w, False, (n,),
                    "Q", 1e-14, {})
        rows_otm.append(otm_bs)
        rows_iv.append(np.asarray(sm.iv))
        rows_codes.append(np.asarray(sm.codes))
        with np.errstate(under="ignore"):
            rows_dens.append(np.exp(-0.5 * ((x + 0.5 * s * s) / s) ** 2) / (s * math.sqrt(2.0 * math.pi)))
        labels.append("Q")
        names = names + (_BS_NAME,)
        mus[_BS_NAME] = -0.5 * s * s
    otm_all = np.vstack(rows_otm)
    iv_all = np.vstack(rows_iv)
    call = np.where(side[None, :], otm_all, otm_all + fwd[None, :])
    put = np.where(side[None, :], otm_all - fwd[None, :], otm_all)
    d2 = otm_all - otm_bs[None, :]
    d3 = iv_all - sig
    row_labels = tuple(labels)
    diff_labels = tuple(dict.fromkeys(law_labels + ("Q",)))
    measures = {"otm_price": row_labels, "call": row_labels, "put": row_labels, "iv": row_labels,
                "codes": row_labels, "density": row_labels, "price_diff_vs_bs": diff_labels,
                "iv_diff_vs_bs": diff_labels}
    units = {"strikes": "currency", "k": "ln(K/F), dimensionless",
             "otm_price": "currency per unit of underlying", "call": "currency per unit of underlying",
             "put": "currency per unit of underlying",
             "iv": "Black-Scholes implied vol, decimal annualized (ACT/365F), per 1.00",
             "codes": "reason code", "price_diff_vs_bs": "currency per unit of underlying (law - BS, D2)",
             "iv_diff_vs_bs": "decimal annualized vol (law IV - sigma, D3)",
             "density_x": "x = ln(S_T/F), dimensionless", "density": "probability density per unit of x"}
    caption = (f"common sigma (variance-matched): every law priced at sigma = {sig:g}, Black-Scholes at the same "
               f"sigma; S {S_:g}, T {T_:g}, r {r_:g}, q {q_:g}")
    diag = {"sigma": sig, "sigma_by_law": {nm: sig for nm in names}, "forward": F, "s": s,
            "mu_by_law": mus, "law_params": {nm: dict(law.params) for nm, law in zip(names, laws)},
            "variance_matched": True, "caption": caption,
            "code_counts": {nm: _code_counts(c) for nm, c in zip(names, rows_codes)}}
    if warn:
        diag["warnings"] = tuple(warn)
    return LawComparison(
        strikes=_ro_array(K_), k=_ro_array(k), law_names=tuple(names), otm_price=_ro_array(otm_all),
        call=_ro_array(call), put=_ro_array(put), iv=_ro_array(iv_all),
        codes=_ro_array(np.vstack(rows_codes)), price_diff_vs_bs=_ro_array(d2), iv_diff_vs_bs=_ro_array(d3),
        density_x=_ro_array(x), density=_ro_array(np.vstack(rows_dens)), measures=_ro_map(measures),
        units=_ro_map(units), diagnostics=_ro_map(diag))
