"""European option prices under a variance-matched standardized terminal law (Track D law pricer).

Purpose
    Price European calls and puts when the terminal log price is X = ln(S_T/F) = μ + sZ, Z a standardized
    shape law (``dlab.distributions.laws``), s = σ√T and μ = −ln M_Z(s) the martingale correction, so that
    E e^X = 1 (the forward is matched for every law) and Var X = s² (the variance is matched: laws are
    compared at a common σ). The price is a Q-model price under an *assumed* terminal law, labelled
    "Q-model:law:<name>", even when the shape was estimated under P (contract DL6).

API
    law_price(S, K, T, r, sigma, q=0.0, right="call", *, law, greeks=False, method="auto",
              nodes_per_panel=32, panel_width=0.5, tail_abs=1e-16, tail_rel=1e-13,
              shape_provenance=None) -> PricingResult
    law_pricer_spec(law, *, sigma) -> exposure.PricerSpec          [X] callable spec for books
    price_european(law, option, market, *, greeks=False, method="auto") -> PricingResult   [X] wrapper

Equations (contract DL4; F = S e^{(r−q)T}, DF = e^{−rT}, k = ln(K/F), z_k = (k − μ)/s)
    OTM side (call if K ≥ F, else put), payoff form with ``expm1`` (no cancellation):
        call = DF·K·∫_{z_k}^{z_hi} expm1(s(z − z_k)) f_Z(z) dz,
        put  = DF·K·∫_{z_lo}^{z_k} −expm1(s(z − z_k)) f_Z(z) dz;
    the other side by parity C − P = DF(F − K) (never the deep OTM side from parity).
    Quadrature: deterministic composite Gauss-Legendre, ``nodes_per_panel`` nodes on equal panels no wider
    than ``panel_width`` (in z), breakpoints at the payoff kink z_k, the law's kinks (Laplace: 0) and the
    support ends (truncated t: ±c). Panel widths are capped by the law's own scale where it is narrower
    (truncated t: 2√(ν−2)·rescale, the distance of the density's complex poles). Mixture (R2-DIST-1): every
    component with 4·sd_n < ``panel_width`` gets its own zone [m_n ∓ R_n sd_n], R_n = max(12,
    √(2(ln(1/sd_n) + 45))), of panels ≤ 4·sd_n, evaluated in coordinates local to m_n (z − m_n formed
    exactly), so a spike of any width (σ_d → 0, or δ = 0: a comb of spikes) is resolved at a cost
    independent of sd_n; the other panels keep ``panel_width``. The rule is exact to rounding for these
    analytic integrands; it is non-adaptive, so prices are smooth in the inputs.
    Limits (ERRATA GV-22, GV-28): both the Q tail ∫ f_Z and the share-measure tail ∫ e^{μ+sz} f_Z beyond the
    truncated end are ≤ ``tail_abs``, and the price error bound (DF·F × share tail for a call, DF·K × Q tail
    for a put) is ≤ ``tail_rel`` × the OTM price. Every law supplies exact analytic tails:
        Normal: Φ̄(z), Φ̄(z − s); limits z_hi = max(s + Φ̄⁻¹(tail_abs), z_k + 12),
            z_lo = min(−Φ̄⁻¹(tail_abs), z_k − 12);
        Laplace (quadrature only on request): ½e^{−√2z}, e^{μ+(s−√2)z}/(√2(√2 − s)) (the tilted rate √2 − s,
            GV-06) and the mirrored lower tails; strike-relative widths (ln(1/tail_rel) + ln(√2/s) + 2)/(√2 − s)
            above and (ln(1/tail_rel) + ln((√2 + s)/s) + 2)/√2 below;
        truncated t: the support ends ±c (tails exactly 0);
        mixture: per-component (tilted) Gaussian tails Σ p_n Φ̄((z − m_n)/sd_n),
            Σ p̃_n Φ̄((z − m_n − s v_n)/sd_n), p̃_n = p_n e^{μ + s m_n + s² v_n/2}; limits from each component
            carrying ≤ tail_abs/N, widened to z_k ± 12·max sd_n over the components of weight ≥ 1e-6 (first
            pass); a cell whose exact tail check fails is re-integrated with the max over every component of
            weight > tail_abs/N (second pass), so the cheap pass never decides a price on its own.
    The bounds are re-evaluated after integration: a cell that violates one is NaN with code
    ``tail_bound_exceeded`` (never a plausible-looking wrong number).
    Laplace closed form (ERRATA GV-06; ``method="auto"``): β = s/√2, μ = ln(1 − β²);
        call(k ≥ μ) = DF·K·β e^{−(k−μ)/β}/(2(1 − β)),  put(k ≤ μ) = DF·K·β e^{(k−μ)/β}/(2(1 + β)),
        the other side by parity.
    Greeks (``greeks=True``; claim M6, verified): Δ_C = e^{−qT}∫_{z_k}^∞ e^{μ+sz} f_Z dz, Δ_P = Δ_C − e^{−qT};
        Γ = DF·K·f_X(k)/S² = DF·K·f_Z(z_k)/(s S²); vega (scale-vega at fixed law shape; equal for put and call)
        = DF·F·√T·∫_{z_k}^∞ e^{μ+sz}(z + μ'(s)) f_Z dz, μ'(s) = −M_Z'(s)/M_Z(s) (the ITM half by the identity
        ∫ e^{μ+sz}(z + μ') f_Z = 0 over the whole line); Laplace closed-form Δ, Γ and the β-derivative of the
        compact form. θ, ρ (q fixed), ε at fixed law shape [H], analytic from the share and Q masses of the
        same nodes (R2-DIST-2b; r and q move only F, and the k-derivative S e^{−qT} f^share − K DF f_X vanishes
        at k): with P_C = P^share(X > k), Q_C = Q(X > k) (P_P, Q_P the complements),
            ρ_C = T K DF Q_C,  ρ_P = −T K DF Q_P,  ε_C = −T S e^{−qT} P_C,  ε_P = T S e^{−qT} P_P,
            θ_C = q S e^{−qT} P_C − r K DF Q_C − vega·σ/(2T),  θ_P = r K DF Q_P − q S e^{−qT} P_P − vega·σ/(2T)
        (θ = ∂V/∂t per calendar year; the last term is ∂V/∂s·∂s/∂T, s = σ√T), ``extras["rho_b"]`` = ρ + ε.
        Laplace closed form: Q(X > k) = ½e^{−(k−μ)/β} (k ≥ μ), Q(X < k) = ½e^{(k−μ)/β} (k < μ). (Before the
        review fix these were Richardson central differences with fixed absolute steps h_r = h_q = 1e-4,
        step-dependent once s is small: ρ, ε relative error 0.22 at σ 1e-5.) Higher orders only through
        ``greeks.numerical.numerical_greeks(law_price, ..., model_kwargs={"law": law})``.
    Degenerate cells follow the lognormal policy through ``dlab.greeks.bsm`` (σ ≤ 1e-12: DF(F − K)⁺; T ≤ 1e-12:
        the payoff; S = 0: the limits; Dirac Γ NaN plus a warning, R2): off the kinks the law shape plays no
        role. At the σ = 0 forward kink (bsm's float kink band) the values are the law's one-sided σ → 0+
        limits (R2-DIST-2a; z_k = −μ/s → 0): with I_C = 1 − P(Z<0), I_P = P(Z<0) and w = ±1,
        Δ = w e^{−qT} I_w, θ = w(q S e^{−qT} − r K DF) I_w, ρ = w K T DF I_w, ε = −w S T e^{−qT} I_w, vega =
        DF·F·√T·E|Z|/2 (bsm's value × E|Z|·√(π/2)); at T = 0, S = K (σ > 0) Δ = w I_w (θ NaN, ρ = ε = 0). For a
        symmetric law I_w = ½ (bsm's half convention); bsm's kink warnings are replaced by law-specific ones
        that state P(Z<0).

Units
    Prices in currency (per unit of underlying); S, K currency; T ACT/365F years; r, q, σ decimal annualized.
    Raw-calculus Greeks (``dlab.core.result.GREEK_UNITS``); vega per 1.00 of the law σ (``vega_kind="sigma"``,
    ``diagnostics["vega_definition"]``); θ per calendar year. Display scaling only in ``dlab.greeks.units``.

Labels
    ``measure = "Q-model:law:<law.name>"``, ``model_id = "law:<law.name>"`` (contract DL6, §0.5);
    ``diagnostics["shape_provenance"]`` records where the shape came from (e.g. "P-estimated:garch11-t") when
    given. A callable ``PricerSpec`` for law rows declares ``vol_basis = "model:law:<name>:sigma"`` so the
    exposure engine never sums its σ-derivatives with ``bs_iv`` rows (L11).

Admissibility (contract DL5)
    ``InadmissibleLawError`` (a ValueError) is raised before any integration when M_Z(s) is not finite in a
    cell (raw ``StudentT`` at every s > 0; ``Laplace`` at s ≥ √2) or the law is not standardizable
    (``Cauchy``); ``.law``, ``.s_max`` and ``.n_cells`` name the law, the largest offending s and the count.

Diagnostics
    model, law, law_params, method, nodes_per_panel, panel_width, tail_abs, tail_rel, vega_definition, per-cell
    (R1) s, mu, log_mgf, log_mgf_excess (= ln M_Z(s) − s²/2), z_lo, z_hi, n_nodes, code ("ok",
    "degenerate", "nan_input", "tail_bound_exceeded"); counts n_degenerate, n_tail_bound_exceeded;
    shape_fixed_greeks (with Greeks), shape_provenance (when given); truncated t: a_pre, rescale,
    tail_mass_cut, per-cell edge_share_mass = P^share(Z ∈ [c − 1, c]) and the flag / warning
    ``truncation_sensitive`` when it exceeds 1e-3; mixture: horizon and ``law_horizon_mismatch`` (priced at
    T ≠ horizon; a flag and a warning, not an error, DL7); ``warnings`` (degenerate R2 cells, the flags).

Input policy
    ValueError for S < 0, K ≤ 0, T < 0, σ < 0, ±inf in any numeric input (D-inf), non-numeric, bool or None
    input (bools, bool arrays and lists holding a bool: contract §0.2 D-inf),
    an unknown ``right``, a ``law`` that is not a ``StandardizedLaw``, ``method`` not in {"auto", "quad",
    "closed_form"} (or "closed_form" for a law without one: only Laplace has one), a non-bool ``greeks``,
    ``nodes_per_panel`` not an int in [2, 256], ``panel_width`` not finite in (0, 10], tail tolerances not
    in (0, 1e-6], a ``shape_provenance`` that is not None or a non-empty string. NaN propagates cell by cell.
    Return shapes follow R1 (all-0-d input: Python floats; otherwise arrays of the broadcast shape, (1,)
    stays (1,)).

Tags
    [M] law pricer; [R-exact] Laplace closed form, Normal ≡ BS, mixture ≡ Merton; [H] shape-fixed θ/ρ/ε;
    [X] ``law_pricer_spec``, ``price_european``.

Sources: Phase 6 interface contract §0.3 DL4–DL7, §0.5, §4.2, §4.4; SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST
§3.8 (model, price, Greeks), §5.2, §5.3 (``price_european``), §6 A9 (x_max rule), §9.4; catalog GV.C14;
ERRATA GV-06 (Laplace closed form, tilted tail), GV-11 (mixture ≡ Merton at σ_total), GV-22 (share-measure
x_max), GV-28 (strike-relative limits, direct OTM integration), M6 (Greek formulas, verified correct); Phase 6
review findings R2-DIST-1 (narrow mixture components), R2-DIST-2 (kink limits, analytic θ/ρ/ε), R2-DIST-5
(bool inputs refused).

Limitations
    Greeks θ, ρ, ε are shape-fixed (the law's shape does not move with T, r or q; for the mixture this is not
    Merton's θ, DL7). A mixture comb of spikes (δ = 0, σ_d → 0) prices exactly, but deep OTM cells whose
    value rests on components lighter than tail_abs/N fail the relative tail check (NaN,
    ``tail_bound_exceeded``). Δ and the masses are ill-conditioned when a spike far narrower than the float
    spacing of z sits at the strike (the law is then nearly atomic there). The mixture law is one-horizon: priced at T ≠ horizon it is the
    variance-matched shape of horizon ``horizon`` (flagged). The truncated-t price depends on c (truncation
    sensitivity, spec §7.3 U9; ``edge_share_mass``). Laplace by quadrature near s → √2 needs very long
    intervals (the tilted rate √2 − s): ``method="auto"`` uses the closed form. No COS pricer, no ``cf()``,
    no NIG / VG / skew-t (contract §14). Cost grows with the interval length: about 30–60 panels per cell
    (``performance`` test: 1000 strikes in well under 1 s; the mixture evaluates N ≈ 30 components per node;
    each narrow mixture component adds about 2R_n/4 panels per cell).
"""
from __future__ import annotations

import functools
import math
from typing import Any, NamedTuple

import numpy as np
from scipy import special

from .._util.arrays import all_scalar, as_real_array, finalize
from .._util.validate import check_lognormal_inputs
from ..core.result import GreekVector, PricingResult
from ..greeks import bsm
from .laws import (
    Cauchy,
    InadmissibleLawError,
    Laplace,
    Normal,
    PoissonNormalMixture,
    StandardizedLaw,
    StudentT,
    TruncatedStudentT,
    _gl,
    _laplace_logpdf,
    _logsumexp,
    _normal_logpdf,
)

__all__ = ["law_price", "law_pricer_spec", "price_european", "METHODS", "VEGA_DEFINITION"]

#: accepted ``method`` values
METHODS: tuple[str, ...] = ("auto", "quad", "closed_form")
#: the vega definition every law-priced result states (contract DL6)
VEGA_DEFINITION = "law_sigma: d/dsigma of the variance-matched return sd at fixed law shape"

_SQRT2 = math.sqrt(2.0)
_TINY = 1e-12                       # degenerate thresholds, as dlab.greeks.bsm
_REL_WIDTH = 12.0                   # strike-relative half-width (in units of the law's tail scale)
_EDGE_WIDTH = 1.0                   # truncated-t edge band [c - 1, c]
_EDGE_WARN = 1e-3                   # truncation_sensitive threshold on edge_share_mass
_CHUNK = 262_144                    # node evaluations per chunk (times the mixture component count)
_TAIL_SLACK = 1.0 + 1e-6            # rounding slack of the absolute tail check
_TIGHT_WEIGHT = 1e-6                # mixture first pass: strike-relative width from components above this weight
_CLOSED_FORM_LAWS = (Laplace,)
_PRICEABLE = (Normal, Laplace, TruncatedStudentT, PoissonNormalMixture)


class _Cfg(NamedTuple):
    nodes: int
    width: float
    tail_abs: float
    tail_rel: float


# --------------------------------------------------------------------------------------------------- #
# input checks
# --------------------------------------------------------------------------------------------------- #
def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


def _check_law(law: Any) -> Any:
    if not isinstance(law, StandardizedLaw) or isinstance(law, type):
        raise ValueError(f"law must be a dlab.distributions.laws StandardizedLaw instance (e.g. Normal(), "
                         f"Laplace(), TruncatedStudentT(nu=4)), got {_short(law)}")
    return law


def _check_flag(value: Any, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be True or False, got {_short(value)}")
    return bool(value)


def _check_method(method: Any, law: Any) -> str:
    if not (isinstance(method, str) and method in METHODS):
        raise ValueError(f"method must be one of {METHODS}, got {_short(method)}")
    if method == "closed_form" and not isinstance(law, _CLOSED_FORM_LAWS):
        raise ValueError(f"method 'closed_form' exists only for the Laplace law; law {law.name!r} is priced "
                         "by quadrature (method 'auto' or 'quad')")
    if method == "auto":
        return "closed_form" if isinstance(law, _CLOSED_FORM_LAWS) else "quad"
    return method


def _check_cfg(nodes: Any, width: Any, tail_abs: Any, tail_rel: Any) -> _Cfg:
    if isinstance(nodes, (bool, np.bool_)) or not isinstance(nodes, (int, np.integer)) \
            or not 2 <= int(nodes) <= 256:
        raise ValueError(f"nodes_per_panel must be an int in [2, 256], got {_short(nodes)}")

    def real(x: Any, name: str, hi: float) -> float:
        if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)):
            raise ValueError(f"{name} must be a real number in (0, {hi:g}], got {_short(x)}")
        v = float(x)
        if not (math.isfinite(v) and 0.0 < v <= hi):
            raise ValueError(f"{name} must be a real number in (0, {hi:g}], got {v!r}")
        return v

    return _Cfg(int(nodes), real(width, "panel_width", 10.0), real(tail_abs, "tail_abs", 1e-6),
                real(tail_rel, "tail_rel", 1e-6))


_RIGHTS = ("call", "put")


def _right_sign(right: Any) -> np.ndarray:
    """+1 for "call", −1 for "put"; a string or an array-like of those strings."""
    if isinstance(right, str):
        if right not in _RIGHTS:
            raise ValueError(f"right must be 'call' or 'put', got {right!r}")
        return np.asarray(1.0 if right == "call" else -1.0)
    try:
        arr = np.asarray(right)
    except (TypeError, ValueError):
        arr = None
    if arr is not None and arr.size == 0:
        return np.zeros(arr.shape)
    ok = arr is not None and arr.dtype.kind in "UO" and all(
        isinstance(e, str) and e in _RIGHTS for e in arr.ravel())
    if not ok:
        raise ValueError(f"right must be 'call' or 'put' (or an array-like of those strings), got "
                         f"{_short(right)}")
    return np.where(arr == "call", 1.0, -1.0)


def _log_moneyness(S: np.ndarray, K: np.ndarray) -> np.ndarray:
    """ln(S/K) for S > 0, K > 0: log1p((S − K)/K) near the money (S − K exact), else ln S − ln K."""
    with np.errstate(divide="ignore", over="ignore", invalid="ignore", under="ignore"):
        ratio = S / K
        near = (ratio >= 0.5) & (ratio <= 2.0)
        return np.where(near, np.log1p((S - K) / K), np.log(S) - np.log(K))


# --------------------------------------------------------------------------------------------------- #
# law hooks: densities, kinks, panel caps, limits and exact tails
# --------------------------------------------------------------------------------------------------- #
def _logpdf(law: Any, z: np.ndarray) -> np.ndarray:
    if isinstance(law, Normal):
        return _normal_logpdf(z)
    if isinstance(law, Laplace):
        return _laplace_logpdf(z)
    return law._logpdf(z)


def _density(law: Any, z: np.ndarray, u: np.ndarray | None = None,
             org: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(f_Z, ln f_Z) at the nodes z. The mixture sums its components directly (one exp per component and
    node; 3x faster than log-sum-exp); a density below the float range is 0 there (ln f = −inf), which
    only drops terms smaller than 1e-308 relative to the node weights. With the local coordinates u and
    origins org (z = org + u; ``_layout``) the mixture forms z − m_n as (org − m_n) + u, exact for the
    component a fine zone is centred on, so a spike far narrower than the float spacing of z is resolved."""
    with np.errstate(under="ignore", divide="ignore"):
        if isinstance(law, PoissonNormalMixture):
            k = law._k
            lc = k.logp - np.log(k.sd) - 0.5 * math.log(2.0 * math.pi)
            if u is None:
                d = z[..., None] - k.m                               # in place: one temporary
            else:
                d = u[..., None] + (org[..., None] - k.m)
            d *= 1.0 / k.sd
            np.square(d, out=d)
            d *= -0.5
            d += lc
            np.exp(d, out=d)
            f = d.sum(axis=-1)
            return f, np.log(f)
        lf = _logpdf(law, z)
        return np.exp(lf), lf


def _kinks(law: Any) -> tuple[float, ...]:
    return (0.0,) if isinstance(law, Laplace) else ()


def _width(law: Any, width: float) -> float:
    """Coarse panel width. The mixture keeps ``width``: every component narrower than width/4 gets its
    own local zone of fine panels (``_zones``) instead of shrinking every panel (R2-DIST-1)."""
    if isinstance(law, TruncatedStudentT):
        return min(width, max(1e-3, 2.0 * math.sqrt(law.nu - 2.0) * law.rescale))
    return width


def _zones(law: Any, width: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Fine-panel zones of the narrow mixture components (4·sd_n < width): [m_n − R_n sd_n, m_n + R_n sd_n]
    with panels ≤ 4·sd_n, R_n = max(12, √(2(ln(1/sd_n) + 45))). Outside its zone a component's density is
    ≤ p_n φ(R_n)/sd_n ≤ 1e-19·p_n, so the coarse panels never see it; inside, the panel width is resolved
    for that component as for the wide ones. None for the other laws or when no component is narrow."""
    if not isinstance(law, PoissonNormalMixture):
        return None
    k = law._k
    narrow = 4.0 * k.sd < width
    if not narrow.any():
        return None
    sd = k.sd[narrow]
    half = sd * np.maximum(_REL_WIDTH, np.sqrt(2.0 * (np.log(1.0 / sd) + 45.0)))
    return k.m[narrow] - half, k.m[narrow] + half, 4.0 * sd, k.m[narrow]


def _layout(law: Any, a: np.ndarray, b: np.ndarray, width: float
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Panels of every [a_i, b_i] (a_i < b_i): ``_panels`` at the law's kinks and coarse width, plus the
    mixture's narrow-component zones (finer panels inside them). Returns the panel lower ends in local
    coordinates, widths, owning intervals and origins (panel z = origin + local; origin None = 0 for every
    panel). A zone's panels use the centre m_n of the narrowest zone containing them as origin, so their
    nodes sit exactly relative to that component even when sd_n is below the float spacing of z."""
    coarse = _width(law, width)
    zones = _zones(law, coarse)
    if zones is None:
        return (*_panels(a, b, _kinks(law), coarse), None)
    zlo, zhi, zw, zc = zones
    brk = np.unique(np.concatenate([np.asarray(_kinks(law), dtype=np.float64), zlo, zhi]))
    m = a.size
    pts = np.concatenate([a[:, None], np.clip(brk[None, :], a[:, None], b[:, None]), b[:, None]], axis=1)
    lo, hi = pts[:, :-1].ravel(), pts[:, 1:].ravel()
    own = np.repeat(np.arange(m), pts.shape[1] - 1)
    keep = hi > lo
    lo, hi, own = lo[keep], hi[keep], own[keep]
    mid = 0.5 * (lo + hi)
    wpc = np.full(lo.size, coarse)
    org = np.zeros(lo.size)
    for j in range(zlo.size):                          # pieces lie inside or outside each zone (breakpoints)
        inside = (mid > zlo[j]) & (mid < zhi[j]) & (zw[j] < wpc)
        wpc = np.where(inside, zw[j], wpc)
        org = np.where(inside, zc[j], org)
    npan = np.maximum(1, np.ceil((hi - lo) / wpc)).astype(np.int64)
    piece = np.repeat(np.arange(lo.size), npan)
    start = np.repeat(np.cumsum(npan) - npan, npan)
    j = np.arange(piece.size) - start
    h = (hi - lo) / npan                               # hi − lo exact inside a zone (Sterbenz)
    return (lo - org)[piece] + j * h[piece], h[piece], own[piece], org[piece]


def _upper_q(p: float) -> float:
    """Φ̄⁻¹(p): the z with upper normal tail p."""
    return float(-special.ndtri(p))


def _mix_weights(law: PoissonNormalMixture, s: np.ndarray, mu: np.ndarray):
    """Q and share (tilted) log weights, centres and sds of the mixture components, per cell (m, N)."""
    k = law._k
    lq = np.broadcast_to(k.logp, (s.size, k.logp.size))
    ls = k.logp[None, :] + mu[:, None] + s[:, None] * k.m[None, :] + 0.5 * s[:, None] ** 2 * k.v[None, :]
    cs = k.m[None, :] + s[:, None] * k.v[None, :]
    return lq, ls, k.m[None, :], cs, k.sd[None, :]


def _limits(law: Any, s: np.ndarray, mu: np.ndarray, zk: np.ndarray, call: np.ndarray,
            cfg: _Cfg, wide: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Integration interval [a, b] of the OTM side of each cell (a ≥ b means an empty interval).

    The mixture's strike-relative width is 12·max sd_n over the components carrying weight ≥ 1e-6
    (``wide=False``, the first pass) or more than tail_abs/N (``wide=True``, the conservative re-run of
    cells whose exact tail check failed); the other laws ignore ``wide``."""
    eps = cfg.tail_abs
    if isinstance(law, Normal):
        ze = _upper_q(eps)
        hi = np.maximum(s + ze, zk + _REL_WIDTH)
        lo = np.minimum(-ze, zk - _REL_WIDTH)
    elif isinstance(law, Laplace):
        rate = _SQRT2 - s
        lrel = math.log(1.0 / cfg.tail_rel) + 2.0
        with np.errstate(divide="ignore"):
            hi = np.maximum.reduce([(mu - np.log(eps * _SQRT2 * rate)) / rate,
                                    np.full(s.shape, -math.log(2.0 * eps) / _SQRT2),
                                    zk + (lrel + np.maximum(0.0, np.log(_SQRT2 / s))) / rate])
            lo = np.minimum.reduce([(np.log(eps * _SQRT2 * (_SQRT2 + s)) - mu) / (_SQRT2 + s),
                                    np.full(s.shape, math.log(2.0 * eps) / _SQRT2),
                                    zk - (lrel + np.log((_SQRT2 + s) / s)) / _SQRT2])
    elif isinstance(law, TruncatedStudentT):
        c = law.truncation_sd
        hi = np.full(s.shape, c)
        lo = np.full(s.shape, -c)
    elif isinstance(law, PoissonNormalMixture):
        lq, ls, cq, cs, sd = _mix_weights(law, s, mu)
        n = lq.shape[1]
        cut = eps / n
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            def reach(logw: np.ndarray, centre: np.ndarray, sign: float) -> np.ndarray:
                p = np.exp(np.log(cut) - logw)                 # per-component tail allowance
                need = p < 1.0
                zq = -special.ndtri(np.where(need, p, 0.5))    # Φ̄⁻¹(cut / w_n)
                return np.where(need, centre + sign * sd * zq, np.nan)
            up = np.fmax(reach(lq, cq, 1.0), reach(ls, cs, 1.0))
            dn = np.fmin(reach(lq, cq, -1.0), reach(ls, cs, -1.0))
            floor = math.log(cut) if wide else math.log(_TIGHT_WEIGHT)
            relevant = (lq > floor) | (ls > floor)
            sd_rel = np.max(np.where(relevant, sd, 0.0), axis=1)
            hi = np.fmax(np.max(np.where(np.isnan(up), -np.inf, up), axis=1), zk + _REL_WIDTH * sd_rel)
            lo = np.fmin(np.min(np.where(np.isnan(dn), np.inf, dn), axis=1), zk - _REL_WIDTH * sd_rel)
    else:                                                       # pragma: no cover - guarded by _check
        raise ValueError(f"law {law.name!r} supplies no analytic tail bound")
    a = np.where(call, np.maximum(zk, lo), lo)
    b = np.where(call, hi, np.minimum(zk, hi))
    return a, b


def _tails(law: Any, s: np.ndarray, mu: np.ndarray, a: np.ndarray, b: np.ndarray,
           call: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact (Q tail, share tail) beyond the truncated end: b for a call, a for a put."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        if isinstance(law, Normal):
            q = np.where(call, special.ndtr(-b), special.ndtr(a))
            sh = np.where(call, special.ndtr(-(b - s)), special.ndtr(a - s))
        elif isinstance(law, Laplace):
            q = np.where(call, 0.5 * np.exp(-_SQRT2 * b), 0.5 * np.exp(_SQRT2 * a))
            sh = np.where(call, np.exp(mu + (s - _SQRT2) * b) / (_SQRT2 * (_SQRT2 - s)),
                          np.exp(mu + (s + _SQRT2) * a) / (_SQRT2 * (_SQRT2 + s)))
        elif isinstance(law, TruncatedStudentT):
            q = np.zeros(s.shape)
            sh = np.zeros(s.shape)
        else:
            lq, ls, cq, cs, sd = _mix_weights(law, s, mu)
            zq_up = special.log_ndtr((cq - b[:, None]) / sd)
            zs_up = special.log_ndtr((cs - b[:, None]) / sd)
            zq_dn = special.log_ndtr((a[:, None] - cq) / sd)
            zs_dn = special.log_ndtr((a[:, None] - cs) / sd)
            q = np.exp(np.where(call, _logsumexp(lq + zq_up), _logsumexp(lq + zq_dn)))
            sh = np.exp(np.where(call, _logsumexp(ls + zs_up), _logsumexp(ls + zs_dn)))
    return q, sh


# --------------------------------------------------------------------------------------------------- #
# composite Gauss-Legendre machinery
# --------------------------------------------------------------------------------------------------- #
def _panels(a: np.ndarray, b: np.ndarray, kinks: tuple[float, ...], width: float
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Equal panels (≤ width) on each [a_i, b_i] (a_i < b_i), split at the kinks inside. Returns the panel
    lower ends, widths and owning interval indices (1-D)."""
    lo, hi, own = a.copy(), b.copy(), np.arange(a.size)
    for kk in kinks:
        split = (lo < kk) & (kk < hi)
        if split.any():
            lo2, hi2, own2 = np.full(split.sum(), kk), hi[split], own[split]
            hi = np.where(split, kk, hi)
            lo, hi, own = np.concatenate([lo, lo2]), np.concatenate([hi, hi2]), np.concatenate([own, own2])
    npan = np.maximum(1, np.ceil((hi - lo) / width)).astype(np.int64)
    piece = np.repeat(np.arange(lo.size), npan)
    start = np.repeat(np.cumsum(npan) - npan, npan)
    j = np.arange(piece.size) - start
    h = (hi - lo) / npan
    return lo[piece] + j * h[piece], h[piece], own[piece]


def _integrate(law: Any, s: np.ndarray, mu: np.ndarray, mup: np.ndarray, zk: np.ndarray, a: np.ndarray,
               b: np.ndarray, call: np.ndarray, cfg: _Cfg, greeks: bool) -> dict[str, np.ndarray]:
    """Per-cell payoff integral I (price = DF·K·I) on [a, b]; with ``greeks`` also the share mass J =
    ∫ e^{μ+sz} f_Z, the Q mass Qm = ∫ f_Z and the vega integral V = ∫ e^{μ+sz}(z + μ') f_Z on the same
    nodes; node counts."""
    m = s.size
    out = {"I": np.zeros(m), "J": np.zeros(m), "Qm": np.zeros(m), "V": np.zeros(m),
           "n_nodes": np.zeros(m, dtype=np.int64)}
    live = np.flatnonzero(a < b)
    if live.size == 0:
        return out
    plo, ph, own, porg = _layout(law, a[live], b[live], cfg.width)
    cell = live[own]
    xg, wg = _gl(cfg.nodes)
    ncomp = law._k.n.size if isinstance(law, PoissonNormalMixture) else 1
    step = max(1, _CHUNK // (cfg.nodes * ncomp))
    for c0 in range(0, plo.size, step):
        sl = slice(c0, c0 + step)
        ci = cell[sl]
        u = plo[sl, None] + 0.5 * ph[sl, None] * (xg + 1.0)
        w = 0.5 * ph[sl, None] * wg
        if porg is None:
            z = u
            f, lf = _density(law, z)
        else:
            oc = porg[sl, None]
            z = oc + u
            f, lf = _density(law, z, u, oc)
        sc, zkc = s[ci, None], zk[ci, None]
        arg = sc * (z - zkc)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            big = np.exp(arg + lf) - f
            g = np.where(call[ci, None], np.where(arg < 1.0, np.expm1(arg) * f, big), -np.expm1(arg) * f)
        out["I"] += np.bincount(ci, weights=np.sum(g * w, axis=1), minlength=m)
        if greeks:
            with np.errstate(over="ignore", under="ignore"):
                e = np.exp(mu[ci, None] + sc * z + lf) * w
            out["J"] += np.bincount(ci, weights=np.sum(e, axis=1), minlength=m)
            out["Qm"] += np.bincount(ci, weights=np.sum(f * w, axis=1), minlength=m)
            out["V"] += np.bincount(ci, weights=np.sum(e * (z + mup[ci, None]), axis=1), minlength=m)
    out["n_nodes"] = np.bincount(cell, minlength=m) * cfg.nodes
    return out


def _direct_price(law: Any, S: Any, K: Any, T: Any, r: Any, sigma: Any, q: Any = 0.0, right: str = "call",
                  *, nodes_per_panel: int = 32, panel_width: float = 0.5, tail_abs: float = 1e-16,
                  tail_rel: float = 1e-13) -> np.ndarray:
    """``right`` priced by its own payoff integral at every strike, in the money too (no parity), on the
    pricer's limits and nodes (test support for the T0 parity invariant; live cells, 1-D arrays)."""
    cfg = _check_cfg(nodes_per_panel, panel_width, tail_abs, tail_rel)
    arrs = np.broadcast_arrays(*(np.atleast_1d(np.asarray(x, dtype=np.float64)) for x in (S, K, T, r, sigma, q)))
    S, K, T, r, sig, q = (np.array(a).reshape(-1) for a in arrs)
    s = sig * np.sqrt(T)
    DF = np.exp(-r * T)
    k = -(_log_moneyness(S, K) + (r - q) * T)
    mu = -np.asarray(law.log_mgf(s), dtype=np.float64)
    zk = (k - mu) / s
    call = np.full(S.shape, _right_sign(right) > 0.0)
    a, b = _limits(law, s, mu, zk, call, cfg)
    res = _integrate(law, s, mu, np.zeros(S.shape), zk, a, b, call, cfg, False)
    return DF * K * res["I"]


def _quad_moments(law: Any, s: Any, *, nodes_per_panel: int = 32, panel_width: float = 0.5,
                  tail_abs: float = 1e-16, tail_rel: float = 1e-13) -> tuple[np.ndarray, np.ndarray]:
    """(∫ f_Z − 1, ∫ e^{μ+sz} f_Z − 1) over the pricer's full range [z_lo, z_hi] (z_k = 0) on the pricer's
    nodes: the martingale and normalization check of the quadrature (test support; contract §4.4 T0)."""
    cfg = _check_cfg(nodes_per_panel, panel_width, tail_abs, tail_rel)
    s = np.atleast_1d(np.asarray(s, dtype=np.float64))
    mu = -np.asarray(law.log_mgf(s), dtype=np.float64)
    zk = np.zeros(s.shape)
    lo, _ = _limits(law, s, mu, zk, np.zeros(s.shape, dtype=bool), cfg)
    _, hi = _limits(law, s, mu, zk, np.ones(s.shape, dtype=bool), cfg)
    plo, ph, cell, porg = _layout(law, lo, hi, cfg.width)
    xg, wg = _gl(cfg.nodes)
    u = plo[:, None] + 0.5 * ph[:, None] * (xg + 1.0)
    w = 0.5 * ph[:, None] * wg
    with np.errstate(under="ignore", over="ignore", divide="ignore"):
        if porg is None:
            z = u
            lf = _logpdf(law, z)
        else:
            z = porg[:, None] + u
            lf = _density(law, z, u, porg[:, None])[1]
        mass = np.bincount(cell, weights=np.sum(np.exp(lf) * w, axis=1), minlength=s.size)
        share = np.bincount(cell, weights=np.sum(np.exp(mu[cell, None] + s[cell, None] * z + lf) * w, axis=1),
                            minlength=s.size)
    return mass - 1.0, share - 1.0


# --------------------------------------------------------------------------------------------------- #
# live cells
# --------------------------------------------------------------------------------------------------- #
def _laplace_closed(s, k, DF, K, eq, T, greeks):
    """Laplace closed form (GV-06): the price of the side computed directly, the side flag (k ≥ μ: call),
    μ, and with ``greeks`` the share masses and scale-vega."""
    beta = s / _SQRT2
    mu = np.log1p(-beta * beta)
    side = k >= mu
    d = k - mu
    with np.errstate(over="ignore", under="ignore"):
        callv = DF * K * beta * np.exp(-d / beta) / (2.0 * (1.0 - beta))
        putv = DF * K * beta * np.exp(d / beta) / (2.0 * (1.0 + beta))
    otm = np.where(side, callv, putv)
    out = {"otm": otm, "side": side, "mu": mu}
    if greeks:
        with np.errstate(over="ignore", under="ignore"):
            above = np.exp(k - d / beta) / (2.0 * (1.0 - beta))           # share mass above k (k ≥ μ)
            below = np.exp(k + d / beta) / (2.0 * (1.0 + beta))           # share mass below k (k < μ)
            dlog_c = 1.0 / beta + d / beta ** 2 - 2.0 / (1.0 - beta * beta) + 1.0 / (1.0 - beta)
            dlog_p = 1.0 / beta - d / beta ** 2 + 2.0 / (1.0 - beta * beta) - 1.0 / (1.0 + beta)
            vega = otm * np.where(side, dlog_c, dlog_p) * np.sqrt(0.5 * T)
            fx = np.exp(-np.abs(d) / beta) / (2.0 * beta)
            qtail = 0.5 * np.exp(-np.abs(d) / beta)                       # Q mass of the OTM side
        out.update(share_c=np.where(side, above, 1.0 - below), share_p=np.where(side, 1.0 - above, below),
                   q_c=np.where(side, qtail, 1.0 - qtail), q_p=np.where(side, 1.0 - qtail, qtail),
                   vega=vega, fx=fx)
    return out


def _price_live(law: Any, method: str, S, K, T, r, sig, q, w, cfg: _Cfg, greeks: bool,
                diag: bool) -> dict[str, np.ndarray]:
    """Price (and Greeks Δ, Γ, vega) of live cells (1-D, s > 0, S > 0)."""
    sqT = np.sqrt(T)
    s = sig * sqT
    with np.errstate(over="ignore", under="ignore"):
        F = S * np.exp((r - q) * T)
        DF = np.exp(-r * T)
        eq = np.exp(-q * T)
    k = -(_log_moneyness(S, K) + (r - q) * T)
    lm = np.asarray(law.log_mgf(s), dtype=np.float64)
    mu = -lm
    zk = (k - mu) / s
    m = S.size
    code = np.full(m, "ok", dtype="<U20")
    a = b = np.full(m, np.nan)
    n_nodes = np.zeros(m, dtype=np.int64)
    if method == "closed_form":
        cf = _laplace_closed(s, k, DF, K, eq, T, greeks)
        otm, side = cf["otm"], cf["side"]
    else:
        side = k >= 0.0
        mup = -np.asarray(law._dlog_mgf(s), dtype=np.float64) if greeks else np.zeros(m)

        def run(idx: np.ndarray, wide: bool):
            sl = (s[idx], mu[idx], zk[idx], side[idx])
            aa, bb = _limits(law, sl[0], sl[1], sl[2], sl[3], cfg, wide)
            rr = _integrate(law, sl[0], sl[1], mup[idx], sl[2], aa, bb, sl[3], cfg, greeks)
            oo = DF[idx] * K[idx] * rr["I"]
            qt, sh = _tails(law, sl[0], sl[1], aa, bb, sl[3])
            with np.errstate(over="ignore", invalid="ignore"):
                bound = np.where(sl[3], DF[idx] * F[idx] * sh, DF[idx] * K[idx] * qt)
                lim = cfg.tail_abs * _TAIL_SLACK          # limits are built to meet tail_abs exactly
                bb_bad = (qt > lim) | (sh > lim) | ~(bound <= cfg.tail_rel * oo)
            return aa, bb, rr, oo, bb_bad

        every = np.arange(m)
        tight = isinstance(law, PoissonNormalMixture)
        a, b, res, otm, bad = run(every, not tight)
        if tight and bad.any():                          # conservative width for the failing cells
            redo = np.flatnonzero(bad)
            a2, b2, res2, otm2, bad2 = run(redo, True)
            a, b, otm, bad = a.copy(), b.copy(), otm.copy(), bad.copy()
            a[redo], b[redo], otm[redo], bad[redo] = a2, b2, otm2, bad2
            for key in res:
                res[key] = res[key].copy()
                res[key][redo] = res2[key]
        n_nodes = res["n_nodes"]
        code[bad] = "tail_bound_exceeded"
        otm = np.where(bad, np.nan, otm)
    fwd = S * eq - K * DF                                               # DF (F - K)
    call = np.where(side, otm, otm + fwd)
    put = np.where(side, otm - fwd, otm)
    out = {"price": np.where(w > 0.0, call, put), "code": code}
    if diag:
        out.update(s=s, mu=mu, log_mgf=lm, z_lo=a, z_hi=b, n_nodes=n_nodes)
    if greeks:
        if method == "closed_form":
            pc, pp = cf["share_c"], cf["share_p"]              # P^share(X > k), P^share(X < k)
            qc, qp = cf["q_c"], cf["q_p"]                      # Q(X > k), Q(X < k)
            vega = cf["vega"]
            gamma = DF * K * cf["fx"] / (S * S)
        else:
            J, Qm = res["J"], res["Qm"]                        # masses of the OTM side
            pc, pp = np.where(side, J, 1.0 - J), np.where(side, 1.0 - J, J)
            qc, qp = np.where(side, Qm, 1.0 - Qm), np.where(side, 1.0 - Qm, Qm)
            vega = DF * F * sqT * np.where(side, res["V"], -res["V"])
            with np.errstate(under="ignore"):
                gamma = DF * K * np.exp(_logpdf(law, zk)) / (s * S * S)
        call = w > 0.0
        Seq, KDF = S * eq, K * DF
        decay = vega * sig / (2.0 * T)                         # ∂V/∂s · ∂s/∂T (s = σ√T)
        nan = np.isnan(otm)
        greek = {
            "delta": np.where(call, eq * pc, -eq * pp),
            "gamma": gamma,
            "vega": vega,
            "theta": np.where(call, q * Seq * pc - r * KDF * qc, r * KDF * qp - q * Seq * pp) - decay,
            "rho": np.where(call, T * KDF * qc, -T * KDF * qp),
            "epsilon": np.where(call, -T * Seq * pc, T * Seq * pp),
        }
        for f, v in greek.items():
            out[f] = np.where(nan, np.nan, v)
    return out


def _edge_share_mass(law: TruncatedStudentT, s: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """P^share(Z ∈ [c − 1, c]) = ∫_{c−1}^{c} e^{μ+sz} f_Z dz per cell (composite GL)."""
    c = law.truncation_sd
    lo = max(-c, c - _EDGE_WIDTH)
    xg, wg = _gl(32)
    edges = np.linspace(lo, c, 3)
    h = np.diff(edges)[:, None]
    z = (edges[:-1, None] + 0.5 * h * (xg + 1.0)).ravel()
    wz = (0.5 * h * wg).ravel()
    lf = law._logpdf(z)
    with np.errstate(over="ignore", under="ignore"):
        return np.sum(np.exp(mu[:, None] + s[:, None] * z[None, :] + lf[None, :]) * wz[None, :], axis=1)


_BSM_KINK_PREFIXES = ("sigma=0 at the forward", "T=0 at S=K")


def _law_kink_limits(law: Any, G: dict, di: np.ndarray, S, K, T, r, sig, q, w, price,
                     bwarn: list[str]) -> list[str]:
    """Replace bsm's half-convention values at the degenerate kink cells by the law's one-sided limits
    (R2-DIST-2a). At the σ = 0 forward kink z_k = −μ/s → 0 as s → 0+, so Q(X > k) and P^share(X > k) → 1 −
    P(Z<0) =: I_C (I_P = P(Z<0)): Δ = w e^{−qT} I_w, θ = w(q S e^{−qT} − r K e^{−rT}) I_w, ρ = w K T e^{−rT} I_w,
    ε = −w S T e^{−qT} I_w. At T = 0, S = K (σ > 0) z_k → 0 as T → 0+ too: Δ = w I_w (θ NaN, ρ = ε = 0 as
    bsm). bsm's kink warnings (which state the ½ convention) are replaced by law-specific ones."""
    gam = G["gamma"][di]
    dirac = np.isnan(gam) & ~np.isnan(price[di])
    if not dirac.any():
        return bwarn
    pneg = float(law.prob_negative())
    Sd, Kd, Td, rd, qd, wd = S[di], K[di], T[di], r[di], q[di], w[di]
    flat = dirac & (sig[di] <= _TINY)
    expired = dirac & ~flat
    Iw = np.where(wd > 0.0, 1.0 - pneg, pneg)
    with np.errstate(over="ignore", invalid="ignore"):
        eq, DF = np.exp(-qd * Td), np.exp(-rd * Td)
        vals = {"delta": wd * eq * Iw, "theta": wd * (qd * Sd * eq - rd * Kd * DF) * Iw,
                "rho": wd * Kd * Td * DF * Iw, "epsilon": -wd * Sd * Td * eq * Iw}
    for f, v in vals.items():
        G[f][di] = np.where(flat, v, G[f][di])
    G["delta"][di] = np.where(expired, wd * Iw, G["delta"][di])
    out = [x for x in bwarn if not x.startswith(_BSM_KINK_PREFIXES)]
    lim = (f"law {law.name!r} one-sided limits: the call side is weighted by 1 - P(Z<0) = {1.0 - pneg:.15g} "
           f"and the put side by P(Z<0) = {pneg:.15g} (1/2 only for a symmetric law)")
    if flat.any():
        out.append("sigma=0 at the forward-ATM kink (S e^{-qT} == K e^{-rT}, within rounding): gamma (a Dirac "
                   "mass) is NaN; delta, theta, rho and epsilon are the law's sigma->0+ limits, " + lim
                   + "; vega is its sigma->0+ limit e^{-rT} F sqrt(T) E|Z| / 2")
    if expired.any():
        out.append("T=0 at S=K with sigma>0: gamma (a Dirac mass) and theta diverge and are NaN; delta is the "
                   "law's T->0+ limit, " + lim + "; vega = rho = epsilon = 0")
    return out


# --------------------------------------------------------------------------------------------------- #
# public API
# --------------------------------------------------------------------------------------------------- #
#: ``as_float_array`` that also refuses bools (contract §0.2 D-inf), shared with ``greeks.bsm`` since the Phase 6
#: review (R2-DIST-5 cross-area): Python / numpy bools, bool arrays and lists or tuples holding a bool raise
#: ValueError naming the argument.
_as_real = as_real_array


def _admissibility(law: Any, s: np.ndarray, known: np.ndarray) -> None:
    """DL5: raise before any integration when M_Z(s) is not finite in a cell or the law is not
    standardizable. ``known``: cells whose inputs are not NaN."""
    if not bool(getattr(law, "standardized", False)):
        n = int(np.count_nonzero(known))
        smax = float(np.max(s[known])) if n else math.nan
        raise InadmissibleLawError(
            f"law {law.name!r} is not standardizable (no finite variance): it cannot be variance-matched "
            f"to sigma; {n} cell(s), largest s = sigma*sqrt(T) = {smax:.6g}", law=law.name, s_max=smax,
            n_cells=n)
    with np.errstate(over="ignore", invalid="ignore"):
        lm = np.asarray(law.log_mgf(np.where(known, s, 0.0)), dtype=np.float64)
    bad = known & ~np.isfinite(lm)
    if bad.any():
        raise InadmissibleLawError(law=law.name, s_max=float(np.max(s[bad])), n_cells=int(bad.sum()))


def law_price(S, K, T, r, sigma, q=0.0, right="call", *, law, greeks=False, method="auto",
              nodes_per_panel=32, panel_width=0.5, tail_abs=1e-16, tail_rel=1e-13,
              shape_provenance=None) -> PricingResult:
    """European price under the variance-matched terminal law X = μ + σ√T·Z (module docstring).

    Fully broadcast over S, K, T, r, sigma, q and an array-like ``right`` (R1 shapes). Returns a
    PricingResult with measure "Q-model:law:<law.name>" and model_id "law:<law.name>"; raw Greeks with
    ``greeks=True`` (Δ, Γ, scale-vega analytic; θ, ρ, ε shape-fixed, analytic from the node masses;
    extras["rho_b"]).
    Raises ``InadmissibleLawError`` before any integration for an inadmissible law / cell (DL5).
    ``shape_provenance`` (keyword-only, optional) is recorded in the diagnostics.
    """
    law = _check_law(law)
    want = _check_flag(greeks, "greeks")
    meth = _check_method(method, law)
    cfg = _check_cfg(nodes_per_panel, panel_width, tail_abs, tail_rel)
    if shape_provenance is not None and not (isinstance(shape_provenance, str) and shape_provenance.strip()):
        raise ValueError(f"shape_provenance must be None or a non-empty string, got {_short(shape_provenance)}")
    scalar = all_scalar(S, K, T, r, sigma, q, right)
    w = _right_sign(right)
    S, K, T, r, sigma, q = (_as_real(x, n) for x, n in
                            ((S, "S"), (K, "K"), (T, "T"), (r, "r"), (sigma, "sigma"), (q, "q")))
    check_lognormal_inputs(S=S, K=K, T=T, sigma=sigma, r=r, q=q)
    try:
        arrs = np.broadcast_arrays(S, K, T, r, sigma, q, w)
    except ValueError:
        raise ValueError("S, K, T, r, sigma, q and right do not broadcast to one shape") from None
    shape = arrs[0].shape
    S, K, T, r, sig, q, w = (np.array(a, dtype=np.float64).ravel() for a in arrs)
    n = S.size
    nan = np.isnan(S) | np.isnan(K) | np.isnan(T) | np.isnan(r) | np.isnan(sig) | np.isnan(q)
    known = ~nan
    with np.errstate(invalid="ignore", over="ignore"):
        s_all = np.where(known, sig * np.sqrt(np.where(known, T, 0.0)), np.nan)
    _admissibility(law, s_all, known)

    degenerate = known & ((sig <= _TINY) | (T <= _TINY) | (S == 0.0))
    live = known & ~degenerate
    price = np.full(n, np.nan)
    code = np.where(nan, "nan_input", np.where(degenerate, "degenerate", "ok")).astype("<U20")
    per_cell = {key: np.full(n, np.nan) for key in ("s", "mu", "log_mgf", "z_lo", "z_hi")}
    n_nodes = np.zeros(n, dtype=np.int64)
    G = {f: np.full(n, np.nan) for f in ("delta", "gamma", "vega", "theta", "rho", "epsilon")} if want else {}
    warnings: list[str] = []

    li = np.flatnonzero(live)
    if li.size and not isinstance(law, _PRICEABLE):
        raise ValueError(f"law {law.name!r} supplies no analytic tail bound: the law pricer integrates "
                         f"{tuple(c.__name__ for c in _PRICEABLE)} (deterministic cells excepted)")
    if li.size:
        res = _price_live(law, meth, S[li], K[li], T[li], r[li], sig[li], q[li], w[li], cfg, want, True)
        price[li] = res["price"]
        code[li] = res["code"]
        for key in per_cell:
            per_cell[key][li] = res[key]
        n_nodes[li] = res["n_nodes"]
        if want:
            for f in G:
                G[f][li] = res[f]
    di = np.flatnonzero(degenerate)
    if di.size:
        rights = np.where(w[di] > 0.0, "call", "put")
        bres = bsm.price(S[di], K[di], T[di], r[di], sig[di], q[di], rights, want)
        price[di] = np.asarray(bres.price, dtype=np.float64)
        with np.errstate(invalid="ignore", over="ignore"):
            per_cell["s"][di] = s_all[di]
        bwarn = [str(x) for x in (bres.diagnostics or {}).get("warnings", ()) or ()]
        if want:
            for f in G:
                G[f][di] = np.asarray(getattr(bres.greeks, f), dtype=np.float64)
            ea = law.mean_abs()
            if math.isfinite(ea):            # one-sided kink vega: DF F sqrt(T) E|Z| / 2
                G["vega"][di] = G["vega"][di] * (ea * math.sqrt(0.5 * math.pi))
            bwarn = _law_kink_limits(law, G, di, S, K, T, r, sig, q, w, price, bwarn)
        warnings.extend(bwarn)

    with np.errstate(invalid="ignore"):
        excess = per_cell["log_mgf"] - 0.5 * per_cell["s"] ** 2
    n_bad = int(np.count_nonzero(code == "tail_bound_exceeded"))
    if n_bad:
        warnings.append(f"tail_bound_exceeded: {n_bad} cell(s) whose analytic tail bound exceeds tail_abs / "
                        "tail_rel x the OTM price are NaN")
    rs = (lambda a: a.reshape(shape)) if not scalar else (lambda a: a)
    diag: dict[str, Any] = {
        "model": f"law:{law.name}", "law": law.name, "law_params": dict(law.params), "method": meth,
        "nodes_per_panel": cfg.nodes, "panel_width": cfg.width, "tail_abs": cfg.tail_abs,
        "tail_rel": cfg.tail_rel, "vega_definition": VEGA_DEFINITION,
        "s": rs(per_cell["s"]), "mu": rs(per_cell["mu"]), "log_mgf": rs(per_cell["log_mgf"]),
        "log_mgf_excess": rs(excess), "z_lo": rs(per_cell["z_lo"]), "z_hi": rs(per_cell["z_hi"]),
        "n_nodes": rs(n_nodes), "code": rs(code), "n_degenerate": int(degenerate.sum()),
        "n_tail_bound_exceeded": n_bad,
    }
    keys = ["s", "mu", "log_mgf", "log_mgf_excess", "z_lo", "z_hi", "n_nodes", "code"]
    if want:
        diag["shape_fixed_greeks"] = True
    if shape_provenance is not None:
        diag["shape_provenance"] = shape_provenance
    if isinstance(law, TruncatedStudentT):
        edge = np.full(n, np.nan)
        if li.size:
            edge[li] = _edge_share_mass(law, per_cell["s"][li], per_cell["mu"][li])
        diag.update(a_pre=law.a_pre, rescale=law.rescale, tail_mass_cut=law.tail_mass_cut,
                    edge_share_mass=rs(edge))
        keys.append("edge_share_mass")
        sensitive = bool(np.any(edge[li] > _EDGE_WARN)) if li.size else False
        diag["truncation_sensitive"] = sensitive
        if sensitive:
            warnings.append(f"truncation_sensitive: the share measure puts more than {_EDGE_WARN:g} of its "
                            f"mass within one sd of the truncation c = {law.truncation_sd:g} (max edge_share_mass "
                            f"{float(np.max(edge[li])):.3g}); the price depends on c (spec U9)")
    if isinstance(law, PoissonNormalMixture):
        tol = 1e-12 * law.horizon
        mismatch = bool(np.any(known & (np.abs(T - law.horizon) > tol)))
        diag.update(horizon=law.horizon, law_horizon_mismatch=mismatch)
        if mismatch:
            warnings.append(f"law_horizon_mismatch: the mixture is the Merton terminal law at horizon "
                            f"{law.horizon:g} but some cells are priced at another T (a variance-matched "
                            "shape, not the Merton price at that T)")
    if warnings:
        diag["warnings"] = warnings
    gv = None
    if want:
        G = {f: v.reshape(shape) for f, v in G.items()}
        gv = GreekVector(G["delta"], G["gamma"], G["vega"], G["theta"], G["rho"],
                         extras={"rho_b": G["rho"] + G["epsilon"]}, epsilon=G["epsilon"], vega_kind="sigma")
    res_out = PricingResult(price.reshape(shape), gv, diagnostics=diag, measure=f"Q-model:law:{law.name}",
                            model_id=f"law:{law.name}")
    return finalize(res_out, scalar, shape=None if scalar else shape, diagnostics_keys=tuple(keys))


def law_pricer_spec(law: Any, *, sigma: Any):
    """[X] A callable ``dlab.exposure.PricerSpec`` that prices book rows with ``law_price`` bound to ``law``:
    model_id "law:<name>", measure "Q-model:law:<name>", vega_kind "sigma",
    vol_basis "model:law:<name>:sigma" (never summed with ``bs_iv`` rows, L11) and params {"sigma": sigma}
    (the law σ is the row's vol state). Greeks are taken by ``numerical_greeks`` through the callable."""
    from ..exposure.pricing import PricerSpec

    law = _check_law(law)
    return PricerSpec(model=functools.partial(law_price, law=law), params={"sigma": sigma},
                      model_id=f"law:{law.name}", measure=f"Q-model:law:{law.name}", vega_kind="sigma",
                      vol_basis=f"model:law:{law.name}:sigma")


def price_european(law: Any, option: Any, market: Any, *, greeks: bool = False,
                   method: str = "auto") -> PricingResult:
    """[X] Object wrapper (spec §5.3): ``law_price(market.spot, option.strike, option.expiry, market.rate,
    market.sigma, market.div_yield, option.right, law=law, ...)``. European options only; ``market.sigma``
    is required (the law σ)."""
    from ..core.instruments import Option
    from ..core.market import Market

    if not isinstance(option, Option):
        raise ValueError(f"option must be a dlab.core.Option, got {_short(option)}")
    if not isinstance(market, Market):
        raise ValueError(f"market must be a dlab.core.Market, got {_short(market)}")
    if option.style != "european":
        raise ValueError(f"option.style must be 'european' for the law pricer, got {option.style!r}")
    if market.sigma is None:
        raise ValueError("market.sigma is required: it is the law sigma (the variance-matched return sd)")
    return law_price(market.spot, option.strike, option.expiry, market.rate, market.sigma, market.div_yield,
                     option.right, law=law, greeks=greeks, method=method)
