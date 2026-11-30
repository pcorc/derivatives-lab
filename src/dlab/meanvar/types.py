"""Mean-variance types: validated inputs, portfolio statistics and frontier / geometry results [R-exact] [M].

Purpose
    The typed containers of ``dlab.meanvar`` (catalog MK.C01; Phase 8 contract §4.1, MV1, MV2, MV6):

    * ``MeanVarInputs`` — the validated (μ, Σ) pair of a Markowitz (1952) problem with an ``assets`` tuple, the
      periodicity of the input, its measure label and (optionally) the (T, N) simple-return panel it was estimated
      from. Built by ``from_returns`` (sample moments of a (T, N) panel; ``estimators``) or ``from_moments``
      (a precomputed μ and Σ from any estimator, e.g. ``econometrics.ewma_cov(...).value[-1]``).
    * ``PortfolioStats`` (``portfolio.portfolio_stats``), ``FrontierPoint`` / ``FrontierResult`` (``solvers``,
      ``frontier``), ``AnalyticFrontier`` / ``TwoAssetResult`` (``analytic``) and ``GeometryResult``
      (``geometry``).
    * ``STATUSES`` — the solver status vocabulary (MV3): "converged" (raw SLSQP point that passes the KKT check),
      "polished" (exact KKT solve on the identified support), "retried" (a retry from a fresh start was needed and
      the raw point passes the KKT check), "failed" (weights NaN), "endpoint" (the analytic E = max μ / E = min μ
      endpoint, MK-25).

Equations
    Validation (MV2): Σ symmetric to 1e-12·max|Σ| (then (Σ + Σ')/2 exactly, as ``econometrics.sample_cov``);
    positive semi-definite to λ_min ≥ −1e-12·max|λ| (eigvalsh). Diagnostics: λ_min, λ_max, cond = λ_max/λ_min
    (inf when singular), rank (``numpy.linalg.matrix_rank`` rule on the eigenvalues).

Units
    μ and E decimal return per input period (``periodicity`` names it; no implicit annualization, MK-10); Σ and V
    decimal² per period; σ decimal per √period; weights fractions of wealth (sum 1); counts dimensionless.

Measures (MV6)
    Every type carries ``"P"`` (estimates from returns) or the caller's ``"P"`` / ``"P-forecast:<model>"`` for
    supplied moments. Any other label (``"Q"``, ``"Q-model:<id>"``, ``"Q-model-free"``, ``"traded"``) raises
    ValueError naming ``measure``: mean-variance selection is a P framework.

Conventions
    Frozen, keyword-only dataclasses with ``eq=False``; arrays are read-only copies; mapping fields are read-only
    ``MappingProxyType`` copies; result scalars are Python floats. Results are outside R1 (fixed-shape arrays
    documented per field).

Sources: SPEC_markowitz_1952 §3.1, §3.3, §5.3; catalog MK.C01, MK.C02, MK.C03; Phase 8 contract §0.3 MV1–MV7, §0.5,
§4.1; ERRATA MK-01, MK-11, MK-14, MK-19, MK-22, MK-24, MK-25.

Limitations
    Pandas types of the spec are replaced by numpy arrays plus ``assets`` (deviation (4)); ``data.ReturnSeries``
    is refused (deviation (16): stack N series into a (T, N) panel). A supplied non-PSD Σ raises unless
    ``psd_policy="clip_warn"`` (deviation (17)).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .._util.arrays import as_real_array
from ..core.result import validate_measure

__all__ = [
    "STATUSES", "MeanVarInputs", "PortfolioStats", "FrontierPoint", "FrontierResult", "AnalyticFrontier",
    "TwoAssetResult", "GeometryResult",
]

#: solver status vocabulary (contract MV3)
STATUSES: tuple[str, ...] = ("converged", "polished", "retried", "failed", "endpoint")

#: relative symmetry / PSD tolerances of a supplied Σ (contract MV2)
SYM_RTOL = 1e-12
PSD_RTOL = 1e-12
PSD_POLICIES = ("raise", "clip_warn")
SURVIVORSHIP_NOTE = "universe as supplied; survivorship not checked"

EMPTY: Mapping[str, Any] = MappingProxyType({})


# --------------------------------------------------------------------------------------------- #
# small validation / freezing helpers (shared by the meanvar modules)
# --------------------------------------------------------------------------------------------- #
def _short(x: Any) -> str:
    r = repr(x)
    return r if len(r) <= 80 else r[:77] + "..."


def ro(a: Any, dtype: Any = np.float64) -> np.ndarray:
    """A read-only copy."""
    out = np.array(a, dtype=dtype, copy=True)
    out.setflags(write=False)
    return out


def freeze(x: Any) -> Any:
    """Read-only deep copy: mappings → MappingProxyType, lists / tuples → tuples, arrays → read-only copies,
    numpy scalars → Python scalars."""
    if isinstance(x, Mapping):
        return MappingProxyType({k: freeze(v) for k, v in x.items()})
    if isinstance(x, (list, tuple)):
        return tuple(freeze(v) for v in x)
    if isinstance(x, np.ndarray):
        return ro(x, x.dtype)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    return x


def real_array(x: Any, name: str, *, ndim: int | None = None, allow_nan: bool = False) -> np.ndarray:
    """A float64 copy of ``x`` (bools refused; ±inf raises naming ``name``; NaN raises unless ``allow_nan``)."""
    if isinstance(x, (str, bytes)) or x is None:
        raise ValueError(f"{name} must be real-numeric, got {_short(x)}")
    if type(x).__name__ == "ReturnSeries":
        raise ValueError(f"{name}: data.ReturnSeries is not accepted by dlab.meanvar; stack N series into a "
                         "(T, N) array of simple decimal returns (contract MV2, deviation (16))")
    a = np.array(as_real_array(x, name), dtype=np.float64, copy=True)
    if ndim is not None and a.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-D, got shape {a.shape}")
    if np.isinf(a).any():
        raise ValueError(f"{name} must not hold +-inf (D-inf), got {_short(x)}")
    if not allow_nan and np.isnan(a).any():
        raise ValueError(f"{name} must be finite (no NaN), got {_short(x)}")
    return a


def real_scalar(x: Any, name: str, *, lo: float | None = None, lo_open: bool = False,
                hi: float | None = None) -> float:
    """A finite Python float (bools, NaN and ±inf refused; optional bounds) naming ``name``."""
    if isinstance(x, (bool, np.bool_)) or isinstance(x, (str, bytes)) or x is None:
        raise ValueError(f"{name} must be a finite real number, got {_short(x)}")
    a = as_real_array(x, name)
    if a.ndim != 0:
        raise ValueError(f"{name} must be a scalar, got shape {a.shape}")
    v = float(a)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {v!r}")
    if lo is not None and (v < lo or (lo_open and v == lo)):
        raise ValueError(f"{name} must be {'>' if lo_open else '>='} {lo!r}, got {v!r}")
    if hi is not None and v > hi:
        raise ValueError(f"{name} must be <= {hi!r}, got {v!r}")
    return v


def int_scalar(x: Any, name: str, *, lo: int | None = None, hi: int | None = None) -> int:
    """A Python int (bools and floats refused) naming ``name``."""
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {_short(x)}")
    v = int(x)
    if lo is not None and v < lo:
        raise ValueError(f"{name} must be >= {lo}, got {v}")
    if hi is not None and v > hi:
        raise ValueError(f"{name} must be <= {hi}, got {v}")
    return v


def p_label(measure: Any) -> str:
    """The measure label of a mean-variance result: "P" or "P-forecast:<model>"; anything else raises naming
    ``measure`` (MV6)."""
    try:
        label = validate_measure(measure)
    except ValueError as exc:
        raise ValueError(f"measure: {exc}") from None
    if label != "P" and not label.startswith("P-forecast:"):
        raise ValueError(f"measure must be 'P' or 'P-forecast:<model>' (mean-variance selection is a P "
                         f"framework; contract MV6), got {label!r}")
    return label


def asset_names(assets: Any, n: int, name: str = "assets") -> tuple[str, ...]:
    """``assets`` as a tuple of ``n`` distinct non-empty strings; None → ("a0", …, "a{n-1}")."""
    if assets is None:
        return tuple(f"a{i}" for i in range(n))
    if isinstance(assets, (str, bytes)) or not isinstance(assets, Sequence) and not isinstance(assets, np.ndarray):
        raise ValueError(f"{name} must be a sequence of {n} distinct strings, got {_short(assets)}")
    out = tuple(assets)
    if len(out) != n or not all(isinstance(a, str) and a for a in out) or len(set(out)) != n:
        raise ValueError(f"{name} must be {n} distinct non-empty strings, got {_short(assets)}")
    return out


def symmetric_psd(sigma: Any, name: str = "sigma") -> tuple[np.ndarray, np.ndarray]:
    """(Σ symmetrized exactly, ascending eigenvalues) after the MV2 checks: finite square, symmetric to
    1e-12·max|Σ|, PSD to λ_min ≥ −1e-12·max|λ| (else ValueError naming ``name`` and ``psd_repair``)."""
    a = real_array(sigma, name)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or a.shape[0] == 0:
        raise ValueError(f"{name} must be a square (N, N) matrix with N >= 1, got shape {a.shape}")
    asym = float(np.max(np.abs(a - a.T)))
    scale = float(np.max(np.abs(a)))
    if asym > SYM_RTOL * scale:
        raise ValueError(f"{name} must be symmetric: max|{name} - {name}'| = {asym!r} exceeds {SYM_RTOL:g} x "
                         f"max|{name}| = {SYM_RTOL * scale!r}")
    s = 0.5 * (a + a.T)
    ev = np.linalg.eigvalsh(s)
    big = float(np.max(np.abs(ev)))
    if ev[0] < -PSD_RTOL * big:
        raise ValueError(f"{name} is not positive semi-definite: min eigenvalue {float(ev[0])!r} < "
                         f"-{PSD_RTOL:g} x max|eigenvalue| ({big!r}); repair it explicitly with "
                         "econometrics.psd_repair or pass psd_policy='clip_warn' (contract MV2)")
    return s, ev


def eig_diagnostics(ev: np.ndarray) -> dict[str, Any]:
    """min / max eigenvalue, rank (``matrix_rank`` rule) and cond (λmax/λmin; inf when singular)."""
    a = np.abs(ev)
    rank = int(np.count_nonzero(a > a.max() * ev.size * np.finfo(np.float64).eps)) if a.max() > 0 else 0
    cond = math.inf if rank < ev.size or not ev[0] > 0.0 else float(ev[-1] / ev[0])
    return {"min_eig": float(ev[0]), "max_eig": float(ev[-1]), "rank": rank, "cond": cond,
            "positive_definite": bool(ev[0] > 0.0 and rank == ev.size)}


def units_for(periodicity: str | None, *, sigma_is_sd: bool = False) -> Mapping[str, str]:
    """Units text of every numeric field of the meanvar types; ``sigma_is_sd`` for results whose ``sigma`` field
    is a standard deviation (PortfolioStats, FrontierPoint) rather than the covariance matrix."""
    per = f"per {periodicity} period" if periodicity else "per input period"
    sq = f"per sqrt({periodicity} period)" if periodicity else "per sqrt(input period)"
    out = {
        "mu": f"decimal expected return {per}",
        "sigma": f"decimal^2 covariance {per}",
        "returns": f"decimal simple return {per}",
        "x": "fraction of wealth (weights sum to 1)",
        "E": f"decimal expected return {per}",
        "E_target": f"decimal expected return {per}",
        "V": f"decimal^2 variance {per}",
        "sd": f"decimal standard deviation {sq}",
        "rc": f"decimal^2 risk contribution x_i (Sigma x)_i {per}",
        "pct_rc": "fraction of V (sums to 1)",
        "marginal_variance": f"decimal^2 dV/dx_i = 2 (Sigma x)_i {per}",
        "herfindahl": "dimensionless sum x_i^2",
        "effective_n_holdings": "count 1/sum x_i^2 (MK-11)",
        "diversification_ratio": "dimensionless x'sd / sqrt(V) [X post-1952]",
        "pca_risk_shares": "fraction of V per principal component (ascending eigenvalues) [X post-1952]",
        "enb": "count exp(entropy of the PCA risk shares) [X post-1952]",
        "m3": f"decimal^3 third central moment of the portfolio return {per} (1/T)",
        "skew_g1": "dimensionless biased sample skewness (scipy bias=True)",
        "skew_G1": "dimensionless adjusted sample skewness",
        "weights_sum": "fraction of wealth",
        "corners_E": f"decimal expected return {per}",
        "corners_V": f"decimal^2 variance {per}",
        "corners_x": "fraction of wealth",
        "A": f"1/(decimal^2 {per}): 1'Sigma^-1 1",
        "B": "1/decimal: 1'Sigma^-1 mu",
        "C": "dimensionless: mu'Sigma^-1 mu",
        "D": f"1/(decimal^2 {per}): AC - B^2",
        "E_gmv": f"decimal expected return {per} (unconstrained GMV, B/A)",
        "V_gmv": f"decimal^2 variance {per} (unconstrained GMV, 1/A)",
        "x_gmv": "fraction of wealth (unconstrained GMV)",
        "H": f"decimal^2 {per}: footnote-8 reduced matrix",
        "b": f"decimal^2 {per}: footnote-8 linear coefficients",
        "sigma33": f"decimal^2 {per}",
        "x_bar": "fraction of wealth (X1, X2) of the unconstrained in-plane minimizer",
        "x3_bar": "fraction of wealth",
        "E_bar": f"decimal expected return {per}",
        "V_bar": f"decimal^2 variance {per}",
        "isomean_slope": "dimensionless dX2/dX1 along an isomean line",
        "critical_direction": "fraction of wealth per unit of the multiplier (H^-1 g)",
        "eig_2H": f"decimal^2 {per}: eigenvalues of the Hessian 2H",
        "path_E": f"decimal expected return {per}",
        "path_x": "fraction of wealth (X1, X2, X3)",
        "gmv_x": "fraction of wealth (long-only GMV)",
        "si1": f"1/(decimal^2 {per}): Sigma^-1 1",
        "sim": f"1/(decimal {per}): Sigma^-1 mu",
        "kkt": "stationarity, dual_infeasibility, target: dimensionless (relative); budget, negativity: fraction "
               "of wealth; nu, V: decimal^2; gamma: decimal",
        "support": "asset indices (0-based) with x_i > w_tol",
        "corner_supports": "asset indices (0-based) of each stretch",
        "path_supports": "asset indices (0-based) of each stretch",
        "efficient": "flag", "degenerate": "flag", "tie": "flag", "inside": "flag", "riskless_short": "flag",
        "riskless_long": "flag",
    }
    if sigma_is_sd:
        out["sigma"] = f"decimal standard deviation {sq} (sqrt V)"
    return MappingProxyType(out)


def _ro_or_none(a: Any) -> np.ndarray | None:
    return None if a is None else ro(a)


# --------------------------------------------------------------------------------------------- #
# MeanVarInputs
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True, eq=False)
class MeanVarInputs:
    """Validated mean-variance inputs (catalog MK.C01; contract MV2).

    ``mu`` (N,) read-only; ``sigma`` (N, N) read-only, exactly symmetric and PSD (validated: non-finite, bools,
    shape mismatch, asymmetry > 1e-12·max|Σ| and λ_min < −1e-12·max|λ| raise ValueError naming the argument);
    ``assets`` tuple of N distinct names (default "a0" … "a{N-1}"); ``periodicity`` str or None; ``measure``
    "P" or "P-forecast:<model>" (a Q label raises naming ``measure``); ``returns`` the (T, N) simple-return panel
    or None; ``diagnostics`` (cond, min_eig, max_eig, rank, positive_definite, N, plus the factory's records:
    singular_by_size, psd_repair, kind conversion, survivorship …). Outside R1.
    """

    mu: np.ndarray
    sigma: np.ndarray
    assets: tuple[str, ...] | None = None
    periodicity: str | None = None
    measure: str = "P"
    returns: np.ndarray | None = None
    units: Mapping[str, str] = field(default_factory=lambda: EMPTY)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        put = object.__setattr__
        mu = real_array(self.mu, "mu")
        if mu.ndim != 1 or mu.size == 0:
            raise ValueError(f"mu must be a non-empty 1-D array (N,), got shape {mu.shape}")
        n = mu.size
        sig, ev = symmetric_psd(self.sigma, "sigma")
        if sig.shape != (n, n):
            raise ValueError(f"sigma must have shape ({n}, {n}) to match mu, got {sig.shape}")
        put(self, "mu", ro(mu))
        put(self, "sigma", ro(sig))
        put(self, "assets", asset_names(self.assets, n))
        if self.periodicity is not None and (not isinstance(self.periodicity, str) or not self.periodicity):
            raise ValueError(f"periodicity must be a non-empty string or None, got {_short(self.periodicity)}")
        put(self, "measure", p_label(self.measure))
        if self.returns is not None:
            r = real_array(self.returns, "returns", ndim=2)
            if r.shape[1] != n:
                raise ValueError(f"returns must have N = {n} columns, got shape {r.shape}")
            put(self, "returns", ro(r))
        put(self, "units", units_for(self.periodicity) if not self.units else MappingProxyType(dict(self.units)))
        diag = {"N": n, **eig_diagnostics(ev)}
        diag.update(dict(self.diagnostics))
        diag.setdefault("survivorship", SURVIVORSHIP_NOTE)
        put(self, "diagnostics", freeze(diag))

    @property
    def n(self) -> int:
        """Number of assets N."""
        return int(self.mu.size)

    # ------------------------------------------------------------------ factories
    @classmethod
    def from_returns(cls, returns: Any, *, assets: Any = None, kind: str = "simple", ddof: Any = 1,
                     missing: str = "raise", psd_policy: str = "raise", psd_floor: Any = None,
                     allow_large: bool = False, periodicity: str | None = None,
                     measure: str = "P") -> "MeanVarInputs":
        """Sample moments of a (T, N) return panel (catalog MK.C02; ``estimators.sample_moments``).

        ``returns`` (T, N) decimal returns (1-D input and ``data.ReturnSeries`` are refused); ``kind`` "simple"
        or "log" (log returns are converted with ``expm1`` and the conversion recorded); ``ddof`` the covariance
        divisor offset; ``missing`` "raise" (NaN rows raise naming returns) or "drop" (listwise, recorded);
        ``psd_policy`` "raise" | "clip_warn"; ``allow_large`` lifts the percent guard (max|r| > 1 raises);
        ``measure`` "P" or "P-forecast:<model>". μ = column means, Σ = ``econometrics.sample_cov``.
        """
        from .estimators import sample_moments

        mu, sigma, panel, info = sample_moments(returns, kind=kind, ddof=ddof, missing=missing,
                                                allow_large=allow_large)
        n = mu.size
        sigma, rec = _apply_psd_policy(sigma, psd_policy, psd_floor)
        diag = dict(info)
        if rec is not None:
            diag["psd_repair"] = rec
            if rec["warning"]:
                diag["warnings"] = (rec["warning"],)
        return cls(mu=mu, sigma=sigma, assets=asset_names(assets, n), periodicity=periodicity, measure=measure,
                   returns=panel, diagnostics=diag)

    @classmethod
    def from_moments(cls, mu: Any, sigma: Any, *, assets: Any = None, measure: str = "P",
                     periodicity: str | None = None, returns: Any = None, psd_policy: str = "raise",
                     psd_floor: Any = None) -> "MeanVarInputs":
        """Inputs from a supplied μ (N,) and Σ (N, N) (any estimator; e.g. ``ewma_cov(...).value[-1]``).

        ``psd_policy`` "raise" (default; a non-PSD Σ raises naming sigma, deviation (17)) or "clip_warn"
        (``econometrics.psd_repair`` eigenvalue clip to ``psd_floor`` (None → 0), the record in
        ``diagnostics["psd_repair"]`` and its warning text in ``diagnostics["warnings"]``; never
        ``warnings.warn``). ``returns`` an optional (T, N) panel kept for the S1 skewness diagnostic.
        """
        mu_a = real_array(mu, "mu")
        sig_a = real_array(sigma, "sigma")
        if psd_policy == "clip_warn":
            # symmetry / shape are checked before any repair (a repaired asymmetric input would hide an error)
            if sig_a.ndim != 2 or sig_a.shape[0] != sig_a.shape[1]:
                raise ValueError(f"sigma must be a square (N, N) matrix, got shape {sig_a.shape}")
            asym = float(np.max(np.abs(sig_a - sig_a.T))) if sig_a.size else 0.0
            if asym > SYM_RTOL * float(np.max(np.abs(sig_a))):
                raise ValueError(f"sigma must be symmetric: max|sigma - sigma'| = {asym!r}")
        sig_a, rec = _apply_psd_policy(sig_a, psd_policy, psd_floor)
        diag: dict[str, Any] = {"source": "from_moments"}
        if rec is not None:
            diag["psd_repair"] = rec
            if rec["warning"]:
                diag["warnings"] = (rec["warning"],)
        n = mu_a.size if mu_a.ndim == 1 else 0
        return cls(mu=mu_a, sigma=sig_a, assets=asset_names(assets, n) if n else assets, measure=measure,
                   periodicity=periodicity, returns=returns, diagnostics=diag)

    def align(self, assets: Any) -> "MeanVarInputs":
        """The same inputs permuted to the order ``assets`` (a permutation of ``self.assets``; anything else
        raises naming assets). μ, Σ, the panel columns and the asset names move together."""
        names = asset_names(assets, self.n)
        if set(names) != set(self.assets):
            raise ValueError(f"assets must be a permutation of {self.assets}, got {names}")
        pos = {a: i for i, a in enumerate(self.assets)}
        idx = np.array([pos[a] for a in names], dtype=np.int64)
        diag = {k: v for k, v in self.diagnostics.items()
                if k not in ("N", "min_eig", "max_eig", "rank", "cond", "positive_definite")}
        diag["aligned_from"] = self.assets
        return MeanVarInputs(mu=self.mu[idx], sigma=self.sigma[np.ix_(idx, idx)], assets=names,
                             periodicity=self.periodicity, measure=self.measure,
                             returns=None if self.returns is None else self.returns[:, idx], diagnostics=diag)

    def corr(self) -> np.ndarray:
        """Correlation matrix through ``econometrics.covariance.cov_to_corr`` (a zero variance raises)."""
        from ..econometrics.covariance import cov_to_corr

        c, _ = cov_to_corr(self.sigma)
        return ro(c)


def _apply_psd_policy(sigma: np.ndarray, policy: Any, floor: Any) -> tuple[np.ndarray, dict | None]:
    """Σ unchanged (policy "raise"; the constructor checks it) or the ``psd_repair`` clip (policy "clip_warn")
    with a plain-dict record."""
    if policy not in PSD_POLICIES:
        raise ValueError(f"psd_policy must be one of {PSD_POLICIES}, got {_short(policy)}")
    if policy == "raise":
        if floor is not None:
            raise ValueError("psd_floor applies only with psd_policy='clip_warn'")
        return sigma, None
    from ..econometrics.covariance import psd_repair

    fl = None if floor is None else real_scalar(floor, "psd_floor", lo=0.0)
    rep = psd_repair(sigma, floor=fl, policy="clip_warn")
    rec = {"policy": "clip_warn", "floor": float(rep.diagnostics["floor"]), "min_eig": rep.min_eig,
           "sum_clipped": rep.sum_clipped, "max_abs_change": rep.max_abs_change,
           "n_clipped": int(rep.diagnostics["n_clipped"]), "triggered": bool(rep.diagnostics["triggered"]),
           "warning": rep.diagnostics["warning"], "rank": rep.rank, "cond": rep.cond}
    return np.array(rep.matrix, dtype=np.float64), rec


# --------------------------------------------------------------------------------------------- #
# result types
# --------------------------------------------------------------------------------------------- #
def _seal(obj: Any, arrays: Sequence[str] = (), floats: Sequence[str] = (), optional_floats: Sequence[str] = (),
          optional_arrays: Sequence[str] = ()) -> None:
    put = object.__setattr__
    for n in arrays:
        put(obj, n, ro(getattr(obj, n)))
    for n in optional_arrays:
        put(obj, n, _ro_or_none(getattr(obj, n)))
    for n in floats:
        put(obj, n, float(getattr(obj, n)))
    for n in optional_floats:
        v = getattr(obj, n)
        put(obj, n, None if v is None else float(v))
    put(obj, "measure", p_label(obj.measure))
    put(obj, "units", MappingProxyType(dict(obj.units)))
    put(obj, "diagnostics", freeze(dict(obj.diagnostics)))


@dataclass(frozen=True, kw_only=True, eq=False)
class PortfolioStats:
    """Statistics of one weight vector (catalog MK.C06; contract MV7; ``portfolio.portfolio_stats``).

    E, V, sigma (floats); rc, pct_rc, marginal_variance (N,) read-only; herfindahl, effective_n_holdings (MK-11),
    diversification_ratio [X], enb [X] (floats; NaN with a diagnostic when undefined); pca_risk_shares [X] (N,)
    ascending eigenvalues; m3, skew_g1, skew_G1 (None without a panel, MK-22); weights_sum; measure; units;
    diagnostics. Outside R1.
    """

    x: np.ndarray
    E: float
    V: float
    sigma: float
    rc: np.ndarray
    pct_rc: np.ndarray
    marginal_variance: np.ndarray
    herfindahl: float
    effective_n_holdings: float
    diversification_ratio: float
    pca_risk_shares: np.ndarray
    enb: float
    m3: float | None = None
    skew_g1: float | None = None
    skew_G1: float | None = None
    weights_sum: float
    assets: tuple[str, ...] = ()
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: EMPTY)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("x", "rc", "pct_rc", "marginal_variance", "pca_risk_shares"),
              ("E", "V", "sigma", "herfindahl", "effective_n_holdings", "diversification_ratio", "enb",
               "weights_sum"), ("m3", "skew_g1", "skew_G1"))


@dataclass(frozen=True, kw_only=True, eq=False)
class FrontierPoint:
    """One solved mean-variance point (contract §4.1, MV3).

    ``E_target`` (None for the GMV), ``x`` (N,) read-only (NaN when ``status == "failed"``), achieved E, V,
    ``sigma`` = √V, ``support`` (indices with x_i > w_tol), ``status`` ∈ STATUSES, ``kkt`` (the
    ``solvers.kkt_residuals`` mapping), ``efficient`` (on the efficient branch E ≥ E_GMV), ``assets``,
    ``measure``, ``units``, ``diagnostics`` (attempts, polish record, optimizer messages, …). Outside R1.
    """

    E_target: float | None
    x: np.ndarray
    E: float
    V: float
    sigma: float
    support: tuple[int, ...]
    status: str
    kkt: Mapping[str, Any]
    efficient: bool
    assets: tuple[str, ...] = ()
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: EMPTY)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}, got {_short(self.status)}")
        _seal(self, ("x",), ("E", "V", "sigma"), ("E_target",))
        object.__setattr__(self, "support", tuple(int(i) for i in self.support))
        object.__setattr__(self, "efficient", bool(self.efficient))
        object.__setattr__(self, "kkt", freeze(dict(self.kkt)))
        object.__setattr__(self, "assets", tuple(self.assets))


def _json_float(v: Any) -> Any:
    v = float(v)
    return v if math.isfinite(v) else None


@dataclass(frozen=True, kw_only=True, eq=False)
class FrontierResult:
    """A long-only efficient frontier (catalog MK.C09; contract MV4).

    ``points`` tuple of FrontierPoint (ascending E_target); ``E_target``, ``E``, ``V`` (n,), ``x`` (n, N),
    ``statuses`` (n,) tuple; corners: ``corners_E`` (k,) from E_GMV to max μ, ``corners_x`` (k, N),
    ``corners_V`` (k,), ``corner_supports`` (k − 1 stretch supports); ``gmv`` and ``endpoint`` FrontierPoints;
    ``degenerate`` (equal μ: single point, footnote 9), ``tie`` (argmax μ tie, MK-13); ``method``; ``assets``;
    ``measure``; ``units``; ``diagnostics``. ``to_record()`` gives a JSON-serializable row. Outside R1.
    """

    points: tuple[FrontierPoint, ...]
    E_target: np.ndarray
    E: np.ndarray
    V: np.ndarray
    x: np.ndarray
    statuses: tuple[str, ...]
    corners_E: np.ndarray
    corners_x: np.ndarray
    corners_V: np.ndarray
    corner_supports: tuple[tuple[int, ...], ...]
    gmv: FrontierPoint
    endpoint: FrontierPoint | None
    degenerate: bool
    tie: bool
    method: str
    assets: tuple[str, ...] = ()
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: EMPTY)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("E_target", "E", "V", "x", "corners_E", "corners_x", "corners_V"))
        put = object.__setattr__
        put(self, "points", tuple(self.points))
        put(self, "statuses", tuple(str(s) for s in self.statuses))
        put(self, "corner_supports", tuple(tuple(int(i) for i in s) for s in self.corner_supports))
        put(self, "degenerate", bool(self.degenerate))
        put(self, "tie", bool(self.tie))
        put(self, "assets", tuple(self.assets))

    def to_record(self) -> dict[str, Any]:
        """A JSON-serializable row (NaN → None) with its measure label and units."""
        return {
            "type": "FrontierResult",
            "method": self.method,
            "measure": self.measure,
            "assets": list(self.assets),
            "n_points": len(self.points),
            "E_target": [_json_float(v) for v in self.E_target],
            "E": [_json_float(v) for v in self.E],
            "V": [_json_float(v) for v in self.V],
            "x": [[_json_float(v) for v in row] for row in self.x],
            "statuses": list(self.statuses),
            "corners_E": [_json_float(v) for v in self.corners_E],
            "corners_V": [_json_float(v) for v in self.corners_V],
            "corner_supports": [list(s) for s in self.corner_supports],
            "degenerate": self.degenerate,
            "tie": self.tie,
            "units": {k: self.units[k] for k in ("E", "V", "x") if k in self.units},
        }


@dataclass(frozen=True, kw_only=True, eq=False)
class AnalyticFrontier:
    """The unconstrained (long / short) frontier by Cholesky solves — "standard extension, not in the 1952 paper"
    (catalog MK.C10; ERRATA MK-01; contract MV5).

    A, B, C, D (floats); ``E_gmv`` = B/A, ``V_gmv`` = 1/A, ``x_gmv`` (N,) = Σ⁻¹1/A (the **unconstrained** GMV;
    the long-only GMV is ``frontier.gmv``); ``si1`` = Σ⁻¹1 and ``sim`` = Σ⁻¹μ (N,); ``weights(E)`` and
    ``variance(E)`` methods; ``tag``; ``measure``; ``units``; ``diagnostics`` (cond).
    """

    A: float
    B: float
    C: float
    D: float
    E_gmv: float
    V_gmv: float
    x_gmv: np.ndarray
    si1: np.ndarray
    sim: np.ndarray
    tag: str = "standard extension, not in the 1952 paper"
    assets: tuple[str, ...] = ()
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: EMPTY)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("x_gmv", "si1", "sim"), ("A", "B", "C", "D", "E_gmv", "V_gmv"))
        object.__setattr__(self, "assets", tuple(self.assets))

    def weights(self, E: Any) -> np.ndarray:
        """x(E) = λΣ⁻¹1 + γΣ⁻¹μ, λ = (C − BE)/D, γ = (AE − B)/D: (N,) for a scalar E, (n, N) for an array."""
        e = real_array(E, "E")
        lam = (self.C - self.B * e) / self.D
        gam = (self.A * e - self.B) / self.D
        out = lam[..., None] * self.si1 + gam[..., None] * self.sim
        return out

    def variance(self, E: Any) -> Any:
        """V(E) = (AE² − 2BE + C)/D (a float for a scalar E, else an array of E's shape)."""
        e = real_array(E, "E")
        v = (self.A * e * e - 2.0 * self.B * e + self.C) / self.D
        return float(v) if v.ndim == 0 else v


@dataclass(frozen=True, kw_only=True, eq=False)
class TwoAssetResult:
    """Two-asset closed forms (catalog MK.C11; ERRATA MK-02, MK-18) — standard extension.

    ``w_star_unconstrained`` = (σ₂² − ρσ₁σ₂)/(σ₁² + σ₂² − 2ρσ₁σ₂) (NaN when the denominator Var(R₁ − R₂) is 0:
    every w gives the same σ_p, ``degenerate``); ``w_long_only`` = clip(w*, 0, 1) (NaN when degenerate);
    ``V_min`` = σ₁²σ₂²(1 − ρ²)/den (the unconstrained minimum; σ₁² when degenerate); ``V_long_only``;
    ``riskless_short`` (ρ = 1 and w* outside [0, 1]: σ_p = 0 with a short sale, MK-18); ``riskless_long``
    (ρ = −1: riskless at w = σ₂/(σ₁ + σ₂)); E_star / E_long_only when μ₁, μ₂ are given (else None); ``tags``.
    """

    sigma1: float
    sigma2: float
    rho: float
    w_star_unconstrained: float
    w_long_only: float
    V_min: float
    V_long_only: float
    degenerate: bool
    riskless_short: bool
    riskless_long: bool
    E_star: float | None = None
    E_long_only: float | None = None
    tags: tuple[str, ...] = ("standard extension, not in the 1952 paper",)
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: EMPTY)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, (), ("sigma1", "sigma2", "rho", "w_star_unconstrained", "w_long_only", "V_min",
                         "V_long_only"), ("E_star", "E_long_only"))
        for n in ("degenerate", "riskless_short", "riskless_long"):
            object.__setattr__(self, n, bool(getattr(self, n)))
        object.__setattr__(self, "tags", tuple(self.tags))

    def variance(self, w: Any) -> Any:
        """σ_p²(w) = w²σ₁² + (1 − w)²σ₂² + 2w(1 − w)ρσ₁σ₂ (float for a scalar w)."""
        a = real_array(w, "w")
        s1, s2, r = self.sigma1, self.sigma2, self.rho
        v = a * a * s1 * s1 + (1.0 - a) ** 2 * s2 * s2 + 2.0 * a * (1.0 - a) * r * s1 * s2
        return float(v) if v.ndim == 0 else v


@dataclass(frozen=True, kw_only=True, eq=False)
class GeometryResult:
    """Three-asset geometry of the 1952 paper (catalog MK.C12; ERRATA MK-03, MK-04, MK-12, MK-17, MK-20).

    Footnote 8: V(X₁, X₂) = X'HX + 2b'X + σ₃₃ with ``H`` (2, 2), ``b`` (2,), ``sigma33``; ``eig_2H`` (the Hessian
    2H; MK-04 / MK-17 clarification); ``x_bar`` (2,) = −H⁻¹b, ``x3_bar``, ``inside`` (X̄ in the attainable
    triangle), ``E_bar``, ``V_bar``; ``isomean_slope`` −g₁/g₂ (NaN when μ₂ = μ₃: vertical isomeans, see
    ``diagnostics["isomean_form"]``); ``critical_direction`` H⁻¹g (g = (μ₁ − μ₃, μ₂ − μ₃)); the efficient path
    ``path_E`` (k,), ``path_x`` (k, 3) corner portfolios and ``path_supports`` (k − 1 stretches); ``regime``
    ("inside" — Fig. 2 — or "outside" — Fig. 3); ``mu`` (3,), ``sigma`` (3, 3); methods ``isomean_intercept``,
    ``critical_point`` and ``variance_at``.
    """

    mu: np.ndarray
    sigma: np.ndarray
    H: np.ndarray
    b: np.ndarray
    sigma33: float
    eig_2H: np.ndarray
    x_bar: np.ndarray
    x3_bar: float
    inside: bool
    E_bar: float
    V_bar: float
    isomean_slope: float
    critical_direction: np.ndarray
    path_E: np.ndarray
    path_x: np.ndarray
    path_supports: tuple[tuple[int, ...], ...]
    regime: str
    gmv_x: np.ndarray
    assets: tuple[str, ...] = ()
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: EMPTY)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("mu", "sigma", "H", "b", "eig_2H", "x_bar", "critical_direction", "path_E", "path_x",
                     "gmv_x"), ("sigma33", "x3_bar", "E_bar", "V_bar", "isomean_slope"))
        object.__setattr__(self, "inside", bool(self.inside))
        object.__setattr__(self, "path_supports", tuple(tuple(int(i) for i in s) for s in self.path_supports))
        object.__setattr__(self, "assets", tuple(self.assets))
        if self.regime not in ("inside", "outside"):
            raise ValueError(f"regime must be 'inside' or 'outside', got {_short(self.regime)}")

    def _g(self) -> np.ndarray:
        return np.array([self.mu[0] - self.mu[2], self.mu[1] - self.mu[2]])

    def isomean_intercept(self, E0: Any) -> Any:
        """X₂-intercept (E₀ − μ₃)/(μ₂ − μ₃) of the isomean E = E₀ (G2). When μ₂ = μ₃ the isomeans are vertical
        and this returns their X₁ position (E₀ − μ₃)/(μ₁ − μ₃) (``diagnostics["isomean_form"]``); NaN when
        μ₁ = μ₂ = μ₃ (footnote 9)."""
        e = real_array(E0, "E0")
        g = self._g()
        den = g[1] if g[1] != 0.0 else g[0]
        out = (e - self.mu[2]) / den if den != 0.0 else np.full(e.shape, np.nan)
        return float(out) if np.ndim(out) == 0 else out

    def critical_point(self, E0: Any) -> np.ndarray:
        """(X₁, X₂) minimizing V on the isomean E₀ (the critical line l, unconstrained in the plane):
        X(E₀) = X̄ + t H⁻¹g with t = (E₀ − E(X̄))/(g'H⁻¹g) (ERRATA MK-03). (2,) or (n, 2)."""
        e = real_array(E0, "E0")
        g = self._g()
        den = float(g @ self.critical_direction)
        t = (e - self.E_bar) / den if den != 0.0 else np.full(e.shape, np.nan)
        return self.x_bar + np.asarray(t)[..., None] * self.critical_direction

    def variance_at(self, X1: Any, X2: Any) -> Any:
        """The footnote-8 polynomial V(X₁, X₂) = X'HX + 2b'X + σ₃₃ (broadcast; float for scalars)."""
        a = real_array(X1, "X1")
        c = real_array(X2, "X2")
        H, b = self.H, self.b
        v = H[0, 0] * a * a + 2.0 * H[0, 1] * a * c + H[1, 1] * c * c + 2.0 * (b[0] * a + b[1] * c) + self.sigma33
        return float(v) if np.ndim(v) == 0 else v


# a typing alias kept for the solver helpers
SolveFn = Callable[..., FrontierPoint]
