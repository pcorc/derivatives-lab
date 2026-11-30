"""Statistical factors of a return cross-section: correlation PCA, Marchenko-Pastur noise edge and factor count,
eigenportfolios, eigenvector alignment and factor residuals (statarb Phase 8; contract §6.1).

Purpose
    The first half of the SPEC_DERIVATIVES_LAB §3.11 statistical-arbitrage pipeline (catalog MS.C31): extract
    the systematic factors of a (T, N) panel of returns by PCA of its correlation matrix, decide how many
    eigenvalues stand above random-matrix noise (Marchenko-Pastur), turn the leading eigenvectors into tradeable
    eigenportfolios (Avellaneda & Lee 2010 weights, an UNVERIFIED preset, SA3), keep factor identities stable
    across re-estimation windows (Hungarian alignment) and regress every name on the factor returns to obtain
    the idiosyncratic residuals that ``statarb.cointegration`` turns into s-scores.

API
    corr_pca(R, *, missing="raise") -> CorrPCA                                           [M]
    marchenko_pastur_edges(q, *, sigma2=1.0) -> (lambda_minus, lambda_plus)    R1        [R-exact]
    marchenko_pastur_atom(q)                                                   R1        [R-exact]
    marchenko_pastur_pdf(x, q, *, sigma2=1.0)                                  R1        [R-exact]
    n_factors(eigenvalues, n_obs, *, n_assets, rule="mp", threshold=None, sigma2=1.0, rescale_bulk=False)
        -> FactorCount                                                                   [H] (MP plain edge)
    eigenportfolios(pca, k, *, weights="al2010_unverified") -> Eigenportfolios          [H] (AL preset)
    factor_returns(R, ep, *, standardized=False) -> (T, k) array
    align_eigenvectors(V_prev, V_new) -> Alignment                                       [X]
    factor_residuals(R, F) -> FactorResiduals                                            [M]

Equations (R (T, N) returns; q = N/T)
    corr-PCA   μ_i, σ_i the column mean and sd (ddof 1); Y = (R − μ)/σ; C = Y'Y/(T − 1) (the correlation
               matrix); λ_j = s_j² and v_j the right singular vectors of Y/√(T − 1) (SVD, never an explicit C),
               descending, min(T, N) of them; Σλ = trace C = N. Sign rule (first window): each eigenvector is
               flipped so its weights sum to > 0 (a zero sum is kept).
    MP         λ± = σ²(1 ± √q)² (q = N/T: the spec's "T/N" is the inverse ratio, ERRATA MS-40); continuous
               density f(x) = √((λ+ − x)(x − λ−))/(2π q σ² x) on (λ−, λ+), which integrates to min(1, 1/q); for
               q > 1 the remaining mass 1 − 1/q is an atom at 0 (``marchenko_pastur_atom``).
    count      rule "mp": k = #{λ_j > λ+} capped at min(N, T − 1); margins λ_j − λ+ reported for every
               eigenvalue; k = 0 is valid. ``rescale_bulk=True`` (labelled option, MS-40): one step with σ² = the
               mean of the eigenvalues beyond the plain count k0, counting the N − max(T, n supplied) structural
               zero eigenvalues of a short panel (T < N; review R2-3); it over-counts under heterogeneous idiosyncratic
               variance. rule "threshold": k = #{λ_j > threshold}.
    AL weights Q_ij = v_ij/σ_i ("al2010_unverified"), or Q = V ("eigenvector"); factor return F = R Q (raw, not
               demeaned); the standardized route Y V differs from R Q by the constant μ'Q per factor.
    alignment  M = |V_prev' V_new|; ``scipy.optimize.linear_sum_assignment`` maximizes Σ M[j, order[j]];
               signs[j] = sign(v_prev_j · v_new_order[j]) (0 → +1); aligned = V_new[:, order]·signs;
               perm = argsort(order) (the permutation that produced the new columns from the previous ones).
    residuals  R = 1α' + F B + E by ``econometrics.ols_multi`` (one pivoted-QR solve for all N names); with
               the intercept the residuals of each name sum to 0.

Units
    Returns decimal per bar; eigenvalues dimensionless (correlation units, Σλ = N); eigenvectors unit-norm
    dimensionless; AL weights per unit return sd (1/decimal per bar); factor returns decimal per bar (AL) or
    standardized (Y V); q, margins, σ² dimensionless; betas dimensionless (return per factor return); alpha
    decimal per bar.

Point-in-time
    Every function here is a single-window estimator on the data it is given; the trailing-window versions are
    ``cointegration.rolling_eigenportfolio_returns`` / ``rolling_s_score``. ``CorrPCA.diagnostics
    ["survivorship"]`` = "universe as supplied; survivorship not checked" (plan §5.3).

Measures
    ``CorrPCA``, ``FactorCount``, ``Eigenportfolios``, ``FactorResiduals``, ``Alignment``: "P".

Sources: SPEC_DERIVATIVES_LAB §3.11, §7 #5; docs/statistical-arbitrage.md §2; catalog MS.C31; Phase 8 interface
    contract §0.3 SA2, SA3, SA4, SA5, SA7, §0.5, §6.1, §6.2 (SA-G1 … SA-G6, SA-G17, SA-G18); ERRATA MS-40 (MP
    edge q = N/T, σ² stated, margins); Marchenko & Pastur (1967); Laloux, Cizeau, Bouchaud & Potters (1999);
    Baik, Ben Arous & Péché (2005) for the spike transition; Avellaneda & Lee (2010) (PDF not in the repository:
    the weights are an UNVERIFIED preset, SA3); Kuhn (1955) / scipy for the assignment.

Limitations
    * The MP plain edge with σ² = 1 has a finite-sample false-positive rate on pure noise (MS-40: k ≥ 1 in about
      8.5% of N 100 / T 500 panels) and is blind to spikes below the BBP threshold 1 + √q; bulk rescaling
      over-counts under heterogeneous idiosyncratic variance. No Johnstone / Tracy-Widom centring.
    * AL weights and the 15-factor practice are UNVERIFIED presets (SA3).
    * NaN handling: ``missing="exclude_names"`` drops whole names; there is no pairwise-complete correlation.
    * Dense SVD: O(T N min(T, N)) per call.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np
from scipy import optimize

from .._util.arrays import all_scalar, as_real_array
from ..core.result import validate_measure
from ..econometrics import regression as _reg

__all__ = [
    "WEIGHT_PRESETS", "COUNT_RULES", "SIGN_RULE",
    "CorrPCA", "corr_pca",
    "marchenko_pastur_edges", "marchenko_pastur_atom", "marchenko_pastur_pdf",
    "FactorCount", "n_factors",
    "Eigenportfolios", "eigenportfolios", "factor_returns",
    "Alignment", "align_eigenvectors",
    "FactorResiduals", "factor_residuals",
]

#: eigenportfolio weight presets: AL (2010) v/σ (UNVERIFIED, SA3) and the plain eigenvector
WEIGHT_PRESETS: tuple[str, ...] = ("al2010_unverified", "eigenvector")
#: factor-count rules
COUNT_RULES: tuple[str, ...] = ("mp", "threshold")
#: the first-window sign rule of the eigenvectors
SIGN_RULE = "sum_of_weights_positive"
_MISSING = ("raise", "exclude_names")
_SURVIVORSHIP = "universe as supplied; survivorship not checked"


def _short(x: Any) -> str:
    t = repr(x)
    return t if len(t) <= 80 else t[:77] + "..."


def _freeze(v: Any) -> Any:
    if isinstance(v, Mapping):
        return MappingProxyType({k: _freeze(x) for k, x in v.items()})
    if isinstance(v, (list, tuple)):
        return tuple(_freeze(x) for x in v)
    if isinstance(v, np.ndarray):
        out = v.copy()
        out.setflags(write=False)
        return out
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    return v


def _ro(x: Any, dtype: Any = np.float64) -> np.ndarray:
    a = np.array(x, dtype=dtype, copy=True)
    a.setflags(write=False)
    return a


def _int(x: Any, name: str, lo: int) -> int:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {lo}, got {_short(x)}")
    v = int(x)
    if v < lo:
        raise ValueError(f"{name} must be an integer >= {lo}, got {v}")
    return v


def _pos_float(x: Any, name: str) -> float:
    if isinstance(x, (bool, np.bool_)) or x is None or isinstance(x, (str, bytes)):
        raise ValueError(f"{name} must be a finite positive number, got {_short(x)}")
    try:
        v = float(x)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a finite positive number, got {_short(x)}") from None
    if not (math.isfinite(v) and v > 0.0):
        raise ValueError(f"{name} must be a finite positive number, got {_short(x)}")
    return v


def _matrix(x: Any, name: str, *, allow_nan: bool = False) -> np.ndarray:
    """A 2-D float64 copy (bools refused, ±inf raises, NaN raises unless ``allow_nan``)."""
    if x is None:
        raise ValueError(f"{name} must not be None")
    a = np.array(as_real_array(x, name), dtype=np.float64, copy=True)
    if a.ndim != 2 or a.shape[0] == 0 or a.shape[1] == 0:
        raise ValueError(f"{name} must be a 2-D (rows, columns) array, got shape {a.shape}")
    if np.isinf(a).any():
        raise ValueError(f"{name} must be finite (+/-inf is not a valid input)")
    if not allow_nan and np.isnan(a).any():
        i = int(np.flatnonzero(np.isnan(a).any(axis=1))[0])
        raise ValueError(f"{name} holds NaN (first in row {i}); drop or fill missing rows first")
    return a


def _sign_rule(V: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s = V.sum(axis=0)
    sg = np.where(s < 0.0, -1.0, 1.0)
    return V * sg, sg


# --------------------------------------------------------------------------------------------- #
# correlation PCA
# --------------------------------------------------------------------------------------------- #
_PCA_UNITS: Mapping[str, str] = MappingProxyType({
    "eigenvalues": "dimensionless correlation-matrix eigenvalues, descending (sum = n_assets)",
    "eigenvectors": "dimensionless unit-norm eigenvectors (column j belongs to eigenvalue j; row = kept name)",
    "mean": "decimal return per bar (column mean)",
    "sd": "decimal return per bar (column sd, ddof 1)",
    "n_obs": "bars (T)",
    "n_assets": "names kept (N)",
    "columns": "column indices of R kept, in order",
    "dropped": "column indices of R dropped by missing='exclude_names'",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class CorrPCA:
    """Correlation PCA of a (T, N) return panel (module docstring): eigenvalues (min(T, N),) descending,
    eigenvectors (N, min(T, N)) with the sign rule applied, mean and sd (N,), n_obs, n_assets, columns (kept
    indices of R) and dropped (excluded indices), sign_rule, measure "P", diagnostics (trace, survivorship).
    Read-only; outside R1."""

    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    mean: np.ndarray
    sd: np.ndarray
    n_obs: int
    n_assets: int
    columns: tuple[int, ...]
    dropped: tuple[int, ...]
    sign_rule: str = SIGN_RULE
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: _PCA_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        put = object.__setattr__
        for f in ("eigenvalues", "eigenvectors", "mean", "sd"):
            put(self, f, _ro(getattr(self, f)))
        put(self, "n_obs", int(self.n_obs))
        put(self, "n_assets", int(self.n_assets))
        put(self, "columns", tuple(int(c) for c in self.columns))
        put(self, "dropped", tuple(int(c) for c in self.dropped))
        put(self, "measure", validate_measure(self.measure))
        put(self, "units", MappingProxyType(dict(self.units)))
        put(self, "diagnostics", _freeze(dict(self.diagnostics)))


def corr_pca(R: Any, *, missing: str = "raise") -> CorrPCA:
    """PCA of the correlation matrix of the returns ``R`` (T, N) by SVD of the standardized panel (module
    docstring). ``missing``: "raise" (default: NaN raises naming R) or "exclude_names" (names with any NaN are
    dropped and recorded in ``dropped``). A zero-variance column raises naming it. Needs T >= 2 and at least
    one name left. Returns a ``CorrPCA``."""
    if missing not in _MISSING:
        raise ValueError(f"missing must be one of {_MISSING}, got {_short(missing)}")
    Rv = _matrix(R, "R", allow_nan=True)
    T, N0 = Rv.shape
    nan_cols = np.isnan(Rv).any(axis=0)
    if nan_cols.any():
        if missing == "raise":
            j = int(np.flatnonzero(nan_cols)[0])
            raise ValueError(f"R holds NaN in {int(nan_cols.sum())} column(s) (first: column {j}); pass "
                             "missing='exclude_names' to drop those names (recorded)")
    keep = np.flatnonzero(~nan_cols)
    dropped = np.flatnonzero(nan_cols)
    if keep.size == 0:
        raise ValueError("R has no name without NaN: nothing left after missing='exclude_names'")
    if T < 2:
        raise ValueError(f"R must have at least 2 rows (ddof 1 standardization), got {T}")
    X = Rv[:, keep]
    mu = X.mean(axis=0)
    sd = X.std(axis=0, ddof=1)
    zero = ~(sd > 0.0)
    if zero.any():
        j = int(keep[np.flatnonzero(zero)[0]])
        raise ValueError(f"R column {j} has zero variance: its correlation is undefined (drop the name)")
    Y = (X - mu) / sd
    _, s, Vt = np.linalg.svd(Y / math.sqrt(T - 1), full_matrices=False)
    V, _ = _sign_rule(Vt.T)
    lam = s * s
    N = keep.size
    diagnostics = {"trace": float(lam.sum()), "trace_error": float(lam.sum() - N),
                   "method": "SVD of Y/sqrt(T - 1), Y standardized with ddof 1",
                   "survivorship": _SURVIVORSHIP, "missing": missing,
                   "n_eigenvalues": int(lam.size)}
    return CorrPCA(eigenvalues=lam, eigenvectors=V, mean=mu, sd=sd, n_obs=T, n_assets=N,
                   columns=tuple(keep), dropped=tuple(dropped), diagnostics=diagnostics)


# --------------------------------------------------------------------------------------------- #
# Marchenko-Pastur (R1 kernels)
# --------------------------------------------------------------------------------------------- #
def _r1_args(pairs: list[tuple[Any, str]], positive: tuple[str, ...]) -> tuple[list[np.ndarray], bool]:
    arrs = []
    for x, name in pairs:
        a = as_real_array(x, name)
        if np.isinf(a).any():
            raise ValueError(f"{name} must be finite or NaN (+/-inf is not a valid input)")
        if name in positive:
            with np.errstate(invalid="ignore"):
                bad = (a <= 0.0) & ~np.isnan(a)
            if bad.any():
                raise ValueError(f"{name} must be > 0, got {float(a.ravel()[np.flatnonzero(bad.ravel())[0]])!r}")
        arrs.append(a)
    return arrs, all_scalar(*[x for x, _ in pairs])


def _out(a: np.ndarray, scalar: bool) -> Any:
    return float(a) if scalar else np.array(a, dtype=np.float64)


def marchenko_pastur_edges(q: Any, *, sigma2: Any = 1.0) -> tuple[Any, Any]:
    """(λ−, λ+) = σ²(1 ∓ √q)² of the Marchenko-Pastur law with ratio q = N/T > 0 and bulk variance σ² > 0
    (ERRATA MS-40: q = N/T). R1 over (q, sigma2); NaN propagates; ±inf, bools and q ≤ 0 / σ² ≤ 0 raise naming
    the argument."""
    (qa, sa), scalar = _r1_args([(q, "q"), (sigma2, "sigma2")], ("q", "sigma2"))
    r = np.sqrt(qa)
    lo = sa * (1.0 - r) ** 2
    hi = sa * (1.0 + r) ** 2
    return _out(lo, scalar), _out(hi, scalar)


def marchenko_pastur_atom(q: Any) -> Any:
    """Point mass of the Marchenko-Pastur law at 0: max(0, 1 − 1/q) (non-zero only for q = N/T > 1). R1."""
    (qa,), scalar = _r1_args([(q, "q")], ("q",))
    return _out(np.where(np.isnan(qa), np.nan, np.maximum(0.0, 1.0 - 1.0 / qa)), scalar)


def marchenko_pastur_pdf(x: Any, q: Any, *, sigma2: Any = 1.0) -> Any:
    """Continuous part of the Marchenko-Pastur density at x: √((λ+ − x)(x − λ−))/(2π q σ² x) on (λ−, λ+),
    0 elsewhere. For q > 1 it integrates to 1/q; the atom 1 − 1/q at 0 is ``marchenko_pastur_atom(q)``. R1 over
    the broadcast of (x, q, sigma2); NaN propagates; ±inf / bools refused; q, σ² > 0."""
    (xa, qa, sa), scalar = _r1_args([(x, "x"), (q, "q"), (sigma2, "sigma2")], ("q", "sigma2"))
    xb, qb, sb = np.broadcast_arrays(xa, qa, sa)
    r = np.sqrt(qb)
    lo = sb * (1.0 - r) ** 2
    hi = sb * (1.0 + r) ** 2
    out = np.zeros(xb.shape)
    with np.errstate(invalid="ignore"):
        inside = (xb > lo) & (xb < hi)
    if inside.any():
        xi = xb[inside]
        out[inside] = np.sqrt((hi[inside] - xi) * (xi - lo[inside])) / (2.0 * math.pi * qb[inside] * sb[inside] * xi)
    nan = np.isnan(xb) | np.isnan(qb) | np.isnan(sb)
    out[nan] = np.nan
    return _out(out, scalar)


# --------------------------------------------------------------------------------------------- #
# factor count
# --------------------------------------------------------------------------------------------- #
_COUNT_UNITS: Mapping[str, str] = MappingProxyType({
    "k": "factors",
    "q": "dimensionless N/T",
    "lambda_minus": "dimensionless eigenvalue (MP lower edge)",
    "lambda_plus": "dimensionless eigenvalue (MP upper edge = the count threshold under rule 'mp')",
    "margins": "dimensionless eigenvalue minus the count threshold, per eigenvalue (descending)",
    "sigma2": "dimensionless bulk variance used",
    "threshold": "dimensionless eigenvalue threshold used",
    "cap": "factors (min(N, T - 1))",
    "k_plain": "factors (count at the plain sigma2 before bulk rescaling)",
    "n_obs": "bars (T)",
    "n_assets": "names (N)",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class FactorCount:
    """Number of factors above the noise edge (module docstring): k, rule, q, lambda_minus, lambda_plus,
    margins (eigenvalue − threshold, descending), sigma2 (used), rescaled_bulk, threshold, cap, k_plain, n_obs,
    n_assets, measure "P", diagnostics. Outside R1."""

    k: int
    rule: str
    q: float
    lambda_minus: float
    lambda_plus: float
    margins: np.ndarray
    sigma2: float
    rescaled_bulk: bool
    threshold: float
    cap: int
    k_plain: int
    n_obs: int
    n_assets: int
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: _COUNT_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        put = object.__setattr__
        put(self, "margins", _ro(self.margins))
        for f in ("k", "cap", "k_plain", "n_obs", "n_assets"):
            put(self, f, int(getattr(self, f)))
        for f in ("q", "lambda_minus", "lambda_plus", "sigma2", "threshold"):
            put(self, f, float(getattr(self, f)))
        put(self, "rescaled_bulk", bool(self.rescaled_bulk))
        put(self, "measure", validate_measure(self.measure))
        put(self, "units", MappingProxyType(dict(self.units)))
        put(self, "diagnostics", _freeze(dict(self.diagnostics)))


def n_factors(eigenvalues: Any, n_obs: int, *, n_assets: int, rule: str = "mp", threshold: Any = None,
              sigma2: Any = 1.0, rescale_bulk: bool = False) -> FactorCount:
    """Count the eigenvalues above the noise edge (module docstring; SA4, MS-40).

    ``eigenvalues``: 1-D, finite (any order; sorted descending here), at most ``n_assets`` of them; ``n_obs``
    T >= 2; ``n_assets`` N >= 1 (required: with T <= N only min(N, T) eigenvalues exist, but q = N/T uses N; a
    ``CorrPCA``'s ``n_assets``). ``rule`` "mp" (default: λ+ = σ²(1 + √q)² with ``sigma2``; ``threshold`` must
    be None) or "threshold" (count above ``threshold``). ``rescale_bulk`` (rule "mp" only): one step with σ² =
    mean of the eigenvalues beyond the plain count, the N − max(T, len(eigenvalues)) structural zeros of a T < N
    panel included (labelled option; over-counts under heterogeneous
    idiosyncratic variance). k is capped at min(N, T − 1); k = 0 is valid."""
    if rule not in COUNT_RULES:
        raise ValueError(f"rule must be one of {COUNT_RULES}, got {_short(rule)}")
    T = _int(n_obs, "n_obs", 2)
    N = _int(n_assets, "n_assets", 1)
    if not isinstance(rescale_bulk, (bool, np.bool_)):
        raise ValueError(f"rescale_bulk must be True or False, got {_short(rescale_bulk)}")
    lam = np.array(as_real_array(eigenvalues, "eigenvalues"), dtype=np.float64, copy=True)
    if lam.ndim != 1 or lam.size == 0:
        raise ValueError(f"eigenvalues must be a non-empty 1-D array, got shape {lam.shape}")
    if not np.all(np.isfinite(lam)):
        raise ValueError("eigenvalues must be finite")
    if lam.size > N:
        raise ValueError(f"eigenvalues holds {lam.size} values but n_assets is {N}: a correlation matrix of N "
                         "names has at most N eigenvalues")
    lam = np.sort(lam)[::-1]
    q = N / T
    cap = min(N, T - 1)
    s2_in = _pos_float(sigma2, "sigma2")
    if rule == "threshold":
        if threshold is None:
            raise ValueError("threshold is required with rule='threshold'")
        if rescale_bulk:
            raise ValueError("rescale_bulk applies to rule='mp' only")
        thr = _pos_float(threshold, "threshold")
        lo, hi = marchenko_pastur_edges(q, sigma2=s2_in)
        k0 = min(int(np.count_nonzero(lam > thr)), cap)
        k, s2 = k0, s2_in
    else:
        if threshold is not None:
            raise ValueError("threshold applies to rule='threshold' only (rule 'mp' uses the MP edge)")
        _, hi0 = marchenko_pastur_edges(q, sigma2=s2_in)
        k0 = min(int(np.count_nonzero(lam > hi0)), cap)
        # bulk mean over the N − k0 eigenvalues beyond the plain count, the N − max(T, supplied) structural zero
        # eigenvalues of a short panel (T < N: corr_pca returns min(N, T) of them) included (review R2-3; else the
        # mean of the non-zero bulk estimates q·σ², not σ²)
        n_zero = max(0, N - max(T, lam.size))
        s2 = (float(lam[k0:].sum()) / (lam.size - k0 + n_zero)) if (rescale_bulk and k0 < lam.size) else s2_in
        if not s2 > 0.0:
            raise ValueError("the rescaled bulk variance is not positive (degenerate eigenvalues)")
        lo, hi = marchenko_pastur_edges(q, sigma2=s2)
        thr = hi
        k = min(int(np.count_nonzero(lam > thr)), cap)
    diagnostics = {"q_definition": "q = n_assets / n_obs (ERRATA MS-40; the spec's T/N is the inverse ratio)",
                   "note": ("plain MP edge: finite-sample false positives on pure noise (MS-40)" if rule == "mp"
                            and not rescale_bulk else "bulk rescaling: over-counts under heterogeneous "
                            "idiosyncratic variance (MS-40)" if rescale_bulk else "caller threshold"),
                   "n_eigenvalues": int(lam.size)}
    return FactorCount(k=k, rule=rule, q=q, lambda_minus=lo, lambda_plus=hi, margins=lam - thr, sigma2=s2,
                       rescaled_bulk=bool(rescale_bulk), threshold=thr, cap=cap, k_plain=k0, n_obs=T,
                       n_assets=N, diagnostics=diagnostics)


# --------------------------------------------------------------------------------------------- #
# eigenportfolios and factor returns
# --------------------------------------------------------------------------------------------- #
_EP_UNITS: Mapping[str, str] = MappingProxyType({
    "weights": "portfolio weights per name and factor (AL: 1/decimal-return sd; eigenvector: dimensionless)",
    "vectors": "dimensionless unit-norm eigenvectors (N, k)",
    "sd": "decimal return per bar (the PCA's column sd)",
    "mean": "decimal return per bar (the PCA's column mean)",
    "eigenvalues": "dimensionless (the k leading correlation eigenvalues)",
    "k": "factors",
    "columns": "column indices of R the weights apply to",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class Eigenportfolios:
    """Eigenportfolio weights (module docstring): weights Q (N, k), vectors V (N, k), sd and mean (N,), the k
    eigenvalues, k, columns (kept indices of R), preset ("al2010_unverified" UNVERIFIED, or "eigenvector"),
    measure "P", diagnostics. Read-only; outside R1."""

    weights: np.ndarray
    vectors: np.ndarray
    sd: np.ndarray
    mean: np.ndarray
    eigenvalues: np.ndarray
    k: int
    columns: tuple[int, ...]
    preset: str
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: _EP_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        put = object.__setattr__
        for f in ("weights", "vectors", "sd", "mean", "eigenvalues"):
            put(self, f, _ro(getattr(self, f)))
        put(self, "k", int(self.k))
        put(self, "columns", tuple(int(c) for c in self.columns))
        if self.preset not in WEIGHT_PRESETS:
            raise ValueError(f"Eigenportfolios.preset must be one of {WEIGHT_PRESETS}, got {_short(self.preset)}")
        put(self, "measure", validate_measure(self.measure))
        put(self, "units", MappingProxyType(dict(self.units)))
        put(self, "diagnostics", _freeze(dict(self.diagnostics)))


def eigenportfolios(pca: CorrPCA, k: int, *, weights: str = "al2010_unverified") -> Eigenportfolios:
    """The ``k`` leading eigenportfolios of a ``CorrPCA`` (module docstring): ``weights`` "al2010_unverified"
    (Q = v/σ_i, an UNVERIFIED AL preset, SA3) or "eigenvector" (Q = v). 1 <= k <= min(N, T − 1), else
    ValueError naming k."""
    if not isinstance(pca, CorrPCA):
        raise ValueError(f"pca must be a CorrPCA (from corr_pca), got {type(pca).__name__}")
    if weights not in WEIGHT_PRESETS:
        raise ValueError(f"weights must be one of {WEIGHT_PRESETS}, got {_short(weights)}")
    kk = _int(k, "k", 1)
    cap = min(pca.n_assets, pca.n_obs - 1)
    if kk > cap:
        raise ValueError(f"k must be <= min(N, T - 1) = {cap}, got {kk}")
    V = np.asarray(pca.eigenvectors)[:, :kk]
    sd = np.asarray(pca.sd)
    Q = V / sd[:, None] if weights == "al2010_unverified" else V.copy()
    diagnostics = {"preset_note": ("Avellaneda-Lee (2010) weights Q = v / sigma_i: UNVERIFIED preset (SA3; PDF "
                                   "not in the repository)") if weights == "al2010_unverified"
                   else "plain eigenvector weights",
                   "sign_rule": pca.sign_rule}
    return Eigenportfolios(weights=Q, vectors=V, sd=sd, mean=np.asarray(pca.mean),
                           eigenvalues=np.asarray(pca.eigenvalues)[:kk], k=kk, columns=pca.columns,
                           preset=weights, diagnostics=diagnostics)


def factor_returns(R: Any, ep: Eigenportfolios, *, standardized: bool = False) -> np.ndarray:
    """Factor returns (T, k) of the eigenportfolios ``ep`` on the returns ``R`` (T, N_R): raw R[:, columns] Q
    (default; not demeaned) or, with ``standardized=True``, Y V with Y = (R − mean)/sd of the PCA. Returns a
    read-only array; NaN / ±inf in R raise naming R."""
    if not isinstance(ep, Eigenportfolios):
        raise ValueError(f"ep must be an Eigenportfolios (from eigenportfolios), got {type(ep).__name__}")
    if not isinstance(standardized, (bool, np.bool_)):
        raise ValueError(f"standardized must be True or False, got {_short(standardized)}")
    Rv = _matrix(R, "R")
    cols = np.asarray(ep.columns, dtype=np.int64)
    if cols.size and int(cols.max()) >= Rv.shape[1]:
        raise ValueError(f"R has {Rv.shape[1]} columns but the eigenportfolios use column {int(cols.max())}")
    X = Rv[:, cols]
    if standardized:
        return _ro(((X - np.asarray(ep.mean)) / np.asarray(ep.sd)) @ np.asarray(ep.vectors))
    return _ro(X @ np.asarray(ep.weights))


# --------------------------------------------------------------------------------------------- #
# alignment
# --------------------------------------------------------------------------------------------- #
_ALIGN_UNITS: Mapping[str, str] = MappingProxyType({
    "vectors": "dimensionless unit-norm eigenvectors of the new window, reordered and sign-aligned",
    "order": "column index of V_new matched to each previous column",
    "perm": "inverse of order",
    "signs": "+1 / -1 applied to the matched new column",
    "overlaps": "dimensionless |v_prev_j . v_new_order[j]|",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class Alignment:
    """Eigenvector alignment of a new window to the previous one (module docstring): vectors (aligned
    V_new[:, order]·signs), order, perm, signs, overlaps; measure "P". Read-only; outside R1."""

    vectors: np.ndarray
    order: np.ndarray
    perm: np.ndarray
    signs: np.ndarray
    overlaps: np.ndarray
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: _ALIGN_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        put = object.__setattr__
        for f in ("vectors", "signs", "overlaps"):
            put(self, f, _ro(getattr(self, f)))
        for f in ("order", "perm"):
            put(self, f, _ro(getattr(self, f), np.int64))
        put(self, "measure", validate_measure(self.measure))
        put(self, "units", MappingProxyType(dict(self.units)))
        put(self, "diagnostics", _freeze(dict(self.diagnostics)))


def align_eigenvectors(V_prev: Any, V_new: Any) -> Alignment:
    """Match the columns of ``V_new`` (N, k) to those of ``V_prev`` (N, k) by the Hungarian assignment on
    |V_prev' V_new| (``scipy.optimize.linear_sum_assignment``, maximized), and flip each matched column so its
    inner product with the previous one is >= 0 [X]. Returns an ``Alignment``."""
    Vp = _matrix(V_prev, "V_prev")
    Vn = _matrix(V_new, "V_new")
    if Vp.shape != Vn.shape:
        raise ValueError(f"V_prev and V_new must have one shape, got {Vp.shape} and {Vn.shape}")
    M = np.abs(Vp.T @ Vn)
    r, c = optimize.linear_sum_assignment(M, maximize=True)
    order = np.empty(Vp.shape[1], dtype=np.int64)
    order[r] = c
    dots = np.einsum("ij,ij->j", Vp, Vn[:, order])
    signs = np.where(dots < 0.0, -1.0, 1.0)
    diagnostics = {"min_overlap": float(np.min(np.abs(dots))),
                   "method": "Hungarian assignment on |V_prev' V_new| (maximized)"}
    return Alignment(vectors=Vn[:, order] * signs, order=order, perm=np.argsort(order), signs=signs,
                     overlaps=np.abs(dots), diagnostics=diagnostics)


# --------------------------------------------------------------------------------------------- #
# factor residuals
# --------------------------------------------------------------------------------------------- #
_RES_UNITS: Mapping[str, str] = MappingProxyType({
    "alpha": "decimal return per bar (intercept per name)",
    "beta": "return of the name per unit factor return (row = factor, column = name)",
    "resid": "decimal return per bar (idiosyncratic residual per bar and name)",
    "r2": "dimensionless (per name)",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class FactorResiduals:
    """Regression of every name on the factor returns with an intercept (module docstring): alpha (N,),
    beta (k, N), resid (T, N), r2 (N,); measure "P"; diagnostics. Read-only; outside R1."""

    alpha: np.ndarray
    beta: np.ndarray
    resid: np.ndarray
    r2: np.ndarray
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: _RES_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        put = object.__setattr__
        for f in ("alpha", "beta", "resid", "r2"):
            put(self, f, _ro(getattr(self, f)))
        put(self, "measure", validate_measure(self.measure))
        put(self, "units", MappingProxyType(dict(self.units)))
        put(self, "diagnostics", _freeze(dict(self.diagnostics)))


def _residuals_ols_multi(R: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Residuals (T, N) of R on F with an intercept (``econometrics.ols_multi``); the rolling s-score's kernel."""
    return np.asarray(_reg.ols_multi(R, F, add_constant=True).resid)


def factor_residuals(R: Any, F: Any) -> FactorResiduals:
    """Regress every column of ``R`` (T,) or (T, N) on the factor returns ``F`` (T,) or (T, k) with an intercept
    by ``econometrics.ols_multi`` (module docstring). NaN / ±inf raise; a rank-deficient F raises naming the
    column. Returns a ``FactorResiduals``."""
    Rv = np.array(as_real_array(R, "R"), dtype=np.float64)
    Fv = np.array(as_real_array(F, "F"), dtype=np.float64)
    if Rv.ndim == 1:
        Rv = Rv[:, None]
    if Fv.ndim == 1:
        Fv = Fv[:, None]
    for a, name in ((Rv, "R"), (Fv, "F")):
        if a.ndim != 2 or a.size == 0:
            raise ValueError(f"{name} must be (T,) or (T, columns), got shape {a.shape}")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{name} must be finite (drop or fill missing bars first)")
    if Fv.shape[0] != Rv.shape[0]:
        raise ValueError(f"F must have one row per row of R ({Rv.shape[0]}), got {Fv.shape[0]}")
    fit = _reg.ols_multi(Rv, Fv, add_constant=True)
    P = np.asarray(fit.params)
    E = np.asarray(fit.resid)
    diagnostics = {"regression": "econometrics.ols_multi with an intercept",
                   "max_abs_resid_sum": float(np.max(np.abs(E.sum(axis=0)))),
                   "condition": fit.diagnostics["condition"]}
    return FactorResiduals(alpha=P[0], beta=P[1:], resid=E, r2=np.asarray(fit.r2), diagnostics=diagnostics)
