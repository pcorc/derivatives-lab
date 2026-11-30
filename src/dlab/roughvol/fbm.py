"""Fractional Brownian motion: covariance, fractional Gaussian noise autocovariance and exact simulators [R-exact]
(E15 fBM covariance, fGn autocovariance) / [M] (Davies-Harte and Toeplitz-Cholesky simulators).

Purpose
    The RFSV model of Gatheral, Jaisson and Rosenbaum (2014) drives log volatility with a fractional Brownian
    motion W^H. This module supplies its second-order structure and exact samplers of its increments (fGn):

    ``fbm_cov``       Cov(W_t, W_s) = ½(t^{2H} + s^{2H} − |t − s|^{2H})                               (R1)
    ``fgn_autocov``   γ(k) = h^{2H} ½(|k+1|^{2H} − 2|k|^{2H} + |k−1|^{2H})  (E15; spacing h)          (R1)
    ``simulate_fgn``  exact fGn paths by circulant embedding (Davies-Harte / Wood-Chan) or by the Cholesky
                      factor of the Toeplitz covariance (n ≤ ``CHOLESKY_MAX_N``), returning ``FGNPaths``

Equations (spec §3.1 E1, E15; §3.10; contract §7.1, RF3)
    fGn at unit spacing: γ(k) as above with h = 1; at spacing h the increments are h^H times unit-spacing fGn
    (self-similarity), so Var = h^{2H} and ρ(1) = 2^{2H−1} − 1 for every h.
    Davies-Harte (Wood-Chan embedding, m = 2n): c = [γ0 … γn, γ_{n−1} … γ1], λ = Re FFT(c) (unit spacing);
    the RF3 normative draw z = fgn_rng.standard_normal((n_paths, 2, m)) and
        x = Re FFT(√(λ/m) (z[:, 0] + i z[:, 1]))[:, :n] · h^H.
    Row i of z depends only on path i, so a batch of 4 paths starts with the batch of 2 from the same seed
    (batch invariance). λ_min < −1e-10·λ_max raises ValueError unless ``fallback="cholesky"``; smaller negative
    eigenvalues are clipped to 0 and counted (``n_clipped``). The embedding is non-negative for every H ∈ (0, 1)
    in exact arithmetic (Craigmile 2003); the check guards rounding and injected covariances.
    Cholesky: z = fgn_rng.standard_normal((n_paths, n)), x = z Lᵀ h^H with L the Cholesky factor of
    toeplitz(γ(0..n−1)). A failed factorization retries with the jitter levels ``_JITTER_LEVELS`` (relative to the
    largest diagonal entry) and records the level used; when every level fails it raises.
    Seeds (R3, RF3): ``rng, info = make_rng(seed)``; ``fgn_rng, price_rng, noise_rng = rng.spawn(3)`` (spawning does
    not advance ``rng``); fGn is always drawn from ``fgn_rng``, so ``dlab.roughvol.rfsv`` reproduces the fBM of a
    ``simulate_fgn`` call with the same seed and spacing.

Units
    Time in trading sessions (spec §3.0); ``h`` = step length in sessions (1/steps_per_day for intraday steps).
    fBM levels and fGn increments are in fBM units (W^H is dimensionless; ν W^H is in log-σ units). H is
    dimensionless. Nothing here annualizes.

Labels (contract §0.5)
    ``FGNPaths.measure`` = ``measure`` (default ``"P"``; validated). ``fbm_cov`` / ``fgn_autocov`` are closed forms
    (no label).

Validation (contract §0.1 R1, §0.2 D-inf, RF2)
    Kernels (``fbm_cov``, ``fgn_autocov``) follow R1 (all-0-d input gives a Python float, any ndim ≥ 1 input an
    array of the broadcast shape) and propagate NaN cell by cell; ±inf, bools, None and non-numeric input raise
    ValueError naming the argument; t, s < 0, h ≤ 0 and H outside (0, 1) raise (RF2: H ∈ (0, ½) is the forecaster's
    domain only, ERRATA RV-19). ``simulate_fgn`` refuses NaN too, requires integers ``n`` ≥ 1 and ``n_paths`` ≥ 1
    (bools, floats, strings refused) and validates ``method``, ``fallback``, ``seed`` and ``measure``.

Sources: SPEC_ROUGH_VOLATILITY §3.1 (E1, E15), §3.10, §5.1, §6.4, §9.1 (test_fbm); specs/COMPONENT_CATALOG.md RV.C01;
    Phase 6 interface contract §0.3 RF1–RF3, §0.5, §7.1, §7.2 (G02–G04, performance); ERRATA RV-19 (H domain).
    Davies & Harte (1987); Wood & Chan (1994); Dietrich & Newsam (1997); Craigmile (2003).

Limitations
    * The Davies-Harte embedding is exact; its cost is two FFTs of length 2n per batch (≈ 85 ms at n 84000). Memory
      grows as n_paths·4n doubles for the complex draw: split very large batches yourself (results are batch
      invariant, but the seed must then be a Generator passed through, or the rows re-seeded).
    * The Cholesky simulator is O(n³) and refuses n > ``CHOLESKY_MAX_N`` = 5000 (n = 1e4 would need an 800 MB
      matrix); it is a cross-check and the fallback for an injected non-PSD embedding, not a production path.
    * No hybrid / approximate schemes (deferred, contract §14).
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields, field
from types import MappingProxyType
from typing import Any

import numpy as np

from .._util.arrays import all_scalar, as_float_array, to_output
from .._util.rng import DEFAULT_SEED, make_rng
from ..core.result import validate_measure
from ..core.snapshot import EMPTY

__all__ = ["CHOLESKY_MAX_N", "METHODS", "FALLBACKS", "fbm_cov", "fgn_autocov", "simulate_fgn", "FGNPaths"]

#: the Toeplitz-Cholesky simulator refuses larger n (an n = 1e4 covariance is an 800 MB matrix; contract §7.1)
CHOLESKY_MAX_N = 5000
#: simulation methods of ``simulate_fgn``
METHODS: tuple[str, ...] = ("davies_harte", "cholesky")
#: fallbacks of ``simulate_fgn`` when the circulant embedding is not PSD
FALLBACKS: tuple[Any, ...] = (None, "cholesky")
#: Davies-Harte: λ_min < −DH_NEG_TOL·λ_max raises (or falls back); smaller negatives are clipped (contract §7.1)
DH_NEG_TOL = 1e-10
#: Cholesky jitter levels, relative to the largest diagonal entry, tried in order after a failed factorization
_JITTER_LEVELS: tuple[float, ...] = (1e-14, 1e-12, 1e-10, 1e-8)

_FGN_UNITS: Mapping[str, str] = MappingProxyType({
    "increments": "fBM units per step (fGn at spacing h; variance h^{2H})",
    "levels": "fBM units (W^H at the step times; levels[:, 0] = 0)",
    "times": "sessions (step k at k*h)",
    "H": "dimensionless (Hurst exponent)",
    "h": "sessions (step length)",
})


# --------------------------------------------------------------------------------------------- #
# shared private validation and freezing helpers (also used by rfsv / scaling / bias / adapters)
# --------------------------------------------------------------------------------------------- #
def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


def _is_bool(x: Any) -> bool:
    return isinstance(x, (bool, np.bool_))


def _real(x: Any, name: str, *, lower: float | None = None, lower_open: bool = False,
          upper: float | None = None, upper_open: bool = False) -> float:
    """A finite real scalar as a Python float (None, bools, strings, arrays, NaN and ±inf refused; D-inf)."""
    if isinstance(x, np.ndarray) and x.ndim == 0 and x.dtype.kind in "iuf":
        x = x[()]
    if x is None or _is_bool(x) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a real number, got {_short(x)}")
    v = float(x)
    if math.isinf(v):
        raise ValueError(f"{name} must not be +/-inf (contract §0.2 D-inf), got {v!r}")
    if math.isnan(v):
        raise ValueError(f"{name} must not be NaN (a simulation / estimation input), got {v!r}")
    if lower is not None and (v <= lower if lower_open else v < lower):
        raise ValueError(f"{name} must be {'>' if lower_open else '>='} {lower:g}, got {v!r}")
    if upper is not None and (v >= upper if upper_open else v > upper):
        raise ValueError(f"{name} must be {'<' if upper_open else '<='} {upper:g}, got {v!r}")
    return v


def _hurst(x: Any, name: str = "H") -> float:
    """A scalar Hurst exponent in the open interval (0, 1) (RF2; ERRATA RV-19)."""
    return _real(x, name, lower=0.0, lower_open=True, upper=1.0, upper_open=True)


def _int(x: Any, name: str, *, lower: int = 1) -> int:
    """A Python int ≥ ``lower`` from an int / numpy integer (bools, floats, strings and None refused)."""
    if isinstance(x, np.ndarray) and x.ndim == 0 and x.dtype.kind in "iu":
        x = x[()]
    if _is_bool(x) or not isinstance(x, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {lower}, got {_short(x)}")
    v = int(x)
    if v < lower:
        raise ValueError(f"{name} must be an integer >= {lower}, got {v}")
    return v


def _flag(x: Any, name: str) -> bool:
    if not _is_bool(x):
        raise ValueError(f"{name} must be a bool, got {_short(x)}")
    return bool(x)


def _kernel_arg(x: Any, name: str) -> np.ndarray:
    """A kernel input as a float array: None, bools, non-numeric input and ±inf raise naming ``name``; NaN is
    kept (R1 kernels propagate it cell by cell)."""
    if x is None:
        raise ValueError(f"{name} must not be None (pass NaN to mark a missing value)")
    if _is_bool(x) or (isinstance(x, (np.ndarray, list, tuple)) and np.asarray(x).dtype.kind == "b"):
        raise ValueError(f"{name} must be real-numeric, not bool, got {_short(x)}")
    a = as_float_array(x, name)
    if np.isinf(a).any():
        raise ValueError(f"{name} must be finite or NaN (+/-inf is refused, contract §0.2 D-inf)")
    return a


def _check_cells(a: np.ndarray, name: str, bad: np.ndarray, rule: str) -> None:
    """Raise naming ``name`` when a non-NaN cell violates ``rule`` (``bad`` is evaluated without NaN cells)."""
    if np.any(bad):
        i = int(np.flatnonzero(np.asarray(bad).ravel())[0])
        raise ValueError(f"{name} must be {rule}, got {float(np.ravel(a)[i])!r} at flat index {i}")


def _open_unit_cells(H: np.ndarray, name: str = "H") -> None:
    with np.errstate(invalid="ignore"):
        bad = ~np.isnan(H) & ((H <= 0.0) | (H >= 1.0))
    _check_cells(H, name, bad, "in the open interval (0, 1) (contract RF2)")


def _ro(a: Any) -> np.ndarray:
    out = np.array(a, copy=True)
    out.setflags(write=False)
    return out


def _freeze(x: Any) -> Any:
    """Read-only deep copy of a diagnostics tree (mappings → MappingProxyType, lists → tuples, arrays → read-only
    copies)."""
    if isinstance(x, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in x.items()})
    if isinstance(x, list):
        return tuple(_freeze(v) for v in x)
    if isinstance(x, tuple):
        return tuple(_freeze(v) for v in x)
    if isinstance(x, np.ndarray):
        return _ro(x)
    return x


def _freeze_fields(obj: Any) -> None:
    """``__post_init__`` helper of the frozen result types: every ndarray field becomes a read-only copy and every
    mapping field a read-only deep copy."""
    for f in fields(obj):
        v = getattr(obj, f.name)
        if isinstance(v, np.ndarray):
            object.__setattr__(obj, f.name, _ro(v))
        elif isinstance(v, Mapping):
            object.__setattr__(obj, f.name, _freeze(v))


def _measure(measure: Any) -> str:
    return validate_measure(measure)


# --------------------------------------------------------------------------------------------- #
# closed forms (R1)
# --------------------------------------------------------------------------------------------- #
def fbm_cov(t: Any, s: Any, H: Any) -> Any:
    """fBM covariance Cov(W_t, W_s) = ½(t^{2H} + s^{2H} − |t − s|^{2H}), t, s ≥ 0 (sessions), H ∈ (0, 1) [R-exact].

    R1 over (t, s, H); NaN cells propagate; ±inf, bools, None raise naming the argument; negative times and H
    outside (0, 1) raise. Sources: spec §3.1 (E15 via the double difference); catalog RV.C01.
    """
    scalar = all_scalar(t, s, H)
    ta, sa, Ha = _kernel_arg(t, "t"), _kernel_arg(s, "s"), _kernel_arg(H, "H")
    with np.errstate(invalid="ignore"):
        _check_cells(ta, "t", ta < 0.0, ">= 0 (sessions since W_0 = 0)")
        _check_cells(sa, "s", sa < 0.0, ">= 0 (sessions since W_0 = 0)")
    _open_unit_cells(Ha)
    shape = np.broadcast_shapes(ta.shape, sa.shape, Ha.shape)
    two_h = 2.0 * Ha
    out = 0.5 * (ta ** two_h + sa ** two_h - np.abs(ta - sa) ** two_h)
    return to_output(out, scalar, shape=shape)


def fgn_autocov(k: Any, H: Any, h: Any = 1.0) -> Any:
    """E15: γ(k) = h^{2H} ½(|k+1|^{2H} − 2|k|^{2H} + |k−1|^{2H}), the autocovariance of fGn at spacing h [R-exact].

    Symmetric in k (|k| is used); γ(0) = h^{2H}; ρ(1) = 2^{2H−1} − 1; H = ½ gives δ_{k0}·h. R1 over (k, H, h); NaN
    cells propagate; ±inf, bools, None raise naming the argument; h ≤ 0 or H outside (0, 1) raise.
    Sources: spec §3.1 E15; catalog RV.C01.
    """
    scalar = all_scalar(k, H, h)
    ka, Ha, ha = _kernel_arg(k, "k"), _kernel_arg(H, "H"), _kernel_arg(h, "h")
    _open_unit_cells(Ha)
    with np.errstate(invalid="ignore"):
        _check_cells(ha, "h", ha <= 0.0, "> 0 (the step length in sessions)")
    shape = np.broadcast_shapes(ka.shape, Ha.shape, ha.shape)
    kk = np.abs(ka)
    two_h = 2.0 * Ha
    out = ha ** two_h * 0.5 * (np.abs(kk + 1.0) ** two_h - 2.0 * kk ** two_h + np.abs(kk - 1.0) ** two_h)
    return to_output(out, scalar, shape=shape)


# --------------------------------------------------------------------------------------------- #
# simulators
# --------------------------------------------------------------------------------------------- #
def _unit_autocov(n: int, H: float) -> np.ndarray:
    """γ(0..n) at unit spacing (float array)."""
    k = np.arange(n + 1, dtype=float)
    two_h = 2.0 * H
    return 0.5 * (np.abs(k + 1.0) ** two_h - 2.0 * k ** two_h + np.abs(k - 1.0) ** two_h)


def _dh_eigenvalues(n: int, H: float) -> np.ndarray:
    """Circulant eigenvalues of the Wood-Chan embedding (unit spacing): c = [γ0..γn, γ_{n−1}..γ1], λ = Re FFT(c)."""
    g = _unit_autocov(n, H)
    c = np.concatenate([g, g[-2:0:-1]])
    return np.fft.fft(c).real


def _toeplitz_cov(n: int, H: float) -> np.ndarray:
    """The (n, n) unit-spacing fGn covariance toeplitz(γ(0..n−1))."""
    g = _unit_autocov(n - 1, H)[:n]
    idx = np.abs(np.arange(n)[:, None] - np.arange(n)[None, :])
    return g[idx]


def _cholesky_factor(n: int, H: float) -> tuple[np.ndarray, float]:
    """(L, jitter level): the Cholesky factor of the unit-spacing covariance, retrying with relative jitter."""
    C = _toeplitz_cov(n, H)
    try:
        return np.linalg.cholesky(C), 0.0
    except np.linalg.LinAlgError:
        pass
    diag = np.abs(np.diag(C))
    scale = float(diag.max()) if diag.size and diag.max() > 0.0 else 1.0
    eye = np.eye(n)
    for level in _JITTER_LEVELS:
        try:
            return np.linalg.cholesky(C + (level * scale) * eye), level
        except np.linalg.LinAlgError:
            continue
    raise ValueError(f"the Toeplitz fGn covariance (n {n}, H {H!r}) is not positive definite even with the largest "
                     f"relative jitter {_JITTER_LEVELS[-1]:g} (jitter levels tried: {_JITTER_LEVELS})")


def _davies_harte_draw(n: int, H: float, n_paths: int, h: float, rng: np.random.Generator,
                       lam: np.ndarray) -> np.ndarray:
    """The RF3 normative Davies-Harte draw from precomputed (unit-spacing) eigenvalues ``lam``."""
    m = lam.size
    z = rng.standard_normal((n_paths, 2, m))
    w = np.sqrt(np.maximum(lam, 0.0) / m) * (z[:, 0] + 1j * z[:, 1])
    return np.fft.fft(w, axis=-1).real[:, :n] * h ** H


def _cholesky_draw(n: int, H: float, n_paths: int, h: float, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    L, jitter = _cholesky_factor(n, H)
    z = rng.standard_normal((n_paths, n))
    return (z @ L.T) * h ** H, jitter


def _fgn(n: int, H: float, n_paths: int, h: float, rng: np.random.Generator, *, method: str = "davies_harte",
         fallback: Any = None) -> tuple[np.ndarray, dict[str, Any]]:
    """fGn increments (n_paths, n) from the fGn stream ``rng`` plus diagnostics (shared with ``rfsv``)."""
    diag: dict[str, Any] = {"method_requested": method, "fallback": fallback, "fallback_used": False,
                            "min_eig": None, "max_eig": None, "m": None, "n_clipped": 0, "jitter": 0.0,
                            "dh_neg_tol": DH_NEG_TOL}
    if method == "davies_harte":
        lam = _dh_eigenvalues(n, H)
        lam_min, lam_max = float(lam.min()), float(lam.max())
        diag.update(min_eig=lam_min, max_eig=lam_max, m=int(lam.size))
        if lam_min < -DH_NEG_TOL * lam_max:
            if fallback is None:
                raise ValueError(f"Davies-Harte circulant embedding is not PSD at n {n}, H {H!r}: min eigenvalue "
                                 f"{lam_min!r} < -{DH_NEG_TOL:g}·max {lam_max!r}; pass fallback='cholesky' "
                                 f"(n <= {CHOLESKY_MAX_N}) to use the Toeplitz-Cholesky simulator")
            if n > CHOLESKY_MAX_N:
                raise ValueError(f"n = {n} exceeds CHOLESKY_MAX_N = {CHOLESKY_MAX_N}: the Cholesky fallback of a "
                                 "non-PSD embedding is unavailable")
            x, jitter = _cholesky_draw(n, H, n_paths, h, rng)
            diag.update(method="cholesky", fallback_used=True, jitter=jitter)
            return x, diag
        diag["n_clipped"] = int(np.count_nonzero(lam < 0.0))
        diag["method"] = "davies_harte"
        return _davies_harte_draw(n, H, n_paths, h, rng, lam), diag
    x, jitter = _cholesky_draw(n, H, n_paths, h, rng)
    diag.update(method="cholesky", jitter=jitter)
    return x, diag


@dataclass(frozen=True, kw_only=True, eq=False)
class FGNPaths:
    """Exact fGn / fBM sample paths (contract §7.1). Label: ``measure`` (default "P"). Outside R1 (a simulation).

    ``increments`` (n_paths, n) fGn at spacing h; ``levels`` (n_paths, n + 1) the fBM W^H at the step times with
    ``levels[:, 0] = 0``; ``times`` (n + 1,) = h·k sessions; ``H``, ``h`` (Python floats); ``method``
    ("davies_harte" or "cholesky", the method actually used); ``units``; ``diagnostics``: seed, seed_drawn (R3),
    method_requested, fallback, fallback_used, min_eig / max_eig (unit-spacing circulant eigenvalues; None for a
    direct Cholesky run), m (embedding length 2n; None for Cholesky), n_clipped (tiny negative eigenvalues clipped
    to 0), jitter (relative Cholesky jitter level used; 0.0 when none), dh_neg_tol, n, n_paths. Arrays are
    read-only, mappings read-only; eq=False.
    """

    increments: np.ndarray
    levels: np.ndarray
    times: np.ndarray
    H: float
    h: float
    method: str
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: EMPTY)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _freeze_fields(self)


def simulate_fgn(n: Any, H: Any, *, n_paths: Any = 1, h: Any = 1.0, method: str = "davies_harte",
                 fallback: Any = None, seed: Any = DEFAULT_SEED, measure: str = "P") -> FGNPaths:
    """Exact fractional Gaussian noise (and its fBM levels) at spacing ``h`` sessions [M].

    ``method="davies_harte"`` (default; circulant embedding m = 2n, the RF3 draw ``z = fgn_rng.standard_normal(
    (n_paths, 2, m))``) or ``"cholesky"`` (Toeplitz factor; n ≤ ``CHOLESKY_MAX_N``). A non-PSD embedding
    (λ_min < −1e-10·λ_max) raises ValueError unless ``fallback="cholesky"``; tiny negatives are clipped and
    counted. ``seed``: R3 (``DEFAULT_SEED``, an int, None = fresh recorded entropy, or a Generator; fGn comes from
    the first of ``make_rng(seed)[0].spawn(3)``). ``measure``: the label of the simulated paths (default "P").
    Returns ``FGNPaths`` (outside R1). Sources: spec §3.10, §5.1, §6.4; catalog RV.C01; contract RF3, §7.1.
    """
    n = _int(n, "n")
    H = _hurst(H)
    n_paths = _int(n_paths, "n_paths")
    h = _real(h, "h", lower=0.0, lower_open=True)
    if not isinstance(method, str) or method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {_short(method)}")
    if not (fallback is None or (isinstance(fallback, str) and fallback in FALLBACKS)):
        raise ValueError(f"fallback must be None or 'cholesky', got {_short(fallback)}")
    measure = _measure(measure)
    if method == "cholesky" and n > CHOLESKY_MAX_N:
        raise ValueError(f"n = {n} exceeds CHOLESKY_MAX_N = {CHOLESKY_MAX_N} for method='cholesky' (an n = 1e4 "
                         "covariance needs 800 MB); use method='davies_harte'")
    rng, info = make_rng(seed)
    fgn_rng, _price_rng, _noise_rng = rng.spawn(3)
    x, diag = _fgn(n, H, n_paths, h, fgn_rng, method=method, fallback=fallback)
    levels = np.concatenate([np.zeros((n_paths, 1)), np.cumsum(x, axis=1)], axis=1)
    times = h * np.arange(n + 1, dtype=float)
    used = diag.pop("method")
    diagnostics = {"seed": info["seed"], "seed_drawn": info["seed_drawn"], **diag, "n": n, "n_paths": n_paths}
    return FGNPaths(increments=x, levels=levels, times=times, H=H, h=h, method=used, measure=measure,
                    units=_FGN_UNITS, diagnostics=diagnostics)
