"""statarb factor / cointegration reference implementations for the Phase 8 tests (sub-gate G0-statarb;
contract §1.4).

Purpose
    The independent golden source for B5 (``dlab.statarb.factors``, ``dlab.statarb.cointegration``, the EC7
    re-routing of ``dlab.statarb.hedge_ratios`` and ``dlab.econometrics.regression.ols_multi``). Ported from
    the contract readers' scripts ``p8_design/statarb/p2_factors_mp.py``, ``p3_mp_variants.py``,
    ``p4_ou_sscore.py`` and the frozen-legacy part of ``p1_ols_migration.py`` (contract Appendix B).
    numpy / scipy / stdlib only; the only dlab import allowed by §1.4 that this module uses is
    ``dlab.tests._p6_oracle.econ`` (the independent ADF / Engle-Granger / MacKinnon transcription). Contents:

    * correlation PCA by SVD of Y/√(T − 1) (ddof 1 standardization) and by ``eigh(corrcoef)``; the sign rule
      "sum of the eigenvector's weights > 0";
    * Marchenko-Pastur edges, atom, continuous density and its quad mass / mean; the BBP spike map;
    * MP factor counts (plain edge, one-step bulk-mean rescaled edge, the Laloux iteration of the reader);
    * the planted factor generators (heterogeneous, homogeneous share) and the pure-noise panel;
    * Avellaneda-Lee weights Q = v/σ_i, eigenportfolio returns, the constant offset μ'Q, principal-angle cosines;
    * Hungarian alignment of eigenvectors (``scipy.optimize.linear_sum_assignment`` on |V_prev' V_new|);
    * factor residuals with an intercept by ``numpy.linalg.lstsq`` (single and multi response);
    * the AR(1) fit by ``scipy.stats.linregress`` and the OU map (MC15), the exact OU → AR(1) map and its
      inverse, the exact OU simulation, the window-60 small-sample bias Monte Carlo (MS-39) and Kendall's
      first-order bias;
    * the AL s-score on one window and a per-t loop rolling s-score;
    * the AL band state machine (strict inequalities, NaN s → NaN position, optional κ filter);
    * the **frozen legacy** statarb arithmetic copied from the Phase 7 G10 checkpoint 7d54a27
      (``ols_hedge_ratio`` minus its Engle-Granger call, ``rolling_ols``, ``half_life``, the Phase 5
      ``_engle_granger`` ADF statistic), the oracle for SA-G10 / SA-G11 / SA-G12 and the re-pointed P6 wiring
      tests; the SA1 fixed ``half_life`` rule;
    * the EC7 fixtures (independent walks, the level-100 cointegrated pair, the level-2000 pair, an explosive
      AR(1)), the drifting-β pair with its true β path, and a loop-form Kalman filter for SA-G19;
    * the Engle-Granger gate reference (``_p6_oracle.econ.engle_granger``).

Equations (R (T, N) decimal returns per bar; q = N/T; dt years per bar)
    corr-PCA   Y = (R − mean)/sd (ddof 1); C = Y'Y/(T − 1); λ_j = s_j², V = right singular vectors of
               Y/√(T − 1)
    MP         λ± = σ²(1 ± √q)²; f(x) = √((λ+ − x)(x − λ−)) / (2π q σ² x) on (λ−, λ+);
               atom max(0, 1 − 1/q) at 0;
               the continuous part integrates to min(1, 1/q), its first moment is σ² and its second σ⁴(1 + q)
               (the atom adds nothing to the moments)
    BBP        population spike ℓ > 1 + √q → top sample eigenvalue ℓ(1 + q/(ℓ − 1)), else λ+
    AL         Q_ij = V_ij/σ_i; F_AL = R Q; F_AL − Y V = μ'Q per factor (a constant)
    AR(1)/OU   X_{t+1} = a + b X_t + ζ; κ = −ln b/dt; m = a/(1 − b); σ_eq = √(Var ζ/(1 − b²));
               σ = √(Var ζ · 2κ/(1 − b²)); HL = ln 2/(−ln b) bars; s = (X − m)/σ_eq;
               Var ζ = Σζ²/(n − ddof)
    exact OU   b = e^{−κ dt}, a = m(1 − b), Var ζ = σ²(1 − b²)/(2κ), σ_eq = σ/√(2κ)
    Kendall    E[b̂] − b ≈ −(1 + 3b)/n
    legacy HL  du_t = c + β u_{t−1} + e (lstsq) → +inf if β ≥ 0, else −ln 2/ln(1 + β)
    SA1 HL     b_AR = linregress slope of X_{t+1} on X_t → +inf if b_AR ≥ 1, NaN if b_AR ≤ 0, else −ln 2/ln b_AR
    Kalman     θ_t = θ_{t−1} + w, w ~ N(0, Q = diag(q_scale)·R); y_t = [1, x_t] θ_t + e, e ~ N(0, R);
               burn-in [0, n_init): β0 = Σ dx dy / Σ dx², R = ½ Var(dy − β0 dx) (ddof 1),
               α0 = mean y − β0 mean x; P0 = p0_scale · R · I; Joseph-form update (2 × 2 matrices)

Units
    Returns decimal per bar; κ per bar and per year (``dt`` explicit, default 1/SESSIONS_PER_YEAR);
    half-lives in bars (and years = bars · dt); prices / levels in the caller's units.

Constants
    ``GOLDENS`` maps each contract Appendix A / §6.2 id of this domain (SA-G1 … SA-G19, plus the MS-39 /
    MS-40 evidence and the BBP documentation map) to its setup, its values (computed once with this module
    at full precision on numpy 2.5.5 / scipy 1.18.1), provenance label, ERRATA ids and contract section.
    ``tests/infra/test_p8_oracle_statarb.py`` recomputes every value; tests compare against values these
    functions compute inside the test, never against the contract's printed digits (documentation).
    ``LEGACY_7D54A27`` holds values measured with the live 7d54a27 ``dlab.statarb.hedge_ratios`` functions
    at G0 on numpy 2.5.5 (the arithmetic is unchanged on 15e29e9; the frozen copies reproduce the live code
    bitwise on both venvs). Across venvs the values move by ≤ 1.7e-13 relative (α at level 2000) and the
    level-2000 residuals by ≤ 1.2e-12 absolute (≈ 1e-15·max|y|); the self-test compares them at rtol 1e-11
    plus atol 1e-13·max|y| for level quantities.

Readings where the contract text is silent (the oracle's interpretation; B5's tests are binding)
    * rolling s-score: the window ending at t is rows t − W + 1 … t (W rows, the ``rolling_ols``
      convention, "(t − W, t]"), so the first non-NaN row is t = W − 1;
    * ``ou_from_ar1`` with b ∉ (0, 1): a, b, Var ζ are kept; κ, m, σ_eq, σ, half-lives, s are NaN, code
      ``"b_not_in_unit_interval"``;
    * bands: flat → long when s < s_open_long, flat → short when s > s_open_short, long → flat when
      s > s_close_long, short → flat when s < s_close_short (strict; a boundary value never triggers);
      a NaN s gives a NaN position and leaves the state unchanged; with a κ filter a position is opened only
      when κ > κ_min (closing is never blocked);
    * alignment: ``order[j]`` is the new column matched to previous column j; ``perm`` is its inverse
      (the permutation that produced the new columns from the previous ones), ``signs`` the sign applied
      to the matched new column (0 → +1);
    * the Engle-Granger gate: tradeable ⇔ p-value < level (MacKinnon 1994, N = 2).

Limitations
    The planted-count and pure-noise loops cost ≈ 0.04 s per seed (200 planted seeds ≈ 8 s, 400 noise seeds
    ≈ 14 s: ``@slow``; non-slow twins use 20 / 10 seeds). The MS-39 Monte Carlo at 4000 reps per κ costs
    ≈ 0.04 s vectorized (the literal loop ≈ 6 s). The Kalman filter is a reference loop, not a re-statement
    of ``KalmanHedgeRatio``'s API (plain dicts, point-in-time mode only). The drifting-β pair, the explosive
    AR(1) fixture's n / seed and the readings above are the oracle's design choices.

Sources: Phase 8 interface contract §0.3 SA1–SA7, §1.4, §6, Appendix A (statarb), Appendix B; SPEC_DERIVATIVES_LAB
§3.11, §6.11; catalog MS.C31, MS.C32, MS.C33; ERRATA MC15 (claims verified), MS-24, MS-39, MS-40.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any

import numpy as np
from scipy import integrate, optimize, stats

from dlab.tests._p6_oracle import econ as _econ

__all__ = [
    "SESSIONS_PER_YEAR", "DT_DEFAULT", "AL_BANDS", "AL_KAPPA_MIN",
    "corr_pca", "corr_eigh", "sign_rule", "mp_edges", "mp_atom", "mp_pdf", "mp_mass_mean", "bbp_top_eigenvalue",
    "mp_count", "laloux_count", "planted_factor_returns", "planted_homogeneous", "pure_noise",
    "al_weights", "factor_returns_al", "principal_angle_cosines", "align_eigenvectors",
    "factor_residuals", "ols_multi_lstsq",
    "ar1_fit", "ou_map", "ou_from_ar1", "ou_exact_ar1", "ar1_to_ou", "simulate_ou_exact", "kendall_bias",
    "ar1_window_bias_mc", "ar1_window_bias_mc_loop",
    "al_window_fixture", "s_score_window", "rolling_s_score_loop", "band_positions",
    "legacy_ols_hedge_ratio", "legacy_engle_granger_stat", "legacy_rolling_ols", "legacy_half_life",
    "half_life_sa1",
    "walks_fixture", "coint_level100_fixture", "high_level2000_fixture", "explosive_ar1_fixture",
    "drifting_beta_pair", "kalman_loop", "tracking_rmse", "eg_gate_reference",
    "Golden", "GOLDENS", "LEGACY_7D54A27",
]

#: trading sessions per year (``dlab.core.daycount.SESSIONS_PER_YEAR``; restated, never imported)
SESSIONS_PER_YEAR = 252
#: default bar length in years
DT_DEFAULT = 1.0 / SESSIONS_PER_YEAR
#: the AL (2010) band preset as commonly quoted (UNVERIFIED, SA3): open long / open short / close long /
#: close short
AL_BANDS = MappingProxyType({"s_open_long": -1.25, "s_open_short": 1.25, "s_close_long": -0.50,
                             "s_close_short": 0.75})
#: the AL κ filter (κ > 252/30 per year; UNVERIFIED, SA3)
AL_KAPPA_MIN = SESSIONS_PER_YEAR / 30.0
#: legacy constants of ``KalmanHedgeRatio`` (7d54a27)
_KF_R_FLOOR = 1e-12


# --------------------------------------------------------------------------------------------- #
# 1. correlation PCA, MP, BBP, factor counts
# --------------------------------------------------------------------------------------------- #
def sign_rule(V: Any) -> np.ndarray:
    """Flip each column so its weights sum to > 0 (a column summing to exactly 0 is kept)."""
    V = np.array(V, dtype=float)
    s = V.sum(axis=0)
    return V * np.where(s < 0.0, -1.0, 1.0)


def corr_pca(R: Any, *, apply_sign_rule: bool = True) -> dict[str, Any]:
    """Correlation PCA of R (T, N): standardize with ddof 1, SVD of Y/√(T − 1). Returns eigenvalues
    (descending, min(T, N) of them), vectors V (N, min(T, N)) with the sign rule applied (unless disabled),
    Y, mean, sd, n_obs, n_assets."""
    R = np.asarray(R, dtype=float)
    T, N = R.shape
    mu = R.mean(axis=0)
    sd = R.std(axis=0, ddof=1)
    Y = (R - mu) / sd
    _, s, Vt = np.linalg.svd(Y / math.sqrt(T - 1), full_matrices=False)
    V = Vt.T
    if apply_sign_rule:
        V = sign_rule(V)
    return {"eigenvalues": s ** 2, "vectors": V, "Y": Y, "mean": mu, "sd": sd, "n_obs": T, "n_assets": N}


def corr_eigh(R: Any) -> tuple[np.ndarray, np.ndarray]:
    """Independent route: ``eigh(np.corrcoef(R, rowvar=False))``, sorted descending, sign rule applied."""
    C = np.corrcoef(np.asarray(R, dtype=float), rowvar=False)
    w, V = np.linalg.eigh(C)
    idx = np.argsort(w)[::-1]
    return w[idx], sign_rule(V[:, idx])


def mp_edges(q: float, sigma2: float = 1.0) -> tuple[float, float]:
    """(λ−, λ+) = σ²(1 ∓ √q)²."""
    r = math.sqrt(q)
    return sigma2 * (1.0 - r) ** 2, sigma2 * (1.0 + r) ** 2


def mp_atom(q: float) -> float:
    """Point mass at 0: max(0, 1 − 1/q)."""
    return max(0.0, 1.0 - 1.0 / q)


def mp_pdf(x: Any, q: float, sigma2: float = 1.0) -> np.ndarray:
    """Continuous MP density √((λ+ − x)(x − λ−)) / (2π q σ² x) on (λ−, λ+), 0 elsewhere (the atom is
    separate)."""
    lam = np.asarray(x, dtype=float)
    lo, hi = mp_edges(q, sigma2)
    out = np.zeros(lam.shape)
    m = (lam > lo) & (lam < hi)
    out[m] = np.sqrt((hi - lam[m]) * (lam[m] - lo)) / (2.0 * math.pi * q * sigma2 * lam[m])
    return out


def mp_mass_mean(q: float, sigma2: float = 1.0) -> tuple[float, float]:
    """(∫f, ∫x f) of the continuous part by ``scipy.integrate.quad`` (limit 200) between the edges."""
    lo, hi = mp_edges(q, sigma2)
    mass = integrate.quad(lambda v: float(mp_pdf(v, q, sigma2)), lo, hi, limit=200)[0]
    mean = integrate.quad(lambda v: v * float(mp_pdf(v, q, sigma2)), lo, hi, limit=200)[0]
    return mass, mean


def bbp_top_eigenvalue(ell: float, q: float) -> float:
    """BBP map: ℓ(1 + q/(ℓ − 1)) when ℓ > 1 + √q, else the edge (1 + √q)²."""
    if ell > 1.0 + math.sqrt(q):
        return ell * (1.0 + q / (ell - 1.0))
    return (1.0 + math.sqrt(q)) ** 2


def mp_count(eigenvalues: Any, n_obs: int, *, n_assets: int, sigma2: float = 1.0,
             rescale_bulk: bool = False) -> dict[str, Any]:
    """Factor count above λ+ with q = n_assets/n_obs, capped at min(N, T − 1). ``rescale_bulk``: one step,
    σ² = mean of the eigenvalues beyond the plain count k0 (the MS-40 labelled option). Returns k, q,
    lambda_minus, lambda_plus, sigma2 (used), margins (eigenvalue − λ+ for every eigenvalue), k_plain."""
    lam = np.sort(np.asarray(eigenvalues, dtype=float))[::-1]
    q = n_assets / n_obs
    cap = min(n_assets, n_obs - 1)
    k0 = min(int(np.sum(lam > mp_edges(q, sigma2)[1])), cap)
    s2 = float(lam[k0:].mean()) if rescale_bulk else float(sigma2)
    lo, hi = mp_edges(q, s2)
    k = min(int(np.sum(lam > hi)), cap)
    return {"k": k, "q": q, "lambda_minus": lo, "lambda_plus": hi, "sigma2": s2, "margins": lam - hi,
            "k_plain": k0}


def laloux_count(eigenvalues: Any, n_obs: int, *, n_assets: int, max_iter: int = 20) -> int:
    """The reader's Laloux-style iteration: σ² = 1 − Σ_{j<k} λ_j / N until k is stable (documentation)."""
    lam = np.sort(np.asarray(eigenvalues, dtype=float))[::-1]
    q = n_assets / n_obs
    k = 0
    for _ in range(max_iter):
        s2 = 1.0 - lam[:k].sum() / n_assets
        k_new = int(np.sum(lam > mp_edges(q, s2)[1]))
        if k_new == k:
            break
        k = k_new
    return k


def planted_factor_returns(T: int, N: int, k: int, load_scale: float, seed: int,
                           idio: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Heterogeneous planted model (reader p2 ``planted`` = p3 ``planted_het`` at load 0.6): B ~ N(0, s²)
    (N, k) with |B[:, 0]| + 0.5 (market-like), F ~ N(0, 1) (T, k), E ~ N(0, idio²); R = F B' + E. Draw
    order B, F, E from ``default_rng(seed)``."""
    rng = np.random.default_rng(seed)
    B = rng.standard_normal((N, k)) * load_scale
    B[:, 0] = np.abs(B[:, 0]) + 0.5
    F = rng.standard_normal((T, k))
    E = rng.standard_normal((T, N)) * idio
    return F @ B.T + E, B, F


def planted_homogeneous(T: int, N: int, k: int, share: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Homogeneous share model (reader p3): rows of B rescaled to norm √share (B[:, 0] = |·| + 1 first),
    idiosyncratic variance 1 − share; R = F B' + E."""
    rng = np.random.default_rng(seed)
    B = rng.standard_normal((N, k))
    B[:, 0] = np.abs(B[:, 0]) + 1.0
    B *= math.sqrt(share) / np.linalg.norm(B, axis=1, keepdims=True)
    F = rng.standard_normal((T, k))
    E = rng.standard_normal((T, N)) * math.sqrt(1.0 - share)
    return F @ B.T + E, B


def pure_noise(T: int, N: int, seed: int) -> np.ndarray:
    """``default_rng(seed).standard_normal((T, N))`` (the MS-40 false-positive panel uses seeds 5000 …)."""
    return np.random.default_rng(seed).standard_normal((T, N))


# --------------------------------------------------------------------------------------------- #
# 2. eigenportfolios, alignment, residuals
# --------------------------------------------------------------------------------------------- #
def al_weights(V: Any, sd: Any) -> np.ndarray:
    """Avellaneda-Lee weights Q_ij = V_ij / σ_i (UNVERIFIED preset, SA3)."""
    return np.asarray(V, dtype=float) / np.asarray(sd, dtype=float)[:, None]


def factor_returns_al(R: Any, Q: Any) -> np.ndarray:
    """F = R Q (raw returns, not demeaned)."""
    return np.asarray(R, dtype=float) @ np.asarray(Q, dtype=float)


def principal_angle_cosines(A: Any, B: Any) -> np.ndarray:
    """Cosines of the principal angles between span(A) and span(B) (QR of each, SVD of Q_A' Q_B)."""
    Qa, _ = np.linalg.qr(np.asarray(A, dtype=float))
    Qb, _ = np.linalg.qr(np.asarray(B, dtype=float))
    return np.linalg.svd(Qa.T @ Qb, compute_uv=False)


def align_eigenvectors(V_prev: Any, V_new: Any) -> dict[str, np.ndarray]:
    """Hungarian match on M = |V_prev' V_new| (maximized). Returns order (new column per previous column),
    perm (inverse of order), signs, overlaps (|matched inner products|) and the aligned vectors
    V_new[:, order] · signs."""
    Vp = np.asarray(V_prev, dtype=float)
    Vn = np.asarray(V_new, dtype=float)
    M = np.abs(Vp.T @ Vn)
    r, c = optimize.linear_sum_assignment(M, maximize=True)
    order = np.empty(Vp.shape[1], dtype=int)
    order[r] = c
    dots = np.einsum("ij,ij->j", Vp, Vn[:, order])
    signs = np.where(dots < 0.0, -1.0, 1.0)
    perm = np.argsort(order)
    return {"order": order, "perm": perm, "signs": signs, "overlaps": np.abs(dots),
            "aligned": Vn[:, order] * signs}


def ols_multi_lstsq(Y: Any, X: Any, *, add_constant: bool = True) -> dict[str, np.ndarray]:
    """Multi-response OLS by ``numpy.linalg.lstsq``: params (k, m), resid (n, m), r2 (m,) with centered TSS."""
    Y = np.asarray(Y, dtype=float)
    X = np.asarray(X, dtype=float)
    if Y.ndim == 1:
        Y = Y[:, None]
    if X.ndim == 1:
        X = X[:, None]
    Z = np.column_stack([np.ones(X.shape[0]), X]) if add_constant else X
    coef = np.linalg.lstsq(Z, Y, rcond=None)[0]
    E = Y - Z @ coef
    tss = ((Y - Y.mean(axis=0)) ** 2).sum(axis=0)
    return {"params": coef, "resid": E, "r2": 1.0 - (E ** 2).sum(axis=0) / tss}


def factor_residuals(R: Any, F: Any) -> dict[str, np.ndarray]:
    """Regress every column of R on the factor returns F with an intercept: alpha (N,), beta (k, N),
    resid (T, N), r2 (N,)."""
    out = ols_multi_lstsq(R, F, add_constant=True)
    return {"alpha": out["params"][0], "beta": out["params"][1:], "resid": out["resid"], "r2": out["r2"]}


# --------------------------------------------------------------------------------------------- #
# 3. AR(1) / OU
# --------------------------------------------------------------------------------------------- #
def ar1_fit(X: Any, ddof: int = 2) -> tuple[float, float, float, int]:
    """X_{t+1} = a + b X_t + ζ by ``scipy.stats.linregress``; Var ζ = Σζ²/(n − ddof). Returns
    (a, b, var_zeta, n) with n = len(X) − 1."""
    X = np.asarray(X, dtype=float)
    lr = stats.linregress(X[:-1], X[1:])
    b, a = float(lr.slope), float(lr.intercept)
    z = X[1:] - (a + b * X[:-1])
    n = z.size
    return a, b, float(z @ z) / (n - ddof), n


def ou_map(a: float, b: float, var_zeta: float, dt: float = DT_DEFAULT) -> dict[str, float]:
    """The MC15 map for b ∈ (0, 1): κ per bar, κ per year, m, σ_eq, σ, half-lives (bars, years)."""
    k_bar = -math.log(b)
    kappa = k_bar / dt
    m = a / (1.0 - b)
    sig_eq = math.sqrt(var_zeta / (1.0 - b * b))
    sigma = math.sqrt(var_zeta * 2.0 * kappa / (1.0 - b * b))
    hl = math.log(2.0) / k_bar
    return {"kappa_per_bar": k_bar, "kappa": kappa, "m": m, "sigma_eq": sig_eq, "sigma": sigma,
            "half_life_bars": hl, "half_life_years": hl * dt}


_OU_FIELDS = ("kappa_per_bar", "kappa", "m", "sigma_eq", "sigma", "half_life_bars", "half_life_years")


def ou_from_ar1(X: Any, *, dt: float = DT_DEFAULT, ddof: int = 2) -> dict[str, Any]:
    """AR(1) fit + OU map; b ∉ (0, 1) → OU fields NaN and code ``"b_not_in_unit_interval"`` (no warning).
    Also returns ``s_last`` = (X[-1] − m)/σ_eq."""
    X = np.asarray(X, dtype=float)
    a, b, vz, n = ar1_fit(X, ddof)
    out: dict[str, Any] = {"a": a, "b": b, "var_zeta": vz, "ddof": ddof, "dt": dt, "n": n}
    if 0.0 < b < 1.0:
        out.update(ou_map(a, b, vz, dt))
        out["code"] = "ok"
        out["s_last"] = (float(X[-1]) - out["m"]) / out["sigma_eq"]
    else:
        out.update({f: math.nan for f in _OU_FIELDS})
        out["code"] = "b_not_in_unit_interval"
        out["s_last"] = math.nan
    return out


def ou_exact_ar1(kappa: float, m: float, sigma: float, dt: float = DT_DEFAULT) -> dict[str, float]:
    """Exact discretization of dX = κ(m − X)dt + σ dW: b = e^{−κ dt}, a = m(1 − b),
    Var ζ = σ²(1 − b²)/(2κ) (−expm1 forms), σ_eq = √(Var ζ/(1 − b²)) = σ/√(2κ)."""
    b = math.exp(-kappa * dt)
    one_m_b = -math.expm1(-kappa * dt)
    one_m_b2 = -math.expm1(-2.0 * kappa * dt)
    var_z = sigma ** 2 * one_m_b2 / (2.0 * kappa)
    return {"b": b, "a": m * one_m_b, "var_zeta": var_z, "sigma_eq": math.sqrt(var_z / one_m_b2),
            "sigma_eq_closed": sigma / math.sqrt(2.0 * kappa)}


def ar1_to_ou(a: float, b: float, var_zeta: float, dt: float = DT_DEFAULT) -> tuple[float, float, float]:
    """Inverse of ``ou_exact_ar1``: (κ, m, σ)."""
    o = ou_map(a, b, var_zeta, dt)
    return o["kappa"], o["m"], o["sigma"]


def simulate_ou_exact(n: int, kappa: float, m: float, sigma: float, seed: int,
                      dt: float = DT_DEFAULT) -> np.ndarray:
    """Reader p4 §3: X[0] = m, eps = default_rng(seed).standard_normal(n), X[t] = a + b X[t−1] + sz eps[t]
    (eps[0] unused)."""
    rng = np.random.default_rng(seed)
    b = math.exp(-kappa * dt)
    a = m * (1.0 - b)
    sz = math.sqrt(sigma ** 2 * (1.0 - b * b) / (2.0 * kappa))
    X = np.empty(n)
    X[0] = m
    eps = rng.standard_normal(n)
    for t in range(1, n):
        X[t] = a + b * X[t - 1] + sz * eps[t]
    return X


def kendall_bias(b: float, n: int) -> float:
    """Kendall (1954) first-order bias of the AR(1) slope: −(1 + 3b)/n."""
    return -(1.0 + 3.0 * b) / n


def _bias_summary(bs: np.ndarray, b: float, W: int, dt: float) -> dict[str, float]:
    valid = (bs > 0.0) & (bs < 1.0)
    kap = -np.log(bs[valid]) / dt
    return {"b": b, "mean_bias": float(bs.mean() - b), "mc_se": float(bs.std(ddof=1) / math.sqrt(bs.size)),
            "kendall": kendall_bias(b, W), "p_valid": float(valid.mean()), "median_kappa": float(np.median(kap)),
            "reps": int(bs.size)}


def ar1_window_bias_mc(kappas: Sequence[float] = (8.4, 25.2, 63.0), *, W: int = 60, reps: int = 4000,
                       seed: int = 7, scale: float = 0.3, dt: float = DT_DEFAULT) -> dict[float, dict[str, float]]:
    """MS-39 Monte Carlo (reader p4 §4): one ``default_rng(seed)`` stream shared by the κ cells in order; per
    rep W + 2 normals (x0, then e[0..W], e[0] unused), stationary start. The draws are taken as one
    (reps, W + 2) block per κ, which is the same stream as the reader's per-rep scalar / vector draws, and b̂
    is the centred least-squares slope row by row (``linregress``'s estimator, vectorized);
    ``ar1_window_bias_mc_loop`` is the reader's literal loop with ``linregress`` and the self-test checks the
    agreement."""
    rng = np.random.default_rng(seed)
    out: dict[float, dict[str, float]] = {}
    for kappa in kappas:
        b = math.exp(-kappa * dt)
        sz = math.sqrt((1.0 - b * b) / (2.0 * kappa)) * scale
        Z = rng.standard_normal((reps, W + 2))
        x = np.empty((reps, W + 1))
        x[:, 0] = Z[:, 0] * sz / math.sqrt(1.0 - b * b)
        e = Z[:, 1:] * sz
        for t in range(1, W + 1):
            x[:, t] = b * x[:, t - 1] + e[:, t]
        xs = x[:, :-1] - x[:, :-1].mean(axis=1, keepdims=True)
        ys = x[:, 1:] - x[:, 1:].mean(axis=1, keepdims=True)
        bs = (xs * ys).sum(axis=1) / (xs * xs).sum(axis=1)
        out[kappa] = _bias_summary(bs, b, W, dt)
    return out


def ar1_window_bias_mc_loop(kappas: Sequence[float] = (8.4, 25.2, 63.0), *, W: int = 60, reps: int = 4000,
                            seed: int = 7, scale: float = 0.3,
                            dt: float = DT_DEFAULT) -> dict[float, dict[str, float]]:
    """The reader's literal per-rep loop (p4 §4), for the stream-equality self-check."""
    rng = np.random.default_rng(seed)
    out: dict[float, dict[str, float]] = {}
    for kappa in kappas:
        b = math.exp(-kappa * dt)
        sz = math.sqrt((1.0 - b * b) / (2.0 * kappa)) * scale
        bs = np.empty(reps)
        for r in range(reps):
            x = np.empty(W + 1)
            x[0] = rng.standard_normal() * sz / math.sqrt(1.0 - b * b)
            e = rng.standard_normal(W + 1) * sz
            for t in range(1, W + 1):
                x[t] = b * x[t - 1] + e[t]
            bs[r] = stats.linregress(x[:-1], x[1:]).slope
        out[kappa] = _bias_summary(bs, b, W, dt)
    return out


# --------------------------------------------------------------------------------------------- #
# 4. s-score and bands
# --------------------------------------------------------------------------------------------- #
def al_window_fixture(seed: int = 3, W: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """Reader p4 §5: f = 0.01 N(0, 1) (W,), r = 0.0003 + 1.2 f + 0.01 N(0, 1) from ``default_rng(seed)``."""
    rng = np.random.default_rng(seed)
    f = rng.standard_normal(W) * 0.01
    r = 0.0003 + 1.2 * f + rng.standard_normal(W) * 0.01
    return r, f


def s_score_window(r: Any, F: Any, *, dt: float = DT_DEFAULT, ddof: int = 2) -> dict[str, Any]:
    """AL construction on one window: regress r on F with an intercept (lstsq), X = cumsum(residual),
    OU fit of X, s = (X_T − m)/σ_eq (≡ −m/σ_eq because X_T = 0 up to rounding)."""
    res = ols_multi_lstsq(np.asarray(r, dtype=float), F, add_constant=True)["resid"][:, 0]
    X = np.cumsum(res)
    ou = ou_from_ar1(X, dt=dt, ddof=ddof)
    ou["X_T"] = float(X[-1])
    ou["s"] = ou["s_last"]
    ou["minus_m_over_sigma_eq"] = (-ou["m"] / ou["sigma_eq"]) if ou["code"] == "ok" else math.nan
    return ou


def rolling_s_score_loop(R: Any, F: Any, *, window: int = 60, dt: float = DT_DEFAULT,
                         ddof: int = 2) -> dict[str, np.ndarray]:
    """Per-t loop: for t ≥ window − 1 the window is rows t − window + 1 … t; each column of R is regressed on F
    with an intercept, its residual cumulated and fitted by ``ou_from_ar1``. Returns s, kappa, m, sigma_eq,
    b (T, N) NaN before the first full window and where b ∉ (0, 1), and codes (T, N) ("" before)."""
    R = np.asarray(R, dtype=float)
    F = np.asarray(F, dtype=float)
    if R.ndim == 1:
        R = R[:, None]
    if F.ndim == 1:
        F = F[:, None]
    T, N = R.shape
    keys = ("s", "kappa", "m", "sigma_eq", "b")
    out = {k: np.full((T, N), np.nan) for k in keys}
    codes = np.full((T, N), "", dtype=object)
    for t in range(window - 1, T):
        sl = slice(t - window + 1, t + 1)
        E = ols_multi_lstsq(R[sl], F[sl], add_constant=True)["resid"]
        X = np.cumsum(E, axis=0)
        for j in range(N):
            ou = ou_from_ar1(X[:, j], dt=dt, ddof=ddof)
            out["s"][t, j] = ou["s_last"]
            out["kappa"][t, j] = ou["kappa"]
            out["m"][t, j] = ou["m"]
            out["sigma_eq"][t, j] = ou["sigma_eq"]
            out["b"][t, j] = ou["b"]
            codes[t, j] = ou["code"]
    out["codes"] = codes
    return out


def band_positions(s: Any, *, s_open_long: float = -1.25, s_open_short: float = 1.25,
                   s_close_long: float = -0.50, s_close_short: float = 0.75, kappa: Any = None,
                   kappa_min: float | None = None) -> np.ndarray:
    """The AL state machine per column (strict inequalities; NaN s → NaN position, state kept; with
    ``kappa`` and ``kappa_min`` a position opens only where κ > κ_min). 1-D or (T, N) input."""
    s = np.asarray(s, dtype=float)
    one_d = s.ndim == 1
    S = s[:, None] if one_d else s
    K = None
    if kappa is not None:
        K = np.broadcast_to(np.asarray(kappa, dtype=float).reshape(S.shape[0], -1), S.shape)
    out = np.full(S.shape, np.nan)
    for j in range(S.shape[1]):
        pos = 0
        for t in range(S.shape[0]):
            v = S[t, j]
            if math.isnan(v):
                continue
            can_open = True if (K is None or kappa_min is None) else bool(K[t, j] > kappa_min)
            if pos == 0:
                if v < s_open_long and can_open:
                    pos = 1
                elif v > s_open_short and can_open:
                    pos = -1
            elif pos == 1 and v > s_close_long:
                pos = 0
            elif pos == -1 and v < s_close_short:
                pos = 0
            out[t, j] = pos
    return out[:, 0] if one_d else out


# --------------------------------------------------------------------------------------------- #
# 5. frozen legacy statarb arithmetic (7d54a27) and the SA1 half-life rule
# --------------------------------------------------------------------------------------------- #
def legacy_ols_hedge_ratio(y: Any, x: Any) -> dict[str, Any]:
    """Frozen copy of 7d54a27 ``statarb.hedge_ratios.ols_hedge_ratio`` arithmetic (the Engle-Granger call is
    ``legacy_engle_granger_stat`` on the returned residuals): alpha, beta, residuals, r2, beta_se."""
    y = np.asarray(y, dtype=float).ravel()
    x = np.asarray(x, dtype=float).ravel()
    if y.size != x.size or y.size < 8:
        raise ValueError("y and x must be equal-length arrays, length >= 8")
    X = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    alpha, beta = float(coef[0]), float(coef[1])
    resid = y - X @ coef
    ss_res = float(resid @ resid)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    dof = y.size - 2
    s2 = ss_res / dof
    beta_se = float(np.sqrt(s2 / ((x - x.mean()) ** 2).sum()))
    return {"alpha": alpha, "beta": beta, "residuals": resid, "r2": r2, "beta_se": beta_se}


def legacy_engle_granger_stat(resid: Any, lags: int = 1) -> float:
    """Frozen copy of the Phase 5 ``_engle_granger`` ADF statistic (no constant; design [u_{t−1},
    du_{t−1} … du_{t−p}], lstsq + inv(Z'Z)); ``_engle_granger`` has delegated to the identical kernel since
    Phase 6 (EC7)."""
    u = np.asarray(resid, dtype=float).ravel()
    du = np.diff(u)
    ul = u[:-1]
    cols = [ul[lags:]]
    for i in range(1, lags + 1):
        cols.append(du[lags - i: -i])
    Z = np.column_stack(cols)
    dy = du[lags:]
    coef, *_ = np.linalg.lstsq(Z, dy, rcond=None)
    e = dy - Z @ coef
    s2 = float(e @ e) / (dy.size - Z.shape[1])
    cov = s2 * np.linalg.inv(Z.T @ Z)
    return float(coef[0] / np.sqrt(cov[0, 0]))


def legacy_rolling_ols(y: Any, x: Any, window: int = 60) -> dict[str, Any]:
    """Frozen copy of 7d54a27 ``statarb.hedge_ratios.rolling_ols``: {"alpha", "beta", "window"}, first
    window − 1 entries NaN, windows [t − window + 1, t]; NaN where the window's x is constant."""
    y = np.asarray(y, dtype=float).ravel()
    x = np.asarray(x, dtype=float).ravel()
    n = y.size
    if window < 8 or window > n:
        raise ValueError("need 8 <= window <= len(y)")
    alphas = np.full(n, np.nan)
    betas = np.full(n, np.nan)
    for t in range(window - 1, n):
        xs = x[t - window + 1: t + 1]
        ys = y[t - window + 1: t + 1]
        xm, ym = xs.mean(), ys.mean()
        vx = ((xs - xm) ** 2).sum()
        b = float(((xs - xm) * (ys - ym)).sum() / vx) if vx > 0 else np.nan
        betas[t] = b
        alphas[t] = ym - b * xm
    return {"alpha": alphas, "beta": betas, "window": window}


def legacy_half_life(spread: Any) -> float:
    """Frozen copy of 7d54a27 ``statarb.hedge_ratios.half_life`` (+inf if the Δ-slope b ≥ 0; at b ≤ −1 the
    legacy code emits a RuntimeWarning and returns NaN / 0.0 — call it under ``np.errstate`` there)."""
    u = np.asarray(spread, dtype=float).ravel()
    du = np.diff(u)
    ul = u[:-1]
    X = np.column_stack([np.ones_like(ul), ul])
    coef, *_ = np.linalg.lstsq(X, du, rcond=None)
    b = float(coef[1])
    if b >= 0:
        return float("inf")
    return float(-np.log(2.0) / np.log1p(b))


def half_life_sa1(spread: Any) -> float:
    """SA1 rule: b_AR = ``linregress`` slope of X_{t+1} on X_t; +inf if b_AR ≥ 1, NaN if b_AR ≤ 0, else
    −ln 2 / ln b_AR (bars). No warning in any branch."""
    X = np.asarray(spread, dtype=float).ravel()
    b = float(stats.linregress(X[:-1], X[1:]).slope)
    if b >= 1.0:
        return math.inf
    if b <= 0.0:
        return math.nan
    return -math.log(2.0) / math.log(b)


# --------------------------------------------------------------------------------------------- #
# 6. fixtures, drifting-β pair, Kalman loop, EG gate
# --------------------------------------------------------------------------------------------- #
def walks_fixture(n: int = 1500, seed: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Two independent random walks: y = cumsum N(0,1), x = cumsum N(0,1) from one ``default_rng(seed)``
    (y drawn first)."""
    rng = np.random.default_rng(seed)
    y = np.cumsum(rng.standard_normal(n))
    x = np.cumsum(rng.standard_normal(n))
    return y, x


def coint_level100_fixture(n: int = 1000, seed: int = 11) -> tuple[np.ndarray, np.ndarray]:
    """y = 5 + 1.5 x + u, x = 100 + cumsum N(0,1), u AR(1) 0.8 with N(0,1) shocks (u[0] = 0)."""
    rng = np.random.default_rng(seed)
    x = 100 + np.cumsum(rng.standard_normal(n))
    u = np.zeros(n)
    e = rng.standard_normal(n)
    for t in range(1, n):
        u[t] = 0.8 * u[t - 1] + e[t]
    return 5 + 1.5 * x + u, x


def high_level2000_fixture(n: int = 300, seed: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """y = 3 + 0.7 x + N(0,1), x = 2000 + cumsum N(0,1)."""
    rng = np.random.default_rng(seed)
    x = 2000 + np.cumsum(rng.standard_normal(n))
    return 3 + 0.7 * x + rng.standard_normal(n), x


def explosive_ar1_fixture(b: float = 1.02, n: int = 300, seed: int = 13) -> np.ndarray:
    """X[0] = 1, X[t] = b X[t−1] + N(0,1) (oracle's choice of n and seed; contract SA-G12 names only b)."""
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(n)
    X = np.empty(n)
    X[0] = 1.0
    for t in range(1, n):
        X[t] = b * X[t - 1] + e[t]
    return X


def drifting_beta_pair(n: int = 1500, seed: int = 20261129, beta0: float = 0.8, beta1: float = 1.3,
                       alpha: float = 2.0, x0: float = 100.0, noise: float = 0.5
                       ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """SA-G19 pair (oracle's design): x = x0 + cumsum N(0,1), β_t = linspace(beta0, beta1, n),
    y = alpha + β_t x_t + noise · N(0,1); draws x shocks then noise from ``default_rng(seed)``.
    Returns (y, x, beta_true)."""
    rng = np.random.default_rng(seed)
    x = x0 + np.cumsum(rng.standard_normal(n))
    beta = np.linspace(beta0, beta1, n)
    y = alpha + beta * x + noise * rng.standard_normal(n)
    return y, x, beta


def kalman_loop(y: Any, x: Any, *, q_scale: Any = 1e-5, n_init: int = 60, p0_scale: float = 1e3,
                R: float | None = None) -> dict[str, Any]:
    """Point-in-time random-walk [α, β] Kalman filter in 2 × 2 matrix form (own loop; the documented
    ``KalmanHedgeRatio`` recursion): burn-in initialization on [0, n_init), Q = diag(q_scale)·R,
    P0 = p0_scale·R·I, predict P += Q, gain K = P H'/S, Joseph update; NaN y or x after the burn-in is a
    predict-only step. Returns alpha, beta (filtered), alpha_pred, beta_pred, innovations, innovation_var
    (NaN before n_init), R, alpha0, beta0."""
    y = np.asarray(y, dtype=float).ravel()
    x = np.asarray(x, dtype=float).ravel()
    n = y.size
    qs = np.atleast_1d(np.asarray(q_scale, dtype=float)).ravel()
    if qs.size == 1:
        qs = np.repeat(qs, 2)
    yb, xb = y[:n_init], x[:n_init]
    dy, dx = np.diff(yb), np.diff(xb)
    vdx = float(dx @ dx)
    b0 = float((dx @ dy) / vdx) if vdx > 0.0 else 0.0
    R_hat = 0.5 * float(np.var(dy - b0 * dx, ddof=1))
    if R is None and not (np.isfinite(R_hat) and R_hat >= _KF_R_FLOOR):
        raise ValueError("degenerate burn-in R")
    Rv = float(R) if R is not None else R_hat
    a0 = float(yb.mean() - b0 * xb.mean())
    Q = np.diag(qs * Rv)
    theta = np.array([a0, b0])
    P = p0_scale * Rv * np.eye(2)
    I2 = np.eye(2)
    keys = ("alpha", "beta", "alpha_pred", "beta_pred", "innovations", "innovation_var")
    out: dict[str, Any] = {k: np.full(n, np.nan) for k in keys}
    for t in range(n_init, n):
        P = P + Q
        out["alpha_pred"][t], out["beta_pred"][t] = theta
        if math.isnan(y[t]) or math.isnan(x[t]):
            out["alpha"][t], out["beta"][t] = theta
            continue
        H = np.array([1.0, x[t]])
        PH = P @ H
        S = float(H @ PH) + Rv
        K = PH / S
        v = float(y[t] - H @ theta)
        theta = theta + K * v
        A = I2 - np.outer(K, H)
        P = A @ P @ A.T + Rv * np.outer(K, K)
        out["alpha"][t], out["beta"][t] = theta
        out["innovations"][t], out["innovation_var"][t] = v, S
    out.update({"R": Rv, "alpha0": a0, "beta0": b0, "first_valid": n_init})
    return out


def tracking_rmse(beta_hat: Any, beta_true: Any, start: int) -> float:
    """√mean((β̂ − β)²) over t ≥ start (β̂ broadcast; NaN anywhere in the range propagates)."""
    bh = np.broadcast_to(np.asarray(beta_hat, dtype=float), np.shape(beta_true))[start:]
    d = bh - np.asarray(beta_true, dtype=float)[start:]
    return float(np.sqrt(np.mean(d * d)))


def eg_gate_reference(y: Any, x: Any, *, level: float = 0.05, trend: str = "c",
                      autolag: str | None = "AIC") -> dict[str, Any]:
    """Engle-Granger gate by the P6 oracle (``_p6_oracle.econ.engle_granger``): stat, pvalue, crit, usedlag;
    tradeable ⇔ pvalue < level; point_in_time False."""
    eg = _econ.engle_granger(y, x, trend=trend, autolag=autolag)
    return {"stat": eg["stat"], "pvalue": eg["pvalue"], "crit": eg["crit"], "usedlag": eg["usedlag"],
            "tradeable": bool(eg["pvalue"] < level), "level": level, "point_in_time": False}


# --------------------------------------------------------------------------------------------- #
# 7. golden index
# --------------------------------------------------------------------------------------------- #
class Golden:
    """One contract Appendix A / §6.2 entry of this domain: ``setup`` (inputs), ``values`` (full-precision
    results computed once with this module), provenance ``label`` ([spec✓] / [own] / [errata-fix]),
    ``errata`` ids, contract section ``where``, and ``note``."""

    __slots__ = ("id", "setup", "values", "label", "errata", "where", "note")

    def __init__(self, id: str, setup: Mapping[str, Any], values: Mapping[str, Any], label: str,
                 errata: Sequence[str] = (), where: str = "", note: str = ""):
        self.id = id
        self.setup = _deep_ro(setup)
        self.values = _deep_ro(values)
        self.label = label
        self.errata = tuple(errata)
        self.where = where
        self.note = note

    def __repr__(self) -> str:
        return f"Golden({self.id!r}, label={self.label!r}, errata={self.errata!r})"


def _deep_ro(d: Mapping[Any, Any]) -> Mapping[Any, Any]:
    return MappingProxyType({k: _deep_ro(v) if isinstance(v, Mapping) else v for k, v in d.items()})


#: SA-G3 (N, T) cases
_MP_CASES = ((100, 500), (100, 252), (50, 60), (500, 1000), (100, 1000))
#: SA-G14 band path
_BAND_PATH = (0.0, -1.0, -1.3, -0.9, -0.6, -0.4, 0.2, 1.0, 1.3, 1.0, 0.8, 0.7, 0.0, -1.26, -2.0, -0.51, -0.49)
#: SA-G8 / SA-G9 hand series
_X2 = (0.0, 0.8, 1.3, 1.5, 1.2, 1.0, 1.1, 0.7, 0.9, 1.25, 1.4, 1.1)
_X1 = (0.0, 1.0, 0.5, 1.2, 0.3, 0.9, 0.4, 1.0, 0.6, 0.8)

_G = [
    Golden("SA-G1", {"model": "planted_factor_returns(500, 100, 3, 0.6, 77)", "k": 3}, {
        "trace": 100.0, "lambda_top3": (35.720623441650055, 14.456248053900174, 9.66320522615783),
    }, "[own] oracle", ("MS-40",), "§6.2",
        "trace C = Σλ = N; SVD λ = eigh(corrcoef) λ (rtol 1e-12); var(Y v_j) = λ_j and zero cross-covariance"),
    Golden("SA-G2", {"model": "planted_factor_returns(500, 100, 3, 0.6, 77)", "k": 3, "sign_rule": "sum > 0"}, {
        "mu_Q_sign_rule": (-0.43392969210919075, 0.09636707956001792, 0.127726776615397),
        "mu_Q_raw_svd": (-0.43392969210919075, -0.09636707956001792, -0.127726776615397),
    }, "[own] oracle", ("MS-40",), "§6.2",
        "F_AL − Y V = μ'Q per factor (a constant); the contract's printed triple [−0.43392969, −0.09636708, "
        "−0.12772678] is the reader's raw-SVD sign; under the sum > 0 sign rule factors 2 and 3 flip"),
    Golden("SA-G3", {"cases": _MP_CASES, "sigma2": 1.0, "q2": (200, 100), "T_minus_1": (100, 500)}, {
        (100, 500): (0.3055728090000842, 2.0944271909999155),
        (100, 252): (0.13694382012797274, 2.656706973522821),
        (50, 60): (0.007591474982779614, 3.6590751916838875),
        (500, 1000): (0.08578643762690492, 2.914213562373095),
        (100, 1000): (0.46754446796632404, 1.732455532033676),
        "q2_mass": 0.5, "q2_atom": 0.5, "lambda_plus_T_minus_1": 2.095723763674897,
    }, "[own] closed form", ("MS-40",), "§0.3 SA4, §6.2",
        "λ± = (1 ∓ √q)²; mass 1 and mean 1 by quad for q ≤ 1; q = 2: continuous mass 1/q and atom 1 − 1/q; "
        "q = N/(T − 1) gives λ+ 2.0957 (MS-40)"),
    Golden("SA-G4", {"planted": "planted_factor_returns(500, 100, 3, 0.6, 1000 + s)", "seeds_slow": (1000, 1200),
                     "seeds_fast": (1000, 1020), "homog": "planted_homogeneous(500, 100, 3, 0.4, 3000 + s)",
                     "het": "planted_factor_returns(500, 100, 3, 0.6, 3000 + s)", "seeds_60": (3000, 3060),
                     "noise": "pure_noise(500, 100, 5000 + s)", "seeds_noise": (5000, 5400)}, {
        "planted_k3_slow": 200, "planted_k3_fast": 20, "homog_k3": 60, "het_plain_k3": 60,
        "het_bulk_counts": {6: 4, 7: 17, 8: 26, 9: 13}, "noise_counts": {0: 366, 1: 34},
    }, "[errata-fix] MS-40 context; MC counts", ("MS-40",), "§6.2",
        "plain edge k = 3 in 200/200 (slow) and 20/20 (fast); homogeneous share .4: 3 in 60/60; the one-step "
        "bulk-mean rescaled edge over-counts on the heterogeneous model (6–9 in 60/60); pure-noise k ≥ 1 in "
        "34/400 (reported, not asserted tightly)"),
    Golden("SA-G5", {"perm": (2, 0, 1), "signs": (-1.0, 1.0, -1.0)}, {
        "order": (1, 2, 0), "perm": (2, 0, 1), "aligned_signs": (1.0, -1.0, -1.0),
    }, "[own] exact", (), "§6.2",
        "V_new = V[:, perm] · signs; Hungarian on |V' V_new| recovers perm (= argsort(order)) and the signs "
        "(aligned_signs[j] = signs[order[j]]); same-window overlaps 1"),
    Golden("SA-G6", {"model": "planted_factor_returns(500, 100, 3, 0.6, 77)", "k": 3}, {
        "cosines": (0.9986706218745119, 0.9969173142530533, 0.9957699168233249),
        "max_abs_X_T_measured": 8.673617379884035e-14,
    }, "[own] oracle", (), "§6.2",
        "cumulative residual at window end ≈ 0 with an intercept; principal-angle cosines between span(B/σ) and "
        "the PCA subspace ≥ 0.99"),
    Golden("SA-G7", {"cases": ((8.4, 0.0, 0.3), (25.2, 0.02, 0.5), (2.0, -0.01, 0.2)), "dt": "1/252"}, {
        (8.4, 0.0, 0.3): {"b": 0.9672161004820059, "sigma_eq": 0.07319250547113998},
        (25.2, 0.02, 0.5): {"b": 0.9048374180359596, "sigma_eq": 0.07042952122737639},
        (2.0, -0.01, 0.2): {"b": 0.9920949029899864, "sigma_eq": 0.1},
    }, "[spec✓ MC15] closed form", ("MS-39",), "§6.2",
        "b = e^{−κ dt}, σ_eq = σ/√(2κ); the round trip (κ, m, σ) → (a, b, Var ζ) → (κ, m, σ) is "
        "exact to rounding"),
    Golden("SA-G8", {"X": _X2, "dt": "1/252"}, {
        "a": 0.8310763438068034, "b": 0.2787587639574136, "kappa": 321.9069461570105, "m": 1.1522862286228621,
        "half_life_bars": 0.5426198209960627,
        "ddof2": {"var_zeta": 0.05382588216624832, "sigma_eq": 0.24158000842830107, "s_last": -0.2164344184066876},
        "ddof0": {"var_zeta": 0.044039358136021355, "sigma_eq": 0.21851733949297358,
                  "s_last": -0.23927725252459103},
    }, "[spec✓ MC15] linregress oracle", (), "§6.2", "hand golden X2 (reader p4 §1)"),
    Golden("SA-G9", {"X": _X1}, {"b": -0.6618962432915921, "code": "b_not_in_unit_interval"},
           "[own] rule", (), "§6.2", "b ∉ (0, 1): NaN OU fields + code, no warning"),
    Golden("SA-G10", {"fixtures": ("walks_fixture()", "coint_level100_fixture()", "high_level2000_fixture()"),
                      "eg_lags": (0, 1, 3)}, {
        "walks_eg_lag1": 0.37052728581604655, "drift_alpha_rel_measured": 4.8e-13,
        "drift_beta_rel_measured": 1.27e-14, "drift_r2_rel_measured": 2.2e-13,
    }, "[own] measurement of the 7d54a27 drift", (), "§0.3 SA1, §6.2",
        "frozen legacy lstsq OLS (LEGACY_7D54A27) vs econometrics' pivoted QR: not bit-identical; α, β rtol "
        "1e-12 + atol 1e-13·max|y|"),
    Golden("SA-G11", {"windows": (8, 60, 250)}, {"pure_rtol_infeasible_at_w8_measured": 2.5e-11},
           "[own] measurement of the 7d54a27 drift", (), "§0.3 SA1, §6.2",
           "legacy per-window mean-centred loop vs econometrics.rolling_ols; NaN masks equal"),
    Golden("SA-G12", {"X2": _X2, "explosive": "explosive_ar1_fixture(1.02, 300, 13)", "walks": "walks_fixture()"}, {
        "half_life_X2": 0.5426198209960627, "walks_half_life": math.inf, "explosive_half_life": math.inf,
    }, "[own] rules", (), "§0.3 SA1, §6.2",
        "SA1: b_AR ≥ 1 → +inf (legacy kept); b_AR ≤ 0 → NaN without a warning; else −ln 2/ln b_AR"),
    Golden("SA-G13", {"fixture": "al_window_fixture(3, 60)", "ddof": 2}, {"s_T": 1.099369023588176},
           "[own] oracle / identity", (), "§6.2", "X_T = 0 with an intercept, so s_T = −m/σ_eq"),
    Golden("SA-G14", {"s": _BAND_PATH, "bands": "AL_BANDS"}, {
        "positions": (0, 0, 1, 1, 1, 0, 0, 0, -1, -1, -1, 0, 0, 1, 1, 1, 0),
    }, "[own] oracle loop", (), "§0.3 SA3, §6.2", "strict inequalities; exact boundary values never trigger"),
    Golden("SA-G15", {"tradeable": "coint_level100_fixture()", "not_tradeable": "walks_fixture()",
                      "level": 0.05, "autolag": "AIC"}, {
        "coint_tradeable": True, "walks_tradeable": False, "walks_stat_aic": 0.33301677681813097,
        "coint_stat_aic": -10.43707798497287, "walks_legacy_eg_stat_lag1": 0.37052728581604655,
    }, "[own] rule", (), "§6.2", "Engle-Granger gate (autolag AIC picks lag 0 on both; MacKinnon 1994 N = 2)"),
    Golden("SA-G16", {"recovery": "simulate_ou_exact(20000, 25.2, 0.02, 0.5, 20261129)",
                      "bias": "ar1_window_bias_mc((8.4, 25.2, 63.0), W=60, reps=4000, seed=7)"}, {
        "recovery_b": 0.9067487557557431, "recovery_z": 0.6348781244758178,
        "mean_bias": (-0.0757041790447267, -0.06970784853864209, -0.05908905176979706),
        "kendall": (-0.06502747169076696, -0.06190853756846464, -0.055606705820236906),
        "median_kappa": (25.122156518217444, 40.65104860175621, 78.52272911042164),
        "p_valid": (0.9895, 0.9995, 1.0),
    }, "[errata-fix] MS-39; MC", ("MS-39",), "§6.2",
        "T4 OU recovery within 4 SE (z 0.63); window-60 b̂ biased down beyond Kendall's first order; MS-39 "
        "prints these at 3–4 significant digits"),
    Golden("SA-G19", {"pair": "drifting_beta_pair(1500, 20261129)", "window": 60, "q_scale": 1e-5,
                      "n_init": 60, "start": 60}, {
        "rmse_kalman": 0.01969028053952005, "rmse_rolling_ols_60": 0.10433590309075211,
        "rmse_static_ols": 0.23141338939296766,
    }, "[own] oracle", ("MS-24",), "§6.1, §6.2",
        "Kalman RMSE vs β_true < rolling-OLS (w 60) RMSE < static-OLS RMSE on t ≥ 60"),
    Golden("BBP", {"cases": ((5.0, 0.2), (2.0, 0.2), (1.3, 0.2), (20.0, 0.1))}, {
        (5.0, 0.2): 5.25, (2.0, 0.2): 2.4, (1.3, 0.2): 2.0944271909999155, (20.0, 0.1): 20.105263157894736,
    }, "[own] closed form (documentation)", ("MS-40",), "Appendix A",
        "ℓ 1.3 is below the threshold 1 + √.2 = 1.447214, so the top eigenvalue sticks to the edge"),
]

#: contract Appendix A / §6.2 golden index for this domain
GOLDENS: Mapping[str, Golden] = MappingProxyType({g.id: g for g in _G})
del _G

#: values measured at G0 with the live 7d54a27 ``dlab.statarb.hedge_ratios`` functions (numpy 2.5.5);
#: the self-test proves the frozen copies against them (rtol ≥ 1e-11 across venvs, contract §1.4)
LEGACY_7D54A27: Mapping[str, Any] = _deep_ro({
    'walks': {
        'alpha': -32.64572755072927, 'beta': -0.12087794073534766, 'r2': 0.002040463361528966,
        'beta_se': 0.06906900695695815, 'resid_ss': 873435.4060979376, 'resid_first': 32.92971294496182,
        'resid_last': -57.39645911628548, 'half_life': math.inf, 'max_abs_y': 91.25125447084343,
        'eg_lag0': 0.33301677681813097, 'eg_lag1': 0.37052728581604655, 'eg_lag3': 0.5049649071966794,
        'roll8_beta': (-0.022127530445369106, -0.7177953014139834, -0.3672651008094206),
        'roll8_alpha': (-0.7724431805154361, -45.39598115656702, -87.19930967134786), 'roll8_n_nan': 7,
        'roll60_beta': (0.2896192035351995, -0.03260521158675902, -0.2827577371101559),
        'roll60_alpha': (-0.44189634174482684, -33.49926382749202, -84.0773126437421), 'roll60_n_nan': 59,
        'roll250_beta': (0.231900874506944, 0.07053301599782107, 0.22154784907178324),
        'roll250_alpha': (-0.5920613910297196, -32.56037915360729, -74.99963927745233), 'roll250_n_nan': 249,
    },
    'coint_level100': {
        'alpha': 1.5594716698488296, 'beta': 1.5305142964136251, 'r2': 0.9770666227164795,
        'beta_se': 0.007422394597350875, 'resid_ss': 2797.057776407865, 'resid_first': 0.3880553205534909,
        'resid_last': 2.684501807869651, 'half_life': 3.140127184243848, 'max_abs_y': 199.3289721973025,
        'eg_lag0': -10.43707798497287, 'eg_lag1': -10.036665764307472, 'eg_lag3': -8.805471439348844,
        'roll8_beta': (1.2715959074722039, 0.9415601461922577, 2.3319573485683716),
        'roll8_alpha': (28.03468741488649, 68.54517172400163, -90.00123190444677), 'roll8_n_nan': 7,
        'roll60_beta': (1.2952680736642141, 1.5726217735504917, 1.6216911138389123),
        'roll60_alpha': (24.94221781829465, -2.770880173830477, -8.443930764760296), 'roll60_n_nan': 59,
        'roll250_beta': (1.4470271075333194, 1.6306276416698067, 1.5804090404533577),
        'roll250_alpha': (10.264906186203888, -9.89581693593081, -4.118274321420444), 'roll250_n_nan': 249,
    },
    'high_level2000': {
        'alpha': 66.40886716128558, 'beta': 0.6683441608971735, 'r2': 0.8163780884748579,
        'beta_se': 0.018361519079197194, 'resid_ss': 297.6600994998711, 'resid_first': -0.012966365333340946,
        'resid_last': -1.3276195608641501, 'half_life': 0.16837551799198283, 'max_abs_y': 1411.5406980795606,
        'eg_lag0': -16.93320999669438, 'eg_lag1': -12.00411881088786, 'eg_lag3': -9.308950311414424,
        'roll8_beta': (1.0725451522598572, 1.4703228506461468, 0.36887726304281443),
        'roll8_alpha': (-742.8462815301227, -1539.165006134378, 668.3805849514218), 'roll8_n_nan': 7,
        'roll60_beta': (0.8625348357477266, 0.7224873178399507, 0.5888916638139551),
        'roll60_alpha': (-322.26142502255607, -42.15187968491546, 225.81545316727716), 'roll60_n_nan': 59,
        'roll250_beta': (0.6896933213426195, 0.6770926783443061, 0.656220257915682),
        'roll250_alpha': (23.667670720765045, 48.89734576127785, 90.70886178712726), 'roll250_n_nan': 249,
    },
})
