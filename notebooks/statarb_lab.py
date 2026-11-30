# %% [markdown]
# # Statistical-arbitrage lab: Phase 8 representative outputs
#
# A `# %%` script (VS Code / Jupytext "percent" cells) that runs top to bottom headless and:
#
# 1. extracts the factors of a planted 3-factor return panel by correlation PCA and counts them against the
#    Marchenko-Pastur edge, ERRATA MS-40 (`sa_f1_scree.png`, `sa_f2_mp_histogram.png`);
# 2. builds Avellaneda-Lee eigenportfolios (UNVERIFIED presets) and the factor residuals;
# 3. computes rolling eigenportfolio factor returns, the AL s-score of every name and the band positions
#    (`sa_f3_s_score.png`);
# 4. recovers an OU process from growing samples and shows the short-window bias of ERRATA MS-39
#    (`sa_f4_ou_recovery.png`);
# 5. screens two pairs with the Engle-Granger gate and runs the EC7 static hedge ratio and the SA1 half-life;
# 6. tracks a drifting hedge ratio (β 0.8 → 1.3) with the static OLS, rolling OLS, Kalman and quantile rungs
#    (the MASTER Phase 4 demo, `sa_f5_hedge_tracking.png`).
#
# Every input is synthetic with fixed seeds; every number comes from `dlab` code at run time. Figures go to
# `$DLAB_FIGURE_DIR`, or `docs/figures/statarb/` by default. `STATARB_QUICK=1` runs a reduced version (smaller
# panels and Monte Carlo) for the smoke test. Needs the [plot] extra (matplotlib).
#
# Sources: Phase 8 interface contract §6.1, §6.2, §0.3 SA1–SA7, FG1, FG2; SPEC_DERIVATIVES_LAB §3.11, §6.11, §8
# Phase 4; catalog MS.C31, MS.C32, MS.C33; ERRATA MC15, MS-24, MS-39, MS-40.

# %%
from __future__ import annotations

import math
import os
import pathlib
import sys

try:                                   # a Windows cp1252 console cannot encode κ, σ, β
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError, OSError):
    pass

import matplotlib

matplotlib.use("Agg")                  # headless

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from dlab.core.daycount import SESSIONS_PER_YEAR  # noqa: E402
from dlab.statarb import cointegration as co  # noqa: E402
from dlab.statarb import factors as fa  # noqa: E402
from dlab.statarb.hedge_ratios import half_life, ols_hedge_ratio  # noqa: E402
from dlab.viz import statarb as vs  # noqa: E402
from dlab.viz.attribution import save_figure  # noqa: E402


def _repo_root() -> pathlib.Path:
    try:
        return pathlib.Path(__file__).resolve().parents[1]
    except NameError:                  # run cell by cell in an interactive window
        cwd = pathlib.Path.cwd()
        return cwd.parent if cwd.name == "notebooks" else cwd


OUT = pathlib.Path(os.environ.get("DLAB_FIGURE_DIR") or _repo_root() / "docs" / "figures" / "statarb")
QUICK = os.environ.get("STATARB_QUICK", "") == "1"
DT = 1.0 / SESSIONS_PER_YEAR
print(f"figures -> {OUT}  (quick mode: {QUICK})")


def rule(title: str) -> None:
    print()
    print(title)
    print("=" * len(title))


def save(fig, name: str) -> None:
    path = save_figure(fig, OUT / name)
    plt.close(fig)
    print(f"wrote {name} ({path.stat().st_size:,} bytes)")


def planted_panel(T: int, N: int, k: int, seed: int, kappa_range=(20.0, 60.0), idio_sd=0.02):
    """R = F B' + dX: k market-like factors (decimal returns ~1% per bar) plus OU idiosyncratic increments."""
    rng = np.random.default_rng(seed)
    B = rng.standard_normal((N, k)) * 0.6
    B[:, 0] = np.abs(B[:, 0]) + 0.5
    F = rng.standard_normal((T, k)) * 0.01
    kap = rng.uniform(*kappa_range, N)
    b = np.exp(-kap * DT)
    sz = idio_sd * np.sqrt(1.0 - b * b)
    X = np.zeros((T + 1, N))
    for t in range(1, T + 1):
        X[t] = b * X[t - 1] + sz * rng.standard_normal(N)
    return F @ B.T + np.diff(X, axis=0), kap


# %% [markdown]
# ## 1. Correlation PCA and the Marchenko-Pastur factor count
# The noise edge is λ+ = σ²(1 + √q)² with q = N/T (the spec's "T/N" is the inverse ratio, ERRATA MS-40); the
# margins λ_j − λ+ say how far each eigenvalue stands above it.

# %%
rule("1. Correlation PCA and MP factor count")
T1, N1 = (300, 40) if QUICK else (500, 100)
R1, kap1 = planted_panel(T1, N1, 3, seed=20261201)
pca = fa.corr_pca(R1)
count = fa.n_factors(pca.eigenvalues, pca.n_obs, n_assets=pca.n_assets)
print(f"panel T {T1}, N {N1}: q = {count.q:.6f}, lambda+ = {count.lambda_plus:.9f}, k = {count.k}")
print("top eigenvalues: " + ", ".join(f"{v:.6f}" for v in np.asarray(pca.eigenvalues)[:5]))
print("margins: " + ", ".join(f"{v:.6f}" for v in np.asarray(count.margins)[:5]))
print(f"trace = {float(np.sum(pca.eigenvalues)):.9f} (= N)")
save(vs.plot_sa_scree(vs.sa_scree_data(pca, n_show=min(30, N1))), "sa_f1_scree.png")
save(vs.plot_sa_mp_histogram(vs.sa_mp_histogram_data(pca)), "sa_f2_mp_histogram.png")

# %% [markdown]
# ## 2. Eigenportfolios and factor residuals
# AL weights Q = v/σ_i (UNVERIFIED preset); the factor returns R Q differ from the standardized Y V by μ'Q.

# %%
rule("2. Eigenportfolios and residuals")
ep = fa.eigenportfolios(pca, count.k)
F1 = np.asarray(fa.factor_returns(R1, ep))
res = fa.factor_residuals(R1, F1)
offset = F1 - np.asarray(fa.factor_returns(R1, ep, standardized=True))
print(f"eigenportfolios k {ep.k}, preset {ep.preset}")
print("mu'Q per factor: " + ", ".join(f"{v:.9f}" for v in offset[0]))
print(f"median residual r2 {float(np.median(res.r2)):.4f}; max |sum of residuals| "
      f"{float(np.max(np.abs(np.asarray(res.resid).sum(axis=0)))):.3e}")

# %% [markdown]
# ## 3. Rolling factor returns, s-scores and band positions
# Weights are re-estimated on each trailing window (t − W, t] and aligned window to window; the s-score at t
# uses bar t (act at t + 1); no P&L, costs or borrow.

# %%
rule("3. Rolling s-score and bands")
T3, N3, W = (220, 15, 60) if QUICK else (500, 40, 60)
R3, kap3 = planted_panel(T3, N3, 3, seed=20261202)
F3, aligns = co.rolling_eigenportfolio_returns(R3, window=W, k=3)
valid = slice(W - 1, None)
ss = co.rolling_s_score(R3[valid], F3[valid], window=W)
bands = co.band_signals(ss.s)
print(f"rolling window {W}: s-score rows {ss.s.shape[0]}, first valid row {ss.diagnostics['first_valid_index']}, "
      f"b not in (0, 1): {ss.diagnostics['n_not_in_unit_interval']}")
print(f"max |X_last| {ss.diagnostics['max_abs_X_last']:.3e} (s = -m/sigma_eq identity)")
print(f"band opens {bands.diagnostics['n_opens']}, closes {bands.diagnostics['n_closes']}")
min_overlap = min(a.diagnostics["min_overlap"] for a in aligns if a is not None)
print(f"minimum aligned eigenvector overlap {min_overlap:.4f}")
save(vs.plot_sa_s_score(vs.sa_s_score_data(ss, bands, column=0)), "sa_f3_s_score.png")

# %% [markdown]
# ## 4. OU recovery and the short-window bias (MC15, MS-39)

# %%
rule("4. OU recovery")
KAPPA, M, SIGMA = 25.2, 0.02, 0.5
n4 = 5000 if QUICK else 20000
rng4 = np.random.default_rng(20261129)
b4 = math.exp(-KAPPA * DT)
sz4 = math.sqrt(SIGMA ** 2 * (1.0 - b4 * b4) / (2.0 * KAPPA))
eps = rng4.standard_normal(n4)
X4 = np.empty(n4)
X4[0] = M
for t in range(1, n4):
    X4[t] = M * (1.0 - b4) + b4 * X4[t - 1] + sz4 * eps[t]
fit = co.ou_from_ar1(X4)
print(f"exact OU n {n4}: b {fit.b:.9f} (true {b4:.9f}), kappa {fit.kappa:.4f}, m {fit.m:.5f}, "
      f"sigma {fit.sigma:.5f}, half-life {fit.half_life_bars:.3f} bars")
save(vs.plot_sa_ou_recovery(vs.sa_ou_recovery_data(X4, kappa=KAPPA, m=M, sigma=SIGMA,
                                                   lengths=(60, 120, 250, 500, 1000, 2000, 5000, 20000))),
     "sa_f4_ou_recovery.png")
reps = 500 if QUICK else 4000
rng_mc = np.random.default_rng(7)
for kappa in (8.4, 25.2, 63.0):
    b = math.exp(-kappa * DT)
    sz = math.sqrt((1.0 - b * b) / (2.0 * kappa)) * 0.3
    Z = rng_mc.standard_normal((reps, 62))
    x = np.empty((reps, 61))
    x[:, 0] = Z[:, 0] * sz / math.sqrt(1.0 - b * b)
    for t in range(1, 61):
        x[:, t] = b * x[:, t - 1] + Z[:, t + 1] * sz
    bs = np.array([co.ou_from_ar1(row).b for row in x])
    print(f"window 60, kappa {kappa:g}: mean bias {bs.mean() - b:+.4f} (Kendall {-(1 + 3 * b) / 60:+.4f}), "
          f"median kappa-hat {np.median(-np.log(bs[(bs > 0) & (bs < 1)]) / DT):.1f}, reps {reps}")

# %% [markdown]
# ## 5. Engle-Granger gate, EC7 hedge ratio and the SA1 half-life

# %%
rule("5. Cointegration gate")
rng5 = np.random.default_rng(11)
x5 = 100 + np.cumsum(rng5.standard_normal(1000))
u5 = np.zeros(1000)
e5 = rng5.standard_normal(1000)
for t in range(1, 1000):
    u5[t] = 0.8 * u5[t - 1] + e5[t]
y5 = 5 + 1.5 * x5 + u5
rng5w = np.random.default_rng(2)
yw = np.cumsum(rng5w.standard_normal(1500))
xw = np.cumsum(rng5w.standard_normal(1500))
for name, (yy, xx) in (("cointegrated", (y5, x5)), ("walks", (yw, xw))):
    g = co.cointegration_gate(yy, xx)
    h = ols_hedge_ratio(yy, xx)
    print(f"{name}: tradeable {g.tradeable}, stat {g.stat:.6f}, pvalue {g.pvalue:.6g}, lag {g.usedlag}; "
          f"beta {h.beta:.9f}, half-life {half_life(h.residuals):.6f} bars")

# %% [markdown]
# ## 6. Drifting hedge ratio: Kalman vs OLS (MASTER Phase 4)

# %%
rule("6. Hedge tracking")
rng6 = np.random.default_rng(20261129)
n6 = 1500
x6 = 100.0 + np.cumsum(rng6.standard_normal(n6))
beta6 = np.linspace(0.8, 1.3, n6)
y6 = 2.0 + beta6 * x6 + 0.5 * rng6.standard_normal(n6)
ht = vs.sa_hedge_tracking_data(y6, x6, beta_true=beta6)
print(f"RMSE kalman {ht.rmse['kalman']:.9f}, rolling_ols {ht.rmse['rolling_ols']:.9f}, "
      f"static_ols {ht.rmse['static_ols']:.9f} (t >= {ht.common_start})")
print("quantile fan betas: " + ", ".join(f"{t:g}: {b:.6f}" for t, b in zip(ht.taus, ht.beta_quantile)))
save(vs.plot_sa_hedge_tracking(ht), "sa_f5_hedge_tracking.png")
print()
print("done")
