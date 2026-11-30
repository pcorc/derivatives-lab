# %% [markdown]
# # Q calibration and box rates: Phase 7 representative outputs
#
# A `# %%` script (VS Code / Jupytext "percent" cells) that runs top to bottom headless and:
#
# 1. fits a SABR smile to synthetic quotes and checks its risk-neutral density (`cal_f1_sabr_fit_density.png`);
# 2. draws the four SABR delta conventions against the strike (`cal_f2_sabr_deltas.png`);
# 3. fits Merton jump-diffusion to a noisy synthetic three-expiry smile (`cal_f3_merton_fit.png`);
# 4. compares Heston identifiability of the joint design with single slices, ERRATA HP-30
#    (`cal_f4_heston_identifiability.png`);
# 5. shows bug #15 as a quote-design problem through sandwich SEs, ERRATA MS-34 (`cal_f5_bug15_se.png`);
# 6. builds two-sided box-spread rate curves and their deviation from reference curves
#    (`cal_f6_box_curve.png`);
# 7. prints the Forde-Jacquier long-maturity table (σ∞ against Heston ATM implied vols, ERRATA MS-02);
# 8. prints the Monte Carlo control-variate SE ladder (the ladder chart is Phase 8).
#
# Every input is synthetic with fixed seeds; every number comes from `dlab` code at run time. Figures go to
# `$DLAB_FIGURE_DIR`, or `docs/figures/calibration/` by default. Needs the [plot] extra (matplotlib).
#
# Sources: Phase 7 interface contract §10.1, §10.2, §3, §5, §6, §8, §9; SPEC_heston_pq_box_rates §6 A4,
# §8 Phases 2-3; SPEC_DERIVATIVES_LAB §2.4 (bug #15), §3.3, §3.7, §3.9, §6.7; catalog HP.C05, HP.C07,
# HP.C14, MS.C26, MS.C28; ERRATA HP-10, HP-30, MS-02, MS-09, MS-34, MS-38.

# %%
from __future__ import annotations

import math
import os
import pathlib
import sys
import warnings

try:                                   # a Windows cp1252 console cannot encode σ, Δ, Γ
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError, OSError):
    pass

import matplotlib

matplotlib.use("Agg")                  # headless

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from dlab.calibration.heston import HESTON_BOUNDS  # noqa: E402
from dlab.calibration.least_squares import IdentifiabilityWarning, QuoteSet  # noqa: E402
from dlab.calibration.merton import fit_merton  # noqa: E402
from dlab.calibration.sabr import fit_smile  # noqa: E402
from dlab.core.curves import DiscountCurve  # noqa: E402
from dlab.core.daycount import DAYS_PER_YEAR  # noqa: E402
from dlab.models import heston, merton  # noqa: E402
from dlab.models import paths  # noqa: E402
from dlab.rates import box_spreads as bx  # noqa: E402
from dlab.viz import calibration as vc  # noqa: E402
from dlab.viz.attribution import save_figure  # noqa: E402
from dlab.vol import sabr  # noqa: E402
from dlab.vol.implied import implied_vol  # noqa: E402


def _repo_root() -> pathlib.Path:
    try:
        return pathlib.Path(__file__).resolve().parents[1]
    except NameError:                  # run cell by cell in an interactive window
        cwd = pathlib.Path.cwd()
        return cwd.parent if cwd.name == "notebooks" else cwd


OUT = pathlib.Path(os.environ.get("DLAB_FIGURE_DIR")
                   or _repo_root() / "docs" / "figures" / "calibration")
ASOF = "2026-11-20T21:00:00Z"


def rule(title: str) -> None:
    print()
    print(title)
    print("=" * len(title))


def save(fig, name: str) -> None:
    path = save_figure(fig, OUT / name)
    plt.close(fig)
    print(f"wrote {name} ({path.stat().st_size:,} bytes)")


def bs_ivs(prices, S, K, tau, r, q, right):
    """Implied vols of model prices (``vol.implied_vol`` is not R1: reshape its output)."""
    iv = implied_vol(np.asarray(prices, float), S, np.asarray(K, float), tau, r, q, right)
    return np.asarray(iv, dtype=float).reshape(np.shape(K))


def otm_quotes(S, r, q, taus, kf, pricer, *, weights="vega", iv_noise=0.0, seed=None):
    """OTM quotes (put below F, call at or above) at K = F·kf per expiry, priced by ``pricer(K, tau, right)``,
    inverted to IVs and optionally perturbed by iid N(0, iv_noise²) IV noise."""
    tau_c, K_c, F_c, DF_c, right_c, iv_c = [], [], [], [], [], []
    for t in taus:
        F = S * math.exp((r - q) * t)
        K = F * np.asarray(kf, float)
        right = np.where(K >= F, "call", "put")
        iv = np.empty(K.size)
        for leg in ("call", "put"):
            m = right == leg
            if m.any():
                iv[m] = bs_ivs(pricer(K[m], t, leg), S, K[m], t, r, q, leg)
        tau_c.append(np.full(K.size, t))
        K_c.append(K)
        F_c.append(np.full(K.size, F))
        DF_c.append(np.full(K.size, math.exp(-r * t)))
        right_c.append(right)
        iv_c.append(iv)
    iv = np.concatenate(iv_c)
    if iv_noise > 0.0:
        iv = iv + iv_noise * np.random.default_rng(seed).standard_normal(iv.size)
    return QuoteSet.from_arrays(tau=np.concatenate(tau_c), K=np.concatenate(K_c), F=np.concatenate(F_c),
                                DF=np.concatenate(DF_c), right=np.concatenate(right_c), iv=iv, S=S,
                                weights=weights, asof=ASOF, underlying="SYN", snapshot_id="synthetic")


# %% [markdown]
# ## 1. SABR fit and its risk-neutral density (Figure 1)
# The MS-09 parameter set (F 0.05, α .03, β .5, ρ −.3, ν .4) at two expiries, Hagan vols on 11 strikes
# K/F ∈ [0.5, 2] plus iid N(0, 1e-4) IV noise (seed 20261201); `fit_smile` with β fixed at the truth and
# (α, ρ, ν) free ("free" mode, so the classical SEs cover α too; "atm" mode would hold σ_ATM at the noisy
# quote).

# %%
rule("1. SABR fit and density")
SABR_TRUE = {"alpha": 0.03, "beta": 0.5, "rho": -0.3, "nu": 0.4}
SABR_F, SABR_TAUS = 0.05, (1.0, 2.0)
SABR_KF = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.4, 1.6, 2.0)
SABR_SEED = 20261201
rows = []
for t in SABR_TAUS:
    K = SABR_F * np.asarray(SABR_KF)
    rows.append((np.full(K.size, t), K, np.asarray(sabr.hagan_vol(K, SABR_F, t, **SABR_TRUE), float)))
tau_s, K_s, iv_s = (np.concatenate(c) for c in zip(*rows))
iv_s = iv_s + 1e-4 * np.random.default_rng(SABR_SEED).standard_normal(iv_s.size)
SABR_Q = QuoteSet.from_arrays(tau=tau_s, K=K_s, F=SABR_F, DF=1.0, right=np.where(K_s >= SABR_F, "call", "put"),
                              iv=iv_s, S=SABR_F, weights="unit", asof=ASOF, underlying="SYN",
                              snapshot_id="synthetic:sabr")
# density=False: the density is checked on the model grid by cal_sabr_density_data below (fit_smile's own check
# also adds the quote strikes; a quote at K = F next to a grid node within rounding of F gives a spurious spike)
SABR_FIT = fit_smile(SABR_Q, beta=SABR_TRUE["beta"], mode="free", se="classical", density=False)
for t, p, child in zip(SABR_FIT.result.taus, SABR_FIT.params, SABR_FIT.result.results):
    print(f"tau {t:g}: alpha {p.alpha:.7f} ± {child.se['alpha']:.7f}, rho {p.rho:+.6f} ± {child.se['rho']:.6f}, "
          f"nu {p.nu:.6f} ± {child.se['nu']:.6f}; rmse {child.rmse_vol_pts:.4f} vol pts")
F1 = vc.cal_sabr_density_data(SABR_FIT)
print(F1.caption)
for t, ok, mass in zip(F1.taus, F1.passed, F1.mass):
    print(f"density tau {t:g}: passed {bool(ok)}, mass {mass:.6f}")
save(vc.plot_cal_sabr_density(F1), "cal_f1_sabr_fit_density.png")

# %% [markdown]
# ## 2. SABR deltas under four conventions (Figure 2)

# %%
rule("2. SABR deltas")
F2 = vc.cal_sabr_deltas_data()
print(F2.caption)
for K in (0.04, 0.05, 0.06):
    res = [float(sabr.price(F2.F, K, F2.T, F2.r, F2.alpha, F2.beta, F2.rho, F2.nu, "call", greeks=True,
                            delta_convention=c).greeks.delta) for c in F2.conventions]
    print(f"K {K:g}: " + " / ".join(f"{c} {v:.12f}" for c, v in zip(F2.conventions, res)))
save(vc.plot_cal_sabr_deltas(F2), "cal_f2_sabr_deltas.png")

# %% [markdown]
# ## 3. Merton fit (Figure 3)
# Set A (σ .15, λ .5, μ_J −.10, δ .15; S 100, r 3%, q 1%; τ .25 / .5 / 1; K/F .80 … 1.20 OTM) priced by
# `models.merton.price`, iid N(0, 0.002²) IV noise (seed 20261202); joint `fit_merton` from the
# variance-matched start and five Latin-hypercube starts.

# %%
rule("3. Merton fit")
MERTON_TRUE = {"sigma": 0.15, "lam": 0.5, "mu_j": -0.10, "delta": 0.15}
MKT = {"S": 100.0, "r": 0.03, "q": 0.01}
SET_A_TAUS = (0.25, 0.5, 1.0)
SET_A_KF = (0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20)


def merton_pricer(params):
    def price(K, tau, right):
        res = merton.price(MKT["S"], K, tau, MKT["r"], params["sigma"], MKT["q"], right, lam=params["lam"],
                           mu_j=params["mu_j"], delta=params["delta"])
        return np.asarray(res.price, float).reshape(np.shape(K))
    return price


MERTON_Q = otm_quotes(MKT["S"], MKT["r"], MKT["q"], SET_A_TAUS, SET_A_KF, merton_pricer(MERTON_TRUE),
                      iv_noise=0.002, seed=20261202)
with warnings.catch_warnings():
    warnings.simplefilter("ignore", IdentifiabilityWarning)
    MERTON_FIT = fit_merton(MERTON_Q)
mp = MERTON_FIT.params
se = MERTON_FIT.result.se
print("Merton joint fit: " + ", ".join(f"{n} {mp[n]:+.6f} ± {se[n]:.6f} (true {MERTON_TRUE[n]:+g})"
                                       for n in ("sigma", "lam", "mu_j", "delta")))
print(f"jump mean multiplier e^(mu_j + delta^2/2) = {MERTON_FIT.jump_mean_multiplier:.6f}; start "
      f"sigma0 {MERTON_FIT.start['sigma']:.6f} (fallback {MERTON_FIT.start['fallback']}); rmse "
      f"{MERTON_FIT.result.rmse_vol_pts:.4f} vol pts; cond_n {MERTON_FIT.result.cond_n:.2f}")
F3 = vc.cal_smile_fit_data(MERTON_FIT)
print(F3.caption)
save(vc.plot_cal_smile_fit(F3), "cal_f3_merton_fit.png")

# %% [markdown]
# ## 4. Heston identifiability: joint vs per slice (Figure 4, ERRATA HP-30)
# The FT-G1 design (τ .1 / .25 / .5 / 1 / 2 × 11 strikes k = 0.2√τ·linspace(−2.5, 1.5, 11), OTM) priced by
# `heston.price_grid` at κ 1.5, θ .04, ξ .6, ρ −.7, v0 .03 (S 100, r 3%, q 1%), unit weights; Jacobian
# statistics under iid IV noise 0.005 (no fit).

# %%
rule("4. Heston identifiability")
HESTON_TRUE = heston.HestonParams(kappa=1.5, theta=0.04, xi=0.6, rho=-0.7, v0=0.03)
HESTON_TAUS = (0.1, 0.25, 0.5, 1.0, 2.0)


def heston_quotes(params, taus, *, weights="unit"):
    tau_c, K_c, F_c, DF_c, right_c, iv_c = [], [], [], [], [], []
    for t in taus:
        F = MKT["S"] * math.exp((MKT["r"] - MKT["q"]) * t)
        K = F * np.exp(np.linspace(-2.5, 1.5, 11) * 0.2 * math.sqrt(t))
        right = np.where(K >= F, "call", "put")
        px = np.asarray(heston.price_grid(MKT["S"], K, t, MKT["r"], MKT["q"], right, params=params).price, float)
        iv = np.empty(K.size)
        for leg in ("call", "put"):
            m = right == leg
            iv[m] = bs_ivs(px[m], MKT["S"], K[m], t, MKT["r"], MKT["q"], leg)
        tau_c.append(np.full(K.size, t))
        K_c.append(K)
        F_c.append(np.full(K.size, F))
        DF_c.append(np.full(K.size, math.exp(-MKT["r"] * t)))
        right_c.append(right)
        iv_c.append(iv)
    return QuoteSet.from_arrays(tau=np.concatenate(tau_c), K=np.concatenate(K_c), F=np.concatenate(F_c),
                                DF=np.concatenate(DF_c), right=np.concatenate(right_c), iv=np.concatenate(iv_c),
                                S=MKT["S"], weights=weights, asof=ASOF, underlying="SYN",
                                snapshot_id="synthetic:heston")


HESTON_Q = heston_quotes(HESTON_TRUE, HESTON_TAUS)
F4 = vc.cal_identifiability_data(HESTON_Q, HESTON_TRUE, noise_sd=0.005)
print(F4.caption)
print(f"bounds (HESTON_BOUNDS): {dict(HESTON_BOUNDS)}")
print(f"joint cond_n {F4.cond_joint:.6g}; relative SE " + ", ".join(
    f"{n} {v:.4g}" for n, v in zip(F4.param_names, F4.rel_se_joint)))
for j, t in enumerate(F4.taus):
    print(f"slice tau {t:g}: cond_n all free {F4.cond_slice_free[j]:.6g}, kappa/theta held "
          f"{F4.cond_slice_fixed[j]:.6g}")
save(vc.plot_cal_identifiability(F4), "cal_f4_heston_identifiability.png")

# %% [markdown]
# ## 5. Bug #15: the quote design, not the residual space (Figure 5, ERRATA MS-34)
# Set A at the truth: single expiry τ .25 calls K 60 … 105 (step 5) vs the 27 multi-expiry OTM quotes;
# sandwich SEs under iid price noise 0.05/√12 and iid IV noise 0.01 (no fit).

# %%
rule("5. Bug #15 sandwich SEs")
K1 = np.arange(60.0, 106.0, 5.0)
F_1 = MKT["S"] * math.exp((MKT["r"] - MKT["q"]) * 0.25)
iv1 = bs_ivs(merton_pricer(MERTON_TRUE)(K1, 0.25, "call"), MKT["S"], K1, 0.25, MKT["r"], MKT["q"], "call")
SINGLE_Q = QuoteSet.from_arrays(tau=np.full(K1.size, 0.25), K=K1, F=np.full(K1.size, F_1),
                                DF=np.full(K1.size, math.exp(-MKT["r"] * 0.25)), right="call", iv=iv1,
                                S=MKT["S"], weights="unit", asof=ASOF, underlying="SYN",
                                snapshot_id="synthetic:bug15")
MULTI_Q = otm_quotes(MKT["S"], MKT["r"], MKT["q"], SET_A_TAUS, SET_A_KF, merton_pricer(MERTON_TRUE))
F5 = vc.cal_bug15_data(SINGLE_Q, MULTI_Q, MERTON_TRUE)
print(F5.caption)
for i, est in enumerate(F5.estimators):
    print(f"{est}: SE(sigma) price noise {F5.se_sigma[i, 0]:.6f}, IV noise {F5.se_sigma[i, 1]:.6f}")
print(f"ratio single price / multi IV: price noise {F5.ratio_sigma[0]:.4f}, IV noise {F5.ratio_sigma[1]:.4f}")
save(vc.plot_cal_bug15(F5), "cal_f5_bug15_se.png")

# %% [markdown]
# ## 6. Box-spread rates (Figure 6)
# Synthetic two-sided box quotes (K 100 / 125, D 25) at 30 / 91 / 182 / 365 / 730 days: the mid rate is a
# chosen reference zero curve plus a chosen funding spread, bid / ask ± a chosen half-width (bid package
# price = borrow rate, ask = lend rate). Deviations against the reference (continuous) and a T-bill-style
# curve quoted simple ACT/360 (converted through `core.curves`, never by hand).

# %%
rule("6. Box-spread rates")
BOX_ASOF = np.datetime64("2026-11-20T21:00:00.000000", "us")
BOX_PREMIUM = BOX_ASOF + np.timedelta64(1, "D")              # premium settles T+1
BOX_DAYS = (30, 91, 182, 365, 730)
REF_ZEROS = (0.0430, 0.0440, 0.0445, 0.0435, 0.0410)        # chosen OIS-style zero curve (continuous)
BOX_SPREAD, BOX_HALF = 0.0030, 0.0005                       # chosen funding spread and half-width (decimal)
D = 25.0
quotes = []
for days, z in zip(BOX_DAYS, REF_ZEROS):
    tau = days / DAYS_PER_YEAR
    payoff = BOX_PREMIUM + np.timedelta64(days, "D")
    for side, rate in (("bid", z + BOX_SPREAD + BOX_HALF), ("ask", z + BOX_SPREAD - BOX_HALF)):
        quotes.append(bx.BoxQuote(k1=100.0, k2=100.0 + D, side=side, package_price=D * math.exp(-rate * tau),
                                  source="complex_order_book", firmness="firm", timestamp=BOX_ASOF,
                                  premium_settlement=BOX_PREMIUM, payoff_settlement=payoff))
POINTS = bx.box_rate_points(quotes, asof=BOX_ASOF)
TAUS_BOX = np.array(BOX_DAYS) / DAYS_PER_YEAR
CURVES = {"ois": DiscountCurve.from_zero_rates(TAUS_BOX, REF_ZEROS),
          "tbill_act360": DiscountCurve.from_zero_rates(TAUS_BOX, REF_ZEROS, convention="simple_act360")}
F6 = vc.cal_box_curve_data(POINTS, CURVES)
print(F6.caption)
for i, t in enumerate(F6.tau):
    print(f"tau {t:.6f}: borrow {F6.rate_bid[i]:.10f}, mid {F6.rate_mid[i]:.10f}, lend {F6.rate_ask[i]:.10f}; "
          + ", ".join(f"mid - {nm} {F6.delta_mid[c, i]:+.10f}" for c, nm in enumerate(F6.ref_names)))
save(vc.plot_cal_box_curve(F6), "cal_f6_box_curve.png")

# %% [markdown]
# ## 7. Forde-Jacquier long-maturity table (ERRATA MS-02)
# σ∞ = `heston.long_maturity_atm_vol` against the forward-ATM implied vol (S = K = 100, r = q = 0) of
# `heston.price_grid` at growing maturities; never √θ for ξ > 0.

# %%
rule("7. Forde-Jacquier table")
FJ_SETS = {"ms02": (2.0, 0.04, 0.4, -0.7, 0.04), "feller_violating": (1.5, 0.06, 0.8, -0.5, 0.03),
           "small_xi": (2.0, 0.04, 0.1, 0.0, 0.04)}
FJ_T = (1.0, 5.0, 10.0, 30.0, 60.0)
print("set               sqrt(theta)  sigma_inf     " + "  ".join(f"T {t:>5g}" for t in FJ_T))
for name, (k, th, xi, rho, v0) in FJ_SETS.items():
    p = heston.HestonParams(kappa=k, theta=th, xi=xi, rho=rho, v0=v0)
    s_inf = heston.long_maturity_atm_vol(p)
    px = np.asarray(heston.price_grid(100.0, 100.0, np.asarray(FJ_T), 0.0, 0.0, "call", params=p).price, float)
    ivs = bs_ivs(px, 100.0, np.full(len(FJ_T), 100.0), np.asarray(FJ_T), 0.0, 0.0, "call")
    print(f"FJ {name:<16s} {math.sqrt(th):.10f} {s_inf:.10f} " + " ".join(f"{v:.10f}" for v in ivs))

# %% [markdown]
# ## 8. Monte Carlo SE ladder (ERRATA MS-38; the ladder chart is Phase 8)
# Black-Scholes ATM call S = K = 100, T 1, r 8%, q 3%, σ 25%; 52 hedge dates; 20,000 paths per rung;
# fixed betas; seed 20261203.

# %%
rule("8. MC SE ladder")
LADDER = paths.se_ladder(100.0, 100.0, 1.0, 0.08, 0.25, 0.03, "call", n_steps=52, n_paths=20_000,
                         seed=20261203)
print(f"rung                    price    stderr        VRF (measure {LADDER.measure}; {LADDER.n_paths:,} paths, "
      f"{LADDER.n_steps} steps; fixed betas)")
for name, p, s, v in zip(LADDER.estimators, LADDER.price, LADDER.stderr, LADDER.vrf):
    print(f"ladder {name:<16s} {p:.6f} {s:.6f} {v:10.2f}")
print(f"figures written to {OUT}")
