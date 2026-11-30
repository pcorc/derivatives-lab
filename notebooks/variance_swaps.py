# %% [markdown]
# # Variance swaps: worked example and Figures 1-5
#
# A `# %%` script (VS Code / Jupytext "percent" cells) that runs top to bottom headless and:
#
# 1. prints the worked example of SPEC_variance_swaps §8 Phase 1 with hand-checkable numbers:
#    terms → notional (G05) → realized accrual (G01) → expiry payoff → seasoned mark (G06) → the
#    payoff / tangent / gap table of contract §4.6;
# 2. builds Figures 1-4 from `dlab.viz.varswaps` (payoff convexity; strip weights and the
#    aggregate dollar gamma, ERRATA VS-11; hedged gamma P&L with the exact E[accumulator];
#    log-contract replication error and strip error) and prints their key numbers;
# 3. builds Figure 5 (Phase 7): the Jensen gap K_var − K_vol under Heston from
#    `dlab.varswaps.convexity` (exact K_vol, Brockhaus-Long, the ρ = 0 ATM implied vol);
# 4. writes `vs_f1_payoff_convexity.png` … `vs_f5_jensen_gap.png` to `$DLAB_FIGURE_DIR`,
#    or `docs/figures/variance_swaps/` by default.
#
# Every number comes from `dlab` code at run time; nothing is typed in from the spec. All
# parameters are chosen (owner question §14 #25) and the captions say so. Needs the [plot] extra (matplotlib).
#
# Sources: Phase 5 interface contract §10, §4.6; Phase 7 interface contract §10.1 (F5); SPEC_variance_swaps §4, §8 Phases 1 and 4;
# specs/COMPONENT_CATALOG.md VS.C16, VS.C17; ERRATA VS-03, VS-04, VS-06, VS-07, VS-11, VS-14,
# VS-15; VS-08, VS-10, VS-19, VS-24 (F5); verified claims VS1, VS2, VS14.

# %%
from __future__ import annotations

import math
import os
import pathlib
import sys

try:                                   # a Windows cp1252 console cannot encode σ, Δ, Γ
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError, OSError):
    pass

import matplotlib

matplotlib.use("Agg")                  # headless

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from dlab.varswaps import notional  # noqa: E402
from dlab.varswaps.conventions import VarSwapTerms  # noqa: E402
from dlab.varswaps.mtm import mark_variance_swap  # noqa: E402
from dlab.varswaps.realized import realized_variance  # noqa: E402
from dlab.viz import varswaps as vv  # noqa: E402
from dlab.viz.attribution import save_figure  # noqa: E402


def _repo_root() -> pathlib.Path:
    try:
        return pathlib.Path(__file__).resolve().parents[1]
    except NameError:                  # run cell by cell in an interactive window
        cwd = pathlib.Path.cwd()
        return cwd.parent if cwd.name == "notebooks" else cwd


OUT = pathlib.Path(os.environ.get("DLAB_FIGURE_DIR")
                   or _repo_root() / "docs" / "figures" / "variance_swaps")


def rule(title: str) -> None:
    print()
    print(title)
    print("=" * len(title))


def save(fig, name: str) -> None:
    path = save_figure(fig, OUT / name)
    plt.close(fig)
    print(f"wrote {name} ({path.stat().st_size:,} bytes)")


# %% [markdown]
# ## 1. Worked example (contract units: vol pts, var pts; A = 252)
# A long variance swap struck at K = 20 vol pts with vega notional 100,000 per vol pt; three
# close-to-close returns on the closes 100, 101, 99, 100 with N_exp = 3; then a seasoned mark
# halfway through a 252-session swap.

# %%
rule("1. Worked example (SPEC_variance_swaps §8 Phase 1)")
TERMS = VarSwapTerms(strike_vol_pts=20.0, notional_vega=100_000.0, N_exp=3)
print(f"terms: K {TERMS.strike_vol_pts:g} vol pts (K² {TERMS.strike_var_pts:g} var pts), N_vega "
      f"{TERMS.N_vega:,.0f} per vol pt, A {TERMS.A}, N_exp {TERMS.N_exp}")
print(f"N_var = N_vega / (2K) = {TERMS.N_var:,.6f} per var pt")
CLOSES = [100.0, 101.0, 99.0, 100.0]
RV = realized_variance(CLOSES, A=TERMS.A, N_exp=TERMS.N_exp)
print(f"closes {', '.join(f'{c:g}' for c in CLOSES)}: log returns "
      f"{' / '.join(f'{x:+.10f}' for x in RV.log_returns)}")
print(f"daily accrual 1e4·A·r²/N_exp (var pts): {' / '.join(f'{a:.10f}' for a in RV.accrual)}")
print(f"realized variance (A/N_exp) = {RV.var_points:.10f} var pts = "
      f"{math.sqrt(RV.var_points):.10f} vol pts (measure {RV.measure})")
PAYOFF = float(notional.payoff(math.sqrt(RV.var_points), strike_vol_pts=TERMS.strike_vol_pts,
                               notional_variance=TERMS.N_var))
EXPIRY = mark_variance_swap(TERMS, realized_elapsed=RV, fair_var_pts_remaining=math.nan,
                            discount=1.0)
print(f"expiry payoff N_var (σ_R² − K²) = {PAYOFF:,.6f} (mark at n_t = N_exp: "
      f"{EXPIRY.value:,.6f}; the remaining fair variance is not used at expiry)")
SEASONED = VarSwapTerms(strike_vol_pts=20.0, notional_variance=2500.0, N_exp=252)
MARK_DF1 = mark_variance_swap(SEASONED, realized_elapsed=625.0, n_elapsed=126,
                              fair_var_pts_remaining=324.0, discount=1.0)
MARK_R5 = mark_variance_swap(SEASONED, realized_elapsed=625.0, n_elapsed=126,
                             fair_var_pts_remaining=324.0, discount=math.exp(-0.05 * 0.5))
print("seasoned mark (G06): N_var 2,500, n_t 126 of N_exp 252 (w 0.5), σ²_0,t 625 var pts "
      "(elapsed basis A/n_t), K²_t,T 324 var pts (K_t,T 18), K² 400")
print(f"  V_t = N_var·DF·[w σ²_0,t + (1 − w) K²_t,T − K²]: DF 1: {MARK_DF1.value:,.6f}; "
      f"r 5%, τ 0.5 (DF {math.exp(-0.05 * 0.5):.12f}): {MARK_R5.value:,.6f}")
print(f"  legs (DF 1): realized {MARK_DF1.realized_leg:,.2f} + remaining "
      f"{MARK_DF1.remaining_leg:,.2f} + strike {MARK_DF1.strike_leg:,.2f}; labels "
      f"{dict(MARK_DF1.measures)['value']}")
print("expiry payoff table (K 20 vol pts, N_var 2,500): σ_R → payoff / tangent / gap")
for s in (10.0, 15.0, 20.0, 25.0, 35.0):
    kw = {"strike_vol_pts": 20.0, "notional_variance": 2500.0}
    p, t, g = (float(f(s, **kw)) for f in (notional.payoff, notional.tangent_payoff,
                                          notional.linearization_gap))
    print(f"  σ_R {s:>4g}: payoff {p:>16,.6f}  tangent {t:>16,.6f}  gap {g:>14,.6f}")

# %% [markdown]
# ## 2. Figure 1: payoff convexity

# %%
rule("2. Figure 1: payoff convexity")
F1 = vv.vs_payoff_data()
print(F1.caption)
save(vv.plot_vs_payoff(F1), "vs_f1_payoff_convexity.png")

# %% [markdown]
# ## 3. Figure 2: strip weights and the aggregate dollar gamma (ERRATA VS-11)

# %%
rule("3. Figure 2: strip weights and dollar gamma")
F2 = vv.vs_strip_weights_data()
print(F2.caption)
print("ATM dollar gamma ΓS² at S = K = "
      f"{' / '.join(f'{k:g}' for k in F2.gamma_strikes)}: "
      f"{' / '.join(f'{v:.10f}' for v in F2.atm_dollar_gamma)} (∝ K)")
for S in (F2.aggregate_spots[0], F2.S, F2.aggregate_spots[-1]):
    i = int(np.argmin(np.abs(F2.aggregate_spots - S)))
    print(f"aggregate ∫ΓS²/K² dK at S {S:g}: quadrature {F2.aggregate_continuous[i]:.12f}, "
          f"strike-grid sum {F2.aggregate_discrete[i]:.12f}, e^(−rT) {F2.aggregate_target:.12f}")
F2_RQ = vv.vs_strip_weights_data(r=0.05, q=0.02, strikes=np.arange(10.0, 1000.0, 0.5))
print(f"r 5%, q 2% on arange(10, 1000, 0.5): aggregate quadrature at S {F2_RQ.S:g} = "
      f"{F2_RQ.aggregate_continuous[30]:.12f} vs e^(−rT) = {F2_RQ.aggregate_target:.12f}; max "
      f"|sum/e^(−rT) − 1| over S ∈ [50, 200] = "
      f"{np.max(np.abs(F2_RQ.aggregate_discrete / F2_RQ.aggregate_target - 1.0)):.1e}")
save(vv.plot_vs_strip_weights(F2), "vs_f2_strip_weights.png")

# %% [markdown]
# ## 4. Figure 3: delta-hedged gamma P&L with the exact E[accumulator]

# %%
rule("4. Figure 3: gamma P&L")
F3 = vv.vs_gamma_pnl_data()
print(F3.caption)
for i, s in enumerate(F3.sigma_reals):
    print(f"σ_real {s:g}: E[acc] {F3.expected_accumulator[i]:+.10f} (continuous "
          f"{F3.continuous_accumulator[i]:+.10f}); P&L mean {F3.pnl_mean[i]:+.6f} ± "
          f"{F3.pnl_stderr[i]:.6f}, sd {F3.pnl_sd[i]:.6f}; accumulator z {F3.accumulator_z[i]:+.2f}")
print(f"chosen: {dict(F3.diagnostics['chosen'])} (μ, r, q stated, never implicit)")
save(vv.plot_vs_gamma_pnl(F3), "vs_f3_gamma_pnl.png")

# %% [markdown]
# ## 5. Figure 4: replication error vs rebalancing and strip error vs ΔK

# %%
rule("5. Figure 4: replication convergence")
F4 = vv.vs_replication_error_data()
print(F4.caption)
for i, n in enumerate(F4.n_grid):
    print(f"n {int(n):>5}: exact rms vs RV {F4.exact_rms_vs_rv[i]:.10e} (MC {F4.rms_vs_rv[i]:.4e}); "
          f"vs σ² {F4.exact_rms_vs_sigma2[i]:.10e} (MC {F4.rms_vs_sigma2[i]:.4e})")
for j, dk in enumerate(F4.dK_grid):
    print(f"ΔK {dk:>5g}: strip error σ²_MF − σ² {F4.strip_error[j]:+.10e} (Richardson "
          f"{F4.discretization_estimate[j]:+.4e}, truncation {F4.truncation_estimate[j]:+.2e})")
print(f"slopes: rms vs RV {F4.rms_slope_rv:.4f} (exact {F4.exact_slope_rv:.4f}), vs σ² "
      f"{F4.rms_slope_sigma2:.4f} (exact {F4.exact_slope_sigma2:.4f}), strip {F4.strip_slope:.4f}")
save(vv.plot_vs_replication_error(F4), "vs_f4_replication_error.png")

# %% [markdown]
# ## 6. Figure 5: the Jensen gap K_var − K_vol under Heston (Phase 7)
# The exact volatility-swap strike K_vol = 100 E√X (CIR Laplace transform, `varswaps.convexity`), its
# Brockhaus-Long approximation (with the exact Var X) and the variance-swap strike K_var = 100 √(E X)
# against the vol-of-vol ξ (κ 2, θ = v0 0.04, T 1; ERRATA VS-08, VS-19, VS-24), with the ρ = 0 Heston
# ATM implied vol (Carr-Lee, VS-10).

# %%
rule("6. Figure 5: Jensen gap under Heston")
F5 = vv.vs_jensen_gap_data()
print(F5.caption)
for x in (0.1, 0.4, 0.8, 1.2):
    i = int(np.argmin(np.abs(F5.xi - x)))
    atm = "" if F5.atm_iv is None else f", ATM IV {F5.atm_iv[i]:.6f}"
    print(f"xi {F5.xi[i]:.4f}: K_vol exact {F5.k_vol_exact[i]:.9f}, Brockhaus-Long {F5.k_vol_bl[i]:.9f}, gap "
          f"{F5.gap_exact[i]:.6f} vol pts, sd(X)/E(X) {F5.sd_over_mean[i]:.4f}{atm}")
print(f"K_var {F5.k_var:.9f} vol pts; Feller boundary xi = sqrt(2 kappa theta) = {F5.feller_xi:.6f}")
save(vv.plot_vs_jensen_gap(F5), "vs_f5_jensen_gap.png")
print(f"figures written to {OUT}")
