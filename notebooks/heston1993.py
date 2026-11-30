# %% [markdown]
# # Heston (1993): Table 1, the caption anchors and Figures 1-4
#
# A `# %%` script (VS Code / Jupytext "percent" cells) that runs top to bottom headless and:
#
# 1. prints the Table 1 parameter set (S = 100 assumed: the paper does not print it) and its Feller margin;
# 2. prints the cumulants of the 6-month log return x = ln(S_T/S_0) for the six figure cases (Cauchy contour FFT;
#    ξ = 0 is exactly Gaussian, ERRATA HP-24) and the ξ-ratio of the excess kurtosis (≈ 4, HP-12);
# 3. prints the caption anchors: sd(x) over the life "7.10%", "7.04%", "7.07%" (not annual vols) and the
#    matched Black-Scholes ATM values "$2.83", "$2.81", "$2.82" (not Heston prices; HP-05), the Fig 4 "12.82"
#    print read as 2.82 (HP-06), and the negative control (7.10% fed to Black-Scholes as an annual vol gives
#    about $2.00);
# 4. draws Fig 1 (densities for ρ −0.5 / 0 / +0.5, standardized, HP-07) with the tail masses beyond ±2.5 sd
#    (`h93_fig1_densities_rho.png`);
# 5. draws Fig 2 (Heston − matched BS against the spot for ρ ±0.5) and prints its extremes (`h93_fig2_price_diff_rho.png`);
# 6. draws Fig 3 (densities for ξ 0 / 0.2 / 0.4) and prints the ρ = 0 implied-vol symmetry in k (HP-03, HP-25)
#    (`h93_fig3_densities_xi.png`);
# 7. draws Fig 4 (Heston − matched BS for ξ 0.1 / 0.2 at ρ = 0) and prints its extremes (`h93_fig4_price_diff_xi.png`).
#
# Every number comes from `dlab` code at run time (no randomness). Figures go to `$DLAB_FIGURE_DIR`, or
# `docs/figures/heston1993/` by default. `DLAB_HESTON1993_QUICK=1` uses coarser grids (the smoke test). Needs the [plot]
# extra (matplotlib).
#
# Sources: Phase 8 interface contract §5.1, §5.2 H93-G14, FG2; SPEC_heston_pq_box_rates §4.0-§4.4, §8 Phase 4;
# catalog HP.C03, HP.C17; Heston (1993) Table 1, Figs 1-4; ERRATA HP-03, HP-05, HP-06, HP-07, HP-08, HP-12, HP-24,
# HP-25, HP-34.

# %%
from __future__ import annotations

import math
import os
import pathlib
import sys

try:                                   # a Windows cp1252 console cannot encode σ, ξ, κ
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError, OSError):
    pass

import matplotlib

matplotlib.use("Agg")                  # headless

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from dlab.models import heston  # noqa: E402
from dlab.viz import heston93 as vh  # noqa: E402
from dlab.viz.attribution import save_figure  # noqa: E402


def _repo_root() -> pathlib.Path:
    try:
        return pathlib.Path(__file__).resolve().parents[1]
    except NameError:                  # run cell by cell in an interactive window
        cwd = pathlib.Path.cwd()
        return cwd.parent if cwd.name == "notebooks" else cwd


OUT = pathlib.Path(os.environ.get("DLAB_FIGURE_DIR") or _repo_root() / "docs" / "figures" / "heston1993")
QUICK = os.environ.get("DLAB_HESTON1993_QUICK") == "1"
Z = np.linspace(-4.5, 4.5, 61 if QUICK else 181)
S_GRID = np.arange(70.0, 140.0 + 1e-9, 1.0 if QUICK else 0.5)


def rule(title: str) -> None:
    print()
    print(title)
    print("=" * len(title))


def save(fig, name: str) -> None:
    path = save_figure(fig, OUT / name)
    plt.close(fig)
    print(f"wrote {name} ({path.stat().st_size:,} bytes)")


print(f"figure directory: {OUT}")
print(f"quick mode: {QUICK}")

# %% [markdown]
# ## 1. Table 1

# %%
rule("1. Table 1")
P = heston.HESTON93_TABLE1
M = heston.HESTON93_MARKET
print(f"kappa {P.kappa:g}, theta {P.theta:g}, xi {P.xi:g}, rho {P.rho:g}, v0 {P.v0:g} ({P.measure})")
print(f"S {M['S']:g} (assumed, not printed), K {M['K']:g}, T {M['T']:g} years, r {M['r']:g}, q {M['q']:g}")
print(f"Feller 2 kappa theta - xi^2 = {P.feller_margin:.4f} (satisfied: {P.feller_ok})")

# %% [markdown]
# ## 2. Cumulants of the 6-month log return

# %%
rule("2. Cumulants")
print(f"{'case':<9s} {'kappa1':>12s} {'kappa2':>14s} {'kappa3':>14s} {'kappa4':>14s} {'skew':>9s} {'ex.kurt':>9s}")
KURT = {}
for case in ("rho-0.5", "rho0", "rho+0.5", "xi0", "xi0.2", "xi0.4"):
    c = heston.log_return_cumulants(M["T"], params=P.replace(**dict(vh.H93_CASES[case])))
    k = c.kappa
    KURT[case] = c.excess_kurtosis
    print(f"{case:<9s} {k[0]:12.6e} {k[1]:14.8e} {k[2]:14.6e} {k[3]:14.6e} {c.skewness:+9.6f} "
          f"{c.excess_kurtosis:9.6f}  ({c.diagnostics['code']})")
print(f"excess kurtosis ratio xi 0.2 / xi 0.1 = {KURT['xi0.2'] / KURT['rho0']:.4f} (~4: proportional to xi^2, HP-12)")

# %% [markdown]
# ## 3. Caption anchors (HP-05, HP-06)

# %%
rule("3. Caption anchors")
A = vh.h93_anchor_data()
for j, case in enumerate(A.cases):
    print(f"{A.figures[j]} {case:<8s}: sd {A.sd_percent[j]:.4f}% -> 2 dp \"{A.percent_strings[j]}\"; matched "
          f"annual vol {A.matched_vol[j]:.6f}; BS ATM {A.bs_matched_atm[j]:.6f} -> 2 dp \"{A.dollar_strings[j]}\"; "
          f"Heston ATM {A.heston_atm[j]:.6f}")
print("Fig 4 printed '12.82' is read as 2.82: the matched Black-Scholes ATM value (HP-06, unverifiable until a "
      "clean copy of the paper)")
print(f"negative control: BS ATM at {100 * A.negative_control_vol:.2f}% read as an annual vol = "
      f"{A.negative_control:.6f} (about $2.00, not $2.83)")

# %% [markdown]
# ## 4. Fig 1: correlation and skew

# %%
rule("4. Fig 1")
F1 = vh.h93_fig1_data(z=Z)
for j, case in enumerate(F1.cases):
    print(f"{case:<8s}: mean {F1.mean[j]:+.6f}, sd {F1.sd[j]:.6f}, skew {F1.skewness[j]:+.6f}, tails beyond "
          f"2.5 sd left {F1.tail_left[j]:.6f} / right {F1.tail_right[j]:.6f}")
save(vh.plot_h93_fig1(F1), "h93_fig1_densities_rho.png")

# %% [markdown]
# ## 5. Fig 2: Heston − matched Black-Scholes, ρ ±0.5

# %%
rule("5. Fig 2")
F2 = vh.h93_fig2_data(S_grid=S_GRID)
for j, case in enumerate(F2.cases):
    print(f"{case:<8s}: min {F2.min[j]:+.6f} at S {F2.argmin_S[j]:g}, max {F2.max[j]:+.6f} at S "
          f"{F2.argmax_S[j]:g}, ATM {F2.atm[j]:+.6f}, sign changes {F2.sign_changes[j]}")
save(vh.plot_h93_fig2(F2), "h93_fig2_price_diff_rho.png")

# %% [markdown]
# ## 6. Fig 3: vol-of-vol and kurtosis; the ρ = 0 IV symmetry

# %%
rule("6. Fig 3")
F3 = vh.h93_fig3_data(z=Z)
for j, case in enumerate(F3.cases):
    print(f"{case:<8s}: sd*p at z 0 {F3.at_z0[j]:.6f}, skew {F3.skewness[j]:+.6f}, excess kurtosis "
          f"{F3.excess_kurtosis[j]:.6f}")
for i, k in enumerate(F3.iv_k):
    print(f"IV symmetry xi 0.4, k {k:g}: iv(+k) {F3.iv_plus[i]:.12f}, iv(-k) {F3.iv_minus[i]:.12f}, "
          f"gap {abs(F3.iv_plus[i] - F3.iv_minus[i]):.1e}")
save(vh.plot_h93_fig3(F3), "h93_fig3_densities_xi.png")

# %% [markdown]
# ## 7. Fig 4: Heston − matched Black-Scholes, ξ 0.1 / 0.2

# %%
rule("7. Fig 4")
F4 = vh.h93_fig4_data(S_grid=S_GRID)
for j, case in enumerate(F4.cases):
    print(f"{case:<8s} (matched sd {F4.sd_percent[j]:.2f}%): min {F4.min[j]:+.6f} at S {F4.argmin_S[j]:g}, "
          f"right-wing max {F4.right_wing_max[j]:+.6f} at S {F4.right_wing_argmax_S[j]:g}, sign changes "
          f"{F4.sign_changes[j]}")
save(vh.plot_h93_fig4(F4), "h93_fig4_price_diff_xi.png")
print()
print(f"density checks: mass and moments belong on a wide grid, never on the plotting grid (HP-34); "
      f"x plotted on z in [{Z[0]:g}, {Z[-1]:g}] (HP-07)")
