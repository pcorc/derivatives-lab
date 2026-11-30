# %% [markdown]
# # Bachelier (1900): the replication tables and the figures
#
# A `# %%` script (VS Code / Jupytext "percent" cells) that runs top to bottom headless and:
#
# 1. prints the paper's calibration constants (k = 5 c per √day, b = 0.264 c/day, 365/307 trading days);
# 2. prints the calculated replication tables of `dlab.bachelier.reproduce_1900()` — the a = k√t table, a₁ and b₁,
#    the median spreads, the directional probabilities, the prime table (feet, spreads, exercise and profit
#    probabilities for h ∈ {50, 25, 10} at 10 / 20 / 30 / 45 days; 6-dp baseline, ERRATA BA-26) and the buyer's
#    advantage (exact and the paper's first-order form, BA-09) — every value tagged "calculated", the printed
#    digits shown only as annotations;
# 3. prints the ATM results, the calls of more, the first-passage summary and the take-profit decomposition;
# 4. draws the paper's Figs 1-11 and the new figures (density fan, h(m) with its derivatives, first-passage
#    density, the touch 2× rule against Monte Carlo, Bachelier vs Black-76 surfaces, the hedging illustration).
#
# Everything comes from `dlab` at run time; the Monte Carlo figures use fixed seeds (R3). Figures go to
# `$DLAB_FIGURE_DIR`, or `docs/figures/bachelier1900/` by default. `DLAB_BACHELIER1900_QUICK=1` uses fewer Monte
# Carlo paths (the smoke test). Needs the [plot] extra (matplotlib).
#
# Sources: Phase 8 interface contract §3.1, §3.2 BL-G15 … BL-G17, FG2; SPEC_bachelier_1900 §3.6-§3.13, §4, §9.6;
# catalog BA.C06-BA.C18; ERRATA BA-01 … BA-11, BA-13 … BA-17, BA-19 … BA-22, BA-24 … BA-26.

# %%
from __future__ import annotations

import math
import os
import pathlib
import sys

try:                                   # a Windows cp1252 console cannot encode σ, √, ₁
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError, OSError):
    pass

import matplotlib

matplotlib.use("Agg")                  # headless

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from dlab.bachelier import first_passage, primes, replication, strategies  # noqa: E402
from dlab.viz import bachelier as vb  # noqa: E402
from dlab.viz.attribution import save_figure  # noqa: E402


def _repo_root() -> pathlib.Path:
    try:
        return pathlib.Path(__file__).resolve().parents[1]
    except NameError:                  # run cell by cell in an interactive window
        cwd = pathlib.Path.cwd()
        return cwd.parent if cwd.name == "notebooks" else cwd


OUT = pathlib.Path(os.environ.get("DLAB_FIGURE_DIR") or _repo_root() / "docs" / "figures" / "bachelier1900")
QUICK = os.environ.get("DLAB_BACHELIER1900_QUICK") == "1"
N_TOUCH = 4000 if QUICK else 40000
N_HEDGE = 1000 if QUICK else 8000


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
# ## 1. Constants

# %%
rule("1. Constants")
R = replication.reproduce_1900()
c = R["constants"]
print(f"k {c['k']:g} c per sqrt(calendar day); b {c['b']:g} c/day; coupon {c['coupon_per_year']:g} c/year")
print(f"trading days {c['trading_days_per_year']} per {c['days_per_year']} calendar days: one trading day = "
      f"{c['trading_to_calendar']:.6f} calendar days; sigma_n = k sqrt(2 pi) = {c['sigma_n_per_sqrt_day']:.6f}")
print(f"tags: {dict(R['tags'])}")

# %% [markdown]
# ## 2. Replication tables (calculated)

# %%
rule("2. Replication tables (calculated)")
a = R["a_table"]
print("a = k sqrt(t):  " + "  ".join(f"{t:g} d: {v:.4f}" for t, v in zip(a["t_days"], a["a"])))
print(f"a1 = {R['a1_b1']['a1']:.6f}   b1 = {R['a1_b1']['b1']:.6f}   (printed 5.45 / 0.313: annotations)")
ms = R["median_spreads"]
print(f"median spread: one month {ms['one_month']:.4f} (paper 46), one trading day {ms['one_trading_day']:.4f} "
      f"(paper 9)")
print("directional probabilities (measure P):")
for key, row in R["directional"].items():
    print(f"  {key:28s} drift {row['drift']:8.3f}  a {row['a']:8.3f}  P {row['probability']:.5f}")
print("prime table (measure Q-model:bachelier; 6-dp baseline, BA-26):")
p = R["primes"]
print("  t(d)    h       m        spread    P_ex      P_profit")
for i, t in enumerate(p["t_days"]):
    for j, h in enumerate(p["h"]):
        print(f"  {t:4g}  {h:4g}  {p['m'][i, j]:10.6f}  {p['spread'][i, j]:9.6f}  {p['p_exercise'][i, j]:.6f}  "
              f"{p['p_profit'][i, j]:.6f}")
print("buyer's advantage (exact / the paper's first-order formula, BA-09):")
for key, row in R["advantage"].items():
    print(f"  {key:10s} mu {row['mu']:7.2f}  exact {row['exact']:.4f}  paper formula {row['paper_formula']:.4f}")
print(f"as printed (annotations, never targets): {R['as_printed']['note']}")

# %% [markdown]
# ## 3. ATM results, calls of more, first passage, take-profit

# %%
rule("3. ATM results, calls of more, first passage, take-profit")
s_day = c["sigma_n_per_sqrt_day"]
atm = primes.atm_quantities(s_day, 30.0)
print(f"30 days: a {atm.a:.4f}, straddle {atm.straddle:.4f}, P(X > a) {atm.p_exceed_a:.7f}, "
      f"P(|X| > 2a) {atm.p_abs_exceed_2a:.7f}, median spread {atm.median_spread:.4f}")
for n in (2, 3):
    com = primes.call_of_more(n, 1.0, 1.0)
    print(f"call of more n = {n}: u* {com.u_star:.8f}, r/a {com.r_over_a:.8f}, P(success) {com.p_success:.6f}")
for k in (1.0, 2.0):
    fp = first_passage.first_passage(k / math.sqrt(2 * math.pi), 1.0, 1.0)
    print(f"first passage c = {k:g}a: P_touch {fp.touch_prob:.10f}, mode/T {fp.mode:.8f}, T_rel/T "
          f"{fp.relative_median:.7f}")
    tp = strategies.take_profit(k / math.sqrt(2 * math.pi), 1.0, 1.0)
    print(f"take-profit c = {k:g}a: E+/a {tp.e_plus_over_a:.8f}; joint P(no touch, X_T > 0) "
          f"{tp.p_joint_no_touch_profit:.5f}; conditional {tp.p_conditional:.5f}")

# %% [markdown]
# ## 4. The paper's figures (Figs 1-11)

# %%
rule("4. The paper's figures")
save(vb.plot_ba_fig1_2(vb.ba_fig1_2_data()), "ba_fig1_2_true_price.png")
save(vb.plot_ba_fig3(vb.ba_fig3_data()), "ba_fig3_forward_payoff.png")
save(vb.plot_ba_fig4_6(vb.ba_fig4_6_data()), "ba_fig4_6_prime_payoffs.png")
save(vb.plot_ba_fig5(vb.ba_fig5_data()), "ba_fig5_prime_density.png")
d710 = vb.ba_fig7_10_data()
print("Figs 7-10 spreads (calculated, not as printed): "
      + ", ".join(f"h {h:g}: {s:.6f}" for h, s in zip(d710.h, d710.spread)))
save(vb.plot_ba_fig7_10(d710), "ba_fig7_10_combinations.png")
d11 = vb.ba_fig11_data()
print(f"Fig 11 mass {d11.mass:.12f} = 1 - P_touch {d11.no_touch_mass:.12f}")
save(vb.plot_ba_fig11(d11), "ba_fig11_absorbed_density.png")

# %% [markdown]
# ## 5. New figures

# %%
rule("5. New figures")
save(vb.plot_ba_density_fan(vb.ba_density_fan_data()), "ba_density_fan.png")
save(vb.plot_ba_prime_curve(vb.ba_prime_curve_data()), "ba_prime_curve.png")
save(vb.plot_ba_fp_density(vb.ba_fp_density_data()), "ba_fp_density.png")
touch = vb.ba_touch_rule_data(n_paths=N_TOUCH)
z = np.abs(touch.mc_bridge - touch.closed) / touch.se_bridge
print(f"touch rule: max |z| bridge-corrected MC vs 2 x tail = {z.max():.2f} over {z.size} barriers "
      f"({touch.n_paths} paths, seed {touch.diagnostics['seed']})")
save(vb.plot_ba_touch_rule(touch), "ba_touch_rule.png")
save(vb.plot_ba_bs_comparison(vb.ba_bs_comparison_data()), "ba_bs_comparison.png")
hedge = vb.ba_hedging_data(n_paths=N_HEDGE)
print(f"hedging illustration [X]: sd slope {hedge.slope:.3f} (theory -0.5); sd "
      + ", ".join(f"N {n}: {s:.3f}" for n, s in zip(hedge.n_rebalances, hedge.sd_pnl)))
save(vb.plot_ba_hedging(hedge), "ba_hedging.png")
print("done")
