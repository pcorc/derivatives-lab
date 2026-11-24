# %% [markdown]
# # Greek P&L attribution: Phase 3 demo
#
# A `# %%` script (VS Code / Jupytext "percent" cells) that runs top to bottom headless and:
#
# 1. prints the infographic reproduction (SPEC_GREEK_PNL §9.4; the combined P&L is 58);
# 2. prints the A11 parameter-inference report for the printed Greeks (ERRATA GP-05, GP-06, GP-23);
# 3. prints the corrected §9.6 Taylor accuracy table (ERRATA GP-08, GP-22);
# 4. attributes the synthetic four-leg structure plus 100 shares from Thursday 2026-11-19 21:00Z to
#    Friday 2026-11-20 21:00Z (Δt = 1/365) with Taylor Level B, a Shapley and a full-revaluation
#    cross-check, and prints per-leg, structure and fund totals and the telescoping error;
# 5. prints the GP-26 table: Level A and Level B residuals on the §6 joint (S, σ) rays with Δt = 0 and
#    Δt = 1/365;
# 6. writes `f3_sign_table.png`, `f4_delta_gamma.png`, `f5_waterfall.png` and
#    `taylor_error_heatmap.png` to `$DLAB_FIGURE_DIR`, or `docs/figures/greek_pnl/` by default.
#
# Every number comes from code and inputs stated here; nothing is typed in from a figure. Market
# states are synthetic (contract §7). Needs the [plot] extra (matplotlib).
#
# Sources: Phase 3 interface contract §11, §6, §7, §9.6, §9.7, §10; SPEC_GREEK_PNL_ATTRIBUTION §4,
# §8 Phase 4, §9.4, §9.6; specs/COMPONENT_CATALOG.md GP.C15, GP.C16, GP.C18; ERRATA GP-05, GP-06,
# GP-08, GP-16, GP-22, GP-23, GP-26.

# %%
from __future__ import annotations

import math
import os
import pathlib
import sys

try:                                   # a Windows cp1252 console cannot encode σ, τ, Δ
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError, OSError):
    pass

import matplotlib

matplotlib.use("Agg")                  # headless

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from dlab.attribution.infographic import (INFERRED_SIGMA, INFERRED_TAU, INFOGRAPHIC_F1,  # noqa: E402
                                          infer_bs_parameters, reproduce_infographic,
                                          taylor_accuracy_table)
from dlab.attribution.report import attribute  # noqa: E402
from dlab.attribution.result import AttributionConfig  # noqa: E402
from dlab.attribution.taylor import taylor_terms  # noqa: E402
from dlab.core.daycount import DAYS_PER_YEAR, to_utc_instant, year_fraction  # noqa: E402
from dlab.core.snapshot import MarketSnapshot  # noqa: E402
from dlab.exposure.book import Book  # noqa: E402
from dlab.exposure.scenarios import revalue_grid  # noqa: E402
from dlab.greeks import bsm  # noqa: E402
from dlab.greeks.units import DisplayGreeks  # noqa: E402
from dlab.viz import attribution as viz  # noqa: E402


def _repo_root() -> pathlib.Path:
    try:
        return pathlib.Path(__file__).resolve().parents[1]
    except NameError:                  # run cell by cell in an interactive window
        cwd = pathlib.Path.cwd()
        return cwd.parent if cwd.name == "notebooks" else cwd


OUT = pathlib.Path(os.environ.get("DLAB_FIGURE_DIR") or _repo_root() / "docs" / "figures" / "greek_pnl")


def rule(title: str) -> None:
    print()
    print(title)
    print("=" * len(title))


# %% [markdown]
# ## 1. Infographic reproduction (SPEC §9.4)
# Printed per-option display Greeks → raw Greeks (`from_display`) → portfolio display values and the
# Level A Taylor P&L rows. The combined P&L of +$1, +1 vol point and one calendar day is 58.

# %%
rule("1. Infographic reproduction (SPEC §9.4; combined P&L = 58)")
table = reproduce_infographic()
print(table.to_text())
print(f"\ncombined P&L: raw route {table['pnl_combined_raw'].value:.12g}, display route "
      f"{table['pnl_combined_display'].value:.12g} (expected 58); mismatches: {table.mismatches or 'none'}")

# %% [markdown]
# ## 2. A11 parameter inference (SPEC §6 A11)
# Backs σ and τ out of the printed Γ, ν, Θ (S = K = 100, r = q = 0) in closed form (GP-05) and by the
# joint solve of Γ and ν (GP-06), then checks the quoted Δ (GP-23).

# %%
rule("2. A11 parameter inference for the printed Greeks (ERRATA GP-05, GP-06, GP-23)")
f1 = INFOGRAPHIC_F1
display = DisplayGreeks({"delta_units": f1["delta"], "gamma_units": f1["gamma"], "vega": f1["vega"],
                         "theta": f1["theta"]}, spot=float(f1["spot"]))
a11 = infer_bs_parameters(display)
print(f"premises: {a11.premises}")
print(f"closed form (GP-05):   σ = {a11.sigma_closed_form:.6f}, τ = {a11.tau_closed_form:.6f} y "
      f"({a11.tau_closed_form * DAYS_PER_YEAR:.1f} calendar days)")
print(f"joint solve (GP-06):   σ = {a11.sigma_joint:.6f}, τ = {a11.tau_joint:.6f} y "
      f"({a11.tau_joint * DAYS_PER_YEAR:.1f} calendar days)")
print(f"implied Δ:             {a11.delta_implied_closed_form:.5f} (closed form), {a11.delta_implied_joint:.5f} "
      f"(joint) vs quoted {a11.delta_quoted}")
print(f"BS θ at the joint fit: {a11.theta_per_calendar_day:.6f} per calendar day, "
      f"{a11.theta_per_trading_day:.6f} per trading day (printed {f1['theta']})")
print(f"step-1 under 365 / 252 display bases: σ = {a11.sigma_step1[365]:.6f} / {a11.sigma_step1[252]:.6f}, "
      f"τ = {a11.tau_step1[365]:.6f} / {a11.tau_step1[252]:.6f}")
print(f"flags: sigma_tau_consistent = {a11.sigma_tau_consistent}, theta_basis = {a11.theta_basis!r}, "
      f"delta_consistent = {a11.delta_consistent}")
print(f"note: {a11.note_gp23}")
print(f"measure {a11.measure} ({a11.note}); a diagnostic only, never production Greeks")

# %% [markdown]
# ## 3. Corrected §9.6 Taylor accuracy table (ERRATA GP-08, GP-22)
# Long 100 calls at the inferred parameters, Δt = one calendar day; full revaluation vs Level A,
# Level A + vanna + volga, and the true Level B.

# %%
rule("3. §9.6 corrected Taylor accuracy table (N = 100, Δt = 1/365; ERRATA GP-08, GP-22)")
acc = taylor_accuracy_table()
print(f"σ = {acc.sigma:.15g}, τ = {acc.tau:.15g} y, S = K = 100, r = q = 0, call, N = {acc.N:g}")
head = f"{'ΔS':>6} {'Δσ':>6} {'full':>16} {'Level A':>16} {'A+vanna+volga':>16} {'Level B':>16} " \
       f"{'resid A':>12} {'resid B':>12}"
print(head)
for i in range(acc.dS.size):
    print(f"{acc.dS[i]:>+6g} {acc.dsigma[i]:>6g} {acc.full[i]:>16.10f} {acc.level_a[i]:>16.10f} "
          f"{acc.a_vanna_volga[i]:>16.10f} {acc.level_b[i]:>16.10f} {acc.residual_a[i]:>+12.6f} "
          f"{acc.residual_b[i]:>+12.6f}")
worse = [str(i + 1) for i in range(acc.dS.size) if abs(acc.residual_b[i]) > abs(acc.residual_a[i])]
print(f"rows where |resid B| > |resid A|: {', '.join(worse) or 'none'} (with Δt > 0 Level B is only second "
      "order, GP-16; these rows are the GP-26 counterexamples)")

# %% [markdown]
# ## 4. Four-leg structure plus 100 shares, Thursday → Friday close
# Legs (contracts × 100): +C K100, −C K110, −P K95, +P K85 on "X", one year to expiry at Thursday's
# close, plus 100 shares; fund "F4", structure "4LEG". Market: S 100 → 100.3, IV .18 → .181,
# r .04 → .0401, q .013 → .0131 (contract §7). Taylor Level B with Shapley and full cross-checks.
# These inputs are stated here for the reader; they are the shared test fixture
# `dlab.tests._p3_books` (FOUR_LEG_*), and the notebook test checks that the two agree.

# %%
rule("4. Four-leg structure + 100 shares: Taylor B, Shapley and full (contract §7, §9.7)")
T0, T1 = "2026-11-19T21:00:00Z", "2026-11-20T21:00:00Z"
t0 = to_utc_instant(T0, "t0")
EXPIRY = t0 + np.timedelta64(365 * 86_400 * 1_000_000, "us")          # τ0 = 1 year (ACT/365F)
LEGS = (("L1", "X-C-100", "call", 100.0, 1.0), ("L2", "X-C-110", "call", 110.0, -1.0),
        ("L3", "X-P-95", "put", 95.0, -1.0), ("L4", "X-P-85", "put", 85.0, 1.0))
STATE0 = {"S": 100.0, "sigma": 0.18, "r": 0.04, "q": 0.013}
STATE1 = {"S": 100.3, "sigma": 0.181, "r": 0.0401, "q": 0.0131}


def four_leg_book(as_of: str, shares: float = 100.0) -> Book:
    tau = float(year_fraction(to_utc_instant(as_of, "as_of"), EXPIRY))
    return Book.from_arrays(
        position_id=[leg[0] for leg in LEGS] + ["X-SH"], instrument_id=[leg[1] for leg in LEGS] + ["X-SH"],
        underlying_id="X", quantity=[leg[4] for leg in LEGS] + [shares], as_of=as_of,
        kind=["option"] * 4 + ["equity"], right=[leg[2] for leg in LEGS] + [""],
        strike=[leg[3] for leg in LEGS] + [np.nan], expiry=[tau] * 4 + [np.nan],
        expiry_at=[EXPIRY] * 4 + [None], fund_id="F4", structure_id="4LEG")


def snapshot(as_of: str, st: dict) -> MarketSnapshot:
    return MarketSnapshot(as_of, {"X": st["S"]}, st["r"], div_yield={"X": st["q"]},
                          implied_vol={leg[1]: st["sigma"] for leg in LEGS},
                          source="notebook: synthetic four-leg state (contract §7)")


book0 = four_leg_book(T0)
snap0, snap1 = snapshot(T0, STATE0), snapshot(T1, STATE1)
config = AttributionConfig(method="taylor", level="B", cross_check=("shapley", "full"))
result = attribute(book0, snap0, snap1, config=config)
print(f"period {T0} → {T1}: Δt = {result.dt:.12g} y = {result.dt * DAYS_PER_YEAR:.6g} calendar day(s), "
      f"{result.day_count}, tau_source {result.tau_source!r}, actual {result.actual_source!r}")
print(f"methods {result.methods}; measures {result.measures}; Taylor truncation: {result.truncation}")

per_pos = {m: result.pivot(("position_id",), method=m) for m in result.methods}
ids = [str(p) for p in per_pos["taylor"].index_labels[:, 0]]


def cell(pv, pid: str, comp: str) -> float:
    return pv.row(pid).get(comp, math.nan)


print()
print(f"{'position':<9} {'actual N·ΔV':>14} {'Taylor B Σ':>14} {'Taylor resid':>13} {'Shapley Σ':>14} "
      f"{'Shapley resid':>14} {'full resid':>11}")
for pid in ids:
    tay, sha, ful = per_pos["taylor"].row(pid), per_pos["shapley"].row(pid), per_pos["full"].row(pid)
    tay_ex = math.fsum(v for c, v in tay.items() if c not in ("residual", "actual"))
    sha_ex = math.fsum(v for c, v in sha.items() if c not in ("residual", "actual"))
    print(f"{pid:<9} {tay['actual']:>+14.6f} {tay_ex:>+14.6f} {tay['residual']:>+13.2e} {sha_ex:>+14.6f} "
          f"{sha['residual']:>+14.2e} {ful['residual']:>+11.1e}")
legs_dv = [cell(per_pos["taylor"], leg[0], "actual") for leg in LEGS]
print("leg ΔV (N applied): " + ", ".join(f"{leg[0]} {v:+.3f}" for leg, v in zip(LEGS, legs_dv))
      + f"; legs net {math.fsum(legs_dv):+.3f}; shares {cell(per_pos['taylor'], 'X-SH', 'actual'):+.3f}")

print()
tay = per_pos["taylor"]
comps = [c for c in tay.columns if c not in ("residual", "actual")]
print("Taylor Level B components per position (currency, N applied):")
print(f"{'position':<9} " + " ".join(f"{c:>10}" for c in comps + ["residual", "actual"]))
for pid in ids:
    row = tay.row(pid)
    print(f"{pid:<9} " + " ".join(f"{row[c]:>+10.4f}" for c in comps + ["residual", "actual"]))

for by in (("structure_id",), ("fund_id",)):
    print()
    print(f"totals by {by[0]} (held rows + events + cash; per method):")
    for m in result.methods:
        tot = result.totals(by, method=m)
        for g in range(tot.n_groups):
            label = "/".join(str(x) for x in tot.index_labels[g])
            vals = ", ".join(f"{c} {tot.values[g, j]:+.6f}" for j, c in enumerate(tot.columns)
                             if tot.n_rows[g, j] > 0)                 # cells without rows are absent, not 0
            print(f"  {m:<8} {label:<14} {vals}")

# structure total = leg sum (every component, Taylor block)
struct = result.totals(("structure_id",), method="taylor", roles=("explain", "residual", "actual"))
gap = max(abs(struct.row("4LEG")[c] - math.fsum(tay.row(p)[c] for p in ids)) for c in struct.columns)
print(f"\nstructure total − Σ positions, max over components: {gap:.3g}")
sha_res = [abs(per_pos["shapley"].row(p)["residual"]) for p in ids]
ful_res = [abs(per_pos["full"].row(p)["residual"]) for p in ids]
vmax = max(abs(per_pos["taylor"].row(p)["actual"]) for p in ids)
print(f"telescoping: max |Shapley residual| = {max(sha_res):.3g}, max |full residual| = {max(ful_res):.3g} "
      f"(contract bound 1e-12·max|V|·|N|; largest |N·ΔV| here {vmax:.4g})")
tay_res = [abs(tay.row(p)["residual"]) for p in ids]
tay_expl = math.fsum(abs(v) for p in ids for c, v in tay.row(p).items() if c not in ("residual", "actual"))
print(f"Taylor B residual: Σ|residual| = {math.fsum(tay_res):.4g} = {math.fsum(tay_res) / tay_expl:.2e} of "
      f"Σ|explain| (1-day move, GP-16: second order with Δt > 0)")

# %% [markdown]
# ## 5. GP-26 table: Level A vs Level B on the §6 joint rays
# Rays h·(±2% S, ±1 vol point), h ∈ {1, .5, .25, .125}, at four points (call, S = 100); residual =
# full revaluation − Taylor (per unit, N = 1). With Δt = 0, Level B beats Level A on more rays as h
# shrinks (all 16 at h = .125); with Δt = 1/365 it does not, because Level B is only second order once
# time moves (GP-16, GP-26).

# %%
rule("5. GP-26: Level A and Level B residuals on the §6 joint rays (call, S = 100, N = 1)")
POINTS = ((0.2, 100.0, 0.25, 0.0, 0.0), (0.2, 105.0, 0.25, 0.05, 0.02), (0.3, 95.0, 0.5, 0.05, 0.02),
          (INFERRED_SIGMA, 100.0, INFERRED_TAU, 0.0, 0.0))     # σ, τ inferred from the printed Greeks (§10)
RAYS = ((1, 1), (1, -1), (-1, 1), (-1, -1))
H = (1.0, 0.5, 0.25, 0.125)
S0 = 100.0
summary = {}
for dt, dt_label in ((0.0, "Δt = 0"), (1.0 / DAYS_PER_YEAR, "Δt = 1/365")):
    print(f"\n{dt_label}: residual = full − Taylor; columns h = {', '.join(f'{h:g}' for h in H)} (A | B)")
    print(f"{'point (σ, K, τ, r, q)':<38} {'ray':>7} " + " ".join(f"{'A h=' + format(h, 'g'):>11} "
                                                                f"{'B h=' + format(h, 'g'):>11}" for h in H))
    wins = np.zeros(len(H), dtype=int)
    for (sig, K, tau, r, q) in POINTS:
        g0 = bsm.price(S0, K, tau, r, sig, q, "call", greeks=True, order=2).greeks
        v0 = bsm.price(S0, K, tau, r, sig, q, "call").price
        for a, b in RAYS:
            cells = []
            for k, h in enumerate(H):
                dS, dsig = a * 0.02 * S0 * h, b * 0.01 * h
                full = bsm.price(S0 + dS, K, tau - dt, r, sig + dsig, q, "call").price - v0
                res_a = full - taylor_terms(g0, dS=dS, dsigma=dsig, dt=dt, level="A").total
                res_b = full - taylor_terms(g0, dS=dS, dsigma=dsig, dt=dt, level="B").total
                wins[k] += abs(res_b) < abs(res_a)
                cells.append(f"{res_a:>+11.3e} {res_b:>+11.3e}")
            point = f"({sig:.4g}, {K:g}, {tau:.4g}, {r:g}, {q:g})"
            ray = f"{'+' if a > 0 else '−'}S {'+' if b > 0 else '−'}σ"
            print(f"{point:<38} {ray:>7} " + " ".join(cells))
    summary[dt_label] = wins
for dt_label, wins in summary.items():
    print(f"{dt_label:<11}: Level B beats Level A on " + ", ".join(f"{w}/16" for w in wins)
          + f" rays at h = {', '.join(f'{h:g}' for h in H)}")
print("ERRATA GP-26: expected 13/16, 14/16, 15/16, 16/16 (Δt = 0) and 12/16, 12/16, 10/16, 9/16 (Δt = 1/365).")

# %% [markdown]
# ## 6. Figures
# F3 sign table, F4 value curve with tangent deltas and Δ/Γ panels, F5 waterfall of the four-leg
# structure (Taylor B) and the Taylor-error heat map of the structure on the default ±10% × ±10 vol
# point grid at Thursday's state.

# %%
rule("6. Figures")
OUT.mkdir(parents=True, exist_ok=True)
figures = {
    "f3_sign_table.png": lambda: viz.plot_sign_table(viz.sign_table_data()),
    "f4_delta_gamma.png": lambda: viz.plot_value_curve(viz.value_curve_data()),
    "f5_waterfall.png": lambda: viz.plot_waterfall(viz.waterfall_data(result, by="structure_id", group="4LEG")),
    "taylor_error_heatmap.png": lambda: viz.plot_taylor_error_heatmap(revalue_grid(book0, snap0)),
}
for name, make in figures.items():
    fig = make()
    path = viz.save_figure(fig, OUT / name)
    plt.close(fig)
    print(f"wrote {name} ({path.stat().st_size // 1024} KiB) to {path.parent}")
