# %% [markdown]
# # Defined-outcome structures: Phase 4 demo
#
# A `# %%` script (VS Code / Jupytext "percent" cells) that runs top to bottom headless and:
#
# 1. builds the shared mock and the tickets from `dlab.structures.fixtures` (terms, `mock_pricers()`,
#    `f5_pricer()`, `ticket_b_d6_pricer(spot)`);
# 2. prints T1, the engine table (`compare_engines` + `format_t1`): BS flat, CRR-801, the LR-801
#    control, FDM 301×200, BS skew, Merton and Heston (ERRATA DO-01), with Δcap in bp and the
#    deep-leg residuals (ERRATA DO-26);
# 3. prints the method check (single criterion, ERRATA DO-21);
# 4. prints T2, the leg-bump Jacobian (ERRATA DO-03);
# 5. prints the F1 and F2 anchors (ERRATA DO-08, DO-09);
# 6. prints the inception blotter of the mock skew roll and the DO-04 / D7 expiry plateaus;
# 7. prints the Ticket-B D6 mock rows (both cap bases, both budget bases) and the F5 mark;
# 8. prints T3, the scenario grid, with the DO-25 reading;
# 9. writes `f1_binomial_convergence.png` … `f7_cap_curves.png` to `$DLAB_FIGURE_DIR`, or
#    `docs/figures/defined_outcome/` by default.
#
# Every number comes from code and the fixtures; nothing is typed in from the spec. The mock market
# and engine parameters are placeholders (tag PROPOSED), the Ticket-B strike-setting level and the
# F5 inputs are inferred (tag INFERRED); the captions and the printouts say so. F8 (American
# engines panel) is not produced (ERRATA DO-10). Needs the [plot] extra (matplotlib).
#
# Sources: Phase 4 interface contract §12, §6-§9, §0.3 (S1-S9), owner decisions D6, D7;
# SPEC_DEFINED_OUTCOME_STRUCTURES §4 (F1-F7, T1-T3), §8 Phase 4; specs/COMPONENT_CATALOG.md DO.C18;
# ERRATA DO-01, DO-03, DO-04, DO-08, DO-09, DO-10, DO-11, DO-13, DO-16, DO-21, DO-24, DO-25, DO-26.

# %%
from __future__ import annotations

import dataclasses
import os
import pathlib
import sys

try:                                   # a Windows cp1252 console cannot encode σ, Δ, Π
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError, OSError):
    pass

import matplotlib

matplotlib.use("Agg")                  # headless

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from dlab.core.daycount import DAYS_PER_YEAR  # noqa: E402
from dlab.structures import fixtures  # noqa: E402
from dlab.structures._schema import BP, T3_SPOT_SHOCKS  # noqa: E402
from dlab.structures.mark import mark_structure  # noqa: E402
from dlab.structures.roll import solve_plug  # noqa: E402
from dlab.structures.scenarios import structure_scenario_grid  # noqa: E402
from dlab.structures.sensitivity import compare_engines, leg_bump_jacobian, method_check  # noqa: E402
from dlab.viz import structures as vs  # noqa: E402
from dlab.viz.attribution import save_figure  # noqa: E402


def _repo_root() -> pathlib.Path:
    try:
        return pathlib.Path(__file__).resolve().parents[1]
    except NameError:                  # run cell by cell in an interactive window
        cwd = pathlib.Path.cwd()
        return cwd.parent if cwd.name == "notebooks" else cwd


OUT = pathlib.Path(os.environ.get("DLAB_FIGURE_DIR")
                   or _repo_root() / "docs" / "figures" / "defined_outcome")


def dollar_greek_lines(result, indent: str = "  ") -> list[str]:
    """One line per dollar Greek: its key (the kind), the value and the unit text the result
    carries in ``units["dollar_greeks.<key>"]`` (read at run time, never typed here)."""
    width = max(len(k) for k in result.dollar_greeks)
    return [f"{indent}{k:<{width}} {v:>18,.2f}  {result.units[f'dollar_greeks.{k}']}"
            for k, v in result.dollar_greeks.items()]


def do25_reading(shocks, vegas) -> str:
    """The ERRATA DO-25 reading worded from the computed package vegas (one per T3 spot row): the
    conclusion "up-vol loses at every spot" is printed only when every row is net short vega;
    otherwise the rows that are not (a NaN vega included) are named and the conclusion is
    withheld."""
    short = [ds for ds, v in zip(shocks, vegas) if v < 0.0]
    rest = [ds for ds, v in zip(shocks, vegas) if not v < 0.0]
    text = (f"ERRATA DO-25 reading: the package is net short vega in {len(short)} of {len(vegas)} "
            f"spot rows under the F5 sticky-strike marks")
    if short and not rest:
        worst = min(zip(vegas, shocks))[1]
        text += (f", so up-vol loses at every spot (most at the {worst:+.0%} row); the spec's "
                 f"'down-spot/up-vol is where the long puts work' does not hold")
    else:
        text += (f"; vega is not negative (or not finite) at the "
                 f"{', '.join(f'{ds:+.0%}' for ds in rest)} row(s), so up-vol does not lose "
                 f"there: check the spec's 'down-spot/up-vol is where the long puts work' row by "
                 f"row")
    return text + ". Read the grid per row, never from corner signs."


def rule(title: str) -> None:
    print()
    print(title)
    print("=" * len(title))


# %% [markdown]
# ## 1. The shared mock and the tickets (fixtures)
# Ticket A with `term_years` 1.0 is the mock (S0 = reference = L = pricing spot); the seven T1
# pricers share its market. Ticket B is the set structure marked in F5 and stressed in T3.

# %%
rule("1. Mock and fixtures (dlab.structures.fixtures)")
MM = fixtures.MOCK_MARKET
TERMS = fixtures.ticket_a_terms(term_years=MM["term_years"])
PRICERS = fixtures.mock_pricers()
SKEW = PRICERS["bs_skew"]
TICKET_B = fixtures.ticket_b_structure()
F5_PRICER = fixtures.f5_pricer()
VALUATION = fixtures.F5_MARK["valuation"]
legs = TERMS.fixed_legs()
print(f"mock [{MM['tag']}]: {MM['note']}")
print(f"market: spot {SKEW.spot:g}, r {SKEW.r:g}, q {SKEW.q:g}, T {SKEW.T:g} y; reference "
      f"{TERMS.reference:g}, L {TERMS.level:g}, m {TERMS.multiplier:g}, budget m·ref "
      f"{TERMS.budget:.6f}")
print("fixed legs: " + ", ".join(f"{leg.role} {leg.right} K {leg.strike:g} (side {leg.side:+d})"
                                 for leg in legs))
print(f"skew marks: {SKEW.marks}")
for key, p in PRICERS.items():
    print(f"  {key:<8} kind {p.kind:<12} measure {p.measure:<16} model_id {p.model_id:<28} "
          f"vol_basis {p.vol_basis}")
print(f"Ticket B [{fixtures.TICKET_B['tag']}]: strikes {', '.join(f'{k:g}' for k in TICKET_B.strikes)}"
      f", reference {TICKET_B.reference:g}, L {TICKET_B.level:g} (INFERRED; ERRATA DO-11), "
      f"{TICKET_B.contracts} contracts, {fixtures.TICKET_B['trade_date']} → "
      f"{fixtures.TICKET_B['expiry']}")
print(f"F5 mark inputs [{fixtures.F5_MARK['tag']}]: {fixtures.F5_MARK['note']}")

# %% [markdown]
# ## 2. T1: caps by engine
# Each row is a full `solve_plug` on the mock terms. Method-check rows (lattice, PDE) are compared
# with a BS-flat solve at their own σ; model rows are reported, never asserted. The deep-leg
# residual is the engine's 1%-strike call minus its reference (S5: the BS closed form for bs_iv
# engines, forward intrinsic for Merton and Heston; ERRATA DO-26).

# %%
rule("2. T1 engine comparison (compare_engines + format_t1)")
TABLE = compare_engines(TERMS, PRICERS)
print(vs.format_t1(TABLE))
heston = next(r for r in TABLE.rows if r.name == "heston")
print(f"\nERRATA DO-01: the Heston row is priced with the converged adaptive quadrature (deep leg "
      f"residual {heston.deep_leg.residual:+.3e} vs forward intrinsic, ok {heston.deep_leg.ok}); "
      f"its cap {heston.cap_vs_level:.4%} sits below the marks cap. The spec's Heston row came "
      f"from an under-resolved fixed quadrature on the 1%-strike leg, never an anchor.")

# %% [markdown]
# ## 3. Method check (ERRATA DO-21: one criterion, |Δcap| < 5 bp)

# %%
rule("3. Method check (method_check; ERRATA DO-21)")
MC = method_check(TABLE)
print(f"single criterion |Δcap| < {MC.tol_bp:g} bp vs BS flat at the row's own σ: passed "
      f"{MC.passed}; max |Δcap| {MC.max_abs_bp:.4f} bp (measure {MC.measure})")
for name, dbp in MC.rows:
    print(f"  {name:<8} Δcap {dbp:+.4f} bp")

# %% [markdown]
# ## 4. T2: per-leg mark-bump Jacobian (ERRATA DO-03 semantics)
# A fixed leg sees σ(K_i) + 1 vol point at its own strike only; the cap role sees σ(K) + 1 vol
# point at every trial strike; "parallel" bumps every role for contrast.

# %%
rule("4. T2 leg-bump Jacobian (leg_bump_jacobian + format_t2)")
JAC = leg_bump_jacobian(TERMS, SKEW.marks, spot=SKEW.spot, r=SKEW.r, q=SKEW.q, T=SKEW.T)
print(vs.format_t2(JAC))

# %% [markdown]
# ## 5. F1 and F2 anchors (ERRATA DO-08, DO-09)

# %%
rule("5. F1 and F2 anchors")
F1 = vs.binomial_convergence_data()
print(f"F1 ({F1.params_source}): BS call {F1.bs:.10f}; LR({F1.anchor_steps}) − BS "
      f"{F1.lr_error_at_anchor:+.6e} (|·| < {F1.anchor_bound:g}: {F1.anchor_holds}); "
      f"CRR({F1.anchor_steps}) − BS {F1.crr_error_at_anchor:+.6e}; log-log slopes CRR "
      f"{F1.crr_slope:.3f}, LR {F1.lr_slope:.3f}")
F2 = vs.dynamics_smile_data()
print(f"F2 ({F2.params_source}): ATM calls (K {F2.atm_strike:g}) "
      + " / ".join(f"{s} {F2.atm_price[s]:.4f} ({F2.measures[s][0]}, IV {F2.atm_iv[s]:.4%})"
                   for s in F2.series))

# %% [markdown]
# ## 6. Inception blotter and the expiry plateaus (ERRATA DO-04, D7)
# The mock skew roll at the trade date (Greeks opt-in), its blotter (S7: the deep leg's IV is not
# shown; the engine code is kept), and the expiry plateaus with the D7 sleeve accruing at the
# pricing rate and with the static sleeve (r_s = 0).

# %%
rule("6. Inception blotter and plateaus (solve_plug + format_blotter; DO-04 / D7)")
ROLL = solve_plug(TERMS, SKEW, greeks=True)
print(vs.format_blotter(ROLL.blotter, title=f"mock skew roll at {TERMS.trade_date} "
                                            f"(pricer {ROLL.pricer_name}, {ROLL.measure})"))
print(f"plug {ROLL.plug_strike:.6f}; cap {ROLL.cap_vs_level:.4%} vs L, {ROLL.cap_vs_reference:.4%} "
      f"vs ref; c* {ROLL.required_credit:.6f}; fixed {ROLL.fixed_cost:.6f}; budget "
      f"{ROLL.budget:.6f}; package {ROLL.package_value:.6f}; Δ {ROLL.greeks.delta:.6f} (dV/dS "
      f"per share), vega {ROLL.greeks.vega:.6f} per 1.00 σ; deep leg ok {ROLL.deep_leg_ok}")
print("dollar Greeks (aggregate, default conventions; kind = key, unit from ROLL.units):")
print("\n".join(dollar_greek_lines(ROLL)))
F4 = vs.payoff_figure_data(ROLL.structure, pricing_rate=SKEW.r)
for s in F4.series:
    p = F4.plateaus[s]
    print(f"plateaus [{s}: r_s {F4.sleeve_rate[s]:g}, sleeve_T {F4.sleeve[s]:.6f}]: upside "
          f"{p['upside']:+.4%}, buffer {p['buffer']:+.4%}, shift below K_b "
          f"{p['shift_below_buffer_end']:+.4%}")

# %% [markdown]
# ## 7. Ticket-B D6 mock rows and the F5 mark
# Ticket-B terms (L inferred, T by dates) under the mock skew re-anchored at each pricing spot;
# caps against both bases (D6: L primary). The budget is m·ref (default) and, for the open
# question §15 #1, m·L (multiplier scaled by L/ref). Then the F5 daily mark of the Ticket-B legs.

# %%
rule("7. Ticket-B D6 mock rows (G20) and the F5 mark")
TB_TERMS = fixtures.ticket_b_terms()
ref_b, L_b = TB_TERMS.reference, TB_TERMS.level
T_b, clock_b = TB_TERMS.term()
strikes_b = ", ".join(f"{leg.strike:.4f}" for leg in TB_TERMS.fixed_legs())
print(f"Ticket-B terms: ref {ref_b:g}, L {L_b:g}, T {T_b:.10f} ({clock_b}), strikes {strikes_b}")
print(f"{'pricing spot':>12}  {'budget':<6} {'plug':>11} {'cap vs L':>10} {'cap vs ref':>10}")
for spot in (ref_b, L_b):
    pricer = fixtures.ticket_b_d6_pricer(spot)
    for basis, terms in (("m·ref", TB_TERMS),
                         ("m·L", dataclasses.replace(TB_TERMS,
                                                     multiplier=TB_TERMS.multiplier * L_b / ref_b))):
        r = solve_plug(terms, pricer)
        print(f"{spot:>12g}  {basis:<6} {r.plug_strike:>11.4f} {r.cap_vs_level:>10.4%} "
              f"{r.cap_vs_reference:>10.4%}")
gap = (TICKET_B.cap_vs_reference - TICKET_B.cap_vs_level) / BP
print(f"observed Ticket-B cap K_c {TICKET_B.strikes[3]:g}: {TICKET_B.cap_vs_reference:.4%} vs ref, "
      f"{TICKET_B.cap_vs_level:.4%} vs L ({gap:.2f} bp apart; ERRATA DO-11, DO-24)")

MARK = mark_structure(TICKET_B, F5_PRICER, valuation=VALUATION, greeks=True)
static = mark_structure(dataclasses.replace(TICKET_B, sleeve_rate=0.0), F5_PRICER,
                        valuation=VALUATION)
print(f"\nF5 mark of Ticket B on {VALUATION} at spot {F5_PRICER.spot:g} (T {MARK.T_years:.10f} = "
      f"{MARK.T_years * DAYS_PER_YEAR:.0f}/{DAYS_PER_YEAR:g} remaining, t "
      f"{MARK.t_elapsed * DAYS_PER_YEAR:.0f}/{DAYS_PER_YEAR:g}; {MARK.pricer_name}):")
print(f"  package {MARK.package_value_share:.6f} per share, Δ {MARK.greeks.delta:.6f} (dV/dS per "
      f"share); sleeve "
      f"{MARK.sleeve_per_share:.6f} (r_s {MARK.sleeve_rate:g}, {MARK.sleeve_rate_source}); NAV per "
      f"reference share {MARK.fund_nav_per_ref_share:.6f}")
print(f"  static sleeve (sleeve_rate 0): sleeve {static.sleeve_per_share:.6f}, NAV "
      f"{static.fund_nav_per_ref_share:.6f}")
print(f"  USD: options {MARK.options_nav_usd:,.2f}, cash sleeve {MARK.cash_sleeve_usd:,.2f}, fund "
      f"{MARK.fund_nav_usd:,.2f}")
print("  outcome: " + ", ".join(f"{k} {v:+.6f}" for k, v in MARK.outcome.items()))
print("  dollar Greeks (kind = key, unit from MARK.units):")
print("\n".join(dollar_greek_lines(MARK, indent="    ")))
print(f"  measures: package {MARK.measures['package_value_share']}, sleeve "
      f"{MARK.measures['cash_sleeve_usd']}, NAV {MARK.measures['fund_nav_usd']}")

# %% [markdown]
# ## 8. T3: scenario P&L (sticky strike, forward frozen) and the DO-25 reading

# %%
rule("8. T3 scenario grid (structure_scenario_grid + format_t3; ERRATA DO-25)")
GRID = structure_scenario_grid(TICKET_B, F5_PRICER, valuation=VALUATION)
print(vs.format_t3(GRID))
vegas = []
for ds in T3_SPOT_SHOCKS:
    m = mark_structure(TICKET_B, F5_PRICER.with_market(spot=F5_PRICER.spot * (1.0 + ds)),
                       valuation=VALUATION, greeks=True)
    vegas.append(m.greeks.vega)
print("package vega per share per 1.00 σ by spot row: "
      + ", ".join(f"{ds:+.0%} {v:+.2f}" for ds, v in zip(T3_SPOT_SHOCKS, vegas)))
print(do25_reading(T3_SPOT_SHOCKS, vegas))

# %% [markdown]
# ## 9. Figures F1-F7 (F8 not produced: ERRATA DO-10)

# %%
rule("9. Figures")
OUT.mkdir(parents=True, exist_ok=True)
F5_SPOTS = np.unique(np.r_[np.linspace(0.6, 1.4, 161) * TICKET_B.reference, F5_PRICER.spot])
figures = {
    "f1_binomial_convergence.png": lambda: vs.plot_binomial_convergence(F1),
    "f2_three_dynamics_iv.png": lambda: vs.plot_dynamics_smiles(F2),
    "f3_cost_vs_plug.png": lambda: vs.plot_cost_curve(vs.cost_curve_data(TERMS, SKEW)),
    "f4_defined_outcome_payoff.png": lambda: vs.plot_payoff(F4),
    "f5_mark_walks_down.png": lambda: vs.plot_mark_walk(
        vs.mark_walk_data(TICKET_B, F5_PRICER, valuation=VALUATION, spots=F5_SPOTS)),
    "f6_engine_smiles.png": lambda: vs.plot_engine_smiles(vs.engine_smile_data(TABLE)),
    "f7_cap_curves.png": lambda: vs.plot_cap_curves(
        vs.cap_curve_panels(TERMS, SKEW.marks, spot=SKEW.spot, r=SKEW.r, q=SKEW.q, T=SKEW.T)),
}
for name, make in figures.items():
    fig = make()
    path = save_figure(fig, OUT / name)
    plt.close(fig)
    print(f"wrote {name} ({path.stat().st_size // 1024} KiB) to {path.parent}")
print("F8 (American engines panel) is not produced: ERRATA DO-10 (unverifiable as specified).")
