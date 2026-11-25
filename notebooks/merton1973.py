# %% [markdown]
# # Merton (1973) "Theory of Rational Option Pricing": Figures 1-4
#
# A `# %%` script (VS Code / Jupytext "percent" cells) that runs top to bottom headless and
# rebuilds the paper's four schematic figures from `dlab.viz.merton1973`:
#
# 1. Figure 1: rational warrant prices (Eq. 21) between the bounds, τ 0.25 / 1 / 5;
# 2. Figure 2: the perpetual warrant with a constant dollar dividend (Eq. 46, gammaincc form);
# 3. Figure 3: the American put: Eq. 52 and the engine-dependent CRR curves at τ 1 and 10 with
#    the engine's exercise-boundary markers;
# 4. Figure 4: the perpetual down-and-out call (Eq. 57) against the standard call;
#
# and writes `me73_f1_warrant_bounds.png` … `me73_f4_down_and_out.png` to `$DLAB_FIGURE_DIR`, or
# `docs/figures/merton1973/` by default. The paper's figures carry no numbers, so every parameter
# is chosen (E 100, r 5%, σ 30%; owner question §14 #25) and each caption says so. Every number
# printed comes from `dlab` code at run time. Needs the [plot] extra (matplotlib).
#
# Sources: Phase 5 interface contract §10; SPEC_MERTON_1973_RATIONAL_OPTION_PRICING §4, §8
# Phase 4; specs/COMPONENT_CATALOG.md ME.C20; ERRATA ME-01, ME-04, ME-12, ME-17, ME-19, ME-25.

# %%
from __future__ import annotations

import os
import pathlib
import sys

try:                                   # a Windows cp1252 console cannot encode σ, τ, γ
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError, OSError):
    pass

import matplotlib

matplotlib.use("Agg")                  # headless

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from dlab.viz import merton1973 as vm  # noqa: E402
from dlab.viz.attribution import save_figure  # noqa: E402


def _repo_root() -> pathlib.Path:
    try:
        return pathlib.Path(__file__).resolve().parents[1]
    except NameError:                  # run cell by cell in an interactive window
        cwd = pathlib.Path.cwd()
        return cwd.parent if cwd.name == "notebooks" else cwd


OUT = pathlib.Path(os.environ.get("DLAB_FIGURE_DIR")
                   or _repo_root() / "docs" / "figures" / "merton1973")


def rule(title: str) -> None:
    print()
    print(title)
    print("=" * len(title))


def save(fig, name: str) -> None:
    path = save_figure(fig, OUT / name)
    plt.close(fig)
    print(f"wrote {name} ({path.stat().st_size:,} bytes)")


def at(grid: np.ndarray, values: np.ndarray, x: float) -> float:
    """The value at the grid point equal to ``x`` (the default grids hold these points)."""
    i = int(np.argmin(np.abs(grid - x)))
    if abs(grid[i] - x) > 1e-9 * max(1.0, abs(x)):
        raise ValueError(f"{x} is not a grid point")
    return float(values[i])


# %% [markdown]
# ## 1. Figure 1: rational warrant price vs stock price (Eq. 21)

# %%
rule("1. Figure 1: warrant price and bounds")
F1 = vm.me73_figure1_data()
print(F1.caption)
for j, t in enumerate(F1.taus):
    print(f"τ {t:g} y: F(E) = {at(F1.S, F1.warrant[j], F1.K):.10f}, floor at E "
          f"{at(F1.S, F1.floors[j], F1.K):.10f}, P(τ) = {F1.discount_factors[j]:.10f}")
save(vm.plot_me73_figure1(F1), "me73_f1_warrant_bounds.png")

# %% [markdown]
# ## 2. Figure 2: perpetual warrant with a constant dollar dividend (Eq. 46)

# %%
rule("2. Figure 2: Eq. 46")
F2 = vm.me73_figure2_data()
print(F2.caption)
for s in (20.0, 50.0, 100.0, 200.0, 400.0):
    print(f"W({s:g}) = {at(F2.S, F2.warrant, s):.12g}")
print(f"W({F2.S[-1]:g}) − ({F2.S[-1]:g} − d/r) = {F2.asymptote_gap_at_max:.10f} (→ 0; intercepts "
      f"d/r = {F2.d_over_r:g}, E = {F2.K:g})")
print(f"smallest grid point S = {F2.S[0]:g}: W = {F2.warrant[0]:.3e} (W(0⁺) → 0)")
save(vm.plot_me73_figure2(F2), "me73_f2_constant_dividend.png")

# %% [markdown]
# ## 3. Figure 3: the American put (Eq. 52 and engine-dependent CRR curves)

# %%
rule("3. Figure 3: American put")
F3 = vm.me73_figure3_data()
print(F3.caption)
print(f"C* = {F3.C_star:.10f}; Eq. 52 G(E) = {at(F3.S, F3.perpetual, F3.K):.10f}; slope at C* "
      f"{F3.perpetual_slope_at_boundary:g} (one-sided difference {F3.perpetual_fd_slope:.8f})")
for j, t in enumerate(F3.taus):
    print(f"τ {t:g} y (CRR {F3.steps} steps): G(E) = {at(F3.S, F3.finite[j], F3.K):.10f}; "
          f"boundary S* {F3.boundary[j]:.10f} at τ {F3.boundary_tau[j]:.10g} (step "
          f"{int(F3.boundary_step[j])}, tau_gap {F3.boundary_tau_gap[j]:.4g}, node spacing "
          f"{F3.boundary_spacing[j]:.4f}); delta at S* {F3.boundary_delta[j]:.6f}")
save(vm.plot_me73_figure3(F3), "me73_f3_american_put.png")

# %% [markdown]
# ## 4. Figure 4: perpetual down-and-out call (Eq. 57)

# %%
rule("4. Figure 4: Eq. 57")
F4 = vm.me73_figure4_data()
print(F4.caption)
print(f"f(bE = {F4.barrier:g}) = {F4.down_and_out[0]:g}; f(E) = {F4.value_at_K:.12f}; "
      f"f({F4.S[-1]:g}) = {F4.down_and_out[-1]:.10f} (S − f = {F4.S[-1] - F4.down_and_out[-1]:.6f})")
save(vm.plot_me73_figure4(F4), "me73_f4_down_and_out.png")
print(f"figures written to {OUT}")
