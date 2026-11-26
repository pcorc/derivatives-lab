# %% [markdown]
# # Track D distributions lab: figures D1-D4 (variance-matched law comparison)
#
# A `# %%` script (VS Code / Jupytext "percent" cells) that runs top to bottom headless and
# rebuilds the four Track D Phase 1 figures from `dlab.viz.distributions`:
#
# 1. D1 (the cause): the density of X = ln(S_T/F) = μ + sZ under the Normal, Laplace, truncated t
#    (ν 4, c 10) and Merton-mixture (λ 1, μ_J −0.05, δ 0.1, σ_d 0.2) laws, linear and log-y;
# 2. D2 (effect 1): OTM price under each law minus Black-Scholes at the same σ, across strikes;
# 3. D3 (effect 2): the Black-Scholes implied-vol smile of each law;
# 4. D4 (effect 3): Greek profiles vs spot (Δ, Γ, scale-vega analytic; vanna, volga, charm by
#    finite differences at fixed law shape);
#
# and writes `D1_densities.png`, `D1_densities_log.png`, `D2_price_diff.png`, `D3_smiles.png` and
# `D4_greek_profiles.png` to `$DLAB_FIGURE_DIR`, or `docs/figures/distributions/` by default.
# Market M0: S 100, T 0.5, r 0.03, q 0.01, σ 0.2. **Which σ:** every law is priced at the common
# σ 0.2 (variance-matched, shape-only comparison), Black-Scholes at the same σ; the mixture is
# therefore at the common σ, not at its Merton σ_total (ERRATA GV-11). Every number printed comes
# from `dlab` code at run time. Needs the [plot] extra (matplotlib).
#
# Sources: Phase 6 interface contract §4.5, §4.2-§4.4, §0.5; SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST
# §4.5 (D1-D4), §8 Phase 1; specs/COMPONENT_CATALOG.md GV.C15; ERRATA GV-06, GV-11, GV-28, GV-29.

# %%
from __future__ import annotations

import os
import pathlib
import sys

try:                                   # a Windows cp1252 console cannot encode σ, μ, Δ, Γ
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError, OSError):
    pass

import matplotlib

matplotlib.use("Agg")                  # headless

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from dlab.viz import distributions as vd  # noqa: E402
from dlab.viz.attribution import save_figure  # noqa: E402


def _repo_root() -> pathlib.Path:
    try:
        return pathlib.Path(__file__).resolve().parents[1]
    except NameError:                  # run cell by cell in an interactive window
        cwd = pathlib.Path.cwd()
        return cwd.parent if cwd.name == "notebooks" else cwd


OUT = pathlib.Path(os.environ.get("DLAB_FIGURE_DIR")
                   or _repo_root() / "docs" / "figures" / "distributions")
SMILE_K = (-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3)
D2_STRIKES = (70.0, 85.0, 100.0, 115.0, 130.0)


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
# ## 1. D1: densities of X at the common σ (linear and log-y)

# %%
rule("1. D1 densities")
D1 = vd.law_density_data()
print(D1.caption)
j0 = int(np.argmin(np.abs(D1.x)))
for j, name in enumerate(D1.law_names):
    print(f"D1 {name}: mu = {D1.mu[j]:.15g}; f_X(0) = {D1.density[j, j0]:.12g}; "
          f"mass on grid = {D1.mass_on_grid[j]:.12g}; legend '{D1.legend_labels[j]}'")
save(vd.plot_law_densities(D1), "D1_densities.png")
save(vd.plot_law_densities(D1, log_y=True), "D1_densities_log.png")

# %% [markdown]
# ## 2. D2: OTM price difference against Black-Scholes at the same σ

# %%
rule("2. D2 price difference")
D2 = vd.law_price_diff_data()
print(D2.caption)
for j, name in enumerate(D2.law_names):
    vals = "; ".join(f"K {k:g} {at(D2.strikes, D2.price_diff[j], k):+.12f}" for k in D2_STRIKES)
    print(f"D2 {name}: {vals}")
normal = D2.law_names.index("normal")
print(f"D2 normal max |law - BS| = {float(np.max(np.abs(D2.price_diff[normal]))):.3e} "
      f"(the Normal law is Black-Scholes)")
save(vd.plot_law_price_diff(D2), "D2_price_diff.png")

# %% [markdown]
# ## 3. D3: implied-vol smiles

# %%
rule("3. D3 smiles")
D3 = vd.law_smile_data()
print(D3.caption)
for j, name in enumerate(D3.law_names):
    vals = "; ".join(f"k {k:+.1f} {at(D3.k, D3.iv[j], k):.12f}" for k in SMILE_K)
    print(f"D3 {name}: {vals}")
normal = D3.law_names.index("normal")
print(f"D3 normal max |IV - sigma| = {float(np.nanmax(np.abs(D3.iv_diff[normal]))):.3e} "
      f"(flat at sigma = {D3.sigma:g})")
save(vd.plot_law_smiles(D3), "D3_smiles.png")

# %% [markdown]
# ## 4. D4: Greek profiles vs spot

# %%
rule("4. D4 Greek profiles")
D4 = vd.law_greek_profile_data()
print(D4.caption)
for j, name in enumerate(D4.law_names):
    vals = "; ".join(f"{g} {at(D4.S, getattr(D4, g)[j], D4.K):.12g}" for g in D4.greek_names)
    print(f"D4 {name} at S = K = {D4.K:g}: {vals}")
for w in D4.diagnostics["warnings"]:
    print(f"warning: {w}")
save(vd.plot_law_greek_profiles(D4), "D4_greek_profiles.png")
print(f"figures written to {OUT}")
