# %% [markdown]
# # Markowitz (1952) "Portfolio Selection": Phase 8 replication figures
#
# A `# %%` script (VS Code / Jupytext "percent" cells) that runs top to bottom headless and:
#
# 1. draws the attainable (E, V) cloud of random long-only portfolios and the efficient boundary
#    (`mv_fig1_cloud.png`, paper Fig. 1);
# 2. draws the three-security geometry with X-bar inside the attainable triangle (`mv_fig2_geometry_inside.png`,
#    Fig. 2) and outside it (`mv_fig3_geometry_outside.png`, Fig. 3; ERRATA MK-12 initial edge leg);
# 3. draws the long-only efficient frontier with its corner portfolios and the analytic parabola on the interior
#    stretch (`mv_fig6_frontier.png`, Fig. 6);
# 4. draws the equal-variance segment of footnote 12 (`mv_fig7_segment.png`, Fig. 7; ERRATA MK-05, MK-15);
# 5. prints the corner table of the four-asset universe and the exact-vs-SLSQP agreement.
#
# The paper prints no numbers: every input is synthetic (the U4, Fig-2 and Fig-3 universes of the Phase 8
# contract §4.2) and the figures are schematic. Every number comes from `dlab.meanvar` at run time. Figures go to
# `$DLAB_FIGURE_DIR`, or `docs/figures/markowitz1952/` by default. `MARKOWITZ1952_QUICK=1` runs a reduced mode
# (fewer draws and grid points) for the smoke test. Needs the [plot] extra (matplotlib).
#
# Sources: Phase 8 interface contract §4.1, §0.3 FG1, FG2; SPEC_markowitz_1952 §4, §8 Phase 4; catalog MK.C13;
# ERRATA MK-05, MK-07, MK-12, MK-13, MK-15, MK-25.

# %%
from __future__ import annotations

import os
import pathlib
import sys

try:                                   # a Windows cp1252 console cannot encode σ, μ
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError, OSError):
    pass

import matplotlib

matplotlib.use("Agg")                  # headless

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from dlab.meanvar.frontier import efficient_frontier  # noqa: E402
from dlab.meanvar.solvers import exact_frontier  # noqa: E402
from dlab.meanvar.types import MeanVarInputs  # noqa: E402
from dlab.viz import meanvar as vm  # noqa: E402
from dlab.viz.attribution import save_figure  # noqa: E402


def _repo_root() -> pathlib.Path:
    try:
        return pathlib.Path(__file__).resolve().parents[1]
    except NameError:                  # run cell by cell in an interactive window
        cwd = pathlib.Path.cwd()
        return cwd.parent if cwd.name == "notebooks" else cwd


OUT = pathlib.Path(os.environ.get("DLAB_FIGURE_DIR")
                   or _repo_root() / "docs" / "figures" / "markowitz1952")
QUICK = os.environ.get("MARKOWITZ1952_QUICK", "") not in ("", "0")
N_DRAWS = 800 if QUICK else 6000
GRID_N = 61 if QUICK else 201
N_POINTS = 20 if QUICK else 60
SEED = 1952


def universe(mu, sd, corr, names):
    sd = np.asarray(sd, dtype=float)
    return MeanVarInputs.from_moments(np.asarray(mu, dtype=float), np.outer(sd, sd) * np.asarray(corr),
                                      assets=names, periodicity="annual")


U4 = universe((0.06, 0.08, 0.10, 0.13), (0.12, 0.16, 0.20, 0.28),
              ((1.0, 0.30, 0.20, 0.10), (0.30, 1.0, 0.45, 0.35), (0.20, 0.45, 1.0, 0.55), (0.10, 0.35, 0.55, 1.0)),
              ("A1", "A2", "A3", "A4"))
FIG2 = universe((0.05, 0.09, 0.14), (0.10, 0.18, 0.30), ((1.0, 0.2, 0.1), (0.2, 1.0, 0.4), (0.1, 0.4, 1.0)),
                ("S1", "S2", "S3"))
FIG3 = universe((0.04, 0.07, 0.12), (0.08, 0.15, 0.25), ((1.0, -0.2, 0.5), (-0.2, 1.0, 0.1), (0.5, 0.1, 1.0)),
                ("S1", "S2", "S3"))
OUT.mkdir(parents=True, exist_ok=True)
print(f"figures -> {OUT} (quick mode: {QUICK})")


def _save(fig, name):
    path = save_figure(fig, OUT / name)
    plt.close(fig)
    print(f"wrote {path.name}")


# %% [markdown]
# ## 1. Fig. 1: attainable E-V combinations

# %%
print("\n1. Fig. 1 attainable cloud")
cloud = vm.mv_cloud_data(U4, n_draws=N_DRAWS, n_points=N_POINTS, seed=SEED)
print(f"draws {cloud.n_draws} (seed {cloud.diagnostics['seed']}); GMV E {cloud.gmv_E:.6f} V {cloud.gmv_V:.8f}")
_save(vm.plot_mv_cloud(cloud), "mv_fig1_cloud.png")

# %% [markdown]
# ## 2. Figs. 2 and 3: three-security geometry

# %%
print("\n2. Figs. 2 / 3 three-security geometry")
for tag, inp, name in (("inside", FIG2, "mv_fig2_geometry_inside.png"),
                       ("outside", FIG3, "mv_fig3_geometry_outside.png")):
    geo = vm.mv_geometry_data(inp, grid_n=GRID_N)
    sups = " -> ".join("{" + ",".join(str(i + 1) for i in s) + "}" for s in geo.diagnostics["path_supports"])
    print(f"{tag}: regime {geo.regime}; X-bar ({geo.x_bar[0]:.6f}, {geo.x_bar[1]:.6f}) X3 {geo.x3_bar:.6f}; "
          f"isomean slope {geo.isomean_slope:.6f}; path {sups}; path E {', '.join(f'{e:.6f}' for e in geo.path_E)}")
    _save(vm.plot_mv_geometry(geo), name)

# %% [markdown]
# ## 3. Fig. 6: the efficient frontier and its corners

# %%
print("\n3. Fig. 6 efficient frontier")
front = vm.mv_frontier_data(U4, n_points=N_POINTS, method="slsqp")
print(f"points {front.E.size}; statuses {sorted(set(front.statuses))}; corners "
      f"{', '.join(f'{e:.6f}' for e in front.corners_E)}")
_save(vm.plot_mv_frontier(front), "mv_fig6_frontier.png")

# %% [markdown]
# ## 4. Fig. 7: combining two equal-variance portfolios (footnote 12)

# %%
print("\n4. Fig. 7 equal-variance segment")
S2 = np.asarray(FIG2.sigma)
x = np.array([0.4, 0.1, 0.5])
d = np.array([-0.4, 0.9, -0.5])                       # a zero-sum direction
t = -2.0 * float(x @ S2 @ d) / float(d @ S2 @ d)       # V(x + t d) = V(x)
y = x + t * d
assert y.min() >= 0.0, y
seg = vm.mv_segment_data(FIG2, x, y)
print(f"x {np.round(x, 6).tolist()} y {np.round(y, 6).tolist()}; V_x {seg.V_x:.8f} V_y {seg.V_y:.8f}; "
      f"rho {seg.rho:.6f}; min V(lam) {seg.V.min():.8f} at lam {seg.lam[np.argmin(seg.V)]:.2f}")
_save(vm.plot_mv_segment(seg), "mv_fig7_segment.png")

# %% [markdown]
# ## 5. Corner table (U4) and exact vs SLSQP

# %%
print("\n5. Corner table (U4)")
fr_slsqp = efficient_frontier(U4, n_points=N_POINTS)
fr_exact = exact_frontier(U4)
print(vm.mv_corner_table_text(vm.mv_corner_table_data(fr_slsqp)))
dE = float(np.max(np.abs(fr_slsqp.corners_E - fr_exact.corners_E)))
dx = float(np.max(np.abs(fr_slsqp.corners_x - fr_exact.corners_x)))
print(f"SLSQP sweep vs exact enumeration: max |dE corner| {dE:.3e}; max |dx corner| {dx:.3e}; "
      f"corners complete {fr_slsqp.diagnostics['corners_complete']}")
print(f"endpoint (E = max mu): status {fr_slsqp.endpoint.status}; x {np.round(fr_slsqp.endpoint.x, 12).tolist()}")
print("done")
