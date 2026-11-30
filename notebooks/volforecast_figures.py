# %% [markdown]
# # Track V figures V1-V4 and the Track V dashboard
#
# A `# %%` script (VS Code / Jupytext "percent" cells) that runs top to bottom headless and builds the GREEKS
# §4.5 Track V figures from `dlab.volforecast` through `dlab.viz.volforecast`:
#
# 1. V1 (model → paths): a GJR(1,1,1) return series (seeded) and the conditional σ of GARCH(1,1), GJR(1,1,1) and
#    the RiskMetrics EWMA filtered on it: `vf_paths.png`;
# 2. V2 (term structure): E_t σ²_{t+h}, h = 1..252, from σ²_{t+1} = 2e-4 (mean reversion vs the flat EWMA):
#    `vf_term_structure.png`;
# 3. V3 (news impact): the news-impact curves (GJR asymmetry (α + γ)/α, κ⁻ = ½, ERRATA GV-07): `vf_nic.png`;
# 4. V4 (forecast → value): total variance over 22 sessions in 30 calendar days → σ_BS = √(TV/T_cal) →
#    Black-Scholes value, next to the wrong A-annualized route (ERRATA GV-15 / GV-23): `vf_forecast_value.png`;
# 5. the Track V cause → effect dashboard (V2 and V4 forecast from the V1 series): `vf_dashboard.png`.
#
# Figures go to `$DLAB_FIGURE_DIR`, or `docs/figures/volforecast/` by default (shared with the Phase 6
# `volforecast_lab.py` notebook: every file written here starts with `vf_`; nothing is ever deleted).
# `DLAB_VOLFORECAST_FIGURES_QUICK=1` runs reduced sizes (the non-slow smoke test). Parameters are given (not
# fitted). Every number printed comes from `dlab` at run time. Needs the [plot] extra (matplotlib).
#
# Sources: SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §3.9, §4.3, §4.5 (V1-V4), §6 A13, §8 Phase 4; Phase 8 interface
# contract §0.3 DG4, FG2, §9; specs/COMPONENT_CATALOG.md GV.C18, GV.C23; ERRATA GV-07, GV-15, GV-23.

# %%
from __future__ import annotations

import math
import os
import pathlib
import sys
import time

try:                                   # a Windows cp1252 console cannot encode σ, λ, γ
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError, OSError):
    pass

import matplotlib

matplotlib.use("Agg")                  # headless

import matplotlib.pyplot as plt  # noqa: E402

from dlab.viz import volforecast as vv  # noqa: E402
from dlab.viz.attribution import save_figure  # noqa: E402


def _repo_root() -> pathlib.Path:
    try:
        return pathlib.Path(__file__).resolve().parents[1]
    except NameError:                  # run cell by cell in an interactive window
        cwd = pathlib.Path.cwd()
        return cwd.parent if cwd.name == "notebooks" else cwd


OUT = pathlib.Path(os.environ.get("DLAB_FIGURE_DIR")
                   or _repo_root() / "docs" / "figures" / "volforecast")
QUICK = os.environ.get("DLAB_VOLFORECAST_FIGURES_QUICK", "").strip() not in ("", "0")
SEED = 20261130
N_OBS = 500 if QUICK else 2000
HORIZON = 63 if QUICK else 252
T0 = time.perf_counter()


def rule(title: str) -> None:
    print()
    print(title)
    print("=" * len(title))


def save(fig, name: str) -> None:
    path = save_figure(fig, OUT / name)
    plt.close(fig)
    print(f"wrote {name} ({path.stat().st_size:,} bytes)")


print(f"mode: {'quick (reduced sizes)' if QUICK else 'full'}; n {N_OBS}, horizon {HORIZON}, seed {SEED}")
for mid, p in vv.VF_VALUE_MODELS.items():
    print(f"model {mid}: {dict(p)}")

# %% [markdown]
# ## V1: model → conditional σ paths

# %%
rule("V1 paths")
V1 = vv.vf_paths_data(n=N_OBS, seed=SEED)
print(V1.caption)
save(vv.plot_vf_paths(V1), "vf_paths.png")

# %% [markdown]
# ## V2: forecast term structures from σ²_{t+1} = 2e-4

# %%
rule("V2 term structure")
V2 = vv.vf_term_structure_data(sigma2_next=2e-4, horizon=HORIZON)
print(V2.caption)
for j, mid in enumerate(V2.model_ids):
    picks = [h for h in (1, 5, 22, 63, 252) if h <= HORIZON]
    print(f"{mid}: E σ²(t+h) at h {picks}: " + ", ".join(f"{V2.variance[j, h - 1]:.10e}" for h in picks)
          + f"; long-run {V2.long_run_variance[j]:.6g}; half-life {V2.half_life[j]:.6f} sessions")
save(vv.plot_vf_term_structure(V2), "vf_term_structure.png")

# %% [markdown]
# ## V3: news impact

# %%
rule("V3 news impact")
V3 = vv.vf_nic_data()
print(V3.caption)
EPS = (-0.02, -0.01, 0.0, 0.01, 0.02)
V3_PTS = vv.vf_nic_data(eps=EPS)
for j, mid in enumerate(V3_PTS.model_ids):
    print(f"{mid}: NIC at ε {EPS}: " + ", ".join(f"{x:.6e}" for x in V3_PTS.nic[j])
          + f"; baseline {V3_PTS.baseline_variance[j]:.6e}; asymmetry {V3_PTS.asymmetry[j]:.6f}")
save(vv.plot_vf_nic(V3), "vf_nic.png")

# %% [markdown]
# ## V4: forecast → total variance → σ_BS → value

# %%
rule("V4 forecast value")
V4 = vv.vf_forecast_value_data(sigma2_next=2e-4, S=100.0, K=100.0, r=0.04, q=0.01, sessions=22)
print(V4.caption)
print(f"{'model':<16} {'TV':>14} {'sigma_BS':>12} {'value':>12} {'sigma_A':>12} {'value_A':>12} {'delta':>9}")
for j, mid in enumerate(V4.model_ids):
    print(f"{mid:<16} {V4.total_variance[j]:14.10e} {V4.sigma_bs[j]:12.10f} {V4.price[j]:12.10f} "
          f"{V4.sigma_a_annualized[j]:12.10f} {V4.price_a_annualized[j]:12.10f} {V4.delta[j]:9.6f}")
    assert math.isclose(V4.sigma_bs[j] ** 2 * V4.T_cal, V4.total_variance[j], rel_tol=1e-13)
save(vv.plot_vf_forecast_value(V4), "vf_forecast_value.png")

# %% [markdown]
# ## The Track V cause → effect dashboard (chained on the V1 series)

# %%
rule("Track V dashboard")
DASH = vv.vf_dashboard_data(paths=V1, nic=V3, horizon=HORIZON, chain=True)
print(DASH.caption)
for p in DASH.panels:
    print(f"panel {p}: {DASH.cause_effect[p]}; labels {', '.join(DASH.measures[p])}")
save(vv.plot_vf_dashboard(DASH), "vf_dashboard.png")

print()
print(f"done in {time.perf_counter() - T0:.1f} s")
