# %% [markdown]
# # Track A identification lab: when is 1/2 Gamma dS^2 identified?
#
# A `# %%` script (VS Code / Jupytext "percent" cells) that runs top to bottom headless and:
#
# 1. simulates the constant-sigma Black-Scholes world and recovers the R1 Greek loadings per horizon, with the
#    vega column dropped (dsigma = 0; ERRATA GV-12) (`id_a1_recovery.png`);
# 2. runs R2 / R6 in the deterministic linear spot-vol world: the bucket gamma_hat follows the shadow gamma, not
#    the BS gamma (spec §3.6; ERRATA GV-05) (`id_shadow_scatter.png`);
# 3. repeats R6 with vol noise eta (the Monte Carlo linear world, 1 h and 1 d);
# 4. simulates a Heston rho < 0 world, reprices by CF, inverts to BS IV and runs R1-R6 with plug-in BS Greeks;
#    the results are reported as found, never tuned (spec §6 A6, ID7) (`id_a4_world_compare.png`,
#    `id_a2_deciles.png`);
# 5. shows the multiple-testing procedures on the 20 p-value example, Bonferroni power curves (`id_power.png`)
#    and the size / power of the bucket tests on planted exposures;
# 6. prints the report's persistence record.
#
# A3 (the attribution waterfall) is the Phase 3 figure (`notebooks/greek_pnl_attribution.py`). Every input is
# synthetic with fixed seeds; every number comes from `dlab` code at run time. Figures go to `$DLAB_FIGURE_DIR`,
# or `docs/figures/identification/` by default. `DLAB_IDENTIFICATION_LAB_QUICK=1` runs reduced sizes (the smoke
# test). Needs the [plot] extra (matplotlib).
#
# Sources: Phase 8 interface contract §0.3 ID1-ID8, §7.1, §7.2; SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §3.6, §3.7,
# §4.5 (A1-A4), §6 A6; catalog GV.C08, GV.C10, GV.C11; ERRATA GV-05, GV-12, GV-14, GV-30.

# %%
from __future__ import annotations

import json
import os
import pathlib
import sys

try:                                   # a Windows cp1252 console cannot encode every glyph
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError, OSError):
    pass

import matplotlib

matplotlib.use("Agg")                  # headless

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from dlab.attribution.identification import adjust_pvalues, identify  # noqa: E402
from dlab.attribution.panel import build_pairs  # noqa: E402
from dlab.attribution.synthetic import (planted_exposure_panel, simulate_bs_world,  # noqa: E402
                                        simulate_heston_world, simulate_linear_spot_vol_world)
from dlab.core.daycount import SESSIONS_PER_YEAR  # noqa: E402
from dlab.models.heston import HestonParams  # noqa: E402
from dlab.viz import identification as vi  # noqa: E402
from dlab.viz.attribution import save_figure  # noqa: E402


def _repo_root() -> pathlib.Path:
    try:
        return pathlib.Path(__file__).resolve().parents[1]
    except NameError:                  # run cell by cell in an interactive window
        cwd = pathlib.Path.cwd()
        return cwd.parent if cwd.name == "notebooks" else cwd


OUT = pathlib.Path(os.environ.get("DLAB_FIGURE_DIR") or _repo_root() / "docs" / "figures" / "identification")
QUICK = os.environ.get("DLAB_IDENTIFICATION_LAB_QUICK", "") == "1"
A = float(SESSIONS_PER_YEAR)
TAUS = (10.0, 30.0, 90.0)
MONEYNESS = (0.90, 0.95, 1.00, 1.05, 1.10)
MOVES = (-0.0025, -0.005, -0.01, -0.015, -0.02, 0.0025, 0.005, 0.01, 0.015, 0.02)
M_EDGES = [0.875, 0.925, 0.975, 1.025, 1.075, 1.125]
T_EDGES = np.array([0.0, 20.0, 60.0, 120.0]) / A


def rule(title: str) -> None:
    print()
    print(title)
    print("=" * len(title))


def save(fig, name: str) -> None:
    path = save_figure(fig, OUT / name)
    plt.close(fig)
    print(f"wrote {name} ({path.stat().st_size:,} bytes)")


print(f"figures -> {OUT}" + ("  [QUICK mode]" if QUICK else ""))

# %% [markdown]
# ## 1. BS world: R1 Greek recovery by horizon (A1)

# %%
rule("1. BS world R1")
N_BS = 800 if QUICK else 20000
HZ = ("5min", "1h", "1d", "overnight")
bs_world = simulate_bs_world(n=N_BS, sigma=0.2, mu=0.0, r=0.0, q=0.0, S0=100.0, moneyness=(0.9, 1.1),
                             taus_sessions=TAUS, horizons=HZ, steps_per_session=78, overnight_fraction=0.25,
                             seed=12345)
bs_pairs = build_pairs(bs_world, horizons=HZ, moneyness_edges=M_EDGES, maturity_edges=T_EDGES)
bs_rep = identify(bs_pairs, spot_vol_beta=-0.8)
for h in HZ:
    r1 = bs_rep.r1[h]
    b = np.asarray(r1["loadings"])
    print(f"R1 {h}: " + ", ".join(f"{c} {v:.6f}" for c, v in zip(r1["columns"], b))
          + f"; dropped {', '.join(r1['dropped_columns']) or 'none'}; max|beta - 1| {np.max(np.abs(b - 1)):.3e}; "
          f"n {r1['nobs']}")
print(f"R4 BS world: Corr(dS, dsigma) {bs_rep.r4['1d']['corr_dS_dsigma']}, R5 {bs_rep.r5['1d']['status']}")
noisy = simulate_bs_world(n=N_BS // 4, sigma=0.2, mu=0.0, r=0.0, q=0.0, S0=100.0, moneyness=(0.9, 1.1),
                          taus_sessions=TAUS, horizons=("5min", "1d"), steps_per_session=78, half_spread=0.01,
                          seed=12346)
noisy_rep = identify(build_pairs(noisy, horizons=("5min", "1d"), moneyness_edges=M_EDGES, maturity_edges=T_EDGES),
                     regressions=("R1",))
for h in ("5min", "1d"):
    print(f"R1 {h} with half-spread 0.01: " + ", ".join(
        f"{c} {v:.4f} (se {s:.4f})" for c, v, s in zip(noisy_rep.r1[h]["columns"], noisy_rep.r1[h]["loadings"],
                                                      noisy_rep.r1[h]["se"])))
save(vi.plot_id_a1_recovery(vi.id_a1_recovery_data(bs_rep)), "id_a1_recovery.png")

# %% [markdown]
# ## 2. Linear spot-vol world: R2 and the shadow-gamma test R6

# %%
rule("2. Linear world R2 / R6")
lin = simulate_linear_spot_vol_world(s=-0.8, sigma0=0.18, eta_sd=0.0, r=0.0, q=0.0, S0=100.0, moves=MOVES,
                                     moneyness=MONEYNESS, taus_sessions=TAUS, dt=1 / A)
lin_rep = identify(build_pairs(lin, horizons=("1d",), moneyness_edges=M_EDGES, maturity_edges=T_EDGES),
                   regressions=("R2", "R4", "R6"), cov="classical", spot_vol_beta=-0.8)
r2, r6 = lin_rep.r2["1d"], lin_rep.r6["1d"]
print(f"linear world: Corr(gamma_hat, gamma_bs) {r2['corr_bs']:.6f}, Corr(gamma_hat, gamma_sh) "
      f"{r6['corr_shadow']:.6f}, improved {r6['improved']}")
cell = 2 * 3 + 1                             # moneyness 1.00 (index 2), tau 30 (index 1), moneyness-major
print(f"cell K/S0 1, 30 sessions: gamma_bs {r2['gamma_bs'][cell]:.8f}, gamma_sh {r6['gamma_shadow'][cell]:.8f}, "
      f"gamma_hat {r2['gamma_hat'][cell]:.8f}")
print(f"max |gamma_hat / gamma_sh - 1| {np.max(np.abs(r2['gamma_hat'] / r6['gamma_shadow'] - 1)):.4f}")
print(f"R4 linear world: Corr(dS, dsigma) {lin_rep.r4['1d']['corr_dS_dsigma']:.6f}; VIF flags "
      f"{', '.join(lin_rep.r4['1d']['vif_flags']) or 'none'}")
save(vi.plot_id_shadow_scatter(vi.id_shadow_scatter_data(lin_rep, horizon="1d")), "id_shadow_scatter.png")

# %% [markdown]
# ## 3. Monte Carlo linear world (vol noise 0.5 vol points per session)

# %%
rule("3. MC linear world")
N_MC = 300 if QUICK else 4000
for k, h_name in enumerate(("1h", "1d")):
    h = (12.0 / 78.0 if h_name == "1h" else 1.0) / A
    rng = np.random.default_rng(700 + k)
    mv = 0.18 * np.sqrt(h) * rng.standard_normal(N_MC)
    w = simulate_linear_spot_vol_world(s=-0.8, sigma0=0.18, eta_sd=0.005 * np.sqrt(h * A), r=0.0, q=0.0, S0=100.0,
                                       moves=mv, moneyness=MONEYNESS, taus_sessions=TAUS, dt=h, seed=7)
    rep = identify(build_pairs(w, horizons=(h_name,), moneyness_edges=M_EDGES, maturity_edges=T_EDGES),
                   regressions=("R2", "R6"), spot_vol_beta=-0.8)
    print(f"MC linear {h_name}: Corr(gamma_hat, gamma_bs) {rep.r2[h_name]['corr_bs']:.4f} -> Corr(gamma_hat, "
          f"gamma_sh) {rep.r6[h_name]['corr_shadow']:.4f} (n {N_MC} per bucket)")

# %% [markdown]
# ## 4. Heston rho < 0 world (reported as found)

# %%
rule("4. Heston world (as found)")
hp = HestonParams(kappa=2.0, theta=0.04, xi=0.5, rho=-0.7, v0=0.04, provenance="identification lab")
he_world = simulate_heston_world(params=hp, lam=0.0, mu=0.05, r=0.0, q=0.0, S0=100.0,
                                 strikes=[90.0, 95.0, 100.0, 105.0, 110.0], taus=np.array(TAUS) / A,
                                 horizons=("5min", "1h", "1d"), n_paths=30 if QUICK else 300, seed=2026)
he_pairs = build_pairs(he_world, horizons=("5min", "1h", "1d"), moneyness_edges=M_EDGES, maturity_edges=T_EDGES)
he_rep = identify(he_pairs, spot_vol_beta=-0.8)
for h in ("5min", "1h", "1d"):
    r1 = he_rep.r1[h]
    print(f"Heston {h}: R1 " + ", ".join(f"{c} {v:.4f}" for c, v in zip(r1["columns"], r1["loadings"]))
          + f"; Corr(gamma_hat, gamma_bs) {he_rep.r2[h]['corr_bs']:.4f}; Corr(gamma_hat, gamma_sh) "
          f"{he_rep.r6[h]['corr_shadow']:.4f}; Corr(dS, dsigma) {he_rep.r4[h]['corr_dS_dsigma']:.4f}; "
          f"R5 {he_rep.r5[h]['status']}")
print(f"IV failures (NaN, dropped from pairs): {he_world.diagnostics['n_iv_nan']}")
save(vi.plot_id_a4_world_compare(vi.id_a4_world_compare_data(bs_rep, he_rep, horizon="1d")),
     "id_a4_world_compare.png")
save(vi.plot_id_a2_deciles(vi.id_a2_decile_data(he_rep, horizon="1d")), "id_a2_deciles.png")

# %% [markdown]
# ## 5. Multiple testing, power and planted size / power

# %%
rule("5. Multiple testing and power")
P20 = (0.0001, 0.0008, 0.0039, 0.0041, 0.0042, 0.006, 0.0074, 0.0205, 0.0212, 0.0216, 0.0222, 0.0251,
       0.0269, 0.0345, 0.0459, 0.3240, 0.4262, 0.5719, 0.6528, 0.7590)
for method in ("bonferroni", "holm", "bh"):
    res = adjust_pvalues(P20, method=method, alpha=0.05)
    print(f"20 p-values {method}: {res['n_reject']} rejections; adjusted "
          + ", ".join(f"{v:.4g}" for v in res["adjusted"][:4]) + ", ...")
pw = vi.id_power_data(ms=(9, 15, 45), alpha=0.05)
for m, z in zip(pw.ms, pw.z_B):
    print(f"z_B(m {int(m)}, alpha 0.05) = {z:.10f}")
for d in (2.0, 3.0, 4.0, 5.0):
    print(f"power m 15 delta {d:g}: {np.interp(d, pw.deltas, pw.power[1]):.10f}")
save(vi.plot_id_power(pw), "id_power.png")
REPS = 10 if QUICK else 400
load = np.where(np.arange(15) < 6, 4.0 / np.sqrt(500), 0.0)
fw, hits = 0, np.zeros(15)
for g in np.random.SeedSequence(2026).spawn(REPS):
    rep = identify(planted_exposure_panel(loadings=load, n_per_bucket=500, noise_sd=1.0,
                                          seed=np.random.default_rng(g)), regressions=("R2",), cov="classical")
    rej = np.asarray(rep.testing["reject"])
    fw += bool(rej[6:].any())
    hits += rej
print(f"planted ({REPS} replications): FWER {fw / REPS:.4f} (normal-law reference 0.0296), power "
      f"{hits[:6].mean() / REPS:.4f} (reference 0.8565)")

# %% [markdown]
# ## 6. Persistence record of the BS-world report

# %%
rule("6. Report record")
rec = bs_rep.to_record()
print(json.dumps({k: rec[k] for k in ("kind", "cov", "horizons", "measures")}, sort_keys=True))
print(f"labels: R2 -> {rec['labels']['R2']}")
print("done")
