# %% [markdown]
# # Rough volatility: the synthetic figure suite (Gatheral, Jaisson and Rosenbaum 2014 analogues)
#
# A `# %%` script (VS Code / Jupytext "percent" cells) that runs top to bottom headless from one seed and
# rebuilds the synthetic figure suite of SPEC_ROUGH_VOLATILITY Phase 4 from `dlab.viz.roughvol`
# (Phase 6 contract §8.3; catalog RV.C11):
#
# 1. the simulations: RFSV log σ with H 0.14, ν 0.3, α 5e-4, m −5 (spec §3.10 reference), one seed;
# 2. Figs 2.4 / 2.6 (log m(q, Δ) vs log Δ; ζ_q vs q) and Fig 2.7 (increment histograms);
# 3. Figs 3.1-3.3 (autocovariance on Δ^(2H); the log-log view with its R² and computed curvature) and Fig 3.4
#    (FSV m2 vs the RFSV line);
# 4. Fig 3.5 RV branch (point / 8-hour / full-day proxy bias) and Fig 3.6 (a simulated σ path);
# 5. Fig 4.1 (V(t), RFSV and an iid reshuffle) and Fig 4.2 (ACF and demeaned fractional difference);
# 6. Figs C.1 / C.2 and Table C.1 (closed forms), the [X] kernel weights;
# 7. the split-sample H table (Table B.2 analogue) and the synthetic P tables (`BacktestTable.table()`,
#    targets `log_var` and `total_var`; the paper's look-ahead Ĥ, labelled);
# 8. real data: data-gated (an optional `$DLAB_RV_CSV` with a header row `date,<estimator>` and one row per
#    session, read with the standard-library `csv` module into a `dlab.data.RVSeries`: pandas is allowed only in
#    `dlab/data/io.py`, AGENTS.md).
#
# Figures go to `$DLAB_FIGURE_DIR`, or `docs/figures/roughvol/` by default, with the printed tables in
# `rough_tables.txt`. `DLAB_ROUGH_VOLATILITY_QUICK=1` runs reduced sizes (the non-slow test). Every number
# printed comes from `dlab` code at run time; captions say "synthetic". Needs the [plot] extra.
#
# Sources: Phase 6 interface contract §8.3, §8.1, §7.1; SPEC_ROUGH_VOLATILITY Phase 4, §3.2-§3.10, §6.3,
# §6.7; catalog RV.C11; ERRATA RV-04, RV-07, RV-10, RV-11, RV-20, RV-25, RV-26.

# %%
from __future__ import annotations

import os
import pathlib
import sys
import warnings

try:                                   # a Windows cp1252 console cannot encode σ, Δ, Ĥ
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError, OSError):
    pass

import matplotlib

matplotlib.use("Agg")                  # headless


def _note(message, category, *args, **kwargs) -> None:
    """Library warnings (e.g. ERRATA RV-27's R² < 0.95 note) are printed as notes on stdout."""
    print(f"note ({category.__name__}): {message}")


warnings.showwarning = _note

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from dlab.roughvol.evaluate import backtest  # noqa: E402
from dlab.roughvol.rfsv import daily_proxy, simulate_rfsv  # noqa: E402
from dlab.viz import roughvol as vr  # noqa: E402
from dlab.viz.attribution import save_figure  # noqa: E402


def _repo_root() -> pathlib.Path:
    try:
        return pathlib.Path(__file__).resolve().parents[1]
    except NameError:                  # run cell by cell in an interactive window
        cwd = pathlib.Path.cwd()
        return cwd.parent if cwd.name == "notebooks" else cwd


OUT = pathlib.Path(os.environ.get("DLAB_FIGURE_DIR") or _repo_root() / "docs" / "figures" / "roughvol")
QUICK = os.environ.get("DLAB_ROUGH_VOLATILITY_QUICK", "").strip() not in ("", "0")
SEED = 20261126
REF = dict(H=0.14, nu=0.3, alpha=5e-4, m=-5.0)
N_DAYS, N_PROXY, N_RACE = (1500, 1500, 800) if QUICK else (3500, 3500, 3500)
TABLES: list[str] = []


def rule(title: str) -> None:
    print()
    print(title)
    print("=" * len(title))


def save(fig, name: str) -> None:
    path = save_figure(fig, OUT / name)
    plt.close(fig)
    print(f"wrote {name} ({path.stat().st_size:,} bytes)")


def table(text: str) -> None:
    print(text)
    TABLES.append(text)


# %% [markdown]
# ## 1. Simulations (one seed)

# %%
rule("1. Simulations")
print(f"mode: {'quick (reduced sizes)' if QUICK else 'full'}; seed {SEED}; RFSV H {REF['H']}, nu {REF['nu']}, "
      f"alpha {REF['alpha']}, m {REF['m']}")
DAILY = simulate_rfsv(N_DAYS, steps_per_day=1, n_paths=3, seed=SEED, **REF)
X = np.asarray(DAILY.log_sigma[:, 1:])            # daily log σ at the session points (spec §3.10)
x = X[0]
INTRADAY = simulate_rfsv(N_PROXY, steps_per_day=24, n_paths=1, seed=SEED + 1, **REF)
RACE = simulate_rfsv(N_RACE, steps_per_day=8, n_paths=1, seed=SEED + 2, **REF)
RV_RACE = daily_proxy(RACE, kind="full").to_rvseries(0)
print(f"daily: {N_DAYS} days x 3 paths (seed {SEED}); mean log sigma path 0 = {float(x.mean())!r}")
print(f"intraday: {N_PROXY} days x 24 steps (seed {SEED + 1}); race: {N_RACE} days x 8 steps, full-day proxy "
      f"(seed {SEED + 2})")

# %% [markdown]
# ## 2. Figs 2.4 / 2.6 (scaling) and Fig 2.7 (increments)

# %%
rule("2. Scaling and increments")
F24 = vr.rough_scaling_data(x, input_scale="log_sigma")
print(F24.caption)
print(f"2.4 H = {F24.H!r}; nu = {F24.nu!r}")
for q, z in zip(F24.q_grid, F24.zeta):
    print(f"2.6 q {q:g} zeta {float(z)!r}")
save(vr.plot_rough_scaling(F24), "rough_fig2_4_2_6_scaling.png")
F27 = vr.rough_increments_data(x)
print(F27.caption)
for lag, sd, k in zip(F27.lags, F27.sd, F27.excess_kurtosis):
    print(f"2.7 lag {int(lag)} sd {float(sd)!r} excess_kurtosis {float(k)!r}")
save(vr.plot_rough_increments(F27), "rough_fig2_7_increments.png")

# %% [markdown]
# ## 3. Figs 3.1-3.3 (autocovariance structure) and Fig 3.4 (FSV m2)

# %%
rule("3. Autocovariance and FSV")
F31 = vr.rough_autocov_data(x, H=F24.H)
print(F31.caption)
print(f"3.1 H_used {F31.H!r} e8_slope {F31.e8_slope!r} e8_r2 {F31.e8_r2!r} e9_slope {F31.e9_slope!r} "
      f"e9_r2 {F31.e9_r2!r} loglog_slope {F31.loglog_slope!r} loglog_r2 {F31.loglog_r2!r}")
print(f"3.3 loglog_curvature {F31.loglog_curvature!r} t {F31.loglog_curvature_t!r}")
save(vr.plot_rough_autocov(F31), "rough_fig3_1_3_3_autocov.png")
F34 = vr.rough_fsv_m2_data()
print(F34.caption)
for k in (1, 2, 5, 10, 30, 100):
    print(f"3.4 delta {k} m2 {float(F34.m2[k - 1])!r}")
print(f"3.4 two_var {F34.two_var!r}")
save(vr.plot_rough_fsv_m2(F34), "rough_fig3_4_fsv_m2.png")

# %% [markdown]
# ## 4. Fig 3.5 RV branch (proxy bias) and Fig 3.6 (σ path)

# %%
rule("4. Proxy bias and sigma path")
F35 = vr.rough_proxy_bias_data(INTRADAY)
print(F35.caption)
for kind, dd, h, ht in zip(F35.kinds, F35.delta_days, F35.H_hat, F35.H_theory):
    print(f"3.5 {kind} delta_days {float(dd)!r} H_hat {float(h)!r} H_theory {float(ht)!r}")
save(vr.plot_rough_proxy_bias(F35), "rough_fig3_5_proxy_bias.png")
F36 = vr.rough_sigma_path_data(DAILY)
print(F36.caption)
print(f"3.6 sigma_min {F36.sigma_min!r} sigma_max {F36.sigma_max!r}")
save(vr.plot_rough_sigma_path(F36), "rough_fig3_6_sigma_path.png")

# %% [markdown]
# ## 5. Fig 4.1 (V(t)) and Fig 4.2 (ACF and fractional differencing)

# %%
rule("5. Long memory")
rv = np.exp(2.0 * x)
iid = np.random.default_rng(SEED).permutation(rv)   # same marginal, iid order
F41 = vr.rough_vt_data({"rfsv": rv, "iid reshuffle": iid})
print(F41.caption)
for name, s in zip(F41.names, F41.slope):
    print(f"4.1 {name} slope {float(s)!r}")
save(vr.plot_rough_vt(F41), "rough_fig4_1_vt.png")
F42 = vr.rough_acf_data(x)
print(F42.caption)
print(f"4.2 lag1_level {float(F42.rho_level[0])!r} max_abs_fd {F42.max_abs_fd!r} share_outside_fd "
      f"{F42.share_outside_fd!r}")
save(vr.plot_rough_acf(F42), "rough_fig4_2_acf.png")

# %% [markdown]
# ## 6. Appendix C (f(θ), Table C.1) and the kernel weights

# %%
rule("6. Appendix C and kernel")
FC1 = vr.rough_f_theta_data()
print(FC1.caption)
for m, v in zip(FC1.marks, FC1.f_marks):
    print(f"C.1 theta {float(m)!r} f {float(v)!r}")
save(vr.plot_rough_f_theta(FC1), "rough_figC_1_f_theta.png")
FC2 = vr.rough_m_delta_data()
print(FC2.caption)
for w, a, h in zip(FC2.windows, FC2.alpha_hat, FC2.H_hat):
    print(f"C.2 window {float(w)!r} alpha_hat {float(a)!r} H_hat {float(h)!r}")
table(FC2.table_text)
save(vr.plot_rough_m_delta(FC2), "rough_figC_2_m_delta.png")
FKW = vr.rough_kernel_weights_data()
print(FKW.caption)
for dd, mass, w in zip(FKW.deltas, FKW.raw_mass, FKW.weights):
    print(f"kernel delta {int(dd)} raw_mass {float(mass)!r} w0 {float(w[0])!r}")
save(vr.plot_rough_kernel_weights(FKW), "rough_kernel_weights.png")

# %% [markdown]
# ## 7. Split-sample H (Table B.2 analogue) and the synthetic P tables

# %%
rule("7. Split-sample H and P tables")
FSS = vr.rough_split_sample_data({f"path {i}": X[i] for i in range(X.shape[0])}, n_splits=2,
                                 input_scale="log_sigma")
print(FSS.caption)
for name, h, hf in zip(FSS.names, FSS.H, FSS.H_full):
    print(f"split {name} H {' '.join(repr(float(v)) for v in h)} H_full {float(hf)!r}")
table(vr.format_rough_split_sample(FSS))
for target in ("log_var", "total_var"):
    bt = backtest(RV_RACE, horizons=(1, 5, 20), window=500, lookahead="paper", target=target)
    pf = bt.diagnostics["paper_fit"]
    print(f"P {target}: paper look-ahead fit H {float(pf['H_hat'])!r} nu {float(pf['nu_hat'])!r}; point_in_time {bt.point_in_time}; "
          f"H_source {bt.H_source}")
    for m, h, p, n in zip(bt.model_id, bt.horizon.tolist(), bt.p.tolist(), bt.n_origins.tolist()):
        print(f"P {target} {m} {h} {p!r} n {n}")
    table(bt.table())

# %% [markdown]
# ## 8. Real data (data-gated)

# %%
rule("8. Real data")
CSV = os.environ.get("DLAB_RV_CSV", "").strip()
if not CSV:
    print("data-gated: DLAB_RV_CSV not set (runbook phase6_data_gated.md §1.5 (6)); synthetic figures only")
else:
    import csv

    from dlab.data.schemas import RVSeries
    from dlab.roughvol.adapters import prepare_rv

    with open(CSV, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    header, body = rows[0], [r for r in rows[1:] if r]
    series = RVSeries(np.array([r[0].strip() for r in body], dtype="datetime64[D]"),
                      np.array([float(r[1]) for r in body]), estimator=header[1].strip())
    prep = prepare_rv(series)
    label = f"data: {pathlib.Path(CSV).name}"
    real = vr.rough_scaling_data(np.asarray(prep.log_sigma), input_scale="log_sigma", data=label)
    print(real.caption)
    save(vr.plot_rough_scaling(real), "rough_data_scaling.png")
    real_vt = vr.rough_vt_data({"data": np.asarray(prep.rv)}, data=label)
    print(real_vt.caption)
    save(vr.plot_rough_vt(real_vt), "rough_data_vt.png")

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "rough_tables.txt").write_text("\n\n".join(TABLES) + "\n", encoding="utf-8")
print("wrote rough_tables.txt")
print(f"figures written to {OUT}")
