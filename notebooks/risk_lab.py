# %% [markdown]
# # P-scenario VaR lab: Phase 8 representative outputs (HP.C15 and the HP Phase 4 templates)
#
# A `# %%` script (VS Code / Jupytext "percent" cells) that runs top to bottom headless and:
#
# 1. fits a GARCH(1,1) to a synthetic daily return history, simulates from the fitted model at its as-of state
#    (point in time) and reports 1-session VaR / ES of a risk-reversal book, full revaluation against the
#    exposure engine's Taylor levels (`risk_f1_var_fan_garch.png`), then the 10-session horizon;
# 2. the same book under a one-session RFSV sample (never point in time: no history) (`risk_f2_var_fan_rfsv.png`);
# 3. the same book under Heston P paths (spot shocks only; v_T reported, not used) (`risk_f3_var_fan_heston.png`);
# 4. the premium-financing line and the declared transaction costs;
# 5. the VRP-history template rendered from persisted (JSON) rows only (`risk_f4_vrp_history.png`);
# 6. notes the box-deviation-by-tenor template (Phase 7 `viz.calibration.cal_box_curve_data`).
#
# Every input is synthetic with fixed seeds; every number comes from `dlab` code at run time. Figures go to
# `$DLAB_FIGURE_DIR`, or `docs/figures/risk/` by default. `RISK_LAB_QUICK=1` runs a reduced number of paths (the
# smoke test). Needs the [plot] extra (matplotlib).
#
# Sources: Phase 8 interface contract §0.3 VR1–VR8, §10.1, §10.2; SPEC_heston_pq_box_rates §3.8, §8 Phase 4;
# catalog HP.C11, HP.C15; ERRATA HP-21, HP-28, GP-16, DO-17.

# %%
from __future__ import annotations

import json
import math
import os
import pathlib
import sys

try:                                   # a Windows cp1252 console cannot encode σ, Δ, Γ
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError, OSError):
    pass

import matplotlib

matplotlib.use("Agg")                  # headless

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from dlab import measures as M  # noqa: E402
from dlab.core.daycount import DAYS_PER_YEAR, SESSIONS_PER_YEAR  # noqa: E402
from dlab.core.snapshot import MarketSnapshot  # noqa: E402
from dlab.exposure.book import Book  # noqa: E402
from dlab.exposure.p_scenarios import (shocks_from_garch, shocks_from_heston, shocks_from_rfsv,  # noqa: E402
                                       var_report)
from dlab.models import heston  # noqa: E402
from dlab.roughvol import rfsv  # noqa: E402
from dlab.viz import risk as vr  # noqa: E402
from dlab.viz.attribution import save_figure  # noqa: E402
from dlab.volforecast import garch, providers, vrp  # noqa: E402


def _repo_root() -> pathlib.Path:
    try:
        return pathlib.Path(__file__).resolve().parents[1]
    except NameError:                  # run cell by cell in an interactive window
        cwd = pathlib.Path.cwd()
        return cwd.parent if cwd.name == "notebooks" else cwd


OUT = pathlib.Path(os.environ.get("DLAB_FIGURE_DIR") or _repo_root() / "docs" / "figures" / "risk")
QUICK = os.environ.get("RISK_LAB_QUICK", "") == "1"
N_PATHS = 4_000 if QUICK else 50_000
ASOF = "2026-11-20T21:00:00Z"
UND = "SPX"
ONE_DAY = 1.0 / DAYS_PER_YEAR


def rule(title: str) -> None:
    print()
    print(title)
    print("=" * len(title))


def save(fig, name: str) -> None:
    path = save_figure(fig, OUT / name)
    plt.close(fig)
    print(f"wrote {name} -> {path.parent}")


def report_lines(tag: str, res) -> None:
    for a in res.alpha:
        lo, hi = res.var_ci[a]
        print(f"{tag} alpha {a:g}: VaR {res.var[a]:.6f} (CI {lo:.6f}, {hi:.6f}), ES {res.es[a]:.6f} "
              f"± {res.es_se[a]:.6f}; Taylor A {res.var_taylor['A'][a]:.6f}, B {res.var_taylor['B'][a]:.6f}")


print(f"figures -> {OUT}")
print(f"mode: {'quick' if QUICK else 'full'} ({N_PATHS} paths)")

# %% [markdown]
# ## The book and the snapshot
# A risk reversal on one underlying: 100 shares, 20 long calls K 105 and 20 short puts K 95, three months, BS
# implied vols 18% / 24% held (sticky strike), r 3%, q 1%, multiplier 1 (so P&L is in index points × units).

# %%
rule("0. Book")
S0, R_RATE, Q_DIV = 100.0, 0.03, 0.01
book = Book.from_arrays(position_id=["EQ", "C105", "P95"], instrument_id=["SPX-EQ", "C105", "P95"],
                        underlying_id=UND, quantity=[100.0, 20.0, -20.0], multiplier=1.0, as_of=ASOF,
                        kind=["equity", "option", "option"], right=["", "call", "put"],
                        style=["", "european", "european"], strike=[np.nan, 105.0, 95.0],
                        expiry=[np.nan, 0.25, 0.25])
snap = MarketSnapshot(ASOF, {UND: S0}, R_RATE, div_yield={UND: Q_DIV},
                      implied_vol={"C105": 0.18, "P95": 0.24}, source="risk lab (synthetic)")
print(f"book: 100 shares, +20 C105, -20 P95, tau 0.25; S {S0:g}, r {R_RATE:g}, q {Q_DIV:g}, IV C 0.18 / P 0.24")

# %% [markdown]
# ## 1. GARCH: conditioned on the as-of state
# The fit sees the history only; the simulation starts at the fit's sigma2_next with burn 0 and the fit's
# parameters, so the sample is point in time (VR3). Clocks are explicit: 1 session = 1 calendar day here
# (Thursday close to Friday close); the 10-session horizon spans 14 calendar days.

# %%
rule("1. GARCH conditioned VaR")
spec = garch.GarchSpec(p=1, o=0, q=1, dist="normal", mean="constant")
hist = garch.simulate(spec, {"mu": 3e-4, "omega": 2e-6, "alpha[1]": 0.08, "beta[1]": 0.90}, 1500, n_paths=1,
                      burn=500, seed=20261130)
fit = garch.fit(hist.returns[0], spec)
print(f"fit {fit.model_id}: " + ", ".join(f"{k} {v:.6g}" for k, v in fit.params.items())
      + f"; sigma2_next {fit.sigma2_next:.6e}; point_in_time {fit.point_in_time}")
sim = garch.simulate(fit.spec, dict(fit.params), 10, n_paths=N_PATHS, burn=0, sigma2_0=fit.sigma2_next,
                     seed=20261201)
g1 = shocks_from_garch(sim, underlying=UND, horizon_sessions=1, horizon_years=ONE_DAY, fit=fit)
res_g1 = var_report(book, snap, g1, financing="none")
print(f"GARCH 1 session: n {res_g1.n_scenarios}, point_in_time {res_g1.point_in_time}, "
      f"base value {res_g1.base_value:.6f}")
report_lines("GARCH 1 session", res_g1)
save(vr.plot_risk_var_fan(vr.risk_var_fan_data(res_g1)), "risk_f1_var_fan_garch.png")
g10 = shocks_from_garch(sim, underlying=UND, horizon_sessions=10, horizon_years=14 * ONE_DAY, fit=fit)
res_g10 = var_report(book, snap, g10, financing="none")
print(f"GARCH 10 sessions / 14 days: n {res_g10.n_scenarios}, point_in_time {res_g10.point_in_time}")
report_lines("GARCH 10 sessions", res_g10)

# %% [markdown]
# ## 2. RFSV: one session, never point in time
# One Euler step from X0 = ln 0.0125 (σ_0 = 1.25% per session, deterministic), simple drift 3e-4 per session.

# %%
rule("2. RFSV VaR")
X0 = math.log(0.0125)
paths_r = rfsv.simulate_rfsv(1, H=0.12, nu=0.3, alpha=0.02, m=X0, X0=X0, steps_per_day=1, n_paths=N_PATHS,
                             S0=S0, mu=3e-4, seed=20261202)
r1 = shocks_from_rfsv(paths_r, underlying=UND, horizon_sessions=1, horizon_years=ONE_DAY)
res_r1 = var_report(book, snap, r1, financing="none")
print(f"RFSV 1 session: n {res_r1.n_scenarios}, sigma0 {math.exp(X0):.6g}, mu {r1.drift:g}, "
      f"point_in_time {res_r1.point_in_time} ({res_r1.reason})")
report_lines("RFSV 1 session", res_r1)
save(vr.plot_risk_var_fan(vr.risk_var_fan_data(res_r1)), "risk_f2_var_fan_rfsv.png")

# %% [markdown]
# ## 3. Heston P paths: spot shocks only
# κ_P 3, θ_P 0.03, ξ 0.4, ρ −0.6, v0 0.04, μ 5% per year, 10 sessions over 14 days, 4 Euler steps per day.
# v_T is carried for reporting; the book is revalued on spot shocks with its implied vols held (VR5).

# %%
rule("3. Heston P VaR")
hp = heston.HestonParams(kappa=3.0, theta=0.03, xi=0.4, rho=-0.6, v0=0.04, measure="P", lam=0.0)
T_h = 14 * ONE_DAY
paths_h = heston.simulate_paths(hp, S0, T_h, 56, N_PATHS, mu=0.05, measure="P", seed=20261203)
h10 = shocks_from_heston(paths_h, underlying=UND, S0=S0, horizon_sessions=10, horizon_years=T_h)
res_h10 = var_report(book, snap, h10, financing="none")
ev = float(np.mean(h10.v_T))
se_v = float(np.std(h10.v_T, ddof=1)) / math.sqrt(h10.v_T.size)
ev_cf = hp.theta + (hp.v0 - hp.theta) * math.exp(-hp.kappa * T_h)
print(f"Heston v_T: mean {ev:.8f} ± {se_v:.8f}, closed form E^P[v_h] {ev_cf:.8f} (h {T_h:.8f} years)")
print("note: " + "; ".join(n for n in res_h10.diagnostics["notes"] if n.startswith("v_T")))
report_lines("Heston 10 sessions", res_h10)
save(vr.plot_risk_var_fan(vr.risk_var_fan_data(res_h10)), "risk_f3_var_fan_heston.png")

# %% [markdown]
# ## 4. Financing
# "premium" books −base·(e^{r h} − 1) as a separate component; transaction costs are declared 0.

# %%
rule("4. Financing")
res_fin = var_report(book, snap, g1, financing="premium")
print(f"financing premium: base {res_fin.base_value:.6f}, r {R_RATE:g}, h {g1.horizon_years:.8f}, component "
      f"{res_fin.financing_component:.10f}; VaR 0.01 none {res_g1.var[0.01]:.6f} -> premium "
      f"{res_fin.var[0.01]:.6f}; transaction costs {res_fin.transaction_costs:g}")
print("record: " + json.dumps({k: res_fin.to_record()[k] for k in ("var", "es", "measures", "point_in_time")}))

# %% [markdown]
# ## 5. VRP history from persisted rows (HP Phase 4 template)
# Weekly monitor rows (30 / 58-day expiries, a constant per-session P forecast at 18% vol); the rows are
# persisted as JSON and the figure is rendered from the JSON alone.

# %%
rule("5. VRP history template")
asofs = [np.datetime64("2026-09-01") + np.timedelta64(7 * i, "D") for i in range(12)]


def _term(tau, iv):
    tau = np.asarray(tau, dtype=float)
    iv = np.asarray(iv, dtype=float)
    return M.MFIVTermStructure(tau=tau, implied_variance=iv, total_variance=iv * tau, status=["ok"] * tau.size,
                               results=(None,) * tau.size,
                               measures={"implied_variance": (M.MODEL_FREE,), "total_variance": (M.MODEL_FREE,)},
                               units={}, diagnostics={})


wave = [0.002 * math.sin(i / 2.0) for i in range(len(asofs))]
terms = [_term([30 / DAYS_PER_YEAR, 58 / DAYS_PER_YEAR], [0.038 + w, 0.040 + 0.5 * w]) for w in wave]
prov = providers.ConstantVarianceProvider(var_per_session=0.18 ** 2 / SESSIONS_PER_YEAR)
rows = vrp.vrp_rows(asofs, terms, prov, expiries_by_asof={a: [a + np.timedelta64(30, "D"),
                                                              a + np.timedelta64(58, "D")] for a in asofs},
                    mfiv_asof_by_asof={a: a for a in asofs})
persisted = json.dumps(vr.risk_vrp_records(rows))
d_vrp = vr.risk_vrp_history_data(json.loads(persisted))
print(f"VRP rows: {d_vrp.asof.size} rows, {d_vrp.asof_dates.size} asof dates, persisted {len(persisted)} bytes; "
      f"vrp_vol_points first {d_vrp.vrp_vol_points[0]:.6f}, last {d_vrp.vrp_vol_points[-1]:.6f}; labels "
      f"{d_vrp.measures['vrp']}")
save(vr.plot_risk_vrp_history(d_vrp), "risk_f4_vrp_history.png")

# %% [markdown]
# ## 6. Box-deviation-by-tenor template
# The second HP Phase 4 template is Phase 7's `dlab.viz.calibration.cal_box_curve_data` / `plot_cal_box_curve`
# (drawn by `notebooks/q_calibration.py` as `cal_f6_box_curve.png`); it is not repeated here.

# %%
rule("6. Box template")
print("box deviation by tenor: dlab.viz.calibration.cal_box_curve_data (Phase 7; cal_f6_box_curve.png)")
print("done")
