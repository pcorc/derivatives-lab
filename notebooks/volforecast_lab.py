# %% [markdown]
# # Volatility forecasting lab (P measure): ladder, spec search, GARCH / GJR / EWMA, evaluation, bridge, VRP
#
# A seeded, synthetic, text-only `# %%` script (VS Code / Jupytext "percent" cells) that runs top to
# bottom and prints the Phase 6 representative output of `dlab.volforecast` and `dlab.econometrics`
# (no figure in Phase 6; the G1 / V1-V4 figures are Phase 8):
#
# 1. the simulated data: GARCH(1,1) (ω 1e-6, α 0.08, β 0.90; normal) decimal log returns from
#    `volforecast.garch.simulate`, dated on weekday sessions ending 2026-11-24;
# 2. the pre-fit ladder (`econometrics.timeseries_tests.prefit_ladder`: ADF, KPSS, Ljung-Box, ARCH-LM);
# 3. the `econometrics.garch_spec.spec_search` BIC table with `bic_pct` and the p × q heatmap plot-data
#    array (`arch` index convention, ERRATA MS-32: p = ARCH ε² lags, q = GARCH σ² lags);
# 4. the fitted GARCH(1,1), GJR(1,1) and EWMA (λ 0.94, fixed) parameters with robust SEs;
# 5. the forecast term structure (per-session variance, total variance, annualized display vol);
# 6. the V7 evaluation table (`evaluation.evaluate(...).summary_table()`) and the DM matrix;
# 7. the bridge σ_BS table across the GV-23 calendars (`bridge.forecast_value`);
# 8. a VRP term structure on a `data.synthetic.bs_chain` strip through a `providers.ModelProvider`.
#
# **BIC scale.** The MASTER spec's BIC heatmap is on ×100 *simple* returns; dlab fits *decimal log* returns.
# Compare through `bic_pct` = BIC + 2n ln 100 (ERRATA GV-10), never the raw BIC; the simple-vs-log difference
# is not adjusted (it is second order for daily returns and the MASTER sample is private).
#
# Writes everything it prints to `volforecast_lab.txt` in `$DLAB_FIGURE_DIR`, or
# `docs/figures/volforecast/` by default. `DLAB_VOLFORECAST_LAB_QUICK=1` runs reduced sizes (the non-slow test).
# numpy + scipy only (no extra needed). Every number printed comes from `dlab` code at run time.
#
# Sources: Phase 6 interface contract §6.2b, §2.3, §3.1, §5, §6; SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §3.9,
# §6 A13; SPEC_DERIVATIVES_LAB §3.10; SPEC_heston_pq_box_rates §3.6; MASTER §4 item 8; catalog GV.C17, GV.C18,
# GV.C21, GV.C23, HP.C11, MS.C30; ERRATA GV-10, MS-32, GV-15, GV-23, GV-24, GV-25, GV-26, HP-21, VS-14, HP-20.

# %%
from __future__ import annotations

import math
import os
import pathlib
import sys

try:                                   # a Windows cp1252 console cannot encode σ, ω, α, β, γ, λ
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError, OSError):
    pass

import numpy as np  # noqa: E402

from dlab import measures  # noqa: E402
from dlab.core.daycount import DAYS_PER_YEAR, SESSIONS_PER_YEAR, busdays_between, year_fraction  # noqa: E402
from dlab.data import ReturnSeries, synthetic  # noqa: E402
from dlab.econometrics.garch_spec import spec_search  # noqa: E402
from dlab.econometrics.timeseries_tests import prefit_ladder  # noqa: E402
from dlab.volforecast import evaluation, ewma, garch  # noqa: E402
from dlab.volforecast.base import PCT_SCALE, VOL_POINTS  # noqa: E402
from dlab.volforecast.bridge import forecast_value  # noqa: E402
from dlab.volforecast.providers import ConstantVarianceProvider, ModelProvider  # noqa: E402
from dlab.volforecast.vrp import vrp_term_structure  # noqa: E402


def _repo_root() -> pathlib.Path:
    try:
        return pathlib.Path(__file__).resolve().parents[1]
    except NameError:                  # run cell by cell in an interactive window
        cwd = pathlib.Path.cwd()
        return cwd.parent if cwd.name == "notebooks" else cwd


OUT = pathlib.Path(os.environ.get("DLAB_FIGURE_DIR")
                   or _repo_root() / "docs" / "figures" / "volforecast")
QUICK = os.environ.get("DLAB_VOLFORECAST_LAB_QUICK", "").strip() not in ("", "0")

# sizes: sample n, window W, refit cadence k (origin ordinals in the evaluator; sessions in the provider), and
# the evaluation origin step
N_OBS, WINDOW, REFIT, STEP = (900, 400, 20, 5) if QUICK else (3000, 1000, 50, 1)
SEED = 20261125
TRUE = {"omega": 1e-6, "alpha[1]": 0.08, "beta[1]": 0.90}
SPEC_G, SPEC_GJR = garch.GarchSpec(), garch.GarchSpec(o=1)
LAM = ewma.RISKMETRICS_LAMBDA
END = np.datetime64("2026-11-24")
HORIZONS = (1, 5)
TERM_H = (1, 5, 10, 21, 63, 126, 252)
A = float(SESSIONS_PER_YEAR)
# GV-23 calendars: key -> (asof, expiry, holidays)
ONE_YEAR_HOLIDAYS = ("2026-11-26", "2026-12-25", "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26",
                     "2027-05-31", "2027-06-18", "2027-07-05", "2027-09-06")
CALENDARS = {
    "n22": ("2026-11-02", "2026-12-02", ()),
    "n21_thanksgiving": ("2026-11-24", "2026-12-24", ("2026-11-26",)),
    "fri_mon": ("2026-11-20", "2026-11-23", ()),
    "wed_fri_thanksgiving": ("2026-11-25", "2026-11-27", ("2026-11-26",)),
    "thu_fri": ("2026-11-19", "2026-11-20", ()),
    "one_year": ("2026-11-24", "2027-11-24", ONE_YEAR_HOLIDAYS),
}
V_CONST = 0.18 ** 2 / A                     # constant per-session variance of the bridge table
S0, K0, R0, Q0 = 100.0, 100.0, 0.04, 0.01
# VRP: flat 20% BS chain at the sample end (2026-11-24 21:00Z), three expiries, dK 0.5 on [50, 200]
VRP_EXPIRIES = ("2026-12-24", "2027-01-22", "2027-02-19")
VRP_HOLIDAYS = ("2026-11-26", "2026-12-25", "2027-01-01", "2027-01-18", "2027-02-15")
VRP_SIGMA = 0.20
VRP_STRIKES = np.arange(50.0, 200.0 + 1e-9, 0.5)

LINES: list[str] = []


def say(text: str = "") -> None:
    print(text)
    LINES.append(text)


def rule(title: str) -> None:
    say()
    say(title)
    say("=" * len(title))


def fmt_params(params, se=None) -> str:
    parts = []
    for k, v in params.items():
        s = f"{k} {v:.10e}"
        if se is not None and k in se:
            s += f" (se {se[k]:.3e})"
        parts.append(s)
    return "; ".join(parts)


# %% [markdown]
# ## 1. Data

# %%
say("volforecast_lab: P-measure volatility forecasting (Phase 6 representative output; synthetic, seeded)")
say("BIC scale: the MASTER BIC heatmap is on x100 simple returns; dlab fits decimal log returns. "
    "Compare through bic_pct = BIC + 2n ln 100 (ERRATA GV-10).")
say(f"mode: {'quick (reduced sizes)' if QUICK else 'full'}; n {N_OBS}, window {WINDOW}, refit_every {REFIT}, "
    f"step {STEP}; seed {SEED}")

rule("1. Data: simulated GARCH(1,1) returns")
sim = garch.simulate(SPEC_G, TRUE, N_OBS, seed=SEED)
r = np.array(sim.returns[0], dtype=float)
dates = np.busday_offset(END, np.arange(-(N_OBS - 1), 1), roll="backward").astype("datetime64[D]")
rs = ReturnSeries(dates, r, name="SYN")
mom = garch.garch_moments(SPEC_G, TRUE)
say(f"true params: {fmt_params(TRUE)}")
say(f"true persistence {mom['persistence']:.6f}; unconditional variance {mom['unconditional_variance']:.6e} "
    f"per session; long-run vol sqrt(A var) {math.sqrt(A * mom['unconditional_variance']):.6f} (A = {A:g})")
say(f"sample: n {r.size}; {dates[0]} .. {dates[-1]}; mean {r.mean():.6e}; sd {r.std(ddof=1):.6e}; "
    f"measure {rs.measure}")

# %% [markdown]
# ## 2. Pre-fit ladder

# %%
rule("2. Pre-fit ladder (ADF, KPSS on returns; Ljung-Box, ARCH-LM on mean residuals)")
ladder = prefit_ladder(rs)
for key, res in ladder.items():
    lag = "-" if res.lags is None else str(res.lags)
    say(f"ladder {key}: stat {res.statistic:.10f}; p {res.pvalue:.6f}; lags {lag}; nobs {res.nobs}; "
        f"{res.conclusion_5pct}; measure {res.measure}")
rej = {k: bool(v.pvalue < 0.05) for k, v in ladder.items()}
say(f"reading: ADF {'rejects' if rej['adf'] else 'does not reject'} a unit root; KPSS "
    f"{'rejects' if rej['kpss'] else 'does not reject'} stationarity; Ljung-Box on the levels "
    f"{'finds' if rej['ljung_box'] else 'finds no'} serial correlation at 5%; ARCH-LM "
    f"{'rejects' if rej['arch_lm'] else 'does not reject'} no-ARCH"
    + (", so a GARCH fit is warranted." if rej["arch_lm"] else "."))

# %% [markdown]
# ## 3. Specification search

# %%
rule("3. Specification search: BIC table (arch convention, MS-32: p = ARCH lags, q = GARCH lags)")
ss = spec_search(rs)
say(f"cells {len(ss.bic)}; n {ss.n}; convention '{ss.convention}'; measure {ss.measure}; "
    f"bic_pct offset 2n ln {PCT_SCALE:g} = {2.0 * ss.n * math.log(PCT_SCALE):.6f}")
say(f"{'     model':<20} {'p':>2} {'q':>2} {'k':>2} {'loglik':>18} {'BIC (decimal)':>18} {'bic_pct (x100)':>18} "
    f"{'conv':>5} {'bound':>5}")
for i in range(len(ss.bic)):
    say(f"spec {ss.diagnostics['model_ids'][i]:<15} {int(ss.p[i]):>2} {int(ss.q[i]):>2} {int(ss.k[i]):>2} "
        f"{ss.loglik[i]:>18.8f} {ss.bic[i]:>18.8f} {ss.bic_pct[i]:>18.8f} {str(bool(ss.converged[i])):>5} "
        f"{str(bool(ss.boundary[i])):>5}")
am = ss.argmin
say(f"argmin BIC: p {am['p']}, q {am['q']}, dist {am['dist']}, mean {am['mean']} "
    f"({ss.diagnostics['argmin_model_id']}); BIC {am['bic']:.8f}")
heat = ss.as_grid("bic")[0, 0, 0]
say(f"heatmap plot data: BIC, rows p {tuple(int(v) for v in np.unique(ss.p))}, "
    f"columns q {tuple(int(v) for v in np.unique(ss.q))} (shape {heat.shape})")
for i, row in enumerate(heat):
    say(f"heatmap p {i + 1}: " + " ".join(f"{v:.6f}" for v in row))
say(f"BIC per observation on x100 returns: {ss.bic_pct.min() / ss.n:.6f} (MASTER plausible range 1.98-2.07 on "
    "S&P data; synthetic data need not match)")

# %% [markdown]
# ## 4. Fitted parameters

# %%
rule("4. Fitted parameters (QMLE, robust SEs; EWMA lambda fixed)")
fit_g = garch.fit(rs, SPEC_G)
fit_j = garch.fit(rs, SPEC_GJR)
fit_e = ewma.EWMAModel(lam=LAM).fit(rs)
for name, f in (("garch11-normal", fit_g), ("gjr11-normal", fit_j)):
    say(f"fit {name}: {fmt_params(f.params, f.se)}")
    say(f"fit {name}: loglik {f.loglik:.8f}; persistence {f.persistence:.8f}; unconditional variance "
        f"{f.unconditional_variance:.6e}; half-life {f.half_life:.4f} sessions; converged {f.converged}; "
        f"cov_type {f.cov_type}; sigma2_next {f.sigma2_next:.12e}")
say(f"fit ewma: lam {fit_e.params['lam']:.2f} (fixed, not estimated: no SE); loglik {fit_e.loglik:.8f}; "
    f"sigma2_next {fit_e.sigma2_next:.12e}")
say("true-parameter check: |garch estimate - true| / se = " + ", ".join(
    f"{k} {abs(fit_g.params[k] - TRUE[k]) / fit_g.se[k]:.2f}" for k in TRUE))

# %% [markdown]
# ## 5. Forecast term structure

# %%
rule("5. Forecast term structure at the sample end (per-session variance, total, annualized display vol)")
H_MAX = max(TERM_H)
fc = {"garch11-normal": garch.forecast(fit_g, H_MAX), "gjr11-normal": garch.forecast(fit_j, H_MAX),
      "ewma": ewma.EWMAModel(lam=LAM).forecast(fit_e, H_MAX)}
say(f"origin {fc['garch11-normal'].origin}; display vol = sqrt(A TV(h) / h), A = {A:g}")
say(f"{'model':<16} {'h':>4} {'E sigma2_(t+h)':>16} {'TV(h)':>16} {'vol(h)':>9}")
for name, f in fc.items():
    for h in TERM_H:
        tv = f.total_at(h)
        say(f"term {name:<14} {h:>4} {f.variance[h - 1]:>16.10e} {tv:>16.10e} {math.sqrt(A * tv / h):>9.6f}")
    say(f"term {name} measure {f.measure}")

# %% [markdown]
# ## 6. V7 evaluation table

# %%
rule("6. V7 evaluation table (rolling origin, point in time)")
forecasters = {
    "garch11-normal": garch.GarchForecaster(SPEC_G),
    "gjr11-normal": garch.GarchForecaster(SPEC_GJR),
    "ewma": ewma.EWMAForecaster(lam=LAM),
    "true-params": garch.ParamForecaster(SPEC_G, TRUE, forecaster_id="true-params"),
}
ev = evaluation.evaluate(forecasters, returns=rs, proxy="squared_returns", horizons=HORIZONS, window=WINDOW,
                         refit_every=REFIT, step=STEP)
say(f"origins {ev.origins.size} ({ev.origins[0]} .. {ev.origins[-1]}, step {STEP}); window {WINDOW}; "
    f"refit_every {REFIT} origins; "
    f"refits per fitted model {len(ev.refit_log['garch11-normal'])}")
for line in ev.summary_table().splitlines():
    say(line)
for h in HORIZONS:
    dm = ev.dm[h]
    say(f"DM matrix H {h} (HLN, uniform kernel, t_(n-1); row minus column, Patton QLIKE; negative = row better):")
    for i, mi in enumerate(dm.models):
        say(f"dm H {h} {mi:<15} " + " ".join(
            "        -" if i == j else f"{dm.stat_hln[i, j]:>+9.3f}" for j in range(len(dm.models))))
    say(f"dm H {h} columns: {', '.join(dm.models)}")
say("mean Patton QLIKE (exact, for checking): " + "; ".join(
    f"{m} H {h} {float(np.mean(ev.loss[m][h]['patton'])):.10f}" for m in forecasters for h in HORIZONS))

# %% [markdown]
# ## 7. Bridge across the GV-23 calendars

# %%
rule("7. Bridge sigma_BS = sqrt(TV(n) / T_cal) across the GV-23 calendars (GV-15, GV-23)")
const = ConstantVarianceProvider(var_per_session=V_CONST)
g_long = garch.forecast(fit_g, H_MAX + 10)
say(f"constant per-session variance 0.18^2/A = {V_CONST:.10e} (sqrt(A v) = 0.18 flat in n; sigma_BS is not); "
    f"fitted GARCH(1,1) forecast from {g_long.origin} with sessions = n counted from that origin (a what-if on n; "
    "not a forecast as of each calendar's asof, which VF12 would refuse for an origin after asof)")
say(f"ATM call S = K = {S0:g}, r {R0:g}, q {Q0:g}")
say(f"{'calendar':<22} {'asof':>10} {'expiry':>10} {'n':>4} {'T_cal d':>7} {'sigma_BS const':>14} "
    f"{'call const':>11} {'sigma_BS garch':>14}")
for key, (asof, expiry, hol) in CALENDARS.items():
    T = year_fraction(np.datetime64(asof), np.datetime64(expiry))
    n = int(busdays_between(asof, expiry, hol, inclusive="end"))
    pc = forecast_value(S0, K0, T, R0, const.forecast(asof, n), Q0, "call", asof=asof, expiry=expiry,
                        holidays=hol)
    pg = forecast_value(S0, K0, T, R0, g_long, Q0, "call", sessions=n)
    d = pc.diagnostics
    say(f"bridge {key:<22} {asof} {expiry} {int(d['n_sessions']):>4} {T * DAYS_PER_YEAR:>7.0f} "
        f"{d['sigma_bs']:>14.10f} {float(pc.price):>11.6f} {pg.diagnostics['sigma_bs']:>14.10f}")
say(f"bridge labels: {pc.measure} / {pc.model_id}; {pg.measure}")

# %% [markdown]
# ## 8. VRP term structure

# %%
rule("8. VRP term structure: MFIV (bs_chain strip) minus the GARCH ModelProvider forecast")
snap = synthetic.bs_chain(S0, R0, Q0, VRP_SIGMA,
                          [year_fraction(END, np.datetime64(e)) for e in VRP_EXPIRIES], VRP_STRIKES,
                          rel_spread=0.0, asof=np.datetime64("2026-11-24T21:00"))
term = measures.mfiv_term_structure(snap)
prov = ModelProvider(garch.GarchForecaster(SPEC_G), returns=rs, window=WINDOW, refit_every=REFIT)
vr = vrp_term_structure(term, prov, asof=END, expiries=list(VRP_EXPIRIES), mfiv_asof=snap.asof,
                        holidays=VRP_HOLIDAYS)
t_idx = r.size - 1
anchor = WINDOW - 1 + ((t_idx - WINDOW + 1) // REFIT) * REFIT
say(f"chain: flat sigma {VRP_SIGMA:g}, S {S0:g}, r {R0:g}, q {Q0:g}, K {VRP_STRIKES[0]:g}..{VRP_STRIKES[-1]:g} "
    f"step {VRP_STRIKES[1] - VRP_STRIKES[0]:g}; asof {END}; provider {vr.provider_id} "
    f"(W {WINDOW}, k {REFIT}; origin index {t_idx}, anchor {anchor})")
say(f"{'expiry':>10} {'tau d':>6} {'n':>4} {'mfiv':>13} {'TV_P':>14} {'TV_P/tau':>13} {'vrp':>13} "
    f"{'vol pts':>9} status")
for e in range(vr.expiry.size):
    say(f"vrp {str(vr.expiry[e])} {vr.tau[e] * DAYS_PER_YEAR:>6.0f} {int(vr.n_sessions[e]):>4} "
        f"{vr.mfiv[e]:>13.10f} {vr.forecast_total[e]:>14.10e} {vr.forecast_annualized[e]:>13.10f} "
        f"{vr.vrp[e]:>13.10f} {vr.vrp_vol_points[e]:>9.6f} {vr.status[e]}")
say(f"vrp labels: mfiv {vr.measures['mfiv']}; forecast {vr.measures['forecast_total']}; vrp {vr.measures['vrp']}")
say(f"vrp = mfiv - TV/tau (same tau on both legs, HP-21); vol points = {VOL_POINTS:g} (sqrt(mfiv) - "
    "sqrt(TV/tau)); the strip carries an O(dK^2) discretisation bias over sigma^2 (VS-14, HP-20)")

# %%
OUT.mkdir(parents=True, exist_ok=True)
path = OUT / "volforecast_lab.txt"
path.write_text("\n".join(LINES) + "\n", encoding="utf-8")
print(f"\nwrote {path.name} ({path.stat().st_size:,} bytes) to {OUT}")
