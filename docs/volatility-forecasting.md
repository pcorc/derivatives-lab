# Volatility forecasting (Track V): GARCH-family forecasts, the forecast → price bridge and figures V1–V4

> **Status:** v1.0 (2026-11-30), a GREEKS Phase 4 living doc written at the Phase 8 close-out from the builders'
> reports and the module docstrings. Keep it current with the code: a change to the modules below updates this page
> and `CHANGELOG.md`.
> **Code:** `dlab.volforecast` (P6: `garch`, `ewma`, `bridge`, `evaluation`, `providers`, `vrp`), `dlab.viz.volforecast`
> (P8: V1–V4 and the Track V dashboard), notebooks `volforecast_lab.py` (P6) and `volforecast_figures.py` (P8) →
> `docs/figures/volforecast/`; the P-scenario VaR that consumes GARCH simulations is `dlab.exposure.p_scenarios`
> (P8).
> **Companions:** `docs/conventions.md` §7, §11, §13 · `docs/p-vs-q-measures.md` · `docs/stochastic-volatility-models.md`
> · `docs/TRACEABILITY.md` TR-P6-13 … TR-P6-20, TR-P8-39 … TR-P8-41 · `specs/ERRATA.md` GV-07, GV-15, GV-23.

---

## 1. Executive summary

- Track V forecasts variance under the real-world measure P with ARCH(1), GARCH(1,1), GJR-GARCH(1,1,1), EWMA or a
  constant, and turns a forecast into an option value through one rule: the Black-Scholes vol that matches the
  forecast **total variance** to expiry, σ_BS = √(TV/T_cal). Every forecast is labelled `"P-forecast:<model_id>"`; a
  price built from it mixes that label with `"Q"`.
- Phase 8 adds the four Track V figures and a dashboard: **V1** filtered or simulated σ paths, **V2** the forecast
  term structure (mean reversion vs the flat EWMA and constant forecasts), **V3** the news-impact curve (GJR asymmetry),
  **V4** the value of an option priced off each forecast, set against the common wrong route that annualizes with a
  fixed number of sessions.
- With the default GARCH(1,1) (ω 1e-6, α 0.08, β 0.90) the persistence is 0.98 and the half-life of a variance shock
  is 34.31 sessions; EWMA is integrated (no mean reversion, flat forecast).

## 2. Plain English

A GARCH model says tomorrow's variance is a weighted mix of a long-run level, today's squared return and today's
variance. Big moves raise tomorrow's variance; quiet days let it decay back to the long-run level. The speed of that
decay is the **persistence** P; the **half-life** is how many sessions it takes for half of a shock to fade. GJR adds
an extra kick for negative returns (the leverage effect), so the **news-impact curve** is lopsided. EWMA is the
RiskMetrics special case with no long-run level: it never mean-reverts, so its forecast is flat.

To value an option off a forecast you need the variance **to expiry**, not one day's. Summing the session forecasts
gives the total variance TV; the vol that a Black-Scholes pricer should use is the one whose σ²·T_cal equals TV, with
T_cal the calendar year fraction (ACT/365F) of the option. Annualizing a daily forecast by multiplying by a fixed
session count and then pricing with the option's calendar T mixes two clocks; V4 shows how far that moves the value
(ERRATA GV-15, GV-23).

Forecasts are P quantities (what we expect to happen); the option price under a forecast vol is a Q-style price at
that vol. The library never sums the two: the variance risk premium is reported as an implied (Q) minus a forecast
(P) quantity with both labels.

## 3. Equations

Session returns ε_t = σ_t z_t, z standard normal (the figures use normal innovations):

- ARCH(1): σ²_{t+1} = ω + α ε²_t. GARCH(1,1): σ²_{t+1} = ω + α ε²_t + β σ²_t. GJR(1,1,1): σ²_{t+1} = ω + (α + γ·1{ε_t < 0})
  ε²_t + β σ²_t.
- Persistence P = α + β + κ⁻γ with κ⁻ = E[z²·1{z < 0}] = ½ for normal z (GV-07); unconditional variance σ̄² = ω/(1 − P);
  half-life ln ½ / ln P sessions (NaN unless 0 < P < 1).
- Forecast: E_t σ²_{t+h} = σ̄² + P^{h−1}(σ²_{t+1} − σ̄²). EWMA (λ = 0.94): σ²_{t+1} = λσ²_t + (1 − λ)ε²_t, flat forecast.
- Total variance over (t, t + n]: TV = Σ_{h=1}^{n} E_t σ²_{t+h}; bridge σ_BS = √(TV / T_cal), T_cal in ACT/365F years.
  The wrong route (V4 comparison): σ_A = √(A·σ²_{t+1}) with A sessions per year.
- News impact: NIC(ε) = ω + (α + γ·1{ε < 0})ε² + βσ̄² (variance next session as a function of today's shock, with today's
  variance at its long-run level).

## 4. Walkthrough

```python
from dlab.viz import volforecast as vf

paths = vf.vf_paths_data(n=1000, seed=0)                    # V1: simulated GJR returns filtered by each model
term = vf.vf_term_structure_data(sigma2_next=2e-4, horizon=252)   # V2: forecasts and half-lives
nic = vf.vf_nic_data()                                      # V3: news-impact curves
value = vf.vf_forecast_value_data(sigma2_next=2e-4, S=100.0, K=100.0, r=0.04, q=0.01, sessions=22)   # V4
dash = vf.vf_dashboard_data()                              # all four, labels kept per panel
```

The models are a mapping model_id → parameters (`VF_MODELS` holds the defaults for `arch1-normal`, `garch11-normal`,
`gjr11-normal`, `ewma` and `constant`); `returns=` uses the library's fitted forecasts instead of given parameters.
`notebooks/volforecast_figures.py` writes `vf_paths.png`, `vf_term_structure.png`, `vf_nic.png`,
`vf_forecast_value.png` and `vf_dashboard.png` next to the Phase 6 files (it writes only `vf_*` names);
`DLAB_VOLFORECAST_FIGURES_QUICK=1` is the reduced run.

For risk, a GARCH simulation becomes a P-scenario sample with `exposure.p_scenarios.shocks_from_garch` (lag-1 models;
point-in-time only when conditioned on a fit at the as-of date) and is revalued with `var_report` (see
`docs/conventions.md` §13, "P-scenario VaR").

## 5. Limits and open points

- The figures cover the lag-1 normal models plus EWMA and constant, with given (not fitted) parameters. V5 (the VRP by
  maturity on real data) is data-gated; V6, EGARCH, APARCH and DCC are deferred.
- V1 filtered paths are in-sample (the EWMA / GARCH backcast looks ahead) and are recorded `point_in_time=False`.
- V4 Greeks are sticky-σ at σ_BS (the bridge's own caveat).
- The quick notebook run takes several seconds (interpreter and matplotlib start-up), above the 5 s non-slow
  guideline; this is an open owner question in `CHANGELOG.md` v0.9.0.

Sources: SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §3.9, §4.4 (V1–V4), §6 A13, §8 Phases 2 and 4; catalog GV.C17–GV.C18
(Phase 6 rows); Phase 8 contract §0.3 DG4, §9 (`docs/contracts/phase8_contract.md`).
