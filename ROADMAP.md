# ROADMAP — the grand derivatives repository

Phased plan. Each phase produces something usable on its own; later phases layer on top rather than rewrite.

> **Execution order (2026-11-23).** Spec-driven work is sequenced by `IMPLEMENTATION_PLAN.md` (plan phases P0–P8,
> desk tooling first). This file remains the long-range map. Mapping: ROADMAP Phase 2 (vol & calibration) → P5–P7 ·
> Phase 3 (exposure engine) → P3–P4 (SQL/Flask persistence deferred) · Phase 3.5 (stat-arb) → P8 (Johansen and the
> stat-arb backtest harness deferred) · Phase 4 (event & expiry: LSM, PSOR, 0DTE) → deferred · Phase 5 (research) →
> P6 and P8.

## Phase 0 — Knowledge base (✅ this commit)
- Master study document for the 7 core option pricing models, with code-level reviews of all reference implementations and a bug catalog.
- Repo scaffolding, resource ledger, proposed library design.

## Phase 1 — Core pricing library (`src/dlab/`) — ✅ 2026-07-14
- Generalized Black-Scholes(-Merton) with analytic Greeks (vectorized).
- CRR binomial with American exercise + tree-read Greeks; Leisen-Reimer variant.
- Monte Carlo engine: exact GBM, antithetic + control variates, Asians, seeded/reproducible.
- FDM θ-scheme solver (explicit/implicit/Crank-Nicolson) in log-space, American projection.
- BAW + Bjerksund-Stensland (shipped as the 1993 flat-boundary variant, numerically validated vs 1000-step CRR; 2002 two-step queued pending primary-source check).
- Merton jump-diffusion: closed-form series + path simulator.
- Heston: characteristic-function pricer + full-truncation Euler MC (QE later).
- Implied vol solver.
- Test suite: put-call parity, cross-model convergence, MC-vs-closed-form, golden values. *(36 tests, ~3s; 43 after `measures.py` on 2026-07-18; 53 after plan Phase 0; 1116 after plan Phase 1, v0.2.0; 4501 after plan Phase 2, v0.3.0; 6160 after plan Phase 3, v0.4.0; 7368 after plan Phase 4, v0.5.0; 10318 after plan Phase 5, v0.6.0; 15473 after plan Phase 6, v0.7.0; 18624 after plan Phase 7, v0.8.0.)*
- **Pulled forward from Phase 3.5 by sign-off request:** the hedge-ratio ladder (`dlab.statarb.hedge_ratios`) — OLS + Engle-Granger, rolling OLS, Kalman (filtered-only; *correction 2026-11-23: the original initialization used full-sample data (look-ahead); fixed in plan Phase 1 — burn-in initialization from the first `n_init` bars and a one-step-predicted `beta_pred` for signals*), quantile (pinball LP), TLS, 2SLS, half-life, `hedge_ratio_report`.
- **New standalone docs:** `docs/core-concepts.md` (P vs Q et al. extracted from under model docs), `docs/model-selection-guide.md` (per-model assumptions/ELI5/competitor guide).

## Phase 2 — Volatility & calibration — model-free variance ✅ 2026-11-24 (plan P5, v0.6.0); P-measure forecasting ✅ 2026-11-26 (plan P6, v0.7.0); Q calibration ✅ 2026-11-30 (plan P7, v0.8.0)
- Model-free implied variance and variance swaps. ✅ 2026-11-24 (plan P5, v0.6.0): `dlab.measures` MFIV (CBOE
  strip with separate truncation and discretization diagnostics, chain term structure with a parity flag,
  log-contract quadrature, Algorithm E on synthetic chains) and `dlab.varswaps` (contract units in vol and var
  points, notional, realized variance, fair strike on the realized basis, seasoned MTM, hedging simulations, jump
  bias). Reference: `docs/variance-swaps-reference.md` (plain-English layer, math, where it lives in `dlab`,
  failure modes; catalog VS.C17); figures in `docs/figures/variance_swaps/`. The vol-swap convexity adjustment
  (exact CIR-Laplace strike, Brockhaus-Long, the discrete-monitoring floor), capped-variance pricing and VS Figure 5
  (the Jensen gap under Heston) ✅ 2026-11-30 (plan P7, v0.8.0, `dlab.varswaps.convexity`); capped-swap mid-life MTM
  wiring and swap vega in `exposure` are P8. The CBOE VIX worked example and real-chain term structures wait for data
  (runbook `docs/runbooks/phase5_data_gated.md`).
- P-measure volatility forecasting. ✅ 2026-11-26 (plan P6, v0.7.0): `dlab.volforecast`, with ARCH / GARCH / GJR / EWMA
  on an own QMLE (statsmodels and `arch` are test oracles only), the rolling-origin evaluator (QLIKE, Mincer-Zarnowitz,
  Diebold-Mariano), the forecast → price bridge on matched total variance, `PForecastProvider`s and the VRP monitor
  (model-free implied variance − E^P[realized variance]). The supporting packages: `dlab.econometrics` (OLS / HAC,
  ADF / KPSS / Ljung-Box / ARCH-LM, Engle-Granger with MacKinnon tables, covariance, GARCH BIC spec search) and
  `dlab.distributions` (standardized innovation laws and a terminal-law pricer with smiles; figures D1–D4 in
  `docs/figures/distributions/`). Greek surfaces with a τ_min clamp and shadow Greeks with a trailing spot-vol β ship
  in `dlab.greeks`. The GARCH BIC heatmap and VRP history on real data wait for data (runbook
  `docs/runbooks/phase6_data_gated.md`); EGARCH / APARCH / DCC are deferred.
- Smile/surface construction from chains; IV-space calibration objectives with vega weighting. ✅ 2026-11-30
  (plan P7, v0.8.0): `dlab.vol.surface` builds an implied-vol surface from an `OptionChainSnapshot` (parity forward,
  OTM forward-space inversion, PCHIP total-variance interpolation with no extrapolation by default, a Durrleman /
  calendar arbitrage report that flags rather than repairs, the skew-implied spot-vol β, an OTM price callable).
  `dlab.calibration.least_squares` is the bounded IV-space harness (`scipy.optimize.least_squares` TRF, vega
  weights with sandwich SEs, LHS multistart, condition-number identifiability, warm starts, point-in-time checks).
- Merton and Heston calibration harnesses; parameter identifiability diagnostics. ✅ 2026-11-30 (plan P7, v0.8.0):
  `fit_heston` (joint by default; per-slice fits free ξ, ρ, v0 with κ*, θ* fixed, ERRATA HP-30), `fit_merton`, SABR
  (`dlab.vol.sabr`: Hagan 2002 lognormal, α-fixed delta default, rho / nu risks; `fit_smile`), the Heston engine
  extensions (`HestonParams` with the Eq. 27 P ↔ Q conversion, `price_grid` with CF caching, the four-way vega report,
  the Forde-Jacquier long-maturity limit, paths with ∫v and variance-reduced MC), the recalibration P&L split
  (`dlab.attribution.recalibration`), the working `CalibratedSurfaceAdapter`, and Δ / Γ Monte Carlo control variates
  with an SE ladder. Bug #15 (calibration in IV space) is a real test. Figures in `docs/figures/calibration/`; real
  SPX / SPY surfaces wait for data (runbook `docs/runbooks/phase7_data_gated.md`).
- Bates (Heston + jumps) capstone; Kou double-exponential jumps. (deferred)

## Phase 3 — Exposure engine (the fund-workflow layer) — core ✅ 2026-11-24 (plan P3, v0.4.0; P4, v0.5.0)
- Unified `Position → GreekVector` abstraction across shares and options. ✅ as the columnar `dlab.exposure.Book`
  over Option and Equity rows, priced by any engine; defined-outcome structures enter as four Option rows
  sharing `structure_id` (plan P4).
- Dollar delta/gamma/vega/theta aggregation; spot×vol scenario matrices (batch revaluation). ✅ plus Greek P&L
  attribution (`dlab.attribution`).
- Defined-outcome (buffer/cap) structures engine. ✅ 2026-11-24 (plan P4, v0.5.0): `dlab.structures` solves the
  cap plug, marks NAV with the cash sleeve, compares engines (Heston T1 cap corrected to 13.8086%), and runs
  sensitivities and the spot×vol grid on the structure Book; Ticket-B reconciliation and custodian marks wait
  for data (runbook `docs/runbooks/ticket_b_reconciliation.md`). The quote ladder ✅ 2026-11-26 (plan P6, v0.7.0):
  `QuoteLadder` / `LadderPricer` price the structure from quoted calls (PCHIP with exact convexity and slope
  refusal, deep leg by parity).
- Box-spread implied rates. ✅ 2026-11-30 (plan P7, v0.8.0): `dlab.rates.box_spreads` gives two-sided continuous
  ACT/365F box rates between the premium and payoff settlement instants, QC flags (B ≥ D flagged, not rejected), the
  firm → dealer-run tier waterfall, box curves and the deviation from a theoretical curve, on synthetic quotes; box
  feeds and curve loaders wait for data.
- Persistence schema (raw Greeks per position/model/timestamp) + Flask API endpoints over the SQL store. (deferred;
  P7 results carry `to_record()` and the runbook drafts the `calib_params` / `box_rates` schema)

## Phase 3.5 — Statistical arbitrage estimators (`src/dlab/statarb/`)
*(Placement per `docs/statistical-arbitrage.md` §6: after the exposure engine's skeleton, before event/expiry analytics — the estimators consume the same Position/exposure abstractions.)*
- PCA eigenportfolio factors (correlation-matrix PCA, factor-count selection incl. Marchenko-Pastur option).
- Cointegration workflow (Engle-Granger with residual-based critical values; Johansen for multi-leg) reusing the shared ADF/KPSS diagnostics module. The shared module exists since plan P6 (`dlab.econometrics.timeseries_tests`, MacKinnon tables embedded; statarb's Engle-Granger already delegates to it); the multi-leg workflow and Johansen remain (P8 / deferred).
- ~~Hedge-ratio ladder~~ ✅ shipped early (Phase 1, `dlab.statarb.hedge_ratios`). Remaining here: multi-leg extensions + dashboard wiring.
- OU residual model: s-scores, mean-reversion κ, half-life; entry/exit thresholds.
- Spread-leg exposures flowing into the same Phase-3 aggregation tables as option Greeks.

## Phase 4 — Event & expiry analytics
- 0DTE stress module: Greek surfaces vs. hours-to-expiry; intraday event-jump overlay.
- Triple-witching backtest harness; pinning diagnostics around high-OI strikes.
- LSM American Monte Carlo; PSOR for implicit FDM.

## Phase 5 — Research layer
- `docs/papers/`: ✅ consolidated 2026-07-13 — seven foundational papers reviewed, one file each, registry + cross-paper concept index in `docs/papers/INDEX.md`. Continuing queue: Merton (1974), Cox-Ross-Rubinstein (1979), rough Bergomi / rough Heston, Avellaneda-Lee (2010).
- Paper implementations. ✅ 2026-11-26 (plan P6, v0.7.0): Gatheral-Jaisson-Rosenbaum (2014) "Volatility is rough"
  on synthetic data (`dlab.roughvol`). It covers fBM and RFSV simulation, the scaling fit for Ĥ, the Appendix C
  smoothing bias, the RFSV kernel forecaster with the E12 correction, AR / HAR benchmarks, P ratios and the backtest,
  and the long-memory diagnostics. The figure suite is in `docs/figures/roughvol/`, and the real-RV replication waits
  for data (runbook `docs/runbooks/phase6_data_gated.md`).
- Paper implementations. ✅ 2026-11-24 (plan P5, v0.6.0): Merton (1973) — generalized Black-Scholes on a discount
  curve and total variance, the perpetual put and constant-dividend call, down-and-out calls, the callable warrant,
  the Theorem-2 exercise router, exercise-boundary diagnostics and the rational-bounds battery
  (`dlab.diagnostics`); Black-Scholes (1973) corporate liabilities — equity, debt, discount and credit spread,
  dilution-adjusted warrants (`dlab.structural`), Figure 1 and the discrete-hedge study. Figures in
  `docs/figures/merton1973/` and `docs/figures/bs1973/`. The (E, σ_E) → (V, σ_V) inversion is Merton (1974) and
  waits for that paper.
- ML-driven extensions (regime detection feeding model selection) — exploratory.
