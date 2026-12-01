# derivatives-lab

A living knowledge base + Python library (`dlab`) for derivatives quant work — pricing models, Greeks, calibration, statistical arbitrage, and fund exposure analytics across equity and option asset classes.

**Motto (borrowed from the source infographic): models are tools, not truth.** Right model, right situation, better decisions.

## Repository structure

> **Spec integration complete (2026-11-30, v0.9.0).** All nine phases of `IMPLEMENTATION_PLAN.md` (approved
> 2026-11-22; phase tracker at the top) are delivered; the post-plan backlog is the plan's Deferred list and the
> data-gated runbooks. Coding agents start with `AGENTS.md`.
>
> **Milestones M02 and M03, visualization (v0.11.0).** Work after the plan is organised in milestones
> (`docs/milestones/`). M02 adds the dynamic dashboard `notebooks/dlab_dashboard.ipynb`, the statistics layer
> `dlab.analytics` and the build story `tools/quant_story/`; M03 completes the charts (89 panels, every package
> shown), a book builder, a static export and a plain-language library map (`tools/library_map/`). Start with
> `docs/visualization.md`.
>
> **Milestone M04, American and stochastic-volatility engines (v0.12.0).** Bjerksund-Stensland 2002, PSOR,
> Longstaff-Schwartz, the Heston QE scheme and the Bates model, with two comparison charts (91 panels).

```
derivatives-lab/
├── README.md                        ← you are here
├── IMPLEMENTATION_PLAN.md           ← approved plan for integrating specs/ — phase tracker, decisions D1–D8
├── AGENTS.md                        ← working rules for coding agents (read first)
├── CHANGELOG.md                     ← repo-level history, incl. the 2026-07-13 consolidation map
├── ROADMAP.md                       ← phased plan for the grand derivatives repo
├── DESIGN.md                        ← library architecture — APPROVED 2026-07-14; Amendment 1 2026-11-23
├── specs/                           ← research specifications (immutable, decision D8) +
│                                       ERRATA.md (verified corrections) + COMPONENT_CATALOG.md
├── docs/
│   ├── conventions.md                   ← units, signs, measure labels, input/numerical policy,
│   │                                       exposure & attribution (§8), defined-outcome structures (§9),
│   │                                       variance swaps / MFIV / path engine / Merton-73 / BS-73 (§10),
│   │                                       P-measure volatility: econometrics, laws, forecasts, rough
│   │                                       vol, surfaces, quote ladder (§11); Q calibration and rates:
│   │                                       surface, harness, Heston / Merton / SABR, box rates (§12);
│   │                                       reference replications and research labs: Bachelier spaces,
│   │                                       meanvar solver, VaR, statarb units, regimes (§13)
│   ├── TRACEABILITY.md                  ← source → equation → function → test → output matrix
│   ├── contracts/                       ← archived per-phase build contracts (Phases 2–8)
│   ├── runbooks/                        ← human procedures for data-gated work
│   │                                       (ticket_b_reconciliation.md: Ticket-B plug + custodian marks;
│   │                                       phase5_data_gated.md: CBOE VIX worked example, Algorithm E on
│   │                                       a fund chain, the bounds battery on live snapshots;
│   │                                       phase6_data_gated.md: RFSV on real RV, GARCH BIC heatmap,
│   │                                       VRP history, the [stats] oracle environment;
│   │                                       phase7_data_gated.md: real SPX / SPY surfaces and calibration,
│   │                                       box feeds, curve loaders, persistence schema draft;
│   │                                       phase8_data_gated.md: 1894–1898 Rente data, real-data
│   │                                       universes, AL cross-section, VaR backtests, PDFs needed)
│   ├── figures/greek_pnl/               ← F3/F4/F5 and Taylor-error heat map (from the notebook)
│   ├── figures/defined_outcome/         ← F1–F7 defined-outcome figures (from the notebook)
│   ├── figures/variance_swaps/          ← VS F1–F5: payoff convexity, strip weights, gamma P&L,
│   │                                       replication error, Jensen gap under Heston (from the notebook)
│   ├── figures/merton1973/              ← Merton-73 F1–F4: warrant bounds, constant-dividend perpetual,
│   │                                       American put boundary, down-and-out call
│   ├── figures/bs1973/                  ← BS-73 Figure 1, hedging illustration table, discrete-hedge
│   │                                       convergence study
│   ├── figures/distributions/           ← Track D D1–D4: law densities (linear and log), law − BS
│   │                                       price differences, smiles, Greek profiles; P8 dg_*: the
│   │                                       relationship graph, D5 (CRR → BS), Track D dashboard
│   ├── figures/volforecast/             ← volforecast_lab.txt: GARCH / EWMA fits, rolling-origin
│   │                                       evaluation (QLIKE, MZ, DM), bridge and VRP tables; P8 vf_*:
│   │                                       V1–V4 (paths, term structure, news impact, forecast value),
│   │                                       Track V dashboard
│   ├── figures/roughvol/                ← synthetic RFSV suite: scaling, increments, autocovariance,
│   │                                       proxy bias, V(t), ACF, f(θ), m(Δ), kernel weights + P tables
│   ├── figures/calibration/             ← Phase 7 F1–F6: SABR fit + density, SABR deltas, Merton fit,
│   │                                       Heston identifiability, bug-#15 SEs, synthetic box curve
│   ├── figures/bachelier1900/           ← Bachelier (1900) Figs 1–11 (calculated), density fan, h(m),
│   │                                       first passage, touch rule vs MC, vs Black-76, hedging
│   ├── figures/markowitz1952/           ← Markowitz (1952) Figs 1–3, 6, 7: cloud, geometry, frontier
│   ├── figures/heston1993/              ← Heston (1993) Figs 1–4: densities and Heston − BS prices
│   ├── figures/mc_lab/                  ← MASTER Phase 4 charts: control-variate SE ladder, Merton
│   │                                       IV-smile generation
│   ├── figures/statarb/                 ← scree with MP edge, MP histogram, s-score bands, OU recovery,
│   │                                       Kalman-vs-OLS β tracking
│   ├── figures/identification/          ← Track A: Greek recovery, deciles, worlds, power, shadow gamma
│   ├── figures/greeks/                  ← G1 atlas, G2 Helvia trio, G3 flip maps, G4 timelines, shadow
│   ├── figures/risk/                    ← VaR fans (GARCH / RFSV / Heston shocks), VRP-history template
│   ├── variance-swaps-reference.md      ← variance swaps: plain-English layer, math, where it lives in
│   │                                       dlab, failure modes (catalog VS.C17)
│   ├── higher-order-greeks.md           ← GREEKS living docs (Phase 8): regimes, shadow Greeks, G1–G4;
│   ├── distributions-lab.md                 relationship graph, A10, D5; GARCH / EWMA, V1–V4;
│   ├── volatility-forecasting.md            the Track A identification lab (executive summary →
│   ├── greek-pnl-identification.md          plain English → equations → walkthrough)
│   ├── core-concepts.md                 ← STANDALONE cross-cutting foundations: P vs Q, risk-neutral
│   │                                       valuation, martingales, Greeks conventions, model-free
│   │                                       invariants, variance risk premium, model-risk meta-rules
│   ├── model-selection-guide.md         ← per-model: assumptions → significance → contextual math →
│   │                                       ELI5 → broader application → when-to-use vs competitors →
│   │                                       shortcomings that spawned successors
│   ├── option-pricing-models.md         ← Pillar 1 master doc: the 7 pricing models, deep,
│   │                                       incl. code-level reference studies + 15-entry bug catalog
│   ├── stochastic-volatility-models.md  ← Pillar 1: the SV family, ARCH/GARCH bridge (§4), timeline
│   ├── statistical-arbitrage.md         ← Pillar 2: eigenportfolios, hedge-ratio estimation ladder
│   └── papers/                          ← one paper per file, standard template
│       ├── INDEX.md                         ← registry, template, successor map, cross-paper concept index
│       ├── 1900-bachelier-theory-of-speculation.md
│       ├── 1952-markowitz-portfolio-selection.md
│       ├── 1973-black-scholes-pricing-of-options.md
│       ├── 1973-merton-rational-option-pricing.md
│       ├── 1993-heston-closed-form-stochastic-volatility.md
│       ├── 2002-hagan-sabr-managing-smile-risk.md
│       └── 2014-gjr-volatility-is-rough.md
├── references/
│   └── resources.md                 ← ledger of studied external resources + licenses
├── notebooks/
│   ├── greek_pnl_attribution.py     ← Phase 3 demo (# %% script): infographic 58, A11, §9.6 table,
│   │                                   four-leg attribution; writes docs/figures/greek_pnl/
│   ├── defined_outcome.py           ← Phase 4 demo (# %% script): T1 engine table (Heston 13.8086%),
│   │                                   T2, T3, F1/F2 anchors, blotters; writes docs/figures/defined_outcome/
│   ├── variance_swaps.py            ← Phase 5 demo: hand-checkable worked example, VS F1–F4 (+ F5, P7);
│   │                                   writes docs/figures/variance_swaps/
│   ├── merton1973.py                ← Phase 5 demo: Merton (1973) F1–F4; writes docs/figures/merton1973/
│   ├── bs1973.py                    ← Phase 5 demo: BS-73 Figure 1, hedging illustration, hedge-error
│   │                                   convergence; writes docs/figures/bs1973/
│   ├── distributions_lab.py         ← Phase 6 demo: Track D figures D1–D4; writes docs/figures/distributions/
│   ├── volforecast_lab.py           ← Phase 6 demo: GARCH / EWMA, evaluator, bridge, VRP on synthetic
│   │                                   data; writes docs/figures/volforecast/volforecast_lab.txt
│   ├── rough_volatility.py          ← Phase 6 demo: synthetic RFSV figure suite and P tables
│   │                                   (optional $DLAB_RV_CSV branch); writes docs/figures/roughvol/
│   ├── q_calibration.py             ← Phase 7 demo: synthetic surface, SABR / Merton / Heston fits,
│   │                                   identifiability, bug #15, box curve; writes docs/figures/calibration/
│   ├── bachelier1900.py             ← Phase 8: Bachelier (1900) replication tables + 12 figures
│   ├── markowitz1952.py             ← Phase 8: Markowitz (1952) figures
│   ├── heston1993.py                ← Phase 8: Heston (1993) Table 1, cumulants, Figs 1–4
│   ├── master_charts.py             ← Phase 8: SE-ladder and Merton IV-smile charts (docs/figures/mc_lab/)
│   ├── statarb_lab.py               ← Phase 8: factors, MP edge, s-scores, β tracking
│   ├── identification_lab.py        ← Phase 8: Track A identification lab
│   ├── greeks_labs.py               ← Phase 8: G1–G4 and shadow Greek figures
│   ├── relationship_graph.py        ← Phase 8: graph, A10 verdicts, D5, Track D dashboard
│   ├── volforecast_figures.py       ← Phase 8: V1–V4 and the Track V dashboard
│   ├── risk_lab.py                  ← Phase 8: P-scenario VaR fans and the VRP-history template
│   │                                   (each P8 notebook honours $DLAB_FIGURE_DIR and has a quick mode)
│   ├── dlab_tour.ipynb              ← executed guided tour of every phase, with sanity asserts
│   └── dlab_dashboard.ipynb         ← M02: dynamic dashboard (ipywidgets, [notebook] extra); outputs
│                                       not committed; see docs/visualization.md
├── data/fixtures/                   ← verbatim spec fixtures (greek_pnl_infographic.json,
│                                       defined_outcome_tickets.json: Tickets A and B, tagged)
├── tools/trace_check.py             ← verifies TRACEABILITY.md against code, tests and ERRATA
├── tools/hygiene_scan.py            ← M02: no local paths, e-mail addresses or chat links in tracked files
├── tools/quant_story/               ← M02: the build story (extractor + page); snapshots in docs/milestones/
├── docs/milestones/                 ← one folder per milestone: card, brief, plan, build-story snapshot
├── pyproject.toml                   ← dlab 0.12.0 · Python ≥ 3.11 · numpy + scipy core; optional extras
│                                       [plot] [data] [stats] [opt] [dev] [test]; [stats] = statsmodels +
│                                       arch as test oracles only (marker stats_oracle), never imported
│                                       by the library
└── src/
    └── dlab/                        ← THE LIBRARY (plan Phases 1–8; 7 model families + Bachelier)
        ├── _util/                       compat (trapezoid, lazy optional imports), arrays (R1 return
        │                                shapes, as_real_array bool refusal), rng (R3 default seed),
        │                                validate (input policy)
        ├── core/                        instruments (Option, Equity, Instrument protocol), market,
        │                                snapshot (MarketSnapshot), GreekVector/PricingResult, daycount
        │                                (ACT/365F, sessions, UTC instants), curves (DiscountCurve,
        │                                VarianceSpec, DividendSchedule)
        ├── models/                      black_scholes (+ price_generalized: DF, total variance),
        │                                binomial (CRR+LR), monte_carlo, finite_difference,
        │                                approximations (BAW+BjS-1993), merton, heston (+ P7:
        │                                HestonParams, price_grid with CF cache, four-way vega report,
        │                                Forde-Jacquier limit, paths with ∫v, variance-reduced MC; P8:
        │                                HESTON93_TABLE1, log_return_cumulants, log_return_density);
        │                                paths.py (GBM/ABM/Merton paths, explicit drift μ, Brownian-
        │                                bridge barriers, knock-out MC; P7: Δ / Γ hedge control
        │                                variates and the SE ladder), bachelier.py (P8: forward-space and
        │                                discounted spot-space normal pricers, raw Greeks, normal scenario
        │                                grid), perpetuals.py (Merton-73
        │                                Eqs. 46/52/62), barriers.py (Eqs. 55/57), exercise.py
        │                                (Theorem-2 router, free-boundary conditions, escrowed-
        │                                dividend lattice)
        ├── greeks/                      bsm (closed-form BSM Greeks to 3rd order), numerical
        │                                (model-agnostic FD Greeks), units (display layer), surfaces.py
        │                                (Greek surfaces over spot / τ / σ axes with a τ_min clamp, for
        │                                options, Books and structures; P8 option / book shadow
        │                                surfaces), shadow.py (shadow Greeks along a spot-vol β;
        │                                trailing_spot_vol_beta),
        │                                regimes.py (P8 [HEUR] gamma/vega flip ratio, regime map,
        │                                timeline)
        ├── data/                        schemas (chain snapshot, series, BookRow, TradeRow), synthetic
        │                                (bs_chain, gbm_paths), io (lazy pandas)
        ├── exposure/                    book (columnar Book), pricing (one adapter for every engine),
        │                                aggregation (net/gross by level), scenarios (spot×vol grid +
        │                                Taylor error), translate (Δ notional, Ω, β), quality (parity),
        │                                p_scenarios.py (P8: P-shock adapters for GARCH / RFSV / Heston
        │                                paths, VaR / ES, var_report)
        ├── attribution/                 taylor (Levels A/B/B+, avg), revaluation (full, step-wise,
        │                                Shapley), variance (γ–θ, hedged ledger), infographic, events
        │                                (trade/expiry/cash buckets), result, report (attribute),
        │                                recalibration.py (market vs calibration split of Heston P&L);
        │                                P8 Track A lab: panel.py (observation panel, pairs),
        │                                identification.py (R1–R6, multiple testing), synthetic.py
        │                                (BS, linear spot-vol, Heston and planted worlds)
        ├── structures/                  defined-outcome (buffer/cap) engine: definitions (terms,
        │                                clocks, D7 sleeve), marks, pricing (5 engines + deep-leg
        │                                guard), bridge (structure as a Book), fixtures, roll
        │                                (solve_plug), mark (NAV, payoff), sensitivity, scenarios,
        │                                ladder.py (QuoteLadder: PCHIP on quoted calls with exact
        │                                convexity / slope refusal; LadderPricer); marks gains the
        │                                working CalibratedSurfaceAdapter (P7)
        ├── varswaps/                    variance swaps: conventions (vol/var points), notional and
        │                                payoff, realized variance, fair strike (MFIV ×1e4 adapter,
        │                                basis reconciliation), MTM, hedging simulations (E[accumulator],
        │                                hedge-error study, log-contract replication), jump bias,
        │                                convexity.py (CIR Laplace law, exact vol-swap strike,
        │                                Brockhaus-Long, discrete floor, capped variance)
        ├── structural/                  Black-Scholes (1973) corporate liabilities: bs1973 (equity,
        │                                debt, discount, credit spread; coupons refused), warrants
        │                                (dilution fixed point)
        ├── econometrics/                OLS (classical / HC / HAC / cluster), diagnostics, Wald,
        │                                rolling OLS, long-run covariance, sample / EWMA covariance,
        │                                PSD repair; ADF, KPSS, Ljung-Box, ARCH-LM, Engle-Granger with
        │                                embedded MacKinnon tables, ACF / Yule-Walker, pre-fit ladder;
        │                                GARCH BIC spec search; P8 ols_multi (multi-response OLS)
        ├── distributions/               standardized innovation laws (Normal, Laplace, Student t,
        │                                truncated t, Poisson-normal mixture, Cauchy), terminal-law
        │                                option pricer (law_price), smiles, law comparison; P8
        │                                catalog.py (21 nodes), relationships.py (44 edges, exact
        │                                identities and limit distances), sampling.py (A10 verifier)
        ├── volforecast/                 ARCH / GARCH / GJR / EWMA (own QMLE, robust SEs, forecasts,
        │                                simulation), rolling-origin evaluator (QLIKE, MZ, DM),
        │                                forecast → price bridge on total variance, PForecastProviders,
        │                                VRP monitor (MFIV − E^P[RV])
        ├── roughvol/                    fBM / RFSV simulation, scaling fit and Ĥ, Appendix C bias,
        │                                RFSV kernel forecaster and provider, AR / HAR benchmarks,
        │                                P ratios and backtest, long-memory diagnostics (synthetic data)
        ├── viz/                         attribution plots (F3/F4/F5, heat map), defined-outcome
        │                                figures F1–F7 + T1–T3 tables, variance-swap, Merton-73,
        │                                BS-73, Track D (D1–D4), rough-volatility figures, VS F5 and
        │                                calibration.py (Phase 7 F1–F6); P8 bachelier.py, meanvar.py,
        │                                heston93.py, mc_lab.py, statarb.py, identification.py,
        │                                greeks.py, dgraph.py, volforecast.py, risk.py (prefixed
        │                                ba_ / mv_ / h93_ / mc_ / sa_ / id_ / gk_ / dg_ / vf_ / risk_);
        │                                lazy matplotlib, never imported by `import dlab`; M02: explore.py
        │                                (prefix xp_) and dashboard.py, the panel registry of the
        │                                dashboard notebook
        ├── analytics/                   M02: performance, risk and model-quality statistics (numpy +
        │                                scipy; outside the facade; docs/conventions.md §14)
        ├── vol/                         implied.py (Brent implied vol, no-arb guarded; P8
        │                                implied_normal_vol); surface.py
        │                                (implied-vol surface: parity forward, OTM inversion, PCHIP
        │                                total variance, Durrleman / calendar arbitrage report,
        │                                skew-implied β, OTM price callable); sabr.py (Hagan 2002
        │                                lognormal, α from σ_ATM, four delta conventions, vegas, risks,
        │                                density check, backbone)
        ├── calibration/                 least_squares (QuoteSet, bounded IV-space harness, LHS
        │                                multistart, classical / sandwich SEs, identifiability),
        │                                synthetic (model_chain), heston (joint default), merton, sabr
        ├── rates/box_spreads.py         two-sided box-spread rates: assembly, QC flags, tier
        │                                waterfall, curves, deviation from a theoretical curve
        ├── statarb/                     hedge_ratios.py (the hedge-ratio calculator; OLS, rolling OLS
        │                                and Engle-Granger delegate to econometrics), factors.py (P8:
        │                                correlation PCA, Marchenko-Pastur count, eigenportfolios,
        │                                factor residuals), cointegration.py (P8: OU fit, rolling
        │                                s-score, band signals, Engle-Granger gate)
        ├── meanvar/                     Markowitz (1952): types, estimators, portfolio, solvers (SLSQP
        │                                + polish + KKT gate, exact active set N ≤ 12), frontier, analytic,
        │                                geometry
        ├── bachelier/                   Bachelier (1900) lab: primes, first_passage, strategies,
        │                                estimation, carry, bridge, replication (reproduce_1900)
        ├── diagnostics/                 Merton-1973 rational bounds: the legacy ladder report and the
        │                                bounds battery (check_chain / check_snapshot / check_model /
        │                                check_portfolio → BoundsReport)
        ├── measures.py                  P vs Q: Breeden-Litzenberger, fear ratio, MFIV (strip with
        │                                truncation / discretization diagnostics, chain term structure),
        │                                log-contract quadrature, Algorithm E, VRP, Heston Eq. 27
        ├── api.py                       dlab.price(option, market, model=..., greeks=False); P8
        │                                model="bachelier" with sigma_n=
        └── tests/                       22084 tests on numpy 2.x with [stats] installed (22077 pass,
                                         7 skipped: data-gated, pandas-missing and cvxpy-missing checks);
                                         numpy 1.26 floor 21573 pass, 70 skipped: legacy battery, infra/, pricing/,
                                         greeks/, core/, data/, exposure/, attribution/, structures/,
                                         paths/, measures/, varswaps/, merton73/, exercise/,
                                         structural/, econometrics/, distributions/, volforecast/,
                                         roughvol/, stats_oracles/ (-m stats_oracle), viz/, vol/,
                                         calibration/, heston/, rates/, bachelier/, meanvar/,
                                         identification/, regimes/, dgraph/, risk/,
                                         statarb/, diagnostics/, catalog/ (bug catalog #1–#15),
                                         oracles/; independent oracles _p5_oracle.py, _p6_oracle/,
                                         _p7_oracle/, _p8_oracle/ — ~27 min serial
```

## Using the library

```python
import numpy as np, dlab

opt = dlab.Option(right="put", strike=110.0, expiry=1.0, style="american")
mkt = dlab.Market(spot=100.0, rate=0.05, div_yield=0.02, sigma=0.25)

res = dlab.price(opt, mkt, model="binomial", steps=801)          # fast path: no Greeks
res = dlab.price(opt, mkt, model="binomial", steps=801, greeks=True)   # opt-in Greeks
res.greeks.delta, res.greeks.theta        # raw calculus; theta = dV/dt (calendar decay)

# whole chains vectorize: array strikes price in one pass
chain = dlab.models.heston.price(100.0, np.arange(70, 131, 5), 0.5, 0.05,
                                 kappa=2.0, theta=0.04, xi=0.5, rho=-0.7, v0=0.04)

iv = dlab.implied_vol(chain.price, 100.0, np.arange(70, 131, 5), 0.5, 0.05)

# the hedge-ratio calculator (statistical-arbitrage.md §3 ladder)
report = dlab.statarb.hedge_ratio_report(y_prices, x_prices, window=60)
```

**Greeks contract:** raw calculus, **opt-in** via `greeks=True` (sign-off decision 4) — `PricingResult.greeks` is `None` otherwise so batch revaluation pays nothing for sensitivities it doesn't need. Monte Carlo results always carry `stderr`.

## Where to start

- **The two pillars.** Pillar 1 (derivatives pricing): `docs/option-pricing-models.md` then `docs/stochastic-volatility-models.md`. Pillar 2 (statistical arbitrage): `docs/statistical-arbitrage.md`. The pillars share one future exposure engine (Phase 3) — the mapping is drawn explicitly in `statistical-arbitrage.md` §6.
- **The paper library.** `docs/papers/INDEX.md` is the front door: registry of the seven reviewed foundational papers, the standard multi-layer template every review follows, the successor map (each model ↔ the Black-Scholes assumption it relaxes), a cross-paper concept index, and suggested reading orders.

## What's coming (see IMPLEMENTATION_PLAN.md for execution order; ROADMAP.md for the long-range map)

Execution now follows the spec-integration plan, desk tooling first: P1 foundation fixes (done) → P2 higher-order
Greeks & data substrate (done) → P3 exposure & P&L attribution (done) → P4 defined-outcome (buffer/cap) engine (done) → P5 variance swaps,
Merton-1973 closed forms, BS-1973 corporate (done) → P6 GARCH/rough-vol forecasting (done) → P7 calibration & box rates (done, v0.8.0) →
P8 reference replications & research labs (done, v0.9.0): **the plan is complete.** The original roadmap items below
map onto those phases (see ROADMAP.md); what remains is the post-plan backlog.


- Phase 2: smile/surface construction and IV-space calibration harnesses (Merton, Heston, SABR) shipped in plan P7 (`dlab.vol.surface`, `dlab.calibration`, v0.8.0); the Bates capstone remains deferred.
- Phase 3: exposure engine — dollar delta/gamma/vega/theta (plus vanna/volga per the SABR review) aggregation across equity + option books, scenario grids, SQL/Flask integration.
- Phase 3.5: PCA eigenportfolios, the Marchenko-Pastur factor count and OU s-scores shipped in plan P8 (`dlab.statarb.factors`, `dlab.statarb.cointegration`, v0.9.0); Johansen and the stat-arb backtest harness remain deferred. The hedge-ratio ladder shipped early in Phase 1 (`dlab.statarb.hedge_ratios`).
- 0DTE / triple-witching backtesting harness. The P-side GARCH module shipped in plan P6 (`dlab.volforecast`, v0.7.0); the existing VolatilityPredictionProject repo can be wrapped as a `PForecastProvider` if supplied.

## Working conventions

1. **Living documents.** Every study session appends to the relevant changelog; sections are edited in place, never forked. One paper = one file under `docs/papers/`, registered in `INDEX.md`.
2. **Theory first, design before build.** No repository Python is generated without explicit sign-off on `DESIGN.md`.
3. **Every numerical pricer gets cross-validated** against an independent implementation before it's trusted (BS closed form in the GBM/European limit; CF vs. MC for Heston; series vs. MC for Merton) — plus the model-free invariant tests from Merton (1973) Part I.
4. **Raw calculus Greeks in the library; display scaling at the edge.**
5. **Bugs found in external code are catalogued, not just fixed** — they're the best study material we have (15 and counting: master doc §12).
6. **Specs are requirements, not truth.** Research specs in `specs/` stay unchanged; verified corrections live in
   `specs/ERRATA.md` and are cited from code and `docs/TRACEABILITY.md`.
7. **Traceability is part of done.** Every implemented equation maps source → function → test → output in
   `docs/TRACEABILITY.md`, checked by `tools/trace_check.py` inside the test suite.
