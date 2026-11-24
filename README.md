# derivatives-lab

A living knowledge base + Python library (`dlab`) for derivatives quant work — pricing models, Greeks, calibration, statistical arbitrage, and fund exposure analytics across equity and option asset classes.

**Motto (borrowed from the source infographic): models are tools, not truth.** Right model, right situation, better decisions.

## Repository structure

> **Spec integration in progress.** Work now follows `IMPLEMENTATION_PLAN.md` (approved 2026-11-22; phase
> tracker at the top). Coding agents start with `AGENTS.md`.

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
│   │                                       exposure & attribution (§8), defined-outcome structures (§9)
│   ├── TRACEABILITY.md                  ← source → equation → function → test → output matrix
│   ├── contracts/                       ← archived per-phase build contracts (Phases 2–4)
│   ├── runbooks/                        ← human procedures for data-gated work
│   │                                       (ticket_b_reconciliation.md: Ticket-B plug + custodian marks)
│   ├── figures/greek_pnl/               ← F3/F4/F5 and Taylor-error heat map (from the notebook)
│   ├── figures/defined_outcome/         ← F1–F7 defined-outcome figures (from the notebook)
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
│   └── defined_outcome.py           ← Phase 4 demo (# %% script): T1 engine table (Heston 13.8086%),
│                                       T2, T3, F1/F2 anchors, blotters; writes docs/figures/defined_outcome/
├── data/fixtures/                   ← verbatim spec fixtures (greek_pnl_infographic.json,
│                                       defined_outcome_tickets.json: Tickets A and B, tagged)
├── tools/trace_check.py             ← verifies TRACEABILITY.md against code, tests and ERRATA
├── pyproject.toml                   ← dlab 0.5.0 · Python ≥ 3.11 · numpy + scipy core; optional extras
│                                       [plot] [data] [stats] [opt] [dev] [test]
└── src/
    └── dlab/                        ← THE LIBRARY (Phases 1-4, all 7 model families)
        ├── _util/                       compat (trapezoid, lazy optional imports), arrays (R1 return
        │                                shapes), rng (R3 default seed), validate (input policy)
        ├── core/                        instruments (Option, Equity, Instrument protocol), market,
        │                                snapshot (MarketSnapshot), GreekVector/PricingResult, daycount
        │                                (ACT/365F, sessions, UTC instants), curves (DiscountCurve,
        │                                VarianceSpec, DividendSchedule)
        ├── models/                      black_scholes, binomial (CRR+LR), monte_carlo,
        │                                finite_difference, approximations (BAW+BjS-1993),
        │                                merton, heston
        ├── greeks/                      bsm (closed-form BSM Greeks to 3rd order), numerical
        │                                (model-agnostic FD Greeks), units (display layer)
        ├── data/                        schemas (chain snapshot, series, BookRow, TradeRow), synthetic
        │                                (bs_chain, gbm_paths), io (lazy pandas)
        ├── exposure/                    book (columnar Book), pricing (one adapter for every engine),
        │                                aggregation (net/gross by level), scenarios (spot×vol grid +
        │                                Taylor error), translate (Δ notional, Ω, β), quality (parity)
        ├── attribution/                 taylor (Levels A/B/B+, avg), revaluation (full, step-wise,
        │                                Shapley), variance (γ–θ, hedged ledger), infographic, events
        │                                (trade/expiry/cash buckets), result, report (attribute)
        ├── structures/                  defined-outcome (buffer/cap) engine: definitions (terms,
        │                                clocks, D7 sleeve), marks, pricing (5 engines + deep-leg
        │                                guard), bridge (structure as a Book), fixtures, roll
        │                                (solve_plug), mark (NAV, payoff), sensitivity, scenarios
        ├── viz/                         attribution plots (F3/F4/F5, heat map) and defined-outcome
        │                                figures F1–F7 + T1–T3 tables; lazy matplotlib, never
        │                                imported by `import dlab`
        ├── vol/implied.py               Brent implied vol, no-arb guarded
        ├── statarb/hedge_ratios.py      the hedge-ratio calculator (ladder + report)
        ├── diagnostics.py               Merton-1973 rational-bounds checker
        ├── measures.py                  P vs Q: Breeden-Litzenberger, fear ratio, MFIV, VRP, Heston Eq. 27
        ├── api.py                       dlab.price(option, market, model=..., greeks=False)
        └── tests/                       7368 tests (7345 pass; 23 skipped: 1 until plan Phase 7, 19 need
                                         pandas, 3 by design: the P6 quote-ladder placeholder and the
                                         two data-gated harnesses): legacy battery, infra/, pricing/,
                                         greeks/, core/, data/, exposure/, attribution/, structures/,
                                         viz/, vol/, statarb/, diagnostics/, catalog/ (bug catalog
                                         #1–#15), oracles/ — ~3.5 min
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
Merton-1973 closed forms, BS-1973 corporate → P6 GARCH/rough-vol forecasting → P7 calibration & box rates →
P8 paper replications. The original roadmap items below map onto those phases (see ROADMAP.md).


- Phase 2: smile/surface construction and IV-space calibration harnesses (Merton, Heston; Bates capstone).
- Phase 3: exposure engine — dollar delta/gamma/vega/theta (plus vanna/volga per the SABR review) aggregation across equity + option books, scenario grids, SQL/Flask integration.
- Phase 3.5 (remainder): PCA eigenportfolios, Johansen, OU s-scores. The hedge-ratio ladder itself shipped early in Phase 1 (`dlab.statarb.hedge_ratios`).
- 0DTE / triple-witching backtesting harness; a P-side GARCH module (theory already covered in `stochastic-volatility-models.md` §4; the existing VolatilityPredictionProject repo serves operationally meanwhile).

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
