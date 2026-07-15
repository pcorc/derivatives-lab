# derivatives-lab

A living knowledge base + Python library (`dlab`) for derivatives quant work — pricing models, Greeks, calibration, statistical arbitrage, and fund exposure analytics across equity and option asset classes.

**Motto (borrowed from the source infographic): models are tools, not truth.** Right model, right situation, better decisions.

## Repository structure (Phase 1 — knowledge base + core library)

```
derivatives-lab/
├── README.md                        ← you are here
├── CHANGELOG.md                     ← repo-level history, incl. the 2026-07-13 consolidation map
├── ROADMAP.md                       ← phased plan for the grand derivatives repo
├── DESIGN.md                        ← library architecture — APPROVED 2026-07-14 (see status header)
├── docs/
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
├── pyproject.toml                   ← dlab 0.1.0 · Python ≥ 3.11 · numpy + scipy only
└── src/
    └── dlab/                        ← THE LIBRARY (Phase 1, all 7 model families)
        ├── core/                        instruments, market, GreekVector/PricingResult
        ├── models/                      black_scholes, binomial (CRR+LR), monte_carlo,
        │                                finite_difference, approximations (BAW+BjS-1993),
        │                                merton, heston
        ├── vol/implied.py               Brent implied vol, no-arb guarded
        ├── statarb/hedge_ratios.py      the hedge-ratio calculator (ladder + report)
        ├── diagnostics.py               Merton-1973 rational-bounds checker
        ├── api.py                       dlab.price(option, market, model=..., greeks=False)
        └── tests/                       36-test cross-validation battery (~3s)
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

## What's coming (see ROADMAP.md)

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
