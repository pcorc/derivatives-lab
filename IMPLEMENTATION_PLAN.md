# IMPLEMENTATION_PLAN.md — derivatives-lab spec integration

> **Status:** APPROVED 2026-11-22 (owner decisions D1–D8 below). Living document: update the phase tracker,
> and amend sections in place when a decision changes (record the change in CHANGELOG.md).
> **Companion registers:** `specs/ERRATA.md` (321 verified corrections to the specs, as of Phase 8) ·
> `specs/COMPONENT_CATALOG.md` (229 spec components with purpose / inputs / outputs / equations / dependencies /
> acceptance) · `docs/TRACEABILITY.md` (spec → equation → function → test → output) · `AGENTS.md` (working rules).

## Phase tracker
| Phase | Scope | Status |
|---|---|---|
| 0 | Governance & hygiene | **complete — approved** (2026-11-23, commit 4414b2d) |
| 1 | Foundation correctness (verified defects, bug-catalog tests, vectorized IV) | **complete — approved** (2026-11-23, commit f7891ae) |
| 2 | Greeks & data substrate | **complete** — committed 5c5f8a6 (2026-11-23, v0.3.0; 4494 passed / 7 skipped on numpy 2.5.5 and 1.26.4) |
| 3 | Exposure & attribution engine | **complete** — committed e7113ce (2026-11-24, v0.4.0; 6140 passed / 20 skipped on numpy 2.5.5, 6104 passed / 22 skipped on 1.26.4; deviations in §4 Phase 3) |
| 4 | Defined-outcome structures engine | **complete** — committed b47adc6 (2026-11-24, v0.5.0; 7345 passed / 23 skipped on numpy 2.5.5, 7267 passed / 27 skipped on 1.26.4; deviations in §4 Phase 4) |
| 5 | Model-free variance, Merton-73, BS-73 corporate | **complete** — committed 2cc035c (2026-11-24, v0.6.0; 10293 passed / 25 skipped on numpy 2.5.5, 10161 passed / 35 skipped on 1.26.4; deviations in §4 Phase 5) |
| 6 | P-measure volatility | **complete** — committed 38b665b (2026-11-26, v0.7.0; 15465 passed / 1 flaky timing guard / 7 skipped on numpy 2.5.5, 15116 passed / 43 skipped on 1.26.4; deviations in §4 Phase 6) |
| 7 | Q calibration & rates | **complete** — committed 15e29e9 (2026-11-30, v0.8.0; 18618 passed / 6 skipped / 0 failed on numpy 2.5.5, 18237 passed / 45 skipped / 0 failed on 1.26.4; deviations in §4 Phase 7) |
| 8 | Reference replications & research labs | **complete** (2026-11-30, branch `spec-integration/auto`, v0.9.0; 22077 passed / 7 skipped / 0 failed on numpy 2.5.5, 21573 passed / 70 skipped / 0 failed on 1.26.4; deviations in §4 Phase 8; q22 / q24 owner-pending) |

**Plan status (2026-11-30): complete.** All nine phases (0–8) are delivered. Two owner questions stay open and do not
block the mark: q22 (the Phase 7 owner-gated items; default in force: none built in P8, status "owner-gated,
pending") and q24 (the `vol.implied_vol` R1 / D-inf conversion; default in force: not converted). What remains is the
post-plan backlog: the Deferred list in §4 (contract §14 of each phase, archived in `docs/contracts/`) and the
data-gated work described in `docs/runbooks/` (Phases 5–8).

## Milestones after the plan

Work after Phase 8 is organised in milestones, one folder each under `docs/milestones/` (index:
`docs/milestones/README.md`). A milestone has its own owner-approved `PLAN.md`; it is not a plan phase and gets no
row in the tracker above. **M02 Visualization** (branch `viz/m02-visualization`, plan
`docs/milestones/M02_visualization/PLAN.md`, approved 2026-11-30): built, v0.10.0; card
`docs/milestones/M02_visualization/MILESTONE.md`; merged to `master`. **M03 Complete the visualization** (branch
`viz/m03-visualization-complete`): built, v0.11.0; card `docs/milestones/M03_visualization-complete/MILESTONE.md`. **M04 American and stochastic-volatility engines**
(branch `models/m04-engines`): built, v0.12.0; card `docs/milestones/M04_engines/MILESTONE.md`.

## Context

`derivatives-lab` (package `dlab`, v0.1.0) already ships its original ROADMAP Phase 1: 7 pricing families, implied vol, a
Merton-1973 bounds checker, P-vs-Q measures and the hedge-ratio ladder. An untracked `specs/` folder
now holds 12 ChatGPT-derived specifications (~600 KB). Goal: **expand the existing library from the
specs, not rebuild it**, starting with desk tooling. This document is the Stage-2
deliverable (architecture + plan); implementation proceeds one phase at a time, **stopping for owner review
at every phase boundary** (superseded 2026-11-23 for Phases 2–8 by the owner's Execution decision below: phases
run back to back, with a local commit after each).

**How the review was done (25 agents, read-only).** Every spec was read in full and gap-checked
against the code with file:line evidence. Each spec's math claims were then **adversarially verified**
by derivation plus numeric checks (MC, quadrature, mpmath, independent implementations). The existing
code was audited, followed by a cross-spec synthesis and a completeness critique. The verified findings are recorded in `specs/ERRATA.md` and the
per-component requirements in `specs/COMPONENT_CATALOG.md`. There are no PDFs, datasets, notebooks or `sandbox/`
locally; `docs/papers/*.md` are reviews, not primary sources.

## Owner decisions (2026-11-22)
| # | Decision |
|---|---|
| D1 | **Priority:** desk tooling first (Greeks → exposure/attribution → defined-outcome engine), after foundations and bug fixes |
| D2 | **Deps:** numpy+scipy core; lazy optional extras `[plot]` matplotlib, `[data]` pandas, `[stats]` statsmodels/arch (test oracles), `[opt]` cvxpy; pandas never in compute modules. *Amended for M02 (2026-11-30):* `[notebook]` (ipywidgets, ipykernel, nbclient, nbformat, notebook, with matplotlib and pandas) for the dashboard notebook and its headless test; never imported by library modules |
| D3 | **numpy:** keep the `>=1.26` floor plus a compat `trapezoid`; project `.venv` with `pip install -e .[test]` |
| D4 | **Layout:** commit `specs/` as-is; tests stay under `src/dlab/tests/`; add `notebooks/`, `data/fixtures/` and `papers/` only when a phase needs them |
| D5 | **Time-Greek display** defaults to calendar day ÷365 (raw library stays per-year calculus); ÷252 sessions via `ConventionSet` |
| D6 | **Cap basis:** `solve_plug` takes both `reference` and `strike_setting_level`; strikes come off the strike level; cap reported vs both, strike level primary |
| D7 | **Cash sleeve** accrues `(1−m)·S0·exp(r_sleeve·t)` (default r_sleeve = pricing rate) with optional expense drag |
| D8 | **Specs immutable** plus `specs/ERRATA.md`; `_v2.md` → `SPEC_black_scholes_1973_v2.md`; the two BS specs form one merged requirement set |

**Owner decisions (2026-11-23, Phase 1 review)**

| # | Decision |
|---|---|
| R1 | **Return shapes (numpy rule):** if every numeric input is 0-d, price, stderr and every numeric Greek field (and per-cell extras) are Python `float`; if any input has ndim ≥ 1 they are `ndarray`s of the broadcast shape (shape (1,) stays (1,)). Implemented once in `dlab._util.arrays` (in force since P2) |
| R2 | **Dirac gamma** (T = 0 at S = K; σ = 0 at a forward kink; American exercise kinks) is **NaN plus a diagnostics warning**, not 0; higher-order Greeks that diverge there are NaN too (in force since P2) |
| R3 | **Default Monte Carlo seed:** every stochastic function defaults to `seed=dlab._util.rng.DEFAULT_SEED` (0); an explicit `seed=None` draws OS entropy and records it in `diagnostics["seed"]` for replay (in force since P2) |
| — | **Execution:** run the remaining phases back to back, with a local commit after each phase (no push) |

Lead defaults reported with these decisions and awaiting confirmation: D-inf (±inf in any numeric input raises
ValueError naming the argument) and D-measure (`PricingResult.measure` / `model_id` set by every pricer).

---

## 1. Findings

### 1.1 Repository baseline
- **Tests:** 43 collected, **39 pass / 4 fail**. `measures.py` uses `np.trapezoid`, which needs numpy ≥ 2, but the floor is 1.26.
- **Drift:** docs say "36 tests"; specs claim "v0.2.0, 43 passing"; DESIGN says the Heston pricer is "Lewis", but it is Gil-Pelaez P1/P2.
- **Hygiene gaps:** `dlab.measures` is not exported, `src/main.py` is a stub, there is no conftest/CI/AGENTS file, pytest lacks `pythonpath`, and `_maybe_scalar` is copy-pasted in 5 modules.
- **Conventions confirmed consistent** across non-Heston models: raw-calculus Greeks, θ = ∂V/∂t per calendar year, vega per 1.00 σ, carry via q, seeded `Generator`. Verified OK: parity for every European pricer, CRR O(1/n), LR O(1/n²), CN O(h²), Merton series = Fourier to 5e-10.
- **Vectorization:** only BS broadcasts all inputs. Every other pricer is scalar in S, T, r, σ, q (vector K only), which violates DESIGN principle 2 for spot×vol scenario work.

### 1.2 Existing-code defects (numeric evidence) — Phase 1, each with a failing regression test first
| Sev | Location | Defect |
|---|---|---|
| H | `measures.py:92,93,158` | `np.trapezoid` → 4 failing tests |
| H | `approximations.py:46-51` | BAW call at r=0, q>0: 0/0 → silently intrinsic (CRR 6.742 vs BAW 0.0) |
| H | `heston.py:40-72` | Fixed GL (u_max 200, 160 nodes) is −32% ATM at 1 hour and gives negative OTM prices at 1 day. The **deep 1%-strike call is off by −8.03/share** (spec's Heston cap of 23.62% should be 13.81%). Misses the P₁ peak when κ−ρξ<0 |
| H | `statarb/hedge_ratios.py:173-181` | Kalman init uses a full-sample regression → look-ahead. Separately, filtered β_{t\|t} has same-bar leakage for signals |
| M | `black_scholes.py:81-99` | At σ=0, T>0: Δ uses spot instead of forward moneyness, and θ, ρ are forced to 0 (breaks the PDE identity) |
| M | `approximations.py` | `b ≥ r` shortcut is wrong for r<0 (42.07 vs CRR 50.00); no Newton bracket fallback (127/1728 stress cells raise); BjS-1993 NaN at σ=0.03 corners |
| M | `finite_difference.py:116` | Dirichlet BC uses calendar time instead of τ; explicit scheme returns −8e232 silently |
| M | `api.py`, `market.py` | `Market.sigma=None` gives a silent NaN (BS) or TypeError; Heston silently uses default params |
| M | `diagnostics.py` | NaN S/T defaults give false violations; `np.diff(C,2)` convexity is wrong on non-uniform strikes |
| M | `heston.py:126-130` | `vega` = ∂V/∂√v0 while every other model uses ∂V/∂σ → unsafe to aggregate |
| M | `monte_carlo.py`, `heston.price_mc` | CRN gamma bump of 1e-4·S has 13% sd, and no Greek reports an SE; Euler is biased when Feller is violated |
| M | `vol/implied.py` | Scalar S/T/r/q only; ~4.5 ms/option; returns IV=0 within 1e-12 of the bound |
| L | various | Merton (λ'T > 700 underflow, cap uses λT, λ<0 → silent BS), binomial (array inputs, steps<3), clipped bumps divided by 2h, `feller_Q` mislabelled, dense quantile LP, Option/Market validation |

> **Phase 1 measurement notes (2026-11-23; independently re-verified, see `specs/ERRATA.md` "Phase 1 additions").**
> Some numbers in the table were quoted from the review without their parameters; re-measured on HEAD `4414b2d`:
> - *Heston "−32% ATM at 1 hour":* with κ=2, θ=v0=.04, ξ=.4, ρ=−.7, r=3%, S=K=100 the fixed rule is **−67% at one
>   calendar hour** (T=1/8760: 0.0284 vs 0.0854; ACT/365F is the repo convention) and −32% at one trading-session
>   hour (T=1/(252·6.5)). Negative OTM prices at 1 day: min −0.019 at K=113.5.
> - *"misses the P₁ peak when κ−ρξ<0":* with dlab's 160 nodes the error is +0.115 at κ=.5, ξ=1, ρ=.9, θ=v0=.04,
>   T=10; HP-18's 0.128 is the spec's 128-node rule.
> - *BAW "CRR 6.742 vs BAW 0.0":* S=K=100, T=1, r=0, q=3%, σ=20% call (CRR-1000 6.742045; fixed BAW 6.733785).
> - *"127/1728 stress cells raise":* not reproducible; on a 3600-cell grid HEAD BAW raised in 55/1800 cells, BjS-1993
>   gave NaN in 38/1800, and 180 cells fell below max(intrinsic, European) (ERRATA MS-29). All 0 after Phase 1.
> - *implied vol "~4.5 ms/option":* measured 1.9–3.7 ms/option at HEAD; about 1.9 µs/option after Phase 1 (1.3 µs before the fix-round accuracy work).
> - *`feller_Q`:* renamed `two_kappa_theta_Q` in `dlab.measures.heston_p_to_q` (it held only 2κ*θ*).

### 1.3 Spec status (gap analysis; verifier verdicts ✔ correct / ⚠ with caveat / ✘ incorrect)
| Spec | Already in code | Missing (main) | ✔/⚠/✘ |
|---|---|---|---|
| DERIVATIVES_LAB (master) | 7 pricers, LR, Asians, IV, hedge ladder, measures | Black-76 helper, SABR, calibration, econometrics/GARCH, eigenportfolios, OU s-score, exposure engine, LSM, QE, Bates, BjS-2002, ΔCV | 2/7/6 |
| black_scholes_1973 (+v2) | pricer, Greeks, IV, bounds | audit, structural (equity/debt), warrants, exposure translation (Ω, β), parity quality, Fig 1, hedging sim | 9/6/0 |
| MERTON_1973 | ~30% of the bounds battery | B1–B21 + BoundsReport, P(τ)/T_eff BSM, perpetual put/call, down-and-out, callable warrant, exercise router | 4/8/4 |
| GREEK_PNL_ATTRIBUTION | 1st-order BS Greeks | 2nd-order Greeks, conventions, aggregation, Taylor A/B, full/step-wise/Shapley, γ-θ, infographic | 4/8/4 |
| GREEKS_DISTRIBUTIONS_VOLFORECAST | — | Tracks G/A/D/V (≤3rd-order Greeks, FD engine, units, surfaces, identification, law pricer, GARCH family) | 3/8/5 |
| DEFINED_OUTCOME_STRUCTURES | all wrapped engines | all of `structures/` | 2/8/4 |
| heston_pq_box_rates | CF+MC, Eq.27, MFIV, VRP | adaptive quadrature, independent path, surface, calibration, recalibration decomposition, box rates, figures | 1/10/2 |
| variance_swaps | MFIV (exact CBOE discretization, decimal units) | `varswaps/` | 3/10/1 |
| bachelier_1900 | — | normal pricer, normal IV, first passage, primes, take-profit, replication | 5/8/3 |
| markowitz_1952 | — | `meanvar/` (**no transaction costs/backtest in its scope**) | 4/9/2 |
| ROUGH_VOLATILITY | — | `roughvol/` (**RV data source unresolved**; Oxford-Man discontinued) | 4/7/3 |

### 1.4 Spec errata
`specs/ERRATA.md` is authoritative: 34 claims verified **incorrect**, 89 correct only with a **caveat**,
12 **confirmed concerns**, 5 **unverifiable** without the primary PDF, and 181 **additional** errors found by the
adversarial reviewers. Its *Headline errata* table lists the 28 corrections with the largest effect on what gets
built (e.g. DO-01 Heston cap 23.62% → 13.81%; GP-04 avg-mode double counting; RV-02 E10 exponent; BS-02 warrant
factor; MS-03 Merton truncation). The same file records, per spec, stale claims about the repository and
lower-confidence reader-flagged inconsistencies. Recurring theme: many stated test tolerances are infeasible
(exact float equality, 1e-6 at T=1e-6, 3·SE over 100-cell lattices) — replaced by the policy in §5.

### 1.5 Cross-spec conflicts → resolutions
| Topic | Resolution |
|---|---|
| Higher-order Greeks (3 proposals) | One `greeks/bsm.py`. `black_scholes.price` API unchanged; opt-in `higher_order=True` delegates to it |
| Taylor engine | Single implementation, `attribution/taylor.py` |
| Units / dollar Greeks | `greeks/units.py` `ConventionSet` (÷365 default, D5). Dollar gamma default `gamma_pnl_1pct = n·M·½Γ(0.01S)²`; `cash_gamma_1pct = n·M·ΓS²/100` labelled; no bare "gamma_usd" |
| Rho / Black-76 | `GreekVector.rho` stays q-fixed; add `epsilon` (∂V/∂q) and `extras['rho_b']=−τV`; add `black76_price` |
| Vega semantics | `GreekVector.vega_kind` ∈ {sigma, sqrt_v0, normal_sigma}; exposure/attribution refuse to mix kinds |
| Measure labels | `PricingResult.measure` (default "Q"); vocabulary {Q, Q-model:<id>, Q-model-free, P, P-forecast:<model>, traded} |
| Names | `exposure/` (not exposures/); `structural/` (BS-73 corporate); `diagnostics/` becomes a package re-exporting `rational_bounds_report`; `econometrics/` owns OLS/HAC + ADF/KPSS/LB/ARCH-LM + covariance; `roughvol/longmemory.py` |
| MFIV ownership | One implementation in `measures.py`; varswaps and VRP wrap it |
| Curves | `core/curves.py`; `rates/box_spreads.py` consumes it |
| Forecast interface | `volforecast/base.py` owns `ForecastResult`, `PForecastProvider` and the rolling-origin evaluator; roughvol plugs in |
| VRP implied leg | Model-free MFIV − E^P[RV] on matched total variance; BS ATM IV² kept as a labelled diagnostic |
| Input policy | Lognormal pricers raise ValueError for S<0, K≤0, σ<0, T<0. S=0 → limits; T=0 → payoff; σ=0 → forward-moneyness limits. The normal model has its own domain |
| Signatures | Functional order frozen `(S,K,T,r,sigma,q,right,[style],<kwargs>,greeks=False)`; RNG kwarg is `seed=` (int\|Generator) everywhere |
| IV failure | Keep NaN; add `return_info=True` reason codes; vega-aware near-bound rule |
| Bounds vs American / normal model | `check_chain(style=, model_family=)` with a dividend-adjusted American bracket and a normal-model mode |
| Tests / plots / pandas | `src/dlab/tests/<area>/`; matplotlib only in `dlab/viz` + `notebooks/`; pandas only in `dlab/data/io.py`. Ratified by a DESIGN.md amendment in Phase 0 |

---

## 2. Architecture

### 2.1 Principles: DESIGN.md 1–6 kept; amendment adds
(7) every result carries a **measure label**;
(8) every sensitivity declares its **kind/unit**;
(9) numpy+scipy core, optional extras imported lazily via `_util.compat.require_extra`;
(10) **replication before innovation** — paper-faithful functions are separate from project extensions, and each is tagged;
(11) specs are requirements, not truth — divergences go to ERRATA/TRACEABILITY;
(12) any backtest or forecast evaluation is point-in-time by default (§5.3).

### 2.2 Module layout (`[X]` extend/fix existing, `[N]` new; phase in brackets)
```
src/dlab/
  _util/ compat.py (trapezoid, require_extra) arrays.py (maybe_scalar; as_real_array P6) validate.py  [N P0-2]
         (optim.py not created in P6: the QMLE optimizer is private to volforecast/estimation.py; §4 Phase 6 deviation 3)
  core/ instruments.py [X P3] validation, array expiry, Equity, Instrument protocol (ids on BookRow/Book: §4 P3)
        snapshot.py    [N P3] MarketSnapshot
        market.py      [X P1] validation, forward; result.py [X P2] higher-order fields, vega_kind, measure, model_id
        daycount.py    [N P2] ACT/365F, busdays (explicit holiday list), sessions, total_variance_match
        curves.py      [N P2] DiscountCurve (flat/pillars, log-DF), VarianceSpec (σ², optional bond-vol V²), DividendSchedule
  data/ schemas.py (OptionChainSnapshot, PriceSeries, RVSeries, BookRow), synthetic.py, io.py ([data])   [N P2]
        schemas.py [X P3] TradeRow; BookRow position_id and Equity rows; io.py [X P3] book columns, attribution_to_frame
  models/ black_scholes.py [X P1/P2/P5] σ=0 fix, validation, black76_price, price_generalized(DF, T_eff)
          approximations.py [X P1] finite_difference.py [X P1] merton.py [X P1]
          heston.py [X P1/P7] adaptive φ_max + graded panels, Lewis oracle, σ→0 branch; P7: HestonParams, price_grid
                    (CF cache), vega_report, long_maturity_atm_vol, simulate_paths with ∫v, price_mc_vr
          monte_carlo.py [X P1] Greek SE, gamma bump
          paths.py [N P5] path engine (GBM/ABM, explicit P-drift μ, jumps, bridge; §4 Phase 5 deviation 1);
                   [X P7] Δ / Γ hedge control variates and the SE ladder (§4 Phase 7 deviation 3)
          perpetuals.py, barriers.py, exercise.py [N P5] (Merton-73)   bachelier.py [N P8]
  greeks/ bsm.py [N P2] numerical.py [N P2] units.py [N P2] surfaces.py, shadow.py [N P6]
  vol/ implied.py [X P1 vectorized; P8 normal IV]  surface.py, sabr.py [N P7]
  exposure/ book.py, pricing.py, aggregation.py, scenarios.py, translate.py, quality.py   [N P3]
  attribution/ _schema.py, taylor.py, variance.py, infographic.py, states.py, revaluation.py,
               result.py, events.py, report.py                                   [N P3]
               recalibration.py [N P7]; panel.py, identification.py, synthetic.py [N P8]
  structures/ _schema, definitions, marks, pricing, bridge, fixtures, roll, mark, sensitivity,
              scenarios                                                           [N P4]
              ladder (QuoteLadder, LadderPricer)                                  [N P6]
  diagnostics/ __init__ (re-export), rational_bounds.py                           [X P1 fixes; P5 battery]
  measures.py [X P0/P5]   varswaps/ [N P5]   structural/ [N P5]
  econometrics/ regression.py, timeseries_tests.py, covariance.py, garch_spec.py, _result.py  [N P6]
  distributions/ laws, pricing, smile [N P6]
  volforecast/ base, innovations, recursions, garch, ewma, estimation, evaluation, bridge, providers, vrp [N P6]
  roughvol/ fbm, rfsv, scaling, bias, adapters, forecast, benchmarks, evaluate, longmemory [N P6]
  calibration/ least_squares.py, heston.py, merton.py [N P7]; sabr.py, synthetic.py [N P7, §4 Phase 7 deviation 1]
  rates/box_spreads.py [N P7]   varswaps/convexity.py [N P7] (CIR integrated-variance law; §4 Phase 7 deviation 2)
  meanvar/ [N P8]  bachelier/ [N P8]  statarb/ hedge_ratios [X P1]; factors, cointegration [N P8]
  viz/ (lazy matplotlib; one module per domain) [N P3+]
  tests/ conftest.py, _helpers.py, fixtures/, <area>/test_*.py
notebooks/ (# %% scripts per spec → docs/figures/<spec>/)   data/fixtures/   tools/trace_check.py
docs/ TRACEABILITY.md, conventions.md, audits/;  specs/ERRATA.md;  AGENTS.md;  IMPLEMENTATION_PLAN.md
```

### 2.3 Build order (what to build first to avoid duplication)
1. `_util` and the test toolkit
2. `core.result`
3. **`greeks.bsm`**
4. vectorized `vol.implied`
5. `core.daycount`/`curves`, `data.schemas`
6. `greeks.numerical` (with scalar-pricer vectorize-over-S×σ adapters)
7. `greeks.units`
8. `exposure.aggregation`
9. {`attribution`, `structures`, `exposure.translate/quality`}
10. MC path engine and `measures` MFIV
11. {`varswaps`, `diagnostics` battery, Merton-73 closed forms, `structural`}
12. `econometrics`
13. `distributions.laws`
14. `volforecast`
15. `roughvol`
16. `vol.surface`
17. `calibration`
18. {Heston/SABR/Merton fits, recalibration, vol-swap convexity, box rates}
19. replications and labs

### 2.4 Common data interfaces (numpy inside; pandas adapters only in `data/io.py`)
| Object | Fields (units) | Consumers |
|---|---|---|
| `OptionChainSnapshot` | asof (UTC datetime64), underlying, S, τ (ACT/365F yrs), K, right, bid, ask, mid, F (parity-implied or S·e^{(r−q)τ}), r, q, multiplier, style | MFIV, varswaps, surface, calibration, bounds, quality, QuoteLadder |
| `DiscountCurve` | pillars τ, DF; `df(τ)`, `fwd_df(t,T)`, `zero(τ)` (continuous ACT/365F) | generalized BSM, MTM, box rates, router |
| `PriceSeries` / `ReturnSeries` | dates, values; decimal log returns | realized var, GARCH, hedge ratios, meanvar |
| `RVSeries` | dates, daily unannualized variance, estimator tag | roughvol, VRP |
| `BookRow` / `Position` | instrument, signed qty, multiplier, instrument/underlying/fund/structure ids, as_of, beta_u (P, with provenance) | exposure, attribution, structures |
| `StructureTerms` | legs (right, side, strike ratio), reference, strike_setting_level, m, dates, sleeve rate | structures |
| `ForecastResult` | origin, horizon (sessions), E[σ²] path, total variance, measure `P-forecast:<model>` | VRP, bridge, roughvol |

### 2.5 Packages
- **Core:** `numpy>=1.26`, `scipy>=1.11`.
- **Extras:** `[test]` pytest + hypothesis; `[plot]` matplotlib; `[data]` pandas; `[stats]` statsmodels + arch (oracles only); `[opt]` cvxpy; `[dev]` ruff, pytest-cov, mpmath.
- **Not adopted:** plotly, numba, QuantLib (revisit on request). *M02 exception (owner decision O2):* plotly.js in the browser for the build-story page `tools/quant_story/` only; no Python plotly.
- **M02 addition:** `[notebook]` extra for `notebooks/dlab_dashboard.ipynb` and its headless test (ipympl not included: charts re-render inline).

---

## 3. Component cards — Phases 0–4

The full catalog for every phase (229 components: purpose, inputs, outputs, core equations, dependencies,
existing-code status and the spec's acceptance criteria) is `specs/COMPONENT_CATALOG.md`; it lists equations as
the spec wrote them, so always read the matching `specs/ERRATA.md` section before implementing.
Tags: **[R-exact]**/**[R-approx]** paper replication, **[M]** established method, **[X]** project extension, **[H]** heuristic.

| Component | Purpose / core math | In → out | Deps | Specs | Acceptance |
|---|---|---|---|---|---|
| `_util.compat` [M] | `trapezoid` via `scipy.integrate.trapezoid`; `require_extra` | — | — | all | 43/43 on numpy 1.26 and 2.x; a grep test bans `np.trapezoid` and `np.math` |
| `core.result` ext. [M] | optional vanna, volga, charm, veta, speed, zomma, color, ultima, epsilon; `vega_kind`; `measure`; `model_id` | — | — | GP, GV, MS, HP | All old tests pass unchanged. Heston tagged `vega_kind="sqrt_v0"` |
| `greeks.bsm` [M] | Generalized-BSM closed forms with `cp=±1` arrays: Δ, Γ, ν, Θ, ρ_q, ρ_b=−τV, ε. vanna=−e^{−qτ}φ(d1)d2/σ, volga=ν·d1d2/σ, charm, veta, speed, zomma, color, ultima=(ν/σ²)(d1²d2²−d1²−d2²−d1d2). σ→0 limits keyed on forward moneyness; T→0 limits on spot | S, K, τ, r, q, σ arrays → GreekVector | result | GP §3.3, GV §3.2, BS | Central-FD (h_τ=min(1e-5, τ/10), Richardson for 3rd order) within atol_k + 1e-6\|fd\|. PDE Θ+bSΔ+½σ²S²Γ−rV ≤ 1e-10·max(V, 1e-8S). Put–call identities ≤ 1e-12(S+K·max(τ,1)). Hull golden values. Continuity across the σ threshold. 1e6 points in < 1 s |
| `vol.implied` (vectorized) [M] | Newton on normalized price with Brent fallback; array S/T/r/q; `return_info` | prices → σ, reason | bsm | GP, DO, HP, GV | σ round-trip 1e-10 where vega > 1e-6·S; price round-trip ≤ 1e-12·S near bounds; ≥ 50× faster |
| `core.daycount` [M] | ACT/365F year fraction; busdays with an explicit holiday list; `total_variance_match` | dates → τ, sessions | — | DO, VS, GV, HP | Ticket-B τ=1.0055 |
| `core.curves` [M] | DiscountCurve (log-linear DF), P(t,T); VarianceSpec T_eff=∫σ² (+ optional bond vol); DividendSchedule | pillars → df | daycount | ME, HP, VS | flat curve ≡ e^{−rτ}; piecewise T_eff matches the closed form |
| `data.schemas` / `synthetic` [M] | chain, series and book schemas; parity-implied F; quote filters; BS/GBM generators only (later generators live with their modules) | arrays → objects | curves | VS, HP, DO, GP | synthetic chain recovers F to 1e-10 |
| `greeks.numerical` [M] | Model-agnostic central FD via pricer adapters; relative S bump, absolute σ bump; τ one-sided near expiry; divides by the actual step; MC uses CRN, h≈1e-2·S and an SE; S×σ loop adapter for scalar pricers | adapter → GreekVector(+SE) | result | GV A2, GP, DO, HP | equals `greeks.bsm` on BS to 1e-6; Merton/Heston match analytic Δ |
| `greeks.units` [M] | `ConventionSet(time_basis=365, vol_point=0.01, rate_bp=1e-4, gamma="pnl_1pct")`; `to_display`; dollar Greeks; hedge flow (+ = buy futures) | GreekVector, qty, M → DisplayGreeks | bsm | GP §3.10, GV §3.3 | Infographic 50 / 52 / 15 / −8 → 58 (approx rel 1e-12, M=1, ÷365); "0.15 trap" never produced |
| `exposure.aggregation` [M] | position → underlying → structure → fund sums of n·M·Greek; net/gross; refuses mixed `vega_kind`; missing values propagate | positions, results → tables | units | GP A3, BS v1, MS §3.12 | hand-computed 3-position book; 1e5 positions < 1 s |
| `exposure.scenarios` [M] | Book revaluation on a sticky-strike spot×vol grid + Taylor-error surface (`revalue_grid`) | book, shifts → P&L grid | aggregation, adapters | GP A9, DO, MS | centre = 0; Taylor error O(ΔS³) |
| `exposure.translate` [X] | Δ-equivalent n·M·Δ·S; Ω = SΔ/V (masked when V < 1e-12·S); β_opt = Ω·β_u (P, with provenance) | positions, β_u → table | bsm | BS v1/v2 | Ω > 1 for calls; put Ω < 0 |
| `exposure.quality` [M] | parity residual C−P−(S·e^{−qτ}−K·DF); tol = max(1e-6·S, 1·half-spread); American pairs flagged | chain → residuals | schemas | BS, ME B16 | 0 on a synthetic chain; carry included |
| `attribution.taylor` [M] | Level A (ΔΔS+½ΓΔS²+νΔσ+ΘΔt); Level B adds ρΔr, εΔq, vanna, volga, charm; `t0` mode; `avg` mode uses averaged 1st-order Greeks and *no* 2nd-order terms; residual; expired-in-period → revaluation | positions, snap0, snap1 → contributions | bsm, units, implied | GP §3.6, GV §3.4 | Level B residual log-log slope 3±0.15; avg mode doesn't double count; infographic golden |
| `attribution.revaluation` [M]/[H] | Full; step-wise (configurable order incl. q); Shapley over k≤5 factors incl. q | positions, snapshots → contributions | adapters | GP §3.7-3.8 | telescoping and efficiency to 1e-12·max\|V\|; q-move test |
| `attribution.variance` [M] | γ-θ: ½∫e^{r(T−t)}Γ_I S²(σ_R²−σ_I²)dt + carry term; ledger with explicit μ and financing | path, Greeks → split | bsm, MC paths | GP A8, GV §3.5, VS | MC mean P&L vs accumulator within a Bonferroni-z band |
| `structures.definitions` / `marks` [X]/[H] | kw_only dataclasses; FlatVol, LogMoneynessSkew (frozen F), PerLegMarks; QuoteLadder deferred to P6 | K → σ(K) | daycount | DO §5.2 | sticky-strike invariance under a spot bump |
| `structures.pricing` [M] | Adapters for BS, CRR/LR, FDM (per strike), Merton, Heston. Deep-leg assertion \|C(K_d)−(S·e^{−qT}−K_d·DF)\| < 1e-6 (refined by ERRATA DO-26: `bs_iv` engines vs the BS closed form at the leg's σ, PDE grids at 1e-5·S; forward intrinsic only for model engines, as a negligibility assumption); blotter IV = None for the deep leg | marks → price, Greeks | models, numerical | DO §3.7 | method rows within \|Δcap\| < 5 bp of BS (single criterion) |
| `structures.roll` [X] | brentq on Π(K_c) = m·reference; monotonicity pre-check; strike level per D6; existence diagnostics | terms, pricer → RollResult | pricing | DO §6.1 | T1: flat 16.2182%, skew 15.6756%, Merton 15.7565% (σ_d=0.1055936), Heston **13.8086%**; CRR-801 / FDM-301×200 rows; T2 Jacobian |
| `structures.mark` [X] | NAV = Π_mark + sleeve(t) (D7); dollar Greeks via exposure; outcome status; payoff profile with corrected bounds | terms, marks, date → MarkResult | aggregation, units | DO §6.2 | inception identity to 1e-8·S0; DO-04 bounds |
| `structures.sensitivity` / `scenarios` [X] | cap_curve, leg_bump_jacobian (explicit S, r, q, T), compare_engines (method vs model); spot×vol grid | terms, marks → tables | roll | DO §6.3-6.4 | F1/F2 anchors at stated params (S=100, T=0.5, r=5%, q=1%: BS 7.1433, Merton 9.1557, Heston 6.7993) |

---

## 4. Phased implementation
Every component follows the same loop: tests first → implement → run → fix → produce outputs → compare to expected → document limitations. Review stop at the end of each phase.

**Phase 0 — Governance & hygiene (no math changes).**
- Commit `specs/` (rename `_v2.md`).
- Write `IMPLEMENTATION_PLAN.md`, `AGENTS.md`, `specs/ERRATA.md` (from the review records), the `docs/TRACEABILITY.md` skeleton, `docs/conventions.md`, a DESIGN.md amendment (principles 7–12 and the layout), and `tools/trace_check.py`.
- Add `_util.compat` and fix `measures.py`.
- pyproject: extras, `pythonpath=["src"]`, markers (`replication`, `invariant`, `crossval`, `slow`), version single-sourced.
- Add `tests/conftest.py` and `_helpers.py` (mixed tolerances, Bonferroni z, slope fits, seeded rng).
- Export `measures`; delete `src/main.py`; fix doc drift; add the CHANGELOG entry for 70101d3.
- Add a CI workflow file (numpy 1.26 / 2.x matrix); create `.venv`.
- **Exit:** 43/43 pass in `.venv`; trace_check passes.

**Phase 1 — Foundation correctness.** A failing test for each §1.2 defect, then the fix:
- BS σ=0 Greeks and the input policy.
- BAW r→0 limit (M/K → 2/(σ²T)), bracket expansion, shortcut gated on r>0; BjS σ=0.03 corners.
- Heston: adaptive φ_max ≥ c/√(v̄τ), graded panels near 0, a convergence diagnostic, a σ→0 branch, and a **Lewis-form test oracle** so the fix is independently checked at τ ∈ {1h, 1d, 7d}, K=0.01S and κ−ρξ<0.
- Kalman: burn-in init plus a one-step-predicted β output; a future-perturbation invariance test; CHANGELOG wording corrected.
- FDM BC τ and an explicit-scheme guard; api sigma/params validation.
- diagnostics: non-uniform convexity and S/T handling.
- Bump-step denominators; Merton log-weights, λ'T cap and λ<0 error; MC gamma bump and Greek SE.
- Vectorized `vol.implied`.
- **Named bug-catalog tests #1–#15**, a θ-sign test per engine (q=0 call or −∂V/∂T by FD), an MC SE ∝ 1/√M slope test, and an FDM empirical-order test.
- `docs/audits/dlab_v0.1_audit.md` plus `bs1973_audit.md`.
- **Exit:** all green; behaviour changes listed in the CHANGELOG; bump to v0.2.0.

**Phase 2 — Greeks & data substrate.** `_util` (arrays/validate), `core.result` extension (+ Heston `vega_kind`), **`greeks.bsm`** (the smallest independently testable research component), `greeks.numerical`, `greeks.units`, `core.daycount`, `core.curves`, `data.schemas` and `data.synthetic`, `black76_price`. **Exit:** Greek identity / FD / PDE suite, infographic display numbers, performance targets.

**Phase 3 — Exposure & attribution engine** (GREEK_PNL Phases 1–2; GREEKS Track A core; BS-73 exposure translation; master §3.12).
- Position ids, the Equity instrument, and an Instrument protocol (`revalue(snapshot) → PricingResult`) so non-option instruments aggregate.
- `exposure.*` and `attribution.taylor/revaluation/variance/report`.
- Infographic fixture in `data/fixtures/`; `viz/attribution` and `notebooks/greek_pnl_attribution.py` (F3–F5, waterfall, Taylor heat map).
- **Exit:** telescoping and efficiency, residual order, golden reproduction.
- **Done (2026-11-24, v0.4.0).** Build contract archived as `docs/contracts/phase3_contract.md`; rows TR-P3-01 to
  TR-P3-20; conventions in `docs/conventions.md` §8; open owner questions in the CHANGELOG v0.4.0 entry.
- **Deviations recorded at close-out:**
  - **Position ids (L6).** Ids live on `data.schemas.BookRow` and the columnar `dlab.exposure.book.Book`, not on
    `core.Position`, which is unchanged. The `Instrument` protocol (`revalue(snapshot) → PricingResult`) is
    defined and implemented by `Option` and the new `Equity`, but book-level exposure and attribution cover
    Option and Equity rows only (`Book.from_rows` refuses any other instrument, naming its type). A generic
    per-object path for other instruments comes with the P4 structures (owner question 11).
  - **Module split.** `exposure` also has `book.py` and `pricing.py` (the single revaluation adapter);
    `attribution` also has `_schema.py`, `states.py`, `infographic.py`, `result.py` and `events.py`; `core` gains
    `snapshot.py` (`MarketSnapshot`).
  - **Event buckets** (spec Phase 3 / GP.C20 events part) ship in P3 per §7; sticky-delta and recalibration stay P7.

**Phase 4 — Defined-outcome structures engine.**
- `structures.*` with D6/D7 semantics.
- Ticket A and B terms as fixtures; F1–F7 and T1–T3 in `notebooks/defined_outcome.py`.
- Ticket-B reconciliation shipped as a skipped test plus a runbook. F8 (American panel) deferred until its parameters are specified.
- **Exit:** T1/T2/F1/F2 anchors (Heston corrected), an 11-item invariant battery with feasible tolerances, method effects < 5 bp.
- **Done (2026-11-24, v0.5.0).** Build contract archived as `docs/contracts/phase4_contract.md`; rows TR-P4-01 to
  TR-P4-20; conventions in `docs/conventions.md` §9; Ticket-B and custodian runbook
  `docs/runbooks/ticket_b_reconciliation.md`; open owner questions in the CHANGELOG v0.5.0 entry. Exit met: T1 /
  T2 caps within 1e-8 of an independent oracle (Heston 13.8086%); F1 / F2 prices to rtol 1e-12 (LR / CRR(201)
  errors to 1e-9 / 1e-7, F2 Merton / Heston to 1e-10 / 1e-9); the 11-item battery plus tiers T0–T4; method rows
  CRR-801 −0.94 bp, LR-801 +0.0002 bp, FDM 301×200 +0.16 bp.
- **Deviations recorded at close-out** (contract §13.1; "§15 #n" is the owner question in the CHANGELOG v0.5.0
  entry):
  1. **Structures as Books (S10).** A structure is four European Option rows sharing `structure_id` in a
     `dlab.exposure` Book (`structures.bridge`); there is no new Instrument type, `core.Position` is unchanged, and
     a buffer-fund reset is a new `solve_plug` on the next period's terms (§15 #11; closes Phase 3 L6 for
     structures).
  2. **Battery item 10 re-scoped (S11).** Item 10 is "marks safety" (the DO-06 refusal of slope −3 marks; no silent
     `PerLegMarks` extrapolation). The quote-ladder variant ships as a skipped test citing Phase 6 (§15 #6).
  3. **Two term classes (S16).** `BufferCapTerms` (ratios, plug solved) and `SetStructure` (dollars, all four
     set) replace SPEC §5.2's `strike_convention` field; `SetStructure.ratios()` converts (§15 #16).
  4. **Deep-leg reference and tolerance (ERRATA DO-26).** The §3 card's two-sided 1e-6 check against forward
     intrinsic is replaced by: `bs_iv` engines against the BS closed form at the leg's σ (1e-6 absolute; 1e-5·S for
     PDE grids, whose error is the spatial truncation error), and Merton / Heston against forward intrinsic as a
     negligibility assumption with typed kinds `arbitrage` / `negligibility` (§15 #5).
  5. **`mark_structure` signature.** It takes a pricer object, not SPEC §5.2's `(valuation | T, spot, r, q,
     marks)`, and defaults to `greeks=False` (AGENTS opt-in rule; SPEC says `greeks=True`; §15 #10).
  6. **`cap_curve` scope.** It takes marks plus explicit spot / r / q / T and is BS-marks only, instead of SPEC
     §5.2's `pricer_factory` (§15 #19).
  7. **No default pricing spot (S1).** The pricing spot never defaults to the reference, whereas SPEC §6.1 says
     "S0 — by default the reference".
  8. **`variance_matched_sigma` raises on a binding floor** (`allow_floor=True` accepts it), whereas MC9's
     `sqrt(max(·, ε))` floors silently.
  9. **`PerLegMarks` inputs.** Strike and vol arrays plus a declared interpolator (and extrapolation), not SPEC
     §5.2's `(mapping, interpolator)`.
  10. **D6 through the terms.** D6's "solve_plug takes both reference and strike_setting_level" is realized as the
      `BufferCapTerms` fields `reference` and `strike_setting_level`, not `solve_plug` arguments (§15 #20).
  11. **D7's S0 is read as the reference** (S0 := ref), because S1 keeps the pricing spot separate.
  12. **Typed exceptions subclass ValueError** (`StructureError` → `PlugExistenceError`, `DeepLegError`,
      `MarksArbitrageError`, `ClockError`), so "invalid input raises ValueError" still holds (§15 #21).
  13. **Plan wording.** The §3 card `structures.mark` read "DO-2 bounds"; it means ERRATA DO-04 and now says so.
  14. **F6 plug zone computed.** The F6 figure shades the zone spanned by the solved plugs of the engine-table rows
      (113.81%–116.22% of ref on the mock, all 7 rows), not the 112–122% band typed in SPEC §4 F6; the caption says
      so (review R5-12; contract rule "no hand-typed numbers").
  - **Module additions** (no behaviour deviation): `structures` also has `_schema.py` (constants, unit texts,
    typed exceptions), `bridge.py` (the Book path) and `fixtures.py` (tickets, mock and pricer builders, mirroring
    `data/fixtures/defined_outcome_tickets.json`); the §2.4 `StructureTerms` is `BufferCapTerms` / `SetStructure`.

**Phase 5 — Model-free variance, Merton-73, BS-73 corporate.**
- MC path engine: GBM/ABM with explicit μ, a Merton jump path simulator, Brownian-bridge barrier.
- `measures` MFIV extension: F input, bid/ask filters, per-strike contributions, separate truncation and discretization diagnostics, wing extrapolation `none` by default.
- `varswaps`: notional; realized (A/N_exp, disruption policy = A/N with a flag); fair-strike wrapper with a ×1e4 adapter and basis reconciliation; MTM; hedging sim with μ, financing and an optional cost input; jump-bias diagnostic; American-chain guard.
- `diagnostics` B1–B21 + `BoundsReport` (carry-aware, dividend-adjusted American bracket, normal-model mode, MC SE bands).
- `price_generalized(DF, T_eff)`: Greeks w.r.t. DF and T_eff in extras, flat-equivalent standard Greeks.
- `perpetuals` (put with optional q via a generalized γ root, tagged [X]), `barriers` (b=0 branch, b>1 error), `exercise` router (checked before every ex-date). FDM/CRR expose the exercise boundary in diagnostics.
- `structural` (E, D, discount = BS_put(V,F), spread; coupon refusal) and `warrants`.
- BS-73 Figure 1 and hedging sim; Merton-73 figures.
- **Done (2026-11-24, v0.6.0).** Build contract archived as `docs/contracts/phase5_contract.md`; rows TR-P5-* in
  `docs/TRACEABILITY.md`; conventions in `docs/conventions.md` §10; data-gated runbook
  `docs/runbooks/phase5_data_gated.md` (CBOE VIX worked example, Algorithm E on a fund chain, the battery on live
  snapshots); `docs/variance-swaps-reference.md` (VS.C17); open owner questions in the CHANGELOG v0.6.0 entry.
  Representative results (independent oracle `tests/_p5_oracle.py`, 60-digit references, the pre-Phase-5 code): MFIV
  strips equal the oracle CBOE strip to ≤ 2.2e-16 relative, and the legacy `model_free_implied_variance` matches the
  pre-Phase-5 code (b47adc6) on its old 1-D inputs to ≤ 6.7e-16 relative over 150 random cases (review R1) and
  reproduces the pinned default value to 0 ulp on numpy 2.x and 1 ulp on 1.26; the variance-swap worked example
  (realized 504.0378029962 var pts, payoff 260,094.507491, MTM 186,250 / 181,651.471115, inception vega 95,122.94 per
  vol pt); Eq. 52 and the [X] q-put within 3.9e-14 / 1.5e-13 of 60-digit references; CRR-5000 at τ = 100 y −0.042%
  from Eq. 52 (ME-02 asks 0.1%); structural values within 2e-15 of the oracle, with \|E + D − V\| ≤ 2.2e-16 of scale
  (review measurement of `structural_value`; ERRATA BS-25's 2.3e-16 is the wave-0 oracle route) and no negative
  discount, debt or spread on the 14,400-cell BS-25 grid; the bounds battery has zero false positives on 81
  independent BSM chains and 60 CRR American cells and catches every injected violation.
- **Deviations recorded at close-out** (contract §11; "§14 #n" is the Phase 5 contract's owner question n, listed in
  the CHANGELOG v0.6.0 entry):
  1. **Path engine in `models/paths.py` (V1),** not in `monte_carlo.py` as §2.2 planned: `merton.py` and
     `heston.py` import `monte_carlo` private helpers at module level, the `monte_carlo` argument heads are pinned,
     and the legacy `gbm_paths` stream feeds the Asian goldens. `monte_carlo.py`, `merton.py`, `heston.py` and
     `data/synthetic.py` are unchanged and `paths` imports none of them (§14 #1).
  2. **`data.synthetic.gbm_paths` is not delegated** to the new engine; a wiring test asserts that
     `paths.simulate_paths(model="gbm")` reproduces its draws for the same seed (V3).
  3. **`price_generalized`** delegates to `greeks.bsm` at flat equivalents (one owner of the math), keeps the spec's
     argument order `(S, K, discount_factor, total_variance, right, carry_factor)` with keyword-only `tau`, and
     its theta is the flat-equivalent constant-zero-rate roll (a curve-roll theta is deferred). Since the review it
     prices on the unit clock, so the price does not depend on `tau` (§14 #13).
  4. **Exercise-boundary diagnostics** are the keys `exercise_boundary_curve` / `boundary_at_valuation` (plus
     `boundary_note`) on binomial and FDM American runs, for single-option calls only, with no new engine keyword
     and bit-identical prices (M8).
  5. **`dlab.api` is unchanged:** the exercise router is a pure function; American Black-Scholes is not routed
     through it (§14 #16).
  6. **MFIV:** new functions (`mfiv_from_prices`, `mfiv_term_structure`, …) with one implementation; the legacy
     `model_free_implied_variance` delegates and returns a superset dict (every legacy key plus `result`). Two
     codes are appended to the status list: `forward_unavailable` and `truncation_unavailable` (V5).
  7. **The BS-73 discrete-hedge study** lives in `varswaps.hedging_sim` (`hedge_error_study`, on the one P3
     ledger, V14), not in `structural`.
  8. **The escrowed-dividend lattice** is the library function `exercise.escrowed_binomial_price` (M9);
     `binomial.price` gains no `dividends` mode (§14 #17).
  9. **VS Figure 5** (the Jensen gap under Heston) is deferred to Phase 7.
  10. **Barrier Greeks** are delta and gamma only (vega, theta, rho and epsilon are None).
  11. **Figure folders** are `docs/figures/variance_swaps/`, `merton1973/` and `bs1973/`.
  12. **ERRATA VS-15's default μ = r − q is overridden** by the explicit-drift rule (conventions §7): μ is required
      for every path model and hedging simulation (V2).
  13. **The spec's parity "data-quality gate"** (SPEC_variance_swaps §9, VS.C06) ships as `parity_gate="flag"` by
      default: breaches are reported and nothing is removed; `"drop"` and `"raise"` exist (§14 #30).
  14. **Signature departures from the AGENTS functional head** for the perpetual, barrier, generalized, escrowed,
      Monte Carlo knock-out, structural and warrant pricers, each for a stated reason (contract §0.3 table, in
      conventions §10); no existing signature is reordered.
  15. **The hedge P&L gamma / allowance split is opt-in** (`option_hedge_sim(decompose=True)`, about 2× runtime)
      (§14 #35).
  16. **No minimum open-interest filter** (VS.C06): `OptionChainSnapshot` has no OI field (§14 #34).
  17. **BS v1 §3.5's payout-yield comparative static is deferred** ("larger dividends shift value from bondholders
      to stockholders"): a payout yield on firm assets needs a definition of equity with payouts (§14 #33).
  18. **Fix round: a Phase 3 module was edited.** Contract §12.1 froze `attribution/*`, but review finding
      R2-VS-01 traced the hedging study's bias at q ≠ 0 to `attribution.variance.hedged_pnl_ledger`, which booked
      the dividend on the short hedge at the step-start price S_i. The integrator moved it to the step-end price
      S_{i+1} (regression test first; CHANGELOG v0.6.0 "Changed behaviour"). Owner confirmation is pending.
  - **Module additions** (no behaviour deviation): `varswaps` has `conventions`, `notional`, `realized`,
    `fair_strike`, `mtm`, `hedging_sim` and `jumps`; `structural` has `bs1973` and `warrants`; `diagnostics` is a
    package whose `rational_bounds.py` holds the frozen legacy report and the battery; `exercise` also holds
    `FreeBoundaryConditions`. Builder interpretations (status codes, flags, appended keyword-only arguments,
    tolerances) are listed in the CHANGELOG v0.6.0 entry and the module docstrings.

**Phase 6 — P-measure volatility.**
- `econometrics` (OLS/HAC, ADF/KPSS/LB/ARCH-LM reusing `_engle_granger`, covariance, GARCH BIC spec search).
- `distributions` (laws with κ⁻ = E[z²1(z<0)]; law pricer with x_max on the e^x-weighted tail; smiles; truncated-t at ±10 sd).
- `volforecast` (ARCH/GARCH/GJR/EWMA QMLE with backcast init; rolling-origin QLIKE/MZ/DM; total-variance bridge; VRP monitor with a `PForecastProvider` stub).
- `roughvol` Phases 1–3 on synthetic data: betainc kernel buckets, K=1000-day truncation renormalized under short history, forecast target = integrated variance over (t, t+Δ], bias closed loop with steps_per_day > 1, documented RV-noise bias.
- `greeks.surfaces` (τ_min clamp in ACT/365F minutes) and `shadow` (trailing spot-vol β); `structures.QuoteLadder` (PCHIP + dense convexity check; deep leg priced by parity).
- **Done (2026-11-26, v0.7.0).** Build contract archived as `docs/contracts/phase6_contract.md`; rows TR-P6-* in
  `docs/TRACEABILITY.md`; conventions in `docs/conventions.md` §11; data-gated runbook
  `docs/runbooks/phase6_data_gated.md` (RFSV on real RV, the GARCH BIC heatmap on S&P 500, VRP history, the `[stats]`
  oracle environment); figures and text outputs in `docs/figures/{distributions,volforecast,roughvol}/`; open owner
  questions in the CHANGELOG v0.7.0 entry. Representative results (independent oracle package `tests/_p6_oracle/`;
  statsmodels 0.15.0 and arch 9.0.0 as `[stats]` test oracles, 136 `stats_oracle` tests):
  - the statarb `_engle_granger` statistic is bit-identical after its delegation to the shared ADF kernel, and
    MacKinnon (1991) is confirmed as the source of its critical values;
  - the Poisson-normal mixture law prices within 1e-11·max(S, K) of the Merton series for σ_d down to 1e-12 and for
    δ = 0 (fix round R2-DIST-1);
  - the RFSV `"paper"` E12 correction is low by 1.75% / 0.91% / 0.51% at Δ 1 / 5 / 20 (RV-01, measured exactly);
  - the PCHIP quote ladder refuses every slope-breaching mock ladder and reports every failure (DO-20, DO-28);
  - the τ_min clamp keeps every surface cell finite and records each clamped cell.
- **Deviations recorded at close-out** (contract §12; "§15 #n" is the Phase 6 contract's owner question n, listed in
  the CHANGELOG v0.7.0 entry):
  1. **The rolling-origin evaluator is in `volforecast/evaluation.py`,** not in `base.py` as §1.5 planned. It is one
     harness with one owner; `base.py` holds `ForecastResult` and the protocols (VF1).
  2. **`econometrics/_result.py`** is a private module holding `StatTestResult`. It is not named `TestResult`, which
     pytest would try to collect.
  3. **There is no `_util/optim.py`,** although §2.2 lists it. The optimizer, the start grid and the Hessian /
     sandwich helpers are private to `volforecast/estimation.py`; P7 calibration may promote them (VF16, §15 #17).
  4. **The long-memory module is `roughvol/longmemory.py`,** not the spec's `diagnostics.py`, because
     `dlab.diagnostics` is a package (RF1).
  5. **QuoteLadder / LadderPricer are in `structures/ladder.py`** (QL1), not the spec's `marks.py` / `pricing.py`.
     There are two targeted Phase 4 edits (`roll.solve_plug`, `pricing.deep_leg_check`).
  6. **Track D figures D1–D4 ship in P6** (spec Track D Phase 1); D5 (CRR → BS) moves to P8 (DL9, §15 #10).
  7. **Regimes (GV.C05) and the G1 / G2 / V1–V4 figure rendering move to P8** (GS5). P6 asserts the GV-08
     magnitudes numerically.
  8. **The surfaces entry points** `option_surface`, `book_surface` and `structure_surface` replace the spec's
     `greek_surface(legs, mkt_grid, greek, axes, spec)`.
  9. **`PForecastProvider.forecast(asof, horizon_sessions) -> ForecastResult`** and `expected_total_variance`
     replace HP §5's `expected_realized_variance(asof, horizon_days) -> float` (VF12, §15 #6).
  10. **`law_price`,** with the functional signature, replaces the spec's `price_european(law, option, mkt,
      method="quad"|"cos")`. There is no COS pricer.
  11. **The QMLE runs on RMS-scaled data with SLSQP in natural parameters.** This replaces the spec's ×100 scaling
      and softplus / logistic L-BFGS-B (VF4, §15 #1).
  12. **The QLIKE / DM / MZ defaults follow ERRATA GV-24 … GV-26:** Patton QLIKE, DM uniform kernel + HLN, and the
      MZ GLS form for inference (§15 #3).
  13. **GARCH recovery acceptance uses Bonferroni bands,** and the `arch` comparisons are made at fixed parameters
      (GV-27).
  14. **Roughvol acceptance runs on daily-averaged proxies** (RV-16). E12 overflow gives NaN instead of the spec's
      clipping (RF10).
  15. **There is no Ledoit-Wolf / factor covariance** (EC9). MK.C04 forbids improvising one; P8 meanvar decides.
  16. **The HP.C15 P-scenario / VaR side is not in P6,** and the CHANGELOG v0.4.0 pointer is moved to P8. Its
      dependency, GARCH `simulate`, lands in P6 (§15 #15).
  17. **The ladder carries one sticky-strike label** (`"Q-model:quote_ladder_sticky_strike"`) at the pricer seam
      (QL5). Mixed price / Greek labels wait for P7 (§15 #14a).
  18. **RV.C09 covers the numpy side only** (`roughvol.adapters`). The pandas side already exists in `data.io`.
  19. **Catalog GV.C23's "τ basis = n/A" is superseded** (ERRATA GV-15). Pricing, carry and discounting stay on
      ACT/365F.
  20. **`forecast_value` takes a `ForecastResult` in the frozen signature's sigma slot** (§15 #26).
  21. **The dependency between statarb and econometrics is inverted.** The plan said "reusing statarb
      `_engle_granger`". Instead there is one ADF implementation, in econometrics, and statarb calls it
      (bit-identical; additive keys). statarb's own private OLS (`ols_hedge_ratio`, `rolling_ols`) moves to
      econometrics in the P8 statarb refactor (EC7, §15 #24).
  22. **Roughvol raises on NaN by default,** where the spec says "drop with a warning" (RF11).
  23. **Spec P14's σ_min = 1e-4 floor is not adopted** (GS8, ERRATA GV-18).
  24. **The paper look-ahead lives in `roughvol.backtest(lookahead="paper")`** and `RFSVProvider(lookahead="paper")`,
      not in the forecaster (RF7).
  25. **Items moved out of P6 now have a phase of record.** The build contract's draft cited "(plan Deferred)" for
      several of them, which was wrong.
      - The §4 Phase 8 bullets gain the renderings, regimes, D5, shadow Greeks in surfaces and R6, and the HP.C15
        P-scenario side.
      - The Phase 7 bullets gain smile surfaces (with `vol.surface`) and the other Phase 7 items of contract §14.
      - The Deferred list gains NIG / VG / GED / Kou / asymmetric Laplace, the COS pricer and `cf()`, and skew-t
        innovations.
  26. **Fix round: `law_price` θ, ρ, ε (and `rho_b`) are analytic.** They come from the node masses at fixed law
      shape, instead of contract §4.2's central differences. Review R2-DIST-2 found the fixed-step differences
      step-dependent at small s.
  27. **Fix round: a Phase 2 module was edited.** `greeks.bsm` (`price`, `greeks`, `black76`) refuses bool numeric
      inputs (the cross-area item from review R2-DIST-5). Phase 2 had documented bools as accepted. Other Phase 2–5
      engines still accept them (owner question O-1 in the CHANGELOG v0.7.0 entry).
  28. **Fix round: `_util.arrays` gains `as_real_array`,** the shared bool-refusing helper used by bsm and the law
      pricer.
  29. **Fix round: the R4 rolling-H performance guard takes the best of at most two runs** at the unchanged 20 s
      bound (review R4-01). Owner acceptance is pending (O-2).
  - **Module additions** (no behaviour deviation):
    - `volforecast` has `innovations`, `recursions`, `garch`, `ewma`, `estimation`, `evaluation`, `bridge`,
      `providers` and `vrp`.
    - `roughvol` has `fbm`, `rfsv`, `scaling`, `bias`, `adapters`, `forecast`, `benchmarks`, `evaluate` and
      `longmemory`.
    - `distributions` has `laws`, `pricing` and `smile`.

    Builder interpretations (status codes, flags, appended keyword-only arguments, tolerances) are listed in the
    CHANGELOG v0.7.0 entry and the module docstrings.

**Phase 7 — Q calibration & rates.**
- `vol.surface`; `calibration` harness (bounded LS in IV space, vega weights, LHS multistart, Jacobian SEs, per-slice default).
- Heston: `HestonParams`, vectorization over S/v0/τ with CF caching, four-way vega with unit labels, Forde-Jacquier long-T test, recalibration decomposition with non-tautological tests. Merton fit; SABR (α-fixed delta default, `rho_risk`/`nu_risk`).
- `rates.box_spreads` (continuous ACT/365F, flag rather than reject B ≥ D); vol-swap convexity (exact CIR Laplace benchmark); MC delta+gamma control variates with an SE ladder.
- From Phase 6 (contract §14, deviation 25): smile surfaces and Greek surfaces under smiles (with `vol.surface`); the skew-implied (sticky-delta / sticky-local-vol) spot-vol β (GV-30); multi-expiry (K, T) quote ladders and `CalibratedSurfaceAdapter`; Heston / Merton surface performance (CF caching); the `vol.implied_vol` R1 / D-inf conversion; mixed price / Greek labels at the structures PackagePricer seam (QL5). P7 ships the β helpers, per-contract IVs from `VolSurface.iv`, the one-expiry adapter and `heston.price_grid`; the rest moved to P8 (deviation 18 below).
- **Done (2026-11-30, v0.8.0).** Build contract archived as `docs/contracts/phase7_contract.md`; rows TR-P7-* in
  `docs/TRACEABILITY.md`; conventions in `docs/conventions.md` §12 (the §1 row "Box-spread / curve rates" is in force);
  data-gated runbook `docs/runbooks/phase7_data_gated.md` (real SPX / SPY surfaces and calibration, box feeds, curve
  loaders, the persistence schema draft); figures in `docs/figures/calibration/` (six) and
  `docs/figures/variance_swaps/vs_f5_jensen_gap.png` (VS Figure 5); open owner questions in the CHANGELOG v0.8.0 entry.
  Representative results (independent oracle package `tests/_p7_oracle/`: surface, calib, heston, sabr, rates, mc,
  varswap):
  - joint Heston fits over five expiries recover the HP §8 tolerances; single-slice five-parameter fits are reported
    weakly identified (corr(θ*, v0) ≈ −0.9999, ERRATA HP-30), so per-slice Heston frees (ξ, ρ, v0) only;
  - bug #15 is a real test: the sandwich SE(σ) of a single-expiry ITM price-space design is at least 2× that of a
    multi-expiry OTM IV-space design (ERRATA MS-34);
  - the exact CIR-Laplace vol-swap strike matches the Phase 7 goldens (K_vol 19.1621899526 / 17.5076365946 /
    15.8913407685 vol pts at ξ .4 / .8 / 1.2) and VS Figure 5 shows the Jensen gap with the Taylor-unreliable band;
  - SABR's α-fixed delta at K = F is 0.5720710 (the complex-step trap of the log form gives 0.5817065, MS-09
    clarification); the MC Δ / Δ+Γ control-variate SE ladder orders as ERRATA MS-38 states;
  - box rates are two-sided, flagged rather than rejected, and use each quote's own τ between its premium and
    payoff settlement instants (HP-10 clarification; fix round R4-1).
- **Deviations recorded at close-out** (contract §12; "§15 #n" is the Phase 7 contract's owner question n, listed in
  the CHANGELOG v0.8.0 entry):
  1. **`calibration/sabr.py` and `calibration/synthetic.py` are added;** §2.2 listed neither (SB1, CH12).
  2. **The CIR integrated-variance law is in `varswaps/convexity.py`,** not `models/heston.py`; its only P7 consumer
     is the vol-swap convexity (VC1, §15 #18).
  3. **The hedge control variates are in `models/paths.py`,** not `monte_carlo.py` (CV1; Phase 5 deviation V1).
  4. **`heston.price` is untouched;** vectorization and CF caching come through the new `heston.price_grid` (HE1, HE4,
     §15 #17).
  5. **Heston calibration defaults to joint** (`fit_heston`); §7's per-slice default is kept for the generic harness
     (FT1, ERRATA HP-30, §15 #1). §7 is amended accordingly.
  6. **Merton fits default to joint** (MASTER §7 Confirmed; §15 #2).
  7. **SABR is forward-based and `GreekVector.vega` is the Black vega** (SB2, SB7; §15 #11, #14).
  8. **Heston bounds follow HP §6 A4,** with MASTER §3.7 as the `HESTON_BOUNDS_EQUITY` preset (FT2, §15 #3).
  9. **The parity forward keeps OLS by default;** HP A3's ATM window is not adopted, spread-weighted WLS is opt-in
     (SF3, ERRATA HP-31, §15 #4).
  10. **Bug #15 is tested through the quote design** (SE ordering), never through a seeded "implausible" fit (FT7,
      ERRATA MS-34).
  11. **The Heston CF ↔ MC acceptance is redesigned:** CF = MC only where the Euler bias is far below the SE, the weak
      order elsewhere (HE9, ERRATA HP-32).
  12. **The recalibration decomposition has two buckets** (market, calibration); the three-bucket surface-moved mode
      is deferred (RC1, §15 #23).
  13. **`CalibratedSurfaceAdapter` covers one expiry** (RC3, §15 #33).
  14. **The capped variance swap is a pricing function only;** `mark_variance_swap` is unchanged and still NaN with
      `CAP_REASON` (VC6, §15 #19).
  15. **Spec file names map to repo modules:** HP's `heston_fit.py` → `calibration/heston.py`; `greeks/engine.py` →
      `heston.vega_report` + `attribution/recalibration.py`.
  16. **Signature departures from the AGENTS functional head** are recorded in the contract §0.3 table and
      conventions §12 (forward-based SABR, `price_grid(..., *, params)`, the box and calibration APIs).
  17. **Box τ runs between the caller's premium and payoff settlement instants** (both on `BoxQuote`); display
      conventions (ACT/360, BEY) go through `core.curves` only (BX2, HP.C14, §15 #21, #32).
  18. **Items moved out of P7 have a phase of record.** The Phase 8 bullets gain the SE-ladder chart, the Merton
      IV-smile figure, smile-aware Greek surfaces along the spot axis (sticky-moneyness), multi-expiry (K, T) ladders,
      mixed price / Greek labels at the PackagePricer seam, the three-bucket recalibration, capped-swap MTM wiring
      (VS.C13), swap vega into `exposure` (VS.C14), sticky-delta / sticky-moneyness wiring into `attribution`,
      `exposure` and `structures`, the `vol.implied_vol` R1 / D-inf conversion, the MS-31 fix in
      `monte_carlo.price`, the T-bill money-market BEY, HP.C15 P-scenario VaR, the HP Phase 4 report templates, Heston
      (1993) Table 1 and Figures 1–4, and `BSMarksPricer` forwarding `strike_range` to `solve_plug`. The Deferred list
      gains shifted SABR, SVI / SSVI surfaces, β < 1 SABR Monte Carlo, the Heston cross-call CF cache and frozen node
      sets, and robust losses (`soft_l1`) with IRLS / robust SEs (contract §14).
  19. **`FellerWarning` is emitted by fits only, never by pricing** (HP §9 G1, HP.C04 and MASTER §5 ask pricing to
      warn); `heston.price` is frozen and its diagnostics already carry the Feller flags (§15 #16).
  20. **The optimizer is `scipy.optimize.least_squares` (trf, bounds),** not MASTER §3.7 / MS.C28's `minimize`
      (L-BFGS-B or SLSQP): the residual-vector solver gives the Jacobian used for the SEs and the identifiability
      diagnostics. An implementation choice, not a math correction, so no ERRATA entry.
  21. **SABR is registered in neither `dlab.api._MODELS` nor `exposure.pricing.MODELS`** (MASTER §5 "single pricing
      contract"): its signature is forward-based and an exposure book needs `params["sigma"]` (§15 #14).

  The fix round adds eight:

  22. **SABR non-sticky gamma step** is h_F = min(1e-4·F, 1e-3·F·σ_B·√T), not contract SB6's fixed 1e-4·F (review
      R1-SS-05: the fixed step under-reads gamma at short expiries).
  23. **`alpha_from_atm` ends the increasing branch only at a local maximum** (review R1-SS-04; recorded as an ERRATA
      MS-35 review-round clarification).
  24. **`sabr_model(mode="free")` keeps a forward-free α box** ([1e-3·min σ_ATM, 10·max σ_ATM], exact for β = 1) and
      warns when σ_ATM·F^{1−β} falls outside it; `fit_smile` builds the contract's F-scaled box (review R1-SS-02; owner
      decision pending).
  25. **Quotes penalized at the solution are excluded** from the SEs, cond_n / SVD, the dof and the RMSEs (review
      R2-CAL-1; extends ERRATA HP-33's penalty rule). New warnings `no_residual_dof` and `not_converged`.
  26. **Box tier rules combine own-τ rates** across premium settlements (dealer-run and mid medians, firm best bid /
      ask by rate, crossing in rate terms), and crossed counts are per quote plus `crossed_pairs` (review R4-1, R4-2,
      R4-5; contract BX4 / BX5 wording).
  27. **`parity_weighting="wls_spread"` drops locked or NaN-spread pairs** (counted) instead of raising for the whole
      build (review R1-SS-03; SF2 "the sweep never raises").
  28. **`HestonParams.replace` refuses `measure=` and `lam=`;** relabelling goes through `to_p` / `from_p` (review
      R3-HMC-02).
  29. **The adapter labels a time-extrapolated τ `"Q-model:flat_wing"`** (review R4-4; RC3).
  - **Module additions** (no behaviour deviation): `dlab.calibration` has `least_squares`, `synthetic`, `heston`,
    `merton` and `sabr`; `dlab.rates` has `box_spreads`; `vol` gains `surface` and `sabr`; `varswaps` gains
    `convexity`; `attribution` gains `recalibration`; `viz` gains `calibration`.

    Builder interpretations (extra fields, status codes, tolerances, `BoxQuote.snapshot_tau`, the box `"none"` tier,
    the adapter's `iv_info`) are listed in the CHANGELOG v0.8.0 entry and the module docstrings.

**Phase 8 — Reference replications & research labs.**
- Bachelier (forward-space research API, discounted spot-space `api` route, explicit `sigma_n`, `allow_nonpositive_strike`, normal-vol scenario grid).
- Markowitz `meanvar` (scaled SLSQP + exact active-set oracle for small N, cond(Σ) warn at 1e10, returns panel optional for skewness).
- Heston-93 Table 1 and Figs 1–4 (adds a CF→density inversion utility).
- statarb `factors` (corr-PCA, Marchenko-Pastur) and `cointegration` (OU s-score).
- Track A synthetic identification lab (Bonferroni or FDR across buckets); Track D 21-node relationship graph; GREEKS figures G1 and V1–V4.
- From Phase 6 (contract §14, deviation 25): the G2 Helvia-trio rendering (GV.C04's acceptance) alongside G1 and V1–V4; regimes (GV.C05, G3 / G4 flip map); D5 (CRR → BS); shadow Greeks inside surfaces and the R6 shadow-gamma test; the HP.C15 P-scenario / VaR pipeline (P-shocks from `SimulatedGarch` / `RFSVPaths`); moving statarb's private OLS onto `econometrics.regression`.
- From Phase 7 (contract §14, deviation 18): the MASTER Phase 4 charts (variance-reduction SE-ladder chart, Merton IV-smile generation figure); the HP Phase 4 report templates (box deviation by tenor, VRP history); Heston (1993) Table 1 and Figures 1–4 with the CF → density inversion and CF cumulants (HP.C03, HP.C17). Owner-gated, default P8 (at Phase 8 G0 the documented defaults of owner questions q22 / q24 took effect: none of these is built in P8; status "owner-gated, pending"; post-plan backlog): sticky-delta / sticky-moneyness wiring into `attribution`, `exposure` and `structures`; smile-aware Greek surfaces along the spot axis; multi-expiry (K, T) quote ladders; mixed price / Greek labels at the PackagePricer seam (QL5); the three-bucket recalibration; capped-swap mid-life MTM (VS.C13) and swap vega into `exposure` (VS.C14); the `vol.implied_vol` R1 / D-inf conversion; the MS-31 fix in `monte_carlo.price`; the T-bill money-market BEY; `BSMarksPricer` forwarding `strike_range` to `solve_plug`; SABR registration in `dlab.api._MODELS` / `exposure.pricing.MODELS`; a `FellerWarning` from `heston.price`.
- **Done (2026-11-30, v0.9.0; the last plan phase).** Build contract archived as `docs/contracts/phase8_contract.md`;
  rows TR-P8-* in `docs/TRACEABILITY.md` (with the Phase 8 errata-coverage paragraph); conventions in
  `docs/conventions.md` §13; data-gated runbook `docs/runbooks/phase8_data_gated.md` (the G0 id map, the closure list,
  the q22 / q24 record, the PDFs needed); the GREEKS Phase 4 living docs `docs/higher-order-greeks.md`,
  `docs/distributions-lab.md`, `docs/volatility-forecasting.md` and `docs/greek-pnl-identification.md`; figures in
  `docs/figures/{bachelier1900, markowitz1952, heston1993, mc_lab, statarb, identification, greeks, risk}/` plus the
  `dg_*` / `vf_*` files in `distributions/` and `volforecast/`; open owner questions in the CHANGELOG v0.9.0 entry.
  Representative results (independent oracle package `tests/_p8_oracle/`: bachelier, meanvar, heston93, statarb,
  ident, greeks, dgraph, risk):
  - Bachelier (1900): every replicable "calculated" number reproduced to 6 dp (BA-26 baseline); the OTM tail is
    within 1e-12 relative of quadrature down to d = −37; the 1056-cell normal-IV lattice inverts in ≤ 7 Newton steps;
  - Markowitz (1952): on 40 seeded universes the SLSQP + polish corners and supports equal the exact enumeration
    (worst corner E error 1.2e-14·ptp μ); the E = max μ endpoint is analytic, (.5, .5, 0) on the tie universe (MK-25);
  - Heston (1993): Table 1 prices match the Lewis oracle; the densities integrate to 1 on a wide grid (HP-34); the
    caption anchors are sd(ln S_T/S_0) and BS prices at matched vol (HP-05 / HP-06);
  - statarb: the plain Marchenko-Pastur edge counts k = 3 on the planted N 100 / T 500 panel; Kalman β tracking RMSE
    0.0197 < rolling OLS 0.1043 < static 0.2314 on the synthetic drifting-β pair;
  - identification: in the linear spot-vol world (s = −0.8) the bucket gamma tracks the shadow gamma (corr 0.9994)
    rather than the BS gamma (0.8647), the R6 hypothesis in its exact setting (GV-05); Bonferroni power 0.857 at
    m = 15, δ = 4;
  - Track D graph: 21 nodes, 44 edges; all 28 continuous KS statements pass at Bonferroni m = 28, the limit edges
    decrease along k = 10 / 100 / 1000, and edge 39 is corrected to e^{−X/λ} (GV-31, GV-32).
- **Deviations recorded at close-out** (contract §12.2; "q n" is the Phase 8 contract's owner question n, listed in
  the CHANGELOG v0.9.0 entry):
  1. **Bachelier has two APIs:** `models.bachelier.price_forward` (undiscounted forward space, research) and `price`
     (discounted spot space, the frozen functional order with `sigma_n` in the σ slot) replace spec §5's
     `price(option, mkt, *, discounted)` (BA1).
  2. **The research package is `dlab.bachelier`,** and its estimator module is `estimation`, not `calibration` (no
     collision with `dlab.calibration`; q4).
  3. **The api route is K > 0, S ≥ 0 and refuses `Market.sigma`** (BA9; q2, q3). Negative strikes and forwards go
     through `models.bachelier` (`allow_nonpositive_strike=True` or forward space).
  4. **`meanvar` works on numpy arrays** (no pandas types); plots live in `viz/meanvar.py` (MV1).
  5. **The frontier endpoint E = max μ is analytic** (the GMV restricted to argmax μ, MK-25), and corners are located
     exactly from the affine piece x_S(E) = a + bE, not by D5 bisection (MV4).
  6. **No shrinkage:** MK.C04 stays deferred; a precomputed Σ enters through `MeanVarInputs.from_moments` (q10).
  7. **The Heston-93 utilities are appended to `models/heston.py`** with no public `cf()` (H93-1; q15).
  8. **statarb's OLS moved onto `econometrics`** and is not bit-identical; `econometrics.ols_multi` is added (SA1, SA2;
     q6, q7). The contract's "≤ 1e-12 relative drift" statement was corrected in the fix round (deviation 35).
  9. **Avellaneda-Lee specifics are labelled unverified presets** (`"al2010_unverified"`), never golden replications
     (SA3; q8).
  10. **Shadow Greek surfaces are new functions** (`option_shadow_surface`, `book_shadow_surface`), not keywords on
      the frozen surface functions (GR2).
  11. **D5 and the graph are in `viz/dgraph.py`, V1–V4 in `viz/volforecast.py`,** with new notebooks
      (`relationship_graph.py`, `volforecast_figures.py`) rather than edits of the Phase 6 ones (DG3, DG4).
  12. **Rendering is matplotlib only** (3-D axes for the Helvia trio, a hand-specified graph layout; no plotly or
      networkx; q20).
  13. **The VaR pipeline lives in `exposure/p_scenarios.py`,** with spot-only sticky-strike shocks and a required
      `financing` keyword (VR1, VR5, VR7; q17, q18).
  14. **The MASTER Phase 4 charts are in `viz/mc_lab.py`;** the HP box-deviation template is Phase 7's
      `cal_box_curve_data` (only the VRP-history template is new, in `viz/risk.py`).
  15. **No Phase 7 owner-gated item is built** (Phase 7 contract §14, recorded there as "Owner-gated, default P8").
      Under the owner's standing instruction the documented defaults of q22 and q24 took effect at G0 on 2026-11-30.
      The items stay "owner-gated, pending" in the post-plan backlog; they do not block the plan-complete mark.
  16. **`meanvar` refuses `data.ReturnSeries`** although §2.4 lists meanvar as a consumer; callers stack a (T, N)
      array of simple returns with `kind=` (MV2; q14).
  17. **`psd_policy="raise"` is the default for a supplied Σ,** not spec §7's proposed D3 `"clip_warn"` (which is
      opt-in with the `PSDRepair` record).
  18. **`regime_map` / `regime_timeline` drop the T slot** (a sessions axis), keeping the frozen relative order of the
      other arguments (q35).
  19. **VaR Taylor levels are the exposure engine's A and B.** Engine level A already includes ½Γ·dS² (it is Δ·dS +
      ½Γ·dS² + Θ·h with vol shocks at zero), and B adds charm·dS·h; there is no delta-only Taylor VaR. The contract's
      reading of A as "delta + theta" (§10.1, VR-G3) was wrong, and VR-G3 is tested as |A − full|, |B − full| ≤ 5e-3.
      Heston and other model-parameter rows are refused (joint (S, v) revaluation deferred; q32).
  20. **`n_factors` takes `n_assets` explicitly.**

  The build and the integration (G10) add nine:

  21. **`dlab.bachelier.first_passage` stays the submodule.** §12.1 listed the function among the package exports,
      but exporting it would rebind the submodule name (the §11 no-reexport rule); the function is
      `dlab.bachelier.first_passage.first_passage` (pinned in `infra/test_p8_imports.py`).
  22. **`PShockSample` carries its label as `distribution_measure`** plus a `measure` property, not a `measure` /
      `measures` field (accepted by name in `infra/test_p8_labels.py`).
  23. **`AttributionPanel.from_arrays` gains keyword-only `trading_time` / `trading_tau`** (sessions): a trading
      clock cannot be read from UTC timestamps without an exchange calendar; `build_pairs(clock="trading")` raises
      naming `clock` without them. `attribution/panel.py` `_PAIR_UNITS` gained three entries at G10 (units rule).
  24. **ID-G3 bands are set from the seed distribution** (2.5e-3 / 8e-3 / 2e-2 at 5 min / 1 h / 1 d, plus a
      higher-order-design check), because the contract's single-seed bands were low draws (ERRATA GV-12 review-round
      clarification). ID-G5 asserts the correlation thresholds and a median bucket error ≤ 5%, not a per-bucket 10%
      band.
  25. **`implied_normal_vol` brackets analytically** on σ_T ∈ [v√(2π), (v + |x|/2)√(2π)] (no geometric expansion, no
      upper cap) and adds the per-cell codes `"nan_input"` and `"overflow"`; the Jäckel (2017) initial guess is not
      used.
  26. **`RegimeTimeline` is labelled `"Q"`,** not the mixed ("Q", "P") of §0.5: no P input enters the timeline.
  27. **The edge-7 hypergeometric ladder uses N = 10·k** (100, 1000, 10000), as the contract's own DG-G4 table, the
      oracle and GV-32 do; the DG2 prose "N = 100·k" disagreed with them.
  28. **Three Heston-93 checks use the oracle's exact values,** not the contract's printed digits: H93-G3 (κ2
      contour stability < 1e-12, not 1e-15), H93-G8 (exact Gil-Pelaez tails), H93-G10 (sd·p at z = 0, not at the
      mode).
  29. **`rolling_s_score` reads the window (t − W, t] as rows t − W + 1 … t,** so the first valid row is W − 1.

  The fix round adds eight:

  30. **Identification R2 / R5 / R6 use the unfinanced residual** ΔV − ΔΔS − νΔσ − ΘΔt, not spec §3.7's
      y − νΔσ − ΘΔt, which counts the financing twice when r ≠ 0 (new ERRATA GV-35; review R4-IG-01). R3 excludes
      pairs with V0 ≤ 0 or a non-finite y/V0 (counted) and keeps the contract-literal y (R4-IG-02).
  31. **`implied_normal_vol` refines BA7:** the ATM closed form also needs |F − K| ≤ 1e-14·v·√(2π) (ERRATA BA-18
      review-round clarification), and an ITM time value ≤ 4·eps·|p/DF| is `"at_lower_bound"` (R1-BA-01, R1-BA-03).
  32. **`hedging_illustration` uses exact futures tailing** e^{−r(T − t_{k+1})}·Φ(d_k) (R1-BA-02).
  33. **`var_report` checks the fit origin against `snapshot.as_of`** (new reason `"fit_after_asof"`) and computes
      later Taylor levels from a 5-shock probe of the engine's quadratic, with a full-revaluation fallback (R3-HV-01,
      R3-HV-04).
  34. **`meanvar` polishes on singular supports** by support reduction and measures KKT residuals net of the rounding
      bound 8(N + 2)·eps·max(|Σ||x|); the > 12-tie endpoint is KKT-gated (R2-1, R2-2).
  35. **`ols_hedge_ratio` centres y and x before the QR** and `half_life` uses log1p of the centred slope: both are
      closer to exact arithmetic than the legacy lstsq; the "≤ 1e-12 relative drift" statement is withdrawn (R2-4).
  36. **The api Bachelier route whitelists its keywords** (`higher_order`, `allow_nonpositive_strike`); any other
      raises ValueError naming it (R1-BA-04).
  37. **The notebook quick runs stay non-slow** (contract FG2) although they take 10–28 s against the §13.4 5 s rule;
      the reviewer's slow marking (R5-DG-04) was reverted for consistency (owner question O-1 in the CHANGELOG).
  - **Module additions** (no behaviour deviation): `dlab.meanvar` (`types`, `estimators`, `portfolio`, `solvers`,
    `frontier`, `analytic`, `geometry`); `dlab.bachelier` (`primes`, `first_passage`, `strategies`, `estimation`,
    `carry`, `bridge`, `replication`); `models.bachelier`; `statarb` gains `factors`, `cointegration`; `attribution`
    gains `panel`, `identification`, `synthetic`; `greeks` gains `regimes`; `distributions` gains `catalog`,
    `relationships`, `sampling`; `exposure` gains `p_scenarios`; `viz` gains `bachelier`, `meanvar`, `heston93`,
    `mc_lab`, `statarb`, `identification`, `greeks`, `dgraph`, `volforecast`, `risk`.

    Builder interpretations (additive fields, status codes, extra public constants, tolerances) are listed in the
    CHANGELOG v0.9.0 entry and the module docstrings.

**Deferred / data-gated (documented with skipped tests and runbooks, not built):**
- Real-data work (Phase 6 items in `docs/runbooks/phase6_data_gated.md`; Phase 7 items in `docs/runbooks/phase7_data_gated.md`): RFSV on real RV, P-ratio tables, GARCH BIC heatmap, attribution A7 / A8 and the historical backtest, VRP history, Ticket-B reconciliation, CBOE VIX strip fixture, real SPX / SPY chain surfaces and calibration, box feeds (quoted spread book, complex order book, box index, dealer runs) and live adapters, Treasury CMT / OIS / SOFR curve loaders, HP-15 magnitudes, Hagan (2002) market figures, the CodeArmo SPX Merton replication.
- Application layer: SQL/Flask persistence (`calib_params`, `box_rates`: P7 ships `to_record()` and the schema draft in the Phase 7 runbook), nightly batches, live box-feed adapters.
- Model extensions: BjS-2002, QE, Bates, Kou, LSM, PSOR (+ linearity BC), local-vol FDM (Hagan figures), EGARCH/APARCH/DCC, Duan / Heston-Nandi; from Phase 6: NIG / VG / GED / Kou / asymmetric Laplace innovation laws, the COS pricer and `cf()`, skew-t innovations, ARMA mean MLE, Ledoit-Wolf / factor covariance (unless P8 meanvar adopts one), rough Bergomi / rough Heston / leverage / hybrid scheme / Markovian lifts, discrete-BLUP kernel weights and a Table C.1 bias-corrected Ĥ; from Phase 7: shifted SABR (MS.C27), parametric arbitrage-free surfaces (SVI / SSVI / eSSVI), Dupire local vol, arbitrage-free SABR (Hagan et al. 2014 PDE), Obloj's refinement, normal-vol SABR, the β < 1 SABR SDE Monte Carlo benchmark, Broadie-Kaya exact Heston paths, discrete-dividend Heston carry, de-Americanization of American chains, robust losses (`soft_l1`) with IRLS / robust SEs, the discrete-monitoring Var(σ²_R) term inside `vol_swap_strike` (VS-08 / VS-24), Tikhonov regularization toward a prior parameter set, analytic CF parameter gradients, Heston frozen node sets and a cross-call CF cache.
- Other: Johansen; statarb backtest harness (costs, borrow, lag, capacity, rolling cointegration gate); Markowitz long/short, costs and rebalancing (outside spec scope); structural (E, σ_E) → (V, σ_V) inversion (Merton-1974 landing zone); second funding curve P′; Merton up/rebate barriers; 0DTE module.
- From Phase 8 (contract §14; together with the lists above this is the post-plan backlog):
  - data-gated (`docs/runbooks/phase8_data_gated.md`): the 1894–1898 Rente observed columns and the 16.13 / translator checks (U8), Bachelier proxy calibration data and desk adapters, Markowitz real-data universes, the Avellaneda-Lee equity cross-section and AL result replication, GV.C12 (A8 "challenge a strategy"), V5 VRP by maturity, real-data VaR backtests (Kupiec / Christoffersen) and historical / filtered-historical scenarios, Image 2 exact replication, the S6 tables (U4), clean-paper Heston-93 checks, the CodeArmo Merton example;
  - extensions: MK.C04 Ledoit-Wolf / factor covariance (not adopted), MK.C14 Markowitz long / short, box bounds and comparison allocators, the Markowitz (1956) CLA, Markowitz optional Figs 4 / 5, a public Heston `cf()` / COS, joint (S_T, v_T) Heston VaR revaluation, a history-conditioned RFSV generator, RFSV leverage, joint multi-asset P generators and multi-underlying VaR, a P-variance → IV `vol_map`, Choi / Le Floc'h normal-IV fast paths, a shared `dlab/barriers` module and Bachelier barrier pricing, Bachelier on stat-arb spreads, Kalman Q / R MLE and the `allow_lookahead` smoother, a 2SLS weak-instrument warning, interactive (plotly) surfaces, a clickable relationship graph and the GREEKS Phase 4 Flask endpoints, MASTER §4 item 2 SV sample-path sketches;
  - owner-gated, pending (q22 / q24 defaults in force): every Phase 7 owner-gated item in the Phase 8 bullets above, plus the TR-P7-38 display keys for `parallel_var` / `parallel_vol`.

---

## 5. Validation strategy
1. **Tiers:**
   - T0 model-free invariants
   - T1 analytic and limiting cases
   - T2 cross-method (CF ↔ MC ↔ PDE ↔ lattice ↔ Lewis)
   - T3 golden values, each labelled *exact* or *approximate* replication
   - T4 synthetic known-outcome recovery
2. **Tolerances:**
   - Never exact float equality (`approx(rel=1e-12)`).
   - Mixed `atol + rtol·|x|` with scale floors (e.g. 1e-8·S).
   - FD Greeks use central differences.
   - MC uses independent fixed seeds per cell with a Bonferroni z threshold (≈4 for 100 cells) or a single χ² test.
   - Convergence is tested as order (log-log slope), not as a one-sided bias.
   - Fixtures come from closed forms, KKT solutions or independent implementations — never from the code under test.
3. **Point-in-time hygiene** for any simulation, forecast or backtest:
   - Rolling origin (training targets ≤ origin); trailing β, H, ν and variance init.
   - Explicit timestamp alignment of marks and moves (default EOD 16:00 ET close-to-close).
   - Explicit P-drift μ; financing and carry booked.
   - Transaction costs are a declared input (default 0, flagged in output); survivorship is noted on any universe.
   - Paper-literal look-ahead is allowed only under `lookahead="paper"` for replication.
4. **Phase exit:** all tiers green, traceability rows complete, CHANGELOG and docs updated, figures regenerated.

## 6. Traceability
`docs/TRACEABILITY.md` has one row per item: `Spec §/Eq. → ERRATA id → dlab function → test id → output (figure/fixture) → tag`.
Docstrings carry a `Sources:` line. `tools/trace_check.py` imports every listed function and checks every test id is collected. Spec-internal phases are mapped to plan phases in the same file.

## 7. Open questions (non-blocking; defaults the implementation will use unless changed)
| Question | Default |
|---|---|
| Attribution frequency, close time and intra-period events | EOD close-to-close; positions held at both t0 and t1 get Taylor/revaluation; new, closed, rolled and expired positions go to separate buckets valued at trade/expiry prices; corporate actions out of scope |
| Attribution reporting hierarchy (cash, fees, financing, NAV share) | fund-level rollup with an explicit "financing/cash" line; fees deferred until the schema exists |
| Vol-move convention / FLEX Greeks | sticky-strike, BS per-contract IV; Level B at t0 Greeks with a Shapley cross-check |
| β_underlying source, borrow costs | user-supplied input labelled P with provenance; borrow cost as a q-adjustment input (default 0) |
| Discrete dividends for SPY | continuous q until a dividend source exists; `DividendSchedule` type ready |
| GARCH: own QMLE vs `arch` | own QMLE; `arch` as a test oracle; external GARCH repo wrapped as a `PForecastProvider` only if supplied |
| RFSV kernel truncation vs 500-day burn-in | K = 1000 days, renormalized under short history, documented penalty |
| Markowitz solver | SLSQP (normalized Σ, ftol 1e-12) + active-set oracle; cvxpy optional. Adopted at P8: SLSQP with analytic Jacobians, an active-set KKT polish and a KKT gate (relative stationarity 1e-4; never a success that fails KKT); exact enumeration for N ≤ 12 (`method="active_set"`); the E = max μ endpoint analytic (MK-25); `method="cvxpy"` optional and skip-tested |
| Heston calibration scope / snap times | harness (`calibration.calibrate`): per-slice default, joint optional. Amended at P7: joint default for `fit_heston`; per-slice fits free (ξ, ρ, v0) with κ*, θ* fixed (ERRATA HP-30). Snapshot time recorded in `OptionChainSnapshot.asof` |
| Bachelier Greek space | research: undiscounted forward space; `api`: discounted spot space; `vega_kind="normal_sigma"`. Adopted at P8 as stated (`models.bachelier.price_forward` / `price`; `dlab.price(..., model="bachelier", sigma_n=...)`; label `"Q-model:bachelier"`) |
| Real data needed (blocks deferred items only) | first request: SPY/SPX EOD chain with bid/ask, SPY 5-minute RV, Treasury/SOFR curve. Also PDFs for BS-73, Bachelier, Heston-93 and GJR-14 to close the unverifiable items; holiday calendar source |

## 8. Verification (end-to-end)
- Setup: `python -m venv .venv`, `.venv\Scripts\pip install -e .[test]`, then `.venv\Scripts\python -m pytest -q` (slow tests marked).
- Traceability: `python tools/trace_check.py`, and `pytest --collect-only -q` counts match TRACEABILITY.
- Phase 3 demo: `notebooks/greek_pnl_attribution.py` regenerates figures and prints the infographic table (58).
- Phase 4 demo: `notebooks/defined_outcome.py` prints T1/T2/F1/F2 anchors (Heston 13.8086%) and writes F1–F7 to `docs/figures/defined_outcome/`.
- Phase 5 demos: `notebooks/variance_swaps.py` (worked example, F1–F4), `notebooks/merton1973.py` (F1–F4) and `notebooks/bs1973.py` (Figure 1, hedging illustration, convergence study) write `docs/figures/variance_swaps/`, `docs/figures/merton1973/` and `docs/figures/bs1973/`.
- Phase 6 demos: `notebooks/distributions_lab.py` (D1–D4), `notebooks/volforecast_lab.py` (GARCH / EWMA fits, the rolling-origin evaluation, the bridge and the VRP on synthetic data; text output) and `notebooks/rough_volatility.py` (the synthetic RFSV figure suite and P tables) write `docs/figures/distributions/`, `docs/figures/volforecast/` and `docs/figures/roughvol/`.
- Phase 7 demos: `notebooks/q_calibration.py` (SABR fit and density, the four SABR deltas, the Merton fit, Heston identifiability per slice vs joint, the bug-#15 SE comparison, the synthetic box curve) writes six figures to `docs/figures/calibration/`; `notebooks/variance_swaps.py` adds VS Figure 5 (`vs_f5_jensen_gap.png`, the Jensen gap under Heston).
- Phase 8 demos (each honours `DLAB_FIGURE_DIR`; the quick mode is the non-slow smoke run, the full run is the `slow`
  notebook test):
  - `notebooks/bachelier1900.py` → `docs/figures/bachelier1900/` (12 figures; `DLAB_BACHELIER1900_QUICK=1`);
  - `notebooks/markowitz1952.py` → `docs/figures/markowitz1952/` (5; `MARKOWITZ1952_QUICK=1`);
  - `notebooks/heston1993.py` → `docs/figures/heston1993/` (Figs 1–4; `DLAB_HESTON1993_QUICK=1`);
  - `notebooks/master_charts.py` → `docs/figures/mc_lab/` (SE ladder, Merton IV smile; `DLAB_MASTER_CHARTS_QUICK=1`);
  - `notebooks/statarb_lab.py` → `docs/figures/statarb/` (5, with the Kalman-vs-OLS β tracking demo; `STATARB_QUICK=1`);
  - `notebooks/identification_lab.py` → `docs/figures/identification/` (5; `DLAB_IDENTIFICATION_LAB_QUICK=1`);
  - `notebooks/greeks_labs.py` → `docs/figures/greeks/` (G1–G4 and shadow, 9; `DLAB_GREEKS_LABS_QUICK=1`);
  - `notebooks/relationship_graph.py` → `docs/figures/distributions/dg_*.png` (graph, D5, Track D dashboard;
    `DLAB_RELATIONSHIP_GRAPH_QUICK=1`);
  - `notebooks/volforecast_figures.py` → `docs/figures/volforecast/vf_*.png` (V1–V4, Track V dashboard;
    `DLAB_VOLFORECAST_FIGURES_QUICK=1`);
  - `notebooks/risk_lab.py` → `docs/figures/risk/` (GARCH / RFSV / Heston VaR fans, VRP-history template;
    `RISK_LAB_QUICK=1`).

  Smoke example (cmd): `set DLAB_BACHELIER1900_QUICK=1 && set DLAB_FIGURE_DIR=<scratch> && .venv\Scripts\python
  notebooks\bachelier1900.py`.
