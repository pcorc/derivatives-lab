# derivatives-lab (`dlab`): project summary and hand-off brief

> **Read this first if you are an AI assistant picking up this project.**
>
> **Your role.** You are the next engineer on `derivatives-lab`. It is a Python research and desk-tooling library for
> derivatives pricing, risk, volatility modelling and classic-paper replication. The specification-integration plan is
> **complete**: eight phases, released as v0.9.0.
>
> **Your next task: visualization.** Turn the library's results into rich, interactive visual analytics: graphs,
> charts, tables, and performance and risk statistics. Start by making the existing tour notebook
> `notebooks/dlab_tour.ipynb` dynamic (parameter widgets, live recomputation, linked charts). The full brief is in
> Part D.
>
> **How to use this document.**
> - Part A gives the architecture and the binding conventions.
> - Part B gives the development process and its guarantees.
> - Part C describes every phase and sub-phase: purpose, modules, mathematics, validation and limitations.
> - Part D is your task brief: requirements, constraints and acceptance criteria.
>
> The audience is assumed to hold a PhD in quantitative finance. The notation is standard: $S$ spot, $K$ strike,
> $\tau$ or $T$ time to expiry in ACT/365F years, $r$ continuously compounded rate, $q$ dividend yield, $\sigma$
> lognormal vol, $\sigma_N$ normal vol, $F = S e^{(r-q)\tau}$, $DF = e^{-r\tau}$.
>
> **Ground rules that carry over** (Part A has the detail):
> - Never edit `specs/SPEC_*.md`. `specs/ERRATA.md` is append-only.
> - Write tests first. Golden values come from independent oracles, never from the code under test.
> - Core dependencies are numpy + scipy only. Plotting lives only in `dlab/viz/` and `notebooks/`.
> - Never write user names or absolute local paths into committed files.

---

## Part A. What the library is, and how it is organised

### A.1 Scope in one paragraph

`dlab` started as a small option-pricing package (v0.1.0) with these pieces:
- seven pricing families: Black–Scholes(–Merton), CRR/Leisen–Reimer binomial, Crank–Nicolson finite differences,
  Barone-Adesi–Whaley and Bjerksund–Stensland American approximations, Merton jump-diffusion, Heston, and Monte Carlo;
- implied vol;
- a Merton-1973 bounds checker;
- a P-vs-Q measure module;
- a hedge-ratio ladder.

Twelve research specifications (`specs/`, about 600 KB, derived from research conversations) were then integrated
under an approved plan (`IMPLEMENTATION_PLAN.md`), one phase at a time. The library now covers:
- production-grade pricing and Greeks (up to third order, any model, with unit-safe display);
- book-level exposure aggregation and Greek P&L attribution (Taylor, full revaluation, step-wise, Shapley, γ–θ);
- a defined-outcome (buffer ETF) structuring engine;
- model-free variance, variance swaps and Merton-73 exotic closed forms;
- Black–Scholes-73 corporate liabilities;
- P-measure econometrics: OLS/HAC/cluster, unit-root and serial-correlation tests, GARCH-family QMLE, rolling-origin
  forecast evaluation, VRP, and rough volatility (RFSV);
- non-Gaussian law pricing;
- Q-measure calibration: implied-vol surfaces, Heston, Merton, SABR;
- box-spread rate curves, vol-swap convexity and Monte Carlo control variates;
- replications of Bachelier (1900), Markowitz (1952), Heston (1993) and Avellaneda–Lee stat-arb;
- a Greek-identification lab and a P-scenario VaR/ES pipeline.

### A.2 Package layout (`src/dlab/`)

| Package / module | Role | Phase(s) |
|---|---|---|
| `_util/` | compat (`trapezoid`, `require_extra`), array helpers (`maybe_scalar`, `as_float_array`, `as_real_array`), validation, optimisation helpers | 0–2, 6 |
| `core/` | `instruments` (Option, Position, Equity, Instrument protocol), `market` (Market), `result` (PricingResult, GreekVector with higher-order fields, `vega_kind`, `measure`, `model_id`), `daycount` (ACT/365F, business days, sessions, total-variance matching), `curves` (DiscountCurve, VarianceSpec, DividendSchedule) | 0–3 |
| `data/` | schemas (OptionChainSnapshot, PriceSeries/ReturnSeries, RVSeries, BookRow), synthetic generators, `io` (the only pandas adapter) | 2+ |
| `models/` | black_scholes (+ black76, `price_generalized`), binomial, finite_difference, approximations (BAW, BjS), merton, heston (+ HestonParams, price_grid, paths, Heston-93 utilities), monte_carlo, paths (GBM/ABM/jump path engine, bridge, control variates), perpetuals, barriers, exercise, bachelier | 1–8 |
| `greeks/` | `bsm` (closed-form generalized-BSM Greeks to 3rd order), `numerical` (model-agnostic FD Greeks), `units` (ConventionSet, display Greeks), `surfaces`, `shadow`, `regimes` | 2, 6, 8 |
| `vol/` | `implied` (vectorized lognormal IV, `implied_normal_vol`), `surface` (arbitrage-checked IV surface), `sabr` | 1, 7, 8 |
| `exposure/` | aggregation, scenarios (spot×vol grids), translate (Ω, β), quality (parity residuals), `p_scenarios` (VaR/ES) | 3, 8 |
| `attribution/` | taylor, revaluation (full / step-wise / Shapley), variance (γ–θ), report, recalibration, panel / identification / synthetic | 3, 7, 8 |
| `structures/` | defined-outcome engine: definitions, marks (incl. CalibratedSurfaceAdapter), pricing, roll (cap solve), mark (NAV), sensitivity, scenarios, ladder (QuoteLadder / LadderPricer) | 4, 6, 7 |
| `diagnostics/` | rational-bounds battery B1–B21, BoundsReport, `check_chain` / `check_model` | 1, 5 |
| `measures.py` | P vs Q utilities, model-free implied variance (MFIV), VRP helpers | 0, 5 |
| `varswaps/` | conventions, notional, realized variance, fair strike, MTM, hedging simulation, jump bias, convexity (vol swaps) | 5, 7 |
| `structural/` | BS-73 corporate liabilities (equity/debt/spread), warrants | 5 |
| `econometrics/` | regression (OLS, HC/HAC/cluster, rolling, Wald, VIF, ols_multi), covariance (long-run, EWMA, PSD repair), timeseries_tests (ADF, MacKinnon, Engle–Granger, KPSS, Ljung–Box, ARCH-LM, ACF/YW), garch_spec | 6, 8 |
| `distributions/` | standardized laws (Normal, Laplace, Student-t, truncated-t, Poisson-Normal mixture, …), law pricer, smiles, relationship catalog / graph / sampling | 6, 8 |
| `volforecast/` | base protocols (ForecastResult, PForecastProvider), innovations, GARCH/GJR/EWMA, QMLE estimation, evaluation (losses, DM, MZ, rolling origin), bridge, providers, VRP | 6 |
| `roughvol/` | fBM, RFSV simulation, scaling estimation, bias, adapters, kernel forecasts, benchmarks, evaluate/backtest, long memory | 6 |
| `calibration/` | least_squares harness, synthetic, heston, merton, sabr | 7 |
| `rates/` | box_spreads (implied rates and curves) | 7 |
| `bachelier/` | 1900 lab: primes, first passage, strategies, estimation, carry, normal↔lognormal bridge, replication | 8 |
| `meanvar/` | Markowitz: types, estimators, portfolio, solvers (SLSQP + active-set), frontier, analytic, geometry | 8 |
| `statarb/` | hedge_ratios (OLS/Kalman, Engle–Granger), factors (PCA, Marchenko–Pastur), cointegration (OU s-score) | 1, 6, 8 |
| `viz/` | lazy-matplotlib figure builders, one module per domain (`*_data` functions return plain data; plotting is separate) | 3–8 |
| `api.py` | `dlab.price(option, market, model=..., **params)` dispatcher across models (Bachelier route added in P8) | 1, 8 |

**Repository furniture.**
- `notebooks/`: one `# %%` script per research area, which writes figures to `docs/figures/<area>/`, plus the
  executed tour notebook `dlab_tour.ipynb`.
- `docs/`:
  - `conventions.md` (§1–§13);
  - `TRACEABILITY.md` (spec § → ERRATA id → function → test id → output, checked by `tools/trace_check.py`);
  - `contracts/phase2..8_contract.md`, the archived binding interface contracts;
  - `runbooks/`, the data-gated items;
  - `audits/`;
  - `papers/`, paper reviews;
  - living docs: `higher-order-greeks.md`, `distributions-lab.md`, `volatility-forecasting.md`,
    `greek-pnl-identification.md`, `variance-swaps-reference.md`.
- `specs/`: the 12 specifications (immutable) and `specs/ERRATA.md` (321 numbered entries with numeric evidence).
- `automation/`: a hand-off protocol for unattended cloud continuation (STATUS: COMPLETE).

### A.3 Binding conventions (all phases)

These are enforced by tests wherever possible. `docs/conventions.md` is authoritative.

- **Frozen functional signature.** `(S, K, T, r, sigma, q=0.0, right="call", [style], <kwargs>, greeks=False)`.
  Never reorder. Randomness comes in through `seed=`, which takes an int or a `Generator`.
- **Greeks are raw calculus.**
  - θ = ∂V/∂t per calendar year.
  - Vega is per 1.00 of σ.
  - ρ is q-fixed, with ε = ∂V/∂q and `rho_b` = −τV in extras.
  - Display scaling (θ ÷365 by default per owner decision D5, vol points, bp, dollar gamma
    $\tfrac12\Gamma(0.01S)^2 nM$) happens **only** in `dlab.greeks.units`.
  - Every sensitivity declares its kind. `vega_kind` ∈ {`sigma`, `sqrt_v0`, `normal_sigma`}, and aggregation refuses
    to mix kinds.
- **Measure labels on every result.** `Q`, `Q-model:<id>`, `Q-model-free`, `P`, `P-forecast:<model>`, `traded`. P and
  Q quantities are never silently mixed. Forecast/implied comparisons are done on **total variance** (ERRATA GV-3,
  HP-21).
- **Shapes (R1).** A scalar input gives a Python float. An array input gives an ndarray with the broadcast shape.
  Shape (1,) stays (1,).
- **No silent failure.**
  - Invalid input raises `ValueError` naming the argument: ±inf, negative σ or T, and bools where a number is
    required (Phase 6+ modules and `greeks.bsm`).
  - Unreachable numerics return NaN plus a diagnostic code, never a plausible wrong number.
  - A Dirac gamma (T→0 at the strike) returns NaN plus a warning (R2).
- **Reproducibility (R3).** `seed=DEFAULT_SEED=0` is recorded. `seed=None` draws fresh entropy, which is recorded and
  replayable.
- **Point-in-time by default.** Anything that simulates, forecasts or backtests uses only data available at the
  origin: rolling origins, trailing estimates, explicit P-drift μ, financing and costs as declared inputs. Paper-literal
  look-ahead exists only behind `lookahead="paper"` for replication.
- **Owner decisions.**

  | ID | Decision |
  |---|---|
  | D1 | Desk tooling first |
  | D2 | Dependency policy |
  | D3 | numpy ≥ 1.26 floor with a compat `trapezoid`; never `np.trapz`, `np.trapezoid` or `np.math` |
  | D4 | Layout |
  | D5 | θ display ÷365 |
  | D6 | Cap basis: strikes from the strike-setting level, cap reported against both levels |
  | D7 | Cash sleeve accrues $(1-m)S_0 e^{r_{sleeve} t}$ |
  | D8 | Specs immutable; corrections go to ERRATA |

- **Dependencies.**
  - Core is numpy + scipy.
  - Extras: `[plot]` matplotlib (only `viz/` and `notebooks/`), `[data]` pandas (only `data/io.py`), `[stats]`
    statsmodels/arch (test oracles only), `[opt]` cvxpy (optional meanvar backend), `[dev]`.
  - Jupyter (`notebook`, `ipykernel`, `nbclient`, `nbformat`) is installed in `.venv` for the tour notebook. It is not
    yet a declared extra.
- **Tests.**
  - Never exact float equality. Use mixed atol/rtol with scale floors.
  - Monte Carlo uses independent seeds and Bonferroni z-bands.
  - Convergence is tested as an order (log-log slope).
  - Mark tests slower than 5 s as `slow`.

## Part B. How it was built (process and guarantees)

Every phase ran the same pipeline. An AI-orchestrated multi-agent workflow carried it out, under the owner's standing
authorization to run back to back.

1. **Design.**
   - Parallel "reader" agents extracted every requirement from the specs, the ERRATA and the component catalog, and
     re-computed every golden number independently.
   - An architect wrote a binding interface contract: exact signatures, equations, labels, tolerances, a disjoint
     file-ownership partition, and gates.
   - Completeness and feasibility critics attacked it, and the architect revised it.
2. **Build.**
   - **G0 (lead).** Re-verify upstream APIs, assign new ERRATA ids with numeric evidence, add stubs and hygiene scans,
     record baselines.
   - **Oracle sub-gates.** Independent reference implementations go into `tests/_pN_oracle/`: numpy/scipy only, never
     importing dlab, with self-tests.
   - **Builders.** Up to nine work in parallel on disjoint files, in gated waves. Tests come first.
   - **G10 (lead integration).** Exports, plus import/label/contract/test-hygiene tests, regenerated figures, and both
     full suites.
3. **Review and fix.**
   - Five independent adversarial reviewers each recompute expected values on their own.
   - A fresh fixer per area writes a failing regression test first, then the fix.
   - An integrator handles cross-area items and re-runs both full suites.
4. **Close-out.** CHANGELOG, plan tracker and deviations, TRACEABILITY rows, a conventions section, README/ROADMAP, the
   archived contract, then an independent docs verifier.
5. **Commit and push.** The phase commit records both suite counts.

**Final state (v0.9.0, commit `dc42681`, on `master` and `spec-integration/auto`).**

| Environment | Passed | Skipped | Failed |
|---|---|---|---|
| numpy 2.5.5 / scipy 1.18.1 | 22,077 | 7 | 0 |
| numpy 1.26.4 / scipy 1.11.4 (floor) | 21,573 | 70 | 0 |

Both runs use `-W error::RuntimeWarning --strict-markers`. The skips are data-gated tests and missing optional extras on
the floor venv. `tools/trace_check.py` passes (252 implemented/partial rows). ERRATA holds 321 numbered entries.

### B.1 Phase map

| Phase | Version | Title | Headline content |
|---|---|---|---|
| 0 | — | Governance & hygiene | Plan, AGENTS.md, ERRATA, TRACEABILITY, conventions, compat layer, CI, test toolkit |
| 1 | 0.2.0 | Foundation correctness | 15 catalogued defects fixed with regression tests (Heston quadrature, BAW r→0, Kalman look-ahead, FDM BCs, …); vectorized implied vol |
| 2 | 0.3.0 | Greeks & data substrate | Closed-form Greeks to 3rd order, numerical Greeks, unit-safe display, day count, curves, data schemas, Black-76 |
| 3 | 0.4.0 | Exposure & attribution | Book aggregation, scenarios, Ω/β translation, Taylor/revaluation/Shapley/γ–θ attribution |
| 4 | 0.5.0 | Defined-outcome structures | Buffer/cap structuring engine, roll solve, NAV marking, sensitivities, invariant battery |
| 5 | 0.6.0 | Model-free variance, Merton-73, BS-73 corporate | MFIV, variance swaps, path engine, bounds battery, perpetual/barrier/exercise, structural credit, warrants |
| 6 | 0.7.0 | P-measure volatility | Econometrics, distributions & law pricer, GARCH-family forecasting & evaluation, VRP, rough vol, Greek surfaces, quote ladder |
| 7 | 0.8.0 | Q calibration & rates | IV surfaces, calibration harness, Heston/Merton/SABR fits, Heston engine extensions, recalibration P&L, box rates, vol-swap convexity, MC control variates |
| 8 | 0.9.0 | Reference replications & labs | Bachelier, Markowitz, Heston-93, stat-arb factors/OU, identification lab, Greek regimes, distributions graph, P-scenario VaR/ES |

## Part C. Phase-by-phase detail


### C.1 Phases 0–3: governance, foundation correctness, Greeks & data, exposure & attribution

Scope: the governance phase (0), the foundation-correctness phase (1, v0.2.0), the Greeks and data substrate (2,
v0.3.0) and the exposure and attribution engine (3, v0.4.0) of `IMPLEMENTATION_PLAN.md`. The plan has nine phases
(0–8) and the package is now at v0.9.0. Every name below was checked against `src/dlab/` on branch
`spec-integration/auto`. Numbers come from `CHANGELOG.md`, the archived build contracts
(`docs/contracts/phase2_contract.md`, `phase3_contract.md`), `docs/TRACEABILITY.md` and the module docstrings.
"ERRATA xx-nn" refers to `specs/ERRATA.md`, the register of verified errors in the twelve research specs under
`specs/`. Decision D8 says the specs themselves are never edited.

---

#### 0. Preamble

##### 0.1 The pre-existing v0.1.0 baseline (July 2026)

Before the spec-integration plan, `dlab` had shipped the original ROADMAP "Phase 1" (CHANGELOG entry of
2026-07-14, plus the P-vs-Q commit 70101d3 of 2026-07-18). It contained:

- **Seven pricing families**, all returning a `PricingResult` with opt-in Greeks (`greeks=False`):
  1. `models/black_scholes.py`: generalized BSM with carry $b=r-q$, broadcast-vectorized, analytic Greeks.
  2. `models/binomial.py`: CRR and Leisen–Reimer trees, European and American, chain-vectorized rollback, Greeks
     read off the tree.
  3. `models/monte_carlo.py`: exact terminal GBM sampling, antithetic variates (SE over pair averages), a
     terminal-spot control variate, arithmetic Asians with a geometric closed-form control variate, pathwise Δ and
     vega.
  4. `models/finite_difference.py`: log-space θ-scheme (Crank–Nicolson default with Rannacher start-up), a
     vol-aware domain, a banded multi-RHS solve across strikes, American projection.
  5. `models/approximations.py`: Barone-Adesi–Whaley and Bjerksund–Stensland (1993).
  6. `models/merton.py`: Merton (1976) jump-diffusion series with recursive Poisson weights, plus an exact-terminal
     MC cross-check.
  7. `models/heston.py`: a trap-free (Albrecher) characteristic function, priced by Gil-Pelaez $P_1/P_2$ with a
     fixed 160-node Gauss–Legendre rule on $(0,200]$. Delta is analytic, $e^{-q\tau}P_1$. "Vega" is
     $\partial V/\partial\sqrt{v_0}$, with $\{dv0, dtheta, dxi, drho, dkappa\}$ in `extras`. A full-truncation
     Euler MC is included.
- `vol/implied.py`: scalar Brent inversion.
- `diagnostics.py`: `rational_bounds_report`, a subset of the Merton (1973) Part I bounds.
- `measures.py`: Breeden–Litzenberger Q-density, lognormal P-density, fear ratio, CBOE-style model-free implied
  variance, the VRP with provenance, and the Heston Eq. 27 P↔Q transforms.
- `statarb/hedge_ratios.py`: OLS with Engle–Granger, rolling OLS, `KalmanHedgeRatio`, a quantile β via a pinball
  LP, TLS/Deming, 2SLS, OU half-life and `hedge_ratio_report`.
- `api.py`: the `dlab.price(option, market, model=...)` dispatcher.
- `core/`: `Option`, `Position`, `Market`, `GreekVector`, `PricingResult`.

The Stage-2 review that produced the plan ran 25 read-only agents. They did full reads of the specs, gap analysis
against the code, adversarial verification of the math (by derivation, MC, quadrature, mpmath and independent
implementations), a code audit and a cross-spec synthesis. The baseline it found (plan §1.1):

- **Tests:** 43 collected, 39 pass and 4 fail. `measures.py` called `np.trapezoid`, which needs numpy ≥ 2, but
  the declared floor was 1.26.
- **Documentation drift:** the docs claimed 36 tests, and DESIGN called the Heston pricer "Lewis" when it is
  Gil-Pelaez.
- **Duplication:** `_maybe_scalar` was copy-pasted in five modules.
- **Vectorization:** only BS broadcast every input. Every other pricer vectorized over K only, which violated
  DESIGN principle 2 for spot×vol scenario work.

Plan §1.2 then lists the defects with numeric evidence. They became the Phase 1 work list.

##### 0.2 Owner decisions that govern Phases 0–3

| Id | Decision |
|---|---|
| D1 | Desk tooling first (Greeks → exposure/attribution → defined-outcome engine), after foundations and bug fixes. |
| D2 | Core is numpy + scipy only. Optional extras load lazily: `[plot]` matplotlib, `[data]` pandas, `[stats]` statsmodels/arch (test oracles only), `[opt]` cvxpy. pandas never appears in compute modules. |
| D3 | Keep the `numpy>=1.26` floor and use a compat `trapezoid`. Work in a project `.venv` with `pip install -e .[test]`. |
| D4 | Commit `specs/` as-is. Tests live under `src/dlab/tests/`. Add `notebooks/`, `data/fixtures/` and `papers/` only when a phase needs them. |
| D5 | Time Greeks display per calendar day (÷365) by default; the raw library stays per-year calculus. ÷252 sessions is available through `ConventionSet`. |
| D6 / D7 | Defined-outcome cap basis and cash-sleeve accrual (Phase 4). |
| D8 | Specs are immutable. Corrections go to `specs/ERRATA.md`. `_v2.md` was renamed `SPEC_black_scholes_1973_v2.md`. |
| R1 | Return-shape rule (numpy rule); see §0.3. |
| R2 | Γ at a Dirac cell is **NaN plus a diagnostics warning**, not 0. Higher-order Greeks that diverge there are NaN too. |
| R3 | Every stochastic function defaults to `seed=DEFAULT_SEED` (= 0). An explicit `seed=None` draws OS entropy and records it in `diagnostics["seed"]` so the run can be replayed. |
| Execution | Phases 2–8 run back to back, with a local commit after each phase and no push. |

R1–R3 were decided at the Phase 1 review and took effect in Phase 2. Two lead defaults are reported to the owner
but not formally confirmed:

- **D-inf:** ±inf in any numeric input raises `ValueError` naming the argument; NaN still propagates.
- **D-measure:** every pricer sets `PricingResult.measure` and `.model_id`.

##### 0.3 Cross-cutting conventions (`docs/conventions.md` §§1–7)

- **Time and rates.**
  - τ is in ACT/365F calendar years.
  - r and q are continuously compounded annual decimals, with carry $b=r-q$. Black-76 is the case $q=r$; FX is
    $q=r_f$.
  - σ is an annualized decimal. Heston $v_0,\theta$ are variances.
- **Frozen functional signature:**
  `price(S, K, T, r, sigma, q=0.0, right="call", [style], <model kwargs>, greeks=False) -> PricingResult`.
  - Existing arguments are never reordered. New ones are appended or keyword-only.
  - Heston has no `sigma`; it takes `kappa, theta, xi, rho, v0`.
  - The object contract is `dlab.price(option, market, model=..., greeks=False)`.
- **Greeks are raw calculus.**
  - $\Delta=\partial V/\partial S$ and $\Gamma=\partial^2V/\partial S^2$.
  - Vega is per **1.00** of σ, not per vol point. ρ is per 1.00 of r and $\varepsilon=\partial V/\partial q$ per
    1.00 of q.
  - $\theta=\partial V/\partial t$ per **calendar year** ($=-\partial V/\partial\tau$), so it is negative for a
    long vanilla in normal conditions. ERRATA BS-03 notes this is not $-w_2$.
  - charm, veta and color are also $d/dt$ per year.
  - `GreekVector.rho` is the q-fixed rho, so b moves with r. The b-fixed (futures) rho is `extras["rho_b"]` $=-\tau
    V$ for BSM, and $\rho+\varepsilon=\rho_b$ (ERRATA GV-02, MS-15).
  - `GreekVector.vega_kind` ∈ `VEGA_KINDS = ("sigma","sqrt_v0","normal_sigma")`, validated at construction.
- **Display is a separate layer.** All scaling lives in `dlab.greeks.units` (§2.4). A hygiene test bans `/365`,
  `/252`, `*0.01`, `/100` and `gamma_usd` in exposure and attribution code.
- **Measure labels** (DESIGN Amendment 1, principle 7). The vocabulary is `"Q"`, `"Q-model:<id>"`,
  `"Q-model-free"`, `"P"`, `"P-forecast:<model>"` and `"traded"`, validated by
  `dlab.core.result.validate_measure`.
- **R1 shape rule.** If every numeric input is 0-d, the price, the stderr, every numeric Greek field and the
  per-cell extras are Python `float`. If any input has ndim ≥ 1, they are ndarrays of the broadcast shape, and a
  shape-(1,) input stays (1,). This is implemented once, in `dlab._util.arrays.finalize`.
- **Input policy for lognormal pricers.**
  - `ValueError` for S<0, K≤0, T<0, σ<0, `None`, non-numeric input, non-integer counts, unknown `right`/`style`,
    and ±inf (D-inf).
  - S=0 returns the limits. T=0 returns the payoff.
  - σ=0 returns forward-moneyness limits for Europeans. Americans return the deterministic optimal-exercise value
    $\max_t e^{-rt}\,\text{payoff}(Se^{(r-q)t})$.
  - NaN propagates to NaN in its own cell without raising.
  - The normal model has its own domain.
- **Randomness.** `seed=` (int or `Generator`) everywhere, through `dlab._util.rng.make_rng`. Tests use
  `independent_seeds`.
- **Numerical policy.**
  - Never `np.trapezoid`, `np.trapz` or `np.math`; use `dlab._util.compat.trapezoid`.
  - Finite-difference Greeks use relative spot bumps and absolute vol bumps, and divide by the step actually taken.
  - No ±inf outputs.
  - Tests use mixed `atol+rtol·|x|`, Bonferroni-adjusted MC bands and convergence orders as log-log slopes, never
    exact float equality. Goldens never come from the code under test.
- **Point-in-time by default** for anything that simulates, forecasts or backtests (DESIGN principle 12,
  conventions §7).
  - Rolling origin, explicit physical drift μ, financing booked, transaction costs a declared input (default 0,
    flagged).
  - `lookahead` ∈ {`None` (default), `"paper"`, `"full_sample"`}. Look-ahead outputs carry
    `point_in_time=False`.
  - Signals use one-step-predicted states, never the filtered $\beta_{t|t}$.
- **Dependencies.**
  - pandas only in `dlab/data/io.py`.
  - matplotlib only in `dlab/viz/` (imported inside each plot function) and `notebooks/`.
  - `import dlab` never imports viz, matplotlib or pandas.
  - Optional packages load through `dlab._util.compat.require_extra`.
- **Validation tiers** (plan §5):
  - T0 model-free invariants;
  - T1 analytic and limiting cases;
  - T2 cross-method (CF ↔ MC ↔ PDE ↔ lattice ↔ Lewis);
  - T3 goldens labelled exact or approximate replication;
  - T4 synthetic known-outcome recovery.

---

#### Phase 0 — Governance & hygiene (no math changes)

**Branch** `spec-integration/phase-0`, commit 4414b2d, approved 2026-11-23.

##### Purpose and ordering

The specs were ChatGPT-derived requirement documents of uneven correctness. The review found 34 claims verified
incorrect and many test tolerances that cannot be met: exact float equality, 1e-6 at $T=10^{-6}$, and 3·SE over
100-cell lattices. Before any math changed, the project needed four things:

- a register of what is wrong in the specs (`ERRATA.md`);
- a mechanical link from spec equation to function to test (`TRACEABILITY.md` plus `tools/trace_check.py`);
- a shared test toolkit that encodes the feasible tolerance policy;
- a working numpy floor, so CI could run both numpy majors.

Phase 0 is also where the conventions page and DESIGN Amendment 1 were written. Every later phase cites them.

##### Components

- **`dlab._util.compat`** (TR-P0-01).
  - `trapezoid(y, x=None, dx=1.0, axis=-1)` is scipy-backed and identical on numpy 1.26 and 2.x.
  - `require_extra(module)` lazily imports an optional dependency and names the pip extra when it is missing.
  - The fix: `measures.py` called `np.trapezoid` (numpy ≥ 2 only) while `pyproject.toml` declares
    `numpy>=1.26`, so 4 tests failed on 1.26. This is the same bug class as bug-catalog #14 (`np.math.factorial`
    removed in NumPy 2.0).
  - The hygiene test `infra/test_repo_hygiene.py::test_no_version_fragile_numpy_apis` bans the fragile APIs.
- **Test toolkit `dlab/tests/_helpers.py`** (TR-P0-02).
  - `assert_close(actual, expected, *, atol, rtol)` refuses exact-equality requests and NaNs.
  - `bonferroni_z(n_tests, alpha=0.01)` gives the multiple-testing z threshold.
  - `assert_mc_within(estimate, stderr, truth, *, n_tests, alpha, abs_floor)` adds the floor in quadrature.
  - `loglog_slope(h, err)` returns convergence orders.
  - `independent_seeds(n, base=BASE_SEED)` uses `BASE_SEED = 20261122`.
  - `conftest.py` and `tests/infra/` hold the hygiene, helper self-tests and traceability checks.
- **Governance documents:**
  - `IMPLEMENTATION_PLAN.md` with the tracker;
  - `AGENTS.md`;
  - `docs/conventions.md`;
  - `docs/TRACEABILITY.md`: 15 baseline rows TR-BASE-01…12 plus TR-P0-01…03, with columns Source, Errata,
    Function, Tests, Output, Tag {R-exact, R-approx, M, X, H, INFRA}, Status;
  - `tools/trace_check.py`, which imports every listed function and checks every listed test id is collected. It
    also runs inside the suite (`infra/test_traceability.py`).
- **`specs/ERRATA.md`:** 265 verified corrections at Phase 0 — 34 incorrect, 89 caveat, 12 confirmed concerns, 5
  unverifiable and 125 additional. It has a headline table of the 28 most consequential, for example DO-01 (Heston
  cap 23.62% → 13.81%), GP-04 (avg-mode double counting) and MS-03 (Merton truncation).
- **`specs/COMPONENT_CATALOG.md`:** 229 spec components, each with purpose, inputs, outputs, equations and
  acceptance criteria.
- **DESIGN.md Amendment 1**, principles 7–12:
  7. measure labels;
  8. sensitivity kinds;
  9. lazy extras;
  10. replication before innovation;
  11. specs are requirements, not truth;
  12. point-in-time by default.
- **Packaging.**
  - `_version.py` is the single version source.
  - pyproject gains the extras `[test] [plot] [data] [stats] [opt] [dev]`, `pythonpath=["src"]` and the markers
    `replication`, `invariant`, `crossval`, `slow`.
  - A CI workflow tests numpy 1.26 and latest.
  - `dlab.measures` and `dlab.scenario_grid` are exported.
  - `src/main.py` is deleted.
- **Documentation corrections.**
  - Test counts fixed.
  - Heston described as Gil-Pelaez, not Lewis.
  - The ROADMAP's "no-look-ahead Kalman" claim is corrected: the initialization used the full sample.
  - A backfilled CHANGELOG entry for 70101d3.

##### Validation, outputs, carry-over

- **Exit:** 53 tests green on both numpy 1.26.4 and 2.5.5; `trace_check` passes.
- **Known defects carried into Phase 1** (verified, not fixed):
  - BAW at r=0;
  - Heston quadrature;
  - Kalman look-ahead;
  - σ=0 Greeks;
  - FDM boundary time;
  - silent `Market.sigma=None`;
  - non-uniform convexity in bounds;
  - Merton truncation;
  - noisy MC gamma;
  - scalar-only IV.

---

#### Phase 1 — Foundation correctness (v0.2.0)

**Branch** `spec-integration/phase-1`, commit f7891ae, approved 2026-11-23.

##### Purpose and ordering

Desk tooling (D1) would aggregate and attribute numbers produced by these engines. Building Greeks, exposure or
structures on top of a Heston pricer that is −8 per share wrong on deep strikes, or a BAW that returns 0 for an
ATM call, would have propagated silent errors into every downstream result. Phase 1 therefore fixed every defect
in plan §1.2 and every entry of the bug catalog (`docs/option-pricing-models.md` §12, #1–#15).

- **Rule:** each fix was preceded by a named regression test that failed against v0.1.
- **Three rounds:** seven implementation components; nine independent reviewers, each with their own reference
  code (CRR/LR lattices, Lewis and Gil-Pelaez Heston, scipy-Poisson and Lewis-Fourier Merton, mpmath); a fix round
  that closed the 16 blocker/major findings, after which a verifier re-ran every reproduction.
- **Audits:** `docs/audits/dlab_v0.1_audit.md` and `docs/audits/bs1973_audit.md`.

##### Components, mathematics and before→after numbers

**1. Black–Scholes σ=0 and T→0 limits** (TR-P1-01; ERRATA BS-03, BS-14, MS-13, MS-20, MS-21, GP-14).

- At σ=0 with T>0, v0.1 used spot moneyness for Δ and forced θ and ρ to 0, which breaks the PDE.
- The fix uses forward moneyness $\mathbb 1[\text{ITM}_{fwd}]$ ($F>K$ for calls):
  - $\Delta=we^{-qT}\mathbb 1$;
  - $\theta=w(qSe^{-qT}-rKe^{-rT})\mathbb 1$;
  - $\rho=wKTe^{-rT}\mathbb 1$.
- The BS PDE residual $\theta+bS\Delta+\tfrac12\sigma^2S^2\Gamma-rV$ at σ=0 went **−0.219 → 5e-16**.
- **T→0:** θ is the T→0+ limit off the strike and NaN at S=K with a warning. At σ=0, S=K, T=0, Δ is the T→0+
  limit $\mathbb 1[w(r-q)>0]$, with the half value only when r=q. BAW/BjS use the same rule.

**2. BAW/BjS** (TR-P1-02; MS-07, MS-14, MS-16, MS-27–29, ME-08, ME-26).

- **r→0 limit.** The BAW quadratic coefficient $M/K(T)=(2/\sigma^2)\,r/(1-e^{-rT})$ is now evaluated at its limit
  $\to2/(\sigma^2T)$ (MS-14). v0.1 computed 0/0 and silently returned intrinsic.
  - Plan-note case: S=K=100, T=1, r=0, q=3%, σ=20% call. CRR-1000 gives 6.742045; v0.1 BAW gave 0.0; fixed BAW
    gives 6.733785.
  - The CHANGELOG also cites an ATM call going 0.0 → 7.97, matching CRR.
- **American=European gate.** It is now exact per Merton (1973) Theorem 2: call iff $q\le\min(r,0)$, put iff
  $r\le\min(q,0)$. The old "b ≥ r" shortcut was wrong for r<0: **42.07 → 50.00** (CRR 50.00).
- **Stress grid robustness.** Newton for the BAW boundary falls back to Brent on an expanding bracket, and BjS-1993
  is evaluated in log space. On the 1800-cell stress grid this removed:
  - 55 BAW raises;
  - 38 BjS NaNs;
  - 180 cells below max(intrinsic, European) (MS-29).
  All three counts are now 0.
- **Band regimes** (call r<q<0, put q<r<0) return NaN plus a diagnostic. The alternative, routing to a lattice,
  is an open owner decision.

**3. Heston quadrature** (TR-P1-03; DO-01, DO-02, HP-01, HP-02, HP-11, HP-13, HP-16–18, HP-24, HP-28, MS-08,
MS-19, MS-27). This was the most consequential fix.

- **The old rule** was fixed Gauss–Legendre with $u_{max}=200$ and 160 nodes. At κ=2, θ=v0=.04, ξ=.4, ρ=−.7,
  r=3%, S=K=100:
  - ATM error **−67% at one calendar hour** (T=1/8760: 0.0284 vs 0.0854) and −32% at one trading-session hour;
  - negative OTM prices at 1 day (min −0.019 at K=113.5);
  - the **deep 1%-strike call off by −8.03 per share**, so the defined-outcome spec's Heston cap of 23.6158% is
    really **13.8086%** (plug 848.31; ERRATA DO-01);
  - an error of +0.115 at κ=.5, ξ=1, ρ=.9, T=10, where $\kappa-\rho\xi<0$ moves the $P_1$ integrand peak.
- **The CF.** The pricer keeps Gil-Pelaez on $x=\ln(S_T/F)$:
  $$P_2=\tfrac12+\tfrac1\pi\int_0^\infty\frac{\Im[e^{iuk}\varphi(u)]}{u}du,\quad P_1=\tfrac12+\tfrac1\pi\int_0^\infty\frac{\Im[e^{iuk}\varphi(u-i)]}{u}du,\quad k=\ln(F/K).$$
  - The CF is made cancellation-free (HP-02, HP-24), with $A=-q(z)/(\beta+d)$ and $q(z)=z(z+i)$.
  - The log term uses a complex `log1p` and `expm1`, so the CF reduces exactly to the lognormal CF at ξ=0.
  - Branches are chosen per node so that neither $\beta+d$ nor $\beta-d$ is formed by cancellation.
- **The new rule** is `"adaptive_composite_gauss_legendre"`:
  - **Truncation guess:** $u_{max}=\max(\sqrt{2L/\bar V},L/a)$, with $L=-\ln(0.1\,\text{quad\_tol})$,
    $\bar V=E^Q\!\int v\,dt$ and $a=\sqrt{1-\rho^2}(v_0+\kappa\theta\tau)/\xi$ (HP-11, HP-17). It is then checked
    numerically on a geometric ladder.
  - **Panels:** 16-point GL panels, with geometrically graded head panels (ratio 1/4) on $(0,h]$, plus
    $\lceil\max(0,\rho\xi-\kappa)\tau/\ln4\rceil$ extra levels when $\kappa-\rho\xi<0$ (HP-18).
  - **Panel width:** $h\le16/(\max|k|+\max|d\log\varphi/du|)$, so the most extreme strike's oscillation is
    resolved (DO-01).
  - **Convergence check:** split every panel and re-integrate. The error estimate includes a CF-modulus sanity
    bound $\max(0,\max|\varphi_j|-1)$.
  - **Failure:** NaN plus a diagnostic when a strike is unconverged above $\max(10^{-7},\text{quad\_tol})$ times
    the scale. `quad_converged` reports convergence.
  - The CF is cached across the strike vector.
- **ξ=0 branch:** exact BS at $\bar v=\theta+(v_0-\theta)(1-e^{-\kappa\tau})/(\kappa\tau)$.
- **Independent oracle:** a Lewis (2001) single-integral pricer, `src/dlab/tests/oracles/heston_lewis.py`, checks
  τ ∈ {1h, 1d, 7d}, K=0.01S and κ−ρξ<0.
- **Legacy rule:** passing `u_max`/`n_nodes` selects `"legacy_fixed_gauss_legendre"`, a labelled negative
  control.
- **Greeks:**
  - every Greek is NaN where the price is NaN;
  - Δ is analytic, $e^{-q\tau}P_1$ (HP-13);
  - the others use bumps on the *same* nodes;
  - vega's unit is labelled `diagnostics["vega_kind"]="sqrt_v0"` and `"sensitivity_units"` (HP-28).

**4. Kalman hedge-ratio look-ahead** (TR-P1-04; MS-24).

- `statarb.KalmanHedgeRatio` initialized from a full-sample regression, so early filtered outputs used future
  data.
- Now $\beta_0=\sum\Delta x\Delta y/\sum\Delta x^2$ and $\alpha_0=\bar y-\beta_0\bar x$ are estimated on the first
  `n_init` = 60 bars only, and so is R.
  - Burn-in rows are NaN.
  - NaN inside the burn-in, or a degenerate burn-in R, raises.
  - A NaN after the burn-in is a missing observation (predict-only step).
- **Signal outputs:** `alpha_pred`, `beta_pred` and `zscore_pred` (one-step predicted) are added for bar-t signals,
  because the filtered $\beta_{t|t}$ already contains $y_t$.
- **Proof:** a future-perturbation invariance test shows the outputs are point-in-time.
- **Legacy behaviour:** `lookahead="full_sample"` restores it, labelled `point_in_time=False`.

**5. FDM** (TR-P1-05; MS-06, MS-22, MS-23, MS-27, MS-30).

- **Dirichlet walls** are taken at time-to-expiry τ, not calendar time. Worst error on a T=10 chain: **8.85 →
  1.05e-3**.
- **Explicit scheme** raises unless all three weights $p_u,p_m,p_d\ge0$. It used to return **−8e232** silently.
- **Péclet guard:** cells with Péclet > 3 return NaN plus `diagnostics["error"]`. For σ√T ≤ 1e-6 the closed-form
  limit is returned.
- **American drift-dominated domains** are widened to the perpetual boundary: put at T=10, q=30% went 58.33 →
  58.73 (CRR 58.73).
- **Binomial:** S/T/σ/r/q now broadcast. `steps<3` with Greeks raises. CRR at tiny σ raises immediately with the
  analytic minimum step count; in the first round it hung.

**6. Rational bounds** (TR-P1-06; ME-11, ME-14, ME-15, MS-16, MS-28).

- `rational_bounds_report` checks convexity with divided-difference slopes, so it is correct on non-uniform
  strikes. v0.1 used `np.diff(C,2)` (ME-11).
- Parity is carry-aware.
- Checks that need a missing S or T are skipped, not reported as false violations.

**7. Merton series** (TR-P1-07; MS-03, MS-04, MS-17, MS-26, MS-27).

- Poisson weights are computed in log space.
- The truncation window now covers both the $\lambda'T$ (spot) leg and the $\lambda T$ (strike) leg.
  - $\lambda'T=1000$ priced 0 instead of 37.85.
  - An m<1 ATM put went 69.71 → 97.86.
- λ<0 raises.

**8. Vectorized implied vol** (TR-P1-08; MS-12, MS-16, BS-10).

- `vol.implied.implied_vol(price, S, K, T, r, q=0.0, right="call", *, return_info=False, tol, max_iter)` is
  vectorized over price, S, K, T, r, q and right.
- **Reduction.** By parity, the OTM time value normalized by $\sqrt{AB}$ ($A=Se^{-qT}$, $B=Ke^{-rT}$) is
  $b(-|x|,s)=e^{x/2}N(x/s+s/2)-e^{-x/2}N(x/s-s/2)$, with $s=\sigma\sqrt T$.
- **Solver.** Newton on $g(s)=\ln b(s)-\ln\beta$, which is concave increasing.
  - A bracket safeguard starts at the inflection point $s_c=\sqrt{2|x|}$.
  - Unconverged elements go to a scalar Brent fallback.
  - The search caps total vol at $s\le50$; v0.1 capped σ at 10.
- **Evaluating ln b.** Three cancellation-free branches: an erf difference, a Jaeckel (2015) small-t Taylor series
  through $t^{13}$, and an erfcx difference. Accuracy is ≤ 5.4 eps·max(1,|ln b|) against 60-digit mpmath on 6,000
  random cells.
- **No-arbitrage band:** $(A-B)^+\le C<A$ (MS-12).
- **Near-bound rule (BS-10).**
  - Only a price exactly at the lower bound returns σ=0 (`at_lower_bound`); the old snap within 1e-12 is gone.
  - Where vega ≤ 1e-6·S, the solution is accepted on a price round trip ≤ 1e-12·S and flagged `low_vega`.
- **Failures:** NaN plus reason codes (`dlab.vol.REASON_CODES`). The result carries no measure label; it inherits
  the input price's label.
- **Speed:** 1.9–3.7 ms/option → about **1.9 µs/option**.

**9. Monte Carlo Greeks** (TR-P1-12; MS-10, MS-27).

- The CRN gamma bump of 1e-4·S had a 13% standard deviation. It is replaced by the default
  `gamma_method="pathwise_lr"` (Glasserman 2004 §7.3):
  $\Gamma\approx D\,\omega\,\mathbb 1[\text{ITM}]\,(G/S)\,(Z/(\sigma\sqrt T)-1)$.
- Every Greek reports an SE in `diagnostics["greeks_stderr"]`.
- An SE ∝ $1/\sqrt M$ slope test was added.

**10. Input policy and API** (TR-P1-10).

- New shared helpers `dlab._util.validate.check_lognormal_inputs`, `check_right`, `check_style` and
  `central_bump`. Clipped bumps now divide by the step actually taken: vega at σ=5e-5 went 29.9 → 39.9 (closed
  form 39.89).
- `Market.forward(T)` added.
- `Market.sigma=None` raises for models that need σ; it used to give a silent NaN or TypeError.
- Heston and Merton through `dlab.price` require explicit parameters.
- `dlab.price` raises for a European option on `baw`/`bjs`, which previously returned the American price silently.
- `dlab.price` raises for array S/T/r/q/σ on models that vectorize over strike only.
- The Asian pricers follow the same policy.

**11. Smaller fixes.**

- **Theta step:** finite-difference θ uses $h_T=\min(\max(10^{-4},10^{-3}T),0.01T)$ in every engine (MS-27). At
  T ≤ 2/365 the central-difference bias went +3.4% → 1e-5.
- **Quantile LP:** now sparse; peak memory 183.7 MiB → 1.4 MiB at n=2000 (TR-P1-11).
- **`measures.heston_p_to_q`:** `feller_Q`, which held only $2\kappa^*\theta^*$, is renamed `two_kappa_theta_Q`,
  and `feller_Q_margin`/`feller_Q_satisfied` are added when ξ is given (TR-P1-13).

##### Validation

- **Suite:** 1115 passed, 1 skipped, identical on numpy 2.5.5/scipy 1.18.1 and 1.26.4/scipy 1.11.4, also under
  `-W error::RuntimeWarning`. About 1060 new tests.
- **New test files:**
  - `catalog/test_bug_catalog.py`, one test per bug-catalog item #1–#15. #15 (single-expiry ITM price-space
    calibration) was a skip placeholder until Phase 7.
  - `catalog/test_theta_sign.py`: θ sign per engine.
  - An FDM empirical-order test.
- **ERRATA:** Phase 1 added MS-26…MS-30 and ME-26, clarified HP-18 and MS-08, and recorded three stale claims.
- **Traceability:** rows TR-P1-01…13; `trace_check` covers 28 rows.

##### Known limitations and open items after Phase 1

- **FDM default grid:** still under-resolved 1-day low-σ chains with no diagnostic (ATM −6.3% at σ=10%). A
  −1.2e-4 European put could pass with only a monotonicity warning.
- **Not yet in force:** ±inf handling, a unified return-shape rule and `PricingResult.measure` labels.
- **MC through `dlab.price`:** reproducible only with an explicit seed.
- **Owner questions** (answered by R1–R3 or still open):
  - Dirac Γ: 0 or NaN?
  - the shape rule;
  - the `lookahead` vocabulary;
  - BAW band regimes;
  - the default MC seed;
  - the five BS-73 audit deviations.

---

#### Phase 2 — Greeks & data substrate (v0.3.0)

**Branch** `spec-integration/phase-2`, commit 5c5f8a6, 2026-11-23.

##### Purpose and ordering

Plan §2.3 puts `_util` and `core.result` first, then `greeks.bsm`, which it calls "the smallest independently
testable research component". Exposure, attribution and the structures engine (Phases 3–4) all consume a
`GreekVector` with higher-order fields, a measure label and a vega kind. They also need date→τ conversion, curves
and chain/book schemas. Phase 2 therefore did three things:

- built the closed-form owner of BSM math, a model-agnostic numerical Greek engine and the only display layer;
- built the data substrate;
- retrofitted R1/R2/R3/D-inf/D-measure into every pricer.

The work ran in four rounds:

1. **Foundation:** `core.result`, `_util.arrays`, `_util.rng`, D-inf.
2. **Build:** seven builders, tests first. An integration step added an independent cross-engine contract test
   written from the contract text (29 engine entries, 1160 cases; TR-P2-22).
3. **Review:** three reviewers with their own oracles found 5 major (bsm M1, engines E1–E3, substrate M1) and 23
   minor findings.
4. **Fix round:** every code change preceded by a failing regression test.

##### 2.1 `dlab.core.result` and `dlab._util` (TR-P2-01…04)

**`GreekVector`** keeps the positional order `(delta, gamma, vega, theta, rho, extras)`. It adds keyword-only
fields, all None unless computed:

- `epsilon`;
- `vanna` ($\partial^2V/\partial S\partial\sigma$), `volga`;
- `charm` ($d\Delta/dt$ per year), `veta`;
- `speed`, `zomma`, `color`, `ultima`;
- `vega_kind="sigma"`.

**`PricingResult(price, greeks=None, stderr=None, diagnostics={}, measure="Q", model_id=None)`.** Old
constructions work unchanged.

**Constants:**
- `FIRST_ORDER = ("delta","gamma","vega","theta","rho","epsilon")`;
- `HIGHER_ORDER` (the eight above);
- `GREEK_FIELDS`, `GREEK_UNITS` (unit text per field), `VEGA_KINDS`;
- `MEASURE_LABELS = ("Q","Q-model-free","P","traded")`, `MEASURE_PREFIXES = ("Q-model:","P-forecast:")`;
- `validate_measure`, which raises on an empty suffix.

**`_util`:**
- `arrays.all_scalar`, `as_float_array`, `to_output`, `finalize` (R1). Every module-local `_maybe_scalar` was
  deleted.
- `rng.DEFAULT_SEED=0` and `make_rng(seed) -> (Generator, info)`. It records `diagnostics["seed"]` (the drawn
  entropy for None, `"generator"` for a Generator) and `seed_drawn`. Bool, negative, float, string and 0-d-array
  seeds raise.
- `validate.check_finite_or_nan` and `check_lognormal_inputs(..., r=, q=)` implement D-inf.

##### 2.2 `dlab.greeks.bsm` — the single owner of closed-form generalized-BSM math (TR-P2-05…07)

**API.**
- `price(S, K, T, r, sigma, q=0.0, right="call", greeks=False, *, order=1)`;
- `greeks(..., *, order=1|2|3) -> GreekVector`;
- `black76(F, K, T, r, sigma, right="call", greeks=False, *, order=1)`;
- `d1`, `d2`, `ORDER_FIELDS`.

`right` may be an array of strings, so a mixed book needs no masking. `models.black_scholes.price` delegates all
of its math here. It gains keyword-only `higher_order=False`, which requires `greeks=True`.
`models.black_scholes.black76_price` is a new wrapper.

**Equations.** Let $w=\pm1$, $v=\sigma\sqrt\tau$, $x=\ln(S/K)+b\tau$, $d_1=x/v+v/2$ (the stable form: no σ²
overflow), $d_2=d_1-v$, $\phi=\phi(d_1)$.
- Price and first order:
  - $V=w[Se^{-q\tau}N(wd_1)-Ke^{-r\tau}N(wd_2)]$;
  - $\Delta=we^{-q\tau}N(wd_1)$, $\Gamma=e^{-q\tau}\phi/(Sv)$, $\nu=Se^{-q\tau}\phi\sqrt\tau$;
  - $\Theta=-Se^{-q\tau}\phi\sigma/(2\sqrt\tau)+w[qSe^{-q\tau}N(wd_1)-rKe^{-r\tau}N(wd_2)]$;
  - $\rho=wK\tau e^{-r\tau}N(wd_2)$, $\varepsilon=-wS\tau e^{-q\tau}N(wd_1)$, $\rho_b=\rho+\varepsilon=-\tau V$.
- Second order:
  - vanna $=-e^{-q\tau}\phi d_2/\sigma$, volga $=\nu d_1d_2/\sigma$;
  - charm $=wqe^{-q\tau}N(wd_1)-e^{-q\tau}\phi(2b\tau-d_2v)/(2\tau v)$;
  - veta $=\nu[q+bd_1/v-(1+d_1d_2)/(2\tau)]$.
- Third order:
  - speed $=-(\Gamma/S)(1+d_1/v)$, zomma $=\Gamma(d_1d_2-1)/\sigma$;
  - color $=\Gamma[q+bd_1/v+(1-d_1d_2)/(2\tau)]$;
  - ultima $=(\nu/\sigma^2)(d_1^2d_2^2-d_1^2-d_2^2-d_1d_2)$, the GV-16 form with no singularity.
- **Black-76** is the $q=r$, $S=F$ case. Δ, Γ and speed are $d/dF$; time Greeks are at fixed F; $\rho=-TV$ at
  fixed F (MS-15); ε is undefined.

**Degenerate branches** (threshold 1e-12):
- **FLAT** (σ ≤ 1e-12 or S=0): forward moneyness with indicator $\mathbb 1[wx>0]$.
- **EXPIRED** (T ≤ 1e-12): spot moneyness.
- **LIVE:** everything else.
- The docstring has a complete limits table for all 14 fields at and off the forward kink and the strike.
- **R2:** Γ, speed, zomma and color are NaN at Dirac cells. charm and veta are NaN where they diverge (for
  example, charm at the kink when r ≠ q diverges like $b/\sigma$). vega, vanna, veta and ultima at the kink take
  their one-sided σ→0+ limits; for example vega $\to S e^{-qT}\sqrt T\phi(0)$.

**Review fixes** (before → after):
- **M1, forward-kink band.** At σ=0 the side is decided by an accurately formed x. $|x|\le16\,\text{eps}(|\ln
  S/K|+|bT|)$ is treated as the kink (half convention, Γ NaN, warning), so float noise no longer picks the side.
  - S=100, K=100e^{0.04}, T=1, r=5%, q=1%: call Δ 0 → 0.495025, vega 0 → 39.4973; put Δ −0.990050 → −0.495025.
  - On 4000 random K=Se^{bT}, wrong-side cells went 690 → 0.
- **m2, huge σ:** σ=1e160 call 4.877 → 100 ($Se^{-qT}$).
- **m3, float range:** values beyond the float range are NaN plus `diagnostics["n_overflow"]`, never ±inf. Example:
  r=−800 put inf → NaN.

**Validation:**
- 60-digit mpmath on 320 cells, worst error 8e-14.
- Central FD with $h_\tau=\min(10^{-5},\tau/10)$, plus Richardson for third order, on a ≥5×5×5×3 grid with b≠r
  and puts.
- PDE residual ≤ 1e-10·max(|V|, 1e-8 S).
- Put–call identities to 1e-12·(S+K max(τ,1)).
- $\nu=\Gamma S^2\sigma\tau$ and the homogeneity identity $S^2\Gamma=K^2C_{KK}$.
- Hull goldens: BS 10.450583572; the 49/50/20-week case 2.4005, 0.5216, 0.06554, 12.105, −4.3053/yr, 8.9070.
- 1e6 cells at order 1 in about 0.3 s (target < 1 s).
- No NaN or inf on the edge grid except documented Dirac cells.
- ERRATA applied: GP-01, GP-02, GP-14, GP-17, GP-18, GV-01, GV-02, GV-03, GV-16, GV-18, GV-19, BS-14, MS-13, MS-15,
  MS-20, MS-21.

##### 2.3 `dlab.greeks.numerical` (TR-P2-08)

**API.** `numerical_greeks(model, S, K, T, r, sigma, q=0.0, right="call", *, style=None, names, bumps, seed,
model_kwargs, vega_kind) -> GreekVector`, plus `BumpConfig`, `MODELS` and `DEFAULT_NAMES`.

**What it does.** Central-difference Greeks for any of the 14 fields, for:
- every dlab engine: black_scholes, binomial, finite_difference, monte_carlo, baw, bjs, merton, heston, merton_mc,
  heston_mc;
- or a callable adapter.

A loop adapter covers S, T, r, σ and q for strike-only pricers.

**`BumpConfig` defaults:**
- `spot_rel=None`, which means model-dependent: 1e-4·S; grid-aware for CRR, $\max(10^{-4},2\sigma\sqrt{T/n})S$;
  for FDM, $\max(10^{-4},2dx)S$; 1e-2·S with CRN for MC;
- `sigma_abs = rate_abs = div_abs = 1e-4`;
- $h_T=\min(\max(t\_floor,t\_rel\,T),t\_cap\,T)$ with (1e-4, 1e-3, 0.01) (MS-27);
- `richardson=False`, `mc_batches=20`.

**Stencils and degenerate cells.**
- Weights come from the offsets actually taken.
- Mixed partials use 4-point stencils.
- Steps go one-sided only at expiry, at S=0 and for σ ≤ 2e-4.
- Degenerate cells are checked (step h vs 2h) and returned NaN with a warning in `extras["diagnostics"]`.

**Heston.** The σ slot is $\sqrt{v_0}$ and the result is labelled `vega_kind="sqrt_v0"`.

**Monte Carlo.**
- Standard errors come from 20 independent batches in `extras["stderr"]`.
- Review E4 found in-sample control-variate bias in the batched MC Greeks. β is now fixed per cell and stencil
  point from an independent pilot batch. Over 200 seeds the z-scores went price +3.03 → −0.95, vega +2.82 → −0.94,
  θ −3.26 → +0.99.

**Validation:**
- Matches `greeks.bsm` on BS to about 1e-6.
- log-log slope ≈ 2 in h.
- Mixed-partial symmetry.
- Heston PDE residual with the √v0 mapping: max 2.8e-7 against a tolerance of 1e-6.
- Merton PIDE time check: 5.3e-7 against 2e-6.

**Limitations:**
- FDM vega and θ are about 0.5% off, because bumps move the grid.
- CRR Greeks keep the lattice oscillation: vega 3.3% and θ 5.2% at 501 steps.
- Third order is rounding-limited: 3.4e-3 relative on BS.
- The MC O(h²) stencil bias is not in the SE.

ERRATA GP-10, GP-15, MS-10, MS-23, MS-27, GV-02, MS-15, HP-28.

##### 2.4 `dlab.greeks.units` — the only display layer (TR-P2-09; D5)

**`ConventionSet(time_basis=365, vol_point=0.01, rate_unit=0.01, gamma="pnl_1pct", futures_multiplier=None)`,
frozen.**
- `time_basis` ∈ {365, 252};
- `vol_point` ∈ {0.01, 1.0};
- `rate_unit` ∈ {0.01, 1e-4};
- `gamma` ∈ {"pnl_1pct", "cash_1pct"}.

**Functions:**
- `to_display(greeks, *, spot, quantity, multiplier, conventions) -> DisplayGreeks`. Every value carries a unit
  string, and the vega unit names the `vega_kind`.
- `from_display`, the exact inverse.
- `hedge_flow -> HedgeFlow` (+ = buy futures; first order in each move).
- `delta_dollars`.

**Dollar gamma** (GP-12, MS-11):
- default `gamma_pnl_1pct` $=nM\cdot\tfrac12\Gamma(0.01S)^2$, the P&L of a 1% move;
- alternative `cash_gamma_1pct` $=nM\Gamma S^2/100$, labelled "change in delta units × S for +1% (gamma-only)";
- the ratio is exactly 200×;
- no field is ever named `gamma_usd`.

**Acceptance: the infographic golden.** Long 100 calls with per-option display Δ 0.50, Γ 0.02, vega 0.15/vol pt
and θ −0.08/day map to:
- raw ν = 15 and Θ = −29.2/yr;
- portfolio Δ 50, P&L ±50, new Δ 0.52 → 52, vega 15 $/vp (P&L ±15), θ −8 $/day;
- Δ+Γ P&L +51 / −49;
- combined +$1, +1 vol point, one day: **+58**, by both the display route and the raw route, at rel 1e-12.

The "0.15 trap" ($100\times0.15\times0.01$) is refused structurally.

**Limitations:** futures equivalents divide by $m_f$ only, with no carry $e^{(r-q)T_f}$; a `normal_sigma` vol point
is 0.01 price units.

##### 2.5 `dlab.core.daycount` and `dlab.core.curves` (TR-P2-10…14)

**daycount:**
- `year_fraction(start, end, *, basis="ACT/365F"|"ACT/360", allow_negative)` keeps the time of day.
- `at_time`.
- `busdays_between(start, end, holidays=(), *, weekmask, inclusive="end")`: explicit holiday list, (start, end]
  close-to-close, no built-in calendar.
- `session_year_fraction` (÷252).
- `total_variance_match` (GV-15): compare on total variance $\sigma^2_{IV}\tau$, never on mixed annualizations.
- `to_datetime64`, and `parse_iso_utc` (Z/±HH:MM converted; naive values are UTC).
- Constants `DAYS_PER_YEAR=365.0`, `SESSIONS_PER_YEAR=252`.
- Acceptance: Ticket B 2026-05-19 → 2027-05-21 gives τ = 367/365 = 1.0055 (DO-11).

**curves:**
- `DiscountCurve`:
  - flat, or from pillar DFs or zero rates;
  - log-linear DF, so forwards are step functions;
  - `df`, `zero` (continuous ACT/365F), `fwd_df(t,T)`, `forward_rate`, `instantaneous_forward`;
  - negative forwards warn with `NegativeForwardWarning` and never raise;
  - a flat curve reproduces $e^{-r\tau}$ to 1e-15 relative.
- `rate_to_df`, `df_to_rate`, `convert_rate` over `RATE_CONVENTIONS` (continuous, simple_act360, simple_act365,
  annual, semiannual/BEY).
- `VarianceSpec`: flat, piecewise, callable $V^2(t)$, bond-vol, or $T_{\text{eff}}$ given. Methods
  `total_variance(τ)` and `sigma_equivalent(τ)`. Piecewise equals flat at a matched integral to 1e-12
  (ME.C02, ME-23).
- `DividendSchedule`: PV, escrowed spot and equivalent yield. It is a data type only in P2 and is consumed in P5.

**Limitation:** curves were not yet wired into `Market` or the pricers.

##### 2.6 `dlab.data` (TR-P2-15…18)

**`schemas`:**
- **`OptionChainSnapshot`:**
  - fields asof (UTC), underlying, S, τ, K, right, bid, ask, mid, r, q, multiplier=100, style, optional F;
  - `parity_forward()` fits $C-P=DF(F-K)$ per expiry by unweighted OLS, returning `ParityForwardFit`;
  - `filter_quotes` / `QuoteFilterResult` over `FILTER_RULES`: missing_quote, zero_bid, crossed,
    mid_outside_quote, wide_spread, …;
  - `parity_residuals`, `with_parity_forward`, `subset`.
- `PriceSeries`, `ReturnSeries` (decimal log returns), `RVSeries` (daily unannualized variance plus an estimator
  tag), `BookRow`.

**`synthetic`:**
- `bs_chain(...)` with seed and noise, recording `{source, seed, seed_drawn, noise, random_draws}`.
- `gbm_paths(S0, mu, sigma, n_steps, dt, n_paths, *, seed, antithetic, measure) -> GBMPaths`. The physical drift μ
  is a required argument (point-in-time policy).

**`io`:** lazy pandas adapters for chains, series and books. Its tests skip without pandas.

**Acceptance:** a synthetic chain recovers F and DF to 2.2e-16 / 3.3e-16 relative (target 1e-10).

##### 2.7 Engines retrofitted (TR-P2-19…22)

**R1 return shapes.** BS returns a Python float for all-scalar input (v0.2.0 returned 0-d arrays). A one-element
strike gives shape (1,) in every strike-vectorized engine. 2-D strikes now work in MC, Merton and Heston.

**R2 Dirac Γ.**
- `black_scholes.price(100,100,0,.05,.25,.02,greeks=True)` Γ goes 0 → NaN. 600 of the 95,040 cells of the BS
  regression grid changed.
- Merton at σ=0 on the no-jump forward kink: Γ [0.005874, 0.007024, 0.006644] → [0.005874, NaN, 0.006644], and the
  vega that v0.2.0 dropped is restored: 0 → 23.4819.
- American σ=0 kinks (review E3): at T=0, S=K with $w(r-q)\le0$, Δ is ±0.5 and Γ NaN. Call S=K=100, T=.5, r=q=0:
  vega 0 → 28.2095 and ρ 0 → 25.

**R3 default seed.** MC without a seed gave 10.5062, then 10.4324, on successive calls; it now gives
10.403202946307767 every time.

**D-measure.** `model_id` is one of black_scholes, black76, binomial:crr/lr, finite_difference:<scheme>,
monte_carlo, monte_carlo:asian, baw, bjs, merton, merton_mc, heston, heston_mc. Merton is labelled
`"Q-model:merton"` and Heston `"Q-model:heston"`. The Heston vega_kind changed "sigma" → "sqrt_v0".

**D-inf.** Examples of v0.2.0 silent behaviour, all of which now raise `ValueError`:
- Merton r=+inf gave a plausible 100.0;
- binomial S=+inf gave 0.0;
- `Option(strike=inf)` was accepted.

**FDM default grid sized in σ√T** (TR-P2-21).
- Rules, with w = σ√T:
  - $dx\le w/(20\sqrt{\max(1,|\nu|T/w)})$;
  - Péclet ≤ 1 and drift Courant ≤ 1 near the forward;
  - at least 401×200 nodes;
  - caps of 20001 nodes, 20000 steps and 4e7 node-steps per solve.
- 1-day ATM at σ=10%: 0.20218 (−6.3%) → 0.215655 (−3.1e-4).
- Implicit and explicit schemes are sized for a first-order time error ≤ 5e-4 of the price (review E1).
- Runtime (review E2): σ=1e-3 at the forward with Greeks went 35 s → 3.0 s.
- MC gains `monte_carlo.price(..., cv_beta=None)`.

##### Phase 2 validation, outputs, limitations

- **Suite:** 4494 passed, 7 skipped, identical on numpy 2.5.5 and 1.26.4 with `-W error::RuntimeWarning`. Phase 2
  added 3385 cases. The skips are catalog #15 and six pandas round trips.
- **Traceability:** TR-P2-01…22; `trace_check` covers 50 rows.
- **Limitations carried forward:**
  - MC, Merton and Heston vectorize over K only.
  - Heston θ at T=0 is NaN at every strike.
  - Only bsm, black_scholes and numerical fill ε and `rho_b`.
  - FDM residual NaN bands: single strike at σ√T ∈ (1e-6, ≈8.3e-6]; forward strike at σ ≤ 4e-4.
  - No exchange calendar or timezone database.
  - `parity_forward` is unweighted.
- **Open owner items:**
  - FDM grid constants;
  - `busdays_between` inclusive="end";
  - default seeds of `bs_chain` and `numerical_greeks`;
  - grid-aware CRR/FDM spot steps;
  - the normal_sigma vol point.

---

#### Phase 3 — Exposure & attribution engine (v0.4.0)

**Branch** `spec-integration/phase-3`, commit e7113ce, 2026-11-24.

##### Purpose and ordering

This is the first desk deliverable under D1. It implements GREEK_PNL_ATTRIBUTION Phases 1–2, the GREEKS Track A
core, the BS-73 exposure translation and master spec §3.12. It needs every Phase 2 artifact: higher-order Greeks,
vega_kind, measure labels, the display layer, daycount, schemas and numerical Greeks.

The work ran in five rounds:

1. **Contract with critics.** A completeness critic and a feasibility critic re-measured claims with their own
   oracle. Revision 2 fixed three blockers:
   - the §9.4 identity compared τ-valued expiries across dates;
   - the Heston σ slot was undefined;
   - a B5↔B6 import cycle, broken by `_schema.py`.
2. **Wave 0:** `attribution/_schema.py`, the oracle `tests/_p3_oracle.py` (scipy `ndtr` only, never imports dlab)
   and ERRATA GP-24…27.
3. **Gated build:** seven builders (B1–B7) behind gates G1–G5.
4. **Independent review:** five areas, 37 findings, 5 major.
5. **Fix round.**

##### Lead defaults L1–L16 (contract §0.2; conventions §8)

- **L1 timing.** EOD close-to-close. $\Delta t$ = `year_fraction(t0,t1)` ACT/365F, so Fri→Mon = 3/365. `as_of`
  values are caller-supplied UTC instants; dlab never converts time zones.
- **L2–L3 events and hierarchy.** Held quantities get Taylor and revaluation. Closed, opened, rolled and expired
  quantities go to event buckets. Corporate actions, assignments and exercises raise. The hierarchy is position →
  underlying → structure → fund, plus a fund `financing` cash line.
- **L4 / L4a vol.** Sticky-strike per-contract BS IV is the only vol move. The default method is Taylor Level B at
  t0 Greeks with a Shapley cross-check. Merton σ and Heston $v_0$ are frozen model states from
  `PricerSpec.params`: $\Delta\sigma\equiv0$, flagged `model_state_frozen`.
- **L5.** β_u is a user input labelled P with `beta_source`.
- **L6.** Ids live on `BookRow` and `Book`, not on `core.Position` (a plan deviation).
- **L7.** `Option.expiry_at`; attribution uses `tau_source="expiry_at"` or `"roll"`.
- **L9.** Book outputs are always arrays.
- **L10.** Missing values are NaN with `n_missing`; nan-functions are banned in sums.
- **L11.** σ-derivatives never sum across `vol_basis` (`on_mixed_vol="raise"`).
- **L12.** One seed is resolved per call. A stochastic row's seed is the 128-bit blake2b of
  `f"{base}\x1f{position_id}"`, which gives common random numbers across t0/t1, grid cells and Shapley subsets.
- **L13.** Gross = Σ|c| per position.
- **L14.** One relative spot shock for every underlying unless given per underlying.
- **L15.** `actual_source="model"`, with a `mark_model_gap` info row.

**Measure labels (ERRATA GP-27):**
- Spot, marks, equity rows, cash lines and mark-valued actual or event rows are `"traded"`.
- A `MarketSnapshot` has no measure field, and an IV inherits its price's label.
- Pricer outputs carry only Q labels, so a callable `PricerSpec` must declare one.
- Beta outputs carry the BookRow P label.
- P never enters a Q sum.

##### 3.1 Instrument layer and snapshot (TR-P3-01)

- **`core.instruments.Option`** gains keyword-only `instrument_id`, `underlying_id` and `expiry_at` (a UTC
  instant), plus `tau_at`, `at` and `revalue(snapshot)`.
- **`core.instruments.Equity`**: `revalue` gives V=S, Δ=1, every other Greek 0.0, label "traded".
- **Protocol and helpers:** the runtime `Instrument` protocol (`revalue(snapshot) → PricingResult`),
  `INSTRUMENT_TYPES`, `check_id` and `RESERVED_ID_PREFIX="<"` (reserved for `"<unstructured>"`, `"<no fund>"` and
  `"<cash>"`).
- **`core.snapshot.MarketSnapshot`** (frozen):
  - UTC `as_of` and one flat `rate`;
  - read-only spot, div_yield, implied_vol, option_mark and borrow maps;
  - `spot_of`, `q_of`, `iv_of`, `mark_of`, `market_for`, `dt_to`;
  - `MARK_MEASURE="traded"`.
- **`core.daycount.to_utc_instant`**, moved from `data.schemas`.
- **`data.schemas`:** `BookRow.position_id`, Equity rows, `TradeRow` and `TRADE_KINDS`, and the public
  `OptionChainSnapshot.matched_pairs`. `io` gains book columns and `attribution_to_frame`.

##### 3.2 `dlab.exposure` (TR-P3-02…06)

**`book`.** `Book` is columnar and built once: `from_rows`, `from_arrays`, `select`, `with_quantity`, `tau_at`,
`group_codes`, `units`.
- It holds Option and Equity rows only, with one set of terms per `instrument_id`.
- `EXPIRY_TOL` = 1e-9 years between `expiry` and `expiry_at`.
- Also exported: `check_spot`, `UNSTRUCTURED`, `NO_FUND`.

**`pricing`: the single revaluation adapter for every engine.** Exports `PricerSpec`, `PricingPolicy`
(`resolve`, `unmatched_keys`, `restricted_to`), `BookPrices`, `resolve_book_seed`, `position_seed`,
`price_positions`, `snapshot_states`, `price_snapshot`.
- BS European rows take one bsm call. Other engines are priced per position or per (position, cell).
- Engine errors are isolated to their cell.
- `vol_basis` is `bs_iv` (BS, binomial, FDM, BAW, BjS, MC), `model:merton:sigma`, `model:heston:sqrt_v0`, or the
  declared basis of a callable.

**`aggregation`.**
- Functions: `aggregate(book, greeks, *, spot, measure, ...)`, `exposure(book, snapshot, *, policy, ...)`,
  `GroupTable`, `Exposure` (`table`, `hedge_flow`).
- Contribution $c=N\cdot g$ with $N=nM$. Net $=\sum c$, gross $=\sum|c|$.
- `DEFAULT_LEVELS`: position, underlying, (fund, underlying), (fund, structure), fund, book.
- Underlying-denominated fields (Δ, Γ, vanna, charm, speed, zomma, color) appear only for single-underlying
  groups. Currency fields (`CROSS_UNDERLYING_RAW`, `CROSS_UNDERLYING_KEYS`) sum as a parallel shift.
- Performance: 1e5 positions in 0.48 s (target < 1 s).

**`translate` (tag X, BS-73).**
- `delta_notional` $=nM\Delta S$.
- `elasticity` $\Omega=S\Delta/V$, masked where $V<10^{-12}S$.
- $\beta_{opt}=\Omega\beta_u$ with a P label, and the identity $N V\beta_{opt}=N\Delta S\beta_u$.
- `Translation.totals` keeps the pricing and beta sums in separate dicts.
- Goldens:
  - Ω_call = 8.949232487696419, Ω_put = −9.225849938560286;
  - Hull 49/50/20wk call Ω = 10.647089139322603;
  - every unmasked call on the property grid has Ω > 1 (min 1.4109) and every put Ω < 0;
  - the BS-17 cell (S=90, K=100, T=1/365, σ=.05) has V=0 and is masked.
- ERRATA BS-08, BS-17, GP-12, MS-11 (the vendor 1% gamma is 200×, not 50×, the convexity P&L).

**`quality`.** `parity_quality(chain, *, k=1.0, floor_rel=1e-6, ...)`.
- Residual: $\varepsilon=C-P-(Se^{-q\tau}-Ke^{-r\tau})$.
- Tolerance: $\max(10^{-6}S,\,k(hs_C+hs_P))$, the half-width of the executable synthetic-forward band.
- Status precedence: missing > american > crossed > spread_unavailable > breach > ok.
- Per-expiry OLS of $\varepsilon=a+bK$ diagnoses carry errors. For example, omitting q gives intercept
  $-S(1-e^{-q\tau})=-1.9801326693244747$ at τ=1.
- `forward="chain"` warns about tautology (VS-18). American pairs are labelled, not checked. Label "traded".

**`scenarios`.** `revalue_grid` and `revalue_scenarios` produce a sticky-strike spot×vol grid
(`DEFAULT_SPOT_SHOCKS`, `DEFAULT_VOL_SHOCKS`). Spot shocks are relative and vol shocks absolute, parallel and
unfloored. The grid includes a Taylor-error surface through `attribution.taylor`.
- Level B slopes 3.004–3.054.
- 1e4 positions × 1e3 cells in about 4.9 s.

##### 3.3 `dlab.attribution` (TR-P3-07…16)

**`taylor.taylor_terms(g0, *, dS, dsigma, dt, dr=0, dq=0, N=1, level="B", greek_eval="t0", g1=None,
theta_tt=None, measure="Q") -> TaylorTerms`.** This is the single Taylor engine (plan §1.5). It returns
components, total, info, truncation, `point_in_time`, `missing`, measure and units.

| Level / mode | Components ($N$ applied, raw Greeks, θ/charm/veta per year) | Residual order |
|---|---|---|
| A | $\Delta\,\Delta S+\tfrac12\Gamma\Delta S^2+\nu\Delta\sigma+\Theta\Delta t$ | 3rd along pure spot (and diffusive Δt∝ΔS²); 2nd on joint moves |
| B (default) | A + $\rho\Delta r+\varepsilon\Delta q+\text{vanna}\,\Delta S\Delta\sigma+\tfrac12\text{volga}\,\Delta\sigma^2+\text{charm}\,\Delta S\Delta t$ | 3rd along (S,σ) with Δt=Δr=Δq=0; 2nd otherwise (GP-16, GP-26) |
| B+ ([X], off by default, BS European) | B + $\text{veta}\,\Delta\sigma\Delta t+\tfrac12\Theta_{tt}\Delta t^2$ | 3rd in (S,σ,t) with Δr=Δq=0 |
| avg (`level=None`) | $\tfrac12(g_0+g_1)\Delta x$ for Δ,ν,Θ,ρ,ε; no 2nd-order term; info `delta_convexity` | 3rd (trapezoid on $\int\nabla V\cdot dx$); `point_in_time=False` |

Rules:
- avg is exclusive of every level (GP-04).
- The `delta_convexity` label is "gamma + ½vanna + ½charm + ½(∂Δ/∂r)ΔSΔr + ½(∂Δ/∂q)ΔSΔq" (GP-25).
- `vega_kind ≠ "sigma"` with Δσ ≠ 0 raises (HP-28).
- A Greek that is None contributes exactly 0 where its move product is 0, and NaN (listed in `missing`) where the
  product is nonzero.
- `bsm_theta_tt` uses a central τ difference: relative error about 2.5e-8 at τ=.05, about 0.6% when h=τ/10.
- Also exported: `TRUNCATION`, `DELTA_CONVEXITY_LABEL`.

**`states` and `revaluation`.**
- `factor_states` returns `FactorStates` over the factors ("t","S","sigma","r","q"). `self_consistent_iv` inverts
  marks for BS-European rows.
- Revaluation functions: `full_revaluation`, `stepwise_attribution` (configurable `order`, with `split_spot` into
  `spot_delta` and `spot_gamma_higher`) and `shapley_attribution`. All return `RevalResult`.
- Generic cores take a $(2^k,k)$ subset matrix and one batched pricing call:
  - `shapley_core`: $\varphi_i=\sum_{A\subseteq F\setminus\{i\}}\frac{|A|!(k-|A|-1)!}{k!}[V(A\cup\{i\})-V(A)]$;
  - `stepwise_core`.
- Defaults: k=5, which means 32 pricings per position.
- A moving factor not in the list becomes component `other`, flagged `unlisted_factor_moved` (GP-11).
- **Telescoping tolerance:** 1e-12·max over subsets |V(A)|·|N|. This is the GP-19 clarification; the contract's
  max(|V0|,|V1|) scale is not attainable.
- **GP-11 golden** (K=95, τ0=.5, S 100→101, σ .30→.31, r .05→.051, q .02→.025): full 0.751987041771.
  - Step-wise: t −0.0248521486, S 0.6642149942, σ 0.2528819710, r 0.0274072587, q −0.1676650335.
  - Shapley: t −0.0247720098, S 0.6603641248, σ 0.2547530753, r 0.0270879288, q −0.1654460774.
  - Shapley equals the mean over all 120 step-wise orders to 1.1e-16.

**`variance` (TR-P3-09, -10).**
- `gamma_theta(*, gamma, theta, delta, value, S0, sigma0, dS, dt, r, q, N, value1=None) -> GammaTheta`:
  $$\text{net}=N\tfrac12\Gamma S_0^2\big[(\Delta S/S_0)^2-\sigma_0^2\Delta t\big],\qquad\text{carry}=N(rV_0-bS_0\Delta_0)\Delta t.$$
  - The identity gamma_pnl + theta_pnl = net + carry holds under the BS PDE (GP-03).
  - Golden: V0 = 10.392429683992, Γ0 = 0.020068367113, gamma P&L 0.028998790478, theta P&L −0.021279107284, carry
    −0.004097286126. Identity holds to 1.24e-15.
  - With `value1`, the one-period delta-hedged explain [X] is
    $N[(V_1-V_0)-\Delta_0\Delta S]-N(V_0-\Delta_0S_0)(e^{r\Delta t}-1)-N\Delta_0S_0(e^{q\Delta t}-1)$. Minus net, it
    is third order under diffusive scaling (slopes 2.959–3.039).
- `hedged_pnl_ledger(paths, *, K, T, r, q, sigma_implied, right, N, cost_rate=0.0, discount="fv") -> LedgerResult`:
  - point-in-time rebalancing on $S_i$ only;
  - cash financed at r, with the dividend owed on the short hedge;
  - costs always charged on |N|;
  - requires P-labelled `GBMPaths`.
- Accumulator (GV-14): $\sum_ie^{r(T-t_{i+1})}\tfrac12N\Gamma_I S_i^2[(\Delta S_i/S_i)^2-\sigma_I^2\Delta t]$.
  - RMS(ledger − accumulator) decays like $\Delta t^{0.73\text{–}0.79}$, below 1 because of the near-expiry gamma
    singularity.
  - Mean agreement within Bonferroni bands, with a 2e-5·S0 floor.

**`infographic` (TR-P3-11, -12).**
- `INFOGRAPHIC_F1` mirrors `data/fixtures/greek_pnl_infographic.json` verbatim.
- `INFERRED_SIGMA` $=\sqrt{-2\Theta/(S^2\Gamma)}=\sqrt{0.292}=0.540370243444252$ and `INFERRED_TAU`
  $=\nu/(S^2\sigma\Gamma)=0.138793726912051$ (GP-05).
- `reproduce_infographic` reproduces all 16 rows (OBSERVED, INFERRED and PROPOSED tags). The combined row is
  58.00000000000001 at approx rel 1e-12. `ConventionSet(time_basis=252)` gives raw θ −20.16 and flags a mismatch.
- **`taylor_accuracy_table`** is the corrected §9.6 table (GP-08, GP-22). Rows (ΔS, Δσ) → full / A / true B:
  - (+1, 0): 47.0335339505 / 47.1080494399 / 47.0686160971;
  - (−10, +.05): −384.0103139020 / −375.4546382202 / −378.7918388872.
- **`infer_bs_parameters`** (A11, R-approx) is a diagnostic only. Its joint solve gives σ 0.525317, τ 0.142771, and
  it checks the quoted Δ (GP-23).

**`result`, `events`, `report` (TR-P3-15, -16).**
- `AttributionConfig` (frozen) holds `method` ∈ {taylor, stepwise, shapley, full}, `level`, `greek_eval`,
  `vol_move`, `actual_source`, `step_order`, `factors`, `split_spot`, `iv`, `tau_source`, `cross_check`,
  `gamma_theta` and `short_dated_tau`.
- `AttributionResult` is long-format: `columns`, `select`, `has_flag`, `pivot`, `totals`. It carries a uint32 flag
  bitmask over 17 `_schema.FLAGS`.
- `report.attribute(book0, snap0, snap1, *, config, policy, book1, trades, settlement, fund_cash, dividends, seed,
  check_as_of=True)` is the entry point. Residual = actual − Σ explain, always reported and never forced to 0.
- **Event buckets:**
  - held quantity $n_{held}=\text{sign}(n_0)\min(|n_0|,|n_1|)$ when the signs agree;
  - closed_trade $n_cM(P_c-V_0)$, new_trade $n_oM(V_1-P_o)$;
  - intraperiod_trading and fees;
  - expiry $N[\text{payoff}(S_{settle})-V_0]$;
  - financing $\text{cash}_0(e^{r\Delta t}-1)$;
  - dividends.
- **NAV identity** (`diagnostics["nav_identity"]`): ΔNAV = Σ held actual + Σ events + Σ cash.
- **Edge routing:** expired → expiry bucket; short-dated → Taylor plus a `model_revaluation` info row; IV failure
  → NaN plus flag. No route returns a plausible-looking number silently.
- `ExplainThresholds` has no defaults; `provisional(abs_floor)` uses rel 5%.

##### 3.4 Visualisation, notebook, fixtures

**`dlab.viz.attribution`** (lazy; matplotlib is imported inside each function):
- data objects: `sign_table_data`/`SignTable` (F3), `value_curve_data`/`ValueCurve` (F4), `waterfall_data`/
  `Waterfall` (F5);
- plots: `plot_sign_table`, `plot_value_curve`, `plot_waterfall`, `plot_taylor_error_heatmap`, `save_figure`.
- **F3** marks the positive-Θ counterexamples: a deep-ITM call with q=.08 has Θ = +8.587432/yr, and a deep-ITM put
  has Θ = +4.738419/yr.

**`notebooks/greek_pnl_attribution.py`** is a headless `# %%` script. In order, it:
1. prints the infographic reproduction (58);
2. prints the A11 report;
3. prints the corrected §9.6 table;
4. attributes a four-leg structure (+C100, −C110, −P95, +P85, ×100) plus 100 shares, Thu 2026-11-19T21:00Z → Fri,
   with Taylor B, Shapley and full revaluation;
5. prints the GP-26 Level A vs Level B residual table.

**Outputs:** `docs/figures/greek_pnl/f3_sign_table.png`, `f4_delta_gamma.png`, `f5_waterfall.png`,
`taylor_error_heatmap.png`. F5 shows the four-leg structure, because the infographic's 58 is not a consistent BS
state (GP-23).

##### Validation and review fixes

- **Suite:** 6140 passed, 20 skipped on numpy 2.5.5; 6104 passed, 22 skipped on 1.26.4. Phase 3 added 1659
  tests.
- **Exit-criteria test:** `infra/test_p3_contract.py`, written independently from the contract text, killed 4 of
  4 library mutants.
- **Order acceptance:**
  - Level A pure-spot slopes 2.926–3.060 over a narrow 1%→0.125% window (GP-24);
  - Level B joint-ray slopes 2.927–3.047, while Level A is ≤ 2.6;
  - B+ 2.987–3.057;
  - avg 2.936–3.023;
  - GP-26: Level B beats Level A on 16/16 Δt=0 rays at h=.125, but on only 9–12/16 with Δt = 1/365.
- **Major review findings fixed** (before → after):
  - **R1-01:** the ledger priced the premium at τ=T instead of T−t₀. A 0.1 clock shift moved P&L by 1.10878 →
    2.8e-14.
  - **R2-F1:** silent NaN Taylor surfaces on base-Greek engine failure now name the position.
  - **R2-F2, R3-EXP-02:** stale τ. A Friday book revalued Monday silently used τ=0.5 (6.307635154954198). It now
    raises "stale tau", and with `expiry_at` it gives 6.250907296929. The Hull book reprices at 20/52 − 3/365:
    2.3650076396 / 2.4328164677.
  - **R3-EXP-01:** a typo policy key was silently ignored and now raises.
- **ERRATA:** GP-24…27 added; GP-08, MS-11 (200×) and GP-19 clarified. 275 numbered entries in total.

##### Deviations, limitations, deferred items

**Deviations:**
- **L6:** ids on `BookRow`/`Book`, not `core.Position`. Book-level work covers Option and Equity rows only.
- `discount="pv"` uses $e^{-r(t_n-t_0)}$.
- `split_spot` replaces `spot` rather than adding to it.
- `price_positions` records unmatched policy keys instead of raising.

**Limitations:**
- Level B is third order only on Δt=0 rays.
- Model-parameter vols are frozen; recalibration comes in P7.
- IV inversion is BS-European only.
- MC carries the SE of revalued values, not a paired P&L SE.
- One flat rate and continuous q per snapshot.
- Vol shocks are absolute and unfloored.
- Non-BS engines are slow under Shapley.
- Timings: `attribute` with Taylor B over 1e5 positions takes 1.8 s, plus Shapley 3.5 s.

**Deferred:**
- data-gated backtests and threshold calibration;
- sticky-delta vol moves and recalibration (P7);
- discrete dividends and the escrowed lattice (P5);
- generic instruments and structures (P4);
- the P-scenario VaR (P8);
- surfaces and shadow Greeks (P6);
- converting `vol.implied_vol` to R1/D-inf (owner question q24).

**Open owner questions:** 14 numbered defaults, including:
- the short-dated threshold;
- whether to keep B+;
- `actual_source`;
- gross netting;
- parity label "traded" vs "Q-model-free";
- the frozen-vol policy L4a;
- absolute vol shocks.


### C.2 Phases 4–5: defined-outcome structures; model-free variance, Merton-73, BS-73 corporate

Sources read for this write-up: `IMPLEMENTATION_PLAN.md` (§1.4, §3 component cards, §4 Phase 4 / Phase 5 bullets and
deviations), `CHANGELOG.md` entries v0.5.0 and v0.6.0, `docs/contracts/phase4_contract.md` and `phase5_contract.md`,
`docs/conventions.md` §9–§10, `docs/TRACEABILITY.md` (rows TR-P4-01…TR-P4-20, TR-P5-01…TR-P5-53),
`docs/variance-swaps-reference.md`, `docs/audits/bs1973_audit.md` §6, `docs/papers/1973-*.md` ("dlab implementation"
sections), `specs/ERRATA.md` (DO, VS, ME, BS, MS entries), and the public `__all__` lists of `src/dlab/structures`,
`varswaps`, `structural`, `diagnostics`, `measures.py` and `models/{paths,perpetuals,barriers,exercise}.py`. Numbers
below are quoted from those documents (the contract goldens come from independent test oracles, never from the code
under test).

General conventions that both phases inherit (from earlier phases): numpy + scipy core only; raw-calculus Greeks
(θ = ∂V/∂t per calendar year, vega per 1.00 σ), opt-in (`greeks=False`); ACT/365F time; every result carries a measure
label from {`Q`, `Q-model:<id>`, `Q-model-free`, `P`, `P-forecast:<model>`, `traded`}; results that mix labels carry a
per-field `measures` mapping instead of a single `measure`; R1 return shapes (0-d in → Python float; ndim ≥ 1 →
broadcast ndarray); R2 Dirac gamma → NaN plus a warning; R3 default seed 0 with `seed=None` replay; D-inf (±inf raises
naming the argument); result types are frozen keyword-only dataclasses with `eq=False`, read-only mappings and
read-only array copies, and a `units` entry for every numeric field; typed exceptions subclass `ValueError`; tests use
mixed tolerances or Bonferroni MC bands, never exact float equality; specs are immutable and corrections live in
`specs/ERRATA.md` (decision D8).

---

#### PHASE 4 — Defined-outcome structures engine (`dlab.structures`, v0.5.0)

##### 4.1 Purpose and economic motivation

A defined-outcome ("buffer") ETF holds a package of FLEX options on an index plus a cash sleeve, struck at the start
of an outcome period so that over that period the fund delivers upside up to a cap and absorbs the first X% of losses
(the buffer). In `dlab` the canonical four-leg package is, in role order `(deep, buffer_start, buffer_end, cap)`:

| role | position | strike |
|---|---|---|
| deep | long call | K_d = 0.01·L (a "synthetic stock" leg) |
| buffer_start | long put | K_a = 1.00·L |
| buffer_end | short put | K_b = 0.90·L |
| cap | short call (the "plug") | K_c, solved |

The deep call replicates the index (C(K_d) ≈ S e^{−qT} − K_d e^{−rT}), the put spread (K_a − K_b) supplies the buffer,
and the short call is the plug: its strike is solved so the package costs a budget fraction m (the ticket
"Multiplier", e.g. 0.9889) of the reference; the residual (1 − m) is held as cash. The cap is K_c relative to the level.

Two owner decisions shape the semantics:

- **D6 (cap basis).** A structure has three independent levels: the **pricing (execution) spot** (held by the pricer,
  never inferred — lead default S1), the **budget reference** `ref`, and the **strike-setting level** L
  (`strike_setting_level`, default `ref`). Budget = m·ref; fixed strikes K_d, K_a, K_b = ratio·L; the solver bracket
  (default (1.01, 3.0)·L, expandable by doubling up to 10·L) is in ratios of L; the cap is reported on both bases with L
  primary: `cap_vs_level = K_c/L − 1`, `cap_vs_reference = K_c/ref − 1`. On Ticket B (ref 734.53, L 739.17) the two
  observed caps differ by 73.96 bp: 17.0894% vs L, 17.8291% vs ref (ERRATA DO-11). D6 is realized through the
  `BufferCapTerms` fields `reference` / `strike_setting_level`, not as `solve_plug` arguments (deviation 10).
- **D7 (cash sleeve).** sleeve_t = (1 − m)·ref·e^{(r_s − e)·t} per reference share; r_s is the structure's
  `sleeve_rate` or, if None, the pricing rate r of the call (source recorded as `"terms"` / `"pricing_rate"`), held
  constant over [0, t]; e = `expense_rate` is a continuous drag on the sleeve only (≥ 0, default 0). D7's "S0" is read as
  ref (deviation 11). Fund NAV per reference share = package + sleeve(t). The spec's static (1 − m)·S0 sleeve is the
  special case r_s = e = 0 (ERRATA DO-18).

The inception identity — package = m·ref and NAV per reference share = ref, both to 1e-8·ref — holds **at any pricing
spot**, including spot ≠ ref (lead default S1).

Two fixture tickets (tagged OBSERVED / INFERRED / SPEC / PROPOSED, S13; mirrored by
`data/fixtures/defined_outcome_tickets.json`):
- **Ticket A:** trade 2026-07-17, expiry 2027-07-16 (T by dates 364/365), ref 745.38, m 0.9889, 15,997 contracts; ratios
  off the reference.
- **Ticket B:** trade 2026-05-19, expiry 2027-05-21 (T = 367/365 ≈ 1.0055), ref 734.53, m 0.9889, 206 contracts,
  observed strikes 7.39 / 739.17 / 665.25 / 865.49; L = 739.17 is INFERRED (the strikes are 0.01/1.00/0.90 × 739.17 to
  rounding, DO-11).
- **Shared mock (PROPOSED):** S0 = ref = L = pricing spot = 745.38; r 0.042, q 0.0118 continuous; T = 1.0
  (`term_years`); m 0.9889; K_d 7.4538, K_a 745.38, K_b 670.842; skew marks (atm 0.16, slope 0.55, floor 0.09) with
  F = S0·e^{(r−q)T} = 768.2338319210 frozen; forward intrinsic of the deep leg 729.4889822720; budget 737.106282;
  static sleeve 8.273718.

##### 4.2 Components (module, public names, math, decisions, validation)

`dlab.structures` has 67 public names at v0.5.0 (the package `__all__` today also lists `QuoteLadder`, `LadderPricer`,
`LadderArbitrageError`, added in Phase 6). Constants live in `structures/_schema.py`.

###### 4.2.1 `structures._schema` — constants, units, typed exceptions
`CONTRACT_MULTIPLIER` = 100.0 (the only place the number appears; USD amounts use N = side·contracts·100), `BP` = 1e-4,
`DEFAULT_BRACKET`, `BRACKET_EXPANSION_CAP`, `DEFAULT_XTOL`, `BUDGET_RTOL` (1e-8), `MONOTONICITY_POINTS` (400),
`MONOTONICITY_RTOL`, `DEEP_LEG_ATOL` (1e-6), `DEEP_LEG_RTOL_GRID` (1e-5), `DEEP_LEG_MIN_LOG_MONEYNESS` (3),
`METHOD_CHECK_BP` (5), `CLOCK_ATOL` (1e-12 y), `T3_SPOT_SHOCKS`, `T3_VOL_SHOCKS`, `SMILE_RATIOS`,
`STRUCTURE_TIME_OF_DAY` (20:00 UTC), `VOL_MOVE`, `DOLLAR_KEYS`, `UNITS`, `EMPTY`. Exceptions: `StructureError`
(ValueError) → `PlugExistenceError` (`.case` ∈ a–d, `.c_star`, `.threshold`, `.detail`), `DeepLegError` (`.kind`,
`.check`, `.pricer`), `MarksArbitrageError` (`.max_increase`, `.at_K`, `.grid`), `ClockError` (`.kind`, `.clock`,
`.values`). Tests read attributes, never message text. A tokenize scan forbids `/365`, `/252`, `*100`, `/100`,
`*0.01` in `dlab/structures` (one calendar day is `1.0 / daycount.DAYS_PER_YEAR`). No RNG and no `seed` anywhere
(S12: deterministic package).

###### 4.2.2 `structures.definitions` — terms, clocks, results
`Leg`, `BufferCapTerms` (ratio terms, plug solved; `fixed_legs`, `bracket_strikes`, `term`, `level`, `budget`,
`trade_instant`, `expiry_instant`), `SetStructure` (dollar terms, all four strikes set; `from_terms`,
`from_dollar_strikes`, `ratios`, `elapsed`, `remaining_at`, `resolve_clock`, `sleeve_at`, both caps), `Clock`,
`structure_instant`, `sleeve_value`, and result types `LegRow`, `RollResult`, `MarkResult`. The spec's single
`strike_convention` field is replaced by two classes (S16, deviation 3).

**Clocks (S3, S4).** Date-only inputs are stamped at 20:00Z (16:00 New York EDT) by the single classifier
`structure_instant`; true instants pass unchanged. T_term = `term_years` if given (clock `"term_years"`; the T1/T2 mock
anchors use 1.0), else `year_fraction(trade, expiry)` (clock `"dates"`: Ticket A 364/365, Ticket B 367/365). Every
solve, mark and grid requires |pricer.T − T_remaining| ≤ 1e-12 y (`ClockError` naming both). A `t_elapsed`-only clock
stamps as_of = trade instant + t (µs-rounded) — the design-critique blocker: stamping the trade instant shifted the F5
grid base by −91,787.27 USD. Clock enforces T_remaining = max(T_term − t, 0).

###### 4.2.3 `structures.marks` — strike-only vol marks (sticky-strike)
`VolMarks` protocol (`__call__(K)`, `shifted(dv)`, `name`), `FlatVol` [M], `LogMoneynessSkew` [H] with
σ(K) = max(atm − slope·ln(K/F)·atm, floor), F a **frozen constructor argument** (ERRATA DO-17; `at_forward` computes
F = S e^{(r−q)T} once; `with_forward`, `with_params`), `PerLegMarks` [H] (strike and vol arrays, declared interpolator
`linear_logk` | `pchip_logk` in ln K, `extrapolation=None` raises outside the nodes, `"flat"` holds ends; deviation 9),
`ShiftedMarks` (σ + dv; negative result raises), `CalibratedSurfaceAdapter` (stub raising NotImplementedError, P7).
Marks never see spot, so a spot bump cannot move σ(K): results carry `vol_move="sticky_strike"`. Mock values:
σ(0.9 S0) = 0.171929, σ(S0) = 0.162658, σ(1.1568 S0) = 0.149840, σ(0.01 S0) = 0.567913 (harmless: deep-leg vega
≈ 9.5e-14). A sticky-strike test shows a re-anchoring mutant moves σ by 0.55·0.16·ln 1.02 = 1.74263e-3. PCHIP keeps
vols monotone, not call prices convex (DO-20). Masked-array strikes raise (review R2-F3).

###### 4.2.4 `structures.pricing` — five adapters and the deep-leg guard
`PackagePricer` protocol (spot, r, q, T, `measure`, `model_id`, `vega_kind`, `vol_basis`, `has_marks`, `deep_leg_tol`,
`price(K, right, *, role)`, `leg_sigma`, `pricer_spec()`, `with_market`). Adapters:

| adapter | kind | measure / vol_basis | notes |
|---|---|---|---|
| `BSMarksPricer` [M] | model | `Q` / `bs_iv` | role-keyed `leg_marks` overrides (DO-03 bump semantics); prices through `greeks.bsm` |
| `LatticePricer` | method-check | `Q` / `bs_iv` | `binomial.price` CRR or LR (LR requires odd steps; default 801) |
| `FDMPricer` | method-check | `Q` / `bs_iv` | Crank–Nicolson + Rannacher; `n_space`/`n_time` required keywords; **one strike per engine call** |
| `MertonPricer` | model | `Q-model:merton` / `model:merton:sigma` | σ, λ, μ_J, δ required |
| `HestonPricer` | model | `Q-model:heston` / `model:heston:sqrt_v0` | adaptive quadrature (never `u_max`/`n_nodes`); `vega_kind="sqrt_v0"`; `feller` = 2κθ − ξ² |

Why per-strike FDM (DO-02 clarification): pricing puts at K = [K_d, S0, 0.9 S0, 866] in **one** chain call at 301×200
gives errors 0.0 / −0.2547 / −0.0965 / +0.0815 vs BS, because K_d widens the spatial grid, while per-strike calls give
≈0 / −6.498e-3 / −9.371e-4 / −7.808e-4.

`variance_matched_sigma(σ_atm, *, lam, mu_j, delta, eps=1e-8, allow_floor=False)` [H]: σ_diff = √(σ_atm² − λ(μ_J² +
δ²)), raising on a binding floor unless `allow_floor=True` (deviation 8; the spec's `sqrt(max(·, ε))` floors silently).
For the mock Merton row (λ .5, μ_J −.08, δ .15): 0.10559356041.

**Deep-leg guard (S5; ERRATA DO-26).** `deep_leg_check(pricer, strike, *, role="deep") -> DeepLegCheck` never raises.
It applies when ln(F/K_d) ≥ 3, always records forward intrinsic FI = S e^{−qT} − K_d e^{−rT} (`Q-model-free`) and the
implied deep put C(K_d) − FI (genuine value, not error), and compares against an engine-appropriate reference:

| engines | reference | tolerance | nature |
|---|---|---|---|
| BS marks, lattice (`bs_iv`) | BS closed form at the leg's σ | 1e-6 absolute | exact reference; lattice error ∝ S so its domain shrinks with S |
| PDE grid (`bs_iv`) | BS closed form at the leg's σ | 1e-5·S | exact reference; error is spatial ε = S e^{−qT}·T·dx²·[(r − q)/6 − σ²/24] |
| Merton, Heston | forward intrinsic | 1e-6 absolute | negligibility assumption, not an identity |

Failure kinds: `"vs_reference"` (a `bs_iv` engine misses, or any engine returns NaN — with the engine's own warning
texts in `diagnostics["engine_warnings"]`), `"arbitrage"` (model engine below FI − tol: DO-01), `"negligibility"`
(model engine above FI + tol, possibly genuine fat-tail value). `solve_plug`, `mark_structure`, `compare_engines` take
`on_deep_leg="raise"` (default) or `"flag"`. Why DO-26 replaced the plan card's two-sided 1e-6 test against FI: genuine
deep put values are not negligible at high leg vol or fat left tails — BS σ .9: 1.4022e-6; σ 1.0: 2.2928e-5; mock skew
at slope 1 (σ(K_d) 0.901659): 1.4794e-6; Heston (κ 1, θ .04, ξ 1, ρ −.9, v0 .04, T 1): 1.4712e-5; same at T 2: 8.8806e-4.
And FDM 301×200 has +3.3606e-3 residual at T1 (auto grid +1.89e-4), infeasible at 1e-6. T1 engine residuals vs FI: BS 0,
Merton −2.3e-13, adaptive Heston 4.4e-12, CRR-801 4.06e-11, LR-801 5.17e-11, **legacy Heston GL-160 −8.0345**.

`SmileResult` / `implied_smile(pricer, strikes)` inverts calls with `implied_vol(return_info=True)`. Mock smiles (K/S0
0.70 / 1.00 / 1.30): flat .16; skew .19404 / .16266 / .13957; Merton .20093 / .15033 / .14374; Heston .23315 / .14774 /
.10908. Blotter IV of the deep leg is always None (`iv_code` `"deep_leg_suppressed"`, S7): under BS at K_d = 0.01 S the
price equals the lower bound exactly in float and `implied_vol` returns `at_lower_bound`.

###### 4.2.5 `structures.bridge` — a structure as a four-row Book (S10)
`structure_book`, `structure_policy`, `structure_snapshot`, `price_structure`, `StructurePricing`. A structure is four
European `Option` rows sharing `structure_id` in a Phase-3 `dlab.exposure` Book (quantity side·contracts, multiplier
100), so blotter values, IVs and Greeks come from `price_positions`, and dollar Greeks come **only** from
`exposure.aggregation.aggregate` (keys `DOLLAR_KEYS`: delta_dollars, gamma_pnl_1pct, cash_gamma_1pct under
`ConventionSet(gamma="cash_1pct")`, vega, theta, rho, rho_b, epsilon; never `gamma_usd`; DO-22). No new Instrument
type; a fund reset is a new `solve_plug` on next-period terms (deviation 1). This closed Phase-3 deferrals DO.C10 /
DO.C12 (package Δ 0.546303 at mock inception; the T3 grid on Ticket B).

###### 4.2.6 `structures.roll.solve_plug` — the plug solve
```
solve_plug(terms, pricer, *, bracket=DEFAULT_BRACKET, xtol=DEFAULT_XTOL, greeks=False, order=1,
           conventions=ConventionSet(), on_deep_leg="raise") -> RollResult
```
Algorithm, in order: (1) validate (0 < deep < buffer_end < buffer_start < bracket[0] < bracket[1] ≤ cap; the
revision-1 blocker `1 < buffer_start` had rejected the default 1.00) and the clock; (2) price the fixed legs once off L
(C_d, P_a, P_b); (3) deep-leg check before anything else (and since review R3-06, the checked C(K_d) must equal the C_d
used in the credit to 1e-15 relative); (4) credit fixed = C_d + P_a − P_b, budget = m·ref, c* = fixed − budget;
(5) existence (ERRATA DO-06): case a c* ≤ 0 ("no short call needed, cap unbounded"), case b c* ≥ S e^{−qT}
("unattainable"); (6) uniqueness pre-check (S6): a 400-point call-spread grid over [K_lo, bracket[1]·L] for
strike-dependent marks, refusing any increase of C(K) above 1e-12·L (`MarksArbitrageError`), plus 3 probes for every
pricer; (7) case c C(K_lo) ≤ c* ("plug below K_lo (cap < lower-bracket ratio): lower K_lo" — never "budget
unattainably small"); (8) expansion hi ← min(2·hi, 10·L) while g(hi) < 0, case d at 10·L, with the S6 grid rerun on the
expanded range; (9) `brentq` on

  g(K) = fixed − C(K; role="cap") − m·ref  (increasing in K when C is strictly decreasing),

at xtol_eff = min(xtol, ½·1e-8·min(ref, L)) (DO-12 review clarification); (10–11) two NaN-safe budget post-checks
(adapter path and Book path) at 1e-8·ref; caps on both bases. A solve never returns a root it could not verify.

Root uniqueness: dC/dK = −e^{−rT}N(d2) + vega·σ′(K); with slope s ≥ 0, σ′ ≤ 0 and C strictly decreases. At the mock
plug dC/dK = −0.214369 (−0.190816 from −e^{−rT}N(d2), −0.023552 from vega·σ′). At xtol 1e-6 the budget residual bound is
0.214369·1e-6 = 2.1e-7 ≪ 7.45e-6. DO-06 regimes under the mock skew: c* ≤ 0 iff m ≥ 1.00873426; unattainable iff
m ≤ 0.02046491; plug below 1.01 S0 iff m ≤ 0.93526003; C(3 S0) = 7.8e-32 so expansion cannot trigger under the floored
skew; slope −3 is call-spread arbitrage (max increase +1.0355e-2; first failing slope on a 0.25 grid is −2.75).

**T1 anchors (invariant item 11; |Δcap| ≤ 1e-8 vs the runtime oracle `_p4_oracle`; 4-dp strings are documentation,
S15):**

| engine | plug | cap | tag |
|---|---|---|---|
| BS flat 16% | 866.267118 | **16.2182%** (0.1621818641) | R-exact |
| CRR-801 | 866.196911 | 16.2088% | method-exact (DO-02) |
| LR-801 (control) | 866.267129 | 16.2182% | |
| FDM CN 301×200, per strike | 866.279184 | 16.2198% | grid-dependent |
| BS skew | 862.2231188 | **15.6756%** (0.156756444784) | R-exact |
| Merton (σ_d from `variance_matched_sigma`) | 862.825872 | **15.7565%** (0.157565097) | R-exact; σ_d = 0.1055936 gives 0.15756512, same 4 dp |
| Heston κ 2, θ = v0 .0256, ξ .5, ρ −.7 (Feller −0.1476) | 848.306606 | **13.8086%** (0.138086086) | corrected, DO-01 |

**ERRATA DO-01 (the headline correction).** The spec's Heston row (plug 921.41, cap 23.6158%, "expected to be far off …
not a bug") was a quadrature artifact of the legacy pricer: 160 Gauss-Legendre nodes on (0, 200] misprice the 1%-strike
deep call (721.454 vs FI 729.489, −8.03/share) because the integrand oscillates at frequency ln(F/K) ≈ 4.64 (period
1.36) while the mid-interval node spacing is ≈ 1.96. With a converged integral (n_nodes ≥ 400 or the Lewis single
integral) the Heston cap is **13.8086%** — below the marks cap, not above. DO-14/DO-15 required the deep-leg check; the
heston pricer itself was fixed in Phase 1 (adaptive φ_max, graded panels, Lewis oracle). A test pricer wrapping the
legacy `heston.price(..., u_max=200, n_nodes=160)` is refused with `DeepLegError(kind="arbitrage")`, residual −8.0345.

Other `solve_plug` acceptance: mock skew c* 14.78406176, fixed 751.89034376, P_a 36.88783434, P_b 14.48647285; flat c*
16.368483. Edge cases vs the oracle: r = q = 0 → plug 788.464159, cap 5.780160%; r 0, q .0118 → 7.142121%; r = q = .03 →
19.097989%; T 7/365 → case c (c* 7.031180 > C(1.01 S0) 3.662123); T 91/365 → 2.700586%; a NaN-returning pricer inside
(860, 870) raises from inside g during brentq. Ticket A by dates (364/365) with a T 1.0 pricer → `ClockError`; with
matching T, cap 15.623342%. **T4 known-plug recovery:** plant K* = 1.15·L, set m* = (fixed − C(K*))/ref from the same
pricer, and assert |K_plug − K*| ≤ 2·xtol, |cap − 0.15| ≤ 1e-8 for every T1 pricer plus the Ticket-B D6 pricer (BS skew
m* 0.9874110424; D6 m* 0.9934165221). **D6 rows** (Ticket-B ratio terms, mock skew, F = spot·e^{(r−q)T}):

| spot | budget | plug | cap vs L | cap vs ref |
|---|---|---|---|---|
| 734.53 | m·ref | 845.8980 | 14.4389% | 15.1618% |
| 739.17 | m·ref | 836.4707 | 13.1635% | 13.8784% |
| 739.17 | m·L | 855.8137 | 15.7804% | 16.5117% |
| 734.53 | m·L | 869.1608 | 17.5861% | 18.3288% |

Package Greeks at mock inception (per share; rtol 1e-9): V 737.106282, Δ 0.546303, Γ −0.00173293, vega −147.685025 per
1.00 σ, θ +30.122914 per year, ρ −329.903080; Ticket-A dollarized (1,599,700 shares): delta_dollars 651,402,961.54,
gamma_pnl_1pct −77,009.807, vega −2,362,517.34, theta +132,020.89, cash_gamma_1pct −15,401,961.35 (rtol 1e-12 vs hand
arithmetic on oracle Greeks). ERRATA DO-05: per-leg deltas are +0.988269 / −0.390106 / +0.188702 / −0.240562 (Σ
0.546303); the spec's +0.99/−0.42/+0.24/−0.30 sum to 0.51 and are inconsistent; flat-16% gives Σ 0.525369.

###### 4.2.7 `structures.mark` — daily mark, payoff, mark curve
`mark_structure(structure, pricer, *, valuation=None, t_elapsed=None, greeks=False, order=1, conventions=…,
on_deep_leg="raise") -> MarkResult` (takes a pricer object and defaults to `greeks=False`, deviation 5);
`payoff_profile(structure, *, S_T, pricing_rate=None) -> PayoffProfile`; `mark_curve(structure, pricer, *, spots, …)
-> MarkCurve`. Outputs: package value, sleeve, NAV per reference share, `options_nav_usd`, `cash_sleeve_usd`,
`fund_nav_usd`, and outcome fields `cap_remaining_vs_spot`, `cap_vs_level`, `cap_vs_reference`,
`buffer_start_distance`, `buffer_end_distance`, `spot_vs_reference`, `spot_vs_level`, `T_remaining`.

Expiry NAV (contractual, `Q-model-free` + `traded`): nav_T(S_T) = Σ side_i·payoff_i(S_T) + sleeve_T, with closed-form
plateaus (ERRATA DO-04, DO-19 under D7):

  upside = (K_c − K_d + sleeve_T)/ref − 1;  buffer = (K_a − K_d + sleeve_T)/ref − 1;
  shift below K_b = (K_a − K_b − K_d + sleeve_T)/ref.

DO-04 corrected the spec's upside bound "cap + (1 − m)" to cap + (1 − m)e^{(r_s−e)T} − K_d/ref (deep call pays
S_T − K_d): mock static plateaus 15.785644% / +0.110000% / +10.110000% (not 16.7856% / 0 / 10%); with D7 at r_s = 4.2%
(sleeve_T 8.62861482) 15.833257% / +0.157613% / +10.157613%. Ticket B (actual strikes): static 17.933002% / +0.735611% /
+10.167493%; D7 over 367/365 17.980882% / +0.783490% / +10.215372%.

**F5 mark (approximate replication; inferred r, q, slope, floor, F):** Ticket-B structure at 2026-07-18, F5 skew pricer
(atm .155, slope .55, floor .09, F frozen at 745.38·e^{(r−q)T}, T = 307/365): package 741.508065, Δ 0.584192, sleeve
8.209769 (t = 60/365, r_s .042), NAV 749.717834 (static sleeve: 8.153283 / 749.661348), options_nav_usd 15,275,066.13,
cash_sleeve_usd 169,121.24, cap_remaining_vs_spot 0.161139, cap_vs_reference 0.178291, cap_vs_level 0.170894.
`measures["fund_nav_usd"] == ("Q", "traded")`; P never appears.

`mark_curve` revalues the four rows at S of shape (n, 1) with σ_i frozen at `leg_sigma(K_i)` (sticky-strike, F frozen);
since review R4-01 it refuses the engine-error deep-leg kinds before pricing (FDM σ .6 on 301×200 previously returned a
curve and a 13.26M USD grid base with only a flag).

###### 4.2.8 `structures.sensitivity` — cap curves, leg Jacobian, engine comparison
`cap_curve(terms, marks, *, over, grid, spot, r, q, T, reanchor_forward=None, …) -> CapCurve` with
`over ∈ {"atm", "slope", "rate", "multiplier"}` — a full BS-marks re-solve per point; `over="rate"` **requires** an
explicit `reanchor_forward` (S9; DO-17); typed per-point failures become NaN plus a diagnostic (deviation 6: marks plus
explicit spot/r/q/T, not the spec's `pricer_factory`). `leg_bump_jacobian(…, bump=0.01) -> LegJacobian` (DO-03: a fixed
leg sees σ(K_i)+bump at its own strike only; the cap bump shifts σ(K) for every trial plug strike; the deep call is
never touched; keyed by role, not right; parallel all-leg shift reported for contrast). `compare_engines(terms,
pricers: Mapping, *, baseline=None, …) -> EngineTable` (`EngineRow`s keyed by mapping key) and `method_check(table, *,
tol_bp=5) -> MethodCheck` (single criterion |Δcap| < 5 bp; DO-21 removed the spec's "or |ΔK| < 0.5", which is 6.7 bp).

**T2 (invariant items 4 and 11).** Base 15.6756%; +1 vol pt: deep 15.675644% (Δ 0); buffer_start 14.015418% (−1.660226
pts); buffer_end 17.025119% (+1.349475); cap 17.143854% (+1.468210); parallel 16.626082% (+0.950438).

**Item 3 (cap monotonicity on feasible grids):** atm 0.12/0.16/0.20 → 12.5529 / 15.6756 / 19.5877%; rate 2%/4.2%/6% with
F re-anchored → 11.0913 / 15.6756 / 19.6396%, F frozen → 11.2732 / 15.6756 / 19.4974%; m 0.98/0.9889/0.995 → 12.0818 /
15.6756 / 18.9356%. Slope (regression only) 0/0.25/0.55/1 → 16.2182 / 15.9449 / 15.6756 / 15.3695%. The floor
counter-example is **asserted non-monotone** (DO-13/DO-16): atm 0.085/0.09/0.095/0.10 → 11.6923 / 11.7830 / 11.3064 /
11.4898%, constant 11.5965% for atm ≤ 0.08. **ERRATA DO-27 (review R4-02)** corrected DO-16's sign rule: by the implicit
function theorem on g(K, σ_ATM) with ∂g/∂K > 0,

  sign(dK_plug/dσ_ATM) = sign(vega_C(K_c)·ds_c − vega_P(K_a)·ds_a + vega_P(K_b)·ds_b),
  ds_i = σ(K_i)/σ_ATM above the floor, 0 on it.

At σ_ATM 0.09 (cap strike on the floor) the exact form gives −168.03, DO-16's form +35.51, the re-solve −1020.05.

**Item 8 (method ≠ model):** on the mock, Δcap vs BS-flat at the row's own σ: CRR −0.94 bp, LR +0.0002 bp, FDM +0.16 bp
(each 1e-4 bp vs oracle); a synthetic 6 bp row fails. Model rows (skew 15.6756%, Merton 15.7565%, Heston 13.8086%) are
reported, never asserted beyond anchors. Greeks are never summed across engines (S8).

###### 4.2.9 `structures.scenarios` — spot × vol grid
`structure_scenario_grid(structure, pricer, *, valuation=None, t_elapsed=None, spot_shocks=T3_SPOT_SHOCKS,
vol_shocks=T3_VOL_SHOCKS, horizon=0.0, taylor_level="B", allow_large_vol_shocks=False) -> StructureGrid`, built on the
Phase-3 `exposure.scenarios.revalue_grid`; sticky-strike, F frozen, absolute parallel unfloored vol shocks; Merton and
Heston allow spot-only grids; sleeve P&L (sleeve(t+h) − sleeve(t))·contracts·100 added. **T3 golden** (Ticket B at F5,
206 contracts; rows ds −10/−5/−2/0/+2/+5/+10%, columns dv −3/0/+3 vol pts; rtol 1e-10): first row
[−926,618.38, −962,191.94, −1,015,302.64], centre row [37,869.27, 0.00, −72,751.22], last row [911,988.44, 797,387.20,
677,722.43]. Base options value = 15,275,066.13 USD (a trade-instant-stamped book would give 15,183,278.87).
**ERRATA DO-25:** the package is net short vega at every T3 spot (vega per share −70.94 / −67.78 / −93.37 / −140.45 /
−188.49 at ds −10/−5/0/+5/+10%), so up-vol loses in every row; the spec's "down-spot/up-vol is where the long puts work"
is wrong (at −10% the short 90% put is near the money and its vega dominates). Tests assert row ordering
P&L(−3) > P&L(0) > P&L(+3), never corner signs.

###### 4.2.10 `structures.fixtures`
`TICKET_A`, `TICKET_B`, `MOCK_MARKET`, `F5_MARK`, `F1_PARAMS`, `F2_PARAMS`, `ticket_a_terms`, `ticket_b_structure`,
`ticket_b_terms(observed_strikes=…)`, `mock_skew`, `f5_skew`, `mock_pricers`, `f5_pricer`, `ticket_b_d6_pricer`.
`mock_pricers()` keys: bs_flat, crr801, lr801, fdm301, bs_skew, merton, heston.

##### 4.3 Validation architecture

- **Independent oracle** `tests/_p4_oracle.py`: own BSM, CRR, LR, Crank–Nicolson PDE, Merton series, Lewis and
  Gil-Pelaez Heston; imports no dlab engine; 59-test self-test. Porting it removed a 1.08e-9 bias in the design oracle's
  Gil-Pelaez Heston (first panel at u = 1e-12); goldens use Lewis so none moved.
- **11-item invariant battery** (items 1–10 `invariant`, 11 `replication`; an AST meta-test asserts each node exists and
  is marked): (1) budget identity every pricer + Ticket-B D6 mock, ≤ 1e-8·ref; (2) g increasing, permuted brackets
  (1.01,3), (1.05,2), (1.10,1.30), (1.001,10) agree to ≤ 1.2e-10 at xtol 1e-12; (3) cap monotonicity + floor
  counter-example; (4) Jacobian signs; (5) payoff slopes ∈ {0, 1} off kinks to 1e-12 (measured 2.9e-13), continuity,
  DO-04/D7 plateaus; (6) inception identity every pricer, any spot; (7) mark → payoff as T → 0 (DO-07: T 1e-9, spots ≥ 1%
  from every strike, 1e-6 per share, measured ≤ 3.6e-8; the spec's T 1e-6 is infeasible because of carry terms ~1e-5,
  and at a strike time value ≈ 0.4 Sσ√T; the T ≤ 1e-12 branch is a separate limit test); (8) method rows < 5 bp; (9) deep
  vega < 1e-8·S (9.5e-14), Δ ∈ (0.3, 0.8) = oracle sum, dollarization = hand arithmetic; (10) marks safety (slope −3
  refused; slopes 0/.55/1/−1 pass S5 and S6; no silent `PerLegMarks` extrapolation; quote-ladder variant skipped → P6;
  deviation 2); (11) T1, T2, F1, F2 anchors plus four pre-existing library anchors.
- **F1/F2 anchors (ERRATA DO-08, DO-09):** F1 (S 100, K 105, T .5, r .05, q .01, σ .22): BS 4.9125167407; LR(201) − BS =
  −7.406702e-6 (the spec's "within 7e-6" is rounded down; < 1e-5 holds); CRR(201) − BS = +4.043070e-3; log-log
  convergence slopes CRR −0.987 ∈ (−1.2, −0.8), LR −1.976 ∈ (−2.2, −1.8). F2 (S = K = 100, T .5, r .05, q .01 — parameters
  the spec never stated): BS 22% 7.143268427414, Merton 9.155656795338, Heston 6.799271139612 (the "7.1433 / 9.1557 /
  6.7993" strings).
- **Tiers:** T0 identities (items 1, 5, 6), T1 limits (item 7 plus edge asymptotes: re-spotted to 3·K_c the package →
  (K_c − K_d)e^{−rτ} = 828.315910, to 0.3·K_b → S e^{−qτ} + (K_a − K_b − K_d)e^{−rτ} = 261.824816), T2 cross-method (item
  8), T3 replication (item 11), T4 known-outcome recovery. Parity per leg: BS rtol 1e-12, lattices 1e-9·S, FDM 1e-3·S,
  Merton 1e-10·S, Heston 1e-9·S.
- **Exit test from contract text** (`infra/test_p4_contract.py`; 3/3 library mutants killed), import-discipline test,
  labels test over 21 result/plot-data types, AST lints against vacuous `assert_close(...) and X` and float-literal
  equality.
- **Suite at close-out:** 7345 passed / 23 skipped (numpy 2.5.5), 7267 / 27 (numpy 1.26.4); +1208 test nodes; 28 test
  modules under `tests/structures/`. Traceability rows TR-P4-01 … TR-P4-20.

##### 4.4 Bugs and findings from review (before → after)

Process: design with 3 readers + 2 critics (4 blockers / 3 distinct, 10 majors, 27 minors → 37 dispositions; revision-2
blockers: default `buffer_start=1.00` rejected; forward-intrinsic guard refused correct prices; trade-instant clock),
six gated builders (G1–G6), integration G7, independent 5-area review: **42 findings, 2 major**, no blocker.

- **R2-F1 (major), FDM deep-leg domain.** The documented "1e-5·S holds for σ√T ≤ 0.5 at 301×200" was false both ways: T
  2, σ .10 (σ√T 0.14) refused at +1.015× tol; T .25, σ .9 (σ√T .45) at −1.13×. The residual is the spatial truncation
  error S e^{−qT}·T·dx²·[(r − q)/6 − σ²/24] (within 0.3% of the oracle; insensitive to n_time; ~4× smaller per doubling
  of n_space), dx = 2·max(5w, ln(S/K_d) + 3w)/(n_space − 1), w = σ√T. After: domain restated (301×200 at mock carry for
  0.05 ≤ σ ≤ 0.5, T ≤ 367/365; auto grid σ√T ≤ 0.5 for 0.25 ≤ T ≤ 5) in docstrings and DO-26; `DeepLegError` names the
  PDE spatial error and `n_space`. Guard behaviour unchanged (fails safe).
- **R5-01 (major), D6 untested in viz.** Every F3–F7 plot-data test ran on the mock where ref = L, so 8 of 13 basis
  mutations survived. After: Ticket-B tests (L 739.17 ≠ ref 734.53); 16/16 mutations killed (code was already correct).
- **R1 minors:** `term_years` clock now checked in `structure_book` / `price_structure` (a T 1 pricer 300 days after
  trade silently priced 737.1062820 → `ClockError`, T_remaining 0.178082); one end-of-clock rule per clock; bool in `t`
  raised (`t=[True, 0.5]` had priced 8.50301382); `sleeve_at` validates `pricing_rate` even when `sleeve_rate` wins.
- **R2 minors:** engine NaN cause recorded in `DeepLegCheck.diagnostics`; masked strikes raise (skew pricer priced
  34.2367 = BS(800, σ .16) while marks honoured the mask; true σ(800) 0.156434); lattice domain ∝ S stated (CRR-801 at S
  6000, σ .95 refused at −3.33e-6); Heston R1 tolerance tightened 1e-9·S → 1e-11·S.
- **R3 minors:** **R3-01** brentq tolerance did not scale with ref (ref 1: residual 7.186e-8 > 1e-8, "budget identity
  failed"; 34/225 planted small-reference cases failed → 0 with xtol_eff; converged plug 1.0599065729, cap 5.990657%);
  R3-05 Ticket-B harness accepts prices-only fills (inverted with `implied_vol`), dry run pinned at 845.887897; R3-06
  checked C(K_d) must equal the credit's C(K_d).
- **R4 minors:** mark curve/grid refuse engine-error kinds; DO-16 sign correction filed as DO-27; nested diagnostics
  read-only.
- **R5 minors:** seven vacuous `assert_close(...) and X` lines (two Phase 4, five Phase 3) split, AST lint added;
  float-literal equality in P4 tests 13 → 0; T3 headers "dv −3 vol pts".
- **Upstream perf fix:** `_util.arrays.as_float_array` builds its error text only on refusal (~0.5 µs per valid call vs
  28–300 µs); BS-marks `solve_plug` 10–12 ms → 7–9 ms.

##### 4.5 Figures, notebook, tables

`notebooks/defined_outcome.py` (headless `# %%` script, ~6.4 s; byte-identical PNGs on matplotlib 3.11.2) prints T1
(with the DO-01 note and deep-leg residuals), the method check, T2, F1/F2 anchors, the inception blotter and DO-04/D7
plateaus, the Ticket-B D6 rows (both bases, both budget bases — the m·L rows by scaling the multiplier, illustrative),
the F5 mark, and T3 with a computed DO-25 reading; it writes `docs/figures/defined_outcome/`:
`f1_binomial_convergence.png`, `f2_three_dynamics_iv.png`, `f3_cost_vs_plug.png`, `f4_defined_outcome_payoff.png`,
`f5_mark_walks_down.png`, `f6_engine_smiles.png` (plug zone computed from the engine rows: 113.81%–116.22% of ref, not
the spec's typed 112–122% band; deviation 14), `f7_cap_curves.png` (F7 endpoints atm 0.10 → 11.4898%, 0.25 →
25.1509%). `dlab.viz.structures` (lazy, never imported by `dlab`): plot-data `binomial_convergence_data`,
`dynamics_smile_data`, `cost_curve_data`, `payoff_figure_data`, `mark_walk_data`, `engine_smile_data`,
`cap_curve_panels` (with dataclasses `ConvergenceData` … `CapCurvePanels`), tables `format_blotter`, `format_t1`,
`format_t2`, `format_t3`, plots `plot_*`. **F8 (American engines panel) is not produced** (ERRATA DO-10: unverifiable —
strike grid, lattice type and FDM grid unspecified; the spec's 0.0045 / 0.0974 / 0.1210 deviations could not be
reproduced; BjS ≤ lattice holds for puts only).

Timings (reported): `solve_plug` BS skew 7–9 ms, CRR-801 ~73 ms, FDM 301×200 ~88 ms, Merton ~14 ms, Heston ~50 ms;
`mark_curve` 301 spots BS 6 ms, CRR 5.0 s, FDM 5.9 s, Heston 2.9 s; T3 7×3 BS ~10 ms.

##### 4.6 Limitations and deferred / data-gated items

- **Ticket-B reconciliation (DO.C16, data-gated).** `structures/test_ticket_b_reconciliation.py::
  test_ticket_b_plug_reconciles` is skipped ("execution-day data not supplied"), with a non-skipped wiring test and the
  runbook `docs/runbooks/ticket_b_reconciliation.md`. It uses `ticket_b_terms(observed_strikes=True)` (spec ratios
  7.3917/665.253 would build in −0.0101 plug error, −0.14 bp of cap), requires execution spot, funding rate, dividend
  yield, per-leg fills (IVs or prices), and asserts |K_plug − 865.49| ≤ an owner tolerance (proposal 0.05%·L ≈ 0.37 ≈ 5
  bp of cap); target reported conditionally (17.8291% vs ref, 17.0894% vs L); never calibrates r, q or vol to the plug.
  A custodian mark comparison (`test_custodian_mark_comparison.py`) is likewise skipped.
- **F8** deferred until parameters are specified (DO-10).
- **Guard limits:** PDE 1e-5·S refuses correct long-dated/high-carry 301×200 rows (T 2 σ .10; T 5 σ .16; r − q .08);
  Merton/Heston refuse genuine fat-tail deep-put value by default (Heston ξ 1, ρ −.9, T 1: 1.47e-5); `mark_curve` and
  the grid have no `"flag"` escape.
- **Model scope:** strike-only single-expiry marks; `LogMoneynessSkew` is a placeholder; Merton/Heston uncalibrated
  (variance matching is a heuristic); continuous q only (`DividendSchedule` not wired); one constant sleeve rate, expense
  drag on the sleeve only, no fund-level fees or shares outstanding; FLEX settlement instant (AM vs PM) open; `io.py` not
  built (TR-P4-20); no MC in structures.
- **Deferred:** QuoteLadder / LadderPricer and bounds integration → P6 (delivered there, with targeted P6 edits to
  `roll.solve_plug` and `pricing.deep_leg_check`); `CalibratedSurfaceAdapter`, model calibration to marks → P7; sticky-
  delta Greeks, Heston four-way vega, relative vol shocks, multi-period roll calendars, multi-fund rollups.
- **21 open owner questions** (CHANGELOG v0.5.0), e.g. budget basis m·ref vs m·L (up to ~3.2 cap points on Ticket B),
  rate sweeps `reanchor_forward` without a default (11.0913% vs 11.2732% at r 2%), Merton σ_diff unrounded vs 0.1055936,
  whether L = 739.17 is prior close or inception NAV, acceptance of DO-25/26/27.

---

#### PHASE 5 — Model-free variance, variance swaps, Merton-73, BS-73 corporate (v0.6.0)

##### 5.1 Purpose and economic motivation

Phase 5 groups four research threads that share infrastructure (paths, closed forms, no-arbitrage diagnostics):

1. **Model-free implied variance and variance swaps.** A variance swap pays N_var·(σ_R² − K²). By the log-contract
   argument (Neuberger; Demeterfi–Derman–Kamal–Zou), a static strip of OTM options weighted ΔK/K² plus a dynamic stock
   hedge replicates realized variance under continuous paths, so the fair strike is the CBOE-style model-free implied
   variance (MFIV), read off the option screen without a model. The phase builds the strip with explicit error
   decomposition, realized-variance accrual with contract conventions, fair strike on the realized basis, seasoned MTM
   and swap vega, hedging simulations with explicit P drift, and the jump bias of the strip.
2. **Merton (1973), "Theory of Rational Option Pricing".** Model-free rational bounds (Theorems 1–15, here B1–B21) as a
   diagnostics battery for any pricer or chain, the Theorem-2 early-exercise router (when an American call equals the
   European), and the paper's closed forms: generalized BSM on a discount factor and total variance (Eq. 38/40),
   perpetual American put (Eq. 52), perpetual call with constant dollar dividend (Eq. 46), down-and-out call (Eq. 55/57),
   perpetual callable warrant (Eq. 62), plus free-boundary conditions and boundary diagnostics on lattice/PDE engines.
3. **Black–Scholes (1973) corporate liabilities.** Equity as a call on firm value V with debt face F; risky debt,
   default discount (= BS put on assets) and credit spread; warrant dilution.
4. **A Monte Carlo path engine** with explicit drift, jumps and Brownian-bridge barrier monitoring, used by the hedging
   simulations, the jump-bias check and knock-out MC.

##### 5.2 Path engine — `dlab.models.paths`

Public: `PATH_MODELS` ("gbm", "abm", "merton"), `BARRIER_SIDES`, `DEFAULT_BATCH_CELLS` (2²²), `ESTIMATORS`, `STREAMS`,
`BarrierSpec`, `BarrierPaths`, `SimulatedPaths`, `PathEstimate`, `simulate_paths`, `path_expectation`,
`knock_out_call_mc`. Placed in a new module (V1, deviation 1) because `merton.py` / `heston.py` import `monte_carlo`
private helpers and the legacy `gbm_paths` stream feeds the Asian goldens; `paths` imports none of `monte_carlo`,
`merton`, `heston`; `data.synthetic.gbm_paths` is not delegated but a wiring test asserts equal paths from equal draws
(deviation 2).

Exact grid transitions (dt = T/n): GBM incr = (μ − σ²/2)dt + σ√dt·z; ABM X_{k+1} = X_k + μΔt + σ√Δt·Z; Merton
incr = (μ − σ²/2 − λ(m−1))Δt + σ√Δt·Z + P_k μ_J + √P_k δ Z′, P_k ~ Poisson(λΔt), m = e^{μ_J + δ²/2}, so E[S_t] = S0 e^{μt},
Var ln S_T = σ²T + λT(μ_J² + δ²), κ3 = λT(μ_J³ + 3μ_Jδ²). Brownian-bridge crossing per step with y_k the log-distance to
the (log-linear in t) barrier: p_k = exp(−2 y_k y_{k+1}/(σ²Δt)); survival weight Π(1 − p_k) — exact for GBM and ABM at any
n_steps; on Merton paths intra-step jumps are not monitored (flag `bridge_approximate_with_jumps`). Streaming estimator
uses the Chan/Welford merge, so results are independent of `batch_size`; antithetic SE uses pair averages.

**Explicit drift (V2):** `mu` is required for every model; `measure` defaults to `"P"`; a Q label requires `r`, `q` and
|μ − (r − q)| ≤ 1e-15·max(1, |r − q|); ABM under Q only if r = q (review amendment). This **overrides ERRATA VS-15's
default μ = r − q** (deviation 12). Streams (V3): one `rng.spawn(3)` per call (Poisson counts, jump normals, bridge
uniforms) with diffusion normals drawn exactly as `gbm_paths`.

Goldens (Bonferroni z bands): GBM E[S_t] 117.3510871, Var ln S 0.18 (S0 100, μ .08, σ .3, t 2); GBM discrete RV
E[Σx²]/T = σ² + (μ − σ²/2)²Δt = 0.0400035714; ABM touch probability 0.31731051 (μ 0) / 0.41834564 (μ .3); Merton discrete
RV 0.0525026816; MS-04 case 14.500570 (BS 8.916037); MS-17 (δ = 0) 10.290031 not BS 9.413403; bridge down-and-out call
(S = K = 100, H 90, T 1, r .05, q .02, σ .25, n 12) 8.13881055 (vanilla 11.12376193) vs discrete monitoring ≈ 9.579
(BGK 9.574008, [H]); batch invariance rtol 1e-15; `seed=None` replay. `knock_out_call_mc` is `"Q"` with model_id
`paths:knock_out_call:<bridge|discrete>:<weighted|sampled>`; up-and-out and growth-with-q cases cross-validated against
Haug closed forms (review R1-PM-07). Limitations: full arrays stored by `simulate_paths` (202 MB at 1e5 × 252; use
`path_expectation`), no control variates (added in P7), no built-in MC Greeks.

##### 5.3 MFIV extension — `dlab.measures`

New: `mfiv_from_prices` / `MFIVResult`, `mfiv_term_structure` / `MFIVTermStructure`, `interpolate_total_variance` [X],
`log_contract_variance` / `QuadratureVariance`, `algorithm_e` / `AlgorithmEResult`; status codes `MFIV_STATUS` = ok,
forward_not_bracketed, too_few_strikes, nan_in_strip, no_quotes, parity_breach, forward_unavailable,
truncation_unavailable. One implementation (plan §1.5); the legacy `model_free_implied_variance` delegates and returns a
superset dict (deviation 6).

**Strip (CBOE; ERRATA VS-03, VS-16).** K strictly ascending, ≥ 5 strikes, **K[0] ≤ F ≤ K[−1] or ValueError naming F**;
K0 = largest strike ≤ F; Q(K0) = ½(C + P), puts below, calls above; ΔK central inside, full one-sided gap at ends:

  σ²_strip = Σ_i (2/T)·ΔK_i·Q_i/(K_i²·DF) − (1/T)(F/K0 − 1)².

F and DF are exogenous and required (VS-18). Parity-synthesized puts amplify call noise by 1/K² (VS-10 hazard: a Heston
CF chain gave 0.488 with K < 20), so tests price puts directly. Label `"Q-model-free"`.

**Error estimates, always reported separately (V6; ERRATA HP-20, VS-14).** Truncation [H], labelled
`"Q-model:bs_flat_edge"`: −(2/(T·DF))[∫_0^{K_lo} P_BS(K; σ_lo)/K² dK + ∫_{K_hi}^∞ C_BS(K; σ_hi)/K² dK] with flat edge
Black vols (Gauss–Legendre in log-strike, quad fallback); edge IV codes `ok`, `low_vega`, `at_lower_bound` usable, NaN
codes give NaN + `truncation_reason`. Discretization [X]: edge-consistent Richardson on the odd sub-grid, [(σ²_2h − extra)
− σ²_h]/3 with an explicit edge correction (the raw Richardson mixes in truncation and is never reported). Truncation
biases the strip low, coarse spacing high, at O(ΔK²) (the legacy docstring claim "strip biases low" was removed, VS-14).
Wing policy `"none"` (default) or `"flat_edge_vol"` (adds the truncation estimate and relabels).

**Chain path (V7, normative order):** American snapshots refused unless `allow_american=True` → `filter_quotes` with the
zero-bid and spread rules forced off (the design blocker: the relative-spread rule at bid 0 reads ask > 0.25·ask and
deletes every zero-bid row, so the CBOE zero-bid rule could never fire) → put-call parity gate per expiry through
`exposure.quality.parity_quality` (`parity_gate="flag"` default, `"drop"`, `"raise"`; deviation 13) → forward
(`"snapshot"`, `"parity"` OLS, or float) → K0/OTM selection → CBOE zero-bid walk (`zero_bid_stop=2` consecutive) →
optional `max_rel_spread` on bid > 0 rows → strip. A failed expiry is NaN + status. No open-interest filter (no OI
field; deviation 16).

**MFIV goldens (market G11: BS S 100, T .5, r .05, q .02, σ .2, F 101.511306461572; oracle `_p5_oracle`):** strips
arange(20,400,.5) 0.04000809 (legacy default pinned 0.04000809058926204, rtol 1e-15); arange(50,200,5) 0.04085333;
arange(85,116,1) 0.03502052; arange(1,1000,.1) 0.04000032; truncation on flat BS [85,116) true −5.017e-3, estimate equal
(rtol 1e-6); skew case true −6.124e-3 vs estimate −5.373e-3 (documented underestimate); discretization [50,200) ΔK 5
true +8.533e-4 vs +8.554e-4; order-of-convergence slope 2 ± 0.15 (+8.533e-4 / 2.100e-4 / 3.283e-5 / 8.088e-6 / 2.020e-6 at
ΔK 5/2.5/1/.5/.25); monotonicity at fixed F Δσ² = 1.602055e-5; Heston cross-check (κ 2, θ .04, ξ .6, ρ −.7, v0 .06, τ .5):
E[∫v]/τ = 0.0526424112, MFIV − E = +8.087e-6 on [10,600]; VS-10 (ξ .8, ρ 0) strip 0.0399970 (√ 0.19999) vs ATM IV
0.17482; `log_contract_variance` BS 0.04 (atol 1e-10), Merton σ² + 2λ(m − 1 − μ_J) = 0.051991177. **Algorithm E**
(DO.C19, BL density → MFIV → lognormal P density → fear ratio and SDF) on the P4 mock: BL mass 1.00000000, mean
768.233832, MFIV 0.02560028 (flat .16), 0.02661798 (mock skew); P density labelled `"P-forecast:lognormal"`, fear ratio
mixed (Q, P-forecast). The fund-chain run is data-gated.

**Changed legacy behaviour:** label "Q" → "Q-model-free"; a non-bracketing grid now raises (HP-09: arange(110,300,1)
previously returned −0.0032150 labelled "Q" with K0 silently = K[0]); outputs are Python floats; cost ~1.3–7 ms per call
(was ~0.05 ms) because estimates are always computed.

##### 5.4 Variance swaps — `dlab.varswaps` (30 public names at v0.6.0)

Units (V8): contract units inside the package — vol pts = 100 × decimal vol, var pts = 1e4 × decimal annual variance;
the ×1e4/×100 factors and A = 252 exist only in `varswaps/conventions.py` (`VAR_POINTS_PER_UNIT`, `VOL_POINTS_PER_UNIT`,
`DEFAULT_ANNUALIZATION`, `CAP_MULTIPLE` = 2.5); a tokenize scan bans 1e4, 100, 252, 365, `/365`, `*100` etc. elsewhere
in `varswaps` and in `structural`; a strike < 1 vol pt raises unless `allow_small_strike=True` (catches a decimal vol).
(Phase 7 later added `cir_laplace`, `integrated_variance_moments`, `vol_swap_strike`, `brockhaus_long`,
`discrete_monitoring_ratio`, `capped_variance_expectation` to the same package.)

- **conventions:** `VarSwapTerms` (strike, exactly one of `notional_vega` / `notional_variance`, A, N_exp or start/end
  + holidays, `capped`, `cap_multiple`), `to_/from_var_points`, `to_/from_vol_points`, `expected_observations`
  (`busdays_between(..., inclusive="end")`).
- **notional:** N_vega = 2K·N_var; `payoff` = N_var·(min(σ_R², cap) − K²); `tangent_payoff` = N_vega(σ_R − K);
  `linearization_gap` = N_var(σ_R − K)² ≥ 0. Goldens (K 20, N_vega 100,000 → N_var 2,500): σ_R 10/15/20/25/35 → payoff
  −750,000 / −437,500 / 0 / 562,500 / 2,062,500; cap (2.5K)² = 2,500 var pts, σ_R 60 → 5,250,000.
- **realized (V9):** log close-to-close returns (log1p of the simple return), no mean subtraction,
  σ²_R = 1e4·(A/N_exp)·Σr²; divisor `"expected"` default, `"actual"` (A/N) flagged `divisor_actual_n`; N > N_exp raises;
  elapsed basis uses A/n_t (ERRATA VS-04); additivity via own-count weighted averages (VS-01). Golden: closes
  [100, 101, 99, 100], N_exp 3 → **504.0378029962 var pts** (22.4507862445 vol), accruals 83.17 / 336.02 / 84.85; N_exp 4 →
  378.0283522472 (expected) vs 504.0378 (actual). `RealizedVariance` is `"P"` (a `"P-forecast:<m>"` series passes
  through; Q-type series raise).
- **fair_strike (V10):** `fair_strike_from_mfiv`, `fair_strike_from_prices`, `fair_strike_from_chain`, `FairStrike`;
  realized basis K²_var = 1e4·σ²_MF·τ_cal·A/N_rem (VS-12) with weekend variance assumed carried by the next return;
  ratio outside [0.5, 5] → flag `basis_ratio_unusual`. Golden G08: σ² .04, τ 30/365, N_rem 21 → 394.5205479452 var pts
  (−1.37% vs naive 400).
- **mtm (V11–V13):** `mark_variance_swap` / `VarSwapMark`,
  V_t = DF·N_var·[(n_t/N_exp)·σ²_{0,t} + ((N_exp − n_t)/N_exp)·K²_{t,T} − K²], curve-safe DF (a float or a
  `DiscountCurve` observed at the mark date with `tau_remaining`). Realized-to-date is a `"traded"` fixing; value
  labelled ("traded", "Q-model-free"), ("traded",) at expiry. `variance_vega` = N_var·w_rem·DF per var pt; `vol_vega`
  raw = ∂V/∂(decimal fair vol) = 100·2K_{t,T}N_var w_rem DF (V12), displayed per vol pt only through
  `greeks.units.to_display`: inception (K 20, r 5%, T 1) 9,512,294.2450 → 95,122.94 per vol pt; seasoned 43,888.946041.
  Goldens: 186,250 (DF 1) / 181,651.471115 (r 5%, τ .5); mid-life G07 35,047.253745 / 35,028.055031. A capped swap marks
  NaN before expiry with reason `cap_requires_vol_of_vol_model (P7)` (V13).
- **hedging_sim (V14):** `expected_accumulator`, `continuous_accumulator`, `AccumulatorExpectation`,
  `option_hedge_sim` / `HedgeSimResult`, `hedge_error_study` / `HedgeErrorStudy`, `log_contract_replication` /
  `LogContractReplication`. One ledger: the Phase-3 `attribution.variance.hedged_pnl_ledger` (P paths with explicit μ,
  financing at r, dividends q on the hedge, `cost_rate` default 0 flagged `transaction_costs_zero`, no near-expiry gamma
  cap; ABM refused). The gamma accumulator is
  Σ_i e^{r(T−t_{i+1})}·½N·Γ_I S_i²·(R_i² − σ_I²Δt); its exact discrete expectation uses the new closed form (ERRATA VS-15
  clarification, "no closed form except quadrature" is too strong):
  E^P[Γ_I(S_t,τ)S_t²] = e^{−qτ}S0 e^{(μ−σ_r²/2)t}·exp((b² − 2αβb − α²)/(2(1+β²)))/(a√(2π(1+β²))), a = σ_I√τ, b = σ_r√t,
  α = [ln(S0/K) + (μ − σ_r²/2)t + (r − q + σ_I²/2)τ]/a, β = b/a (≤ 2.7e-15 vs quadrature). Goldens (S = K = 100, T .25,
  n 252, σ_I .2): E[acc] 0.996305 / −0.995804 / 0.959078 / 0.923208 / 0.997953 for (σ_r, μ, r, q) = (.25,0,0,0) /
  (.15,0,0,0) / (.25,.3,0,0) / (.25,−.3,0,0) / (.25,.03,.05,.02) — the drift dependence (0.996 vs 0.959/0.923) is why μ is
  required (VS-06, VS-15). `decompose=True` splits gamma vs allowance terms (opt-in, ~2× runtime; deviation 15).
  **BS-73 discrete-hedge study** (`hedge_error_study`, BS.C18, short-option hedger N = −1, P&L future value at T,
  deviation 7): sd ∝ Δt^½ (slopes .489–.496; Derman–Kamal √(π/4)·σ_I·vega/√n 0.9794 / 0.4897 / 0.2224 at n 13/52/252);
  mean and sd → 0 as Δt → 0; asserted invariant **E^Q[P&L] = 0 at μ = r − q** (ERRATA BS-07: μ-invariance at finite Δt
  is never asserted); 10 bp costs give means ≈ −0.188 / −0.285 / −0.467 at N 8/32/128. Log-contract replication (VS-07,
  VS-17: the pathwise identity replicated − discrete_rv = (1/T)Σ[2(e^x − 1 − x) − x²] holds for any drift): rms vs
  discrete RV 8.6145e-4 / 1.9877e-4 / 4.1015e-5 at n 12/52/252 (slope 1); vs σ² slope 0.5.
- **jumps (V15):** `jump_bias` / `JumpBias`, `"Q-model:merton"` (r-independent, VS-09): strip σ² + 2λ(m − 1 − μ_J) vs
  E^Q[QV]/T = σ² + λ(μ_J² + δ²), bias = 2λE[e^Y − 1 − Y − Y²/2] ≈ λE[Y³]/3 + λE[Y⁴]/12. Golden (σ .2, T .5, λ .5, μ_J −.05,
  δ .15): strip 0.051991177, QV 0.0525, bias −0.000508823 (order-3 −5.833e-4, order-3+4 −5.057e-4); numerical strip on
  arange(2,600,.05) 0.051991260 (atol 2e-7). Negative-skew jumps bias the strip low.

##### 5.5 Merton (1973) closed forms

- **`black_scholes.price_generalized(S, K, discount_factor, total_variance, right="call", carry_factor=1.0,
  greeks=False, *, tau=None)`** [R-exact Eq. 38/40]: V = S·c·N(d1) − K·DF·N(d2), d1 = ln(Sc/(K·DF))/√T_eff + √T_eff/2;
  accepts a `DiscountCurve` / `VarianceSpec` with `tau`. Delegates to `greeks.bsm` at flat equivalents on the unit clock
  (T* = 1, r* = −ln DF, σ* = √T_eff, q* = −ln c), so the price does not depend on `tau` (review R3-F5: T_eff 1e-20, τ 1e6
  gave 0.0, now 3.789956792843e-09). Greek extras `dV_dDF`, `dV_dTeff`, `dV_dcarry`; with `tau` the flat-equivalent
  standard Greeks (theta labelled `flat_equivalent_constant_zero_rate_roll`; deviation 3). T_eff = variance of ln(S/P)
  (ME-23); footnote-62 proportional dividends = carry factor (ME-18). Goldens GV-ME-01 10.450583572186; GV-ME-02
  (log-linear curve DF 0.927092228421747, T_eff 0.07545) call 10.873892470166, put 10.443452735116; dC/dDF −47.4322045346,
  dC/dT_eff 70.1727975280; tails ME-13 down to 7.141665e-83 within 64·eps·max(1, |d1|/(σ√τ)) relative. 1e4 rows ≈ 1 ms.
- **`perpetuals`:** `perpetual_american_put` (Eq. 52: γ = 2r/σ², C* = γK/(1+γ), V = (K/(1+γ))·((1+γ)S/(γK))^{−γ} for S >
  C*, log-space; r ≤ 0 raises, σ = 0 → (K − S)+ flagged; no γ floor, ME-25; Greeks derived and FD-verified);
  `perpetual_american_put_q` [X] (g the negative root of ½σ²g² + (r − q − σ²/2)g − r = 0, S* = Kg/(g − 1), envelope-theorem
  Greeks; equal to Eq. 52 at q = 0 to 1e-14); `perpetual_exponent`; `perpetual_call_constant_dividend` (Eq. 46:
  W = S·Q(γ+1, x) − (d/r)·Q(γ, x), x = 2d/(σ²S), regularized upper incomplete gamma `gammaincc`; the hyp1f1/Kummer/`hyperu`
  forms are **banned by a code-token scan** because they cancel catastrophically, ERRATA ME-01/ME-12; gate K > d/r);
  `callable_warrant_perpetual` (Eq. 62 with ME-05 domain: S̄ = call_price + K, F = call_price·S/(call_price + K) for
  S ≤ S̄, else S − K). Goldens: S = K = 100, r 5%, σ 30%: γ 1.1111111111, C* 52.6315789474, G 23.2146791256; q-put q 2%:
  root −0.900520706239, S* 47.3828410963, V 26.8545250700; Eq. 46 W(100) 53.73209962368 (2e-12 relative across S from
  0.5 to 1e4, W(0.5) = 1.018e-58), ODE cross-check with `solve_bvp` ≤ 1e-4 relative (ME-20).
- **`barriers`:** `down_and_out_call(S, K, T, r, sigma, *, b, eta=0.0, greeks=False)` (Eq. 55, q = 0 paper formula,
  B(τ) = b·K·e^{−ητ}, image form f = BS(S) − (S/B)^{1−δ̄}·BS(B²/S), δ̄ = 2(r − η)/σ², ME-24 notation; b = 0 is an explicit
  vanilla branch ME-03/ME-22; b > 1 and η < 0 raise ME-19; S ≤ B(T) → 0 `knocked_out`; Greeks Δ and Γ only, deviation
  10; r < 0 cells flagged `negative_rate_european_only` since review R3-F4 — e.g. S 200, K 100, r −2%, b 0.9 gives 98.1455
  < intrinsic) and `perpetual_down_and_out_call` (Eq. 57: f = S − bK(S/(bK))^{−γ}, concave). Goldens 9.3927753069 (=
  Rubinstein–Reiner), 12.1946455387 (η .1), Eq. 57 b .7 f(100) 52.903921017204. ME-04: concavity only for Eq. 57; Eq. 55 at
  τ = 300 differs from Eq. 57 by up to 2.318e-5 (bounded by K e^{−rτ}), not "~1e-8".
- **Homogeneity (ME-10)** tested at k ∈ {0.01, 7, 1e3} for every closed form, scaling every currency input (d in Eq. 46,
  the call price in Eq. 62).

##### 5.6 Exercise router, free boundary, escrowed lattice — `dlab.models.exercise`

`route(right, K, T, *, r=None, curve=None, q=0.0, dividends=None, strike_schedule=None) -> RouteResult` (`ROUTES` =
EUROPEAN_EXACT, NUMERICAL_REQUIRED, PERPETUAL_CLOSED_FORM; `RouteCheck` records lhs, rhs, t): (a) Theorem 2 call, no
dividends: European-exact iff max_t P(t, T) ≤ 1 (ME-08/ME-16); (b) continuous q flat gates via
`approximations._call_gate` — call exact iff q ≤ min(r, 0) (**ME-26 supersedes the catalog's ME.C10 wording**),
put iff r ≤ min(q, 0); (c) discrete dividends Eq. 12 checked just before every ex-date and at every pillar (ME-06):
Σ D_j P(t, pay_j) < K(1 − P(t, T)); (d) constant dollar dividend Eq. 13 K > d/r; (e) strike schedules Eq. 11
K_j/K_{j+1} > P(t_{j+1}, t_{j+2}) (ME-07); (f) T = ∞ perpetual routes. A pure function; `dlab.api` unchanged (deviation
5). `FreeBoundaryConditions` (Eqs. 44a/44b/45: PDE residual, value matching, smooth pasting). `escrowed_binomial_price`
[M] (CRR on S̃ = S − PV(dividends ex in (0, T]); a node on an ex-date is ex-dividend; deviation 8) — GV-ME-15: S 150, K
100, D 3 at t .99: at .99⁻ 0.0499875 < 3 → NUMERICAL_REQUIRED; American n 5000 55.7069 vs European 53.1666. Property
test: wherever EUROPEAN_EXACT, American − European ≤ 1e-12·S on ≥ 100 random cases.

**Boundary diagnostics (M8)** on single-option American `binomial` / `finite_difference` runs: keys
`exercise_boundary_curve` {t, τ, S*, node_spacing} and `boundary_at_valuation` {S*, τ, distance = ln(S/S*), step,
tau_gap}; tie margin intrinsic > continuation + 64·eps·max(K, S); ME-26 gate skips scanning; prices and Greeks
bit-identical (666-case check). Validated against the oracle Kim integral equation at the same τ_i within one node
spacing (put K 100, r 5%, σ 30%, CRR 5000: step 87, τ 0.9826, CRR 69.13495 vs IE 69.2507). **FDM auto-grid warning
(M11):** outside T ≤ 10 and σ√T ≤ 2 the auto grid warns `auto_grid_long_maturity` (100-y American put 22.895229 =
−1.376% vs Eq. 52; 1000-y call 113.636074 > S); prices unchanged. ME-02: CRR-5000 at 100 y is 23.204934 (−0.042%).

##### 5.7 Rational-bounds battery — `dlab.diagnostics`

`diagnostics.py` became a package (`git mv`); the legacy `rational_bounds_report` stays verbatim and frozen (11 check
names pinned). New: `check_chain`, `check_snapshot`, `check_model`, `check_portfolio`, `BoundsReport` (JSON round
trip), `Finding`, `TolerancePolicy`, `CHECK_IDS`. `CHECK_IDS` maps B1 nonneg (Eqs. 1–2), B2 American ≥ intrinsic, B3
carry-aware lower bounds (ME-15), B4 maturity monotonicity (American only), B5 American ≥ European, B6 strike
monotonicity, B7 call ≤ S·c, B8 European-exact via the router, B9 long maturity (gated, ME-17), B10 convexity on
divided-difference slopes (ME-11: raw np.diff(C,2) is wrong on non-uniform strikes — on K = [80,81,100,101,130] it gives
[−12.442, 12.767, −7.765] while slope changes are all positive), B11 strike slopes, B12/B12′ homogeneity, B13 convexity
in S (opt-in), B15 portfolio (Th. 7), B16 parity and the dividend-adjusted American bracket F − S + K·P ≤ G ≤ F −
S·e^{−qτ} + K (ME-09; the spec's undivided form is violated by correct prices: CRR-5000 G 10.3462 > F − S + K 6.0569),
B17 put bounds, B18 American put premium (WARNING only), B20 rate monotonicity (Th. 14), B21 vega ≥ 0, MS28 American
upper bounds.

Tolerance: tol = max(floor, band), floor 1e-10·S (`mode="model"`) or 1e-6·S (`"market"`), band = spread_k·Σ|w|·
half-spread + engine_rel_error·S·Σ|w| + z·Σ|w|·SE with z the **Bonferroni** quantile over the report's MC comparisons
(ME-21; z(100, 1%) = 3.891; a 3-SE family has a 23.7% false alarm over 100 cells). Severity: pass ≤ tol < WARNING ≤ 10·tol
< ERROR [H]. Normal-model mode (`model_family="normal"`) drops limited-liability bounds and allows K ≤ 0. MC pricers'
bump checks (B13/B20/B21) are smoke only. Review-round ERRATA: **ME-27** American weak strike slope bound is
max_{t≤τ}P(0,t), not 1 (negative rates: CRR-2000 slope −1.019356 > −1 is correct, bound −1.020201); **ME-28** B18 needs
S < K·min(1, r/q) and no ex-date at expiry (the spec's rule raised 21 false WARNINGs on a q > r chain); **MS-31**
`monte_carlo.price` fails silently at large σ√T (σ√T 12.6: 101.933 with stderr 2.8e-16 vs exact 100.0) — flagged by B9,
engine frozen. Results: zero false positives on 81 independent BSM chains and 60 CRR American cells; every injected
violation caught; 1e4-draw BSM property battery zero violations; B15 exact quadrature golden 11.113794258511016 ≤ 12.3409.
`check_chain` 10 × 100 chain ≈ 4.7 ms.

##### 5.8 BS-73 corporate liabilities — `dlab.structural`

`structural_value(V, F, T, r, sigma, *, coupons=None, greeks=False) -> StructuralResult` (C1–C4): E = BS_call(V, F);
**default discount = BS_put(V, F) computed directly** (≥ 0); **D = F e^{−rT}N(d2) + V·N(−d1)** (a sum of non-negative
terms); credit spread s = −log1p(−discount/(F e^{−rT}))/T when discount ≤ F e^{−rT}/2, else −ln(D/(F e^{−rT}))/T, in log
space when D is subnormal; E + D = V tested. This is **ERRATA BS-25** (extending BS-15): v1's s = −ln(D/F)/T − r goes
negative by rounding (1411 of 14,400 grid cells), v2's form loses relative accuracy for tiny spreads (up to 108% error)
and D = F e^{−rT} − put fails for deep insolvency (V 1e-100: D = 0 and spread +inf vs true 46.8781071868). Opt-in Greeks
dE_dV = N(d1), dD_dV = N(−d1), dD_dF = e^{−rT}N(d2), gamma_E, q_default = N(−d2) (Q default probability),
elasticity_D_F. Golden V 100, F 80, T 5, r 5%, σ .25: E 42.4669272031, D 57.5330727969, discount 4.7709898489, spread
0.015933334629. 14,400-cell grid: no negative discount/debt/spread, |E + D − V| ≤ 2.2e-16 of scale. Limits: V = 0 → spread
+inf flagged; T = 0 → D = min(V, F); σ_V = 0 → forward-moneyness limits; negative r allowed. Coupons raise
`CompoundOptionError` (a ValueError; coupon debt makes equity a compound option, Geske 1979).

**Warrants** (C5): `warrant_price(S, K, T, r, sigma, *, n_shares, n_warrants)` [X] solves the general dilution fixed point
W = λ·BS(S + (m/n)W, K), λ = n/(n + m), σ the vol of total equity, by vectorized Newton from λ·BS(S, K) (stop |g| ≤
1e-12·S, ≤ 50 iterations, non-converged → NaN `no_convergence`); `warrant_price_doubling` [R-exact] (m = n: W =
½·BS(S + W, K) = BS((S + W)/2, K/2), never v1's ½·BS(·, K/2), **ERRATA BS-01**); `warrant_price_from_equity` [R-exact]
(W = BS(A/(n+m), λK, σ_E), A = nS + mW observed; BS-02, BS-13). Goldens: **"warrant BS-1"** doubling S = K = 10 →
1.0842899487 (literal misreading 0.542145; ½BS(S + W, K/2) 3.164838), MC 1.084290; BS-13 m/n 3 → 0.815553 (misreading
0.001194); catalog S 15, K 20, T 2, σ 40%, m = n → 1.5715891897; non-increasing in m (BS-18); small-m expansion W ≈ C −
εC(1 − Δ) (BS-22). Review R4-01: a cell is accepted only with a verified error bound |W − W*| ≤ 1e-12·S (m/n 1e11 had
been coded "ok" at 7.5977e-07 → 0.48770575499286 = S − Ke^{−rT}).

**BS-73 figures:** Figure 1 at **chosen** parameters (K 20, r 5%, σ 30%, T 1.5/0.75/0.25; paper footnote 4 states none;
line B drawn as printed (S − K)+ with the tighter (S − Ke^{−rT})+ dashed, BS-20). **Hedging illustration (ERRATA BS-24):**
the paper's "$5 option, Δ = ½ at S = 15, K = 20, equity $5 → $4.25" cannot come from Black–Scholes with r ≥ 0 (Δ = ½
⇒ d1 = 0 ⇒ C = S[½ − e^{σ²T/2}N(−σ√T)], maximal at r = 0 with C = 3.018648; a $5 call needs rT = −1.758699); the
illustration uses σ = 0.6894665655 (r 5%, T 1): C 2.833937, Γ 0.038575, equity 9.332126. A bsm σ = 0 spurious
divide-by-zero RuntimeWarning was fixed at G0 (regression test first).

##### 5.9 Validation, review, bugs (before → after)

Process: 4 readers + 2 critics (1 blocker — the zero-bid rule — 17 majors, 38 minors, all applied), lead wave 0 (oracle
`tests/_p5_oracle.py`: own BSM, CBOE strip, Merton series, accumulator closed form, discrete-hedge ledger, Merton Eqs.
46/52/55/57/62, CRR with boundary capture, escrowed CRR, Kim integral-equation boundary, BS-73 structural values and
warrants; 60-digit decimal goldens), nine gated builders, integration G10 (import discipline, labels/units/`eq=False`
test, contract exit test), independent review in five areas (33/35 mutants killed): **40 findings, 4 major**.

- **R1-PM-01 (major) MFIV discretization estimate on OTM-only chains:** coarse sub-grid K0 used the put alone → wrong
  sign: K = arange(55,201,5): −3.835e-3 → +9.749e-4 (true +8.533e-4); put-only K0 case +3.516e-4 → −6.559e-4 (true
  −6.580e-4). Fix: missing K0 leg filled by parity at (F, DF), one-sided offset added back.
- **R1-PM-02 (major) legacy MFIV mixed discount factors:** with `DF` given and F omitted the parity puts used e^{−rT} but
  divided by DF: DF 0.9745 → 0.038920 → 0.0400080880 (expected 0.04000808798).
- **R2-VS-01 (major) the C7 invariant failed for dividend payers:** the Phase-3 `hedged_pnl_ledger` booked the dividend
  on the short hedge at the step-start price S_i, an O(Δt) bias S_i(e^{qΔt} − 1)(e^{(r−q)Δt} − 1) per step. Short call S =
  K = 100, T 2, r 10%, q 5%: mean P&L −0.3627 ± 0.0143 (z −25) and −0.1765 (z −17) → −0.0033 (z −0.24) / +0.0096 (z 0.95).
  Fix: cash_{i+1} = cash_i e^{rΔt} − NΔ_i S_{i+1}(e^{qΔt} − 1) (still point-in-time; exactly self-financing). This
  edited a frozen Phase-3 module (deviation 18; owner question R-1).
- **R3-F1 (major) exercise boundary with spot inside the exercise region:** the single step-0 node was reported as the
  boundary: put S 50, K 100: S* 50.0, step 0 → S* 68.9716 at τ 0.9481, step 26 (Kim IE 69.5086); call S 200, q 8%: 200.0 →
  132.243. Fix: CRR/LR censoring (a step is recorded only if it brackets the boundary) plus `boundary_note`.
- Minor highlights: FDM auto-grid stated bound 4.2e-4·S was false (American put r 10%, σ .6, T 10 gave 7.2e-4·S) → 1.1e-3·S
  after re-measuring 1974 cells; disrupted `RealizedVariance` marked at the A/N_exp settlement (−54,929.119) → refused;
  Q/forecast series relabelled "P" → refused or passed through; cap below K² gave −750,000 → ValueError; rounding-level
  z of deterministic paths (14.1, 31.6) → NaN with reason; structural D underflow gave spurious +inf spread (V 100, F 80, T
  5, σ 50) → 313.302628610 in log space; overflow RuntimeWarnings removed; Eq. 46 refusal message corrected; G17
  flat-edge golden off by 3.2e-5 relative (quad absolute tolerance on a 1e-26 integral) corrected.

**Suite at close-out:** 10,293 passed / 25 skipped (numpy 2.5.5), 10,161 / 35 (1.26.4); +2950 nodes; rows TR-P5-01 …
TR-P5-53. Representative: strips equal the oracle to ≤ 2.2e-16 relative; legacy MFIV matches pre-P5 code to ≤ 6.7e-16
over 150 cases; Eq. 52 and the q-put within 3.9e-14 / 1.5e-13 of 60-digit references.

##### 5.10 Figures and notebooks

- `notebooks/variance_swaps.py` (worked example: N_var 2,500, realized 504.0378029962, payoff 260,094.507491, MTM 186,250 /
  181,651.471115) → `docs/figures/variance_swaps/`: `vs_f1_payoff_convexity.png` (exact vs tangent, gap),
  `vs_f2_strip_weights.png` (1/K² weights; per-strike ΓS² ∝ K — 140.6952 / 281.3904 / 562.7809 at S = K = 50/100/200 —
  and the flat aggregate ∫ΓS²/K² dK = e^{−rT}, ERRATA VS-11), `vs_f3_gamma_pnl.png` (hedged P&L at σ_real .15/.20/.25,
  chosen μ = r = q = 0, with E[acc] lines), `vs_f4_replication_error.png`. Figure 5 (Jensen gap) was deferred to P7
  (`vs_f5_jensen_gap.png` now exists from P7).
- `notebooks/merton1973.py` → `docs/figures/merton1973/` `me73_f1_warrant_bounds.png` (Eq. 21 bounds), 
  `me73_f2_constant_dividend.png` (Eq. 46, caption S ∈ [0.4, 400]), `me73_f3_american_put.png` (Eq. 52 + CRR 500 steps with
  boundary markers; "engine-dependent"), `me73_f4_down_and_out.png` (Eq. 57, b .7). Chosen parameters E 100, r 5%, σ 30%,
  τ 0.25/1/5, d 3.
- `notebooks/bs1973.py` → `docs/figures/bs1973/` `bs73_f1_option_value.png`, `bs73_hedging_convergence.png` (Derman–Kamal
  on the sd future-value basis after review), `bs73_hedging_illustration.txt`.
- `dlab.viz` gained 33 lazy names (`vs_*`, `me73_*`, `bs73_*`). Docs: `docs/variance-swaps-reference.md` (VS.C17: odometer
  / 1/K² recipe / buy-low-sell-high gamma P&L, with errata-corrected wording VS-10/11/19/21/22: variance is spanned, vol
  is not; Jensen is a consequence), "dlab implementation" sections in `docs/papers/1973-*.md`, and `docs/audits/
  bs1973_audit.md` §6 rows set to **Met** (TR-P5-27/28/29/13).

##### 5.11 Limitations and deferred / data-gated items

- **Data-gated** (skipped tests + `docs/runbooks/phase5_data_gated.md`): the CBOE VIX white-paper worked example and
  30-day VIX print; MFIV term structures and the battery on real chains; Algorithm E on the fund's own chain (DO.C19).
- **Deferred:** VRP monitor and `PForecastProvider` → P6; vol-swap convexity (VS.C11), VS Figure 5, capped-swap pricing
  (VS.C13), Heston ∫v paths, swap vega into `exposure` (VS.C14), MC control variates → P7 (VS.C13/VS.C14 later owner-gated
  under q22); Bachelier/ABM consumers → P8; up-and-out/rebate/put barriers, generalized-carry barrier, q-perpetual call,
  curve-roll theta, PSOR/LSM, routing American BS through `dlab.api`, fixing the FDM auto grid; (E, σ_E) → (V, σ_V)
  inversion (Merton 1974), coupon bonds, multiple debt classes, payout yield q_V (deferring BS v1 §3.5's comparative
  static; deviation 17), warrant Greeks.
- **Known limits:** truncation estimate assumes flat edge vol (≈12% low on the tested skew); discretization estimate
  overstates by up to ~21% at ΔK/F 5% on phase-unfavourable grids (owner question R-2); no CBOE min |C − P| forward,
  minute-based T or 30-day interpolation; close-to-close returns only; the ledger's pathwise error converges like
  Δt^≈0.75 near expiry (no gamma cap); barrier Greeks Δ/Γ only, no q in Eq. 55; router conditions sufficient, not
  necessary; FDM auto grid flagged not fixed (error up to 1.1e-3·S inside the domain); structural model is pure-discount,
  single debt class, V and σ_V inputs; pre-existing engine defects pinned not fixed: MS-31 (`monte_carlo.price`), the BAW
  call falling as r rises in deep-OTM short-dated q ≥ r cells (up to 11.7× the converged value; owner question R-5).
- **35 open owner questions** (CHANGELOG v0.6.0) plus R-1…R-5, e.g. disruption divisor A/N_exp vs A/N (378.03 vs 504.04 var
  pts), MTM measure mixing, parity-gate default, ERRATA acceptance (BS-24, BS-25, ME-27, ME-28, MS-31), and the Phase-3
  ledger change.


### C.3 Phases 6–8: P-measure volatility; Q calibration & rates; reference replications & labs

*Technical write-up of the P-measure volatility stack (Phase 6), Q calibration and rates (Phase 7), and reference
replications and research labs (Phase 8). Sources: `CHANGELOG.md` (v0.7.0, v0.8.0, v0.9.0 entries),
`docs/contracts/phase{6,7,8}_contract.md`, `docs/conventions.md` §11–§13, `docs/TRACEABILITY.md` (rows TR-P6-\*,
TR-P7-\*, TR-P8-\*), the four GREEKS living docs, the data-gated runbooks `docs/runbooks/phase{6,7,8}_data_gated.md`,
`specs/ERRATA.md`, and the module docstrings under `src/dlab/`. Every public name below was checked against the
source tree at commit `dc42681` (branch `spec-integration/auto`).*

---

#### 0. Common frame for the three phases

**Architecture rules carried into every phase.** Core dependencies are numpy + scipy only (decision D2). matplotlib
may be imported only in `dlab/viz/` and `notebooks/`, pandas only in `dlab/data/io.py`. From Phase 6 on, statsmodels and
`arch` are **test oracles only**: they are installed through the `[stats]` extra, used by tests marked `stats_oracle`,
and never imported by library code, not even lazily. A hygiene scan enforces this. The frozen functional signature is
`(S, K, T, r, sigma, q=0.0, right="call", [style], <kwargs>, greeks=False)`. Every departure is tabulated in
conventions §11–§13. Greeks are raw calculus and opt-in: θ = ∂V/∂t per calendar year, vega per 1.00 σ. Display scaling
happens only in `dlab.greeks.units` (D5: display theta per calendar day). Owner decision R1 governs return shapes:
all-scalar inputs give Python floats, and any ndim ≥ 1 gives arrays of the broadcast shape, so a (1,) input stays (1,).
R1 applies to closed-form kernels. Estimators, filters, tests, simulations and evaluators return frozen keyword-only
dataclasses (`eq=False`) with read-only arrays. D-inf means ±inf and bools raise `ValueError` naming the argument, while
NaN propagates cell by cell with a code. D-measure means every result carries a measure label from the fixed
vocabulary: `"Q"`, `"Q-model:<id>"`, `"Q-model-free"`, `"P"`, `"P-forecast:<model>"` and `"traded"`. P and Q fields
are never summed except in sanctioned mixed tuples. R3 means every random component takes `seed=` (int or
Generator), records the seed, and `seed=None` is replayable through the recorded entropy. From Phase 6 the test gate
runs with `-W error::RuntimeWarning`. Library code therefore evaluates objectives and kernels under
`np.errstate(all="ignore")` and records optimizer and quadrature warnings in `diagnostics`; it never emits
RuntimeWarnings, and from P6 on it does not use `warnings.warn` for advisories either.

**Process (identical in all three phases).**
1. *Design with critics:* specialized readers wrote Revision 1 of an interface contract and recomputed every golden in
   independent numpy / scipy scripts. Two critics (completeness; feasibility / architecture) then challenged it, and
   the architect re-verified every blocker and major.
2. *Wave 0, gate G0:* the lead re-verified upstream APIs, re-derived the ERRATA id map, wrote the ERRATA "Phase N
   additions", added scaffolding and hygiene scans, and built an **independent oracle package**:
   `src/dlab/tests/_p6_oracle/`, `_p7_oracle/` and `_p8_oracle/`, one module per domain, each self-tested by
   `tests/infra/test_pN_oracle_<domain>.py`. The oracle imports no `dlab` library code.
3. *Gated build:* nine builders (B1–B9) worked tests first behind gates G1–G9. Goldens come only from the oracle,
   in-test scipy, or (P6) the statsmodels / arch oracles, never from the code under test. Integration (G10) wired the
   exports and added four lead tests per phase: `infra/test_pN_imports.py`, `test_pN_labels.py`, `test_pN_contract.py`
   and `test_pN_test_hygiene.py`.
4. *Independent review:* five areas, each with probes, independent references and mutation runs.
5. *Fix round:* a failing regression test was written before every behaviour change, then every major's reproduction
   was re-run, plus both full suites, the oracles and all notebooks.

**Final suite counts** (serial, `-p no:cacheprovider -W error::RuntimeWarning --strict-markers`, slow tests
included). numpy 2.x is numpy 2.5.5 / scipy 1.18.1 / matplotlib 3.11.2 with statsmodels 0.15.0, arch 9.0.0 and
pandas 2.3.3. The floor is numpy 1.26.4 / scipy 1.11.4 without the optional extras.

| Phase | numpy 2.x passed / skipped / failed | numpy 1.26 floor passed / skipped / failed | `-m stats_oracle` |
|---|---|---|---|
| 6 (v0.7.0) | 15465 / 7 / 1 (the failure is a Phase 2 timing guard, untouched by P6) | 15116 / 43 / 0 | 136 passed |
| 7 (v0.8.0) | 18618 / 6 / 0 | 18237 / 45 / 0 | 136 passed |
| 8 (v0.9.0) | 22077 / 7 / 0 | 21573 / 70 / 0 | 136 passed |

The Phase 6 count is often quoted as "15466 / 7": 15465 passed plus the one failure. The failing test,
`pricing/test_p2_fix_engines.py::test_e2_low_vol_forward_greeks_runtime_and_values`, took 12.5 s against an 8 s bound. It
also fails alone 3 times in 5 on the owner's hybrid-core laptop (owner question O-2). Collected nodes on numpy 2.x:
15473 (P6), 18624 (P7, +3151) and 22084 (P8, +3460).

---

#### 1. Phase 6 — P-measure volatility (v0.7.0, 2026-11-26)

##### 1.1 Purpose and motivation

Phase 6 builds the **physical-measure (P) side** of the lab. The stack covers econometric inference, standardized
innovation laws, GARCH-family variance forecasting with point-in-time evaluation, rough-volatility (RFSV) estimation
and forecasting on synthetic data, Greek surfaces, shadow Greeks, and a quote-ladder pricer for defined-outcome
structures. Three design principles organize it.

1. **Strict P / Q separation.** Forecasts are labelled `"P-forecast:<model_id>"`. Statistical results inherit the
   input series label, and a `"traded"` level series analysed statistically becomes `"P"` (rule EC8). The only places
   P and Q meet are the variance risk premium (VRP) and the shadow Greeks, both through explicit mixed `measures`
   tuples. `dlab.exposure` and attribution refuse P-labelled pricers by design.
2. **Matching on total variance (ERRATA GV-15, GV-23, HP-21).** Forecasts live on a *session* clock: decimal²
   variance per close-to-close session, unannualized. Option-side quantities (τ, rates, MFIV, BS vols) live on ACT/365F
   calendar years. The two meet only through the total variance $TV(n)=\sum_{h=1}^{n}E_t\sigma^2_{t+h}$ over the n
   sessions in (asof, expiry]. The bridge prices with $\sigma_{BS}=\sqrt{TV(n)/T_{cal}}$, so
   $\sigma_{BS}^2T_{cal}=TV$ exactly, and never uses τ = n/A (the catalog's GV.C23 is superseded). As a consequence
   σ_BS is not flat in n across weekends: with a flat per-session forecast v = 0.18²/252, σ_BS is 0.125 for Fri→Mon
   and 0.217 for Thu→Fri (GV-23). Flatness holds only on the session basis.
3. **Point-in-time evaluation (VF7, VF12, RF7).** Forecasters receive a read-only `ForecastInput` that ends at the
   origin. Refit schedules are anchored to the first origin (refit when the origin ordinal i ≡ 0 mod `refit_every`).
   The paper's whole-sample look-ahead is confined to explicit labelled modes. An evaluation's `point_in_time` flag is
   true only when `lookahead is None` and every forecast's own flag is true.

##### 1.2 Build history

Five readers wrote contract Revision 1. The critics raised **3 blockers, 13 majors and about 35 minors**, and all were
applied (Appendix C). The three blockers were:
- the HAR divisors contradicted their golden;
- SLSQP's "Values in x were outside bounds" clip warning (36 / 40 fits on scipy 1.11.4) and `log` of a trial σ² ≤ 0
  would break the `-W error::RuntimeWarning` gate;
- an RFSV forecaster cannot see the whole sample, so the paper's look-ahead moved into `roughvol.backtest`.

At G0 the ERRATA gained 15 entries, MacKinnon (1991) was confirmed as the source of statarb's `_EG_CRIT`, and six
oracle sub-gates built `_p6_oracle` (`econ`, `distributions`, `garch`, `evaluation`, `roughvol`, `greeks_ladder`). The
builders were B1 regression / covariance / spec search; B2 time-series tests and the statarb delegation; B3 laws, the
law pricer and smiles; B4 GARCH and the QMLE; B5 evaluation, bridge, providers and VRP; B6–B7 roughvol; B8 surfaces and
shadow Greeks; B9 the quote ladder. The run survived a network outage and a spend-limit interruption by resuming from
on-disk state.

##### 1.3 Components

###### 1.3.1 `dlab.econometrics` (32 public names; modules `regression`, `covariance`, `timeseries_tests`, `garch_spec`, private `_result`)

This is the single owner of OLS and of the P-side tests (rule EC1). The catalog's `attribution/regression.py`,
`volforecast/diagnostics.py` and `econometrics/diagnostics.py` all land here.

**`regression`.** The module provides `ols` / `OLSResult`, `vif`, `condition_number`, `partial_r2`, `wald_test` and
`rolling_ols` / `RollingOLS`.
- **Solver (EC2).** OLS is solved by `lstsq` / pivoted QR and never by an explicit inverse. A rank-deficient X raises
  naming the degenerate columns, found as the trailing pivots of `scipy.linalg.qr(X, pivoting=True)`. This covers the
  GV-12 case, where a constant-σ BS world makes the ν·Δσ column identically zero.
- **Covariance types.** Classical, HC0, HC1, HAC and cluster are offered.
  - HAC (EC3) uses a Bartlett kernel with the Newey-West (1994) lag $L=\lfloor4(n/100)^{2/9}\rfloor$, computed in exact
    integer arithmetic. `overlap=h` raises L to max(L, h − 1).
  - The single flag `small_sample=None` means CR1 for cluster, $\frac{G}{G-1}\frac{n-1}{n-k}$, and no correction for
    HAC / HC. These are the statsmodels defaults.
  - `use_t=True` with cluster takes p-values from $t(G-1)$, recorded in `diagnostics["pvalue_df"]` (fix R1-ECON-02).
- **Diagnostics.**
  - $VIF_j=1/(1-R_j^2)=\mathrm{diag}(C^{-1})_j$, computed from a pivoted QR of the centred unit-norm columns.
  - `condition_number` returns a Belsley-Kuh-Welsch scaled form and a raw form.
  - `partial_r2` uses the exact Frisch-Waugh-Lovell identity $SSR_r-SSR_f=\hat\beta_j^2/[(X'X)^{-1}]_{jj}$, so
    partial $R^2_j=t_j^2/(t_j^2+df)$.
- **`wald_test`.** The statistic is $W=(R\hat\beta-r)'(RVR')^{-1}(R\hat\beta-r)\sim\chi^2_q$ under the fit's own V,
  computed through an eigendecomposition. Since the review, a numerically singular RVR′ is detected by a scaled rank:
  eigenvalues of $D^{-1/2}RVR'D^{-1/2}$ with $D=\mathrm{diag}(|R||V||R|')$, threshold 100·max(q, k)·eps, capped at
  G − 1 for cluster covariances. A singular case returns NaN with code `restriction_cov_not_positive_definite` and the
  new diagnostic `rvr_rank`.
- **`rolling_ols`** is a vectorized trailing-window OLS. It is the single rolling regression that the spot-vol β,
  statarb (from P8) and others reuse.

**`covariance`.**
- **`long_run_cov` / `LongRunCov`** is the *one* long-run kernel (EC4):
  $\Omega=\Gamma_0+\sum_{l\le L}w_l(\Gamma_l+\Gamma_l')$ with $\Gamma_l=\frac1n\sum z_tz_{t-l}'$ (divisor n keeps
  Bartlett PSD), Bartlett $w_l=1-l/(L+1)$ or uniform $w_l=1$. It serves HAC (on the scores $x_te_t$, times n), KPSS (on
  the residuals) and Diebold-Mariano (on demeaned loss differentials, uniform kernel). A non-positive uniform-kernel
  value is reported (`psd=False`), never floored.
- **`nw_lags`** implements "nw1994", "sw" and "schwert" in exact integer form. The float formula $0.75n^{1/3}$
  misrounds at $n=(4m)^3$.
- **`backcast_weights`** is the arch rule $w_i=\lambda^i/\sum_{j<m}\lambda^j$, τ = 75, λ = 0.94.
- **`sample_cov`, `cov_to_corr`, `ewma_cov` / `EWMACov`.** `ewma_cov` is RiskMetrics,
  $\Sigma_{t+1|t}=\lambda\Sigma_{t|t-1}+(1-\lambda)r_tr_t'$. `sample_cov` flags `singular_by_size` when T ≤ N for every
  ddof; this is the MK-14 clarification, recorded as owner question O-9.
- **`psd_repair` / `PSDRepair`** is a one-step eigenvalue clip with an optional unit-diagonal rescale. It is not
  Higham's method.
- **EC9:** no Ledoit-Wolf and no factor covariance.

**`timeseries_tests`** returns a frozen `StatTestResult` (named that way because pytest would try to collect a class
called `TestResult`).
- **ADF.** The regression is $\Delta x_t=\rho x_{t-1}+\sum_{i\le p}g_i\Delta x_{t-i}[+c][+dt]+e_t$ and the statistic
  is the classical t of ρ.
  - Autolag (EC6, statsmodels-compatible) fits every lag 0..maxlag on the **common** sample of n − 1 − maxlag rows and
    refits the chosen lag on its own sample. The default maxlag is $\lceil12(n/100)^{1/4}\rceil$ capped at
    n//2 − n_trend − 1. The "t-stat" rule keeps the last lag with |t| ≥ 1.6448536.
- **MacKinnon tables (EC5)** are embedded.
  - The (1994) p-value polynomials give $p=\Phi(\sum c_j\tau^j)$.
  - The (2010) critical-value response surfaces give $\beta_\infty+\beta_1/T+\beta_2/T^2+\beta_3/T^3$.
  - Coverage is regressions n / c / ct with N = 1, and c / ct with N = 2. `mackinnon_pvalue` and `mackinnon_crit` are
    public.
- **`engle_granger`** runs ADF("n") on the OLS residual. p comes from MacKinnon (1994) with N = 2, and critical values
  from MacKinnon (2010) at T = len(y) − 1 (the statsmodels `coint` convention).
- **`kpss`:** $\eta=\sum S_t^2/(n^2\hat\sigma^2_{LR})$ with Hobijn-Franses-Ooms "auto" lags. p is interpolated from the
  KPSS Table 1 and clamped to [0.01, 0.10] with a flag.
- **Also provided:** `ljung_box`, `arch_lm`, `acf`, `acovf`, `yule_walker`, `levinson_durbin`, and `prefit_ladder`
  (the master-spec "ADF / KPSS → mean + Ljung-Box → ARCH-LM" ladder). Ljung-Box and ARCH-LM default to
  min(10, n//5) lags.

**`garch_spec`** provides `spec_search` / `SpecSearchResult`, a BIC grid (catalog MS.C30) in the `arch` index
convention (ERRATA MS-32). In that convention p counts ARCH ε² lags, o the GJR lags (o ≤ 1, o ≤ p) and q the GARCH σ²
lags, where Bollerslev counts the other way.
- Every cell is fitted by dlab's own QMLE on the **same n** observations; the backcast supplies the pre-sample lags.
- It reports ℓ, k, AIC, BIC and $bic\_pct=BIC+2n\ln100$, the ×100-return BIC (GV-10), plus boundary flags.
  `as_grid("bic")` gives the p × q heatmap.

**EC7, the statarb delegation (a released behaviour change).** `statarb.hedge_ratios._engle_granger` now delegates its
residual regression to the shared ADF kernel (regression "n").
- `adf_stat` is bit-identical on both venvs, and the legacy keys are unchanged.
- Two keys are added: `pvalue` (MacKinnon 1994, N = 2, "c") and `critical_values_finite` (MacKinnon 2010).
- Edge cases now raise ValueError. The source comment was corrected from MacKinnon (2010) to (1991).

###### 1.3.2 `dlab.distributions` (16 names; modules `laws`, `pricing`, `smile`)

**Laws (DL1).** The `StandardizedLaw` protocol (E Z = 0, Var Z = 1) has six implementations:
- `Normal`;
- `Laplace`, with scale $1/\sqrt2$ and $M_Z(u)=1/(1-u^2/2)$ for $|u|<\sqrt2$ (GV-06);
- `StudentT`, which is innovation-only: $M_Z(u)=\infty$ for every u ≠ 0, so pricing refuses it;
- `TruncatedStudentT`, reading B (DL3): the unit-variance law is supported exactly on ±c with c = `truncation_sd` = 10.
  The pre-truncation point a solves $a/\sqrt{v(a)}=c$; for ν = 4 the closed form is $a=\sqrt{c^2-3}$;
- `PoissonNormalMixture`, the Merton terminal law (GV-11), with `from_merton` and
  $\sigma_{total}=\sqrt{\sigma_d^2+\lambda(\mu_J^2+\delta^2)}$;
- `Cauchy`, an inadmissible demonstration law.

The kernels `std_normal_logpdf` and `std_t_logpdf` serve the QMLE. Every law exposes `second_moment_negative()`,
$\kappa^-=E[Z^2\mathbf 1(Z<0)]$, which is the GJR persistence moment (ERRATA GV-07: never P(Z < 0)). For the
symmetric P6 laws κ⁻ = ½.

**`law_price` (DL4–DL7).** The signature is `law_price(S, K, T, r, sigma, q=0.0, right="call", *, law, greeks=False,
method="auto", ...)` and it broadcasts over all inputs.
- **Terminal law.** $X=\ln(S_T/F)=\mu+sZ$ with $s=\sigma\sqrt T$ and martingale correction $\mu=-\ln M_Z(s)$, so every
  law is forward-matched and variance-matched.
- **OTM side in payoff form.** $\text{call}=DF\cdot K\int_{z_k}^{z_{hi}}\mathrm{expm1}(s(z-z_k))f_Z(z)dz$, with the
  ITM side by parity.
- **Quadrature.** A deterministic composite Gauss-Legendre rule: 32 nodes per panel, panel width ≤ 0.5 in z, with
  breakpoints at kinks and support ends. Prices are therefore smooth in the inputs.
- **Tail limits** satisfy both the Q tail and the share-measure tail, absolutely and strike-relatively (GV-22,
  GV-28).
- **Admissibility.** `InadmissibleLawError` is raised before any integration when $M_Z(s)$ is not finite (for
  example Laplace at s ≥ √2).
- **Labels.** `"Q-model:law:<name>"`. Vega is ∂V/∂σ at fixed law shape, with `vega_kind="sigma"` and
  `vol_basis="model:law:<name>:sigma"`, so exposure never sums it with `bs_iv` rows.
- **Greeks after review.** θ, ρ, ε and `rho_b` are analytic from the node masses (plan deviation 26). At degenerate
  kink cells the one-sided limits use P(Z < 0).
- **Mixture zones.** Since fix R2-DIST-1, mixture components narrower than panel_width/4 get local-coordinate zones
  of half-width $R_n=\max(12,\sqrt{2(\ln(1/sd_n)+45)})$ standard deviations.
- **Smiles.** `law_smile`, `smile_from_prices` / `LawSmile` and `compare_laws` / `LawComparison` mask prices below
  1e-14·F with code `below_price_floor`.

###### 1.3.3 `dlab.volforecast` (37 names; modules `base`, `innovations`, `recursions`, `garch`, `ewma`, `estimation`, `evaluation`, `bridge`, `providers`, `vrp`)

**Types and protocols.** `ForecastResult`, `FitResult`, `FilterResult` and `ForecastInput`; the protocols `VolModel`,
`Forecaster` and `PForecastProvider` (whose method is `forecast(asof, horizon_sessions) -> ForecastResult`); and
`session_date`, `session_dates`, `expected_total_variance`.
- The session rule maps each stamp to its **UTC calendar date**, and selection is session ≤ asof.
- The unit constants are `ANNUALIZATION_DEFAULT` = `SESSIONS_PER_YEAR`, `PCT_SCALE` = 100 and `VOL_POINTS` = 100.

**Model.** The GARCH family is implemented in `garch` (`GarchSpec`, `fit`, `filter_variance`, `forecast`,
`forecast_with_params`, `simulate` → `SimulatedGarch`, `news_impact`, `garch_moments`, `GarchModel`,
`GarchForecaster`, `ParamForecaster`) and `ewma` (`EWMAModel`, `EWMAForecaster`, `ewma_variance`):

$$\sigma_t^2=\omega+\sum_{i\le p}\alpha_i\varepsilon^2_{t-i}+\sum_{i\le o}\gamma_i\varepsilon^2_{t-i}\mathbf 1(\varepsilon_{t-i}<0)+\sum_{j\le q}\beta_j\sigma^2_{t-j}.$$

- **Persistence.** $P=\sum\alpha+\kappa^-\sum\gamma+\sum\beta$, $\bar\sigma^2=\omega/(1-P)$, and half-life
  $\ln\tfrac12/\ln P$.
- **Forecast.** $E_t\sigma^2_{t+h}=\bar\sigma^2+P^{h-1}(\sigma^2_{t+1}-\bar\sigma^2)$ for the (1,1) family, and
  $TV(H)=H\bar\sigma^2+(\sigma^2_{t+1}-\bar\sigma^2)\frac{1-P^H}{1-P}$. Other orders use the recursion with
  $E\varepsilon^2=E\sigma^2$.
- **News impact.** $NIC(e)=\omega+(\alpha_1+\gamma_1\mathbf 1(e<0))e^2+[\dots]\bar\sigma^2$.
- **EWMA.** λ = 0.94 fixed, with a flat forecast.
- **Backcast (VF3).** The arch-compatible rule: bc is the 0.94-weighted mean of the window's first min(75, n) ε².
  Pre-sample $\varepsilon^2=\sigma^2=bc$ and $\varepsilon^2\mathbf 1(\varepsilon<0)=bc/2$. The induced in-sample
  look-ahead is recorded as `n_backcast_lookahead` (n for `init="sample_var"` after fix R3-VF-03).
- **Model ids.** `arch{p}-{dist}`, `garch{p}{q}-{dist}` and `gjr{p}{q}-{dist}` (dist normal / t), plus `ewma`.
  Forecast labels are `"P-forecast:<id>"`.

**Own QMLE (`estimation`, VF4 / VF5)** works on RMS-scaled data x = r/s.
- **Objective.** The mean negative log-likelihood, evaluated under `errstate`. It returns a finite penalty of 1e12 for
  σ² ≤ 0 or any non-finite term.
- **Bounds and constraints.** ω ≥ 1e-12, α, β ∈ [0, 1], γ ∈ [−1, 2], ν ∈ [2.05, 500]. The constraints are a
  `LinearConstraint` α + κ⁻γ + β ≤ 1 − 1e-6 and α_i + γ_i ≥ 0.
- **Starts.** A deterministic start grid: persistence {0.90, 0.97, 0.995} × α-share {0.05, 0.10, 0.20} (× γ₀, × ν₀).
  The best two starts go to SLSQP (ftol 1e-10).
- **Warnings.** Every `minimize` runs under `catch_warnings(record=True)`, and the messages are counted in
  `diagnostics["optimizer_warnings"]`.
- **Map back.** Exact: $\omega=\omega_xs^2$, $\mu=\mu_xs$, $\ell_{dec}=\ell_x-n\ln s$ (GV-10 generalized).
- **Standard errors.** Non-robust inverse Hessian, or the Bollerslev-Wooldridge sandwich $H^{-1}JH^{-1}$, which is the
  default. The Hessian is a four-point central difference, Richardson-extrapolated.
- **Refusals.** A constant series, or a constant |r| under `mean="zero"`, raises (fix R3-VF-02); so does n < 100.

**Evaluation (`evaluation`).** The module provides `qlike`, `mse`, `parkinson_variance`, `mincer_zarnowitz` /
`MZResult`, `diebold_mariano` / `DMResult`, `rolling_origin` / `RollingForecasts`, `evaluate` / `EvaluationResult` and
`PathForecaster`.
- **QLIKE (VF8, GV-24).** The "patton" form $L=h/f+\ln f$ is defined at a zero proxy and is used for averages and DM.
  The "normalized" form $h/f-\ln(h/f)-1$ is reported. The two have identical differentials.
- **Parkinson.** $\sigma_P^2=(\ln H/L)^2/(4\ln2)$.
- **Mincer-Zarnowitz (VF10, GV-26).** Two forms: "ols", $h=a+bf+u$, and "gls" (Patton-Sheppard), $h/f=a(1/f)+b+u$,
  which is the inferential default. Each uses Bartlett HAC with lags max(NW94, H − 1) and a Wald test of
  (a, b) = (0, 1), $p=e^{-W/2}$.
- **Diebold-Mariano (VF9, GV-25).** A uniform kernel with lag h − 1, the HLN factor
  $\sqrt{(n+1-2h+h(h-1)/n)/n}$, and $t_{n-1}$ p-values. A non-positive long-run variance falls back to Bartlett and is
  flagged.
- **Failure policy (VF7).** A non-converged refit keeps the last converged parameters (NaN with `no_converged_fit`
  until one exists). A forecast f ≤ 0 becomes NaN with `nonpositive_forecast`. `nanmean` / `nansum` are never used.

**Bridge (`bridge.forecast_value`).** The signature is `forecast_value(S, K, T, r, forecast, q=0.0, right="call", *,
sessions=None, asof=None, expiry=None, holidays=(), weekmask="1111100", max_stale_sessions=3, greeks=False, order=1)`:
a `ForecastResult` sits in the sigma slot (plan deviation 20).
- It computes $\sigma_{BS}=\sqrt{TV(n)/T_{cal}}$ and prices with `greeks.bsm` on T_cal.
- **Labels.** The result carries `"P-forecast:<id>"` with model_id `black_scholes:forecast_bridge`. Its Greeks are
  sticky-σ, and θ is not forecast-consistent.
- **Stale origins (VF12, since fix R3-VF-01).**
  - The gap is $g=\mathrm{busdays\_between}(origin, asof)$.
  - An origin after asof raises naming `forecast`.
  - $0<g\le3$ uses $TV=total\_at(g+n)-total\_at(g)$, flagged `stale_origin` / `gap_sessions`.
  - A larger g raises naming `asof`.

**Providers.** `ConstantVarianceProvider`, `ArrayProvider` and `ModelProvider`, plus `RFSVProvider` in roughvol.

**VRP (`vrp_term_structure` / `VRPResult`, `vrp_rows` / `VRPRows`; VF13).**
$VRP=\sigma^2_{MF}-TV/\tau$ on the same τ for both legs, with $VRP_{total}=\sigma^2_{MF}\tau-TV$ and
$vrp\_vol\_points=100(\sqrt{\sigma^2_{MF}}-\sqrt{TV/\tau})$.
- **Labels.** The fields carry both the MFIV label (`"Q-model-free"`) and the P-forecast label. This is the one
  sanctioned Q − P difference.
- **Checks.** τ must match the expiry within one calendar day, `mfiv_asof` is required, and `settlement="pm"` is the
  default.
- The legacy `measures.variance_risk_premium` is unchanged and pinned.

###### 1.3.4 `dlab.roughvol` (28 names; modules `fbm`, `rfsv`, `scaling`, `bias`, `adapters`, `forecast`, `benchmarks`, `evaluate`, `longmemory`)

All of this runs on synthetic data; the time unit is sessions (RF2).

- **`fbm`.** `fbm_cov` is $\tfrac12(t^{2H}+s^{2H}-|t-s|^{2H})$ and `fgn_autocov` is
  $\gamma(k)=h^{2H}\tfrac12(|k+1|^{2H}-2|k|^{2H}+|k-1|^{2H})$. `simulate_fgn` / `FGNPaths` uses Davies-Harte (Wood-Chan
  embedding, m = 2n) with a Toeplitz-Cholesky cross-check. Draws are batch-invariant, with
  `z = fgn_rng.standard_normal((n_paths, 2, m))` after `rng.spawn(3)` (RF3).
- **`rfsv`.**
  - `simulate_rfsv` / `RFSVPaths` is an Euler fOU on log σ: $X_{n+1}=(1-\alpha\delta t)X_n+\nu\Delta W^H_n+\alpha\delta t\,m$,
    with an optional price path that requires an explicit μ (RF12). There is no leverage, and the scheme's variance is
    discrete (RV-22).
  - `daily_proxy` supports point, last-k and full-day modes.
  - `fou_autocov` (E10) uses the spectral form
    $Cov(\Delta)=2K\int_0^\infty\cos(\Delta x)\frac{x^{1-2H}}{\alpha^2+x^2}dx$, $K=\nu^2\Gamma(2H+1)\sin(\pi H)/(2\pi)$,
    by split quadrature (algebraic weight on [0, ε], QAWO on [ε, 1], QAWF on [1, ∞); RV-24). Any
    `IntegrationWarning` gives NaN.
  - The corrected $u^{2H-2}$ closed form exists only for H > ½ as a cross-check (RV-02).
  - `m2_model` returns $2(Var-Cov(\Delta))$.
- **`scaling`.** `m_q_delta` gives $m(q,\Delta)=E|\log\sigma_{t+\Delta}-\log\sigma_t|^q=K_q\nu^q\Delta^{qH}$ by the
  paper-literal offset method. `fit_scaling` / `ScalingFit` runs a per-q OLS of log m on log Δ, so $\hat H=\zeta_2/2$
  and ν̂ is always on the log σ scale. Its OLS SEs are labelled `ols_descriptive`: they understate sd(Ĥ) 5–9× (RV-23).
  `split_sample_H` is also provided.
- **`bias`.** `f_theta`, with
  $f(\theta)=[(1+\theta)^a-2-2\theta^a+|1-\theta|^a]/((2H+1)(2H+2)\theta^2)$, $a=2H+2$, evaluated with a
  cancellation-free series below θ = 1e-2. Also `m_delta`, and `table_c1` (the paper's Table C.1 proxy-averaging bias:
  δ = 1/24 gives (0.263, 0.161), δ = 1/3 gives (0.230, 0.184) at H 0.14, α 0.3).
- **`forecast`.** `kernel_weights`, `c_H`, `RFSVForecaster` and `RFSVProvider`.
  - The E11 kernel is discretized into bucket masses $w_k=W_c(k/\Delta)-W_c((k+1)/\Delta)$ with the `betainc`
    complement $W_c(x)=I_{1/(1+x)}(\tfrac12+H,\tfrac12-H)$ (no cancellation, RV-15).
  - K = 1000 sessions with left alignment. Under short history the prefix is renormalized by its cumulative mass
    (flag `short_history`). Weights are cached per (H, Δ, K).
  - E12 gives $E_t\sigma^2_{t+\Delta}=\exp(\hat s_{t+\Delta}+v/2)$. The "paper" correction is
    $v/2=2c(H)\nu^2\Delta^{2H}$ with $c(H)=\Gamma(3/2-H)/(\Gamma(H+\tfrac12)\Gamma(2-2H))$. The "discrete" [X] form is
    $v/2=2\nu^2MSE_{unit}$, the exact variogram MSE of the actual weights. Overflow gives NaN (RF10).
  - Trailing H (RF7): the scaling fit is refreshed on [max(0, a − 999), a] at the absolute anchors
    a_j = 299 + 20j. Ĥ outside (0.02, 0.45) gives `h_outside_guardrail`, and a failed fit gives `scaling_fit_failed`
    (fix R4-06).
  - Given (H, ν) require `params_provenance` ∈ {`"given_ex_ante"`, `"full_sample"`}.
- **`benchmarks`.**
  - `ARForecaster` fits p lags (not p + 1; RV-06) by Yule-Walker / Levinson-Durbin ("iterated_yw", the default) or
    "direct_ols".
  - `HARForecaster` with `convention="paper"` uses the spec-literal regressors: 6 and 21 terms divided by 5 and 20,
    which only rescale the coefficients (RV-21). "corsi" is the alternative.
  - Ids are `ar5`, `ar10`, `har`, `har-corsi` and their `-var` variants.
  - Log-space forecasts report $\exp(m+v/2)$.
- **`evaluate`.** `p_ratio` computes $P=\sum(y-\hat y)^2/\sum(y-\bar y)^2$, with a whole-sample ȳ (look-ahead,
  flagged) or an expanding ȳ. `backtest` / `BacktestTable` runs on `volforecast.evaluation.rolling_origin`, the only
  rolling loop. Targets are "log_var" (Table 5.1), "var" (Table 5.2, with variance-level benchmarks since fix R4-02)
  and "total_var". `lookahead="paper"` builds `RFSVForecaster(H=Ĥ, nu=ν̂, params_provenance="full_sample")`.
- **`longmemory`.** `vt_scan` (the variance-of-sums slope), `fracdiff` (demean first, RV-25), `acf_bartlett`
  ($SE_k=\sqrt{(1+2\sum_{j<k}\hat\rho_j^2)/N}$, RV-20) and `covariance_structure` (E8 / E9 regressed on $\Delta^{2H}$).
- **`adapters`.** `prepare_rv`; zero RV is dropped with a warning and NaN raises by default (RF11).

###### 1.3.5 `dlab.greeks.surfaces` and `dlab.greeks.shadow`

**Surfaces.** `GreekSurface`, `option_surface`, `book_surface`, `structure_surface` and `tau_min_years`.
- They are computed only through `greeks.bsm` or `dlab.exposure`, never through `core.market.scenario_grid`, which
  floors σ silently.
- **τ_min clamp (GS2).** $\tau_{eff}=\max(\tau,\tau_{min})$ with 1 ACT/365F minute = 1.902587519025875e-06 years. Every
  clamped cell is recorded, and `tau_min_minutes=None` restores the R2 NaN cells.
- **Axes.** "tau", "elapsed" and "sessions" (a labelled trading-time mode).
- **σ → 0.** No σ floor (GV-18); the forward kink gives NaN with `sigma_zero_kink`.
- Sticky-strike only.

**Shadow Greeks.** `shadow_greeks` / `ShadowGreeks` (with `to_display` → `ShadowDisplayGreeks`), and
`trailing_spot_vol_beta` / `SpotVolBeta`.
- Along $\sigma(S)=\sigma_0+s(S-S_0)/S_0$:
  $\Delta_{sh}=\Delta+(s/S)\nu$ and $\Gamma_{sh}=\Gamma+2(s/S)\,\text{vanna}+(s/S)^2\text{volga}$.
- The η coefficient is $\nu+[\text{vanna}+(s/S)\text{volga}]\Delta S$. The spec omitted the volga cross term (GV-05).
- **Trailing β (GS7).** `econometrics.rolling_ols` of Δσ on the simple return over (t − w, t], with window 60. β[t] is
  held from close t. Runs of unchanged IV of length ≥ 5 are warned about, and `iv_tag` records the semantics (GV-30
  sign note for sticky-delta).
- **Labels.** Δ^sh and Γ^sh carry (pricer label, `"P"`); β is `"P"`.

###### 1.3.6 `dlab.structures.ladder` — `QuoteLadder`, `LadderPricer`, `LadderArbitrageError`

The ladder prices the four FLEX legs of a buffer / cap structure off a ladder of quoted European calls at one expiry.
- **Node refusal (QL2).** `diagnostics.check_chain(..., TolerancePolicy(mode="market"))`.
- **Exact global interpolant refusal (QL3).** The PCHIP on call prices (Fritsch-Butland) preserves monotonicity but
  neither convexity (DO-20) nor the slope bound (DO-28). On each interval f″ is linear and f′ quadratic, so the checks
  are exact. An interval fails when min f″·h² < −tol or f′ leaves $[-e^{-rT},0]$ by more than tol/h, with
  tol = max(1e-6·S, half-spread).
- **Precedence.** nodes → `interp.slope` → `interp.convexity` → `interp.monotone`. The full list of failures is in
  `.report`.
- **No extrapolation**, except for the deep leg: it is priced at the forward intrinsic $Se^{-qT}-K_de^{-rT}$ by parity
  with an assumed-negligible deep put. Its bounds are recorded and warned about, never refused.
- **`LadderPricer`** is BS sticky-strike at the frozen ladder IV σ_L(K). It carries the single seam label
  `"Q-model:quote_ladder_sticky_strike"` (QL5), while the ladder's own nodes are `"traded"` and its interpolated values
  `"Q-model-free"`.
- **Phase 4 edits.** `structures.roll.solve_plug` refuses a bracket outside `strike_range` (QL6), and a plug above
  K_max is `PlugExistenceError` case "d". `deep_leg_check` gains a "quotes" branch. Battery item 10's quote-ladder
  variant was activated at G9 (TR-P4-18 is implemented).

###### 1.3.7 Cross-cutting fix: bool refusal

`dlab._util.arrays.as_real_array` refuses Python and numpy bools. `greeks.bsm` (`price`, `greeks`, `black76`) now
raises on bool inputs. Before the fix, `bsm.price(True, 100, ...)` returned 2.9e-233. The regression test is
`greeks/test_p6_fix_bsm_bool.py` (58 cases). Every other Phase 2–5 engine still accepts bools (owner question O-1).

##### 1.4 Validation

The oracle is `_p6_oracle` (six domains). There are 136 `stats_oracle` tests in `tests/stats_oracles/`
(`test_sm_regression.py`, `test_sm_timeseries.py` and `test_arch_garch.py`) against statsmodels 0.15.0 and arch
9.0.0. Golden values (contract Appendix A) include:
- **Normal ≡ BS** through the law pricer: 2.460608286772217. **Mixture ≡ Merton**: 3.024690252559403 /
  11.885755689628057, σ_total 0.229128784747792. Laplace closed form: 93.739248269946.
- **GARCH recursion:** log-likelihoods 12.773002185258 (normal) and 12.406807088184 (std-t). G-SCALE:
  −9210.3403719762. ×100 BIC: 9899.811.
- **Recovery (GV-27):** planted GARCH (1e-6, .08, .90), t with ν = 6, GJR (1e-6, .03, .09, .90). Bands are Bonferroni
  with non-slow $z_B(33,.01)=3.6127$. The slow joint test requires ≥ 57/60; measured per-parameter 2-SE coverage was
  0.967 / 0.950 / 0.950.
- **Test sizes (Monte Carlo):** DM uniform+HLN 0.0550 vs 0.1067 (without HLN); MZ GLS 0.052 vs levels 0.128 (GV-25,
  GV-26).
- **statarb EG pin:** −3.028303823806 / −2.922222732841 bit-identical.
- **RFSV:** total-variance bias of the "paper" correction 1.017503 / 1.012313 / 1.007600 at Δ 1 / 5 / 20 ("discrete" is
  exactly 1). The kernel retains 0.9946 / 0.9849 / 0.9635 of its mass at K = 1000. The left-bucket MSE/Δ^{2H} is
  0.7911 against a BLUP of 0.749 at Δ 1.
- **Ladder G17b:** convex ladder [100, 200, 300] / [300, 205, 175], slope excess −0.316130. Every one of the 43
  slope-breaching mock ladders also breaches convexity.
- **HAR spec-literal regressors:** 31.8 / 19.95. Corsi: 27.0 / 18.5. The 6/21-term means give identical forecasts.

##### 1.5 ERRATA added in Phase 6

**New entries** (the review round added none, because its findings were code defects):

| Id | Content |
|---|---|
| GV-23 | Bridge flatness and long-run acceptances hold only on the session basis. |
| GV-24 | The normalized QLIKE is +∞ at a zero proxy. |
| GV-25 | DM kernel. |
| GV-26 | MZ levels Wald test is oversized. |
| GV-27 | Recovery bands and `arch` comparisons. |
| GV-28 | Strike-relative tail limits. |
| GV-29 | ATM IV of variance-matched laws. |
| GV-30 | Sign of the sticky-delta β. |
| RV-23 | Scaling SEs are descriptive. |
| RV-24 | E10 quadrature recipe. |
| RV-25 | Demean before fractional differencing. |
| RV-26 | V(t) fixture tolerance. |
| RV-27 | The R² ≥ 0.95 gate is a warning. |
| MS-32 | GARCH(p, q) index convention. |
| DO-28 | PCHIP breaches the call-slope bound. |

**Clarifications** to GV-15, HP-21, GV-07, GV-10, GV-08, DO-20, RV-01, RV-09, RV-11, RV-13, RV-22 and MK-14.

**Counts:** GV 8 → 16, RV 10 → 15, MS 18 → 19, DO 14 → 15. Additional entries 143 → 158; numbered entries 283 → 298.

##### 1.6 Review findings

The review produced **24 findings: 4 major and 20 minor**, with no blocker.

- **R1-ECON-01 (Wald test on a singular RVR′).** A cluster covariance with G = 3 tested on q = 3 restrictions gave
  W = 7.18e16, p = 0 and "reject" (smallest eigenvalue +3.0e-18). It now returns NaN with `rvr_rank` ≤ 2.
- **R2-DIST-1 (narrow mixture spike).** For σ_d = 1e-6 the K 102.5 call priced at 0.99743, 27% below Merton's
  1.3760450636. After the fix the error is within 1e-11·max(S, K) for σ_d down to 1e-12 and δ = 0, and the cost fell
  from 13–14 s to 0.05–0.3 s per 100 strikes.
- **R3-VF-01 (the bridge ignored the forecast origin).** It gave TV = 3e-6 whatever the origin. A stale Friday origin
  now gives 5e-6 (g = 1, flagged), and a future origin raises.
- **R4-01 (rolling-H backtest budget).** The run took 22.4 s against a 20 s budget. A per-origin Yule-Walker fast path
  brought it to 18.2 s alone, and the guard became best-of-two (owner question O-2).
- **Minors included:**
  - R1-ECON-02: cluster t(G − 1) p-values (0.190 → 0.255).
  - R2-DIST-2: skew-law kink delta 0.5 → 0.565441.
  - R2-DIST-3: t constant at large ν.
  - R2-DIST-5: `law_price(True, …)`.
  - R3-VF-02: constant-series refusal.
  - R4-02: variance-level benchmarks for Table 5.2.
  - R4-03: the Fig 3.1–3.3 caption now reports computed curvature.
  - R4-04: pandas removed from a notebook.
  - R4-05 / R4-06.
  - R5-01: `ShadowDisplayGreeks` labels.
  - R5-02 / R5-03: timing guards.
  - R5-04 to R5-06: surviving mutants killed.

##### 1.7 Figures and notebooks

- **`notebooks/distributions_lab.py`** writes `docs/figures/distributions/` with D1 (`D1_densities`,
  `D1_densities_log`), D2 (`D2_price_diff`, law − BS), D3 (`D3_smiles`) and D4 (`D4_greek_profiles`).
- **`notebooks/rough_volatility.py`** writes `docs/figures/roughvol/`. That is 11 PNGs (Figs 2.4–2.6 scaling, 2.7
  increments, 3.1–3.3 autocovariance, 3.4 FSV m2, 3.5 proxy bias, 3.6 σ path, 4.1 V(t), 4.2 ACF, C.1 f(θ), C.2 m(Δ),
  kernel weights) and `rough_tables.txt`, with an optional real-data branch through `$DLAB_RV_CSV`.
- **`notebooks/volforecast_lab.py`** writes `volforecast_lab.txt`.
- The viz modules are `dlab.viz.distributions` and `dlab.viz.roughvol`.

##### 1.8 Limitations, deferrals and open decisions

**Limitations.**
- MacKinnon tables cover N ≤ 2. KPSS p-values are clamped.
- The backcast look-ahead covers min(75, n) observations.
- QMLE parameters are "optimizer statements" (about 1e-5 relative apart across scipy versions). Innovation laws are
  symmetric only, with o ≤ 1 and p, q ≤ 9.
- Truncated-t prices are c-sensitive: a K 400 call at T 2 is 2.73 at c = 5 and 48.8 at c = 20.
- RFSV is synthetic-only, and the "paper" correction is low by 0.5–1.75%.
- The quote-ladder refusal is global, so a realistic deep-ITM ladder is refused.

**Deferred.**
- Data-gated (runbook `phase6_data_gated.md`): RFSV on real RV, the S&P GARCH BIC heatmap, VRP history and the
  `[stats]` environment.
- Model extensions: EGARCH / APARCH, DCC, Duan / Heston-Nandi, skew-t, NIG / VG, COS, rough Bergomi / rough Heston.
- Items moved to P7: sticky-delta β, smile surfaces, `CalibratedSurfaceAdapter`.
- Items moved to P8: Track A, Track D graph, D5, regimes, G1 / G2 rendering, shadow Greeks in surfaces, HP.C15 VaR,
  meanvar, the statarb OLS move.

**Open owner decisions.** §15 lists 27 items (QMLE scaling, backcast, QLIKE / DM / MZ forms, VRP labels, provider
signature and the UTC session rule, truncated-t reading, law vega kind, τ_min clamp, ladder items (a)–(g), GARCH index
convention, `_engle_granger` additive keys, cluster default, and others). The build and review added:
- **O-1 bool policy.** Refused in all Phase 6 modules and `greeks.bsm`; about 37 Phase 2–5 modules still accept bools.
- **O-2 timing guards.**
- **O-3 to O-9.** Export of `ShadowDisplayGreeks`, analytic law Greeks, units on laws, extra names, the `spec_search`
  label, the `ewma_weights` reading, and the MK-14 clarification.


**Suite (P6 close-out):** 15465 passed, 1 failed (Phase 2 timing guard), 7 skipped on numpy 2.x; 15116 / 0 / 43 on the
1.26 floor. The 7 skips are the data-gated tests, catalog #15 and the pandas-missing checks. Phase 5 exited with 10293
passed.

---

#### 2. Phase 7 — Q calibration & rates (v0.8.0, 2026-11-30)

##### 2.1 Purpose and motivation

Phase 7 is the **risk-neutral (Q) counterpart** of Phase 6. Its components are:
- an arbitrage-checked implied-volatility surface built from a chain snapshot;
- a model-agnostic calibration harness whose default residual space is implied vol (**calibration in IV space**,
  ERRATA MS-33 / MS-34; bug-catalog #15);
- Heston, Merton and SABR fits;
- Heston engine extensions (grid pricing with CF caching, a four-way vega, the Forde-Jacquier limit, MC with ∫v and
  variance reduction);
- Black-Scholes Monte Carlo with Δ / Γ hedge control variates;
- a recalibration P&L split;
- a working calibrated-surface adapter for the structures engine;
- box-spread implied financing rates;
- exact vol-swap convexity under the CIR variance law.

The guiding rule is the vocabulary: calibrated quantities are `"Q-model:<id>"`, quoted ones `"traded"`, and
model-free derived ones `"Q-model-free"`. Heston P parameters exist only through Heston's Eq. 27 conversion. **No
existing pricing function changed**: `heston.price`, `heston.price_mc`, `monte_carlo.price`, `implied_vol` and
`mark_variance_swap` are pinned by AST to their 38b665b form (8 frozen signatures).

##### 2.2 Build history

Five readers wrote the contract. The architect found one defect the readers had missed: a complex-step derivative of
σ_B through the log form of x(z) at K = F drops the −ρz/2 term. That gave an α-fixed Δ of 0.5817065 instead of
0.5720710.
- **Revision 2** fixed seven goldens or tolerances. Among them, the Merton condition numbers were corrected to
  38.04 / 23.28 / 71.10 / 328.93.
- **Revision 3** answered the critics: 1 blocker, 20 majors (17 distinct) and 30 minors, all blockers and majors
  applied.
- **G0** gained 11 ERRATA entries and 8 clarifications. The id map was the identity (next free ids HP-30, MS-33,
  VS-24). Seven oracle sub-gates built `_p7_oracle` (`surface`, `calib`, `heston`, `sabr`, `rates`, `mc`, `varswap`).
- **Builders:** B1 `vol.surface`; B2 harness and `calibration.synthetic`; B3 Heston extensions; B4 Heston / Merton
  fits and bug #15; B5 SABR; B6 recalibration and the adapter; B7 box rates; B8 control variates; B9 convexity, F5,
  `viz.calibration` and the notebook.

##### 2.3 Components

###### 2.3.1 `dlab.vol.surface` (exported: `build_surface`, `VolSurface`, `SurfaceSlice`, `ArbitrageReport`, `SurfaceArbitrageError`, `skew_spot_vol_beta`, `smile_dynamics_beta`, `snapshot_content_id`)

The build order is normative (SF2):
1. An American snapshot raises unless `allow_american=True`.
2. `filter_quotes`.
3. Per expiry, F and DF:
   - `forward="parity"` with `parity_weighting="ols"` (default) runs `snapshot.parity_forward`, which regresses
     $C-P=DF(F-K)$ on centred strikes over **all** filtered pairs. The HP §6 A3 ATM-window regression is not adopted
     because it barely improves F and degrades DF (HP-31; SF-G3 rmse 0.0330 WLS vs 0.0524 OLS).
   - `"wls_spread"` [X] is opt-in, with weights $1/(h_C^2+h_P^2)$; locked pairs are dropped and counted (fix R1-SS-03).
   - DF comes from the snapshot r, from the parity fit, or from a `DiscountCurve`.
4. The **OTM** leg (put for K < F, call for K ≥ F) is inverted in forward space with `implied_vol(mid, S′ = F·DF, K, τ,
   r′ = −ln DF/τ, q′ = 0)`. A missing OTM quote is skipped and counted, never filled by parity. `low_vega` nodes stay
   on the surface with `use_in_fit=False`.
5. Weights.
6. The interpolant and the arbitrage report.

**Coordinates.** $k=\ln(K/F)$ and $w=\sigma^2\tau$. The strike interpolant is **PCHIP on w(k)** by default, with
"cubic" (natural spline, 3.6× more accurate on smooth smiles but able to oscillate) and "linear" as alternatives. In
time, w is linear in τ at fixed k, and F, DF are log-linear.

**No extrapolation** by default: a query outside the nodes raises naming K. `extrapolation="flat"` /
`time_extrapolation="flat"` hold the edge IV under the label `"Q-model:flat_wing"`.

**Arbitrage report** (policy "flag" by default, never repair; "raise" gives `SurfaceArbitrageError`):
- the node battery `check_chain` at the slice's own F and DF;
- **Durrleman** $g(k)=(1-\frac{kw'}{2w})^2-\frac{w'^2}{4}(\frac1w+\frac14)+\frac{w''}2$, flagged when g < −1e-8 on a
  401-point grid (`durrleman_g`);
- price convexity;
- calendar (w non-decreasing in τ at fixed k, proportional carry);
- the Lee wing slope ≤ 2 (`lee_slope_ok`).

Non-positive interpolated w is a `butterfly_durrleman` finding with `n_nonpositive_w` (fix R1-SS-01). Codes from
`VolSurface.iv(..., return_info=True)` are "ok", "nan_input" and "nonpositive_total_variance". `VolSurface.otm_price`
gives OTM prices off the surface; this resolves the Phase 5 deferral of "smile interpolation of market quotes" for the
MFIV cross-check.

**Smile dynamics (GV-30).** `smile_dynamics_beta(skew, rule)` returns 0 for sticky-strike, −skew for sticky-moneyness
and +skew for sticky-local-vol, in decimal vol per unit log-return of spot. The label is
`"Q-model:smile_dynamics:<rule>"`, and the result type is `SkewBeta`.

**Snapshot id.** `snapshot_content_id` is "sha256:" plus 16 hex characters of the canonical bytes.

###### 2.3.2 `dlab.calibration` (26 names; modules `least_squares`, `synthetic`, `heston`, `merton`, `sabr`)

**Harness (`least_squares`).** The types are `QuoteSet` (from a surface or arrays), `ModelSpec`, `CalibrationProblem`,
`calibrate` → `CalibrationResult` / `SliceFits` / `StartRecord`, `identifiability` → `IdentifiabilityReport`,
`IdentifiabilityWarning` and `latin_hypercube`.

- **Quotes.** $k_i=\ln(K_i/F_i)$ and Black vega $DF\,F\,\varphi(d_1)\sqrt\tau$.
- **Weights** (`WEIGHT_KINDS`), normalized per slice: "vega" (default) $w_i=\text{vega}_i/\sum\text{vega}$; "unit"
  1/n; "spread" $\propto1/h_i^2$.
- **Residuals** (`SPACES`):
  - "iv" (default): $r_i=\sqrt{w_i}(IV_{model}-IV_{mkt})$, with exact inversion of the model price through Black-76 in
    spot form;
  - "vega_scaled_price" [X]: $\sqrt{w_i}(P_m-P_{mkt})/\text{vega}_i$;
  - "price": $\sqrt{w_i}(P_m-P_{mkt})$.
  - A non-finite model IV becomes the finite penalty $\sqrt{w_i}\cdot$`PENALTY_IV` (1.0 vol) and is counted (HP-33:
    rounding-negative Heston prices have no IV).
- **Optimizer (CH3).** `scipy.optimize.least_squares(method="trf", jac="2-point", x_scale="jac", loss="linear")` with
  every keyword explicit. `LOSSES = ("linear",)`: robust losses are deferred together with robust SEs.
- **Starts (CH4).** Warm start, then the model seed, then x0, then `n_starts` (default 5) Latin-hypercube draws:
  $u_{ij}=(\text{perm}_j[i]+U_{ij})/n$, log-uniform for log-scaled parameters. Warm starts dated after the quotes
  raise (point in time).
- **Standard errors (CH5, ERRATA MS-33).** J is a central-difference Jacobian over the free parameters that are not at
  a bound.
  - Classical: $s^2(J^\top J)^{-1}$ with $s^2=SSR/(n-p)$.
  - Sandwich HC1: $\frac n{n-p}(J^\top J)^{-1}J^\top\mathrm{diag}(r^2)J(J^\top J)^{-1}$.
  - `se="auto"` picks HC1 under vega weights and classical under unit / spread weights; both are always stored. With
    vega weights the classical SE is wrong because the weights are not inverse noise variances: CH-G2 coverage ratios
    were classical 1.52–1.96 vs sandwich 0.99–1.16.
  - Parameters at a bound are snapped onto it with SE NaN (`at_bound`). Zero columns get `unidentified`.
  - Since fix R2-CAL-1, quotes penalized at the solution are excluded from the SEs, cond_n, the dof and the RMSEs.
- **Identifiability.** The column-normalized condition number, singular values, the weakest direction, and
  correlations flagged at |corr| > 0.95. `IdentifiabilityWarning` ("weakly_identified") is issued when cond_n >
  `COND_WARN` = 1e2, a relative SE exceeds 1, or a column is zero.
- **Statuses.** `RESULT_STATUS` = converged, not_converged, all_starts_failed, insufficient_quotes. Warnings include
  `no_residual_dof` and `not_converged`. `rmse_vol_pts` uses `VOL_POINTS` = 100. Every slice is priced with its own
  carry $r_\tau=-\ln DF/\tau$, $q_\tau=r_\tau-\ln(F/S)/\tau$.
- **`to_record()` / `from_record()`** give plain-JSON persistence rows with labels.

**Model adapters.**
- **Heston: `heston_model`, `fit_heston` → `HestonFit`, `heston_seed`.**
  - `HESTON_BOUNDS` (HP §6 A4): κ* [0.01, 20], θ* [1e-4, 1], ξ [0.01, 3], ρ [−0.999, 0.999], v0 [1e-4, 1].
  - `HESTON_BOUNDS_EQUITY` (MASTER §3.7 preset): κ [0.1, 15], ρ [−0.999, 0.5].
  - **`fit_heston` defaults to `scope="joint"`** because single-slice five-parameter fits are unidentified (ERRATA
    HP-30; CH-G4 cond_n per slice 1.98e3 / 4.64e2 / 1.36e3 vs joint 4.51 / 5.47). Per-slice fits free (ξ, ρ, v0) with
    κ*, θ* fixed from a joint fit (`from_joint`).
  - `FellerWarning` is emitted once per fit, never by pricing (deviation 19). Bounds outside the domain raise naming
    `bounds`.
- **Merton: `merton_model`, `fit_merton` → `MertonFit`, `merton_start`, `jump_mean_multiplier`.**
  - The multiplier is $E[J]=e^{\mu_J+\delta^2/2}$ (bug #13).
  - `MERTON_BOUNDS`: σ [0.01, 2], λ [0, 5], μ_J [−1, 1], δ [0.01, 1].
  - Joint by default (spec §7). FT-G7 cond_n: joint 38.04, slices 23.28 / 71.10 / 328.93.
- **SABR: `sabr_model`, `fit_smile` → `SABRFit`.**
  - Always per slice. β is fixed per fit, never co-fitted with ρ. `FIT_MODES` = ("atm", "free"): in "atm" mode α is
    solved from σ_ATM.
  - A `density_check` runs after each slice fit.

**`synthetic.model_chain`** builds European call + put quote snapshots from any K-vectorized pricer. It has seeded
noise and a noise floor at 0, and that floor biases cheap wings upward.

###### 2.3.3 `dlab.models.heston` appends (Phase 7)

The base pricer, unchanged since Phase 1 / 2, is a Gil-Pelaez P1 / P2 form with the trap-free Albrecher CF
$\varphi(z)=\exp(C+Dv_0)$, $d=\sqrt{\beta^2+\xi^2(z^2+iz)}$, $\beta=\kappa-\rho\xi iz$. It uses cancellation-free
branches and adaptive 16-point Gauss-Legendre panels with geometrically graded heads (HP-18). The oracle verifies it
against a **shifted-contour Lewis** pricer (Im z = −α with κ − ρξα > 0) up to |κ − ρξ|τ = 54 at 1e-11·S. Phase 7
appends:

- **`HestonParams`** (fields `kappa`, `theta`, `xi`, `rho`, `v0`, `measure`, `lam`, `provenance`; methods `as_kwargs`,
  `replace`, `to_p`, `from_p`, `feller_ok`, `feller_margin`, `kappa_minus_rho_xi`).
  - It is a hashable value type labelled `"Q-model:heston"` or `"P"`.
  - Eq. 27 gives $\kappa^*=\kappa_P+\lambda$ and $\theta^*=\kappa_P\theta_P/(\kappa_P+\lambda)$; κθ, and so the
    Feller margin, are invariant (HE-G12: κ* = 2, θ* = .045).
  - `replace(measure=…, lam=…)` raises (fix R3-HMC-02).
  - `HESTON_PARAM_NAMES` and `FellerWarning` are appended alongside.
- **`price_grid(S, K, T, r, q=0.0, right="call", *, params, v0=None, greeks=False, quad_tol=1e-12, max_nodes=2**18)`.**
  It broadcasts, shares one adaptive node set and one CF table per T group, and re-solves on v0-clustered node sets
  (at most 16) for cells that miss `quad_tol` (fix R3-HMC-01).
  - Its Greeks follow `heston.price`: vega = ∂V/∂√v0, `vega_kind="sqrt_v0"`, and ε = −τSΔ.
  - Extras: `rho_b` = −τV (dV/dr at fixed b = r − q, GV-02), `d_sqrt_theta`, `parallel_var` (v0 and θ shifted by the
    same variance) and `parallel_vol` (√v0 and √θ shifted by the same vol).
- **Four-way vega.** `vega_report` → `HestonVegaReport` gives {∂V/∂v0, ∂V/∂θ*, ∂V/∂ρ, ∂V/∂ξ}, plus ∂V/∂κ*,
  `vega_sqrt_v0`, `d_sqrt_theta`, `parallel_var`, `parallel_vol`, ε, ρ_r and ρ_b, with a `units` text and a
  `vega_kinds` mapping per field.
  - `bs_vega_at_model_iv` (kind "sigma") is opt-in.
  - `GreekVector.vega` stays ∂V/∂√v0, and there is no new `VEGA_KINDS` entry.
- **Forde-Jacquier.** `long_maturity_atm_vol` (codes `FJ_CODES`) computes
  $$\sigma_\infty^2=\frac{4\kappa\theta}{a+\sqrt{a^2+\xi^2(1-\rho^2)}},\quad a=2\kappa-\rho\xi,$$
  the cancellation-free form of $\frac{4\kappa\theta}{\xi^2(1-\rho^2)}[\sqrt{a^2+\xi^2(1-\rho^2)}-a]$. It requires
  κ − ρξ > 0 (else NaN with `kappa_minus_rho_xi_nonpositive`) and equals √θ only as ξ → 0. This replaces the spec's
  "long-T price → BS(θ*)" (ERRATA MS-02); HE-G7 gives σ∞ = 0.1932398480.
- **Paths.** `simulate_paths` → `HestonPaths` is full-truncation Euler storing ∫v and ∫√v dW_v. It takes an explicit
  μ and a measure label (`PATH_STORE` = terminal / full).
- **`price_mc_vr`.** The estimators in `MC_ESTIMATORS` are:
  - "plain";
  - "cv_terminal" (control $e^{-rT}S_T$);
  - "conditional" (Willard / Romano-Touzi): given the variance path,
    $\ln S_T\sim N(\ln S+(r-q)T-I_v/2+\rho I_W,(1-\rho^2)I_v)$, so the payoff expectation is
    $BS(S_{eff},K,T,r,\sigma_{eff},q)$ with $S_{eff}=Se^{\rho I_W-\rho^2I_v/2}$ and $\sigma_{eff}^2T=(1-\rho^2)I_v$;
  - "conditional_cv" (default), which adds the exact-martingale control $S_{eff}-S$.
  - The Euler bias is not removed. `step_bias=True` reports a Brownian-coupled estimate of it (ERRATA HP-32: test
    CF = MC only where the bias is far below the SE).

###### 2.3.4 `dlab.vol.sabr` (exported: `SABRParams`, `hagan_vol`, `hagan_atm_vol`, `alpha_from_atm`; namespaced: `price`, `sabr_risks` / `SABRRisks`, `density_check` / `DensityCheck`, `backbone_beta` / `BackboneFit`, `fit_smile`, `SABRDensityWarning`, `DELTA_CONVENTIONS`, `RISK_HOLDS`, `NU_MAX` = 5)

Hagan et al. (2002), eq. (2.17a): with $L=\ln(F/K)$, $m=(FK)^{(1-\beta)/2}$ and $z=(\nu/\alpha)mL$,

$$\sigma_B=\frac{\alpha}{m[1+\frac{(1-\beta)^2L^2}{24}+\frac{(1-\beta)^4L^4}{1920}]}\frac{z}{x(z)}\Big[1+\Big(\frac{(1-\beta)^2\alpha^2}{24m^2}+\frac{\rho\beta\nu\alpha}{4m}+\frac{2-3\rho^2}{24}\nu^2\Big)T\Big].$$

- **x(z) without cancellation.** $x=\mathrm{log1p}([(z^2-2\rho z)/(s+1)+z]/(1-\rho))$ with $s=\sqrt{1-2\rho z+z^2}$.
  For z < −1, $x=\ln((1+\rho)/(s-z+\rho))$. For |z| < 1e-6 the series is $z/x=1-\rho z/2+(2-3\rho^2)z^2/12$.
- **Breakdown guard (MS-35).** A negative correction factor gives NaN with `hagan_expansion_breakdown`.
- **α from σ_ATM (MS-09, MS-35).** Solve the cubic $c_3\alpha^3+c_2\alpha^2+c_1\alpha=\sigma_{ATM}F^{1-\beta}$ with
  $c_3=(1-\beta)^2T/(24F^{2-2\beta})$, $c_2=\rho\beta\nu T/(4F^{1-\beta})$, $c_1=1+(2-3\rho^2)\nu^2T/24$. The root is
  the smallest positive real root on the **increasing branch**, below the first local maximum. With c1 < 0 there is no
  local maximum, so the unique positive root is valid (fix R1-SS-04: (0.3, F 1, T 10, β 1, ρ .99, ν 3) → 0.43343671
  instead of NaN). Otherwise the codes are `sigma_atm_above_branch_max` / `no_positive_root`.
- **Prices.** Black-76 at σ_B. The signature is forward-based, `price(F, K, T, r, alpha, beta, rho, nu, right="call",
  greeks=False, *, delta_convention="alpha_fixed")`. Δ and Γ are with respect to F (spot Δ = $e^{(r-q)T}\Delta_F$), and
  ρ at fixed F is −TV.
- **Delta conventions.**
  - $\Delta_{sticky}=\partial B/\partial F$.
  - $\Delta_\alpha=\partial B/\partial F+\text{vega}_B\,\partial\sigma_B/\partial F$ (default).
  - $\Delta_{atm}$ also holds σ_ATM.
  - $\Delta_{bartlett}=\Delta_\alpha+\text{vega}_B\,\partial\sigma_B/\partial\alpha\cdot\rho\nu/F^\beta$ [X].
  - Gamma is a central difference with $h_F=\min(10^{-4}F,10^{-3}F\sigma_B\sqrt T)$ (fix R1-SS-05).
- **Vegas.** `GreekVector.vega` is the Black vega (kind "sigma", `vol_basis="model:sabr:sigma_b"`). The extras are
  `vega_hagan` (per σ_ATM), `vega_alpha` and `vega_proportional` ($\text{vega}_B\sigma_B/\sigma_{ATM}$, an approximation
  that differs from the Hagan vega away from K = F; MS-36).
- **Risks.** `sabr_risks(hold="alpha"|"atm")` gives ∂V/∂ρ and ∂V/∂ν.
- **Density check.** `density_check` computes $e^{rT}\partial^2C/\partial K^2$ on a grid merged with the quote strikes.
- **Backbone.** `backbone_beta` is a P-labelled OLS of the ATM backbone.
- **Scope limits.** F ≤ 0 or K ≤ 0 raises (shifted SABR is deferred). SABR is not registered in `dlab.api._MODELS` /
  `exposure.pricing.MODELS` (deviation 21).

###### 2.3.5 `dlab.models.paths` control variates (`hedge_cv_price`, `se_ladder` / `SELadder`, `CV_ESTIMATORS`, `CV_BETAS`)

Paths are exact GBM log steps under Q, with Δ and Γ from `greeks.bsm` at the hedge vol. Per path, in time-0 currency
with b = r − q:

$$cv_1=\sum_i\Delta_i[S_{i+1}-S_ie^{b\,dt}]e^{r(T-t_{i+1})},\qquad cv_2=\sum_i\Gamma_i\big[(S_{i+1}-S_i)^2-S_i^2(e^{(2b+\sigma^2)dt}-2e^{b\,dt}+1)\big]e^{r(T-t_{i+1})},$$

and $Y=e^{-rT}(\text{payoff}-\beta_1cv_1-\beta_2cv_2)$. Both controls have exact zero conditional means (ERRATA MS-05
and its Γ clarification).

- **Estimators.** plain, antithetic, delta_cv, delta_gamma_cv (default) and combined.
- **β.** "fixed" uses (1, ½), which is unbiased; "regression" is in-sample OLS with an O(1/M) bias, flagged.
- **`se_ladder`** reports SE and $VRF=(SE_{plain}/SE_x)^2$ at equal M on independent streams. Tests assert only the
  robust ordering plain > antithetic > Δ-CV > Δ+Γ-CV. Antithetic + Δ-CV is *worse* at fixed M, because the hedge
  residual is even in Z (MS-38).
- **Degenerate guard (CV5).** $\sigma\sqrt T\ge\Phi^{-1}(1-1/n)$ gives NaN with `degenerate_sample`.
- Labels are `"Q"`, model_id `paths:hedge_cv:<estimator>`.

###### 2.3.6 `dlab.attribution.recalibration` (`recalibration_decomposition`, `RecalibrationResult`, `MarketState`, `RecalPositions`; `RECAL_ORDERS`, `RECAL_GREEKS`)

The decomposition uses the four corner revaluations G(m_a, p_b):
- market-first: market = G(m1, p0) − G(m0, p0), calibration = G(m1, p1) − G(m1, p0);
- calibration-first: the reverse order;
- Shapley: the average of the two orders;
- the order gap, $-[G(m_1,p_1)-G(m_1,p_0)-G(m_0,p_1)+G(m_0,p_0)]\approx-\partial^2G/\partial S\partial v_0\,dS\,dv_0$.

A Taylor check $\sum_p\partial G/\partial p\cdot\Delta p$ over (κ, θ, ξ, ρ, v0) uses the `price_grid` extras. Everything
runs through `attribution.revaluation.stepwise_core` / `shapley_core`, so there is no second engine. A genuine IV move
appears as "calibration" (documented). A per-slice `HestonFit` is refused (RC-G2: residual atol 2e-6·Σ|∂G/∂p·Δp|).

###### 2.3.7 `structures.marks.CalibratedSurfaceAdapter`

This is now a working `VolMarks` over one expiry of a `VolSurface` or of any fit with `model_smile`. It is strike-only
and sticky-strike, with the forward frozen at construction. Model cells whose IV code is not "ok" are NaN
(`iv_info(K)`). A time-extrapolated τ is labelled `"Q-model:flat_wing"` (fix R4-4). `BSMarksPricer` does not forward
`strike_range` (owner question 33).

###### 2.3.8 `dlab.rates.box_spreads` (13 names)

The exported names are `BoxQuote`, `BoxConfig`, `BoxRatePoint`, `BoxCurves`, `DeviationReport`, `box_payoff`,
`box_rate`, `box_package_from_legs`, `box_quotes_from_records`, `boxes_from_snapshot`, `box_rate_points`, `box_curves`
and `theo_deviation`. A box with K1 < K2 has the payoff $D=K_2-K_1$ for every $S\ge0$.

- **Rate.** $r=-\ln(B/D)/\tau$, continuous ACT/365F. Lend from the package ask and borrow from the bid. The leg form is
  $ask=C_{1a}-C_{2b}-P_{1b}+P_{2a}$.
- **τ (HP-10, BX2).** $\tau=\mathrm{year\_fraction}(\text{premium\_settlement},\text{payoff\_settlement})$ between two
  caller-supplied UTC instants. One day on a 30-day 5% box is about 17 bp: T+1 premium is −16.667 bp, and a two-day
  error is −33.333 bp.
- **QC flags (BX4, HP-29).** invalid_price, missing_leg, crossed, nonpositive_rate (B ≥ D is flagged, not rejected,
  unless `positive_rate_regime=True`), below_r_min, wide and stale. Every flag is counted.
- **Tier waterfall.** firm → last_sale → box_index → dealer_run; the first valid tier wins and tiers are never mixed.
  Strike pairs are aggregated by median, and since fix R4-1, by their **own-τ** rates.
- **Defaults (`BoxConfig`).** Half-life 1800 s, stale after 86400 s, wide threshold 0.005, r_min −0.05.
- **Curves and deviations.** Curves come only from `core.curves.DiscountCurve.from_discount_factors` (log-linear DF).
  `theo_deviation` computes spot or forward deviations from another curve.
- **Labels.** Quotes and points are `"traded"`; interpolated curve values are `"Q-model-free"`.
- **Scope.** American legs raise unless `allow_american`. ACT/360 and BEY are display only. Literature box − Treasury
  magnitudes are never test targets (HP-15).

###### 2.3.9 `dlab.varswaps.convexity` (`cir_laplace`, `integrated_variance_moments` / `IVMoments`, `vol_swap_strike` / `VolSwapStrike`, `brockhaus_long` / `BrockhausLong`, `discrete_monitoring_ratio`, `capped_variance_expectation` / `CappedVariance`)

**Laplace transform.** The CIR Laplace transform of $\int_0^Tv\,dt$ is computed in a cancellation-free form, with no
$e^{+\gamma T}$ and no division by ξ²:
$\gamma=\sqrt{\kappa^2+2\xi^2s}$, $e=e^{-\gamma T}$, $g=2\xi^2s/(\gamma+\kappa)^2$,
$B=2s(1-e)/((\gamma+\kappa)(1+ge))$, and ln A is built from log1p(g)/g terms, so that L(0) = 1 exactly and
$L(s)=\exp(\ln A-Bv_0)$.

**Moments.** $E\int v=\theta T+(v_0-\theta)(1-e^{-\kappa T})/\kappa$, and $Var\int v=(2\xi^2/\kappa^3)[v_0G_v(x)+\theta G_\theta(x)]$
with Taylor-series forms for x = κT ≤ 0.5.

**Strikes.**
- $K_{vol}=E^Q[\sqrt X]$ for $X=\frac1T\int v$, computed exactly from the transform:
  $E\sqrt X=\frac1{\sqrt\pi}\int_0^\infty-\mathrm{expm1}(\ln L(u^2/T))\,u^{-2}du$, split at u = 1 and integrated by
  scipy quad in real arithmetic.
- $K_{var}=\sqrt{E X}$, both in vol points, with convexity $K_{var}-K_{vol}\ge0$ by Jensen.
- Brockhaus-Long [H] is $K_{vol}\approx K_{var}-Var(\sigma_R^2)/(8K_{var}^3)$. It is flagged unreliable when
  sd/mean ≥ 0.5, and it is not a one-sided bound (VS-08 clarification).
- The discrete-monitoring χ floor is $E\sqrt{\sum r_i^2/T}/\sigma=\sqrt{2/N}\,\Gamma(\frac{N+1}2)/\Gamma(\frac N2)\approx1-1/(4N)$
  (VS-24). It is separate from `vol_swap_strike`, which assumes continuous QV.
- The capped expectation $E\min(X,c)$ uses Bromwich inversion,
  $E[(c-X)^+]=\frac1\pi\int_0^\infty\mathrm{Re}[L(z/T)e^{zc}/z^2]du$.

Labels are `"Q-model:heston"` with `model_dependent=True`; `BASIS` = "continuous_qv_act365f".

##### 2.4 Validation and goldens

Oracle: `_p7_oracle` (7 domains). Selected goldens from contract Appendix A:
- **Surface:**
  - SF-G1: forward-space IV mapping to 1.45e-14.
  - SF-G4: w(0.5) = 0.02375, σ = 0.2179449472.
  - SF-G5: SVI Durrleman min g = −0.032864 at k 0.8793.
  - SF-G8: ρ = 0 symmetry IVs .094967665221 / .108150222482 / .133368832302.
- **Harness:** CH-G1 Merton noise-free round trip ≤ 1.4e-9.
- **Heston:**
  - HE-G2: homogeneity to 1.26e-13.
  - HE-G9: Var∫v = 6.0921020e-4.
  - HE-G10: VRFs of 3.8–92 for the MC estimators.
- **Fits:**
  - FT-G1 / FT-G2: noise-free joint recoveries 2.8e-13 / 1.4e-13.
  - FT-G3: noisy joint recovery 0.018 / 2.6% / 4.2% at noise 0.005.
  - FT-G6: Merton σ0 = 0.14460928633412456.
- **Bug #15 (FT-G4 / FT-G5, ERRATA MS-34).** A single-expiry ITM price-space design against a multi-expiry OTM IV-space
  design gives rms 0.0162 vs 0.0056 (ratio 2.9), and sandwich SEs .0062 / .0028 and .0637 / .0180. The catalog test
  `catalog/test_bug_catalog.py::test_bug_15_calibration_in_iv_space` is now live: it asserts SE ratio ≥ 2 at rtol 1e-2.
  The conclusion is that bug #15 is a *quote-design* effect, not a residual-space effect, because vega-weighted IV
  least squares is just 1/vega-weighted price least squares.
- **SABR:**
  - SB-G4: breakdown with correction factor −0.078125.
  - SB-G6: σ_B = 0.200104166667, call 7.73416206577.
  - SB-G7–SB-G10: gamma 0.0202515967444 (60-digit Decimal).
  - SB-G11: negative-density crossing K* = 0.0083494725.
- **Box:** BX-G7 theo basis +6.3801 bp; BX-G10 payoff identity 7.1e-15.
- **Convexity:** VC-G1 exact K_vol at ξ .1 / .4 / .8 / 1.2. VC-G2: Brockhaus-Long ≤ exact + 1e-7 vol points.

##### 2.5 ERRATA added in Phase 7

**New entries:**

| Id | Content |
|---|---|
| HP-30 | Single-slice Heston fits are unidentified, so recovery tolerances hold for joint fits only. |
| HP-31 | The ATM-window parity regression barely improves F and degrades DF. |
| HP-32 | CF = MC tests only where the Euler bias is far below the SE. |
| HP-33 | Rounding-negative Heston prices give NaN IVs, so model-side NaN is a counted penalty. |
| MS-33 | Classical SEs are wrong under vega weights; use sandwich SEs. |
| MS-34 | Bug #15 is a quote-design effect. |
| MS-35 | The ATM cubic root is valid only on the increasing branch, plus the breakdown guard. |
| MS-36 | The Hagan vega differs from the proportional vega away from K = F. |
| MS-37 | Merton implied vols are concave in the wings. |
| MS-38 | Antithetic + Δ-CV is worse at fixed M. |
| VS-24 | The zero-vol-of-vol limit holds for continuous QV only; the χ floor σ/(4N) applies otherwise. |

**Clarifications** to MS-02, MS-09, MS-05, VS-08 / VS.C11, the MS Heston bounds, HP-04, HP-10 and the HP stale
claims. The review round added an MS-35 branch-rule clarification.

**Counts:** HP 14 → 18, MS 19 → 25, VS 12 → 13. Additional entries 158 → 169; numbered entries 298 → 309.

##### 2.6 Review findings

The review produced **26 findings: 3 major and 23 minor.**

- **R1-SS-01 (non-positive total variance).** A natural-cubic slice (S 100, τ 0.02, vols 0.9 on K 80–95 and 0.06 on
  K 100–120) undershot. Under `-W error` it raised from an unguarded `sqrt`. Without the flag the slice was "ok" with
  337 of 2001 grid points at w < 0 (min −0.00152), and `iv` returned NaN labelled `"Q-model-free"`. It now gives a
  `butterfly_durrleman` finding, `n_nonpositive_w`, and the code `nonpositive_total_variance`.
- **R2-CAL-1 (penalty-inflated SEs).** On a toy IV = a + b·k design with one NaN quote, `se_classical` was
  (0.1081, 0.8905) against the OLS values (5.244e-4, 4.318e-3), 206× too large, and the fit also reported a spurious
  `weakly_identified`. After the fix the SE / OLS ratio is [1.0, 1.0] and `rmse_iv` is 1.4457e-3.
- **R4-1 (box tiers ignored each quote's own τ).** `rate_bid` was 0.0731831. It is now 0.0762324, the median of the
  own-τ rates 0.0609859 and 0.0914789. The oracle had the same flaw and was fixed independently.
- **Minors.**
  - R1-SS-03 / 04 / 05 are fixed. R1-SS-02 (the forward-free α box in `sabr_model`) is mitigated by a warning and
    left open as O-2. R1-SS-06 (`calibration.sabr.fit_smile(scope=…)` raises TypeError) is open as O-1.
  - R2-CAL-2 to R2-CAL-5.
  - R3-HMC-01 to R3-HMC-03.
  - R4-2 to R4-5 (R4-3, the all-crossed tier, keeps its default as O-3).
  - R5-01 to R5-07 (R5-07, the slow marker, is O-6).

##### 2.7 Figures and notebooks

- **`notebooks/q_calibration.py`** writes six figures to `docs/figures/calibration/` from synthetic data:
  `cal_f1_sabr_fit_density`, `cal_f2_sabr_deltas`, `cal_f3_merton_fit`, `cal_f4_heston_identifiability`,
  `cal_f5_bug15_se` and `cal_f6_box_curve`. `dlab.viz.calibration` provides 18 lazy names, one
  `*Data` / `*_data` / `plot_*` triple per figure.
- **VS Figure 5** (`vs_f5_jensen_gap.png`, the Heston Jensen gap K_var − K_vol against ξ with the Taylor-unreliable
  band from the interpolated sd/mean = 0.5 threshold at ξ 0.3241) is written by `notebooks/variance_swaps.py` through
  `dlab.viz.varswaps` (`VsJensenGapData`, `vs_jensen_gap_data`, `plot_vs_jensen_gap`).
- All 40 pre-Phase-7 figures are byte-identical.

##### 2.8 Limitations, deferrals and open decisions

**Limitations.**
- The surface check grid has 401 points, so a narrower violation can be missed. Carry is proportional only, and
  flat wings are [H].
- SEs are local Jacobian approximations, and the loss is linear only.
- Heston fits re-run quadrature at every evaluation (the 6-start FT-G1 fit takes about 6 s). The Euler bias stays.
- SABR is subject to Hagan validity limits and its Greeks are finite differences.
- The recalibration split is order-dependent.
- Box rates have no exchange calendar and no T-bill BEY.
- Brockhaus-Long is unreliable for sd/mean ≥ 0.5, and the capped-swap mid-life mark is still NaN.

**Deferred.**
- Data-gated: real SPX / SPY surfaces, box feeds, CMT / OIS / SOFR loaders, the Hagan market figures and the CodeArmo
  Merton replication.
- Model extensions: QE, Bates, shifted / arbitrage-free SABR, SVI / SSVI, Dupire, rough Heston, a COS / `cf()` API,
  Broadie-Kaya, robust losses, analytic CF gradients.
- **Moved to P8:** Heston-93 Table 1, Bachelier, the MASTER charts, HP.C15 VaR, Markowitz, statarb, Tracks A / D.
- **Owner-gated (default P8):** sticky-delta wiring, smile-aware surfaces, multi-expiry ladders, mixed seam labels,
  three-bucket recalibration, capped-swap MTM, the `implied_vol` R1 conversion, the MS-31 fix in `monte_carlo.price`,
  T-bill BEY, `strike_range` forwarding, SABR registration, and a `FellerWarning` from `heston.price`.

**Open owner decisions.** Contract §15 lists 35 items. The **SABR items** are:
- #11: vega = Black vega;
- #12: α-fixed delta, with `hold="atm"` and Bartlett [X];
- #13: shifted SABR deferred;
- #14: forward signature, not registered.

The build and review added:
- O-1: `calibration.sabr.fit_smile` has no `scope` keyword, so `scope="joint"` raises TypeError rather than
  ValueError. It is kept, because contract §13.4 forbids adding keywords to a public function.
- O-2: the free-mode α box [1e-3·min σ_ATM, 10·max σ_ATM] is exact only for β = 1; out-of-box values are warned about.
- O-3: an all-crossed tier blocks the waterfall.
- O-4: an n = p fit gets only a warning.
- O-5: a generic bounds override is not domain-checked.
- O-6: slow marker.
- O-7: builder tolerances.
- O-8: additive API.
- O-9: stale "(P7)" docstring text.

Phase 6 O-1 / O-2 are carried.

**Suite:** 18618 passed / 6 skipped / 0 failed on numpy 2.x (24.7 min); 18237 / 45 / 0 on the 1.26 floor (21.5 min).

---

#### 3. Phase 8 — Reference replications & research labs (v0.9.0, 2026-11-30)

##### 3.1 Purpose and motivation

Phase 8, the last plan phase, follows the principle **replication before innovation**. It reproduces classic papers
exactly, and only then adds tagged project extensions on top:
- Bachelier (1900);
- Markowitz (1952);
- Heston (1993), Table 1 and Figures 1–4;
- Avellaneda-Lee-style statistical arbitrage.

It also builds the remaining research labs of the GREEKS spec:
- Track A, the identification of Greek loadings in delta-hedged P&L;
- the Greeks labs (regimes, the G1 atlas, the G2 Helvia trio, shadow surfaces);
- Track D, the 21-node distribution relationship graph with A10 verification and the D5 lattice convergence figure;
- Track V figures V1–V4 and the dashboards;
- the HP.C15 **P-scenario VaR**: P paths revalued under Q, the second sanctioned P / Q mix.

It closes the MASTER EC7 debt by moving statarb's private OLS onto `dlab.econometrics`.

##### 3.2 Build history

Six readers wrote the contract. The critics raised **no blocker and 14 majors**, all applied. The key changes:
- Heston rows are refused in VaR;
- `shocks_from_heston` requires `S0` and `horizon_sessions`;
- the GARCH / RFSV point-in-time gaps were closed (VR3, VR3b);
- `half_life` keeps +inf for b_AR ≥ 1;
- a SkewBeta unwrap-and-relabel rule;
- field → label maps on the identification panel;
- the β-tracking demo, the dashboards and the living docs are built;
- the P7 "owner-gated, default P8" items became the **G0-blocking owner questions q22 / q24**.

**Wave 0 and the oracle.**
- The ERRATA id map is the identity (309 entries).
- 11 ERRATA entries were added (BA-26 … BA-28, MK-25, HP-34, MS-39, MS-40, GV-31 … GV-34). Every number was
  re-measured on both stacks, and where three values differed from the drafting digits, the ERRATA governs.
- q22 / q24 took their documented defaults under the owner's standing instruction.
- `_p8_oracle` has eight domains: bachelier, statarb, meanvar, heston93, greeks, ident, dgraph, risk.
- The porters' recorded contract slips (for example SA-G19 needs x0 = 100, the H93-G3 κ2 bound is 1e-12, ID-G8 FWER is
  0.02960, DG-G5 is 0.47247039) were taken from the oracle.

**Builders.** B1 Bachelier core and the api route; B2 the Bachelier lab; B3 meanvar; B4 Heston-93 and the MASTER
charts; B5 statarb and EC7; B6 identification; B7 the Greeks labs; B8 the graph, D5, V1–V4 and the dashboards; B9 VaR
and the VRP template.

**G10.** `test_p8_labels.py` covers 86 dataclasses. `test_p8_contract.py` checks R1 / D-inf on 25 kernels, 15 frozen
signatures pinned by AST to 15e29e9, the Appendix A goldens of all eight domains, point-in-time, VR5, and MK-25 by
AST and spy. `test_p8_test_hygiene.py` scans 158 files. The G10 suites were 21961 / 7 (np2) and 21459 / 70 (1.26).

##### 3.3 Components

###### 3.3.1 Bachelier (1900): `dlab.models.bachelier`, `dlab.vol.implied_normal_vol`, `dlab.bachelier`

**Pricer (BA1–BA9).** Two spaces:
- `price_forward(F, K, T, sigma_n, right="call", greeks=False, *, higher_order=False)` is undiscounted forward space,
  for research. F and K may be any finite real. model_id is `"bachelier:forward"`.
- `price(S, K, T, r, sigma_n, q=0.0, right="call", greeks=False, *, higher_order=False, allow_nonpositive_strike=False)`
  is discounted spot space: $F=Se^{(r-q)T}$, $V=e^{-rT}c(F)$, model_id `"bachelier"`.

Both are labelled `"Q-model:bachelier"`. With $w=\pm1$, $\sigma_T=\sigma_N\sqrt T$ and $d=(F-K)/\sigma_T$:

$$c=w(F-K)\Phi(wd)+\sigma_T\varphi(d)=\max(x,0)+\sigma_T\varphi(a)h(a),\quad h(a)=1-aR(a),$$

with R the Mills ratio, $x=w(F-K)$ and $a=|x|/\sigma_T$.
- **Tail evaluation.** The OTM time value is evaluated directly and the ITM side by parity (BA-12). h uses `erfcx`
  for a < 3 and Laplace's continued fraction (60 terms, backwards) for a ≥ 3. Prices stay within 1e-12 relative of
  quadrature down to d = −37, and the code `price_underflow` appears exactly where φ(d) < 1e-300.
- **Forward Greeks.** Δ = Φ(d), Γ = φ(d)/σ_T, vega = √T φ(d) (`vega_kind="normal_sigma"`, per 1.00 price unit), and
  θ = −σ_Nφ(d)/(2√T) at fixed F, with ρ = ε = 0 and a `dual_delta`.
- **Spot Greeks.** Δ = e^{−qT}Δ_F, Γ = e^{(r−2q)T}φ/σ_T, and $\rho_b=-\tau V$.
- **Strike curvature (BA-27).** The identity strike curvature = Γ holds only in forward space. In spot space the ratio
  is $e^{2(r-q)T}$.
- **Degenerate branch (BA-28).** At F = K with σ_T = 0, Γ is NaN plus a warning, and vega = √Tφ(0).
- **api route.** `dlab.price(..., model="bachelier", sigma_n=...)` is now available (`_REQUIRED_PARAMS["bachelier"] =
  ("sigma_n",)`). It refuses `Market.sigma`, American style and stray keywords (fix R1-BA-04).

**`implied_normal_vol(price, F, K, T, right="call", *, discount_factor=1.0, return_info=False, tol=1e-12, max_iter=100)`**
follows R1 / D-inf from day one.
- **Reduction.** $v=\text{price}/DF-\max(x,0)=s\varphi(a)h(a)$.
- **ATM.** The closed form $\sigma_N=v\sqrt{2\pi/T}$ is used only when |F − K| is within the band **and**
  $|x|\le10^{-14}v\sqrt{2\pi}$ (fix R1-BA-01: before the fix it returned vols 6–12% wrong, coded "ok").
- **Otherwise,** safeguarded Newton on $G(s)=\ln f(s)-\ln v$, which is concave. The analytic bracket
  $[v\sqrt{2\pi},(v+|x|/2)\sqrt{2\pi}]$ always contains the root. The initial guess is a fixed-point inversion of the
  deep-OTM asymptote, with a Brent fallback.
- **Codes** (`NORMAL_REASON_CODES`): ok, low_vega (|d| ≳ 6.4 ITM), at_lower_bound (ITM time value ≤ 4·eps·|p/DF|, fix
  R1-BA-03), below_lower_bound, expired, nan_input, no_convergence.
- `vol.implied_vol` is deliberately **not** converted to R1 (q24). The asymmetry is documented.

**Lab (`dlab.bachelier`, submodules `primes`, `first_passage`, `strategies`, `estimation`, `carry`, `bridge`,
`replication`).**
- **`atm_quantities`.** $a=\sigma_T\varphi(0)$, $P(X>a)=0.3449679$, and the median spread $\alpha=z_{.75}\sigma_T$
  (α/a = 1.6906951).
- **`prime` / `prime_value` / `prime_series`.** The fair premium is $h=E[(X-m)^+]=\sigma_T\varphi(u)-m(1-\Phi(u))$, and
  m(h) is inverted by Brent on a guaranteed bracket (BA-11). The correct series is
  $h=a-m/2+m^2/(4\pi a)-\dots$ (BA-01).
- **`call_of_more`.**
- **First passage.** `touch_prob` = $2\Phi(-|c|/\sigma_T)$ by reflection; `fp_density` = $z\varphi(z)/\tau$; `fp_mode`
  = $c^2/(3\sigma_N^2)$; `fp_median` = $2.1981c^2/\sigma_N^2$; `fp_mean` = ∞ (the Lévy law has no finite mean);
  `truncated_mean`; `absorbed_density`; `no_touch_mass`.
- **`take_profit`.** $E^+=2c\Phi(-2u)-\sigma_T\varphi(0)\mathrm{expm1}(-2u^2)$, with E⁺(a) = 0.6975601a. The spec's
  "P(profit | no touch)" is in fact a joint probability (BA-15).
- **Estimation.** `sigma_n_hat`, `k_hat` (demeaned, BA-14), `normality_ratio`, `sigma_n_from_k` / `k_from_sigma_n`
  ($\sigma_N=k\sqrt{2\pi}$).
- **Carry.** `carry_per_day`, `true_price`, `directional_probability` = Φ(μ/σ_T) and `buyer_advantage` exact =
  $E^+/(2E^+-\mu)$ versus the paper's first-order form "as printed" (BA-09).
- **Bridge.** `normal_from_lognormal` / `lognormal_from_normal`, exact ATM:
  $\sigma_N=F\sqrt{2\pi/T}(2\Phi(\sigma_{ln}\sqrt T/2)-1)$, or first-order $\sigma_N=F\sigma_{ln}$.
- **`reproduce_1900()`.** Every value is tagged "calculated" against the 6-dp **BA-26** baseline, which replaces
  BA-08's 4-dp list (that list does not reproduce). At 30 days: h = 50 gives m = −37.325083, P_ex 0.706685 and P_profit
  0.426756. Paper constants are named: `TRADING_DAYS_1900` = 307, `B_1900` = 0.264, `COUPON_1900` = 300, `K_1900` = 5.
- **`hedging_illustration`** [X, "P"] hedges with exact futures tailing $e^{-r(T-t_{k+1})}\Phi(d_k)$ (fix R1-BA-02).

###### 3.3.2 Markowitz (1952): `dlab.meanvar`

Submodules are `types`, `estimators`, `portfolio`, `solvers`, `frontier`, `analytic`, `geometry`. Exports:
`MeanVarInputs`, `PortfolioStats`, `FrontierPoint`, `FrontierResult`, `AnalyticFrontier`, `TwoAssetResult`,
`GeometryResult`, `STATUSES`, `annualize`, `portfolio_stats`, `segment_variance`, `solve_target`, `kkt_residuals`,
`exact_frontier`, `gmv`, `efficient_frontier`, `unconstrained_frontier`, `two_asset`, `three_asset`.

**Problem.** $\min x'\Sigma x$ subject to $1'x=1$, $\mu'x=E$, $x\ge0$ (long-only only).

**Inputs (MV1, MV2).**
- Simple decimal returns per input period. `kind="log"` returns are converted with expm1.
- A percent guard: max |r| > 1 raises.
- No implicit annualization: `annualize(mu, sigma, k, *, method)` has no default method, and the compound form
  $\mu_k=\mathrm{expm1}(k\,\mathrm{log1p}\,\mu)$ is cancellation-free (fix R2-5, MK-10).
- A supplied Σ uses `psd_policy="raise"`. `data.ReturnSeries` is refused.

**Solver (MV3).**
- (a) Normalization: $\tilde\Sigma=\Sigma/(\mathrm{tr}\Sigma/N)$, $\tilde\mu=(\mu-\bar\mu)/\mathrm{ptp}\,\mu$.
- (b) SLSQP with analytic Jacobians, ftol 1e-12.
- (c) An active-set polish: solve the KKT system on the support,
  $[\tilde\Sigma_{SS}\;-1\;-\tilde\mu_S;1'\;0\;0;\tilde\mu_S'\;0\;0][x_S;\nu;\gamma]=[0;1;\tilde E]$, then drop
  negative weights and add violated slacks. Since fix R2-1, a singular support is first reduced Carathéodory-style
  along null directions.
- (d) KKT gate: relative stationarity $\max|(\Sigma x-\nu1-\gamma\mu)_S|/V$ and dual infeasibility, both net of the
  rounding bound $8(N+2)\,\mathrm{eps}\max(|\Sigma||x|)$. A point above `kkt_tol` = 1e-4 after the retries is "failed"
  with NaN weights. **A success that fails KKT is never returned.**
- (e) Exact enumeration of all 2^N − 1 supports for N ≤ 12 (`method="active_set"`, `exact_frontier`).
- (f) An optional `method="cvxpy"` via `require_extra("opt")`. It is untested, because the extra is not installed on
  either venv.

**Endpoint (MK-25).** E = max μ is the GMV restricted to argmax μ and is never a target-equality solve, because LICQ
fails there. The evidence: on μ = (.10, .10, .05), scipy 1.18.1 SLSQP returns a false success (0.4149, 0.5851, 0), V
+2.62%, while the exact answer is (.5, .5, 0), V 0.021.

**Frontier (MV4).** A warm-started sweep with **exact corner localization** on the affine pieces $x_S(\tilde E)=a+b\tilde E$
(critical-line steps). `STATUSES` = converged, polished, retried, failed, endpoint.

**Analytic oracles** (labelled "standard extension, not in the 1952 paper"; Cholesky only):
- $A=1'\Sigma^{-1}1$, $B=1'\Sigma^{-1}\mu$, $C=\mu'\Sigma^{-1}\mu$, $D=AC-B^2$, and $V(E)=(AE^2-2BE+C)/D$;
- the two-asset $w^*=(\sigma_2^2-\rho\sigma_1\sigma_2)/(\sigma_1^2+\sigma_2^2-2\rho\sigma_1\sigma_2)$;
- the three-asset geometry (iso-mean lines and iso-variance ellipses).

Effective holdings are 1/Σx² (MK-11). Labels are `"P"` or `"P-forecast:<m>"`; a Q label raises.

###### 3.3.3 Heston (1993): appends to `dlab.models.heston`

- **Constants.** `HESTON93_TABLE1` = `HestonParams(kappa=2.0, theta=0.01, xi=0.1, rho=0.0, v0=0.01)` and
  `HESTON93_MARKET` = {S 100 (assumed, not printed), K 100, T 0.5, r 0, q 0}. There is no public `cf()`.
- **`log_return_cumulants(T, *, params, r=0.0, q=0.0, n=4, radius=0.5, n_fft=256)` → `LogReturnCumulants`.** The CGF
  $K(s)=\ln\varphi_x(-is)$. By Cauchy's formula on |s| = radius,
  $\kappa_n=n!\,\mathrm{FFT}_M[K(re^{2\pi ij/M})]_n/r^n$.
  - The accuracy check is radius doubling. A non-analytic K (moment explosion) gives NaN with `mgf_not_analytic`.
  - The ξ = 0 branch is exact Gaussian.
  - κ₂ = E∫v + Var(∫v)/4 − ρCov(∫v, ∫√v dW) (HP-05).
- **`log_return_density(x, T, *, params, r=0.0, q=0.0, quad_tol=1e-12, max_nodes=4096)` → `LogReturnDensity`.**
  $p(x)=\frac1\pi\int_0^\infty\mathrm{Re}[e^{-iux}\varphi_x(u)]du$, truncated at a numerically checked U.
  - Equal-width 16-point Gauss-Legendre panels, with a per-x panel-halving error estimate plus a tail bound.
  - Cells are grouped by their starting panel count (fix R3-HV-02), so one far-tail cell no longer turns the whole call
    NaN. Cells above the tolerance once the budget is spent are NaN with code `max_nodes`.
  - At ξ = 0.4, U ≈ 750 and the default budget covers |x| ≤ 1.3.
- **Checks (HP-34).** Mass and moment checks run on a wide grid or by quadrature, never on the plotting grid. On
  [−0.6, 0.6] the mass is 0.999980 and the variance is 0.17% short; on [−2.5, 2.5] both are exact to 1e-13. IV symmetry
  in k at ρ = 0 replaces a density-symmetry assertion (HP-03, HP-25).
- **Figures** (`dlab.viz.heston93`, `notebooks/heston1993.py`):
  - Fig 1: densities for ρ = −0.5 / 0 / +0.5, standardized z ∈ [−4.5, 4.5].
  - Fig 2: $C_{Heston}-C_{BS}(\sigma_m)$ for ρ ±0.5 on S ∈ [70, 140].
  - Fig 3: ξ = 0 / 0.2 / 0.4.
  - Fig 4: ξ = 0.1 / 0.2.
  - The matched annual vol is $\sigma_m=\sqrt{\kappa_2/T}$, with the caption anchors of HP-05 / HP-06.
- **MASTER charts** (`dlab.viz.mc_lab`, `notebooks/master_charts.py`): `mc_se_ladder_data` (from `paths.SELadder`,
  MS-38) and `mc_merton_smile_data` (Merton smiles convex near the money and concave in the wings, MS-37).

###### 3.3.4 statarb: `dlab.statarb.factors`, `dlab.statarb.cointegration`, EC7

**`factors`.**
- **`corr_pca`** gives the correlation PCA through the SVD of $Y/\sqrt{T-1}$, $Y=(R-\mu)/\sigma$, never forming C
  explicitly. Eigenvectors are sign-normalized.
- **Marchenko-Pastur** (`marchenko_pastur_edges`, `marchenko_pastur_pdf`, `marchenko_pastur_atom`): the edges are
  $\lambda_\pm=\sigma^2(1\pm\sqrt q)^2$ with **q = N/T**. The spec's "T/N" is the inverse (MS-40). The density is
  $f(x)=\sqrt{(\lambda_+-x)(x-\lambda_-)}/(2\pi q\sigma^2x)$, with an atom 1 − 1/q at 0 for q > 1.
- **`n_factors` → `FactorCount`** (with `n_assets` explicit) counts eigenvalues above λ₊ with σ² = 1 by default, and
  reports the margins. `rescale_bulk=True` is a labelled option that, since fix R2-3, counts the N − T structural
  zeros.
  - The plain edge has finite-sample false positives: 34 / 400 on pure noise at N 100 / T 500.
  - It is blind below the BBP threshold.
- **Also:** `eigenportfolios` (Avellaneda-Lee weights $v_{ij}/\sigma_i$, preset `"al2010_unverified"`),
  `factor_returns`, `align_eigenvectors` (Hungarian alignment) and `factor_residuals` (through
  `econometrics.ols_multi` / `MultiOLS`, newly exported).

**`cointegration`.**
- **`ou_from_ar1` → `OUFit`.** Fits $X_{t+1}=a+bX_t+\zeta$ and maps to OU (MC15):
  - $\bar\kappa=-\ln b$ per bar, κ = κ̄/dt per year, $m=a/(1-b)$;
  - $\sigma_{eq}=\sqrt{Var\zeta/(1-b^2)}$, $s=(X_n-m)/\sigma_{eq}$;
  - half-life $\ln2/\bar\kappa$;
  - b ∉ (0, 1) gives NaN with code `b_not_in_unit_interval`.
- **`kendall_adjust`** [H] (opt-in): $\tilde b=(n\hat b+1)/(n-3)$. It exists because short-window κ̂ is biased up
  (MS-39): over 60-bar windows, mean b̂ − b ≈ −0.07, and the median κ̂ is 25.1 at a true κ of 8.4.
- **`rolling_s_score` → `RollingSScore`.** Over trailing (t − W, t] fixed-shape windows, it regresses on the factors,
  cumulates the residuals, fits OU and takes $s=-m/\sigma_{eq}$ (AL's identity, since X_last = 0).
- **`band_signals` → `BandSignals`.** An AL state machine with the unverified presets `AL_BANDS` (1.25 / 1.25 / 0.75 /
  0.50) and `AL_KAPPA_MIN` (κ > A/30, used only when `kappa_min` is given). It produces positions only; weights formed
  at t act at t + 1.
- **`cointegration_gate` → `GateResult`.** A static full-sample Engle-Granger screen (`point_in_time=False`).
- **`rolling_eigenportfolio_returns`.**

**EC7, a released behaviour change.**
- `ols_hedge_ratio` now centres y and x and calls `econometrics.ols(..., add_constant=True)`, and `rolling_ols`
  delegates to `econometrics.rolling_ols`.
- Values are not bit-identical but closer to exact (alpha relative error 2.5e-11 → 9e-14 at price level 2000). The
  contract's "≤ 1e-12 drift" claim was withdrawn.
- NaN, inf and a constant x now raise. `rolling_ols` gains `se_beta` and `n_obs`.
- `half_life` returns NaN for b_AR ≤ 0 (legacy returned 0.0 at b = 0 with a warning) and keeps +inf for b_AR ≥ 1.

**Kalman vs OLS demo.** `sa_hedge_tracking_data` is the MASTER Phase 4 β-tracking demo on a synthetic drifting-β pair.

###### 3.3.5 Track A identification: `dlab.attribution.panel`, `identification`, `synthetic`

**Panel.** `AttributionPanel` / `build_pairs` → `PairSet`.
- Pairs are the same contract at exactly t0 + h, with horizons "5min", "1h", "1d" and "overnight". Pairs are never
  forward-filled.
- The t0 Greeks come from `greeks.bsm(order=3)`.
- The panel's $y=\Delta V-\Delta\Delta S-r_0(V_0-\Delta S_0)dt$ (GV-14).
- The clock (ID3) is "trading" by default, using `trading_time` / `trading_tau` coordinates, or "calendar".
- Buckets are moneyness × maturity.

**Regressions (`identify` → `IdentificationReport`).**
- **R1:** $\Delta V=b_\Delta(\Delta\,dS)+b_\Gamma(\tfrac12\Gamma dS^2)+b_\nu(\nu\,d\sigma)+b_\Theta(\Theta\,dt)+e$
  with no intercept. The vega column is dropped explicitly when dσ is identically zero (GV-12, ID4). Optional speed /
  charm / color columns.
- **R2:** per bucket, a through-origin OLS of the **unfinanced** residual
  $\Delta V-\Delta dS-\nu d\sigma-\Theta dt$ on $\tfrac12dS^2$ gives Γ̂_B. Then Corr_B(Γ̂, Γ_BS).
- **R3:** $y/V_0=c_0+c_1(dS/S_0)^2+c_2d\sigma$, with partial R². Since fix R4-IG-02, pairs with V0 ≤ 0 are excluded.
- **R4:** collinearity diagnostics (VIF, condition numbers).
- **R5:** exposure-ratio deciles from trailing estimates.
- **R6:** shadow gamma $\Gamma+2(s/S)\text{vanna}+(s/S)^2\text{volga}$ (GV-05). The test is whether corr_shadow >
  corr_bs, accepted on correlations, never z-bands.

HAC / cluster SEs go through `econometrics`. R2 / R3 / R5 are labelled "approximation of S6; estimator unknown (U4)".

**Multiple testing.** `adjust_pvalues` offers Bonferroni (default), Holm and BH (`MULTIPLE_TESTING`).
`bonferroni_power(delta, m, alpha)` = $\Phi(\delta-z_B)+\Phi(-\delta-z_B)$ with $z_B=\Phi^{-1}(1-\alpha/2m)$.

**GV-35, new in the review round.** The spec's R2 uses the financed y with the BSM Θ. But Θ already contains the
carry, $\Theta=rV-bS\Delta-\tfrac12\sigma^2S^2\Gamma$, so the financing is counted twice and Γ̂ is biased by
≈ $-\tfrac23r(V-\Delta S)/(\sigma^2S^2)$. The measured effect was a median Γ̂/Γ_BS − 1 of +0.117 with 18 / 24 false
rejections at r = 5%. After the fix the median is ≈ 0, the max 0.073, and there are 0 / 24 false rejections.

**Worlds** (`synthetic`): `simulate_bs_world`, `simulate_linear_spot_vol_world` (dσ = s dS/S0 + η),
`simulate_heston_world` (reported, never asserted) and `planted_exposure_panel`.

**Findings** (living doc `greek-pnl-identification.md`):
- BS world: unit loadings once vega is dropped; higher-order columns bring the error to about 1e-5 at 5 min.
- Linear world with s = −0.8: Γ̂ tracks shadow gamma (corr 0.9994 vs 0.8647 for BS gamma).
- Heston ρ < 0: the R1 gamma loading is about 0.94 at 1 d.

###### 3.3.6 Greeks labs: `dlab.greeks.regimes` and shadow surfaces

**`regimes`** [HEUR, GV-04] provides `flip_ratio`, `flip_tau`, `sigma_sigma_from_d`, `regime_map` / `RegimeMap` and
`regime_timeline` / `RegimeTimeline`.
- $\sigma_\sigma=vp\cdot d\sqrt A$ and $R=\tfrac12|\Gamma|S^2\sigma^2dt/(|\nu|\sigma_\sigma\sqrt{dt})$ ("mean_vs_sd"),
  or √2·R for "sd_vs_sd".
- For a single option, $\tau^*A=\sigma/(2\,vp\,d)$ = 9/d sessions at σ 0.18.
- The T slot is dropped (the sessions axis replaces it).
- **G4** reports, and does not assert, the "months volga, weeks vanna" narrative. That narrative is *not* reproduced
  by single-option BSM: volga and vanna peak at about the same tenor (argmax ratio 0.94–1.04). "Charm last" *is*
  reproduced (GV-34).

**Shadow surfaces** (appended to `greeks.surfaces`): `option_shadow_surface`, `book_shadow_surface` and
`SHADOW_FIELDS`. They use one β per underlying. A `SkewBeta` is duck-typed, unwrapped to a float and relabelled
`"Q-model:smile_dynamics:<rule>"`; the rule is shared with `identify` (fix R4-IG-03).

**Rendering** (`dlab.viz.greeks`, `notebooks/greeks_labs.py`): the G1 atlas, G2 Helvia trio (magnitudes only, U6 /
GV-17), G3 flip maps, G4 timelines and the shadow figure.

###### 3.3.7 Track D graph: `dlab.distributions.catalog`, `relationships`, `sampling`

**Catalog and graph.** `NodeSpec`, `NODES` (21) and `node`; `EdgeSpec`, `EDGES` (44) and `EDGE_TYPES`; `RelationshipGraph`
/ `relationship_graph()`. The 44 edges are 17 transforms, 10 special cases, 10 limits and 7 closure self-loops (GV-13).
SciPy loc / scale conventions are used throughout. Edge 39 is $e^{-X/\lambda}$, not $e^{-\lambda X}$ (GV-31): at λ = 2
the printed form gives a KS D of 0.4728.

**A10 verification (`sample_node`, `verify_edge` → `EdgeVerdict`, `verify_graph`; GV-32).**
- KS for the 27 continuous edges (28 statements), at Bonferroni m = 28, α = 1e-3.
- Exact pmf / convolution identities for the 7 discrete edges.
- Exact sup-CDF distances, strictly decreasing along k = 10, 100, 1000, for the 10 limit edges. A sampled KS statistic
  cannot resolve O(1/k) errors below 0.87/√n.
- `sample_node` draws only through numpy `Generator` methods. `seed=None` is not replayable (O-2).

**D5** (CRR → BS) is tested on the envelope $\max_{n\in[N,2N]}|err|$ rather than a doubling-grid slope, because the
off-money error oscillates (GV-33: fitted slope −0.669 vs envelope slope −0.92; ATM even-n n·err → −2.000).

**Rendering.** `dlab.viz.dgraph` (`dg_graph`, `dg_d5`, `dg_d5_otm`, `dg_dashboard`) via
`notebooks/relationship_graph.py`.

**Track V figures.** `dlab.viz.volforecast` (`vf_paths` V1, `vf_term_structure` V2, `vf_nic` V3, `vf_forecast_value`
V4, `vf_dashboard`) via `notebooks/volforecast_figures.py`. V4 contrasts the σ_BS = √(TV/T_cal) bridge with the wrong
fixed-session annualization (GV-15 / GV-23). The V4 label is mixed: `("P-forecast:<id>", "Q")`.

###### 3.3.8 P-scenario VaR: `dlab.exposure.p_scenarios` (HP.C15)

Names: `PShockSample`, `shocks_from_garch`, `shocks_from_rfsv`, `shocks_from_heston`, `var_es`, `VaRResult` (with
`to_record()`), `var_report` and `DRIFT_CONVENTIONS`. The **distribution is P and the revaluation is Q.**

**Shock adapters** (each requires both `horizon_sessions` and `horizon_years`):
- GARCH: $ds=\mathrm{expm1}(\sum_{k<h}r_k)$;
- RFSV: $ds=P_{hs}/P_0-1$;
- Heston: $ds=S_T/S_0-1$, with `S0` required and cross-checked.

**P&L.** `exposure.scenarios.revalue_scenarios` applies spot shocks only: sticky strike, IV, r and q held, and
transaction costs declared 0. `financing` ∈ {"none" (flagged), "premium"}, where premium financing is
$-\text{base}(e^{r h_y}-1)$.

**Estimators.**
- $VaR_\alpha=-X_{(\lceil n\alpha\rceil)}$ (`inverted_cdf`).
- Acerbi-Tasche $ES_\alpha=-(\sum_{i\le\lfloor n\alpha\rfloor}X_{(i)}+(n\alpha-\lfloor n\alpha\rfloor)X_{(\lfloor n\alpha\rfloor+1)})/(n\alpha)$.
- A distribution-free binomial order-statistic CI for VaR.
- An asymptotic MC SE for ES, $\sqrt{[Var(L|L\ge v)+(1-\alpha)(ES-v)^2]/(n\alpha)}$.

**Taylor VaR.** Computed at the engine levels A ($\Delta dS+\tfrac12\Gamma dS^2+\Theta h$) and B (A + charm·dS·h).
There is no delta-only level (contract-text correction, deviation 19). Later levels come from a 5-shock quadratic probe
(fix R3-HV-04).

**Point in time.**
- GARCH samples are point-in-time only with `fit=`, a matching model and parameters, burn 0 and $\sigma^2_0$ =
  `fit.sigma2_next`. A mismatch raises naming `sim`.
- A fit whose origin is after `snapshot.as_of` gives `fit_after_asof` (fix R3-HV-01, major).
- RFSV is never point-in-time (`non_markov_no_history`); Heston is `origin_state_unverified`.
- **Heston-basis book rows are refused** (VR5).

**Figures.** `dlab.viz.risk` / `notebooks/risk_lab.py` produce VaR fans for GARCH, RFSV and Heston (`risk_f1`–`f3`) and
the HP Phase 4 VRP-history template (`risk_f4_vrp_history`, `risk_vrp_records`, which now persist the PIT flags; fix
R3-HV-05).

##### 3.4 Measure labels added in Phase 8

Phase 8 adds no new vocabulary, only new sanctioned mixed tuples:
- the identification loadings, `("Q", "P")`;
- `RegimeMap`, `("Q", "P")` (`RegimeTimeline` is `"Q"`);
- shadow surfaces (greeks measure, β label);
- V4;
- `VaRResult` (distribution P label, *pricing measures);
- the panel / pair field → label maps.

Graph objects are measure-free by named exemption. Bachelier estimators and drifted carry are `"P"`.

##### 3.5 Validation and goldens

**Bachelier.**
- BA-G1: ATM forward price φ(0)σ_T.
- BL-G15: the BA-26 6-dp primes.
- Replication rows at 10 / 20 / 45 days. For example, 10 days with h = 50 gives m = −47.8045, spread 2.1955, P_ex 0.8861
  and P_profit 0.4779.
- BA-G12: normal IV at rtol 1e-8 for OTM |d| ≤ 6 and ITM |d| ≤ 3, and 1e-6 for ITM |d| 3–6.

**Markowitz.**
- Exact enumeration agrees with the Cholesky frontier to 2e-18.
- MV-G3 is exact after the integrator made the oracle use `fractions.Fraction`: 0.10603311665110604 /
  0.031192247903151133.
- SLSQP accuracy record: normalized ftol 1e-12 gives max|Δx| 3.0e-7.

**Heston-93.** H93-G3: κ2 < 1e-12 and κ4 < 1e-7. H93-G5 at ξ 0.4 on [−2.5, 2.5] needs `max_nodes=2**14`.

**G1 golden row** (n = 60): V 3.50282426094, Δ 0.517514121305, Γ 0.0453777984636, vanna 0.0972381395648, volga
−0.208367441925, charm −0.0367560167555, …, ultima −1.15536439127.

**statarb.** The BBP spike map: ℓ = 5, q = .2 → 5.25; below the threshold 1.447214, the eigenvalue sits at the edge
2.094427191.

**Identification.**
- ID-G3 / ID-G5 use seed-distribution bands (2.5e-3 / 8e-3 / 2e-2) and a median ≤ 5% instead of single-seed values
  (GV-12 clarification, O-4).
- ID-G7: $z_B(15,.05)$.

**VaR.** VR-G1 … VR-G7 use an exact conditional-normal mapping and an independent 2e6-path GARCH reference. VR-G3
checks |A − full| and |B − full| ≤ 5e-3.

##### 3.6 ERRATA added in Phase 8

**New entries:**

| Id | Content |
|---|---|
| BA-26 | The 1900 baseline uses the 6-dp recomputed values. |
| BA-27 | Strike curvature = Γ only in forward space. |
| BA-28 | Degenerate-branch Γ and vega. |
| MK-25 | The analytic endpoint at E = max μ. |
| HP-34 | Mass and moment checks belong on a wide grid. |
| MS-39 | Short-window κ̂ is biased up. |
| MS-40 | The MP q = N/T convention, with explicit σ² and margins. |
| GV-31 | Edge 39 is e^{−X/λ}. |
| GV-32 | A10 methods. |
| GV-33 | D5 envelope. |
| GV-34 | G4 normalization and narrative. |
| GV-35 | Review round: R2 counts the hedge financing twice when r ≠ 0. |

**Clarifications** to MK-04 / MK-17, GV-04(c) and GV-12 (G0), and to GV-12, BA-18 and MK-10 (review round).

**Counts:** BA 11 → 14, MK 13 → 14, HP 18 → 19, MS 25 → 27, GV 16 → 21. Additional entries 169 → 181; **321 numbered
entries**.

##### 3.7 Review findings

The review produced **26 findings: 4 major and 22 minor**, with no blocker. All 26 are fixed. R5-DG-02 is fixed as
documentation, and R5-DG-04 was fixed and then reverted for consistency with contract FG2.

- **R2-1 (meanvar on a singular Σ).** With N 5 / T 4 from `from_returns`, `gmv` gave "failed" with NaN weights while
  the active-set method found V = 0. 11 / 40 seeds failed. After the fix the result is "polished", V 9.28e-7, and a
  frontier of 7 polished points plus the endpoint. There were 0 failures across N 5 / 8 / 14 / 30.
- **R3-HV-01 (VaR point-in-time leak).** A GARCH fit to 2025-02-11 conditioned a VaR as of 2022-06-01 with
  `point_in_time=True`. It now gives `False` with reason `fit_after_asof`.
- **R4-IG-01 (GV-35 gamma bias).** +11.7% median bias and 18 / 24 false rejections, now ≈ 0 and 0 / 24.
- **R4-IG-02 (zero option prices in R3).** 1316 zero-priced pairs gave a RuntimeWarning; R3 now reports "ok" with
  counted exclusions.
- **Minors.**
  - R1-BA-01 to 04: the ATM band, futures tailing, the ITM band, and api keywords.
  - R2-2 to 5: >12-tie endpoint KKT, MP bulk σ² on short panels, OLS accuracy, compound cancellation.
  - R3-HV-02 to 06.
  - R4-IG-03 / 04: SkewBeta duck typing; flip line with no Greeks.
  - R5-DG-01, 03, 05, 06: tests that could not fail. R5-DG-07: axis units, with six PNGs regenerated.

##### 3.8 Figures and notebooks

Ten new `# %%` notebooks honour `DLAB_FIGURE_DIR` and have a `*_QUICK=1` smoke mode: `bachelier1900.py`,
`markowitz1952.py`, `heston1993.py`, `master_charts.py`, `statarb_lab.py`, `identification_lab.py`, `greeks_labs.py`,
`relationship_graph.py`, `volforecast_figures.py` and `risk_lab.py`. They write **55 figures**:

| Directory | Count | Content |
|---|---|---|
| `bachelier1900/` | 12 | e.g. `ba_fig1_2_true_price`, `ba_fig11_absorbed_density`, `ba_hedging` |
| `markowitz1952/` | 5 | Figs 1, 2, 3, 6, 7 |
| `heston1993/` | 4 | Figs 1–4 |
| `mc_lab/` | 2 | SE ladder, Merton smile |
| `statarb/` | 5 | scree, MP histogram, s-score, OU recovery, hedge tracking |
| `identification/` | 5 | A1 recovery, A2 deciles, A4 world comparison, power, shadow scatter |
| `greeks/` | 9 | G1–G4 variants, shadow |
| `risk/` | 4 | VaR fans, VRP history |
| `distributions/` | 4 | `dg_*` |
| `volforecast/` | 5 | `vf_*` |

`dlab.viz` exposes 297 lazy names (156 new). The 47 earlier figures are byte-identical. All 19 notebooks exit 0 under
`-W error::RuntimeWarning`.

**Living docs** (GREEKS Phase 4; structured as executive summary → plain English → equations → walkthrough → limits):
`docs/higher-order-greeks.md`, `docs/distributions-lab.md`, `docs/volatility-forecasting.md` and
`docs/greek-pnl-identification.md`.

##### 3.9 Limitations, deferrals and open decisions

**Limitations.**
- **Bachelier.** ATM Γ ∝ 1/σ_T. There is no Jäckel initial guess. The api route requires K > 0. The 1900 figures are
  schematic.
- **meanvar.** Long-only only (MK.C14 deferred), active-set enumeration only for N ≤ 12, and cvxpy is untested.
- **Heston-93.** `max_nodes` 4096 covers |x| ≲ 1.3 at ξ 0.4. Cumulants above order 8 lose digits. The figures are
  qualitative (HP-08).
- **VaR.** Sticky strike with no vol shocks, a single underlying, GARCH conditioning for lag 1 only, RFSV never PIT,
  Heston rows refused.
- **statarb.** The AL presets are unverified, and there is no P&L, costs or borrow.
- **Identification.** R2 / R3 / R5 approximate S6. Under q ≠ 0, R3's y omits $+q\Delta S_0dt$ (O-3).
- **Graph.** Static matplotlib only.
- **Timing.** The quick notebook runs take 10–28 s, against the 5 s non-slow rule (O-1).

**Deferred (post-plan backlog).**
- Data-gated (runbook `phase8_data_gated.md`): the 1894–1898 Rente columns, real Markowitz universes, the AL equity
  cross-section and the AL PDF, VaR backtests (Kupiec / Christoffersen), the S6 tables, clean-paper Heston-93 checks.
- Model extensions: BjS-2002, QE, Bates, Kou, LSM, EGARCH / DCC, a COS / `cf()` pricer, Ledoit-Wolf, rough Heston, and
  others.
- Other: Johansen, a backtest harness, the Markowitz 1956 CLA, multi-asset VaR, a P-variance → IV `vol_map`, Flask /
  plotly.

**Owner-gated, pending (q22).** None of the Phase 7 owner-gated items is built. The list:
- sticky-delta / sticky-moneyness wiring;
- smile-aware Greek surfaces;
- multi-expiry ladders;
- mixed seam labels;
- three-bucket recalibration;
- capped-swap MTM and swap vega;
- the MS-31 fix in `monte_carlo.price`;
- T-bill BEY;
- `strike_range` forwarding;
- SABR registration;
- a `FellerWarning` from `heston.price`;
- the Option K ≤ 0 core change;
- the TR-P7-38 display keys.

**q24:** `vol.implied_vol` is not converted to R1 / D-inf.

**Open owner decisions.** Contract §15 lists 35 items. They include:
- the Bachelier label (`"Q-model:bachelier"` vs `"Q"`);
- `Market.sigma` raising on the Bachelier route;
- EC7 not bit-identical;
- `ols_multi` added;
- the MP plain edge;
- no shrinkage;
- a thin cvxpy backend;
- no public Heston CF;
- GARCH VaR conditioning limited to lag 1;
- no vol shocks;
- `financing` required;
- the trading clock;
- matplotlib rendering;
- q22 / q24;
- the 1900 baseline;
- S = 100 for Heston-93;
- κ filter off;
- the vega column dropped in the BS world;
- Heston-world results reported, never asserted;
- Heston rows refused in VaR;
- T-less regimes.

The build and review added O-1 to O-7:
- O-1: the 5 s quick-run rule;
- O-2: `sample_node(seed=None)` replay;
- O-3: panel y and the short-stock dividend;
- O-4: the ID-G3 / ID-G5 bands;
- O-5: contract-text corrections recorded rather than edited;
- O-6: extra public names;
- O-7: additive builder API.

Carried: Phase 7 O-1 … O-9, Phase 6 O-1 (the **bool policy**: about 37 Phase 2–5 engines still accept bools) and O-2
(timing guards), and Phase 5 R-1 … R-5.

**Suite:** 22077 passed / 7 skipped / 0 failed on numpy 2.x (27.4 min); 21573 / 70 / 0 on the 1.26 floor (26.0 min).
The 7 skips are four data-gated tests, two pandas-missing checks and the cvxpy backend. There are 9 R² UserWarnings
(RV-27). `trace_check` passes with 252 implemented / partial rows. TRACEABILITY carries 42 TR-P6, 40 TR-P7 and 46 TR-P8
row ids.

---

#### 4. Plan status after Phase 8

With v0.9.0 all nine plan phases (P0–P8) are delivered and the tracker marks the plan complete as of 2026-11-30. Two
owner questions keep their defaults:
- **q22:** the Phase 7 owner-gated items are not built.
- **q24:** `implied_vol` is not converted.

The other open cross-phase decisions are:
- **bool policy** (P6 O-1);
- **timing guards** on hybrid-core hardware (P6 O-2);
- the **SABR items** (P7 §15 #11–14, O-1 scope keyword, O-2 α box);
- the notebook quick-run budget (P8 O-1).

Further work starts from the contract §14 backlog, the plan's Deferred list and the Phase 5–8 data-gated runbooks,
under a new owner-approved plan.


---

## Part D. Your task: the visualization phase (brief for the next AI)

### D.1 Objective
Make everything above **visible and explorable**. The owner wants as many graphs, charts, tables, and performance and
risk statistics as the library can support, delivered in two steps:
1. Turn `notebooks/dlab_tour.ipynb` into a **dynamic** notebook. Parameters should be widgets, and results and charts
   should recompute live.
2. Extend that into a full visual-analytics layer covering every phase.

### D.2 Starting point (what exists today)

**`notebooks/dlab_tour.ipynb`.**
- 112 cells in six sections, one per phase group (pricing/Greeks; exposure, attribution and structures; variance and
  Merton-73; P-measure; Q calibration; Phase 8 labs).
- Executed with outputs saved. It runs end to end in about 18 s on kernel "dlab (.venv)".
- Cells print labelled results and assert sanity checks against independent numbers. They reuse variable names across
  sections, so they must run in order.
- The builder script and the section sources exist only in the session scratchpad, so treat the `.ipynb` itself as the
  source of truth.
- Run it from the repo root with `.venv\Scripts\jupyter notebook notebooks/dlab_tour.ipynb`.

**`dlab/viz/`.** One module per domain:
- attribution, structures (defined outcome), varswaps, merton1973, bs1973, distributions, volforecast, roughvol,
  calibration;
- Phase 8: bachelier, meanvar, heston93, mc_lab, statarb, identification, greeks, dgraph, risk.

The pattern is **`*_data(...)` functions that return plain numpy/dataclass data, plus separate `plot_*` /
`*_figure` functions**. matplotlib is imported lazily, and names are exported lazily through `viz._EXPORTS`. **Reuse
the `*_data` functions as the single source of chart data.** Do not recompute anything in the notebook that a data
function already provides.

**`notebooks/*.py`.** Static `# %%` scripts, one per area. They write PNGs to `docs/figures/<area>/`, 17 folders in
all. These are the static baselines. Their committed figures must stay byte-identical, and tests assert this.

### D.3 Requirements

**1. Interactivity.** Use `ipywidgets`, which is not installed yet: add it to the `.venv`, and propose a
`[notebook]` extra in `pyproject.toml`. Provide sliders, dropdowns and toggles with `interact` / `interactive_output`
or an observer pattern. Suggested controls:
- **Pricing.** S, K, T, r, q, σ, model (BS, CRR, FD, BAW, Merton, Heston, MC, Bachelier), right and style. Show
  model-vs-model prices, Greek profiles across spot and time, and the implied-vol smile under Heston, Merton and SABR
  parameters.
- **Greeks.** First- to third-order Greek surfaces over spot × τ and spot × σ (`greeks.surfaces`). The display-unit
  toggle goes through `greeks.units.ConventionSet`, never hand-scaled. Add regime maps (`greeks.regimes`) and shadow
  Greeks.
- **Exposure and attribution.** Book builder; dollar-Greek bars by underlying, structure and fund; a spot×vol P&L
  heat-map with the Taylor-error overlay; and P&L waterfalls (Taylor A/B, step-wise, Shapley, residual).
- **Defined outcome.**
  - Inputs: buffer, cap and m sliders, plus engine choice (BS flat, skew, Merton, Heston).
  - Outputs: payoff profile with the DO-2 corrected bounds, NAV path with the sleeve, cap-vs-σ and cap-vs-engine
    curves, and the leg-bump Jacobian heat-map.
- **Variance.** MFIV strip contributions per strike, a truncation vs discretisation error plot, the fair-strike vs
  realized path, the variance-swap MTM path, hedging-simulation P&L distributions, jump-bias charts and the vol-swap
  convexity curve.
- **P-measure.**
  - GARCH/GJR: fit diagnostics, conditional-vol path, news-impact curve, forecast term structure of total variance.
  - Forecast evaluation: QLIKE/MSE tables, Diebold–Mariano matrix heat-map, Mincer–Zarnowitz scatter, rolling-origin
    loss paths, and VRP term structure and history.
  - Rough vol: H estimation (scaling plot), kernel forecast vs realized, P-ratio tables.
  - Distributions: law densities and smiles.
- **Q calibration.** Implied-vol surface (3-D and slice views) with arbitrage findings overlaid; calibration residual
  heat-maps; parameter SE and correlation tables; LHS multistart spread; Heston four-way vega; SABR smile fit and risk
  bars; box-rate curve vs reference.
- **Phase 8 labs.**
  - Markowitz: frontier with the GMV point and KKT residuals, weights stack-plot along the frontier, effective number
    of holdings.
  - Stat-arb: eigenvalue spectrum vs the Marchenko–Pastur edge, eigenportfolio weights, s-score time series with
    entry/exit bands, OU half-life table.
  - Bachelier: normal vs lognormal smiles; first-passage probability curves.
  - Heston-93: Table 1 and densities.
  - Identification: power and size table, FDR panel.
  - Distributions relationship graph: a network view.
  - VaR/ES: P-scenario P&L histogram with VaR/ES markers.

**2. Performance and risk statistics panel.** Build a reusable stats layer. Put it in `dlab/viz/` or a new
analytics module with numpy/scipy only, tested, and with measure labels. It should cover:
- **Return and P&L series:** mean, vol, Sharpe, Sortino, Calmar, max drawdown and duration, skew, kurtosis, hit rate,
  turnover.
- **Risk:** historical / parametric / P-scenario VaR and ES with confidence bands, Greek exposures, stress P&L.
- **Model quality:** pricing error tables vs oracle, convergence orders (log-log slopes), MC SE ladders, calibration
  RMSE in vol points, forecast-loss tables.

Every number must carry its measure label: P, Q, or Q-model:<id>.

**3. Tables.** Use styled pandas DataFrames, allowed in notebooks only, never inside `dlab` compute modules. Apply
conditional formatting for pass/fail sanity checks so the asserts become visual.

**4. Plotting library.** matplotlib is the house standard (owner decision q20). Interactive libraries such as plotly
or bokeh were "not adopted, revisit on request" (plan §2.5). If you want one, propose it to the owner as a
notebook-only optional extra; never make it a core dependency. A safe default is matplotlib plus `ipywidgets` with
`%matplotlib widget` (ipympl) or inline re-rendering.

**5. Performance.**
- Every interactive callback should recompute in under about 1 s. Cache expensive objects such as calibrations,
  GARCH fits and CF grids with `functools.lru_cache` keyed on parameters, or precompute them once per section.
- Use the vectorized APIs: `heston.price_grid`, `greeks.bsm`, `vol.implied` over arrays.
- Keep Monte Carlo path counts modest, and show the SE.

### D.4 Constraints (do not break these)
- Do not change library numerics or public signatures for visualization purposes. If a chart needs data the library
  does not expose, add a new `*_data` function in `dlab/viz/<domain>.py` with tests, following that module's
  conventions.
- Keep the static scripts `notebooks/*.py` and the committed `docs/figures/**` byte-identical, unless the owner asks
  you to change them.
- Keep the full test suites green on both venvs (`.venv` numpy 2.x and the numpy-1.26 floor):
  `.venv\Scripts\python -m pytest -q -p no:cacheprovider -W error::RuntimeWarning --strict-markers`. Also keep
  `tools\trace_check.py` passing.
- Never write user names, emails or absolute local paths into the repo. Notebook outputs (tracebacks, warnings) can
  leak paths, so scan the saved `.ipynb`.
- Read `specs/ERRATA.md` before trusting any number in a spec. Several printed spec values are wrong; examples:
  - the Heston cap is 13.8086%, not 23.62% (DO-1);
  - Heston-93 Table 1's 7.10% is sd(ln S_T);
  - the BA-08 4-dp replication values are superseded.
- Commit on a branch, and ask before pushing to `master`.

### D.5 Suggested deliverables and acceptance
1. `notebooks/dlab_dashboard.ipynb`, or the upgraded `dlab_tour.ipynb`: dynamic, with one tab or accordion per phase
   group. "Run All" must work headless (widgets show their default state), and it must execute cleanly under
   `nbclient` in CI.
2. A tested stats module (performance and risk statistics), with oracle-checked goldens. For example, Sharpe and max
   drawdown on a hand-computed series, and ES on a known distribution.
3. Optionally, a static HTML export of the dashboard per phase.
4. A short `docs/visualization.md` covering how to run it, what each panel means, the units and measure labels, and
   known caveats.
5. Acceptance:
   - both test suites green;
   - the notebook executes with no errors in under about 2 min headless;
   - every chart has labelled axes with units and a measure label where relevant;
   - no paths leak.

## Part E. Open items the owner still owns
These are recorded in `CHANGELOG.md` under "Open owner decisions" for v0.6–v0.9. The documented defaults are in force.

- **q22.** Phase 7 "owner-gated" items were not built.
- **q24.** `vol.implied_vol` was not converted to the R1 / D-inf rules. There is an asymmetry with
  `implied_normal_vol`, which was converted.
- **Bool inputs.** Refused in Phase 6+ modules and in `greeks.bsm`, but still accepted as 0/1 by the Phase 2–5
  engines (about 37 modules).
- **SABR.** R1-SS-06 (`fit_smile` scope keyword) and R1-SS-02 (free-mode α box without forward scaling, mitigated by a
  warning).
- **Timing guards.** Some guards are sensitive to machine load on the owner's laptop, which has hybrid cores.
- **Post-plan backlog.** Plan §4 "Deferred" and the Phase 8 contract §14. Examples:
  - models: QE and Bates/Kou, LSM/PSOR, local-vol FDM, EGARCH/DCC, rough Bergomi/Heston, Johansen;
  - research: a stat-arb backtest harness;
  - application layer: SQL/Flask persistence;
  - data-gated real-data work, listed in `docs/runbooks/phase6/7/8_data_gated.md`: real RV for RFSV, GARCH BIC
    heatmaps, VRP history, CBOE strips, box-quote feeds and the Ticket-B reconciliation.
