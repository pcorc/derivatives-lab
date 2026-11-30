# DESIGN.md — proposed `src/dlab/` architecture (Phase 1)

> **Status: APPROVED — 2026-07-14.** Sign-off decisions: (1) package name **`dlab`**; (2) Python floor **3.11+**; (3) Phase-1 scope: **all seven model families in one pass**; (4) Greeks **opt-in via `greeks: bool = False` flag** on every pricer — `PricingResult.greeks` is `None` unless requested, so hot paths pay nothing for sensitivities they don't need.
> Scope notes recorded at sign-off: the `calibration/` module stays in Phase 2 per ROADMAP (the layout below shows the eventual home); `statarb/hedge_ratios.py` was pulled forward from Phase 3.5 by explicit request; Bjerksund-Stensland ships as the 1993 flat-boundary variant validated numerically against 1000-step CRR, with the 2002 two-step upgrade queued for a line-by-line primary-source check.

## Design principles

1. **One pricing contract.** Every model exposes the same signature and returns the same result object, so the exposure engine (Phase 3) can swap models per instrument without special-casing:
   ```
   price(option: Option, mkt: Market, **model_params) -> PricingResult
   # PricingResult: price, greeks (raw calculus), stderr (None if deterministic), diagnostics
   ```
2. **Vectorized by default.** Every pricer accepts numpy arrays for strike/spot/vol/T (broadcasting), because books and scenario grids are the real workload — never scalar-only like the reference code.
3. **Generalized carry everywhere.** `q` (or cost-of-carry `b`) is a first-class input: stocks, indices, futures (Black-76), FX all flow through the same formulas.
4. **Determinism.** All stochastic code takes a `numpy.random.Generator` or seed; identical seeds ⇒ identical results.
5. **Cross-validation as tests, not rituals.** The test suite encodes: put-call parity for every European pricer; CRR → BS convergence; FDM → BS convergence; MC within 3·SE of BS; Merton series ↔ Merton MC; Heston MC ↔ Heston CF; BAW ≈ 1000-step CRR on a moneyness×maturity lattice. (Each of these would have caught a bug we found in the reference code.)
6. **Fix the 15 catalogued bugs by construction** — e.g., relative bumps for numerical Greeks, full-truncation Euler for CIR variance, named jump parameterizations with explicit converters, vol-aware FDM domain sizing, trading-convention theta signs documented at the API boundary.

## Proposed layout

```
src/dlab/
├── core/
│   ├── instruments.py      # Option dataclass (style, right, K, T, multiplier), Position
│   ├── market.py           # Market dataclass (S, r, q or b, sigma); scenario grid helpers
│   └── result.py           # PricingResult, GreekVector
├── models/
│   ├── black_scholes.py    # generalized BSM price + full analytic Greeks; T→0 edge handling
│   ├── binomial.py         # CRR (+ Leisen-Reimer), European & American, tree-read Greeks
│   ├── monte_carlo.py      # path engine (exact GBM / Euler), antithetic, control variates,
│   │                       #   European + arithmetic/geometric Asian; SE always reported
│   ├── finite_difference.py# log-space θ-scheme (explicit/implicit/CN), American projection,
│   │                       #   grid-read Greeks, Rannacher option, banded solver
│   ├── approximations.py   # Barone-Adesi-Whaley (corrected Newton slope), Bjerksund-Stensland 2002
│   ├── merton.py           # closed-form series (recursive Poisson weights, adaptive truncation)
│   │                       #   + jump path simulator sharing the MC engine
│   └── heston.py           # CF pricer (trap-free CF, Gauss-Legendre) — AS BUILT: Gil-Pelaez P1/P2
│   │                       #   two-integral form, not Lewis; Lewis single integral added as an
│   │                       #   independent test oracle in Phase 1 (Amendment 1, ERRATA HP-01)
│   │                       #   + full-truncation Euler MC; Feller check as warning
├── vol/
│   └── implied.py          # robust implied vol (Brent, bracketed); smile utilities
├── calibration/
│   └── least_squares.py    # bounded LS harness (SLSQP/L-BFGS-B), IV-space objective, vega weights
└── tests/
    ├── test_black_scholes.py   test_parity.py        test_convergence.py
    ├── test_monte_carlo.py     test_american.py      test_merton.py
    └── test_heston.py          test_approximations.py
```

Dependencies: `numpy`, `scipy` only (pytest for tests). No pandas inside `models/` — dataframes stay at the application layer.

## Open questions for sign-off

1. Package name: `dlab` as proposed, or something else?
2. Python floor: 3.11+ acceptable? (enables nicer typing; matches modern numpy/scipy)
3. Phase 1 scope: implement all seven model families in one pass, or start with BS + binomial + MC (the trio that unlocks the test-triangle) and layer the rest in subsequent passes?
4. Result Greeks: return the full GreekVector on every call (cheap for analytic models, bump-cost for others) or make Greeks opt-in via a flag?

---

## Amendment 1 — 2026-11-23: spec integration (approved with IMPLEMENTATION_PLAN.md, 2026-11-22)

> Adds to, and does not replace, the approved design above. Rationale and sequencing: `IMPLEMENTATION_PLAN.md`;
> conventions: `docs/conventions.md`.

### Additional principles

7. **Measure labels.** Every result states the measure its numbers live under (`Q`, `Q-model:<id>`, `Q-model-free`,
   `P`, `P-forecast:<model>`, `traded`); `PricingResult` gains `measure` (default `"Q"`) in Phase 2.
8. **Sensitivity kind/unit.** Every sensitivity declares what it differentiates (e.g. `vega_kind` = `sigma`,
   `sqrt_v0`, `normal_sigma`); aggregation refuses to sum mismatched kinds.
9. **numpy + scipy core, optional extras at the edge.** Optional packages load lazily via
   `dlab._util.compat.require_extra`: matplotlib only in `dlab/viz/` and `notebooks/`, pandas only in
   `dlab/data/io.py`, statsmodels/arch only as test oracles, cvxpy only as an optional solver backend.
   (Refines the original "numpy + scipy only; no pandas inside `models/`" without loosening it for compute code.)
10. **Replication before innovation.** Paper-faithful code and project extensions live in separately named
    functions or flags and are tagged in `docs/TRACEABILITY.md`.
11. **Specs are requirements, not truth.** Divergences from a spec are recorded in `specs/ERRATA.md` and cited in
    code; the spec files stay unchanged.
12. **Point-in-time by default** for simulation, forecasting and backtesting (no look-ahead; explicit drift,
    financing and cost inputs).

### Layout additions (phase in brackets; see IMPLEMENTATION_PLAN.md §2.2)

`_util/` [P0–P2] · `core/daycount.py`, `core/curves.py`, `data/` [P2] · `greeks/` [P2, P6] · `exposure/`,
`attribution/` [P3] · `structures/` [P4] · `diagnostics/` becomes a package re-exporting `rational_bounds_report`,
`varswaps/`, `structural/`, `models/perpetuals.py`, `models/barriers.py`, `models/exercise.py` [P5] ·
`econometrics/`, `distributions/`, `volforecast/`, `roughvol/` [P6] · `vol/surface.py`, `vol/sabr.py`,
`calibration/`, `rates/` [P7] · `meanvar/`, `bachelier/`, `models/bachelier.py`, `statarb/factors.py`,
`statarb/cointegration.py` [P8] · `viz/` [P3+]. Tests stay under `src/dlab/tests/` (new areas in subfolders).

### Corrections to the original text

- `heston.py` is a Gil-Pelaez P1/P2 pricer, not a Lewis single integral (annotated in the layout above).
- The "36-test battery" became 43 tests with `measures.py` (commit 70101d3) and 53 after Phase 0.
- `rational_bounds_report` covers the Merton (1973) Part I subset; the full B1–B21 battery is Phase 5.

---

## Amendment 2 — 2026-11-30: milestone M02, visualization (approved with `docs/milestones/M02_visualization/PLAN.md`)

> Adds to Amendment 1 and does not loosen it for compute code.

- **`analytics/` [M02].** Performance, risk and model-quality statistics for tables and dashboards: numpy + scipy
  only, outside the `dlab` facade (imported as `dlab.analytics`, like `dlab.viz`), never imports `dlab.viz` or
  `dlab.tests`, reuses library estimators. Definitions: `docs/conventions.md` §14.
- **Principle 9, refined for notebooks.** Display-only libraries may be used in `notebooks/` and in the notebook
  tests, never in library modules: pandas for styled tables, ipywidgets for controls, nbclient/nbformat to execute
  notebooks headless. They come from the optional `[notebook]` extra.
- **Repository tooling.** `tools/` holds standard-library scripts that read the repository (traceability check, leak
  scan, the build-story extractor `tools/quant_story/`). The build-story page loads d3, plotly.js and KaTeX in the
  browser; this is an owner-approved exception to the matplotlib rendering default for that page only (M02 decision
  O2) and adds no Python dependency.
