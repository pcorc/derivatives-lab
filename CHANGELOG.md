# CHANGELOG — derivatives-lab

## 2026-11-23 — Spec integration, plan Phase 0: governance & hygiene (branch `spec-integration/phase-0`)

Stage-2 review of the 12 research specifications in `specs/` (25-agent read-only review: full reads, gap analysis
against the code, adversarial math verification, code audit, cross-spec synthesis, completeness critique) produced
the approved `IMPLEMENTATION_PLAN.md` (owner decisions D1–D8). Phase 0 makes no math changes.

### Fixed
- **numpy floor break (high):** `measures.py` called `np.trapezoid`, which exists only in numpy ≥ 2, while
  `pyproject.toml` declares `numpy>=1.26`; 4 tests failed on 1.26. All integration now goes through
  `dlab._util.compat.trapezoid` (scipy-backed, identical on both majors). Same bug class as catalog #14.
- `import dlab` now exposes `dlab.measures` and `dlab.scenario_grid`.

### Added
- `IMPLEMENTATION_PLAN.md` (approved plan + phase tracker), `AGENTS.md` (agent working rules),
  `docs/conventions.md`, `docs/TRACEABILITY.md` (source → function → test → output; 15 baseline rows),
  `tools/trace_check.py` (mechanical consistency check, also run in the suite).
- `specs/ERRATA.md`: 265 verified corrections to the specs (34 incorrect, 89 caveat, 12 confirmed concerns,
  5 unverifiable, 125 additional errors) with numeric evidence; `specs/COMPONENT_CATALOG.md`: 229 spec components.
- `src/dlab/_util/compat.py` (`trapezoid`, `require_extra`), `src/dlab/_version.py` (single version source).
- Test toolkit `src/dlab/tests/_helpers.py` (mixed tolerances, Bonferroni-adjusted MC bands, convergence slopes,
  independent seeds), `conftest.py`, and `tests/infra/` (hygiene rules, helper self-tests, traceability):
  **53 tests, all passing on numpy 1.26.4 and numpy 2.5.5**.
- pyproject: optional extras `[test] [plot] [data] [stats] [opt] [dev]`, `pythonpath=["src"]`, test markers,
  dynamic version. CI workflow (numpy floor and latest). Project `.venv` workflow documented in AGENTS.md.
- DESIGN.md Amendment 1 (principles 7–12: measure labels, sensitivity kinds, lazy extras, replication before
  innovation, specs-as-requirements, point-in-time by default).

### Changed / removed
- `specs/_v2.md` renamed `specs/SPEC_black_scholes_1973_v2.md` (decision D8); spec contents unchanged.
- Removed `src/main.py` (PyCharm template stub).
- Doc corrections: test counts (README, ROADMAP); Heston pricer described as Gil-Pelaez P1/P2, not Lewis (DESIGN);
  Heston extras list includes `dkappa` (core-concepts); ROADMAP's "no-look-ahead" Kalman claim corrected — the
  initialization still uses full-sample data (fix scheduled for plan Phase 1).

### Known defects carried into Phase 1 (verified, not yet fixed — IMPLEMENTATION_PLAN §1.2)
BAW call at r = 0; Heston quadrature at short maturities and deep strikes (corrupts the defined-outcome Heston cap);
Kalman initialization look-ahead; σ = 0 Greeks; FDM boundary time; silent NaN on `Market.sigma=None`; rational-bounds
convexity on non-uniform strikes; Merton truncation; noisy MC gamma; scalar-only implied vol.

## 2026-07-18 — P vs Q measures (commit 70101d3; entry backfilled 2026-11-23)

- `src/dlab/measures.py`: Breeden-Litzenberger Q-density, lognormal P-density, fear ratio (empirical dQ/dP and SDF),
  model-free implied variance (CBOE/VIX discretization), variance risk premium with provenance labels, Heston
  Eq. 27 P↔Q transforms. `docs/p-vs-q-measures.md`. 7 tests (43 total).
- Regression introduced (found 2026-11-22, fixed 2026-11-23): `np.trapezoid` broke the declared numpy 1.26 floor.

## 2026-07-14 — Phase 1: core pricing library + hedge-ratio calculator

**DESIGN.md approved** (status header records the four decisions): package `dlab`, Python ≥ 3.11, all seven model families in one pass, Greeks **opt-in** via `greeks: bool = False`.

### Code (`src/dlab/`, 36-test battery green in ~3s)
- `core/`: `Option`, `Position`, `Market` (carry b = r − q), `GreekVector` (raw calculus + `extras`), `PricingResult` (greeks None unless requested; MC always carries `stderr`).
- `models/black_scholes.py`: generalized BSM, broadcast-vectorized, analytic Greeks, T→0/σ→0 edge handling.
- `models/binomial.py`: CRR + Leisen-Reimer, European/American, chain-vectorized rollback (nodes × strikes), no-arb band assert, tree-read Δ/Γ/Θ.
- `models/monte_carlo.py`: exact GBM terminal sampling (labeled as such), antithetic (SE over pair-averages), terminal-spot control variate, Asian pricing with geometric-CF control variate, pathwise Δ/vega, seeded.
- `models/finite_difference.py`: log-space θ-scheme (CN default + Rannacher), vol-aware domain (±5σ√T incl. strike), banded multi-RHS solve across strikes, American projection, grid-read Greeks.
- `models/approximations.py`: BAW (corrected φ(d1) Newton slope; b ≥ r ⇒ call = European shortcut; r≈0 put guard) + **Bjerksund-Stensland 1993 flat-boundary** with put-call transformation. Measured envelope vs 1000-step CRR documented in the module: calls ≤ 0.35%, puts ≤ 3% (T ≤ 1y) degrading to ~4% (BAW, high) / ~1.7% (BjS, low — lower bound respected) on long-dated deep-OTM. BjS-2002 two-step queued pending primary-source check.
- `models/merton.py`: recursive Poisson weights, adaptive truncation with mass diagnostics, named μ_J ↔ m converters, series-analytic Δ/Γ/vega, exact-terminal MC cross-check.
- `models/heston.py`: trap-free CF (Schoutens/Albrecher), Gauss-Legendre with CF cached across the strike vector, analytic delta = e^{−qτ}P₁, vega as ∂V/∂√v₀ plus the four-coordinate surface decomposition {dv0, dtheta, dxi, drho, dkappa} in `extras`, Feller diagnostic; full-truncation Euler MC whose **asset leg uses the simulated vₜ** (bug-catalog #9 fixed by construction).
- `vol/implied.py`: Brent per element, expanding bracket, no-arb guard → NaN not garbage roots.
- `statarb/hedge_ratios.py` — **the hedge-ratio calculator, pulled forward from Phase 3.5**: OLS + Engle-Granger (MacKinnon N=2 approx crits), rolling OLS, `KalmanHedgeRatio` (filtered-only; per-state q; **no-look-ahead initialization** from a difference regression — full-sample-OLS init both leaked the future and poisoned default R under drifting β, caught by the test battery), quantile-β via pinball LP, TLS (Deming), 2SLS with first-stage F, OU half-life, `hedge_ratio_report`.
- `diagnostics.py`: `rational_bounds_report` — Merton-1973 Part-I model-free invariants as a universal test layer.
- `api.py`: `dlab.price(option, market, model=..., greeks=False)` dispatcher with American-style routing guards.

### Docs
- **NEW `docs/core-concepts.md`** — standalone home for cross-cutting foundations that belong to no model/paper: P vs Q (canonical treatment **moved out of** `stochastic-volatility-models.md` §2, which now summarizes + points), risk-neutral valuation, martingales, Greeks conventions, model-free invariants, variance risk premium, model-risk meta-rules.
- **NEW `docs/model-selection-guide.md`** — per model: main assumptions → significance of each → contextual math → ELI5 → broader quant-finance application → when-to-use vs competitors → shortcomings that spawned successors.
- `stochastic-volatility-models.md` bumped v0.2 (§2 condensed to summary + pointer).
- README/ROADMAP updated to Phase-1 status; `src/dlab` gate placeholder removed.


## 2026-07-13 — Consolidation session (Phase 0.5)

Resolved the accumulated near-duplicate foundational reference files into a one-paper-per-file
library under `docs/papers/`, with a central registry/index. **No technical content was deleted**;
the only merge was the duplicated Heston review (unique content preserved in §1.5b of the
canonical file, and its cross-paper concept index moved to `docs/papers/INDEX.md`).

### File mapping (old project file → new repo location)

| Old file | New location | Action |
|---|---|---|
| `quant_foundations_reference.md` | `docs/papers/1900-bachelier-theory-of-speculation.md` | Renamed; multi-paper scaffolding (queue, synthesis placeholder) moved to INDEX.md |
| `quant_finance_papers_reference.md` | `docs/papers/1952-markowitz-portfolio-selection.md` | Renamed; TL;DR added (template alignment); queue → INDEX.md |
| `quant_finance_foundations.md` | `docs/papers/1973-black-scholes-pricing-of-options.md` | Renamed; header normalized; future-papers section → INDEX.md |
| `merton_1973_reference.md` | `docs/papers/1973-merton-rational-option-pricing.md` | Renamed; header cross-links updated |
| `heston_1993_reference.md` | `docs/papers/1993-heston-closed-form-stochastic-volatility.md` | Canonical Heston review, bumped to v1.1 |
| `quant_finance_paper_reference.md` (older Heston review) | **retired** | Unique content merged into canonical Heston §1.5b (calibration identification expectations, chain-pricing CF caching, 4-coordinate vol-surface Greek decomposition, ATM-triage rule, ~1y stochastic-rate guidance); Cross-Paper Concept Index seeded INDEX.md §4 |
| `sabr_hagan_2002_reference.md` | `docs/papers/2002-hagan-sabr-managing-smile-risk.md` | Renamed |
| `rough_volatility_reference.md` | `docs/papers/2014-gjr-volatility-is-rough.md` | Renamed; header normalized |
| `option-pricing-models.md` | `docs/option-pricing-models.md` | Unchanged (v0.2, cross-links) |
| `stochastic-volatility-models.md` | `docs/stochastic-volatility-models.md` | Unchanged |
| `statistical-arbitrage.md` | `docs/statistical-arbitrage.md` | Unchanged |
| `DESIGN.md`, `README.md`, `ROADMAP.md` | root | README rewritten for new structure; ROADMAP gains Phase 3.5 (statarb — previously referenced from the statarb doc but never inserted) and Phase 5 paper-library status |
| `resources.md` | `references/resources.md` | Unchanged |

### New files
- `docs/papers/INDEX.md` — registry (7 papers + queue), standard template, successor map
  (model ↔ relaxed BS assumption), cross-paper concept index, reading orders.
- `src/dlab/README.md` — explicit code-generation gate pending DESIGN.md sign-off.
- `CHANGELOG.md` — this file.

### Still open (blocking Phase 1 code)
DESIGN.md sign-off questions: (1) package name `dlab`?, (2) Python ≥ 3.11?, (3) Phase-1 scope
(all seven families vs. BS+binomial+MC first), (4) Greeks always-on vs. opt-in. Note the Merton
(1973) review §2.7 item 1 now supplies a concrete argument on question 3.
