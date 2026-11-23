# CHANGELOG — derivatives-lab

## 2026-11-23 — Spec integration, plan Phase 1: foundation correctness, v0.2.0 (branch `spec-integration/phase-1`)

Every defect in IMPLEMENTATION_PLAN §1.2 and every entry of the bug catalog (docs/option-pricing-models.md §12)
now has a named regression test that failed against v0.1 before the fix. The work ran in three rounds:

1. **Implementation.** Seven components, tests first.
2. **Independent review.** Nine reviewers, each re-deriving the results with their own reference code (CRR/LR
   lattices, Lewis and Gil-Pelaez Heston, scipy-Poisson and Lewis-Fourier Merton, mpmath).
3. **Fix round.** The 16 blocker/major findings and most minor ones were fixed. A verifier then re-ran every
   reproduction.

Audits: `docs/audits/dlab_v0.1_audit.md` and `docs/audits/bs1973_audit.md`. Traceability rows TR-P1-01 to
TR-P1-13 are in `docs/TRACEABILITY.md`.

**Suite:** 1115 passed, 1 skipped (catalog #15, IV-space calibration, plan Phase 7). The result is identical on
numpy 2.5.5 / scipy 1.18.1 and on the declared floor numpy 1.26.4 / scipy 1.11.4, and also with
`-W error::RuntimeWarning`. Phase 0 exited with 53 tests. `tools/trace_check.py` checks 28 rows.

### Fixed — plan §1.2 defects (numbers are v0.1 → v0.2.0; references are independent)

**Heston quadrature (high).** The adaptive composite Gauss-Legendre rule has graded head panels and
oscillation-resolving panels, a convergence diagnostic, and NaN plus a diagnostic when unconverged.
- The ATM error at 1 hour was −67% per calendar hour and −32% per trading-session hour (MS-08). It now matches
  the Lewis (2001) oracle.
- Negative OTM prices at 1 day are gone.
- The deep 1%-strike call was off by −8.03 per share. As a result, the defined-outcome Heston cap is now
  **13.8086%** (plug 848.31), not 23.6158% (DO-01).
- The κ − ρξ < 0 regime is priced to tolerance (HP-18).
- Every Greek is NaN wherever the price is NaN.

**BAW call at r = 0, q > 0 (high).** The exact limit M/K(T) → 2/(σ²T) is now used (MS-14). Example: an ATM call
priced 0.0 now prices 7.97, which matches CRR.

**Kalman look-ahead (high).** The initial state and R now come from the first `n_init` = 60 bars only (MS-24).
New `alpha_pred` / `beta_pred` / `zscore_pred` (one-step-predicted state) are for bar-t signals. A
future-perturbation test proves outputs are point-in-time. `lookahead="full_sample"` restores the legacy
initialization, labelled `point_in_time=False`.

**BS σ = 0 Greeks (medium).** Greeks now use forward moneyness:
- Δ = w e^{−qT}·1[ITM_fwd];
- θ = w(qSe^{−qT} − rKe^{−rT})·1[ITM_fwd];
- ρ = wKTe^{−rT}·1[ITM_fwd].

The BS PDE residual at σ = 0 goes from −0.219 to 5e−16 (BS-14, MS-13, GP-14).

**BAW/BjS.**
- **Gate:** the exact American = European gate is now call iff q ≤ min(r, 0), put iff r ≤ min(q, 0) (ME-08,
  ME-26). The old gate "b ≥ r" was wrong for r < 0: 42.07 → 50.00, CRR 50.00.
- **BAW boundary solve:** Newton falls back to Brent on an expanding bracket, so it never raises. BAW raised on
  55 of 1800 stress cells.
- **BjS:** evaluated in log space. It returned NaN on 38 of 1800 stress cells.
- The stress grid now has 0 raises, 0 NaN and 0 bound violations (MS-29).

**FDM.**
- Dirichlet walls are now taken at time-to-expiry τ (MS-22). The worst error on a T = 10 chain goes from 8.85
  to 1.05e−3.
- The explicit scheme raises ValueError unless all three weights p_u, p_m, p_d ≥ 0 (MS-06, MS-30). It used to
  return −8e232.

**`Market.sigma=None` / api.** `Market.sigma=None` used to give a silent NaN or a TypeError. Now:
- a model that needs σ raises ValueError;
- Heston and Merton through `dlab.price` require explicit parameters.

**`rational_bounds_report`.**
- Convexity now uses divided-difference slopes, so it is correct on non-uniform strikes (ME-11).
- Checks that need a missing S or T are skipped, not reported as false violations.

**Heston vega unit.** The vega unit is now labelled (`diagnostics["vega_kind"] = "sqrt_v0"`,
`"sensitivity_units"`; HP-28).

**Monte Carlo Greeks (MS-10).**
- Gamma uses the pathwise-likelihood-ratio estimator. The CRN bump it replaces had a 13% standard deviation.
- Every Greek reports a standard error in `diagnostics["greeks_stderr"]`.

**Implied vol.**
- Vectorized over price, S, K, T, r, q and right: about 1.9 µs/option, against 1.9–3.7 ms before.
- No snap to σ = 0 within 1e−12 of the bound (BS-10).
- The search reaches total vol 50 (it was capped at σ = 10).

**Merton series (MS-03, MS-26).**
- Poisson weights are in log space.
- The window covers both the λ′T (spot) leg and the λT (strike) leg. Examples: λ′T = 1000 priced 0 instead of
  37.85; m < 1 ATM put 69.71 → 97.86.
- λ < 0 raises.

**Clipped bumps.** Bumps now divide by the step actually taken (`dlab._util.validate.central_bump`). Vega at
σ = 5e−5 went 29.9 → 39.9 (closed form 39.89).

**Binomial.**
- S/T/σ/r/q broadcast.
- `steps < 3` with Greeks raises ValueError (it used to be a TypeError).
- CRR at tiny σ raises immediately with the analytic minimum step count. In the first round it hung.

**Quantile hedge ratio.** The LP is now sparse: 1.4 MiB peak at n = 2000, was 183.7 MiB.

**`measures.heston_p_to_q`.** The `feller_Q` key held only 2κ*θ*. It is renamed `two_kappa_theta_Q`, with
`feller_Q_margin` / `feller_Q_satisfied` when `xi` is given. The Feller boundary is inclusive up to rounding, the
same rule as the Heston pricer.

### Changed behaviour (may change results or raise where v0.1 did not)

**Input policy (conventions §5) on every pricer, `Market`, `Option` and `dlab.price`.**
- ValueError for S < 0, K ≤ 0, T < 0, σ < 0, `None`, and an unknown right/style/method.
- S = 0 returns the limits; T = 0 returns the payoff.
- σ = 0 returns forward-moneyness limits (European) or the deterministic optimal-exercise value
  max_t e^{−rt}·payoff (American).
- NaN propagates to NaN in its own cell.
- The two Asian pricers follow the same policy.

**Theta near expiry.** Finite-difference theta uses h_T = min(max(1e−4, 1e−3T), 0.01T) in every engine (MS-27).
At T ≤ 2/365 the central difference had a +3.4% bias; it is now 1e−5.

**BS T → 0 and σ = 0 cells.**
- T → 0 θ is the T → 0+ limit off the strike, and NaN at S = K with a warning.
- At σ = 0, S = K, T = 0, delta is the T → 0+ limit 1[w(r − q) > 0], with the half value only when r = q.
- BAW/BjS use the same rule wherever waiting is strictly better. This fix to BAW/BjS came after the
  verification.

**`dlab.price` model and array checks.**
- It raises for a European option on `baw`/`bjs`; before, it silently returned the American price.
- It raises for array spot, expiry, rate, div_yield or sigma on models that vectorize over strike only
  (monte_carlo, merton, heston, baw, bjs).

**Heston.**
- `u_max` / `n_nodes` now select the legacy fixed rule, which is labelled.
- ξ = 0 is accepted and returns BS at the average variance v̄.

**Kalman.**
- Burn-in rows are NaN.
- A degenerate burn-in R raises.
- NaN after the burn-in is a missing observation (predict-only step).

**FDM.**
- Cells with Péclet > 3 return NaN plus `diagnostics["error"]`. This includes a single strike at
  σ ∈ (≈1e−6, 4e−4]. At σ√T ≤ 1e−6 it returns the closed-form limit.
- An American domain dominated by drift is widened to the perpetual boundary. Example: put at T = 10, q = 30%,
  58.33 → 58.73, CRR 58.73.

**Return shapes.** Unchanged from v0.1. A first-round change to shape (1,) was reverted, and one unified rule is
an open owner decision for Phase 2.

**Version.** 0.1.0 → 0.2.0.

### Added
- `src/dlab/_util/validate.py`: shared input policy and the `central_bump` helper.
- `Market.forward(T)`.
- `dlab.vol.REASON_CODES`.
- `src/dlab/tests/oracles/heston_lewis.py`: an independent Lewis (2001) Heston oracle.
- About 1060 new tests:
  - `pricing/`, `vol/`, `statarb/`, `diagnostics/`;
  - `catalog/test_bug_catalog.py` (#1–#15);
  - `catalog/test_theta_sign.py` (θ sign per engine);
  - an MC SE ∝ 1/√M slope test and an FDM empirical-order test.
- `specs/ERRATA.md` Phase 1 additions:
  - new entries MS-26 to MS-30 and ME-26;
  - clarifications to HP-18 and MS-08;
  - three stale claims.

### Known limitations (documented; carried forward)
- **FDM accuracy.**
  - The default grid under-resolves short-dated, low-σ chains with no diagnostic: 1 day, σ = 10%, ATM −6.3%
    (pre-existing).
  - A −1.2e−4 European put can pass with only a monotonicity warning at Péclet ≤ 3.
  - Plan Phase 2: grid sizing in σ√T.
- **Infinite inputs** are not yet covered by the input policy (Phase 2).
- **One-element arrays.** Array checks are still per module and disagree on one-element arrays (BAW accepts
  them; MC, Merton and Heston raise). Phase 2 `dlab._util.arrays`.
- **Measure labels.** `diagnostics["measure"]` is missing on BS, binomial, FDM, MC and Merton. It is a field from
  Phase 2 (`PricingResult.measure`).
- **MC seed.** Monte Carlo through `dlab.price` is reproducible only when `seed=` is passed.

### Open owner decisions (asked at the Phase 1 review)
- Γ at Dirac cells: reported as 0 with a warning, or NaN?
- The unified return-shape rule.
- The `lookahead="full_sample"` vocabulary.
- BAW/BjS band regimes: NaN, or route to a lattice?
- The default seed for `dlab.price` Monte Carlo.
- The five BS-73 audit deviations.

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
- `statarb/hedge_ratios.py` — **the hedge-ratio calculator, pulled forward from Phase 3.5**: OLS + Engle-Granger (MacKinnon N=2 approx crits), rolling OLS, `KalmanHedgeRatio` (filtered-only; per-state q; initialization from a difference regression — *correction 2026-11-23: this was described as "no-look-ahead", but the difference regression ran over the full sample, so early filtered outputs used future data (ERRATA Phase 1 stale-claims table); fixed in plan Phase 1 with a burn-in initialization and one-step-predicted β* — full-sample-OLS init both leaked the future and poisoned default R under drifting β, caught by the test battery), quantile-β via pinball LP, TLS (Deming), 2SLS with first-stage F, OU half-life, `hedge_ratio_report`.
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
