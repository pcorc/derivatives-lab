# M04 — American and stochastic-volatility engines (v0.11.0 → v0.12.0) — plan

| | |
|---|---|
| Status | chosen and approved by the owner 2026-12-01 ("do the next milestone that you think is best, please continue to work") |
| Branch | `models/m04-engines`, from `master` after the M03 merge |
| Inputs | `IMPLEMENTATION_PLAN.md` §4 Deferred list ("Model extensions"), `specs/COMPONENT_CATALOG.md` MS.C14, MS.C17, MS.C20, MS.C21, MS.C23; ROADMAP Phase 4 |
| Owner direction | work back to back without approval stops; merge to `master` when green (memory: M03 authorization carried forward) |

## Why this milestone

The library prices American options with a lattice, a θ-scheme projection and two analytical approximations, and
simulates Heston with full-truncation Euler only. The plan's Deferred list names the engines a desk reaches for
next; the catalog already specifies five of them. They are self-contained, fully testable against closed forms and
independent methods (no data needed), and each fills a visible gap in the dashboard's engine comparisons.

## Scope

| # | Component | Catalog | Where | Independent checks (never the code under test) |
|---|---|---|---|---|
| 1 | Bjerksund-Stensland (2002) two-step boundary | MS.C17 | `approximations.price(method="bjs2002")` | lower bound property: BjS-1993 ≤ BjS-2002 ≤ CRR-4000 American (+ tolerance); European dominance; put via put-call transformation; an independent oracle transcription in `tests/_m04_oracle/`; bivariate normal against `scipy.stats.multivariate_normal` |
| 2 | PSOR (LCP) for the θ-scheme American FDM | MS.C14 | `finite_difference.price(..., american_solver="projection"\|"psor")`, new keyword appended | PSOR = exact LCP: complementarity residuals ≤ tol; agreement with CRR-4000 and with the projection solver as the grid refines; second-order empirical convergence (loglog_slope) under Rannacher CN |
| 3 | Longstaff-Schwartz LSM American Monte Carlo | MS.C23 | new `models/lsm.py`, `price(S, K, T, r, sigma, q=0.0, right="put", style="american", *, n_paths, n_steps, basis, degree, seed, greeks=False)` | low-biased: mean within MC band below CRR American; with no exercise allowed equals BS within band; ITM-only regression; independent-seed out-of-sample pricing; Longstaff-Schwartz (2001) Table 1 rows as replication anchors within the MC band |
| 4 | Andersen (2008) QE scheme for Heston | MS.C20 | `heston.price_mc(..., scheme="full_truncation"\|"qe")`, new keyword appended (default unchanged) | first two conditional moments of v exact (closed form); price vs the CF within MC band; bias at coarse steps smaller than Euler where 2κθ < ξ² (Andersen's case set) |
| 5 | Bates (Heston × Merton jumps) CF pricer | MS.C21 | new `models/bates.py`, `price(S, K, T, r, q=0.0, right="call", *, params, lam, mu_j, delta, greeks=False)` | λ=0 → Heston CF to 1e-10; ξ→0, v0=θ=σ² → Merton series; put-call parity; MC cross-check (QE + compound Poisson) within band |
| 6 | Engine comparison charts | — | `dlab.viz.gallery` (2 charts: American engines convergence and premium; QE vs Euler bias), registry panels, library-map words | builders tested like the M03 gallery |

Kou jumps (MS.C22), local-vol FDM and discrete dividends stay deferred.

## Design rules

- Frozen functional signature `(S, K, T, r, sigma, q=0.0, right=..., [style], <kwargs>, greeks=False)`; new keywords
  only appended; defaults of existing functions unchanged so every pinned test keeps passing.
- Results are `PricingResult` with measure `Q-model:<id>` (`bjs2002`, `finite_difference:psor`, `lsm`, `heston_mc:qe`,
  `bates`), diagnostics for convergence (PSOR iterations and residual, LSM regression rank and standard error, QE
  switching statistics).
- Randomness via `seed=`; MC tests use `assert_mc_within` with Bonferroni bands and `independent_seeds`.
- New modules appended to `dlab.models.__all__` after `bachelier`; a new `test_m04_imports.py` pins them.
- ERRATA: any spec error found gets a new entry with numeric evidence; docstrings carry `Sources:` lines.

## Work packages

| WP | Content |
|---|---|
| WP1 | This plan, the card, the index row |
| WP2 | Components 1–5, one agent each, tests first, in separate files (new modules or a single function added to an existing module) |
| WP3 | Integration: exports and pins, conventions model ids, gallery charts and panels, library-map words, TRACEABILITY `TR-M04-NN` |
| WP4 | Close-out: v0.12.0, both suites, CI green, snapshot, tag, merge |

## Recorded during the build

- **No `dlab.api` routes.** `api._MODELS` is pinned with `bachelier` last (Phase 8 test); the new engines are called
  from `dlab.models` directly, as `heston.price_mc` already is. A route is a later, separate change.
- **Measure labels.** BjS-2002 and PSOR keep `measure="Q"` with `model_id` `bjs2002` / `finite_difference:<scheme>`,
  as `docs/conventions.md` assigns to the GBM engines; LSM and Bates carry `Q-model:lsm` and `Q-model:bates`.
- **Keyword-only additions.** `american_solver`, `psor_*`, `scheme` and `martingale_correction` are keyword-only, so the
  append-only signature pins (Phase 5 contract) hold with the new names listed.

## Verification

Both suites green (numpy 2.x and the 1.26 floor), `trace_check`, hygiene scan, manifest unchanged, CI green on
Linux, every new panel renders.
