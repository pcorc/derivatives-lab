> Archived Phase 5 build contract (revision 2 plus the G0 ERRATA id map, 2026-11-24; archived 2026-11-24 at close-out). Cited by Phase 5 module docstrings as "contract §n" or "Phase 5 interface contract §n"; the body below is the text the builders worked from, and the section "Amendments after review (2026-11-24)" at the end records the contract statements that the review and fix round changed; deviations are also recorded in CHANGELOG.md (v0.6.0), IMPLEMENTATION_PLAN.md §4 Phase 5 and docs/TRACEABILITY.md. `<repo>` is the repository root and `<scratch>` the build session's scratch directory.

# Phase 5 interface contract — Model-free variance, Merton-73, BS-73 corporate (binding for every Phase 5 builder)

> **G0 ERRATA id map (published 2026-11-24):** BS-24 → BS-24, BS-25 → BS-25 (identity: the next free ids at G0 were BS-24, ME-27, VS-24, MS-31, HP-30, DO-28; the register holds 280 numbered entries). The find/replace of the two ids is a no-op; every BS-24 / BS-25 citation in this file is final.

Repo: `<repo>` (package `dlab`). Branch `spec-integration/phase-5`. The lead creates it
from `spec-integration/phase-4` **only after the Phase 4 close-out commit exists** (Phase 4 is still in review/fix and
uncommitted while this contract is written). Read AGENTS.md first; this file adds the Phase 5 specifics.

- **Plan of record:** IMPLEMENTATION_PLAN.md §2.2 (layout: `models/` black_scholes `price_generalized`, monte_carlo
  path engine, perpetuals, barriers, exercise; `diagnostics/` package; `measures.py` MFIV; `varswaps/`; `structural/`),
  §2.3 items 10–11, §2.4 (`OptionChainSnapshot`, `DiscountCurve`, `PriceSeries`), §4 Phase 5, §5 (tiers, tolerances,
  point-in-time), §7 (defaults).
- **Conventions:** docs/conventions.md (§1–§8 stay in force; Phase 4 adds §9; this phase adds §10, §0.5 below).
- **Requirements:** specs/SPEC_variance_swaps.md, SPEC_MERTON_1973_RATIONAL_OPTION_PRICING.md,
  SPEC_black_scholes_1973.md + SPEC_black_scholes_1973_v2.md (one merged requirement set, D8), SPEC_heston_pq_box_rates
  §6 A7 / §7 item 7 (MFIV), SPEC_DERIVATIVES_LAB §3.3 / §3.6 / §6.3 / §6.6 (path engine), SPEC_DEFINED_OUTCOME §Algorithm E.
  Catalog cards in scope: VS.C01–VS.C10, VS.C12, VS.C16, VS.C17 (VS.C11, VS.C13 pricing, VS.C14, VS.C15 deferred, §13);
  ME.C01–ME.C20 (ME.C21 deferred); BS.C10–BS.C12, BS.C16–BS.C19; MS.C08, MS.C10, MS.C18; HP.C10; DO.C19 (synthetic
  only); BA.C12 (engine part only).
- **Corrections:** specs/ERRATA.md sections VS (VS-01 … VS-23), ME (ME-01 … ME-26), BS (BS-01 … BS-23), MS (MS-03, MS-04,
  MS-05, MS-10, MS-12, MS-15, MS-16, MS-17, MS-26, MS-28), HP (HP-09, HP-20, HP-21), the stale-claims tables and reader
  flags of those sections, and the §0.4 entries below. Read them before coding: the specs are requirements, not truth
  (D8: never edit `specs/SPEC_*` or `specs/COMPONENT_CATALOG.md`).

The public Phase 2, Phase 3 and Phase 4 APIs (§0.6) are stable. Rely on nothing else.

**Revision 1 (2026-11-24).** Four readers produced it: (1) variance swaps, MFIV and the path engine; (2) Merton (1973);
(3) Black-Scholes (1973) corporate liabilities; (4) inventory of the existing APIs. Every golden below was recomputed by
the readers with independent scipy-only oracles that never import `dlab` (scripts under
`<scratch>/p5_design/{varswaps_mfiv_mc,merton73,bs73}/`; listed in Appendix B). `dlab` was imported read-only only to
measure existing behaviour (the MFIV K0 defect, the CRR 100-year value, the P3 ledger, the bsm σ = 0 warning, the FDM
auto grid). The architect re-ran a cross-section inline (structural E/D/discount/spread; Eq. 52, Eq. 52-with-q, Eq. 46,
Eq. 55, Eq. 57; both warrant fixed points; the five E[acc] cases; three MFIV strips; the jump-bias closed forms; BS-73
Figure 1 at S = K; the GBM and Merton discrete-RV targets; the ABM touch probabilities; the Reiner-Rubinstein DOC;
`price_generalized` on a curve) and derived two new closed forms used below (§6.3, §6.4): all match.

**Revision 2 (2026-11-24).** Two critics reviewed Revision 1: a completeness critic (specs, catalog, ERRATA vs this
contract; goldens recomputed independently) and a feasibility critic (read-only probes of the Phase 4 tree on both
venvs). Scripts: `<scratch>/p5_design/critic/c*.py`; the architect's re-checks: `<scratch>/p5_design/arch_r2/a*.py`.
Every blocker and major was verified and applied; cheap minors were applied; Appendix C (Critique log) records each
item, its verification and where it landed. Main changes: the MFIV chain order no longer lets `filter_quotes`'
spread rule pre-empt the CBOE zero-bid rule (blocker), a parity gate reusing `exposure.quality.parity_quality`, edge-IV
`low_vega` accepted, CRR/FDM boundary tie and lookup rules, FDM auto-grid domain warning, per-engine bounds tolerances,
`check_chain` discount typing, ABM refusal moved to the varswaps wrappers, the hedge P&L gamma/allowance split, a
curve-safe MTM discount, BS-24 superseding M14, the bsm fix moved to the lead at G0, and corrected acceptance rows
(VS F2 grid, GV-ME-03 FD steps, pathwise identity atol, B16 wiring atol, runtime splits).

**Notation.**
- `= EMPTY` means a read-only empty mapping (`dlab.core.snapshot.EMPTY`).
- Var pts = 1e4 × decimal annualized variance; vol pts = 100 × decimal annualized vol (variance-swap contract units).
- `A` = annualization (sessions per year), `N_exp` = expected number of returns, `n_t` = returns elapsed, `N_rem` =
  returns remaining. `τ_cal` = ACT/365F year fraction. `DF` = discount factor, `c` = carry factor e^{−qτ}.
- `S*`, `C*` = exercise boundary; `b` = barrier fraction of strike; `η` = barrier growth rate (Merton's η, not η_h; ME-24).
- `z_B(m, α)` = Bonferroni normal quantile Φ⁻¹(1 − α/(2m)) (`dlab.tests._helpers.bonferroni_z`).

---

## 0. Decisions in force

### 0.1 Owner decisions carried (implement exactly)
- **D1–D8** (IMPLEMENTATION_PLAN "Owner decisions"). In Phase 5:
  - **D2** numpy + scipy core. matplotlib only in `dlab/viz` and `notebooks/`, lazily (`require_extra`); pandas only in
    `dlab/data/io.py`. `mpmath` is `[dev]` only and absent from both venvs: no test or library code may need it.
  - **D5** display theta per calendar day (÷365), only through `dlab.greeks.units`.
  - **D8** specs immutable; corrections go in ERRATA (§0.4).
- **R1 return shapes.** All-0-d input gives Python floats; any ndim ≥ 1 input gives arrays of the broadcast shape
  ((1,) stays (1,)). Applies to `price_generalized`, perpetuals, barriers, structural, warrants, varswaps kernels
  (notional, unit helpers). MC entry points accept scalars only (conventions §5). Result-object scalars are Python floats.
- **R2** Dirac gamma is NaN plus a warning. A smooth-pasting kink is a gamma **jump**, not a Dirac (M7).
- **R3** default seed `DEFAULT_SEED` (0); `seed=None` draws and records entropy; `seed=diagnostics["seed"]` replays.
- **Execution decision (2026-11-23).** Phases run back to back. At close-out the lead makes one local commit on
  `spec-integration/phase-5` and never pushes. Builders never commit.

### 0.2 Carried lead defaults (Phase 2–4; unchanged)
- **D-inf**: ±inf in a numeric input raises ValueError naming the argument. Contract terms, simulation parameters and
  realized-price inputs also refuse NaN; vectorized closed forms (`price_generalized`, perpetuals, barriers, structural,
  warrants) propagate NaN cell by cell.
- **D-measure**: every pricer sets `PricingResult.measure` and `model_id`; every new result type carries a validated
  label (§0.5).
- **Phase 3 L-rules that apply here:**

| rule | what it means for Phase 5 |
|---|---|
| L1 | ACT/365F, caller-supplied UTC instants, no time-zone conversion (`busdays_between` for session counts) |
| L5 | Rates flat per snapshot; continuous q; `DividendSchedule` now consumed by the router and the escrowed lattice only |
| L8 | No silent American engine: the router (M4) decides; `api.py` is unchanged (§14 #16) |
| L10 | Missing propagates; no `nansum` / `nanmean` in new code (explicit finite masks with counts only in diagnostics) |
| L11 | Variance-swap vega is not a BS σ-derivative and never enters `exposure.aggregate` in P5 (V12) |
| L16 | matplotlib exists only in `.venv` (`[plot]`); the numpy-1.26 venv is `[test]` only (and has no `hypothesis`) |

- **Phase 4 rules carried:** S8 (Greeks opt-in everywhere), S15 (spec 4-dp strings are documentation; tests compare
  full-precision oracle values), the §0.5 single-or-mixed measure rule, `eq=False` on result types, typed exceptions that
  subclass ValueError, and §13.4 working rules (here §12.4).

### 0.3 Phase 5 lead defaults (reported to the owner, changeable; §14 lists the questions)

**V-rules — path engine, MFIV, variance swaps**
- **V1 Path engine home.** New module `dlab.models.paths` [N], not `monte_carlo.py` (deviation from plan §2.2, recorded
  at close-out). Reasons: `merton.py` and `heston.py` import `monte_carlo` private helpers at module level, the
  `monte_carlo` argument heads are pinned by `pricing/test_p2_engines_a2.py`, and the legacy `monte_carlo.gbm_paths`
  stream feeds the Asian goldens. `monte_carlo.py`, `merton.py`, `heston.py` and `data/synthetic.py` are **not edited**;
  `paths` imports none of them and nothing re-exports it from `monte_carlo`.
- **V2 Explicit drift.** `mu` is required (no default) for every path model. `measure` defaults to `"P"`. With a `"Q"`
  or `"Q-model:<id>"` label the keyword-only `r` and `q` are required and `|mu − (r − q)| ≤ 1e-15·max(1, |r − q|)` is
  checked (ValueError naming `mu` otherwise); with a P label `r` / `q` are optional and only recorded.
  `knock_out_call_mc` sets `mu = r − q` itself and labels `"Q"`. **Deviation (recorded):** ERRATA VS-15's correction
  says "add μ to the inputs (default μ = r − q)"; the explicit-drift rule (conventions §7) overrides the default, so μ
  is required everywhere in P5 (cite this in the hedging-sim `Sources:` lines).
- **V3 Random streams (normative draw order, batch-invariant).** `rng, info = make_rng(seed)`; then exactly one
  `pois_rng, jump_rng, bridge_rng = rng.spawn(3)` per call (spawning does not advance `rng`). Diffusion normals come from
  `rng` in path order exactly as `data.synthetic.gbm_paths` draws them (`standard_normal((b, n_steps))` per batch;
  antithetic: the first-half rows, partners negated). Poisson counts, jump normals and bridge uniforms come from their
  child streams, drawn with shape `(b, n_steps)`, or `(b_pairs, 2, n_steps)` under antithetic sampling (member j, then
  partner j + n/2), so every result is independent of `batch_size` (G34: verified on numpy 1.26.4 and 2.5.5).
- **V4 Brownian bridge.** Exact for GBM (barrier log-linear in t) and ABM (barrier linear in t). For Merton paths it ignores
  jump timing inside a step: allowed, flagged `bridge_approximate_with_jumps`, never tested as exact.
- **V5 One MFIV implementation** (plan §1.5) in `dlab.measures`. The legacy `model_free_implied_variance` delegates to it
  and keeps its positional signature, every dict key, and its default numerics (rtol 1e-15). `varswaps`, VRP and
  Algorithm E wrap it; nothing re-implements spec §3.4. Behaviour changes (CHANGELOG, regression test first):
  - label `"Q"` → `"Q-model-free"` (conventions §4);
  - a strike grid that does not bracket F (`K[0] ≤ F ≤ K[-1]`) raises ValueError (today: K0 silently = K[0], e.g. −0.003215
    on `arange(110, 300, 1)`, G19);
  - `implied_variance` is a Python float;
  - the docstring stops claiming the strip biases low (VS-14: truncation biases low, coarse spacing biases high, O(ΔK²)).
- **V6 Wings and error diagnostics.** `wing_extrapolation="none"` is the default and keeps the estimator model-free. A
  truncation estimate (flat edge IV, labelled `"Q-model:bs_flat_edge"`) and an edge-consistent Richardson discretization
  estimate are always reported, separately (HP-20). `"flat_edge_vol"` adds the truncation estimate and relabels. Edge IV
  codes `ok`, `low_vega` and `at_lower_bound` are usable (finite σ; `low_vega` sets flag `edge_iv_low_vega`); only the
  NaN codes of `implied_vol` make the estimate NaN (§3.2). Deep-OTM edges on well-covered grids always invert as
  `low_vega` (σ error < 4e-15 on arange(20, 400, .5)), so rejecting `low_vega` would make `flat_edge_vol` NaN exactly
  where the wing is negligible.
- **V7 Chain path order (normative, §3.3).** (1) `filter_quotes(drop_zero_bid=False, max_rel_spread=None, ...)`: the
  missing, crossed and mid-outside rules only. The spread rule must be off here: with bid = 0 its test
  `ask − bid > max_rel_spread·(bid + ask)/2` is `ask > 0.25·ask` at the default 0.5, always true, so it would delete every
  zero-bid row before the CBOE walk and also drop legitimate far-wing quotes (0.05/0.10 is a 67% relative spread).
  (2) Put-call parity gate per expiry via `dlab.exposure.quality.parity_quality` (the P3 convention, tol =
  max(1e-6·S, k·Σ half-spreads); lazy import), `parity_gate ∈ {"flag" (default), "drop", "raise"}`. (3) Forward
  (snapshot / parity / float). (4) K0 and OTM selection. (5) CBOE zero-bid walk (zero-bid strikes excluded; stop after
  `zero_bid_stop` consecutive zero bids moving outward from K0). (6) Optional relative-spread filter on rows with
  bid > 0 only (`max_rel_spread=None` default; CBOE has no spread rule). (7) Strip. In a term structure a failed expiry
  is NaN plus a status code (sweep rule); the array entry point raises. SPEC_variance_swaps §9 and VS.C06 ask for a
  parity "data-quality gate"; the default `"flag"` reports breaches without removing quotes (owner question §14 #30).
- **V8 Variance-swap units.** Contract quantities (strike, notionals, realized and fair variance, MTM) are in contract
  units (vol pts / var pts) inside `dlab.varswaps`. The ×1e4 and ×100 factors exist only in
  `varswaps/conventions.py` (constants plus helpers), used by the fair-strike adapter. A tokenize hygiene scan enforces it
  (§1.3). `strike_vol_pts < 1` raises unless `allow_small_strike=True` (transposed-units guard).
- **V9 Realized variance.** Log close-to-close returns, no mean subtraction, `A = 252`. Default divisor `"expected"`
  (A/N_exp); `"actual"` (A/N) sets flag `divisor_actual_n`; N < N_exp sets `n_obs_lt_expected`. The elapsed basis
  σ²_{0,t} uses A/n_t (VS-04). Non-positive, NaN or fewer than 2 prices raise: no silent drop; holidays and disruptions
  are handled upstream. Measure `"P"`.
- **V10 Basis reconciliation.** Fair strike on the realized basis = 1e4·σ²_MF·τ_cal·A/N_rem (VS-04, VS-12). N_rem comes
  from `core.daycount.busdays_between(start, end, holidays, inclusive="end")` with an explicit holiday list. Weekend and
  holiday variance is assumed carried by the next close-to-close return (docstring).
- **V11 MTM labels.** Inside `mark_variance_swap`, realized-to-date is a fixing of traded closes, labelled `"traded"`; the
  remaining leg carries the fair variance's label (default `"Q-model-free"`). The value is labelled
  `("traded", "Q-model-free")` (mixed rule). `realized_variance()` itself stays `"P"`. P and Q are never summed.
- **V12 Swap vega.** `vol_vega` is raw: ∂V/∂(decimal fair vol), i.e. 100 × the per-vol-pt value. `variance_vega` is
  ∂V/∂(K²_{t,T} in var pts) ($ per var pt, linear). The per-vol-pt display goes only through
  `dlab.greeks.units.to_display(GreekVector(vega=vol_vega), spot=1.0)["vega"]` (documented; no varswaps display code;
  verified: 9,512,294.2450 → 95,122.94245). That unit text names the BS `vega_kind="sigma"`; the varswaps docstring and
  `units` state that the derivative is w.r.t. the model-free fair vol, not a BS σ. Swap vega is not fed to `exposure`
  (VS.C14, P7).
- **V13 Cap.** The cap (level (2.5·K)² var pts by default, VS14 verified) applies in the expiry payoff only. A mid-life MTM
  of a capped swap returns NaN with diagnostic `cap_requires_vol_of_vol_model (P7)`.
- **V14 One hedging ledger.** Every hedging simulation wraps `dlab.attribution.variance.hedged_pnl_ledger` (P3): explicit
  μ via P-labelled paths, financing at r, dividends q on the hedge, `cost_rate` (default 0, flagged
  `transaction_costs_zero`). No second ledger. No near-expiry gamma capping (P3 behaviour; documented Δt^≈0.75 pathwise
  convergence). The ledger does **not** know the path model: it refuses only missing attributes, non-P labels, bad
  shapes and non-positive spots, so strictly positive ABM paths would pass it. The varswaps wrappers therefore refuse
  ABM themselves (`option_hedge_sim(model="abm")`, `log_contract_replication` on paths with
  `getattr(paths, "model", "gbm") == "abm"`: ValueError naming the argument). The spec's per-path gamma / theta split
  (SPEC_variance_swaps §6.5, VS.C09) is an opt-in decomposition of the ledger's accumulator computed by B4 from the
  same Γ_I formula (§5.1), not a second ledger.
- **V15 Jump bias** results are `"Q-model:merton"`; the bias is r-independent (VS-09).

**M-rules — Merton (1973)**
- **M1 Layout** (plan wins over the spec's `merton1973.py` / `router.py`): `models/perpetuals.py` (Eq. 46, 52, 62 and the
  [X] q-put), `models/barriers.py` (Eq. 55, 57), `models/exercise.py` (router, `FreeBoundaryConditions`, escrowed
  lattice), `diagnostics/rational_bounds.py` (battery). The Merton perpetual callable warrant lives in `perpetuals`
  (`callable_warrant_perpetual`), distinct from the BS-73 dilution warrants in `structural.warrants`; docstrings
  cross-reference both.
- **M2 Replication before innovation.** `perpetual_american_put` (Eq. 52, [R-exact]) and `perpetual_american_put_q`
  ([X], generalized root) are separate functions; the [X] one equals Eq. 52 at q = 0 (rtol 1e-14).
- **M3 `price_generalized`** follows the spec's argument order (S, K, discount_factor, total_variance, right,
  carry_factor) with keyword-only `tau`. Its math is single-owned by `dlab.greeks.bsm` (it maps to the flat equivalents
  and calls `bsm.price`; §6.1). Theta is the flat-equivalent constant-zero-rate roll, labelled; a curve-roll theta is
  deferred.
- **M4 Router.** One pure function `exercise.route(...)`. Flat gates follow ME-26 and reuse
  `approximations._call_gate` / `_call_band` (one source of truth; wiring test). Curve gate: max_t P(t,T) ≤ 1 (ME-08,
  ME-16). Eq. 12 is checked just before every ex-date and at every curve pillar (ME-06). Eq. 11 uses calendar strikes with
  the ME-07 interval rule. `dlab.api` is unchanged in P5 (owner question §14 #16). **ME-26 supersedes the catalog ME.C10
  acceptance wording** ("r ≤ 0 never EUROPEAN_EXACT for calls"): a call is exact iff q ≤ min(r, 0), which includes
  r = 0 with q ≤ 0 and q ≤ r < 0 (explicit tests, §7.5).
- **M5 Eq. 46** is evaluated as `S·Q(γ+1, x) − (d/r)·Q(γ, x)` with `scipy.special.gammaincc`. The hyp1f1/Kummer form and
  `scipy.special.hyperu` are banned in library code (ME-01, ME-12; hyperu spot errors 1e-10). A code-token scan
  enforces it (§1.3).
- **M6 Barrier** `down_and_out_call` is the paper's q = 0 formula with barrier B(τ) = b·K·e^{−ητ}. b = 0 has an explicit
  branch equal to the vanilla (ME-03, ME-22); b > 1 raises (ME-19); η < 0 raises; S ≤ B(T) returns 0 with flag
  `knocked_out`. Concavity is asserted for the perpetual Eq. 57 only (ME-04).
- **M7 Perpetual put domain.** r ≤ 0 raises ValueError (no finite optimal boundary). No γ floor (ME-25; G at r = 1e-6 is
  99.973971). σ = 0 returns the deterministic limit max(K − S, 0) with flag `sigma_zero_limit` for Eq. 52; the [X]
  q-function raises for σ = 0 (documented limitation). At S = C* gamma is the continuation-side limit with flag
  `gamma_one_sided_at_boundary`.
- **M8 Exercise-boundary diagnostics.** binomial and FDM American runs on **single-option calls** (all inputs 0-d) add
  `diagnostics["exercise_boundary_curve"]` and `diagnostics["boundary_at_valuation"]` (§7.4), computed on the base solve
  only. No new engine keyword (exposure's `PricerSpec` derives params from engine signatures). Prices stay bit-identical.
  Array calls omit the keys and add `diagnostics["exercise_boundary_note"] = "single-option calls only"`. The BAW/BjS
  scalar key `exercise_boundary` keeps its meaning and is not reused by the lattice engines. A node counts as exercised
  only if intrinsic > continuation + 64·eps·max(K, S_node) and intrinsic > 0 (ties are indifference, not exercise);
  inside the ME-26 no-early-exercise gate both engines report no boundary without scanning (§7.4).
- **M9 Escrowed-dividend lattice** is a library function `exercise.escrowed_binomial_price` [M] (closes the P5 promise in
  `core/curves.py` and TR-P2-14); `binomial.price` gains no `dividends` mode.
- **M10 Bounds battery.** `diagnostics` becomes a package; `rational_bounds_report` stays importable from
  `dlab.diagnostics`, verbatim (its 11 check names are pinned). The new battery (`check_chain`, `check_snapshot`,
  `check_model`, `check_portfolio`, `BoundsReport`) shares the module. Tolerance tol = max(floor, band) in the check's own
  units; severity pass ≤ tol < WARNING ≤ 10·tol < ERROR ([H]); MC bands use a Bonferroni z over the MC-dependent
  comparisons (ME-21). The checker produces no prices: `BoundsReport.measure` is the input marks' label.
- **M11 Long maturity.** CRR-5000 American put at τ ≥ 100 y matches Eq. 52 within 0.1% (ME-02). FDM prices are tested
  only on an explicit grid (1601 × 8000). The automatic FDM grid is silently wrong at long maturity (American put 100 y
  −1.376%; European call +0.26% at 100 y, C = 113.636074 > S at T = 1000, `diagnostics["warnings"]` None), which breaks
  the AGENTS "no silent failure" rule. P5 makes it **non-silent without changing prices**: B6 adds a diagnostics-only
  warning `auto_grid_long_maturity` (and flag) to every FDM run whose space or time grid was auto-sized and whose T > 10
  or σ√T > 2 (measured by the architect, `arch_r2/a2_fdm_auto_domain.py`: inside that domain the worst auto-grid error
  is 4.2e-4·S over σ ∈ [.1, .8], (r, q) ∈ {(5%, 0), (2%, 3%)}, European calls/puts and American puts; outside it
  4.8e-4·S to 6.7e-2·S, growing roughly linearly in T). Regression test first; prices bit-identical. Fixing the grid (or a NaN gate) stays owner
  question §14 #18.
- **M12 Battery scope.** B15 ships as optional `check_portfolio` (single expiry, European). B16 uses one curve (the
  borrowing curve P′ is deferred). B14 is not checkable on data.

**C-rules — Black-Scholes (1973) corporate liabilities**
- **C1 Layout.** `dlab/structural/{__init__, bs1973, warrants}.py` (plan name `structural/`, not v2's `corporate/`).
  BS-73 figures in `dlab/viz/bs1973.py`; `notebooks/bs1973.py` writes `docs/figures/bs1973/`. No `research/` package.
- **C2 Structural numerics** (BS-15, new BS-25): discount = BS_put(V, F) computed directly (≥ 0); D = F e^{−rT}N(d2) +
  V·N(−d1) (sum of non-negative terms); E = BS_call(V, F); spread s = −log1p(−discount/(F e^{−rT}))/T when discount ≤
  F e^{−rT}/2, else −ln(D/(F e^{−rT}))/T. Never `F e^{−rT} − (V − E)` and never `−ln(D/F)/T − r`. E + D = V is a tested
  identity.
- **C3 Limits.** V = 0 → E 0, D 0, discount F e^{−rT}, spread +inf (exact limit) with `diagnostics["warnings"]` and
  `n_spread_infinite`. T = 0 → E (V−F)+, D min(V, F), discount (F−V)+, spread 0 if V > F else +inf (flagged). σ_V = 0 →
  forward-moneyness limits. Negative r allowed.
- **C4 Coupons refused.** `coupons=None` or empty is pure discount; anything else raises `CompoundOptionError`
  (subclass of ValueError) citing the compound-option argument and Merton (1974) / Geske (1979) as out of scope.
- **C5 Warrants.** General dilution [X]: W = λ·BS(S + (m/n)W, K), λ = n/(n+m), σ = volatility of total equity. Vectorized
  Newton from W0 = λ·BS(S, K) (g increasing and concave ⇒ monotone convergence); stop on the residual |W − f(W)| ≤
  1e-12·S; cap 50 iterations; a non-converged cell is NaN with code `no_convergence` (never a plausible value). Paper
  doubling case (m = n) and the observed-equity closed form are separate [R-exact] functions (BS-01, BS-02, BS-13).
- **C6 Figure 1** parameters r 5%, σ 30%, T (1.5, 0.75, 0.25), K 20, S ∈ [0, 40], labelled "chosen, not stated in the
  paper (footnote 4)". Line B is drawn as printed, (S − K)+; the tighter bound (S − K e^{−rT_j})+ is dashed, labelled
  "tighter bound (our addition)" (BS-20).
- **C7 Discrete-hedge study.** Short-option hedger (paper eq. 1; ledger `N = −1`), P&L future value at T, rebalancing at
  every path time including t0, explicit μ, proportional costs default 0 flagged. Never assert μ-invariance at finite Δt
  (BS-07). The exact invariant asserted instead: E^Q[P&L] = 0 at μ = r − q.
- **C8 Hedging illustration.** σ chosen so Δ = ½ at S = 15, K = 20 (default r 5%, T 1 → σ 0.6894665655). The paper's $5 /
  $4.25 numbers are not targets (new BS-24, which supersedes the M14 "verified correct" status).

**Signature departures from the AGENTS functional head** `(S, K, T, r, sigma, q=0.0, right="call", [style], <kwargs>,
greeks=False)`. Every new public pricer either follows the head or departs for the reason below (recorded in
conventions §10 at G10; nothing existing is reordered):

| function | departure | reason |
|---|---|---|
| `price_generalized(S, K, discount_factor, total_variance, right="call", carry_factor=1.0, greeks=False, *, tau=None)` | DF and T_eff replace T, r, σ; carry after right | spec Eq. 38/40 argument order (M3) |
| `perpetual_american_put(S, K, r, sigma, greeks=False)` | no T, q, right | perpetual; Eq. 52 is q = 0; put only |
| `perpetual_american_put_q(S, K, r, sigma, q=0.0, greeks=False)` | no T, right | perpetual; put only |
| `perpetual_call_constant_dividend(S, K, r, sigma, d, greeks=False)` | no T, q, right; `d` positional | perpetual; dollar dividend rate replaces q; call only |
| `callable_warrant_perpetual(S, K, call_price)` | no T, r, σ, greeks | Eq. 62 needs none of them |
| `down_and_out_call(S, K, T, r, sigma, *, b, eta=0.0, greeks=False)` | no q, right | paper formula is q = 0, call only (M6) |
| `perpetual_down_and_out_call(S, K, r, sigma, *, b)` | no T, q, right, greeks | perpetual, q = 0, call only |
| `escrowed_binomial_price(S, K, T, r, sigma, right="call", style="american", *, dividends, steps=2001)` | no q, no greeks | discrete dividends replace q; Greeks via `numerical_greeks` |
| `knock_out_call_mc(S, K, T, r, sigma, q=0.0, *, H, ...)` | no right, no greeks | call only; MC Greeks via `numerical_greeks` with a fixed seed |
| `structural_value(V, F, T, r, sigma, *, coupons=None, greeks=False)` | V, F in the S, K slots; no q, right | firm value and debt face; payout yield deferred (§13) |
| `warrant_price*(S or A, K, T, r, sigma, *, n_shares, n_warrants)` | no q, right, greeks | BS-73 warrant rules are q = 0 calls; Greeks deferred (§13) |

### 0.4 ERRATA entries the lead adds at kickoff (wave 0; trace_check validates ids)
Append to specs/ERRATA.md as `## Phase 5 additions (<kickoff date>)`, in the Phase 4 format (preamble naming the oracle
`src/dlab/tests/_p5_oracle.py`; "### New entries"; "### Clarifications to existing entries (no new id)"). The lead
re-runs every number with `_p5_oracle` before writing it.

**Id map (G0, before any builder starts).** P4 is still editing ERRATA. On 2026-11-24 the register holds DO-25 … DO-27 as
Phase 4 additions and the next free ids are BS-24, ME-27, VS-24, MS-31, HP-30, DO-28. At G0 the lead re-derives the next
free BS ids, publishes the final map (e.g. "BS-24 → BS-24, BS-25 → BS-25", or the shifted ids) in the runbook and in a
one-line note at the top of this file, and applies one find/replace of the two ids in `p5_contract.md` (and later in the
archived copy) **before** any builder starts. `trace_check` only validates that an id exists, so a mis-assigned id would
pass it silently.

**BS-24** · ADDITIONAL (L) · v1 §4.2 hedging illustration ("$5 option, Δ = ½ at S = 15, K = 20; equity $5 → $4.25")
- *Issue:* The paper's dollar numbers cannot come from Black-Scholes with K = 20 and r ≥ 0. **Supersedes the M14
  "Claims verified correct (usable as validation targets)" status in the BS section: M14 checked only the
  illustration's internal arithmetic, not that Black-Scholes can produce it.**
- *Evidence:* With Δ = ½ at S = 15, K = 20 (d1 = 0), C is largest at r = 0: σ√T = 0.758528 gives C = 3.018648. A $5 call
  with Δ = ½ needs σ√T = 2.023057 and rT = −1.758699. Chosen illustration (r 5%, T 1): σ = 0.6894665655, C = 2.833937,
  Γ = 0.038575, equity S − 2C = 9.332126.
- *Correction:* Treat the numbers as illustrative (paper footnote 4). Pin the chosen-parameter values, never $5 / $4.25.

**BS-25** · ADDITIONAL (M) · v1 §3.5 / §6.2 and v2 §3.7 / §6.3 credit spread and debt value (extends BS-15)
- *Issue:* (1) v1's s = −ln(D/F)/T − r subtracts r after the log and goes negative by rounding. (2) v2's
  s = −ln(D/(F e^{−rT}))/T loses all relative accuracy for tiny spreads and, with D from the direct sum, can go
  negative. (3) D = F e^{−rT} − put loses relative accuracy for deeply insolvent firms.
- *Evidence* (grid V/F ∈ geomspace(0.05, 20, 30) × T {.05, .25, .5, 1, 2, 5, 10, 30} × r {−3, −1, 0, 2, 5, 10%} ×
  σ {.005, .01, .02, .05, .1, .2, .3, .5, .8, 1.2}, F = 100; 14,400 cells; 2468 cells have 0 < s < 1e-6): v1 is
  negative in 1411 cells with D = V − E (min −1.92e-14) and in 1296 cells with D = F e^{−rT} − put (min −2.37e-15). v2
  with D = F e^{−rT} − put is never negative but has up to 108% relative error (median 100% on the tiny-spread cells);
  v2 with D from the direct sum is negative in 5 cells (e.g. V/F 3.115, T .5, r 0, σ .2: s = −4.4e-16) with relative
  error up to 140×. V 100, F 50, T 1, r 5%, σ 12%: put 3.757213e-10, s = 7.899700e-12 (log1p) vs 7.899577e-12 (v1) and
  7.899681e-12 (v2). F 80, T 5, r 5%, σ .25: at V = 1e-9 / 1e-12 / 1e-100 the subtraction route's D has relative error
  3.47e-6 / 1.87e-3 / 100% (D = 0, spread +inf vs the true 46.8781071868).
- *Correction:* D = F e^{−rT}N(d2) + V·N(−d1); discount = BS_put(V, F) directly; s = −log1p(−discount/(F e^{−rT}))/T when
  discount ≤ F e^{−rT}/2, else −ln(D/(F e^{−rT}))/T.

**Clarifications to existing entries (no new id; each with its evidence line):**
- **M14 (BS "Claims verified correct"):** no longer a validation target; superseded by BS-24 (the register is
  append-only, so M14 stays listed with this pointer). Evidence as BS-24.
- **BS-07:** the μ = 0 mean at N = 8 is ≈ 0 (−0.00040 / +0.00011 / −0.00036 over 3 seeds × 400k paths, SE 0.0019);
  BS-07's +0.0087 is ≈ 1 SE of noise. E^Q[P&L] = 0 exactly at μ = r (FV): z = +1.80 / +0.86 / −0.14 at N = 8 / 32 / 128.
  The std ratio μ = ±0.3 vs μ = 0 is 0.924–0.981 for N = 8 … 512 and does not converge to 1.
- **BS-15 / BS-12:** the counts are grid-dependent (on the BS-25 grid: 1061 negative discounts via subtraction; 6,325
  strict ratio-test failures, 0 under the 1e-10·V mask). Tests assert signs and masked properties, never counts.
- **VS-03:** the ΔK 2.5 bias on [50, 200) is +2.10e-4 (matches HP-09), not +2.0e-4.
- **VS-15:** "no closed form except quadrature" is too strong. E^P[Γ_I(S_t, τ)S_t²] = e^{−qτ}·S0 e^{(μ−σ_r²/2)t}·
  exp((b² − 2αβb − α²)/(2(1+β²)))/(a√(2π(1+β²))), a = σ_I√τ, b = σ_r√t, α = [ln(S0/K) + (μ − σ_r²/2)t +
  (r − q + σ_I²/2)τ]/a, β = b/a; it matches quadrature to ≤ 2.7e-15 relative.
- **VS-17:** the pathwise log-contract identity holds for any drift; carry enters only the P&L interpretation (the
  forward-adjusted variant).
- **VS-11:** the aggregate 1/K²-weighted dollar gamma ∫Γ(S;K)S²/K² dK equals e^{−rT} for every S and q (1.0000000000 at
  r = 0; 0.9753099120 at r .05, q .02, T .5), not 1 in general.
- **VS-09 / catalog VS.C12:** the catalog's numerical strips 0.051993 / 0.053167 are grid-dependent; on
  K = arange(2, 600, .05) they are 0.051991260 / 0.053164755 (analytic to 8.3e-8); ΔK .5 gives 0.053173005.
- **HP-09 / catalog HP.C10:** the pre-P5 `measures.model_free_implied_variance` on K = arange(110, 300, 1) (BS S 100,
  T .5, r .05, q .02, σ .2) returned −0.003215 labelled "Q" with K0 = 110; Phase 5 raises.
- **ME-04 / catalog ME.C08:** "Eq. 55 at τ = 300 matches Eq. 57 to ~1e-8 (verified)" is false: over b ∈ [0.1, 1] and
  S ∈ (bK, 20K] the maximum gap at τ = 300 is 2.318e-5; it is bounded by K e^{−rτ} (ratio 0.91 / 0.76 / 0.66 at
  τ = 100 / 300 / 600). At rτ ≥ 30 the gap is ≤ 9.1e-12 for K = 100.
- **ME-10:** after ME-05 the Eq. 62 example F(200, 100, K_c = 50) lies outside the formula's domain (S > S̄ = 150), where
  F = S − K = 100 = 2F(100, 50, 50). In-domain replacement: F(120, 100, 50) = 40 vs 2F(60, 50, 50) = 60; scaling the call
  price too, F(120, 100, 100) = 60.
- **ME-13:** the naive closed form needs c ≥ 36 in c·eps·max(1, |d1|/(σ√τ)) (measured 35.5 at (100, 105, 1, 0, 0.5%));
  dlab tests use c = 64.
- **ME-02:** `finite_difference.price` American put S = K = 100, r 5%, σ 30%, T = 100 on the auto grid (401 × 200) gives
  22.895229 (−1.376% vs Eq. 52) with no warning; 1601 × 8000 gives 23.203030 (−0.050%). The ME-02 tolerance is reachable
  for FDM only on an explicit fine grid. The European auto grid is affected too: call S = K = 100, r 5%, σ 30% gives
  99.798390 at T = 100 (+0.26% vs 99.540405) and 113.636074 > S at T = 1000 (violates C ≤ S, B7), also without a
  warning; P5 adds the `auto_grid_long_maturity` diagnostic (M11), prices unchanged.

**Register counts (formula, not literals).** With n_add = the "Additional errors" total and n_all = the numbered-entry
count found at kickoff (on 2026-11-24: 138 and 278; BS additional 11): the BS "Additional errors" cell +2, the total
n_add + 2, and the sentence "Counts include … numbered entries" names the Phase 4 range actually present (today
"Phase 4 additions (DO-25 to DO-27)") plus "Phase 5 additions (BS-24, BS-25)" with n_all + 2 entries (today 280).
IMPLEMENTATION_PLAN line 5 and §1.4 follow (today 278 → 280).

### 0.5 Common conventions for Phase 5 code
- **Units.**
  - Prices, strikes, spots, firm value V, debt face F: currency. Rates, yields, vols, variances: decimal annualized
    (ACT/365F calendar years for τ). Credit spread: decimal per year, continuously compounded.
  - Variance-swap contract quantities: vol pts / var pts (V8). Notionals: `notional_vega` currency per vol pt,
    `notional_variance` currency per var pt; N_vega = 2·K·N_var.
  - MFIV (`implied_variance`): decimal variance per year of the T passed (σ²_MF); contributions in the same unit.
  - Path engine: GBM/Merton paths in currency; ABM paths in the caller's absolute units (σ_N in units per √year).
  - Raw Greeks follow `dlab.core.result.GREEK_UNITS`. New extras carry unit texts in the result's `units`
    (e.g. `dV_dDF`: "price per 1.00 of discount factor"; `dV_dTeff`: "price per 1.00 of total variance (decimal²)";
    `dV_dcarry`: "price per 1.00 of carry factor").
- **Display scaling only through `dlab.greeks.units`.** No `/365`, `/252`, `*0.01` or `/100` in `dlab/varswaps` (except
  the constants in `varswaps/conventions.py`) and `dlab/structural` (tokenize scans, §1.3). One calendar day is
  `1.0 / dlab.core.daycount.DAYS_PER_YEAR`.
- **Measure labels** (`dlab.core.result.validate_measure`). Single-or-mixed rule as in Phase 4: an object whose value
  fields carry one label has `measure`; an object that mixes labels has `measures` (field → tuple of component labels)
  and no `measure`. Input grids (strikes, spots, times, `otm_price` as supplied) get units only.

  | quantity | label |
  |---|---|
  | `SimulatedPaths`, `PathEstimate` | the caller's `measure` (default `"P"`) |
  | `knock_out_call_mc` | `"Q"`, model_id `paths:knock_out_call:<bridge\|discrete>:<weighted\|sampled>` |
  | `MFIVResult` (mixed) | strip_variance, contributions, atm_correction, wing totals, edge shares, discretization_estimate → ("Q-model-free",); truncation_estimate → ("Q-model:bs_flat_edge",); implied_variance, implied_vol → ("Q-model-free",), or ("Q-model:bs_flat_edge",) when extrapolated (a model-dependent component makes the sum model-dependent) |
  | `MFIVTermStructure` (mixed) | implied_variance, total_variance → the per-expiry implied_variance label (one wing policy per call); interpolation output → the same label |
  | `QuadratureVariance` | the caller-declared Q label of the price callable |
  | `AlgorithmEResult` (mixed) | q_density, bl_mass, bl_mean → ("Q",) (as `q_density_from_calls`); mfiv fields → MFIV rule; p_density → ("P-forecast:lognormal",) (user-assumed μ_p, σ_p: a forecast, conventions §4); fear_ratio, sdf → ("Q", "P-forecast:lognormal") (a ratio, never a sum) |
  | `RealizedVariance` | `"P"` |
  | `FairStrike` | the MFIV implied_variance label: `"Q-model-free"`, or `"Q-model:bs_flat_edge"` when extrapolated |
  | `VarSwapMark` (mixed) | value → ("traded", fair label); realized_leg → ("traded",); remaining_leg, variance_vega, vol_vega → (fair label,) |
  | `HedgeSimResult`, `HedgeErrorStudy`, `AccumulatorExpectation` | the paths' P label (`"P"` / `"P-forecast:<m>"`); Greeks used are Q, recorded `diagnostics["greeks_measure"] = "Q"` |
  | `LogContractReplication` | the paths' validated label, whatever it is (P or Q: the identity is pathwise and holds under any drift, VS-17) |
  | `JumpBias` | `"Q-model:merton"` |
  | `price_generalized` | `"Q"`, model_id `black_scholes:generalized` |
  | perpetuals, barriers | `"Q"`, model_ids `merton73:perpetual_put`, `merton73:perpetual_put_q`, `merton73:perpetual_call_const_div`, `merton73:callable_warrant`, `merton73:down_and_out`, `merton73:perpetual_down_and_out` |
  | `escrowed_binomial_price` | `"Q"`, model_id `binomial:crr_escrowed` |
  | `RouteResult`, `FreeBoundaryConditions` | none (a decision / a specification): units only |
  | `BoundsReport` | the input marks' label passed through (`"traded"` for market marks; `"Q"` / `"Q-model:<id>"` for model output) |
  | `StructuralResult`, `WarrantResult` | `"Q"`, model_ids `bs1973:structural`, `bs1973:warrant` ([X]), `bs1973:warrant_doubling`, `bs1973:warrant_equity` |
  | BS-73 Figure 1 data, hedging illustration table | `"Q"` |
  | Merton-73 figure data | `"Q"` (closed forms and CRR) |
  | VS figure data | per series as its source (strip weights / gamma: `"Q"`; hedge P&L: `"P"`) |

- **Dataclasses.** `@dataclass(frozen=True, kw_only=True)`. `eq=False` on every result type and on every type with an
  ndarray field (tests compare fields, never objects). Result types are every class named in the label table above
  (including `QuadratureVariance`, `AccumulatorExpectation`, `JumpBias`, `PathEstimate`, `BarrierPaths`). Value and
  specification types without ndarray fields keep the default `eq=True` and are not checked for `eq=False`:
  `BarrierSpec`, `VarSwapTerms`, `ConstantDollarDividend`, `StrikeSchedule`, `RouteCheck`, `RouteResult`,
  `FreeBoundaryConditions`, `Finding`, `TolerancePolicy`. Mapping fields are read-only `MappingProxyType` copies; array
  fields read-only copies; result scalars Python floats.
- **Validation.** Invalid input raises ValueError naming the argument. Unreachable numerics give NaN plus a diagnostic
  (a reason code in `diagnostics`), or raise inside solvers. Sweeps (term structures, grids) record per-point failures
  as NaN plus a status.
- **Docstrings.** Purpose, equations (paper equation numbers for Merton-73 and BS-73), units, a `Sources:` line (spec §,
  catalog card, ERRATA ids including §0.4), limitations, and a tag:

  | tag | components |
  |---|---|
  | [R-exact] | Eq. 52, Eq. 46, Eq. 55, Eq. 57, Eq. 62, Eq. 38/40 (`price_generalized`), `structural_value` E/D/discount, `warrant_price_doubling`, `warrant_price_from_equity`, BS-73 Figure 1 |
  | [R-approx] | hedging illustration (chosen parameters) |
  | [M] | path engine, MFIV strip and chain, log-contract quadrature, realized variance, notional, MTM, fair strike, E[acc], router, escrowed lattice, bounds battery, Algorithm E glue |
  | [X] | `perpetual_american_put_q`, `warrant_price` (general dilution), credit spread, boundary diagnostics, hedge-error study, jump-bias diagnostic, truncation/discretization diagnostics, term-structure interpolation |
  | [H] | flat-edge truncation estimate, Derman-Kamal reference, severity 10× rule, BGK cross-check |

  Replication tests are marked `replication` and say exact or approximate; tests over 5 s are `slow`.

### 0.6 Upstream public APIs Phase 5 relies on (stable; verified read-only on the Phase 4 tree)
- **BSM.** `dlab.greeks.bsm.price(S, K, T, r, sigma, q=0.0, right="call", greeks=False, *, order=1)` (σ ≤ 1e-12 →
  forward-moneyness limits; T ≤ 1e-12 → payoff; S = 0 → limits; `extras["rho_b"]`), `bsm.greeks(...)`,
  `bsm.black76(F, K, T, r, sigma, right="call", greeks=False, *, order=1)`, `bsm.d1`, `bsm.d2`.
  `dlab.models.black_scholes.price(S, K, T, r, sigma, q=0.0, right="call", greeks=False, *, higher_order=False)`.
- **Engines.** `binomial.price(S, K, T, r, sigma, q=0.0, right="call", style="european", steps=501, method="crr",
  greeks=False)`; `finite_difference.price(S, K, T, r, sigma, q=0.0, right, style="european", n_space=None, n_time=None,
  scheme="crank_nicolson", rannacher=True, greeks=False)` (**one strike per call**); `merton.price(S, K, T, r, sigma,
  q=0.0, right="call", lam=0.5, mu_j=-0.05, delta=0.15, greeks=False)` (**always pass lam, mu_j, delta**; vector K only);
  `merton.price_mc(...)`; `heston.price(S, K, T, r, q=0.0, right="call", kappa, theta, xi, rho, v0, ...)` (**keywords;
  never u_max / n_nodes**); `monte_carlo.price(...)` (scalars; `stderr`); `approximations.price(...)` (BAW/BjS;
  `diagnostics["exercise_boundary"]` scalar). Private, same package only: `approximations._call_gate(r, q)`,
  `_call_band(r, q)`; `binomial._crr_params(T, r, q, sigma, steps)`, `_rollback`, `_chain`;
  `finite_difference._perpetual_boundary(K, r, q, sigma, right)`, `_solve`, `_chain`.
- **IV.** `dlab.vol.implied.implied_vol(price, S, K, T, r, q=0.0, right="call", *, return_info=False, tol=1e-12,
  max_iter=100)`: NOT R1 — unpack and reshape.
- **`dlab.core`.** `result` (`GreekVector`, `PricingResult`, `GREEK_UNITS`, `MEASURE_LABELS`, `validate_measure`,
  `VEGA_KINDS`); `daycount` (`year_fraction`, `busdays_between(start, end, holidays=(), *, weekmask="1111100",
  inclusive="end", allow_negative=False)`, `session_year_fraction`, `total_variance_match`, `DAYS_PER_YEAR`,
  `SESSIONS_PER_YEAR`); `curves` (`DiscountCurve.flat / from_discount_factors / from_zero_rates`, `.df`, `.fwd_df(t, T)`,
  `.zero`, `.times`, `.dfs`, `.negative_forward_segments`; `VarianceSpec.flat / piecewise / from_total`,
  `.total_variance(tau)`, `.sigma_equivalent(tau)`; `DividendSchedule(times, amounts, *, pay_times=None)`, `.pv(tau,
  curve)`, `.escrowed_spot(S, tau, curve)`; curve may be a `DiscountCurve` or a scalar rate); `snapshot.EMPTY`.
- **`dlab.data`.** `OptionChainSnapshot(asof, underlying, S, tau, K, right, bid, ask, *, r, q, mid=None, F=None,
  multiplier=100.0, style="european", diagnostics={})` with `.expiries`, `.forward()`, `.discount_factor()`,
  `.subset(rows)`, `.matched_pairs(...)`, `.parity_residuals(mask)`, `.parity_forward(mask=None, *,
  allow_american=False) -> ParityForwardFit`, `.filter_quotes(*, drop_missing, drop_zero_bid, drop_crossed,
  max_rel_spread=0.5, min_price=0.0, drop_mid_outside) -> QuoteFilterResult(snapshot, keep, flags, diagnostics)`;
  `PriceSeries(dates, values, name=None, measure="traded")`; `synthetic.bs_chain(S, r, q, sigma, taus, strikes, *,
  rel_spread=0.02, min_spread=0.0, noise=0.0, seed=DEFAULT_SEED, ...)` (σ may be a callable σ(K, τ));
  `synthetic.gbm_paths(S0, mu, sigma, n_steps, dt, n_paths, *, seed=DEFAULT_SEED, antithetic=False, measure="P") ->
  GBMPaths(times, paths, mu, sigma, dt, measure, diagnostics)`.
- **Attribution.** `dlab.attribution.variance.hedged_pnl_ledger(paths, *, K, T, r, q, sigma_implied, right="call",
  N=1.0, cost_rate=0.0, discount="fv") -> LedgerResult(pnl, accumulator, difference, mean, stderr, discount, measure,
  flags, units, diagnostics)`; duck-typed `paths` (.paths (n_paths, n+1) finite > 0, .times strictly increasing,
  .measure P label). N = +1 is a long option hedged; N = −1 the short-option hedger.
- **Greeks utilities.** `dlab.greeks.units.to_display(greeks, *, spot, quantity=1.0, multiplier=1.0,
  conventions=ConventionSet())`; `dlab.greeks.numerical.numerical_greeks(model, S, K, T, r, sigma, q=0.0, right="call",
  *, style=None, names=..., bumps=None, seed=..., model_kwargs=None, vega_kind=None)` (callable models allowed).
- **Exposure (wiring and the MFIV parity gate).** `dlab.exposure.quality.parity_quality(chain, *, k=1.0,
  floor_rel=1e-6, mask=None, forward="carry") -> ParityQuality` (`forward="chain"` uses `chain.forward()`; residual
  C − P − (S e^{−qτ} − K e^{−rτ}) for "carry"; American chains get status "american", never a breach; fields
  `residual, tol, status, breach, n_pairs, n_breach, max_abs`, per-expiry summaries, `diagnostics["call_idx"/"put_idx"]`).
- **`_util`.** `arrays.all_scalar`, `as_float_array`, `to_output`, `finalize`; `validate.check_right`, `check_style`,
  `check_lognormal_inputs`, `check_finite_or_nan`, `central_bump`; `rng.DEFAULT_SEED`, `make_rng(seed) -> (gen, info)`;
  `compat.trapezoid`, `require_extra`.
- **Tests.** `tests._helpers` (`assert_close(actual, expected, *, atol, rtol, label)`, `bonferroni_z(n_tests, alpha)`,
  `assert_mc_within(estimate, stderr, truth, *, n_tests, alpha, abs_floor, label)`, `loglog_slope(h, err)`,
  `independent_seeds(n, base=BASE_SEED)` → Generators); oracles `_p3_oracle`, `_p4_oracle`, `oracles/heston_lewis`.
- **Pinned — do not break:** `pricing/test_p2_engines_a2.py::test_r3_signature_default_seed_and_argument_order`
  (MC/Merton/Heston argument heads); `data/test_synthetic.py` no-default-drift tests; P4 battery `LIBRARY_ANCHORS`
  (`test_measures.py::test_mfiv_recovers_sigma_squared_in_bs_world`, `::test_bl_density_recovers_lognormal`,
  `::test_heston_eq27_transforms`); the legacy `rational_bounds_report` check-name strings and `len(checks_run) == 11`;
  `infra/test_repo_hygiene.py` facade list (lead edits); `infra/test_p3_imports.py` / `test_p4_imports.py` import order.

---

## 1. Lead wave 0 (gate G0)

### 1.1 `diagnostics` module → package (lead, first action after branching)
- `git mv src/dlab/diagnostics.py src/dlab/diagnostics/rational_bounds.py`, **body verbatim**. Fix only its relative
  imports (`from .._util...`).
- New `src/dlab/diagnostics/__init__.py`: module docstring and `from .rational_bounds import rational_bounds_report`;
  `__all__ = ["rational_bounds_report"]`. The battery names are added at G10. No module-level import of `dlab.models`.
- Proof at G0: the 16 tests of `tests/diagnostics/test_rational_bounds.py`, `test_models_and_statarb.py::
  test_rational_bounds_pass_for_bs_and_catch_violation`, `infra/test_traceability.py` (TR-BASE-09, TR-P1-06 dotted path
  `dlab.diagnostics.rational_bounds_report`) and the facade test pass unchanged on both venvs.
- The `measures.py` docstring reference stays valid (same dotted name).

### 1.2 New packages and test packages (lead)
- `src/dlab/varswaps/__init__.py`, `src/dlab/structural/__init__.py`: docstring and `__all__ = []` only (imports at G10).
- Test packages, each with an `__init__.py` **before any builder writes a test** (P4 lesson: a missing package
  `__init__` gives pytest "import file mismatch"): `tests/paths/`, `tests/measures/`, `tests/varswaps/`,
  `tests/merton73/`, `tests/exercise/`, `tests/structural/`. (`tests/diagnostics/`, `tests/viz/`, `tests/greeks/`,
  `tests/infra/` exist.) The root `tests/test_measures.py` is untouched; `tests/measures/` coexists with it.

### 1.3 Hygiene scans (lead)
- `tests/varswaps/test_varswaps_hygiene.py`: tokenize scan of `dlab/varswaps/*.py` except `conventions.py`: no NUMBER
  token equal to 1e4, 1e-4, 10000, 100, 0.01, 252 or 365 (signature defaults included), and no `/365`, `/252`, `*100`,
  `/100`, `*0.01`; no identifiers `gamma_usd`, `nansum`, `nanmean`; no module-level `matplotlib` / `pandas` import. Every
  frozen varswaps signature is consistent with it (`jump_bias(..., S=None, ...)`, §5.1; defaults otherwise come from
  `varswaps.conventions` names).
- `tests/structural/test_structural_hygiene.py`: the same scan over `dlab/structural/*.py` (all files).
- `tests/merton73/test_eq46_hygiene.py`: no NAME or attribute token `hyp1f1` or `hyperu`, and no NAME token containing
  `kummer` (case-insensitive), in the **code tokens** of `dlab/models/perpetuals.py` (reuse
  `tests/infra/test_repo_hygiene._code_only`, which drops comments and strings, so the docstring may explain why the
  Kummer form is banned).
- The global hygiene (`np.trapz`, `np.trapezoid`, `np.math`, matplotlib outside viz) already covers new files.

### 1.4 `src/dlab/tests/_p5_oracle.py` (lead) and `tests/infra/test_p5_oracle.py`
The independent golden source. It never imports `dlab` (except `dlab.tests._p3_oracle`, `_p4_oracle`,
`dlab.tests.oracles.heston_lewis`). Port from `<scratch>/p5_design/`:
- **BSM and strips** (`varswaps_mfiv_mc/oracle.py`): `bs`, `bs_vega`, CBOE `strip(K, C, P, F, T, r)` (largest K ≤ F,
  average at K0, one-sided end gaps), `log_contract_quad(otm_fn, F, T, r)`, `merton_series(...)`, `heston_lewis(...)`.
- **Contract math** (`g1_contract_math.py`): realized variance, notional/payoff/gap, MTM, basis.
- **MFIV diagnostics** (`g2b_diag.py`): true truncation and discretization split (quad over covered cells), the
  edge-consistent Richardson, the flat-edge wing integrals.
- **Hedging** (`g4_hedge.py`, `g5_logcontract.py`, `g11_hedge_err.py`): `E_gamma_S2` closed form, `expected_accumulator`,
  `continuous_accumulator` (quad), Hermite-quadrature exact log-contract rms, Derman-Kamal reference.
- **Paths** (`g6_paths.py`): bridge crossing probabilities, Reiner-Rubinstein DOC, ABM touch probability, BGK shift,
  GBM/Merton discrete-RV targets and cumulants.
- **Merton-73** (`merton73/g1_closed_forms.py`, `g2_lattices.py`, `g4_boundary_ie.py`, `g7_discrete_bracket.py`,
  `g8_eq46_ref.py`): generalized BSM (Φ and erfc forms), Eq. 52, generalized-root q-put, Eq. 46 via gammaincc plus the
  positive-integrand quad reference, Eq. 55 (image form) and Eq. 57, Eq. 62 with the S > S̄ branch, own American CRR with
  boundary capture (same tie margin and ME-26 gate rule as §7.4), escrowed CRR (node times t_i = i·dt; remaining
  dividends at node i are those with ex-date > t_i + 1e-15, so a node on an ex-date is ex-dividend; S̃ = S − PV of
  ex-dates in (0, T] discounted to the pay times; identical to §7.3), time-dependent-rate CRR, strike-schedule CRR, the
  Kim integral-equation boundary as a curve `kim_boundary(K, T, r, sigma, q, N) -> (tau, C)` (for same-τ comparisons),
  `bachelier(F, K, T, r, sigma_n, right)`, cancellation-free tail reference (quad of K·expm1(·)·φ).
- **BS-73** (`bs73/oracle.py`, `s1_structural.py`, `s2_warrants.py`, `s3_hedging.py`, critic `c4_illus.py`): structural
  E/D/discount/spread (direct sum, log1p spread), warrants by `brentq` on [0, S], the hedging-illustration revaluations
  (normative definition in §10, C8), an independent discrete-hedge ledger.
- Constants: every golden of Appendix A with its provenance and ERRATA ids.

Self-test (`infra/test_p5_oracle.py`):

| check | tolerance |
|---|---|
| `bs` vs `_p3_oracle.price` on a grid; Hull 10.450583572186 | 1e-13·S |
| Eq. 38 Φ form = Eq. 40 erfc form = BS (GV-ME-01) | 1e-12·max(S, K) |
| Eq. 46 gammaincc vs positive-integrand quad (S ∈ {0.5, 2, 3, 5, 20, 50, 100, 400, 1e4}) | 2e-12 relative |
| Eq. 46 solves its ODE: solve_bvp on u = ln S ∈ [0, ln 1e5], 4001 nodes, tol 1e-10, Robin BC (ME-20) | 1e-4·max(W, 1e-8·K), @slow if > 5 s |
| Eq. 55 = Reiner-Rubinstein at η = 0 (GV-ME-10 cases 1, 3) | 1e-10 relative |
| Eq. 52: G(C*) = K − C*; one-sided slope at C*⁺ (h 1e-5) | 1e-12·K; within 1e-5 of −1 |
| q-put at q = 0 = Eq. 52 | 1e-14 relative |
| own CRR-5000 American put at 100 y | 23.204934 (rtol 1e-6) |
| `strip` on arange(50, 200, 5) | 0.04085333182286 (rtol 1e-12) |
| `log_contract_quad` on BS (G11) | 0.04 (atol 1e-12) |
| `expected_accumulator` closed form vs its quad version, 5 cases (G28) | 1e-12 relative |
| warrant brentq m = n (BS-01) | 1.0842899487 (rtol 1e-10) |
| Kim boundary T = 1 (q 0), non-slow N = 1000 (0.6 s measured) | C(1) 69.1241, C(.5) 74.0886, C(.1) 84.2028 (atol 2e-3) |
| Kim boundary N = 2000 (2.1–5.2 s measured; @slow) | C(1) 69.1241, C(.5) 74.0887, C(.1) 84.2030; q 2%: 65.8975, 71.4595 (atol 2e-3) |
| the oracle never imports `dlab` beyond the listed oracles (AST scan) | exact |

### 1.5 ERRATA §0.4 entries and counts; `docs/runbooks/phase5_data_gated.md` [N]
The runbook has four sections: (1) CBOE VIX white-paper worked example (fetch the current paper; fixture layout;
tolerance proposal); (2) Algorithm E on a fund's own chain (DO.C19); (3) running the bounds battery on real chain
snapshots; (4) the ERRATA id map published at G0 (§0.4). Each data section names the skipped test that becomes live
when data arrives.

### 1.6 bsm σ = 0 warning fix (lead, G0; moved from B8 in Revision 2)
The §9.2 defect fix and its regression test `tests/greeks/test_bsm_sigma0_warning.py` land at G0, before any builder
starts, because B2 (truncation quad), B4 (ledger), B5 (`price_generalized`) and B8 all call `greeks.bsm`. Regression
test first on the unmodified code, then the one-line fix, then the full `tests/greeks/*` and pricing suites on both venvs.
It is the only edit to `greeks/bsm.py` in Phase 5.

---

## 2. `dlab.models.paths` (B1; gate G1)
Sources: SPEC_DERIVATIVES_LAB §3.3, §3.6, §6.3, §6.6; plan §2.2, §4 Phase 5 bullet 1, §5.3; catalog MS.C08, MS.C10,
MS.C18, VS.C09, VS.C10, VS.C12, ME.C16, BA.C12 (engine part); ERRATA MS-04, MS-05 (P7), MS-10, MS-17, VS-06, VS-15,
ME-03, ME-21; conventions §5, §7; owner decision R3.

```
PATH_MODELS = ("gbm", "abm", "merton")
BARRIER_SIDES = ("down", "up")
DEFAULT_BATCH_CELLS = 2**22          # default batch paths = max(2, DEFAULT_BATCH_CELLS // (n_steps + 1)), rounded DOWN
                                     # to an even number under antithetic sampling (2**22 // 127 = 33025 is odd)

@dataclass(frozen=True, kw_only=True)
class BarrierSpec:
    level: float          # H(0); > 0 for gbm/merton; finite for abm
    side: str             # "down": knocked when the path is at or below H(t); "up": at or above
    growth: float = 0.0   # gbm/merton: H(t) = level·e^{growth·t} (log-linear); abm: H(t) = level + growth·t (linear)
    bridge: bool = True   # True: Brownian-bridge continuous monitoring; False: discrete (grid dates only)

@dataclass(frozen=True, kw_only=True, eq=False)
class BarrierPaths:
    survival_weight: np.ndarray   # (n_paths,) bridge: Π_k (1 − p_k) (0 if any grid point is on the knocked side);
                                  #            discrete: 1 − hit
    hit: np.ndarray               # (n_paths,) bool. bridge: sampled with the bridge uniforms (U_k < p_k for some k, or a
                                  #            grid hit); discrete: any grid point (incl. t0) on the knocked side
    spec: BarrierSpec
    approximate: bool             # True only for model="merton" with bridge=True

@dataclass(frozen=True, kw_only=True, eq=False)
class SimulatedPaths:             # duck-compatible with data.synthetic.GBMPaths and hedged_pnl_ledger
    times: np.ndarray             # (n_steps + 1,), times[0] = 0, times = dt·arange(n_steps + 1), years
    paths: np.ndarray             # (n_paths, n_steps + 1), column 0 = S0 (or X0 for abm); read-only
    model: str; mu: float; sigma: float; dt: float
    lam: float; mu_j: float; delta: float        # NaN unless model == "merton"
    measure: str
    barrier: BarrierPaths | None = None
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]               # seed, seed_drawn, scheme, antithetic, batch_size, n_batches,
                                                 # streams ("root:diffusion", "spawn0:poisson", "spawn1:jump_normal",
                                                 # "spawn2:bridge_uniform"), drift text, flags
    def log_returns(self) -> np.ndarray          # (n_paths, n_steps); gbm/merton only (abm raises: use increments())
    def increments(self) -> np.ndarray           # np.diff(paths, axis=1)
    def running_max(self) -> np.ndarray          # (n_paths, n_steps + 1) discrete running extremes (no bridge)
    def running_min(self) -> np.ndarray
    def as_price_series(self, i, *, start, step) -> PriceSeries   # as GBMPaths; gbm/merton only

@dataclass(frozen=True, kw_only=True, eq=False)
class PathEstimate:
    mean: float; stderr: float
    n_paths: int; n_samples: int                 # n_samples = pairs under antithetic sampling
    measure: str; units: Mapping[str, str]; diagnostics: Mapping[str, Any]

def simulate_paths(S0, T, n_steps, n_paths, *, model="gbm", mu, sigma, lam=None, mu_j=None, delta=None,
                   barrier: BarrierSpec | None = None, antithetic=False, seed=DEFAULT_SEED, measure="P",
                   r=None, q=None, batch_size=None) -> SimulatedPaths
    # batch_size None → temporaries are still chunked at the DEFAULT_BATCH_CELLS batch (the output array is the only
    # full-size allocation; unchunked temporaries peak at ≈ 5× the output: GBM 1e5×252 202 MB → 1.0 GB); any batch_size
    # gives the same paths (V3). r, q: required with a Q label (V2), recorded otherwise.

def path_expectation(payoff, S0, T, n_steps, n_paths, *, model="gbm", mu, sigma, lam=None, mu_j=None, delta=None,
                     barrier=None, antithetic=False, discount=1.0, seed=DEFAULT_SEED, measure="P",
                     r=None, q=None, batch_size=None) -> PathEstimate
    # payoff(batch: SimulatedPaths) -> (b,) array, evaluated batch by batch (paths never all stored); estimate of
    # E[discount·payoff]; Chan/Welford merge across batches

def knock_out_call_mc(S, K, T, r, sigma, q=0.0, *, H, side="down", growth=0.0, n_steps, n_paths, bridge=True,
                      estimator="weighted", antithetic=False, seed=DEFAULT_SEED, batch_size=None) -> PricingResult
    # GBM with mu = r − q, measure "Q"; payoff e^{−rT}·max(S_T − K, 0)·w, w = survival_weight ("weighted") or
    # 1 − hit ("sampled"); stderr from path_expectation; scalars only
```

**Equations (exact transitions on the grid; dt = T/n_steps).**
- GBM: `incr = (mu − 0.5σ²)dt + σ√dt·z`; `paths = S0·exp(concat(0, cumsum(incr)))` — the same arithmetic as
  `data.synthetic.gbm_paths`, so equal draws give equal paths. E[S_t] = S0 e^{μt}; Var ln S_t = σ²t;
  E[Σx_k²]/T = σ² + (μ − σ²/2)²Δt.
- ABM: X_{k+1} = X_k + μΔt + σ√Δt·Z_k; X_T ~ N(X0 + μT, σ²T). Touch probability (up barrier c, X0 < c):
  P = 1 − Φ((c − X0 − μT)/(σ√T)) + e^{2μ(c−X0)/σ²}Φ((−(c−X0) − μT)/(σ√T)).
- Merton: m = e^{μ_J + δ²/2} (inline; `paths` imports nothing from `merton`). incr = (μ − σ²/2 − λ(m−1))Δt + σ√Δt·Z +
  P_k·μ_J + √P_k·δ·Z′, P_k ~ Poisson(λΔt). E[S_t] = S0 e^{μt}. With c = μ − σ²/2 − λ(m−1) + λμ_J:
  E[Σx²]/T = σ² + λ(μ_J² + δ²) + c²Δt; Var ln S_T = σ²T + λT(μ_J² + δ²); κ3 = λT(μ_J³ + 3μ_Jδ²).
- Bridge crossing per step: gbm/merton y_k = ln(S_k/H(t_k)) (down) or ln(H(t_k)/S_k) (up); abm y_k = X_k − H(t_k) (down)
  or H(t_k) − X_k (up). If y_k ≤ 0 or y_{k+1} ≤ 0 then p_k = 1; else p_k = exp(−2·y_k·y_{k+1}/(σ²Δt)) (σ = 0 → p_k = 0).
  survival_weight = exp(Σ log1p(−p_k)) (0 when any p_k = 1). Exact for any n_steps because the barrier is (log-)linear in t.
- Streaming estimator (Chan merge): n = n_a + n_b, δ = m_b − m_a, m = m_a + δ·n_b/n, M2 = M2_a + M2_b + δ²n_a n_b/n,
  SE = √(M2/(n−1)/n). Antithetic: samples are pair averages; SE = sd(pair averages)/√(n/2) (bug #5 stays fixed).

**Input policy.** ValueError naming the argument for: S0 ≤ 0 (gbm/merton) or non-finite; T ≤ 0; σ < 0; λ < 0; δ < 0;
±inf or NaN in any parameter; non-integer or < 1 `n_steps` / `n_paths`; odd `n_paths` with `antithetic`; `mu=None`;
Merton parameters missing for `"merton"` or given for another model; unknown `model` / `side` / `estimator`; invalid
`measure`; a Q label without `r` and `q`, or with |mu − (r − q)| > 1e-15·max(1, |r − q|) (V2); any array parameter
(scalars only); `batch_size` non-integer or < 1 (or odd under antithetic); `barrier.level ≤ 0` for gbm/merton. A barrier with bridge on a merton path sets `approximate=True` and flag
`bridge_approximate_with_jumps`. Scheme names: `exact_log_euler` (gbm), `exact_abm`, `exact_merton_grid`.

**Acceptance (tests/paths/).** Independent seeds per cell (`independent_seeds`), Bonferroni z over the cells of each test.

| test | golden | tolerance |
|---|---|---|
| GBM moments: S0 100, μ .08, σ .3, t 2 (1e5 paths) | E[S_t] 117.3510871; Var ln S_t 0.18 | z ≤ z_B |
| GBM discrete RV: σ .2, μ .05, T 1, n 252 | E[Σx²]/T 0.0400035714 | z ≤ z_B (1e5 paths) |
| ABM terminal mean/var; touch, X0 0, σ_N 1, T 1, c 1, n 16, bridge-weighted, 2e5 paths | 0.31731051 (μ 0); 0.41834564 (μ .3) | z ≤ z_B(2); discrete ≈ 0.257 / 0.353 must be > 10 SE below |
| Merton discrete RV: S0 100, T .5, n 126, σ .2, λ .5, μ_J −.05, δ .15, μ 0 (1e5 paths; heavy tails) | 0.0525026816 (r .03, q .01: 0.0525001426; n 6: 0.0525563142) | z ≤ z_B |
| Merton martingale and log moments (same) | E[S_T] = S0 e^{μT}; Var ln S_T 0.02625; κ3 sign negative (−8.75e-4) | z ≤ z_B; sign only for κ3 |
| Merton European call from paths vs `merton.price` (T2) | 6.285379 (ATM, above params, r = q = 0) | z ≤ z_B |
| MS-04: S = K = 100, T 1, r .02, σ .2, λ 1, μ_J 0, δ .3 | 14.500570 (BS 8.916037) | z ≤ z_B |
| MS-17 δ = 0: S = K = 100, T 1, r .03, σ .2, λ 1, μ_J −.1 | 10.290031, not BS 9.413403 | z ≤ z_B; \|MC − BS\| > 10 SE |
| Bridge DOC (`knock_out_call_mc`): S = K = 100, H 90, T 1, r .05, q .02, σ .25, n 12, 2e5 paths | 8.13881055 (vanilla 11.12376193) | weighted and sampled z ≤ z_B(2) |
| Discrete monitoring, same, n 12 | ≈ 9.579 ± 0.039; BGK 9.574008 ([H]) | ≫ continuous (> 10 SE); within 1% of BGK, informational |
| ME-18 lattice (`tests/paths/test_barrier_harness.py`): Eq. 55 cases GV-ME-10 (5 cases, incl. δ̄ < 0) × n_steps {1, 4}, barrier level = bK e^{−ηT}, growth η, 2e5 paths | `_p5_oracle` Eq. 55 constants | z ≤ z_B(10); the 1e6-path × {1, 4, 16} version (z_B(15)) is @slow |
| Batch invariance (T0): same seed, `batch_size` ∈ {None, 1000, 4096}, gbm and merton, with and without antithetic and bridge | paths equal; PathEstimate mean/SE equal | paths rtol 1e-15 (atol 0); mean/SE rtol 1e-12 |
| Replay: `seed=None`, then `seed=diagnostics["seed"]` | identical | rtol 1e-15 |
| Wiring: `simulate_paths(model="gbm", dt = T/n)` vs `data.synthetic.gbm_paths(S0, mu, sigma, n, T/n, n_paths, seed=s, antithetic=a)` | equal paths and times | rtol 1e-15 (`test_wiring_*`) |
| Wiring: `hedged_pnl_ledger` accepts a P-labelled `SimulatedPaths` (gbm, merton) | runs | exact (the ledger does not check the model; ABM refusal is tested on the varswaps wrappers, §5.2) |
| Wiring (after G5): `knock_out_call_mc` with growth η vs `barriers.down_and_out_call` | as Eq. 55 | z ≤ z_B |
| Labels: P default; Q and Q-model:merton accepted with r, q and mu = r − q; Q without r/q, or mu ≠ r − q, raises; invalid label raises; every numeric field has a units entry | — | exact |
| Antithetic default batch: n_steps 126 (2**22 // 127 odd) runs with antithetic and batch_size None | batch even; equals batch_size 1000 | rtol 1e-15 |

Runtime (critic, measured): Merton 1e5 × 126 ≈ 0.8 s (peak 335 MB chunked vs 707 MB unchunked); GBM 1e5 × 252 1.0 GB
peak unchunked; 2e5 × 12 bridge < 1 s. Tests at ≥ 1e5 × 252 use `path_expectation`, never a stored path array.
Report timings; mark > 5 s `slow`.

---

## 3. `dlab.measures` MFIV extension and Algorithm E (B2; gate G2)
Sources: SPEC_heston_pq_box_rates §6 A7, §7 item 7, §9; SPEC_variance_swaps §3.3–§3.4, §6.3, §9; plan §1.5, §2.4, §4
Phase 5 bullet 2; catalog HP.C10, VS.C04, VS.C05, VS.C06, DO.C19; ERRATA VS-02, VS-03, VS-10, VS-13, VS-14, VS-16,
VS-18, VS-23, HP-09, HP-20, ME-15; conventions §4.

**Import rule.** `measures` is imported by `dlab/__init__` before `greeks` and `models`: it imports `dlab.vol.implied`,
`dlab.greeks.bsm`, `dlab.data.schemas` and `dlab.exposure.quality` (parity gate) **inside** the functions that need
them, never at module level.

### 3.1 API
```
WING_POLICIES = ("none", "flat_edge_vol")
FORWARD_SOURCES = ("snapshot", "parity")          # or a float (single-expiry calls only)
MFIV_STATUS = ("ok", "forward_not_bracketed", "too_few_strikes", "nan_in_strip", "no_quotes", "parity_breach")
PARITY_GATES = ("flag", "drop", "raise")

@dataclass(frozen=True, kw_only=True, eq=False)
class MFIVResult:
    implied_variance: float        # strip_variance (+ wing add-on if extrapolated); decimal per year of T
    implied_vol: float             # sqrt(max(implied_variance, 0))
    strip_variance: float          # Σ c_i − atm_correction (always model-free)
    T: float; F: float; DF: float; K0: float
    forward_source: str            # "S_exp_carry" | "supplied" | "snapshot" | "parity" | "float"
    strikes: np.ndarray            # strikes used (ascending)
    otm_price: np.ndarray          # Q(K_i): put below K0, call above, ½(C + P) at K0 (PV prices)
    otm_right: np.ndarray          # "put" | "call" | "avg"
    dK: np.ndarray                 # central spacing; full one-sided gap at both ends
    contributions: np.ndarray      # c_i = (2/T)·ΔK_i·Q_i/(K_i²·DF)
    atm_correction: float          # (1/T)(F/K0 − 1)²
    put_wing_total: float; call_wing_total: float; k0_contribution: float
    edge_share_lo: float; edge_share_hi: float     # c_0/Σc, c_n/Σc
    truncation_estimate: float     # ≤ 0 (signed error of the strip); NaN + reason if an edge IV fails
    discretization_estimate: float # signed; NaN + reason
    wing_extrapolation: str
    coverage_lo: float; coverage_hi: float          # K_min/F, K_max/F
    n_strikes: int
    measures: Mapping[str, tuple[str, ...]]          # §0.5
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]                   # reasons, edge IVs and codes, flags (puts_from_parity,
                                                     # nonuniform_grid, k0_one_sided, edge_iv_low_vega,
                                                     # edge_price_at_bound), filter counts, CBOE truncation counts,
                                                     # parity gate (n_pairs, n_breach, n_dropped, max_abs, status_counts)

def mfiv_from_prices(K, call_prices, put_prices=None, *, T, F, DF, wing_extrapolation="none") -> MFIVResult
    # F and DF exogenous and required (VS-18); puts synthesized by parity P = C − DF·(F − K) if None (flag
    # puts_from_parity). Docstring hazard (ERRATA VS-10): parity-synthesized low-strike puts amplify call-price noise by
    # 1/K² in the strip (a Heston CF-priced chain gave MFIV 0.488 with K < 20); pass puts priced directly when you can.

def model_free_implied_variance(K, call_prices, S, T, r, q=0.0, put_prices=None, *, F=None, DF=None,
                                wing_extrapolation="none") -> dict
    # LEGACY (positional signature unchanged). F None → F = S·e^{−qT}/e^{−rT} computed exactly as today; DF None →
    # e^{−rT}; puts None → C − S·e^{−qT} + K·e^{−rT} exactly as today (F given: C − DF·(F − K)). Delegates to
    # mfiv_from_prices. Returns the legacy keys (implied_variance [float], implied_vol, measure ["Q-model-free" or
    # "Q-model:bs_flat_edge"], forward, K0, coverage_lo, coverage_hi, n_strikes, note [corrected text]) plus the new
    # key "result" (the MFIVResult).

@dataclass(frozen=True, kw_only=True, eq=False)
class MFIVTermStructure:
    tau: np.ndarray                    # expiries (ascending)
    implied_variance: np.ndarray       # NaN where status != "ok"
    total_variance: np.ndarray         # implied_variance·tau
    status: np.ndarray                 # MFIV_STATUS codes
    results: tuple[MFIVResult | None, ...]
    measures: Mapping[str, tuple[str, ...]]; units: Mapping[str, str]; diagnostics: Mapping[str, Any]

def mfiv_term_structure(snapshot, *, taus=None, forward="snapshot", filters=None, zero_bid_stop=2,
                        wing_extrapolation="none", allow_american=False, parity_gate="flag", parity_k=1.0,
                        max_rel_spread=None) -> MFIVTermStructure
    # taus None → every expiry of the snapshot; filters: kwargs for filter_quotes; drop_zero_bid and max_rel_spread are
    # forced (False, None) there and passing either inside `filters` raises ValueError naming it (use the zero-bid walk
    # and the keyword max_rel_spread, which applies to bid > 0 rows only, after the walk; §3.3)

def interpolate_total_variance(term: MFIVTermStructure, tau_target) -> float
    # σ²_t τ_t = w1 σ1² τ1 + w2 σ2² τ2, w1 = (τ2 − τ_t)/(τ2 − τ1); outside [τ_min, τ_max] raises; returns σ²_t

@dataclass(frozen=True, kw_only=True)
class QuadratureVariance:
    variance: float; abserr: float; measure: str; units: Mapping[str, str]; diagnostics: Mapping[str, Any]

def log_contract_variance(otm_price, *, F, T, DF, measure, epsabs=1e-14, epsrel=1e-12) -> QuadratureVariance
    # (2/(T·DF))[∫_0^F P(K)/K² dK + ∫_F^∞ C(K)/K² dK] by scipy quad; otm_price(K) returns the PV OTM price; measure is
    # the caller's Q label (validated). Continuous-QV target (VS-02). Market-quote smiles wait for vol.surface (P7).

@dataclass(frozen=True, kw_only=True, eq=False)
class AlgorithmEResult:
    strikes: np.ndarray; q_density: np.ndarray; bl_mass: float; bl_mean: float; forward: float
    mfiv: MFIVResult
    x: np.ndarray; p_density: np.ndarray; fear_ratio: np.ndarray; sdf: np.ndarray
    measures: Mapping[str, tuple[str, ...]]; units: Mapping[str, str]; diagnostics: Mapping[str, Any]

def algorithm_e(K, call_prices, *, S, T, r, q=0.0, mu_p, sigma_p, put_prices=None, F=None) -> AlgorithmEResult
    # DO.C19 glue on one expiry: q_density_from_calls → mfiv_from_prices → p_density_lognormal(μ_p, σ_p) at the BL
    # strikes → fear_ratio (with sdf). μ_p, σ_p are user-supplied P-forecast inputs (no default); p_density is labelled
    # "P-forecast:lognormal" (§0.5).
```

### 3.2 Strip core (normative)
- K strictly ascending, finite, > 0, ≥ 5 strikes; T > 0; F > 0; DF > 0 (all finite); else ValueError naming the argument.
- **Bracketing (regression test first):** `K[0] ≤ F ≤ K[-1]` else ValueError "forward F=… is not bracketed by the strike
  grid [K_min, K_max]". K0 = largest strike ≤ F. Q(K0) = ½(C + P).
- ΔK_i = (K_{i+1} − K_{i−1})/2 inside; ΔK_0 = K_1 − K_0; ΔK_n = K_n − K_{n−1}.
- σ²_strip = Σ c_i − (1/T)(F/K0 − 1)², c_i = (2/T)·ΔK_i·Q_i/(K_i²·DF). A NaN price gives NaN with status
  `nan_in_strip` (array path: NaN result plus reason, no raise).
- **Truncation estimate (flat edge IV, [H], label `"Q-model:bs_flat_edge"`).** σ_lo, σ_hi = Black implied vols of the edge
  OTM prices (inverted with `implied_vol(price, S=F·DF, K, T, r=−ln DF/T, q=0)`); covered cells end at
  K_lo = K_0 − ΔK_0/2 and K_hi = K_n + ΔK_n/2; truncation_estimate = −(2/(T·DF))[∫_0^{K_lo} P_BS(K; σ_lo)/K² dK +
  ∫_{K_hi}^∞ C_BS(K; σ_hi)/K² dK] (quad on `bsm` prices, epsabs 1e-16; K_lo ≤ 0 is handled by integrating from 0⁺).
  Edge IV codes (V6): `ok` → use σ; `low_vega` → use the returned σ (it reproduces the edge price to 1e-12·S) and set
  flag `edge_iv_low_vega`; `at_lower_bound` (an OTM edge price of 0) → that wing is 0 with flag `edge_price_at_bound`.
  Any NaN code (`below_lower_bound`, `above_upper_bound`, `near_upper_bound`, `no_convergence`, `nan_input`, `overflow`)
  gives NaN plus `diagnostics["truncation_reason"]` naming the edge and the code.
- **Discretization estimate (edge-consistent Richardson, [X]).** Ko = K if len(K) is odd; for even len(K),
  Ko = K[:-1] if F ≤ K[-2], else K[1:] (dropping the last strike must not remove the only strike ≥ F); if Ko does not
  bracket F the estimate is NaN with reason `subgrid_not_bracketed` (never the §3.2 bracketing ValueError). σ²_h = strip on Ko,
  σ²_2h = strip on Ko[::2] (shared endpoints); extra = (2/(T·DF))·[Q(Ko_0)·(h_0/2)/Ko_0² + Q(Ko_n)·(h_n/2)/Ko_n²] with
  h_0, h_n the fine spacings at each edge; estimate = [(σ²_2h − extra) − σ²_h]/3. Fewer than 5 sub-grid strikes → NaN
  with reason `subgrid_too_small`. Non-uniform spacing (max/min spacing ratio > 1 + 1e-9) → computed and flagged
  `nonuniform_grid` (heuristic). The raw Richardson without `extra` must not be used (it mixes in truncation).
- `wing_extrapolation="flat_edge_vol"`: implied_variance = strip_variance − truncation_estimate, relabelled (§0.5).

### 3.3 Chain path (`mfiv_term_structure`; normative order, V7)
1. `snapshot.style == "american"` raises ValueError unless `allow_american=True` (then flag
   `american_quotes_european_strip`).
2. `filter_quotes(drop_zero_bid=False, max_rel_spread=None, **filters)`: the missing, crossed and mid-outside rules (and
   `min_price` if the caller sets it); counts kept. The spread rule is **off** here (it removes every zero-bid row,
   V7).
3. **Parity gate** per expiry on the step-2 survivors: `dlab.exposure.quality.parity_quality(filtered_snapshot,
   mask=<expiry rows>, forward="chain", k=parity_k, floor_rel=1e-6)` (lazy import inside the function; the residual uses
   the snapshot forward, supplied F else S e^{(r−q)τ}, whatever the MFIV `forward` source; its VS-18 warning is passed
   through). Diagnostics per expiry: `parity_n_pairs`, `parity_n_breach`, `parity_max_abs`, `parity_status_counts`.
   `parity_gate="flag"`: report only. `"drop"`: remove both legs at every breaching strike before step 5
   (`parity_n_dropped`). `"raise"`: an expiry with any breach gets status `parity_breach` (NaN in a term structure;
   `fair_strike_from_chain` raises naming the status). American snapshots (allowed) are never breaches (parity is only
   a bracket there): flag `parity_gate_not_applicable_american`.
4. Per expiry: forward F = `snapshot.forward()` for the expiry's rows (`"snapshot"`), the OLS parity fit
   (`"parity"`, `snapshot.parity_forward(mask=keep).forward_for(tau)`; fit status ≠ ok → NaN status), or the float.
   DF = `snapshot.discount_factor()` (flat r); the parity DF is reported in diagnostics only.
5. K0 from the surviving strikes; OTM side per strike (puts below K0, calls above, both at K0; `k0_one_sided` flag and
   the available mid if one side is missing).
6. **CBOE zero-bid rule:** moving outward from K0 on each wing over the OTM quotes in strike order, exclude zero-bid
   strikes; after `zero_bid_stop` (default 2) consecutive zero bids, exclude everything further out. Counts per wing in
   diagnostics (`n_zero_bid_excluded`, `n_truncated_beyond_stop`).
7. Optional relative-spread filter (`max_rel_spread`, default None = off) on the surviving rows with bid > 0 only
   (`n_wide_spread_excluded`).
8. Strip on the survivors (§3.2).
A failing expiry (not bracketed, < 5 strikes, no quotes, parity_breach under `"raise"`) is NaN with its status; the call
does not raise. Open interest is not filtered: `OptionChainSnapshot` has no OI field (VS.C06 "min OI" → §13, §14 #34).

### 3.4 Acceptance (tests/measures/)
Market "G11": BS S 100, T .5, r .05, q .02, σ .2 (F = 101.511306461572). Oracle = `_p5_oracle.strip` / quad.

| test | golden | tolerance |
|---|---|---|
| **Regression first:** arange(110, 300, 1) on G11 (no strike ≤ F) | pre-P5 −0.003215 with K0 110; now ValueError naming F | exact |
| Legacy default unchanged: arange(20, 400, .5) | full-precision pre-P5 float 0.04000809058926204, captured by B2 from the unmodified code before the edit (Measured, regression pin); the legacy test's 5e-5 bound | rtol 1e-15 vs the pinned float (same inputs); the oracle strip fed the same dlab call array also rtol 1e-15; oracle strip with its own BS prices rtol 1e-13 (cross-implementation: 1.04e-15 measured, 3.8e-14 on arange(1,1000,.1)) |
| F passed = S e^{(r−q)T} gives the default result | — | rtol 1e-14 |
| Strip goldens (G12) | arange(20,400,.5) 0.04000809; arange(50,200,5) 0.04085333; arange(85,116,1) 0.03502052 (r = q = 0: 0.03525065); arange(85,116,.5) 0.03501739; arange(1,1000,.1) 0.04000032 | rtol 1e-10 vs oracle |
| Label and types | measure "Q-model-free"; implied_variance is `float` | exact |
| Contributions identity | Σc − atm_correction = strip_variance | rtol 1e-14 |
| Monotonicity at fixed F (G18): arange(50,200,2.5), put@80 + 0.01 | Δσ² = 1.602055e-5 = (2/T)e^{rT}·2.5/80²·0.01 | rtol 1e-9 |
| Truncation estimate, flat (G17): arange(85,116,1) | true −5.017e-3; estimate equals it | rtol 1e-6 |
| Edge IV `low_vega` (V6): arange(20,400,.5) on G11 with `wing_extrapolation="flat_edge_vol"` | both edge codes `low_vega` (put 4.1e-31, call 4.8e-22), flag `edge_iv_low_vega`; truncation_estimate finite (≈ −6.6e-26); implied_variance = strip_variance | atol 1e-12; label "Q-model:bs_flat_edge" |
| Edge IV NaN code: an edge price above its upper bound | truncation_estimate NaN with `truncation_reason` naming edge and code; strip unaffected | exact |
| Truncation estimate, skew σ(K) = clip(.2 − .15 ln(K/F), .08, .8), same grid | true −6.124e-3, estimate −5.373e-3 | sign and order of magnitude only ([H], documented underestimate) |
| Discretization estimate (G17) | [50,200) ΔK 5: true +8.533e-4 vs +8.554e-4; [60,160) ΔK 2: +1.328e-4 vs +1.372e-4; [20,400) ΔK .5: +8.091e-6 vs +8.248e-6 | within 5% of the true value (oracle split) |
| Discretization, narrow [85,116) ΔK 1 | true +3.743e-5 vs estimate +2.33e-5 (raw Richardson +1.636e-4 is wrong) | same sign, within a factor 2; raw value never reported |
| Discretization, even-length grid with F in the last cell: arange(85, 103, 1) on G11 (18 strikes; F 101.511 > K[-2] = 101) | Ko = K[1:] used; finite estimate; never the bracketing ValueError | exact |
| Discretization order (G13): fixed [50,200), ΔK 5/2.5/1/.5/.25; quantity = strip − σ² (it contains the fixed −2.6e-9 truncation term of [50,200)) | +8.533e-4 / +2.100e-4 / +3.283e-5 / +8.088e-6 / +2.020e-6 (bias HIGH; the oracle's pure discretization split is 8.5333e-4 / 2.1004e-4 / 3.2834e-5 / 8.0906e-6 / 2.0227e-6) | `loglog_slope` 2 ± 0.15 (either series) |
| Truncation convergence: ΔK .5 fixed, range widening around F on flat BS | quantity = `MFIVResult.truncation_estimate` (equivalently the oracle's true truncation component, covered-cells quad − full quad), **not** strip − σ² (which turns positive once \|truncation\| < the +8.09e-6 discretization bias) | < 0 and → 0 monotonically |
| Heston cross-check (HP-09: κ 2, θ .04, ξ .6, ρ −.7, v0 .06, τ .5, r .03, q 0, S 100, ΔK .5; `dlab.models.heston.price` inputs; **puts priced directly with `heston.price(right="put")`, never by parity**, VS-10) | E[∫v]/τ = 0.0526424112; MFIV − E: [10,600] +8.087e-6; [50,200] −3.218e-4 | [10,600]: atol 2e-5; [50,200]: rtol 5% (@slow if > 5 s) |
| VS-10 (κ 2, θ = v0 .04, ξ .8, ρ 0, T 1, r = q = 0, arange(20,400,.5); puts priced directly) | strip 0.0399970 (√ 0.19999) vs ATM IV 0.17482 | strip atol 1e-5 vs 0.04; strip vol > ATM IV + 0.02 |
| `log_contract_variance` on BS (G11) | 0.04000000000000 | atol 1e-10 |
| `log_contract_variance` on Merton (λ .5, μ_J −.05, δ .15, σ .2, T .5) | σ² + 2λ(m − 1 − μ_J) = 0.051991177 | atol 1e-10 |
| Chain identity: `bs_chain` (no noise) on [50,200) ΔK 2.5, one expiry | equals `mfiv_from_prices` on the same mids | rtol 1e-14 |
| CBOE rule: hand-built chain with zero bids at known strikes (single zero, then two consecutive), each zero-bid row with ask > 0 (so it would trip `filter_quotes`' default wide_spread rule), plus a far-wing bid 0.05 / ask 0.10 quote inside the walk | drops exactly the zero-bid strikes and everything past the stop; the 0.05/0.10 quote survives (default `max_rel_spread=None`) and is dropped only with `max_rel_spread=0.5`; counts in diagnostics | exact |
| `filters` containing `drop_zero_bid` or `max_rel_spread` | ValueError naming it | exact |
| Parity gate: `bs_chain` (no noise) with one corrupted call mid (+0.50 at one strike), `parity_gate` "flag" / "drop" / "raise" | flag: n_breach 1, strip uses the corrupted quote; drop: that strike excluded (n_dropped 1), result equals `mfiv_from_prices` without it; raise: status `parity_breach`, NaN in the term structure, `fair_strike_from_chain` raises | rtol 1e-14 / exact |
| Parity gate wiring: per-expiry breach counts equal `exposure.quality.parity_quality` on the same rows | — | exact (`test_wiring_*`) |
| Term structure flat BS (τ .25, .5, 1) | each expiry within its discretization/truncation tolerance of σ²; interpolation at τ .75 equals the linear total-variance interpolation of the two strip values | rtol 1e-14 (interpolation identity) |
| Interpolation outside [τ_min, τ_max] | ValueError | exact |
| American snapshot | ValueError; with allow_american flag present | exact |
| Algorithm E (G33): P4 mock S0 745.38, r .042, q .0118, T 1, K = arange(0.05·S0, 3·S0, 1), flat .16, μ_p .08, σ_p .16 | BL mass 1.00000000; mean 768.233832 (F 768.2338319210); MFIV 0.02560028 | mass atol 1e-6; mean 1e-6·F; MFIV rtol 1e-8 |
| Algorithm E, mock skew (.16, .55, .09; F frozen) | MFIV 0.02661798 (vol 0.163150) | rtol 1e-8 |
| CBOE worked example (data-gated) | — | `pytest.skip` citing the runbook (§1.5) |

---

## 4. `dlab.varswaps` conventions, notional, realized, fair strike, MTM (B3; gate G3)
Sources: SPEC_variance_swaps §3.0–§3.6, §5, §6.1–§6.4, §9, §10; plan §4 Phase 5 bullet 3; catalog VS.C01–VS.C04,
VS.C07, VS.C13 (flag only); ERRATA VS-01, VS-04, VS-05, VS-12, VS-13, VS-22, VS1, VS2, VS14 (verified correct).

### 4.1 `varswaps/conventions.py` (the only place the unit factors live)
```
VAR_POINTS_PER_UNIT = 1e4            # var pts per 1.00 decimal variance
VOL_POINTS_PER_UNIT = 100.0          # vol pts per 1.00 decimal vol
DEFAULT_ANNUALIZATION = 252
CAP_MULTIPLE = 2.5                   # cap level (2.5·K)² var pts (VS14 verified)
UNITS: Mapping[str, str]             # var_pts, vol_pts, usd, notional_vega, notional_variance, var_vega, vol_vega_raw, ...

def to_var_points(var_decimal); def from_var_points(var_pts)            # R1
def to_vol_points(vol_decimal); def from_vol_points(vol_pts)            # R1
def expected_observations(start, end, holidays=(), *, weekmask="1111100") -> int
    # busdays_between(start, end, holidays, weekmask=weekmask, inclusive="end") (close-to-close returns in (start, end])

@dataclass(frozen=True, kw_only=True)
class VarSwapTerms:
    strike_vol_pts: float                    # K > 0 finite; < 1 raises unless allow_small_strike (V8)
    notional_vega: float | None = None       # currency per vol pt; exactly one of the two notionals, ≠ 0 (sign = side)
    notional_variance: float | None = None   # currency per var pt
    A: int = DEFAULT_ANNUALIZATION           # integer ≥ 1
    N_exp: int | None = None                 # integer ≥ 1, or derived from start/end (both routes given must agree)
    start: Any = None; end: Any = None; holidays: tuple = ()
    capped: bool = False; cap_multiple: float = CAP_MULTIPLE
    allow_small_strike: bool = False
    # properties: N_var, N_vega (N_vega = 2·K·N_var), strike_var_pts (K²), cap_level_var_pts ((cap_multiple·K)² or None),
    #             n_expected (N_exp)
```

### 4.2 `varswaps/notional.py` (pure kernels, R1, vectorized over σ_R)
```
def vega_to_variance_notional(notional_vega, strike_vol_pts)      # N_var = N_vega/(2K)
def variance_to_vega_notional(notional_variance, strike_vol_pts)  # N_vega = 2K·N_var
def payoff(realized_vol_pts, *, strike_vol_pts, notional_variance, cap_level_var_pts=None)
    # N_var·(min(σ_R², cap) − K²); cap None → uncapped
def tangent_payoff(realized_vol_pts, *, strike_vol_pts, notional_variance)   # N_vega·(σ_R − K)
def linearization_gap(realized_vol_pts, *, strike_vol_pts, notional_variance) # N_var·(σ_R − K)² ≥ 0
```

### 4.3 `varswaps/realized.py`
```
@dataclass(frozen=True, kw_only=True, eq=False)
class RealizedVariance:
    var_points: float             # contract basis under the divisor: 1e4·(A/N_exp)·Σr² ("expected") or 1e4·(A/n)·Σr²
                                  # ("actual"); mid-life it is the partial accrual
    var_points_elapsed: float     # σ²_{0,t} = 1e4·(A/n_t)·Σr² (VS-04)
    vol_points_elapsed: float     # √var_points_elapsed
    accrual: np.ndarray           # per return: 1e4·A·r_i²/N_div (N_div = N_exp or n)
    log_returns: np.ndarray       # decimal
    n_obs: int; N_exp: int | None; A: int; divisor: str
    flags: tuple[str, ...]        # divisor_actual_n, n_obs_lt_expected, n_exp_not_given
    measure: str = "P"; units: Mapping[str, str]; diagnostics: Mapping[str, Any]

def realized_variance(prices, *, A=DEFAULT_ANNUALIZATION, N_exp=None, divisor="expected") -> RealizedVariance
    # prices: 1-D array or PriceSeries; ≥ 2 values, finite, > 0, else ValueError (no silent drop)
    # N_exp None → contract basis uses n (flag n_exp_not_given)
```

### 4.4 `varswaps/fair_strike.py` (wraps `dlab.measures`; never re-implements §3.4)
```
@dataclass(frozen=True, kw_only=True, eq=False)
class FairStrike:
    variance_decimal: float          # σ²_MF per calendar year (τ_cal basis)
    var_points_strip: float          # 1e4·σ²_MF
    var_points: float                # realized basis: 1e4·σ²_MF·τ_cal·A/N_rem (VS-12)
    vol_points: float                # √var_points
    tau_cal: float; A: int; N_rem: int
    basis_ratio: float               # τ_cal·A/N_rem
    mfiv: MFIVResult
    measure: str; units: Mapping[str, str]; diagnostics: Mapping[str, Any]   # assumption text (weekend variance)

def fair_strike_from_mfiv(mfiv: MFIVResult, *, N_rem, A=DEFAULT_ANNUALIZATION) -> FairStrike     # the ×1e4 adapter
def fair_strike_from_prices(K, call_prices, put_prices=None, *, T_cal, F, DF, N_rem, A=DEFAULT_ANNUALIZATION,
                            wing_extrapolation="none") -> FairStrike
def fair_strike_from_chain(snapshot, *, tau, N_rem, A=DEFAULT_ANNUALIZATION, forward="snapshot", filters=None,
                           zero_bid_stop=2, wing_extrapolation="none", allow_american=False, parity_gate="flag",
                           parity_k=1.0, max_rel_spread=None) -> FairStrike
    # American-chain guard and parity gate via mfiv_term_structure (V7); a non-"ok" status (incl. parity_breach under
    # parity_gate="raise") raises ValueError naming the status
```

### 4.5 `varswaps/mtm.py`
```
@dataclass(frozen=True, kw_only=True, eq=False)
class VarSwapMark:
    value: float                 # V_t, currency
    realized_leg: float          # N_var·DF·(n_t/N_exp)·σ²_{0,t}
    remaining_leg: float         # N_var·DF·((N_exp − n_t)/N_exp)·K²_{t,T}
    strike_leg: float            # −N_var·DF·K²
    variance_vega: float         # ∂V/∂K²_{t,T} = N_var·w_rem·DF (currency per var pt)
    vol_vega: float              # raw ∂V/∂(decimal fair vol) = 100·[2·K_{t,T}·N_var·w_rem·DF] (V12)
    weight_elapsed: float; discount_factor: float
    measures: Mapping[str, tuple[str, ...]]; units: Mapping[str, str]; diagnostics: Mapping[str, Any]

def mark_variance_swap(terms: VarSwapTerms, *, realized_elapsed, n_elapsed=None, fair_var_pts_remaining,
                       discount, tau_remaining=None, fair_measure="Q-model-free") -> VarSwapMark
    # V_t = N_var·DF·[(n_t/N_exp)σ²_{0,t} + ((N_exp − n_t)/N_exp)K²_{t,T} − K²]
    # realized_elapsed: a RealizedVariance (preferred: uses .var_points_elapsed, the A/n_t elapsed basis, and .n_obs as
    #   n_t; n_elapsed must then be None or equal .n_obs) or a float σ²_{0,t} in var pts on the ELAPSED basis A/n_t
    #   (then n_elapsed is required). Never the contract-basis partial accrual RealizedVariance.var_points (A/N_exp):
    #   that would double-weight by n_t/N_exp (VS-04); the docstring says so.
    # discount: a DF float in (0, ∞) for the remaining period, or a DiscountCurve OBSERVED AT THE VALUATION DATE (its
    #   clock starts at the mark date) with tau_remaining = calendar years to expiry (ACT/365F) → DF =
    #   curve.df(tau_remaining). tau_remaining is required with a curve and refused with a float. A curve built at
    #   inception is stale for a mid-life mark; the function cannot detect that, the docstring warns (point-in-time).
    # 0 ≤ n_t ≤ N_exp (int); n_t = N_exp → payoff (cap applied if capped); capped and 0 < n_t < N_exp →
    # NaN value and vegas + diagnostic "cap_requires_vol_of_vol_model (P7)"
```

### 4.6 Acceptance (tests/varswaps/: test_conventions.py, test_notional.py, test_realized.py, test_fair_strike.py, test_mtm.py)
| test | golden | tolerance |
|---|---|---|
| Unit round trip | 0.04 ↔ 400 var pts ↔ 20 vol pts | rtol 1e-15 |
| Transposed units: `VarSwapTerms(strike_vol_pts=0.2, ...)` | ValueError; with allow_small_strike accepted | exact |
| K ≤ 0, both or neither notional, N_exp < 1, start/end vs N_exp disagreement | ValueError naming the argument | exact |
| Notional (G05): N_vega 100,000, K 20 | N_var 2,500 | rtol 1e-12 |
| Payoff / tangent / gap at σ_R 10/15/20/25/35 | −750,000/−1,000,000/250,000; −437,500/−500,000/62,500; 0/0/0; 562,500/500,000/62,500; 2,062,500/1,500,000/562,500 | rtol 1e-12 |
| payoff ≥ tangent on a σ_R grid, equality only at K | — | exact sign (gap > 0 off K) |
| Cap (G10): K 20 → (2.5K)² = 2,500 var pts; σ_R 60 capped | 2500·(2500 − 400) = 5,250,000 | rtol 1e-15 |
| Realized (G01/G02): [100,101,99,100], A 252, N_exp 3 | 504.0378029963 var pts (22.4507862445 vol); accrual [83.16763063, 336.02240172, 84.84777065] | rtol 1e-12 |
| Disruption (G03): N_exp 4 | 378.0283522472 ("expected"); 504.0378029963 ("actual", flag divisor_actual_n); flag n_obs_lt_expected | rtol 1e-12 |
| Scaling: doubling every log return | ×4 exactly | rtol 1e-14 |
| Additivity (G04): r_i = .01 sin(.7i) + .003 cos(1.3i), i = 1..30, split 12/18, A 252 | total 142.9990367982 = own-count weighted average of the elapsed-basis parts; the common-divisor "average" 74.4133789781 is wrong (VS-01) | rtol 1e-12 |
| Bad prices (≤ 0, NaN, < 2 values) | ValueError | exact |
| Fair-strike adapter: `fair_strike_from_mfiv` | var_points_strip = 1e4 × measures output | rtol 1e-14 |
| Basis (G08): σ²_strip .04, τ_cal 30/365, N_rem 21, A 252 | 394.5205479452 var pts (19.8625413265 vol); −1.369863% vs naive 400; inverse mismatch (21/252)/(30/365) − 1 = +1.388889% | rtol 1e-12 |
| `fair_strike_from_chain` on an American snapshot | ValueError (allow_american → flag) | exact |
| MTM (G06): N_var 2500, w .5, σ²_{0,t} 625, K²_{t,T} 324, K² 400 | 186,250.000000 (DF 1); 181,651.471115 (r 5%, τ .5) | rtol 1e-12 |
| Mid-life (G07): prices [100,101,99,100], N_exp 6, n_t 3, K 20, K_{t,T} 18, N_var 2500 | σ²_{0,t} 504.0378029963 (contract partial 252.0189014981); V_t 35,047.253745 (r 0); 35,028.055031 (r 4%, calendar τ_remaining 5/365, DF 0.999452204889079) | rtol 1e-12 |
| Same via `realized_elapsed=realized_variance(prices, N_exp=6)` (object route) | equals the float route | rtol 1e-15 |
| MTM curve route: `DiscountCurve.flat(0.04)` observed at the mark date, `tau_remaining=5/365` | DF = curve.df(5/365) = 0.999452204889079 (hand value); V_t 35,028.055031; a float `discount` with `tau_remaining` raises; a curve without it raises | rtol 1e-12 / exact |
| Uncapped limit (VS.C13): capped payoff = uncapped payoff for σ_R ≤ cap_multiple·K, and for cap_multiple 1e6; `mark_variance_swap` at n_t = N_exp agrees for capped and uncapped terms when σ_R ≤ cap | — | rtol 1e-15 |
| Vega (G09): inception, K 20, r 5%, T 1 | vol_vega 9,512,294.2450 raw; `to_display(GreekVector(vega=vol_vega), spot=1.0)["vega"]` = 95,122.942450; r 0 → 100,000/vol pt | rtol 1e-12 |
| VS-05 finite differences (on `mark_variance_swap` with a +1 vol-pt fair strike move at r 0) | central ±1 vol pt = 100,000 exactly (quadratic); +1 bump 102,500 (not the vega) | rtol 1e-12 |
| Seasoned vega: K_{t,T} 18, w .5, r 5%, τ .5 | 43,888.946041 per vol pt | rtol 1e-12 |
| Limits: n_t = 0 → N_var·DF·(K²_{0,T} − K²); n_t = N_exp → payoff; V_0 = 0 when K² = K²_{0,T} | — | rtol 1e-12 / atol 1e-9·N_var |
| Capped mid-life | NaN value and vegas + diagnostic | exact |
| Labels: RealizedVariance "P"; FairStrike = MFIV label; VarSwapMark mixed per V11 | — | exact |

---

## 5. `dlab.varswaps.hedging_sim` and `dlab.varswaps.jumps` (B4; gate G4)
Sources: SPEC_variance_swaps §3.5, §3.8, §4 (F3, F4), §6.5, §8 Phase 3, §9; SPEC_black_scholes_1973 v1 §4.2 (iii), v2 §6.5,
§8 Phase 4; plan §4 Phase 5 bullets 3 and 7, §5.3; catalog VS.C09, VS.C10, VS.C12, GP.C11, BS.C18; ERRATA VS-06, VS-07,
VS-09, VS-15, VS-17, BS-07, BS-16, GV-14, M8 (verified slope ½); conventions §7.

### 5.1 API
```
@dataclass(frozen=True, kw_only=True, eq=False)
class AccumulatorExpectation:
    value: float; per_step: np.ndarray | None; kind: str     # "discrete" | "continuous"
    measure: str = "P"; units: Mapping[str, str]; diagnostics: Mapping[str, Any]

def expected_accumulator(S0, K, T, r, q, sigma_implied, *, mu, sigma_real, n_steps, right="call", N=1.0,
                         discount="fv") -> AccumulatorExpectation
    # exact E^P of hedged_pnl_ledger's accumulator on n_steps equal steps from t0 = 0:
    # Σ_i e^{r(T−t_{i+1})}·½N·E[Γ_I S²](t_i)·(e^{(2μ+σ_r²)Δt} − 2e^{μΔt} + 1 − σ_I²Δt), with the closed form of §0.4 VS-15
    # ("pv" multiplies by e^{−rT})

def continuous_accumulator(S0, K, T, r, q, sigma_implied, *, mu, sigma_real, right="call", N=1.0,
                           discount="fv") -> AccumulatorExpectation
    # ½N∫_0^T e^{r(T−t)}E[Γ_I S_t²](σ_r² − σ_I²)dt by scipy quad (the t → T endpoint is integrable)

@dataclass(frozen=True, kw_only=True, eq=False)
class HedgeSimResult:
    ledger: LedgerResult            # pnl, accumulator, difference (= residual), mean, stderr, ...
    gamma_term: np.ndarray | None   # (n_paths,) Σ_i e^{r(t_n − t_{i+1})}·½N·Γ_I,i·S_i²·R_i²   (decompose=True only)
    allowance_term: np.ndarray | None   # (n_paths,) −Σ_i e^{r(t_n − t_{i+1})}·½N·Γ_I,i·S_i²·σ_I²·Δt_i (the theta/
                                    # allowance term); R_i = (S_{i+1} − S_i)/S_i; both in the ledger's `discount` mode
                                    # ("pv" multiplies by e^{−r(t_n − t_0)}, as the ledger does);
                                    # gamma_term + allowance_term = ledger.accumulator; residual =
                                    # ledger.difference. No separate carry term: r and q financing are inside the
                                    # self-financed pnl and absorbed in the allowance via BS theta (stated in units)
    expected_accumulator: float; continuous_accumulator: float   # NaN with diagnostics["benchmark_reason"] =
                                    # "gbm_only" for model "merton" (the E[acc] closed form is GBM-only)
    accumulator_z: float            # (mean(acc) − E[acc])/stderr(acc); NaN for merton
    measure: str; flags: tuple[str, ...]; units: Mapping[str, str]; diagnostics: Mapping[str, Any]

def option_hedge_sim(S0, K, T, r, q, sigma_implied, *, mu, sigma_real, n_steps, n_paths, right="call", N=1.0,
                     cost_rate=0.0, discount="fv", model="gbm", lam=None, mu_j=None, delta=None,
                     antithetic=False, seed=DEFAULT_SEED, measure="P", decompose=False) -> HedgeSimResult
    # simulate_paths (P label, explicit μ) → hedged_pnl_ledger (V14); model ∈ {"gbm", "merton"}: "abm" raises ValueError
    # naming `model` (the ledger itself does not refuse positive ABM paths). decompose=True re-evaluates Γ_I with
    # bsm.greeks at exactly the ledger's inputs (S_i, T − t_i) to split the accumulator (SPEC_variance_swaps §6.5, VS.C09
    # "gamma term, theta/allowance term, residual"); it roughly doubles the runtime, hence opt-in (§14 #35)

@dataclass(frozen=True, kw_only=True, eq=False)
class HedgeErrorStudy:
    mus: tuple[float, ...]; n_rebalances: tuple[int, ...]
    mean: np.ndarray; stderr_mean: np.ndarray       # (n_mu, n_N) P&L mean and its SE
    sd: np.ndarray; stderr_sd: np.ndarray           # stderr_sd = sd·√((κ − 1)/(4n)), κ = sample kurtosis (non-excess;
                                                    # asymptotically exact; discrete-hedge P&L is leptokurtic, so the
                                                    # normal sd·√(1/(2(n−1))) understates it: kept in diagnostics only)
    slope: np.ndarray                               # (n_mu,) log-log slope of sd vs Δt
    derman_kamal: np.ndarray                        # (n_N,) √(π/4)·σ_I·vega_BS/√n, [H]; meaningful at σ_r = σ_I, |N| = 1
    measure: str; flags: tuple[str, ...]; units: Mapping[str, str]; diagnostics: Mapping[str, Any]  # crn, seeds

def hedge_error_study(S0, K, T, r, q, sigma_implied, *, mus, sigma_real, n_rebalances, n_paths, right="call",
                      N=-1.0, cost_rate=0.0, discount="fv", nested=True, seed=DEFAULT_SEED) -> HedgeErrorStudy
    # nested=True: one path set per μ at max(n_rebalances), coarser grids subsample (every n_max/n-th point; each n must
    # divide n_max; diagnostics["crn"] = True). nested=False: independent spawned seeds per (μ, n).
    # Default N = −1: the BS-73 short-option hedger (C7). Also the VS rebalance-frequency error report.

@dataclass(frozen=True, kw_only=True, eq=False)
class LogContractReplication:
    replicated: np.ndarray        # (2/T)[Σ R_i − ln(S_T/S_0)], R_i = ΔS_i/S_i (left point); forward-adjusted variant
                                  # uses F_t = S_t e^{(r−q)(T−t)} returns and the short (2/T)ln(F_T/F_0)
    discrete_rv: np.ndarray       # (1/T)Σ x_i²
    target_sigma2: float          # the paths' σ² (continuous QV target)
    error_vs_rv: np.ndarray; error_vs_sigma2: np.ndarray
    rms_vs_rv: float; rms_vs_sigma2: float
    forward_adjusted: bool
    measure: str; units: Mapping[str, str]; diagnostics: Mapping[str, Any]   # states which target each rate refers to

def log_contract_replication(paths, T, *, forward_adjusted=False, r=None, q=None) -> LogContractReplication
    # paths: SimulatedPaths / GBMPaths (gbm or merton, S > 0); getattr(paths, "model", "gbm") == "abm" raises ValueError
    # naming `paths`. Pathwise identity for any drift (VS-17). r and q are used only by the forward-adjusted variant:
    # required (no default) when forward_adjusted=True, refused otherwise (explicit financing, conventions §7).
    # The label is the paths' validated label (§0.5).
```
`varswaps/jumps.py`:
```
@dataclass(frozen=True, kw_only=True, eq=False)
class JumpBias:
    strip_variance: float         # σ² + 2λ(m − 1 − μ_J)   (Merton Q strip, VS-09)
    qv_variance: float            # E^Q[QV]/T = σ² + λ(μ_J² + δ²)
    bias: float                   # strip − qv = λ[2(m − 1 − μ_J) − μ_J² − δ²]
    bias_order3: float            # λE[Y³]/3, E[Y³] = μ_J³ + 3μ_Jδ²
    bias_order34: float           # + λE[Y⁴]/12, E[Y⁴] = μ_J⁴ + 6μ_J²δ² + 3δ⁴
    numerical_strip: float        # MFIV on merton.price calls and puts at `strikes` (NaN if strikes None)
    simulated_rv: float; simulated_rv_stderr: float; discrete_target: float   # NaN unless n_paths given
    measure: str = "Q-model:merton"; units: Mapping[str, str]; diagnostics: Mapping[str, Any]

def jump_bias(sigma, lam, mu_j, delta, T, *, r=0.0, q=0.0, S=None, strikes=None, n_steps=None, n_paths=None,
              seed=DEFAULT_SEED) -> JumpBias
    # analytic fields need no spot (the bias is S- and r-independent, VS-09). S is required (ValueError naming `S`)
    # when strikes or n_paths is given, else ignored (no 100.0 default: hygiene scan §1.3).
    # numerical strip: dlab.models.merton.price (lam, mu_j, delta explicit; calls and puts priced directly) +
    # measures.mfiv_from_prices with F = S e^{(r−q)T}, DF = e^{−rT}; simulated: simulate_paths(model="merton",
    # mu = r − q, r=r, q=q, measure "Q-model:merton") E[Σx²]/T vs the discrete target σ² + λ(μ_J² + δ²) + c²Δt
```

### 5.2 Acceptance (tests/varswaps/: test_expected_accumulator.py, test_hedging_sim.py, test_hedge_error_study.py, test_log_contract_replication.py, test_jump_bias.py)
Hedging market: S = K = 100 call, T .25, n 252, σ_I .2 unless stated.

| test | golden | tolerance |
|---|---|---|
| E[acc] (G28) for (σ_r, μ, r, q) = (.25,0,0,0) / (.15,0,0,0) / (.25,.3,0,0) / (.25,−.3,0,0) / (.25,.03,.05,.02) | 0.996305 / −0.995804 / 0.959078 / 0.923208 / 0.997953 | rtol 1e-10 vs oracle (6-dp strings as documentation) |
| Continuous (same cases) | 0.995773 / −0.996395 / 0.952951 / 0.920204 / 0.997267 | rtol 1e-8 |
| Ledger accumulator mean vs E[acc], 2e4 paths: **one parametrized test per case** (each ≈ 2.9 s measured); cases 1 and 4 non-slow, cases 2, 3, 5 @slow | above | z ≤ z_B |
| mean(pnl) vs E[acc] at n 252 | observed pnl − acc −3.5e-4 … −3.4e-3 | \|mean − E\| ≤ z_B·SE + 6e-3 |
| Decomposition (`decompose=True`, 2000 paths, n 252, case 1): gamma_term + allowance_term vs ledger.accumulator per path | — | atol 1e-12·(\|gamma_term\| + \|allowance_term\|) per path (the accumulator is a difference of the two; a relative test fails near 0) |
| ABM refusal: `option_hedge_sim(model="abm")`; `log_contract_replication` on `simulate_paths(model="abm", X0=100, σ_N 1)` (strictly positive paths the ledger would accept) | ValueError naming `model` / `paths` | exact |
| Merton hedge sim: expected/continuous accumulator and accumulator_z | NaN with `benchmark_reason` "gbm_only" | exact |
| Rebalance report at σ_r = σ_I (n 13/52/252) | sd ≈ 0.9228 / 0.4797 / 0.2211 (MC); Derman-Kamal 0.9794 / 0.4897 / 0.2224 | DK closed form rtol 1e-4; slope −0.5 ± 0.05 vs n [H] |
| BS-73 hedge-error slope (BS.C18, v2 §6.5 target (i); ERRATA BS-07 correction, M8 verified slope ½): μ ∈ {−.3, 0, .3}, S = K = 100, T .25, r .02, σ .2, 4000 paths per N, N ∈ {16, 32, 64, 128, 256}, nested=False | slope mean .489–.496 (sd ≈ .009) | 0.5 ± 0.1 each μ |
| BS.C18 / BS-07 (ii): mean and sd → 0 as Δt → 0 | \|mean(256)\| < \|mean(16)\| for μ = ±0.3 (measured > 10× apart); sd decreasing | strict |
| BS.C18 / BS-07 (iii) (C7 invariant): E^Q[P&L] = 0 at μ = r (q 0), FV, N ∈ {8, 32}, 1e5 paths | 0 | `assert_mc_within`, n_tests 2 |
| BS.C18 (iv): transaction costs 10 bp at μ = r, N ∈ {8, 32, 128}, 2e4 paths | mean ≈ −0.188 / −0.285 / −0.467 | strictly decreasing in N; flag `transaction_costs_zero` present iff cost 0 |
| BS.C18 / BS-07 (v): the Q price has no μ argument | `inspect.signature(bsm.price)` has no `mu` | exact |
| Log contract (G30), exact rms vs discrete RV, σ .2, T 1, Q drift, n 12/52/252 | 8.6145e-4 / 1.9877e-4 / 4.1015e-5 (n 2520: 4.1015e-6, oracle-only in tests) | MC (2e4 paths) within 10% of the oracle; slope 1 ± 0.1 |
| Log contract vs σ² | 1.6339e-2 / 7.8457e-3 / 3.5636e-3 (2520: 1.1269e-3, oracle-only) | within 10%; slope 0.5 ± 0.05 |
| Pathwise identity (T0): replicated − discrete_rv = (1/T)Σ[2(e^x − 1 − x) − x²] per path, RHS with `np.expm1` | — | per path atol 8·eps·(2/T)·(Σ\|R_i\| + \|ln(S_T/S_0)\| + Σx_i²), no rtol (the RHS is O(Σx³) ≈ 3e-5; rtol 1e-12 fails on 86% of paths; measured max residual 0.58 × eps·(2/T)·(…)) |
| `log_contract_replication(forward_adjusted=True)` without r or q; with r/q but forward_adjusted False | ValueError naming the argument | exact |
| Jump bias analytic (G20, σ .2, T .5) | (λ .5, μ_J −.05, δ .15): strip 0.051991177, E[QV] 0.0525, bias −0.000508823, order3 −5.833e-4, order34 −5.057e-4; μ_J +.05: 0.053164672 / +0.000664672; μ_J 0: 0.051313519 / +0.000063519; (λ 1, μ_J −.1, δ .1): 0.058745869 / −0.001254131 | rtol 1e-12 (6–9-dp strings as documentation) |
| Numerical strip (G21), K = arange(2, 600, .05) | 0.051991260 / 0.053164755 (r = q = 0); 0.051991259 / 0.053164754 (r .03, q .01) | atol 2e-7 vs analytic; r-independence atol 1e-8 |
| Simulated E[RV] (n 126, 1e5 paths) | 0.0525026816 | z ≤ z_B |
| `jump_bias` with strikes or n_paths but no S | ValueError naming `S` | exact |
| Labels: hedge results carry the paths' P label and `greeks_measure` "Q"; LogContractReplication the paths' label; JumpBias "Q-model:merton" | — | exact |

Docstring `Sources:` lines for the BS-73 discrete-hedge study cite BS.C18, v2 §6.5, ERRATA BS-07 (with the §0.4
clarification), BS-16 and the M8 verified-correct slope claim. **Never BS-13** (the warrant dilution rule, §9).

Runtime (critic, measured): `hedged_pnl_ledger` 2e4 × 252 ≈ 2.9 s; 1e5 × 32 ≈ 2.9 s; 2e4 × 512 ≈ 8.0 s; with
`decompose=True` about twice that. The BS-73 slope row ≈ 6e6 ledger cells (≈ 3.5 s). The full BS-73 sweep
(2e4 paths, nested N 8 … 512, 3 μ) ≈ 45 s: notebook-only.

---

## 6. `price_generalized`, `perpetuals`, `barriers` (B5; gate G5)
Sources: SPEC_MERTON_1973 §3.5–§3.10, §5, §6.1, §6.4–§6.7, §9; plan §2.2, §4 Phase 5 bullets 5–6; catalog ME.C03–ME.C09,
ME.C17; ERRATA ME-01, ME-02, ME-03, ME-04, ME-05, ME-10, ME-12, ME-13, ME-18, ME-19, ME-20, ME-22, ME-23, ME-24, ME-25,
M2 and M10 (verified correct).

### 6.1 `dlab.models.black_scholes.price_generalized` [R-exact Eq. 38/40] (appended to `black_scholes.__all__`)
```
def price_generalized(S, K, discount_factor, total_variance, right="call", carry_factor=1.0, greeks=False, *,
                      tau=None) -> PricingResult
```
- `discount_factor`: array > 0 finite, or a `DiscountCurve` (then `tau` required; DF = curve.df(tau)).
  `total_variance`: array ≥ 0, or a `VarianceSpec` (`tau` required; T_eff = spec.total_variance(tau)).
  `carry_factor`: array > 0 finite (e^{−qτ}, or (S − PV)/S from `DividendSchedule.escrowed_spot(S, tau, curve)/S`).
  `tau`: None or a scalar > 0. S ≥ 0, K > 0. T_eff < 0, DF ≤ 0, carry ≤ 0 or tau ≤ 0 raise.
- **Math (single owner `greeks.bsm`).** T* = tau if given, else 1.0; r* = −ln(DF)/T*, σ* = √(T_eff/T*), q* = −ln(c)/T*;
  call `bsm.price(S, K, T*, r*, σ*, q*, right, greeks=greeks)`. Hence V = S·c·N(d1) − K·DF·N(d2),
  d1 = ln x/√T_eff + √T_eff/2, x = S·c/(K·DF); T_eff = 0 → max(0, ±(S·c − K·DF)) via bsm's flat branch; S = 0 → call 0,
  put K·DF. Document T_eff as the variance of ln(S/P) (ME-23).
- **Greeks (opt-in).** Always: delta = c·N(d1) (put −c·N(−d1)), gamma = c·φ(d1)/(S√T_eff), and extras
  `dV_dDF` (call −K·N(d2), put K·N(−d2)), `dV_dTeff` = S·c·φ(d1)/(2√T_eff), `dV_dcarry` (call S·N(d1), put −S·N(−d1)).
  With `tau`: the flat-equivalent standard Greeks from bsm at (r*, σ*, q*) — vega = S·c·φ(d1)√τ = 2σ*τ·dV/dT_eff,
  rho (q fixed) = −τ·DF·dV/dDF, epsilon = −τ·c·dV/dcarry, theta = BS theta at the flat equivalents (labelled
  `diagnostics["theta_convention"] = "flat_equivalent_constant_zero_rate_roll"`). Without `tau`: vega, theta, rho,
  epsilon are None (they need a clock). bsm's `rho_b` extra is dropped. T_eff = 0: the standard Greeks follow bsm's
  limits (R2); the extras are set explicitly (bsm has no such limits), with x = S·c/(K·DF): call dV_dDF = −K·1{x>1},
  dV_dcarry = S·1{x>1}; put dV_dDF = K·1{x<1}, dV_dcarry = −S·1{x<1}; at x = 1 both take ½ of the one-sided jump
  (call −K/2, S/2; put K/2, −S/2); dV_dTeff = 0 for x ≠ 1 and NaN plus a `diagnostics["warnings"]` entry at x = 1 (the
  √T_eff divergence, R2). No RuntimeWarning on any T_eff = 0 cell (test).
- measure "Q", model_id `black_scholes:generalized`; `diagnostics` records DF, T_eff, carry, tau, r_eq, sigma_eq, q_eq.

### 6.2 `dlab.models.perpetuals` [N]
```
def perpetual_american_put(S, K, r, sigma, greeks=False) -> PricingResult                      # Eq. 52 [R-exact]
def perpetual_american_put_q(S, K, r, sigma, q=0.0, greeks=False) -> PricingResult             # [X]
def perpetual_exponent(r, q, sigma, right="put")                                               # generalized root
def perpetual_call_constant_dividend(S, K, r, sigma, d, greeks=False) -> PricingResult         # Eq. 46 [R-exact]
def callable_warrant_perpetual(S, K, call_price) -> PricingResult                              # Eq. 62 [R-exact, ME-05]
```
- **Eq. 52.** γ = 2r/σ²; C* = γK/(1+γ). S ≤ C*: V = K − S, flag `exercise_now`. Else log space
  G = exp(ln(K/(1+γ)) − γ·(ln S + ln(1+γ) − ln γ − ln K)). Diagnostics `exercise_boundary` = C*, `gamma_exponent` = γ.
  theta = 0.0 exactly. Greeks (continuation side; derived here, verified vs FD): delta = −γG/S; gamma = γ(γ+1)G/S²;
  vega = G·ln(S/C*)·4r/σ³; rho = −G·ln(S/C*)·2/σ² (from dG/dγ = −G·ln(S/C*)). Exercise region: delta −1, other Greeks 0.
  At S = C*: continuation-side gamma with flag `gamma_one_sided_at_boundary` (M7). r ≤ 0 raises; σ = 0 → (K − S)+ with
  flag `sigma_zero_limit`.
- **[X] q-put.** g = the negative root of ½σ²g² + (r − q − σ²/2)g − r = 0 (`perpetual_exponent`); S* = K·g/(g − 1);
  V = (K − S*)(S/S*)^g for S > S*, else K − S. Greeks: delta = gV/S; gamma = g(g−1)V/S²; with Φ_g = σ²g + r − q − σ²/2,
  dg/dσ = −σg(g−1)/Φ_g, dg/dr = −(g−1)/Φ_g, dg/dq = g/Φ_g, and (envelope theorem) vega = V·ln(S/S*)·dg/dσ, rho =
  V·ln(S/S*)·dg/dr, epsilon = V·ln(S/S*)·dg/dq. r ≤ 0 and σ = 0 raise. `perpetual_exponent` equals the FDM private
  `_perpetual_boundary` value (wiring test; FDM is not edited).
- **Eq. 46.** x = 2d/(σ²S), γ = 2r/σ²: W = S·Q(γ+1, x) − (d/r)·Q(γ, x) with `scipy.special.gammaincc` (M5). Gate K > d/r
  (Eq. 13) else ValueError pointing to a numerical American engine; the price does not depend on K. d = 0 → S
  (Theorem 3); S = 0 → 0; r > 0, σ > 0, d ≥ 0 required. Greeks (derived, verified vs FD): delta = Q(γ+1, x); gamma =
  exp((γ+1)ln x − x − lnΓ(γ+1))/S; theta 0; vega, rho None (documented). Homogeneity only with d scaled (ME-10).
- **Eq. 62.** S̄ = call_price + K. S ≤ S̄: F = call_price·S/(call_price + K); S > S̄: F = S − K (ME-05). Diagnostics
  `S_bar`, `region`, `callable_value` C_prov = S − F (noncallable perpetual = S). call_price ≥ 0, K > 0. Name the argument
  `call_price`, never K_c.

### 6.3 `dlab.models.barriers` [N]
```
def down_and_out_call(S, K, T, r, sigma, *, b, eta=0.0, greeks=False) -> PricingResult        # Eq. 55 [R-exact]
def perpetual_down_and_out_call(S, K, r, sigma, *, b) -> PricingResult                         # Eq. 57 [R-exact]
```
- Eq. 55 with B(τ) = b·K·e^{−ητ}, δ̄ = 2(r − η)/σ² (δ̄ < 0 valid): f = [S·erfc(h1) − K e^{−rT}erfc(h2)]/2 −
  (S/B)^{−δ̄}[B·erfc(h3) − (S/B)·K e^{−rT}erfc(h4)]/2 in log space with erfc; equivalently
  f = BS(S) − (S/B)^{1−δ̄}·BS(B²/S) (BS at q = 0, B = B(T)). Rules (M6): q = 0 only (no q argument); b = 0 → vanilla
  `bsm.price` exactly; 0 ≤ b ≤ 1 else ValueError (ME-19); η ≥ 0; S ≤ B(T) → 0 with flag `knocked_out`; T = 0 → payoff
  for S > bK. Greeks: delta and gamma by the chain rule on the image form with bsm Greeks; vega, theta, rho None
  (documented; FD via `numerical_greeks` adapter in tests).
- Eq. 57: f(S) = S − bK·(S/(bK))^{−γ}, γ = 2r/σ²; S ≤ bK → 0 (`knocked_out`); b = 0 → S. model_ids per §0.5.

### 6.4 Acceptance (tests/merton73/: test_price_generalized.py, test_perpetual_put.py, test_perpetual_put_q.py, test_perpetual_call_dividend.py, test_eq46_ode.py, test_barriers.py, test_callable_warrant.py, test_vanilla_vega_vs08.py)
| test | golden | tolerance |
|---|---|---|
| GV-ME-01: S = K = 100, τ 1, r 5%, σ 20% (DF e^{−.05}, T_eff .04) | 10.450583572186 (Φ form −1.4e-14, erfc −2.0e-14) | 1e-12·max(S, K) |
| GV-ME-02 curve: pillars (.5,.98), (1,.955), (2,.90) log-linear; σ .25/.20/.22 on (0,.5]/(.5,1]/(1,2]; τ 1.5; S 100, K 105; carry e^{−.015·1.5} | DF 0.927092228421747; T_eff 0.07545; call 10.873892470166; put 10.443452735116; = flat-equivalent BS | 1e-12·S; parity 1e-12·S |
| GV-ME-03 Greeks (same) vs central FD | dC/dDF −47.4322045346; dC/dT_eff 70.1727975280; dC/dcarry 56.0959869798; dP/dDF 57.5677954654; vega 47.2143524671; rho 65.9610423013; theta −4.9262608179; delta 0.548479206711; gamma 0.014034559506 | analytic vs oracle rtol 1e-10; vs FD rtol 1e-7 with per-Greek steps: first derivatives (DF, T_eff, carry, S for delta, σ for vega, r for rho, t for theta) central h = 1e-6; gamma central second difference with h_S = 1e-4·S (measured rel err 2.5e-9; h = 1e-6 gives 5.2e-1 from round-off) or the central difference of the analytic delta |
| T_eff = 0 call limit (same) | 0.430439735050 = S·c − K·DF | rtol 1e-12, no NaN, no warning |
| T_eff = 0 extras (x > 1, x < 1, x = 1 exactly: S·c = K·DF) | dV_dDF, dV_dcarry per §6.1; dV_dTeff 0 off x = 1, NaN plus diagnostics warning at x = 1; `warnings.simplefilter("error")` raises nothing | exact |
| Put-call parity lattice (ME.C03): moneyness {.5, .9, 1, 1.1, 2} × DF {.5, .95, 1, 1.03} × T_eff {0, 1e-6, .04, 1} × carry {.9, 1, 1.02} | C − P = S·c − K·DF | atol 1e-12·max(S, K) |
| Homogeneity (ME-10), parametrized k ∈ {0.01, 7, 1e3}, for every P5 closed form: `price_generalized` (S, K scaled; DF, T_eff, carry unchanged), Eq. 52, q-put, Eq. 46 (S, d scaled; K irrelevant), Eq. 55 and Eq. 57 (S, K scaled; b, η unchanged), Eq. 62 (S, K, call_price scaled) | price(k·…) = k·price(…) | rtol 1e-12 |
| Performance (ME.C03, SPEC_MERTON §6.1): `price_generalized` on 1e4 rows, greeks=False, best of 5 | report the time (spec target ≪ 10 ms); assert < 50 ms | as stated; measured value into TRACEABILITY |
| GV-ME-03b escrowed link: S 150, K 100, DF e^{−.05}, T_eff .09, carry (150 − 2.8551)/150 | 53.1665 | atol 1e-4 (rtol 1e-10 vs oracle) |
| ME-13 tails (GV-ME-04) vs the cancellation-free oracle | (100,105,1,0,0.5%) 4.384797e-24; (100,110,1,0,0.5%) 7.141665e-83; (100,103,.01,0,5%) 1.379418e-10; (100,300,1,5%,20%) 4.749631e-7 | 64·eps·max(1, \|d1\|/(σ√τ)) relative |
| Theorems 14–15 signs on a grid | call non-increasing in DF; vega ≥ 0 | exact sign |
| Eq. 52 (GV-ME-05): S = K = 100, r 5%, σ 30% | γ 1.1111111111; C* 52.6315789474; G 23.2146791256; G(C*) = 47.3684210526; slope at C*⁺ −0.99999979 (h 1e-5); σ 1%: C* 99.9000999, G(100) 3.676956086801e-2, G(110) 1.488687e-43; r 1e-6: 99.973971 | rtol 1e-12; slope within 1e-5 of −1 |
| Eq. 52 Greeks (derived) | delta −0.257940879174; gamma 0.005445418560; vega 110.373570467; rho −331.120711401 | oracle rtol 1e-10; FD rtol 1e-6 with central steps h_r = h_σ = 1e-6 (rho rel err 2.2e-10; at h 1e-4 it is 2.1e-6 and fails), h_S = 1e-6 for delta, h_S = 1e-4·S for gamma |
| Eq. 52 properties | G ≥ (K − S)+, G ≤ K, homogeneity in (S, K), theta 0 | 1e-12·K |
| r ≤ 0 raises; σ = 0 limit (K − S)+ flagged | — | exact |
| q-put (GV-ME-06) | q 0: root −1.111111111111 = −γ, value = Eq. 52; q 2%: root −0.900520706239, S* 47.3828410963, V 26.8545250700; q 5%: root −0.666666666667, S* 40.0, V 32.5730113991; slope at S*⁺ −0.9999998 | rtol 1e-12 (q 0 vs Eq. 52: 1e-14) |
| q-put Greeks (derived; q 2%) | delta −0.241830558817; gamma 0.004596039844; vega 107.223539878; rho −396.894593449; epsilon 188.059934533 | oracle rtol 1e-10; FD rtol 1e-6 with h_r = h_q = h_σ = 1e-6 (at h 1e-4 rho is off by 1.9e-6), steps for delta/gamma as for Eq. 52 |
| q-put vs CRR at T 200 y, n 20000 (oracle) | 26.851847 (−0.010%); q 5%: 32.566159 (−0.021%) | 0.1% (@slow) |
| Eq. 46 (GV-ME-07), E 100, r 5%, σ 30%, d 3 | W(0.5) 1.018047256848e-58; W(2) 9.428507058331e-15; W(3) 9.073458273394e-10; W(5) 1.041961940298e-5; W(20) 0.8142124803586; W(50) 14.20743081686; W(60) 21.10337440351; W(100) 53.73209962368; W(200) 147.0964698827; W(400) 343.4787238586; W(1e4) 9940.102952266 | 2e-12 relative |
| Eq. 46 Greeks (derived) | delta Q(γ+1, x): 0.876843925777 at S 100 (0.173433094440 at 20); gamma 0.002073149177 at 100 | oracle rtol 1e-10; FD rtol 1e-6 (h_S = 1e-6 delta, 1e-4·S gamma) |
| Eq. 46 limits and properties (GV-ME-09) | W − (S − d/r) → 0 (0.1029523 at 1e4); d 1e-3: W(100) 99.980000785720; d 1e-6: 99.999980000000; homogeneity: W(100; d 3) 53.732100 vs 2W(50; d 3) 28.414862 and W(100; d 6) 28.414862; convex (min 2nd diff ≥ −1e-12·S); W ≥ (S − d/r)+ | rtol 1e-10 / signs |
| Eq. 46 gate: K ≤ d/r raises | — | exact |
| Eq. 46 ODE cross-check (ME.C17), `scipy.integrate.solve_bvp` on u = ln S ∈ [0, ln 1e5], 4001 nodes, tol 1e-10, W(S_lo) = 0, Robin S·W′ − S = −γ(W − S + d/r) at S_hi | at S ∈ {2, 5, 10, 20, 40, 60, 100, 200, 400, 1000, 1e4} | \|ΔW\| ≤ 1e-4·max(W, 1e-8·K) (ME-20); @slow if > 5 s |
| Eq. 55 (GV-ME-10) | (100,100,1,5%,30%, b .9, η 0) 9.3927753069 (= RR); η .1: 12.1946455387; (110,100,1,5%,30%, b 1) 12.0478269306; (95,100,2,5%,25%, b .9, η .2) 14.6842616844; δ̄ < 0 (100,100,1,5%,30%, b .8, η .2) 14.0851766338 | rtol 1e-10 |
| Eq. 55 edges (GV-ME-11) | b = 0 = vanilla 14.231254785985826 (bit-for-bit branch; b 1e-6 within 1e-15·S); S = B(1+1e-9): 8.848e-8; τ 1e-8, S 105, b .9: 5.00000005; b 1.2 raises (ME-19) | rtol 1e-12 / exact |
| Eq. 55 shape (GV-ME-12) | f ≤ vanilla; f ≥ (S − K)+ (B ≤ K, r ≥ 0); elasticity > 1; **no concavity test at finite τ** (ME-04: τ 1 max 2nd diff +1.33e-4 at b .2) | signs |
| Eq. 57 (GV-ME-13): K 100, r 5%, σ 30% | b .7: f(100) 52.903921017204; b .5: f(80) 50.3400767006, f(100) 76.8531321928, f(150) 135.2485307988; b .9: f(100) 19.9427158176; concave; f ≥ S − bK | rtol 1e-12 |
| Eq. 55 → Eq. 57 limit | at rτ ≥ 30: \|Eq55 − Eq57\| ≤ K e^{−rτ} + 1e-12·S (ME-04 clarification) | as stated |
| Eq. 62 (GV-ME-14) | F(100,50,50) 50; F(60,50,50) 30; F(150,50,50) 100; F(80,50,50) 40; F(40,50,0) 0; F(200,100,50) 100; F(120,100,50) 40 vs 2F(60,50,50) 60; F(120,100,100) 60; F + C_prov = S; continuity at S̄ | rtol 1e-15 |
| VS.C08 vanilla vega (P5-VS-10): S 100, K 105, T .5, r .05, q .02, σ .2 | 27.5363999703; FD call 27.5363999688, put 27.5363999684 | atol 1e-6 (h 1e-5) |
| `perpetual_exponent` vs FDM `_perpetual_boundary` (wiring) | C* 52.6315789474 (q 0), 47.3828410963 (q 2%), call 527.6171589 | rtol 1e-14 |

---

## 7. `dlab.models.exercise`, boundary diagnostics, escrowed lattice (B6; gate G6)
Sources: SPEC_MERTON_1973 §2.4, §3.2 (B8, B19), §3.6, §4 Fig. 3, §5, §6.3, §6.4, §9.5, §10.2; plan §4 Phase 5 bullet 6;
catalog ME.C10, ME.C11, ME.C18, ME.C19; `core/curves.py` docstring, TR-P2-14; ERRATA ME-02, ME-06, ME-07, ME-08, ME-16,
ME-25, ME-26, MS-22, M10 (verified Eq. 13).

### 7.1 Router
```
ROUTES = ("EUROPEAN_EXACT", "NUMERICAL_REQUIRED", "PERPETUAL_CLOSED_FORM")

@dataclass(frozen=True, kw_only=True)
class ConstantDollarDividend:
    d: float                                   # currency per year, ≥ 0

@dataclass(frozen=True, kw_only=True)
class StrikeSchedule:
    times: tuple[float, ...]                   # calendar years from valuation where each strike comes into force;
    strikes: tuple[float, ...]                 # times[0] = 0, strictly increasing, all < T; strikes > 0

@dataclass(frozen=True, kw_only=True)
class RouteCheck:
    name: str; lhs: float; rhs: float; t: float; passed: bool

@dataclass(frozen=True, kw_only=True)
class RouteResult:
    route: str; right: str; rule: str; reason: str
    checks: tuple[RouteCheck, ...]
    units: Mapping[str, str]

def route(right, K, T, *, r=None, curve=None, q=0.0, dividends=None, strike_schedule=None) -> RouteResult
    # exactly one of r (flat) / curve; dividends None | DividendSchedule | ConstantDollarDividend; q (continuous) only
    # with dividends None; T > 0 finite or math.inf; K > 0 (ignored when strike_schedule is given)
```
Rules (`rule` codes in parentheses; each check recorded with lhs, rhs, t):
- (a) **Call, no dividends, q = 0** (`theorem2`): EUROPEAN_EXACT iff max_{t∈[0,T)} P(t,T) ≤ 1, evaluated exactly at
  t ∈ {0} ∪ {pillars < T} (log-linear DF puts the extremes there). Flat r: r ≥ 0.
- (b) **Continuous q** (`me26_flat_gate` / `curve_carry_gate`): flat — call iff q ≤ min(r, 0), put iff r ≤ min(q, 0), via
  `approximations._call_gate` (put by symmetry); band regimes (call r < q < 0, put q < r < 0, `_call_band`) →
  NUMERICAL_REQUIRED, rule `band`. Curve — call iff q ≤ 0 and max_t P(t,T)e^{q(T−t)} ≤ 1; put iff min_t P(t,T) ≥ 1 and
  min_t P(t,T)e^{q(T−t)} ≥ 1 (sufficient conditions; reduce to ME-26 when flat; evaluated at {0} ∪ pillars).
- (c) **DividendSchedule, call** (`eq12`): for every t ∈ {0} ∪ {t_i⁻ (just before each ex-date)} ∪ {pillars < T}:
  Σ_{j: t_j > t} D_j·P(t, pay_j) < K·(1 − P(t, T)), using `curve.fwd_df` (flat: e^{−r·Δ}); plus (a) after the last
  ex-date. Document that Merton's t is time to expiry and that between check points g(t) is monotone.
- (d) **ConstantDollarDividend, call** (`eq13`): flat r > 0 → EUROPEAN_EXACT iff K > d/r. With a curve →
  NUMERICAL_REQUIRED (`eq13_curve_not_supported`).
- (e) **Strike schedule, call** (`eq11`): for consecutive calendar strikes K_j (earlier) and K_{j+1} (in force on
  [t_{j+1}, t_{j+2}), t_{last+1} = T): require K_j/K_{j+1} > P(t_{j+1}, t_{j+2}) (ME-07); plus (a).
- (f) **Put, finite T**: NUMERICAL_REQUIRED unless (b)'s put gate holds. **T = ∞**: put → PERPETUAL_CLOSED_FORM
  (Eq. 52 at q = 0, the [X] q-put otherwise; r > 0 required); call with q = 0 and no dividends → PERPETUAL_CLOSED_FORM
  (value S, Theorem 3); call with ConstantDollarDividend and K > d/r → PERPETUAL_CLOSED_FORM (Eq. 46); otherwise
  (e.g. a perpetual call with q > 0, whose [X] closed form is deferred) NUMERICAL_REQUIRED.
- (g) NaN or missing dividend amounts → NUMERICAL_REQUIRED, reason "dividend data missing". `api.py` is not touched.

### 7.2 `FreeBoundaryConditions` (Eqs. 44a/44b/45)
```
@dataclass(frozen=True, kw_only=True)
class FreeBoundaryConditions:
    right: str; K: float; r: float; sigma: float; q: float = 0.0; d: float = 0.0   # D = qS + d in the PDE
    # properties: exercise_side ("above" call, "below" put); value_matching text; smooth_pasting text;
    # boundary_note: "C[τ] does not depend on the current S (Merton footnote 60 / Eq. 45)" (SPEC_MERTON §10.2)
    def intrinsic(self, S)
    def pde_residual(self, S, V, V_S, V_SS, V_tau)          # ½σ²S²V_SS + (rS − qS − d)V_S − rV − V_tau
    def residuals(self, S_grid, V, boundary) -> tuple[float, float]
        # (value matching V(C) − (±(C − K)) by linear interpolation; smooth pasting: one-sided continuation-side slope
        # at C minus (±1))
```

### 7.3 Escrowed-dividend lattice [M]
```
def escrowed_binomial_price(S, K, T, r, sigma, right="call", style="american", *, dividends: DividendSchedule,
                            steps=2001) -> PricingResult
    # flat r, scalars only (AGENTS head minus q: discrete dividends replace q; no greeks flag; §0.3 departures table).
    # Tree (CRR, binomial._crr_params with q = 0) on S̃ = dividends.escrowed_spot(S, T, r), i.e. S minus the PV of the
    # dividends going ex in (0, T], each discounted to its pay time (DividendSchedule.pv semantics).
    # Node times t_i = i·dt with dt = T/steps (computed as i * dt). Remaining dividends at node i: ex-date
    # t_j > t_i + 1e-15 (a node on an ex-date, e.g. GV-ME-15's t = .99 = node 4950 of 5000, is EX-dividend; the
    # cum-dividend exercise decision is taken at the previous node). Node exercise value S̃_node + Σ_remaining
    # D_j·e^{−r(pay_j − t_i)} − K (put mirrored). European style gives the escrowed BS limit. measure "Q", model_id
    # "binomial:crr_escrowed"; diagnostics steps, escrowed_spot, n_dividends. `_p5_oracle.crr_escrow` uses identical rules.
```

### 7.4 Boundary diagnostics in `binomial.py` and `finite_difference.py` [X] (M8)
- Only when `style="american"` and every input is 0-d; on the base solve only (an internal flag on `_rollback` / `_solve`,
  never a public argument; Greek bump legs do not record).
- **Gate first.** If the ME-26 flat gate says early exercise is never optimal (put: r ≤ min(q, 0); call: q ≤ min(r, 0);
  via `approximations._call_gate`, put by symmetry), both engines skip the scan: no curve, `boundary_at_valuation` None,
  `diagnostics["boundary_note"] = "no early exercise (ME-26 gate)"`. (At r = 0 a raw scan marks 360 / 1695 / 4513 of
  501 / 2000 / 5000 CRR steps "exercised" by tie and rounding.)
- **Exercise test with a tie margin.** CRR: at each step i (t_i = iΔt, τ_i = T − t_i), exercised set E_i = {nodes with
  intrinsic > 0 and intrinsic > continuation + 64·eps·max(K, S_node)}. Put S*_i = max S over E_i; call S*_i = min S over
  E_i; E_i empty → NaN. FDM: the same rule on the pre-projection continuation values of each time step (accounting for
  the constant offset c_n). Verified (`arch_r2/a1_crr_margin.py`): at r 5%, q ∈ {0, 2%}, n 5000 the margin leaves the
  boundary and the price identical to the plain ≥ rule; at r = 0 it finds no exercised node at n 501 / 2000 / 5000.
- **Lattice parity.** Raw CRR S*_i is not monotone in τ: even and odd steps sit on interleaved node sets (2413 adjacent
  reversals of 4912 at n 5000; 0 within each parity). The curve is reported raw; monotonicity is a same-parity property.
- **Keys:** `exercise_boundary_curve = {"t": ndarray, "tau": ndarray, "S_star": ndarray, "node_spacing": ndarray}`
  (steps 0 … n−1; node_spacing_i = 2·S*_i·σ√Δt for CRR, the local grid spacing for FDM);
  `boundary_at_valuation = {"S_star": float, "tau": float, "distance": ln(S/S*), "step": int, "tau_gap": T − tau}`
  from the **earliest step with a finite S*** (the "nearest resolvable step" rule), or None with `boundary_note`
  ("no exercise region" or the gate note). Docstring: a CRR tree has one node at step 0, so S*(τ = T) cannot be read
  from it; the earliest finite step is where the tree's bottom node first crosses the boundary (step 87, τ 0.9826,
  S* 69.13495 at n 5000 for the S = K = 100, r 5%, σ 30%, T 1 put; ≈ step 57, τ ≈ 0.89 at the default 501 for
  S = 150), so `distance` refers to `tau`, not to T,
  and `tau_gap` says by how much. FDM resolves τ = T (tau_gap 0).
- Prices bit-identical: B6 verifies before/after on a 50-cell American grid (scratch, reported) and the legacy suite
  stays green. Overhead target ≤ 25% of the American rollback time (critic measured +19% for CRR capture).
- **FDM auto-grid domain warning (M11).** In `finite_difference.py` (diagnostics only): when n_space or n_time was
  auto-sized and T > 10 or σ√T > 2, append to `diagnostics["warnings"]` "auto_grid_long_maturity: the automatic grid is
  validated for T ≤ 10 and σ√T ≤ 2 (measured worst error 4.2e-4·S inside; up to 6.7e-2·S outside, C > S at T = 1000);
  pass explicit n_space/n_time" and set `diagnostics["auto_grid_long_maturity"] = True`. Applies to European and
  American runs, scalar and array. B6 re-measures the threshold on the legacy error model before freezing it (report
  the numbers); a different threshold needs lead sign-off.

### 7.5 Acceptance (tests/exercise/: test_router.py, test_router_property.py, test_escrowed_lattice.py, test_free_boundary.py, test_exercise_boundary.py, test_long_maturity.py)
| test | golden | tolerance |
|---|---|---|
| ME-06 (GV-ME-15): S 150, K 100, T 1, r 5%, σ 30%, D 3 at t .99 | at t 0: K(1 − P(1)) = 4.877057549928598 > PV 2.8551154744093865 (passes); at .99⁻: 0.0499875 < 3 → NUMERICAL_REQUIRED, rule eq12 | rtol 1e-12; exact route |
| Same via the escrowed lattice | American n 5000 55.7069 vs European 53.1666; escrowed BS 53.1665 (escrowed S̃ 147.1448845255906, European 53.16649577485701) | vs oracle CRR same n and same §7.3 conventions rtol 1e-10; European vs closed form atol 1e-3 |
| Ex-date exactly on a node (the GV-ME-15 case at n 5000: 0.99 = node 4950 up to rounding) and at a node ± 1e-13 | node at/after the ex-date is ex-dividend, per §7.3; equals the oracle | rtol 1e-12 |
| Dividend at t .25 instead | K(1 − P(.75)) = 3.6806 > 3: EUROPEAN_EXACT; lattice American = European 53.064867 | route exact; \|Am − Eu\| ≤ 1e-12·S |
| ME-08 curve (GV-ME-16): forwards 8% on [0,1), −3% on [1,2]; S 150, K 100, T 2, σ 30% | P(0,2) 0.9512, P(1,2) 1.0305 > 1 → NUMERICAL_REQUIRED (oracle time-dependent CRR-4000: 60.0215 vs 58.4873); forwards 8%/1% → EUROPEAN_EXACT (61.539116 both) | route exact; oracle values as evidence |
| Flat negative rate (GV-ME-17): S 150, K 100, T 2, r −2%, σ 20%, q 0 | NUMERICAL_REQUIRED (dlab CRR-2000 American 50.0016 vs European 47.5438) | route exact; American > European |
| Eq. 11 (GV-ME-18): T 2, K_early on [0,1), K_late 100 on [1,2], r 5%, σ 30%; threshold P(1) 0.951229 | K_early 95.2, 96 → EUROPEAN_EXACT (oracle Am − Eu 0.0); 95, 94 → NUMERICAL_REQUIRED (8.694e-4 / 5.761e-2 at S 100) | route exact |
| ME-26 (GV-ME-19): put r 0: exact; flat gates vs `approximations._call_gate` / `_call_band` on a dense (r, q) grid incl. r = 0 and q ≤ r < 0 | equal decisions | exact (`test_wiring_*`) |
| ME-26 supersedes ME.C10 wording: `route("call", 100, 1, r=0.0, q=0.0)` and `route("call", 100, 1, r=-0.02, q=-0.03)` | EUROPEAN_EXACT both; dlab CRR (steps 201) American − European ≤ 1e-12·S at S ∈ {80, 100, 150} | exact / as stated |
| Property (≥ 100 seeded random cases: S, K, T, r, q, σ, dividends): wherever EUROPEAN_EXACT | American − European ≤ 1e-12·S, engine per case type: continuous-q and no-dividend cases on `binomial.price` (steps 201, style american vs european); DividendSchedule cases on `escrowed_binomial_price` (steps 201, both styles); ConstantDollarDividend cases on the oracle lattice | as stated |
| Every NUMERICAL_REQUIRED counterexample above | American > European on the oracle lattice | strict |
| T = ∞ routes (put, call, Eq. 46 call) and missing-dividend reason | — | exact |
| FreeBoundaryConditions on Eq. 52 | value matching ≤ 1e-12·K; smooth pasting within 1e-5 of −1 | as stated |
| Boundary (GV-ME-20): American put K 100, r 5%, σ 30%, q 0, T 1, CRR steps 5000 (S 100) | CRR S*_i vs the oracle Kim IE curve **at the same τ_i** at the steps nearest τ .5 and .1 (IE 74.0887, 84.2030; CRR 73.678, 83.678) and at the earliest resolvable step (step 87, τ 0.9826: CRR 69.13495 vs IE 69.2507) | \|CRR − IE(τ_i)\| ≤ node_spacing_i (0.625 at τ .5, 0.710 at τ .1, ≈ 0.59 at τ .98); `boundary_at_valuation` step 87, tau_gap 0.0174; steps 20000 @slow (C(.5) 73.991, C(.1) 84.034) |
| Boundary, q 2% (CRR 5000) | IE C(.5) 71.4595 (CRR 71.2189), earliest step 98, τ 0.9804 (IE 66.0576) | same-τ, one node spacing |
| FDM boundary (explicit grid n_space 801, n_time 2000) | IE C(1) 69.1241 at τ = T (tau_gap 0), C(.5) 74.0887, C(.1) 84.2030 | 2·dx·S* |
| Boundary monotone and → C* as τ grows | CRR: monotone within each step parity (even steps, odd steps separately; 0 violations measured), never on adjacent steps; FDM: monotone with one dx slack; both below the perpetual C* | sign / order |
| No early exercise: American put r = 0 (S = K = 100, σ .3, T 1) on CRR (501, 5000) and FDM; American call q = 0 | no curve; `boundary_at_valuation` None; `boundary_note` "no early exercise (ME-26 gate)"; prices unchanged | exact |
| Tie margin without the gate (internal scan helper called directly on the r = 0 tree) | no exercised node | exact |
| Array or European calls carry no curve; American array call has the note | — | exact |
| FDM auto-grid warning (M11; **regression test first**): American put 100 y and European call T 1000 on the auto grid | `auto_grid_long_maturity` in `diagnostics["warnings"]` and the flag; prices bit-identical to the pre-edit values (22.895229…, 113.636074…, pinned from the unmodified code) | exact / rtol 1e-15 |
| No FDM warning inside the domain (T 1, σ .3; T 10, σ .5) or with explicit grids at any T | flag absent | exact |
| Long maturity (ME-02, GV-ME-05b): CRR-5000 American put at 100 y | 23.204934 (−0.042% vs 23.2146791256); q 2%: 26.8386894 (−0.059% vs 26.8545250700) | 0.1% |
| At 50 y: compare with the converged finite-τ reference, not the perpetual | 23.116087 (n 20000) | rtol 1e-3 (@slow) |
| FDM long maturity, explicit 1601 × 8000 | 23.203030 (−0.050%) | 0.1% (@slow); the auto grid is not tested (ME-02 clarification) |

---

## 8. `dlab.diagnostics` bounds battery (B7; gate G7)
Sources: SPEC_MERTON_1973 §1.4, §3.2 (B1–B21), §5, §6.2, §8 Phase 2, §9.3; plan §1.5 ("check_chain(style=, model_family=)
… normal-model mode"), §4 Phase 5 bullet 4; catalog ME.C12–ME.C15; ERRATA ME-09, ME-10, ME-11, ME-14, ME-15, ME-17,
ME-21, ME-26, MS-12, MS-16, MS-28.

### 8.1 API (all in `diagnostics/rational_bounds.py`; the legacy function above it stays verbatim)
```
CHECK_IDS: Mapping[str, str]     # check_id → theorem / equation reference, e.g.
  # "B1.nonneg" (Eqs. 1–2), "B2.american_intrinsic" (Eq. 3, 17), "B3.call_lower", "B3.put_lower" (Th. 1, carry ME-15),
  # "B4.maturity" (Eq. 4, American only), "B5.american_ge_european" (Eq. 5, 18), "B6.call_monotone", "B6.put_monotone",
  # "B7.call_upper" (Eq. 7), "B8.european_exact" (Th. 2 via the router), "B9.long_maturity" (Th. 3, gated ME-17),
  # "B10.call_convex", "B10.put_convex" (Th. 4, λ-form ME-11), "B11.call_slope", "B11.put_slope" (Th. 5; American weak
  # form), "B12.homogeneity" (Th. 6, ME-10), "B12p.homogeneity_pricing", "B13.convex_in_S" (opt-in), "B15.portfolio"
  # (Th. 7), "B16.parity" (Th. 12 with carry), "B16.american_bracket" (Eqs. 19–20, dividend-adjusted, ME-09),
  # "B17.put_upper" (Cor. 1), "B17.put_long_maturity" (Cor. 2), "B18.american_put_premium" (Th. 13, [H] WARNING),
  # "B20.rate_monotone" (Th. 14), "B21.vega_nonneg" (Th. 15), "MS28.american_upper"
SEVERITIES = ("WARNING", "ERROR")
MODEL_FAMILIES = ("lognormal", "normal")

@dataclass(frozen=True, kw_only=True)
class TolerancePolicy:
    mode: str = "model"              # "model" | "market"
    model_rel_floor: float = 1e-10   # model mode floor = model_rel_floor·S (scale-invariant)
    market_rel_floor: float = 1e-6   # market mode floor = market_rel_floor·S (as exposure.quality.parity_quality)
    spread_k: float = 1.0            # band = spread_k·Σ_k |w_k|·half_spread_k (÷ ΔK for slope checks)
    engine_rel_error: float = 0.0    # deterministic engine band per price, relative to S: Σ|w_k|·engine_rel_error·S
                                     # (e.g. FDM 1e-4 in its validated domain; set per engine by the caller, §8.3)
    mc_alpha: float = 0.01           # MC band z·Σ|w_k|·SE_k, z = Φ⁻¹(1 − α/(2m)), m = number of MC-dependent comparisons
    warn_factor: float = 10.0        # pass if magnitude ≤ tol; WARNING if ≤ warn_factor·tol; ERROR otherwise ([H])

@dataclass(frozen=True, kw_only=True)
class Finding:
    check_id: str; reference: str; expiry_index: int; strike_indices: tuple[int, ...]
    magnitude: float                 # ≥ 0, in `unit`
    unit: str                        # "currency" | "slope" | "slope_change"
    tol_used: float; severity: str; style: str; detail: str

@dataclass(frozen=True, kw_only=True, eq=False)
class BoundsReport:
    findings: tuple[Finding, ...]
    checks_run: tuple[str, ...]; checks_skipped: tuple[tuple[str, str], ...]     # (check_id, reason)
    n_warnings: int; n_errors: int; passed: bool                                  # passed = no findings
    policy: TolerancePolicy; model_family: str; style: str
    measure: str                     # input marks' label (validated)
    z_used: float | None
    units: Mapping[str, str]; diagnostics: Mapping[str, Any]
    def to_dict(self) -> dict; @classmethod def from_dict(cls, d) -> "BoundsReport"; def to_json(self) -> str

def check_chain(S, strikes, taus, calls=None, puts=None, *, discount=None, r=None, carry=None, q=None,
                dividends=None, style="european", model_family="lognormal", call_bid=None, call_ask=None,
                put_bid=None, put_ask=None, call_stderr=None, put_stderr=None, european_calls=None,
                european_puts=None, policy=TolerancePolicy(), measure="traded") -> BoundsReport
    # strikes: a sequence of 1-D arrays (one per tau; any order, sorted internally; duplicates raise); calls/puts and
    # the bid/ask/stderr arrays aligned with strikes. Discounting: EXACTLY ONE of `discount` (a DiscountCurve, or a DF
    # array of length len(taus), each in (0, ∞)) and `r` (a flat continuously compounded rate, keyword-only). A Python
    # float or 0-d value passed as `discount` raises ValueError naming `discount` (0.97 could be a DF or a rate);
    # neither or both raises. carry: a carry factor per tau, or q (flat), or a DividendSchedule (carry = (S − PV)/S);
    # european_* supply European marks for B5/B8/B18 when style = "american"
def check_snapshot(snapshot, *, policy=TolerancePolicy(mode="market"), model_family="lognormal") -> BoundsReport
    # mids + bid/ask from an OptionChainSnapshot; style from the snapshot; measure "traded"
def check_model(pricer, *, grid, style="european", model_family="lognormal", homogeneity=False,
                policy=TolerancePolicy(), seed=DEFAULT_SEED, bumps=None) -> BoundsReport
    # pricer: f(S, K, T, r, sigma, q, right) -> PricingResult (stderr used if present); grid: Mapping of moneyness, tau,
    # sigma, r, q arrays; bumps: Mapping {"S", "sigma", "r"} → step (relative for S, absolute otherwise) overriding the
    # §8.2 defaults; dlab pricers imported lazily
def check_portfolio(*, spots, weights, strikes, component_prices, portfolio_strike, portfolio_price, tau,
                    discount=None, r=None, policy=TolerancePolicy(), measure="Q") -> BoundsReport
    # B15 (Th. 7), single expiry, European: F(Σλ_i S_i; E) ≤ Σλ_i F(S_i; E_i) needs one spot per component, so
    # `spots` is an array aligned with `weights`, `strikes`, `component_prices`; discount/r as check_chain (one DF)
```

### 8.2 Check sets
- **European, lognormal:** B1; B3 (f ≥ max(0, S·c − K·P), g ≥ max(0, K·P − S·c)); B7 (f ≤ S·c); B17 Cor. 1 (g ≤ K·P);
  B16 parity residual f − g − S·c + K·P (ME-15); B6; B11 (−P ≤ Δf/ΔK ≤ 0, 0 ≤ Δg/ΔK ≤ P); B10 on divided-difference
  slopes (ME-11). Single-strike expiries skip the difference checks; missing puts skip parity (reason recorded).
- **American (`style="american"`):** B2 (Eq. 17); B5 when European marks are supplied; weak slopes −1 ≤ ΔF/ΔK ≤ 0,
  0 ≤ ΔG/ΔK ≤ 1; B10; B4 across expiries at common strikes; bracket F − S + K·P ≤ G ≤ F − S·e^{−qτ} + K (continuous q) or
  ≤ F − S + K + PV(D) (DividendSchedule) (ME-09); MS-28 upper bounds call ≤ S·max(1, e^{−qτ}), put ≤ K·max(1, e^{−rτ}).
  Skipped (reason "european_only"): the European B3, B7, B17 Cor. 1, B11 with P(τ), parity.
- **B18** (WARNING only): American and European puts supplied, ITM, r > 0, not on the ME-26 put gate (r ≤ min(q, 0)):
  G − g ≤ tol flags "suspect pricer". **B8**: where `route(...)` is EUROPEAN_EXACT require F = f (lazy import of
  `dlab.models.exercise`; tests after G6).
- **Normal mode (`model_family="normal"`):** disable B7, B17 Cor. 1, B9, B12′ and the American S/K upper bounds (reason
  "limited_liability"); keep B1, the forward lower bounds, B16, B6, B10, B11, B2, B5; allow K ≤ 0.
- **check_model:** B4 (American), B6, B10, B11, B12 with every currency input scaled (S, K, d, barrier levels; ME-10), B20
  (call non-increasing in DF), B21 (vega ≥ 0 by FD), B9 gated on q = 0 and r > 0 (ME-17), B17 Cor. 2 (r > 0), B12′/B13
  only with `homogeneity=True` (never for normal / local-vol models or market data). Bumps: default relative 1e-4·S for
  S/K, absolute 1e-4 for σ and r; the keyword `bumps` overrides them (lattice and PDE pricers: h_σ = h_r = 1e-2,
  because their price is not smooth in σ at fixed steps / grid). MC pricers (a pricer whose result carries `stderr`): common
  random numbers (every bumped evaluation uses the same seed) and MS-10 steps h_S = 1e-2·S, h_σ = 1e-2, h_r = 1e-2.
  The SE band z·Σ|w_k|·SE_k treats legs as independent, which is vacuous under CRN with w = ±1/h (≈ 690 per unit σ
  against a vega ≈ 40); check_model cannot obtain the paired SE from a `PricingResult`, so B20 and B21 on an MC pricer
  are recorded in `checks_skipped` with reason "mc_bump_paired_se_unavailable (smoke only)" and the CRN smoke value in
  `diagnostics["smoke"]`, never claimed as a pass. Level checks (B1–B11 on one evaluation) keep the SE bands. Property
  tests use seeded numpy grids (no `hypothesis`: absent on the 1.26 venv).

### 8.3 Acceptance (tests/diagnostics/: test_bounds_report.py, test_check_chain_european.py, test_check_chain_american.py, test_check_chain_normal.py, test_check_chain_mc.py, test_check_model.py, test_check_portfolio.py)
| test | golden | tolerance |
|---|---|---|
| Legacy tests (16 + TR-BASE-09) unchanged | — | pass |
| JSON round trip | `from_dict(to_dict(r))` fields equal; `to_json` parses | exact |
| One violating input per check_id (a hand-built chain; a deliberately wrong pricer for the `check_model` ids) | detected with the right check_id and indices | exact |
| BSM chains (q > 0; non-flat curve; ME-11 strikes K = [80,81,100,101,130] at S 100, T 1, r .05, σ .2) | zero findings; raw np.diff(C, 2) = [−12.442, 12.767, −7.765] while slope changes [0.1485, 0.1765, 0.2372] > 0 | exact (residual ≤ 4.6e-13 at S 1e4) |
| Bonferroni z (GV-ME-28) | z(m 100, α 1%) 3.891; z(m 100, α 5%) 3.481; 3-SE family false alarm over 100 cells 23.7% | rtol 1e-3 |
| MC chains (`monte_carlo.price` with stderr) over independent seeds | zero ERROR findings | exact |
| American CRR chains incl. q > 0 (S = K = 100, T 1, r 1%, q 6%, σ 20%) and discrete dividends (escrowed lattice) | zero findings; the legacy report flags `european_put_call_parity` on these (measured) | exact |
| ME-09 bracket (GV-ME-21): (100,100,1,1%,6%,20%) CRR-5000 F 6.0569, G 10.3462 | spec upper F − S + K = 6.0569 (violated); adjusted F − S e^{−qT} + K = 11.8805; lower 5.0619; (120,100,2,2%,8%,25%): F 21.8287, G 11.0391, spec 1.8287, adjusted 19.5714 | undivided bracket fails, adjusted passes |
| Discrete-dividend bracket (GV-ME-22): (100,100,1,1%,σ 20%, D 1.5 at .25/.5/.75) escrowed CRR-4000 F 6.4608, G 9.6881 | F − S + K + PV = 10.9383 (PV 4.4776) holds; F − S + K = 6.4608 violated | as stated |
| American weak slopes (GV-ME-23) | put S 50, K 100/101, T 1, r 5%: 50 / 51 (slope +1.0 > e^{−rT}); call S 150, q 6%: slope −1.0 | not flagged in American mode; flagged by the European B11 |
| MS-28 / B18 (GV-ME-24) | European put (100,200,5,−5%,80%) 201.212940 > K; call (100,50,5,5%,q −10%,20%) 125.937962 > S; B18 premia 0.516693, 0.922705 | not flagged; a pricer returning G = g ITM at r 5% → WARNING |
| B9/B4 gates (GV-ME-25) | call q 0: T 100 99.541410, T 1000 100.000000; q 2%: 13.241599 / 0.000000 (gate off); European B4 counterexamples call 42.6157 > 27.3169, put 45.1253 > 30.2086 not flagged (B4 American only) | as stated |
| Normal mode (GV-ME-26) | Bachelier call F = S = 100, K 1, σ_n 100: 107.491416 > S; put F = S = 10, K 10: 39.894228 > K·P; chain r 3%, σ_n 30, K ∈ [−50, 150] passes; flagged in lognormal mode | exact |
| check_model on BS, Heston, Merton, BAW, BjS (closed forms / quadrature; before G6) and on CRR, LR, FDM, MC (after G6: the engines B6 edits); small grid non-slow, full grid @slow. Per-engine policy pinned in the test from measured errors and cited in the test docstring: BS, BAW, BjS, Heston, Merton `engine_rel_error` 0 (critic: ≤ 7.1e-12·S on B2/B3/B6/B10/B16 ladders); CRR / LR at the steps used: like-with-like comparisons on one tree are exact (parity, monotonicity, convexity hold on the lattice), and B21 / B20 bumps use h_σ = h_r = 1e-2 with `engine_rel_error` = the measured max \|CRR − BS\|/S over the grid at those steps (B7 measures and reports); FDM `engine_rel_error` 1e-4 (European auto-grid parity residual measured 6.0e-6·S; worst auto-grid error 3.3e-5·S European, 9.8e-5·S American at T 1, σ ≤ .8; DO-26 ≈ 1e-5·S), τ grid ≤ 5 (inside the §7.4 validated domain), **never B9 on FDM**; MC via SE bands (level checks) and CRN smoke (bumps) | zero ERROR findings | exact |
| 1e4-draw BSM property battery (SPEC_MERTON §8 Phase 2, ME.C14): seeded draws of (S, K-triples, τ, r, q, σ, k), vectorized through B7's check kernels: B12 homogeneity, B6, B10, B11 on strike triples, B20, B21 | zero violations | exact; non-slow (vectorized; report time) |
| Performance (SPEC_MERTON §6.1, §8 Phase 3): `check_chain` on a 10-expiry × 100-strike BSM chain, calls and puts, best of 5 | report the time (spec target < 50 ms); assert < 250 ms | as stated; measured value into TRACEABILITY |
| `discount` typing: a float or 0-d `discount`; both `discount` and `r`; neither | ValueError naming the argument | exact |
| B15 (GV-ME-27): MC 2e6 paths, S1 = S2 = 100, σ (.2, .3), ρ .5, r 5%, T 1, w (.5, .5), E 100; `spots` = (100, 100) | basket 11.1086 ± 0.0115 ≤ 0.5·(10.4506 + 14.2313) = 12.3409; 0 pathwise violations | no finding (test at 2e5 paths) |
| B16 wiring vs `exposure.quality.parity_quality` on a synthetic chain | equal residuals | atol 4·eps·(\|C\| + \|P\| + S·e^{−qτ} + K·e^{−rτ}) per pair (the two codes associate the sum differently: rtol 1e-14 fails on 24 of 34 cells; `test_wiring_*`) |

---

## 9. `dlab.structural` (B8; gate G8) and the bsm σ = 0 warning fix
Sources: SPEC_black_scholes_1973 v1 §1.3, §3.5, §3.7, §6.2, §6.3, §9.1, §9.5; v2 §3.1, §3.7, §3.8, §3.10, §5.2–§5.3,
§6.3, §6.4, §7, §9.2.8; paper pp. 648–652 (docs/papers/1973-black-scholes-pricing-of-options.md); catalog BS.C10–BS.C12,
BS.C16; plan §4 Phase 5 bullet 7; ERRATA BS-01, BS-02, BS-06, BS-12, BS-13, BS-15, BS-18, BS-22, BS-25 (new), M15
(verified).

### 9.1 API
```
class CompoundOptionError(ValueError): ...            # .coupons (as given)

@dataclass(frozen=True, kw_only=True, eq=False)
class StructuralResult:
    equity: Any; debt: Any; default_discount: Any; credit_spread: Any; riskless_debt: Any   # R1 (floats or arrays)
    greeks: Mapping[str, Any] | None                  # opt-in: dE_dV = N(d1), dD_dV = N(−d1), dD_dF = e^{−rT}N(d2),
                                                      # gamma_E = φ(d1)/(Vσ√T), q_default = N(−d2) (Q probability)
    measure: str = "Q"; model_id: str = "bs1973:structural"
    units: Mapping[str, str]; diagnostics: Mapping[str, Any]          # warnings, n_spread_infinite, limits used

def structural_value(V, F, T, r, sigma, *, coupons=None, greeks=False) -> StructuralResult     # C2–C4
    # docstring: V and σ_V are not observable; the (E, σ_E) → (V, σ_V) inversion is out of scope (Merton 1974)

@dataclass(frozen=True, kw_only=True, eq=False)
class WarrantResult:
    price: Any                                         # W per warrant, R1
    lam: float                                         # n/(n + m)
    iterations: Any; residual: Any; kappa: Any; cond: Any   # kappa = (m/(n+m))·Δ, cond = 1/(1 − kappa) (general fn)
    measure: str = "Q"; model_id: str; units: Mapping[str, str]; diagnostics: Mapping[str, Any]   # codes per cell

def warrant_price(S, K, T, r, sigma, *, n_shares, n_warrants) -> WarrantResult                 # [X] C5
def warrant_price_doubling(S, K, T, r, sigma) -> WarrantResult                                 # [R-exact] m = n
    # fixed point W = ½·BS(S + W, K) = BS((S + W)/2, K/2) (never v1's ½·BS(·, K/2), BS-01)
def warrant_price_from_equity(A, K, T, r, sigma, *, n_shares, n_warrants) -> WarrantResult     # [R-exact]
    # closed form W = BS(A/(n+m), λK, σ_E) with A = n·S + m·W observed
```
- Input policy (lognormal, V in the S slot, F in the K slot): V < 0, F ≤ 0, T < 0, σ < 0, ±inf, None or non-numeric
  raise naming the argument; NaN propagates per cell; no RuntimeWarning on any valid cell (needs §9.2).
- Warrants: S ≥ 0 (S = 0 → 0), K > 0, T ≥ 0, σ ≥ 0, n_shares > 0, n_warrants ≥ 0, finite; m = 0 → BS(S, K) exactly.
  Newton: g(W) = W − λ·BS(S + (m/n)W, K), g′ = 1 − (m/(n+m))·N(d1(S + (m/n)W)); W0 = λ·BS(S, K); stop when |g| ≤
  1e-12·S; cap 50 iterations (module constant `_MAX_ITER = 50`, the test hook) → NaN with code `no_convergence`. σ is
  the volatility of total equity (docstring: the stock itself is then not lognormal).
- `structural_value` docstring: the module is a reference implementation of the BS-73 corporate-liability results
  (owner question §14 #33); V and σ_V are unobservable and their inversion is out of scope; the credit spread is an
  [X] output always shipped (§14 #31).

### 9.2 Pre-existing defect: `dlab.greeks.bsm` σ = 0 side test warns (the lead fixes it at G0, §1.6; Revision 1 gave it to B8)
For σ = 0 cells with S > 0 and S/K below ≈ 1.1e-16, `_flat_side` (bsm.py near line 290) evaluates
`np.log1p((Sp − Kp)/Kp)` = log1p(−1) inside an `np.errstate` that lacks `divide="ignore"`: a spurious "divide by zero
encountered in log1p" RuntimeWarning; the value is correct. AGENTS bug-fix rule: regression test first
(`tests/greeks/test_bsm_sigma0_warning.py`), then add `divide="ignore"` (or evaluate log1p on the near mask only),
then CHANGELOG. This is the **only** edit to `greeks/bsm.py` in Phase 5.

### 9.3 Acceptance (tests/structural/: test_structural_value.py, test_structural_numerics.py, test_structural_limits.py, test_structural_statics.py, test_coupon_refusal.py, test_warrants.py, test_warrant_battery.py; the lead's tests/greeks/test_bsm_sigma0_warning.py)
| test | golden | tolerance |
|---|---|---|
| Golden V 100, F 80, T 5, r 5%, σ .25 | E 42.4669272031; D 57.5330727969; discount 4.7709898489; spread 0.015933334629; F e^{−rT} 62.3040626457 | rtol 1e-12 |
| Extras (same) | N(d1) 0.8698946809; N(−d1) 0.1301053191; dD/dF 0.5565317611; D-elasticity in F 0.7738599509; N(−d2) 0.2853990735 | rtol 1e-10 |
| BS-25 grid (14,400 cells) | 0 negative discounts, D, spreads; \|E + D − V\| ≤ 1e-14·max(V, F e^{−rT}) (measured 4.1e-16) | exact signs / as stated |
| Tiny spread: V 100, F 50, T 1, r 5%, σ 12% | put 3.757213e-10; s 7.899700e-12 | rtol 1e-9 |
| Deep insolvency F 80, T 5, r 5%, σ .25 | V 1e-9: spread 4.9710584943; 1e-12: 6.3526095501; 1e-100: 46.8781071868; D/V = 1 to 1e-12 | rtol 1e-12 vs the oracle direct sum |
| BS-06 limits: V 50, F 80, T 5, r 5% | discount 17.240622 (σ .2), 12.361730 (.05), 12.304063 (.01, .001, 1e-4) = F e^{−rT} − V | atol 1e-6; 1e-12 vs the limit at σ ≤ .01 |
| Solvent σ_V → 0 (V 100) | discount 2.588 (.2), 2.197e-5 (.05), 9.343e-101 (.01) | rtol 1e-6 |
| T 1e-6, F 80 | D = 60 at V 60; 79.999996 at V 120 | atol 1e-12·max(V, F) |
| V 1e-3; F 1e-3 | D/V 0.999999999998; E 99.999221199, discount 9.6e-101 | rtol 1e-12 |
| V = 0; T = 0; σ = 0 limits (C3) | per C3, spread +inf flagged | exact; `warnings.simplefilter("error")` raises nothing |
| Statics (BS-12) on 28,320 F-steps | D/F strictly decreasing where V·N(−d1) > 1e-10·V at both ends (0 failures); dD/dF 1.339016 at V 100, F 50, T 10, r −3%, σ 5% (never assert < 1); E convex in V (min 2nd diff −1.7e-13); E ↓ in F; D ↑ in F (min −2.3e-13); max discount/(F e^{−rT}) 0.999876 | slack 1e-12·max(V, F) |
| Coupon refusal | `CompoundOptionError` (isinstance ValueError) matching "compound option" for coupons=[(1.0, 2.0)], np.array([5.0]), a positive rate; None and () price | exact |
| BS-13: m/n 3, S = K = 10, T 1, r 5%, σ 30% | W 0.815553 (misreading 0.001194) | rtol 1e-10 vs oracle |
| BS-01 doubling: S = K = 10 | 1.0842899487 (literal 0.542145; ½BS(S + W, K/2) 3.164838); equity route BS-paper case equal | rtol 1e-12 between routes; 1e-10 vs oracle |
| Catalog: S 15, K 20, T 2, r 5%, σ 40%, m = n | 1.5715891897; equity A/(n+m) 8.2857945948 → same | rtol 1e-10 |
| MC on the equity dynamics (2e5 paths) | 1.084290 | `assert_mc_within` |
| Newton stress grid (540 cells: S {1,5,9.5,10,20,100}, K 10, m/n {1e-6,.1,1,1e3,1e6}, σ {.01,.3,2}, T {.01,1,30}, r {−2%,5%}) | ≤ 13 iterations; residual ≤ 1e-12·S; \|W − W_brent\| ≤ 1e-12·S·(1 + m/n) | as stated; rtol 1e-10 vs Brent for m/n ≤ 1e3 |
| m = 0; small m (BS-22): C 1.423125478599, Δ 0.624251727906, slope −0.534736939556 | W(0) = BS; \|W − C + εC(1−Δ)\| ≤ ε²C for ε ≤ .01 (remainders 3.267e-5 / 3.288e-7 / 3.290e-9) | rtol 1e-12 / as stated |
| Non-increasing in m (BS-18): ATM W at m/n {0,.1,.5,1,2,5,10,100,1000} | 1.423125, 1.372726, 1.216908, 1.084290, 0.918120, 0.693330, 0.561975, 0.487706, 0.487706 | W(m2) ≤ W(m1) + 1e-12·S |
| Deep ITM S 20, K 10 | 10.496522161 (0), 10.488404424 (.5), 10.487706386 (2), 10.487705755 (5, 20) = S − K e^{−rT} | rtol 1e-10 |
| Limits S 12, K 10, r 5%, m/n 3 | σ 1e-9: 2.4877057550; T 1e-10: 2.0000000001; S 9, σ → 0: 0 | atol 1e-9 |
| Loud non-convergence (BS.C11): `monkeypatch.setattr(warrants, "_MAX_ITER", 1)` on a cell that needs > 1 iteration (m/n 1e3, σ 2, T 30) | NaN price, code `no_convergence`, no finite value in that cell; other cells unaffected | exact |
| bsm regression (§9.2; lead, G0) | `bs.price(1e-12, 1e6, 1, .03, 0.0, 0, "put")` = 970445.5335485082; `bs.price(1e-300, 80, 1, .03, 0.0, 0, "put")` = 77.63564268388065; no warning | rtol 1e-15 |

---

## 10. Figures, notebooks and the variance-swaps reference (B9; gate G9)
Sources: SPEC_variance_swaps §4, §8 Phase 4; SPEC_MERTON_1973 §4, §8 Phase 4; SPEC_black_scholes_1973 v1 §4.1–§4.2, §6.5,
v2 §4.1–§4.2, §6.5; catalog VS.C16, VS.C17, ME.C20, BS.C17, BS.C18; plan §2.2 viz, §4 Phase 5 bullet 8; ERRATA VS-10, VS-11,
VS-19, VS-21, VS-22, ME-04, BS-07, BS-11, BS-16, BS-20, BS-21, BS-24.

**Pattern (as P3/P4).** Pure-numpy, frozen, `eq=False` plot-data objects with `caption` (every parameter named; chosen
parameters labelled "chosen"), `units`, and `measure` / `measures`; no hand-typed numbers (all from module code).
matplotlib only inside `plot_*` via `require_extra`; save with `dlab.viz.attribution.save_figure`. Export names are
unique across `dlab.viz` (prefixes `vs_`, `me73_`, `bs73_`); an import test asserts no duplicates.

```
# viz/varswaps.py
VsPayoffData, vs_payoff_data(*, strike_vol_pts=20.0, notional_vega=100_000.0, vol_grid=None)      # F1 exact vs tangent, gap
VsStripWeightsData, vs_strip_weights_data(*, S=100.0, T=0.5, r=0.0, q=0.0, sigma=0.2, strikes=None)  # F2 1/K², ΔK/K² bars,
    # per-strike ΓS² and the AGGREGATE ∫Γ S²/K² dK vs S (= e^{−rT}, VS-11)
VsGammaPnLData, vs_gamma_pnl_data(*, sigma_reals=(0.15, 0.2, 0.25), sigma_implied=0.2, mu=0.0, r=0.0, q=0.0,
                                  n_paths=20_000, seed=...)
    # F3 hedge P&L histograms + E[acc] benchmark lines (B4). mu, r, q are chosen figure parameters: the caption names
    # them "chosen" and diagnostics["chosen"] lists them (conventions §7: drift and financing stated, never implicit)
VsReplicationErrorData, vs_replication_error_data(*, n_grid=(12, 52, 252, 2520), dK_grid=(5, 2.5, 1, .5, .25),
                                                  n_paths=2_000, ...)
    # F4 log-contract rms vs rebalancing (MC at n_paths, ≤ 2e3 so n 2520 stays ≈ 40 MB, + the exact oracle-form line)
    # and strip error vs ΔK (O(ΔK²))
plot_vs_payoff, plot_vs_strip_weights, plot_vs_gamma_pnl, plot_vs_replication_error
# viz/merton1973.py
Me73Figure1Data, me73_figure1_data(...)   # Eq. 21, E 100, r 5%, σ 30%, τ ∈ {.25, 1, 5}, S ∈ [0, 250]; τ = 0 payoff,
                                          # τ = ∞ line S; floors (S − KP)+, (S − K)+; cap S
Me73Figure2Data, me73_figure2_data(...)   # Eq. 46, d 3, S ∈ (0, 400]; asymptote S − 60; intercepts 60, 100
Me73Figure3Data, me73_figure3_data(...)   # Eq. 52 + CRR American τ ∈ {1, 10} with boundary markers (§7.4 keys);
                                          # caption names engine and steps and says "engine-dependent finite-τ curves
                                          # (not replicable from closed forms)" (SPEC_MERTON §4 Fig. 3)
Me73Figure4Data, me73_figure4_data(...)   # Eq. 57, b .7, S ∈ [bE, 4E]; lines S, S − E
plot_me73_figure1 … plot_me73_figure4
# viz/bs1973.py
Bs73Figure1Data, bs73_figure1_data(*, K=20.0, r=0.05, sigma=0.30, maturities=(1.5, 0.75, 0.25), S=None)   # C6
Bs73HedgingIllustration, bs73_hedging_illustration(*, S=15.0, K=20.0, r=0.05, T=1.0, moves=(5, -5, 1, -1),
                                                   dts=(1/12, 1/52, 1/252, 1/2520))                          # C8
Bs73HedgingConvergenceData, bs73_hedging_convergence_data(*, S=100.0, K=100.0, T=0.25, r=0.02, sigma=0.2,
    mus=(-0.3, 0.0, 0.3), n_rebalances=(8, 16, 32, 64, 128, 256, 512), n_paths=20_000, seed=DEFAULT_SEED)    # via B4
format_bs73_hedging_table, plot_bs73_figure1, plot_bs73_hedging_convergence
```
**Hedging illustration definition (C8, normative; `_p5_oracle` uses the same).** Equity = long 1 share, short 2 calls
(Δ = ½) worth S − 2C. Instantaneous moves: P&L(dS) = dS − 2[C(S + dS, T) − C(S, T)]. One-sd moves over dt use an
arithmetic move dS = ±σ·S·√dt, revaluation at T − dt and the financing of the initial equity:
pnl± = ±σS√dt − 2[C(S ± σS√dt, T − dt) − C(S, T)] − (S − 2C)(e^{r·dt} − 1); mean = (pnl₊ + pnl₋)/2. (A log move gives
different numbers, e.g. ±3.8e-2 at dt 1/12.)

Notebooks (`# %%` scripts; `matplotlib.use("Agg")`; utf-8 stdout; write to `$DLAB_FIGURE_DIR` or the default folder;
never import `dlab.tests`): `notebooks/variance_swaps.py` → `docs/figures/variance_swaps/` (F1–F4; F5 Jensen gap is P7;
plus a printed **worked example**, SPEC_variance_swaps §8 Phase 1 acceptance: G05 notional → G01 accrual → G06 MTM →
expiry payoff, hand-checkable numbers);
`notebooks/merton1973.py` → `docs/figures/merton1973/` (F1–F4); `notebooks/bs1973.py` → `docs/figures/bs1973/` (Figure 1,
hedging illustration table, hedging convergence). `docs/variance-swaps-reference.md` [N]: the plain-English layer
(odometer, recipe, buy-low-sell-high) above the math, with errata-corrected wording (VS-10, VS-19, VS-21, VS-22).

**Acceptance (tests/viz/: test_varswaps_plot_data.py, test_varswaps_figures.py, test_variance_swaps_notebook.py, test_merton1973_plot_data.py, test_merton1973_figures.py, test_merton1973_notebook.py, test_bs1973_plot_data.py, test_bs1973_figures.py, test_bs1973_notebook.py).** Figure and notebook tests `pytest.importorskip("matplotlib")`; notebook tests `slow`, rendering to `tmp_path`.

| test | golden | tolerance |
|---|---|---|
| VS F2 (G31): per-strike ATM ΓS² (r = q = 0, σ .2, T .5) at S = K = 50/100/200 | 140.6952 / 281.3904 / 562.7809 (∝ K) | rtol 1e-8 |
| VS F2 aggregate at S 50/100/200: continuous (quad) | 1.0000000000 (r 0); 0.9753099120 = e^{−.025} (r .05, q .02) | rtol 1e-10 |
| VS F2 aggregate, discrete Σ Γ S²/K² ΔK with `strikes=np.arange(10, 1000, .5)` (≥ 11 sd each side for S ∈ [50, 200]) | e^{−rT} at S 50/100/200 (measured rel err ≤ 4.4e-16; on [20, 400) S = 200 misses by 3.4e-7 / 5.8e-7, truncation) | rtol 1e-12 |
| VS F1 | payoff ≥ tangent, gap ≥ 0, equality only at K; values of §4.6 | rtol 1e-12 |
| VS F4 | exact rms line equals the oracle (G30); strip error slope 2 ± 0.15 | rtol 1e-6 / slope |
| VS worked example (notebook stdout) | N_var 2,500; accrual 504.0378029963; MTM 186,250.000000; payoff at σ_R per §4.6 | rtol 1e-8 vs oracle constants |
| ME F1 | bounds (floors ≤ C ≤ S), convexity (2nd diff ≥ −1e-12·max C), maturity ordering | as stated |
| ME F2 | convex; W(0⁺) → 0; W(400) − 340 = 3.4787238586 | rtol 1e-10 |
| ME F3 | C* 52.6315789474; boundary at τ 10 < at τ 1 (same-parity steps); slope −1 at the boundary; caption contains "engine-dependent" | rtol 1e-10 / one node spacing / exact |
| ME F4 | concave; f(bE) = 0; f(100) 52.903921017204 | rtol 1e-12 |
| BS Figure 1 (C6) at S 10/15/20/25/30/40 | T 1.5: 0.0943328897, 1.0603734166, 3.5901014197, 7.3680779770, 11.8289063387, 21.5106855806; T .75: 0.0066688852, 0.3925760503, 2.4181423460, 6.2057129871, 10.8482423018, 20.7413410350; T .25: 1.2132e-6, 0.0336994154, 1.3166168996, 5.3312066089, 10.2513452725, 20.2484450434; tighter offsets 1.445130 / 0.736112 / 0.248444 | rtol 1e-10 (atol 1e-14 underflow cells) |
| BS Figure 1 shape on S ∈ [0.01, 40], n 4000 | C − S ≤ −0.01; C ≥ tighter bound (equality only where C underflows to 0); 2nd diff ≥ −1e-12·max C; ordering strict where C(T3) > 1e-12·S; time value at S = K 3.590101 > 2.418142 > 1.316617 | as stated (q = 0, r ≥ 0 only; BS-11) |
| Hedging illustration (C8, BS-24) | σ 0.6894665655; C 2.833937; Γ 0.038575; equity 9.332126; instantaneous moves +5/−5/+1/−1: −0.859247 / −1.065182 / −0.037717 / −0.039429; gamma term −(1/(2Δ))Γ dS² = −0.964374 (±5), −0.038575 (±1); third-order remainders +0.105127 / −0.100807 / +0.000858 / −0.000854; one-sd moves per the definition above, dt 1/12: up +1.014e-1, down −1.158e-1, mean −7.21e-3; 1/52: +1.140e-2 / −1.217e-2 / −3.84e-4; 1/252: +1.083e-3 / −1.115e-3 / −1.63e-5; 1/2520: +3.455e-5 / −3.488e-5 / −1.63e-7 | rtol 1e-10 vs oracle (printed digits as documentation); both instantaneous changes < 0; asymmetry ratio \|up − down\|/\|up + down\| < 0.05 at ±1 (0.0222) and < 0.2 at ±5 (0.1070); \|mean\|/max\|leg\| decreases as dt → 0 (0.062, 0.032, 0.015, 0.0047) |
| Hedging convergence data (non-slow test with reduced arguments: n_paths 2000, n_rebalances (16, 32, 64), one μ; the defaults ≈ 45 s are for the notebook, @slow test) | slopes 0.5 ± 0.1 per μ (MC values not pinned; documentation only: std(512) .1540 / .1423 / .1448) | as stated |
| VS F3 plot data (non-slow test with n_paths 2000, n 52; defaults ≈ 9 s for the notebook) | E[acc] lines equal `expected_accumulator`; caption contains "chosen" and names μ, r, q | rtol 1e-12 / exact |
| Captions name every parameter; labels per §0.5; no duplicate viz export names; `dlab.viz` imports no matplotlib | — | exact |
| Notebooks run headless and write their PNGs; printed numbers equal the oracle constants | — | rtol 1e-8 |

---

## 11. Lead integration tests and close-out (gate G10)
- **`tests/infra/test_p5_imports.py`.** Fresh-interpreter import of `dlab.models.paths`, `perpetuals`, `barriers`,
  `exercise`, `dlab.varswaps`, `dlab.structural`, `dlab.diagnostics`, `dlab.measures`; `import dlab` loads `varswaps` and
  `structural` and never `dlab.viz`, matplotlib or pandas; module-level import graph: `models.paths` imports none of
  `monte_carlo`, `merton`, `heston`; `measures` imports no `vol` / `greeks.bsm` / `data.schemas` / `exposure` at module
  level;
  `diagnostics` imports no `dlab.models` at module level; `varswaps` imports neither `exposure` nor `structures`;
  `structural` imports no `varswaps`; no package re-exports a function under a submodule name (`paths`, `perpetuals`,
  `barriers`, `exercise`, `conventions`, `notional`, `realized`, `fair_strike`, `mtm`, `hedging_sim`, `jumps`,
  `bs1973`, `warrants`, `rational_bounds`); the P3/P4 import-order pins stay green; viz export names unique.
- **`tests/infra/test_p5_labels.py`.** Smoke run of every new result type: valid `measure` or `measures` (never both), a
  units entry for every numeric field, `measures` keys name fields, `eq=False` on result types (the §0.5 list; the
  value/specification types listed there are exempt), no `gamma_usd`. `RouteResult` and `FreeBoundaryConditions` are
  checked for units only.
- **`tests/infra/test_p5_contract.py`.** The exit test written from this contract's text (P3/P4 pattern): R1 / D-inf /
  D-measure / R3 for every new public function (scalars → floats; (1,) stays (1,); ±inf raises naming the argument; MC
  `seed=None` replays), append-only signatures, and the Appendix A goldens re-asserted from `_p5_oracle` (not from the
  builders' tests).
- **Exports at G10.** `models/__init__`: append `paths, perpetuals, barriers, exercise` (imports and `__all__`);
  `black_scholes.__all__` gains `price_generalized` (B5). `diagnostics/__init__`: `rational_bounds_report, check_chain,
  check_snapshot, check_model, check_portfolio, BoundsReport, Finding, TolerancePolicy, CHECK_IDS`. `measures.__all__`:
  `mfiv_from_prices, MFIVResult, mfiv_term_structure, MFIVTermStructure, interpolate_total_variance,
  log_contract_variance, QuadratureVariance, algorithm_e, AlgorithmEResult` (B2 adds them to the module's `__all__`).
  `varswaps/__init__` (in this order: conventions, notional, realized, fair_strike, mtm, hedging_sim, jumps):
  `VarSwapTerms, to_var_points, from_var_points, to_vol_points, from_vol_points, expected_observations,
  vega_to_variance_notional, variance_to_vega_notional, payoff, tangent_payoff, linearization_gap, realized_variance,
  RealizedVariance, fair_strike_from_mfiv, fair_strike_from_prices, fair_strike_from_chain, FairStrike,
  mark_variance_swap, VarSwapMark, expected_accumulator, continuous_accumulator, AccumulatorExpectation,
  option_hedge_sim, HedgeSimResult, hedge_error_study, HedgeErrorStudy, log_contract_replication,
  LogContractReplication, jump_bias, JumpBias`. `structural/__init__` (bs1973, warrants): `structural_value,
  StructuralResult, CompoundOptionError, warrant_price, warrant_price_doubling, warrant_price_from_equity,
  WarrantResult`. `dlab/__init__`: `from . import varswaps, structural` after `structures`; `__all__` gains
  `"varswaps", "structural"` after `"structures"`. `viz/__init__` `_EXPORTS` gains the §10 names.
- **Full suite** on both venvs with `-W error::RuntimeWarning`, then `tools/trace_check.py`.
- **Docs.**
  - `CHANGELOG.md` v0.6.0: new modules; behaviour changes (MFIV label "Q" → "Q-model-free"; non-bracketing grids raise;
    `implied_variance` float; docstring fix; `diagnostics` module → package with an unchanged import path; American
    binomial/FDM single-option diagnostics gain boundary keys; FDM auto-grid `auto_grid_long_maturity` diagnostic
    (prices unchanged); the bsm σ = 0 warning fix); the ERRATA additions and count changes; known limitations (FDM auto
    grid at long maturity, now flagged; bridge with jumps approximate; capped-swap MTM NaN; swap vega not in exposure;
    barrier vega/theta/rho None; q-put σ = 0 raises; CRR boundary at τ = T not resolvable; MC bump checks smoke-only);
    docs touched (including `docs/papers/*` cross-links and `ROADMAP.md`); the owner questions §14.
  - `IMPLEMENTATION_PLAN.md`: tracker row 5 complete (version, test counts on both numpy); header and §1.4 counts; **P5
    deviations**: (1) path engine in `models/paths.py` (V1); (2) `data.synthetic.gbm_paths` not delegated (wiring
    equality instead); (3) `price_generalized` delegates to bsm at flat equivalents, spec argument order, keyword `tau`;
    (4) boundary keys `exercise_boundary_curve` / `boundary_at_valuation`, single-option calls only (M8); (5) `api.py`
    unchanged; (6) MFIV new functions with a legacy superset dict; (7) BS-73 discrete-hedge study lives in
    `varswaps.hedging_sim`; (8) escrowed lattice in `exercise.py` (M9); (9) VS Figure 5 deferred to P7; (10) barrier
    Greeks delta/gamma only; (11) figure folders `variance_swaps`, `merton1973`, `bs1973`; (12) ERRATA VS-15's default
    μ = r − q overridden by the explicit-drift rule (μ required, V2); (13) the spec's parity "gate" ships as
    `parity_gate="flag"` by default (if the owner keeps it, §14 #30); (14) signature departures from the AGENTS head
    (§0.3 table); (15) the hedge P&L gamma/allowance split is opt-in (`decompose=True`, §14 #35); (16) VS.C06 min-OI
    filter not implemented (no OI field); (17) BS v1 §3.5 payout-yield comparative static deferred (§13).
  - `docs/TRACEABILITY.md`: rows TR-P5-01 … (suggested split: path engine; bridge/knock-out MC; MFIV strip/label/
    bracketing; MFIV diagnostics; chain/term structure/American guard; quadrature; Algorithm E; varswaps conventions +
    notional; realized; fair strike; MTM; hedging sim + E[acc]; hedge-error study (BS.C18); log-contract replication;
    jump bias; price_generalized; Eq. 52 + [X] q-put; Eq. 46 + ODE; Eq. 55/57; Eq. 62; router; escrowed lattice;
    FreeBoundaryConditions + boundary diagnostics + long maturity; check_chain; check_model / check_portfolio;
    BoundsReport/TolerancePolicy; structural; warrants; BS-73 Figure 1 + illustration; VS figures; Merton figures;
    notebooks; `_p5_oracle`; imports/facade; exit test; bsm fix; diagnostics migration; parity gate; FDM auto-grid
    warning). Set TR-BASE-09 implemented, TR-P2-14 (escrowed lattice) implemented, the spec-phase map rows for
    VARIANCE_SWAPS (→ "P5 | P5 | P7 (convexity) | P5, P6 (VRP tie-in), P7 (F5)") / MERTON_1973 / BLACK_SCHOLES_1973 /
    HESTON_PQ_BOX (MFIV) / DEFINED_OUTCOME (Algorithm E synthetic; fund chain data-gated). Every ME id ME-01 … ME-26
    has a row (ME-08, -09, -11, -14, -15, -23, -26 partially closed earlier); every VS id VS-01 … VS-23 appears in a
    TR-P5 row or is marked deferred / doc-only (VS-08, VS-19 → P7; VS-20 doc-only); every P5 BS id (BS-01, -02, -06,
    -07, -12, -13, -15, -16, -18, -20, -21, -22, -24, -25) appears in a TR-P5 row. Measured performance numbers
    (`price_generalized` 1e4 rows; `check_chain` 10 × 100) go in the relevant rows.
  - `docs/conventions.md` §10 (variance swaps, MFIV, path engine, Merton-73, structural: V/M/C rules, labels, units,
    model_ids, the §0.3 signature-departures table, the FDM auto-grid domain); `docs/audits/bs1973_audit.md` §6 P5
    rows → met with evidence; `README.md`; `docs/contracts/phase5_contract.md` (archive of this file); `_version.py`
    0.6.0; regenerated figures (sole owner).
  - **BS.C19 and SPEC_MERTON §10.5 (targeted edits, lead only).** `docs/papers/1973-black-scholes-pricing-of-options.md`:
    a "dlab implementation" section cross-linking dotted names and TR-P5 ids (structural, warrants, Figure 1,
    hedging illustration and study) plus a short results note. `docs/papers/1973-merton-rational-option-pricing.md`:
    the same cross-link section and a §2.7 mapping table, one row per item (8), each to a shipped module or an
    explicitly deferred phase: (1) Theorem 2 → `models.exercise.route`; (2) invariant suite → `dlab.diagnostics`
    battery; (3) dividend policy → `exercise.escrowed_binomial_price` + router (continuous q since P1/P2); (4) P(τ)
    and integrated variance → `black_scholes.price_generalized` (GARCH-projected variance → P6/P7); (5) exercise
    boundary → boundary diagnostics + perpetuals; (6) barriers → `models.barriers` + `paths.knock_out_call_mc` (FDM
    absorbing-boundary solver deferred); (7) corporate-liability lens → `dlab.structural` (Merton 1974 deferred);
    (8) P/Q architecture → measure labels (conventions §4).
  - **`ROADMAP.md`** (VS.C17): an entry for variance swaps and `docs/variance-swaps-reference.md`.
- One local commit; no push.

---

## 12. Builders, order, commands, working rules

### 12.1 File ownership (disjoint; nobody edits another builder's file)
| builder | source files (new [N] / extend [X]) | test files (new, under `src/dlab/tests/`) |
|---|---|---|
| **Lead** | G0: `git mv diagnostics.py → diagnostics/rational_bounds.py` (verbatim) + `diagnostics/__init__.py` [N]; `varswaps/__init__.py`, `structural/__init__.py` [N] (docstring + `__all__ = []`); test package `__init__.py` files (§1.2); `tests/_p5_oracle.py` [N]; ERRATA §0.4 + counts + the id map (one find/replace in this file); `docs/runbooks/phase5_data_gated.md` [N]; `greeks/bsm.py` [X] (§9.2 one-line fix only, §1.6). G10: `diagnostics/__init__.py`, `varswaps/__init__.py`, `structural/__init__.py`, `models/__init__.py`, `src/dlab/__init__.py`, `viz/__init__.py` [X] (exports only); `CHANGELOG.md`, `IMPLEMENTATION_PLAN.md`, `docs/TRACEABILITY.md`, `docs/conventions.md`, `docs/audits/bs1973_audit.md`, `README.md`, `ROADMAP.md` (VS entry), `docs/papers/1973-black-scholes-pricing-of-options.md` and `docs/papers/1973-merton-rational-option-pricing.md` (targeted cross-link sections and the §2.7 table, §11), `docs/contracts/phase5_contract.md`, `_version.py`, regenerated `docs/figures/{variance_swaps,merton1973,bs1973}/*` | `infra/test_p5_oracle.py`, `infra/test_p5_imports.py`, `infra/test_p5_labels.py`, `infra/test_p5_contract.py`, `varswaps/test_varswaps_hygiene.py`, `structural/test_structural_hygiene.py`, `merton73/test_eq46_hygiene.py`, `greeks/test_bsm_sigma0_warning.py` (G0); targeted Edit of `infra/test_repo_hygiene.py` (facade list gains `varswaps`, `structural`) |
| **B1** paths | `models/paths.py` [N] | `paths/test_paths_gbm.py`, `test_paths_abm.py`, `test_paths_merton.py`, `test_paths_bridge.py`, `test_paths_batching.py`, `test_paths_input_policy.py`, `test_barrier_harness.py` |
| **B2** MFIV | `measures.py` [X] | `measures/test_mfiv_strip.py`, `test_mfiv_diagnostics.py`, `test_mfiv_convergence.py`, `test_mfiv_chain.py`, `test_log_contract_quadrature.py`, `test_algorithm_e.py`, `test_cboe_worked_example.py` (skipped) |
| **B3** varswaps core | `varswaps/conventions.py`, `notional.py`, `realized.py`, `fair_strike.py`, `mtm.py` [N] | `varswaps/test_conventions.py`, `test_notional.py`, `test_realized.py`, `test_fair_strike.py`, `test_mtm.py` |
| **B4** sims, jumps | `varswaps/hedging_sim.py`, `varswaps/jumps.py` [N] | `varswaps/test_expected_accumulator.py`, `test_hedging_sim.py`, `test_hedge_error_study.py`, `test_log_contract_replication.py`, `test_jump_bias.py` |
| **B5** Merton-73 closed forms | `models/black_scholes.py` [X] (`price_generalized`, `__all__`), `models/perpetuals.py`, `models/barriers.py` [N] | `merton73/test_price_generalized.py`, `test_perpetual_put.py`, `test_perpetual_put_q.py`, `test_perpetual_call_dividend.py`, `test_eq46_ode.py`, `test_barriers.py`, `test_callable_warrant.py`, `test_vanilla_vega_vs08.py` |
| **B6** exercise | `models/exercise.py` [N]; `models/binomial.py`, `models/finite_difference.py` [X] (boundary diagnostics and the FDM auto-grid warning only; prices bit-identical) | `exercise/test_router.py`, `test_router_property.py`, `test_escrowed_lattice.py`, `test_free_boundary.py`, `test_exercise_boundary.py`, `test_long_maturity.py` (incl. the FDM auto-grid regression test) |
| **B7** bounds battery | `diagnostics/rational_bounds.py` [X after G0] (new code below the verbatim legacy function) | `diagnostics/test_bounds_report.py`, `test_check_chain_european.py`, `test_check_chain_american.py`, `test_check_chain_normal.py`, `test_check_chain_mc.py`, `test_check_model.py`, `test_check_portfolio.py` |
| **B8** structural | `structural/bs1973.py`, `structural/warrants.py` [N] | `structural/test_structural_value.py`, `test_structural_numerics.py`, `test_structural_limits.py`, `test_structural_statics.py`, `test_coupon_refusal.py`, `test_warrants.py`, `test_warrant_battery.py` |
| **B9** figures | `viz/varswaps.py`, `viz/merton1973.py`, `viz/bs1973.py` [N]; `notebooks/variance_swaps.py`, `notebooks/merton1973.py`, `notebooks/bs1973.py` [N] (figures to `$DLAB_FIGURE_DIR` / `tmp_path` only); `docs/variance-swaps-reference.md` [N] | `viz/test_varswaps_plot_data.py`, `test_varswaps_figures.py`, `test_variance_swaps_notebook.py`, `test_merton1973_plot_data.py`, `test_merton1973_figures.py`, `test_merton1973_notebook.py`, `test_bs1973_plot_data.py`, `test_bs1973_figures.py`, `test_bs1973_notebook.py` |

**Nobody edits:** `monte_carlo.py`, `merton.py`, `heston.py`, `approximations.py`, `api.py`, `core/*`, `data/*`,
`exposure/*`, `attribution/*`, `structures/*`, `greeks/units.py`, `greeks/numerical.py`, `vol/*`, `_util/*`, `specs/*`
(the lead's ERRATA append excepted), `tests/test_measures.py`, `tests/diagnostics/test_rational_bounds.py`,
`tests/_p3_oracle.py`, `tests/_p4_oracle.py`. `greeks/bsm.py` is lead-only (G0, §1.6).

### 12.2 Dependency order (a builder may start independent parts early, tests first against `_p5_oracle`, but integrates only after its gate)
0. **G0 (lead, before any builder starts):** branch from the P4 close-out commit; diagnostics migration proven green on
   both venvs (§1.1); new package and test-package `__init__` files (§1.2); hygiene scans (§1.3); `_p5_oracle` + self-test
   (§1.4); ERRATA §0.4 + counts + the published id map applied to this file (§0.4); runbook; the bsm σ = 0 fix with its
   regression test (§1.6). Verify `[plot]` is installed in `.venv`.
1. **Wave 1 (parallel, after G0).**
   - **B1** → G1 (paths; the Eq. 55 lattice uses oracle constants).
   - **B2** → G2 (regression test first, then strip, diagnostics, chain incl. parity gate, quadrature, Algorithm E).
   - **B3**: conventions, notional, realized, mtm (no MFIV dependency).
   - **B4**: `expected_accumulator`, `continuous_accumulator`, GBM parts of `option_hedge_sim` / `hedge_error_study` /
     `log_contract_replication` on `data.synthetic.gbm_paths`; jump-bias analytic part.
   - **B5** → G5. **B6** → G6 (router, lattice, boundary, FDM auto-grid warning; long-maturity tests against oracle
     constants). B6 prepares its `binomial.py` / `finite_difference.py` changes against scratch copies and lands them
     in **one** step (one sequence of Edits, then the legacy pricing, exposure and P4 structures suites on both venvs);
     G6 is announced only when that suite is green and the bit-identical price check is reported.
   - **B7** (wave 1 part): `BoundsReport`, `TolerancePolicy`, European / normal-mode / MC chain checks, `check_portfolio`,
     and `check_model` on BS, Heston, Merton, BAW, BjS (engines nobody edits in P5).
   - **B8** → G8 (structural, warrants).
   - **B9**: plot data that needs only existing APIs (VS F1 kernels after B3's notional lands, ME F1 via bsm, BS-73
     Figure 1 and the hedging illustration via bsm), plus `format_*` stubs against the contract types.
2. **Wave 2.**
   - After **G2**: **B3** `fair_strike` → G3; **B4** jump-bias numerical strip.
   - After **G1**: **B4** switches simulation to `simulate_paths` and adds Merton paths → G4; **B1** wiring test vs
     `down_and_out_call` after G5.
   - After **G6**: **B7** American chain checks on CRR/escrowed lattices, `check_model` on CRR, LR, FDM and MC, and the
     B8/B18 router-based checks → G7; **B6** optional wiring vs `perpetuals` after G5.
3. **Wave 3 (after G1–G8).** **B9** → G9: all figures, notebooks, the reference doc.
4. **Lead integration (G10):** §11.

### 12.3 Commands
- **Project venv** (numpy 2.5.5, `[test]` + `[plot]`), from Git Bash:
  `cd <repo> && .venv/Scripts/python -m pytest -q <paths>`.
- **numpy-1.26 floor** (numpy 1.26.4, scipy 1.11.4; no matplotlib, pandas or hypothesis), from Git Bash:
  `cd <repo> && PYTHONPATH=src <scratch>/venv126/Scripts/python -m pytest -q -p no:cacheprovider <paths>`.
  - Windows form: `PYTHONPATH=src <scratch>\venv126\Scripts\python -m pytest -q -p no:cacheprovider <paths>`.
  - Figure and notebook tests skip there; plot-data tests run. `Generator.spawn` exists on numpy ≥ 1.25 (both venvs).
- **Before finishing:** both venvs with `-W error::RuntimeWarning`, then `.venv/Scripts/python tools/trace_check.py`.
- **Notebooks:** `.venv/Scripts/python notebooks/<name>.py` with `DLAB_FIGURE_DIR` set to a scratch folder while
  iterating.

### 12.4 Working rules for every builder (as Phase 4 §13.4, plus Phase 5 items)
- **Tests first.** A failing test before every behaviour, then implement. Bug fixes (MFIV K0, bsm warning): the
  regression test reproduces the defect on the unmodified code first. Module docstrings carry purpose, equations (paper
  equation numbers), units, a `Sources:` line (spec §, catalog card, ERRATA ids incl. §0.4) and limitations; tag per
  §0.5; replication tests marked `replication` (exact or approximate).
- **File ownership** (§12.1). New tests go in new files you own. Never edit `specs/*`, `CHANGELOG.md`,
  `IMPLEMENTATION_PLAN.md`, `docs/TRACEABILITY.md`, `docs/conventions.md`, `README.md`, `specs/ERRATA.md`, any package
  `__init__.py` owned by the lead, `src/dlab/__init__.py`, or another builder's files. B2 may edit `measures.__all__`;
  B5 may edit `black_scholes.__all__`.
- **Concurrent edits.** Run your own tests and the legacy tests of modules you touch (B2: `tests/test_measures.py` and the
  P4 battery anchors; B6: `tests/pricing/*`, `test_pricing_core.py`, `test_models_and_statarb.py`, `tests/exposure/*`,
  `tests/structures/*`; B7: `tests/diagnostics/*`). Run the full suite at the end and REPORT, without fixing, failures in
  files you do not own.
- **Frozen signatures.** Public signatures here are frozen. If one cannot be implemented as written, stop and report to
  the lead with evidence. Never reorder existing arguments; append keyword-only.
- **Golden values** come only from `_p5_oracle`, `_p3_oracle`, `_p4_oracle`, the repo Lewis oracle, in-test scipy or exact
  arithmetic. Never from the code under test, and never from the engine an adapter wraps when testing that adapter's
  numbers. Wrapper-vs-wrapped comparisons are **wiring tests** (`test_wiring_*` or said in the docstring), paired with an
  oracle value check elsewhere. Synthetic-recovery tests may build inputs with the code under test; the planted value is
  the golden.
- **Monte Carlo tests.** Independent seeds per cell (`independent_seeds`), Bonferroni z over the cells of a test
  (`assert_mc_within(n_tests=...)`), heavy-tailed estimators (realized variance with jumps) at ≥ 1e5 paths; never a
  3-SE band over many cells (ME-21). Seeds are fixed so the suite is deterministic.
- **Tolerances.** `assert_close` with atol/rtol; never exact float equality ("deterministic" means rtol 1e-15);
  convergence as an order (`loglog_slope`), two-sided; spec 4- or 6-dp strings are documentation (S15).
- **Typed errors.** Assert exception classes and attributes (`CompoundOptionError`, ValueError naming the argument).
  Never match another builder's message text.
- **Engine pitfalls (enforced in review).**
  - `models/paths.py` imports nothing from `monte_carlo`, `merton`, `heston`; Merton's m is computed inline.
  - Always pass Merton `lam`, `mu_j`, `delta`; Heston by keywords, never u_max / n_nodes; FDM one strike per call.
  - `implied_vol` results unpacked and reshaped (not R1).
  - Eq. 46 only via gammaincc (no hyp1f1 / hyperu / Kummer). Eq. 55 b = 0 has its own branch (the formula is NaN there).
  - The router checks just before every ex-date and at every pillar; reuse the `approximations` flat gates.
  - No new engine keyword on `binomial` / FDM (`PricerSpec` reads engine signatures); `finalize` never reshapes extras
    in array mode, so build extras at the broadcast shape.
  - `hedged_pnl_ledger` refuses non-P labels and non-positive spots but **not** ABM paths: the varswaps wrappers refuse
    ABM themselves (V14). Pass P-labelled paths with explicit μ.
  - `filter_quotes`' spread rule is off on the MFIV chain path (it removes zero-bid rows); the parity gate reuses
    `exposure.quality.parity_quality` by lazy import (V7).
  - CRR / FDM boundary: tie margin 64·eps·max(K, S), ME-26 gate first, same-parity monotonicity (§7.4).
  - ERRATA ids in `Sources:` lines are the ones in the G0 id map; BS-13 is the warrant rule, never the hedging study.
  - MFIV: legacy keys, positional signature and default numerics are pinned by the P4 battery anchors.
  - Legacy `rational_bounds_report`: body and the 11 check names verbatim.
  - Variance-swap unit factors only via `varswaps.conventions` (hygiene scan).
- **Dependencies.** numpy + scipy only in library code. No pandas or matplotlib outside `dlab/viz` / `notebooks/`. No
  `np.trapezoid`, `np.trapz`, `np.math`, `nansum`, `nanmean`; no `mpmath`, no `hypothesis`. Code runs on numpy 1.26 and
  2.x and scipy 1.11 (no newer-only APIs; `.ravel()` on `np.unique` inverses).
- **Validation and shapes.** R1 for closed forms and kernels; Python floats for result scalars; arrays read-only.
  Invalid input raises ValueError naming the argument; solvers raise or return NaN plus a code, never an unverified root.
- **Runtime.** Non-slow tests ≤ 5 s each; mark longer ones `slow` and keep a non-slow reduced version of every check.
  Report measured timings against the contract's numbers.
- **Housekeeping.** Do not commit, push or install packages. Write helper scripts with the Write tool into the scratchpad
  (bash heredocs have misbehaved here) and keep the repo clean.
- **Final report.** Implemented dotted names, test node ids (`<path under src/dlab/tests>::<test>`) and ERRATA ids for the
  lead's TR-P5-NN rows; limitations; measured timings; any legacy-test edits; suite failures in files you do not own.

---

## 13. Deferred (explicitly not Phase 5)
- **Data-gated** (skipped test + runbook §1.5): CBOE VIX white-paper worked example and the 30-day VIX print (CBOE strip
  fixture); real index or single-stock chains (MFIV term structures on market data, the bounds battery on live
  snapshots); Algorithm E on a fund's own chain (DO.C19 real run).
- **Variance-swap extensions → P7:** vol-swap convexity adjustment (VS.C11; exact CIR Laplace benchmark; VS-08, VS-19)
  and VS Figure 5 (Jensen gap under Heston); capped-swap pricing (VS.C13; needs a vol-of-vol model); Heston paths
  exposing ∫v dt; smile interpolation of market quotes for the quadrature cross-check (needs `vol.surface`).
- **Swap vega into exposure** (VS.C14): needs an Instrument/Book path for non-option rows and a new `vega_kind` /
  `vol_basis` (P7 at the earliest; §14 #10).
- **VRP** monitor, `PForecastProvider`, matched-total-variance VRP time series (HP.C11, VS.C15, HP-21) → P6.
- **QuoteLadder / LadderPricer** and their bounds integration (DO.C03, DO.C07, DO.C14) → P6.
- **MC control variates** with an SE ladder (MS.C09, MS-05) → P7. LSM American MC, Andersen QE, Bates, Kou → deferred.
- **ABM consumers** (Bachelier first passage, take-profit, BA.C12 acceptance beyond the engine) → P8; the Bachelier pricer
  and normal IV → P8 (the battery's normal mode uses an oracle).
- **Merton-73:** BoundsReport HTML/Flask rendering (ME.C21); B16 inequalities (15)–(16) with a borrowing curve P′; B14 on
  data; up-and-out, rebate and put barriers; a generalized-carry (Reiner-Rubinstein) barrier [X]; the [X] perpetual call
  with q; the constant-dollar-dividend router condition under a non-flat curve; a curve-roll theta for
  `price_generalized`; PSOR/LCP and LSM consumers of `FreeBoundaryConditions`; routing American BS through `dlab.api`
  (§14 #16); fixing the FDM auto grid at long maturities (P5 only flags it, M11; §14 #18).
- **BS-73:** the (E, σ_E) → (V, σ_V) structural inversion (Merton 1974); coupon bonds as compound options (refused);
  multiple debt classes; a payout yield q_V on firm assets — **this drops a stated paper comparative static, BS v1 §3.5
  "larger dividends shift value from bondholders to stockholders"** (goldens exist: D 57.5330727969 / 56.1059147955 /
  53.4857230139 at q_V 0 / .02 / .05; deferred because "equity" with payouts needs a definition, call only or call +
  PV of payouts, i.e. whether E + D = V or V·e^{−q_V T}; §14 #33); warrant Greeks, non-1:1 conversion, American
  warrants; Leland cost-adjusted vol; the Black-Scholes (1972) empirical work.
- **Chain data quality:** a minimum open-interest filter (VS.C06): `OptionChainSnapshot` has no OI field (§14 #34).
- **Day counts** other than ACT/365F; SQL/Flask persistence of marks, MFIV series and reports.

---

## 14. Open questions for the owner (lead defaults apply until answered)
1. **Path engine location (V1).** Default `dlab.models.paths`; alternative: extend `monte_carlo.py` as the plan says
   (needs care with the pinned argument heads, the Asian stream and the merton/heston import of its helpers).
2. **Variance-swap units (V8, V12).** Default: contract units inside `varswaps`; `vol_vega` raw per 1.00 decimal fair vol
   (9,512,294.2450 at inception, r 5%), per-vol-pt display (95,122.94) only through `greeks.units`. Alternative: report
   the per-vol-pt vega as the primary field (the contract's own unit).
3. **Disruption policy (V9).** Default divisor A/N_exp; A/N flagged `divisor_actual_n`. Example: N_exp 4 vs N 3 gives
   378.03 vs 504.04 var pts. Confirm, or which ISDA convention the desk uses.
4. **MTM measure mixing (V11).** Default: realized-to-date inside the MTM is a "traded" fixing; the value is
   ("traded", "Q-model-free"). Alternative: label it P and refuse to sum (no MTM value).
5. **Basis (V10).** Confirm A = 252 and N_rem from `busdays_between(inclusive="end")` with an explicit holiday list (the
   P2 default `inclusive` also awaits confirmation), and the weekend-variance assumption.
6. **MFIV behaviour changes (V5).** Accept the label change to "Q-model-free" and raising on non-bracketing grids (vs NaN
   plus a diagnostic in the array function)?
7. **Forward source (V7).** Default `"snapshot"` (supplied F, else S e^{(r−q)τ}). Should real index chains default to
   the OLS parity forward? CBOE's min-|C − P| forward is not implemented.
8. **Wing policy (V6).** Default `"none"`; the flat-edge truncation estimate is always reported (exact under flat vol,
   ≈ 12% low on the tested skew). Confirm.
9. **Term-structure interpolation.** Shipped as optional [X] (linear in total variance; extrapolation raises). Keep, or
   defer with the CBOE fixture?
10. **Swap vega in exposure** (VS.C14). Deferred to P7 with a new vega_kind / vol_basis. Confirm.
11. **Capped swaps (V13).** Mid-life MTM NaN with a P7 diagnostic. Confirm.
12. **Near-expiry gamma (V14).** No capping (P3 ledger behaviour). The spec's "cap or exclude last steps" would be an
    opt-in `exclude_last_steps` argument. Wanted?
13. **`price_generalized` (M3).** Spec argument order with keyword `tau`; theta = flat-equivalent constant-zero-rate
    roll. Confirm, and whether a curve-roll theta is needed.
14. **Perpetual put domain (M7).** r ≤ 0 raises; Eq. 52 σ = 0 → (K − S)+; the [X] q-put raises at σ = 0. Confirm, or
    implement the deterministic q-limit.
15. **Barrier signature (M6).** `down_and_out_call(S, K, T, r, sigma, *, b, eta=0.0, greeks=False)`, q = 0 only, S ≤ B(T)
    → 0 flagged. Alternative: an [X] Reiner-Rubinstein generalization with q; ValueError below the barrier.
16. **`dlab.api` routing (M4).** Default: unchanged (the router is a pure function). Alternative: route American
    `black_scholes` through `exercise.route` (EUROPEAN_EXACT → BS price with the reason; else ValueError). A behaviour
    change.
17. **Escrowed lattice (M9).** Default: library function in `exercise.py`. Alternative: test oracle only, or a
    `binomial.price(dividends=...)` mode.
18. **FDM auto grid at long maturity (M11).** Default (Revision 2): prices unchanged, a diagnostics warning
    `auto_grid_long_maturity` when an auto-sized grid runs at T > 10 or σ√T > 2 (European and American; the European
    call reaches C = 113.6 > S at T = 1000); tests pin explicit grids. Alternatives: fix the auto grid (scale n_time
    with T and the domain with σ√T: a price change for long-dated FDM runs), or return NaN plus the diagnostic outside
    the validated domain.
19. **Bounds tolerance floors (M10).** Defaults: model mode 1e-10·S; market mode max(1e-6·S, half-spread band) (as
    `parity_quality`). Add an absolute tick floor (e.g. half a cent)?
20. **Legacy `rational_bounds_report`.** Default: frozen verbatim (its parity floor max(tol, 1e-6·S) differs from the
    new policy). Alternative: delegate to `check_chain`.
21. **Normal-model check list (M10).** Disable B7, B17 Cor. 1, B9, B12′ and the American S/K upper bounds; keep the rest.
    Confirm.
22. **B15** shipped as optional `check_portfolio` (single expiry, European). Confirm.
23. **Structural spread limits (C3).** Default +inf flagged at V = 0 and at T = 0 with V ≤ F. Alternative: NaN with code
    `spread_undefined`.
24. **Warrant API names (C5).** `warrant_price` [X], `warrant_price_doubling`, `warrant_price_from_equity`. Confirm.
25. **Figure parameters.** BS-73 Figure 1: K 20, r 5%, σ 30%, T (1.5, .75, .25) (chosen; C6). Merton-73: E 100, r 5%,
    σ 30%, τ {.25, 1, 5}, d 3, b .7. Variance swaps: K 20, N_vega 100,000, S 100, T .5, σ .2. Confirm or replace.
26. **BS-73 hedging convention (C7).** Short call (N = −1), P&L future value at T. Confirm.
27. **Algorithm E (DO.C19).** Synthetic pipeline shipped; the fund-chain run is data-gated. Confirm.
28. **ERRATA.** Accept BS-24, BS-25 and the §0.4 clarifications as written?
29. **Model ids** (`black_scholes:generalized`, `merton73:*`, `binomial:crr_escrowed`, `paths:*`, `bs1973:*`) for
    conventions §4/§10. Confirm the strings.
30. **Parity gate default (V7; SPEC_variance_swaps §9, VS.C06 "data-quality gate").** Default `parity_gate="flag"`
    (report breaches using `parity_quality`'s tol = max(1e-6·S, k·Σ half-spreads), remove nothing). Alternatives:
    `"drop"` (exclude breaching strikes) or `"raise"` (fail the expiry) as the default. If "flag" stays, it is recorded
    as P5 deviation (13).
31. **Credit spread (BS v2 §8 Phase 3, §10.4).** Default: always shipped as an [X] output of `structural_value` (BS-25
    numerics). Alternative: behind a flag.
32. **Discount source for fair strike and MTM (SPEC_variance_swaps §7, unresolved).** Default: the snapshot's flat r
    (`snapshot.discount_factor()`) for the strip, and a supplied DF or a `DiscountCurve` observed at the mark date for
    the MTM. Box-implied or OIS curves are not built in P5.
33. **Structural module purpose (BS v2 unresolved #6).** Default: `dlab.structural` is a reference implementation of the
    paper's results (V, σ_V as inputs); the (E, σ_E) → (V, σ_V) inversion that production use would need is out of
    scope; the payout yield q_V is deferred until the equity definition with payouts is chosen (§13).
34. **Minimum open interest (VS.C06).** Default: out of scope (no OI field on `OptionChainSnapshot`; adding one is a P2
    schema change). Confirm, or schedule the schema field.
35. **Hedge P&L decomposition (VS.C09).** Default `option_hedge_sim(decompose=False)`: the gamma / allowance split is
    opt-in because it re-evaluates Γ_I and doubles the runtime. Alternative: on by default.

---

## Appendix A. Golden index (provenance labels)
Labels: **R-exact** (closed-form or deterministic replication of a spec/paper number), **Corrected** (the spec number is
wrong; ERRATA id), **Derived** (independently computed, not a spec anchor), **MC** (Monte Carlo target; asserted only
within bands), **Measured** (dlab behaviour, not a golden source).

| id | content | label | where |
|---|---|---|---|
| G01–G03 | realized 504.0378029963 / accrual / 378.0283522472 (A/N_exp) | R-exact (VS-01) / Derived | §4.6 |
| G04 | additivity 142.9990367982 vs 74.4133789781 (replaces VS-01's unseeded example) | Corrected | §4.6 |
| G05, G10 | notional 2,500; payoff/tangent/gap table; cap 5,250,000 | R-exact (VS1, VS2, VS14) | §4.6 |
| G06, G07 | MTM 186,250 / 181,651.471115; mid-life 35,047.253745 / 35,028.055031 (calendar τ 5/365; Revision 1's 3/252 value 35,030.568550 retired, VS-12) | R-exact (VS-04) / Derived | §4.6 |
| G08 | basis 394.5205479452 (19.8625413265); ±1.369863% / 1.388889% | R-exact (VS-04, VS-12) | §4.6 |
| G09 | vega 95,122.942450 /vol pt (raw 9,512,294.2450); bump 102,500; central 100,000; seasoned 43,888.946041 | R-exact (VS-05) | §4.6 |
| G11 | log-contract quad 0.04000000000000 | R-exact (VS-02) | §3.4 |
| G12 | strips 0.04000809 / 0.04085333 / 0.03502052 (0.03525065) / 0.03501739 / 0.04000032 | R-exact (VS-03) | §3.4 |
| G13 | ΔK bias +8.533e-4 … +2.020e-6, slope 2 (VS-03 ΔK 2.5 is +2.10e-4) | Corrected (clarification) | §3.4 |
| G14, G15 | HP-09: [80,125] −1.433e-3; Heston E 0.0526424112, +8.087e-6 / −3.218e-4 / −7.942e-3 | R-exact (HP-09, HP-20) | §3.4 |
| G16 | VS-10 strip 0.0399970 vs ATM IV 0.17482 | R-exact | §3.4 |
| G17 | truncation/discretization split and estimates | Derived | §3.4 |
| G18 | monotonicity Δσ² 1.602055e-5 | R-exact (VS-18) | §3.4 |
| G19 | K0 fallback −0.003215 (pre-P5) | Measured (defect) | §0.3 V5, §3.4 |
| G20, G21 | jump bias analytic and numerical strips | R-exact (VS-09) / Corrected (catalog VS.C12) | §5.2 |
| G22, G23 | MS-04 14.500570 (BS 8.916037); MS-17 10.290031 vs 9.413403 | R-exact | §2 |
| G24 | Merton path targets 0.0525026816 (0.0525001426; n 6 0.0525563142); Var ln S_T 0.02625; κ3 −8.75e-4; κ4 4.65625e-4; ATM call 6.285379 | Derived / MC | §2 |
| G25 | GBM E[S_t] 117.3510871, Var 0.18; RV 0.0400035714 | Derived / MC | §2 |
| G26 | DOC 8.13881055 (vanilla 11.12376193); BGK 9.574008 / 8.923283 / 8.519040 | R-exact / [H] | §2 |
| G27 | ABM touch 0.31731051 / 0.41834564 | R-exact (BA.C12) | §2 |
| G28 | E[acc] 0.996305 / −0.995804 / 0.959078 / 0.923208 / 0.997953; continuous 0.995773 / −0.996395 / 0.952951 / 0.920204 / 0.997267 | Derived (VS-15 clarification) | §5.2 |
| G29 | Derman-Kamal 0.9794 / 0.4897 / 0.2224 (MC sd 0.9228 / 0.4797 / 0.2211) | [H] / MC | §5.2 |
| G30 | log-contract exact rms vs RV / vs σ² | Derived (VS-07) | §5.2 |
| G31 | Fig 2 per-strike ΓS² and aggregate e^{−rT} (continuous; discrete on arange(10, 1000, .5)) | Corrected (VS-11 clarification) | §10 |
| G32 | BS vega 27.5363999703 | R-exact | §6.4 |
| G33 | Algorithm E mass 1.00000000, mean 768.233832, MFIV 0.02560028 / 0.02661798 | Derived | §3.4 |
| G34 | RNG batch invariance and `Generator.spawn` on numpy 1.26.4 and 2.5.5 | Measured | §0.3 V3 |
| GV-ME-01–03b | generalized BSM 10.450583572186; curve case 10.873892470166 / 10.443452735116; Greeks; escrow 53.1665 | R-exact / Derived | §6.4 |
| GV-ME-04 | ME-13 tails, c = 64 | Corrected (ME-13 clarification) | §6.4 |
| GV-ME-05, 05b | Eq. 52 23.2146791256, C* 52.6315789474; CRR-5000 100 y 23.204934 (−0.042%); 50 y 23.116087 | R-exact (ME-25, ME-02) | §6.4, §7.5 |
| GV-ME-06 | [X] q-put roots, S*, values; CRR T 200 y | Derived | §6.4 |
| GV-ME-07–09 | Eq. 46 values, limits, homogeneity, ODE | R-exact (ME-01, ME-10, ME-12, ME-20) | §6.4 |
| GV-ME-10–13 | Eq. 55 cases (incl. δ̄ < 0), edges, shape; Eq. 57 values; τ → ∞ bound | R-exact (ME-03, ME-04, ME-19, ME-22, ME-25) / Corrected (ME.C08) | §6.4 |
| GV-ME-14 | Eq. 62 with the ME-05 domain; in-domain homogeneity example | R-exact / Corrected (ME-10 clarification) | §6.4 |
| GV-ME-15–19 | router goldens (ME-06, ME-08, flat negative rate, Eq. 11, ME-26) | R-exact / Derived | §7.5 |
| GV-ME-20 | Kim IE boundary C(1) 69.1241, C(.5) 74.0887, C(.1) 84.2030 (N 1000: 69.1241 / 74.0886 / 84.2028); IE at the CRR-5000 earliest step τ 0.9826: 69.2507 (CRR 69.13495, step 87); CRR-5000 C(.5) 73.678, C(.1) 83.678; CRR-20000 73.991 / 84.034 (Revision 1's "CRR C(1) 69.135" was the first-crossing artefact at τ < 1) | Derived | §7.5 |
| FDM-auto | auto-grid domain: worst error 4.2e-4·S inside T ≤ 10, σ√T ≤ 2; up to 6.7e-2·S outside; European call 99.798390 (T 100), 113.636074 (T 1000) | Measured (defect) | §0.3 M11, §7.4 |
| GV-ME-21–25 | brackets (continuous and discrete dividends), weak slopes, MS-28, B18 premia, B9/B4 gates | R-exact (ME-09, MS-28) / Derived | §8.3 |
| GV-ME-26–28 | normal mode counterexamples; B15 basket; Bonferroni z | Derived | §8.3 |
| Derived Greeks | Eq. 52: Δ −0.257940879174, Γ 0.005445418560, vega 110.373570467, rho −331.120711401; q-put (q 2%): Δ −0.241830558817, Γ 0.004596039844, vega 107.223539878, rho −396.894593449, ε 188.059934533; Eq. 46: Δ = Q(γ+1, x) 0.876843925777, Γ 0.002073149177 (S 100) | Derived (architect, FD-verified) | §6.4 |
| BS-structural | E 42.4669272031, D 57.5330727969, discount 4.7709898489, s 0.015933334629; extras; BS-06; deep insolvency; tiny spread; statics | R-exact (catalog BS.C10) / Corrected (BS-25) | §9.3 |
| BS-warrants | 1.0842899487; 1.5715891897; 0.815553; ATM and deep-ITM tables; BS-22 expansion; limits | R-exact (BS-01, BS-13, BS-18, BS-22) / Derived | §9.3 |
| BS-figure | Figure 1 values and shape facts | Derived (chosen parameters) | §10 |
| BS-hedge | illustration (BS-24); convergence slopes; E^Q[P&L] = 0; cost means | Derived / MC (BS-07 clarification) | §5.2, §10 |
| bsm defect | 970445.5335485082 and 77.63564268388065 without a warning | Measured (defect) | §9.3 |

## Appendix B. Reader provenance
Scripts (read-only, run with `.venv` numpy 2.5.5 / scipy 1.18.1; none imports `dlab` except the labelled probes), all
under `<scratch>`:
- `p5_design\varswaps_mfiv_mc\`: `oracle.py`, `g1_contract_math.py` (G01–G10), `g2_strip.py` (G11–G13, G18),
  `g2b_diag.py` (G17, G19 probe), `g3_jump_bias.py` (G20–G24), `g4_hedge.py` (G28), `g5_logcontract.py` (G30),
  `g6_paths.py` (G24–G27), `g7_heston_mfiv.py` (G16), `g8_misc.py` (G07, G23, G31, G32), `g9_hp09.py` (G14–G15),
  `g10_algE.py` (G33), `g11_hedge_err.py` (G29).
- `p5_design\merton73\`: `g1_closed_forms.py`, `g2_lattices.py` (+ `g2_out.txt`), `g3_mc.py`, `g4_boundary_ie.py`,
  `g5_misc.py`, `g6_doc_limit.py`, `g7_discrete_bracket.py`, `g8_eq46_ref.py`; probe `p1_dlab_feasibility.py`.
- `p5_design\bs73\`: `oracle.py`, `s1_structural.py`, `s1b_spread_dlab.py`, `s2_warrants.py`, `s3_hedging.py`,
  `s3b_means.py`, `s4_figure1.py`, `s5_dlab_ledger_probe.py`, `s6_slope_feas.py`, `s7_edges.py`, `s8_insolvent.py`,
  `s8b_warn.py`, `s8c_warn.py`, `s9_newton_grid.py` (run from that folder; they import `oracle.py` beside them).
- Inventory probes: `p5_inv_checks.py`, `p5_inv_checks2.py`, `p5_inv_bridge.py`.
- Revision 2 critics: `p5_design\critic\` (`c1_merton.py` … `c13_b9_long.py`; those importing `dlab` are read-only
  probes). Architect re-checks: `p5_design\arch_r2\a1_crr_margin.py` (CRR tie margin, parity monotonicity, node
  spacings), `a2_fdm_auto_domain.py` (FDM auto-grid error map; imports `dlab` read-only), `a3_kim_levels.py` (Kim IE
  at N 500/1000/2000 and at the CRR earliest τ), `a4_f2_grid.py` (VS F2 discrete aggregate on wider grids),
  `a5_g07.py` (G07 with calendar τ).

## Appendix C. Critique log (Revision 2)
Verdicts: **Applied** (verified, contract changed as proposed), **Applied (varied)** (verified; a different fix with
the reason), **Rejected** (with evidence). No blocker or major was rejected. "Verified" names how the architect
checked the claim beyond the critic's own script.

**Feasibility critic**

| # | sev | item | verdict and verification | where |
|---|---|---|---|---|
| F1 | blocker | CBOE zero-bid rule can never fire (spread rule deletes zero-bid rows first) | Applied. Read `data/schemas.py::filter_quotes`: wide_spread is active whenever `max_rel_spread` is not None, independent of `drop_zero_bid`; at bid 0 it reduces to ask > 0.25·ask | V7, §3.3 steps 2/6/7, §3.4 CBOE rows, §12.4 |
| F2 | major | `low_vega` edge IV makes truncation NaN on every good grid | Applied. `vol/implied.py` REASON_CODES: `low_vega` and `at_lower_bound` are finite solutions (price matched to 1e-12·S) | V6, §3.2, §3.4 rows |
| F3 | major | CRR boundary: parity non-monotone, no S* at τ = T, r = 0 ties, `boundary_at_valuation` τ | Applied. `arch_r2/a1_crr_margin.py`: 2413 adjacent reversals, 0 within each parity; plain rule marks 360/1695/4513 steps at r = 0, the 64·eps margin 0, with identical boundary and price at r 5%; earliest finite step 87 (τ .9826, S* 69.13495) | M8, §7.4, §7.5, Appendix A |
| F4 | major | `check_model` FDM fails the default policy; FDM European auto grid C > S | Applied. Re-ran `critic/c13_b9_long.py` (FDM 99.798390 at T 100, 113.636074 at T 1000, no warning); `arch_r2/a2_fdm_auto_domain.py` error map | TolerancePolicy `engine_rel_error`, §8.3 per-engine row, M11, §7.4 FDM warning, §0.4 ME-02, §14 #18 |
| F5 | major | ledger does not refuse ABM | Applied. `attribution/variance.py` lines 254–272 check attributes, P label, shape and S > 0 only | V14, §2 wiring row, §5.1, §5.2, §12.4 |
| F6 | major | `discount` float ambiguous (DF or rate) | Applied as proposed | §8.1 |
| F7 | major | pathwise identity rtol 1e-12 infeasible | Applied (critic evidence: RHS O(Σx³) ≈ 3e-5; 86% of paths fail; max residual 0.58× the proposed bound, 8× headroom) | §5.2 |
| F8 | major | runtime estimates optimistic; non-slow tests over 5 s | Applied. `arch_r2/a3_kim_levels.py`: Kim N 1000 0.6 s matches N 2000 to 1e-4, so the non-slow self-test uses N 1000 against the same golden (not a self-pin) | §1.4, §2, §5.2, §10 |
| F9 | minor | batch memory; odd antithetic batch | Applied | §2 |
| F10 | minor | escrowed lattice conventions | Applied (oracle `g2_lattices.crr_escrow` read: t = i·dt, td > t + 1e-15, PV over (0, T]) | §1.4, §7.3, §7.5 |
| F11 | minor | B16 wiring rtol 1e-14 | Applied (atol 4·eps·Σ terms) | §8.3 |
| F12 | minor | VS F2 discrete check | Applied (see C1) | §10 |
| F13 | minor | legacy MFIV pin ambiguous | Applied | §3.4 |
| F14 | minor | hygiene scan vs `jump_bias(S=100.0)` | Applied (see C3) | §1.3, §5.1 |
| F15 | minor | `eq=False` missing on three result types | Applied; exempt value/spec types listed | §0.5, §3.1, §5.1, §11 |
| F16 | minor | Eq. 46 hygiene scan would flag the docstring | Applied (`_code_only` exists in `infra/test_repo_hygiene.py`) | §1.3 |
| F17 | minor | engine edits not gated before dependants | Applied (bsm fix to the lead at G0; B7 lattice/FDM tests after G6; B6 lands engine edits in one step) | §1.6, §9.2, §12.1, §12.2 |
| F18 | minor | label / point-in-time gaps (a)–(d) | Applied: (a) Q label needs r, q and μ = r − q; (b) `P-forecast:lognormal`; (c) paths' label; (d) `log_contract_replication` r, q required iff forward-adjusted; VS F3 μ, r, q "chosen" and recorded | V2, §0.5, §2, §3.1, §5.1, §10 |
| F19 | minor | MC bump bands vacuous | Applied (CRN, MS-10 steps, B20/B21 smoke-only in `checks_skipped`) | §8.2 |
| F20 | minor | even-length Ko can unbracket F | Applied | §3.2, §3.4 |
| F21 | minor | hard-coded BS-24/25 vs re-count | Applied (G0 id map, one find/replace before builders start) | §0.4, §1.5, §12 |

**Completeness critic**

| # | sev | item | verdict and verification | where |
|---|---|---|---|---|
| C1 | major | VS F2 discrete aggregate misses at S = 200 | Applied (varied grid). `arch_r2/a4_f2_grid.py`: [20, 400) S 200 rel err 3.39e-7 / 5.82e-7; arange(10, 1000, .5) ≤ 4.4e-16 at S 50/100/200, so rtol 1e-12 | §10, Appendix A G31 |
| C2 | major | GV-ME-03 gamma FD at h 1e-6 infeasible | Applied (per-Greek steps; round-off eps·V/h² dominates a second difference) | §6.4 |
| C3 | major | hygiene scan vs `jump_bias(S=100.0)` | Applied, option (a) variant: `S=None`, required only with strikes or n_paths (the analytic bias is S-independent); other varswaps defaults checked: none carries a banned literal | §1.3, §5.1, §5.2 |
| C4 | major | BS-24 contradicts M14 "verified correct" | Applied. ERRATA line 749 lists M14 as a validation target | §0.4 BS-24 + M14 clarification, C8 |
| C5 | major | parity gate downgraded silently | Applied. SPEC_variance_swaps line 257 and catalog VS.C06 require it; `exposure.quality.parity_quality` read (signature includes `mask`) | V7, §3.1, §3.3, §3.4, §4.4, §11 deviation (13), §14 #30 |
| C6 | major | gamma / theta split missing from HedgeSimResult | Applied (varied): opt-in `decompose=True` (the ledger is not editable, so Γ_I is re-evaluated, ≈ 2× runtime, which would push the per-case non-slow tests past 5 s); the sum test uses an atol (the accumulator is a difference of the two terms) | V14, §5.1, §5.2, §14 #35 |
| C7 | major | MTM curve DF semantics; VS-04 double weighting | Applied. `tau_remaining` with a curve observed at the mark date; `RealizedVariance` accepted; G07 restated at calendar τ 5/365 → 35,028.055031 (`arch_r2/a5_g07.py`) | §4.5, §4.6, Appendix A |
| C8 | major | BS.C19 / Merton §10.5 docs unowned | Applied. Both `docs/papers/1973-*.md` exist; Merton §2.7 has 8 items (mapped in §11) | §11, §12.1 |
| C9 | major | hedging rows cite BS-13 (the warrant rule) | Applied. ERRATA BS-13 read (warrant λ = n/(n+m)); rows relabelled BS.C18 / BS-07 / M8 and renumbered (i)–(v) | §5.2 |
| C10 | major | FDM auto grid silent failure carried | Applied (varied threshold): diagnostics-only warning at T > 10 or σ√T > 2, not the critic's σ√T > 3 or T > 30, because `a2_fdm_auto_domain.py` shows errors up to 1.1e-3·S inside the critic's domain vs ≤ 4.2e-4·S inside this one | M11, §7.4, §7.5, §14 #18 |
| C11 | minor | illustration formula unstated; ratio wording reversed | Applied | §10 |
| C12 | minor | Eq. 52 / q-put FD steps | Applied | §6.4 |
| C13 | minor | truncation-convergence quantity; G13 label | Applied | §3.4 |
| C14 | minor | `boundary_at_valuation` τ ≠ T; C(1) comparison | Applied (`step`, `tau_gap`; same-τ IE comparison 69.13495 vs 69.2507) | §7.4, §7.5 |
| C15 | minor | ex-date on a node | Applied (see F10) | §7.3 |
| C16 | minor | performance acceptance missing | Applied (assert generous bounds, record measured) | §6.4, §8.3, §11 |
| C17 | minor | 1e4-draw property test; engine per router case | Applied | §7.5, §8.3 |
| C18 | minor | homogeneity coverage; parity lattice | Applied | §6.4 |
| C19 | minor | check_model CRN and engine bands | Applied (see F4, F19; `bumps` keyword added) | §8.1, §8.2, §8.3 |
| C20 | minor | VS.C13 uncapped limit untested | Applied | §4.6 |
| C21 | minor | ROADMAP entry; worked example | Applied (ROADMAP.md has no variance-swap entry today) | §10, §11 |
| C22 | minor | spec-phase map; VS/BS id coverage | Applied (TRACEABILITY line 138 read) | §11 |
| C23 | minor | register counts stale | Applied (ERRATA now 138 / 278, DO-25 to DO-27): formula | §0.4 |
| C24 | minor | BS-25 evidence route ambiguity | Applied. Re-ran `critic/c9b_bs25.py`: sum route 5 negative cells, max rel err 140.46; put route 0 negative, 1.0797 | §0.4 BS-25 |
| C25 | minor | VS-15 default μ deviation unrecorded | Applied | V2, §11 deviation (12) |
| C26 | minor | missing owner questions | Applied | §14 #31–#34 |
| C27 | minor | Heston MFIV puts by parity hazard | Applied | §3.1, §3.4 |
| C28 | minor | `stderr_sd` normal approximation | Applied (kurtosis form) | §5.1 |
| C29 | minor | ME F3 caption; FreeBoundaryConditions note | Applied | §7.2, §10 |
| C30 | minor | `price_generalized` extras at T_eff = 0 | Applied | §6.1, §6.4 |
| C31 | minor | warrant non-convergence untested | Applied (`_MAX_ITER` monkeypatch hook) | §9.1, §9.3 |
| C32 | minor | signature departures unlisted | Applied (table; `escrowed_binomial_price` conformed to `(S, K, T, r, sigma, right, style, *, dividends, steps)`) | §0.3, §7.3 |
| C33 | minor | ME-26 vs ME.C10 wording; r = 0 call test | Applied | M4, §7.5 |
| C34 | minor | payout yield q_V dropped silently | Applied (varied): cited as a dropped paper static (BS v1 §3.5) in §13, not implemented: the equity definition with payouts (E + D = V or V·e^{−q_V T}) is an owner choice (§14 #33) | §13, §14 #33 |
| C35 | minor | `check_portfolio` spots; Merton E[acc]; plot-data runtime | Applied | §8.1, §5.1, §10 |
| C36 | info | goldens verified | No change | — |


---

## Amendments after review (2026-11-24)

The Phase 5 independent review (five areas, 40 findings: 4 major, 36 minor) and its fix round changed the statements
below. The body above is kept as the builders used it; where the body and this section disagree, this section (and
the code, tests and `docs/conventions.md` §10) win. Each item names the sections it amends and the regression tests
that pin the new behaviour (paths under `src/dlab/tests/`).

1. **§0.3 C7 (and the §5.2 BS.C18 row "E^Q[P&L] = 0 at μ = r (q 0)") — the invariant now holds for any q.** With
   μ = r − q, σ_r = σ_I and no costs, E^Q[P&L] = 0 for every carry, not only q = 0 or r = q. Before the fix round the
   P3 ledger credited the hedge's dividend on the step-start price (item 12), which left an O(Δt) bias whenever
   q ≠ 0 and r ≠ q: bias = n·N·S0·N(d1)·e^{(r−q)T−rΔt}·(e^{(r−q)Δt} − 1)(e^{qΔt} − 1), −0.362602 / −0.185861 at
   r 10%, q 5%, T 2, n 2 / 4 (Monte Carlo, 2e5 paths, seed 12345, the R2-VS-01 reproduction: −0.3627 ± 0.0143 /
   −0.1765 ± 0.0103; after the fix −0.0033 ± 0.0138 and +0.0096 ± 0.0101). The `hedge_error_study` note states the
   invariant for any carry. Tests:
   `varswaps/test_hedge_error_study.py::test_q_mean_pnl_is_zero_when_q_is_nonzero`,
   `::test_c7_note_states_the_invariant_for_any_carry`, `attribution/test_ledger_dividend_credit.py`.
2. **§0.5 label table, rows `RealizedVariance` and `VarSwapMark` (and V9, V11).**
   - `RealizedVariance`: a `"traded"` or `"P"` price series gives `"P"`; a `"P-forecast:<m>"` series keeps its label;
     `"Q"`, `"Q-model:<id>"` and `"Q-model-free"` series raise ValueError naming `prices` (they were relabelled
     `"P"`); `RealizedVariance` itself refuses non-P labels. `mark_variance_swap` refuses a forecast-labelled
     `RealizedVariance` and one built with `divisor="actual"` before the last observation (both naming
     `realized_elapsed`), and records `diagnostics["realized_flags"]` / `["realized_divisor"]`.
   - `VarSwapMark`: `measures["value"]` is `("traded", <fair label>)` before expiry and `("traded",)` at expiry
     (n_t = N_exp, no remaining leg).
   Tests: `varswaps/test_realized.py::test_price_series_label_maps_to_p_or_passes_a_forecast_through`,
   `::test_risk_neutral_price_series_is_refused`, `varswaps/test_mtm.py::test_object_route_refuses_a_forecast_realized_variance`,
   `::test_object_route_refuses_the_actual_divisor_before_the_last_observation`, `::test_limits_inception_and_expiry`.
3. **§3.1 legacy `model_free_implied_variance` — put rule, input shapes, grid below F.** The verbatim pre-P5 parity
   puts C − S·e^{−qT} + K·e^{−rT} apply only when F and DF are both None. Whenever F or DF is given the puts are
   P = C − DF·(F − K), with F defaulting to the carry forward S·e^{(r−q)T} and DF to e^{−rT} (a supplied DF with F
   None used e^{−rT} silently: DF 0.9745 on arange(50, 200, .5) gave 0.038920 instead of 0.0400080880). The wrapper
   ravels column-vector `K`, `call_prices` and `put_prices` again, as before Phase 5 (`mfiv_from_prices` stays
   strict); a grid entirely below F raises (the §3.2 bracketing rule). Tests: `measures/test_mfiv_legacy_wrapper.py`.
4. **§3.2 discretization estimate — parity completion, one-sided offset, phase bound.**
   - When one K0 leg of a Richardson grid is NaN and the other finite, the missing leg is filled by parity at the
     given (F, DF) for that pair only (the reported strip keeps the §3.2 rule); the filled legs are listed in
     `diagnostics["discretization_parity_legs"]`. When the reported strip is one-sided at K0 (flag `k0_one_sided`)
     its exact offset ±(ΔK/T)(F − K0)/K0² is added back. Reason `nan_in_strip` appears only when the strip itself is
     NaN. With both legs present the estimate is bit-identical to the contract rule. Before → after (market G11):
     OTM-only chain on arange(55, 201, 5) −3.835e-3 (no flag) → +9.749e-4 (true +8.533e-4); put-only K0 chain on
     [50, 200] ΔK 5 +3.516e-4 → −6.559e-4 (true −6.580e-4).
   - Phase bound (documented and pinned, method unchanged): over every grid offset the estimate/true ratio is in
     [0.997, 1.206] at ΔK 5 (ΔK/F ≈ 5%), at most 1.097 at ΔK 2.5, 1.040 at ΔK 1 and 1.019 at ΔK 0.5; the estimate is
     never meaningfully low. An improved estimator is owner question R1-PM-03 (it would move values pinned at
     rtol 1e-9).
   Tests: `measures/test_mfiv_discretization_legs.py`.
5. **§3.2 truncation estimate — Gauss-Legendre.** Each wing is integrated on a composite Gauss-Legendre rule in
   log-strike, one vectorized `bsm.black76` call per resolution, accepted when halving the panels changes the value
   by at most max(1e-16, 1e-12·|value|); otherwise scipy quad as written. `diagnostics["truncation_quad"]["method"]`
   records which. Pricer calls per strip 258 → 4; 12-expiry term structure 0.75 s → 0.06–0.08 s; agreement with quad
   at epsrel 1e-12 within rtol 1e-9. Tests: `measures/test_mfiv_truncation_cost.py`.
6. **§3.1 `MFIV_STATUS` — "truncation_unavailable" (reported deviation).** Appended after the build-time
   "forward_unavailable" code: `wing_extrapolation="flat_edge_vol"`, a finite strip and a NaN truncation estimate
   give status "truncation_unavailable" (before: status "ok" with a NaN implied variance); `nan_reason` names the
   failed edge, the term structure keeps the result object, interpolation refuses the expiry, and
   `fair_strike_from_chain`'s error message names the failed edge vol. Tests:
   `measures/test_mfiv_truncation_status.py`, `varswaps/test_fair_strike_truncation_status.py`.
7. **§2 / §0.3 V2 — ABM under a Q label needs r = q.** A `"Q"` or `"Q-model:<id>"` label on `model="abm"` paths
   requires r = q (μ = 0: a forward or futures price); otherwise ValueError naming `mu` and the measure. GBM and
   Merton keep the μ = r − q rule. Test: `paths/test_paths_input_policy.py::test_abm_q_label_needs_r_equal_q`.
8. **§0.3 M11 and §7.4 — FDM auto-grid bound 4.2e-4·S → 1.1e-3·S; elementwise arrays.** Re-measured inside the
   validated domain (T ≤ 10, σ√T ≤ 2) over r ∈ [−1%, 15%], q ∈ [0, 10%] (1222 European cells against the closed form,
   752 American cells against the mean of CRR-2000/2001, worst cells rechecked at CRR-8000): European worst 5.0e-4·S
   (r −1%), 5.8e-4·S (r 0, q 3%); American put r 10%, σ .6: 7.2e-4·S; American call r 5%, q 10%: 8.1e-4·S; r 15%,
   σ .6: 1.0e-3·S. The warning text and `finite_difference._AUTO_INSIDE_WORST` state 1.1e-3·S for r, q in
   [−1%, 15%]; the domain threshold is unchanged (the error keeps growing with carry, 1.25e-3·S at r 25% and
   1.4e-3·S at r 30%; owner question §14 #18). Appendix A row "FDM-auto" and the `_p5_oracle` golden
   `GOLDENS["FDM-auto"]["worst_inside"]` read 1.1e-3. Elementwise (mixed-input) array calls: the flag
   `auto_grid_long_maturity` collapses to True when any element is flagged, the per-element mask is under
   `diagnostics["auto_grid_long_maturity_elements"]`, and `diagnostics["warnings"]` keeps the nested per-element
   structure of `_merge_diagnostics`. Tests: `exercise/test_long_maturity.py::test_fdm_auto_grid_inside_the_domain_is_within_the_stated_error`,
   `::test_fdm_heterogeneous_array_flag_collapses_to_true_with_a_per_element_mask`.
9. **§7.4 — CRR / LR boundary censoring and `boundary_note`; windowed scan.** A step's S* is recorded only when the
   step brackets the boundary (put: the top node is not exercised; call: the bottom node is not); a step whose whole
   tree is exercised is censored (NaN). `boundary_at_valuation` comes from the earliest bracketed step (before: the
   spot inside the exercise region read S* = S, distance 0, step 0). `boundary_note` ("spot inside the exercise
   region: …" when the spot node is exercised, plus the censored-step count) can sit beside a non-None
   `boundary_at_valuation`; when no step brackets the boundary the value is None plus the note. Put S 50, steps 501:
   S* 68.9716 at step 26, τ 0.9481 (Kim IE 69.5086 at that τ; node spacing 1.85). FDM is unchanged (its grid keeps
   K at least 3σ√T inside the walls). Both engines scan a 3-node window beside the previous S*, then the rest of the
   in-the-money range, with a full fallback: identical output; prices bit-identical to Phase 4; capture overhead
   +20% to +24% (CRR / LR 501 steps), +10% to +14% (CRR 2000), +2% to +7% (CRR 5000), +10% to +19% (FDM 1601 × 8000,
   801 × 2000, auto 401 × 200). `_p5_oracle.crr(..., boundary=True, censor=True)` applies the same rule
   (`censor=False` gives the raw capture). Tests: `exercise/test_boundary_spot_in_exercise_region.py`,
   `exercise/test_boundary_scan_window.py`, `infra/test_p5_oracle.py::test_crr_boundary_censors_steps_inside_the_exercise_region`.
10. **§4.6 (rows G01/G02, G03, G07), §10 (VS worked example row) and Appendix A (G01–G03): 504.0378029963 →
    504.0378029962.** The exact value is 504.03780299624972 (60-digit decimal computation); the oracle's
    `np.diff(np.log(p))` returns cancelled (3.66e-14 off) and `_p5_oracle.log_returns` now uses log1p. G06 / G07 are
    reset to the decimal values too: mid-life 35,047.253745312155 (r 0) and 35,028.05503105926 (r 4%, τ 5/365).
    Tests: `infra/test_p5_oracle_exact.py`.
11. **§8.3 and Appendix A (GV-ME-26–28) — exact B15 basket value 11.113794258511016.** `_p5_oracle.basket_call_2`
    conditions on one asset's factor, takes a Black call in the other and integrates by quad; conditioning on the
    other asset agrees to 1.3e-15, and the 2e6-path MC value 11.1086 ± 0.0115 (kept as documentation) brackets it.
    `check_portfolio` tests compare against the exact value with `assert_mc_within(n_tests=1)`. Tests:
    `infra/test_p5_oracle_exact.py::test_b15_basket_golden_is_deterministic_and_matches_two_conditionings`,
    `diagnostics/test_check_portfolio.py::test_b15_basket_gv_me_27`.
12. **§12.1 ("nobody edits `attribution/*`") and §0.6 attribution — the P3 ledger changed (owner confirmation
    requested).** `dlab.attribution.variance.hedged_pnl_ledger` credits the dividend on the hedge at the step-end
    price, −N·Δ_i·S_{i+1}·(e^{qΔt} − 1) paid in kind (point-in-time: known at t_{i+1}), instead of S_i. The ledger is
    exactly self-financing, E^Q[P&L] = 0 for any q (item 1), the P&L changes by N·Δ_i·ΔS_i·(e^{qΔt} − 1) per step,
    and the accumulator, q = 0 runs and `gamma_theta.hedged_pnl` (GV.C07, left point) are unchanged.
    `_p5_oracle.delta_hedge_ledger` uses the same credit. Tests: `attribution/test_ledger_dividend_credit.py`,
    `attribution/test_variance.py` (both reference ledgers use S_{i+1}).
13. **§2 (`DEFAULT_BATCH_CELLS` comment and the antithetic acceptance row).** "2**22 // 127 = 33025 is odd" reads:
    2**22 // 127 = 33026, which is even. The rule (round the default batch down to an even number under antithetic
    sampling) is unchanged; the n_steps 126 row is kept (batch 33026, equal to batch_size 1000), and a genuinely odd
    default is n_steps 1001 (2**22 // 1002 = 4185 → 4184). Tests:
    `paths/test_paths_batching.py::test_antithetic_default_batch_n_steps_126`,
    `::test_antithetic_default_batch_rounds_an_odd_default_down`.
14. **§2 acceptance — "ME-18 lattice" reads ME.C16.** The harness row is catalog ME.C16 (ERRATA ME-03, ME-21); ERRATA
    ME-18 is Merton's footnote-62 proportional-dividend formula. Three of the five GV-ME-10 cases have δ̄ < 0, not
    one. Tests: `paths/test_barrier_harness.py`.
15. **§0.4 register counts.** The review round added three numbered entries to `specs/ERRATA.md` ("Review-round
    additions" under "Phase 5 additions"): ME-27 (the American weak strike-slope bound uses max_t P(0,t)), ME-28 (the
    B18 gate narrowing) and MS-31 (`monte_carlo.price` fails silently at large σ√T); the register holds 283 numbered
    entries. The build and review reports called these "ERRATA candidates"; `docs/TRACEABILITY.md` cites the ids.
