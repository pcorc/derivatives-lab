> Archived Phase 8 build contract (revision 2 plus the G0 ERRATA id map and the q22 / q24 record, 2026-11-30; archived 2026-11-30 at close-out). Cited by Phase 8 module docstrings as "contract §n" or "Phase 8 interface contract §n"; the body below is the text the builders worked from, and the section "Amendments after review (2026-11-30)" at the end records the contract statements that the G10 integration and the review / fix round changed (including the build branch, `spec-integration/auto`); deviations are also recorded in CHANGELOG.md (v0.9.0), IMPLEMENTATION_PLAN.md §4 Phase 8 and docs/TRACEABILITY.md. `<repo>` is the repository root and `<scratch>` the build session's scratch directory (the body's former `<scratchpad>` placeholder; `$VENV126`, the numpy-1.26 venv, lives there).

# Phase 8 interface contract — Reference replications & research labs (binding for every Phase 8 builder)

> **G0 ERRATA id map (published at G0, 2026-11-30; final).** Re-derived from the `**XX-NN**` entry headings at line
> start of specs/ERRATA.md on the Phase 7 close-out commit **15e29e9** (v0.8.0; HEAD at G0): 309 numbered entries, no
> duplicates; highest headings GV-30, RV-27, MS-38, DO-28, HP-33, VS-24, ME-28, BS-25, GP-27, MK-24, BA-25 —
> identical to the drafting census on 7d54a27 (the Phase 7 fix round added review-round clarifications only, no id).
> Next free ids: BA-26, MK-25, HP-34, MS-39, GV-31 (and RV-28, DO-29, VS-25, ME-29, BS-26, GP-28). **The map is the
> identity:** BA-26 … BA-28 → BA-26 … BA-28, MK-25 → MK-25, HP-34 → HP-34, MS-39 … MS-40 → MS-39 … MS-40, GV-31 …
> GV-34 → GV-31 … GV-34, so no find/replace was needed in this file. The entries are in specs/ERRATA.md "Phase 8
> additions (2026-11-30)" (register now 320 numbered entries; Additional column 169 → 180: BA 11 → 14, MK 13 → 14,
> HP 18 → 19, MS 25 → 27, GV 16 → 20). All eleven entries are recorded with the register verdict `ADDITIONAL (H/M/L)`
> (the §0.4 kinds CORRECTION / SCOPE / CLARIFICATION-ADDITIONAL / CAVEAT are not register verdicts; the kind is kept in
> each entry's text). Every §0.4 number was re-measured at G0 on both stacks (`<scratch>/p8_w0/w0_errata.py`);
> where the ERRATA text differs from the §0.4 drafting digits, **the ERRATA text governs**: MS-40 q = N/(T − 1) gives
> λ+ 2.0957 (not 2.0953); GV-31 corrected-form KS on the re-run stream D 0.0019, p 0.87 (drafting D 0.0025, p 0.56);
> HP-34 pdf(−0.6) 2.2e-4, pdf(0.6) 1.2e-4, variance short by 0.17%; GV-34 volga / vanna argmax ratio 0.94–1.04 on
> the recorded S/K set; BA-26 differences exact − BA-08: −4.15e-4, +4.76e-4, −4.43e-4, −2.44e-4, −6.89e-4, −1.92e-5;
> BA-27 evidence point stated (S 100, K 102, T .5, r .05, q .02, σ_N 12). Recorded in runbook §5.
>
> **G0 owner questions q22 / q24 (recorded 2026-11-30).** The owner's standing instruction for this run authorizes the
> documented default for every owner question without waiting. q22 → **default: none of the Phase 7 owner-gated items
> is built in P8** (post-plan backlog); q24 → **default: `vol.implied_vol` is not converted to R1 / D-inf in P8** (the
> asymmetry with `implied_normal_vol` is documented). Consequently every §14 "owner-gated, pending" item is
> **deferred (owner default q22 / q24, 2026-11-30)**; no wave 3b builder; deviation (15) applies with that decision
> date; the "plan complete" mark at G10 is not blocked by q22 / q24. The G0 closure list (§12.3 "Closes") is in
> `docs/runbooks/phase8_data_gated.md` §7.

Repo: `<repo>` (package `dlab`). **Branch `spec-integration/auto`** (the orchestration branch; no new branch). Phase 8
starts only **after the Phase 7 close-out commit exists** on that branch (Phase 7 is in its review/fix round while
this contract is written; every Phase 7 API below is cited from the green G10 checkpoint **7d54a27** and from the
Phase 7 contract, and is re-verified at G0, §1.1). Read AGENTS.md first; this file adds the Phase 8 specifics.

**This is the last phase of the plan.** At its close-out every `planned (P8)` row of docs/TRACEABILITY.md is either
`implemented` / `partial` with a TR-P8 pointer or moved to `deferred` with a reason (§12.3). Nothing is left
"planned".

- **Plan of record:** IMPLEMENTATION_PLAN.md §2.2 (layout: `models/bachelier.py` [N P8]; `vol/implied.py` [P8 normal
  IV]; `meanvar/` [N P8]; `bachelier/` [N P8]; `statarb/` factors, cointegration [N P8]; `attribution/panel.py`,
  `identification.py`, `synthetic.py` [N P8]), §2.3, §4 Phase 8 (all bullets, including the six items moved from
  Phase 6 by deviation 25: G2 Helvia-trio rendering, regimes GV.C05 with the G3 / G4 flip map, D5 CRR → BS, shadow
  Greeks inside surfaces with the R6 shadow-gamma test, the HP.C15 P-scenario / VaR pipeline from `SimulatedGarch` /
  `RFSVPaths`, and moving statarb's private OLS onto `econometrics.regression`), the Phase 7 contract §14 "Phase 8"
  bullet (Heston-93 Table 1 / Figs 1–4 with CF → density and cumulants; the MASTER Phase 4 charts: SE-ladder chart and
  Merton IV-smile generation figure; the HP Phase 4 report templates: box deviation by tenor and VRP history), §5
  (tiers, tolerances, point-in-time), §7 open-question defaults ("Bachelier Greek space: research undiscounted forward
  space; `api` discounted spot space; `vega_kind="normal_sigma"`"; "Markowitz solver: SLSQP (normalized Σ, ftol
  1e-12) + active-set oracle; cvxpy optional").
- **Conventions:** docs/conventions.md (§1–§12 in force after the Phase 7 close-out; this phase adds §13, built from
  §0.5 below).
- **Requirements:** SPEC_bachelier_1900.md (all; catalog BA.C01–BA.C19); SPEC_markowitz_1952.md (Phases 1, 2, 4;
  catalog MK.C01–MK.C03, MK.C05–MK.C13, MK.C15, MK.C16); SPEC_heston_pq_box_rates.md §3.8, §4.0–§4.4, §6 A9, §8 Phase 4,
  §9 Group 3 (catalog HP.C03, HP.C15, HP.C17); SPEC_DERIVATIVES_LAB.md §3.11, §6.11, Phase 4 charts (catalog MS.C31,
  MS.C32, MS.C33 EC7 part); SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST.md §3.5.3, §3.6, §3.7, §3.8, §3.10, §4.1–§4.5
  (G1–G4, V1–V4, D5), §6 A5, A6, A10, §8 Phases 2–4 (catalog GV.C04 rendering, GV.C05, GV.C08 surfaces part, GV.C10,
  GV.C11, GV.C16).
- **Corrections:** specs/ERRATA.md sections BA (BA-01 … BA-25), MK (MK-01 … MK-24 and the Phase 6 MK-14 refinement),
  HP (HP-03, HP-05 … HP-08, HP-11, HP-12, HP-17, HP-21, HP-24 … HP-26, HP-28), MS (MC15, MS-37 Merton wing concavity,
  MS-38 SE-ladder ordering; MS-24 context only), GV (GV-01 … GV-05, GV-07, GV-08, GV-12 … GV-17, GV-21, GV-23 … GV-26,
  GV-30), GP-09, GP-16, GP-24,
  DO-17, RV-17, RV-22, the stale-claims tables and reader flags of those sections, and the §0.4 entries below. The
  specs are requirements, not truth (D8: never edit `specs/SPEC_*` or `specs/COMPONENT_CATALOG.md`; companion
  references under `docs/papers/` are not edited either, owner question 23).

The public Phase 2–7 APIs listed in §0.6 are stable. Rely on nothing else.

**Revision 2 (2026-11-29, critique round).** Two critics (completeness; feasibility / architecture against 7d54a27)
were applied; every blocker / major is applied or rejected with evidence in Appendix C (Critique log). Main changes:
Heston rows refused in P8 VaR (joint (S, v) revaluation Deferred, VR5); `shocks_from_heston` takes `S0` and
`horizon_sessions` and checks the clock (VR4); `var_taylor` by existing Taylor level A / B (VR-G3); VR3 / VR3b
point-in-time gaps closed (GARCH without `fit=` is never point-in-time; RFSV never is); `half_life` keeps +inf for
b_AR ≥ 1 (SA1); SkewBeta unwrapping and relabelling for shadow / R6 (GR2, ID5); field → label maps on
`AttributionPanel` / `PairSet` (ID8); MASTER Phase 4 Kalman-vs-OLS β tracking demo (B5) and the GREEKS Phase 4 Track D /
V dashboards (B8) and living docs (lead, G10) now built; MS-37 / MS-38 rules in H93-G12; BA-G12 ITM tolerance;
ID-G3 same-seed coupling dropped; P7 import pins broken at G10 listed as lead edits; the P7 "owner-gated, default P8"
items become a G0 blocking owner question (q22 / q24) instead of a close-out default; several minors.

**Revision 1 (2026-11-29).** Six readers produced it: (1) Bachelier (1900); (2) Markowitz (1952); (3) Heston (1993)
replication and the HP.C15 P-scenario / VaR pipeline; (4) statarb factors and cointegration with the EC7 OLS move;
(5) the GREEKS-spec Phase 8 scope (Track A identification lab, Track D graph, G1–G4, D5, V1–V4, shadow surfaces);
(6) an inventory of the committed code at 7d54a27 (reusable APIs, pins, collisions, performance, layout). Every golden
below was recomputed by the readers with numpy / scipy scripts that never import `dlab` (scripts under
`<scratch>/p8_design/{bachelier,meanvar,heston93_var,statarb,greeks_labs}/`; Appendix B), except read-only
measurements of existing behaviour (the EC7 OLS drift, `binomial.price` cross-checks, `price_grid` agreement,
timings). The architect re-read the cited signatures on 7d54a27 (`git show`, AST only; §0.6).

**Notation.**
- τ, T: ACT/365F years unless the text says sessions. F forward, DF discount factor, w = σ²τ.
- Bachelier: σ_N normal vol in **price units per √year** (`sigma_n`), σ_T = σ_N√T, d = (F − K)/σ_T, φ, Φ standard
  normal pdf / cdf, w = +1 call / −1 put. Paper units: k (centimes per √day, "coefficient of instability"),
  a = k√t = σ_T/√(2π) (t in days).
- Markowitz: μ (N,), Σ (N,N), x weights, E = μ'x, V = x'Σx; A = 1'Σ⁻¹1, B = 1'Σ⁻¹μ, C = μ'Σ⁻¹μ, D = AC − B².
- Heston: κ, θ, ξ, ρ, v0 (repo names; ξ is vol-of-vol, never `sigma`); κ_n the n-th cumulant of x = ln(S_T/S_0).
- statarb: R (T,N) returns, q = N/T, λ± = σ²(1 ± √q)², b the AR(1) slope, κ = −ln b / dt, m = a/(1 − b),
  σ_eq = √(Var ζ /(1 − b²)), s = (X − m)/σ_eq.
- Greeks labs: s the spot-vol beta (vol per unit relative spot move), Γ^sh = Γ + 2(s/S)Vanna + (s/S)²Volga; R(τ) the
  flip ratio; d vol points per session; m_o / m_f option / futures multipliers; A sessions per year.
- VaR: losses positive; VaR_α = −Q_α(PnL), ES_α = −E[PnL | PnL ≤ Q_α].
- `z_B(m, α)` = Φ⁻¹(1 − α/(2m)) (`dlab.tests._helpers.bonferroni_z`).
- Placeholders: `<repo>` the repository root; `<scratch>` the session scratchpad; `$VENV126` the numpy-1.26 venv
  (`<scratch>/venv126`). The lead keeps the concrete paths in its session notes; **no absolute local path, user
  name or e-mail address is written into any committed file** (this contract is archived at close-out with the
  placeholders).

---

## 0. Decisions in force

### 0.1 Owner decisions carried (implement exactly)
- **D1–D8** (IMPLEMENTATION_PLAN "Owner decisions"). In Phase 8:
  - **D2** numpy + scipy core. matplotlib only in `dlab/viz` and `notebooks/`, lazily (`require_extra`); pandas only in
    `dlab/data/io.py`; statsmodels / `arch` only in `stats_oracle` tests; `cvxpy` only through
    `require_extra("opt")` (installed in neither venv; §4); never `mpmath`, `hypothesis`, `plotly`, `networkx`.
  - **D5** display theta per calendar day (÷365) only through `dlab.greeks.units`.
  - **D8** specs immutable; corrections go in ERRATA (§0.4).
- **R1 return shapes.** All-0-d input gives Python floats; any ndim ≥ 1 input gives arrays of the broadcast shape
  ((1,) stays (1,)). Applies to the kernels listed in §0.5 (R1 scope). Fits, solvers, builders, simulations, reports
  and plot-data builders return result objects holding read-only arrays: **outside R1** (stated in each docstring);
  result-object scalars are Python floats.
- **R2** Dirac gamma is NaN plus a diagnostics warning. In Phase 8: the Bachelier pricer at T = 0, F = K and at
  σ_N = 0, F = K (this overrides catalog BA.C02's "Γ = 0 in the degenerate branch" at the money; BA-28).
- **R3** default seed `DEFAULT_SEED` (0) recorded; `seed=None` draws and records fresh entropy; `seed=diagnostics
  ["seed"]` replays bitwise; a Generator is recorded as `"generator"`; child streams via `Generator.spawn`. Applies to
  every Phase 8 simulation, synthetic panel, Dirichlet cloud, A10 sampler and VaR sample. Deterministic components
  (closed forms, solvers, replications, plot data from formulas) take no seed.
- **Execution decision (2026-11-23, memory "phase workflow authorization").** Phases run back to back; at close-out the
  lead makes one local commit on `spec-integration/auto` and never pushes. Builders never commit.

### 0.2 Carried lead defaults (Phases 2–7; unchanged)
- **D-inf**: ±inf in a numeric input raises ValueError naming the argument. Contract terms (parameters, bounds,
  configuration, solver tolerances) also refuse NaN; vectorized kernels propagate NaN cell by cell. **bools are
  refused wherever a number is required** (`_util.arrays.as_real_array`; P6 deviations 27 / 28). **No new named
  exemption in P8** (`infra/test_p8_contract.py` uses this sentence).
- **D-measure**: every pricer sets `PricingResult.measure` and `model_id`; every new result type carries a validated
  label (`core.result.validate_measure`). Single-or-mixed rule: one label → `measure`; mixed → `measures` (field →
  tuple of component labels) and no `measure`. P and Q fields are never summed; σ-derivatives of different
  `vega_kind` / `vol_basis` are never summed (L11).
- **Phase 3–5 rules:** L1 (ACT/365F τ, caller-supplied UTC instants), L10 (missing propagates; no `nansum` /
  `nanmean`; explicit finite masks with counts), L11; S10 (structures as Books), S12 (no RNG in `dlab/structures`);
  typed exceptions subclass `ValueError`; `eq=False` on result types; V1 (`models/paths.py` imports nothing from
  `monte_carlo`, `merton`, `heston`); V2 (explicit drift μ on every path model; Q labels need μ = r − q);
  `vol.implied_vol` is **not R1** (unpack and reshape its output and info arrays).
- **Phase 6 rules:** the VF4 warning-safety pattern (`np.errstate(all="ignore")` around objective / stencil
  evaluations, finite penalties, `warnings.catch_warnings(record=True)` around every scipy optimizer call with the
  messages in diagnostics; RuntimeWarnings are never emitted; G10 runs `-W error::RuntimeWarning`); GS1 (never use
  `core.market.scenario_grid`'s silent 1e-8 vol floor in new code); the per-domain oracle **package** with sub-gates
  and the proposal flow; the R5-07 test-hygiene rule; the G-gate vacuity skips (deleted at G10); the **G0 stub
  pattern** for every new module an on-disk import pin would see (§1.2); the import-graph pins (statarb never imports
  volforecast / distributions / roughvol, even lazily; volforecast never imports roughvol, even lazily; distributions
  never imports volforecast / econometrics / roughvol; `greeks.surfaces` / `greeks.shadow` import no exposure /
  structures / econometrics at module level).
- **Phase 7 rules:** frozen signatures (never reorder arguments, **never add a keyword to an existing public
  function**: new behaviour goes in new functions); `heston.price` frozen (always pass all five parameters);
  `heston.price_grid` requires Q-labelled params; result `to_record()` where a persistence row is plausible (here:
  `VaRResult`, `FrontierResult`, `IdentificationReport`); optimizer outputs never assert `nfev` / `nit` / `status`
  (they differ between scipy 1.11.4 and 1.18.1).

### 0.3 Phase 8 lead defaults (reported to the owner, changeable; §15 lists the questions)

**BA-rules — Bachelier (B1 core, B2 lab)**
- **BA1 Two spaces (plan §7).** Research API: undiscounted **forward space**, `price_forward(F, K, T, sigma_n, ...)`,
  no DF, no S (paper-faithful, spec §3.0, §7 Confirmed 2). `api` / functional route: **discounted spot space**,
  `price(S, K, T, r, sigma_n, q=0.0, ...)` (the frozen functional order with `sigma_n` in the σ slot), F =
  S·e^{(r−q)T}, DF = e^{−rT}, V = DF·c(F). The spec §5 signature `price(option, mkt, *, discounted)` is superseded
  (deviation (1)).
- **BA2 Domain.** Forward space: F, K any finite real; σ_N ≥ 0; T ≥ 0 (negative raises). Spot space: S any finite
  real; **K ≤ 0 raises ValueError naming K unless `allow_nonpositive_strike=True`** (the plan's name; guards against
  passing lognormal-style inputs); σ_N ≥ 0. `_util.validate.check_lognormal_inputs` is never used in Bachelier code.
- **BA3 Labels.** Model prices, Greeks, first-passage, primes, calls-of-more, take-profit (driftless ABM, the paper's
  fair-game measure) → `"Q-model:bachelier"`, model_id `"bachelier:forward"` (research) / `"bachelier"` (spot / api).
  Estimators (`bachelier.estimation`) and drift-carrying probabilities (`bachelier.carry`) → `"P"`. Replication tables
  carry `tag="calculated"` (not a measure) and their own per-row label. Owner question 1 (`"Q"` + model_id, the BS
  precedent, is the alternative).
- **BA4 Tail stability (BA-12).** OTM side computed directly by the Mills-ratio form C = σ_T φ(d)[1 + d√(π/2)
  erfcx(−d/√2)] (d < 0), ITM side by parity (no cancellation). **One threshold:** per-cell code `"price_underflow"`
  exactly where φ(d) < 1e-300 (d ≲ −37.1, subnormal or zero φ); the price there is the computed (subnormal or 0.0)
  value with absolute error < 1e-300·σ_T, so not a plausible wrong number. Tests check both sides of the threshold.
- **BA5 Degenerate branch.** σ_T = 0: price = intrinsic max(w(F − K), 0) (never 0/0); delta = 1{w(F − K) > 0}
  (±0.5 at F = K, BS precedent); vega = √T φ(d) (finite; 0 off the money); gamma = 0 and theta = 0 off the money;
  **at F = K: gamma NaN plus warning (R2); at T = 0, F = K: gamma and theta NaN plus warning (R2)**. The ATM
  1/σ_T gamma growth as σ_T → 0 is a documented limitation.
- **BA6 Greeks.** Raw calculus, opt-in, `vega_kind="normal_sigma"` (existing `VEGA_KINDS`; no new kind). Forward
  space: delta = ∂C/∂F, gamma = ∂²C/∂F², vega = ∂C/∂σ_N, theta = ∂V/∂t per calendar year at F fixed, rho = 0.0,
  epsilon = 0.0; extras `dual_delta` (∂C/∂K). Spot space: delta = ∂V/∂S, rho at q fixed, epsilon = ∂V/∂q, extras
  `dual_delta`, `rho_b` = −τV (b fixed, conventions §2). `higher_order=True` adds vanna and volga (other higher
  orders `None`; numerical through `greeks.numerical.numerical_greeks(vega_kind="normal_sigma")` if ever needed).
  `diagnostics["greek_space"]` ∈ {"forward", "spot"}, `diagnostics["discounted"]` bool (never strings inside
  `GreekVector.extras`).
- **BA7 Normal IV (BA.C04).** A new `vol.implied.implied_normal_vol` (forward space, `discount_factor=` keyword),
  R1 and D-inf from day one (unlike `implied_vol`, which stays unchanged; owner question 24). Method: reduce to the OTM
  time value v = price/DF − max(w(F − K), 0); ATM (|F − K| ≤ 1e-14·max(1, |F|, |K|)) closed form σ_N = v·√(2π/T);
  otherwise an initial guess (Jäckel 2017 rational approximation **only if its coefficients are transcribed from the
  paper with the source cited**; otherwise the ATM-scaled guess), then safeguarded Newton / Householder on σ_N with a
  bracket that expands geometrically (the normal price is unbounded in σ_N: no lognormal `_HI_MAX` cap), Brent
  fallback. `info["method"]` records the route. No golden depends on the initial guess.
- **BA8 Normal scenario grid.** `bachelier.normal_scenario_grid` (absolute level shifts and absolute σ_N shifts in
  price units; relative shifts are ill-posed at S ≤ 0), never floored: a negative σ_N cell raises ValueError naming
  `vol_shifts` unless `on_negative="nan"` (NaN plus a count in diagnostics). Not `core.market.scenario_grid` (GS1).
- **BA9 api route.** `dlab.price(Option, Market, model="bachelier", sigma_n=...)`: `"bachelier"` joins `_MODELS` and
  `_EUROPEAN_ONLY`, **not** `_NEEDS_SIGMA`; `_REQUIRED_PARAMS["bachelier"] = ("sigma_n",)`; **a Market with `sigma`
  set raises ValueError naming `market.sigma`** (it is a lognormal decimal vol; owner question 2); the R1 rule uses
  `sigma_n` in place of `market.sigma`; `"bachelier"` **joins `_BROADCASTING`** (the kernel broadcasts array spot,
  expiry, rate, div_yield and `params["sigma_n"]`, which enters the R1 shape list); `price()` records `sigma_n` (not
  `market.sigma`) in its `used` / diagnostics. Option refuses K ≤ 0 and Market refuses S < 0 (P2 core, unchanged; owner
  question 3), so the api route is K > 0, S ≥ 0; negative strikes / forwards use the functional or research API.
  No registration in `exposure.pricing.MODELS` (Bachelier enters books through a `PricerSpec` callable with
  `vega_kind="normal_sigma"`).
- **BA10 Units.** σ_N quoted in price units per √year (ACT/365F, the dlab convention). Paper units (calendar days,
  365/307 trading-day factor, centimes) only in `bachelier.carry`, `bachelier.estimation` and
  `bachelier.replication`, through named converters; no 252 / 365 literal outside `core.daycount` constants (the
  1900 factor is `DAYS_PER_YEAR / TRADING_DAYS_1900` with `TRADING_DAYS_1900 = 307` a named paper constant).
- **BA11 Replication (BA.C15).** `reproduce_1900()` returns plain dicts / ndarrays (no pandas); every value is tagged
  "calculated"; as-printed annotations are separate keys; observed columns are never fabricated or used as targets;
  a = 5√t is computed (never the printed 27.38 / 16.13; U8 stays open); the BA-08 4-dp baseline is not used (BA-26).
- **BA12 Companion references.** docs/papers/1900-bachelier-theory-of-speculation.md errors (1.688, m²/(2πa), "t/5",
  "nb = 96", 16.13, "approximately independent of horizon") are cited through their BA ids in TRACEABILITY; the file
  is not edited (owner question 23).

**MV-rules — Markowitz `meanvar` (B3)**
- **MV1 Layout.** `meanvar/` [N]: `types.py`, `estimators.py`, `portfolio.py`, `solvers.py`, `frontier.py`,
  `analytic.py`, `geometry.py`. numpy arrays plus an `assets` tuple (the spec's pandas types are replaced; pandas only
  in `data/io.py`). Covariance substrate is `econometrics.covariance` (`sample_cov`, `cov_to_corr`, `psd_repair`,
  `ewma_cov`); never a second covariance or PSD repair.
- **MV2 Inputs.** Raw (T, N) arrays of **simple decimal returns** with an explicit `kind="simple" | "log"` (log is
  converted with `expm1` and recorded); `data.ReturnSeries` (1-D) is not accepted. Percent guard: max|r| > 1 raises
  unless `allow_large=True` (deviation (16): `ReturnSeries` refused although plan §2.4 lists meanvar as a consumer;
  a (T, N) panel is built by the caller from N series). Non-PSD Σ raises ValueError naming `psd_repair` (policy
  `"raise"` default for supplied Σ — deviation (17) from the spec §7 proposed D3 default `"clip_warn"`, because a
  silently repaired supplied Σ changes the frontier; `"clip_warn"` opt-in with the `PSDRepair` record in diagnostics;
  warnings live in diagnostics, never `warnings.warn`, P6 convention). No implicit annualization: `annualize(..., method="linear" | "compound")` is
  explicit (MK-10). Shrinkage is **not adopted** (MK.C04 stays Deferred; owner question 10): a precomputed Σ from any
  estimator is accepted through `MeanVarInputs.from_moments`, and `ewma_cov(...).value[-1]` is the one documented
  alternative route.
- **MV3 Solver (plan §7; MK-07, MK-08, MK-09, MK-16, MK-25).** (a) Normalize: Σ̃ = Σ/(trace Σ/N), μ̃ = (μ − mean μ)/
  ptp(μ), targets mapped likewise. (b) SLSQP with analytic jacobians (2Σ̃x), `ftol=1e-12`, `maxiter=1000`, bounds
  (0, None), equality constraints with jacobians, every keyword explicit, under the VF4 pattern. (c) Active-set
  polish: support {x_i > w_tol = 1e-8}, solve the equality KKT system on it (`numpy.linalg.solve`), accept when
  primal feasible (x ≥ 0) and dual feasible (off-support slack (Σx)_j − ν − γμ_j ≥ −1e-10·scale); status
  `"polished"`, else `"converged"` with the raw point. (d) Always compute KKT residuals (relative stationarity
  max|((Σx) − ν1 − γμ)_S|/V, dual infeasibility, |1'x − 1|, |μ'x − E|/ptp μ, max(0, −x)) into diagnostics; if
  stationarity > 1e-4 after the retries (fresh equal-weight start, then the previous corner), status `"failed"` and
  weights NaN. Never return a success that fails KKT. (e) Exact parametric active-set enumeration for N ≤ 12
  (`method="active_set"`; above 12 it raises naming `method`). (f) `method="cvxpy"` through `require_extra("opt")`
  (tests skip with "missing extra: cvxpy"). Status vocabulary `STATUSES = ("converged", "polished", "retried",
  "failed", "endpoint")`.
- **MV4 Frontier.** Efficient E-range [E_GMV(long-only), max μ]; default 50 points linear in E (D7) or `e_grid`; warm
  starts. **The endpoint E = max μ is never solved with the target equality** (MK-25): it is the GMV restricted to
  argmax μ (one asset → that vertex; ties → min-variance mix of the tied assets, flagged; status `"endpoint"`). Equal
  μ or D ≤ tol → a single degenerate point (footnote 9), flagged. E_target outside [min μ, max μ] raises naming the
  range; E ∈ [min μ, E_GMV) is feasible but `efficient=False`. Corners from support changes between consecutive
  polished points, **localized exactly** from the affine piece x_S(E) = a + bE (no D5 bisection). `long_only=False`
  is out of scope (raises naming `long_only`; MK.C14 Deferred).
- **MV5 Analytic (labelled "standard extension, not in the 1952 paper").** Cholesky solves only (never Σ⁻¹); raise
  at cond(Σ) > `cond_max=1e10` or D ≤ tol. The numerical GMV / frontier record a diagnostics warning at cond(Σ) > 1e10
  (scale-invariant; advisory). Geometry uses eig(H) > 0 of the footnote-8 reduced matrix, not cond(Σ) (MK-04, MK-17).
- **MV6 Labels.** Every meanvar result carries `"P"` (estimates from returns) or the caller's `"P"` /
  `"P-forecast:<m>"` for supplied moments; a Q label raises naming `measure` (mean-variance is a P framework).
- **MV7 Diversification analytics.** `effective_n_holdings` = 1/Σx² (MK-11 rename; weights-only; documented
  ill-behaviour for long / short). Diversification ratio and the PCA effective number of bets are labelled
  post-1952 extensions; ENB is NaN plus a diagnostic when eigenvalues tie to 1e-12 relative.

**H93-rules — Heston (1993) replication and CF utilities (B4)**
- **H93-1** Appended to `models/heston.py` (no new module, models has an on-disk pin): `HESTON93_TABLE1`,
  `log_return_cumulants`, `log_return_density`, built on the private cancellation-free `_log_cf_x`. **No public
  `cf()` / COS** (Deferred; owner question 15). `heston.price` unchanged.
- **H93-2** Table 1: κ 2, θ 0.01, v0 0.01, ρ 0, ξ 0.1, τ 0.5, r 0, q 0, K 100 and **S = 100 assumed** (not printed;
  implied by the ATM anchors and the Fig 2 / 4 axis; docstring says so). Overrides via `HestonParams.replace`. Label
  `"Q-model:heston"`.
- **H93-3** Caption anchors (HP-05 / HP-06): 7.10% / 7.04% / 7.07% are sd(ln S_T/S_0) over the 6-month life;
  $2.83 / $2.81 / $2.82 are BS prices at the matched vol; the Fig 4 "12.82" print is read as 2.82 (UNVERIFIABLE).
- **H93-4** Densities: computed on raw x; both raw and standardized (z = (x − κ1)/√κ2, sd·p) arrays returned; the
  plot shows standardized z ∈ [−4.5, 4.5] and states its axis (HP-07). Mass / moment checks on a wide grid or by
  quadrature, never on the plotting grid (HP-34). No density-symmetry assertion at ρ = 0 (HP-03, HP-25): assert IV
  symmetry in k instead.
- **H93-5** Goldens come from the independent Lewis-quad oracle, never from self-snapshots (spec §9 G3's
  "stored after self-consistency" is superseded by AGENTS.md).

**VR-rules — P-scenario / VaR (HP.C15; B9)**
- **VR1 Home.** `exposure/p_scenarios.py` [N] (volforecast must not import roughvol; statarb must not import either;
  exposure already owns `revalue_scenarios` and its `shock_source` mechanism). No module-level import of volforecast,
  roughvol or models.heston: inputs are duck-typed (`.returns`, `.sigma2`, `.diagnostics` for `SimulatedGarch`;
  `.prices`, `.steps_per_day`, `.measure` for `RFSVPaths`; `.S_T`, `.v_T`, `.measure`, `.mu` for `HestonPaths`).
- **VR2 Measures.** Distribution P (`"P"` or `"P-forecast:<model_id>"`), revaluation Q (pricing measures from
  `ScenarioResult.measures`). A deterministic or Q-labelled shock source raises naming the argument.
- **VR3 Origin conditioning (GARCH).** Max lag 1 only (ARCH(1) / GARCH(1,1) / GJR(1,1,1)); higher orders raise naming
  `sim` (owner question 16). `point_in_time=True` **only with `fit=`** and all of: `diagnostics["burn"] == 0`,
  `diagnostics["start"] == "given"`, `diagnostics["sigma2_0"]` equal to `fit.sigma2_next` (rtol 1e-15), and the
  simulation's model and parameters equal to the fit's (`sim.spec.model_id` == the fit spec's model id and every
  `sim.params` field equal to the fit's at rtol 1e-15; a mismatch **raises naming `sim`**, since a conditioned sample of
  another model is a wrong number, not a flag). Without `fit=`, `point_in_time=False` with reason
  `"origin_state_unverified"` (a supplied σ²_0 proves nothing about the as-of state); burn > 0 or an unconditional
  start gives `point_in_time=False` with `"burn_in_start"`. The fit's own `lookahead` / `point_in_time` propagate.
- **VR3b RFSV (non-Markov).** `simulate_rfsv` starts the fOU at `X0` with no history, so an RFSV sample is **never**
  conditioned on the as-of state: `shocks_from_rfsv` always sets `point_in_time=False` with reason
  `"non_markov_no_history"` (documented limitation; a history-conditioned RFSV generator is Deferred, §14).
- **VR4 Drift and horizon (conventions §7; HP-21).** The drift convention is recorded per generator (GARCH: log-return
  mean per session; RFSV: simple Euler drift per session; Heston: continuous annual). `horizon_sessions` (int, the
  generator's clock) and `horizon_years` (ACT/365F, the τ roll in `revalue_scenarios`) are **both explicit and
  required on every adapter**, including `shocks_from_heston` (recorded there; P8 does not convert one into the
  other); one session is never silently 1/252 of a year. Clock checks: GARCH raises naming `horizon_sessions` when it
  exceeds `sim.returns.shape[-1]`; RFSV raises naming `horizon_sessions` when `horizon_sessions·steps_per_day` exceeds
  the simulated length; Heston raises naming `horizon_years` when |horizon_years − paths.times[−1]| > 1e-12·max(1, T).
- **VR5 Vol shocks and Heston rows (decided at contract level).** No vol shocks: sticky-strike, IV held (documented
  limitation). **Heston rows are refused in P8 VaR:** `revalue_scenarios` has no per-scenario model-state input and
  refuses dv ≠ 0 on model-parameter rows (exposure L11 / HP-28; scenarios.py at 7d54a27), and a Heston `PricerSpec`
  fixes v0 in its params. So `var_report` raises ValueError naming `book` when the book has any row whose vol basis is
  a model parameter (`model:heston:sqrt_v0` and any other non-`bs_iv` basis). A `shocks_from_heston` sample may drive
  a BS-IV book (spot shocks only); its `v_T` is carried in the sample for reporting and is ignored by `var_report`
  with a diagnostics note `"v_T_not_used: joint (S, v) revaluation Deferred"`. Joint (S_T, v_T) Heston revaluation
  is Deferred (§14). A P-variance → IV `vol_map` is not built (owner question 17).
- **VR6 Estimators.** VaR = −X_(⌈nα⌉) (numpy `method="inverted_cdf"`); ES Acerbi-Tasche fractional form; a
  distribution-free order-statistic CI for VaR (binomial ranks) and an MC SE for ES. NaN P&L cells: `on_nan=
  "exclude"` (default; excluded and counted) or `"propagate"`; never silently dropped. α ∈ (0, 0.5).
- **VR7 Financing.** `financing` is a **required** keyword: `"none"` (declared and flagged `financing_booked=False`)
  or `"premium"` (adds −base_value·(e^{r·horizon_years} − 1) as a separate component). Transaction costs are declared
  0 in diagnostics. r and q are held (exposure limitation, stated).
- **VR8 Single underlying.** A sample covers one underlying; a book with positions on another underlying raises
  naming `book` (no silent hold-fixed). Joint multi-asset P generators are Deferred.

**SA-rules — statarb factors and cointegration (B5)**
- **SA1 EC7 move (plan §4 P8 bullet; owner question 6).** `ols_hedge_ratio` delegates to `econometrics.ols(y, x,
  add_constant=True)` and `rolling_ols` to `econometrics.rolling_ols(y, x, window=w)`. Signatures, return types
  (`hedge_ratios.OLSResult` fields; the `{"alpha", "beta", "window"}` dict), the `len ≥ 8` / `window ≥ 8` rules, the
  `_engle_granger` delegation and the pinned docstring text (`test_kalman_point_in_time.py`) are kept; `se_beta`,
  `n_obs` are additive dict keys. **Not bit-identical** (pivoted QR vs SVD lstsq; measured ≤ 4.8e-13 relative on alpha,
  2.2e-13 on r2, 1.27e-14 on beta on numpy 1.26, 1.14e-12 absolute residuals at price level 2000): the lead re-pins
  `tests/statarb/test_eg_delegation.py` at the tolerances of §6.2 SA-G10 (lead edit at **G5a-start**). Behaviour
  changes (regression test first, CHANGELOG): NaN input to `ols_hedge_ratio` raises (legacy returned β = NaN); inf
  input to `rolling_ols` raises (legacy produced NaN windows); **a constant `x` into `ols_hedge_ratio` raises naming
  `x`** (econometrics' rank check; legacy lstsq returned a min-norm β with an inf / NaN `beta_se`). `half_life` keeps
  its legacy contract except for the defect: a small wrapper over the AR(1) slope (computed as `ou_from_ar1` does,
  then mapped by the wrapper, not a field copy): **b_AR ≥ 1 (legacy b_Δ ≥ 0) → +inf, unchanged** (so
  `hedge_ratio_report["spread_half_life_bars"]` on a non-mean-reverting spread stays inf); **b_AR ≤ 0 → NaN with no
  RuntimeWarning** (legacy warned, and at b_AR = 0 exactly returned a plausible 0.0); otherwise −ln 2 / ln b_AR.
- **SA2 Multi-response OLS.** `econometrics.regression.ols_multi` [X append-only; B5; owner question 7]: coefficients,
  residuals, r² for Y (n, m) on one design, reusing the module's QR solve; existing functions unchanged.
  `statarb.factors.factor_residuals` uses it (a per-name `ols` loop costs ≈ 0.75 ms per call).
- **SA3 Avellaneda-Lee specifics are UNVERIFIED** (paper not in the repo; spec §7 #5): weights Q = v/σ_i, bands 1.25 /
  1.25 / 0.75 / 0.50, κ > 252/30 (via `SESSIONS_PER_YEAR`), 60-session residual window, 15 factors. They are labelled
  presets (`"al2010_unverified"`), never golden replications; there are no AL results to replicate. The AL (2010)
  PDF joins the plan §7 "PDFs needed" row.
- **SA4 Factor count.** Default `rule="mp"`: count eigenvalues above λ+ = σ²(1 + √q)², σ² = 1, q = N/T (the spec's
  "T/N" wording is the inverse ratio; MS-40); margins reported; k = 0 valid; cap min(N, T − 1). Bulk rescaling is an
  explicit labelled option (over-counts under heterogeneous idiosyncratic variance).
- **SA5 Units.** κ stored per bar and annualized with `dt` (default `1/SESSIONS_PER_YEAR`); half-life in bars and
  years; no 252 literal in `statarb/` (tokenize scan extended to statarb at G0).
- **SA6 Point-in-time.** Rolling windows (t − W, t]; outputs before the first full window NaN; a future perturbation
  leaves earlier outputs bit-identical (implementation constraint: each window is computed on a **fixed-shape slice**
  — a per-t loop or `sliding_window_view` with per-window reductions — never a matmul / pairwise sum whose length
  depends on the full T, so earlier rows are computed identically); signals formed at t act at t + 1 (`signal_note`, as `rolling_ols`). The
  Engle-Granger gate is a static in-sample screen (`point_in_time=False`). Signals are data: positions only, no P&L,
  costs or borrow (backtest harness Deferred).
- **SA7 Imports.** `statarb/factors.py` and `statarb/cointegration.py` may import `dlab.econometrics` at module level;
  `hedge_ratios.py` keeps its lazy style; econometrics never imports statarb.

**ID-rules — Track A identification lab (B6)**
- **ID1** `attribution/panel.py`, `identification.py`, `synthetic.py` [N], appended after `recalibration` in the
  attribution import order (lead pin edit at G10); no `dlab.structures` import at any level; OLS, HAC, VIF, condition
  numbers and partial R² only through `dlab.econometrics.regression` (imported inside functions).
- **ID2** Timestamps are `datetime64[ns]` UTC plus a tz string (pandas conversion only in `data/io.py`). Pairs never
  forward-fill: a contract missing at t1 is dropped and counted. Greeks at t0 only.
- **ID3 Clock.** Declared on the panel build: `clock="calendar"` (ACT/365F) or `"trading"` (1 session =
  1/`SESSIONS_PER_YEAR` for both diffusion and τ decrement). Lab default and the synthetic worlds: `"trading"`
  (owner question 19).
- **ID4 R1 in the constant-σ BS world** drops the vega column explicitly (dσ ≡ 0 makes the design rank-deficient and
  `econometrics.ols` raises, GV-12); dropped columns are recorded. `simulate_bs_world` records `iv = σ` **exactly**
  (no inversion from simulated prices), and `identify` drops the vega column when sd(dσ) ≤ 1e-12·max(1, sd(dS)/S0)
  (never relying on the QR rank tolerance to see 1e-12 noise). Tolerances per horizon (§7.2).
- **ID5 R2 / R6.** Bucket estimators with HAC / cluster SEs; R6 compares Corr_B(Γ̂, Γ_BS) with Corr_B(Γ̂, Γ^sh)
  using `greeks.shadow` (β from `trailing_spot_vol_beta` or a `vol.surface.SkewBeta` with its rule named, GV-30).
  Acceptance on correlations and relative bands, never z-bands (the higher-order remainder bias dominates the SE).
  **SkewBeta route (shared with GR2):** `greeks.shadow.shadow_greeks` accepts only float / array / `SpotVolBeta` and
  labels β `"P"`; a SkewBeta is a Q-model quantity. So the caller (`identify`, `option_shadow_surface`,
  `book_shadow_surface`) duck-types it (object with `.rule`, `.beta`, `.measures`; no `dlab.vol` import at module
  level), passes `float(beta)` to `shadow_greeks`, then **overwrites** the labels of `beta` and of the shadow fields:
  `beta` → `SkewBeta.measures["beta"]` (`"Q-model:smile_dynamics:<rule>"`), shadow fields → (greeks measure, that
  label); records `beta_source="skew"` and `rule`. An object lacking `.rule` / `.measures`, or with an empty rule
  string, raises naming `spot_vol_beta`. A plain float β is labelled `"P"` (shadow's own convention) with
  `beta_source="float"` recorded.
- **ID6** Multiple testing across buckets: `"bonferroni"` (default), `"holm"`, `"bh"`; m, α / q, z_B, raw and
  adjusted p and rejections recorded. Every S6-derived item is labelled "approximation of S6; estimator unknown (U4)".
- **ID7** Heston-world (ρ < 0) results are **reported as found, never asserted** (spec §6 A6, §10.4); the asserted R6
  ground truth is the deterministic linear spot-vol world.
- **ID8 Labels (field → labels maps; no single `measure` when mixed).** `AttributionPanel` and `PairSet` carry
  `measures` (field → tuple of labels), never one `measure`. Observed panel (`from_arrays` default): S, V, bid, ask,
  iv → ("traded",). Synthetic panels: S → ("P",); V and iv → (pricing label,) — `"Q"` for the BS and linear worlds
  (BS prices), `"Q-model:heston"` for the Heston world. `PairSet`: Greek fields (delta … speed) → ("Q",); moves dS,
  dsigma, dV and y → the panel labels of their source fields (y mixed: (V label, S label)). `planted_exposure_panel`
  → all fields ("P",) (a synthetic regression fixture). Loadings / bucket estimates mixed (`measures` → ("Q", "P")) —
  new sanctioned mixed tuples (conventions §13), tested in `infra/test_p8_labels.py`.

**GR-rules — Greeks labs (B7)**
- **GR1** `greeks/regimes.py` [N]; flip heuristic labelled [HEUR]; `basis="mean_vs_sd"` (spec) | `"sd_vs_sd"`
  (GV-04, factor √2). Positions: R from the position's Γ and ν; ν_pos = 0 cells NaN plus a diagnostic. Vol-point
  conversion only through `greeks.units` (the vol-point size of the `ConventionSet`; no 0.01 / 252 literal).
- **GR2** Shadow Greek surfaces are **new functions** in `greeks/surfaces.py` (`option_shadow_surface`,
  `book_shadow_surface`); `option_surface` / `book_surface` / `structure_surface` keep their frozen signatures.
  One β per underlying; a `SkewBeta` must carry its rule and is unwrapped and relabelled as in ID5 (never passed
  to `shadow_greeks` as an object, never left labelled `"P"`); labels mixed (greeks measure, β label). Smile-aware
  (sticky-moneyness) surfaces along the spot axis are **not** implied (owner-gated, Deferred).
- **GR3** Rendering through matplotlib only (3-D axes for the Helvia trio; measured 1.35 s full resolution); no
  plotly. Display values come from `option_surface(kind="display")`, never rescaled in viz. The figure labels display
  sign and hedge-flow sign (opposite) and lists the assumed conventions and the U6 vanna tick mismatch.
- **GR4** G4 normalization: each curve over a declared session range with a declared floor (default 1 session);
  the "months volga, weeks vanna, last sessions charm" narrative is **reported, not asserted** (GV-34).

**DG-rules — Track D graph, D5, V1–V4 (B8)**
- **DG1** `distributions/catalog.py`, `relationships.py`, `sampling.py` [N]: exactly the 21 nodes and 44 edges of
  the spec §4.1 table (GV-13); types transform 17, special 10, limit 10, closure 7 (self-loops). SciPy loc / scale
  conventions; Geometric in trials (support 1..), NegBinomial in failures (support 0..), with the explicit shift on
  edge 2; edge 39 implemented in the corrected scale form e^{−X/λ} (GV-31).
- **DG2 A10 (GV-32).** Continuous transform / special / closure edges: **27 continuous edges, 28 KS statements**
  (closure edge 26 has two statements, 26a mean of Cauchys and 26b 1/X); one-sample KS vs the exact target CDF,
  n = 1e5, fixed seed; each statement passes at **p > α/m with m = 28** (Bonferroni, α = 1e-3); D and the raw p are
  recorded per statement (`EdgeVerdict.sub_verdicts` for edge 26); no p-value is pinned. `sample_node` draws only
  through numpy `Generator` methods (never scipy `rvs`, whose algorithms differ between scipy 1.11 and 1.18);
  `verify_graph` spawns one child per edge in ascending edge id order (`make_rng(seed)[0].spawn(44)`, child i for
  edge i + 1; two-statement edges split their child with `.spawn(2)`). Discrete edges (1, 2, 3, 5, 9, 10, 12): exact
  pmf / convolution identities, no KS. Limit edges (4, 6, 7, 8, 11, 13, 20, 21, 24, 29): exact sup-CDF distances at
  k = 10, 100, 1000, strictly decreasing (ladders built as `10**j` from j = 1, 2, 3 — the edge-7 hypergeometric
  N = 100·k is written `100 * 10**j`; no literal 10000 in `distributions/`).
- **DG3** D5 and the graph figure in a new `viz/dgraph.py` (prefix `dg_` / `Dg`); D5 may wrap
  `viz.structures.binomial_convergence_data` (never redefine its unprefixed `ConvergenceData`). The order test uses
  the envelope max_{n∈[N,2N]}|err| (or even n at the money), never a doubling-grid slope (GV-33).
- **DG4** V1–V4 in a new `viz/volforecast.py` (prefix `vf_` / `Vf`) over `volforecast.garch` / `ewma` / `bridge`
  (total-variance matched σ_BS = √(TV/T_cal), GV-15 / GV-23); EGARCH / APARCH / DCC excluded (Deferred). V4 labelled
  `"P-forecast:<model>"`.
- **DG5** Figures are static matplotlib; the graph uses a hand-specified fixed layout (no networkx).

**FG-rules — figures and notebooks (all builders)**
- **FG1** `*_data` builders are pure numpy frozen dataclasses with `measures` / `measure`, `units`, `caption` and a
  source / assumption footer; `plot_*` import matplotlib inside the function. Prefixes unique across `dlab.viz`:
  `ba_` (Bachelier), `mv_` (meanvar), `h93_` (Heston-93), `mc_` (MASTER charts), `sa_` (statarb), `id_`
  (identification), `gk_` (Greeks labs), `dg_` (graph, D5), `vf_` (Track V), `risk_` (VaR, VRP template); class names
  with the capitalized prefix.
- **FG2** Notebooks are `# %%` scripts honouring `DLAB_FIGURE_DIR` (default `docs/figures/<dir>/`), run headless,
  never import `dlab.tests`, and have a `*_QUICK=1` reduced mode for the non-slow smoke test; the full run is `slow`.
  Figure dirs: `bachelier1900/`, `markowitz1952/`, `heston1993/`, `mc_lab/`, `statarb/`, `identification/`,
  `greeks/`, `distributions/` (graph, D5, Track D dashboard), `volforecast/` (V1–V4, Track V dashboard), `risk/`.
  `distributions/` and `volforecast/` are **shared with the P6 notebooks** (`distributions_lab.py`,
  `volforecast_lab.py`): every P8 file written there starts with `dg_` / `vf_` and differs from every P6 filename
  (the lead lists the P6 names at G0); no P8 notebook ever clears or deletes a figure directory, and G10
  regeneration runs the P6 and P8 notebooks of a shared directory one after the other.

### 0.4 ERRATA entries the lead adds at kickoff (wave 0; trace_check validates ids)
Append to specs/ERRATA.md as `## Phase 8 additions (<kickoff date>)`, in the Phase 5–7 format (a preamble naming the
oracle package `src/dlab/tests/_p8_oracle/` and stating that every number was re-measured with it; "### New
entries"; "### Clarifications to existing entries (no new id)"). Ids are drafting-time ids (header note). The lead
re-runs every number with `_p8_oracle` before writing it.

**BA-26** · CORRECTION (M) · ERRATA BA-08 (the "store exact computed values … as the regression baseline" list)
- *Issue:* BA-08's 4-dp prime baseline (0.7071, 0.4710, 0.2460 / 0.4270, 0.3322, 0.2021) does not reproduce.
- *Evidence:* k = 5, t = 30, σ_T = 5√30·√(2π) = 68.6468; Brent root of h(m) = σ_Tφ(m/σ_T) − m(1 − Φ(m/σ_T)), checked
  by quadrature (≤ 5e-15): h = 50 → m −37.325083, P_ex 0.706685, P_profit 0.426756; h = 25 → m 4.912440, 0.471476,
  0.331511; h = 10 → m 47.266017, 0.245557, 0.202081. Differences from the BA-08 list: −4.2e-4, +4.8e-4, −4.4e-4,
  −2.4e-4, −6.9e-4, −1.9e-5. BA-08's own 3-dp evidence (0.707, 0.471, 0.246 / 0.427, 0.332, 0.202) is consistent; its
  "spread 12.68" vs exact 12.674917.
- *Correction:* Use the 6-dp values recomputed by an independent closed form inside the test; never the BA-08 4-dp list.

**BA-27** · SCOPE (L) · spec §3.5 / §9.2 ("∂²C/∂K² = Gamma"; density equals Gamma)
- *Issue:* The identity holds only in undiscounted forward space.
- *Evidence:* In discounted spot space Γ_S = e^{(r−2q)T}φ(d)/σ_T while ∂²V/∂K² = e^{−rT}φ(d)/σ_T; ratio
  e^{2(r−q)T} = (∂F/∂S)² = 1.030455 at r 0.05, q 0.02, T 0.5.
- *Correction:* Apply the identity to `price_forward`, or test e^{rT}∂²V/∂K² = forward-space Γ.

**BA-28** · CORRECTION (L) · catalog BA.C02 degenerate branch ("Γ = Vega = Θ = 0 at σ_T = 0")
- *Issue:* At F = K the σ_T → 0 limit of Γ = φ(0)/σ_T is a Dirac mass, and vega = √Tφ(0) ≠ 0 at σ_N = 0, T > 0.
- *Evidence:* Γ(σ_N = 1e-k, F = K, T = 1) = 0.39894·10^k; vega(σ_N → 0, F = K, T = 1) → 0.3989422804.
- *Correction:* Off the money Γ = Θ = 0 and vega = 0; at F = K, Γ is NaN plus a warning (owner decision R2), vega =
  √Tφ(0), Θ = 0 for T > 0 and NaN at T = 0.

**MK-25** · CORRECTION (M) · ERRATA MK-13 ("SLSQP at E = max μ also returns (.5, .5, 0)") and spec Alg C endpoint
- *Issue:* At E = max μ the target equality plus the active bounds violate LICQ; SLSQP's answer is scipy-version
  dependent and can be a false success.
- *Evidence:* μ = (.10, .10, .05), Σ = [[.04, .002, .001], [.002, .04, .001], [.001, .001, .02]]; exact endpoint
  (.5, .5, 0), V 0.021. Normalized SLSQP, ftol 1e-12 (and 1e-15), equal-weight start: numpy 2.5.5 / scipy 1.18.1
  returns (0.414934847063, 0.585065152937, 0), success=True, V 0.0215499 (+2.62%); numpy 1.26.4 / scipy 1.11.4
  returns (0.5, 0.5, 0). Unnormalized default x0: (0.146, 0.854, 0), V 0.0305, "Inequality constraints incompatible"
  on 1.18; (0.954, 0.046, 0), V 0.0366, success=True on 1.11. Relative KKT stationarity of the false success 0.150 vs
  ≤ 2.3e-5 on 920 healthy points.
- *Correction:* Compute the endpoint as the GMV restricted to argmax μ (never with the target equality); KKT-verify
  every SLSQP point with a 1e-4 relative stationarity threshold.

**HP-34** · CLARIFICATION-ADDITIONAL (L) · spec §4.1 / §4.3 and catalog HP.C17 ("density integrates to 1")
- *Issue:* On the plotting grid the check fails for the Fig 3 ξ = 0.4 density (exponential Heston tails).
- *Evidence:* Table 1 with ξ = 0.4, ρ = 0: mass 0.99998 and variance short by 0.2% on [−0.6, 0.6] (pdf(±0.6) ≈
  1.2e-4); on [−2.5, 2.5] mass 1.000000000000 and mean / variance equal κ1 / κ2 to 10 digits.
- *Correction:* Mass and moment checks on a wide grid or by quadrature; never on the plotting grid.

**MS-39** · ADDITIONAL (M) · spec §3.11 s-score ("κ = −ln b/dt … discard names with half-life above a threshold")
- *Issue:* Over short windows b̂ is biased down, so κ̂ is biased up and a half-life filter admits slow names.
- *Evidence:* 61-point windows, 4000 reps, seed 7: mean b̂ − b = −0.0757 / −0.0697 / −0.0591 at κ 8.4 / 25.2 / 63
  per year (Kendall −(1 + 3b)/n: −0.0650 / −0.0619 / −0.0556); median κ̂ 25.1 / 40.7 / 78.5; P(b̂ ∈ (0,1)) 0.9895 /
  0.9995 / 1.0.
- *Correction:* Document the bias; validate filters by simulation; a Kendall-adjusted b is an opt-in flag only.

**MS-40** · CAVEAT (L) · spec §3.11 ("k by … Marchenko-Pastur noise edge", "T/N")
- *Issue:* Under-specified edge; the spec's T/N is the inverse of q = N/T in (1 ± √q)².
- *Evidence:* N 100, T 500 plain edge λ+ 2.094427191: pure-noise k ≥ 1 in 34/400 (8.5%); planted heterogeneous
  3-factor model with bulk-mean rescaling gives k ∈ {6, …, 9} in 60/60; plain edge 3 in 200/200; q = N/(T − 1) gives
  λ+ 2.0953.
- *Correction:* State σ² and q explicitly (default σ² = 1, q = N/T) and report margins.

**GV-31** · CORRECTION (L) · spec §4.1 relationship table edge 39 (e^{−λX} label)
- *Issue:* Wrong under the scale convention §4.1 adopts.
- *Evidence:* λ = 2, n 1e5, seed 20261129: KS D 0.4728 (exact sup|u^{1/λ²} − u| = 0.4724703 at u = 4^{−4/3}); the
  corrected e^{−X/λ} gives D 0.0025, p 0.56; the printed form passes at λ = 1.
- *Correction:* e^{−X/λ}; tests use λ ≠ 1.

**GV-32** · CORRECTION (M) · spec §6 A10 / catalog GV.C16 ("limit edges: KS distance monotone decreasing along
n = 10, 100, 1000")
- *Issue:* A sampled KS distance cannot see O(1/k) limit errors; KS p-values are invalid for discrete targets.
- *Evidence:* Exact sup-CDF distances at k = 1000: 1.08e-3 (edge 4), 1.32e-4 (7), 2.71e-4 (8), 6.88e-5 (20), 1.58e-4
  (24), 7.39e-4 (29), all below the n = 1e5 KS noise ≈ 0.87/√n ≈ 2.7e-3. Hypergeometric along N = 10 with n = K = 10
  is degenerate.
- *Correction:* Exact CDF distances for limit edges (N ≥ 10K for the hypergeometric), exact pmf / convolution
  identities for discrete edges, KS only for continuous targets.

**GV-33** · ADDITIONAL (L) · spec §4.5 D5 and plan §5.2 ("convergence tested as order (log-log slope)")
- *Issue:* Off the money the CRR error on a doubling n-grid is non-monotone; its fitted slope is misleading.
- *Evidence:* BS(100, 110, .5, .03, .01, .25) = 3.723010045183269; n·err = −0.07, −0.68, +0.96, +0.18, +1.26, +1.23,
  +0.39 at n 25 … 1600; fitted slope −0.669; envelope max_{n∈[N,2N]}|err| = 2.908325e-2, 1.450682e-2, 8.194120e-3,
  4.220683e-3 at N 50 / 100 / 200 / 400 (slope ≈ −0.93); ATM even-n n·err → −2.000.
- *Correction:* Test the envelope (or even n at the money).

**GV-34** · ADDITIONAL (L) · spec §4.5 G4 ("normalize each to its own max") and the S5 narrative
- *Issue:* (a) Band-max |charm| grows like 1/τ (GV-03), so its own-max normalization is set by the session floor.
  (b) Under flat-σ single-option BSM |volga| and |vanna| peak at essentially the same sessions-to-expiry.
- *Evidence:* K 7500, σ .18, q −1000, sessions geomspace(.1, 252): argmax sessions S/K .95 volga 20.40 vs vanna 21.59
  (charm 6.86); S/K 1.05 18.46 / 17.67 (6.14); ratio 0.94–1.05 across cases; band-max charm argmax at the 0.1 floor.
- *Correction:* Declare floor and range; report the narrative as not reproduced by single-option BSM ("charm last"
  is reproduced).

**Clarifications (no new id).**
- MK-04 / MK-17: the printed eigenvalues [.0063, .2537] and [0, .2] are those of the Hessian 2H of V(X₁, X₂), not of
  the footnote-8 matrix H (eig 0.003153, 0.126847). The PD conclusion is unchanged.
- GV-04(c): for flat-σ, common-expiry multi-leg positions ν = ΓS²στ is linear in the legs, so the flip is still a
  plane (7400 / 7600 spread: R = 1.000000 at every S at 4 sessions); it is not a plane only with per-leg σ (R 0.49–1.83)
  or mixed expiries (calendar: 0.077–0.375).
- GV-12: the daily R1 deviation is design-dependent (7.3e-3 in GV-12's unrecorded design; 1.059e-3 in the §7.2 design);
  tolerances are per horizon and the lab records its clock.

### 0.5 Common conventions for Phase 8 code
- **Units.**
  - Prices, strikes, spots, forwards: currency per share. Rates, lognormal vols: decimal annualized ACT/365F. σ_N:
    price units per √year. First-passage times: years. Paper units only in `bachelier.{carry,estimation,replication}`.
  - Markowitz: μ, E decimal per input period; V decimal² per period; weights fractions; counts dimensionless; no
    implicit annualization.
  - Heston-93: x = ln(S_T/S_0) decimal; density per unit x; cumulants in powers of x.
  - statarb: returns decimal per bar; κ per bar and per year (dt explicit); half-life bars and years.
  - Greeks labs: raw calculus; display only through `greeks.units` (D5); sessions are counts, `sessions_per_year`
    from `core.daycount.SESSIONS_PER_YEAR`.
  - VaR: currency for the whole position; horizon in sessions and ACT/365F years.
- **No unit literals.** Tokenize scans (§1.3) forbid NUMBER tokens 365 / 360 / 252 / 1e4 / 10000 and `*100`, `*0.01`,
  `/365`, `/252` sequences in `models/bachelier.py`, `bachelier/`, `meanvar/`, `statarb/factors.py`,
  `statarb/cointegration.py`, `greeks/regimes.py`, `attribution/{panel,identification,synthetic}.py`,
  `distributions/{catalog,relationships,sampling}.py`, `exposure/p_scenarios.py` (the existing exposure hygiene scan
  covers it too). Paper constants (365/307, coupon 300 c/yr, b = 0.264, k = 5) live as named constants in
  `bachelier/replication.py` / `carry.py`, built from `core.daycount` where a day count is meant (the scan exempts
  only the named-constant assignment lines listed in the hygiene file).
- **Measure labels** (`validate_measure`; single-or-mixed rule):

  | quantity | label |
  |---|---|
  | `bachelier.price_forward` | `"Q-model:bachelier"`, model_id `"bachelier:forward"` |
  | `bachelier.price`, `dlab.price(..., model="bachelier")` | `"Q-model:bachelier"`, model_id `"bachelier"` |
  | `implied_normal_vol` | no label (inherits the price's; info has none) |
  | first passage, primes, calls-of-more, take-profit, bridge | `"Q-model:bachelier"` |
  | `bachelier.estimation.*`, `bachelier.carry` probabilities with drift | `"P"` |
  | `reproduce_1900()` rows | per-row label above plus `tag="calculated"` |
  | `MeanVarInputs`, `PortfolioStats`, `FrontierPoint`, `FrontierResult`, `GeometryResult`, `AnalyticFrontier`, `TwoAssetResult` | `"P"` or the caller's `"P-forecast:<m>"`; Q raises |
  | `HESTON93_TABLE1` params, `log_return_cumulants`, `log_return_density`, H93 plot data | `"Q-model:heston"` |
  | `mc_se_ladder_data` | `"Q"` (the SE ladder's label); `mc_merton_smile_data` `"Q-model:merton"` |
  | statarb `CorrPCA`, `FactorCount`, `Eigenportfolios`, `FactorResiduals`, `OUFit`, `RollingSScore`, `BandSignals`, `GateResult` | `"P"` |
  | `AttributionPanel`, `PairSet` | `measures` field → labels map (ID8): observed S / V / iv ("traded",); synthetic S ("P",), V / iv (pricing label,); PairSet Greeks ("Q",), moves from their source fields |
  | statarb `Alignment`; `planted_exposure_panel` | `"P"` |
  | `NormalScenarioGrid` | no measure (a deterministic scenario specification); named exemption in `infra/test_p8_labels.py` |
  | `annualize` tuple | plain arrays (outside the label rule; documented) |
  | `sa_hedge_tracking_data` | `"P"` |
  | `dg_dashboard_data`, `vf_dashboard_data` | `measures` per panel (the component builders' labels) |
  | `IdentificationReport` (mixed) | loadings, bucket Γ̂, correlations, p-values → ("Q", "P"); diagnostics of the design → ("P",) |
  | synthetic worlds | `"P"` paths; the Heston world `"P"` paths repriced under `"Q-model:heston"` (mixed) |
  | regimes `RegimeMap`, `RegimeTimeline`, flip kernels | `"Q"` (Greeks) and the declared σ_σ as `"P"` assumption → mixed ("Q", "P") |
  | shadow surfaces | `measures`: shadow fields → (greeks measure, β label) |
  | `RelationshipGraph`, `EdgeVerdict` | no measure (pure probability); `measure=None` documented and exempted in the labels test by name |
  | D5 data | `"Q"` |
  | V1–V3 data | `"P-forecast:<model_id>"`; V4 → ("P-forecast:<model_id>",) price under Q-at-forecast-vol: mixed ("P-forecast:<model_id>", "Q") |
  | `PShockSample` | its generator's P label |
  | `VaRResult` (mixed) | var, es, ci → (distribution P label, *pricing measures*) |

  New sanctioned mixed tuples (conventions §13): identification loadings, regimes, shadow surfaces (incl. the
  SkewBeta form (greeks measure, `"Q-model:smile_dynamics:<rule>"`)), V4, VaR, the panel / pair maps. Measure-free
  exemptions, each named in `infra/test_p8_labels.py`: the graph objects (pure probability law facts) and
  `NormalScenarioGrid` (scenario specification).
- **Dataclasses.** `@dataclass(frozen=True, kw_only=True)`; `eq=False` on every result type and every type with an
  ndarray field; mapping fields are read-only `MappingProxyType` copies; arrays read-only copies; result scalars
  Python floats. Value types without arrays (`NodeSpec`, `EdgeSpec`, `PrimeQuote`) may keep `eq=True`.
- **Validation.** Invalid input raises ValueError naming the argument; unreachable numerics give NaN plus a reason
  code; sweeps record per-point failures as NaN plus a status. No RuntimeWarning is ever emitted.
- **R1 scope** (kernels that follow R1): `bachelier.price_forward`, `bachelier.price`, `implied_normal_vol` (and its
  info arrays), `bachelier.first_passage.{touch_prob, fp_density, fp_cdf, fp_mode, fp_median, truncated_mean,
  absorbed_density, no_touch_mass}`, `bachelier.primes.prime_value`, `bachelier.bridge.{normal_from_lognormal,
  lognormal_from_normal}`, `bachelier.carry.{directional_probability, buyer_advantage}`,
  `bachelier.estimation.{sigma_n_from_k, k_from_sigma_n}`; `log_return_density` (over x, inside its result);
  `marchenko_pastur_edges`, `marchenko_pastur_pdf`, `marchenko_pastur_atom`; `regimes.{flip_ratio, flip_tau, sigma_sigma_from_d}`;
  `identification.bonferroni_power`. Everything else returns a result object or a fixed-shape array documented in
  its docstring (matrices, panels).
- **Docstrings.** Purpose, equations (paper / spec numbers), units, a `Sources:` line (spec §, catalog card, ERRATA
  ids including §0.4 after the G0 id map), limitations, and a tag:

  | tag | components |
  |---|---|
  | [R-exact] | Bachelier price / Greeks / ATM probabilities / first-passage closed forms / prime h(m) / take-profit closed form; the Markowitz analytic frontier, two-asset, footnote-8 geometry and footnote-12 identity; Heston-93 Table 1 cumulants and Lewis prices; MP edges and density; OU ↔ AR(1) map; Bonferroni / BH arithmetic; G1 closed forms; graph exact identities |
  | [R-approx] | the 1900 replication tables (calculated, not as printed); Heston-93 Figs 1–4 (qualitative per HP-08); carry / advantage "as printed" forms |
  | [M] | normal IV, primes / calls-of-more root finding, scaled SLSQP + polish + KKT, active-set enumeration, CF cumulants by contour FFT, CF → density inversion, corr-PCA, residual regressions, rolling s-score, identification regressions, A10 sampling, VaR / ES estimators |
  | [X] | normal scenario grid, diversification ratio and ENB, `ols_multi`, eigenvector alignment by assignment, band signals, shadow surfaces, D5 envelope, P-scenario adapters, financing line |
  | [H] | flip heuristic, AL presets (unverified), MP plain edge, BS-world clock, Kendall adjustment option |

  Replication tests are marked `replication` (exact / approximate in the docstring); tests over 5 s `slow`; timing
  guards `performance`.
- **Point-in-time rules (conventions §7; plan §5.3).** (1) statarb rolling outputs and identification deciles use
  trailing windows only; a future-perturbation test per rolling function. (2) VaR samples are conditioned on the as-of
  state (VR3) and inherit `point_in_time` / `lookahead` from the fit. (3) Bachelier calibration estimators use data
  ≤ origin only. (4) Every simulation takes an explicit drift and label; the replication hedging illustration (B2)
  takes explicit drift, financing and `transaction_cost` (default 0.0, recorded and flagged `costs_booked=False` in
  the output when 0) inputs and is labelled `"P"`. (5) Survivorship (plan §5.3): `CorrPCA`, `MeanVarInputs.from_returns`
  and `AttributionPanel` record `diagnostics["survivorship"]` = "universe as supplied; survivorship not checked" (and
  the names dropped by `missing="exclude_names"` where applicable).

### 0.6 Upstream public APIs Phase 8 relies on (verified read-only on 7d54a27 by AST, 2026-11-29; **re-verified at G0** on the Phase 7 close-out commit, §1.1)

> **G0 re-verification (2026-11-30, HEAD 15e29e9, both venvs; `<scratch>/p8_w0/w0_api_probe.py`).** Every
> signature, field list, constant, order and pin below was re-read by an `inspect` probe on numpy 2.5.5 / scipy 1.18.1
> and numpy 1.26.4 / scipy 1.11.4: **no difference** from the 7d54a27 reading. Precisions from the Phase 7 fix round
> (CHANGELOG v0.8.0 "Changed behaviour"), binding for builders:
> - `HestonParams` fields are `kappa, theta, xi, rho, v0, measure, lam, provenance`; **`HestonParams.replace(measure=…,
>   lam=…)` raises ValueError** (use `to_p` / `from_p`); `replace(kappa=…, xi=…, …)` is the H93-2 override route.
> - `heston.price_grid(greeks=True)` returns grid Greeks; cells missing `quad_tol` on the shared node set are re-solved
>   on v0-clustered node sets (`diagnostics["v0_clusters"]`). `heston.price` / `price_mc` / `_log_cf_x` unchanged.
> - `vol.surface.SkewBeta` fields `rule, tau, K, k, skew, beta, measures, units`; `skew_spot_vol_beta` raises a
>   ValueError naming `K` where the interpolant gives non-positive total variance; `VolSurface.iv(return_info=True)`
>   gains `info["code"]`.
> - `api._REQUIRED_PARAMS == {"heston": (kappa, theta, xi, rho, v0), "merton": (lam, mu_j, delta)}`; `_NEEDS_SIGMA`
>   = {black_scholes, binomial, monte_carlo, finite_difference, baw, bjs, merton}; `_MODELS` = (black_scholes,
>   binomial, monte_carlo, finite_difference, baw, bjs, merton, heston); `exposure.pricing.MODELS` the same tuple
>   order with `heston` last.
> - `dlab.__all__` = (…, "roughvol", "calibration", "rates", "Option", "Position", "Market", "GreekVector",
>   "PricingResult", "scenario_grid", "__version__"): `meanvar`, `bachelier` go right after "rates" at G10.
> - `vol.implied.__all__ == ["implied_vol", "REASON_CODES"]`; `models.heston` has no `__all__`; `statarb.__all__`
>   lists 8 names (`ols_hedge_ratio, rolling_ols, KalmanHedgeRatio, quantile_hedge_ratio, tls_hedge_ratio, iv_2sls,
>   half_life, hedge_ratio_report`); `KalmanHedgeRatio(q_scale=1e-5, R=None, *, n_init=None, p0_scale=1000.0,
>   lookahead=None)`; `hedge_ratio_report(y, x, window=60, tau=0.1, q_scale=1e-5, n_init=60)`.
> - `econometrics.ewma_cov(X, *, lam=0.94, init="backcast", measure="P")`; `garch.fit(returns, spec=GarchSpec(p=1,
>   o=0, q=1, dist="normal", mean="zero"), *, init="backcast", cov_type="robust", lookahead=None)`.
> - `compat.require_extra(module)` takes the **module** name (`require_extra("cvxpy")` → extra `opt`;
>   `require_extra("matplotlib")` → `plot`), not the extra name.
> - G0 pin edits: `"bachelier"` appended to `MODELS_P5` (`infra/test_p5_imports.py`) and `MODELS_ALL`
>   (`infra/test_p7_imports.py`), **not** to the P5 `SUBMODULE_NAMES` (that test asserts the name is absent from
>   `dlab.__all__`, which lists the `dlab.bachelier` package from G10; the "stays a module / namespaced" rule is
>   carried by `infra/test_p8_imports.py`); `catalog`, `relationships`, `sampling` appended to P6
>   `SUBMODULES["distributions"]` and `SUBMODULE_NAMES["distributions"]`.
- **Substrate.** `core.result`: `PricingResult(price, greeks, stderr, diagnostics, measure="Q", model_id)`,
  `GreekVector(delta, gamma, vega, theta, rho, extras, *, epsilon, vanna, volga, charm, veta, speed, zomma, color,
  ultima, vega_kind)`, `VEGA_KINDS == ("sigma", "sqrt_v0", "normal_sigma")` (pinned), `MEASURE_LABELS`,
  `validate_measure`, `GREEK_UNITS`. `_util.arrays`: `all_scalar`, `as_float_array`, `as_real_array` (refuses bools),
  `to_output`, `finalize`. `_util.rng`: `DEFAULT_SEED = 0`, `make_rng(seed) -> (gen, info)`. `_util.compat`:
  `trapezoid`, `require_extra` (cvxpy → "opt", matplotlib → "plot"). `core.daycount`: `DAYS_PER_YEAR = 365`,
  `SESSIONS_PER_YEAR = 252`, `year_fraction`, `busdays_between`, `session_year_fraction`. `greeks.units`:
  `ConventionSet`, `to_display`, `display_units`, the `normal_sigma` vol point (0.01 of σ_N in price units).
- **Pricers.** `models.black_scholes.price(S, K, T, r, sigma, q=0.0, right="call", greeks=False, *,
  higher_order=False)`, `black76_price`, `d1`, `d2`; `greeks.bsm.price(S, K, T, r, sigma, q, right, greeks, *,
  order=1|2|3)` (bool-refusing, vectorized through 3rd order); `models.binomial.price(S, K, T, r, sigma, q=0.0,
  right="call", style="european", steps=501, method="crr", greeks=False)` (scalar per call; ≈ 10 ms at n 1001);
  `models.merton.price` (always pass `lam`, `mu_j`, `delta`).
- **Implied vol.** `vol.implied.implied_vol(price, S, K, T, r, q=0.0, right="call", *, return_info=False, tol=1e-12,
  max_iter=100)` and `REASON_CODES` (ok, low_vega, at_lower_bound; below_lower_bound, above_upper_bound,
  near_upper_bound, expired, nan_input, overflow, no_convergence). **Not R1** (one-element results collapse to float).
- **Heston (P7).** `heston.price(...)` frozen; `HestonParams` (`kappa, theta, xi, rho, v0`; `feller_ok`, `replace`,
  `as_kwargs`, `to_p`, `from_p`); `price_grid(S, K, T, r, q=0.0, right="call", *, params, v0=None, greeks=False,
  quad_tol, max_nodes)` (Q-labelled params; vectorized over S, K, T, v0; ≈ 4.7 ms for 61 strikes);
  `simulate_paths(params, S0, T, n_steps, n_paths, *, mu, measure="P", r=None, q=None, lam=None, store="terminal",
  seed=DEFAULT_SEED, batch_size=None) -> HestonPaths(times, S_T, v_T, int_v, int_sqrt_v_dWv, S, v, params, mu, r, q,
  measure, scheme, units, diagnostics)`; private `_log_cf_x(z, tau, kappa, theta, xi, rho, v0)`.
- **Paths (P5 / P7).** `paths.simulate_paths(S0, T, n_steps, n_paths, *, model="gbm"|"abm"|"merton", mu, sigma,
  ..., barrier, antithetic, seed, measure, r, q, batch_size)` (exact ABM, Brownian-bridge barrier weights;
  `PATH_MODELS` pinned); `se_ladder(S, K, T, r, sigma, q=0.0, right="call", *, n_steps, n_paths=100_000,
  estimators, beta="fixed", seed, batch_size) -> SELadder`.
- **Diagnostics.** `check_chain(S, strikes, taus, calls, puts, *, ..., model_family="lognormal"|"normal", ...)` and
  `check_model` (normal family skips limited liability; B7 / B17 flagged in lognormal mode).
- **api.** `price(option, market, model="black_scholes", greeks=False, **params)`; `_BROADCASTING = ("black_scholes",
  "binomial", "finite_difference")` and `_check_array_capability`; `_MODELS`, `_EUROPEAN_ONLY =
  {"black_scholes", "monte_carlo", "merton", "heston"}`, `_NEEDS_SIGMA`, `_REQUIRED_PARAMS`. `core.instruments.Option`
  (`right, strike, expiry, style, multiplier, *, instrument_id, underlying_id, expiry_at`; strike validated
  lognormal); `core.market.Market` (`spot` validated S ≥ 0; `sigma` optional).
- **Econometrics (P6).** `ols(y, X, *, add_constant=False, cov="classical", lags, kernel, overlap, groups,
  small_sample, use_t, missing="raise", names, measure="P") -> OLSResult`; `rolling_ols(y, x, *, window, min_obs=None,
  fit_intercept=True, measure="P") -> RollingOLS`; `vif(X, *, names)`, `condition_number(X)`, `partial_r2(result)`;
  `engle_granger(y, x, *, trend="c", lags=None, autolag="AIC", maxlag=None, measure=None)`; `sample_cov(X, *,
  ddof=1, missing="raise", return_info=False)`, `cov_to_corr(S)`, `ewma_cov(X, *, lam, init, measure)`,
  `psd_repair(S, *, floor=None, policy="clip_warn", unit_diagonal=False, tol=None, measure="P")`.
- **statarb (P1 / P6).** `ols_hedge_ratio(y, x, cointegration_test=True, adf_lags=1) -> OLSResult`,
  `rolling_ols(y, x, window=60)`, `half_life(spread)` (legacy: +inf when the Δ-slope b ≥ 0), `_engle_granger(resid,
  lags=1)`, `hedge_ratio_report`, `KalmanHedgeRatio(q_scale=1e-5, R=None, *, n_init=None, ...).fit(y, x) -> dict`
  (keys incl. `"beta"` filtered β_{t|t}, `"beta_pred"`, `"first_valid"`, NaN before `n_init`), `quantile_hedge_ratio(y,
  x, tau=0.5, *, method="highs-ipm")`; pins in
  `tests/statarb/test_eg_delegation.py` (rtol 1e-14), `test_kalman_point_in_time.py` (docstring text),
  `tests/infra/test_p6_imports.py` (statarb edge).
- **Greeks (P6).** `option_surface(S_grid, K, T, r, sigma, q=0.0, right="call", *, y_axis="tau", y_grid, quantity,
  multiplier, fields, kind="display", conventions, tau_min_minutes, sessions_per_year) -> Mapping[str,
  GreekSurface]`; `book_surface(book, snapshot, *, spot_grid, y_axis, y_grid, fields, kind, conventions, policy,
  tau_min_minutes, allow_large_vol_shocks, seed, sessions_per_year)`; `structure_surface(...)`;
  `shadow_greeks(greeks, *, spot, beta, greeks_measure="Q", vol_basis="bs_iv") -> ShadowGreeks`;
  `trailing_spot_vol_beta(spot, iv, *, dates, window=60, min_obs, fit_intercept, hac, lookahead, iv_tag) ->
  SpotVolBeta`. `vol.surface.skew_spot_vol_beta(surface, tau, *, rule, K) -> SkewBeta` (P7).
- **Track V / rough (P6).** `garch.fit(returns, spec, *, init, cov_type, lookahead) -> FitResult` (`sigma2_next`,
  `half_life`, …), `garch.forecast(fit, horizon, *, method, n_sims, seed)`, `garch.simulate(spec, params, n, *,
  n_paths=1, burn=500, sigma2_0=None, seed, measure="P") -> SimulatedGarch(returns, sigma2, spec, params, measure,
  units, diagnostics{seed, seed_drawn, burn, sigma2_0, start, n_paths, model_id, …})`, `garch.news_impact`,
  `ewma.EWMAModel`, `bridge.forecast_value(S, K, T, r, forecast, q, right, *, sessions, asof, expiry, holidays,
  weekmask, max_stale_sessions, greeks, order)`, `vrp.vrp_rows`; `roughvol.rfsv.simulate_rfsv(n_days, *, H, nu,
  alpha, m, X0, steps_per_day=1, n_paths=1, S0, mu, rho, seed, measure="P") -> RFSVPaths(times, log_sigma, sigma,
  prices, steps_per_day, n_days, H, nu, alpha, m, measure, units, diagnostics)`.
- **Exposure (P3 / P5).** `revalue_scenarios(book, snapshot, *, spot_shocks, vol_shocks, policy, taylor_level="B",
  horizon=0.0, group_by=None, shock_source="deterministic", allow_large_vol_shocks=False, chunk_elements, seed,
  tau_source="auto") -> ScenarioResult(spot_shocks, vol_shocks, horizon, pnl, taylor, error, taylor_level, …,
  base_value, n_invalid, n_engine_error, shock_source, measures, units, diagnostics, vol_move)`;
  `exposure.pricing.PricerSpec` (callable with declared `vol_basis` / `vega_kind`).
- **Attribution (P3 / P7).** `taylor.taylor_terms`, `variance.gamma_theta`, the import order `(_schema, taylor,
  variance, infographic, states, revaluation, result, events, report, recalibration)`.
- **Viz (P5–P7).** `viz.distributions.{law_density_data, law_price_diff_data, law_smile_data,
  law_greek_profile_data}` (the P6 D1–D4 builders, composed by the Track D dashboard);
  `viz.structures.binomial_convergence_data(*, params, steps) -> ConvergenceData` (CRR / LR vs BS);
  `viz.calibration.cal_box_curve_data` (the box-deviation-by-tenor template, already P7); `_EXPORTS` lazy map.
- **Oracles available to `_p8_oracle`.** `tests/_helpers`, `_p5_oracle` (`bachelier(F, K, T, r, sigma_n, right)`,
  GV-ME-26–28), `_p6_oracle.{econ, greeks_ladder (HELVIA, helvia_grid), distributions, garch, evaluation, roughvol}`,
  `_p7_oracle.{heston, mc, surface, calib}`, `tests/oracles/heston_lewis`.

---

## 1. Lead wave 0 (gate G0)

### 1.1 Branch, environment, CI, re-verification
- Stay on `spec-integration/auto`; start only after the Phase 7 close-out commit. **Re-verify §0.6** read-only on that
  commit with a scripted AST / `inspect` probe (`<scratch>/p8_w0/w0_api_probe.py`): every signature, field list,
  constant, import order and pin listed; patch this file in place where the close-out changed anything (Phase 7's fix
  round touched `models/heston.py`, `vol/surface.py`, `rates/box_spreads.py`, `calibration/least_squares.py`,
  `structures/marks.py`); record the result in runbook §6.
- **Re-derive the ERRATA id map** (header note) and apply it.
- **Re-derive the P8 closure list**: `grep -n "P8" docs/TRACEABILITY.md` on the close-out commit; every hit is assigned
  to a TR-P8 row of §12.3 or to the Deferred list with a reason (runbook §7). The list also enumerates, one line each,
  every MASTER (SPEC_DERIVATIVES_LAB §8) and GREEKS (§8) Phase 4 deliverable, with its owner (TR-P8 row, earlier TR
  row, data-gated, or §14 Deferred). The Phase 7 "owner-gated, default P8" items (§14 last block) are carried as
  **"owner-gated, pending"** — never "deferred" — until the owner answers q22 / q24.
- **G0 blocking owner question (q22 / q24).** The lead's G0 report puts q22 and q24 to the owner as kickoff questions,
  quoting the Phase 7 contract §14 wording "Owner-gated, default P8". The recorded P7 default would pull those items
  into P8; this contract proposes to supersede it (not built; post-plan backlog). Builders B1–B9 proceed (no builder
  file depends on the answer). An item the owner pulls in gets a contract addendum and a builder (wave 3b) before G10;
  items the owner declines are recorded in IMPLEMENTATION_PLAN with the decision date (deviation (15)).
- No new extras, CI leg or marker. Record the `.venv` and numpy-1.26 baselines (passed / skipped) at G0.
- Verify on both venvs: `scipy.special.erfcx`, `scipy.optimize.{minimize (SLSQP, jac on constraints), brentq,
  linear_sum_assignment}`, `scipy.integrate.quad`, `scipy.stats.{kstest, skew, binom, nbinom, geom, hypergeom,
  betabinom}`, `np.quantile(method="inverted_cdf")`, `Generator.spawn`.

### 1.2 New packages, stubs, pin edits and test packages (lead)
- `src/dlab/meanvar/__init__.py`, `src/dlab/bachelier/__init__.py`: docstring and `__all__ = []` only (imports at
  G10). New packages have no on-disk pin.
- **Stubs where an on-disk pin sees the file** (the G0 stub pattern; docstring "Phase 8 <builder> stub",
  `__all__ = ()`, no imports beyond `__future__`), with the matching pin edits in the same commit:
  - `models/bachelier.py` (B1 owns it from then on): append `"bachelier"` to the P5 models order pin
    (`infra/test_p5_imports.py` `MODELS_P5` / `SUBMODULE_NAMES`) and to `MODELS_ALL` in `infra/test_p7_imports.py`;
    `models/__init__.py` imports it last and `models.__all__` appends `"bachelier"` (module names only).
  - `distributions/catalog.py`, `relationships.py`, `sampling.py` (B8): append to `SUBMODULES["distributions"]` and
    `SUBMODULE_NAMES["distributions"]` in `infra/test_p6_imports.py`; `distributions/__init__.py` imports them after
    `smile` (no names exported until G10).
  - The lead **scans every package receiving a new module** (models, distributions, greeks, statarb, attribution,
    exposure, vol, viz, econometrics) for any other on-disk pin on the close-out commit and stubs likewise; at
    drafting only the two items above are known (greeks, statarb, attribution, exposure, viz pin `__init__` contents,
    not the disk). **But some infra tests import every on-disk module** (`pkgutil.iter_modules` over `viz` in
    `test_p5/p6/p7_imports.py`, over `attribution` / `exposure` in `test_p3_imports.py`): a half-built, non-importable
    builder file turns every builder's `tests/infra` red (working rule in §13.4).
  - The lead also re-scans `tests/infra/test_p3…p7_*.py` at G0 for **tail / exact-order pins** that the G10 exports
    will break, and lists them in runbook §7 with the planned G10 edit. Known at drafting (7d54a27):
    `test_p7_imports.py::test_attribution_appends_the_recalibration_names_and_imports_it_last` (asserts
    `A.__all__[-4:] == ATTRIBUTION_P7` and `found[-1] == "recalibration"`) and
    `test_p7_imports.py::test_dlab_exports_calibration_and_rates_after_roughvol` (asserts `order[i + 3] == "Option"`),
    plus the P3 `INIT_ORDER` and P6 exact export pins already listed in §13.1.
- Test packages with `__init__.py` before any builder writes a test: `tests/bachelier/`, `tests/meanvar/`,
  `tests/identification/` (Track A tests; `tests/attribution` is legacy), `tests/regimes/`, `tests/dgraph/`,
  `tests/risk/` (existing: `tests/heston`, `tests/statarb`, `tests/vol`, `tests/greeks`, `tests/viz`,
  `tests/exposure`, `tests/econometrics`, `tests/distributions`, `tests/infra`).

### 1.3 Hygiene scans (lead)
Tokenize-based (reuse `tests/infra/test_repo_hygiene._code_only`):
- `tests/bachelier/test_bachelier_hygiene.py` (`models/bachelier.py`, `bachelier/*.py`), `tests/meanvar/
  test_meanvar_hygiene.py`, `tests/statarb/test_statarb_p8_hygiene.py` (`factors.py`, `cointegration.py`,
  `hedge_ratios.py`), `tests/regimes/test_regimes_hygiene.py` (`greeks/regimes.py` and the two new
  `greeks/surfaces.py` functions' source via AST), `tests/identification/test_identification_hygiene.py`,
  `tests/dgraph/test_dgraph_hygiene.py`, `tests/risk/test_risk_hygiene.py`: the §0.5 literal rules (named-constant
  exemptions listed by line pattern in each file); no `nansum`, `nanmean`, `np.trapz`, `np.trapezoid`, `np.math`;
  no module-level matplotlib / pandas; never statsmodels / arch / mpmath / hypothesis / plotly / networkx; cvxpy only
  inside `meanvar/solvers.py` through `require_extra`.
- Import-graph rules (module level unless stated): `models/bachelier.py` imports no `dlab.models.heston`,
  `merton`, `monte_carlo`, `dlab.vol` (any level; `implied_normal_vol` lives in vol and imports the bachelier kernel
  inside functions); `bachelier/*` may import `dlab.models.bachelier`, `dlab.vol.implied`, `dlab.models.paths` (inside
  functions), never `dlab.viz`, `dlab.structures`, `dlab.exposure`; `meanvar/*` imports `dlab.econometrics.covariance`
  and nothing from `statarb`, `volforecast`, `exposure`, `structures`, `viz` (any level); `statarb/*` never imports
  volforecast / distributions / roughvol (any level; P6 pin); `distributions/{catalog,relationships,sampling}.py`
  never import volforecast / econometrics / roughvol (any level); `greeks/regimes.py` imports no exposure /
  structures / econometrics at module level; `attribution/{panel,identification,synthetic}.py` import no
  `dlab.structures` (any level) and `econometrics`, `models.heston`, `vol.implied` only inside functions;
  `exposure/p_scenarios.py` imports no volforecast / roughvol / models.heston (any level: duck typing); no library
  module imports `dlab.viz` or `dlab.tests`.
- **Vacuity.** Each hygiene file's "files exist and the scan is not vacuous" check skips with "G10: <module> not
  landed yet" until G10.

### 1.4 `src/dlab/tests/_p8_oracle/` (lead; one module per domain) and its self-tests
Independent goldens. Imports only numpy, scipy, stdlib and `dlab.tests.{_helpers, _p5_oracle, _p6_oracle, _p7_oracle,
oracles.*}`; an AST scan per module enforces it. Ported from the readers' scripts (Appendix B). Goldens are **stored
by recomputation**: tests compare against values the oracle computes inside the test (this contract's printed
digits are documentation); a stored constant compared across venvs uses at least rtol 1e-11.

| module | sub-gate | unblocks | self-test | port from |
|---|---|---|---|---|
| `_p8_oracle/bachelier.py` | **G0-bachelier** | B1, B2 | `infra/test_p8_oracle_bachelier.py` | `bachelier/goldens.py`, `inv_and_table.py` |
| `_p8_oracle/meanvar.py` | **G0-meanvar** | B3 | `infra/test_p8_oracle_meanvar.py` | `meanvar/mk_oracle.py`, `mk_tie_probe.py`, `mk_kkt_probe.py` |
| `_p8_oracle/heston93.py` | **G0-heston93** | B4 | `infra/test_p8_oracle_heston93.py` | `heston93_var/h93_goldens.py`, `h93_mass.py` |
| `_p8_oracle/statarb.py` | **G0-statarb** | B5 | `infra/test_p8_oracle_statarb.py` | `statarb/p1_ols_migration.py` (frozen legacy part only), `p2_factors_mp.py`, `p3_mp_variants.py`, `p4_ou_sscore.py` |
| `_p8_oracle/ident.py` | **G0-ident** | B6 | `infra/test_p8_oracle_ident.py` | `greeks_labs/track_a.py` |
| `_p8_oracle/greeks.py` | **G0-greeks** | B7 | `infra/test_p8_oracle_greeks.py` | `greeks_labs/g_bsm.py`, `g_regimes2.py` |
| `_p8_oracle/dgraph.py` | **G0-dgraph** | B8 | `infra/test_p8_oracle_dgraph.py` | `greeks_labs/graph.py`, `d5_crr.py`, `vfig.py` |
| `_p8_oracle/risk.py` | **G0-risk** | B9 | `infra/test_p8_oracle_risk.py` | `heston93_var/var_goldens.py` |

Contents:
- **bachelier**: numpy Bachelier (naive and erfcx forms) and a quad reference; FD Greeks in both spaces; a scalar
  Brent normal IV; ATM / first-passage / absorbed-density / truncated-mean closed forms and quad checks; h(m) and its
  Brent inversion with the 4-term series; the calls-of-more root; take-profit closed / printed / quad forms; carry and
  advantage closed forms; the 1900 tables; the vol bridge.
- **meanvar**: the exact parametric active-set enumeration (N ≤ 12), the Cholesky A/B/C/D frontier, two-asset and
  three-asset geometry (H, b, X̄, critical line, path supports), the U4 / Fig-2 / Fig-3 / tie universes, KKT residual
  calculator, the S1 panel.
- **heston93**: the paper-form (Albrecher) CF from Eq. 17 (own, never `_log_cf_x`), Lewis-quad prices, Cauchy-FFT
  cumulants and the integrated-variance closed forms, the composite-GL density checked against quad, the matched-BS
  anchors, the Fig 2 / 4 difference grids. May import `_p7_oracle.heston`.
- **statarb**: numpy `eigh` corr-PCA, MP edges / density, the planted factor generators, the OU exact map and AR(1)
  by `scipy.stats.linregress`, the band state machine loop, the **frozen legacy `ols_hedge_ratio` / `rolling_ols`
  arithmetic** (copied from 7d54a27; the oracle for SA-G10 / SA-G11 and the re-pointed P6 wiring tests), the frozen
  legacy `half_life` (+inf rule), the drifting-β pair generator (β_t from 0.8 to 1.3, own numpy) with its true β
  path, and a loop-form scalar Kalman filter (own; the tracking-error reference for SA-G19). May import
  `_p6_oracle.econ`.
- **ident**: loop-form BS-world, linear spot-vol world and planted-exposure generators, lstsq / HAC references,
  Bonferroni / Holm / BH, analytic power.
- **greeks**: own generalized BSM through 3rd order, Helvia grid magnitudes, flip ratio, regime argmax, shadow cells.
  May import `_p6_oracle.greeks_ladder`.
- **dgraph**: 21 nodes / 44 edges in closed form, exact limit distances, discrete identities, KS edge checks, own
  CRR / LR, GARCH / EWMA / GJR closed forms (V2–V4).
- **risk**: conditional-normal quantile mapping, ES by quad, a toy-book full revaluation loop (own BS) at Taylor
  levels A (Δ + Θ·dt) and B (Δ + ½Γ + Θ·dt) and the delta-only form (documentation only), the 10-session GARCH
  reference moments, VaR / ES estimator loops, Heston P E[v_h].

Self-tests (non-slow ≤ 5 s each; slow parts marked):

| check | tolerance |
|---|---|
| erfcx Bachelier vs quad at d ∈ [−37, −8] | rel 2.5e-12 |
| scalar Brent normal IV round trip on 200 lattice cells | rel price 1e-11 |
| h(m) Brent inversion vs quad of E[(X − m)+] (30d table) | 1e-12·σ_T |
| active-set GMV vs Cholesky closed form on U4 (interior) | rtol 1e-12 |
| active-set corners vs the U4 table (E, V, x) | atol 1e-12 |
| own Heston CF vs `_p7_oracle.heston.cf_closed` at five complex z, τ .5 | rtol 1e-12 |
| Lewis prices vs `oracles.heston_lewis` at G-H93-PRICES strikes | rtol 1e-10 |
| contour-FFT κ2 vs the integrated-variance closed form (ρ 0, ±.5) | rtol 1e-11 |
| GL density vs quad at x ∈ {−.2, 0, .2} | atol 1e-10 |
| MP density mass and mean by quad | 1e-9 |
| frozen legacy OLS vs the 7d54a27 `ols_hedge_ratio` on the walks fixture (proves the copy) | rtol 1e-15 |
| BH / Holm / Bonferroni on the 20 p-value example | exact counts |
| own BSM vs `_p6_oracle.greeks_ladder` at the G8 shadow and G5 clamp cells | rtol 1e-12 |
| exact limit distances strictly decreasing for the 10 limit edges | exact |
| conditional-normal VaR / ES vs a 2e5-draw sample within the binomial band | z ≤ z_B(4, .01) |
| AST: no dlab import beyond the allowed list | exact |

**Additions during the waves** go through `<scratch>/p8_oracle_proposals/<builder>_<domain>.py` (numpy / scipy
only); the lead merges into the domain module with a self-test row within the same wave and records it in runbook §8.
Builders never edit `_p8_oracle/`; builder-specific references go in `tests/<area>/_oracle_<builder>.py` (also
dlab-free, scanned).

### 1.5 ERRATA §0.4 entries; `docs/runbooks/phase8_data_gated.md` [N]
Sections: (1) Bachelier: 1894–1898 Rente observed columns, the 16.13 misread (U8), translator errata pp. 44–45 (PDF
not in repo), proxy calibration data (U6), desk adapters (U5); (2) Markowitz real-data universes (U1 / U2 / U4 / U6);
(3) Heston-93 clean-paper verification (Fig 4 "12.82", Knoch 1992 provenance); (4) statarb real cross-section
(survivorship-free point-in-time universe), the AL (2010) PDF; (5) the ERRATA id map; (6) the G0 §0.6 re-verification
record; (7) the TRACEABILITY P8 closure list; (8) `_p8_oracle` proposal merges; (9) Track A real-data identification
(A7 / A8, GV.C12), V5 VRP by maturity, real-data VaR backtests (Kupiec / Christoffersen); (10) PDFs needed (BS-73,
Bachelier, Heston-93, GJR-14, AL-2010). Each data section names the skipped test that becomes live (skip reasons
start with "data-gated").

---

## 2. Bachelier core: `models/bachelier.py`, `vol.implied.implied_normal_vol`, the `api` route (B1; gates G1a, G1)
Sources: SPEC_bachelier_1900 §3.0–§3.5, §5, §6.1, §6.2, §9.1–§9.4; catalog BA.C01–BA.C05, BA.C12, BA.C17; plan §4
P8 bullet 1, §7; ERRATA BA-10, BA-12, BA-13, BA-18, BA-23, BA-27, BA-28.

### 2.1 API
```python
# models/bachelier.py  (replaces the G0 stub)
def price_forward(F, K, T, sigma_n, right="call", greeks=False, *, higher_order=False) -> PricingResult
#   undiscounted forward space (BA1); R1 over all broadcast inputs; F, K any finite real; T >= 0, sigma_n >= 0
#   (negative raises naming the argument); NaN propagates per cell; +/-inf raises (D-inf); bools refused;
#   price C = (F-K)Phi(d) + sigma_T phi(d), P = (K-F)Phi(-d) + sigma_T phi(d), OTM side by the erfcx form (BA4), ITM by
#   parity; degenerate branch BA5; measure "Q-model:bachelier", model_id "bachelier:forward"; diagnostics:
#   greek_space "forward", discounted False, codes (per cell: "ok", "price_underflow", "degenerate"), warnings
#   greeks (BA6): delta Phi(d) / Phi(d)-1; gamma phi(d)/sigma_T; vega sqrt(T)phi(d) (vega_kind "normal_sigma");
#   theta -sigma_n phi(d)/(2 sqrt T) (call = put); rho 0.0; epsilon 0.0; extras dual_delta -Phi(d) call,
#   1-Phi(d) put; higher_order: vanna -phi(d) d/sigma_n, volga sqrt(T) phi(d) d^2/sigma_n (others None)
def price(S, K, T, r, sigma_n, q=0.0, right="call", greeks=False, *, higher_order=False,
          allow_nonpositive_strike=False) -> PricingResult
#   discounted spot space (BA1): F = S e^{(r-q)T}, DF = e^{-rT}, V = DF c(F); R1; K <= 0 raises naming K unless
#   allow_nonpositive_strike (BA2); measure "Q-model:bachelier", model_id "bachelier"; diagnostics greek_space
#   "spot", discounted True, forward (F, R1 shape)
#   greeks: delta e^{-qT}Phi(d) (put e^{-qT}(Phi(d)-1)); gamma e^{(r-2q)T}phi(d)/sigma_T; vega DF sqrt(T) phi(d);
#   theta_call = rC - DF(r-q)F Phi(d) - DF sigma_n phi(d)/(2 sqrt T); theta_put = rP + DF(r-q)F Phi(-d) - DF sigma_n
#   phi(d)/(2 sqrt T); rho_call = -TC + DF T F Phi(d); rho_put = -TP - DF T F Phi(-d); epsilon_call = -DF T F Phi(d),
#   epsilon_put = DF T F Phi(-d); extras dual_delta (dV/dK), rho_b = -T V; higher_order vanna e^{-qT}phi(d)(-d/sigma_n),
#   volga DF sqrt(T) phi(d) d^2/sigma_n
@dataclass(frozen=True, kw_only=True, eq=False)
class NormalScenarioGrid:            # level (n_l, n_v), sigma_n (n_l, n_v), level_shifts, vol_shifts, n_negative,
    ...                              # units {"level": "price", "sigma_n": "price/sqrt(year)"}, diagnostics
def normal_scenario_grid(level, sigma_n, *, level_shifts, vol_shifts, on_negative="raise") -> NormalScenarioGrid
#   level, sigma_n scalars; shifts 1-D absolute (price units); meshgrid indexing "ij"; BA8 (never floored)

# vol/implied.py  (append only; implied_vol and REASON_CODES untouched)
NORMAL_REASON_CODES = ("ok", "low_vega", "at_lower_bound", "below_lower_bound", "expired", "nan_input",
                       "no_convergence")
def implied_normal_vol(price, F, K, T, right="call", *, discount_factor=1.0, return_info=False, tol=1e-12,
                       max_iter=100)
#   R1 over (price, F, K, T, discount_factor) and the info arrays ((1,) stays (1,)); D-inf; bools refused;
#   price < DF*intrinsic - 1e-14*scale -> NaN "below_lower_bound"; price == DF*intrinsic -> 0.0 "at_lower_bound";
#   T == 0 -> NaN "expired"; ATM closed form (BA7); info keys code, iterations, method, vega, price_residual (as
#   implied_vol); no measure; imports dlab.models.bachelier inside the function
```
`api.py` [X, B1, targeted]: `"bachelier"` appended to `_MODELS`, `_EUROPEAN_ONLY` and `_BROADCASTING`;
`_REQUIRED_PARAMS["bachelier"] = ("sigma_n",)`; dispatch to `bachelier.price(S, K, T, r, sigma_n, q, right, greeks)`;
Market with `sigma` set raises naming `market.sigma`; the R1 scalar / shape rule uses `params["sigma_n"]` for this
model (array `sigma_n` broadcasts and is checked like the other array inputs). No other api change. **The P2 pricing
tests are not edited:** `tests/pricing/test_p2_engines_a2.py::_API_MODELS` and `test_input_policy_api.py::_SIGMA_MODELS`
are local lists (every `_API_MODELS` case builds `Market(sigma=0.2)`, so adding bachelier there would fail by BA9), and no test pins
`api._MODELS` (git grep at 7d54a27). The Bachelier api checks live in `tests/bachelier/test_api_route.py`.

### 2.2 Acceptance (tests/bachelier/: test_price_forward.py, test_price_spot.py, test_greeks_forward.py, test_greeks_spot.py, test_tail.py, test_degenerate.py, test_implied_normal.py, test_normal_grid.py, test_api_route.py, test_exposure_route.py, test_bachelier_input_policy.py, test_bachelier_mc.py, test_bachelier_bounds.py, test_density_identities.py)
| id | check | golden / rule | tolerance |
|---|---|---|---|
| BA-G1 | ATM forward C(F = K, σ_N 1, T 1) | 0.3989422804014327 | rtol 1e-14 |
| BA-G2 | GV-ME-26 call F 100, K 1, σ_N 100, T 1; ATM put F = K = 100 | 107.4914161991277; 39.89422804014327 (= `_p5_oracle.bachelier`) | rtol 1e-12 |
| BA-G3 | negative domain F −0.5, K −1.0, T 1, σ_N 0.8 | C 0.6295360103159497, P 0.1295360103159498 | rtol 1e-13 |
| BA-G4 | parity C − P = F − K (forward) and DF(F − K) (spot) on a lattice | identity | 1e-12·max(1, \|F\|, \|K\|) |
| BA-G5 | translation C(F + s, K + s) = C(F, K); homogeneity C(λF, λK, λσ_N) = λC (BA-23) | identity | rel 1e-12 |
| BA-G6 | monotone in σ_N; convex in K on a ladder | sign checks | exact signs |
| BA-G7 | tail: erfcx form vs oracle quad, d ∈ [−37, −8]; `price_underflow` exactly where φ(d) < 1e-300 (cells on both sides of the threshold, d ≈ −37.1, and at d −38.5 → 0.0); code "ok" just above it | oracle | rel 1e-12; underflow cells \|price\| < 1e-300·σ_T |
| BA-G8 | forward Greeks F .3, K .1, T 2, σ_N .5 | C 0.3933039556972636, Δ 0.6113512946052392, Γ 0.5420673935524315, vega 0.5420673935524316, θ −0.06775842419405394, dual Δ −0.6113512946 | rtol 1e-13 closed form; FD rtol 1e-7 (first) / 1e-5 (second), h ≈ 1e-4·scale |
| BA-G9 | Δc − Δp = 1; ∂²C/∂K² = Γ (forward, FD); put θ = call θ (forward) | identities | 1e-12 / FD 1e-5 |
| BA-G10 | spot Greeks S 100, K 95, T .5, r .05, q .02, σ_N 20 | F 101.51130646157189, C 9.25101455934427, P 2.900472827119076, Δ 0.670652047597, Γ 0.025499664186, vega 0.247460352166, θ −6.498612458137, ρ 28.907095100187, ε −33.532602379859, rho_b −4.625507279672, vanna −0.008178208614, volga 0.002622901056, θ_put −3.84599004350, ρ_put −17.42012572116 | prices rtol 1e-13; Greeks vs oracle closed form rtol 1e-11; vs FD rtol 1e-6 / 1e-5 |
| BA-G11 | degenerate branch (BA5, BA-28) | intrinsic; Δ ±0.5 at F = K; Γ NaN + warning at F = K (σ_N 0 and T 0); off-ATM Γ = θ = 0 | exact flags; values 1e-15 |
| BA-G12 | normal IV round trip on F ∈ {−1, 0, 0.02, 100} × d ∈ {0, ±.1, ±1, ±3, ±6, ±12} × T ∈ {1/365, .25, 1, 10} × σ_N ∈ {.001, .5, 20} × call / put | price → σ_N → price | price rtol 1e-10 (atol 1e-14·scale); σ rtol 1e-8 on the OTM side for \|d\| ≤ 6 and on the ITM side for \|d\| ≤ 3; ITM 3 < \|d\| ≤ 6: σ rtol 1e-6 (the time value has lost its low bits against the intrinsic: exact Brent on the same cells gives 6.8e-8 at d 6, critic probe); beyond \|d\| 6, code `low_vega` allowed |
| BA-G13 | ATM IV: C 0.3989422804014327, T 1 → 1; discounted r .05, T 2, σ_N .3, F = K = 1: C 0.15314995381804053 → 0.3 | closed form | rtol 1e-14 |
| BA-G14 | IV reason codes; R1 shapes incl. (1,) and info arrays | below intrinsic → NaN "below_lower_bound"; T 0 → "expired" | exact |
| BA-G15 | normal scenario grid: shapes, no floor (negative cell raises / NaN + count), revaluation = elementwise calls | structure | prices 1e-14 |
| BA-G16 | api: `dlab.price(Option(K>0), Market(sigma=None), model="bachelier", sigma_n=…)` = `bachelier.price` (wiring) and = oracle; missing sigma_n raises naming it; Market.sigma set raises; American raises | wiring | 1e-14 |
| BA-G17 | exposure (`test_exposure_route.py`): a Bachelier `PricerSpec` row in a book; Greeks display with the normal_sigma unit text; aggregating its vega with a BS row raises (L11) | rule | exact |
| BA-G18 | MC (BA.C12): `paths.simulate_paths(model="abm", mu=0, r=q, measure="Q")` terminal mean 0, var σ_N²T; price within band; bridge touch rule (endpoint ≥ c touched, BA-13) | `assert_mc_within` | Bonferroni z_B over cells |
| BA-G19 | bounds (BA.C17): a Bachelier ladder passes `check_chain(model_family="normal")`; B7 / B17 flagged in lognormal mode (F 100, K 1, σ_N 100) | policy | P5 `TolerancePolicy` |
| BA-G20 | B-L (BA.C05, BA-27): `measures.q_density_from_calls` on a forward-space call strip (r = 0) recovers φ(d)/σ_T; mass 1; forward PDE ∂p/∂T = (σ_N²/2)∂²p/∂x²; spot-space ratio e^{2(r−q)T} = 1.030455 | identities | B-L rtol 1e-6 for \|d\| ≤ 3 (ΔK = 1e-3σ_T), elsewhere atol 1e-8/σ_T (second-difference roundoff ≈ eps·4σ_T/ΔK²); PDE FD 1e-6; mass 1e-10 |
| BA-G21 | input policy: R1, D-inf, bools, K ≤ 0 without the flag raises, negative T / σ_N raise naming them | rules | exact |

---

## 3. Bachelier 1900 lab: `dlab.bachelier` (B2; gate G2; needs G1a)
Sources: SPEC_bachelier_1900 §3.6–§3.13, §4, §6.3–§6.7, §9.3–§9.6; catalog BA.C06–BA.C16, BA.C18, BA.C19; ERRATA
BA-01 … BA-11, BA-13 … BA-17, BA-19 … BA-22, BA-24 … BA-26.

### 3.1 API (package `bachelier/`: `primes.py`, `first_passage.py`, `strategies.py`, `estimation.py`, `carry.py`, `bridge.py`, `replication.py`; `viz/bachelier.py`; `notebooks/bachelier1900.py`)
```python
# bachelier/primes.py
@dataclass(frozen=True, kw_only=True, eq=False)
class AtmResult:      # a = sigma_T/sqrt(2 pi), straddle 2a, p_exceed_a = 1-Phi(1/sqrt(2pi)), p_abs_exceed_2a,
    ...               # median_spread alpha = z_.75 sigma_T, sigma_T, measure, units
def atm_quantities(sigma_n, T) -> AtmResult
def prime_value(m, sigma_n, T)                     # R1: h(m) = sigma_T phi(m/sigma_T) - m(1 - Phi(m/sigma_T))
@dataclass(frozen=True, kw_only=True)
class PrimeQuote:     # h, m, spread = m + h, p_exercise = Phi(-m/sigma_T), p_profit = Phi(-(m+h)/sigma_T), sigma_T,
    ...               # measure; payoff(x) = (x - m)+ - h (method, R1 over x)
def prime(h, sigma_n, T) -> PrimeQuote             # Brent on a bracket expanded from [-h, h] by doubling (BA-11);
                                                   # h == a short-circuits to m = 0.0 exactly; h <= 0 raises naming h
def prime_series(m, sigma_T, *, terms=4)           # corrected series (BA-01): a - m/2 + m^2/(4 pi a) - m^4/(96 pi^2 a^3);
                                                   # near-m = 0 cross-check only (docstring)
@dataclass(frozen=True, kw_only=True, eq=False)
class CallOfMoreResult:   # n, u_star, r = u sigma_T, r_over_a = u sqrt(2 pi), p_success = 1 - Phi(u),
    ...                   # positive_expectation = n r/(n-1), measure; payoff(x) = forward + (n-1) calls at r
def call_of_more(n, sigma_n, T) -> CallOfMoreResult   # Brent on u in (0, u_hi], u_hi expanded (BA-02, BA-20);
                                                      # n integer >= 2 (bool refused)

# bachelier/first_passage.py  (barrier distance c in price units; c < 0 by reflection; c = 0 -> touch 1)
def touch_prob(c, sigma_n, T)                  # 2(1 - Phi(|c|/sigma_T))
def fp_density(tau, c, sigma_n)                # |c|/(sigma_n sqrt(2 pi) tau^{3/2}) exp(-c^2/(2 sigma_n^2 tau)); 0 at tau <= 0
def fp_cdf(tau, c, sigma_n)
def fp_mode(c, sigma_n)                        # c^2/(3 sigma_n^2)
def fp_median(c, sigma_n)                      # c^2/(z_.75^2 sigma_n^2)
def fp_mean(c, sigma_n)                        # inf for c != 0 (documented), 0 at c = 0
def truncated_mean(c, sigma_n, T)              # E[tau 1{tau <= T}] = (|c|/sigma_n) 2 sqrt(T) phi(u) - (c/sigma_n)^2 2(1-Phi(u))
def relative_median(c, sigma_n, T)             # T_rel: fp_cdf(T_rel) = touch_prob(T)/2 by Brent (BA-04); result object-free float/R1
def absorbed_density(x, c, sigma_n, T)         # (1/sigma_T)[phi(x/sigma_T) - phi((2c - x)/sigma_T)] for x beyond-barrier side 0
def no_touch_mass(c, sigma_n, T)               # 1 - touch_prob
@dataclass(frozen=True, kw_only=True, eq=False)
class FirstPassageResult: ...                  # all of the above at one (c, sigma_n, T), measure, units
def first_passage(c, sigma_n, T) -> FirstPassageResult

# bachelier/strategies.py
@dataclass(frozen=True, kw_only=True, eq=False)
class TakeProfitResult:   # e_plus (closed form, BA-03/BA-21), e_plus_printed (paper erf form, tag "as printed"),
    ...                   # resale = c * touch_prob, p_joint_no_touch_profit = 2Phi(u) - Phi(2u) - 1/2 (labelled joint,
                          # BA-15), p_conditional = joint/(2Phi(u) - 1), conditional_loss, measure, tags
def take_profit(c, sigma_n, T) -> TakeProfitResult    # c > 0 (raises otherwise); u = c/sigma_T

# bachelier/estimation.py  (P measure; point-in-time: data <= origin)
def sigma_n_hat(X, *, dt) -> float                    # std(dX, ddof=1)/sqrt(dt); dt mandatory (BA-16)
def k_hat(X, *, dt) -> float                          # mean|dX - mean dX| / (2 sqrt(dt)) (BA-14: demeaned)
def normality_ratio(X, *, dt) -> float                # k_hat sqrt(2 pi)/sigma_n_hat (~ 1 under normality)
def sigma_n_from_k(k)                                 # R1: k sqrt(2 pi)
def k_from_sigma_n(sigma_n)                           # R1
def per_sqrt_day_to_per_sqrt_year(x, *, days_per_year=DAYS_PER_YEAR)   # explicit unit converter, R1
TRADING_DAYS_1900 = 307                               # named paper constant (hygiene exemption line)
TRADING_TO_CALENDAR_1900 = DAYS_PER_YEAR / TRADING_DAYS_1900   # DAYS_PER_YEAR from core.daycount (no 365 literal)

# bachelier/carry.py  (paper units; P when drift is non-zero)
def carry_per_day(coupon_accrual, contango, n) -> float           # b = (coupon accrual - contango)/n (BA-07, BA-17)
def true_price(quoted, j, b)                                       # quoted + j b (j, not m)
def directional_probability(drift, sigma_T)                       # Phi(drift/sigma_T), R1
def buyer_advantage(mu, sigma_T, *, form="exact")                 # "exact" E+/(2E+ - mu); "as_printed" (a+mu)/(2a+mu),
                                                                  # tagged first-order approximation (BA-09); R1

# bachelier/bridge.py
def normal_from_lognormal(sigma_ln, F, T, *, method="exact_atm")  # exact ATM: F sqrt(2 pi/T)(2Phi(sigma sqrt(T)/2)-1);
                                                                  # "first_order": F sigma_ln (BA-10: F, never S); R1
def lognormal_from_normal(sigma_n, F, T, *, method="exact_atm")   # inverse (closed form / brentq); R1

# bachelier/replication.py
def reproduce_1900() -> dict     # BA11: keys "constants", "a_table", "a1_b1", "median_spreads", "directional",
                                 # "primes" (h in {50,25,10} x t in {10,20,30,45}), "advantage", "as_printed", "tags",
                                 # "measures"; plain floats / ndarrays; every value tagged "calculated"
def hedging_illustration(*, sigma_n, T, K, F0, mu, financing_rate, n_rebalances, n_paths, transaction_cost=0.0,
                         seed=DEFAULT_SEED) -> dict
#   project extension (tagged [X], P-labelled): delta-hedged short normal call P&L vs rebalancing frequency on
#   paths.simulate_paths(model="abm", measure="P", mu=mu); explicit drift and financing; transaction_cost (price units
#   per unit of underlying traded, >= 0) recorded, with "costs_booked": False flagged when 0 (plan §5.3); R3 seed
```
`viz/bachelier.py` (prefix `ba_`): `ba_fig1_2_data` … `ba_fig11_data` and the new figures (density fan vs T; h(m) with
−dh/dm = P_ex and d²h/dm² = density; FP density with mode / median; touch 2× rule vs MC; Bachelier-vs-BS price and
vol-translation error surfaces; the hedging illustration), each with `plot_ba_*`. Figs 7–10 use calculated spreads at
h ∈ {50, 25, 10}, a = 5√30, labelled "calculated, not as printed". `notebooks/bachelier1900.py` writes
`docs/figures/bachelier1900/` and prints the replication tables.

### 3.2 Acceptance (tests/bachelier/: test_atm.py, test_primes.py, test_calls_of_more.py, test_first_passage.py, test_absorbed.py, test_take_profit.py, test_estimation.py, test_carry.py, test_vol_bridge.py, test_replication.py, test_lab_mc.py, test_lab_input_policy.py; tests/viz/: test_bachelier_plot_data.py, test_bachelier_figures.py, test_bachelier1900_notebook.py)
| id | check | golden | tolerance |
|---|---|---|---|
| BL-G1 | ATM (BA-05) | a/σ_T 0.3989422804014327; straddle/σ_T 0.7978845608028654; P(X > a) 0.3449678672755814 constant over T ∈ [1/365, 30]; P(\|X\| > 2a) 0.4249374836833619; z_.75 0.6744897501960817; α/(k√t) 1.6906950787902986 | 1e-12; invariance 1e-14 |
| BL-G2 | prime inversion: h → m → h; h = a ⇒ m == 0.0; dh/dm = −Φ(−m/σ_T) by FD | round trip | 1e-12·σ_T |
| BL-G3 | series (BA-01) at σ_T 1, m .1: exact h 0.350935331205; errors spec-form 1.996e-3, 3-term 1.661e-6, 4-term −1.661e-9; m .3: 1.809e-2, 1.334e-4, −1.202e-6 | oracle | 4-term error < 2e-9·σ_T at \|m\| ≤ .1σ_T; listed errors rtol 1e-3 |
| BL-G4 | law h(m + h)/a² = 0.9943, 0.9500, 0.8146, 0.5671 at m/σ_T .1, .3, .6, 1.0 (BA-11, "≈") | oracle | rtol 1e-4 |
| BL-G5 | calls-of-more n 2: u* 0.27602980, r/a 0.69190411, P 0.391263, posexp/σ_T 0.552060; n 3: 0.43632656, 1.09370850, 0.331300, 0.654490; residual at the spec's 0.43670 is 6.21e-4; E[payoff] = 0 by quad | oracle | u* 1e-8; E 1e-12 |
| BL-G6 | first passage σ_N = T = 1, c = a: P_touch 0.6899357346 = ∫f; mode/T 0.05305165 (1/(6π)); T_rel/T 0.1784485; c = 2a: 0.4249374837, 0.21220659 (2/(3π)), 0.4095270; median coefficient 2.1981093383; median/mode 6.594328 | oracle | closed forms 1e-12; ∫f 1e-10; T_rel 1e-7 |
| BL-G7 | truncated mean/√T (c = σ_N = 1): 0.166631, 0.521222, 0.701871, 0.787924 at T 1, 10, 100, 1e4 → 0.7978845608 (BA-22) | closed form = quad | 1e-9; monotone increase asserted |
| BL-G8 | absorbed mass c = a 0.31006426544884, 2a 0.57506251631664, 1.7 0.91086907448291 = 1 − P_touch; p_abs ≥ 0 | quad | 1e-12 |
| BL-G9 | take-profit E⁺/a 0.69756013 (c = a), 0.94115737 (2a), 0.27148811 (0.3a), 0.99998123 (5a); printed − closed, quad − closed, optional stopping ≤ 1e-15; joint / conditional 0.02253 / 0.07267 (a), 0.13033 / 0.22664 (2a); limits c → ∞ ⇒ a, c → 0 ⇒ 0 | oracle | 1e-12 forms; targets 1e-7 |
| BL-G10 | MC (bridge-corrected barrier, BA-13): touch 2× rule, absorbed histogram, E⁺ (ERRATA BA-03 reports 0.7020 ± 0.0032·a at 20k × 2000; not a golden) | `assert_mc_within` | Bonferroni z_B per bin / cell |
| BL-G11 | estimation: seeded ABM recovers σ_N within 4·SE (SE ≈ σ/√(2n)); trading-day differences ÷√(365/307) recover k = 5 (errata MC 5.4493 → 4.9976, re-run by the oracle); 5 c/day drift biases the undemeaned ratio to 1.066, the demeaned estimator does not | MC | z ≤ 4 |
| BL-G12 | carry / directional (BA-07, BA-17, BA-19, BA-24): fwd 1m nb 7.92, a = 5√30 → 0.54593 (as printed 7.91 / 27.38 → 0.54588); cash 30d drift 25 → 0.64214, drift 300·30/365 → 0.64028; cash 1y drift 300 → 0.89488 (a = 5√365) / 0.89494 (a 95.5); 25·365/30 → 0.89801 | oracle | 1e-10; prose (0.55 / 0.64 / 0.89) soft ±0.005 |
| BL-G13 | advantage exact / printed (BA-09): 0.5718 / 0.5632, 0.7142 / 0.6567, 0.9628 / 0.8055 | oracle | 1e-10 vs closed form (4-dp printed values rtol 1e-4) |
| BL-G14 | vol bridge σ .2, T 1: σ_N^exact/(Fσ) 0.9983358 (series 0.9983333); F-rule ATM price ratio 1.00167; S-rule with r .05 0.95282; σ .05, T .25: 0.9999740, 1.00003; round trip σ_LN → σ_N → Bachelier ATM = BS ATM; general strikes via `implied_normal_vol(black76 price)`; **convergence (BA.C16):** over a geometric grid of σ√T (e.g. 0.4 → 1e-3, 12 points, r = q = 0) the F-rule ATM ratio satisfies \|ratio − 1\| strictly decreasing and ≈ σ²T/24; the S rule under carry (r .05) converges to e^{−rT} instead, not to 1 (0.95282 ≈ e^{−0.05}·1.00167; contrast panel) | oracle | exact ATM 1e-13; series residual ≤ 3e-6; \|ratio − 1\|/(σ²T/24) − 1 within rtol 1e-2 for σ√T ≤ 0.1 |
| BL-G15 | replication (BA-06, BA-08, BA-26): a(10, 20, 30, 45) 15.8114, 22.3607, 27.3861, 33.5410; a₁ 5.451892; b₁ 0.313876; median 1m 46.3016, 1 trading day 9.2175; primes 30d (σ_T 68.6468) h 50: m −37.325083, spread 12.674917, P_ex 0.706685, P_profit 0.426756; h 25: 4.912440 / 29.912440 / 0.471476 / 0.331511; h 10: 47.266017 / 57.266017 / 0.245557 / 0.202081; 10d / 20d / 45d rows as in Appendix A | oracle closed form | 1e-6; prose P_ex ≈ {3/4, 1/2, 1/4}, P_profit ≈ {.40, .30, .20} ±0.05 |
| BL-G16 | tags: every replication value "calculated"; as-printed values only under "as_printed"; no observed column | structure | exact |
| BL-G17 | figures: plot-data arrays (Fig 11 mass = 1 − P_touch at 1e-10; Figs 7–10 spreads = BL-G15); notebook headless writes the PNGs (Agg), prints the tables | smoke | — |
| BL-G18 | input policy: R1 for the §0.5 kernels; D-inf; bools; n < 2 / h ≤ 0 / c ≤ 0 (take-profit) raise naming them; dt missing raises | rules | exact |

---

## 4. Markowitz `dlab.meanvar` (B3; gates G3a, G3)
Sources: SPEC_markowitz_1952 §2–§7, §9 (Phases 1, 2, 4); catalog MK.C01–MK.C03, MK.C05–MK.C13, MK.C15, MK.C16; plan
§4 P8, §7; ERRATA MK-01 … MK-24 (Phase 6 MK-14 refinement), MK-25.

### 4.1 API
```python
# meanvar/types.py
STATUSES = ("converged", "polished", "retried", "failed", "endpoint")
@dataclass(frozen=True, kw_only=True, eq=False)
class MeanVarInputs:      # mu (N,), sigma (N,N), assets tuple[str] (default "a0".."a{N-1}"), periodicity str|None,
    ...                   # measure, returns (T,N) read-only or None, diagnostics (cond, min_eig, rank, singular_by_size,
                          # psd_repair record, kind conversion); corr() -> econometrics.covariance.cov_to_corr
    @classmethod
    def from_returns(cls, returns, *, assets=None, kind="simple", ddof=1, missing="raise", psd_policy="raise",
                     psd_floor=None, allow_large=False, periodicity=None, measure="P") -> "MeanVarInputs"
    @classmethod
    def from_moments(cls, mu, sigma, *, assets=None, measure="P", periodicity=None, returns=None,
                     psd_policy="raise", psd_floor=None) -> "MeanVarInputs"
    def align(self, assets) -> "MeanVarInputs"           # permutation by name
#   validation (MV2): non-finite, bools, shape mismatch, asymmetry > 1e-12 max|Sigma| (exact symmetrization as
#   sample_cov), non-PSD (lambda_min < -1e-12 max|lambda|) raise naming the argument; a Q label raises naming measure
@dataclass(frozen=True, kw_only=True, eq=False)
class PortfolioStats: ...   # E, V, sigma, rc, pct_rc, marginal_variance, herfindahl, effective_n_holdings,
                            # diversification_ratio [X], pca_risk_shares [X], enb [X], m3, skew_g1, skew_G1 (None
                            # without a panel), weights_sum, measure, units, diagnostics
@dataclass(frozen=True, kw_only=True, eq=False)
class FrontierPoint: ...    # E_target, x, E, V, sigma, support, status, kkt (mapping), efficient, measure, diagnostics
@dataclass(frozen=True, kw_only=True, eq=False)
class FrontierResult: ...   # points (tuple), E, V, x (n,N), corners_E, corners_x, corners_V, corner_supports, gmv,
                            # endpoint, degenerate flags, method, measure, units, diagnostics; to_record()
@dataclass(frozen=True, kw_only=True, eq=False)
class AnalyticFrontier: ... # A, B, C, D, E_gmv, V_gmv, weights(E) (method), variance(E) (method), tag
@dataclass(frozen=True, kw_only=True, eq=False)
class TwoAssetResult: ...   # w_star_unconstrained, w_long_only, V_min, degenerate, riskless_short (rho = 1 case), tags
@dataclass(frozen=True, kw_only=True, eq=False)
class GeometryResult: ...   # H, b, sigma33, x_bar, x3_bar, inside, isomean_slope, isomean_intercept(E0),
                            # critical_direction, path_E, path_x (vertices), path_supports, regime, measure

# meanvar/estimators.py
def annualize(mu, sigma, k, *, method) -> tuple    # "linear" (k mu, k Sigma) | "compound" (MK-10 exact iid); no default

# meanvar/portfolio.py
def portfolio_stats(x, inputs, *, returns=None) -> PortfolioStats     # MV7; V tiny-negative clamp |V| < 1e-12 trace/N
def segment_variance(x, y, inputs, lam)                               # V(lam x + (1-lam) y) (footnote 12), array over lam

# meanvar/solvers.py
def solve_target(inputs, E, *, method="slsqp", x0=None, w_tol=1e-8, ftol=1e-12, maxiter=1000, kkt_tol=1e-4)
    -> FrontierPoint                                                  # MV3
def kkt_residuals(x, inputs, *, E=None) -> Mapping[str, float]
def exact_frontier(inputs, *, max_n=12) -> FrontierResult             # parametric active-set enumeration (MV3 e)

# meanvar/frontier.py
def gmv(inputs, *, method="slsqp", cond_warn=1e10) -> FrontierPoint
def efficient_frontier(inputs, *, n_points=50, e_grid=None, method="slsqp", long_only=True) -> FrontierResult

# meanvar/analytic.py  ("standard extension, not in the 1952 paper")
def unconstrained_frontier(inputs, *, cond_max=1e10) -> AnalyticFrontier
def two_asset(sigma1, sigma2, rho, *, mu1=None, mu2=None) -> TwoAssetResult   # MK-02, MK-18

# meanvar/geometry.py
def three_asset(inputs) -> GeometryResult        # MK-03, MK-04, MK-12, MK-17, MK-20; N == 3 else raises naming inputs
```
`viz/meanvar.py` (prefix `mv_`): Fig 1 Dirichlet cloud (`seed=DEFAULT_SEED` recorded) + frontier; Figs 2 / 3
isomeans, isovariance ellipses, critical line through X̄, efficient path (X̄-inside and X̄-outside universes); Fig 6
frontier with corners and the analytic parabola on the interior stretch; Fig 7 equal-V segment; corner table data.
`notebooks/markowitz1952.py` writes `docs/figures/markowitz1952/` and prints the corner table.

### 4.2 Acceptance (tests/meanvar/: test_types.py, test_estimators.py, test_portfolio.py, test_diversification.py, test_solvers.py, test_kkt.py, test_exact_frontier.py, test_gmv.py, test_frontier.py, test_endpoint_tie.py, test_analytic.py, test_two_asset.py, test_geometry.py, test_footnote12.py, test_meanvar_labels.py, test_meanvar_input_policy.py, test_meanvar_perf.py, test_cvxpy_backend.py; tests/viz/: test_meanvar_plot_data.py, test_meanvar_figures.py, test_markowitz1952_notebook.py)
Fixture **U4** (annual decimal): μ (.06, .08, .10, .13), σ (.12, .16, .20, .28), corr [[1, .30, .20, .10], [.30, 1, .45,
.35], [.20, .45, 1, .55], [.10, .35, .55, 1]], Σ = diag(σ)·corr·diag(σ).

| id | check | golden | tolerance |
|---|---|---|---|
| MV-G1 | constructor rejections (MV2); permutation invariance after `align` | rules | exact / 1e-15 |
| MV-G2 | from_returns μ, Σ vs np.mean / np.cov (ddof honoured); N 5, T 4 / 5 / 6 → rank 3 / 4 / 5 for ddof 0 and 1 (MK-14); clip_warn record; percent panel raises | numpy | rtol 1e-12 |
| MV-G3 | annualize (MK-10): m 4e-4, s .01, k 252: linear .1008 / .0252; compound 0.10603311665109372 / 0.031192247903120363 | closed form | rtol 1e-12 |
| MV-G4 | portfolio stats: E6 two-term = double sum = matrix; Euler ΣRC = V; pct sums to 1; V = 0 (ρ = −1 pair) → pct NaN + diagnostic (MK-24); x = (2, −1) → effective_n 0.2 | identities | 1e-12·V; Euler 1e-15 rel |
| MV-G5 | U4 GMV analytics: effective_n 2.0713901783163173; DR 1.33913494831459; PCA shares (ascending λ) 0.248064953001, 0.126925210335, 0.321909509519, 0.303100327145; ENB 3.7980963215648287; RC 0.00731836679, 0.002417879039, 0.001112862306, 0.000371468408 | oracle | rtol 1e-12 (on the polished GMV) |
| MV-G6 | S1 panel (6×3, x (.5, .3, .2)): r_p (0.005, 0.011, −0.003, 0.026, 0.008, −0.006); M3 6.740740740740746e-07; g1 0.5966639757952634 (= scipy skew bias=True); G1 0.8170157969844556; no panel → None | oracle | rtol 1e-12 |
| MV-G7 | U4 exact: A 89.1219801548, B 6.29150942322, C 0.504452440674, D 5.37470958435; GMV x (0.65222733981, 0.215486167764, 0.099180492339, 0.033106000086), E 0.07059436305488209, V 0.011220576543109803 = 1/A (interior: unconstrained = long-only) | oracle | rtol 1e-12 |
| MV-G8 | U4 corners: E 0.0705943630549 (full support, V 0.0112205765431); 0.109828276197 (asset 1 leaves; x (0, 0.209089514208, 0.323908269758, 0.467002216034), V 0.0367448316848); 31/259 (x (0, 0, 89/259, 170/259), V 0.0523934944321); 0.13 (vertex 4, V 0.0784) | oracle | corner E 1e-10 |
| MV-G9 | U4 frontier points E .08: x (0.495867367719, 0.213952683179, 0.153055003358, 0.137124945744), V 0.0126874959250732; E .10: (0.163385956828, 0.210691905427, 0.267612925024, 0.358309212722), V 0.0255586567836973 | oracle | polished x 1e-10, V 1e-12 rel (a **support-identification** check: polish and `exact_frontier` solve the same KKT system on the support); raw SLSQP x 1e-5, V 1e-9 rel (solver accuracy); accuracy evidence = the raw bands plus the `_p8_oracle` Cholesky / enumeration goldens (MV-G7, G8) |
| MV-G10 | SLSQP vs exact on 40 seeded 6-asset daily-scale universes × 23 interior points (seed 20261129) | observed worst raw \|Δx\| 1.338e-6, rel ΔV 3.714e-11, stationarity 2.324e-5, 0 failures, 0 support mismatches (w_tol 1e-8) | raw \|Δx\| ≤ 1e-5, \|ΔV\|/V ≤ 1e-9, stationarity ≤ 1e-4; polished ≤ 1e-10 / 1e-12 labelled support identification; `slow` (non-slow: 5 universes × 5 points) |
| MV-G11 | GMV: V_GMV ≤ V(x)(1 + 1e-9) over 10k Dirichlet draws (seed recorded, R3); cond(Σ) > 1e10 warning recorded and advisory | oracle | 1e-9 |
| MV-G12 | endpoint / tie (MK-13, MK-25): tie universe → (.5, .5, 0), V 0.021, status "endpoint", tie flag; never via the target equality (a monkeypatched SLSQP raising if called with E = max μ) | oracle | 1e-12 |
| MV-G13 | frontier invariants: V strictly increasing on (E_GMV, max μ] for PD Σ; second divided differences ≥ −tol (MK-21); each constant-support stretch fits one parabola (residual 1e-12·V polished); interior stretch = analytic V(E); E outside [min μ, max μ] raises; E ∈ [min μ, E_GMV) efficient=False; equal μ → single degenerate point | identities | as stated |
| MV-G14 | analytic: V(B/A) = 1/A (observed diff 1.7e-18); dV/dE = 0 at B/A; symmetry; cond > cond_max / D ≤ tol raise | closed form | rtol 1e-12 |
| MV-G15 | two-asset (MK-02, MK-18): σ (.2, .3), ρ .4 → w* 33/41; σ (.1, .3), ρ .6 → 1.125, long-only 1; ρ 1, σ (.2, .3) → w* 3, σ_p ≈ 3.3e-16 (riskless short flagged); ρ −1 → w .6, V ≈ 0 | closed form | rtol 1e-12, atol 1e-15 |
| MV-G16 | geometry Fig-2 universe μ (.05, .09, .14), σ (.10, .18, .30), corr [[1, .2, .1], [.2, 1, .4], [.1, .4, 1]]: H [[.094, .069], [.069, .0792]], b (−.087, −.0684), X̄ (0.808853118712, 0.158953722334), inside, E(X̄) 0.05925553319919517, isomean slope −1.8, direction (−1.370444891572, 0.562635069677); path {1,2,3} on [0.0592555332, 0.1154486134], corner (0, 0.4910277325, 0.5089722675), then {2,3} to 0.14 | oracle | 1e-10 |
| MV-G17 | geometry Fig-3 universe μ (.04, .07, .12), σ (.08, .15, .25), corr [[1, −.2, .5], [−.2, 1, .1], [.5, .1, 1]]: X̄ (0.819827558634, 0.267754743965), X₃ −0.0876 (outside); long-only GMV (0.738872403561, 0.261127596439, 0), E 0.04783382789317507; supports {1,2} on [0.0478338279, 0.0492994846], {1,2,3} to 0.0932775274, {2,3} to 0.12 (MK-12) | oracle | 1e-10 |
| MV-G18 | critical-line straightness: 2nd singular value of centred tangency points ≤ 1e-12 (MK-20; observed ≤ 2.5e-16); X̄ on the line; path vertices = `exact_frontier` corners; path V non-decreasing | rules | as stated |
| MV-G19 | degeneracy guard (MK-04 / MK-17): Σ [[.01, .02, 0], [.02, .04, 0], [0, 0, .04]] → eig(2H) (0.006306831231, 0.253693168769), X̄ (2, −1), V(X̄) ≈ 0; duplicate R2 = R1 + c → eig(2H) (0, .2) → guard fires | oracle | 1e-12 |
| MV-G20 | footnote 12 / diversification (MK-05, MK-06, MK-15): v (.2, −.1, .15), x (2/3, 1/3, 0), y (0, 1, 0): V(λ) (0.01, 0.0025, 0, 0.0025, 0.01); v (.2, .1, .15), x (0, .5, .5), y (.25, .75, 0): V ≡ 0.015625; U4 + uncorrelated σ .15: V_new 0.007486911497412013 = 1/(1/V_old + 1/s²) both long-only and unconstrained | closed form | atol 1e-15 / rtol 1e-12 |
| MV-G21 | labels and units (MV6): every result "P" / caller P label; Q raises naming measure | rules | exact |
| MV-G22 | performance: one cold normalized SLSQP N 100 (observed 0.035 s / 19 it on scipy 1.18; errata 0.33 s) | guard | ≤ 3 s (`performance`, best of two) |
| MV-G23 | cvxpy: `method="cvxpy"` without the extra raises the `require_extra` error naming "opt"; equality vs exact skipped with "missing extra: cvxpy" | rule | — |
| MV-G24 | figures: structural assertions numerically (parallel isomeans one slope; ellipse centre = X̄; straight line; monotone path; convex frontier); notebook writes 5 figures headless | smoke | — |

---

## 5. Heston (1993) replication and the MASTER Phase 4 charts (B4; gates G4a, G4)
Sources: SPEC_heston_pq_box_rates §4.0–§4.4, §6 A9, §8 Phase 4, §9 Group 3; catalog HP.C03, HP.C17; SPEC_DERIVATIVES_LAB
Phase 4 charts (SE ladder, Merton IV smile); Phase 7 contract §14; ERRATA HP-03, HP-05 … HP-08, HP-11, HP-12, HP-17,
HP-24, HP-25, HP-26, HP-34; MS-37, MS-38 (MASTER charts).

### 5.1 API (appended to `models/heston.py`; `price`, `price_mc`, `price_grid` and every existing kernel unchanged)
```python
HESTON93_TABLE1 = HestonParams(kappa=2.0, theta=0.01, xi=0.1, rho=0.0, v0=0.01)   # Q-labelled (H93-2)
HESTON93_MARKET = MappingProxyType({"S": 100.0, "K": 100.0, "T": 0.5, "r": 0.0, "q": 0.0})  # S assumed (docstring)
@dataclass(frozen=True, kw_only=True, eq=False)
class LogReturnCumulants: ...   # kappa (n,), mean, variance, skewness, excess_kurtosis, T, params, centered_on
                                # ("log_spot_return"), measure "Q-model:heston", diagnostics (radius, n_fft,
                                # radius_doubling_error, code)
def log_return_cumulants(T, *, params, r=0.0, q=0.0, n=4, radius=0.5, n_fft=256) -> LogReturnCumulants
#   x = ln(S_T/S_0); Cauchy contour on K(s) = ln M(s) = ln phi(-is) with an FFT of n_fft points; xi == 0 exact branch
#   (kappa1 = (r-q)T - vbar T/2, kappa2 = vbar T, higher 0); NaN + code "mgf_not_analytic" when M is not analytic on
#   the circle; T, params scalar (outside R1)
@dataclass(frozen=True, kw_only=True, eq=False)
class LogReturnDensity: ...     # x (shape of input), pdf (R1 shape of x), T, params, measure, diagnostics (U, n_nodes,
                                # error_estimate per x, min_pdf, code per x)
def log_return_density(x, T, *, params, r=0.0, q=0.0, quad_tol=1e-12, max_nodes=4096) -> LogReturnDensity
#   p(x) = (1/pi) int_0^U Re[e^{-iux} phi(u)] du with U from the CF tail (HP-11 / HP-17 bounds) checked numerically;
#   composite Gauss-Legendre panels, panel-halving error estimate per x; NaN + code above max_nodes; xi == 0 exact
#   Gaussian (HP-24); tiny negative pdf values reported, never clipped
```
`viz/heston93.py` (prefix `h93_`): `h93_anchor_data` (sd, matched BS, Heston ATM, the 2.00 negative control),
`h93_fig1_data` (ρ ∈ {−.5, 0, .5}; raw and standardized), `h93_fig2_data` (S ∈ [70, 140] step .5, one `price_grid`
call per curve), `h93_fig3_data` (ξ ∈ {0, .2, .4}), `h93_fig4_data` (ρ 0, ξ ∈ {.1, .2}), with `plot_h93_*`.
`viz/mc_lab.py` (prefix `mc_`): `mc_se_ladder_data(ladder: SELadder)` (MASTER SE-ladder chart) and
`mc_merton_smile_data(*, S, K, T, r, q, lam, mu_j, delta, sigma)` (Merton IV-smile generation: `merton.price` +
`implied_vol`, reshaped; caption: convex near the money, concave in the wings, MS-37), with `plot_mc_*`. The
SE-ladder chart caption states the MS-38 ordering caveat (combined ≈ Δ+Γ; antithetic + Δ-CV not better than Δ-CV). `notebooks/heston1993.py` → `docs/figures/heston1993/` (prints the
cumulants, anchors including "7.10", "7.04", "7.07", "2.83", "2.81", "2.82", the 12.82 → 2.82 note, the extremes);
`notebooks/master_charts.py` → `docs/figures/mc_lab/`.

### 5.2 Acceptance (tests/heston/: test_h93_table1.py, test_h93_cumulants.py, test_h93_density.py, test_h93_anchors.py, test_h93_input_policy.py; tests/viz/: test_heston93_plot_data.py, test_heston93_figures.py, test_heston1993_notebook.py, test_mc_lab_plot_data.py, test_master_charts_notebook.py)
| id | check | golden | tolerance |
|---|---|---|---|
| H93-G1 | Table 1 constant: Feller ok (0.04 ≥ 0.01); `price_grid` at K 90 / 100 / 110 per G-H93-PRICES (ρ −.5: 10.2879364223 / 2.7840573873 / 0.2087683607; ρ 0: 10.2118030431 / 2.7911623584 / 0.3144615627; ρ .5: 10.1306982884 / 2.7968290407 / 0.4127839237; ξ .2: 10.2383100921 / 2.7102467155 / 0.3394892136; ξ .4: 10.2943472668 / 2.4744013276 / 0.3915846180) | Lewis oracle | rtol 1e-9 (atol 1e-10·S) |
| H93-G2 | cumulants G-H93-CUM: κ1 −2.5e-3; κ2 ρ −.5 5.0465102153e-3, ρ 0 5.0005252851e-3, ρ .5 4.9545403550e-3, ξ .2 5.0021011405e-3, ξ .4 5.0084045620e-3, ξ 0 5.0e-3; skew −0.396410 / −0.008914 / +0.383850 / −0.035646 / −0.142447 / 0; excess kurtosis 0.411749 / 0.252201 / 0.403412 / 1.009571 / 4.050539 / 0; κ2 = E V + Var V/4 ∓ Cov closed form; ξ ratio .2/.1 of excess kurtosis 4.003 (HP-12) | oracle | κ1, κ2 rtol 1e-11; κ3 1e-8; κ4 1e-6 |
| H93-G3 | contour radius .25 → 1 changes κ2 < 1e-15 rel, κ4 < 1e-7 rel; ξ = 0 exact normal | stability | as stated |
| H93-G4 | density G-H93-DENS at x −.2 / −.1 / 0 / .1 / .2 (ρ −.5: 0.2110513843 / 1.9266266387 / 5.7635840608 / 2.0267817119 / 0.0346421188; ρ 0: 0.1333632424 / 2.0709054875 / 5.8207997981 / 1.8738327744 / 0.1091885879; ρ .5: 0.0442963273 / 2.2547980386 / 5.7373771485 / 1.7496691365 / 0.1762222503; ξ .2: 0.1667311466 / 1.8096197264 / 6.3923209764 / 1.6374116409 / 0.1365079172; ξ .4: 0.1968256096 / 1.2923426641 / 8.4456645301 / 1.1693599994 / 0.1611471796); ξ 0 p(0) 5.638370752284 | oracle (quad, paper-form CF) | atol 1e-9 (vs quad 1e-10) |
| H93-G5 | mass 1, mean κ1, variance κ2 on [−1.5, 1.5] (ρ −.5) and [−2.5, 2.5] (ξ .4) (HP-34); the plotting-grid shortfall documented (mass 0.99998 on [−.6, .6] at ξ .4) | oracle | mass 1e-10; moments rtol 1e-9 |
| H93-G6 | payoff integral of the density reproduces the Lewis price (quad or kink-aligned grid) | oracle | rtol 1e-8 |
| H93-G7 | anchors G-H93-ANCH: sd 7.103879% / 7.038850% / 7.071439% / 7.072553% / 7.077008%; BS ATM at matched vol 2.83344203 (ρ −.5), 2.80751511 (ρ .5), 2.82050841 (ξ .1), 2.82095262 (ξ .2), 2.82272874 (ξ .4); Heston ATM 2.78405739 / 2.79682904 / 2.79116236 / 2.71024672 / 2.47440133; negative control 2.002663; percent strings 7.10 / 7.04 / 7.07, dollar strings 2.83 / 2.81 / 2.82 | oracle | sd ±5e-5; caption ±5e-3; full values rtol 1e-8 |
| H93-G8 | Fig 1 tail masses beyond 2.5 sd (left / right): ρ −.5 0.013112 / 0.002366; ρ 0 0.007651 / 0.007402; ρ .5 0.002534 / 0.012986; standardized sd·p at z 0: 0.40666 / 0.41184 / 0.40707; at z −4: 1.3198e-3 (ρ −.5) vs 1.82e-5 (ρ .5) | oracle | tail rtol 1e-4; pointwise atol 1e-9 |
| H93-G9 | Fig 2 (HP-08): ρ −.5 min −0.128752 at 95, max +0.097824 at 109, ATM −0.049385, sign change in (101.5, 102]; ρ .5 max +0.110031 at 92.5, min −0.108601 at 106.5, ATM −0.010686, sign change in (99.5, 100]; \|peak\| ∈ [.08, .15]; no antisymmetry assertion | oracle | atol 1e-6; locations exact on the .5 grid |
| H93-G10 | Fig 3: ξ 0 curve = N(−.0025, .005) exactly; standardized peak 0.398942 / 0.452190 / 0.596800; IV symmetry \|iv(k) − iv(−k)\| at ξ .4, k .05 / .1 / .2 (iv 0.094967665221, 0.108150222482, 0.133368832302) | oracle | pointwise 1e-9; symmetry 1e-10 |
| H93-G11 | Fig 4: min at ATM −0.029346 (ξ .1), −0.110706 (ξ .2); sign changes in (93, 93.5] and (107, 107.5]; right-wing max +0.013183 / +0.044858 at 113; both matched sds round to 7.07% | oracle | atol 1e-6 |
| H93-G12 | MASTER charts: SE-ladder data arrays equal the `SELadder` fields (wiring); ordering per **MS-38**: plain > antithetic (ATM / ITM cells only) > Δ-CV > Δ+Γ-CV with margins (each ratio ≥ 1.1), the combined estimator only within a band of Δ+Γ (VRF ratio ∈ [0.8, 1.25]), antithetic + Δ-CV never asserted better than Δ-CV; Merton smile data IVs = `implied_vol` of `_p5_oracle` Merton series prices; per **MS-37**: call price convex in K on the strike ladder, IV convexity asserted only for \|x\| ≤ σ√T (x = ln K/F), skew sign at the money = sign(μ_J) (zero-tolerance band at μ_J = 0), and the caption states that the IV smile is concave in the wings | wiring + oracle | 1e-12 / IV 1e-9 / exact signs |
| H93-G13 | input policy: params must be Q-labelled (P raises naming params); D-inf; bools; n < 1 raises; R1 for the density pdf over x | rules | exact |
| H93-G14 | notebook: stdout contains the six caption strings; four figure files; never imports `dlab.tests` | smoke | exact strings |

---

## 6. statarb factors, cointegration and the EC7 OLS move (B5; gates G5a, G5)
Sources: SPEC_DERIVATIVES_LAB §3.11, §6.11, §7 #5; catalog MS.C31, MS.C32, MS.C33 (EC7); docs/statistical-arbitrage.md
§2; plan §4 P8; Phase 6 contract EC1, EC7, deviation 21; ERRATA MC15, MS-39, MS-40.

### 6.1 API
```python
# statarb/factors.py [N]
@dataclass(frozen=True, kw_only=True, eq=False)
class CorrPCA: ...       # eigenvalues (desc), eigenvectors (N,k_max), mean, sd, n_obs, n_assets, dropped (names /
                         # indices), sign_rule, measure "P", diagnostics
def corr_pca(R, *, missing="raise") -> CorrPCA          # standardize ddof 1; SVD of Y/sqrt(T-1); first-window sign
                                                        # rule: sum of weights > 0; missing="exclude_names" drops and
                                                        # records; zero-variance column raises naming it
def marchenko_pastur_edges(q, *, sigma2=1.0)            # R1 -> (lambda_minus, lambda_plus); q = N/T > 0
def marchenko_pastur_atom(q)                          # R1: max(0, 1 - 1/q) (point mass at 0 for q > 1)
def marchenko_pastur_pdf(x, q, *, sigma2=1.0)           # R1; continuous part only: for q > 1 it integrates to 1/q and
                                                        # the atom 1 - 1/q at 0 is documented (and returned by
                                                        # marchenko_pastur_atom(q), R1)
@dataclass(frozen=True, kw_only=True, eq=False)
class FactorCount: ...   # k, rule, q, lambda_minus, lambda_plus, margins, sigma2, rescaled_bulk, measure
def n_factors(eigenvalues, n_obs, *, n_assets, rule="mp", threshold=None, sigma2=1.0, rescale_bulk=False)
    -> FactorCount                                      # q = n_assets/n_obs (eigenvalue count is min(N, T) when T <= N);
                                                        # n_assets required (a CorrPCA's .n_assets)
@dataclass(frozen=True, kw_only=True, eq=False)
class Eigenportfolios: ...   # weights Q (N,k), vectors V (N,k), sd, preset ("al2010_unverified"), measure
def eigenportfolios(pca, k, *, weights="al2010_unverified") -> Eigenportfolios
def factor_returns(R, ep, *, standardized=False)        # (T,k): R Q (raw, not demeaned) or Y V
@dataclass(frozen=True, kw_only=True, eq=False)
class Alignment: ...     # vectors, order, signs, overlaps
def align_eigenvectors(V_prev, V_new) -> Alignment       # scipy.optimize.linear_sum_assignment on |V_prev' V_new|
@dataclass(frozen=True, kw_only=True, eq=False)
class FactorResiduals: ...   # alpha (N,), beta (k,N), resid (T,N), r2 (N,), measure
def factor_residuals(R, F) -> FactorResiduals            # intercept fitted; econometrics.regression.ols_multi

# statarb/cointegration.py [N]
@dataclass(frozen=True, kw_only=True, eq=False)
class OUFit: ...         # a, b, var_zeta, ddof, kappa_per_bar, kappa, m, sigma_eq, sigma, half_life_bars,
                         # half_life_years, dt, n, code ("ok" | "b_not_in_unit_interval"), measure "P"
def ou_from_ar1(X, *, dt=None, ddof=2) -> OUFit           # dt default 1/SESSIONS_PER_YEAR; b outside (0,1) -> NaN
                                                         # fields + code, no raise, no RuntimeWarning
@dataclass(frozen=True, kw_only=True, eq=False)
class RollingSScore: ...  # s (T,N), kappa, m, sigma_eq, b, codes, window, signal_note, measure, diagnostics
def rolling_s_score(R, F, *, window=60, dt=None, ddof=2) -> RollingSScore
#   at each t >= window: regress R on F over (t-window, t] with intercept, cumulate the residual, ou_from_ar1, s_t;
#   NaN before the first full window; s_T = -m/sigma_eq identity documented (AL construction)
def rolling_eigenportfolio_returns(R, *, window, k, weights="al2010_unverified") -> tuple   # (F (T,k), alignments)
#   weights from (t-window, t], aligned window to window; same-bar convention documented (act at t+1)
@dataclass(frozen=True, kw_only=True, eq=False)
class BandSignals: ...    # position (T,N) in {-1,0,1} (NaN where s NaN), preset, thresholds, kappa_filter, measure
def band_signals(s, *, preset="al2010_unverified", s_open_long=None, s_open_short=None, s_close_long=None,
                 s_close_short=None, kappa=None, kappa_min=None) -> BandSignals    # strict inequalities; no P&L
@dataclass(frozen=True, kw_only=True, eq=False)
class GateResult: ...     # tradeable, level, stat, pvalue, crit, point_in_time False, measure "P"
def cointegration_gate(y, x, *, level=0.05, trend="c", autolag="AIC") -> GateResult   # econometrics.engle_granger

# statarb/hedge_ratios.py [X] (SA1): ols_hedge_ratio, rolling_ols, half_life re-routed; signatures unchanged
# econometrics/regression.py [X append-only, B5] (SA2)
@dataclass(frozen=True, kw_only=True, eq=False)
class MultiOLS: ...       # params (k,m), resid (n,m), r2 (m,), nobs, k, measure "P"
def ols_multi(Y, X, *, add_constant=True, missing="raise", measure="P") -> MultiOLS
```
`viz/statarb.py` (prefix `sa_`): scree with MP edge and margins, eigenvalue histogram vs MP density, s-score with
bands and positions, OU recovery, and the **MASTER Phase 4 Kalman-vs-OLS β tracking demo** (SPEC_DERIVATIVES_LAB §8
Phase 4, §4 item 14, §6.11): `sa_hedge_tracking_data(y, x, *, beta_true=None, window=60, q_scale=1e-5, n_init=60,
taus=(0.1, 0.25, 0.5, 0.75, 0.9)) -> SaHedgeTrackingData` — static full-sample `ols_hedge_ratio` (labelled in-sample),
`rolling_ols` β, the filtered `KalmanHedgeRatio(q_scale, n_init=n_init).fit(y, x)["beta"]`, the static
`quantile_hedge_ratio` fan over `taus` (labelled in-sample), the true β path when supplied, and tracking RMSEs over
the common valid range; label `"P"`; caption names the in-sample rungs and the point-in-time rungs.
`notebooks/statarb_lab.py` → `docs/figures/statarb/` (synthetic planted data; a section on the drifting-β pair,
β 0.8 → 1.3).
**G5a-start (lead edits, at B5's request before B5's first legacy run with the delegated code):**
`tests/statarb/test_eg_delegation.py` re-pinned to SA-G10 tolerances against the frozen legacy oracle;
`tests/econometrics/test_rolling_ols.py::test_wiring_equals_statarb_rolling_ols` and
`tests/greeks/test_spot_vol_beta.py::test_wiring_equals_statarb_rolling_ols` re-pointed to
`_p8_oracle.statarb.legacy_rolling_ols` (otherwise tautological after delegation).

### 6.2 Acceptance (tests/statarb/: test_corr_pca.py, test_mp.py, test_factor_count.py, test_eigenportfolios.py, test_alignment.py, test_factor_residuals.py, test_ou_fit.py, test_rolling_s_score.py, test_band_signals.py, test_coint_gate.py, test_ec7_migration.py, test_half_life_fix.py, test_statarb_p8_input_policy.py, test_t4_planted.py, test_hedge_tracking.py; tests/econometrics/test_ols_multi.py; tests/viz/: test_statarb_plot_data.py, test_statarb_lab_notebook.py)
| id | check | golden | tolerance |
|---|---|---|---|
| SA-G1 | corr-PCA T0: trace C = Σλ = N; SVD λ = `eigh(corrcoef)`; var(Y v_j) = λ_j, zero cross-cov (planted, seed 77, N 100, T 500) | oracle | rtol 1e-12 / atol 1e-12·λ1 |
| SA-G2 | AL weights: F_AL − Y V constant per factor = μ'Q ([−0.43392969, −0.09636708, −0.12772678] at seed 77) | oracle | atol 1e-12 |
| SA-G3 | MP edges: N100/T500 2.094427191000 / 0.305572809000; N100/T252 2.656706973523 / 0.136943820128; N50/T60 3.659075191684 / 0.007591474983; N500/T1000 2.914213562373 / 0.085786437627; N100/T1000 1.732455532034 / 0.467544467966; density mass 1 and mean 1 (quad); q = 2 (N 200, T 100): continuous mass 1/q = 0.5 and `marchenko_pastur_atom` 0.5; `n_factors` with T < N uses n_assets (not the eigenvalue count) | closed form | rtol 1e-14; quad 1e-9 |
| SA-G4 | planted 3-factor (N 100, T 500, seeds 1000..1199) → k = 3 in 200/200 (`slow`; non-slow seeds 1000..1019 → 20/20); homogeneous share .4 → 3 in 60/60; pure-noise FP rate reported (oracle 34/400), not asserted tightly | MC | exact counts on the planted fixtures |
| SA-G5 | alignment: permutation [2, 0, 1] and signs [−1, 1, −1] recovered; same window overlaps 1 | exact | atol 1e-15 |
| SA-G6 | residuals: cumulative residual at window end ≈ 0 with intercept (max 8.7e-14); principal-angle cosines ≥ 0.99 (observed 0.99867, 0.99692, 0.99577) | oracle | atol 1e-12·sd(R); ≥ 0.99 |
| SA-G7 | OU map (MC15): (κ 8.4, m 0, σ .3) → b 0.967216100482006, σ_eq 0.073192505471140; (25.2, .02, .5) → b 0.904837418035960, σ_eq 0.070429521227376; (2, −.01, .2) → σ_eq 0.1; round trip exact | closed form | rtol 1e-13 |
| SA-G8 | X2 hand golden [0, .8, 1.3, 1.5, 1.2, 1.0, 1.1, .7, .9, 1.25, 1.4, 1.1]: a 0.831076343806803, b 0.278758763957414, κ 321.906946157011 /yr, m 1.152286228622862, HL 0.542619820996 bars; ddof 2: Var ζ 0.053825882166248, σ_eq 0.241580008428301, s_last −0.216434418406688; ddof 0: 0.044039358136021, 0.218517339492974, −0.239277252524591 | linregress oracle | rtol 1e-12 |
| SA-G9 | b ∉ (0, 1) (X = [0, 1, .5, 1.2, .3, .9, .4, 1, .6, .8], b −0.661896243291592): NaN fields + code, no warning under `-W error` | rule | exact |
| SA-G10 | EC7 `ols_hedge_ratio` vs the frozen legacy oracle on walks (default_rng(2), 1500), coint level 100 (seed 11), level 2000 (seed 12): α, β rtol 1e-12 with atol 1e-13·max\|y\|; r² rtol 1e-12; β_se rtol 1e-12; residuals atol 1e-13·max\|y\|; EG adf_stat at lags 0 / 1 / 3 rtol 1e-12; other EG keys equal; `_engle_granger(resid)` on a GIVEN residual stays rtol 1e-14 | frozen legacy | as stated |
| SA-G11 | EC7 `rolling_ols` vs frozen legacy (w 8 / 60 / 250): β, α atol 1e-13·(max\|y\| + \|β\|·max\|x\|) + rtol 1e-10; NaN mask equal; window < 8 refusal and docstring text kept | frozen legacy | as stated (pure rtol 1e-12 is not feasible at w 8: 2.5e-11) |
| SA-G12 | behaviour changes (regression tests first): NaN into `ols_hedge_ratio` raises; inf into `rolling_ols` raises; constant `x` into `ols_hedge_ratio` raises naming x; `half_life` with b_AR < 0 and b_AR = 0 returns NaN under warnings-as-errors; `half_life(X2)` 0.542619820996 unchanged; **independent random walks (default_rng(2), 1500) and an explosive AR(1) b 1.02 → `half_life == inf`** (legacy kept) and `hedge_ratio_report(...)["spread_half_life_bars"] == inf` on the walks; `hedge_ratio_report` spread_half_life_bars unchanged on the cointegrated fixtures (= frozen legacy `half_life`) | rules | rtol 1e-12; inf exact |
| SA-G13 | rolling s-score: s_T = −m/σ_eq (seed 3, W 60: 1.099369023588); future perturbation after t0 leaves s[:t0+1] bit-identical; appending 100 bars leaves earlier outputs bit-identical; NaN before the first window | oracle / identity | rtol 1e-12; `assert_array_equal` only for identity-of-computation checks |
| SA-G14 | band signals on s = [0, −1, −1.3, −.9, −.6, −.4, .2, 1.0, 1.3, 1.0, .8, .7, 0, −1.26, −2.0, −.51, −.49] → [0, 0, 1, 1, 1, 0, 0, 0, −1, −1, −1, 0, 0, 1, 1, 1, 0]; exact boundary values do not trigger | oracle loop | exact |
| SA-G15 | gate: planted pair (y = 5 + 1.5x + AR(1) .8 noise, seed 11, n 1000) tradeable; independent walks (default_rng(2), 1500) not (legacy EG stat 0.3705) | rule | boolean |
| SA-G16 | T4 OU recovery (n 20000, κ 25.2, m .02, σ .5, seed 20261129): b̂ within 4 SE (z observed 0.63); window-60 bias vs Kendall (MS-39): MC within 25% of Kendall or within 4 MC SE of the pinned oracle MC (reps ≤ 2000 non-slow; 4000 `slow`) | MC | as stated |
| SA-G17 | `ols_multi` = column-wise `econometrics.ols` (wiring) and = numpy lstsq oracle | oracle | rtol 1e-12 |
| SA-G19 | β tracking demo (MASTER Phase 4): drifting-β pair from `_p8_oracle.statarb` (β 0.8 → 1.3 linear over n 1500, seed 20261129): data arrays = the wrapped functions' outputs (wiring); Kalman tracking RMSE vs β_true < static-OLS RMSE and < rolling-OLS (w 60) RMSE on the common valid range; the Kalman series equals the oracle loop filter; NaN before `n_init` | oracle / wiring | wiring 1e-12; Kalman vs oracle rtol 1e-10; RMSE inequalities strict |
| SA-G18 | input policy: D-inf, bools, window < 2 / k > min(N, T − 1) raise naming them; no 252 literal (hygiene) | rules | exact |

---

## 7. Track A identification lab: `attribution.panel`, `identification`, `synthetic` (B6; gate G6)
Sources: SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §3.6, §3.7 R1–R6, §5.4, §6 A5–A7, §7.2 P12, §7.3 U4, §9.1; catalog
GV.C08 (R6), GV.C10, GV.C11; plan §4 P8; ERRATA GV-05, GV-12, GV-14, GV-30.

### 7.1 API
```python
# attribution/panel.py
@dataclass(frozen=True, kw_only=True, eq=False)
class AttributionPanel: ...   # ts datetime64[ns] UTC, tz str, underlying, contract_id, cp (+1/-1), K, expiry, S, V,
                              # price_type ("trade"|"mid"|"close"), iv, r, b, bid, ask (optional), measures (field ->
                              # labels, ID8), diagnostics (survivorship note, n_dropped)
    @classmethod
    def from_arrays(cls, *, ts, tz="UTC", underlying, contract_id, cp, K, expiry, S, V, price_type, iv, r, b,
                    bid=None, ask=None, measures=None) -> "AttributionPanel"
    #   measures=None -> every observed field ("traded",); a supplied map is validated field by field
@dataclass(frozen=True, kw_only=True, eq=False)
class PairSet: ...            # per horizon: dS, dsigma, dt, S0, V0, delta, gamma, vega, theta, vanna, volga, charm,
                              # speed (t0 Greeks via greeks.bsm.price(order=3)), y = dV - Delta dS - r(V - Delta S)dt,
                              # buckets (moneyness, maturity), overlap (h/step), n_dropped, clock, measures (ID8)
def build_pairs(panel, *, horizons, clock="trading", sessions_per_year=SESSIONS_PER_YEAR, moneyness_edges,
                maturity_edges) -> PairSet

# attribution/identification.py
MULTIPLE_TESTING = ("bonferroni", "holm", "bh")
def adjust_pvalues(p, *, method="bonferroni", alpha=0.05) -> Mapping[str, Any]   # adjusted p, reject, m, z_B
def bonferroni_power(delta, m, alpha=0.05)                                        # R1: Phi(delta-z_B)+Phi(-delta-z_B)
@dataclass(frozen=True, kw_only=True, eq=False)
class IdentificationReport: ...   # r1 (loadings, se, dropped_columns per horizon), r2 (gamma_hat per bucket, se,
                                  # corr_bs), r3 (partial R2), r4 (corr(dS,dsig) or "not_applicable",
                                  # corr(1/2 G dS^2, nu dsig) (spec R4 row) or "not_applicable", VIF flags > 5,
                                  # cond), r5 (deciles, trailing), r6 (corr_bs, corr_shadow, improved), testing
                                  # (method, m, alpha, z_B, raw/adjusted p, rejections), labels (S6 approximations),
                                  # measures, units, diagnostics; to_record()
def identify(pairs, *, regressions=("R1", "R2", "R3", "R4", "R5", "R6"), cov="HAC", multiple_testing="bonferroni",
             alpha=0.05, spot_vol_beta=None, include_higher_order=False) -> IdentificationReport
#   R1 per horizon (econometrics.ols, HAC with overlap); vega column dropped when dsig has zero variance (ID4);
#   R6 needs spot_vol_beta (float, SpotVolBeta or SkewBeta with rule; SkewBeta unwrapped and relabelled per ID5)
#   else raises naming it when "R6" requested

# attribution/synthetic.py  (P paths, explicit mu and financing, R3 seeds)
def simulate_bs_world(*, n, sigma, mu, r, q, S0, moneyness, taus_sessions, horizons, steps_per_session,
                      session_minutes=390.0, overnight_fraction=None, half_spread=0.0, clock="trading",
                      seed=DEFAULT_SEED) -> AttributionPanel
#   horizons: tuple of "5min" | "1h" | "1d" | "overnight" (GV.C11). "overnight" = close -> next open gap with a
#   declared clock: its variance fraction of one session is `overnight_fraction` (required when "overnight" is
#   requested, raises naming it otherwise), tau decremented by the same declared fraction; recorded.
#   half_spread (price units, >= 0; default 0, recorded): optional bid-ask noise, V observed = V_model + U(-hs, hs)
#   and bid / ask = V_model -/+ hs (GV.C11 gap); iv = sigma stored exactly (ID4).
#   Streams (documented, R3): make_rng(seed)[0].spawn(3) -> (moneyness, tau draws, path normals); normals of shape
#   (n, n_steps) drawn row-major in one call per stream.
def simulate_linear_spot_vol_world(*, s, sigma0, eta_sd, r, q, S0, moves, moneyness, taus_sessions, dt,
                                   seed=DEFAULT_SEED) -> AttributionPanel           # dsig = s dS/S0 + eta
def simulate_heston_world(*, params, lam=None, mu, r, q, S0, strikes, taus, horizons, n_paths, seed=DEFAULT_SEED)
    -> AttributionPanel    # heston.simulate_paths(params, ..., lam=lam, store="full", measure="P") following its rule
                           # (P-labelled params carry lam, so lam must be None; Q-labelled params need lam for the P
                           # dynamics); repricing uses the Q-labelled side (params if Q, else params.from_p) in
                           # price_grid -> implied_vol (reshaped); V / iv labelled "Q-model:heston", S "P" (ID8)
def planted_exposure_panel(*, loadings, n_per_bucket, noise_sd, seed=DEFAULT_SEED) -> PairSet   # y = sum c_kB x_k + e
```
`viz/identification.py` (prefix `id_`): the spec §4.5 A-figures — `id_a1_recovery_data` (A1: Greek-recovery
loadings Δ, Γ, ν, Θ vs horizon with bands), `id_a2_decile_data` (A2: R5 decile correlations, trailing),
`id_a4_world_compare_data` (A4: BS world vs Heston world side by side; Heston side "as found"); A3 (waterfall) reuses
P3 `viz.attribution.waterfall_data` (no new builder); plus `id_shadow_scatter_data` (bucket Γ̂ vs Γ_BS / Γ^sh) and
`id_power_data` (power curves). `notebooks/identification_lab.py` → `docs/figures/identification/` (A1–A4 synthetic, R1–R6 report; the
Heston-world section prints results "as found").

### 7.2 Acceptance (tests/identification/: test_panel.py, test_pairs.py, test_r1_bs_world.py, test_r2_r6_linear_world.py, test_r3_r5.py, test_multiple_testing.py, test_planted_size_power.py, test_heston_world_smoke.py, test_identification_pit.py, test_identification_input_policy.py; tests/viz/: test_identification_plot_data.py, test_identification_lab_notebook.py)
| id | check | golden | tolerance |
|---|---|---|---|
| ID-G1 | pair construction exact on a hand-built 3-contract × 4-timestamp panel; dropped rows counted; no forward fill; y with explicit financing | hand | rtol 1e-12 |
| ID-G2 | point-in-time: Greeks at t0; a perturbation after t1 leaves earlier pairs identical (fixed-shape per-window computation, as SA6); R5 deciles from trailing estimates only | identity | exact |
| ID-G3 | R1 BS world (σ .2, r = q = 0, μ 0, S0 100, K/S0 ~ U(.9, 1.1), τ ∈ {10, 30, 90}/252, n 20000, seed 12345, trading clock, 78 steps/session), vega dropped | oracle max\|β−1\| 7.711e-05 / 2.658e-04 / 1.059e-03 (5 min / 1 h / 1 d) | ≤ 2e-4 / 1e-3 / 1.5e-2 per horizon on the library world (the oracle's world gives the documented values; no same-seed library-vs-oracle comparison: the streams are not coupled); seed replay bitwise and a second independent seed within the same bands; the "overnight" horizon (overnight_fraction 0.25) and half_spread .01 run and are recorded (finiteness and labels only); higher-order columns' coefficients not asserted |
| ID-G4 | R2 / R6 deterministic linear world (also with β supplied as a SkewBeta-shaped object: the label `"Q-model:smile_dynamics:<rule>"` is carried by beta and the R6 shadow fields; an object without `.rule` raises naming spot_vol_beta) (S0 100, σ0 .18, s −0.8, η 0, dt 1/252, dS/S ∈ ±{.25, .5, 1, 1.5, 2}%, K/S0 {.90, .95, 1, 1.05, 1.10} × τ {10, 30, 90}): Corr(Γ̂, Γ_BS) 0.864676, Corr(Γ̂, Γ^sh) 0.999379; cell K/S0 1, 30 sessions: Γ_BS 0.06420485, Γ^sh 0.06309947, Γ̂ 0.06386542 | oracle | rtol 1e-8; per-bucket \|Γ̂/Γ^sh − 1\| ≤ 0.10; Corr(Γ̂, Γ^sh) ≥ 0.99 and improvement ≥ 0.1 |
| ID-G5 | R6 MC version (η sd 0.5 vp/session, 4000 obs/bucket, seed 7): correlations 0.8556 → 1.0000 (1 h), 0.8658 → 0.9992 (1 d); no z-band assertion (ID5) | MC | correlation thresholds as ID-G4 |
| ID-G6 | R4: BS world dsig ≡ 0 → "not_applicable" for both R4 correlations (never silent NaN); linear world Corr(dS, dsig) = −1, Corr(½ΓdS², νdσ) vs numpy corrcoef on the same columns, VIF → ∞ flagged; VIF vs `econometrics.vif`; vega drop by the ID4 sd rule recorded | rules | rtol 1e-12 |
| ID-G7 | multiple testing: z_B(9, .05) 2.7729212946, z_B(15, .05) 2.9351994689, z_B(15, .01) 3.4029328354, z_B(45, .05) 3.2607674884; power m 15, α .05: δ 2 / 3 / 4 / 5 → 0.1748431564 / 0.5258335922 / 0.8565168976 / 0.9805290612; the 20 p-value example → BH 14, Bonferroni 2, Holm 2 rejections, BH-adjusted 0.002, 0.008, 0.0168, … | oracle | rtol 1e-10; exact counts |
| ID-G8 | planted size / power (15 buckets, 9 null, n 500, seed 2026; `identify(..., cov="classical")`; reference law normal: FWER 1 − (1 − .05/15)^9 = 0.02961, the t(n − k) value ≈ 0.0308 lies inside the band): MC observed 0.0335 at 2000 reps, SE 0.0038; power at δ 4 vs 0.8565 (normal reference) | MC | `assert_mc_within` with z_B bands at 2000 reps (`slow`); non-slow twin 200 reps with a documented weak band (FWER ≤ 0.05 + z_B·SE, power ≥ 0.8565 − z_B·SE) to stay under 5 s (≈ 0.6 ms per HAC OLS measured) |
| ID-G9 | Heston world (ρ < 0): runs, labels, shapes; results recorded "as found" (no numeric assertion) | smoke | — |
| ID-G10 | labels (ID8 field maps: observed, synthetic BS / Heston, PairSet Greeks "Q" vs moves), units, S6 approximation labels; input policy (D-inf, bools, unsorted ts raises naming ts, unknown price_type raises) | rules | exact |

---

## 8. Greeks labs: `greeks.regimes`, shadow surfaces, G1–G4 (B7; gate G7)
Sources: SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §3.2, §3.5.3, §3.6, §4.2, §4.5 (G1–G4), §10.5; catalog GV.C04 (rendering
acceptance), GV.C05, GV.C08 (surfaces); Phase 6 contract §9.3, §14; ERRATA GV-01 … GV-05, GV-08, GV-16, GV-17,
GV-30, GV-34.

### 8.1 API
```python
# greeks/regimes.py [N]  ([HEUR] labelled)
FLIP_BASES = ("mean_vs_sd", "sd_vs_sd")
def sigma_sigma_from_d(d, *, sessions_per_year=SESSIONS_PER_YEAR, conventions=ConventionSet())   # R1 (vol pts/session -> annual)
def flip_ratio(gamma, vega, S, sigma, *, sigma_sigma, dt, basis="mean_vs_sd")    # R1: 1/2|G|S^2 sigma^2 dt /
                                                                                 # (|nu| sigma_sigma sqrt dt) (x sqrt2 for sd_vs_sd);
                                                                                 # nu == 0 -> NaN
def flip_tau(sigma, *, sigma_sigma, dt, basis="mean_vs_sd")                      # R1: sigma sqrt(dt)/(2 sigma_sigma) (years)
@dataclass(frozen=True, kw_only=True, eq=False)
class RegimeMap: ...        # S_grid, y_grid (sessions), R (n_y, n_S), flip_line, dominance, basis, measures, units
def regime_map(S_grid, K, r, sigma, q=0.0, right="call", *, sessions_grid, d, quantity=1.0, multiplier=1.0,
               basis="mean_vs_sd", sessions_per_year=SESSIONS_PER_YEAR) -> RegimeMap
#   no T argument: the sessions axis (remaining sessions to expiry, tau = sessions/sessions_per_year) replaces it;
#   (S, K, r, sigma, q, right) keep the frozen relative order with the T slot removed (deviation (18))
@dataclass(frozen=True, kw_only=True, eq=False)
class RegimeTimeline: ...   # sessions, |volga|, |vanna|, |charm| (display), normalized curves, argmax sessions,
                            # dominant per session, floor, range, narrative_supported (bool, reported only)
def regime_timeline(S, K, r, sigma, q=0.0, right="call", *, sessions, floor_sessions=1.0, band=None,
                    quantity=1.0, multiplier=1.0, conventions=ConventionSet()) -> RegimeTimeline
#   same T-less frozen order as regime_map (r required, before sigma); pinned in infra/test_p8_contract.py

# greeks/surfaces.py [X append-only: two new functions; existing functions untouched]
SHADOW_FIELDS = ("delta_shadow", "gamma_shadow")
def option_shadow_surface(S_grid, K, T, r, sigma, q=0.0, right="call", *, spot_vol_beta, y_axis="tau", y_grid,
                          quantity=1.0, multiplier=1.0, fields=SHADOW_FIELDS, kind="display",
                          conventions=ConventionSet(), tau_min_minutes=TAU_MIN_MINUTES_DEFAULT,
                          sessions_per_year=SESSIONS_PER_YEAR) -> Mapping[str, GreekSurface]
def book_shadow_surface(book, snapshot, *, spot_vol_beta, spot_grid, y_axis, y_grid, fields=SHADOW_FIELDS,
                        kind="display", conventions=ConventionSet(), policy=None,
                        tau_min_minutes=TAU_MIN_MINUTES_DEFAULT, seed=DEFAULT_SEED,
                        sessions_per_year=SESSIONS_PER_YEAR) -> Mapping[str, GreekSurface]
#   per cell greeks.shadow.shadow_greeks (imported inside the function); spot_vol_beta float | SpotVolBeta |
#   SkewBeta (rule recorded); one underlying (book with two raises naming book); display via units.to_display on a
#   GreekVector carrying the shadow delta / gamma; measures (greeks measure, beta label); sticky-strike vol_move
```
`viz/greeks.py` (prefix `gk_`): `gk_atlas_data` (G1: every GreekVector field through order 3 vs S/K for τ ∈ {60, 20,
5, 1} sessions, units from `GREEK_UNITS`, badge "Q"), `gk_helvia_data` (G2: volga, vanna_futures, charm_futures from
`option_surface(y_axis="sessions", kind="display")`; flip plane at τ* (default 4 sessions); flow-sign colouring;
conventions and U6 note; any Book / structure through `book_surface` / `structure_surface`; (S × σ) panels with
`y_axis="sigma"`), `gk_flip_map_data` (G3), `gk_timeline_data` (G4), `gk_shadow_data`, with `plot_gk_*`.
`notebooks/greeks_labs.py` → `docs/figures/greeks/`.

### 8.2 Acceptance (tests/regimes/: test_flip.py, test_regime_map.py, test_regime_timeline.py, test_regimes_input_policy.py; tests/greeks/: test_shadow_surface.py, test_shadow_surface_book.py; tests/viz/: test_greeks_plot_data.py, test_greeks_figures.py, test_greeks_labs_notebook.py)
| id | check | golden | tolerance |
|---|---|---|---|
| GR-G1 | flip σ .18, Δt 1/252: d 1 → τ* 9.000000 sessions (sd-vs-sd 12.727922); d 2.25 → 4.000000 (5.656854); d 3 → 3.000000 (4.242641); d for 4 sessions 2.25 / 3.181981; σ_σ(d 2.25) 0.357176 | oracle | rtol 1e-12 |
| GR-G2 | strike independence on the Helvia S grid: R(2 s) 2, R(4 s) 1, R(10 s) 0.4 | oracle | 1e-15 abs |
| GR-G3 | multi-leg at 4 s, d 2.25: 7400 / 7600 spread flat σ .18 → 1.000000 at every S (GV-04(c) clarification); per-leg σ .20 / .16 → 0.857351 / 0.492777 / 1.830299 / 1.246720 at S 7300 / 7450 / 7550 / 7700; calendar 7500 (4 vs 24 s) → 0.076589 / 0.374777 / 0.375206 / 0.086492 | oracle | rtol 1e-9 |
| GR-G4 | G4 fixed spot (K 7500, σ .18, q −1000, sessions geomspace(.1, 252, 20001)): argmax S/K .95 volga 20.3963, vanna 21.5879, charm 6.8588; S/K 1.05 18.4579 / 17.6659 / 6.1369; band-max charm at the floor; `narrative_supported` False reported (GV-34) | oracle | exact grid index; values rtol 1e-9 |
| GR-G5 | G2 Helvia (q −1000, m_o 100, m_f 50, A 252, K 7500, σ .18, r = b = 0, S linspace(7200, 7800, 241), sessions geomspace(1, 60, 120)): volga min −22390.317252 at S 7800, 11.9085 sessions; vanna_futures [−28.005126, 26.580640]; charm_futures at 1 session [−239.225763, 244.715616]; flow per +1 vp at 5 sessions +20.2069 (S 7200), −20.2615 (S 7800) | oracle (`_p6_oracle.greeks_ladder`) | rtol 1e-9 |
| GR-G6 | G1 atlas render and G2 render each < 10 s (G2 observed 1.35 s; spec Phase 1 acceptance applies to G1 and G2) | guard | `performance`, best of two |
| GR-G7 | G1 ATM S = K = 100, σ .18, r = b = 0, n 20: V 2.02278986423, Δ 0.510113949321, Γ 0.0786471951381, ν 11.2353135912, Θ −12.7408456124, vanna 0.0561765679558, volga −0.0401261199684, charm −0.0637042280619, veta −70.7369726042, speed −0.00117970792707, zomma −0.437209744718, color 0.49579585051, ultima −0.222779581142; n 60 row and the S/K .9, r .04, b .03 row (Appendix A); **every `GreekVector` field** in the atlas, including rho (q fixed, GV-02), extras `rho_b` = −τV (b fixed, GV-02), epsilon and dual delta, against `_p8_oracle.greeks` (values recomputed in-test, not printed here); ultima against the GV-16 closed form; ν = ΓS²στ and call / put equality at b = r per panel | oracle | rtol 1e-10 |
| GR-G8 | shadow surfaces (s −0.8, Helvia grid): Γ_sh/Γ ∈ [0.635475, 1.378443], no negative cells; s −2 → [0.211026, 2.060051]; closed-form ratio 1 − 2s d2√τ + s²τ d1 d2 (b = r = 0) | oracle | rtol 1e-12 |
| GR-G9 | shadow cells (call, K 7500, σ .18, τ = n/252, s −0.8): S 7500, n 5 → Γ 2.097764187074e-3, Γ_sh 2.091766293960e-3, Δ 0.505057381019, Δ_sh 0.460105291296, position gamma_units −209.176629; S 7350, n 20 → Γ_sh 8.157360044896e-4, Δ_sh 0.270688461190; S 7650, n 1 → Γ_sh 1.172534484306e-3, Δ_sh 0.955789406604; P6 G8 goldens reproduced | oracle | rtol 1e-12 |
| GR-G10 | linear aggregation: book shadow = Σ N_i shadow(g_i) (one underlying, one β); shadow field without β raises naming spot_vol_beta; a duck-typed β object lacking `.rule` or `.measures`, or with an empty rule string, raises ValueError naming spot_vol_beta; a real `SkewBeta` (built by `vol.surface.skew_spot_vol_beta` in the test) gives beta and shadow-field labels carrying `"Q-model:smile_dynamics:<rule>"` (never `"P"`), `beta_source` and `rule` recorded; a float β gives `"P"`; mixed labels | identity | rtol 1e-12; labels exact |
| GR-G11 | long-option Γ_sh < 0 band (s −0.8, σ .18): ln(S/K) ∈ (−0.267882, −0.182118) at τ .25; (−0.311905, −0.138095) at τ 1; (−0.350019, −0.099981) at τ 2 | oracle | 1e-6 on the band edges |
| GR-G12 | input policy: R1 for flip kernels; D-inf; bools; unknown basis raises; frozen signatures of `option_surface` / `book_surface` / `structure_surface` (inspect); `regime_map` / `regime_timeline` signatures as in §8.1 | rules | exact |

---

## 9. Track D graph, D5 and Track V figures (B8; gate G8)
Sources: SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §3.8, §3.9, §3.10, §4.1, §4.3, §4.5 (D5, V1–V4), §6 A10, §8 Phase 4;
catalog GV.C16; plan §4 P8 (D5 from P6 DL9); ERRATA GV-07, GV-13, GV-15, GV-21, GV-23 … GV-26, GV-31, GV-32, GV-33.

### 9.1 API
```python
# distributions/catalog.py
@dataclass(frozen=True, kw_only=True)
class NodeSpec: ...          # name, kind ("continuous"|"discrete"), scipy_name, parameter convention, support,
                             # track_d_role (spec §3.8 table), notes
NODES: Mapping[str, NodeSpec]          # exactly the 21 names of GV-13
def node(name) -> NodeSpec
# distributions/relationships.py
EDGE_TYPES = ("transform", "special", "limit", "closure")
@dataclass(frozen=True, kw_only=True)
class EdgeSpec: ...          # id (1..44 as in spec §4.1), source, target, type, statement, parameters, convention_note
EDGES: tuple[EdgeSpec, ...]
@dataclass(frozen=True, kw_only=True, eq=False)
class RelationshipGraph: ... # nodes, edges, degree, type_counts; edges_of(name)
def relationship_graph() -> RelationshipGraph
# distributions/sampling.py
def sample_node(name, params, n, *, seed=DEFAULT_SEED) -> np.ndarray
@dataclass(frozen=True, kw_only=True, eq=False)
class EdgeVerdict: ...       # edge_id, method ("ks"|"exact_pmf"|"exact_limit"), statistic, p_value, distances (k),
                             # passed, alpha, m_bonferroni (28), sub_verdicts (tuple; edge 26: 26a, 26b), seed,
                             # diagnostics
def verify_edge(edge_id, *, n=100_000, seed=DEFAULT_SEED, alpha=1e-3, ks=(10, 100, 1000)) -> EdgeVerdict
def verify_graph(*, n=100_000, seed=DEFAULT_SEED, alpha=1e-3) -> tuple[EdgeVerdict, ...]   # independent child seeds
```
`viz/dgraph.py` (prefix `dg_`): `dg_graph_data` (fixed layout, solid transform / special, dashed limit, loops closure,
role colours, verdicts, footer with the edge-39 convention note), `dg_d5_data` (CRR / LR error vs n with the envelope,
odd / even oscillation, LR order 2; companion edge-11 exact KS panel), `plot_dg_*`. `viz/volforecast.py` (prefix
`vf_`): `vf_paths_data` (V1), `vf_term_structure_data` (V2), `vf_nic_data` (V3), `vf_forecast_value_data` (V4), with
`plot_vf_*`. **GREEKS Phase 4 "cause → effect" dashboards** (spec §8 Phase 4; static matplotlib composites, no new
computation): `dg_dashboard_data(...) -> DgDashboardData` composes the P6 D1–D4 builders
(`viz.distributions.law_*`, imported inside the function), `dg_d5_data` and `dg_graph_data` into one cause (law /
edge) → effect (density, price difference, smile, Greek profile, convergence) panel set; `vf_dashboard_data(...) ->
VfDashboardData` composes V1–V4 (model → paths → term structure → news impact → forecast value). Each panel keeps its
builder's label and units (`measures` per panel), with a source / assumption footer; `plot_dg_dashboard`,
`plot_vf_dashboard`. Notebooks `notebooks/relationship_graph.py` → `docs/figures/distributions/` and
`notebooks/volforecast_figures.py` → `docs/figures/volforecast/` (the P6 notebooks are not edited; P8 files carry
the `dg_` / `vf_` filename prefix, FG2).

### 9.2 Acceptance (tests/dgraph/: test_catalog.py, test_relationships.py, test_sampling.py, test_a10_continuous.py, test_a10_discrete.py, test_a10_limits.py, test_edge39.py, test_dgraph_input_policy.py; tests/viz/: test_dgraph_plot_data.py, test_dgraph_figures.py, test_dgraph_dashboard.py, test_relationship_graph_notebook.py, test_volforecast_plot_data.py, test_volforecast_figures.py, test_volforecast_dashboard.py, test_volforecast_figures_notebook.py)
| id | check | golden | tolerance |
|---|---|---|---|
| DG-G1 | 21 nodes, 44 edges; type counts 17 / 10 / 10 / 7; degree Exponential 12, Normal 10, ChiSquared 8 | spec table | exact |
| DG-G2 | 27 continuous edges / 28 KS statements (edge 26 has two) at seed 20261129, n 1e5 (`slow`; non-slow n 2e4 on 5 edges); raw p and D recorded per statement (the readers' run had lowest p 0.0156 at edge 43: documentation, not pinned) | fixed seed, numpy-Generator draws only | each statement p > 1e-3/28 (Bonferroni, m = 28), on both venvs |
| DG-G3 | discrete edges 1, 2, 3, 5, 9, 10, 12 by exact pmf / convolution (edge 2 with the trials / failures shift) | exact | ≤ 1e-14 |
| DG-G4 | limit distances (k 10 / 100 / 1000): edge 4 1.183307e-1 / 1.092625e-2 / 1.083675e-3; 6 1.503845e-1 / 2.298202e-2 / 2.507801e-3; 7 1.368337e-2 / 1.327420e-3 / 1.323460e-4 (N = 100, 1000, 10000); 8 3.019621e-2 / 2.734139e-3 / 2.709416e-4; 11 1.230469e-1 / 3.979462e-2 / 1.261251e-2; 13 8.303975e-2 / 2.656220e-2 / 8.409367e-3; 20 6.749932e-3 / 6.868902e-4 / 6.881001e-5; 21 4.211382e-2 / 1.330018e-2 / 4.205288e-3; 24 1.554215e-2 / 1.579645e-3 / 1.582036e-4; 29 6.646086e-2 / 7.317416e-3 / 7.393943e-4; strictly decreasing; last-two ratios ≈ √10 (11, 13, 21) or ≈ 10 (others) | oracle | discrete-discrete rtol 1e-10; continuous (fine-grid sup) rtol 1e-4 |
| DG-G5 | edge 39 (GV-31): corrected form passes at λ 2; printed form at λ 2 gives D within 0.01 of 0.47247 (exact 0.4724703) and is recorded as failing | oracle | as stated |
| DG-G6 | D5: BS(100, 100, 1, .05, 0, .2) 10.450583572185565; CRR n 25 10.520965623984, 50 10.410691540733, 100 10.430611662249, 101 10.467954674844, 200 10.440591259860, 400 10.445585841281, 800 10.448084314878, 1600 10.449333845782; even-n n·err → −1.9996 at 1600; LR 101 err −3.423562e-05, 401 −2.197550e-06; dlab `binomial.price` matches at n 100 / 101 / 400 and LR 101 / 401 | own CRR oracle | rtol 1e-10 |
| DG-G7 | D5 order (GV-33): OTM (100, 110, .5, .03, .01, .25) BS 3.723010045183269; envelope 2.908325e-2, 1.450682e-2, 8.194120e-3, 4.220683e-3 (N 50 … 400); ATM envelope × N 1.9946, 1.9972, 1.9985, 1.9991 | oracle | envelope slope ∈ [−1.15, −0.85]; LR slope ∈ [−2.15, −1.85] |
| DG-G8 | edge 11 exact KS (no continuity correction): p .5 → 0.1230468750, 0.0397946187, 0.0126125091 (n 10 / 100 / 1000); p .3 → 0.1496107184, 0.0491236008, 0.0155935198 | oracle | rtol 1e-9 |
| DG-G9 | V2 GARCH(ω 1e-6, α .08, β .90), v1 2e-4: σ̄² 5e-5 (ann 0.1122497216), half-life 34.309618 sessions; E σ²_{t+5} 1.88355224e-4, +22 1.481383718480e-4, +63 9.286550573623e-5, +252 5.094153454265e-5; EWMA λ .94 weights 0.06, 0.0564, 0.053016, 0.04983504, 0.04684494; Σ100 = 0.997945125229; effective window 16.666667 (λ .97: 33.333333) | closed form | rtol 1e-12 |
| DG-G10 | V3 GJR(1e-6, .03, .09, .90), κ⁻ ½ (GV-07): σ̄² 4e-5; NIC(−.02) 8.5e-5, (−.01) 4.9e-5, (0) 3.7e-5, (.01) 4.0e-5, (.02) 4.9e-5; slope ratio 4 | closed form | rtol 1e-12 |
| DG-G11 | V4 (n 22, T_cal 30/365, S = K = 100, r .04, q .01): GARCH TV 3.791219779448e-3 → σ_BS 0.2147708251, call 2.5759741005 (A-annualized 0.2083907371 → 2.5032463945 is the wrong route); EWMA 2e-4 → 0.2313727152, 2.7652276472; constant .18²/252 → 0.1855108776, 2.2424530823 (GV-23 / GV-15) | oracle | rtol 1e-10 |
| DG-G12 | figures smoke; graph data 21 / 44 with footer; V1–V4 labels "P-forecast:<model>"; dashboards: each panel's arrays equal its component builder's (wiring) and keep its labels / units; P8 figure filenames start with `dg_` / `vf_` and differ from the P6 notebooks' filenames | smoke / wiring | wiring exact |
| DG-G13 | imports: distributions new modules import no volforecast / econometrics / roughvol (any level) | AST | exact |

---

## 10. HP.C15 P-scenario / VaR pipeline and HP Phase 4 templates (B9; gate G9)
Sources: SPEC_heston_pq_box_rates §3.8, §5, §8 Phase 4; catalog HP.C15; plan §4 P8 (from P6 deviation 25), §5.3;
conventions §7; Phase 6 contract §15 #15; ERRATA HP-21, HP-28, GP-09, GP-16, GP-24, DO-17, GV-07, RV-17, RV-22.

### 10.1 API (`exposure/p_scenarios.py` [N]; appended to the exposure import order at G10)
```python
DRIFT_CONVENTIONS = ("log_return_per_session", "simple_per_session", "continuous_annual")
@dataclass(frozen=True, kw_only=True, eq=False)
class PShockSample: ...     # underlying, spot_shocks (n,) relative, v_T (n,) or None, distribution_measure (P label),
                            # model_id, horizon_sessions, horizon_years, drift, drift_convention, seed, point_in_time,
                            # lookahead, reason, n_paths, n_invalid, diagnostics
def shocks_from_garch(sim, *, underlying, horizon_sessions, horizon_years, fit=None) -> PShockSample
#   ds = expm1(sum of the first h session log returns); VR3 checks (point_in_time only with fit= and matching
#   model / params / sigma2_0, burn 0, start "given"); spec max lag <= 1 else raises naming sim; h > simulated
#   sessions raises naming horizon_sessions
def shocks_from_rfsv(paths, *, underlying, horizon_sessions, horizon_years) -> PShockSample
#   prices required (None raises naming paths); ds = prices[:, h*spd]/prices[:, 0] - 1; NaN paths counted; leverage
#   absent (spot / vol independent) documented; h*spd beyond the simulated length raises naming horizon_sessions;
#   always point_in_time=False, reason "non_markov_no_history" (VR3b)
def shocks_from_heston(paths, *, underlying, S0, horizon_sessions, horizon_years) -> PShockSample
#   paths.measure must be "P" (Q raises naming paths); S0 required (HestonPaths does not record it); when paths.S
#   is not None, S0 must equal S[:, 0] at rtol 1e-15 (else raises naming S0); |horizon_years - paths.times[-1]| >
#   1e-12*max(1, T) raises naming horizon_years; ds = S_T/S0 - 1; v_T carried for reporting only (VR5);
#   horizon_sessions recorded (not converted); point_in_time=False, reason "origin_state_unverified" (P8 cannot check
#   that v0 is the as-of state)
def var_es(pnl, *, alpha=(0.01, 0.025), on_nan="exclude") -> Mapping[str, Any]   # VR6 estimators, per alpha
@dataclass(frozen=True, kw_only=True, eq=False)
class VaRResult: ...        # alpha, var, es, var_ci, es_se, n_scenarios, n_invalid, distribution_measure,
                            # pricing_measures, measures, method, taylor_levels, var_taylor {"A": .., "B": ..}
                            # (per alpha; A = delta + theta dt, B = delta + gamma + theta dt), es_taylor (same keys),
                            # taylor_error, horizon_sessions, horizon_years, drift, drift_convention, financing,
                            # financing_component, transaction_costs 0.0, seed, point_in_time, lookahead, units,
                            # diagnostics; to_record()
def var_report(book, snapshot, sample, *, financing, alpha=(0.01, 0.025), method="full", taylor_levels=("A", "B"),
               policy=None, ci_level=0.95, on_nan="exclude") -> VaRResult
#   one exposure.scenarios.revalue_scenarios(book, snapshot, spot_shocks=sample.spot_shocks, vol_shocks=<zero>,
#   horizon=sample.horizon_years, shock_source=sample.distribution_measure, taylor_level=L) call per requested level
#   L in taylor_levels (subset of ("A", "B"); () = full revaluation only); full P&L from the first call; var_taylor[L]
#   from that call's `taylor` field (ScenarioResult has one Taylor total per call, no per-term breakdown, so no
#   delta-only VaR is reported). A book with any non-"bs_iv" vol-basis row (Heston "model:heston:sqrt_v0" etc.)
#   raises ValueError naming book (VR5; joint (S, v) Heston revaluation Deferred); sample.v_T is ignored with a
#   diagnostics note
```
`viz/risk.py` (prefix `risk_`): `risk_var_fan_data` (P&L distribution, VaR / ES markers, Taylor vs full),
`risk_vrp_history_data(rows)` (HP Phase 4 VRP-history template over `volforecast.vrp.vrp_rows` on synthetic data;
volforecast imported inside the function), with `plot_risk_*`. The box-deviation-by-tenor template is P7's
`viz.calibration.cal_box_curve_data` (closure in TRACEABILITY only). `notebooks/risk_lab.py` → `docs/figures/risk/`.

### 10.2 Acceptance (tests/risk/: test_shock_adapters.py, test_garch_conditioning.py, test_rfsv_heston_shocks.py, test_var_es_estimators.py, test_var_report_bs.py, test_var_labels.py, test_var_pit.py, test_var_financing.py, test_var_input_policy.py; tests/viz/: test_risk_plot_data.py, test_risk_lab_notebook.py)
| id | check | golden | tolerance |
|---|---|---|---|
| VR-G1 | estimator conventions (pnl = arange(−50, 50)): α .025 VaR 48, ES 49.2; α .01 50, 50; α .05 46, 48 (numpy linear would give 47.525) | exact | exact |
| VR-G2 | GARCH h = 1 (μ 3e-4, σ²_next 1.5e-4, S 100, 100 shares): 99% log-return quantile −0.028191826278, equity VaR 277.9814495047, ES 318.1764431527; 97.5% 234.2581220004 / 279.2603999238; sample within the band | exact + MC | identities rtol 1e-10; MC F(VaR̂) ∈ α ± 4√(α(1−α)/n) |
| VR-G3 | long 1 BS call (K 100, T .25, r .03, q 0, IV .2 sticky, horizon 1/365): base 4.3576193335, Δ 0.5497382248, Γ 0.0395837687, Θ −9.4352398334/yr; 99%: S_q 97.2201855050, VaR full 1.3972965031, level A (delta+theta) 1.5540202580, level B (delta-gamma-theta) 1.4010810718, ES full 1.5668278397; 97.5%: full 1.2024287132, A 1.3136564136, B 1.2050447516, ES 1.3995389397 (delta-only 1.5281702859 / 1.2878064414: oracle documentation only, not a library output) | exact quantile mapping | deterministic mapping identity rtol 1e-12; \|B − full\| ≤ 5e-3 (observed 3.8e-3) and < \|A − full\| (0.157); MC band as VR-G2 |
| VR-G4 | GARCH 10 sessions (ω 2e-6, α .08, β .90, μ 3e-4, σ²_1 1.5e-4): E R_10 3.0e-3, Var R_10 1.457317982781e-3; reference VaR99 858.25, ES99 1013.29, VaR97.5 702.96, ES97.5 867.09; normal shortcut 822.30 / 693.03 (understates by ≈ 4%) | closed form + oracle MC | mean / var within z_B·SE; VaR via the F-band against the oracle sample (`slow` for 2e5 paths; non-slow 2e4) |
| VR-G5 | conditioning (VR3): no `fit=` → point_in_time False, "origin_state_unverified"; burn > 0 or unconditional start → False, "burn_in_start"; with `fit=`: σ²_0 ≠ fit.sigma2_next, another model id or other params (rtol 1e-15) raise naming sim; full match → True; fit lookahead propagates; p, o, q > 1 raises naming sim; horizon_sessions beyond the simulation raises; path 0 independent of n_paths; seed replay bitwise | rules | exact |
| VR-G6 | RFSV spd 1, one session (X0 ln .0125, simple drift 3e-4): 99% VaR 287.7934842551, ES 330.1517775432; 97.5% 241.9954980675 / 289.2253490252; prices None raises; point_in_time always False with "non_markov_no_history" (VR3b); horizon beyond the simulated length raises naming horizon_sessions | exact + MC | binomial band |
| VR-G7 | Heston P (κ_P 3, θ_P .03, v0 .04): E^P[v_h] 0.039881658194 (h 1/252), 0.038877655252 (10/252), 0.039918145070 (1/365) on the sample's v_T; Q-labelled paths raise naming paths; S0 required, S0 ≠ S[:, 0] (store="full") raises naming S0; \|horizon_years − times[−1]\| > 1e-12 raises naming horizon_years; a Heston sample on a BS-IV book runs (spot shocks only, "v_T_not_used" note); **a book with a Heston-basis row raises naming book (VR5)** | closed form + MC | z_B·SE + 2% Euler budget; rules exact |
| VR-G8 | labels (VR2): distribution P label and pricing measures recorded; deterministic / Q source raises; `validate_measure` on all | rules | exact |
| VR-G9 | drift / horizon (VR4): missing horizon_years raises; a fit with `lookahead="full_sample"` propagates point_in_time False | rules | exact |
| VR-G10 | financing (VR7): "premium" component = −base·(e^{r h} − 1) (exact); "none" flagged | identity | rtol 1e-12 |
| VR-G11 | NaN policy: excluded and counted vs propagate; a book on a second underlying raises naming book | rules | exact |
| VR-G12 | VRP template (HP Phase 4 "render from persisted tables without touching model code"): `risk_vrp_history_data(rows)` accepts the `vrp_rows` result **or** a list of plain JSON-loaded dicts with the same field names and labels; data arrays = `vrp_rows` fields (wiring) and equal after a `json.dumps` / `json.loads` round trip of the rows (built from the fields with their labels); no model import on the dict route | wiring | exact |

---

## 11. Lead integration tests (gate G10)
- **`tests/infra/test_p8_imports.py`.** Fresh-interpreter import of `dlab.meanvar`, `dlab.bachelier`,
  `dlab.models.bachelier`, `dlab.statarb.factors`, `dlab.statarb.cointegration`, `dlab.greeks.regimes`,
  `dlab.attribution.identification`, `dlab.distributions.relationships`, `dlab.exposure.p_scenarios`, each first;
  `import dlab` loads `meanvar` and `bachelier` and never `dlab.viz`, matplotlib, pandas or cvxpy. The §1.3
  import-graph rules. No package re-exports a function under one of its own submodule names; `models/bachelier.price`
  and `price_forward` stay namespaced (never in a package `__all__`). The P3–P7 pins stay green (G0 stubs and the
  §13.1 targeted edits, including the two `test_p7_imports.py` tail pins re-written at G10: recalibration names a
  contiguous block followed by an `ATTRIBUTION_P8` block, `recalibration` imported before `panel`,
  `identification`, `synthetic`; `order[i + 3: i + 5] == ("meanvar", "bachelier")` then `"Option"`). viz names unique
  and prefixed (FG1).
- **`tests/infra/test_p8_labels.py`.** Smoke run of every new result type: valid `measure` xor `measures`; units for
  every numeric field; `measures` keys name fields; `eq=False` on result types; every `to_record()` JSON-serializable
  with a valid label; the graph objects' `measure=None` exemption by name only.
- **`tests/infra/test_p8_contract.py`.** The exit test, from this contract's text: R1 / D-inf (no named exemption) /
  bools / R3 for the §0.5 R1 scope and every seeded function; unchanged signatures (inspect) of `heston.price`,
  `heston.price_grid`, `vol.implied_vol`, `api.price`, `option_surface`, `book_surface`, `structure_surface`,
  `statarb.ols_hedge_ratio`, `statarb.rolling_ols`, `statarb.half_life`, `econometrics.ols`,
  `econometrics.rolling_ols`, `garch.simulate`, `exposure.revalue_scenarios`, `paths.simulate_paths`; the Appendix A
  goldens re-asserted from `_p8_oracle`; the point-in-time checks (statarb rolling perturbation, identification
  deciles, VaR conditioning incl. VR3 / VR3b); the new signatures of §8.1 (`regime_map`, `regime_timeline`) and
  §10.1 (`shocks_from_heston` with `S0`, `horizon_sessions`; `var_report` with `taylor_levels`); the VR5 Heston-row
  refusal; the MK-25 rule (an AST check that `frontier.py` never calls the target-equality solver
  at max μ); the Q-label refusals (meanvar, VaR shock source, Heston P paths); the BA9 `market.sigma` refusal.
- **`tests/infra/test_p8_test_hygiene.py`** (R5-07 carried): covers `tests/{bachelier,meanvar,identification,regimes,
  dgraph,risk}/`, the P8 files in `tests/{heston,statarb,greeks,viz,econometrics}/` and `tests/infra/test_p8_*.py`.
- **Full suite** on both venvs with `-W error::RuntimeWarning`, then `tools/trace_check.py`. No `tests/infra` failure
  caused by a landed file is expected from G0 to G10; a transient failure from a builder's in-progress file in an
  on-disk-scanned package is a working-rule breach (§13.4), reported, not "fixed" by another builder.

## 12. Lead close-out (gate G10): exports, docs, deviations, closures

### 12.1 Exports
- `meanvar/__init__`: submodules plus `MeanVarInputs, PortfolioStats, FrontierPoint, FrontierResult, AnalyticFrontier,
  TwoAssetResult, GeometryResult, STATUSES, annualize, portfolio_stats, segment_variance, solve_target,
  kkt_residuals, exact_frontier, gmv, efficient_frontier, unconstrained_frontier, two_asset, three_asset`.
- `bachelier/__init__`: submodules plus `AtmResult, atm_quantities, prime_value, PrimeQuote, prime, prime_series,
  CallOfMoreResult, call_of_more, touch_prob, fp_density, fp_cdf, fp_mode, fp_median, fp_mean, truncated_mean,
  relative_median, absorbed_density, no_touch_mass, FirstPassageResult, first_passage, TakeProfitResult, take_profit,
  sigma_n_hat, k_hat, normality_ratio, sigma_n_from_k, k_from_sigma_n, carry_per_day, true_price,
  directional_probability, buyer_advantage, normal_from_lognormal, lognormal_from_normal, reproduce_1900,
  hedging_illustration`.
- `models/__init__`: `bachelier` (module name; G0). `vol/__init__`: appends `implied_normal_vol, NORMAL_REASON_CODES`
  (edit of `EXPORTS["vol"]` in `infra/test_p7_imports.py`).
- `statarb/__init__`: appends `corr_pca, CorrPCA, marchenko_pastur_edges, marchenko_pastur_pdf, n_factors,
  FactorCount, eigenportfolios, Eigenportfolios, factor_returns, align_eigenvectors, Alignment, factor_residuals,
  FactorResiduals, ou_from_ar1, OUFit, rolling_s_score, RollingSScore, rolling_eigenportfolio_returns, band_signals,
  BandSignals, cointegration_gate, GateResult, marchenko_pastur_atom` (never a `FACTORS` name).
- `econometrics/__init__`: appends `ols_multi, MultiOLS` (edit of the P6 `EXPORTS["econometrics"]` pin).
- `greeks/__init__`: appends `regimes, flip_ratio, flip_tau, sigma_sigma_from_d, regime_map, RegimeMap,
  regime_timeline, RegimeTimeline, option_shadow_surface, book_shadow_surface` (edit of the P6 `GREEKS_P2 + GREEKS_P6`
  exact pin to append a `GREEKS_P8` tuple).
- `distributions/__init__`: appends `NodeSpec, NODES, node, EdgeSpec, EDGES, EDGE_TYPES, RelationshipGraph,
  relationship_graph, sample_node, EdgeVerdict, verify_edge, verify_graph` (P6 `EXPORTS["distributions"]` pin edit).
- `attribution/__init__`: imports `panel, identification, synthetic` after `recalibration` and appends `AttributionPanel,
  PairSet, build_pairs, IdentificationReport, identify, adjust_pvalues, bonferroni_power, MULTIPLE_TESTING,
  simulate_bs_world, simulate_linear_spot_vol_world, simulate_heston_world, planted_exposure_panel` (P3 `INIT_ORDER`
  edit).
- `exposure/__init__`: imports `p_scenarios` after `scenarios`; appends `PShockSample, shocks_from_garch,
  shocks_from_rfsv, shocks_from_heston, var_es, VaRResult, var_report, DRIFT_CONVENTIONS` (P3 `INIT_ORDER` edit).
- `dlab/__init__`: `from . import meanvar, bachelier` after `calibration, rates`; `__all__` appends them in that order
  (right after "rates", before "Option"; re-read at G0); the lead re-writes
  `infra/test_p7_imports.py::test_dlab_exports_calibration_and_rates_after_roughvol` and
  `::test_attribution_appends_the_recalibration_names_and_imports_it_last` in the same G10 commit (§11). `viz/__init__` `_EXPORTS` gains every prefixed name of
  `viz/{bachelier,meanvar,heston93,mc_lab,statarb,identification,greeks,dgraph,volforecast,risk}.py`.
  `infra/test_repo_hygiene.py` facade list gains `meanvar`, `bachelier`.

### 12.2 Docs
- **`CHANGELOG.md` v0.9.0.** New packages and modules; behaviour changes: `statarb.ols_hedge_ratio` /
  `rolling_ols` delegate to econometrics (≤ 1e-12 relative drift; NaN / inf now raise), `statarb.half_life` fixed for
  b_AR ≤ 0, `api.price` gains `model="bachelier"`, `vol` gains `implied_normal_vol`; unchanged and pinned:
  `heston.price`, `price_grid`, `implied_vol`, `option_surface`; ERRATA additions and counts; known limitations
  (sticky-strike VaR without vol shocks; single-underlying VaR; RFSV without leverage; GARCH conditioning for lag-1
  orders only; AL presets unverified; MP plain edge false positives; short-window κ bias; Bachelier ATM gamma
  singularity; normal IV low-vega region; Heston-world identification not asserted; G4 narrative not reproduced;
  SLSQP endpoint handled analytically; active-set oracle N ≤ 12; Heston rows refused in VaR; RFSV VaR samples never
  point-in-time; GARCH VaR point-in-time only with `fit=`; `half_life` +inf kept for b_AR ≥ 1); behaviour change
  "constant x into `ols_hedge_ratio` now raises"; owner questions §15.
- **`IMPLEMENTATION_PLAN.md`.** Tracker row 8 complete (version, counts on both numpy) and **the plan marked complete**;
  §7 rows annotated with the adopted defaults. **P8 deviations:** (1) Bachelier spec §5 `price(option, mkt, *,
  discounted)` replaced by `price_forward` + `price` (BA1); (2) the research package is `dlab.bachelier` and its
  estimator module is `estimation` (not `calibration`, to avoid the package collision); (3) api route K > 0, S ≥ 0 and
  `Market.sigma` refused (BA9); (4) meanvar on numpy arrays (no pandas types), plots in `viz/meanvar.py`; (5) the
  frontier endpoint is analytic (MK-25) and corners are localized exactly, not by D5 bisection; (6) no shrinkage
  (MK.C04 Deferred); (7) the Heston-93 utilities appended to `models/heston.py` with no public `cf()`; (8) statarb OLS
  moved with documented ≤ 1e-12 drift (not bit-identical); `econometrics.ols_multi` added; (9) AL specifics as
  unverified presets; (10) shadow surfaces as new functions, not keywords on the frozen surface functions; (11) D5 and
  the graph in `viz/dgraph.py`, V1–V4 in `viz/volforecast.py`, new notebooks rather than edits of the P6 ones;
  (12) matplotlib-only rendering (no plotly / networkx); (13) the VaR pipeline lives in `exposure/p_scenarios.py`,
  spot-only sticky-strike shocks, `financing` required; (14) the MASTER Phase 4 charts in `viz/mc_lab.py`; the box
  template is P7's `cal_box_curve_data`; (15) every owner-gated Phase 7 §14 item not built (§14) and moved to the
  post-plan Deferred list **only if the owner so answers q22 / q24 at G0** (the Phase 7 contract recorded them as
  "Owner-gated, default P8"; the deviation cites that wording and the decision date; items pulled in are built);
  (16) meanvar refuses `data.ReturnSeries` (plan §2.4 lists meanvar as a consumer; callers stack (T, N) arrays);
  (17) `psd_policy="raise"` default for supplied Σ instead of the spec §7 proposed D3 `"clip_warn"`; (18)
  `regime_map` / `regime_timeline` drop the T slot (sessions axis), keeping the frozen relative order; (19) VaR
  Taylor levels are the exposure engine's A / B (no delta-only VaR) and Heston rows are refused (joint (S, v)
  revaluation Deferred); (20) `n_factors` takes `n_assets` explicitly.
- **`docs/conventions.md` §13** (Phase 8): units (§0.5), the label table and the new mixed tuples, the Bachelier
  spaces and `normal_sigma` display, the meanvar solver / status vocabulary, the VaR conventions (losses positive,
  estimators, P distribution × Q revaluation, horizon in sessions and years, financing), the statarb κ / half-life
  units, the regimes [HEUR] note.
- **GREEKS Phase 4 living docs** (spec §8 Phase 4; layered: executive summary → plain English → equations →
  walkthrough; CHANGELOG'd): `docs/higher-order-greeks.md`, `docs/distributions-lab.md`,
  `docs/volatility-forecasting.md`, `docs/greek-pnl-identification.md`, written by the lead at G10 from the
  builders' final reports and module docstrings (lead-owned; builders supply a ≤ 1-page summary each in their final
  report: B6 identification, B7 regimes / shadow / G1–G4, B8 graph / D5 / V1–V4 / dashboards).
- **`IMPLEMENTATION_PLAN.md` §8 "Verification (end-to-end)"**: a Phase 8 bullet listing each notebook → figure
  directory (bachelier1900, markowitz1952, heston1993, master_charts → mc_lab, statarb_lab, identification_lab,
  greeks_labs, relationship_graph → distributions, volforecast_figures → volforecast, risk_lab → risk) with the
  `*_QUICK=1` smoke command.
- `README.md`; `docs/contracts/phase8_contract.md` (archive of this file, placeholders kept);
  `_version.py` 0.9.0; regenerated `docs/figures/{bachelier1900,markowitz1952,heston1993,mc_lab,statarb,
  identification,greeks,distributions,volforecast,risk}/` (sole owner at G10); `docs/runbooks/phase8_data_gated.md`
  final; delete the §1.3 vacuity skips; one local commit, no push.

### 12.3 TRACEABILITY rows (TR-P8-NN) and what P8 closes
Suggested rows: Bachelier pricer + Greeks (BA.C01–C03); normal IV (BA.C04); normal grid + api route; B-L identities
(BA.C05); primes / calls-of-more (BA.C06–C08); first passage + absorbed (BA.C09–C10); take-profit (BA.C11); MC
(BA.C12); estimation (BA.C13); carry (BA.C14); replication (BA.C15); vol bridge (BA.C16); bounds (BA.C17); Bachelier
figures (BA.C18); Bachelier tests / docs (BA.C19); meanvar types / estimators (MK.C01–C03, C05); portfolio stats
(MK.C06); solvers (MK.C07); GMV / frontier (MK.C08–C09); analytic (MK.C10–C11); geometry (MK.C12); meanvar figures
(MK.C13); meanvar tests / wiring (MK.C15–C16); Heston-93 constant + cumulants (HP.C03); density + Figs 1–4 (HP.C17);
MASTER Phase 4 charts; statarb factors (MS.C31); cointegration / s-score (MS.C32); EC7 OLS move (MS.C33 part,
`ols_multi`); Track A panel / identification / synthetic (GV.C10–C11); regimes (GV.C05); G1 / G2 rendering (GV.C04);
shadow surfaces + R6 (GV.C08); graph + A10 (GV.C16); D5; V1–V4; P-scenario VaR (HP.C15) and the HP Phase 4 templates;
`_p8_oracle`; imports / labels / exit tests; the Kalman-vs-OLS β tracking demo (MASTER Phase 4); the Track D / V
dashboards and the four living docs (GREEKS Phase 4). Every §0.4 id appears in a TR-P8 row.
**Errata coverage paragraph** (as in P6): TRACEABILITY gains a Phase 8 "Errata coverage" paragraph proving that every
BA-01 … BA-28, MK-01 … MK-25, the moved GV-02, GV-04, GV-13, GV-14, GV-16, GV-21, and HP-34, MS-37 … MS-40, GV-31 …
GV-34 (after the G0 id map) appears in at least one TR-P8 row; `tools/trace_check.py` verifies the id sets (lead
edit at G10).
**Closes:** TR-P6-41 (→ implemented, pointers to the TR-P8 rows; GV.C12 A8 stays deferred, data-gated); every
`planned (P8)` hit of the G0 closure list (runbook §7), including the Phase 7 close-out's P8 pointers (SE-ladder chart,
Merton IV-smile figure, Heston-93 Table 1 / Figs 1–4, HP.C15, HP Phase 4 templates); the spec-phase map cells:
BACHELIER_1900 (P8 ×4 → done), MARKOWITZ_1952 (Phases 1, 2, 4 → done; Phase 3 stays deferred), HESTON_PQ_BOX Phase 4
(→ done), GREEKS (P8 cells → done: G1 / G2 rendering, V1–V4, relationships / A10, A6 lab, regimes, D5, shadow surfaces,
the Track D / V dashboards and living docs; the interactive graph and Flask endpoints → deferred with reason; S6
tables on real data → data-gated), DERIVATIVES_LAB (P8 cells → done: statarb factors / cointegration, the SE-ladder
and Merton-smile charts, the Kalman-vs-OLS β tracking demo; every other MASTER Phase 4 deliverable is accounted for on
the G0 closure list: the Hagan smile-dynamics demo by its P7 row, the GARCH BIC heatmap on user data data-gated, the
0DTE stress module and SQL / Flask deferred). Rows citing BA.C12 (TR-P5-01 /
02) gain a pointer to the BA MC tests. **Items moved to `deferred`** (with the reason recorded): every Phase 7 owner-gated item of §14 **that the owner
declined at G0** (items still unanswered at G10 are reported as "owner-gated, pending" in the close-out and block the
"plan complete" mark), GV.C12, MK.C04, MK.C14, A7 / A8, V5 / V6, Markowitz Figs 4 / 5, joint (S, v) Heston VaR,
history-conditioned RFSV, the other §14 additions, and the plan Deferred list unchanged.

---

## 13. Builders, order, commands, working rules

### 13.1 File ownership (disjoint; nobody edits another builder's file)
| builder | source files ([N] new / [X] extend) | test files (new, under `src/dlab/tests/`) |
|---|---|---|
| **Lead** | G0: package `__init__` files (§1.2); stubs `models/bachelier.py`, `distributions/{catalog,relationships,sampling}.py` with their `__init__` imports; ERRATA §0.4 + counts + id map; `docs/runbooks/phase8_data_gated.md` [N]. G0-<domain>: `tests/_p8_oracle/` [N] and proposal merges. G10: every package `__init__.py` (exports), `src/dlab/__init__.py`, `viz/__init__.py`, `CHANGELOG.md`, `IMPLEMENTATION_PLAN.md`, `docs/TRACEABILITY.md`, `docs/conventions.md`, `README.md`, `docs/contracts/phase8_contract.md`, `_version.py`, regenerated figures | `infra/test_p8_oracle_{bachelier,meanvar,heston93,statarb,ident,greeks,dgraph,risk}.py`, `infra/test_p8_imports.py`, `infra/test_p8_labels.py`, `infra/test_p8_contract.py`, `infra/test_p8_test_hygiene.py`, the seven §1.3 hygiene files; **targeted edits**: G0 `infra/test_p5_imports.py` (models order / names), `infra/test_p7_imports.py` (`MODELS_ALL`), `infra/test_p6_imports.py` (distributions `SUBMODULES` / `SUBMODULE_NAMES`); **G5a-start** `tests/statarb/test_eg_delegation.py`, `tests/econometrics/test_rolling_ols.py::test_wiring_equals_statarb_rolling_ols`, `tests/greeks/test_spot_vol_beta.py::test_wiring_equals_statarb_rolling_ols`; G10 `infra/test_p7_imports.py` (`EXPORTS["vol"]`, `test_attribution_appends_the_recalibration_names_and_imports_it_last`, `test_dlab_exports_calibration_and_rates_after_roughvol`), `infra/test_p6_imports.py` (greeks, econometrics, distributions exports), `infra/test_p3_imports.py` (`INIT_ORDER` attribution / exposure), `infra/test_repo_hygiene.py` (facades), any other tail / exact pin found by the G0 re-scan (§1.2), `tools/trace_check.py` (errata-coverage id sets); G10 docs: the four GREEKS living docs |
| **B1** Bachelier core | `models/bachelier.py` (replaces stub); `vol/implied.py` [X: append `implied_normal_vol`, `NORMAL_REASON_CODES` and the module-docstring paragraph; `implied_vol` untouched; `__all__` line edited by the lead at G10]; `api.py` [X: the BA9 route only] | `bachelier/test_price_forward.py`, `test_price_spot.py`, `test_greeks_forward.py`, `test_greeks_spot.py`, `test_tail.py`, `test_degenerate.py`, `test_implied_normal.py`, `test_normal_grid.py`, `test_api_route.py`, `test_exposure_route.py`, `test_bachelier_input_policy.py`, `test_bachelier_mc.py`, `test_bachelier_bounds.py`, `test_density_identities.py` |
| **B2** Bachelier lab | `bachelier/{primes,first_passage,strategies,estimation,carry,bridge,replication}.py` [N]; `viz/bachelier.py` [N]; `notebooks/bachelier1900.py` [N] | `bachelier/test_atm.py`, `test_primes.py`, `test_calls_of_more.py`, `test_first_passage.py`, `test_absorbed.py`, `test_take_profit.py`, `test_estimation.py`, `test_carry.py`, `test_vol_bridge.py`, `test_replication.py`, `test_lab_mc.py`, `test_lab_input_policy.py`; `viz/test_bachelier_plot_data.py`, `test_bachelier_figures.py`, `test_bachelier1900_notebook.py` |
| **B3** meanvar | `meanvar/{types,estimators,portfolio,solvers,frontier,analytic,geometry}.py` [N]; `viz/meanvar.py` [N]; `notebooks/markowitz1952.py` [N] | the §4.2 files |
| **B4** Heston-93 + MASTER charts | `models/heston.py` [X: §5.1 appends only]; `viz/heston93.py`, `viz/mc_lab.py` [N]; `notebooks/heston1993.py`, `notebooks/master_charts.py` [N] | the §5.2 files |
| **B5** statarb | `statarb/factors.py`, `statarb/cointegration.py` [N]; `statarb/hedge_ratios.py` [X: SA1 re-routing only]; `econometrics/regression.py` [X: append `ols_multi`, `MultiOLS` only]; `viz/statarb.py` [N, incl. `sa_hedge_tracking_data`]; `notebooks/statarb_lab.py` [N] | the §6.2 files (incl. `statarb/test_hedge_tracking.py`, `econometrics/test_ols_multi.py`) |
| **B6** Track A | `attribution/{panel,identification,synthetic}.py` [N]; `viz/identification.py` [N]; `notebooks/identification_lab.py` [N] | the §7.2 files |
| **B7** Greeks labs | `greeks/regimes.py` [N]; `greeks/surfaces.py` [X: append the two shadow functions and `SHADOW_FIELDS` only]; `viz/greeks.py` [N]; `notebooks/greeks_labs.py` [N] | the §8.2 files |
| **B8** graph / D5 / Track V / dashboards | `distributions/{catalog,relationships,sampling}.py` (replace stubs); `viz/dgraph.py`, `viz/volforecast.py` [N, incl. the Track D / V dashboards]; `notebooks/relationship_graph.py`, `notebooks/volforecast_figures.py` [N] | the §9.2 files |
| **B9** VaR + templates | `exposure/p_scenarios.py` [N]; `viz/risk.py` [N]; `notebooks/risk_lab.py` [N] | the §10.2 files |

**Nobody edits:** `core/*`, `data/*`, `_util/*`, `measures.py`, `diagnostics/*`, `structures/*`, `calibration/*`,
`rates/*`, `varswaps/*`, `structural/*`, `volforecast/*`, `roughvol/*`, `vol/surface.py`, `vol/sabr.py`,
`greeks/{bsm,numerical,units,shadow}.py`, `econometrics/*` beyond B5's append, `models/*` beyond B1's file and B4's
appends, `attribution/*` beyond B6's new files, `exposure/*` beyond B9's new file, `statarb/*` beyond B5, existing
`viz/*.py` and notebooks, `tests/_p3_oracle.py` … `_p7_oracle/`, `tests/oracles/*`, `specs/*` (lead ERRATA append
excepted), `docs/papers/*`, and every Phase 1–7 test file except the lead's listed edits.

### 13.2 Dependency order (tests first against `_p8_oracle`; integrate only after the gate)
0. **G0 (lead):** Phase 7 close-out present; §0.6 re-verified; id map; closure list; stubs + pins; packages; hygiene
   scans with vacuity skips; ERRATA; runbook; baselines on both venvs. **Oracle sub-gates** in this order (each self-test
   green on both venvs): **G0-bachelier** (B1, B2), **G0-statarb** (B5; early because of the EC7 pin edits),
   **G0-meanvar** (B3), **G0-heston93** (B4), **G0-greeks** (B7), **G0-ident** (B6), **G0-dgraph** (B8), **G0-risk**
   (B9). Before its sub-gate a builder may draft skeletons and scaffolds but asserts no golden.
1. **Wave 1a (small API gates).** (q22 / q24 are asked at G0; no builder waits for the answer.) **B1 → G1a** (`price_forward`, `price` with Greeks, `implied_normal_vol`);
   **B3 → G3a** (`MeanVarInputs`, `portfolio_stats`, `gmv` with polish and KKT); **B4 → G4a**
   (`HESTON93_TABLE1`, `log_return_cumulants`, `log_return_density`); **B5 → G5a** (the EC7 move with the lead's
   G5a-start edits; the legacy statarb, econometrics and greeks suites green on both venvs).
2. **Wave 1b (parallel).** B1 → **G1** (grid, api route, exposure route, MC, bounds, B-L); B3 → **G3**; B4 → **G4**;
   B5 → **G5**; B6 → **G6**; B7 → **G7**; B8 → **G8**; B9 → **G9**.
3. **Wave 2.** **B2** after G1a (drafting from G0-bachelier) → **G2**.
4. **Wave 3.** Each builder's figures and notebook after its own gate (B2 after G2). No cross-builder figure
   dependency: B6 uses `greeks.shadow` directly, not B7's surfaces; B9's template uses P6 `vrp_rows`; B8's
   dashboards compose only B8's and P6's builders. **Wave 3b (only if the owner pulls a q22 / q24 item in):** a
   contract addendum and a dedicated builder, gated before G10.
5. **Lead integration (G10):** §11, §12.

### 13.3 Commands
- **Project venv** (numpy 2.x, scipy 1.18, `[test]` + `[plot]` + `[stats]`), from Git Bash:
  `cd <repo> && .venv/Scripts/python -m pytest -q <paths>`.
- **numpy-1.26 floor** (numpy 1.26.4, scipy 1.11.4; no matplotlib, pandas, hypothesis, cvxpy), from Git Bash:
  `cd <repo> && PYTHONPATH=src $VENV126/Scripts/python -m pytest -q -p no:cacheprovider <paths>`.
  Figure and notebook tests skip there ("missing extra: matplotlib"); plot-data tests run.
- **Builders run only their own test folders / files plus `tests/infra`, on both venvs**, plus the legacy suites of the
  modules they touch: B1 `tests/pricing`, `tests/vol` (implied), `tests/diagnostics/test_check_chain_normal.py`,
  `tests/greeks/test_numerical*`, `tests/paths/test_paths_input_policy.py`; B4 `tests/heston`,
  `tests/pricing/test_heston_quadrature.py`, `tests/structures` (Heston anchors); B5 `tests/statarb`,
  `tests/test_models_and_statarb.py`, `tests/econometrics`, `tests/greeks/test_spot_vol_beta.py`; B6
  `tests/attribution`; B7 `tests/greeks`; B8 `tests/distributions`, `tests/viz/test_distributions*`,
  `tests/volforecast` (read-only consumers); B9 `tests/exposure`. **Never the full suite** (concurrent full runs took
  15–29 min in earlier phases; other agents share the machine); the lead runs it once per gate merge and at G10.
- **Slow and performance:** `-m "not slow"` while iterating; each builder runs its own `slow` tests once before
  announcing its gate and reports timings.
- **Warnings as errors (every builder, before every gate):** own folders on both venvs with `-W error::RuntimeWarning`.
- **Before finishing (lead only):** both venvs, full suite, `-W error::RuntimeWarning`, then
  `.venv/Scripts/python tools/trace_check.py`.
- **Notebooks:** `.venv/Scripts/python notebooks/<name>.py` with `DLAB_FIGURE_DIR` set to a scratch folder while
  iterating; only the lead regenerates `docs/figures/` at G10.

### 13.4 Working rules for every builder (Phase 7 §13.4 carried, plus Phase 8 items)
- **Tests first.** A failing test before every behaviour (bug fixes: the regression test first, then the fix, then the
  CHANGELOG note to the lead). Module docstrings: purpose, equations, units, `Sources:` (spec §, catalog card, ERRATA
  ids incl. §0.4 after the id map), limitations, §0.5 tag.
- **File ownership** (§13.1). Never edit `specs/*`, `CHANGELOG.md`, `IMPLEMENTATION_PLAN.md`, `docs/*`, `README.md`,
  any package `__init__.py`, `src/dlab/__init__.py`, or another builder's files; report (do not fix) failures in
  files you do not own.
- **Frozen signatures.** Public signatures here are frozen; if one cannot be implemented as written, stop and report to
  the lead with evidence. Never reorder existing arguments; never add a keyword to an existing public function.
- **Golden values** only from `_p8_oracle` (and earlier oracles), in-test scipy or exact arithmetic; never from the
  code under test. Wrapper-vs-wrapped comparisons are wiring tests (`test_wiring_*`), paired with an oracle check.
  Synthetic-recovery tests may build noisy inputs with library code; noise-free targets come from the oracle.
- **Oracle additions** through `<scratch>/p8_oracle_proposals/` (§1.4).
- **Importable-on-disk rule.** `viz/`, `attribution/` and `exposure/` (and any package the G0 re-scan finds) are
  imported module-by-module by existing infra tests. Create a new file there only when it imports cleanly, with
  module-level imports limited to modules already landed (e.g. no `from dlab.meanvar ...` at the top of
  `viz/meanvar.py` before G3a: import inside functions until then). A builder's `tests/infra` run that fails on
  another builder's file is reported to the lead, never blocking and never fixed by the reporter.
- **Test hygiene (R5-07).** Never `pytest.importorskip("dlab...")`; skip reasons start with "data-gated", name a
  missing installed extra ("missing extra: cvxpy" / "matplotlib"), or (only the §1.3 vacuity checks) name a G-gate.
- **Monte Carlo tests.** Independent seeds per cell (`independent_seeds`), Bonferroni z over the cells, fixed seeds;
  never a 2- or 3-SE band over many cells; MC references with remainder bias (R6) use correlation / relative bands.
- **Tolerances.** `assert_close` with atol / rtol; never exact float equality ("deterministic" = rtol or atol 1e-15);
  convergence as an order (`loglog_slope`, the D5 envelope); printed goldens here are documentation. Optimizer outputs:
  noise-free round trips at the stated rtol; never `nfev`, `nit`, `njev`, `status`, `message`.
- **Runtime.** Non-slow tests ≤ 5 s each; mark longer ones `slow` with a reduced non-slow twin. Measured costs: SLSQP
  N 50 frontier point ≈ 105 ms (a 50-point frontier ≈ 5 s → `slow`; non-slow N ≤ 10); `garch.simulate` 10k × 10 with
  burn 500 ≈ 0.3 s (tests pass `burn=0` and the as-of state); `simulate_rfsv` 1000 × 10 ≈ 3 ms; `price_grid` 61 strikes
  ≈ 5 ms; `option_surface` Helvia trio ≈ 5 ms; `bsm.price(order=3)` 401 × 4 ≈ 1 ms; CRR n 1001 ≈ 10 ms; the A10 graph
  (28 KS edges at 1e5) several seconds (`slow`; non-slow n 2e4 on 5 edges); the planted MP loop ≈ 25 s (`slow`). Timing
  guards: `performance`, bounds ≥ 3× the measured median, best of two, never < 1 s absolute.
- **Pitfalls (enforced in review).**
  - R1 on raw inputs (`all_scalar`, `finalize`); `implied_vol` is not R1 (reshape); `implied_normal_vol` is.
  - D-inf with bools refused via `as_real_array`; NaN propagates per cell; result scalars Python floats.
  - `check_lognormal_inputs` never in Bachelier code; Bachelier vega kind `"normal_sigma"`; never sum it with
    `"sigma"` vega.
  - `heston.price` frozen (pass all five parameters); `price_grid` needs Q-labelled params.
  - SLSQP: every keyword explicit, VF4 pattern, never at E = max μ with the target equality; LHS-free (no
    `qmc.LatinHypercube(rng=...)`).
  - statarb: keep `rolling_ols`'s dict return, window ≥ 8 and docstring text; never import volforecast /
    distributions / roughvol; no 252 literal.
  - Name collisions: `statarb.rolling_ols` vs `econometrics.rolling_ols`; `hedge_ratios.OLSResult` vs
    `econometrics.OLSResult`; `statarb.half_life` vs `FitResult.half_life`; `core.market.scenario_grid` vs
    `normal_scenario_grid`; `REASON_CODES` vs `NORMAL_REASON_CODES`; `viz.structures.ConvergenceData`; three
    `synthetic` modules (data, calibration, attribution: distinct exported names); `attribution.FACTORS` vs
    `statarb.factors`; `dlab.bachelier` vs `dlab.models.bachelier` vs `_p5_oracle.bachelier`.
  - `infra/test_repo_hygiene.py`'s optional-import regex scans raw text: no docstring or comment line starts with
    `import` / `from` followed by cvxpy, pandas, matplotlib, statsmodels or arch.
  - No `np.trapz`, `np.trapezoid`, `np.math`, `nansum`, `nanmean`, `mpmath`, `hypothesis`, `plotly`, `networkx`.
- **Dependencies.** numpy + scipy (+ stdlib) in library code; matplotlib only in `dlab/viz` and `notebooks/`; cvxpy
  only through `require_extra("opt")`. Code runs on numpy 1.26 / scipy 1.11 and numpy 2.x / scipy 1.18.
- **Housekeeping.** Do not commit, push or install packages. Helper scripts go in the scratchpad; keep the repo clean;
  never write user names, e-mail addresses or absolute local paths into repo files.
- **Final report.** Implemented dotted names, test node ids (`<path under src/dlab/tests>::<test>`) and ERRATA ids for
  the lead's TR-P8 rows; limitations; measured timings; failures in files you do not own.

---

## 14. Deferred (explicitly not Phase 8; the plan ends here, so these are the post-plan backlog)
- **Data-gated** (skipped tests + runbooks): the plan's real-data list unchanged (RFSV on real RV, P-ratio tables,
  GARCH BIC heatmap on S&P, attribution A7 / A8 and the historical backtest, VRP history on real data, Ticket-B, CBOE
  VIX strip, box feeds, curve loaders); plus the 1894–1898 Rente observed columns and the 16.13 / translator-errata
  checks (U8), Bachelier proxy calibration data (U6) and desk adapters (U5), Markowitz real-data universes, the AL
  equity cross-section and AL result replication, GV.C12 (A8 "challenge a strategy"), V5 VRP by maturity, real-data
  VaR backtests (Kupiec / Christoffersen) and historical-episode / filtered-historical scenarios, Image 2 exact
  replication (U6 conventions), S6 tables (U4), SSRN 7679718 content (U5), clean-paper Heston-93 checks.
- **Plan Deferred (model extensions), unchanged:** BjS-2002, QE, Bates, Kou, LSM, PSOR, local-vol FDM, EGARCH /
  APARCH / DCC (and V6, EGARCH / APARCH NIC), Duan / Heston-Nandi, NIG / VG / GED / Kou / asymmetric Laplace, the COS
  pricer and a public `cf()`, skew-t, ARMA mean MLE, Ledoit-Wolf / factor covariance (MK.C04: not adopted), rough
  Bergomi / rough Heston / leverage / hybrid / Markovian lifts, discrete-BLUP kernel weights, Table C.1 Ĥ; and the
  Phase 7 §14 model extensions (shifted SABR, SVI / SSVI / eSSVI, Dupire, arbitrage-free SABR PDE, Obloj, normal-vol
  SABR, β < 1 SABR MC, Broadie-Kaya, discrete-dividend Heston carry, de-Americanization, robust losses + IRLS,
  Tikhonov, analytic CF gradients, frozen node sets / cross-call CF cache, discrete-monitoring Var(σ²_R) in
  `vol_swap_strike`).
- **Other (plan):** Johansen; the statarb backtest harness (costs, borrow, lag, capacity, rolling cointegration gate)
  and P&L of band signals; Markowitz long / short, box bounds, comparison allocators, costs and rebalancing (MK.C14),
  the Markowitz (1956) CLA, optimization over M3; structural (E, σ_E) → (V, σ_V) inversion; second funding curve P′;
  Merton up / rebate barriers; 0DTE module; a shared `dlab/barriers` module and Bachelier barrier-option pricing beyond
  first-passage probabilities; Bachelier on stat-arb spreads and OU first-passage horizons; Choi / Le Floc'h normal-IV
  fast paths; joint multi-asset P generators and multi-underlying VaR; a P-variance → IV `vol_map`; RFSV leverage;
  Kalman Q / R MLE, the 5-τ quantile profile, the `allow_lookahead` smoother (documented "not implemented" in
  `hedge_ratios.py`) and a 2SLS weak-instrument warning (currently a bool) (MS.C33 gaps); interactive (plotly)
  surfaces, a clickable graph and the GREEKS Phase 4 Flask endpoints; Markowitz optional Figs 4 / 5 (3-D tetrahedron
  and paraboloid; MK.C13 optional); joint (S_T, v_T) Heston VaR revaluation (needs a per-scenario model-state input
  on `revalue_scenarios`, VR5); a history-conditioned RFSV generator (VR3b); MASTER §4 item 2 SV-model sample-path
  sketches (under MS.C39).
- **Data-gated (additional):** MASTER §4 item 15, the CodeArmo Merton example (14.50 / 14.60 / 8.92), pending
  parameter re-verification (as in the P7 runbook).
- **G0 resolution (2026-11-30):** q22 / q24 took their documented defaults under the owner's standing instruction
  (header note): every item of the next bullet is **deferred (owner default q22 / q24, 2026-11-30)**, including the
  TR-P7-38 item "display keys for `parallel_var` / `parallel_vol`" (P7 q15), which the list below omitted.
- **Owner-gated items from the Phase 7 contract §14 — status "owner-gated, pending" until q22 / q24 are answered at
  G0.** The Phase 7 contract recorded them as "Owner-gated, default P8"; this contract **proposes** not to build them
  (post-plan backlog) and asks the owner at G0 (§1.1). Each item the owner pulls in is built (wave 3b); each declined
  item moves to deferred with the decision date: sticky-delta / sticky-moneyness wiring into `attribution`, `exposure`, `structures`; smile-aware Greek
  surfaces along the spot axis; multi-expiry (K, T) quote ladders; mixed price / Greek labels at the PackagePricer seam
  (QL5); the three-bucket recalibration; capped-swap mid-life MTM wiring (VS.C13) and swap vega into `exposure`
  (VS.C14); the `vol.implied_vol` R1 / D-inf conversion; the MS-31 fix in `monte_carlo.price`; the T-bill money-market
  BEY; `BSMarksPricer` forwarding `strike_range` to `solve_plug`; SABR registration in `api._MODELS` /
  `exposure.pricing.MODELS`; `FellerWarning` from `heston.price`; the Option K ≤ 0 core change.
- **Application layer:** SQL / Flask persistence (VaR, frontier and identification `to_record()` rows ship with
  labels), nightly batches, live feeds.

---

## 15. Open questions for the owner (lead defaults apply until answered)
1. **Bachelier label.** Default `"Q-model:bachelier"` (as Merton / Heston / SABR; model_id `bachelier` /
   `bachelier:forward`). Alternative: `"Q"` + model_id (the BS precedent).
2. **api `Market.sigma` with model="bachelier".** Default: raises (σ_N must come from `sigma_n=`). Alternative: ignore
   `market.sigma` with a diagnostics note.
3. **Negative strikes / spots through the object API.** Default: no core change (api route K > 0, S ≥ 0; functional /
   research API for spreads). Alternative: keyword-only `Option(allow_nonpositive_strike=True)` and
   `Market(allow_nonpositive_spot=True)` (P2 core edit).
4. **Research package name.** Default `dlab.bachelier` (plan text). Alternative `dlab.bachelier1900`.
5. **Normal-vol display unit.** Default unchanged (a vol point = 0.01 σ_N in price units). Alternative: a bp-of-underlying
   display convention in `greeks.units` (docs-level decision).
6. **EC7.** Default: delegate, re-pin at rtol 1e-12 / mixed atol, NaN / inf now raise (CHANGELOG). Alternatives: keep
   the legacy arithmetic for frozen fields and delegate only additive keys; or close EC7 as "won't move".
7. **`econometrics.ols_multi`.** Default: added (append-only). Alternative: per-name `ols` loop (≈ 375 s for rolling
   research at 500 names × 1000 dates).
8. **Avellaneda-Lee presets.** Default: labelled "unverified" presets; request the AL (2010) PDF.
9. **MP factor count.** Default plain edge, σ² = 1, q = N/T. Alternatives: bulk rescaling or a Johnstone-centred edge.
10. **meanvar shrinkage.** Default: none (MK.C04 Deferred). Alternative: Ledoit-Wolf as a tagged [X] estimator.
11. **cvxpy backend.** Default: thin optional `method="cvxpy"` (skip-tested). Alternative: drop it.
12. **MK.C14** (long / short, box bounds, 1/N and inverse-variance allocators). Default: Deferred.
13. **Markowitz (1956) CLA.** Default: not built (exact enumeration oracle for N ≤ 12 plus SLSQP + polish).
14. **Returns input.** Default: raw (T, N) simple returns with `kind=`; no `ReturnPanel` schema. Alternative: a
    `data.schemas.ReturnPanel` (P2 schema change).
15. **Public Heston CF.** Default: no public `cf()`; density / cumulant utilities only. Alternative: a narrow public
    `log_return_cf` (moves an item off the Deferred list).
16. **GARCH VaR conditioning for higher orders.** Default: refuse orders > 1. Alternative: a `history=` keyword on
    `garch.simulate` (P6 module edit).
17. **VaR vol shocks.** Default: none (sticky-strike, IV held). Alternative: an owner-specified P-variance → IV map.
18. **VaR financing.** Default: `financing` required ("none" flagged | "premium"). Alternative: always book premium
    financing.
19. **Identification clock.** Default trading time (1 session = 1/252 for diffusion and τ). Alternative calendar.
20. **Rendering engine.** Default matplotlib (3-D for the Helvia trio, fixed-layout graph). Alternative: add a
    plotly / networkx extra.
21. **G2 conventions.** Default: m_f = 50 with the on-figure U6 note (vanna ±28 vs ±15 ticks; m_f = 100 halves charm).
22. **Owner-gated Phase 7 §14 items — G0 BLOCKING (asked at kickoff, not at close-out).** The Phase 7 contract recorded
    "Owner-gated, default P8" (P7 q10 / 16 / 19 / 21 / 22 / 24 / 25 / 33). Proposed: none built in P8 (post-plan
    backlog). Until answered each item is "owner-gated, pending" and the plan is not marked complete. Say "yes" per item
    to pull one in (contract addendum + wave 3b builder).
23. **docs/papers annotations.** Default: not edited; ERRATA ids cited in TRACEABILITY.
24. **`implied_vol` R1 / D-inf conversion — G0 BLOCKING (with q22).** Plan §4 Phase 7 listed it as a P7 deliverable and
    the P7 contract deferred it as "owner-gated, default P8". Proposed: not in P8 (asymmetry with `implied_normal_vol`
    documented). Alternative: a wave 3b builder converts it (behaviour change for every one-element caller).
25. **1900 replication baseline.** Default: 6-dp recomputed values (BA-26); BA-08's 4-dp list unused.
26. **Spot-route strike flag default.** Default `allow_nonpositive_strike=False` on `bachelier.price`.
27. **Heston-93 spot.** Default S = 100 (assumed, documented).
28. **Band-signal κ filter.** Default off (`kappa_min=None`); the AL κ > 8.4/yr is a preset option, with the MS-39
    caveat.
29. **R1 in the BS world.** Default: drop the vega column explicitly and record it. Alternative: simulate a known
    independent stochastic σ so all four columns are identified.
30. **Heston-world identification.** Default: reported as found, never asserted.
31. **Close-out.** Default: v0.9.0, plan marked complete (only once q22 / q24 are answered), Deferred list kept as the
    post-plan backlog; one local commit, no push.
32. **VaR with Heston books.** Default: Heston-basis rows refused (VR5); joint (S_T, v_T) revaluation Deferred.
    Alternative: an exposure-engine extension (per-scenario model state in `revalue_scenarios`; P3 module edit).
33. **GREEKS Phase 4 dashboards and living docs.** Default: static matplotlib composite dashboards (B8) and four
    lead-written docs at G10. Alternative: defer both with the interactive graph.
34. **MASTER Phase 4 β tracking demo.** Default: built (B5, synthetic drifting-β pair). Alternative: defer.
35. **Regimes signatures.** Default: T-less `regime_map(S_grid, K, r, sigma, ...)` / `regime_timeline(S, K, r, sigma,
    ...)` (deviation (18)). Alternative: keep a positional T as the anchor expiry.

---

## Appendix A. Golden index (provenance labels)
Every number in §2–§10 is from the readers' independent scripts (Appendix B), re-derived by `_p8_oracle` at G0
(stored by recomputation). Labels: **[spec✓]** reproduces a spec / ERRATA value; **[own]** synthetic fixture with no
published value; **[errata-fix]** replaces a spec / ERRATA value (§0.4).
- Bachelier: BA-G1 [spec✓ BA.C01], BA-G2 [spec✓ GV-ME-26, `_p5_oracle`], BA-G3 / G8 / G10 [own], BA-G7 [spec✓ BA-12],
  BA-G12 / G13 [own], BL-G1 [spec✓ BA-05], BL-G3 [spec✓ BA-01], BL-G4 [spec✓ BA-11], BL-G5 [spec✓ BA-02, BA-20],
  BL-G6 [spec✓ BA-04], BL-G7 [spec✓ BA-22], BL-G8 [own], BL-G9 [spec✓ BA-03, BA-15, BA-21], BL-G12 / G13 [spec✓ BA-07,
  BA-09, BA-17], BL-G14 [spec✓ BA-10], BL-G15 [spec✓ BA-06; errata-fix BA-26]. Other replication rows: 10d h 50 / 25 /
  10: m −47.8045 / −15.8741 / 13.4179, spread 2.1955 / 9.1259 / 23.4179, P_ex 0.8861 / 0.6556 / 0.3675, P_profit
  0.4779 / 0.4089 / 0.2773; 20d: −42.8249 / −5.0941 / 31.6809, 7.1751 / 19.9059 / 41.6809, 0.7776 / 0.5362 / 0.2860,
  0.4491 / 0.3612 / 0.2285; 45d: −28.9736 / 18.7419 / 67.7642, 21.0264 / 43.7419 / 77.7642, 0.6348 / 0.4118 / 0.2101,
  0.4013 / 0.3014 / 0.1775.
- Markowitz: MV-G3 [spec✓ MK-10], MV-G5 / G7 / G8 / G9 [own; exact enumeration = Cholesky to 2e-18], MV-G10 [spec✓
  MK-07 order of magnitude], MV-G12 [spec✓ MK-13 V; errata-fix MK-25], MV-G14 [spec✓ MK-01], MV-G15 [spec✓ MK-02,
  MK-18], MV-G16 / G17 [own; MK-12 sequence ✓], MV-G19 [spec✓ MK-04 / MK-17 with the 2H clarification], MV-G20 [spec✓
  MK-05, MK-15; MK-06 formula on own fixture], MV-G6 [own; MK-22 convention]. SLSQP accuracy record: U4 annual
  unscaled default ftol max|Δx| 1.334e-3; daily unscaled default 0.402 (errata 0.60 order ✓); daily unscaled ftol
  1e-12 1.46e-5 (errata 1.9e-5 ✓); normalized ftol 1e-12 3.0e-7 / relV 2.3e-13; ftol 1e-15 3.7e-9.
- Heston-93: H93-G1 / G2 / G4 / G7 / G9 [spec✓ HP-03, HP-05, HP-06, HP-08, HP-12], H93-G5 [errata-fix HP-34], H93-G8 /
  G10 / G11 [own / spec✓ HP-25]. G1 n 60 row: V 3.50282426094, Δ 0.517514121305, Γ 0.0453777984636, ν 19.447627913,
  Θ −7.3512033511, vanna 0.0972381395648, volga −0.208367441925, charm −0.0367560167555, veta −40.7612557242, speed
  −0.000680666976954, zomma −0.252585071051, color 0.0954771568573, ultima −1.15536439127; n 1: Γ 0.351828366041, charm
  −0.284980976493, color 44.331799026; S/K .9, n 20, r .04, b .03: Δ 0.0224407449309, Γ 0.0116929491661, vanna
  0.609584295163, volga 30.9954866298, charm −0.722615146013, ultima 193.346178967.
- statarb: SA-G3 [own closed form], SA-G7 / G8 [spec✓ MC15], SA-G10 / G11 [own measurement of the 7d54a27 drift],
  SA-G16 [errata-fix MS-39], SA-G4 [errata-fix MS-40 context]. BBP spike map (documentation): ℓ 5, q .2 → 5.25; ℓ 2 →
  2.4; ℓ 1.3 (below threshold 1.447214) → edge 2.094427191; ℓ 20, q .1 → 20.105263157895.
- Track A / Greeks / graph: ID-G3 [own; GV-12 clarification], ID-G4 / G5 [own], ID-G7 [own; z_B(15, .05) = `_p6_oracle`
  z_B_fit ✓], GR-G1 [spec✓ GV-04], GR-G5 [spec✓ GV-08, P6 G2], GR-G9 [spec✓ P6 G8], GR-G4 [errata-fix GV-34], DG-G4 /
  G5 [errata-fix GV-32, GV-31], DG-G6 / G7 [own; GV-33], DG-G11 [spec✓ GV-23 / GV-15].
- VaR: VR-G1 … VR-G7 [own; exact conditional-normal mapping and an independent 2e6-path GARCH reference].

## Appendix B. Reader provenance
Scripts (scratch, not committed; numpy / scipy only unless stated; run with the project `.venv`):
- Bachelier: `<scratch>/p8_design/bachelier/goldens.py`, `inv_and_table.py`.
- Markowitz: `<scratch>/p8_design/meanvar/mk_oracle.py` (enumeration, Cholesky frontier, geometry, errata checks,
  SLSQP sweep), `mk_tie_probe.py` (MK-25), `mk_kkt_probe.py` (KKT thresholds), `mk_time.py` (MK-09 timing); outputs
  `out_np2.txt` (numpy 2.5.5 / scipy 1.18.1) and `out_np126.txt` (numpy 1.26.4 / scipy 1.11.4).
- Heston-93 / VaR: `<scratch>/p8_design/heston93_var/h93_goldens.py` (≈ 25 s), `var_goldens.py` (≈ 7 s),
  `h93_mass.py` (wide-grid mass).
- statarb: `<scratch>/p8_design/statarb/p1_ols_migration.py` (imports dlab read-only at 7d54a27 to measure the EC7
  drift), `p2_factors_mp.py` (≈ 25 s), `p3_mp_variants.py`, `p4_ou_sscore.py`.
- Greeks labs: `<scratch>/p8_design/greeks_labs/g_bsm.py`, `g_regimes2.py`, `d5_crr.py` (one read-only
  `binomial.price` cross-check), `graph.py`, `track_a.py`, `vfig.py`, `helvia_render.py`.
- Inventory: `<scratch>/p8_inv/probe_ols.py`, `probe_time.py` (read-only measurements on a 7d54a27 snapshot).
Architect checks (2026-11-29): AST signature reads of 7d54a27 for every §0.6 item; ERRATA heading census (309 entries;
next-free ids as in the header); the on-disk pin scan of `tests/infra/test_p{3..7}_imports.py` (models, distributions,
vol, varswaps, structural, structures, calibration, rates pin disk contents; greeks, statarb, attribution, exposure,
viz pin `__init__` contents only); the TRACEABILITY `planned (P8)` census (TR-P6-41 and the spec-phase map; no TR-P7
rows yet at 7d54a27).

## Appendix C. Critique log (Revision 2, 2026-11-29)
Two critics: (C1) completeness against the specs, ERRATA, catalog, plan and TRACEABILITY, with about 120 goldens
recomputed independently (all reproduce except one printed σ_T); (C2) feasibility / architecture against 7d54a27 by
`git show` / AST reads and three light probes. The architect re-checked each major on 7d54a27 (`git show`) before
applying it. No blockers were raised. **Every major is applied; none is rejected.** Minors: all applied except where
noted.

| # | critic / severity | finding | verification (7d54a27) | disposition |
|---|---|---|---|---|
| 1 | C1 major | MASTER Phase 4 Kalman-vs-OLS β tracking demo owned by no phase | SPEC_DERIVATIVES_LAB §8 Phase 4 lists it; `KalmanHedgeRatio.fit(...)["beta"]`, `quantile_hedge_ratio` exist | applied: `sa_hedge_tracking_data` (B5), SA-G19, notebook section, §12.3, q34 |
| 2 | C1 major | GREEKS Phase 4 dashboards and four living docs neither built nor deferred | spec §8 Phase 4 text confirmed; no such docs under `docs/`; P6 `law_*` D1–D4 builders exist | applied: `dg_dashboard_data` / `vf_dashboard_data` (B8, DG-G12), living docs by the lead at G10 (§12.2), interactive graph / Flask deferred, q33 |
| 3 | C1 major | MS-37 / MS-38 not cited; H93-G12 lacks the rules | both entries present in ERRATA (Phase 7 additions) | applied: §0 corrections, §5 Sources, H93-G12 rewritten, captions |
| 4 | C1 + C2 major | `half_life` re-route would turn the legacy +inf (b_AR ≥ 1) into NaN | `half_life`: `if b >= 0: return float("inf")` (lines 623–634); `hedge_ratio_report` calls it | applied: SA1 keeps +inf, NaN for b_AR ≤ 0; SA-G12 walks / explosive → inf; frozen legacy `half_life` in the oracle |
| 5 | C1 + C2 major | Heston rows in VaR left to the builder; route does not exist | `revalue_scenarios` raises on dv ≠ 0 for model-parameter rows (lines 378–388), no per-scenario state input; `PricerSpec` fixes v0 | applied: decided at contract level — Heston-basis rows raise naming book (VR5), v_T reporting only, joint revaluation Deferred, VR-G7, q32 |
| 6 | C1 major + C2 minor | P7 "Owner-gated, default P8" flipped to "not built" only at close-out | p7_contract §14 wording confirmed | applied: q22 / q24 G0 blocking (§1.1, §15); items "owner-gated, pending"; plan not marked complete until answered; wave 3b path; deviation (15) reworded |
| 7 | C2 major | `shocks_from_heston` cannot form S_T/S0 (S0 not recorded); horizon unchecked | `HestonPaths` fields have no S0; diagnostics lack it | applied: `S0` and `horizon_sessions` required, S[:, 0] cross-check, times[−1] check (VR4, VR-G7) |
| 8 | C2 major | delta-only Taylor VaR not obtainable from one `taylor` field | `ScenarioResult.taylor` is one total at one level | applied: `taylor_levels=("A", "B")`, one call per level, `var_taylor` {"A", "B"}; delta-only kept as oracle documentation (VR-G3) |
| 9 | C2 major | BA-G12 σ rtol 1e-8 infeasible ITM at \|d\| 6 | critic probe: 6.8e-8 with exact Brent | applied: OTM ≤ 6 and ITM ≤ 3 at 1e-8; ITM 3–6 at 1e-6 |
| 10 | C2 major | ID-G3 same-seed library-vs-oracle rtol 1e-8 couples RNG streams | no stream layout specified | applied: same-seed check dropped; stream layout documented; replay + independent-seed bands |
| 11 | C2 major | P7 tail pins break at G10, not in the lead's list | `test_p7_imports.py` lines 185–189, 234–241 | applied: §1.2 re-scan rule, §11, §12.1, §13.1 lead G10 edits |
| 12 | C2 major | SkewBeta cannot go into `shadow_greeks`, which labels β "P" | `shadow.py` accepts float / array / SpotVolBeta, labels beta ("P",); `SkewBeta.measures` holds the Q-model label | applied: ID5 / GR2 unwrap-and-relabel rule, duck typing, GR-G10 / ID-G4 label checks |
| 13 | C2 major | single `measure` on AttributionPanel / PairSet violates the single-or-mixed rule | §0.5 table vs ID8 | applied: field → labels `measures` maps (ID8, §0.5, §7.1, ID-G10) |
| 14 | C2 major | VR3 gaps: GARCH without fit; spec / params mismatch; RFSV non-Markov | `garch.simulate` diagnostics; `simulate_rfsv` has no history input | applied: VR3 (point_in_time only with fit=, mismatch raises naming sim), VR3b, VR-G5 / G6 |
| 15 | C1 minor | σ_T printed 68.6485 | 5√30·√(2π) = 68.6468 | applied (BA-26, BL-G15) |
| 16 | C1 minor | KS edge count 28 vs 27 | 27 edges + 26a / 26b | applied: DG2, EdgeVerdict `sub_verdicts`, `m_bonferroni` |
| 17 | C1 minor | A6 horizons / noise / R4 term | GV.C11 | applied: `overnight` with `overnight_fraction`, `half_spread`, Corr(½ΓdS², νdσ) |
| 18 | C1 minor | A1–A4 figures unmapped | spec §4.5 | applied: `id_a1_*`, `id_a2_*`, `id_a4_*`; A3 via P3 `waterfall_data` |
| 19 | C1 minor | BA.C16 monotone convergence | catalog | applied: BL-G14 sweep |
| 20 | C1 minor | Markowitz Figs 4 / 5, D3 default, ReturnSeries | spec / plan | applied: §14, deviations (16), (17) |
| 21 | C1 minor | GV-02 / GV-14 / GV-16; GR-G7 fields; G1 render guard | — | applied: corrections list, GR-G7, GR-G6 |
| 22 | C1 minor | Deferred list gaps (MS.C33, MASTER §4 items 2, 15) | `hedge_ratios.py` line 72 | applied: §14 |
| 23 | C1 minor | VR4 horizon_sessions on Heston; clock checks | — | applied (with #7) |
| 24 | C1 minor | transaction cost / survivorship | plan §5.3 | applied: §0.5 (4)–(5), `hedging_illustration(transaction_cost=0.0)` |
| 25 | C1 + C2 minor | `regime_timeline` / `regime_map` signature order and T | AGENTS frozen order | applied: T-less signatures, deviation (18), q35 |
| 26 | C1 minor | BA-G17 had no file; VR-G12 weak | — | applied: `test_exposure_route.py`; JSON round trip |
| 27 | C1 minor | errata-coverage paragraph, plan §8 demo bullet, shared figure dirs | — | applied: §12.2, §12.3, FG2 |
| 28 | C2 minor | B1-api-start edits misdirected; `_BROADCASTING` | `_API_MODELS` builds Market(sigma=0.2); `_BROADCASTING` excludes bachelier | applied: edits dropped; bachelier joins `_BROADCASTING` |
| 29 | C2 minor | constant x now raises | `_qr_solve` rank check | applied: SA1, SA-G12 |
| 30 | C2 minor | fixed-seed KS pinning | — | applied: Bonferroni per statement, no p pin, numpy-only draws, spawn order |
| 31 | C2 minor | labels for Alignment, NormalScenarioGrid, annualize, planted panel | — | applied: §0.5 table, exemptions |
| 32 | C2 minor | `n_factors` q with T ≤ N; MP atom | — | applied: `n_assets`, `marchenko_pastur_atom`, SA-G3 |
| 33 | C2 minor | `simulate_heston_world` params / lam | `HestonParams.__post_init__`, `simulate_paths` rule | applied |
| 34 | C2 minor | B-L interior and underflow threshold | — | applied: \|d\| ≤ 3 band; one φ < 1e-300 threshold (BA4, BA-G7) |
| 35 | C2 minor | ID-G8 runtime and reference law | 0.6 ms per HAC OLS | applied: 200-rep non-slow twin, normal reference, cov="classical" |
| 36 | C2 minor | on-disk scans of half-built files | `pkgutil.iter_modules` in P3 / P5–P7 infra | applied: §13.4 importable-on-disk rule, §11 wording |
| 37 | C2 minor | literal rules (365/307, 10000) | — | applied: `TRADING_DAYS_1900`, `10**j` ladders |
| 38 | C2 minor | bit-identity needs fixed-shape windows | — | applied: SA6, ID-G2 |
| 39 | C2 minor | polished vs exact tautological | — | applied: labelled support identification (MV-G9, G10) |
| 40 | C2 minor | GR-G10 SkewBeta-without-rule tautological | `rule` is a required field | applied: duck-typed / empty-rule cases |
| 41 | C2 minor | ID4 vega drop under 1e-12 noise | QR rank tolerance | applied: iv = σ exactly; sd threshold |


---

## Amendments after review (2026-11-30)

The G10 integration and the Phase 8 independent review (five areas, 26 findings: 4 major, R2-1, R3-HV-01, R4-IG-01
and R4-IG-02, and 22 minor) with its fix round changed the statements below. All findings are fixed tests-first
except R5-DG-04 (reverted to keep FG2; item 27) and R5-DG-02 (a documented gap; item 26), both open owner questions in
`CHANGELOG.md` v0.9.0. The body above is kept as the builders used it; where the body and this section disagree, this
section (and the code, tests and `docs/conventions.md` §13) win. Each item names the sections it amends, the finding or
build report, and the regression tests that pin the new behaviour (paths under `src/dlab/tests/`). One review finding is
a spec error with numeric evidence and became ERRATA **GV-35** (item 21, "Review-round additions" in `specs/ERRATA.md`);
the BA-18, GV-12 and MK-10 refinements are review-round clarifications without new ids.

0. **Header, §1.1, §13 — branch and commit.** Phase 8 was built, reviewed and closed out on the orchestration branch
   `spec-integration/auto` (which carries the Phase 7 commit 15e29e9, v0.8.0). One local commit at close-out, no push.
1. **§12.1 — `first_passage` is not a package export (G10).** `first_passage` is both a submodule of `dlab.bachelier`
   and a function in it; exporting the function would rebind `dlab.bachelier.first_passage` from the module to the
   function and break §11 ("no package re-exports a function under one of its own submodule names") and every caller
   that imports the module. The function stays namespaced as `dlab.bachelier.first_passage.first_passage`. Tests:
   `infra/test_p8_imports.py::test_new_package_all_is_the_contract_export_list`,
   `infra/test_p8_imports.py::test_no_package_reexports_a_function_under_a_submodule_name`.
2. **§0.5 label table (build reports B7, B8, G10).** `RegimeTimeline` carries `measure="Q"`, not ("Q", "P"): no P input
   (σ_σ) enters the timeline. `DgGraphData` is measure-free (empty `measures`) and is exempted by name next to
   `RelationshipGraph`, `EdgeVerdict` and `NormalScenarioGrid`. `PShockSample` carries its P label in the field
   `distribution_measure` plus a `measure` property. Tests: `regimes/test_regime_timeline.py::test_labels_and_units`,
   `infra/test_p8_labels.py::test_measure_free_exemptions_are_by_name`,
   `risk/test_var_labels.py::test_sample_carries_the_generator_p_label`.
3. **§10.1, VR-G3, §12.2 deviation (19) — Taylor levels (build report B9).** The exposure engine's level A is
   (delta, gamma, vega, theta), so with zero vol shocks A = Δ·dS + ½Γ·dS² + Θ·h (it already includes gamma) and B = A +
   charm·dS·h. "A = delta + theta" cannot be produced; `var_taylor["A"]` / `["B"]` are the engine levels, and the VR-G3
   rule is tested as abs(A − full) ≤ 5e-3 and abs(B − full) ≤ 5e-3 (both below the oracle's delta + theta gap 0.157).
   Tests: `risk/test_var_report_bs.py::test_vr_g3_engine_taylor_levels_are_delta_gamma_theta_and_plus_charm`,
   `risk/test_var_report_bs.py::test_vr_g3_taylor_rule`.
4. **§7.2 ID-G3, ID-G5 — tolerances (build report B6; ERRATA GV-12 review-round clarification).** The per-horizon R1
   bands 2e-4 / 1e-3 hold only for one low seed; over 200 seeds the 99th percentile is 1.39e-3 / 4.90e-3 / 1.24e-2 at
   5 min / 1 h / 1 d. The bands are 2.5e-3 / 8e-3 / 2e-2, plus a higher-order-design check (Δ, Γ, Θ within 1e-4 /
   1e-3 / 5e-3). ID-G5 asserts the correlation thresholds and a median relative deviation ≤ 5% instead of the
   per-bucket 10% band in the Monte Carlo world. Tests:
   `identification/test_r1_bs_world.py::test_r1_recovers_unit_loadings_within_the_per_horizon_bands`,
   `identification/test_r1_bs_world.py::test_higher_order_design_identifies_delta_gamma_theta_tightly`,
   `identification/test_r2_r6_linear_world.py::test_mc_linear_world_correlations`.
5. **§7.1 — trading-clock coordinates (build report B6, G10).** `AttributionPanel.from_arrays` gains the keyword-only
   optional `trading_time` and `trading_tau` (sessions): a trading clock cannot be derived from UTC timestamps without
   an exchange session calendar. `build_pairs(clock="trading")` raises naming `clock` when they are absent.
   `PairSet` units cover `moneyness_edges`, `maturity_edges` and `sessions_per_year` (G10). Tests:
   `identification/test_panel.py::test_trading_clock_coordinates_come_together_and_are_stored`,
   `identification/test_pairs.py::test_calendar_clock_uses_act365f_and_trading_clock_needs_coordinates`,
   `infra/test_p8_labels.py::test_units_cover_every_numeric_field`.
6. **§0.3 DG2 — hypergeometric ladder (build report B8).** Edge 7 uses an urn of N = 10·k (N = 100, 1000, 10000,
   written without the literal 10000), as the DG-G4 table, the oracle and ERRATA GV-32 have it; the DG2 prose "N =
   100·k" disagreed with its own table. Test:
   `dgraph/test_relationships.py::test_ladder_is_built_as_powers_of_ten_and_edge7_uses_n_equal_10k`.
7. **§0.3 BA7, §2.2 BA-G14 — normal IV bands (R1-BA-01, R1-BA-03; ERRATA BA-18 review-round clarification).** The ATM
   closed form is taken only when abs(F − K) ≤ 1e-14·max(1, abs(F), abs(K)) **and** abs(F − K) ≤ 1e-14·v·√(2π); cells
   whose σ_T is of the size of the band are solved by Newton (they returned a vol 6–12% wrong coded "ok"). An ITM price
   whose time value is ≤ 4·eps·abs(p/DF) returns 0.0 "at_lower_bound". Tests:
   `bachelier/test_implied_normal.py::test_atm_band_does_not_ignore_a_moneyness_comparable_to_sigma_t`,
   `bachelier/test_implied_normal.py::test_exact_atm_still_takes_the_closed_form`,
   `bachelier/test_implied_normal.py::test_price_equal_to_the_typed_intrinsic_is_at_lower_bound`,
   `bachelier/test_implied_normal.py::test_lower_bound_band_does_not_swallow_real_time_values`.
8. **§3.1 `hedging_illustration` — futures tailing (R1-BA-02).** The hedge uses exact tailing
   e^{−r(T − t_{k+1})}·Φ(d_k); the gross P&L no longer depends on `financing_rate` (the review case at N 8, r .2, μ 40
   moves from about −1.93 to about −1.18). Test:
   `bachelier/test_lab_mc.py::test_exact_futures_tailing_makes_the_gross_pnl_independent_of_the_financing_rate`.
9. **§0.3 BA9 — unknown keywords on the api route (R1-BA-04).** `dlab.price(..., model="bachelier")` raises ValueError
   naming an unknown keyword (with a `sigma_n` hint for `sigma`) instead of a TypeError. Test:
   `bachelier/test_api_route.py::test_unknown_keyword_raises_value_error_naming_it`.
10. **§0.3 MV3, §4.2 — rank-deficient Σ and the KKT rounding bound (R2-1 major).** On a rank-deficient Σ (T ≤ N, MK-14)
    `gmv`, `efficient_frontier` and `solve_target(method="slsqp")` return the zero-variance optimum instead of "failed"
    with NaN; `kkt_residuals` and the polish step measure stationarity and slack net of the rounding bound
    8(N + 2)·eps·max(abs(Σ)·abs(x)). Tests: `meanvar/test_singular_sigma.py::test_gmv_zero_variance_on_singular_sigma`,
    `meanvar/test_singular_sigma.py::test_frontier_on_singular_sigma`,
    `meanvar/test_singular_sigma.py::test_gmv_singular_failure_rate_seed_sweep`.
11. **§0.3 MV4, MK-25 — endpoint with more than 12 tied assets (R2-2).** The sub-problem point is KKT-verified; if it
    fails the check the endpoint is "failed" with NaN weights and `diagnostics["failure"]`. Tests:
    `meanvar/test_singular_sigma.py::test_endpoint_tie_slsqp_subproblem_kkt_gate`,
    `meanvar/test_singular_sigma.py::test_endpoint_subproblem_unverified_raw_point_fails`.
12. **§4.2 MV-G3, Appendix A — exact compound annualization (R2-5 and the integrator's oracle fix; ERRATA MK-10
    review-round clarification).** `annualize(method="compound")` is cancellation-free; the MV-G3 golden is E
    0.10603311665110604, V 0.031192247903151126 (exact rational arithmetic, rounded once), replacing
    0.10603311665109372 / 0.031192247903120363. Tests: `meanvar/test_annualize_exact.py::test_mv_g3_scalar_exact`,
    `infra/test_p8_oracle_meanvar.py::test_mk10_compound_is_cancellation_free`.
13. **§0.3 SA4 — bulk rescaling on short panels (R2-3).** `n_factors(rescale_bulk=True)` counts the N − T structural
    zero eigenvalues when T < N (σ² was inflated by about q). Tests:
    `statarb/test_factor_count_short_panel.py::test_pure_noise_short_panel_bulk_sigma2`,
    `statarb/test_factor_count_short_panel.py::test_planted_factor_short_panel_not_lost`.
14. **§0.3 SA1 — the EC7 drift claim (R2-4).** The "≤ 1e-12 relative" drift does not hold for α on level-2000 data
    (2.27e-11). `ols_hedge_ratio` now centres the data before the regression (closer to exact arithmetic) and
    `half_life` uses log1p of the centred slope (up to about 4e-12 relative change). Tests:
    `statarb/test_hedge_accuracy.py::test_ols_hedge_ratio_exact_on_levels`,
    `statarb/test_hedge_accuracy.py::test_half_life_slow_spread_exact`.
15. **§0.3 VR3 — fit origin after the as-of date (R3-HV-01 major).** A fit whose origin is after `snapshot.as_of`
    gives `point_in_time=False`, reason `"fit_after_asof"` (added to `PIT_REASONS`), lookahead
    `"fit_origin_after_as_of"` and `diagnostics["fit_origin_check"]`; an integer-index origin is recorded as
    unverified. Tests: `risk/test_var_fit_origin.py::test_fit_ending_after_the_as_of_date_is_not_point_in_time`,
    `risk/test_var_fit_origin.py::test_fit_ending_on_the_as_of_session_is_point_in_time`,
    `risk/test_var_fit_origin.py::test_integer_origin_is_recorded_as_unverified`.
16. **§10.1 — one full revaluation (R3-HV-04).** `var_report` revalues the full sample once; later Taylor levels come
    from a 5-shock probe with a fallback to a full revaluation, recorded in `diagnostics["revaluation"]["calls"]`.
    Tests: `risk/test_var_taylor_cost.py::test_the_full_sample_is_revalued_once`,
    `risk/test_var_taylor_cost.py::test_a_failed_probe_check_falls_back_to_a_full_call`.
17. **§5.1 `log_return_density` — node sets per group of cells (R3-HV-02).** Only cells that cannot resolve within
    `max_nodes` come back NaN; `n_nodes` is the largest count over groups and `n_node_groups` is new. Test:
    `heston/test_h93_density_cells.py::test_a_far_tail_cell_does_not_turn_resolvable_cells_nan`.
18. **§5.1 H93 plot data — strike on a supplied grid (R3-HV-03).** `h93_fig2_data` / `h93_fig4_data` require a
    strictly increasing `S_grid`; `atm` is the difference at S = K exactly, with `diagnostics["atm_source"]`. Tests:
    `viz/test_heston93_grid_policy.py::test_s_grid_must_be_strictly_increasing`,
    `viz/test_heston93_grid_policy.py::test_atm_is_the_diff_at_the_strike_when_k_is_off_the_grid`.
19. **§10.1 VRP-history template — persisted point-in-time status (R3-HV-05).** `risk_vrp_records` writes
    `point_in_time` and `lookahead` per row and the dict route requires them (older rows raise naming `rows`); the
    caption states the status (`risk_f4_vrp_history.png` regenerated). Tests:
    `viz/test_risk_vrp_pit.py::test_records_carry_point_in_time_and_lookahead`,
    `viz/test_risk_vrp_pit.py::test_records_without_the_point_in_time_fields_raise_naming_rows`.
20. **§5.1 `log_return_cumulants` — error message (R3-HV-06).** The n / n_fft error names both arguments. Test:
    `heston/test_h93_input_policy.py::test_n_too_large_for_n_fft_names_both_arguments`.
21. **§0.3 ID5, §7.1 R2 / R5 / R6 — the unfinanced residual (R4-IG-01 major; ERRATA GV-35).** The spec's financed y
    with the BSM Θ counts the financing twice (+11% median Γ̂ bias and 18 of 24 false rejections at r .05). R2, R5 and
    R6 regress ΔV − ΔΔS − νΔσ − ΘΔt (equal to the body at r = 0); the oracle `_p8_oracle.ident` uses the same
    residual. Panel y keeps the contract definition, which omits the short-stock dividend (R3's y/V0 carries
    +qΔS0Δt/V0; open owner question). Tests:
    `identification/test_r2_carry.py::test_bs_world_with_carry_has_no_spurious_gamma_rejections`,
    `identification/test_r2_carry.py::test_deterministic_gamma_hat_with_carry_matches_unfinanced_oracle`,
    `infra/test_p8_oracle_ident.py::test_linear_world_with_carry_uses_the_unfinanced_residual`.
22. **§7.1 R3 — zero option prices (R4-IG-02 major).** R3 excludes pairs with V0 ≤ 0, reports `nobs`,
    `n_excluded_zero_V` and `exclusion_rule`, and emits no RuntimeWarning; the status `non_finite_y_over_V` is removed.
    Tests: `identification/test_r3_zero_price.py::test_r3_excludes_zero_price_pairs_without_warning`,
    `identification/test_r3_zero_price.py::test_r3_all_zero_prices_is_nan_with_reason`.
23. **§0.3 ID5, GR2 — one SkewBeta rule (R4-IG-03).** `identify` and the shadow surfaces share the duck-typing rule and
    refuse a missing β label, a blank rule, more than one label and any label other than
    `"Q-model:smile_dynamics:<rule>"` (including `"P"`), raising naming `spot_vol_beta`. Tests:
    `identification/test_identification_input_policy.py::test_identify_refuses_malformed_skew_beta`,
    `greeks/test_shadow_surface.py::test_malformed_skew_beta_is_refused_like_identify`.
24. **§8.1 `regime_map` — zero quantity (R4-IG-04).** With quantity × multiplier = 0 `flip_sessions` is NaN; the flip
    line is NaN in spot columns where R is NaN throughout (`diagnostics["flip_line_undefined_columns"]`,
    `["flip_line_note"]`). Tests: `regimes/test_regime_map.py::test_map_zero_quantity_has_no_flip_line`,
    `regimes/test_regime_map.py::test_map_flip_line_is_nan_only_in_all_nan_columns`.
25. **§9.2 — tests that can fail (R5-DG-01, R5-DG-03, R5-DG-05, R5-DG-06; tests only).** The Bonferroni pass rule, the
    loc / scale parameters reaching the sampler, the Kendall cross-check and anchored `match=` patterns now have tests
    that fail on a mutant. Tests: `dgraph/test_a10_bonferroni.py::test_controlled_p_against_the_bonferroni_threshold`,
    `dgraph/test_sampling.py::test_location_and_scale_parameters_reach_the_stream`,
    `statarb/test_t4_planted.py::test_sa_g16_window_bias_vs_kendall_fast`.
26. **§0.1 R3, §9.1 `sample_node` — seed=None replay gap (R5-DG-02; open owner question).** The frozen
    `sample_node(...) -> np.ndarray` cannot return the fresh entropy drawn for `seed=None`, so that draw is not
    replayable; the docstring says so and the code is unchanged. Options for the owner: accept the gap, refuse
    `seed=None`, or a variant that returns the seed. Test:
    `dgraph/test_sampling.py::test_seed_none_replay_gap_is_documented`.
27. **FG2 vs §13.4 — quick notebook runs (R5-DG-04 reverted; open owner question).** FG2 makes the `*_QUICK=1` runs the
    non-slow smoke test, but every Phase 8 quick run takes 10–28 s (and three earlier ones 6.5–22 s), above the
    §13.4 5 s rule. FG2 is kept for all ten notebooks; the alternative is to mark every quick consumer slow.
28. **§9 figures — axis units (R5-DG-07).** `plot_dg_d5`, `plot_dg_dashboard`, `plot_vf_paths`,
    `plot_vf_term_structure` and `plot_vf_dashboard` show units and the measure label on their y axes; six committed
    PNGs were regenerated. Tests: `viz/test_dgraph_figures.py::test_d5_axes_carry_units_and_the_measure_label`,
    `viz/test_volforecast_figures.py::test_v1_v2_axes_carry_units`.
29. **§1.1, §14, §15 q22 / q24 — status at close-out.** The defaults stand (none of the Phase 7 owner-gated items is
    built; `vol.implied_vol` is not converted). Because the owner has not answered, the close-out records these items
    as **owner-gated, pending** (not "deferred (owner default)") in `docs/TRACEABILITY.md` (TR-P7-38) and in
    `CHANGELOG.md` v0.9.0; the plan is marked complete with that note.
30. **§12.3 — errata coverage.** The Phase 8 "Errata coverage" paragraph in `docs/TRACEABILITY.md` was checked by
    script at close-out against the Errata column of every TR-P8 row it names; `tools/trace_check.py` validates that
    every cited id exists in `specs/ERRATA.md`. The planned G10 pin edit (runbook §8: add the §12.3 coverage id sets
    to `tools/trace_check.py`) was not made; coverage of BA-01…28, MK-01…25, GV-02/04/13/14/16/21, HP-34,
    MS-37…40 and GV-31…35 was checked by script at close-out (0 uncovered).
