> Archived Phase 4 build contract (revision 3, 2026-11-24; archived 2026-11-24 at close-out). Cited by Phase 4 module docstrings as "contract §n" or "Phase 4 interface contract §n"; deviations found in the build and review are recorded in CHANGELOG.md (v0.5.0), IMPLEMENTATION_PLAN.md §4 Phase 4 and docs/TRACEABILITY.md. `<repo>` is the repository root and `<scratch>` the build session's scratch directory.

# Phase 4 interface contract — Defined-outcome structures engine (binding for every Phase 4 builder)

Repo: `<repo>` (package `dlab`). Branch `spec-integration/phase-4`. The lead creates it
from `spec-integration/phase-3` once the Phase 3 close-out commit exists. Read AGENTS.md first; this file adds the Phase 4
specifics.

- **Plan of record:** IMPLEMENTATION_PLAN.md §2.2 (layout: `structures/` definitions, marks, pricing, roll, mark,
  sensitivity, scenarios), §2.4 (`StructureTerms`), §3 (cards `structures.*`), §4 Phase 4, §5 (tiers, tolerances),
  §7 (defaults), §8 (Phase 4 demo); owner decisions D6 and D7.
- **Conventions:** docs/conventions.md (§8 holds the Phase 3 rules, which stay in force).
- **Requirements:** specs/SPEC_DEFINED_OUTCOME_STRUCTURES.md and specs/COMPONENT_CATALOG.md cards DO.C01–DO.C18 in scope
  except DO.C03, DO.C07, DO.C14 and DO.C17 (deferred, §14). DO.C19 is optional and deferred.
- **Corrections:** specs/ERRATA.md section DO (DO-01 … DO-24, the stale-claims table, the reader flags, the verified-correct
  MC8/MC9), the Phase-1 stale claim on the deep-leg IV, and the §0.4 entries below. Read them before coding: the specs are
  requirements, not truth (D8: never edit `specs/SPEC_*`).

The public Phase 2 and Phase 3 APIs (§0.6) are stable. Rely on nothing else.

**Revision 1 (2026-11-24).** Three readers produced it: requirements, inventory and golden verification. Every number in
this contract was re-measured read-only on the Phase 3 tree, with an independent scipy-only oracle
(`<scratch>/p4_design/oracle.py`) and the repo's Lewis oracle. dlab agrees with every oracle cap to ≤ 1.1e-14.

**Revision 2 (2026-11-24).** Two critics (completeness; feasibility/architecture) re-verified about 70 golden values
(all match). They raised 4 blockers (3 distinct), 10 majors and 27 minors, merged into 37 rows in Appendix B. The
architect re-checked each one (`<scratch>/p4_design/r2_verify.py` plus the critics' probes `c1`–`c5` and `crit_*`).
Appendix B (Critique log) lists every item with its disposition. The main changes:
- `solve_plug` validation no longer rejects the default `buffer_start = 1.00` (§6).
- The deep-leg guard compares with an exact reference where one exists. For `bs_iv` engines that is the BS closed form
  at the leg's σ. Forward intrinsic remains only for model-parameter engines, and there it is labelled a negligibility
  assumption (S5, §5.2, DO-26 rewritten).
- A `t_elapsed`-only clock stamps the instant it implies, not the trade date (§2.3).
- New: typed exceptions (§1.1), `compare_engines` keyed by name (§8), one instant helper (S4), the measure-label fixes
  (§0.5), the SPEC §6 edge-case tests (§6, §7), a T4 recovery test (§6), and the gate fixes (§13.2).

**Revision 3 (2026-11-24, review/fix round).** Five area reviews (R1 definitions/bridge/fixtures, R2 marks/pricing,
R3 roll, R4 mark/sensitivity/scenarios, R5 viz/notebook/tests) raised 2 majors and 40 minors; the fixers and the
integrator closed them. Contract changes (each also edited in place below):
- §0.3 S5, §5.1, §15 #5(b): the FDM deep-leg error is the PDE's spatial truncation error,
  eps = S e^{−qT} T dx² [(r − q)/6 − σ²/24]; the "σ√T ≤ 0.5 / 0.6" domain was wrong both ways (R2-F1). The lattice
  domain shrinks with S (R2-F5). ERRATA DO-26 restated.
- §5.2: `DeepLegCheck.diagnostics` (engine_nan, engine_warnings) records a NaN deep price's engine cause (R2-F2);
  `DeepLegError` explains "vs_reference" by cause (NaN vs method error). Marks refuse numpy masked arrays (R2-F3).
- §2.3, §3.1: on the term_years clock the clock ends at trade_instant + T_term on every path, and `structure_book`
  checks T against the structure's own clock (R1-01, R1-02); `Clock` enforces its field relations (R1-03).
- §6: brentq runs at xtol_eff = min(xtol, ½·BUDGET_RTOL·min(ref, L)) (`diagnostics["xtol_effective"]`; ERRATA
  DO-12 clarification; R3-01); step 3 requires the S5 price to equal C_d (R3-06); a NaN error quotes the engine's
  texts. §5 marks spy: the deep_check re-query is its own phase.
- §7, §9: `mark_curve` and `structure_scenario_grid` refuse the engine-error kinds ("vs_reference", "arbitrage")
  before pricing and record "negligibility"; `StructureGrid.deep_leg_ok`; nested diagnostics read-only (R4-01,
  R4-03).
- §8: the direction formula is ERRATA DO-27 (refines DO-16; R4-02).
- §11: prices-only reconciliation mode; the runbook exists (R3-04, R3-05, R5-15).
- §12: the fixtures-import test purges the module first (R5-09); the F6 plug zone is computed (P4 deviation #14,
  R5-12); T3 headers in vol points (R5-13).

**Notation.**
- `= EMPTY` means a read-only empty mapping (`types.MappingProxyType({})`).
- "Per share" means per unit of the structure: one share-equivalent of each leg, i.e. per reference share of the fund.
- `M` is the contract multiplier (100). N = side·contracts·M is a leg's signed units of underlying.
- `L` is the strike-setting level and `ref` the budget reference.
- `bp` = 1e-4 of cap (decimal).

---

## 0. Decisions in force

### 0.1 Owner decisions carried (implement exactly)
- **D1–D8** (IMPLEMENTATION_PLAN "Owner decisions"). In Phase 4:
  - **D2** numpy + scipy core. matplotlib only in `dlab/viz` and `notebooks/`, lazily. pandas only in
    `dlab/data/io.py`. The spec's `[viz]` / `[io]` extras do not exist: use `[plot]` (and `[data]`).
  - **D5** display theta is per calendar day (÷365).
  - **D6 (cap basis).** `solve_plug` takes both `reference` and `strike_setting_level`, through the terms object
    (§2.2). Strikes come off the strike level L. The cap is reported against both, and the strike level is primary:
    `cap_vs_level = K_c/L − 1` (primary), `cap_vs_reference = K_c/ref − 1`.
  - **D7 (cash sleeve).** The sleeve accrues (1−m)·ref·exp(r_sleeve·t). The default r_sleeve is the pricing rate. An
    optional expense drag is allowed (form fixed in S2). D7's S0 is read as the budget reference `ref` (S0 := ref).
    This is recorded as a P4 deviation (§13.1), because S1 keeps the pricing spot separate.
  - **D8** specs are immutable; corrections go in ERRATA.
- **R1 return shapes.** All-0-d input gives Python floats. Any input with ndim ≥ 1 gives arrays of the broadcast shape;
  shape (1,) stays (1,). This applies to marks, `PackagePricer.price`, `leg_sigma` and `sleeve_value`. Use
  `dlab._util.arrays` (`all_scalar`, `as_float_array`, `to_output`).
- **R2** Dirac gamma is NaN plus a warning. It propagates as missing (L10) and is never filled.
- **R3** default seed. The structures path has no RNG (S12), so no structures function takes `seed`.
- **Execution decision (2026-11-23).** Phases run back to back. At close-out the lead makes one local commit on
  `spec-integration/phase-4` and never pushes. Builders never commit.

### 0.2 Carried lead defaults (Phase 2 and Phase 3; unchanged)
- **D-inf**: ±inf in a numeric input raises ValueError naming the argument.
  - Every numeric structures input is a contract term or a market input, so NaN raises too.
  - The exceptions are arrays passed to marks, pricers and payoff grids, where NaN propagates cell by cell.
- **D-measure**: every pricer sets `PricingResult.measure` and `model_id`; structures copy them.
- **Phase 3 L-rules that apply here:**

| rule | what it means for Phase 4 |
|---|---|
| L1 | ACT/365F, caller-supplied UTC instants, no time-zone conversion |
| L4 / L4a | Sticky-strike per-contract BS IV. Merton and Heston vol states come from `PricerSpec.params` and are frozen |
| L6 | The Book holds Option and Equity rows only (S10 closes the P4 deferral) |
| L7 | `expiry_at` |
| L9 | Book outputs are arrays |
| L10 | Missing propagates; no `nansum` / `nanmean` |
| L11 | vol_basis mixing raises; vol shocks on model-parameter rows raise; spot-only grids run for every basis |
| L16 | matplotlib exists only in `.venv` (`[plot]`); the numpy-1.26 venv is `[test]` only |

### 0.3 Phase 4 lead defaults (reported to the owner, changeable; §15 lists the questions)
- **S1 Three levels (D6).** A structure has three independent levels:
  - the execution or pricing spot, held by the pricer and never inferred;
  - the budget reference `ref`;
  - the strike-setting level `L` (`strike_setting_level`; None means `ref`).
  Rules:
  - Budget = m·ref (SPEC §7 open item 2 default; plan card "Π(K_c) = m·reference").
  - Fixed strikes are ratio·L.
  - The brentq bracket ratios and the 10× expansion cap apply to L.
  - The pricing spot never silently defaults to `ref` or `L`.
  - The inception identity holds for any pricing spot: package = m·ref and NAV per reference share = ref, both to
    1e-8·ref.
- **S2 Sleeve (D7).**
  - Equation: `sleeve_t = (1−m)·ref·exp((r_s − e)·t)` per reference share.
  - `r_s` = the structure's `sleeve_rate`, or, when that is None, the pricing rate `r` of the call that values the
    sleeve, held constant over [0, t]. The source is recorded as `"terms"` or `"pricing_rate"`.
  - `e` = `expense_rate`, a continuous rate on the sleeve only, ≥ 0, default 0.
  - `t` = `year_fraction(trade_date, valuation)` (ACT/365F), or an explicit `t_elapsed`.
  - Cash is labelled `"traded"`.
  - The DO-04 static plateau values are the case r_s = 0, e = 0, which tests request explicitly with `sleeve_rate=0.0`.
- **S3 Term clock.**
  - T_term = `term_years` if given (override; recorded `clock="term_years"`), else
    `year_fraction(trade_date, expiry)` (`clock="dates"`).
  - Ticket A by dates gives 364/365 = 0.9972602740; Ticket B gives 367/365 = 1.0054794521.
  - The T1/T2 mock anchors require `term_years=1.0`, passed explicitly (ERRATA reader flag).
  - Ticket A by dates is informational, not an anchor. With pricer T = 364/365 and `mock_skew(T=364/365)` (F =
    S0·e^{(r−q)·364/365}, re-anchored), the skew cap is 15.623342%. With F frozen at the T = 1 forward it would be
    15.624013%. Only the first is pinned.
  - Every solve and mark checks the pricer's T against the clock, with a tolerance of 1e-12 years. A mismatch raises
    ValueError naming both values, so T never comes from two inconsistent sources.
- **S4 Instants (one helper, owned by B1).**
  - `definitions.structure_instant(x, name) -> np.datetime64[us]` classifies its input exactly as dlab's own instant
    parser does, using only public pieces:
    - **Dates:** `datetime.date` (not datetime), a `"YYYY-MM-DD"` string (`parse_iso_utc(...)[1]` is True), and a
      `datetime64` with unit Y/M/W/D. These become `at_time(d, STRUCTURE_TIME_OF_DAY)`, where
      `STRUCTURE_TIME_OF_DAY = "20:00"` (UTC; 16:00 New York in EDT).
    - **Instants:** a `datetime.datetime` (aware → UTC; naive = UTC; this includes midnight), an ISO string with a time
      of day, and a sub-day `datetime64`. These become `to_utc_instant(x, name)`, unchanged. `at_time` is never called
      on them: it raises on timed strings and would silently move a midnight-UTC datetime to 20:00.
  - `BufferCapTerms` and `SetStructure` expose `trade_instant` and `expiry_instant` (properties via the helper). B3,
    B4 and B5 use those properties and `structure_instant(valuation, "valuation")`. They never re-classify inputs.
  - The same time of day is used for the valuation and the expiry, so date-based τ is whole days/365 regardless of DST.
  - The FLEX settlement instant (AM vs PM) is unstated (§15 #9).
- **S5 Deep-leg guard (ERRATA DO-14, DO-15, DO-26 as rewritten in revision 2).**
  - Every solve and mark checks the engine's deep call C(K_d) against a **reference** and records the result. The check
    runs before any cap is computed or compared.
  - It always records the forward intrinsic FI = S e^{−qT} − K_d e^{−rT} ("Q-model-free") and the implied deep put
    `deep_put_value` = C(K_d) − FI. The deep put is genuine value, not error. It is 0 at the mock, but 1.4794e-6 for
    the mock skew at slope 1 (σ(K_d) 0.901659), 2.2928e-5 for BS at σ 1.0, and 1.4712e-5 for Heston κ 1, θ .04, ξ 1,
    ρ −.9, v0 .04, T 1 (Lewis oracle).
  - Reference and tolerance (per share), by the pricer's `vol_basis`:

    | pricers | reference | tolerance | nature |
    |---|---|---|---|
    | `bs_iv`: BS marks, lattice | BS closed form at σ_leg = `pricer.leg_sigma(K_d, role="deep")` | `DEEP_LEG_ATOL` = 1e-6, absolute | exact reference. BSMarksPricer gives 0 by construction. The lattice error ∝ S (revision 3; R2-F5): CRR-801 holds to σ√T ≈ .95 at S0 but ≈ .9 at S 6000 |
    | `bs_iv`: FDM (PDE grid) | BS closed form at σ_leg | `DEEP_LEG_RTOL_GRID`·S = 1e-5·S (7.45e-3 at S0) | exact reference. The error is spatial, eps = S e^{−qT} T dx² [(r − q)/6 − σ²/24] (revision 3; R2-F1): validated at the mock carry for 301×200 with 0.05 ≤ σ ≤ 0.5, T ≤ 367/365, and on the auto grid for σ√T ≤ 0.5 with 0.25 ≤ T ≤ 5 (≤ 0.6 with 1 ≤ T ≤ 5) |
    | model parameters: Merton, Heston | forward intrinsic | `DEEP_LEG_ATOL` = 1e-6, absolute | **negligibility assumption** (deep put ≈ 0), not an identity |

  - Failure kinds (`DeepLegError.kind`, §1.1):
    - `"vs_reference"`: a `bs_iv` engine differs from the BS closed form.
    - `"arbitrage"`: a model engine has C(K_d) < FI − tol, which violates the no-arbitrage bound (the legacy Heston
      GL-160 gives −8.0345; DO-01).
    - `"negligibility"`: a model engine has C(K_d) > FI + tol. This may be genuine model put value (fat left tail). The
      message says so and points to `on_deep_leg="flag"`.
  - The check applies when ln(F/K_d) ≥ `DEEP_LEG_MIN_LOG_MONEYNESS` = 3.0. Otherwise it records `applicable=False`.
    The mock gives ln(768.23/7.4538) = 4.64.
  - Default `on_deep_leg="raise"` (raises `DeepLegError`). `"flag"` continues, sets `deep_leg_ok=False` on
    RollResult or MarkResult, and keeps `diagnostics["deep_leg"]`. Caps are reported normally. The legacy-Heston cap
    23.615758% is reported in that case, never pinned.
  - FDM keeps an engine-priced deep leg, so the method-check row measures the method: 16.2198%, not 16.2222%.
  - With the exact reference, all T1 residuals are unchanged (BS σ .16 deep put is 0.0 in float). The BS-marks
    anchors with high deep vol now pass: item 10 slope 1 and the F7 slope endpoint (15.3695%).
- **S6 Uniqueness pre-check (DO-06).**
  - Pricers with strike-dependent marks (`has_marks=True`, i.e. `BSMarksPricer`): C(K, σ_cap(K)) on a 400-point linspace
    over [K_lo, K_hi] must not increase by more than `MONOTONICITY_RTOL`·L = 1e-12·L between neighbours. Otherwise
    raise `MarksArbitrageError` (a ValueError; §1.1): "marks admit call-spread arbitrage on the bracket; plug may not
    be unique", with `.max_increase`, `.at_K` and `.grid`.
  - Engines without marks run only the 3-probe check that g increases at K_lo, (K_lo + K_hi)/2 and K_hi, where K_hi =
    bracket[1]·L. Models are arbitrage-free by construction, and the measured lattice and FDM curves are monotone.
  - A NaN met by the grid or a probe raises the step-2 NaN error.
  - When the upper bracket expands, the grid reruns on the final [K_lo, hi] (§6 step 8).
  - The check method and its ranges are recorded.
- **S7 Blotter IV.**
  - `iv` is None for role `"deep"` under every engine, and whenever the `implied_vol` code is `low_vega` or
    `at_lower_bound` or the value is NaN.
  - `iv_engine_code` always keeps the raw `implied_vol` code. `iv_code` is `"deep_leg_suppressed"` for role `"deep"`
    and equals `iv_engine_code` otherwise. This way `iv=None` never sits next to `iv_code="ok"`: the FDM deep leg sits
    3.36e-3 above the bound and inverts with code `ok`.
  - Engine codes for the deep leg (measured): BS and Merton `at_lower_bound` (the price equals the bound exactly in
    float, σ 0.0); CRR and Heston `low_vega`; FDM `ok`. Tests pin `at_lower_bound` only for the BS deep legs.
  - An IV inverted from a model price inherits the pricer's measure label (GP-27).
- **S8 Greeks are opt-in everywhere** (`greeks=False` default, including `mark_structure`; AGENTS hard rule beats SPEC
  §5.2 `greeks=True`).
  - Raw package Greeks are Σ side_i·g_i per share, carrying the engine's `vega_kind` / `vol_basis`.
  - Dollar Greeks come only from `dlab.exposure.aggregation.aggregate` on the structure Book (default
    `ConventionSet()`).
  - Greeks are never summed across engines.
- **S9 Vol move: sticky-strike.**
  - `LogMoneynessSkew.forward` is a frozen constructor argument (DO-17). `LogMoneynessSkew.at_forward(...)` computes
    F = S·e^{(r−q)T} once, visibly.
  - A spot bump never moves σ(K).
  - A rate re-solve states `reanchor_forward` explicitly; there is no default (§8).
  - Results carry `vol_move="sticky_strike"`.
- **S10 Structures as books (closes Phase 3 L6 / §13 "→ P4 structures").**
  - No new Instrument type. A structure is four European Option rows sharing `structure_id` in a
    `dlab.exposure.book.Book`, built by `structures.bridge`.
  - A buffer-fund outcome-period reset is a new `solve_plug` on the next period's terms; there is no reset engine.
  - `core.Position` is unchanged.
- **S11 Battery item 10 re-scope.**
  - QuoteLadder / LadderPricer are plan Phase 6. P4 item 10 is "marks safety":
    - (a) the DO-06 refusal of slope −3 marks;
    - (b) `PerLegMarks` refuses undeclared extrapolation.
  - The quote-ladder variant ships as a skipped test citing P6 (§10, §15 #6).
- **S12 Deterministic.** No Monte Carlo pricer adapters and no RNG anywhere in `dlab/structures`.
- **S13 Fixtures are tagged.**
  - `OBSERVED` (ticket fields, verbatim, never altered).
  - `INFERRED` (Ticket-B L = 739.17 per DO-11; the F5 r, q, slope, floor and forward; F2's S, T, r, q per DO-09).
  - `SPEC` (parameters the spec states for a synthetic example: F1; F2's three model parameter sets).
  - `PROPOSED` (the mock market and engine parameters: placeholders).
- **S14 No `structures/io.py`** (SPEC §7 item 6 undecided). A future adapter would live in `dlab/data/io.py` behind
  `[data]`.
- **S15 Anchors.**
  - Spec 4-dp strings are documentation.
  - Tests compare full-precision values from `tests/_p4_oracle.py` (§1.2), computed at runtime or taken from its
    constants, at |Δcap| ≤ 1e-8 (decimal). Two anchors sit within 0.6e-7 of a 4-dp rounding boundary: skew 15.675644%
    and T2 call 17.143854%.
  - A 4-dp string check is allowed only alongside the 1e-8 check.
- **S16 `BufferCapTerms` has no `strike_convention` field.**
  - The two conventions are two classes: `BufferCapTerms` (ratios, plug solved; Ticket A shape) and `SetStructure`
    (dollars, all four set; Ticket B shape).
  - `SetStructure.ratios()` converts. Recorded as an API deviation from SPEC §5.2 (§15 #16).

### 0.4 ERRATA entries the lead adds at kickoff (wave 0; trace_check validates ids)
Append to specs/ERRATA.md as `## Phase 4 additions (2026-11-24)`. Each item was measured by the Phase 4 readers with the
independent oracle, and the lead re-runs every number with `tests/_p4_oracle.py` before writing it.

**DO-25** · ADDITIONAL (L) · §4 T3 reading ("down-spot/up-vol is where the long puts work")
- *Issue:* Under the F5 sticky-strike marks the package is net short vega at every T3 spot. So up-vol loses in every
  spot row, including down-spot. Only "up-spot/up-vol is where the short cap fights the rally" holds as a sign
  statement.
- *Evidence:*
  - Setup: Ticket-B legs (7.39C+, 739.17P+, 665.25P−, 865.49C−) at 2026-07-18; spot 745.38; T = 307/365; r .042,
    q .0118; skew (.155, .55, .09) with F frozen at 745.38·e^{(r−q)T}; 206 contracts (M·contracts = 20,600);
    independent closed form.
  - At ds = −10% the P&L is −926,618.38 / −962,191.94 / −1,015,302.64 USD for dv = −3 / 0 / +3 vol points.
  - P&L(dv = −3) > P&L(0) > P&L(+3) in all 7 spot rows.
  - Package vega per share per 1.00 σ is −70.94 / −67.78 / −93.37 / −140.45 / −188.49 at ds = −10 / −5 / 0 / +5 / +10%.
  - At −10% the short 90% put (665.25) is near the money and its vega outweighs that of the long 100% put.
- *Correction:* Read the corners as "short vega throughout: up-vol hurts at every spot, most on the upside". Tests pin
  cell values and the row ordering, never corner signs from the prose.

**DO-26** · ADDITIONAL (M) · refines DO-14 (correction "assertion |C(K_d) − (S e^{−qT} − K_d e^{−rT})| < 1e-6 in every
pricer adapter"), DO-15 ("verify every engine's deep-leg price equals forward intrinsic") and the plan card
`structures.pricing`
- *Issue:*
  - (1) C(K_d) = forward intrinsic (FI) is a **negligibility assumption**, not an identity. The implied deep put
    C(K_d) − FI ≥ 0 is genuine value whenever the deep leg's vol is high or the model has a fat left tail. A two-sided
    1e-6 test against FI therefore refuses correct prices.
  - (2) A 1e-6 absolute tolerance is infeasible for the PDE engine. Its error on the 1%-strike call is about 1e-3 at
    the T1 grid and grows with σ.
- *Evidence* (K_d = 0.01·S0; S0 745.38, r .042, q .0118; independent oracle and the repo Lewis oracle):
  - Genuine deep put C − FI from correct prices:

    | case | C − FI |
    |---|---|
    | BS at T 1, σ .16 / .5 / .8 | 0.0 / 0.0 / 3.02e-8 |
    | BS at T 1, σ .9 | 1.4022e-6 |
    | BS at T 1, σ 1.0 | 2.2928e-5 |
    | mock LogMoneynessSkew (.16, slope 1, .09), σ(K_d) 0.901659 | 1.4794e-6 |
    | Heston mock params (κ 2, θ = v0 .0256, ξ .5, ρ −.7), T 5 | 1.8007e-6 |
    | Heston κ 1, θ .04, ξ 1, ρ −.9, v0 .04, T 1 | 1.4712e-5 |
    | same Heston, T 2 | 8.8806e-4 |

    dlab's adaptive Heston agrees with the Lewis oracle to ≤ 1.8e-12 at these points. Its deep put equals the
    residual exactly (call − put − FI = 0.0).
  - T1 engine minus FI (all residual-vs-reference values are identical, because BS σ .16 gives C − FI = 0.0 in float):

    | engine | residual |
    |---|---|
    | BS | 0 |
    | Merton | −2.3e-13 |
    | Heston adaptive | 4.4e-12 |
    | CRR-801 | 4.06e-11 |
    | LR-801 | 5.17e-11 |
    | FDM CN 301×200, per strike | +3.3606e-3 |
    | FDM 401×200 | +1.89e-3 |
    | FDM auto grid | +1.89e-4 |
    | legacy Heston GL-160 | −8.0345 |

  - FDM 301×200 residual / (1e-5·S) at T 1 is +0.49 / +0.45 / +0.17 / −0.88 / −4.66 for σ .10 / .16 / .30 / .50 /
    .80. These ratios are identical at S = 100, 745.38 and 6000, so the error is scale-free in S and depends on σ.
    [Superseded in revision 3 (R2-F1): the ratio is scale-free in S, but σ does not set it alone. The error is
    spatial, eps = S e^{−qT} T dx² [(r − q)/6 − σ²/24], so the carry, T and n_space drive it too. See §0.3 S5 and
    ERRATA DO-26 "Review round".]
    - At T 307/365: σ .5 gives −0.71 and σ .6 gives −1.44.
    - On the auto grid: T 1 σ .6 gives −0.88, T 1 σ .8 gives −2.62, and T 307/365 σ .8 gives −2.09.
    - So 1e-5·S holds for σ√T ≤ 0.5 at 301×200 and σ√T ≤ 0.6 on the auto grid. CRR-801 stays ≤ 2.6e-8 at every σ.
      [Superseded in revision 3 (R2-F1, R2-F5): σ√T does not bound the PDE error. At 301×200, T 2 σ .10 (σ√T
      0.14) gives +1.015 and T .25 σ .9 (σ√T .45) gives −1.13, both refused. The validated domain at the mock
      carry is 301×200 for 0.05 ≤ σ ≤ 0.5 and T ≤ 367/365, and the auto grid for σ√T ≤ 0.5 with 0.25 ≤ T ≤ 5
      (≤ 0.6 with 1 ≤ T ≤ 5). The lattice error ∝ S: CRR-801 at S0, T 1, σ 1.0 is −1.057e-6, above 1e-6. See §0.3
      S5 and ERRATA DO-26 "Review round".]
  - With FDM's deep leg replaced by FI, the FDM cap is 16.222155% (+0.40 bp vs BS flat) instead of 16.219805%
    (+0.16 bp).
- *Correction:* Check the deep leg against an exact reference where one exists:
  - `bs_iv` engines (closed form, lattice, PDE): compare with the BS closed form at the leg's σ. This includes the
    genuine deep put. Tolerance 1e-6 absolute for the closed form and lattices; 1e-5·S for PDE grids (validated
    domain above; outside it, use a finer grid or `on_deep_leg="flag"`).
  - Model-parameter engines (series, characteristic function): compare with FI at 1e-6, stated as a negligibility
    assumption.
    - A negative residual beyond tol is an arbitrage violation (engine error; DO-01).
    - A positive residual may be genuine model put value. Refuse by default and allow an explicit flag that records
      it.
  - Always report the residual and the implied deep put, and run the check before any cap comparison.
  - Keep the FDM deep leg engine-priced, so the method-check row measures the method.

**Clarifications (no new id):**
- **DO-02.** Since Phase 2 the FDM default grid is auto-sized (`n_space=None`) and gives plug 866.2904 / cap 16.221316%
  (+0.31 bp), so "default 401 gives 16.2202%" is stale. The T1 row needs `n_space=301, n_time=200` passed explicitly,
  one strike per call.
  - Chain-vectorized error: puts at K = [K_d, S0, 0.9·S0, 866.0] in **one** `finite_difference.price` call at
    301×200, minus the BS closed form, give 0.0 / −0.2547 / −0.0965 / +0.0815.
  - Per-strike FDM minus BS gives ≈0 / −6.498e-3 / −9.371e-4 / −7.808e-4.
  - On the auto grid, chain minus BS gives −0.0 / −0.0143 / −0.0035 / +0.0018.
  - The chain error depends on the K vector, because K_d widens the grid. Measured with dlab
    `finite_difference.price`; the lead re-measures before writing.
- **Phase-1 stale claim (deep-leg IV).** Under BS at K_d = 0.01·S, the deep call price equals the lower bound exactly in
  float. `implied_vol` therefore returns code `at_lower_bound` with σ 0.0 (Ticket-A inception: K 7.4538, T 1, σ_leg
  0.567913; F5: K 7.39, T 307/365, σ_leg 0.550489). `low_vega` arises only when an engine's deep price sits above the
  bound (CRR, Heston); FDM gives `ok`. S7 reports `iv=None` in all cases.
- **DO-05.** The flat-16% variant in the evidence has per-leg deltas +0.988269 / −0.389438 / +0.174822 / −0.248284,
  total 0.525369 (plug 866.267118; d1 = −0.6705 at K = 866.27), not −0.258 / 0.516. The skew correction (+0.988 /
  −0.390 / +0.189 / −0.241, Σ 0.546) stands.
- **DO-04 / DO-18 / DO-19 under D7.**
  - General plateaus:
    - upside = (K_c − K_d + sleeve_T)/ref − 1;
    - buffer = (K_a − K_d + sleeve_T)/ref − 1;
    - shift below K_b = (K_a − K_b − K_d + sleeve_T)/ref.
  - Mock skew, r_s = r = 4.2%, T = 1: sleeve_T = 8.62861482 (= 0.0115761·S0), giving 15.833257% / +0.157613% /
    +10.157613%.
  - DO-04's 15.785644% / +0.110000% / +10.110000% are the r_s = 0 case.
- **DO-24 / DO-11 under D6.** Ticket-B terms: T 367/365; strikes 0.01 / 1.00 / 0.90 × 739.17; mock skew with
  F = spot·e^{(r−q)T}. Plug and caps by (pricing spot, budget):

  | spot | budget | plug | cap vs L | cap vs ref |
  |---|---|---|---|---|
  | 734.53 | m·ref | 845.8980 | 14.4389% | 15.1618% |
  | 739.17 | m·ref | 836.4707 | 13.1635% | 13.8784% |
  | 739.17 | m·L | 855.8137 | 15.7804% | 16.5117% |
  | 734.53 | m·L | 869.1608 | 17.5861% | 18.3288% |

  The observed cap is 17.8291% vs ref and 17.0894% vs L (a 73.96 bp gap).
- **DO-06.**
  - Under the mock skew: fixed 751.890344; S e^{−qT} 736.6362058; C(1.01·S0) 54.7662251.
  - Regimes by m:
    - c* ≤ 0 iff m ≥ 1.00873426;
    - unattainable iff m ≤ 0.02046491;
    - plug below 1.01·S0 iff m ≤ 0.93526003.
  - C(3·S0) = 7.8e-32, so upper-bracket expansion cannot trigger under the floored mock skew.
  - Far-wing differences underflow, so the refusal threshold is an increase above 1e-12·L rather than strict negativity.
- **Plan wording** (not ERRATA). The plan card `structures.mark` "DO-2 bounds" means DO-04. The lead fixes it at
  close-out.
- **Register counts** (wave 0, with the entries; Phase 3 did the same at close-out):
  - specs/ERRATA.md summary row DO: Additional 11 → 13. Total Additional 135 → 137.
  - The sentence "Counts include … Phase 3 additions … 275 numbered entries" becomes "… Phase 3 additions (GP-24 to
    GP-27) and Phase 4 additions (DO-25, DO-26): 277 numbered entries".
  - IMPLEMENTATION_PLAN.md line 5: "275 verified corrections … as of Phase 3" → "277 … as of Phase 4".
  - IMPLEMENTATION_PLAN.md §1.4: "125 additional" → 137. It is already stale and missed the Phase 1 and Phase 3
    additions; record that in the CHANGELOG.

### 0.5 Common conventions for Phase 4 code
- **Units.**
  - Strikes, spots and per-share values are currency per share (USD).
  - Caps and returns are decimal (0.157 = 15.7%).
  - Cap differences are decimal, or bp via `dcap / BP` with `BP = 1e-4`.
  - Vols and bumps are absolute decimals (0.01 = 1 vol point).
  - T and t are ACT/365F years.
  - USD amounts apply N = side·contracts·`CONTRACT_MULTIPLIER`.
  - Raw Greeks follow `dlab.core.result.GREEK_UNITS` per share. Dollar keys follow `dlab.greeks.units.display_units`.
- **Display scaling only through `dlab.greeks.units` / `exposure.aggregate`.**
  - No `/365`, `/252`, `*100`, `/100` or `*0.01`, and no identifiers `gamma_usd`, `nansum`, `nanmean`, `u_max` or
    `n_nodes`, in code under `dlab/structures/` (tokenize scan, §1.3). Strings and comments are exempt.
  - The contract multiplier is `_schema.CONTRACT_MULTIPLIER`, never a literal.
  - One calendar day is `1.0 / dlab.core.daycount.DAYS_PER_YEAR`.
- **Measure labels** (`dlab.core.result.validate_measure`).

  | quantity | label |
  |---|---|
  | Leg prices, package values, IVs inverted from them, Greeks | the pricer's label: `"Q"` (BS, lattice, FDM), `"Q-model:merton"`, `"Q-model:heston"` |
  | Cash sleeve | `"traded"` |
  | Forward intrinsic and the expiry payoff profile | `"Q-model-free"` (contractual or parity values; no model) |

  - NAV fields carry the tuple of their component labels, e.g. `("Q", "traded")`. P is never involved.
  - Every result dataclass has a validated `measure: str` or `measures: Mapping[str, tuple[str, ...]]`, plus
    `units: Mapping[str, str]` with an entry for every numeric field. The lead's labels test (§13.1) covers every type.
  - **Single or mixed.** An object whose value fields all carry one label has `measure`. An object that mixes labels
    has `measures`, with one entry per value field or series, and no `measure`. Input grids such as `S_T`, `spots`,
    `grid` and `strikes` get units only. The mixed types are:

    | type | `measures` |
    |---|---|
    | MarkResult | NAV fields → (pricer, "traded"); sleeve fields → ("traded",); package/leg fields → (pricer,) |
    | PayoffProfile | nav_T, fund_return, plateaus → ("Q-model-free", "traded"); sleeve_T → ("traded",) |
    | MarkCurve | package_value → (pricer,); fund_nav_per_ref_share, fund_return → (pricer, "traded") |
    | DeepLegCheck | price, deep_put_value → (pricer,); reference_price → (pricer,) for `bs_closed_form`, ("Q-model-free",) for `forward_intrinsic`; forward_intrinsic → ("Q-model-free",) |
    | StructureGrid | options → (pricer,); sleeve → ("traded",); nav → (pricer, "traded") |
    | EngineTable | row name → (row.measure,) |
    | B6: DynamicsSmiles, EngineSmileData | per series: "bs"/"flat"/"skew" → ("Q",), "merton" → ("Q-model:merton",), "heston" → ("Q-model:heston",) |
    | B6: PayoffFigureData | nav_T_d7, nav_T_static → ("Q-model-free", "traded"); sleeve → ("traded",) |
    | B6: MarkWalkData | package → (pricer,); nav → (pricer, "traded"); payoff → ("Q-model-free", "traded") |

- **Dataclasses.**
  - `@dataclass(frozen=True, kw_only=True)` (Python ≥ 3.11). Mapping defaults are `EMPTY` (`dlab.core.snapshot.EMPTY`,
    re-exported by `_schema`).
  - **`eq=False`** on every result type and on every type with an ndarray field. These include PerLegMarks, SmileResult,
    StructurePricing, PayoffProfile, MarkCurve, CapCurve, LegJacobian, StructureGrid, the engine tables and the B6
    plot-data objects. Otherwise `==` raises "truth value of an array is ambiguous", and `hash()` raises on Mapping
    fields. Value types keep `eq=True`: Leg, BufferCapTerms, SetStructure, Clock, FlatVol, LogMoneynessSkew,
    ShiftedMarks and the pricer adapters. Tests compare fields, never objects.
  - Every Mapping field is stored as a read-only `MappingProxyType` copy, and every array field as a read-only copy.
  - Result scalars are Python floats.
  - Per-leg arrays are (4,) ndarrays in role order (deep, buffer_start, buffer_end, cap).
- **Validation.**
  - Invalid input raises ValueError naming the argument.
  - Unreachable numerics give NaN plus a diagnostic, or raise inside solvers (`solve_plug` never returns a root it could
    not verify).
- **Docstrings.** Each has purpose, equations, units, a `Sources:` line (SPEC §, catalog DO.Cxx, ERRATA ids) and
  limitations, plus a tag:

  | tag | components |
  |---|---|
  | [X] | roll, mark, sensitivity, scenarios, bridge |
  | [H] | LogMoneynessSkew, PerLegMarks interpolation, `variance_matched_sigma` |
  | [M] | pricing adapters, FlatVol |

  Replication tests are marked `replication` and state exact vs approximate.

### 0.6 Upstream public APIs Phase 4 relies on (stable; verified on the Phase 3 tree)
- **Engines.** All are European legs, follow R1 and always set `measure` / `model_id`.
  - `dlab.greeks.bsm.price(S, K, T, r, sigma, q=0.0, right="call", greeks=False, *, order=1)`: `right` may be an
    array. σ ≤ 1e-12 gives forward-moneyness limits; T ≤ 1e-12 gives undiscounted intrinsic (DO-23).
  - `dlab.models.binomial.price(S, K, T, r, sigma, q=0.0, right="call", style="european", steps=501, method="crr",
    greeks=False)`: model_id `binomial:crr|lr`. A scalar market with array K is one rollback. LR needs odd steps.
  - `dlab.models.finite_difference.price(S, K, T, r, sigma, q=0.0, right="call", style="european", n_space=None,
    n_time=None, scheme="crank_nicolson", rannacher=True, greeks=False)`: one grid per call, so call it **one strike
    per call**.
  - `dlab.models.merton.price(S, K, T, r, sigma, q=0.0, right="call", lam=0.5, mu_j=-0.05, delta=0.15, greeks=False)`:
    vectorized over K only, scalar `right`. **Always pass lam/mu_j/delta.**
  - `dlab.models.heston.price(S, K, T, r, q=0.0, right="call", kappa, theta, xi, rho, v0, greeks=False, u_max=None,
    n_nodes=None, *, quad_tol, max_nodes)`:
    - No sigma; q is the 5th positional argument, so **call with keywords**.
    - Vectorized over K only.
    - **Never pass u_max/n_nodes** (the legacy rule reproduces 23.6158%).
    - A strike that misses `quad_tol` is NaN with a diagnostic.
  - `dlab.vol.implied.implied_vol(price, S, K, T, r, q=0.0, right="call", *, return_info=False, tol=1e-12,
    max_iter=100)`:
    - It is NOT R1: unpack and reshape (`iv, info = ...; np.asarray(iv, float).reshape(n);
      np.asarray(info["code"]).reshape(n)`).
    - Codes: `ok`, `low_vega`, `at_lower_bound` (σ = 0), NaN codes.
- **`dlab.core`.**
  - `result`: `GreekVector`, `PricingResult`, `GREEK_FIELDS`, `GREEK_UNITS`, `validate_measure`.
  - `daycount`: `year_fraction(start, end, *, basis="ACT/365F", allow_negative=False)`, `to_utc_instant(x, name)`
    (raises on a date-only value), `at_time(dates, time_of_day)` (raises on input that already carries a non-midnight
    time; a midnight `datetime.datetime` looks like a date to it and is moved to the given time),
    `parse_iso_utc(text, name) -> (value,
    date_only)`, `DAYS_PER_YEAR`. The private `_parse_instant` is not used (S4 rebuilds its classification from these
    public pieces).
  - `instruments.check_id`.
- **`dlab.greeks.units`**: `ConventionSet(time_basis=365, vol_point=0.01, rate_unit=0.01, gamma="pnl_1pct")`,
  `display_units`, `DISPLAY_KEYS`.
  - `to_display` emits only the active gamma key, so `cash_gamma_1pct` needs `ConventionSet(gamma="cash_1pct")`.
- **`dlab.core.snapshot.MarketSnapshot(as_of, spot, rate, *, div_yield, implied_vol, option_mark, borrow, source)`**:
  one flat rate, explicit q, `MARK_MEASURE = "traded"`.
- **`dlab.exposure.book.Book.from_arrays(*, position_id, instrument_id, underlying_id, quantity, as_of,
  kind="option", right, style="european", strike, expiry=nan, expiry_at=None, multiplier=None, fund_id=None,
  structure_id=None, ...)`**:
  - `multiplier=None` means 100 for options.
  - If both `expiry` and `expiry_at` are given they must agree within `EXPIRY_TOL` = 1e-9 years at `as_of`.
  - Sentinels `"<unstructured>"` and `"<no fund>"`.
- **`dlab.exposure.pricing`.**
  - `PricerSpec(model, params=EMPTY, greeks="auto", bumps=None, model_id=None, measure=None, vega_kind=None,
    vol_basis=None, stochastic=None)`:
    - merton requires `params["sigma"]` (diffusion), `lam`, `mu_j` and `delta`;
    - heston requires `kappa`, `theta`, `xi`, `rho` and `v0`;
    - binomial takes `steps` and `method`;
    - finite_difference takes `n_space`, `n_time`, `scheme` and `rannacher`;
    - a `sigma` param raises on every other named model.
  - `PricingPolicy(european=..., american=None, by_position=EMPTY, ...)`.
  - `price_positions(book, *, S, tau, r, sigma, q, policy, greeks=False, order=1, seed=0) -> BookPrices`:
    - inputs broadcast to (..., n);
    - `sigma` is read only by `bs_iv` rows;
    - FDM and binomial are called once per position (FDM per strike automatically);
    - merton and heston go through `dlab.price` per (position, cell);
    - an engine failure gives NaN plus `flags["engine_error"]`.
  - `price_snapshot`, `snapshot_states(..., allow_stale_tau=False)`.
- **`dlab.exposure.aggregation.aggregate(book, greeks, *, spot, measure, vega_kind=None, vol_basis="bs_iv",
  levels=DEFAULT_LEVELS, conventions=ConventionSet(), on_mixed_vol="raise") -> Exposure`**: read
  `.table(level).raw_net`, `.display_net`, `.n_missing`, `.measures` and `.vol_bases`.
- **`dlab.exposure.scenarios.revalue_grid(book, snapshot, *, spot_shocks, vol_shocks, policy, taylor_level="B",
  horizon=0.0, group_by=None, shock_source="deterministic", allow_large_vol_shocks=False, chunk_elements=2_000_000,
  seed=0, tau_source="auto") -> GridResult`**:
  - `pnl` has shape (n_s, n_v); `taylor_level` may be `"none"`.
  - Shocks: relative spot, absolute vol, sticky-strike with σ_i + dv.
  - The DO T3 shock set is accepted.
  - dv ≠ 0 on a model-parameter row raises.
  - It books no cash.
- **`dlab.attribution.events.option_payoff(right, strike, S)`**: payoff per unit; reuse it for nav_T.
- **`dlab.viz`.** From `viz._style`: `PALETTE`, `INK`, `RC_PARAMS`, `component_color`. From `viz.attribution`:
  `save_figure(fig, path) -> Path`. `viz/__init__` uses lazy PEP 562 exports.
- **Tests.**
  - `tests._helpers` (`assert_close` with atol/rtol, `loglog_slope`).
  - `tests/_p3_oracle.py` (independent BSM; never imports dlab).
  - `tests/oracles/heston_lewis.py` (`heston_call_lewis`, `lewis_call_from_cf`; never imports the engines).
  - Existing anchors stay green: `pricing/test_heston_quadrature.py::test_ticket_a_cap_replication` (848.31 /
    13.8086%), `core/test_daycount.py::test_ticket_b_tau_is_367_over_365`,
    `core/test_daycount.py::test_ticket_a_tau_is_364_over_365`.

---

## 1. Lead wave 0: `structures._schema`, the oracle, the hygiene scan (gate G0)

### 1.1 `dlab/structures/_schema.py` (lead)
```
SIDES = MappingProxyType({"BYO": +1, "SLO": -1})
LEG_ROLES = ("deep", "buffer_start", "buffer_end", "cap")                  # role order everywhere
ROLE_RIGHT = MappingProxyType({"deep": "call", "buffer_start": "put", "buffer_end": "put", "cap": "call"})
ROLE_SIDE = MappingProxyType({"deep": +1, "buffer_start": +1, "buffer_end": -1, "cap": -1})
PRICER_KINDS = ("model", "method-check", "quotes")                          # "quotes" reserved (LadderPricer, P6)
CAP_BASES = ("strike_level", "reference")                                   # primary first (D6)
CONTRACT_MULTIPLIER = 100.0          # shares per FLEX contract (SPEC §2.1); the only place the number appears
BP = 1e-4                            # one basis point of cap (decimal)
DEFAULT_BRACKET = (1.01, 3.0)        # ratios of the strike-setting level L
BRACKET_EXPANSION_CAP = 10.0         # upper bracket doubles up to 10·L
DEFAULT_XTOL = 1e-6                  # brentq xtol, strike units (DO-02, DO-12)
BUDGET_RTOL = 1e-8                   # |Π(K_plug) − m·ref| ≤ BUDGET_RTOL·ref
MONOTONICITY_POINTS = 400
MONOTONICITY_RTOL = 1e-12            # refuse an increase > 1e-12·L between grid neighbours
DEEP_LEG_ATOL = 1e-6                 # per share: BS marks and lattice vs BS closed form; Merton/Heston vs FI (DO-26)
DEEP_LEG_RTOL_GRID = 1e-5            # × spot: FDM vs BS closed form (DO-26; validated σ√T ≤ 0.5 at 301×200)
                                     # [superseded in revision 3 (R2-F1): σ√T does not bound the error; validated
                                     # 301×200 for 0.05 ≤ σ ≤ 0.5, T ≤ 367/365 at the mock carry; see §0.3 S5]
DEEP_LEG_MIN_LOG_MONEYNESS = 3.0     # guard applies when ln(F/K_d) ≥ 3
DEEP_LEG_REFERENCES = ("bs_closed_form", "forward_intrinsic")
DOLLAR_KEYS = ("delta_dollars", "gamma_pnl_1pct", "cash_gamma_1pct", "vega", "theta", "rho", "rho_b", "epsilon")
EMPTY = dlab.core.snapshot.EMPTY     # re-export (read-only empty mapping)
METHOD_CHECK_BP = 5.0                # single criterion (DO-21)
T3_SPOT_SHOCKS = (-0.10, -0.05, -0.02, 0.0, 0.02, 0.05, 0.10)
T3_VOL_SHOCKS = (-0.03, 0.0, 0.03)
SMILE_RATIOS = tuple(np.linspace(0.70, 1.30, 61))   # × reference (F2, F6)
STRUCTURE_TIME_OF_DAY = "20:00"      # S4
VOL_MOVE = "sticky_strike"
UNITS: Mapping[str, str]             # canonical unit texts: strike, price, value_usd, cap, dcap, dcap_bp, iv, T,
                                     # t_elapsed, rate, sleeve, nav, return, residual, plus GREEK_UNITS passthrough

# Typed exceptions (all subclass ValueError, so "invalid input raises ValueError" still holds). Builders raise these;
# callers and tests read attributes, never message text.
class StructureError(ValueError): ...
class PlugExistenceError(StructureError):     # .case in {"a", "b", "c", "d"} (§6 step 5/7/8); .c_star: float;
    ...                                        # .threshold: float (0, S e^{−qT}, C(K_lo) or g(10·L)); .detail: Mapping
class DeepLegError(StructureError):           # .kind in {"vs_reference", "arbitrage", "negligibility"} (S5);
    ...                                        # .check: Mapping[str, Any] (DeepLegCheck as a dict; no import cycle)
class MarksArbitrageError(StructureError):    # .max_increase: float; .at_K: float; .grid: tuple[float, float] (S6)
    ...
class ClockError(StructureError):             # .clock; .values: Mapping (S3 mismatch, before trade, after expiry)
    ...
```
- Each exception's `__init__` takes the attributes as keywords and builds the message from them. The message keeps the
  §6 diagnosis wording.
- B3 raises `PlugExistenceError`, `DeepLegError` and `MarksArbitrageError`. B1, B3, B4 and B5 raise `ClockError`.
  `deep_leg_check` itself never raises; it returns ok=False.

### 1.2 `src/dlab/tests/_p4_oracle.py` (lead) and `tests/infra/test_p4_oracle.py`
This is the independent golden source. It never imports `dlab` (except `dlab.tests._p3_oracle` and
`dlab.tests.oracles.heston_lewis`, which are themselves oracles). Port `<scratch>/p4_design/oracle.py` (280 lines,
scipy-only):
- `bs`, `bs_greeks`, `bs_iv`, `skew(K, atm, slope, floor, F)`
- `crr(S, K, T, r, q, sig, n, cp)`, `lr(...)` (Peizer-Pratt 2)
- `fdm(S, K, T, r, q, sig, cp, n_space=301, n_time=200, rannacher_steps=2)` (log-space CN, one strike)
- `merton_series(...)` and Merton via `lewis_call_from_cf`
- `heston_lewis(...)` (via `heston_call_lewis`)
- `oracle_solve_plug(price_fn, ref, m, ratios=(0.01, 1.0, 0.9), level=None, bracket=(1.01, 3.0), xtol=1e-12)`, which
  returns plug, caps vs L and vs ref, fixed, c*
- `nav_T(...)`, `t3_grid(...)`
- constants (below), each with its provenance and ERRATA ids.

Self-test (`infra/test_p4_oracle.py`):

| check | tolerance |
|---|---|
| Lewis with the BS CF vs closed form | ≤ 5e-14·S |
| Merton series vs Lewis-Merton | ≤ 1e-12 |
| Heston oracle vs `heston_call_lewis` | ≤ 1e-10 |
| CRR / LR, n = 801, vs BS, at S = K = 100, T 1, r .042, q .0118, σ .16 (call) | ≤ 5e-3 / 5e-6 (measured +1.828e-3 / −4.640e-7) |
| FDM 301×200 vs BS at the same point | ≤ 5e-3 (measured −8.645e-4) |
| `oracle_solve_plug` skew vs the constant | 1e-9 |
| deep call vs forward intrinsic (BS, σ .16) | 0 within 1e-12 |
| deep put value at σ 1.0 (BS, K_d = 0.01·S0, T 1) | 2.2928e-5 (rtol 1e-4; DO-26 evidence) |

The bounds above apply only at their stated point, because CRR and FDM errors scale with S. Documented measurements at
the mock ATM, which are not bounds:
- CRR-801 +1.362e-2;
- LR-801 −3.46e-6;
- FDM 301×200 −6.444e-3 (call) and −6.498e-3 (put).

### 1.3 `src/dlab/tests/structures/test_structures_hygiene.py` (lead)
- A tokenize scan of `dlab/structures/*.py`, reusing the Phase 3 scanner logic (regex `[/*]\s*(365|252|100|0\.01)\b`
  plus identifiers `gamma_usd`, `nansum`, `nanmean`, `u_max`, `n_nodes`).
- No module-level `matplotlib` or `pandas` import in `dlab/structures`.
- `dlab.structures` imports without matplotlib, which the numpy-1.26 venv proves.

### 1.4 Shared mock (SPEC §4; tag PROPOSED) used by T1, T2, F3, F4, F6, F7 and the battery
- Market: S0 = ref = L = pricing spot = 745.38; r = 0.042, q = 0.0118 (continuous); T = 1.0 (`term_years`); m = 0.9889.
- Ratios 0.01 / 1.00 / 0.90, so K_d = 7.4538, K_a = 745.38, K_b = 670.842.
- Skew (0.16, 0.55, 0.09) with F = S0·e^{(r−q)T} = 768.2338319210 (frozen).
- Engines:
  - flat σ 0.16;
  - CRR-801 (and LR-801 as a control);
  - FDM CN 301×200 with Rannacher, per strike;
  - Merton λ .5, μ_J −.08, δ .15, σ_diff = `variance_matched_sigma(0.16, ...)` = 0.10559356041 ([H]);
  - Heston κ 2, θ = v0 = .0256, ξ .5, ρ −.7 (risk-neutral, uncalibrated, Feller 2κθ − ξ² = −0.1476).
- Derived: forward intrinsic 729.4889822720; budget m·S0 = 737.106282; static sleeve (1−m)·S0 = 8.273718.

---

## 2. `dlab.structures.definitions` (B1)
Sources: SPEC §2.1, §3.1, §5.2, §5.4, §7 items 2/4/5; catalog DO.C01; plan §2.4 (`StructureTerms`), D6, D7; ERRATA DO-11,
DO-18, DO-24, reader flags (kw_only; three levels; Literal side; ACT/365 vs T = 1.0).

### 2.1 `Leg`
```
@dataclass(frozen=True)
class Leg:
    strike: float                    # currency per share, finite > 0
    right: str                       # "call" | "put"
    side: int                        # +1 (BYO) | -1 (SLO); stored as Python int
    _: KW_ONLY
    role: str | None = None          # one of LEG_ROLES; when given, right/side must equal ROLE_RIGHT/ROLE_SIDE
```
- `side`: reject `bool`, numpy bool, 0, ±2 and floats; accept numpy integers and store a Python int.
- `strike`: reject bool, inf and NaN.
- Every error names the field.
- A Leg round-trips through `dataclasses.replace`.

### 2.2 `BufferCapTerms` (implements plan §2.4 `StructureTerms`; Ticket A shape)
```
@dataclass(frozen=True, kw_only=True)
class BufferCapTerms:
    reference: float                       # budget reference ref > 0
    multiplier: float                      # budget fraction m > 0 (ticket "Multiplier"; NOT the contract multiplier)
    contracts: int                         # > 0 (bool rejected)
    trade_date: Any                        # date-like (datetime.date, "YYYY-MM-DD", datetime64) or UTC instant
    expiry: Any                            # > trade_date
    strike_setting_level: float | None = None   # L (None → reference) (D6)
    term_years: float | None = None        # explicit T_term override (> 0); S3
    deep_ratio: float = 0.01
    buffer_start: float = 1.00
    buffer_end: float = 0.90               # require 0 < deep_ratio < buffer_end < buffer_start
    sleeve_rate: float | None = None       # r_s (None → the pricing rate of each call) (D7, S2)
    expense_rate: float = 0.0              # e ≥ 0, continuous drag on the sleeve (D7, S2)
    underlying_id: str = "SPY"
    fund_id: str | None = None             # ids follow dlab.core.instruments.check_id
    structure_id: str | None = None
    # properties / methods
    level -> float                         # L
    budget -> float                        # m·ref
    trade_instant, expiry_instant -> np.datetime64   # via structure_instant (S4); expiry_instant > trade_instant
    def fixed_legs(self) -> tuple[Leg, Leg, Leg]  # K_d = deep_ratio·L (+1 call), K_a = buffer_start·L (+1 put),
                                                  # K_b = buffer_end·L (−1 put), roles set
    def bracket_strikes(self, bracket=DEFAULT_BRACKET) -> tuple[float, float]   # bracket·L; bracket[0] > buffer_start
    def term(self) -> tuple[float, str]    # (T_term, "term_years" | "dates")
```

### 2.3 `SetStructure` (Ticket B shape; all four legs in dollars)
```
@dataclass(frozen=True, kw_only=True)
class SetStructure:
    legs: tuple[Leg, Leg, Leg, Leg]        # any input order; stored in LEG_ROLES order
    reference: float; multiplier: float; contracts: int; trade_date: Any; expiry: Any
    strike_setting_level: float | None = None; term_years: float | None = None
    sleeve_rate: float | None = None; expense_rate: float = 0.0
    underlying_id: str = "SPY"; fund_id: str | None = None; structure_id: str | None = None
    @classmethod from_terms(cls, terms: BufferCapTerms, plug_strike: float) -> SetStructure
    @classmethod from_dollar_strikes(cls, *, deep, buffer_start, buffer_end, cap, **fields) -> SetStructure
    level, budget, strikes (4,), rights (4,), sides (4,), roles (4,)   # read-only arrays, role order
    trade_instant, expiry_instant -> np.datetime64   # S4
    def leg(self, role) -> Leg
    def ratios(self) -> Mapping[str, np.ndarray]     # {"vs_level": K/L, "vs_reference": K/ref}, each (4,)
    cap_vs_level, cap_vs_reference -> float
    def term(self) -> tuple[float, str]
    def elapsed(self, valuation) -> float            # year_fraction(trade_instant, structure_instant(valuation));
                                                     # valuation < trade_instant raises ClockError naming both
    def remaining_at(self, valuation) -> float       # T_term − elapsed(valuation), a float (NOT Book.tau_at's tuple);
                                                     # elapsed > T_term + 1e-12 raises ClockError ("after expiry")
    def resolve_clock(self, pricer_T, *, valuation=None, t_elapsed=None) -> Clock
    def sleeve_at(self, t, *, pricing_rate=None) -> tuple[float, float, str]   # (value per share, r_s used, source)

def structure_instant(x, name) -> np.datetime64      # S4 (public; the one classifier of dates vs instants)

@dataclass(frozen=True, kw_only=True)
class Clock:   # t_elapsed, T_remaining, T_term, as_of (instant), valuation (instant | None),
               # clock ("dates"|"term_years"), units (no measure: it holds no value)
```
- **Validation:**
  - exactly one leg per role;
  - roles carry the role's right and side (deep +1 call, buffer_start +1 put, buffer_end −1 put, cap −1 call);
  - strikes ordered K_d < K_b < K_a < K_c;
  - the same scalar rules as `BufferCapTerms`.
- **`resolve_clock` (shared by mark and scenarios; S3).** Every failure raises `ClockError`.
  - t comes from `t_elapsed` if given, else from `elapsed(valuation)`. With neither, raise. With both, they must agree
    within 1e-12 years, else raise.
  - `t_elapsed` must be finite and in [0, T_term + 1e-12]. A negative value raises "before trade_date". A value above
    T_term raises "after expiry", naming T_term and the expiry instant. A valuation instant outside
    [trade_instant, expiry_instant] raises the same way, naming both instants.
  - **Revision 3 (R1-02): one end-of-clock rule per clock, on every path** (`resolve_clock` by valuation or by
    t_elapsed, and `remaining_at`). Clock "dates": past the end means valuation > expiry_instant or
    t > T_term + 1e-12. Clock "term_years": past the end means t > T_term + 1e-12 only; the clock ends at
    trade_instant + T_term and the dated expiry is informational (it still names the legs). So on the shared mock
    (term_years 1.0 over Ticket A's 364-day dates) a valuation of 2027-07-17 is accepted (t 1.0, T_remaining 0) and
    2027-07-18 raises "after expiry" on all three paths. This clarifies the two rules above, which conflicted under
    a term_years override; it is not a spec error (no ERRATA id).
  - **Revision 3 (R1-03):** `Clock` validates |T_remaining − max(T_term − t_elapsed, 0)| ≤ 1e-12,
    t_elapsed ≤ T_term + 1e-12 and valuation == as_of when a valuation is given.
  - Require |pricer_T − (T_term − t)| ≤ 1e-12, else raise, naming both values and the clock.
  - **`as_of`** (point-in-time; fixes a silent τ error found in revision 2):
    - With a valuation, as_of is the valuation instant.
    - Otherwise, as_of = `trade_instant + np.timedelta64(round(t·DAYS_PER_YEAR·86_400e6), "us")`, on both clocks.
    - The year-fraction error is 0.0 at whole days (60/365) and at most 0.5 µs (1.6e-14 years) otherwise.
    - Never use the trade instant for a later t. A book stamped at the trade date makes `revalue_grid` re-derive
      τ = 367/365 instead of 307/365. That shifts the F5 base value by −91,787.27 USD (15,183,278.87 vs
      15,275,066.13) while the S3 check still passes.
- **`sleeve_at(t, pricing_rate)`:**
  - r_s = `sleeve_rate`, else `pricing_rate`. If both are None, raise.
  - Value = `sleeve_value(reference=…, multiplier=…, t=t, rate=r_s, expense_rate=e)`.

### 2.4 `sleeve_value` (D7)
```
def sleeve_value(*, reference, multiplier, t, rate, expense_rate=0.0) -> float | np.ndarray   # R1 over t
    # (1 − m)·ref·exp((rate − expense_rate)·t); t ≥ 0 (t < 0 raises); currency per reference share
```

### 2.5 Result dataclasses (populated by B1's bridge, B3 and B4)
```
@dataclass(frozen=True, kw_only=True, eq=False)
class LegRow:
    role: str; strike: float; right: str; side: int
    ratio_vs_level: float; ratio_vs_reference: float
    price: float                 # per share (engine value)
    vol_input: float             # σ handed to a bs_iv engine at this strike (NaN for model-parameter pricers)
    iv: float | None; iv_code: str; iv_engine_code: str   # S7 ("deep_leg_suppressed" for role deep)
    value_usd: float             # side·price·contracts·CONTRACT_MULTIPLIER
    measure: str; model_id: str; units: Mapping[str, str]

@dataclass(frozen=True, kw_only=True, eq=False)
class RollResult:
    terms: BufferCapTerms; structure: SetStructure; pricer: Any (PackagePricer)
    plug_strike: float; cap_vs_level: float; cap_vs_reference: float      # D6: level primary
    required_credit: float       # c* = fixed − budget
    fixed_cost: float            # C(K_d) + P(K_a) − P(K_b), priced once
    budget: float                # m·ref
    package_value: float         # Σ side·V_i at the plug (Book path), per share
    blotter: tuple[LegRow, ...]  # 4 rows, role order
    greeks: GreekVector | None   # package raw Greeks per share (opt-in)
    dollar_greeks: Mapping[str, float] | None   # aggregate() structure-group display_net (DOLLAR_KEYS present)
    exposure: Exposure | None
    spot: float; r: float; q: float; T: float
    deep_leg_ok: bool            # S5; False only under on_deep_leg="flag"
    pricer_name: str; pricer_kind: str; measure: str; model_id: str; vega_kind: str; vol_basis: str
    units: Mapping[str, str]; diagnostics: Mapping[str, Any]

@dataclass(frozen=True, kw_only=True, eq=False)
class MarkResult:
    structure: SetStructure; valuation: np.datetime64 | None; as_of: np.datetime64   # as_of = Clock.as_of
    T_years: float; t_elapsed: float; clock: str
    deep_leg_ok: bool
    blotter: tuple[LegRow, ...]
    package_value_share: float; options_nav_usd: float
    sleeve_per_share: float; cash_sleeve_usd: float
    fund_nav_per_ref_share: float; fund_nav_usd: float
    sleeve_rate: float; sleeve_rate_source: str; expense_rate: float
    greeks: GreekVector | None; dollar_greeks: Mapping[str, float] | None; exposure: Exposure | None
    outcome: Mapping[str, float]
    spot: float; r: float; q: float
    pricer_name: str; pricer_kind: str; model_id: str; vega_kind: str; vol_basis: str
    measures: Mapping[str, tuple[str, ...]]   # field → labels; NAV fields → (pricer measure, "traded")
    units: Mapping[str, str]; diagnostics: Mapping[str, Any]
    vol_move: str = "sticky_strike"
```
- `DOLLAR_KEYS` lives in `_schema` (§1.1). Only the keys present in `display_net` are copied.
- `units["vega"]` (raw and dollar) names the engine's `vega_kind`: per 1.00 σ for `"sigma"`, per 1.00 of √v0 for
  `"sqrt_v0"` (Heston). It comes from `GREEK_UNITS` and `display_units`, never hand-typed.
- No field or key anywhere is named `gamma_usd` or `gamma_usd_1pct` (DO-22). Spec key mapping:

  | spec key | contract key |
  |---|---|
  | delta_usd | delta_dollars |
  | gamma_usd_1pct | gamma_pnl_1pct |
  | vega_usd_pt | vega |
  | theta_usd_day | theta |

**Acceptance (tests/structures/test_definitions.py, test_sleeve.py)**
- **Validation.** Every invalid side (True, 0, 2, 1.0), right and strike raises, naming the field. Invalid `contracts`,
  ratio order, `expiry ≤ trade_date`, and NaN or inf in any term raise.
- **Ticket A fixed legs.** 7.4538 / 745.38 / 670.842 (rtol 1e-12).
- **Bracket validation.** Default terms (`buffer_start = 1.00`) with the default bracket pass. `bracket_strikes((1.00,
  3))` raises, naming bracket[0] and buffer_start. A regression for revision 2's §6 fix.
- **Clock.** `term()` gives 364/365 for Ticket A and 367/365 for Ticket B, asserted against integer-day arithmetic
  (`364 / 365`, `367 / 365`; rtol 1e-12), not against `year_fraction`, which is its implementation.
  `term_years=1.0` gives `(1.0, "term_years")`.
- **Instants (S4).**
  - `"2026-05-19"`, `datetime.date(2026, 5, 19)` and `np.datetime64("2026-05-19")` all give 2026-05-19T20:00.
  - `"2027-05-21T20:00:00Z"` passes unchanged.
  - `datetime.datetime(2027, 5, 21, tzinfo=UTC)` gives 2027-05-21T00:00, not 20:00, and the τ it implies is reported.
  - `"2027-05-21T15:00:00-04:00"` gives 19:00Z.
- **Ticket B dollars** (ratios to 1e-6):
  - L = 739.17 gives `ratios()["vs_level"]` = 0.009998 / 1.000000 / 0.899996 / 1.170894.
  - `vs_reference` = 0.010061 / 1.006317 / 0.905681 / 1.178291.
  - Cap vs ref 17.8291%; cap vs L 17.0894% (1e-6).
  - Round trip: |K_ticket − ratio·L| ≤ 0.005 for the three fixed legs (7.3917 vs 7.39; 665.253 vs 665.25).
- **Structure validation.** Ticket B (legs 7.39C+ / 739.17P+ / 665.25P− / 865.49C−, ref 734.53, L 739.17, m 0.9889,
  206 contracts, 2026-05-19 → 2027-05-21) validates. A swapped side or out-of-order strike raises.
- **Sleeve.**
  - (1−m)·745.38·e^{0.042} = 8.62861482 (rtol 1e-12).
  - Ticket B at t = 60/365, r_s .042: 8.209769; the static value at r_s = 0 is 8.153283.
  - `expense_rate` e reduces growth to e^{(r_s−e)t}. t < 0 raises.
  - `sleeve_at` without `sleeve_rate` or `pricing_rate` raises.
- **`resolve_clock`.**
  - F5: valuation 2026-07-18 with pricer T = 307/365 = 0.8410958904 is consistent and gives t = 60/365.
  - Pricer T = 0.85 raises `ClockError`.
  - Mock (`term_years=1.0`) at the trade date gives t = 0 and T = 1.
  - `t_elapsed=60/365` without a valuation gives `as_of` == 2026-07-18T20:00 exactly, the same Clock as the valuation
    path (fields equal; rtol 1e-15 on floats).
  - A valuation of 2026-05-18 (before trade) raises `ClockError` naming both instants. 2027-05-22 (after expiry) and
    `t_elapsed = T_term + 1e-9` raise "after expiry". A valuation at the expiry date with pricer T = 0 is consistent
    (t = T_term).

---

## 3. `dlab.structures.bridge` and `dlab.structures.fixtures` (B1)
Sources: Phase 3 contract L6, §13 (per-object path deferred to P4 structures), §2, §3; SPEC §3.6, §5.5; catalog DO.C10,
DO.C12; ERRATA DO-22, GP-27, HP-28.

### 3.1 Bridge: a structure as a four-row Book (S10)
```
def structure_book(structure, *, as_of, T) -> Book
    # 4 option rows, role order. position_id f"{structure_id or 'structure'}:{role}";
    # instrument_id f"{underlying_id}-{ymd}-{'C'|'P'}-{format(K, '.10g')}" with
    #   ymd = np.datetime_as_string(structure.expiry_instant, unit="D").replace("-", "")   (any expiry input type, S4);
    #   passes check_id;
    # quantity side·contracts; multiplier CONTRACT_MULTIPLIER; style "european"; fund_id/structure_id from the structure
    # (None → Book sentinels). clock "dates": expiry_at = expiry_instant (S4), expiry = NaN; clock "term_years":
    # expiry = T, expiry_at = None (a term-years book cannot carry a calendar expiry that disagrees with T).
    # as_of is a UTC instant (Clock.as_of, never re-derived here). Post-condition on both clocks:
    #   tau, src = book.tau_at(as_of); |tau − T| ≤ 1e-12 on every row, else ClockError naming both (revision 2).
    # Revision 3 (R1-01): that check is vacuous on the term_years clock (expiry = T), so there structure_book also
    #   requires |T − (T_term − year_fraction(trade_instant, as_of))| ≤ 1e-12, else ClockError(kind="mismatch",
    #   clock="term_years") naming T, T_remaining, T_term, t_elapsed, as_of and trade_instant.
def structure_policy(pricer) -> PricingPolicy           # PricingPolicy(european=pricer.pricer_spec())
def structure_snapshot(structure, pricer, *, as_of, source="dlab.structures") -> MarketSnapshot
    # spot {u: pricer.spot}, rate pricer.r, div_yield {u: pricer.q};
    # implied_vol {iid_i: pricer.leg_sigma(K_i, role=role_i)} when pricer.vol_basis == "bs_iv", else {}
def price_structure(structure, pricer, *, as_of, greeks=False, order=1,
                    conventions=ConventionSet()) -> StructurePricing

@dataclass(frozen=True, kw_only=True, eq=False)
class StructurePricing:
    book: Book; prices: BookPrices
    values: np.ndarray                 # (4,) per-share leg values (Book path)
    blotter: tuple[LegRow, ...]
    package_value: float               # math.fsum(side_i·V_i)
    package_greeks: GreekVector | None # Σ side_i·g_i per share, field by field over GREEK_FIELDS plus
                                       # extras["rho_b"]; other extras are dropped and listed in
                                       # diagnostics["dropped_extras"]; None fields stay None; NaN propagates;
                                       # vega_kind = the engine's (Heston "sqrt_v0")
    exposure: Exposure | None          # aggregate(book, prices.greeks, spot=pricer.spot, measure=prices.measure,
                                       #   vega_kind=prices.vega_kind, vol_basis=prices.vol_basis,
                                       #   levels={"structure": ("fund_id", "structure_id")}, conventions=conventions)
    dollar_greeks: Mapping[str, float] | None   # structure group display_net ∩ DOLLAR_KEYS, Python floats
    measure: str; model_id: str; vega_kind: str; vol_basis: str
    units: Mapping[str, str]; diagnostics: Mapping[str, Any]
```
- **Pricing call.** `price_structure` calls `price_positions(book, S=pricer.spot, tau=pricer.T, r=pricer.r,
  sigma=[pricer.leg_sigma(K_i, role=role_i)], q=pricer.q, policy=structure_policy(pricer), greeks=greeks,
  order=order)`.
  - This is the single place where roll and mark get blotter values, IVs and Greeks.
  - The solve itself calls the adapters directly (§5).
- **IVs.** `implied_vol(values, spot, K, T, r, q, rights, return_info=True)`, unpacked and reshaped to (4,), then S7
  applies (`iv_engine_code` raw; `iv_code` "deep_leg_suppressed" for the deep leg).
- **Dollar Greeks.** Taken only from `aggregate`; never compute `/365` or `*0.01` here. A dollar key that is None or
  NaN (missing Greek) stays missing and is listed in `diagnostics["missing_dollar_keys"]`.

### 3.2 Fixtures (S13)
- **`data/fixtures/defined_outcome_tickets.json`** (new):
  - `"id": "defined_outcome_tickets"`, plus a `"source"` and a `"tag"` per block.
  - **`ticket_a` (OBSERVED).** Fund "XFA", series "FJUL"; SPY European cash-settled FLEX; trade 2026-07-17; expiry
    2027-07-16; reference 745.38; multiplier 0.9889; contracts 15997. Legs: deep BYO call ratio 0.01; buffer_start BYO
    put ratio 1.00; buffer_end SLO put ratio 0.90; cap SLO call "PLUG".
  - **`ticket_b` (OBSERVED).** "WEX" / "FMAY"; trade 2026-05-19; expiry 2027-05-21; reference 734.53; multiplier 0.9889;
    contracts 206. Legs 7.39 BYO call / 739.17 BYO put / 665.25 SLO put / 865.49 SLO call.
  - **`ticket_b_strike_setting_level` (INFERRED).** 739.17, citing ERRATA DO-11 and D6.
  - **`mock_market` (PROPOSED, placeholder).** Spot 745.38; r 0.042; q 0.0118; term_years 1.0; skew (.16, .55, .09);
    flat 0.16; lattice {crr, 801}; LR control 801; FDM {301, 200, crank_nicolson, rannacher true}; Merton {0.5, −0.08,
    0.15, sigma "variance_matched"}; Heston {2, .0256, .5, −.7, .0256}.
  - **`f5_mark` (INFERRED).** Valuation 2026-07-18; spot 745.38; r 0.042; q 0.0118; skew (.155, .55, .09); forward
    "frozen at spot·exp((r−q)T)". Its note states that it mixes Ticket-B strikes with the Ticket-A spot and date.
  - **`f1` (SPEC, synthetic example)**: S 100, K 105, T 0.5, r 0.05, q 0.01, σ 0.22.
  - **`f2`:**
    - S = K = 100, T .5, r .05, q .01 are INFERRED (ERRATA DO-09: F2 does not state them).
    - The three model sets are SPEC: BS 0.22; Merton λ .75, μ_J −.10, δ .25, σ .22; Heston κ 2, θ .05, ξ .6, ρ −.7,
      v0 .0484.
- **`dlab/structures/fixtures.py`** is the package mirror, following the `attribution/infographic.py` pattern: the
  repo-root `data/` is not packaged, the mirror is the runtime source, and a test keeps the two equal. It provides:
  - read-only mappings `TICKET_A`, `TICKET_B`, `MOCK_MARKET`, `F5_MARK`, `F1_PARAMS` and `F2_PARAMS`;
  - `ticket_a_terms(*, term_years=None) -> BufferCapTerms`;
  - `ticket_b_structure() -> SetStructure`, with the observed dollars and L = 739.17;
  - `ticket_b_terms(*, observed_strikes=False) -> BufferCapTerms` (budget on 734.53; T 367/365 by dates):
    - default: spec ratios 0.01 / 1.00 / 0.90 off L = 739.17 (INFERRED; the D6 table);
    - `observed_strikes=True`: ratios K_obs/L (deep 7.39/739.17, buffer_end 665.25/739.17, buffer_start 1.0), so
      ratio·L reproduces the traded 7.39 / 739.17 / 665.25 to 1e-12 (OBSERVED; the §11 harness);
  - `mock_skew(*, spot=745.38, T=1.0) -> LogMoneynessSkew` (lazy import of marks; F = spot·e^{(r−q)T} re-anchored at
    the given T, so `mock_skew(T=364/365)` is the S3 informational case);
  - `f5_skew(T) -> LogMoneynessSkew`;
  - pricer builders. These lazily import `structures.pricing` inside the function, so `fixtures` imports at G1 and
    the builders run from G2. They are the single source for tests and the notebook:
    - `mock_pricers() -> dict[str, PackagePricer]`, keys `bs_flat`, `crr801`, `lr801`, `fdm301`, `bs_skew`, `merton`
      and `heston`, each built with `name=key`;
    - `f5_pricer() -> BSMarksPricer` (T = 307/365);
    - `ticket_b_d6_pricer(spot) -> BSMarksPricer` (T 367/365, `mock_skew(spot=spot, T=367/365)`).

### 3.3 `src/dlab/tests/_p4_structures.py` (B1 writes it at G1; it is complete and runnable at G1 + G2; the lead owns it after)
It provides:
- `ticket_a_mock()` (term_years 1.0), `ticket_a_dates()`, `ticket_b()` and `ticket_b_terms(**kw)`;
- `F5_VALUATION = "2026-07-18"`, `f5_pricer()`;
- `t1_pricers() -> dict[str, PackagePricer]` (= `fixtures.mock_pricers()`);
- `ticket_b_d6_pricer(spot)` (G20);
- `oracle_inputs()`, which returns the plain numbers `_p4_oracle` needs.

The pricer helpers delegate to the `fixtures` builders. They construct inputs only; golden values never come from
them.

A builder needing another fixture writes it in its own test module.

**Acceptance (test_bridge.py, test_fixtures.py)**
- **JSON vs mirror.** The JSON equals the package mirror. Observed fields are verbatim, and every block carries its tag.
- **Book shape.** `structure_book` on Ticket B at the F5 valuation has 4 rows, quantities (+206, +206, −206, −206),
  `units` = side·20,600, and unique ids that pass `check_id`.
  - Dates clock: `tau, src = book.tau_at(as_of)`; `assert_close(tau, np.full(4, 307/365), rtol=1e-12)`;
    `(src == "expiry_at").all()`.
  - Term-years clock: `expiry` = T, `expiry_at` is NaT, and `(src == "option.expiry").all()`.
  - Instrument ids are identical for an expiry given as `"2027-05-21"`, `datetime.date` and `np.datetime64`, e.g.
    `SPY-20270521-P-739.17`.
  - `structure_book(..., T=0.85)` at the F5 as_of raises `ClockError` (the post-condition).
- **F5 values** (after G2; until then bridge tests use a test-local protocol stub). `price_structure` with the F5 BS
  skew pricer gives:
  - leg values 730.885247 / 30.765857 / 10.384814 / 9.758225 and package 741.508065 (1e-9 abs vs oracle);
  - leg σ inputs 0.550489 / 0.157879 / 0.166861 / 0.144429;
  - blotter IV (S7): deep `iv` None, `iv_code == "deep_leg_suppressed"` and `iv_engine_code == "at_lower_bound"`. The
    same holds for the Ticket-A inception deep leg (K 7.4538, T 1, σ 0.567913). Other legs' `iv` round-trips σ_leg to
    1e-10.
- **as_of propagation.** `price_structure(..., as_of=Clock.as_of)` for the `t_elapsed=60/365`-only path gives
  `book.as_of` == `exposure.as_of` == 2026-07-18T20:00.
- **F5 dollar Greeks** (`greeks=True`, rtol 1e-10 vs oracle × N):
  - delta 0.584192;
  - `dollar_greeks`: delta_dollars 8,970,160.86, gamma_pnl_1pct −788.49, vega −19,234.89 per vol point,
    theta +1,476.68 per day.
- **Book path = direct engine** (wiring test, not a golden). Values equal direct `greeks.bsm.price` calls (rtol
  1e-13). For a Merton and a Heston pricer, `implied_vol` is empty in the snapshot and the values equal direct engine
  calls (rtol 1e-12). Their numbers are pinned against `_p4_oracle` elsewhere (§5, §6).
- **Package Greeks extras.** With BS `greeks=True`, `package_greeks.extras["rho_b"]` = Σ side·rho_b_i. A test-local
  engine extra (e.g. `"se_delta"`) is absent from the package and listed in `diagnostics["dropped_extras"]`.
- **Observed-strike terms.** `ticket_b_terms(observed_strikes=True).fixed_legs()` strikes equal 7.39 / 739.17 / 665.25
  (rtol 1e-12).
- **Labels.** Mixing is impossible by construction (one pricer per structure). A hand-built book mixing a BS and a
  Heston row raises in `aggregate` (P3 L11; regression for DO.C10).
- **Hygiene.** No key matches `\bgamma_usd\b`.

---

## 4. `dlab.structures.marks` (B2; gate G2a)
Sources: SPEC §3.4, §5.2, §5.5; catalog DO.C02, DO.C03 (stub only); plan card `structures.definitions/marks`; ERRATA
DO-03, DO-06, DO-17, DO-20, MC8 (verified).
```
@runtime_checkable
class VolMarks(Protocol):
    name: str
    def __call__(self, K): ...                 # σ(K) ≥ 0, R1; K finite > 0 (≤ 0 or inf raises; NaN → NaN)
    def shifted(self, dv: float) -> "VolMarks": ...

@dataclass(frozen=True)
class FlatVol:            # [M]
    sigma: float          # finite ≥ 0
    name: str = "flat"

@dataclass(frozen=True, kw_only=True)
class LogMoneynessSkew:   # [H] placeholder marks
    atm: float; slope: float; floor: float; forward: float   # atm > 0, floor > 0, forward > 0 (FROZEN; DO-17)
    name: str = "log_moneyness_skew"
    # σ(K) = max(atm − slope·ln(K/forward)·atm, floor)
    @classmethod
    def at_forward(cls, *, atm, slope, floor, spot, r, q, T) -> "LogMoneynessSkew"   # F = spot·exp((r−q)T), once
    def with_forward(self, forward) -> "LogMoneynessSkew"
    def with_params(self, **changes) -> "LogMoneynessSkew"

@dataclass(frozen=True, kw_only=True, eq=False)
class PerLegMarks:        # [H]
    strikes: np.ndarray; vols: np.ndarray      # ≥ 2 nodes, strikes strictly increasing > 0, vols finite ≥ 0
    interpolation: str = "linear_logk"         # "linear_logk" | "pchip_logk" (σ vs ln K; declared, never implicit)
    extrapolation: str | None = None           # None → K outside [K_min, K_max] raises naming K and the range; "flat"
    name: str = "per_leg"

@dataclass(frozen=True)
class ShiftedMarks:       # returned by .shifted(dv); σ(K) = base(K) + dv; a negative result raises naming K, dv
    base: VolMarks; dv: float

class CalibratedSurfaceAdapter:   # stub: __init__ raises NotImplementedError("calibrated surfaces: plan Phase 7")
```
- **Strike-only marks.** Marks never see spot. Spot bumps cannot move σ(K): this is sticky-strike by construction.
- **Deep strike.** σ(0.01·S0) = 0.567913 is an extrapolation and harmless, because the deep leg's value is carry-driven
  (vega ≈ 9.5e-14). No clamp is applied; the docstring says so.
- **Arbitrage.** Arbitrageable shapes are caught by the solve's pre-check (S6), not here. `PerLegMarks` documents that
  PCHIP preserves monotonicity, not convexity (DO-20).

**Acceptance (test_marks.py)**
- **Mock values** (F0 = 768.2338319210; closed form rtol 1e-12): σ(0.9·S0) = 0.171929, σ(S0) = 0.162658,
  σ(1.1568·S0) = 0.149840, σ(0.01·S0) = 0.567913 (MC8 17.2 / 16.3 / 15.0%).
- **R1.** Scalar in gives float; (1,) in gives (1,); (2, 3) in gives (2, 3).
- **Sticky-strike invariance.** After a +2% spot bump (rebuild the pricer with the same marks object), every leg's
  σ(K_i) is unchanged (atol 1e-15). A re-anchoring mutant (`at_forward` with the bumped spot) moves σ by
  0.55·0.16·ln 1.02 = 1.74263e-3 at unfloored strikes. The test shows both.
- **Slope 0** gives a flat 0.16. The flat-equivalence cap 16.2182% is asserted in §8 (slope regression).
- **PerLegMarks.**
  - Exact node values at nodes (rtol 1e-15).
  - Out of range with `extrapolation=None` raises, naming K and the range.
  - `"flat"` holds the end values.
  - Built from the skew at 5 strikes, it solves to a cap whose distance from 15.6756% is reported, not pinned.
- **`shifted(0.01)`** adds 0.01 everywhere. A shift giving σ < 0 raises.
- **Stub.** `CalibratedSurfaceAdapter()` raises NotImplementedError.

---

## 5. `dlab.structures.pricing` (B2; gate G2)
Sources: SPEC §3.2, §3.7, §5.2, §6.1, §6.3; catalog DO.C04, DO.C05, DO.C06; plan card `structures.pricing`; ERRATA DO-01,
DO-02, DO-14, DO-15, DO-21, DO-23, DO-26, MC9, HP-01, HP-28, Phase-1 stale claim (deep-leg IV).

### 5.1 Protocol and adapters
```
@runtime_checkable
class PackagePricer(Protocol):
    name: str; kind: str                           # PRICER_KINDS ("quotes" unused in P4)
    spot: float; r: float; q: float; T: float      # validated: spot finite > 0, r/q finite, T finite ≥ 0
    measure: str; model_id: str; vega_kind: str; vol_basis: str
    has_marks: bool                                # True only for strike-dependent marks pricers (S6)
    deep_leg_tol: float                            # S5, currency per share
    def price(self, K, right: str, *, role: str | None = None): ...       # per share, R1 over K; scalar right
    def leg_sigma(self, K, *, role: str | None = None): ...               # σ for a bs_iv engine; NaN for model params
    def pricer_spec(self) -> PricerSpec: ...
    def with_market(self, *, spot=None, r=None, q=None, T=None) -> "PackagePricer": ...  # marks unchanged (F frozen)

@dataclass(frozen=True, kw_only=True)
class BSMarksPricer:      # [M] kind "model"; measure "Q"; model_id "black_scholes"; vega_kind "sigma"; vol_basis "bs_iv"
    spot: float; r: float; q: float; T: float; marks: VolMarks
    leg_marks: Mapping[str, VolMarks] = EMPTY      # role → marks override (DO-03 bump semantics)
    name: str = "bs_marks"
    # σ at K for role ρ: leg_marks.get(ρ, marks)(K); trial plug strikes use role "cap"; price via greeks.bsm.price
    # has_marks = not (marks and every override are FlatVol)

@dataclass(frozen=True, kw_only=True)
class LatticePricer:      # [M] kind "method-check"; measure "Q"; model_id f"binomial:{method}"; vol_basis "bs_iv"
    spot, r, q, T: float; sigma: float; steps: int = 801; method: str = "crr"   # "lr" requires odd steps (even raises)
    name: str = "lattice"   # binomial.price(spot, K, T, r, sigma, q, right, style="european", steps, method)

@dataclass(frozen=True, kw_only=True)
class FDMPricer:          # [M] kind "method-check"; measure "Q"; model_id f"finite_difference:{scheme}"
    spot, r, q, T: float; sigma: float
    n_space: int | None; n_time: int | None       # REQUIRED keywords, no default (None = the engine's auto grid, stated)
    scheme: str = "crank_nicolson"; rannacher: bool = True; name: str = "fdm"
    # ONE strike per engine call (loop over K); deep_leg_tol = DEEP_LEG_RTOL_GRID·spot (vs BS closed form, S5).
    # Docstring "Limitations" (revision 3, R2-F1): the deep-leg residual is the spatial truncation error
    # eps = S e^{−qT} T dx² [(r − q)/6 − σ²/24], dx = 2 max(5w, ln(S/K_d) + 3w)/(n_space − 1), w = σ√T; it does not
    # move with n_time and falls ~4x per doubling of n_space. Validated (mock carry): 301×200 for 0.05 ≤ σ ≤ 0.5 and
    # T ≤ 367/365; the auto grid for σ√T ≤ 0.5 with 0.25 ≤ T ≤ 5 (≤ 0.6 with 1 ≤ T ≤ 5). Refused examples: 301×200 at
    # T 2 σ .10 (+1.015 tol), T .25 σ .9 (−1.13). Beyond that, raise n_space or on_deep_leg="flag". The
    # chain-vectorized errors (DO-02 clarification) are why the adapter loops.

@dataclass(frozen=True, kw_only=True)
class MertonPricer:       # [M] kind "model"; measure "Q-model:merton"; model_id "merton"; vol_basis "model:merton:sigma"
    spot, r, q, T: float; sigma: float; lam: float; mu_j: float; delta: float   # all required
    name: str = "merton"

@dataclass(frozen=True, kw_only=True)
class HestonPricer:       # [M] kind "model"; measure "Q-model:heston"; model_id "heston"; vega_kind "sqrt_v0";
    spot, r, q, T: float  #     vol_basis "model:heston:sqrt_v0"; parameters risk-neutral, uncalibrated (stated)
    kappa: float; theta: float; xi: float; rho: float; v0: float
    name: str = "heston"
    feller -> float       # 2κθ − ξ² (diagnostic only)
    # heston.price(spot, K, T, r, q=q, right=right, kappa=…, theta=…, xi=…, rho=…, v0=…) — keywords, adaptive quadrature,
    # never u_max / n_nodes; pricer_spec() never includes them

def variance_matched_sigma(sigma_atm, *, lam, mu_j, delta, eps=1e-8, allow_floor=False) -> float   # [H] MC9
    # sqrt(max(σ_atm² − λ(μ_J² + δ²), eps)); a binding floor raises unless allow_floor=True (no silent floor)
```
- **Spec mapping.**

  | adapter | `pricer_spec()` |
  |---|---|
  | BSMarksPricer | `PricerSpec("black_scholes")` |
  | LatticePricer | `PricerSpec("binomial", {"steps", "method"})` |
  | FDMPricer | `PricerSpec("finite_difference", {"n_space", "n_time", "scheme", "rannacher"})`, omitting None entries |
  | MertonPricer | `PricerSpec("merton", {"sigma", "lam", "mu_j", "delta"})` |
  | HestonPricer | `PricerSpec("heston", {"kappa", "theta", "xi", "rho", "v0"})` |

  The `measure`, `model_id`, `vega_kind` and `vol_basis` attributes equal what `price_positions` reports for that spec.
- **NaN prices.** A pricer never caches a scalar vol: marks pricers query the marks at every strike priced. A NaN
  engine price from finite inputs (for example Heston quadrature non-convergence) is returned as NaN, and callers
  raise (§6 steps 2, 8 and 9).
- **Masked strikes (revision 3, R2-F3).** A numpy masked array K raises ValueError naming K (pass NaN for a missing
  strike); any other ndarray subclass is converted to a plain float64 array, so marks and engines see the same
  values.
- **Name.** Every adapter takes `name`. `fixtures.mock_pricers()` sets it to the dict key, because the default names
  collide (`bs_marks` twice, `lattice` twice). `compare_engines` keys rows by its mapping keys (§8).

### 5.2 Deep-leg check and smiles
```
@dataclass(frozen=True, kw_only=True, eq=False)
class DeepLegCheck:       # S5, DO-26
    strike: float; price: float                             # engine C(K_d), per share
    reference: str                                          # "bs_closed_form" (vol_basis "bs_iv") | "forward_intrinsic"
    reference_price: float                                  # BS(spot, K_d, T, r, σ_leg, q) | forward_intrinsic
    sigma_ref: float                                        # σ_leg used for the BS reference (NaN for FI)
    forward_intrinsic: float                                # S e^{−qT} − K_d e^{−rT} ("Q-model-free"), always
    deep_put_value: float                                   # price − forward_intrinsic (genuine value; informational)
    residual: float                                         # price − reference_price
    tol: float; log_moneyness: float                        # ln(F/K_d), F = S e^{(r−q)T}
    assumption: str                                         # "exact reference" | "negligible deep put"
    applicable: bool; ok: bool                              # ok = not applicable or |residual| ≤ tol (NaN → False)
    kind: str | None                                        # None when ok; else "vs_reference" | "arbitrage" |
                                                            # "negligibility" (sign of residual for FI references)
    measures: Mapping[str, tuple[str, ...]]; units: Mapping[str, str]   # §0.5 table
    diagnostics: Mapping[str, Any] = EMPTY   # revision 3 (R2-F2): engine_nan (bool), engine_warnings (tuple of the
                                             # wrapped engine's warnings then error, filled when the price is not
                                             # finite, by re-running a dlab adapter; () for other pricers). A NaN
                                             # keeps kind "vs_reference" under either reference; DeepLegError then
                                             # says "the engine returned NaN" and quotes the texts (never the BS/PDE
                                             # hint), and a finite bs_closed_form miss names the PDE spatial error
                                             # and lattice steps, and which entry points offer on_deep_leg="flag".
def deep_leg_check(pricer, strike, *, role="deep") -> DeepLegCheck   # never raises on a failed check
    # reference: pricer.vol_basis == "bs_iv" → dlab.greeks.bsm.price(spot, strike, T, r, pricer.leg_sigma(strike,
    # role=role), q, "call"); otherwise forward intrinsic. tol = pricer.deep_leg_tol.

@dataclass(frozen=True, kw_only=True, eq=False)
class SmileResult:        # strikes (n,), ratios (n,), prices (n,), iv (n,) (NaN where the code is not "ok"), codes (n,),
    ...                   # measure (the pricer's), units
def implied_smile(pricer, strikes) -> SmileResult   # calls (role None) inverted with implied_vol(return_info=True)
```

**Acceptance (test_pricing.py, test_deep_leg.py, test_pricing_anchors.py)**
- **Parity per leg.** C − P = S e^{−qT} − K e^{−rT} at K_d, K_a, K_b and 866:

  | pricer | tolerance |
  |---|---|
  | BS | rtol 1e-12, atol 1e-10·S |
  | CRR / LR | 1e-9·S |
  | FDM | 1e-3·S (stated per engine) |
  | Merton | 1e-10·S |
  | Heston | 1e-9·S |

- **Marks spy** (B3's `test_roll.py`, after G3; B2 tests the adapter half). A recording VolMarks logs every K it is
  passed, tagged with a phase marker that the test sets around the solve. These phase markers are test-side wrappers
  of `g`, not API. Assert:
  - every brentq trial strike, recorded by wrapping the pricer's `price` for role "cap", appears in the marks log, so
    no scalar σ is cached;
  - K_d, K_a and K_b each appear exactly once before brentq starts and never inside the objective (the "fixed priced
    once" rule; SPEC §6.1 performance);
  - the S6 pre-check grid and the Book-path re-queries in `price_structure` are excluded from both counts by their
    phase;
  - (revision 3, R3-06) the S5 `deep_leg_check` re-query is its own phase, "deep_check": it queries only K_d, and its
    price must equal the step-2 C_d.
- **R1.** Every adapter maps 0-d → float and (1,) → (1,), including Merton and Heston (internally `np.atleast_1d` over
  K).
- **Deep-leg residuals** (mock T1; `deep_leg_check` with S5 references and tolerances):
  - BS 0, reference `bs_closed_form`;
  - Merton |·| ≤ 1e-12, `forward_intrinsic`;
  - CRR-801 ≤ 1e-9 and LR-801 ≤ 1e-9, `bs_closed_form`;
  - Heston ≤ 1e-10, `forward_intrinsic`.
  - All pass at 1e-6. `forward_intrinsic` = 729.4889822720 and `deep_put_value` is recorded on every row.
  - FDM 301×200 gives +3.3606e-3 (1e-6 abs vs oracle `fdm` minus oracle `bs`) and passes at 1e-5·S.
- **Genuine deep put passes on `bs_iv` pricers** (revision 2; DO-26):
  - BSMarksPricer with the mock skew at slope 1 gives `ok`, residual 0.0, σ_ref 0.901659, and `deep_put_value`
    1.4794e-6 (1e-10 abs vs oracle `bs` − FI).
  - BSMarksPricer with `PerLegMarks` giving the deep leg σ 1.0 gives `ok` and `deep_put_value` 2.2928e-5.
- **Negative controls** (test-local pricers live in the test file, never in `dlab/structures`):
  - Legacy quadrature: wrapping `heston.price(..., u_max=200, n_nodes=160)` gives deep 721.454433, residual −8.0345,
    `ok=False`, kind `"arbitrage"`.
  - Model negligibility: `HestonPricer(κ 1, θ .04, ξ 1, ρ −.9, v0 .04)` at the mock market, T 1, gives residual
    +1.4712e-5 (1e-10 abs vs `_p4_oracle.heston_lewis` − FI, which confirms it is the true model value), `ok=False`,
    kind `"negligibility"`. The message says the value may be genuine and names `on_deep_leg="flag"`.
  - PDE outside the validated domain: `FDMPricer(σ .6, T 1, 301×200)` at the mock gives residual ≈ −1.339e-2 (1e-6 abs
    vs oracle `fdm` − `bs`) > 7.454e-3, `ok=False`, kind `"vs_reference"`. The same σ on the auto grid passes
    (−6.575e-3).
- **FDM per strike** (wiring test). `FDMPricer.price(np.array([K_a, 0.9·K_a, 866.0]), "put")` equals three
  single-strike engine calls (rtol 1e-12). The value check is against oracle `fdm` (1e-9 abs). The docstring records
  the chain-vectorized errors exactly as the §0.4 DO-02 clarification states them, with the K vector.
- **`variance_matched_sigma`.** (0.16; λ .5, μ_J −.08, δ .15) = 0.10559356041 (rtol 1e-11). A case where the floor
  binds raises; with `allow_floor=True` it returns sqrt(eps).
- **HestonPricer.** It reports `feller` −0.1476, `vega_kind` "sqrt_v0" and `vol_basis` "model:heston:sqrt_v0", and its
  spec has no u_max or n_nodes.
- **IV codes on adapter prices** (B2 calls `implied_vol` directly; the blotter's S7 handling is B1's, §3):
  - `implied_vol(pricer.price(K_d, "call"), ...)` gives code `at_lower_bound` (σ 0.0) for the Ticket-A inception deep
    leg (K 7.4538, T 1) and for the Ticket-B F5 deep leg (K 7.39, T 307/365), under BS.
  - The skew ATM put IV is 0.1626576 (code ok).
  - On a marks pricer the IV round-trips σ(K) to 1e-10 where vega > 1e-6·S.
- **Smiles** (`implied_smile`, mock T1; F6; 1e-8 vs oracle):

  | K/S0 | flat | skew | Merton | Heston |
  |---|---|---|---|---|
  | 0.70 | .16 | .19404 | .20093 | .23315 |
  | 1.00 | .16 | .16266 | .15033 | .14774 |
  | 1.30 | .16 | .13957 | .14374 | .10908 |

- **Item 11, F1 and F2** (`test_invariant_11_f1_f2_anchors`, `replication`):
  - F1 (S 100, K 105, T .5, r .05, q .01, σ .22): BS 4.9125167407 (oracle).
    - LR(201) − BS = −7.406702e-6 (atol 1e-9; DO-08), so |LR(201) − BS| < 1e-5.
    - CRR(201) − BS = +4.043070e-3 (atol 1e-7). Both are signed and vs oracle `lr` / `crr` at runtime.
    - `loglog_slope` over odd n = 11, 21, …, 401: CRR in (−1.2, −0.8) (measured −0.987); LR in (−2.2, −1.8) (measured
      −1.976).
  - F2 (S = K = 100, T .5, r .05, q .01): BS 22% 7.143268427414 (rtol 1e-12); Merton 9.155656795338 (atol 1e-10);
    Heston 6.799271139612 (atol 1e-9; equals the Lewis oracle).

---

## 6. `dlab.structures.roll` (B3; gate G3)
Sources: SPEC §3.3, §5.2 roll.py, §5.4, §6.1, §7 Proposed (bracket, tolerance); catalog DO.C08; plan card
`structures.roll`; D6; ERRATA DO-02, DO-06, DO-11, DO-12, DO-24, reader flag (no level argument; spot vs reference).
```
def solve_plug(terms: BufferCapTerms, pricer: PackagePricer, *, bracket=DEFAULT_BRACKET, xtol=DEFAULT_XTOL,
               greeks=False, order=1, conventions=ConventionSet(), on_deep_leg="raise") -> RollResult
```
**Algorithm (in this order). Every failure raises a ValueError subclass from §1.1 with the stated diagnosis:**
1. **Validate** (ValueError naming the argument; `ClockError` for T).
   - `terms` and `pricer` types.
   - `0 < terms.deep_ratio < terms.buffer_end < terms.buffer_start < bracket[0] < bracket[1] ≤ BRACKET_EXPANSION_CAP`.
     The first three already hold from `BufferCapTerms` validation. `buffer_start` may be any positive ratio,
     including the default 1.00 and values below 1. Revision 1 wrongly had `1 < buffer_start`, which rejected every
     fixture.
   - |pricer.T − T_term| ≤ 1e-12 (S3): pricer T must equal the terms' clock at the trade date.
   - pricer.T > 1e-12, else "no time value: plug undefined".
2. **Fixed legs off L, priced once with roles:** C_d = price(K_d, "call", role="deep"), P_a, P_b.
   - A non-finite value in any of them raises ValueError "pricer returned NaN at K=…" (role named). Revision 3: for a
     dlab adapter the message quotes the wrapped engine's own diagnostic texts (R2-F2).
3. **Deep-leg check (S5)** before anything else. With `on_deep_leg="raise"`, a failed check raises `DeepLegError(kind=…,
   check=…)`, naming the pricer, reference, residual and tolerance. With `"flag"` it records the check and continues.
   Revision 3 (R3-06): the check re-queries C(K_d) (frozen signature); `|check.price − C_d| ≤ 1e-15·max(1, |C_d|)` is
   required, else StructureError, so the checked price is the price used in `fixed`.
4. **Credit.** fixed = C_d + P_a − P_b; budget = m·ref; c* = fixed − budget.
5. **Existence** (DO-06 corrected diagnoses; `PlugExistenceError`):
   - case "a": c* ≤ 0 → "budget ≥ fixed-leg cost: no short call needed (cap unbounded)";
   - case "b": c* ≥ S e^{−qT} → "required credit unattainable (≥ S·e^{−qT})".
6. **Pre-check (S6):** the 400-point grid over [K_lo, bracket[1]·L] for `has_marks` pricers (`MarksArbitrageError`),
   then 3 probes for all pricers.
7. **Case "c":** C(K_lo) ≤ c* → "plug below K_lo (cap < lower-bracket ratio): lower K_lo". Never word this as "budget
   unattainably small".
8. **Expansion.** While g(hi) < 0: hi ← min(2·hi, 10·L).
   - **Case "d":** g(10·L) < 0 → "plug above 10·L".
   - g(K) = fixed − C(K, role="cap") − budget, which is increasing. g raises ValueError "pricer returned NaN at K=…"
     on a non-finite C(K), so brentq never sees a NaN.
   - If expansion fired and the pricer `has_marks`, the 400-point grid check reruns on the final [K_lo, hi]. The
     diagnostics record both ranges.
9. **Solve.** `scipy.optimize.brentq(g, K_lo, hi, xtol=xtol_eff, full_output=True)`. Record iterations and
   function_calls. Revision 3 (R3-01; ERRATA DO-12 clarification): xtol_eff = min(xtol, ½·BUDGET_RTOL·min(ref, L)), so
   the residual stays inside the step-10 check at small references; at ref = L ≥ 200 xtol_eff = xtol.
10. **Post-check (adapter path):** `not (abs(fixed − C(K_plug) − budget) <= BUDGET_RTOL·ref)` raises. This form also
    catches NaN.
11. **Assemble.**
    - `structure = SetStructure.from_terms(terms, K_plug)`.
    - `sp = price_structure(structure, pricer, as_of=terms.trade_instant, greeks=greeks, order=order,
      conventions=conventions)`.
    - Second post-check on the reported numbers, in the same NaN-safe form: |sp.package_value − budget| ≤
      BUDGET_RTOL·ref.
    - `deep_leg_ok` = the S5 check's `ok`.
    - Record `diagnostics["book_path_max_abs_diff"]` vs the adapter prices.
    - cap_vs_level = K_plug/L − 1; cap_vs_reference = K_plug/ref − 1.

**diagnostics keys:**
- `bracket_ratios`, `bracket` (final K_lo, hi), `expanded`;
- `iterations`, `function_calls`, `xtol` (requested), `xtol_effective` (revision 3), `budget_residual`,
  `budget_residual_book`;
- `deep_leg` (DeepLegCheck as a dict);
- `monotonicity_check` (method "grid-400" | "probes-3", max_increase, at_K, ranges: the pre-expansion range and, when
  expanded, the post-expansion range), `probes`;
- `pricer_name`, `pricer_kind`, `marks_name`;
- `spot`, `reference`, `strike_setting_level`, `T_source`.

**Acceptance (test_roll.py, test_roll_existence.py, test_roll_anchors.py, test_roll_d6.py, test_roll_edge_cases.py)**
- **Default terms validate** (regression for the revision-1 blocker): `solve_plug(ticket_a_mock(), bs_skew)` solves
  with `buffer_start = 1.00`. A bracket (1.00, 3) raises ValueError naming bracket[0] and buffer_start.
- **Mock skew.** Plug 862.2231188; cap 0.156756444784 (both bases are equal because L = ref); c* 14.78406176; fixed
  751.89034376; budget 737.106282; P_a 36.88783434; P_b 14.48647285.
- **Mock flat 16%.** Plug 866.267118; cap 0.1621818641; c* 16.368483; fixed 753.474765.
- **Tolerances.** |cap − oracle| ≤ 1e-8; |plug − oracle| ≤ 1e-5. The oracle solves at runtime with `oracle_solve_plug`.
  The 4-dp strings 15.6756% and 16.2182% are also checked (S15).
- **Item 11, T1 anchors** (`test_invariant_11_t1_anchors`, `replication`). The mock's 7 engines vs `_p4_oracle`
  (runtime; |Δcap| ≤ 1e-8):

  | engine | plug | cap | tag |
  |---|---|---|---|
  | BS flat | 866.267118 | 0.1621818641 | R-exact |
  | CRR-801 | 866.196911 | 0.162087674 | method-exact, DO-02 |
  | LR-801 (control) | 866.267129 | 0.16218188 | |
  | FDM 301×200, per strike | 866.279184 | 0.162198052 | approximate, grid-dependent (oracle `fdm` agrees to 0.0) |
  | BS skew | 862.2231188 | 0.156756444784 | R-exact |
  | Merton | 862.825872 | 0.157565097 | R-exact |
  | Heston | 848.306606 | 0.138086086 | corrected, DO-01 |

  - Merton uses σ_d from `variance_matched_sigma`. A second assertion with σ_d = 0.1055936 gives 0.15756512 (DO-02
    identity). Both round to 15.7565%.
  - The Heston oracle is the Lewis CF; `test_ticket_a_cap_replication` stays green.
  - The 4-dp strings are 16.2182 / 16.2088 / 16.2198 / 15.6756 / 15.7565 / 13.8086%.
- **Item 1** (`test_invariant_01_budget_identity_every_pricer`, `invariant`).
  - For every T1 pricer plus the Ticket-B D6 mock (spot = ref): |package_value − m·ref| ≤ 1e-8·ref and
    |budget_residual| ≤ 1e-8·ref.
  - At xtol 1e-6 the bound is 0.214369·1e-6 = 2.1e-7 ≪ 7.45e-6.
- **Item 2** (`test_invariant_02_uniqueness_and_permuted_brackets`, `invariant`).
  - g < 0 at 1.05·S0 (−25.553958), and g > 0 at 1.5·S0 (+14.733711).
  - Brackets (1.01, 3), (1.05, 2), (1.10, 1.30) and (1.001, 10) return the same root within 2·xtol. The measured
    spread is ≤ 1.2e-10 at xtol 1e-12.
  - dC/dK at the plug = −0.214369 (−0.190816 from −e^{−rT}N(d2), −0.023552 from vega·σ′(K)); 1e-6 vs oracle. The test
    takes a central FD (h = 1e-3) on `pricer.price(K, "call", role="cap")` at the returned plug. There is no API
    field for it.
- **Item 10** (`test_invariant_10_marks_safety`, `invariant`).
  - Mock skew with slope −3 raises `MarksArbitrageError`. The test reads `.max_increase` = +1.0355e-2 (rtol 1e-3) and
    `.at_K` (a strike in the grid range), not the message text.
  - Slopes 0, 0.55, 1 and −1 pass both the S6 grid and the S5 deep-leg check. The max increase is ≤ 1e-12·L (measured
    −2.59e-11, ≈ −1.9e-32, ≈ −1.9e-32, −5.13e-4). Slope 1 passes S5 only because the `bs_iv` reference is the BS
    closed form (deep put 1.4794e-6 > 1e-6; DO-26). The first failing slope on a 0.25 grid is −2.75 (+3.81e-3).
  - `PerLegMarks(extrapolation=None)` whose nodes do not cover the bracket raises naming K and the range.
  - `test_invariant_10_quote_ladder_safety_deferred_to_p6` is `pytest.mark.skip(reason="QuoteLadder/LadderPricer are
    plan Phase 6 (S11)")`.
- **Existence** (mock skew; thresholds by independent BS; G15). Tests assert `PlugExistenceError.case`, never the
  message:
  - (a) m = 1.01 raises (threshold m ≥ 1.00873426). atm 0.05 with floor 0.05 gives c* −1.406722 and raises.
    - Control: atm 0.05 with floor 0.09 gives c* +7.135328 and solves to cap 11.5965%.
  - (b) m = 0.01 (c* 744.4365) raises.
  - (c) m = 0.93 (c* 58.6869 > C(1.01·S0) 54.7662251) raises "plug below K_lo". Solving with bracket (1.0001, 3) gives
    plug 745.587696.
  - In bracket: m = 0.94 gives cap 1.9123%.
  - (d) FlatVol 0.8 with m chosen by the oracle so the plug is ≈ 4·L: solves via expansion (`expanded=True`, |cap −
    oracle| ≤ 1e-8). With m chosen so the oracle root is > 10·L, it raises "plug above 10·L".
  - Expansion with marks: `PerLegMarks(strikes=(0.5·L, L, 2·L), vols=(0.8, 0.8, 0.8), extrapolation="flat")`, with the
    same m as the (d) ≈ 4·L case, solves via expansion to the FlatVol 0.8 cap (1e-8). It has `has_marks=True`, so
    `diagnostics["monotonicity_check"]["ranges"]` holds two ranges, the second ending at the final hi.
- **Deep-leg ordering.** The deep-leg check runs before existence.
  - The legacy-Heston test pricer raises `DeepLegError` with kind `"arbitrage"`, not a cap result.
  - With `on_deep_leg="flag"` it returns with `result.deep_leg_ok is False` and
    `result.diagnostics["deep_leg"]["ok"] is False`. The residual is −8.0345 (1e-4 abs). The flagged cap is reported
    but never pinned (G6).
  - The Heston negligibility pricer (§5) raises `DeepLegError` with kind `"negligibility"` before any existence check.
- **T mismatch.** Ticket A by dates (364/365) with a pricer at T = 1.0 raises `ClockError` naming both. With matching T
  and `mock_skew(T=364/365)`, the cap is 15.623342% (informational, 1e-8; S3).
- **T4 known-plug recovery** (`test_roll.py::test_known_plug_recovery_every_pricer`; plan §5.1 tier T4).
  - Pricers: each T1 pricer, plus the Ticket-B D6 pricer at spot 739.17.
  - Plant K* = 1.15·L and set m* = (fixed − C(K*))/ref from the same pricer's prices. This is input construction; the
    golden is the planted K*.
  - Solve with m*. Assert |K_plug − K*| ≤ 2·xtol, |cap_vs_level − 0.15| ≤ 1e-8, and |package − m*·ref| ≤ 1e-8·ref.
  - Oracle check of the construction: BS skew m* 0.9874110424 recovers 857.187000; D6 m* 0.9934165221 recovers
    850.045500.
- **Edge cases** (`test_roll_edge_cases.py`; SPEC §6.1 "r ≈ 0 and very small T", §8 Phase 2 edge-case coverage).
  Values are vs the oracle at runtime (1e-8 cap). Setup: Ticket-A mock terms with `term_years=T` (m .9889, ref = L =
  spot = 745.38), and marks `LogMoneynessSkew.at_forward(atm .16, slope .55, floor .09, spot 745.38, r, q, T)`:
  - r = 0, q = 0, T 1: solves; plug 788.464159, cap 5.780160%; budget identity ≤ 1e-8·ref.
  - r = 0, q = .0118, T 1: plug 798.615945, cap 7.142121%.
  - r = q = .03, T 1: plug 887.732589, cap 19.097989%.
  - T = 7/365 (r .042, q .0118): raises `PlugExistenceError` case "c" (c* 7.031180 > C(1.01·S0) 3.662123), never a
    bracket error or a NaN. T = 91/365 solves to cap 2.700586%.
  - NaN inside the solve: a test-local wrapper of `BSMarksPricer(FlatVol(0.16))` (has_marks False) returns NaN for
    K ∈ (860, 870). The flat plug is 866.267, which lies outside the probes at K_lo, (K_lo + K_hi)/2 and K_hi. The
    solve raises ValueError "pricer returned NaN at K=…" from inside g during brentq and never returns a root.
  - A NaN at K_a raises at step 2. A NaN met by the S6 grid or a probe raises the same NaN error.
- **Marks spy** (`test_roll.py`; the specification is in §5 acceptance): the trial strikes are queried, and the fixed
  legs are priced once.
- **Greeks on non-BS engines** (`greeks=True`):
  - The Heston and CRR-801 pricers solve, and `greeks` and `dollar_greeks` are populated, with missing keys listed.
  - Heston `units["vega"]` names √v0 (vega_kind `"sqrt_v0"`); CRR names σ.
  - The values are not compared across engines and never summed (S8).
- **D6 (test_roll_d6.py)** on Ticket-B terms (L 739.17, budget m·734.53, T 367/365, F = spot·e^{(r−q)T}):

  | spot | plug | cap vs L | cap vs ref |
  |---|---|---|---|
  | 734.53 | 845.8980 | 14.4389% | 15.1618% |
  | 739.17 | 836.4707 | 13.1635% | 13.8784% |

  Values are vs the oracle at runtime (1e-8). Both caps are reported and the pricer's spot is recorded separately from
  ref and L.
- **Greeks** (`greeks=True`, mock skew; oracle per-leg Greeks × side):
  - Package per share: V 737.106282; Δ 0.546303; Γ −0.00173293; vega −147.685025 per 1.00 σ; θ +30.122914 per year;
    ρ −329.903080 (rtol 1e-9).
  - With Ticket A contracts 15,997 (M·contracts = 1,599,700) at S 745.38, `dollar_greeks`:
    - delta_dollars 651,402,961.54;
    - gamma_pnl_1pct −77,009.807;
    - vega −2,362,517.34;
    - theta +132,020.89;
    - cash_gamma_1pct −15,401,961.35, under `ConventionSet(gamma="cash_1pct")`.
  - All rtol 1e-12 vs the hand arithmetic on the oracle Greeks.
  - `exposure.table("structure").raw_net["delta"]` = contracts·M·package Δ (rtol 1e-12).
- **Performance** (reported, not asserted; two readers' measurements):
  - BS skew: solve ≈ 2.5 ms, or 7 ms with the Book path. That is 419 marks evaluations: 3 fixed legs, the 400-point
    S6 grid, 3 probes and about 13 brentq trials.
  - CRR: 64–71 ms (160 ms with Greeks). FDM: 73–86 ms (185 ms). Merton: 5.6 ms. Heston: 28.5–40 ms (115 ms).

---

## 7. `dlab.structures.mark` (B4; gate G4)
Sources: SPEC §3.3 NAV, §3.5, §3.6, §5.2 mark.py, §6.2; catalog DO.C09, DO.C10, DO.C13; plan card `structures.mark`
(dollar Greeks via exposure; "DO-2 bounds" = DO-04); D6, D7; ERRATA DO-04, DO-07, DO-12, DO-17, DO-18, DO-19, DO-22, DO-23,
reader flags (inception identity; F5 mixes tickets).
```
def mark_structure(structure: SetStructure, pricer: PackagePricer, *, valuation=None, t_elapsed=None, greeks=False,
                   order=1, conventions=ConventionSet(), on_deep_leg="raise") -> MarkResult
def payoff_profile(structure: SetStructure, *, S_T, pricing_rate=None) -> PayoffProfile
def mark_curve(structure: SetStructure, pricer: PackagePricer, *, spots, valuation=None,
               t_elapsed=None) -> MarkCurve

@dataclass(frozen=True, kw_only=True, eq=False)
class PayoffProfile:      # contractual payoff (Q-model-free) + cash accrual (traded); no model
    S_T: np.ndarray; spot_return: np.ndarray          # S_T/ref − 1
    nav_T: np.ndarray; fund_return: np.ndarray        # per reference share; nav_T/ref − 1
    sleeve_T: float; sleeve_rate: float; sleeve_rate_source: str; expense_rate: float; T_term: float
    plateaus: Mapping[str, float]                     # "upside", "buffer", "shift_below_buffer_end" (decimal)
    kinks: np.ndarray                                 # (K_d, K_b, K_a, K_c)
    measures: Mapping[str, tuple[str, ...]]           # §0.5: nav_T/fund_return/plateaus ("Q-model-free", "traded"),
                                                      # sleeve_T ("traded",)
    note: str; units: Mapping[str, str]

@dataclass(frozen=True, kw_only=True, eq=False)
class MarkCurve:          # spots (n,), package_value (n,), fund_nav_per_ref_share (n,), fund_return (n,),
    ...                   # T_years, t_elapsed, as_of, measures (§0.5: package (pricer,); nav/return (pricer, "traded")),
                          # vol_move "sticky_strike", units
```
**`mark_structure`.**
- **Clock.** `clock = structure.resolve_clock(pricer.T, valuation=…, t_elapsed=…)` (S3; `ClockError` before trade or
  after expiry). T remaining = pricer.T ≥ 0. T = 0 at expiry is allowed, and the BS engine then gives undiscounted
  intrinsic.
- **Deep-leg check (S5)** with the same `on_deep_leg` semantics as §6. Sets `deep_leg_ok`.
- **Pricing.** `sp = price_structure(structure, pricer, as_of=clock.as_of, greeks=…, order=…, conventions=…)`.
- **Sleeve and NAV.**
  - `sleeve_per_share, r_s, source = structure.sleeve_at(clock.t_elapsed, pricing_rate=pricer.r)`.
  - package_value_share = sp.package_value.
  - fund_nav_per_ref_share = package + sleeve.
  - options_nav_usd = package·contracts·M; cash_sleeve_usd = sleeve·contracts·M; fund_nav_usd = their sum.
- **Outcome** (decimal returns; D6 level primary):
  - `cap_remaining_vs_spot` = K_c/spot − 1;
  - `cap_vs_level` = K_c/L − 1;
  - `cap_vs_reference` = K_c/ref − 1;
  - `buffer_start_distance` = K_a/spot − 1;
  - `buffer_end_distance` = K_b/spot − 1;
  - `spot_vs_reference` = spot/ref − 1;
  - `spot_vs_level` = spot/L − 1;
  - `T_remaining` (years).

**`payoff_profile`.**
- nav_T(S_T) = Σ side_i·`option_payoff`(right_i, K_i, S_T) + sleeve_T, with sleeve_T = `sleeve_at(T_term,
  pricing_rate)`.
- Plateaus (closed form):
  - upside = (K_c − K_d + sleeve_T)/ref − 1;
  - buffer = (K_a − K_d + sleeve_T)/ref − 1;
  - shift_below_buffer_end = (K_a − K_b − K_d + sleeve_T)/ref.
- The spec's upper bound cap + (1−m) is wrong: use cap + (1−m)e^{(r_s−e)T} − K_d/ref (DO-04).

**`mark_curve`.**
- `price_positions` with S of shape (n, 1) against the four rows (sticky-strike: σ_i fixed at the pricer's
  `leg_sigma(K_i)`; F frozen), at remaining T.
- fund_nav = package + sleeve(t). Returns are vs ref.
- Revision 3 (R4-01, R4-03): the S5 check runs before any pricing; the engine-error kinds "vs_reference" and
  "arbitrage" raise `DeepLegError` (no `on_deep_leg` in the frozen signature; §15 #5(d)); "negligibility" is
  recorded (`deep_leg_ok` False). Nested diagnostics of MarkResult, MarkCurve and StructureGrid are read-only.

**Acceptance (test_mark.py, test_payoff.py, test_mark_battery.py, test_mark_dollar_greeks.py, test_mark_edge_cases.py,
test_custodian_mark_comparison.py)**
- **F5 / DO.C09** (approximate replication: inferred r, q, slope, floor and F; tag in the docstring). Ticket-B
  structure, valuation 2026-07-18, F5 skew pricer (T = 307/365):
  - package 741.508065; Δ 0.584192 (catalog 741.508 / 0.584);
  - sleeve (t = 60/365, r_s .042 by `"pricing_rate"`) 8.209769;
  - NAV per ref share 749.717834;
  - with `sleeve_rate=0.0`: sleeve 8.153283 and NAV 749.661348;
  - options_nav_usd 15,275,066.13; cash_sleeve_usd 169,121.24;
  - outcome: cap_remaining_vs_spot 0.161139; cap_vs_reference 0.178291; cap_vs_level 0.170894;
    buffer_start_distance −0.008331; buffer_end_distance −0.107502; spot_vs_reference 0.014771; spot_vs_level
    0.008401.
  - Tolerances: rtol 1e-10 vs oracle (1e-6 on the printed 6-dp values).
- **Labels.** `measures["cash_sleeve_usd"] == ("traded",)`; `measures["fund_nav_usd"] == ("Q", "traded")`. No P label
  appears anywhere. `payoff_profile(...).measures["nav_T"] == ("Q-model-free", "traded")`.
- **`t_elapsed`-only marks.** `mark_structure(ticket_b, f5_pricer, t_elapsed=60/365)` equals the valuation-path result
  field by field (rtol 1e-14), and `result.as_of` == 2026-07-18T20:00.
- **Item 5** (`test_invariant_05_payoff_slopes_continuity_bounds`, `invariant`). Mock skew solve (plug 862.2231188):
  - Plateaus with `sleeve_rate=0.0`: 15.785644% / +0.110000% / +10.110000% (rtol 1e-12, DO-04).
  - D7 default (r_s = r = .042, T 1): 15.833257% / +0.157613% / +10.157613%.
  - Ticket B (actual strikes): static 17.933002% / +0.735611% / +10.167493%; D7 over 367/365 (sleeve_T 8.50497091)
    17.980882% / +0.783490% / +10.215372%.
  - On a dense S_T grid (2001 points, 0.3–1.6·ref), FD slopes of nav_T on cells that do not straddle a kink are in
    {0, 1} to 1e-12 abs. The measured max deviation is 2.9e-13 for the mock and 2.4e-13 for Ticket B. The three
    straddling cells give fractional slopes and are excluded, not asserted: mock 0.0769 / 0.0769 / 0.0868, Ticket B
    0.8172 / 0.3585 / 0.2167.
  - Continuity: |Δnav| ≤ |ΔS_T|·(1 + 1e-12) on every cell.
  - The fund return lies within [shift + (K_b/ref − 1), upside] for S_T ≥ K_b.
- **Item 6** (`test_invariant_06_inception_identity_every_pricer`, `invariant`; needs G3).
  - For each T1 pricer and the Ticket-B D6 mock: r = solve_plug(...), then mark_structure(r.structure, r.pricer,
    valuation=trade date, t_elapsed=0).
  - Assert |package − m·ref| ≤ 1e-8·ref and |NAV − ref| ≤ 1e-8·ref. This includes spot ≠ ref (Ticket-B D6 mock at
    spot 739.17).
- **Item 7** (`test_invariant_07_mark_to_payoff_as_t_to_zero`, `invariant`; corrected per DO-07).
  - Ticket-B legs, BS skew (.155, .55, .09) with F frozen at the F5 forward, T = 1e-9. Use a term-years copy of the
    structure with t_elapsed = T_term − 1e-9, so the clock is consistent. Away from strikes the residual is carry
    ((S·q + Σ K·r)·T), so the choice of forward does not affect the bound.
  - At S ∈ {600, 650, 700, 800, 900} (≥ 1% from every strike), |package − Σ side·payoff| ≤ 1e-6 absolute per share.
    This is SPEC §9 item 7's own bound, feasible at T 1e-9. The measured residuals are −9.87e-9, −1.05e-8, −3.07e-8,
    −9.13e-9 and −3.60e-8, so the margin is 28×. The looser DO-07 scaled bound 1e-6·S0 (7.35e-4) would not catch a
    carry-sign error, so it is not used.
  - Separately, T = 1e-13 (the T ≤ 1e-12 branch) equals the payoff to atol 1e-12·S. This is a limit test, not
    convergence.
  - Never test at spots equal to strikes (errors of ≈ 1.5e-3 at T 1e-9).
- **Item 9** (`test_invariant_09_greeks_sanity_and_dollarization`, `invariant`).
  - At mock inception (greeks=True): deep-leg vega |·| < 1e-8·S (measured 9.5e-14).
  - Package Δ 0.546303 in (0.3, 0.8), and equal to the oracle per-leg sum +0.988269 − 0.390106 + 0.188702 − 0.240562
    (atol 1e-9; DO-05).
  - `dollar_greeks` equal the §6 hand arithmetic (rtol 1e-12).
  - The flat-16% variant gives per-leg +0.988269 / −0.389438 / +0.174822 / −0.248284, Σ 0.525369 (DO-05
    clarification).
- **Mark curve.** At ds = 0, `mark_curve` equals `mark_structure` (rtol 1e-13). It is monotone non-decreasing in spot
  for BS skew marks on [0.6, 1.4]·ref (sanity). The 301-spot BS timing is reported, with a generous < 1 s bound
  marked `performance`, not 50 ms.
- **Clock errors.** A mismatched clock raises `ClockError`. Calling without valuation or t_elapsed raises.
- **Edge cases** (`test_mark_edge_cases.py`; SPEC §6.2 "spot deep through the cap or buffer: values pin to
  parity-consistent bounds"; §8 Phase 2 edge-case coverage). Asymptotes are model-free closed forms; measured
  residuals vs the oracle at τ = 307/365 are in brackets:
  - F5 pricer re-spotted with `with_market(spot=3·K_c = 2596.47)`: package → (K_c − K_d)·e^{−rτ} = 828.315910
    (atol 1e-8·S; measured 3.4e-13).
  - `with_market(spot=0.3·K_b = 199.575)`: package → S e^{−qτ} + (K_a − K_b − K_d)·e^{−rτ} = 261.824816 (atol 1e-8·S;
    measured 6.3e-11). These guard SPEC §10 risk (b), signs silently flipping in aggregation.
  - Valuation before trade_date (2026-05-18) raises `ClockError` naming both instants. Valuation after expiry
    (2027-05-22) raises "after expiry".
  - Mark at expiry: valuation 2027-05-21 with a BS pricer at T = 0 and spot S. Then `fund_nav_per_ref_share` equals
    `payoff_profile(structure, S_T=[S], pricing_rate=pricer.r).nav_T[0]` (atol 1e-12·S) at S ∈ {600, 700, 739.17,
    800, 900}, including a strike. This is the D7 consistency between the two sleeve paths: the sleeve at t = T_term
    with the same r_s. The deep-leg check passes, since BS at T = 0 equals forward intrinsic.
- **Custodian mark comparison (data-gated; plan §4 deferred rule).**
  `structures/test_custodian_mark_comparison.py::test_mark_matches_custodian_marks` is marked
  `pytest.mark.skip(reason="custodian marks not supplied (SPEC §6.2, §9)")`. Its inputs record holds a date, per-leg
  custodian marks and a tolerance proposal, all None. A non-skipped companion,
  `test_custodian_harness_is_collected_and_skipped`, checks the marker. This is a wiring test. The runbook section is
  in §11.

---

## 8. `dlab.structures.sensitivity` (B5; gate G5)
Sources: SPEC §3.9, §4 F7/T1/T2, §6.3, §6.4; catalog DO.C11; plan card `structures.sensitivity/scenarios`; ERRATA DO-01,
DO-02, DO-03, DO-13, DO-15, DO-16, DO-17, DO-21; reader flag (Jacobian lacks S, r, q, T).
```
def cap_curve(terms, marks, *, over, grid, spot, r, q, T, reanchor_forward=None, bracket=DEFAULT_BRACKET,
              xtol=DEFAULT_XTOL) -> CapCurve
    # over ∈ {"atm", "slope", "rate", "multiplier"}; full BS-marks re-solve per point (no derivatives).
    # "atm": LogMoneynessSkew.with_params(atm=x) or FlatVol(x); "slope": LogMoneynessSkew only;
    # "rate": r = x — reanchor_forward REQUIRED (bool): True → marks.with_forward(spot·e^{(x−q)T}), False → F frozen;
    # "multiplier": terms with multiplier = x. reanchor_forward must be None unless over == "rate".
    # FlatVol with over="rate": reanchor_forward is still REQUIRED (bool) for a uniform API, has no effect, and is
    #   recorded as diagnostics["reanchor_forward"] = "n/a (flat)".
    # Per-point failures (typed, §1.1): PlugExistenceError and MarksArbitrageError give NaN plus
    #   diagnostics["failures"] = [(x, type name, case or at_K, message)]. Everything else propagates: validation
    #   ValueError, ClockError, and DeepLegError. The last cannot occur for BS marks, whose reference is exact (S5), so
    #   if it does it is a bug and must surface.
def leg_bump_jacobian(terms, marks, *, spot, r, q, T, bump=0.01, bracket=DEFAULT_BRACKET,
                      xtol=DEFAULT_XTOL) -> LegJacobian
    # DO-03: role ρ bumped → BSMarksPricer(..., marks, leg_marks={ρ: marks.shifted(bump)}): a fixed leg sees σ(K_i)+bump
    # at its own strike only; role "cap" sees σ(K)+bump for every trial K of the short call; the deep call is never
    # touched by the cap bump (keyed by role, not by right). Also reports the parallel all-leg shift for contrast.
def compare_engines(terms, pricers: Mapping[str, PackagePricer], *, baseline: str | None = None, smile_strikes=None,
                    bracket=DEFAULT_BRACKET, xtol=DEFAULT_XTOL, on_deep_leg="raise") -> EngineTable
    # pricers is a Mapping name → pricer (a non-Mapping raises ValueError "pricers must be a mapping name → pricer");
    # EngineRow.name = the key (row identity), EngineRow.pricer_name = pricer.name (may repeat); baseline must be a key
    # (else ValueError naming the keys).
    # all pricers share spot, r, q, T (else raise). Deep-leg check first (S5). Method-check rows: dcap_bp vs a BS-flat
    # solve at the row's own σ (built internally, cached per σ). Model rows: reported, never asserted. Each row carries
    # implied_smile(pricer, smile_strikes or SMILE_RATIOS·ref) and the IV at K_a, K_b and K_plug.
    # Greeks are never summed across rows.
def method_check(table, *, tol_bp=METHOD_CHECK_BP) -> MethodCheck   # single criterion |Δcap| < tol_bp (DO-21)

@dataclass(frozen=True, kw_only=True, eq=False)
class CapCurve:    # over, grid (n,), plug (n,), cap_vs_level (n,), cap_vs_reference (n,), reanchor_forward,
    ...            # measure "Q", units, diagnostics
@dataclass(frozen=True, kw_only=True, eq=False)
class LegJacobian: # roles (4,), cap_base, cap_bumped (4,), dcap (4,) [decimal cap per +bump absolute vol],
    ...            # parallel_cap, parallel_dcap, bump, basis "cap_vs_level", measure "Q", units, diagnostics
@dataclass(frozen=True, kw_only=True, eq=False)
class EngineRow:   # name (mapping key), pricer_name, kind, measure, model_id, vega_kind, vol_basis, plug, cap_vs_level,
    ...            # cap_vs_reference, dcap_bp_vs_bs_flat (NaN unless method-check), dcap_bp_vs_baseline (NaN without
                   # baseline), deep_leg: DeepLegCheck, smile: SmileResult, structure_iv: Mapping[str, float | None],
                   # roll: RollResult, units
@dataclass(frozen=True, kw_only=True, eq=False)
class EngineTable: # rows: tuple[EngineRow, ...] (mapping order), bs_flat_caps: Mapping[float, float],
                   # measures: Mapping[str, tuple[str, ...]] (row name → (row.measure,)), units, diagnostics
@dataclass(frozen=True, kw_only=True, eq=False)
class MethodCheck: # passed, tol_bp, max_abs_bp, rows ((name, dcap_bp), ...), failures (names), measure "Q", units
```
- The direction of the cap response is empirical, not a theorem. The docstring states sign(dK/dσ_ATM) =
  sign(vega_C(K_plug) − [vega_P(K_a)σ_a − vega_P(K_b)σ_b]/σ_ATM) (DO-16) and pins values.

**Acceptance (test_sensitivity.py, test_compare_engines.py)**
- All cap values are pinned vs `_p4_oracle` at runtime (|Δcap| ≤ 1e-8); 4-dp strings are documentation.
- **Item 4 and item 11-T2** (`test_invariant_04_jacobian_signs`, `invariant`; `test_invariant_11_t2_anchors`,
  `replication`). Base 15.675644%:

  | bumped role | cap | Δcap (pts) |
  |---|---|---|
  | deep | 15.675644% | +0.000000 |
  | buffer_start | 14.015418% | −1.660226 |
  | buffer_end | 17.025119% | +1.349475 |
  | cap | 17.143854% | +1.468210 |
  | parallel (contrast) | 16.626082% | +0.950438 |

  - Signs: put_a down, put_b up, call up, |deep| < 1e-6 (measured 0).
  - 4-dp strings: 14.0154 / 17.0251 / 17.1439 (S15: 17.143854 is 0.4e-5 pts from a rounding boundary).
  - Wall clock < 10 s (binding, SPEC §8 Phase 3; measured ≈ 10 ms for BS).
- **Item 3** (`test_invariant_03_cap_monotonicity_feasible_grids`, `invariant`). Strictly increasing on, and pinned at:

  | over | grid | caps (%) |
  |---|---|---|
  | atm | 0.12 / 0.16 / 0.20 | 12.5529 / 15.6756 / 19.5877 |
  | rate, reanchor_forward=True | 0.02 / 0.042 / 0.06 | 11.0913 / 15.6756 / 19.6396 |
  | rate, reanchor_forward=False | same | 11.2732 / 15.6756 / 19.4974 |
  | multiplier | 0.98 / 0.9889 / 0.995 | 12.0818 / 15.6756 / 18.9356 |

  - Floor counter-example (DO-16), asserted non-monotone so a later "fix" cannot hide it: atm 0.085 / 0.09 / 0.095 /
    0.10 gives 11.6923 / 11.7830 / 11.3064 / 11.4898%. atm ≤ 0.08 gives a constant 11.5965%.
- **Slope** (regression only; sign not asserted a priori): 0 / 0.25 / 0.55 / 1 gives 16.2182 / 15.9449 / 15.6756 /
  15.3695%. Slope 1 has deep put 1.4794e-6 and σ(K_d) 0.901659. It passes S5 only through the exact `bs_iv`
  reference (DO-26). Under revision 1's forward-intrinsic guard it was refused.
- **F7 endpoints.** atm 0.10 → 11.4898%; 0.25 → 25.1509% (deep put 9.2333e-7, which was within 8% of the old guard).
- **`cap_curve` arguments.** `over="rate"` without `reanchor_forward` raises. `reanchor_forward` with `over="atm"`
  raises. `over="slope"` with FlatVol raises. FlatVol with `over="rate", reanchor_forward=True` runs and records
  "n/a (flat)".
- **`cap_curve` failures.** `over="multiplier"` with grid (0.9889, 1.02) gives a finite cap and NaN. The failures entry
  has type `PlugExistenceError` and case "a". `over="slope"` with grid (0.55, −3.0) gives NaN with
  `MarksArbitrageError`. A clock-mismatched T raises; it is not NaN.
- **`compare_engines` identity.**
  - `compare_engines(terms, {"a": p1, "b": p2})` with p1.name == p2.name == "bs_marks" gives rows named "a" and "b".
  - A list of pricers raises ValueError.
  - `baseline="zz"` (not a key) raises.
  - `format_t1` shows the keys.
- **Item 8** (`test_invariant_08_method_rows_within_5bp`, `invariant`).
  - `compare_engines(terms, fixtures.mock_pricers())` on the mock: keys bs_flat, crr801, lr801, fdm301, bs_skew,
    merton, heston.
  - `method_check(table).passed`, with Δcap: CRR −0.94 bp, LR +0.0002 bp, FDM +0.16 bp (each 1e-4 bp vs oracle).
  - The max |Δ| is 0.94 bp, a ≥ 4 bp margin.
  - Model rows are reported, not asserted: skew 15.6756%, Merton 15.7565%, Heston 13.8086%.
  - A synthetic method-check row at 6 bp fails `method_check`. There is no |ΔK| < 0.5 alternative criterion.
- **Smiles.** Engine IVs at K_a, K_b and K_plug are attached (§5.2 table values; 1e-8).
- **Labels.** Every row carries its own measure and vol_basis. `EngineTable.measures` maps each row name to
  `(row.measure,)`.

---

## 9. `dlab.structures.scenarios` (B5; gate G5)
Sources: SPEC §4 T3, §5.2 scenarios.py; catalog DO.C12; Phase 3 contract §3 (DO T3 shock set accepted), L11; ERRATA
DO-17, DO-25, HP-28.
```
def structure_scenario_grid(structure, pricer, *, valuation=None, t_elapsed=None, spot_shocks=T3_SPOT_SHOCKS,
                            vol_shocks=T3_VOL_SHOCKS, horizon=0.0, taylor_level="B",
                            allow_large_vol_shocks=False) -> StructureGrid
    # clock = structure.resolve_clock(pricer.T, ...)  (as_of = valuation instant, or trade_instant + t: §2.3);
    # book = structure_book(structure, as_of=clock.as_of, T=pricer.T)  (post-condition τ = pricer.T, §3.1);
    # snapshot = structure_snapshot(structure, pricer, as_of=clock.as_of);
    # grid = revalue_grid(book, snapshot, spot_shocks=…, vol_shocks=…, policy=structure_policy(pricer),
    #                     taylor_level=…, horizon=…, allow_large_vol_shocks=…)
    # sleeve_pnl_usd = (sleeve(t + horizon) − sleeve(t))·contracts·M (0.0 when horizon = 0); nav = options + sleeve.

@dataclass(frozen=True, kw_only=True, eq=False)
class StructureGrid:
    grid: GridResult                     # Phase 3 result (pnl (n_s, n_v), taylor, error, base_value, n_invalid, …)
    spot_shocks: np.ndarray; vol_shocks: np.ndarray; horizon: float
    options_pnl_usd: np.ndarray          # = grid.pnl
    sleeve_pnl_usd: float
    nav_pnl_usd: np.ndarray              # options + sleeve
    base_options_value_usd: float        # = grid.base_value
    measures: Mapping[str, tuple[str, ...]]   # options (pricer,), sleeve ("traded",), nav (pricer, "traded")
    deep_leg_ok: bool                    # revision 3 (R4-01): the S5 check at the base; the engine-error kinds
                                         # "vs_reference" / "arbitrage" raise DeepLegError before any pricing
    units: Mapping[str, str]; diagnostics: Mapping[str, Any]
    vol_move: str = "sticky_strike"; forward: str = "frozen"
```
- Vol shocks are absolute decimals. |dv| ≥ 1 raises (Phase 3 guard).
- Merton and Heston pricers allow spot-only grids. Any dv ≠ 0 raises the Phase 3 L11 error, passed through unchanged.

**Acceptance (test_scenarios.py)**
- **T3** (DERIVED; independent closed form; rtol 1e-10). Ticket B at F5, 206 contracts. Rows ds = −10 / −5 / −2 / 0 /
  +2 / +5 / +10%; columns dv = −3 / 0 / +3 vol points:
  ```
  [-926618.38, -962191.94, -1015302.64]
  [-442556.47, -466080.36,  -522975.48]
  [-153683.71, -182407.23,  -247464.98]
  [  37869.27,       0.00,   -72751.22]
  [ 226897.67,  176087.39,    94305.27]
  [ 500925.45,  426194.68,   329580.22]
  [ 911988.44,  797387.20,   677722.43]
  ```
- **Centre cell** (ds = 0, dv = 0 is index `[3, 1]`): |pnl[3, 1]| ≤ 1e-12·Σ|N_i V_i|.
- **Row ordering (DO-25).** pnl[:, 0] > pnl[:, 1] > pnl[:, 2] in every row. No corner-sign assertion from the SPEC prose.
- **Point-in-time clock** (revision-2 blocker regression):
  - `structure_scenario_grid(..., t_elapsed=60/365)` equals `structure_scenario_grid(..., valuation="2026-07-18")`
    cell by cell (rtol 1e-14).
  - `grid.base_options_value_usd` equals `mark_structure(...).options_nav_usd` = 15,275,066.13 (rtol 1e-12). A book
    stamped at the trade instant would give 15,183,278.87.
- **Wiring and labels** (wiring test, not a golden). The grid equals the Phase 3 `revalue_grid` called directly on the
  same book and snapshot (rtol 1e-14); the T3 values above are the golden. `vol_move == "sticky_strike"`;
  `measures["nav"] == (pricer.measure, "traded")`.
- **Horizon.** With horizon = 1/365·k (k = 1) the sleeve P&L is (sleeve(61/365) − sleeve(60/365))·20,600 (rtol 1e-12)
  and nav = options + sleeve.
- **Model engines.** A Merton or Heston pricer with vol_shocks (−.03, 0, .03) raises naming the vol_basis. With
  `vol_shocks=(0.0,)` it runs.
- **Performance** (reported; two readers): BS 7×3 ≈ 8.5–17.5 ms; CRR 519–925 ms; FDM 618–1108 ms; Heston spot-only
  7×1 232–339 ms; Merton spot-only 65 ms.

---

## 10. The 11-item invariant battery (plan §4 Phase 4 exit)
Each test lives in its owner's file. Items 1–10 are marked `invariant` and item 11 `replication`. The lead's meta-test
`tests/structures/test_invariant_battery.py` parses the files with `ast` and asserts that every node below exists and
carries its mark. It also asserts that the four library anchors are still collected.

Validation tiers (plan §5.1; "all tiers green" at exit):
- T0 (identities): items 1, 5 and 6.
- T1 (limits): item 7 and the §7 edge-case asymptotes.
- T2 (cross-method): item 8.
- T3 (replication): item 11.
- T4 (synthetic known-outcome recovery): `structures/test_roll.py::test_known_plug_recovery_every_pricer` (§6).

The meta-test also checks that the T4 node exists.

| # | invariant (SPEC §9, corrected) | node id (under src/dlab/tests) | tolerance (feasible) | measured |
|---|---|---|---|---|
| 1 | budget identity, every pricer + Ticket-B D6 mock | `structures/test_roll_anchors.py::test_invariant_01_budget_identity_every_pricer` | ≤ 1e-8·ref | bound 2.1e-7 at xtol 1e-6; residual 0 to 1.6e-8 abs |
| 2 | g increasing (3 probes); permuted brackets agree | `structures/test_roll_existence.py::test_invariant_02_uniqueness_and_permuted_brackets` | ≤ 2·xtol | ≤ 1.2e-10 at xtol 1e-12 |
| 3 | cap strictly increasing on feasible grids (atm above the floor, r with the F treatment stated, m); floor counter-example non-monotone | `structures/test_sensitivity.py::test_invariant_03_cap_monotonicity_feasible_grids` | strict order + 1e-8 values | DO-13/16 grids |
| 4 | +1 vol pt: put_a down, put_b up, call up, deep \|Δ\| < 1e-6 | `structures/test_sensitivity.py::test_invariant_04_jacobian_signs` | signs + 1e-8 | deep 0.0 |
| 5 | payoff slopes ∈ {0,1} off kinks; continuity; DO-04/D7 plateaus | `structures/test_payoff.py::test_invariant_05_payoff_slopes_continuity_bounds` | 1e-12 | exact |
| 6 | inception identity (package m·ref, NAV ref) for every pricer, any spot | `structures/test_mark_battery.py::test_invariant_06_inception_identity_every_pricer` | ≤ 1e-8·ref | ≤ 2.1e-7 |
| 7 | mark → payoff as T → 0 (DO-07: T 1e-9, spots ≥ 1% from strikes) + T ≤ 1e-12 branch | `structures/test_mark_battery.py::test_invariant_07_mark_to_payoff_as_t_to_zero` | 1e-6 abs per share (SPEC §9) | ≤ 3.6e-8 |
| 8 | method ≠ model: CRR-801 and FDM-301×200 within 5 bp of BS flat (LR control) | `structures/test_compare_engines.py::test_invariant_08_method_rows_within_5bp` | \|Δcap\| < 5 bp | −0.94 / +0.16 / 0.00 bp |
| 9 | deep vega ≈ 0; package Δ in (0.3, 0.8) = oracle sum; dollarization = hand arithmetic | `structures/test_mark_battery.py::test_invariant_09_greeks_sanity_and_dollarization` | 1e-8·S; 1e-9; rtol 1e-12 | 9.5e-14; 0.546303 |
| 10 | marks safety (S11): slope −3 refused (`MarksArbitrageError`); slopes 0/.55/1/−1 pass S5 and S6; PerLegMarks no silent extrapolation; quote-ladder variant skipped (P6) | `structures/test_roll_existence.py::test_invariant_10_marks_safety` (+ `::test_invariant_10_quote_ladder_safety_deferred_to_p6`, skipped) | sign / raise | +1.0355e-2 |
| 11 | T1 (Heston 13.8086% corrected), T2, F1, F2 anchors; library anchors | `structures/test_roll_anchors.py::test_invariant_11_t1_anchors`; `structures/test_sensitivity.py::test_invariant_11_t2_anchors`; `structures/test_pricing_anchors.py::test_invariant_11_f1_f2_anchors`; existing `test_pricing_core.py::test_bs_known_value_hull`, `test_measures.py::test_mfiv_recovers_sigma_squared_in_bs_world`, `test_measures.py::test_bl_density_recovers_lognormal`, `test_measures.py::test_heston_eq27_transforms` | 1e-8 cap; F1 < 1e-5; F2 1e-10/1e-9 | dlab vs oracle ≤ 1.1e-14 |

---

## 11. Ticket-B reconciliation (DO.C16): skipped test + runbook
- **Test** `structures/test_ticket_b_reconciliation.py` (B3):
  - one parameterized test, `test_ticket_b_plug_reconciles`, over a single input record `INPUTS` (dict, every value
    None);
  - marked `pytest.mark.skip(reason="execution-day data not supplied (SPEC §7 item 1); see
    docs/runbooks/ticket_b_reconciliation.md")`.
  - Fixed by the contract: `ticket_b_terms(observed_strikes=True)`. Its ratios are K_obs/L, so ratio·L reproduces the
    traded 7.39 / 739.17 / 665.25 to 1e-12 (OBSERVED; budget m·734.53; T = 367/365).
    - The spec-ratio terms (7.3917, 665.253) would build in a systematic plug error of −0.0101 at spot 734.53 (845.898031
      vs 845.887897) and −0.0086 at 739.17 (836.470693 vs 836.462118), mock skew. That is −0.14 bp of cap, or 2.7% of
      the proposed tolerance, and it is avoidable.
    - The runbook states which strikes are used.
  - Inputs the human fills:
    - execution spot;
    - funding rate (continuous ACT/365F);
    - dividend yield (continuous) or a note that a schedule was used (not wired in P4);
    - per-leg traded IVs (PerLegMarks with a declared interpolator and extrapolation) or per-leg prices. Revision 3
      (R3-05): prices-only inputs are supported; the fills at K_b, K_a, K_c are inverted with `implied_vol` (code
      "ok" required; deep leg excluded) into a 3-node ladder with the declared interpolation and a REQUIRED
      declared extrapolation; the cap node is then the realized strike's own fill, so the solve tests the budget
      identity on the fills, and the report states the ladder source. A refusal names exactly the missing keys;
    - provenance strings.
  - The body solves with the default bracket and asserts |K_plug − 865.49| ≤ `INPUTS["tol_strike"]` (owner decision;
    proposal 0.05%·L ≈ 0.37, i.e. ≈ 5 bp of cap).
  - It reports the target conditionally (cap 17.8291% vs ref; 17.0894% vs L) and a residual decomposition: mid-vs-fill
    leg values, and marks vs fills at K_a, K_b and K_c.
  - It never calibrates r, q or vol to hit the plug (overfit risk).
- **Collected-and-skipped check** (wiring test; self-fulfilling by design, labelled as such). A second, non-skipped test,
  `test_reconciliation_harness_is_collected_and_skipped`, asserts that the skip marker and the reason text exist.
- **Runbook** `docs/runbooks/ticket_b_reconciliation.md` (lead, at integration; written in the review round and
  pinned by `test_ticket_b_reconciliation.py::test_wiring_runbook_exists_and_covers_every_input`). It covers:
  - purpose and target (both cap bases, DO-11);
  - every input with units and provenance (where it comes from on the desk, the timestamp at fill);
  - what is fixed (T, budget basis, strike level; D6);
  - how to run the test;
  - how to read the residual decomposition;
  - what must not be done (tuning r, q or vol to the plug);
  - the open questions (dividend treatment SPEC §7 #3 and §15 #17; settlement instant §15 #9);
  - a **Custodian mark comparison** section for the §7 skipped test
    `test_custodian_mark_comparison.py::test_mark_matches_custodian_marks`. Inputs: valuation date and instant,
    per-leg custodian or accountant marks (price per share, with their source and timestamp), the spot, r and q the
    custodian used if known, and a tolerance proposal (per leg ≤ 0.01 USD/share or 1 bp of NAV, owner decision). It
    also covers how to read differences: model vs marks vs inputs.

---

## 12. `dlab.viz.structures` and `notebooks/defined_outcome.py` (B6; gate G6)
Sources: SPEC §4 (F1–F7, T1–T3), §8 Phase 4; catalog DO.C18; plan §4 P4 bullet 2, §8 Phase 4 demo; ERRATA DO-01, DO-08,
DO-09, DO-10 (F8 deferred), DO-25.

**Import rules (as Phase 3 §11).**
- Module-level imports are numpy, stdlib and dlab only.
- Every `plot_*` function calls `require_extra("matplotlib.pyplot")` inside itself.
- `import dlab.viz.structures` succeeds without matplotlib, which the numpy-1.26 venv proves.
- The lead adds lazy exports in `viz/__init__`. `dlab/__init__` never imports viz.
```
# plot data (pure numpy; each object carries caption, units and measure or measures per §0.5; eq=False;
# no hand-typed numbers). params=None → fixtures.F1_PARAMS / F2_PARAMS resolved lazily inside the function, so
# importing dlab.viz.structures never imports dlab.structures.fixtures at module level (B6 starts before G1).
def binomial_convergence_data(*, params=None, steps=tuple(range(11, 402, 10))) -> ConvergenceData        # F1
def dynamics_smile_data(*, params=None, ratios=SMILE_RATIOS) -> DynamicsSmiles                           # F2
def cost_curve_data(terms, pricer, *, ratios=np.linspace(1.02, 1.5, 241)) -> CostCurve                     # F3
def payoff_figure_data(structure, *, pricing_rate, s_ratio=(0.6, 1.4), n=401) -> PayoffFigureData       # F4 (D7 + static)
def mark_walk_data(structure, pricer, *, valuation, spots) -> MarkWalkData                               # F5
def engine_smile_data(table: EngineTable) -> EngineSmileData                                            # F6
def cap_curve_panels(terms, marks, *, spot, r, q, T, atm_grid=np.linspace(0.10, 0.25, 61),
                     slope_grid=np.linspace(0.0, 1.0, 41)) -> CapCurvePanels                            # F7
# text tables (pure python; no pandas)
def format_blotter(rows, *, title=None) -> str
def format_t1(table: EngineTable) -> str; def format_t2(jac: LegJacobian) -> str
def format_t3(grid: StructureGrid) -> str
# plots (lazy matplotlib) — one per figure; save via dlab.viz.attribution.save_figure
def plot_binomial_convergence(d, *, ax=None); def plot_dynamics_smiles(d, *, ax=None); def plot_cost_curve(d, *, ax=None)
def plot_payoff(d, *, ax=None); def plot_mark_walk(d, *, ax=None); def plot_engine_smiles(d, *, ax=None)
def plot_cap_curves(d)
```
**Captions** state the parameters:

| figure | caption content |
|---|---|
| F1 | S 100, K 105, T .5, r .05, q .01, σ .22; odd n 11…401; CRR vs LR; \|LR(201)−BS\| = 7.4067e-6 < 1e-5 (DO-08) |
| F2 | S = K = 100, T .5, r .05, q .01 (DO-09); the three parameter sets; ATM 7.1433 / 9.1557 / 6.7993 |
| F3 | mock skew; budget line m·S0; plug and cap annotated |
| F4 | buffer band [−10%, 0] shaded; cap marked; D7 sleeve at r_s = r = 4.2% solid, r_s = 0 dashed; plateau values |
| F5 | "Ticket-B strikes marked on 2026-07-18 at spot 745.38 (Ticket-A reference); T = 307/365; r, q, slope, floor and F inferred"; D7 sleeve at t = 60/365; point at today's spot |
| F6 | flat 16%, skew, Merton σ_diff variance-matched [H], Heston adaptive quadrature (uncalibrated, Feller −0.1476); markers at the 90% / 100% puts; shaded plug zone 112–122% (revision 3: the implementation shades the zone computed from the table rows, 113.81%–116.22% of ref on the mock, and says so in the caption; P4 deviation #14) |
| F7 | σ_ATM ∈ [0.10, 0.25] at slope .55; s ∈ [0, 1] at atm .16; "direction empirical (DO-13, DO-16)" |

**Notebook** `notebooks/defined_outcome.py`:
- `# %%` cells; `matplotlib.use("Agg")`; output directory `$DLAB_FIGURE_DIR` or `docs/figures/defined_outcome/`; stdout
  reconfigured to UTF-8.
- Every number is computed; none is typed in. The notebook never imports `dlab.tests`.
- In order it:
  1. builds the mock from `dlab.structures.fixtures` (terms, `mock_pricers()`, `f5_pricer()`,
     `ticket_b_d6_pricer(spot)`);
  2. prints T1 via `compare_engines` + `format_t1`: BS flat, CRR-801, LR-801 control, FDM 301×200, BS skew, Merton,
     Heston (corrected 13.8086%, with a DO-01 note), with Δcap bp and deep-leg residuals;
  3. prints `method_check`;
  4. prints T2;
  5. prints the F1 and F2 anchors;
  6. prints the inception blotter (`format_blotter`) and the DO-04 / D7 plateaus;
  7. prints the Ticket-B D6 mock rows (G20) and the F5 mark summary;
  8. prints T3 with a DO-25 note;
  9. writes `f1_binomial_convergence.png`, `f2_three_dynamics_iv.png`, `f3_cost_vs_plug.png`,
     `f4_defined_outcome_payoff.png`, `f5_mark_walks_down.png`, `f6_engine_smiles.png` and `f7_cap_curves.png`.
- F8 is not produced (DO-10; deferred).

**Tests.**
- `tests/viz/test_structures_plot_data.py` (pure numpy; always runs):
  - F1 errors at n = 201 (signed): LR −7.406702e-6, CRR +4.043070e-3;
  - F2 ATM values;
  - F3 points Π(1.02·S0) = 700.989125, Π(1.1568·S0) = 737.113240, Π(1.5·S0) = 751.839993; budget 737.106282; the
    curve crosses the budget at the plug (1e-6);
  - F4 plateaus;
  - F5 curve at today's spot = the F5 package (rtol 1e-12);
  - F6 values from §5.2;
  - F7 panel endpoints (11.4898 / 25.1509%; slope 16.2182 / 15.3695%);
  - `format_*` output contains the expected 4-dp strings, and `format_t1` shows the row keys;
  - captions contain their parameters;
  - every plot-data object has valid `measure` or `measures` per §0.5 (the mixed ones are listed there);
  - `import dlab.viz.structures` adds no `dlab.structures.fixtures` import (checked in a subprocess via
    `sys.modules`, with the fixtures module purged first, because since G7 `import dlab.structures` loads it; revision
    3, R5-09), and `params=None` is resolved at call time;
  - `format_t3` column headers state the vol shock in vol points ("dv -3 vol pts" / "dv +0 vol pts" / "dv +3 vol
    pts"; revision 3, R5-13).
- `test_structures_figures.py`: `importorskip("matplotlib")`; each figure saves to `tmp_path`.
- `test_defined_outcome_notebook.py`:
  - `importorskip`, then `runpy` in-process with `DLAB_FIGURE_DIR=tmp_path`;
  - asserts the 7 files and that stdout contains "13.8086", "16.2182", "16.2088", "16.2198", "15.6756", "15.7565",
    "14.0154", "17.0251", "17.1439", "7.1433", "9.1557" and "6.7993";
  - marked `slow` if > 5 s; a cp1252 subprocess run is `slow` (Phase 3 pattern).
- B6 writes figures only to `$DLAB_FIGURE_DIR` or `tmp_path`, never into `docs/`. Only the lead regenerates
  `docs/figures/defined_outcome/` at close-out with `[plot]`, so the folder has a single owner.

---

## 13. Builders, order, commands, working rules

### 13.1 File ownership (disjoint; nobody edits another builder's file)
| builder | source files (new [N] / extend [X]) | test files (new, under `src/dlab/tests/`) |
|---|---|---|
| **Lead** | wave 0: `structures/_schema.py` [N] (incl. typed exceptions, DOLLAR_KEYS), `structures/__init__.py` [N] (**docstring and `__all__ = []` only**; no import lines until G7), `tests/_p4_oracle.py` [N], `tests/structures/__init__.py` [N] (before any builder test file: `tests/exposure/test_pricing.py` and `test_scenarios.py` already exist, so a missing package `__init__` gives pytest "import file mismatch"), ERRATA §0.4 entries and register counts, branch. Integration: `structures/__init__.py` [X] (import lines and exports), `src/dlab/__init__.py` [X] (`structures` subpackage in `__all__`), `viz/__init__.py` [X] (lazy exports), `tests/_p4_structures.py` (after G1 + G2), `specs/ERRATA.md`, `CHANGELOG.md` (v0.5.0; with the SPEC §7 table below), `IMPLEMENTATION_PLAN.md` (tracker; header and §1.4 counts; P4 deviations listed below; "DO-2 bounds" → DO-04), `docs/TRACEABILITY.md` (TR-P4-NN rows; spec-phase row → "P4: structures; P6: QuoteLadder/LadderPricer (DO.C03/C07/C14), F8 pending DO-10; P5: Algorithm E (DO.C19); deferred: io (DO.C17), Ticket-B real run, custodian marks"), `docs/conventions.md` (§9 structures), `README.md`, `docs/runbooks/ticket_b_reconciliation.md` [N] (incl. the custodian section), `docs/contracts/phase4_contract.md` (archive of this file), `_version.py` (0.5.0), regenerated `docs/figures/defined_outcome/*` (sole owner) | `infra/test_p4_oracle.py`, `structures/test_structures_hygiene.py`, `infra/test_p4_imports.py`, `structures/test_invariant_battery.py`, `structures/test_result_labels.py`; targeted Edit of `infra/test_repo_hygiene.py` (facade list gains `structures`) |
| **B1** definitions, bridge, fixtures | `structures/definitions.py` (incl. `structure_instant`, result types), `structures/bridge.py`, `structures/fixtures.py` (incl. lazy pricer builders) [N]; `data/fixtures/defined_outcome_tickets.json` [N] | `structures/test_definitions.py`, `test_sleeve.py`, `test_bridge.py`, `test_fixtures.py`; writes `tests/_p4_structures.py` at G1 (complete and runnable at G1 + G2) |
| **B2** marks, pricing | `structures/marks.py`, `structures/pricing.py` [N] | `structures/test_marks.py`, `test_pricing.py`, `test_deep_leg.py`, `test_pricing_anchors.py` |
| **B3** roll | `structures/roll.py` [N] | `structures/test_roll.py`, `test_roll_existence.py`, `test_roll_anchors.py`, `test_roll_d6.py`, `test_roll_edge_cases.py`, `test_ticket_b_reconciliation.py` |
| **B4** mark | `structures/mark.py` [N] | `structures/test_mark.py`, `test_payoff.py`, `test_mark_battery.py`, `test_mark_dollar_greeks.py`, `test_mark_edge_cases.py`, `test_custodian_mark_comparison.py` |
| **B5** sensitivity, scenarios | `structures/sensitivity.py`, `structures/scenarios.py` [N] | `structures/test_sensitivity.py`, `test_compare_engines.py`, `test_scenarios.py` |
| **B6** viz, notebook | `viz/structures.py` [N]; `notebooks/defined_outcome.py` [N] (figures to `$DLAB_FIGURE_DIR` / `tmp_path` only) | `viz/test_structures_plot_data.py`, `test_structures_figures.py`, `test_defined_outcome_notebook.py` |

**Lead close-out text duties (revision 2).**
- **IMPLEMENTATION_PLAN P4 deviations** (cite SPEC §5.2/§6.1, MC9 and D6/D7; §15 numbers where the owner confirms):
  1. S10 (structures as Books; no new Instrument).
  2. S11 (battery item 10 re-scope).
  3. S16 (two term classes, no `strike_convention`).
  4. DO-26 (deep-leg reference and tolerance).
  5. `mark_structure` takes a pricer object, not `(valuation | T, spot, r, q, marks)`, and defaults to
     `greeks=False` (§15 #10).
  6. `cap_curve` takes marks plus explicit spot/r/q/T and is BS-marks only, instead of a `pricer_factory` (§15 #19).
  7. The pricing spot never defaults to the reference (S1), whereas SPEC §6.1 says "S0 — by default the reference".
  8. `variance_matched_sigma` raises on a binding floor (`allow_floor=True` to accept), whereas MC9's
     `sqrt(max(·, ε))` floors silently.
  9. `PerLegMarks` takes strike and vol arrays plus a declared interpolator, not `(mapping, interpolator)`.
  10. D6 is realized through the terms fields `reference` and `strike_setting_level`, not `solve_plug` arguments (§15
      #20).
  11. D7's S0 is read as `ref` (S0 := reference).
  12. Typed exceptions subclass ValueError.
  13. Plan wording: "DO-2 bounds" → DO-04.
  14. (revision 3, R5-12) The F6 plug zone is computed from the engine-table rows (113.81%–116.22% of ref on the
      mock, spanning all 7 rows), not the band 112–122% typed in SPEC §4 F6; the caption says so.
- **CHANGELOG v0.5.0** contains a table "SPEC §7 Unresolved 1–8 → resolution / carried forward / owner question #":
  - #1 → carried forward (§11 harness + runbook; §15 #8);
  - #2 → default m·ref (§15 #1);
  - #3 → continuous q, DividendSchedule not wired (§15 #17);
  - #4 → D7 expense drag (§15 #4);
  - #5 → ACT/365F + 20:00Z (§15 #9);
  - #6 → io not built (§15 #12);
  - #7 → `exposure.aggregate` only (§15 #18);
  - #8 → inherited, non-blocking (European legs).
  The entry also records the ERRATA count corrections (§0.4).

**Import order and exports.** `test_p4_imports.py` imports each package in a fresh subprocess.
- At G0, `structures/__init__` holds only its docstring and `__all__ = []`, so `import dlab.structures.<module>` works
  for every builder while sibling modules are missing. At G7 the lead adds the imports in this order, pinned by
  `test_p4_imports.py` as Phase 3's INIT_ORDER test does: `_schema`, `definitions`, `marks`, `pricing`, `bridge`,
  `fixtures`, `roll`, `mark`, `sensitivity`, `scenarios`.
- `structures` imports `dlab.exposure` (book, pricing, aggregation, scenarios) and `dlab.attribution.events`
  (`option_payoff`). Neither `exposure` nor `attribution` imports `structures`.
- `viz.structures` imports `structures` (and `viz.attribution.save_figure`).
- `dlab/__init__` adds `from . import structures` after `exposure` and `attribution`, and lists `"structures"` in
  `__all__`.
- No package re-exports a function under the name of one of its submodules (`mark`, `marks`, `roll`, `pricing`,
  `bridge`, `fixtures`, `sensitivity`, `scenarios`, `definitions`).
- Public exports:

  | module | exports |
  |---|---|
  | _schema | StructureError, PlugExistenceError, DeepLegError, MarksArbitrageError, ClockError (re-exported by the package) |
  | definitions | Leg, BufferCapTerms, SetStructure, Clock, LegRow, RollResult, MarkResult, sleeve_value, structure_instant |
  | marks | VolMarks, FlatVol, LogMoneynessSkew, PerLegMarks, ShiftedMarks, CalibratedSurfaceAdapter |
  | pricing | PackagePricer, BSMarksPricer, LatticePricer, FDMPricer, MertonPricer, HestonPricer, DeepLegCheck, deep_leg_check, SmileResult, implied_smile, variance_matched_sigma |
  | bridge | structure_book, structure_policy, structure_snapshot, price_structure, StructurePricing |
  | fixtures | TICKET_A, TICKET_B, MOCK_MARKET, F5_MARK, F1_PARAMS, F2_PARAMS, ticket_a_terms, ticket_b_structure, ticket_b_terms, mock_skew, f5_skew, mock_pricers, f5_pricer, ticket_b_d6_pricer |
  | roll | solve_plug |
  | mark | mark_structure, payoff_profile, mark_curve, PayoffProfile, MarkCurve |
  | sensitivity | cap_curve, leg_bump_jacobian, compare_engines, method_check, CapCurve, LegJacobian, EngineRow, EngineTable, MethodCheck |
  | scenarios | structure_scenario_grid, StructureGrid |

**Lead labels test** (`test_result_labels.py`). It does a smoke run on the mock and F5. Covered types: LegRow,
RollResult, MarkResult, PayoffProfile, MarkCurve, CapCurve, LegJacobian, EngineRow, **EngineTable**, MethodCheck,
StructureGrid, DeepLegCheck, SmileResult, StructurePricing and the B6 plot-data objects (ConvergenceData,
DynamicsSmiles, CostCurve, PayoffFigureData, MarkWalkData, EngineSmileData, CapCurvePanels).
- Each has a valid `measure` or `measures` (never both), per the §0.5 single-or-mixed rule, and a units entry for every
  numeric field.
- **Clock** is checked for units only.
- Each `measures` key names an existing field or series.
- Every result type is `eq=False`.
- No key or identifier matches `\bgamma_usd\b`.

### 13.2 Dependency order (gates; a builder may start independent parts early, writing tests first against `_p4_oracle`, but integrates only after its gate)
0. **G0 (lead, before any builder starts):**
   - `_schema.py`, including the typed exceptions, DOLLAR_KEYS and EMPTY.
   - `_p4_oracle.py` with its self-test.
   - `structures/__init__.py` with docstring and `__all__ = []` only.
   - `tests/structures/__init__.py`, which must exist before any builder test file.
   - The ERRATA §0.4 entries (DO-26 as rewritten in revision 2) and the register counts.
   - The hygiene scan.
   - Verify `[plot]` is in `.venv` (installed in P3).
1. **Wave 1 (parallel, after G0).**
   - **B1** → G1: definitions (incl. result types, `structure_instant`, `sleeve_value`), then bridge, fixtures and
     JSON, then `_p4_structures.py`.
     - Bridge tests use a minimal test-local pricer object satisfying the protocol until G2.
     - The bridge tests that need real pricers (F5 values, blotter IV and S7 codes, dollar Greeks) and the fixture
       pricer builders run after G2. B1 closes them in wave 2 as **G1b**.
   - **B2** → G2a (marks) early, then G2 (pricers, `deep_leg_check` with the S5 references, `implied_smile`,
     `variance_matched_sigma`).
   - **B6**: F1 and F2 plot data (engines only; `params=None` resolved lazily, so there is no fixtures import before
     G1), plus `format_*` stubs against the contract types.
   - **B3, B4, B5**: tests first, against `_p4_oracle` and the contract signatures.
2. **Wave 2 (after G1 + G2).**
   - **B1** → G1b: the post-G2 bridge and fixtures tests; `_p4_structures.py` is runnable.
   - **B3** → G3: `solve_plug` (needs G1b for the Book path).
   - **B4** → G4: `mark_structure`, `payoff_profile`, `mark_curve`. Item 6 waits for G3.
   - **B5**: `scenarios` (needs G1b + G2 only).
3. **Wave 3 (after G3).** **B5** → G5: sensitivity (`cap_curve`, `leg_bump_jacobian`, `compare_engines`,
   `method_check`). **B3** adds the skipped Ticket-B harness.
4. **Wave 4 (after G3–G5).** **B6** → G6: F3 (G3), F4 and F5 (G4), F6 and F7 (G5), the T1–T3 printouts and the
   notebook. It renders figures only to `$DLAB_FIGURE_DIR` / `tmp_path` for its tests.
5. **Lead integration (G7).**
   - Exports, facade, the import test, the battery meta-test and the labels test.
   - Full suite on numpy 2.x and 1.26 with `-W error::RuntimeWarning`, then `trace_check`.
   - Docs and runbook; regenerated figures; version 0.5.0.
   - One local commit (Execution decision; no push).

### 13.3 Commands
- **Project venv** (numpy 2.x, `[test]` + `[plot]`), from Git Bash:
  `cd <repo> && .venv/Scripts/python -m pytest -q <paths>`.
- **numpy-1.26 floor**, from Git Bash:
  `cd <repo> && PYTHONPATH=src <scratch>/venv126/Scripts/python -m pytest -q -p no:cacheprovider <paths>`.
  - The same command in Windows form: `PYTHONPATH=src <scratch>\venv126\Scripts\python -m pytest -q -p no:cacheprovider <paths>`.
  - matplotlib and pandas are absent there, so the figure and notebook tests skip and the plot-data tests run.
- **Before finishing:** run both with `-W error::RuntimeWarning`, then `.venv/Scripts/python tools/trace_check.py` (it
  also runs in the suite).
- **Notebook:** `.venv/Scripts/python notebooks/defined_outcome.py`, with `DLAB_FIGURE_DIR` set to a scratch folder
  while iterating.

### 13.4 Working rules for every builder (as Phase 3 §12.4, plus Phase 4 items)
- **Tests first.** Write a failing test before every behaviour, then implement.
  - Module docstrings carry purpose, equations, units, a `Sources:` line (SPEC §, catalog DO.Cxx, ERRATA ids including
    DO-25/DO-26 from §0.4) and limitations.
  - Tag [X]/[H]/[M] (§0.5). Mark replication tests `replication` and say exact or approximate.
- **File ownership** (§13.1).
  - New tests go in new files you own.
  - Small targeted `Edit`s to shared legacy test files only to update an assertion this contract changes. None is
    expected; list every such edit.
  - Never edit `specs/*`, `CHANGELOG.md`, `IMPLEMENTATION_PLAN.md`, `docs/TRACEABILITY.md`, `docs/conventions.md`,
    `README.md`, `specs/ERRATA.md`, `src/dlab/__init__.py` or another builder's files.
- **Concurrent edits.** Run your own tests and the legacy tests of modules you touch. Run the full suite at the end and
  REPORT, without fixing, failures in files you do not own.
- **Frozen signatures.** Public signatures here are frozen. If one cannot be implemented as written, stop and report to
  the lead with evidence. Never reorder existing arguments.
- **Golden values** come only from `_p4_oracle`, `_p3_oracle`, the repo Lewis oracle, in-test scipy or integer-day
  arithmetic. Never from `dlab.structures`, and never from the engine an adapter wraps when testing that adapter's
  numbers.
  - A test that compares a wrapper with what it wraps, such as Book path vs direct engine, the grid vs a direct
    `revalue_grid`, a per-strike loop vs single calls, or a collected-and-skipped marker, is a **wiring test**. Name it
    `test_wiring_*` or say so in its docstring, and pair it with an oracle value check elsewhere.
  - Synthetic-recovery tests (T4) may build inputs from the pricer under test. The planted value is the golden.
- **Typed errors.** Assert exception classes and attributes (`.case`, `.kind`, `.max_increase`, `.at_K`). Never match
  message text across builders. A builder may match its own messages.
  - Use `dlab.tests._helpers.assert_close` with atol/rtol. Never use exact float equality: "deterministic" checks use
    rtol 1e-15.
  - Cap anchors: |Δcap| ≤ 1e-8 vs the oracle plus the 4-dp string (S15).
- **Engine pitfalls (enforced in review).**
  - FDM one strike per call. CRR, not LR, for the T1 lattice row.
  - Heston by keywords, never u_max/n_nodes.
  - Merton lam/mu_j/delta always explicit.
  - `implied_vol` results unpacked and reshaped (not R1).
  - Deep-leg IV None.
  - Dates and instants only via `structure_instant` / `trade_instant` / `expiry_instant`. Never `at_time` on an
    instant, and never `f"{x:%Y%m%d}"` on a string or datetime64.
  - A `t_elapsed`-only clock stamps `trade_instant + t`, never the trade instant (§2.3).
  - `Book.tau_at` returns `(tau, source)`, not a float.
  - `Book` needs `expiry=nan` when `expiry_at` is set (or the 1e-9 agreement).
  - `MarketSnapshot` has one flat rate, so the sleeve carries its own rate (S2).
  - Absolute vol shocks have no floor (the minimum leg vol is the 0.09 floor, so ±3 points is safe).
- **Dependencies.**
  - numpy + scipy only in `dlab/structures`. No pandas or matplotlib there.
  - No `np.trapezoid`, `np.trapz` or `np.math`. No `nansum` / `nanmean`.
  - Code runs on numpy 1.26 and 2.x: `.ravel()` on `np.unique` inverses, and no numpy-2-only APIs.
- **Validation and shapes.**
  - R1 for marks and pricers; arrays for book outputs (L9); Python floats for result scalars.
  - Invalid input raises ValueError naming the argument.
  - Solvers raise instead of returning unverifiable roots. Sweeps record per-point failures as NaN plus a diagnostic.
- **Housekeeping.** Do not commit, push or install packages. Write helper scripts with the Write tool into the
  scratchpad (bash heredocs have misbehaved here) and keep the repo clean.
- **Final report.**
  - Implemented dotted names, test node ids (`<path under src/dlab/tests>::<test>`) and ERRATA ids, for the lead's
    TR-P4-NN rows.
  - Limitations; measured timings vs the contract's numbers.
  - Any legacy-test edits, and suite failures in files you do not own.

---

## 14. Deferred (explicitly not Phase 4)
- **QuoteLadder** (PCHIP on call prices + dense convexity check; deep leg priced by parity), **LadderPricer**, and the
  `rational_bounds_report` integration for ladders (DO.C03, DO.C07, DO.C14) → plan Phase 6. Battery item 10's ladder
  variant ships skipped (S11).
- **`CalibratedSurfaceAdapter`** beyond its stub, and Heston/Merton/SABR calibration to marks → P7. The T1 model rows use
  uncalibrated, variance-matched parameters and are reported, not asserted beyond their own anchors.
- **F8 American engines panel** (DO-10 UNVERIFIABLE until right, lattice, strike grid and FDM grid are specified).
- **Data-gated work** (plan §4: each one has a skipped test and a runbook section):
  - the real Ticket-B reconciliation (§11 harness + runbook);
  - custodian or accountant mark comparison for `mark_structure` (§7 skipped test + the runbook's custodian section);
  - Algorithm E (BL density, MFIV, fear ratio) on the fund's own chain (DO.C19 → P5 per the TRACEABILITY spec-phase map).
- **`structures/io.py` ticket ingestion** (DO.C17): blocked on SPEC §7 item 6. A future adapter goes in
  `dlab/data/io.py` behind `[data]`.
- **Discrete dividends for the FLEX legs** (`DividendSchedule` exists, not wired; continuous q per plan §7). A
  `DiscountCurve` sleeve rate or a curve in snapshots is also deferred.
- **Vol dynamics:**
  - sticky-delta or smile-consistent Greeks;
  - Heston four-way vega;
  - vol shocks to model-parameter vols (Merton σ, Heston sqrt(v0));
  - relative vol shocks;
  - per-date recalibration (P7).
- **Fund mechanics:**
  - outcome-period reset machinery beyond a new `solve_plug` on the next period's terms (S10);
  - multi-period roll calendars;
  - management fees beyond D7's sleeve expense drag;
  - shares-outstanding NAV;
  - multi-fund rollups beyond what `exposure.aggregate` already provides.
- **Monte Carlo** cross-checks in the structures path (S12).
- **SQL/Flask** persistence and report export.

---

## 15. Open questions for the owner (lead defaults apply until answered)
1. **Budget basis when L ≠ reference** (SPEC §7 item 2). Default: budget = m·reference (S1). Alternative: m·L. On
   Ticket-B terms the choice moves the mock cap by up to about 3.2 points (§0.4 DO-24 clarification).
2. **Bracket relative to L.** Default: (1.01, 3.0)·L with expansion to 10·L. Alternative: ·reference.
3. **D7 default sleeve rate.** Default: the pricing rate `r` of each call, constant over [0, t] (S2). Alternative: the
   roll-date rate, frozen into the structure at solve time.
4. **D7 expense drag form.** Default: a continuous `expense_rate` e on the sleeve, (1−m)·ref·e^{(r_s−e)t}.
   Alternative: a fund-level accrual e·NAV·t.
5. **Deep-leg guard (DO-26).** Defaults (S5):
   - (a) `bs_iv` engines are checked against the BS closed form at the leg's σ, not forward intrinsic. Genuine deep-put
     value is never refused: slope-1 skew 1.48e-6, σ 1.0 2.29e-5.
   - (b) FDM tolerance is 1e-5·S, which keeps the T1 FDM row at 16.2198%. Revision 3 (R2-F1): the error is spatial
     (carry, σ, T and n_space; ERRATA DO-26 restated), validated at the mock carry for 301×200 with σ ≤ 0.5 and
     T ≤ 367/365 and on the auto grid for σ√T ≤ 0.5 (0.25 ≤ T ≤ 5). Correct-method 301×200 rows are refused for
     long-dated or high-carry terms (T 2 σ .10 +1.015 tol; T 5 σ .16 +2.69; r − q .08 at T 1 +1.41): users raise
     n_space or flag. σ .6 at T 1 on 301×200 is refused, which is pinned as a negative control.
   - (c) Merton and Heston are checked against forward intrinsic at 1e-6, as a negligibility assumption. A positive
     residual (for example Heston ξ 1, ρ −.9, T 1: 1.47e-5, the true model value) refuses by default, and the owner
     must pass `on_deep_leg="flag"`.
   - (d) Revision 3 (R4-01): `mark_curve` and `structure_scenario_grid` have no `on_deep_leg` (frozen signatures).
     They refuse the engine-error kinds "vs_reference" and "arbitrage" before any pricing and record
     "negligibility" (`deep_leg_ok` False, as "flag" would). Alternative: a keyword-only `on_deep_leg="raise"`
     appended to both signatures.
   - Alternatives:
     - for (b), price the FDM deep leg by forward intrinsic (16.2222%; still within 5 bp), or scale the PDE
       tolerance with the grid (the leading-order eps formula now gives the scaling law revision 2 lacked);
     - for (c), accept any positive residual up to the convexity bound (K_d/K_b)·P(K_b) and refuse only the arbitrage
       side.
6. **Battery item 10.** Default: "marks safety" now; QuoteLadder safety in P6 with a skipped placeholder (S11).
   Alternative: bring QuoteLadder forward into P4.
7. **Forward anchoring in rate sweeps.** Default: an explicit `reanchor_forward` with no default (S9). Alternative: a
   frozen default with a label. At r = 2% the two give 11.0913% vs 11.2732%.
8. **Ticket-B reconciliation tolerance** (when data arrives). Proposal: |ΔK| ≤ 0.05%·L ≈ 0.37 (≈ 5 bp of cap),
   reported against both cap bases, on the observed-strike terms (`ticket_b_terms(observed_strikes=True)`).
9. **FLEX settlement and valuation instant.** Default: 20:00Z (16:00 New York in EDT) for both valuation and expiry
   dates (S4). Is settlement AM- or PM-settled? The answer changes τ by hours.
10. **`mark_structure` Greeks default.** Default: `greeks=False` (AGENTS opt-in rule). The spec says `greeks=True`.
11. **Structures as books; resets** (closes Phase 3 Q11 for structures). Default: four Option rows sharing
    `structure_id`; a reset is a new `solve_plug`; no new Instrument type (S10).
12. **`io.py`** (SPEC §7 item 6). Default: not built.
13. **DO-25** (T3 reading) and **DO-26** (deep-leg tolerance): accept the ERRATA entries as written?
14. **Merton σ_diff for T1.** Default: the unrounded `variance_matched_sigma` (cap 15.756510%). The plan card's
    σ_d = 0.1055936 (15.756512%) is asserted as the DO-02 identity. Both round to 15.7565%.
15. **Ticket-B strike-setting level.** L = 739.17 is inferred, not observed (DO-11); please confirm what the desk uses
    (prior close or inception NAV).
16. **`BufferCapTerms.strike_convention`.** Default: dropped; ratio vs dollar terms are two classes (S16).
17. **Dividend modelling for the FLEX legs** (SPEC §7 Unresolved #3; it drives the carry-driven deep leg). Default:
    continuous q, with `DividendSchedule` not wired (§14). Alternative: wire discrete dividends into the leg pricers
    (a P5+ item).
18. **Multi-fund rollup scope** (SPEC §7 Unresolved #7). Default: `dlab.exposure.aggregate` on the structure Books
    only; there are no structures-specific rollup hooks. Alternative: a fund-level rollup API in `structures`.
    - SPEC §7 #8 (Bjerksund-Stensland 2002 primary-source check) is inherited and non-blocking, because the legs are
      European. It is carried forward in the CHANGELOG table.
19. **`cap_curve` scope.** Default: BS marks only, taking marks plus explicit spot/r/q/T. Alternative: SPEC §5.2's
    `pricer_factory` for model-engine sweeps.
20. **D6 via terms.** Default: D6's "solve_plug takes both reference and strike_setting_level" is realized as
    `BufferCapTerms` fields, not `solve_plug` arguments. Please confirm this reading.
21. **Typed exceptions.** Default: `PlugExistenceError`, `DeepLegError`, `MarksArbitrageError` and `ClockError`
    subclass ValueError (the AGENTS rule "invalid input raises ValueError" still holds).

---

## Appendix A. Golden index (provenance labels)
Labels:
- **R-exact**: closed-form or deterministic-engine replication of a spec number.
- **Approx**: grid-dependent, or uses inferred parameters.
- **Corrected**: the spec number is wrong.
- **Derived**: independently computed, not a spec anchor, deterministic at the stated parameters.

All are re-measured on the Phase 3 tree, and dlab agrees with the independent oracle to ≤ 1.1e-14 in cap.

| id | content | label | where pinned |
|---|---|---|---|
| G1 | T1 BS flat: 866.267118 / 0.1621818641; c* 16.368483; fixed 753.474765 | R-exact | §6 |
| G2 | T1 BS skew: 862.2231188 / 0.156756444784; c* 14.78406176; fixed 751.89034376; P_a 36.88783434; P_b 14.48647285 | R-exact | §6 |
| G3 | CRR-801: 866.196911 / 0.162087674 (−0.94 bp); LR-801: 866.267129 / 0.16218188 | R-exact (method, DO-02) | §6, §8 |
| G4 | FDM 301×200 per strike: 866.279184 / 0.162198052 (+0.16 bp); 401×200 0.16220146; auto 0.16221316; deep by forward intrinsic 0.16222155 | Approx | §6, §8, DO-26 |
| G5 | Merton σ_d 0.10559356041: 862.825872 / 0.157565097; σ_d 0.1055936 → 0.15756512 | R-exact | §6 |
| G6 | Heston adaptive: 848.306606 / 0.138086086 (= Lewis); legacy GL-160 921.407138 / 23.615758% (never pinned) | Corrected (DO-01) | §6, §5 |
| G7 | deep-leg residuals by engine (§0.4 DO-26 table); forward intrinsic 729.4889822720; FDM σ .6 301×200 −1.338641e-2 (oracle `fdm` = dlab) | Derived | §5 |
| G8 | T2: 15.675644 / deep +0 / 14.015418 / 17.025119 / 17.143854; parallel 16.626082 | R-exact | §8 |
| G9 | marks: 0.567913 / 0.171929 / 0.162658 / 0.149840 | R-exact (MC8) | §4 |
| G10 | inception deltas: skew +0.988269 / −0.390106 / +0.188702 / −0.240562 = 0.546303; flat Σ 0.525369 | Derived (DO-05) | §7 |
| G11 | inception package Greeks and Ticket-A dollar Greeks (§6) | Derived | §6, §7 |
| G12 | DO-13/16 grids (§8) | R-exact | §8 |
| G13 | DO-04 / D7 plateaus (static and accrued; Ticket A and Ticket B) | Derived (D7) / R-exact (DO-04) | §7 |
| G14 | monotonicity max increases by slope; dC/dK at plug −0.214369 | Derived | §6 |
| G15 | existence thresholds and examples | Derived | §6 |
| G16 | F1: BS 4.9125167407; LR(201)−BS −7.406702e-6; CRR(201)−BS +4.043070e-3; slopes −0.987 / −1.976 | R-exact (DO-08) | §5 |
| G17 | F2: 7.143268427414 / 9.155656795338 / 6.799271139612 | R-exact (DO-09 params) | §5 |
| G18 | F3 points: 700.989125 / 737.113240 / 751.839993 | R-exact | §12 |
| G19 | Ticket-B ratios and caps; τ_B 367/365, τ_A 364/365 | Exact arithmetic on observed data | §2 |
| G20 | Ticket-B D6 mock (4 spot × budget combinations) | Derived | §6, §0.4 |
| G21 | Ticket A at 364/365: skew cap 15.623342% | Informational | §6 |
| G22 | F5 mark: package 741.508065, Δ 0.584192, leg σ and prices | Approx (inferred inputs) | §3, §7 |
| G23 | F5 sleeve, NAV, USD fields and outcome | Derived (D7) | §7 |
| G24 | T3 grid | Derived (DO-25) | §9 |
| G25 | DO-07 residuals at T 1e-9 | Derived | §7 |
| G26 | BS deep-leg engine IV code `at_lower_bound` (both tickets; blotter `iv_code` "deep_leg_suppressed"); ATM put IV 0.1626576 | Derived | §3, §5 |
| G27 | budget residual bound 2.1e-7 at xtol 1e-6 | Derived (DO-12) | §6 |
| G28 | runtimes (FDM ≈ 4.4 ms/price; solves BS 2.5–7 ms … FDM 73–86 ms; grids CRR 519–925 ms, FDM 618–1108 ms) | Measured | §6, §9 |
| G29 | library anchors (Hull 4.759422; MFIV; BL; Heston Eq. 27) — existing tests | R-exact | §10 |
| G30 | genuine deep-put values: BS σ .9 1.4022e-6, σ 1.0 2.2928e-5; slope-1 skew 1.4794e-6; atm .25 9.2333e-7; Heston (κ 1, θ .04, ξ 1, ρ −.9, v0 .04) T 1 1.4712e-5, T 2 8.8806e-4; Heston mock T 5 1.8007e-6 | Derived (DO-26) | §0.4, §5 |
| G31 | edge cases: F5 asymptotes 828.315910 (S = 3·K_c) / 261.824816 (S = 0.3·K_b); r = 0 caps 5.780160% (q 0) / 7.142121% (q .0118); r = q = .03 19.097989%; T = 7/365 case (c) (c* 7.031180 > 3.662123); T = 91/365 cap 2.700586% | Derived | §6, §7 |
| G32 | T4 recovery: BS skew m* 0.9874110424 → 857.187000; D6 m* 0.9934165221 → 850.045500 | Derived (T4) | §6 |
| G33 | point-in-time clock: F5 grid base 15,275,066.13 (valuation or t_elapsed) vs 15,183,278.87 if stamped at trade | Derived | §2.3, §9 |
| G34 | Ticket-B observed-strike plugs: 845.887897 (spot 734.53), 836.462118 (739.17) vs ratio·L 845.898031 / 836.470693 | Derived | §11 |
| G35 | oracle self-test point S = K = 100: CRR-801 +1.828e-3, LR-801 −4.640e-7, FDM −8.645e-4 | Measured | §1.2 |

---

## Appendix B. Critique log (revision 2)
Two critics reviewed revision 1:
- **C** (completeness: spec, ERRATA, catalog and plan coverage);
- **F** (feasibility and architecture: read-only probes `p4_design/c1`–`c5`).

The architect re-ran the evidence:
- `c5_guard_vs_anchors.py`, `c3_grid_clock.py`, `c4_api_shapes.py`, `c2_tolerances.py`, `crit_fdm.py`,
  `crit_selftest.py`, `crit_chain.py` and `crit_recon.py`;
- the new `p4_design/r2_verify.py`, oracle-only, which covers the deep-put values, the F5 asymptotes, the r = 0 and
  small-T solves, T4 recovery and the as_of reconstruction;
- an oracle-vs-dlab FDM check at σ .6, which differs by 0.0.

All critic numbers reproduce. Dispositions: **A** applied; **A\*** applied with a modification (reason given); **R**
rejected (evidence given).

| # | critic · severity | issue | disposition | where |
|---|---|---|---|---|
| 1 | C+F · blocker | `1 < buffer_start` in solve_plug validation rejects every fixture | A. The chain is now `0 < deep_ratio < buffer_end < buffer_start < bracket[0] < bracket[1] ≤ 10`, with regression tests | §6 step 1; §2, §6 acceptance |
| 2 | F · blocker | Deep-leg guard vs forward intrinsic refuses correct prices: slope-1 skew +1.479e-6; F7 slope endpoint; Heston ξ 1, ρ −.9, T 1 +1.47e-5; PerLegMarks σ ≥ 0.9 | A\*. `bs_iv` engines are checked against the BS closed form at σ_leg (exact; BSMarksPricer 0 by construction; T1 residuals unchanged). Merton and Heston keep forward intrinsic, labelled a negligibility assumption, with typed kinds `arbitrage` / `negligibility`. Pinned tests: slope-1 and σ 1.0 pass; Heston ξ 1 refuses with an oracle-confirmed value. DO-26 rewritten (evidence and correction). `cap_curve` re-raises `DeepLegError`. Modification: a sign-aware failure kind was added, so the legacy −8.03 (arbitrage) is told apart from genuine value | S5; §0.4 DO-26; §5.2; §5, §6, §8 acceptance; §15 #5 |
| 3 | F · blocker | `t_elapsed`-only clock stamps the trade instant, so `revalue_grid` re-derives τ 367/365 (base −91,787.27 USD) | A. as_of = trade_instant + t (µs-rounded; yf error 0.0). `structure_book` checks τ = T after building the Book. Tests: grid(t_elapsed) = grid(valuation); base = mark options NAV | §2.3; §3.1; §3, §7, §9 acceptance |
| 4 | C · major | `_p4_oracle` self-test bounds have no test point and fail at mock S | A. Test point S = K = 100 (measured values); mock-ATM values kept as documentation only | §1.2; G35 |
| 5 | C · major (+F minor) | 1e-5·S PDE tolerance fails for σ√T > 0.5 (301×200) | A, option (a): validated domain in DO-26 and the FDMPricer docstring, plus a negative control (σ .6, T 1, 301×200 refuses; the auto grid passes). Option (b), a grid-scaled tolerance, is not adopted: no measured scaling law in dx supports it. It is listed as an owner alternative | S5; DO-26; §5.1; §5 acceptance; §15 #5 |
| 6 | C · major | SPEC §6 edge cases untested (r ≈ 0, small T, deep-through spot, before/after/at expiry) | A. `test_roll_edge_cases.py` (B3): r = 0 (q 0 / q .0118), r = q, T = 7/365 (case c), T = 91/365, NaN stub. `test_mark_edge_cases.py` (B4): F5 asymptotes (3.4e-13 / 6.3e-11), before/after expiry raises, mark-at-expiry = payoff_profile. Clock tests in B1 | §2, §6, §7 acceptance; G31 |
| 7 | C+F · major | Mixed-label objects carry a single `measure`; EngineTable has none; labels test omits EngineTable | A. §0.5 single-or-mixed rule and table; `measures` on PayoffProfile, MarkCurve, DeepLegCheck, EngineTable and the B6 mixed objects; labels test covers EngineTable and Clock (units only) | §0.5; §5.2; §7; §8; §12; §13.1 |
| 8 | F · major | `compare_engines` row identity collides (default names repeat) | A. `pricers: Mapping[str, PackagePricer]`; `EngineRow.name` = key, plus `pricer_name`; baseline is a key; a list raises; `mock_pricers()` sets name=key | §5.1; §8; §3.2 |
| 9 | F · major | `__init__` import lines at G0 would break every builder's imports | A. Docstring and `__all__ = []` at G0; imports at G7, pinned by `test_p4_imports` | §13.1; §13.2 |
| 10 | F · major | Cross-builder coupling through message text | A. Typed exceptions in `_schema` (PlugExistenceError `.case`, DeepLegError `.kind/.check`, MarksArbitrageError `.max_increase/.at_K`, plus ClockError). Tests read attributes | §1.1; §6; §8; §13.4 |
| 11 | F · major | `instrument_id` format fails for str/datetime64/instant; `at_time` mishandles instants; three builders would re-classify | A. B1's `structure_instant` (public pieces only); `trade_instant` / `expiry_instant` properties; id via `np.datetime_as_string`; tests incl. midnight-UTC and an offset | S4; §2.2; §2.3; §3.1; §2, §3 acceptance |
| 12 | F · major | Missing gates: blotter IV in B2 depends on B1; `_p4_structures` needs B2; viz imports fixtures at module import | A. G1b (B1's post-G2 tests); B2 tests IV codes on adapter prices directly; `_p4_structures` complete at G1 + G2; viz `params=None` resolved lazily, with a subprocess import test | §3, §5 acceptance; §3.3; §12; §13.2 |
| 13 | F · major (+C nit) | DOLLAR_KEYS missing from the §1.1 listing | A. Added with EMPTY's source | §1.1 |
| 14 | C · minor | Ticket A by dates: the skew forward is unstated (15.623342% vs 15.624013%) | A. `mock_skew(T=364/365)` pinned; the frozen-F value is documented only | S3; §6 |
| 15 | C · minor | `Book.tau_at` returns a tuple | A | §3 acceptance; §13.4 |
| 16 | C · minor | ERRATA and plan register counts | A. DO 11 → 13; total 135 → 137; 277 entries; plan header; plan §1.4 (already stale at 125 → 137) | §0.4; §13.1 |
| 17 | C · minor | DO-02 chain numbers lack a reference and K vector; +0.0829 does not reproduce | A. Restated as chain − BS at K = [K_d, S0, 0.9·S0, 866] (0.0 / −0.2547 / −0.0965 / +0.0815) and per-strike − BS; the auto grid is added | §0.4 |
| 18 | C · minor (+F minor) | Deep-leg IV code wording vs the ERRATA Phase-1 row; `iv=None` next to `iv_code='ok'` | A. BS pins `at_lower_bound`; `iv_engine_code` keeps the raw code; `iv_code` "deep_leg_suppressed"; Phase-1 clarification added | S7; §0.4; §2.5; §3 |
| 19 | C · minor | Harness uses inferred ratio·L strikes (plug error −0.0101) | A. `ticket_b_terms(observed_strikes=True)` | §3.2; §11; G34 |
| 20 | C · minor | SPEC §7 #3 / #7 / #8 lack owner questions; CHANGELOG mapping | A. §15 #17, #18 (with a #8 note); CHANGELOG table duty | §15; §13.1 |
| 21 | C · minor | Unlisted deviations | A. A 13-item deviation list (six new, plus S0 := ref and typed exceptions); owner questions #19 to #21 | §13.1; §15 |
| 22 | C · minor | Custodian comparison has no skipped test or runbook | A. Skipped test + collected check (B4); runbook section (lead) | §7; §11; §14 |
| 23 | C · minor | No T4 tier test | A. `test_known_plug_recovery_every_pricer` (oracle-checked construction); battery meta-test lists tiers | §6; §10; G32 |
| 24 | C · minor | `deep_leg_ok` field missing | A. Field on RollResult and MarkResult, plus `diagnostics["deep_leg"]`; a flagged cap is reported, never pinned | §2.5; S5; §6 |
| 25 | C · minor | package_greeks extras; Heston vega units; no non-BS Greeks test | A | §2.5; §3.1; §3, §6 acceptance |
| 26 | C · minor | Item 7 tolerance 1e-6·S0 is too loose | A. 1e-6 absolute (SPEC's own; 28× margin) | §7; §10 |
| 27 | C · minor | Marks-spy count is ambiguous | A. Recording spy with phase markers; three assertions | §5 acceptance |
| 28 | C · minor | NaN inside the solve | A. g raises on non-finite C(K); NaN-safe post-checks; stub test with NaN only near the root | §6 |
| 29 | C · minor | `cap_curve` FlatVol + rate; `t1_pricers` gating; notebook pricer source | A. "n/a (flat)"; public lazy `fixtures.mock_pricers/f5_pricer/ticket_b_d6_pricer` used by tests and the notebook | §3.2; §3.3; §8; §12 |
| 30 | C · minor | Text nits (seven) | A, all seven: DOLLAR_KEYS listed; §6 → §8; straddle slopes replaced; `pnl[3, 1]`; F1/F2 tags (new S13 tag `SPEC`); mark_curve timing reported (< 1 s, `performance`); catalog scope | §0.1; §1.1; §3.2; §4; §7; §9; S13 |
| 31 | F · minor | S6 grid not rerun after expansion | A. Reruns on the final range; both ranges recorded; PerLegMarks expansion test | S6; §6 |
| 32 | F · minor | Tautological tests | A for (1), (2), (3) and (5): wiring-test label and rule; `term()` vs integer days. **R for (4)**: item 1 is the plan's named budget-identity invariant (T0). Its extra content is the Book-path package value from `price_structure`, a different path from solve_plug's adapter post-check. The independent golden is supplied by T4 recovery (#23) | §13.4; §2, §3, §5, §9, §11 acceptance |
| 33 | F · minor | LR(201) − BS sign | A. Signed values −7.406702e-6 / +4.043070e-3 (oracle) | §5; §12; G16 |
| 34 | F · minor | Frozen dataclasses with arrays break `==` and `hash` | A. `eq=False` rule | §0.5 |
| 35 | F · minor | `tests/structures/__init__.py` ordering vs existing `exposure/test_pricing.py` | A | §13.1; §13.2 |
| 36 | F · minor | Timings differ; the 50 ms wall-clock assert is flaky | A. Ranges from both readers; evaluation count includes the S6 grid; no tight wall-clock asserts | §6; §7; §9; G28 |
| 37 | F · minor | Naming and mapping gaps | A for `tau_at` → `remaining_at`, S0 := ref, dC/dK via central FD, and figures owned by the lead only. **R for renaming `mark` / `marks`**: plan §2.2 fixes the module layout (definitions, marks, pricing, roll, mark, sensitivity, scenarios), and the no-re-export rule (§13.1) prevents shadowing | §2.3; §0.1; §6; §12; §13.1 |
