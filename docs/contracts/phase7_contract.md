> Archived Phase 7 build contract (revision 3 plus the G0 ERRATA id map, 2026-11-26; archived 2026-11-30 at close-out). Cited by Phase 7 module docstrings as "contract §n" or "Phase 7 interface contract §n"; the body below is the text the builders worked from, and the section "Amendments after review (2026-11-30)" at the end records the contract statements that the review and fix round changed (including the build branch, `spec-integration/auto`); deviations are also recorded in CHANGELOG.md (v0.8.0), IMPLEMENTATION_PLAN.md §4 Phase 7 and docs/TRACEABILITY.md. `<repo>` is the repository root and `<scratch>` the build session's scratch directory.

# Phase 7 interface contract — Q calibration & rates (binding for every Phase 7 builder)

> **G0 ERRATA id map (published at G0, 2026-11-26; applied).** Re-derived from the `**XX-NN**` entry headings at
> line start of specs/ERRATA.md on the Phase 6 close-out commit 38b665b (298 numbered entries; no duplicates, no
> gaps): highest headings GV-30, RV-27, MS-32, DO-28, HP-29, VS-23, ME-28, BS-25, GP-27, MK-24, BA-25, so the next
> free ids are HP-30, MS-33, VS-24 (and GV-31, RV-28, DO-29, ME-29, BS-26, GP-28, MK-25, BA-26). The Phase 6
> close-out consumed no id after the drafting-time register, so the map is the identity: **HP-30 … HP-33 → HP-30 …
> HP-33, MS-33 … MS-38 → MS-33 … MS-38, VS-24 → VS-24**; the find/replace changed nothing. The entries are in
> specs/ERRATA.md "Phase 7 additions (2026-11-26)" (309 numbered entries in all); the map is also recorded in
> docs/runbooks/phase7_data_gated.md §5. Branch note: this phase runs on `spec-integration/auto` (the orchestration
> branch), which supersedes the `spec-integration/phase-7` name used below.

Repo: `<repo>` (package `dlab`). Branch `spec-integration/phase-7`, created by the lead
from `spec-integration/phase-6` **only after the Phase 6 close-out commit exists** (Phase 6 is being built while this
contract is written; nothing here relies on half-written Phase 6 files). Read AGENTS.md first; this file adds the
Phase 7 specifics.

- **Plan of record:** IMPLEMENTATION_PLAN.md §1.5 (vega semantics via `vega_kind`; one MFIV implementation in
  `measures.py`; curves in `core/curves.py`, consumed by `rates/box_spreads.py`), §2.2 (layout: `vol/surface.py`,
  `vol/sabr.py`; `calibration/least_squares.py`, `heston.py`, `merton.py`; `rates/box_spreads.py`; `models/heston.py`
  [X P7] `HestonParams`, paths with ∫v; `attribution/recalibration.py` [N P7]; Monte Carlo control variates), §2.3
  items 16–18, §2.4 (`OptionChainSnapshot`, `DiscountCurve`), §4 Phase 7, §5 (tiers, tolerances, point-in-time), §7
  (Heston calibration scope: per-slice default, joint optional; snapshot time in `OptionChainSnapshot.asof`).
- **Conventions:** docs/conventions.md (§1–§10 in force; Phase 6 adds §11 at its close-out; this phase adds §12, built
  from §0.5 below, and moves the §1 row "Box-spread / curve rates" from [P7] to in force).
- **Requirements:** SPEC_heston_pq_box_rates.md §3.7, §3.8, §5, §6 A3–A6 and A8, §7, §8 Phases 2–3, §9 Groups 1, 2
  and 4; SPEC_DERIVATIVES_LAB.md §2.4 (bug #15), §3.3 (Δ / Γ control variates), §3.7, §3.8, §3.9 (SABR), §4 item 7,
  §6.3, §6.7, §6.8, §6.9, §9; SPEC_variance_swaps.md §3.7, §4 Figure 5, §6.6; SPEC_GREEK_PNL_ATTRIBUTION.md §7.3 #8,
  §10.3 #6 (recalibration); SPEC_DEFINED_OUTCOME_STRUCTURES.md §2.4 ("calibrated-surface equivalence for European
  payoffs", RC-G4) and §5.2 (the calibrated-surface seam); SPEC_GREEKS §3.6
  (skew-implied β, via ERRATA GV-30). Catalog cards in scope: HP.C02 (gaps c and d: vectorization, CF caching),
  HP.C04, HP.C05 (carry-overs), HP.C06, HP.C07, HP.C08, HP.C09, HP.C12 (parameter wrappers), HP.C13 (consumed),
  HP.C14, HP.C16 (paths with ∫v and variance-reduced estimators); MS.C09, MS.C18 (converter alias), MS.C26, MS.C28;
  VS.C11, VS.C13 (pricing function only), VS.C16 (F5); DO.C03; GP.C20 (recalibration part). **Consumed / carried**
  (recorded in the TR-P7 rows with the gaps P7 closes): HP.C01 (the Heston CF pricer; its "takes no `HestonParams`
  input" gap is closed by `price_grid(params=)`, HE4), MS.C19 (Feller as a diagnostic only; closed for fits by
  `FellerWarning`, HE3 / FT6, and left open for pricing, deviation (19)), MS.C25 (the vectorized IV solver consumed by
  the surface and the harness; TR-P1-03, TR-BASE-07). Not in scope: HP.C03, HP.C15, HP.C17, HP.C18, MS.C20–MS.C23,
  MS.C27, VS.C14 (§14).
- **Corrections:** specs/ERRATA.md sections HP (HP-01 … HP-29), MS (MS-02, MS-03, MS-04, MS-05, MS-09, MS-10, MS-12,
  MS-17, MS-26, MS-27, MS-31), VS (VS-08, VS-09, VS-10, VS-12, VS-14, VS-19, VS-20, VS-23), DO (DO-01, DO-03, DO-06,
  DO-17, DO-20, DO-26, DO-28), GV (GV-02, GV-15, GV-30), GP (GP-11, GP-27), ME-15, the stale-claims tables and reader
  flags of those sections, and the §0.4 entries below. Read them before coding: the specs are requirements, not truth (D8:
  never edit `specs/SPEC_*` or `specs/COMPONENT_CATALOG.md`).

The public Phase 2–6 APIs listed in §0.6 are stable. Rely on nothing else.

**Revision 1 (2026-11-24).** Five readers produced it: (1) `vol.surface` and the generic calibration harness;
(2) Heston (parameters, vectorization and CF caching, four-way vega, Forde-Jacquier, calibration specifics,
recalibration, Eq. 27 wrappers, paths and MC estimators); (3) SABR and the Merton fit; (4) box-spread rates,
vol-swap convexity and the Monte Carlo control variates; (5) an inventory of the committed code (2cc035c), its pins,
pitfalls and performance. Every golden below was recomputed by the readers with independent numpy / scipy oracles
that never import `dlab` (scripts under `<scratch>/p7_design/{surface_calib,heston,sabr_merton,box_volswap_cv}/`
and `<scratch>/p7_inventory/`; Appendix B). `dlab` was imported read-only only to measure existing behaviour
(timings, `implied_vol`'s one-element collapse, Heston negative rounding prices, the adaptive-quadrature parameter
noise, the existing Heston extras). The architect re-ran a cross-section inline with numpy / scipy only (and the
repo's `tests/oracles/heston_lewis.py` loaded by file path): the total-variance interpolation golden; the raw-SVI
Durrleman minimum −0.0328636 at k = 0.8793 and its negative interval [0.6425, 1.2569]; σ∞ = 0.19323984797 by the
closed form and by minimizing Λ (p* = 0.48366296); K_vol at ξ = 0.1 / 0.4 / 0.8 / 1.2 (19.9409642001 / 19.1621899526 /
17.5076365946 / 15.8913407685 vol pts); the HP-10 two-sided box rates; the 91-day ACT/360 → continuous basis and the
+6.3801 bp deviation; the box curve pillars, the 120-day zero and the 91 → 182-day forward; SABR S1 σ_B and call price,
the MS-09 ATM vol and cubic roots; the MS-04 Merton series; the ξ = 0 Heston closed forms; the χ floor ratios at
N = 21 / 63 / 252; the twelve recalibration prices V(m_i, p_j); the Heston time-scaling identity (difference 0.0 at
c = 4); the SABR α-fixed deltas; the column-normalized condition numbers of the Merton IV Jacobian (Revision 1 printed
Set A joint 35.2, single slices 21.7 / 53.1 / 128.5; **Revision 2 corrects them to 38.04 / 23.28 / 71.10 / 328.93**,
Appendix C F2). All others match to the printed digits, with one finding the readers did not state: a **complex-step
derivative of σ_B taken through the log form of x(z) at K = F is wrong** (it loses the −ρz/2 term of z/x(z) at
|z| ≈ 1e-22: α-fixed Δ 0.5817065 instead of 0.5720710 at S1, K = F); SB3 makes the rule binding.

**Revision 2 (2026-11-25).** The critique round delivered no critique items. The architect instead used the 25
critic probe scripts left in `<scratch>/p7_design/critic/`: 24 were re-run, and `heston_fit_starts.py`'s saved
output was read. The architect added one independent script (`<scratch>/p7_rev2/merton_cond.py`) and inline checks,
and applied every defect they showed: HE-G10 put floors (F1), the Merton condition numbers (F2), the HE-G3 pass count
(F3), the HE-G2 ρ_r + ε tolerance (F4), the SF-G5 density formula (F5), the SB-G8 gamma golden (F6), the VC-G9
small-value tolerance (F12), and five minor fixes (F7–F11). Appendix C logs each with its evidence. The builder
partition, gates and owner questions are unchanged. The API gains one diagnostic key (`n_refinements` on `price_grid`,
F3).

**Revision 3 (2026-11-25).** Two critics (completeness; feasibility and architecture) delivered 1 blocker, 20 majors
(17 distinct: three of B's duplicate four of A's) and 30 minor entries, with probe scripts under `<scratch>/p7_design/critic/r3_*.py` and
`<scratch>/p7_design/critic2/`. The architect re-ran `sabr_merton/probe11_flat.py` (flat-smile Merton: λ̂ 0.0638 /
0.0307, active_mask all 0), `critic/r3_bl_sign2.py` (exact − BL −1.69e-8 / −1.97e-8 vol pts at ξ .05 / .1 in the κ 1,
v0 .09, T .25 cell) and `critic2/t_rc_resid.py` (Taylor residual relative error 2.72e-6 at K 100 against rtol 2e-6),
and re-read the committed facts each finding cites (`_schema.DEFAULT_BRACKET` (1.01, 3.0), Ticket-A deep strike
0.01 L, `BSMarksPricer` has no `strike_range`, `NegativeForwardWarning` only on `diff(log DF) > 0`, the
`VIZ_P5_EXPORTS` pin, scipy 1.18.1 `least_squares` `x_scale` default None, the GREEK_PNL §7.3 #8 and ERRATA VS-09 /
VS-19 texts). Every blocker and major is applied (three in modified form); the cheap minors are applied; one minor is
rejected with reasons. Appendix C (Revision 3) logs each disposition. API changes: `CalibrationResult` / `SliceFits`
gain a non-serialized `model` field and `from_record(rec, *, model=None)`; `identifiability` loses `scope`; `LOSSES` is
`("linear",)`; `sabr_model` needs `sigma_atm` in `"atm"` mode; `BoxQuote` carries `premium_settlement` and
`payoff_settlement` (τ between the two cash-flow instants), `BOX_SOURCES` gains `"option_chain"`, and `rates` gains
`box_quotes_from_records`; `box_curves` / `theo_deviation` take the time origin into account; `build_surface` accepts a
`DiscountCurve` as `discount`; `BrockhausLong` gains `model_dependent` and `tag`; the box and recalibration results gain
`to_record()`. The builder partition is unchanged; gate dependencies change in two places (wave 3 needs G8; the lead's
F5 viz pin edit moves wholly to G9) and the lead replaces the adapter stub test when B6 starts the adapter body.
Owner questions 32–35 are new.

**Notation.**
- `= EMPTY` means a read-only empty mapping (`dlab.core.snapshot.EMPTY`).
- τ, T: ACT/365F years. F: forward, DF: discount factor, k = ln(K/F) (forward log-moneyness), w = σ²τ (total
  implied variance). Vol pts = 100 × decimal vol and var pts = 1e4 × decimal variance (variance-swap contract units,
  only through `varswaps.conventions`). Basis points appear only in notebooks and docstring text.
- Heston: κ*, θ*, ξ, ρ, v0 (repo names `kappa`, `theta`, `xi`, `rho`, `v0`; starred = risk-neutral; ξ is the
  vol-of-vol, never `sigma`; ERRATA HP reader flags). Feller margin 2κθ − ξ². λ: the vol risk premium (Eq. 27; never
  fitted). Λ(p): the Forde-Jacquier limit cumulant function.
- SABR: α, β, ρ, ν; σ_B(K, F): the Hagan lognormal Black vol; z = (ν/α)(FK)^{(1−β)/2} ln(F/K); x(z) the Hagan map.
- Calibration: n quotes, p free parameters, r the weighted residual vector, J = ∂r/∂θ, cond_n the column-normalized
  condition number s_max/s_min of J·D⁻¹ with D = diag(‖J_j‖).
- X = (1/T)∫₀ᵀ v_t dt: annualized integrated variance (decimal); L(s) = E[exp(−s∫₀ᵀ v_t dt)] (CIR Laplace transform).
- Box: K1 < K2, D = K2 − K1 (per share), B the package price per share.
- `z_B(m, α)` = Bonferroni normal quantile Φ⁻¹(1 − α/(2m)) (`dlab.tests._helpers.bonferroni_z`).

---

## 0. Decisions in force

### 0.1 Owner decisions carried (implement exactly)
- **D1–D8** (IMPLEMENTATION_PLAN "Owner decisions"). In Phase 7:
  - **D2** numpy + scipy core. matplotlib only in `dlab/viz` and `notebooks/`, lazily (`require_extra`); pandas only in
    `dlab/data/io.py`; statsmodels / `arch` never (P7 has no `[stats]` oracle tests). `mpmath` is absent from both
    venvs (the SABR high-precision reference uses `decimal.Decimal`, 60 digits).
  - **D5** display theta per calendar day (÷365), only through `dlab.greeks.units`.
  - **D8** specs immutable; corrections go in ERRATA (§0.4).
- **R1 return shapes.** All-0-d input gives Python floats; any ndim ≥ 1 input gives arrays of the broadcast shape
  ((1,) stays (1,)). Applies to every kernel and closed form listed in §0.5 (R1 scope). Fits, builders, simulations and
  reports return result objects holding read-only arrays: they are **outside R1** (stated in each docstring);
  result-object scalars are Python floats.
- **R2** Dirac gamma is NaN plus a warning (Heston grid at T ≤ 1e-12 and S = K; SABR / Black-76 at T = 0, K = F).
- **R3** default seed `DEFAULT_SEED` (0); `seed=None` draws and records entropy; `seed=diagnostics["seed"]` replays; a
  Generator is recorded as `"generator"`. Applies to the LHS multistart, `model_chain`, Heston paths and MC
  estimators, the hedge control variates and every Monte Carlo test helper. Deterministic components (surface build,
  Jacobian diagnostics, box rates, convexity transforms) take no seed.
- **Execution decision (2026-11-23).** Phases run back to back. At close-out the lead makes one local commit on
  `spec-integration/phase-7` and never pushes. Builders never commit.

### 0.2 Carried lead defaults (Phases 2–6; unchanged)
- **D-inf**: ±inf in a numeric input raises ValueError naming the argument. Contract terms (parameter objects,
  bounds, configuration) also refuse NaN; vectorized kernels propagate NaN cell by cell. bools are refused where a
  number is required. **No new named exemption in P7** (`infra/test_p7_contract.py` uses this sentence).
- **D-measure**: every pricer sets `PricingResult.measure` and `model_id`; every new result type carries a validated
  label (§0.5). Single-or-mixed rule (Phases 4–6): one label → `measure`; mixed → `measures` (field → tuple of
  component labels) and no `measure`. P and Q fields are never summed.
- **Phase 3 L-rules that apply here:** L1 (ACT/365F τ, caller-supplied UTC instants), L4 (sticky-strike: the
  calibrated-surface adapter never sees spot), L10 (missing propagates; no `nansum` / `nanmean`; explicit finite
  masks with counts in diagnostics), L11 (never sum σ-derivatives across `vol_basis` / `vega_kind`).
- **Phase 4 rules carried:** S5 / DO-26 (deep-leg references), S9 (sticky-strike, forward frozen at construction,
  DO-17), S10 (structures as Books), S12 (no RNG in `dlab/structures`), typed exceptions that subclass `ValueError`,
  `eq=False` on result types.
- **Phase 5 rules carried:** V1 (`models/paths.py` imports nothing from `monte_carlo`, `merton`, `heston`, not even
  lazily), V2 (explicit drift μ on every path model; Q labels need r, q and μ = r − q to 1e-15 relative), V3
  (batch-invariant streams, recorded), V5 (one MFIV implementation), `vol.implied_vol` is **not** R1 (unpack and
  reshape), the published ERRATA id-map procedure, the import-graph test pattern, the per-package unit-literal
  hygiene pattern.
- **Phase 6 rules carried:** the VF4 warning-safety pattern (`np.errstate(all="ignore")` around objective and
  stencil evaluations, finite penalties instead of inf / NaN, `warnings.catch_warnings(record=True)` around every
  scipy optimizer call with the messages recorded in diagnostics; G10 runs `-W error::RuntimeWarning`); VF16 (no
  `_util/optim.py`); DL8 (wrappers re-apply R1 over `implied_vol`); QL5 (interpolated values of traded nodes are
  `"Q-model-free"`); the per-domain oracle **package** with sub-gates and the proposal flow; the R5-07 test-hygiene rule
  (`infra/test_p7_test_hygiene.py`); the G-gate vacuity skips of hygiene scans (deleted at G10); the **G0 stub
  pattern** for any new module that an on-disk import pin would see (§1.2).

### 0.3 Phase 7 lead defaults (reported to the owner, changeable; §15 lists the questions)

**SF-rules — implied-vol surface (`dlab.vol.surface`, B1)**
- **SF1 Layout.** `vol/surface.py` [N]: `build_surface`, `SurfaceSlice`, `VolSurface`, `ArbitrageFinding`,
  `ArbitrageReport`, `SurfaceArbitrageError`, `OTMPrice`, `SkewBeta`, the kernels `durrleman_g`, `lee_slope_ok`,
  `smile_dynamics_beta`, `skew_spot_vol_beta` and `snapshot_content_id` (CH9; the one definition, imported by
  `calibration`). Module-level imports: numpy, scipy, hashlib, `dlab._util`, `dlab.core`,
  `dlab.data.schemas`, `dlab.vol.implied`. `dlab.diagnostics`, `dlab.measures` and `dlab.greeks.bsm` only inside
  functions. Never `dlab.calibration`, `dlab.structures`, `dlab.attribution`, `dlab.exposure` (any level).
- **SF2 Normative build order** (the `mfiv_term_structure` precedent; ERRATA HP-09):
  1. An American snapshot raises ValueError naming `style` unless `allow_american=True`, which sets the surface flag
     `american_quotes_european_surface` (parity is only an inequality for American options).
  2. `snapshot.filter_quotes(**filters)` (defaults: the `filter_quotes` defaults); per-expiry rule counts go into the
     slice diagnostics.
  3. Forward and DF per expiry (SF3). A fit that is not `"ok"` gives the slice status `forward_unavailable` and NaN;
     the forward never falls back silently.
  4. OTM selection and IV inversion (SF4).
  5. Weights (SF5).
  6. Strike interpolant (SF6) and the arbitrage report (SF8).

  Expiries are grouped by exact τ equality (the schemas rule). A failing expiry gets a status in `SLICE_STATUS`
  (`"no_quotes"`, `"forward_unavailable"`, `"too_few_nodes"`) and NaN; the sweep never raises, except for invalid
  arguments (ValueError naming the argument) and `arbitrage="raise"` (SF8).
- **SF3 Forward and discount per expiry.** `forward="parity"` (default) uses `snapshot.parity_forward(mask=keep)` (OLS
  on centred strikes: the one parity code path shared with MFIV; status, `se_F`, `n_pairs`, `resid_sd` recorded).
  `parity_weighting="wls_spread"` [X] is a separate WLS on all filtered pairs with weights v_i = 1/(h_C² + h_P²)
  (h = half spread); with `discount="snapshot"` it is the known-DF variant F = Σ v_i [(C_i − P_i)/DF + K_i] / Σ v_i.
  `forward="snapshot"` uses `snapshot.forward()` (F if given, else S·e^{(r−q)τ}); a float is accepted only for a
  single-expiry snapshot (ValueError naming `forward` otherwise). `discount="snapshot"` (default) uses DF = e^{−r_e τ},
  r_e the snapshot r of that expiry's rows (rows of one expiry with different r raise ValueError naming `r`);
  `discount="parity"` uses the fit's DF (requires `forward="parity"`); `discount=<DiscountCurve>` (catalog HP.C06
  "curve" input; e.g. `BoxCurves.mid`, the traded-funding source of SPEC_variance_swaps §7) uses DF = curve.df(τ) and
  the known-DF parity variants. The ATM-window parity regression of HP §6 A3 is
  **not** adopted (ERRATA HP-31). Recorded per slice: F, DF, se_F, n_pairs, resid_sd, r_implied, `forward_source` ∈
  {"parity_ols", "parity_wls", "snapshot", "given"}, `discount_source` ∈ {"snapshot", "parity", "curve"} (a curve DF
  is labelled `discount_measure`, default "Q"; e.g. "Q-model-free" for `BoxCurves.mid` read between pillars).
- **SF4 OTM selection and forward-space inversion.** Per strike, the OTM leg: the put for K < F, the call for K ≥ F. A
  strike without its OTM quote is skipped and counted (`n_no_otm_quote`), never filled from the ITM leg through
  parity. Inversion: `implied_vol(mid, F*DF, K, tau, -log(DF)/tau, 0.0, right, return_info=True)` (the
  `measures._edge_iv` mapping: S′e^{−q′τ} = F·DF and K e^{−r′τ} = K·DF, exact Black-76 in spot form), always
  followed by `np.asarray(...).reshape(n)` (implied_vol is not R1). Codes in `NON_NODE_CODES` = ("below_lower_bound",
  "above_upper_bound", "near_upper_bound", "at_lower_bound", "no_convergence", "expired", "nan_input", "overflow")
  are not nodes and are counted by code. `"low_vega"` nodes stay on the surface with `use_in_fit=False` (excluded from
  calibration by default). IV half-spread per node = (ask − bid)/(2·vega_mid) (linearized; NaN when bid or ask is
  missing).
- **SF5 Weights.** `weights` ∈ `WEIGHT_KINDS` = ("vega", "unit", "spread"): `"vega"` (default) w_i = vega_i / Σ vega
  over the slice (market Black vega per 1.00 σ at the node IV and the slice (F, DF)); `"unit"` w_i = 1/n_slice;
  `"spread"` w_i ∝ 1/h_i² normalized (requires a finite positive half-spread on every node, else ValueError naming
  `weights`). The kind is recorded: it decides the default standard-error formula (CH5).
- **SF6 Strike interpolation and extrapolation.** A declared interpolant of w(k) per slice: `"pchip"` (default;
  `scipy.interpolate.PchipInterpolator` on (k_i, w_i)), `"cubic"` (`CubicSpline(bc_type="natural")`), `"linear"`
  (explicit negative control: butterfly-arbitrageable wherever w is locally concave, SF-G6). Node values are
  reproduced exactly (rtol 1e-15). `extrapolation=None` (default) raises ValueError naming `K` and the slice's
  [K_min, K_max] for any query outside the node range (the `PerLegMarks` / QuoteLadder QL4 rule); `"flat"` holds the
  edge IV (w = iv_edge²·τ) and labels those values `"Q-model:flat_wing"`. A slice with fewer than `min_nodes` (default
  3) nodes has status `"too_few_nodes"`: its node arrays are kept (a one-node slice keeps shape (1,)) and it has no
  interpolant. Every interpolant runs the SF8 checks.
- **SF7 Time interpolation.** Between the two bracketing `"ok"` slices, w is linear in τ at fixed k (the formula of
  `measures.interpolate_total_variance`; equality is a wiring test). F(τ) and DF(τ) are log-linear in τ between slice
  values (constant carry and rate on the segment). A query τ within 1e-12·max(1, τ_i) of a slice snaps to it. τ
  outside [τ_1, τ_N] raises ValueError naming `tau` unless `time_extrapolation="flat"`: constant IV of the first slice
  below τ_1 (w = w_1(k)·τ/τ_1) and of the last slice above τ_N, labelled `"Q-model:flat_wing"`, with F and DF
  extended at the end segment's carry and rate. A query k must lie inside both bracketing slices' k ranges, else the
  strike rule (SF6) applies.
- **SF8 Arbitrage report.** Per slice: (a) **node battery**: `dlab.diagnostics.check_chain` on the slice's filtered
  quotes (mids, bid / ask bands, `TolerancePolicy(mode="market")`, `measure="traded"`), each finding mapped to check
  `"node:<check_id>"`, called with **the slice's own forward and discount**: `discount` = the slice DF and `q` = q_τ =
  r_τ − ln(F/S)/τ with r_τ = −ln(DF)/τ (the FT4 mapping), never the snapshot r and q, so the parity and bound checks
  run on the same F and DF as the surface; (b) **Durrleman** g(k) = (1 − k w′/(2w))² − (w′²/4)(1/w + 1/4) + w″/2 on a check grid
  (`check_points` = 401 points uniform in k over [k_1, k_n], extended by 4·iv_edge·√τ beyond each edge under flat
  extrapolation), finding `"butterfly_durrleman"` where g < −1e-8; (c) **price convexity**: the undiscounted Black
  call c(K) = Black76(F, K, τ, σ(K)) on the same grid, non-uniform 3-point second difference < −1e-8/F → finding
  `"butterfly_price"` (catches the kinks g cannot see: linear-interpolant nodes and flat-wing edges). Across
  consecutive `"ok"` slices: (d) **calendar** w_{i+1}(k) − w_i(k) < −tol on the common k range (`check_points` grid),
  finding `"calendar"`, with tol(k) = max(1e-10, b_i(k) + b_{i+1}(k)), b = 2·iv·h_iv·τ the node w half-band
  interpolated linearly in k (tol = 1e-10 when spreads are absent). This is new: the Phase 5 battery's B4 maturity
  check is American-only, and under carry the monotone object is w at fixed k = ln(K/F), not the price at fixed K. (e)
  **Lee**: the asymptotic wing slope of any extrapolated wing must be ≤ 2 (`lee_slope_ok`; the flat wing has slope 0).
  `arbitrage="flag"` (default; the MFIV `parity_gate` precedent) records findings; `"raise"` raises
  `SurfaceArbitrageError(ValueError)` carrying `.report`. Findings carry check, slice index (or the pair), k, magnitude
  (positive violation size), tol, detail. Limitation: proportional carry only (discrete dividends out of scope).
- **SF9 Queries and labels.** `VolSurface.iv(K, tau, *, return_info=False)` and `total_variance(k, tau)` follow R1
  over the broadcast of their two inputs. ±inf raises ValueError naming the argument; NaN propagates; K ≤ 0 or
  τ ≤ 0 raises. `return_info=True` returns `(iv, info)` with per-cell `measure` ("traded" exactly at a node strike of
  a slice τ, "Q-model-free" interpolated, "Q-model:flat_wing" extrapolated), `extrapolated` (bool) and the slice
  indices used. The surface's `model_id` is `"vol_surface:<interpolation>"` (the QuoteLadder QL5 precedent).
- **SF10 Smile dynamics (GV-30; the P6 deferral).** `smile_dynamics_beta(skew, rule)` (R1 kernel): `"sticky_strike"`
  → 0, `"sticky_moneyness"` → −skew, `"sticky_local_vol"` → +skew ([H], short-τ rule of thumb). `skew_spot_vol_beta(
  surface, tau, *, rule, K=None)`: `rule` is required (no default; ValueError naming `rule`); skew = dσ/d ln K =
  w′(k)/(2στ) at K (default F(τ)) from the slice interpolant at an exact slice τ (ValueError naming `tau` otherwise).
  Units: decimal vol per unit log-return of spot (≈ P6 `shadow_greeks`' β per simple return for small moves; stated).
- **SF11 OTM price callable (the P5 deferral "smile interpolation of market quotes for the quadrature
  cross-check").** `VolSurface.otm_price(tau) -> OTMPrice`, a callable K → present-value Black-76 OTM price at σ(K)
  (put for K < F, call for K ≥ F) with attributes `F`, `DF`, `tau`, `measure` = `"Q-model:flat_wing"`, for
  `measures.log_contract_variance`. It requires `extrapolation="flat"` (the integral runs over (0, ∞); ValueError
  naming `extrapolation` otherwise) and an exact slice τ.

**CH-rules — calibration harness (`dlab.calibration.least_squares`, `dlab.calibration.synthetic`, B2)**
- **CH1 Layout.** `calibration/least_squares.py` [N]: `QuoteSet`, `ModelSpec`, `CalibrationProblem`, `calibrate`,
  `CalibrationResult`, `SliceFits`, `StartRecord`, `identifiability`, `IdentifiabilityReport`,
  `IdentifiabilityWarning(UserWarning)`, `latin_hypercube`, constants (`snapshot_content_id` is defined once, in
  `vol/surface.py`, and imported). `calibration/synthetic.py`
  [N]: `model_chain`. Model adapters live in `calibration/heston.py`, `merton.py` (B4) and `sabr.py` (B5). The
  harness is model-agnostic. Module-level imports: numpy, scipy, hashlib, `dlab._util`, `dlab.core`,
  `dlab.data.schemas`, `dlab.vol.implied`, `dlab.vol.surface`, `dlab.greeks.bsm`. Never `dlab.structures`,
  `dlab.attribution`, `dlab.exposure`, `dlab.viz`.
- **CH2 Residual spaces.** `space` ∈ `SPACES` = ("iv", "vega_scaled_price", "price"):
  - `"iv"` (default): r_i = √w_i (IV_model − IV_mkt), with the exact inversion of model prices by
    `implied_vol(..., return_info=True)` in forward space (SF4 mapping); models that return Black vols directly
    (`ModelSpec.iv_slice`, SABR) skip the inversion. A non-finite model IV becomes the finite residual
    +√w_i·`PENALTY_IV` (1.0 in vol units), counted per evaluation (`n_penalized_evals`); a penalty at the solution
    sets `penalized_at_solution` (ERRATA HP-33).
  - `"vega_scaled_price"` [X]: r_i = √w_i (P_model − P_mkt)/vega_i (P_mkt = Black-76 at the market IV), a first-order
    proxy that needs no model inversion.
  - `"price"`: r_i = √w_i (P_model − P_mkt), the efficient estimator under iid price noise with unit weights (MS-34,
    FT-G5). The bug-#15 negative control is the **single-expiry ITM quote design** fitted in this space, not the space
    itself.

  Market quotes with a NaN IV or a non-node code are dropped when the `QuoteSet` is built (counted by reason), never
  penalized.
- **CH3 Optimizer.** `scipy.optimize.least_squares(fun, x0, jac="2-point", bounds=(lb, ub), method="trf",
  x_scale="jac", loss="linear", f_scale=1.0, ftol=ftol, xtol=xtol, gtol=gtol, max_nfev=max_nfev, diff_step=None,
  verbose=0)`: **every keyword explicit** (the `x_scale` default is 1.0 on scipy 1.11.4 and None on 1.18.1, measured).
  `LOSSES = ("linear",)` in P7: a robust loss (`soft_l1`) needs `f_scale` in residual units (r_i ≈ √w_i·1e-3, so
  `f_scale=1.0` makes soft_l1 linear) and robust SEs; both are deferred together (§14). No
  `callback` (absent on 1.11.4). Evaluation inside `np.errstate(all="ignore")`; each optimizer call inside
  `warnings.catch_warnings(record=True)` with `simplefilter("always")`; messages recorded in
  `diagnostics["optimizer_warnings"]` (message → count), none re-raised. The harness counts model calls itself
  (`n_model_calls`, `n_residual_evals`): scipy's `nfev` excludes the finite-difference Jacobian calls and differs
  across versions (CH-G5); `nfev`, `njev` and `status` are recorded but never asserted in tests. Parameters are
  natural (no transforms); a start on a bound is moved inside by 1e-10·(ub − lb). Defaults ftol = xtol = gtol =
  1e-12, `max_nfev` = 200·(p + 1).
- **CH4 Multistart (R3).** Starts, in order: `warm_start` (CH10), the model's identifiability seed
  (`ModelSpec.seed`; **only when neither `warm_start` nor `x0` is given**), `x0` (if given), then `n_starts` (default 5)
  Latin-hypercube draws. So `x0=` or `warm_start=` with `n_starts=0` is exactly one start (the cheap non-slow and
  Monte Carlo study designs use it). The LHS is normative so the
  oracle reproduces it bit for bit: `rng, info = make_rng(seed)`; `perm_j = rng.permutation(n)` for j = 0..d−1 in
  free-parameter order; then `U = rng.random((n, d))`; u_ij = (perm_j[i] + U_ij)/n; x0_ij = lb_j + u_ij (ub_j − lb_j)
  (log-uniform, x0 = exp(ln lb + u (ln ub − ln lb)), for parameters listed in `ModelSpec.log_scale`, which need
  lb > 0). `qmc.LatinHypercube` is not used (its `rng=` keyword is missing on scipy 1.11.4). Every start is recorded
  (`StartRecord`); best = minimum finite cost; `diagnostics["multistart_dispersion"]` = per-parameter max − min over
  starts whose cost ≤ (1 + 1e-6)·best.
- **CH5 Standard errors (ERRATA MS-33).** A parameter at a bound (least_squares `active_mask` ≠ 0, or within
  1e-10·(ub − lb) of one) is first **snapped onto that bound** (trf iterates are strictly feasible, so "at" a bound
  means 1e-10-close). J is then recomputed at the solution by central differences of r (h_j =
  1e-5·max(|x_j|, 1e-3·(ub_j − lb_j)), one-sided against a bound, the actual step as denominator). Over the free
  parameters that are not at a bound, with the
  SVD J = U S Vᵀ (singular values < 1e-12·s_max → `"rank_deficient"`, SEs NaN):
  - classical: s² = SSR/(n − p) (n > p, else NaN), cov = s²·V S⁻² Vᵀ;
  - sandwich: HC0 = (JᵀJ)⁻¹ Jᵀ diag(r²) J (JᵀJ)⁻¹ with **r the weighted residual vector at the solution** (the same r
    whose Jacobian is J; with J = W^{1/2}A and r = W^{1/2}e this is the WLS sandwich Aᵀdiag(w²e²)A; using the
    unweighted `iv_error` instead is off by √w_i), reported as HC1 = HC0·n/(n − p). The oracle uses the same definition.

  `se="auto"` (default) selects HC1 when `quotes.weights_kind == "vega"` and the classical formula for `"unit"` /
  `"spread"` (inverse-variance proxies); both are always stored. A parameter at a bound gets SE NaN and is listed in
  `at_bound`; a zero Jacobian column (‖J_j‖ ≤ 1e-14·max‖J‖) gets SE NaN and is listed in `unidentified`. A zero column
  arises deterministically when a parameter that switches others on is **fixed** at its off value (Merton `fixed={"lam":
  0.0}` makes the μ_J and δ columns exactly zero); a *fitted* parameter near such a value is not at a bound in general
  (the flat-smile Merton fit stops inside a flat valley at λ̂ 0.03–0.06 with all-zero `active_mask` and small but
  non-zero μ_J, δ columns; `probe11_flat.py`) and shows up as weak identification (CH6) instead. SEs carry the label
  `"Q-model:<model_id>"`.
- **CH6 Identifiability.** Reported on every result: cond_n, singular values, the weakest right-singular direction
  as {name: coefficient}, the correlation matrix from the selected covariance, pairs with |corr| > `CORR_FLAG` (0.95),
  parameters with finite relative SE > 1. `IdentifiabilityWarning` (`"weakly_identified"`) is emitted once per result
  when cond_n > `COND_WARN` (1e2), any finite relative SE > 1, or `unidentified` is non-empty; `result.identified` is
  its negation (so a non-empty `unidentified` always gives `identified` False). cond_n and the SVD run over the
  identified columns (zero columns removed). Evidence: Heston
  single slices cond_n 4.6e2–2.0e3, joint 4.5–5.5 (CH-G4); Merton Set A joint 38.0, single slices 23.3 / 71.1 / 328.9
  at τ 0.25 / 0.5 / 1 (column-normalized IV Jacobian; Revision 2, FT-G7). `identifiability(problem, params, *, noise_sd=None,
  noise_space=None)` evaluates the same diagnostics at given parameters without fitting, over **all** quotes of the
  problem as one joint design (no `scope` argument: a single slice is `problem` built on `quotes.select([i])`); with `noise_sd` it also
  returns the sandwich SEs of the problem's estimator under iid noise of sd `noise_sd` in `noise_space` ∈ {"iv",
  "price"} (default: the problem's space, "iv" for `"vega_scaled_price"`): Cov = B Aᵀ W Σ W A B, B = (Aᵀ W A)⁻¹, A the
  **unweighted** Jacobian of the model quantity in the residual space (IV or price), W = diag(w), Σ = the noise
  variance mapped into that space (IV noise in price space × vega², price noise in IV space ÷ vega²). With unit weights
  and matching noise this is noise_sd²·(AᵀA)⁻¹ (MS-34 evidence, FT-G5, FT-G7).
- **CH7 Scope.** `calibrate(..., scope="per_slice")` is the harness default (plan §7): one fit per expiry, returned as
  `SliceFits`; `"joint"` fits all slices at once. Model wrappers choose their own defaults (FT1). In a per-slice
  sweep a slice with fewer usable quotes than free parameters gets status `"insufficient_quotes"` and NaN (sweep
  rule); a joint problem with n ≤ p raises ValueError naming `quotes`.
- **CH8 Failure policy.** Non-finite residuals never reach least_squares (CH2; it raises "Residuals are not finite
  in the initial point" otherwise). A start ending with success False is kept and recorded; `result.success` is the
  best start's; when no start produced a finite cost, params are NaN with status `"all_starts_failed"` and a warning
  in `warnings`. A model adapter that raises (a programming or input error) propagates, with the start index in the
  exception note. A model check that reports `quad_converged = False` at the solution adds the warning
  `"quadrature_not_converged_at_solution"` (HP-11, HP-17, HP-18).
- **CH9 Result.** `CalibrationResult` (§3.1) is frozen with read-only arrays; `to_record()` returns plain
  JSON-serializable Python data for application-layer persistence (`calib_params`; SQL is out of scope; every record
  carries `measure` / `measures`) and `CalibrationResult.from_record(rec, *, model=None)` round-trips every serialized
  field. **The result holds the `ModelSpec` it was fitted with** in the non-serialized field `model` (`repr=False`,
  excluded from `to_record`; `SliceFits` and each child result carry it too, SABR's per-slice σ_ATM closure included):
  `model_smile(K, tau)` reprices through `model.price_slice` + inversion (or `model.iv_slice`) at the fitted
  parameters and the slice F, DF, and raises ValueError naming `model` when `model` is None (a result rebuilt by
  `from_record` without `model=`). Where a model source's price is not invertible (e.g. a 1%-strike call equal to
  forward intrinsic to 1e-12), `model_smile` returns NaN, never a silent value; `model_smile(K, tau,
  return_info=True)` returns `(iv, info)` with the per-cell `implied_vol` code. `QuoteSet.snapshot_id` is the caller's string or
  `vol.surface.snapshot_content_id(snapshot)` = `"sha256:"` + the first 16 hex digits of SHA-256 over a **canonical**
  byte string: asof as `datetime64[us]` ISO text; underlying, `right` and `style` as UTF-8 (`right` per row,
  fixed-width); then the float64 bytes of S, multiplier and, per row, τ, K, bid, ask, mid, r, q, F (scalar r / q / F
  broadcast to rows; an absent `mid` or `F` hashed as NaN), after canonicalizing every NaN to the single bit pattern of
  `np.float64("nan")` and −0.0 to 0.0. `OptionChainSnapshot` has no id field, and the snapshot time lives in `asof`
  (plan §7). Two snapshots that differ in any field the surface or a fit reads (r, q, F, mid, style, multiplier
  included) get different ids; equal values get equal ids however their NaNs were produced.
- **CH10 Warm start and point-in-time.** `warm_start` accepts a `CalibrationResult` (joint), a `SliceFits` (per
  slice) or a fit object exposing `.result` (`HestonFit`, `MertonFit`, `SABRFit`; unwrapped), with the same `model_id`
  and `param_names` (ValueError naming `warm_start` otherwise; a bare `HestonParams` is not a warm start: pass
  `x0=params.as_kwargs()`); it requires `quotes.asof`; `prior.asof > quotes.asof` raises
  ValueError naming `warm_start` (look-ahead; conventions §7). It becomes start #0; its asof and `snapshot_id` are
  recorded.
- **CH11 Validation.** ValueError naming the argument for: lb ≥ ub, non-finite bounds or x0, x0 outside bounds,
  duplicate or unknown parameter names, `fixed` names not in `param_names`, unknown `space` / `scope` / `se` / `loss`
  (`"soft_l1"` included in P7), a `model_id` with whitespace. Fixed parameters never move.
- **CH12 Synthetic chains (plan §3: "later generators live with their modules").** `model_chain(pricer, *, S, r, q,
  taus, strikes, ...)` prices calls and puts with any K-vectorized pricer, leaves F unset (the parity fit must recover
  it), and records the seed per R3 in `snapshot.diagnostics` (the `bs_chain` precedent).

**HE-rules — Heston engine (`dlab.models.heston`, appended; B3)**
- **HE1 `heston.price` and `heston.price_mc` are frozen and bit-identical.** No new keyword: `exposure.pricing.
  _allowed_params` and `greeks.numerical._check_kwargs` read their signatures with `inspect.signature`, so a new
  keyword would silently become a PricerSpec / `model_kwargs` parameter. The Phase 1 pin
  `pricing/test_heston_quadrature.py::test_non_scalar_inputs_other_than_strike_raise` stays green. Every P7 Heston
  feature is a **new function appended to `models/heston.py`**; the existing private kernels are reused unchanged
  (B3 may add new private helpers). Phase 4 anchors that must not move: T1 Heston cap 13.8086% (plug 848.31, ERRATA
  DO-01), F2 Heston 6.7993.
- **HE2 `HestonParams`.** Frozen, hashable value type (`eq=True`): kappa, theta, xi, rho, v0, measure =
  `"Q-model:heston"`, lam = None, provenance = None. kappa, theta, v0 > 0; xi ≥ 0; −1 < rho < 1; every field finite;
  NaN, ±inf, bools and non-numbers raise ValueError naming the field. `measure` ∈ {"Q-model:heston", "P"}; `lam` is
  required (finite) iff measure is "P". Properties `feller_margin` (2κθ − ξ²), `feller_ok` (the inclusive rule of
  `heston._feller`: margin ≥ −1e-12·max(2κθ, ξ²)), `kappa_minus_rho_xi`. Methods `as_kwargs()` (the five keywords, for
  `heston.price`, `PricerSpec("heston", params=...)`, `HestonPricer`), `replace(**changes)`, `to_p(lam, *,
  provenance)` (Eq. 27 through `measures.heston_q_to_p`; ξ, ρ, v0 unchanged) and the classmethod `from_p(*, kappa,
  theta, lam, xi, rho, v0, provenance)` (through `measures.heston_p_to_q`). No warning at construction (calibration
  builds thousands of candidates). λ is never a fitted or Q-side field (HP §3.1, §7 C2).
- **HE3 Feller warning.** `FellerWarning(UserWarning)` (in `models/heston.py`, the `core.curves` warning precedent) is
  emitted exactly once per calibration result whose fitted parameters violate Feller (FT6; a per-slice `HestonFit`
  emits one warning listing every violating τ), never at construction or pricing (pricing silence departs from HP §9
  G1 / HP.C04 "Feller violation warns" and MASTER §5: deviation (19), owner question 16). `heston.price` diagnostics are unchanged; `simulate_paths` and `price_mc_vr` record the flags and add the
  `price_mc` "biased" diagnostic warning.
- **HE4 `price_grid` (vectorization with CF caching; plan §4 P7 bullet 2).** Broadcast over S, K, T, r, q, `right`
  (string or array of strings) and an optional `v0` override (array), R1. κ, θ, ξ, ρ stay scalar (they change the CF
  tables). Per unique T, **one node set covers every element of the group**: u_max from the most demanding element
  (the minimum v0, i.e. minimum V̄ and decay rate a; ERRATA HP-11, HP-17), panel width from max |k| over the group and
  max |d log φ/du| over the group's v0 (DO-01), head depth by HP-18. The CF tables C(u), D(u) of both integrands
  (z = u and z = u − i) are computed **once per (T, κ, θ, ξ, ρ, node set)**: log φ = C + D·v0 with C, D independent of
  v0 (and of S, K, r, q), so every S, K, r, q, v0 of the group, and the Greek bumps of S, r, q and v0, reuse them; only
  T and parameter bumps recompute. Each adaptive doubling is a new node set and so one more pass for the whole group
  (`diagnostics["n_refinements"]`); the count never scales with the number of elements. Per-element error estimate, NaN
  screening (the `heston.price` thresholds), the ξ = 0 branch and the T ≤ 1e-12 payoff are kept. No cross-call cache
  in P7.
- **HE5 Greeks on the grid (`greeks=True`).** As `heston.price`: delta analytic (e^{−qτ}P1; put −e^{−qτ}(1 − P1));
  gamma, theta (per calendar year), rho (q fixed), vega = ∂V/∂√v0 (`vega_kind="sqrt_v0"`) and the extras dv0, dtheta,
  dxi, drho, dkappa by central bumps on the base nodes (h = min(h_abs, 1% of the parameter), actual step as
  denominator, ξ floor 1e-6, theta step 1e-3·T; ERRATA MS-27). New in P7: `GreekVector.epsilon` = ∂V/∂q = −τ·S·Δ
  (analytic; exact identity ρ_r + ε = −τV) and the extras `rho_b` = −τV (GV-02), `d_sqrt_theta` = 2√θ·dtheta,
  `parallel_var` = dv0 + dtheta (v0 and θ shifted by the same variance: raises E^Q[∫v] by exactly dv·τ),
  `parallel_vol` = 2√v0·dv0 + 2√θ·dtheta (√v0 and √θ shifted by the same vol); each extra has a
  `diagnostics["sensitivity_units"]` text (HP-28).
- **HE6 Four-way vega report.** `vega_report` returns `HestonVegaReport` with the spec's four-way vega {∂V/∂v0,
  ∂V/∂θ*, ∂V/∂ρ, ∂V/∂ξ} plus ∂V/∂κ*, `vega_sqrt_v0`, `d_sqrt_theta`, `parallel_var`, `parallel_vol`, ε, ρ_r, ρ_b, a
  `units` mapping (text per field, carried **in the result**, HP-28) and a `vega_kinds` mapping. dv0 and dtheta are
  cross-checked against the analytic CF derivatives on the same nodes (∂ log φ/∂v0 = D, ∂ log φ/∂θ = C/θ;
  `diagnostics["dv0_analytic"]`, `["dtheta_analytic"]`). A `"P"`-labelled `params` raises ValueError naming `params`
  (as `price_grid`; the HE7 and VC functions follow the same rule). `include_bs_vega=True` [X] adds `model_iv` and
  `bs_vega_at_model_iv` (BS vega at the Heston-implied vol, kind "sigma"), a separately labelled field that never
  replaces `GreekVector.vega`. No new `VEGA_KINDS` entry (pinned). Display units only in `dlab.greeks.units` (P7 adds
  no display keys; owner question 15).
- **HE7 Forde-Jacquier long-maturity limit (ERRATA MS-02).** `long_maturity_atm_vol(params)` = σ∞ with σ∞² =
  8Λ*(0) = 4κθ/(a + √(a² + ξ²(1 − ρ²))), a = 2κ − ρξ (the cancellation-free form of 4κθ/(ξ²(1−ρ²))[√(a² + ξ²(1−ρ²))
  − a]). It requires κ − ρξ > 0, else NaN with code `"kappa_minus_rho_xi_nonpositive"`; it equals √θ only as ξ → 0.
  A `"P"`-labelled `params` raises ValueError naming `params` (the limit is a Q implied vol). This replaces the spec's "long-T price → BS(θ*)" (SPEC_DERIVATIVES_LAB §6.7).
- **HE8 Paths with ∫v (plan §2.2 heston.py "paths with ∫v"; P5 deferral).** `simulate_paths` is full-truncation
  Euler (the `price_mc` scheme; bugs #9 / #10 stay fixed) and returns ∫v dt = Σ v_k⁺ dt (left point, the scheme's own
  variance), ∫√v⁺ dW_v = Σ √(v_k⁺ dt)·Z_v,k, terminal S and v, and optionally full paths. V2: `mu` is required;
  `measure` defaults to `"P"`; a Q label needs r, q and |μ − (r − q)| ≤ 1e-15·max(1, |r − q|); a Q-labelled
  `HestonParams` under a P label needs an explicit `lam` (λ = 0 is allowed but must be explicit; κ_P = κ* − λ,
  θ_P = κ*θ*/(κ* − λ)). Streams (V3): `make_rng(seed)` then `spawn(2)`: child 0 draws Z_v, child 1 draws Z_⊥, Z_s =
  ρZ_v + √(1 − ρ²)Z_⊥; each batch draws `(b, n_steps)` row-major from each child, so results do not depend on the
  batch size. QE stays deferred.
- **HE9 Variance-reduced Heston estimators [X] (HP.C16; ERRATA HP-32).** `price_mc_vr(..., estimator=...)` with
  `MC_ESTIMATORS` = ("plain", "cv_terminal", "conditional", "conditional_cv"); default `"conditional_cv"`:
  - `"cv_terminal"`: control variate e^{−rT}S_T with known mean S·e^{−qT}, in-sample β (O(1/M) bias flagged).
  - `"conditional"` (Willard / Romano-Touzi mixing): ln S_T | v-path ~ N(ln S + (r − q)T − I_v/2 + ρ I_W,
    (1 − ρ²)I_v) with I_v = ∫v, I_W = ∫√v⁺ dW_v, so E[payoff | v] = BS(S_eff, K, T, r, σ_eff, q) with S_eff =
    S·exp(ρ I_W − ρ² I_v/2), σ_eff²·T = (1 − ρ²)·I_v (the BS call or put of the requested right, never a put by parity
    on the conditional call; HE-G10 floors are per right).
  - `"conditional_cv"`: the conditional estimator with a control variate on S_eff − S (an exact discrete martingale
    of the scheme: E[exp(ρ Σ a_k Z_k − ρ² Σ a_k²/2)] = 1 for predictable a_k), in-sample β flagged.

  Label `"Q-model:heston"`, model_id `"heston_mc:<estimator>"`. `step_bias=True` leaves the reported price unchanged (the
  plain n_steps run on children 0 and 1 of `make_rng(seed).spawn`) and adds a **Brownian-coupled** pair on the next two
  spawned children (2, 3): a fine run at 2·n_steps, and an n_steps run built from the summed fine normals Z_c,k =
  (Z_{2k} + Z_{2k+1})/√2 per stream (an independent 2n run drawn row-major shares no increments with the n run, so its
  difference is bias plus √2·SE of noise). It reports d = P_n − P_2n from the pair with its paired SE and
  `diagnostics["step_bias_coupling"] = "coupled"`.

**FT-rules — Heston and Merton fits (`dlab.calibration.heston`, `dlab.calibration.merton`, B4)**
- **FT1 Scope (ERRATA HP-30; owner question 1).** `fit_heston` defaults to `scope="joint"` (HP §6 A4 "default joint";
  a single-slice 5-parameter Heston fit is unidentified: corr(θ*, v0) = −1.000, relative SEs up to 441–904%). Its
  per-slice mode fits only (ξ, ρ, v0) with κ*, θ* frozen from `fixed=` or `from_joint=` (a joint `HestonFit` with the
  same asof), else ValueError naming `fixed`; `allow_unidentified=True` frees all five per slice and always warns.
  `fit_merton` defaults to `scope="joint"` (SPEC_DERIVATIVES_LAB §7 Confirmed "Merton: IV-space vega-weighted
  multi-expiry calibration"); SABR is per slice by construction. The harness default stays `"per_slice"` (plan §7).
  Plan §7's Heston row is amended at close-out (§12).
- **FT2 Bounds (owner question 3).** `HESTON_BOUNDS` (HP §6 A4): κ* [0.01, 20], θ* [1e-4, 1], ξ [0.01, 3], ρ [−0.999,
  0.999], v0 [1e-4, 1] (positive ρ is needed for FX / commodity / some single names; HP-18 regime).
  `HESTON_BOUNDS_EQUITY` (SPEC_DERIVATIVES_LAB §3.7): κ [0.1, 15], θ, v0 [1e-4, 1], ξ [0.01, 3], ρ [−0.999, 0.5], a
  named preset. `MERTON_BOUNDS` (§3.7, closed): σ [0.01, 2], λ [0, 5], μ_J [−1, 1], δ [0.01, 1]. λ **fixed** at 0
  makes μ_J and δ unidentified: zero Jacobian columns (SE NaN, `unidentified`, `identified` False), never a silent
  number. A **fit** to a jump-free (flat) smile does not reach λ̂ = 0: with δ ≥ 0.01 it stops inside a flat valley of
  small jump variance (λ̂ 0.06 / 0.03 from two starts, λ(μ² + δ²) ≈ 8e-6 / 6e-6, `active_mask` all 0;
  `probe11_flat.py`) and is reported weakly identified (CH6), not at a bound.
- **FT3 Starts.** Heston identifiability seed (HP §6 A4): v0 = ATM IV² of the shortest slice; θ* = ATM IV² of the
  longest slice (biased low by MS-02: σ∞² = 0.03734 vs θ* = 0.04 on the MS-02 set; a seed only); ρξ from the shortest
  slice's ATM skew, dIV/dk → ρξ/(4√v0) (HP-04, valid for τ ≤ 0.05); ξ from the wing curvature; κ* = 2.0; all clipped
  into the bounds (the rule is documented; the seed is one start, never asserted). Merton: the variance-matched start
  σ0² = σ_ATM² − λ0(μ0² + δ0²), (λ0, μ0, δ0) = (0.5, −0.05, 0.15), **computed locally in `calibration/merton.py`**
  (calibration is upstream of `structures` and imports it at no level; a wiring test compares it with
  `structures.pricing.variance_matched_sigma`); when σ_ATM² − λ0(μ0² + δ0²) < 1e-8 (the floor case, where
  `variance_matched_sigma` with its default eps raises), σ0 = max(0.5·σ_ATM, lb_σ) and the fallback is recorded. σ_ATM = the ATM IV (at k = 0, IV linear in k between the two nodes bracketing 0)
  of the median-τ slice (the lower middle one for an even count).
- **FT4 Per-slice carry (VS-23, ME-15).** Every adapter prices a slice with r_τ = −ln(DF)/τ and q_τ = r_τ −
  ln(F/S)/τ, so model and quotes share the slice forward.
- **FT5 Heston pricing inside fits.** One `heston.price_grid` call per slice per evaluation (calls and puts together
  through an array `right`), adaptive quadrature at `quad_tol=1e-12` (adapter keyword). Frozen node sets are not used
  (the adaptive pricer recovered planted parameters to 2.8e-13, FT-G1).
- **FT6 Feller.** `FellerWarning` exactly once per fit whose parameters violate Feller (warn, never constrain; HP §3.1,
  §7 C3); for a per-slice `HestonFit`, one warning per fit whose message lists every violating τ;
  `HestonFit.feller_ok` and `feller_margin` are always reported (per slice for per-slice fits).
- **FT7 Bug #15 (ERRATA MS-34).** The pathology is demonstrated through the **quote design** (single expiry, ITM-heavy
  vs multi-expiry OTM): deterministic sandwich-SE ordering in the non-slow test, the seeded RMS study as `slow`. The
  catalog skip `catalog/test_bug_catalog.py::test_bug_15_calibration_in_iv_space` is replaced (B4's one targeted edit).

**SB-rules — SABR (`dlab.vol.sabr`, `dlab.calibration.sabr`, B5)**
- **SB1 Layout.** `vol/sabr.py` [N]: `SABRParams`, `hagan_vol`, `hagan_atm_vol`, `alpha_from_atm`, `price`,
  `sabr_risks`, `SABRRisks`, `density_check`, `DensityCheck`, `SABRDensityWarning(UserWarning)`, `backbone_beta`,
  `BackboneFit`, `fit_smile` (a thin delegate importing `dlab.calibration.sabr` **inside the function**; `vol` never
  imports `calibration` at module level). `calibration/sabr.py` [N]: `sabr_model`, `fit_smile`, `SABRFit` (plan §2.2
  lists no `calibration/sabr.py`: deviation recorded).
- **SB2 Forward-based signature** (the `black76_price` precedent; recorded in the departure table below): deltas and
  gamma are with respect to F; rho at fixed F = −T·V; `epsilon` is None. Spot delta = e^{(r−q)T}·Δ_F (documented).
- **SB3 z/x(z) without cancellation (MS-09 clarification).** x(z) = log1p([(z² − 2ρz)/(s + 1) + z]/(1 − ρ)), s =
  √(1 − 2ρz + z²); for z < −1, x(z) = ln((1 + ρ)/(s − z + ρ)) (rationalized s + z − ρ = (1 − ρ²)/(s − z + ρ)); for
  |z| < `Z_SERIES` (1e-6) the series z/x = 1 − ρz/2 + (2 − 3ρ²)z²/12; K = F exactly (z = 0) gives 1. No RuntimeWarning
  (`np.errstate` around both branches of every `np.where`). Derivatives of σ_B: central differences (h_F = 1e-4·F,
  h_α = 1e-4·α, h_ρ = h_ν = 1e-4; ρ ± h kept inside (−1, 1), ν − h ≥ 0 one-sided; the actual step as denominator).
  A complex-step derivative is allowed only if the |z| < Z_SERIES branch is selected on |Re z| and evaluated by the
  series (the log form drops the −ρz/2 term at a complex step: Δ_α 0.5817065 instead of 0.5720710 at S1, K = F).
  Outside that branch numpy's complex `log1p` is not cancellation-free (real-part relative error 1.1e-13 at 1e-4,
  6.1e-9 at 1e-8, measured): a complex-step Δ through it at |z| ≈ 2.5e-4 put the S1 α-fixed gamma 9.6e-7 off
  (Appendix C F6). A real-valued second difference of the stable-form price is accurate (1.4e-8 relative at
  h_F = 1e-4·F).
- **SB4 Breakdown guard (MS-35).** When the correction factor 1 + [(1−β)²α²/(24(FK)^{1−β}) + ρβνα/(4(FK)^{(1−β)/2}) +
  (2 − 3ρ²)ν²/24]·T ≤ 0, or σ_B ≤ 0 or non-finite: NaN for that cell with code `"hagan_expansion_breakdown"`
  (counted); never a non-positive vol into Black-76, never a raise mid-vector. Prices are NaN; fits penalize (CH2).
- **SB5 α from σ_ATM (MS-09, MS-35).** Solve c3α³ + c2α² + c1α − σ_ATM·F^{1−β} = 0 with c3 = (1−β)²T/(24F^{2−2β}),
  c2 = ρβνT/(4F^{1−β}), c1 = 1 + (2 − 3ρ²)ν²T/24 (degree drop: quadratic at β = 1, linear at β = 1 and ρν = 0). The
  root is the smallest positive real root (|Im| ≤ 1e-10·|root|) **below α_crit**, the smallest positive stationary point
  of g(α) = c3α³ + c2α² + c1α (∞ if none); otherwise NaN with code `"sigma_atm_above_branch_max"` (info carries the
  maximum reachable σ_ATM = g(α_crit)/F^{1−β}) or `"no_positive_root"`. Per-cell `np.roots` is acceptable (documented
  cost); `return_info=True` returns the root set.
- **SB6 Delta conventions (plan §4 P7: α-fixed default).** `DELTA_CONVENTIONS` = ("alpha_fixed", "atm_fixed",
  "sticky_strike", "bartlett"): α-fixed Δ = ∂B/∂F + vega_B·∂σ_B/∂F (Hagan); σ_ATM-fixed adds vega_B·∂σ_B/∂α·
  (−(∂σ_ATM/∂F)/(∂σ_ATM/∂α)); sticky-strike is the Black delta at fixed σ_B (reference); `"bartlett"` [X, project
  extension: Bartlett (2006) was not reviewed in the research phase, and the Sources line says so] adds
  vega_B·∂σ_B/∂α·ρν/F^β. `GreekVector.delta` is the selected convention; the extras `delta_alpha_fixed`,
  `delta_atm_fixed`, `delta_sticky_strike`, `delta_bartlett` hold all four; gamma is the central difference
  (h_F = 1e-4·F) of the selected delta.
- **SB7 Vegas (owner question 11).** `GreekVector.vega` = the Black vega ∂V/∂σ_B at fixed σ_B (`vega_kind="sigma"`,
  per 1.00 of σ_B, sticky-strike). Extras: `vega_hagan` = (∂V/∂α)/(∂σ_ATM/∂α) (per 1.00 of σ_ATM), `vega_alpha` =
  ∂V/∂α (per 1.00 of α; units F^{1−β}), `vega_proportional` = vega_B·σ_B/σ_ATM (the paper's approximation, labelled as
  such; MS-36). `diagnostics["vol_basis"] = "model:sabr:sigma_b"` (an exposure book needs a callable PricerSpec with
  `params["sigma"]`, the P6 DL8 precedent).
- **SB8 rho_risk / nu_risk (MS-09: never "vanna" / "volga").** ∂V/∂ρ and ∂V/∂ν in the extras `rho_risk`, `nu_risk`
  with unit texts ("price per 1.00 of rho", "price per 1.00 of nu (annualized vol-of-vol, decimal)"), holding α fixed
  (default, the literal partials); `sabr_risks(..., hold="atm")` holds σ_ATM and re-solves α. `GreekVector.vanna` /
  `volga` keep their BS meanings and are None here.
- **SB9 Input policy.** F > 0 and K > 0 (ValueError; the message names shifted SABR as deferred, MS.C27); T ≥ 0;
  α > 0; 0 ≤ β ≤ 1; −1 < ρ < 1; ν ≥ 0; ±inf raises naming the argument; NaN → NaN cell by cell. `fit_smile` requires
  `beta` (keyword, a real number in [0, 1], int `1` included; bool, None and non-numbers raise naming beta; a free β
  raises: β and ρ are never co-fitted, spec §3.9); ν ∈ [0, `NU_MAX` = 5]. `sabr_model` in `"atm"` mode needs
  `sigma_atm` (a mapping τ → σ_ATM, or a float for a single slice; None raises naming sigma_atm), because
  `ModelSpec.iv_slice` never sees the market IVs; `fit_smile` computes the mapping from the `QuoteSet` (ATM IV per slice,
  linear in k between the two nodes bracketing k = 0) when its own `sigma_atm` is None, and the fitted result's `model`
  closes over it (CH9). In `"free"` mode the α bounds are [1e-3·min_s, 10·max_s] of σ_ATM,s·F_s^{1−β} over the fitted
  slices (one bound box per problem; documented).
- **SB10 Density check (spec §3.9 wing guard).** e^{rT}·∂²C/∂K² through `measures.q_density_from_calls` on K =
  F·exp(linspace(−span·s, span·s, n)) ∪ the quote strikes (s = σ_ATM√T; span 6, n 401), relabelled `"Q-model:sabr"`;
  reports the minimum and its strike, negative intervals and mass; `SABRDensityWarning` plus a diagnostic on any
  negative value; run after every `fit_smile` (`density=True` default).
- **SB11 Backbone [M].** `backbone_beta(F, sigma_atm)`: OLS of ln σ_ATM on ln F (Hagan S5), β̂ = 1 + slope, its SE, n,
  label `"P"` (inference on observed history), with the O(T) bias note; never applied inside `fit_smile`.
- **SB12 Shifted SABR is deferred** (catalog MS.C27; appended to the plan's Deferred "Model extensions" at close-out).

**RC-rules — recalibration decomposition and the calibrated-surface adapter (B6)**
- **RC1 Decomposition (HP §6 A6, GP §7.3 #8; ERRATA HP-14).** "Market" = the block (S, r, q, t) from the market
  states; "calibration" = the `HestonParams` change. Both stepwise orders and the 2-player Shapley split come from
  `attribution.revaluation.stepwise_core` / `shapley_core` over the two factors (no second engine); the order gap and
  a four-way Taylor explanation of the calibration component at (m1, p0) with its residual are reported. Every
  component is `"Q-model:heston"`. A genuine implied-vol move reaches G only through recalibrated parameters and is
  therefore labelled "calibration" (documented). The three-bucket "surface-moved" mode is deferred (owner question 23).
- **RC2 Point-in-time.** Parameters given as a `HestonFit` carry its asof, which must equal the matching market
  state's asof unless `allow_stale_params=True` (recorded); P-labelled parameters are refused. A per-slice `HestonFit`
  (`params` None) is refused with ValueError naming `params0` / `params1` (one parameter set per state; per-expiry
  recalibration is not a P7 mode).
- **RC3 Adapter (catalog DO.C03).** `structures.marks.CalibratedSurfaceAdapter` (same name, body replaced): a
  strike-only `VolMarks` over **one expiry** of a `VolSurface` or of a calibrated slice; forward frozen at
  construction (DO-17, S9); sticky-strike; `shifted(dv)` → `ShiftedMarks`; R1; input policy as `PerLegMarks` (K ≤ 0 or
  ±inf raises naming K, NaN propagates, masked arrays raise); no silent extrapolation (the surface's SF6 policy;
  model sources price any K > 0, and a K whose model IV is not invertible, such as the 1%-strike deep leg where the
  price equals forward intrinsic to ~1e-12, returns **NaN** with the `implied_vol` code recorded, never a silent value).
  The adapter exposes `strike_range` (the surface's for surface sources, None for model sources), but `BSMarksPricer`
  does not forward it, so `solve_plug`'s P6 bracket guard never sees it: a caller must keep the plug bracket inside
  `adapter.strike_range` and give the deep leg its own mark (`leg_marks={"deep": ...}`; by DO-26 the deep leg is
  forward intrinsic to ≤ 3e-8 for σ ≤ 0.8, so the choice does not matter); otherwise SF6 raises ValueError naming K
  mid-solve (documented limitation; owner question 33). Label: `"Q-model-free"` for a surface source without
  extrapolation, `"Q-model:flat_wing"` for a surface source built with `extrapolation="flat"` (its marks may be
  extrapolated values), `"Q-model:<model_id>"` for a model source. No new module-level import in `marks.py`: sources are
  duck-typed. Structures hygiene holds (no RNG / seed, no `u_max` / `n_nodes` identifiers, no `monte_carlo` import).

**BX-rules — box-spread rates (`dlab.rates.box_spreads`, B7)**
- **BX1 European only by default** (HP §3.7, §7 C7). An American snapshot or quote raises ValueError naming `style`
  unless `allow_american=True`, which flags every point `"american_early_exercise"` (the number is not a discount
  rate; American legs bias the rate by −362 to −849 bp at r = 5% and can price a box above D at positive rates; §0.4
  HP-10 clarification).
- **BX2 Day count and τ (HP-10, catalog HP.C14 "τ must use cash-flow settlement dates").** A box rate finances the
  premium from the instant it is paid to the instant the payoff D is fixed: τ = `year_fraction(premium_settlement,
  payoff_settlement)` ACT/365F, **both caller-supplied UTC instants carried by every `BoxQuote`** (L1; never measured
  from `asof` or from the quote timestamp). `premium_settlement`: when the package premium settles (listed options:
  trade date + 1 business day, computed by the caller with an explicit holiday list, e.g. `numpy.busday_offset`; dlab
  has no exchange calendar); `payoff_settlement`: the SPX AM (09:30 ET open) or PM (16:00 ET) settlement instant (ERRATA
  HP-10: "τ from the settlement date to the SPX AM/PM settlement time"), or the payoff cash date if the caller follows
  that convention (owner question 32). An old last-sale or dealer quote carries its own premium settlement, so its τ is
  its own. Each business day is ≈ 17 bp on a 30-day 5% box, the size of the spreads measured: premium at T+0 vs T+1
  is −16.667 bp (B = D·e^{−0.05·29/365} read with τ = 30 d); a 2-calendar-day error, e.g. a Monday trade on a Friday expiry with cash-flow dates (premium
  Tuesday, payoff cash Monday: τ = instant τ + 2 d), is ±33.333 bp (28 vs 30 d: −33.333 bp).
  `tau_source` ∈ {"cash_flow_instants", "snapshot_tau"} is recorded on every point with both instants. Rates
  are continuous ACT/365F internally; display conventions (simple ACT/360, simple ACT/365, annual, semiannual / "bey")
  go only through `core.curves.convert_rate` / `df_to_rate`. The T-bill money-market BEY under six months is not
  implemented (a `core.curves` limitation, stated).
- **BX3 Two-sided rates.** Lend from the package ask (buying the box), borrow from the package bid; mid from the
  package mid. Leg-combined executable package: ask = C1a − C2b − P1b + P2a, bid = C1b − C2a − P1a + P2b, mid from leg
  mids. Native complex-order-book package quotes are preferred when supplied; every point carries its assembly
  (`"native_package"` | `"leg_combined"`). borrow ≥ lend whenever bid ≤ ask.
- **BX4 QC flags (HP §6 A8.2; ERRATA HP-29).** `QC_FLAGS` = ("invalid_price", "crossed", "nonpositive_rate",
  "below_r_min", "wide", "stale", "missing_leg", "american_early_exercise"):
  - `invalid_price` (B ≤ 0 or non-finite, ±inf included): NaN rate, excluded; `box_rate_points` maps a non-finite
    `BoxQuote.package_price` to this flag **before** calling the kernels, which themselves follow D-inf (`box_rate` and
    `box_package_from_legs`: ±inf raises naming the argument; NaN propagates; B ≤ 0 → NaN rate);
  - `crossed` (bid > ask): excluded from blending;
  - `nonpositive_rate` (B ≥ D): **flagged, not rejected**, unless `positive_rate_regime=True` (then excluded);
  - `below_r_min` (r < r_min ⇔ B > D·e^{−r_min τ}; `r_min` may be negative): excluded;
  - `wide` (lend–borrow width in rate terms > `wide_threshold`): flagged only;
  - `stale` (age > `stale_after_s` at asof): excluded from the firm tier;
  - `missing_leg`: NaN, excluded;
  - `american_early_exercise`: BX1.

  Counts per flag are reported; nothing is dropped silently. Quotes with timestamp > asof are ignored and counted
  (`n_future_dated`; point-in-time).
- **BX5 Waterfall (HP §6 A8.4; spec §7 Proposed 5).** Tiers `TIERS` = ("firm", "last_sale", "box_index",
  "dealer_run"); the first tier with a valid quote at a settlement wins, and tiers are never mixed. Tier mapping:
  firmness `"firm"` (quoted spread book, complex order book, or `"option_chain"`: a leg-combined box assembled from an
  option-chain snapshot by `boxes_from_snapshot`, assembly `"leg_combined"`) → firm; firmness `"last_sale"` → last_sale;
  source `"box_index"` → box_index; source `"dealer_run"` (indicative) → dealer_run. Within a tier: firm → per strike pair
  the best bid (highest price) and best ask (lowest price); last_sale → rate mean with weights w = 2^{−Δt/h}, h =
  `half_life_s` (bid and ask NaN); box_index → the latest level (mid only); dealer_run → median indicative bid and ask.
- **BX6 Several strike pairs per settlement.** Per-pair rates are aggregated by `pair_aggregation="median"` (default,
  side by side) or `"tightest"` (the pair with the smallest rate width) (owner question 20).
- **BX7 Labels.** `BoxQuote`, `BoxRatePoint`: `"traded"` (an algebraic transform of quoted package prices, no fit;
  dealer-run points are indicative quotes and keep `"traded"`, with `tier = "dealer_run"` carrying the firmness;
  owner question 34).
  `BoxCurves`: pillars `("traded",)`, interpolated values `("Q-model-free",)` (QL5). `DeviationReport`: (box label,
  curve label), the curve label given by the caller (default `"traded"`).
- **BX8 Curves.** `core.curves.DiscountCurve.from_discount_factors(τ_i, B_i/D)` per side; no new interpolation in
  `rates/` (plan §1.5). The curve's time origin is the points' common premium settlement (`BoxCurves.origin`; points
  with different premium settlements raise ValueError naming `points`: filter first), and pillar times are the points'
  τ. A pillar with DF > 1 (B > D) passes through `core.curves`' `NegativeForwardWarning` (tests catch it); DF = 1
  exactly (B = D) gives a zero rate and no warning (the curve warns only when log DF increases).
- **BX9 Units.** Rates in decimal per year (continuous ACT/365F); no bp scaling in `rates/` (hygiene §1.3).

**CV-rules — Monte Carlo delta / gamma control variates (`dlab.models.paths`, appended; B8)**
- **CV1 Home.** New functions appended to `models/paths.py` (`hedge_cv_price`, `se_ladder`, `SELadder`,
  `CV_ESTIMATORS`, `CV_BETAS`): `monte_carlo.price` / `asian_price` / `gbm_paths` heads and streams stay untouched
  (P5 deviation 1; Asian goldens), and `paths` keeps importing no `monte_carlo` / `merton` / `heston` (V1);
  `dlab.greeks.bsm` is imported inside the new functions. Existing `paths` functions and streams are unchanged.
- **CV2 Paths.** Exact GBM log steps under Q (μ = r − q) with the `simulate_paths(model="gbm", measure="Q", r=r,
  q=q)` stream layout, so the plain rung equals `path_expectation` on the same seed (wiring test). Δ and Γ from
  `greeks.bsm` at (t_i, S_i) with the hedge vol `hedge_sigma` (default σ).
- **CV3 Estimators (ERRATA MS-05; MS-05 clarification for Γ).** Per path, in time-0 currency: Y = e^{−rT}(payoff −
  β1·cv1 − β2·cv2), with
  cv1 = Σ_{i<N} Δ(t_i, S_i)[S_{i+1} − S_i e^{b dt}] e^{r(T − t_{i+1})}, b = r − q;
  cv2 = Σ_{i<N} Γ(t_i, S_i)[(S_{i+1} − S_i)² − S_i²(e^{(2b+σ²)dt} − 2e^{b dt} + 1)] e^{r(T − t_{i+1})}
  (E[cv1] = E[cv2] = 0 for any adapted Δ, Γ; σ is the simulation vol). `beta="fixed"` (default): (β1, β2) = (1, 0)
  for `"delta_cv"`, (1, ½) for `"delta_gamma_cv"` (unbiased); `"regression"`: in-sample OLS β with the O(1/M) bias
  flagged (the `cv_beta_source` pattern) and its OLS standard error in `diagnostics["beta_se"]` (the coefficient SE of
  the per-path regression of e^{−rT}·payoff on the controls; tests band β with it, §9.2). `"antithetic"` uses pair averages (bug #5); `"combined"` = antithetic +
  Δ+Γ. The spec-literal e^{−rT}·payoff − cv mixes units (effective β = e^{rT}) and is a test-only negative control.
- **CV4 Ladder (ERRATA MS-38).** SE and VRF = (SE_plain/SE_x)² at equal M; non-antithetic and antithetic rungs use
  independent spawned streams (recorded). Tests assert only the robust orderings (§9.2).
- **CV5 Degeneracy guard (MS-31 [H]).** σ√T ≥ Φ⁻¹(1 − 1/n_paths) gives NaN with code `"degenerate_sample"` (the
  sample cannot reach the region carrying the mean); deterministic cells (σ = 0, T ≤ 1e-12, S = 0) return the
  closed-form limits with SE 0 (the `monte_carlo.price` precedent). `monte_carlo.price`'s own MS-31 defect stays pinned
  (`diagnostics/test_check_model.py::test_mc_long_maturity_defect`; owner question 22).

**VC-rules — vol-swap convexity (`dlab.varswaps.convexity`, B9)**
- **VC1 Home (owner question 18).** The CIR integrated-variance law (Laplace transform, moments, E√X, capped
  expectation) lives in `varswaps/convexity.py`, its only P7 consumer (one implementation). The lead lands a G0 stub
  (§1.2) because of the P5 on-disk pin. Parameters are duck-typed (`kappa`, `theta`, `xi`, `v0`; `rho` accepted and
  ignored: the law of ∫v does not involve ρ); `varswaps` imports no `models` module (none is needed). A params object
  whose `measure` attribute is `"P"` raises ValueError naming `params` (the outputs are labelled `"Q-model:heston"`;
  P-parameter K_vol would carry a false label); an object without `measure` and the scalar form are treated as Q
  (documented).
- **VC2 Cancellation-free transform.** With γ = √(κ² + 2ξ²s), e = e^{−γT}, g = 2ξ²s/(γ + κ)²: B = 2s(1 − e)/((γ +
  κ)(1 + g e)); ln A = 2κθ[ln(1 + g)/ξ² − ln(1 + g e)/ξ² − sT/(γ + κ)] with ln(1 + g)/ξ² = (log1p(g)/g)·2s/(γ + κ)² and
  ln(1 + g e)/ξ² = (log1p(g e)/(g e))·2s e/(γ + κ)²; L(s) = exp(ln A − B v0). No e^{+γT}, no division by ξ² of O(ξ²)
  quantities (the naive form gives quad roundoff warnings and errors of ~5e-10 (readers) up to 1.2e-6 (critic) vol pts
  at ξ = 0.05, depending on the quadrature; Appendix C F11). E√X =
  (1/√π)∫₀^∞ −expm1(ln L(u²/T))/u² du, split at u = 1 (`quad` on [0, 1] and [1, ∞) with **epsabs = 1e-14, epsrel =
  1e-12, limit = 200** on both pieces: quad's default epsabs 1.49e-8 cannot reach the rtol-1e-9 VC-G1 goldens; with
  these settings no `IntegrationWarning` occurs on any VC-G1 / G4 / G5 cell, `r3_vc_warn.py`). The removable
  singularities are explicit: log1p(x)/x := 1 for x = g or g·e equal to 0 (and its series below 1e-8), so
  `cir_laplace(0) == 1.0` exactly and s = 0 never evaluates 0/0. ξ = 0 returns K_vol = K_var exactly (no quadrature).
- **VC3 Basis.** Continuous calendar quadratic variation per ACT/365F year (stated on every result, `basis =
  "continuous_qv_act365f"`); the contract basis follows by the VS-12 conversion (stated, not applied). Feller
  violation is allowed.
- **VC4 Brockhaus-Long [H]** is its own function (never the default route): K_vol ≈ K_var − Var(σ²_R)/(8K_var³) in vol
  pts / var pts; flag `taylor_unreliable` when sd(X)/E(X) ≥ 0.5 (VS-08); `BrockhausLong` carries `model_dependent=True`
  and `tag="[H]"` (VS §3.7, catalog VS.C11). It is **not** a one-sided bound on exact K_vol: the leading term of
  exact − BL is ξ⁴[μ3/(16m^{5/2}) − 15V²/(128m^{7/2})] (m = E X, Var X = V·ξ² + O(ξ⁴), E(X − m)³ = μ3·ξ⁴ + O(ξ⁶);
  decimal vol), negative (−3.5e-5·ξ⁴) at κ 1, θ .04, v0 .09, T .25, where BL exceeds exact by ≈ 2e-8 vol pts at
  ξ .05 / .1 (`r3_bl_sign2.py`). VS-08's discrete-sampling term (Var(σ²_R) under discrete monitoring) is not computed by
  `vol_swap_strike` (continuous QV only, VC3); `brockhaus_long` accepts any Var, including one with the 2σ⁴/N term
  (VC-G6), and the gap is a stated limitation tied to VS-24.
- **VC5 Jensen (VS-19).** E^Q[√X] ≤ √E^Q[X] on one definition; never asserted against a model-free strip K_var (jumps
  and discrete monitoring break strip = E^Q[σ²_R]; ERRATA VS-09 for jumps, VS-19 / VS-24 for discrete monitoring).
- **VC6 Capped variance [X] (owner question 19).** `capped_variance_expectation` prices E[min(X, c)] by Bromwich
  inversion of the same transform; `varswaps.mtm.mark_variance_swap` is unchanged (`CAP_REASON` pinned).
- **VC7 Labels and units.** `"Q-model:heston"`, `model_dependent=True`, tag [M] (exact) / [H] (Brockhaus-Long); vol
  and var points only through `varswaps.conventions` (the P5 varswaps hygiene scan covers the new file).

**Signature departures from the AGENTS functional head** `(S, K, T, r, sigma, q=0.0, right="call", [style],
<kwargs>, greeks=False)`. Every new public pricer follows the head or departs for the reason below (recorded in
conventions §12 at G10; nothing existing is reordered):

| function | departure | reason |
|---|---|---|
| `heston.price_grid(S, K, T, r, q=0.0, right="call", *, params, v0=None, greeks=False, quad_tol=1e-12, max_nodes=2**18)` | no σ slot; parameters in a `HestonParams` | the `heston.price` head has no σ; parameters are a value object |
| `heston.vega_report(S, K, T, r, q=0.0, right="call", *, params, include_bs_vega=False, quad_tol=1e-12)` | as above; returns a report | a sensitivity report, not a price |
| `heston.price_mc_vr(S, K, T, r, q=0.0, right="call", *, params, estimator="conditional_cv", n_paths=40_000, n_steps=64, step_bias=False, seed=DEFAULT_SEED, batch_size=None)` | no σ, no greeks | MC Greeks via `numerical_greeks` with a fixed seed (MS-10) |
| `heston.simulate_paths(params, S0, T, n_steps, n_paths, *, mu, ...)` | path simulator | the `paths.simulate_paths` precedent |
| `sabr.price(F, K, T, r, alpha, beta, rho, nu, right="call", greeks=False, *, delta_convention="alpha_fixed")` | F in the S slot; SABR parameters replace σ; no q | the Black-76 forward form (SB2) |
| `sabr.hagan_vol(K, F, T, alpha, beta, rho, nu, *, return_info=False)` | a vol formula | spec §3.9 argument order σ_B(K, f) |
| `paths.hedge_cv_price(S, K, T, r, sigma, q=0.0, right="call", *, n_steps, ...)` | no greeks | MC Greeks via `numerical_greeks` (the `knock_out_call_mc` precedent) |
| `box_spreads.box_rate(B, D, tau)`, `box_payoff(S_T, k1, k2)` | not option pricers | rate and payoff kernels (D-inf: ±inf raises naming the argument) |
| `convexity.vol_swap_strike(T, *, params=None, kappa=None, theta=None, xi=None, v0=None, rho=None)` | not an option pricer | a model expectation |

### 0.4 ERRATA entries the lead adds at kickoff (wave 0; trace_check validates ids)
Append to specs/ERRATA.md as `## Phase 7 additions (<kickoff date>)`, in the Phase 5 / 6 format (a preamble naming the
oracle package `src/dlab/tests/_p7_oracle/` and stating that every number was re-measured with it; "### New entries";
"### Clarifications to existing entries (no new id)"). The ids assume the drafting-time next-free map (header note).

**HP-30** · ADDITIONAL (M) · HP §6 A4 (per-expiry fits; "implement both, default joint") and §8 Phase 2 acceptance
("ρ ± 0.05, v0/θ* ± 10% rel")
- *Issue:* The recovery tolerance holds for joint multi-expiry fits only. A single-slice 5-parameter Heston fit is
  unidentified (θ* and v0 trade off almost exactly), so a per-slice default cannot meet it.
- *Evidence:* κ 1.5, θ .04, ξ .6, ρ −.7, v0 .03; S 100, r 3%, q 1%; 11 strikes over k ∈ 0.2√τ·[−2.5, 1.5]; IV noise
  .002. Column-normalized cond_n 1.98e3 / 4.64e2 / 1.36e3 at τ .1 / .5 / 2 with corr(θ, v0) = −1.000; relative SEs at
  τ .5 (all five free) κ 257%, θ 441%, ξ 18%, ρ 12%, v0 219%. Joint five slices (.1, .25, .5, 1, 2): cond_n 4.51;
  relative SEs κ 4.3%, θ 1.1%, ξ 1.7%, ρ 0.6%, v0 0.7%; 12 noisy seeds: max |Δρ| .007, v0 1.0%, θ 1.7% (noise .002) and
  .018, 2.6%, 4.2% (noise .005). Second design (κ 2, θ .04, ξ .5, ρ −.7, v0 .03; 8 strikes z ∈ [−2, 1.5]·0.2√T; 0.25
  vol pt): single slice T .5 SE κ 491%, θ 904%, v0 633%, corr −0.9998; joint SE κ 6.8%, θ 1.5%, ξ 3.2%, ρ 0.0083, v0
  1.0%. With κ*, θ* fixed, a per-slice (ξ, ρ, v0) fit has cond_n 1.86 / 2.74 / 2.16 (τ .5 / .1 / 2) and SEs ξ 2.2%,
  ρ 1.3%, v0 1.3% (τ .5).
- *Correction:* Assert the tolerance on joint fits over ≥ 2 expiries; per-slice Heston fits fix (κ*, θ*) and fit
  (ξ, ρ, v0), or report `weakly_identified`.

**HP-31** · ADDITIONAL (L) · HP §6 A3 ("infer forward per expiry (put-call parity regression at ATM strikes)")
- *Issue:* Restricting the parity regression to ATM strikes barely improves F and degrades DF.
- *Evidence:* S 100, r 4%, q 1.5%, T .5, strikes 60..140 step 2.5, smile σ = 0.2 − 0.25 ln(K/F) + 0.4 ln²(K/F), full
  spread max(.05, 4% of price), uniform quote noise within the half spread, 400 seeds (1000..1399), true F 101.2578,
  DF 0.980199: F rmse OLS on all pairs 0.0524, ATM ±10% window 0.0416, inverse-spread WLS on all pairs 0.0330, known-DF
  WLS 0.0331; DF rmse 2.67e-3 / 7.46e-3 / 2.20e-3. An F error of 0.05 moves the ATM IV by about 8.8e-4 (ATM vega 27.93).
- *Correction:* Fit on all filtered pairs (spread-weighted WLS is best) and take DF from the curve by default.

**HP-32** · ADDITIONAL (M) · HP §9 Group 2 ("Heston CF vs Heston Monte Carlo within 3·SE"); SPEC_DERIVATIVES_LAB §6.7,
§9 (same)
- *Issue:* Under Feller violation the full-truncation Euler bias exceeds the SE of an efficient estimator; a 3-SE
  agreement passes only when the estimator is noisy.
- *Evidence:* ATM call S = K = 100, T 1, r 3%, q 0, conditional + CV estimator, 100k paths. Feller-violated κ 1,
  θ = v0 .04, ξ .8, ρ −.7 (CF 7.8476025805): bias +1.734 / +0.974 / +0.453 / +0.191 / +0.0823 / +0.0331 at 4 / 8 / 16 /
  32 / 64 / 128 steps (SE 0.004–0.009: 20.9 SE at 64 steps, 8.5 SE at 128), ratios per doubling 1.78 / 2.15 / 2.37 /
  2.32 / 2.49; about 2 SE of a plain 50k-path estimator. Feller-boundary κ 2, θ = v0 .04, ξ .4 (CF 9.0987244916): bias
  +0.212 / +0.0623 / +0.0127 / −0.0010 / −0.0038 / −0.0128 (SE ≈ 0.0072), within noise from 32 steps.
- *Correction:* Test CF = MC only where the bias is far below the SE (Feller satisfied, ≥ 32 steps, a variance-reduced
  estimator, 4 SE without absolute slack); elsewhere test the weak order (bias ratio per step doubling in [1.5, 3.5]).

**HP-33** · ADDITIONAL (L) · HP §6 A4 ("model IV via pricing + inversion")
- *Issue:* Worthless OTM Heston prices come back O(1e-14·S) negative from rounding (documented in `heston.py`), so
  their implied vol is NaN (`below_lower_bound`) and an IV-space residual vector is not finite.
- *Evidence:* κ 2, θ .04, ξ .4, ρ −.7, v0 .04, S 100, r 3%, q 1%: T 7/365, K 120.53 / 123.68 / 126.84 → −6.02e-15 /
  −4.79e-14 / −5.99e-14; T 14/365, K 130 → −1.55e-14. A joint 6-expiry, 15-strike (k/√T ∈ [−1.5, 1.5]) synthetic
  surface had 2 of 90 NaN model IVs. scipy `least_squares` raises on a non-finite residual at x0.
- *Correction:* Drop market-side NaN IVs before the fit (counted); turn model-side NaN IVs into a finite, counted
  penalty residual; exclude low-vega quotes (vega ≤ 1e-6·S) from default fits.

**MS-33** · ADDITIONAL (M) · MASTER §3.7 ("w_i = market vega or 1") with HP §6 A4 ("parameter standard errors")
- *Issue:* The classical s²(JᵀJ)⁻¹ standard error is valid only when the weights are inverse noise variances; under
  vega weights it misstates the sampling spread by 1.5–2×.
- *Evidence:* Merton σ .15, λ .6, μ_J −.12, δ .10; S 100, r 3%, q 1%; τ .25 / .5 / 1 × 13 k ∈ [−.3, .2]; iid IV noise
  .002, 40 seeds (10000..10039). Vega weights: MC sd [.0038, .1788, .0351, .0168]; mean classical SE [.00578, .3420,
  .0687, .0289] (ratio 1.52–1.96); sandwich [.00378, .2075, .0406, .0166] (ratio 0.99–1.16). Unit weights:
  classical/MC .92 / .86 / .71 / .64.
- *Correction:* Default to the sandwich (HC1) SE under vega weights; use the classical form only for inverse-variance
  weights.

**MS-34** · ADDITIONAL (L) · MASTER §2.4 bug #15; §3.7 ("IV-space, vega-weighted, multi-expiry — fixes bug #15's
pathology"); §6.9 ("demonstrate ... as a cautionary test")
- *Issue:* The quote design (multi-expiry, OTM), not the residual space or the weighting, removes the pathology. Under
  iid price noise unweighted price-space LS is the efficient estimator; "implausible σ*" was not reproduced.
- *Evidence:* Merton truth as MS-33; 25 seeds (20000..); quote noise U(−1, 1)·0.5·max(.05, .02P). RMS error [σ, λ,
  μ_J, δ]: price space, one expiry (.25), calls K 50..105: .0162 / .759 / .223 / .118 (max |Δσ| .049); IV space on the
  same single-expiry ITM data .0154 / .546 / .801 / .761; IV vega-weighted three expiries OTM .0056 / .294 / .056 / .036.
  Sandwich SE(σ) (Merton σ .15, λ .5, μ_J −.10, δ .15): single expiry T .25 calls K 60..105 vs 27 multi-expiry OTM
  quotes: iid price noise (0.05 tick/√12) 0.0062 (price, unweighted) vs 0.0028 (IV, vega); iid 1-vol-pt IV noise
  0.0637 vs 0.0180; IV vega-weighted on the single-expiry quotes 0.0085 / 0.0520. One tick-rounded realization gave a
  smaller σ error in price space (−0.0025) than in IV space (−0.0075).
- *Correction:* Describe vega-weighted IV LS as price LS weighted by 1/vega (a noise-model choice); test bug #15
  through the design (SE ordering), never through a seeded "implausible" fit.

**MS-35** · ADDITIONAL (M) · MASTER §3.9 / §6.8 ("selecting the smallest positive real root"; extends MS-09)
- *Issue:* The smallest positive root of the ATM cubic can lie beyond the first local maximum of σ_ATM(α), where the
  expansion is meaningless; the Hagan correction factor can also turn negative.
- *Evidence:* f .05, T 10, β .5, ρ −.9, ν 1: branch maximum σ_ATM 0.15521235163846303 at α 0.08618918; σ_ATM .16 has
  the single real root α 2.24268555 and gives σ_B(0.5f) = 27.05. β 1, ρ −.9, ν 1.5, T 10: maximum reachable σ_ATM
  0.026389612268518502 at α 0.0884259; σ_ATM .2 has no real root. F = K = 100, T 10, α .2, β 1, ρ −.9, ν 1.5:
  correction factor 1 − 1.078125, σ_ATM = −0.015625.
- *Correction:* Take the smallest positive root below the first positive stationary point of the cubic, else NaN with
  a reason and the maximum reachable σ_ATM; return NaN with "hagan_expansion_breakdown" when the factor is ≤ 0.

**MS-36** · ADDITIONAL (L) · MASTER §3.9 ("vega = bump α, equivalent to proportional vol-curve shifts, rescaled by
σ_B/σ_ATM")
- *Issue:* Equivalent only at K = F (or when σ_B ∝ α: β = 1, ν = 0).
- *Evidence:* S1 (F 100, T 1, r 3%, α .2, β 1, ρ −.5, ν .5): exact (∂V/∂α)/(∂σ_ATM/∂α) 21.3498448372 vs proportional
  25.1900382083 (+18.0%) at K 80; 24.8302979192 vs 23.52340532 (−5.3%) at K 120. S2 (F .05, T 2, r 0, α .03, β .5,
  ρ −.3, ν .4): +17.2% at K .04.
- *Correction:* Define the Hagan vega as the α-bump rescaled by ∂σ_ATM/∂α; report the proportional-shift vega as a
  separately labelled approximation.

**MS-37** · ADDITIONAL (M) · MASTER §6.6 ("smile generation produces a convex IV smile for OTM wings")
- *Issue:* Merton implied vols are convex near the money but concave in the wings (all exponential moments are finite,
  so implied variance grows sublinearly in |x|).
- *Evidence:* σ .2, λ 1, μ_J 0, δ .3, S 100, r 3%, q 1%, T 0.1 (F 100.2002): IV at x = ln(K/F) = .20 / .25 / .30:
  0.4673020451 / 0.5210145420 / 0.5682266667 (second difference −6.50e-3); x = −.30 / −.25 / −.20: 0.5156696176 /
  0.4704398081 / 0.4193304572 (−5.88e-3); x = −.05 / 0 / .05: 0.2820611849 / 0.2778073170 / 0.2990347241 (+2.55e-2).
  On x ∈ [−.4, .4] step .01: 48 of 79 interior points concave at T .1, 35 at T .25, 5 at T 1, 0 at T 3.
- *Correction:* Test price convexity in K (no-arbitrage) and IV convexity only near the money (|x| ≲ σ√T); test the
  skew sign = sign(μ_J) instead of wing convexity.

**MS-38** · ADDITIONAL (L) · MASTER §4 item 7 ("SE across estimators ... assert SE ordering in tests": plain /
antithetic / Δ-CV / Δ+Γ-CV / combined)
- *Issue:* The last step is not robust, and antithetic sampling on top of the Δ-CV alone is worse at fixed M (the
  Δ-hedge residual ½ΣΓS²σ²(Z² − 1)dt is even in Z, so pair members are near duplicates).
- *Evidence:* S = K = 100, T 1, r .08, q .03, σ .25, N 52, M 100k: VRF_combined / VRF_Δ+Γ = 0.98–1.14 over five cells
  (ATM call 5666 vs 5762: combined worse); antithetic + Δ-CV SE .00482 vs Δ-CV .00347 (ratio 1.39 ≈ √2).
- *Correction:* Assert plain > antithetic (ATM / ITM) > Δ-CV > Δ+Γ-CV with margins, and combined only within a band of
  Δ+Γ; never default antithetic + Δ-CV.

**VS-24** · ADDITIONAL (L) · VS §6.6 validation and catalog VS.C11 ("adjustment → 0 as vol-of-vol → 0")
- *Issue:* True for continuous quadratic variation only. For the contract's discretely monitored σ²_R with N
  observations, the gap at ξ = 0 is the χ floor σ[1 − √(2/N)Γ((N+1)/2)/Γ(N/2)] ≈ σ/(4N).
- *Evidence:* σ 20%, zero drift, exact χ²: E√(Σr²/T)/σ = 0.9881702533 / 0.9960397751 / 0.9990084310 at N 21 / 63 /
  252, gaps 0.236595 / 0.079204 / 0.019831 vol pts, as large as the continuous Heston gap at ξ .2 (0.2306).
  Brockhaus-Long with Var = 2σ⁴/N: 19.980159 vs exact 19.980169 (N 252).
- *Correction:* State the limit for continuous QV; label outputs continuous-monitoring, or include the discrete term.

**Clarifications to existing entries (no new id; each with its evidence line):**
- **MS-02:** limit confirmed σ∞ = 0.1932398480 (p* = 0.4836629655; κ 2, θ = v0 .04, ξ .4, ρ −.7). The θ* seed bias:
  σ∞² = 0.03734 vs θ* = 0.04 (−6.6%), T = 1 ATM IV² 0.03465 (−13%). Feller-violating κ 1.5, θ .06, ξ .8, ρ −.5,
  v0 .03: σ∞ = 0.2289164388 vs √θ = 0.2449490.
- **MS-09:** the direct form of x(z) with the |z| < 1e-6 series cutoff loses up to 6.7e-11 (ρ 0) and 1.6e-7 (ρ .999)
  relative accuracy just above the cutoff and 3.3e-8 at z = −3000 (ρ .999); at K = f(1 ± 1e-12) it is off by 1.6e-6 /
  3.4e-6 in vol. The log1p form with the rationalized z < −1 branch stays ≤ 1.7e-13. A complex-step derivative through
  the log form at K = F drops the −ρz/2 term (α-fixed Δ 0.5817065 instead of 0.5720710 at S1).
- **MS-05:** the Γ control variate is defined with the exact conditional second moment S_i²(e^{(2b+σ²)dt} − 2e^{b dt} +
  1), so E[cv2] = 0 for any adapted Γ; β2 = ½; regression (b1, b2) → (0.997, 0.495) at N 52. MS-05's per-path sds (N 52:
  1.83 / 1.10 / 1.10; N 12: 2.60 / 2.23 / 2.22) and β (1.021 / 1.007 / 1.0015) re-measured to 0.6%.
- **VS-08 / catalog VS.C11:** the card's Taylor values 19.06 / 16.32 / 11.63 used an Euler-MC variance; with the exact
  Var they are 19.048109 / 16.192436 / 11.432982, and exact K_vol is 19.162190 / 17.507637 / 15.891341 (ξ .4 / .8 /
  1.2). Tests use the exact values. The naive and cancellation-free transforms differ by ≤ 4.7e-10 vol pts. VS-08's
  "always overstates the convexity adjustment" is not universal: the leading-order sign of exact − BL is that of
  μ3/(16m^{5/2}) − 15V²/(128m^{7/2}) (m = E X, Var X ≈ Vξ², third central moment ≈ μ3ξ⁴); it is negative
  (−3.5e-5·ξ⁴) at κ 1, θ .04, v0 .09, T .25 (BL above exact by 1.7e-8 / 2.0e-8 vol pts at ξ .05 / .1) and positive in
  the other VC-G2 cells (e.g. +0.0454·ξ⁴ at κ 2, v0 .04, T 1).
- **MS (cross-spec Heston bounds):** MASTER §3.7 (κ (0.1, 15), ρ (−0.999, 0.5)) and HP §6 A4 (κ* [0.01, 20], ρ
  [−0.999, 0.999]) disagree; dlab defaults to HP §6 A4 and offers MASTER's as the preset `HESTON_BOUNDS_EQUITY`.
- **HP-04:** converged ATM skew −0.4367 / −0.4328 / −0.3924 / −0.2323 at τ .01 / .05 / .25 / 1 vs the limit −0.4375
  (κ 2, θ = v0 .01, ξ .25, ρ −.7); use the limit for seeding at τ ≤ 0.05 only.
- **HP-10:** AM (09:30 ET) vs PM (16:00 ET) settlement moves a 30-day 5% box rate by −4.5139 bp. The premium leg
  matters as much (catalog HP.C14 "cash-flow settlement dates"): measuring τ from the trade instant when the premium
  settles T+1 biases a 30-day 5% box by −16.667 bp (0.05·29/30), and a 2-calendar-day error (a Monday trade on a Friday expiry under cash-flow dates) by ±33.333 bp (28 vs 30 days);
  dlab measures τ between the caller's premium and payoff settlement instants. American-leg boxes (own
  CRR-4000): K 90/110, T 1, r 5%, q 2%, σ 20%: 19.72577925 vs European 19.02458849 (−361.94 bp); K 95/105, T .25, r 5%,
  q 0: 10.08750296 > D = 10 at a positive rate (HP-29's B ≥ D flag fires as a style artifact).
- **HP stale claims:** "calibration/least_squares.py EXISTS" (stale table) — created in P7.

**Register counts (formula, not literals).** With n_add = the "Additional errors" total and n_all = the numbered-entry
count found at G0: HP "Additional errors" +4, MS +6, VS +1; total n_add + 11; the sentence "Counts include … numbered
entries" names "Phase 7 additions (HP-30 to HP-33, MS-33 to MS-38, VS-24)" with n_all + 11. IMPLEMENTATION_PLAN line 5
and §1.4 follow.

### 0.5 Common conventions for Phase 7 code
- **Units.**
  - Prices, strikes, spots, forwards: currency per share. Rates, yields, implied vols: decimal annualized, ACT/365F.
    Total variance w: decimal² (unannualized). Box rates: decimal per year, continuous ACT/365F.
  - Heston parameters: κ per year, θ and v0 annualized variance, ξ variance-of-variance per √year, ρ dimensionless.
    Sensitivity units per `heston._UNITS` plus the new extras (HE5) and `HestonVegaReport.units`.
  - SABR: α in F^{1−β} units, β, ρ dimensionless, ν annualized vol-of-vol (decimal).
  - Calibration residuals: decimal vol (IV space) or currency (price spaces); `rmse_vol_pts` = 100 × the unweighted
    RMS IV error through the named constant `VOL_POINTS = 100.0` in `calibration/least_squares.py` (the only place).
  - Vol-swap outputs: vol pts / var pts through `varswaps.conventions` only (P5 hygiene); decimal fields alongside.
- **Display scaling only through `dlab.greeks.units` / `varswaps.conventions`.** No `/365`, `/252`, `*0.01`, `*100`,
  NUMBER tokens 365 / 360 / 252 / 1e4 / 10000 in `dlab/calibration` (except `VOL_POINTS`), `dlab/rates`,
  `dlab/vol/surface.py`, `dlab/vol/sabr.py`, `dlab/attribution/recalibration.py` (tokenize scans, §1.3). One calendar day
  is `1.0 / dlab.core.daycount.DAYS_PER_YEAR`; ACT/360 appears only through `core.curves.convert_rate`.
- **Measure labels** (`dlab.core.result.validate_measure`; single-or-mixed rule):

  | quantity | label |
  |---|---|
  | `SurfaceSlice` / `VolSurface` (mixed) | K, iv, w, vega, iv_half_spread (nodes) → ("traded",); F, DF → ("Q-model-free",) when parity-fitted, ("Q",) when taken from the snapshot's r, q; interpolated query values → ("Q-model-free",) (model_id `vol_surface:<interp>`); extrapolated → ("Q-model:flat_wing",) |
  | `VolSurface.iv(..., return_info=True)` | per-cell `info["measure"]` from the row above |
  | `ArbitrageReport` (mixed) | node findings → ("traded",); interpolant / calendar findings → ("Q-model-free",) |
  | `OTMPrice` | `"Q-model:flat_wing"` |
  | `SkewBeta` (mixed) | skew → ("Q-model-free",); beta → ("Q-model:smile_dynamics:<rule>",) |
  | `QuoteSet` (mixed) | iv, vega, iv_half_spread → ("traded",); F, DF → the slice label |
  | `CalibrationResult`, `SliceFits` (mixed) | params, model_iv, se_*, cov, corr → ("Q-model:<model_id>",); market_iv → ("traded",); residuals, iv_error, rmse_* → ("Q-model:<model_id>", "traded") |
  | `IdentifiabilityReport` | `"Q-model:<model_id>"` |
  | `HestonParams` | `"Q-model:heston"` (calibrated / risk-neutral) or `"P"` (after `to_p`) |
  | `heston.price_grid` | `"Q-model:heston"`, model_id `"heston"` (`diagnostics["engine"] = "grid"`) |
  | `HestonVegaReport` | `"Q-model:heston"` (an IV inverted from a model price inherits its label, GP-27) |
  | `HestonPaths` | the caller's `measure` (default `"P"`; Q labels per HE8) |
  | `heston.price_mc_vr` | `"Q-model:heston"`, model_id `"heston_mc:<estimator>"` |
  | `HestonFit`, `MertonFit`, `SABRFit` | as `CalibrationResult` with model_id `heston` / `merton` / `sabr` |
  | `sabr.price`, `hagan_vol` info, `SABRRisks`, `DensityCheck` | `"Q-model:sabr"`, model_id `"sabr"` |
  | `BackboneFit` | `"P"` (inference on observed history) |
  | `RecalibrationResult` | `"Q-model:heston"` |
  | `CalibratedSurfaceAdapter.measure` | `"Q-model-free"` (surface source, `extrapolation=None`); `"Q-model:flat_wing"` (surface source with `extrapolation="flat"`); `"Q-model:<id>"` (model source) (RC3) |
  | `BoxQuote`, `BoxRatePoint` | `"traded"` (dealer-run points included; BX7, owner question 34) |
  | `BoxCurves` (mixed) | pillars → ("traded",); interpolated → ("Q-model-free",) |
  | `DeviationReport` (mixed) | rates → ("traded",); deviations → ("traded", curve label) |
  | `hedge_cv_price`, `SELadder` | `"Q"`, model_id `"paths:hedge_cv:<estimator>"` |
  | `VolSwapStrike`, `IVMoments`, `CappedVariance` | `"Q-model:heston"` |
  | `BrockhausLong` (mixed when inputs differ) | k_vol → (label of k_var, label of the variance input); `model_dependent=True`, `tag="[H]"` |

- **Dataclasses.** `@dataclass(frozen=True, kw_only=True)`; `eq=False` on every result type and every type with an
  ndarray field. Value types without ndarray fields keep `eq=True` and are exempt: `HestonParams`, `SABRParams`,
  `ModelSpec` (holds callables; `eq=False` is also acceptable), `MarketState`, `BoxQuote`, `BoxConfig`. Mapping fields
  are read-only `MappingProxyType` copies (nested too); array fields read-only copies; result scalars Python floats.
- **Validation.** Invalid input raises ValueError naming the argument; unreachable numerics give NaN plus a reason
  code; sweeps (surface slices, per-slice fits, box tenors, grids) record per-point failures as NaN plus a status.
  Typed errors and warnings: `SurfaceArbitrageError(ValueError)` (vol.surface); `IdentifiabilityWarning(UserWarning)`
  (calibration); `FellerWarning(UserWarning)` (models.heston); `SABRDensityWarning(UserWarning)` (vol.sabr). Tests use
  `pytest.warns` for them; RuntimeWarnings are never emitted (VF4 pattern).
- **R1 scope** (kernels that follow R1): `durrleman_g`, `lee_slope_ok`, `smile_dynamics_beta`, `VolSurface.iv`,
  `total_variance`, `forward`, `discount_factor`, `OTMPrice.__call__`; `heston.price_grid` (all broadcast inputs);
  `sabr.hagan_vol`, `hagan_atm_vol`, `alpha_from_atm`, `sabr.price`; `model_smile` of every fit result;
  `CalibratedSurfaceAdapter.__call__`; `box_payoff`, `box_rate`, `box_package_from_legs`; `cir_laplace`,
  `discrete_monitoring_ratio`; `hedge_cv_price` (over K; other inputs scalar). Everything else returns a result object.
- **Docstrings.** Purpose, equations (paper / spec numbers), units, a `Sources:` line (spec §, catalog card, ERRATA ids
  including §0.4 after the G0 id map), limitations and a tag:

  | tag | components |
  |---|---|
  | [R-exact] | Hagan (2002) formula and ATM limit, Black-76 prices, the CIR Laplace transform and moments, Forde-Jacquier σ∞, Eq. 27 wrappers, ξ = 0 Heston closed forms, box payoff and rate identities |
  | [M] | surface build, parity forward, IV inversion, interpolants and arbitrage checks, the calibration harness, LHS, SEs and identifiability, Heston / Merton / SABR fits, `price_grid`, four-way vega, Heston paths, density check, backbone OLS, recalibration decomposition, box assembly, QC and waterfall, curves, deviation, exact K_vol, hedge control variates, SE ladder |
  | [X] | WLS parity forward, `vega_scaled_price` space, `bs_vega_at_model_iv`, `price_mc_vr`, Bartlett delta, `capped_variance_expectation`, `discrete_monitoring_ratio`, `skew_spot_vol_beta` local-vol rule, `OTMPrice` |
  | [H] | sticky-local-vol β rule, flat wing / flat time extrapolation, the `COND_WARN` threshold, the MC degeneracy guard, Brockhaus-Long, the variance-matched Merton start |

  Replication tests are marked `replication` (exact or approximate in the docstring); tests over 5 s are `slow`;
  timing guards `performance`.
- **Persistence records (HP §8 Phase 2 "parameter-persistence schema draft", HP §9 Group 4 "no row written without a
  measure tag", HP.C18).** `CalibrationResult`, `SliceFits`, `HestonFit`, `MertonFit`, `SABRFit`, `BoxRatePoint`,
  `BoxCurves`, `DeviationReport` and `RecalibrationResult` have `to_record() -> dict` (plain JSON data; arrays as lists;
  NaN as None; instants as ISO text) and every record carries a valid `measure` or `measures` entry
  (`infra/test_p7_labels.py` checks it). The draft schemas (`calib_params`, `box_rates`) are written for owner review
  in the runbook §8; SQL stays out of scope.
- **Point-in-time rules.** (1) A warm start or a recalibration input dated after the quotes it is used with raises
  (CH10, RC2). (2) Box quotes with timestamp > asof are ignored and counted (BX4). (3) `asof` and `snapshot_id` are
  recorded on every fit and surface. (4) Simulations take an explicit μ and label (HE8, CV2). No backtest or forecaster
  is built in P7, so no future-perturbation tests beyond (1)–(2): each of those has a "perturb after asof → output
  unchanged" test.

### 0.6 Upstream public APIs Phase 7 relies on (stable; verified read-only on commit 2cc035c, 2026-11-24; re-verified on 38b665b at G0, 2026-11-26)
**G0 re-verification result (2026-11-26, Phase 6 close-out commit 38b665b, v0.7.0).** The scripted probe
(`<scratch>/p7_w0/w0_api_probe.py`, output `w0_api_probe_out.txt`) re-read every item below: every signature,
field list, constant and pin matches, with these precisions patched in place: `heston.price_mc`'s five parameters
carry the same defaults as `heston.price` (still: always pass them); `heston.price`'s diagnostics also carry
`quad_error_estimate`, `n_refinements`, `n_nodes`, `u_max`, `nan_strikes` and more (the listed keys are a subset); the
`dlab.__all__` order is `…, "structural", "econometrics", "distributions", "volforecast", "roughvol", "Option", …,
"__version__"` and the Phase 6 pin (`infra/test_p6_imports.py::test_dlab_exports_the_four_packages_after_structural`)
checks only `order[i+1:i+5]` after "structural", so `calibration`, `rates` go right after "roughvol" (§12);
`structures/marks.py`'s adapter docstring lines read as quoted below; `solve_plug` reads `getattr(pricer,
"strike_range", None)` and `BSMarksPricer` has none; the Phase 6 viz pin
(`test_viz_phase6_names_are_unique_and_map_to_their_defining_submodule`) constrains only the `law` / `rough` names and
`len(V.__all__) == len(_EXPORTS)`. The scipy / numpy APIs of §1.1 were re-checked on both venvs
(`w0_scipy_api.py`). **Original G0 instruction (kept for the record).** Every signature, field list and constant below was re-read with `git show 2cc035c:<path>`
while this contract was written. At G0 the lead re-reads each item on the **Phase 6 close-out commit** (scripted probe
`<scratch>/p7_w0/w0_api_probe.py`; results in the runbook §6) and patches this file before builders start. Phase 6
touches `structures/{__init__, ladder, roll, pricing, marks, _schema}.py`, `tests/infra/test_p4_imports.py`,
`statarb/hedge_ratios.py`, `dlab/__init__.py`, `greeks/__init__.py`, `viz/__init__.py`, `pyproject.toml`, CI, ERRATA and
the docs; nothing below is expected to move, but `solve_plug`'s P6 strike-range guard (pricers exposing
`strike_range`), the `dlab.__all__` tail and any Phase 6 viz pin must be re-read. **`structures/marks.py` (its two
docstring lines describing `CalibratedSurfaceAdapter`, which B6 owns; the working tree already reads "Phase 7;
QuoteLadder lives in ``structures.ladder`` (Phase 6)") and `structures/_schema.py` (P6 G9 docstring edits) are re-read
on the P6 close-out commit; B6 merges onto the Phase 6 text, never the 2cc035c text.**
- **`dlab.core`.** `result`: `GreekVector(delta, gamma, vega, theta, rho, extras={}, *, epsilon, vanna, volga, charm,
  veta, speed, zomma, color, ultima, vega_kind="sigma")`; `PricingResult(price, greeks=None, stderr=None,
  diagnostics={}, measure="Q", model_id=None)` (the label is validated only at construction: relabel by building a new
  result); `VEGA_KINDS = ("sigma", "sqrt_v0", "normal_sigma")` (**pinned**, `infra/test_result_schema.py`);
  `MEASURE_LABELS`, `MEASURE_PREFIXES = ("Q-model:", "P-forecast:")`, `validate_measure`. `daycount`: `DAYS_PER_YEAR =
  365.0`, `SESSIONS_PER_YEAR = 252`, `year_fraction(start, end, *, basis="ACT/365F", allow_negative=False)`,
  `at_time(dates, time_of_day)`, `to_utc_instant(x, name="asof")`. `curves`: `RATE_CONVENTIONS = ("continuous",
  "simple_act360", "simple_act365", "annual", "semiannual")` (+ alias `"bey"` = semiannual), `EXTRAPOLATIONS =
  ("flat_forward", "flat_zero")`, `rate_to_df(rate, tau, convention="continuous")`, `df_to_rate(df, tau,
  convention="continuous")`, `convert_rate(rate, tau, from_convention, to_convention)`, `DiscountCurve(times, dfs, *,
  extrapolation="flat_forward")` with `.flat(rate)`, `.from_discount_factors(times, dfs, *, extrapolation=...)`,
  `.from_zero_rates(times, rates, *, convention="continuous", extrapolation=...)`, `.df(t)`, `.zero(t)` (continuous
  ACT/365F), `.instantaneous_forward(t)`, `.fwd_df(t, T)`, `.forward_rate(t, T, convention)`,
  `.negative_forward_segments`, `.times`, `.dfs`; `NegativeForwardWarning(UserWarning)`.
- **`dlab.data`.** `schemas.OptionChainSnapshot(asof, underlying, S, tau, K, right, bid, ask, *, r, q, mid=None,
  F=None, multiplier=100.0, style="european", diagnostics={})` (`MEASURE = "traded"`; expiries grouped by exact τ;
  duplicate (τ, K, right) refused; r and q scalar or per row): `.n`, `.expiries`, `.forward()` (F if given, else
  S·e^{(r−q)τ}), `.discount_factor()` (e^{−rτ}), `.subset(rows)`, `.matched_pairs(mask=None, *, finite_only=True)`,
  `.parity_residuals(mask=None)`, `.parity_forward(mask=None, *, allow_american=False) -> ParityForwardFit(tau, F, DF,
  r_implied, n_pairs, resid_sd, se_F, se_DF, max_abs_resid, status, diagnostics, measure="Q-model-free")` with
  `.forward_for(tau)`; `PARITY_STATUS = ("ok", "insufficient_pairs", "nonpositive_df")`; `.with_parity_forward(...)`;
  `.filter_quotes(*, drop_missing=True, drop_zero_bid=True, drop_crossed=True, max_rel_spread=0.5, min_price=0.0,
  drop_mid_outside=True) -> QuoteFilterResult(snapshot, keep, flags, diagnostics)`; `FILTER_RULES`. No OI field, no id
  field. `synthetic.bs_chain(S, r, q, sigma, taus, strikes, *, rel_spread=0.02, min_spread=0.0, noise=0.0,
  seed=DEFAULT_SEED, asof=SYNTHETIC_ASOF, underlying="SYN", multiplier=100.0)` (`sigma` scalar or callable
  `sigma(K, tau)`; F unset); `SYNTHETIC_ASOF = 2026-01-02T21:00`.
- **`dlab.vol.implied`.** `implied_vol(price, S, K, T, r, q=0.0, right="call", *, return_info=False, tol=1e-12,
  max_iter=100)` — **not R1** (a one-element input returns a Python float; G-IV1); ±inf in S, K, T raises, ±inf in
  price, r, q returns NaN with code `"nan_input"`; `REASON_CODES` (ok, low_vega, at_lower_bound, below_lower_bound,
  above_upper_bound, near_upper_bound, expired, nan_input, overflow, no_convergence); `info["vega"]` per 1.00 σ. `vol/
  __init__` exports `implied_vol`, `REASON_CODES` (no pin on `vol.__all__`).
- **Pricers.** `models.black_scholes.black76_price(F, K, T, r, sigma, right="call", greeks=False, *,
  higher_order=False)` (delta / gamma w.r.t. F; theta at fixed F; rho = −TV; epsilon None; model_id "black76");
  `greeks.bsm.price(S, K, T, r, sigma, q=0.0, right="call", greeks=False, *, order=1)`, `greeks.bsm.black76(F, K, T, r,
  sigma, right, greeks, *, order)`. `models.merton.price(S, K, T, r, sigma, q=0.0, right="call", lam=0.5, mu_j=-0.05,
  delta=0.15, greeks=False)` (K-vectorized only; **always pass lam, mu_j, delta**); `m_from_mu_j`, `mu_j_from_m`.
  `models.heston.price(S, K, T, r, q=0.0, right="call", kappa=2.0, theta=0.04, xi=0.4, rho=-0.7, v0=0.04, greeks=False,
  u_max=None, n_nodes=None, *, quad_tol=1e-12, max_nodes=2**18)` (K-vectorized only; measure "Q-model:heston",
  model_id "heston"; extras dv0, dtheta, dxi, drho, dkappa; diagnostics `sensitivity_units`, `feller_2kt_minus_xi2`,
  `feller_satisfied`, `kappa_minus_rho_xi`, `quad_converged`, `quad_error_estimate_by_strike`; **always pass all five
  parameters**: defaults apply silently) and `price_mc(S, K, T, r, q=0.0, right="call", kappa=2.0, theta=0.04, xi=0.4,
  rho=-0.7, v0=0.04, n_paths=40_000, n_steps=64, seed=DEFAULT_SEED)` (same silent defaults: always pass all five); private kernels `_log_cf_x(z, tau, kappa, theta, xi, rho, v0)`,
  `_int_var`, `_nodes`, `_split`, `_integrals(k, u, wu, T, p, cf_check=False)`, `_choose_umax(T, p, tol)`,
  `_cf_rate(T, p, u_max)`, `_head_levels(T, p)`, `_initial_edges(u_max, h_target, max_nodes, levels)`,
  `_adaptive(S, K, T, r, q, p, quad_tol, max_nodes)`, `_hard_tol`, `_screen`, `_bs_probs`, `_assemble`, `_value`,
  `_greeks`, `_feller(kappa, theta, xi)`, constants `_QUAD_TOL`, `_HARD_TOL`, `_MAX_NODES`, `_MAX_HEAD_DEFICIT = 300.0`,
  `_FELLER_RTOL = 1e-12`, `_UNITS` (B3 reuses, never edits). `models.monte_carlo` private helpers `_check_count`,
  `_strikes`, `_r1`, `_scalars` (imported by heston; unchanged).
- **`dlab.models.paths`.** `simulate_paths(S0, T, n_steps, n_paths, *, model="gbm", mu, sigma, lam=None, mu_j=None,
  delta=None, barrier=None, antithetic=False, seed=DEFAULT_SEED, measure="P", r=None, q=None, batch_size=None) ->
  SimulatedPaths`; `path_expectation(payoff, S0, T, n_steps, n_paths, *, model="gbm", mu, sigma, ..., discount=1.0,
  seed=DEFAULT_SEED, measure="P", r=None, q=None, batch_size=None) -> PathEstimate(mean, stderr, n_paths, n_samples,
  measure, ...)` (Chan merge; antithetic SE on pair averages); `PATH_MODELS = ("gbm", "abm", "merton")` (pinned);
  `STREAMS`; `DEFAULT_BATCH_CELLS = 2**22`.
- **`dlab.measures`.** `q_density_from_calls(K, call_prices, T, r, S=nan, q=0.0)` (output `"measure": "Q"`);
  `interpolate_total_variance(term, tau_target) -> float`; `log_contract_variance(otm_price, *, F, T, DF, measure,
  epsabs=1e-14, epsrel=1e-12) -> QuadratureVariance` (`measure` must be "Q", "Q-model-free" or "Q-model:<id>");
  `heston_p_to_q(kappa, theta, lam, xi=None)` / `heston_q_to_p(kappa_star, theta_star, lam)` (dicts; pinned; do not
  change); `mfiv_term_structure(...)`. `measures` imports `vol` / `greeks` / `data` / `exposure` / `models` only inside
  functions (pinned).
- **`dlab.diagnostics`.** `check_chain(S, strikes, taus, calls=None, puts=None, *, discount=None, r=None, carry=None,
  q=None, dividends=None, style="european", model_family="lognormal", call_bid=None, call_ask=None, put_bid=None,
  put_ask=None, call_stderr=None, put_stderr=None, european_calls=None, european_puts=None, policy=TolerancePolicy(),
  measure="traded") -> BoundsReport`; `TolerancePolicy(*, mode="model", model_rel_floor=1e-10, market_rel_floor=1e-06,
  spread_k=1.0, engine_rel_error=0.0, mc_alpha=0.01, warn_factor=10.0)`; `Finding(check_id, reference, expiry_index,
  strike_indices, magnitude, unit, tol_used, severity, style, detail)` (positive magnitudes); ids such as
  `"B10.call_convex"`, `"B11.call_slope"`.
- **`dlab.structures`.** `marks.VolMarks` (runtime-checkable: `name`, `__call__(K)`, `shifted(dv)`), `PerLegMarks(*,
  strikes, vols, interpolation="linear_logk", extrapolation=None, name="per_leg")`, `ShiftedMarks(base, dv)`,
  `CalibratedSurfaceAdapter` (stub raising NotImplementedError "Phase 7"; `marks.__all__` exact, pinned by
  `structures/test_marks.py::test_module_exports` and `infra/test_p4_imports.py`). `pricing.BSMarksPricer(spot, r, q, T,
  marks, leg_marks=EMPTY, name="bs_marks")` (measure "Q", vol_basis "bs_iv"; role r is priced at
  `leg_marks.get(r, marks)`; **no `strike_range` attribute**, so `solve_plug`'s P6 guard never fires for it), `HestonPricer(spot, r, q, T, kappa, theta,
  xi, rho, v0, name="heston")`, `variance_matched_sigma(sigma_atm, *, lam, mu_j, delta, eps=1e-8, allow_floor=False)`
  (raises when the floor binds), `implied_smile(pricer, strikes) -> SmileResult`. `roll.solve_plug(terms, pricer, *,
  bracket=DEFAULT_BRACKET, xtol=DEFAULT_XTOL, greeks=False, order=1, conventions=ConventionSet(), on_deep_leg="raise")
  -> RollResult`; `fixtures.TICKET_A`, `MOCK_MARKET`, `mock_skew`, `ticket_a_terms`. Structures hygiene bans `u_max` /
  `n_nodes` identifiers, RNG / seed parameters and `monte_carlo` imports; module-level imports from `dlab.attribution`
  are limited to `attribution.events`; `exposure` / `attribution` never import `structures`.
- **`dlab.attribution.revaluation`.** `shapley_core(value_of_subsets, factors) -> dict[str, ndarray]`,
  `stepwise_core(value_of_subsets, order) -> dict[str, ndarray]` (`value_of_subsets(masks)` receives the read-only
  (2^k, k) bool subset matrix in `itertools.product([False, True], repeat=k)` row order and returns (2^k, *batch));
  `MAX_CORE_FACTORS`. `attribution/__init__` import order pinned (`infra/test_p3_imports.py` `INIT_ORDER`).
- **`dlab.varswaps`.** `conventions` (`VAR_POINTS_PER_UNIT = 1e4`, `VOL_POINTS_PER_UNIT = 100.0`,
  `DEFAULT_ANNUALIZATION = 252`, `CAP_MULTIPLE = 2.5`, `to_var_points`, `from_var_points`, `to_vol_points`,
  `from_vol_points`); `mtm.CAP_REASON = "cap_requires_vol_of_vol_model (P7)"` (pinned in `varswaps/test_mtm.py` and
  `infra/test_p5_contract.py`); `varswaps.__all__`, the submodule order and the on-disk module list are pinned exactly
  (`infra/test_p5_imports.py`: `VARSWAPS_ORDER`, `VARSWAPS_EXPORTS`, `SUBMODULE_NAMES`); the unit-literal hygiene scan
  covers every `varswaps/*.py` except `conventions.py`; `varswaps` imports no `exposure` / `structures` (any level).
- **`dlab._util`.** `arrays.all_scalar`, `as_float_array(x, name)`, `to_output(x, scalar, *, shape)`, `finalize(res,
  scalar, *, shape, diagnostics_keys)`; `validate.check_right`, `check_style`, `check_lognormal_inputs(S, K, T, sigma,
  *, r, q)`, `check_finite_or_nan(**values)`, `central_bump(x, h, *, lower, upper) -> (up, dn, width)`;
  `rng.DEFAULT_SEED = 0`, `make_rng(seed) -> (Generator, info)` (`__all__` pinned); `compat.trapezoid`,
  `require_extra`. No `_util/optim.py` (VF16).
- **Tests.** `tests._helpers` (`BASE_SEED = 20261122`, `assert_close(actual, expected, *, atol, rtol, label)`,
  `bonferroni_z(n_tests, alpha)`, `assert_mc_within(estimate, stderr, truth, *, n_tests, alpha, abs_floor, label)`,
  `loglog_slope(h, err)`, `independent_seeds(n, base=BASE_SEED)`); `tests/oracles/heston_lewis.py`
  (`heston_cf_logfwd`, `bs_cf_logfwd`, `lewis_call_from_cf`, `heston_lewis_alpha`, `heston_call_lewis(S, K, tau, r, q,
  kappa, theta, xi, rho, v0, *, alpha=None, **quad_kw)`; calls only, ξ > 0, a scalar loop); `tests/_p5_oracle.py`
  (`bs`, `bs_delta`, `bs_gamma`, `bs_vega`, `bs_iv`, `black(F, K, T, DF, sigma, right)`, `merton_series(S, K, T, r,
  sigma, q, lam, mu_j, delta, right, *, kmax=None)`, `heston_lewis(S, K, T, r, q, kappa, theta, xi, rho, v0, right)`,
  `heston_expected_variance(T, kappa, theta, v0)`, `curve_df_loglinear(t, times, dfs)`).
- **Phase 6 (planned at P6; re-verify at G0).** `greeks.shadow.shadow_greeks(greeks, *, spot, beta, greeks_measure="Q",
  vol_basis="bs_iv")` (β float, array or `SpotVolBeta`); ERRATA GV-30. P7 consumes nothing else from Phase 6.
- **Environment** (re-measured at G0). `.venv`: Python 3.12.7, numpy 2.5.5, scipy 1.18.1, matplotlib 3.11.2, pytest
  9.2.0, hypothesis 6.170.17, pandas 2.3.3, and the P6 `[stats]` packages statsmodels 0.15.0, arch 9.0.0 (unused by
  P7); no mpmath. numpy-1.26 venv (`<scratch>/venv126`): numpy 1.26.4, scipy 1.11.4, `[test]` only
  (no matplotlib, pandas, hypothesis). scipy cross-version facts (CH-G5): `least_squares` `x_scale` default 1.0 (1.11.4)
  vs None (1.18.1, measured); no `callback` on 1.11.4; `qmc.LatinHypercube(rng=...)` raises TypeError on 1.11.4
  (`seed=Generator(0)` gives identical first rows (.8114, .3367, .2555, .5749, .9154) on both, for d = 5, n = 5;
  re-verified at G0). Both venvs have `least_squares(method="trf", bounds, x_scale="jac")`, `PchipInterpolator`,
  `CubicSpline(bc_type="natural")`, `quad` with infinite limits, `ndtri`, `gammaln`, `stats.ncx2`, `Generator.spawn`
  and `np.busday_offset` (G0, `w0_scipy_api.py`).
- **Pinned — do not break (targeted lead edits only, §13.1):** `pricing/test_heston_quadrature.py::
  test_non_scalar_inputs_other_than_strike_raise`; `pricing/test_merton_mc.py` scalar-only rule;
  `infra/test_result_schema.py` (`VEGA_KINDS`); `infra/test_p5_imports.py` (`dlab.models.__all__` exact, models on-disk
  list, `VARSWAPS_ORDER` / `VARSWAPS_EXPORTS` / `SUBMODULE_NAMES` / `VIZ_P5_EXPORTS`, the paths / measures /
  diagnostics / varswaps import graph); `infra/test_p4_imports.py` (structures `INIT_ORDER`, on-disk list, `EXPORTS`,
  import graph); `infra/test_p3_imports.py` (attribution `INIT_ORDER`); `structures/test_marks.py::
  test_calibrated_surface_adapter_is_a_stub` and `::test_module_exports`; `catalog/test_bug_catalog.py::
  test_bug_15_calibration_in_iv_space` (skip); `vol/test_implied_vol.py` one-element rule and
  `infra/test_validate_inf.py` (implied_vol D-inf); `diagnostics/test_check_model.py::test_mc_long_maturity_defect`
  (MS-31); `varswaps/test_mtm.py` and `infra/test_p5_contract.py` (`CAP_REASON`); `attribution/test_result.py`,
  `structures/test_definitions.py`, `structures/test_scenarios.py` (`sticky_delta` refused); `infra/test_repo_hygiene.py`
  facade list; `tests/test_models_and_statarb.py::test_heston_cf_vs_full_truncation_mc` (kept as is); the Phase 6
  `infra/test_p6_*` files (the lead re-reads the `dlab.__all__` tail rule at G0).

---

## 1. Lead wave 0 (gate G0)

### 1.1 Branch, environment, CI
- Branch `spec-integration/phase-7` from the Phase 6 close-out commit. Re-verify §0.6 read-only on that commit and
  patch this file before builders start.
- No new extras, no new CI leg, no new pytest marker (P7 uses `replication`, `invariant`, `crossval`, `slow`,
  `performance`). Record the `.venv` and numpy-1.26 baselines (passed / skipped) at G0.
- Verify on both venvs that the scipy APIs P7 relies on exist: `optimize.least_squares` (`method="trf"`, `bounds`,
  `x_scale`), `interpolate.PchipInterpolator` / `CubicSpline(bc_type="natural")`,
  `integrate.quad` (infinite limits), `special.ndtri`, `special.gammaln`, `stats.ncx2` (oracle only),
  `np.random.Generator.spawn` (numpy ≥ 1.25), `np.busday_offset` (box fixtures). (`loss="soft_l1"` is not used in P7.)

### 1.2 New packages, stubs and test packages (lead)
- `src/dlab/calibration/__init__.py` and `src/dlab/rates/__init__.py`: docstring and `__all__ = []` only (imports at
  G10). New packages have no on-disk pin.
- **`varswaps/convexity.py` stub (G0; keeps `tests/infra` green from G0 to G10).** `infra/test_p5_imports.py::
  test_package_init_imports_its_submodules_in_contract_order` asserts `sorted(VARSWAPS_ORDER)` equals the
  `varswaps/*.py` files on disk, so a `convexity.py` that appeared before a pin edit would turn it red for every
  builder. At G0 the lead: creates `varswaps/convexity.py` (docstring "Phase 7 B9 stub"; `__all__ = ()`; no imports
  beyond `__future__`); appends `"convexity"` to `VARSWAPS_ORDER` and `SUBMODULE_NAMES` in `infra/test_p5_imports.py`;
  imports it in `varswaps/__init__.py` after `jumps` (no names exported yet; `VARSWAPS_EXPORTS` unchanged until G10).
  B9 owns `convexity.py` from then on.
- No new `models/` or `structures/` module is created (both have on-disk pins): Heston work is appended to
  `models/heston.py`, the control variates to `models/paths.py`, the adapter is a body in `structures/marks.py`.
  `attribution/recalibration.py` has no on-disk pin (the P3 pin checks only the `__init__` import order); the lead
  adds its import and the `INIT_ORDER` entry together at G10.
- Test packages, each with an `__init__.py` before any builder writes a test: `tests/calibration/`, `tests/rates/`,
  `tests/heston/` (`tests/vol`, `tests/paths`, `tests/varswaps`, `tests/attribution`, `tests/structures`,
  `tests/viz`, `tests/catalog`, `tests/infra` exist).

### 1.3 Hygiene scans (lead)
Tokenize-based (reuse `tests/infra/test_repo_hygiene._code_only` to drop comments and strings):
- `tests/vol/test_vol_p7_hygiene.py` (scans `vol/surface.py`, `vol/sabr.py`), `tests/calibration/
  test_calibration_hygiene.py` (`calibration/*.py`), `tests/rates/test_rates_hygiene.py` (`rates/*.py`),
  `tests/attribution/test_recalibration_hygiene.py` (`attribution/recalibration.py`): no NUMBER token equal to 365,
  360, 252, 1e4 or 10000 (signature defaults included); no `*100`, `* 100`, `*0.01`, `* 0.01`, `/365`, `/252`, `/360`
  token sequences (`calibration/least_squares.py` is exempt for its one named constant `VOL_POINTS`); no identifiers
  `gamma_usd`, `nansum`, `nanmean`; no module-level `matplotlib` / `pandas`; never `statsmodels` / `arch` / `mpmath`.
- Import-graph rules (module level unless stated): `vol/surface.py` imports no `dlab.calibration`, `dlab.structures`,
  `dlab.attribution`, `dlab.exposure` (any level) and imports `dlab.diagnostics`, `dlab.measures`, `dlab.greeks` only
  inside functions; `vol/sabr.py` imports `dlab.calibration` only inside `fit_smile`; `calibration/*` imports no
  `dlab.structures`, `dlab.attribution`, `dlab.exposure`, `dlab.viz` **at any level** (function bodies included; FT3); `rates/*` imports no `dlab.models`,
  `dlab.calibration`, `dlab.structures`; `attribution/recalibration.py` imports no `dlab.structures` (P4 no-cycle pin)
  and imports `dlab.models.heston` only inside functions; `structures/marks.py` gains no module-level import;
  `models/paths.py` keeps the V1 bans (any level).
- **Vacuity.** The scanned modules do not exist until their builders land them; each hygiene file's "files exist and
  the scan is not vacuous" check **skips with the reason "G10: <module> not landed yet"** until G10, when the lead
  deletes the skip.

### 1.4 `src/dlab/tests/_p7_oracle/` (lead; a package with one module per domain) and its self-tests
The independent golden source. It never imports `dlab` (except `dlab.tests.oracles.heston_lewis`,
`dlab.tests._p5_oracle` and `dlab.tests._helpers`). One module per domain, each with its own **sub-gate**, self-test
file and AST no-dlab scan:

| module | sub-gate | unblocks | self-test |
|---|---|---|---|
| `_p7_oracle/surface.py` | **G0-surface** | B1 | `infra/test_p7_oracle_surface.py` |
| `_p7_oracle/calib.py` | **G0-calib** | B2, B4 | `infra/test_p7_oracle_calib.py` |
| `_p7_oracle/heston.py` | **G0-heston** | B3, B6 (and B4's Heston data) | `infra/test_p7_oracle_heston.py` |
| `_p7_oracle/sabr.py` | **G0-sabr** | B5 | `infra/test_p7_oracle_sabr.py` |
| `_p7_oracle/rates.py` | **G0-rates** | B7 | `infra/test_p7_oracle_rates.py` |
| `_p7_oracle/varswap.py` | **G0-volswap** | B9 | `infra/test_p7_oracle_volswap.py` |
| `_p7_oracle/mc.py` | **G0-mc** | B8 | `infra/test_p7_oracle_mc.py` |

G0 proper (branch, stubs, packages, hygiene, ERRATA, runbook) comes first. The lead then lands the sub-gates in the
order heston → calib → surface → sabr → rates → mc → volswap, so the wave-1a API gates are never blocked. Before its
domain module lands, a builder may write API skeletons and test scaffolds naming the agreed oracle functions but may
not assert goldens. **Additions during the waves** go through a proposal file `<scratch>/p7_oracle_proposals/
<builder>_<domain>.py` (numpy / scipy only); the lead merges it into the domain module with a self-test row within the
same wave and records the merge in the runbook. Builders never edit `_p7_oracle/`. Port from the reader scripts
(Appendix B):
- **surface** (`surface_calib/common.py`, `probe1_fwd_iv.py`, `probe1b.py`, `probe2_interp_arb.py`, `probe2b.py`,
  `probe7_roundtrip_iv.py`, `probe9_rho0_sym.py`): Black-76 / BS, a vectorized bisection IV, the forward-space mapping,
  OLS / WLS / known-DF parity fits, the SF-G2 / SF-G3 chain generators, raw SVI with analytic w′, w″, Durrleman g and the
  BS-price FD density, scipy PCHIP / natural-cubic interpolants of w(k) with the dense check, the calendar check, Lee
  slopes, the GV-30 rules.
- **calib** (`common.py`, `probe3_merton_calib.py`, `probe3c_bug15.py`, `probe4_heston_ident.py`, `probe4b_heston_se.py`,
  `probe5_lhs_api.py`, `probe5b_lsq_versions.py`, `probe8_slice_reduced.py`, `probe10_dlab_heston_rt.py` without its
  dlab part; `sabr_merton/merton_ref.py`, `probe7_merton_fit.py`, `probe8_bug15.py`, `probe8b_se.py`,
  `probe10_merton_smile.py`, `probe11_flat.py`): the hand LHS (the CH4 algorithm), a reference IV-space LS fit over
  oracle pricers, classical / sandwich SEs (HC0 on the weighted residual r, CH5), the column-normalized Jacobian
  diagnostics, quote-set builders priced by the
  oracle (Merton series, vectorized Lewis Heston), the bug-#15 designs (seeded and sandwich), the Merton smile
  concavity table.
- **heston** (`heston/hlib.py`, `g1_selfcheck_fj.py`, `g2_vega.py`, `g3_recal.py`, `g3b_goldens.py`, `g4_lib.py`,
  `g4b_slice3.py`, `g5_vectorize.py`, `g6_mc.py`, `g8_dlab_longT_table1.py` without its dlab part, `g9_misc.py`,
  `g10_trap.py`, `g11_calib_taylor.py`): the closed-form CF (with the ODE self-check), the original-paper CF (negative
  control), a composite-GL Lewis pricer (vectorized over K), FJ by closed form and by Λ minimization, ξ = 0 closed forms,
  the FD four-way vega set at the HE-G5 point, the time-scaling and ρ_r + ε identities, CIR moments of ∫v, the
  recalibration goldens and Taylor residual ladders, Eq. 27 and the parametric VRP, the conditional MC reference loop
  (with the Brownian-coupled n / 2n step-bias difference, HE9).
- **sabr** (`sabr_merton/sabr_ref.py`, `probe1_formula.py`, `probe2_exact_beta1.py`, `probe2b_otm.py`,
  `probe3_density.py`, `probe3b_cross.py`, `probe4_risks.py`, `probe5_fit.py`, `probe9_cubic_edge.py`,
  `probe12_misc.py`, `probe13_naive.py`): numpy Hagan with the stable z/x, a 60-digit `Decimal` Hagan, the cubic and the
  branch rule, Black-76, complex-step Greeks **through the series branch** (SB3), the BL density, the backbone OLS, the
  Romano-Touzi mixing MC for β = 1, the brentq root of the FD density (SB-G11 K*), the SB-G13 / SB-G14 fits with the
  stated strikes, weights and SE kind (`critic/r3_sabr.py`). **Do not port `probe9_cubic_edge.py` part (d)'s gamma** (complex-step Δ through
  the log1p branch at |z| ≈ 2.5e-4; 9.6e-7 relative error, Appendix C F6): the SB-G8 gamma comes from the 60-digit
  `Decimal` Hagan by a central second difference of the price (h_F = 1e-5·F, converged to 12 digits).
- **rates** (`box_volswap_cv/g_box.py`, `g_box2.py`): box payoff and rates, conventions, the leg assembly, the HP-10 /
  HP-29 tables, the cash-flow τ cases (T+0 / T+1 premium, weekend; BX-G3), log-linear curves, the theo basis (spot and
  forward-starting), a reference waterfall, CRR-4000 American legs.
- **mc** (`g_mccv.py`): the per-path loop Δ / Γ control variates, the MS-05 table helper, regression βs **with their OLS
  SEs**, the SE ladder.
- **varswap** (`g_volswap.py`, `g_volswap2.py`, `g_volswap3.py`, `g_cap.py`; the Lewis ATM from `heston/hlib.py`): the
  cancellation-free CIR transform with two quadrature splittings, moments for any v0, exact K_vol and Brockhaus-Long,
  the χ floor, the Bromwich capped expectation, an exact-CIR (noncentral χ²) simulation with Simpson ∫v.
- Constants: every golden of Appendix A with its provenance and ERRATA ids, **stored by recomputation**: tests compare
  against values the oracle computes inside the test, never against this contract's printed digits (documentation).
  A stored constant compared across venvs uses at least rtol 1e-11.

Self-tests (`infra/test_p7_oracle_<domain>.py`; non-slow ≤ 5 s each):

| check | tolerance |
|---|---|
| forward-space bisection IV vs a scalar brentq on 200 random cells (SF-G1 design) | atol 1e-13 |
| Durrleman g of raw SVI: analytic vs central-difference w′, w″ on the SF-G5 grid; min g −0.032864 at k 0.8793 | atol 1e-9; atol 1e-5 |
| hand LHS: one point per stratum per dimension; seed 0 reproducible; matches the CH4 algorithm text | exact (atol 0 on the strata, 1e-15 on values) |
| Merton series (own) vs `_p5_oracle.merton_series` on the Set A strikes | rtol 1e-12 |
| vectorized Lewis Heston vs `oracles.heston_lewis.heston_call_lewis` at the HE-G2 point (K 70..130) | 1e-11·S (measured 9.06e-14) |
| closed-form CF vs the Riccati ODE (solve_ivp DOP853, rtol 1e-12) at τ .5 / 10 / 30 and five complex z | rtol 1e-9 |
| FJ σ∞ closed form vs −8 min Λ(p) | rtol 1e-10 |
| CIR Var(∫v) closed form vs the double integral; E[∫v] vs −d ln L/ds at 0 | rtol 1e-12; rtol 1e-9 |
| Hagan numpy vs 60-digit Decimal on a strike grid, \|ρ\| ≤ 0.999 | rtol 1e-12 (measured 3.2e-13) |
| complex-step SABR Δ_α vs central differences (h_F = 1e-4·F) at S1 K 80 / 100 / 120 | rtol 1e-7 |
| box round trip off a flat curve (BX-G4) | atol 1e-13 on the rate |
| CIR transform: naive vs cancellation-free form at ξ ≥ 0.4; two splittings of E√X | rtol 1e-9; 3e-12 relative |
| MC loop CVs: E[cv1], E[cv2] within z_B over 10 cells at 20k paths | z ≤ z_B(10, .01) |
| the oracle never imports `dlab` beyond the listed modules (AST scan) | exact |

### 1.5 ERRATA §0.4 entries and counts; `docs/runbooks/phase7_data_gated.md` [N]
The lead re-runs every §0.4 number with `_p7_oracle` before writing it (the Phase 5 / 6 rule). The runbook has
sections: (1) real-chain surfaces and calibration (first data request: SPX / SPY EOD chain with bid / ask; the
American-chain refusal for SPY; quote-timestamp synchronization is not handled, only `asof`); (2) box feeds (quoted
spread book, complex order book, box index, dealer runs) and the `BoxQuote` file-loader shape; (3) Treasury CMT /
OIS / SOFR curve loaders and the HP-15 rule (literature magnitudes and the box-vs-curve sign are never test targets);
(4) Hagan (2002) market-fit figures and the ν / ρ term-structure sanity check (proprietary data); (5) the ERRATA id map
published at G0; (6) the G0 §0.6 re-verification record; (7) the `_p7_oracle` proposal merges; (8) **persistence schema
draft for owner review** (HP §8 Phase 2 deliverable): the `calib_params` and `box_rates` row layouts derived from
`CalibrationResult.to_record()` / `BoxRatePoint.to_record()` (columns, types, the mandatory `measure` column, `asof`,
`snapshot_id`, both box settlement instants), written at G10 from the landed records. Each data section names
the skipped test that becomes live when data arrives (skip reasons start with "data-gated").

---

## 2. `dlab.vol.surface` (B1; gates G1a, G1)
Sources: SPEC_heston_pq_box_rates §5 (`vol/surface.py`), §6 A3; SPEC_DERIVATIVES_LAB §3.9 (wing-arbitrage guard);
catalog HP.C06; IMPLEMENTATION_PLAN §2.2, §2.4, §4 Phase 7, §7; P6 contract §14 (skew-implied β; smile surfaces);
P5 deferral (smile interpolation for the quadrature cross-check, TR-P5-06); conventions §1, §4, §5; ERRATA HP-09,
HP-31, VS-18, VS-23, ME-15, MS-12, BS-10, DO-20, DO-28, GV-15, GV-30. Gate G1a needs G0-surface.

### 2.1 API
```python
# vol/surface.py
INTERPOLATIONS = ("pchip", "cubic", "linear"); EXTRAPOLATIONS = (None, "flat")
FORWARD_SOURCES = ("parity", "snapshot"); PARITY_WEIGHTINGS = ("ols", "wls_spread"); DISCOUNT_SOURCES = ("snapshot", "parity", "curve")
WEIGHT_KINDS = ("vega", "unit", "spread"); ARBITRAGE_POLICIES = ("flag", "raise")
SLICE_STATUS = ("ok", "no_quotes", "forward_unavailable", "too_few_nodes")
NON_NODE_CODES = ("below_lower_bound", "above_upper_bound", "near_upper_bound", "at_lower_bound", "no_convergence",
                  "expired", "nan_input", "overflow")
SMILE_DYNAMICS = ("sticky_strike", "sticky_moneyness", "sticky_local_vol")
FLAT_WING_LABEL = "Q-model:flat_wing"; MIN_NODES_DEFAULT = 3; CHECK_POINTS_DEFAULT = 401

def build_surface(snapshot, *, forward="parity", discount="snapshot", parity_weighting="ols", filters=None,
                  weights="vega", interpolation="pchip", extrapolation=None, time_extrapolation=None,
                  arbitrage="flag", allow_american=False, min_nodes=MIN_NODES_DEFAULT,
                  check_points=CHECK_POINTS_DEFAULT, snapshot_id=None, discount_measure=None) -> VolSurface
#   normative order SF2; filters None -> snapshot.filter_quotes() defaults, else a mapping of its keywords (unknown key
#   raises naming filters); forward per SF3 (a float only for a single-expiry snapshot); discount "snapshot" | "parity" |
#   a core.curves.DiscountCurve (SF3; discount_measure labels its DF, default "Q"); snapshot_id None ->
#   snapshot_content_id(snapshot)

def snapshot_content_id(snapshot) -> str          # "sha256:" + 16 hex digits (CH9 canonical bytes); order-sensitive

@dataclass(frozen=True, kw_only=True, eq=False)
class SurfaceSlice:
    tau: float; status: str                       # SLICE_STATUS
    F: float; DF: float; forward_source: str; discount_source: str
    parity: Mapping[str, Any]                     # F, DF, se_F, n_pairs, resid_sd, r_implied, status, method
    K: np.ndarray; k: np.ndarray; iv: np.ndarray; w: np.ndarray; vega: np.ndarray; weight: np.ndarray
    iv_half_spread: np.ndarray; right: np.ndarray; code: np.ndarray; row: np.ndarray; use_in_fit: np.ndarray
    interpolation: str; k_range: tuple[float, float]
    measures: Mapping[str, tuple[str, ...]]; units: Mapping[str, str]
    diagnostics: Mapping[str, Any]                # filter counts, IV code counts, n_no_otm_quote, n_itm_leg_unused, n_in
    def w_at(self, k, *, derivative=0) -> float | np.ndarray      # the slice interpolant (or its 1st / 2nd derivative),
                                                                  # R1; SF6 extrapolation rule

@dataclass(frozen=True, kw_only=True, eq=False)
class VolSurface:
    asof: np.datetime64; underlying: str; S: float; snapshot_id: str
    slices: tuple[SurfaceSlice, ...]              # every expiry, sorted by tau (failed ones keep their status)
    interpolation: str; extrapolation: str | None; time_extrapolation: str | None; weights: str
    arbitrage: ArbitrageReport; flags: tuple[str, ...]
    measures: Mapping[str, tuple[str, ...]]; model_id: str; units: Mapping[str, str]; diagnostics: Mapping[str, Any]
    taus: np.ndarray                              # the "ok" slices' tau (read-only)
    def slice_at(self, tau) -> SurfaceSlice       # exact tau (1e-12 relative), else ValueError naming tau
    def iv(self, K, tau, *, return_info=False)    # SF9 (R1)
    def total_variance(self, k, tau)              # SF7 / SF9 (R1)
    def forward(self, tau); def discount_factor(self, tau)      # R1; log-linear between slices (SF7)
    def strike_range(self, tau) -> tuple[float, float]          # [K_min, K_max] queryable without extrapolation
    def otm_price(self, tau) -> OTMPrice                        # SF11

@dataclass(frozen=True, kw_only=True, eq=False)
class ArbitrageFinding:
    check: str                                    # "node:<check_id>" | "butterfly_durrleman" | "butterfly_price" | "calendar" | "lee"
    slices: tuple[int, ...]; k: float; magnitude: float; tol: float; detail: str
@dataclass(frozen=True, kw_only=True, eq=False)
class ArbitrageReport:
    findings: tuple[ArbitrageFinding, ...]; checks_run: tuple[str, ...]; passed: bool; policy: str
    min_g: Mapping[int, float]; measures: Mapping[str, tuple[str, ...]]; diagnostics: Mapping[str, Any]
class SurfaceArbitrageError(ValueError): ...      # .report: ArbitrageReport

@dataclass(frozen=True, kw_only=True, eq=False)
class OTMPrice:                                   # callable: K -> PV OTM Black-76 price (R1); SF11
    tau: float; F: float; DF: float; measure: str
@dataclass(frozen=True, kw_only=True, eq=False)
class SkewBeta:
    rule: str; tau: float; K: float; k: float; skew: float; beta: float
    measures: Mapping[str, tuple[str, ...]]; units: Mapping[str, str]

def durrleman_g(k, w, dw, d2w)                    # R1 kernel; w > 0 required (w <= 0 -> NaN)
def lee_slope_ok(slope)                           # R1 kernel: slope <= 2 (bool / bool array)
def smile_dynamics_beta(skew, rule)               # R1 kernel (SF10); rule required
def skew_spot_vol_beta(surface, tau, *, rule, K=None) -> SkewBeta
```
Rules. `build_surface` follows SF2–SF8. Node accounting is exact: every input row is counted once as a node or under
one exclusion reason (`filtered:<rule>` (first removing rule), `itm_leg_unused`, `no_otm_quote`, `code:<iv code>`,
`slice_<status>`), so n_in = n_nodes + Σ exclusions. `iv` / `total_variance` validate their inputs per SF9; query τ
between slices uses SF7; F(τ) and DF(τ) use SF7's log-linear rule; queries on a failed slice's τ raise ValueError
naming `tau` with the slice status. The time interpolation is implemented in this module with the formula of
`measures.interpolate_total_variance` (that function takes an `MFIVTermStructure`, so it is not called). The OTM price
callable uses `greeks.bsm.black76` imported inside the call.

### 2.2 Acceptance (tests/vol/: test_surface_build.py, test_surface_forward.py, test_surface_iv.py, test_surface_interp.py, test_surface_arbitrage.py, test_surface_time.py, test_surface_beta.py, test_surface_otm_price.py, test_surface_labels.py, test_surface_input_policy.py, test_surface_perf.py)
Chains are built with `data.synthetic.bs_chain` (a P2 API, not the code under test; a callable σ(K, τ) gives the
smile), or from `_p7_oracle` model prices (Heston Lewis) packed into an `OptionChainSnapshot`.

| check | content | tolerance |
|---|---|---|
| SF-G1 forward-space IV mapping | 4000 random cells (rng seed 7; F = 100·e^{U(−.1, .1)}, T ∈ {1/365, 7/365, .1, .5, 1, 3}, DF = e^{−U(−.02, .08)T}, σ ~ U(.05, 1.2), \|k\| ≤ 3σ√T, OTM leg) through the SF4 inversion: every code `"ok"`, σ recovered (measured 1.45e-14; oracle bisection 1.87e-14). The ITM leg agrees only to 6.7e-13 (documented reason for the OTM default) | atol 1e-12 |
| SF-G2 smile round trip (HP.C06) | σ(k, τ) = 0.2 − 0.3k/(1 + 2τ) + 0.5k², S 100, r 4%, q 1.5%, τ ∈ {7/365, 30/365, .25, 1, 3}, 41 strikes rounded to cents over ±3·0.2√τ in k, `bs_chain(..., rel_spread=0.02, noise=0)`, F from the OLS parity fit: node IV = generating σ (measured 3.9e-15 with curve DF, 3.7e-15 with parity DF); \|F_par/F − 1\| (2.2e-16) | atol 1e-12; rtol 1e-12 |
| accounting and statuses | n_in = n_nodes + Σ exclusions on a chain with injected missing, crossed, zero-bid and no-OTM rows; a one-node expiry has status `"too_few_nodes"` and node arrays of shape (1,); a one-pair expiry has `"forward_unavailable"` (parity `insufficient_pairs`) and NaN, never a fallback forward; the sweep never raises | exact |
| SF-G3 parity weighting (HP-31) | S 100, r 4%, q 1.5%, T .5, strikes 60..140 step 2.5, σ = 0.2 − 0.25 ln(K/F) + 0.4 ln²(K/F), full spread max(.05, 4% of price), uniform noise within the half spread: rmse_F(WLS) < 0.8·rmse_F(OLS) over seeds 1000..1399 (measured 0.0330 vs 0.0524), `slow` if > 5 s with a non-slow 50-seed version at < 0.9 | as stated |
| forward / discount routes | `forward="snapshot"` uses `snapshot.forward()`; a float on a multi-expiry snapshot raises naming forward; `discount="parity"` returns the fit DF; `discount=DiscountCurve.flat(r)` gives DF = e^{−rτ}, `discount_source` "curve" and the `discount_measure` label (wiring); rows of one expiry with different r raise naming r; American raises naming style, `allow_american=True` sets the flag | exact; rtol 1e-15 |
| node battery on the slice F / DF (SF8 a) | a `bs_chain` snapshot whose rows carry r, q inconsistent with the quotes (quotes priced at r 4%, q 1.5%; the snapshot rebuilt with r 2%, q 0%): with `forward="parity", discount="parity"` the node battery reports no parity / bound finding (it runs at the slice DF and q_τ), while the same `check_chain` call at the snapshot r, q (oracle-side negative control) does | exact |
| snapshot id (CH9) | equal snapshots hash equal, including NaN bids produced as `np.nan` and as `0.0/0.0` (negative-sign NaN) and −0.0 vs 0.0; changing r, q, F, mid, style or multiplier of one row changes the id; asof given at second vs microsecond unit hashes equal | exact |
| low vega and half spread | a deep-OTM node with code `"low_vega"` is kept with `use_in_fit=False`; iv_half_spread = (ask − bid)/(2·vega) (oracle) | rtol 1e-12 |
| SF-G8 ρ = 0 symmetry (HP-03, HP-25) | Heston κ 2, θ = v0 .01, ξ .4, ρ 0, T .5, r = q = 0 (oracle Lewis prices at K = F·e^{±k}): \|iv(k) − iv(−k)\| at k = .05 / .1 / .2; iv = 0.094967665221 / 0.108150222482 / 0.133368832302 | 1e-10; atol 1e-9 |
| SF-G6 interpolants (DO-20) | Heston κ 1.5, θ .04, ξ .8, ρ −.7, v0 .03; S 100, r 3%, q 1%, T .25; 9 nodes k = linspace(−.35, .25, 9) (oracle prices): `"linear"` has `butterfly_price` findings at the first three interior nodes (k = −.275, −.2, −.125; min d²C/dK² −0.150) and max IV error 0.745 vol pts vs the true smile on a 4001-point grid; `"pchip"` (0.522 vol pts, min density +7.06e-5) and `"cubic"` (0.146 vol pts, +7.45e-5) have no butterfly finding. The printed second-difference magnitudes depend on the difference grid (the linear interpolant's node kinks are Dirac-like: −0.0057 on a 401-point k grid; pchip / cubic minima +7.46e-5 / +7.86e-5 there) and are documentation only | signs exact; IV errors ≤ 1.5× measured |
| nodes and extrapolation | node values reproduced; a query outside [K_min, K_max] with `extrapolation=None` raises ValueError naming K and the range; `"flat"` returns the edge IV with info measure `"Q-model:flat_wing"` | rtol 1e-15; exact |
| SF-G5 Durrleman (Gatheral-Jacquier 2014 raw SVI a −0.0410, b 0.1331, ρ 0.3060, m 0.3586, σ 0.4153, τ 1; parameters quoted from memory, the test is self-validating) | `durrleman_g` on analytic w, w′, w″: min g = −0.032864 at k = 0.8793; g < 0 exactly on [0.6425, 1.2569] (grid 1e-4); the strike-space Durrleman density g/(K√(2πw))·e^{−d₋²/2} (F = 1, K = e^k) at k 0.8793 (−4.828657e-5) equals the oracle's undiscounted BS-price second difference ∂²C/∂K² (−4.828654e-5 at h = 1e-4·K). The log-moneyness density g/√(2πw)·e^{−d₋²/2}, without 1/K, is −1.163326e-4: compare like with like (Appendix C F5). Surface level: a chain from that SVI (81 strikes, k ∈ [−1, 2], `"cubic"`) has `butterfly_durrleman` findings only inside k ∈ [0.55, 1.35] and at least one inside [0.7, 1.2] | atol 1e-5; ends ±2e-4; rtol 1e-5; exact |
| SF-G7 calendar | two expiries at the same k: σ .30 at τ .25 and .14 at τ 1 (w .0225 > .0196) → a `"calendar"` finding; equal IVs (w increasing) → none; `arbitrage="raise"` raises `SurfaceArbitrageError` carrying the report | exact |
| Lee | `lee_slope_ok`: SVI wing slopes b(1 ± ρ) = 0.1738 / 0.0924 pass; 2.5 fails; the flat wing's slope is 0 | exact |
| node battery wiring | a butterfly injected at a node (+3% of the middle call) yields a `"node:B10.call_convex"` finding; a clean BS chain yields none | exact |
| SF-G4 time interpolation | σ .25 at τ .25 and .20 at τ 1.0, same k, queried at τ .5: w = 0.02375, σ = 0.2179449472; F(τ) and DF(τ) log-linear between slices; a τ within 1e-12 of a slice snaps; τ outside raises naming tau; `time_extrapolation="flat"` gives the constant-IV rule with the flat-wing label | rtol 1e-12; exact |
| SF-G9 smile dynamics (GV-30) | `smile_dynamics_beta(-0.088, rule)` → 0 / +0.088 / −0.088; `skew_spot_vol_beta` on a chain from `LogMoneynessSkew(atm=.16, slope=.55)` (σ = .16 − .088·ln(K/F), τ .5, 41 strikes over ±20%): skew −0.088 at F, β per rule; a missing `rule` raises naming rule | rtol 1e-12; skew rtol 2e-3 |
| OTM price (TR-P5-06) | flat BS chain (σ .2, τ .5, 41 strikes over ±4 sd), `extrapolation="flat"`: `measures.log_contract_variance(surface.otm_price(.5), F=..., T=.5, DF=..., measure="Q-model:flat_wing")` = σ²; `extrapolation=None` raises naming extrapolation | rtol 1e-9 |
| labels | every `measures` tuple validates; info measures per SF9; model_id `"vol_surface:pchip"`; result types immutable (writes raise) | exact |
| input policy | R1 (0-d → float; (1,) stays (1,); 2-D broadcast); ±inf raises naming K / tau / k; NaN → NaN; K ≤ 0 / τ ≤ 0 raise; unknown interpolation / weights / forward / arbitrage values raise naming the argument; `"spread"` weights without spreads raise naming weights | exact |
| performance (`performance`) | 5 expiries × 11 strikes (both rights) build < 0.5 s (IV inversion ≈ 2 µs/option) | generous guard |

---

## 3. `dlab.calibration.least_squares` harness and `calibration.synthetic` (B2; gates G2a, G2)
Sources: SPEC_DERIVATIVES_LAB §3.7, §5, §6.9, §10 risk 4; SPEC_heston_pq_box_rates §6 A4 (harness parts), §1.3, §10;
catalog MS.C28, HP.C07 (harness parts); IMPLEMENTATION_PLAN §4 Phase 7 bullet 1, §7; conventions §5, §7; owner
decision R3; ERRATA MS-33, MS-34, HP-30, HP-33. Gate G2a needs G0-calib; `QuoteSet.from_surface` needs G1a.

### 3.1 API
```python
# calibration/least_squares.py
SPACES = ("iv", "vega_scaled_price", "price"); SCOPES = ("per_slice", "joint")
SE_KINDS = ("auto", "classical", "sandwich"); LOSSES = ("linear",)          # soft_l1 deferred (CH3)
RESULT_STATUS = ("converged", "not_converged", "all_starts_failed", "insufficient_quotes")
PENALTY_IV = 1.0; COND_WARN = 1e2; CORR_FLAG = 0.95; DEFAULT_N_STARTS = 5; VOL_POINTS = 100.0
class IdentifiabilityWarning(UserWarning): ...

@dataclass(frozen=True, kw_only=True, eq=False)
class QuoteSet:
    tau: np.ndarray; K: np.ndarray; F: np.ndarray; DF: np.ndarray; right: np.ndarray; iv: np.ndarray
    vega: np.ndarray; weight: np.ndarray; iv_half_spread: np.ndarray; slice_id: np.ndarray   # (n,)
    taus: np.ndarray; S: float; asof: np.datetime64 | None; underlying: str | None; snapshot_id: str | None
    weights_kind: str; measures: Mapping[str, tuple[str, ...]]; units: Mapping[str, str]; diagnostics: Mapping[str, Any]
    n: int; n_slices: int
    @classmethod
    def from_surface(cls, surface, *, include_low_vega=False, taus=None) -> QuoteSet   # "ok" slices, nodes with use_in_fit
    @classmethod
    def from_arrays(cls, *, tau, K, F, DF, right, iv, S, weights="vega", iv_half_spread=None, asof=None,
                    underlying=None, snapshot_id=None) -> QuoteSet     # one F, DF per distinct tau (else ValueError)
    def select(self, slice_ids) -> QuoteSet

@dataclass(frozen=True, kw_only=True)
class ModelSpec:
    model_id: str; param_names: tuple[str, ...]; bounds: Mapping[str, tuple[float, float]]
    price_slice: Callable[..., np.ndarray] | None = None   # (params: Mapping[str, float], *, tau, K, F, DF, right, S) -> PV prices
    iv_slice: Callable[..., np.ndarray] | None = None      # (params, *, tau, K, F, DF, S) -> Black vols; exactly one of the two
    seed: Callable[[QuoteSet], Mapping[str, float]] | None = None
    check: Callable[[Mapping[str, float]], Mapping[str, Any]] | None = None   # diagnostics at the solution ("warnings", flags)
    log_scale: tuple[str, ...] = ()

@dataclass(frozen=True, kw_only=True, eq=False)
class CalibrationProblem:
    quotes: QuoteSet; model: ModelSpec; bounds: Mapping[str, tuple[float, float]] | None = None   # None -> model.bounds
    fixed: Mapping[str, float] = EMPTY; space: str = "iv"; loss: str = "linear"

def calibrate(problem, *, scope="per_slice", x0=None, n_starts=DEFAULT_N_STARTS, seed=DEFAULT_SEED, warm_start=None,
              se="auto", ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=None) -> CalibrationResult | SliceFits
#   scope "joint" -> CalibrationResult; "per_slice" -> SliceFits (child seeds make_rng(seed) -> spawn(n_slices), recorded);
#   x0: mapping of free parameters; warm_start: CalibrationResult (joint), SliceFits (per slice) or a fit object with
#   .result (CH10); the model seed start runs only when neither x0 nor warm_start is given (CH4)
def latin_hypercube(n, lb, ub, *, seed=DEFAULT_SEED, log_scale=None) -> tuple[np.ndarray, dict]   # CH4 algorithm
def identifiability(problem, params, *, noise_sd=None, noise_space=None) -> IdentifiabilityReport
#   one joint design over all of problem.quotes (CH6); a single slice: build the problem on quotes.select([i])

@dataclass(frozen=True, kw_only=True, eq=False)
class StartRecord:
    index: int; kind: str                         # "warm" | "seed" | "x0" | "lhs"
    x0: np.ndarray; x: np.ndarray; cost: float; success: bool; status: int; message: str; nfev: int; n_model_calls: int

@dataclass(frozen=True, kw_only=True, eq=False)
class CalibrationResult:
    model_id: str; param_names: tuple[str, ...]; free: tuple[str, ...]; fixed: Mapping[str, float]
    params: Mapping[str, float]; x: np.ndarray; status: str; success: bool; message: str; scope: str
    slice_taus: np.ndarray; slice_F: np.ndarray; slice_DF: np.ndarray; S: float
    cost: float; rmse_iv: float; rmse_vol_pts: float; rmse_weighted: float
    tau: np.ndarray; K: np.ndarray; k: np.ndarray; right: np.ndarray; weight: np.ndarray
    market_iv: np.ndarray; model_iv: np.ndarray; iv_error: np.ndarray; residuals: np.ndarray
    space: str; weights_kind: str; loss: str
    jacobian: np.ndarray; cond_n: float; singular_values: np.ndarray; weakest_direction: Mapping[str, float]
    se: Mapping[str, float]; se_kind: str; se_classical: Mapping[str, float]; se_sandwich: Mapping[str, float]
    cov: np.ndarray; corr: np.ndarray; at_bound: tuple[str, ...]; unidentified: tuple[str, ...]
    high_corr_pairs: tuple[tuple[str, str, float], ...]; rel_se_gt1: tuple[str, ...]; identified: bool
    starts: tuple[StartRecord, ...]; n_model_calls: int; n_residual_evals: int; n_penalized_evals: int
    penalized_at_solution: bool; seed_info: Mapping[str, Any]
    asof: np.datetime64 | None; underlying: str | None; snapshot_id: str | None
    measures: Mapping[str, tuple[str, ...]]; units: Mapping[str, str]; warnings: tuple[str, ...]
    diagnostics: Mapping[str, Any]                # optimizer_warnings, multistart_dispersion, model check output,
                                                  # dropped_quote_counts, warm_start provenance, nfev
    model: ModelSpec | None = field(default=None, repr=False)   # the fitted spec (CH9); NOT serialized by to_record
    def model_smile(self, K, tau, *, return_info=False)   # R1: model IV at a fitted slice tau (exact), at that slice's
                                                  # F, DF, through self.model; model None -> ValueError naming model; a
                                                  # non-invertible model price -> NaN, code in info (CH9)
    def forward(self, tau) -> float
    def to_record(self) -> dict                   # JSON data with measures; excludes model
    @classmethod
    def from_record(cls, record, *, model=None) -> CalibrationResult

@dataclass(frozen=True, kw_only=True, eq=False)
class SliceFits:
    results: tuple[CalibrationResult, ...]; taus: np.ndarray; status: np.ndarray; param_names: tuple[str, ...]
    params_table: np.ndarray                      # (n_slices, n_params), NaN for failed slices
    model_id: str; measures: Mapping[str, tuple[str, ...]]; warnings: tuple[str, ...]; diagnostics: Mapping[str, Any]
    model: ModelSpec | None = field(default=None, repr=False)   # as CalibrationResult.model (each child carries it too)
    def model_smile(self, K, tau, *, return_info=False); def forward(self, tau) -> float
    def to_record(self) -> dict
    @classmethod
    def from_record(cls, record, *, model=None) -> SliceFits

@dataclass(frozen=True, kw_only=True, eq=False)
class IdentifiabilityReport:
    free: tuple[str, ...]; cond_n: float; singular_values: np.ndarray; weakest_direction: Mapping[str, float]
    corr: np.ndarray; high_corr_pairs: tuple; se: Mapping[str, float]   # NaN unless noise_sd given
    jacobian: np.ndarray; unidentified: tuple[str, ...]; weakly_identified: bool; measure: str
    diagnostics: Mapping[str, Any]

# calibration/synthetic.py
def model_chain(pricer, *, S, r, q, taus, strikes, rel_spread=0.02, min_spread=0.0, noise=0.0, seed=DEFAULT_SEED,
                asof=SYNTHETIC_ASOF, underlying="SYN", multiplier=100.0) -> OptionChainSnapshot
#   pricer(K: ndarray, tau: float, right: str) -> PV prices; quotes and noise exactly as data.synthetic.bs_chain (strikes:
#   one 1-D array or a list per tau); calls and puts at every (tau, K); F unset; diagnostics["seed"] per R3
```
Rules. CH1–CH12. Residual evaluations call `price_slice` (or `iv_slice`) **once per slice** and `implied_vol` **once
per evaluation** on the concatenated prices (performance contract). `rmse_iv` = sqrt(mean(iv_error²)) over the fitted
quotes, `rmse_vol_pts` = `VOL_POINTS`·rmse_iv, `rmse_weighted` = sqrt(Σ w·iv_error²/Σ w). `ModelSpec.check` runs once at
the solution; its `"warnings"` entries are appended to `warnings` and the remaining keys go to `diagnostics["model"]`.
`QuoteSet.from_surface` drops `use_in_fit=False` nodes unless `include_low_vega=True` (counts recorded) and carries the
surface's weights kind, asof, underlying and snapshot_id. Per-slice weights are renormalized within the slice and joint
weights over the set (the scale changes neither the minimizer nor the sandwich SE).

### 3.2 Acceptance (tests/calibration/: test_quote_set.py, test_problem_validation.py, test_harness_toy.py, test_residual_spaces.py, test_lhs.py, test_standard_errors.py, test_identifiability.py, test_scope.py, test_failure_policy.py, test_calibration_result.py, test_warm_start.py, test_harness_merton.py, test_se_coverage.py, test_model_chain.py, test_harness_calls.py)
Harness tests use model specs built in the test from **upstream** pricers (`models.merton.price`, `models.heston.price`
— Phase 1 code, not the code under test) or toy closed forms; quote data come from `_p7_oracle` pricers.

| check | content | tolerance |
|---|---|---|
| toy model (model-agnostic harness) | a BS smile model σ(k) = a + b·k, once as `iv_slice` and once as `price_slice` (Black-76): noise-free round trip from every LHS start | rtol 1e-10 |
| CH-G1 Merton noise-free | quotes from the oracle series (σ .15, λ .6, μ_J −.12, δ .10; S 100, r 3%, q 1%; τ .25 / .5 / 1 × 13 k ∈ [−.3, .2]; OTM; vega weights; bounds σ [.01, 2], λ [0, 5], μ_J [−1, 1], δ [.01, 1]; LHS seed 0, 5 starts): every LHS start recovers the truth (measured max relative error 6.4e-14 / 1.4e-9 / 7.6e-14 / 2.7e-12 / 1.1e-11) on both venvs (CH-G5: parameters agree across scipy 1.11.4 / 1.18.1; no nfev / status assertion) | rtol 1e-6 |
| CH-G3 LHS | one point per stratum per dimension; seed 0 equals the oracle's CH4 algorithm draws; `seed=None` replays from `seed_info`; a Generator is recorded as "generator"; log-uniform for `log_scale` names (lb > 0 required) | atol 1e-15 |
| CH5 SE formulas | an exactly linear toy model (IV = a + b·k with iid noise in the data): classical SE equals the OLS SE and HC1 the White HC1 SE computed by the oracle's numpy formulas, **under non-uniform (vega) weights as well as unit weights** (the HC0 meat uses the weighted residual r, so it equals the WLS sandwich Aᵀdiag(w²e²)A; an implementation on `iv_error` fails this row); `se="auto"` picks HC1 for vega weights and classical for unit weights | rtol 1e-8 |
| CH-G2 SE coverage (`slow`; MS-33) | Merton as CH-G1, iid IV noise .002, 40 seeds (10000..10039), `x0` = truth × (1.1, 1.1, .9, 1.1) with `n_starts=0` (one start per fit, CH4): vega weights — sandwich/MC-sd ∈ [0.7, 1.45] for every parameter (measured .99–1.16) and classical/MC-sd > 1.3 for σ (1.52); unit weights — classical/MC-sd ∈ [0.5, 2.0] (measured .92 / .86 / .71 / .64) | as stated |
| CH-G4 identifiability at the truth (no fit; HP-30) | `identifiability` with unit weights on a Heston spec over `heston.price` (κ 1.5, θ .04, ξ .6, ρ −.7, v0 .03; S 100, r 3%, q 1%; 11 strikes k = linspace(−2.5, 1.5, 11)·0.2√τ): single slices τ .1 / .5 / 2 → cond_n > 1e2 (1.98e3 / 4.64e2 / 1.36e3), \|corr(θ, v0)\| > 0.99, `weakly_identified`; joint (.1, .25, .5, 1, 2) → cond_n < 2e1 (4.51) and not weakly identified; joint (.25, 1) < 2e1 (5.47); single slices with κ, θ fixed → cond_n < 1e1 (τ .1 / .5 / 2: 2.74 / 1.86 / 2.16); `noise_sd=.002` SEs at τ .5 (5 free): relative κ, θ, v0 > 1 | as stated |
| CH2 spaces | Merton noise-free: `"iv"`, `"vega_scaled_price"` and `"price"` all recover the truth (rtol 1e-6); `slow`: over 25 seeds (MS-34 design, 3 expiries OTM, vega weights, `x0` = the FT-G4 start, `n_starts=0`) the rms error ratio iv / vega_scaled_price per parameter ∈ [0.8, 1.25] (measured .0056 / .2939 / .0556 / .0356 vs .0056 / .2953 / .0538 / .0351) | as stated |
| CH2 / CH8 penalties and drops (HP-33) | a NaN market IV is dropped and counted in `QuoteSet.diagnostics`; a spec returning NaN prices in a parameter corner gives `n_penalized_evals` > 0 and a finite fit; a spec returning NaN everywhere gives status `"all_starts_failed"`, NaN params and a warning; nothing raises from least_squares | exact |
| CH5 flat smile (weak identification, not a bound) | flat BS smile (IV .2; τ .25 / .5 / 1; K/F .8 … 1.2) fitted with the Merton spec from the variance-matched start and from (0.19, 0.1, 0, 0.05) (`n_starts=0`): only the invariant outcomes are asserted: \|σ̂ − .2\| ≤ 1e-4, jump variance λ̂(μ̂² + δ̂²) ≤ 1e-4, one `IdentifiabilityWarning`, `identified` False (cond_n > `COND_WARN` or a relative SE > 1). λ̂ itself is not asserted (`probe11_flat.py`: 0.0638 / 0.0307, `active_mask` all 0) | as stated |
| CH5 zero columns (deterministic) | the same quotes with `fixed={"lam": 0.0}`: the μ_J and δ Jacobian columns are exactly zero → `unidentified` == ("mu_j", "delta"), their SEs NaN, the σ SE finite, `identified` False (CH6: non-empty `unidentified`), one `IdentifiabilityWarning` | exact |
| CH5 at-bound snap | a toy `iv_slice` model IV = a + b·k on data generated with b = 0.3 and bounds b ∈ [−1, 0.1] (unconstrained optimum outside the box): b̂ = 0.1 exactly after the snap, `at_bound` == ("b",), SE(b) NaN, SE(a) from the Jacobian at the snapped point (oracle formula) | rtol 1e-10; exact |
| CH6 / CH7 scope | `scope="per_slice"` returns `SliceFits` with one result per slice and per-slice warnings; a slice with fewer quotes than free parameters has status `"insufficient_quotes"` and NaN; a joint problem with n ≤ p raises naming quotes; `IdentifiabilityWarning` emitted exactly once per weakly identified result (`pytest.warns`); `identifiability` has no `scope` keyword (inspect) | exact |
| CH9 result | labels validate (`params` / `model_iv` `"Q-model:<id>"`, `market_iv` `"traded"`, residuals mixed); immutability; `rmse_*` reproduce from the per-quote fields; `to_record()` survives `json.dumps` / `json.loads`, carries `measures`, and `from_record(rec, model=spec)` round-trips every serialized field; `model_smile` on the rebuilt result equals the original's, and raises ValueError naming model after `from_record(rec)` without `model`; `result.model is spec` after a fit; `model` is absent from the record | exact / rtol 1e-12 |
| CH10 warm start | a prior dated after `quotes.asof` raises naming warm_start; a different model_id or param_names raises; a `HestonFit`-like object with `.result` is unwrapped; a bare parameter mapping as `warm_start` raises naming warm_start; a warm start on the same data with `n_starts=0` runs exactly one start (no model seed start, CH4) and reproduces the prior's parameters with no more model calls than the cheapest LHS start | rtol 1e-8; exact |
| CH11 validation | lb ≥ ub, non-finite bounds or x0, x0 outside bounds, duplicate / unknown names, `fixed` not in param_names, unknown space / scope / se / loss, a model_id with whitespace: each raises ValueError naming the argument; fixed parameters are unchanged after a fit | exact |
| call counts (performance contract) | a counting toy spec on a 5-slice problem: one `price_slice` call per slice per residual evaluation and one `implied_vol` call per evaluation (monkeypatched spy); `n_model_calls` equals the spy count | exact |
| CH12 `model_chain` | the same seed gives bit-identical quotes; `seed=None` replays from `diagnostics["seed"]`; F unset; with noise 0 the parity fit recovers F | exact; rtol 1e-12 |
| `QuoteSet` | `from_surface` drops low-vega nodes unless asked (counted), carries weights kind / asof / snapshot_id; `from_arrays` refuses two F for one τ; `select` keeps slice order | exact |

---

## 4. `dlab.models.heston` extensions (B3; gates G3a, G3, G3b)
Sources: SPEC_heston_pq_box_rates §1.3, §3.1, §3.4 (footnote 3), §3.8, §5 (`HestonParams`), §6 A1, A5, §7 C2–C4, §9
Groups 1–2; SPEC_DERIVATIVES_LAB §3.8, §6.7, §9; catalog HP.C02, HP.C04, HP.C05, HP.C08, HP.C12, HP.C16;
IMPLEMENTATION_PLAN §2.2 heston.py [X P7], §4 Phase 7 bullet 2; P3 / P6 deferrals (four-way vega; Heston surface
performance); conventions §2, §7, §10 (V2, V3); ERRATA HP-01, HP-02, HP-03, HP-11, HP-13, HP-17, HP-18, HP-22, HP-24,
HP-25, HP-28, HP-32, MS-02, MS-27, GV-02, DO-01. Gate G3a needs G0-heston.

### 4.1 API (appended to `models/heston.py`)
```python
class FellerWarning(UserWarning): ...
HESTON_PARAM_NAMES = ("kappa", "theta", "xi", "rho", "v0")
MC_ESTIMATORS = ("plain", "cv_terminal", "conditional", "conditional_cv"); PATH_STORE = ("terminal", "full")

@dataclass(frozen=True, kw_only=True)
class HestonParams:                               # HE2; eq=True, hashable
    kappa: float; theta: float; xi: float; rho: float; v0: float
    measure: str = "Q-model:heston"; lam: float | None = None; provenance: str | None = None
    feller_margin: float (property); feller_ok: bool (property); kappa_minus_rho_xi: float (property)
    def as_kwargs(self) -> dict[str, float]
    def replace(self, **changes) -> HestonParams
    def to_p(self, lam, *, provenance) -> HestonParams
    @classmethod
    def from_p(cls, *, kappa, theta, lam, xi, rho, v0, provenance) -> HestonParams

def price_grid(S, K, T, r, q=0.0, right="call", *, params, v0=None, greeks=False, quad_tol=1e-12,
               max_nodes=2**18) -> PricingResult
#   HE4 / HE5; params must be Q-labelled (a "P" HestonParams raises naming params); v0 overrides params.v0 (array OK);
#   diagnostics: engine "grid", quad_converged (per cell), quad_error_estimate (per cell), n_cf_table_passes,
#   n_refinements (mapping T -> adaptive doublings of that group), nan_cells, feller flags, kappa_minus_rho_xi,
#   sensitivity_units, warnings

def vega_report(S, K, T, r, q=0.0, right="call", *, params, include_bs_vega=False, quad_tol=1e-12) -> HestonVegaReport
@dataclass(frozen=True, kw_only=True, eq=False)
class HestonVegaReport:                           # fields follow R1 over the broadcast inputs
    price; dv0; dtheta; drho; dxi; dkappa; vega_sqrt_v0; d_sqrt_theta; parallel_var; parallel_vol
    epsilon; rho_r; rho_b; model_iv; bs_vega_at_model_iv     # the last two NaN unless include_bs_vega
    units: Mapping[str, str]; vega_kinds: Mapping[str, str | None]; measure: str; diagnostics: Mapping[str, Any]

def long_maturity_atm_vol(params, *, return_info=False)          # HE7 -> float (or (float, info))

@dataclass(frozen=True, kw_only=True, eq=False)
class HestonPaths:
    times: np.ndarray; S_T: np.ndarray; v_T: np.ndarray; int_v: np.ndarray; int_sqrt_v_dWv: np.ndarray
    S: np.ndarray | None; v: np.ndarray | None   # (n_paths, n_steps + 1) when store="full"
    params: HestonParams; mu: float; r: float | None; q: float | None; measure: str; scheme: str
    units: Mapping[str, str]; diagnostics: Mapping[str, Any]      # seed (R3), streams, batch, feller flags, warnings
def simulate_paths(params, S0, T, n_steps, n_paths, *, mu, measure="P", r=None, q=None, lam=None, store="terminal",
                   seed=DEFAULT_SEED, batch_size=None) -> HestonPaths

def price_mc_vr(S, K, T, r, q=0.0, right="call", *, params, estimator="conditional_cv", n_paths=40_000, n_steps=64,
                step_bias=False, seed=DEFAULT_SEED, batch_size=None) -> PricingResult
#   HE9; vectorized over K only (S, T, r, q scalars, as price_mc); stderr per strike; diagnostics: estimator, betas and
#   beta_source, cv means, seed, n_steps, step_bias (when asked), feller flags and the "biased" warning when violated
```

### 4.2 Acceptance (tests/heston/: test_heston_params.py, test_price_grid.py, test_price_grid_identities.py, test_cf_cache.py, test_grid_greeks.py, test_four_way_vega.py, test_forde_jacquier.py, test_heston_carryovers.py, test_heston_paths.py, test_heston_mc_vr.py, test_heston_cf_mc.py, test_heston_input_policy.py, test_heston_perf.py)

| check | content | tolerance |
|---|---|---|
| HE2 `HestonParams` | invalid / ±inf / NaN / bool fields raise naming the field; κ 2, θ .04, ξ .4 (margin −2.8e-17) is `feller_ok`; κ 1.5, θ .06, ξ .8 has margin −0.46, `feller_ok` False, no exception, no warning; `heston.price(**p.as_kwargs())` equals the explicit-keyword call bit for bit; equal values hash equal; a "P" label needs lam; `to_p` / `from_p` round trip; κ*θ* invariant; Feller margin identical under P and Q; HE-G12: κ_P 3, θ_P .03, λ −1 → κ* 2, θ* .045 | exact; rtol 1e-14 |
| HE-G1 grid vs scalar engine | a (S × K × T × v0) grid of 5 S (80..120) × 9 K (60..140) × 5 T ({1/365, 7/365, .25, 1, 5}) × 3 v0 ({.01, .04, .09}) equals a loop of 75 `heston.price` calls (one 9-strike vector per (S, T, v0); 15–30 ms each); the Phase 1 stress lattice (τ 1h / 1d / 7d, K = 0.01·S, κ − ρξ < 0) matches the Lewis oracle; NaN cells propagate cell by cell; R1 shapes for 0-d, (1,), (n,), 2-D | 2e-12·(S e^{−qT} + K e^{−rT}); 1e-11·S; exact |
| HE-G2 exact identities | homogeneity V(S_i, K) = (S_i/S0)·V(S0, K·S0/S_i) on 241 spots (measured 1.26e-13); time scaling V(τ, r, q; κ, θ, ξ, ρ, v0) = V(cτ, r/c, q/c; κ/c, θ/c, ξ/c, ρ, v0/c) at c ∈ {0.25, 3, 4, 12} (S 100, K 80 / 100 / 120, T .75, r .04, q .015, κ 2, θ .04, ξ .5, ρ −.7, v0 .03; V = 22.2082270216 / 6.8328269046 / 0.4393639827); ρ_r + ε = −τV with analytic ε and the HE5 bump ρ_r, asserted as \|ρ_r + ε + τV\| ≤ 2e-6·(\|ρ_r\| + \|ε\|) (measured with the committed steps 2.2e-7 / 1.3e-6 / 1.9e-6 absolute, i.e. ≤ 1.3e-7 of \|ρ_r\| + \|ε\| but 5.8e-6 of τV at K 120, so no rtol on τV; Appendix C F4) | 1e-11·(S e^{−qT} + K e^{−rT}); as stated |
| HE-G3 CF caching (HE4) | a monkeypatched counter of the CF-table pass (one evaluation of C(u), D(u) on one node set): (a) the counter equals `diagnostics["n_cf_table_passes"]`; (b) **prices only** on a 50-strike × 41-spot × 3-v0 call at T ∈ {.25, 1} (0.23–0.52 s per T group measured): per T group, passes = 1 + `diagnostics["n_refinements"][T]` (the adaptive doublings; the committed engine refines once at every tested T: 2 table passes per solve, measured), so ≤ 1 + the refinement cap and independent of the 6150 S × K × v0 elements; (c) `greeks=True` on a **small** grid (5 K × 4 S × 3 v0, one T; the claim is that the count does not depend on the element count, and the per-element trig product of 18 bump valuations costs 3–7 s per T group on 6150 elements, `t_grid_cost.py`) adds exactly 2 passes per bumped quantity among T, κ, θ, ξ, ρ (up and down states on the base nodes: 10 per T group) and none for the S, r, q, v0 bumps, and the same count holds on a 2 K × 2 S × 1 v0 grid; (d) a repeated call is bitwise identical (Appendix C F3) | exact |
| HE-G4 ξ = 0 closed forms (S 100, K 110, T 1, r .03, q 0, κ 1.5, θ .05, v0 .03) | price 5.258500920139, v̄ .039641735469, dv0 50.550536867020, dtheta 47.053722444961, parallel_var 97.604259311982 (= vega_BS/(2σ̄)), vega_sqrt_v0 17.511219640713, d_sqrt_theta 21.043064396268, parallel_vol 38.554284036981, dkappa 0.383627771408, drho 0; one-sided dxi at ξ → 0⁺ with ρ −.6: −1.52666 | rtol 1e-6; dxi rtol 1e-4 |
| HE-G5 four-way vega at a general point (S 100, K 80 / 100 / 120, T .75, r .04, q .015, κ 2, θ .04, ξ .5, ρ −.7, v0 .03; oracle FD h 1e-5) | dv0 [17.3256181, 44.62131987, 16.34236791]; dtheta [13.87277584, 45.4569472, 18.31474414]; dxi [0.6735585, −1.57528167, −0.92252641]; drho [−0.5533418, 0.15697313, 1.59105235]; dkappa [−0.03170626, 0.29211281, 0.14668483]; rho_r [52.94870354, 44.82864434, 7.10561356]; epsilon [−69.60487381, −49.95326452, −7.43513655]; theta [−3.22922845, −5.32979874, −1.63688633]; vega [6.00177017, 15.45727862, 5.66116231]; parallel_var [31.19839395, 90.07826708, 34.65711205]; parallel_vol [11.5508805, 33.64005751, 12.98705996]; vega = 2√v0·dv0; analytic vs FD dv0 / dtheta; units present on every field and every grid extra | rtol 2e-6; 2e-6; 1e-6 |
| HE-G5 Euler identity (non-tautological) | −τΘ = r·ρ_r + q·ε + κ·dκ + θ·dθ + ξ·dξ + v0·dv0 at the HE-G5 point: LHS [2.42192134, 3.99734906, 1.22766475] (measured residual 6.6e-7 for the current extras, 1.8e-8 independent) | atol 1e-5 |
| HE-G6 `bs_vega_at_model_iv` (opt-in) | model IV 0.2310539304 / 0.1735664292 / 0.1334702775 and BS vega 14.5051422306 / 33.4871359988 / 13.5987396771 at the HE-G5 point; `GreekVector.vega` unchanged | rtol 1e-8 |
| HE-G7 Forde-Jacquier (MS-02) | κ 2, θ = v0 .04, ξ .4, ρ −.7: σ∞ 0.1932398480; forward-ATM IVs (S = K = 100, r = q = 0) from `price_grid` + `implied_vol` at T 1 / 5 / 10 / 30 / 60 / 120: 0.1861284491 / 0.1888156323 / 0.1906522268 / 0.1922799793 / 0.1927467973 / 0.1929899720; \|IV(60) − σ∞\| < 1e-3 while \|IV(60) − √θ\| > 5e-3; log-log slope of \|IV − σ∞\| over T 30..120 ∈ [−1.1, −0.85] (−0.971); a quadratic-in-1/T extrapolation of IV² over T 10..120 within 1e-5 of σ∞ (−1.55e-6). Feller-violating κ 1.5, θ .06, ξ .8, ρ −.5, v0 .03: σ∞ 0.2289164388, IVs 0.1754592070 / 0.2056827844 / 0.2150792993 / 0.2235628166 / 0.2261194894 / 0.2274849637, extrapolation within 1e-4 (−4.68e-5). ξ .1, ρ 0: σ∞ 0.1999843793, IV(120) 0.1999715452. σ∞ does not depend on v0; κ − ρξ ≤ 0 → NaN with the code | rtol 1e-9; atol 1e-9; as stated |
| HE-G8 battery carry-overs (HP.C05) | ρ = 0 smile symmetry in k = ln(K/F) (κ 2, θ = v0 .01, ξ .4, T .5; values in SF-G8) through `price_grid`; negative control: the oracle's original-paper CF on 300 τ ∈ [0.1, 15] (S = K = 100, r = q = 0, θ = v0 = .04 for all three sets) gives NaN or deviates > 1e-3 at ≥ 50 points on the three stress sets (κ .5 ξ 1 ρ −.9: 193 NaN; κ 1.5 ξ 1.5 ρ −.7: 258; κ 2 ξ .4 ρ −.7: 137) while `price_grid` matches the Lewis oracle at every τ (adjacent smooth prices legitimately move up to 0.53, so "no jumps > tol" is not used; HP-22); ∂V/∂θ* > 0 with converged quadrature on a (K, T) grid | 1e-10; 1e-11·S; sign |
| HE-G9 paths (HE8) | κ 2, θ = v0 .04, ξ .4, T 1, 400 steps: E[∫v] = θT + (v0 − θ)(1 − e^{−κT})/κ within z_B over the tested cells; Var(∫v) = 6.0921020e-4 (oracle closed form; MC 6.127e-4) within z_B·SE plus a 2% Euler budget; seed replay bitwise; batch-size invariance; `seed=None` replays; a Q label with μ ≠ r − q raises naming mu; Q parameters under "P" without lam raise naming lam; a Feller-violating set runs finite with the flag | z_B(m, .01); exact |
| HE-G10 variance reduction (HE9) | ATM S = K = 100, T 1, r 3%, q 0, 50k paths, 64 steps, fixed seed. **Calls:** Feller-boundary set (κ 2, θ = v0 .04, ξ .4, ρ −.7; CF 9.0987244916): VR vs plain ≥ 2 (cv_terminal, measured 3.7–3.8), ≥ 2 (conditional, 3.6–3.7), ≥ 10 (conditional_cv, 22.6–23.8). Feller-violated (κ 1, ξ .8; CF 7.8476025805): ≥ 1.5 (2.4), ≥ 5 (10.6–11.1), ≥ 20 (45.9–48.2). **Puts** (the conditional put is the BS put at (S_eff, σ_eff), not parity on the conditional call): Feller-boundary ≥ 2 (3.75–3.79), ≥ 1.3 (1.79–1.85), ≥ 10 (23.1–23.9); Feller-violated ≥ 2 (4.67–4.79), ≥ 1.2 (1.51–1.58), ≥ 40 (91.4–93.0). The call floors do not hold for puts under `"conditional"` (Appendix C F1); the ranges span the readers' run and two critic seeds (puts: the two critic seeds) | as stated |
| HE-G11 CF ↔ MC (HP-32) | (a) Feller-boundary set, `conditional_cv`, 100k paths, 64 steps: \|MC − CF\| ≤ 4·SE with no absolute slack (measured bias −0.004, SE 0.0072); (b) `slow`: Feller-violated set, `step_bias=True` (Brownian-coupled, HE9) at n = 16, 32, 64 gives d_n = P_n − P_2n; assert d_16/d_32 and d_32/d_64 ∈ [1.5, 3.5] (≈ 2.40 / 2.22 from the HP-32 ladder: d = 0.262 / 0.109 / 0.049), each ratio asserted only when its denominator satisfies \|d_2n\| ≥ 5·SE(d_2n) (coupled SE; otherwise the ratio is reported, not asserted), and `diagnostics["step_bias_coupling"] == "coupled"`; MC − CF at 128 steps ≈ +0.033 is reported (documentation). The legacy `test_heston_cf_vs_full_truncation_mc` stays as is | as stated |
| HE9 coupling (non-slow wiring) | `step_bias=True` at n = 8, 5k paths: the reported price equals the `step_bias=False` price bit for bit; the coupled pair's n-step leg equals the oracle's n-step loop on the summed fine normals Z_c,k = (Z_{2k} + Z_{2k+1})/√2 of children 2 and 3, and its 2n-step leg the oracle's 2n-step loop on the same children; the paired SE and the SE of an independent-run difference are both reported (documentation, not asserted: their ratio was not measured at design time) | exact; rtol 1e-12 |
| HE1 frozen engines | `heston.price` / `price_mc` signatures equal the §0.6 text (inspect); `pricing/test_heston_quadrature.py`, the Heston tests of `tests/test_models_and_statarb.py` and the Phase 4 anchors (T1 13.8086%, F2 6.7993) unchanged | exact |
| input policy | ±inf raises naming the argument; NaN cells propagate (contract terms in `HestonParams` refuse NaN); array κ, θ, ξ, ρ refused (they live in `params`); unknown estimator / store raise; a `"P"` `HestonParams` raises naming params in `price_grid`, `vega_report` and `long_maturity_atm_vol` | exact |
| performance (`performance`) | 241 spots × 1 strike × 1 τ < 0.2 s (scalar loop 360 ms; the equivalent 241-strike committed call takes 12–28 ms, `t_241.py`); the same with `greeks=True` < 1.0 s (145–232 ms measured); the price-only case is also guarded as a ratio: `price_grid` time ≤ 0.25 × the 241-call scalar-loop time measured in the same test (≈ 0.03–0.08 measured) | generous guard |

---

## 5. `dlab.calibration.heston` and `dlab.calibration.merton` (B4; gate G4)
Sources: SPEC_heston_pq_box_rates §6 A4, §7 Proposed 2, §8 Phase 2 acceptance, §10; SPEC_DERIVATIVES_LAB §2.4 (bug
#15), §3.7, §6.9, §7 Confirmed; catalog HP.C07, MS.C18, MS.C28; IMPLEMENTATION_PLAN §4 Phase 7, §7; ERRATA HP-04,
HP-11, HP-17, HP-18, HP-30, HP-33, MS-02, MS-03, MS-04, MS-12, MS-17, MS-26, MS-33, MS-34, MS-37, VS-23, ME-15. Starts
after G1a, G2a and G3a; integrates after G2 and G3.

### 5.1 API
```python
# calibration/heston.py
HESTON_BOUNDS = {"kappa": (0.01, 20.0), "theta": (1e-4, 1.0), "xi": (0.01, 3.0), "rho": (-0.999, 0.999), "v0": (1e-4, 1.0)}
HESTON_BOUNDS_EQUITY = {"kappa": (0.1, 15.0), "theta": (1e-4, 1.0), "xi": (0.01, 3.0), "rho": (-0.999, 0.5), "v0": (1e-4, 1.0)}
def heston_model(*, bounds=HESTON_BOUNDS, quad_tol=1e-12) -> ModelSpec
#   model_id "heston"; price_slice = one heston.price_grid call per slice (array right) with r_tau, q_tau (FT4);
#   seed = heston_seed; check = Feller fields, kappa_minus_rho_xi, quad_converged (CH8)
def heston_seed(quotes) -> dict[str, float]       # FT3
def fit_heston(quotes, *, scope="joint", fixed=None, from_joint=None, allow_unidentified=False, bounds=None, x0=None,
               n_starts=DEFAULT_N_STARTS, seed=DEFAULT_SEED, warm_start=None, space="iv", se="auto",
               quad_tol=1e-12) -> HestonFit
#   per-slice: free (xi, rho, v0) with kappa, theta from fixed= or from_joint= (a joint HestonFit, same asof), else
#   ValueError naming fixed; allow_unidentified=True frees all five per slice (IdentifiabilityWarning on every slice);
#   warm_start: a HestonFit (its .result is used) or a CalibrationResult / SliceFits (CH10); x0 accepts
#   HestonParams.as_kwargs(); FellerWarning once per fit (per-slice: one warning listing the violating taus, FT6)

@dataclass(frozen=True, kw_only=True, eq=False)
class HestonFit:
    params: HestonParams | None                   # joint fit (None for per-slice)
    slice_params: tuple[HestonParams | None, ...] # per-slice fits (empty for joint)
    result: CalibrationResult | SliceFits; scope: str; free: tuple[str, ...]
    feller_ok: bool | np.ndarray; feller_margin: float | np.ndarray; identified: bool | np.ndarray
    asof: np.datetime64 | None; snapshot_id: str | None; measure: str      # "Q-model:heston"
    warnings: tuple[str, ...]; diagnostics: Mapping[str, Any]
    def model_smile(self, K, tau, *, return_info=False); def forward(self, tau) -> float
    def to_record(self) -> dict                   # §0.5 persistence (measure; wraps result.to_record())

# calibration/merton.py
MERTON_BOUNDS = {"sigma": (0.01, 2.0), "lam": (0.0, 5.0), "mu_j": (-1.0, 1.0), "delta": (0.01, 1.0)}
def merton_model(*, bounds=MERTON_BOUNDS) -> ModelSpec   # merton.price per slice, lam / mu_j / delta always explicit; FT4
def merton_start(quotes, *, lam0=0.5, mu_j0=-0.05, delta0=0.15) -> dict[str, Any]   # FT3 (local formula, no
                                                  # structures import); includes "fallback": bool
def jump_mean_multiplier(mu_j, delta) -> float    # spec-named alias of models.merton.m_from_mu_j (bug #13, MS.C18)
def fit_merton(quotes, *, scope="joint", bounds=None, x0=None, n_starts=DEFAULT_N_STARTS, seed=DEFAULT_SEED,
               warm_start=None, space="iv", se="auto") -> MertonFit
@dataclass(frozen=True, kw_only=True, eq=False)
class MertonFit:
    params: Mapping[str, float] | None; jump_mean_multiplier: float | None; slice_params: tuple
    result: CalibrationResult | SliceFits; scope: str; start: Mapping[str, Any]; identified: bool | np.ndarray
    asof: np.datetime64 | None; snapshot_id: str | None; measure: str      # "Q-model:merton"
    warnings: tuple[str, ...]; diagnostics: Mapping[str, Any]
    def model_smile(self, K, tau, *, return_info=False); def forward(self, tau) -> float
    def to_record(self) -> dict                   # §0.5 persistence
```
Rules. FT1–FT7 and the harness rules. σ_ATM for the Merton start (FT3) is the ATM IV of the **median-τ slice** (the
lower middle one for an even count), interpolated linearly in k at k = 0. `FellerWarning` is emitted by `fit_heston`
(not by the harness). Quotes may come from a `VolSurface` (`QuoteSet.from_surface`) or from arrays.

### 5.2 Acceptance (tests/calibration/: test_heston_fit_joint.py, test_heston_fit_slice.py, test_heston_fit_noise.py, test_heston_fit_feller.py, test_merton_fit.py, test_merton_identification.py, test_bug15.py, test_fit_perf.py; the targeted `catalog/test_bug_catalog.py::test_bug_15_calibration_in_iv_space`)
Noise-free data come from `_p7_oracle` pricers (Lewis Heston, Merton series), never from the code under test.

| check | content | tolerance |
|---|---|---|
| FT-G1 Heston joint, noise-free (`slow`) | oracle-Lewis quotes; κ 1.5, θ .04, ξ .6, ρ −.7, v0 .03; S 100, r 3%, q 1%; τ .1 / .25 / .5 / 1 / 2 × 11 k ∈ 0.2√τ·[−2.5, 1.5]; HP bounds; LHS seed 0, 5 starts: the best start recovers the truth (measured 2.78e-13 / 1.28e-13 for starts 0 and 3 with the library pricer); RMSE IV ≤ 1e-12. Non-slow version: slices (.25, 1), one start from truth × (1.05, .95, 1.05, .95, 1.05) | rtol 1e-6 |
| FT-G2 second design | 5 slices T .1 / .25 / .5 / 1 / 2, 8 strikes K = F·e^{z·0.2√T}, z ∈ {−2, −1.5, −1, −.5, 0, .5, 1, 1.5}; truth (2, .04, .5, −.7, .03); x0 = (1, .06, .8, −.3, .05), `n_starts=0` (measured 1.4e-13 in 9 nfev) | rtol 1e-8 |
| FT-G3 noisy joint (`slow`; HP-30) | design FT-G1, iid IV noise .005, 12 seeds (30000..30011), `x0` = truth × (1.3, 1.2, .8, .9, 1.2), `n_starts=0`: \|Δρ\| ≤ 0.05, v0 and θ* within 10% relative (measured max .018, 2.6%, 4.2%; κ 14.9%, ξ 7.8%). Non-slow: one seed at noise .002, every parameter within 4 SE (classical, unit weights) | as stated |
| residual bias (HP §6 A4) | on the FT-G3 fits: \|mean_slice(ΔIV)\| ≤ z_B(60, .01)·σ_noise/√n_slice for every (seed, slice) | as stated |
| per-slice scope (FT1) | `scope="per_slice"` without `fixed` / `from_joint` raises naming fixed (non-slow). `slow`: on the FT-G1 design with iid IV noise .002 (one seed, 30100), unit weights, `se="classical"`, `from_joint` = a joint fit of the same quotes (x0 = truth, `n_starts=0`), each slice fit with x0 = truth (ξ, ρ, v0) and `n_starts=0`: (ξ, ρ, v0) per slice within z_B(15, .01) SE of the truth and slice cond_n < 1e1; `allow_unidentified=True` (x0 = truth, `n_starts=0`) emits `IdentifiabilityWarning` on every slice (cond_n > 1e2). Non-slow reduced version: two slices (.25, 1), same settings | as stated |
| Feller-violating truth (FT6) | κ 1.5, θ .06, ξ .8, ρ −.5, v0 .03 (margin −0.46), noise-free: `slow` 5 slices from 5 LHS starts, non-slow 2 slices (.25, 1) from x0 = truth × (1.05, .95, 1.05, .95, 1.05) with `n_starts=0`: recovered with exactly one `FellerWarning` (`pytest.warns`), `feller_ok` False, no NaN; a per-slice fit (κ, θ fixed at the truth) whose every slice violates Feller emits one warning listing the τ | rtol 1e-6; exact |
| seed rule (FT3) | `heston_seed` on FT-G1 quotes: v0 seed = the shortest slice's ATM IV², θ* seed = the longest slice's ATM IV² (formula check against the oracle IVs); seeds lie inside the bounds | rtol 1e-12 |
| HP-33 policy | a 7-day slice whose deep-OTM model prices round negative fits without error; `n_penalized_evals` and the dropped-quote counts are reported | exact |
| FT-G6 Merton Set A | S 100, r 3%, q 1%; σ .15, λ .5, μ_J −.10, δ .15; τ .25 / .5 / 1; K/F = .80, .85, …, 1.20; OTM; 27 quotes (oracle ATM IVs at K = F: 0.17759248326069704 / 0.1827890743290332 / 0.1868924109234577): recovered from the variance-matched start and from 5 LHS starts (measured ≤ 3.6e-14); CodeArmo set B (σ .2, λ 1, μ_J 0, δ .3) (1.35e-7); `jump_mean_multiplier` = e^{μ_J + δ²/2} | atol 1e-6; IVs atol 1e-9 |
| variance-matched start (FT3) | Set A: σ_ATM = 0.1827890743290332 (median slice) → σ0 = 0.14460928633412456; a floor case (σ_ATM² < λ0(μ0² + δ0²)) uses σ0 = max(0.5·σ_ATM, 0.01) with `fallback=True` and does not raise; wiring: the local σ0 equals `structures.pricing.variance_matched_sigma` (imported in the test only) wherever the latter does not raise; an AST scan finds no `dlab.structures` import anywhere in `calibration/merton.py` | rtol 1e-12; exact |
| FT-G7 Merton identification (no fit) | `identifiability(..., noise_sd=1e-4)`, unit weights, Set A at the truth: SE (σ, λ, μ_J, δ) joint (1.559e-4, 4.716e-3, 5.410e-4, 4.504e-4); τ .25 (1.772e-4, 5.212e-3, 5.918e-4, 5.118e-4); τ .5 (5.388e-4, 1.518e-2, 1.944e-3, 1.171e-3); τ 1 (2.591e-3, 6.637e-2, 8.871e-3, 3.847e-3); cond_n joint 38.04, slices 23.28 / 71.10 / 328.93 (Revision 2: critic `c_merton_cond.py` and architect `p7_rev2/merton_cond.py` agree, with the SEs above reproduced to 4 digits; Revision 1's 35.2 / 21.7 / 53.1 / 128.5 did not reproduce, Appendix C F2) → only the τ 1 slice is weakly identified (cond_n > `COND_WARN`) | rtol 1e-3; cond_n rtol 1e-2 |
| jump-free smile (FT2) | flat BS smile (IV .2; the CH5 design) fitted with `fit_merton` (x0 = the variance-matched start, `n_starts=0`): \|σ̂ − .2\| ≤ 1e-4, λ̂(μ̂² + δ̂²) ≤ 1e-4, `identified` False with one `IdentifiabilityWarning`; λ̂ is not asserted (it stays interior, `probe11_flat.py`). The zero-column case is the CH5 `fixed={"lam": 0.0}` row (through the harness; `fit_merton` has no `fixed` keyword) | as stated |
| Merton smile shape (MS-37) | a fitted Set A slice: call prices convex in K on a dense grid and the skew sign negative (μ_J < 0); no wing-convexity assertion; the oracle's set-B table (T .1 second differences −6.50e-3 / −5.88e-3 / +2.55e-2) documented in the docstring | sign; atol 1e-9 on IVs |
| FT-G5 bug #15, deterministic (MS-34; replaces the catalog skip) | Set A at the truth, sandwich SE(σ) under declared iid noise (`identifiability(..., noise_sd=, noise_space=)`): single expiry T .25 calls K 60..105 step 5 in price space, unit weights vs the 27 multi-expiry OTM quotes in IV space, vega weights: price noise (0.05/√12) 0.0062 vs 0.0028 (ratio ≥ 2); 1-vol-pt IV noise 0.0637 vs 0.0180 (ratio ≥ 2); IV-vega on the single-expiry quotes 0.0085 / 0.0520 | SE rtol 1e-2; ratios ≥ 2 |
| FT-G4 bug #15, seeded (`slow`) | Merton truth (σ .15, λ .6, μ_J −.12, δ .10); 25 seeds (20000..); quote noise U(−1, 1)·0.5·max(.05, .02P); `x0` (0.3, 1.0, 0.0, 0.2), `n_starts=0`: rms σ error (price space, one expiry .25, calls K 50..105, unit weights) > 1.5 × rms σ error (IV space, vega weights, 3 expiries OTM) (measured .0162 vs .0056, ratio 2.9); IV space on the single-expiry ITM data does not fix it: rms ≥ 0.8 × the price-space rms (.0154 vs .0162). No "\|Δσ\| > 0.05" assertion (not reproduced) | as stated |
| performance (`slow`, `performance`) | 5 slices × 11 strikes Heston joint fit from 5 LHS starts < 30 s (measured 1.3–1.6 s per start idle, 2.1–3.0 s under concurrent builder load); a residual evaluation of a 5 × 8 Heston problem makes ≤ 5 `price_grid` calls and 1 `implied_vol` call (spy) | generous guard; exact |

---

## 6. `dlab.vol.sabr` and `dlab.calibration.sabr` (B5; gates G5a, G5)
Sources: SPEC_DERIVATIVES_LAB §3.9, §6.8, §7 Confirmed, §9; docs/papers/2002-hagan-sabr-managing-smile-risk.md (S2–S7);
catalog MS.C26, MS.C28; IMPLEMENTATION_PLAN §2.2, §4 Phase 7 ("α-fixed delta default, rho_risk / nu_risk"); ERRATA
MS-09, MS-12, MS-27, MS-35, MS-36. Gate G5a needs G0-sabr; the fit needs G2a.

### 6.1 API
```python
# vol/sabr.py
DELTA_CONVENTIONS = ("alpha_fixed", "atm_fixed", "sticky_strike", "bartlett"); RISK_HOLDS = ("alpha", "atm")
SABR_CODES = ("ok", "hagan_expansion_breakdown", "nan_input", "no_positive_root", "sigma_atm_above_branch_max")
Z_SERIES = 1e-6; NU_MAX = 5.0
class SABRDensityWarning(UserWarning): ...
@dataclass(frozen=True, kw_only=True)
class SABRParams:                                 # value type, validated per SB9; as_kwargs()
    alpha: float; beta: float; rho: float; nu: float

def hagan_vol(K, F, T, alpha, beta, rho, nu, *, return_info=False)          # R1; info: code per cell, measure
def hagan_atm_vol(F, T, alpha, beta, rho, nu)                               # R1 (S3)
def alpha_from_atm(sigma_atm, F, T, beta, rho, nu, *, return_info=False)   # R1 (SB5); info: code, roots, branch_max
def price(F, K, T, r, alpha, beta, rho, nu, right="call", greeks=False, *,
          delta_convention="alpha_fixed") -> PricingResult
#   Black-76 at sigma_B; measure "Q-model:sabr", model_id "sabr"; diagnostics formula "hagan2002_lognormal",
#   delta_convention, vol_basis "model:sabr:sigma_b", sensitivity_units, codes; greeks (SB6–SB8): delta, gamma (along the
#   convention), vega (Black, kind "sigma"), theta (dV/dt at fixed F and parameters, sigma_B's T-dependence included),
#   rho (= -T V at fixed F); extras delta_alpha_fixed, delta_atm_fixed, delta_sticky_strike, delta_bartlett, vega_hagan,
#   vega_alpha, vega_proportional, rho_risk, nu_risk
def sabr_risks(F, K, T, r, alpha, beta, rho, nu, right="call", *, hold="alpha") -> SABRRisks
@dataclass(frozen=True, kw_only=True, eq=False)
class SABRRisks:
    deltas: Mapping[str, Any]; vega_black; vega_hagan; vega_alpha; vega_proportional; rho_risk; nu_risk
    hold: str; units: Mapping[str, str]; measure: str; diagnostics: Mapping[str, Any]
def density_check(F, T, r, alpha, beta, rho, nu, *, strikes=None, span=6.0, n=401, warn=True) -> DensityCheck
@dataclass(frozen=True, kw_only=True, eq=False)
class DensityCheck:
    K: np.ndarray; density: np.ndarray; min_density: float; K_at_min: float
    negative_intervals: tuple[tuple[float, float], ...]; mass: float; passed: bool; measure: str
    diagnostics: Mapping[str, Any]
def backbone_beta(F, sigma_atm) -> BackboneFit
@dataclass(frozen=True, kw_only=True, eq=False)
class BackboneFit:
    beta: float; se: float; intercept: float; n: int; measure: str; note: str
def fit_smile(quotes, *, beta, **kwargs)         # delegates to dlab.calibration.sabr.fit_smile (imported inside)

# calibration/sabr.py
FIT_MODES = ("atm", "free")
def sabr_model(*, beta, mode="atm", sigma_atm=None, nu_max=NU_MAX) -> ModelSpec
#   model_id "sabr"; iv_slice (Hagan, no inversion); "atm": free (rho, nu), alpha = alpha_from_atm(sigma_atm[tau])
#   inside the residual; sigma_atm is REQUIRED here (mapping tau -> sigma_ATM, or a float for one slice; None raises
#   naming sigma_atm: iv_slice never sees the market IVs); "free": (alpha, rho, nu), alpha bounds
#   [1e-3 min_s, 10 max_s] of sigma_ATM,s F_s^(1 - beta) (needs sigma_atm too); rho [-0.999, 0.999]; nu [0, nu_max]
def fit_smile(quotes, *, beta, mode="atm", sigma_atm=None, bounds=None, x0=None, n_starts=DEFAULT_N_STARTS,
              seed=DEFAULT_SEED, warm_start=None, density=True, se="auto") -> SABRFit
#   sigma_atm None -> per-slice ATM IV from the quotes (linear in k between the nodes bracketing k = 0); the result's
#   model closes over the mapping (CH9); x0 per CH4 (one start with n_starts=0)
@dataclass(frozen=True, kw_only=True, eq=False)
class SABRFit:
    params: tuple[SABRParams | None, ...]; result: SliceFits; density: tuple[DensityCheck | None, ...]
    beta: float; mode: str; measure: str; warnings: tuple[str, ...]; diagnostics: Mapping[str, Any]
    def model_smile(self, K, tau, *, return_info=False); def forward(self, tau) -> float
    def to_record(self) -> dict                   # §0.5 persistence
```
Rules. SB1–SB12. Per expiry (SABR is a per-slice smile model); the harness scope is `"per_slice"` always (a joint
request raises naming scope). NaN α or σ_B during a fit becomes the CH2 penalty, counted.

### 6.2 Acceptance (tests/vol/: test_sabr_formula.py, test_sabr_atm.py, test_sabr_alpha.py, test_sabr_price.py, test_sabr_deltas.py, test_sabr_vegas.py, test_sabr_risks.py, test_sabr_density.py, test_sabr_backbone.py, test_sabr_input_policy.py, test_sabr_vs_exact_mc.py; tests/calibration/test_sabr_fit.py)
S1: F 100, T 1, r .03, α .2, β 1, ρ −.5, ν .5. S2: F .05, T 2, r 0, α .03, β .5, ρ −.3, ν .4 (the MS-09 set).

| check | content | tolerance |
|---|---|---|
| SB-G1 ν = 0 identity | F 100, T 1, α .25, β 1, ρ −.4, ν 0: σ_B = .25 at K ∈ {50, 80, 100, 125, 200} | atol 1e-15 |
| SB-G2 formula vs 60-digit Decimal | a strike grid, \|ρ\| ≤ 0.999 (measured ≤ 3.2e-13); z/x(z) for z ∈ ±[1e-12, 3000] | rtol 1e-12 |
| SB-G3 ATM limit (MS-09) | S2: σ_ATM 0.13676910826034086; K = f(1 − 1e-4), f(1 − 1e-6), f(1 + 1e-6), f(1 + 1e-4): 0.1367786352605826 / 0.1367692035080040 / 0.1367690130131290 / 0.1367595857731587; K = f(1 ± 1e-12) vs Decimal (the naive form is off by 1.6e-6 / 3.4e-6 there) | atol 1e-13; atol 1e-15 |
| symmetry | F 100, T 1, α .2, β 1, ρ 0, ν .3: σ_B(80) = σ_B(125) = 0.20514947981954254 | atol 1e-15 |
| SB-G4 breakdown (MS-35) | F = K = 100, T 10, α .2, β 1, ρ −.9, ν 1.5 (correction factor −0.078125, σ_ATM = α·factor −0.015625; K-independent at β = 1, so K 80 and 125 too): NaN with code `"hagan_expansion_breakdown"`, NaN price, no warning, other cells of the vector unaffected | exact |
| SB-G5 α from σ_ATM (MS-09, MS-35) | S2: cubic coefficients [0.416666666666667, −0.134164078649987, 1.023066666666667, −0.030582502329215], roots .03 and 0.145996894379985 ± 1.557332685449258i → α = 0.03; round trip α → σ_ATM → α. Branch case f .05, T 10, β .5, ρ −.9, ν 1: σ_ATM .10 → 0.03438521, .155 → 0.08294055, .16 → NaN `"sigma_atm_above_branch_max"` with branch max 0.15521235163846303. β 1, ρ −.9, ν 1.5, T 10: .02 → 0.04491479574143853, .0263 → 0.08327308367482408, .2 → NaN (max 0.026389612268518502) | atol 1e-12; 1e-14; rtol 1e-8 |
| SB-G6 prices | S1 σ_B 0.200104166667 (= α{1 + [ρνα/4 + (2 − 3ρ²)ν²/24]T}), call 7.73416206577; S2 call 0.0038521795397; parity C − P = e^{−rT}(F − K) | rtol 1e-12 |
| SB-G7 deltas [black / α-fixed / σ_ATM-fixed / Bartlett] | S1 call: K 80 0.833739705819 / 0.867746434065 / 0.867746434065 / 0.815011205346; K 100 0.523893577103 / 0.572071008935 / 0.572071008935 / 0.476919954083; K 120 0.177447602123 / 0.191611995381 / 0.191611995381 / 0.130279866276. S2 call: K .04 0.859144929821 / 0.881891649447 / 0.903974844334 / 0.842388029505; K .05 0.538521795397 / 0.553730212401 / 0.592008693063 / 0.485255584534; K .06 0.176149180783 / 0.159099508787 / 0.181628480633 / 0.118798458778. Identities: β 1 → Δ_atm = Δ_α; ρ 0 → Δ_bartlett = Δ_α; β 1, ν = 1e-12 → Δ_α = Δ_black; Δ_call − Δ_put = e^{−rT} for every convention | rtol 1e-7; identities atol 1e-12 |
| SB-G8 gamma, theta, rho | S1 K 100 α-fixed: gamma 0.0202515967444 (60-digit `Decimal` second difference, h_F 1e-5 and 1e-7·F agree to 12 digits; Revision 1's 0.0202515772 was 9.6e-7 low, Appendix C F6), theta −3.6261823806, rho −7.73416206577 (= −T·V) | rtol 1e-6; 1e-6; 1e-10 |
| SB-G9 vegas [Hagan / Black / ∂V/∂α / proportional] (MS-36) | S1: K 80 21.3498448372 / 21.6908128326 / 21.0940914876 / 25.1900382083; K 100 38.5218819854 / 38.5218819854 / 38.0604219408 / 38.5218819854; K 120 24.8302979192 / 25.7163123693 / 24.532851642 / 23.52340532. S2: K .04 0.0161983704312 / 0.0158037530337 / 0.0736106496233 / 0.0189860212707; K .05 Hagan = Black = 0.0280778670148; K .06 0.0165253548349 / 0.0183032276669 / 0.0750965728201 / 0.0169220470142. Call vegas = put vegas; `GreekVector.vega` is the Black vega with `vega_kind="sigma"` | rtol 1e-7 |
| SB-G10 rho_risk / nu_risk (MS-09 names) | S1 α-held: K 80 −0.619324042887 / 1.65412246216; K 100 0.433371172336 / 0.208660194088; K 120 1.64529310048 / −0.38907640049. S1 σ_ATM-held: K 80 −0.859509797305 / 1.5384774693; K 100 0 / 0; K 120 1.36595224888 / −0.523573847552. S2 α-held: K .04 −0.000456157714432 / 0.00121591762393; K .05 0.00014094914843 / 0.000396560293143; K .06 0.000789899662663 / 0.000375835360788. Call = put; `vanna` / `volga` are None | rtol 1e-7; ATM zeros atol 1e-9 |
| SB-G11 density check | f .0325, T 10, α .0873, β .7, ρ −.48, ν .47 (σ_ATM 0.250464; parameters as commonly cited from Hagan et al. 2014, the signs computed here): density < 0 for every grid K below K* = 0.0083494725 and > 0 above (21.067 at K = f), `passed` False, one `SABRDensityWarning`; `negative_intervals` ends are the **linearly interpolated zero crossings of the density between adjacent grid nodes** (never the first positive node: on the default n 401 grid the sign change falls between 0.0081915 and 0.0083884, a 2.4% gap); on n = 2001 the upper end equals the oracle's brentq root of the FD density (0.00834948); the MS-09 set and the β = 1 equity sets (F 100: T 1 and 5 with α .2, ρ −.5, ν .5; T 2, ρ −.7, ν 1) have no negative density over ±6 sd and no warning | signs exact; K* rtol 1e-3 (n 2001) |
| SB-G12 fit round trips | the MS-09 smile on K/f ∈ {.5, .6, .7, .8, .9, 1, 1.1, 1.25, 1.4, 1.6, 2}: `mode="atm"` from (ρ, ν) starts (0, .5), (.5, 1.5), (−.9, .05) and `mode="free"` recover (α, ρ, ν) (measured ≤ 6e-16, residual ≤ 1.1e-16); β 1 equity (F 100, T .5, α .2, ρ −.6, ν .8, K/F .7..1.3, given as the int `beta=1`); a missing, bool, None or non-numeric β raises naming beta; `density_check` runs after the fit; `sabr_model(beta=.5)` in `"atm"` mode without `sigma_atm` raises naming sigma_atm | atol 1e-10; exact |
| SB-G13 non-identifiability of β (spec §3.9) | β .5 truth (S2) quotes at the **5 strikes K = f·{0.8, 0.9, 1.0, 1.1, 1.25}**, `QuoteSet.from_arrays(..., weights="unit")`, `mode="atm"` with σ_ATM held at the β .5 smile's value, x0 (ρ, ν) = (0, 0.5), `n_starts=0`: fits at β 0 / β 1 give ρ̂ −0.1242 / −0.4419, ν̂ .3703 / .4415, max \|ΔIV\| 2.57 / 2.82 bp (≤ 3 bp). The values depend on the design (vega weights: −0.1256 / −0.4408; 10 strikes linspace(.8, 1.25): −0.1271 / −0.4393, and 3.01 bp under vega weights; `critic/r3_sabr.py`). Wide grid: the 11 SB-G12 strikes on [.5, 2.0], same settings: max \|ΔIV\| 36.5 / 36.7 bp (≥ 30 bp; ≥ 30 bp also under vega weights, 86.0 / 86.9) | ρ̂, ν̂ atol 1e-3; bp bounds as stated |
| SB-G14 SEs | `mode="free"` on the MS-09 smile plus iid N(0, 1e-4) IV noise from `default_rng(0)` on the 11 SB-G12 strikes, `weights="unit"`, `se="classical"`, x0 = the truth, `n_starts=0`: SE (α, ρ, ν) = (8.04e-6, 4.04e-4, 2.85e-4), corr(α, ν) −0.794. Second row, the default path (`weights="vega"`, `se="auto"` → HC1), same noise and start: (9.78e-6, 8.23e-4, 4.96e-4), corr(α, ν) −0.828 (`critic/r3_sabr.py`, `critic2/t_sabr_w.py`) | rtol 5e-2; corr atol 2e-2 |
| SB-G15 backbone | exact backbone σ = αF^{β−1} (T 0): β̂ = 0 and 0.5; with the S3 correction (α .03, ρ −.3, ν .4, T 2, F = linspace(.03, .07, 41)): β̂ −0.069371 (true 0) and 0.501650 (true .5); label "P" | atol 1e-6 |
| SB-G16 Hagan vs exact β = 1 (`slow`; `replication`, approximate) | f 100, T 1, α .2; oracle Romano-Touzi mixing (200k antithetic paths, 512 steps, seed 7): ρ 0, ν .3: K 70 / 90 / 100 / 110 / 140 exact 0.210160 / 0.202241 / 0.201428 / 0.202094 / 0.209256 vs Hagan 0.210431 / 0.202333 / 0.201500 / 0.202182 / 0.209507; ρ −.5, ν .5: K 70 / 100 / 125 / 140 exact 0.250819 / 0.199766 / 0.181779 / 0.180894 vs Hagan 0.253679 / 0.200104 / 0.181198 / 0.180270. Non-slow: ATM only, 50k paths, 512 steps | \|Δσ\| ≤ 5e-4 (ν√T .3), ≤ 4e-3 (ν√T .5); ATM ≤ 1e-3 |
| input policy | R1 shapes; F ≤ 0 or K ≤ 0 raise (message names shifted SABR as deferred); ±inf raises naming the argument; NaN → NaN with code `"nan_input"`; ρ = ±1, β ∉ [0, 1], α ≤ 0, ν < 0 raise; unknown delta convention / hold raise; no RuntimeWarning under `-W error` | exact |

---

## 7. `dlab.attribution.recalibration` and the calibrated-surface adapter (B6; gate G6)
Sources: SPEC_heston_pq_box_rates §2.3, §6 A6, §7 C8, §8 Phase 2; SPEC_GREEK_PNL_ATTRIBUTION §7.3 #8, §10.3 #6;
SPEC_DEFINED_OUTCOME_STRUCTURES §5.2; catalog HP.C09, GP.C20, DO.C03; IMPLEMENTATION_PLAN §2.2, §4 Phase 7;
conventions §8 (model_state_frozen: recalibration is P7), §9; Phase 4 contract §4; ERRATA HP-14, GP-11, GP-27, DO-03,
DO-06, DO-17, DO-20, DO-26. The adapter needs G1 (and G2 for calibrated sources); the decomposition needs G3; the
end-to-end check needs G4.

### 7.1 API
```python
# attribution/recalibration.py
RECAL_ORDERS = ("market_first", "calibration_first")
RECAL_GREEKS = ("price", "delta", "gamma", "vega_sqrt_v0", "theta", "dv0", "dtheta", "drho", "dxi", "dkappa")
@dataclass(frozen=True, kw_only=True)
class MarketState:
    S: float; r: float; q: float; asof: np.datetime64          # UTC instant (to_utc_instant)
@dataclass(frozen=True, kw_only=True, eq=False)
class RecalPositions:
    K: np.ndarray; expiry: np.ndarray; right: np.ndarray; units: np.ndarray   # (n,); units = signed n·M
    position_id: tuple[str, ...] | None = None
def recalibration_decomposition(positions, market0, market1, params0, params1, *, greeks=("price", "delta"),
                                order="market_first", taylor=True, allow_stale_params=False,
                                quad_tol=1e-12) -> RecalibrationResult
#   params*: HestonParams (Q) or a joint HestonFit (asof checked; a per-slice HestonFit raises naming params0 / params1,
#   RC2); tau_i = year_fraction(asof, expiry_i) at each state
#   (asof1 < asof0 or an expired position raises naming the argument); G = units x the per-share Greek from
#   heston.price_grid(..., greeks=True); value_of_subsets over the factors ("market", "calibration")
@dataclass(frozen=True, kw_only=True, eq=False)
class RecalibrationResult:
    greeks: tuple[str, ...]; position_id: tuple[str, ...]; order: str
    G00: Mapping[str, np.ndarray]; G11: Mapping[str, np.ndarray]; total: Mapping[str, np.ndarray]
    market_first: Mapping[str, Mapping[str, np.ndarray]]     # greek -> {"market", "calibration"}
    calibration_first: Mapping[str, Mapping[str, np.ndarray]]; shapley: Mapping[str, Mapping[str, np.ndarray]]
    order_gap: Mapping[str, np.ndarray]             # market_first.market - calibration_first.market
    taylor: Mapping[str, np.ndarray] | None; taylor_terms: Mapping[str, Mapping[str, np.ndarray]] | None
    taylor_residual: Mapping[str, np.ndarray] | None
    measure: str; units: Mapping[str, str]; diagnostics: Mapping[str, Any]
    def to_record(self) -> dict                   # §0.5 persistence (measure included)

# structures/marks.py (B6 replaces the stub body; same name, same __all__)
class CalibratedSurfaceAdapter:                   # a VolMarks (RC3)
    def __init__(self, source, *, tau, name="calibrated_surface")
    name: str; tau: float; forward: float; measure: str; model_id: str; strike_range: tuple[float, float] | None
    def __call__(self, K)                         # R1 sigma(K); K <= 0 / +-inf raise naming K; NaN -> NaN; masked raise;
                                                  # model source with a non-invertible price -> NaN + code (RC3)
    def shifted(self, dv) -> ShiftedMarks
#   source: anything with iv(K, tau), forward(tau), strike_range(tau) (a VolSurface) or with model_smile(K, tau),
#   forward(tau) (CalibrationResult, SliceFits, HestonFit, MertonFit, SABRFit); duck-typed, no module-level import
```
Rules. RC1–RC3. The Taylor term of a Greek G is Σ_p ∂G/∂p(m1, p0)·Δp over p ∈ (κ, θ, ξ, ρ, v0), with ∂G/∂p by central
bumps of the parameters through `price_grid` (the HE5 steps). The adapter's docstring states that `BSMarksPricer`
keeps its `"Q"` label while the marks carry the source label (the price is BS at the marks; GP-27).

### 7.2 Acceptance (tests/attribution/: test_recalibration.py, test_recalibration_nontautological.py, test_recalibration_end_to_end.py; tests/structures/test_calibrated_surface_adapter.py)

| check | content | tolerance |
|---|---|---|
| RC-G1 goldens | calls K 90 / 100 / 110, units 1, r .03, q .01; m0 = (S 100, τ .5), m1 = (S 102, asof + 1 day, so τ = .5 − 1/365); p0 = (κ 2, θ .04, ξ .5, ρ −.7, v0 .04), p1 = (2.3, .04, .5, −.65, .045). V(m0, p0) [12.775487646912, 5.729386845231, 1.484657728583]; V(m1, p0) [14.482343114541, 7.053964903916, 2.139687819788]; V(m0, p1) [12.873836186350, 5.963684263932, 1.769210147368]; V(m1, p1) [14.564503276482, 7.263231630173, 2.442105450343]. Market-first: market [1.706855467628, 1.324578058685, 0.655030091205], calibration [0.082160161942, 0.209266726257, 0.302417630555]. Calibration-first: calibration [0.098348539438, 0.234297418702, 0.284552418785], market [1.690667090133, 1.299547366241, 0.672895302975]. Shapley: market [1.698761278881, 1.312062712463, 0.663962697090], calibration [0.090254350690, 0.221782072479, 0.293485024670]. Order gap [0.016188377496, 0.025030692444, −0.017865211770] (architect re-ran the twelve V's with the repo Lewis oracle) | rtol 1e-9 |
| RC-G2 non-tautological (HP-14) | (1) params1 = params0 → calibration component 0 in both orders; (2) market1 = market0 → market component 0; (3) the order gap equals −∂²G/∂S∂v0·ΔS·Δv0 to first order: relative error ≤ 0.2 at (ΔS, Δv0) = (0.5, 1e-3) (measured 0.119 price, 0.077 delta) and halving ratio 2 ± 0.5 (0.119 → 0.061 → 0.031); (4) the Taylor residual is second order: ratio per halving of the parameter move ∈ [3.5, 4.5] (measured 3.880 / 3.867 / 3.879, then 3.938 / 3.931 / 3.939) at Δp = s·(Δκ .3, Δρ .05, Δv0 .005); at (m1, p0): dkappa [−0.041571532, 0.0640950759, 0.1756439403], dtheta [13.8955961219, 25.7185687936, 28.1785817961], dxi [0.4091263456, −0.9906060129, −2.1460191256], drho [−0.5659905419, −0.1126412087, 1.2994710083], dv0 [26.1837161737, 42.4594108473, 41.3899129498] (asserted at rtol 2e-6; committed HE5 bumps measured ≤ 2.1e-7); residual at s = 1 [−0.0079874322, −0.0166267903, −0.0221986667] asserted with **atol = 2e-6·Σ_p \|∂G/∂p·Δp\|** (≈ 5e-7; the residual is a difference of terms of size ≈ 0.25, so derivative errors of 2e-7 become 2.7e-6 of the residual: `t_rc_resid.py` measured 9.7e-7 / 2.72e-6 / 1.27e-6 relative with the library bumps, 3.9e-9 with the golden derivatives) | atol 1e-15·max\|G\|; as stated; derivatives rtol 2e-6; residual atol as stated |
| wiring | market + calibration = total in both orders and for Shapley (labelled a wiring check, not the acceptance) | rtol 1e-12 |
| RC-G3 end to end (after G4) | the FT-G2 design (5 slices T .1 / .25 / .5 / 1 / 2 × 8 strikes K = F·e^{z·0.2√T}) priced by the oracle at (m1, p0) and refitted with `fit_heston(..., scope="joint", x0=p0.as_kwargs(), n_starts=0)` (one start; a single slice would leave the 5-parameter refit unidentified, HP-30): \|calibration component\| ≤ 1e-8·\|G\|; the same design at (m0, p0 + Δv0 = .005): market 0 and calibration = G(m0, p0 + Δv0) − G(m0, p0) to the fit tolerance | 1e-8 relative; rtol 1e-6 |
| refusals (RC2) | P-labelled params; a `HestonFit` dated differently from its market state without `allow_stale_params`; a per-slice `HestonFit` (params None) raises naming params0 / params1; asof1 < asof0; unknown greek or order: each raises naming the argument; every component labelled `"Q-model:heston"`; `to_record()` carries `measure` | exact |
| adapter (RC3, DO.C03) | `isinstance(adapter, VolMarks)`; node strikes return node IVs; a spot change (another `BSMarksPricer` spot) leaves σ(K) unchanged; a strike outside the range raises naming K (surface `extrapolation=None`), `"flat"` returns the edge IV; R1; K ≤ 0 / ±inf raise naming K; NaN → NaN; masked arrays raise; `shifted(dv)` adds dv; a calibrated source (`SliceFits` of a Merton fit) gives σ(K) = `model_smile(K, τ)`; a model source at K = 0.01·F (price = forward intrinsic to ~1e-12) returns NaN with the `implied_vol` code, never a value; labels per RC3 (`"Q-model-free"`, `"Q-model:flat_wing"` for a flat-extrapolating surface, `"Q-model:<id>"`) | rtol 1e-12; exact |
| adapter plug solve | Ticket-A terms (`structures.fixtures.ticket_a_terms`) with `BSMarksPricer(..., marks=adapter, leg_marks={"deep": mock_skew()})` over a surface built from a chain generated by `mock_skew` (41 strikes over 0.5–1.5 L at one expiry, `"pchip"`, `extrapolation=None`), and `solve_plug(..., bracket=(1.01, 1.45))` (inside `adapter.strike_range`): the plug equals an independent brentq on the oracle's BS package value with σ(K) from the same interpolant and the same deep-leg vol (\|Δcap\| ≤ 1e-8 of the reference) and lies within 2 bp of the plug under the generating `mock_skew`; the DO-06 monotonicity pre-check still runs. By DO-26 the deep leg is forward intrinsic to ≤ 3e-8 for σ ≤ 0.8 (mock_skew gives 0.568 at 0.01·S0), so the deep mark does not move the plug | as stated |
| adapter limitation (documented) | the same pricer with the default bracket (1.01, 3.0)·L raises ValueError naming K and the surface range (SF6) mid-solve, because `BSMarksPricer` does not forward `strike_range` to `solve_plug`'s P6 guard (owner question 33); `marks=adapter` without a deep-leg mark raises ValueError naming K for the 0.01 L leg | exact |
| RC-G4 calibrated-surface equivalence (after G4; SPEC_DO §2.4 "calibrated-surface equivalence for European payoffs") | oracle-Lewis Heston quotes (κ 2, θ = v0 .0256, ξ .5, ρ −.7) on the mock market (spot 745.38, r .042, q .0118) at two slices, one of them Ticket A's T, 15 strikes over 0.7–1.4 L each; `fit_heston(scope="joint", x0=truth, n_starts=0)`; `CalibratedSurfaceAdapter(fit, tau=T)`; `BSMarksPricer(745.38, r, q, T, marks=adapter, leg_marks={"deep": mock_skew()})` vs `HestonPricer(745.38, r, q, T, **fit.params.as_kwargs())`: the buffer and cap leg prices agree (one path CF → IV → BS, the other the CF pricer: not tautological) and the Ticket-A plug / cap from the two pricers agree, both with `bracket=(1.01, 1.45)` | legs ≤ 1e-10·S; cap rtol 1e-8 |
| stub test replaced | the lead replaces `structures/test_marks.py::test_calibrated_surface_adapter_is_a_stub` **when B6 starts the adapter body** (a lead edit on B6's request, before B6's first legacy `tests/structures` run; §13.1), not at G6; `marks.__all__` unchanged | exact |

---

## 8. `dlab.rates.box_spreads` (B7; gate G7)
Sources: SPEC_heston_pq_box_rates §1.2, §1.4, §3.7, §5 (`BoxQuote`, `BoxRatePoint`), §6 A8, §7 (Confirmed 7, Proposed 4–5,
Unresolved 2 and 4), §9 Group 4; catalog HP.C13 (consumed), HP.C14; IMPLEMENTATION_PLAN §1.5 (curves), §2.2, §2.4, §4
Phase 7; conventions §1 (box / curve row), §4, §7; ERRATA HP-10, HP-15, HP-29. Gate G7 needs G0-rates only.

### 8.1 API
```python
# rates/box_spreads.py
BOX_SOURCES = ("quoted_spread_book", "complex_order_book", "box_index", "dealer_run", "option_chain")
FIRMNESS = ("firm", "last_sale", "indicative"); QUOTE_SIDES = ("bid", "ask", "mid", "trade")
TIERS = ("firm", "last_sale", "box_index", "dealer_run"); ASSEMBLIES = ("native_package", "leg_combined")
QC_FLAGS = ("invalid_price", "crossed", "nonpositive_rate", "below_r_min", "wide", "stale", "missing_leg",
            "american_early_exercise")
TAU_SOURCES = ("cash_flow_instants", "snapshot_tau"); PAIR_AGGREGATIONS = ("median", "tightest")
RATE_CONVENTION = "continuous_act365f"
BOX_RECORD_FIELDS = ("k1", "k2", "side", "package_price", "source", "firmness", "timestamp", "premium_settlement",
                     "payoff_settlement", "assembly", "style", "multiplier", "flags")   # the canonical file schema

@dataclass(frozen=True, kw_only=True)
class BoxQuote:                                   # value type; one side of one package
    k1: float; k2: float; side: str; package_price: float      # per share; NaN only with flag "missing_leg"
    source: str; firmness: str; timestamp: np.datetime64       # UTC instants (L1), all three required:
    premium_settlement: np.datetime64             # when the package premium settles (BX2; listed: trade + 1 bus. day)
    payoff_settlement: np.datetime64              # when the payoff D is fixed (AM / PM settlement instant, BX2)
    assembly: str = "native_package"; style: str = "european"; multiplier: float = 100.0
    flags: tuple[str, ...] = (); tau_source: str = "cash_flow_instants"
    D: float (property)                           # k2 - k1
    tau: float (property)                         # year_fraction(premium_settlement, payoff_settlement), ACT/365F
    # premium_settlement < timestamp or payoff_settlement <= premium_settlement raise naming the field;
    # source "option_chain" requires assembly "leg_combined" and firmness "firm"

@dataclass(frozen=True, kw_only=True)
class BoxConfig:                                  # owner question 20 (defaults)
    half_life_s: float = 1800.0; stale_after_s: float | None = 86400.0; wide_threshold: float = 0.005
    r_min: float = -0.05; positive_rate_regime: bool = False; pair_aggregation: str = "median"
    allow_american: bool = False

@dataclass(frozen=True, kw_only=True, eq=False)
class BoxRatePoint:
    payoff_settlement: np.datetime64; premium_settlement: np.datetime64; tau: float; tau_source: str
    rate_bid: float; rate_mid: float; rate_ask: float; convention: str        # borrow, mid, lend
    tier: str; sources_used: tuple[str, ...]; assembly: tuple[str, ...]; n_quotes: int; staleness_s: float
    qc_flags: tuple[str, ...]; measure: str; diagnostics: Mapping[str, Any]    # excluded counts by flag, pairs used,
                                                  # premium_settlements of the quotes used
    def to_record(self) -> dict                   # §0.5 persistence (measure, both instants)

@dataclass(frozen=True, kw_only=True, eq=False)
class BoxCurves:
    mid: DiscountCurve | None; bid: DiscountCurve | None; ask: DiscountCurve | None; pillars: np.ndarray
    origin: np.datetime64                         # the common premium settlement (curve time 0; BX8)
    measures: Mapping[str, tuple[str, ...]]; diagnostics: Mapping[str, Any]
    def to_record(self) -> dict

@dataclass(frozen=True, kw_only=True, eq=False)
class DeviationReport:
    tau: np.ndarray; curve_names: tuple[str, ...]
    rate_bid: np.ndarray; rate_mid: np.ndarray; rate_ask: np.ndarray            # (n,)
    delta_bid: np.ndarray; delta_mid: np.ndarray; delta_ask: np.ndarray         # (n_curves, n): r_box - curve rate
    measures: Mapping[str, tuple[str, ...]]; units: Mapping[str, str]; diagnostics: Mapping[str, Any]
    def to_record(self) -> dict

def box_payoff(S_T, k1, k2)                       # R1; (S-K1)+ - (S-K2)+ - (K1-S)+ + (K2-S)+ = K2 - K1
def box_rate(B, D, tau)                           # R1; -ln(B/D)/tau; NaN for NaN B or B <= 0 (never log of <= 0);
                                                  # +-inf in B, D or tau raises naming it (D-inf, no exemption)
def box_package_from_legs(c1_bid, c1_ask, c2_bid, c2_ask, p1_bid, p1_ask, p2_bid, p2_ask)   # R1 -> (bid, ask, mid)
def box_quotes_from_records(records) -> tuple[BoxQuote, ...]
#   records: an iterable of mappings with exactly the BOX_RECORD_FIELDS keys (instants as ISO-8601 UTC text, numbers as
#   JSON numbers, NaN as null, flags as a list); unknown or missing keys raise naming the record index and field;
#   stdlib json / numpy only (a pandas adapter, if ever, lives in data/io.py)
def boxes_from_snapshot(snapshot, *, premium_settlement=None, payoff_settlement=None, pairs="adjacent",
                        allow_american=False) -> tuple[BoxQuote, ...]
#   leg-combined bid / ask / mid quotes (BX3) per expiry and strike pair, source "option_chain", firmness "firm";
#   pairs "adjacent" (consecutive strikes with all four legs) | a sequence of (k1, k2) | a mapping tau -> sequence;
#   both instants given (premium: one UTC instant; payoff: an instant for a single expiry or a mapping tau -> instant)
#   -> tau_source "cash_flow_instants"; both None -> premium = asof, payoff = asof + tau, tau_source "snapshot_tau",
#   with tau carried from the snapshot (never re-derived from microsecond instants); exactly one None raises naming the
#   other; timestamp = snapshot.asof; missing legs -> NaN + flag
def box_rate_points(quotes, *, asof, config=BoxConfig()) -> tuple[BoxRatePoint, ...]   # one per payoff settlement, sorted
def box_curves(points, *, extrapolation="flat_forward") -> BoxCurves
def theo_deviation(points, curves, *, curve_origin=None, curve_measures=None) -> DeviationReport
#   curves: Mapping[str, DiscountCurve]; curve_origin None -> each curve is read as starting at the point's premium
#   settlement: delta = r_box - curve.zero(point.tau); curve_origin = a UTC instant (the curves' time 0): t_p =
#   year_fraction(curve_origin, premium_settlement), t_T = year_fraction(curve_origin, payoff_settlement), delta =
#   r_box - curve.forward_rate(t_p, t_T, "continuous"); t_p < 0 raises naming curve_origin
```
Rules. BX1–BX9. Each quote's τ = `year_fraction(premium_settlement, payoff_settlement)` (BX2); a payoff settlement at or
before asof raises naming the quote. Within one payoff settlement, quotes with different premium settlements (e.g.
last sales across a day boundary) each use their own τ before the tier rule combines rates; the point records the
latest premium settlement and lists all of them in diagnostics. A
`BoxQuote` with K1 ≥ K2, unknown side / source / firmness / assembly / style, non-finite strikes or None raises naming
the field. Deviations use `curve.zero(τ)` or `curve.forward_rate` (continuous ACT/365F) per `curve_origin`; a curve
quoted in another convention is built with `DiscountCurve.from_zero_rates(..., convention=...)` first. Literature magnitudes and the sign of box minus OIS / SOFR
are never test targets (HP-15); the economic decomposition categories are reporting labels only (no numeric split).

### 8.2 Acceptance (tests/rates/: test_box_math.py, test_box_assembly.py, test_box_qc.py, test_box_waterfall.py, test_box_curves.py, test_box_deviation.py, test_box_snapshot.py, test_box_input_policy.py)

| check | content | tolerance |
|---|---|---|
| BX-G10 payoff identity (HP-10) | `box_payoff` on S_T ∈ [0, 400] step 0.001 equals D (measured 7.1e-15); K1 ≥ K2, ±inf or None raise naming the argument | atol 1e-12·D |
| BX-G1 two-sided rates (HP-10) | D 20, τ .5, bid 19.50, ask 19.52: borrow 0.0506356160 (= −2 ln .975), lend 0.0485853851 (= −2 ln .976), width 20.5023 bp; display ACT/360 simple (182.5 days) through `convert_rate`: 0.0505795574 / 0.0485066247; borrow ≥ lend on random valid quote sets | rtol 1e-12 |
| BX-G2 conventions (wiring: no second formula in `rates/`) | 5% continuous: ACT/360 simple 30 d 0.04941654 (−5.835 bp), 91 d 0.04962372, 182 d 0.04993496, 1 y 0.05056875 (+5.688 bp), 2 y 0.05186511 (+18.651 bp); semiannual / "bey" 0.05063024 (+6.302 bp) | rtol 1e-12 |
| BX-G3 τ between the cash-flow instants (BX2) | a 30-day 5% box priced with the τ of 29 days reads +17.2414 bp, 31 days −16.1290 bp; AM (09:30 ET) vs PM (16:00 ET) payoff settlement −4.5139 bp; **premium leg**: a box with premium settling T+1 (τ_true 29 d) read from the trade instant (30 d) is −16.6667 bp, the same box with both `BoxQuote` instants set reads exactly 5%; **2-day error** (the weekend case: Monday trade, Friday expiry, premium Tuesday, payoff cash Monday): a box priced at τ_true 28 d and read with 30 d is −33.3333 bp; `BoxRatePoint` records `tau_source` "cash_flow_instants" and both instants; `premium_settlement` < `timestamp` or `payoff_settlement` ≤ `premium_settlement` raise naming the field | rtol 1e-12; exact |
| BX-G4 synthetic round trip (oracle BS legs) | S 100, K 90 / 110, τ .5, r 4.5%, q 1.5%, σ 20%: C1 12.703659626202, C2 2.592386213703, P1 1.448465491689, P2 10.892216823056; mid 19.555024743866728 = 20·e^{−0.0225}; \|r_box − r\| (measured 4.9e-17) over the 5 tenors τ ∈ {30, 91, 182, 365, 730}/365 (all ≥ 30 days); independent of q (q 5% moves the mid 3.2e-14) and σ; leg half-spread .05: ask 19.755024743867 → lend 0.024648794309, bid 19.355024743867 → borrow 0.065560422205. Below 30 days the four-leg cancellation dominates (`t_box_prec.py`: 2.3e-12 at 1–2 days, K 50 / 150), so any shorter tenor uses atol 1e-13 + 8·eps·max(leg)/(D·τ) | 1e-13 (τ ≥ 30 d); rtol 1e-10 |
| BX-G5 nonpositive rates (HP-29) | B 20.05, D 20, τ .5 → r −0.0049937604, finite, flagged `nonpositive_rate`, included; with `positive_rate_regime=True` excluded; B 20 → 0; B 19.999 → +0.0001000025; r −0.5% ↔ B 20.050062552116 round trip | rtol 1e-12; 1e-15 |
| QC flags (BX4) | each flag fires on a constructed case (B ≤ 0, NaN leg, crossed package, B ≥ D, r < r_min, width > threshold, age > `stale_after_s`, American with `allow_american`) and the exclusion rule of BX4 applies; a clean native-package set raises no flag; counts per flag reported | exact |
| BX-G9 leg-combined widths | D 20, r 4.5%, four legs × half-spread 0.05: rate widths 2442.4 / 811.3 / 209.2 bp at 30 / 91 / 365 days (all flagged `wide` at the default threshold) | rtol 1e-10 |
| waterfall (BX5, HP §9 Group 4) | tier non-mixing property (randomized quote sets: a lower tier never enters when a higher tier has a valid quote; `sources_used` names exactly one tier); last-sale weights w(h) = 0.5, w(2h) = 0.25; stale firm quotes fall through to the next tier; within-tier rules (best bid / best ask, weighted mean, latest level, median) on hand cases | exact; rtol 1e-12 |
| point-in-time | quotes with timestamp > asof are ignored and counted; perturbing such a quote leaves every output unchanged | atol 1e-15, rtol 0 |
| pair aggregation (BX6) | two pairs at one settlement: `"median"` and `"tightest"` per the rule | exact |
| BX-G6 curves | D 25, zero rates [4.30, 4.40, 4.45, 4.35, 4.10]% at [30, 91, 182, 365, 730]/365 → box mids [24.911799788073, 24.727252163015, 24.451383123087, 23.935813852274, 23.031798967409]; `box_curves` round trip zero(τ_i) = r_box,i (measured 4.2e-16); log-linear zero at 120 days 0.044241666667; forward 91 → 182 days 0.045000000000; bid-curve zero ≥ ask-curve zero at every pillar; a pillar with B > D (20.05 on D 20) passes with `NegativeForwardWarning` (`pytest.warns`), B = D gives a zero rate and no warning; `BoxCurves.origin` is the points' common premium settlement and points with two different premium settlements raise naming points | atol 1e-14; rtol 1e-12; exact |
| BX-G7 theo deviation (HP-10) | curve 4.30% simple ACT/360 at 91 days (`from_zero_rates(..., convention="simple_act360")`) → 0.043361986483 continuous; a box at 4.40% continuous → Δ = +6.3801 bp (decimal 6.3801e-4); the naive mixed-basis difference (+10 bp) is a negative control; forward-starting read: with `curve_origin` one business day before the premium settlement, Δ = r_box − curve.forward_rate(t_p, t_T) (oracle), and a flat curve gives the same Δ under both origins; `curve_origin` after the premium settlement raises naming curve_origin | rtol 1e-12; exact |
| style guard (BX1) | an American snapshot raises naming style; `allow_american=True` flags every point `american_early_exercise`; the docstring cites the BX-G8 evidence (oracle CRR-4000: −361.94 bp; K 95/105, T .25 box 10.08750296 > D) | exact |
| snapshot adapter | a `bs_chain` snapshot with expiries τ ∈ {30, 91, 365}/365 round-trips r through `boxes_from_snapshot` (both instants None: `"snapshot_tau"`, τ carried from the snapshot) → `box_rate_points` (mid); quotes carry source `"option_chain"`, assembly `"leg_combined"`, tier firm; missing and crossed rows are flagged, never dropped silently; exactly one of the two instants given raises; R1 for the kernels | atol 1e-13 + 8·eps·max(leg)/(D·τ) |
| loaders (HP §8 Phase 3 "file-based fixtures", HP.C14 "file/SQL loaders") | `box_quotes_from_records(json.load(...))` on the synthetic fixture `tests/rates/fixtures/box_quotes_synthetic.json` (B7; every source, tier, side and flag; firm / last-sale / box-index / dealer-run quotes at three payoff settlements, one future-dated quote) reproduces the hand-built `BoxQuote` set field by field; the waterfall tests run on it; a missing or unknown key raises naming the record index and field; NaN round-trips as null | exact |
| labels and input policy | every rate `"traded"`; curve pillars `"traded"`, interpolated `"Q-model-free"`; deviations (box, curve label); every `to_record()` carries a valid measure label and survives `json.dumps`; invalid config values raise naming the field; `box_rate(inf, 20, .5)`, `box_rate(19.5, inf, .5)` and `box_rate(19.5, 20, inf)` raise naming B / D / tau (D-inf), `box_rate(nan, 20, .5)` and `box_rate(-1, 20, .5)` give NaN; a `BoxQuote` with `package_price` +inf is flagged `invalid_price` by `box_rate_points` (never raised from the kernel) | exact |

---

## 9. Monte Carlo delta / gamma control variates and the SE ladder (B8; gate G8)
Sources: SPEC_DERIVATIVES_LAB §3.3 (delta-hedge CV, gamma CV, both rights; bug #4), §4 item 7, §6.3, §9; catalog
MS.C09; IMPLEMENTATION_PLAN §4 Phase 5 deviation 1, §4 Phase 7; TR-P5-01 note; conventions §5, §7; owner decision R3;
ERRATA MS-05, MS-10, MS-31, MS-38. Gate G8 needs G0-mc only.

### 9.1 API (appended to `models/paths.py`)
```python
CV_ESTIMATORS = ("plain", "antithetic", "delta_cv", "delta_gamma_cv", "combined"); CV_BETAS = ("fixed", "regression")
def hedge_cv_price(S, K, T, r, sigma, q=0.0, right="call", *, n_steps, n_paths=100_000, estimator="delta_gamma_cv",
                   beta="fixed", hedge_sigma=None, seed=DEFAULT_SEED, batch_size=None) -> PricingResult
#   K scalar or 1-D (R1 over K); S, T, r, sigma, q scalars (arrays refused, as simulate_paths); measure "Q",
#   model_id "paths:hedge_cv:<estimator>"; stderr per strike; diagnostics: n_steps, betas, beta_source, cv means and SEs,
#   streams, seed (R3), estimator, code ("degenerate_sample" when CV5 applies)
def se_ladder(S, K, T, r, sigma, q=0.0, right="call", *, n_steps, n_paths=100_000, estimators=CV_ESTIMATORS,
              beta="fixed", seed=DEFAULT_SEED, batch_size=None) -> SELadder
@dataclass(frozen=True, kw_only=True, eq=False)
class SELadder:
    estimators: tuple[str, ...]; price: np.ndarray; stderr: np.ndarray; vrf: np.ndarray    # (m,) or (m, nK)
    beta: Mapping[str, tuple[float, float]]; beta_source: str; n_paths: int; n_steps: int
    sampling: Mapping[str, str]                   # "independent" | "antithetic pairs" per estimator
    seed_info: Mapping[str, Any]; measure: str; units: Mapping[str, str]; diagnostics: Mapping[str, Any]
```
Rules. CV1–CV5. Antithetic pairs are path i and path i + n_paths/2 with negated normals (the `simulate_paths` layout);
`n_paths` must be even for antithetic rungs (ValueError naming n_paths). Memory per batch (b, nK) as `path_expectation`;
results do not depend on `batch_size`.

### 9.2 Acceptance (tests/paths/: test_hedge_cv.py, test_gamma_cv.py, test_se_ladder.py, test_hedge_cv_bug04.py, test_hedge_cv_input_policy.py)
Cell: S = K = 100, T 1, r .08, q .03, σ .25 (BS call 11.97141506, put 7.23849635) unless stated.

| check | content | tolerance |
|---|---|---|
| CV-G1 MS-05 per-path sd (200k paths `slow`; 50k non-slow at rtol 5%) | call N 4: plain 17.986, Δ-CV 3.733, Δ+Γ 1.731; N 12: Δ-CV 2.238, Δ+Γ 0.735; N 52: plain 18.067, Δ-CV 1.103, Δ+Γ 0.2332; put N 52: plain 10.539, Δ-CV 1.103, Δ+Γ 0.2376; the spec-literal negative control (e^{−rT}payoff − cv) N 52: 1.839 call, 1.414 put; every estimator's mean within z_B of BS (measured \|z\| ≤ 1.25) | rtol 3%; z_B(cells, .01) |
| unbiasedness (non-tautological) | E[cv1] = E[cv2] = 0 within z_B for an adapted Δ, Γ at a hedge vol 0.20 ≠ σ 0.25; the fixed-β estimators stay unbiased there | z_B |
| CV-G2 regression β (`beta="regression"`, flagged) | Δ-CV β1 1.02156 / 1.00704 / 1.00156 at N 4 / 12 / 52 (put .98057 / .99346 / .99891); Δ+Γ (b1, b2) call (0.96232, 0.45163), (0.98748, 0.47929), (0.99717, 0.49525); put (1.09386, 0.45815), (1.03197, 0.48232), (1.00744, 0.49592); the fixed-β Δ+Γ sd within 10% of the regression sd at N ≥ 12. The β goldens are themselves one MC estimate each (seed sd of β1 at N 4: 0.0013–0.0015, `r3_mccv_beta.py`), so the Δ-CV β1 band is **\|β̂1 − β1,gold\| ≤ z_B(6, .01)·√(SE_lib² + SE_gold²)** with SE_lib = `diagnostics["beta_se"]` and SE_gold the oracle's OLS SE on its own sample (200k paths each; `slow`; the non-slow version runs N 12 and 52 at 50k paths with the same rule) | β1 SE-scaled as stated; Δ+Γ ±0.01 |
| CV-G3 SE ladder (MS-38; N 52, M 100k, `slow` if > 5 s with a 20k non-slow version) | measured VRF (anti / Δ-CV / Δ+Γ / combined): ATM call 1.8 / 268 / 5762 / 5666; ATM put 1.9 / 92 / 1911 / 1953; K 80 call 5.2 / 1213 / 21936 / 23872; K 120 call 1.2 / 111 / 2463 / 2606; K 80 put 1.1 / 43 / 756 / 862. Assert only: VRF_anti ≥ 1.05 on the ATM / ITM cells; VRF_Δ-CV ≥ 20; SE_Δ-CV / SE_Δ+Γ ≥ 2; VRF_combined / VRF_Δ+Γ ∈ [0.9, 1.25] **in the 100k `slow` test only** and ∈ [0.75, 1.35] in the 20k non-slow test (the ratio's sampling sd is 0.064 at 20k, min 0.885 over 12 seeds; 0.031 at 100k, min 0.932; `r3_ladder_ratio.py`), never "combined < Δ+Γ"; log-log slope of SE vs M for Δ+Γ ∈ [−0.55, −0.45]. The robust orderings (VRF_Δ-CV ≥ 20, SE_Δ-CV / SE_Δ+Γ ≥ 2) are asserted at both sizes | as stated |
| bug #4 | calls and puts through every estimator and β mode; Δ_put = e^{−qτ}(N(d1) − 1) | z_B |
| wiring | the plain rung equals `path_expectation` (GBM, μ = r − q, measure "Q") on the same seed and batch layout | rtol 1e-12 |
| CV5 degeneracy (MS-31) | S 100, K 110, T 1000, σ .4, 20k paths: NaN with code `"degenerate_sample"` (σ√T 12.6 ≥ Φ⁻¹(1 − 1/20000)), never a plausible number; σ = 0, T ≤ 1e-12 and S = 0 give the closed-form limits with SE 0 | exact |
| R1 / R3 / D-inf | K scalar → floats, (1,) stays (1,); `seed=None` replays from `diagnostics["seed"]`; batch-size invariance; ±inf raises naming the argument; odd `n_paths` with an antithetic rung raises; existing `paths` tests and the Asian goldens unchanged | exact |

---

## 10. `dlab.varswaps.convexity`, VS Figure 5 and the Phase 7 notebook (B9; gates G9a, G9)
Sources: SPEC_variance_swaps §1.1 item 6, §3.7, §4 Figure 5, §6.6, §8 Phase 3–4; catalog VS.C11, VS.C13, VS.C16 (F5);
IMPLEMENTATION_PLAN §4 Phase 5 deviation 9, §4 Phase 7; TR-P5-47, TR-P5-48, TR-P5-30; ERRATA VS-08, VS-10, VS-12, VS-14,
VS-19, VS-20, VS-24, HP-03. G9a needs G0-volswap (and G3a: tests pass `HestonParams`); wave 3 (G9) needs G4, G5, G7,
G9a.

### 10.1 API
```python
# varswaps/convexity.py (replaces the G0 stub)
BASIS = "continuous_qv_act365f"; TAYLOR_UNRELIABLE_SD_OVER_MEAN = 0.5
def cir_laplace(s, *, kappa, theta, xi, v0, T)   # R1 over s >= 0: E[exp(-s int_0^T v dt)] (VC2); s = 0 -> 1.0 exactly
def integrated_variance_moments(*, kappa, theta, xi, v0, T) -> IVMoments
#   E int v = theta T + (v0 - theta)(1 - e)/kappa;  Var int v = (2/kappa){c0[T - (1-e)/kappa] + c1[(1-e)/kappa - T e]
#   + c2 (1-e)^2/(2 kappa)}, e = exp(-kappa T), c0 = theta xi^2/(2 kappa), c1 = xi^2 (v0 - theta)/kappa,
#   c2 = xi^2 (theta/2 - v0)/kappa (reduces to ERRATA HP-03's form at v0 = theta)
def vol_swap_strike(T, *, params=None, kappa=None, theta=None, xi=None, v0=None, rho=None) -> VolSwapStrike
#   exactly one of params (duck-typed: kappa, theta, xi, v0[, rho]) or the scalars; rho ignored (VC1)
def brockhaus_long(k_var, var_sigma2, *, k_var_measure="Q-model:heston", var_measure="Q-model:heston") -> BrockhausLong
#   k_var in vol pts, var_sigma2 = Var(sigma_R^2) in var pts^2: K_vol ~ K_var - Var/(8 K_var^3) [H]
def discrete_monitoring_ratio(n_obs)             # R1: sqrt(2/N) Gamma((N+1)/2)/Gamma(N/2) via gammaln (VS-24) [X]
def capped_variance_expectation(T, cap, *, params=None, kappa=None, theta=None, xi=None, v0=None, rho=None,
                                contour=None) -> CappedVariance       # cap c: decimal annualized variance [X] (VC6)
#   E[(c - X)+] = (1/pi) int_0^inf Re[L(z/T) e^{zc}/z^2] du, z = a + iu, a = contour (default 2/c); E min(X, c) =
#   c - E[(c - X)+]; cap value = E X - E min(X, c)

@dataclass(frozen=True, kw_only=True, eq=False)
class IVMoments:
    mean_int_v: float; var_int_v: float; e_x: float; var_x: float; measure: str; units: Mapping[str, str]
@dataclass(frozen=True, kw_only=True, eq=False)
class VolSwapStrike:
    k_vol: float; k_var: float; convexity: float              # vol pts (k_var = 100 sqrt(E X) via conventions)
    e_sqrt_x: float; e_x: float; var_x: float; sd_over_mean: float
    brockhaus_long: float; taylor_unreliable: bool            # [H] comparison, never the reported strike
    basis: str; model_dependent: bool; measure: str; units: Mapping[str, str]; diagnostics: Mapping[str, Any]
@dataclass(frozen=True, kw_only=True, eq=False)
class BrockhausLong:
    k_vol: float; adjustment: float; sd_over_mean: float; taylor_unreliable: bool
    model_dependent: bool                         # always True (VS §3.7, VS.C11)
    tag: str                                      # "[H]"
    measures: Mapping[str, tuple[str, ...]]; units: Mapping[str, str]
@dataclass(frozen=True, kw_only=True, eq=False)
class CappedVariance:
    cap: float; e_min: float; cap_value: float; cap_value_var_pts: float; e_x: float; contour: float
    measure: str; units: Mapping[str, str]; diagnostics: Mapping[str, Any]

# viz/varswaps.py (append F5 only; matplotlib imported inside the plot function)
def vs_jensen_gap_data(*, kappa=2.0, theta=0.04, v0=0.04, T=1.0, xi=None, atm_iv=True) -> VsJensenGapData
#   xi None -> linspace(0.05, 1.2, 24); fields xi, k_var, k_vol_exact, k_vol_bl, gap_exact, gap_bl, atm_iv (rho = 0
#   Heston ATM IV via heston.price + implied_vol, vol pts; None when atm_iv=False), feller_xi = sqrt(2 kappa theta),
#   caption (every parameter named; no hand-typed numbers), measures, units
def plot_vs_jensen_gap(data, *, ax=None, path=None)

# viz/calibration.py [N] (prefix cal_; lazy matplotlib) and notebooks/q_calibration.py [N]
#   cal_smile_fit_data / plot_cal_smile_fit (market vs model IV per slice and residuals; any fit result),
#   cal_identifiability_data / plot_cal_identifiability (cond_n and relative SEs: per-slice vs joint Heston),
#   cal_sabr_density_data / plot_cal_sabr_density, cal_sabr_deltas_data / plot_cal_sabr_deltas (four conventions vs K),
#   cal_bug15_data / plot_cal_bug15 (FT-G5 SE comparison), cal_box_curve_data / plot_cal_box_curve (two-sided synthetic
#   box rates and deviation by tenor); each *_data returns a frozen dataclass with measures, units and a caption
```
Rules. VC1–VC7. `vol_swap_strike` at ξ = 0 returns K_vol = K_var exactly (no quadrature). Every quadrature runs inside
`np.errstate(all="ignore")`; an `IntegrationWarning` from `quad` is caught and turns the result into NaN with a
diagnostic (never a silent number; the RV-24 precedent). The notebook `notebooks/q_calibration.py` writes
`docs/figures/calibration/` (`cal_f1_sabr_fit_density.png`, `cal_f2_sabr_deltas.png`, `cal_f3_merton_fit.png`,
`cal_f4_heston_identifiability.png`, `cal_f5_bug15_se.png`, `cal_f6_box_curve.png`) from synthetic data with fixed
seeds, prints the Forde-Jacquier table and the MC SE ladder table (the ladder chart is P8, §14), and honours
`$DLAB_FIGURE_DIR`. `notebooks/variance_swaps.py` gains an F5 section writing
`docs/figures/variance_swaps/vs_f5_jensen_gap.png`.

### 10.2 Acceptance (tests/varswaps/: test_convexity_laplace.py, test_convexity_moments.py, test_vol_swap_strike.py, test_brockhaus_long.py, test_discrete_floor.py, test_capped_variance.py, test_convexity_mc.py, test_convexity_input_policy.py; tests/viz/: test_varswaps_f5_plot_data.py, test_varswaps_f5_figure.py, test_calibration_plot_data.py, test_calibration_figures.py, test_q_calibration_notebook.py)

| check | content | tolerance |
|---|---|---|
| VC-G1 exact K_vol (VS-08) | κ 2, θ = v0 .04, T 1: ξ .05 19.985155143; .1 19.940964200; .2 19.769431; .4 19.162189953; .6 18.360817; .8 17.507636595; 1.0 16.674608; 1.2 15.891340768 vol pts (architect re-ran .1 / .4 / .8 / 1.2); K_var 20 | rtol 1e-9 |
| VC-G2 Brockhaus-Long (VS-08 clarification) | with the exact Var: 19.985127 / 19.940507 / 19.762027 / 19.048109 / 17.858245 / 16.192436 / 14.050682 / 11.432982 on the VC-G1 grid; sd(X)/E(X) 0.0771 / 0.1543 / 0.3085 / 0.6171 / 0.9256 / 1.2341 / 1.5426 / 1.8512 → `taylor_unreliable` from ξ .4; BL ≤ exact + 1e-7 vol pts on κ ∈ {1, 2}, θ .04, v0 ∈ {.04, .09}, T ∈ {.25, 1}, ξ ∈ [.05, 1.2] (not a strict sign: at κ 1, v0 .09, T .25 BL exceeds exact by 1.7e-8 / 2.0e-8 vol pts at ξ .05 / .1, below exact's own rtol-1e-9 accuracy of ≈ 2.9e-8; VS-08 clarification, `r3_bl_sign2.py`); every `BrockhausLong` has `model_dependent` True and `tag` "[H]" | rtol 1e-9 (vs oracle); +1e-7 vol pts; exact |
| VC-G3 moments | Var∫v (ξ .4, v0 = θ) 6.092101976231e-4 (= the HP-03 form); v0 .09: 1.0495534257879e-3; E∫v .04; the closed form equals the oracle double integral and −d ln L/ds at 0 | rtol 1e-12; rtol 1e-9 |
| VC-G4 v0 ≠ θ and other cells | κ 2, θ .04, v0 .09, T 1: K_var 24.822695; K_vol 24.769330 / 24.032405 / 22.307794 / 20.493672 (ξ .1 / .4 / .8 / 1.2); T .25, v0 = θ: 19.963637 / 19.433221 / 18.036069 / 16.472952; κ 1: 18.567912 / 16.145631 (ξ .4 / .8) | rtol 1e-9 vs oracle |
| VC-G5 ξ → 0 (VS-24 continuous part) | gap/ξ² → 5.9493 (5.94647 at ξ .025, 5.93794 at .05); slope 2 of the gap in ξ (`loglog_slope`); ξ = 0 gives K_vol = K_var exactly | 1%; ±0.05; rtol 1e-15 |
| VC-G6 discrete floor (VS-24) | `discrete_monitoring_ratio` at N 21 / 63 / 252: 0.9881702533 / 0.9960397751 / 0.9990084310; Brockhaus-Long with Var = 2σ⁴/N (σ 20%): 19.761905 / 19.920635 / 19.980159 | rtol 1e-12; rtol 1e-9 |
| Jensen and ρ (VS-19, VC1) | K_vol ≤ K_var on the VC-G2 grid with gap ≥ 1.4e-2 vol pts at every ξ ≥ .05 (the smallest exact gap is 0.014845 at ξ .05: 20 − 19.985155143) and gap ≥ 0.95·5.9493·ξ² vol pts for ξ ≤ .2 (the VC-G5 coefficient; gap/ξ² is 5.938 / 5.904 / 5.764 at ξ .05 / .1 / .2 from VC-G1, so a 0.99 factor would fail at ξ .2); at ξ → 0 gap ≥ −1e-12; identical results for ρ ∈ {−0.9, 0, 0.9}; a Feller-violating set (ξ 1.2) is finite with a Feller diagnostic | exact |
| VC-G7 exact-CIR simulation (`slow`) | oracle noncentral-χ² transitions, 40k paths × 200 steps, Simpson ∫v, E X as a control variate, seeds 2001 / 2002: ξ .4 19.15473 ± 0.00534, 19.16661 ± 0.00523; ξ .8 17.50604 ± 0.01405, 17.51915 ± 0.01404; ξ 1.2 15.90227 ± 0.02171, 15.90104 ± 0.02136 vs the library's exact K_vol | z ≤ z_B(6, .01) |
| VC-G8 Carr-Lee (VS-10) | ρ 0, κ 2, θ = v0 .04, T 1, S = K = 100, r = q = 0: ATM IV (`heston.price` + `implied_vol`) 19.153792 / 17.481919 / 15.847032 vol pts at ξ .4 / .8 / 1.2; \|ATM IV − K_vol\| ≤ 0.05 for ξ ≤ .8 (0.0084 / 0.0257) and ≤ 0.06 at ξ 1.2 (0.0443) | as stated |
| VC-G9 capped variance (VS-14 cap level) | c = (2.5 × 20 vol pts)² = 0.25 decimal: cap value E[(X − c)+] = 3.3215396e-7 (ξ .4), 6.1099313e-4 (ξ .8), 3.5433995e-3 (ξ 1.2; 35.4340 var pts); E min(X, .25) at ξ 1.2 = 0.036456600477 (MC 0.03631883 ± 0.00027291); cap at the mean c = .04: E min = 0.030647436786 / 0.023757432184 / 0.019206900881; contours a ∈ {1, 2, 5}/c agree (2.4e-13 absolute, readers; ≤ 5e-15, critic); c → ∞ gives E X; `mark_variance_swap` unchanged (its `CAP_REASON` tests stay green). The cap value is E X − E min(X, c), so a small cap value carries the absolute error of an O(0.04) quantity: the critic's contours move the ξ .4 value by 5e-15, i.e. 1.5e-8 relative (Appendix C F12) | rtol 1e-10 for values ≥ 1e-6; atol 1e-13 for values < 1e-6; contour agreement atol 1e-12 |
| input policy | κ ≤ 0, θ ≤ 0, v0 < 0, ξ < 0, T ≤ 0, ±inf, None raise naming the argument; `params` together with scalars raises; a Q `HestonParams` is accepted and a `"P"` one (`to_p(lam)`) raises naming params in `vol_swap_strike`, `capped_variance_expectation` (and through them the moments); `cir_laplace(0.0, ...) == 1.0` exactly and s = 0 inside an array gives 1.0 with no RuntimeWarning; R1 for `cir_laplace` and `discrete_monitoring_ratio`; the P5 varswaps unit-literal hygiene scan passes on `convexity.py`; `varswaps` still imports no `exposure` / `structures` | exact |
| F5 plot data | `vs_jensen_gap_data` equals the oracle table (k_vol, BL); `atm_iv` matches the oracle Lewis ATM IV; the caption names every parameter; importing `dlab.viz.varswaps` loads no matplotlib | rtol 1e-9; rtol 1e-8 |
| F5 figure | `plot_vs_jensen_gap` saves a PNG with its caption (skips without matplotlib, reason "missing extra: matplotlib") | exact |
| calibration plot data and figures | every `cal_*_data` equals the library / oracle values it plots (e.g. the SABR delta curves equal `sabr.price` deltas; the identifiability bars equal `identifiability` outputs); figures save; `notebooks/q_calibration.py` runs from a clean env with fixed seeds into a scratch `$DLAB_FIGURE_DIR` | rtol 1e-12; exact |

---

## 11. Lead integration tests (gate G10)
- **`tests/infra/test_p7_imports.py`.** Fresh-interpreter import of `dlab.calibration`, `dlab.rates`, `dlab.vol.surface`,
  `dlab.vol.sabr`, `dlab.attribution.recalibration`, `dlab.varswaps.convexity`, each first; `import dlab` loads
  `calibration` and `rates` and never `dlab.viz`, matplotlib or pandas. The §1.3 import-graph rules. No package
  re-exports a function under one of its own submodule names (calibration: least_squares, heston, merton, sabr,
  synthetic; rates: box_spreads; vol: implied, surface, sabr; varswaps: convexity); packages import their submodules
  but do not list them in `__all__` (only `dlab.models` and `dlab.greeks` keep submodule names there). The P3 / P4 / P5
  / P6 import pins stay green (G0 stub and the §13.1 targeted edits). viz names unique (`cal_` prefix; F5 `vs_` names).
- **`tests/infra/test_p7_labels.py`.** Smoke run of every new result type: a valid `measure` or `measures` (never
  both), a units entry for every numeric field, `measures` keys name fields, `eq=False` on result types (the §0.5 value
  types exempt), every `CalibrationResult` / `SliceFits` label built from `"Q-model:" + model_id`; **every
  `to_record()` (§0.5 persistence list) is JSON-serializable and carries a valid `measure` / `measures` entry** (HP §9
  Group 4 "no row written without a measure tag").
- **`tests/infra/test_p7_contract.py`.** The exit test, written from this contract's text:
  - R1 / D-inf / D-measure / R3 for every new public function of the §0.5 R1 scope and every seeded function
    (scalars → floats; (1,) stays (1,); ±inf raises naming the argument, with no named exemption; `seed=None` replays
    from the recorded seed);
  - unchanged signatures (inspect) of `heston.price`, `heston.price_mc`, `monte_carlo.price`, `paths.simulate_paths`,
    `paths.path_expectation`, `vol.implied_vol`, `varswaps.mtm.mark_variance_swap`, `structures.roll.solve_plug`;
  - the Appendix A goldens re-asserted from `_p7_oracle` (not from the builders' tests);
  - the point-in-time checks (CH10 warm start, RC2 recalibration asof, BX4 future-dated quotes);
  - the measure rule for parameters: every P7 function taking Heston `params` except `simulate_paths` refuses a `"P"`
    `HestonParams` naming params (`price_grid`, `vega_report`, `long_maturity_atm_vol`, `vol_swap_strike`,
    `capped_variance_expectation`, `recalibration_decomposition`);
  - the CH3 "every keyword explicit" rule (an AST check of the `least_squares` call in `calibration/least_squares.py`).
- **`tests/infra/test_p7_test_hygiene.py`** (the R5-07 rule, carried): it covers `tests/{calibration,rates,heston}/`, the
  P7 files in `tests/{vol,paths,varswaps,attribution,structures,viz,catalog}/` and `tests/infra/test_p7_*.py`:
  `pytest.importorskip` only names an optional third-party extra, never `dlab.*`; every skip reason starts with
  "data-gated" (runbook), names a missing installed extra, or names a G-gate (the §1.3 vacuity skips, deleted at G10).
- **Full suite** on both venvs with `-W error::RuntimeWarning`, then `tools/trace_check.py`. No `tests/infra` failure is
  expected at any point from G0 to G10.

## 12. Lead close-out (gate G10): exports, docs, deviations
- **Exports.**
  - `calibration/__init__`: submodules plus `QuoteSet, ModelSpec, CalibrationProblem, calibrate, CalibrationResult,
    SliceFits, StartRecord, identifiability, IdentifiabilityReport, IdentifiabilityWarning, latin_hypercube,
    model_chain, HESTON_BOUNDS, HESTON_BOUNDS_EQUITY, heston_model, fit_heston, HestonFit, MERTON_BOUNDS, merton_model,
    merton_start, fit_merton, MertonFit, jump_mean_multiplier, sabr_model, fit_smile, SABRFit`.
  - `rates/__init__`: `BoxQuote, BoxConfig, BoxRatePoint, BoxCurves, DeviationReport, box_payoff, box_rate,
    box_package_from_legs, box_quotes_from_records, boxes_from_snapshot, box_rate_points, box_curves, theo_deviation`.
  - `vol/__init__`: `implied_vol, REASON_CODES` plus `build_surface, VolSurface, SurfaceSlice, ArbitrageReport,
    SurfaceArbitrageError, skew_spot_vol_beta, smile_dynamics_beta, snapshot_content_id, SABRParams, hagan_vol,
    hagan_atm_vol, alpha_from_atm` (`vol.sabr.price` stays namespaced).
  - `varswaps/__init__`: appends `cir_laplace, integrated_variance_moments, IVMoments, vol_swap_strike, VolSwapStrike,
    brockhaus_long, BrockhausLong, discrete_monitoring_ratio, capped_variance_expectation, CappedVariance` (targeted edit
    of `VARSWAPS_EXPORTS` in `infra/test_p5_imports.py`).
  - `attribution/__init__`: imports `recalibration` last and appends `recalibration_decomposition,
    RecalibrationResult, MarketState, RecalPositions` (targeted edit of `INIT_ORDER` in `infra/test_p3_imports.py`).
  - `dlab.models.__all__` unchanged (the new Heston and paths names live in their modules).
  - `dlab/__init__`: `from . import calibration, rates` after Phase 6's packages; `__all__` appends them in that order
    (right after "roughvol", before "Option": re-read at G0; the P6 pin checks the four names after "structural" only). `viz/__init__` `_EXPORTS` gains the `cal_*` names at G10; **the F5 names
    were added at G9 in one lead edit together with `viz/varswaps.__all__` and `VIZ_P5_EXPORTS["varswaps"]`**
    (`infra/test_p5_imports.py::test_viz_phase5_names_are_unique_and_map_to_their_defining_submodule` pins
    `sorted(viz.varswaps.__all__) == VIZ_P5_EXPORTS["varswaps"]` and `_EXPORTS[name] == "varswaps"` for every listed
    name, so the three must move together). Targeted edit of `infra/test_repo_hygiene.py` (facade list gains
    `calibration`, `rates`).
- **`CHANGELOG.md` v0.8.0.** New packages and modules; behaviour changes: none to existing functions
  (`heston.price`, `heston.price_mc`, `monte_carlo.price`, `implied_vol`, `mark_variance_swap` unchanged and pinned),
  `structures.marks.CalibratedSurfaceAdapter` is functional (was a stub), the bug-#15 catalog test is real,
  `varswaps.__all__` gains the convexity names; the ERRATA additions and count changes; known limitations (per-slice
  Heston identifiability; Euler bias under Feller violation; proportional carry only in the calendar check; flat wings
  are a model choice; the Hagan expansion's validity limits; the recalibration split is order-dependent and labels
  genuine IV moves "calibration"; the SE formulas are local (Jacobian) approximations; continuous-monitoring K_vol;
  the T-bill BEY gap; leg-combined box widths; no box feeds); the owner questions §15.
- **`IMPLEMENTATION_PLAN.md`.** Tracker row 7 complete (version, test counts on both numpy); header and §1.4 counts;
  §7 Heston row amended ("joint default for `fit_heston`; per-slice fits free (ξ, ρ, v0) with κ*, θ* fixed; HP-30").
  **P7 deviations:** (1) `calibration/sabr.py` and `calibration/synthetic.py` added (plan lists neither; SB1, CH12);
  (2) the CIR integrated-variance law in `varswaps/convexity.py`, not `models/heston.py` (VC1); (3) the hedge control
  variates in `models/paths.py`, not `monte_carlo.py` (CV1; P5 V1); (4) `heston.price` untouched; vectorization and
  caching through the new `heston.price_grid` (HE1, HE4); (5) Heston calibration defaults to joint; plan §7's per-slice
  default is kept for the harness (FT1, HP-30); (6) Merton fits default to joint (spec §7 Confirmed); (7) SABR is
  forward-based and `GreekVector.vega` is the Black vega (SB2, SB7); (8) Heston bounds from HP §6 A4 with MASTER §3.7 as
  a preset (FT2); (9) the parity forward keeps OLS by default, HP A3's ATM window not adopted (SF3, HP-31); (10) bug #15
  tested through the quote design (FT7, MS-34); (11) the Heston CF ↔ MC acceptance redesigned (HE9, HP-32); (12) the
  recalibration decomposition is two-bucket; the three-bucket mode is deferred (RC1); (13) `CalibratedSurfaceAdapter`
  covers one expiry (RC3); (14) the capped variance swap is a pricing function only, `mark_variance_swap` unchanged
  (VC6); (15) the spec names `heston_fit.py` and `greeks/engine.py` map to `calibration/heston.py` and
  `heston.vega_report` + `attribution/recalibration.py`; (16) the §0.3 signature departures; (17) box τ runs between
  the caller's premium and payoff settlement instants (both on `BoxQuote`) and display conventions go through
  `core.curves` only (BX2, HP.C14); (18) phase-of-record appends for every item moved out of P7 (§14): P8 bullets
  (SE-ladder chart, Merton IV-smile figure, sticky-moneyness smile surfaces along the spot axis, multi-expiry (K, T)
  ladders, mixed price / Greek labels at the PackagePricer seam, three-bucket recalibration, capped-swap MTM wiring
  (VS.C13), swap vega into `exposure` (VS.C14), sticky-delta / sticky-moneyness wiring into `attribution`, `exposure`,
  `structures` (plan §4 P3 deviations "sticky-delta and recalibration stay P7"; conventions §8; the TRACEABILITY
  GREEK_PNL row), the `vol.implied_vol` R1 / D-inf conversion (the P6 §14 item moved to P7, moved again), the MS-31 fix in
  `monte_carlo.price`, the T-bill money-market BEY, HP.C15 P-scenario VaR, the HP Phase 4 report templates, Heston (1993)
  Table 1 and Figures 1–4, `BSMarksPricer` forwarding `strike_range` to `solve_plug`) and the Deferred list (shifted SABR,
  SVI / SSVI surfaces, β < 1 SABR Monte Carlo, Heston cross-call CF cache and frozen node sets, robust losses
  (`soft_l1`) with IRLS / robust SEs); (19) `FellerWarning` is emitted by fits only, never by pricing (HP §9 G1 "price
  … and emit the warning", HP.C04 acceptance "Feller violation warns", MASTER §5 "feller_check → warning"): `heston.price`
  is frozen (HE1) and its diagnostics already carry the Feller flags; owner question 16; (20) the optimizer is
  `scipy.optimize.least_squares` (trf, bounds) rather than MASTER §3.7 / MS.C28 "`scipy.optimize.minimize` (L-BFGS-B or
  SLSQP)": a residual-vector solver gives the Jacobian used for the SEs and identifiability diagnostics and the same
  minimizer (an implementation choice, not a math correction, so no ERRATA entry); (21) SABR is registered in neither
  `dlab.api._MODELS` nor `exposure.pricing.MODELS` (MASTER §5 "single pricing contract"): its signature is
  forward-based (SB2) and an exposure book needs a callable `PricerSpec` with `params["sigma"]` (SB7; the P6 DL8
  precedent); registration is a P8 / owner item (owner question 14).
- **`docs/TRACEABILITY.md`.** Rows TR-P7-01 … (suggested split: surface build and forward; IV inversion and weights;
  interpolants; arbitrage report; time interpolation; skew-implied β; OTM price callable; harness problem / residual
  spaces; LHS and multistart; SEs; identifiability; warm start; model_chain; HestonParams and Eq. 27; price_grid and CF
  cache; four-way vega; Forde-Jacquier; Heston paths; Heston MC estimators; Heston fit; Merton fit; bug #15; SABR
  formula / ATM / α inversion; SABR Greeks and risks; SABR density / backbone; SABR fit; recalibration; adapter; box
  math and assembly; box QC and waterfall; box curves and deviation; hedge control variates; SE ladder; CIR law and K_vol;
  Brockhaus-Long and the discrete floor; capped variance; F5; calibration figures; `_p7_oracle`; imports / labels / exit
  tests). Flips: TR-P1-09 (#15 implemented), TR-P3-13 (recalibration → TR-P7), TR-P4-04 (adapter implemented), TR-P5-01
  (MS-05 → the TR-P7 control-variate row), TR-P5-06 (market-quote smiles via `VolSurface.otm_price`), TR-P5-30 (F5
  done), TR-P5-47 (implemented), TR-P5-48 (partial: pricing function; MTM wiring and swap vega deferred). Spec-phase map:
  HESTON_PQ_BOX (P7: surface, calibration, four-way vega, recalibration, box engine; P8: Table 1, Figs 1–4);
  VARIANCE_SWAPS (P7: convexity, F5); DERIVATIVES_LAB (P7: calibration, SABR, control variates; P8: the Phase 4 charts);
  GREEK_PNL (P7: recalibration; sticky-delta → P8 / owner); **GREEKS** (the row written at the P6 close-out as "P7: smile
  surfaces" becomes "P7: skew-implied β helpers (`skew_spot_vol_beta`, `smile_dynamics_beta`) and per-contract IVs from
  `VolSurface.iv`; P8: smile-aware Greek surfaces along the spot axis"). The TR-P7 rows also record the consumed /
  carried cards HP.C01, MS.C19, MS.C25 with the gaps P7 closes (header). Every new ERRATA id appears in a TR-P7 row.
- **`docs/conventions.md` §12** (Phase 7): units (§0.5), the label table, the harness rules (spaces, weights, SE kinds,
  identifiability warning), the Heston extras and vega-report units, SABR conventions (forward-based Greeks, α-fixed
  delta, Black vega, rho_risk / nu_risk), the box conventions (the §1 row moves to "in force"), the PIT rules, the
  signature-departure table. §8 text pointers: "sticky-delta is P7" → "deferred (owner question 24)"; "recalibration is
  P7" → `attribution.recalibration` (the P3 engines still freeze model parameters). §10: the capped swap's mid-life mark
  is still NaN (`CAP_REASON`), and `varswaps.convexity.capped_variance_expectation` prices the cap under a declared
  Heston law.
- `README.md`; `docs/contracts/phase7_contract.md` (archive of this file); `_version.py` 0.8.0; regenerated
  `docs/figures/calibration/*` and `docs/figures/variance_swaps/vs_f5_jensen_gap.png` (sole owner);
  `docs/runbooks/phase7_data_gated.md` final; delete the §1.3 vacuity skips; one local commit, no push.

---

## 13. Builders, order, commands, working rules

### 13.1 File ownership (disjoint; nobody edits another builder's file)
| builder | source files (new [N] / extend [X]) | test files (new, under `src/dlab/tests/`) |
|---|---|---|
| **Lead** | G0: branch; package `__init__.py` files (§1.2); the `varswaps/convexity.py` **stub** and the `varswaps/__init__.py` import (B9 owns `convexity.py` from then on); ERRATA §0.4 + counts + id map; `docs/runbooks/phase7_data_gated.md` [N]. G0-heston … G0-volswap: `tests/_p7_oracle/` package [N] (§1.4) and proposal merges. G10: every package `__init__.py` (exports only), `src/dlab/__init__.py`, `vol/__init__.py`, `viz/__init__.py`, `attribution/__init__.py`, `varswaps/__init__.py` (exports); `CHANGELOG.md`, `IMPLEMENTATION_PLAN.md`, `docs/TRACEABILITY.md`, `docs/conventions.md`, `README.md`, `docs/contracts/phase7_contract.md`, `_version.py`, regenerated figures | `infra/test_p7_oracle_{surface,calib,heston,sabr,rates,volswap,mc}.py`, `infra/test_p7_imports.py`, `infra/test_p7_labels.py`, `infra/test_p7_contract.py`, `infra/test_p7_test_hygiene.py`, the four hygiene files (§1.3); targeted edits: `infra/test_p5_imports.py` (G0: `VARSWAPS_ORDER`, `SUBMODULE_NAMES`; G9: `VIZ_P5_EXPORTS["varswaps"]`; G10: `VARSWAPS_EXPORTS`); **G9 (one lead edit, together with that pin): the `__all__` line of `viz/varswaps.py` (append the F5 names) and the F5 entries of `viz/__init__.py` `_EXPORTS`**; `infra/test_p3_imports.py` (G10: attribution `INIT_ORDER`), `structures/test_marks.py::test_calibrated_surface_adapter_is_a_stub` (**B6-start**: replaced by a pointer to B6's tests when B6 announces the start of the adapter body, before B6's first legacy `tests/structures` run), `infra/test_repo_hygiene.py` (G10: facade list), the Phase 6 `dlab.__all__` tail pin if any (G10) |
| **B1** surface | `vol/surface.py` [N] | `vol/test_surface_build.py`, `test_surface_forward.py`, `test_surface_iv.py`, `test_surface_interp.py`, `test_surface_arbitrage.py`, `test_surface_time.py`, `test_surface_beta.py`, `test_surface_otm_price.py`, `test_surface_labels.py`, `test_surface_input_policy.py`, `test_surface_perf.py` |
| **B2** harness | `calibration/least_squares.py`, `calibration/synthetic.py` [N] | `calibration/test_quote_set.py`, `test_problem_validation.py`, `test_harness_toy.py`, `test_residual_spaces.py`, `test_lhs.py`, `test_standard_errors.py`, `test_identifiability.py`, `test_scope.py`, `test_failure_policy.py`, `test_calibration_result.py`, `test_warm_start.py`, `test_harness_merton.py`, `test_se_coverage.py`, `test_model_chain.py`, `test_harness_calls.py` |
| **B3** Heston engine | `models/heston.py` [X: appended functions and classes only; `price`, `price_mc` and every existing private kernel unchanged] | `heston/test_heston_params.py`, `test_price_grid.py`, `test_price_grid_identities.py`, `test_cf_cache.py`, `test_grid_greeks.py`, `test_four_way_vega.py`, `test_forde_jacquier.py`, `test_heston_carryovers.py`, `test_heston_paths.py`, `test_heston_mc_vr.py`, `test_heston_cf_mc.py`, `test_heston_input_policy.py`, `test_heston_perf.py` |
| **B4** fits | `calibration/heston.py`, `calibration/merton.py` [N]; targeted edit of `catalog/test_bug_catalog.py::test_bug_15_calibration_in_iv_space` only | `calibration/test_heston_fit_joint.py`, `test_heston_fit_slice.py`, `test_heston_fit_noise.py`, `test_heston_fit_feller.py`, `test_merton_fit.py`, `test_merton_identification.py`, `test_bug15.py`, `test_fit_perf.py` |
| **B5** SABR | `vol/sabr.py`, `calibration/sabr.py` [N] | `vol/test_sabr_formula.py`, `test_sabr_atm.py`, `test_sabr_alpha.py`, `test_sabr_price.py`, `test_sabr_deltas.py`, `test_sabr_vegas.py`, `test_sabr_risks.py`, `test_sabr_density.py`, `test_sabr_backbone.py`, `test_sabr_input_policy.py`, `test_sabr_vs_exact_mc.py`; `calibration/test_sabr_fit.py` |
| **B6** recalibration + adapter | `attribution/recalibration.py` [N]; `structures/marks.py` [X: the `CalibratedSurfaceAdapter` body and the two module-docstring lines describing it] | `attribution/test_recalibration.py`, `test_recalibration_nontautological.py`, `test_recalibration_end_to_end.py`; `structures/test_calibrated_surface_adapter.py` |
| **B7** box rates | `rates/box_spreads.py` [N] | `rates/test_box_math.py`, `test_box_assembly.py`, `test_box_qc.py`, `test_box_waterfall.py`, `test_box_curves.py`, `test_box_deviation.py`, `test_box_snapshot.py`, `test_box_input_policy.py`, `test_box_loaders.py`; the fixture `rates/fixtures/box_quotes_synthetic.json` [N] (data, no `__init__.py` needed; read through `Path(__file__)`) |
| **B8** control variates | `models/paths.py` [X: appended functions only; existing functions, streams and `PATH_MODELS` unchanged] | `paths/test_hedge_cv.py`, `test_gamma_cv.py`, `test_se_ladder.py`, `test_hedge_cv_bug04.py`, `test_hedge_cv_input_policy.py` |
| **B9** convexity + figures | `varswaps/convexity.py` (replaces the G0 stub); wave 3: `viz/varswaps.py` [X: F5 functions only; **not its `__all__` line**, which the lead appends at G9 with the pin], `viz/calibration.py` [N], `notebooks/variance_swaps.py` [X: F5 section], `notebooks/q_calibration.py` [N] | `varswaps/test_convexity_laplace.py`, `test_convexity_moments.py`, `test_vol_swap_strike.py`, `test_brockhaus_long.py`, `test_discrete_floor.py`, `test_capped_variance.py`, `test_convexity_mc.py`, `test_convexity_input_policy.py`; `viz/test_varswaps_f5_plot_data.py`, `test_varswaps_f5_figure.py`, `test_calibration_plot_data.py`, `test_calibration_figures.py`, `test_q_calibration_notebook.py` |

**Nobody edits:** `core/*`, `data/*`, `exposure/*`, `measures.py`, `diagnostics/*`, `vol/implied.py`, `greeks/*` (including
Phase 6's `surfaces.py` / `shadow.py`), `models/*` beyond the B3 / B8 appends, `structures/*` beyond B6's adapter body,
`attribution/*` beyond `recalibration.py`, `varswaps/*` beyond `convexity.py` (`mtm.py` included), `statarb/*`,
`structural/*`, the Phase 6 packages (`econometrics`, `distributions`, `volforecast`, `roughvol`), `_util/*`, `specs/*`
(the lead's ERRATA append excepted), `tests/_p3_oracle.py`, `_p4_oracle.py`, `_p5_oracle.py`, `_p6_oracle/`,
`tests/oracles/*`, and every Phase 1–6 test file except the lead's listed edits and B4's one `test_bug_15` function.

### 13.2 Dependency order (a builder may start independent parts early, tests first against `_p7_oracle`, but integrates only after its gate)
0. **G0 (lead, before any builder starts):** branch from the P6 close-out commit; §0.6 re-verified on it; package
   `__init__` files; the `varswaps/convexity.py` stub with its pin edits; test packages; hygiene scans with G-gate
   vacuity skips; ERRATA §0.4 + counts + the id map applied to this file; runbook; baselines on both venvs. **Oracle
   sub-gates** (§1.4), each with its self-test green on both venvs, in this order: **G0-heston** (starts B3; B6's
   goldens), **G0-calib** (starts B2, B4), **G0-surface** (starts B1), **G0-sabr** (starts B5), **G0-rates** (starts B7),
   **G0-mc** (starts B8), **G0-volswap** (starts B9). A builder may draft API skeletons and test scaffolds before its
   sub-gate but asserts no golden until it lands.
1. **Wave 1a (small API gates, hours).** **B1 → G1a** (`SurfaceSlice`, `VolSurface`, `build_surface` on a BS chain with
   the default options, `iv` / `total_variance` / `forward` / `slice_at`, `snapshot_content_id`); **B2 → G2a**
   (`QuoteSet.from_arrays`, `ModelSpec`, `CalibrationProblem`, `calibrate` joint on the toy model, `CalibrationResult`
   fields, `model_smile`, `forward`); **B3 → G3a** (`HestonParams`, `FellerWarning`, `price_grid` without greeks, equal
   to `heston.price`); **B5 → G5a** (`SABRParams`, `hagan_vol`, `hagan_atm_vol`, `alpha_from_atm`, `price` without
   greeks).
2. **Wave 1b (parallel).**
   - **B1** → **G1** (forward routes, weights, interpolants, arbitrage report, time interpolation, skew β, OTM price).
   - **B2** → **G2** (residual spaces, LHS, SEs, identifiability, scope, failures, warm start, `from_surface` after
     G1a, `model_chain`, SE coverage).
   - **B3** → **G3** (grid Greeks, CF-cache counts, vega report, FJ, identities, carry-overs, performance), then
     **G3b** (`simulate_paths`, `price_mc_vr`, CF ↔ MC tests).
   - **B7** → **G7** (independent).
   - **B8** → **G8** (independent).
   - **B9** → **G9a** (`varswaps/convexity.py`; needs G0-volswap and G3a for `HestonParams` in tests).
3. **Wave 2.**
   - **B4** after G1a, G2a, G3a (drafting), integrating after G2 and G3 → **G4**.
   - **B5** Greeks, risks, density, backbone after G5a; `fit_smile` after G2a, finished after G2 → **G5**.
   - **B6** adapter after G1 (surface sources) and G2 (calibrated sources); decomposition after G3; the RC-G3 end-to-end
     and RC-G4 equivalence checks after G4 → **G6**. The lead replaces the adapter stub test when B6 starts the adapter
     body (B6 asks; the lead edits before B6's first legacy `tests/structures` run, so that run is never red).
4. **Wave 3.** **B9** figures and notebooks after G4, G5, G7, **G8** (the notebook prints the MC SE-ladder table) and G9a
   → **G9**. At G9 the lead makes one edit: the F5 names into `viz/varswaps.__all__`, `VIZ_P5_EXPORTS["varswaps"]` and
   `viz/__init__` `_EXPORTS` together (until then B9 keeps the F5 names out of `__all__`, so `tests/infra` stays green).
5. **Lead integration (G10):** §11, §12.

### 13.3 Commands
- **Project venv** (numpy 2.5.5, scipy 1.18.1, `[test]` + `[plot]` + the P6 `[stats]`), from Git Bash:
  `cd <repo> && .venv/Scripts/python -m pytest -q <paths>`.
- **numpy-1.26 floor** (numpy 1.26.4, scipy 1.11.4; no matplotlib, pandas, hypothesis), from Git Bash:
  `cd <repo> && PYTHONPATH=src <scratch>/venv126/Scripts/python -m pytest -q -p no:cacheprovider <paths>`.
  - Windows form: `PYTHONPATH=src <scratch>\venv126\Scripts\python -m pytest -q -p no:cacheprovider <paths>`.
  - Figure and notebook tests skip there (reason "missing extra: matplotlib"); plot-data tests run. scipy 1.11.4 has
    `least_squares(method="trf", x_scale=...)`, `PchipInterpolator`, `CubicSpline`, `quad`, `ndtri`,
    `gammaln`, `stats.ncx2`; numpy 1.26.4 has `Generator.spawn`.
- **Builders run only their own test folders / files plus `tests/infra`, on both venvs**, and the legacy suites of the
  modules they touch: B3 `tests/pricing/test_heston_quadrature.py`, `tests/test_models_and_statarb.py`,
  `tests/structures` (Phase 4 Heston anchors), `tests/greeks/test_numerical*` (Heston through `numerical_greeks`); B6
  `tests/attribution`, `tests/structures`; B8 `tests/paths`, `tests/catalog`, `tests/pricing` (Asian goldens); B9
  `tests/varswaps`, `tests/viz/test_varswaps*`; B4 `tests/catalog/test_bug_catalog.py`. **Never the full suite**
  (concurrent full runs took 15–29 min each in Phase 5); the lead runs it once per gate merge and at G10.
- **Slow and performance:** `-m "not slow"` while iterating; each builder runs its own `slow` tests once before
  announcing its gate and reports the timings.
- **Warnings as errors (every builder, before every gate):** own folders on **both** venvs with
  `-W error::RuntimeWarning`.
- **Before finishing (lead only):** both venvs, full suite, `-W error::RuntimeWarning`, then
  `.venv/Scripts/python tools/trace_check.py`.
- **Notebooks:** `.venv/Scripts/python notebooks/<name>.py` with `DLAB_FIGURE_DIR` set to a scratch folder while
  iterating.

### 13.4 Working rules for every builder (Phase 6 §13.4, plus Phase 7 items)
- **Tests first.** A failing test before every behaviour, then implement. Module docstrings carry purpose, equations,
  units, a `Sources:` line (spec §, catalog card, ERRATA ids including §0.4 after the G0 id map), limitations and the
  §0.5 tag; replication tests marked `replication` (exact or approximate).
- **File ownership** (§13.1). New tests go in new files you own. Never edit `specs/*`, `CHANGELOG.md`,
  `IMPLEMENTATION_PLAN.md`, `docs/TRACEABILITY.md`, `docs/conventions.md`, `README.md`, any package `__init__.py`,
  `src/dlab/__init__.py`, or another builder's files.
- **Run scope.** Own folders + `tests/infra` (+ the legacy suites of §13.3) on both venvs, never the full suite; report
  (do not fix) failures in files you do not own.
- **Frozen signatures.** Public signatures here are frozen. If one cannot be implemented as written, stop and report
  to the lead with evidence. Never reorder existing arguments; never add a keyword to an existing public function.
- **Golden values** come only from `_p7_oracle` (and the `_p5` oracle, `oracles/heston_lewis`), in-test scipy or exact
  arithmetic; never from the code under test. Wrapper-vs-wrapped comparisons are **wiring tests** (`test_wiring_*` or
  said in the docstring), paired with an oracle check elsewhere. Synthetic-recovery tests may build *noisy* inputs with
  library code; noise-free calibration data come from the oracle pricers.
- **Oracle additions** go through a proposal file in `<scratch>/p7_oracle_proposals/` (§1.4).
- **Test hygiene (R5-07; enforced by `infra/test_p7_test_hygiene.py`).** Never `pytest.importorskip("dlab...")`, never
  skip because a dlab module or gate is missing; skip reasons start with "data-gated", name a missing installed extra,
  or (only the §1.3 vacuity checks) name a G-gate.
- **Monte Carlo tests.** Independent seeds per cell (`independent_seeds`), Bonferroni z over the cells of a test, fixed
  seeds; variance-reduction floors at about half the measured ratios; never a 2- or 3-SE band over many cells.
- **Tolerances.** `assert_close` with atol / rtol; never exact float equality ("deterministic" means rtol 1e-15 or atol
  1e-15); convergence as an order (`loglog_slope`); this contract's printed goldens are documentation (compare against
  `_p7_oracle` values computed in the test). Optimizer outputs: noise-free round trips at the stated rtol, noisy fits
  through SE-scaled or Bonferroni bands; never `nfev`, `njev` or `status` (they differ between scipy 1.11.4 and 1.18.1).
- **Typed errors and warnings.** Assert classes and attributes (`SurfaceArbitrageError.report`,
  `IdentifiabilityWarning`, `FellerWarning`, `SABRDensityWarning`, ValueError naming the argument); never match another
  builder's message text.
- **Pitfalls (enforced in review).**
  - `vol.implied_vol` is not R1: always `np.asarray(...).reshape(...)` its output and info arrays.
  - `heston.price` is frozen: never add a keyword; always pass all five parameters (`params.as_kwargs()`), whose
    defaults would otherwise apply silently. `merton.price`: always pass `lam`, `mu_j`, `delta`.
  - Worthless Heston OTM prices round to −1e-14·S: IV NaN → the CH2 penalty, never a crash (HP-33).
  - `least_squares`: every keyword explicit; no `callback`; evaluation under `np.errstate(all="ignore")`;
    `catch_warnings(record=True)`; no non-finite residual ever reaches it.
  - LHS by the CH4 algorithm on `make_rng`; never `qmc.LatinHypercube(rng=...)` (absent on scipy 1.11.4).
  - SABR derivatives by central differences; a complex step only through the z-series branch (SB3).
  - Durrleman's g needs w > 0 (NaN otherwise); price-convexity checks catch kinks that g cannot see.
  - The CIR transform's B carries the factor s (without it E√X came out 14.75 instead of 19.94 in a reader probe); the
    E√X integrand is singular as s^{−1/2} at 0: integrate in u = √(sT) (VC2).
  - Forde-Jacquier: never √θ for ξ > 0 (MS-02).
  - Box τ between the quote's premium and payoff settlement instants, never from `asof` or the trade timestamp; one day
    on a 30-day box is 17 bp; no bp scaling in `rates/`; display conventions only through `core.curves`.
  - `CalibrationResult.model` is not serialized: `from_record` needs `model=` for `model_smile`.
  - SABR `"atm"` mode needs σ_ATM per slice in the spec (`sabr_model(sigma_atm=...)`); `fit_smile` supplies it.
  - The deep leg (0.01 L) is outside any surface's strike range and its model IV is not invertible: give it its own
    mark and keep `solve_plug` brackets inside `adapter.strike_range` (RC3).
  - `models/paths.py`: no `heston` / `merton` / `monte_carlo` import at any level (V1); `greeks.bsm` inside functions.
  - `structures/marks.py`: no new module-level import; no `u_max` / `n_nodes` identifiers; no RNG.
  - `attribution/recalibration.py`: no `dlab.structures` import (P4 no-cycle pin).
  - `varswaps/convexity.py`: unit literals only through `varswaps.conventions`; no `exposure` / `structures` import.
  - `VEGA_KINDS` is pinned: never mix vega kinds; the SABR Black vega is kind `"sigma"`, the Heston vega `"sqrt_v0"`.
  - `infra/test_repo_hygiene.py`'s optional-import regex scans raw text: never start a docstring or comment line with
    `import` or `from` followed by pandas, matplotlib, statsmodels, arch or cvxpy.
  - No `np.trapz`, `np.trapezoid`, `np.math`, `nansum`, `nanmean`, `mpmath`, `hypothesis` (the SABR reference uses
    `decimal`).
- **Dependencies.** numpy + scipy (+ stdlib `hashlib`, `json`, `decimal` in tests) only in library code; matplotlib only
  in `dlab/viz` and `notebooks/`. Code runs on numpy 1.26 / scipy 1.11 and numpy 2.x / scipy 1.18.
- **Validation and shapes.** R1 for the §0.5 kernels; Python floats for result scalars; arrays read-only. Invalid input
  raises ValueError naming the argument; solvers return NaN plus a code, never an unverified root.
- **Runtime.** Non-slow tests ≤ 5 s each; mark longer ones `slow` and keep a non-slow reduced version of every check
  (one start, two slices, warm start near the truth, fewer paths). Measured costs to plan with: `heston.price` 1.3–2.0 ms
  per 20-strike expiry (14.5 ms per 8 × 20 surface evaluation); a joint 5-slice Heston fit 1.3–1.6 s per start (2.1–3.0 s under load); Merton
  0.35–0.42 ms per slice; IV inversion ≈ 2 ms per 160 cells; SABR Hagan-vs-MC ≈ 3 s per case at 200k × 512; the
  exact-CIR MC check several seconds; the MS-05 table at 200k paths several seconds per N.
- **Housekeeping.** Do not commit, push or install packages. Write helper scripts into the scratchpad and keep the repo
  clean.
- **Final report.** Implemented dotted names, test node ids (`<path under src/dlab/tests>::<test>`) and ERRATA ids for
  the lead's TR-P7-NN rows; limitations; measured timings; failures in files you do not own.

---

## 14. Deferred (explicitly not Phase 7)
- **Data-gated** (skipped tests + runbook §1.5): real SPX / SPY chain surfaces and calibration (and the parity /
  quote-timestamp synchronization issues of real chains); box feeds (quoted spread book, complex order book, box index,
  dealer runs) and live adapters; Treasury CMT / OIS / SOFR curve loaders; HP-15 magnitudes; Hagan (2002) market figures
  and the ν / ρ term-structure checks; the CodeArmo SPX Merton replication.
- **Plan Deferred (model extensions):** QE, Bates, Kou, LSM, PSOR, local-vol FDM (Hagan smile-dynamics figures),
  BjS-2002, Duan / Heston-Nandi. Appended at close-out with a phase of record: shifted SABR (MS.C27), parametric
  arbitrage-free surfaces (SVI / SSVI / eSSVI), Dupire local vol, arbitrage-free SABR (Hagan et al. 2014 PDE), Obloj's
  refinement, normal-vol SABR, the β < 1 SABR SDE Monte Carlo benchmark, rough Heston, the COS / `cf()` API,
  Broadie-Kaya exact Heston paths, discrete-dividend Heston carry, de-Americanization of American chains, robust losses
  (`soft_l1` with `f_scale` in residual units) together with IRLS / robust SEs, the discrete-monitoring Var(σ²_R) term
  inside `vol_swap_strike` (VS-08 / VS-24), Tikhonov regularization toward a prior parameter set, analytic CF parameter gradients, Heston
  frozen node sets and a cross-call CF cache.
- **Phase 8:** Heston (1993) Table 1 and Figures 1–4 with the CF → density inversion and CF cumulants (HP.C03, HP.C17);
  Bachelier and normal IV; Markowitz; statarb factors and cointegration; the Track A lab and Track D graph; the MASTER
  Phase 4 charts (variance-reduction SE-ladder chart, Merton IV-smile generation figure); HP.C15 P-scenario VaR; the
  HP Phase 4 report templates (box deviation by tenor, VRP history).
- **Owner-gated, default P8** (§15): sticky-delta / sticky-moneyness wiring into `attribution`, `exposure`,
  `structures` (their pins refuse it today; P7 ships the β helper only); smile-aware Greek surfaces along the spot axis
  (P7 supplies per-contract IVs through `VolSurface.iv`); multi-expiry (K, T) quote ladders; mixed price / Greek labels
  at the PackagePricer seam (QL5); the three-bucket recalibration (surface-moved vs calibration noise); the capped-swap
  mid-life MTM wiring (VS.C13) and swap vega into `exposure` (VS.C14); the `vol.implied_vol` R1 / D-inf conversion; the
  MS-31 fix in `monte_carlo.price`; the T-bill money-market BEY convention; `BSMarksPricer` forwarding a marks
  `strike_range` to `solve_plug`'s bracket guard (owner question 33); SABR registration in `dlab.api._MODELS` /
  `exposure.pricing.MODELS` (deviation (21)); `FellerWarning` (or a diagnostics warning) from `heston.price` (owner
  question 16).
- **Application layer:** SQL persistence (`calib_params`, `box_rates`; P7 ships `to_record()` with measure labels and
  the schema draft in runbook §8), nightly batches, Flask endpoints, live box-feed adapters (the file / record loader
  `box_quotes_from_records` is P7).

---

## 15. Open questions for the owner (lead defaults apply until answered)
1. **Heston calibration scope (FT1; HP-30).** Default: `fit_heston` joint; per-slice Heston frees (ξ, ρ, v0) with κ*,
   θ* fixed from a joint fit or the caller; the harness keeps plan §7's per-slice default. Alternatives: plan §7
   literally (per-slice 5-parameter Heston with the identifiability warning), or joint everywhere.
2. **Merton scope (FT1).** Default joint (spec §7 Confirmed); per-slice available with diagnostics. Confirm.
3. **Heston bounds (FT2).** Default HP §6 A4 (ρ up to 0.999, κ* [0.01, 20]); MASTER §3.7 as the `HESTON_BOUNDS_EQUITY`
   preset. Confirm, or default to the equity box.
4. **Parity forward (SF3; HP-31).** Default OLS on all filtered pairs (the code path shared with MFIV) with DF from the
   curve; spread-weighted WLS (rmse 0.63× OLS) opt-in. Alternative: WLS default (MFIV keeps OLS).
5. **Strike interpolant (SF6).** Default PCHIP on w(k) (no overshoot; parallels `PerLegMarks` / QuoteLadder); natural
   cubic is 3.6× more accurate on smooth smiles but can oscillate on noisy quotes. Confirm.
6. **Extrapolation (SF6, SF7).** Default none (raise); `"flat"` labelled `"Q-model:flat_wing"`. Confirm the label.
7. **Arbitrage policy (SF8).** Default `"flag"`; alternative `"raise"`. The European calendar check is new code.
8. **Weights and SEs (SF5, CH5; MS-33).** Default vega weights with sandwich (HC1) SEs; classical for unit / spread
   weights; both always reported. Confirm.
9. **Residual space (CH2).** Default exact IV inversion; `"vega_scaled_price"` [X] (same estimates within a few
   percent, no inversion); `"price"` (the efficient estimator under iid price noise; the bug-#15 negative control is
   the single-expiry ITM design fitted in it, MS-34). Confirm.
10. **`vol.implied_vol` R1 / D-inf (P6 deferral).** Default: not converted in P7 (pins kept); P7 code reshapes. Convert
    in P8 (a behaviour change touching `attribution.states`, `measures._edge_iv`, `structures.bridge` / `pricing`,
    `viz.structures`, P6 smiles and ladders)?
11. **SABR vega (SB7).** Default `GreekVector.vega` = Black vega (kind "sigma"), Hagan / α / proportional vegas in
    extras. Alternative: the Hagan vega with a new `VEGA_KINDS` entry (e.g. `"sabr_atm"`, a core change).
12. **SABR delta and risks (SB6, SB8).** Default α-fixed delta (plan); rho_risk / nu_risk hold α (literal partials),
    σ_ATM-held via `sabr_risks(hold="atm")`. Hagan's preferred (σ_ATM, β, ρ, ν) parameterization argues for "atm".
    Confirm. Bartlett delta tagged [X] (paper not reviewed).
13. **Shifted SABR (SB12).** Default deferred (appended to the plan's Deferred list); F ≤ 0 or K ≤ 0 raises.
14. **SABR signature (SB2).** Forward-based `(F, K, T, r, alpha, beta, rho, nu, right, greeks)` as a recorded
    departure; optional `SABRParams` value type; not registered in `dlab.api._MODELS` / `exposure.pricing.MODELS`
    (deviation (21)). Confirm, or register a spot-form wrapper in P8.
15. **Heston four-way vega (HE5, HE6).** Default: extras on the grid plus `HestonVegaReport` with units in the result;
    `GreekVector.vega` stays ∂V/∂√v0; `bs_vega_at_model_iv` opt-in; no display keys for `parallel_var` /
    `parallel_vol` in P7. Choose their display units (per variance point vs per vol point) for `greeks.units`.
16. **Feller warning (HE3, FT6; deviation (19)).** Default: `FellerWarning` once per fitted result (per-slice fits:
    one warning listing the violating τ); none at construction or pricing; `heston.price` diagnostics unchanged (they
    already carry `feller_satisfied`). HP §9 G1, HP.C04 and MASTER §5 ask pricing to warn. Should `heston.price` /
    `price_grid` also warn or append a diagnostics warning in P8 (a behaviour change)?
17. **`heston.price` frozen (HE1).** Default: no `params=` keyword (signature introspection would leak it into
    PricerSpec / `numerical_greeks`); new functions instead. Alternative: append `params=` with explicit exclusions in
    `exposure.pricing._allowed_params` and `greeks.numerical._check_kwargs` (edits to P2 / P3 modules).
18. **CIR law home (VC1).** Default `varswaps/convexity.py` (its only P7 consumer); alternative `models/heston.py` or a
    new `models/cir.py` (both need `dlab.models` pin edits).
19. **Capped variance swaps (VC6).** Default: pricing function only; `mark_variance_swap` keeps NaN with `CAP_REASON`.
    Wire a declared vol-of-vol model into the mid-life mark in P8 (a behaviour change)?
20. **Box defaults (BX1–BX6).** European only (American raises unless `allow_american`, flagged); half-life 30 min;
    stale cutoff 1 day; wide threshold 50 bp; r_min −5%; `positive_rate_regime=False` (flag B ≥ D); pair aggregation
    median; labels `"traded"`. Confirm each.
21. **Box τ and conventions (BX2).** Explicit premium and payoff settlement instants on `BoxQuote` (question 32);
    continuous ACT/365F internally; ACT/360,
    BEY only as display through `core.curves`; the T-bill BEY under six months not implemented. Confirm; add the T-bill
    BEY in P8?
22. **Control variates (CV1, CV3, CV5).** Home `models/paths.py`; fixed β (1, ½) default, regression opt-in; the MS-31
    guard in the new estimators only. Fix MS-31 in `monte_carlo.price` (flips a pinned defect test) in P8?
23. **Recalibration (RC1).** Two buckets (market-first default) with the reverse order, the order gap, Shapley and the
    four-way Taylor; the three-bucket "surface-moved" mode deferred (it needs a regularized refit design). Confirm.
24. **Sticky-delta (P3 / P4 pins).** Default: P7 ships `skew_spot_vol_beta` / `smile_dynamics_beta` only; wiring
    `vol_move="sticky_delta"` into P3 / P4 engines stays deferred (targeted pin edits would be needed). Confirm.
25. **P6 deferrals.** Smile surfaces: per-contract IVs from `VolSurface` (no edit of P6 `greeks/surfaces.py`);
    sticky-moneyness re-marking along the spot axis, multi-expiry ladders and mixed seam labels → P8. Confirm.
26. **Snapshot id (CH9).** Caller string or a SHA-256 content id over canonical bytes of every field the surface and
    fits read (r, q, F, mid, style, multiplier included; NaN and −0.0 canonicalized). Confirm.
27. **`_util/optim.py` (P6 question 17).** Not created in P7 either; the harness owns LHS, SEs and Jacobian
    diagnostics. Confirm.
28. **Representative outputs (§10).** `notebooks/q_calibration.py` figures in P7; the SE-ladder chart, the Merton
    IV-smile figure and the report templates in P8. Confirm.
29. **ERRATA additions (§0.4).** HP-30 … HP-33, MS-33 … MS-38, VS-24 and the clarifications. Confirm.
30. **`HestonParams` (HE2).** Repo names (`xi`, not the spec's `sigma`; `theta` for long-run variance); NaN refused;
    `measure` "Q-model:heston" or "P" with an explicit λ. Confirm.
31. **Low-vega nodes (SF4).** Kept on the surface, flagged, excluded from fits by default. Confirm.
32. **Box τ convention (BX2; HP-10 vs HP.C14).** Default: τ between two caller-supplied instants on every `BoxQuote`:
    `premium_settlement` (listed options: trade + 1 business day) and `payoff_settlement` = the AM / PM settlement
    instant (ERRATA HP-10's literal "from the settlement date to the SPX AM/PM settlement time"); both required, no
    built-in calendar. Alternatives: payoff at the cash-settlement date (expiry + 1 business day, HP.C14's "cash-flow
    settlement dates"), or the trade-instant convention (biased −16.7 bp per business day of premium lag on a 30-day 5%
    box). Confirm.
33. **Adapter strike range (RC3).** Default: `BSMarksPricer` is unchanged (Phase 4 code), so a plug solve over a
    range-limited adapter needs an explicit bracket inside `adapter.strike_range` and a deep-leg mark; the default
    bracket raises ValueError naming K mid-solve (documented). Forward `marks.strike_range` through `BSMarksPricer` to
    `solve_plug`'s P6 guard in P8?
34. **Dealer-run box label (BX7).** Default: indicative dealer-run points keep `"traded"` (quoted prices, no model) with
    `tier = "dealer_run"`; `"Q-model-free"` is reserved for interpolated / derived quantities (QL5). Alternative: a
    distinct label for indicative quotes (a `core.result` change).
35. **Robust loss (CH3).** Default: P7 fits are linear least squares only (`LOSSES = ("linear",)`); `soft_l1` needs
    `f_scale` in residual units and robust SEs, deferred together. Confirm, or add `soft_l1` with `f_scale` defaulting
    to the residual of a 1-vol-point error at median weight.

---

## Appendix A. Golden index (provenance labels)
Labels: **R-exact** (closed form or deterministic replication of a spec / paper / ERRATA number), **Corrected** (the
spec number or claim is wrong; ERRATA id), **Derived** (independently computed, not a spec anchor), **MC** (Monte Carlo
target; asserted only within bands), **Measured** (dlab behaviour, never a golden source). "Arch-checked" = re-run by
the architect.

| id | content | label | where |
|---|---|---|---|
| SF-G1 | forward-space IV mapping, 4000 cells, 1.45e-14 | Derived | §2.2 |
| SF-G2 | smile chain round trip 3.9e-15; parity F 2.2e-16 | Derived (HP.C06 has no number) | §2.2 |
| SF-G3 | parity WLS vs OLS rmse 0.0330 vs 0.0524 | MC (HP-31) | §0.4, §2.2 |
| SF-G4 | w(0.5) 0.02375, σ 0.2179449472 | R-exact (arch-checked) | §2.2 |
| SF-G5 | SVI Durrleman min g −0.032864 at 0.8793, interval [0.6425, 1.2569], strike-space densities −4.828657e-5 / −4.828654e-5 (Rev 2: formula carries 1/K) | Derived (arch-checked g, interval, densities) | §2.2 |
| SF-G6 | Heston slice interpolant errors 0.745 / 0.522 / 0.146 vol pts; linear negative density at three nodes | Derived (DO-20) | §2.2 |
| SF-G7 | calendar w .0225 > .0196 | R-exact | §2.2 |
| SF-G8 | ρ = 0 symmetry; IVs .094967665221 / .108150222482 / .133368832302 | R-exact (HP-03) | §2.2, §4.2 |
| SF-G9 | GV-30 rules ±0.088 | R-exact (GV-30) | §2.2 |
| CH-G1 | Merton noise-free round trip ≤ 1.4e-9 | Derived | §3.2 |
| CH-G2 | SE coverage: vega classical 1.52–1.96, sandwich .99–1.16; unit .92 / .86 / .71 / .64 | MC (MS-33) | §0.4, §3.2 |
| CH-G3 | LHS strata and draws | Derived | §3.2 |
| CH-G4 | Heston cond_n per slice 1.98e3 / 4.64e2 / 1.36e3, joint 4.51 / 5.47, 3-parameter 2.74 / 1.86 / 2.16 (τ .1 / .5 / 2; critic-checked) | Derived (HP-30) | §0.4, §3.2 |
| CH-G5 | scipy 1.11.4 vs 1.18.1: equal parameters, different nfev / status / x_scale default / callback / qmc rng | Measured | §0.6, §3.2 |
| G-IV1 | `implied_vol` one-element collapse; inf price / r / q → nan_input; S = inf raises | Measured | §0.6 |
| HE-G1, HE-G2 | grid vs loop; homogeneity 1.26e-13; time scaling (V 22.2082270216 / 6.8328269046 / 0.4393639827; arch-checked c = 4) | R-exact / Derived | §4.2 |
| HE-G3 | CF-table pass counts (1 + n_refinements per T group; +2 per bumped T, κ, θ, ξ, ρ) | Derived (Rev 2 definition) | §4.2 |
| HE-G4 | ξ = 0 closed forms (arch-checked price, v̄, dv0, dtheta, parallel_var) | R-exact | §4.2 |
| HE-G5 | four-way vega FD set and the Euler identity | Derived | §4.2 |
| HE-G6 | Heston-implied vols and BS vegas at the HE-G5 point | Derived | §4.2 |
| HE-G7 | σ∞ 0.1932398480 (arch-checked), long-T IVs, slopes, extrapolation; Feller-violating and small-ξ sets | Corrected (MS-02) / Derived | §0.4, §4.2 |
| HE-G8 | original-form trap counts 193 / 258 / 137 | Derived (HP-01, HP-22) | §4.2 |
| HE-G9 | E∫v, Var∫v 6.0921020e-4 | R-exact (HP-03 form) / MC | §4.2, §10.2 |
| HE-G10 | calls VR 3.8 / 3.7 / 23.5 and 2.4 / 10.9 / 47.9; puts 3.8 / 1.8 / 23.5 and 4.7 / 1.5 / 92 (critic seeds) | MC | §4.2 |
| HE-G11 | Euler bias ladder and ratios | MC (HP-32) | §0.4, §4.2 |
| HE-G12 | Eq. 27: κ* 2, θ* .045 | R-exact | §4.2 |
| FT-G1, FT-G2 | Heston noise-free joint recoveries 2.8e-13 / 1.4e-13 | Derived | §5.2 |
| FT-G3 | noisy joint recovery .018 / 2.6% / 4.2% at noise .005 | MC (HP-30) | §5.2 |
| FT-G4 | bug #15 seeded rms .0162 vs .0056 (ratio 2.9); IV on ITM .0154 | MC (MS-34) | §0.4, §5.2 |
| FT-G5 | bug #15 sandwich SEs .0062 / .0028, .0637 / .0180 | Derived (MS-34) | §0.4, §5.2 |
| FT-G6 | Merton Set A ATM IVs; recoveries; σ0 0.14460928633412456 | Derived | §5.2 |
| FT-G7 | Merton identification SEs; cond_n joint 38.04, slices 23.28 / 71.10 / 328.93 (Rev 2; critic and architect agree) | Derived | §5.2 |
| MS-37 table | Merton wing concavity at T .1 | Corrected (MS-37) | §0.4, §5.2 |
| SB-G1 … SB-G3 | ν = 0 identity; Decimal agreement; MS-09 ATM and near-ATM values (arch-checked ATM) | R-exact (MS-09) | §6.2 |
| SB-G4, SB-G5 | breakdown: correction factor −0.078125, σ_ATM −0.015625 (Rev 3 label fix); cubic roots (arch-checked) and branch-rule cases | Corrected (MS-35) | §0.4, §6.2 |
| SB-G6 | S1 σ_B 0.200104166667, call 7.73416206577 (arch-checked); S2 call | R-exact | §6.2 |
| SB-G7 … SB-G10 | deltas (arch-checked α-fixed), gamma (Rev 2: 0.0202515967444, 60-digit Decimal) / theta / rho, vegas, rho_risk / nu_risk (critic-checked) | Derived (MS-36 for the vega gap) | §6.2 |
| SB-G11 | negative-density crossing K* 0.0083494725 | Derived | §6.2 |
| SB-G12 … SB-G15 | fit round trips; β non-identifiability (Rev 3: 5 strikes, unit weights, atm mode, start (0, .5)); SEs (Rev 3: unit + classical row and the default vega + HC1 row; critic-checked); backbone | Derived / MC (SEs) | §6.2 |
| SB-G16 | Hagan vs exact β = 1 | MC (approximate replication) | §6.2 |
| RC-G1 | twelve V(m, p) values and the decompositions (arch-checked V) | Derived | §7.2 |
| RC-G2 | order-gap and Taylor-residual ladders; derivatives at (m1, p0); residual asserted with atol 2e-6·Σ\|∂G/∂p·Δp\| (Rev 3, arch-checked `t_rc_resid.py`) | Derived (HP-14) | §7.2 |
| RC-G4 | calibrated-surface equivalence: BS-at-model-IV vs the Heston CF pricer, legs and Ticket-A plug | Derived (SPEC_DO §2.4) | §7.2 |
| BX-G1 … BX-G3 | HP-10 rates, convention gaps, τ errors (arch-checked BX-G1); Rev 3 premium-leg cases −16.6667 bp (T+1) and −33.3333 bp (2-day / weekend case), exact arithmetic r·(τ_true/τ_read − 1) | R-exact (HP-10) / Derived (AM / PM, cash-flow instants) | §0.4, §8.2 |
| BX-G4, BX-G5 | synthetic round trip; HP-29 cases | R-exact | §8.2 |
| BX-G6, BX-G7 | box curve pillars, 120-day zero, forward; theo basis +6.3801 bp (arch-checked) | R-exact | §8.2 |
| BX-G8 | American-leg biases (CRR-4000) | Derived (HP-10 clarification) | §0.4, §8.2 |
| BX-G9, BX-G10 | leg-combined widths; payoff identity 7.1e-15 | Derived | §8.2 |
| CV-G1 | MS-05 per-path sds (re-measured to 0.6%) | MC (MS-05) | §0.4, §9.2 |
| CV-G2 | regression βs (Rev 3: β1 banded by √(SE_lib² + SE_gold²)) | MC (MS-05 clarification) | §9.2 |
| CV-G3 | SE ladder VRFs (Rev 3: combined / Δ+Γ band [0.75, 1.35] at 20k) | MC (MS-38) | §0.4, §9.2 |
| VC-G1 | exact K_vol (arch-checked ξ .1 / .4 / .8 / 1.2) | R-exact (VS-08) | §10.2 |
| VC-G2 | Brockhaus-Long with exact Var; sd/mean; BL ≤ exact + 1e-7 vol pts (Rev 3, arch-checked `r3_bl_sign2.py`) | Corrected (VS-08 clarification) | §0.4, §10.2 |
| VC-G3, VC-G4 | Var∫v; v0 ≠ θ and other cells | R-exact (HP-03 form) / Derived | §10.2 |
| VC-G5, VC-G6 | ξ → 0 slope; discrete floor ratios (arch-checked) | Derived / Corrected (VS-24) | §0.4, §10.2 |
| VC-G7 | exact-CIR simulation | MC | §10.2 |
| VC-G8 | Carr-Lee ATM IVs (VS-10: 0.1748 at ξ .8) | R-exact (VS-10) / Derived | §10.2 |
| VC-G9 | Bromwich capped values | Derived | §10.2 |
| perf | heston.price 1.3–2.0 ms / expiry; 241-spot loop 360 ms, homogeneity trick 7.1 ms; the committed 241-strike call 12–28 ms (145–232 ms with greeks; `t_241.py`); 6150-element greeks 3–7 s per T group (`t_grid_cost.py`); greeks 9.5–10.1 ms; joint fit 1.3–1.6 s per start (2.1–3.0 s under load); Merton 0.35–0.42 ms; IV 2.07 ms / 160 cells | Measured | §4.2, §5.2, §13.4 |

## Appendix B. Reader provenance
Scripts (read-only; run with `.venv` numpy 2.5.5 / scipy 1.18.1; the scipy API checks also on venv126; none imports
`dlab` except the labelled probes), all under `<scratch>\`:
- `p7_design\surface_calib\`: `common.py` (Black-76, vectorized bisection IV, Merton series with log-space Poisson
  weights, Lewis u − i/2 Heston, Durrleman g and FD density, hand LHS, sandwich SE), `probe1_fwd_iv.py`, `probe1b.py`
  (SF-G1, SF-G3), `probe2_interp_arb.py`, `probe2b.py` (SF-G5, SF-G6), `probe3_merton_calib.py` (CH-G1, CH-G2; its part
  c was rerun as `probe3c_bug15.py`: FT-G4), `probe4_heston_ident.py`, `probe4b_heston_se.py` (CH-G4, HP-30),
  `probe5_lhs_api.py`, `probe5b_lsq_versions.py` (CH-G5), `probe6_perf_cond.py`, `probe7_roundtrip_iv.py` (SF-G2),
  `probe8_slice_reduced.py`, `probe9_rho0_sym.py` (SF-G8), `probe10_dlab_heston_rt.py` (FT-G1; uses `dlab.models.heston`
  read-only).
- `p7_design\heston\`: `hlib.py` (CF closed form + ODE check, Lewis α = ½ pricer, BS / IV helpers), `g1_selfcheck_fj.py`
  (HE-G7), `g2_vega.py` (HE-G4, HE-G5; dlab read-only for the "current extras" measurement), `g3_recal.py`,
  `g3b_goldens.py` (RC-G1, RC-G2), `g4_calib.py`, `g4_lib.py`, `g4b_slice3.py` (FT-G2, HP-30 second design, Eq. 27),
  `g5_vectorize.py` (HE-G2, perf; dlab read-only), `g6_mc.py` (HE-G10, HE-G11), `g7_cir_volswap.py`, `g7b_kvol_robust.py`
  (use g7b: its two splittings agree to 3e-12), `g8_dlab_longT_table1.py` (dlab read-only convergence check), `g9_misc.py`
  (HE-G6, HP-04), `g10_trap.py` (HE-G8), `g11_calib_taylor.py` (RC-G2 Taylor ladder).
- `p7_design\sabr_merton\`: `sabr_ref.py` (numpy Hagan with stable z/x, 60-digit Decimal Hagan, cubic, Black-76),
  `merton_ref.py` (two-leg series with scipy Poisson weights, brentq IV), `probe1_formula.py` … `probe13_naive.py`
  (SB-G1 … SB-G16, FT-G5 … FT-G7, MS-37 table).
- `p7_design\box_volswap_cv\`: `g_box.py`, `g_box2.py` (BX-G1 … BX-G10), `g_volswap.py`, `g_volswap2.py`,
  `g_volswap3.py`, `g_cap.py` (VC-G1 … VC-G9), `g_mccv.py` (CV-G1 … CV-G3).
- `p7_inventory\`: `tree\` (a `git archive` of 2cc035c `src`), `bench_heston.py` (timings, FJ), `volswap_cir.py` (VS-08
  goldens, no dlab), `ident_probe.py` (Jacobian conditioning).
- Architect (Revision 1): inline numpy / scipy runs only (no files): the cross-section listed in the Revision 1 note,
  including the Merton column-normalized condition numbers (FT-G7; corrected in Revision 2) and the SABR complex-step
  pitfall (SB3, MS-09 clarification).
- `p7_design\critic\` (critic probes, re-run by the architect for Revision 2 on `.venv`; outputs in
  `p7_rev2_critic_runs.txt`, `p7_rev2_critic_runs2.txt`): `c_heston.py` (own Gatheral-CF Heston reference),
  `c_vega.py`, `c_dxi0.py`, `c_recal_fj.py`, `c_heston_ident.py`, `c_heston_vr.py`, `he_g10_puts.py`,
  `he_g1_nodeset.py`, `he_g3_passes.py`, `he_g5_tol.py`, `rc_g1_prec.py`, `heston_fit_starts.py`,
  `heston_lhs_starts.py`, `lhs_equiv.py`, `c_merton.py`, `c_merton_cond.py`, `c_merton_cond2.py`, `c_sabr.py`,
  `c_sabr_gamma.py` (60-digit Decimal), `c_svi.py`, `c_interp.py`, `c_box.py`, `c_volswap.py`, `c_volswap2.py`,
  `c_mccv.py`. The `he_*`, `rc_*` and `heston_fit_starts.py` probes import `dlab` read-only (committed engine).
- `p7_rev2\merton_cond.py` (architect, Revision 2; numpy / scipy only): the Set A Merton IV Jacobian, its SEs and
  column-normalized condition numbers (FT-G7). Inline Revision 2 checks (no files): the SVI density in k- and K-space
  (F5), numpy complex `log1p` accuracy and the stable-form float SABR gamma (F6), the committed Heston dxi at ξ = 0
  (−1.5266634, HE-G4).
- Revision 3 critic probes: `p7_design\critic\r3_*.py` (completeness critic, numpy / scipy only: `r3_bl_sign.py`,
  `r3_bl_sign2.py`, `r3_carrlee.py`, `r3_fj.py`, `r3_ladder_ratio.py`, `r3_mccv_beta.py`, `r3_merton_bug15.py`,
  `r3_sabr.py`, `r3_vc_warn.py`, `r3_volswap.py`) and `p7_design\critic2\` (feasibility critic: `t_241.py`,
  `t_box_prec.py`, `t_fj.py`, `t_grid_cost.py`, `t_rc_resid.py`, `t_sabr_cond.py`, `t_sabr_w.py`, `t_tscale.py`;
  `t_241.py`, `t_grid_cost.py` and `t_rc_resid.py` import the committed `dlab` read-only from the `p7_inventory\tree`
  archive). Re-run by the architect for Revision 3: `sabr_merton\probe11_flat.py`, `critic\r3_bl_sign2.py`,
  `critic2\t_rc_resid.py`; read-only repo checks with `git show 2cc035c:` (structures `_schema`, `fixtures`, `pricing`,
  `marks`; `core/curves.py`; `core/daycount.py`), `infra/test_p5_imports.py` lines 89 and 350–361, the scipy 1.18.1
  `least_squares` signature, SPEC_GREEK_PNL §7.2 / §7.3, ERRATA HP-10, VS-09, VS-11, VS-19, MS-10, DO-26 and catalog
  HP.C14.

## Appendix C. Critique log

**Revision 3 (2026-11-25).** Two critiques: (A) completeness (10 majors, 18 minors); (B) feasibility and architecture
(1 blocker, 10 majors, 12 minor entries, several bundling two or three points; B2, B3 and B5 duplicate A4, A2 and
A5 + A6). Every blocker and major is applied; three are applied in a modified form (A1, A9, B10). Minors are applied
except one rejection (B-m8b) and one partial application (A-m9). "Arch-run" = re-run by the architect in Revision 3.

| id | sev | finding (evidence) | disposition |
|---|---|---|---|
| B1 | blocker | `model_smile` cannot work: no `CalibrationResult` / `SliceFits` field holds the `ModelSpec`, and a JSON record cannot carry callables; B2, B4, B5, B6 depend on it; SABR atm mode needs σ_ATM in the closure (§3.1 field lists) | Applied: non-serialized `model` field on `CalibrationResult` / `SliceFits` (and children), `from_record(rec, *, model=None)`, `model_smile` raises naming model without it; CH9 test rewritten (§0.3 CH9, §3.1, §3.2) |
| A4 = B2 | major | CH5 / FT2 flat-smile rows assert λ̂ = 0 at a bound and zero μ_J / δ columns; the fit stops inside a flat valley (arch-run `probe11_flat.py`: λ̂ 0.0638 / 0.0307, μ_J 6.95e-6 / 3.18e-5, δ 0.0112 / 0.0137, active_mask [0 0 0 0], singular values down to 1.4e-7 / 3.5e-7) | Applied: only invariant outcomes asserted (σ̂, jump variance, `IdentifiabilityWarning`, `identified` False); deterministic zero-column row with `fixed={"lam": 0.0}`; at-bound toy row; CH5 snaps at-bound parameters before the SE Jacobian; CH6 sets `identified` False when `unidentified` is non-empty; FT2 text (§0.3, §3.2, §5.2) |
| A2 = B3 | major | adapter plug-solve row cannot pass: surface 0.5–1.5 L with no extrapolation, deep leg at 0.01 L, default bracket to 3.0 L, `BSMarksPricer` has no `strike_range` (verified: `_schema.DEFAULT_BRACKET = (1.01, 3.0)`, Ticket-A deep `strike_ratio` 0.01, `pricing.py` line 421 `leg_marks.get(role, marks)`, no `strike_range`); model-source IV at 1% strike not invertible | Applied: `leg_marks={"deep": mock_skew()}` and `bracket=(1.01, 1.45)`; a documented-limitation row (default bracket raises naming K); RC3 NaN + code for non-invertible model IVs; owner question 33 (§0.3 RC3, §7.2) |
| A3 | major | no test of SPEC_DO §2.4 "calibrated-surface equivalence for European payoffs" | Applied: RC-G4 (Heston quotes on the mock market incl. Ticket A's T, joint fit, adapter vs `HestonPricer`, legs ≤ 1e-10·S, cap rtol 1e-8) (§7.2, Appendix A) |
| A1 | major | box τ measured from asof ignores the premium settlement (HP.C14 "τ must use cash-flow settlement dates"; HP-10 "trade vs settlement"); 1 business day ≈ 17 bp on a 30-day box | Applied, modified: `BoxQuote` carries required `premium_settlement` and `payoff_settlement` (no default T+1: dlab has no business-day offset or exchange calendar, `core.daycount` offers only `busdays_between`); τ between them; `box_curves` origin; `theo_deviation(curve_origin=)` with forward rates; BX-G3 rows −16.6667 / −33.3333 bp; HP-10 clarification; owner question 32 (§0.3 BX2, BX8, §0.4, §8) |
| A5 = B5a | major | SB-G13 depends on an unstated strike set and weights; fails under the fit_smile defaults (`r3_sabr.py`: vega weights −0.1256 / −0.4408; 10 strikes −0.1271 / −0.4393; 3.01 bp) | Applied: 5 strikes f·{.8, .9, 1, 1.1, 1.25}, unit weights, atm mode, start (0, .5), `n_starts=0`; wide grid = SB-G12's 11 strikes (§6.2) |
| A6 = B5b | major | SB-G14 SEs come from unit weights + classical SE; the default path differs up to 2× (`r3_sabr.py`, `t_sabr_w.py`) | Applied: the row states unit + classical, x0 = truth, `n_starts=0`; a second row prints the default path (vega + HC1: 9.78e-6, 8.23e-4, 4.96e-4; corr −0.828) (§6.2) |
| A7 | major | Jensen row "gaps ≥ 1.5e-2" fails at ξ .05 (gap 0.014845) | Applied: ≥ 1.4e-2 on the grid plus ≥ 0.95·5.9493·ξ² for ξ ≤ .2 (the critic's 0.99 factor would fail at ξ .2: gap/ξ² = 5.764 there, from VC-G1) (§10.2) |
| A8 | major | "BL ≤ exact, sign exact" fails: exact − BL = −1.69e-8 / −1.97e-8 vol pts at ξ .05 / .1 (κ 1, v0 .09, T .25); leading term ξ⁴[μ3/(16m^{5/2}) − 15V²/(128m^{7/2})] (arch-run `r3_bl_sign2.py`: μ3 term +0.0245267, V² term −0.0245615) | Applied: BL ≤ exact + 1e-7 vol pts; VC4 note; VS-08 clarification extended (§0.3 VC4, §0.4, §10.2) |
| A9 | major | CV-G2 β1 ±0.003 is ≈ 1.5–2σ once the golden's own MC error counts (`r3_mccv_beta.py`: sd 0.0013–0.0015 at N 4) | Applied, modified: `diagnostics["beta_se"]`; β1 band z_B(6, .01)·√(SE_lib² + SE_gold²) (6 β1 cells), the oracle reporting its OLS SE; Δ+Γ ±0.01 kept (§0.3 CV3, §1.4, §9.2) |
| A10 | major | CV-G3 non-slow [0.9, 1.25] at 20k fails often (`r3_ladder_ratio.py`: sd 0.064, min 0.885) | Applied: [0.75, 1.35] at 20k, [0.9, 1.25] only at 100k slow; robust orderings at both (§9.2) |
| B4 | major | RC-G2 (4) residual at rtol 2e-6 fails with the committed bumps (arch-run `t_rc_resid.py`: 9.7e-7 / 2.72e-6 / 1.27e-6 relative; 3.9e-9 with golden derivatives) | Applied: atol 2e-6·Σ\|∂G/∂p·Δp\| (≈ 5e-7); derivatives keep rtol 2e-6 (§7.2) |
| B6 | major | HE-G3 greeks on 6150 elements cost 3–7 s per T group (`t_grid_cost.py`) | Applied: prices on the big grid at two T; greeks pass counts on a 5 × 4 × 3 grid plus a 2 × 2 × 1 invariance check (§4.2) |
| B7 | major | 241-spot guards (50 ms / 0.3 s) not generous: committed equivalent 12–28 ms / 145–232 ms (`t_241.py`) | Applied: 0.2 s / 1.0 s plus a price-only ratio guard against the scalar loop (§4.2) |
| B8 | major | `test_viz_phase5_names_are_unique_and_map_to_their_defining_submodule` pins `viz.varswaps.__all__`, `VIZ_P5_EXPORTS` and `_EXPORTS` together; the F5 edits were split across B9 / G9 / G10; the adapter stub test was replaced only at G6 (verified `test_p5_imports.py` lines 350–357) | Applied: one G9 lead edit of all three; B9 does not touch the `__all__` line; the stub test is replaced when B6 starts the adapter body (§12, §13.1, §13.2) |
| B9 | major | `box_rate` "NaN for non-finite" contradicts D-inf "±inf raises, no named exemption" | Applied: ±inf raises naming B / D / tau; `box_rate_points` maps a non-finite package price to `invalid_price` before the kernels; tests (§0.3 BX4, §8) |
| B10 | major | VC / HE7 / HE6 accept P-labelled `HestonParams` and label results Q | Applied, modified: refused (ValueError naming params) in `vega_report`, `long_maturity_atm_vol`, `vol_swap_strike`, `capped_variance_expectation`; duck-typed objects without `measure` count as Q; `simulate_paths` keeps its explicit P handling; exit-test bullet (§0.3, §4.2, §10.2, §11) |
| B11 | major | `sabr_model(sigma_atm=None)` cannot interpolate σ_ATM: `iv_slice` never sees market IVs | Applied: `sigma_atm` required in atm mode (mapping or float); `fit_smile` computes it; free-mode α bounds from it (§0.3 SB9, §6.1, §6.2) |
| A-m1 | minor | HC0 meat "diag(e²)" undefined; must be the weighted residual r | Applied (CH5, oracle, CH5 SE row under vega weights) |
| A-m2 | minor | SB-G4 labels σ_ATM as the factor | Applied (−0.078125 factor, −0.015625 σ_ATM) |
| A-m3 | minor | SB-G11 interval end undefined (2.4% node gap) | Applied: linear zero crossing; asserted vs brentq on n 2001 |
| A-m4 | minor | HE-G8 stress sets omit θ, v0 | Applied (θ = v0 .04, S = K = 100, r = q = 0) |
| A-m5 = B-m2 | minor | RC-G3 design, warm-start type, per-slice `HestonFit` in RC2 | Applied: FT-G2 design, `x0=p0.as_kwargs()`, `n_starts=0`; warm_start accepts fit objects (CH10); RC2 refuses per-slice fits |
| A-m6 | minor | deviations / appends incomplete (Feller pricing, least_squares vs minimize, SABR registries, P8 appends, GREEKS row) | Applied: deviations (19)–(21), the full (18) append list, the GREEKS spec-phase row |
| A-m7 | minor | wrong cites (GREEK_PNL §7.2 #8; VS-09 / VS-11; MS-10, VS-09 missing) | Applied (verified: §7.3 #8 is the recalibration item; VS-11 is the 1/K² item; jumps VS-09, discrete monitoring VS-19 / VS-24) |
| A-m8 | minor | HP.C01, MS.C19, MS.C25 unlisted | Applied as "consumed / carried" in the header and TR-P7 rows (MS.C19's pricing gap stays open: deviation (19)) |
| A-m9 | minor | `BrockhausLong` lacks `model_dependent` / tag; VS-08 discrete term | Applied in part: fields added; the discrete term is a stated limitation (VS-24) and `brockhaus_long` already takes any Var (VC-G6); deferred inside `vol_swap_strike` (§14) |
| A-m10 | minor | quad tolerances for E√X unstated; `cir_laplace(0)` 0/0 | Applied: epsabs 1e-14, epsrel 1e-12, limit 200; log1p(x)/x := 1 at 0; `cir_laplace(0) == 1` test |
| A-m11 | minor | step-bias ladders not Brownian-coupled | Applied: coupled pair on spawned children 2–3 (main price unchanged); HE-G11(b) asserts coupled ratios only where \|d_2n\| ≥ 5·SE; a wiring row |
| A-m12 | minor | persistence schema / measure tags on records | Applied: `to_record()` on box and recalibration results, labels test, runbook §8 schema draft |
| A-m13 | minor | SF8(a) battery on snapshot r, q instead of slice F, DF | Applied: discount = slice DF, q = q_τ; a test with inconsistent snapshot r, q |
| A-m14 = B-m15 | minor | snapshot id misses r, q, F, mid, style, multiplier; NaN / −0.0 / asof-unit canonicalization | Applied (CH9 canonical bytes; test row in §2.2) |
| A-m15 | minor | no `DiscountCurve` discount option (HP.C06) | Applied: `discount=<DiscountCurve>`, `discount_source` "curve", `discount_measure` |
| A-m16 | minor | "price" space called a negative control | Applied (CH2, owner question 9) |
| A-m17 = B-m18d | minor | Merton start imports `structures` inside a function | Applied: local formula, wiring test, §1.3 "at any level" |
| A-m18 | minor | no file loader / fixtures for box quotes | Applied: `box_quotes_from_records`, `BOX_RECORD_FIELDS`, JSON fixture under `tests/rates/fixtures/`, `test_box_loaders.py` |
| B-m1 | minor | slow-runtime plan for multistart fits | Applied: CH4 skips the model seed start when x0 / warm_start is given; `n_starts=0` in the MC studies and reduced rows; FT6 and per-slice rows `slow` with non-slow versions |
| B-m3 | minor | wave 3 needs G8 | Applied (§13.2) |
| B-m4 | minor | G0 re-read must include `structures/marks.py`, `_schema.py` | Applied (§0.6) |
| B-m5 | minor | BX-G4 / snapshot atol 1e-13 fails at short tenors (`t_box_prec.py`: 2.3e-12 at 1–2 d) | Applied: tenors stated (≥ 30 d); short-tenor tolerance formula; `snapshot_tau` carries the snapshot τ |
| B-m6 | minor | B = D gives no `NegativeForwardWarning` (verified `curves.py`: `np.diff(y) > 0`) | Applied (B > D warns; B = D zero rate, no warning) |
| B-m7 | minor | no `BOX_SOURCES` value for snapshot boxes | Applied: `"option_chain"` (leg_combined, firm) |
| B-m8a | minor | adapter label under flat extrapolation | Applied: `"Q-model:flat_wing"` for a flat-extrapolating surface source |
| B-m8b | minor | dealer-run points labelled "traded" | **Rejected (relabel)**: a dealer run is a quoted price, not a model output; `"Q-model-free"` marks interpolated / derived values in this repo (QL5), so it would mislabel; firmness is carried by `tier`; recorded as owner question 34 |
| B-m9 | minor | soft_l1 with f_scale 1.0 is linear in IV residual units | Applied: `LOSSES = ("linear",)`; robust loss deferred with robust SEs; owner question 35 |
| B-m10 | minor | `identifiability(scope=)` return undefined for per_slice; per-slice noise level; HE-G1 sizing | Applied: `scope` removed (use `quotes.select`); noisy per-slice design stated; HE-G1 5 × 9 × 5 × 3 (75 loop calls) |
| B-m11 | minor | β type, per-slice Feller warning count, x_scale default text, FT3 layering | Applied: real β incl. int; one warning per fit listing τ; text "None on 1.18.1" (verified); FT3 local |
| B-m12 | minor | warm_start type inconsistent | Applied (= A-m5) |
| B-m13 | minor | adapter stub test timing | Applied (= B8) |

**Revision 2 (2026-11-25).** Critique items delivered to the architect: **none** (`Critiques: []`). Nothing was
rejected. The critic's 25 probe scripts were on disk. The architect re-ran 24 of them, read the saved output of
`heston_fit_starts.py`, and checked every number they print against this contract. F1–F6 and F12 would have failed, been flaky, or mis-specified an asserted test; F7–F11 are documentation.

| id | severity | finding (evidence) | disposition |
|---|---|---|---|
| F1 | major | HE-G10 applied the call floors to puts. `he_g10_puts.py` / `c_heston_vr.py` (two seeds, contract design): put `"conditional"` VR 1.85 / 1.79 (Feller boundary, floor 2) and 1.58 / 1.51 (Feller violated, floor 5). Both are BELOW. Calls reproduce (3.74 / 3.72 / 23.8; 2.42 / 11.1 / 48.2) | Applied: per-right floors in HE-G10; HE9 states the conditional put is the BS put at (S_eff, σ_eff) |
| F2 | major | FT-G7 cond_n (asserted at rtol 1e-2) did not reproduce. Critic `c_merton_cond.py` / `c_merton_cond2.py` and architect `p7_rev2/merton_cond.py` (independent Merton series, brentq IV, central-difference Jacobian) both give joint 38.04, slices 23.28 / 71.10 / 328.93, and reproduce the row's SEs to 4 digits (same design). Column normalization is invariant to parameter scaling, and none of the critic's alternative scalings gives 35.2 / 21.7 / 53.1 / 128.5 | Applied: FT-G7, CH6 evidence, Revision 1 note, Appendix A. The weak-identification conclusion is unchanged (only τ 1 exceeds `COND_WARN`) |
| F3 | major | HE-G3 asserted "one pass per (T, parameter set)" exactly, but HE4 refines adaptively and each doubling is a new node set. `he_g3_passes.py`: the committed engine makes 2 `_integrals` passes (n_refinements 1) at every tested T. Also, "T and parameter bumps add one each" undercounts central differences (two states) | Applied: HE-G3 counts 1 + n_refinements per T group plus 2 per bumped T, κ, θ, ξ, ρ (10), and none for S, r, q, v0. New diagnostic `n_refinements` on `price_grid` (§4.1, HE4) |
| F4 | major | HE-G2 asserted ρ_r + ε = −τV at rtol 2e-6 on τV. `he_g5_tol.py` (committed HE5 bump steps): residual 1.9e-6 absolute at K 120 = 5.8e-6 of τV, so it would FAIL. The independent oracle FD gives 1.2e-6 of τV | Applied: \|ρ_r + ε + τV\| ≤ 2e-6·(\|ρ_r\| + \|ε\|) (measured ≤ 1.3e-7). The HE-G5 goldens themselves pass (max rel 8.9e-7 vs rtol 2e-6) |
| F5 | major | SF-G5 printed the strike-space value (−4.828657e-5) under the log-moneyness formula g/√(2πw)·e^{−d₋²/2}, which gives −1.163326e-4 (`c_svi.py`; architect inline: ratio K = e^{0.8793} = 2.409). A builder following the text fails rtol 1e-5 | Applied: the formula carries 1/K; both values printed |
| F6 | major | SB-G8 gamma 0.0202515772 is 9.6e-7 low. `c_sabr_gamma.py` (60-digit Decimal, h 1e-5 and 1e-7·F): 0.0202515967444. Architect: the float stable-form second difference converges to it (0.0202515964531 at h 1e-4·F); the reader's probe9 took a complex-step Δ through numpy's complex `log1p`, which is evaluated as log(1 + z) (real-part relative error 1.1e-13 at 1e-4). At rtol 1e-6 the row would pass or fail depending on the step | Applied: SB-G8 golden, the SB3 warning, the §1.4 porting note (do not port probe9 (d)'s gamma), Appendix A |
| F7 | minor | §1.4 heston oracle: "the FD four-way vega set at the HE-G3 point". The point is HE-G5's | Applied |
| F8 | minor | CH-G4 listed the κ, θ-fixed condition numbers out of τ order (critic `c_heston_ident.py`: τ .1 2.74, τ .5 1.86, τ 2 2.16). Only "< 1e1" is asserted | Applied: labelled order in §3.2 and Appendix A |
| F9 | minor | SF-G6 printed min d²C/dK² −0.150 and +7.06e-5 / +7.45e-5. `c_interp.py` on a 401-point k grid gives −0.0057 and +7.46e-5 / +7.86e-5: the linear kinks are Dirac-like and the magnitudes depend on the grid. Only signs and IV errors are asserted, and those reproduce (0.745 / 0.522 / 0.146; same three nodes) | Applied: grid-dependence note |
| F10 | minor | `heston_fit_starts.py`: LHS starts 1, 2 and 4 of the FT-G1 design all recover the truth (max rel ≤ 2.9e-12), at 2.1–3.0 s per start under concurrent load against 1.3–1.6 s idle. The 30 s guard still holds (≤ 15 s) | Applied: timing ranges in §5.2, §13.4, Appendix A |
| F11 | minor | VC2 printed the naive CIR form's error at ξ 0.05 as ~5e-10 vol pts. `c_volswap.py` (naive form, `quad` with roundoff warnings) is 1.2e-6 off at ξ 0.05 and 6e-7 off at ξ 0.1. Its cancellation-free twin `c_volswap2.py` matches VC-G1 (19.9409642001 at ξ 0.1). The rule (cancellation-free form only) is unchanged; only the motivation's magnitude was understated | Applied: VC2 text |
| F12 | major | VC-G9 asserted rtol 1e-8 on values < 1e-6, contour agreement included. `c_volswap.py`: the ξ .4 cap value 3.3215395206e-7 (contour 2/c) moves to 3.3215395672e-7 / 3.3215395708e-7 at 1/c and 5/c. That is 1.4e-8 / 1.5e-8 relative but only 5e-15 absolute, because the cap value is a difference of O(0.04) quantities. The test would be flaky or fail | Applied: atol 1e-13 for values < 1e-6 and atol 1e-12 for contour agreement; rtol 1e-10 otherwise |

**Confirmed without change** (critic probes re-run, values within the stated tolerances):
- **Heston:** HE-G1 node-set invariance (7.8e-16 vs 2e-12); HE-G4 (all closed forms; the dxi one-sided limit −1.52666, committed −1.5266634); HE-G5 goldens and the Euler identity (residual 6.6e-7, atol 1e-5); HE-G6; HE-G2 time scaling; HE-G7 σ∞ (closed form = −8 min Λ to 1e-14; IVs at T 1 / 5 / 10 / 30); RC-G1 (V's 1e-13; differences ≤ 7.9e-11 vs rtol 1e-9); CH-G4.
- **Calibration and fits:** CH4 LHS (the readers' `permuted` form is bit-identical to the CH4 algorithm); FT-G6 (Set A ATM IVs, σ0); MS-37 table; FT-G7 SEs.
- **SABR:** SB-G5 cubic, SB-G6, SB-G7, SB-G9, SB-G10.
- **Surface, rates, Monte Carlo, vol swaps:** SF-G5 g and interval; SF-G8 symmetry; BX-G1 … BX-G9 (including −361.94 bp and 10.0875 > D); CV-G1 (100k paths within rtol 3%); VC-G1 … VC-G6 and VC-G9 (contours a ∈ {1, 2, 5}/c agree; the cancellation-free CIR form matches VC-G1; see F11 for the naive form).

---

## Amendments after review (2026-11-30)

The Phase 7 independent review (five areas, 26 findings: 3 major, 23 minor) and its fix round changed the statements
below. 24 findings are fixed; for two of them (R4-3, R5-07) the current default is kept pending an owner decision
(CHANGELOG v0.8.0 O-3 / O-6). R1-SS-02 is mitigated by a warning and R1-SS-06 is not changed (both are open owner
decisions, CHANGELOG O-2 / O-1, defaults below). The body above is kept as the builders used it; where the body and this section disagree,
this section (and the code, tests and `docs/conventions.md` §12) win. Each item names the sections it amends, the
review id and the regression tests that pin the new behaviour (paths under `src/dlab/tests/`). The review found no new
spec error with numeric evidence, so no "Review-round additions" were made to `specs/ERRATA.md`; item 5 refines the
dlab-side correction text of ERRATA MS-35 (an implementation clarification, recorded here, in the ERRATA review-round clarifications and in TRACEABILITY).

0. **Header, §1.1, §13 — branch.** Phase 7 was built, reviewed and closed out on the orchestration branch
   `spec-integration/auto` (which carries the Phase 6 commit 38b665b, v0.7.0), not on `spec-integration/phase-7`.
   Every "`spec-integration/phase-7`" above reads `spec-integration/auto`. One local commit at close-out, no push.
1. **§0.5 "RuntimeWarnings are never emitted", SF8, SF9, SF11, SF10 — non-positive interpolated total variance
   (R1-SS-01 major).** A slice interpolant (natural cubic) can undershoot to w ≤ 0 between nodes. Every run of
   check-grid points with finite w ≤ 0 now gives a `"butterfly_durrleman"` finding (detail "non-positive total
   variance w <= 0 of the interpolant ...; Durrleman g undefined", magnitude −w, tol 0) and
   `ArbitrageReport.diagnostics["n_nonpositive_w"]` (slice → count); `min_g` stays NaN there. `VolSurface.iv(...,
   return_info=True)` gains a per-cell `info["code"]` ("ok" | "nan_input" | "nonpositive_total_variance");
   `OTMPrice` returns NaN at w ≤ 0 silently; `skew_spot_vol_beta` raises ValueError naming K. `total_variance()`
   still returns the raw interpolant value. Tests: `vol/test_surface_review_fixes.py`
   (`::test_cubic_undershoot_build_emits_no_runtime_warning_and_flags_nonpositive_w`,
   `::test_cubic_undershoot_iv_is_nan_with_a_diagnostic_code`,
   `::test_cubic_undershoot_otm_price_and_skew_beta_do_not_misbehave`,
   `::test_pchip_on_the_same_chain_has_no_nonpositive_w_finding`).
2. **SF2, SF3 — WLS parity with locked or NaN-spread pairs (R1-SS-03).** `parity_weighting="wls_spread"` excludes pairs
   without a finite weight per slice (`parity["n_pairs_dropped_spread"]`; `parity["n_pairs"]` counts the pairs used);
   fewer than 2 usable pairs make the slice `forward_unavailable` (parity status `insufficient_pairs`). The ValueError
   naming `parity_weighting` remains only when no used pair in the snapshot has a finite spread. Tests:
   `vol/test_surface_review_fixes.py::test_wls_spread_with_one_locked_pair_does_not_raise_and_excludes_the_pair`,
   `::test_wls_spread_all_pairs_locked_in_one_expiry_gives_forward_unavailable`.
3. **CH5, CH6, CH9 — SEs and RMSE at a penalized solution (R2-CAL-1 major; ERRATA HP-33).** Quotes whose model IV is
   non-finite at the solution (the HP-33 penalty rows) are dropped from J, r and n before cond_n, the singular values,
   the weakest direction, the classical and HC1 SEs and the residual dof; `diagnostics["se_meta"]
   ["n_penalized_at_solution"]` records the count. `rmse_iv`, `rmse_vol_pts` and `rmse_weighted` are computed over the
   quotes with a finite model IV (`diagnostics["rmse_n_quotes"]`). `result.jacobian` and `cost` keep every row. On the
   review toy the classical SEs fell from (0.1081, 0.8905) to (5.2440e-4, 4.3181e-3) = OLS, and the spurious
   `weakly_identified` disappeared. Tests: `calibration/test_penalized_and_dof_se.py::test_penalized_quote_is_excluded_from_se_cond_and_rmse`,
   `::test_penalized_quote_vega_weights_sandwich_matches_independent_wls`.
4. **CH6, CH7, CH8, CH9 — two new result warnings (R2-CAL-2, R2-CAL-4).** `"no_residual_dof"` when the valued quotes
   are ≤ the free parameters not at a bound (SEs NaN; `identified` is unchanged, CH6's definition is kept; n == p is
   still fitted, CH7); `"not_converged"` whenever the best start's scipy `success` is False. Both propagate to
   `SliceFits` (τ-prefixed), `HestonFit`, `MertonFit` and `SABRFit`. `fit_heston(scope="per_slice", from_joint=...)`
   refuses a joint fit that did not converge (ValueError naming from_joint, with its status). Tests:
   `calibration/test_penalized_and_dof_se.py::test_per_slice_with_n_equal_p_warns_no_residual_dof`,
   `::test_penalized_rows_leaving_no_dof_warn_no_residual_dof`,
   `calibration/test_heston_domain_and_from_joint.py::test_from_joint_not_converged_is_refused`,
   `::test_not_converged_result_lists_the_warning`.
5. **SB5 and ERRATA MS-35's correction — the branch end is a local maximum (R1-SS-04).** α_crit is the smallest
   positive stationary point of g(α) = c3α³ + c2α² + c1α that is a local **maximum** (g'' < 0), and an accepted root
   must have g' > 0. When c1 < 0 the first stationary point is a minimum: α_crit = ∞ and the unique increasing root is
   returned (`alpha_from_atm(0.3, 1, 10, 1, .99, 3)` = 0.43343671, code "ok"; before: NaN with
   `sigma_atm_above_branch_max` and a meaningless branch_max −0.215). c1 < 0 with ρν < 0 gives `no_positive_root`.
   Tests: `vol/test_sabr_review_fixes.py::test_alpha_from_atm_c1_negative_takes_the_increasing_root`,
   `::test_alpha_from_atm_c1_negative_vector_and_quadratic_with_downward_slope`.
6. **SB6 — gamma step (R1-SS-05; deviation from "h_F = 1e-4·F").** For the non-sticky conventions the gamma step is
   h_F = min(1e-4·F, 1e-3·F·σ_B·√T) per cell (1e-4·F when the width is not finite and positive). Unchanged at S1, T 1
   (SB-G8 holds); at T 1e-6 the gamma is 19.947111 against the reference 19.947 (before 19.146). Test:
   `vol/test_sabr_review_fixes.py::test_gamma_matches_black_closed_form_at_short_expiry_when_nu_is_zero`.
7. **§6.1 `sabr_model` free-mode α box (R1-SS-02; open owner decision).** The frozen `sabr_model(*, beta, mode,
   sigma_atm, nu_max)` has no forward, so its free-mode box is [1e-3·min σ_ATM, 10·max σ_ATM] (exact for β = 1 only);
   `fit_smile` builds the contract's F-scaled box. For β < 1 the spec's seed emits a `UserWarning` when σ_ATM·F^{1−β}
   lies outside the box (it also fires under a correct bounds override). Default in force: the forward-free box plus
   the warning, recorded as a deviation; alternative: a forward keyword on `sabr_model`. Tests:
   `calibration/test_sabr_model_free_box.py`.
8. **§6.1 `calibration.sabr.fit_smile(scope=...)` (R1-SS-06; open owner decision).** Not changed: the frozen
   signature has no `scope`, so `calibration.sabr.fit_smile(..., scope="joint")` raises TypeError; the documented
   entry point `vol.sabr.fit_smile` raises ValueError naming scope. Default in force: unchanged; alternative: a
   trailing keyword-only `scope="per_slice"`.
9. **FT2, HE2 — Heston bounds domain (R2-CAL-3).** `heston_model` and `fit_heston` raise ValueError naming bounds when
   the resolved bounds leave the HestonParams domain (κ, θ, v0 lower bounds > 0; ξ ≥ 0; −1 < ρ < 1), before any fit.
   A generic `CalibrationProblem(bounds=...)` override is not checked (no hook in the frozen `ModelSpec`); it still
   fails, from HestonParams, without naming bounds. Tests: `calibration/test_heston_domain_and_from_joint.py`
   (`::test_heston_model_refuses_bounds_outside_the_domain`,
   `::test_fit_heston_refuses_bounds_outside_the_domain_before_fitting`, `::test_heston_domain_edges_inside_are_accepted`).
10. **HE4 — v0-clustered re-solves in `price_grid` (R3-HMC-01).** Cells of a T group that miss `quad_tol` on the shared
    node set are re-solved on v0-clustered node sets (bisection at the geometric mean of the v0 range; at most 16
    re-solves per group); a cell takes a re-solved value only when its error estimate is smaller. New
    `diagnostics["v0_clusters"][T]` (only for re-solved groups); `n_cf_table_passes` counts the re-solve passes; the
    failure warning distinguishes "N cell(s)" from "every cell". Also covers `vega_report`. Tests:
    `heston/test_price_grid_v0_spread.py`.
11. **HE2 — `HestonParams.replace` (R3-HMC-02).** `replace(measure=...)` and `replace(lam=...)` raise ValueError
    pointing to `to_p` / `from_p` (the only routes between P and Q). Test:
    `heston/test_heston_params.py::test_replace_refuses_measure_and_lam`.
12. **HE5, HE6 — `rho_b` units text (R3-HMC-03; ERRATA GV-02).** "dV/dr with the carry b = r − q held fixed (r and q
    shifted together): −τV, per 1.00 of rate". The value is unchanged. Tests: `heston/test_rho_b_units.py`.
13. **BX2, BX5, BX6, §8.1 — own-τ rates across premium settlements (R4-1 major, R4-2).** When the quotes at one payoff
    settlement carry different premium settlements: dealer_run medians and mid-only medians are medians of each
    quote's own-τ rate (the price median over the mean τ was about 30 bp off); firm best bid / best ask rank by own-τ
    rate (lowest borrow rate / highest lend rate, ties to the latest quote); a pair is crossed by price only at one
    common τ, otherwise when borrow rate < lend rate; the mid is the midpoint price at one common τ, otherwise the mean
    of the two side rates. Equal-τ results are unchanged; the point's `tau` / `premium_settlement` remain the latest
    premium's. The oracle `_p7_oracle/rates.py` applies the same rules (independently re-written). Tests:
    `rates/test_box_own_tau.py`, `infra/test_p7_oracle_rates.py::test_waterfall_mixed_premium_settlements_combine_own_tau_rates`.
14. **BX4 — crossed counts (R4-5).** `flag_counts["crossed"]` and `excluded_counts["crossed"]` count quotes (every quote
    of a crossed pair); new `excluded_counts["crossed_pairs"]`; `flag_counts["wide"]` counts pairs. Tests:
    `rates/test_box_own_tau.py::test_crossed_counts_are_per_quote_with_a_pair_counter`,
    `rates/test_box_qc.py::test_crossed_pair_is_excluded_from_blending`.
15. **BX5 — an all-crossed tier (R4-3; open owner decision).** Kept: a tier whose pairs are all crossed wins the
    waterfall with NaN rates and status `"all_pairs_crossed"` (its quotes passed QC, BX4 excludes crossed pairs from
    blending only); new `diagnostics["next_valid_tier"]` names the lower tier with a valid quote. Default in force:
    block; alternative: fall through (box_rate_points, this text and the oracle change together). Test:
    `rates/test_box_own_tau.py::test_all_crossed_firm_tier_records_the_next_valid_tier`.
16. **RC3, §0.5 adapter label — time extrapolation (R4-4).** A surface-sourced `CalibratedSurfaceAdapter` whose τ is
    time-extrapolated under `time_extrapolation="flat"` is labelled `"Q-model:flat_wing"`; new
    `diagnostics["time_extrapolated"]` (None for a duck-typed surface without `return_info`). A τ between expiries is
    accepted as the surface's total-variance interpolation (`"Q-model-free"`); RC3's "one expiry" reads "one τ". Test:
    `structures/test_calibrated_surface_adapter.py::test_time_extrapolated_tau_is_labelled_flat_wing`.
17. **VC7 / input policy — `params.rho` (R5-03).** With `params=` routing, `params.rho` is validated like the scalar
    `rho` (finite real, not bool, in [−1, 1]; ValueError naming "params.rho") in `vol_swap_strike` and
    `capped_variance_expectation`. Tests: `varswaps/test_convexity_input_policy.py::test_params_rho_gets_the_same_validation_as_the_scalar_route`,
    `::test_valid_params_rho_and_missing_rho_are_accepted`.
18. **§10.1 F5 caption and band (R5-01, R5-04).** The VC-G1 contract-cell note appears only for (κ, θ, v0, T) =
    (2, .04, .04, 1), otherwise "caller-chosen parameters"; the Taylor-unreliable band starts at the interpolated
    crossing sd(X)/E(X) = 0.5 (ξ ≈ 0.3241 on the default cell), not at the first flagged node. The F5 PNG was
    regenerated. Tests: `viz/test_varswaps_f5_plot_data.py::test_caller_parameters_are_not_labelled_as_the_contract_cell`,
    `::test_default_cell_carries_the_vc_g1_note`, `viz/test_varswaps_f5_figure.py::test_taylor_band_starts_at_the_sd_over_mean_threshold`,
    `::test_taylor_band_covers_the_whole_grid_when_the_first_node_is_flagged`.
19. **Test-only changes (no contract statement changed).** `viz/test_varswaps_f5_plot_data.py::test_atm_iv_at_a_cell_that_separates_kappa_theta_v0_and_t`
    (R5-02); the capped-variance MC test lost its unjustified `abs_floor` (R5-05); the `mark_variance_swap`-unchanged
    test now pins NaN outputs and `CAP_REASON` (R5-06); the subprocess import test of the F5 module was trimmed and
    left unmarked (about 3 s alone; R5-07, default kept pending owner decision O-6); `QuoteSet.from_arrays` documents that τ must be 1-D (R2-CAL-5,
    `calibration/test_quote_set.py::test_from_arrays_scalar_rule_matches_the_docstring`).

**Build-wave departures recorded at close-out (not review findings).** These were reported by builders at their gates
and are in force: `BoxQuote.snapshot_tau` (an extra trailing keyword-only field carrying the snapshot τ when
`tau_source == "snapshot_tau"`), the point tier `"none"` with status `"no_valid_quote"` and the extra constant
`rates.box_spreads.STYLES` (B7); `CalibratedSurfaceAdapter.iv_info(K)` and the rule "a model-source cell whose IV code
is not "ok" (including `low_vega`) is NaN" (B6; RC3 assumed `model_smile` returned NaN at K = 0.01 F, it returns 0.654
with code `low_vega`); `sabr_risks(hold="atm")` by the implicit-function derivative of the α re-solve and the
closed-form sticky-strike gamma (B5); `SELadder.beta` / `diagnostics["betas"]` hold per-strike arrays for a 1-D K under
`beta="regression"`, the `"closed_form_limit"` code, and the CV-G2 put N 12 cap 1.20 (golden ratio 1.131; B8);
`discrete_monitoring_ratio` uses the Stirling series for N ≥ 64 and `capped_variance_expectation` computes caps above
25·E X (NaN plus a diagnostic when quad warns; B9); figure and notebook tests skip through
`pytest.importorskip("matplotlib")` (the reason names the extra; B9); `vol.sabr.density_check` merges grid and quote
nodes within 1e-12 relative (G10 fix of a near-duplicate-node defect); `vol.surface.lee_slope_ok(±inf)` raises naming
`slope` (G10, D-inf); the CH-G2 unit-weight δ ratio is 0.54 (seed 10037 ends at a bound; the contract printed 0.64) and
FT-G4 compares the price-space fit on the 223 of 300 quotes with a market IV (B2, B4); eleven frozen result types have
no `units` field and §0.5 labels some non-field keys (G10 labels test exemptions).
