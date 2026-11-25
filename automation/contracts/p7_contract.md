# Phase 7 interface contract — Q calibration & rates (binding for every Phase 7 builder)

> **G0 ERRATA id map (to be published at G0; applied to this file by one find/replace).**
> The ids below are **drafted** as HP-30 … HP-32, MS-33 … MS-38, VS-24. They assume the entry headings present in the
> Phase 6 working tree on 2026-11-24 (highest `**HP-29**`, `**MS-32**`, `**VS-23**`; Phase 6 added GV-23 … GV-30,
> RV-23 … RV-27, MS-32, DO-28 on top of commit 2cc035c, whose highest MS heading is MS-31). At G0 the lead re-derives the
> next free id per prefix from the entry **headings** of `specs/ERRATA.md` (`**XX-NN**` at line start, not prose) on
> the Phase 6 close-out commit, publishes the map `drafted → final` here and in `docs/runbooks/phase7_data_gated.md` §5,
> and applies it by one find/replace before any builder starts. `trace_check` only checks that an id exists, so a
> mis-assigned id would pass silently. Two reader drafts already collided with Phase 6 (the SABR root-rule entry and the
> SE-ladder entry were both drafted as MS-32): both are redrafted below.

Repo: `<repo>` (package `dlab`). Branch `spec-integration/phase-7`, created by the lead
from `spec-integration/phase-6` **only after the Phase 6 close-out commit exists** (Phase 6 is being built on its branch
while this contract is written; nothing here relies on half-written Phase 6 files). Read AGENTS.md first; this file adds
the Phase 7 specifics.

- **Plan of record:** IMPLEMENTATION_PLAN.md §1.5 (Vega semantics: `vega_kind`, never mix kinds; MFIV ownership in
  `measures.py`; Curves: `core/curves.py`, `rates/box_spreads.py` consumes it; Signatures; IV failure), §2.2 layout
  (`vol/surface.py`, `vol/sabr.py` [N P7]; `calibration/least_squares.py`, `heston.py`, `merton.py` [N P7];
  `rates/box_spreads.py` [N P7]; `models/heston.py` [X P1/P7] HestonParams and paths with ∫v; `attribution/recalibration.py`
  [N P7]; `models/monte_carlo.py` [X]), §2.3 items 16–18, §2.4 (`OptionChainSnapshot`, `DiscountCurve`), §4 Phase 7, §5
  (tiers, tolerances), §7 (Heston calibration scope; snapshot time in `OptionChainSnapshot.asof`).
- **Conventions:** docs/conventions.md (§1–§10 in force; Phase 6 adds §11 at its close-out; this phase adds §12, built
  from §0.5 below, and moves the §1 row "Box-spread / curve rates" from [P7] to [in force]).
- **Requirements:** SPEC_heston_pq_box_rates.md (§1.3, §3.1, §3.3–§3.5, §3.7, §3.8, §5, §6 A3–A6, A8, §7, §8 Phase 2,
  §9 Groups 1, 2, 4), SPEC_DERIVATIVES_LAB.md (§2.4 bug #15, §3.3 control variates, §3.6–§3.9 Merton / Heston / SABR,
  §4 item 7, §6.3, §6.6–§6.9, §9), SPEC_variance_swaps.md (§3.7, §3.8 caps, §4 Figure 5, §6.6), SPEC_GREEK_PNL_ATTRIBUTION.md
  (§7.2 #8, §10.3 #6 recalibration). Catalog cards in scope: HP.C04, HP.C06, HP.C07, HP.C08, HP.C09, HP.C14 (HP.C13
  consumed), HP.C02 / HP.C15 gaps (vectorization, CF caching), HP.C05 / HP.C16 carry-overs; MS.C09, MS.C18, MS.C26, MS.C28;
  VS.C11, VS.C13 (value function only), VS.C16 (F5); DO.C03 (adapter); GP.C20 (recalibration part). Not in scope:
  HP.C03, HP.C17 (P8), MS.C20–MS.C23, MS.C27 (deferred), VS.C14, HP.C15, HP.C18 (§14).
- **Corrections:** specs/ERRATA.md sections HP (HP-01 … HP-29 and the Phase 6 additions), MS (MS-02, MS-03, MS-04, MS-05,
  MS-09, MS-12, MS-17, MS-26, MS-27, MS-31), VS (VS-08, VS-10, VS-12, VS-14, VS-18, VS-19, VS-20, VS-23), ME-15, DO-01,
  DO-17, DO-20, DO-28, GV-15, GV-30, the stale-claims tables and reader flags of those sections, and the §0.4 entries
  below. Read them before coding: the specs are requirements, not truth (D8: never edit `specs/SPEC_*` or
  `specs/COMPONENT_CATALOG.md`).

The public Phase 2–6 APIs listed in §0.6 are stable. Rely on nothing else.

**Revision 1 (2026-11-24).** Five readers produced it: (1) `vol.surface` + the calibration harness (+ the P6-deferred
`implied_vol` R1 item); (2) Heston (HestonParams, vectorization and CF caching, four-way vega, Forde-Jacquier,
recalibration, Heston MC, CIR law); (3) SABR and the Merton fit; (4) box spreads, vol-swap convexity, MC control
variates; (5) inventory of the committed code (APIs, pins, pitfalls, performance, a builder layout). Every golden below
was recomputed by the readers with independent numpy/scipy oracles that never import `dlab` (scripts under
`scratchpad/p7_design/{surface_calib,heston,sabr_merton,box_volswap_cv}/` and `scratchpad/p7_inventory/`; Appendix B);
`dlab` was imported read-only only to measure existing behaviour (labelled **Measured**). The architect:
- re-ran a cross-section independently (`scratchpad/p7_design/arch_spot.py`, numpy/scipy only): σ_∞ = 0.19323984797364
  (both the Λ minimization and the closed form), K_vol at ξ .1/.4/.8/1.2 = 19.940964200 / 19.162189953 / 17.507636595 /
  15.891340768 vol pts (the naive Laplace form raised an `IntegrationWarning`, confirming the cancellation-free rule
  VC2), Var∫v 6.092101976231e-4, the HP-10 borrow / lend 0.0506356160 / 0.0485853851, the synthetic box mid
  19.555024743866728 (r recovered to 5e-17), 4.30% ACT/360 → 0.043361986483, the MS-09 SABR ATM 0.13676910826034083 and
  cubic roots 0.03 / 0.145996894 ± 1.557332685i, the ν = 0 identity 0.25, the ρ = 0 symmetry 0.20514947981954254, w(0.5)
  0.02375 / σ 0.2179449472, Merton MS-04 14.500570058, the Durrleman min g −0.0328636 at k 0.8793 and the interval
  [0.6425, 1.2569], the ξ = 0 four-way vega (price 5.258500920139, dV/dv0 50.550536867020, dV/dθ 47.053722444961,
  parallel 97.604259311982), the SVI wing slopes 0.1738286 / 0.0923714, the variance-matched start 0.14460928633412456,
  the χ floor 0.9990084310 (N 252) and the Eq. 27 VRP 0.009670961769. All match the readers to the printed digits.
- re-verified every upstream signature of §0.6 on an export of commit 2cc035c (`scratchpad/p7_inventory/tree`, git blob
  hashes of five key files identical; probe `scratchpad/p7_design/arch_api_probe.py`). `git diff --stat 2cc035c` over
  `models`, `vol`, `data`, `core`, `measures.py`, `attribution`, `exposure`, `varswaps` is empty in the Phase 6 working
  tree, so Phase 6 has not moved any upstream API Phase 7 uses (re-checked at G0, §1.1).
- resolved the reader conflicts: (a) reader 2's `params=` keyword on `heston.price` / `price_mc` is **rejected**:
  `exposure.pricing._allowed_params` and `greeks.numerical._check_kwargs` derive the allowed book-level parameters from
  `inspect.signature`, so any new keyword silently becomes a PricerSpec parameter; `HestonParams.as_kwargs()` serves the
  same purpose (HE2); (b) reader 2's lifting of `_require_scalars` inside `heston.price` is replaced by a new
  `heston.price_grid` (HE3), so `heston.price` stays bit-identical (Phase 4 anchors 13.8086% / 6.7993) and its pinned
  "vectorized over K only" test is untouched; (c) the CIR integrated-variance law lives once in `models/heston.py`
  (HE8) and `varswaps.convexity` consumes it; (d) the calibration scope conflict (plan §7 per-slice vs HP §6 A4 joint)
  is resolved per model (CH8), with HP-30 as the evidence; (e) the legacy CF–MC test is kept and two new tests are added
  (HE10) instead of editing a Phase 1 file; (f) the bug-#15 demonstration uses both the deterministic sandwich-SE
  ordering (reader 3, non-slow) and the seeded rms ratio (reader 1, slow) (CF7).

**Notation.**
- k = ln(K/F_τ) (forward log-moneyness); w = σ²τ (total implied variance, decimal²); "vol pts" = 100 × decimal vol;
  "var pts" = 1e4 × decimal variance (variance-swap units, only through `varswaps.conventions`).
- Heston parameters use the repo names `kappa, theta, xi, rho, v0` (κ*, θ*, ξ, ρ, v0), all risk-neutral (starred) unless
  a type says `P`. The spec's σ for vol-of-vol is ξ here (ERRATA HP reader flag). θ is the long-run variance, never the
  Greek theta.
- SABR: (α, β, ρ, ν); σ_B = Hagan lognormal Black vol; σ_ATM = σ_B(K = F).
- Merton: (σ, λ, μ_J, δ) = diffusion vol, jump intensity, mean and sd of the log jump (repo names `sigma, lam, mu_j, delta`).
- `J` = residual Jacobian (n × p) at the solution; `cond_n` = s_max/s_min of J·D⁻¹ with D = diag(‖J_j‖) (column-normalized,
  units-invariant). `z_B(m, α)` = Bonferroni normal quantile (`dlab.tests._helpers.bonferroni_z`).
- `= EMPTY` means a read-only empty mapping (`dlab.core.snapshot.EMPTY`).

---

## 0. Decisions in force

### 0.1 Owner decisions carried (implement exactly)
- **D1–D8** (IMPLEMENTATION_PLAN "Owner decisions"). In Phase 7:
  - **D2** numpy + scipy core. matplotlib only in `dlab/viz` and `notebooks/`, lazily (`require_extra`); pandas only in
    `dlab/data/io.py`; statsmodels / `arch` never (P7 has no `[stats]` oracle). `mpmath` is absent from both venvs (use
    `decimal.Decimal` for high-precision oracles, as reader 3 did).
  - **D5** display theta per calendar day (÷365), only through `dlab.greeks.units`.
  - **D8** specs immutable; corrections go in ERRATA (§0.4).
- **R1 return shapes.** All-0-d input gives Python floats; any ndim ≥ 1 input gives arrays of the broadcast shape
  ((1,) stays (1,)). Applies to every kernel and closed form in this phase (§0.5 lists them). Fitters, surfaces,
  simulations and reports return result objects holding read-only arrays: they are **outside R1** (stated in each
  docstring); result-object scalars are Python floats.
- **R2** Dirac gamma is NaN plus a warning (Heston `price_grid` at T = 0, S = K; SABR at T = 0, K = F).
- **R3** default seed `DEFAULT_SEED` (0); `seed=None` draws and records entropy; `seed=diagnostics["seed"]` replays; a
  Generator is recorded as `"generator"`. Applies to the LHS multistart (CH4), Heston paths and MC estimators (HE9,
  HE10), the MC control variates (CV1–CV5) and the synthetic chain generator (CH12). Deterministic components (surface,
  closed forms, Laplace kernels, box math, recalibration) take no seed.
- **Execution decision (2026-11-23).** Phases run back to back. At close-out the lead makes one local commit on
  `spec-integration/phase-7` and never pushes. Builders never commit.

### 0.2 Carried lead defaults (Phases 2–6; unchanged)
- **D-inf**: ±inf in a numeric input raises ValueError naming the argument. Parameter objects (`HestonParams`,
  `SABRParams`, `MertonParams`, `ParamSpec` bounds, `BoxQC`) and fitter inputs also refuse NaN; vectorized kernels
  propagate NaN cell by cell; bools are refused where a number is required. **No new exemptions in P7.** The
  `vol.implied_vol` legacy behaviour (inf price / r / q → NaN `nan_input`; inf S / K / T raise) is **not** changed in P7
  (owner item, §15 Q12); new code never passes it an inf (it validates first).
- **D-measure**: every pricer sets `PricingResult.measure` and `model_id`; every new result type carries a validated
  label (§0.5), single-or-mixed rule: one label → `measure`; mixed → `measures` (field → tuple of component labels) and
  no `measure`.
- **Phase 3 L-rules that apply here:**

| rule | what it means for Phase 7 |
|---|---|
| L1 | ACT/365F calendar years for τ; caller-supplied UTC instants (`core.daycount.to_utc_instant`); box τ to an explicit settlement instant (BX2) |
| L4 | Vol move sticky-strike (the `CalibratedSurfaceAdapter` freezes F at construction; recalibration revalues at fixed parameters) |
| L7 | Book entry points refuse a stale τ (`recalibration_decomposition` through `exposure.pricing.snapshot_states`, `allow_stale_tau=False`) |
| L10 | Missing propagates; no `nansum` / `nanmean` in new code (explicit finite masks with counts) |
| L11 | Never sum σ-derivatives across different `vol_basis` / `vega_kind` (Heston extras are labelled per unit; SABR vega carries `vol_basis="model:sabr:sigma_atm"`) |

- **Phase 4 rules carried:** S9 (sticky-strike marks), S12 (no RNG in `dlab/structures`), typed exceptions subclass
  `ValueError`, `eq=False` on result types, structures hygiene (no `u_max` / `n_nodes` identifiers in `dlab/structures`).
- **Phase 5 rules carried:** V2 (explicit drift: every path model takes `mu`; a Q label requires `r`, `q` and
  |μ − (r − q)| ≤ 1e-15·max(1, |r − q|)), V3 (documented stream layout), V5 (one MFIV implementation), the varswaps
  unit-literal hygiene (no NUMBER token 1e4, 1e-4, 100, 0.01, 252, 365 outside `varswaps/conventions.py`; it scans
  `varswaps/convexity.py` automatically), the import-graph test pattern, the published ERRATA id-map procedure.
- **Phase 6 rules carried:** VF16 (no `_util/optim.py`; P7's least-squares SE code lives in `calibration/least_squares.py`,
  §15 Q19), DL8 (`vol.implied_vol` is not R1: unpack and reshape with `np.asarray(...).reshape(shape)`), QL4 (no silent
  extrapolation), QL5 (one label at the structures pricer seam; the adapter is a `VolMarks` and carries no label), the
  test-hygiene rule (`infra/test_p6_test_hygiene.py` pattern), `-W error::RuntimeWarning` before every gate, warnings of
  third-party optimizers recorded via `warnings.catch_warnings(record=True)` and `np.errstate` (VF4), the per-domain
  oracle package with sub-gates, G-gate vacuity skips in hygiene files until G10.

### 0.3 Phase 7 lead defaults (reported to the owner, changeable; §15 lists the questions)

**SF-rules — `vol.surface`**
- **SF1 Build order (normative).** `build_surface(snapshot, ...)`: (1) an American snapshot raises ValueError naming
  `style` unless `allow_american=True`, which sets `diagnostics["american_flag"]=True` (parity is only an inequality; the
  MFIV precedent); (2) `snapshot.filter_quotes(**filters)` with the per-expiry rule counts kept; (3) forward and DF per
  expiry (SF2); (4) OTM selection and IV inversion (SF3); (5) weights (SF4); (6) interpolant (SF5, SF6) and the arbitrage
  report (SF7). Expiries are grouped by exact τ equality (the `OptionChainSnapshot` rule). A failing expiry gets a status
  in `SLICE_STATUS = ("ok", "no_quotes", "forward_unavailable", "too_few_nodes")` with NaN arrays and is excluded from
  queries; the sweep never raises for a per-expiry failure. Every input row is accounted for exactly once:
  `n_in = n_nodes + Σ exclusion counts` (reasons: each filter rule, `not_otm` (the ITM leg of a strike), `no_otm_quote`,
  each IV failure code, `slice_failed`).
- **SF2 Forward and DF.** `forward="parity"` (default) uses `snapshot.parity_forward(mask)` on the filtered matched pairs
  of that expiry (the existing centred OLS; it reports `status`, `se_F`, `n_pairs`, `resid_sd`, `r_implied`).
  `parity_weighting="wls_spread"` [X] is the inverse-spread WLS on all pairs (weights 1/(h_C² + h_P²), h = half spread);
  `atm_window=None | float` [X] restricts the regression to |ln(K/F₀)| ≤ window (HP A3 literal; HP-32 shows it is worse).
  `forward="snapshot"` uses `snapshot.forward()` (F when given, else S e^{(r−q)τ}); a float is accepted for a
  single-expiry snapshot only. DF: `discount="snapshot"` (default; e^{−rτ}, the curve) or `"parity"` [X] (the fitted DF).
  A parity status ≠ "ok" gives the slice status `forward_unavailable`; the forward **never** falls back silently. Recorded
  per slice: F, DF, `forward_source`, `discount_source`, se_F, n_pairs, resid_sd, r_implied.
- **SF3 OTM selection and inversion.** Per strike the OTM leg: put for K < F, call for K ≥ F. A strike without an OTM quote
  is skipped and counted `no_otm_quote`; never filled from the ITM leg through parity. Inversion in forward space (the
  `measures._edge_iv` mapping, exact for any model whose price depends on S, r, q only through F and DF):
  `implied_vol(mid, F·DF, K, τ, −ln(DF)/τ, 0.0, right, return_info=True)`, always wrapped by a private R1 helper
  (`np.asarray(...).reshape(K.shape)`; DL8). Nodes whose code is `below_lower_bound`, `above_upper_bound`,
  `near_upper_bound`, `at_lower_bound`, `no_convergence`, `expired`, `nan_input` or `overflow` are not nodes (counted).
  `low_vega` nodes stay on the surface, flagged, and are excluded from `to_quotes()` by default. IV half-spread =
  (ask − bid)/(2·vega_mid) (linearized; finite when the bid IV does not exist).
- **SF4 Weights.** `weights ∈ ("vega", "unit", "spread")`: `"vega"` (default) w_i = vega_i/Σ vega over the quotes passed to a
  fit (market vega at the market IV and the slice (F, DF), per 1.00 σ); `"unit"` w_i = 1/n; `"spread"` w_i ∝
  1/half_spread_IV,i² (inverse-variance proxy). The kind is recorded on the surface and in every `QuoteSet`; it decides the
  default SE formula (CH6). Weights stay fixed during a fit. Objective ½ Σ w_i (IV_i^model − IV_i^mkt)²; residual
  r_i = √w_i (IV_i^model − IV_i^mkt).
- **SF5 Strike interpolation (per slice, in k, on total variance w).** `interpolation ∈ ("pchip", "cubic", "linear")`:
  `"pchip"` (default; `scipy.interpolate.PchipInterpolator` on (k_i, w_i)), `"cubic"` (`CubicSpline(bc_type="natural")`),
  `"linear"` (explicit only; a documented negative control). Node values are reproduced exactly. `extrapolation=None`
  (default) raises ValueError naming `K` and the slice's [K_min, K_max] (the PerLegMarks / QuoteLadder QL4 rule);
  `"flat"` holds the edge-node IV (w = iv_edge²·τ) and those cells carry the label `"Q-model:flat_wing"` (precedent
  `"Q-model:bs_flat_edge"`). The arbitrage report (SF7) always runs on the built interpolant.
- **SF6 Time interpolation.** Between bracketing expiries, w is linear in τ at fixed k = ln(K/F(τ)):
  w(k, τ) = w₁(k) + (w₂(k) − w₁(k))(τ − τ₁)/(τ₂ − τ₁) (the formula of `measures.interpolate_total_variance`; one
  formula, wiring-tested against it); F(τ) and DF(τ) are log-linear between slices (constant carry and rate between
  expiries). k must lie inside **both** bracketing slices' k-ranges, else the strike extrapolation policy applies.
  Outside [τ₁, τ_N]: `extrapolation_time=None` (default) raises ValueError naming `tau`; `"flat"` gives
  w = w₁(k)·τ/τ₁ below the first expiry and constant IV beyond the last, labelled `"Q-model:flat_wing"`.
- **SF7 Arbitrage report (never repairs).** Per slice: (a) node checks through `dlab.diagnostics.check_chain` (B6
  monotonicity, B10 convexity, B11 slope, B16 parity, …) on the OTM-derived call prices with
  `TolerancePolicy(mode="market")` and the bid / ask bands; (b) **Durrleman** on the interpolant over a dense k grid
  (`durrleman_points=2001` on [k_min, k_max], plus 401 points on each extrapolated wing out to ±2×(k_max − k_min) when
  `extrapolation="flat"`): g(k) = (1 − k w′/(2w))² − (w′²/4)(1/w + 1/4) + w″/2 < −tol → finding `"butterfly.durrleman"`;
  (c) **kinks**: at every interior node the jump w′(k_i⁺) − w′(k_i⁻) < −tol → finding `"butterfly.kink"` (a negative point
  mass of the density; only the linear interpolant has kinks); (d) **calendar** (new; Phase 5's B4 is American-only): on
  the common k-range of consecutive expiries (dense grid of 401 points), w(k, τ_{i+1}) < w(k, τ_i) − tol → finding
  `"calendar"` (exact under proportional carry; discrete dividends out of scope); (e) **Lee**: the asymptotic slope of w
  in |k| of any extrapolated wing must be ≤ 2 → finding `"wing.lee"` (flat wings have slope 0). `tol` = max(1e-10,
  the IV-band-implied tolerance 2·iv·τ·iv_half_spread) per point for (b)–(d). `arbitrage="flag"` (default; the MFIV
  `parity_gate` precedent) records findings; `"raise"` raises `SurfaceArbitrageError(ValueError)` whose `.report` lists
  **every** finding.
- **SF8 Labels.** `VolSurface.measures`: `{"nodes": ("traded",)` (node IVs and prices: an IV inherits its price's label,
  conventions §4) `, "forward": ("Q-model-free",)` (parity) or `("traded",)` (`forward="snapshot"`) `, "discount":
  ("traded",)` (snapshot r) or `("Q-model-free",)` (parity DF) `, "interpolated": ("Q-model-free",), "flat_wing":
  ("Q-model:flat_wing",)}`; `model_id = "vol_surface:<interpolation>"`. A surface built from model prices
  (`surface_from_nodes(node_measure="Q-model:<id>")`, used by `CalibrationResult.model_surface`) labels nodes and
  interpolated values `"Q-model:<id>"`. `iv(..., return_info=True)` returns a per-cell `source` code ∈ {`node`,
  `interpolated`, `flat_wing`} so a caller can map each value to its label.
- **SF9 Skew-implied spot-vol β [H] (GV-30; P6 deferral).** `skew_spot_vol_beta(skew, *, rule)` with
  `rule ∈ ("sticky_strike", "sticky_moneyness", "sticky_local_vol")` **required** (never defaulted): 0, −s, +s
  respectively, s = dσ/d ln K at the money (`VolSurface.atm_skew(tau)` = w′(0)/(2σ_ATM τ)). `sticky_local_vol` is the
  short-τ rule of thumb [H]. Label `"Q-model:smile_dynamics:<rule>"`. Feeding the float into P6
  `greeks.shadow.shadow_greeks` works, but P6's `ShadowGreeks` labels β `"P"` (P6 GS6): recorded limitation, §15 Q16.
- **SF10 Adapter.** `structures.marks.CalibratedSurfaceAdapter` (same name; DO.C03) exposes one expiry of a `VolSurface`
  as a `VolMarks`: σ(K) = √(w(ln(K/F_frozen), τ)/τ) with F frozen at construction (DO-17, S9); a calibrated model enters
  through `CalibrationResult.model_surface(...)`, so the adapter has one input type. No module-level import of
  `dlab.vol` / `dlab.calibration` from `structures` (duck typing: the source must expose `forward(tau)`, `iv(K, tau, *,
  extrapolation)`, `slice_at(tau)`). Multi-expiry (K, T) ladders stay deferred (§14).

**CH-rules — calibration harness (`calibration/least_squares.py`)**
- **CH1 Problem.** A model-agnostic `CalibrationProblem(quotes, model, params, fixed, scope, space)`: quotes are a
  `vol.surface.QuoteSet` (from `VolSurface.to_quotes()` or `QuoteSet.from_arrays`); `model` implements the `SliceModel`
  protocol (prices per slice, vectorized over K and right, in forward space (F, DF); optional `implied_vols` for models
  with a closed-form IV such as SABR); `params` is a tuple of `ParamSpec(name, lower, upper, scale)` in the model's
  order; `fixed` maps names to values that never move. `model_id` yields the measure `"Q-model:<model_id>"`. Validation
  raises ValueError naming the argument: lower ≥ upper, non-finite bounds or x0, x0 outside the bounds, duplicate or
  unknown names, a fixed name not in `params`, n_quotes < n_free. An optional Tikhonov hook [X] (`Regularization(prior,
  weight)`; residuals √λ·(x − prior)/(upper − lower)) is off by default.
- **CH2 Residual spaces.** `space="iv"` (default): model prices inverted with `implied_vol(..., return_info=True)` in
  forward space (SF3) or the model's `implied_vols`; a non-finite model IV becomes the finite penalty residual
  √w_i·`PENALTY_IV` (`PENALTY_IV = 1.0`, i.e. 100 vol pts), counted per evaluation (`n_penalized_calls`), and a penalty at
  the solution sets status `"penalty_at_solution"` and a warning. `"vega_scaled_price"` [X]: r_i = √w_i (P_i^model −
  P_i^mkt)/vega_i^mkt (no inversion). `"price"`: r_i = √w_i (P_i^model − P_i^mkt), shipped only as the labelled negative
  control of bug #15. Market quotes with a NaN or excluded IV are **dropped before the fit** with counts by reason; they
  are never penalized.
- **CH3 Optimizer.** `scipy.optimize.least_squares` with **every** tuning keyword passed explicitly from
  `OptimizerConfig` (defaults: `method="trf"`, `jac="2-point"`, `diff_step=None`, `x_scale="jac"`, `ftol=xtol=gtol=1e-12`,
  `max_nfev=500`, `loss="linear"`, `f_scale=1.0`; scipy 1.11 and 1.18 differ in the `x_scale` default). Never the `callback`
  argument (absent on scipy 1.11.4). The harness counts model calls itself (`n_model_calls`; `nfev` excludes the FD
  Jacobian calls). Every evaluation runs inside `np.errstate(all="ignore")` with non-finite residuals replaced by the
  penalty, and the optimizer call inside `warnings.catch_warnings(record=True)` with the messages stored in
  `diagnostics["optimizer_warnings"]` (VF4), so `-W error::RuntimeWarning` stays green. A non-finite residual never
  reaches `least_squares` (it raises "Residuals are not finite in the initial point"). Tests never pin `nfev`, `njev` or
  `status`.
- **CH4 Multistart under R3.** Start list, in order: the warm start (CH5), the model's identifiability seed (when the
  adapter provides one and `seed_start=True`), a user `x0`, then `n_starts=5` Latin-hypercube points in the free-parameter
  box. LHS is hand-written on `dlab._util.rng.make_rng(seed)`: u_ij = (π_j(i) + U_ij)/n with π_j an independent permutation
  per dimension, x = lower + u (upper − lower) (`scale="log"` samples ln x uniformly for positive scale parameters;
  default `"linear"`); `scipy.stats.qmc` is not used (`rng=` does not exist on scipy 1.11). Every start is reported
  (source, x0, x, cost, success, status, message, n_model_calls, nfev); the best is the minimum cost (ties: earliest);
  `multistart_dispersion` = the max − min of each parameter over the starts within cost·(1 + 1e-6) of the best.
- **CH5 Warm start and point-in-time.** `warm_start` takes a prior `CalibrationResult` with the same `model_id` and
  parameter names (else ValueError naming `warm_start`); it raises if `prior.asof` > the current quotes' `asof`
  (look-ahead, conventions §7); it becomes start #0; the prior's `asof` and `snapshot_id` are recorded.
- **CH6 Standard errors.** J at the solution (recomputed by central differences on the free parameters, steps
  1e-6·max(|x|, (upper − lower)·1e-3), clipped inside the bounds and divided by the step taken). SVD-based inverse
  (singular values below s_max·1e-12 treated as zero → NaN SEs for the null directions). Report **classical**
  s²(JᵀJ)⁻¹ with s² = SSR/(n − p) and **sandwich** HC0 (JᵀJ)⁻¹ Jᵀ diag(e²) J (JᵀJ)⁻¹ and HC1 = HC0·n/(n − p), all on the
  weighted residuals. `se="auto"` (default) picks **sandwich HC0 for `"vega"` weights** and classical for `"spread"` and
  `"unit"` (valid when the weights are inverse noise variances; ERRATA MS-33). A parameter at an active bound
  (|x − bound| ≤ 1e-10·(upper − lower), or `active_mask ≠ 0`) gets SE NaN and the flag `at_bound`; a zero Jacobian column
  gets SE NaN and the flag `unidentified`; n ≤ p gives NaN SEs with a note; `loss ≠ "linear"` gives NaN SEs with a note
  (no IRLS SEs). SEs are labelled `"Q-model:<id>"`.
- **CH7 Identifiability diagnostics.** cond (raw), cond_n (column-normalized), singular values, the weakest right-singular
  direction (named loadings), the parameter correlation matrix, relative SEs, active bounds, multistart dispersion.
  `identification = "weakly_identified"` (and a `UserWarning`) when any of: cond_n > `COND_N_WARN = 1e2`;
  max off-diagonal |corr| > `CORR_WARN = 0.99`; a free parameter's relative SE > 1; a free parameter at a bound or
  unidentified. Otherwise `"ok"`. Thresholds are module constants, recorded in diagnostics [H].
- **CH8 Scope.** `calibrate(problem)` fits one parameter vector to every quote (`scope="joint"`, or a single slice);
  `calibrate_per_slice(problem)` fits each expiry separately and returns `SliceFits`. Per-model defaults (CH8 resolves the
  plan §7 vs HP §6 A4 conflict; HP-30): **`fit_heston` default `scope="joint"`**; its per-slice mode frees only (ξ, ρ, v0)
  with κ*, θ* fixed (from the caller or `fixed="from_joint"`), and a 5-parameter per-slice fit needs
  `allow_unidentified=True` and always reports `weakly_identified`; **`fit_merton` default `"joint"`** (MASTER §7, time-
  homogeneous parameters); **SABR is per-slice only** (its adapter refuses `"joint"`). The harness itself has no model
  default beyond the problem's `scope` field (default `"per_slice"`, plan §7).
- **CH9 Failure policy.** Non-convergence returns `success=False` with the optimizer message and keeps the best point
  found, with a warning, never silently. If every start fails (non-finite cost or an exception inside the model), the
  result has NaN params, status `"all_starts_failed"`, the exceptions' messages, and no raise. A model adapter that reports
  unconverged quadrature at the solution (Heston `quad_converged=False`) sets status `"quadrature_unconverged"`.
- **CH10 Result.** `CalibrationResult` (frozen, `eq=False`, read-only arrays) with mixed labels (§0.5): params, model IVs
  and SEs `("Q-model:<id>",)`; market IVs and prices `("traded",)`; residuals and RMSEs `("Q-model:<id>", "traded")`.
  `snapshot_id` = the caller's string or a deterministic content hash (`snapshot_hash`: SHA-256 over `asof` (ISO UTC),
  `underlying`, S, and the little-endian float64 bytes of τ, K, bid, ask, r, q plus the ASCII rights; first 16 hex
  digits). `to_record()` returns plain Python types (persistence is the application layer); `from_record` round-trips.
- **CH11 Performance budget.** One residual evaluation of a 5-slice Heston problem costs ≤ n_slices `price_grid` calls
  (calls and puts together) plus one vectorized `implied_vol` call. A 5-slice × 11-strike joint Heston fit from 5 LHS
  starts runs in < 30 s (`slow`); a 55-quote surface build in < 0.5 s.
- **CH12 Synthetic chains** (`calibration/synthetic.py`; plan §3 "later generators live with their modules").
  `model_chain(price_fn, *, S, r, q, taus, strikes, ...)` prices calls and puts with any vectorized pricer callable,
  adds spreads and seeded quote noise like `data.synthetic.bs_chain`, records the seed (R3) and leaves `F` unset so the
  parity fit must recover it. Tests pass oracle pricers, never the code under test, when the chain is a golden.

**HE-rules — Heston (`models/heston.py`, append-only)**
- **HE1 `HestonParams`.** Frozen, hashable value type `(kappa, theta, xi, rho, v0)` (no λ field: λ is never fitted or stored
  as a Q parameter, HP §3.1, §7 C2). Validation: every field finite (NaN refused, D-inf), κ > 0, θ > 0, v0 > 0, ξ ≥ 0,
  −1 < ρ < 1, bools refused; ValueError names the field. Properties `feller_margin = 2κθ − ξ²`, `feller_ok` (the
  existing inclusive rule margin ≥ −1e-12·max(2κθ, ξ²), shared with `heston._feller` and `measures.heston_p_to_q`),
  `kappa_minus_rho_xi`; `as_kwargs()` → `dict(kappa, theta, xi, rho, v0)`; `replace(**kw)`; `to_array()` / `from_array(x)`
  in `PARAM_NAMES`; class constant `MEASURE = "Q-model:heston"`; `to_p(lam)` → `HestonPParams` and
  `HestonParams.from_p(p_params)` delegating to `measures.heston_q_to_p` / `heston_p_to_q` (imported inside the
  method; ξ, ρ, v0 unchanged by Girsanov). `HestonPParams(kappa, theta, xi, rho, v0, lam, provenance)` has measure `"P"`.
- **HE2 Frozen engines.** `heston.price` and `heston.price_mc` are not edited at all: same signature (no new keyword,
  ever — see Revision 1 (a)), same numbers (Phase 4 anchors; `tests/pricing/test_heston_quadrature.py` unchanged,
  including `test_non_scalar_inputs_other_than_strike_raise`). Everything new is a new function in the same module.
- **HE3 `price_grid` (vectorization).** S, K, T, r, q, `right` and an optional `v0` override broadcast together (R1);
  κ, θ, ξ, ρ stay scalar (a `HestonParams`). Evaluation groups cells by unique T. Within a group **one node set satisfies
  every cell**: u_max from the most demanding cell (smallest v0, HP-11 / HP-17), panel width from max|k| over all S, K, r,
  q and max |d log φ/du| over all v0 (DO-01), head depth from HP-18; the convergence check, error estimate, NaN screening
  and the ξ = 0 / T ≤ 1e-12 branches stay per cell, with the existing thresholds. A frozen node set (`HestonNodes`, from
  `select_nodes` or a previous call's `diagnostics["nodes"]`) may be passed for calibration and Greeks (smooth in the
  parameters). Measure `"Q-model:heston"`, `model_id "heston"`, `diagnostics["engine"] = "price_grid"`.
- **HE4 CF caching.** Required within a call: the CF tables C(u), D(u) for both integrands (z = u and z = u − i) per
  (T, κ, θ, ξ, ρ, node set) are computed once and reused across every K, S, r, q, v0 in the group (φ = exp(C + D·v0)) and
  across the Greek bumps that leave them unchanged (S, r, q, v0). Only the T, κ, θ, ξ, ρ bumps recompute tables. A
  cross-call LRU cache is optional, off by default, and a cache hit never changes a bit (§15 Q7).
- **HE5 Four-way vega (HP.C08, HP-28).** `GreekVector.vega` stays dV/d√v0 (`vega_kind "sqrt_v0"`, frozen since P2). The
  spec's four-way vega {∂V/∂v0, ∂V/∂θ*, ∂V/∂ρ, ∂V/∂ξ} plus ∂V/∂κ*, and the derived kinds `d_sqrt_theta = 2√θ ∂V/∂θ`
  (per 1.00 of long-run vol), `parallel_var = ∂V/∂v0 + ∂V/∂θ` (v0 and θ shifted by the same variance; E^Q[∫v] moves by
  exactly Δv·τ), `parallel_vol = 2√v0 ∂V/∂v0 + 2√θ ∂V/∂θ`, plus `epsilon = ∂V/∂q = −τ·S·Δ` and `rho_r = τ(S·Δ − V)`
  (analytic, any right: V depends on S, r, q only through F and DF) and `rho_b = −τV` (GV-02). ∂V/∂v0 and ∂V/∂θ are
  analytic on the node set (d log φ/dv0 = D, d log φ/dθ = C/θ); ∂V/∂κ, ∂V/∂ρ, ∂V/∂ξ and Θ by central bumps on the same
  frozen nodes (relative steps divided by the step taken, `central_bump`). Every value carries its unit text in the result
  (`FourWayVega.units`) and in `diagnostics["sensitivity_units"]`; display scaling only in `dlab.greeks.units` (§15 Q8).
  `include_bs_vega=True` [X] adds `bs_vega_at_model_iv` (BS vega at the Heston-implied vol, `vega_kind "sigma"`, a
  separately labelled extra; it never replaces `vega`). No new `VEGA_KINDS` entry (pinned).
- **HE6 Feller warning.** `class FellerWarning(UserWarning)` in `models/heston.py`. A Feller violation warns and never
  raises or constrains. No warning when a `HestonParams` is constructed (calibration builds thousands); `fit_heston`
  emits exactly one `FellerWarning` per result whose solution violates Feller and records `feller_ok`, `feller_margin`.
  `heston.price` keeps its existing diagnostics flags unchanged (§15 Q9).
- **HE7 Forde-Jacquier.** `large_maturity_atm_vol(params)` = σ_∞ = √(−8 min_{p∈[0,1]} Λ(p)),
  Λ(p) = (κθ/ξ²)(κ − ρξp − √((κ − ρξp)² − ξ²(p² − p))); requires κ − ρξ > 0, else NaN with
  `info["reason"] = "kappa_minus_rho_xi_nonpositive"`; ξ = 0 returns the deterministic limit √θ. It equals √θ only as
  ξ → 0 (ERRATA MS-02). The closed form σ_∞² = 4κθ/(ξ²(1 − ρ²))[√((2κ − ρξ)² + ξ²(1 − ρ²)) − (2κ − ρξ)] is the test oracle.
- **HE8 CIR integrated-variance law (one implementation; consumed by `varswaps.convexity`).**
  L(s) = E[exp(−s∫₀ᵀ v dt)] = exp(ln A − B v0) in the cancellation-free form: γ = √(κ² + 2ξ²s), e = e^{−γT},
  g = 2ξ²s/(γ + κ)² (= (γ − κ)/(γ + κ)), B = 2s(1 − e)/((γ + κ)(1 + g e)), ln A = (2κθ/ξ²)[ln(1 + g) − ln(1 + g e)] −
  2κθ s T/(γ + κ), with ln(1 + g)/ξ² evaluated as (log1p(g)/g)·2s/(γ + κ)² (no e^{+γT}, no division of O(ξ²) by ξ²);
  closed-form moments of ∫v for any v0 (the ERRATA HP-03 formula generalized, §0.4 clarification); and
  E[√X], X = (1/T)∫v, by E√X = (1/√π)∫₀^∞ −expm1(ln L(u²/T))/u² du (the substitution s = u² removes the endpoint
  singularity). ξ = 0 is the deterministic branch. Kernels are R1 and carry no measure (they are law math; consumers
  label).
- **HE9 Heston paths with ∫v.** `simulate_paths(...)` full-truncation Euler as `price_mc` (asset leg on v⁺; bugs #9/#10)
  returning S and v on the grid (or terminal only), ∫v dt (trapezoid on v⁺) and ∫√v⁺ dW_v. V2: `mu` is required;
  `measure` defaults to `"P"`; a `"Q-model:heston"` label requires `r`, `q` and |μ − (r − q)| ≤ 1e-15·max(1, |r − q|).
  A Q-starred `HestonParams` under a P label requires an explicit `lam` (0 allowed but explicit; P dynamics via
  `measures.heston_q_to_p`), or a `HestonPParams`. V3 stream layout: `make_rng(seed)` → `spawn(2)` = (variance shocks,
  orthogonal asset shocks), each drawn as (n_steps, n_paths) blocks; documented and replay-tested. Feller violation
  keeps the existing "biased" warning text. QE stays deferred.
- **HE10 Heston MC estimators [X].** `price_mc_cv(...)` on `simulate_paths` with `estimator ∈ ("plain", "cv_terminal",
  "conditional", "conditional_cv")` (default `"conditional_cv"`): `cv_terminal` = CV on disc·S_T (mean S e^{−qT}, β = 1);
  `conditional` = Willard / Romano-Touzi mixing E[payoff | v-path] = BS(S_eff, σ_eff) with
  S_eff = S exp(ρ ∫√v⁺ dW_v − ρ²/2 ∫v), σ_eff²T = (1 − ρ²)∫v; `conditional_cv` = conditional plus a CV on S_eff (an
  exact discrete martingale with mean S). `model_id "heston_mc:<estimator>"`; `step_bias=True` reruns at 2·n_steps and
  reports the difference. `heston.price_mc` is unchanged (HE2); the legacy CF–MC test
  (`tests/test_models_and_statarb.py::test_heston_cf_vs_full_truncation_mc`) is kept as is.

**CF-rules — model fits (`calibration/heston.py`, `calibration/merton.py`)**
- **CF1 Forward-space pricing.** Every slice is priced at S′ = F·DF, r′ = −ln(DF)/τ, q′ = 0 (exact for Heston and Merton,
  whose prices depend on S, r, q only through F and DF), so model and quotes share the slice forward (VS-23, ME-15) and
  no per-slice q_T is needed.
- **CF2 Heston bounds.** Preset `"hp_a4"` (default; HP §6 A4): κ* [0.01, 20], θ* [1e-4, 1], ξ [0.01, 3], ρ [−0.999, 0.999],
  v0 [1e-4, 1]; preset `"equity_ms37"` (MASTER §3.7): κ [0.1, 15], θ [1e-4, 1], ξ [0.01, 3], ρ [−0.999, 0.5], v0 [1e-4, 1];
  or an explicit mapping. Cross-spec conflict recorded in plan §1.5 at close-out (§12).
- **CF3 Heston identifiability seed.** From the surface: v0₀ = σ_ATM(τ_min)², θ₀ = σ_ATM(τ_max)² (biased low by the
  Forde-Jacquier effect: a seed only, §0.4 MS-02 clarification), ρ₀ = −0.5·sign(skew(τ_min)) (0 when |skew| < 1e-6),
  ξ₀ = clip(4√v0₀·|skew(τ_min)|/0.5, 0.1, 2.0) (HP-04: dIV/dk → ρξ/(4√v0)), κ₀ = 2.0; clipped into the bounds.
  σ_ATM and the skew come from the surface interpolant at k = 0.
- **CF4 Frozen nodes.** Within a local fit each slice prices on a node set selected at that start's x0
  (`heston.select_nodes`, margin factor 1.5 on u_max and width); at the solution the fit re-prices adaptively
  (`nodes=None`); if max |frozen − adaptive| > 10·quad_tol·scale or `quad_converged` is False, nodes are re-selected at the
  solution and the local fit reruns once (recorded `diagnostics["node_cycles"]`); a second failure sets status
  `"quadrature_unconverged"`.
- **CF5 Merton.** Parameters (σ, λ, μ_J, δ) with the dual parameterization echoed (m = exp(μ_J + δ²/2)); bounds σ [0.01, 2],
  λ [0, 5], μ_J [−1, 1], δ [0.01, 1] (MASTER §3.7); λ at its lower bound makes μ_J and δ unidentified (zero Jacobian
  columns → SE NaN + flags, never a silent number). Default start: (λ₀, μ₀, δ₀) = (0.5, −0.05, 0.15) with the
  variance-matched σ₀ = √(σ_ATM² − λ₀(μ₀² + δ₀²)) through `structures.pricing.variance_matched_sigma` (imported inside the
  function), σ_ATM = rms of the per-slice ATM IVs at k = 0; when the floor binds, σ₀ = max(0.5·σ_ATM, lower bound),
  recorded. Always pass λ, μ_J, δ explicitly to `merton.price` (positional defaults exist).
- **CF6 Quote hygiene.** Quotes outside the MS-12 bounds (IV undefined) are dropped and counted before the fit; fewer
  valid quotes than free parameters raises ValueError naming `surface`.
- **CF7 Bug #15.** Demonstrated through the **quote design** (ERRATA MS-34): a single-expiry, ITM-heavy, price-space,
  equal-weight fit identifies σ worse than a multi-expiry, OTM, IV-space, vega-weighted fit, while IV space on the same
  single-expiry ITM data does not fix it. Non-slow: deterministic sandwich-SE ordering at the truth (Jacobians under
  declared noise models). Slow: the seeded rms ratio.

**SA-rules — SABR (`vol/sabr.py`; fitter in `calibration/sabr.py`)**
- **SA1 Formula.** Hagan (2002) lognormal σ_B exactly as MASTER §3.9 / Hagan eq. (2.17a) (verified by MS-09), R1 over
  (F, K, T, α, β, ρ, ν). Input policy: F > 0, K > 0 (ValueError; the message says shifted SABR is deferred), T ≥ 0, α > 0,
  0 ≤ β ≤ 1, −1 < ρ < 1, ν ≥ 0; ±inf raises; NaN → NaN. ν = 0 is exact (z = 0 → z/x = 1).
- **SA2 z/x(z) evaluation.** x(z) = log1p([(z² − 2ρz)/(s + 1) + z]/(1 − ρ)), s = √(1 − 2ρz + z²); for z < −1 use
  s + z − ρ = (1 − ρ²)/(s − z + ρ); the series 1 − ρz/2 + (2 − 3ρ²)z²/12 for |z| < 1e-6; K = F exact; both `np.where`
  branches inside `np.errstate`. The direct spec form is not acceptable just above the cutoff (§0.4 MS-09 clarification).
- **SA3 Breakdown guard.** A Hagan correction factor 1 + […]T ≤ 0, or σ_B ≤ 0 / non-finite, gives NaN for that cell with
  reason `"hagan_expansion_breakdown"` (counts and cells in diagnostics); never raise mid-vector; never pass a
  non-positive vol to Black-76.
- **SA4 α from σ_ATM.** Solve c3α³ + c2α² + c1α − σ_ATM F^{1−β} = 0 (degree drop at β = 1; linear when also ρν = 0). Root
  rule (ERRATA MS-35): the smallest positive real root **on the first increasing branch** (below the first positive
  stationary point of the cubic); none → NaN with reason `"no_positive_root"` or `"sigma_atm_above_branch_max"` and
  `info["max_reachable_sigma_atm"]`.
- **SA5 Pricing.** Black-76 at σ_B through `dlab.models.black_scholes.black76_price`; forward-based signature (departure
  table below); `SABRParams(alpha, beta, rho, nu)` value type with `as_kwargs()`. Measure `"Q-model:sabr"`, `model_id
  "sabr"`, `diagnostics["formula"] = "hagan2002_lognormal"`, `diagnostics["vol_basis"] = "model:sabr:sigma_atm"`.
- **SA6 Delta conventions.** `DELTA_CONVENTIONS = ("alpha_fixed", "atm_fixed", "sticky_strike", "bartlett")`, default
  `"alpha_fixed"` (plan §4 P7; Hagan S6). `"bartlett"` is a tagged project extension [X] (Bartlett 2006 was not reviewed).
  Deltas are w.r.t. F (as `black76_price`); spot delta = e^{(r−q)T}·Δ_F is documented. `GreekVector.delta` = the selected
  convention; `extras["delta_<convention>"]` holds all four; gamma = d(delta)/dF along the selected convention; theta =
  ∂V/∂t at fixed F and parameters (includes σ_B's T-dependence), per year; rho at fixed F = −T·V. σ_B derivatives by
  complex step (σ_B is analytic in each argument; numpy complex log1p / sqrt) or central bumps (h_F = 1e-4·F,
  h_ρ = h_ν = 1e-4, h_α = 1e-4·α, divided by the step taken).
- **SA7 Vega family.** `GreekVector.vega` = Hagan vega (∂V/∂α)/(∂σ_ATM/∂α), price per 1.00 of σ_ATM, `vega_kind "sigma"`
  with `vol_basis "model:sabr:sigma_atm"` (so exposure never sums it with `bs_iv` rows, L11; no new `VEGA_KINDS` entry);
  extras `vega_black` (∂V/∂σ_B, per-strike sticky-strike), `dV_dalpha` (units F^{1−β}-dependent), `vega_proportional_approx`
  (∂V/∂σ_B·σ_B/σ_ATM, the paper's approximation, never called "vega"; ERRATA MS-36). Owner alternative: Black vega in
  `vega` (§15 Q13).
- **SA8 rho_risk / nu_risk.** ∂V/∂ρ and ∂V/∂ν in `extras["rho_risk"]`, `extras["nu_risk"]` (MS-09: never named
  vanna / volga; `GreekVector.vanna/volga` keep the BS meanings and stay None). `risk_hold="alpha"` (default; literal
  partials of S2) or `"atm"` (σ_ATM held, α re-solved). Units: "price per 1.00 of rho", "price per 1.00 of nu".
- **SA9 Fit.** Per expiry, IV space, `beta` a **required** keyword (never co-fitted with ρ: a free β raises);
  `mode="atm"` (default; fit (ρ, ν), α from σ_ATM inside the residual; σ_ATM given or interpolated at K = F) or
  `"free"` (α, ρ, ν). Bounds ρ [−0.999, 0.999], ν [0, `NU_MAX = 5`], α (free mode) [1e-4, 5]·σ_ATM F^{1−β}. NaN α or σ_B
  during the search → penalty and counter (CH2). `density_check` runs after every fit (SA10) and its result is stored.
  `vol.sabr.fit_smile` is a lazy wrapper (imports `calibration.sabr` inside the function; vol must not import calibration
  at module level).
- **SA10 Density check.** q(K) = e^{rT} ∂²C/∂K² of Black-76 prices on K = F exp(linspace(−span·s, span·s, n)),
  s = σ_ATM√T (defaults span 6, n 401) plus the quote strikes, through `measures.q_density_from_calls` (non-uniform
  3-point weights), relabelled `"Q-model:sabr"`. Reports min density and its strike, negative intervals, mass;
  `warnings.warn` plus a diagnostic on any negative value.
- **SA11 Shifted SABR deferred** (catalog MS.C27; added to the plan's Deferred list at close-out).

**RC-rules — recalibration (`attribution/recalibration.py`)**
- **RC1 Buckets.** "market" = (S, r, q, t) from the two snapshots; "calibration" = the `HestonParams` change. Default
  market-first: ΔG = [G(m1, p0) − G(m0, p0)] + [G(m1, p1) − G(m1, p0)]; the calibration-first order, the order gap
  (market_first.market − calibration_first.market), the two-player Shapley split (the average of the two orders) and the
  four corner values are **always** reported. A genuine implied-vol move reaches G only through recalibrated parameters
  and is therefore labelled "calibration" (HP-14; documented).
- **RC2 Engine reuse.** G(m, p) = `exposure.pricing.price_positions(book, **states(m), policy=PricingPolicy(european=
  PricerSpec("heston", params=p.as_kwargs())), greeks=...)` with states from `exposure.pricing.snapshot_states(...,
  allow_stale_tau=False)` (L7); the Shapley split reuses `attribution.revaluation.shapley_core` over two factors. No second
  revaluation engine. Option rows must route to Heston (a non-European or non-Heston option row raises naming the row);
  equity rows have a zero calibration component.
- **RC3 Taylor explanation.** For `"value"` only: Σ_p ∂V/∂p·Δp at (m1, p0) from `heston.four_way_vega` per position (scaled
  by the row's signed units), with the residual (second order). Other fields report `None` with a note.
- **RC4 Point-in-time and labels.** Params given as a `CalibrationResult` (duck-typed: `model_id == "heston"`,
  `.model_params`, `.asof`) must have `asof` equal to its snapshot's `as_of` (ValueError naming `params0` / `params1`);
  a bare `HestonParams` is recorded `params_asof_checked=False`. A `HestonPParams` (P) is refused. Every component is
  labelled `"Q-model:heston"`; `vega_kind "sqrt_v0"` throughout (mixed kinds refused).
- **RC5 Three-bucket mode [X]** (spec §2.3: A6 "requires validation"): with `params_surface_sticky` (a `HestonParams`
  computed by the caller, e.g. a regularized refit of day-1 quotes from p0), surface_moved = G(m1, p̃1) − G(m1, p0) and
  calibration_noise = G(m1, p1) − G(m1, p̃1). Off by default.

**BX-rules — box spreads (`rates/box_spreads.py`)**
- **BX1 Package.** A European box = +C(K1) − C(K2) − P(K1) + P(K2), K1 < K2 strictly, same underlying / expiry / style;
  payoff D = K2 − K1 per share in every state (measure-irrelevant). Violations raise ValueError naming the argument.
- **BX2 Rate and day count.** r_box = −ln(B/D)/τ, continuous ACT/365F; τ = `year_fraction(start_at, expiry_at)` from the
  cash-settlement instant (default `asof`) to the expiry's settlement instant (SPX AM 09:30 ET vs PM 16:00 ET is the
  caller's instant; a one-day error on a 30-day box moves the rate by +17.24 bp, AM vs PM by −4.51 bp). The τ source is
  recorded on every point (`"instants"` for `BoxQuote`s, `"snapshot"` when the snapshot's τ is used). Display
  conventions only through `core.curves.convert_rate` / `df_to_rate` (never a second formula). Limitation: the T-bill
  money-market BEY (< 6 months) is not in `core.curves` (`"bey"` is semiannual).
- **BX3 Two-sided rates.** lend = −ln(B_ask/D)/τ, borrow = −ln(B_bid/D)/τ, mid from the package mid. Leg-combined
  executable package: ask = C1ₐ − C2_b − P1_b + P2ₐ; bid = C1_b − C2ₐ − P1ₐ + P2_b; mid = combination of leg mids. Native
  package quotes (`source="complex_order_book"`) are preferred when present. Every point carries `assembly ∈
  ("native_package", "leg_combined")`; borrow ≥ lend whenever bid ≤ ask.
- **BX4 QC flags (flag, not reject, B ≥ D).** Per point `qc_flags ⊆ QC_FLAGS`: `invalid_price` (B ≤ 0 or non-finite → NaN
  rate; never log of ≤ 0), `crossed` (bid > ask; excluded from blending), `nonpositive_rate` (B ≥ D: **flagged, finite,
  kept**, HP-29; excluded only when `BoxQC.positive_rate_regime=True`), `below_r_min` (r_box < `r_min`), `wide`
  (borrow − lend > `wide_rate`), `stale` (age > `stale_after_s` at asof), `missing_leg` (NaN plus flag),
  `american_early_exercise` (BX5). Counts per flag are reported; nothing is dropped silently.
- **BX5 Style guard.** European only by default: an American snapshot or quote raises ValueError naming `style` unless
  `allow_american=True`, which flags every point `american_early_exercise` and the docstring says the number is not a
  discount rate (American legs bias the rate by −362 to −849 bp at r 5% and can price a box above D at a positive rate,
  so the HP-29 flag is then a style artifact; §0.4 HP-29 clarification).
- **BX6 Waterfall and point-in-time.** Tiers in order `BOX_TIERS = ("firm", "last_sale", "box_index", "dealer_run")`
  (firmness `firm` from `quoted_spread_book` / `complex_order_book`; `last_sale`; `source="box_index"`;
  `source="dealer_run"`): per tenor the first tier with ≥ 1 valid quote is used, blending only within it (last sales
  weighted w = 2^{−Δt/h}, h = `half_life_s` default 1800 s; firm quotes weight 1), never mixing tiers;
  `sources_used` names exactly one tier. Several strike pairs at one tenor are aggregated by `aggregate="median"`
  (default) of the per-pair rates per side, or `"inverse_width"`. Only quotes with timestamp ≤ asof enter (later ones are
  counted `n_future_ignored`, never flagged on a point).
- **BX7 Curves.** Bid / mid / ask curves = `core.curves.DiscountCurve.from_discount_factors(τ_i, B_i/D_i)` on strictly
  increasing unique tenors (log-linear DF, `flat_forward` extrapolation); a DF ≥ 1 pillar is accepted with
  `NegativeForwardWarning` (existing core behaviour); no new interpolation code (plan §1.5).
- **BX8 Theo deviation.** Δ(τ) = r_box(τ) − curve.zero(τ) per supplied `DiscountCurve` (both continuous ACT/365F; a curve
  quoted otherwise is built with `DiscountCurve.from_zero_rates(..., convention=...)` first), by tenor and side. The
  narrative categories (convenience yield, term premium, balance sheet, segmentation, plumbing) are labels only; HP-15
  magnitudes and the sign vs OIS / SOFR are never test targets.
- **BX9 Labels.** Box rates, points, curves and deviations are `"traded"` (a deterministic transform of observed package
  prices; an implied quantity inherits its price's label, conventions §4); a deviation against a model curve carries
  `measures = {"deviation": ("traded", curve_measure)}` with `curve_measure` the caller's label (default `"traded"`).

**VC-rules — vol-swap convexity (`varswaps/convexity.py`)**
- **VC1 Exact strike.** K_vol = E^Q[√X], X = (1/T)∫₀ᵀ v dt (continuous calendar QV per ACT/365F year), from HE8; K_var =
  √E[X]; adjustment = K_var − K_vol; output in vol pts through `varswaps.conventions` only (hygiene). Label
  `"Q-model:heston"`, `model_dependent=True`, tag [M]; valid with Feller violated; ρ accepted and ignored (the law of ∫v
  does not involve ρ; documented); ξ = 0 returns K_vol = K_var exactly (no quadrature).
- **VC2 Numerics.** The cancellation-free transform (HE8) only; the naive form raises quad round-off warnings and loses
  up to 5e-10 vol pts at ξ 0.05 (reproduced by the architect). Two quadrature splittings agree to ≤ 3e-12.
- **VC3 Brockhaus-Long [H].** A separate function K_vol ≈ K_var − Var(σ²_R)/(8K_var³) taking a user Var or the Heston
  closed form, with `sd_over_mean` and the flag `taylor_unreliable` when sd(X)/E(X) ≥ 0.5 (VS-08). Never the default.
  Labels follow the inputs (a strip K_var with a model Var → per-field `measures`, the P4/P5 pattern).
- **VC4 Jensen.** The invariant is E^Q[√σ²_R] ≤ √E^Q[σ²_R] for one realized-variance definition; no test compares
  against a model-free strip (VS-19, VS-09/VS-11 jumps).
- **VC5 Monitoring basis.** Default continuous monitoring with the basis stated; the discrete-monitoring χ floor
  E√(Σr²/T)/σ = √(2/N)Γ((N+1)/2)/Γ(N/2) is a separate closed form, and the BL variance with the discrete term 2X²/N is
  labelled approximate (ERRATA VS-24).
- **VC6 Capped variance swap value [X].** `capped_variance_value` prices E[min(X, c)] (c = (cap_multiple·K_var)², decimal)
  by Bromwich inversion of the same transform (contour-independent). `varswaps.mtm.mark_variance_swap` is **not**
  changed (its NaN reason `"cap_requires_vol_of_vol_model (P7)"` stays pinned); wiring the value into the mark is an
  owner question (§15 Q18).

**CV-rules — Monte Carlo delta + gamma control variates (`models/monte_carlo.py`, appended functions)**
- **CV1 Delta CV (Clewlow-Strickland).** N equal rebalancing dates, exact GBM log steps, b = r − q; per path in time-0
  dollars e^{−rT}(payoff − β1·cv1), cv1 = Σᵢ Δ_BS(tᵢ, Sᵢ)[S_{i+1} − Sᵢe^{b dt}]e^{r(T − t_{i+1})} (E[cv1] = 0 for any
  adapted Δ, also with a hedge vol σ_h ≠ σ). β1 = 1 by default (unbiased); `beta="regression"` is the in-sample OLS β,
  flagged O(1/M)-biased (`cv_beta_source`). The spec-literal e^{−rT}payoff − cv (effective β = e^{rT}) is a negative
  control in tests only (MS-05).
- **CV2 Gamma CV.** cv2 = Σᵢ Γ_BS(tᵢ, Sᵢ)[(S_{i+1} − Sᵢ)² − Sᵢ²(e^{(2b+σ²)dt} − 2e^{b dt} + 1)]e^{r(T − t_{i+1})} (exact
  conditional second moment, so E[cv2] = 0 for any adapted Γ); estimator e^{−rT}(payoff − β1 cv1 − β2 cv2), default
  (β1, β2) = (1, ½) (§0.4 MS-05 clarification). Δ_BS and Γ_BS are private closed forms in `monte_carlo.py` (no
  `dlab.greeks` import: avoids a models ↔ greeks import cycle).
- **CV3 Both rights** through every branch (bug #4); Δ_put = e^{−qτ}(N(d1) − 1).
- **CV4 SE ladder.** At a fixed M: price, SE and VRF = (SE_plain/SE_x)² for `"plain"`, `"antithetic"` (SE on pair averages,
  M/2 pairs), `"delta"`, `"delta_gamma"`, `"combined"` (antithetic + Δ + Γ), each rung on its own spawned stream; tests
  assert only the robust ordering with margins (ERRATA MS-38). Antithetic is never paired with Δ alone by default.
- **CV5 Policy.** `monte_carlo.price`, `asian_price`, `gbm_paths` and their streams are untouched (P5 deviation 1). The new
  functions follow the AGENTS head; measure `"Q"`, `model_id "monte_carlo:hedge_cv"`; R1 over K (paths shared across
  strikes; memory (M, n_K) per step, batched); R3; D-inf; deterministic cells (σ = 0, T = 0, S = 0) return the closed-form
  limits with SE 0; a degeneracy guard (MS-31 spirit) returns NaN plus `diagnostics["degenerate_sample"]` when σ√T >
  `SIGMA_SQRT_T_MAX = 6.0` or the sample mean of disc·S_T misses S e^{−qT} by more than 8 SE. The MS-31 defect of
  `monte_carlo.price` itself stays pinned (owner question §15 Q20).

**Signature departures from the AGENTS functional head** `(S, K, T, r, sigma, q=0.0, right="call", [style], <kwargs>,
greeks=False)`. Recorded in conventions §12 at G10; nothing existing is reordered:

| function | departure | reason |
|---|---|---|
| `heston.price_grid`, `heston.four_way_vega`, `heston.price_mc_cv` | no `sigma`; model parameters as keyword-only `params: HestonParams` | Heston has no σ (conventions §5); a params object instead of five scalars (silent-default problem, HP.C04) |
| `vol.sabr.price` | forward-based `(F, K, T, r, alpha, beta, rho, nu, right, greeks, *, ...)` | mirrors `black76_price`; σ replaced by the four SABR parameters |
| `vol.sabr.hagan_vol`, `hagan_atm_vol`, `alpha_from_atm` | vol kernels, no `r` / `right` / `greeks` | formula kernels (R1), not pricers |
| `heston.simulate_paths` | `(S0, T, n_steps, n_paths, *, params, mu, ...)` | mirrors `models.paths.simulate_paths` (V2) |
| `varswaps.convexity.*`, `heston.integrated_variance_*` | `(T, *, kappa, theta, xi, v0)` | law of ∫v; no S, K, r, q |
| `monte_carlo.hedge_cv_price`, `se_ladder` | none (follow the head; new arguments keyword-only) | — |

### 0.4 ERRATA entries the lead adds at kickoff (wave 0; trace_check validates ids)
Append to specs/ERRATA.md as `## Phase 7 additions (<kickoff date>)`, in the Phase 5/6 format (preamble naming the oracle
package `src/dlab/tests/_p7_oracle/` and stating that every number was re-measured with it; "### New entries";
"### Clarifications to existing entries (no new id)"). Ids are **drafted** (header note: final ids from the G0 map).

**HP-30** · ADDITIONAL (M) · HP §6 A4 ("per-expiry fits and joint-surface fit both supported … default joint") and §8
Phase 2 acceptance ("ρ ± 0.05, v0 / θ* ± 10%"); IMPLEMENTATION_PLAN §7 ("per-slice default")
- *Issue:* A 5-parameter Heston fit to a single expiry is not identified; the §8 recovery tolerance holds only for joint
  multi-expiry fits.
- *Evidence:* κ 1.5, θ .04, ξ .6, ρ −.7, v0 .03; S 100, r 3%, q 1%; 11 strikes over k ∈ sd·[−2.5, 1.5], sd = 0.2√τ; IV
  noise 0.002: per-slice cond_n 1.98e3 (τ .1), 4.64e2 (.5), 1.36e3 (2.0), corr(θ*, v0) = −1.000 at every τ; relative SE at
  τ .5 with 5 free: κ 257%, θ 441%, v0 219%; with (κ, θ) fixed: ξ 2.2%, ρ 1.3%, v0 1.3% (cond_n 1.86). Joint 5 slices: cond_n
  4.51, relative SE κ 4.3%, θ 1.1%, ξ 1.7%, ρ 0.6%, v0 0.7%; noisy joint recovery (12 seeds) max |Δρ| .007 / v0 1.0% / θ
  1.7% at noise .002 and .018 / 2.6% / 4.2% at .005. A second design (8 strikes, 0.25 vol-pt noise) gives single-slice
  SEs κ 491%, θ 904%, v0 633% (corr(θ, v0) −0.9998) and joint SEs ≤ 6.8%.
- *Correction:* Assert the §8 tolerance on joint fits (≥ 2 expiries) only; a per-slice fit frees (ξ, ρ, v0) with κ*, θ*
  fixed, or reports `weakly_identified`.

**HP-31** · ADDITIONAL (M) · HP §9 Group 2 and MASTER §6.7, §9 ("Heston CF = full-truncation MC within 3 SE")
- *Issue:* Under a Feller violation the full-truncation Euler bias is many SEs of an efficient estimator; a 3-SE test
  passes only by being noisy.
- *Evidence:* ATM call S = K = 100, T 1, r 3%, κ 1, θ = v0 .04, ξ .8, ρ −.7 (CF 7.8476025805): bias +0.0823 at 64 steps and
  +0.0331 at 128 (20.9 and 8.5 SE of the conditional+CV estimator at 100k paths; about 2 SE of a plain 50k estimator);
  bias ratio per step doubling 1.78 / 2.15 / 2.37 / 2.32 / 2.49 from 4 to 128 steps. Feller-boundary set (κ 2, ξ .4):
  bias −0.0010 at 32 steps, inside the SE 0.0072.
- *Correction:* Test CF–MC agreement only where the bias is far below the SE (Feller satisfied, ≥ 32 steps, 4 SE); elsewhere
  test the bias trend (weak order ≈ 1). QE stays deferred.

**HP-32** · ADDITIONAL (L) · HP §6 A3 ("infer forward per expiry (put-call parity regression at ATM strikes)")
- *Issue:* Restricting the parity regression to ATM strikes barely improves F and degrades the DF.
- *Evidence:* S 100, r 4%, q 1.5%, T .5, strikes 60..140 step 2.5, smile σ = 0.2 − 0.25 ln(K/F) + 0.4 ln(K/F)², spread
  max(0.05, 4% of price), uniform quote noise within the half spread, 400 seeds: F rmse OLS (all pairs) 0.0524, ATM ±10%
  0.0416, inverse-spread WLS (all pairs) 0.0330, known-DF WLS 0.0331; DF rmse 2.67e-3 / 7.46e-3 / 2.20e-3.
- *Correction:* Regress on all matched pairs (OLS, or inverse-spread WLS) and take DF from the curve; an ATM window is a
  non-default option.

**MS-33** · ADDITIONAL (M) · MASTER §3.7 ("w_i = market vega") with HP §6 A4 ("parameter standard errors")
- *Issue:* The classical s²(JᵀJ)⁻¹ misstates the SEs of a vega-weighted IV fit; it is valid only when the weights are
  inverse noise variances.
- *Evidence:* Merton σ .15, λ .6, μ_J −.12, δ .10; S 100, r 3%, q 1%; τ .25/.5/1 × 13 k ∈ [−.3, .2], OTM; iid IV noise .002;
  40 seeds: vega weights classical / MC sd 1.52–1.96, sandwich / MC 0.99–1.16; unit weights classical / MC .92 / .86 / .71 /
  .64.
- *Correction:* Sandwich SEs by default under vega weights; classical SEs only with inverse-variance weights.

**MS-34** · ADDITIONAL (L) · MASTER §2.4 bug #15, §3.7 ("IV-space … vega-weighted … fixes bug #15's pathology"), §6.9
- *Issue:* The residual space is not what fixes bug #15; the quote design (multi-expiry, OTM) is. "Implausible σ*" was not
  reproduced.
- *Evidence:* Merton truth as MS-33; quote noise U(−1, 1)·0.5·max(.05, .02P); 25 seeds: rms error [σ, λ, μ_J, δ] price
  space, one expiry (.25), calls K 50..105 = .0162 / .759 / .223 / .118 (max |Δσ| .049); IV space, vega weights, 3 expiries
  OTM = .0056 / .294 / .056 / .036; IV space on the same single-expiry ITM data = .0154 / .546 / .801 / .761. Deterministic
  sandwich SEs (σ .15, λ .5, μ_J −.1, δ .15; single expiry T .25 calls K 60..105 vs 27 multi-expiry OTM quotes): iid tick
  noise SE(σ̂) price-unweighted .0062, IV-vega .0085 (single) vs IV-vega .0028 (multi); iid 1-vol-pt IV noise .0637 / .0520
  vs .0180.
- *Correction:* Describe weighting as a noise-model choice (vega-weighted IV LS ≈ price LS weighted by 1/vega); test bug
  #15 through the design (SE ordering, seeded rms ratio), not through "implausible σ*".

**MS-35** · ADDITIONAL (M) · MASTER §3.9 / §6.8 ("α = the smallest positive real root") — extends MS-09
- *Issue:* The smallest positive root can lie past the first local maximum of the Hagan ATM map, where the expansion is
  meaningless; the correction factor can also turn negative.
- *Evidence:* f .05, T 10, β .5, ρ −.9, ν 1: the ATM map peaks at σ_ATM 0.15521235163846303 (α 0.08618918); σ_ATM .16 has
  the single real root α = 2.24269 and gives σ_B(0.5f) = 27.05; σ_ATM .10 → 0.03438521 (roots .0344 / .1393 / 2.2413).
  β = 1, ρ −.9, ν 1.5, T 10: max reachable σ_ATM = c1²/(−4c2) = 0.026389612268518502; σ_ATM .2 has no real root. F = K = 100,
  T 10, α .2, β 1, ρ −.9, ν 1.5: correction factor 1 + […]T = −0.078125, σ_ATM = −0.015625.
- *Correction:* Take the smallest positive root on the first increasing branch; otherwise NaN with the maximum reachable
  σ_ATM; a non-positive correction factor gives NaN plus a diagnostic.

**MS-36** · ADDITIONAL (L) · MASTER §3.9 ("vega = bump α, equivalent to proportional shifts, rescaled by σ_B/σ_ATM")
- *Issue:* The α-bump is equivalent to a proportional vol shift only at K = F (or when σ_B ∝ α: β = 1, ν = 0).
- *Evidence:* F 100, T 1, α .2, β 1, ρ −.5, ν .5: (∂V/∂α)/(∂σ_ATM/∂α) 21.3498 vs proportional 25.1900 (+18.0%) at K 80,
  24.8303 vs 23.5234 (−5.3%) at K 120; MS-09 parameters at K .04: +17.2%.
- *Correction:* Define the Hagan vega as the α-bump rescaled by ∂σ_ATM/∂α; keep the proportional-shift vega as a labelled
  approximation.

**MS-37** · ADDITIONAL (M) · MASTER §6.6 ("smile generation produces a convex IV smile for OTM wings")
- *Issue:* Merton IVs are convex near the money but concave in the wings (all exponential moments are finite, so implied
  variance grows sublinearly in |x|).
- *Evidence:* S 100, r .03, q .01, σ .2, λ 1, μ_J 0, δ .3, T .1 (F 100.2002): IV at x = ln(K/F) = .20 / .25 / .30 =
  0.4673020451 / 0.5210145420 / 0.5682266667 (second difference −6.50e-3); x = −.30 / −.25 / −.20: 0.5156696176 /
  0.4704398081 / 0.4193304572 (−5.88e-3); at the money +2.55e-2. On x ∈ [−.4, .4] step .01: 48 of 79 interior points
  concave at T .1, 35 at .25, 5 at 1, 0 at 3.
- *Correction:* Test price convexity in K (no-arbitrage), IV convexity only near the money (|x| ≲ σ√T), and the skew
  sign = sign(μ_J).

**MS-38** · ADDITIONAL (L) · MASTER §4 item 7 ("SE across estimators … assert SE ordering in tests") — extends MS-05
- *Issue:* The five-step ordering plain > antithetic > Δ-CV > Δ+Γ-CV > combined is not robust at its last step, and
  antithetic pairing on top of a Δ-CV alone is worse at fixed M.
- *Evidence:* N 52 rebalances, M 100k, S 100, T 1, r .08, q .03, σ .25: VRF(combined)/VRF(Δ+Γ) = 0.98–1.14 over five
  strike / right cells (K 100 call 5666 vs 5762); ATM SE antithetic + Δ-CV 0.00482 vs Δ-CV 0.00347 (ratio 1.39 ≈ √2: the
  Δ-hedge residual ½ΣΓS²σ²(Z² − 1)dt is even in Z).
- *Correction:* Assert plain > antithetic (ATM / ITM) > Δ-CV > Δ+Γ-CV with margins; assert combined only within a band of
  Δ+Γ; never default to antithetic + Δ-CV.

**VS-24** · ADDITIONAL (L) · VS §6.6 validation ("adjustment → 0 as vol-of-vol → 0"); catalog VS.C11 acceptance
- *Issue:* True only for continuous QV; for a discretely monitored σ²_R with N observations the gap at ξ = 0 is a χ floor.
- *Evidence:* σ 20%, zero drift, exact χ: E√(Σr²/T)/σ = 0.9881702533 (N 21, gap 0.236595 vol pts), 0.9960397751 (N 63,
  0.079204), 0.9990084310 (N 252, 0.019831), comparable to the continuous Heston gap at ξ 0.2 (0.2306); BL with Var = 2σ⁴/N
  gives 19.980159 vs exact 19.980169 at N 252. Continuous: gap/ξ² → 5.9493 (5.94647 at ξ .025).
- *Correction:* State the ξ → 0 limit for continuous QV; for discrete σ²_R test against the χ floor and include the
  discrete-sampling variance (VS-08) or label the output continuous-monitoring.

**Clarifications to existing entries (no new id; each with its evidence line):**
- **MS-02:** further goldens (κ 2, θ = v0 .04, ξ .4, ρ −.7, S = K = 100, r = q = 0, forward-ATM IV): T 120 0.1929899720, T 240
  0.1931140635; σ_∞ = 0.1932398480 at p* = 0.4836629655; |IV − σ_∞| decays with log-log slope −0.971 over T 30..120.
  Feller-violating set κ 1.5, θ .06, ξ .8, ρ −.5, v0 .03: σ_∞ 0.2289164388 (√θ 0.2449490). Seeding θ* from long-dated
  ATM IV² is biased low: σ_∞² 0.03734 vs θ* 0.04 (−6.6%), T 1 ATM IV² 0.03465 (−13%).
- **MS-05:** the gamma CV is cv2 = Σ Γ_BS[(ΔS)² − S²(e^{(2b+σ²)dt} − 2e^{b dt} + 1)]e^{r(T−t_{i+1})} with β2 = ½; per-path sd at
  N 52 (S = K = 100, T 1, r .08, q .03, σ .25, 200k paths): plain 18.067, literal 1.839, Δ-CV 1.103, Δ+Γ 0.2332 (call);
  regression (b1, b2) = (0.962, 0.452) at N 4 → (0.997, 0.495) at N 52; MS-05's 1.83 / 1.10 / 1.10 reproduce.
- **MS-09:** the direct x(z) with the |z| < 1e-6 series cutoff loses 6.7e-11 (ρ 0) and 1.6e-7 (ρ .999) relative accuracy
  just above the cutoff and 3.3e-8 at z = −3000 (ρ .999); at K = f(1 ± 1e-12) it is off by 1.6e-6 / 3.4e-6 in vol. The log1p
  form with s + z − ρ = (1 − ρ²)/(s − z + ρ) for z < −1 stays ≤ 1.7e-13.
- **VS-08:** catalog VS.C11's "Taylor 19.06 / 16.32 / 11.63" used Monte Carlo variances; with the exact Var(X) the
  Brockhaus-Long values are 19.048109 / 16.192436 / 11.432982 and the exact K_vol 19.162190 / 17.507637 / 15.891341 (ξ .4 /
  .8 / 1.2); the naive Laplace form gives quadrature round-off warnings (cancellation-free form, HE8).
- **HP-03:** Var(∫₀ᵀ v) for any v0 = (2/κ){c0[T − (1 − e)/κ] + c1[(1 − e)/κ − T e] + c2(1 − e)²/(2κ)}, e = e^{−κT}, c0 = θξ²/(2κ),
  c1 = ξ²(v0 − θ)/κ, c2 = ξ²(θ/2 − v0)/κ: 6.092101976231e-4 (κ 2, θ = v0 .04, ξ .4, T 1; = HP-03's v0 = θ form) and
  1.0495534257879e-3 (v0 .09), both equal to quadrature to 1e-16 relative.
- **HP-10:** AM (09:30 ET) vs PM (16:00 ET) settlement moves a 30-day 5% box rate by −4.5139 bp; leg-combined executable
  widths with four 0.05 half-spreads (D 20, r 4.5%) are 2442.4 / 811.3 / 209.2 bp at 30 / 91 / 365 days.
- **HP-29:** with American legs (own CRR 4000) the box rate is biased −362 to −849 bp at r 5% and the K 95/105, T .25, q 0
  box prices 10.0875 > D = 10 at a positive rate, so B ≥ D is a style artifact there (European guard, BX5).
- **HP-14:** the non-tautological tests have numbers: the order gap equals −∂²G/∂S∂v0·ΔS·Δv0 with relative error 0.119 /
  0.061 / 0.031 (price) as the steps halve; the four-way Taylor residual of the calibration component falls by 3.88–3.94
  per halving of the parameter move (G-R2, G-R3).

**Register counts (formula, not literals).** With n_add = the "Additional errors" total and n_all = the numbered-entry
count found at G0: HP "Additional errors" +3, MS +6, VS +1; total n_add + 10; the sentence "Counts include … numbered
entries" names "Phase 7 additions (HP-30 to HP-32, MS-33 to MS-38, VS-24)" (final ids) with n_all + 10.
IMPLEMENTATION_PLAN line 5 and §1.4 follow.

### 0.5 Common conventions for Phase 7 code
- **Units.**
  - Prices, strikes, spots, forwards: currency. Rates, yields, BS / Black / SABR vols, IVs: decimal annualized on ACT/365F
    calendar years. Total variance w: decimal² (unannualized). k: dimensionless.
  - Heston: κ per year; θ, v0 decimal² per year (variances); ξ per √year (vol of variance); ρ dimensionless. Sensitivities
    per 1.00 of the parameter (`dv0`, `dtheta`, `parallel_var`: price per 1.00 of variance; `vega`, `d_sqrt_theta`,
    `parallel_vol`: price per 1.00 of vol; `dxi`: per 1.00 of vol-of-vol; `drho`: per 1.00 of correlation; `dkappa`: per
    1.00 per year; `epsilon`, `rho_r`: per 1.00 of rate).
  - SABR: α in F^{1−β} units; ν per √year; Greeks w.r.t. F.
  - Merton: σ, δ decimal; λ per year; μ_J decimal log jump.
  - Calibration RMSE in vol pts only through a named constant `VOL_POINTS = 100.0` in `calibration/least_squares.py` (the
    hygiene scan allows it there only); residual arrays are decimal.
  - Box rates: decimal continuous ACT/365F; bp displays only in viz / notebooks.
  - Vol-swap strikes: vol pts and var pts only through `varswaps.conventions` (varswaps hygiene).
  - MC CV: prices in currency; VRF dimensionless.
- **Display scaling only through `dlab.greeks.units` / `varswaps.conventions`.** No `/365`, `/252`, `*0.01`, `*100`, NUMBER
  tokens 365 / 252 in `dlab/calibration`, `dlab/rates`, `vol/surface.py`, `vol/sabr.py`, `attribution/recalibration.py`
  and the appended parts of `models/heston.py` / `models/monte_carlo.py` (tokenize scans, §1.3). One calendar day is
  `1.0 / dlab.core.daycount.DAYS_PER_YEAR`; ETs-to-UTC conversions are the caller's (instants in).
- **Measure labels** (`dlab.core.result.validate_measure`; single-or-mixed rule):

  | quantity | label |
  |---|---|
  | `VolSurface`, `SurfaceSlice` (mixed) | nodes (`iv`, `price`, `iv_half_spread`, `vega`) → ("traded",); `F` → ("Q-model-free",) parity / ("traded",) snapshot; `DF` → ("traded",) snapshot r / ("Q-model-free",) parity; interpolated → ("Q-model-free",); flat-extrapolated → ("Q-model:flat_wing",); model surfaces: nodes and interpolated → ("Q-model:<id>",) (SF8) |
  | `QuoteSet` (mixed) | market fields → the surface's node label; F, DF → the surface's labels |
  | `ArbitrageReport` | the node label of its surface (`measure`) |
  | `SkewSpotVolBeta` | `"Q-model:smile_dynamics:<rule>"` |
  | `CalibrationResult` (mixed) | params, `x`, model IVs, model prices, SEs, corr → ("Q-model:<id>",); market IVs / prices → ("traded",) (the quotes' node label); residuals, RMSEs, cost → ("Q-model:<id>", "traded") |
  | `SliceFits` (mixed) | as its member results |
  | `HestonParams`; `HestonPParams` | `"Q-model:heston"` (class constant); `"P"` |
  | `price_grid`, `four_way_vega` (`FourWayVega`) | `"Q-model:heston"`, `model_id "heston"` |
  | `HestonPaths`; `price_mc_cv` | the caller's label (`"P"` default, V2); `"Q-model:heston"`, `model_id "heston_mc:<estimator>"` |
  | Heston law kernels (`integrated_variance_*`, `large_maturity_atm_vol`) | none (law math, units only) |
  | `vol.sabr.price`, `SABRDensityCheck` | `"Q-model:sabr"`, `model_id "sabr"`; `hagan_vol` etc. kernels: none |
  | `BackboneBeta` | `"P"` (historical (F, σ_ATM) pairs) |
  | `RecalibrationResult` | `"Q-model:heston"` |
  | `BoxRatePoint`, `BoxRateTable`, `BoxCurves` | `"traded"` |
  | `DeviationReport` (mixed) | deviation → ("traded", curve_measure) |
  | `VolSwapStrike`, `CappedVariance` | `"Q-model:heston"` |
  | `BrockhausLong` | the variance source's label, or mixed `measures` when K_var and Var differ in label |
  | `hedge_cv_price`, `SELadder` | `"Q"`, `model_id "monte_carlo:hedge_cv"` |

  P and Q are never summed (no P7 exception).
- **Dataclasses.** `@dataclass(frozen=True, kw_only=True)`; `eq=False` on every result type and every type with an ndarray
  field. Value types without ndarray fields keep `eq=True`: `HestonParams`, `HestonPParams`, `SABRParams`, `MertonParams`,
  `ParamSpec`, `OptimizerConfig`, `BoxQuote`, `BoxQC`, `Regularization`. Mapping fields are read-only `MappingProxyType`
  copies (nested too); array fields read-only copies; result scalars Python floats.
- **Validation.** Invalid input raises ValueError naming the argument; unreachable numerics give NaN plus a reason code in
  diagnostics; sweeps (slices, starts, tenors) record per-item failures as NaN plus a status. Typed errors subclass
  ValueError: `SurfaceArbitrageError` (vol.surface).
- **R1 scope** (kernels that follow R1): `VolSurface.iv`, `total_variance`, `forward`, `discount`; `durrleman_g`,
  `total_variance_time_interp`, `skew_spot_vol_beta`, `lee_slope_ok`; `heston.price_grid` (and its Greeks),
  `four_way_vega` fields, `integrated_variance_laplace`, `integrated_variance_mean`, `integrated_variance_var`,
  `expected_sqrt_integrated_variance`; `sabr.hagan_vol`, `hagan_atm_vol`, `alpha_from_atm`, `sabr.price`;
  `box_value`, `box_rate`, `box_package_quotes`; `vol_swap_strike` fields, `discrete_monitoring_floor`;
  `hedge_cv_price` (over K). `CalibratedSurfaceAdapter.__call__` follows the VolMarks R1 rule.
- **Docstrings.** Purpose, equations (spec / paper equation numbers), units, a `Sources:` line (spec §, catalog card,
  ERRATA ids incl. §0.4 after the G0 id map), limitations, and a tag:

  | tag | components |
  |---|---|
  | [R-exact] | Hagan σ_B and ATM (S2/S3), ν = 0 / ρ = 0 identities, MS-09 cubic, Forde-Jacquier σ_∞, CIR Laplace and moments, ξ = 0 four-way vega, Eq. 27 transforms, χ floor, box payoff and rate math, HP-10 conventions |
  | [R-approx] | Hagan vs exact β = 1 SABR (T2), FJ convergence order |
  | [M] | surface build, forwards, interpolants, arbitrage checks, harness, LHS, SEs, identifiability, Heston fit, Merton fit, SABR fit and density check, price_grid / CF cache / four-way vega, Heston paths, recalibration, box QC / waterfall / curves / deviation, K_vol, CV estimators, SE ladder |
  | [X] | WLS / ATM-window parity, `vega_scaled_price` space, regularization hook, Bartlett delta, `price_mc_cv`, `capped_variance_value`, three-bucket recalibration, `bs_vega_at_model_iv`, cross-call CF LRU |
  | [H] | sticky-local-vol β, Brockhaus-Long, identifiability thresholds, penalty residual, CF3 seed rule, SABR `NU_MAX`, MC degeneracy thresholds, box QC thresholds |

  Replication tests are marked `replication` (exact or approximate in the docstring); tests over 5 s are `slow`; timing
  guards are `performance`; cross-method tests `crossval`; model-free identities `invariant` (all registered).
- **Point-in-time rules.** Calibration is a cross-section at one `asof` (no look-ahead possible) except the warm start
  (CH5: a later-dated prior raises). Recalibration checks params `asof` against snapshots (RC4). Box quotes after `asof`
  never enter (BX6). Heston paths and MC estimators follow V2 (explicit drift; Q needs r, q). Each of these has a test
  that perturbs the future (a later warm start / quote) and asserts the output is unchanged or a raise.

### 0.6 Upstream public APIs Phase 7 relies on (stable; verified read-only on commit 2cc035c, 2026-11-24)
Verified by `scratchpad/p7_design/arch_api_probe.py` on the export `scratchpad/p7_inventory/tree` (blob hashes of
`models/heston.py`, `data/schemas.py`, `structures/marks.py`, `models/monte_carlo.py`, `dlab/__init__.py` identical to
2cc035c) under numpy 2.5.5 / scipy 1.18.1. **G0 re-verification** (§1.1) re-runs the probe on the Phase 6 close-out commit
and adds the Phase 6 APIs at the end of this list; any difference is patched into this file before builders start.
- **`dlab.core`.** `result` (`GreekVector(delta, gamma, vega, theta, rho, extras, *, epsilon, vanna, volga, charm, veta,
  speed, zomma, color, ultima, vega_kind="sigma")`; `PricingResult(price, greeks=None, stderr=None, diagnostics={},
  measure="Q", model_id=None)` — the label is validated only at construction, so relabel by building a new one;
  `VEGA_KINDS = ("sigma", "sqrt_v0", "normal_sigma")` (pinned by `infra/test_result_schema.py`); `MEASURE_LABELS = ("Q",
  "Q-model-free", "P", "traded")`, `MEASURE_PREFIXES = ("Q-model:", "P-forecast:")`; `validate_measure`, `GREEK_UNITS`);
  `daycount` (`DAYS_PER_YEAR = 365.0`, `year_fraction(start, end, *, basis="ACT/365F", allow_negative=False)`,
  `at_time(dates, time_of_day)`, `to_utc_instant(x, name="asof")`); `curves` (`RATE_CONVENTIONS = ("continuous",
  "simple_act360", "simple_act365", "annual", "semiannual")` + alias `"bey"`; `rate_to_df(rate, tau, convention=
  "continuous")`, `df_to_rate(df, tau, convention="continuous")`, `convert_rate(rate, tau, from_convention, to_convention)`;
  `DiscountCurve(times, dfs, *, extrapolation="flat_forward")`, `.flat(rate)` (warns `NegativeForwardWarning` for
  r < 0), `.from_discount_factors(times, dfs, *, extrapolation="flat_forward")`, `.from_zero_rates(times, rates, *,
  convention="continuous", extrapolation="flat_forward")`; methods `df`, `zero` (continuous ACT/365F), `fwd_df`,
  `forward_rate`, `instantaneous_forward`, `negative_forward_segments`); `snapshot` (`MarketSnapshot(as_of, spot, rate, *,
  div_yield, implied_vol, option_mark, borrow, source)`, `EMPTY`).
- **`dlab.data`.** `schemas.OptionChainSnapshot(asof, underlying, S, tau, K, right, bid, ask, *, r, q, mid=None, F=None,
  multiplier=100.0, style="european", diagnostics=...)` (`MEASURE "traded"`; expiries grouped by exact τ; duplicate
  (τ, K, right) refused; no OI field; no snapshot id): `.n`, `.expiries`, `.forward()`, `.discount_factor()`,
  `.subset(rows)`, `.matched_pairs(mask=None, *, finite_only=True)`, `.parity_residuals`, `.parity_forward(mask=None, *,
  allow_american=False) -> ParityForwardFit(tau, F, DF, r_implied, n_pairs, resid_sd, se_F, se_DF, max_abs_resid,
  status, diagnostics, measure="Q-model-free")`, `.with_parity_forward(fit=None)`, `.filter_quotes(*, drop_missing=True,
  drop_zero_bid=True, drop_crossed=True, max_rel_spread=0.5, min_price=0.0, drop_mid_outside=True) ->
  QuoteFilterResult(snapshot, keep, flags, diagnostics)`. `synthetic.bs_chain(S, r, q, sigma (float | callable(K, tau)),
  taus, strikes, *, rel_spread=0.02, min_spread=0.0, noise=0.0, seed=0, asof=np.datetime64("2026-01-02T21:00"),
  underlying="SYN", multiplier=100.0)` (F unset).
- **`dlab.vol.implied.implied_vol(price, S, K, T, r, q=0.0, right="call", *, return_info=False, tol=1e-12,
  max_iter=100)`** — `REASON_CODES` = {ok, low_vega, at_lower_bound, below_lower_bound, above_upper_bound,
  near_upper_bound, expired, nan_input, overflow, no_convergence}; **not R1** (a shape-(1,) price returns a Python float;
  re-measured); inf price / r / q → NaN `nan_input`, inf S / K / T raise.
- **Pricers.** `models.heston.price(S, K, T, r, q=0.0, right="call", kappa=2.0, theta=0.04, xi=0.4, rho=-0.7, v0=0.04,
  greeks=False, u_max=None, n_nodes=None, *, quad_tol=1e-12, max_nodes=262144)` (vectorized over K only; diagnostics
  `feller_2kt_minus_xi2`, `feller_satisfied`, `kappa_minus_rho_xi(_negative)`, `vega_kind "sqrt_v0"`,
  `sensitivity_units`, `quad_converged`, `quad_error_estimate(_by_strike)`, `u_max`, `n_nodes`, `n_refinements`,
  `nan_strikes`, `cf_modulus_excess`, `warnings`; extras `dv0, dtheta, dxi, drho, dkappa`); private kernels B3 may reuse
  unchanged: `_log_cf_x(z, tau, kappa, theta, xi, rho, v0)`, `_int_var`, `_nodes`, `_split`, `_integrals`, `_choose_umax`,
  `_cf_rate`, `_head_levels`, `_initial_edges`, `_adaptive`, `_hard_tol`, `_screen`, `_bs_probs`, `_assemble`, `_value`,
  `_greeks`, `_require_scalars`, `_feller`. `heston.price_mc(S, K, T, r, q=0.0, right="call", kappa, theta, xi, rho, v0,
  n_paths=40000, n_steps=64, seed=0)`. `models.merton.price(S, K, T, r, sigma, q=0.0, right="call", lam=0.5,
  mu_j=-0.05, delta=0.15, greeks=False)` (K-vectorized; **always pass lam, mu_j, delta**), `m_from_mu_j`, `mu_j_from_m`.
  `models.monte_carlo.price(S, K, T, r, sigma, q=0.0, right="call", n_paths=100000, antithetic=True,
  control_variate=True, seed=0, greeks=False, gamma_method="pathwise_lr", cv_beta=None)`, `gbm_paths(S, T, r, q, sigma,
  n_paths, n_steps, rng, antithetic=False)`; private `_check_count`, `_strikes`, `_r1`, `_scalars`, `_mean_se`
  (no `__all__` in heston / merton / monte_carlo). `models.black_scholes.black76_price(F, K, T, r, sigma, right="call",
  greeks=False, *, higher_order=False)`; `greeks.bsm.price(S, K, T, r, sigma, q=0.0, right="call", greeks=False, *,
  order=1)`, `bsm.black76(...)`.
- **`dlab.measures`.** `interpolate_total_variance(term, tau_target) -> float`; `q_density_from_calls(K, call_prices, T, r,
  S=nan, q=0.0)` (output labelled "Q"; SABR relabels); `heston_p_to_q(kappa, theta, lam, xi=None)`,
  `heston_q_to_p(kappa_star, theta_star, lam)` (dicts; pinned; do not change); `mfiv_term_structure(snapshot, *, taus=None,
  forward="snapshot", filters=None, zero_bid_stop=2, wing_extrapolation="none", allow_american=False,
  parity_gate="flag", parity_k=1.0, max_rel_spread=None)`; `log_contract_variance(otm_price, *, F, T, DF, measure,
  epsabs=1e-14, epsrel=1e-12)`. `measures` imports vol / greeks / data / exposure / models only lazily (pin).
- **`dlab.diagnostics.check_chain(S, strikes, taus, calls=None, puts=None, *, discount=None, r=None, carry=None, q=None,
  dividends=None, style="european", model_family="lognormal", call_bid=None, call_ask=None, put_bid=None, put_ask=None,
  call_stderr=None, put_stderr=None, european_calls=None, european_puts=None, policy=TolerancePolicy(...),
  measure="traded") -> BoundsReport`**; `TolerancePolicy(*, mode="model", model_rel_floor=1e-10, market_rel_floor=1e-06,
  spread_k=1.0, engine_rel_error=0.0, mc_alpha=0.01, warn_factor=10.0)`; `Finding(check_id, reference, expiry_index,
  strike_indices, magnitude, unit, tol_used, severity, style, detail)`; ids `"B10.call_convex"`, `"B11.call_slope"`, ….
- **`dlab.exposure.pricing`.** `PricerSpec(model="black_scholes", params=EMPTY, greeks="auto", bumps=None, model_id=None,
  measure=None, vega_kind=None, vol_basis=None, stochastic=None)` (`"heston"` requires kappa, theta, xi, rho, v0 and refuses
  `sigma`; `vol_basis "model:heston:sqrt_v0"`; `_allowed_params` derives keys from `inspect.signature` of the engine);
  `PricingPolicy(european=..., american=None, by_position=..., by_instrument=..., by_underlying=...)`;
  `price_positions(book, *, S, tau, r, sigma, q, policy=PricingPolicy(...), greeks=False, order=1, seed=0) -> BookPrices`
  (Heston / Merton called once per (position, cell) through `dlab.api`; extras other than `rho_b` dropped);
  `snapshot_states(book, snapshot, *, policy, tau_source="auto", missing="raise", allow_stale_tau=False) -> dict`;
  `VOL_BASES_BUILTIN = ("bs_iv", "model:merton:sigma", "model:heston:sqrt_v0")`.
- **`dlab.attribution.revaluation`.** `shapley_core(value_of_subsets, factors) -> dict[str, ndarray]`,
  `stepwise_core(value_of_subsets, order) -> dict[str, ndarray]`. `attribution.result.VOL_MOVES = ("sticky_strike",)`
  (pinned; P7 does not add sticky-delta).
- **`dlab.structures`.** `marks.VolMarks` protocol (`name`; `__call__(K)` R1, K ≤ 0 / ±inf raise, NaN → NaN;
  `shifted(dv) -> VolMarks`), `ShiftedMarks`, `PerLegMarks(*, strikes, vols, interpolation="linear_logk",
  extrapolation=None, name="per_leg")`, `CalibratedSurfaceAdapter` (stub: `__init__(*args, **kwargs)` raises
  NotImplementedError; `name = "calibrated_surface"`); `marks.__all__ = ["VolMarks", "FlatVol", "LogMoneynessSkew",
  "PerLegMarks", "ShiftedMarks", "CalibratedSurfaceAdapter"]` (pinned exactly); `pricing.variance_matched_sigma(
  sigma_atm, *, lam, mu_j, delta, eps=1e-08, allow_floor=False) -> float` (raises when the floor binds unless
  allow_floor), `pricing.HestonPricer(*, spot, r, q, T, kappa, theta, xi, rho, v0, name="heston")`.
- **`dlab.varswaps`.** `conventions` (`VAR_POINTS_PER_UNIT`, `VOL_POINTS_PER_UNIT`, `CAP_MULTIPLE`, `to_/from_var_points`,
  `to_/from_vol_points`); `mtm.mark_variance_swap(terms, *, realized_elapsed, n_elapsed=None, fair_var_pts_remaining,
  discount, tau_remaining=None, fair_measure="Q-model-free")`; `mtm.CAP_REASON = "cap_requires_vol_of_vol_model (P7)"`
  (pinned by `varswaps/test_mtm.py` and `infra/test_p5_contract.py`); `varswaps.__all__` and the init order are pinned
  exactly (`infra/test_p5_imports.py` `VARSWAPS_EXPORTS`, `VARSWAPS_ORDER`).
- **`dlab._util`.** `arrays.all_scalar`, `as_float_array`, `to_output`, `finalize(res, scalar, *, shape=None,
  diagnostics_keys=())`; `validate.check_right`, `check_finite_or_nan`, `check_lognormal_inputs`, `central_bump(x, h, *,
  lower=None, upper=None) -> (up, dn, width)`; `rng.DEFAULT_SEED = 0`, `make_rng(seed=0) -> (Generator, info)`;
  `compat.trapezoid`, `require_extra`. No `_util/optim.py`.
- **Tests.** `tests._helpers` (`assert_close(actual, expected, *, atol, rtol, label)`, `bonferroni_z(n_tests, alpha)`,
  `assert_mc_within(estimate, stderr, truth, *, n_tests=1, alpha=0.01, abs_floor=0.0, label="")`, `loglog_slope(h, err)`,
  `independent_seeds(n, base=BASE_SEED)`, `BASE_SEED = 20261122`); oracles `_p3_oracle`, `_p4_oracle`, `_p5_oracle`
  (`bs`, `bs_delta`, `bs_gamma`, `bs_vega`, `bs_iv`, `black`, `merton_series(S, K, T, r, sigma, q, lam, mu_j, delta,
  right="call", *, kmax=None)`, `heston_lewis(S, K, T, r, q, kappa, theta, xi, rho, v0, right="call")`,
  `heston_expected_variance`, `gbm_moments`, …), `oracles.heston_lewis.heston_call_lewis(S, K, tau, r, q, kappa, theta,
  xi, rho, v0, *, alpha=None, **quad_kw)`.
- **Pinned — do not break:** `infra/test_result_schema.py` (VEGA_KINDS); `infra/test_p5_imports.py` (`dlab.models.__all__`
  exact = MODELS_P1_P4 + MODELS_P5 → **no new module in `dlab.models`**; varswaps exports / order — lead edits at G10;
  `dlab.__all__` adjacency); `infra/test_p4_imports.py` (structures INIT_ORDER + on-disk files → **no new file in
  `dlab/structures`**; structures imports only `attribution.events` from attribution; exposure / attribution never import
  structures); `infra/test_p3_imports.py` (attribution INIT_ORDER of `__init__` imports — lead adds `recalibration` at G10;
  the on-disk set is not checked); `structures/test_marks.py` (`test_calibrated_surface_adapter_is_a_stub` — replaced by
  B6, §7; `test_module_exports`); `structures/test_structures_hygiene.py` (no `u_max` / `n_nodes`, no RNG / `seed`, no
  `monte_carlo` import in structures); `pricing/test_heston_quadrature.py::test_non_scalar_inputs_other_than_strike_raise`;
  `vol/test_implied_vol.py` (one-element → float) and `infra/test_validate_inf.py` (implied_vol inf rule);
  `diagnostics/test_check_model.py::test_mc_long_maturity_defect` (MS-31 asserted); `catalog/test_bug_catalog.py::
  test_bug_15_calibration_in_iv_space` (skip — replaced by B4, §5); `attribution/test_result.py`,
  `structures/test_definitions.py`, `structures/test_scenarios.py` (sticky_delta refused); `infra/test_repo_hygiene.py`
  (facade list; optional-import regex scans raw text incl. docstrings); `varswaps/test_varswaps_hygiene.py` (scans every
  `varswaps/*.py` except conventions); `tests/test_models_and_statarb.py::test_heston_cf_vs_full_truncation_mc`.
- **Phase 6 APIs (re-verified at G0 on the P6 close-out commit; planned per the P6 contract):**
  `econometrics.regression.ols(y, X, *, add_constant=False, cov="classical", ..., measure="P") -> OLSResult(params, bse,
  ...)` (SABR `backbone_beta`, imported inside the function); `greeks.shadow.shadow_greeks(greeks, *, spot, beta,
  greeks_measure="Q", vol_basis="bs_iv")` (wiring test of SF9 only); `dlab.__all__` ending `"structural", "econometrics",
  "distributions", "volforecast", "roughvol"` before the class names (P7 appends after `"roughvol"`); `structures/__init__`
  INIT_ORDER with `"ladder"`; conventions §11; `infra/test_p6_test_hygiene.py` (pattern for P7's); the ERRATA headings. If
  any differs, the lead patches §2–§10 before builders start.

---

## 1. Lead wave 0 (gate G0)

### 1.1 Branch, environment, CI
- Branch `spec-integration/phase-7` from the Phase 6 close-out commit. Re-verify §0.6 on that commit: export it
  (`git archive`) to `scratchpad/p7_w0/tree`, re-run `p7_design/arch_api_probe.py` against it (`PYTHONPATH=<tree>/src`,
  **without** `-I`, and check the printed `dlab from:` path), plus a Phase 6 probe `scratchpad/p7_w0/w0_p6_probe.py`
  (signatures of `econometrics.regression.ols` and `greeks.shadow.shadow_greeks`, `dlab.__all__`, `structures.__init__`
  order, `git diff --stat 2cc035c <P6 commit>` over the §0.6 modules). Any difference is patched into this file before a
  builder starts.
- ERRATA id map (header note): re-derive the next free HP / MS / VS ids from the entry headings at the P6 close-out
  commit; publish and apply.
- Environment: no new extras. `.venv` (numpy 2.5.5, scipy 1.18.1, `[test]` + `[plot]` + Phase 6's `[stats]`) and the
  numpy-1.26 venv (numpy 1.26.4, scipy 1.11.4, `[test]` only). Record the baseline passed / skipped counts on both before
  builders start. pyproject: no new markers (`replication`, `invariant`, `crossval`, `slow`, `performance`,
  `stats_oracle` exist). CI unchanged.

### 1.2 New packages and test packages (lead)
- `src/dlab/calibration/__init__.py`, `src/dlab/rates/__init__.py`: docstring and `__all__ = []` only (imports at G10).
- Test packages, each with an `__init__.py` **before any builder writes a test**: `tests/calibration/`, `tests/rates/`,
  `tests/heston/`, `tests/mc/` (`tests/vol/`, `tests/varswaps/`, `tests/attribution/`, `tests/structures/`, `tests/viz/`,
  `tests/catalog/`, `tests/infra/` exist).
- No stub module is needed: no on-disk pin covers `calibration/`, `rates/` or `vol/`; the adapter lands inside the existing
  `structures/marks.py` (no new structures file); `attribution/recalibration.py` is not on any pinned list until G10.

### 1.3 Hygiene scans (lead)
Tokenize-based (reuse `tests/infra/test_repo_hygiene._code_only`):
- `tests/calibration/test_calibration_hygiene.py` (scans `calibration/*.py`, `vol/surface.py`, `vol/sabr.py`),
  `tests/rates/test_rates_hygiene.py` (`rates/*.py`), `tests/attribution/test_recalibration_hygiene.py`
  (`attribution/recalibration.py`): no NUMBER token equal to 365 or 252 (signature defaults included); no `*100`,
  `* 100`, `*0.01`, `* 0.01`, `/365`, `/252` sequences (exception: the single assignment `VOL_POINTS = 100.0` in
  `calibration/least_squares.py`); no identifiers `gamma_usd`, `nansum`, `nanmean`; no module-level `matplotlib` /
  `pandas`. `varswaps/convexity.py` is covered by the existing `varswaps/test_varswaps_hygiene.py` (P5).
- Import-graph rules (module-level code tokens; `tests/infra/test_p7_imports.py` re-asserts them at G10):
  `calibration/*` imports no `dlab.exposure`, `dlab.attribution`, `dlab.structures`, `dlab.varswaps`, `dlab.rates`,
  `dlab.viz`; `vol/surface.py` and `vol/sabr.py` import no `dlab.calibration`, `dlab.structures`, `dlab.exposure`;
  `rates/*` imports only `dlab.core`, `dlab.data`, `dlab._util`; `attribution/recalibration.py` imports no
  `dlab.structures`, `dlab.calibration`; `varswaps/convexity.py` imports `dlab.models.heston` and
  `dlab.varswaps.conventions` only from dlab; `structures/marks.py` gains no module-level import.
- Review rules (not scanned, because the files pre-exist): the appended parts of `models/heston.py` import
  `dlab.measures` only inside methods; the appended parts of `models/monte_carlo.py` import no `dlab.greeks`.
- **Vacuity.** Each hygiene file scans what exists; its "files exist and the scan is not vacuous" check skips with the
  reason "G10: <module> not landed yet" until G10, when the lead deletes the skip.

### 1.4 `src/dlab/tests/_p7_oracle/` (lead; a package with one module per domain) and its self-tests
The independent golden source. It never imports `dlab` (except `dlab.tests._p3_oracle`, `_p4_oracle`, `_p5_oracle`,
`dlab.tests.oracles.heston_lewis`). Domain modules and **sub-gates** (each lands with its own self-test file and AST
no-dlab scan), in landing order:

| module | sub-gate | unblocks (goldens) | self-test |
|---|---|---|---|
| `_p7_oracle/heston.py` | **G0-heston** | B3, B4 (Heston), B6, B9 | `infra/test_p7_oracle_heston.py` |
| `_p7_oracle/surface.py` | **G0-surface** | B1 | `infra/test_p7_oracle_surface.py` |
| `_p7_oracle/calib.py` | **G0-calib** | B2, B4 | `infra/test_p7_oracle_calib.py` |
| `_p7_oracle/rates.py` | **G0-rates** | B7 | `infra/test_p7_oracle_rates.py` |
| `_p7_oracle/mc.py` | **G0-mc** | B8 | `infra/test_p7_oracle_mc.py` |
| `_p7_oracle/sabr.py` | **G0-sabr** | B5 | `infra/test_p7_oracle_sabr.py` |
| `_p7_oracle/varswap.py` | **G0-varswap** | B9 | `infra/test_p7_oracle_varswap.py` |

Before its domain module lands a builder may write API skeletons, docstrings and test scaffolds naming the agreed oracle
functions, but asserts no golden. **Additions during the waves** go through a proposal file
`scratchpad/p7_oracle_proposals/<builder>_<domain>.py` (numpy / scipy only); the lead merges it with a self-test row in
the same wave and records it in the runbook. Builders never edit `_p7_oracle/`. Port sources (Appendix B):
- **heston** (`p7_design/heston/hlib.py`, `g1_selfcheck_fj.py`, `g2_vega.py`, `g3_recal.py`, `g3b_goldens.py`,
  `g4_lib.py`, `g6_mc.py`, `g7b_kvol_robust.py`, `g9_misc.py`, `g10_trap.py`, `g11_calib_taylor.py`;
  `box_volswap_cv/g_volswap2.py` for the cancellation-free transform): the affine closed-form CF with a Riccati-ODE check;
  a Lewis u − i/2 pricer (composite Gauss-Legendre and `quad`; puts by parity); the **original paper CF** (negative
  control, HP-01 / HP-22); Λ(p), σ_∞ by minimization and by closed form; independent FD sensitivities and the ξ = 0
  closed forms; the τ-scaling and Euler identities; recalibration corners, order gap, Taylor explanation; the CIR transform
  (naive and cancellation-free), moments, E√X; full-truncation Euler, conditional and conditional+CV estimators; BS and a
  brentq IV.
- **surface** (`surface_calib/common.py`, `probe1_fwd_iv.py`, `probe1b.py`, `probe2_interp_arb.py`, `probe2b.py`,
  `probe7_roundtrip_iv.py`, `probe9_rho0_sym.py`): Black-76, a vectorized bisection IV, OLS / inverse-spread WLS /
  ATM-window parity forwards, the smile-chain generator of G-SF2 (own BS), raw SVI w, w′, w″, Durrleman g, the FD
  (3-point second difference) density, Lee slopes, the calendar example, the GV-30 rules.
- **calib** (`surface_calib/probe3_merton_calib.py`, `probe3c_bug15.py`, `probe4_heston_ident.py`, `probe4b_heston_se.py`,
  `probe5_lhs_api.py`, `probe6_perf_cond.py`, `probe8_slice_reduced.py`; `sabr_merton/merton_ref.py`, `probe7_merton_fit.py`,
  `probe8_bug15.py`, `probe8b_se.py`, `probe11_flat.py`; `heston/g4_calib.py`, `g4b_slice3.py`): a log-space-Poisson Merton
  series (cross-checked with `_p5_oracle.merton_series`), quote designs (Set A, the G-CAL Merton set, the Heston designs),
  FD Jacobians at a parameter point, classical / HC0 / HC1 covariances, cond and cond_n, correlations, the residual vector
  of a reference objective, the bug-15 sandwich SEs, an LHS stratification checker, an independent SLSQP / least-squares
  driver for recovery cross-checks.
- **sabr** (`sabr_merton/sabr_ref.py`, `probe1_formula.py`, `probe2_exact_beta1.py`, `probe2b_otm.py`, `probe3_density.py`,
  `probe3b_cross.py`, `probe4_risks.py`, `probe5_fit.py`, `probe9_cubic_edge.py`, `probe12_misc.py`, `probe13_naive.py`):
  Hagan in numpy (stable z/x) and in 60-digit `decimal.Decimal`; the cubic and the branch rule; Black-76; complex-step
  risks; the exact β = 1 Romano-Touzi mixing MC; the density by FD; a backbone OLS (`numpy.linalg.lstsq`).
- **rates** (`box_volswap_cv/g_box.py`, `g_box2.py`): box payoff and rate; own display conversions (not `core.curves`);
  leg assembly; log-linear DF interpolation; theo deviation; CRR-4000 American legs (evidence only).
- **mc** (`box_volswap_cv/g_mccv.py`): a per-path loop Clewlow-Strickland Δ and Γ CV, the regression β, the SE ladder.
- **varswap** (`box_volswap_cv/g_volswap.py`, `g_volswap2.py`, `g_volswap3.py`, `g_cap.py`): K_vol (two splittings),
  Brockhaus-Long, the χ floor, the Bromwich cap value, the exact-CIR simulation of ∫v (noncentral χ² transitions,
  Simpson, E X control variate), the Carr-Lee Lewis ATM IV.
- Constants: every golden of Appendix A with its provenance and ERRATA ids, **stored by recomputation**: tests compare
  against values the oracle computes inside the test, never against this contract's printed digits (documentation). A
  constant stored from one scipy and compared on the other venv uses at least rel 1e-11.

Self-tests (non-slow ≤ 5 s each), distributed to their domain files:

| check | tolerance |
|---|---|
| own Lewis (composite GL) = Lewis by `quad` = `oracles.heston_lewis.heston_call_lewis` (T .25 … 60) | 1e-11·S (measured 1.85e-13) |
| closed-form CF = Riccati ODE (`solve_ivp` DOP853, rtol 1e-12) at τ .5 / 10 / 30, five complex z | rtol 1e-9 |
| σ_∞: Λ minimization = closed form (G-FJ1 0.1932398480) | rtol 1e-12 |
| CIR K_vol: two quadrature splittings of the cancellation-free form (ξ .05 … 1.2) | 3e-12 vol pts |
| Var∫v closed form = 2∫Var(v_s)(1 − e^{−κ(T−s)})/κ ds by quad (v0 .04 and .09) | rtol 1e-12 |
| Durrleman density = 3-point FD density of BS prices at k 0.8793 (−4.828657e-5 vs −4.828652e-5) | rtol 1e-5 |
| own bisection IV = brentq IV on the 4000-cell grid of G-SF1 | 1e-13 |
| Hagan numpy = Decimal (|ρ| ≤ .999, K/F ∈ [0.2, 5]) | rtol 1e-12 (measured 3.2e-13) |
| MS-09 cubic roots 0.03, 0.145996894379985 ± 1.557332685449258i | 1e-12 |
| own Merton series = `_p5_oracle.merton_series` (MS-03, MS-04, MS-17, MS-26 cases) | rtol 1e-10 |
| HC0 sandwich on a linear model = the closed-form OLS HC0 | rtol 1e-12 |
| box mid on the G-BOX-4 chain = 20·e^{−0.0225} | rtol 1e-15 |
| Bromwich cap value at contours a ∈ {1, 2, 5}/c | rel 1e-12 (measured 2.4e-13) |
| per-path CV loop = a vectorized CV on 2000 paths (same normals) | rtol 1e-13 |
| the oracle never imports `dlab` beyond the listed oracles (AST scan) | exact |

### 1.5 ERRATA §0.4 entries and counts; `docs/runbooks/phase7_data_gated.md` [N]
The lead re-runs every §0.4 number with `_p7_oracle` before writing it (the Phase 5 rule). The runbook has sections:
(1) real-chain calibration (first data request: SPY / SPX EOD chains with bid / ask; joint Heston with the HP §8 tolerance
on data, per-expiry SABR, Merton on the CodeArmo SPX chain (MASTER §9, not preserved); Hagan Tables 3.1–3.2 as qualitative
anchors only); (2) box feeds (quoted spread book, complex order book, box index, dealer runs) and curve loaders (Treasury
CMT, OIS, SOFR); HP-15 magnitudes; the money-market BEY; (3) persistence (`calib_params`, `box_rates`) is the application
layer; (4) quote-timestamp synchronization for asynchronous strikes (spec silent; P7 records only `asof`); (5) the ERRATA
id map published at G0; (6) the `_p7_oracle` proposal merges. Each data section names the skipped test that becomes live
(`tests/calibration/test_real_chain.py::test_spy_joint_heston`, `tests/rates/test_box_feeds.py::test_box_index_waterfall`,
skip reasons starting "data-gated").

---

## 2. `dlab.vol.surface` (B1; gates G1a, G1)
Sources: SPEC_heston_pq_box_rates §5 (`vol/surface.py`), §6 A3; catalog HP.C06; SPEC_DERIVATIVES_LAB §3.7 (weights),
§3.9 (wing-arbitrage guard); plan §2.2, §2.4, §4 Phase 7 (strike / time interpolation, calendar / butterfly checks), §7;
P6 contract §14 (GV-30 β, adapter); ERRATA VS-18, VS-23, ME-15, HP-09, MS-12, BS-10, DO-20, DO-28, GV-15, GV-30, HP-32
(§0.4). Needs only existing APIs (goldens at G0-surface).

**Gate G1a (first; consumed by B2, B4, B5, B6):** the types, `build_surface` steps (1)–(5) with the PCHIP interpolant,
`surface_from_nodes`, `QuoteSet.from_arrays`, `VolSurface.iv / total_variance / forward / discount / slice_at /
to_quotes / atm_vol / atm_skew`, `snapshot_hash`, with their tests green on both venvs (the arbitrage report may be empty
with `checks_run=()` at G1a). **G1:** the rest of §2.1.

### 2.1 API
```python
INTERPOLANTS = ("pchip", "cubic", "linear")
WEIGHT_KINDS = ("vega", "unit", "spread")
SLICE_STATUS = ("ok", "no_quotes", "forward_unavailable", "too_few_nodes")
ARBITRAGE_CHECKS = ("node", "butterfly.durrleman", "butterfly.kink", "calendar", "wing.lee")
SMILE_RULES = ("sticky_strike", "sticky_moneyness", "sticky_local_vol")

class SurfaceArbitrageError(ValueError): ...            # .report: ArbitrageReport (every finding)

@dataclass(frozen=True, kw_only=True, eq=False)
class ArbitrageFinding:
    check_id: str          # "node:<diagnostics Finding.check_id>" | "butterfly.durrleman" | "butterfly.kink" | "calendar" | "wing.lee"
    tau: float; tau_next: float | None                    # tau_next only for "calendar"
    k: float; K: float; magnitude: float; tol: float      # magnitude > 0 is the violation size (g deficit, -jump, w drop, slope - 2)
    severity: str; detail: str                            # "error" | "warning" (node findings keep check_chain's severity)

@dataclass(frozen=True, kw_only=True, eq=False)
class ArbitrageReport:
    findings: tuple[ArbitrageFinding, ...]; passed: bool; checks_run: tuple[str, ...]; policy: str
    n_by_check: Mapping[str, int]; min_g: Mapping[float, float]     # per slice tau
    measure: str; diagnostics: Mapping[str, Any]                    # grids, tolerances, BoundsReport summaries

@dataclass(frozen=True, kw_only=True, eq=False)
class SurfaceSlice:
    tau: float; status: str                                         # SLICE_STATUS
    F: float; DF: float; forward_source: str; discount_source: str  # "parity" | "snapshot" | "given"
    parity: Mapping[str, Any]     # F, DF, se_F, n_pairs, resid_sd, r_implied, status, weighting, atm_window
    K: np.ndarray; k: np.ndarray; iv: np.ndarray; w: np.ndarray     # (n_nodes,), increasing K
    vega: np.ndarray; weight: np.ndarray; iv_half_spread: np.ndarray
    price: np.ndarray; price_half_spread: np.ndarray               # OTM mid and half spread
    right_used: np.ndarray; code: np.ndarray; low_vega: np.ndarray; row_index: np.ndarray
    k_range: tuple[float, float]; K_range: tuple[float, float]
    counts: Mapping[str, int]                                       # exclusion reasons (SF1)
    diagnostics: Mapping[str, Any]

@dataclass(frozen=True, kw_only=True, eq=False)
class QuoteSet:                                                     # the calibration input (one row per quote)
    tau; K; k; right; F; DF; iv_mkt; vega_mkt; weight; iv_half_spread; price_mkt   # (n,)
    slice_index: np.ndarray; taus: np.ndarray                       # int (n,); (n_slices,) increasing
    weights_kind: str; asof: Any; underlying: str; S: float; snapshot_id: str | None
    measures: Mapping[str, tuple[str, ...]]; diagnostics: Mapping[str, Any]
    @classmethod
    def from_arrays(cls, *, tau, K, right, F, DF, iv=None, price=None, weights="vega", weight=None,
                    iv_half_spread=None, asof=None, underlying="", S=float("nan"), snapshot_id=None,
                    measure="traded") -> "QuoteSet"
    #   exactly one of iv / price given -> the other by Black-76 / forward-space implied_vol; F, DF per row (constant
    #   within a tau); weight= explicit array overrides the kind (recorded "explicit"); vega_mkt computed
    def subset(self, mask) -> "QuoteSet"

@dataclass(frozen=True, kw_only=True, eq=False)
class SkewSpotVolBeta:
    beta: float; skew: float; rule: str; tau: float; measure: str; units: Mapping[str, str]

@dataclass(frozen=True, kw_only=True, eq=False)
class VolSurface:
    slices: tuple[SurfaceSlice, ...]               # every expiry, sorted by tau (failed ones keep NaN arrays)
    taus: np.ndarray                               # the "ok" slices' taus, increasing
    asof: Any; underlying: str; S: float; snapshot_id: str | None
    interpolation: str; extrapolation: str | None; extrapolation_time: str | None
    weights_kind: str; arbitrage: ArbitrageReport
    measures: Mapping[str, tuple[str, ...]]; model_id: str; diagnostics: Mapping[str, Any]
    def iv(self, K, tau, *, extrapolation=..., return_info=False)        # R1 over broadcast(K, tau); "..." = the surface policy
    def total_variance(self, k, tau, *, extrapolation=...)              # R1
    def forward(self, tau); def discount(self, tau)                    # R1; log-linear between slices (SF6)
    def slice_at(self, tau) -> SurfaceSlice                            # exact tau of an "ok" slice, else ValueError naming tau
    def atm_vol(self, tau) -> float; def atm_skew(self, tau) -> float   # sigma and d sigma / d ln K at k = 0
    def spot_vol_beta(self, tau, *, rule) -> SkewSpotVolBeta           # SF9
    def to_quotes(self, *, include_low_vega=False, taus=None) -> QuoteSet
    def marks(self, tau, *, extrapolation=None, name=None)             # -> structures.marks.CalibratedSurfaceAdapter (lazy import)

def build_surface(snapshot, *, forward="parity", discount="snapshot", parity_weighting="ols", atm_window=None,
                  filters=None, interpolation="pchip", extrapolation=None, extrapolation_time=None, weights="vega",
                  arbitrage="flag", allow_american=False, min_nodes=3, durrleman_points=2001,
                  snapshot_id=None) -> VolSurface
#   filters: None -> snapshot.filter_quotes() defaults, else a mapping of its keywords; forward: "parity" | "snapshot" |
#   float (single-expiry snapshots only); discount: "snapshot" | "parity"; parity_weighting: "ols" | "wls_spread" [X];
#   snapshot_id None -> snapshot_hash(snapshot)
def surface_from_nodes(*, taus, K, iv, F, DF, asof=None, underlying="", S=float("nan"), node_measure="traded",
                       model_id=None, interpolation="pchip", extrapolation=None, extrapolation_time=None,
                       weights="unit", arbitrage="flag", durrleman_points=2001) -> VolSurface
#   K, iv: sequences of per-slice 1-D arrays; F, DF: per-slice floats; used by CalibrationResult.model_surface and tests
def total_variance_time_interp(tau, taus, w) -> float | np.ndarray     # R1; the measures.interpolate_total_variance formula
def durrleman_g(k, w, dw, d2w) -> float | np.ndarray                     # R1
def lee_slope_ok(slope) -> bool | np.ndarray                             # slope <= 2
def skew_spot_vol_beta(skew, *, rule) -> float | np.ndarray              # R1; rule required
def snapshot_hash(snapshot) -> str                                       # CH10 recipe; 16 hex digits
```
Rules: SF1–SF10. `iv` / `total_variance` raise ValueError naming `K` (or `k`) and the slice range under
`extrapolation=None`, naming `tau` outside [τ₁, τ_N] under `extrapolation_time=None`; ±inf raises naming the argument;
NaN gives NaN; K ≤ 0 raises. `return_info=True` adds `{"source": array of "node" | "interpolated" | "flat_wing", "k":
array}`. Interpolant derivatives come from the scipy objects (`.derivative()`), not finite differences. Calendar,
Durrleman and kink grids and tolerances are recorded in `arbitrage.diagnostics`.

### 2.2 Acceptance (tests/vol/: test_surface_build.py, test_surface_forward.py, test_surface_iv.py, test_surface_interp.py, test_surface_time.py, test_surface_arbitrage.py, test_surface_beta.py, test_surface_quotes.py, test_surface_input_policy.py, test_surface_perf.py)

| test | golden / check | tolerance |
|---|---|---|
| G-SF1 forward-space mapping | 4000 cells (rng seed 7: F = 100e^{U(−.1, .1)}, τ ∈ {1/365, 7/365, .1, .5, 1, 3}, DF = e^{−U(−.02, .08)τ}, σ ~ U(.05, 1.2), |k| ≤ 3σ√τ, OTM leg; prices from `_p7_oracle.surface.black`): the surface's inversion recovers σ, every code `ok`; a one-quote slice still yields shape-(1,) node arrays | 1e-12 abs (measured 1.45e-14) |
| G-SF2 noise-free smile chain | σ(k, τ) = 0.2 − 0.3k/(1 + 2τ) + 0.5k², S 100, r 4%, q 1.5%, τ ∈ {7/365, 30/365, .25, 1, 3}, 41 strikes rounded to cents over ±3 sd (chain from `data.synthetic.bs_chain` with a callable σ, noise 0): node IV = generating σ; parity F / true F | 1e-12 abs (measured 3.9e-15); 1e-12 rel (measured 2.2e-16) |
| G-SF3 parity forwards | `parity_weighting="ols"` equals `snapshot.parity_forward` on the same mask (wiring); 400 noisy seeds (G3 design, seeds 1000..1399): rmse_WLS < 0.8·rmse_OLS (measured 0.0330 vs 0.0524); `atm_window=0.1` reproduces the oracle's ATM-window F per seed; `status ≠ "ok"` → slice `forward_unavailable`, no fallback | rtol 1e-15 (wiring); ratio as stated; rtol 1e-12 |
| G-SF4 time interpolation | σ .25 at .25y and .20 at 1.0y, same k, τ .5: w 0.02375, σ 0.2179449472; `total_variance_time_interp` equals `measures.interpolate_total_variance` on an `MFIVTermStructure` from `mfiv_term_structure` (flat `bs_chain`, three expiries) at two interior τ (wiring); F(τ), DF(τ) log-linear | rtol 1e-12 |
| G-SF5 Durrleman golden | raw SVI a −0.0410, b 0.1331, ρ 0.3060, m 0.3586, σ 0.4153, τ 1 (Gatheral-Jacquier 2014 as quoted; self-validating via the FD density): `durrleman_g` with the oracle's analytic w′, w″: min g −0.032864 at k 0.8793; g < 0 exactly on [0.6425, 1.2569] (grid 1e-4); a `surface_from_nodes` slice on 241 SVI nodes over k ∈ [−1.5, 2.5] (cubic) reports `butterfly.durrleman` findings whose k-span covers [0.65, 1.25] and none outside [0.6, 1.3] | g abs 1e-5; ends ±2e-4; spans as stated |
| G-SF6 interpolants on a Heston slice | κ 1.5, θ .04, ξ .8, ρ −.7, v0 .03; S 100, r 3%, q 1%, T .25; 9 nodes k = linspace(−.35, .25, 9) with IVs from `_p7_oracle.heston` Lewis + oracle IV: `"linear"` reports `butterfly.kink` at exactly k ∈ {−0.275, −0.2, −0.125} and nothing else; `"pchip"` and `"cubic"` report no finding; interpolated w equals `PchipInterpolator` / natural `CubicSpline` / `np.interp` built by the test on the oracle nodes; documentation: max IV error vs the true smile ≤ 1.5× the measured 0.745 / 0.522 / 0.146 vol pts | exact sets; rtol 1e-12; as stated |
| G-SF7 calendar | σ .30 at .25y and .14 at 1y at equal k: a `calendar` finding with magnitude w₁ − w₂ = 0.0029; equal IVs across expiries: none | rtol 1e-12; exact |
| G-SF8 Lee | `lee_slope_ok` True at the SVI wing slopes b(1 ± ρ) = 0.1738286 / 0.0923714 and at 0, False at 2.5; flat-wing surfaces report `wing.lee` as run and passed | exact |
| G-SF9 GV-30 rules | DO mock skew (`LogMoneynessSkew(atm=.16, slope=.55)`, s = −0.088): sticky_strike 0, sticky_moneyness +0.088, sticky_local_vol −0.088; a missing `rule` raises (TypeError for the missing keyword is acceptable); label `"Q-model:smile_dynamics:<rule>"` validates; a surface built on the mock skew gives `atm_skew` = −0.088 (cubic, dense nodes) | rtol 1e-12 (rules); 1e-6 (surface skew) |
| G-SF10 ρ = 0 symmetry (HP-03) | Table-1 κ 2, θ = v0 .01, ξ .4, ρ 0, T .5, r = q = 0; 15 k ∈ [.02, .3] nodes from the oracle Lewis prices: |iv(k) − iv(−k)| from the surface | 1e-10 (measured 3.8e-14) |
| G-SF11 accounting and status | n_in = n_nodes + Σ exclusions on a chain with crossed, zero-bid, missing and ITM-only rows; a constructed snapshot with one expiry emptied by the filters (`no_quotes`), one with a single matched pair (`forward_unavailable`), one with 2 OTM nodes (`too_few_nodes`); the sweep does not raise and `taus` excludes them | exact |
| G-SF12 policy | American snapshot raises naming `style`; `allow_american=True` builds with the flag; `extrapolation=None` raises naming K and [K_min, K_max]; `"flat"` returns the edge IV with source `flat_wing`; `extrapolation_time=None` raises naming tau; `arbitrage="raise"` raises `SurfaceArbitrageError` whose `.report` has every finding of the flag run | exact |
| G-SF13 low vega and labels | low_vega nodes kept and flagged, excluded from `to_quotes()` unless `include_low_vega=True`; every `measures` label validates; arrays read-only; `QuoteSet` weights sum to 1 for `"vega"`, invariant to the multiplier and to a common price scale | exact / rtol 1e-12 |
| G-SF14 R1 / D-inf | `iv(100.0, .5)` float; K shape (1,) → (1,); (3,) × (2, 1) τ broadcast → (2, 3); ±inf K or τ raises naming it; NaN → NaN | exact |
| G-SF15 wiring to Phase 6 | `skew_spot_vol_beta` output accepted by `greeks.shadow.shadow_greeks(..., beta=β)` (after G0 confirms the P6 API); the P6 label limitation (SF9) asserted as documented | exact |
| performance (`performance`) | 5 slices × 11 strikes build (incl. arbitrage report) < 0.5 s; 2001-point Durrleman grid per slice | generous guard |

---

## 3. `dlab.calibration.least_squares` harness and `calibration.synthetic` (B2; gates G2a, G2)
Sources: SPEC_DERIVATIVES_LAB §3.7 (IV-space harness, multistart, warm start), §5 (`CalibrationProblem`), §6.9, §10 risk 4
(regularization hook); SPEC_heston_pq_box_rates §6 A4 (least_squares, ≥ 5 dispersed starts, Jacobian condition number,
SEs, Feller flag, timestamp + snapshot id), §1.3 (identifiability diagnostics); catalog MS.C28, HP.C07; plan §4 Phase 7
(bounded LS in IV space, vega weights, LHS multistart, Jacobian SEs, per-slice default), §7; owner decision R3; P6 VF4,
VF16; ERRATA MS-12, MS-33, MS-34, HP-30 (§0.4). Needs G1a (`QuoteSet`) for integration; the toy-model tests need nothing.

**Gate G2a (consumed by B4, B5):** `ParamSpec`, `SliceModel`, `OptimizerConfig`, `CalibrationProblem`, `calibrate`,
`calibrate_per_slice`, `CalibrationResult`, `SliceFits`, `latin_hypercube` (signatures final; SEs may be classical only at
G2a). **G2:** the rest.

### 3.1 API
```python
PENALTY_IV = 1.0; COND_N_WARN = 1e2; CORR_WARN = 0.99; VOL_POINTS = 100.0
SPACES = ("iv", "vega_scaled_price", "price"); SCOPES = ("joint", "per_slice")
SE_KINDS = ("auto", "classical", "sandwich_hc0", "sandwich_hc1")
STATUS = ("ok", "not_converged", "penalty_at_solution", "all_starts_failed", "quadrature_unconverged")

@dataclass(frozen=True, kw_only=True)
class ParamSpec:
    name: str; lower: float; upper: float; scale: str = "linear"        # "linear" | "log" (LHS only; log needs lower > 0)

@runtime_checkable
class SliceModel(Protocol):
    model_id: str; param_names: tuple[str, ...]; per_slice_only: bool
    def price(self, params: Mapping[str, float], *, tau: float, F: float, DF: float, K: np.ndarray,
              right: np.ndarray) -> np.ndarray: ...
    # optional (getattr): implied_vols(params, *, tau, F, DF, K, right) -> np.ndarray   (closed-form IV models)
    #                     seed(quotes: QuoteSet, fixed: Mapping[str, float]) -> Mapping[str, float] | None
    #                     to_params(params: Mapping[str, float]) -> Any                  (e.g. HestonParams)
    #                     check_solution(params, quotes) -> Mapping[str, Any]            ({"status": ..., ...})
    #                     before_start(params, quotes) -> None                           (e.g. freeze quadrature nodes)

@dataclass(frozen=True, kw_only=True)
class OptimizerConfig:
    method: str = "trf"; jac: str = "2-point"; diff_step: float | None = None; x_scale: Any = "jac"
    ftol: float = 1e-12; xtol: float = 1e-12; gtol: float = 1e-12; max_nfev: int = 500
    loss: str = "linear"; f_scale: float = 1.0

@dataclass(frozen=True, kw_only=True)
class Regularization:                       # [X], off by default
    prior: Mapping[str, float]; weight: float

@dataclass(frozen=True, kw_only=True, eq=False)
class CalibrationProblem:
    quotes: QuoteSet; model: SliceModel; params: tuple[ParamSpec, ...]
    fixed: Mapping[str, float] = EMPTY; scope: str = "per_slice"; space: str = "iv"
    weights: str | None = None              # None -> quotes.weights_kind; else a WEIGHT_KINDS value (recomputed)
    regularization: Regularization | None = None

@dataclass(frozen=True, kw_only=True, eq=False)
class StartRecord:
    index: int; source: str                 # "warm" | "seed" | "x0" | "lhs"
    x0: np.ndarray; x: np.ndarray; cost: float; success: bool; status: str; message: str
    n_model_calls: int; nfev: int

@dataclass(frozen=True, kw_only=True, eq=False)
class CalibrationResult:
    model_id: str; param_names: tuple[str, ...]; free_names: tuple[str, ...]
    params: Mapping[str, float]; x: np.ndarray; fixed: Mapping[str, float]; model_params: Any
    bounds: Mapping[str, tuple[float, float]]; scope: str; space: str; weights_kind: str; se_kind: str
    cost: float; rmse_vol_pts: float; rmse_weighted_vol_pts: float; slice_rmse_vol_pts: np.ndarray
    tau: np.ndarray; K: np.ndarray; k: np.ndarray; right: np.ndarray; weight: np.ndarray       # (n,) kept quotes
    iv_market: np.ndarray; iv_model: np.ndarray; residuals: np.ndarray                       # decimal; residual = model - market
    n_quotes: int; n_dropped: Mapping[str, int]; n_penalized: int; n_penalized_calls: int
    jacobian: np.ndarray; cond: float; cond_n: float; singular_values: np.ndarray
    weakest_direction: Mapping[str, float]
    se: np.ndarray; se_classical: np.ndarray; se_hc0: np.ndarray; se_hc1: np.ndarray
    corr: np.ndarray; rel_se: np.ndarray; at_bound: tuple[str, ...]; unidentified: tuple[str, ...]
    identification: str                     # "ok" | "weakly_identified"
    starts: tuple[StartRecord, ...]; multistart_dispersion: Mapping[str, float]
    success: bool; status: str; message: str; n_model_calls: int
    seed_info: Mapping[str, Any]; asof: Any; underlying: str; snapshot_id: str | None
    feller: Mapping[str, Any] | None; warnings: tuple[str, ...]
    measures: Mapping[str, tuple[str, ...]]; units: Mapping[str, str]; diagnostics: Mapping[str, Any]
    def to_record(self) -> dict; @classmethod def from_record(cls, rec: Mapping) -> "CalibrationResult"
    def model_iv(self, K, tau) -> float | np.ndarray      # R1; tau must be one of the quotes' taus (their F, DF)
    def model_surface(self, *, taus=None, strikes=None, interpolation="pchip") -> VolSurface
    #   nodes from the model at the quotes' slice (F, DF), strikes default: 41 points over each slice's K-range;
    #   node_measure "Q-model:<model_id>" (SF8)

@dataclass(frozen=True, kw_only=True, eq=False)
class SliceFits:
    results: tuple[CalibrationResult, ...]; taus: np.ndarray; model_id: str
    param_table: np.ndarray; param_names: tuple[str, ...]; status: tuple[str, ...]
    measures: Mapping[str, tuple[str, ...]]; diagnostics: Mapping[str, Any]

def latin_hypercube(n, lower, upper, *, seed=DEFAULT_SEED, log_scale=None) -> tuple[np.ndarray, Mapping[str, Any]]
def calibrate(problem, *, x0=None, n_starts=5, seed=DEFAULT_SEED, warm_start=None, seed_start=True,
              optimizer=OptimizerConfig(), se="auto") -> CalibrationResult
#   requires problem.scope == "joint" or a single-slice QuoteSet
def calibrate_per_slice(problem, *, x0=None, n_starts=5, seed=DEFAULT_SEED, warm_start=None, seed_start=True,
                        optimizer=OptimizerConfig(), se="auto") -> SliceFits
#   one sub-problem per slice; child seeds make_rng(seed) -> spawn(n_slices), recorded; warm_start: a SliceFits or a
#   CalibrationResult (applied to every slice)
def standard_errors(J, residuals, *, kind) -> Mapping[str, np.ndarray]   # {"cov", "se"}; deterministic helper [M]
def identifiability(J, *, names, se=None, x=None) -> Mapping[str, Any]   # cond, cond_n, singular values, weakest, corr, rel_se

# calibration/synthetic.py
def model_chain(price_fn, *, S, r, q, taus, strikes, rel_spread=0.02, min_spread=0.0, noise=0.0, seed=DEFAULT_SEED,
                asof=np.datetime64("2026-01-02T21:00"), underlying="SYN", multiplier=100.0,
                style="european") -> OptionChainSnapshot
#   price_fn(K: ndarray, tau: float, right: ndarray) -> ndarray (spot-based model prices); strikes: one 1-D array or a
#   mapping tau -> array; quotes and noise exactly as data.synthetic.bs_chain; diagnostics["seed"] (R3); F unset
```
Rules: CH1–CH12. The objective is evaluated through one private function `_residuals(x)` shared by every start; it counts
model calls and penalized evaluations. `x_scale="jac"` and every keyword of `OptimizerConfig` are passed to
`least_squares` by name. `se="auto"` resolves per CH6 and is recorded in `se_kind`. `model_params = model.to_params(params)`
when the adapter has `to_params`, else the params mapping. Per-slice child results record the parent seed and their index.

### 3.2 Acceptance (tests/calibration/: test_harness_problem.py, test_harness_toy.py, test_harness_lhs.py, test_harness_spaces.py, test_harness_se.py, test_harness_identifiability.py, test_harness_warm_start.py, test_harness_failures.py, test_harness_result.py, test_harness_versions.py, test_model_chain.py, test_harness_input_policy.py)

| test | golden / check | tolerance |
|---|---|---|
| toy model (no Heston / Merton code) | a two-parameter smile model σ(k) = a + b·k priced by Black-76 on a 3 × 9 `QuoteSet.from_arrays`: noise-free recovery from every one of 5 LHS starts; `fixed={"b": ...}` never moves | rtol 1e-10 |
| validation | lower ≥ upper, non-finite bound or x0, x0 outside the box, duplicate / unknown names, fixed not in params, n_quotes < n_free, unknown space / scope / se: each raises naming the argument | exact |
| LHS (CH4) | each dimension has exactly one point per stratum (n 5, 7, 20); same seed → identical; `seed=None` → `seed_info["seed"]` replays; a Generator recorded as `"generator"`; `scale="log"` stratifies ln x; start order warm → seed → x0 → LHS | exact |
| residual spaces (CH2) | a model returning NaN on part of the box: finite fit, `n_penalized_calls > 0`, the penalty residual = √w·1.0; an injected NaN market quote is dropped and counted by reason; `"vega_scaled_price"` and `"price"` run on the toy model and recover the truth noise-free; a penalty at the solution sets `penalty_at_solution` | exact / rtol 1e-8 |
| optimizer config (CH3) | `least_squares` is called with every `OptimizerConfig` keyword by name (spy); no `callback`; `n_model_calls` ≥ `nfev`; `-W error::RuntimeWarning` green with a model that overflows in a corner; optimizer warnings recorded | exact |
| cross-version | the toy fit and the G-CAL1 Merton fit (after G4, B4's file) recover the planted parameters to rtol 1e-8 on **both** venvs; no test pins `nfev`, `njev` or `status` | rtol 1e-8 |
| SEs (CH6) | `standard_errors` on a fixed J and residual vector from `_p7_oracle.calib` equals the oracle classical / HC0 / HC1 covariances; at-bound parameter → SE NaN + `at_bound`; zero column → NaN + `unidentified`; n ≤ p → NaN + note; `loss="soft_l1"` → NaN + note; `se="auto"` picks HC0 for "vega", classical for "unit" / "spread" | rtol 1e-12 |
| identifiability (CH7) | cond, cond_n, singular values, weakest direction, corr on fixed Jacobians equal the oracle; flags fire exactly by the thresholds (constructed J with cond_n 1e3, corr 0.995, rel SE 2) | rtol 1e-10; exact flags |
| warm start / PIT (CH5) | a prior with later `asof` raises naming `warm_start`; a different `model_id` or names raises; the warm start is start #0 and reproduces the prior parameters on the same data (≤ 3 iterations recorded, soft) | exact |
| failures (CH9) | all starts failing (model raising inside) → NaN params, `all_starts_failed`, messages kept, no raise; `max_nfev=2` → `success=False`, best point kept, warning; a non-finite residual never reaches `least_squares` (spy) | exact |
| result (CH10) | arrays read-only; every `measures` label validates; RMSE recomputed from `residuals` (and weighted from `weight`); `to_record` → `from_record` round trip; `snapshot_hash` equal for identical snapshots and different after one quote changes; `model_surface` nodes labelled `"Q-model:<id>"` | exact / rtol 1e-12 |
| `model_chain` | same seed → bit-identical bid / ask; `seed=None` replays from `diagnostics["seed"]`; F unset; with an oracle pricer the noise-free mid equals the oracle price | exact / rtol 1e-15 |
| performance (`performance`) | the toy fit (5 starts) < 1 s | generous guard |

---

## 4. `dlab.models.heston` extensions (B3; gates G3a, G3)
Sources: SPEC_heston_pq_box_rates §1.1, §1.3, §3.1 (Eq. 27, Feller), §3.3–§3.5, §3.8, §5 (HestonParams), §6 A5, §7 C2–C4, §9
Groups 1–2; SPEC_DERIVATIVES_LAB §3.8, §6.7; SPEC_variance_swaps §3.7, §6.6 (CIR law consumer); catalog HP.C02 gaps, HP.C04,
HP.C05, HP.C08, HP.C12, HP.C15 gap, HP.C16; plan §2.2 (`heston.py [X P1/P7]`), §4 Phase 7 bullet 2; conventions §5, §7,
§10 (V2, V3); ERRATA HP-01, HP-02, HP-03, HP-04, HP-11, HP-13, HP-16, HP-17, HP-18, HP-22, HP-24, HP-25, HP-26, HP-27,
HP-28, MS-02, MS-08, MS-19, DO-01, GV-02, VS-08, HP-31 (§0.4). Append-only: no existing function, constant or private
kernel changes (HE2).

**Gate G3a (consumed by B4, B6, B9):** `HestonParams`, `HestonPParams`, `FellerWarning`, `PARAM_NAMES`, `HestonNodes`,
`select_nodes`, `price_grid` (correct and R1; caching may still be per call), `integrated_variance_laplace / mean / var`,
`expected_sqrt_integrated_variance`, `large_maturity_atm_vol`. **G3:** CF-cache counts, `four_way_vega`,
`simulate_paths`, `price_mc_cv`, performance.

### 4.1 API (appended to `models/heston.py`)
```python
PARAM_NAMES = ("kappa", "theta", "xi", "rho", "v0")
class FellerWarning(UserWarning): ...

@dataclass(frozen=True, kw_only=True)
class HestonParams:
    kappa: float; theta: float; xi: float; rho: float; v0: float
    MEASURE: ClassVar[str] = "Q-model:heston"
    feller_margin: float (property); feller_ok: bool (property); kappa_minus_rho_xi: float (property)
    def as_kwargs(self) -> dict; def replace(self, **changes) -> "HestonParams"
    def to_array(self) -> np.ndarray; @classmethod def from_array(cls, x) -> "HestonParams"
    def to_p(self, lam: float, *, provenance: str = "given") -> "HestonPParams"
    @classmethod def from_p(cls, p: "HestonPParams") -> "HestonParams"

@dataclass(frozen=True, kw_only=True)
class HestonPParams:                        # measure "P"; kappa, theta are P values; lam the vol risk premium
    kappa: float; theta: float; xi: float; rho: float; v0: float; lam: float; provenance: str
    MEASURE: ClassVar[str] = "P"

@dataclass(frozen=True, kw_only=True, eq=False)
class HestonNodes:                          # frozen quadrature node sets, one per maturity
    taus: np.ndarray; u: tuple[np.ndarray, ...]; w: tuple[np.ndarray, ...]
    quad_tol: float; selected_at: Mapping[str, Any]; diagnostics: Mapping[str, Any]

def select_nodes(S, K, T, r, q=0.0, *, params, v0=None, quad_tol=1e-12, max_nodes=2**18, margin=1.5) -> HestonNodes
def price_grid(S, K, T, r, q=0.0, right="call", *, params, v0=None, greeks=False, quad_tol=1e-12,
               max_nodes=2**18, nodes=None, return_nodes=False) -> PricingResult
#   S, K, T, r, q, right (str or array of "call"/"put"), v0 (override of params.v0) broadcast (R1); T groups share CF
#   tables (HE3, HE4); greeks=True: delta (analytic e^{-qT} P1 / -e^{-qT}(1 - P1)), gamma (S bump, tables reused),
#   vega (dV/dsqrt(v0)), theta (dV/dt per calendar year), rho (q fixed, analytic), epsilon (analytic) + extras dv0,
#   dtheta, dxi, drho, dkappa, d_sqrt_theta, parallel_var, parallel_vol, rho_b; diagnostics: engine, quad_converged
#   (per cell), quad_error_estimate (per cell), nan_cells, n_cf_table_passes, nodes (when return_nodes), feller flags,
#   sensitivity_units, warnings
@dataclass(frozen=True, kw_only=True, eq=False)
class FourWayVega:
    price; delta; vega; dv0; dtheta; d_sqrt_theta; drho; dxi; dkappa; parallel_var; parallel_vol
    epsilon; rho_r; rho_b; theta; bs_vega_at_model_iv            # R1 broadcast; bs_vega_at_model_iv None unless requested
    units: Mapping[str, str]; vega_kinds: Mapping[str, str]       # e.g. vega "sqrt_v0", bs_vega_at_model_iv "sigma"
    measure: str; model_id: str; diagnostics: Mapping[str, Any]
def four_way_vega(S, K, T, r, q=0.0, right="call", *, params, nodes=None, include_bs_vega=False,
                  quad_tol=1e-12) -> FourWayVega
def large_maturity_atm_vol(params, *, return_info=False) -> float | tuple[float, dict]
def integrated_variance_laplace(s, T, *, kappa, theta, xi, v0)                     # R1; E exp(-s int_0^T v)
def integrated_variance_mean(T, *, kappa, theta, v0)                               # R1; E int_0^T v
def integrated_variance_var(T, *, kappa, theta, xi, v0)                            # R1; Var int_0^T v (any v0)
def expected_sqrt_integrated_variance(T, *, kappa, theta, xi, v0, epsabs=1e-15, epsrel=1e-12)   # R1; E sqrt(X), X = int v / T

@dataclass(frozen=True, kw_only=True, eq=False)
class HestonPaths:
    t: np.ndarray; S: np.ndarray | None; v: np.ndarray | None      # (n_paths, n_steps + 1) when return_paths
    S_T: np.ndarray; v_T: np.ndarray; int_v: np.ndarray; int_sqrt_v_dW: np.ndarray   # (n_paths,)
    mu: float; r: float | None; q: float | None; params: HestonParams | HestonPParams
    measure: str; scheme: str; seed_info: Mapping[str, Any]; diagnostics: Mapping[str, Any]
def simulate_paths(S0, T, n_steps, n_paths, *, params, mu, measure="P", r=None, q=None, lam=None, antithetic=False,
                   return_paths=True, seed=DEFAULT_SEED, batch_size=None) -> HestonPaths
def price_mc_cv(S, K, T, r, q=0.0, right="call", *, params, n_paths=50_000, n_steps=64, estimator="conditional_cv",
                step_bias=False, seed=DEFAULT_SEED) -> PricingResult              # [X]; R1 over K
```
Rules: HE1–HE10. `price_grid` validation follows `heston.price` (S ≥ 0, K > 0, T ≥ 0; NaN cells propagate; ±inf
raises naming the argument); T ≤ 1e-12 cells return the payoff with R2 gamma; ξ = 0 cells use the existing BS branch;
NaN-above-threshold per cell with `diagnostics["nan_cells"]`. `four_way_vega` uses `price_grid` on frozen nodes (selected
once for the call) and reports `diagnostics["method"] = {"dv0": "analytic_cf", "dtheta": "analytic_cf", "dkappa": "fd",
...}` with the steps used. `large_maturity_atm_vol` uses `scipy.optimize.minimize_scalar(method="bounded")` on [0, 1]
with `xatol=1e-14`. The integrated-variance kernels evaluate `quad` on [0, 1] and [1, ∞) in u (two pieces, both inside
`np.errstate`), return NaN plus a warning on an `IntegrationWarning` (captured), and short-circuit ξ = 0.

### 4.2 Acceptance (tests/heston/: test_heston_params.py, test_price_grid.py, test_price_grid_identities.py, test_cf_cache.py, test_four_way_vega.py, test_forde_jacquier.py, test_integrated_variance.py, test_heston_paths.py, test_heston_mc_cv.py, test_heston_battery.py, test_heston_perf.py, test_heston_input_policy.py)

| test | golden / check | tolerance |
|---|---|---|
| HestonParams (HE1) | each invalid / inf / NaN / bool field raises naming it; κ 2, θ .04, ξ .4 (margin −2.8e-17) is `feller_ok`; κ 1.5, θ .06, ξ .8 gives margin −0.46, `feller_ok` False, no exception or warning; `heston.price(**p.as_kwargs())` is bit-identical to the explicit call; hashable; `to_p` / `from_p` round trip and κθ invariant (G-Eq27: κ_P 3, θ_P .03, λ −1 → κ* 2, θ* .045); Feller margin identical under P and Q | exact / bitwise / rtol 1e-14 |
| G-HE1 price_grid vs heston.price | per cell on the legacy stress lattice (τ 1h / 1d / 7d / .25 / 1 / 5, K = 0.01S … 3S, κ − ρξ < 0 included) at the same `quad_tol` | 2e-12·(S e^{−qT} + K e^{−rT}) |
| G-HE2 price_grid vs Lewis oracle | `_p7_oracle.heston.lewis` on a 5 τ × 13 K × 3 v0 grid (calls and puts in one call) | 1e-11·S |
| G-HE3 identities (invariant) | homogeneity V(S_i, K) = (S_i/S₀)·V(S₀, K·S₀/S_i) on a 241-spot grid (measured 1.26e-13); τ-scaling V(τ, r, q; κ, θ, ξ, ρ, v0) = V(cτ, r/c, q/c; κ/c, θ/c, ξ/c, ρ, v0/c) at c ∈ {0.25, 4, 12} (G-V2 values 22.2082270216 / 6.8328269046 / 0.4393639827 at K 80 / 100 / 120); put-call parity | 1e-11·(S e^{−qT} + K e^{−rT}) |
| R1 / NaN | 0-d → float; (1,) → (1,); (n,) and 2-D broadcasts of S, K, T, v0 and right; a NaN cell does not contaminate others | exact |
| G-HE4 CF cache (HE4) | a monkeypatched counter on `heston._log_cf_x` (B3's own private kernel): one table pass per (T, parameter set) for a 50-strike × 41-spot × 3-v0 call; no table pass for the S / r / q / v0 bumps of `greeks=True`; with nodes given, results bitwise equal to the same call twice (cache hit = miss) | exact counts / bitwise |
| G-HE5 four-way vega, ξ = 0 (G-V1) | S 100, K 110, T 1, r .03, q 0, κ 1.5, θ .05, v0 .03: price 5.258500920139, dV/dv0 50.550536867020, dV/dθ 47.053722444961, parallel_var 97.604259311982, vega 17.511219640713, d_sqrt_theta 21.043064396268, parallel_vol 38.554284036981, dV/dκ 0.383627771408, dV/dρ 0 | rtol 1e-6 |
| G-HE6 four-way vega, ξ > 0 (G-V3) | S 100, K 80 / 100 / 120, T .75, r .04, q .015, κ 2, θ .04, ξ .5, ρ −.7, v0 .03: dv0 [17.3256181, 44.62131987, 16.34236791], dθ [13.87277584, 45.4569472, 18.31474414], dξ [0.6735585, −1.57528167, −0.92252641], dρ [−0.5533418, 0.15697313, 1.59105235], dκ [−0.03170626, 0.29211281, 0.14668483], vega = 2√v0·dv0, parallel_var = a joint (v0, θ) bump; values recomputed by the oracle FD in the test | rtol 2e-6 (vs oracle FD); rtol 1e-6 (joint bump) |
| G-HE7 exact identities | ε = −τSΔ, ρ_r = τ(SΔ − V), ρ_r + ε = −τV (analytic); Euler identity −τΘ = r ρ_r + q ε + κ∂_κ + θ∂_θ + ξ∂_ξ + v0∂_{v0} (LHS [2.42192134, 3.99734906, 1.22766475]) | rtol 1e-12; atol 1e-5 |
| G-HE8 labels / units | every `FourWayVega` field has a unit text; `vega_kinds` present; `bs_vega_at_model_iv` (G-V5: 14.5051422306 / 33.4871359988 / 13.5987396771 at the G-HE6 point) only when requested | rtol 1e-9 |
| G-HE9 Forde-Jacquier (MS-02) | σ_∞ 0.1932398480 (κ 2, θ = v0 .04, ξ .4, ρ −.7) and 0.2289164388 (κ 1.5, θ .06, ξ .8, ρ −.5, v0 .03) and 0.1999843793 (ξ .1, ρ 0) vs the oracle closed form; forward-ATM IV (S = K = 100, r = q = 0) via `price_grid` + `implied_vol` at T 1 / 5 / 10 / 30 / 60 / 120 = 0.1861284491 / 0.1888156323 / 0.1906522268 / 0.1922799793 / 0.1927467973 / 0.1929899720; \|IV(60) − σ_∞\| < 1e-3 and \|IV(60) − √θ\| > 5e-3; log-log slope of \|IV − σ_∞\| over T 30..120 ∈ [−1.1, −0.85] (measured −0.971 / −0.952); a quadratic-in-1/T extrapolation of IV² over T 10..120 within 1e-5 (MS-02 set; measured −1.55e-6) and 1e-4 (Feller-violating; −4.7e-5) of σ_∞; σ_∞ independent of v0; κ − ρξ ≤ 0 → NaN + reason | rtol 1e-9; atol 1e-9; bands as stated |
| G-HE10 CIR law (HE8) | Laplace vs the oracle (naive form where it is stable) at s ∈ {0.1, 1, 10, 100}; mean = θT + (v0 − θ)(1 − e^{−κT})/κ; Var 6.092101976231e-4 (v0 = θ) and 1.0495534257879e-3 (v0 .09); E√X·100 = 19.940964200 / 19.162189953 / 17.507636595 / 15.891340768 (ξ .1 / .4 / .8 / 1.2, κ 2, θ = v0 .04, T 1); ξ = 0 → √E X exactly; no warning at ξ .05 under `-W error` | rtol 1e-12 (moments); rtol 1e-9 (E√X) |
| G-HE11 paths (HE9) | E[∫v] within z_B of the closed form; Var(∫v) within z_B·SE + 1% Euler-bias budget of 6.0921e-4 (κ 2, θ = v0 .04, ξ .4, T 1, 400 steps; measured MC 6.127e-4); bitwise seed replay; `seed=None` replays; Q label with \|μ − (r − q)\| > 1e-15·max(1, \|r − q\|) raises naming `mu`; Q params under `"P"` without `lam` raise naming `lam`; `lam=0` explicit accepted; Feller-violating set warns "biased" and runs without NaN | z_B(m, .01); bitwise |
| G-HE12 MC estimators (HE10; G-MC1) | 50k paths, 64 steps, ATM T 1, r 3%, seed 7: Feller-boundary set (κ 2, θ = v0 .04, ξ .4, ρ −.7) VR ≥ 2× (cv_terminal), ≥ 2× (conditional), ≥ 10× (conditional_cv) (measured 3.8 / 3.7 / 23.5); Feller-violated (κ 1, ξ .8): ≥ 1.5×, ≥ 5×, ≥ 20× (measured 2.4 / 10.9 / 47.9); Feller-satisfied, n_steps ≥ 32: every estimator within 4 SE of the CF (no absolute slack) | as stated |
| G-HE13 Euler bias trend (`slow`; HP-31) | conditional_cv, 100k paths, Feller-violated set: bias(n)/bias(2n) ∈ [1.5, 3.5] for n = 16, 32, 64 (measured 2.37 / 2.32 / 2.49) and bias decreasing to ≈ +0.033 at 128 steps | as stated |
| G-HE14 battery carry-overs | ρ = 0 smile symmetry (κ 2, θ = v0 .01, ξ .4, T .5; k .05 / .1 / .2: 0.094967665221 / 0.108150222482 / 0.133368832302); negative control: the oracle's original paper CF gives NaN or deviates > 1e-3 at ≥ 50 of 300 τ ∈ [0.1, 15] on the three stress sets (measured 193 / 258 / 137 NaN) while `price_grid` matches the stable oracle; HP-04 short-τ skew ρξ/(4√v0) within 1% at τ ≤ .05 (−0.4367 / −0.4328 vs −0.4375); ∂V/∂θ* > 0 with converged quadrature on a grid | 1e-10; 1e-11·S; 1%; sign |
| HE2 frozen engines | `heston.price` / `price_mc` signatures equal the §0.6 text (inspect); `pricing/test_heston_quadrature.py`, `tests/test_models_and_statarb.py` Heston tests and the Phase 4 Heston anchors (T1 13.8086%, F2 6.7993) unchanged | exact |
| performance (`performance`) | 241 spots × 1 strike × 1 τ < 50 ms (scalar loop 360 ms measured); the same with `greeks=True` < 0.3 s; one 5-slice × 8-strike calibration residual ≤ 5 `price_grid` calls (spy) | generous guard |

