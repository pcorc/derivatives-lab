# CHANGELOG — derivatives-lab

## 2026-11-23 — Spec integration, plan Phase 2: Greeks & data substrate, v0.3.0 (branch `spec-integration/phase-2`)

Phase 2 adds the Greeks layer (`dlab.greeks`: closed-form BSM to third order, a model-agnostic numerical engine,
the display layer) and the data substrate (`dlab.core.daycount`, `dlab.core.curves`, `dlab.data`), and applies
the owner's Phase 1 review decisions to every pricer. The work ran in four rounds:

1. **Foundation**, tests first: the `core.result` schema, `_util.arrays` (R1), `_util.rng` (R3) and D-inf in
   `_util.validate`.
2. **Build.** Seven builders, tests first: engines A1 (approximations, binomial, FDM) and A2 (Monte Carlo,
   Merton, Heston, `dlab.price`, `Market`, `Option`), `greeks.bsm`, `greeks.units`, `core.daycount` /
   `core.curves`, `dlab.data`, then `greeks.numerical` on top. An integration step added an independent
   cross-engine contract test written from the contract text (1160 cases) and fixed two integration defects.
3. **Independent review.** Three reviewers with their own oracles: `greeks.bsm` (60-digit mpmath, 320 cells,
   worst error 8e−14; parity with a Phase 1 copy); engines + `greeks.numerical` (1642 cases against Phase 1, no
   unexplained regression, Monte Carlo bit-identical for the same seed); the substrate. Findings: 5 major (bsm
   M1, engines E1–E3, substrate M1) and 23 minor.
4. **Fix round.** Every code finding was addressed, each code change with a failing regression test first. The
   documentation findings (bsm m4, engines E6, substrate m12) are closed by this entry and `docs/conventions.md`.

Traceability rows TR-P2-01 to TR-P2-22 are in `docs/TRACEABILITY.md`.

**Suite:** 4494 passed, 7 skipped, identical on numpy 2.5.5 / scipy 1.18.1 and on the floor numpy 1.26.4 /
scipy 1.11.4, both with `-W error::RuntimeWarning` (Phase 1 exited with 1115 passed, 1 skipped). The skips are
catalog #15 (plan Phase 7) and six pandas round trips in `data/test_io.py`: pandas is in neither venv, and those
tests pass in a scratch venv with pandas 3.1.1. `tools/trace_check.py` checks 50 rows.

### Owner decisions (2026-11-23, Phase 1 review) and lead defaults
- **R1 return shapes (numpy rule).** All numeric inputs 0-d → price, stderr, every numeric Greek field and the
  per-cell extras are Python `float`; any input with ndim ≥ 1 → `ndarray`s of the broadcast shape (shape (1,)
  stays (1,)). One implementation, `dlab._util.arrays.finalize`; every module-local `_maybe_scalar` is gone.
- **R2 Dirac gamma.** Γ is NaN plus a `diagnostics["warnings"]` entry where it is a Dirac mass (was 0 plus a
  warning).
- **R3 default seed.** Every stochastic function defaults to `seed=DEFAULT_SEED` (0); an explicit `seed=None`
  draws OS entropy and records it so the run replays.
- **Execution.** The remaining phases run back to back, with a local commit after each phase (no push).
- **Lead defaults, reported for confirmation:** D-inf (±inf in any numeric input raises ValueError naming the
  argument; NaN still propagates) and D-measure (every pricer sets `PricingResult.measure` and `.model_id`).

### Added
- **`dlab.greeks.bsm`** — `price`, `greeks`, `black76`, `d1`, `d2`, `ORDER_FIELDS`: the single owner of the
  closed-form generalized-BSM math (`black_scholes.price` delegates to it). Order 1: Δ Γ vega θ ρ ε plus
  `extras["rho_b"]`; order 2 adds vanna, volga, charm, veta; order 3 adds speed, zomma, color, ultima (GV-16
  form). Every σ → 0, T → 0 and S = 0 limit is in a documented table; `right` may be an array of strings.
- **`dlab.models.black_scholes`** — `black76_price(F, K, T, r, sigma, right, greeks, *, higher_order)` (Δ, Γ
  d/dF; θ at fixed F; ρ = −TV, MS-15) and `price(..., *, higher_order=False)`; `higher_order=True` requires
  `greeks=True` (ValueError otherwise).
- **`dlab.greeks.numerical`** — `numerical_greeks(model, S, K, T, r, sigma, q, right, *, style, names, bumps,
  seed, model_kwargs, vega_kind)`, `BumpConfig`, `MODELS`, `DEFAULT_NAMES`: central-difference Greeks (any of the
  14 fields) for every dlab pricer or a callable. Weights come from the offsets actually taken; MS-27 time step;
  4-point mixed stencils; optional Richardson; Monte Carlo with common random numbers and 20-batch standard
  errors (`extras["stderr"]`); Heston's σ slot is √v0 (`vega_kind="sqrt_v0"`); degenerate cells checked and NaN.
- **`dlab.greeks.units`** — `ConventionSet`, `DisplayGreeks`, `HedgeFlow`, `to_display`, `from_display`,
  `hedge_flow`, `delta_dollars`, `gamma_pnl_1pct`, `cash_gamma_1pct`, `display_units` and the key vocabularies.
  The only place display scaling happens; every value carries a unit string; the infographic numbers (50, ±50,
  0.52, 52, 15, ±15, −8, +51, −49, combined +58; raw vega 15) reproduce by both routes; the "0.15 trap" is
  refused structurally.
- **`dlab.core.result`** — `GreekVector` keyword-only fields `epsilon`, `vanna`, `volga`, `charm`, `veta`,
  `speed`, `zomma`, `color`, `ultima`, `vega_kind`; `PricingResult.measure` (default "Q") and `.model_id`;
  `validate_measure`, `FIRST_ORDER`, `HIGHER_ORDER`, `GREEK_FIELDS`, `GREEK_UNITS`, `VEGA_KINDS`,
  `MEASURE_LABELS`, `MEASURE_PREFIXES`. Old constructions work unchanged.
- **`dlab._util`** — `arrays` (`all_scalar`, `as_float_array`, `to_output`, `finalize`), `rng` (`DEFAULT_SEED`,
  `make_rng`), `validate.check_finite_or_nan` and `check_lognormal_inputs(..., *, r=, q=)`.
- **`dlab.core.daycount`** — `year_fraction` (ACT/365F or ACT/360, time of day kept), `at_time`,
  `busdays_between` (explicit holiday list), `session_year_fraction`, `total_variance_match` (GV-15),
  `to_datetime64`, `parse_iso_utc`. Ticket B 2026-05-19 → 2027-05-21 gives τ = 367/365 = 1.0055 (DO-11).
- **`dlab.core.curves`** — `DiscountCurve` (flat or from pillar DFs / zero rates; log-linear DF; `df`, `zero`,
  `fwd_df`, `forward_rate`, `instantaneous_forward`; negative rates warn with `NegativeForwardWarning`, never
  raise), `rate_to_df` / `df_to_rate` / `convert_rate` (continuous, simple ACT/360 and ACT/365, annual,
  semiannual/BEY), `VarianceSpec` (flat, piecewise, callable, bond-vol V², T_eff given), `DividendSchedule` (PV,
  escrowed spot, equivalent yield), `VarianceIntegrationWarning`.
- **`dlab.data`** — `schemas` (`OptionChainSnapshot` with `parity_forward`, `filter_quotes`,
  `parity_residuals`, `with_parity_forward`, `subset`; `ParityForwardFit`, `QuoteFilterResult`, `PriceSeries`,
  `ReturnSeries`, `RVSeries`, `BookRow`), `synthetic` (`bs_chain`; `gbm_paths` with an explicit physical drift
  μ), `io` (lazy pandas adapters for chains, series and books). A synthetic chain recovers F and DF to 2.2e−16 /
  3.3e−16 relative (target 1e−10).
- `monte_carlo.price(..., cv_beta=None)` (appended keyword) fixes the control-variate coefficient;
  `diagnostics["cv_beta_source"]` records "in_sample" or "fixed".
- Exports: `dlab.greeks` and `dlab.data` in the facade; `dlab.core` re-exports the result constants, `daycount`,
  `curves` and their main names.
- 3385 more test cases (1116 → 4501): `tests/greeks/`, `tests/core/`, `tests/data/`,
  `pricing/test_p2_engines_a1.py`, `pricing/test_p2_engines_a2.py`, `pricing/test_p2_fix_engines.py` and
  `infra/` (`test_result_schema`, `test_arrays`, `test_rng`, `test_validate_inf`, the cross-engine
  `test_p2_contract`).

### Changed behaviour (may change results or raise where v0.2.0 did not)

**R1 return shapes** (every pricer, `dlab.price`, `greeks.*`).
- `black_scholes.price` returns a Python float for all-scalar input (v0.2.0: a 0-d array); `d1` / `d2` return
  float (v0.2.0: `numpy.float64`).
- A one-element strike gives shape (1,) in binomial, FDM, BAW/BjS, MC, Merton, Heston and
  `geometric_asian_closed_form` (v0.2.0: a float, e.g. MC at S = K = 100, T = 1, r = 5%, σ = 20%, 2000 paths,
  seed = 1: 10.404519389669648); (1, 1) stays (1, 1).
- 2-D strikes work in MC, Merton and Heston (v0.2.0: a broadcast error or IndexError).
- BAW/BjS `exercise_boundary` / `boundary_solver` / `status` take the price's shape (array mode: str dtype
  instead of object); Heston `quad_error_estimate_by_strike` is a float for a scalar strike. `dlab.price`
  applies the rule for all eight models.

**R2 Dirac gamma: 0 → NaN plus a warning.**
- T = 0 at S = K with σ > 0, every engine: `black_scholes.price(100, 100, 0, .05, .25, .02, greeks=True)` Γ
  0 → NaN; Heston, MC and Merton at strikes [90, 100, 110]: [0, 0, 0] → [0, NaN, 0] (MC's Γ SE NaN there). 600
  of the 95,040 cells of the BS regression grid change.
- Also σ = 0 at a forward kink (BS and the engines that delegate to it), BAW/BjS deterministic kinks where the
  one-sided deltas differ (e.g. put S = K = 100, T = 0.5, r = 3%, q = 1%) and binomial/FDM American σ = 0
  exercise ties. Smooth cells keep Γ = 0 with no warning: European σ = 0 at S = K with r ≠ q, and the American
  σ = 0, T = 0, S = K cell where waiting is strictly better (w(r − q) > 0).
- Merton series at σ = 0 where the no-jump leg (k = 0, weight P'_0 = e^{−λ'T}) sits exactly at its forward
  kink (λ = 0.5, μ_J = −0.02, δ = 0.2 so m = 1, r = q = 3%, T = 1, K = [90, 100, 110]): Γ [0.005874, 0.007024,
  0.006644] → [0.005874, NaN, 0.006644] and vega [0, 0, 0] → [0, 23.4819, 0], the one-sided limit v0.2.0
  dropped (σ = 1e−9 gives 23.4819).
- binomial/FDM European degenerate cells pass the `black_scholes` warnings through.

**American σ = 0 / T = 0 kinks** (binomial and FDM; review E3, E6).
- T = 0, σ = 0, S = K with w(r − q) ≤ 0 is an exercise kink: Δ 0 → ±0.5 (half convention) and Γ 0 → NaN,
  matching BAW/BjS (put, r = 5%, q = 2%: Δ 0 → −0.5).
- σ = 0, T > 0 at the zero-value forward kink with the optimum at expiry (or r = q ≤ 0 at S = K): American =
  European to first order, so the Greeks are the BSM σ → 0+ limits. Call S = K = 100, T = 0.5, r = q = 0: vega
  0 → 28.2095 (= S e^{−qT}√T φ(0)), ρ 0 → 25, Δ 0 → 0.5, Γ 0 → NaN. With r = q > 0 at S = K there is no
  closed-form limit: vega and ρ 0 → NaN with a warning.
- At ties between exercise dates and at the dead-side kink the lattices keep one-sided Δ, θ, ρ where BAW/BjS
  report half values (documented inconsistency).

**D-inf and input validation.**
- ±inf in S, K, T, σ, r, q, a model parameter (Merton λ, μ_J, δ; Heston κ, θ, ξ, ρ, v0) or a `Market` / `Option`
  field raises ValueError "<argument> must be finite or NaN (...)"; −inf gives this message instead of the
  domain message. v0.2.0: BS S = +inf → NaN with a RuntimeWarning, K = +inf → inf; binomial S = +inf → 0.0;
  FDM → OverflowError; Merton r = +inf → a plausible-looking 100.0; BAW/BjS → NaN with status
  `nonfinite_input`; `Option(strike=inf)` accepted; `Market(spot=inf).forward(1.0)` → inf; `dlab.implied_vol`
  with S or K = +inf → NaN; `diagnostics.rational_bounds_report` with S or T = +inf → a report, no error.
- `None` or non-numeric input raises ValueError naming the argument (v0.2.0: numpy's own error, a TypeError, or a
  silent NaN in binomial/FDM and `merton.price(K=None)`).
- Counts (n_paths, n_fixings, n_steps, n_nodes, max_nodes, steps, n_space, n_time) must be integers (v0.2.0:
  `merton.price_mc(n_paths=2.5)` silently ran 2 paths; `heston.price_mc(n_steps=0)` raised ZeroDivisionError).
  "n_paths must be >= 2 for a standard error" is now "n_paths must be an integer >= 2, got ...".
- `heston.price_mc`: a NaN input returns NaN with `diagnostics["error"] = "NaN input"` (a NaN ρ used to raise);
  T = 0 returns the exact payoff with SE 0 (S = K: 4.3e−14 → 0; E8).
- `greeks=` / `higher_order=` in `black_scholes` and `greeks.bsm` must be bools (`greeks="no"` was truthy);
  `np.bool_` is accepted.

**R3 default seed.** `monte_carlo.price`, `asian_price`, `merton.price_mc`, `heston.price_mc` and `dlab.price`
default to `seed=0`. At S = K = 100, T = 1, r = 5%, σ = 20%, 2000 paths, a call without a seed gave a different
price each time (10.5062, 10.4324) and now gives 10.403202946307767. `diagnostics["seed"]` / `["seed_drawn"]`
are set on every branch; `seed=None` records the drawn entropy (replay with `seed=diagnostics["seed"]`); a
Generator is recorded as "generator"; bool, negative, float, string and 0-d-array seeds raise (v0.2.0: a
TypeError, or silently accepted).

**D-measure** (v0.2.0: "Q" / None everywhere). `measure` "Q" with `model_id` `black_scholes`, `black76`,
`binomial:crr` / `binomial:lr`, `finite_difference:<scheme>`, `monte_carlo`, `monte_carlo:asian`, `baw`, `bjs`;
"Q-model:merton" with `merton` / `merton_mc`; "Q-model:heston" with `heston` / `heston_mc`. Heston
`GreekVector.vega_kind` "sigma" → "sqrt_v0". `diagnostics["model"]`, `["measure"]`, `["vega_kind"]` stay.

**Black-Scholes (math now in `greeks.bsm`).**
- `greeks=True` also fills `epsilon` and `extras["rho_b"] = −TV` (v0.2.0: None and {}); the other engines
  (including their branches that delegate to `black_scholes`) keep the five first-order fields, with ε None and
  no `rho_b`. New diagnostics `greeks_order` and `n_overflow`.
- **Forward-kink band (review M1).** At σ = 0 the side comes from an accurately formed x = ln(S/K) + bT, and
  |x| ≤ 16 eps (|ln S/K| + |bT|) is the kink (half convention, Γ NaN, warning). v0.2.0 let rounding noise
  decide: S = 100, K = 100 e^{0.04}, T = 1, r = 5%, q = 1% gave call Δ 0 → now 0.495025, Γ 0 → NaN, vega
  0 → 39.4973; put Δ −0.990050 → −0.495025, θ 3.9602 → 1.9801, ρ −99.005 → −49.502. Over 4000 random
  K = S e^{bT}, wrong-side cells 690 → 0. Phase 1 numbers: no change on a 200k-cell normal grid; on 12,000
  at-the-forward cells 10,311 change Δ/θ/ρ (10,182 side → kink, 6 kink → exact side, 123 flipped to the exact
  side); prices unchanged.
- **Stable d1 = x/v + v/2 (review m2):** last-bit changes only (≤ 4.4 eps × the natural scale; 50–76% of cells
  bit-identical; same accuracy against mpmath). Huge σ has the right limits: σ = 1e160 call 4.877 → 100
  (S e^{−qT}), put −0.0 → 95.12 (K e^{−rT}); σ = 1e100 ultima NaN with a RuntimeWarning → 0.
- **Float range (review m3):** S/K underflowing to 0 gives the S → 0 limits (was NaN with RuntimeWarnings);
  `d1(5e−324, 100, ...)` = −3744.9 (was −inf; S = 0 still −inf). A value beyond the float range is NaN, never
  ±inf, with a warning and a count in `diagnostics["n_overflow"]` (always present), so warnings can appear with
  `greeks=False` (r = −800 put: inf → NaN); cells where e^{−rT} or e^{−qT} overflows are left out of the limit
  counts (`n_zero_vol_limit`, `n_expiry_limit`, ...).
- `right=[]` with empty inputs returns shape (0,).

**FDM default grid sized in σ√T** (`n_space=None`, `n_time=None`; were 401 and 200).
- With w = σ√T: dx ≤ w/(20√max(1, |ν|T/w)) and Péclet ≤ 1, drift Courant ≤ 1 near the forward, explicit
  stability; at least 401 × 200; caps 20001 nodes, 20000 steps, n_space × strikes ≤ 2e5 and 4e7 node-steps per
  solve. Integer arguments reproduce the v0.2.0 grid; typical single Crank-Nicolson strikes keep 401 × 200 and
  their numbers; short-dated chains get larger grids (41-strike 1-day chain from 80 to 120: 401 → 1827 nodes,
  0.06 → 0.41 s, 0.33 → 1.9 s with Greeks). New diagnostics `n_space_auto`, `n_time_auto`, `courant`.
- 1 day, σ = 10%, r = 5%, K = 50/100/200: ATM 0.20218 (−6.3%, no diagnostic) → 0.215655 (−3.1e−4) on
  5419 × 200; the old grid now warns.
- Single strike S = K = 100, T = 1, r = 5%: the NaN band σ ∈ (1e−6, 4e−4] shrinks to (1e−6, ≈8.3e−6] (σ = 1e−4:
  error 1.8e−9). Strike at the forward: σ = 1e−3 NaN → 0.0399 (+1e−4); σ ≤ 4e−4 NaN with an error naming the
  grid needed.
- **Implicit / explicit (review E1):** n_time is sized so the first-order time error at the at-the-forward strike
  is ≤ 5e−4 of its price, and a strike whose estimated error exceeds 1e−3 is warned with the n_time needed.
  Forward strike, T = 1, r = 5% (Phase 2 draft → now): implicit σ = 0.5% +7.5% → +2.5e−3 (warned at the cap),
  1% +5.3% → +6.0e−4, 2% +1.4% → +4.5e−4; explicit 0.5% −1.2% → −2.5e−3 (warned), 1% −0.6% → −6.2e−4,
  2% → −5.5e−4. Ordinary chains can now warn (implicit σ = 20%, K = 165: +2.75% on the default grid, +3.1% on
  v0.2.0's 401 × 200 with no warning; the warning estimates 2.6% and names n_time ≥ 12115).
  Crank-Nicolson is unchanged.
- **Explicit default n_time:** v0.2.0 raised "explicit scheme unstable ... n_time >= 1601"; it is now sized
  (S = K = 100, T = 1, r = 5%, σ = 20%: 10.45067 on 401 × 1604), always for the Greek legs too, so the price no
  longer depends on `greeks=` (draft at S = K = 100, T = 0.5, r = 3%, q = 1%: 6.090271764974372 without Greeks
  vs 6.090149738297866 with; now the latter both ways).
- New accuracy gate (iii): strikes near the forward are NaN plus an error when the drift Courant number exceeds 3
  (also on caller-chosen grids). New `diagnostics["warnings"]`: under-resolved grid, 1 < Courant ≤ 3, time error.
- **Runtime (review E2):** gates decided before the solve, no Greek legs on an all-NaN base, a subnormal-free
  solve (LAPACK dgttrf/dgttrs with a constant offset; rounding-level differences). About 0.6 s per solve at the
  budget, up to five solves with Greeks (v0.2.0: always 401 × 200). Draft → now: σ = 1e−3 at the forward with
  Greeks 35 s → 3.0 s; σ = 4e−4 (NaN) 77.5 s → ~1 ms; 50-strike low-vol chain with Greeks 14.6 s → 3.2 s.

**Substrate** (new modules; "was" is the reviewed draft).
- `bs_chain` sorts expiries together with their strike sets (M1; the draft quoted τ = 0.5 at K = 90 for
  `taus=[1.0, 0.5]`, `strikes=[[90], [100, 110]]`) and records `{source, seed, seed_drawn, noise,
  random_draws}` in the snapshot's new keyword-only `diagnostics`, so `seed=None` with noise replays (m4; `io`
  keeps it in `df.attrs`).
- One UTC parser, `daycount.parse_iso_utc` (m5): `daycount` converts `Z` / ±HH:MM strings to UTC (was: raised);
  `schemas` rejects odd separators such as '2026-01-02X16:00' (was: read as a date).
- `year_fraction` rejects coarse dates element by element, e.g. `['2026', '2026-06-01']` (m1);
  `total_variance_match(sessions_per_year=None)` (was a TypeError) and `np.True_` (was accepted) raise (m3).
- New filter rule `mid_outside_quote` after `crossed` (`drop_mid_outside=True`): a supplied mid outside
  [bid, ask] is counted and removed, never raised (m6).
- `VarianceSpec.from_callable` samples V² at 256 interior midpoints, the given points and the quad nodes, and
  raises on V² < −max(1e−14, 1e−12 max|V²|) (was: accepted whenever the integral was ≥ 0);
  `sigma_equivalent(0)` with V²(0) < −1e−14 raises (was NaN) (m8).
- `negative_forward_segments` lists the extrapolated region (t_n, ∞) (m7); `chain_from_frame` rejects unknown
  canonical column keys (m2); bool quantity, spot, multiplier and moves raise in `greeks.units` (m10).

**Legacy tests edited** (targeted assertions that pinned behaviour changed above).
- R2: `test_pricing_core.py::test_t_to_zero_and_sigma_to_zero_edges`; the `pricing/test_black_scholes_limits.py`
  oracles and `::test_dirac_gamma_cells_are_flagged`; `pricing/test_american_approximations.py`
  `::test_expiry_greeks_are_the_payoff_limits_r7_6` and `::test_sigma_zero_spot_kink_greeks_are_not_bump_artefacts_r7_6`;
  `pricing/test_merton_mc.py::test_mc_expiry_greeks_equal_closed_form_limits` and
  `::test_mc_zero_vol_forward_kink_greeks_equal_closed_form_limits`.
- D-inf: `test_american_approximations.py::test_nonfinite_inputs_with_greeks_give_nan_greeks_r4_2`. R1:
  `test_fdm_binomial.py::test_one_element_result_collapses_to_float` (now expects shapes). FDM grid:
  `test_fdm_binomial.py::test_fdm_unresolvable_cell_nan_greeks_without_warnings_and_suggested_grid_works`
  (passes the v0.2.0 grid explicitly).

**Version.** 0.2.0 → 0.3.0.

### Fixed — independent review findings (numbers above)
- **bsm:** M1 forward-kink band; m1 docstring continuity claim qualified (across σ = 1e−12 only for
  |x| ≫ 1e−12√T, across T = 1e−12 only for |ln S/K| ≫ 1e−6 σ); m2 huge σ / stable d1; m3 float range and
  `n_overflow`; m5 tests (FD checks of Black-76 higher-order Greeks, live cross-checks of the limits tables, the
  edge grid fails on a RuntimeWarning, the 1e6-point timing split into a load-tolerant guard and a strict
  `@slow` test); m6 non-bool flags raise, Black-76 kink warning text, empty `right`, r = −800 NaN not inf.
- **engines:** E1 implicit/explicit time error; E2 FDM runtime; E3 American σ = 0 kink vega/ρ; E4 in-sample
  control-variate bias in batched Monte Carlo Greeks — `numerical_greeks` fixes β per cell and stencil point
  from an independent pilot batch (200 seeds, 2000 paths per batch: price z +3.03 → −0.95, vega +2.82 → −0.94,
  θ −3.26 → +0.99; SEs unchanged); E5 the all-NaN fallback `model_id` follows `model_kwargs`
  (`binomial:lr`, `finite_difference:<scheme>`); E6 documented above; E7 non-tautological tests (Heston PDE
  residual with the √v0 mapping, max 2.8e−7 vs tolerance 1e−6; Merton PIDE time check 5.3e−7 vs 2e−6; Merton
  λ = 0 θ vs BSM); E8 `numerical_greeks` accepts an integral float `n_paths` (40000.0) like `monte_carlo.price`,
  and `heston.price_mc` at T = 0 returns the exact payoff.
- **substrate:** M1, m1–m8 and m10 above; m9 `greeks.units` Limitations state that futures equivalents divide by
  m_f only (no carry e^{(r−q)T_f}); m10 also: `ConventionSet` numpy scalars behave the same on numpy 1.26 and
  2.x; m11 `hedge_flow` spot and time legs checked by repricing, infographic raw route through the API; m12 the
  conventions cash-gamma wording (this close-out).
- **integration:** the explicit FDM n_time no longer depends on `greeks=`; `finalize` returns plain elements of
  size-1 object arrays (`.item()` on a str raised AttributeError).

### Known limitations (documented; carried forward)
- **FDM:** single strikes NaN for σ√T ∈ (1e−6, ≈8.3e−6] (T = 1, r = 5%) and a strike at the forward NaN for
  σ ≤ 4e−4; on caller-chosen grids with 1 < Pe ≤ 3 small negative prices inside the gate (ii) tolerance pass
  with only `monotonicity_warning` (−1.2e−4 put at 101 × 50; the default grid removes it); implicit/explicit
  out-of-the-money low-vol strikes are warned, not resized; the explicit default can still raise when stability
  exceeds the budget; the American projection error is not targeted, and the American time-error estimate uses
  the European proxy; heterogeneous element loops size one grid per element (cost grows with the element
  count); a call with Greeks can take ~3 s.
- **`numerical_greeks`:** FDM vega/θ about 0.5% off (bumps move the grid; `finite_difference` has no public way
  to freeze it); CRR Greeks keep the lattice oscillation (vega 3.3%, θ 5.2% at 501 steps); third order is
  rounding-limited (3.4e−3 relative on BS); the Monte Carlo O(h²) stencil bias is not in the SE (Δ ≈ −7.9e−5 at
  100k paths); `merton_mc` time Greeks have no common random numbers; warnings live in `extras["diagnostics"]`,
  the only non-numeric extras entry.
- **Engines:** MC, Merton and Heston still vectorize over K only; Heston θ at T = 0 is NaN at every strike (the
  other engines give the finite off-strike limit); only `greeks.bsm`, `black_scholes.price` and
  `numerical_greeks` fill ε and `rho_b` (`black76_price` gives `rho_b` = ρ = −TV and no ε), and every other
  engine returns the five first-order fields on every branch; Merton's σ = 0 kink test is an exact float tie,
  not the BSM 16-eps band.
- **`greeks.bsm`:** absolute degenerate thresholds (σ, T ≤ 1e−12); kink-cell vega, vanna, veta, ultima are
  one-sided σ → 0+ limits; a few measure-zero cells with a finite limit are reported NaN; `greeks()` returns the
  NaN cells without diagnostics.
- **`greeks.units`:** `hedge_flow` is first order in each move; futures equivalents ignore carry; a
  `normal_sigma` vol point is 0.01 price units.
- **Substrate:** no built-in exchange calendar or timezone database (naive = UTC); ACT/365F and ACT/360 only;
  `DiscountCurve` is one scalar curve with step forwards; `VarianceSpec` callables cost ~20 µs per cell and can
  miss V² < 0 excursions narrower than τ/256; `DividendSchedule` is a data type only (escrowed lattice P3);
  curves are not yet wired into `Market` or the pricers; `parity_forward` is unweighted OLS; no open-interest
  filter rule (the schema has no OI field; VS.C06); `BookRow.instrument` accepts only `Option` or None.

### Open owner decisions
- FDM default-grid constants and work budget (20 nodes per w; caps 20001 / 20000; 4e7 node-steps per solve;
  Courant gate 3; time-error tolerance 1e−3).
- `busdays_between(inclusive="end")`: (start, end] close-to-close, against numpy's [start, end).
- Default seeds `bs_chain(seed=DEFAULT_SEED)` (the brief said None) and `numerical_greeks(seed=DEFAULT_SEED)`.
- `numerical_greeks` grid-aware spot steps for CRR (max(1e−4, 2σ√(T/steps))·S) and FDM (max(1e−4, 2dx)·S)
  instead of a flat 1e−4·S.
- The `normal_sigma` vol point (0.01 price units).
- Carried from Phase 1: BAW/BjS band regimes (NaN, or route to a lattice?); the `lookahead` vocabulary; the five
  BS-73 audit deviations.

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
