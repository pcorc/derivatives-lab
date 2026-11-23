# Audit of dlab v0.1 — defects, fixes and regression tests (plan Phase 1)

**Scope.** This audit covers every defect in `IMPLEMENTATION_PLAN.md` §1.2 and every entry of the bug and gotcha
catalog in `docs/option-pricing-models.md` §12. It also records the limitations and new issues that the Phase 1
work turned up.
**Before:** v0.1 as of commit `4414b2d`, which is the v0.1 library plus the Phase 0 hygiene fixes.
**After:** the working tree of branch `spec-integration/phase-1` on 2026-11-23, at version 0.2.0.
**Fix-round update (2026-11-23).** This audit was written after the first Phase 1 implementation round. An
independent review and a fix round followed. Since then the Asian input-policy gap below is closed (no xfails
remain) and the suite is **1115 passed, 1 skipped** on numpy 2.5.5 and on the 1.26.4 / scipy 1.11.4 floor. The
review's findings and their fixes are listed in `CHANGELOG.md` (plan Phase 1 entry). The counts in the body
(587 passed, 2 xfailed) are those of the first round.
**Companion audit:** `docs/audits/bs1973_audit.md` checks Black-Scholes 1973 conformance.

## Summary

- **Plan §1.2 defects.** The table has 13 rows. The Monte Carlo row holds two problems and the last ("various")
  row lists 6, so this audit tracks **19 items (A1–A19)**.
  - 1 was already fixed in Phase 0: the `np.trapezoid` floor break (A1).
  - 16 are fixed in Phase 1. Each has a regression test that fails on v0.1, and each fix was checked against an
    independent reference.
  - 2 are fixed in part:
    - A10: the Heston vega is now labelled `sqrt_v0` in `diagnostics`. The result-level `vega_kind` field is
      Phase 2, and the aggregation refusal is Phase 3.
    - A12: the Heston full-truncation Euler MC now warns when the Feller condition fails. A less biased scheme
      (QE) is in the plan's deferred list.
- **§1.1 vectorization gap (baseline finding, partly deferred by design).** The binomial lattice, FDM and implied
  vol now broadcast. Heston, Merton, MC and BAW/BjS still vectorize over K only (Phases 2 and 7).
- **Bug catalog #1–#15.**
  - v0.1 already met the lessons of #4, #5, #6, #9 and #13.
  - #1, #3, #7, #10, #11 and #12 were mostly met. Their failures were in neighbouring code: LR Greeks crashed,
    the tree had no array input, σ = 0 American exercise was wrong, FDM theta was only first order, there was
    no Feller warning, and Newton had no fallback.
  - #2, #8 and #14 had real defects, all now fixed.
  - **#2 is still open for the two Asian pricers** (new finding, below).
  - #15 (IV-space calibration) is plan Phase 7.
  - Each entry now has a named test in `catalog/test_bug_catalog.py`.
- **New open defect (found by this audit).** `monte_carlo.asian_price` and
  `monte_carlo.geometric_asian_closed_form` validate only `right`.
  - With σ = −0.2 they return the σ = +0.2 price (5.8485), because antithetic sampling is symmetric in σ.
  - With K = 0 they return 97.57.
  - With K < 0, T < 0 or S < 0 they return NaN plus a RuntimeWarning.
  - This breaks the input policy (conventions §5) and the "no silent failure" rule. The fix belongs to the
    `monte_carlo.py` owner. `test_bug_02_…[asian]` and `[geometric_asian_cf]` are strict xfails, so the suite
    flags the fix when it lands.
- **Suite:** 587 passed, 1 skipped (#15), 2 xfailed (the Asian gap). Same result on `.venv` (numpy 2.5.5 /
  scipy 1.18.1) and on the numpy floor (numpy 1.26.4 / scipy 1.13.1, anaconda interpreter, `PYTHONPATH=src`).
  - Phase 0 exited with 53 tests. Before the catalog files were added, the Phase 1 suite had 517, all passing.
  - The new catalog tests (73 cases in `catalog/`) fail 33 of 73 against the v0.1 code.

## Method — how the defects were verified

1. **Failing test first, per component.** Seven component agents each wrote regression tests and ran them
   against the **unmodified** v0.1 modules before fixing anything. Failures against v0.1, by test file:

   | Test file | Failed on v0.1 | Passed on v0.1 |
   |---|---|---|
   | `pricing/test_black_scholes_limits.py` + `pricing/test_input_policy_api.py` | 104 | 38 |
   | `pricing/test_american_approximations.py` | 69 | 19 |
   | `pricing/test_heston_quadrature.py` | 34 | 17 |
   | `statarb/test_kalman_point_in_time.py` + `statarb/test_quantile_lp.py` | 24 | 7 |
   | `pricing/test_fdm_binomial.py` | 57 | 12 |
   | `pricing/test_merton_mc.py` | 32 | 9 |
   | `diagnostics/test_rational_bounds.py` | 12 | 4 |
   | `vol/test_implied_vol.py` | 18 | 2 |

   The tests that passed on v0.1 are guards on behaviour that was already correct.
2. **One evidence script, before and after.** This audit re-measured the key numbers with a single script, run
   once against `git archive 4414b2d` and once against the working tree, using the same interpreter. So the
   "Before" and "After" columns below come from identical code paths. Numbers marked *(component)* were measured
   by the component agent and not re-run here.
3. **Independent references; dlab output is never its own golden value.** The references are:
   - closed forms written inside the tests;
   - the Lewis single-integral Heston oracle (`tests/oracles/heston_lewis.py`; it never imports
     `dlab.models.heston`);
   - a Lewis–Fourier Merton pricer and a scipy Poisson mixture;
   - brute-force optimal-stopping maxima for σ = 0 American exercise;
   - 1000/2000-step CRR lattices;
   - dense-LP and brute-force quantile solutions;
   - a batch Gaussian-conditioning Kalman oracle.
4. **Catalog tests against v0.1.** The 73 cases in `catalog/` were also run against `4414b2d`: 33 fail and 37 pass.
   - Real-defect failures include:
     - "DID NOT RAISE ValueError" on every engine (#2);
     - `TypeError` on array spots (#3);
     - first-order FDM theta, 7.3e-3 off the closed form (#8);
     - LR Greeks crash: `ValueError: setting an array element with a sequence` (#1, #12, θ-sign).
   - The other failures are missing Phase 1 diagnostics (`dx`, `boundary_solver`, `feller_satisfied`,
     `greeks_stderr`, `k_window`).
5. **Tolerances** follow IMPLEMENTATION_PLAN §5: mixed atol + rtol, Bonferroni z bands for Monte Carlo, and
   orders measured as log-log slopes.

Test ids below are relative to `src/dlab/tests/`. `[*]` means every parametrization.

## A. IMPLEMENTATION_PLAN §1.2 defects

| # | Sev | Location → defect | Evidence before (v0.1) | Fix | Evidence after | Regression tests | Status |
|---|---|---|---|---|---|---|---|
| A1 | H | `measures.py`: `np.trapezoid` breaks the numpy 1.26 floor | 4 tests fail on numpy 1.26 | `dlab._util.compat.trapezoid`; hygiene ban on `np.trapezoid` / `np.trapz` / `np.math` | 53/53 on 1.26.4 and 2.5.5 (Phase 0) | `infra/test_validation_helpers.py::test_trapezoid_matches_closed_form_on_both_numpy_majors`; `infra/test_repo_hygiene.py::test_no_version_fragile_numpy_apis` | **fixed in Phase 0** (TR-P0-01) |
| A2 | H | `approximations.py`: BAW call at r = 0, q > 0 forms 0/0 and silently returns intrinsic | S=K=100, T=1, q=3%, σ=20%: **0.0** (CRR-1000 6.742045). S=80, q=5%, σ=25%: **−20.0** | M/K(T) = (2/σ²)·r/(−expm1(−rT)), exact limit 1/T at r = 0; cancellation-free roots (MS-14) | 6.733785 (CRR-2000 6.742521); 1.616135 (independent BAW limit 1.6161352) | `pricing/test_american_approximations.py::test_baw_call_zero_rate_positive_yield_matches_crr_ms14`; `::test_baw_r_zero_is_the_continuous_limit_ms14`; `::test_baw_r_zero_matches_independent_limit_implementation_ms14` | **fixed in Phase 1** |
| A3 | H | `heston.py`: fixed Gauss-Legendre rule (u_max 200, 160 nodes) wrong at short T, for deep strikes, and when κ−ρξ < 0 | κ=2, θ=v0=.04, ξ=.4, ρ=−.7, r=3%. **1 h ATM:** 0.028379 vs Lewis 0.085419 (−67%). **1 d:** K=95/100/105 give 5.01773 / 0.40639 / 0.01758 vs 5.00781 / 0.42159 / 3.2e-8; OTM prices down to −1.8e-2 *(component)*. **DO-01** K = 0.01 S: 721.4544 vs forward intrinsic 729.4890 (**−8.035/share**). Ticket-A cap 23.616% vs 13.809%. **HP-18** T=10: +0.1155 *(component)* | Adaptive composite GL: adaptive u_max, graded head panels, oscillation-resolving panels; bisection error check with a NaN hard limit; cancellation-free CF; exact ξ = 0 branch | 1 h 0.08541867 (Lewis 0.08541867); DO-01 729.48898; max \|adaptive − Lewis\|/S ≤ 4e-15 in every tested regime *(component)*; cap 13.80861% | `pricing/test_heston_quadrature.py::test_short_maturity_matches_lewis_oracle[*]`; `::test_ms08_one_day_cases_are_fixed`; `::test_no_negative_prices_and_rational_bounds[*]`; `::test_deep_strike_call_equals_forward_intrinsic`; `::test_deep_strikes_match_lewis_oracle`; `::test_negative_share_measure_reversion_matches_lewis[*]`; `::test_ticket_a_cap_replication` | **fixed in Phase 1** (MS-08, MS-19, DO-01, HP-11, HP-17, HP-18) |
| A4 | H | `statarb/hedge_ratios.py`: Kalman init used a full-sample regression (look-ahead), and filtered β_{t\|t} was the only output (same-bar leakage) | Perturbing only bars ≥ 78 changed β on bars ≤ 77 by up to **49.1** (this audit, seed 11, n = 400). Component run: α[0] 8.74 → 176.33, R 0.5497 → 800 066.6. No predicted-state output | Burn-in init on [0, n_init) only (default 60), filter from n_init, NaN before; `alpha_pred` / `beta_pred` / `zscore_pred`; full-sample init only under `lookahead="full_sample"` (labelled); P0 = p0_scale·R (MS-24) | 0.0 (bit-identical past); drifting-β tail error 0.067 → 0.0072 *(component)* | `statarb/test_kalman_point_in_time.py::test_future_perturbation_leaves_past_outputs_unchanged[*]`; `::test_predicted_state_ignores_same_bar_data`; `::test_prediction_is_previous_filtered_state`; `::test_full_sample_init_requires_flag_and_is_labelled_lookahead`; `::test_burn_in_init_uses_only_the_burn_in_window`; `::test_filter_matches_gaussian_conditioning_oracle[*]` | **fixed in Phase 1** (MS-24) |
| A5 | M | `black_scholes.py`: at σ = 0, T > 0, Δ used spot moneyness and θ, ρ were forced to 0, which breaks the PDE | S=99, K=100, r=5%, T=1: price 3.877058 but **Δ = 0, ρ = 0, θ = 0**. S=100, K=103, q=2%: Δ = 0. GP-14 PDE residual −0.21885. Δ jumps 0.4995 → 0.9990 between σ = 1e-12 and 1e-11 | Four-branch evaluator: NaN; forward-moneyness limit (σ ≤ 1e-12 or S = 0); expiry limit; live closed form | Δ = 1, ρ = 95.1229, θ = −4.75615 (closed-form limits); MS-13 Δ = 0.980199; PDE residual 5.3e-16; no jump | `pricing/test_black_scholes_limits.py::test_bs14_sigma0_call_forward_itm_while_spot_otm`; `::test_ms13_sigma0_delta_uses_forward_moneyness`; `::test_gp14_pde_residual_at_quoted_point`; `::test_pde_identity_holds_at_zero_and_positive_vol[*]`; `::test_no_jump_across_degenerate_sigma_threshold[*]`; `::test_sigma0_greeks_equal_forward_moneyness_limits[*]` | **fixed in Phase 1** (BS-14, MS-13, GP-14) |
| A6 | M | `approximations.py`: `b ≥ r` European shortcut is wrong for r < 0; no Newton bracket fallback; BjS-1993 NaN at σ = 3% | S=150, K=100, T=2, r=−5%, σ=.2: **42.0655** (BAW and BjS) < intrinsic 50 (CRR 50.000). Put, r=0, q=−5%: 17.85 < 20. **55 of 1800** BAW stress cells raised (the plan's "127/1728" was not reproduced); e.g. S=K=100, r=3%, q=12%, σ=3% gives ValueError. **38 of 1800** BjS cells NaN; 180 cells below max(intrinsic, European) | Exact gates: call European iff q ≤ min(r, 0), put iff r ≤ min(q, 0) (ME-08); band regimes return NaN; Newton with Brent-in-ln S fallback on an expanding bracket (MS-07); BjS in log space; perpetual trigger when bT + 2σ√T ≤ 0; σ = 0 / S = 0 deterministic American value | 50.0 / 50.0; put 20.0; 0.17461 (CRR 0.18241); BjS 0.17438; 0 raises, 0 NaN, 0 bound violations on the 3600-cell grid | `pricing/test_american_approximations.py::test_negative_rate_call_is_not_european_me08[*]`; `::test_put_zero_rate_negative_yield_is_not_european_me08[*]`; `::test_exact_european_gates[*]`; `::test_band_regime_returns_nan_with_reason[*]`; `::test_baw_bad_newton_seed_falls_back_to_bracket_ms07[*]`; `::test_stress_grid_no_exception_no_nan_and_american_bounds`; `::test_bjs_low_vol_corners_are_finite[*]` | **fixed in Phase 1** (ME-08, MS-07, MS-16); band regimes NaN by design (lattice route: future work) |
| A7 | M | `finite_difference.py`: Dirichlet BC at calendar time instead of τ; explicit scheme returns garbage silently | Call chain, T=10, r=15%, σ=10%, K=60: **89.9316** vs BSM 86.6122 (chain max error 8.85). Explicit, 401 × 200: **−8.01e232** with only a warning | Walls at remaining time τ (MS-22); explicit positivity guard raises with the minimum n_time (MS-06); `monotonicity_warning` | 86.6132 (chain max 1.05e-3 *(component)*); `ValueError … use n_time >= 1601` | `pricing/test_fdm_binomial.py::test_fdm_boundary_uses_time_to_expiry_chain[*]`; `::test_fdm_boundary_uses_time_to_expiry_single_strike`; `::test_fdm_explicit_unstable_raises_with_min_n_time`; `::test_fdm_explicit_at_min_n_time_is_stable_and_accurate`; `::test_fdm_monotonicity_warning_names_the_negative_weight[*]`; `::test_fdm_explicit_refuses_negative_off_diagonal_weight[*]` (MS-30, fix round) | **fixed in Phase 1** (MS-06, MS-22) |
| A8 | M | `api.py`, `market.py`: `Market.sigma=None` gives silent NaN (BS) or TypeError; Heston silently uses default parameters | `dlab.price(…, model="black_scholes")` with sigma None → **nan**; `model="heston"` with no parameters → **10.288276** (silent defaults); binomial and others → TypeError | Validation order: unknown model, American on a European-only model, missing sigma, missing required parameters (Heston κ, θ, ξ, ρ, v0; Merton λ, μ_j, δ) | ValueError naming the model or listing the missing names | `pricing/test_input_policy_api.py::test_api_requires_sigma_for_models_that_need_it[*]`; `::test_api_heston_requires_explicit_parameters[*]`; `::test_api_merton_requires_explicit_jump_parameters[*]`; `::test_api_unknown_model_raises` | **fixed in Phase 1** |
| A9 | M | `diagnostics.py`: NaN defaults for S and T give false violations; `np.diff(C, 2)` convexity is wrong on non-uniform strikes | Arbitrage-free chain with S, T omitted: passed = **False, 7 violations**. ME-11 chain K = [80, 81, 100, 101, 130]: flagged `call_convex_in_K`, `put_convex_in_K`. The real butterfly K = [80, 100, 101], C = [25, 15, 14.4] was missed | Divided-difference slope convexity; S, T default None; dependent checks skipped and listed in `checks_skipped`; duplicate, length, S/T validation | True, 0 violations; ME-11 chain passes; the butterfly is caught | `diagnostics/test_rational_bounds.py::test_me11_nonuniform_bsm_chain_is_not_flagged`; `::test_nonuniform_butterfly_arbitrage_is_caught`; `::test_omitted_S_and_T_skip_dependent_checks_instead_of_failing`; `::test_T_without_S_runs_strike_only_discounted_checks`; `::test_duplicate_strikes_raise` | **fixed in Phase 1** (ME-11); B1–B21 battery → **Phase 5** |
| A10 | M | `heston.py`: `vega` = ∂V/∂√v0, while every other model uses ∂V/∂σ, so it is unsafe to aggregate | no label | `diagnostics["vega_kind"] = "sqrt_v0"` plus `sensitivity_units` for every Greek (HP-28) | labelled | `pricing/test_heston_quadrature.py::test_sensitivity_units_are_labelled` | **partly fixed in Phase 1.** `GreekVector.vega_kind` → **Phase 2** (needs the `core.result` extension). Refusal to sum mixed kinds → **Phase 3** (`exposure.aggregation`) |
| A11 | M | `monte_carlo.py`: CRN gamma bump of 1e-4·S is noisy; no Greek reports an SE | Gamma over 20 seeds × 50k paths: mean 0.016712, **relative sd 25.2%** (BS 0.018762); no `greeks_stderr`; θ at T = 5e-5: −483.4 (BS −565.19) | Pathwise-likelihood-ratio gamma (default) or `crn_fd` with h = 1e-2·S; per-Greek SE from per-path samples, pair-averaged; θ step min(max(1e-4, 1e-3T), 0.01T) | Relative sd **0.66%**, mean 0.018737; SE present and calibrated (empirical sd / reported SE 0.91–1.10 *(component)*); θ −562.96 ± 1.4 | `pricing/test_merton_mc.py::test_mc_gamma_sd_across_seeds_far_below_old_13pct`; `::test_mc_greeks_report_stderr_shapes`; `::test_mc_greeks_within_reported_se_of_bs[*]`; `::test_mc_reported_greek_se_matches_empirical_sd`; `::test_mc_theta_near_expiry_divides_by_actual_width`; `::test_mc_gamma_estimators_agree` | **fixed in Phase 1** (MS-10, MS-23) |
| A12 | M | `heston.price_mc`: Euler is biased when the Feller condition fails | silent; on average 46% of paths had v < 0 before truncation at each step (κ=1, θ=.04, ξ=1) | `feller_2kt_minus_xi2`, `feller_satisfied`, explicit warning; input validation | Warning present; bias remains (0.07–0.10 vs CF at 100 steps, catalog #10) | `pricing/test_heston_quadrature.py::test_price_mc_warns_when_feller_is_violated`; `catalog/test_bug_catalog.py::test_bug_10_heston_mc_no_nan_when_feller_is_violated` | **mitigated in Phase 1** (labelled). A less biased scheme (QE) → **deferred** (plan "Deferred: model extensions"). The CF price is the reference |
| A13 | M | `vol/implied.py`: scalar S/T/r/q only; slow; IV = 0 within 1e-12 of the bound | Array T → **TypeError**; **1.9–3.7 ms/option** (3679 µs on 500 calls here, 1.9–2.2 ms on 10k *(component)*; machine-dependent; the plan's "~4.5 ms" was not reproduced); price 1.8e-27 (true σ = 0.4) → **0.0** | Vectorized normalized-Black Newton with rtsafe bracket, Brent fallback, erfcx log-space evaluation; vega-aware near-bound rule (BS-10); MS-12 band with reason codes; `return_info` | Broadcasts; 1.28 µs/option on 10k *(component)* (8.6 µs on a 500 batch here); 0.4000000000; plan-grid σ error ≤ 7.1e-12 | `vol/test_implied_vol.py::test_sigma_round_trip_where_vega_is_material_on_acceptance_grid`; `::test_price_round_trip_where_vega_is_negligible_on_acceptance_grid`; `::test_tiny_otm_price_is_solved_not_snapped_to_zero`; `::test_array_S_T_r_q_broadcast_against_strikes`; `::test_outside_band_is_nan_with_reason_codes`; `::test_vectorized_speed_at_least_50x_old_on_10k_options` | **fixed in Phase 1** (BS-10, MS-12) |
| A14 | L | `merton.py`: λ'T > 700 underflow; truncation cap based on λT; λ < 0 silently priced as BS | λ=1000, μ_j=0, δ=.03 (λ'T = 1000.45): **0.0**, with diagnostic mass 0 (Lewis 37.8471179). λ=500, δ=.05: **6.48e-5** (Lewis 43.5703806). λ = −0.1: **8.916** (silent BS) | Saddle-point log Poisson weights; two-leg series; window over both λ'T and λT; NaN beyond 100 000 terms; λ < 0 / δ < 0 ValueError | 37.84711789; 43.57038057; ValueError | `pricing/test_merton_mc.py::test_merton_large_lam_prime_T_does_not_underflow`; `::test_merton_truncation_cap_scales_with_lam_prime_T`; `::test_merton_log_poisson_weights_match_scipy`; `::test_merton_series_vs_exact_terminal_mc_at_large_lam_prime_T`; `::test_merton_invalid_inputs_raise[*]` | **fixed in Phase 1** (MS-03) |
| A15 | L | `binomial.py`: array inputs; steps < 3 with greeks | S = [90, 100, 110] → **TypeError**; steps = 2 with greeks → TypeError (NoneType); `style="amercian"` → **5.577** (priced as European); LR greeks → ValueError | Broadcasting (chain path or element loop); integer step checks (≥ 3 with greeks); style/right/method validation | [10.20969, 5.5909, 2.78159] (equal to the scalar loop to 1e-12); ValueError | `pricing/test_fdm_binomial.py::test_binomial_broadcast_spot_vector_equals_scalar_loop[*]`; `::test_binomial_greeks_need_three_steps[*]`; `::test_style_typo_raises[*]`; `::test_lr_greeks_match_bsm[*]` | **fixed in Phase 1** |
| A16 | L | Clipped bumps divided by 2h (several modules) | σ = 5e-5, S=K=100, r=q=0: FDM vega **29.916**, CRR vega **29.934**, BAW vega 29.92 (BSM 39.894). Heston dV/dv0 at v0 = 5e-5: 57.57 vs 76.73. Merton and MC θ at T = 5e-5: **−14%** | `dlab._util.validate.central_bump` returns the actual width; every module divides by it | FDM 39.871, CRR 39.914; BAW 39.894, Heston 76.728, Merton θ −571.17 (mixture FD −571.17) *(component)* | `pricing/test_fdm_binomial.py::test_fdm_vega_clipped_bump_divides_by_actual_width`; `::test_binomial_vega_clipped_bump_divides_by_actual_width`; `pricing/test_american_approximations.py::test_vega_clipped_leg_divides_by_actual_width`; `pricing/test_heston_quadrature.py::test_clipped_bump_divides_by_the_step_actually_taken`; `pricing/test_merton_mc.py::test_merton_theta_near_expiry_divides_by_actual_width`; `::test_mc_theta_near_expiry_divides_by_actual_width` | **fixed in Phase 1** (MS-23) |
| A17 | L | `measures.heston_p_to_q`: `feller_Q` is mislabelled (holds only 2κ*θ*) | key `feller_Q` | renamed `two_kappa_theta_Q`; optional `xi=` adds `feller_Q_margin`, `feller_Q_satisfied` | new keys | `pricing/test_heston_quadrature.py::test_heston_p_to_q_feller_relabel` | **fixed in Phase 1** (breaking key rename; record it in CHANGELOG) |
| A18 | L | `statarb.quantile_hedge_ratio`: dense LP | n = 2000: **183.7 MiB** peak traced memory; n = 20 000 needs a 5.96 GiB dense A_eq | Sparse CSC A_eq (4n non-zeros), HiGHS interior point with crossover; validation | 1.4 MiB; n = 20 000 in 0.6–2.6 s *(component)*; β equal to the dense LP to 2e-16 | `statarb/test_quantile_lp.py::test_constraint_matrix_memory_is_not_quadratic[*]`; `::test_sparse_lp_matches_dense_formulation[*]`; `::test_lp_matches_brute_force_two_point_enumeration[*]`; `::test_large_n_runs_comfortably` | **fixed in Phase 1** |
| A19 | L | `Option` / `Market` validation | `Market(spot=−1, rate=nan, sigma=−1)` **accepted**; `Option(multiplier=0)` accepted; array expiry → ValueError (ambiguous truth value) | Validators in `__post_init__` (frozen, slotted); array expiry accepted | ValueError; array expiry prices elementwise | `pricing/test_input_policy_api.py::test_market_rejects_invalid_state[*]`; `::test_option_rejects_invalid_contract[*]`; `::test_option_accepts_array_expiry` | **fixed in Phase 1** |

Items carried from §1.1 (baseline findings, not §1.2 defects):

- **Vectorization.** `binomial`, `finite_difference` and `implied_vol` now broadcast every input. `heston`,
  `merton`, `monte_carlo` and `approximations` still take scalar S, T, r, σ, q with vector K. These go to
  **Phase 2** (`greeks.numerical` S×σ adapters) and **Phase 7** (Heston vectorization with CF caching).
- **`_maybe_scalar` duplication** remains in 4 modules. The binomial lattice and the PDE now share private
  helpers that live in `binomial.py`. Both move to **Phase 2** (`_util.arrays`).
- **Scalar-in, scalar-out.** `black_scholes.price` returns a 0-d `ndarray` for scalar inputs. The other pricers
  return Python floats. This is **Phase 2** (`_util.arrays.maybe_scalar`).

## B. Bug & gotcha catalog (`docs/option-pricing-models.md` §12)

All tests are in `catalog/test_bug_catalog.py` unless the row says otherwise. The θ-sign tests are in
`catalog/test_theta_sign.py`.

| # | Lesson | v0.1 evidence | Phase 1 change | Regression tests | Status |
|---|---|---|---|---|---|
| 1 | Label-vs-value: delta is ∂V/∂S, not V | Met for BS, BAW, Merton, Heston. **LR Greeks crashed**: `ValueError: setting an array element with a sequence` | LR θ is now a central T bump; broadcasting rewrite (A15) | `test_bug_01_delta_is_a_derivative_not_the_price[*]` over 8 engines including the object API. Each delta must match a Richardson FD of its own price (BS to 1e-7, MC within one delta SE) and differ from the price | **met** (fixed in Phase 1 for LR) |
| 2 | Carry from day one; validate, never swallow | q supported. But **no engine raised**: v0.1 BS put with K = 0 → 0.0, K = −5 → NaN, σ = −0.2 → 0.0, T = −1 → 0.0; S = 0 → ValueError | Input policy (conventions §5) on every pricer, plus `dlab._util.validate` | `test_bug_02_dividend_yield_supported_and_invalid_inputs_raise[*]` over 13 engines; `pricing/test_input_policy_api.py::*` | **met for all 13 engines (fixed in Phase 1)**; `asian_price` and `geometric_asian_closed_form` were fixed in the review fix round and their strict xfails removed |
| 3 | Cover the headline capability: American exercise on the tree | American put existed. **Array spots → TypeError**; σ = 0 American put returned the European **5.1229** < intrinsic 10 (also FDM and BAW) | Broadcasting; deterministic optimal exercise at σ = 0 in all three engines | `test_bug_03_binomial_american_put_exceeds_european_and_intrinsic[crr-501, lr-201]`; `pricing/test_fdm_binomial.py::test_american_zero_vol_is_deterministic_optimal_exercise[*]`; `pricing/test_american_approximations.py::test_sigma_zero_is_the_deterministic_american_limit[*]` | **met** (fixed in Phase 1) |
| 4 | Test calls and puts through every estimator branch | Met (catalog test passes on v0.1) | — | `test_bug_04_calls_and_puts_through_every_mc_estimator_branch` (12 cells, Bonferroni) | **met** (was met in v0.1) |
| 5 | Antithetic SE from pair averages | Met (passes on v0.1) | Greek SEs also pair-averaged | `test_bug_05_antithetic_se_uses_pair_averages` (exact reconstruction; 200-seed calibration for European and Asian) | **met** (was met in v0.1) |
| 6 | Know and label exact vs Euler | Met: `sampling = exact_gbm_terminal`, Heston `full_truncation_euler` | Heston MC adds `measure` and Feller labels | `test_bug_06_mc_labels_match_the_sampling_scheme` (label plus behaviour: unbiased one-draw sampling at T = 5, σ = 80%; a one-step Euler negative control is > 5 SE off) | **met** (was met in v0.1) |
| 7 | Size the FDM grid in σ√T units | v0.1 half-width was already 5σ√T-based. Accuracy at σ = 2 was the same (call error 0.0435 at 401 × 200, discretization). No `dx` in diagnostics | `dx`, `dt` in diagnostics; τ boundary (A7) | `test_bug_07_fdm_grid_sized_in_sigma_sqrt_t[*]` (σ√T = 0.01 and 2; half-width ≥ 5σ√T; error order ≥ 1.7) | **met** |
| 8 | Theta has the trading sign (= −∂V/∂T) | Sign right, but **first-order read-off**: ATM call −7.2577 vs −7.2505 (7.3e-3 off); deep-ITM put 7.7629 vs 7.7550 | Second-order three-slice formula; n_time ≥ 3 with greeks | `test_bug_08_fdm_theta_has_the_trading_sign[*]`; `catalog/test_theta_sign.py::*`; `pricing/test_fdm_binomial.py::test_fdm_theta_matches_bsm_and_minus_dV_dT[*]` | **met** (accuracy fixed in Phase 1) |
| 9 | Heston MC asset leg must use v_t; cross-validate MC vs CF | Met (passes on v0.1) | — | `test_bug_09_heston_mc_asset_leg_uses_v_t` (dlab MC within the band; the constant-v0 negative control is > 20 SE off) | **met** (was met in v0.1) |
| 10 | No NaN factory: full truncation, not naive Euler | No NaN (full truncation). **No Feller label or warning** | Feller diagnostics and warning | `test_bug_10_heston_mc_no_nan_when_feller_is_violated` (the naive-Euler negative control produces NaN) | **met**; bias under Feller violation remains (A12; QE deferred) |
| 11 | Correct Newton slope; check the root, not convergence | Slope was φ(d1) (correct). No fallback: 55/1800 cells raised; tolerance 1e-8 K (S* 166.416580857 vs 166.416581959 now) | Newton to 1e-10 K, Brent fallback (A6) | `test_bug_11_baw_critical_price_value_matching_and_smooth_pasting[call, put]` (independent value-matching residual ≤ 1e-9 K; continuity; one-sided slope ±1 to 1e-6) | **met** |
| 12 | Relative bumps, central differences | Met by BAW (1e-4 S). LR Greeks crashed (row 1) | Every bump through `central_bump` with relative S steps | `test_bug_12_greeks_homogeneous_under_scaling[*]` over 8 engines (S, K × 1000; worst 2.4e-8 relative). A BAW negative control with absolute dS = 1e-3 at S ≈ 1e5 gives gamma errors of 56–470% | **met** |
| 13 | Explicit parameterizations; converters | Met: `m_from_mu_j` / `mu_j_from_m`, μ_j in both APIs | Diagnostics echo m, λ'T, λT | `test_bug_13_merton_parameterizations_are_explicit` (round trips; series = scipy mixture to 1e-10; series vs MC; the m-for-μ_j swap is > 10 SE off) | **met** (was met in v0.1) |
| 14 | No version-fragile APIs; stable Poisson weights, adaptive truncation | No `np.math`, but `np.trapezoid` broke numpy 1.26 (A1). Merton weights e^{−λ'T} underflowed (0.0 at λ'T = 1000) under a 400-term cap | Phase 0 compat; log-space weights and adaptive window (A14) | `test_bug_14_no_np_math_and_merton_weights_at_large_lambda`; `infra/test_repo_hygiene.py::test_no_version_fragile_numpy_apis`; `pricing/test_merton_mc.py::test_merton_log_poisson_weights_match_scipy` | **met** (fixed in Phases 0 and 1) |
| 15 | Calibrate in IV space, vega-weighted, across the surface | No calibration module | — | `test_bug_15_calibration_in_iv_space` (skip, with reason) | **deferred to Phase 7** (`dlab.calibration`) |

Other Phase 1 plan bullets:

- **θ-sign test per engine:** `catalog/test_theta_sign.py`. It covers 9 engines (BS, CRR, LR, CN-FDM, MC, BAW, BjS,
  Merton, Heston). It checks q = 0 call θ < 0, and θ = −∂V/∂T of the engine's own price within 6e-7 for the
  bumped engines and 8.2e-4 for the grid-read ones.
- **MC SE ∝ 1/√M:** `pricing/test_merton_mc.py::test_mc_price_se_scales_as_inverse_sqrt_n` (slope −0.4987).
- **FDM empirical order:** `pricing/test_fdm_binomial.py::test_fdm_crank_nicolson_rannacher_second_order_in_dx`
  (2.003) and `::test_fdm_implicit_first_order_in_dt` (0.996).
- **Version bump:** `_version.py` is now 0.2.0.

## C. Limitations and new issues flagged during Phase 1

**Open defects**

1. **Asian pricers skip the input policy** (this audit). See the summary. `asian_price` also does not check
   `n_paths`.

**Errata to add to `specs/ERRATA.md`** (proposed by the components, with numeric evidence in their reports; not
yet recorded):

2. *MS-03 extension (m < 1).* The strike leg is weighted by Poisson(λT), which lies to the right of λ'T.
   - Old adaptive stop: put 69.7106 vs Lewis 97.8611, while reporting a captured mass of 0.9999999999993.
   - Fixed by the two-mode window.
   - Test: `pricing/test_merton_mc.py::test_merton_strike_leg_mass_when_mean_jump_below_one`.
3. *MS-23 refinement.* h_T = min(1/365, T/2) leaves a +3.4% bias on ATM θ for T ≤ 2/365. dlab uses
   min(max(1e-4, 1e-3T), 0.01T): relative error 1.2e-5.
4. *MS-16 refinement.* The American upper bounds are call ≤ S·max(1, e^{−qT}) and put ≤ K·max(1, e^{−rT}). "≤ S"
   and "≤ K" fail for q < 0 or r < 0. Example: European put 201.21 > K = 200 at r = −5%, T = 5, σ = 80%.
5. *ME-08 refinement.* The exact gate is call European iff q ≤ min(r, 0), and put iff r ≤ min(q, 0). Calls with
   r < q < 0 and puts with q < r < 0 have a bounded exercise band. dlab returns NaN there (`band_regime`).
6. *MS-07 addendum.* v0.1 did have a raise path: Haug's seed lies below K when bT + 2σ√T < 0, and Newton then
   walks to S ≤ 0. It raised in 55 of 1800 cells.
7. *MS-06 wording.* The von Neumann bound dt(σ²/dx² + r/2) ≤ 1 is weaker than positivity by r·dt/2: n_time = 1600
   is stable (10.44938 vs BSM 10.45058) while the guard asks for 1601. The guard enforces positivity, as briefed.

**Plan and doc corrections** (for the owner; not made here)

8. *Plan wording, §1.2:*
   - "−32% ATM at 1 hour" should read −67% with the MS-08 parameters.
   - "127/1728 stress cells raise" should read 55/1800 raise, plus 38/1800 NaN and 180 below the American lower
     bound.
   - "~4.5 ms/option" should read 1.9–3.7 ms measured.
   - "CRR 6.742 vs BAW 0.0" is S=K=100, T=1, r=0, q=3%, σ=20%.
   - HP-18's "0.128" is 0.115 with θ = v0 = .04, r = 3%.
9. *Stale doc claims:*
   - `CHANGELOG.md:63` and `specs/COMPONENT_CATALOG.md` RV.C06 call the v0.1 Kalman init "no-look-ahead". It was
     not (A4). Add this to the ERRATA stale-claims table; do not edit the spec (D8).
   - `COMPONENT_CATALOG.md:127` says the deep-leg IV must be None "because implied_vol returns 0.0 at the lower
     bound". That premise is gone: use `return_info=True` and treat `low_vega` / `at_lower_bound` as no IV.
   - `docs/conventions.md` §2 says Heston vega_kind is "not yet labelled". It is now labelled in diagnostics.
   - `IMPLEMENTATION_PLAN.md` line 76 still names `feller_Q`.

**Documented limitations** (accepted for Phase 1)

10. BAW is neither a lower nor an upper bound. It degrades on long-dated, high-yield cells: about 23% relative on
    a 5-year OTM call at q = 12%.
11. BjS-1993 jumps in T where bT + 2σ√T crosses 0: S=K=100, r=3%, q=25%, σ=25% gives 0.227 at T = 5.16 and 4.797
    at T = 5.17 (CRR 4.79). The h(T) form was not checked against the 1993 paper; there is no PDF.
12. Heston:
    - Very short T combined with very deep K can exceed `max_nodes`. Those strikes return NaN with a diagnostic.
    - The error estimate is panel bisection plus a tail bound, not a proof.
    - The Lewis oracle needs κ − ρξ/2 > 0.
    - Puts share the call integrals, so parity is a wiring check only (HP-23).
13. FDM:
    - No upwinding; `monotonicity_warning` only.
    - Off-node strikes carry an O(dx²) kink error that oscillates as the grid rescales with T. This is why catalog
      #8 uses a wide T step.
    - The spec's strike-on-node default is not implemented.
    - American exercise by projection is first order in dt; PSOR is Phase 4/deferred.
14. CRR vega inherits strike-position oscillation (2.1% at K = 120). LR is recommended for Greeks.
15. MC: Greeks are GBM-only and European-only. The pathwise-LR gamma is perfectly correlated with the pathwise
    vega. θ and ρ carry an O(h²) bias that the SE does not include.
16. Kalman:
    - Q/R is still a fixed knob; MLE tuning is deferred.
    - A NaN propagates to every later bar.
    - The burn-in R equals the noise variance only for a white spread.
17. Black-Scholes:
    - Absolute degenerate thresholds: σ ≤ 1e-12 and T ≤ 1e-12.
    - Γ is reported as 0 at the Dirac points (σ = 0 forward-ATM kink; T = 0 at S = K), flagged in
      `diagnostics["warnings"]`.
    - ρ is the q-fixed rho; the b-fixed rho is Phase 2 (MS-15).
18. Theta step policies differ by engine:
    - MC and Merton: min(max(1e-4, 1e-3T), 0.01T);
    - LR: cap T/2;
    - BAW/BjS: cap 0.1T;
    - Heston: 1e-3T relative.

    All are central and never cross expiry. conventions §6 does not fix one policy; `greeks.numerical`
    (Phase 2) should. **θ at T = 0 also differs.** For an off-strike call (S=105, K=100, r=5%, q=2%), BS, CRR,
    FDM and Merton return the T → 0⁺ limit w(qS − rK) = −2.9. BAW returns a forward difference (−2.89999) and
    MC a forward CRN difference (−2.8905). Heston returns NaN at every strike, where the limit exists off the
    strike. Route this to the Heston owner, or harmonize it in Phase 2.
19. numpy 1.26 floor: the approximations, Heston and Merton/MC components could not run 1.26 locally. The BS, FDM,
    statarb and IV components did (1.26.4). This audit then ran the full suite on numpy 1.26.4 / scipy 1.13.1:
    587 passed, 1 skipped, 2 xfailed. The declared scipy floor (1.11) was not available locally; CI covers it.

**Stale statements in the component reports** (checked here)

20. The BS report's "pre-existing defect": "σ = 0 American fallbacks in binomial, FDM and BAW return the European,
    below intrinsic". This was fixed concurrently by the FDM/binomial and approximations components. The σ = 0
    American put at S = 80 is now 20.0 in binomial, FDM, BAW and BjS.
21. The BS report's limitation "only black_scholes, Market and Option enforce check_lognormal_inputs" is out of
    date. Every pricer now validates; only the two Asian functions do not (item 1).
22. The Merton report's limitation "merton.price(S = 0, λ = 0) raises until the BS S = 0 change lands" is out of
    date. It now returns 95.1229 (K e^{−rT}).
