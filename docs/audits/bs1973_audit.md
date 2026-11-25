# Black-Scholes (1973) conformance audit — `models/black_scholes.py` and `vol/implied.py`

**Requirement set.** The merged Black-Scholes 1973 specification (decision D8):
`specs/SPEC_black_scholes_1973.md` (v1) together with `specs/SPEC_black_scholes_1973_v2.md` (v2), as corrected by
the BS-* entries in `specs/ERRATA.md` and by `docs/conventions.md`.
**Procedure.** v1 §6.1, all five steps.
**Code audited.**
- *After:* working tree of branch `spec-integration/phase-1`, 2026-11-23, version 0.2.0.
- *Before:* v0.1 at commit `4414b2d`.

**Companion audit:** `docs/audits/dlab_v0.1_audit.md` (library-wide defects).
**Phase 5 update (2026-11-24, v0.6.0, branch `spec-integration/phase-5`).** The four Phase 5 rows of §6 (corporate
liabilities, warrants, Figure 1, the hedging illustration and discrete-hedge study) are now met; §6 gives the test
evidence and the TRACEABILITY rows. Sections 1–5 are the Phase 1 audit and were not re-run.

## Summary

- **The closed form conforms to the paper exactly.**
  - At q = 0, `black_scholes.price` matches a re-implementation of eq. (13), eq. (14) (Δ = N(d₁)) and eq. (27) in
    its corrected form, with a difference of **0.0** on every one of the 420 q = 0 cells of an 840-cell lattice.
  - Put-call parity (eq. 25) holds to 9.8e-17 relative.
  - The PDE (eq. 7) holds to 3.7e-13 relative with the analytic Greeks.
  - The continuous dividend yield q is a deliberate generalization (Merton 1973). It is labelled in the module
    docstring.
- **v0.1 already met these properties on its live branch.** The same lattice run on `4414b2d` gives identical
  results. The v0.1 defects sat in the degenerate branches and the input handling, all fixed in Phase 1:
  - σ = 0 Greeks used spot moneyness with θ = ρ = 0 (BS-14);
  - S = 0 raised;
  - K ≤ 0, σ < 0 and T < 0 were silently priced;
  - θ at T = 0 was 0;
  - a NaN input could produce finite Greeks;
  - implied vol snapped in-band prices to σ = 0 (BS-10) and accepted scalar S, T, r, q only.
- **Spec statements that are wrong** (and where the code follows the ERRATA instead):
  - The θ notation tables (BS-03).
  - Maturity scaling with q held fixed (BS-05).
  - Monotonicity in T at r < 0 (BS-11).
  - C → S as σ√T → ∞ when q > 0 (BS-21).
  - The 1e-6 relative FD-Greek and PDE tolerances over the full lattice (BS-09).
  - The 1e-8 IV round trip at near-bound prices (BS-10).
  - Ω > 1 on cells where C underflows (BS-17).
- **Owner decisions.** Five deliberate deviations from v2 need owner sign-off (see the decisions section below):
  S = 0 accepted, K = 0 rejected, Γ = 0 at Dirac points, the vega convention at the σ = 0 kink, and NaN θ at
  T = 0, S = K.
- **Not in Phase 1 scope:**
  - Phase 3: exposure translation.
  - Phase 5: the corporate-liabilities module, warrants, Figure 1 and the hedging illustration (met in Phase 5,
    2026-11-24; see §6).
  - Phase 2: the result-level measure label, the b-fixed ρ, and the §9 invariants that this audit only verified
    numerically.

## Method (v1 §6.1)

1. **Map every public function and branch** to a paper equation or a labelled extension. See the table below.
2. **Check the q = 0 reduction numerically** against eqs. (13), (14) and (27-corrected), written out
   independently with `scipy.stats.norm`.
3. **Check the θ convention:** the API docstrings, the PDE identity, and −∂V/∂T from finite differences.
4. **Check the T → 0, σ → 0 and S → 0 limits** against v1 §3.7 and v2 §3.9.
5. **Run the invariants against the unmodified module.** This was done after the fact, on `git archive 4414b2d`,
   with the same script and interpreter as for the working tree (numpy 2.5.5 / scipy 1.18.1).
   - The audit lattice has 840 cells: S/K ∈ {0.5, 0.8, 0.9, 1, 1.1, 1.25, 2}, T ∈ {1/365, 0.05, 0.25, 1, 3},
     σ ∈ {5%, 20%, 40%, 80%}, r ∈ {−2%, 0, 5%}, q ∈ {0, 3%}, K = 100.
   - FD bumps are scaled per BS-09: h_S = 1e-3·S·σ√T, h_σ = 1e-4·σ, h_T = 1e-4·T, h_r = 1e-5.
   - Where a requirement has no regression test yet, the table cites this audit's measured number and names the
     phase that will add the test.

Test ids are relative to `src/dlab/tests/`. `[*]` means every parametrization.

## 1. Function and branch map (v1 §6.1 step 1)

| Function / branch | Paper reference | Classification |
|---|---|---|
| `price`, live branch, call: S e^{−qT} N(d₁) − K e^{−rT} N(d₂) | eq. (13); q from Merton (1973) | conforms (q = 0); **deliberate generalization** (q) |
| `price`, live branch, put: K e^{−rT} N(−d₂) − S e^{−qT} N(−d₁) | eq. (27), corrected form (v1 §2.5) | conforms |
| `greeks.delta` = w e^{−qT} N(w d₁) | eq. (14) | conforms |
| `greeks.gamma`, `vega`, `theta`, `rho` | standard calculus from (13); not printed in the paper (v1 §2.4) | conforms (q-generalized; v2 §3.5 formulas) |
| σ ≤ 1e-12 or S = 0 branch (forward moneyness) | v1 §3.7; v2 §3.9, §6.1 | v0.1 **defect** (BS-14) → fixed in Phase 1 |
| T ≤ 1e-12 branch (spot moneyness) | v1 §3.7; v2 §3.9 | price conforms; θ **defect** (0 instead of the limit) → fixed in Phase 1 |
| NaN branch | v2 §6.1 ("NaN propagation documented") | v0.1 **defect** (finite Greeks from NaN inputs) → fixed in Phase 1 |
| input validation (`check_right`, `check_lognormal_inputs`) | v2 §3.1 constraints, §6.1 edge cases | v0.1 **defect** (silent) → fixed in Phase 1, with the S = 0 deviation (D1 below) |
| `d1`, `d2` helpers | eq. (13) definitions | conform; floor σ and T at 1e-12 and do no limit handling (documented) |
| `vol.implied.implied_vol` | not in the paper (quoting convention, v1 §2.4); v1 §3.7, §9.4 | v0.1 **defects** (σ = 0 snap, scalar-only, band slack) → rewritten in Phase 1 |

## 2. Requirements — `black_scholes.py`

| # | Requirement (spec §) | Status | Evidence |
|---|---|---|---|
| R1 | q = 0 reduction reproduces eq. (13) (v1 §1.3, §6.1 step 2; v2 §3.4) | **met** (v0.1 too) | max \|dlab − eq. 13\| = 0.0 on 420 cells. `test_pricing_core.py::test_bs_known_value_hull`; `pricing/test_black_scholes_limits.py::test_live_branch_matches_independent_oracle[*]` |
| R2 | Δ = N(d₁) exactly at q = 0 (eq. 14; v1 §9.3; v2 §3.5, §9.2.3) | **met** (v0.1 too) | max \|Δ − N(d₁)\| = 0.0. `test_pricing_core.py::test_bs_analytic_greeks_match_bumps`; `catalog/test_bug_catalog.py::test_bug_01_delta_is_a_derivative_not_the_price[black_scholes]` |
| R3 | Put in the corrected eq. (27) form (v1 §2.5, §3.4; v2 §3.4) | **met** (v0.1 too) | max \|put − (K e^{−rT}N(−d₂) − S N(−d₁))\| = 0.0. See the typographical issues section; ERRATA BS-04 |
| R4 | Put-call parity, eq. (25), with carry, to 1e-12 (v1 §9.1; v2 §9.2.1) | **met** (v0.1 too) | max residual / (S e^{−qT} + K e^{−rT}) = 9.8e-17. `test_pricing_core.py::test_bs_put_call_parity` |
| R5 | Δ_call − Δ_put = e^{−qT} (v1 §9.1) | **met**; dedicated test → **Phase 2** | max error 1.1e-16 (this audit) |
| R6 | Generalized carry labelled as an extension (v1 §2.4; v2 §3.4) | **met** | module docstring and `Sources:` line ("Merton (1973) generalized carry") |
| R7 | θ convention documented at the API boundary and consistent with eq. (7) (v1 §6.1 step 3; v1/v2 §3.1 tables) | **met**; the spec tables are wrong (BS-03) | θ = w₂ = ∂V/∂t per calendar year = −∂V/∂T (docstring "Units"; conventions §2). ATM call θ −7.250495 equals −∂V/∂T (Richardson FD) to 6.8e-10. `catalog/test_theta_sign.py::*`; `pricing/test_black_scholes_limits.py::test_theta_sign_q0_call_negative_and_equals_minus_dVdT`; `::test_ms21_atm_put_theta_is_legitimately_positive` (MS-21) |
| R8 | PDE residual ≈ 0 (eq. 7; v2 §1.3, §9.2.2) | **met**; at σ = 0, **met after the Phase 1 fix** | Analytic Greeks: max \|θ + (r−q)SΔ + ½σ²S²Γ − rV\| / max(V, 1e-8 S) = 3.7e-13 (calls), 1.9e-12 (puts). FD of the closed form: 9e-11 to 3.5e-8 relative. At σ = 0, v0.1 gave −0.2189 (GP-14) and now gives 5.3e-16. `pricing/test_black_scholes_limits.py::test_pde_identity_holds_at_zero_and_positive_vol[*]`; `::test_gp14_pde_residual_at_quoted_point`. v2 §8's "< 1e-6 relative over the full lattice" is infeasible with fixed bumps (BS-09) |
| R9 | T → 0: price → payoff (v1 §3.7, §9.2; v2 §3.9) | price **met** (v0.1 too); θ at T = 0 **met after the Phase 1 fix** | Payoff exact; θ = w(qS − rK)·1[ITM], NaN at S = K (v0.1: 0). `pricing/test_black_scholes_limits.py::test_expiry_limits_use_spot_moneyness[*]`; `::test_expiry_theta_is_continuous_from_positive_T[*]`; `::test_ms20_vega_vanishes_and_gamma_diverges_as_T_to_0_at_strike`; `test_pricing_core.py::test_t_to_zero_and_sigma_to_zero_edges` |
| R10 | σ → 0 (T > 0): price → discounted forward intrinsic; Δ → e^{−qT}·1{S e^{−qT} > K e^{−rT}} (v1 §3.7; v2 §3.9, §6.1) | price **met** (v0.1 too); Greeks **met after the Phase 1 fix** | S=99, K=100, r=5%: v0.1 Δ = ρ = θ = 0; now Δ = 1, ρ = 95.1229, θ = −4.75615. `pricing/test_black_scholes_limits.py::test_bs14_sigma0_call_forward_itm_while_spot_otm`; `::test_ms13_sigma0_delta_uses_forward_moneyness`; `::test_sigma0_greeks_equal_forward_moneyness_limits[*]`; `::test_sigma0_at_forward_atm_kink_conventions[*]`. ERRATA BS-14, MS-13, GP-14 |
| R11 | σ√T guard branch with no discontinuity (v2 §3.10, §9.3 "σ√T = 1e-15", §10.3) | **met after the Phase 1 fix** | v0.1 Δ jumped 0.4995 → 0.9990 between σ = 1e-12 and 1e-11 (S = K, T = 0.05). Now continuous. σ = 1e-15 returns 3.877057549929 = forward intrinsic. `pricing/test_black_scholes_limits.py::test_no_jump_across_degenerate_sigma_threshold[*]`. The guard thresholds σ and T separately (σ ≤ 1e-12 → forward limit, T ≤ 1e-12 → expiry limit); both are the correct limits |
| R12 | S → 0 limit (v1 §3.7, §9.2; v2 §3.9) | **met after the Phase 1 fix** | v0.1 raised "spot must be positive". Now: call 0, put K e^{−rT} = 95.1229, put Δ = −e^{−qT}, no warnings. `pricing/test_input_policy_api.py::test_spot_zero_returns_limits_without_warnings[*]` |
| R13 | K → 0 limit (v1 §3.7, §9.2) | **deliberate deviation** (D2) | K = 0 raises ValueError (lognormal domain; conventions §5). The limit K → 0⁺ is continuous: K = 1e-12 gives 98.019867330674 vs S e^{−qT} = 98.019867330676 |
| R14 | Inputs S, K ≤ 0 or σ, T < 0 → ValueError (v2 §3.1, §6.1) | **met after the Phase 1 fix**, except S = 0 (D1) | v0.1 put: K = 0 → 0.0 (call 100.0 with warnings), K = −5 → NaN, σ = −0.2 → treated as 0, T = −1 → intrinsic. `pricing/test_input_policy_api.py::test_bs_rejects_out_of_domain_inputs[*]`; `::test_bs_rejects_one_bad_element_in_an_array[*]`; `::test_bs_rejects_unknown_right`; `catalog/test_bug_catalog.py::test_bug_02_dividend_yield_supported_and_invalid_inputs_raise[black_scholes]` |
| R15 | NaN propagation documented (v2 §6.1) | **met after the Phase 1 fix** | v0.1: a NaN K at T = 0 gave Δ = 0.5. Now NaN in, NaN out, no warning. `pricing/test_input_policy_api.py::test_nan_inputs_propagate_to_nan_outputs[*]` |
| R16 | Rational bounds max(S e^{−qT} − K e^{−rT}, 0) ≤ C ≤ S e^{−qT} and the put mirror; 0 ≤ Δ_c ≤ e^{−qT}, −e^{−qT} ≤ Δ_p ≤ 0, Γ ≥ 0, vega ≥ 0 (v1 §3.4, §9.2; v2 §3.9, §9.2.4) | **met**; dedicated lattice test → **Phase 2** | 0 violations on 840 cells for calls and puts (this audit). The tighter discounted bound is used, not Figure 1's line B (BS-20). Chain-level: `test_models_and_statarb.py::test_rational_bounds_pass_for_bs_and_catch_violation` |
| R17 | C increasing in T, r, σ (v1 §3.4, §9.2; v2 §3.9, §9.2.6) | **met where the claim is true**; the spec claim is false for r < 0 (BS-11); test → **Phase 2** | ρ > 0 and vega > 0 on all cells. ∂C/∂T ≥ 0 on every q ≤ 0 ≤ r cell, but < 0 on 34 q = 0, r < 0 cells, e.g. −2.0388 at S=150, K=100, r=−2%, σ=10%, T=1, as BS-11 predicts. A spec error, not a code defect |
| R18 | C → S as σ√T → ∞ (v1 §3.4, §9.2) | **met in the corrected form** (BS-21); test → **Phase 2** | σ = 50, T = 1, q = 2%: 98.0198673307 = S e^{−qT} (the limit is S e^{−qT}, not S) |
| R19 | Maturity-scaling invariance price(T, r, σ²) = price(λT, r/λ, σ²/λ) (v1 §3.4, §9.1) | **met in the corrected form** (BS-05); test → **Phase 2** | Scaling q → q/λ as well: max difference 4.3e-14 for λ ∈ {0.25, 2, 10}. With q held fixed (the spec's literal form): differences up to 95.6 on q > 0 cells |
| R20 | Elasticity Ω = SΔ/C > 1 for calls (v1 §9.3; v2 §3.6, §9.2.5) | **met** on cells where C is representable (BS-17); Ω output itself → **Phase 3** | 0 violations on the 364 q = 0 cells with C > 1e-12 S; 56 cells masked because C underflows. Also 0 on the q > 0 cells |
| R21 | μ-independence: no drift parameter on the Q side (v1 §9.3) | **met** | Signature `(S, K, T, r, sigma, q=0.0, right='call', greeks=False)` |
| R22 | Deep ITM/OTM (\|d\| > 40, v1; > 10, v2 §9.3): no overflow or NaN (v1 §3.7, §9.2) | **met** | S = 1e-6 and 1e6 (K = 100, σ = 5%): prices 0 and 999 904.877, Δ 0 and 1, finite and without warnings. The live branch evaluates d and lets `norm.cdf` saturate rather than branching to the limits, which does not overflow. Puts use N(−d) directly, never 1 − N(d) (BS-19) |
| R23 | Analytic Greeks match central differences (v1 §9.4 "≤ 1e-6 relative"; v2 §3.5, §8) | **met with the BS-09 tolerance policy** | Δ, vega, θ and ρ within atol + 1e-6\|ref\| on all 840 cells (max errors 1.1e-7, 2.2e-7, 4.0e-7, 1.8e-6). Γ within 1e-6/S + 1e-5\|ref\| on 831 cells; the other 9 are cells where the analytic Γ ≤ 3.4e-16 and the FD reference is rounding noise (≤ 1.0e-7). `test_pricing_core.py::test_bs_analytic_greeks_match_bumps`; `pricing/test_black_scholes_limits.py::test_live_branch_matches_independent_oracle[*]` |
| R24 | Relative bumps, never absolute (v2 §3.5; v1 §9) | **met** (numerical-Greek engines) | `catalog/test_bug_catalog.py::test_bug_12_greeks_homogeneous_under_scaling[*]`; the BS Greeks themselves are analytic |
| R25 | Golden value S=K=100, r=5%, σ=20%, T=1 → 10.4506 (v2 §7 Proposed 7; ERRATA claim M10, verified) | **met**; pinned test → **Phase 2** (golden values) | 10.450583572185565 (this audit); Hull 4.759422 is pinned by `test_pricing_core.py::test_bs_known_value_hull` |
| R26 | Broadcast over (S, K, T, σ, r, q), no Python loops (v1 §3.7; v2 §3.10, §6.1) | **met** | `pricing/test_input_policy_api.py::test_broadcasting_over_all_inputs_with_mixed_regimes` (mixed degenerate and live cells in one call) |
| R27 | Scalar in ⇒ scalar out (v2 §5.3) | **partly met** → **Phase 2** (`_util.arrays.maybe_scalar`) | Returns a 0-d `ndarray` (behaves as a scalar; `float()` is exact) |
| R28 | d₁, d₂ computed once, φ(d₁) once (v2 §6.1) | **met** | code inspection |
| R29 | Φ from scipy, never a hand-rolled polynomial (v1 §3.7; v2 §3.10) | **met** | `scipy.stats.norm` |
| R30 | Every output labelled Q or P (v1 §1.2) | **not in Phase 1 scope → Phase 2** (`PricingResult.measure`) | The `bs.price` diagnostics have no `measure` key today (`model`, `n_zero_vol_limit`, `n_zero_spot_limit`, `n_expiry_limit`) |
| R31 | Cross-checks against CRR, MC (3·SE) and FDM (v1 §9.4; v2 §9.4) | **met** | `test_pricing_core.py::test_crr_converges_to_bs_and_lr_faster`; `::test_mc_within_3se_and_martingale`; `::test_mc_put_branch_too`; `::test_fdm_converges_to_bs_all_schemes_cn_tightest`; `catalog/test_bug_catalog.py::test_bug_04_calls_and_puts_through_every_mc_estimator_branch` |
| R32 | Existing tests stay green (v1 §6.1 validation, §8) | **met** | All legacy tests pass unchanged. The spec's "43 tests" count was stale (BS-23) |
| R33 | ρ conventions (not in the specs; conventions §2) | q-fixed ρ **met**; b-fixed ρ = −τV → **Phase 2** (MS-15) | docstring "Limitations" |

## 3. Requirements — `vol/implied.py`

| # | Requirement (spec §) | Status | Evidence |
|---|---|---|---|
| I1 | IV round trip σ → price → σ within 1e-8, including near-bound prices (v1 §9.4) | **met after the Phase 1 fix, in the BS-10 corrected form** (σ round trip where vega > 1e-6 S; price round trip ≤ 1e-12 S elsewhere) | **v0.1:** returned σ = 0 whenever p ≤ lower + 1e-12; S=100, K=125, T=1/365, price 1.8e-27 (true σ = 0.4) gave **0.0**. **Now:** 0.4000000000. On this audit's 840-cell lattice, max σ error 4.7e-11 (calls) and 2.3e-11 (puts) over the 574 well-conditioned cells each; price round trip ≤ 1.4e-16·S on the other 266. Plan grid ≤ 7.1e-12 (component). `vol/test_implied_vol.py::test_sigma_round_trip_where_vega_is_material_on_acceptance_grid`; `::test_price_round_trip_where_vega_is_negligible_on_acceptance_grid`; `::test_tiny_otm_price_is_solved_not_snapped_to_zero`; `::test_price_exactly_at_lower_bound_returns_zero_with_code`; `::test_price_inside_old_snap_window_is_solved`; `::test_wide_random_inputs_meet_conditioning_bound` |
| I2 | Check the bracket against a rational-bounds pre-check (v1 §3.7) | **met after the Phase 1 fix** | **v0.1:** Brent on σ ∈ [1e-8, 10] (roots above 10 → NaN), with a band test that allowed 1e-12 slack on both sides. **Now:** the MS-12 band (A−B)⁺ ≤ C < A, (B−A)⁺ ≤ P < B is checked first, with reason codes. The search runs in total vol s = σ√T ≤ 50 with a per-element bracket starting at the inflection point s_c = √(2\|x\|), plus a Brent fallback on a verified sign change. `vol/test_implied_vol.py::test_outside_band_is_nan_with_reason_codes`; `::test_deep_itm_put_above_spot_is_inside_put_band`; `::test_brent_fallback_recovers_when_newton_budget_exhausted`; `test_models_and_statarb.py::test_implied_vol_round_trip_and_guards`. ERRATA MS-12, MS-16 |
| I3 | Failures return NaN, never a garbage root (conventions §5) | **met after the Phase 1 fix** | Out-of-band NaN was already in force in v0.1, but the σ = 0 snap returned a wrong in-band root. Now NaN plus a code (`below_lower_bound`, `above_upper_bound`, `near_upper_bound`, `expired`, `nan_input`, `overflow`, `no_convergence`) via `return_info=True`. `vol/test_implied_vol.py::test_expired_and_nan_inputs_have_codes`; `::test_info_structure_for_scalar_and_array_inputs` |
| I4 | Vectorized end to end (v1 §3.7) | **met after the Phase 1 fix** | v0.1: scalar S, T, r, q (arrays → TypeError). Now everything broadcasts, including an array `right`. `vol/test_implied_vol.py::test_array_S_T_r_q_broadcast_against_strikes`; `::test_scalar_loop_and_vectorized_call_agree`; `::test_vectorized_speed_at_least_50x_old_on_10k_options` (1.28 µs/option vs 1.9–3.7 ms) |
| I5 | Input policy (v2 §6.1; conventions §5) | **met after the Phase 1 fix** | v0.1 returned NaN for T < 0, S < 0, K ≤ 0. Now ValueError. `vol/test_implied_vol.py::test_invalid_domain_raises[*]`; `::test_invalid_right_raises_for_string_and_array` |
| I6 | Independence from the pricer under audit | **met** (Phase 1 design) | `implied_vol` evaluates its own normalized Black function. It no longer imports `black_scholes`, so this audit's round trips are not circular |
| I7 | Scope: European BSM with continuous q | **met**; American / discrete-dividend inversion not planned; normal (Bachelier) IV → **Phase 8** | module docstring "Limitations" |
| I8 | Measure: IV inherits the measure of the input price (v1 §1.2) | documented, not encoded → **Phase 2** (measure labels) | module docstring "Purpose" |

## 4. Paper typographical issues (v1 §2.5) and how the code treats them

| Issue | What the specs say | Verification | Code treatment |
|---|---|---|---|
| **Eq. (27) discount factor.** v1 says the paper prints the put's strike term as c·e^{−rt*}N(−d₂), which is inconsistent with eqs. (13)/(25)/(26); the corrected form is c·e^{r(t−t*)}N(−d₂). v2 presents eq. (27) without a caveat | ERRATA **BS-04**: **unverifiable**. There is no PDF in the repo. The repo's paper note (`docs/papers/1973-black-scholes-pricing-of-options.md`) records the corrected form, and the two coincide at t = 0. Downgrade v1's claim to "possible misprint; confirm against the PDF" | The put equals K e^{−rT}N(−d₂) − S N(−d₁) (q = 0) with a difference of 0.0 on the lattice, and parity holds to 9.8e-17 | `price` implements P = K e^{−rT}N(−d₂) − S e^{−qT}N(−d₁) with T = t* − t, i.e. the corrected, parity-consistent form. No action |
| **Figure 1, line B.** Drawn as intrinsic S − K, while the tighter rational lower bound for a European call is S − K e^{−rT} | ERRATA **BS-20**: v2 §3.9 mislabels the discounted bound as "the paper's lines A and B". v2 §4.1 itself plots S − K | — | Bounds are checked with the tighter discounted bound: `diagnostics.rational_bounds_report` (`call_lower_bound` = max(S e^{−qT} − K e^{−rT}, 0)); the IV band (A − B)⁺; R16. Figure 1 is **Phase 5**: draw line B as printed (S − K) and overlay S − K e^{−rT}, labelled as the tighter bound (v1 §4.1) |
| *Related notation error (not a paper typo).* Both specs' §3.1 tables say "trader θ = −w₂" | ERRATA **BS-03**: wrong. w₂ = ∂C/∂t is already the trader's θ, and v1 §3.4's own θ formula is w₂ | R7 | θ = ∂V/∂t per calendar year = −∂V/∂T, documented in the module docstring and conventions §2 |

## 5. Deliberate deviations and decisions for the owner (v1 §10; v2 §10.4)

- **D1. S = 0 is accepted and returns the limits** (call 0, put K e^{−rT}). This follows conventions §5 and plan
  §1.5. v2 §6.1 asks for ValueError at S ≤ 0; v1 §3.7 supports the limit. The two drafts disagree (a
  reader-flagged inconsistency in ERRATA), and the plan resolved it in favour of the limits.
- **D2. K = 0 raises ValueError** (lognormal domain). This departs from v1 §9.2's "K → 0" limit test; the limit
  K → 0⁺ is continuous (R13).
- **D3. Γ is reported as 0 at Dirac points** (the σ = 0 forward-ATM kink; T = 0 at S = K), with a
  `diagnostics["warnings"]` entry. The alternative is NaN. The legacy test
  `test_pricing_core.py::test_t_to_zero_and_sigma_to_zero_edges` asserts 0.
- **D4. At the exact σ = 0 forward-ATM kink, vega is returned as its σ → 0⁺ limit** S e^{−qT}√T φ(0). Δ, θ and
  ρ take the half value.
- **D5. θ at T = 0, S = K (σ > 0) is NaN** (divergent), with a diagnostic. With σ = 0 at T = 0, S = K it is
  finite: ½w(qS − rK).
- **Gating.** v1 §10 asks for "findings report first, then authorized fixes". The Phase 1 fixes were authorized by
  the approved plan (§1.2 row "black_scholes.py", and the Phase 1 scope). This document is the findings report for
  the phase-end owner review.

## 6. Not in Phase 1 scope → plan phase

The Status column was added at the Phase 5 close-out (2026-11-24). The Phase 5 rows give the evidence (test node ids
under `src/dlab/tests/`, figures under `docs/figures/bs1973/`) and their `docs/TRACEABILITY.md` rows; the Phase 2 and
Phase 3 rows were not re-audited here.

| Spec content | Spec § | Plan phase | Errata to apply | Status (Phase 5 close-out) |
|---|---|---|---|---|
| Corporate liabilities: equity as a call, risky debt, default discount (= BS put on assets), credit spread, coupon-bond refusal | v1 §3.5, §6.2, §9.5; v2 §3.7, §6.3 | **P5** (`structural/`) | BS-06, BS-12, BS-15, BS-19, BS-25 | **Met** (TR-P5-27): `dlab.structural.structural_value` — E = BS_call(V, F), discount = BS_put(V, F) computed directly, D = F e^{−rT}N(d2) + V·N(−d1), E + D = V, log1p credit spread. Evidence: `structural/test_structural_value.py::test_golden_base_case_catalog_bs_c10`, `structural/test_structural_value.py::test_value_identities_on_a_small_grid`, `structural/test_structural_numerics.py::test_bs25_grid_has_no_negative_discount_debt_or_spread`, `structural/test_structural_limits.py::test_bs06_insolvent_discount_tends_to_the_shortfall_not_zero`, `structural/test_structural_statics.py::test_debt_per_unit_face_strictly_decreasing_where_debt_is_risky`, `structural/test_structural_statics.py::test_higher_asset_volatility_moves_value_to_stockholders`, `structural/test_coupon_refusal.py::test_any_coupon_specification_is_refused`. Deferred: a payout yield on firm assets, so the paper's "larger dividends favour stockholders" static is not implemented (TR-P5-52) |
| Warrant dilution: paper case and general λ = n/(n+m) fixed point | v1 §3.5, §6.3; v2 §3.8, §6.4 | **P5** | BS-01, BS-02, BS-13, BS-18, BS-22 | **Met** (TR-P5-28): `dlab.structural.warrant_price` (general dilution), `warrant_price_doubling` and `warrant_price_from_equity` (paper case). Evidence: `structural/test_warrants.py::test_bs01_doubling_case_and_the_equity_route`, `structural/test_warrants.py::test_bs13_general_rule_m_over_n_3`, `structural/test_warrants.py::test_non_increasing_in_dilution_bs18`, `structural/test_warrants.py::test_small_dilution_first_order_expansion_bs22`, `structural/test_warrants.py::test_zero_dilution_is_black_scholes_exactly`, `structural/test_warrant_battery.py::test_stress_grid_against_the_oracle_brent`, `structural/test_warrant_conditioning.py::test_large_dilution_is_accurate_or_refused`. Deferred: warrant Greeks |
| Exposure translation: Δ-notional, Ω, β_opt = Ω·β_u, dollar gamma, aggregation | v1 §3.6, §6.4; v2 §3.6, §5.2 | **P3** (`exposure.translate`, `exposure.aggregation`) | BS-08 (dollar-gamma default n·M·½Γ(0.01S)²), BS-17 | P3 (see `docs/TRACEABILITY.md`) |
| Parity residual as a mark-quality diagnostic (European only) | v1 §3.6; v2 §6.2 | **P3** (`exposure.quality`) | — | P3 (see `docs/TRACEABILITY.md`) |
| Figure 1 replication | v1 §4.1; v2 §4.1 | **P5** | BS-11, BS-20, BS-21 | **Met** (TR-P5-29): `dlab.viz.bs1973.bs73_figure1_data` and `plot_bs73_figure1` at chosen parameters (r 5%, σ 30%, T 1.5 / 0.75 / 0.25, K 20; the paper states none, footnote 4); line B drawn as printed (S − K)+, the tighter bound (S − K e^{−rT})+ dashed. Evidence: `viz/test_bs1973_plot_data.py::test_figure1_values_match_the_appendix_a_goldens`, `viz/test_bs1973_plot_data.py::test_figure1_tighter_offsets_and_bounds_match_the_oracle`, `viz/test_bs1973_plot_data.py::test_figure1_shape_statements_on_the_dense_grid`, `viz/test_bs1973_figures.py::test_figure1_draws_curves_bounds_and_tighter_bounds`, `viz/test_bs1973_notebook.py::test_figure1_values_equal_the_goldens`. Output: `docs/figures/bs1973/bs73_f1_option_value.png` |
| Hedging illustration and discrete-hedging simulation | v1 §4.2; v2 §4.2, §6.5 | **P5** | BS-07, BS-16, BS-24 | **Met** (TR-P5-13, TR-P5-29): the illustration at σ = 0.6894665655 (Δ = ½ at S = 15, K = 20, r 5%, T 1; the paper's $5 / $4.25 are not targets, BS-24) and the discrete-hedge study `dlab.varswaps.hedge_error_study` (short-option hedger, P&L future value at T). Evidence: `viz/test_bs1973_plot_data.py::test_illustration_chosen_parameters_match_the_goldens`, `viz/test_bs1973_plot_data.py::test_illustration_asymmetry_is_third_order`, `varswaps/test_hedge_error_study.py::test_bs73_hedge_error_slope_is_one_half`, `varswaps/test_hedge_error_study.py::test_bs73_mean_and_sd_vanish_with_rebalancing`, `varswaps/test_hedge_error_study.py::test_q_mean_pnl_is_zero_at_mu_equal_r`, `varswaps/test_hedge_error_study.py::test_q_mean_pnl_is_zero_when_q_is_nonzero`, `viz/test_bs1973_plot_data.py::test_convergence_slope_is_one_half`. Outputs: `docs/figures/bs1973/bs73_hedging_illustration.txt`, `docs/figures/bs1973/bs73_hedging_convergence.png` |
| Higher-order Greeks, `vega_kind`, measure label, b-fixed ρ | v2 §3.5; v1 §1.2 | **P2** (`greeks.bsm`, `core.result`) | MS-15 | P2 (see `docs/TRACEABILITY.md`) |
| Regression tests for the invariants this audit only verified numerically (R5, R16–R19, R25) | v1 §9.1–9.2; v2 §9.2 | **P2** (`greeks.bsm` identity / PDE / golden-value suite) | BS-05, BS-09, BS-11, BS-21 | P2 (see `docs/TRACEABILITY.md`) |
| Day count ACT/365F helpers | v1 §7; v2 §7 | **P2** (`core.daycount`) | — | P2 (see `docs/TRACEABILITY.md`) |
