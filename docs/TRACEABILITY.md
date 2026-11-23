# TRACEABILITY — research source → equation → code → test → output

**Purpose.** Every implemented piece of mathematics in `dlab` is traceable from its research source to the function
that implements it, the tests that validate it, and the artifact it produces. Maintained by every change
(definition of done in `AGENTS.md`); checked mechanically by `tools/trace_check.py`, which also runs inside the
test suite (`src/dlab/tests/infra/test_traceability.py`).

**Columns.**
- **ID**: stable row id (`TR-<area>-NN`).
- **Source**: spec § / paper equation / project doc.
- **Errata**: ids in `specs/ERRATA.md` that change what the source says.
- **Function**: dotted path(s), separated by `;`.
- **Tests**: pytest node ids (`<file under src/dlab/tests>::<test>`), separated by `;`.
- **Output**: figure or fixture path, or `—`.
- **Tag**: `R-exact` (exact paper replication), `R-approx` (approximate replication), `M` (established method), `X` (project extension), `H` (heuristic), `INFRA`.
- **Status**: `implemented` · `partial` (known open defects or errata — see note) · `planned (Pn)` · `deferred`.

`trace_check.py` verifies `implemented` and `partial` rows: each function must import and each test must exist.

---

## Baseline — library as of commit 70101d3 (original ROADMAP Phase 1 + measures)

| ID | Source | Errata | Function | Tests | Output | Tag | Status |
|---|---|---|---|---|---|---|---|
| TR-BASE-01 | Black-Scholes (1973) Eq. 13; Merton (1973) generalized carry; SPEC_black_scholes_1973 §3.4–3.5; SPEC_DERIVATIVES_LAB §3.1 | BS-03, BS-09 | `dlab.models.black_scholes.price`; `dlab.models.black_scholes.d1`; `dlab.models.black_scholes.d2` | `test_pricing_core.py::test_bs_put_call_parity`; `test_pricing_core.py::test_bs_known_value_hull`; `test_pricing_core.py::test_bs_analytic_greeks_match_bumps`; `test_pricing_core.py::test_t_to_zero_and_sigma_to_zero_edges` | — | M | partial — σ=0, T>0 Greeks use spot moneyness (fix P1) |
| TR-BASE-02 | Cox-Ross-Rubinstein (1979); Leisen-Reimer (1996); SPEC_DERIVATIVES_LAB §3.2 | — | `dlab.models.binomial.price` | `test_pricing_core.py::test_crr_converges_to_bs_and_lr_faster`; `test_pricing_core.py::test_binomial_european_parity`; `test_models_and_statarb.py::test_american_orderings`; `test_models_and_statarb.py::test_american_call_no_dividend_equals_european` | — | M | partial — scalar S/T/σ only; steps<3 with greeks (P1) |
| TR-BASE-03 | SPEC_DERIVATIVES_LAB §3.3 (exact GBM MC, antithetic, control variates, Asians) | MS-05 | `dlab.models.monte_carlo.price`; `dlab.models.monte_carlo.asian_price`; `dlab.models.monte_carlo.geometric_asian_closed_form` | `test_pricing_core.py::test_mc_within_3se_and_martingale`; `test_pricing_core.py::test_mc_put_branch_too`; `test_pricing_core.py::test_variance_reduction_actually_reduces`; `test_pricing_core.py::test_asian_arithmetic_cv_and_geometric_cf` | — | M | partial — CRN gamma noisy, no Greek SE (P1) |
| TR-BASE-04 | SPEC_DERIVATIVES_LAB §3.4 (log-space θ-scheme, Rannacher, American projection) | MS-06 | `dlab.models.finite_difference.price` | `test_pricing_core.py::test_fdm_converges_to_bs_all_schemes_cn_tightest`; `test_pricing_core.py::test_fdm_parity_and_put` | — | M | partial — Dirichlet BC uses calendar time (P1) |
| TR-BASE-05 | Barone-Adesi & Whaley (1987); Bjerksund-Stensland (1993); SPEC_DERIVATIVES_LAB §3.5 | MS-07, MS-14, ME-08 | `dlab.models.approximations.price` | `test_models_and_statarb.py::test_approximations_vs_lattice_grid`; `test_models_and_statarb.py::test_baw_call_b_ge_r_is_european` | — | R-approx | partial — BAW call at r=0; b≥r shortcut for r<0; no bracket fallback (P1) |
| TR-BASE-06 | Merton (1976) jump-diffusion; SPEC_DERIVATIVES_LAB §3.6 | MS-03, MS-17 | `dlab.models.merton.price`; `dlab.models.merton.price_mc`; `dlab.models.merton.m_from_mu_j`; `dlab.models.merton.mu_j_from_m` | `test_models_and_statarb.py::test_merton_reduces_to_bs_when_no_jumps`; `test_models_and_statarb.py::test_merton_series_vs_exact_mc`; `test_models_and_statarb.py::test_merton_parity_and_smile`; `test_models_and_statarb.py::test_merton_truncation_mass_reported` | — | R-exact | partial — truncation cap uses λT, weights underflow for λ'T>700 (P1) |
| TR-BASE-07 | Heston (1993) Eq. 17–18 (stable CF, Albrecher et al. 2007); SPEC_heston_pq_box_rates §3.3–3.4 | HP-01, DO-01, MS-08, MS-19 | `dlab.models.heston.price`; `dlab.models.heston.price_mc` | `test_models_and_statarb.py::test_heston_parity`; `test_models_and_statarb.py::test_heston_degenerates_to_bs_when_vol_deterministic`; `test_models_and_statarb.py::test_heston_cf_vs_full_truncation_mc`; `test_models_and_statarb.py::test_heston_skew_sign_follows_rho`; `test_models_and_statarb.py::test_heston_delta_analytic_matches_bump` | — | R-exact | partial — fixed quadrature wrong for short T and deep strikes (P1) |
| TR-BASE-08 | Black-Scholes inversion; SPEC_DERIVATIVES_LAB §3.7 | MS-12 | `dlab.vol.implied.implied_vol` | `test_models_and_statarb.py::test_implied_vol_round_trip_and_guards` | — | M | partial — scalar S/T/r/q; slow; IV=0 near bound (P1) |
| TR-BASE-09 | Merton (1973) Part I, Theorems 1–8; SPEC_MERTON_1973 §3.2 (B1–B21 subset) | ME-09, ME-11, ME-14 | `dlab.diagnostics.rational_bounds_report` | `test_models_and_statarb.py::test_rational_bounds_pass_for_bs_and_catch_violation` | — | R-exact | partial — convexity on non-uniform strikes; NaN S/T defaults (P1); full battery (P5) |
| TR-BASE-10 | docs/p-vs-q-measures.md §3–§7; Breeden-Litzenberger (1978); CBOE VIX methodology; Heston (1993) Eq. 27 | VS-03, HP-09 | `dlab.measures.q_density_from_calls`; `dlab.measures.p_density_lognormal`; `dlab.measures.fear_ratio`; `dlab.measures.model_free_implied_variance`; `dlab.measures.variance_risk_premium`; `dlab.measures.heston_p_to_q`; `dlab.measures.heston_q_to_p` | `test_measures.py::test_bl_density_recovers_lognormal`; `test_measures.py::test_bl_flags_butterfly_arbitrage`; `test_measures.py::test_fear_ratio_matches_closed_form_likelihood_ratio`; `test_measures.py::test_mfiv_recovers_sigma_squared_in_bs_world`; `test_measures.py::test_vrp_arithmetic_and_provenance`; `test_measures.py::test_heston_eq27_transforms`; `test_measures.py::test_bl_on_heston_prices_is_a_proper_density` | — | M | implemented |
| TR-BASE-11 | docs/statistical-arbitrage.md §3 (hedge-ratio ladder) | — | `dlab.statarb.ols_hedge_ratio`; `dlab.statarb.rolling_ols`; `dlab.statarb.KalmanHedgeRatio`; `dlab.statarb.quantile_hedge_ratio`; `dlab.statarb.tls_hedge_ratio`; `dlab.statarb.iv_2sls`; `dlab.statarb.half_life`; `dlab.statarb.hedge_ratio_report` | `test_models_and_statarb.py::test_ols_recovers_beta_and_flags_cointegration`; `test_models_and_statarb.py::test_engle_granger_rejects_independent_walks`; `test_models_and_statarb.py::test_kalman_tracks_drifting_beta`; `test_models_and_statarb.py::test_quantile_median_close_to_ols_symmetric_noise`; `test_models_and_statarb.py::test_tls_fixes_eiv_attenuation`; `test_models_and_statarb.py::test_half_life_and_report_shape` | — | M | partial — Kalman initialization has look-ahead (P1) |
| TR-BASE-12 | DESIGN.md principle 1 (one pricing contract) | — | `dlab.api.price` | `test_models_and_statarb.py::test_dispatcher_and_style_routing` | — | INFRA | partial — `Market.sigma=None` gives silent NaN (P1) |

## Phase 0 — governance & hygiene

| ID | Source | Errata | Function | Tests | Output | Tag | Status |
|---|---|---|---|---|---|---|---|
| TR-P0-01 | IMPLEMENTATION_PLAN §1.2 (numpy floor break, commit 70101d3); bug catalog #14 | — | `dlab._util.compat.trapezoid`; `dlab._util.compat.require_extra` | `infra/test_validation_helpers.py::test_trapezoid_matches_closed_form_on_both_numpy_majors`; `infra/test_validation_helpers.py::test_require_extra_names_the_extra`; `infra/test_repo_hygiene.py::test_no_version_fragile_numpy_apis`; `infra/test_repo_hygiene.py::test_optional_dependencies_stay_at_the_edges` | — | INFRA | implemented |
| TR-P0-02 | IMPLEMENTATION_PLAN §5 (tolerance policy) | TOL (all specs) | `dlab.tests._helpers.assert_close`; `dlab.tests._helpers.assert_mc_within`; `dlab.tests._helpers.bonferroni_z`; `dlab.tests._helpers.loglog_slope`; `dlab.tests._helpers.independent_seeds` | `infra/test_validation_helpers.py::test_assert_close_rejects_nan_and_exact_equality_requests`; `infra/test_validation_helpers.py::test_bonferroni_threshold_values`; `infra/test_validation_helpers.py::test_mc_band_slope_and_seeds` | — | INFRA | implemented |
| TR-P0-03 | IMPLEMENTATION_PLAN §6 | — | `dlab.__init__` | `infra/test_repo_hygiene.py::test_public_facade_exports`; `infra/test_traceability.py::test_traceability_matrix_is_consistent` | `docs/TRACEABILITY.md` | INFRA | implemented |

## Phase 1 — foundation correctness (planned; rows become `implemented` as they land)

| ID | Source | Errata | Function | Tests | Output | Tag | Status |
|---|---|---|---|---|---|---|---|
| TR-P1-01 | BSM σ→0 limits (forward moneyness); SPEC_DERIVATIVES_LAB §3.1; SPEC_GREEK_PNL §6 A1 | BS-14, MS-13, GP-14 | `dlab.models.black_scholes.price` | — | — | M | planned (P1) |
| TR-P1-02 | Barone-Adesi & Whaley r→0 limit (M/K → 2/(σ²T)); Merton (1973) Theorem 2 gate | MS-07, MS-14, ME-08 | `dlab.models.approximations.price` | — | — | R-approx | planned (P1) |
| TR-P1-03 | Heston CF quadrature: adaptive cutoff + graded panels; Lewis (2001) independent oracle | DO-01, HP-01, HP-11, MS-08, MS-19 | `dlab.models.heston.price` | — | — | M | planned (P1) |
| TR-P1-04 | Kalman filter point-in-time initialization; one-step-predicted β | MS-24 | `dlab.statarb.KalmanHedgeRatio` | — | — | M | planned (P1) |
| TR-P1-05 | FDM Dirichlet BC at time-to-expiry τ; explicit-scheme stability guard | MS-06, MS-22 | `dlab.models.finite_difference.price` | — | — | M | planned (P1) |
| TR-P1-06 | Rational bounds: slope-difference convexity; S/T handling | ME-11, ME-14 | `dlab.diagnostics.rational_bounds_report` | — | — | R-exact | planned (P1) |
| TR-P1-07 | Merton series: log-space Poisson weights, λ'T cap | MS-03 | `dlab.models.merton.price` | — | — | R-exact | planned (P1) |
| TR-P1-08 | Vectorized implied vol (Newton + Brent fallback, vega-aware bound rule) | MS-12, BS-10 | `dlab.vol.implied.implied_vol` | — | — | M | planned (P1) |
| TR-P1-09 | Bug catalog #1–#15 named regression tests (docs/option-pricing-models.md §12) | — | — | — | — | INFRA | planned (P1) |

> Errata ids above refer to `specs/ERRATA.md`. Where a planned row's errata list is incomplete, the implementer
> adds the missing ids when the row moves to `implemented`.

## Spec-internal phases → plan phases (approximate)

| Spec | Spec Phase 1 | Spec Phase 2 | Spec Phase 3 | Spec Phase 4 |
|---|---|---|---|---|
| DEFINED_OUTCOME | P4 | P4 | P6 (QuoteLadder), P5 (Algorithm E) | P4 |
| GREEK_PNL | P2 + P3 | P3 | P7 / deferred (events, recalibration, SQL) | P3 |
| GREEKS (tracks G/A/D/V) | G→P2, A core→P3, V core→P6 | P3, P6 | P6, deferred (EGARCH/APARCH/DCC) | P8 |
| BLACK_SCHOLES_1973 (+v2) | P1 (audit) | P1, P2 | P3 (exposure), P5 (structural) | P5 |
| MERTON_1973 | P1 (fixes), P5 | P5 | P5 | P5 |
| DERIVATIVES_LAB | done / P1 | P7 | P3, P8, deferred | deferred, P8 |
| HESTON_PQ_BOX | P1, P7 | P7 | P5 (MFIV), P6 (VRP), P7 (box) | P8 |
| VARIANCE_SWAPS | P5 | P5 | P7 (convexity) | P5, P7 |
| ROUGH_VOLATILITY | P6 | P6 | P6 | deferred (real RV data) |
| BACHELIER_1900 | P8 | P8 | P8 | P8 |
| MARKOWITZ_1952 | P8 | P8 | deferred | P8 |
