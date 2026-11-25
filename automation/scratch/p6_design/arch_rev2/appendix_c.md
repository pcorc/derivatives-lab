
## Appendix C. Critique log (Revision 2)
The architect re-verified every blocker and major before applying it. Verdicts: **Applied**, **Applied (modified)**
(the defect is fixed by a different means, with the reason given) and **Rejected** (with evidence). Nothing was
rejected outright. One part of one major was replaced by a stronger check (F-M5). Scripts: `p6_design/arch_rev2/`;
the critics' probes are in `p6_design/critic/`.

### C.1 Blockers
| id | critique | verification | verdict and where |
|---|---|---|---|
| C-B1 | RF8 (literal 1/5, 1/20 divisors) contradicts G28 (6/21-term means) | y = 0..29, t = 29: literal 31.8 / 19.95, means 26.5 / 19.0, Corsi 27.0 / 18.5 (`zb_check.py`). Spec §3.7 lines 333–338 prescribe the literal divisors; RV-21 says only the windows change forecasts | **Applied.** Spec-literal regressors stored (replication first). G28 now asserts 31.8 / 19.95, and paper-literal forecasts equal the means variant to rtol 1e-12 (RF8, §8.2, Appendix A) |
| F-B1 | SLSQP / `log` RuntimeWarnings break the G10 `-W error::RuntimeWarning` gate | `fa2b_warn_seeds.py` re-run on venv126 (numpy 1.26.4, scipy 1.11.4): the clip warning appears in 36/40 fits (sum objective) and 17/40 (mean objective); `fa2_warn.py` with `errstate` gives 0 numpy warnings | **Applied.** VF4: `errstate`, finite penalty 1e12, `LinearConstraint`, `catch_warnings(record=True)` recorded in `diagnostics["optimizer_warnings"]`; the same `errstate` rule for QLIKE / E12 / law tails / log-RV; builders run `-W error` before every gate (§13.3); a warning-safety acceptance row (§5.4) |
| F-B2 | `RFSVForecaster(lookahead="paper")` cannot see the whole sample; evaluation `point_in_time` can mislabel full-sample parameters | VF7 slicing makes it impossible by construction. Rev 1 §6.1 froze every forecaster (AR / HAR included) under the evaluator's paper mode, unlike the reader's horse race (whole-sample Ĥ, rolling benchmarks) | **Applied.** The paper look-ahead moved to `backtest(lookahead="paper")` and `RFSVProvider(lookahead="paper")`. `RFSVForecaster` has no `lookahead` and requires `params_provenance` with given H, ν. Evaluation `point_in_time = (lookahead is None) and all(results)`; lookahead modes refit on [0, n − 1] (RF7, VF7, §6.1, §8.1, G24) |

### C.2 Majors
| id | critique | verification | verdict and where |
|---|---|---|---|
| C-M1 | `interp.slope` vs `interp.convexity` precedence undefined; the DO-28 evidence implies a slope-only mode the mock never shows | `ladder_precedence.py`: every mock slope breach also breaches convexity (0.6–1.5 / 0.1: f''h² −1.960209 at 0.7 L; 0.4–1.5 / 0.2: −33.65879 at 0.8 L), with 43 / 43 in the lo × step scan. The constructed ladder [100, 200, 300] / [300, 205, 175] (S 380) is node-feasible, with m₀ −1.275 and min f'' +2.4e-4. G16's ladders breach convexity only (`ladder_g16.py`) | **Applied.** QL3 precedence: node battery, then slope, convexity, monotone, with `.report` listing every failure. G17 asserts the report contents; G17b covers the slope-only case; DO-28 evidence and invariant (e) updated |
| C-M2 / F-M6 | asof vs `datetime64[us]` stamps drops the asof close; stale or missing rows are unhandled | `np.datetime64("2026-11-24") >= np.datetime64("2026-11-24T21:00")` is False; `data.schemas.to_utc_dates` keeps `[us]` when any stamp has a time | **Applied.** VF12: one instant-to-session rule (`session_dates`, the UTC date, unique); origin = last data session ≤ asof; stale-origin bridge TV = total_at(g + n) − total_at(g) with a flag and `max_stale_sessions=3`; providers, evaluator and VRP all use it; tests with 21:00Z stamps and Friday data / Monday asof (§5.4, §6.3, §8.2, §11) |
| C-M3 | `backtest` would leave AR / HAR coefficients stale for 19 of 20 origins, but the paper refits every step | Spec §6.7: "Rolling 500-day window re-fit for AR/HAR at each step"; spec §3.7 "Rolling protocol" | **Applied.** `backtest(refit_every=1)` is recorded in `BacktestTable`; a per-forecaster `refit_every` attribute is honoured by the evaluator (VF7); the RFSV H refresh is separate (absolute anchors); a wiring test against `_p6_oracle.evaluation.horse_race_P` (§8.2) |
| C-M4 / F-M5 | integrated-variance target untested for RFSV; log-space forecasts have no defined variance; no `total_var` target | Rev 1 rows G12 / G13 / G14 / G24 cover point targets only | **Applied (modified).** (1) VF6: variance = exp(m + v/2) with `variance_rule` and a `bias_correction=False` flag. (2) `backtest(target="total_var")`. (3) G14b is an exact Gaussian bias of the total; the architect computed the `"paper"` ratios 1.017503 / 1.012313 / 1.007600 (Δ 1 / 5 / 20; `"discrete"` = 1 by construction; `tv_bias.py`). (4) G30 runs RFSV, EWMA and GARCH(1,1) through `volforecast.evaluate` on Σ-proxy targets, with PIT and label checks. **Replaced:** F-M5's MC band on the realized / forecast ratio is not asserted. The ratio is unmeasured on mean-reverting, proxy-averaged paths with overlapping origins, where no SE model is validated; the exact G14b check covers the same property deterministically (§14 optional) |
| C-M5 | quote-state `pricer_spec()` labelled "Q-model-free" for a BS sticky-strike callable mislabels exposure revaluations | The callable is `bsm.price` at σ_L; exposure bumps S, σ, τ through it. Phase 4 `RollResult(..., measure=sp.measure)` (`roll.py` line 485) and `StructurePricing.measure` are single labels, and `bridge.py` compares the price_positions labels with the pricer's measure / model_id / vega_kind / vol_basis | **Applied (modified).** The seam carries one label, "Q-model:quote_ladder_sticky_strike" / "quote_ladder:pchip:sticky_strike", at every state, which is true for the callable everywhere. "Q-model-free" stays on the `QuoteLadder` object's interpolated values. The critic's mixed price / Greek fields need Phase 4 type changes outside B9's two permitted edits, so they are recorded for P7 (§14) and owner question 14a |
| C-M6 | `VolModel` declared and exported but implemented by nothing | §5.2–§5.3 Rev 1 had module functions only | **Applied.** `GarchModel(spec)` and `EWMAModel(lam)` delegate to the functions; `VolModel` is `runtime_checkable`; conformance tests in `test_base.py` and `infra/test_p6_contract.py`; exports updated |
| F-M1 | `test_p4_imports` on-disk check turns red as soon as `ladder.py` exists, and B9's gate is circular | `test_p4_imports.py` lines 345–353 (sorted INIT_ORDER == files on disk); `test_structures_all_is_the_contract_export_table` pins `EXPORTS` | **Applied** (critic option b). At G0 the lead lands a `ladder.py` stub plus the INIT_ORDER / EXPORTS / `structures/__init__` edits; B9 replaces the stub; no `tests/infra` failure G0–G10 (§1.2, §10.6, §13) |
| F-M2 | the single-file `_p6_oracle` port (about 4,400 lines from 59 scripts) blocks every builder | line counts from the critic's report | **Applied.** A `tests/_p6_oracle/` package with six domain modules and sub-gates G0-econ … G0-greeks, each self-tested; a proposal flow for additions merged within the wave (§1.4, §13.2) |
| F-M3 | G-RECOV fails by chance: per-fit Bonferroni over 33 cells; SE type and planted values unstated; 60/60 joint passes only 55% | `zb_check.py`: z_B(3) 2.9352, FWER(33 cells) 0.1043, z_B(33) 3.6127, 0.99^60 = 0.5472, P(Bin(60, .99) ≥ 57) = 0.9969, binomial lower quantile 0.85 at m 11 | **Applied.** Non-slow z_B(33, .01) on `se_nonrobust`; planted values written out; slow joint ≥ 57/60 and per-parameter coverage ≥ the binomial lower quantile (§5.4, Appendix A) |
| F-M4 | the ModelProvider test contradicts its own anchor rule | Rev 1 §6.2 anchors W − 1 + jk vs §6.3 "fit on returns[≤ asof]" | **Applied.** The test asserts `forecast_with_params(window_t, fit(window_a).params)` at an anchor and between anchors, plus call-order invariance (§6.2, §6.3) |
| F-M7 | the RFSV H refresh is stateful and order-dependent, and an out-of-guardrail Ĥ aborts a run | Rev 1 §8.1 "anchored to the first"; VF7 "a forecaster that raises stops the evaluation" | **Applied.** Absolute anchors `min_hurst_obs − 1 + j·refresh_every` (stateless, cached by anchor); a trailing Ĥ outside the guardrail gives NaN `h_outside_guardrail`; only a user-supplied H raises; provider call-order test (RF7, §8.1, §8.2) |

### C.3 Minors (all applied unless stated)
- **Completeness critic.**
  - statsmodels conventions confirmed and recorded, with the Anaconda statsmodels interpreter as an oracle option
    (§1.1, §13.4, owner question 16).
  - Engle-Granger critical values at len(y) − 1; the KPSS HFO recipe (§3.1).
  - `small_sample=None` (cluster CR1 / CR0) (EC3, §2.4).
  - The MacKinnon (1991) check, with B2's comment fix if confirmed (§0.4, §13.1).
  - `"traded"` → `"P"` for inference; `SimulatedGarch` restricted to P (EC8, §0.5, §5.3).
  - Deferral mis-citations corrected; a GREEKS spec-phase map row; plan P7 / P8 / Deferred appends (§12 (25), §14).
  - The EC7 inversion recorded (§12 (21)); conventions §1 rewrite (§12).
  - Append tests everywhere; a `test_volforecast_pit.py` description, moved to B5 because it needs the evaluator
    (§0.5, §5.4, §6.3, §11, §13.1).
  - Failure policies (VF7 (a)–(d), RF7).
  - Missing acceptance rows added (`law_pricer_spec` including the L11 refusal, `price_european`,
    `vrp_constant_maturity`, `wald_test`, `DailyProxy.to_rvseries`, `QuoteLadder.from_snapshot`); `fit_ewma_lambda` /
    `ex_post_vrp` removed from the binding API (§14).
  - VRP: expiry vs τ check, required `mfiv_asof`, `settlement` (§6.2, §6.3, owner question 25); `vrp_rows` for the
    HP.C11 monitor.
  - Constant-mean backcast rule plus an `arch` `mean="Constant"` oracle (VF3, §5.4).
  - Builders run `-W error` (§13.3); the `compare_laws` σ statement (§4.3, §4.5).
  - `sample_cov(return_info=True)` and the `psd_repair` tol (§2.2, §2.4).
  - RV.C02 / C04 and GV-23 wordings (§0.4).
  - Trailing-β input rules (GS7, §9.2, §9.3); the σ = 0 policy (GS8, §9.1, §9.3).
  - Roughvol spec items: `split_sample_H`, the YW condition warning, the NaN-default deviation, the `log_var` refusal,
    `$DLAB_RV_CSV` (RF8, RF11, §7, §8, runbook).
  - The `volforecast_lab.py` representative output (§6.2b).
  - G-BIC: majority over 5 seeds in `slow`, deterministic per-cell BIC in non-slow (§2.4).
  - The `_schema.py` / `marks.py` docstrings (§10.6).
  - **HP.C15: kept in P8** (owner question 15 offers the thin P6 alternative); CHANGELOG pointer and map row updated.
- **Feasibility critic.**
  - G-SCALE compares log-likelihoods and SE-scaled parameters (§5.4).
  - NaN / f ≤ 0 policy in the evaluator (VF7, VF8).
  - Gate dependencies (longmemory after G2 / G1a; trailing-H RFSV after G6) (§8, §13.2).
  - The P5 test-hygiene rule plus `infra/test_p6_test_hygiene.py` (§11, §13.4).
  - The D-inf exemption list (§0.2, §11).
  - The GS3 A keyword (§9.1, §9.3); `ladder_size` naming (§10.1, §10.2, §13.4).
  - G15 magnitudes labelled Measured (§10.4).
  - Tolerances against in-test oracle values, ≥ rel 1e-11 across venvs (§1.4, §8.2, §13.4).
  - The OPTIONAL_IMPORT docstring pitfall (§13.4); exports keep submodules out of `__all__` (§11, §12).
  - The `pandas<3` pin and third-party calls under `catch_warnings` (§1.1, §2.4, §3.2, §5.4).
  - Forecasters refuse non-P input; targets inherit the series label; `EWMACov` look-ahead count (VF3, VF7, §0.5).
  - `forecast_value` recorded as deviation (20), with owner question 26.
  - Kernel cache per (H, Δ, K) with the prefix rule (RF5, §8.1).
  - Hygiene vacuity skips until G10 (§1.3, §12).
