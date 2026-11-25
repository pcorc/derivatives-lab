PAIRS = [
("""  roughvol: fbm, scaling, rfsv, forecast, benchmarks, evaluate, longmemory, bias, adapters). The P3 / P4 / P5 import
  pins stay green (after the §10.6 edits); viz export names unique.""",
 """  roughvol: fbm, scaling, rfsv, forecast, benchmarks, evaluate, longmemory, bias, adapters). The new packages import
  their submodules (attribute access works) but do **not** list them in `__all__` (the P3 / P4 / P5 rule; only
  `dlab.models` and `dlab.greeks`, which already lists `bsm` / `numerical` / `units`, keep submodule names there).
  The P3 / P4 / P5 import pins stay green (the G0 ladder stub and the §10.6 edits); viz export names unique."""),
("""- **`tests/infra/test_p6_contract.py`.** The exit test written from this contract's text: R1 / D-inf / D-measure / R3
  for every new public function (scalars → floats; (1,) stays (1,); ±inf raises naming the argument; `seed=None`
  replays from `diagnostics["seed"]`), unchanged signatures of `_engle_granger`, `solve_plug`, `deep_leg_check`, and the
  Appendix A goldens re-asserted from `_p6_oracle` (not from the builders' tests); every point-in-time component
  (evaluator, `ModelProvider`, `RFSVForecaster`, VRP, `trailing_spot_vol_beta`, `rolling_ols`) passes a
  future-perturbation check.
- **Full suite** on both venvs with `-W error::RuntimeWarning` (and `.venv` with `-m stats_oracle` where the `[stats]`
  oracles live), then `tools/trace_check.py`.""",
 """- **`tests/infra/test_p6_contract.py`.** The exit test, written from this contract's text, checks:
  - R1 / D-inf / D-measure / R3 for every new public function: scalars → floats; (1,) stays (1,); ±inf raises naming
    the argument, except the named D-inf exemptions of §0.2 (law pdf / logpdf / cdf / sf at ±inf, ppf at u ∈ {0, 1});
    `seed=None` replays from `diagnostics["seed"]`.
  - Unchanged signatures of `_engle_granger`, `solve_plug` and `deep_leg_check`.
  - `VolModel` conformance of `GarchModel` and `EWMAModel`.
  - The Appendix A goldens, re-asserted from `_p6_oracle` (not from the builders' tests).
  - Every point-in-time component (evaluator, `GarchForecaster` / `EWMAForecaster` / `ParamForecaster` through the
    evaluator, `ModelProvider`, `RFSVForecaster` / `RFSVProvider`, AR / HAR forecasters, VRP, `vrp_rows`,
    `trailing_spot_vol_beta`, `rolling_ols`) passes **both** a future-perturbation and an append check.
  - The evaluation `point_in_time` rule (VF7): a `"full_sample"`-provenance RFSV under `lookahead=None` gives False.
  - The VF12 session rule on a 21:00Z-stamped series.
- **`tests/infra/test_p6_test_hygiene.py`** (the Phase 5 review R5-07 rule, carried; patterned on
  `test_p5_test_hygiene.py`). It covers `tests/{econometrics,distributions,volforecast,roughvol,stats_oracles}/`, the
  P6 files in `tests/{greeks,structures,statarb,viz}/` and `tests/infra/test_p6_*.py`:
  - `pytest.importorskip` only ever names an optional third-party extra (statsmodels, arch, pandas, matplotlib), never
    `dlab.*`;
  - every skip / skipif reason starts with "data-gated" (pointing to `docs/runbooks/phase6_data_gated.md`), names a
    missing installed extra, or names a G-gate (the §1.3 vacuity skips, all deleted at G10).
- **Full suite** on both venvs with `-W error::RuntimeWarning` (and `.venv` with `-m stats_oracle` where the `[stats]`
  oracles live), then `tools/trace_check.py`. No `tests/infra` failure is expected at any point from G0 to G10 (G0
  ladder stub, §1.2)."""),
("""  ParamForecaster, SimulatedGarch, EWMAForecaster, ewma_variance, qlike, mse, parkinson_variance, mincer_zarnowitz,
  MZResult, diebold_mariano, DMResult, rolling_origin, RollingForecasts, evaluate, EvaluationResult, forecast_value,
  ConstantVarianceProvider, ArrayProvider, ModelProvider, vrp_term_structure, VRPResult` (the generic
  `garch.fit / forecast / simulate` stay namespaced). `roughvol/__init__`: `simulate_fgn, FGNPaths, fbm_cov,
  fgn_autocov, simulate_rfsv, RFSVPaths, daily_proxy, fou_autocov, m2_model, fit_scaling, ScalingFit, m_q_delta,
  kernel_weights, c_H, RFSVForecaster, RFSVProvider, ARForecaster, HARForecaster, backtest, BacktestTable, p_ratio,
  vt_scan, fracdiff, acf_bartlett, f_theta, table_c1, prepare_rv`. `greeks/__init__`: `surfaces, shadow, GreekSurface,""",
 """  ParamForecaster, GarchModel, EWMAModel, SimulatedGarch, EWMAForecaster, ewma_variance, session_dates, qlike, mse,
  parkinson_variance, mincer_zarnowitz, MZResult, diebold_mariano, DMResult, rolling_origin, RollingForecasts,
  evaluate, EvaluationResult, forecast_value, ConstantVarianceProvider, ArrayProvider, ModelProvider,
  vrp_term_structure, VRPResult, vrp_rows, VRPRows` (the generic `garch.fit / forecast / simulate` stay namespaced).
  `roughvol/__init__`: `simulate_fgn, FGNPaths, fbm_cov, fgn_autocov, simulate_rfsv, RFSVPaths, daily_proxy,
  fou_autocov, m2_model, fit_scaling, ScalingFit, split_sample_H, m_q_delta, kernel_weights, c_H, RFSVForecaster,
  RFSVProvider, ARForecaster, HARForecaster, backtest, BacktestTable, p_ratio, vt_scan, fracdiff, acf_bartlett,
  f_theta, table_c1, prepare_rv`. Packages import their submodules but never list them in `__all__` (§11).
  `greeks/__init__`: `surfaces, shadow, GreekSurface,"""),
("""  `structures/__init__`: `ladder` and its three names (G9). `dlab/__init__`: `from . import econometrics, distributions,""",
 """  `structures/__init__`: `ladder` and its three names (G0 stub, §1.2). `dlab/__init__`: `from . import econometrics, distributions,"""),
("""  correction low by 0.5–1.75%; the left-bucket kernel loses at Δ 1 on point-sampled data; surfaces sticky-strike only;
  ladder sticky-strike off the quote state and the deep-put negligibility assumption; `[stats]` oracles run only where
  installed); docs touched; the owner questions §15.""",
 """  correction low by 0.5–1.75% (point) and 0.76–1.75% (totals over Δ ≤ 20); the left-bucket kernel loses at Δ 1 on
  point-sampled data; surfaces sticky-strike only; the ladder's single sticky-strike label at the pricer seam and the
  deep-put negligibility assumption; the stale-origin rule (VF12); `[stats]` oracles run only where installed); the
  `hedge_ratios.py` comment correction to MacKinnon (1991) if confirmed at G0; the v0.4.0 HP.C15 pointer "P6" → "P8";
  docs touched; the owner questions §15."""),
("""  E12 (RF10); (15) no Ledoit-Wolf / factor covariance (MK.C04); (16) the HP.C15 P-scenario / VaR side is not in P6
  (CHANGELOG v0.4.0 pointer moved to P8); (17) ladder labels (QL5); (18) RV.C09 numpy side only (pandas side already in
  `data.io`); (19) catalog GV.C23's "τ basis = n/A" superseded (GV-15).""",
 """  E12 (RF10); (15) no Ledoit-Wolf / factor covariance (MK.C04); (16) the HP.C15 P-scenario / VaR side is not in P6
  (CHANGELOG v0.4.0 pointer moved to P8; its dependency, GARCH `simulate`, lands in P6); (17) ladder labels: one
  sticky-strike label at the pricer seam (QL5); (18) RV.C09 numpy side only (pandas side already in `data.io`); (19)
  catalog GV.C23's "τ basis = n/A" superseded (GV-15); (20) `forecast_value` takes a `ForecastResult` in the frozen
  signature's sigma slot (§6.2); (21) the statarb → econometrics inversion of the plan's "reusing statarb
  `_engle_granger`", plus statarb's remaining private OLS (`ols_hedge_ratio`, `rolling_ols`), which moves to
  econometrics in the P8 statarb refactor (EC7); (22) roughvol NaN default "raise" instead of the spec's "drop with a
  warning" (RF11); (23) spec P14's σ_min = 1e-4 floor not adopted (GS8); (24) the paper look-ahead lives in
  `roughvol.backtest`, not in the forecaster (RF7); (25) items moved out of P6 whose destination is **not** in the plan's
  Deferred list or P8 bullets. These are NIG / VG / GED / Kou / asymmetric Laplace, the COS pricer and `cf()`, skew-t
  innovations, shadow Greeks inside surfaces and the R6 shadow-gamma test, smile surfaces, the G2 Helvia rendering
  (GV.C04's only acceptance, "the Helvia trio renders in under 10 s"), regimes (GV.C05, G3 / G4), D5 and the HP.C15
  P-scenario side. Rev 1 cited "(plan Deferred)" for several of them, which was wrong. At close-out the lead appends
  them to the plan §4 Phase 8 bullets (renderings, regimes, D5, shadow-in-surfaces, R6, HP.C15) or to the plan's
  Deferred list (the laws, COS / `cf()`, skew-t), so every moved item has a phase of record."""),
("""  econometrics; spec-phase map rows: SPEC_GREEKS Track D and Track V → P6 (Track A lab, graph, G1 / V1–V4 → P8),
  ROUGH_VOLATILITY "P6 | P6 | P6 | deferred (real RV data)" (synthetic Phase 4 figures in P6), HESTON_PQ_BOX gains P6
  (VRP), DERIVATIVES_LAB econometrics / GARCH → P6. Every new ERRATA id appears in a TR-P6 row.
- **`docs/conventions.md` §11** (Phase 6): units (§0.5), the label table, the PIT rules, the GARCH index convention
  (MS-31), the law-pricer labels and vega definition, the surfaces clamp and axes, the shadow labels, the ladder labels.""",
 """  econometrics; spec-phase map rows: SPEC_GREEKS Track D and Track V → P6 (Track A lab, graph, G1 / G2 / V1–V4,
  regimes → P8); the SPEC_GREEKS **Phase 3** row currently reads "P6, deferred (EGARCH/APARCH/DCC)" (TRACEABILITY.md
  line 164) and becomes "deferred (EGARCH / APARCH / DCC / Duan / Heston-Nandi; plan Deferred)"; ROUGH_VOLATILITY "P6
  | P6 | P6 | deferred (real RV data)" (synthetic Phase 4 figures in P6); HESTON_PQ_BOX gains P6 (VRP protocol and
  monitor rows) and the HP.C15 P-scenario side → P8; DERIVATIVES_LAB econometrics / GARCH → P6. Every new ERRATA id
  appears in a TR-P6 row.
- **`docs/conventions.md` §11** (Phase 6): units (§0.5), the label table, the PIT rules (including the VF12
  instant → session rule and stale origins), the GARCH index convention (MS-31), the law-pricer labels and vega
  definition, the surfaces clamp, axes and σ = 0 policy, the shadow labels, the ladder labels. **§1 fix:** the row
  "Realized / forecast variance: annualized with an explicit A" (conventions.md line 15) is rewritten to "Realized /
  forecast variance: decimal² per session, stored unannualized; total variance is the sum over sessions in (t, T];
  annualization by an explicit A for display only (in force since P6)", so §1 no longer contradicts VF2."""),
("""- `README.md`; `docs/contracts/phase6_contract.md` (archive of this file); `_version.py` 0.7.0; regenerated
  `docs/figures/{distributions,roughvol}/*` (sole owner); `docs/runbooks/phase6_data_gated.md` final.""",
 """- `README.md`; `docs/contracts/phase6_contract.md` (archive of this file); `_version.py` 0.7.0; regenerated
  `docs/figures/{distributions,roughvol,volforecast}/*` (sole owner); `docs/runbooks/phase6_data_gated.md` final.
- **Delete the §1.3 vacuity skips** (G-gate reasons) in the five hygiene files once every module has landed."""),
]
