PAIRS = [
("""6. **Provider signature (VF12).** `forecast(asof, horizon_sessions) -> ForecastResult` plus a calendar helper returning
   TOTAL variance; date-only asof (EOD close), intraday raises. Confirm; or keep HP §5's `expected_realized_variance`.""",
 """6. **Provider signature and session rule (VF12).** `forecast(asof, horizon_sessions) -> ForecastResult` (origin = last
   data session ≤ asof, horizons from it) plus a calendar helper returning TOTAL variance; date-only asof (EOD close),
   intraday raises; series stamps map to sessions by their **UTC calendar date**; a stale origin is bridged with
   TV = total_at(g + n) − total_at(g) and flagged, up to `max_stale_sessions=3`, beyond which it raises. Confirm the
   rule and the default 3 (alternatives: 0 = always raise; or an exchange-close rule instead of the UTC date). Or keep
   HP §5's `expected_realized_variance`."""),
("""11. **Roughvol defaults.** AR benchmark `iterated_yw` (direct OLS offered); rolling-H window 1000 / min 300 / refresh 20;
    P-ratio denominator whole-sample ȳ (labelled; expanding reported); zero RV dropped with a warning; scope includes
    longmemory and the synthetic figure suite (spec Phase 4 parts). Confirm.""",
 """11. **Roughvol defaults.** AR benchmark `iterated_yw` (direct OLS offered); rolling-H window 1000 / min 300 / refresh 20
    on absolute anchors; P-ratio denominator whole-sample ȳ (labelled; expanding reported); zero RV dropped with a
    warning; NaN raises (spec: drop with warning; RF11); scope includes longmemory, `split_sample_H` and the synthetic
    figure suite (spec Phase 4 parts); HAR regressors spec-literal (1/5, 1/20 over 6 / 21 terms; forecasts identical to
    the means, RV-21); `backtest` refits AR / HAR at every origin (`refit_every=1`, spec §6.7); the paper look-ahead
    (whole-sample Ĥ, ν̂) only through `backtest(lookahead="paper")` / `RFSVProvider(lookahead="paper")`, and
    `RFSVForecaster` requires `params_provenance` with given H, ν; log-space forecasters report variance =
    exp(m + v/2). Confirm."""),
("""14. **QuoteLadder.** (a) labels: quote state "Q-model-free", off-state "Q-model:quote_ladder_sticky_strike" (QL5);""",
 """14. **QuoteLadder.** (a) labels (changed in Rev 2): the `QuoteLadder` object's interpolated values are
    "Q-model-free", but `LadderPricer`, its `pricer_spec()` and every seam output (RollResult, blotter, exposure grids)
    carry "Q-model:quote_ladder_sticky_strike" at every state, because the callable is BS sticky-strike at σ_L and Phase 4's
    result types carry one `measure` (QL5). Alternative: widen the Phase 4 types for mixed price / Greek labels (P7);"""),
("""    edits; (e) tolerance scale max(1e-6·S, half-spread); (f) ladder Greeks allowed as BS sticky-strike [H].""",
 """    edits; (e) tolerance scale max(1e-6·S, half-spread); (f) ladder Greeks allowed as BS sticky-strike [H]; (g) check
    precedence node battery → `interp.slope` → `interp.convexity` → `interp.monotone`, with every failure in `.report`
    (QL3)."""),
("""15. **Scope moves to P8.** Regimes (GV.C05), G1 / G2 rendering, the HP.C15 P-scenario VaR (the CHANGELOG v0.4.0 pointer
    said P6). Confirm.
16. **`[stats]` environment.** Installed into `.venv` (pandas arrives with it; the `data/io` tests become live there) vs
    a separate oracle venv (the fallback).""",
 """15. **Scope moves to P8.** Regimes (GV.C05), G1 / G2 rendering (GV.C04's only acceptance), D5, shadow Greeks in
    surfaces and R6, the HP.C15 P-scenario VaR (the CHANGELOG v0.4.0 pointer said P6; its dependency, GARCH `simulate`,
    lands in P6, so a thin P6 version, P-shocks from `SimulatedGarch` / `RFSVPaths` into `exposure.revalue_scenarios`
    with a VaR quantile and the HP.C15 linearized-vs-full test, is the alternative). These are appended to the plan §4
    Phase 8 bullets at close-out (§12 (25)). Confirm.
16. **`[stats]` environment.** Default: installed into `.venv` with `pandas<3` pinned (pandas arrives with it; the
    `data/io` tests become live there). Alternatives: (a) leave `.venv` unchanged and run the statsmodels oracles with
    the existing Anaconda interpreter (statsmodels 0.14.2), installing `arch` only in a scratch oracle venv; (b) a
    separate scratch oracle venv for both."""),
("""24. **statarb `_engle_granger` additive keys (EC7).** `pvalue`, `critical_values_finite` added; the asymptotic
    `critical_values` and the 5% decision unchanged. Confirm, or keep the dict byte-identical.""",
 """24. **statarb `_engle_granger` additive keys (EC7).** `pvalue`, `critical_values_finite` added; the asymptotic
    `critical_values` and the 5% decision unchanged. Confirm, or keep the dict byte-identical.
25. **VRP inputs (§6.2).** `mfiv_asof` is **required** (MFIV results carry no as-of; a stale strip must not pair with a
    fresh forecast); expiries are checked against τ within one calendar day; `settlement="pm"` default, `"am"`
    excludes the expiry-day session. Confirm, or make `mfiv_asof` optional with an `mfiv_asof_unchecked` flag.
26. **`forecast_value` signature (§12 (20)).** Default: a `ForecastResult` in the sigma slot (recorded deviation from the
    frozen functional signature); alternative: `sigma=None` plus a keyword-only `forecast=`.
27. **OLS cluster default (EC3).** `small_sample=None` → CR1 for cluster, no correction for HAC / HC (statsmodels'
    defaults). Confirm."""),
]
