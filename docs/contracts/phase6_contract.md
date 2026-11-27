> Archived Phase 6 build contract (revision 2 plus the G0 ERRATA id map, 2026-11-24; archived 2026-11-26 at close-out). Cited by Phase 6 module docstrings as "contract §n" or "Phase 6 interface contract §n"; the body below is the text the builders worked from, and the section "Amendments after review (2026-11-26)" at the end records the contract statements that the review and fix round changed (including the build branch, `spec-integration/auto`); deviations are also recorded in CHANGELOG.md (v0.7.0), IMPLEMENTATION_PLAN.md §4 Phase 6 and docs/TRACEABILITY.md. `<repo>` is the repository root, `<scratch>` the build session's scratch directory and `<home>` the user's home directory.

# Phase 6 interface contract — P-measure volatility (binding for every Phase 6 builder)

> **G0 ERRATA id map (published at G0, 2026-11-24; applied to this file by one find/replace).**
> **GV-23 … GV-30 → GV-23 … GV-30 · RV-23 … RV-27 → RV-23 … RV-27 · MS-31 → MS-32 · DO-28 → DO-28.**
> Re-derived from the entry **headings** of specs/ERRATA.md (`**XX-NN**` at line start, not prose) at commit 2cc035c
> (Phase 5 close-out): highest entries GV-22, RV-22, MS-31, HP-29, DO-27, VS-23, ME-28, BS-25 (283 numbered entries; no
> duplicates, no gaps). The Phase 5 close-out consumed ME-27, ME-28 and MS-31 (its Monte Carlo entry), so the GARCH
> index-convention entry this contract drafted as MS-31 is **MS-32** everywhere below; every other drafted id was free.
> Unused next-free ids: HP-30, VS-24, ME-29, BS-26. Any "MS-31" in specs/ERRATA.md is Phase 5's Monte Carlo entry, not
> the GARCH convention. `trace_check` only validates that an id exists, so a mis-assigned id would pass it silently. The
> same map is recorded in docs/runbooks/phase6_data_gated.md §5 (script `<scratch>/p6_w0/w0_errata_ids.py`).

Repo: `<repo>` (package `dlab`). Branch `spec-integration/phase-6`, created by the lead
from `spec-integration/phase-5` **only after the Phase 5 close-out commit exists** (Phase 5 is in review/fix and
uncommitted while this contract is written; other agents are editing Phase 5 files). Read AGENTS.md first; this file
adds the Phase 6 specifics.

- **Plan of record:** IMPLEMENTATION_PLAN.md §1.5 (econometrics owns OLS/HAC + ADF/KPSS/LB/ARCH-LM + covariance;
  `volforecast/base.py` owns `ForecastResult`, `PForecastProvider` and the rolling-origin evaluator, roughvol plugs in;
  VRP implied leg = model-free MFIV − E^P[RV] on matched total variance), §2.2 (layout), §2.3 items 12–15, §2.4
  (`ForecastResult`, `RVSeries`, `PriceSeries` / `ReturnSeries`), §4 Phase 6, §5 (tiers, tolerances, point-in-time), §7
  (own QMLE, `arch` as oracle only; RFSV K = 1000 days renormalized).
- **Conventions:** docs/conventions.md (§1–§9 in force; Phase 5 adds §10 at its close-out; this phase adds §11, built from
  §0.5 below).
- **Requirements:** specs/SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST.md (Track D §3.8 / §5.2–§5.3 / §6 A9 / §8 Phase 1;
  Track V §3.9 / §5.3 / §6 A11–A13; Track G surfaces and shadow §3.2 / §3.6 / §4.2 / §6 A4–A5; regression §3.7),
  SPEC_ROUGH_VOLATILITY.md (Phases 1–3, plus the §3.9 long-memory diagnostics and the synthetic figure suite),
  SPEC_DERIVATIVES_LAB.md §3.10, §3.11, §6.10 (econometrics ladder, GARCH spec search), SPEC_heston_pq_box_rates.md §3.6,
  §5, §6 A7 (VRP, `PForecastProvider`), SPEC_DEFINED_OUTCOME_STRUCTURES.md §3.4, §5.2, §6.1, §8–§9 (QuoteLadder).
  Catalog cards in scope: GV.C04, GV.C08, GV.C09 (moved to econometrics), GV.C13–GV.C15, GV.C17, GV.C18, GV.C21–GV.C23;
  MS.C29, MS.C30; HP.C11 (protocol + monitor; persistence deferred); MK.C02, MK.C03 (covariance substrate only);
  RV.C01–RV.C13 (RV.C09 numpy side; RV.C11 synthetic panels); DO.C03, DO.C07, DO.C14. Not in scope: GV.C05, GV.C10–C12,
  GV.C16, GV.C19, GV.C20, GV.C24, MK.C04 (§14).
- **Corrections:** specs/ERRATA.md sections GV (GV-01 … GV-22), RV (RV-01 … RV-22), MS (stale-claims rows on
  statsmodels and the diagnostics name), HP (HP-21), DO (DO-03, DO-06, DO-14, DO-15, DO-17, DO-20, DO-26), the
  stale-claims tables and reader flags of those sections, and the §0.4 entries below. Read them before coding: the
  specs are requirements, not truth (D8: never edit `specs/SPEC_*` or `specs/COMPONENT_CATALOG.md`).

The public Phase 2–5 APIs listed in §0.6 are stable. Rely on nothing else.

**Revision 1 (2026-11-24).** Five readers produced it: (1) econometrics + volforecast; (2) distributions (Track D core);
(3) roughvol; (4) greeks.surfaces / shadow / structures QuoteLadder; (5) inventory of existing APIs, performance and
pitfalls. Every golden below was recomputed by the readers with independent numpy/scipy oracles that never import
`dlab` (scripts under `<scratch>/p6_design/{econ_volforecast,distributions,roughvol,greeks_ladder}/` and
`<scratch>/p6_inventory/`; Appendix B). `dlab` was imported read-only only to measure existing behaviour (the
statarb `_engle_granger` bit identity, `vol.implied_vol`'s one-element collapse, `check_chain` on injected ladders,
`greeks.units` on the Helvia grid, PricerSpec label rules, MFIV on a synthetic chain). The architect re-ran a
cross-section inline (`<scratch>/p6_design/arch_spot.py`): GARCH σ̄², half-life and annualized vol; the 5-step
backcast GARCH and GJR paths and Gaussian log-likelihood; the G-OLS β and classical / HC0 / NW(L = 2) SEs; the RFSV
retained mass W(1000/20) and c(0.14); Table C.1 at δ = 1/24; the Laplace call at s = 1.4; the session counts
2026-11-24 → 2026-12-24 (21) and Fri → Mon (1); Δ^sh at β = −0.8; the normalized QLIKE mean; DM_HLN at h = 1; the
truncated-t ν = 4 rescale and kept mass; the deterministic ADF(c, 2) statistic and nobs; τ_min; the MZ (a, b); the
std-t E|z| at ν = 5. All match to the printed digits. One reader claim was corrected by the architect: statarb's
`_EG_CRIT` 10% value −3.05 is **not** the MacKinnon (2010) N = 2 τ∞ (−3.04445 rounds to −3.04; §0.4 clarification).

**Revision 2 (2026-11-24).** Two critics reviewed Revision 1: a completeness critic, who re-ran every golden with
independent scripts and a statsmodels 0.14.2 oracle (all matched), and a feasibility critic, who probed both venvs. The
architect re-verified every blocker and major before applying it (`<scratch>/p6_design/arch_rev2/`:
`ladder_precedence.py`, `ladder_g16.py`, `zb_check.py`; critic probes `fa2_warn.py` and `fa2b_warn_seeds.py` re-run on
venv126). The main changes:
- HAR regressors use the spec-literal divisors and G28 follows them (RF8).
- The QMLE is warning-safe under `-W error::RuntimeWarning` (VF4).
- The paper look-ahead moved into `roughvol.backtest`, `RFSVForecaster` takes an explicit parameter provenance, and the
  evaluation `point_in_time` flag combines the evaluator mode with the forecasters' flags (VF7, RF7).
- One instant-to-session rule applies everywhere, and stale origins are handled explicitly (VF12).
- `backtest` refits AR/HAR at every origin (`refit_every=1`).
- RFSV total-variance acceptance added (exact bias of the total, plus an RFSV-through-evaluator test). Log-space
  forecasters use the variance rule exp(m + v/2) (VF6), and `backtest` gains a `"total_var"` target.
- The ladder `pricer_spec` and `LadderPricer` carry the sticky-strike label at every state (QL5). Interpolant failures
  have a fixed check precedence and a full report (QL3).
- `VolModel` is bound by `GarchModel` / `EWMAModel`.
- At G0 the lead lands a `structures/ladder.py` stub, so `test_p4_imports` stays green throughout.
- `_p6_oracle` is a per-domain package with sub-gates (§1.4).
- G-RECOV has Bonferroni-correct bands (§5.4).
- The `ModelProvider` acceptance follows its anchor rule (§6.3).
- The minor items are listed in Appendix C, the critique log. Appendix C also records every item that was rejected or
  modified, with its evidence.

**Notation.**
- `= EMPTY` means a read-only empty mapping (`dlab.core.snapshot.EMPTY`).
- `A` = sessions per year for display annualization (default `dlab.core.daycount.SESSIONS_PER_YEAR` = 252); `n` =
  number of close-to-close sessions in (asof, expiry] (`core.daycount.busdays_between(..., inclusive="end")`); `τ_cal`,
  `T_cal` = ACT/365F year fraction; `TV` = total variance = Σ_{h=1}^{n} E_t σ²_{t+h} (decimal², unannualized).
- Variance per session is decimal² per session (daily, unannualized); "annualized" always names its `A`.
- `κ⁻` = E[z²·1(z < 0)] of the standardized innovation (ERRATA GV-07). `z_B(m, α)` = Bonferroni normal quantile
  Φ⁻¹(1 − α/(2m)) (`dlab.tests._helpers.bonferroni_z`).
- GARCH orders use the **`arch` index convention** (ERRATA MS-32, §0.4): `p` = number of ARCH ε² lags (p ≥ 1), `o` =
  number of asymmetric (GJR) lags, `q` = number of GARCH σ² lags (q = 0 is ARCH(p)).
- RFSV: H = Hurst exponent, ν = vol-of-vol on the **log σ** scale unless a field says `log_rv`; Δ = horizon in sessions;
  δ = proxy averaging window in days; `steps_per_day` = simulation steps per session.

---

## 0. Decisions in force

### 0.1 Owner decisions carried (implement exactly)
- **D1–D8** (IMPLEMENTATION_PLAN "Owner decisions"). In Phase 6:
  - **D2** numpy + scipy core. matplotlib only in `dlab/viz` and `notebooks/`, lazily (`require_extra`); pandas only in
    `dlab/data/io.py`; **statsmodels and `arch` are test oracles only** (`[stats]` extra), never imported by library
    code, not even lazily (hygiene regex in `infra/test_repo_hygiene.py`). `mpmath` is absent from both venvs.
  - **D5** display theta per calendar day (÷365), only through `dlab.greeks.units`.
  - **D8** specs immutable; corrections go in ERRATA (§0.4). `docs/papers/*.md` are not specs (the RV-02 typo fix in
    `docs/papers/2014-gjr-volatility-is-rough.md` is allowed, §12).
- **R1 return shapes.** All-0-d input gives Python floats; any ndim ≥ 1 input gives arrays of the broadcast shape
  ((1,) stays (1,)). Applies to every closed form and kernel in this phase (§0.5 lists them). Estimators, filters,
  tests, simulations and evaluators return result objects holding read-only arrays: they are **outside R1** (stated in
  each docstring). Result-object scalars are Python floats.
- **R2** Dirac gamma is NaN plus a warning. The surfaces τ_min clamp (GS2) keeps cells finite and records every clamped
  cell; `tau_min_minutes=None` restores the R2 cells.
- **R3** default seed `DEFAULT_SEED` (0); `seed=None` draws and records entropy; `seed=diagnostics["seed"]` replays; a
  Generator is recorded as `"generator"`. Deterministic components (QMLE fits, the evaluator, kernels, tests) take no
  seed.
- **Execution decision (2026-11-23).** Phases run back to back. At close-out the lead makes one local commit on
  `spec-integration/phase-6` and never pushes. Builders never commit.

### 0.2 Carried lead defaults (Phases 2–5; unchanged)
- **D-inf**: ±inf in a numeric input raises ValueError naming the argument. Estimator and simulation inputs (series,
  parameters, grids) also refuse NaN unless an explicit `missing="drop"` is offered and used (recorded in
  diagnostics); vectorized closed forms and kernels propagate NaN cell by cell. bools are refused where a number is
  required. **Named exemptions (P6):** a law's `pdf` / `logpdf` / `cdf` / `sf` accept x = ±inf (exact limits), and its
  `ppf` accepts u ∈ {0, 1} (support ends). `infra/test_p6_contract.py` uses this list and nothing else.
- **D-measure**: every pricer sets `PricingResult.measure` and `model_id`; every new result type carries a validated
  label (§0.5), single-or-mixed rule (Phase 4/5): one label → `measure`; mixed → `measures` (field → tuple of
  component labels) and no `measure`.
- **Phase 3 L-rules that apply here:**

| rule | what it means for Phase 6 |
|---|---|
| L1 | EOD close-to-close; ACT/365F calendar years for τ; caller-supplied UTC instants; sessions from `busdays_between` with an explicit holiday list (no built-in calendar) |
| L4 | Vol move sticky-strike (surfaces' vol axis is a parallel shift of each contract's BS IV; the ladder's off-state pricing is sticky-strike) |
| L7 | Book entry points refuse a stale τ (surfaces at the base cell through `exposure.pricing.snapshot_states`) |
| L10 | Missing propagates; no `nansum` / `nanmean` in new code (explicit finite masks with counts only in diagnostics) |
| L11 | Never sum σ-derivatives across different `vol_basis` (surfaces; law-priced rows carry their own basis) |
| L13 | Gross = Σ|x_i| at position level (surfaces report net only) |
| L16 | matplotlib exists only in `.venv` (`[plot]`); the numpy-1.26 venv is `[test]` only (no matplotlib, pandas, hypothesis, statsmodels, arch) |

- **Phase 4 rules carried:** S5 (deep-leg reference rules; ERRATA DO-26), S6 (the 400-point monotonicity grid inside the
  bracket), S7 (blotter IV), S8 (Greeks opt-in everywhere), S9 (sticky-strike), S10 (structures as Books), S11 (battery
  item 10 — its quote-ladder variant becomes active in this phase, §10.6), S12 (no RNG in `dlab/structures`), S15 (spec
  4-dp strings are documentation; tests compare full-precision oracle values), typed exceptions that subclass
  `ValueError` (`StructureError` family), `eq=False` on result types.
- **Phase 5 rules carried:** V5 (one MFIV implementation in `dlab.measures`; VRP wraps it, never re-implements it),
  V10 (sessions in (start, end] with an explicit holiday list), the R1 caveat that `vol.implied_vol` is **not** R1
  (unpack and reshape), the P5 §12.4 working rules (here §13.4), the per-package unit-literal hygiene pattern, the
  import-graph test pattern, and the published-id-map procedure for ERRATA.

### 0.3 Phase 6 lead defaults (reported to the owner, changeable; §15 lists the questions)

**EC-rules — econometrics (`dlab.econometrics`)**
- **EC1 Layout** (plan §2.2): `regression.py` (OLS + covariance types, diagnostics, vectorized trailing rolling OLS),
  `covariance.py` (shared long-run kernel, lag rules, sample / EWMA covariance, PSD repair, the backcast weight rule),
  `timeseries_tests.py` (ADF, MacKinnon tables, Engle-Granger, KPSS, Ljung-Box, ARCH-LM, ACF / autocovariance,
  Levinson-Durbin / Yule-Walker, the pre-fit ladder), `garch_spec.py` (BIC spec search). The catalog's
  `attribution/regression.py` (GV.C09), `volforecast/diagnostics.py` (GV.C22) and `econometrics/diagnostics.py`
  (MS.C29, a name collision with the `dlab.diagnostics` package) all land here (plan §1.5; deviation recorded, §12).
  The ACF and Yule-Walker live here once; roughvol consumes them (no private copies).
- **EC2 OLS numerics.** Solve by `numpy.linalg.lstsq` / QR, never an explicit inverse of an ill-conditioned X'X for β.
  A rank-deficient X raises ValueError naming the degenerate column(s) (the trailing pivots of
  `scipy.linalg.qr(X, pivoting=True)` beyond the numerical rank): the GV-12 case, where a constant-σ BS world makes the
  ν·Δσ column identically zero. NaN rows raise unless `missing="drop"` (recorded: count and row indices); ±inf raises.
- **EC3 HAC.** Bartlett kernel by default, lag rule Newey-West (1994) L = ⌊4(n/100)^{2/9}⌋; `overlap=h` raises L to
  max(L, h − 1) (GV §3.7 overlapping observations). One flag, `small_sample=None`, controls the finite-sample factor and
  is stated in the result. With None it is True for `"cluster"` (CR1, G/(G−1)·(n−1)/(n−k)) and False for HAC and HC
  (statsmodels' defaults: HAC `use_correction=False`, cluster `use_correction=True`). With an explicit False, cluster
  SEs are the raw CR0; with an explicit True, HAC is multiplied by n/(n − k).
- **EC4 One long-run covariance kernel** (`covariance.long_run_cov`) serves HAC (on the scores x_t e_t, multiplied by
  n), KPSS (on the residuals) and Diebold-Mariano (on demeaned loss differentials, uniform kernel). A uniform-kernel
  value that is not PSD / not positive is reported (`psd=False`), never silently floored: the caller chooses the
  fallback.
- **EC5 MacKinnon tables embedded.** MacKinnon (1994) p-value coefficients and MacKinnon (2010) critical-value response
  surfaces, for regression `n` / `c` / `ct` with N = 1 (ADF) and `c` / `ct` with N = 2 (Engle-Granger with one
  regressor), transcribed from the papers (the values match statsmodels' `adfvalues.py` transcription and the readers'
  200k-rep Monte Carlo). N ≤ 6 is optional. No statsmodels at runtime.
- **EC6 ADF autolag** (statsmodels-compatible): every lag 0..maxlag is fitted on the **common** sample of n − 1 − maxlag
  observations (information criteria are only comparable on one sample); the chosen lag is refitted on its full sample
  n − 1 − p. `"t-stat"` goes general-to-specific and keeps the last lag with |t| ≥ 1.6448536. maxlag defaults to
  ⌈12(n/100)^{1/4}⌉ capped at n//2 − n_trend − 1.
- **EC7 statarb delegation.** `statarb.hedge_ratios._engle_granger(resid, lags=1)` delegates its regression to the
  shared ADF kernel (regression `"n"`). Its signature, the dict keys `adf_stat`, `critical_values` (the asymptotic
  `_EG_CRIT`, unchanged), `cointegrated_5pct` (still vs `_EG_CRIT["5%"]`), `lags`, `note` and their values stay
  identical (adf_stat rtol 1e-14 vs a frozen copy of the legacy code); new keys `pvalue` and
  `critical_values_finite` are **additive** (CHANGELOG behaviour note). Dependency direction is statarb → econometrics,
  never the reverse. Docstring texts pinned by `statarb/test_kalman_point_in_time.py` ("same-bar", "beta[t-1]") stay.
  **Recorded deviation (§12 (21)).** The plan reads "ADF/KPSS/LB/ARCH-LM reusing statarb `_engle_granger`". The
  contract inverts that: one ADF implementation in econometrics, which statarb calls, pinned bit-identical. statarb's
  `ols_hedge_ratio` and `rolling_ols` keep their own OLS in P6 (plan §1.5 "econometrics owns OLS" is met for new code
  only). The P8 statarb refactor moves them onto `econometrics.regression`.
- **EC8 Test results.** Every test returns a frozen `StatTestResult` (not `TestResult`: pytest would try to collect a
  `Test*` class imported into a test module) with Python floats; `measure` is inherited from a `ReturnSeries` /
  `PriceSeries` / `RVSeries` input (P by default; e.g. "Q" on Q-simulated paths); `conclusion_5pct` agrees with p vs 0.05.
  A series labelled `"traded"` (a `PriceSeries` passed as levels, e.g. ADF or Engle-Granger on prices) gives `"P"`:
  statistical inference on observed data is P, the rule `PriceSeries.log_returns()` already applies.
- **EC9 Covariance substrate only.** `sample_cov`, `cov_to_corr`, `ewma_cov`, `psd_repair`. **No Ledoit-Wolf, no factor
  covariance** (catalog MK.C04 forbids improvising shrinkage; P8 meanvar decides).
- **EC10 Mean equation** zero or constant only (D-P6-6 of reader 1): the master-spec "ARIMA mean + Ljung-Box" step runs
  Ljung-Box on constant-mean residuals; ARMA mean MLE is deferred (§14).
- **EC11 GARCH spec search** in the `arch` index convention (MS-32) on the **same n** observations for every cell (the
  backcast covers pre-sample values), BIC on decimal returns plus `bic_pct = bic_dec + 2n·ln 100` for comparison with
  ×100 studies (GV-10). `garch_spec` imports `dlab.volforecast` **inside the function only** (econometrics never imports
  volforecast at module level).

**DL-rules — distributions (`dlab.distributions`)**
- **DL1 Laws in P6:** `Normal`, `Laplace` (scale 1/√2), `StudentT` (standardized, **innovation-only**: pricing refuses
  it), `TruncatedStudentT` (default `truncation_sd=10.0`), `PoissonNormalMixture` (Merton terminal law, GV-11),
  `Cauchy` (inadmissible demo, `standardized=False`). Not in P6: NIG, VG, skew-t, GED, COS pricing and `cf()` (§14).
- **DL2 κ⁻ method** `second_moment_negative()` (= E[z²·1(z<0)], symbol κ⁻); `prob_negative()` stays as a separate
  diagnostic. Every GJR computation (constraint, σ̄², h-step persistence) uses κ⁻ (GV-07).
- **DL3 Truncation reading B:** the final unit-variance law is supported exactly on ±c (c = `truncation_sd`, default
  10): solve the pre-truncation point a from a/√v(a) = c (brentq on (0, c]; ν = 4 closed form a = √(c² − 3)), then
  Z = W/√v(a) given |W| ≤ a, W the unit-variance t. Constraints ν > 2, c > √3.
- **DL4 Law pricer.** Functional signature `law_price(S, K, T, r, sigma, q=0.0, right="call", *, law, greeks=False,
  method="auto", ...)`, fully broadcast over S, K, T, r, σ, q and an array `right` (so `numerical_greeks` and a
  callable `PricerSpec` can drive it). The OTM side is integrated directly in payoff form with `expm1` (no
  cancellation), the ITM side by parity. Quadrature is a deterministic, non-adaptive composite Gauss-Legendre rule
  (32 nodes per panel, panel width ≤ 0.5 in z, breakpoints at kinks / support ends), so prices are smooth in the
  inputs for finite-difference Greeks. Integration limits satisfy both the Q and the e^x-weighted (share-measure)
  tail criteria, absolute **and strike-relative** (GV-22, GV-28). Laplace prices use the compact closed form in
  `method="auto"` (GV-06); the Normal law always goes through quadrature so Normal ≡ BS stays a real test.
- **DL5 Admissibility.** `InadmissibleLawError(ValueError)` is raised **before any integration** when M_Z(s) is not
  finite in any cell (raw `StudentT`; `Laplace` with s = σ√T ≥ √2) or the law is not standardizable (`Cauchy`); the
  message and attributes name the law, the largest s and the number of offending cells.
- **DL6 Labels.** `PricingResult.measure = "Q-model:law:<law.name>"`, `model_id = "law:<law.name>"` (the price is a
  Q-model price under an assumed terminal law even when the shape was estimated under P; `diagnostics
  ["shape_provenance"]` records e.g. `"P-estimated:garch11-t"`). Vega is ∂V/∂σ at fixed law shape, `vega_kind =
  "sigma"` with `diagnostics["vega_definition"] = "law_sigma: d/dsigma of the variance-matched return sd at fixed law
  shape"`; a callable `PricerSpec` for law-priced rows declares `vol_basis = "model:law:<name>:sigma"` so `exposure`
  never sums it with `bs_iv` rows (L11). Adding a `VEGA_KINDS` entry is an owner question (§15).
- **DL7 Mixture horizon.** `PoissonNormalMixture.from_merton(lam, mu_j, delta, sigma_d, T)` builds the law at horizon
  T and exposes `sigma_total = √(σ_d² + λ(μ_J² + δ²))`; the pricer flags `law_horizon_mismatch` (not an error) when
  priced at T ≠ horizon. Shape-fixed θ of the law pricer is not Merton's θ (documented).
- **DL8 Smiles** wrap `dlab.vol.implied_vol(..., return_info=True)` on the OTM option, re-apply R1 themselves
  (`implied_vol` still collapses a one-element array to a float; its R1 conversion is a deferred owner item), and mask
  prices ≤ `price_floor_rel`·F (default 1e-14, including the exact zeros beyond the truncated-t support) as NaN with code
  `below_price_floor`; `low_vega` stays finite and flagged.
- **DL9 Figures D1–D4** ship in P6 (spec Track D Phase 1; deviation from the plan's P8 figure list, which names G1 and
  V1–V4 only); D5 (CRR → BS, chart edge 11) moves to P8 with the relationship graph.

**VF-rules — volforecast (`dlab.volforecast`)**
- **VF1 Layout.** `base.py` (`ForecastResult`, `FitResult`, `FilterResult`, `ForecastInput`, the `VolModel` /
  `Forecaster` / `PForecastProvider` protocols, the session helper, unit constants), `innovations.py` (normal and
  standardized-t kernels over `distributions.laws`), `recursions.py` (backcast, ARCH/GARCH/GJR/EWMA and general
  GARCH(p, o, q) filters via `scipy.signal.lfilter`), `garch.py` (`GarchSpec`, `fit`, `filter_variance`, `forecast`,
  `forecast_with_params`, `simulate`, `news_impact`, `garch_moments`, `GarchModel` (the `VolModel` binding),
  `GarchForecaster`, `ParamForecaster`), `ewma.py` (with `EWMAModel`), `estimation.py`
  (QMLE driver and standard errors), `evaluation.py` (losses, Mincer-Zarnowitz, Diebold-Mariano, proxies, the
  rolling-origin engine and evaluator), `bridge.py`, `providers.py`, `vrp.py`. **Deviation (recorded):** the
  rolling-origin evaluator lives in `evaluation.py`, not `base.py` (one harness, one owner; plan §1.5's single-owner
  intent kept). No module is named `arch.py` (avoids confusion with the `arch` oracle package).
- **VF2 Units.** Returns are decimal log returns (`ReturnSeries`); variances are decimal² **per session**, unannualized;
  total variance is the sum over sessions; `A` (default `SESSIONS_PER_YEAR`) is display only. Constants live only in
  `volforecast/base.py` (`ANNUALIZATION_DEFAULT = SESSIONS_PER_YEAR`, `PCT_SCALE = 100.0`, `VOL_POINTS = 100.0`); the
  hygiene scan bans the literals elsewhere (§1.3).
- **VF3 Initialization (arch-compatible backcast).** bc = Σ_{i<τ} w_i ε²_{i+1}, w_i = 0.94^i / Σ_j 0.94^j, τ = min(75, n),
  from the **training window's own** first τ observations (`econometrics.covariance.backcast_weights` is the one weight
  rule). Pre-sample ε² = σ² = bc; pre-sample ε²·1(ε<0) = bc/2 (arch; with a skewed law it would be κ⁻·bc — noted for
  later, not reachable in P6). GARCH σ²_1 = ω + (α + β)·bc (GJR adds γ·bc/2); EWMA σ²_1 = bc. `init="sample_var"` is an
  option. The first min(75, n) **in-sample** filtered values depend on later in-window data (perturbing e_60 ×3 moves
  σ²_0 by 1.14% and σ²_10 by 0.42%; index 100 moves nothing ≤ 100): `FitResult.diagnostics["n_backcast_lookahead"] =
  min(75, n)`; the in-sample path is never a signal; the point-in-time σ path is the sequence of rolling one-step
  forecasts. **`mean="constant"`:** the backcast is computed **once**, from the residuals r − r̄ at the starting μ (the
  sample mean of the training window), and held fixed while μ is optimized (as `arch` does). It is not recomputed
  with each trial μ. A `[stats]` oracle case with `mean="Constant"` pins this (§5.4). `econometrics.ewma_cov` uses
  the same weights for Σ_{1|0} and records `diagnostics["n_backcast_lookahead"] = min(75, T)`.
- **VF4 Own QMLE** (plan §7). Optimize on internally RMS-scaled data x = r/s (s = RMS of the sample, demeaned when
  `mean="constant"`; μ is estimated jointly on the scaled data) by
  `scipy.optimize.minimize(method="SLSQP")` in **natural parameters** with bounds ω > 0, α, β ≥ 0, α + γ ≥ 0,
  ν ∈ [2.05, 500] and the linear constraint α + κ⁻γ + β ≤ 1 − 1e-6, from a **deterministic** start grid (no seed). Map
  back ω_dec = ω_x·s², μ_dec = μ_x·s, ℓ_dec = ℓ_x − n·ln s (exactly scale-equivariant; generalizes the spec's ×100 rule
  P9; the ×100 conversion survives only in the `[stats]` oracle tests and `bic_pct`). A constant series (RMS 0) raises;
  n < 100 raises (stated floor). Non-convergence returns `converged=False` with the optimizer message, never silently.
  **Warning safety (binding; G10 runs with `-W error::RuntimeWarning`).** Both failure modes below were measured.
  scipy 1.11.4 SLSQP emits "Values in x were outside bounds during a minimize step, clipping to bounds" (a
  RuntimeWarning from `_check_clip_x`) in 36/40 seeds with a summed objective and 17/40 with a mean objective (probe
  `fa2b_warn_seeds.py`, re-run by the architect). On both scipy versions, `log` of a trial σ² ≤ 0 warns before any
  guard runs. The rules:
  - Evaluate the objective, the finite-difference Hessian and the score stencils inside
    `np.errstate(all="ignore")`.
  - Return the finite penalty `_PENALTY = 1e12` (scaled objective units; never +inf or NaN, which SLSQP's line search
    cannot use) when any σ² ≤ 0 or any term is non-finite.
  - Give the linear constraint α + κ⁻γ + β ≤ 1 − 1e-6 as a `LinearConstraint` (an analytic Jacobian, not a finite
    difference).
  - Wrap every `minimize` call in `warnings.catch_warnings(record=True)` with `simplefilter("always")`. Record every
    captured message in `diagnostics["optimizer_warnings"]` (message → count; the clip message is expected) and
    re-raise none.
  - The same `errstate` rule applies wherever `log`, `exp` or a division can hit 0 or overflow: QLIKE at h = 0, E12
    overflow (RF10), law-pricer tails and log-RV. Each such case produces NaN plus a code, never a warning.
  - Every builder runs their own folders with `-W error::RuntimeWarning` on both venvs before announcing a gate
    (§13.3).
- **VF5 Standard errors.** Non-robust (inverse observed information by a central-difference Hessian) and
  Bollerslev-Wooldridge robust (H⁻¹ J H⁻¹, J = Σ score outer products), both on the scaled problem and mapped back;
  `cov_type="robust"` is the default (as `arch`).
- **VF6 Forecast target = total variance over (t, t + H]** for every model (GARCH, EWMA, RFSV, AR/HAR in variance
  space). Analytic forecasts: E_t σ²_{t+h} = σ̄² + P^{h−1}(σ²_{t+1} − σ̄²) for ARCH(1), GARCH(1,1), GJR(1,1) (P =
  α + κ⁻γ + β); EWMA flat (σ²_{t+1} for every h); general GARCH(p, o, q) by the recursion with E_t ε²_{t+k} =
  E_t σ²_{t+k} for k ≥ 1. σ²_{t+1} uses data up to and including r_t (origin t). Seeded simulation forecasts are a
  cross-check (`method="simulation"`, R3). **Log-space forecasters** (AR / HAR with `space="log"`, the default, and the
  RFSV kernel) set `ForecastResult.variance` = E_t σ²_{t+h} = exp(m_h + v_h/2). Here m_h is the forecast of log RV and
  v_h the model's h-step forecast-error variance of log RV:
  - iterated AR / YW: σ²_ε Σ_{i<h} ψ_i²;
  - direct HAR: the in-window residual variance of the horizon-h regression;
  - RFSV: the E12 term, 4·c(H)ν²h^{2H} (`"paper"`) or 4ν²·MSE_unit (`"discrete"`).

  `log_variance` holds m_h, and `diagnostics["variance_rule"]` = "lognormal: exp(m + v/2)". `bias_correction=False`
  gives exp(m_h) with `diagnostics["variance_rule"] = "exp(m), biased low"` and the flag `jensen_uncorrected`.
  Variance-space versions (`space="var"`) forecast σ² directly.
- **VF7 Evaluator point-in-time.** Forecasters receive a read-only `ForecastInput` that **ends at the origin**
  (slicing by construction); rolling window [t − W + 1, t] or expanding [0, t]; parameters stay stale between refits;
  the refit schedule is anchored to the **first origin** (refit when the origin ordinal i satisfies i mod
  `refit_every` == 0), never counted back from the sample end; warm starts are deterministic.
  `lookahead ∈ {None, "paper", "full_sample"}`. The rules:
  - **Point-in-time flag.** Every evaluation-level flag is `point_in_time = (lookahead is None) and
    all(ForecastResult.point_in_time for every forecast used)`. Per-model flags go in `diagnostics["point_in_time_by_model"]`.
    So a forecaster built with full-sample parameters (`RFSVForecaster(params_provenance="full_sample")`) can never be
    labelled point-in-time by an evaluator run with `lookahead=None`.
  - **Initial refit.** In a lookahead mode the initial `refit=True` call receives the expanding window [0, n − 1]
    (not the last W observations); every origin after it is called with `refit=False`.
  - **Per-forecaster cadence.** A forecaster may override the evaluator's `refit_every` with its own `refit_every`
    attribute (`getattr(f, "refit_every", None)`), as it may override `window`. `roughvol.backtest` uses this for
    AR/HAR (1). RFSV ignores `refit` and refreshes H on absolute anchors (RF7).
  - **Failure policy.**
    - (a) A refit whose fit returns `converged=False`: the forecaster keeps its last converged parameters, records
      the origin in `refit_log` and `diagnostics["refit_failures"]`, and returns NaN with
      `diagnostics["code"] = "no_converged_fit"` while no converged fit exists yet.
    - (b) Out-of-domain trailing estimates (e.g. Ĥ outside the guardrail) give NaN plus a code for that origin and
      never raise.
    - (c) A forecaster that **raises** still stops the evaluation (the exception propagates with the origin in its
      note): raising is reserved for programming and input errors.
    - (d) In the evaluator a forecast f ≤ 0 becomes NaN with code `nonpositive_forecast` (the standalone `qlike`
      kernel keeps its raise).
  - **Masks.** Summary rows use each model's finite rows (count n and `n_nan` reported). DM uses the pairwise mask
    where both forecasts and the target are finite. MZ uses the model's finite rows. Every count goes into
    diagnostics. `nanmean` / `nansum` are never used (L10).
  - **Sessions.** Series dates map to sessions by VF12's rule before any slicing.
  - **Labels.** A forecaster receiving `returns_measure` ≠ `"P"` (or an RV label ≠ `"P"`) raises ValueError naming
    `returns` / `rv`. Fits refuse non-P input at the forecaster seam as well as in `fit` (VF14).
- **VF8 Losses.** QLIKE in two named forms: `"patton"` L = h/f + ln f (defined at a zero proxy; used for averages and
  DM) and `"normalized"` L = h/f − ln(h/f) − 1 (≥ 0, = 0 iff h = f; NaN plus diagnostic where the proxy is 0). Their
  differentials are identical (GV-24). MSE on variance. The standalone `qlike` raises for a forecast ≤ 0; the evaluator
  converts f ≤ 0 to NaN with code `nonpositive_forecast` first (VF7 (d)). Losses are on total variance over the horizon.
- **VF9 Diebold-Mariano** default: uniform (truncated) kernel with lag h − 1, autocovariances divided by n, the HLN
  (1997) factor and t_{n−1} p-values; if the uniform long-run variance is ≤ 0, fall back to Bartlett with lag
  max(h − 1, NW94) and flag it (GV-25).
- **VF10 Mincer-Zarnowitz** reports both the spec-literal levels regression (`"ols"`: h = a + b f + u) and the
  Patton-Sheppard form (`"gls"`: h/f = a·(1/f) + b + u), each with HAC (lags max(NW94, H − 1)) and the Wald test of
  (a, b) = (0, 1); `"gls"` is the inferential default (GV-26).
- **VF11 Bridge.** `forecast_value` prices with σ_BS = √(TV(n)/T_cal) from `core.daycount.total_variance_match`;
  price, discounting and carry use T_cal (ACT/365F), never n/A (GV-15; the catalog GV.C23 "τ basis = n/A" is
  superseded). Label `"P-forecast:<model_id>"`; `exposure` / attribution already refuse P-labelled pricers.
- **VF12 Provider protocol** (D-P6-8): `forecast(asof, horizon_sessions) -> ForecastResult` plus
  `expected_total_variance(provider, asof, expiry, *, holidays=...)` returning the **total** variance over the sessions in
  (asof, expiry] (HP-21). `asof` is a **session date** (EOD close); an instant with a non-zero time of day raises
  (partial sessions are not modelled). Replaces HP §5's `expected_realized_variance(asof, horizon_days) -> float`.
  - **Instant → session rule (one rule, used by every slice in P6).** A series date maps to its session by its UTC
    calendar date: `base.session_dates(dates, name)` returns `dates.astype("datetime64[D]")`. The result must be
    strictly increasing, else ValueError naming the series (two stamps on one UTC date). Selection is always
    `session ≤ asof`, so a `ReturnSeries` stamped 2026-11-24T21:00Z belongs to the asof 2026-11-24 session.
    Without the rule, `np.datetime64("2026-11-24") >= np.datetime64("2026-11-24T21:00")` is False and the asof close
    would be dropped. Documented limitation: stamps that fall on the next UTC date (e.g. an Asia-Pacific close
    reported late) must be passed date-only by the caller.
  - **Origin and horizons.** `ForecastResult.origin` is the **last data session ≤ asof** actually used, and horizons
    count sessions after that origin (the evaluator's meaning). A provider may therefore return an origin before asof:
    a holiday missing from the list, a missing row, or the asof close not yet loaded.
  - **Stale origin.** `expected_total_variance` calls the provider, reads the origin and computes the gap
    g = `busdays_between(origin, asof, holidays, weekmask=weekmask, inclusive="end")`.
    - If g > `max_stale_sessions` (default 3) it raises ValueError naming `asof` and the gap.
    - If 0 < g ≤ the maximum it asks for horizon g + n and returns TV = total_at(g + n) − total_at(g) (total_at(0) = 0),
      with `info["stale_origin"] = True` and `info["gap_sessions"] = g` (`return_info=True`).
    - Friday data with a Monday asof gives g = 1: Monday's own session is forecast, then the n sessions after it.
  - `ArrayProvider`, `ModelProvider`, `RFSVProvider` and `vrp_term_structure` use this rule. Each provider row or
    window is keyed by its data session.
- **VF13 VRP** = σ²_MF − TV/T_cal on the same T_cal for both legs (VRP_total = σ²_MF·T_cal − TV). It is the one
  sanctioned Q-minus-P difference: its fields carry both labels in `measures` (like Algorithm E's fear ratio), never a
  single label (owner question §15). `measures.variance_risk_premium` (legacy, pinned) stays unchanged.
- **VF14 Model ids and labels.** `GarchSpec.model_id`: `arch{p}-{dist}` (o = q = 0), `garch{p}{q}-{dist}` (o = 0),
  `gjr{p}{q}-{dist}` (o = 1; P6 allows o ∈ {0, 1}, o ≤ p); dist ∈ {`normal`, `t`}; mean in `params`. EWMA `ewma`.
  Forecast labels `"P-forecast:<model_id>"` (e.g. `P-forecast:garch11-normal`, `P-forecast:gjr11-t`, `P-forecast:ewma`).
  Fits require a P-labelled input (`"P"`); any other label raises ValueError naming `returns`.
- **VF15 EWMA** λ = 0.94 fixed by default (no estimation, no look-ahead). QMLE of λ (`fit_ewma_lambda`) is not part of
  the binding API in P6 (§14 optional).
- **VF16 No `_util/optim.py`** in P6 (plan §2.2 lists it but it does not exist): the optimizer, multistart grid and
  Hessian/sandwich helpers are private to `volforecast/estimation.py`; P7 calibration may promote them (owner question).

**RF-rules — roughvol (`dlab.roughvol`)**
- **RF1 Layout:** `fbm.py` (RV.C01), `scaling.py` (RV.C02), `rfsv.py` (RV.C03), `forecast.py` (RV.C04; kernel,
  E11/E12, `RFSVForecaster`, `RFSVProvider`), `benchmarks.py` (RV.C05), `evaluate.py` (RV.C06 + RV.C10 rolling-H; P ratio
  and `BacktestTable` on the volforecast rolling-origin engine), `longmemory.py` (RV.C07; renamed from the spec's
  `diagnostics.py` — `dlab.diagnostics` is a package), `bias.py` (RV.C08 + RV-noise extension), `adapters.py` (RV.C09,
  numpy only; the pandas side already exists as `dlab.data.io.rv_series_from_pandas`). No roughvol `ForecastResult`
  (name clash; its fields go in `volforecast.ForecastResult.diagnostics`), no second rolling loop, no `sandbox/`.
- **RF2 Time unit** = trading sessions (spec §3.0). H ∈ (0, 1) for `fbm` / `rfsv` / `bias`; H ∈ (0, ½) strictly for
  `forecast.py` only (RV-19).
- **RF3 Seeds and streams.** `rng, info = make_rng(seed)`; `fgn_rng, price_rng, noise_rng = rng.spawn(3)` (spawning does
  not advance `rng`); Davies-Harte draws `z = fgn_rng.standard_normal((n_paths, 2, m))` (normative; batch-invariant).
- **RF4 E10** autocovariance from the **spectral form** for every H (canonical), with the split quadrature of §7.3 (ε =
  min(1, 1/Δ): `weight="alg"` on [0, ε], QAWO `weight="cos"` on [ε, 1], QAWF on [1, ∞)); any `IntegrationWarning` → NaN
  plus a diagnostic; the corrected closed form (u^{2H−2}) exists only for H > ½ as a cross-check (RV-02, RV-14, RV-24).
- **RF5 Kernel.** Bucket masses w_k = Wc(k/Δ) − Wc((k+1)/Δ) with the complement Wc(x) = I_{1/(1+x)}(½ + H, ½ − H)
  (`scipy.special.betainc`; no cancellation); K = 1000 sessions (plan §7), left alignment (paper), renormalized under
  short history with flag `short_history`. **Cache per (H, Δ, K)**, not per K_used. Under short history the weights
  are the prefix w[:K_used] divided by its cumulative sum W(K_used/Δ). The telescoping masses make this exact, and
  `raw_mass` comes from the cumulative sum. Rebuilding with `betainc` at every origin of an expanding backtest costs
  0.92 s per 10,020 rebuilds (probe `fa8_kernel_cost.py`); the prefix rule costs 0.027 s per (H, Δ).
- **RF6 E12 correction** `"paper"` (c(H) from continuous observation; R-exact) by default; `"discrete"` [X] uses the
  exact variogram MSE of the actual weights.
- **RF7 Look-ahead and parameter provenance.**
  - **Trailing default.** `RFSVForecaster()` and `RFSVProvider` use a trailing H and ν: L_H = `hurst_window` = 1000
    sessions, minimum `min_hurst_obs` = 300 = 10·maxΔ, refreshed every `refresh_every` = 20 sessions, ν re-estimated
    for E12 with H.
  - **Absolute anchors.** Refreshes happen at the series indices a_j = `min_hurst_obs` − 1 + j·`refresh_every`. At
    origin t the forecaster uses the fit on [max(0, a − L_H + 1), a], where a is the largest anchor ≤ t.
  - **Stateless.** Results are a pure function of (data ≤ origin, origin index), with call-order invariance for the
    provider. Caching is allowed, keyed on (a, the bytes of the fitted window). The forecaster ignores the evaluator's
    `refit` flag (documented).
  - **NaN cases (never raise).** Before index `min_hurst_obs` − 1: NaN with code `insufficient_history`. A trailing Ĥ
    outside `HURST_GUARDRAIL` (0.02, 0.45): NaN with code `h_outside_guardrail` for that origin, unless
    `allow_h_outside_guardrail=True`.
  - **Raises.** Only a user-supplied H outside (0, ½) (RF2) or outside the guardrail without the allow flag.
  - **Given parameters.** H and ν given → fixed, and `params_provenance` is **required**:
    - `"given_ex_ante"`: the caller certifies that the values were fixed before the sample; `point_in_time` follows
      the data.
    - `"full_sample"`: estimated on the evaluated sample; every `ForecastResult` has `point_in_time=False`.

    H and ν are given together or not at all (ValueError otherwise).
  - **Paper look-ahead.** The paper look-ahead (whole-sample Ĥ, ν̂ — spec §3.7 footnote 14, §6.7) lives in
    **`roughvol.backtest(lookahead="paper")`**. It runs `fit_scaling` on the whole RV series and builds
    `RFSVForecaster(H=Ĥ, nu=ν̂, params_provenance="full_sample")`, while AR / HAR keep their own rolling windows. A
    forecaster only ever sees data ≤ origin (VF7), so it cannot compute whole-sample parameters itself; RFSVForecaster
    has no `lookahead` argument. `RFSVProvider(lookahead="paper")` does the same at construction over its whole series.
- **RF8 AR benchmark** p lags (not p + 1; RV-06), Yule-Walker by Levinson-Durbin on the demeaned window, biased
  autocovariance; `method="iterated_yw"` (default; Table 5.1/5.2 replication) or `"direct_ols"`. A near-unit-root
  window (smallest eigenvalue of the Toeplitz autocovariance matrix below 1e-8 of its largest, or a reflection
  coefficient with |κ| ≥ 1 − 1e-6) records `diagnostics["yw_condition_warning"]` with the condition number (spec
  §6.6). HAR `convention="paper"` stores the **spec-literal regressors** (replication first, spec §3.7): log σ²_t,
  (1/5)·Σ_{i=0..5} log σ²_{t−i} and (1/20)·Σ_{i=0..20} log σ²_{t−i} (6 and 21 terms, divided by 5 and 20).
  `"corsi"` stores (1/5)·Σ_{i=0..4} and (1/22)·Σ_{i=0..21}. Only the window lengths change forecasts. The divisors only
  rescale C (RV-21), and a test pins that paper-literal forecasts equal those of the 6/21-term **means** to rtol 1e-12.
- **RF9 Acceptance on daily-averaged proxies** (`steps_per_day ≥ 8`, full-day average) per RV-16; point-sampled results
  are documented diagnostics, not gates; no HAR < AR ordering (RV-11).
- **RF10 Overflow** in E12 → NaN plus a diagnostic (replaces spec §6.5's "clip exponent, warn").
- **RF11 Missing data.** NaN can only arrive through raw arrays → raise by default (`nan_policy="drop"` available);
  zero RV → `zero_policy="drop"` (spec default) with a warning, count and dates recorded (`"raise"` optional). Lags are
  positional, so every drop is recorded. **Recorded deviation (§12 (22)):** the spec's NaN default is "drop with a
  count warning" (§6.1, §7.2 item 8). P6 raises by default (AGENTS "no silent failure"; an `RVSeries` cannot carry NaN
  anyway), and drop is an explicit opt-in.
- **RF12 Explicit drift.** The optional price path requires `mu` (no default); the paper replication passes `mu=0.0`.
  `rho` (leverage) accepts only `None` in P6.
- **RF13 Scaling SEs** are labelled `se_kind="ols_descriptive"` (they understate sd(Ĥ) 5–9×, RV-23);
  `se_method="simulation"` [X] is a seeded parametric bootstrap.
- **RF14 One short-series rule:** `fit_scaling` raises when T < 10·maxΔ (spec §6.1); the §6.2 "exclude Δ ≥ T/10 with a
  warning" variant is not implemented.

**GS-rules — greeks.surfaces and greeks.shadow**
- **GS1 Surfaces** are data objects (`GreekSurface`), computed through `dlab.greeks.bsm` (single option) or
  `dlab.exposure` (positions, books, structures as Books); display scaling only through `dlab.greeks.units.to_display`;
  no `core.market.scenario_grid` (it floors σ at 1e-8 silently).
- **GS2 τ_min clamp** τ_eff = max(τ, τ_min), τ_min = `tau_min_minutes`/(DAYS_PER_YEAR·24·60) years (ACT/365F; default
  1 minute = 1.902587519025875e-06). Clamped cells are recorded (`tau_clamped` mask, `n_clamped`); τ < 0 raises;
  `tau_min_minutes=None` disables the clamp (R2 NaN cells appear). The clamp sits above bsm's 1e-12 degenerate branch.
- **GS3 Time axis.** Canonical `"tau"` (ACT/365F years); `"elapsed"` for multi-expiry packages; `"sessions"` (τ = n/A) is
  a labelled trading-time replication mode (records `basis="trading_time"`, A and the GV-15 caveat). A is the
  keyword-only `sessions_per_year=SESSIONS_PER_YEAR` (`dlab.core.daycount`). It is never derived from
  `ConventionSet.time_basis`, which can only be 365 or 252, and no literal 252 appears (§1.3).
- **GS8 σ → 0 (ERRATA GV-18; spec §7.2 P14 not adopted).** No σ clamp: the `"sigma"` and `"vol_shift"` axes may
  reach σ = 0. bsm's degenerate branch gives finite forward-moneyness limits everywhere except the forward kink
  S = K·e^{−bτ}, where the R2 NaN-plus-warning cells appear. They are counted in `diagnostics["nan_cells"]` with the
  reason `sigma_zero_kink`. Spec P14's σ_min = 1e-4 floor is recorded as not adopted (a silent floor is what GS1
  bans in `scenario_grid`).
- **GS4 Import discipline.** `surfaces.py` and `shadow.py` import `dlab.exposure`, `dlab.structures` and
  `dlab.econometrics` **inside functions only** (dlab/__init__ imports greeks before exposure, and exposure imports
  greeks); module level is numpy, scipy, `dlab.core`, `dlab._util`, `dlab.greeks.bsm` / `units` only.
- **GS5 Scope.** Sticky-strike only. Regimes (GV.C05, G3/G4 flip map) → P8; rendering of G1/G2 (Helvia trio) and
  V1–V4 → P8 (P6 asserts the GV-08 magnitudes numerically). Skew-implied spot-vol β → P7 with `vol.surface` (GV-30).
- **GS6 Shadow Greeks** are exact total derivatives along σ(S) = σ₀ + s·(S − S₀)/S₀ (linear in dS/S₀); the η coefficient
  is (ν + [Vanna + (s/S)·Volga]·ΔS) (GV-05). Inputs must have `vega_kind="sigma"` on `bs_iv`.
- **GS7 Trailing β** by `econometrics.regression.rolling_ols` on (Δσ_t, simple return_t) over pairs (t − w, t]; β[t]
  is the value to **hold from close t** (a bar-t signal uses β[t − 1], the statarb rule); window 60 by default;
  `lookahead="full_sample"` is a labelled diagnostic (`point_in_time=False`). Input rules (spec §3.6):
  - Spot and IV must be aligned. If `dates` is given for both, they must be identical, else ValueError naming `iv`.
  - Runs of unchanged IV (Δσ = 0 exactly; stale quotes) bias β toward 0. Their count and longest run go in
    `diagnostics["zero_dsig_runs"]`, with a warning when the longest run is ≥ 5 pairs.
  - `iv_tag` names the series semantics: `"fixed_strike"` gives the s that Δ^sh / Γ^sh assume, while
    `"atm_constant_maturity"` is a sticky-moneyness β, documented with the GV-30 sign note.
    `"unspecified"` is recorded as such.

**QL-rules — structures QuoteLadder / LadderPricer**
- **QL1 Placement.** New module `structures/ladder.py` [N] (`QuoteLadder`, `LadderPricer`, `LadderArbitrageError
  (StructureError)`), so B9 owns one file; plus two targeted [X] edits: `structures/roll.py` (the `strike_range` bracket
  guard, QL6) and `structures/pricing.py::deep_leg_check` (the `kind == "quotes"` branch, QL5). The lead updates the
  Phase 4 pins at G9 (§10.6). Deviation from SPEC §5.2's marks.py / pricing.py placement (recorded).
- **QL2 Node refusal.** At construction `dlab.diagnostics.check_chain(..., policy=TolerancePolicy(mode="market"),
  measure="traded")` (Phase 5 battery, imported lazily inside the constructor); any ERROR finding raises
  `LadderArbitrageError` with `.check_id`, `.at_K`, `.magnitude`, `.tol`, `.report`.
- **QL3 Interpolant refusal (exact, global).** PCHIP on call prices preserves monotone data but neither convexity
  (DO-20) nor the call-slope bound (DO-28). The interpolant itself is checked exactly: f'' is linear on each interval
  (both one-sided ends), f' quadratic (ends and vertex). Refuse when min f''·h² < −tol or f' leaves [−e^{−rT}, 0] by more
  than tol/h, tol = max(1e-6·S, half-spread band) in price units. Scope: the **whole** ladder (owner question: the
  region the solve uses).
  - **Check precedence (deterministic).** The node battery (QL2, `check_chain` order) runs first, then `interp.slope`,
    `interp.convexity` and `interp.monotone`. The raised `check_id` is the first failing check in that order, and
    `.at_K` / `.magnitude` refer to its worst interval.
  - **Full report.** `LadderArbitrageError.report` lists **every** failure (check_id, interval, K, magnitude, tol),
    so the outcome never depends on evaluation order.
  - **Evidence.** On the DO mock every slope breach comes with a convexity breach: 43 of 43 slope-breaching ladders
    for lo ∈ [0.3, 0.7] and step ∈ [0.025, 0.2] (`arch_rev2/ladder_precedence.py`). With this precedence those
    ladders report `interp.slope`. A slope-only failure is tested on a constructed convex ladder (§10.4 G17b). The
    slope check decides the outcome on its own only under a solve-region scope (owner question 14b) or spread
    tolerances.
- **QL4 No extrapolation.** `call(K)` / `put(K)` outside [K_min, K_max] raise ValueError naming K and the range; the
  deep leg is the only exception: for role `"deep"` with K_d < K_min, C(K_d) = S e^{−qT} − K_d e^{−rT} (parity with a
  negligible deep put — a negligibility assumption, labelled), with the arbitrage bounds of the deep put recorded and a
  warning when the upper bound exceeds `DEEP_LEG_ATOL` (record + warn, not refuse; owner question).
- **QL5 Labels (one label at the pricer seam).**
  - **`QuoteLadder`** (the data object) carries mixed `measures`: node strikes and calls `("traded",)`, interpolated
    values from `call(K)` / `put(K)` `("Q-model-free",)`, `model_id "quote_ladder:pchip"`.
  - **`LadderPricer`**, its `pricer_spec()`, and everything that flows through the PackagePricer seam (RollResult,
    MarkResult, blotter, exposure scenario grids, `book_surface` / `structure_surface`) carry
    **`"Q-model:quote_ladder_sticky_strike"`** with `model_id "quote_ladder:pchip:sticky_strike"` at **every** state.
    `diagnostics["quote_state"]` records whether spot / r / q / T still equal the ladder's.
  - **Why one label.** The `pricer_spec()` callable is BS sticky-strike at the frozen σ_L(K) (`bsm.price`,
    `vol_basis="bs_iv"`). Exposure reprices through it at bumped S, σ and τ. At the quote state it reproduces the
    ladder prices exactly (σ_L is the IV of the ladder price), so the sticky-strike model label is true at every
    state. A static `"Q-model-free"` declaration would mislabel every bumped revaluation, and the ladder Greeks are
    BS sticky-strike [H].
  - **Why not mixed labels at the seam.** Phase 4's `RollResult`, `MarkResult` and `StructurePricing` carry a single
    `measure` (`roll.py` builds `RollResult(..., measure=sp.measure)`). P6 does not widen those types (B9's Phase 4
    edits are limited to §10.2), so mixed price / Greek labels at the seam are recorded for P7 (§14).
  - The structures bridge check (`bridge.py` compares the `price_positions` labels with the pricer's `measure`,
    `model_id`, `vega_kind` and `vol_basis`) passes, because the pricer and its PricerSpec declare the same four
    values.
  - `deep_leg_check` for kind `"quotes"` reports reference `"forward_intrinsic"`, assumption
    `"negligible deep put"` and `diagnostics["deep_put_bounds"]`.
- **QL6 Bracket vs quoted range.** A pricer may expose `strike_range` (None for engines; `getattr` default None).
  `solve_plug` raises ValueError naming `bracket` and the range when [bracket[0]·L, bracket[1]·L] is not inside it
  (before any pricing, never clamped); bracket expansion is capped at K_max; g(K_max) < 0 raises `PlugExistenceError`
  case `"d"` with detail `"plug above the highest quoted strike (no extrapolation)"`; fixed legs K_a, K_b must lie in the
  range (ValueError naming the role).

### 0.4 ERRATA entries the lead adds at kickoff (wave 0; trace_check validates ids)
Append to specs/ERRATA.md as `## Phase 6 additions (<kickoff date>)`, in the Phase 5 format (preamble naming the oracle
the package `src/dlab/tests/_p6_oracle/` and stating that every number was re-measured with it; "### New entries"; "###
Clarifications to existing entries (no new id)"). Ids below assume the 2026-11-24 next-free map (header note).

**GV-23** · ADDITIONAL (M) · SPEC_GREEKS §6 A13 and §8 Phase 1 acceptance ("EWMA bridge σ flat in n; GARCH bridge σ →
long-run")
- *Issue:* Once total variance is matched (GV-15), the pricing σ_BS = √(TV/T_cal) is not flat for a flat per-session
  forecast, and its GARCH limit is not the A-annualized long-run vol.
- *Evidence:* constant per-session variance 0.18²/252: σ_BS = 0.185511 (n 22 in 30 calendar days), 0.181246 (n 21 over
  Thanksgiving 2026-11-24 → 12-24), 0.125071 (Fri → Mon, n 1, T 3/365), 0.153181 (Wed → Fri over Thanksgiving, n 1,
  T 2/365), 0.216630 (Thu → Fri, n 1, T 1/365), 0.179643 (one year 2026-11-24 → 2027-11-24 with 10 holidays, n 251).
  The material defect is the non-flat σ_BS at short n (weekend and holiday jumps). Over long horizons GARCH
  (1e-6, .08, .90) tends to √(σ̄²·n/T_cal). Sessions per calendar year approach about 251–252, so the long-run gap to
  √(252·σ̄²) = 0.1122497216 is only √(n/(A·T_cal)) − 1 (−0.2% at 251 sessions: 0.11203 vs 0.11225).
- *Correction:* State the flatness / long-run acceptances on the session basis (the per-session path, or √(A·E σ²)),
  and assert σ_BS²·T_cal = TV exactly.

**GV-24** · ADDITIONAL (L) · §3.9 QLIKE
- *Issue:* The normalized form h/f − ln(h/f) − 1 is +∞ at a zero proxy; squared returns of an unchanged close are
  exactly 0.
- *Evidence:* proxy 0, f 1e-4: normalized +∞; Patton h/f + ln f = −9.210340371976. On proxy [1, 2, .5, 3]e-4 with
  f1 [1.2, 1.5, .8, 2.0]e-4 and f2 [.9, 2.5, .4, 2.6]e-4 the normalized and Patton loss differentials agree to 8.9e-16.
- *Correction:* Use the Patton form for averages and DM; report the normalized mean only on rows with proxy > 0, with
  the excluded count.

**GV-25** · ADDITIONAL (M) · §3.9 "DM on loss differentials (HAC variance)" (kernel unspecified)
- *Issue:* Bartlett with lag h − 1 is oversized for h-step overlapping forecasts.
- *Evidence:* MA(4) differential, n 200, 4000 reps, nominal .05 (se .0034): Bartlett + HLN 0.1067 (L 4), 0.0963 (L 8),
  0.0815 (L 12); uniform without HLN 0.0643; uniform + HLN + t_{n−1} 0.0550; iid h = 1 uniform + HLN 0.0542.
- *Correction:* Default the DM (1995) uniform kernel with lag h − 1 plus the HLN (1997) correction and t_{n−1}; Bartlett
  only as a flagged fallback when the uniform variance is ≤ 0.

**GV-26** · ADDITIONAL (M) · §3.9 Mincer-Zarnowitz (levels)
- *Issue:* With a squared-return proxy the levels HAC Wald test of (a, b) = (0, 1) is oversized even when the forecast is
  the true conditional variance.
- *Evidence:* 400 reps, NW94 lags: levels size 0.165 (n 2000, mean b̂ 0.903) and 0.128 (n 10000, mean b̂ 0.964); the
  Patton-Sheppard form h/f on [1/f, 1] gives 0.075 and 0.052 (se .011).
- *Correction:* Report both forms; use the GLS form for inference and acceptance tests.

**GV-27** · ADDITIONAL (L) · §9.5 / catalog GV.C17 ("true params within 2 SE at n = 5000"); §6 A11 ("params vs arch to
1e-4 relative")
- *Issue:* A joint 2-SE rule on three parameters fails at a known rate, so a fixed-seed test depends on the seed; 1e-4
  relative parameter agreement with `arch` is set by optimizer stopping, not the model.
- *Evidence:* GARCH (1e-6, .08, .90), n 5000, own QMLE, 60 seeds: per-parameter 2-SE coverage 0.967 / 0.950 / 0.950,
  joint 0.933 (4 seeds fail); within z_B(3, .01) = 2.935: 60/60. Seed 0: ω̂ 8.29402e-7 (SE 1.936e-7, 23% relative).
- *Correction:* Per-parameter Bonferroni bands z_B(3, .01) plus a slow coverage test; compare with `arch` at fixed
  parameters (σ² path and log-likelihood, rtol 1e-10) and fitted parameters within 0.05·SE.

**GV-28** · ADDITIONAL (M) · §6 A9 x_max rule ("tail mass < 1e-14"; extends GV-22)
- *Issue:* An absolute tail criterion bounds absolute, not relative, price error, so deep-OTM prices and wing IVs are
  corrupted.
- *Evidence:* Normal law, S 100, T .5, r .03, q .01, σ .2, z_hi = s + 8.5: relative error 3.1e-8 for OTM ≥ 1e-10·F,
  2.37e-6 for ≥ 1e-12·F, 5.8e-3 for ≥ 1e-16·F, ≈ 100% at 4e-18·F. With a strike-relative limit (z_hi ≥ z_k + 12) the
  error is ≤ 5.8e-13 down to 4e-18·F and the IV stays flat to 1.6e-15 for OTM ≥ 1e-14·F.
- *Correction:* Make the limits strike-relative as well (tail ≤ ε_rel × OTM integral) and integrate the OTM side
  directly.

**GV-29** · ADDITIONAL (L) · §9.6 ("variance-matched non-normal laws change wings, barely change ATM; expect D2
differences small at ATM")
- *Issue:* False for the Track D laws.
- *Evidence:* S 100, T .5, r .03, q .01, σ .2: Laplace ATM-forward IV 0.17822626 (−2.18 vol pts); D2 Laplace − BS at
  K 70 / 85 / 100 / 115 / 130: +0.071075 / +0.055729 / −0.620037 / +0.097137 / +0.279329 (the largest absolute difference is
  ATM); truncated-t ν 4, c 10 ATM IV 0.18042693.
- *Correction:* Expect ATM IV ≈ σ·E|Z|/√(2/π) to first order (lower), wings higher; only relative differences peak in the
  wings.

**GV-30** · ADDITIONAL (L) · §3.6 ("β … from the skew under a sticky-delta assumption")
- *Issue:* Under sticky-delta a downward skew gives s > 0, the opposite sign to the leverage s < 0 the §3.6 mechanism
  assumes; sticky-strike gives 0.
- *Evidence:* DO mock skew (slope −0.088 per unit ln K at the money): sticky-delta d σ_K / d ln S = +0.088; sticky-local-vol
  ≈ d σ/d ln K = −0.088.
- *Correction:* Name the smile-dynamics rule and its sign; P6 ships only the historical trailing β (skew-implied rules
  → P7 with `vol.surface`).

**RV-23** · ADDITIONAL (M) · §1.4 / §3.2 step 3 ("estimates with standard errors")
- *Issue:* The OLS SEs of the scaling regression ignore the cross-Δ dependence and understate the sampling sd of Ĥ.
- *Evidence:* T 3500, ν .3, 200 seeds: MC sd(Ĥ) 0.00889 / 0.01088 / 0.01578 vs median OLS SE(ζ₂)/2 0.00171 / 0.00175 /
  0.00179 at H .10 / .14 / .30 (ratio 5.2 / 6.2 / 8.8).
- *Correction:* Label the OLS SEs descriptive; offer a simulation (parametric bootstrap) SE.

**RV-24** · ADDITIONAL (M) · catalog RV.C03 E10 quadrature recipe (quad on [0, 1] + `weight="cos"` on [1, ∞))
- *Issue:* The recipe silently returns wrong-signed covariances at large Δ (only an IntegrationWarning).
- *Evidence:* H .14, α .5, Δ 5000: +5.786e-6 vs the true −1.5759e-8; H .3, α .2, Δ 5000: +3.52e-6 vs −1.7898e-6. The split
  at ε = 1/Δ (alg on [0, ε], QAWO on [ε, 1], QAWF on [1, ∞)) gives ratios 0.99998618 and 1.0000006 to the two-term
  asymptote.
- *Correction:* Mandate the ε-split, scale `epsabs` to Var, and return NaN plus a diagnostic on any IntegrationWarning.

**RV-25** · ADDITIONAL (L) · §3.9 procedure 2 (fractional differencing)
- *Issue:* Without demeaning, the truncated-weight transient −m·Σ_{j≤t}π_j dominates the ACF.
- *Evidence:* RFSV daily reference simulations: undemeaned lag-1 ACF 0.27–0.34 (0.13–0.16 with 100 burn-in), 98–100% of
  lags outside the Bartlett bands; demeaned max |ACF| over lags 1..50 is 0.079–0.124 (share outside bands 0.16–0.54 vs
  iid 0.047).
- *Correction:* Demean before differencing; assert Fig 4.2 whiteness qualitatively (max |ACF| ≤ 0.2), not by band
  coverage.

**RV-26** · ADDITIONAL (L) · §9.1 iid V(t) fixture (refines RV-08)
- *Issue:* The ±0.05 tolerance on a single N = 3500 path is infeasible.
- *Evidence:* exact expected slope 0.991755 (N 3500); MC single-path sd 0.058–0.062 (fails about 35–40% of seeds);
  N = 1e5 sd 0.011.
- *Correction:* Test the 20-seed mean (in [0.94, 1.04]) or one N = 1e5 path (|slope − 1| ≤ 0.05).

**RV-27** · ADDITIONAL (L) · §6.3 / §8 Phase 1 (R² ≥ 0.95 gate)
- *Issue:* Exact fBM fails the gate at low H.
- *Evidence:* T 3500, 200 seeds, Δ 1..30: share of fits with R² < 0.95 at H .06 is 0.275 (q .5), 0.08 (q 1), 0.045 (q 2),
  0.06 (q 3), min 0.865; ≤ 0.01 at H .10, ≤ 0.005 at H .14, 0 at H .30.
- *Correction:* R² < 0.95 is a warning only.

**MS-32** · ADDITIONAL (L) · MASTER §3.10 / §6.10 GARCH(p, q) and spec search "p ≥ 1"
- *Issue:* The formula indexes p over ε² lags and q over σ² lags (the `arch` package convention), the opposite of
  Bollerslev (1986), where p counts σ² lags; "p ≥ 1" means at least one ARCH term.
- *Evidence:* MASTER §3.10 σ²_t = ω + Σ_{i≤p} α_i ε²_{t−i} + Σ_{j≤q} β_j σ²_{t−j}; simulated GARCH(1,1) (n 5000, seed 0)
  BIC_dec argmin at (p, q) = (1, 1) in this convention: −35724.231 (1,0), −36151.891 (1,1), −36143.374 (1,2), −35813.823
  (2,0), −36148.166 (2,1), −36139.649 (2,2).
- *Correction:* Every API states the convention; dlab uses the `arch` one so the oracle compares directly.

**DO-28** · ADDITIONAL (M) · SPEC_DEFINED_OUTCOME §5.2 QuoteLadder (PCHIP on call prices; extends DO-20)
- *Issue:* PCHIP can breach the call-slope bound dC/dK ≥ −e^{−rT} between nodes although every node secant satisfies it
  (the endpoint derivative rule is steeper than the first secant for convex data).
- *Evidence:* Ticket-A mock (S0 = L = 745.38, r .042, q .0118, T 1, skew (.16, .55, .09)), ladder 0.6–1.5 L step 0.1 L:
  m₀ = −0.964713 vs −e^{−rT} = −0.958870 (excess −5.843101e-3) on [447.228, 460.065] while node secants keep a +1.135690e-2
  margin; 0.4–1.5 L step 0.2: −1.261260e-2; 0.5–1.5 L step 0.1: −2.695497e-3; 0.7–1.5 L step 0.1: no breach. On the
  mock every slope breach comes with a convexity breach: min f''h² is −1.960209 at 0.7 L for 0.6–1.5 / 0.1 and
  0.5–1.5 / 0.1, and −33.65879 at 0.8 L for 0.4–1.5 / 0.2. A scan over lo ∈ [0.3, 0.7] and step ∈ [0.025, 0.2] finds
  43 slope-breaching ladders and none that breach slope alone. A convex ladder can breach slope alone:
  K = [100, 200, 300], C = [300, 205, 175] (node-feasible at S 380, r .042, q 0, T 1) gives PCHIP m₀ = −1.275 vs
  −e^{−rT} = −0.958870, with min f'' = +2.4e-4.
- *Correction:* Check the interpolant's slope bound exactly as well as its convexity, and report every failing check.

**Clarifications to existing entries (no new id; each with its evidence line):**
- **GV-15:** mismatch of the A-annualized σ²·n/A against T_cal (ratio delivered/true total variance = A·T_cal/n, A 252):
  0.941469 (2026-11-02 → 12-02, n 22), 0.986301 (2026-11-24 → 12-24 with 2026-11-26, n 21), 2.071233 (Fri → Mon), 1.380822
  (Wed → Fri over Thanksgiving), 0.690411 (Thu → Fri), 1.003984 (one year, n 251). GV-15's 365/252 = 1.448413 arises only
  when sessions are passed as calendar days. ATM call S = K = 100, r 4%, q 1%: spec 2.179644 vs matched 2.242453 (n 22),
  0.663283 vs 0.464696 (weekend). Catalog GV.C23's "τ basis must equal n/A" is superseded: carry and discounting stay on
  T_cal.
- **HP-21:** VRP mixed-basis error with MFIV 0.04 and a constant forecast 0.18²/252: +6.29% (n 21, T 30/365: VRP 0.00715000
  vs mixed 0.00760), +36.06% (n 22: 0.00558571), −68.80% (Fri → Mon: 0.02435714); vol points 1.875431 / 1.448912 / 7.492859.
- **GV-07:** forecast-domain evidence: standardized skew-normal(a = −4) P(z<0) 0.4388563096, κ⁻ 0.6090867017; GJR (1e-6, .03,
  .09, .90): persistence 0.984818 (κ⁻) vs 0.969497 (P(z<0)), σ̄² 6.586662e-5 vs 3.278373e-5; MC (1e5 paths) E σ²_{t+60}
  7.935779e-5 (se 4.2e-7) vs 7.922128e-5 (κ⁻, z +0.32) and 4.339810e-5 (P(z<0), z +84.8).
- **GV-10:** ℓ_pct = ℓ_dec − n·ln 100 verified (n 2000: ℓ(100r; 1e4ω) − ℓ(r; ω) = −9210.3403719762 for GARCH, GJR and
  std-t); BIC_pct = BIC_dec + 2n·ln 100 (simulated GARCH(1,1) n 5000: 9899.811 on ×100 returns).
- **GV-08:** the volga extremum location depends on the grid: 11.908 sessions on geomspace(1, 60, 120), 11.989 on 240
  points, 11.9414 continuous; the value −22.3903 $k and the vanna and charm ranges stand.
- **DO-20:** node-clean ladders whose PCHIP is not convex (Phase 5 `check_chain` passes their nodes): 0.7–1.5 L at 10%: min
  f'' −1.973966e-4 at 596.304 (BL density −2.0586e-4); 0.5–1.5 L at 5%: −1.414165e-5 at 0.55 L.
- **RV-01:** the paper's E12 correction is low by 1.75% / 0.91% / 0.51% at Δ 1 / 5 / 20 (exact unconditional
  E[σ²]/forecast 1.017503 / 1.009086 / 1.005128 for H .14, ν .3, left kernel K 1000, point-sampled; MC 1.028 / 1.012 /
  1.010, SE 0.03–0.045).
- **RV-09:** 400-seed sds of Ĥ − H are 0.0087 / 0.0107 / 0.0159 at H .10 / .14 / .30 (99th percentile |err| 0.023 /
  0.027 / 0.043).
- **RV-11:** on daily-averaged proxies (steps_per_day 8) RFSV has the lowest P at every Δ ∈ {1, 5, 20} in 8/8 seeds; on
  point-sampled data it is worst at Δ = 1 in 8/8; HAR beats every AR at Δ = 20 in only 3/8.
- **RV-13:** the large-lag leading term is ν²α^{−2}H(2H − 1)Δ^{2H−2}, twice RV-13's printed ½ν²α^{−2}H(2H − 1)Δ^{2H−2}
  (spectral / printed = 2.0009 at H .14, α .5, Δ 200; spectral / corrected = 1.00047); the sign and the negativity
  conclusion stand.
- **RV-22:** the Euler stationary-variance excess is ≈ 0.74·αδt (H .14, α .5: +42.5% at δt 1, +3.71% at .1, +0.39% at
  .01); tests compare against the exact discrete-scheme variance.
- **Catalog RV.C02 / RV.C04:** the offset-average vs overlap gap is path-dependent, not ≤ 3e-4 for every q. The
  100-seed maximum is ≈ 0.13·Δ/T (1.01e-3 / 1.08e-3 / 1.06e-3 at H .10 / .14 / .30 with T 3500, Δ ≤ 30). Tests use
  the bound 0.5·Δ/T. The exact left / centered kernel MSE/Δ^{2H} at Δ = 1 (K 1000, H .14) is 0.7911 / 0.7639.
- **MS stale-claims ("statarb uses statsmodels coint"; `_EG_CRIT` "MacKinnon (2010) asymptotic"):** the 1% and 5% values
  −3.90 / −3.34 equal the MacKinnon (2010) N = 2 `c` τ∞ (−3.89644 / −3.33613) rounded to 2 dp; the 10% value −3.05 does
  **not** (2010 τ∞ −3.04445 → −3.04). The completeness critic recalls MacKinnon (1991) Table 1, N = 2, constant, as
  β∞ = −3.9001 / −3.3377 / −3.0462, which round to all three statarb values. At G0 the lead checks these against the
  paper. If confirmed, the clarification cites MacKinnon (1991) for all three values. B2 then corrects the
  `hedge_ratios.py` source comments at lines 67 and 106 ("MacKinnon (2010)" → "(1991)"; comment and docstring text
  only, granted to B2 in §13.1), and the CHANGELOG notes it. Otherwise the clarification states the 10% mismatch
  alone. The `note` string value and `_EG_CRIT` are not changed (EC7).

**Register counts (formula, not literals).** With n_add = the "Additional errors" total and n_all = the numbered-entry
count found at G0: GV "Additional errors" +8, RV +5, MS +1, DO +1; total n_add + 15; the sentence "Counts include …
numbered entries" names "Phase 6 additions (GV-23 to GV-30, RV-23 to RV-27, MS-32, DO-28)" with n_all + 15.
IMPLEMENTATION_PLAN line 5 and §1.4 follow.

### 0.5 Common conventions for Phase 6 code
- **Units.**
  - Prices, strikes, spots: currency. Rates, yields, BS vols, MFIV: decimal annualized on ACT/365F calendar years.
  - Returns: decimal log returns. GARCH / EWMA / RFSV / RV variances: decimal² **per session** (unannualized); total
    variance over (t, t+H]: decimal², summed. Annualized displays name A. Parkinson variance: decimal² per session.
  - GARCH parameters in natural decimal units (ω decimal² per session; α, γ, β dimensionless; μ decimal per session;
    ν degrees of freedom). Log-likelihoods on decimal returns (`ll_pct = ll_dec − n·ln 100` only in `[stats]` tests).
  - Regression outputs carry the units of y and X (stated by the caller via `names`; default "units of y per unit of
    x_j"). Test statistics are dimensionless.
  - RFSV: H dimensionless, ν per session^H on the log σ scale (field `nu_scale` ∈ {"log_sigma", "log_rv"}), α per session,
    lags in sessions.
  - Surfaces: raw Greeks per `dlab.core.result.GREEK_UNITS` × signed units n·M; display per `greeks.units.display_units`.
  - Shadow β: absolute vol (decimal) per unit simple return (−0.8 = +0.8 vol point per −1% move).
- **Display scaling only through `dlab.greeks.units`.** No `/365`, `/252`, `*0.01`, `*100` or NUMBER tokens 365 / 252 in
  `dlab/econometrics`, `dlab/distributions`, `dlab/volforecast` (except the constants in `volforecast/base.py`),
  `dlab/roughvol`, `dlab/greeks/surfaces.py`, `dlab/greeks/shadow.py` (tokenize scans, §1.3). One calendar day is
  `1.0 / dlab.core.daycount.DAYS_PER_YEAR`; A comes from `dlab.core.daycount.SESSIONS_PER_YEAR`. Lag rules may write
  `n / 100.0` (the 100 is not a unit; the scan bans only `*100`).
- **Measure labels** (`dlab.core.result.validate_measure`; single-or-mixed rule):

  | quantity | label |
  |---|---|
  | `StatTestResult` (ADF, KPSS, LB, ARCH-LM, EG, Wald) | the input series label (`ReturnSeries` / `PriceSeries.log_returns()` / `RVSeries`), default `"P"` for raw arrays (`measure=` keyword); a `"traded"` series (prices as levels) gives `"P"` (EC8) |
  | `OLSResult`, `RollingOLS`, `LongRunCov`, `EWMACov`, `PSDRepair`, `SpecSearchResult` | `measure=` keyword, default `"P"` (inherited from a series input; `"traded"` → `"P"`) |
  | `FitResult`, `FilterResult` | `"P"` (fits refuse non-P inputs, VF14) |
  | `SimulatedGarch` | `"P"` only in P6 (`measure=` accepts `"P"` alone; a Q label needs a risk-neutral mean / Duan-type change of measure, deferred §14) |
  | `ForecastResult` | `"P-forecast:<model_id>"` (GARCH family, `ewma`, `rfsv`, `ar5`, `ar10`, `har`, `har-corsi`, `constant`, provider ids) |
  | `EvaluationResult`, `RollingForecasts` (mixed) | forecast fields → ("P-forecast:<id>",) per model; targets / proxy → the input series label (`"P"` for every series P6 accepts; inherited, not hard-coded); losses, MZ, DM → ("P-forecast:<id>", series label) |
  | `MZResult`, `DMResult` (mixed) | every value field → ("P-forecast:<id>", "P") (both models' labels for DM) |
  | `forecast_value` | `"P-forecast:<model_id>"`, model_id `black_scholes:forecast_bridge` (exposure refuses it by design) |
  | `VRPResult` (mixed) | mfiv, mfiv_total → the MFIV implied-variance label (`"Q-model-free"` or `"Q-model:bs_flat_edge"`); forecast_total, forecast_annualized → ("P-forecast:<id>",); vrp, vrp_total, vrp_vol_points → (MFIV label, "P-forecast:<id>"); bs_atm_iv2 → ("traded",); ex-post fields → ("P",) / (MFIV label, "P") |
  | laws (`Normal`, …) | none (specifications): units only |
  | `law_price` | `"Q-model:law:<name>"`, model_id `law:<name>` |
  | `LawSmile` | the price label `"Q-model:law:<name>"` (an IV inherits the label of the price it inverts) |
  | `LawComparison` (mixed) | per law `("Q-model:law:<name>",)`; BS rows `("Q",)`; D2 / D3 differences (law label, "Q") |
  | `FGNPaths`, `RFSVPaths`, `DailyProxy`, `ScalingFit`, `VTScan`, `ACFBands`, `CovStructure`, `PreparedRV`, `ARFit`, `HARFit`, `YuleWalker` | `"P"` (simulations take `measure=`, default `"P"`) |
  | `KernelWeights`, `TableC1` | none (closed-form specifications): units only |
  | `KernelPrediction` | `"P-forecast:rfsv"` |
  | `BacktestTable` (mixed) | per row `("P-forecast:<model>", "P")` |
  | `GreekSurface` | the pricer label(s): `measure` if one, else `measures` |
  | `ShadowGreeks` (mixed) | delta, gamma, vega, vanna, volga → (pricer label,); beta → ("P",); delta_shadow, gamma_shadow → (pricer label, "P") |
  | `SpotVolBeta` | `"P"` (provenance in `provenance`) |
  | `QuoteLadder` (mixed) | strikes, calls (nodes) → ("traded",); interpolated values (`call` / `put`) → ("Q-model-free",) |
  | `LadderPricer`, its `pricer_spec()` and every seam output | `"Q-model:quote_ladder_sticky_strike"` at every state (QL5); `diagnostics["quote_state"]` |
  | `VRPRows` (mixed) | as `VRPResult`, per column |

  P and Q fields are never summed except VRP (VF13) and the shadow Greeks (GS6), both carrying mixed tuples.
- **Dataclasses.** `@dataclass(frozen=True, kw_only=True)`; `eq=False` on every result type (every class in the label
  table above, including `StatTestResult`) and on every type with an ndarray field. Value / specification types without
  ndarray fields keep the default `eq=True` and are exempt from the `eq=False` check: `GarchSpec`, `Normal`, `Laplace`,
  `StudentT`, `TruncatedStudentT`, `PoissonNormalMixture`, `Cauchy`, `ConstantVarianceProvider`. Mapping fields are
  read-only `MappingProxyType` copies (nested too); array fields read-only copies; result scalars Python floats.
- **Validation.** Invalid input raises ValueError naming the argument; unreachable numerics give NaN plus a reason code
  in `diagnostics` (or raise inside solvers); sweeps (term structures, grids, backtests) record per-point failures as
  NaN plus a status. Typed errors subclass ValueError: `InadmissibleLawError` (distributions), `LadderArbitrageError`
  (structures, via `StructureError`).
- **R1 scope** (kernels that follow R1): law `pdf` / `logpdf` / `cdf` / `sf` / `ppf` / `mgf` / `log_mgf`;
  `std_normal_logpdf`, `std_t_logpdf`; `law_price` (all inputs broadcast); `qlike`, `mse`, `parkinson_variance`;
  `news_impact`; `ewma_weights`; `mackinnon_pvalue`; `fbm_cov`, `fgn_autocov`, `fou_autocov`, `fou_variance`, `m2_model`,
  `c_H`, `f_theta`, `m_delta`, `fracdiff_weights`; `option_surface` cells are arrays by construction; `shadow_greeks`
  (broadcast over the Greek arrays and β).
- **Docstrings.** Purpose, equations (paper / spec equation numbers), units, a `Sources:` line (spec §, catalog card,
  ERRATA ids incl. §0.4), limitations, and a tag:

  | tag | components |
  |---|---|
  | [R-exact] | MacKinnon p / critical values (tables), KPSS table, std-t loglik (M9), Laplace closed form, Normal ≡ BS, mixture ≡ Merton, E11 kernel, E12 `"paper"` correction, c(H), K_q, fGn autocovariance (E15), E10 spectral form, f(θ), Table C.1, GARCH / GJR closed-form forecasts, NIC |
  | [R-approx] | RFSV synthetic replications of Figs 2.x–4.x (shape), synthetic horse race |
  | [M] | OLS / HAC / cluster, long-run kernel, ADF / EG / KPSS / LB / ARCH-LM, ACF / YW, covariance and PSD repair, QMLE and SEs, recursions, evaluator, losses, MZ, DM, bridge, providers, VRP, laws, law pricer, smiles, fbm simulators, scaling fit, rfsv simulator, AR / HAR, P ratio, longmemory, adapters, surfaces, QuoteLadder / LadderPricer |
  | [X] | `prefit_ladder`, `spec_search` `bic_pct`, Parkinson proxy, simulation forecast, `vrp_constant_maturity`, `vrp_rows`, RV-noise bias, E12 `"discrete"`, scaling simulation SE, `split_sample_H`, rolling-H, shadow Greeks, trailing β, ladder interpolant check, `deep_put_bounds`, `law_pricer_spec`, `price_european`, `QuoteLadder.from_snapshot` |
  | [H] | ladder sticky-strike Greeks and off-state pricing, law pricer shape-fixed θ/ρ/ε, τ_min clamp (1 minute), truncation c = 10 |

  Replication tests are marked `replication` (exact or approximate in the docstring); tests over 5 s are `slow`;
  `[stats]` oracle tests are marked `stats_oracle` (registered at G0).
- **Point-in-time rules (PIT, every forecaster, provider and evaluator).** (1) Inputs are sliced to data ≤ origin by
  construction; (2) rolling or expanding windows, trailing estimates (β, H, ν, GARCH parameters, backcast), parameters
  stale between refits, refit schedule anchored to the first origin (absolute anchors for providers and RFSV H);
  (3) EOD close-to-close alignment: session dates by the single VF12 rule (UTC date of each stamp, unique), selection
  `session ≤ asof`, origin = last data session used, stale origins handled by VF12; (4) `lookahead ∈ {None, "paper",
  "full_sample"}`, and outputs carry `point_in_time` and `lookahead`. `point_in_time` is True only if lookahead is None
  **and** every forecast used is point-in-time (VF7). (5) No trading here, so no transaction costs; survivorship is noted
  for any multi-asset use. (6) **Every** point-in-time component has both a **future-perturbation** test (replace data
  after t₀; every output with origin ≤ t₀ unchanged, `assert_close(..., atol=1e-15, rtol=0)`) and an **append** test
  (extend the sample; earlier origins unchanged). This covers the evaluator, `GarchForecaster`, `EWMAForecaster`,
  `ParamForecaster`, `ModelProvider`, `RFSVForecaster` / `RFSVProvider` (trailing H), AR / HAR forecasters, VRP,
  `trailing_spot_vol_beta` and `rolling_ols`. Every acceptance row below that says "future-perturbation" means both
  tests.

### 0.6 Upstream public APIs Phase 6 relies on (stable; verified read-only on the Phase 5 working tree, 2026-11-24)
**G0 re-verification (2026-11-24, commit 2cc035c, numpy 2.5.5 / scipy 1.18.1; probes `<scratch>/p6_w0/w0_api_probe.py`,
`w0_mfiv_probe.py`, `w0_statarb_pin.py`, re-run of `p6_design/greeks_ladder/dlab_checkchain.py`).** Every signature,
field list and constant below was re-read on the committed Phase 5 code. Nothing Phase 6 relies on moved; the
precisions found at G0 are folded into the bullets and marked "(G0)". The Phase 5 fix-round changes that touch
nothing in this list (the `varswaps.realized_variance` label rule "traded" / "P" → "P", "P-forecast:<m>" passed
through; the `attribution.variance` ledger dividend credit) are not relied on by Phase 6.
- **`dlab.core`.** `result` (`GreekVector(delta, gamma, vega, theta, rho, extras, *, epsilon, vanna, volga, charm, veta,
  speed, zomma, color, ultima, vega_kind="sigma")`, `PricingResult(price, greeks=None, stderr=None, diagnostics={},
  measure="Q", model_id=None)` — the label is validated only at construction, so build a **new** PricingResult to
  relabel; `GREEK_FIELDS`, `GREEK_UNITS`, `VEGA_KINDS = ("sigma", "sqrt_v0", "normal_sigma")`, `MEASURE_LABELS`,
  `MEASURE_PREFIXES`, `validate_measure`); `daycount` (`DAYS_PER_YEAR = 365.0`, `SESSIONS_PER_YEAR = 252`,
  `year_fraction(start, end, *, basis="ACT/365F", ...)`, `busdays_between(start, end, holidays=(), *, weekmask="1111100",
  inclusive="end", allow_negative=False)`, `session_year_fraction(start, end, holidays=(), *, sessions_per_year=252,
  weekmask="1111100", inclusive="end", allow_negative=False)` (G0), `total_variance_match(total_variance=None, *, tau,
  sigma_annualized=None, sessions=None, sessions_per_year=SESSIONS_PER_YEAR)` (σ²τ == V exactly), `to_utc_instant`,
  `to_datetime64`); `snapshot` (`MarketSnapshot(as_of, spot, rate, *, div_yield, implied_vol, option_mark, borrow,
  source)`, `EMPTY`).
- **`dlab.data`.** `ReturnSeries(dates, values, name=None, measure="P", kind="log", allow_large=False)` (|r| > 1 raises
  unless allow_large; `.squared() -> RVSeries` estimator `"squared_log_return"`), `PriceSeries(dates, values,
  name=None, measure="traded")` (`.log_returns()` → P label), `RVSeries(dates, values, estimator, name=None,
  measure="P", allow_large=False)` (daily unannualized, ≥ 0, finite, median > 0.01 raises unless allow_large; NaN
  refused — callers drop missing days, so consumers detect date gaps with `busdays_between` and flag them); all frozen,
  slots, read-only arrays, strictly increasing UTC dates. `OptionChainSnapshot` (Phase 5 contract §0.6; G0: the
  as-of attribute is `.asof`, `OptionChainSnapshot(asof, underlying, S, tau, K, right, bid, ask, *, r, q, mid=None,
  F=None, multiplier=100.0, style="european", diagnostics=...)`). `synthetic.bs_chain(S, r, q, sigma, taus, strikes, *,
  rel_spread=0.02, min_spread=0.0, noise=0.0, seed=0, asof=np.datetime64("2026-01-02T21:00"), underlying="SYN",
  multiplier=100.0)` (G0: the default asof is a 21:00Z instant, so VF12's `session_date` applies),
  `synthetic.gbm_paths(S0, mu, sigma, n_steps, dt, n_paths, *, seed=0, antithetic=False, measure="P")`.
  `data.io.rv_series_from_pandas(series, *, estimator, name=None, measure="P", allow_large=False)`,
  `return_series_from_pandas(series, *, name=None, measure="P", allow_large=False)` (pandas; tests in the `[data]` venv;
  live in `.venv` from G0, where `[stats]` brings pandas 2.3.3).
- **`dlab.measures`** (Phase 5; the VRP implied leg). `mfiv_from_prices(K, call_prices, put_prices=None, *, T, F, DF,
  wing_extrapolation="none") -> MFIVResult` (`implied_variance` decimal per year of T; `measures["implied_variance"]` is
  ("Q-model-free",) or ("Q-model:bs_flat_edge",); `diagnostics["status"]`); `mfiv_term_structure(snapshot, *, taus=None,
  forward="snapshot", filters=None, zero_bid_stop=2, wing_extrapolation="none", allow_american=False,
  parity_gate="flag", parity_k=1.0, max_rel_spread=None) -> MFIVTermStructure(tau, implied_variance, total_variance,
  status, results, measures, units, diagnostics)`; `interpolate_total_variance(term, tau_target) -> float` (raises
  outside [τ_min, τ_max]); `MODEL_FREE`, `FLAT_EDGE`; `q_density_from_calls(K, call_prices, T, r, S=nan, q=0.0)`.
  Legacy `variance_risk_premium` is pinned (`tests/test_measures.py`) — do not call it from new code. `measures` must
  never import `volforecast`. **(G0)** `wing_extrapolation ∈ {"none", "flat_edge_vol"}` (`"flat_edge_vol"` makes
  `measures["implied_variance"]` and `["implied_vol"]` `("Q-model:bs_flat_edge",)`; `truncation_estimate` is always
  `("Q-model:bs_flat_edge",)`). `MFIVResult.diagnostics["status"]` is `"ok"` or a failure code; the fix round added the
  non-ok codes `"truncation_unavailable"` (a NaN extrapolated total is never `"ok"`) and `"forward_unavailable"`.
  `MFIVTermStructure.status` is a per-expiry array, `.measures` has the keys `implied_variance` and `total_variance`,
  and `.diagnostics["status_counts"]` counts the codes. Neither `MFIVResult` nor `MFIVTermStructure` carries an as-of
  instant (hence VRP's required `mfiv_asof`, §6.2). `interpolate_total_variance` raises ValueError naming `tau_target`
  outside the expiries.
- **Pricers and Greeks.** `dlab.greeks.bsm.price(S, K, T, r, sigma, q=0.0, right="call", greeks=False, *, order=1)`
  (order 2: vanna, volga; order 3: speed, zomma, color, ultima; R2 NaN + warnings; `extras["rho_b"]`),
  `bsm.greeks(...)`; `dlab.greeks.numerical.numerical_greeks(model, S, K, T, r, sigma, q=0.0, right="call", *,
  style=None, names=..., bumps=None, seed=..., model_kwargs=None, vega_kind=None)` (callable models receive equal-length
  1-D arrays; the measure is taken from a returned PricingResult); `dlab.greeks.units.ConventionSet(time_basis,
  vol_point, rate_unit, gamma, futures_multiplier)`, `to_display(greeks, *, spot, quantity=1.0, multiplier=1.0,
  conventions=ConventionSet()) -> DisplayGreeks`, `display_units(conventions, vega_kind)`;
  `dlab.models.merton.price(S, K, T, r, sigma, q=0.0, right="call", lam, mu_j, delta, greeks=False)` (always pass lam,
  mu_j, delta; G0: they are positional-or-keyword with defaults 0.5 / −0.05 / 0.15, so an omitted one silently takes
  the default); `dlab.vol.implied.implied_vol(price, S, K, T, r, q=0.0, right="call", *, return_info=False, tol=1e-12,
  max_iter=100)` — **not R1** (a shape-(1,) input returns a float): unpack and reshape.
- **`dlab.exposure`.** `pricing.PricerSpec(model="black_scholes" (G0: has a default), params=EMPTY, greeks="auto", bumps=None, model_id=None, measure=None,
  vega_kind=None, vol_basis=None, stochastic=None)` (callables need `model_id` and a Q label `"Q"`, `"Q-model:<id>"` or
  `"Q-model-free"`; P / P-forecast / traded refused; callable default `vol_basis="bs_iv"`; any other basis requires
  `params["sigma"]`); `PricingPolicy`; `price_positions(book, *, S, tau, r, sigma, q, policy, greeks=False, order=1,
  seed=DEFAULT_SEED) -> BookPrices(value, greeks, greeks_missing, stderr, measure, model_id, vega_kind, vol_basis, flags,
  diagnostics, units)` (states broadcast to (..., n)); `snapshot_states(book, snapshot, *, policy, tau_source="auto",
  missing="raise", allow_stale_tau=False) -> dict` (S, tau, r, sigma, q per row; vol_basis); `aggregation.aggregate(book,
  greeks, *, spot, measure, vega_kind=None, vol_basis="bs_iv", levels=..., conventions=..., on_mixed_vol="raise")`.
- **`dlab.structures`** (Phase 4). `marks.VolMarks`, `PerLegMarks`; `pricing.PackagePricer` protocol (name, kind,
  spot, r, q, T, measure, model_id, vega_kind, vol_basis, has_marks, deep_leg_tol; `price(K, right, *, role=None)`,
  `leg_sigma(K, *, role=None)`, `pricer_spec()`, `with_market(*, spot=None, r=None, q=None, T=None)`),
  `deep_leg_check(pricer, strike, *, role="deep") -> DeepLegCheck` (G0: `role: str | None = "deep"`),
  `implied_smile(pricer, strikes) -> SmileResult`; `_schema.PRICER_KINDS = ("model",
  "method-check", "quotes")`, `DEEP_LEG_ATOL = 1e-6`, `DEFAULT_BRACKET = (1.01, 3.0)`, `BRACKET_EXPANSION_CAP = 10.0`,
  `DEFAULT_XTOL = 1e-6`, `BUDGET_RTOL = 1e-8`, `MONOTONICITY_POINTS = 400`, `StructureError(ValueError)`,
  `PlugExistenceError`; `roll.solve_plug(terms, pricer, *, bracket=DEFAULT_BRACKET, xtol=DEFAULT_XTOL, greeks=False,
  order=1, conventions=ConventionSet(), on_deep_leg="raise") -> RollResult`; `bridge.structure_book(structure, *, as_of,
  T)`, `structure_policy(pricer)`, `structure_snapshot(structure, pricer, *, as_of, source=...)`;
  `fixtures.TICKET_A`, `MOCK_MARKET`, `mock_skew`, `ticket_a_terms`.
- **`dlab.diagnostics`** (Phase 5). `check_chain(S, strikes, taus, calls=None, puts=None, *, discount=None, r=None,
  carry=None, q=None, dividends=None, style="european", model_family="lognormal", call_bid=None, call_ask=None, put_bid=None,
  put_ask=None, ..., policy=TolerancePolicy(), measure="traded") -> BoundsReport`; `Finding(check_id, reference,
  expiry_index, strike_indices, magnitude, unit, tol_used, severity, style, detail)`; `TolerancePolicy(mode=...)`;
  `CHECK_IDS`. Phase 5 may still adjust it: B9 reads only `check_id`, `severity`, `magnitude`, `tol_used` and
  `strike_indices`, and the lead re-verifies the API at G0.
  **(G0, verified on 2cc035c.)** The "..." keywords are `call_stderr=None, put_stderr=None, european_calls=None,
  european_puts=None` (all keyword-only, after `put_ask`). `TolerancePolicy` is keyword-only:
  `TolerancePolicy(*, mode="model", model_rel_floor=1e-10, market_rel_floor=1e-06, spread_k=1.0,
  engine_rel_error=0.0, mc_alpha=0.01, warn_factor=10.0)`, so QL2 passes `mode="market"` explicitly. The `Finding`
  fields are exactly the ten above. `BoundsReport(findings, checks_run, checks_skipped, n_warnings, n_errors, passed,
  policy, model_family, style, measure, z_used, units, diagnostics)` (`diagnostics["router"]` added in the fix round).
  The B10 and B11 ids are `"B10.call_convex"` and `"B11.call_slope"` (also `"B10.put_convex"` and
  `"B11.put_slope"`). **G15 measured magnitudes, re-run on the committed code** (5% ladder 0.70–1.50 L, mock skew,
  `mode="market"`, `measure="traded"`; Measured, never golden):
  - Clean 5% and 10% ladders pass.
  - Butterfly +3.0 at 1.10 L (819.918): one ERROR, `B10.call_convex`, magnitude 0.054654429586332764.
  - Call spread C(1.20 L) = C(1.15 L) + 0.5: two ERRORs. The first in `check_chain` order is `B6.call_monotone`
    (magnitude 0.013415975743915813); then `B10.call_convex` (0.32594366874731356).

  Magnitudes are reported as positive violation sizes, so a "magnitude of the violating sign" in §10.4 G15 means a
  positive value. The reader's values reproduce to the printed digits.
- **`dlab.statarb.hedge_ratios`** (B2 edits only `_engle_granger`). `_EG_CRIT = {"1%": -3.90, "5%": -3.34, "10%":
  -3.05}`; `ols_hedge_ratio(y, x, cointegration_test=True, adf_lags=1) -> OLSResult`; `_engle_granger(resid, lags=1) ->
  dict`; `rolling_ols(y, x, window=60) -> {"alpha", "beta", "window"}` (Python loop; β[t] over [t − w + 1, t]; the
  cross-check oracle for `econometrics.regression.rolling_ols`).
  **(G0)** The dict keys are `adf_stat`, `critical_values`, `cointegrated_5pct`, `lags`, `note` (note string
  "MacKinnon asymptotic approximations, N=2, constant in stage-1"). The §3.2 pin values reproduce on the committed code
  (`w0_statarb_pin.py`). AR(1) φ .9, seed 7, n 300 gives lags 1 −3.028303823805545 and lags 3 −2.9222227328410195.
  The two 1500-step walks give 0.37052728581604655 on numpy 2.5.5 and 0.3705272858160451 on 1.26.4 (4e-15 relative,
  inside rtol 1e-14). **MacKinnon (1991) check: confirmed.** MacKinnon (1991) Table 1, N = 2, constant, gives
  β∞ = −3.9001 / −3.3377 / −3.0462. These were checked against an independent transcription, Estima's RATS
  `MacKinnonCV` procedure, which cites MacKinnon (1991); the paper itself could not be fetched at G0. They round to all
  three `_EG_CRIT` values. B2 therefore applies the comment / docstring fix at `hedge_ratios.py` lines 67 and 106
  ("MacKinnon (2010)" → "MacKinnon (1991)"), and the ERRATA MS clarification cites MacKinnon (1991).
- **`dlab._util`.** `arrays.all_scalar`, `as_float_array`, `to_output`, `finalize`; `validate.check_right`,
  `check_finite_or_nan`, `central_bump`; `rng.DEFAULT_SEED`, `make_rng(seed) -> (Generator, info)`;
  `compat.trapezoid`, `require_extra`. There is **no** `_util/optim.py` (VF16).
- **Tests.** `tests._helpers` (`assert_close(actual, expected, *, atol, rtol, label)`, `bonferroni_z(n_tests, alpha)`,
  `assert_mc_within(estimate, stderr, truth, *, n_tests, alpha, abs_floor, label)`, `loglog_slope(h, err)`,
  `independent_seeds(n, base=BASE_SEED)`; G0: `BASE_SEED = 20261122`); oracles `_p3_oracle`, `_p4_oracle`,
  `_p5_oracle` (`bs`, `strip(K, C, P, F, T, r=None, *, DF=None)`, `strip_parts`, `bs_strip`, …), `oracles/heston_lewis`.
- **Environment (G0).** `.venv` has numpy 2.5.5, scipy 1.18.1, matplotlib 3.11.2 (`[plot]` verified), pytest 9.2.0 and
  hypothesis. From G0 it also has `[stats]`: statsmodels **0.15.0** (not the 0.14.2 the Revision 2 critic confirmed),
  arch 9.0.0, pandas 2.3.3 (`<3` pin), patsy 1.0.3 and formulaic 1.2.2. The statsmodels conventions listed in §1.1 were
  re-checked on 0.15.0 at G0 (`<scratch>/p6_w0/w0_sm_conventions.py`; results in the runbook §4). The numpy-1.26
  venv is unchanged (numpy 1.26.4, scipy 1.11.4, `[test]` without hypothesis).
- **Pinned — do not break:** `infra/test_repo_hygiene.py` (the optional-import regex flags indented imports too; facade
  list — lead edits); `infra/test_p3_imports.py`, `test_p4_imports.py` (structures `INIT_ORDER` + on-disk check,
  `EXPORTS` — lead edits at G9), `test_p5_imports.py` (dlab `__all__` keeps `structures`, `varswaps`, `structural`
  adjacent: new packages are appended after `structural`; `dlab.models.__all__` is exact — P6 adds nothing to
  `dlab.models`; `measures` lazy-import rule); `structures/test_marks.py::test_module_exports`,
  `structures/test_pricing.py::test_module_exports` (exact `__all__`; untouched because the ladder lives in
  `ladder.py`); `structures/test_invariant_battery.py` (lead edits at G9); `tests/test_measures.py`;
  `statarb/test_kalman_point_in_time.py` docstring pins; `tests/test_models_and_statarb.py` EG tests.

---

## 1. Lead wave 0 (gate G0)

### 1.1 Branch, environment, CI
- Branch `spec-integration/phase-6` from the Phase 5 close-out commit. Re-verify §0.6 read-only on that commit (Phase 5
  APIs may have moved during its review); any difference is patched into this file before builders start.
- **`[stats]` oracles in `.venv`** (task brief; owner OK for the lead to install): `.venv\Scripts\python -m pip install
  "statsmodels>=0.14" "arch>=6.2" "pandas<3" "numpy==<installed>" "scipy==<installed>"`. numpy 2.5.5 and scipy 1.18.1
  are pinned so the resolver cannot move them. pandas is pinned below 3: an unpinned resolve could bring pandas 3,
  whose default string dtype and copy-on-write semantics the CI extras legs have not covered, and pin the version to the
  CI extras-latest leg when that is < 3. statsmodels and `arch` pull in **pandas** (and patsy), so the `data/io` tests
  become live in `.venv` and `data/test_io*::...without_pandas` starts skipping there. The lead records the new `.venv`
  baseline (passed / skipped) at G0 before builders start. The numpy-1.26 venv stays `[test]` only, so the
  pandas-absent tests and every `stats_oracle` skip are still exercised there.
  **Fallbacks** (owner question §15 #16):
  - A statsmodels-only oracle run is available **now, without changing `.venv`**, through the existing Anaconda
    interpreter `C:\ProgramData\anaconda3\python.exe` (Python 3.12.7, statsmodels 0.14.2; `PYTHONPATH=src`). The lead
    records its numpy / scipy versions at G0 and uses it only for `tests/stats_oracles/test_sm_*.py`.
  - `arch` is installed nowhere locally. It needs the pinned install or a separate scratch venv
    `<scratch>\venvstats` (`[test,stats]`, used only for `tests/stats_oracles/`).

  The choice is recorded in the runbook and the CHANGELOG. **Confirmed statsmodels 0.14.2 conventions** (completeness
  critic, `c1_econ_sm.py`, every G-OLS / ADF / KPSS / LB / ARCH-LM / MZ golden reproduced):
  - HAC `use_correction=False` and cluster `use_correction=True` (CR1).
  - `adfuller` maxlag ⌈12(n/100)^{1/4}⌉ capped at n//2 − ntrend − 1; an explicit maxlag above the cap raises.
  - autolag on the common sample, then a refit.
  - `kpss` default `"auto"` (HFO); `"legacy"` = ceil (10 at n = 40).
  - `acorr_ljungbox` / `het_arch` default lags min(n//5, 10); `het_arch` LM = (nobs − ddof)·R².
  - `coint` critical values at **len(y) − 1**.

  Oracle tests still pass every keyword explicitly and cite this list in their docstrings.
- **pyproject:** register marker `"stats_oracle: compares with statsmodels / arch ([stats] extra; test oracles only)"`
  (the marker-registration hygiene test fails otherwise).
- **CI** (`.github/workflows/tests.yml`): append a matrix include `{name: stats-oracles, python: "3.12", extras:
  "test,stats", pins: ""}` (latest numpy only; this leg is also a pandas leg). The existing steps run the full suite and
  `tools/trace_check.py`.

### 1.2 New packages and test packages (lead)
- `src/dlab/{econometrics,distributions,volforecast,roughvol}/__init__.py`: docstring and `__all__ = []` only (imports
  at G10).
- Test packages, each with an `__init__.py` **before any builder writes a test**: `tests/econometrics/`,
  `tests/distributions/`, `tests/volforecast/`, `tests/roughvol/`, `tests/stats_oracles/` (`tests/greeks/`,
  `tests/structures/`, `tests/statarb/`, `tests/viz/`, `tests/infra/` exist).
- **`structures/ladder.py` stub (G0; it keeps `tests/infra` green from G0 to G10).**
  `test_p4_imports::test_structures_init_imports_its_submodules_in_contract_order` asserts sorted(INIT_ORDER) equals the
  `structures/*.py` files on disk, and `test_structures_all_is_the_contract_export_table` pins `EXPORTS`. A ladder.py
  that appeared before the G9 edit would turn both red for every builder. At G0 the lead therefore:
  - creates `structures/ladder.py`. Its docstring says "Phase 6 B9 stub". `LadderArbitrageError(StructureError)` is
    real; `QuoteLadder` and `LadderPricer` raise `NotImplementedError("dlab.structures.ladder lands at G9 (Phase 6
    B9)")` in `__init__`; `__all__ = ("QuoteLadder", "LadderPricer", "LadderArbitrageError")`; module-level imports
    are `_schema` only.
  - adds `"ladder"` to `INIT_ORDER` after `"pricing"` and `EXPORTS["ladder"]` in `infra/test_p4_imports.py`.
  - imports `ladder` in `structures/__init__.py` at that position and extends `__all__`.

  B9 then owns `ladder.py` and replaces the stub content (§13.1). No `tests/infra` failure is expected at any point
  between G0 and G10 (§13.3).

### 1.3 Hygiene scans (lead)
One file per package, tokenize-based (reuse `tests/infra/test_repo_hygiene._code_only` to drop comments and strings):
- `tests/econometrics/test_econometrics_hygiene.py`, `tests/distributions/test_distributions_hygiene.py`,
  `tests/volforecast/test_volforecast_hygiene.py`, `tests/roughvol/test_roughvol_hygiene.py`,
  `tests/greeks/test_surfaces_hygiene.py` (scans `greeks/surfaces.py` and `greeks/shadow.py`): no NUMBER token equal to
  365 or 252 (signature defaults included); no `*100`, `* 100`, `*0.01`, `* 0.01`, `/365`, `/252` token sequences
  (`volforecast/base.py` is exempt for its three named constants; `econometrics/garch_spec.py` reaches the ×100 scale only
  through `volforecast.base.PCT_SCALE`; numerical thresholds such as `1e-2` and lag rules `n / 100.0` are not units and
  stay allowed); no identifiers `gamma_usd`, `nansum`, `nanmean`; no module-level `matplotlib` / `pandas`; never
  `statsmodels` / `arch` (covered globally).
- Import-graph rules (code tokens): `econometrics/*` never imports `dlab.volforecast`, `dlab.distributions`,
  `dlab.roughvol` at module level; `distributions/*` imports no `volforecast` / `econometrics` / `roughvol`;
  `greeks/surfaces.py` and `greeks/shadow.py` import `dlab.exposure`, `dlab.structures`, `dlab.econometrics` only inside
  functions and never name `scenario_grid`; `roughvol/forecast.py` refuses H ≥ ½ (a behaviour test, B7).
- **Vacuity at G0.** The scanned modules do not exist until their builders land them. Each hygiene file therefore
  scans whatever exists, and its "files exist and the scan is not vacuous" check (the `structures` hygiene pattern)
  **skips with the reason "G10: <module> not landed yet"** until G10. At G10 the lead deletes the skip. The skip-reason
  rule of §13.4 allows it, because the reason names a gate.

### 1.4 `src/dlab/tests/_p6_oracle/` (lead; a package with one module per domain) and its self-tests
The independent golden source. It never imports `dlab` (except `dlab.tests._p3_oracle`, `_p4_oracle`, `_p5_oracle`,
`dlab.tests.oracles.heston_lewis`). It is a **package** so the port (about 4,400 lines from 59 reader scripts) does not
serialize every builder behind one file. Domain modules and their **sub-gates** (each lands with its own self-test
file and its own AST no-dlab scan):

| module | sub-gate | unblocks | self-test |
|---|---|---|---|
| `_p6_oracle/econ.py` | **G0-econ** | B1, B2 (and B5's HAC / MZ helpers) | `infra/test_p6_oracle_econ.py` |
| `_p6_oracle/garch.py` | **G0-garch** | B4 | `infra/test_p6_oracle_garch.py` |
| `_p6_oracle/evaluation.py` | **G0-eval** | B5 | `infra/test_p6_oracle_eval.py` |
| `_p6_oracle/distributions.py` | **G0-dist** | B3 | `infra/test_p6_oracle_dist.py` |
| `_p6_oracle/roughvol.py` | **G0-rough** | B6, B7 | `infra/test_p6_oracle_rough.py` |
| `_p6_oracle/greeks_ladder.py` | **G0-greeks** | B8, B9 | `infra/test_p6_oracle_greeks.py` |

G0 proper (branch, environment, package files, hygiene, ERRATA, runbook, ladder stub) comes first. The lead then
lands the sub-gates in the order econ → dist → garch → eval → rough → greeks, so the wave-1a API gates (G1a, G2a,
G3a, G4a) are never blocked by the late ports. Before its domain module lands, a builder may write API skeletons,
docstrings and test scaffolds that name the agreed oracle functions, but may not assert goldens. **Additions during
the waves:** a builder that needs an oracle function this list does not name (e.g. B5's `rolling_eval` variants,
B9's plug solve, B6's discrete-scheme fOU variance) writes a proposal in
`<scratch>/p6_oracle_proposals/<builder>_<domain>.py` (numpy/scipy only). The lead reviews it, merges it into the
domain module with a self-test row within the same wave, and records the merge in the runbook. Builders never edit
`_p6_oracle/`. Port from the reader scripts (Appendix B):
- **Econometrics** (`econ_volforecast/g01_ols_hac.py`, `g02_tables.py`, `g02_adf_mackinnon.py`, `g03_kpss_lb_archlm.py`,
  `g08_cov.py`, `g10_adf_det.py`): loop-form OLS with classical / HC0 / HC1 / NW (Bartlett, O(n²) loop) / CR1; VIF,
  condition numbers, partial R²; long-run variance (Bartlett, uniform); NW / SW / Schwert lag rules; ADF regression
  (fixed lag, common-sample autolag + refit); MacKinnon (1994) p and (2010) critical values (its own transcription, kept
  separate from the library's); KPSS with HFO lags and table interpolation; Ljung-Box / Box-Pierce; ARCH-LM (LM and F);
  sample / EWMA covariance and the PSD clip.
- **GARCH** (`vf_oracle.py`, `g04_garch.py`, `g05_recovery.py`, `g09_pq_lfilter.py`): arch-style backcast, **loop**
  recursions for ARCH / GARCH / GJR / EWMA / GARCH(p, o, q), Gaussian and std-t log-likelihoods, closed-form h-step
  forecasts and TV, NIC, half-life, an SLSQP QMLE (for recovery and BIC comparisons), seeded simulation.
- **Evaluation** (`g06_eval.py`, `g06b_mz.py`, `g07_bridge_vrp.py`, `g11_misc.py`): QLIKE (both forms), MSE, DM (uniform /
  Bartlett, HLN), MZ (levels and GLS, HAC Wald), the bridge σ and the VRP arithmetic (MFIV leg from `_p5_oracle.strip`),
  Parkinson MC helper.
- **Distributions** (`distributions/d1_laws.py`, `d2_truncation.py`, `d3_pricing.py`, `d8_otm_oracle.py`, `d11_tt_gl.py`,
  `d12_laplace_compact.py`): law moments (κ⁻ closed forms; the test-only skew-normal(a = −4)); truncation readings A and B
  (ν = 4 closed form); adaptive-quad law pricer in payoff form; composite-GL truncated-t pricer (second independent
  method); compact Laplace OTM forms; accurate deep-OTM BS oracle (log_ndtr · expm1); own Merton series.
- **Roughvol** (`roughvol/rvlib.py`, `g1_closed_forms.py`, `g2_blup_vs_kernel.py`, `g7_correction_se_fixtures.py`): K_q,
  fGn γ(k), own Davies-Harte and Toeplitz-Cholesky (n ≤ 2000), m(q, Δ), betainc and per-bucket quad kernel weights, c(H),
  exact Toeplitz MSE of a weight vector, E10 spectral split quadrature and the corrected closed form (H > ½), f(θ) with
  the small-θ series, Table C.1, RV-noise closed forms, fracdiff weights, Bartlett SE, Yule-Walker / HAR fixtures, the
  discrete-scheme fOU variance.
- **Greeks and ladder** (`greeks_ladder/bsm_oracle.py`, `own_pchip.py`, `ladder_goldens.py`, `ladder_goldens2.py`,
  `ladder_bounds.py`, `ladder_slope.py`, `shadow_goldens.py`, `surface_goldens.py`, `package_goldens.py`): own BSM to third
  order, hand-written Fritsch-Butland PCHIP with exact interval f''/f' extrema, the ladder plug solve (brentq), deep-put
  bounds, shadow Greeks, trailing β on synthetic data, Helvia-grid extremes.
- **Revision 2 additions** (each in its domain module):
  - `econ.kpss_hfo_lags` (the HFO recipe of §3.1) and `econ.node_violation` (the ME-11 λ-form of the B6 / B10
    magnitudes, for G15).
  - `garch.qmle` with the VF4 penalty and errstate rules.
  - `evaluation.horse_race_P`: an independent per-origin AR (YW) / HAR (OLS, literal regressors) / RFSV loop ported
    from `roughvol/g5_horse_race.py`, refitting at every origin.
  - `roughvol.total_variance_bias(H, nu, Delta, correction)`: the exact Gaussian ratio
    Σ_{j≤Δ} exp(2ν²MSE_unit(w_j, j, H)) / Σ_{j≤Δ} exp(v_j/2) for the library's per-j corrections, built like the RV-01
    point ratios.
  - `roughvol.split_sample_H`.
  - `greeks_ladder.interp_report` (every failing interval and check).
- Constants: every golden of Appendix A with its provenance and ERRATA ids, **stored by recomputation**: tests compare
  against values the oracle computes inside the test, never against the printed digits of this contract, which are
  documentation (several are printed to fewer digits than the tolerance, e.g. G09 at 10 dp vs rel 1e-12). Where a
  constant stored from one scipy is compared with a computation on the other venv, the tolerance is at least rel 1e-11:
  `betainc` kernel masses differ by up to 1.75e-12 relative between scipy 1.11.4 and 1.18.1 (`fa6_betainc.py`).

Self-tests (`infra/test_p6_oracle_<domain>.py`, as tabled above; non-slow ≤ 5 s each). The rows below are
distributed to their domain files:

| check | tolerance |
|---|---|
| G-OLS loop vs matrix forms (every cov type); NW(L = 0) = HC0 | rtol 1e-12 (measured 1.4e-14) |
| G-REC GARCH 5-step path and Gaussian loglik 12.773002185258 (architect re-run identical) | rtol 1e-13 |
| loop vs `scipy.signal.lfilter` for (p, q) ∈ {(2,1), (1,2), (3,2), (2,0)} | rtol 1e-13 (measured 8.2e-16) |
| G-UNC σ̄² 5e-5, half-life 34.309618491521, annualized 0.112249721603 | rtol 1e-12 |
| MacKinnon self-consistency p(τ∞(level)) = level for every embedded (regression, N) | atol 2e-4 |
| adaptive-quad law pricer: Normal ≡ BS (S 100, K 110, T .5, r .03, q .01, σ .2: 2.460608286772217) | 1e-12·max(S, K) |
| truncated-t ν 4, c 10: two methods agree (K 80 / 100 / 120: 21.0411982361628 / 5.5373223022457 / 0.9959005246111) | atol 1e-12 |
| betainc bucket masses vs per-bucket quad (H .14, Δ 1/5/20, k ≤ 5) | rtol 1e-12 |
| E10 spectral vs corrected closed form, H .53, α .5, ν .3, Δ 0/1/5/20/100 | atol 1e-9·Var |
| Table C.1 (δ 0, 1/24, 1/3 on Δ 1..100) 0.300000/0.140000, 0.262575/0.161181, 0.229623/0.184228 | atol 1e-6 |
| own PCHIP vs `scipy.interpolate.PchipInterpolator` on the 5% ladder | rtol 1e-12 (measured 8.5e-14) |
| the oracle never imports `dlab` beyond the listed oracles (AST scan) | exact |

### 1.5 ERRATA §0.4 entries and counts; `docs/runbooks/phase6_data_gated.md` [N]
The lead re-runs every §0.4 number with `_p6_oracle` before writing it (the Phase 5 rule). The runbook has sections:
(1) real realized variance (first data request SPY 5-minute RV; Oxford-Man is discontinued; RFSV Ĥ band (0.06, 0.20) on
a designated series, per-q R², Figs 2.x–4.x on data, Tables 5.1 / 5.2 P ratios vs RV-07's approximate targets, Tables
B.1 / B.2); (2) the GARCH BIC heatmap on S&P returns (MASTER §4 item 8; BIC ≈ 10,430 is not reproducible without the
private sample; plausible magnitude 1.98–2.07 per observation on ×100 daily data. The MASTER heatmap uses ×100
**simple** returns, while dlab fits decimal **log** returns, so compare through `bic_pct` and state the return
definition); (3) VRP history on real chains (the nightly batch and SQL persistence are application layer); (4) the
`[stats]` environment (pinned install, the Anaconda statsmodels interpreter, or the scratch venv; §1.1); (5) the
ERRATA id map published at G0; (6) the spec Phase 1 "ingest one RV series" path: `notebooks/rough_volatility.py`
reads an optional `$DLAB_RV_CSV` (date, rv columns) through `dlab.data.io.rv_series_from_pandas` and
`roughvol.prepare_rv`, and skips the real-data panels with the reason "data-gated: DLAB_RV_CSV not set" when it is
absent; (7) the `_p6_oracle` proposal merges (§1.4). Each data section names the skipped test that becomes live when
data arrives.

---

## 2. `dlab.econometrics.regression`, `covariance`, `garch_spec` (B1; gates G1a, G1, G1b)
Sources: SPEC_GREEKS §3.7 (Newey-West, overlap, date clustering), §9.1 identification; SPEC_DERIVATIVES_LAB §3.10,
§6.10; catalog GV.C09 (moved), MK.C02, MK.C03 (substrate), MS.C30 (spec search); plan §1.5, §2.2, §4 Phase 6, §7;
ERRATA GV-10, GV-12, MS-32 (§0.4).

**Gate G1a (first, within hours; consumed by B2, B5, B6, B7, B8):** `ols` (all cov types), `OLSResult`,
`long_run_cov`, `LongRunCov`, `nw_lags`, `rolling_ols`, `backcast_weights` with their tests green on both venvs.
**G1:** the rest of §2.1–§2.2. **G1b (wave 2, after G4):** §2.3.

### 2.1 `regression.py` API
```python
def ols(y, X, *, add_constant=False, cov="classical", lags=None, kernel="bartlett", overlap=None,
        groups=None, small_sample=None, use_t=None, missing="raise", names=None,
        measure="P") -> OLSResult
#   small_sample: None -> True for "cluster" (CR1), False otherwise (EC3); explicit bool overrides; recorded
#   cov ∈ {"classical", "HC0", "HC1", "HAC", "cluster"}; kernel ∈ {"bartlett", "uniform"} (HAC only)
#   lags: HAC lag L (None -> nw_lags(n, "nw1994")); overlap=h -> L = max(L, h - 1)
#   groups: (n,) labels (cluster only; G >= 2); use_t: None -> t(df_resid) for "classical", normal otherwise
#   missing ∈ {"raise", "drop"}; names: k column names (default "x0".."x{k-1}"; "const" when add_constant)

@dataclass(frozen=True, kw_only=True, eq=False)
class OLSResult:
    params; bse; cov; tvalues; pvalues            # (k,), (k,), (k, k), (k,), (k,)
    pvalue_dist: str                               # "t" | "normal"
    resid; fitted                                  # (n,)
    r2: float; r2_adj: float; ssr: float
    nobs: int; k: int; df_resid: int
    cov_type: str; lags: int | None; kernel: str | None; small_sample: bool; n_groups: int | None
    names: tuple[str, ...]; measure: str; units: Mapping[str, str]; diagnostics: Mapping[str, Any]
        # diagnostics: rank, condition (raw), n_dropped, dropped_rows, overlap, lag_rule

def vif(X, *, names=None) -> np.ndarray            # (k,) for the non-constant columns; aux regressions add a constant
def condition_number(X) -> Mapping[str, float]     # {"belsley": unit-norm column-scaled s_max/s_min, "raw": sqrt(lmax/lmin(X'X))}
def partial_r2(result: OLSResult) -> np.ndarray     # (k,) via restricted SSR: (SSR_r - SSR_f)/SSR_r
def wald_test(result: OLSResult, R, r=None) -> StatTestResult   # chi2_rank(R) with result.cov; name "wald"

def rolling_ols(y, x, *, window, min_obs=None, fit_intercept=True, measure="P") -> RollingOLS

@dataclass(frozen=True, kw_only=True, eq=False)
class RollingOLS:
    alpha; beta; se_beta; n_obs                    # (n,) each; NaN before the first full window
    window: int; min_obs: int; fit_intercept: bool
    point_in_time: bool                            # True: beta[t] uses pairs (t - window, t]
    measure: str; units: Mapping[str, str]; diagnostics: Mapping[str, Any]   # n_nan_pairs, var_x_zero
```
Equations: β = argmin ‖y − Xβ‖; e = y − Xβ; s² = e'e/(n − k); V_cl = s²(X'X)⁻¹; V_HC0 = (X'X)⁻¹[Σ x_t x_t' e_t²](X'X)⁻¹;
V_HC1 = n/(n − k)·V_HC0; V_HAC = (X'X)⁻¹·n·Ω̂(x_t e_t)·(X'X)⁻¹ with Ω̂ from `long_run_cov(scores, L, demean=False)`
(i.e. S = G₀ + Σ_{l=1}^{L} w_l (G_l + G_l'), G_l = Σ_{t>l} (x_t e_t)(x_{t−l} e_{t−l})', w_l = 1 − l/(L + 1); not divided by n),
times n/(n − k) iff `small_sample`; V_CR1 = G/(G − 1)·(n − 1)/(n − k)·(X'X)⁻¹[Σ_g X_g'e_g e_g'X_g](X'X)⁻¹ (the factor
dropped, CR0, when `small_sample=False` is explicit). `rolling_ols`
uses centred per-window moments over `numpy.lib.stride_tricks.sliding_window_view` (no raw cumulative sums: they cancel);
NaN pairs are dropped per window and counted; fewer than `min_obs` (default `window`) valid pairs or var(x) = 0 → NaN.

### 2.2 `covariance.py` API
```python
def long_run_cov(Z, lags, *, kernel="bartlett", demean=True) -> LongRunCov
#   Omega = Gamma_0 + sum_{l=1}^{L} w_l (Gamma_l + Gamma_l'),  Gamma_l = (1/n) sum_{t=l+1}^{n} z_t z_{t-l}'
#   bartlett w_l = 1 - l/(L+1); uniform w_l = 1.  1-D Z -> value is a Python float.

@dataclass(frozen=True, kw_only=True, eq=False)
class LongRunCov:
    value; psd: bool; min_eig: float; lags: int; kernel: str; n: int; demeaned: bool
    measure: str; units: Mapping[str, str]; diagnostics: Mapping[str, Any]

def nw_lags(n, rule="nw1994") -> int                # "nw1994" floor(4(n/100)^(2/9)); "sw" floor(0.75 n^(1/3)); "schwert" floor(12(n/100)^(1/4))
def backcast_weights(n, *, tau=75, lam=0.94) -> np.ndarray   # (min(tau, n),) w_i = lam^i / sum_j lam^j (arch rule)
def sample_cov(X, *, ddof=1, missing="raise", return_info=False)   # (N, N); with return_info: (S, info), info =
#   {T, N, t_lt_n (T < N flag), rank, cond, min_eig, constant_columns, duplicate_columns, n_dropped} (catalog MK.C02)
def cov_to_corr(S) -> tuple[np.ndarray, np.ndarray]           # (corr, sd)
def ewma_cov(X, *, lam=0.94, init="backcast") -> EWMACov
#   Sigma_{1|0} = sum_{i<tau} w_i r_i r_i' (backcast_weights); Sigma_{t+1|t} = lam Sigma_{t|t-1} + (1-lam) r_t r_t'
@dataclass(frozen=True, kw_only=True, eq=False)
class EWMACov:
    cov                                             # (T+1, N, N): Sigma_{1|0} .. Sigma_{T+1|T}, read-only
    lam: float; init: str; measure: str; units: Mapping[str, str]; diagnostics: Mapping[str, Any]

def psd_repair(S, *, floor=None, policy="clip_warn", unit_diagonal=False, tol=None) -> PSDRepair
#   S <- (S+S')/2; eigh; lambda <- max(lambda, floor) (floor None -> 0.0); rebuild; optional rescale to unit diagonal
#   policy "raise" raises ValueError when min eigenvalue < floor - tol; "clip_warn" clips and warns in diagnostics only
#   when min eigenvalue < floor - tol (tol None -> 1e-12 * trace(S) / N), so rounding negatives such as -4e-33 after
#   the unit-diagonal rescale neither raise nor warn (they are still clipped and counted)
@dataclass(frozen=True, kw_only=True, eq=False)
class PSDRepair:
    matrix; min_eig: float; sum_clipped: float; max_abs_change: float; rank: int; cond: float
    policy: str; measure: str; units: Mapping[str, str]; diagnostics: Mapping[str, Any]
```

### 2.3 `garch_spec.py` API (wave 2; needs G4)
```python
def spec_search(returns, *, p_grid=(1, 2), q_grid=(0, 1, 2), o_grid=(0,), dists=("normal",),
                means=("zero",)) -> SpecSearchResult
@dataclass(frozen=True, kw_only=True, eq=False)
class SpecSearchResult:
    p; o; q; dist; mean                            # (m,) arrays (str arrays for dist / mean)
    loglik; k; aic; bic; bic_pct                   # (m,) on decimal returns; bic_pct = bic + 2 n ln 100
    converged; boundary                            # (m,) bool
    argmin: Mapping[str, Any]                      # {"p", "o", "q", "dist", "mean", "bic"}
    n: int; convention: str                        # "arch: p = ARCH lags, q = GARCH lags" (MS-32)
    measure: str; units: Mapping[str, str]; diagnostics: Mapping[str, Any]
```
Every cell is fitted with `volforecast.garch.fit` (imported inside the function) on the same n observations;
BIC = −2ℓ + k ln n, AIC = −2ℓ + 2k. p ≥ 1 enforced (ValueError naming `p_grid`).

### 2.4 Acceptance (tests/econometrics/: test_ols.py, test_ols_hac.py, test_ols_cluster.py, test_regression_diagnostics.py, test_rolling_ols.py, test_long_run_cov.py, test_covariance.py, test_psd_repair.py, test_garch_spec.py, test_econometrics_input_policy.py; tests/stats_oracles/test_sm_regression.py)

| test | golden / check | tolerance |
|---|---|---|
| G-OLS (n 20, t = 1..20, x1 = t/10, x2 = cos t, y = 1 + 0.5x1 − 0.3x2 + 0.4 sin(2.3t) + 0.1(−1)^t, X = [1, x1, x2]) | β [0.979746824414, 0.534002410530, −0.300818162052]; R² 0.571132672086, adj 0.520677692331; SE classical [0.149795961660, 0.125874266874, 0.104285436183]; HC0 [0.138065840909, 0.114465402593, 0.099903308651]; HC1 [0.149753430387, 0.124155160944, 0.108360352416]; NW L 1/2/3 [0.082249413983, 0.077477731333, 0.079555909386] / [0.054378590745, 0.053141014250, 0.073623719251] / [0.071462857362, 0.063517897143, 0.042459555367]; L 2 small_sample [0.058981862929, 0.057639522751, 0.079856135618]; cluster (5 groups of 4 consecutive) raw CR0 (`small_sample=False`) [0.065846437808, 0.060764139375, 0.043824482515], CR1 (default) [0.077828674054, 0.071821537429, 0.051799330060] | rtol 1e-12 vs `_p6_oracle` loop |
| NW(L = 0) = HC0; uniform vs Bartlett at L = 0 equal | identity | rtol 1e-14 |
| diagnostics on G-OLS | VIF(x1) = VIF(x2) = 1.033650303832; condition raw 4.050519507616, Belsley 3.975694484592; partial R² x1 0.514251216061 (t 4.242347731508), x2 0.328613025001 (t −2.884565410687); SSR route = t²/(t² + df) | rtol 1e-12 (identity 1e-15) |
| GV-12 rank deficiency | X with an identically zero column (constant-σ BS world's ν·Δσ) raises ValueError naming that column; a duplicated column names one of the pair | raise |
| overlap | `overlap=5`, lags None at n 20 → L = max(2, 4) = 4 recorded | exact |
| G-NWLAGS | NW94 2/4/4/5/6/8/9, SW 2/3/4/5/7/10/12, Schwert 8/12/15/17/21/26/31 at n 20/100/252/500/1000/2500/5000 | exact ints |
| G-COV (`g08_cov.py` 30×3 deterministic panel) | sample cov = oracle loop (and `np.cov`); EWMA cov diagonal = `volforecast.ewma.ewma_variance` (wiring test after G4; measured diff 0.0); lrv(x0 − x1) Bartlett L 3 = 1.24173060928e-4 = Ω00 + Ω11 − 2Ω01 | rtol 1e-12 / 1e-13 |
| PSD repair | A = [[1,.9,−.9],[.9,1,.9],[−.9,.9,1]], eigenvalues (−0.8, 1.9, 1.9): clip max |ΔA| 0.266667, sum clipped 0.8; clipped + unit diagonal = [[1,.5,−.5],[.5,1,.5],[−.5,.5,1]] (eigenvalues 0, 1.5, 1.5); `policy="raise"` raises on A; re-running `psd_repair(policy="raise")` on the repaired matrix (rounding negatives ≈ −4e-33) does **not** raise (default `tol`) | atol 1e-14 |
| `sample_cov(return_info=True)` | T, N, rank, cond, min_eig on the G-COV panel equal the oracle; a constant column and a duplicated column are named; T < N sets `t_lt_n` | exact / rtol 1e-12 |
| `wald_test` | on G-OLS (classical cov): R = [[0,1,0],[0,0,1]], r = [0.5, −0.3] gives W = (Rβ − r)'(R V R')⁻¹(Rβ − r) = the oracle value, p from χ²₂, name `"wald"`, label inherited | rtol 1e-12 |
| `long_run_cov` uniform not PSD | a 2×2 uniform-kernel example with min eigenvalue < 0 reports `psd=False` (no flooring) | flag |
| `rolling_ols` | noiseless recovery (max err ≤ 1e-12); equals `statarb.rolling_ols` (fit_intercept, clean data; wiring) to rtol 1e-12; future-perturbation (change data after t₀ = 500: β[:501] identical, β[501] changes) and append (extend by 100 pairs: β[:n] identical) | atol 1e-15 for invariance |
| G-BIC (wave 2) | non-slow (deterministic): simulated GARCH(1,1) (1e-6, .08, .90), n 5000, seed 0 (`volforecast.garch.simulate`): each cell's BIC equals the oracle BIC at the library's fitted parameters, and k, n are shared by every cell; the seed-0 argmin is **reported** in the test output. `slow`: `independent_seeds(5)`, argmin (1, 1) over p ∈ {1, 2}, q ∈ {0, 1, 2} in ≥ 4 of 5 seeds. A one-parameter-larger cell beats (1, 1) when its LR exceeds ln 5000 ≈ 8.5, about 1% per alternative and seed, so a single fixed seed is not asserted. Never re-seed to pass | BIC rtol 1e-8; majority |
| `bic_pct` | = bic + 2n ln 100 (GV-10) | rtol 1e-14 |
| input policy | NaN in y or X raises (missing="raise"); `missing="drop"` records count and rows; ±inf raises naming the argument; groups with G < 2 raises; bool X refused | raise |
| [stats] oracle (`stats_oracle`, importorskip statsmodels) | `OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": L, "use_correction": False, "kernel": "bartlett"}, use_t=False)` SEs; `cov_type="cluster", cov_kwds={"groups": g, "use_correction": True}` SEs; every keyword passed explicitly; third-party calls inside `warnings.catch_warnings()` so only dlab code faces `-W error` (§13.4); docstring cites the confirmed conventions (§1.1) | rtol 1e-10 |

Runtime: every non-slow test ≤ 5 s; `spec_search` 6 cells at n 5000 ≈ 1 s (fit 0.06–0.19 s each).

---

## 3. `dlab.econometrics.timeseries_tests` and the statarb delegation (B2; gate G2)
Sources: SPEC_DERIVATIVES_LAB §3.10 (ADF and KPSS → ARIMA mean + Ljung-Box → ARCH-LM ladder), §3.11 (residual-based
MacKinnon critical values; hedge-ratio ladder rung 1), §6.10 (tidy results with a conclusion string), §9 (EG size MC);
catalog MS.C29, GV.C22; plan §1.5, §4 Phase 6 ("reusing statarb `_engle_granger`"); ERRATA MS stale-claims rows
(§0.4 clarification); RV-06, RV-20 (ACF / YW consumers).
Needs G1a (KPSS uses `long_run_cov`; EG's levels regression uses `regression.ols`). `regression.wald_test` returns a
`StatTestResult`, so B2 lands **`econometrics/_result.py`** (private module: `StatTestResult` only) **first**, gate
**G2a**, within hours; `regression.py` and `timeseries_tests.py` both import it from there (no regression ↔
timeseries_tests cycle). Deviation from the four-file layout of plan §2.2 (a private helper module; recorded).

### 3.1 API
```python
# econometrics/_result.py (B2, gate G2a); re-exported by econometrics/__init__ at G10
@dataclass(frozen=True, kw_only=True, eq=False)
class StatTestResult:
    name: str                                       # "adf" | "kpss" | "ljung_box" | "box_pierce" | "arch_lm" | "engle_granger" | "wald"
    statistic: float; pvalue: float
    critical_values: Mapping[str, float]            # e.g. {"1%": .., "5%": .., "10%": ..}; EMPTY where none
    lags: int | None; nobs: int; regression: str | None
    null_hypothesis: str; conclusion_5pct: str      # "reject H0 at 5%" | "do not reject H0 at 5%"
    measure: str; units: Mapping[str, str]; diagnostics: Mapping[str, Any]

def adf(x, *, regression="c", lags=None, autolag="AIC", maxlag=None, measure=None) -> StatTestResult
#   regression ∈ {"n", "c", "ct"}; lags given -> fixed (autolag ignored, recorded); autolag ∈ {"AIC", "BIC", "t-stat", None}
#   dx_t = rho x_{t-1} + sum_{i=1}^{p} g_i dx_{t-i} [+ c] [+ d t] + e_t; statistic = classical t of rho
#   p: MacKinnon (1994) N = 1; critical values: MacKinnon (2010) at the final regression nobs
def mackinnon_pvalue(stat, *, regression="c", n_vars=1)                       # R1
def mackinnon_crit(*, regression="c", n_vars=1, nobs=np.inf) -> Mapping[str, float]
def engle_granger(y, x, *, trend="c", lags=None, autolag="AIC", maxlag=None, measure=None) -> StatTestResult
#   u = y - a - b x (OLS with the trend); ADF("n") on u; p = MacKinnon (1994) N = 2, regression = trend;
#   crit = MacKinnon (2010) N = 2 at T = len(y) - 1 (statsmodels coint; NOT the ADF regression nobs - 1: at n 200 the
#   crit is at 199 for every lag); diagnostics: alpha, beta, n_vars; x 1-D only in P6 (2-D raises)
def kpss(x, *, regression="c", lags="auto", measure=None) -> StatTestResult
#   eta = sum S_t^2 / (n^2 sigma2_LR); S_t partial sums of residuals (demeaned for "c"; OLS on [1, t], t = 1..n for "ct")
#   sigma2_LR = long_run_cov(resid, L, kernel="bartlett", demean=False).value
#   lags: "auto" (Hobijn-Franses-Ooms 1998, statsmodels recipe below), "legacy" (ceil(12 (n/100)^(1/4))), or int
#   HFO "auto" on the residuals e: covlags = floor(n^(2/9)); s0 = sum e^2 / n + sum_{i=1..covlags} 2 sum_t e_t e_{t-i} / n;
#   s1 = sum_{i=1..covlags} i * 2 sum_t e_t e_{t-i} / n; gamma = 1.1447 ((s1 / s0)^2)^(1/3); L = floor(gamma n^(1/3))
#   (n = 40 on G-KPSS -> 3); L capped at n - 1
#   p: linear interpolation in the KPSS (1992) table, clamped to [0.01, 0.10] with flag p_value_beyond_table
def ljung_box(x, *, lags=None, model_df=0, boxpierce=False, measure=None) -> StatTestResult
#   Q = n(n+2) sum_{k=1}^{h} rho_k^2/(n-k); BP = n sum rho_k^2; p from chi2(h - model_df); lags default min(10, n // 5)
#   diagnostics["chi2_approximate"] = True when the input is flagged as squared standardized GARCH residuals (Li-Mak)
def arch_lm(resid, *, nlags=None, measure=None) -> StatTestResult
#   regress e_t^2 on [1, e_{t-1}^2 .. e_{t-q}^2] over n - q; LM = (n - q) R^2 ~ chi2_q; F form in diagnostics;
#   residuals used as given (no demeaning); nlags default min(10, n // 5), stated
def acovf(x, nlags, *, demean=True) -> np.ndarray   # (nlags+1,), biased (denominator n)
def acf(x, nlags, *, demean=True) -> np.ndarray     # (nlags+1,), rho_0 = 1, denominator sum (x - mean)^2
def levinson_durbin(acov, p) -> tuple[np.ndarray, float, np.ndarray]    # (phi (p,), sigma2, pacf (p,))
def yule_walker(x, p, *, demean=True) -> YuleWalker                      # phi, sigma2, acov, mean
def prefit_ladder(returns, *, mean="constant", adf_regression="c", kpss_regression="c",
                  lb_lags=None, arch_lags=None) -> Mapping[str, StatTestResult]
#   keys "adf", "kpss" (on returns), "ljung_box", "arch_lm" (on mean residuals); mean ∈ {"zero", "constant"} (EC10)
```
Constants: `KPSS_CRIT = {"c": {.10: 0.347, .05: 0.463, .025: 0.574, .01: 0.739}, "ct": {.10: 0.119, .05: 0.146,
.025: 0.176, .01: 0.216}}`; MacKinnon tables (EC5), e.g. 1994 `c`, N = 1 small-p (2.1659, 1.4412, 0.038269), large-p
(1.7339, 0.93202, −0.12745, −0.010368), τ* −1.61; 2010 `c` N = 1 5% (−2.86154, −2.8903, −4.234, −40.040), `c` N = 2 5%
(−3.33613, −6.1101, −6.823, 0). p = Φ(Σ c_j τ^j) with the small-p polynomial for τ ≤ τ*, large-p above, 0 below τ_min,
1 above τ_max; crit(T) = b0 + b1/T + b2/T² + b3/T³.

**statarb delegation (EC7).** `_engle_granger(resid, lags=1)` builds no design itself: it calls the private kernel
`timeseries_tests._adf_regression(u, regression="n", lags=lags)` (same design order [u_{t−1}, Δu_{t−1}..Δu_{t−p}], same
lstsq + `inv(Z'Z)` arithmetic) and returns the legacy dict plus `pvalue` (MacKinnon 1994, N = 2, `c`) and
`critical_values_finite` (2010, N = 2, `c`, at T = len(resid) − 1). The dead line `rows = []` goes.

### 3.2 Acceptance (tests/econometrics/: test_adf.py, test_mackinnon.py, test_engle_granger.py, test_kpss.py, test_ljung_box.py, test_arch_lm.py, test_acf_yule_walker.py, test_prefit_ladder.py, test_stat_test_result.py; tests/statarb/test_eg_delegation.py; tests/stats_oracles/test_sm_timeseries.py)

| test | golden / check | tolerance |
|---|---|---|
| G-ADF-DET (y = cumsum(sin 1.7t + 0.3 cos 0.4t + 0.05 sin 0.05t²), t = 1..200; maxlag 15) | lags 2: n −2.890413525160 (nobs 197, p 0.00377153); c −2.987483373097 (p 0.03607994; crit −3.463987 / −2.876326 / −2.574652); ct −3.001170646399 (p 0.13175399); lags 0: n −7.752273638546, c −8.124804211528, ct −8.178285134795 (nobs 199); autolag AIC → 15 (c −1.436808007739, nobs 184, p 0.56450830); BIC → 11 (c −0.893649449911, nobs 188, p 0.79005655); t-stat → 15 | stat rtol 1e-12; p, crit rtol 1e-10 |
| G-MACK self-consistency | p(τ∞(level)) = level for every embedded (regression, N) and level; continuity jump at τ* in the Φ argument ≤ 0.0116 | atol 2e-4 |
| G-MACK finite T | `c` N 1 T 250 {−3.45678, −2.87317, −2.57297}; EG N 2 T 250 {−3.94078, −3.36068, −3.06146} | atol 5e-6 |
| G-MACK MC (`slow`, 200k reps per case, seeds `independent_seeds`) | crit(T = 500) inside the 2-se band of the DF quantiles (measured, e.g. `c` 5% −2.8654 vs −2.8673); |p − p_MC| ≤ 0.005 on τ ∈ [−4.5, 1] (measured max 0.0034); non-slow version: 20k reps, |p − p_MC| ≤ 0.012 | as stated |
| G-EG-DET (z = 2 + 1.5y + 0.8 sin 0.9t + 0.4 cos 2.3t) | β 1.498249124697; EG lags 0 −9.594760971740 (p 2.64e-15), lags 1 −11.928539305225; crit (N 2, T = len(y) − 1 = 199, the same for lags 0 and 1) {−3.952321, −3.367006, −3.065831} | rtol 1e-12 / 1e-10 |
| statarb bit identity (wiring + pin) | frozen in-test copy of the legacy `_engle_granger`: adf_stat equal at lags 0..3 on AR(1) φ .9 (seed 7, n 300; lags 1 −3.028303823806, lags 3 −2.922222732841) and on two independent 1500-step walks (`default_rng(2)`: 0.37052728581604655); legacy keys and values identical; `ols_hedge_ratio` outputs unchanged; `tests/test_models_and_statarb.py` EG tests and `tests/statarb/*` green | rtol 1e-14 |
| EG size (`slow`) | independent random walks (n 500, 2000 reps): rejection at 5% within 3 se of 0.05 (master §9) | 3 se |
| G-KPSS (x = sin 0.7t + 0.05t, t = 1..40) | c L 0 1.665651545061 (p clamped 0.01, flag), L 2 0.682366752806 (p 0.0151), L 4 0.577430852862 (p 0.0247); ct L 0 0.086828240951, L 2 0.040295320088, L 4 0.048795630727 (p clamped 0.10); HFO auto lags 3 | stat rtol 1e-12; p rtol 1e-6 |
| KPSS table MC (`slow`, T 1000, L 0, 100k reps) | tail probabilities c 0.1005/0.0494/0.0260/0.0102, ct 0.1017/0.0522/0.0260/0.0101 within 3 se of the table levels | 3 se |
| G-LB (x = cos 1.3t + 0.3 sin 0.2t, t = 1..50) | Q(1) 4.703101816721 (p 0.030108), Q(5) 102.237689084905 (p 1.783542e-20), Q(10) 188.792473185665; BP(1) 4.431769019600; ρ1..3 [0.29771695, −0.70418402, −0.56221912] | rtol 1e-12 |
| G-ARCHLM (e = sin 0.9t·(1 + 0.5 cos 0.15t), t = 1..60) | q 1 LM 2.988406756470 (nobs 59, p 0.083863), F 3.041141579 (p 0.086570); q 4 LM 52.020823202237 (nobs 56, p 1.3657e-10), F 166.684098128 | rtol 1e-12 (p 1e-6) |
| sizes (`slow`) | LB(10) T 1000 4000 reps 0.0545; ARCH-LM(5) 0.0467 (se .0034) within 3 se; non-slow: 500 reps within 4 se | as stated |
| G-YW (G28 of reader 3) | AR(2) φ (0.5, −0.3): ρ1 0.384615384615385, ρ2 −0.107692307692308, YW recovers φ; y = [1,2,3,4,5,4,3,2,1,2] biased acov (1.61, 0.991, 0.072, −0.707); p 1 φ 0.61552795; p 2 φ (0.94667082, −0.53798185), σ² 0.710583914848; p 3 φ (0.76343768, −0.21555189, −0.34059353); Levinson = `np.linalg.solve` on the Toeplitz system | rtol 1e-12 |
| `prefit_ladder` | keys and labels; LB / ARCH-LM run on mean residuals; conclusions agree with p vs .05 | exact |
| labels | every result validates its measure; a `ReturnSeries(measure="Q")` input gives `"Q"`; a `PriceSeries` (`"traded"`) passed as levels to `adf` / `engle_granger` gives `"P"` (EC8) | exact |
| [stats] oracle (importorskip statsmodels) | `adfuller(x, maxlag=L, regression=reg, autolag=None)` and `autolag="AIC"` (stat, p, crit, usedlag); `kpss(x, regression, nlags=int)` and `nlags="auto"` (HFO, lags 3 on G-KPSS); `acorr_ljungbox(x, lags=[h], model_df=m, boxpierce=True)`; `het_arch(resid, nlags=q)`; `coint(y, x, trend="c", maxlag=L, autolag=None)` (crit at len(y) − 1); every keyword explicit; third-party calls inside `warnings.catch_warnings()`; conventions as confirmed in §1.1 | rtol 1e-10 |

---

## 4. `dlab.distributions` — laws, law pricer, smiles (B3; gates G3a, G3; figures in wave 3)
Sources: SPEC_GREEKS §3.8 (admissibility table, model, price, Greeks, implied vol), §3.9 (std-t loglik, GJR κ),
§4.5 D1–D4, §5.2 (laws.py, pricing.py, smile.py), §5.3 (StandardizedLaw, price_european), §6 A9, §7.3 U9, §7.4 D2,
§8 Phase 1, §9.1, §9.4, §9.6, §10.4–10.5; catalog GV.C13, GV.C14, GV.C15; plan §4 Phase 6; ERRATA GV-06, GV-07, GV-11,
GV-21, GV-22, M6 and M9 (verified correct), GV-28, GV-29 (§0.4); BS-10 (low_vega).
**Gate G3a (first, within hours; consumed by B4):** `std_normal_logpdf`, `std_t_logpdf`, `Normal`, `StudentT` with
`second_moment_negative`, `mean_abs`, `rvs`, tests green. **G3:** the rest. GV.C16 (relationship graph, catalog,
sampling, A10) is **P8**.

### 4.1 `laws.py` API
```python
class StandardizedLaw(Protocol):          # the shape Z only: E Z = 0, Var Z = 1 (Cauchy excepted); no measure, no tau
    name: str                              # token without whitespace: normal, laplace, student_t, t_trunc,
                                           #   poisson_normal_mixture, cauchy
    params: Mapping[str, float]; support: tuple[float, float]; standardized: bool
    horizon: float | None                  # the mixture's horizon T; None otherwise
    def pdf(self, x): ...                  # R1; x may be +/-inf (exact limits); NaN propagates
    def logpdf(self, x): ...
    def cdf(self, x): ...
    def sf(self, x): ...
    def ppf(self, u): ...                  # u outside [0, 1] raises; ppf(0), ppf(1) = support ends
    def rvs(self, size, *, seed=DEFAULT_SEED, return_info=False): ...   # R3; (samples, info) with return_info
    def mgf(self, u): ...                  # +inf where M_Z(u) does not exist
    def log_mgf(self, u): ...
    def mean_abs(self) -> float: ...       # E|Z|
    def prob_negative(self) -> float: ...  # P(Z < 0) (diagnostic)
    def second_moment_negative(self) -> float: ...   # kappa^- = E[Z^2 1(Z<0)] (GV-07)
    def skewness(self) -> float: ...
    def excess_kurtosis(self) -> float: ...

@dataclass(frozen=True, kw_only=True) class Normal                       # M(u) = e^{u^2/2}
@dataclass(frozen=True, kw_only=True) class Laplace                      # scale b = 1/sqrt(2); M(u) = 1/(1 - u^2/2), |u| < sqrt(2)
@dataclass(frozen=True, kw_only=True) class StudentT: nu: float          # standardized, scale sqrt((nu-2)/nu); nu > 2 finite
@dataclass(frozen=True, kw_only=True) class TruncatedStudentT: nu: float; truncation_sd: float = 10.0
    # properties a_pre, rescale, tail_mass_cut (reading B, DL3); support (-c, c)
@dataclass(frozen=True, kw_only=True) class PoissonNormalMixture: lam: float; mu_j: float; delta: float; sigma_d: float; horizon: float
    # classmethod from_merton(lam, mu_j, delta, sigma_d, T) (= the constructor at horizon T); property sigma_total
@dataclass(frozen=True, kw_only=True) class Cauchy: scale: float = 1.0  # standardized=False

def std_normal_logpdf(z): ...              # R1, vectorized kernel for QMLE
def std_t_logpdf(z, nu): ...               # R1 over (z, nu); unit-variance t; nu > 2 (M9 form)
class InadmissibleLawError(ValueError):    # .law (name), .s_max (float), .n_cells (int)
```
Equations: X = μ + sZ, s = σ√T, μ = −ln M_Z(s). Std-t: ℓ(z) = lnΓ((ν+1)/2) − lnΓ(ν/2) − ½ln(π(ν−2)) − (ν+1)/2·ln(1 + z²/(ν−2));
E|z| = 2√(ν−2)Γ((ν+1)/2)/((ν−1)Γ(ν/2)√π); excess kurtosis 6/(ν − 4) for ν > 4 else +inf; mgf(u ≠ 0) = +inf.
Truncated t (DL3): v(a) = Var(W | |W| ≤ a), a/√v(a) = c; ν = 4: v(a) = a²/(a² + 3); kept mass for ν = 4 with raw-t argument
A = a√2: P(|T| < A) = A(A² + 6)/(A² + 4)^{3/2}; sampling by inverse transform on U(F(−a), F(a)) through `scipy.stats.t.ppf`;
MGF and E|z| by deterministic fixed-node quadrature on the bounded support; κ⁻ = ½. Mixture (GV-11): Λ = λT, p_n = Poisson(n; Λ)
in log space, m_n = (n − Λ)μ_J/s, v_n = (σ_d²T + nδ²)/s², s² = σ_d²T + Λ(μ_J² + δ²); M_Z(u) = Σ p_n exp(u m_n + u² v_n/2);
P(z<0) = Σ p_n Φ(−m_n/√v_n); κ⁻ = Σ p_n[(m_n² + v_n)Φ(−m_n/√v_n) − m_n√v_n φ(m_n/√v_n)]; skew = Λ(μ_J³ + 3μ_Jδ²)/s³;
excess kurtosis = Λ(μ_J⁴ + 6μ_J²δ² + 3δ⁴)/s⁴; pdf by logsumexp; Poisson window as `dlab.models.merton` (MS-03, MS-26).
Samplers: Normal `standard_normal`; Laplace inverse transform; t `standard_t`·scale; mixture Poisson count then normal;
Cauchy `standard_cauchy`. Moments that have no closed form use deterministic fixed-node quadrature, never Monte Carlo.
Input policy (D-inf): parameters ±inf / non-numeric / bool raise naming the argument; bounds ν > 2, c > √3, λ ≥ 0,
δ ≥ 0, σ_d ≥ 0, horizon > 0, scale > 0.

### 4.2 `pricing.py` API
```python
def law_price(S, K, T, r, sigma, q=0.0, right="call", *, law, greeks=False, method="auto",
              nodes_per_panel=32, panel_width=0.5, tail_abs=1e-16, tail_rel=1e-13) -> PricingResult
#   method ∈ {"auto", "quad", "closed_form"}: auto = closed form for Laplace, quadrature otherwise (Normal included);
#   "closed_form" raises for laws without one. Fully broadcast (R1); measure "Q-model:law:<name>", model_id "law:<name>".
def law_pricer_spec(law, *, sigma) -> PricerSpec   # [X] callable PricerSpec(model=law_price bound to law, model_id,
                                                    #   measure, vol_basis="model:law:<name>:sigma", params={"sigma": sigma})
def price_european(law, option, market, *, greeks=False, method="auto") -> PricingResult   # [X] object wrapper; delegates
```
Model and quadrature (DL4): F = S e^{(r−q)T}, DF = e^{−rT}, k = ln(K/F), z_k = (k − μ)/s. OTM side (call if K ≥ F, else put):
call = DF·K·∫_{z_k}^{z_hi} expm1(μ + s z − k) f_Z(z) dz; put = DF·K·∫_{z_lo}^{z_k} −expm1(μ + s z − k) f_Z(z) dz; the other side
by parity C − P = DF(F − K) (never the deep OTM side from parity: at K 40 that loses 1.1e-4 relative). Limits: both the
Q tail ∫ f_Z and the share-measure tail ∫ e^{μ+sz} f_Z beyond [z_lo, z_hi] are ≤ `tail_abs` and ≤ `tail_rel` × the OTM
integral; Gaussian-tailed laws use at least z_hi = max(s + Φ⁻¹(1 − ε), z_k + 12), z_lo = min(−Φ⁻¹(1 − ε), z_k − 12);
truncated-t uses its support ends; the mixture per-component tilted Gaussian bounds; Laplace (when quadrated) the
tilted exponential rate 1/β − 1. Each law supplies an analytic tail bound; a cell whose bound exceeds the tolerance is
NaN with code `tail_bound_exceeded`. Laplace closed form (GV-06): β = s/√2, μ = ln(1 − β²); call(k ≥ μ) =
DF·K·β·e^{−(k−μ)/β}/(2(1 − β)); put(k ≤ μ) = DF·K·β·e^{(k−μ)/β}/(2(1 + β)); the other side by parity.
Degenerate cells follow the lognormal policy: σ = 0 → DF(F − K)⁺ (forward moneyness); T = 0 → payoff; S = 0 → limits;
Dirac Γ NaN plus a warning (R2). Admissibility (DL5) is checked on every cell before integrating.
Greeks (`greeks=True`): Δ_C = e^{−qT}∫_k^∞ e^x f_X(x) dx, Δ_P = Δ_C − e^{−qT}; Γ = DF·K·f_X(k)/S² (M6); vega (scale-vega,
same for put and call) = DF·F·√T·∫_{z_k}^∞ e^{μ+sz}(z + μ'(s)) f_Z dz with μ'(s) = −M_Z'(s)/M_Z(s); θ, ρ (q-fixed), ε and
`extras["rho_b"]` by central differences at fixed law shape on the same deterministic nodes ([H], `diagnostics
["shape_fixed_greeks"] = True`); higher orders only through `greeks.numerical.numerical_greeks(law_price, ...,
model_kwargs={"law": law})`. Diagnostics: law_params, s, mu, log_mgf, log_mgf_excess (= ln M_Z(s) − s²/2), z_lo, z_hi,
method, n_nodes, vega_definition (DL6), optional shape_provenance, law_horizon_mismatch (mixture, DL7); truncated-t:
a_pre, rescale, tail_mass_cut, edge_share_mass = P^share(Z ∈ [c − 1, c]) with warning `truncation_sensitive` when
> 1e-3.

### 4.3 `smile.py` API
```python
def law_smile(law, S, K, T, r, sigma, q=0.0, *, price_floor_rel=1e-14) -> LawSmile
def smile_from_prices(otm_price, S, K, T, r, q=0.0, *, otm_right, measure, price_floor_rel=1e-14) -> LawSmile
@dataclass(frozen=True, kw_only=True, eq=False)
class LawSmile:
    strikes; k; otm_price; otm_right; iv; codes        # (n,) each; k = ln(K/F); codes from implied_vol plus "below_price_floor"
    measure: str; units: Mapping[str, str]; diagnostics: Mapping[str, Any]
def compare_laws(laws, S, K, T, r, sigma, q=0.0, *, include_bs=True, density_points=401) -> LawComparison
@dataclass(frozen=True, kw_only=True, eq=False)
class LawComparison:
    strikes; k; law_names                               # (n,), (n,), tuple
    otm_price; call; put; iv; codes                     # (L, n)
    price_diff_vs_bs; iv_diff_vs_bs                     # (L, n): D2, D3 (BS at the same sigma)
    density_x; density                                  # (m,), (L, m): D1 densities of X
    measures: Mapping[str, tuple[str, ...]]; units: Mapping[str, str]; diagnostics: Mapping[str, Any]
```
IV inversion on the OTM option via `implied_vol(..., return_info=True)`, unpacked and reshaped to R1 (DL8); every input is
broadcast first; a shape-(1,) K stays (1,). **Which σ.** `compare_laws` and the D-figures price every law at the
**common** σ passed in: variance-matched, shape-only comparison (0.2 at M0), BS at the same σ. A
`PoissonNormalMixture` built `from_merton` is therefore compared at the common σ, not at its σ_total. The mixture
**smile** golden row of §4.4 is the Merton-consistent case and prices at σ_total = 0.229128784747792.
`LawComparison.diagnostics["sigma_by_law"]` and each figure caption state the σ used per law.

### 4.4 Acceptance (tests/distributions/: test_laws_protocol.py, test_laws_moments.py, test_truncated_t.py, test_mixture.py, test_law_rvs.py, test_law_price.py, test_law_price_accuracy.py, test_law_invariants.py, test_law_greeks.py, test_admissibility.py, test_smile.py, test_compare_laws.py, test_truncation_sensitivity.py, test_law_input_policy.py, test_law_perf.py)
Market M0: S 100, T .5, r .03, q .01, σ .2 (F = 101.005016708417).

| test | golden / check | tolerance |
|---|---|---|
| protocol (every law but Cauchy) | ∫pdf = 1, mean 0, var 1 by log-space quadrature; ppf(cdf(x)) = x on |x| ≤ 8; mgf vs log-space quad; R1 shapes; ±inf evaluation limits | 1e-12 (ppf 1e-12·max(1, |x|)) |
| G-LAWS moments | Normal E|z| 0.7978845608028654; Laplace E|z| 0.7071067811865475, exkurt 3; std-t E|z| ν 2.05 / 3 / 4 / 5 / 8 / 30 = 0.216204284894547 / 0.636619772367581 / 0.707106781186548 / 0.735105193895723 / 0.765465544619743 / 0.790793799202543; κ⁻ = ½ for every symmetric law; std-t loglik vs `scipy.stats.t.logpdf` with scale and vs the M9 formula | 1e-13 |
| κ⁻ skewed (GV-07) | mixture (λ 1, μ_J −.05, δ .1, σ_d .2, τ .5): s 0.162018517460197, skew −0.191042242810209, exkurt 0.331065759637188, P(z<0) 0.489076390680945, κ⁻ 0.523778645544351, E|z| 0.788943509805783; (λ .5, μ_J −.2, δ .1, σ_d .15, τ .25): skew −1.352345378605417, exkurt 3.811634349030473, P(z<0) 0.434559150763095, κ⁻ 0.650237472594492; test-only skew-normal(a −4) oracle P(z<0) 0.4388563095592316, κ⁻ 0.6090867017203809 | closed form vs quad 1e-13; goldens 1e-12 |
| G-TT reading B | ν 4, c 10: a_pre √97 = 9.848857801796104, var_pre 0.97, rescale 1.015346165133619, kept mass 0.9998459119106871, exkurt 5.4564843554, E|z| 0.716006948797711; ν 3: a_pre 9.298176702347952, rescale 1.075479668769343, exkurt 9.1956822398, E|z| 0.677195500595688, tail cut 5.207e-4; ν 2.05: a_pre 3.376004994231328, rescale 2.962080926150072, exkurt 16.2582197709; ν 5: a_pre 9.957824821068156, rescale 1.004235380687016; support exactly ±c | closed form 1e-14; root-solved 1e-12; exkurt 1e-9 |
| rvs (R3) | seed 0 replays; seed=None records an integer that replays; per law n 1e5 with `independent_seeds`: KS p > Bonferroni α and mean / var within z_B bands (truncated-t var SE uses exkurt 5.46); MC truncated-t ν 4 call K 110 (2e6 draws, seed 0) 2.238519 ± 0.005757 vs quadrature 2.234134477619285 (`slow` if > 5 s) | z_B(·, .01) |
| Normal ≡ BS (T1) | `method="quad"` vs `greeks.bsm` over K ∈ {50, 70, 90, 100, 110, 130, 160, 200} × T × σ × (r, q) × right; M0 K 110 call 2.460608286772217, put 11.321673723840892 | 1e-12·max(S, K) (measured 5.7e-14) |
| mixture ≡ Merton (T2) | `from_merton(1, −.05, .1, .2, .5)` at σ_total 0.229128784747792 vs `dlab.models.merton.price` (lam, mu_j, delta passed) and the oracle series: call K 110 3.024690252559403, put 11.885755689628057; E X = μ = −0.012998740916550 (≠ −s²/2 = −0.013125) | 1e-11·max(S, K) |
| Laplace closed form vs quad (T2) | M0 calls K 60 / 100 / 140: 40.41078498194738 / 5.470089999323299 / 0.264753768601858; T 1, σ 1.4 (s 1.4): 94.226659684683327 / 93.739248269945989 / 93.419576687498051; compact OTM forms at s .1414 (β .1): K 40 put 1.879063308511007e-4, K 110 call 2.319852140996163, K 300 call 2.779093633756705e-4 | 1e-11·S (rel 1e-12 on the compact forms) |
| GV-22 regression | Laplace s 1.4, r = q = 0, K = F: an f_X-only x_max (z 25.8) would give 0.266760·F; the library gives the exact 0.946621·F | 1e-11·S |
| GV-28 deep OTM | Normal law vs the accurate log_ndtr·expm1 BS oracle on M0: relative error ≤ 1e-10 for every OTM price ≥ 1e-14·F | rel 1e-10 |
| truncated-t prices (T3) | M0 calls K 80 / 100 / 120: ν 3 21.0619289103742 / 5.2772686508973 / 1.0549460378129; ν 4 21.0411982361628 / 5.5373223022457 / 0.9959005246111; ν 5 21.0267191310967 / 5.6823485539232 / 0.9607878382870 | 1e-9 absolute |
| T0 invariants | parity with both sides priced directly (≤ 1e-12·max(S, K)); E e^X − 1 and ∫f_X − 1 on the same nodes (≤ 1e-13); call non-increasing and convex in K (second differences ≥ −1e-12·S on non-uniform grids); DF(F − K)⁺ ≤ C ≤ DF·F; Breeden-Litzenberger via `measures.q_density_from_calls` ≈ f_X(k)/K and S²Γ = K²C_KK at h = 1e-3·K | as stated; BL / homogeneity rel 1e-4 (measured 1.1e-5) |
| Greeks | Laplace at (100, 110, .5, .03, .01, .2): Δ 0.231985214099616, Γ 0.020878669268965, scale-vega 21.605897279839 (FD 21.605897273136); Δ, Γ FD convergence O(h²) (h 1e-2/1e-3/1e-4·S: Δ err 2.8e-4/2.8e-6/2.8e-8); Normal law Δ, Γ, vega = bsm and FD θ, ρ, ε = bsm | analytic 1e-12 rel; vs FD rel 1e-7 |
| admissibility (DL5) | raises `InadmissibleLawError` (and `ValueError`) for `StudentT(4)`, `Cauchy()`, Laplace at σ 1.5, T 1 and on a T grid crossing s = √2 (attributes name the law, s_max, n_cells), before any integration (monkeypatched integrator never called); Laplace at s 1.4 prices; raw std-t divergence demo (ν 4, s .1414: ∫_{−L}^{L} e^{sz}f dz = 1.009699 / 1.010418 / 1.015248 / 1.573718e2 / 8.408972e12 at L 10/50/100/200/400) | raise / rtol 1e-6 |
| labels and diagnostics | "Q-model:law:laplace" validates; edge_share_mass 1.49e-4 at (ν 4, c 10, s .1414) without warning, 6.94e-3 at s .566 with `truncation_sensitive`; log_mgf_excess 9.285e-5 / 3.314e-2 | rel 1e-6 |
| smiles | Normal law flat |IV − σ| ≤ 1e-10 on K ∈ [60, 160] (41 strikes) and on every OTM ≥ 1e-14·F; K of shape (1,) stays (1,); a truncated-t strike beyond the support → NaN `below_price_floor`; IV goldens at k ∈ {−.3, −.2, −.1, 0, .1, .2, .3}: Laplace [0.2316496, 0.21045909, 0.18913321, 0.17822626, 0.19769056, 0.22184539, 0.24472896] (ATM 0.17822626119333593); t_trunc ν 4 [0.23047769, 0.2048784, 0.18563858, 0.18042693, 0.193531, 0.21896903, 0.24944516]; ν 3 [0.23721032, 0.20537258, 0.17912132, 0.17124225, 0.19080214, 0.22500572, 0.26264067]; mixture (σ_total) [0.24310646, 0.23539282, 0.22933334, 0.22507201, 0.22244561, 0.22126888, 0.22148611] | 1e-9 (goldens at 8 dp: atol 5e-9) |
| smile shape (T1) | Normal flat; Laplace and t_trunc IV(0) < σ and IV(±0.3) > σ; mixture IV(−.1) > IV(0) > IV(.1); do **not** assert symmetry in k (Laplace IV(+.1) − IV(−.1) = +8.557e-3) or mixture monotonicity (GV-29) | qualitative |
| compare_laws (D2) | Normal row ≡ BS (≤ 1e-12·S); Laplace − BS at K 70 / 85 / 100 / 115 / 130: +0.071075 / +0.055729 / −0.620037 / +0.097137 / +0.279329 | 1e-6 absolute (goldens at 6 dp) |
| truncation sensitivity (U9) | T 2, σ .4, r = q = 0, calls K 100 / 200 / 400: ν 3 c 5 [21.5165635, 7.52774027, 2.72689614], c 10 [23.13698412, 12.1523481, 8.39360129], c 20 [52.13147028, 49.99035885, 48.80444002]; ν 4 c 10 [22.40898766, 9.14752683, 5.14632166]; BS [22.270258921, 4.1461279076, 0.2553374053] | 1e-7 absolute |
| performance (`performance`) | 1000 strikes per law ≤ 1 s (Normal measured 40 ms); mixture ≤ 4 s | generous guard |
| `law_pricer_spec` [X] | `exposure.price_positions` through `law_pricer_spec(Laplace(), sigma=.2)` on a 3-row Book equals `law_price` per row (rtol 1e-12; wiring); the spec's `vol_basis` is `"model:law:laplace:sigma"` and `params["sigma"]` is set; `exposure.aggregation.aggregate(..., on_mixed_vol="raise")` over a Book mixing a law-priced row with a BS `bs_iv` row **raises** for every σ-field (L11) | rtol 1e-12 / raise |
| `price_european` [X] | object wrapper equals `law_price` on the same inputs (wiring; rtol 1e-15) | exact |

### 4.5 Figures D1–D4 (B3, wave 3, after G3)
`dlab/viz/distributions.py` [N] (prefix `law_`): `law_density_data`, `law_price_diff_data`, `law_smile_data`,
`law_greek_profile_data` (pure numpy plot-data objects with measures / units / caption) and lazy `plot_law_densities`
(linear and log-y), `plot_law_price_diff`, `plot_law_smiles`, `plot_law_greek_profiles` (Δ, Γ, scale-vega analytic;
vanna, volga, charm via `numerical_greeks` on fixed nodes). Laws: Normal, Laplace, t_trunc(ν 4, c 10), mixture
(λ 1, μ_J −.05, δ .1, σ_d .2); market M0. `notebooks/distributions_lab.py` [N] writes `docs/figures/distributions/
{D1_densities.png, D1_densities_log.png, D2_price_diff.png, D3_smiles.png, D4_greek_profiles.png}` (to
`$DLAB_FIGURE_DIR` while iterating). Legends show `"Q-model:law:<name>"`; captions computed, no hand-typed numbers;
every caption states "common σ (variance-matched)" and the σ value; the mixture is at the common σ in D1–D4.
Tests (tests/viz/test_distributions_plot_data.py, test_distributions_figures.py, test_distributions_notebook.py):
plot data equals the runner output (rtol 1e-12); the Normal D2 / D3 curves are zero / flat; figures render headless
(Agg); the notebook runs in a temporary figure dir.

---

## 5. `dlab.volforecast` core — base, innovations, recursions, GARCH family, EWMA, QMLE (B4; gates G4a, G4)
Sources: SPEC_GREEKS §3.9 (model table, persistence, forecasts, NIC, EWMA), §5.3 (ForecastResult, FitResult, VolModel),
§6 A11 (scaling, multistart, backcast, ν > 2.05), §7.2 P8/P9, §9.1 (hand recursion, NIC slope), §9.3 (constant series),
§9.4 (EWMA weights, long-run limit), §9.5 (recovery); SPEC_DERIVATIVES_LAB §3.10; SPEC_heston_pq_box_rates §5, §6 A7
(provider protocol); catalog GV.C17, GV.C18, HP.C11 (protocol); plan §1.5, §2.4, §4 Phase 6, §7; ERRATA GV-07, GV-10,
GV-15, HP-21, M9, GV-27, MS-32 (§0.4).
**Gate G4a (first, within hours; consumed by B5, B7):** `base.py` complete with its tests (types, protocols, the
session helper, `expected_total_variance`; B4's protocol tests use a local constant-variance test double, because the
library `ConstantVarianceProvider` is B5's). **G4:** the rest (needs G3a for innovations, G1a for `backcast_weights`).

### 5.1 `base.py` API
```python
ANNUALIZATION_DEFAULT = SESSIONS_PER_YEAR      # from dlab.core.daycount; display only
PCT_SCALE = 100.0                              # x100 returns (oracle / bic_pct only)
VOL_POINTS = 100.0                             # vol points per unit decimal vol (VRP display)
FORECAST_METHODS = ("analytic", "simulation", "kernel", "provider", "regression")

@dataclass(frozen=True, kw_only=True, eq=False)
class ForecastResult:
    origin: Any                                 # numpy.datetime64[D] session date of the last observation used (VF12: may be
                                                #   before a provider's asof), or an int index; horizons count from it
    horizons: np.ndarray                        # int (H,), exactly 1..H
    variance: np.ndarray                        # (H,) E_t sigma^2_{t+h}, decimal^2 per session (NaN cells only with a diagnostic)
    total_variance: np.ndarray | None = None    # (H,) cumsum(variance); None -> computed; given -> must equal cumsum (rtol 1e-12)
    log_variance: np.ndarray | None = None      # (H,) E_t log sigma^2_{t+h} for log-space forecasters (RFSV, AR / HAR on log RV)
    annualization: float = ANNUALIZATION_DEFAULT
    method: str; model_id: str
    measure: str                                # must equal "P-forecast:" + model_id
    n_obs: int; point_in_time: bool; lookahead: str | None
    params: Mapping[str, float]                 # parameter snapshot
    stderr: np.ndarray | None = None            # (H,) simulation only
    units: Mapping[str, str]; diagnostics: Mapping[str, Any]   # seed for simulation, backcast, flags, roughvol H / nu / K ...
    # property annualized_vol = sqrt(annualization * variance) (display); method total_at(n) -> float (n in 1..H)

@dataclass(frozen=True, kw_only=True, eq=False)
class FitResult:
    model_id: str; spec: GarchSpec | None; params: Mapping[str, float]       # natural decimal units ("mu", "omega",
    se: Mapping[str, float]; se_nonrobust: Mapping[str, float]               #   "alpha[1]", "gamma[1]", "beta[1]", "nu"; arch names)
    se_robust: Mapping[str, float]; cov_type: str                            # "robust" default
    loglik: float; aic: float; bic: float; nobs: int; k: int
    sigma2: np.ndarray; std_resid: np.ndarray; sigma2_next: float            # in-sample filtered path; one-step forecast at the origin
    converged: bool; boundary: Mapping[str, bool]; near_integrated: bool     # persistence > 1 - 1e-4
    persistence: float; unconditional_variance: float; half_life: float; kappa_minus: float
    scale: float; backcast: float; origin: Any
    point_in_time: bool; lookahead: str | None; measure: str                 # "P"
    units: Mapping[str, str]; diagnostics: Mapping[str, Any]                 # n_backcast_lookahead = min(75, n), optimizer message,
                                                                             #   nit, start used, start grid size
@dataclass(frozen=True, kw_only=True, eq=False)
class FilterResult:
    sigma2: np.ndarray; sigma2_next: float; std_resid: np.ndarray; loglik: float; backcast: float
    model_id: str; params: Mapping[str, float]; origin: Any; measure: str
    units: Mapping[str, str]; diagnostics: Mapping[str, Any]

@dataclass(frozen=True, kw_only=True, eq=False)
class ForecastInput:                            # what a forecaster may see: everything ENDS at the origin
    origin_index: int; origin_date: Any | None
    dates: np.ndarray | None; returns: np.ndarray | None; rv: np.ndarray | None   # read-only slices; dates are
                                                #   session dates (VF12 session_dates), the last one is the origin
    rv_estimator: str | None; returns_measure: str | None; rv_measure: str | None   # non-"P" -> the forecaster raises (VF7)

@runtime_checkable
class VolModel(Protocol):                       # GARCH family / EWMA (spec §5.3; catalog GV.C17); bound by
    model_id: str                               #   garch.GarchModel and ewma.EWMAModel (conformance tests in
                                                #   test_base.py and infra/test_p6_contract.py)
    def fit(self, returns, **kw) -> FitResult: ...
    def filter(self, returns, params) -> FilterResult: ...
    def forecast(self, fit: FitResult, horizon: int, **kw) -> ForecastResult: ...
    def simulate(self, params, n: int, *, seed=DEFAULT_SEED, **kw): ...
    def news_impact(self, params, eps): ...

class Forecaster(Protocol):                     # the evaluator's protocol; roughvol forecasters implement it too
    forecaster_id: str                          # optional attributes read with getattr: window (int | "expanding"),
                                                #   refit_every (int; overrides the evaluator's, VF7)
    def forecast(self, window: ForecastInput, horizon: int, *, refit: bool) -> ForecastResult: ...

class PForecastProvider(Protocol):              # D-P6-8 / VF12
    provider_id: str
    def forecast(self, asof, horizon_sessions: int) -> ForecastResult: ...

def session_date(asof, name="asof") -> np.datetime64                    # datetime64[D]; an instant with a non-zero time of day raises
def session_dates(dates, name) -> np.ndarray     # VF12 rule: dates.astype("datetime64[D]") (UTC date of each stamp);
                                                 #   must be strictly increasing, else ValueError naming `name`
def expected_total_variance(provider, asof, expiry, *, holidays=(), weekmask="1111100", max_stale_sessions=3,
                            return_info=False)   # -> (TV, n) or (TV, n, info)
#   n = busdays_between(asof, expiry, holidays, weekmask=weekmask, inclusive="end"); n = 0 -> (0.0, 0);
#   fr = provider.forecast(asof, n); g = busdays_between(fr.origin, asof, holidays, weekmask, inclusive="end") (an
#   int origin -> g = 0); g > max_stale_sessions raises ValueError naming asof; g > 0 -> fr = provider.forecast(asof,
#   g + n) and TV = fr.total_at(g + n) - fr.total_at(g) (total_at(0) = 0); info {origin, gap_sessions, stale_origin,
#   provider_id, forecast_model_id}   (HP-21: the TOTAL over (asof, expiry]; VF12)
```

### 5.2 `innovations.py`, `recursions.py`, `ewma.py`
```python
# innovations.py (over distributions.laws; G3a)
DISTS = ("normal", "t")
def loglik_terms(eps, sigma2, *, dist="normal", nu=None) -> np.ndarray   # per-observation l_t (M9 for "t")
def kappa_minus(dist="normal", nu=None) -> float                         # law.second_moment_negative() (= 0.5 for both in P6)
def standardized_draws(rng, size, *, dist="normal", nu=None) -> np.ndarray

# recursions.py (lfilter; loop oracle in _p6_oracle)
def backcast(eps, *, tau=75, lam=0.94) -> float                          # sum w_i eps_{i+1}^2, w from econometrics.covariance.backcast_weights
def garch_filter(eps, *, omega, alpha, gamma=(), beta=(), backcast) -> np.ndarray     # (n+1,): sigma2_1..sigma2_{n+1}
#   sigma2_t = omega + sum_i alpha_i eps_{t-i}^2 + sum_i gamma_i eps_{t-i}^2 1(eps_{t-i}<0) + sum_j beta_j sigma2_{t-j}
#   pre-sample eps^2 = sigma2 = backcast; pre-sample eps^2 1(eps<0) = backcast / 2 (arch); lfilter with zi from lfiltic
def ewma_filter(eps, *, lam=0.94, backcast) -> np.ndarray                # (n+1,): sigma2_1 = backcast; sigma2_t = lam sigma2_{t-1} + (1-lam) eps_{t-1}^2

# ewma.py
def ewma_variance(returns, *, lam=0.94, init="backcast") -> FilterResult  # model_id "ewma", params {"lam": lam}
def ewma_weights(lam, n)                                                 # R1 over n: w_k = (1-lam) lam^(k-1), k = 1..n
def ewma_window_stats(lam) -> Mapping[str, float]                        # effective_window 1/(1-lam), centre_of_mass lam/(1-lam),
                                                                         #   weight_half_life ln 0.5 / ln lam
class EWMAModel:                                                         # VolModel binding (model_id "ewma"); delegates:
    def __init__(self, *, lam=0.94, init="backcast"): ...                #   fit -> FitResult with fixed lam (no estimation,
                                                                         #   converged True, se empty); filter -> ewma_variance;
                                                                         #   forecast -> flat; simulate -> seeded IGARCH-type
                                                                         #   recursion (sigma2_0 required); news_impact ->
                                                                         #   lam s2 + (1-lam) e^2, s2 = params["sigma2_prev"] (required)
class EWMAForecaster:                                                    # Forecaster; flat forecast; forecaster_id "ewma"
    def __init__(self, *, lam=0.94, init="backcast"): ...
```

### 5.3 `garch.py` and `estimation.py`
```python
@dataclass(frozen=True, kw_only=True)
class GarchSpec:
    p: int = 1; o: int = 0; q: int = 1             # arch convention (MS-32): p ARCH lags (>= 1), o in {0, 1} (o <= p), q GARCH lags
    dist: str = "normal"                           # "normal" | "t"
    mean: str = "zero"                             # "zero" | "constant"
    # property model_id: arch{p}-{dist} | garch{p}{q}-{dist} | gjr{p}{q}-{dist}  (VF14)

def fit(returns, spec=GarchSpec(), *, init="backcast", cov_type="robust", lookahead=None) -> FitResult
#   returns: ReturnSeries (label must be "P") or a 1-D array (taken as P); n >= 100; constant series raises
def filter_variance(returns, spec, params, *, init="backcast") -> FilterResult
def forecast(fit: FitResult, horizon: int, *, method="analytic", n_sims=100_000, seed=DEFAULT_SEED) -> ForecastResult
def forecast_with_params(returns, spec, params, horizon: int, *, init="backcast", method="analytic",
                         n_sims=100_000, seed=DEFAULT_SEED) -> ForecastResult   # stale parameters between refits
def simulate(spec, params, n: int, *, n_paths=1, burn=500, sigma2_0=None, seed=DEFAULT_SEED,
             measure="P") -> SimulatedGarch    # starts at sigma_bar^2 (sigma2_0 required when persistence >= 1);
                                               #   measure: "P" only in P6 (any other label raises naming measure)
@dataclass(frozen=True, kw_only=True, eq=False)
class SimulatedGarch:
    returns: np.ndarray; sigma2: np.ndarray       # (n_paths, n); sigma2[:, t] is the variance of returns[:, t]
    spec: GarchSpec; params: Mapping[str, float]; measure: str; units: Mapping[str, str]; diagnostics: Mapping[str, Any]
def news_impact(spec, params, eps)                # R1 over eps: sigma2_t as a function of eps_{t-1} with sigma2_{t-1} = sigma_bar^2
def garch_moments(spec, params) -> Mapping[str, float]   # persistence, unconditional_variance, half_life, kappa_minus
class GarchModel:                                 # VolModel binding (model_id = spec.model_id); thin delegation:
    def __init__(self, spec=GarchSpec()): ...     #   fit -> garch.fit, filter -> filter_variance, forecast -> forecast,
                                                  #   simulate -> simulate, news_impact -> news_impact
class GarchForecaster:                            # Forecaster: refit -> fit(window.returns); else forecast_with_params (stale);
    def __init__(self, spec=GarchSpec(), *, init="backcast", forecaster_id=None): ...
                                                  #   non-converged refit -> keep the last converged params (VF7 (a));
                                                  #   window.returns_measure != "P" raises naming returns
class ParamForecaster:                            # Forecaster with FIXED parameters (no fitting): the "true-parameter" model
    def __init__(self, spec, params, *, init="backcast", forecaster_id=None): ...
```
Equations: persistence P = α + β (ARCH(1): α; GJR: α + κ⁻γ + β; GV-07); σ̄² = ω/(1 − P) (P ≥ 1 → NaN plus
diagnostic `integrated`); half-life ln 0.5 / ln P; E_t σ²_{t+h} = σ̄² + P^{h−1}(σ²_{t+1} − σ̄²); TV(H) = H σ̄² + (σ²_{t+1} −
σ̄²)(1 − P^H)/(1 − P); NIC_GJR(e) = ω + (α + γ 1(e<0)) e² + β σ̄². Estimation (VF4/VF5): `estimation.qmle(eps, spec, *,
init, cov_type) -> dict` (private driver used by `fit`; signature internal) — RMS scaling, deterministic start grid
(persistence P₀ ∈ {0.90, 0.97, 0.995} × α-share α/(α+β) ∈ {0.05, 0.10, 0.20} × γ₀ ∈ {0, α₀} for GJR × ν₀ ∈ {5, 10} for t;
ω₀ by variance targeting on the scaled data; the two best starts by log-likelihood are optimized; the best converged one
wins), SLSQP `ftol=1e-10`, `maxiter=500`; SEs by a central-difference Hessian (relative steps 1e-4 on the scaled
parameters) and per-observation scores for J; boundary flags when a parameter is within 1e-6 of a bound. Every
objective, Hessian and score evaluation follows VF4's warning-safety rules (errstate, finite penalty, recorded
optimizer warnings).

### 5.4 Acceptance (tests/volforecast/: test_base.py, test_innovations.py, test_recursions.py, test_garch_fit.py, test_garch_recovery.py, test_garch_forecast.py, test_garch_simulate.py, test_ewma.py, test_estimation_se.py, test_scale_equivariance.py, test_volforecast_input_policy.py; tests/stats_oracles/test_arch_garch.py; plus B5's test_volforecast_pit.py)

| test | golden / check | tolerance |
|---|---|---|
| ForecastResult | total_variance = cumsum(variance) (rtol 1e-15); mismatched given total raises; measure must equal "P-forecast:" + model_id; horizons 1..H; arrays read-only; `annualized_vol`, `total_at` | exact / 1e-15 |
| sessions (VF12) | `expected_total_variance` with a constant-v test double returns n·v; 2026-11-24 → 2026-12-24 with holiday 2026-11-26 → n 21; Fri 2026-11-20 → Mon 2026-11-23 → n 1; same day → (0.0, 0); an intraday instant raises naming `asof` | exact ints; rtol 1e-15 |
| session mapping and stale origin (VF12) | `session_dates` maps `['2026-11-23T21:00Z', '2026-11-24T21:00Z']` to the two session dates and refuses two stamps on one UTC date; a test-double provider with per-session path v_h = h·1e-6 and data ending Fri 2026-11-20, asked at asof Mon 2026-11-23 for expiry Wed 2026-11-25 (n 2): g = 1, TV = total_at(3) − total_at(1) = 5e-6, `info["stale_origin"]` True; a gap of 4 sessions with the default `max_stale_sessions=3` raises naming `asof` | exact |
| `VolModel` conformance | `isinstance(GarchModel(GarchSpec()), VolModel)` and `isinstance(EWMAModel(), VolModel)` (runtime_checkable); each protocol method delegates (wiring): `GarchModel.fit` = `garch.fit`, `.filter` = `filter_variance`, `.forecast` = `forecast`, `.simulate` = `simulate` (same seed), `.news_impact` = `news_impact`; `EWMAModel.filter` = `ewma_variance` | rtol 1e-15 |
| warning safety (VF4) | every fit test in this file also runs under `warnings.simplefilter("error", RuntimeWarning)` on both venvs; an objective evaluated at a trial point with σ² ≤ 0 returns `_PENALTY` without a warning; a monkeypatched `minimize` that emits the scipy clip warning yields `diagnostics["optimizer_warnings"]` with count 1 and no exception | exact |
| G-REC (hand 5-step, ε = [0.01, −0.02, 0.015, −0.005, 0.03], τ 5) | bc 3.152806765313539e-4; GARCH (1e-6, .08, .90) σ² [3.09975063001e-4, 2.87977556701e-4, 2.92179801031e-4, 2.81961820928e-4, 2.56765638835e-4]; GJR (1e-6, α .04, γ .10, β .88) [3.06822256235e-4, 2.75003585487e-4, 2.99003155229e-4, 2.73122776601e-4, 2.44848043409e-4]; EWMA .94 [3.15280676531e-4, 3.02363835939e-4, 3.08222005783e-4, 3.03228685436e-4, 2.86534964310e-4]; ARCH(1) (2e-5, .5) [1.77640338266e-4, 7.0e-5, 2.2e-4, 1.325e-4, 3.25e-5]; Gaussian loglik 12.773002185258, std-t ν 6 12.406807088184 | rtol 1e-13 |
| lfilter vs loop | (p, o, q) ∈ {(2,0,1), (1,0,2), (3,0,2), (2,0,0), (1,1,1)} on 5000 draws | rtol 1e-13 |
| G-UNC / moments | (1e-6, .08, .90): σ̄² 5.0e-5, daily vol 0.007071067812, √(252σ̄²) 0.112249721603, half-life 34.309618491521; GJR (1e-6, .03, .09, .90) normal: P 0.975, σ̄² 4.0e-5 | rtol 1e-12 |
| G-FC closed forms | σ²_{t+1} = 2σ̄²: E σ² at h 1/2/10/21/63/252 = 1.0e-4 / 9.9e-5 / 9.16873881065e-5 / 8.33803985878e-5 / 6.42885019121e-5 / 5.03138448476e-5; TV(21) 1.9143604692e-3, TV(252) 1.5084621602e-2; closed-form TV = cumsum; h → ∞ → σ̄²; EWMA flat | rtol 1e-12 |
| G-FC MC (`slow` at 1e5 paths; non-slow 2e4) | simulation forecast vs closed form at h 2/5/10/20/60 within z_B(5, .01) for normal and std-t ν 5 (measured |z| ≤ 1.62); GARCH(2,2) (1e-6, α .05/.03, β .5/.4) recursion vs MC within z_B(#h, .01) (measured ≤ 2.46) | Bonferroni |
| G-NIC | GJR (α .03, γ .09, β .90): |slope(−e)|/|slope(+e)| = 4.000000000000 at e = .01, .02 | rtol 1e-9 |
| G-EWMA | Σ of the first 10 / 75 / 250 weights 0.461384885905101 / 0.990348628784512 / 0.999999808590539 = 1 − λⁿ; 1/(1 − λ) 16.666667, centre of mass 15.666667, weight half-life 11.202306 | rtol 1e-14 |
| G-SCALE (GV-10) | ℓ(c r; c²ω) − ℓ(r; ω) = −n ln c at fixed parameters for GARCH, GJR, std-t (n 2000, c 100: −9210.3403719762); fitted: the log-likelihood of the c-scaled fit equals the base fit's ℓ − n ln c (atol 1e-6), and the mapped-back parameters agree within 1e-3·SE (never at rtol 1e-6: SLSQP stopping noise is 2.5e-7 to 4.8e-7 relative for GARCH-normal, `fa7_scale.py`, and larger for ν) | atol 1e-8 on ℓ (fixed); 1e-6 on fitted ℓ; 1e-3·SE |
| G-RECOV (GV-27) | planted values: GARCH-normal (ω 1e-6, α .08, β .90); GARCH-t (1e-6, .08, .90, ν 6); GJR-normal (ω 1e-6, α .03, γ .09, β .90). n 5000, burn 500, `independent_seeds(3)`, bands on `FitResult.se_nonrobust` (correctly specified models; the reader's setting). Non-slow: |θ̂ − θ| ≤ z_B(m, .01)·SE for **all** m = 33 parameter cells (3 + 4 + 4 parameters × 3 seeds; z_B(33, .01) = 3.6127). A per-fit z_B(3, .01) over 33 cells would fail about 10.4% of the time. `slow`: 60 seeds per model; joint count (all parameters of a fit within z_B(k, .01), k its parameter count) ≥ 57/60 (P(Binomial(60, .99) ≥ 57) = 0.997); per-parameter 2-SE coverage ≥ the exact binomial lower quantile at level .01/m for p 0.9545, n 60 (0.85 at m 11). Measured: coverage 0.967 / 0.950 / 0.950, joint 59–60/60 | z_B(33, .01); binomial |
| fit behaviour | converged flag; boundary and `near_integrated` flags on an IGARCH-like sample (α + β → 1); `n_backcast_lookahead` = min(75, n); constant series raises; n < 100 raises; non-P input raises naming `returns`; a non-converged fit (maxiter monkeypatched to 1) returns `converged=False` with the message; `GarchForecaster` whose second refit is forced non-converged keeps the first refit's parameters, records the origin in `refit_failures`, and returns NaN with code `no_converged_fit` when the very first refit fails; `simulate(measure="Q")` raises naming `measure` | exact |
| backcast look-ahead (VF3) | perturb e_60 ×3: σ²_0 moves 1.14%, σ²_10 0.42%; perturb index 100: nothing ≤ 100 moves; the origin one-step forecast uses only the window | rel 1e-3 / atol 1e-15 |
| SEs | robust vs non-robust ordering not asserted; Hessian SE vs oracle SE at the same optimum | rtol 1e-4 |
| performance (`performance`) | fit n 5000: GARCH ≤ 0.5 s, GJR ≤ 0.5 s, std-t ≤ 1 s (measured 0.06 / 0.09 / 0.19 s with SEs ≈ 0.1 s) | generous guard |
| [stats] oracle (`stats_oracle`, importorskip arch) | `arch_model(100*r, mean="Zero", vol="GARCH", p=1, o=0|1, q=1, dist="normal"|"t", rescale=False)`: (i) `am.fix([...])` conditional variance / 1e4 vs `filter_variance` at the same decimal params (passing the library's backcast in pct² explicitly where `arch` accepts `backcast=`), rtol 1e-10; (ii) loglik at fixed params: ℓ_dec = ℓ_pct + n ln 100, rtol 1e-10; (iii) fitted params within 0.05·SE and loglik within 1e-6 relative of `am.fit(disp="off")`; (iv) **`mean="Constant"`** GARCH(1,1)-normal: fitted μ, params within 0.05·SE and loglik within 1e-6 relative, which pins VF3's fixed-at-start backcast rule; third-party calls inside `warnings.catch_warnings()` | as stated |
| `test_volforecast_pit.py` (**owned by B5**: it needs the evaluator; written after G4, part of G5) | `GarchForecaster`, `EWMAForecaster` and `ParamForecaster`, each run through `evaluation.rolling_origin` on a seeded GARCH sample (n 1500, W 500, `refit_every` 50): (a) future-perturbation after t₀; (b) append; (c) refit ordinals = 0, 50, 100, … anchored to the first origin, and unchanged by appending; (d) a spy confirms that the last window date equals the origin; (e) a `ReturnSeries(measure="Q")` input raises naming `returns` | atol 1e-15 / exact |

Runtime: non-slow tests ≤ 5 s; the recovery and MC tests above are `slow` with reduced non-slow versions.

---

## 6. `dlab.volforecast` evaluation, bridge, providers, VRP (B5; gate G5)
Sources: SPEC_GREEKS §3.9 (forecast evaluation, proxies, bridge, VRP), §6 A13, §8 Phase 2 (QLIKE ≥ 0, DM hand example);
SPEC_DERIVATIVES_LAB §3.10 (rolling one-step forecasts, QLIKE, DM); SPEC_heston_pq_box_rates §3.6, §5, §6 A7;
catalog GV.C21, GV.C23, HP.C11, VS VRP card (VS.C15 tie-in); plan §1.5, §4 Phase 6, §5.3; conventions §1 (total
variance), §7; ERRATA GV-15, HP-21, GV-23 … GV-26 (§0.4).
Needs G1a (HAC, `long_run_cov`, `nw_lags`) and G4a; integration tests with real models after G4.

### 6.1 `evaluation.py` API
```python
def qlike(proxy, forecast, *, form="patton")        # R1; "patton": h/f + ln f; "normalized": h/f - ln(h/f) - 1 (NaN at h = 0)
def mse(proxy, forecast)                             # R1; (h - f)^2
def parkinson_variance(high, low)                    # R1; (ln H/L)^2 / (4 ln 2); [X] proxy (biased low under discrete monitoring)
def mincer_zarnowitz(proxy, forecast, *, form="gls", lags=None, h=1, forecast_label="P-forecast:unknown") -> MZResult
#   "ols": proxy = a + b f + u;  "gls": proxy/f = a (1/f) + b + u;  HAC lags max(nw_lags(n), h - 1) (overlap = h);
#   Wald of (a, b) = (0, 1) ~ chi2_2
@dataclass(frozen=True, kw_only=True, eq=False)
class MZResult:
    form: str; a: float; b: float; se: np.ndarray; cov: np.ndarray; wald: float; pvalue: float
    lags: int; nobs: int; measures: Mapping[str, tuple[str, ...]]; units: Mapping[str, str]; diagnostics: Mapping[str, Any]
def diebold_mariano(loss1, loss2, *, h=1, kernel="uniform", hln=True, dist="t",
                    labels=("P-forecast:model1", "P-forecast:model2")) -> DMResult
#   d = loss1 - loss2; lrv = long_run_cov(d, h - 1, kernel, demean=True).value; DM = mean(d) / sqrt(lrv / n);
#   HLN: DM * sqrt((n + 1 - 2h + h(h-1)/n) / n); p two-sided from t_{n-1} ("t") or N(0,1) ("normal");
#   uniform lrv <= 0 -> Bartlett with lag max(h - 1, nw_lags(n)), diagnostics fallback = True
@dataclass(frozen=True, kw_only=True, eq=False)
class DMResult:
    stat: float; stat_hln: float; pvalue: float; lrv: float; mean_diff: float
    kernel: str; lags: int; hln: bool; dist: str; fallback: bool; n: int; h: int
    measures: Mapping[str, tuple[str, ...]]; units: Mapping[str, str]; diagnostics: Mapping[str, Any]

def rolling_origin(forecasters, *, returns=None, rv=None, horizon, window=1000, min_train=None, step=1,
                   refit_every=20, first_origin=None, last_origin=None, lookahead=None) -> RollingForecasts
def evaluate(forecasters, *, returns=None, rv=None, proxy="rv", horizons=(1,), window=1000, min_train=None,
             step=1, refit_every=20, first_origin=None, lookahead=None) -> EvaluationResult
class PathForecaster:                                 # Forecaster returning a supplied table: variance_table[t, h-1] is the
    def __init__(self, variance_table, *, forecaster_id="path"): ...   #   forecast of sigma^2_{t+h} made at origin t (series index)
```
Rules (VF7). `forecasters`: mapping id → Forecaster (the id must equal `forecaster_id`). Data: a `ReturnSeries` and/or
an `RVSeries` aligned by date (identical dates required when both are given; ValueError naming `rv` otherwise);
`proxy` ∈ {"rv", "squared_returns"} (an `RVSeries` built by the caller, e.g. estimator `"parkinson"`, is also an "rv").
Index t is the position in the series; origin t uses data[0..t]. `window`: int W (slice [t − W + 1, t]) or
`"expanding"` ([0, t]; requires `min_train`); a forecaster may override with its own `window` attribute (`getattr(f,
"window", None)`; roughvol's `RFSVForecaster` uses `"expanding"` and truncates to K itself). Origins: `first_origin`
(default W − 1 or `min_train` − 1), then every `step`, while t + max(horizons) ≤ n − 1 (all horizons share origins).
Refit when the origin ordinal i satisfies i mod `refit_every` == 0 (anchored to the first origin); a forecaster's own
`refit_every` attribute overrides the evaluator's (VF7). `lookahead`: None (point-in-time), `"full_sample"` /
`"paper"` (each forecaster is first called with `refit=True` on the **expanding** window [0, n − 1], then at every
origin with `refit=False`). `point_in_time = (lookahead is None) and all(ForecastResult.point_in_time)`, with
per-model flags in diagnostics (VF7). Dates: `session_dates` (VF12) on every input series before slicing; when both
series are given their session dates must be identical. Target TV_proxy(t, H) = Σ_{s=t+1}^{t+H} proxy_s; forecast
TV = `ForecastResult.total_at(H)`; targets and proxy inherit the input series label. Failure and mask policy as
VF7 (a)–(d): a forecaster that raises stops the evaluation (the exception propagates with the origin in its note);
f ≤ 0 → NaN `nonpositive_forecast`; NaN forecasts are kept and counted; summary rows use each model's finite rows, DM
the pairwise finite mask, MZ each model's finite rows, with counts (`n`, `n_nan`, `n_pairwise`) in diagnostics.
```python
@dataclass(frozen=True, kw_only=True, eq=False)
class RollingForecasts:
    origins: np.ndarray; origin_dates: np.ndarray | None; horizon: int
    variance: Mapping[str, np.ndarray]; total: Mapping[str, np.ndarray]      # (m, H) per model
    log_variance: Mapping[str, np.ndarray | None]                             # (m, H) or None per model
    refit_log: Mapping[str, tuple[int, ...]]                                  # origin ordinals refitted per model
    point_in_time: bool; lookahead: str | None
    measures: Mapping[str, tuple[str, ...]]; units: Mapping[str, str]; diagnostics: Mapping[str, Any]
@dataclass(frozen=True, kw_only=True, eq=False)
class SummaryRow:
    model_id: str; horizon: int; n: int
    qlike_patton: float; qlike_normalized: float; n_qlike_excluded: int; mse: float
    mz_ols: MZResult; mz_gls: MZResult
@dataclass(frozen=True, kw_only=True, eq=False)
class DMMatrix:
    models: tuple[str, ...]; h: int; stat_hln: np.ndarray; pvalue: np.ndarray   # (m, m); diagonal NaN
@dataclass(frozen=True, kw_only=True, eq=False)
class EvaluationResult:
    horizons: tuple[int, ...]; origins: np.ndarray; origin_dates: np.ndarray | None
    forecast_tv: Mapping[str, Mapping[int, np.ndarray]]; target_tv: Mapping[int, np.ndarray]
    loss: Mapping[str, Mapping[int, Mapping[str, np.ndarray]]]   # loss[model][H]["patton" | "normalized" | "mse"]
    summary: tuple[SummaryRow, ...]; dm: Mapping[int, DMMatrix]; refit_log: Mapping[str, tuple[int, ...]]
    point_in_time: bool; lookahead: str | None; proxy: str
    measures: Mapping[str, tuple[str, ...]]; units: Mapping[str, str]; diagnostics: Mapping[str, Any]
    # method summary_table() -> str: the V7 evaluation table (printed; no figure in P6)
```

### 6.2 `bridge.py`, `providers.py`, `vrp.py` API
```python
def forecast_value(S, K, T, r, forecast, q=0.0, right="call", *, sessions=None, asof=None, expiry=None,
                   holidays=(), weekmask="1111100", greeks=False, order=1) -> PricingResult
#   forecast (a ForecastResult) sits in sigma's slot. T: ACT/365F years, scalar > 0 (T = 0 -> payoff). Exactly one of
#   sessions=n or (asof, expiry) (session dates; then |T - year_fraction(asof, expiry)| <= 1/DAYS_PER_YEAR or ValueError
#   naming T). n > forecast H raises naming sessions; n = 0 with T > 0 -> sigma_BS = 0 (forward-moneyness limit) with flag
#   no_sessions. sigma_BS = total_variance_match(TV(n), tau=T); price = greeks.bsm.price(S, K, T, r, sigma_BS, q, right,
#   greeks, order=order), relabelled in a NEW PricingResult: measure forecast.measure, model_id
#   "black_scholes:forecast_bridge"; diagnostics sigma_bs, total_variance, n_sessions, T_cal, forecast_model_id,
#   greeks_note "sticky-sigma at sigma_BS; theta is not forecast-consistent". R1 over S, K, r, q.
#   Recorded deviation (§12 (20)): the frozen functional signature's sigma slot holds a ForecastResult here, because
#   sigma is derived from the forecast and n; numerical_greeks never drives this function.

@dataclass(frozen=True, kw_only=True)
class ConstantVarianceProvider:                     # stub provider: per-session variance v, every horizon; origin = asof
    var_per_session: float; provider_id: str = "constant"
class ArrayProvider:                                # asof session dates x per-session paths or totals (CSV / SQL loaders data-gated)
    def __init__(self, asof_dates, values, *, kind="per_session", provider_id): ...
#   values (n_rows, H); kind "per_session" (path v_1..v_H) or "total" (CUMULATIVE totals TV(1)..TV(H), non-decreasing);
#   forecast(asof, n): the latest row with row date <= asof is the origin (VF12; may be < asof), horizons from it;
#   no row <= asof raises naming asof; n > H raises naming horizon_sessions
class ModelProvider:                                # point-in-time forecasts from a Forecaster on data dated <= asof
    def __init__(self, forecaster, *, returns=None, rv=None, window=1000, refit_every=20, provider_id=None,
                 lookahead=None): ...
#   series dates -> session_dates (VF12); origin t = index of the last session <= asof; refit anchors are the indices
#   a = W - 1 + floor((t - W + 1) / refit_every) * refit_every (the first eligible origin, as the evaluator); the
#   parameters at anchor a are the fit on [a - W + 1, a] (cached per anchor), so results do not depend on the order of
#   calls; a non-converged anchor fit falls back to the previous anchor's converged fit (NaN + "no_converged_fit" if
#   none); the forecast at t uses those parameters on the window [t - W + 1, t]; t < W - 1 raises naming asof; an
#   intraday asof raises (session_date)

def vrp_term_structure(mfiv, provider, *, asof, expiries, mfiv_asof, holidays=(), weekmask="1111100",
                       settlement="pm", max_stale_sessions=3, bs_atm_iv=None) -> VRPResult
#   mfiv: MFIVTermStructure (tau from it) or a sequence of MFIVResult (T from each); expiries: session dates, one per tau
#   checks (ValueError, before any provider call):
#     - |tau_e - year_fraction(asof, expiry_e)| > 1/DAYS_PER_YEAR for any e raises naming expiries (and the offending
#       ones). An instant-based tau measured to a settlement time passes within one calendar day. A misordered or
#       shifted expiries list cannot pair n_e with the wrong tau_e.
#     - mfiv_asof (required, keyword-only: the as-of instant or date of the chain snapshot the MFIV came from;
#       MFIVTermStructure carries none): session_date(mfiv_asof) != asof raises naming mfiv_asof. A stale strip is never
#       paired with a fresh forecast.
#   settlement: "pm" -> n_e = busdays_between(asof, expiry_e, holidays, inclusive="end"); "am" (e.g. SPX standard,
#     settled on the expiry morning) -> n_e - 1 (the expiry-day close-to-close session is excluded; recorded)
#   TV_e = expected_total_variance rule (VF12; stale origin handled, max_stale_sessions); every TV_e from one provider
#   forecast with horizon g + max n_e
#   mfiv_total = mfiv * tau; vrp_total = mfiv * tau - TV; vrp = mfiv - TV / tau (same tau on both legs, HP-21, GV-15);
#   forecast_annualized = TV / tau; vrp_vol_points = VOL_POINTS * (sqrt(mfiv) - sqrt(TV / tau));
#   bs_atm_iv (optional "traded" ATM IVs) -> bs_atm_iv2 and vrp_bs = iv^2 - TV/tau as a labelled diagnostic
def vrp_constant_maturity(mfiv_term, provider, *, asof, mfiv_asof, days=30, holidays=(), weekmask="1111100",
                          settlement="pm") -> VRPResult   # [X]
#   implied leg measures.interpolate_total_variance(term, days / DAYS_PER_YEAR) (raises outside the term range);
#   n = sessions in (asof, asof + days] (calendar end date asof + days)
def vrp_rows(asof_dates, mfiv_terms, provider, *, expiries_by_asof, mfiv_asof_by_asof, holidays=(),
             weekmask="1111100", settlement="pm") -> VRPRows   # [X] HP.C11 monitor rows (pure; persistence deferred)
#   one vrp_term_structure per asof (each only with data <= that asof through the provider); flattened rows
@dataclass(frozen=True, kw_only=True, eq=False)
class VRPRows:                                      # one row per (asof, expiry)
    asof; expiry; tau; n_sessions; mfiv; p_forecast_total; vrp; vrp_vol_points; status   # (m,) each
    provider_id: str; forecast_model_id: str
    measures: Mapping[str, tuple[str, ...]]; units: Mapping[str, str]; diagnostics: Mapping[str, Any]
@dataclass(frozen=True, kw_only=True, eq=False)
class VRPResult:
    asof: Any; expiry: np.ndarray; tau: np.ndarray; n_sessions: np.ndarray
    mfiv: np.ndarray; mfiv_total: np.ndarray; forecast_total: np.ndarray; forecast_annualized: np.ndarray
    vrp: np.ndarray; vrp_total: np.ndarray; vrp_vol_points: np.ndarray; bs_atm_iv2: np.ndarray | None
    status: np.ndarray                              # "ok" | "mfiv_<code>" (values NaN) | "no_sessions" (TV 0, flagged)
    provider_id: str; forecast_model_id: str; mfiv_label: str
    measures: Mapping[str, tuple[str, ...]]; units: Mapping[str, str]; diagnostics: Mapping[str, Any]
```
The legacy `measures.variance_risk_premium` is not called and not changed. SQL persistence (`vrp_series`) and the
nightly batch are application layer (§14). `ex_post_vrp` (realized leg) is optional and not in the binding API (§14).

### 6.2b Representative output: `notebooks/volforecast_lab.py` [N] (B5, wave 3, after G1b, G2 and G5)
A seeded, synthetic, text-only runner (no figure in P6; G1 / V1–V4 rendering is P8). It prints and writes
`docs/figures/volforecast/volforecast_lab.txt` (to `$DLAB_FIGURE_DIR` while iterating):
- the pre-fit ladder on simulated GARCH(1,1) returns;
- the `spec_search` BIC table with `bic_pct` (and the heatmap plot-data array, p × q);
- the fitted GARCH / GJR / EWMA parameters with SEs;
- the forecast term structure;
- the V7 evaluation table (`EvaluationResult.summary_table()`);
- the bridge σ_BS table across the GV-23 calendars;
- a VRP term structure on `data.synthetic.bs_chain` through a `ModelProvider`.

The header states that the MASTER BIC heatmap is on ×100 simple returns while dlab fits decimal log returns (compare
through `bic_pct`). Test `viz/test_volforecast_notebook.py` (B5) runs it in a temporary directory within the non-slow
budget (reduced sizes behind an environment switch) and checks that every section header is printed. For
econometrics, surfaces and the QuoteLadder the representative outputs are the tests' asserted and reported values:
Helvia magnitudes (§9.3 G2–G4), ladder vs exact skew plug (§10.4 G11), the MacKinnon / ADF tables (§3.2).

### 6.3 Acceptance (tests/volforecast/: test_losses.py, test_mincer_zarnowitz.py, test_diebold_mariano.py, test_proxies.py, test_rolling_origin.py, test_evaluate.py, test_evaluate_pit.py, test_volforecast_pit.py (§5.4 row), test_bridge.py, test_providers.py, test_vrp.py; viz/test_volforecast_notebook.py)

| test | golden / check | tolerance |
|---|---|---|
| G-QLIKE (proxy [1, 2, .5, 3]e-4; f1 [1.2, 1.5, .8, 2.0]e-4; f2 [.9, 2.5, .4, 2.6]e-4) | normalized means 0.062711168037 / 0.016623976415; Patton vs normalized differentials equal (measured 8.9e-16); MSE 3.45e-9 / 1.075e-9; QLIKE(x, x) normalized = 0; proxy 0 → normalized NaN + diagnostic, Patton = ln f = −9.210340371976 at f 1e-4; f ≤ 0 raises | rtol 1e-12 (differentials atol 1e-14) |
| G-MZ (n 10: fc [1, 1.2, .8, 1.5, 1.1, .9, 1.3, 1, 1.4, .7]e-4, proxy [.8, 1.6, .5, 2.1, .9, 1.2, 1.1, .6, 1.9, .4]e-4; form "ols") | a −1.057471264368e-4, b 1.988505747126; L 0: SE [2.960357708889e-5, 0.268100584758], Wald 13.6125530113 (p .001107); L 2: SE [2.783812091401e-5, 0.273547432776], Wald 14.8979610630 (p .000582); form "gls" vs `_p6_oracle` | rtol 1e-12 |
| MZ size (`slow`) | true GARCH variance as forecast, squared-return proxy, n 10000, 400 reps: GLS rejection within 3 se of 0.05 (measured 0.052); the levels oversize is documented, not asserted (GV-26) | 3 se |
| G-DM (n 12; L1 = 1 + 0.3 sin 1.7t + 0.05t, L2 = 1 + 0.25 cos 1.1t) | h 1: lrv 0.083616183755, DM 4.075700367858, HLN 3.902186015280 (p_t11 0.002467); h 2 uniform: lrv 0.117601532444, DM 3.436694511565, HLN 3.003696343489 (p .012000); h 2 Bartlett: 0.100608858100 / 3.715603043240 / 3.247464456698; h 3 uniform: 0.032472872115 / 6.540140356610 / 5.170434936018 (p .000308); h 3 Bartlett: 0.077896862772 / 4.222672852976 / 3.338316007291; a constructed series with uniform lrv ≤ 0 takes the flagged Bartlett fallback | rtol 1e-12 |
| DM size (`slow`; non-slow 1000 reps within 4 se) | MA(4) differential, n 200, 4000 reps: uniform + HLN h 5 within 3 se of 0.05 (measured 0.0550) | 3 se |
| proxies | `parkinson_variance` formula; MC (Brownian-bridge extremes, 20k paths non-slow; 200k `slow`) E[(ln H/L)²] within 3 se of 4 ln 2 = 2.77259 (measured 2.77420, se .00396); `ReturnSeries.squared()` proxy wiring | 3 se |
| rolling engine (VF7) | (a) future-perturbation: replace data after t₀; every forecast, target and loss with origin ≤ t₀ unchanged (atol 1e-15, rtol 0); (b) append: extending the sample leaves earlier origins unchanged; (c) `PathForecaster` with a known table reproduces hand losses (rtol 1e-12); (d) refit ordinals = 0, k, 2k, … from the first origin, and a forecaster with its own `refit_every = 1` is refitted at every origin; (e) a forecaster never receives data after the origin (a spy forecaster records `window.dates[-1]`); (f) `lookahead="full_sample"` → `point_in_time=False` and one initial refit whose window is [0, n − 1] (spy); (g) `lookahead=None` with a forecaster whose results carry `point_in_time=False` → evaluation `point_in_time=False` and the per-model flag recorded; (h) series stamped 21:00Z: the forecast at origin date d uses d's return (spy) | exact / atol 1e-15 |
| NaN and failure policy | a `PathForecaster` with NaN cells and one 0.0 cell: the 0.0 becomes NaN `nonpositive_forecast`; summary n / n_nan per model, DM on the pairwise finite mask (`n_pairwise` recorded) equal a hand computation on the masked rows; a raising spy forecaster stops the evaluation with the origin in the exception note | rtol 1e-12 / exact |
| evaluator vs oracle | on `_p6_oracle`-simulated GARCH(1,1) data (n 3000, W 1000, `ParamForecaster` true params vs `EWMAForecaster`, no refit): per-origin losses equal `_p6_oracle.rolling_eval` (rtol 1e-12); sanity DM_HLN < 0 with p < 0.05 at H 1 and 5 (reader measured −2.924 / −2.966, means −9.103161 vs −9.087214 at H 1) | rtol 1e-12; sign |
| bridge (GV-15, GV-23) | σ_BS²·T_cal = TV exactly (rtol 1e-15); constant per-session 0.18²/252: σ_BS 0.185511 (n 22, T 30/365), 0.181246 (n 21), 0.125071 (n 1, T 3/365), 0.153181 (n 1, T 2/365), 0.216630 (n 1, T 1/365), 0.179643 (n 251, T 1); the per-session path and √(A·v) are flat in n, σ_BS is not; ATM call S = K = 100, r 4%, q 1%: matched 2.242453 (n 22), 0.464696 (Fri → Mon), 2.193841 (n 21); GARCH (1e-6, .08, .90), σ²_{t+1} = 2σ̄²: n 21, T 30/365 TV 1.9143604692e-3, σ_BS 0.1526151556; n 63, T 91/365 0.1409036825; n 252, T 1 0.1228194675; label `P-forecast:<id>`; n > H raises; `exposure.PricerSpec` refuses the label (existing behaviour, asserted) | rtol 1e-9 (6-dp goldens atol 5e-7) |
| providers | `ConstantVarianceProvider` returns n·v for every n; `ArrayProvider` round trip for both kinds, plus a stale row (asof after the last row) handled by the VF12 gap rule; **`ModelProvider` (GARCH(1,1), W 500, k 20) at asof index t**: anchor a = W − 1 + ⌊(t − W + 1)/k⌋·k; the expected value is `garch.forecast_with_params(returns[t − W + 1 .. t], spec, garch.fit(returns[a − W + 1 .. a]).params, n)`. Assert it at an anchor date (t = a) and at a date between anchors (t = a + 7), rtol 1e-14. Plus future-perturbation, append and call-order invariance (asof sequence forward vs reversed vs shuffled: identical); intraday asof raises; a 21:00Z-stamped `ReturnSeries`: the forecast at asof d uses d's return | as stated |
| G-VRP (MFIV 0.04, constant 0.18²/252) | n 21, T 30/365: VRP_total 5.87671233e-4, VRP 0.00715000, vol points 1.875431; n 22: 0.00558571, 1.448912; Fri → Mon: 0.02435714, 7.492859; every numeric field has a `measures` entry (HP.C11 "no row without a measure tag"); mfiv label "Q-model:bs_flat_edge" passes through when extrapolated | rtol 1e-9 |
| VRP end-to-end | `data.synthetic.bs_chain` flat 20%, S 100, T 30/365, r 4%, q 1%, K ∈ [50, 200] at dK 1 / .5 / .25: the implied leg equals `_p5_oracle.strip` (0.0402036511 / 0.0400508225 / 0.0400126143; O(dK²), VS-14 / HP-20) and vrp = strip − TV/τ (rtol 1e-12); a MFIV expiry with status ≠ "ok" gives NaN plus `mfiv_<code>` | rtol 1e-10 |
| VRP point-in-time | `ModelProvider` inside `vrp_term_structure`: perturbing returns after asof leaves the result unchanged, and appending data after asof leaves it unchanged (atol 1e-15) | exact |
| VRP input checks | expiries shifted by one listed expiry (pairing n_e with the wrong τ_e) raise naming `expiries`; `mfiv_asof` one session before `asof` raises naming `mfiv_asof`; `settlement="am"` gives n_e − 1 sessions and the matching TV (constant provider: (n_e − 1)·v), recorded; a provider with a stale origin (g = 1) gives TV = total_at(g + n) − total_at(g) with the flag | exact / rtol 1e-15 |
| `vrp_constant_maturity` [X] | on the dK 0.25 synthetic strip term (two expiries bracketing 30 days), the implied leg equals `measures.interpolate_total_variance(term, 30/365)` (wiring, rtol 1e-15); n = sessions in (asof, asof + 30 calendar days]; a target outside the term range raises | exact |
| `vrp_rows` [X] (HP.C11) | three asof dates with a `ModelProvider`: one row per (asof, expiry); each row equals `vrp_term_structure` at that asof; perturbing data after asof k leaves rows ≤ asof k unchanged; every numeric column has a `measures` entry ("no row without a measure tag") | exact / atol 1e-15 |

---

## 7. `dlab.roughvol` simulation and estimation — fbm, rfsv, scaling, bias, adapters (B6; gate G6)
Sources: SPEC_ROUGH_VOLATILITY §3.0–§3.4, §3.8, §3.10, §5.1–§5.6, §6.1–§6.4, §7.1–§7.3, §8 Phases 1–2, §9.1; catalog RV.C01,
RV.C02, RV.C03, RV.C08, RV.C09, RV.C12; plan §4 Phase 6 ("bias closed loop with steps_per_day > 1, documented RV-noise
bias"); ERRATA RV-01 … RV-04, RV-09, RV-10, RV-12 … RV-14, RV-17 … RV-19, RV-22, RV-23, RV-24, RV-27 (§0.4).
`fbm`, `rfsv`, `bias`, `adapters` can start at G0-rough; `scaling` and `split_sample_H` need G1a (OLS with intercept
SEs and R²).

### 7.1 API
```python
# fbm.py
CHOLESKY_MAX_N = 5000
def fbm_cov(t, s, H)                                  # R1: ½(t^{2H} + s^{2H} - |t - s|^{2H}); t, s >= 0; H in (0, 1)
def fgn_autocov(k, H, h=1.0)                          # R1: h^{2H} ½(|k+1|^{2H} - 2|k|^{2H} + |k-1|^{2H})
def simulate_fgn(n, H, *, n_paths=1, h=1.0, method="davies_harte", fallback=None, seed=DEFAULT_SEED,
                 measure="P") -> FGNPaths
#   Wood-Chan embedding m = 2n: c = [g0..gn, g_{n-1}..g1], lam = Re FFT(c); z = fgn_rng.standard_normal((n_paths, 2, m));
#   x = Re FFT(sqrt(lam/m)(z0 + i z1))[:, :n] * h^H. lam_min < -1e-10 lam_max raises unless fallback="cholesky"
#   (Toeplitz, escalating recorded jitter, n <= CHOLESKY_MAX_N); tiny negatives are clipped and recorded
@dataclass(frozen=True, kw_only=True, eq=False)
class FGNPaths:
    increments: np.ndarray; levels: np.ndarray; times: np.ndarray     # (n_paths, n), (n_paths, n+1) with levels[:, 0] = 0, (n+1,)
    H: float; h: float; method: str; measure: str; units: Mapping[str, str]; diagnostics: Mapping[str, Any]  # seed, seed_drawn, min_eig, m, n_clipped, jitter

# rfsv.py
def simulate_rfsv(n_days, *, H, nu, alpha, m, X0=None, steps_per_day=1, n_paths=1, S0=None, mu=None, rho=None,
                  seed=DEFAULT_SEED, measure="P") -> RFSVPaths
#   X_{n+1} = (1 - alpha dt) X_n + nu dW^H_n + alpha dt m, dt = 1/steps_per_day, exact fGn at spacing dt, via lfilter;
#   sigma = exp(X); X0 default m; alpha >= 0 (alpha = 0 is exact fBM); optional price
#   P_{n+1} = P_n (1 + mu dt + sigma_n sqrt(dt) U_n), U from price_rng (independent of the fGn stream); S0 without mu
#   raises naming mu; rho must be None (leverage deferred)
@dataclass(frozen=True, kw_only=True, eq=False)
class RFSVPaths:
    times: np.ndarray; log_sigma: np.ndarray; sigma: np.ndarray; prices: np.ndarray | None   # times in sessions
    steps_per_day: int; H: float; nu: float; alpha: float; m: float
    measure: str; units: Mapping[str, str]; diagnostics: Mapping[str, Any]
def daily_proxy(paths, *, kind="full", k=None) -> DailyProxy
#   kind "point" (end-of-day sigma^2, delta 0), "last_k" (mean sigma^2 over the last k steps, delta = k/steps_per_day),
#   "full" (mean over the day's steps, delta 1); estimator tags "rfsv_point" / "rfsv_last_<k>" / "rfsv_full_day"
@dataclass(frozen=True, kw_only=True, eq=False)
class DailyProxy:
    values: np.ndarray; delta: float; kind: str; estimator: str        # (n_paths, n_days) daily unannualized variance
    measure: str; units: Mapping[str, str]; diagnostics: Mapping[str, Any]
    # method to_rvseries(path=0, dates=None) -> RVSeries (dates default: business days from 2000-01-03 via numpy.busday_offset)
def fou_variance(*, H, nu, alpha)                     # R1: ½ nu^2 Gamma(2H+1) alpha^{-2H}
def fou_autocov(lag, *, H, nu, alpha, return_info=False)    # R1 spectral (RF4); Delta = 0 -> fou_variance
def fou_autocov_closed_form(lag, *, H, nu, alpha)    # H > ½ only (ValueError otherwise); exponent u^{2H-2} (RV-02)
def m2_model(lag, *, H, nu, alpha, return_info=False)       # 2 (Var - Cov)

# scaling.py
DEFAULT_Q_GRID = (0.5, 1.0, 1.5, 2.0, 3.0); DEFAULT_DELTAS = tuple(range(1, 31))
def K_q(q)                                            # R1: 2^{q/2} Gamma((q+1)/2) / sqrt(pi)
def m_q_delta(log_sigma, *, q_grid=DEFAULT_Q_GRID, deltas=DEFAULT_DELTAS, method="offset") -> np.ndarray   # (Q, D)
#   "offset" (paper-literal): for each Delta and offset j < Delta, mean |diff(x[j::Delta])|^q, averaged over offsets;
#   "overlap": mean |x[t+Delta] - x[t]|^q
def fit_scaling(x, *, input_scale=None, q_grid=DEFAULT_Q_GRID, deltas=DEFAULT_DELTAS, method="offset",
                estimator=None, proxy_window_days=None, steps_per_day=None, se_method="ols", n_sims=100,
                seed=DEFAULT_SEED) -> ScalingFit
#   x: RVSeries (input_scale "log_rv", estimator from the series) or an array (input_scale required: "log_sigma" | "log_rv");
#   per q OLS of log m on log Delta (econometrics.regression.ols): zeta_q, b_q, SEs, R^2; H = zeta_2 / 2;
#   nu = exp(b_2 / 2) on log sigma (log_rv input: nu = ½ exp(b_2 / 2), intercepts shift by q log 2; RV-12);
#   T < 10 max(deltas) raises (RF14); R^2 < 0.95 warns (RV-27); H outside (0.02, 0.45) -> forecast_ok False
def split_sample_H(x, *, n_splits=2, input_scale=None, **fit_kwargs) -> Mapping[str, Any]   # [X] spec §6.3 / Table B.2
#   analogue: fit_scaling on each of n_splits contiguous blocks (each must satisfy RF14) and on the whole; returns
#   {"H": (n_splits,), "nu": (n_splits,), "H_full", "nu_full", "block_bounds", "measure": "P", "units"}; synthetic in P6
@dataclass(frozen=True, kw_only=True, eq=False)
class ScalingFit:
    H: float; nu: float; nu_scale: str                # nu reported on "log_sigma"
    zeta; intercept; zeta_se; intercept_se; r2       # (Q,)
    se_kind: str; H_se: float | None                 # "ols_descriptive" | "simulation" (RV-23)
    q_grid; deltas; m                                 # (Q,), (D,), (Q, D)
    monofractal: Mapping[str, float]                  # slope_through_origin, zeta_over_q_spread
    forecast_ok: bool; bias_context: Mapping[str, float]   # bias.bias_context on the grid actually used
    n: int; input_scale: str; estimator: str | None; proxy_window_days: float | None; steps_per_day: int | None
    measure: str; units: Mapping[str, str]; diagnostics: Mapping[str, Any]

# bias.py
def f_theta(theta, H)                                 # R1: [(1+θ)^a - 2 - 2θ^a + |1-θ|^a] / ((2H+1)(2H+2) θ^2), a = 2H+2;
                                                      #   θ < 1e-2 by the exact series 2 Σ_k C(a, 2k) θ^{2k} - 2θ^a (RV-18)
def m_delta(lag, *, window, H, alpha)                 # R1: alpha^2 lag^{2H} f(window / lag)
def table_c1(*, H=0.14, alpha=0.3, windows=(0.0, 1/24, 1/3), deltas=tuple(range(1, 101))) -> TableC1
def bias_context(*, window, deltas, H, alpha=1.0) -> Mapping[str, float]   # H_hat - H and alpha_hat implied on the grid
def rv_noise_bias(M, *, H, nu, deltas=DEFAULT_DELTAS) -> Mapping[str, float]   # [X] log RV = log IV + eps, eps = log(chi2_M / M):
                                                      #   Var eps = psi'(M/2), E eps = psi(M/2) - log(M/2); m(2, Delta) = nu^2 Delta^{2H} + psi'(M/2)/2

# adapters.py
def prepare_rv(rv, *, dates=None, estimator=None, zero_policy="drop", nan_policy="raise", proxy_window_days=None,
               holidays=()) -> PreparedRV
@dataclass(frozen=True, kw_only=True, eq=False)
class PreparedRV:
    dates; rv; sigma; log_sigma; log_rv                # (n,) after drops; sigma = sqrt(RV), log_sigma = ½ log RV
    estimator: str; proxy_window_days: float | None
    n_dropped: int; dropped_dates: np.ndarray; n_gap_sessions: int     # gaps via busdays_between with the holiday list
    measure: str; units: Mapping[str, str]; diagnostics: Mapping[str, Any]
```
E10 split quadrature (RF4): Cov(Δ) = 2K∫_0^∞ cos(Δx) x^{1−2H}/(α² + x²) dx, K = ν²Γ(2H + 1) sin(πH)/(2π); ε = min(1, 1/Δ);
`scipy.integrate.quad(g, 0, ε, weight="alg", wvar=(1 − 2H, 0))` with g(x) = cos(Δx)/(α² + x²) on [0, ε], QAWO
`quad(h, ε, 1, weight="cos", wvar=Δ)` and QAWF `quad(h, 1, inf, weight="cos", wvar=Δ)` with h(x) = x^{1−2H}/(α² + x²);
`epsabs` ≤ 1e-12·Var; any `IntegrationWarning` → NaN and `info["integration_warning"]`.

### 7.2 Acceptance (tests/roughvol/: test_fbm.py, test_fbm_mc.py, test_scaling.py, test_scaling_closed_loop.py, test_rfsv_sim.py, test_fou_autocov.py, test_bias.py, test_bias_closed_loop.py, test_adapters.py, test_roughvol_input_policy.py)

| test | golden / check | tolerance |
|---|---|---|
| G01 K_q | q .5 / 1 / 1.5 / 2 / 3: 0.822178958662 / 0.797884560803 / 0.860039987325 / 1.000000000000 / 1.595769121606 | rtol 1e-12 |
| G02 fGn | γ(0..5) at H .14: 1, −0.3929025578, −0.0341086950, −0.0159403279, −0.0095228624, −0.0064285503; E15 double difference = γ(2); ρ(1) at H .10 / .14 / .30 / .53 = −0.425650822501 / −0.392902557802 / −0.242141716745 / +0.042465760841; H = .5 gives δ_{k0} | atol 1e-14 |
| G03 DH eigenvalues | λ_min > 0 for H ∈ {.02, .05, .1, .14, .3, .45, .53, .7, .95} at n ∈ {100, 4096}; n 4096 values H .02 1.362e-5, .14 7.019e-4, .30 2.154e-2; n 84000 at H .02 7.495e-7, .14 7.974e-5 (`slow` if > 5 s) | > 0; rel 1e-6 |
| G04 DH sampling (MC) | autocov lags 0..3 over 400 paths × 2000 vs γ(k) within z_B(4, .01); ρ̂(1) at n 2e5 within 4·SE of −0.39290; Cholesky vs DH covariance entries (n ≤ 2000) within z·√(2/n_paths); batch split bit-identical (`n_paths` 4 vs 2 + 2 from the same seed: first rows equal); n = 1 gives N(0, h^{2H}); injected non-PSD autocov raises without fallback and routes to Cholesky with it | Bonferroni / exact |
| G06 offset vs overlap | gap ≤ 0.5·Δ/T; ≤ 4.4e-16 when Δ divides T; a hand-computed micro-fixture | as stated |
| scaling exact input | exact power-law m gives ζ_q = qH, b_q = log(K_q ν^q), R² = 1; log RV input = 2·log σ gives identical slopes and ν̂ after the ½ factor | 1e-12 |
| G05 closed loop (DH fBM, ν .3, T 3500) | per seed |err| ≤ 0.04 / 0.05 / 0.07 at H .10 / .14 / .30; 20-seed |mean err| ≤ 0.008 / 0.010 / 0.014 (`slow`; non-slow: 3 seeds per H, per-seed bound); ζ_q non-decreasing in q; 100-seed spread report `slow` (sd 0.0087 / 0.0107 / 0.0159 at 400 seeds) | as stated |
| G07 E1 intercept | 100-seed mean of m(q, 1)/(K_q ν^q) at H .14 within 1 ± 0.01 (`slow`) | MC |
| RV-23 simulation SE | 50 sims at H .14, T 3500: bootstrap SE in [0.007, 0.015] (`slow`) | MC |
| G15 E10 (ν .3) | H .53, α .5: Var 0.0963427510, Cov at Δ 1/5/20/100 = 0.06183205 / 0.01062673 / 0.00070407 / 0.00015102 = the corrected closed form; H .7, α .3: 0.30159460 / 0.26977025 / 0.15131756 / 0.04851510 / 0.01768585 (Δ 0/1/5/20/100); negatives (H .14, α .5, Δ 5) −0.00149098, (.14, .05, 100) −0.00148693, (.30, .2, 20) −0.00357571; Var closed form 0.04921415 / 0.09377563 / 0.10560793; a unit test pins that the printed u^{2−2H} form (0.051084 at Δ 0) is NOT what the library computes | atol 1e-9·Var |
| G16 E8 limit | (Var − Cov)/(½ν²Δ^{2H}) at H .14: α 1e-3 0.99999723 / 0.99995893 / 0.99959837, α 1e-4 0.99999994 / 0.99999914 / 0.99999111 (Δ 1/5/20) | atol 1e-6 |
| G17/G18 large lag (RV-13 clarification, RV-24) | two-term CKM asymptote ratio within 1e-4 for αΔ ∈ [50, 2500] at H ∈ {.02, .14, .30, .53, .95}; H .14, α .5, Δ 5000 → ≈ −1.5759e-8 (not +5.8e-6); positivity asserted only for H > ½ | rel 1e-4 |
| G19 Fig 3.4 data | FSV (H .53, α .5, ν .3) m2 at Δ 1/2/5/10/30/100 = 0.069021 / 0.114251 / 0.171432 / 0.188522 / 0.191741 / 0.192383 → 2Var 0.192686 | atol 1e-6 |
| G29 Euler fOU | α = 0 gives X − X0 = νW^H (1e-12); Prop 3.1 sup-distance falls ≈ linearly in α (ratio per decade in [5, 12]; reader 0.470 / 0.0818 / 0.00876 at α 5e-4 / 5e-5 / 5e-6, T 3500); ensemble variance at H .3, α .5, δt .05, t 40, 4000 paths vs the exact discrete-scheme variance 0.061998 within z_B (measured z +0.55; RV-22); step increments variance (1/spd)^{2H}ν²; price stream independent of the fGn stream (changing `mu` leaves `log_sigma` bit-identical) | as stated |
| G20 f(θ) (H .14) | f(1e-4) 0.948014146280 (the naive form is off by 4.8e-9, RV-18); f(1e-6) 0.985681906998; f(1e-2) 0.811249094142; f(1/24) 0.718504767059; f(.1) 0.640177501816; f(1/3) 0.494261447590; f(.5) 0.431209142236; f(1) 0.293578514796 = (2^{2.28} − 4)/(1.28·2.28); f(2) 0.130892983652 | rtol 1e-12 |
| G21 Table C.1 (H .14, α .3, Δ 1..100) | δ 0 0.300000 / 0.140000; 1/24 0.262575 / 0.161181; 1/3 0.229623 / 0.184228; Δ 1..30: 0.258412 / 0.168378 and 0.220730 / 0.202074; δ 1: 0.198145 / 0.211924 (1..100), 0.182910 / 0.248256 (1..30) | atol 1e-6 (library vs oracle 1e-9) |
| G22 bias closed loop (spec Phase 2; `slow`) | lognormal RFSV, H .14, ν .3, m = X0 = −5, α 5e-4, T 3500, steps_per_day 24, 20 seeds: Ĥ bias on Δ 1..30 point in [−0.006, +0.010], 8-hour (δ 1/3) in [0.045, 0.072], full day in [0.090, 0.125] (measured +0.0034 / +0.0583 / +0.1063; RV-10); non-slow: 2 seeds, full-day bias > 0.05 | as stated |
| G23 RV-noise [X] | ψ'(M/2) 0.025973 / 0.006969 / 0.166285 and ψ(M/2) − log(M/2) −0.012875 / −0.003476 / −0.078891 at M 78 / 288 / 13; Ĥ on 1..30 0.129035 / 0.136869 / 0.091143, ν̂ 0.319488 / 0.305334 / 0.410635 (H .14, ν .3); simulation (`slow`): 8h + χ²₇₈ bias +0.0363 vs +0.0583 without noise within 5 SE | 1e-6 closed form |
| adapters | zero RV dropped with count / dates / warning (or raises with `zero_policy="raise"`); NaN raw arrays raise (or drop); duplicate / unsorted dates raise (RVSeries); `n_gap_sessions` with an explicit holiday list; pandas round trip via `data.io.rv_series_from_pandas` (skipif no pandas) | exact |
| input policy | H outside (0, 1) raises in fbm / rfsv; ±inf, bool, None raise naming the argument; T < 10·maxΔ raises in `fit_scaling` | raise |
| `DailyProxy.to_rvseries` | returns an `RVSeries` with estimator equal to the proxy tag, values equal to `values[path]` (rtol 0), default dates = consecutive business days from 2000-01-03 (`numpy.busday_offset`), given dates used as is; label `"P"`; a path index out of range raises naming `path` | exact |
| `split_sample_H` [X] | on one DH fBM path (H .14, ν .3, T 7000, seed via `independent_seeds`), both halves' Ĥ within the per-seed bound of G05 (0.05) and equal `fit_scaling` on each block (wiring, rtol 1e-14); a block shorter than 10·maxΔ raises naming `n_splits` | as stated |
| performance (`performance`) | DH n 84000 ≤ 1 s (measured 51 ms at 1e5); `simulate_rfsv` 3500 × 24 steps ≤ 0.5 s (lfilter 1.1 ms per path); `m_q_delta` T 3500, Δ ≤ 30 ≤ 0.1 s | generous guard |

---

## 8. `dlab.roughvol` forecasting and evaluation — forecast, benchmarks, evaluate, longmemory (B7; gate G7; figures in wave 3)
Sources: SPEC_ROUGH_VOLATILITY §3.5–§3.7, §3.9, §5.3, §6.5–§6.7, §7.2–§7.3, §8 Phase 3 (and the Phase 4 synthetic
figures), §9.1, §10.3–§10.4; catalog RV.C04 … RV.C07, RV.C10, RV.C11; plan §1.5 (roughvol plugs into volforecast),
§4 Phase 6 (betainc buckets, K = 1000 renormalized, target integrated variance over (t, t+Δ]), §5.3, §7; ERRATA RV-01,
RV-05 … RV-08, RV-11, RV-15, RV-16, RV-19 … RV-21, RV-25, RV-26 (§0.4).
Kernel closed forms start at G0-rough. `longmemory` needs G2 (`acf` for `acf_bartlett`) and G1a (OLS for `vt_scan` /
`covariance_structure`). `benchmarks` needs G2 (ACF / Yule-Walker) and G1a (OLS). The fixed-H paths of the forecaster
and provider need G4a; the trailing-H default (`fit_scaling`) needs G6. `evaluate` and the horse race need G5 and
G6.

### 8.1 API
```python
# forecast.py
DEFAULT_K = 1000
HURST_GUARDRAIL = (0.02, 0.45)
def c_H(H)                                            # R1: Gamma(3/2 - H) / (Gamma(H + 1/2) Gamma(2 - 2H)); H in (0, 1/2)
def kernel_weights(H, delta, *, K=DEFAULT_K, n_hist=None, alignment="left") -> KernelWeights
#   w_k = Wc(k/Delta) - Wc((k+1)/Delta), Wc(x) = betainc(1/2 + H, 1/2 - H, 1/(1 + x)), k = 0..K_used - 1,
#   K_used = min(K, n_hist); raw mass W(K_used/Delta) = betainc(1/2 - H, 1/2 + H, x/(1+x)); renormalized to sum 1; cached
#   per (H, Delta, K) with the short-history prefix rule of RF5 (w[:K_used] / cumsum); H >= 1/2 or <= 0 raises (RF2);
#   delta integer >= 1; only alignment "left" in P6
@dataclass(frozen=True, kw_only=True, eq=False)
class KernelWeights:
    weights: np.ndarray; raw_mass: float; K: int; K_used: int; renormalized: bool; short_history: bool
    H: float; delta: int; units: Mapping[str, str]; diagnostics: Mapping[str, Any]
def predict_log_var(log_rv, *, H, delta, K=DEFAULT_K) -> KernelPrediction
#   s_hat_{t+Delta} = sum_k w_k s_{t-k} at every origin t (np.convolve with per-origin renormalization by cumulative mass);
#   NaN in the input raises
def predict_variance(log_rv, *, H, nu_log_sigma, delta, K=DEFAULT_K, correction="paper") -> KernelPrediction
#   E12: exp(s_hat + 2 c(H) nu^2 Delta^{2H}) ("paper"); "discrete" [X]: 2 nu^2 MSE_unit(w, Delta, H); overflow -> NaN + diagnostic
def predict_total_variance(log_rv, *, H, nu_log_sigma, horizon, K=DEFAULT_K, correction="paper") -> tuple[np.ndarray, np.ndarray]
#   at the last origin: path E[sigma^2_{t+j}] = exp(s_hat_{t+j} + v_j / 2), v_j / 2 = 2 c nu^2 j^{2H} ("paper") or
#   2 nu^2 MSE_unit(w_j, j, H) ("discrete"), j = 1..horizon (one kernel per j), and its cumsum: the forecast of the
#   integrated variance over (t, t + horizon] (plan §4 Phase 6 forecast target)
@dataclass(frozen=True, kw_only=True, eq=False)
class KernelPrediction:
    values: np.ndarray; short_history: np.ndarray; raw_mass: np.ndarray     # (n,) aligned to origin index t
    delta: int; H: float; kind: str; measure: str                           # "P-forecast:rfsv"
    units: Mapping[str, str]; diagnostics: Mapping[str, Any]
class RFSVForecaster:                                 # Forecaster on RV windows; forecaster_id "rfsv"; window "expanding"
    def __init__(self, *, H=None, nu=None, params_provenance=None, K=DEFAULT_K, correction="paper",
                 hurst_window=1000, min_hurst_obs=300, refresh_every=20, scaling_deltas=DEFAULT_DELTAS,
                 allow_h_outside_guardrail=False, bias_correction=True): ...
#   RF7: H, nu given together with params_provenance in {"given_ex_ante", "full_sample"} (required; ValueError naming
#   params_provenance otherwise); "full_sample" -> every ForecastResult point_in_time False. None -> trailing
#   fit_scaling on [max(0, a - hurst_window + 1), a] at the absolute anchors a = min_hurst_obs - 1 + j * refresh_every
#   (stateless; ignores the evaluator's refit flag); NaN + code "insufficient_history" before the first anchor; trailing
#   H-hat outside HURST_GUARDRAIL -> NaN + code "h_outside_guardrail" (no raise) unless allow_h_outside_guardrail;
#   a user-supplied H outside the guardrail raises at construction unless allowed. No lookahead argument (the paper
#   look-ahead is backtest's, RF7). Returns ForecastResult(method "kernel", variance path exp(m + v/2) (VF6),
#   log_variance path, diagnostics H, nu, nu_scale, params_provenance, h_anchor, K, raw mass, short_history,
#   correction, variance_rule)
class RFSVProvider:                                   # PForecastProvider over an RVSeries; same parameters as RFSVForecaster
    def __init__(self, rv, *, provider_id="rfsv", lookahead=None, **forecaster_kwargs): ...
#   series dates -> session_dates (VF12); origin = last session <= asof; trailing H on the same absolute anchors
#   (call-order invariant); lookahead "paper" -> whole-series fit_scaling at construction, then
#   RFSVForecaster(H, nu, params_provenance="full_sample") (point_in_time False)

# benchmarks.py
def fit_ar(y, p, *, method="iterated_yw", horizon=1) -> ARFit        # p lags (RV-06); YW via econometrics.timeseries_tests
def forecast_ar(fit, y_hist, horizon) -> np.ndarray                  # (horizon,) path
def fit_har(y, *, convention="paper", horizon=1) -> HARFit           # OLS via econometrics.regression.ols
class ARForecaster:                                   # Forecaster; ids "ar{p}" / "ar{p}-ols" (+ "-var" in variance space)
    def __init__(self, p, *, method="iterated_yw", window=500, space="log", refit_every=None,
                 bias_correction=True): ...           # refit_every attribute overrides the evaluator's (VF7); log space:
                                                      #   variance = exp(m_h + v_h / 2) (VF6); YW condition warning (RF8)
class HARForecaster:                                  # ids "har" / "har-corsi" (+ "-var")
    def __init__(self, *, convention="paper", window=500, space="log", refit_every=None,
                 bias_correction=True): ...           # spec-literal regressors (RF8); direct per-horizon OLS

# evaluate.py
def p_ratio(y_target, y_forecast, *, ybar="whole_sample", y_all=None) -> float
#   P = sum (y_{k+Delta} - y_hat_k)^2 / sum (y_{k+Delta} - y_bar)^2; y_bar "whole_sample" (paper; an evaluation normalizer,
#   labelled) or "expanding" (mean of y up to each origin)
def backtest(rv, *, horizons=(1, 5, 20), window=500, models=None, target="log_var", lookahead=None,
             refit_every=1, first_origin=None, ybar="whole_sample", asset=None, data="synthetic") -> BacktestTable
#   models default {"rfsv": RFSVForecaster(), "ar5", "ar10", "har"}; built on volforecast.evaluation.rolling_origin;
#   refit_every=1: AR / HAR coefficients re-fitted at EVERY origin on the 500-session window (spec §3.7 "Rolling
#   protocol", §6.7 "re-fit for AR/HAR at each step"; a per-origin YW / OLS fit is cheap); passed to rolling_origin and
#   recorded in BacktestTable.refit_every; RFSV's H refresh keeps its own absolute anchors (RF7);
#   lookahead None | "paper": "paper" runs fit_scaling on the whole rv and replaces the "rfsv" model by
#   RFSVForecaster(H=H_hat, nu=nu_hat, params_provenance="full_sample") (spec footnote 14); AR / HAR stay rolling;
#   rolling_origin itself is called with lookahead=None; BacktestTable.lookahead "paper", point_in_time by the VF7 rule;
#   target "log_var" (point log RV at t + Delta vs ForecastResult.log_variance[Delta-1]; a model whose ForecastResult
#   has no log_variance raises ValueError naming the model), "var" (point RV vs variance[Delta-1]) or "total_var"
#   (realized sum_{s=t+1}^{t+Delta} RV_s vs total_at(Delta): the integrated-variance target, plan §4 Phase 6)
@dataclass(frozen=True, kw_only=True, eq=False)
class BacktestTable:
    asset: tuple[str, ...]; horizon: np.ndarray; model_id: tuple[str, ...]; target: tuple[str, ...]
    p: np.ndarray; n_origins: np.ndarray                                   # one entry per row
    ybar: str; window: int; refit_every: int; K: int; H_source: str      # H_source "trailing" | "full_sample" | "given_ex_ante"
    lookahead: str | None; point_in_time: bool; data: str
    measures: Mapping[str, tuple[str, ...]]; units: Mapping[str, str]; diagnostics: Mapping[str, Any]   # seeds, refresh log
    # method table() -> str (Table 5.1 / 5.2 layout)

# longmemory.py
def vt_scan(rv, *, t_max=100) -> VTScan              # V(t) = sample variance (ddof 1) of overlapping t-sums; slope of log V on
                                                      #   log t (OLS); gamma = 2 - slope
def fracdiff_weights(d, n)                            # pi_0 = 1, pi_j = pi_{j-1} (j - 1 - d) / j
def fracdiff(x, d=0.4, *, demean=True) -> np.ndarray  # O(n log n) convolution truncated at the available history (RV-25)
def acf_bartlett(x, nlags) -> ACFBands               # rho from econometrics.timeseries_tests.acf; SE_k = sqrt((1 + 2 sum_{j=1}^{k-1} rho_j^2)/N) (RV-20)
def covariance_structure(log_sigma, *, H, deltas=tuple(range(1, 101))) -> CovStructure
#   E8: empirical autocov regressed on Delta^{2H} (never on log Delta); E9: log E[sigma_{t+Delta} sigma_t] on Delta^{2H}; R^2, slopes
```

### 8.2 Acceptance (tests/roughvol/: test_kernel.py, test_forecast.py, test_rfsv_forecaster.py, test_rfsv_provider.py, test_rolling_h.py, test_benchmarks.py, test_evaluate.py, test_backtest_wiring.py, test_rfsv_evaluator.py, test_horse_race.py, test_longmemory.py)
Goldens printed below are documentation; every test recomputes its expected values with `_p6_oracle` inside the
test (§1.4). Rows G09 / G10 at rel 1e-12 compare the library with the in-test oracle on the same venv.

| test | golden / check | tolerance |
|---|---|---|
| G08 kernel identity (MC1) | ∫_0^∞ du/((u + 1)u^{H+½}) = π/cos(Hπ): H .10 3.303265999194, .14 3.472036611889, .30 5.344796660578, .45 20.082484079080 (quad); bucket masses vs per-bucket quad ≤ 1e-12 rel (k ≤ 5; 1.3e-12 at k 5000 with the complement form vs 2.3e-10 naive); tails beyond r 1: 0.3386855499 (H .14), 0.3840919345 (H .10); r for 0.95 mass 30.369698 / 46.498710; tails at R 1e2/1e4/1e6 2.3526e-2 / 1.2394e-3 / 6.5048e-5 (RV-05, RV-15) | rel 1e-11 vs the in-test oracle (k ≤ 5; ≥ the 1.75e-12 cross-scipy spread of `betainc`) / 1e-10 |
| G09 weights (H .14) | Δ 1: 0.6613144501, 0.0933234174, 0.0467125117, 0.0290299012, 0.0201410559, 0.0149558043; Δ 5: 0.4268852787, 0.0984686647, 0.0605337810, 0.0428531669, 0.0325735587, 0.0258878494; Δ 20: 0.2686075081, 0.0718774426, 0.0488412155, 0.0375591124, 0.0306243211, 0.0258555477; telescoping Σ_{k<K} w_k = W(K/Δ); renormalized Σ = 1 (1e-14); strictly positive and decreasing; H → 0 limit W(1) = ½ | rel 1e-12 |
| G10 retained mass (K 1000) | H .14 Δ 1/5/20: 0.9945916309 / 0.9848737620 / 0.9634797408; H .10: 0.9920064000 / 0.9790359764 / 0.9521046302; K 500, H .14: 0.9915752649 / 0.9764739996 / 0.9435209082 | rel 1e-12 |
| domain (RF2) | H = ½, 0, 0.6 raise in `kernel_weights` / `c_H`; fbm / rfsv accept H ∈ (0, 1) | raise |
| G11 c(H) | H .05 / .10 / .14 / .30 / .4999 = 0.5698015305 / 0.6396955625 / 0.6947076307 / 0.8888552730 / 0.9999999671 | rel 1e-12 |
| G12 E12 constant history (s₀ = log 1e-4, ν .3) | H .14: point Δ 1/5/20 = 1.133202135568e-4 / 1.216818159229e-4 / 1.335505251005e-4, totals 1.133202135568e-4 / 5.901832405822e-4 / 2.523243692300e-3; H .10: point 1.122036346833e-4 / 1.172184672988e-4 / 1.233220735853e-4, totals 1.122036346833e-4 / 5.753956231572e-4 / 2.390270936031e-3; a constant series is a fixed point of `predict_log_var` (1e-14 rel); agreement with an independent dot product | rel 1e-13 |
| G13/G14 discrete correction [X] | `"discrete"` MSE_unit equals `_p6_oracle`'s Toeplitz computation (1e-10); left K 1000 MSE/Δ^{2H} 0.7911 / 0.7267 / 0.7070 (Δ 1/5/20, H .14, ν 1, point-sampled); exact bias of `"paper"` 1.017503 / 1.009086 / 1.005128 (RV-01 clarification) | 1e-10 / atol 1e-4 / rel 1e-6 |
| G14b total-variance bias (integrated target; plan §4 Phase 6) | constant history s₀ = log 1e-4, H .14, ν .3, K 1000: `predict_total_variance(..., correction="discrete")` equals the oracle's exact Gaussian conditional expectation Σ_{j≤Δ} exp(s₀ + 2ν²MSE_unit(w_j, j, H)) (rel 1e-10), i.e. ratio 1; for `"paper"` the exact ratio (exact total) / (library total) = `_p6_oracle.roughvol.total_variance_bias` = 1.017503 / 1.012313 / 1.007600 at Δ 1 / 5 / 20 (Derived, architect `arch_rev2/tv_bias.py`; lies between the point ratios at Δ 1 and Δ); the `RFSVForecaster` `ForecastResult.total_at(Δ)` equals `predict_total_variance` (wiring) | rel 1e-10 / rel 1e-6 |
| overflow (RF10) | an exponent beyond the float range gives NaN plus a diagnostic, never a clipped value | exact |
| RFSV forecaster / provider | `ForecastResult` label `P-forecast:rfsv` validates; with fixed (H .14, ν .3, `params_provenance="given_ex_ante"`) on a constant-history RV series the provider's totals equal G12 (rel 1e-13) and `expected_total_variance` maps sessions as in §5.4 (stale origin included); H and ν without `params_provenance` raise naming it; `params_provenance="full_sample"` gives `point_in_time=False` on every result; the evaluator hands it only data ≤ origin (spy test); a **trailing** Ĥ outside (0.02, 0.45) gives NaN with code `h_outside_guardrail` for that origin and the run continues; a **user-supplied** H outside the guardrail raises at construction unless `allow_h_outside_guardrail=True`; NaN with code `insufficient_history` before index 299; `RFSVProvider` call-order invariance (asof sequence forward / reversed / shuffled identical) and a 21:00Z-stamped RV series uses the asof day's RV | as stated |
| rolling-H point-in-time (RV.C10) | future-perturbation and append: forecasts at origins ≤ t identical; H anchors are the absolute indices 299 + 20j (unchanged by appending or by a later `first_origin`); diagnostics record `h_anchor` and the window; `backtest(lookahead="paper")` gives `point_in_time=False`, `H_source="full_sample"` | atol 1e-15 |
| G28 benchmarks | AR / YW fixtures (§3.2 G-YW) through `fit_ar`; iterated YW(2) forecasts at Δ 1/2/3 on y = [1,2,3,4,5,4,3,2,1,2]: 2.95189957 / 3.31505327 / 3.14673558; HAR regressors stored by `HARFit` on y = 0..29 at t 29 (RF8, spec-literal): paper (1/5)Σ_{i=0..5} = 31.8, (1/20)Σ_{i=0..20} = 19.95; Corsi (1/5)Σ_{i=0..4} = 27.0, (1/22)Σ_{i=0..21} = 18.5; paper-literal forecasts equal the forecasts of the 6/21-term **means** (26.5 / 19.0) to rtol 1e-12 (RV-21: divisors rescale C only); noise-free synthetic HAR recovers its coefficients; white noise gives AR coefficients ≈ 0 and P ≈ 1; a near-unit-root window records `yw_condition_warning`; log space variance = exp(m_h + v_h/2) with `variance_rule` recorded, and `bias_correction=False` gives exp(m_h) with the flag | rel 1e-12 / 1e-10 |
| P ratio | perfect foresight P = 0; forecast = ȳ gives P = 1 (both 1e-14); future-perturbation of y after origin k leaves every forecast at origins ≤ k bitwise unchanged; table shape and per-row measures | exact |
| G24 horse race (`slow`, RF9) | 8 seeds (`independent_seeds(8)`), N 3500, H .14, ν .3, m −5, α 5e-4, steps_per_day 8 full-day proxy, window 500, `backtest(lookahead="paper", refit_every=1)` (whole-sample Ĥ, ν̂ for RFSV; AR / HAR re-fitted at every origin, the protocol the reader measured): RFSV P < min(AR5, AR10, HAR) at Δ 20 and at Δ 5 in ≥ 6/8 seeds (measured 8/8 for both AR methods), and the seed-mean ordering holds; point-sampled results are reported in the test output, not asserted (RFSV worst at Δ 1 in 8/8); non-slow: 1 seed, Δ 20, RFSV < AR5 | majority |
| backtest wiring (refit cadence) | N 1200, one seed, window 500, H, ν fixed (`given_ex_ante`) on both sides: every P in the `BacktestTable` equals `_p6_oracle.evaluation.horse_race_P` (independent per-origin AR-YW / HAR-OLS / RFSV loop refitting at every origin) to rtol 1e-10; `BacktestTable.refit_every == 1`; with `refit_every=20` the AR / HAR P values differ (stale coefficients are not what the paper measured) | rtol 1e-10 |
| backtest targets | `target="total_var"`: targets equal Σ_{s=t+1}^{t+Δ} RV_s and forecasts equal `total_at(Δ)` (wiring, rtol 1e-14); `target="log_var"` with a model whose `ForecastResult.log_variance` is None (e.g. a `GarchForecaster` wrapper) raises ValueError naming the model | rtol 1e-14 / raise |
| G30 RFSV through the volforecast evaluator (integrated variance) | one seeded `simulate_rfsv` path (N 1500, H .14, ν .3, m −5, α 5e-4, steps_per_day 8, S0 100, `mu=0.0`): `returns` = daily log returns of the session closes, `rv` = the full-day proxy via `DailyProxy.to_rvseries` (same dates); `volforecast.evaluate({"rfsv": RFSVForecaster(H=.14, nu=.3, params_provenance="given_ex_ante"), "ewma": EWMAForecaster(), "garch11-normal": GarchForecaster()}, returns=..., rv=..., horizons=(1, 5, 20), window=500)`: targets are Σ proxy over (t, t+H] (checked against a hand sum), every forecast label is `P-forecast:<id>`, `point_in_time` True, future-perturbation and append hold, every loss finite where the forecast is finite; the summary table is printed (no ranking asserted) | exact / atol 1e-15 |
| G25 V(t) | iid 20-seed mean slope in [0.94, 1.04] or one N = 1e5 path |slope − 1| ≤ 0.05 (RV-26); RFSV daily reference 10-seed mean slope in [1.70, 1.90] (measured 1.805; `slow`) | as stated |
| G26 fracdiff | d .4: π₀..₆ = 1, −0.4, −0.12, −0.064, −0.0416, −0.029952, −0.0229632; Σ_{j=0..100} π_j = 0.106298773939 = Γ(100.6)/(Γ(0.6)Γ(101)); on RFSV simulations the demeaned max |ACF| over lags 1..50 ≤ 0.2 with level lag-1 ACF ≈ 0.8 (`slow`; RV-25) | 1e-14 / qualitative |
| G27 Bartlett SE | ρ̂ = (0.5, 0.25, 0.125), N 100: SE 0.1000000000 / 0.1224744871 / 0.1274754878 (Σ_{j=1}^{k−1}); iid share outside bands ≈ 0.05 (MC within 3 se) | 1e-12 |
| E8 structure (`slow`) | RFSV simulations Δ 1..100, 20 seeds: R² of the autocov on Δ^{0.28} ≥ 0.90 (measured min 0.9345) | gate 0.90 |
| performance (`performance`) | betainc weights K 1000 ≤ 10 ms (0.30 ms measured); 4000 origins of `predict_log_var` ≤ 0.1 s (np.convolve 1.55 ms); a rolling-H backtest with refresh 20 on N 3500 ≤ 20 s (`slow`) | generous guard |

### 8.3 Figures (B7, wave 3, after G6 and G7; RV.C11, synthetic data only)
`dlab/viz/roughvol.py` [N] (prefix `rough_`; pure numpy plot-data objects plus lazy `plot_rough_*`), driven by one seeded
`notebooks/rough_volatility.py` [N] writing `docs/figures/roughvol/`: Fig 2.4 / 2.6 analogs (log m(q, Δ) vs log Δ; ζ_q vs q),
2.7 (increment histograms), 3.1–3.3 (autocovariance on Δ^{2H}; the log-log plot is not straight), 3.4 (FSV H .53 /
α .5 spectral m2 vs the RFSV line), 3.5 RV branch (point / 8-hour / full-day proxy bias), 3.6 (simulated σ path), 4.1
(V(t), RFSV and iid), 4.2 (ACF and demeaned fracdiff with Bartlett bands), C.1 (f(θ)), C.2 (log m^δ vs log Δ → Table
C.1), [X] kernel weights, the split-sample H table (Table B.2 analogue, `split_sample_H` on synthetic paths), and the
synthetic P table printed by `BacktestTable.table()` (targets `log_var` and `total_var`). Captions say "synthetic" and
carry only computed numbers. Real-data panels are data-gated (runbook §1.5 (6)): the notebook reads an optional
`$DLAB_RV_CSV` through `data.io.rv_series_from_pandas` and `prepare_rv`, and otherwise prints "data-gated:
DLAB_RV_CSV not set". Tests (tests/viz/test_roughvol_plot_data.py,
test_roughvol_figures.py, test_rough_volatility_notebook.py): plot data equals the library output; every figure renders
headless from one seed; the notebook runs in a temporary figure dir within the non-slow budget (reduced sizes behind an
environment switch; the full run is `slow`).

---

## 9. `dlab.greeks.surfaces` and `dlab.greeks.shadow` (B8; gate G8)
Sources: SPEC_GREEKS §3.2 (boundary conditions), §3.3 (units), §3.6 (shadow Greeks, β from history), §4.2 (Helvia
grid), §5.3 (GreekSurface), §6 A4 (surfaces; multi-expiry packages; coarse grids for Heston / FDM), §6 A5 (rolling OLS β),
§7.2 P14, §8 Phase 1 (Helvia magnitudes), §9.5, §10.4; catalog GV.C04, GV.C08; plan §2.2 greeks/surfaces.py, shadow.py
[N P6], §4 Phase 6 (τ_min clamp in ACT/365F minutes; trailing spot-vol β), §5.3; Phase 3 L4, L7, L10, L11, L13; Phase 4
S9, S10; conventions §3, §4, §7; ERRATA GV-03, GV-05, GV-08, GV-15, GV-17, GV-18, GP-27, HP-28, DO-17, GV-30 (§0.4).
`surfaces` needs only existing APIs (goldens at G0-greeks); `shadow`'s β needs G1a.

### 9.1 `surfaces.py` API
```python
TAU_MIN_MINUTES_DEFAULT = 1.0
Y_AXES = ("tau", "elapsed", "sessions", "vol_shift", "sigma")
def tau_min_years(minutes) -> float                   # minutes / (DAYS_PER_YEAR * 24 * 60); 1 minute = 1.902587519025875e-06

@dataclass(frozen=True, kw_only=True, eq=False)
class GreekSurface:
    x_name: str; x: np.ndarray; x_units: str          # "spot", absolute spot of ONE underlying (1-D, finite, > 0, increasing, >= 2 points)
    y_name: str; y: np.ndarray; y_units: str
    greek: str; kind: str                             # kind "raw" (GreekVector field or "rho_b") | "display" (a greeks.units key)
    values: np.ndarray                                # (n_x, n_y) float64, read-only
    units: str                                        # GREEK_UNITS text x signed units (raw) or units.display_units (display)
    measure: str | None; measures: Mapping[str, tuple[str, ...]] | None     # exactly one is set
    vega_kind: str; vol_basis: str; vol_move: str     # vol_move "sticky_strike"
    tau_min_years: float | None; tau_clamped: np.ndarray; n_clamped: int    # (n_x, n_y) bool mask
    conventions: ConventionSet
    diagnostics: Mapping[str, Any]                    # engine_errors, nan_cells, not_applicable, basis ("calendar" | "trading_time"), A

def option_surface(S_grid, K, T, r, sigma, q=0.0, right="call", *, y_axis="tau", y_grid, quantity=1.0,
                   multiplier=1.0, fields=("delta", "gamma", "vega"), kind="display",
                   conventions=ConventionSet(), tau_min_minutes=TAU_MIN_MINUTES_DEFAULT,
                   sessions_per_year=SESSIONS_PER_YEAR) -> Mapping[str, GreekSurface]
def book_surface(book, snapshot, *, spot_grid, y_axis, y_grid, fields=("delta", "gamma", "vega"), kind="display",
                 conventions=ConventionSet(), policy=None, tau_min_minutes=TAU_MIN_MINUTES_DEFAULT,
                 allow_large_vol_shocks=False, seed=DEFAULT_SEED,
                 sessions_per_year=SESSIONS_PER_YEAR) -> Mapping[str, GreekSurface]
def structure_surface(structure, pricer, *, as_of, spot_grid, y_axis, y_grid, fields=("delta", "gamma", "vega"),
                      kind="display", conventions=ConventionSet(),
                      tau_min_minutes=TAU_MIN_MINUTES_DEFAULT,
                      sessions_per_year=SESSIONS_PER_YEAR) -> Mapping[str, GreekSurface]
```
Rules. `option_surface` prices one option through `dlab.greeks.bsm.price(..., greeks=True, order=k)` (k = the highest
order among `fields`). `book_surface` takes the base state from `exposure.pricing.snapshot_states(book, snapshot,
policy=policy or PricingPolicy(), allow_stale_tau=False)` (L7) and prices every cell with
`exposure.pricing.price_positions(..., greeks=True, order=k)`, chunked like `exposure.scenarios` (BS fast path one
bsm call; other engines numerical Greeks); `structure_surface` builds `structures.bridge.structure_book(structure,
as_of=as_of, T=pricer.T)`, `structure_policy(pricer)`, `structure_snapshot(structure, pricer, as_of=as_of)` and calls
`book_surface`. Option rows with more than one `underlying_id` raise ValueError naming them. y axes: `"tau"` replaces
every option row's τ (one common expiry required, else ValueError naming `y_axis`); `"elapsed"` h years gives τ_i − h
(h > min τ_i raises); `"sessions"` n gives τ = n/A (labelled trading-time mode, A = the `sessions_per_year` keyword, default
`core.daycount.SESSIONS_PER_YEAR`, never derived from `ConventionSet.time_basis`; GS3; GV-15 note in diagnostics); `"vol_shift"` dv on each `bs_iv` row's IV (|dv| ≥ 1 raises unless
`allow_large_vol_shocks`; σ + dv < −1e-12 → NaN with a count; dv ≠ 0 on a non-`bs_iv` row raises, L11 / HP-28);
`"sigma"` overrides every `bs_iv` row's IV. τ_eff = max(τ, τ_min) with the clamp recorded (GS2); τ < 0 raises.
σ = 0 cells (GS8): no σ clamp; bsm's degenerate branch gives the forward-moneyness limits, and the forward-kink cells
S = K·e^{−bτ} are the R2 NaN-plus-warning cells, counted in `diagnostics["nan_cells"]` with reason `sigma_zero_kink`.
Aggregation: raw values Σ_i N_i g_i (N_i = n_i·M_i, the Book's signed units); display values
`greeks.units.to_display(GreekVector(Σ_i N_i g_i, ...), spot=S_cell, quantity=1.0, multiplier=1.0,
conventions=conventions)[key]` (`vanna_futures` / `charm_futures` need `conventions.futures_multiplier`); a σ-field over
mixed (vol_basis, vega_kind) raises as `aggregate` does (L11). Labels: the union of the row pricer labels (equity rows
`"traded"`): one label → `measure`; several → `measures={"values": tuple(sorted(labels))}`. No `/365`, `/252`,
`*0.01`, `*100` in the module (display goes through `units`); the docstring states that max_S |charm| and max_S |speed|
grow like 1/τ (GV-03) and that vanna is bounded by ≈ φ(1)/σ.

### 9.2 `shadow.py` API
```python
def trailing_spot_vol_beta(spot, iv, *, dates=None, window=60, min_obs=None, fit_intercept=True, hac=False,
                           lookahead=None, iv_tag="unspecified") -> SpotVolBeta
#   GS7 input rules: dates (when given, for both spot and iv) must be identical, else ValueError naming iv; zero-change
#   IV runs counted (diagnostics["zero_dsig_runs"]: count, longest) with a warning when the longest run >= 5 pairs;
#   iv_tag in {"fixed_strike", "atm_constant_maturity", "unspecified"} (semantics and GV-30 sign note in the docstring)
#   pairs j = 1..n-1: ret_j = S_j / S_{j-1} - 1 (simple), dsig_j = iv_j - iv_{j-1}; beta[j] = OLS slope of dsig on ret over
#   returns (j - window, j] via econometrics.regression.rolling_ols (imported inside the function); beta[j] is held from close j,
#   a bar-j signal uses beta[j-1]; NaN pairs dropped and counted; < min_obs (default window) or var(ret) = 0 -> NaN;
#   lookahead "full_sample": one regression on all pairs, point_in_time False
@dataclass(frozen=True, kw_only=True, eq=False)
class SpotVolBeta:
    beta; alpha; se; n_obs                           # (n - 1,) in return index; NaN before the first full window
    dates: np.ndarray | None; latest: float; latest_index: int     # last finite beta (held from its close)
    window: int; min_obs: int; fit_intercept: bool; return_kind: str      # "simple"
    point_in_time: bool; lookahead: str | None
    provenance: Mapping[str, Any]                    # estimator "rolling_ols", window, return_kind, iv_tag, sample_end
    measure: str; units: Mapping[str, str]; diagnostics: Mapping[str, Any]   # "P"
def shadow_greeks(greeks, *, spot, beta, greeks_measure="Q", vol_basis="bs_iv") -> ShadowGreeks
#   greeks: GreekVector with vega, vanna, volga (order >= 2; a missing field raises naming it); vega_kind "sigma" and
#   vol_basis "bs_iv" only (sqrt_v0 / model bases refused); beta: float, array (broadcast) or SpotVolBeta (uses .latest);
#   Delta_sh = Delta + (s/S) nu;  Gamma_sh = Gamma + 2 (s/S) Vanna + (s/S)^2 Volga   (s = beta)
@dataclass(frozen=True, kw_only=True, eq=False)
class ShadowGreeks:
    delta_shadow; gamma_shadow; delta; gamma; vega; vanna; volga; beta    # R1 broadcast (floats for 0-d input)
    spot; vol_basis: str; beta_provenance: Mapping[str, Any]
    measures: Mapping[str, tuple[str, ...]]; units: Mapping[str, str]; diagnostics: Mapping[str, Any]
```
The docstring states the identity path (linear in dS/S₀), the log-path difference (d²V/dS² along σ₀ + s·ln(S/S₀) is
Γ^sh − sν/S²), and the GV-05 η coefficient (ν + [Vanna + (s/S)·Volga]·ΔS); display of shadow values goes through
`units.to_display` on a GreekVector whose delta / gamma are the shadow values, labelled with the mixed tuple.

### 9.3 Acceptance (tests/greeks/: test_surfaces.py, test_surfaces_book.py, test_surfaces_clamp.py, test_surfaces_axes.py, test_surfaces_perf.py, test_shadow.py, test_spot_vol_beta.py)

| test | golden / check | tolerance |
|---|---|---|
| G1 τ_min | 1 minute = 1/525600 yr = 1.902587519025875e-06 | rel 1e-15 |
| G5 clamp cell (S = K = 7500, σ .18, r = q = 0, τ_min) | Γ 0.21424168345588374, charm −13.015182269944933 /yr, color 56302.71527988507, vanna 2.751391e-4, speed −4.284834e-5; at S = 1.01K Γ = 0.0; clamped cells equal bsm at τ_min; `tau_clamped` mask and `n_clamped` counts; `tau_min_minutes=None` → NaN Γ and charm at T = 0, S = K (R2) | rtol 1e-9 |
| G2 Helvia (K 7500, σ .18, r = q = 0, short 1000 × m_o 100, m_f 50, A 252, τ = sessions/252, S = linspace(7200, 7800, 241), sessions = geomspace(1, 60, 120)) | volga min −22,390.317 USD/vp at S 7800, 11.908 sessions; vanna_futures [−28.005126, +26.580640] ES/vp; charm_futures at 1 session [−239.225763, +244.715616] ES/session (GV-08 values stand; location grid-dependent) | rtol 1e-9 vs `_p6_oracle` on the same grid |
| G3 / G4 (GV-03, GV-17) | volga continuous min −22.390360 $k at 11.9414 sessions (S 7800); unbounded-S extremes −7.766 / −17.537 / −24.983 / −35.696 / −63.411 $k at 1/5/10/20/60 sessions; max_S |vanna| 1.3596 / 1.3491 / 1.3458 at 1/.1/.01 sessions (→ φ(1)/σ 1.3443); max_S |charm| 30.83 / 305.98 / 3052.29 | rtol 1e-6 / 1e-4 |
| G6 Ticket-A package at S0 (legs 7.4538 C+ / 745.38 P+ / 670.842 P− / 862.2231188 C−; leg σ .567912576 / .1626576 / .171929325 / .149843047) | per share V 737.106282, Δ 0.546302828, Γ −0.001732934, vega −147.685024649, θ 30.122913572, vanna −0.89119517, volga −1572.91395, charm 0.101651159; 15,997 contracts × 100: delta_dollars 651,402,961.54, gamma_pnl_1pct −77,009.807, vega −2,362,517.34 per vp, theta 132,020.89 per day | rtol 1e-9 |
| G7 package cells (sticky-strike leg σ frozen) | (S 670.842, T .5): Δ 0.641476109, Γ −0.001360745, vega −58.260064256, θ 27.569382583, vanna 1.151521547, volga −55.08037658, charm −0.16078771; display (N 1,599,700, default ConventionSet): delta_dollars 688,397,486.28, gamma_pnl_1pct −48,980.798, vega −931,986.248, theta/day 120,829.428, vanna 18,420.890 units/vp, volga −8,811.208, charm/day −704.691; (S 819.918, T .5): Δ 0.485869247, Γ −0.002622269, vega −126.759852335, θ 39.415103505, vanna −1.558615357, volga −165.824593928, charm 0.30481767; (S 745.38, T 1/365): Δ 0.505558753, Γ 0.062856175, vega 15.562699046, θ −442.262317669 | rtol 1e-9 |
| identities | `option_surface` = `book_surface` on a one-row Book = `structure_surface` on the Ticket-A mock package (rtol 1e-12); at 3 cells the book surface = `exposure.aggregation.aggregate(...)` net (rtol 1e-12); second-order call = put surfaces at b = r = 0; display linear in quantity | rtol 1e-12 |
| axes and guards | multi-expiry with `"tau"` raises; `"elapsed"` beyond min τ raises; `"sessions"` records `basis="trading_time"` and A; mixed vol basis raises; a Heston row with a vol axis raises; |dv| ≥ 1 raises; two underlyings raise; τ < 0 raises | raise |
| non-BS engines | Merton 5×5 smoke surface = a `numerical_greeks` loop (rtol 1e-10); sticky-strike: leg σ unchanged across the S and τ axes | rtol 1e-10 |
| G8 shadow (S = K = 100, τ .25, r .05, q .02, σ .2) | base Δ call 0.5469963940, put −0.4480160852, ν 19.69317191, vanna −0.04923293, volga 0.30770581, Γ 0.0393863438; β −0.8: Δ_sh call 0.3894510187, put −0.6055614605, Γ_sh 0.0401937639; β −2.0: Δ_sh 0.1531329558, Γ_sh 0.0414787433; β +0.5: Δ_sh 0.6454622536, Γ_sh 0.0389017072 | rtol 1e-12 (closed forms vs oracle) |
| FD identity | total derivatives of V(S, σ₀ + β(S − S₀)/S₀) at S₀ (h 1e-3) equal Δ_sh, Γ_sh (measured ≤ 2.1e-9 / 3.2e-8); log path Γ_sh − βν/S² = 0.0417692176 (FD 0.0417692050) at β −0.8; put / call Δ_sh differ by e^{−qτ} | atol 1e-7 |
| G9 η coefficient (GV-05) | vanna + (β/S)·volga = −0.05169458 (FD −0.05169534) vs the spec's vanna alone −0.04923293 (documented and tested as a helper value in diagnostics) | atol 1e-5 |
| shadow input policy | missing vanna / volga raises naming the field; `vega_kind="sqrt_v0"` or a model basis raises; labels: delta / gamma / vega / vanna / volga → (greeks_measure,), beta → ("P",), shadow fields → (greeks_measure, "P") | exact |
| G10 trailing β | noiseless recovery (max err ≤ 1e-12; measured 4.4e-16); future-perturbation (data after t₀ 500 changed: β[:501] identical, β[501] changes) and append (extend by 100 pairs: earlier β identical); mismatched spot / iv dates raise naming `iv`; an IV series with a 6-pair flat run records `zero_dsig_runs` and warns; `iv_tag` recorded in `provenance`; noisy recovery (seed via `independent_seeds`, n 1000, ret ~ N(0, .01²), η ~ N(0, .005²), dσ = 0.0002 − 0.8 ret + η, window 60): |β − (−0.8)| ≤ 4·SE on non-overlapping windows; = `statarb.rolling_ols` (with intercept) to rtol 1e-12 (wiring); first valid index window − 1; `lookahead="full_sample"` labelled `point_in_time=False` | as stated |
| performance (`performance`) | 241 × 120 cells × 4-leg BS package at order 3 ≤ 1 s (bsm alone 0.038 s for 115,680 cells; 0.07 s through `price_positions`, probe `fa5_surface_perf.py`) | generous guard |
| σ = 0 (GS8, GV-18) | `option_surface` with `y_axis="sigma"`, y_grid including 0.0, S_grid containing the forward kink S = K·e^{−bτ}: finite forward-moneyness values elsewhere (Δ ∈ {0, e^{−qτ}}, Γ = 0), NaN only at the kink with `nan_cells` reason `sigma_zero_kink` and the R2 warning; no σ floor anywhere (a cell at σ = 1e-5 equals bsm at 1e-5) | exact / rtol 1e-12 |
| sessions axis (GS3) | `y_axis="sessions"` with `sessions_per_year=SESSIONS_PER_YEAR` gives τ = n/252 and records `basis="trading_time"`, A; passing `sessions_per_year=260` gives τ = n/260 (no dependence on `ConventionSet.time_basis`) | rtol 1e-15 |

---

## 10. `dlab.structures` QuoteLadder / LadderPricer (B9; gate G9)
Sources: SPEC_DEFINED_OUTCOME §1.2 (sticky-strike named), §3.2 (deep leg), §3.4, §5.2 (marks.py QuoteLadder, pricing.py
LadderPricer kind "quotes"), §5.5, §6.1 (run rational bounds on any user ladder; LadderPricer refuses extrapolation),
§6.3, §8 Phases 2–3, §9 item 10; catalog DO.C03, DO.C07, DO.C14; plan §4 Phase 6 (PCHIP + dense convexity check; deep
leg priced by parity); Phase 4 contract S5–S7, S9–S12, §14, §15 #5, #6; ERRATA DO-03, DO-06, DO-12, DO-14, DO-15, DO-17,
DO-20, DO-21, DO-26, DO-28 (§0.4), GP-27. Independent of the other builders except Phase 5's `check_chain`.

### 10.1 `structures/ladder.py` API
```python
class LadderArbitrageError(StructureError):          # .check_id ("B3.call_lower" | "B6.call_monotone" | "B7.call_upper" |
    ...                                               #   "B10.call_convex" | "B11.call_slope" | "interp.slope" |
                                                      #   "interp.convexity" | "interp.monotone"), .at_K, .magnitude, .tol,
                                                      #   .report: EVERY failure (check_id, interval, K, magnitude, tol);
                                                      #   .check_id = the first failure in the QL3 precedence (node battery,
                                                      #   then interp.slope, interp.convexity, interp.monotone)
@dataclass(frozen=True, kw_only=True, eq=False)
class QuoteLadder:
    strikes; calls                                    # >= 3 strictly increasing finite strikes > 0; calls finite >= 0 (read-only copies)
    spot: float; r: float; q: float; T: float         # spot > 0 (parity puts need it; catalog DO.C03 gap), T > 0
    call_bid: Any = None; call_ask: Any = None; name: str = "quote_ladder"
    # post-init: check_chain node battery (QL2), PchipInterpolator on (strikes, calls), exact interpolant check (QL3);
    # fields filled: node_derivatives, interp_check (min_f2_h2, at_K_convexity, slope_excess, at_K_slope, tol),
    # measures {strikes, calls: ("traded",); interpolated: ("Q-model-free",)}, model_id "quote_ladder:pchip", units,
    # diagnostics (ladder_size, interp_report: every interval's f''h^2 / f' extremes)
    def call(self, K): ...                            # R1; ValueError naming K and [K_min, K_max] outside the range
    def put(self, K): ...                             # C(K) - S e^{-qT} + K e^{-rT}
    def deep_put_bounds(self, K_d) -> tuple[float, float]   # [max(0, P1 + (K_d - K1)(P2 - P1)/(K2 - K1)), (K_d/K1) P1]
    @classmethod
    def from_snapshot(cls, snapshot, expiry, *, name=None) -> "QuoteLadder": ...   # [X] call mids (bid / ask kept) of one expiry

class LadderPricer:                                   # PackagePricer, kind "quotes" (already in PRICER_KINDS)
    def __init__(self, *, ladder, name="ladder"): ...
    # attributes: name, kind "quotes", spot, r, q, T (the ladder's at construction), measure
    # "Q-model:quote_ladder_sticky_strike" and model_id "quote_ladder:pchip:sticky_strike" at every state (QL5), vega_kind
    # "sigma", vol_basis "bs_iv", has_marks True, deep_leg_tol DEEP_LEG_ATOL, strike_range (K_min, K_max), quote_state (bool)
    def price(self, K, right, *, role=None): ...      # quote state: PCHIP call / parity put; role "deep" below K_min: forward intrinsic;
                                                      #   off state: bsm.price(state', K, sigma_L(K)) (sticky-strike)
    def leg_sigma(self, K, *, role=None): ...         # sigma_L(K) = implied vol of the ladder price at the quote state; deep leg 0.0;
                                                      #   a failed inversion (NaN / low_vega with no root) -> NaN + diagnostic
    def pricer_spec(self) -> PricerSpec: ...          # callable over greeks.bsm.price at sigma_L; measure
                                                      #   "Q-model:quote_ladder_sticky_strike", model_id
                                                      #   "quote_ladder:pchip:sticky_strike" at every state; "bs_iv"
    def with_market(self, *, spot=None, r=None, q=None, T=None) -> "LadderPricer": ...   # sticky-strike at frozen sigma_L
```
Interpolant check (exact): on [x_i, x_{i+1}] with h_i, secant d_i and node derivatives m_i, the cubic Hermite has
f''(x_i⁺) = (6d_i − 4m_i − 2m_{i+1})/h_i, f''(x_{i+1}⁻) = (−6d_i + 2m_i + 4m_{i+1})/h_i (f'' linear, so the ends bound it) and
f' quadratic (ends and vertex). Failures: `interp.slope` when f' < −e^{−rT} − tol_i/h_i, `interp.convexity` when
f''·h_i² < −tol_i, `interp.monotone` when f' > tol_i/h_i; tol_i = max(1e-6·S, ½·max half-spread of the interval's two
nodes). Every interval is checked and every failure goes into `.report`; the raised `check_id` follows the QL3
precedence (slope, then convexity, then monotone, after the node battery). A dense-grid confirmation (≥ 20 points per
interval) is recorded in diagnostics only. Greeks (opt-in) are BS sticky-strike Greeks at σ_L [H] under the pricer's
sticky-strike label (QL5). Identifier names avoid the structures hygiene bans (`n_nodes`, `u_max`): use `ladder_size`. `leg_bump_jacobian` and `cap_curve` stay BS-marks only and keep
raising for a LadderPricer (no VolMarks).

### 10.2 Targeted edits of Phase 4 code (B9 only, two functions)
- `structures/roll.py::solve_plug` (QL6): `rng = getattr(pricer, "strike_range", None)`; when not None, raise ValueError
  naming `bracket` and the range before any pricing if [bracket[0]·L, bracket[1]·L] ⊄ [K_min, K_max]; cap the bracket
  expansion at K_max and map g(K_max) < 0 to `PlugExistenceError(case="d", threshold=g(K_max), detail="plug above the
  highest quoted strike (no extrapolation)")`; the S6 400-point grid runs on the in-range bracket; fixed legs outside the
  range raise ValueError naming the role; diagnostics record ladder name, `"ladder_size"` (a dict key; the identifier
  `n_nodes` is banned by `test_structures_hygiene.py`), range, interpolant-check results and deep_put_bounds. Engines (no `strike_range`) are untouched (the P4 suites stay bit-identical).
- `structures/pricing.py::deep_leg_check` (QL5): for `pricer.kind == "quotes"` the reference is `"forward_intrinsic"`,
  the assumption `"negligible deep put"`, residual 0 by construction, and `diagnostics["deep_put_bounds"]` plus a
  `bounds_exceed_tolerance` flag when the upper bound > `DEEP_LEG_ATOL`. Other kinds unchanged.
- B9 then runs `tests/structures/*`, `tests/infra/test_p4_imports.py` and `tests/exposure/*` on both venvs.

### 10.3 Labels, blotter and Book path
Blotter IVs follow S7 (deep leg iv None with `iv_code "deep_leg_suppressed"`, `iv_engine_code` keeps the raw code;
other legs the IV of the ladder price; low_vega / at_lower_bound / NaN give None with the code); IVs inherit the pricer
label. `mark_structure` and `structure_scenario_grid` work through `with_market` (sticky-strike; dv on σ_L).
`compare_engines` accepts a LadderPricer row unchanged (kind "quotes" is neither a model nor a method-check row); if it
does not, B9 reports to the lead (no `sensitivity.py` edit in P6).

### 10.4 Acceptance (tests/structures/: test_quote_ladder.py, test_ladder_interpolant.py, test_ladder_pricer.py, test_ladder_solve.py, test_quote_ladder_invariant.py)
Mock market: Ticket-A (`structures.fixtures.MOCK_MARKET`, `mock_skew`, `ticket_a_terms`): S0 = L = 745.38, r .042, q .0118,
T 1, m .9889; "5% ladder" = K = L × {0.70, 0.75, …, 1.50} (17 nodes), C = BS at the mock skew.

| test | golden / check | tolerance |
|---|---|---|
| nodes and parity | nodes reproduced; P(K_a 745.38) 36.88783434056, P(K_b 670.842) 14.48647284836 (= Phase 4) | rtol 1e-12 |
| G11 plug (5% ladder) | fixed 751.8903437642 (FI 729.4889822720); plug 862.3117038434, cap 15.6875290246% (exact skew plug 862.2231188135, cap 15.6756444784%: ladder +1.1885 bp); 2.5% ladder plug 862.2352324158 (+0.1625 bp) | |Δcap| ≤ 1e-8 vs `_p6_oracle` |
| G12 T4 recovery | K* 857.187 (a node, 1.15 L): m* 0.9874110424 recovered 857.1870000; K* 872.0946 (between nodes): m* 0.9915684668 recovered 872.0946000 | |K − K*| ≤ 2·xtol |
| G13 IVs and sticky-strike | σ_L 0.154270304177 at 819.918, 0.149916285976 at 862.3117038, 0.148907378936 at 872.0946; prices at S′ = 1.02 S0: 31.8744586042 / 18.6839107027 / 16.3145670515; at T′ .5: 11.3097946325 / 4.3976550235 / 3.4392951982; ladder dC/dK at the plug −0.212257 | rtol 1e-9 |
| G15 node refusal | +3.0 at K 819.918 → `LadderArbitrageError` `B10.call_convex`; C(1.20 L) = C(1.15 L) + 0.5 → `B6.call_monotone`; each with severity "ERROR" and a magnitude of the violating sign; magnitudes vs `_p6_oracle.econ.node_violation` (the ME-11 λ-form, re-implemented) at rtol 1e-9 when the lead ports it at G0-greeks. The reader's 0.0546544296 / 0.0134159757 are **Measured** outputs of Phase 5's `check_chain` (still in review), not oracle values: re-checked at G0 and never asserted from this contract; clean 5% and 10% ladders pass the node battery | exact / rtol 1e-9 |
| G16 convexity refusal | node-clean 10% ladder (0.7–1.5 L): `interp.convexity` at K 596.304, min f'' −1.973966e-4, f''·h² −1.096718; 5% 0.5–1.5 L: −1.414165e-5 at 0.55 L (f''h² −1.964245e-2, refused); 5% 0.7–1.5 L passes (min f'' +1.374230e-5) | rtol 1e-6 |
| G17 slope refusal (DO-28) | mock 0.6–1.5 L step 0.1: raised `check_id` `interp.slope` (precedence), m₀ −0.964713 vs −0.958870 (excess −5.843101e-3), and `.report` **also** lists `interp.convexity` (min f''h² −1.960209 at 0.7 L); 0.4–1.5 L step 0.2: `interp.slope` −1.261260e-2, report also convexity (−33.65879 at 0.8 L); the 0.7–1.5 L step 0.1 ladder has no slope breach (it is G16's convexity case) | rtol 1e-6 |
| G17b slope-only refusal | constructed convex ladder K = [100, 200, 300], C = [300, 205, 175], S 380, r .042, q 0, T 1 (node battery clean; secants −0.95 / −0.30 vs −e^{−rT} = −0.958870): PCHIP m = (−1.275, −0.456, 0), min f'' +2.4e-4 → `interp.slope` raised and the **only** entry in `.report` (excess −0.316130) | rtol 1e-6 |
| G18 deep leg | from 0.70 L: FI 729.4889822720, deep put bounds [0, 0.0144765804] (flag `bounds_exceed_tolerance`); ladders from 0.5 / 0.3 / 0.2 L: upper bounds 3.722266e-4 / 1.534560e-6 / 3.029498e-8; `deep_leg_check` reference `forward_intrinsic`, assumption "negligible deep put", residual 0 | rtol 1e-12 |
| extrapolation and bracket | `call(1.6 L)` and `price(0.65 L, role=None)` raise naming K and the range (scalar and array); default bracket on a 1.5 L ladder raises before pricing (a spy pricer records no call); g(K_max) < 0 → `PlugExistenceError` case "d" | raise |
| Book path and labels | `pricer_spec()` Book path reproduces the adapter prices at the quote state (|diff| ≤ 1e-12·S) and passes the bridge label check; `pricer_spec().measure`, `LadderPricer.measure`, `RollResult.measure` and the blotter label are all "Q-model:quote_ladder_sticky_strike" / "quote_ladder:pchip:sticky_strike" at the quote state **and** after `with_market` (QL5); `diagnostics["quote_state"]` True then False; `QuoteLadder.measures["interpolated"] == ("Q-model-free",)`; an `exposure.scenarios` grid through `structure_policy(pricer)` carries the sticky-strike label in every bumped cell | exact |
| `QuoteLadder.from_snapshot` [X] | a synthetic `OptionChainSnapshot` (`data.synthetic.bs_chain` at the mock skew, one expiry) gives a ladder whose nodes equal the call mids and whose `call_bid` / `call_ask` are kept; an expiry not in the snapshot raises naming `expiry` | exact |
| blotter (S7) | cap-leg IV 0.149916285976; put legs 0.1626576 / 0.171929325378; deep iv None (`deep_leg_suppressed`); inception identity package = m·ref to 1e-8·ref | rtol 1e-9 |
| hygiene | `structures/test_structures_hygiene.py` passes on `ladder.py` (no RNG, seed, display literals, pandas, matplotlib; `check_chain` imported inside the constructor) | exact |

### 10.5 The item-10 invariant (B9 writes, the lead switches at G9)
B9 writes `tests/structures/test_quote_ladder_invariant.py::test_invariant_10_quote_ladder_safety` (marked
`invariant`, no skip): (a) the 5% ladder solves to the oracle plug; (b) an injected node butterfly is refused (B10);
(c) an injected call spread is refused (B6); (d) a node-clean 10% ladder is refused by `interp.convexity`; (e) a
node-clean 0.6–1.5 L step-0.1 ladder is refused with `check_id` `interp.slope` and a report that also lists
`interp.convexity`, and the G17b convex ladder is refused by `interp.slope` alone; (f) extrapolation and an
out-of-range bracket raise.
B9 never edits Phase 4 test files.

### 10.6 Lead switch at G9 (one step, then the structures and infra suites on both venvs)
- Remove the placeholder `structures/test_roll_existence.py::test_invariant_10_quote_ladder_safety_deferred_to_p6`.
- `structures/test_invariant_battery.py`: `BATTERY[10]` gains the new node; `ITEM10_DEFERRED` and
  `test_item_10_quote_ladder_variant_is_skipped_citing_phase_6` become `test_item_10_quote_ladder_variant_is_active`
  (asserts the node exists, is marked `invariant` and is not skipped); the collection tests drop `ITEM10_DEFERRED`.
- `infra/test_p4_imports.py` and `structures/__init__.py`: nothing left to do, because the `ladder` entry,
  `EXPORTS["ladder"]` and the package import landed with the G0 stub (§1.2). B9's real `ladder.py` keeps the same
  `__all__`.
- Stale Phase 4 docstrings (lead, text only): `structures/_schema.py` line 13 ("`"quotes"` (reserved for the Phase 6
  LadderPricer)" → "used by `structures.ladder.LadderPricer`") and `structures/marks.py` lines 31–32 ("catalog DO.C03's
  QuoteLadder is plan Phase 6" → "QuoteLadder lives in `structures.ladder` (Phase 6)").
- `docs/TRACEABILITY.md` TR-P4-18 → implemented with the new test id; conventions §9 sentences "QuoteLadder is plan
  Phase 6" / "reserved for the Phase 6 LadderPricer" updated (§12).

---

## 11. Lead integration tests (gate G10)
- **`tests/infra/test_p6_imports.py`.** Fresh-interpreter import of `dlab.econometrics`, `dlab.distributions`,
  `dlab.volforecast`, `dlab.roughvol`, `dlab.greeks.surfaces`, `dlab.greeks.shadow`, `dlab.structures.ladder`, each
  first; `import dlab` loads the four new packages and never `dlab.viz`, matplotlib, pandas, statsmodels or `arch`.
  Module-level import graph: econometrics imports no volforecast / distributions / roughvol / statarb; distributions
  imports no volforecast / econometrics / roughvol; volforecast imports no roughvol; `measures` imports no volforecast;
  `greeks.surfaces` / `shadow` import no exposure / structures / econometrics; `structures.ladder` imports no
  diagnostics; statarb → econometrics is the only statarb edge. No package re-exports a function under one of its own
  submodule names (econometrics: regression, covariance, timeseries_tests, garch_spec; distributions: laws, pricing,
  smile; volforecast: base, innovations, recursions, garch, ewma, estimation, evaluation, bridge, providers, vrp;
  roughvol: fbm, scaling, rfsv, forecast, benchmarks, evaluate, longmemory, bias, adapters). The new packages import
  their submodules (attribute access works) but do **not** list them in `__all__` (the P3 / P4 / P5 rule; only
  `dlab.models` and `dlab.greeks`, which already lists `bsm` / `numerical` / `units`, keep submodule names there).
  The P3 / P4 / P5 import pins stay green (the G0 ladder stub and the §10.6 edits); viz export names unique.
- **`tests/infra/test_p6_labels.py`.** Smoke run of every new result type: a valid `measure` or `measures` (never
  both; the types labelled "none" in §0.5 — laws, `KernelWeights`, `TableC1` — are checked for units only), a units
  entry for every numeric field, `measures` keys name fields, `eq=False` on result types (value types of §0.5 exempt),
  no `gamma_usd`; every `ForecastResult` label equals `"P-forecast:" + model_id`.
- **`tests/infra/test_p6_contract.py`.** The exit test, written from this contract's text, checks:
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
  ladder stub, §1.2).

## 12. Lead close-out (gate G10): exports, docs, deviations
- **Exports.** `econometrics/__init__`: submodules plus `ols, OLSResult, vif, condition_number, partial_r2, wald_test,
  rolling_ols, RollingOLS, long_run_cov, LongRunCov, nw_lags, sample_cov, cov_to_corr, ewma_cov, EWMACov, psd_repair,
  PSDRepair, StatTestResult, adf, kpss, ljung_box, arch_lm, engle_granger, mackinnon_pvalue, mackinnon_crit, acf, acovf,
  yule_walker, levinson_durbin, prefit_ladder, spec_search, SpecSearchResult`. `distributions/__init__`: laws, the
  protocol, `std_normal_logpdf, std_t_logpdf, InadmissibleLawError, law_price, law_smile, smile_from_prices, LawSmile,
  compare_laws, LawComparison`. `volforecast/__init__`: `ForecastResult, FitResult, FilterResult, ForecastInput,
  VolModel, Forecaster, PForecastProvider, session_date, expected_total_variance, GarchSpec, GarchForecaster,
  ParamForecaster, GarchModel, EWMAModel, SimulatedGarch, EWMAForecaster, ewma_variance, session_dates, qlike, mse,
  parkinson_variance, mincer_zarnowitz, MZResult, diebold_mariano, DMResult, rolling_origin, RollingForecasts,
  evaluate, EvaluationResult, forecast_value, ConstantVarianceProvider, ArrayProvider, ModelProvider,
  vrp_term_structure, VRPResult, vrp_rows, VRPRows` (the generic `garch.fit / forecast / simulate` stay namespaced).
  `roughvol/__init__`: `simulate_fgn, FGNPaths, fbm_cov, fgn_autocov, simulate_rfsv, RFSVPaths, daily_proxy,
  fou_autocov, m2_model, fit_scaling, ScalingFit, split_sample_H, m_q_delta, kernel_weights, c_H, RFSVForecaster,
  RFSVProvider, ARForecaster, HARForecaster, backtest, BacktestTable, p_ratio, vt_scan, fracdiff, acf_bartlett,
  f_theta, table_c1, prepare_rv`. Packages import their submodules but never list them in `__all__` (§11).
  `greeks/__init__`: `surfaces, shadow, GreekSurface,
  option_surface, book_surface, structure_surface, ShadowGreeks, shadow_greeks, SpotVolBeta, trailing_spot_vol_beta`.
  `structures/__init__`: `ladder` and its three names (G0 stub, §1.2). `dlab/__init__`: `from . import econometrics, distributions,
  volforecast, roughvol` after `varswaps, structural`; `__all__` appends them in that order after `"structural"`.
  `viz/__init__` `_EXPORTS` gains the `law_*` and `rough_*` names. Targeted edit of `infra/test_repo_hygiene.py` (facade
  list gains the four packages).
- **`CHANGELOG.md` v0.7.0.** New packages; behaviour changes (`_engle_granger` delegates to the shared ADF kernel and
  gains the additive keys `pvalue`, `critical_values_finite`; `solve_plug` refuses brackets outside a pricer's
  `strike_range` (pricers without one unchanged); `deep_leg_check` has a `"quotes"` branch; battery item 10's ladder
  variant is active); the ERRATA additions and count changes; known limitations (shape-fixed law Greeks; truncation
  sensitivity; one-horizon mixture law; no COS / NIG / VG / skew-t; the backcast's in-sample look-ahead; QMLE
  parameters differ across scipy versions at ~1e-5 relative; EWMA λ fixed; zero / constant mean only; RFSV `"paper"`
  correction low by 0.5–1.75% (point) and 0.76–1.75% (totals over Δ ≤ 20); the left-bucket kernel loses at Δ 1 on
  point-sampled data; surfaces sticky-strike only; the ladder's single sticky-strike label at the pricer seam and the
  deep-put negligibility assumption; the stale-origin rule (VF12); `[stats]` oracles run only where installed); the
  `hedge_ratios.py` comment correction to MacKinnon (1991) if confirmed at G0; the v0.4.0 HP.C15 pointer "P6" → "P8";
  docs touched; the owner questions §15.
- **`IMPLEMENTATION_PLAN.md`.** Tracker row 6 complete (version, test counts on both numpy); header and §1.4 counts;
  **P6 deviations**: (1) the rolling-origin evaluator in `volforecast/evaluation.py`, not `base.py` (VF1); (2)
  `econometrics/_result.py` (private `StatTestResult` module); (3) no `_util/optim.py` (VF16); (4) `roughvol/longmemory.py`
  (not `diagnostics.py`); (5) QuoteLadder / LadderPricer in `structures/ladder.py` (QL1); (6) D1–D4 figures in P6, D5 →
  P8 (DL9); (7) regimes (GV.C05) and the G1/G2/V1–V4 figure rendering → P8 (GS5); (8) surfaces entry points replace the
  spec's `greek_surface(legs, mkt_grid, greek, axes, spec)`; (9) `PForecastProvider.forecast(asof, horizon_sessions) ->
  ForecastResult` replaces HP §5's `expected_realized_variance(asof, horizon_days) -> float` (VF12); (10) `law_price`
  functional signature replaces the spec's `price_european(law, option, mkt, method="quad"|"cos")` (optional wrapper;
  no COS); (11) QMLE on RMS-scaled data with SLSQP in natural parameters replaces the spec's ×100 scaling and
  softplus / logistic L-BFGS-B (VF4); (12) QLIKE / DM / MZ defaults per GV-24 … GV-26; (13) recovery acceptance with
  Bonferroni bands (GV-27); (14) roughvol acceptance on daily-averaged proxies (RV-16) and NaN instead of clipping in
  E12 (RF10); (15) no Ledoit-Wolf / factor covariance (MK.C04); (16) the HP.C15 P-scenario / VaR side is not in P6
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
  them to the plan §4 Phase 8 bullets (renderings, regimes, D5, shadow-in-surfaces, R6, HP.C15), to the plan §4 Phase 7
  bullets (smile surfaces, with `vol.surface`) or to the plan's Deferred list (the laws, COS / `cf()`, skew-t), so every
  moved item has a phase of record.
- **`docs/TRACEABILITY.md`.** Rows TR-P6-01 … (suggested split: OLS / HAC / cluster; regression diagnostics; rolling OLS;
  long-run kernel and lag rules; covariance and PSD repair; ADF and MacKinnon tables; Engle-Granger and the statarb
  delegation; KPSS; Ljung-Box; ARCH-LM; ACF / Yule-Walker; prefit ladder; spec search; laws; truncated t; mixture; law
  pricer; admissibility; law Greeks; smiles and compare_laws; D1–D4 figures; ForecastResult / protocols / sessions;
  recursions and backcast; QMLE and SEs; GARCH forecasts and simulation; EWMA; losses; MZ; DM; rolling-origin evaluator;
  bridge; providers; VRP; fbm; rfsv and proxies; E10; scaling fit; bias and Table C.1; RV-noise; adapters; kernel and
  E11 / E12; RFSV forecaster / provider and rolling-H; AR / HAR; P ratio and backtest; horse race; longmemory; roughvol
  figures; surfaces; τ_min clamp; shadow Greeks; trailing β; QuoteLadder; LadderPricer; solve_plug range guard;
  item-10 invariant; `_p6_oracle`; imports / labels / exit tests). TR-P4-18 → implemented; the GV.C09 row points to
  econometrics; spec-phase map rows: SPEC_GREEKS Track D and Track V → P6 (Track A lab, graph, G1 / G2 / V1–V4,
  regimes → P8); the SPEC_GREEKS **Phase 3** cell currently reads "P6, deferred (EGARCH/APARCH/DCC)" (TRACEABILITY.md
  line 164). It becomes "P6: robust (sandwich) SEs, non-BS engine surfaces (smoke); P7: smile surfaces; P8: shadow
  Greeks in surfaces, A7 real-data lab; deferred (plan Deferred): EGARCH / APARCH / DCC, skew-t, NIG / VG / COS,
  Duan / Heston-Nandi" (spec §8 Phase 3 lists exactly these items); ROUGH_VOLATILITY "P6
  | P6 | P6 | deferred (real RV data)" (synthetic Phase 4 figures in P6); HESTON_PQ_BOX gains P6 (VRP protocol and
  monitor rows) and the HP.C15 P-scenario side → P8; DERIVATIVES_LAB econometrics / GARCH → P6. Every new ERRATA id
  appears in a TR-P6 row.
- **`docs/conventions.md` §11** (Phase 6): units (§0.5), the label table, the PIT rules (including the VF12
  instant → session rule and stale origins), the GARCH index convention (MS-32), the law-pricer labels and vega
  definition, the surfaces clamp, axes and σ = 0 policy, the shadow labels, the ladder labels. **§1 fix:** the row
  "Realized / forecast variance: annualized with an explicit A" (conventions.md line 15) is rewritten to "Realized /
  forecast variance: decimal² per session, stored unannualized; total variance is the sum over sessions in (t, T];
  annualization by an explicit A for display only (in force since P6)", so §1 no longer contradicts VF2.
- **`docs/papers/2014-gjr-volatility-is-rough.md`** line 137: exponent u^{2−2H} → u^{2H−2} with a pointer to RV-02 and
  an E15 row (no invented A1–A7 labels; cite spec §). Allowed: `docs/papers` are reviews, not specs (D8).
- `README.md`; `docs/contracts/phase6_contract.md` (archive of this file); `_version.py` 0.7.0; regenerated
  `docs/figures/{distributions,roughvol,volforecast}/*` (sole owner); `docs/runbooks/phase6_data_gated.md` final.
- **Delete the §1.3 vacuity skips** (G-gate reasons) in the five hygiene files once every module has landed.
- One local commit; no push.

---

## 13. Builders, order, commands, working rules

### 13.1 File ownership (disjoint; nobody edits another builder's file)
| builder | source files (new [N] / extend [X]) | test files (new, under `src/dlab/tests/`) |
|---|---|---|
| **Lead** | G0: branch; `[stats]` install and CI leg; pyproject marker; package `__init__.py` files (§1.2); the `structures/ladder.py` **stub** and `structures/__init__.py` ladder import (§1.2; B9 owns `ladder.py` from then on); ERRATA §0.4 + counts + id map; `docs/runbooks/phase6_data_gated.md` [N]. G0-econ … G0-greeks: `tests/_p6_oracle/` package [N] (one module per domain, §1.4) and proposal merges during the waves. G9: `structures/_schema.py` / `structures/marks.py` docstring text (§10.6). G10: every package `__init__.py` (exports only), `src/dlab/__init__.py`, `greeks/__init__.py`, `viz/__init__.py`; `CHANGELOG.md`, `IMPLEMENTATION_PLAN.md`, `docs/TRACEABILITY.md`, `docs/conventions.md`, `docs/papers/2014-gjr-volatility-is-rough.md`, `README.md`, `docs/contracts/phase6_contract.md`, `_version.py`, regenerated figures | `infra/test_p6_oracle_{econ,garch,eval,dist,rough,greeks}.py`, `infra/test_p6_imports.py`, `infra/test_p6_labels.py`, `infra/test_p6_contract.py`, `infra/test_p6_test_hygiene.py`, the five hygiene files (§1.3); targeted edits: `infra/test_p4_imports.py` (G0: `INIT_ORDER` / `EXPORTS` ladder entry), `infra/test_repo_hygiene.py` (G10: facade list), `structures/test_invariant_battery.py` and `structures/test_roll_existence.py` (G9: remove the placeholder) |
| **B1** econometrics I | `econometrics/regression.py`, `econometrics/covariance.py`, `econometrics/garch_spec.py` (wave 2) [N] | `econometrics/test_ols.py`, `test_ols_hac.py`, `test_ols_cluster.py`, `test_regression_diagnostics.py`, `test_rolling_ols.py`, `test_long_run_cov.py`, `test_covariance.py`, `test_psd_repair.py`, `test_garch_spec.py`, `test_econometrics_input_policy.py`; `stats_oracles/test_sm_regression.py` |
| **B2** econometrics II | `econometrics/_result.py`, `econometrics/timeseries_tests.py` [N]; `statarb/hedge_ratios.py` [X] (`_engle_granger` only, plus the comment / docstring text at lines 67 and 106 if G0 confirms MacKinnon 1991, §0.4) | `econometrics/test_adf.py`, `test_mackinnon.py`, `test_engle_granger.py`, `test_kpss.py`, `test_ljung_box.py`, `test_arch_lm.py`, `test_acf_yule_walker.py`, `test_prefit_ladder.py`, `test_stat_test_result.py`; `statarb/test_eg_delegation.py`; `stats_oracles/test_sm_timeseries.py` |
| **B3** distributions | `distributions/laws.py`, `pricing.py`, `smile.py` [N]; wave 3: `viz/distributions.py`, `notebooks/distributions_lab.py` [N] | `distributions/test_laws_protocol.py`, `test_laws_moments.py`, `test_truncated_t.py`, `test_mixture.py`, `test_law_rvs.py`, `test_law_price.py`, `test_law_price_accuracy.py`, `test_law_invariants.py`, `test_law_greeks.py`, `test_admissibility.py`, `test_smile.py`, `test_compare_laws.py`, `test_truncation_sensitivity.py`, `test_law_input_policy.py`, `test_law_perf.py`; `viz/test_distributions_plot_data.py`, `test_distributions_figures.py`, `test_distributions_notebook.py` |
| **B4** volforecast core | `volforecast/base.py`, `innovations.py`, `recursions.py`, `garch.py`, `ewma.py`, `estimation.py` [N] | `volforecast/test_base.py`, `test_innovations.py`, `test_recursions.py`, `test_garch_fit.py`, `test_garch_recovery.py`, `test_garch_forecast.py`, `test_garch_simulate.py`, `test_ewma.py`, `test_estimation_se.py`, `test_scale_equivariance.py`, `test_volforecast_input_policy.py`; `stats_oracles/test_arch_garch.py` |
| **B5** volforecast evaluation | `volforecast/evaluation.py`, `bridge.py`, `providers.py`, `vrp.py` [N]; wave 3: `notebooks/volforecast_lab.py` [N] (§6.2b) | `volforecast/test_losses.py`, `test_mincer_zarnowitz.py`, `test_diebold_mariano.py`, `test_proxies.py`, `test_rolling_origin.py`, `test_evaluate.py`, `test_evaluate_pit.py`, `test_volforecast_pit.py` (after G4), `test_bridge.py`, `test_providers.py`, `test_vrp.py`; `viz/test_volforecast_notebook.py` |
| **B6** roughvol I | `roughvol/fbm.py`, `rfsv.py`, `scaling.py`, `bias.py`, `adapters.py` [N] | `roughvol/test_fbm.py`, `test_fbm_mc.py`, `test_scaling.py`, `test_scaling_closed_loop.py`, `test_rfsv_sim.py`, `test_fou_autocov.py`, `test_bias.py`, `test_bias_closed_loop.py`, `test_adapters.py`, `test_roughvol_input_policy.py` |
| **B7** roughvol II | `roughvol/forecast.py`, `benchmarks.py`, `evaluate.py`, `longmemory.py` [N]; wave 3: `viz/roughvol.py`, `notebooks/rough_volatility.py` [N] | `roughvol/test_kernel.py`, `test_forecast.py`, `test_rfsv_forecaster.py`, `test_rfsv_provider.py`, `test_rolling_h.py`, `test_benchmarks.py`, `test_evaluate.py`, `test_backtest_wiring.py`, `test_rfsv_evaluator.py`, `test_horse_race.py`, `test_longmemory.py`; `viz/test_roughvol_plot_data.py`, `test_roughvol_figures.py`, `test_rough_volatility_notebook.py` |
| **B8** greeks | `greeks/surfaces.py`, `greeks/shadow.py` [N] | `greeks/test_surfaces.py`, `test_surfaces_book.py`, `test_surfaces_clamp.py`, `test_surfaces_axes.py`, `test_surfaces_perf.py`, `test_shadow.py`, `test_spot_vol_beta.py` |
| **B9** ladder | `structures/ladder.py` (replaces the G0 stub; same `__all__`); `structures/roll.py`, `structures/pricing.py` [X] (`solve_plug` range guard and `deep_leg_check` quotes branch only) | `structures/test_quote_ladder.py`, `test_ladder_interpolant.py`, `test_ladder_pricer.py`, `test_ladder_solve.py`, `test_quote_ladder_invariant.py` |

**Nobody edits:** `core/*`, `data/*`, `exposure/*`, `attribution/*`, `models/*`, `measures.py`, `diagnostics/*`, `vol/*`,
`varswaps/*`, `structural/*`, `greeks/bsm.py`, `greeks/numerical.py`, `greeks/units.py`, `structures/*` beyond §10.2,
`statarb/*` beyond `_engle_granger`, `_util/*`, `specs/*` (the lead's ERRATA append excepted), `tests/test_measures.py`,
`tests/_p3_oracle.py`, `_p4_oracle.py`, `_p5_oracle.py`, and every Phase 2–5 test file except the lead's listed edits.

### 13.2 Dependency order (a builder may start independent parts early, tests first against `_p6_oracle`, but integrates only after its gate)
0. **G0 (lead, before any builder starts):** branch from the P5 close-out commit; §0.6 re-verified (including
   `check_chain`'s Finding fields and the G15 measured magnitudes); `[stats]` install (or the Anaconda / scratch-venv
   fallback) and baseline counts; CI leg and marker; package and test-package `__init__` files; the `structures/ladder.py`
   stub with the `INIT_ORDER` / `EXPORTS` / `structures/__init__` edits (§1.2); hygiene scans with G-gate vacuity skips;
   ERRATA §0.4 + counts + the id map applied to this file; the MacKinnon (1991) check; runbook. Verify `[plot]` in
   `.venv`. **Oracle sub-gates** (§1.4) follow in this order, each with its self-test green on both venvs:
   **G0-econ** (starts B1, B2), **G0-dist** (starts B3), **G0-garch** (starts B4), **G0-eval** (B5's goldens),
   **G0-rough** (starts B6, B7's goldens), **G0-greeks** (starts B8, B9's goldens). A builder may draft API skeletons
   and test scaffolds before its sub-gate but asserts no golden until it lands.
1. **Wave 1a (hours; small API gates).** **B1** → **G1a** (`ols`, `long_run_cov`, `nw_lags`, `rolling_ols`,
   `backcast_weights`); **B2** → **G2a** (`_result.StatTestResult`); **B3** → **G3a** (`std_normal_logpdf`,
   `std_t_logpdf`, `Normal`, `StudentT` with κ⁻, E|z|, rvs); **B4** → **G4a** (`base.py`).
2. **Wave 1b (parallel).**
   - **B1** → G1 (rest of regression / covariance; `wald_test` after G2a).
   - **B2** → G2 (ADF, MacKinnon, EG + statarb delegation, KPSS after G1a, LB, ARCH-LM, ACF / YW, prefit ladder).
   - **B3** → G3 (laws, pricer, smiles).
   - **B4** → G4 (innovations after G3a, recursions after G1a, GARCH family, EWMA, QMLE, SEs).
   - **B5**: losses, DM, MZ (after G1a), proxies, rolling engine with `PathForecaster` and spy forecasters (after G4a),
     bridge and providers on stub forecasts; real-model integration after G4 → **G5**.
   - **B5** also writes `test_volforecast_pit.py` after G4 (part of G5).
   - **B6**: fbm, rfsv, bias, adapters (after G0-rough); scaling and `split_sample_H` after G1a → **G6**.
   - **B7**: kernel, c(H), E11 / E12 (after G0-rough); longmemory after G2 and G1a (`acf`, OLS); benchmarks after G2 and
     G1a; fixed-H forecasters / provider after G4a; the trailing-H default after G6 (`fit_scaling`); evaluate,
     `backtest` and the RFSV-through-evaluator test (G30) after G5 and G6; horse race and rolling-H after G6 → **G7**.
   - **B8**: surfaces (after G0-greeks); shadow after G1a → **G8**.
   - **B9**: ladder (replacing the G0 stub), interpolant check, LadderPricer, the two Phase 4 edits (the Phase 4 edits
     prepared against scratch copies and landed in one step, then `tests/structures/*`, `infra/test_p4_imports.py` and
     `tests/exposure/*` on both venvs) → **G9**. The lead's §10.6 switch follows immediately. `tests/infra` stays green
     throughout because the stub already satisfies the P4 pins.
3. **Wave 2.** After **G4**: **B1** `garch_spec` → **G1b**; the EWMA covariance wiring test (B1) after G4.
4. **Wave 3.** After **G3**: **B3** figures D1–D4. After **G6** and **G7**: **B7** roughvol figures and the notebook.
   After **G1b**, **G2** and **G5**: **B5** `notebooks/volforecast_lab.py` (§6.2b).
5. **Lead integration (G10):** §11, §12.

### 13.3 Commands
- **Project venv** (numpy 2.5.5, scipy 1.18.1, `[test]` + `[plot]` + `[stats]` after G0), from Git Bash:
  `cd <repo> && .venv/Scripts/python -m pytest -q <paths>`.
- **numpy-1.26 floor** (numpy 1.26.4, scipy 1.11.4; no matplotlib, pandas, hypothesis, statsmodels, `arch`), from Git Bash:
  `cd <repo> && PYTHONPATH=src <scratch>/venv126/Scripts/python -m pytest -q -p no:cacheprovider <paths>`.
  - Windows form: `PYTHONPATH=src <scratch>\venv126\Scripts\python -m pytest -q -p no:cacheprovider <paths>`.
  - Figure, notebook, pandas and `stats_oracle` tests skip there; plot-data tests run. `Generator.spawn` exists on numpy
    ≥ 1.25 (both venvs); scipy 1.11 has `signal.lfilter` / `lfiltic`, `optimize.minimize(method="SLSQP")`,
    `interpolate.PchipInterpolator`, `special.betainc`, `integrate.quad` with `weight="alg" / "cos"` (both venvs).
- **Builders run only their own test folders / files plus `tests/infra`, on both venvs** (and the legacy suites of the
  modules they touch: B2 `tests/statarb`, `tests/test_models_and_statarb.py`; B9 `tests/structures`, `tests/exposure`;
  B8 `tests/greeks`). **Never the full suite** (concurrent full runs took 15–29 min each in Phase 5; solo 2.5–5 min); the
  lead runs it once per gate merge and at G10.
- **Slow and performance:** `-m "not slow"` while iterating; each builder runs its own `slow` tests once before
  announcing its gate and reports the timings.
- **Warnings as errors (every builder, before every gate):** run your own folders on **both** venvs with
  `-W error::RuntimeWarning` (e.g. `.venv/Scripts/python -m pytest -q -W error::RuntimeWarning <paths>`). The scipy
  1.11 SLSQP clip warning and `log` / `exp` / division warnings must be handled in the library (VF4), not discovered at
  G10.
- **Before finishing (lead only):** both venvs, full suite, with `-W error::RuntimeWarning`, then `.venv/Scripts/python
  tools/trace_check.py`. No `tests/infra` failure is expected at any point between G0 and G10.
- **Notebooks:** `.venv/Scripts/python notebooks/<name>.py` with `DLAB_FIGURE_DIR` set to a scratch folder while
  iterating.

### 13.4 Working rules for every builder (Phase 5 §12.4, plus Phase 6 items)
- **Tests first.** A failing test before every behaviour, then implement. The statarb delegation: the bit-identity pin
  (frozen legacy copy) is written and green on the unmodified code first. Module docstrings carry purpose, equations,
  units, a `Sources:` line (spec §, catalog card, ERRATA ids incl. §0.4 after the G0 id map) and limitations; tag per
  §0.5; replication tests marked `replication` (exact or approximate).
- **File ownership** (§13.1). New tests go in new files you own. Never edit `specs/*`, `CHANGELOG.md`,
  `IMPLEMENTATION_PLAN.md`, `docs/TRACEABILITY.md`, `docs/conventions.md`, `README.md`, `specs/ERRATA.md`, any package
  `__init__.py`, `src/dlab/__init__.py`, or another builder's files.
- **Run scope.** Own folders + `tests/infra` on both venvs, never the full suite; report (do not fix) failures in files
  you do not own.
- **Frozen signatures.** Public signatures here are frozen. If one cannot be implemented as written, stop and report to
  the lead with evidence. Never reorder existing arguments; append keyword-only.
- **Golden values** come only from `_p6_oracle` (and `_p3`/`_p4`/`_p5` oracles), in-test scipy or exact arithmetic;
  never from the code under test, and never from `statsmodels` / `arch` (those are skip-gated cross-checks, not golden
  sources). Wrapper-vs-wrapped comparisons are **wiring tests** (`test_wiring_*` or said in the docstring), paired with an
  oracle check elsewhere. Synthetic-recovery tests may build inputs with the code under test; the planted value is the
  golden.
- **`[stats]` oracle tests** live in `tests/stats_oracles/`, are marked `stats_oracle`, call `pytest.importorskip` at
  module level and pass **every** tuning keyword explicitly. The statsmodels defaults were confirmed by the Revision 2
  critic (§1.1 list: HAC / cluster corrections, `adfuller` maxlag cap and autolag, `kpss` HFO, LB / ARCH-LM default lags,
  `het_arch` LM, `coint` critical values at len(y) − 1); cite that list in the docstring. The `arch` conventions are
  still unconfirmed and must never be relied on (backcast τ / λ, the GJR pre-sample bc/2, variance bounds, the
  constant-mean backcast): each test reports them as confirmed or refuted. Third-party calls run inside
  `warnings.catch_warnings()` with `simplefilter("ignore")`, so that only dlab code faces `-W error`.
- **Test hygiene (Phase 5 review R5-07, carried; enforced at G10 by `infra/test_p6_test_hygiene.py`).** Never
  `pytest.importorskip("dlab...")` and never skip because a dlab module or gate is missing: a test written before its
  upstream gate fails until the gate lands, which is the point. Skip / skipif reasons start with "data-gated"
  (runbook), name a missing installed extra, or (only the §1.3 vacuity checks, deleted at G10) name a G-gate.
- **Oracle additions.** A golden needed beyond `_p6_oracle`'s list goes through a proposal file in
  `<scratch>/p6_oracle_proposals/` (§1.4); never compute it in your own test module from your own library code.
- **Monte Carlo tests.** Independent seeds per cell (`independent_seeds`), Bonferroni z over the cells of a test, fixed
  seeds so the suite is deterministic; never a 2- or 3-SE band over many cells (GV-27).
- **Tolerances.** `assert_close` with atol / rtol; never exact float equality ("deterministic" means rtol 1e-15 or atol
  1e-15); convergence as an order (`loglog_slope`); spec 4- or 6-dp strings, and this contract's printed goldens, are
  documentation. Tests compare against `_p6_oracle` values computed **in the test**. A stored constant compared across
  venvs uses at least rel 1e-11 (scipy `betainc` spreads 1.75e-12 between 1.11 and 1.18). Optimizer outputs are
  compared through log-likelihoods and SE-scaled bands, never parameters at 1e-10 (scipy 1.11 vs 1.18 SLSQP / L-BFGS-B
  stop at different points: ω differs at 3.6e-6 relative in the inventory probe).
- **Typed errors.** Assert exception classes and attributes (`InadmissibleLawError`, `LadderArbitrageError.check_id`,
  `PlugExistenceError.case`, ValueError naming the argument). Never match another builder's message text.
- **Pitfalls (enforced in review).**
  - `vol.implied_vol` is not R1: unpack and reshape (smiles, ladder IVs, blotter).
  - `PricingResult.measure` is validated only at construction: relabel by building a new result (bridge).
  - `ReturnSeries` / `RVSeries` refuse NaN, so missing days vanish: detect date gaps with `busdays_between` and record
    them (roughvol adapters, evaluator diagnostics).
  - `econometrics` never imports `volforecast` at module level (`garch_spec` imports inside the function).
  - `greeks/surfaces.py` / `shadow.py`: no module-level `exposure` / `structures` / `econometrics` imports; never
    `core.market.scenario_grid` (silent σ floor).
  - GARCH recursions via `lfilter` (a Python-loop likelihood is 30× slower: 2.81 ms vs 0.082 ms per call at n 5000);
    fOU via `lfilter` (65.6 ms vs 1.12 ms per 84k-step path; loop-oracle comparisons at rtol 1e-10 because of rounding
    order near φ ≈ 1); RFSV kernel over origins via `np.convolve`, never a per-origin Python dot.
  - Cholesky fGn only for n ≤ 5000 (n = 1e4 needs an 800 MB matrix).
  - GARCH rolling evaluations use a refit cadence; GARCH refits at every origin are `slow` (≈ 33 s per model at 4000
    origins). AR / HAR refits at every origin (YW / OLS on 500 points) are cheap and are `backtest`'s paper default
    (`refit_every=1`).
  - `rolling_ols` from centred window moments (no raw cumulative sums).
  - No module named `arch.py`; GARCH orders in the `arch` convention (MS-32) everywhere.
  - Variance-swap and display literals (365, 252, ×100, ×0.01) only through `core.daycount` / `greeks.units` /
    `volforecast.base` constants (hygiene scans).
  - `infra/test_repo_hygiene.py`'s optional-import regex scans raw text, docstrings included: never start a docstring or
    comment line with `import` or `from` followed by `pandas`, `matplotlib`, `statsmodels`, `arch` or `cvxpy` (write
    "the `arch` package's `arch_model`" instead of "from arch import arch_model").
  - Every slice of a dated series goes through `volforecast.base.session_dates` (VF12): never compare a date-only asof
    with raw `datetime64[us]` stamps.
  - Structures hygiene bans the identifiers `n_nodes` and `u_max` (B9: use `ladder_size`; dict-key strings are fine).
- **Dependencies.** numpy + scipy only in library code. No pandas or matplotlib outside `dlab/data/io.py` / `dlab/viz` /
  `notebooks/`; statsmodels / `arch` only in `tests/stats_oracles/`. No `np.trapezoid`, `np.trapz`, `np.math`,
  `nansum`, `nanmean`; no `mpmath`, no `hypothesis`. Code runs on numpy 1.26 and 2.x and scipy 1.11.
- **Validation and shapes.** R1 for kernels (§0.5); Python floats for result scalars; arrays read-only. Invalid input
  raises ValueError naming the argument; solvers raise or return NaN plus a code, never an unverified root.
- **Runtime.** Non-slow tests ≤ 5 s each; mark longer ones `slow` and keep a non-slow reduced version of every check;
  `performance` tests assert generous guards and record measured times. Report measured timings against the contract's
  numbers.
- **Housekeeping.** Do not commit, push or install packages (the lead installs `[stats]` at G0). Write helper scripts
  with the Write tool into the scratchpad and keep the repo clean.
- **Final report.** Implemented dotted names, test node ids (`<path under src/dlab/tests>::<test>`) and ERRATA ids for
  the lead's TR-P6-NN rows; limitations; measured timings; `[stats]` conventions confirmed or refuted; failures in files
  you do not own.

---

## 14. Deferred (explicitly not Phase 6)
- **Data-gated** (skipped test + runbook §1.5): RFSV on real RV (Ĥ band, per-q R², Figs 2.x–4.x on data, Tables 5.1 /
  5.2 P ratios (RV-07 approximate), Tables B.1 / B.2, RV noise level, overnight treatment, desk annualization); the GARCH
  BIC heatmap on S&P (BIC ≈ 10,430 not reproducible); VRP history and V5 (VRP by maturity, needs market IV); the real
  GARCH comparison and the external VolatilityPredictionProject wrapper (only if supplied, as a `PForecastProvider`);
  CBOE / market chains; DAX / Bund tick data and the uncertainty-zones estimator (Fig 3.5 UZ branch).
- **Model extensions (deferred).** Only EGARCH / APARCH / DCC and Duan / Heston-Nandi are on the plan's Deferred list
  today. The other items below get a phase of record at close-out (§12 deviation (25)). Rev 1 labelled them all
  "(plan Deferred)", which was a mis-citation. EGARCH, APARCH (GV.C19; the GV-10 EGARCH additive ω shift and the APARCH
  E(|z| − γz)^δ law method recorded), DCC(1,1) (GV.C20, GV-20), GARCH Q-pricing (Duan LRNVR MC, Heston-Nandi; GV.C24),
  skew-t innovations (the GJR pre-sample term then becomes κ⁻·bc), ARMA / ARIMA mean MLE, Johansen, Ledoit-Wolf /
  factor covariance (MK.C04), NIG / VG / GED / Kou / asymmetric Laplace laws, the COS pricer and `cf()`, rough Bergomi /
  rough Heston / leverage (`rho` stub only) / hybrid scheme / Markovian lifts, exact discrete-BLUP kernel weights,
  centred buckets, bias-corrected Ĥ by inverting the paper's Appendix C (Table C.1).
- **Phase 7:** skew-implied (sticky-delta / sticky-local-vol) spot-vol β with `vol.surface` (GV-30); multi-expiry
  (K, T) ladders and `CalibratedSurfaceAdapter`; Heston / Merton surface performance work (CF caching); greek surfaces
  under smiles; `vol.implied_vol` R1 / D-inf conversion (open owner item); mixed price / Greek labels at the structures
  PackagePricer seam (widening Phase 4's single-`measure` `RollResult` / `MarkResult` / `StructurePricing`, so a ladder's
  quote-state prices can carry "Q-model-free" next to sticky-strike Greeks; QL5).
- **Phase 8:** Track A identification lab (GV.C10–C12; P6 ships the regression substrate), the Track D 21-node
  relationship graph with catalog / sampling / A10 (GV.C16, GV-13, GV-21), D5 (CRR → BS), regimes (GV.C05, G3 / G4),
  GREEKS figures G1 / G2 rendering and V1–V4, shadow Greeks inside surfaces and the R6 shadow-gamma test, the HP.C15
  P-scenario / VaR pipeline, meanvar and statarb factors / cointegration.
- **Application layer:** SQL persistence (`vrp_series`, `calib_params`), the nightly VRP batch, Flask endpoints, the
  roughvol SQL loader, the generated markdown / HTML report (spec Phase 4).
- **Optional [X] not required in P6 and not in the binding API blocks:** OTM-price ladder interpolation,
  convexity-preserving interpolants, the model-free cap interval (reader 4's G19: 5% ladder [15.5418863%,
  15.8071288%]), `ex_post_vrp`, `fit_ewma_lambda`, N ≤ 6 MacKinnon tables, a statistical (MC) band on RFSV
  realized / forecast ratios (the exact G14b check replaces it), a sample-covariance shrinkage choice (P8 meanvar).

---

## 15. Open questions for the owner (lead defaults apply until answered)
1. **QMLE scaling (VF4).** Default: RMS-standardized internal scaling with SLSQP in natural parameters (exactly
   scale-equivariant); alternative: the spec's ×100 returns and softplus / logistic L-BFGS-B.
2. **Backcast (VF3).** Default: arch-compatible exponential backcast (τ 75, λ .94, asymmetric pre-sample bc/2) with the
   in-sample look-ahead flagged; alternative `init="sample_var"` as default.
3. **Evaluation defaults (VF8–VF10).** QLIKE Patton form for averages and DM; DM uniform kernel + HLN + t_{n−1}; MZ GLS
   form for inference (levels reported). Confirm, or keep the spec-literal forms as defaults.
4. **VRP labels (VF13).** VRP fields carry both Q and P labels (the one sanctioned Q − P difference, like the fear
   ratio). Confirm this exception to "P and Q are never summed" (conventions §4).
5. **Shadow labels (GS6).** Δ^sh / Γ^sh carry (pricer label, "P"); alternative: the β's P label alone (the
   `exposure.translate` precedent).
6. **Provider signature and session rule (VF12).** `forecast(asof, horizon_sessions) -> ForecastResult` (origin = last
   data session ≤ asof, horizons from it) plus a calendar helper returning TOTAL variance; date-only asof (EOD close),
   intraday raises; series stamps map to sessions by their **UTC calendar date**; a stale origin is bridged with
   TV = total_at(g + n) − total_at(g) and flagged, up to `max_stale_sessions=3`, beyond which it raises. Confirm the
   rule and the default 3 (alternatives: 0 = always raise; or an exchange-close rule instead of the UTC date). Or keep
   HP §5's `expected_realized_variance`.
7. **Truncated t (DL3).** Reading B (final support ±c sd, c = 10). Alternative reading A (truncate the unit-variance t at
   ±10, then rescale: support drifts with ν, ±24.96 sd at ν 2.05).
8. **Law-pricer vega kind (DL6).** Default `vega_kind="sigma"` with `vol_basis="model:law:<name>:sigma"` and a
   `vega_definition` diagnostic; alternative: a new `VEGA_KINDS` entry `"law_sigma"` (a core change with units text).
9. **Inadmissible cells (DL5).** Default: raise for the whole call if any cell is inadmissible; alternative
   `on_inadmissible="nan"` (NaN plus a per-cell diagnostic).
10. **D1–D4 figures in P6 (DL9).** Default yes (spec Track D Phase 1); alternative: move to P8 with G1 / V1–V4.
11. **Roughvol defaults.** AR benchmark `iterated_yw` (direct OLS offered); rolling-H window 1000 / min 300 / refresh 20
    on absolute anchors; P-ratio denominator whole-sample ȳ (labelled; expanding reported); zero RV dropped with a
    warning; NaN raises (spec: drop with warning; RF11); scope includes longmemory, `split_sample_H` and the synthetic
    figure suite (spec Phase 4 parts); HAR regressors spec-literal (1/5, 1/20 over 6 / 21 terms; forecasts identical to
    the means, RV-21); `backtest` refits AR / HAR at every origin (`refit_every=1`, spec §6.7); the paper look-ahead
    (whole-sample Ĥ, ν̂) only through `backtest(lookahead="paper")` / `RFSVProvider(lookahead="paper")`, and
    `RFSVForecaster` requires `params_provenance` with given H, ν; log-space forecasters report variance =
    exp(m + v/2). Confirm.
12. **τ_min clamp (GS2).** Default clamp at 1 ACT/365F minute with every clamped cell recorded; alternative: R2 NaN cells
    (`tau_min_minutes=None`) as default.
13. **Surface time axis (GS3).** Canonical ACT/365F τ; `"sessions"` a labelled trading-time mode. Alternative: map
    sessions to calendar τ with an as_of date and a holiday list.
14. **QuoteLadder.** (a) labels (changed in Rev 2): the `QuoteLadder` object's interpolated values are
    "Q-model-free", but `LadderPricer`, its `pricer_spec()` and every seam output (RollResult, blotter, exposure grids)
    carry "Q-model:quote_ladder_sticky_strike" at every state, because the callable is BS sticky-strike at σ_L and Phase 4's
    result types carry one `measure` (QL5). Alternative: widen the Phase 4 types for mixed price / Greek labels (P7);
    (b) interpolant refusal scope: whole ladder (QL3) vs the region the solve uses (realistic deep-ITM node-clean
    ladders fail globally, e.g. 0.5–1.5 L at 5%); (c) deep leg: record bounds + warn, not refuse (refusing at 1e-6
    would reject every ladder starting above ≈ 0.3 L); (d) the `strike_range` protocol extension and the two Phase 4
    edits; (e) tolerance scale max(1e-6·S, half-spread); (f) ladder Greeks allowed as BS sticky-strike [H]; (g) check
    precedence node battery → `interp.slope` → `interp.convexity` → `interp.monotone`, with every failure in `.report`
    (QL3).
15. **Scope moves to P8.** Regimes (GV.C05), G1 / G2 rendering (GV.C04's only acceptance), D5, shadow Greeks in
    surfaces and R6, the HP.C15 P-scenario VaR (the CHANGELOG v0.4.0 pointer said P6; its dependency, GARCH `simulate`,
    lands in P6, so a thin P6 version, P-shocks from `SimulatedGarch` / `RFSVPaths` into `exposure.revalue_scenarios`
    with a VaR quantile and the HP.C15 linearized-vs-full test, is the alternative). These are appended to the plan §4
    Phase 8 bullets at close-out (§12 (25)). Confirm.
16. **`[stats]` environment.** Default: installed into `.venv` with `pandas<3` pinned (pandas arrives with it; the
    `data/io` tests become live there). Alternatives: (a) leave `.venv` unchanged and run the statsmodels oracles with
    the existing Anaconda interpreter (statsmodels 0.14.2), installing `arch` only in a scratch oracle venv; (b) a
    separate scratch oracle venv for both.
17. **`_util/optim.py` (VF16).** Not created in P6 (optimizer private to `volforecast/estimation.py`); P7 may promote it.
18. **Legacy `measures.variance_risk_premium`.** Unchanged and pinned (its provenance strings are outside the label
    vocabulary). Deprecate in favour of `volforecast.vrp`?
19. **EWMA λ (VF15).** Fixed 0.94; QMLE of λ only as [X]. Confirm.
20. **Mean equation (EC10).** Zero / constant only; ARMA deferred. Confirm.
21. **GARCH index convention (MS-32).** `arch` convention everywhere. Confirm.
22. **RVSeries metadata.** No proxy-window / steps-per-day fields: carried in roughvol result metadata; alternative: an
    optional keyword-only field on `RVSeries` (a data-schema change).
23. **Default lags.** Ljung-Box and ARCH-LM default min(10, n//5); KPSS `"auto"` (HFO); ADF autolag AIC with maxlag
    ⌈12(n/100)^{1/4}⌉. Confirm.
24. **statarb `_engle_granger` additive keys (EC7).** `pvalue`, `critical_values_finite` added; the asymptotic
    `critical_values` and the 5% decision unchanged. Confirm, or keep the dict byte-identical.
25. **VRP inputs (§6.2).** `mfiv_asof` is **required** (MFIV results carry no as-of; a stale strip must not pair with a
    fresh forecast); expiries are checked against τ within one calendar day; `settlement="pm"` default, `"am"`
    excludes the expiry-day session. Confirm, or make `mfiv_asof` optional with an `mfiv_asof_unchecked` flag.
26. **`forecast_value` signature (§12 (20)).** Default: a `ForecastResult` in the sigma slot (recorded deviation from the
    frozen functional signature); alternative: `sigma=None` plus a keyword-only `forecast=`.
27. **OLS cluster default (EC3).** `small_sample=None` → CR1 for cluster, no correction for HAC / HC (statsmodels'
    defaults). Confirm.

---

## Appendix A. Golden index (provenance labels)
Labels: **R-exact** (closed form or deterministic replication of a spec / paper number), **Corrected** (the spec number is
wrong; ERRATA id), **Derived** (independently computed, not a spec anchor), **MC** (Monte Carlo target; asserted only
within bands), **Measured** (dlab behaviour, not a golden source). "Arch-checked" = re-run by the architect
(`p6_design/arch_spot.py`).

| id | content | label | where |
|---|---|---|---|
| G-OLS | β, R², classical / HC0 / HC1 / NW L 1–3 / small-sample / cluster / CR1 SEs; VIF, condition numbers, partial R² | Derived (arch-checked β, classical, HC0, NW 2) | §2.4 |
| G-NWLAGS | NW94 / SW / Schwert tables | R-exact | §2.4 |
| G-COV, PSD | panel cov, EWMA diagonal, lrv identity, PSD clip to [[1,.5,−.5],…] | Derived | §2.4 |
| G-BIC | BIC_dec table and argmin (1, 1); ×100 BIC 9899.811 | Derived / MS-32 | §2.4, §0.4 |
| G-ADF-DET, G-EG-DET | deterministic ADF / EG statistics, p, crit, autolag choices | Derived (arch-checked ADF c, lags 2) | §3.2 |
| G-MACK | self-consistency; finite-T crit; MC quantiles and p-values | R-exact (tables) / MC | §3.2 |
| statarb pin | −3.028303823806 / −2.922222732841; 0.37052728581604655 | Measured (bit identity) | §3.2 |
| G-KPSS, G-LB, G-ARCHLM, sizes | hand statistics and p; MC sizes | Derived / MC | §3.2 |
| G-YW | AR(2) recovery, fixtures, iterated forecasts, HAR spec-literal regressors 31.8 / 19.95 (Corsi 27.0 / 18.5; means 26.5 / 19.0 give identical forecasts) | Derived (Rev 2: G28 aligned with RF8) | §3.2, §8.2 |
| G-LAWS | E|z| (M9), κ⁻, moments, mixture moments, skew-normal(−4) | R-exact (M9, GV-07) / Derived | §4.4 |
| G-TT | reading-B constants, ν 2.05 / 3 / 4 / 5 | Derived | §4.4 |
| Normal ≡ BS, mixture ≡ Merton | 2.460608286772217; 3.024690252559403 / 11.885755689628057; σ_total 0.229128784747792 | R-exact (GV-11) | §4.4 |
| Laplace | closed-form prices at s .1414 and 1.4 (arch-checked 93.739248269946); compact OTM forms; Greeks; GV-22 demo | R-exact (GV-06, GV-22, M6) | §4.4 |
| GV-28 deep OTM | relative-error ladder | Corrected (GV-28) | §0.4, §4.4 |
| truncated-t prices, U9 table | K 80/100/120 at ν 3/4/5; T 2 c-sensitivity | Derived | §4.4 |
| smiles, D2 | IV goldens; Laplace − BS D2 values; asymmetry +8.557e-3 | Derived / Corrected (GV-29) | §4.4 |
| G-REC | 5-step GARCH / GJR / EWMA / ARCH paths, loglik 12.773002185258, std-t 12.406807088184 | R-exact (spec §9.1; arch-checked) | §5.4 |
| G-UNC, G-FC, G-NIC, G-EWMA | σ̄², half-life, forecasts, TV, NIC ratio 4, EWMA weights | R-exact (arch-checked σ̄², half-life) | §5.4 |
| G-SCALE | −9210.3403719762 | R-exact (GV-10) | §5.4 |
| G-RECOV | planted GARCH (1e-6, .08, .90), t ν 6, GJR (1e-6, .03, .09, .90); non-slow z_B(33, .01) = 3.6127; slow joint ≥ 57/60, per-parameter 2-SE coverage ≥ binomial lower quantile (0.85 at m 11); measured 0.967 / 0.950 / 0.950, joint 59–60/60 | MC (GV-27; Rev 2 Bonferroni over all cells) | §5.4 |
| G-GV07 | P(z<0) vs κ⁻ forecasts; MC z +0.32 vs +84.8 | Corrected (GV-07 clarification) | §0.4 |
| G-QLIKE, G-MZ, G-DM | hand values (arch-checked normalized mean, MZ a/b, DM_HLN h 1) | Derived | §6.3 |
| G-DMSIZE, G-MZSIZE | 0.0550 vs 0.1067; GLS 0.052 vs levels 0.128 | MC (GV-25, GV-26) | §0.4, §6.3 |
| G-PARK | 2.77420 vs 2.77259; discrete −8.94% | MC | §6.3 |
| G-ROLL | DM_HLN −2.924 / −2.966 | Measured (reader data; sign asserted) | §6.3 |
| G-BRIDGE, G-VRP | σ_BS table, ATM calls, GARCH matched σ; VRP and vol points | Corrected (GV-15, GV-23, HP-21; arch-checked sessions 21 / 1) | §0.4, §6.3 |
| G-STRIP | 0.0402036511 / 0.0400508225 / 0.0400126143 | R-exact (VS-14 / HP-20) | §6.3 |
| G01–G04 | K_q, fGn γ, DH eigenvalues, DH sampling | R-exact / MC | §7.2 |
| G05–G07 | closed loop, offset vs overlap, E1 intercept | MC / Corrected (RV-09) | §7.2 |
| G15–G19, G29 | E10 values, E8 limits, asymptote, quadrature failure, Fig 3.4, Euler | R-exact (RV-02, RV-13) / Corrected (RV-24, RV-22) | §7.2 |
| G20–G23 | f(θ), Table C.1 (arch-checked δ 1/24), bias loop, RV-noise | R-exact (RV-03, RV-04, RV-18) / MC (RV-10) / Derived [X] | §7.2 |
| G08–G14 | kernel identity, weights, masses (arch-checked W(50)), c(H) (arch-checked), E12 constant history, MSEs, correction bias | R-exact (MC1, RV-05, RV-15) / Derived (RV-01) | §8.2 |
| G14b | total-variance bias of the `"paper"` correction 1.017503 / 1.012313 / 1.007600 (Δ 1 / 5 / 20; `"discrete"` exactly 1) | Derived (architect Rev 2, `arch_rev2/tv_bias.py` on venv126) | §8.2 |
| G30, backtest wiring | RFSV through `volforecast.evaluate` on integrated-variance targets; `backtest` P vs an independent per-origin refit loop | Derived (wiring vs `_p6_oracle.evaluation.horse_race_P`) | §8.2 |
| G24–G27 | horse race; V(t); fracdiff; Bartlett SE | MC (RV-11, RV-16) / Corrected (RV-25, RV-26) / R-exact (RV-20) | §8.2 |
| G1–G7 (greeks) | τ_min (arch-checked); Helvia; GV-03 values; clamp cell; Ticket-A package and cells | R-exact (GV-03, GV-08, GV-17; Phase 4 anchors) / Derived | §9.3 |
| G8–G10 | shadow Greeks (arch-checked Δ_sh β −0.8), η coefficient, trailing β | Derived (GV-05) | §9.3 |
| G11–G18 | ladder plug / cap, T4, IVs, parity puts, injections, interpolant and slope refusals, deep bounds; G15 magnitudes are **Measured** (Phase 5 `check_chain`), the check ids and signs are asserted | Derived (DO-20 clarification, DO-28) / Measured (G15) | §10.4 |
| G17b | constructed convex ladder [100, 200, 300] / [300, 205, 175]: m₀ −1.275, min f'' +2.4e-4, slope excess −0.316130; mock co-breach scan 43 / 43 | Derived (architect Rev 2, `arch_rev2/ladder_precedence.py`) | §0.4 DO-28, §10.4 |
| perf | GARCH fit 0.06–0.19 s; lfilter 0.082 ms; DH 51 ms at 1e5; fOU 1.12 ms; bsm 0.038 s / 115,680 cells; law pricer 40 ms / 1000 | Measured | §§4–10 |

## Appendix B. Reader provenance
Scripts (read-only, run with `.venv` numpy 2.5.5 / scipy 1.18.1; none imports `dlab` except the labelled probes), all
under `<scratch>\`:
- `p6_design\econ_volforecast\`: `g01_ols_hac.py` (G-OLS), `g02_adf_mackinnon.py` + `g02_tables.py` (G-MACK; imports
  `dlab.statarb` read-only for the bit-identity measurement), `g03_kpss_lb_archlm.py`, `g04_garch.py` (G-REC, G-UNC,
  G-FC, G-NIC, G-EWMA, G-SCALE), `g05_recovery.py` (G-RECOV), `g06_eval.py` (G-QLIKE, G-DM, G-DMSIZE, G-ROLL),
  `g06b_mz.py` (G-MZ, G-MZSIZE), `g07_bridge_vrp.py` (G-BRIDGE, G-VRP, G-STRIP), `g08_cov.py` (G-COV), `g09_pq_lfilter.py`,
  `g10_adf_det.py` (G-ADF-DET, G-EG-DET), `g11_misc.py` (G-PARK, G-GV07, G-BIC), `vf_oracle.py` (reusable GARCH oracle).
- `p6_design\distributions\`: `d1_laws.py`, `d2_truncation.py`, `d3_pricing.py`, `d4_smiles_greeks.py`, `d5_checks.py`,
  `d6_gl.py`, `d7_payoff_form.py`, `d8_otm_oracle.py`, `d9_relative_xmax.py`, `d10_dlab_iv_probe.py` (read-only probe),
  `d11_tt_gl.py`, `d12_laplace_compact.py` (run from that folder; they import each other).
- `p6_design\roughvol\`: `rvlib.py`, `g1_closed_forms.py` … `g12_misc.py` with outputs `gN_out.txt`.
- `p6_design\greeks_ladder\`: `bsm_oracle.py`, `own_pchip.py`, `ladder_goldens.py`, `ladder_goldens2.py`,
  `ladder_bounds.py`, `ladder_linear.py`, `ladder_otm.py`, `ladder_sticky.py`, `ladder_slope.py`, `errata_evidence.py`,
  `surface_goldens.py`, `package_goldens.py`, `shadow_goldens.py`, `regimes_goldens.py`, `skew_beta.py`; read-only probes
  `dlab_crosscheck.py`, `dlab_checkchain.py`, `perf_probe.py`.
- `p6_inventory\`: `bench_garch.py`, `bench_fgn.py`, `bench_scaling.py`, `bench_fou.py`, `check_goldens.py`,
  `probe_dlab_apis.py` (read-only probe).
- Architect: `p6_design\arch_spot.py` (cross-section re-run listed in Revision 1); Revision 2:
  `p6_design\arch_rev2\ladder_precedence.py`, `ladder_g16.py` (slope / convexity co-breach scan, G16 / G17 / G17b),
  `zb_check.py` (Bonferroni and binomial bounds, HAR regressors), `tv_bias.py` (G14b), and the substitution helpers
  `sub.py` / `subpy.py` with their `pairs*.json` / `pairs*.py` edit records.
- Critics (Revision 1 review): `p6_design\critic\c1_econ_sm.py` (statsmodels 0.14.2 oracle via
  `C:\ProgramData\anaconda3\python.exe`), `c2_dist.py`, `c3_vf.py`, `c4_rv.py`, `fa1_qmle.py` … `fa9_euler_ratio.py`
  (both venvs; `fa2b_warn_seeds.py` re-run by the architect: 36/40 and 17/40 fits warn on scipy 1.11.4).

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


---

## Amendments after review (2026-11-26)

The Phase 6 independent review (five areas, 24 findings: 4 major, 20 minor; all fixed) and its fix round changed the
statements below. The body above is kept as the builders used it; where the body and this section disagree, this
section (and the code, tests and `docs/conventions.md` §11) win. Each item names the sections it amends, the review id
and the regression tests that pin the new behaviour (paths under `src/dlab/tests/`). The review found no new spec
errors, so no ERRATA entries were added.

0. **Header, §1.1, §0.1 execution decision — branch.** Phase 6 was built, reviewed and closed out on the automation
   branch `spec-integration/auto` (which carries the Phase 5 commit 2cc035c, v0.6.0), not on `spec-integration/phase-6`. Every
   "`spec-integration/phase-6`" above reads `spec-integration/auto`. One local commit at close-out, no push.
1. **§4.2 and §0.3 DL4 / DL6 / DL7 — law-pricer Greeks and the mixture quadrature (R2-DIST-1 major, R2-DIST-2).**
   - θ, ρ, ε and `rho_b` are **analytic** at fixed law shape from the share and Q masses accumulated on the price
     nodes (ρ_C = T·K·DF·Q_C, ε_C = −T·S·e^{−qT}·P_C, θ_C = qSe^{−qT}·P_C − rK·DF·Q_C − vega·σ/(2T); puts mirrored;
     the Laplace closed form uses Q(X > k) = ½e^{−abs(k − μ)/β}). They replace the central / Richardson differences
     §4.2 specified (which were step-dependent at small s: ρ, ε off by 0.22 relative at σ 1e-5). Still shape-fixed
     [H]; for the mixture not Merton's θ.
   - At the degenerate kink cells (σ = 0 at the forward; T = 0 at S = K) Δ, θ, ρ, ε are the law's one-sided limits
     through P(Z < 0) (Δ = w·e^{−qT}·I_w with I_C = 1 − P(Z < 0)), not bsm's half convention, and the warnings are
     law-specific. Symmetric laws are unchanged (½).
   - DL4's quadrature gains local zones: every mixture component with 4·sd_n < `panel_width` is integrated on its
     own zone [m_n ± R_n·sd_n] in coordinates relative to m_n. Prices equal Merton within 1e-11·max(S, K) for any
     σ_d > 0 and for δ = 0 (before: 0.99743 with code "ok" against Merton 1.37605 at σ_d 1e-6); the cost no longer
     grows as σ_d shrinks. A δ = 0 comb refuses deep-OTM cells that rest on components lighter than tail_abs/N
     (`tail_bound_exceeded`).
   - Tests: `distributions/test_p6_fix_r2_distributions.py` (`::test_mixture_with_narrow_components_equals_merton`,
     `::test_mixture_quadrature_mass_and_martingale_on_the_pricer_nodes`,
     `::test_narrow_mixture_cost_does_not_grow_as_sigma_d_shrinks`,
     `::test_sigma_zero_forward_kink_greeks_are_the_law_limits`, `::test_expired_strike_cell_delta_is_the_law_limit`,
     `::test_symmetric_law_kink_values_stay_the_half_convention`,
     `::test_normal_law_rho_epsilon_theta_match_bsm_at_small_sigma`,
     `::test_laplace_rho_epsilon_theta_against_oracle_finite_differences`).
2. **§4.1 laws — the t normalizing constant (R2-DIST-3).** −ln B(ν/2, ½) uses an asymptotic series for ν ≥ 100, so the
   StudentT / TruncatedStudentT pdf, `std_t_logpdf` and E|Z| are accurate to rounding up to ν 1e9 (the scipy
   `betaln` route was off by up to 3e-10 for ν 1e5–3e6). QMLE effect ≤ 3e-13 (ν ≤ 500). Tests:
   `distributions/test_p6_fix_r2_distributions.py::test_student_t_density_integrates_to_one_at_large_nu`,
   `::test_std_t_log_constant_against_the_decimal_asymptotic_series`.
3. **§0.3 VF11 / VF12 and §6.2 `forecast_value` — the stale-origin rule in the bridge (R3-VF-01 major).** The dated
   branch `forecast_value(..., asof=, expiry=)` now applies the VF12 origin rule that `expected_total_variance`, the
   providers and the VRP already used. New keyword-only argument `max_stale_sessions=3` (after `weekmask`, before
   `greeks`; the positional signature is unchanged):
   `forecast_value(S, K, T, r, forecast, q=0.0, right="call", *, sessions=None, asof=None, expiry=None, holidays=(),
   weekmask="1111100", max_stale_sessions=3, greeks=False, order=1)`.
   - A dated origin after asof raises ValueError naming `forecast` (a point-in-time leak that was accepted silently).
   - g = `busdays_between(origin, asof, inclusive="end")`; 0 < g ≤ `max_stale_sessions` uses
     TV = total_at(g + n) − total_at(g) (Fri data, Mon asof, Wed expiry: 5e-6 on v_h = h·1e-6); g above the maximum
     raises naming `asof`; g + n > H raises naming `sessions`; an integer origin means g = 0.
   - New diagnostics `gap_sessions` and `stale_origin` (0 / False on the `sessions=n` path, which still counts n from
     the forecast's own origin and trusts the caller).
   - Tests: `volforecast/test_p6_fix_r3_volforecast.py` (`::test_stale_origin_fri_data_mon_asof_wed_expiry`,
     `::test_origin_equal_to_asof_is_not_stale`, `::test_stale_origin_over_a_holiday_gap`,
     `::test_origin_after_asof_raises_naming_forecast`, `::test_gap_above_max_stale_sessions_raises_naming_asof`,
     `::test_stale_origin_needs_horizon_g_plus_n`, `::test_max_stale_sessions_validated`,
     `::test_integer_origin_counts_from_asof`, `::test_sessions_branch_counts_from_the_origin`); the GV-23 calendar
     rows of `volforecast/test_bridge.py` build the flat forecast with origin = asof.
4. **§0.3 VF3 / VF4 and §5.3 — constant series and the look-ahead count (R3-VF-02, R3-VF-03).** "A constant series
   (RMS 0) raises" becomes: any series with zero sample variance (`np.ptp(r) == 0`, either mean equation) raises
   naming `returns`, and so does constant abs(r) under `mean="zero"` (the likelihood is flat along
   ω = c²(1 − α − β)). `n_backcast_lookahead` is n for `init="sample_var"` also in `EWMAForecaster` and in the
   non-finite-optimizer `FitResult` (it was min(75, n)). Tests:
   `volforecast/test_p6_fix_r3_volforecast.py::test_constant_nonzero_series_raises_naming_returns`,
   `::test_constant_absolute_returns_zero_mean_raises_naming_returns`, `::test_ewma_forecaster_lookahead_follows_init`,
   `::test_nonfinite_fit_lookahead_follows_init`.
5. **§2.1 `wald_test` — the singular-restriction rule (R1-ECON-01 major).** NaN statistic and p-value with
   `code="restriction_cov_not_positive_definite"` whenever R V R' is **numerically singular**, not only when its
   smallest eigenvalue is ≤ 0: R V R' is scaled by D^{−1/2}(·)D^{−1/2} with D = diag(abs(R)·abs(V)·abs(R)'),
   eigenvalues ≤ 100·max(q, k)·eps count as zero, and for `cov="cluster"` the rank is capped at G − 1 (the G score
   sums add up to X'e = 0). New diagnostic `rvr_rank`. Before: W 7.18e16, p 0 on a G = 3, q = 3 cluster test.
   Limitation: a legitimately near-singular test is reported NaN. Tests:
   `econometrics/test_p6_fix_r1_econ.py::test_wald_with_more_restrictions_than_cluster_rank_is_nan_with_a_code`,
   `::test_wald_on_a_rounding_singular_restriction_within_the_cluster_rank_is_nan`,
   `::test_wald_with_restrictions_within_the_cluster_rank_is_unchanged`,
   `stats_oracles/test_sm_regression.py::test_wald_singular_cluster_constraints_flagged_like_statsmodels`.
6. **§2.1 `ols` and §0.3 EC3 — cluster `use_t` (R1-ECON-02).** With `cov="cluster"` and `use_t=True` the t
   reference has G − 1 degrees of freedom (statsmodels' `df_resid_inference`, and `wald_test`'s F df), not n − k.
   New diagnostic `pvalue_df` (n − k for the other t references, None for the normal reference). Defaults
   (`use_t=None`) unchanged. Tests: `econometrics/test_p6_fix_r1_econ.py::test_cluster_use_t_uses_g_minus_1_degrees_of_freedom`,
   `::test_pvalue_df_is_recorded_for_the_other_references`,
   `stats_oracles/test_sm_regression.py::test_cluster_use_t_pvalues_use_g_minus_1_df`.
7. **§8.1 `backtest` — `target="var"` uses variance-level benchmarks (R4-02).** With `models=None` and
   `target="var"`, the default benchmarks are the σ²-level regressions `ar5-var`, `ar10-var`, `har-var`
   (`space="var"`), the Table 5.2 protocol of spec §3.7; the table headers say "Table 5.1 layout" / "Table 5.2
   layout" / "integrated-variance target". Test:
   `roughvol/test_p6_fix_r4_roughvol.py::test_var_target_default_benchmarks_are_variance_level_regressions`.
8. **§8.1 `RFSVForecaster` — `scaling_deltas` (R4-05).** At least 3 distinct positive integers, checked at
   construction with a ValueError naming `scaling_deltas` (before: 2 were accepted and `fit_scaling` failed at the
   first anchor naming `deltas`). Tests: `roughvol/test_p6_fix_r4_roughvol.py::test_two_scaling_deltas_raise_at_construction_naming_scaling_deltas`,
   `::test_three_scaling_deltas_are_accepted_and_used`.
9. **§0.3 RF7 / VF7 (b) — a failed trailing scaling fit (R4-06).** A trailing H window on which `fit_scaling`
   raises (e.g. a constant window, m(q, Δ) = 0) gives an all-NaN `ForecastResult` for that origin with code
   `scaling_fit_failed` (message recorded, failure cached) and the run continues; the whole-sample
   `lookahead="paper"` fit still raises, naming `rv`. Tests:
   `roughvol/test_p6_fix_r4_roughvol.py::test_constant_trailing_window_gives_nan_with_code`,
   `::test_backtest_continues_past_degenerate_trailing_windows`,
   `::test_paper_lookahead_on_a_constant_series_raises_naming_rv`.
10. **§8.1 / §8.2 — the AR refit fast path and the rolling-H performance row (R4-01 major).** `ARForecaster` refits
    use a per-origin Yule-Walker fast path (`benchmarks._yw_window`, a float-only row recursion) equal to `fit_ar`
    (which still routes through `econometrics.timeseries_tests.yule_walker`) to rtol 1e-12, with the RF8 near-unit-root
    warning kept. The §8.2 row "rolling-H backtest, refresh 20, N 3500 within 20 s" is now timed as the **best of at
    most two runs** at the unchanged 20 s bound (documented in the test docstring); measured run-to-run range on the
    owner laptop (hybrid cores) 7.6–22 s idle, 18.2 s alone after the fix; the serial numpy 1.26 floor verify run still failed it at
    26.4 s best of two. This is a mild loosening pending the
    owner's explicit acceptance (CHANGELOG v0.7.0 open owner decisions). Tests:
    `roughvol/test_p6_fix_r4_roughvol.py::test_ar_forecaster_yw_equals_fit_ar_and_a_toeplitz_solve`,
    `::test_ar_forecaster_constant_window_still_raises_naming_y`,
    `::test_ar_forecaster_near_unit_root_window_keeps_the_rf8_warning`, `::test_kernel_stack_rows_equal_kernel_table`,
    `roughvol/test_rolling_h.py::test_rolling_h_backtest_n3500_within_20_seconds`.
11. **§8.3 figures and notebook (R4-03, R4-04).** `RoughAutocovData` gains `loglog_curvature` and
    `loglog_curvature_t`; the Fig 3.1–3.3 caption reports the computed quadratic term instead of the claim that a
    power law "would be straight" (the figure's own log-log R² 0.982 exceeded the E8 R² 0.973). The data-gated
    branch of `notebooks/rough_volatility.py` reads `$DLAB_RV_CSV` with the standard-library `csv` module into an
    `RVSeries` (not through `data.io.rv_series_from_pandas`): pandas stays confined to `dlab/data/io.py`. Tests:
    `viz/test_roughvol_plot_data.py::test_autocov_caption_reports_the_computed_curvature_not_a_claim`,
    `viz/test_rough_volatility_notebook.py::test_notebook_never_imports_pandas`.
12. **§9.2 and §0.5 label table — `ShadowDisplayGreeks` (R5-01).** `ShadowGreeks.to_display` returns
    `ShadowDisplayGreeks`, a frozen `greeks.units.DisplayGreeks` subclass with a validated read-only per-key
    `measures` mapping built from `units.DISPLAY_SOURCES`: delta and gamma display keys carry
    (`greeks_measure`, `"P"`), vega / vanna / volga keys (`greeks_measure`,). Before, the shadow display values had
    no label. The class is reachable as `dlab.greeks.shadow.ShadowDisplayGreeks` but is not in `shadow.__all__`
    (the §12 export list is unchanged; owner question, default unchanged). Tests:
    `greeks/test_shadow.py::test_display_values_carry_the_mixed_label_of_their_source`,
    `::test_shadow_display_refuses_missing_or_malformed_labels`.
13. **§0.2 D-inf — bool refusal (integration step, R2-DIST-5).** "bools are refused where a number is required" is
    implemented in the Phase 6 modules and in `dlab.greeks.bsm` (`price`, `greeks`, `black76`, `_d12`) through the
    new shared helper `dlab._util.arrays.as_real_array` (`distributions.pricing._as_real` is an alias); Phase 2 had
    documented bools as accepted 0 / 1 (`bsm.price(True, 100, …)` returned 2.9e-233). The other Phase 2–5 engines
    still accept bools through `as_float_array`: an accepted deviation pending the owner's choice. Tests:
    `greeks/test_p6_fix_bsm_bool.py`, `distributions/test_p6_fix_r2_distributions.py::test_law_price_refuses_bool_inputs`,
    `::test_smiles_refuse_bool_inputs`.
14. **Test-only changes (no contract statement changed).** The surfaces performance guard (§9.3) is
    max(1 s, 20 × the interleaved bsm time), still 1 s on an idle machine (R5-02,
    `greeks/test_surfaces_perf.py::test_package_surface_241_by_120_at_order_3_within_one_second`); the law-pricer
    Greeks / smile guard takes the best of 2 runs (R2-DIST-4, `distributions/test_law_perf.py::test_greeks_and_smile_cost_stay_bounded`);
    the two fresh-interpreter import tests of `infra/test_p6_imports.py` are marked slow (R5-03); boundary tests
    were added for GS7's 5-pair warning (R5-04), the G18 positive deep-put lower bound (R5-05) and the Book-path
    R2 / vol-rounding branches of `book_surface` (R5-06); the D2 legend moved below the panels (R2-DIST-6).
