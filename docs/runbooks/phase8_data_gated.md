# Runbook: Phase 8 data-gated checks

**Status:** final (2026-11-30, Phase 8 close-out, v0.9.0); G0 draft 2026-11-30. Phase 8 (reference replications
and research labs) ships the code paths below and tests them on synthetic data and on the papers' own numbers. The
runs on real data wait for a human to supply the data (Phase 8 interface contract §1.5 and §14; the contract is
archived as `docs/contracts/phase8_contract.md`; the TRACEABILITY row is TR-P8-46, the post-plan backlog TR-P8-45).
This runbook says:
- what to collect, where to put it, how to run each check and how to read the result (sections 1–4 and 9);
- the ERRATA id map fixed at G0 (section 5);
- the G0 re-verification record of the upstream APIs Phase 8 relies on, the owner-question record and the G0
  baselines (section 6);
- the TRACEABILITY Phase 8 closure list and the G10 pin edits (section 7);
- the test-oracle additions made during the build waves (section 8);
- the PDFs still needed (section 10).

**Units.** Prices, strikes, spots and forwards: currency per share. Rates and lognormal vols: decimal annualized,
ACT/365F. Bachelier σ_N: price units per √year (ACT/365F); the 1900 paper's units (calendar days, the 365/307
trading-day factor, centimes) appear only in `dlab.bachelier.{carry, estimation, replication}` through named
converters. Markowitz μ and E: decimal per input period, V decimal² per period (no implicit annualization). statarb κ:
per bar and per year (dt explicit). VaR: currency for the whole position, horizon in sessions and in ACT/365F years.

| section | data needed | skipped test that becomes live | owner of the test |
|---|---|---|---|
| 1. Bachelier 1900 data | the 1894–1898 Rente observed columns; translator errata pp. 44–45; a proxy calibration series; desk adapters | none committed at G0 (builders B1 / B2 name any `data-gated` test here at G10) | lead / next owner of the data |
| 2. Markowitz real universes | U1 / U2 / U4 / U6 return panels | none committed at G0 | lead / next owner of the data |
| 3. Heston (1993) clean paper | a clean copy of the paper (Fig 4 "12.82", Knoch 1992 provenance) | none committed at G0 | lead |
| 4. statarb cross-section | a survivorship-free, point-in-time equity universe; the Avellaneda-Lee (2010) PDF | none committed at G0 | lead / next owner of the data |
| 9. Track A, V5, VaR backtests | option panels with Greeks at t0 (A7 / A8), a VRP-by-maturity panel, a P&L history for Kupiec / Christoffersen | none committed at G0 | lead / next owner of the data |

A harness added for these checks uses a skip reason that starts with "data-gated" and names this runbook (contract
§13.4; `infra/test_p8_test_hygiene.py` scans every Phase 8 test file for it). At close-out no Phase 8 test is skipped as
data-gated: the builders wrote no harness that needs real data, so the "none committed" entries of the table above are
final. The 7 skips of the numpy 2.x suite are the cvxpy backend ("missing extra: cvxpy") and earlier phases'
data-gated tests.

General rules for all data sections:

- **Point in time.** Every input is as of one stated instant (`asof`, UTC). Nothing observed later may enter
  (docs/conventions.md §7; contract §0.5 point-in-time rules). Rolling statarb estimates use trailing windows only.
- **Provenance.** Record next to the fixture the source, the retrieval date, the vendor field names and the calendar.
  Never commit data whose licence forbids redistribution: commit the transcription you may keep and the provenance
  record, and leave the raw file out.
- **No tuning.** Do not adjust filters, windows, bands or tolerances to make a check pass. A mismatch is a finding:
  report it with the diagnostics.
- **Survivorship.** Universes are taken as supplied; `diagnostics["survivorship"]` says "universe as supplied;
  survivorship not checked" (contract §0.5 (5)). A survivorship-free universe is part of the data request, not a
  library feature.

## 1. Bachelier (1900): observed Rente columns, the 16.13 misread, translator errata, calibration data

**Purpose.** `dlab.bachelier.replication.reproduce_1900()` computes every table value from the paper's formulas and
tags it "calculated"; the paper's observed columns are never fabricated or used as targets (contract BA11). With the
1894–1898 French Rente observed columns transcribed, a data-gated test compares calculated with observed rows and
reports the differences (no tolerance tuning). Open items: U8, the printed a = 16.13 (computed a = 5√t; ERRATA BA-06,
BA-26) and the translator errata on pp. 44–45 of the English edition (PDF not in the repository); U6 proxy calibration
data for `bachelier.estimation` (data ≤ origin only); U5 desk adapters (a normal-vol quote feed).

**Data.** A transcription of the paper's observed columns with page and table references; the English edition's
errata pages; for calibration, a daily price series of a low-volatility instrument with its calendar.

**Read.** Per row: calculated value, observed value, difference, and the BA ids that explain known gaps.

Sources: SPEC_bachelier_1900 §3, §7 (U5, U6, U8), §9; catalog BA.C13, BA.C15; ERRATA BA-06, BA-08, BA-26.

## 2. Markowitz (1952): real-data universes

**Purpose.** Run `dlab.meanvar` (moments from a (T, N) panel of simple returns, the long-only frontier with KKT-checked
SLSQP points and the analytic endpoint) on the spec's real-data universes U1 / U2 / U4 / U6 and report the frontier,
the corner portfolios and the diversification analytics.

**Data.** Monthly or daily simple returns per asset, aligned on one calendar, with the asset names; the period
convention of the returns (no implicit annualization: `annualize` takes the period count explicitly, MK-10).

**Read.** `FrontierResult.status` per point (`"polished"` expected; any `"failed"` is a finding), the KKT residuals,
the corner list and `effective_n_holdings`.

Sources: SPEC_markowitz_1952 Phases 1, 2, 4, §7 (U1, U2, U4, U6); catalog MK.C01–MK.C03, MK.C08, MK.C09; ERRATA MK-07,
MK-08, MK-10, MK-25.

## 3. Heston (1993): clean-paper verification

**Purpose.** Phase 8 reproduces Table 1 and Figures 1–4 with S = 100 assumed (not printed) and reads the caption
anchors per HP-05 / HP-06. A clean copy of the paper settles the Fig 4 "12.82" print (read as 2.82, UNVERIFIABLE) and
the Knoch (1992) provenance of the parameter set.

**Data.** A clean scan of Heston (1993), Table 1 and Figures 1–4 with captions.

**Read.** Compare printed and computed caption anchors (7.10% / 7.04% / 7.07%; $2.83 / $2.81 / $2.82) and the figure
axes; record any further misprint as a new ERRATA entry.

Sources: SPEC_heston_pq_box_rates §4.0–§4.4, §9 Group 3; catalog HP.C03, HP.C17; ERRATA HP-03, HP-05 … HP-08, HP-12,
HP-34.

## 4. statarb: a real cross-section; the Avellaneda-Lee (2010) PDF

**Purpose.** Run `statarb.factors` (correlation PCA, the Marchenko-Pastur factor count, eigenportfolios, residuals,
the OU fit and the rolling s-score) and the band signals on a real, survivorship-free, point-in-time equity
cross-section. The Avellaneda-Lee specifics (weights, bands 1.25 / 1.25 / 0.75 / 0.50, κ > 252/30, 60-session
window, 15 factors) are UNVERIFIED presets (`"al2010_unverified"`) until the paper is in hand; there are no AL results
to replicate before then.

**Data.** Daily total returns for a fixed universe with membership as of each date (delisted names included); the AL
(2010) PDF.

**Read.** `FactorCount` margins (MS-40: the plain edge admits pure-noise factors in ≈ 8.5% of N 100 / T 500 samples),
the κ̂ distribution (MS-39: short-window κ̂ is biased up), the band-signal counts. Signals are positions only: no P&L,
costs or borrow (the backtest harness is Deferred).

Sources: SPEC_DERIVATIVES_LAB §3.11, §6.11; catalog MS.C31, MS.C32; ERRATA MC15, MS-39, MS-40.

## 5. ERRATA id map (fixed at G0, 2026-11-30)

Re-derived from the `**XX-NN**` entry headings at line start of `specs/ERRATA.md` on the Phase 7 close-out commit
(v0.8.0; 309 numbered entries; no duplicates, no gaps). Highest headings: GV-30, RV-27, MS-38, DO-28, HP-33, VS-24,
ME-28, BS-25, GP-27, MK-24, BA-25. Next free ids: BA-26, MK-25, HP-34, MS-39, GV-31 (and RV-28, DO-29, VS-25, ME-29,
BS-26, GP-28). The Phase 7 close-out consumed no id after the drafting-time register (its fix round added
review-round clarifications only), so the map is the identity:

| drafted | assigned |
|---|---|
| BA-26 … BA-28 | BA-26 … BA-28 |
| MK-25 | MK-25 |
| HP-34 | HP-34 |
| MS-39 … MS-40 | MS-39 … MS-40 |
| GV-31 … GV-34 | GV-31 … GV-34 |

The entries are in `specs/ERRATA.md` "Phase 8 additions (2026-11-30)", all with the register verdict
`ADDITIONAL (H/M/L)`; the register now has 320 numbered entries (Additional column 169 → 180: BA 11 → 14, MK 13 → 14,
HP 18 → 19, MS 25 → 27, GV 16 → 20). Every number was re-measured at G0 on both stacks with independent numpy / scipy
scripts (kept with the build scratch files, outside the repository). Where the ERRATA text differs from the contract's
§0.4 drafting digits the ERRATA text governs: MS-40 q = N/(T − 1) gives λ+ 2.0957 (drafting 2.0953); GV-31 corrected
form on the re-run stream D 0.0019, p 0.87 (drafting D 0.0025, p 0.56). `tools/trace_check.py` only validates that a
cited id exists, so this map is the record of which id means what. The IMPLEMENTATION_PLAN header count ("309 as of
Phase 7") and §1.4 additional count (169) are updated by the lead at G10 (320 / 180).

## 6. G0 re-verification record, owner questions and baselines

**Upstream APIs.** Every item of contract §0.6 was re-read on the Phase 7 close-out commit (v0.8.0) by a scripted
read-only `inspect` probe on both venvs (kept with the build scratch files, outside the repository). Every signature,
field list, constant, order and pin matched the 7d54a27 reading. Precisions recorded in the contract (§0.6 G0 note):
- `HestonParams.replace(measure=…, lam=…)` raises (fix round R3-HMC-02); parameter overrides use
  `replace(kappa=…, …)`, measure changes `to_p` / `from_p`;
- `heston.price_grid(greeks=True)` returns grid Greeks; v0-clustered re-solves are recorded in
  `diagnostics["v0_clusters"]`;
- `vol.surface.skew_spot_vol_beta` raises naming `K` on non-positive total variance; `SkewBeta` fields `rule, tau,
  K, k, skew, beta, measures, units`;
- `dlab.__all__` order: `…, "roughvol", "calibration", "rates", "Option", …, "__version__"`; `meanvar`, `bachelier`
  go right after "rates" at G10;
- `compat.require_extra` takes the module name (`"cvxpy"` → extra `opt`, `"matplotlib"` → extra `plot`).

**numpy / scipy APIs (contract §1.1), both venvs.**

| API | numpy 2.5.5 / scipy 1.18.1 | numpy 1.26.4 / scipy 1.11.4 |
|---|---|---|
| `special.erfcx` | yes | yes |
| `optimize.minimize(method="SLSQP")` with constraint jacobians | yes | yes |
| `optimize.brentq`, `optimize.linear_sum_assignment` | yes | yes |
| `integrate.quad` | yes | yes |
| `stats.kstest`, `stats.skew`, `stats.{binom, nbinom, geom, hypergeom, betabinom}` | yes | yes |
| `np.quantile(method="inverted_cdf")` | yes | yes |
| `np.random.Generator.spawn` | yes | yes |

Extras: the project venv has matplotlib 3.11.2, pandas 2.3.3, hypothesis 6.170.17, statsmodels 0.15.0, arch 9.0.0; the
numpy-1.26 floor venv has none of them (their tests skip there). Neither venv has cvxpy, mpmath, plotly or networkx
(the cvxpy backend tests skip with "missing extra: cvxpy").

**Owner questions q22 / q24 (G0 blocking; recorded 2026-11-30).** The owner's standing instruction for this run
authorizes the documented default of every owner question without waiting for an answer. q22 → default: none of the
Phase 7 "owner-gated, default P8" items is built in Phase 8 (post-plan backlog). q24 → default: `vol.implied_vol` is
not converted to R1 / D-inf in Phase 8 (the asymmetry with `implied_normal_vol` is documented). Every such item is
therefore **owner-gated, pending (q22 / q24 defaults in force, 2026-11-30)** (section 7); no wave 3b builder is needed, and plan
deviation (15) cites this decision date.

**G0 changes to existing files.**
- Stubs (`__all__ = ()`, docstring "Phase 8 <builder> stub"): `models/bachelier.py` (B1), imported last by
  `models/__init__.py` with `"bachelier"` appended to `models.__all__`; `distributions/{catalog, relationships,
  sampling}.py` (B8), imported by `distributions/__init__.py` after `smile` (no names exported until G10).
- Pin edits: `"bachelier"` appended to `MODELS_P5` (`tests/infra/test_p5_imports.py`) and `MODELS_ALL`
  (`tests/infra/test_p7_imports.py`); `"catalog", "relationships", "sampling"` appended to `SUBMODULES` and
  `SUBMODULE_NAMES["distributions"]` (`tests/infra/test_p6_imports.py`). `"bachelier"` is deliberately **not** added to
  the P5 `SUBMODULE_NAMES`: `test_no_package_reexports_a_function_under_a_submodule_name` asserts those names are absent
  from `dlab.__all__`, which lists the `dlab.bachelier` package from G10; the namespacing of `dlab.models.bachelier`
  is checked by `infra/test_p8_imports.py` at G10.
- New empty packages `dlab.meanvar`, `dlab.bachelier` (docstring, `__all__ = []`); test packages `tests/bachelier`,
  `tests/meanvar`, `tests/identification`, `tests/regimes`, `tests/dgraph`, `tests/risk`.
- The seven hygiene scans (`tests/bachelier/test_bachelier_hygiene.py` with the shared Phase 8 helpers,
  `tests/meanvar/test_meanvar_hygiene.py`, `tests/statarb/test_statarb_p8_hygiene.py`,
  `tests/regimes/test_regimes_hygiene.py`, `tests/identification/test_identification_hygiene.py`,
  `tests/dgraph/test_dgraph_hygiene.py`, `tests/risk/test_risk_hygiene.py`) with the G-gate vacuity skips ("G10:
  <modules> not landed yet", also while a module is still a G0 stub), deleted at G10.

**Baselines (full suite, `-p no:cacheprovider -W error::RuntimeWarning --strict-markers`, at G0).**

| venv | passed | skipped | other |
|---|---|---|---|
| numpy 2.5.5 / scipy 1.18.1 | 18630 | 13 | 0 failed (25 min) |
| numpy 1.26.4 / scipy 1.11.4 | 18249 | 52 | 0 failed (28 min) |

Against the Phase 7 close-out (18618 / 6 and 18237 / 45): +12 passed (the hygiene self-checks and the scans that
already have files to read) and +7 skipped (the seven G-gate vacuity skips) on each venv. `tools/trace_check.py` is
green on both venvs.

**Close-out (2026-11-30, after the review / fix round; same flags, slow tests included).** numpy 2.5.5 / scipy 1.18.1:
22077 passed, 7 skipped, 0 failed; numpy 1.26.4 / scipy 1.11.4: 21573 passed, 70 skipped, 0 failed; `-m stats_oracle`
136 passed. The seven G-gate vacuity skips were deleted at G10 (`assert_landed` now fails instead of skipping).

**Owner questions q22 / q24 at close-out.** The defaults stand (nothing owner-gated from Phase 7 is built;
`vol.implied_vol` is not converted). Because the owner has not answered them, the items are recorded as
**owner-gated, pending** in `docs/TRACEABILITY.md` (TR-P7-38, with pointers from TR-P5-48 and TR-P6-40) and in
`CHANGELOG.md` v0.9.0 "Open owner decisions"; the plan is marked complete with that note.

## 7. TRACEABILITY Phase 8 closure list and G10 pin edits

**Census.** `grep -n "P8" docs/TRACEABILITY.md` on the Phase 7 close-out commit. Every hit is assigned below to a
TR-P8 row of contract §12.3 (the row names are the suggested ones; the lead numbers them at G10) or to the Deferred
list with a reason.

| hit | content | assigned to |
|---|---|---|
| TR-P5-48 (partial) | capped-swap mid-life MTM wiring and swap vega into `exposure` (via TR-P7-38) | owner-gated, pending (q22 default in force, 2026-11-30); the row stays `partial` with the pointer |
| errata paragraph (P6) | GV-04, GV-13, GV-21 move to P8 (TR-P6-41) | GV-04 → TR-P8 regimes (GV.C05); GV-13, GV-21 → TR-P8 graph + A10 (GV.C16) |
| errata paragraph (P6) | GV-30 sticky-delta wiring moved to P8 (TR-P7-38) | owner-gated, pending (q22 default in force) |
| TR-P6-41 (planned P8) | Track A lab; Track D graph + A10; D5; regimes G3 / G4; G1 / G2 rendering and V1–V4; shadow Greeks in surfaces + R6; HP.C15 VaR; meanvar; statarb factors / cointegration; EC7 OLS move | closed → TR-P8 rows: Track A panel / identification / synthetic (GV.C10–C11; **GV.C12 A8 deferred, data-gated**); graph + A10 (GV.C16); D5; regimes (GV.C05); G1 / G2 rendering (GV.C04); V1–V4; shadow surfaces + R6 (GV.C08); P-scenario VaR (HP.C15); meanvar rows (MK.C01–C16); statarb factors (MS.C31) and cointegration / s-score (MS.C32); EC7 OLS move (MS.C33 part, `ols_multi`) |
| errata paragraph (P7) | the MS-31 fix in `monte_carlo.price` is P8 (TR-P7-38) | owner-gated, pending (q22 default in force) |
| errata paragraph (P7) | HP-05 … HP-08, HP-12 belong to Table 1 / Figs 1–4, moved to P8 (TR-P7-40) | TR-P8 Heston-93 constant + cumulants (HP.C03) and density + Figs 1–4 (HP.C17) |
| TR-P7-28 (implemented) | "the chart is P8" (SE-ladder chart) | TR-P8 MASTER Phase 4 charts (`viz.mc_lab.mc_se_ladder_data`, B4) |
| TR-P7-38 (planned P8) — P8 part | the MASTER Phase 4 charts (SE-ladder chart, Merton IV-smile figure); HP.C15 P-scenario VaR; the HP Phase 4 report templates | TR-P8 MASTER charts (B4); TR-P8 P-scenario VaR and HP Phase 4 templates (B9; box deviation by tenor = P7 `viz.calibration.cal_box_curve_data`; VRP history template over P6 `vrp_rows`) |
| TR-P7-38 — owner-gated part | sticky-delta / sticky-moneyness wiring into `attribution`, `exposure`, `structures`; smile-aware Greek surfaces along the spot axis; multi-expiry (K, T) quote ladders; mixed price / Greek labels at the PackagePricer seam (QL5); the three-bucket recalibration; capped-swap mid-life MTM (VS.C13) and swap vega into `exposure` (VS.C14); `vol.implied_vol` R1 / D-inf (q24); the MS-31 fix in `monte_carlo.price`; the T-bill money-market BEY; `BSMarksPricer` forwarding `strike_range`; SABR registration in `dlab.api` / `exposure.pricing.MODELS`; a `FellerWarning` from pricing; display keys for `parallel_var` / `parallel_vol` (P7 q15; omitted from contract §14's list, added here); the Option K ≤ 0 core change (contract §14) | **owner-gated, pending (q22 / q24 defaults in force, 2026-11-30)**; post-plan backlog |
| TR-P7-40 (planned P8) | Heston (1993) Table 1, Figs 1–4, CF → density, CF cumulants | closed → TR-P8 Heston-93 rows (HP.C03, HP.C17) |
| spec map GREEK_PNL | "sticky-delta → P8 / owner" | owner-gated, pending (q22 default in force) |
| spec map GREEKS | G1 / G2 rendering and V1–V4 → P8; relationships / A10, A6 identification lab; smile-aware surfaces; shadow Greeks in surfaces; A7 real-data lab; graph, regimes G3 / G4, dashboards | TR-P8 rows (rendering, V1–V4, graph + A10, Track A, shadow surfaces, regimes, dashboards); smile-aware surfaces → owner-gated, pending (q22 default in force); A7 → data-gated (section 9) |
| spec map DERIVATIVES_LAB | P8 cells incl. the Phase 4 charts | TR-P8 statarb factors / cointegration, MASTER charts, Kalman-vs-OLS β tracking demo |
| spec map HESTON_PQ_BOX | P8: Table 1 / Figs 1–4; HP.C15 VaR side; report templates | TR-P8 Heston-93 rows; P-scenario VaR + templates |
| spec map BACHELIER_1900 | P8 × 4 | TR-P8 Bachelier rows (BA.C01–BA.C19) |
| spec map MARKOWITZ_1952 | P8 (Phases 1, 2, 4); Phase 3 deferred | TR-P8 meanvar rows; Phase 3 stays deferred |

**Outcome at close-out (row numbers fixed at G10).** Bachelier TR-P8-01 … TR-P8-14; meanvar TR-P8-15 … TR-P8-22;
Heston-93 TR-P8-23 (Table 1, cumulants) and TR-P8-24 (density, Figs 1–4); MASTER charts TR-P8-25; statarb TR-P8-26
(factors), TR-P8-27 (cointegration / s-score), TR-P8-28 (EC7 move, `ols_multi`), TR-P8-29 (β tracking demo and
figures); Track A TR-P8-30 … TR-P8-33; regimes TR-P8-34; G1 / G2 TR-P8-35; shadow surfaces TR-P8-36; graph + A10
TR-P8-37; D5 TR-P8-38; V1–V4 TR-P8-39; dashboards and living docs TR-P8-40; P-scenario VaR TR-P8-41; HP Phase 4
templates TR-P8-42; `_p8_oracle` TR-P8-43; imports / labels / contract / hygiene TR-P8-44; post-plan backlog TR-P8-45;
data-gated TR-P8-46. TR-P6-41 and TR-P7-40 are `implemented` with these pointers; the owner-gated part of TR-P7-38
(and the pointers in TR-P5-48, TR-P6-40, the P6 / P7 errata paragraphs and the GREEK_PNL / GREEKS spec-map cells) is
**owner-gated, pending** rather than "deferred (owner default)", because q22 / q24 took their defaults without an owner
answer. The Phase 8 errata-coverage paragraph in TRACEABILITY was checked by script at close-out
against the Errata column of every row it names.

**MASTER (SPEC_DERIVATIVES_LAB §8) Phase 4 deliverables, one line each.**
- Heston Figures 1–4 with Table-1 parameters → TR-P8 Heston-93 density + Figs 1–4 (B4).
- The Hagan local-vol smile-dynamics demonstration (§4.12) → accounted for by TR-P7-04 (smile-dynamics β rules) and
  TR-P7-19 (SABR backbone); the local-vol FDM Hagan figures stay on the plan Deferred list ("local-vol FDM (Hagan
  figures)").
- Merton IV-smile generation → TR-P8 MASTER charts (`mc_merton_smile_data`, B4; MS-37 wing rule).
- GARCH BIC heatmap on user data → data-gated (P6 plot data as text, TR-P6-20; phase6 runbook).
- Kalman-vs-OLS β tracking demo → TR-P8 statarb (`viz.statarb.sa_hedge_tracking_data`, B5).
- Variance-reduction SE-ladder chart → TR-P8 MASTER charts (`mc_se_ladder_data`, B4; MS-38 ordering).
- 0DTE Greek-surfaces-vs-hours stress module → deferred (plan "0DTE module").
- Exposure reporting (SQL schema + Flask endpoints) → deferred (application layer; `to_record()` rows ship with
  labels).

**GREEKS (§8) Phase 4 deliverables, one line each.**
- Interactive relationship graph linked to the D-figures → static graph built (TR-P8 graph, B8); the interactive /
  clickable graph → deferred (DG5, q20).
- Regime figure G4 and flip map G3 → TR-P8 regimes (B7; GV-04, GV-34).
- The cause → effect dashboards for Tracks D and V → TR-P8 dashboards (`dg_dashboard_data`, `vf_dashboard_data`, B8;
  q33).
- S6-shaped tables on available data (A1–A2) → data-gated (U4; identification items labelled "approximation of S6").
- Living docs (`higher-order-greeks.md`, `distributions-lab.md`, `volatility-forecasting.md`,
  `greek-pnl-identification.md`) → TR-P8 living docs (lead, G10).
- Optional Flask endpoints for surfaces and explain → deferred (application layer).

**Tail / exact-order pins the G10 exports break (re-scan of `tests/infra/test_p3…p7_*.py` on the close-out commit).**

| pin | why it breaks at G10 | planned G10 edit |
|---|---|---|
| `test_p7_imports.py::test_dlab_exports_calibration_and_rates_after_roughvol` | asserts `order[i + 3] == "Option"` | `order[i + 3: i + 5] == ("meanvar", "bachelier")` then `"Option"` |
| `test_p7_imports.py::test_attribution_appends_the_recalibration_names_and_imports_it_last` | asserts `A.__all__[-4:] == ATTRIBUTION_P7` and `found[-1] == "recalibration"` | recalibration names a contiguous block followed by `ATTRIBUTION_P8`; `recalibration` imported before `panel`, `identification`, `synthetic` |
| `test_p7_imports.py` `EXPORTS["vol"]` (exact `__all__`) | `vol` gains `implied_normal_vol`, `NORMAL_REASON_CODES` | append both |
| `test_p6_imports.py` `EXPORTS["econometrics"]`, `EXPORTS["distributions"]` (exact) | `ols_multi`, `MultiOLS`; the graph names | append |
| `test_p6_imports.py::test_greeks_appends_surfaces_and_shadow` (`GREEKS_P2 + GREEKS_P6` exact) | greeks gains `regimes` and the P8 names | append a `GREEKS_P8` tuple |
| `test_p3_imports.py` `INIT_ORDER["attribution"]`, `INIT_ORDER["exposure"]` | new imports `panel, identification, synthetic`; `p_scenarios` after `scenarios` | append |
| `test_repo_hygiene.py::test_public_facade_exports` | facade list | add `meanvar`, `bachelier` |
| `tools/trace_check.py` | Phase 8 errata-coverage id sets | not done (deviation, contract amendment 30): `trace_check.py` validates only that every cited id exists; the §12.3 coverage id sets were checked by script at close-out (0 uncovered) |

No other P3–P7 pin is affected: the P6 `test_dlab_exports_the_four_packages_after_structural` checks only the four
names after "structural"; the viz pins check uniqueness and prefixes, not totals.

**Rules builders must respect because existing tests scan their files (no edit needed).**
- `catalog/test_bug_catalog.py` (#14): no library module may contain the token `factorial` or `np.math` (use
  `scipy.special.gammaln`).
- `exposure/test_exposure_hygiene.py` scans every file under `exposure/` and `attribution/`: no `/365`, `/252`,
  `*100`, `/100`, `*0.01`, `gamma_usd`, `nansum`, `nanmean` in code (B6, B9).
- `infra/test_p3_imports.py` / `test_p4_imports.py`: no `exposure` / `attribution` module imports `dlab.viz` or
  `dlab.structures` at module level (B6, B9).
- `infra/test_p6_imports.py`: no `statarb` module imports `dlab.volforecast`, `dlab.distributions` or `dlab.roughvol`
  at any level (B5); `greeks/surfaces.py` imports no exposure / structures / econometrics at module level (B7).
- `infra/test_p5…p7_imports.py` import every module under `viz/` (`pkgutil.iter_modules`): a new viz file must import
  cleanly from the moment it is created; `viz/test_attribution_plot_data.py` forbids any `import matplotlib` statement
  in `viz/` (matplotlib only through `require_extra` inside functions); `viz/test_bs1973_plot_data.py` requires export
  names unique across the public viz modules.
- `greeks/test_surfaces_hygiene.py` scans the whole of `greeks/surfaces.py` (B7's appended functions included).
- `infra/test_repo_hygiene.py`: no line (docstrings and comments included) may start with `import` / `from` followed by
  pandas, matplotlib, statsmodels, arch or cvxpy outside `data/io.py` / `viz/`.

## 8. Test-oracle additions during the waves

The per-domain oracle package `src/dlab/tests/_p8_oracle/` has eight modules (`bachelier`, `meanvar`, `heston93`,
`statarb`, `ident`, `greeks`, `dgraph`, `risk`), each built at its own G0 sub-gate with a self-test
`infra/test_p8_oracle_<domain>.py` (numpy / scipy / stdlib only, never imports `dlab`; TR-P8-43). No proposal through
the scratch proposal flow was merged during the waves. Builders added in-test references where a golden needed one
(a charm finite difference and an oracle BS revaluation of the three-leg risk notebook book, B9; `scipy.linalg.lstsq`,
`decimal` and `quad` cross-checks, B5). Review round: the MV-G3 golden of `_p8_oracle.meanvar` is now exact
(`fractions.Fraction`, rounded once: E 0.10603311665110604, V 0.031192247903151126; the old float formula lost about
three digits) with `test_mk10_compound_is_cancellation_free`, and `_p8_oracle.ident` uses the unfinanced residual of
ERRATA GV-35 with `test_linear_world_with_carry_uses_the_unfinanced_residual` (no stored golden changed, all use
r = 0).

## 9. Track A real-data identification, V5 VRP by maturity, real-data VaR backtests

**Purpose.** (a) Track A on real option panels (A7; GV.C12 A8 "challenge a strategy" stays deferred): the R1–R6
regressions on observed pairs with the multiple-testing record. (b) V5: the VRP by maturity on a real panel. (c) VaR
backtests on a realized P&L history: Kupiec (unconditional coverage) and Christoffersen (independence), plus
historical-episode / filtered-historical scenarios.

**Data.** (a) Timestamped option panels (UTC, `datetime64[ns]`) with bid / ask / IV and the underlying, plus Greeks
at t0 from a declared engine; (b) implied and realized variance by maturity; (c) daily book values and the VaR
reported each day (as of the prior close).

**Read.** (a) Coefficients, HAC SEs, adjusted p-values and the dropped-pair counts; results on ρ < 0 data are
reported as found (ID7). (b) VRP by maturity with its labels (`"P-forecast:<model>"` vs `"Q"`). (c) Exception counts,
the Kupiec and Christoffersen statistics and p-values; a rejection is a finding about the model, not a reason to tune.

Sources: SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §3.7, §6 A6–A8, §8 Phase 4; catalog GV.C10–GV.C12, HP.C15.

## 10. PDFs needed

| paper | why |
|---|---|
| Black & Scholes (1973) | the BS-73 replication's open UNVERIFIABLE items (carried from Phase 5) |
| Bachelier (1900), English edition with the translator errata | U8 (16.13), pp. 44–45 errata |
| Heston (1993) | the Fig 4 "12.82" print; Table 1 provenance (Knoch 1992) |
| Glosten, Jagannathan & Runkle (1993) (the contract's "GJR-14" item) | the GJR asymmetry term as published (GV-07 context) |
| Avellaneda & Lee (2010) | the AL presets (weights, bands, κ threshold, window, factor count) |
