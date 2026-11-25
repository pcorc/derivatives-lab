# Runbook: Phase 6 data-gated checks

**Status:** data-gated. Phase 6 ships the code paths below and tests them on synthetic data. The runs on real data
wait for a human to supply the data (Phase 6 interface contract §1.5 and §14, to be archived as
`docs/contracts/phase6_contract.md`; "§15 #n" below is that contract's owner question n). This runbook says:
- what to collect, where to put it, how to run each check and how to read the result;
- what not to do;
- how the `[stats]` oracle environment was set up at gate G0 (section 4);
- the ERRATA id map fixed at G0 (section 5).

**Units.**
- Returns: decimal log returns per session.
- Realized and forecast variances: decimal² **per session**, stored unannualized; a total variance is the sum over
  the sessions in (t, T]. Annualization uses an explicit A (`dlab.core.daycount.SESSIONS_PER_YEAR` = 252) for
  display only.
- Option-side quantities (MFIV, BS vols, rates): annualized decimals on ACT/365F.
- RFSV: H dimensionless; ν per session^H on the log σ scale; lags Δ in sessions.

| section | data needed | skipped test that becomes live | owner of the test |
|---|---|---|---|
| 1. RFSV on real realized variance | one daily RV series (first request: SPY 5-minute RV) | the real-data panels of `notebooks/rough_volatility.py` through `src/dlab/tests/viz/test_rough_volatility_notebook.py` (skip reason "data-gated: DLAB_RV_CSV not set"). Not allocated in the contract: proposed `src/dlab/tests/roughvol/test_horse_race.py::test_real_rv_hurst_band_and_p_ratios` (skipped harness); the lead allocates it at G7 or G10 | B7 / lead |
| 2. GARCH BIC heatmap on S&P 500 returns (MASTER §4 item 8) | a daily S&P 500 close series | not allocated: proposed `src/dlab/tests/econometrics/test_garch_spec.py::test_bic_heatmap_on_sp500_closes` (skipped harness); allocated at G1b or G10 | B1 / lead |
| 3. VRP history on real chains | dated option-chain snapshots plus the matching return series | not allocated: proposed `src/dlab/tests/volforecast/test_vrp.py::test_vrp_rows_on_real_chains` (skipped harness); allocated at G5 or G10 | B5 / lead |

Every such skip reason starts with "data-gated" and names this runbook (contract §11, `infra/test_p6_test_hygiene.py`).

General rules for all three:

- **Point in time.** Every input is as of one stated session (`asof`, an EOD close). Nothing observed later may enter:
  no revised RV, no next-day closes, no settlement prints (docs/conventions.md §7; contract §0.5 PIT rules). Series
  stamps map to sessions by their UTC calendar date (contract VF12). A close reported after midnight UTC must be
  passed date-only.
- **Provenance.** Record next to the fixture:
  - the source, the retrieval date, the vendor field names and the session calendar (holiday list) used;
  - the estimator definition (sampling interval, session hours, overnight treatment).

  Never commit data whose licence forbids redistribution: commit the transcription you may keep and the provenance
  record, and leave the raw file out.
- **No tuning.** Do not adjust the window, the Δ grid, the lags or the tolerances to make a check pass. A mismatch is
  a finding: report it with the diagnostics.

## 1. RFSV on real realized variance (spec Phases 1–3; RV.C09, RV.C11)

**Purpose.** Run the rough-volatility pipeline on one designated real RV series:
- the moment-scaling estimate of H with the per-q R² (`roughvol.fit_scaling`);
- the Figs 2.x–4.x panels on data;
- the Tables 5.1 / 5.2 P ratios of RFSV against AR(5), AR(10) and HAR (`roughvol.backtest`);
- Tables B.1 / B.2.

Sources: SPEC_ROUGH_VOLATILITY §3.2–§3.9, §6, §8 Phases 1–3; ERRATA RV-07 (published targets are approximate),
RV-11, RV-16, RV-23, RV-27.

**Data (first request).** SPY 5-minute realized variance:
- the sum of squared 5-minute log returns over the regular session (09:30–16:00 ET, 78 returns);
- the overnight return excluded, and the exclusion recorded;
- one row per session, decimal² per session.

The Oxford-Man Realized Library, the paper's source, is discontinued, so the series must come from intraday bars
the user is licensed to use.

**Ingest.** A CSV with the columns `date` (session date, ISO) and `rv` (decimal² per session). Load it through
`dlab.data.io.rv_series_from_pandas(series, estimator="rv_5min", ...)` (pandas; `[data]` extra), then
`roughvol.prepare_rv`:
- `zero_policy="drop"` (the spec default) records the dropped dates;
- NaN raises by default (contract RF11); `nan_policy="drop"` is an explicit opt-in.

**Run.** `DLAB_RV_CSV=<path> .venv\Scripts\python notebooks\rough_volatility.py` with `DLAB_FIGURE_DIR` set to a
scratch folder (section 6).

**Read the result.**
- **Ĥ.** Expect the band (0.06, 0.20) on daily equity-index RV. The paper reports about 0.13–0.14 for SPX, and the
  forecaster's guardrail is (0.02, 0.45). An Ĥ inside the band is not a test of roughness on its own: its sampling
  sd is 5–9 times the OLS SE (ERRATA RV-23).
- **R².** Report it per q. R² < 0.95 is a warning, not a failure (RV-27).
- **P ratios.** Compare them with RV-07's approximate targets: Δ 1 / 5 / 20 for RFSV .313 / .426 / .606, HAR .314 /
  .437 / .656, AR(10) .318 / .449 / .694. Data vintage moves these numbers. Assert orderings and magnitudes, never the
  digits. On real data, HAR need not beat AR (RV-11).

**Do not.** Do not use `lookahead="paper"` (whole-sample Ĥ, ν̂) for any point-in-time claim (contract RF7). Label
it as the paper's replication mode.

## 2. GARCH BIC heatmap on S&P 500 returns (MASTER §4 item 8; MS.C30)

**Purpose.** The p × q BIC grid of GARCH(p, q) on S&P 500 returns with its argmin box (`econometrics.spec_search`).
Sources: SPEC_DERIVATIVES_LAB §3.10, §4 item 8, §6.10; ERRATA GV-10, MS-32.

**Data.** Daily S&P 500 closes over a stated window. The MASTER heatmap's BIC ≈ 10,430 comes from a private
parquet sample (VolatilityPredictionProject, OpenBB pull) and **cannot be reproduced**; never tune a window to hit it.

**Conventions.**
- The MASTER heatmap uses ×100 **simple** returns with a zero mean.
- dlab fits decimal **log** returns, so compare through `bic_pct` (= BIC_dec + 2n·ln 100; GV-10), state the return
  definition, and expect only the magnitude: about 1.98–2.07 per observation on ×100 daily data.
- Orders follow the `arch` index convention (MS-32): p = ARCH lags (p ≥ 1), q = GARCH lags.
- Every cell is fitted on the same n observations.

**Read the result.** GARCH(1,1) at or near the BIC optimum is the expected qualitative outcome (MASTER §6.10;
Hansen-Lunde). Report the full table, n and the window.

## 3. VRP history on real chains (HP.C11; SPEC_heston_pq_box_rates §3.6, §5, §6 A7)

**Purpose.** `volforecast.vrp_rows` over a run of as-of dates: the model-free implied variance from each snapshot
(`measures.mfiv_term_structure`), minus the provider's total variance on the same T_cal (ERRATA HP-21, GV-15). The
nightly batch and the SQL persistence (`vrp_series`) are application layer and out of scope (contract §14).

**Data.**
- One `OptionChainSnapshot` per as-of date: bid / ask, both rights, several expiries.
- The underlying's daily closes up to each as-of date.
- The exchange holiday list.
- Each snapshot's own as-of instant, passed as `mfiv_asof`. A stale strip must never pair with a fresh forecast.

**Read the result.**
- VRP fields carry both labels, ("Q-model-free" or "Q-model:bs_flat_edge", "P-forecast:<id>"). They are the one
  sanctioned Q − P difference (§15 #4).
- Check `status` per expiry (`truncation_unavailable` and `forward_unavailable` are non-ok MFIV codes).
- Check `stale_origin` and `gap_sessions` (VF12) per row.
- Use `settlement="am"` for AM-settled index options.

## 4. The `[stats]` oracle environment (contract §1.1, §15 #16)

**Choice at G0 (2026-11-24): the pinned install into `.venv`** (the contract default; no fallback needed):
```
.venv\Scripts\python -m pip install "statsmodels>=0.14" "arch>=6.2" "pandas<3" "numpy==2.5.5" "scipy==1.18.1"
```

| package | version |
|---|---|
| numpy | 2.5.5 (unchanged) |
| scipy | 1.18.1 (unchanged) |
| statsmodels | 0.15.0 |
| arch | 9.0.0 |
| pandas | 2.3.3 |
| patsy / formulaic | 1.0.3 / 1.2.2 |

- **pandas pin.** pandas is pinned below 3 because the CI extras-latest leg would resolve pandas 3.1.1. `pip check`
  is clean.
- **pandas becomes live in `.venv`.** The `dlab.data.io` tests now run there, and `data/test_io*::...without_pandas`
  skips there.
- **The numpy-1.26 floor venv is unchanged** (numpy 1.26.4, scipy 1.11.4, `[test]` only). The pandas-absent tests
  and every `stats_oracle` skip are still exercised there.
- **CI.** The CI leg `stats-oracles` (python 3.12, extras `test,stats`, latest numpy) runs the same oracles.
- **Fallback, not used.** The Anaconda interpreter `C:\ProgramData\anaconda3\python.exe` remains a
  statsmodels-only oracle (Python 3.12.7, numpy 1.26.4, scipy 1.13.1, statsmodels 0.14.2; `PYTHONPATH=src`).
  `arch` is installed nowhere else.

**statsmodels conventions re-checked on 0.15.0 at G0.** The Revision 2 critic confirmed them on 0.14.2; all of the
following still hold:

| convention | status on 0.15.0 |
|---|---|
| HAC `use_correction=False` and cluster `use_correction=True` (CR1, G/(G−1)·(n−1)/(n−k)) | holds |
| `adfuller` maxlag ⌈12(n/100)^{1/4}⌉ capped at n//2 − ntrend − 1; an explicit maxlag above the cap raises | holds |
| autolag refits the chosen lag on its full sample (nobs = n − 1 − p) | holds |
| `kpss` default nlags `"auto"` (HFO); `"legacy"` = 10 at n = 40 | holds |
| `acorr_ljungbox` / `het_arch` default lags min(n//5, 10); `het_arch` LM = (n − q)·R² | holds |
| `coint` critical values at len(y) − 1 (`mackinnoncrit(N=2, "c", nobs=len(y) − 1)`) | holds |

`mackinnoncrit(N=2, "c", nobs=inf)` = (−3.89644, −3.33613, −3.04445). The `arch` package conventions (backcast τ /
λ, GJR pre-sample bc/2, variance bounds, constant-mean backcast) are **unconfirmed**. The `[stats]` tests report each
of them as confirmed or refuted (contract §13.4).

The `.venv` test baseline after the install and the G0 files is recorded under "Baseline" at the end of this file.

## 5. ERRATA id map published at G0 (contract §0.4)

At G0 (2026-11-24, commit 2cc035c) the next free ids were re-derived from the entry **headings** of `specs/ERRATA.md`
(`**XX-NN**` at line start; prose mentions such as the Phase 5 preamble's "next free ids … MS-31" are not entries).
The register then held 283 numbered entries (143 "Additional errors"). The highest entries were GV-22, RV-22,
MS-31, HP-29, DO-27, VS-23, ME-28 and BS-25. The Phase 5 close-out consumed ME-27, ME-28 and MS-31.

| contract id (draft) | register id | entry |
|---|---|---|
| GV-23 … GV-30 | **GV-23 … GV-30** | bridge σ not flat (GV-23); QLIKE at a zero proxy (GV-24); DM kernel (GV-25); MZ levels oversize (GV-26); GARCH recovery bands (GV-27); strike-relative law-pricer limits (GV-28); ATM vs wings (GV-29); sticky-delta sign (GV-30) |
| RV-23 … RV-27 | **RV-23 … RV-27** | scaling SEs (RV-23); E10 quadrature split (RV-24); demeaned fracdiff (RV-25); V(t) fixture (RV-26); R² gate (RV-27) |
| MS-31 | **MS-32** | GARCH (p, q) index convention (`arch` convention: p = ARCH lags) |
| DO-28 | **DO-28** | PCHIP call-slope bound between nodes (QuoteLadder) |

The contract was patched with the one find/replace MS-31 → MS-32 before any builder started. Cite MS-32 for the
GARCH convention; **MS-31 is Phase 5's Monte Carlo entry**. After the append, the register holds:
- 298 numbered entries in all (158 "Additional errors": GV 16, RV 15, MS 19, DO 15);
- the new entries under "## Phase 6 additions (2026-11-24)".

That section also carries the clarifications to GV-15, HP-21, GV-07, GV-10, GV-08, DO-20, RV-01, RV-09, RV-11,
RV-13, RV-22, catalog RV.C02 / RV.C04 and the MS stale claims (no new ids). The register summary table and the
IMPLEMENTATION_PLAN counts are updated at the Phase 6 close-out.

**MacKinnon (1991) check (contract §0.4).** statarb's `_EG_CRIT` (−3.90, −3.34, −3.05) equals MacKinnon (1991)
Table 1, N = 2, constant: β∞ = −3.9001 / −3.3377 / −3.0462, all three rounded to 2 dp. The 1991 values were
checked against an independent transcription, Estima's RATS `MacKinnonCV` procedure, which cites MacKinnon
(1991); the paper itself is not in the repository. The MacKinnon (2010) τ∞ −3.04445 would round to −3.04 at 10%.
Confirmed, so B2 corrects the `statarb/hedge_ratios.py` comments ("MacKinnon (2010)" → "MacKinnon (1991)", comment
and docstring text only; values and the `note` string unchanged).

## 6. Ingesting one RV series (spec Phase 1 "ingest one RV series")

`notebooks/rough_volatility.py` (B7, wave 3) reads an optional `$DLAB_RV_CSV`:
- the columns are `date` and `rv`, as in section 1;
- the file is read through `dlab.data.io.rv_series_from_pandas` and `roughvol.prepare_rv`;
- without the variable, the real-data panels are skipped with the reason "data-gated: DLAB_RV_CSV not set". The
  synthetic panels (RV.C11) always run.

The notebook test (`src/dlab/tests/viz/test_rough_volatility_notebook.py`) runs it without the variable. A local run
with the variable set is the data-gated check of section 1.

## 7. Independent test references beyond `_p6_oracle` (contract §1.4, as overridden at G0)

The §1.4 proposal-and-merge process (`scratchpad/p6_oracle_proposals/`) is **replaced**. A builder who needs an
independent reference that `src/dlab/tests/_p6_oracle/` does not provide writes it inside the test file, or in a
helper module `_oracle_<builder>.py` in the builder's own test folder:
- numpy, scipy and the standard library only;
- it never imports the dlab code under test;
- `_p6_oracle/` itself is never edited by builders.

The lead lists those helper modules here at G10 so that `infra/test_p6_test_hygiene.py` and the close-out can find
them.

| builder | helper module | references |
|---|---|---|
| (filled at G10) | | |

## Baseline

G0 `.venv` full suite (2026-11-24; numpy 2.5.5, scipy 1.18.1, `[test,plot,stats]`; `-p no:cacheprovider
-W error::RuntimeWarning --strict-markers`, slow tests included): **10325 passed, 13 skipped** (500 s). The
Phase 5 close-out baseline was 10293 passed, 25 skipped.
- **Pandas tests now live.** With pandas present, the `dlab.data.io` and pandas-dependent tests that used to skip
  now run, and the two `...without_pandas` tests skip instead.
- **G0 files.** The new hygiene and ladder-stub checks add tests.
- **The 13 skips:**
  - the five G10 vacuity skips of the Phase 6 hygiene files;
  - the two pandas-absent checks;
  - the Phase 5 data-gated CBOE and Algorithm E tests;
  - the Phase 4 custodian-mark, Ticket-B and item-10 placeholders;
  - the Phase 7 IV-calibration catalog item.

The numpy-1.26 floor venv was not re-run in full at G0. Its suites touched by G0 (`tests/infra`, `tests/structures`,
the new Phase 6 test folders) are green: 3571 passed, 8 skipped, identical on both venvs.
