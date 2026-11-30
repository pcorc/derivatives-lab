# Runbook: Phase 7 data-gated checks

**Status:** G0 draft (2026-11-26), written at Phase 7 gate G0; final at the Phase 7 close-out (gate G10). Phase 7
(Q calibration & rates) ships the code paths below and tests them on synthetic data. The runs on real data wait for a
human to supply the data (Phase 7 interface contract §1.5 and §14; the contract is archived as
`docs/contracts/phase7_contract.md` at G10). This runbook says:
- what to collect, where to put it, how to run each check and how to read the result (sections 1–4);
- the ERRATA id map fixed at G0 (section 5);
- the G0 re-verification record of the upstream APIs Phase 7 relies on, and the G0 baselines (section 6);
- the test-oracle additions made during the build waves (section 7);
- the persistence schema draft for owner review (section 8, written at G10 from the landed records).

**Units.** Prices, strikes, spots and forwards: currency per share. Rates, yields and implied vols: decimal annualized,
ACT/365F. Box rates: decimal per year, continuously compounded ACT/365F, with τ measured between the premium and the
payoff settlement instants; display conventions (ACT/360 money-market, bond-equivalent) only through
`dlab.core.curves.convert_rate`. Total implied variance w = σ²τ (decimal²). Heston parameters: κ per year, θ and v0
annualized variance, ξ per √year. SABR: α in F^{1−β} units, ν annualized.

| section | data needed | skipped test that becomes live | owner of the test |
|---|---|---|---|
| 1. Real-chain surfaces and calibration | one SPX (European) EOD chain with bid / ask per strike and expiry | to be named by B1 / B4 at their gates (skip reason starting "data-gated", naming this runbook) | B1, B4 (lead at G10) |
| 2. Box feeds | quoted box spreads (spread book, complex order book, box index or dealer runs) | to be named by B7 (`rates/`; the `BoxQuote` file loader runs on the synthetic fixture) | B7 (lead at G10) |
| 3. Treasury CMT / OIS / SOFR curves | one dated curve per source | to be named by B7 | B7 (lead at G10) |
| 4. Hagan (2002) market figures; ν / ρ term structure | a dated swaption or equity smile set | to be named by B5 | B5 (lead at G10) |

Any skipped harness for these checks must use a skip reason that starts with "data-gated" and names this runbook
(contract §11, `infra/test_p7_test_hygiene.py`).

General rules for all four:

- **Point in time.** Every input is as of one stated instant (`asof`, UTC). Nothing observed later may enter: no
  settlement prints, no revised curves (docs/conventions.md §7; contract §0.5 PIT rules). Quote-timestamp
  synchronization inside a chain is **not** handled: only `asof` is recorded.
- **Provenance.** Record next to the fixture the source, the retrieval date, the vendor field names, the quote time and
  the session calendar. Never commit data whose licence forbids redistribution: commit the transcription you may keep
  and the provenance record, and leave the raw file out.
- **No tuning.** Do not adjust filters, weights, bounds or tolerances to make a check pass. A mismatch is a finding:
  report it with the diagnostics.

## 1. Real-chain surfaces and calibration (HP §6 A3–A4, §8 Phase 2; MASTER §3.7, §6.9)

**Purpose.** Build `vol.surface.build_surface` on a real chain (forward per expiry by the parity regression, OTM
selection, arbitrage report) and run the Heston / Merton / SABR fits on it (`calibration.fit_heston`, `fit_merton`,
`fit_smile`) with their identifiability reports.

**Data (first request).** One SPX EOD chain: every listed expiry up to 2 years, bid and ask per (expiry, strike, right),
the underlying close, the quote time, and a discount curve or the snapshot r. **SPY is American**: `build_surface`
refuses an American snapshot unless `allow_american=True`, which flags the surface (parity is only an inequality for
American options); prefer SPX.

**Read.** Surface: per-slice status, parity `se_F` / `resid_sd`, arbitrage findings by check. Fits: `rmse_vol_pts`,
`identified`, `cond_n`, the weakest direction, `at_bound`. A per-slice five-parameter Heston fit is expected to be
weakly identified (ERRATA HP-30); joint fits are the default.

Sources: SPEC_heston_pq_box_rates §6 A3–A4, §8 Phase 2; SPEC_DERIVATIVES_LAB §3.7, §6.9; ERRATA HP-30, HP-31, HP-33,
MS-33, MS-34.

## 2. Box feeds (HP §3.8, §6 A5–A6; catalog HP.C14)

**Purpose.** Run the box-rate engine on quoted boxes: `rates.box_quotes_from_records` → `box_rate_points` (QC and
source waterfall) → `box_curves` → `theo_deviation` against a reference curve.

**Data.** Any of: a quoted box-spread book, complex-order-book box prints, a box index, dealer runs. Each record needs
the `BOX_RECORD_FIELDS` of `rates.box_spreads` (both settlement instants as ISO-8601 UTC text, D, bid / ask, source,
firmness, timestamp). Leg-combined boxes from an option chain (`boxes_from_snapshot`) are much wider than quoted boxes
(four half-spreads).

**Read.** Rates are "traded"; the deviation sign against a curve is reported, never a test target (HP-15).

Sources: SPEC_heston_pq_box_rates §3.8, §6 A5–A6; ERRATA HP-10, HP-15, HP-29.

## 3. Treasury CMT / OIS / SOFR curve loaders (HP-15 rule)

**Purpose.** Reference curves for `theo_deviation`. Literature magnitudes of the box-vs-Treasury spread and its sign
are never test targets (ERRATA HP-15); the check is that the deviation is computed on a common basis (continuous
ACT/365F, the curve read between the box's premium and payoff settlement instants).

**Data.** One dated curve per source, with its day-count and compounding convention stated (CMT: bond-equivalent; SOFR /
OIS: ACT/360 money-market). Convert with `dlab.core.curves.convert_rate` only.

Sources: SPEC_heston_pq_box_rates §3.8; ERRATA HP-10, HP-15.

## 4. Hagan (2002) market-fit figures; the ν / ρ term-structure sanity check

**Purpose.** Reproduce the qualitative Hagan et al. (2002) market fits (proprietary data in the paper) with
`calibration.fit_smile` per expiry, and check that fitted ν decreases and ρ is stable across expiries.

**Data.** A dated smile set (swaption or equity) with at least 5 strikes per expiry and an ATM vol per expiry.

Sources: SPEC_DERIVATIVES_LAB §3.9, §6.8; ERRATA MS-09, MS-35, MS-36.

## 5. ERRATA id map (fixed at G0, 2026-11-26)

Re-derived from the `**XX-NN**` entry headings at line start of `specs/ERRATA.md` on the Phase 6 close-out commit
(298 numbered entries; no duplicates, no gaps). Highest headings: GV-30, RV-27, MS-32, DO-28, HP-29, VS-23, ME-28,
BS-25, GP-27, MK-24, BA-25. Next free ids: HP-30, MS-33, VS-24 (and GV-31, RV-28, DO-29, ME-29, BS-26, GP-28, MK-25,
BA-26). The Phase 6 close-out consumed no id after the drafting-time register, so the map is the identity:

| drafted | assigned |
|---|---|
| HP-30 … HP-33 | HP-30 … HP-33 |
| MS-33 … MS-38 | MS-33 … MS-38 |
| VS-24 | VS-24 |

The entries are in `specs/ERRATA.md` "Phase 7 additions (2026-11-26)"; the register now has 309 numbered entries.
`tools/trace_check.py` only validates that a cited id exists, so this map is the record of which id means what.

## 6. G0 re-verification record and baselines

**Upstream APIs.** Every item of contract §0.6 was re-read on the Phase 6 close-out commit (v0.7.0) by a scripted
read-only probe (kept with the build scratch files, outside the repository). Every signature, field list, constant and
pin matched. Precisions recorded in the contract:
- `models.heston.price_mc` carries the same silent parameter defaults as `heston.price` (always pass all five);
- `heston.price` diagnostics carry more keys than the contract lists (`quad_error_estimate`, `n_refinements`,
  `n_nodes`, `u_max`, `nan_strikes`, ...);
- `dlab.__all__` order: `…, "structural", "econometrics", "distributions", "volforecast", "roughvol", "Option", …,
  "__version__"`; the Phase 6 pin checks only the four names after "structural", so `calibration`, `rates` go right
  after "roughvol" at G10;
- `structures.roll.solve_plug` reads `strike_range` with `getattr(..., None)`; `BSMarksPricer` has none;
- `structures/marks.py` describes the adapter as a stub ("calibrated surfaces are plan Phase 7; QuoteLadder lives in
  ``structures.ladder`` (Phase 6)").

**numpy / scipy APIs (contract §1.1), both venvs.**

| API | numpy 2.5.5 / scipy 1.18.1 | numpy 1.26.4 / scipy 1.11.4 |
|---|---|---|
| `optimize.least_squares(method="trf", bounds, x_scale="jac")` | yes (`x_scale` default None; has `callback`) | yes (`x_scale` default 1.0; no `callback`) |
| `interpolate.PchipInterpolator`, `CubicSpline(bc_type="natural")` | yes | yes |
| `integrate.quad` with infinite limits | yes | yes |
| `special.ndtri`, `special.gammaln`, `stats.ncx2` | yes | yes |
| `np.random.Generator.spawn` | yes | yes |
| `np.busday_offset` | yes | yes |
| `stats.qmc.LatinHypercube(rng=...)` (not used) | accepted | TypeError |

Extras: the project venv has matplotlib 3.11.2, pandas 2.3.3, hypothesis 6.170.17, statsmodels 0.15.0, arch 9.0.0; the
numpy-1.26 floor venv has none of them (their tests skip there). Neither venv has mpmath.

**G0 changes to existing files.** `varswaps/convexity.py` stub (`__all__ = ()`), imported by `varswaps/__init__.py`
after `jumps`; `"convexity"` appended to `VARSWAPS_ORDER` and `SUBMODULE_NAMES` in `tests/infra/test_p5_imports.py`.
New empty packages `dlab.calibration`, `dlab.rates`; test packages `tests/calibration`, `tests/rates`, `tests/heston`;
the four hygiene scans (`tests/calibration/test_calibration_hygiene.py`, `tests/vol/test_vol_p7_hygiene.py`,
`tests/rates/test_rates_hygiene.py`, `tests/attribution/test_recalibration_hygiene.py`) with the G-gate vacuity skips
("G10: <modules> not landed yet"), deleted at G10.

**Baselines (full suite, `-p no:cacheprovider -W error::RuntimeWarning --strict-markers`, at G0).**

| venv | passed | skipped | other |
|---|---|---|---|
| numpy 2.5.5 / scipy 1.18.1 | 15499 | 11 | 1 failed: the timing guard `pricing/test_p2_fix_engines.py::test_e2_low_vol_forward_greeks_runtime_and_values` (8.64 s against 8.0 s under load; passes alone in 7.96 s) |
| numpy 1.26.4 / scipy 1.11.4 | 15149 | 47 | 1 failed: the same timing guard (8.65 s; 8.80 s and 9.28 s when re-run alone) |

The skipped counts include the four G-gate vacuity skips of the new hygiene scans. The timing guard measures an
unchanged Phase 2 engine (no G0 edit touches it); it is load sensitive on this machine and is reported to the lead.

## 7. Test-oracle additions during the waves

The independent golden source is `src/dlab/tests/_p7_oracle/` (one module per domain, each self-tested in
`tests/infra/test_p7_oracle_<domain>.py`; contract §1.4). During the build waves a builder that needs a reference the
package does not provide writes it in its own test folder as `_oracle_<builder>.py` (numpy / scipy / standard library
only, never importing the code under test); builders never edit `_p7_oracle/`. Additions are listed here at G10.

| builder | module | functions | self-check |
|---|---|---|---|
| (none at G0) | | | |

## 8. Persistence schema draft (owner review; written at G10)

The `calib_params` and `box_rates` row layouts derived from `CalibrationResult.to_record()` and
`BoxRatePoint.to_record()` (columns, types, the mandatory `measure` column, `asof`, `snapshot_id`, both box settlement
instants). SQL persistence stays out of scope (contract §14). Written at G10 from the landed records.
