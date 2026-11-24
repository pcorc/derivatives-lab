# Runbook: Ticket-B plug reconciliation and the custodian mark comparison

**Status:** data-gated. Both harnesses ship as skipped tests until a human supplies execution-day
data (SPEC_DEFINED_OUTCOME_STRUCTURES §7 Unresolved item 1; catalog DO.C16; Phase 4 contract §11,
§14, archived as `docs/contracts/phase4_contract.md`; "§15 #n" below is that contract's owner
question n, also listed in CHANGELOG.md v0.5.0). This runbook says what to collect, how to run each
harness, how to read the output, and what not to do. Traceability rows: TR-P4-11 (reconciliation)
and TR-P4-12 (custodian comparison) in `docs/TRACEABILITY.md`.

- Reconciliation harness:
  `src/dlab/tests/structures/test_ticket_b_reconciliation.py::test_ticket_b_plug_reconciles`
  (skip reason "execution-day data not supplied (SPEC §7 item 1)").
- Custodian harness:
  `src/dlab/tests/structures/test_custodian_mark_comparison.py::test_mark_matches_custodian_marks`
  (skip reason "custodian marks not supplied (SPEC §6.2, §9)"; see the last section).

Units throughout: prices are USD per share (one share-equivalent of a leg); rates and dividend
yields are continuously compounded annual decimals on ACT/365F; vols are annualized decimals
(0.16 = 16%); caps are decimal returns; one FLEX contract is 100 shares.

## 1. Purpose and target

Ticket B (fund WEX, series FMAY, SPY European cash-settled FLEX) traded on 2026-05-19 for expiry
2027-05-21 with four legs and 206 contracts:

| role | leg | strike (USD) |
|---|---|---|
| deep | long call (BYO) | 7.39 |
| buffer_start | long put (BYO) | 739.17 |
| buffer_end | short put (SLO) | 665.25 |
| cap | short call (SLO) | 865.49 |

The question is whether `dlab.structures.roll.solve_plug`, fed the execution-day market, solves
the cap strike the desk actually traded (865.49) under the fund's budget m·ref (m = 0.9889,
ref = 734.53).

The target is stated on **both cap bases** (owner decision D6; ERRATA DO-11):

| basis | cap | definition |
|---|---|---|
| vs the strike-setting level L = 739.17 (primary) | **17.0894%** | 865.49 / 739.17 − 1 |
| vs the reference 734.53 | **17.8291%** | 865.49 / 734.53 − 1 |

The two differ by 73.96 bp, so always quote the basis. L = 739.17 is INFERRED (the fixed strikes
are 0.01 / 1.00 / 0.90 × 739.17 to rounding; DO-11); please confirm what the desk uses (prior close
or inception NAV; contract §15 #15).

## 2. What is fixed (do not change these to make the plug match)

- **Terms:** `fixtures.ticket_b_terms(observed_strikes=True)`. Its ratios are K_obs / L, so
  ratio × L reproduces the traded 7.39 / 739.17 / 665.25 to 1e-12. The spec-ratio terms
  (7.3917 / 665.253) would build in a systematic plug error of −0.0101 at spot 734.53 and −0.0086
  at 739.17 under the mock skew (about −0.14 bp of cap), so they are not used.
- **Budget:** m × ref = 0.9889 × 734.53 = 726.376717 per share (contract S1, §15 #1). The
  alternative m × L is an open owner question, not a tuning knob.
- **Strike level:** L = 739.17 (D6): fixed strikes and the bracket come off L.
- **Clock:** T = 367/365 = 1.0054794521 years by dates (ACT/365F; trade and expiry dates at 20:00
  UTC, contract S3/S4). Never `term_years = 1.0` for Ticket B.
- **Solver:** the default bracket (1.01, 3) × L and the default xtol.
- **Engine:** Black-Scholes legs at the supplied vols (`BSMarksPricer` over a `PerLegMarks`
  ladder), continuous dividend yield, one funding rate.

## 3. Inputs the human fills (`INPUTS`)

Every value is `None` until supplied. Record the provenance of each number (source system,
timestamp at the fill) in `provenance`.

| key | what | units | provenance to record |
|---|---|---|---|
| `execution_spot` | SPY spot at the fill | USD per share | price source and timestamp at the fill |
| `funding_rate` | rate used for the FLEX legs | continuous ACT/365F decimal | curve / desk rate, tenor, timestamp |
| `dividend_yield` | SPY dividend yield | continuous decimal | source; required in Phase 4 |
| `dividend_note` | note if the desk used a discrete schedule instead | text | who / which schedule |
| `marks_strikes` | strikes of the traded-IV ladder, strictly increasing | USD | quote source, timestamp |
| `marks_vols` | traded IVs at those strikes | annualized decimal | quote source, timestamp |
| `interpolation` | `"linear_logk"` or `"pchip_logk"` (declared, never implicit) | — | who chose it |
| `extrapolation` | `None` (refuse) or `"flat"` (declared) | — | who chose it |
| `leg_fills` | fill price per leg, `{role: price}` for deep, buffer_start, buffer_end, cap | USD per share | ticket / execution report |
| `leg_mids` | mid per leg at the fill time, same keys | USD per share | quote source, timestamp |
| `tol_strike` | tolerance on \|K_plug − 865.49\| | USD | owner decision (proposal 0.05% × L ≈ 0.37 USD, about 5 bp of cap; §15 #8) |
| `provenance` | `{field: "source; timestamp"}` for every number above | text | — |

**Vol input: two modes.** Supply EITHER mode:

1. **IV ladder** (`marks_strikes` + `marks_vols`): a `PerLegMarks` with the declared
   interpolation and extrapolation. The ladder must cover the deep strike and the bracket
   [1.01 L, 3 L], or declare `extrapolation="flat"`.
2. **prices-only** (`marks_strikes` and `marks_vols` left `None`, `leg_fills` given): the fills at
   K_b = 665.25, K_a = 739.17 and K_c = 865.49 are inverted with `dlab.vol.implied.implied_vol`
   (each inversion must return code `"ok"`; the deep leg is excluded because its IV is not
   identifiable, contract S7) into a 3-node ladder with the declared interpolation. A declared
   extrapolation is required, because the deep strike and the bracket lie outside [665.25,
   865.49]. In this mode the cap node *is* the realized strike's own fill, so the solve tests the
   budget identity on the fills rather than an independent vol view; the report states the ladder
   source.

If an input is missing, the harness refuses and names exactly the missing keys.

## 4. How to run

Run the harness body from a scratch script first, without editing the committed test file (the
wiring test `test_reconciliation_harness_is_collected_and_skipped` pins the committed record to
all-`None` and the skip marker in place):

```python
from dlab.tests.structures.test_ticket_b_reconciliation import INPUTS, run_reconciliation

inputs = {**INPUTS,
          "execution_spot": ..., "funding_rate": ..., "dividend_yield": ...,
          "marks_strikes": [...], "marks_vols": [...],          # or leave None and give leg_fills
          "interpolation": "linear_logk", "extrapolation": "flat",
          "leg_fills": {"deep": ..., "buffer_start": ..., "buffer_end": ..., "cap": ...},
          "leg_mids": {"deep": ..., "buffer_start": ..., "buffer_end": ..., "cap": ...},
          "tol_strike": 0.37, "provenance": {...}}
out = run_reconciliation(inputs)
print(out["report"])
```

Commands (repo root, Windows): `.venv\Scripts\python scratch_reconcile.py`. The dry run on
synthetic mock data shows the expected output shape:
`.venv\Scripts\python -m pytest -q -s src/dlab/tests/structures/test_ticket_b_reconciliation.py::test_wiring_reconciliation_harness_dry_run_on_mock_inputs`
(synthetic plug 845.887897; not a reconciliation).

To make the reconciliation a permanent test once the owner accepts the data: fill `INPUTS` in
the test file with the provenance, remove the `skip` marker from `test_ticket_b_plug_reconciles`,
and update `test_reconciliation_harness_is_collected_and_skipped` in the same change (it asserts
the skip and the all-`None` record). Then run
`.venv\Scripts\python -m pytest -q -s src/dlab/tests/structures/test_ticket_b_reconciliation.py`.

## 5. Reading the output

`run_reconciliation` returns `result` (the `RollResult`), `residual_strike` = K_plug − 865.49,
`ladder_source` (`"marks"` or `"leg_fills"`), `decomposition` and a text `report` with:

- the solved plug vs 865.49 and the tolerance;
- **cap vs L (primary)** and **cap vs reference**, each next to its target (17.0894% / 17.8291%);
- the ladder source, nodes, interpolation and extrapolation;
- the S5 deep-leg check (`deep_leg_ok`) and the provenance.

The `decomposition` separates the causes of a residual:

- `mid_vs_fill_per_share` = fill − mid per leg, and `mid_vs_fill_package_usd` = Σ side × (fill −
  mid) × 206 × 100: the execution cost against mids at the package level. A plug that matches on
  fills but not on mids (or the reverse) is an execution-cost effect, not a model error.
- `marks_vs_fills` at K_a, K_b and K_c: `marks_price − fill` and `marks_vol` vs `fill_iv` (the
  fill inverted with `implied_vol`). Large differences mean the vol ladder does not represent the
  traded vols; fix the ladder input, not the model.
- If the ladder reprices the fills (small `marks_vs_fills`) and the plug still misses, look at the
  market inputs (spot timestamp, funding rate, dividend treatment), then at the fixed conventions
  (budget basis §15 #1, strike level §15 #15, settlement instant §15 #9). Report the residual on
  both cap bases.

## 6. What must not be done

- Never tune r, q, spot or vol to hit 865.49: that is calibration to one number (overfit) and
  hides the cause of the residual. The harness never calibrates.
- Never switch to the spec-ratio strikes, `term_years = 1.0`, or the m × L budget to close the
  gap; those are owner decisions with recorded alternatives (§15 #1, §15 #8).
- Never quote a cap without its basis (vs L or vs ref).
- Never commit execution-day data without its provenance.

## 7. Open questions (owner)

- **Dividends** (SPEC §7 Unresolved #3; contract §15 #17): Phase 4 takes a continuous yield;
  `DividendSchedule` is not wired into the leg pricers. If the desk used a discrete schedule, say
  so in `dividend_note` and supply the equivalent continuous yield; the residual then includes
  the dividend-model difference.
- **Settlement / valuation instant** (§15 #9): dates are stamped 20:00 UTC (16:00 New York in
  EDT). Whether the FLEX legs are AM- or PM-settled changes τ by hours.
- **Tolerance** (§15 #8): proposal |ΔK| ≤ 0.05% × L ≈ 0.37 USD (about 5 bp of cap), reported on
  both cap bases, on the observed-strike terms.
- **Budget basis** (§15 #1) and **strike-setting level** (§15 #15): see §2.

## Custodian mark comparison

Harness: `src/dlab/tests/structures/test_custodian_mark_comparison.py::test_mark_matches_custodian_marks`
(skipped until a human supplies custodian or fund-accountant marks for a chosen date; contract §7,
§11). It marks Ticket B with `dlab.structures.mark.mark_structure` at the custodian's date and
compares per leg and at the NAV level. It never calibrates r, q or vol to the custodian marks.

**Inputs** (`INPUTS` in that file; every value `None` until supplied):

| key | what | units | provenance |
|---|---|---|---|
| `valuation` | valuation date or UTC instant (a date is stamped 20:00 UTC) | date / instant | — |
| `custodian_marks` | per-leg custodian / accountant price, `{role: price}` for deep, buffer_start, buffer_end, cap | USD per share | — |
| `marks_source` | who struck the marks (custodian, administrator, pricing vendor) | text | — |
| `marks_timestamp` | when the marks were struck | instant | — |
| `custodian_nav_per_ref_share` | the custodian's fund NAV per reference share, if known | USD per reference share | statement |
| `spot` | spot the custodian used, if known (else the close used for the date) | USD per share | source, timestamp |
| `rate` | rate the custodian used, if known | continuous ACT/365F decimal | source |
| `dividend_yield` | dividend yield the custodian used, if known | continuous decimal | source |
| `marks_strikes`, `marks_vols` | the vol ladder to mark with | USD; annualized decimal | quote source, timestamp |
| `interpolation`, `extrapolation` | declared ladder rules (the deep leg's IV is ill-posed, so the ladder must cover K_d or declare extrapolation) | — | who chose them |
| `tol_leg_usd_per_share` | per-leg tolerance | USD per share | owner decision (proposal ≤ 0.01) |
| `tol_nav_bp` | NAV tolerance | bp of NAV | owner decision (proposal 1 bp) |
| `provenance` | free text for everything above | text | — |

**How to run:** as in §4, call `run_comparison({**INPUTS, ...})` from
`dlab.tests.structures.test_custodian_mark_comparison` in a scratch script and print
`out["report"]`; the dry run
`test_custodian_mark_comparison.py::test_wiring_custodian_harness_dry_run_on_synthetic_inputs`
shows the output on synthetic F5 data. To make it permanent, fill `INPUTS`, remove the skip and
update `test_custodian_harness_is_collected_and_skipped` in the same change.

**Reading the differences** (per leg in USD per share and USD; NAV in bp):

- **model vs marks:** a difference that tracks the leg's vega points at the vol ladder (the
  custodian's vols differ from the ladder you supplied); check `vol_input` per leg.
- **marks vs inputs:** a difference on the deep leg (almost pure forward, vol-insensitive) points
  at spot, rate or dividend yield, not at vols.
- **sleeve convention:** the dlab NAV includes the cash sleeve accrued at the sleeve rate (owner
  decision D7); a custodian may carry the cash without accrual. Compare the option legs first and
  report the sleeve separately; when `custodian_nav_per_ref_share` is not given, the harness
  compares against the custodian package plus the dlab sleeve.

Sources: Phase 4 interface contract (`docs/contracts/phase4_contract.md`) §11, §7, §14, §15 #1, #8,
#9, #15, #17; SPEC §2.1 (Ticket B),
§6.2, §7 Unresolved 1–3, §9; catalog DO.C09, DO.C16; ERRATA DO-11, DO-24; owner decisions D6, D7.
