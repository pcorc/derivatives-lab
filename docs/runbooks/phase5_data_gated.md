# Runbook: Phase 5 data-gated checks

**Status:** data-gated. Phase 5 ships the code paths below and tests them on synthetic chains; the runs on
real data wait for a human to supply the data (Phase 5 interface contract §1.5 and §13, to be archived as
`docs/contracts/phase5_contract.md`; "§14 #n" below is that contract's owner question n). This runbook says
what to collect, where to put it, how to run each check, how to read the result and what not to do. Section 4
publishes the ERRATA id map fixed at gate G0.

Units throughout: prices in currency per share (per unit of the underlying index for index options); rates and
dividend yields continuously compounded annual decimals on ACT/365F; vols annualized decimals (0.16 = 16%);
model-free implied variance (`implied_variance`) in decimal variance per year of the T passed; variance-swap
quantities in vol pts (100 × decimal vol) and var pts (1e4 × decimal variance) inside `dlab.varswaps` only.

| section | data needed | skipped test that becomes live | owner of the test |
|---|---|---|---|
| 1. CBOE VIX white-paper worked example | the current CBOE VIX white paper's worked-example tables | `src/dlab/tests/measures/test_cboe_worked_example.py` (its skipped test; B2 fixes the node name at gate G2 and updates this line) | B2 |
| 2. Algorithm E on a fund's own chain (DO.C19) | one expiry of the fund's option chain + the user's P-forecast inputs | not allocated in the contract: proposed `src/dlab/tests/measures/test_algorithm_e.py::test_algorithm_e_on_fund_chain` (skipped harness, B2's file) — lead to allocate at G2 or G10 | lead / B2 |
| 3. Bounds battery on real chain snapshots | quote snapshots (bid/ask, both rights, several expiries) | not allocated in the contract: proposed `src/dlab/tests/diagnostics/test_check_snapshot_live.py::test_bounds_battery_on_live_snapshot` (skipped harness) — lead to allocate at G7 or G10 | lead / B7 |

General rules for all three:

- **Point in time.** Every input is as of one stated UTC instant (`asof`); nothing observed later (no
  settlement prices, no next-day closes) may enter (docs/conventions.md §7).
- **Provenance.** Record the source, retrieval date, document version or vendor field names, and any manual
  transcription next to the fixture. Never commit data whose licence forbids redistribution: commit the
  transcription you are allowed to keep and the provenance record, and leave the raw file out.
- **No tuning.** Do not adjust rates, forwards, strikes or tolerances to make a check pass. A mismatch is a
  finding: report it with the diagnostics.

## 1. CBOE VIX white-paper worked example (MFIV strip)

**Purpose.** Reproduce CBOE's published worked example of the VIX calculation (near- and next-term variances
and the 30-day index print) with `dlab.measures.mfiv_from_prices` (one expiry) and the two-expiry total-variance
interpolation. Catalog HP.C10, VS.C04, VS.C05; SPEC_variance_swaps §3.3–§3.4, §9; SPEC_heston_pq_box_rates §6 A7;
ERRATA HP-09, VS-02, VS-03, VS-14, VS-18.

**Fetch.** Download the *current* "Cboe Volatility Index (VIX) White Paper" from the Cboe website (VIX
methodology page). Record the document title, date or version, URL and the SHA-256 of the PDF in the fixture's
provenance block. The worked example's numbers change between editions, so the fixture is tied to one edition.

**Convention map (CBOE vs dlab; ERRATA HP-09).**

| item | CBOE white paper | dlab |
|---|---|---|
| time to expiry | minutes to settlement / 525,600 | ACT/365F year fraction: the same basis (525,600 = 365 × 1440) when you pass T = minutes / 525,600 |
| rate | per-expiry R from a Treasury CMT spline (bond-equivalent yield) | pass DF = e^{−R·T} per expiry (`mfiv_from_prices(..., DF=...)`); dlab does not build the CMT spline |
| forward | F = K* + e^{RT}(C − P) at the strike K* with the smallest \|C − P\| | not implemented (§14 #7): pass the paper's printed F as the float `F` |
| K0 | strike "equal to or otherwise immediately below" F | the same (largest strike ≤ F; a grid that does not bracket F raises) |
| price at K0 | average of the put and the call | the same |
| strike selection | OTM puts below K0, OTM calls above; exclude zero bids; stop after two consecutive zero bids | the chain path's zero-bid walk (`mfiv_term_structure(..., zero_bid_stop=2)`); for the worked example pass the paper's already-selected strikes to `mfiv_from_prices` |
| ΔK | half the distance between neighbours; one-sided at the ends | the same |
| 30-day value | linear interpolation of T·σ² in minutes to 30 days, then × N_365/N_30, VIX = 100·√(·) | `interpolate_total_variance` (linear in total variance), then the same scaling done in the test |

**Fixture layout (proposal).** One JSON file per edition,
`src/dlab/tests/measures/fixtures/cboe_vix_white_paper_<edition-date>.json`:

```
{
  "provenance": {"title": ..., "edition": ..., "url": ..., "sha256": ..., "retrieved": "YYYY-MM-DD",
                 "transcribed_by": ..., "notes": ...},
  "terms": [
    {"label": "near", "minutes_to_settlement": ..., "R": ..., "F": ..., "K0": ...,
     "strikes": [...], "option_type": ["put" | "call" | "avg", ...], "mid": [...],
     "contribution": [...],              # the paper's per-strike contribution column, as printed
     "sigma2": ...},                     # the paper's printed sigma^2 for the term
    {"label": "next", ...}
  ],
  "vix": ...                             # the printed index value
}
```

Transcribe every number exactly as printed (strings are fine; the test converts them). Do not recompute
anything while transcribing.

**Run.** Fill the fixture, remove the skip marker of the CBOE test in
`src/dlab/tests/measures/test_cboe_worked_example.py` (or set the fixture path its skip condition looks for),
then:

```
.venv\Scripts\python -m pytest -q src/dlab/tests/measures/test_cboe_worked_example.py -rs
```

**Tolerance proposal (owner to confirm).** Feed the paper's own T, R (as DF), F and strike list, so the
comparison is like for like:

- per-strike contributions: within half a unit in the last printed digit;
- each term's σ²: within half a unit in the last printed digit (the paper prints about 7 significant digits);
- the 30-day VIX: within 0.005 index points (printed to 2 dp).

A larger difference means a convention mismatch (check T, R, F and K0 first), not a reason to widen the
tolerance.

## 2. Algorithm E on a fund's own chain (DO.C19)

**Purpose.** Run the measures pipeline `dlab.measures.algorithm_e(K, call_prices, *, S, T, r, q, mu_p, sigma_p,
put_prices=None, F=None)` on one expiry of the fund's own option chain: Breeden-Litzenberger density (mass,
mean vs forward), model-free implied variance with coverage, and the fear ratio and SDF against a lognormal
P-forecast density. SPEC_DEFINED_OUTCOME §6.5 Algorithm E; catalog DO.C19; owner question §14 #27. The
synthetic pipeline is tested in `src/dlab/tests/measures/test_algorithm_e.py` (contract G33: P4 mock market,
BL mass 1.00000000, mean 768.233832, MFIV 0.02560028 flat / 0.02661798 skew).

**Data to collect.**

- One expiry, both rights, a dense strike ladder (the BL density is a second difference: use every listed
  strike, ideally ΔK ≤ 1% of S), bid/ask and mid per strike, as of one `asof` instant.
- S at `asof`; T from `asof` to the expiry's settlement instant (ACT/365F); r and q as continuously compounded
  rates with their source (e.g. an OIS or Treasury curve read at T; a dividend yield or the parity-implied
  carry), or pass F and DF from a put-call-parity fit (`OptionChainSnapshot.parity_forward`).
- The P-forecast inputs μ_p and σ_p (annualized decimals) with their provenance. They are the user's
  assumption: results built on them are labelled `"P-forecast:lognormal"` (docs/conventions.md §4), never `"P"`.
- Style: Algorithm E's strip and density assume European options. SPY listed options are American: use
  European FLEX or index (SPX) options, or record the early-exercise premium as a known bias.

**Where to put it.** A JSON or CSV fixture under `src/dlab/tests/measures/fixtures/` with a provenance block as in
§1, or a `dlab.data.io.chain_from_frame` frame saved by the user outside the repo if the data cannot be committed.

**Run.** Load the chain (`OptionChainSnapshot`, `dlab.data.io.chain_from_frame` with the `[data]` extra), filter it
(`filter_quotes`, missing / crossed / mid-outside rules), then call `algorithm_e` with the mids. Read:

- `bl_mass` within about 1e-3 of 1 and `bl_mean` within about 1e-3·F of `forward` on a well-covered chain
  (proposal; the synthetic run reaches 1e-8). Larger gaps mean truncated wings or noisy mids, not a model error;
- `mfiv.coverage_lo` / `coverage_hi` and the truncation and discretization estimates (contract §3.2): report
  them with the variance;
- the fear ratio only where both densities are well above zero (state the strike range used).

**Do not** treat the fear ratio as a P-measure fact: it compares a Q density with a user-assumed P forecast.

## 3. Bounds battery on real chain snapshots

**Purpose.** Run the Merton (1973) no-arbitrage battery `dlab.diagnostics.check_snapshot(snapshot, *,
policy=TolerancePolicy(mode="market"), model_family="lognormal")` on live quote snapshots and file the
findings. SPEC_MERTON_1973 §3.2, §6.2, §8 Phase 3; catalog ME.C11–ME.C15; ERRATA ME-09, ME-11, ME-14, ME-15,
ME-21, MS-28; owner questions §14 #19–#22.

**Data to collect.** `OptionChainSnapshot` inputs per underlying and `asof`: S, every expiry's strikes for both
rights, bid and ask (mid optional), r and q (or F per expiry), multiplier, and `style` ("american" for listed
equity and ETF options, "european" for index options such as SPX). For American chains with discrete
dividends, also the dividend schedule (ex-dates, amounts, pay dates) for the dividend-adjusted bracket
(ERRATA ME-09; `check_chain(..., dividends=DividendSchedule(...))`).

**Run.**

```
from dlab.diagnostics import check_snapshot, TolerancePolicy
report = check_snapshot(snapshot, policy=TolerancePolicy(mode="market"))
print(report.to_json())
```

**Read.** Market-mode tolerances are max(1e-6·S, spread_k·Σ half-spreads) in the check's own units (currency,
slope or slope change), so a finding is a violation larger than the quoted spread allows. Severity: pass ≤ tol <
WARNING ≤ 10·tol < ERROR ([H]). Typical real-data causes, in the order to check them: stale or crossed quotes;
wrong style (an American chain checked as European flags parity and the European put upper bound); missing
dividends on an American chain (the bracket F − S + K·P ≤ G ≤ F − S + K + PV(D)); a wrong r or q. A finding
that survives these is a genuine quote-level arbitrage candidate: record the strikes, quotes and `asof`.

**Proposed live test.** A skipped harness that loads a committed snapshot fixture and asserts zero ERROR
findings after the documented filters; its node name is allocated by the lead (table above).

## 4. ERRATA id map published at G0 (contract §0.4)

At G0 (2026-11-24) the next free ids in `specs/ERRATA.md` were BS-24, ME-27, VS-24, MS-31, HP-30 and DO-28, and
the register held 278 numbered entries (138 "Additional errors"; BS 11). The Phase 5 entries keep the ids the
contract was written with:

| contract id | register id | entry |
|---|---|---|
| BS-24 | **BS-24** | BS-73 hedging illustration: the paper's $5 / $4.25 numbers are not Black-Scholes-feasible with K = 20, r ≥ 0; supersedes M14 |
| BS-25 | **BS-25** | BS-73 credit spread and debt value numerics (direct-sum D, direct put, log1p spread) |

The find/replace of the two ids in the contract is therefore a no-op. After the append the register holds 280
numbered entries (140 "Additional errors"; BS 13) under "## Phase 5 additions (2026-11-24)", which also carries the
clarifications to M14, BS-07, BS-15 / BS-12, VS-03, VS-15, VS-17, VS-11, VS-09, HP-09, ME-04, ME-10, ME-13 and ME-02
(no new ids). Cite these ids in `Sources:` lines and TRACEABILITY rows; BS-13 is the warrant dilution rule, never
the hedging study. At close-out the review round added ME-27, ME-28 and MS-31 ("### Review-round additions"), so
the register now holds 283 numbered entries (143 "Additional errors"; ME 15, MS 18); see contract amendment 15.
