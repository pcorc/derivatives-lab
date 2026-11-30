# Greek P&L identification (Track A): when is ½Γ·dS² identified in a delta-hedged P&L?

> **Status:** v1.0 (2026-11-30), a GREEKS Phase 4 living doc written at the Phase 8 close-out from the builders'
> reports and the module docstrings. Keep it current with the code: a change to the modules below updates this page
> and `CHANGELOG.md`.
> **Code:** `dlab.attribution.panel` (observation panel and pairs), `dlab.attribution.identification` (R1–R6,
> multiple testing), `dlab.attribution.synthetic` (test worlds), `dlab.econometrics.regression` (OLS, HAC, VIF; P6),
> `dlab.greeks.shadow` (shadow Greeks; P6), `dlab.viz.identification`, `notebooks/identification_lab.py` →
> `docs/figures/identification/`.
> **Companions:** `docs/conventions.md` §8 (exposure and attribution) and §13 · `docs/higher-order-greeks.md` (shadow
> gamma) · `docs/p-vs-q-measures.md` · `docs/TRACEABILITY.md` TR-P8-30 … TR-P8-33 · `specs/ERRATA.md` GV-05, GV-12,
> GV-14, GV-30, GV-35, GP-03.

---

## 1. Executive summary

- The lab asks whether the Greeks a desk reports actually explain its delta-hedged P&L, and in particular whether the
  gamma term ½Γ·dS² is identified, by regressing observed P&L moves on the Greek terms across many option pairs.
- In a constant-σ Black-Scholes world the first regression (R1) recovers unit loadings on Δ, Γ and Θ at every horizon
  once the vega column is dropped (it is identically zero, so the design is rank-deficient; ERRATA GV-12). The error
  that remains comes from the omitted higher-order Taylor terms and grows with the horizon; adding speed, charm and
  color columns brings it to about 1e-5 at 5 minutes.
- When implied vol moves linearly with spot (spot-vol beta s = −0.8), the per-bucket gamma estimate tracks the
  **shadow gamma** Γ + 2(s/S)·vanna + (s/S)²·volga, not the Black-Scholes gamma: correlation 0.9994 against 0.8647.
  That confirms the R6 hypothesis in its exact setting (ERRATA GV-05).
- In a Heston world with ρ < 0 and plug-in Black-Scholes Greeks, contamination appears: the R1 gamma loading falls to
  about 0.94 at one day, and the gamma correlation collapses in the deciles with a high vega-to-gamma exposure ratio.
  These are findings, reported as found and never asserted.
- A review finding changed the residual: the spec's financed P&L combined with the Black-Scholes Θ counts the
  financing twice, which biased the gamma estimate by about +11% at r = 5%. The library regresses the unfinanced
  residual (ERRATA GV-35); at r = 0 the two agree.

## 2. Plain English

Take an option observed at two times t0 and t1. Its value changed by dV, spot by dS and implied vol by dσ. If the
reported Greeks at t0 are right, dV should be close to Δ·dS + ½Γ·dS² + ν·dσ + Θ·dt, and the leftover is small. Pool
thousands of such pairs and regress dV on those terms: each loading should be 1. A loading far from 1, or a large
leftover, means a Greek is mis-specified, or that something the Greeks ignore (how vol co-moves with spot, jumps,
the smile) is driving the P&L.

Two things make this harder than it sounds. First, identification: in a world where vol never moves, the vega column
is all zeros and cannot be estimated, so it has to be dropped explicitly. When Γ, vanna and volga move together across
pairs, they cannot be separated either, so the lab reports variance-inflation factors and condition numbers (R4).
Second, inference: overlapping horizons on the same contract make the errors serially correlated, so standard errors
use HAC (Newey-West with a lag at least the overlap) or clustering by date, and the bucket tests are corrected for
testing many buckets at once (Bonferroni by default, or Holm or Benjamini-Hochberg).

The lab runs on synthetic worlds where the truth is known (a constant-σ BS world, a world where vol moves linearly
with spot, a Heston world and a planted-exposure regression fixture), so the methods can be checked before they meet
real option panels, which are data-gated.

## 3. Equations

For a pair (t0, t1) of one contract, with Greeks at t0 only:

- Hedged move (the panel's financed y, used by R3): y = dV − Δ·dS − r(V0 − ΔS0)·dt. The library regresses the
  unfinanced residual e = dV − Δ·dS − ν·dσ − Θ·dt on ½dS² (R2, R5, R6), because the BSM Θ already carries the carry
  term rV − bSΔ (ERRATA GP-03, GV-35). The spec's residual y − ν·dσ − Θ·dt, with the financed y and the same Θ,
  subtracts the financing twice; for Gaussian moves it biases Γ̂ by about −(2/3)·r(V − ΔS)/(σ²S²), positive for a
  call.
- **R1:** dV on (Δ·dS, ½Γ·dS², ν·dσ, Θ·dt) with no intercept; loadings near 1 (optionally with the speed, charm and
  color terms).
- **R2:** per moneyness × maturity bucket B, the through-origin fit of e on ½dS² gives Γ̂_B; H0: Γ̂_B = Γ_BS,B.
- **R3:** y/V0 = c0 + c1·(dS/S0)² + c2·dσ + e with the partial R² of each regressor (c2 dropped when dσ has zero
  variance; pairs with V0 ≤ 0 or a non-finite y/V0 excluded and counted).
- **R4:** Corr(dS, dσ) and Corr(½Γ·dS², ν·dσ), the VIF of the R1 design (> 5 flagged; perfect collinearity reported
  as infinite) and condition numbers.
- **R5:** Corr_B(Γ̂, Γ_BS) by deciles of the exposure ratio X_i = ν_i·ŝd(dσ) / (½Γ_i·S0_i²·v̂ar(dS/S0)), with ŝd and
  v̂ar from the trailing window of pairs that ended before t0_i (point in time).
- **R6:** compare Corr_B(Γ̂, Γ_BS) with Corr_B(Γ̂, Γ^sh), where Γ^sh = Γ + 2(s/S)·vanna + (s/S)²·volga and s is the
  spot-vol beta (a float, a `SpotVolBeta` from history, or a `SkewBeta` from a surface with its smile-dynamics rule).
- **Multiple testing:** with m bucket tests at level α, Bonferroni uses z_B = Φ⁻¹(1 − α/(2m)); the power of a test with
  standardized effect δ is Φ(δ − z_B) + Φ(−δ − z_B) (0.857 at m = 15, δ = 4).

## 4. Walkthrough

```python
import numpy as np
from dlab.attribution import synthetic, panel, identification
from dlab.viz import identification as vid

world = synthetic.simulate_bs_world(
    n=20_000, sigma=0.2, mu=0.0, r=0.0, q=0.0, S0=100.0, moneyness=(0.9, 1.1),
    taus_sessions=(10, 30, 90), horizons=("5min", "1h", "1d"), steps_per_session=78, seed=12345)
pairs = panel.build_pairs(world, horizons=("5min", "1h", "1d"), clock="trading",
                          moneyness_edges=np.array([0.9, 0.97, 1.03, 1.1]),
                          maturity_edges=np.array([0.0, 0.08, 0.2, 0.5]))
report = identification.identify(pairs, regressions=("R1", "R2"), cov="HAC", multiple_testing="bonferroni")
report.r1["1d"]          # loadings, SEs, dropped columns (vega in this world)
report.to_record()       # plain JSON with mixed ("Q", "P") labels
fig = vid.plot_id_a1_recovery(vid.id_a1_recovery_data(report, band_z=4.0))
```

The keyword sets are in the docstrings (`simulate_linear_spot_vol_world`, `simulate_heston_world` and
`planted_exposure_panel` follow the same pattern; `identify(..., spot_vol_beta=...)` is required for R6).
`notebooks/identification_lab.py` writes `id_a1_recovery.png`, `id_a2_deciles.png`, `id_a4_world_compare.png`,
`id_shadow_scatter.png` and `id_power.png`; `DLAB_IDENTIFICATION_LAB_QUICK=1` is the reduced run.

What the runs show:

- R1, BS world: max abs(β − 1) is a sample statistic of the Taylor remainder. Over 200 seeds at n 20000 its 99th
  percentile is 1.39e-3 / 4.90e-3 / 1.24e-2 at 5 min / 1 h / 1 d, so the tests use 2.5e-3 / 8e-3 / 2e-2 (ERRATA GV-12
  review-round clarification); with the higher-order columns Δ, Γ, Θ are within 1e-4 / 1e-3 / 5e-3.
- R6, deterministic linear world: every bucket's Γ̂ is within 10% of the shadow gamma; the Monte Carlo world meets
  the correlation thresholds at 1 h and 1 d with a median deviation of at most 5%.
- With carry (r = 5%, q = 0 or 2%) in the BS world, the bucket tests no longer reject: median gamma error about 0,
  0 of 24 rejections (before the GV-35 fix: +11% and 18 of 24).
- Planted size and power at 2000 replications: family-wise error 0.0355, power 0.8532, both inside z_B bands of the
  references 0.0296 and 0.8565.

## 5. Limits and open points

- HAC standard errors on the stacked panel capture overlap within a contract only; `cov="cluster"` clusters by t0.
- R2, R3 and R5 approximate the source's S6 tables, whose estimators are unknown; every such item is labelled
  "approximation of S6; estimator unknown (U4)". R5's decile cut points are cross-sectional (only the exposure-ratio
  inputs are trailing).
- R3 keeps the contract's financed y, which omits the short-stock dividend: a pair-dependent offset +qΔS0·dt/V0
  (open owner question in `CHANGELOG.md` v0.9.0).
- The synthetic calendar has one session per day, so "1d" and "overnight" pairs on a real calendar would not match
  Friday → Monday; the trading clock needs explicit session coordinates on the panel.
- Real option panels (A7), "challenge a strategy" (A8, GV.C12) and the S6 tables on real data are data-gated
  (`docs/runbooks/phase8_data_gated.md` §9).

Sources: SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §3.6, §3.7, §6 A6, §8 Phase 4, §10.4; catalog GV.C08 (R6), GV.C10,
GV.C11; Phase 8 contract §0.3 ID1–ID8, §7 (`docs/contracts/phase8_contract.md`).
