# Conventions — units, signs, measures and numerical policy

The single reference for conventions every `dlab` module follows. Each item is marked **[in force]**
(true of the code today) or **[Pn]** (adopted by `IMPLEMENTATION_PLAN.md`, lands in phase n). When a spec
disagrees with this page, this page wins and the disagreement is logged in `specs/ERRATA.md`.

## 1. Units and time

| Quantity | Convention |
|---|---|
| Time to expiry `T`, `τ` | year fraction, **ACT/365F** calendar time. [in force for inputs; date→τ helpers P2] |
| Rates `r`, dividend yield `q` | continuously compounded annual decimals; carry `b = r − q`. Black-76: `q = r` (b = 0); FX: `q = r_f`. [in force] |
| Volatility `σ` | annualized decimal (0.20 = 20%). Heston `v0`, `θ` are variances. [in force] |
| Realized / forecast variance | annualized with an explicit `A` (default 252 sessions per year). Any comparison with option-implied variance happens on **total variance** (σ²_IV·τ_cal vs Σ E[σ²]), never on mixed annualizations. [P5/P6] |
| Box-spread / curve rates | converted to continuous ACT/365F before comparison. [P7] |

## 2. Greeks (library layer)

- **Raw calculus only.** Δ = ∂V/∂S, Γ = ∂²V/∂S², vega = ∂V/∂σ per 1.00 of σ (not per vol point), ρ = ∂V/∂r per
  1.00 of r. [in force]
- **Theta θ = ∂V/∂t** in calendar time per year (= −∂V/∂τ), negative for a long vanilla in normal conditions.
  This *is* the trader's theta; it is not −w₂ (ERRATA BS-03). [in force]
- **Opt-in:** `greeks=False` by default; `PricingResult.greeks is None` unless requested. [in force]
- **Rho variants:** `GreekVector.rho` is the **q-fixed** rho (b moves with r). The b-fixed (futures / Black-76) rho
  −τV goes to `extras["rho_b"]`, and `epsilon = ∂V/∂q` is a field. [P2] (ERRATA GV-02, MS-15)
- **Vega kind:** every result declares what its vega differentiates (`vega_kind`: `sigma` (BS-implied),
  `sqrt_v0` (Heston spot vol, the current Heston `vega`), `normal_sigma` (Bachelier)). Aggregation refuses to sum
  mixed kinds. [P2 for the result field; since P1 Heston labels it in `diagnostics["vega_kind"] = "sqrt_v0"` with
  `diagnostics["sensitivity_units"]` (ERRATA HP-28)]
- **Higher orders** (vanna, volga, charm, veta, speed, zomma, color, ultima) are optional `GreekVector` fields,
  computed in closed form for BSM by `dlab.greeks.bsm`. [P2]
- **Degenerate limits:** T → 0 uses spot moneyness (payoff; θ is the T→0+ limit off the strike and NaN exactly at
  S = K); σ → 0 with T > 0 uses **forward** moneyness (Δ = e^{−qT}·1[F > K] for calls, θ = q S e^{−qT} − r K e^{−rT}
  and ρ = K T e^{−rT} when forward-ITM), so the BS PDE holds at σ = 0 (ERRATA BS-14, MS-13, GP-14). American
  pricers at σ = 0 return the deterministic optimal-exercise value max_t e^{−rt}·payoff(S e^{(r−q)t}). Where Γ is a
  Dirac mass (T = 0 at S = K; σ = 0 at the forward-ATM point) it is reported as 0 with a diagnostics warning —
  an open owner decision (0 vs NaN). [in force since P1]
- **Finite-difference Greeks near expiry:** the T-step satisfies h_T ≤ 0.01·T (one-sided only at T = 0) in every
  engine (ERRATA MS-27). [in force since P1]

## 3. Display layer (presentation only — never persisted as raw)

`dlab.greeks.units.ConventionSet` [P2]. Defaults (owner decision D5):

| Display | Default | Alternatives |
|---|---|---|
| Theta, charm, veta | per **calendar day** (÷365) | per trading session (÷252), explicit argument |
| Vega | per vol point (×0.01) | per 1.00 σ |
| Rho | per 1 bp or per 1% (explicit) | — |
| Dollar gamma | `gamma_pnl_1pct = n·M·½Γ(0.01·S)²` (P&L of a 1% move) | `cash_gamma_1pct = n·M·Γ·S²/100` (Δ-notional change per 1%), always labelled; no field is ever named just `gamma_usd` |
| Hedge flow | + = buy futures | — |

## 4. Measure labels

Every result states the measure its numbers live under (DESIGN amendment principle 7). Vocabulary:
`"Q"` (risk-neutral model price), `"Q-model:<id>"`, `"Q-model-free"` (e.g. MFIV), `"P"` (real-world),
`"P-forecast:<model>"`, `"traded"` (observed market quote). `dlab.measures` already labels its outputs;
`PricingResult.measure` (default `"Q"`) arrives in P2. [partial]

## 5. Signatures, inputs, randomness

- **Functional model signature (frozen):** `price(S, K, T, r, sigma, q=0.0, right="call", [style], <model kwargs>,
  greeks=False) -> PricingResult`. Never reorder existing arguments. Heston takes no `sigma` (its parameters are
  `kappa, theta, xi, rho, v0`). [in force]
- **Object contract:** `dlab.price(option, market, model=..., greeks=False)`. [in force]
- **Input policy (lognormal models):** ValueError for S < 0, K ≤ 0, σ < 0, T < 0, `None` where a number is
  required, and unknown `right` / `style`; S = 0 returns the limits; T = 0 returns the payoff; σ = 0 returns
  forward-moneyness limits (European) or the deterministic exercise value (American). NaN inputs propagate to NaN
  outputs (price and Greeks) in their own cells, without raising. Infinite inputs are not yet covered by the policy
  (Phase 2, `dlab._util.validate`). Shared helpers: `dlab._util.validate`. The normal model (Bachelier) has its own
  domain (negative strikes allowed). [in force since P1]
- **Return shapes:** all-scalar input returns Python floats (Black-Scholes returns 0-d arrays); a one-element strike
  array is collapsed to a float by every pricer except Black-Scholes, as before Phase 1. A single numpy-style rule
  (array in, array out) is an open owner decision for Phase 2 (`dlab._util.arrays`).
- **Randomness:** every stochastic function takes `seed=` (int or `numpy.random.Generator`); the same seed gives
  the same result. [in force] Tests use independent per-cell seeds (`dlab.tests._helpers.independent_seeds`).
- **Implied vol failures** return NaN (never a garbage root); `return_info=True` adds per-element reason codes
  (`dlab.vol.REASON_CODES`). Only a price exactly at the lower bound returns σ = 0; where vega ≤ 1e−6·S the solve
  is accepted on the price round-trip and flagged `low_vega` (ERRATA BS-10). [in force since P1]

## 6. Numerical policy

- Integration goes through `dlab._util.compat.trapezoid`; `np.trapezoid`, `np.trapz` and `np.math` are banned
  (hygiene test). [in force]
- Optional dependencies are imported lazily with `dlab._util.compat.require_extra`; pandas lives only in
  `dlab/data/io.py`, matplotlib only in `dlab/viz/`. [in force via hygiene test]
- Numerical Greeks use relative spot bumps and absolute vol bumps, divide by the step actually taken
  (`dlab._util.validate.central_bump`), and use one-sided steps only at expiry; Monte Carlo Greeks report a
  standard error in `diagnostics["greeks_stderr"]`. [in force since P1 for the existing engines; the shared
  model-agnostic engine is `dlab.greeks.numerical`, P2]
- Tests: never exact float equality; mixed `atol + rtol·|x|`; Monte Carlo bands Bonferroni-adjusted;
  convergence asserted as an order (log-log slope); golden values come from closed forms or independent
  implementations, never from the code under test. See `dlab/tests/_helpers.py`. [in force for new tests]

## 7. Research methodology

- **Replication before innovation:** paper-faithful functions are separate from project extensions and are tagged
  `R-exact` / `R-approx` / `M` / `X` / `H` in `docs/TRACEABILITY.md`.
- **Point-in-time by default** for anything that simulates, forecasts or backtests: rolling origin, trailing
  estimates, explicit timestamp alignment (default EOD 16:00 ET close-to-close), explicit physical drift μ,
  financing and carry booked, transaction costs as a declared input (default 0, flagged). Look-ahead is never the
  default. Allowed `lookahead` values: `None` (point-in-time, the default), `"paper"` (paper-literal replication
  only) and `"full_sample"` (a labelled diagnostic comparison that uses the whole sample, e.g.
  `KalmanHedgeRatio(lookahead="full_sample")`). Outputs produced with look-ahead carry `point_in_time=False`.
- **Signals use predicted states.** A trading signal at bar t uses quantities known before bar t's data (e.g.
  `KalmanHedgeRatio` `beta_pred`, the one-step-predicted state), never the filtered state β_{t|t}, which already
  contains y_t. [in force since P1]
