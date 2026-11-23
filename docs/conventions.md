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
  mixed kinds. [P2; Heston already returns ∂V/∂√v0 — not yet labelled]
- **Higher orders** (vanna, volga, charm, veta, speed, zomma, color, ultima) are optional `GreekVector` fields,
  computed in closed form for BSM by `dlab.greeks.bsm`. [P2]
- **Degenerate limits:** T → 0 uses spot moneyness (payoff); σ → 0 with T > 0 uses **forward** moneyness
  (Δ = e^{−qT}·1[F > K] for calls, θ and ρ non-zero). [σ=0 fix P1]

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
- **Input policy (lognormal models):** ValueError for S < 0, K ≤ 0, σ < 0, T < 0; S = 0 returns the limits; T = 0
  returns the payoff; σ = 0 returns forward-moneyness limits. The normal model (Bachelier) has its own domain
  (negative strikes allowed). [P1]
- **Randomness:** every stochastic function takes `seed=` (int or `numpy.random.Generator`); the same seed gives
  the same result. [in force] Tests use independent per-cell seeds (`dlab.tests._helpers.independent_seeds`).
- **Implied vol failures** return NaN (never a garbage root); `return_info=True` adds reason codes. [NaN in force;
  reason codes P1]

## 6. Numerical policy

- Integration goes through `dlab._util.compat.trapezoid`; `np.trapezoid`, `np.trapz` and `np.math` are banned
  (hygiene test). [in force]
- Optional dependencies are imported lazily with `dlab._util.compat.require_extra`; pandas lives only in
  `dlab/data/io.py`, matplotlib only in `dlab/viz/`. [in force via hygiene test]
- Numerical Greeks use relative spot bumps and absolute vol bumps, divide by the step actually taken, and use
  one-sided steps only near expiry; Monte Carlo Greeks report a standard error. [P1–P2]
- Tests: never exact float equality; mixed `atol + rtol·|x|`; Monte Carlo bands Bonferroni-adjusted;
  convergence asserted as an order (log-log slope); golden values come from closed forms or independent
  implementations, never from the code under test. See `dlab/tests/_helpers.py`. [in force for new tests]

## 7. Research methodology

- **Replication before innovation:** paper-faithful functions are separate from project extensions and are tagged
  `R-exact` / `R-approx` / `M` / `X` / `H` in `docs/TRACEABILITY.md`.
- **Point-in-time by default** for anything that simulates, forecasts or backtests: rolling origin, trailing
  estimates, explicit timestamp alignment (default EOD 16:00 ET close-to-close), explicit physical drift μ,
  financing and carry booked, transaction costs as a declared input (default 0, flagged). Paper-literal
  look-ahead only under `lookahead="paper"` for replication.
