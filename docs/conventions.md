# Conventions — units, signs, measures and numerical policy

The single reference for conventions every `dlab` module follows. Each item is marked **[in force]**
(true of the code today; "since Pn" gives the phase it landed in) or **[Pn]** (adopted by `IMPLEMENTATION_PLAN.md`,
lands in phase n). When a spec disagrees with this page, this page wins and the disagreement is logged in
`specs/ERRATA.md`.

## 1. Units and time

| Quantity | Convention |
|---|---|
| Time to expiry `T`, `τ` | year fraction, **ACT/365F** calendar time. [in force] Dates → τ: `dlab.core.daycount.year_fraction` (keeps the time of day; ACT/360 on request), `at_time` (explicit expiry time of day), `busdays_between` (explicit holiday list, no built-in calendar; default counts sessions in (start, end], close-to-close) and `session_year_fraction` (÷252). Timestamps are UTC: aware datetimes and `Z` / `±HH:MM` strings are converted, and naive values are taken as UTC (`daycount.parse_iso_utc`, shared with `dlab.data`). [in force since P2] |
| Rates `r`, dividend yield `q` | continuously compounded annual decimals; carry `b = r − q`. Black-76: `q = r` (b = 0); FX: `q = r_f`. [in force] Other quotes convert through `dlab.core.curves.convert_rate` (continuous, simple ACT/360 and ACT/365, annual, semiannual/BEY); `DiscountCurve.zero` is continuous ACT/365F. [in force since P2] |
| Volatility `σ` | annualized decimal (0.20 = 20%). Heston `v0`, `θ` are variances. [in force] |
| Realized / forecast variance | annualized with an explicit `A` (default 252 sessions per year). Any comparison with option-implied variance happens on **total variance** (σ²_IV·τ_cal vs Σ E[σ²]), never on mixed annualizations (ERRATA GV-15). The matching helper `dlab.core.daycount.total_variance_match` is in force since P2; the forecasts arrive in [P5/P6]. |
| Box-spread / curve rates | converted to continuous ACT/365F before comparison. [P7] |

## 2. Greeks (library layer)

- **Raw calculus only.** Δ = ∂V/∂S, Γ = ∂²V/∂S², vega = ∂V/∂σ per 1.00 of σ (not per vol point), ρ = ∂V/∂r per
  1.00 of r, ε = ∂V/∂q per 1.00 of q. The unit text of every field is in `dlab.core.result.GREEK_UNITS`.
  [in force]
- **Theta θ = ∂V/∂t** in calendar time per year (= −∂V/∂τ), negative for a long vanilla in normal conditions.
  This *is* the trader's theta; it is not −w₂ (ERRATA BS-03). The other time Greeks (charm, veta, color) are also
  d/dt per calendar year. [in force]
- **Opt-in:** `greeks=False` by default; `PricingResult.greeks is None` unless requested. [in force]
- **Rho variants.** `GreekVector.rho` is the **q-fixed** rho (b moves with r). The b-fixed (futures / Black-76)
  rho goes to `extras["rho_b"]` (−τV for BSM), and `epsilon = ∂V/∂q` (r fixed) is a field, with ρ + ε = rho_b.
  `dlab.greeks.bsm`, `black_scholes` and `dlab.greeks.numerical` fill them; the other engines leave them unset.
  `black76_price` reports the F-fixed ρ = −TV and no ε. [in force since P2] (ERRATA GV-02, MS-15)
- **Vega kind.** `GreekVector.vega_kind` states what vega differentiates: `sigma` (BS-implied, the default),
  `sqrt_v0` (Heston spot vol: every Heston result and Heston through `numerical_greeks`) or `normal_sigma`
  (Bachelier). It is validated against `VEGA_KINDS` at construction. [in force since P2] Aggregation refuses to
  sum mixed kinds. [P3]
- **Higher orders.** vanna, volga, charm, veta, speed, zomma, color and ultima are keyword `GreekVector` fields,
  None unless computed. BSM has them in closed form in `dlab.greeks.bsm` (`order=2` / `3`;
  `black_scholes.price(..., higher_order=True)`), and any model gets them through `dlab.greeks.numerical`.
  [in force since P2]
- **Degenerate limits.** T → 0 uses spot moneyness: the payoff, with θ the T→0+ limit off the strike and NaN
  exactly at S = K. σ → 0 with
  T > 0 uses **forward** moneyness (Δ = e^{−qT}·1[F > K] for calls, θ = q S e^{−qT} − r K e^{−rT} and
  ρ = K T e^{−rT} when forward-ITM), so the BS PDE holds at σ = 0 (ERRATA BS-14, MS-13, GP-14). American pricers
  at σ = 0 return the deterministic optimal-exercise value max_t e^{−rt}·payoff(S e^{(r−q)t}). [in force since P1]
  At σ = 0 the side is decided by x = ln(S/K) + bT, formed accurately. A cell with
  |x| ≤ 16 eps (|ln S/K| + |bT|), where the side cannot be resolved in floats, is the forward kink and takes the
  half convention. [in force since P2]
- **Dirac cells (owner decision R2).** Γ is a Dirac mass at T = 0 with S = K and σ > 0, at σ = 0 on a forward
  kink, and at American exercise kinks (σ = 0 or T = 0). There Γ is **NaN** with a `diagnostics["warnings"]`
  entry (PricingResult pricers; `greeks.bsm.greeks()` returns the NaN without a warning, and `numerical_greeks`
  reports it in `extras["diagnostics"]`); v0.2.0 reported 0. Higher-order Greeks that diverge there are NaN too, and those with a finite one-sided
  limit return it (limits table in `dlab.greeks.bsm`). Smooth cells keep Γ = 0 with no warning: European σ = 0
  at S = K with r ≠ q (off the forward kink), and the American σ = 0, T = 0, S = K cell where waiting is strictly
  better (w(r − q) > 0). [in force since P2]
- **Finite-difference Greeks near expiry:** the T-step satisfies h_T ≤ 0.01·T (one-sided only at T = 0) in every
  engine (ERRATA MS-27). [in force since P1]

## 3. Display layer (presentation only — never persisted as raw)

`dlab.greeks.units` is the only place display scaling happens: `ConventionSet` (frozen), `to_display` →
`DisplayGreeks` (every value with a unit string; vega units name the `vega_kind`), `from_display` (exact
inverse), `hedge_flow`. [in force since P2] Defaults (owner decision D5):

| Display | Default | Alternatives |
|---|---|---|
| Theta, charm, veta, color | per **calendar day** (÷365) | per trading session (÷252, the average calendar decay per session) |
| Vega and other σ-derivatives | per vol point (×0.01 of the vol; for `normal_sigma`, 0.01 price units) | per 1.00 σ (`vol_point=1.0`) |
| Rho, rho_b, ε | per 1% (`rate_unit=0.01`) | per 1 bp (`rate_unit=1e-4`) |
| Dollar gamma | `gamma_pnl_1pct = n·M·½Γ(0.01·S)²` (P&L of a 1% move) | `cash_gamma_1pct = n·M·Γ·S²/100`, labelled "change in delta units × S for +1% (gamma-only)". It is not the change in delta dollars (ERRATA GP-12). No field or key is ever named `gamma_usd`. |
| Futures equivalents | only when `futures_multiplier` is set (divides by m_f; no carry factor) | — |
| Hedge flow | + = buy (futures, or the underlying without m_f); first order in each move | — |

## 4. Measure labels

Every result states the measure its numbers live under (DESIGN amendment principle 7). Vocabulary:
`"Q"` (risk-neutral model price), `"Q-model:<id>"`, `"Q-model-free"` (e.g. MFIV, parity forwards), `"P"`
(real-world), `"P-forecast:<model>"`, `"traded"` (observed market quote).

Every pricer sets `PricingResult.measure` (validated by `dlab.core.result.validate_measure`) and
`PricingResult.model_id` (lead default D-measure): GBM engines `"Q"`, Merton `"Q-model:merton"`, Heston
`"Q-model:heston"`; `model_id` is `black_scholes`, `black76`, `binomial:crr` / `binomial:lr`,
`finite_difference:<scheme>`, `monte_carlo`, `monte_carlo:asian`, `baw`, `bjs`, `merton`, `merton_mc`, `heston`
or `heston_mc`. Where `diagnostics["measure"]` exists it equals the field. `dlab.measures` and `dlab.data`
(series, `parity_forward`, `gbm_paths`) label their outputs too. [in force since P2]

## 5. Signatures, inputs, randomness

- **Functional model signature (frozen):** `price(S, K, T, r, sigma, q=0.0, right="call", [style], <model kwargs>,
  greeks=False) -> PricingResult`. Never reorder existing arguments; new arguments are appended or keyword-only.
  Heston takes no `sigma` (its parameters are `kappa, theta, xi, rho, v0`). [in force]
- **Object contract:** `dlab.price(option, market, model=..., greeks=False)`. [in force]
- **Input policy (lognormal models):** ValueError for S < 0, K ≤ 0, σ < 0, T < 0, `None` and unknown `right` /
  `style`. S = 0 returns the limits; T = 0 returns the payoff; σ = 0 returns forward-moneyness limits (European)
  or the deterministic exercise value (American). NaN inputs propagate to NaN outputs (price and Greeks) in their
  own cells, without raising. Shared helpers: `dlab._util.validate`. The normal model (Bachelier) has its own
  domain (negative strikes allowed). [in force since P1] Non-numeric input where a number is required, and
  non-integer counts (`n_paths`, `steps`, `n_space`, ...), also raise ValueError; the message names the argument.
  [in force since P2]
- **Infinite inputs (lead default D-inf):** ±inf in any numeric input (S, K, T, r, σ, q, model parameters,
  `Market` / `Option` fields) raises ValueError naming the argument; NaN still propagates. [in force since P2]
- **Return shapes (owner decision R1):** when every numeric input is 0-d, price, stderr, every numeric Greek field
  and the per-cell extras are Python `float`; when any input has ndim ≥ 1 they are `ndarray`s of the broadcast
  shape (shape (1,) stays (1,)). One implementation, `dlab._util.arrays.finalize`. Strike-vectorized engines
  return the strike's shape. MC, Merton and Heston reject any array (even shape (1,)) for S, T, r, σ, q or a
  model parameter. BAW/BjS accept a one-element S, T, r, σ or q (shape (1,) out) and reject longer ones.
  [in force since P2]
- **Randomness (owner decision R3):** every stochastic function takes `seed=` (int or `numpy.random.Generator`)
  with default `DEFAULT_SEED` (0), so results repeat by default. An explicit `seed=None` draws OS entropy and
  records it in `diagnostics["seed"]` (`seed_drawn=True`), so `seed=diagnostics["seed"]` replays the run; a
  Generator is recorded as `"generator"`; anything else raises (`dlab._util.rng.make_rng`). [in force since P2]
  Tests use independent per-cell seeds (`dlab.tests._helpers.independent_seeds`).
- **Implied vol failures** return NaN (never a garbage root); `return_info=True` adds per-element reason codes
  (`dlab.vol.REASON_CODES`). Only a price exactly at the lower bound returns σ = 0; where vega ≤ 1e−6·S the solve
  is accepted on the price round-trip and flagged `low_vega` (ERRATA BS-10). [in force since P1]

## 6. Numerical policy

- Integration goes through `dlab._util.compat.trapezoid`; `np.trapezoid`, `np.trapz` and `np.math` are banned
  (hygiene test). [in force]
- Optional dependencies are imported lazily with `dlab._util.compat.require_extra`; pandas lives only in
  `dlab/data/io.py`, matplotlib only in `dlab/viz/`. [in force via hygiene test]
- Numerical Greeks use relative spot bumps and absolute vol bumps, divide by the step actually taken
  (`dlab._util.validate.central_bump`), and in time use one-sided steps only at expiry (`numerical_greeks` also
  goes forward at S = 0 and for σ ≤ 2e−4, 4e−4 with ultima); Monte Carlo Greeks report a standard error in
  `diagnostics["greeks_stderr"]`. [in force since P1]
- The shared model-agnostic engine is `dlab.greeks.numerical.numerical_greeks`: steps from `BumpConfig` (spot
  1e−4·S, grid-aware for CRR and FDM, 1e−2·S with common random numbers for Monte Carlo; σ, r, q 1e−4;
  h_T = min(max(1e−4, 1e−3·T), 0.01·T)), weights from the offsets actually taken, optional Richardson; Monte
  Carlo standard errors from 20 independent batches (`extras["stderr"]`) with the control-variate β fixed by a
  pilot batch; degenerate cells checked (step h vs 2h) and returned NaN with a warning in
  `extras["diagnostics"]`. [in force since P2]
- No ±inf outputs: in `dlab.greeks.bsm` / `black_scholes` a value beyond the float range is NaN with a warning and
  a count in `diagnostics["n_overflow"]`. [in force since P2]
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
  Synthetic paths (`dlab.data.synthetic.gbm_paths`) take the drift μ as a required argument. [since P2 for
  `gbm_paths`]
- **Signals use predicted states.** A trading signal at bar t uses quantities known before bar t's data (e.g.
  `KalmanHedgeRatio` `beta_pred`, the one-step-predicted state), never the filtered state β_{t|t}, which already
  contains y_t. [in force since P1]
