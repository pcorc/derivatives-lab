# Conventions — units, signs, measures and numerical policy

The single reference for conventions every `dlab` module follows. Each item is marked **[in force]**
(true of the code today; "since Pn" gives the phase it landed in) or **[Pn]** (adopted by `IMPLEMENTATION_PLAN.md`,
lands in phase n). When a spec disagrees with this page, this page wins and the disagreement is logged in
`specs/ERRATA.md`.

## 1. Units and time

| Quantity | Convention |
|---|---|
| Time to expiry `T`, `τ` | year fraction, **ACT/365F** calendar time. [in force] Dates → τ: `dlab.core.daycount.year_fraction` (keeps the time of day; ACT/360 on request), `at_time` (explicit expiry time of day), `busdays_between` (explicit holiday list, no built-in calendar; default counts sessions in (start, end], close-to-close) and `session_year_fraction` (÷252). Timestamps are UTC: aware datetimes and `Z` / `±HH:MM` strings are converted, and naive values are taken as UTC (`daycount.parse_iso_utc`, shared with `dlab.data`). [in force since P2] Instants (`Option.expiry_at`, `MarketSnapshot.as_of`, `BookRow.as_of`, `TradeRow.time`) go through the one parser `dlab.core.daycount.to_utc_instant` (re-exported by `dlab.data`); a date-only value or a NaT raises where an instant is required. [in force since P3] Defined-outcome structures stamp date-only trade, expiry and valuation dates at 20:00Z and pass instants unchanged (§9). [in force since P4] |
| Rates `r`, dividend yield `q` | continuously compounded annual decimals; carry `b = r − q`. Black-76: `q = r` (b = 0); FX: `q = r_f`. [in force] Other quotes convert through `dlab.core.curves.convert_rate` (continuous, simple ACT/360 and ACT/365, annual, semiannual/BEY); `DiscountCurve.zero` is continuous ACT/365F. [in force since P2] |
| Volatility `σ` | annualized decimal (0.20 = 20%). Heston `v0`, `θ` are variances. [in force] |
| Realized / forecast variance | decimal² per session, stored unannualized; total variance is the sum over the sessions in (t, T]; annualization by an explicit `A` (default `dlab.core.daycount.SESSIONS_PER_YEAR` = 252) for display only. [in force since P6] Any comparison with option-implied variance happens on **total variance** (σ²_IV·τ_cal vs Σ E[σ²]), never on mixed annualizations (ERRATA GV-15). The matching helper `dlab.core.daycount.total_variance_match` is in force since P2. The one exception is the variance-swap contract layer: `dlab.varswaps.realized_variance` (log close-to-close returns, A/N_exp, P label) and the realized-basis fair strike are annualized var pts by contract definition (in force since P5, §10). GARCH / EWMA / RFSV / AR / HAR forecasts and the VRP follow the per-session rule (§11). |
| Box-spread / curve rates | continuously compounded ACT/365F, τ between the premium and the payoff settlement instants; other quotes are converted to continuous ACT/365F before comparison, display conventions only through `dlab.core.curves.convert_rate` (§12). [in force since P7] |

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
  (Bachelier). It is validated against `VEGA_KINDS` at construction. [in force since P2] Book code never sums
  σ-derivatives across different `vol_basis` values, which subsumes mixed kinds (§8). [in force since P3]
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
or `heston_mc`. Milestone M04 adds `bjs2002` (`"Q"`, a GBM engine), the PSOR solver under the same
`finite_difference:<scheme>` id, `lsm` (`"Q-model:lsm"`), `bates` and `bates_mc` (`"Q-model:bates"`); Heston QE keeps
`heston_mc` with `diagnostics["scheme"] = "andersen_qe"`. Where `diagnostics["measure"]` exists it equals the field. `dlab.measures` and `dlab.data`
(series, `parity_forward`, `gbm_paths`) label their outputs too. [in force since P2]

Books and snapshots (ERRATA GP-27; full table in §8). Observed quantities are `"traded"`: spot, option marks,
equity rows, cash lines, and actual or event rows valued from marks. A `MarketSnapshot` has no measure field
(`MARK_MEASURE = "traded"`), and an implied vol inherits the label of the price it inverts. Pricer outputs carry
a Q label only, and a callable `PricerSpec` must declare one. Beta outputs carry the `BookRow` P label. P and Q
are never summed. [in force since P3]

Defined-outcome structures (full table in §9): leg prices, package values and Greeks carry the pricer's Q label,
the cash sleeve is `"traded"`, the contractual expiry payoff and the forward intrinsic are `"Q-model-free"`, and a
result that mixes labels carries a per-field `measures` mapping instead of `measure`. P never appears.
[in force since P4]

Model-free variance, variance swaps, Merton (1973) and the structural models (full table in §10): the MFIV strip
and the fair strike are `"Q-model-free"` (`"Q"` before P5), or `"Q-model:bs_flat_edge"` once the wing is
extrapolated; realized variance is `"P"` (a `"P-forecast:<m>"` series keeps its label, Q-labelled series are
refused); a variance-swap mark mixes `"traded"` (the realized-to-date fixing) with the fair-variance label;
simulated paths and hedging studies carry the caller's P label with the Q Greeks recorded; the jump bias is
`"Q-model:merton"`; the new closed forms and the escrowed lattice are `"Q"` with their own `model_id`; a
`BoundsReport` passes its input marks' label through. [in force since P5]

P-measure volatility (full table in §11): estimators, tests and simulations on observed or simulated series are
`"P"` (a `"traded"` price series analysed as levels gives `"P"`); every forecast is `"P-forecast:<model_id>"`
(`garch11-normal`, `gjr11-t`, `ewma`, `rfsv`, `ar5`, `har`, …), including the forecast → BS bridge; a price under an
assumed terminal law is `"Q-model:law:<name>"`; the VRP (MFIV label minus `"P-forecast:<id>"`) and the shadow Greeks
(pricer label with `"P"`) are the two sanctioned Q / P combinations and carry mixed tuples, never a single label;
a quote ladder's nodes are `"traded"`, its interpolated values `"Q-model-free"`, and everything at the
PackagePricer seam `"Q-model:quote_ladder_sticky_strike"`. [in force since P6]

Reference replications and research labs (full table in §13): the Bachelier pricers and lab probabilities are
`"Q-model:bachelier"` (estimators and drift-carrying probabilities `"P"`); mean-variance results are `"P"` or the
caller's `"P-forecast:<m>"` and refuse Q; the Heston (1993) utilities are `"Q-model:heston"`; statarb factor and
s-score results are `"P"`; the identification lab, the regimes, the shadow surfaces, V4 and the P-scenario VaR carry
mixed tuples (a P distribution or assumption with Q Greeks or prices), never a single label; the distribution graph
and `NormalScenarioGrid` are measure-free by name. [in force since P8]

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
- **Boolean inputs.** Python / numpy bools and bool arrays are refused with a ValueError naming the argument where a
  number is required, in every Phase 6 module and in `dlab.greeks.bsm` (`price`, `greeks`, `black76`), through the
  shared helper `dlab._util.arrays.as_real_array` (before P6, `bsm.price(True, 100, …)` priced S = 1). [in force
  since P6] The other Phase 2–5 engines still read bools as 0 / 1 through `as_float_array`: an accepted deviation
  pending the owner's choice (CHANGELOG v0.7.0, open owner decisions). Boolean *flags* (`greeks=True`) are unaffected.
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
  `dlab/data/io.py`, matplotlib only in `dlab/viz/` (inside each plot function) and `notebooks/`. `import dlab`
  never imports `dlab.viz`, matplotlib or pandas. [in force via hygiene and import tests; viz since P3]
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
  `gbm_paths`] Attribution: Taylor avg mode uses t1 Greeks and is labelled `point_in_time=False`;
  `hedged_pnl_ledger` rebalances on S_i only, books financing and dividends on the hedge, takes costs as an
  input (default 0, flagged) and requires P-labelled paths; book entry points refuse a stale τ (§8). [since P3]
  The ledger's dividend on the hedge is credited in kind at the step-end price S_{i+1}, known at t_{i+1} (§10).
  [since P5] Every Phase 5 path model takes μ as a required argument (`dlab.models.paths`, §10). [since P5]
  Forecasters, providers and evaluators see only data ≤ origin, refit on a schedule anchored to the first origin
  (absolute anchors for providers and the RFSV trailing H), map stamps to sessions by one rule, and are tested by
  future-perturbation and append; the paper's whole-sample look-ahead exists only in `roughvol.backtest(lookahead=
  "paper")` / `RFSVProvider(lookahead="paper")` and is labelled (§11). [since P6]
- **Signals use predicted states.** A trading signal at bar t uses quantities known before bar t's data (e.g.
  `KalmanHedgeRatio` `beta_pred`, the one-step-predicted state), never the filtered state β_{t|t}, which already
  contains y_t. [in force since P1]

## 8. Exposure and attribution (`dlab.exposure`, `dlab.attribution`) [in force since P3]

Lead defaults L1–L16 of the Phase 3 contract (`docs/contracts/phase3_contract.md` §0.2); the open owner questions
are listed in `CHANGELOG.md` (v0.4.0).

- **Units.** N = n·M: signed contracts (or shares) × multiplier, i.e. signed units of the underlying. Raw Greeks
  are per unit of underlying; every P&L component is currency for the whole position (N applied). Moves: ΔS in
  currency, Δσ as a decimal (0.01 = 1 vol point), Δt in years, Δr and Δq as decimals. Scenario shocks: spot
  relative, vol absolute (max |dv| ≥ 1 raises unless `allow_large_vol_shocks=True`). Display scaling only through
  `dlab.greeks.units`: a hygiene test bans `/365`, `/252`, `*0.01`, `/100` and `gamma_usd` in the code of both
  packages; one calendar day is `1.0 / daycount.DAYS_PER_YEAR`.
- **Ids and books.** `BookRow` is the canonical row; ids (`position_id`, `instrument_id`, `underlying_id`,
  `fund_id`, `structure_id`, snapshot keys) are non-empty, have no leading or trailing whitespace and never start
  with "<", which is reserved for `"<unstructured>"`, `"<no fund>"` and `"<cash>"`. `resolved_position_id` defaults to
  `fund|structure|instrument` ("-" for a missing fund or structure id, not the sentinels). Exposure and
  attribution read the columnar `dlab.exposure.book.Book`, built once: Option and Equity rows only, one set of
  terms per `instrument_id`, and a stored `expiry` that agrees with `expiry_at` (`EXPIRY_TOL` = 1e−9 years).
  `core.Position` carries no ids. A defined-outcome structure enters as four Option rows sharing `structure_id`;
  there is no new Instrument type and no generic per-object path (§9). [in force since P4]
- **Time and expiry (L1, L7).** EOD close-to-close; Δt = `year_fraction(t0, t1)` in ACT/365F calendar years
  (Fri → Mon = 3/365); t1 ≤ t0 raises. `as_of` and `Option.expiry_at` are caller-supplied UTC instants (16:00
  New York is 21:00Z in EST, 20:00Z in EDT); dlab never converts time zones. τ(t) = `year_fraction(t,
  expiry_at)`. `tau_source`: attribution uses `"expiry_at"` (default; raises if an option lacks it) or `"roll"`
  (τ0 = stored `expiry`, τ1 = τ0 − Δt); single-snapshot entry points use `"auto"` (`expiry_at` if set, else the
  stored year fraction). Results record `day_count="ACT/365F"` and the tau source.
- **Point-in-time guard (stale τ).** A stored `expiry` is the year fraction at `book.as_of`. `snapshot_states`,
  and so `price_snapshot`, `exposure`, `translate`, `revalue_grid` and `revalue_scenarios`, raises "stale tau"
  when a row without `expiry_at` meets a snapshot whose `as_of` differs; rows with `expiry_at` are repriced at the
  snapshot instant and listed in `diagnostics["as_of_mismatch"]`. Opt-outs: `snapshot_states(...,
  allow_stale_tau=True)` and `attribute(check_as_of=False)` (one opt-out for held and event rows; under `"roll"`
  the stored τ0 is then trusted). `exposure(check_as_of=True)` and `attribute(check_as_of=True)`, the defaults,
  also require each book's `as_of` to equal its snapshot's.
- **`AttributionConfig` vs `ConventionSet`.** `AttributionConfig` (frozen, echoed by every result) holds the
  choices that change numbers: `method` (taylor, stepwise, shapley, full), `level` / `greek_eval` (auto → B at
  t0), `cross_check` (auto → shapley for taylor), `vol_move`, `actual_source`, `iv`, `tau_source`, `step_order`,
  `factors`, `split_spot`, `gamma_theta`, `short_dated_tau` (None → max(1 hour, 2Δt)). `ConventionSet` only
  formats display values; it never sets Δt or changes an attribution number.
- **Vol move and vol state (L4, L4a).** Sticky-strike only (`vol_move="sticky_strike"`; sticky-delta wiring is deferred, owner question 24 of the Phase 7 contract: P7 ships only the β helpers `vol.surface.skew_spot_vol_beta` / `smile_dynamics_beta`, §12): each
  contract keeps its own BS implied vol from `MarketSnapshot.implied_vol`. Model-parameter vols come from the
  `PricerSpec`, never from a snapshot, and are frozen over a call (t0, t1, every cell and subset): Δσ ≡ 0, their
  vol components are 0.0 and their rows are flagged `model_state_frozen`. The P3 engines still freeze model parameters; a parameter change between two dates is decomposed by `dlab.attribution.recalibration.recalibration_decomposition` (Heston; §12).

  | Pricer | σ the engine receives | `vol_basis` | `vega_kind` |
  |---|---|---|---|
  | black_scholes, binomial, finite_difference, baw, bjs, monte_carlo | per-contract BS IV from the snapshot | `bs_iv` | `sigma` |
  | merton | `params["sigma"]` (diffusion σ) | `model:merton:sigma` | `sigma` |
  | heston | none (v0 stays in `params`; √v0 in the numerical-Greek σ slot) | `model:heston:sqrt_v0` | `sqrt_v0` |
  | callable | the snapshot IV if `bs_iv` (default), else `params["sigma"]` | declared | declared |
- **vol_basis mixing (L11).** σ-derivatives (vega, vanna, volga, veta, zomma, ultima) are never summed across
  different `vol_basis` values: `on_mixed_vol="raise"` (default) refuses the whole call, naming the bases and
  counts; `"nan"` makes them NaN in each mixing group (`diagnostics["not_applicable"]`). Equity rows are exempt.
  A vol shock or Δσ on a row whose `vol_basis` is not `bs_iv` raises (HP-28); spot-only grids work for every
  basis; `taylor_terms` raises for `vega_kind != "sigma"` with Δσ ≠ 0. `Translation.totals` refuses a vega total
  across bases (group by `vol_basis`).
- **Book output shapes (L9).** Book, group, row and cell outputs are always ndarrays indexed by position, group,
  row or cell, even for one position; scalar summaries (`base_value`, `dt`) are floats. Kernels on raw inputs
  (`taylor_terms`, `gamma_theta`, `elasticity`, `delta_notional`) follow R1.
- **Aggregation (L3, L13).** Contribution c = N·g; net = Σ c, gross = Σ |c| over positions. Levels
  (`DEFAULT_LEVELS`): position, underlying, (fund, underlying), (fund, structure), fund, book; any column tuple is a
  level (vega by expiry: `("underlying_id", "expiry_at")`). Underlying-denominated fields (raw delta, gamma,
  vanna, charm, speed, zomma, color; display delta_units, gamma_units, futures keys) appear only for groups
  holding one underlying (NaN elsewhere); currency fields (`CROSS_UNDERLYING_RAW`, `CROSS_UNDERLYING_KEYS`) sum
  across underlyings as a parallel vol / rate / dividend shift. Equity rows add Δ = 1 and exact zeros. Spot is
  one value per underlying; display values need S > 0.
- **Missing values (L10).** A Greek that is NaN or not computed is NaN, with `n_missing`, in every group holding
  that option row, and exact in equity-only groups; `np.nansum` / `np.nanmean` are banned in exposure and
  attribution sums. A missing input (spot, q, IV, mark) raises naming the ids. In `attribute`, a stored NaN spot,
  a stored NaN option mark under `actual_source="marks"`, a NaN S1 for an option settling at t1, and a NaN
  `fund_cash` or `dividends` entry raise, as an absent key does. A stored NaN IV on a row that is not BS European
  gives σ NaN with `iv_failed` (code `nan_snapshot_iv`; an absent key raises); on a BS-European row a NaN or
  absent IV is solved from the mark (`iv_from_mark`). A NaN or missing settlement gives NaN with
  `missing_settlement`. NaN plus a flag only where specified: IV failure (`iv_failed`, actual from marks with
  `marks_fallback`), missing settlement, Dirac cell, engine error, Greek not computed. A row with S = 0 or a NaN
  spot has every display value NaN, counted.
- **Taylor levels and modes.** Greeks raw (θ, charm, veta d/dt per year, so the signs are +):

  | Level / mode | Components (N applied) | Order of the residual |
  |---|---|---|
  | A | ΔΔS + ½ΓΔS² + νΔσ + ΘΔt | third along pure spot moves; second on joint moves |
  | B (default) | A + ρΔr + εΔq + vanna·ΔSΔσ + ½volga·Δσ² + charm·ΔSΔt | third along (S, σ) with Δt = Δr = Δq = 0; second otherwise (GP-16, GP-26) |
  | B+ (extension, off by default, BS European only) | B + veta·ΔσΔt + ½Θ_tt·Δt² | third in (S, σ, t) with Δr = Δq = 0 |
  | avg (`level=None`) | ½(g0 + g1)·Δx for Δ, ν, Θ, ρ, ε; no second-order term; info `delta_convexity` (GP-25 label) | third; uses t1 Greeks, so `point_in_time=False` |

  avg excludes every level (GP-04). A Greek that was not computed contributes exactly 0 where its move product is
  0 and NaN (listed in `missing`) where it is needed; a computed NaN always propagates. Equity rows: delta = E·ΔS
  and every other component 0.0. Each result stores its truncation label verbatim.
- **Residual and actual.** Residual = actual − Σ explain (scenario error = P&L − Taylor, same sign), always
  reported and never forced to 0. `actual_source="model"` (default) is full revaluation, with a
  `mark_model_gap` info row when both marks exist; `"marks"` is N(mark1 − mark0), equity marks being the spot. A
  NaN model actual falls back to the marks (`marks_fallback`, label "traded").
- **Revaluation.** Factors (t, S, σ, r, q). Full = N(V1 − V0); step-wise follows `step_order` (`split_spot`
  splits the spot step into `spot_delta` and `spot_gamma_higher`); Shapley over k ≤ 5 factors (default all five,
  32 batched pricings per position) is an allocation convention. A moving factor left out of `factors` goes to
  component `other` with flag `unlisted_factor_moved`, so components telescope to N(V1 − V0) within
  1e−12·max over subsets |V(A)|·|N| (GP-19 clarification).
- **Measure labels (GP-27).**

  | Quantity | Label |
  |---|---|
  | Spot, option marks (`MarketSnapshot.MARK_MEASURE`); an IV inverted from a mark | `traded` |
  | Model values, Greeks, Taylor and revaluation components, model actual, model-valued event rows | the pricer's Q label: `Q` (GBM engines), `Q-model:merton`, `Q-model:heston`, or a callable's declared Q label |
  | Equity rows; mark-valued actual and event rows; intraperiod_trading, fees; financing and dividend rows; parity quality | `traded` |
  | `beta_opt`, beta-adjusted notional | the row's `beta_measure` (`P` or `P-forecast:<m>`) |

  Every result type carries a validated `measure` (or per-row labels) and `units`. P never appears in an
  attribution row and never enters a Q sum; `Translation.totals` keeps pricing and beta sums in separate dicts.
- **Seeds for books (L12).** Every public entry point resolves `seed` once with
  `dlab.exposure.pricing.resolve_book_seed` (int → itself; Generator → 16 drawn bytes; None → recorded entropy)
  and passes that int base to every internal call. A stochastic row's seed is the 128-bit blake2b of
  `f"{base}\x1f{position_id}"`: independent of row order and identical across t0 / t1, grid cells and Shapley
  subsets (common random numbers, `diagnostics["crn"] = True`). `seed=diagnostics["seed"]` replays the call.
- **Event buckets and the NAV / cash identity (L2, L3).** Per `position_id`: n_held = sign(n0)·min(|n0|, |n1|)
  when the signs agree (else 0), closed n_c = n0 − n_held, opened n_o = n1 − n_held. Trades (`TradeRow`, + = buy,
  price per unit of underlying) lie in (t0, t1] and reconcile Σq = n1 − n0; a position present in both books must
  be the same contract. Buckets: closed_trade n_c·M·(P_c − V0); new_trade n_o·M·(V1 − P_o);
  intraperiod_trading (round trips inside the period); fees −Σ fees; expiry N_exp·[payoff(S_settle) − V0], with
  S_settle = S1 when the option expires at t1, else `settlement[u]` (missing → NaN plus `missing_settlement`);
  financing per fund cash0·(e^{r0·Δt} − 1) on the "<cash>" ids (0.0 flagged `financing_not_supplied` without
  `fund_cash`); dividend rows from `dividends` (`dividends_not_supplied` on equity actual rows otherwise). A roll is
  a closed_trade and a new_trade sharing `link_id`. Identity, asserted and reported in
  `diagnostics["nav_identity"]`: ΔNAV = Σ_book1 N·V1 − Σ_book0 N·V0 + C_trades + Σ N_exp·payoff + financing +
  dividends = Σ actual (held) + Σ event + Σ cash. Corporate actions, assignments and exercises raise.
- **Edge routing** (`dlab.attribution.report` docstring). Expired in period → expiry bucket, out of Taylor and
  revaluation; short-dated (τ0 < `short_dated_tau`) → Taylor plus a `model_revaluation` info row; IV failure at t0
  → every component NaN, actual from marks; IV failure at t1 only → vol terms NaN; Dirac cell, engine error or a
  Greek not computed → that term NaN with its flag. No route returns a plausible-looking number silently.
- **Explain diagnostics.** No default thresholds: `ExplainThresholds(abs_floor, rel)` is the owner's call;
  `ExplainThresholds.provisional(abs_floor)` uses rel 5% and is labelled provisional.

## 9. Defined-outcome structures (`dlab.structures`) [in force since P4]

Owner decisions D6 and D7 and the lead defaults S1–S16 of the Phase 4 contract
(`docs/contracts/phase4_contract.md` §0.3); the open owner questions are listed in `CHANGELOG.md` (v0.5.0). The
four-leg FLEX package of a buffer fund is, in role order (deep, buffer_start, buffer_end, cap): a long call at K_d,
a long put at K_a, a short put at K_b and a short call at K_c (the "plug").

- **Units.** Strikes, spots and leg values are currency per share; "per share" means per reference share of the
  fund (one share-equivalent of each leg). Caps and returns are decimal (0.157 = 15.7%); cap differences are decimal
  or bp (`_schema.BP` = 1e−4). Vols and vol shocks are absolute decimals (0.01 = 1 vol point). T and t are ACT/365F
  years. USD amounts apply N = side·contracts·`CONTRACT_MULTIPLIER` (100, the only place the number appears); the
  ticket "Multiplier" m is the budget fraction, not the contract multiplier. Per-leg arrays are (4,) in role order;
  result scalars are Python floats; marks, pricers, `leg_sigma` and `sleeve_value` follow R1.
- **Three levels (S1, D6).** A structure has three independent levels: the pricing (execution) spot, held by the
  pricer and never inferred; the budget reference `ref`; and the strike-setting level L (`strike_setting_level`,
  None → `ref`).

  | Quantity | Defined on |
  |---|---|
  | Budget | m·ref (SPEC §7 item 2 default; §15 #1) |
  | Fixed strikes K_d, K_a, K_b | ratio·L (default ratios 0.01 / 1.00 / 0.90) |
  | Solver bracket and its 10× expansion cap | ratios of L (default (1.01, 3.0)·L, doubling up to 10·L) |
  | Cap, primary | `cap_vs_level` = K_c/L − 1 |
  | Cap, secondary | `cap_vs_reference` = K_c/ref − 1 |

  Always quote the basis: on Ticket B the two caps differ by 73.96 bp (17.0894% vs L, 17.8291% vs ref; DO-11).
  The inception identity holds at any pricing spot: package = m·ref and NAV per reference share = ref, both to
  1e−8·ref. D6 is realized through the terms fields, not `solve_plug` arguments (§15 #20). Ratio terms are
  `BufferCapTerms` (plug solved); dollar terms are `SetStructure` (all four strikes set); there is no
  `strike_convention` field (S16).
- **Cash sleeve (D7, S2).** sleeve_t = (1 − m)·ref·e^{(r_s − e)·t} per reference share, with D7's S0 read as ref.
  r_s is the structure's `sleeve_rate` or, when that is None, the pricing rate r of the call that values the
  sleeve, held constant over [0, t]; the source is recorded as `"terms"` or `"pricing_rate"`. e = `expense_rate`
  is a continuous drag on the sleeve only (≥ 0, default 0). Fund NAV per reference share = package + sleeve(t).
  DO-04's static plateaus are the case r_s = e = 0 (`sleeve_rate=0.0`). No curve, no fund-level fees, no shares
  outstanding.
- **Clocks (S3, S4).** Date-only inputs (`datetime.date`, `"YYYY-MM-DD"`, a day-unit `datetime64`) are stamped
  at `STRUCTURE_TIME_OF_DAY` = 20:00 UTC (16:00 New York in EDT) by `structure_instant`, the one classifier;
  instants (datetimes, timed ISO strings, sub-day `datetime64`) pass through `to_utc_instant` unchanged, so a
  midnight-UTC datetime stays midnight. Valuation and expiry share the time of day, so date-based τ is whole
  days/365. T_term = `term_years` if given (clock `"term_years"`), else `year_fraction(trade, expiry)` (clock
  `"dates"`: Ticket A 364/365, Ticket B 367/365). Every solve, mark and grid requires the pricer's T to equal
  the clock's T_remaining within 1e−12 years (`ClockError` naming both). A valuation before the trade raises;
  past the end raises "after expiry", where the end is the expiry instant on the dates clock and trade + T_term
  on the term_years clock (whose dated expiry is then informational). A `t_elapsed`-only clock stamps
  as_of = trade instant + t (µs-rounded), never the trade instant, so a Book built from it re-derives the right τ.
  The FLEX settlement instant (AM vs PM) is open (§15 #9).
- **Structures as Books (S10).** A structure is four European Option rows sharing `structure_id` in a
  `dlab.exposure` Book (`structures.bridge`): quantity side·contracts, multiplier 100, `expiry_at` the expiry
  instant on the dates clock and `expiry` = T on the term_years clock. Blotter values, IVs and Greeks come from
  `price_positions` on that Book; a buffer-fund reset is a new `solve_plug` on the next period's terms.
- **Marks (S9).** Marks see the strike only, never spot: a spot bump cannot move σ(K) (sticky-strike, results
  carry `vol_move="sticky_strike"`). `LogMoneynessSkew` σ(K) = max(atm − slope·ln(K/F)·atm, floor) holds F as a
  frozen constructor argument (DO-17); `LogMoneynessSkew.at_forward` computes F = S·e^{(r−q)T} once, visibly, and
  `with_market` on a pricer keeps the marks object. A rate re-solve must state `reanchor_forward` (no default).
  `PerLegMarks` interpolates σ in ln K by a declared rule (`linear_logk` or `pchip_logk`) and refuses strikes
  outside its nodes unless `extrapolation="flat"` is declared; PCHIP keeps vols monotone, not prices convex
  (DO-20). A leg bump is keyed by role (`leg_marks`; DO-03): the cap bump moves every trial strike of the short
  call and never the deep call. Masked-array strikes raise; NaN strikes propagate.
- **Pricers.** A `PackagePricer` holds spot, r, q, T, `measure`, `model_id`, `vega_kind` and `vol_basis`, which
  equal what `price_positions` reports for its `pricer_spec()`. Engines: BS marks (`bs_iv`), CRR/LR lattice and
  Crank-Nicolson PDE (`bs_iv`, method-check rows; the PDE is priced one strike per call), Merton
  (`model:merton:sigma`) and Heston (`model:heston:sqrt_v0`, adaptive quadrature only). Model parameters are
  risk-neutral and uncalibrated; Merton's diffusion σ for the T1 row is `variance_matched_sigma`, which raises on
  a binding floor.
- **Deep-leg guard (S5; ERRATA DO-26).** Every solve and mark checks the engine's deep call C(K_d) against a
  reference before any cap is computed, when ln(F/K_d) ≥ 3, and always records the forward intrinsic
  FI = S·e^{−qT} − K_d·e^{−rT} and the implied deep put C(K_d) − FI (genuine value, not error).

  | Engines (`vol_basis`) | Reference | Tolerance (per share) | Nature |
  |---|---|---|---|
  | BS marks, lattice (`bs_iv`) | BS closed form at the leg's σ | 1e−6 absolute | exact reference; the lattice error ∝ S, so its domain shrinks as S grows |
  | PDE grid (`bs_iv`) | BS closed form at the leg's σ | 1e−5·S | exact reference; the error is spatial, S·e^{−qT}·T·dx²·[(r − q)/6 − σ²/24], validated at the mock carry for 301×200 with 0.05 ≤ σ ≤ 0.5, T ≤ 367/365 (outside it raise `n_space` or flag) |
  | Merton, Heston (model parameters) | forward intrinsic | 1e−6 absolute | negligibility assumption, not an identity |

  Failure kinds: `"vs_reference"` (a `bs_iv` engine misses the closed form, or any engine returns NaN, with the
  engine's own texts in `diagnostics`), `"arbitrage"` (a model engine below FI − tol; DO-01) and
  `"negligibility"` (a model engine above FI + tol, possibly genuine fat-tail value). `solve_plug`,
  `mark_structure` and `compare_engines` take `on_deep_leg="raise"` (default) or `"flag"` (records the check,
  sets `deep_leg_ok=False`, reports the cap, which is never pinned). `mark_curve` and `structure_scenario_grid`
  have no `on_deep_leg`: they refuse `"vs_reference"` and `"arbitrage"` before pricing and record
  `"negligibility"` (§15 #5(d)). The deep leg's blotter IV is always None (`iv_code` "deep_leg_suppressed",
  `iv_engine_code` keeps the raw code; S7).
- **Solve (`solve_plug`).** g(K) = fixed − C(K) − m·ref with the fixed legs priced once; existence diagnoses
  a–d (DO-06: c* ≤ 0, c* ≥ S·e^{−qT}, plug below K_lo, plug above 10·L); a uniqueness pre-check (400-point
  call-spread grid for strike-dependent marks, rerun after expansion, refusing an increase above 1e−12·L; 3
  probes otherwise); brentq at xtol_eff = min(xtol, ½·1e−8·min(ref, L)) (DO-12 clarification); and two NaN-safe
  budget post-checks at 1e−8·ref (adapter and Book path). A solve never returns a root it could not verify;
  sweeps (`cap_curve`) record typed per-point failures as NaN plus a diagnostic.
- **Greeks and dollarization (S8).** Greeks are opt-in everywhere (`greeks=False`, including `mark_structure`).
  Raw package Greeks are Σ side_i·g_i per share with the engine's `vega_kind` and `vol_basis` (Heston vega is per
  1.00 of √v0). Dollar Greeks come only from `dlab.exposure.aggregation.aggregate` on the structure Book
  (default `ConventionSet()`), with the keys `DOLLAR_KEYS` = delta_dollars, gamma_pnl_1pct, cash_gamma_1pct
  (only under `ConventionSet(gamma="cash_1pct")`), vega, theta, rho, rho_b, epsilon; a missing key stays NaN and
  is listed. No field or key is named `gamma_usd`. Greeks are never summed across engines. No `/365`, `/252`,
  `*100`, `/100` or `*0.01` appears in `dlab/structures` (tokenize scan); one calendar day is
  `1.0 / daycount.DAYS_PER_YEAR`.
- **Measure labels.** Single-label results carry `measure`; results that mix labels carry `measures` (field or
  series → labels) and no `measure`. Input grids (`S_T`, `spots`, strikes) get units only.

  | Quantity | Label |
  |---|---|
  | Leg prices, package values, Greeks, IVs inverted from them | the pricer's label: `Q` (BS, lattice, PDE), `Q-model:merton`, `Q-model:heston` |
  | Cash sleeve | `traded` |
  | Forward intrinsic; the contractual expiry payoff | `Q-model-free` |
  | Fund NAV and returns (package + sleeve) | (pricer label, `traded`) |
  | Expiry NAV and plateaus (payoff + sleeve) | (`Q-model-free`, `traded`) |

  P is never involved. `EngineTable.measures` maps each row name to that row's label, plus `bs_flat_caps` →
  ("Q",) for the cached BS-flat baseline caps.
- **Typed exceptions.** All subclass `StructureError(ValueError)`, so "invalid input raises ValueError" still
  holds; callers and tests read attributes, never message text: `PlugExistenceError` (`.case` a–d, `.c_star`,
  `.threshold`, `.detail`), `DeepLegError` (`.kind`, `.check`, `.pricer`), `MarksArbitrageError`
  (`.max_increase`, `.at_K`, `.grid`) and `ClockError` (`.kind`, `.clock`, `.values`). `deep_leg_check` itself
  never raises.
- **Inputs and results.** Contract terms and market inputs refuse NaN, ±inf and bools, naming the argument;
  arrays passed to marks, pricers and payoff grids propagate NaN cell by cell. Result types are frozen,
  keyword-only dataclasses with `eq=False` (compare fields, never objects); value types (Leg, the terms
  classes, Clock, FlatVol, LogMoneynessSkew, ShiftedMarks, the pricers) keep `eq=True`. Mapping fields,
  including nested diagnostics, are read-only, and array fields are read-only copies. Every numeric field has a
  units entry.
- **Deterministic (S12).** No Monte Carlo pricer and no RNG anywhere in `dlab/structures`; no structures
  function takes `seed`. numpy + scipy only; matplotlib lives in `dlab.viz.structures`, loaded lazily inside
  each plot function.

## 10. Variance swaps, MFIV, path engine, Merton-73, structural [in force since P5]

Modules: `dlab.models.paths`, the MFIV / quadrature / Algorithm E functions of `dlab.measures`, `dlab.varswaps`,
`dlab.models.black_scholes.price_generalized`, `dlab.models.perpetuals`, `dlab.models.barriers`,
`dlab.models.exercise`, the American boundary diagnostics of `binomial` / `finite_difference`, the `dlab.diagnostics`
bounds battery and `dlab.structural`. The rules are the lead defaults V1–V15, M1–M12 and C1–C8 of the Phase 5
contract (`docs/contracts/phase5_contract.md` §0.3 and §0.5, with the "Amendments after review" at its end); the
open owner questions are listed in `CHANGELOG.md` (v0.6.0). R1 shapes, D-inf, D-measure, R3 seeds, opt-in Greeks and
the single-or-mixed measure rule of §9 apply to every new function: closed forms (`price_generalized`, perpetuals,
barriers, structural, warrants, the varswaps kernels and unit helpers) follow R1 and propagate NaN cell by cell;
Monte Carlo entry points take scalars only; contract terms, simulation parameters and realized prices refuse NaN.
Result types are frozen keyword-only dataclasses with `eq=False`; the value and specification types `BarrierSpec`,
`VarSwapTerms`, `ConstantDollarDividend`, `StrikeSchedule`, `RouteCheck`, `RouteResult`, `FreeBoundaryConditions`,
`Finding` and `TolerancePolicy` keep `eq=True`. Mapping fields (nested diagnostics included) are read-only, array
fields read-only copies, result scalars Python floats, and every numeric field has a units entry. Unreachable
numerics give NaN plus a reason code; sweeps (term structures, grids) record per-point failures as NaN plus a status.

- **Units.**
  - Prices, strikes, spots, firm value V and debt face F are currency. Rates, yields, vols and variances are decimal
    annualized, τ in ACT/365F years. A credit spread is decimal per year, continuously compounded.
  - **Variance-swap contract quantities** (strike, realized and fair variance, notionals, payoff, MTM) are in
    contract units inside `dlab.varswaps` (V8): vol pts = 100 × decimal vol, var pts = 1e4 × decimal annualized
    variance. `notional_vega` is currency per vol pt, `notional_variance` currency per var pt, N_vega = 2·K·N_var.
    The ×1e4 and ×100 factors and A = 252 exist only in `dlab.varswaps.conventions` (`VAR_POINTS_PER_UNIT`,
    `VOL_POINTS_PER_UNIT`, `DEFAULT_ANNUALIZATION`, `CAP_MULTIPLE` = 2.5, and the `to_/from_var_points`,
    `to_/from_vol_points` helpers); the one decimal → var-pt adapter is `fair_strike` (ERRATA VS-13). A tokenize scan
    of `dlab/varswaps` (except `conventions.py`) and of `dlab/structural` refuses the number tokens 1e4, 1e-4, 10000,
    100, 0.01, 252 and 365 and the operators `/365`, `/252`, `*100`, `/100`, `*0.01`. A strike below 1 vol pt raises
    unless `allow_small_strike=True` (a decimal vol passed by mistake).
  - **MFIV** `implied_variance` is decimal variance per year of the T passed (σ²_MF); contributions and the error
    estimates are in the same unit (ERRATA VS-13).
  - **Paths:** GBM and Merton paths in currency; ABM paths in the caller's absolute units (σ in units per √year).
  - **New Greek extras** state their unit in `units`: `dV_dDF` price per 1.00 of discount factor, `dV_dTeff` price
    per 1.00 of total variance (decimal²), `dV_dcarry` price per 1.00 of carry factor.
  - **Swap vega (V12):** `vol_vega` is raw, ∂V/∂(decimal fair vol) = 100 × the per-vol-pt value; `variance_vega` is
    currency per var pt (linear). The per-vol-pt display goes only through
    `dlab.greeks.units.to_display(GreekVector(vega=vol_vega), spot=1.0)["vega"]` (9,512,294.2450 → 95,122.94245 at
    inception, r 5%). It is a derivative with respect to the model-free fair vol, not a BS σ, and never enters
    `exposure.aggregate` (VS.C14 was moved to P8 and is not built there: owner-gated, pending under owner
    question q22).
- **Measure labels and model ids.** P and Q are never summed. Input grids (strikes, spots, times, `otm_price` as
  supplied) get units only.

  | Quantity | Label |
  |---|---|
  | `SimulatedPaths`, `BarrierPaths`, `PathEstimate` | the caller's `measure` (default `"P"`); `"traded"` and `"Q-model-free"` raise (simulated paths are neither quotes nor model-free) |
  | `knock_out_call_mc` | `"Q"`, model_id `paths:knock_out_call:<bridge\|discrete>:<weighted\|sampled>` |
  | `MFIVResult` (mixed) | strip_variance, contributions, atm_correction, wing totals, edge shares, discretization_estimate → (`Q-model-free`); truncation_estimate → (`Q-model:bs_flat_edge`); implied_variance, implied_vol → (`Q-model-free`), or (`Q-model:bs_flat_edge`) under `wing_extrapolation="flat_edge_vol"` (a model-dependent component makes the sum model-dependent) |
  | legacy `model_free_implied_variance` dict | `"Q-model-free"` (it was `"Q"` before P5), or `"Q-model:bs_flat_edge"` when extrapolated |
  | `MFIVTermStructure` (mixed) | implied_variance, total_variance and `interpolate_total_variance` output → the per-expiry implied_variance label (one wing policy per call) |
  | `QuadratureVariance` | the caller-declared Q label of the price callable (validated) |
  | `AlgorithmEResult` (mixed) | q_density, bl_mass, bl_mean → (`Q`); MFIV fields → the MFIV rule; p_density → (`P-forecast:lognormal`) (user-supplied μ_p, σ_p); fear_ratio, sdf → (`Q`, `P-forecast:lognormal`) (a ratio, never a sum) |
  | `RealizedVariance` | `"P"` for raw arrays and `"traded"` / `"P"` price series; a `"P-forecast:<m>"` series keeps its label; `"Q"`, `"Q-model:<id>"` and `"Q-model-free"` series raise ValueError naming `prices` |
  | `FairStrike` | the MFIV implied_variance label (`"Q-model-free"`, or `"Q-model:bs_flat_edge"` when extrapolated) |
  | `VarSwapMark` (mixed) | value → (`traded`, fair label) before expiry and (`traded`) at expiry; realized_leg → (`traded`); remaining_leg, variance_vega, vol_vega → (fair label) |
  | `HedgeSimResult`, `HedgeErrorStudy`, `AccumulatorExpectation` | the paths' P label (`"P"` or `"P-forecast:<m>"`); the Greeks used are Q, recorded as `diagnostics["greeks_measure"] = "Q"` |
  | `LogContractReplication` | the paths' validated label, P or Q (the identity is pathwise and holds under any drift; ERRATA VS-17) |
  | `JumpBias` | `"Q-model:merton"` (the bias is r-independent; ERRATA VS-09) |
  | `price_generalized` | `"Q"`, model_id `black_scholes:generalized` |
  | perpetuals, barriers | `"Q"`, model_ids `merton73:perpetual_put`, `merton73:perpetual_put_q`, `merton73:perpetual_call_const_div`, `merton73:callable_warrant`, `merton73:down_and_out`, `merton73:perpetual_down_and_out` |
  | `escrowed_binomial_price` | `"Q"`, model_id `binomial:crr_escrowed` |
  | `RouteResult`, `FreeBoundaryConditions` | none (a decision, a specification): units only |
  | `BoundsReport` | the input marks' label passed through (`"traded"` for market marks, `"Q"` / `"Q-model:<id>"` for model output); the checker produces no prices |
  | `StructuralResult`, `WarrantResult` | `"Q"`, model_ids `bs1973:structural`, `bs1973:warrant` ([X] general dilution), `bs1973:warrant_doubling`, `bs1973:warrant_equity` |
  | BS-73 Figure 1 and hedging-illustration data; Merton-73 figure data | `"Q"` |
  | Variance-swap figure data | per series, as its source (strip weights and gamma `"Q"`; hedge P&L `"P"`) |

  Inside `mark_variance_swap` the realized-to-date leg is a fixing of traded closes (`"traded"`), while
  `realized_variance()` itself is `"P"` (V11). The mark refuses a forecast-labelled `RealizedVariance` and one built
  with `divisor="actual"` before the last observation (both naming `realized_elapsed`), and records
  `diagnostics["realized_flags"]` and `["realized_divisor"]`.
- **Path engine (`dlab.models.paths`; V1–V4).** A new module, not `monte_carlo.py` (plan deviation): `monte_carlo`,
  `merton`, `heston` and `data.synthetic` are unchanged and `paths` imports none of them; `data.synthetic.gbm_paths`
  is not delegated (a wiring test asserts equal paths from equal draws).
  - **Explicit drift (V2).** `mu` is required (no default) for every model and `measure` defaults to `"P"`. With
    a `"Q"` or `"Q-model:<id>"` label the keyword-only `r` and `q` are required and
    |μ − (r − q)| ≤ 1e-15·max(1, |r − q|) is checked (ValueError naming `mu`); for ABM a Q label also needs r = q
    (μ = 0: a forward or futures price; review amendment). With a P label `r` / `q` are optional and only
    recorded. `knock_out_call_mc` sets μ = r − q itself. ERRATA VS-15's "default μ = r − q" is overridden: μ is
    required everywhere in P5 (plan deviation).
  - **Streams (V3, normative).** `rng, info = make_rng(seed)`, then one `rng.spawn(3)` per call (Poisson counts,
    jump normals, bridge uniforms). Diffusion normals come from `rng` in path order exactly as
    `data.synthetic.gbm_paths` draws them (antithetic: first-half rows, partners negated); the child streams draw
    shape (b, n_steps), or (b_pairs, 2, n_steps) under antithetic sampling, so every result is independent of
    `batch_size`. Default batch rows max(2, 2**22 // (n_steps + 1)), rounded down to an even number under
    antithetic sampling.
  - **Brownian bridge (V4).** Exact for GBM (barrier log-linear in t) and ABM (linear in t). On Merton paths jumps
    inside a step are not monitored: flag `bridge_approximate_with_jumps`, never tested as exact.
  - No Monte Carlo Greeks are built in: `dlab.greeks.numerical.numerical_greeks` with a callable wrapper, a fixed
    seed and h_S ≈ 1e-2·S (ERRATA MS-10).
- **MFIV (`dlab.measures`; V5–V7).**
  - **One implementation** (`mfiv_from_prices`, plan §1.5): the legacy `model_free_implied_variance` delegates to
    it with its positional signature, keys and default numerics; `varswaps`, Algorithm E and (P6) the VRP wrap it.
    F and DF are exogenous and required in `mfiv_from_prices` (ERRATA VS-18). The legacy wrapper's parity puts are
    the verbatim pre-P5 C − S·e^{−qT} + K·e^{−rT} only when F and DF are both None, else C − DF·(F − K) (review
    amendment); it ravels column vectors as before P5.
  - **Strip (CBOE; ERRATA VS-03, VS-16).** K strictly ascending, at least 5 strikes, and `K[0] ≤ F ≤ K[-1]` or a
    ValueError naming the forward (before P5 a non-bracketing grid silently used K0 = K[0]); K0 = the largest strike
    ≤ F, Q(K0) = ½(C + P); ΔK central inside, the full one-sided gap at both ends;
    σ²_strip = Σ (2/T)·ΔK_i·Q_i/(K_i²·DF) − (1/T)(F/K0 − 1)².
  - **Error estimates, always reported separately (V6; ERRATA HP-20, VS-14).** Truncation: flat edge implied vol,
    labelled `"Q-model:bs_flat_edge"` [H], integrated by composite Gauss-Legendre in log-strike with a scipy quad
    fallback (`diagnostics["truncation_quad"]["method"]`). Edge IV codes `ok`, `low_vega` (flag
    `edge_iv_low_vega`) and `at_lower_bound` (that wing 0, flag `edge_price_at_bound`) are usable; only the NaN codes
    of `implied_vol` make it NaN, with `diagnostics["truncation_reason"]`. Discretization: the edge-consistent
    Richardson estimate [X] on the odd sub-grid; a missing K0 leg of the pair is filled by parity at (F, DF)
    (`diagnostics["discretization_parity_legs"]`) and a one-sided K0 offset is added back; depending on the grid
    phase it over-states the true error by up to about 21% at ΔK/F ≈ 5% (about 4% at 1%). Truncation biases the
    strip low, coarse spacing biases it high, O(ΔK²).
  - **Wing policy.** `wing_extrapolation="none"` (default) keeps the estimate model-free; `"flat_edge_vol"` adds the
    truncation estimate and relabels. A NaN extrapolated total has status `"truncation_unavailable"`, never `"ok"`.
  - **Chain path (V7, normative order).** American snapshots raise unless `allow_american=True` (flag
    `american_quotes_european_strip`); (1) `filter_quotes` with the zero-bid and spread rules forced off (passing
    either in `filters` raises); (2) the put-call parity gate per expiry through
    `dlab.exposure.quality.parity_quality` (tol = max(1e-6·S, k·Σ half-spreads)), `parity_gate` `"flag"` (default:
    report only), `"drop"` or `"raise"` (status `parity_breach`); (3) the forward: `"snapshot"` (default),
    `"parity"` (OLS fit) or a float; (4) K0 and OTM selection (`k0_one_sided` with the available mid); (5) the CBOE
    zero-bid walk (`zero_bid_stop` = 2 consecutive zero bids); (6) the optional relative-spread filter on bid > 0
    rows only (`max_rel_spread=None`); (7) the strip. `MFIV_STATUS` = ok, forward_not_bracketed, too_few_strikes,
    nan_in_strip, no_quotes, parity_breach, forward_unavailable, truncation_unavailable; a term structure records a
    failed expiry as NaN plus its status, and `fair_strike_from_chain` raises naming it. There is no open-interest
    filter (`OptionChainSnapshot` has no OI field).
- **Variance swaps (`dlab.varswaps`; V8–V15).**
  - **Realized variance (V9).** Log close-to-close returns (computed as log1p of the simple return), no mean
    subtraction, A = 252. Default divisor `"expected"` (A/N_exp); `"actual"` (A/N) sets `divisor_actual_n`;
    N < N_exp sets `n_obs_lt_expected`; N > N_exp raises. The elapsed basis σ²_{0,t} uses A/n_t (ERRATA VS-04).
    Non-positive, NaN or fewer than 2 prices raise: holidays and disruptions are handled upstream.
  - **Basis (V10; ERRATA VS-04, VS-12).** Fair strike on the realized basis = 1e4·σ²_MF·τ_cal·A/N_rem, with N_rem
    from `core.daycount.busdays_between(start, end, holidays, inclusive="end")` and an explicit holiday list;
    weekend and holiday variance is assumed carried by the next close-to-close return. A ratio τ_cal·A/N_rem
    outside [0.5, 5] sets the heuristic flag `basis_ratio_unusual`.
  - **MTM (V11, V13).** Value = DF·N_var·[(n_t/N_exp)·σ²_{0,t} + ((N_exp − n_t)/N_exp)·K²_{t,T} − K²] with a
    curve-safe discount (a DF, or a `DiscountCurve` observed at the mark date with `tau_remaining`). The cap
    ((2.5·K)² var pts by default; a cap below K² raises) applies in the expiry payoff only; a mid-life MTM of a
    capped swap is still NaN with reason `CAP_REASON` = `cap_requires_vol_of_vol_model (P7)` (the literal reason string is pinned); since P7, `dlab.varswaps.convexity.capped_variance_expectation` prices the cap, E[min(X, c)], under a declared Heston law (§12), and wiring it into the mid-life mark is deferred (owner question 19).
  - **One hedging ledger (V14).** Every hedging simulation wraps `dlab.attribution.variance.hedged_pnl_ledger`
    (P-labelled paths with an explicit μ, financing at r, dividends q on the hedge, `cost_rate` default 0 flagged
    `transaction_costs_zero`, no near-expiry gamma capping). The varswaps wrappers refuse ABM paths themselves (the
    ledger would accept strictly positive ABM paths). The per-path gamma / allowance split is opt-in
    (`option_hedge_sim(decompose=True)`). The Black-Scholes (1973) discrete-hedge study `hedge_error_study` (C7) is
    the short-option hedger (`N = −1`), P&L future value at T, rebalancing at every path time including t0; it
    never asserts μ-invariance at finite Δt (ERRATA BS-07) and asserts E^Q[P&L] = 0 at μ = r − q instead (for any
    q, since the ledger change below). Its Derman-Kamal reference is on the PV basis, with the sd-basis copy in
    `diagnostics["derman_kamal_on_sd_basis"]`.
  - **Jump bias (V15).** `"Q-model:merton"`; the analytic, numerical-strip and simulated parts are reported
    separately.
- **P3 ledger dividend convention (changed in P5; owner confirmation requested).** `hedged_pnl_ledger` credits the
  dividend on the hedge in kind at the step-end price: cash_{i+1} = cash_i·e^{rΔt} − N·Δ_i·S_{i+1}·(e^{qΔt} − 1)
  (known at t_{i+1}, so still point-in-time). The ledger is exactly self-financing and E^Q[P&L] = 0 at μ = r − q for
  any q (before: S_i, an O(Δt) bias of −0.3626 at r 10%, q 5%, T 2, n 2). The accumulator, q = 0 runs and
  `gamma_theta.hedged_pnl` (GV.C07, left point) are unchanged.
- **Merton (1973) closed forms (M1–M7).** Layout: `perpetuals` (Eq. 46, 52, 62 and the [X] q-put), `barriers`
  (Eq. 55, 57), `exercise` (router, `FreeBoundaryConditions`, escrowed lattice). Paper-faithful functions are
  separate from the [X] ones (`perpetual_american_put` vs `perpetual_american_put_q`, equal at q = 0 to 1e-14).
  - `price_generalized` (Eq. 38/40) maps to the flat equivalents and calls `dlab.greeks.bsm` on the unit clock
    (T = 1, r1 = −ln DF, σ1 = √T_eff, q1 = −ln c), so the price does not depend on `tau`; `tau` only rescales the
    clock Greeks (theta is the flat-equivalent constant-zero-rate roll, labelled; a curve-roll theta is deferred).
    T_eff is the variance of ln(S/P) (ERRATA ME-23); Merton's footnote-62 proportional-dividend formula is the
    carry factor c = e^{−qτ} with the yield inside d1 (ERRATA ME-18).
  - Eq. 46 is `S·Q(γ+1, x) − (d/r)·Q(γ, x)` with `scipy.special.gammaincc`; the hyp1f1 / Kummer / `hyperu` forms are
    banned in library code by a code-token scan (ERRATA ME-01, ME-12). Its relative accuracy degrades at very low σ
    far below d/r (1.4e-8 at σ 0.5%), with the absolute error at rounding level.
  - Perpetual put: r ≤ 0 raises (no finite optimal boundary); no γ floor (ERRATA ME-25); σ = 0 → (K − S)+ with flag
    `sigma_zero_limit` (Eq. 52 only; the [X] q-put raises at σ = 0); at S = C* gamma is the continuation-side limit,
    flag `gamma_one_sided_at_boundary`.
  - Barriers: the paper's q = 0 formula with B(τ) = b·K·e^{−ητ} (η is Merton's barrier growth rate, not the Eq. 29
    coefficient η_h; ERRATA ME-24); b = 0 is an explicit vanilla branch (ME-03, ME-22); b > 1 and η < 0 raise
    (ME-19); S ≤ B(T) → 0 with flag `knocked_out`; concavity is a property of the perpetual Eq. 57 only (ME-04).
    Greeks are delta and gamma only (vega, theta, rho None). Eq. 55 equals the American down-and-out only for
    r ≥ 0: r < 0 cells carry the per-cell flag `negative_rate_european_only` (prices unchanged).
  - Homogeneity holds when every currency input scales (d in Eq. 46, the call price in Eq. 62; ERRATA ME-10).
- **Exercise router (M4) and escrowed lattice (M9).** `exercise.route` is a pure function; `dlab.api` is unchanged.
  Flat gates reuse `approximations._call_gate` / `_call_band` (ERRATA ME-26 supersedes the catalog ME.C10 wording:
  a call is exact iff q ≤ min(r, 0)); the curve gate is max_t P(t,T) ≤ 1 (ME-08, ME-16); Eq. 12 is checked just
  before every ex-date and at every curve pillar (ME-06); Eq. 11 uses calendar strikes, each in force on
  [t_{j+1}, t_{j+2}) (ME-07). Merton's t is time to expiry. `escrowed_binomial_price` builds the CRR tree on
  S̃ = S − PV of the dividends going ex in (0, T] (discounted to their pay times); node times are t_i = i·dt, and
  a node on an ex-date is ex-dividend (remaining dividends are those with ex-date > t_i + 1e-15).
- **American boundary diagnostics (M8; `binomial` CRR / LR and `finite_difference`).** Only American runs whose
  numeric inputs are all 0-d, from the base solve only (Greek bump legs never record; prices bit-identical):
  - `diagnostics["exercise_boundary_curve"] = {"t", "tau", "S_star", "node_spacing"}` (read-only arrays over steps
    0 … n − 1) and `diagnostics["boundary_at_valuation"] = {"S_star", "tau", "distance" = ln(S/S*), "step",
    "tau_gap" = T − tau}` from the earliest step with a finite S* (a CRR tree cannot read S* at τ = T; FDM resolves
    τ = T, tau_gap 0). A node counts as exercised only if intrinsic > 0 and intrinsic > continuation +
    64·eps·max(K, S_node) (a tie is indifference). The raw CRR S* is monotone in τ within each step parity only.
  - **Censoring (CRR / LR).** A step's S* is recorded only when the step brackets the boundary (put: the top node is
    not exercised; call: the bottom node is not); a step whose whole tree is exercised is NaN. `boundary_note` starts
    with "spot inside the exercise region" when the spot node is exercised and counts the censored steps; it can
    sit beside a non-None `boundary_at_valuation`, and when no step brackets the boundary the value is None plus
    the note. Other notes: "no exercise region", "no early exercise (ME-26 gate)" (inside the ME-26 gate nothing
    is scanned), "no lattice solve (...)", "no boundary (NaN input)".
  - Array calls omit both keys and set `diagnostics["exercise_boundary_note"] = "single-option calls only"`. The
    BAW / BjS scalar key `exercise_boundary` keeps its meaning and is not reused.
- **FDM auto-grid long-maturity warning (M11).** The automatic grid is validated for T ≤ 10 and σ√T ≤ 2 (both
  inclusive). When `n_space` or `n_time` was auto-sized outside that domain, `diagnostics["warnings"]` gains the
  `auto_grid_long_maturity: …` text and `diagnostics["auto_grid_long_maturity"] = True`; prices are unchanged
  (European and American, scalar and array). The stated worst error inside the domain is 1.1e-3·S for r, q in
  [−1%, 15%] (`finite_difference._AUTO_INSIDE_WORST`; it grows with T and the carry, 1.4e-3·S at r 30%); outside
  it reaches 6.7e-2·S, and the European call reaches C > S at T = 1000. Elementwise (mixed-input) array calls: the
  flag collapses to True when any element is flagged and the per-element mask is
  `diagnostics["auto_grid_long_maturity_elements"]` (present only when the elements differ); the
  `diagnostics["warnings"]` entry keeps the nested per-element structure of the Phase 2 diagnostics merge (a
  flagged element's own list carries the text). Explicit grids never warn; fixing the grid is owner question #18
  of the Phase 5 contract (§14).
- **Bounds battery (`dlab.diagnostics`; M10, M12).** `rational_bounds_report` stays importable from
  `dlab.diagnostics` and frozen (its 11 check names are pinned). The battery (`check_chain`, `check_snapshot`,
  `check_model`, `check_portfolio`) returns a JSON-serializable `BoundsReport`; `CHECK_IDS` maps each check id to its
  theorem. Tolerance tol = max(floor, band) in each check's own unit: floor = 1e-10·S (`mode="model"`) or 1e-6·S
  (`"market"`, as `parity_quality`), band = spread_k·Σ|w|·half-spread + engine_rel_error·S·Σ|w| + z·Σ|w|·SE, with z
  the Bonferroni quantile over the report's Monte Carlo comparisons (ERRATA ME-21). Severity: pass ≤ tol <
  WARNING ≤ `warn_factor` (10)·tol < ERROR [H]. American weak strike slopes use P* = max_{t ≤ τ} P(0, t) (ERRATA
  ME-27); B18 is WARNING-only and gated on S < K·min(1, r/q), skipping an expiry with an ex-date at expiry (ERRATA
  ME-28). The normal family (`model_family="normal"`) allows K ≤ 0 and S ≤ 0 and skips the limited-liability
  bounds. `check_portfolio` (B15) is single-expiry and European; B16 uses one curve; B14 is not checkable on data.
- **Structural (`dlab.structural`; C1–C5).**
  - E = BS_call(V, F); discount = BS_put(V, F) computed directly (≥ 0); D = F·e^{−rT}·N(d2) + V·N(−d1) (a sum of
    non-negative terms); spread s = −log1p(−discount/(F·e^{−rT}))/T when discount ≤ F·e^{−rT}/2, else
    −ln(D/(F·e^{−rT}))/T, evaluated in log space when D is subnormal (`n_spread_log_space`, `n_debt_subnormal`).
    Never F·e^{−rT} − (V − E) and never −ln(D/F)/T − r (ERRATA BS-15, BS-25). E + D = V is a tested identity.
  - Limits: V = 0 → E 0, D 0, discount F·e^{−rT}, spread +inf (flagged, `n_spread_infinite`); T = 0 → E (V − F)+,
    D min(V, F), spread 0 if V > F else +inf; σ_V = 0 → forward-moneyness limits. +inf only at these exact limits.
    Negative r is allowed. Values beyond the float range are NaN with `n_overflow` and no RuntimeWarning.
  - Coupons are refused: anything other than `coupons=None` or empty raises `CompoundOptionError` (a ValueError: a
    coupon bond makes equity a compound option, Merton 1974 / Geske 1979, out of scope). A payout yield on firm
    assets and the (E, σ_E) → (V, σ_V) inversion are deferred.
  - Warrants [X]: W = λ·BS(S + (m/n)·W, K), λ = n/(n + m), σ the volatility of total equity; vectorized Newton from
    λ·BS(S, K), accepted only when |W − f(W)| ≤ 1e-12·S and a verified error bound |W − W*| ≤ max(1e-12·S, the
    rounding floor) both hold (`n_rounding_floor` counts cells accepted on the floor, with a warning); at most 50
    iterations; a non-converged cell is NaN with code `no_convergence`. The paper's doubling case (m = n) and the
    observed-equity closed form are separate [R-exact] functions (ERRATA BS-01, BS-02, BS-13).
  - BS-73 Figure 1 uses r 5%, σ 30%, T (1.5, 0.75, 0.25), K 20, labelled "chosen, not stated in the paper
    (footnote 4)"; line B is drawn as printed, (S − K)+, with the tighter bound (S − K·e^{−rT})+ dashed (ERRATA
    BS-20). The hedging illustration uses σ = 0.6894665655 (Δ = ½ at S = 15, K = 20, r 5%, T 1); the paper's
    $5 / $4.25 are not targets (ERRATA BS-24).
- **Signature departures from the functional head** `(S, K, T, r, sigma, q=0.0, right="call", [style], <kwargs>,
  greeks=False)`. Nothing existing was reordered; every new public pricer follows the head or departs for the
  reason below.

  | Function | Departure | Reason |
  |---|---|---|
  | `price_generalized(S, K, discount_factor, total_variance, right="call", carry_factor=1.0, greeks=False, *, tau=None)` | DF and T_eff replace T, r, σ; carry after right | spec Eq. 38/40 argument order (M3) |
  | `perpetual_american_put(S, K, r, sigma, greeks=False)` | no T, q, right | perpetual; Eq. 52 is q = 0; put only |
  | `perpetual_american_put_q(S, K, r, sigma, q=0.0, greeks=False)` | no T, right | perpetual; put only |
  | `perpetual_call_constant_dividend(S, K, r, sigma, d, greeks=False)` | no T, q, right; `d` positional | perpetual; a dollar dividend rate replaces q; call only |
  | `callable_warrant_perpetual(S, K, call_price)` | no T, r, σ, greeks | Eq. 62 needs none of them |
  | `down_and_out_call(S, K, T, r, sigma, *, b, eta=0.0, greeks=False)` | no q, right | the paper formula is q = 0, call only (M6) |
  | `perpetual_down_and_out_call(S, K, r, sigma, *, b)` | no T, q, right, greeks | perpetual, q = 0, call only |
  | `escrowed_binomial_price(S, K, T, r, sigma, right="call", style="american", *, dividends, steps=2001)` | no q, no greeks | discrete dividends replace q; Greeks via `numerical_greeks` |
  | `knock_out_call_mc(S, K, T, r, sigma, q=0.0, *, H, ...)` | no right, no greeks | call only; Monte Carlo Greeks via `numerical_greeks` with a fixed seed |
  | `structural_value(V, F, T, r, sigma, *, coupons=None, greeks=False)` | V, F in the S, K slots; no q, right | firm value and debt face; payout yield deferred |
  | `warrant_price(S, K, T, r, sigma, *, n_shares, n_warrants)`, `warrant_price_doubling(S, K, T, r, sigma)`, `warrant_price_from_equity(A, K, T, r, sigma, *, n_shares, n_warrants)` | no q, right, greeks | the BS-73 warrant rules are q = 0 calls; warrant Greeks deferred |

  The path generators `simulate_paths(S0, T, n_steps, n_paths, *, model, mu, sigma, ...)` and
  `path_expectation(payoff, S0, T, n_steps, n_paths, *, ...)` are simulators, not pricers; the drift is a required
  keyword.

## 11. P-measure volatility: econometrics, distributions, volforecast, roughvol, surfaces, ladder [in force since P6]

Modules: `dlab.econometrics` (`regression`, `covariance`, `timeseries_tests`, `garch_spec`, the private `_result`),
`dlab.distributions` (`laws`, `pricing`, `smile`), `dlab.volforecast` (`base`, `innovations`, `recursions`, `garch`,
`ewma`, `estimation`, `evaluation`, `bridge`, `providers`, `vrp`), `dlab.roughvol` (`fbm`, `rfsv`, `scaling`, `bias`,
`adapters`, `forecast`, `benchmarks`, `evaluate`, `longmemory`), `dlab.greeks.surfaces`, `dlab.greeks.shadow`,
`dlab.structures.ladder`, and the figure modules `dlab.viz.distributions` / `dlab.viz.roughvol`. The rules are the
lead defaults EC1–EC11, DL1–DL9, VF1–VF16, RF1–RF14, GS1–GS8 and QL1–QL6 of the Phase 6 contract
(`docs/contracts/phase6_contract.md` §0.3 and §0.5, with the "Amendments after review" at its end); the open owner
questions and the defaults in force are listed in `CHANGELOG.md` (v0.7.0). R1 shapes, D-inf (bools included, §5),
D-measure, R3 seeds, opt-in Greeks and the single-or-mixed measure rule of §9 apply to every new function. Kernels
follow R1 and propagate NaN cell by cell (law `pdf` / `logpdf` / `cdf` / `sf` / `ppf` / `mgf`, `std_normal_logpdf`,
`std_t_logpdf`, `law_price`, `qlike`, `mse`, `parkinson_variance`, `news_impact`, `ewma_weights`,
`mackinnon_pvalue`, `fbm_cov`, `fgn_autocov`, `fou_autocov`, `fou_variance`, `m2_model`, `c_H`, `f_theta`, `m_delta`,
`fracdiff_weights`, `shadow_greeks`); estimators, filters, tests, simulations and evaluators return result objects
with read-only arrays and Python-float scalars (outside R1, stated in each docstring) and refuse NaN in their series
and parameters unless an explicit `missing="drop"` / `nan_policy="drop"` is offered and used (recorded). Named D-inf
exemptions: a law's `pdf` / `logpdf` / `cdf` / `sf` accept x = ±inf and its `ppf` accepts u ∈ {0, 1}. Result types
are frozen keyword-only dataclasses with `eq=False`; the value types `GarchSpec`, the six laws and
`ConstantVarianceProvider` keep `eq=True`. Typed errors subclass ValueError (`InadmissibleLawError`,
`LadderArbitrageError` via `StructureError`). statsmodels and `arch` are test oracles only (`[stats]` extra, marker
`stats_oracle`), never imported by library code.

- **Units.**
  - Returns are decimal **log** returns per session (`ReturnSeries`). GARCH, EWMA, RFSV, AR / HAR (variance space),
    Parkinson and realized variances are decimal² **per session**, unannualized; a total variance over (t, t + H] is
    the decimal² sum over those sessions. An annualized display names its `A`; `A` comes from
    `dlab.core.daycount.SESSIONS_PER_YEAR` and never from a literal. The only unit constants are
    `volforecast.base.ANNUALIZATION_DEFAULT` (= A), `PCT_SCALE = 100.0` (percent returns, reporting only) and
    `VOL_POINTS = 100.0`; per-package tokenize scans ban `/365`, `/252`, `*100`, `/100`, `*0.01` and the number
    tokens 365 / 252 in `econometrics`, `distributions`, `volforecast` (outside `base.py`), `roughvol`,
    `greeks/surfaces.py` and `greeks/shadow.py` (a lag rule may write `n / 100.0`). One calendar day is
    `1.0 / DAYS_PER_YEAR`.
  - **Session counts vs ACT/365F.** Forecast horizons count close-to-close sessions n in (asof, expiry] from
    `core.daycount.busdays_between(..., inclusive="end")` with an explicit holiday list and weekmask (no built-in
    calendar). Option-side quantities (MFIV, BS vols, rates, τ) stay on ACT/365F calendar years. The two meet only
    through **total variance**: the bridge prices with σ_BS = √(TV(n)/T_cal), so σ_BS²·T_cal = TV exactly, and
    price, discounting and carry use T_cal, never n/A (ERRATA GV-15, GV-23, HP-21). σ_BS is therefore not flat in n
    across weekends and holidays, and the A-annualized long-run vol is approached only up to √(n/(A·T_cal)).
  - GARCH parameters are natural decimal units (ω decimal² per session; α, γ, β dimensionless; μ decimal per
    session; ν degrees of freedom); log-likelihoods are on decimal returns (`ll_pct = ll_dec − n·ln 100` and
    `bic_pct = bic_dec + 2n·ln 100` exist only for comparison with ×100 studies; ERRATA GV-10).
  - Regression outputs carry the units of y and X; test statistics are dimensionless. RFSV: H dimensionless, ν per
    session^H on the log σ scale (`nu_scale` says when it is `log_rv`), α per session, lags Δ in sessions. Surfaces:
    raw Greeks per `dlab.core.result.GREEK_UNITS` × signed units, display through `greeks.units` only. Spot-vol β:
    absolute vol (decimal) per unit simple return (−0.8 = +0.8 vol pt per −1% move).
- **Measure labels and model ids.** P and Q are never summed except in the VRP and the shadow Greeks, which carry
  mixed tuples.

  | Quantity | Label |
  |---|---|
  | `StatTestResult` (ADF, KPSS, Ljung-Box, ARCH-LM, Engle-Granger, Wald) | the input series label (`ReturnSeries`, `PriceSeries.log_returns()`, `RVSeries`); `"P"` for raw arrays (`measure=`); a `"traded"` series analysed as levels gives `"P"` (EC8) |
  | `OLSResult`, `RollingOLS`, `LongRunCov`, `EWMACov`, `PSDRepair`, `SpecSearchResult` | `measure=` keyword, default `"P"` (`"traded"` → `"P"`) |
  | `FitResult`, `FilterResult` | `"P"`; fits and forecasters refuse non-P inputs naming `returns` / `rv` (VF14) |
  | `SimulatedGarch` | `"P"` only (a Q label needs a Duan-type change of measure, deferred) |
  | `ForecastResult` | `"P-forecast:<model_id>"`: `arch{p}-{dist}`, `garch{p}{q}-{dist}`, `gjr{p}{q}-{dist}` (dist `normal` / `t`), `ewma`, `rfsv`, `ar5`, `ar10`, `har`, `har-corsi`, the `-var` variants, `constant`, provider ids |
  | `EvaluationResult`, `RollingForecasts` (mixed) | forecasts → (`"P-forecast:<id>"`,); targets / proxy → the input series label; losses, MZ, DM → (`"P-forecast:<id>"`, series label) |
  | `MZResult`, `DMResult`, `BacktestTable` (mixed) | value fields → (`"P-forecast:<id>"`, `"P"`) (both models for DM) |
  | `forecast_value` | `"P-forecast:<model_id>"`, model_id `black_scholes:forecast_bridge`; `exposure` refuses it by design |
  | `VRPResult`, `VRPRows` (mixed) | mfiv, mfiv_total → the MFIV label (`"Q-model-free"` or `"Q-model:bs_flat_edge"`); forecast_total, forecast_annualized → (`"P-forecast:<id>"`,); vrp, vrp_total, vrp_vol_points → (MFIV label, `"P-forecast:<id>"`); bs_atm_iv2 → (`"traded"`,) |
  | laws, `KernelWeights`, `TableC1` | none (specifications) |
  | `law_price` | `"Q-model:law:<name>"`, model_id `law:<name>`; `diagnostics["shape_provenance"]` records e.g. `"P-estimated:garch11-t"` |
  | `LawSmile`; `LawComparison` (mixed) | the price label (an IV inherits the label of the price it inverts); per law (`"Q-model:law:<name>"`,), BS rows (`"Q"`,), differences (law label, `"Q"`) |
  | `FGNPaths`, `RFSVPaths`, `DailyProxy`, `ScalingFit`, `VTScan`, `ACFBands`, `CovStructure`, `PreparedRV`, `ARFit`, `HARFit`, `YuleWalker` | `"P"` (simulations take `measure=`, default `"P"`) |
  | `KernelPrediction` | `"P-forecast:rfsv"` |
  | `GreekSurface` | the pricer label(s): `measure` if one, else `measures` |
  | `ShadowGreeks` (mixed) | delta, gamma, vega, vanna, volga → (pricer label,); beta → (`"P"`,); delta_shadow, gamma_shadow → (pricer label, `"P"`) |
  | `ShadowDisplayGreeks` (from `ShadowGreeks.to_display`) | per display key: delta and gamma keys → (pricer label, `"P"`); vega, vanna, volga keys → (pricer label,) |
  | `SpotVolBeta` | `"P"` (provenance in `provenance`) |
  | `QuoteLadder` (mixed) | node strikes and calls → (`"traded"`,); `call(K)` / `put(K)` values → (`"Q-model-free"`,); model_id `quote_ladder:pchip` |
  | `LadderPricer`, its `pricer_spec()` and every seam output (RollResult, MarkResult, blotter, exposure grids, `book_surface` / `structure_surface`) | `"Q-model:quote_ladder_sticky_strike"`, model_id `quote_ladder:pchip:sticky_strike`, at every state; `diagnostics["quote_state"]` records whether spot / r / q / T still equal the ladder's (QL5) |

- **Point in time (VF7, VF12, RF7; §7).**
  - Forecasters receive a read-only `ForecastInput` that ends at the origin; windows are rolling [t − W + 1, t] or
    expanding [0, t]; parameters stay stale between refits; the **refit schedule is anchored to the first origin**
    (refit when the origin ordinal i satisfies i mod `refit_every` = 0), never counted back from the sample end; a
    forecaster may override the evaluator's `refit_every` / `window` (`roughvol.backtest` refits AR / HAR at every
    origin). `point_in_time` = (`lookahead` is None) and every forecast's own flag. The rolling-origin engine is the
    single loop for volforecast and roughvol (`volforecast.evaluation.rolling_origin`).
  - **Instant → session rule (one rule everywhere).** A series stamp maps to the session of its **UTC calendar
    date** (`volforecast.base.session_dates`; strictly increasing, else ValueError naming the series); selection is
    `session ≤ asof`, so a 2026-11-24T21:00Z close belongs to the 2026-11-24 session. `asof` is a session date (EOD);
    an intraday instant raises. A stamp reported on the next UTC date must be passed date-only.
  - **Origin and stale origins (VF12).** `ForecastResult.origin` is the last data session ≤ asof actually used;
    horizons count sessions after it. `expected_total_variance`, the providers, `vrp_term_structure` and the dated
    branch of `forecast_value` compute the gap g = `busdays_between(origin, asof, inclusive="end")`: an origin after
    asof raises (naming `forecast` in the bridge); 0 < g ≤ `max_stale_sessions` (default 3) uses
    TV = total_at(g + n) − total_at(g) and records `stale_origin` / `gap_sessions`; g above the maximum raises
    naming `asof`; g + n > H raises naming `sessions`. `forecast_value(..., sessions=n)` counts n from the forecast's
    own origin and trusts the caller (VF11). The bridge applies the stale-origin rule since the Phase 6 review.
  - **Failure policy.** A non-converged refit keeps the last converged parameters (NaN with `no_converged_fit` until
    one exists); out-of-domain trailing estimates (Ĥ outside the guardrail; a failed trailing scaling fit,
    `scaling_fit_failed`) give NaN plus a code for that origin and never raise; a forecaster that raises stops the
    run (input and programming errors only); in the evaluator a forecast ≤ 0 becomes NaN with
    `nonpositive_forecast`. Masks are finite-row masks with counts in diagnostics; `nanmean` / `nansum` are never
    used.
  - **Trailing H anchors (RF7).** `RFSVForecaster()` / `RFSVProvider` refresh H and ν every `refresh_every` = 20
    sessions at the absolute anchors a_j = `min_hurst_obs` − 1 + j·20 on the trailing window
    [max(0, a − 1000 + 1), a] (`hurst_window` 1000, `min_hurst_obs` 300); before the first anchor the code is
    `insufficient_history`; Ĥ outside (0.02, 0.45) gives `h_outside_guardrail`. Results are a pure function of
    (data ≤ origin, origin index). `scaling_deltas` needs at least 3 values (checked at construction).
  - **`lookahead="paper"` isolation.** The paper's whole-sample Ĥ, ν̂ live only in `roughvol.backtest(lookahead=
    "paper")` and `RFSVProvider(lookahead="paper")`, which build `RFSVForecaster(H, nu, params_provenance=
    "full_sample")`; a forecaster never sees data after its origin, and given H, ν always need
    `params_provenance` (`"given_ex_ante"` or `"full_sample"`, the latter never point-in-time). `"full_sample"` is
    the labelled diagnostic mode (e.g. `trailing_spot_vol_beta(lookahead="full_sample")`, a `ParamForecaster` after
    an in-sample `spec_search`).
  - Every point-in-time component (evaluator, GARCH / EWMA / Param forecasters, `ModelProvider`, RFSV forecaster
    and provider, AR / HAR forecasters, VRP, trailing β, `rolling_ols`) has a future-perturbation and an append
    test. No trading happens here, so there are no transaction costs.
- **GARCH conventions.**
  - **Index convention (ERRATA MS-32):** the `arch` convention everywhere: `p` ARCH ε² lags (p ≥ 1), `o`
    asymmetric (GJR) lags (o ≤ 1, o ≤ p), `q` GARCH σ² lags (q = 0 is ARCH(p)).
  - **κ⁻ (ERRATA GV-07):** every GJR persistence term uses κ⁻ = E[z²·1(z < 0)] (`law.second_moment_negative()`),
    P = α + κ⁻γ + β, never P(z < 0); with the symmetric laws of P6 κ⁻ = ½.
  - **Backcast (VF3, arch-compatible):** bc = Σ_{i<τ} w_i ε²_{i+1}, w_i ∝ 0.94^i, τ = min(75, n), from the training
    window's own first τ observations (`econometrics.covariance.backcast_weights`, the one weight rule); pre-sample
    ε² = σ² = bc and ε²·1(ε < 0) = bc/2; `mean="constant"` computes the backcast once at the starting μ and holds it.
    The first min(75, n) in-sample values depend on later in-window data: `n_backcast_lookahead` records it (n for
    `init="sample_var"`), and the point-in-time σ path is the sequence of rolling one-step forecasts.
  - **QMLE (VF4, VF5):** on RMS-scaled data with SLSQP in natural parameters, the linear constraint
    α + κ⁻γ + β ≤ 1 − 1e-6, ν ∈ [2.05, 500], a deterministic start grid; mapped back exactly (scale-equivariant). A
    constant series, and constant abs(r) under `mean="zero"`, raise naming `returns`; n < 100 raises. Optimizer
    RuntimeWarnings are captured into `diagnostics["optimizer_warnings"]`, never re-raised; non-finite objectives
    return a finite penalty. Robust (Bollerslev-Wooldridge) SEs by default. Fitted parameters are optimizer
    statements: tests compare them at SE scale, never at 1e-10.
  - Forecast target = total variance over (t, t + H] (VF6); log-space forecasters report variance =
    exp(m_h + v_h/2) (`bias_correction=False` → exp(m_h), flagged `jensen_uncorrected`). EWMA λ = 0.94 fixed.
    Mean equation zero or constant only.
- **Evaluation defaults (VF8–VF10).** QLIKE `"patton"` h/f + ln f for averages and DM (`"normalized"` reported;
  identical differentials, GV-24); DM uniform kernel with lag h − 1, HLN factor, t_{n−1}, Bartlett fallback flagged
  (GV-25); MZ `"gls"` (Patton-Sheppard) inferential default with the `"ols"` levels form reported (GV-26).
- **HAC and long-run variance lag rules (EC3, EC4).** Bartlett by default with the Newey-West (1994) lag
  L = ⌊4(n/100)^{2/9}⌋; `overlap=h` raises L to max(L, h − 1); MZ uses max(NW94, H − 1); DM's uniform kernel uses
  h − 1. `small_sample=None` means CR1 for cluster and no correction for HAC / HC (statsmodels' defaults);
  `use_t=True` with cluster uses t(G − 1) (`pvalue_df`). One kernel (`covariance.long_run_cov`) serves HAC, KPSS
  and DM; a non-positive uniform-kernel value is reported (`psd=False`, NaN SE), never floored. ADF maxlag
  ⌈12(n/100)^{1/4}⌉ capped at n//2 − n_trend − 1 with autolag on the common sample; Ljung-Box and ARCH-LM default
  lags min(10, n//5); KPSS `"auto"` (Hobijn-Franses-Ooms). A Wald test whose R V R' is numerically singular (scaled
  rank `rvr_rank` < q, capped at G − 1 for cluster) is NaN with `restriction_cov_not_positive_definite`.
- **Law pricer (DL4–DL7).** `law_price` follows the functional head with a keyword-only `law`; composite
  Gauss-Legendre (32 nodes per panel, width ≤ 0.5 in z; narrow mixture components get their own local zones), OTM
  side in payoff form, ITM by parity; tail limits satisfy the Q and the share-measure criteria, absolute and
  strike-relative (GV-22, GV-28). Inadmissible laws raise before integrating. Vega is ∂V/∂σ of the
  variance-matched return sd at fixed law shape (`vega_kind="sigma"`, `vol_basis="model:law:<name>:sigma"`, never
  summed with `bs_iv` rows); θ, ρ, ε and `rho_b` are analytic from the node masses at fixed law shape [H]
  (amended after review); at the σ = 0 forward kink and the T = 0, S = K cell Δ, θ, ρ, ε are the law's one-sided
  limits through P(Z < 0). Truncated t: reading B, support exactly ±c with c = `truncation_sd` = 10 [H]. Smiles
  mask prices ≤ 1e-14·F (`below_price_floor`).
- **RFSV kernel (RF5, RF6, RF10, RF11).** Bucket masses from the `betainc` complement, **K = 1000 sessions**, left
  alignment; under short history the weights are the prefix divided by its cumulative mass (**renormalized**, flag
  `short_history`); cached per (H, Δ, K). E12 `"paper"` correction by default (low by up to 1.75% on daily data,
  RV-01), `"discrete"` [X]; overflow → NaN plus a diagnostic. H ∈ (0, ½) strictly in `forecast.py`, (0, 1)
  elsewhere. Zero RV is dropped with a warning by `prepare_rv`; NaN raises by default. Acceptance is on
  daily-averaged proxies (RV-16).
- **Greek surfaces (GS1–GS5, GS8).** Computed through `greeks.bsm` or `dlab.exposure` only (never
  `core.market.scenario_grid`, which floors σ silently). **τ_min clamp:** τ_eff = max(τ, τ_min) with τ_min =
  `tau_min_minutes` / (DAYS_PER_YEAR·24·60) years, default **1 minute** = 1.902587519025875e-06 [H]; every clamped
  cell is recorded (`tau_clamped`, `n_clamped`); τ < 0 raises; `tau_min_minutes=None` restores the R2 NaN cells
  (ERRATA GV-03). Axes: canonical `"tau"` (ACT/365F), `"elapsed"`, and `"sessions"` (τ = n/A with the keyword-only
  `sessions_per_year`, a labelled trading-time replication mode with the GV-15 caveat). σ may reach 0 (no σ floor;
  spec P14's 1e-4 not adopted): finite forward-moneyness limits except at the forward kink S = K·e^{−bτ}, which is
  NaN with reason `sigma_zero_kink` (GV-18). Sticky-strike only; one underlying per surface.
- **Shadow Greeks and trailing β (GS6, GS7).** Exact total derivatives along σ(S) = σ₀ + s·(S − S₀)/S₀; η
  coefficient (ν + [Vanna + (s/S)·Volga]·ΔS) (GV-05); inputs need `vega_kind="sigma"` on `bs_iv`. β by
  `econometrics.rolling_ols` on (Δσ_t, simple return_t) over (t − w, t], held from close t (a bar-t signal uses
  β[t − 1]); window 60; stale-IV runs counted, with a warning at a longest run ≥ 5 pairs; `iv_tag` states the IV
  series' semantics (GV-30).
- **QuoteLadder (QL2–QL6).** Nodes are refused by `diagnostics.check_chain` (market mode); the PCHIP interpolant is
  checked exactly over the whole ladder (slope within [−e^{−rT}, 0] and convexity, tol = max(1e-6·S, half-spread
  band); DO-20, DO-28), precedence nodes → `interp.slope` → `interp.convexity` → `interp.monotone`, every failure in
  `.report`. **No extrapolation:** `call(K)` / `put(K)` outside [K_min, K_max] raise naming K and the range; the one
  exception is the deep leg (role `"deep"`, K_d < K_min), priced at the forward intrinsic
  S·e^{−qT} − K_d·e^{−rT} by **parity with a negligible deep put** (a labelled assumption), with the deep-put
  arbitrage bounds recorded and a warning when the upper bound exceeds `DEEP_LEG_ATOL` (record and warn, never
  refuse). Puts are parity puts. `solve_plug` refuses a bracket outside a pricer's `strike_range` before any pricing
  and reports a plug above K_max as `PlugExistenceError` case `"d"`. Off the quote state, prices and Greeks are BS
  sticky-strike at the frozen σ_L(K) [H].
- **Signature departures from the functional head** `(S, K, T, r, sigma, q=0.0, right="call", [style], <kwargs>,
  greeks=False)`.

  | Function | Departure | Reason |
  |---|---|---|
  | `law_price(S, K, T, r, sigma, q=0.0, right="call", *, law, greeks=False, method="auto", ...)` | none (`law` keyword-only) | replaces the spec's `price_european(law, option, mkt)`, which survives as an [X] wrapper (plan deviation 10) |
  | `forecast_value(S, K, T, r, forecast, q=0.0, right="call", *, sessions=None, asof=None, expiry=None, holidays=(), weekmask="1111100", max_stale_sessions=3, greeks=False, order=1)` | a `ForecastResult` in the sigma slot | the bridge derives σ_BS from total variance (plan deviation 20; owner question §15 #26) |
  | `option_surface(S_grid, K, T, r, sigma, q=0.0, right="call", *, y_axis, y_grid, ...)`, `book_surface(book, snapshot, *, ...)`, `structure_surface(structure, pricer, *, as_of, ...)` | grids, books and structures instead of scalar inputs | surface builders, not pricers (they replace the spec's `greek_surface(legs, mkt_grid, greek, axes, spec)`, plan deviation 8) |
  | `shadow_greeks(greeks, *, spot, beta, ...)`, `trailing_spot_vol_beta(spot, iv, *, ...)` | no pricing inputs | transforms of Greeks and of series |


## 12. Q calibration & rates: surfaces, calibration, Heston extensions, SABR, box rates, control variates, vol-swap convexity [in force since P7]

Modules: `dlab.vol.surface`, `dlab.vol.sabr`, `dlab.calibration` (`least_squares`, `synthetic`, `heston`, `merton`,
`sabr`), the Phase 7 additions to `dlab.models.heston` (`HestonParams`, `FellerWarning`, `price_grid`, `vega_report`,
`long_maturity_atm_vol`, `simulate_paths`, `price_mc_vr`) and to `dlab.models.paths` (`hedge_cv_price`, `se_ladder`),
`dlab.attribution.recalibration`, `dlab.structures.marks.CalibratedSurfaceAdapter`, `dlab.rates.box_spreads`,
`dlab.varswaps.convexity`, and the figure module `dlab.viz.calibration` (plus VS Figure 5 in `dlab.viz.varswaps`). The
rules are the lead defaults SF1–SF11, CH1–CH12, HE1–HE9, FT1–FT7, SB1–SB12, RC1–RC3, BX1–BX9, CV1–CV5 and VC1–VC7 of
the Phase 7 contract (`docs/contracts/phase7_contract.md` §0.3 and §0.5, with the "Amendments after review" at its
end); the open owner questions and the defaults in force are listed in `CHANGELOG.md` (v0.8.0). R1 shapes, D-inf
(bools included, §5), D-measure, R3 seeds, opt-in Greeks and the single-or-mixed measure rule of §9 apply to every new
function. R1 kernels: `durrleman_g`, `lee_slope_ok`, `smile_dynamics_beta`, `VolSurface.iv` / `total_variance` /
`forward` / `discount_factor`, `OTMPrice.__call__`, `heston.price_grid`, `sabr.hagan_vol` / `hagan_atm_vol` /
`alpha_from_atm` / `price`, every fit result's `model_smile`, `CalibratedSurfaceAdapter.__call__`, `box_payoff`,
`box_rate`, `box_package_from_legs`, `cir_laplace`, `discrete_monitoring_ratio` and `hedge_cv_price` (over K; other
inputs scalar). Everything else returns a result object with read-only arrays and Python-float scalars. Result types
are frozen keyword-only dataclasses with `eq=False`; `HestonParams`, `SABRParams`, `ModelSpec`, `MarketState`,
`BoxQuote` and `BoxConfig` are value types with `eq=True`. Typed errors and warnings: `SurfaceArbitrageError(ValueError)`,
`IdentifiabilityWarning`, `FellerWarning`, `SABRDensityWarning` (all `UserWarning`); RuntimeWarnings are never emitted
(objective and kernel evaluations run under `np.errstate(all="ignore")`; quadrature and optimizer warnings are
recorded in diagnostics).

- **Units.**
  - Prices, strikes, spots, forwards: currency per share. Rates, yields, implied vols: decimal annualized, ACT/365F.
    Total implied variance w = σ²τ: decimal² (unannualized). Box rates: decimal per year, continuous ACT/365F.
  - Heston: κ per year, θ and v0 annualized variance, ξ variance-of-variance per √year (repo name `xi`, never
    `sigma`), ρ dimensionless; the vol risk premium λ (Eq. 27) is never fitted and appears only on a `"P"`
    `HestonParams`. SABR: α in F^{1−β} units, β and ρ dimensionless, ν annualized vol-of-vol (decimal). Merton:
    σ, λ per year, μ_J, δ in log-jump units.
  - Calibration residuals: decimal vol (IV space) or currency (price spaces). `rmse_vol_pts` = 100 × the unweighted
    RMS IV error through `calibration.least_squares.VOL_POINTS = 100.0`, the only unit constant in `dlab.calibration`.
    No `/365`, `/252`, `*0.01`, `*100` or the number tokens 365 / 360 / 252 / 1e4 / 10000 in `dlab/calibration`
    (except `VOL_POINTS`), `dlab/rates`, `vol/surface.py`, `vol/sabr.py` or `attribution/recalibration.py`
    (tokenize scans); one calendar day is `1.0 / core.daycount.DAYS_PER_YEAR`.
  - Vol-swap outputs: vol pts / var pts only through `varswaps.conventions`, with the decimal fields alongside.
  - Sensitivities carry their unit text in the result (`units` / `diagnostics["sensitivity_units"]`, ERRATA HP-28);
    display scaling only through `dlab.greeks.units` (Phase 7 adds no display keys; owner question 15).
- **Measure labels and model ids.** Calibrated quantities carry `"Q-model:<model_id>"`; quoted quantities `"traded"`;
  derived-without-a-model quantities `"Q-model-free"`.

  | Quantity | Label |
  |---|---|
  | `SurfaceSlice` / `VolSurface` (mixed) | node K, iv, w, vega, iv_half_spread → `("traded",)`; F, DF → `("Q-model-free",)` when parity-fitted, `("Q",)` from the snapshot r, q (a curve DF carries `discount_measure`); interpolated values → `("Q-model-free",)` (model_id `vol_surface:<interpolation>`); extrapolated → `("Q-model:flat_wing",)` |
  | `VolSurface.iv(..., return_info=True)` | per cell `info["measure"]` as above, plus `info["code"]` ("ok", "nan_input", "nonpositive_total_variance") |
  | `ArbitrageReport` (mixed) | node findings `("traded",)`; interpolant and calendar findings `("Q-model-free",)` |
  | `OTMPrice` | `"Q-model:flat_wing"` |
  | `SkewBeta` (mixed) | skew `("Q-model-free",)`; β `("Q-model:smile_dynamics:<rule>",)` |
  | `QuoteSet` (mixed) | iv, vega, iv_half_spread `("traded",)`; F and DF each carry their slice label |
  | `CalibrationResult`, `SliceFits`, `HestonFit`, `MertonFit`, `SABRFit` (mixed) | params, model_iv, se_*, cov, corr → `("Q-model:<model_id>",)` (model ids `heston`, `merton`, `sabr`); market_iv → `("traded",)`; residuals, iv_error, rmse_* → `("Q-model:<model_id>", "traded")` |
  | `IdentifiabilityReport` | `"Q-model:<model_id>"` |
  | `HestonParams` | `"Q-model:heston"`, or `"P"` only through `to_p(lam)` (`replace` refuses `measure` / `lam`) |
  | `heston.price_grid`, `HestonVegaReport` | `"Q-model:heston"`, model_id `"heston"` (`diagnostics["engine"] = "grid"`); an IV inverted from a model price inherits the label (GP-27) |
  | `HestonPaths` | the caller's `measure` (default `"P"`, explicit μ; Q labels need μ = r − q) |
  | `heston.price_mc_vr` | `"Q-model:heston"`, model_id `"heston_mc:<estimator>"` |
  | `sabr.price`, `hagan_vol` info, `SABRRisks`, `DensityCheck` | `"Q-model:sabr"`, model_id `"sabr"` |
  | `BackboneFit` | `"P"` (inference on an observed history) |
  | `RecalibrationResult` | `"Q-model:heston"` |
  | `CalibratedSurfaceAdapter.measure` | `"Q-model-free"` (surface source, no extrapolation); `"Q-model:flat_wing"` (surface built with `extrapolation="flat"`, or a τ time-extrapolated under `time_extrapolation="flat"`); `"Q-model:<model_id>"` (model source) |
  | `BoxQuote`, `BoxRatePoint` | `"traded"` (dealer-run points included, with `tier = "dealer_run"`; owner question 34) |
  | `BoxCurves` (mixed) | pillars `("traded",)`; interpolated values `("Q-model-free",)` |
  | `DeviationReport` (mixed) | rates `("traded",)`; deviations `("traded", <curve label>)` |
  | `hedge_cv_price`, `SELadder` | `"Q"`, model_id `"paths:hedge_cv:<estimator>"` |
  | `VolSwapStrike`, `IVMoments`, `CappedVariance` | `"Q-model:heston"`, `model_dependent=True` |
  | `BrockhausLong` | (label of k_var, label of the variance input) when they differ; `model_dependent=True`, `tag="[H]"` |

  Every `to_record()` (`CalibrationResult`, `SliceFits`, `HestonFit`, `MertonFit`, `SABRFit`, `BoxRatePoint`,
  `BoxCurves`, `DeviationReport`, `RecalibrationResult`) is plain JSON (arrays as lists, NaN as null, instants as ISO
  text) and carries a valid `measure` / `measures` entry (HP §9 Group 4: no row written without a measure tag).
- **Surface conventions (SF2–SF11).** Coordinates are forward log-moneyness k = ln(K/F) and total variance
  w = σ²τ. The forward per expiry is the parity OLS on all filtered pairs (the code path shared with MFIV; the ATM-window
  regression of HP §6 A3 is not adopted, ERRATA HP-31); `parity_weighting="wls_spread"` [X] is opt-in (pairs without a
  finite spread are dropped and counted); DF from the snapshot r by default, or from a `DiscountCurve`. Per strike the
  OTM leg (put for K < F, call for K ≥ F) is inverted in forward space (Black-76); a missing OTM quote is skipped and
  counted, never filled through parity; `low_vega` nodes stay on the surface but are excluded from fits. Strike
  interpolant of w(k): **PCHIP** by default (`"cubic"` natural spline and `"linear"` as declared alternatives);
  **no extrapolation** by default (a query outside the node range raises ValueError naming K and the range);
  `extrapolation="flat"` / `time_extrapolation="flat"` hold the edge IV and label `"Q-model:flat_wing"` [H]. Time:
  w linear in τ at fixed k between bracketing slices; F, DF log-linear. Arbitrage is reported, never repaired
  (`arbitrage="flag"` default, `"raise"` → `SurfaceArbitrageError`): node battery through `diagnostics.check_chain` at
  the slice's own F and DF, Durrleman g < −1e-8 on a 401-point grid, price convexity, calendar (w non-decreasing in τ
  at fixed k), Lee wing slope ≤ 2; a non-positive interpolated w is a `"butterfly_durrleman"` finding
  (`n_nonpositive_w`). Proportional carry only. `snapshot_content_id` = `"sha256:"` + 16 hex of a canonical byte
  string of every field the surface and fits read.
- **Smile dynamics (GV-30).** `smile_dynamics_beta(skew, rule)`: sticky-strike 0, sticky-moneyness −skew,
  sticky-local-vol +skew [H]; `skew_spot_vol_beta` needs an explicit `rule` and an exact slice τ. Units: decimal vol
  per unit log-return of spot. The P3 / P4 / P6 engines remain sticky-strike (§8, §9; wiring sticky-delta is deferred,
  owner question 24).
- **Calibration harness (CH1–CH12).**
  - Residual spaces `SPACES` = ("iv", "vega_scaled_price", "price"): `"iv"` (default) r_i = √w_i (IV_model − IV_mkt)
    with exact inversion of model prices (SABR returns Black vols directly); `"vega_scaled_price"` [X] r_i = √w_i
    (P_model − P_mkt)/vega_i; `"price"` r_i = √w_i (P_model − P_mkt). Vega-weighted IV least squares is price least
    squares weighted by 1/vega (a noise-model choice, ERRATA MS-34); bug #15 is a quote-design problem (single expiry,
    ITM-heavy), not a space problem.
  - Weights `WEIGHT_KINDS` = ("vega" default, "unit", "spread"), normalized per slice; the kind is recorded and
    decides the default SE.
  - Optimizer: `scipy.optimize.least_squares(method="trf", jac="2-point", x_scale="jac", loss="linear")` with every
    keyword explicit; `LOSSES = ("linear",)` (robust losses deferred with robust SEs). Starts: warm start, the model
    seed (only without `x0` / `warm_start`), `x0`, then `n_starts` (default 5) normative Latin-hypercube draws.
  - **SE kinds** `SE_KINDS` = ("auto", "classical", "sandwich"): classical s²(JᵀJ)⁻¹ with s² = SSR/(n − p); sandwich
    HC1 on the weighted residuals; `"auto"` picks HC1 under vega weights and classical under unit / spread weights
    (ERRATA MS-33); both are always stored. Parameters at a bound are snapped onto it and get SE NaN (`at_bound`); zero
    Jacobian columns get SE NaN (`unidentified`). Quotes penalized at the solution are excluded from the SEs, cond_n,
    dof and RMSE (`se_meta["n_penalized_at_solution"]`, `rmse_n_quotes`). SEs are local (Jacobian) approximations.
  - **Identifiability:** column-normalized cond_n, singular values, weakest direction, correlations (flag |corr| >
    0.95); `IdentifiabilityWarning` ("weakly_identified") once per result when cond_n > `COND_WARN` = 1e2, a finite
    relative SE > 1, or a zero column; `result.identified` is its negation.
  - **Failure policy:** market NaN IVs and non-node codes are dropped when the `QuoteSet` is built (counted); a
    non-finite model IV is a finite penalty residual √w_i·`PENALTY_IV` (1.0 vol; ERRATA HP-33), counted, with
    `penalized_at_solution` when it survives; result warnings also include `"no_residual_dof"`, `"not_converged"`,
    `"quadrature_not_converged_at_solution"`, `"all_starts_failed"`. Statuses `RESULT_STATUS` = ("converged",
    "not_converged", "all_starts_failed", "insufficient_quotes").
  - **Scope:** the harness default is `"per_slice"` (plan §7); `fit_heston` and `fit_merton` default to `"joint"`
    (ERRATA HP-30; per-slice Heston fits free (ξ, ρ, v0) with κ*, θ* fixed from a joint fit or the caller); SABR is
    per slice. Heston bounds `HESTON_BOUNDS` (HP §6 A4) with `HESTON_BOUNDS_EQUITY` (MASTER §3.7) as a preset; bounds
    outside the parameter domain raise naming bounds. `FellerWarning` once per fit whose parameters violate Feller
    (warn, never constrain); pricing never warns (deviation 19).
  - Every slice is priced with its own carry r_τ = −ln(DF)/τ, q_τ = r_τ − ln(F/S)/τ (VS-23, ME-15).
- **Heston extensions (HE1–HE9).** `heston.price` and `heston.price_mc` are frozen; P7 features are new functions.
  `price_grid` shares one adaptive node set and one CF table per T group (v0-clustered re-solves for cells that miss
  `quad_tol`); its Greeks follow `heston.price` (vega = ∂V/∂√v0, `vega_kind="sqrt_v0"`) plus ε = −τSΔ and the extras
  `rho_b` = −τV (dV/dr with b = r − q fixed; GV-02), `d_sqrt_theta`, `parallel_var` (v0 and θ shifted by the same
  variance), `parallel_vol` (√v0 and √θ shifted by the same vol). **Four-way vega:** `vega_report` returns
  {∂V/∂v0, ∂V/∂θ*, ∂V/∂ρ, ∂V/∂ξ} plus ∂V/∂κ*, `vega_sqrt_v0`, `d_sqrt_theta`, `parallel_var`, `parallel_vol`, ε, ρ_r,
  ρ_b with a `units` text and a `vega_kinds` mapping per field; `GreekVector.vega` stays ∂V/∂√v0 and
  `bs_vega_at_model_iv` (kind `"sigma"`) is an opt-in separate field; no new `VEGA_KINDS` entry. Forde-Jacquier
  σ∞ (`long_maturity_atm_vol`, ERRATA MS-02) needs κ − ρξ > 0 (else NaN with a code). `simulate_paths` is
  full-truncation Euler with ∫v and ∫√v dW_v and an explicit μ; `price_mc_vr` estimators `MC_ESTIMATORS` = ("plain",
  "cv_terminal", "conditional", "conditional_cv"); the Euler bias is not removed (ERRATA HP-32; `step_bias=True`
  reports a Brownian-coupled bias estimate). Every P7 function taking Heston `params` except `simulate_paths` refuses a
  `"P"` `HestonParams` naming params.
- **SABR (SB1–SB12).** Forward-based: `sabr.price(F, K, T, r, alpha, beta, rho, nu, right, greeks, *,
  delta_convention)` prices Black-76 at σ_B; Δ and Γ are with respect to F (spot delta = e^{(r−q)T}·Δ_F), ρ at fixed F
  = −T·V, ε is None. z/x(z) is evaluated in a cancellation-free form; a breakdown of the expansion gives NaN with
  `"hagan_expansion_breakdown"`; α from σ_ATM is the increasing-branch root (ERRATA MS-35 and its review
  clarification). **Delta conventions** `DELTA_CONVENTIONS` = ("alpha_fixed" default, "atm_fixed", "sticky_strike",
  "bartlett" [X]); all four are in the extras; gamma is the central difference of the selected delta with
  h_F = min(1e-4·F, 1e-3·F·σ_B·√T) (sticky-strike: the closed-form Black gamma). **Vega:** `GreekVector.vega` = the
  Black vega ∂V/∂σ_B (`vega_kind="sigma"`, `vol_basis="model:sabr:sigma_b"`); `vega_hagan` (per 1.00 of σ_ATM),
  `vega_alpha` (per 1.00 of α) and `vega_proportional` (the paper's approximation, ERRATA MS-36) are extras.
  `rho_risk` / `nu_risk` are ∂V/∂ρ and ∂V/∂ν at fixed α (`sabr_risks(hold="atm")` holds σ_ATM); `vanna` / `volga`
  keep their BS meanings and are None. β is fixed per fit (never co-fitted with ρ); ν ≤ `NU_MAX` = 5; F ≤ 0 or K ≤ 0
  raises (shifted SABR deferred). The density check runs after every `fit_smile`. SABR is not registered in
  `dlab.api` / `exposure.pricing.MODELS` (deviation 21).
- **Recalibration and the calibrated-surface seam (RC1–RC3).** `recalibration_decomposition` splits a Heston P&L
  into "market" (S, r, q, t) and "calibration" (the parameter change) by both stepwise orders and Shapley through
  `attribution.revaluation`, with the order gap and a Taylor explanation; a genuine IV move reaches the P&L only through
  recalibrated parameters and is labelled "calibration". `CalibratedSurfaceAdapter` is a strike-only, sticky-strike
  `VolMarks` over one τ with the forward frozen at construction; model-source cells whose IV code is not "ok" are NaN
  (`iv_info(K)` gives the code); `BSMarksPricer` does not forward `strike_range` (owner question 33).
- **Box-spread rates (BX1–BX9).** European only by default (American raises unless `allow_american=True`, flagged
  `"american_early_exercise"`). τ = `year_fraction(premium_settlement, payoff_settlement)` ACT/365F between two
  caller-supplied UTC instants on every `BoxQuote` (ERRATA HP-10; no exchange calendar); rates are continuously
  compounded ACT/365F, r = −ln(B/D)/τ; display conventions (simple ACT/360 and ACT/365, annual, semiannual / BEY) only
  through `core.curves.convert_rate` / `df_to_rate`; the T-bill money-market BEY under six months is not implemented.
  Lend from the package ask, borrow from the bid. QC flags `QC_FLAGS` with counts (nothing dropped silently; B ≥ D is
  flagged, not rejected, ERRATA HP-29); tiers `TIERS` = ("firm", "last_sale", "box_index", "dealer_run"), the first
  tier with a valid quote wins, never mixed; quotes with different premium settlements combine by their own-τ rates;
  quotes dated after `asof` are ignored and counted. Curves through `core.curves.DiscountCurve.from_discount_factors`
  only, time origin the common premium settlement. Literature box-vs-Treasury magnitudes are never test targets
  (ERRATA HP-15). Defaults (`BoxConfig`): half-life 1800 s, stale after 86400 s, wide threshold 0.005, r_min −0.05,
  `positive_rate_regime=False`, `pair_aggregation="median"`.
- **Control variates (CV1–CV5).** `hedge_cv_price` estimators `CV_ESTIMATORS` = ("plain", "antithetic", "delta_cv",
  "delta_gamma_cv", "combined") on exact GBM paths under Q; controls are the discrete Δ and Γ hedge errors with exact
  conditional means (ERRATA MS-05 and its Γ clarification), all in time-T currency, discounted once; `beta="fixed"`
  (1, ½) by default, `"regression"` in-sample OLS (O(1/M) bias flagged, `beta_se` recorded). **SE reporting:**
  `stderr` per strike is the sample SE of the estimator (pair averages for the antithetic rungs, bug #5);
  `se_ladder` reports SE and VRF = (SE_plain/SE_x)² at equal M on independent streams, and tests assert only the
  robust orderings (ERRATA MS-38). σ√T ≥ Φ⁻¹(1 − 1/n_paths) gives NaN with `"degenerate_sample"` [H]; deterministic
  cells return the closed-form limit with SE 0. MC Greeks go through `numerical_greeks` with a fixed seed.
- **Vol-swap convexity (VC1–VC7).** The CIR law of ∫v lives in `varswaps.convexity` (cancellation-free Laplace
  transform, closed-form moments); K_vol = E^Q[√X] exactly by quadrature, Brockhaus-Long [H] as a separate function
  (not a one-sided bound, VS-08 clarification), E[min(X, c)] by Bromwich inversion [X]. Basis: continuous quadratic
  variation per ACT/365F year (`basis = "continuous_qv_act365f"`); the discrete-monitoring floor is
  `discrete_monitoring_ratio` (ERRATA VS-24) and is not inside `vol_swap_strike`. Jensen E^Q[√X] ≤ √E^Q[X] holds on
  one definition, never against a model-free strip (VS-09, VS-19).
- **Point in time.** A warm start or recalibration input dated after the quotes it is used with raises (CH10, RC2);
  box quotes dated after `asof` are ignored and counted (BX4); `asof` and `snapshot_id` are recorded on every fit and
  surface; simulations take an explicit μ and label. No backtest or forecaster is built in P7.
- **Signature departures from the functional head** `(S, K, T, r, sigma, q=0.0, right="call", [style], <kwargs>,
  greeks=False)`.

  | Function | Departure | Reason |
  |---|---|---|
  | `heston.price_grid(S, K, T, r, q=0.0, right="call", *, params, v0=None, greeks=False, quad_tol=1e-12, max_nodes=2**18)` | no σ slot; parameters in a `HestonParams` | the `heston.price` head has no σ; parameters are a value object |
  | `heston.vega_report(S, K, T, r, q=0.0, right="call", *, params, include_bs_vega=False, quad_tol=1e-12)` | as above; returns a report | a sensitivity report, not a price |
  | `heston.price_mc_vr(S, K, T, r, q=0.0, right="call", *, params, estimator="conditional_cv", n_paths=40_000, n_steps=64, step_bias=False, seed=DEFAULT_SEED, batch_size=None)` | no σ, no greeks | MC Greeks via `numerical_greeks` with a fixed seed (MS-10) |
  | `heston.simulate_paths(params, S0, T, n_steps, n_paths, *, mu, ...)` | path simulator | the `paths.simulate_paths` precedent |
  | `sabr.price(F, K, T, r, alpha, beta, rho, nu, right="call", greeks=False, *, delta_convention="alpha_fixed")` | F in the S slot; SABR parameters replace σ; no q | the Black-76 forward form (SB2) |
  | `sabr.hagan_vol(K, F, T, alpha, beta, rho, nu, *, return_info=False)` | a vol formula | spec §3.9 argument order σ_B(K, f) |
  | `paths.hedge_cv_price(S, K, T, r, sigma, q=0.0, right="call", *, n_steps, ...)` | no greeks | MC Greeks via `numerical_greeks` (the `knock_out_call_mc` precedent) |
  | `box_spreads.box_rate(B, D, tau)`, `box_payoff(S_T, k1, k2)` | not option pricers | rate and payoff kernels |
  | `convexity.vol_swap_strike(T, *, params=None, kappa=None, theta=None, xi=None, v0=None, rho=None)` | not an option pricer | a model expectation |

## 13. Reference replications & research labs: Bachelier, Markowitz, Heston (1993), statarb, identification, Greeks labs, distribution graph, P-scenario VaR [in force since P8]

Modules: `dlab.models.bachelier` (`price_forward`, `price`, `normal_scenario_grid`), `dlab.vol.implied.
implied_normal_vol`, the `dlab.price(..., model="bachelier")` route, the research package `dlab.bachelier`
(`primes`, `first_passage`, `strategies`, `estimation`, `carry`, `bridge`, `replication`), `dlab.meanvar`
(`types`, `estimators`, `portfolio`, `solvers`, `frontier`, `analytic`, `geometry`), the Heston (1993) utilities
appended to `dlab.models.heston` (`HESTON93_TABLE1`, `HESTON93_MARKET`, `log_return_cumulants`,
`log_return_density`), `dlab.statarb.factors` and `dlab.statarb.cointegration` (plus the EC7 re-route of
`statarb.hedge_ratios` and `econometrics.regression.ols_multi`), `dlab.attribution.panel` / `identification` /
`synthetic`, `dlab.greeks.regimes` and the shadow-surface functions appended to `dlab.greeks.surfaces`,
`dlab.distributions.catalog` / `relationships` / `sampling`, `dlab.exposure.p_scenarios`, and the figure modules
`dlab.viz.{bachelier, meanvar, heston93, mc_lab, statarb, identification, greeks, dgraph, volforecast, risk}`. The rules
are the lead defaults BA1–BA12, MV1–MV7, H93-1–H93-5, VR1–VR8, SA1–SA7, ID1–ID8, GR1–GR4, DG1–DG5 and FG1–FG2 of the
Phase 8 contract (`docs/contracts/phase8_contract.md` §0.3 and §0.5, with the "Amendments after review" at its end);
the open owner questions and the defaults in force are listed in `CHANGELOG.md` (v0.9.0). R1 shapes, D-inf (bools
included, §5; no new named exemption in P8), D-measure, R3 seeds, opt-in raw Greeks, the single-or-mixed measure rule
of §9 and the Phase 7 rule "never add a keyword to an existing public function" apply to every new function.

- **R1 kernels.** `bachelier.price_forward`, `bachelier.price`, `implied_normal_vol` (and its info arrays),
  `bachelier.first_passage.{touch_prob, fp_density, fp_cdf, fp_mode, fp_median, truncated_mean, absorbed_density,
  no_touch_mass}`, `bachelier.primes.prime_value`, `bachelier.bridge.{normal_from_lognormal, lognormal_from_normal}`,
  `bachelier.carry.{directional_probability, buyer_advantage}`, `bachelier.estimation.{sigma_n_from_k,
  k_from_sigma_n}`, `heston.log_return_density` (over x, inside its result), `statarb.factors.{marchenko_pastur_edges,
  marchenko_pastur_pdf, marchenko_pastur_atom}`, `greeks.regimes.{flip_ratio, flip_tau, sigma_sigma_from_d}` and
  `attribution.identification.bonferroni_power`. Everything else returns a result object with read-only arrays and
  Python-float scalars (fits, solvers, builders, simulations, reports, plot data). Result types are frozen keyword-only
  dataclasses with `eq=False`; `NodeSpec`, `EdgeSpec` and `PrimeQuote` are value types with `eq=True`. Mapping fields
  are read-only. RuntimeWarnings are never emitted (VF4 pattern; optimizer messages recorded in diagnostics).
- **Units.**
  - Prices, strikes, spots, forwards: currency per share. Rates and lognormal vols: decimal annualized, ACT/365F.
  - Bachelier σ_N (`sigma_n`): **price units per √year** (ACT/365F); σ_T = σ_N√T and first-passage times in years.
    The 1900 paper's units (calendar days, the 365/307 trading-day factor `TRADING_DAYS_1900 = 307`, centimes, coupon
    300 c/yr, b = 0.264, k = 5) appear only in `bachelier.{carry, estimation, replication}` through named constants
    and converters built from `core.daycount`.
  - Markowitz: μ and E decimal per **input period**, V decimal² per period, weights fractions; no implicit
    annualization (`annualize(mu, sigma, k, *, method)` with `method="linear"` or `"compound"` and no default; the
    compound form is cancellation-free, ERRATA MK-10 review-round clarification).
  - Heston (1993): x = ln(S_T/S_0) decimal; the density per unit x; cumulants in powers of x.
  - statarb: returns decimal per bar; κ per bar and per year (`dt` explicit, default 1/`SESSIONS_PER_YEAR`);
    half-life in bars and years.
  - Greeks labs: raw calculus; display only through `greeks.units` (D5); sessions are counts,
    `sessions_per_year` from `core.daycount.SESSIONS_PER_YEAR`; d (vol points per session) is converted with the
    `ConventionSet` vol point, never a 0.01 literal.
  - VaR: currency for the whole position; horizon in sessions **and** in ACT/365F years, both explicit.
  - No unit literals: tokenize scans forbid the number tokens 365 / 360 / 252 / 1e4 / 10000 and `*100`, `*0.01`,
    `/365`, `/252` in every Phase 8 library module (only the named paper-constant assignment lines are exempt).
- **Measure labels.** P8 adds no new vocabulary; it adds labels and sanctioned mixed tuples.

  | Quantity | Label |
  |---|---|
  | `bachelier.price_forward` | `"Q-model:bachelier"`, model_id `"bachelier:forward"` |
  | `bachelier.price`, `dlab.price(..., model="bachelier")` | `"Q-model:bachelier"`, model_id `"bachelier"` |
  | `implied_normal_vol` | no label (the IV inherits the label of the price it inverts) |
  | first passage, primes, calls-of-more, take-profit, bridge | `"Q-model:bachelier"` (driftless ABM, the paper's fair game) |
  | `bachelier.estimation.*`, `bachelier.carry` probabilities with drift, `hedging_illustration` | `"P"` |
  | `reproduce_1900()` rows | the per-row label above plus `tag="calculated"` (a tag, not a measure) |
  | `NormalScenarioGrid` | no measure (a deterministic scenario specification; named exemption) |
  | `MeanVarInputs`, `PortfolioStats`, `FrontierPoint`, `FrontierResult`, `AnalyticFrontier`, `TwoAssetResult`, `GeometryResult` | `"P"` (estimates from returns) or the caller's `"P-forecast:<m>"`; a Q label raises naming `measure` |
  | `annualize` tuple | plain arrays (outside the label rule) |
  | `HESTON93_TABLE1`, `log_return_cumulants`, `log_return_density`, `h93_*` plot data | `"Q-model:heston"` |
  | `mc_se_ladder_data` / `mc_merton_smile_data` | `"Q"` / `"Q-model:merton"` |
  | statarb `CorrPCA`, `FactorCount`, `Eigenportfolios`, `Alignment`, `FactorResiduals`, `OUFit`, `RollingSScore`, `BandSignals`, `GateResult`, `sa_hedge_tracking_data` | `"P"` |
  | `AttributionPanel`, `PairSet` (mixed) | `measures` field → labels: observed S, V, bid, ask, iv `("traded",)`; synthetic S `("P",)`, V and iv `(pricing label,)`; pair Greeks `("Q",)`; moves dS, dσ, dV and y carry their source fields' labels (y mixed) |
  | `IdentificationReport` (mixed) | loadings, bucket Γ̂, correlations, p-values `("Q", "P")`; design diagnostics `("P",)` |
  | synthetic worlds | `"P"` paths; the Heston world repriced under `"Q-model:heston"` (mixed); `planted_exposure_panel` `"P"` |
  | `RegimeMap`, G3 data (mixed) | R, flip line, dominance `("Q", "P")` (Q Greeks with the declared σ_σ as a P assumption) |
  | `RegimeTimeline` | `"Q"` (no P input enters it) |
  | shadow surfaces (mixed) | `measures["values"]` = (greeks measure(s), β label): β float `"P"`, `SpotVolBeta` its label, `SkewBeta` `"Q-model:smile_dynamics:<rule>"` |
  | `RelationshipGraph`, `EdgeVerdict`, `DgGraphData` | no measure (probability-law facts; exempt by name) |
  | D5 data | `"Q"` |
  | V1–V3 data / V4 (mixed) | `"P-forecast:<model_id>"` / `("P-forecast:<model_id>", "Q")` |
  | `dg_dashboard_data`, `vf_dashboard_data` | `measures` per panel (the component builders' labels) |
  | `PShockSample` | its generator's P label in `distribution_measure` (with a `measure` property) |
  | `VaRResult` (mixed) | VaR, ES, CI `(distribution P label, *pricing measures)` |

  The new sanctioned mixed tuples are the identification loadings, the regimes, the shadow surfaces (including the
  SkewBeta form), V4, VaR and the panel / pair maps. P and Q fields are still never summed, and σ-derivatives of
  different `vega_kind` / `vol_basis` are never summed (L11). Every `to_record()` (`VaRResult`, `FrontierResult`,
  `IdentificationReport`) is plain JSON with a valid `measure` / `measures` entry.
- **Bachelier spaces and Greeks (BA1–BA9).** Research API in **undiscounted forward space** (`price_forward(F, K, T,
  sigma_n, ...)`, no DF, no S; F and K any finite real); the functional / `api` route in **discounted spot space**
  (`price(S, K, T, r, sigma_n, q=0.0, ...)` with `sigma_n` in the σ slot, F = S·e^{(r−q)T}, DF = e^{−rT}, V = DF·c(F);
  K ≤ 0 raises naming K unless `allow_nonpositive_strike=True`). `_util.validate.check_lognormal_inputs` is never used
  in Bachelier code. Greeks are raw and opt-in with `vega_kind="normal_sigma"` (vega = ∂V/∂σ_N per 1.00 price unit of
  σ_N; the display vol point is 0.01 σ_N in price units, §3); forward space: Δ = ∂C/∂F, Γ = ∂²C/∂F², θ = ∂V/∂t per
  calendar year at F fixed, ρ = ε = 0, `dual_delta`; spot space: Δ = ∂V/∂S, ρ at q fixed, ε = ∂V/∂q, `dual_delta`,
  `rho_b` = −τV; `higher_order=True` adds vanna and volga; `diagnostics["greek_space"]` ∈ {"forward", "spot"} and
  `diagnostics["discounted"]`. The strike-curvature = Γ identity holds in forward space only (ERRATA BA-27).
  Degenerate branch (BA-28, R2): Γ NaN plus a warning at F = K when σ_T = 0; Θ NaN at T = 0, F = K. Tail: per-cell code
  `"price_underflow"` exactly where φ(d) < 1e-300 (BA-12). The `api` route is K > 0, S ≥ 0 and refuses `Market.sigma`
  (a lognormal decimal vol) naming `market.sigma`; books take Bachelier rows only through a callable `PricerSpec` with
  `vega_kind="normal_sigma"` (no `exposure.pricing.MODELS` entry). `implied_normal_vol` is R1 and D-inf from day one;
  `vol.implied_vol` stays as it is (owner question q24 default; owner-gated, pending). `normal_scenario_grid` shifts are
  absolute in price units and never floored.
- **meanvar (MV1–MV7).** Inputs are a (T, N) panel of simple decimal returns (`kind="log"` converted with expm1 and
  recorded) or supplied moments; `data.ReturnSeries` is refused; a percent-looking panel (max abs(r) > 1) raises
  unless `allow_large=True`. Covariance only through `econometrics.covariance`; supplied Σ: `psd_policy="raise"` by
  default (`"clip_warn"` opt-in with the `PSDRepair` record; warnings live in diagnostics). Solver: normalized SLSQP
  (`ftol=1e-12`, analytic jacobians), active-set polish, KKT residuals always recorded (net of the rounding bound
  8(N + 2)·eps·max(abs(Σ)·abs(x))); a point whose relative stationarity exceeds 1e-4 after the retries is `"failed"`
  with NaN weights (never a success that fails KKT); `STATUSES = ("converged", "polished", "retried", "failed",
  "endpoint")`. The endpoint E = max μ is the GMV restricted to argmax μ, never a target-equality solve (ERRATA
  MK-25). Exact enumeration for N ≤ 12; `method="cvxpy"` through `require_extra("opt")`. Long-only only. The analytic
  frontier and two-asset forms are labelled "standard extension, not in the 1952 paper" and use Cholesky solves only.
  `effective_n_holdings` = 1/Σx² (MK-11); the diversification ratio and the PCA effective number of bets are labelled
  post-1952 extensions.
- **Heston (1993) (H93-1–H93-5).** Table 1 with **S = 100 assumed** (not printed); no public `cf()`; the caption
  anchors are sd(ln S_T/S_0) over the six-month life and BS prices at the matched vol (ERRATA HP-05, HP-06); densities
  are computed on raw x and plotted standardized (z ∈ [−4.5, 4.5], HP-07); mass and moment checks on a wide grid or by
  quadrature, never on the plotting grid (HP-34); IV symmetry in k at ρ = 0 instead of a density-symmetry assertion.
- **statarb (SA1–SA7).** The Marchenko-Pastur edge states σ² and q = N/T explicitly (default σ² = 1; ERRATA MS-40);
  κ = −ln b/dt; Avellaneda-Lee specifics are **unverified presets** (`"al2010_unverified"`; bands 1.25 / 1.25 / 0.75 /
  0.50, κ > `SESSIONS_PER_YEAR`/30, 60-session window), never golden replications; short-window κ̂ is biased up
  (MS-39; the Kendall adjustment is opt-in). **Point in time:** rolling outputs use trailing windows (t − W, t]
  computed on fixed-shape slices (a future perturbation leaves earlier rows bit-identical; outputs before the first
  full window are NaN); weights formed at t act at t + 1 (documented `signal_note`); the Engle-Granger gate is a static
  in-sample screen (`point_in_time=False`); signals are positions only (no P&L, costs or borrow).
  `ols_hedge_ratio` / `rolling_ols` delegate to `econometrics` (not bit-identical with the legacy lstsq; NaN / inf and a
  constant x now raise); `half_life` keeps +inf for b_AR ≥ 1 and gives NaN for b_AR ≤ 0.
- **Identification (ID1–ID8).** Timestamps `datetime64[ns]` UTC plus a tz string; pairs never forward-fill (dropped
  rows counted per reason); Greeks at t0 only. **Clock:** declared on the pair build, `clock="trading"` (default; one
  session = 1/`SESSIONS_PER_YEAR` for both the diffusion and the τ decrement, session coordinates `trading_time` /
  `trading_tau` supplied on the panel) or `"calendar"` (ACT/365F); "overnight" needs a declared variance fraction.
  R1 in the constant-σ BS world drops the vega column explicitly and records it; tolerances are per horizon. R2 / R5 /
  R6 regress the unfinanced residual ΔV − ΔΔS − νΔσ − ΘΔt (ERRATA GV-35; equal to the spec form at r = 0). Multiple
  testing across buckets: `"bonferroni"` (default), `"holm"`, `"bh"`, with m, α, z_B, raw and adjusted p recorded.
  Every S6-derived item is labelled "approximation of S6; estimator unknown (U4)". Heston-world results are reported,
  never asserted. R5 exposure-ratio deciles use trailing estimates only.
- **Greeks labs (GR1–GR4).** The flip heuristic is labelled [HEUR] (`basis="mean_vs_sd"` or `"sd_vs_sd"`, GV-04);
  `regime_map` / `regime_timeline` drop the T slot (the sessions axis replaces it; the frozen relative order of S, K, r,
  σ, q, right is kept). G4 normalizes each curve over a declared session range with a declared floor (default 1
  session); the "months volga, weeks vanna" narrative is reported, not asserted (GV-34). Shadow surfaces are new
  functions; one β per underlying; a `SkewBeta` is duck-typed, unwrapped to a float and relabelled (never passed to
  `shadow_greeks` as an object, never left `"P"`); display keys `<key>_shadow` only through `greeks.units`; surfaces
  stay sticky strike (sticky-moneyness, smile-aware surfaces are owner-gated, pending).
- **Distribution graph (DG1–DG5).** SciPy loc / scale conventions; Geometric in trials (support 1, 2, …), NegBinomial
  in failures (support 0, 1, …); edge 39 in the corrected scale form e^{−X/λ} (GV-31). A10 (GV-32): KS only for
  continuous targets (Bonferroni over 28 statements, α 1e-3), exact pmf / convolution identities for discrete edges,
  exact sup-CDF distances for limit edges along k = 10, 100, 1000. `sample_node` draws only through numpy `Generator`
  methods (never scipy `rvs`). D5 orders are tested on the envelope max_{n∈[N,2N]} abs(err), never a doubling-grid
  slope (GV-33).
- **P-scenario VaR (VR1–VR8).** Losses are positive: VaR_α = −Q_α(PnL) (order statistic, `inverted_cdf`), ES_α the
  Acerbi-Tasche tail mean; a distribution-free CI for VaR and an MC SE for ES; NaN P&L cells excluded and counted
  (default) or propagated. The **distribution is P** (`"P"` or `"P-forecast:<model>"`; a Q or deterministic shock
  source raises) and the **revaluation is Q** (the pricers' measures) through `exposure.scenarios.revalue_scenarios`;
  spot shocks only (sticky-strike: IV, r and q held; transaction costs declared 0). **Drift:** the convention is
  recorded per generator (`DRIFT_CONVENTIONS`: GARCH log-return mean per session, RFSV simple Euler drift per
  session, Heston continuous annual). **Clock:** `horizon_sessions` (the generator's clock) and `horizon_years` (the
  τ roll) are both required and never derived from each other. **Financing** is a required keyword: `"none"` (flagged
  `financing_booked=False`) or `"premium"` (a separate −base·(e^{r·horizon_years} − 1) component). **Point in time:**
  GARCH samples are point-in-time only with `fit=` and a matching model, burn 0, start "given" and σ²_0 =
  `fit.sigma2_next`; a fit whose origin is after `snapshot.as_of` gives `"fit_after_asof"`; RFSV samples never are
  (`"non_markov_no_history"`); Heston samples are `"origin_state_unverified"`; the fit's own `lookahead` propagates.
  Taylor VaR uses the exposure engine's levels A (Δ dS + ½Γ dS² + Θh) and B (A + charm·dS·h); there is no delta-only
  VaR. One underlying per sample; any non-`bs_iv` book row (Heston and other model-parameter bases) raises naming
  `book`.
- **Figures and notebooks (FG1, FG2).** `*_data` builders are pure numpy frozen dataclasses with labels, units, a
  caption and a source / assumption footer; `plot_*` load matplotlib inside the function. Name prefixes are unique
  across `dlab.viz`: `ba_`, `mv_`, `h93_`, `mc_`, `sa_`, `id_`, `gk_`, `dg_`, `vf_`, `risk_` (classes with the
  capitalized prefix). Notebooks are headless `# %%` scripts that honour `DLAB_FIGURE_DIR` (default
  `docs/figures/<dir>/`), never import `dlab.tests`, and have a `*_QUICK=1` mode for the non-slow smoke test (the full
  run is `slow`). Figure directories: `bachelier1900/`, `markowitz1952/`, `heston1993/`, `mc_lab/`, `statarb/`,
  `identification/`, `greeks/`, `distributions/`, `volforecast/`, `risk/`. **Shared directories:** `distributions/` and
  `volforecast/` also hold the Phase 6 notebooks' files; every Phase 8 file written there starts with `dg_` / `vf_` and
  differs from every Phase 6 name, no notebook clears or deletes a figure directory, and regeneration runs the P6 and
  P8 notebooks of a shared directory one after the other.
- **Point in time and simulations.** Every simulation takes an explicit drift and label and records its seed (R3);
  `hedging_illustration` takes explicit drift, financing and `transaction_cost` (`costs_booked=False` flagged at 0);
  Bachelier estimators use only the supplied history (data ≤ origin); `CorrPCA`, `MeanVarInputs.from_returns` and
  `AttributionPanel` record `diagnostics["survivorship"]` = "universe as supplied; survivorship not checked". No
  backtest is built in P8 (statarb and VaR backtests are deferred or data-gated).
- **Signature departures from the functional head** `(S, K, T, r, sigma, q=0.0, right="call", [style], <kwargs>,
  greeks=False)`.

  | Function | Departure | Reason |
  |---|---|---|
  | `bachelier.price_forward(F, K, T, sigma_n, right="call", greeks=False, *, higher_order=False)` | F in the S slot; no r, q; σ_N for σ | the paper's undiscounted forward space (BA1) |
  | `bachelier.price(S, K, T, r, sigma_n, q=0.0, right="call", greeks=False, *, higher_order=False, allow_nonpositive_strike=False)` | `sigma_n` (price units) in the σ slot | the normal model (BA1, BA2) |
  | `vol.implied.implied_normal_vol(price, F, K, T, right="call", *, discount_factor=1.0, return_info=False, tol=1e-12, max_iter=100)` | an inversion | the `implied_vol` precedent in forward space |
  | `greeks.regimes.regime_map(S_grid, K, r, sigma, q=0.0, right="call", *, sessions_grid, d, ...)`, `regime_timeline(S, K, r, sigma, q=0.0, right="call", *, sessions, ...)` | no T slot | the sessions axis replaces it (plan deviation (18)) |
  | `greeks.surfaces.option_shadow_surface(S_grid, K, T, r, sigma, q=0.0, right="call", *, spot_vol_beta, y_axis="tau", y_grid, ...)` | returns surfaces | the `option_surface` precedent |
  | `heston.log_return_density(x, T, *, params, ...)`, `log_return_cumulants(T, *, params, ...)` | not pricers | law utilities on `HestonParams` |
  | `exposure.p_scenarios.var_report(book, snapshot, sample, *, financing, ...)` | a book report | the `revalue_scenarios` precedent |

## 14. Performance, risk and model-quality statistics: `dlab.analytics` [in force since M02]

`dlab.analytics` turns series the library already produces (returns, P&L, prices, errors, forecasts) into summary
statistics for tables and dashboards. It is numpy + scipy only, sits outside `dlab.__all__` (import it as
`dlab.analytics`, as `dlab.viz`), never imports `dlab.viz` or `dlab.tests`, and reuses library estimators instead of
re-deriving them. Every result is a frozen dataclass with `measure` (or `measures`), `units`, `diagnostics` and
`to_record()`.

| Quantity | Definition (input: per-period simple returns r_1..r_n, or per-period P&L x_1..x_n in currency) |
|---|---|
| Annualisation | Always explicit: `periods_per_year` A is a required argument; no default (ERRATA GV-15, MK-10). Annualised mean A·r̄; annualised vol √A·s. |
| Volatility | Sample standard deviation s with n − 1 in the denominator. |
| Sharpe | √A · (r̄ − r_f) / s, with r_f the per-period risk-free return, a required argument (0 is a valid choice). |
| Sortino | √A · (r̄ − τ) / DD_τ, with DD_τ = √( (1/n) Σ min(r_i − τ, 0)² ) over all n periods; target τ is required. |
| Wealth, drawdown | W_0 = 1, W_t = Π_{i≤t}(1 + r_i); drawdown D_t = 1 − W_t / max_{s≤t} W_s ∈ [0, 1]; maximum drawdown max_t D_t. |
| Drawdown duration | Longest run of consecutive periods with D_t > 0 (underwater), in periods. |
| CAGR, Calmar | CAGR = W_n^{A/n} − 1; Calmar = CAGR / max drawdown, NaN with code `no_drawdown` when the maximum drawdown is 0. |
| P&L drawdown | For additive P&L in currency: cumulative P&L C_t (C_0 = 0), drawdown max_{s≤t} C_s − C_t in currency. No Calmar (no capital base). |
| Skewness, kurtosis | Both estimators are reported and named: g1 = m3/m2^{3/2} and the adjusted G1 = g1·√(n(n−1))/(n−2); excess kurtosis g2 = m4/m2² − 3 and the adjusted G2. |
| Hit rate | Share of strictly positive periods among the non-zero ones; zero periods are counted separately. |
| Turnover | Weights w_t (rows) per rebalancing: two-way turnover Σ_i |w_{t,i} − w_{t−1,i}| per rebalancing, mean over rebalancings; one-way is half of it; annualised by A. |
| Historical VaR / ES | Delegated to `dlab.exposure.p_scenarios.var_es` (§13 VR6): α is the tail probability in (0, 0.5), losses positive, VaR_α = −X_(⌈nα⌉), ES Acerbi-Tasche, distribution-free VaR CI. |
| Parametric VaR / ES | Normal: VaR_α = −(μ̂ + σ̂ z_α), ES_α = −μ̂ + σ̂ φ(z_α)/α with z_α = Φ⁻¹(α); CI by the delta method, SE = σ̂ √(1/n + z_α²/(2(n − 1))). Cornish-Fisher: z_α replaced by z_cf = z + (z² − 1)S/6 + (z³ − 3z)K/24 − (2z³ − 5z)S²/36 (S = g1, K = g2); ES = the tail average of the Cornish-Fisher quantile by quadrature; CI by a seeded nonparametric bootstrap. |
| Stress summary | Worst and best P&L of a `ScenarioResult` / `GridResult` with the shocks that produce them; labels are the result's own. |
| Pricing error | Against a reference passed in (an oracle or closed form, never the code under test): abs and relative error, max abs, RMSE. |
| Convergence order | Least-squares slope of ln|err| on ln h, with intercept and R²; agrees with `dlab.tests._helpers.loglog_slope`. |
| Calibration fit | From a `CalibrationResult`: RMSE in vol points (its own `rmse_vol_pts`), max abs IV error in vol points, quote count. |
| Forecast losses | From an `EvaluationResult`: one row per model and horizon (QLIKE, MSE, n), labels carried through. |

Labels: statistics of a realised series are `P` by default; the caller may pass another valid label (for example
`P-forecast:<model>` for a forecast-loss series, or `Q` for simulated risk-neutral P&L). Wrappers keep the labels of
the result they summarise. Invalid input raises `ValueError` naming the argument (±inf, bools, wrong shape, fewer
observations than an estimator needs); NaN observations are dropped and counted (`n_nan`) unless `on_nan="propagate"`.
