> Archived Phase 2 build contract (2026-11-23). Cited by Phase 2 module docstrings as "Phase 2 contract §n".

# Phase 2 interface contract — Greeks & data substrate (binding for every Phase 2 builder)

Repo: `c:\Users\PatrickCorcoran\derivatives-lab` (package `dlab`, branch `spec-integration/phase-2`, base commit
f7891ae = Phase 1, v0.2.0). Read AGENTS.md first; this file adds the Phase 2 specifics. Plan of record:
IMPLEMENTATION_PLAN.md §2.2–2.4, §3 (component cards), §4 Phase 2, §5; conventions: docs/conventions.md;
requirements: specs/COMPONENT_CATALOG.md cards named below; corrections: specs/ERRATA.md ids named below (read
them before coding — the specs are requirements, not truth).

## 0. Owner decisions taken at the Phase 1 review (2026-11-23) — implement exactly

- **R1 Return shapes (numpy rule).** If every numeric input of a call is 0-d (Python/numpy scalar or 0-d
  array), `price`, `stderr` and every numeric `GreekVector` field are Python `float`. If any numeric input has
  ndim >= 1, they are `np.ndarray` with the broadcast shape — a shape-(1,) input stays shape (1,). Applies to
  every pricer (black_scholes, black76_price, binomial, finite_difference, monte_carlo.price / asian_price,
  merton.price / price_mc, heston.price / price_mc, approximations baw/bjs), to `dlab.price`, and to public
  `greeks.*` functions. Per-cell arrays in `GreekVector.extras` follow the same rule; other diagnostics are
  unchanged. Implemented ONCE in `dlab._util.arrays`; every module-local `_maybe_scalar` copy is deleted.
  (Today BS returns 0-d arrays for scalars and the other pricers collapse one-element K to float: both change.)
- **R2 Gamma at Dirac cells is NaN + a diagnostics warning** (was 0 + warning). Cells: T = 0 (the T <= 1e-12
  branch) at S = K with sigma > 0; sigma = 0 (sigma <= 1e-12) at a true forward kink (S e^{-qT} == K e^{-rT}
  after the Phase 1 tie-breaking); American T = 0 payoff Greeks at a genuine exercise kink (approximations
  `_payoff_greeks` where `at_ind == 0.5`). Higher-order Greeks that diverge at those cells are NaN too; ones
  with a finite one-sided limit return it (document each in the module docstring). Where Phase 1 made the
  sigma = 0 / T = 0 cell smooth (w(r - q) > 0 at S = K), gamma stays 0. The legacy test
  `test_pricing_core.py::test_t_to_zero_and_sigma_to_zero_edges` pins gamma == 0 at a T = 0, S = K cell; it is
  updated (owner-approved behaviour change — list it in your report).
- **R3 Default Monte Carlo seed.** Every stochastic function (`monte_carlo.price`, `monte_carlo.asian_price`,
  `merton.price_mc`, `heston.price_mc`, and `dlab.price` for those models) defaults to
  `seed=dlab._util.rng.DEFAULT_SEED` (= 0) so results repeat by default. `seed=None` passed explicitly draws
  fresh OS entropy, and that entropy integer is recorded so the run can be replayed. Use
  `dlab._util.rng.make_rng(seed) -> (Generator, info)`; put `info` into diagnostics: `diagnostics["seed"]` = the
  int actually used (the drawn entropy for None) or `"generator"` when a Generator was passed (caller-owned
  state); `diagnostics["seed_drawn"]` = True only for an explicit None. Never reorder arguments.

## 1. Defaults chosen by the lead (not owner decisions; reported to the owner)

- **D-inf.** +/-inf in any numeric pricer input (S, K, T, r, sigma, q, model parameters) raises ValueError that
  names the argument. NaN still propagates to NaN in its own cell without raising. Implemented in
  `dlab._util.validate` (`check_lognormal_inputs` gains `r=`/`q=` and the inf check; a generic
  `check_finite_or_nan(name=value, ...)` for model parameters).
- **D-measure.** `PricingResult.measure` (default "Q") and `PricingResult.model_id` are set by every pricer:
  GBM engines (black_scholes, black76, binomial, finite_difference, monte_carlo, asian, baw, bjs) "Q";
  merton "Q-model:merton"; heston "Q-model:heston". model_id strings: "black_scholes", "black76",
  "binomial:crr" / "binomial:lr", "finite_difference:<scheme>", "monte_carlo", "monte_carlo:asian", "baw",
  "bjs", "merton", "merton_mc", "heston", "heston_mc". Existing `diagnostics["model"]` / `["measure"]` keys stay
  (backward compatibility); where `diagnostics["measure"]` exists it must equal the field.

## 2. `dlab.core.result` (owner: Foundation)

`GreekVector` (keep `@dataclass(slots=True)`; keep the existing positional order delta, gamma, vega, theta,
rho, extras; add NEW keyword fields after `extras`, all defaulting to None unless stated):
`epsilon` (dV/dq, r fixed, per 1.00 of q), `vanna` (d2V/dS dsigma), `volga` (d2V/dsigma2), `charm`
(d delta/dt per calendar year = -d delta/dtau), `veta` (d vega/dt per year), `speed` (d gamma/dS), `zomma`
(d gamma/dsigma), `color` (d gamma/dt per year), `ultima` (d volga/dsigma), `vega_kind: str = "sigma"`
(one of `VEGA_KINDS = ("sigma", "sqrt_v0", "normal_sigma")`, validated in `__post_init__`).
`extras["rho_b"]` = b-fixed (futures) rho dV/dr with b = r - q fixed (= -tau V for BSM) — ERRATA GV-02, MS-15.
Module constants: `FIRST_ORDER = ("delta","gamma","vega","theta","rho","epsilon")`,
`HIGHER_ORDER = ("vanna","volga","charm","veta","speed","zomma","color","ultima")`,
`GREEK_FIELDS = FIRST_ORDER + HIGHER_ORDER`, `GREEK_UNITS: dict[str, str]` (raw-calculus unit text per field),
`VEGA_KINDS`, `MEASURE_LABELS = ("Q", "Q-model-free", "P", "traded")`, `MEASURE_PREFIXES = ("Q-model:",
"P-forecast:")`, and `validate_measure(label) -> str` (ValueError on anything else, including an empty suffix).
`PricingResult(price, greeks=None, stderr=None, diagnostics={}, measure="Q", model_id=None)` — new fields after
the existing ones; `__post_init__` validates `measure`. All old constructions must keep working unchanged.

## 3. `dlab._util` (owner: Foundation)

- `arrays.py`: `all_scalar(*xs) -> bool` (every input has np.ndim == 0; None ignored), `as_float_array(x, name)`
  (None / object arrays holding None -> ValueError naming `name`), `to_output(x, scalar)`,
  `finalize(res: PricingResult, scalar: bool) -> PricingResult` (applies R1 to price, stderr, every numeric
  GreekVector field and per-cell extras arrays; returns the same object). Unit-tested on its own.
- `validate.py`: D-inf (above); keep every existing function and message working.
- `rng.py`: `DEFAULT_SEED = 0`; `make_rng(seed) -> (np.random.Generator, dict)` per R3; reject anything that is
  not None / int (>= 0, incl. numpy ints) / Generator with ValueError (bool is rejected).

## 4. `dlab.greeks.bsm` (owner: B) — single owner of closed-form generalized-BSM math

`greeks(S, K, T, r, sigma, q=0.0, right="call", *, order=1) -> GreekVector` (order 1: delta gamma vega theta
rho epsilon + extras["rho_b"]; 2: + vanna volga charm veta; 3: + speed zomma color ultima). `right` may be
"call"/"put" or an array-like of those strings (broadcast with the other inputs) so a mixed book needs no
masking. Plus `price(...)` returning a PricingResult (closed form, limits, `greeks=` / `order=`), and
`d1`/`d2` helpers. Equations: catalog GP.C01, GV.C01, BS.C02, BS.C03, MS.C05; ERRATA GP-01, GP-02, GP-14,
GP-17, GP-18, GV-01, GV-02, GV-03, GV-16, GV-18, GV-19, BS-14, MS-13, MS-15, MS-20. Ultima =
(vega/sigma^2)(d1^2 d2^2 - d1^2 - d2^2 - d1 d2) (GV-16). Time Greeks are d/dt = -d/dtau per calendar year.
Limits (sigma <= 1e-12 forward moneyness incl. S = 0; T <= 1e-12 spot moneyness) exactly as Phase 1
black_scholes for the first-order Greeks, extended to every higher-order field, with R2 at Dirac cells and a
documented limits table. `dlab.models.black_scholes.price` delegates ALL of its math to `greeks.bsm` (API
unchanged plus keyword-only `higher_order: bool = False` after `greeks`; the Phase 1 numbers must be
unchanged except for R1 shapes and R2 gamma). `dlab.models.black_scholes.black76_price(F, K, T, r, sigma,
right="call", greeks=False)`: Black-76 on the forward, measure "Q", model_id "black76"; delta/gamma are
d/dF, theta at fixed F, rho at fixed F (= -T V). Tests from the catalog/errata acceptance: FD (central,
h_tau = min(1e-5, tau/10), Richardson for 3rd order, mixed atol+rtol per order, avoid d1 = 0 / d2 = 0 for
relative checks) on a >= 5x5x5x3 grid incl. b != r and puts; Schwarz symmetry; vega = gamma S^2 sigma tau;
PDE theta + b S delta + 1/2 sigma^2 S^2 gamma - r V with |res| <= 1e-10 max(|V|, 1e-8 S); call-put
identities with tol 1e-12 (S + K max(tau, 1)); homogeneity S^2 gamma = K^2 C_KK; Hull goldens (BS-golden
10.450583572; Hull 49/50/20wk: 2.4005, 0.5216, 0.06554, 12.105, -4.3053/yr, 8.9070); continuity across the
sigma and T thresholds off the kinks; no NaN/inf on the tau/sigma edge grid except documented Dirac cells;
performance 1e6 points (order 1) < 1 s best-of-3 (order 3 timing reported).

## 5. `dlab.greeks.numerical` (owner: C; starts after A1, A2, B finish)

Model-agnostic central-difference engine over the pricer contract. `numerical_greeks(model, S, K, T, r,
sigma, q=0.0, right="call", *, style=None, names=FIRST_ORDER-ish default, bumps=BumpConfig(), seed=...,
model_kwargs=None) -> GreekVector` (+ `extras["stderr"]` for Monte Carlo). `model` is a dlab pricer name
("black_scholes", "binomial", "finite_difference", "monte_carlo", "baw", "bjs", "merton", "heston") or a
callable adapter `f(S, K, T, r, sigma, q, right, **kw) -> price array`. Loop adapter over (S, T, r, sigma, q)
cells for pricers that vectorize over K only. Bumps: relative S (1e-4 S; Monte Carlo 1e-2 S with common
random numbers), absolute sigma 1e-4, r/q 1e-4, h_T = min(max(1e-4, 1e-3 T), 0.01 T) (ERRATA MS-27; one-sided
only at T = 0), every first derivative divided by the step actually taken
(`dlab._util.validate.central_bump`); 4-point mixed stencils for vanna/charm; Richardson option. Heston's
sigma slot is sqrt(v0) and the result is labelled `vega_kind="sqrt_v0"`. MC Greek SEs from independent
batches. Catalog GP.C12, GV.C02, MS.C12; ERRATA GP-10, GP-15, MS-23, MS-27. Acceptance: matches greeks.bsm on
BS (mixed tolerance ~1e-6 for first order), log-log slope ~2 in h, mixed-partial symmetry, CRR/LR/FDM/BAW/
Merton/Heston agreement with documented tolerances, MC within Bonferroni bands.

## 6. `dlab.greeks.units` (owner: D)

`ConventionSet(time_basis=365, vol_point=0.01, rate_unit=0.01, gamma="pnl_1pct", futures_multiplier=None)`
(frozen; time_basis in {365, 252}; rate_unit in {0.01, 1e-4}; gamma in {"pnl_1pct", "cash_1pct"}; owner
decision D5: calendar day default). `to_display(greeks, *, spot, quantity=1.0, multiplier=1.0,
conventions=ConventionSet()) -> DisplayGreeks` (every value with an explicit unit string; vega_kind carried
and stated in the vega unit), `from_display` inverse, `hedge_flow(...)` (+ = buy futures). Dollar gamma
default `gamma_pnl_1pct = n M 1/2 Gamma (0.01 S)^2`, alternative `cash_gamma_1pct = n M Gamma S^2 / 100`
labelled "change in delta units x S for +1% (gamma-only)" (ERRATA GP-12); no field or key is ever named
`gamma_usd`. Display scaling exists ONLY here. Catalog GP.C03, GV.C03, GP.C15 (display numbers); ERRATA
GP-07, GP-12, GP-20, GV-15. Acceptance: raw->display->raw round trip; theta/day = annual/365 (or /252);
vega/pt = raw x 0.01; infographic display numbers with M = 1, n = 100 (50, +-50, 0.52, 52, 15, +-15, -8, +51,
-49, combined +58 by both the display route and the raw route nu = 15, Theta = -29.2/yr, dsigma = 0.01,
dt = 1/365, compared with rel 1e-12; raw vega 15; the "0.15 trap" value never produced by the API).

## 7. `dlab.core.daycount` and `dlab.core.curves` (owner: E)

daycount: ACT/365F `year_fraction(start, end)` (dates or datetimes incl. time of day, vectorized via
numpy datetime64), `busdays_between(start, end, holidays=())` (explicit holiday list; no built-in calendar),
`session_year_fraction(..., sessions_per_year=252)`, `total_variance_match` per ERRATA GV-15 (match on total
variance, never mixed annualizations). Acceptance: Ticket-B 2026-05-19 -> 2027-05-21 gives tau = 367/365 =
1.0055 (DO spec §2 / ERRATA DO ticket entries). Catalog MS.C40.
curves: `DiscountCurve` (flat; from zero rates or discount factors at pillars; log-linear DF interpolation;
documented extrapolation; df, zero (continuous ACT/365F), fwd_df(t, T), forward_rate; negative rates allowed
— warn, never raise, on increasing DF), rate-convention converters (continuous, simple ACT/360, annual,
semiannual/BEY) with round trips (HP.C13), `VarianceSpec` (flat sigma | piecewise-constant | callable V^2(t)
| T_eff given; `total_variance(tau)`, `sigma_equivalent(tau)`; negative T_eff -> ValueError; piecewise ==
flat at matched integral to 1e-12), `DividendSchedule` (discrete cash dividends; pv(tau, curve),
escrowed_spot, equivalent continuous yield). Catalog ME.C01, ME.C02, ME.C19 (type only), HP.C13; flat curve
reproduces exp(-r tau) to 1e-15 relative.

## 8. `dlab.data` (owner: F)

`schemas.py`: `OptionChainSnapshot` (asof UTC datetime64, underlying, S, tau, K, right, bid, ask, mid, r, q,
multiplier=100, style="european", optional F) with validation, `parity_forward()` (per-expiry fit of
C - P = DF (F - K) on matched pairs; returns F and DF with diagnostics), `filter_quotes(...)` (zero bid,
crossed, wide-spread rules returning counts); `PriceSeries` / `ReturnSeries` (sorted unique dates; decimal
log returns); `RVSeries` (daily unannualized variance >= 0, estimator tag); `BookRow` (fields of
IMPLEMENTATION_PLAN §2.4; consumed in Phase 3). `synthetic.py`: `bs_chain(...)` (priced by dlab.black_scholes,
symmetric spreads, seed=) and `gbm_paths(S0, mu, sigma, ..., seed=)` with an EXPLICIT physical drift mu.
`io.py`: pandas adapters only, imported lazily via `dlab._util.compat.require_extra("pandas")`; its tests
`pytest.importorskip("pandas")` (pandas is not installed in .venv). Catalog VS.C06; plan §2.4. Acceptance:
a synthetic chain recovers F to 1e-10; filters documented and counted.

## 9. Engines (owners: A1 = approximations, binomial, finite_difference; A2 = monte_carlo, merton, heston,
api, core/market.py, core/instruments.py)

Apply R1, R2, R3, D-inf, D-measure (model_id + measure fields), Heston `GreekVector.vega_kind = "sqrt_v0"`.
A1 also: FDM default grid sized in sigma*sqrt(T) so short-dated low-vol chains are resolved (Phase 1 carried
limitation: 1 day, sigma = 10%, ATM is 6.3% low with no diagnostic) — at minimum a diagnostic when the grid
under-resolves; re-check the -1.2e-4 European put and the single-strike NaN band sigma in (1e-6, 4e-4].

## 10. Working rules for every builder

- Tests first (failing regression test before every fix/behaviour change), then implement; module docstring
  with purpose, equations, units, `Sources:` line (spec §, catalog id, ERRATA ids), limitations.
- File ownership: edit only the files your brief lists. New tests go in NEW files you own under
  `src/dlab/tests/<area>/`. You may make small targeted `Edit`s (never whole-file `Write`) to shared legacy
  test files only to update an assertion that pins old behaviour changed by R1/R2/R3/D-inf; list every such
  edit. Never edit specs/*, CHANGELOG.md, IMPLEMENTATION_PLAN.md, docs/TRACEABILITY.md, docs/conventions.md,
  README.md (the lead does docs at close-out).
- Other builders edit other files concurrently: run your own tests and the legacy files of your modules while
  working; run the full suite at the end and REPORT (do not fix) failures in files you do not own.
- Commands (Git Bash): `cd /c/Users/PatrickCorcoran/derivatives-lab && .venv/Scripts/python -m pytest -q
  <paths>`; numpy-1.26 floor: `PYTHONPATH=src
  <numpy-1.26 venv>/Scripts/python
  -m pytest -q -p no:cacheprovider <paths>`. Write helper scripts with the Write tool into the scratchpad
  (bash heredocs have misbehaved here). Run with `-W error::RuntimeWarning` before finishing.
- Golden values from closed forms or independent implementations only, never from the code under test.
  Use `dlab.tests._helpers` (assert_close with atol/rtol, assert_mc_within, loglog_slope, independent_seeds).
- No `np.trapezoid` / `np.trapz` / `np.math`; numpy + scipy only in core; no pandas outside dlab/data/io.py.
- Do not commit, push, or install packages into .venv (except `pip install -e .[dev]` if you need mpmath).
