> Archived Phase 3 build contract (revision 2, 2026-11-23; archived 2026-11-24 at close-out). Cited by Phase 3 module docstrings as "contract §n"; deviations found in the build and review are recorded in CHANGELOG.md (v0.4.0) and docs/TRACEABILITY.md. `<repo>` is the repository root and `<scratch>` the build session's scratch directory.

# Phase 3 interface contract — Exposure & attribution engine (binding for every Phase 3 builder)

Repo: `<repo>` (package `dlab`). Branch `spec-integration/phase-3`, which the lead creates
from `spec-integration/phase-2` after the owner approves Phase 2. Read AGENTS.md first; this file adds the Phase 3
specifics. Plan of record: IMPLEMENTATION_PLAN.md §2.2 (layout), §2.4 (data interfaces), §3 (cards exposure.* and
attribution.*), §4 Phase 3, §5 (tiers, tolerances), §7 (defaults). Conventions: docs/conventions.md, which is stale on
R1, R2 and D-inf (the Phase 2 contract wins there). Requirements: specs/COMPONENT_CATALOG.md cards GP.C04–GP.C18,
GV.C07, BS.C13–BS.C16, MS.C34, HP.C15 (mechanism only), ME.C12 (parity only). Corrections: specs/ERRATA.md ids named
per section. Read them before coding: the specs are requirements, not truth (D8: never edit `specs/SPEC_*`).

Phase 2 internals may still shift at its close-out. Rely only on the public Phase 2 APIs listed in §0.5.

**Revision 2 (2026-11-23)** applies the completeness and feasibility critiques. The Critique log at the end records
every blocker and major issue with its disposition. Notation used in code blocks below: `= EMPTY` means the field
defaults to an empty read-only mapping (`EMPTY = types.MappingProxyType({})`; never a literal `{}`, which
dataclasses reject), and every Mapping field is converted to a read-only `MappingProxyType` copy in
`__post_init__`.

## 0. Decisions in force

### 0.1 Owner decisions carried (implement exactly)
- **D1–D8** (IMPLEMENTATION_PLAN "Owner decisions"). In Phase 3 these matter most:
  - D2: numpy + scipy core. matplotlib only in `dlab/viz` and `notebooks/`, lazily. pandas only in `dlab/data/io.py`.
  - D4: `notebooks/`, `data/fixtures/` and `docs/figures/` are created now, because this phase needs them.
  - D5: display theta is per calendar day (÷365).
  - D7 and D6 belong to Phase 4.
  - D8: specs are immutable; corrections go in ERRATA.
- **R1 return shapes.** All-0-d input gives Python floats; any input with ndim ≥ 1 gives arrays of the broadcast
  shape, and shape (1,) stays (1,). Use `dlab._util.arrays` (`all_scalar`, `as_float_array`, `to_output`,
  `finalize`). Book-level rule (L9 below): every book or group output is an ndarray indexed by position, group,
  row or cell, even when n = 1.
- **R2 Dirac cells give gamma = NaN** plus a diagnostics warning. These are T = 0 at S = K, and σ = 0 at the
  forward kink. Divergent higher orders are NaN too. Phase 3 propagates them as missing and never fills them.
- **R3 default seed.** `seed=dlab._util.rng.DEFAULT_SEED` (= 0). `seed=None` draws entropy and records it. Use
  `make_rng(seed) -> (Generator, info)`.
- **Phase 2 lead defaults:**
  - **D-inf**: ±inf in a numeric input raises ValueError naming the argument; NaN propagates as a missing cell.
  - **D-measure**: `PricingResult.measure` and `PricingResult.model_id` are set by every pricer.

### 0.2 Phase 3 lead defaults (IMPLEMENTATION_PLAN §7; reported to the owner, changeable)
- **L1 Timing.** EOD close-to-close. Δt = `dlab.core.daycount.year_fraction(t0, t1)`, ACT/365F calendar years, so
  Fri→Mon = 3/365. t1 ≤ t0 raises. `ConventionSet.time_basis` affects display only and is never used for Δt.
  - `as_of` instants are caller-supplied UTC. A 16:00 ET close is 21:00Z under EST and 20:00Z under EDT; choosing
    the instant (and DST) is the caller's concern, and dlab never converts time zones (plan §5.3).
  - Every AttributionResult records `day_count="ACT/365F"` and its `tau_source` (§9.1).
- **L2 Intra-period events.**
  - Positions held at both t0 and t1 get Taylor and revaluation attribution on the held quantity.
  - New, closed, rolled and expired quantities go to separate event buckets, valued at trade or expiry prices (§9.4).
  - Corporate actions, assignments and exercises raise ValueError (out of scope).
- **L3 Reporting hierarchy.** Position → underlying → structure → fund, plus an explicit fund `financing` cash line
  (§9.4). Fees are booked only as trade fees; management fees are deferred.
- **L4 Vol move.** Sticky-strike with per-contract BS implied vol (`vol_move="sticky_strike"`, the only accepted
  value). The production default is Taylor Level B at t0 Greeks with a Shapley cross-check
  (`AttributionConfig()` default, §9.1).
  - **Vol state per model (L4a).** The σ an engine receives depends on the model (§1.7 table). GBM engines take the
    per-contract BS IV from the snapshot. Merton takes its diffusion σ from `PricerSpec.params["sigma"]` and Heston
    takes v0 from `PricerSpec.params["v0"]`; neither ever reads a snapshot IV. These model-parameter vol states are
    constant over one call (t0, t1, every cell and subset): Phase 3 has no recalibration (GP.C20 → P7). Each such
    attribution row carries the flag `model_state_frozen`.
- **L5 External inputs.**
  - β_u is user-supplied, labelled P (`BookRow.beta_measure`), with `beta_source` provenance. dlab never estimates it.
  - Borrow is a q-adjustment input `MarketSnapshot.borrow` (default 0). Dividends use a continuous q.
  - The rate is flat per snapshot.
- **L6 Position record.**
  - `dlab.data.schemas.BookRow` is the canonical book row, widened in §1.5. It carries the position id.
  - `dlab.core.Position(quantity, instrument=None)` stays as it is; it gains no ids. This deviates from plan §2.2
    ("instruments.py: Position ids"); the lead records it in the plan and CHANGELOG (owner question §14 #11).
  - Exposure and attribution consume the columnar `dlab.exposure.book.Book` (§1.6), built once. The Book holds
    Option and Equity rows only; any other `Instrument` raises in `Book.from_rows` naming its type. A generic
    per-object revaluation path for other instruments is deferred to P4 structures (§13, §14 #11).
- **L7 Expiry representation.** `Option` gains a keyword-only `expiry_at` (UTC instant). τ(t) =
  `year_fraction(t, expiry_at)`.
  - Attribution uses `tau_source="expiry_at"` by default.
  - `tau_source="roll"` is the explicit alternative: τ0 = `option.expiry` at t0, τ1 = τ0 − Δt.
  - The two sources are never mixed silently. Attribution with `"expiry_at"` raises if any option row lacks
    `expiry_at`.
  - Single-snapshot exposure uses `tau_source="auto"`: expiry_at if set, else `option.expiry`. The source is
    recorded per position.
- **L8 American pricing.** A `PricingPolicy` must name an American engine before any American row can be priced.
  There is no silent default (§1.7).
- **L9 Book-level shapes.** Book, group, cell and row outputs are always arrays. Single scalar summaries
  (`base_value`, `dt`) are Python floats. Kernels on raw inputs (`taylor_terms`, `gamma_theta`, `elasticity`,
  `delta_notional`) follow R1.
- **L10 Missing values.**
  - A Greek field that is None (not computed) or NaN makes that field missing (NaN) in every group containing the
    position, with an `n_missing` count. A field no position computed stays None.
  - `np.nansum`, `np.nanmean` and the like are banned in aggregation sums in `dlab/exposure` and
    `dlab/attribution`. Diagnostic summaries (§9.5) may use explicit finite masks, provided they report the count
    of excluded rows (`n_missing`).
  - A missing input a computation needs (spot, q, IV, mark, settlement) raises ValueError naming the ids, or gives
    NaN plus a flag where this contract says so. It is never defaulted.
  - The one documented exception: with `fund_cash=None` the financing row is 0.0 and flagged
    `financing_not_supplied` (no cash balance is modelled; §9.4). The ΔNAV identity then holds with financing 0.
- **L11 vega_kind and vol basis.** Every option row has a Phase-2 `vega_kind` and a Phase-3 `vol_basis` (§1.7):
  `"bs_iv"`, `"model:merton:sigma"`, `"model:heston:sqrt_v0"` or a callable's declared basis.
  - An aggregation call that would sum any σ-derivative (vega, vanna, volga, veta, zomma, ultima) across differing
    `vol_basis` raises ValueError for the whole call, naming the bases and counts (default
    `on_mixed_vol="raise"`; `"nan"` instead sets those fields NaN in each mixing group, recorded in
    `diagnostics["not_applicable"]`). Equity rows are exempt. Because the basis determines `vega_kind`, this
    subsumes the vega_kind check (BS + Heston and BS + Merton both trip it).
  - A sticky-strike Δσ or vol shock applied to a position whose `vol_basis != "bs_iv"` raises ValueError (HP-28):
    the BS-IV move has no meaning for a model-parameter vol. Model-parameter rows have Δσ ≡ 0 in attribution (L4a),
    so they never trip it there.
  - A spot-only grid (all vol shocks exactly 0) is allowed for every basis.
- **L12 Seeds for books.**
  - `dlab.exposure.pricing.resolve_book_seed(seed) -> (base: int, info: dict)` turns the user seed into one
    non-negative int:
    - an int seed: the seed itself;
    - a Generator: `int.from_bytes(gen.bytes(16), "little")` (info `"seed_from_generator": True`);
    - None: `make_rng(None)`'s recorded entropy (info `"seed_drawn": True`).
  - **Every public entry point resolves its seed exactly once** and passes the int base to every internal call:
    `price_positions`, `price_snapshot`, `exposure`, `translate`, `revalue_scenarios`, `revalue_grid`,
    `full_revaluation`, `stepwise_attribution`, `shapley_attribution` and `attribute`. Internal calls never pass
    None or a Generator. (`factor_states` and `self_consistent_iv` price nothing stochastic and take no seed.)
  - Position seed: `int.from_bytes(hashlib.blake2b(f"{base}\x1f{position_id}".encode("utf-8"),
    digest_size=16).digest(), "little")`. This is a 128-bit int (no crc32: a 32-bit seed collides with
    probability ≈ 1% at 1e4 positions). It is derived lazily, only for rows whose spec is stochastic.
  - The seed does not depend on position order and is identical across every state, cell and subset of one call.
    This gives common random numbers across t0/t1, grid cells and Shapley subsets; it is declared as
    `diagnostics["crn"] = True`.
  - Recorded: `diagnostics["seed"]` (the base, always) plus the resolve info; `diagnostics["position_seeds"]` for
    stochastic-model positions only. Replaying with `seed=diagnostics["seed"]` reproduces the call.
- **L13 Gross.** Gross = Σ|x_i| over position-level contributions. A netted-by-underlying gross is deferred.
- **L14 Multi-underlying shocks.** The same relative spot shock applies to every underlying unless per-underlying
  shocks are passed. β-scaled shocks would mix P into a Q grid and are excluded.
- **L15 Default `actual_source="model"`.** When both snapshots carry marks, a `mark_model_gap` info row is added.
- **L16 matplotlib.** The lead installs the sanctioned `[plot]` extra into `.venv` at kickoff:
  `.venv/Scripts/pip install -e .[plot]`. Builders never install anything.
  - The numpy-1.26 venv and CI stay `[test]` only. Figure tests use `pytest.importorskip("matplotlib")`.
  - Plot-data functions are pure numpy and run everywhere.

### 0.3 ERRATA entries the lead adds at kickoff (so builders can cite them; trace_check validates ids)
- **GP-24** (refines GP-09). The Level A pure-spot slope is 3 ± 0.15 only over ΔS = 1%→0.125% of S. All six
  measured cases fall in 2.926–3.060. On GP-09's own 2%→0.25% window, the case σ = .2, K = S = 100, τ = .25,
  r = q = 0, down move gives slope 2.831.
  - Use the narrow window, or the ±25% ratio on the 2%→1% halving. The measured ratios are 9.051 (up) and 6.407
    (down).
- **GP-25** (refines GP-04). ½(Δ1−Δ0)ΔS = ½ΓΔS² + ½VannaΔSΔσ + ½CharmΔSΔt + ½(∂Δ/∂r)ΔSΔr + ½(∂Δ/∂q)ΔSΔq + O(3).
  The GP-04 label is complete only when Δr = Δq = 0.
  - Path: call, S = K = 100, τ = .25, r = .05, q = .02, σ = .2; move h·(ΔS 2, Δσ .02, Δt 5/365, Δr .01, Δq 0),
    h ∈ {1, .5, .25, .125}. The miss of the GP-04 label is asymptotically second order (window slope 1.22,
    pre-asymptotic; 1.10 with Δq = .0005h). The full label leaves a third-order miss (slope 2.98).
  - With Δr = .001h, Δq = .0005h (the §6 avg-mode paths) the rate/dividend part is too small to see on the window
    (slope 3.25), so the avg tests cannot detect the label gap; the label is asserted textually.
  - Report the measured quantity with the full label.
- **GP-26** (refines the GP reader flag on §8 Phase 1 acceptance "Level B residual smaller than Level A"). The
  criterion holds on joint (S, σ) rays with Δt = 0 at small moves: on the 4 points × 4 rays of §6, B beats A on
  13, 14, 15 and 16 of 16 rays at h = 1, .5, .25 and .125. It fails for realistic one-day moves: with Δt = 1/365
  on the same rays, B beats A on only 12, 12, 10 and 9 of 16, because Level B is only second order once Δt > 0
  (GP-16). §9.6 rows 2–3 are counterexamples (Level B residuals −0.199 and −1.104 vs Level A −0.166 and −0.933).
  Correction: assert the criterion only on the Δt = 0 rays at h = .125 and report both residuals everywhere.
- **GP-27** (deviation record for SPEC §5.2 `MarketSnapshot.measure = "Q"`). Spot and option marks are traded
  quantities and are labelled `"traded"`; an implied vol carries no label of its own and inherits the label of the
  price it inverts (`vol.implied` docstring). Model values and Greeks carry the pricer's Q label. Nothing in a
  snapshot is labelled "Q".
- **GP-08 clarification** (no new id). Level A row 1 is 47.10805, which is 47.1080 at 4 dp, not 47.1081.
- **MS-11 clarification** (no new id). The vendor '1% gamma' ΓS²/100 is 200× (not 50×) the convexity P&L
  ½Γ(0.01S)², as BS-08 and DO-22 state: (S²/100)/(½·(0.01S)²) = 200.
- The plan card "exposure.scenarios: Taylor error O(ΔS³)" holds only for Level B along (S, σ). Cite GP-16; no new
  entry.

### 0.4 Common conventions for Phase 3 code
- **Units.**
  - N = n·M: signed contracts (or shares) × multiplier, i.e. signed units of the underlying.
  - Raw Greeks are per unit of underlying (`dlab.core.result.GREEK_UNITS`).
  - Every P&L and component is in currency for the whole position, with N applied.
  - Moves: ΔS in currency, Δσ as a decimal (0.01 = 1 vol point), Δt in years, Δr and Δq as decimals.
  - Shocks: spot relative decimal, vol absolute decimal.
- **Display scaling only through `dlab.greeks.units`.** No `/365`, `/252`, `*0.01`, `/100` or `gamma_usd` appears
  in code (strings and comments are exempt) under `dlab/exposure/` or `dlab/attribution/`. One time step of a
  calendar day is `1.0 / dlab.core.daycount.DAYS_PER_YEAR`.
- **Measure labels** (every result; `dlab.core.result.validate_measure`):
  - Model values, Greeks, Taylor and revaluation components carry the pricer's measure: `"Q"` for GBM engines,
    `"Q-model:merton"`, `"Q-model:heston"`, or a callable spec's declared label.
  - Equity rows and marks are `"traded"`. Cash lines are `"traded"` (GP-27).
  - Beta outputs carry the BookRow P label (`"P"` or `"P-forecast:<m>"`).
  - P and Q are never summed together.
  - Every result dataclass in this contract has a validated `measure` (str) or `measures`/per-row `measure`
    field and a `units: Mapping[str, str]` stating the kind and unit of every numeric field. This includes the
    kernel results (`TaylorTerms`, `GammaTheta`, which take a keyword `measure="Q"` the caller passes through
    from the PricerSpec), `ParameterInference` and `InfographicTable` (`"Q"` with the note "inferred BS (display
    input)"), and the plot-data objects (`SignTable`, `ValueCurve` carry `"Q"`; `Waterfall` copies the labels of
    its source rows). The §9.7 labels test covers all of them.
- **Flags.** Book-level flags are a `uint32` bitmask over `dlab.attribution._schema.FLAGS` (§9.1; re-exported by
  `dlab.attribution.result`). Kernels report diagnostics dicts.
- **Sources line.** Every module docstring has purpose, equations, units, a `Sources:` line (spec §, catalog id,
  ERRATA ids) and limitations.

### 0.5 Phase 2 public APIs Phase 3 relies on (stable; anything else is internal)
- **`core.result`**
  - `GreekVector(delta, gamma, vega, theta, rho, extras, *, epsilon, vanna, volga, charm, veta, speed, zomma,
    color, ultima, vega_kind)`. It is mutable: never mutate an engine result.
  - `PricingResult(price, greeks, stderr, diagnostics, measure, model_id)`.
  - `FIRST_ORDER`, `HIGHER_ORDER`, `GREEK_FIELDS`, `GREEK_UNITS`, `VEGA_KINDS`, `validate_measure`.
- **`greeks.bsm`**
  - `price(S, K, T, r, sigma, q=0.0, right="call", greeks=False, *, order=1)` and
    `greeks(..., *, order=1|2|3)`. `right` may be an array.
  - Order 2 adds vanna, volga, charm and veta; `extras["rho_b"]`.
- **`greeks.numerical`**
  - `numerical_greeks(model, S, K, T, r, sigma, q=0.0, right="call", *, style=None, names=..., bumps=None,
    seed=0, model_kwargs=None, vega_kind=None) -> GreekVector`; `BumpConfig`, `MODELS`.
  - It returns a GreekVector. Its measure is in `extras["diagnostics"]`; Phase 3 takes the measure from the
    `PricerSpec` instead.
- **`greeks.units`**: `ConventionSet`, `DisplayGreeks` (directly constructible), `to_display`, `from_display`,
  `delta_dollars`, `gamma_pnl_1pct`, `cash_gamma_1pct`, `hedge_flow`, `display_units`, `DISPLAY_KEYS`,
  `DISPLAY_SOURCES`.
- **`core.daycount`**: `year_fraction(start, end, *, basis="ACT/365F", allow_negative=False)`, `to_datetime64`,
  `parse_iso_utc(text, name) -> (dt64, date_only)`, `DAYS_PER_YEAR`. B1 adds `to_utc_instant` here (§1.1).
- **`api.price(option, market, model, greeks, **params)`**: model in {black_scholes, binomial, monte_carlo,
  finite_difference, baw, bjs, merton, heston}.
  - Merton and Heston need explicit params. American style is refused on European-only models.
  - Strike-only models refuse array S, T, r, q and σ.
- **`vol.implied.implied_vol(price, S, K, T, r, q=0.0, right, *, return_info=False, tol=1e-12, max_iter=100)`**
  - `right` may be an array.
  - It is NOT R1: a one-element result collapses to a float (and a scalar info dict). With `return_info=True` it
    returns a tuple `(iv, info)`. Always unpack and reshape:
    `iv, info = implied_vol(..., return_info=True); sigma = np.asarray(iv, float).reshape(n);
    codes = np.asarray(info["code"]).reshape(n)`.
  - Codes: `ok`; `low_vega` (finite, ill-posed); `at_lower_bound` (σ = 0 by design: the price sits on the
    forward-intrinsic bound); `below_lower_bound`, `above_upper_bound`, `expired`, `nan_input`, no convergence
    (NaN).
- **`data.schemas`**: `OptionChainSnapshot` (`.forward()`, `.discount_factor()`, `.parity_residuals()`, `MEASURE`),
  `BookRow`, `to_utc_instant`.
- **`data.synthetic`**: `bs_chain(...)`, `gbm_paths(S0, mu, sigma, n_steps, dt, n_paths, *, seed, antithetic,
  measure) -> GBMPaths(times, paths, mu, sigma, dt, measure, diagnostics)`.
- **`tests._helpers`**: `assert_close`, `bonferroni_z`, `assert_mc_within(..., abs_floor=)` (floor in quadrature),
  `loglog_slope`, `independent_seeds`, `BASE_SEED`.
  - `tests/greeks/_bsm_oracle.py` is the independent erfc closed form (price, delta, gamma, vega, FD helpers). It
    has no theta, rho, epsilon, vanna, volga, charm or veta, so it cannot source the Phase 3 goldens at 1e-12.
- **Phase 3 test oracle (lead, wave 0): `src/dlab/tests/_p3_oracle.py`.** An independent generalized-BSM closed form
  (scipy `ndtr` only; never imports `dlab.greeks` or `dlab.models`) returning V, Δ, Γ, ν, Θ (d/dt per year), ρ, ε,
  vanna, volga, charm, veta, speed and rho_b, plus `theta_tt` by central τ-difference. Every "independent closed
  form" golden in this contract is regenerated from it (or from in-test scipy), never from `dlab.greeks.bsm`.

## 1. Instrument layer, snapshot, book substrate (B1: §1.1–1.5; B2: §1.6–1.7)
Sources: SPEC_GREEK_PNL §3.9, §5.2, §6 A1/A4; catalog GP.C04, GP.C05; plan §2.4, §4 P3 bullet 1; ERRATA GP
stale-claims table ("Option gains multiplier" is false) and GP reader-flag on right/expiry conventions.

### 1.1 `dlab.core.instruments.Option` (extend; B1)
`Option(right, strike, expiry, style="european", multiplier=100.0, *, instrument_id=None, underlying_id=None, expiry_at=None)`
- **Fields.**
  - The new fields come after `multiplier` via `dataclasses.KW_ONLY`. `frozen=True, slots=True` are kept.
  - Every existing construction, field order and `"invalid Option: ..."` message is unchanged
    (`pricing/test_input_policy_api.py::test_option_rejects_invalid_contract`).
  - Ids: None, or a non-empty str with no leading or trailing whitespace that does not start with `"<"` (reserved
    for sentinels).
  - `expiry_at`: None, or a UTC instant stored as `np.datetime64[us]`.
    - Accepted: a tz-aware or naive `datetime`, a datetime64 finer than a day, or an ISO string with a time of day
      (via `daycount.parse_iso_utc`).
    - A date-only value raises: "expiry_at must include a time of day (UTC), e.g. '2026-12-18T21:00:00Z'".
    - Parsing goes through `dlab.core.daycount.to_utc_instant`, which B1 moves into core (core may not import
      data). `data.schemas.to_utc_instant` becomes a re-export of it, so there is one implementation. Its
      existing data tests must pass unchanged.
- **`tau_at(as_of) -> float`**: `year_fraction(as_of, self.expiry_at, allow_negative=True)`. It may be negative
  (expired). It raises ValueError when `expiry_at is None`.
- **`at(as_of) -> Option`**: `dataclasses.replace(self, expiry=self.tau_at(as_of))`. A negative τ raises
  ValueError ("expired before as_of").
- **`revalue(snapshot, *, model="black_scholes", greeks=False, **params) -> PricingResult`**
  - It requires `instrument_id` and `underlying_id` (else ValueError naming the field).
  - τ = `tau_at(snapshot.as_of)` if `expiry_at` is set, else `self.expiry`. τ < 0 raises.
  - It returns `dlab.api.price(replace(self, expiry=τ), snapshot.market_for(self, sigma=σ), model=model,
    greeks=greeks, **params_without_sigma)`. σ follows the §1.7 vol-state table: the snapshot IV for GBM models,
    `params["sigma"]` (required, removed from the forwarded params) for merton, and None for heston (v0 stays in
    params). `dlab.api` is imported inside the method to avoid an import cycle.
  - It adds `diagnostics["tau_source"]` ∈ {"expiry_at", "option.expiry"} and `diagnostics["instrument_id"]`.

### 1.2 `dlab.core.instruments.Equity` (new; B1)
`@dataclass(frozen=True, slots=True) Equity(underlying_id, *, instrument_id=None, multiplier=1.0)`.
- **Validation.**
  - `underlying_id` is required and follows the id rules.
  - `multiplier` must be finite and > 0.
  - `.key` returns `instrument_id or underlying_id`.
- **`revalue(snapshot, *, model=None, greeks=False, **params) -> PricingResult`**
  - `model` must be in {None, "equity"} and `params` must be empty, else ValueError.
  - price = `snapshot.spot_of(underlying_id)`; NaN propagates and a missing key raises.
  - When requested, greeks = a fresh `GreekVector(delta=1.0, gamma=0.0, vega=0.0, theta=0.0, rho=0.0,
    extras={"rho_b": 0.0}, epsilon=0.0, vanna=0.0, volga=0.0, charm=0.0, veta=0.0, speed=0.0, zomma=0.0,
    color=0.0, ultima=0.0)`. Every Greek is a real zero, never None.
  - `measure="traded"`, `model_id="equity"`, `stderr=None`.
- Equity P&L over a period is exactly E·ΔS with E = n·M. Dividends come only through the explicit cash line
  (§9.4).

### 1.3 `Instrument` protocol (B1)
- `@runtime_checkable class Instrument(Protocol)` with attributes `underlying_id` and `multiplier` and the method
  `revalue(snapshot, *, model=..., greeks=False, **params) -> PricingResult`.
- `INSTRUMENT_TYPES = (Option, Equity)`.
- `Position.instrument` widens to `Option | Equity | None` (annotation only).
- Scope (L6): the protocol is the per-object interface (`revalue`). Book-level exposure and attribution in P3
  dispatch on the columnar `kind ∈ {option, equity}`; a third Instrument type is refused by `Book.from_rows`.
- `core/__init__.py` exports `Equity`, `Instrument` and `MarketSnapshot`.

### 1.4 `dlab.core.snapshot.MarketSnapshot` (new file; B1)
```
@dataclass(frozen=True, slots=True)
class MarketSnapshot:
    as_of: Any                                  # UTC instant -> np.datetime64[us] (same rule as Option.expiry_at)
    spot: Mapping[str, float]                   # underlying_id -> S >= 0 or NaN
    rate: float                                 # flat continuous r, finite (NaN raises: Market rule)
    _: KW_ONLY
    div_yield: Mapping[str, float] = EMPTY      # underlying_id -> q, finite; NO default for a missing key
    implied_vol: Mapping[str, float] = EMPTY    # instrument_id -> BS IV >= 0 or NaN (sticky-strike, per contract)
    option_mark: Mapping[str, float] = EMPTY    # instrument_id -> mark per unit of underlying >= 0 or NaN; "traded"
    borrow: Mapping[str, float] = EMPTY         # underlying_id -> borrow cost added to q (finite; missing = 0, plan §7)
    source: str = "unspecified"                 # provenance text
    MARK_MEASURE: ClassVar[str] = "traded"      # marks are traded; IVs inherit the label of the price they invert (GP-27)
```
- `implied_vol` holds BS implied vols only. A model-parameter vol (Merton diffusion σ, Heston v0) never goes in a
  snapshot (L4a).
- **Storage and validation.**
  - Mappings are stored as read-only copies (`MappingProxyType`) of Python floats.
  - Keys must be non-empty str.
  - None raises; ±inf raises (D-inf).
  - Negative spot, IV or mark raises.
- **Lookups.** Each takes a str (returns a float) or an array-like of str (returns ndarray float64).
  - `spot_of(ids)`
  - `q_of(ids)` = `div_yield[u] + borrow.get(u, 0.0)`
  - `iv_of(ids, *, missing="raise"|"nan")`
  - `mark_of(ids, *, missing="raise"|"nan")`
  - A missing key raises ValueError listing at most 10 missing ids. A missing `div_yield` key always raises
    ("pass 0.0 explicitly").
- **`market_for(instrument, *, sigma=<from snapshot>) -> dlab.core.Market`**: `Market(spot, rate,
  div_yield=q_of(u), sigma=σ)`. σ is `implied_vol[instrument_id]` when that key exists (an IV of 0.0 stays 0.0:
  test with `is None`, never `iv or None`), else None. An explicit `sigma=` overrides it (the pricing adapter uses
  this for model-parameter vols). Equity returns `sigma=None`. A test asserts σ = 0 round-trips into the σ = 0
  limit price.
- **`dt_to(later) -> float`**: `year_fraction(self.as_of, later.as_of)`. `later.as_of <= self.as_of` raises
  ("t1 must be after t0").
- **Not in P3:** a DiscountCurve rate, and an `OptionChainSnapshot` → `MarketSnapshot` adapter (both in §13).
- **Acceptance (B1, tests/core/test_snapshot.py).**
  - Fri 2026-11-20T21:00Z → Mon 2026-11-23T21:00Z gives Δt = 3/365 (assert_close rtol 1e-15).
  - Missing spot, q, IV or mark raises with the id in the message.
  - Borrow adds to q.
  - `market_for(Option)` round-trips into `dlab.price`; an IV of 0.0 gives the σ = 0 limit price.
  - The `as_of` parser is `core.daycount.to_utc_instant`, and `data.schemas.to_utc_instant` is the same object.

### 1.5 `dlab.data.schemas` (B1)
**BookRow** gains one trailing keyword field. Signature:
`BookRow(instrument, quantity, *, instrument_id, underlying_id, as_of, multiplier=None, fund_id=None, structure_id=None, beta_u=None, beta_source=None, beta_measure="P", position_id=None)`.
- **instrument**: Option, Equity or None (shares). The error for other types still starts "instrument must be".
- **Equity rows**
  - `multiplier` defaults to `equity.multiplier`; a conflicting value raises.
  - `equity.underlying_id` must equal `underlying_id`.
  - `equity.instrument_id`, if set, must equal `instrument_id`.
- **Option rows**: ids set on the Option must equal the row's ids, else ValueError ("conflicts").
- **Reserved ids**: every id (`position_id`, `instrument_id`, `underlying_id`, `fund_id`, `structure_id`) starting
  with `"<"` raises. This reserves the sentinels `"<unstructured>"`, `"<no fund>"` and `"<cash>"`.
- **`resolved_instrument() -> Option | Equity`**
  - None becomes `Equity(underlying_id, instrument_id=instrument_id, multiplier=multiplier)`.
  - An Option without ids gets them via `dataclasses.replace`.
- **`resolved_position_id`** (property): `position_id` if set, else `f"{fund_id or '-'}|{structure_id or '-'}|{instrument_id}"`.
- Every existing BookRow test passes unchanged.

**TradeRow** (new):
`TradeRow(position_id, quantity, price, *, time, instrument_id, fees=0.0, link_id=None, kind="trade")`.
It is frozen with slots.
- `quantity`: signed contracts or shares, + = buy, finite and ≠ 0.
- `price`: per unit of underlying, the same unit as V (an option premium per share), finite and ≥ 0.
- `fees`: currency, finite and ≥ 0.
- `time`: a UTC instant; window checks happen in attribution.
- `link_id` ties the close and open legs of a roll.
- `kind` ∈ {"trade", "assignment", "exercise", "corporate_action"}. Anything other than "trade" raises
  ValueError("... out of scope in Phase 3").

**OptionChainSnapshot.matched_pairs(mask=None, *, finite_only=True) -> (call_idx, put_idx)**
- This is the public version of `_matched_pairs`, which is kept.
- With `finite_only=False` it also returns pairs whose mids are NaN.

**`data/io.py`**
- `_BOOK_COLUMNS` gains `"position_id"`, `"kind"` ∈ {"option", "equity", "shares"} and `"expiry_at"` (a UTC
  Timestamp or empty).
- Legacy frames without these columns still load. Shares rows round-trip as `instrument=None`.
- New `attribution_to_frame(result)` returns `pd.DataFrame(result.columns())`, imported lazily. Test it with a
  duck-typed fake that has `columns()`; pandas tests use `importorskip`.

### 1.6 `dlab.exposure.book.Book` (new; B2): columnar, built once
```
@dataclass(frozen=True, slots=True)
class Book:                       # every array 1-D, length n >= 1 (empty book raises), read-only
    position_id, instrument_id, underlying_id, fund_id, structure_id, kind, right, style: np.ndarray  # unicode
    strike, expiry, quantity, multiplier, beta_u: np.ndarray       # float64 (strike/expiry NaN for equity)
    expiry_at, as_of: np.ndarray                                   # datetime64[us] (expiry_at NaT when absent)
    beta_source: np.ndarray                                        # object (None when absent)
    beta_measure: np.ndarray                                       # unicode ("" when beta absent)
```
- **Sentinels**: `UNSTRUCTURED = "<unstructured>"` for a missing structure_id, `NO_FUND = "<no fund>"` for a
  missing fund_id.
- **`Book.from_rows(rows: Sequence[BookRow]) -> Book`** uses `resolved_instrument()` and `resolved_position_id`.
  An array strike or expiry raises. An instrument that is neither Option nor Equity raises, naming its type (L6).
- **`Book.from_arrays(*, position_id, instrument_id, underlying_id, quantity, as_of, kind="option", right="",
  style="european", strike=np.nan, expiry=np.nan, expiry_at=None, multiplier=None, fund_id=None,
  structure_id=None, beta_u=np.nan, beta_source=None, beta_measure="P") -> Book`**
  - This is the vectorized path: scalars broadcast to n.
  - `multiplier=None` means 100 for options and 1 for equity.
- **Validation (vectorized; ValueError naming the first offending position_id):**
  - `kind` ∈ {option, equity}.
  - Option rows: right ∈ {call, put}; style ∈ {european, american}; strike finite and > 0; expiry ≥ 0, or NaN only
    when expiry_at is set.
  - multiplier finite and > 0.
  - quantity finite (0 allowed).
  - Unique `position_id`.
  - Non-empty ids.
  - beta_u finite or NaN. A finite beta_u needs a beta_source and a P / P-forecast beta_measure.
- **Methods**
  - `n`, `units` (= quantity·multiplier), `is_option`, `is_equity`.
  - `select(idx_or_mask) -> Book`.
  - `with_quantity(q) -> Book`: the same rows with a new (n,) quantity, re-validated (B6 uses it for the held
    sub-book; never `dataclasses.replace` from outside).
  - `tau_at(as_of, *, tau_source="auto"|"expiry_at"|"option.expiry") -> (tau ndarray, source ndarray)`. Equity
    gives NaN and "".
  - `group_codes(keys: tuple[str, ...]) -> (codes int64 (n,), labels object ndarray (g, len(keys)))`.
    - Per key, `c_k = np.unique(col_k, return_inverse=True)[1].ravel()` (`.ravel()`: the inverse shape differs
      across numpy 2.0.x). Combine by re-densifying after each key:
      `code = np.unique(code * card_k + c_k, return_inverse=True)[1].ravel()`, where card_k is the number of
      unique values of key k. Codes then stay below n, so a mixed-radix product never overflows int64.
    - Labels are an object array, so str and datetime64 keys can mix (e.g. `("underlying_id", "expiry_at")`).
    - `keys=()` gives one group.
    - Test (test_book.py): 4 keys with about 1e5 distinct values each on 1e5 rows give the same groups as a
      tuple-keyed dict (no int64 overflow).

### 1.7 `dlab.exposure.pricing` (new; B2): the single book revaluation adapter
Exposure, scenarios, translate and every attribution method price through this module, and only this module.
```
VOL_BASES_BUILTIN = ("bs_iv", "model:merton:sigma", "model:heston:sqrt_v0")
RESERVED_PARAMS = ("S", "K", "T", "r", "q", "right", "style", "greeks", "seed")

@dataclass(frozen=True)
class PricerSpec:
    model: str | Callable = "black_scholes"   # api model name, or f(S,K,T,r,sigma,q,right,**params) -> price array
    params: Mapping[str, Any] = EMPTY         # forwarded; merton REQUIRES "sigma" (diffusion vol), heston "v0"
    greeks: str = "auto"                      # "auto" | "analytic" | "numerical"
    bumps: BumpConfig | None = None           # for numerical Greeks
    model_id: str | None = None               # derived for names; REQUIRED for callables
    measure: str | None = None                # derived for names (GBM "Q", "Q-model:merton", "Q-model:heston");
                                              #   REQUIRED for callables (validate_measure)
    vega_kind: str | None = None              # derived ("sqrt_v0" for heston, else "sigma"); callables default "sigma"
    vol_basis: str | None = None              # derived (table below); callables default "bs_iv"
    stochastic: bool | None = None            # derived (True for "monte_carlo"); callables default False

@dataclass(frozen=True)
class PricingPolicy:
    european: PricerSpec = PricerSpec("black_scholes")
    american: PricerSpec | None = None        # no silent default (L8): an American row with None raises ValueError
    by_position: Mapping[str, PricerSpec] = EMPTY   # precedence: position_id > instrument_id > underlying_id > style
    by_instrument: Mapping[str, PricerSpec] = EMPTY
    by_underlying: Mapping[str, PricerSpec] = EMPTY

@dataclass(frozen=True)
class BookPrices:
    value: np.ndarray          # (..., n) per-unit value V (equity: S); NaN where inputs NaN or the engine failed
    greeks: GreekVector | None # fields (..., n) per-unit raw Greeks; not-computed cells NaN. Its vega_kind is the
                               #   common kind of the option rows, or "sigma" when they mix (the arrays below rule)
    greeks_missing: Mapping[str, np.ndarray] | None   # field -> bool (n,) True where the engine did not compute it
    stderr: np.ndarray         # (..., n) price SE (NaN for deterministic engines)
    measure: np.ndarray        # (n,) str, authoritative ("traded" for equity)
    model_id: np.ndarray       # (n,) str ("equity" for equity rows)
    vega_kind: np.ndarray      # (n,) str, authoritative ("" for equity)
    vol_basis: np.ndarray      # (n,) str, authoritative ("" for equity)
    flags: Mapping[str, np.ndarray]   # "engine_error", "dirac_cell": bool (..., n)
    diagnostics: dict          # seed (base) + resolve info, position_seeds, crn, engine_errors, per-position warnings

def resolve_book_seed(seed) -> tuple[int, dict]                                       # L12
def price_positions(book, *, S, tau, r, sigma, q, policy=PricingPolicy(), greeks=False, order=1,
                    seed=DEFAULT_SEED) -> BookPrices
def snapshot_states(book, snapshot, *, policy=PricingPolicy(), tau_source="auto", missing="raise") -> dict
    # S, tau, r, sigma, q (n,) float; tau_source (n,) str; vol_basis (n,) str; diagnostics
def price_snapshot(book, snapshot, *, policy=PricingPolicy(), greeks=False, order=1, seed=DEFAULT_SEED,
                   tau_source="auto") -> BookPrices
```
- **PricerSpec validation** (`__post_init__`, ValueError naming the key):
  - A key of `params` in `RESERVED_PARAMS` raises. `"sigma"` is required for merton, allowed for a callable whose
    `vol_basis != "bs_iv"`, and raises for every other named model (their σ is the snapshot IV). `"v0"` is
    required for heston (api rule). The api's other required params (kappa, theta, xi, rho; lam, mu_j, delta) are
    checked here too, so a bad spec fails before any pricing.
  - `params` is stored as a read-only copy.
- **Vol state per model (L4a).** The σ an engine receives, where it comes from, and the labels:

| spec model | σ given to the engine | read from | `vol_basis` | `vega_kind` | snapshot IV needed |
|---|---|---|---|---|---|
| black_scholes, binomial, finite_difference, baw, bjs, monte_carlo | per-contract BS IV | `snapshot.implied_vol[instrument_id]` | `"bs_iv"` | `"sigma"` | yes |
| merton | diffusion σ | `params["sigma"]` (finite, ≥ 0) | `"model:merton:sigma"` | `"sigma"` (Phase-2 label) | no |
| heston | none to `api.price` (v0 stays in params); sqrt(v0) in the `numerical_greeks` σ slot | `params["v0"]` | `"model:heston:sqrt_v0"` | `"sqrt_v0"` | no |
| callable | the snapshot IV when `vol_basis == "bs_iv"` (default), else `params["sigma"]` | as stated | declared | declared | iff `"bs_iv"` |

  - Calls: `api.price(replace(option, expiry=τ), Market(S, r, q, sigma=σ_engine), model, greeks,
    **params_without_sigma)`. For heston the Market's sigma is None and `params` keeps v0. Numerical Greeks:
    `numerical_greeks(model, S, K, τ, r, σ_slot, q, right, model_kwargs=params minus {"sigma", "v0"}, ...)`, with
    σ_slot = the diffusion σ for merton and sqrt(v0) for heston.
  - Model-parameter vol states are the same at t0, t1, every scenario cell and every Shapley subset of one call.
    A snapshot IV for such a row is neither required nor read: changing it changes nothing.
- **Inputs.**
  - S, tau, r, sigma and q broadcast to a common shape (..., n); the trailing axis is positions. The caller's
    `sigma` is used for `"bs_iv"` rows only; model-parameter rows ignore it (NaN allowed there).
  - Validation happens first, for the whole call, and raises: τ < 0 (callers route expiries first), ±inf, unknown
    ids, a bad spec, S < 0, σ < 0. Engines are called only after it passes.
  - NaN propagates. A cell with any NaN input the row uses gets NaN value, Greeks and stderr **without calling the
    engine** (Market rejects NaN r and q, so the api route cannot propagate them itself).
  - Equity rows use S only (V = S, Greeks are the §1.2 identities) and ignore NaN in the other inputs.
- **Dispatch.**
  - European rows whose spec model is "black_scholes" take the fast path: ONE `greeks.bsm.price(..., right=<array>,
    greeks=greeks, order=order)` call over every such cell.
  - Broadcasting models (`binomial`, `finite_difference`) are called once per position with array states.
  - Every other model is called once per (position, cell) with scalar inputs, through `dlab.api.price` or the
    callable.
  - A stochastic spec gets the L12 position seed in every call (pricing and `numerical_greeks`).
- **Engine failures (no abort, no silent value).** After validation, a `ValueError` raised by an engine for one
  (position, cell) gives NaN value, Greeks and stderr for that cell, sets `flags["engine_error"]`, and appends
  `(position_id, cell_index, message)` to `diagnostics["engine_errors"]` (at most 100 entries, plus a count). A
  vectorized call that raises is retried cell by cell to isolate the failing cells. Other exception types
  propagate. A NaN value returned by an engine from finite inputs gets the same flag. Typical triggers: CRR at
  σ ≈ 0.001 ("CRR no-arbitrage violated ... use steps >= 1251"), FDM returning NaN at σ = 1e-4.
- **Dirac cells.** `flags["dirac_cell"]` is set where a Greek is NaN, V is finite, every input is finite and the
  cell is degenerate (τ ≤ 1e-12 or σ ≤ 1e-12): the R2 cells. Any other NaN Greek from finite inputs is
  `engine_error`, and a field the engine does not compute is `greeks_missing`.
- **Greeks.**
  - `"analytic"`: the engine's own fields only; missing fields are NaN, flagged in `greeks_missing`.
  - `"numerical"`: every requested field from `numerical_greeks`.
  - `"auto"` (default): the engine's fields first, the rest from `numerical_greeks(names=missing)`.
  - The requested set is `FIRST_ORDER` (order 1), `+ vanna volga charm veta` (order 2), `+ speed zomma color
    ultima` (order 3).
  - `extras["rho_b"]`: from bsm on the fast path; elsewhere rho + epsilon (GV-02) when both exist, else NaN with
    `greeks_missing["rho_b"]`.
- **`snapshot_states`**
  - S from `spot_of(underlying)` for every row; τ from `book.tau_at(snapshot.as_of)`.
  - q from `q_of` for option rows only; equity rows need no q.
  - σ from `iv_of(instrument)` only for option rows whose resolved spec has `vol_basis == "bs_iv"`. For
    model-parameter rows σ is the spec's vol state (diffusion σ, or sqrt(v0)); equity rows get NaN.
  - A missing key raises when `missing="raise"`, or gives NaN plus `diagnostics["missing"]` when `missing="nan"`.
- **Acceptance (tests/exposure/test_pricing.py).**
  - A one-row book equals `Option.revalue` and `dlab.price` (rel 1e-14). The BS path equals a per-position loop
    (rel 1e-13).
  - An American row without an American spec raises.
  - A mixed book prices in one call: BS European, CRR American put (`PricerSpec("binomial", {"steps": 201})`),
    Merton (`params` with sigma, lam, mu_j, delta) and equity.
  - **Heston.** A Heston row whose instrument has no IV in the snapshot prices. Its auto epsilon equals
    `numerical_greeks("heston", ..., sigma=sqrt(v0), model_kwargs=params minus v0)` (rel 1e-12) and does not
    change when a snapshot IV is added or changed. It reports `vega_kind="sqrt_v0"` and
    `vol_basis="model:heston:sqrt_v0"`.
  - **Merton.** The diffusion σ comes from params: changing the snapshot IV of a Merton row changes nothing, and a
    Merton spec without `params["sigma"]` raises.
  - **Spec validation.** `params` containing seed, S or right raises; `"sigma"` on a black_scholes spec raises.
  - **Engine error.** A CRR American row priced on a σ column (.2, .05, .001) gives finite cells at .2 and .05
    and a NaN cell at .001 with `engine_error` and one `engine_errors` entry.
  - **NaN inputs.** A NaN q on a binomial row gives NaN outputs without raising; the other rows stay finite.
  - **Seeds.** MC is reproducible across calls and independent of position order. With `seed=None` the recorded
    base replays the call (assert_close rtol 1e-15). A Generator seed resolves to one base per call.
  - Measures, model_ids, vega_kinds and vol_bases are per position.

## 2. `dlab.exposure.aggregation` (B2)
Sources: SPEC_GREEK_PNL §3.9, §6 A3; SPEC_black_scholes_1973 §3.6/§6.4; SPEC_DERIVATIVES_LAB §3.12/§6.12; catalog
GP.C06, BS.C14, MS.C34; ERRATA BS-08, MS-11, GP-12, DO-22, HP-28.

```
DEFAULT_LEVELS = {"position": ("position_id",), "underlying": ("underlying_id",),
                  "fund_underlying": ("fund_id", "underlying_id"), "structure": ("fund_id", "structure_id"),
                  "fund": ("fund_id",), "book": ()}
CROSS_UNDERLYING_KEYS = ("delta_dollars", "gamma_pnl_1pct", "cash_gamma_1pct", "vega", "theta", "rho",
                         "rho_b", "epsilon", "volga", "veta", "ultima")   # currency-denominated DISPLAY keys
                         # (only the gamma key active under `conventions` is emitted; see acceptance)
CROSS_UNDERLYING_RAW = ("vega", "theta", "rho", "rho_b", "epsilon", "volga", "veta", "ultima")
                         # raw fields whose N*g is currency per unit of a non-spot factor: summed for every group

def aggregate(book, greeks: GreekVector, *, spot, measure, vega_kind=None, vol_basis="bs_iv",
              levels=DEFAULT_LEVELS, conventions=ConventionSet(), on_mixed_vol="raise") -> Exposure
    # primary path: Greeks from ANY engine, arrays (n,).
    # measure: str or (n,) str array (validated per element; equity rows always "traded").
    # vega_kind: None (= greeks.vega_kind for every option row), a str (must equal greeks.vega_kind), or an (n,)
    #   array (then greeks.vega_kind is ignored). vol_basis: str or (n,) array. on_mixed_vol: "raise" | "nan" (L11).
def exposure(book, snapshot, *, policy=PricingPolicy(), order=2, levels=DEFAULT_LEVELS,
             conventions=ConventionSet(), seed=DEFAULT_SEED, tau_source="auto", check_as_of=True,
             on_mixed_vol="raise") -> Exposure   # passes BookPrices.measure / vega_kind / vol_basis arrays

@dataclass(frozen=True)
class GroupTable:
    level: str; keys: tuple[str, ...]
    labels: np.ndarray            # (g, len(keys))
    n_positions: np.ndarray       # (g,) int64
    raw_applicable: np.ndarray    # (g,) bool: the group holds exactly one underlying_id
    raw_net, raw_gross: Mapping[str, np.ndarray | None]       # GREEK_FIELDS + "rho_b": sum N_i*g_i, sum |N_i*g_i|
    display_net, display_gross: Mapping[str, np.ndarray | None]  # to_display keys for `conventions`
    n_missing: Mapping[str, np.ndarray]                         # raw field -> (g,) int64
    measures: np.ndarray          # (g,) object: tuple of the labels contributing to each group
    vol_bases: np.ndarray         # (g,) object: tuple of the option vol_basis values in each group
    units: Mapping[str, str]

@dataclass(frozen=True)
class Exposure:
    as_of; conventions: ConventionSet; vega_kinds: tuple[str, ...]; vol_bases: tuple[str, ...]
    measures: tuple[str, ...]; tables: Mapping[str, GroupTable]; units: Mapping[str, str]; diagnostics: dict
    def table(self, level: str) -> GroupTable
    def hedge_flow(self, *, d_spot=None, d_vol_points=None, d_periods=None) -> dict[str, HedgeFlow]  # per underlying_id
```
- **Equations.** Contribution c_i,f = N_i·g_i,f, with N_i = n_i·M_i and raw g per unit of underlying.
  - Δ_u = E_u + Σ_{i∈u} N_iΔ_i, and likewise for every field.
  - net_g = Σ_{i∈g} c_i; gross_g = Σ_{i∈g} |c_i|.
  - Display values come from `greeks.units.to_display(greeks, spot=S_i, quantity=n_i, multiplier=M_i,
    conventions)`, vectorized per position, then summed with `np.bincount(codes, weights)`.
- **Equity rows.** Their Greeks are the §1.2 identities whatever the input GreekVector holds. Delta adds E_u; all
  other fields add exact 0.
- **Underlying-denominated raw fields and non-currency display keys** (raw delta, gamma, vanna, charm, speed,
  zomma, color; display delta_units, gamma_units and the futures keys) are reported only where `raw_applicable`.
  Elsewhere they are NaN, recorded in `diagnostics["not_applicable"]`, and never summed. `CROSS_UNDERLYING_RAW`
  fields and `CROSS_UNDERLYING_KEYS` display keys are currency amounts and are summed for every group (a parallel
  vol / rate / dividend shift across underlyings, stated in `units`).
- **Missing values (L10).** A field that is None for option rows, or a NaN cell, gives NaN net and gross in every
  containing group, with `n_missing`. Equity-only groups keep exact values. A field no row computed is None.
- **Spot 0.** A row with S = 0 (allowed by MarketSnapshot) aggregates its raw fields normally; its display values
  are NaN (counted in `n_missing`) and listed in `diagnostics["display_spot_zero"]`, because `greeks.units`
  requires S > 0. NaN spot propagates as missing.
- **vol basis (L11).** σ-derivative sums across differing `vol_basis` raise for the whole call (default), or
  become NaN in each mixing group with `on_mixed_vol="nan"`. Equity is exempt.
- **Measures.** Each group records the union of contributing labels (`GroupTable.measures`); equity rows
  contribute `"traded"`. P labels never enter (beta lives in translate).
- **No cash row.** Cash carries no exposure; the financing line is an attribution concept (§9.4).
- **`hedge_flow`** calls `greeks.units.hedge_flow` on per-underlying summed raw Greeks (quantity = multiplier = 1),
  only within one underlying.
- **Expiry buckets.** Vega by expiry needs no special API: `levels={"underlying_expiry": ("underlying_id",
  "expiry_at")}` works generically.

**Acceptance.** Tests go in tests/exposure/test_aggregation.py, test_aggregation_golden.py and
test_aggregation_perf.py. Goldens are independent scipy closed forms, recomputable from `tests/_p3_oracle.py`
(§0.5), never from `dlab.greeks.bsm`.

- **Book A** (one underlying; S = 100, r = .05, q = .02).
  - Positions:
    - P1: long 10 calls, K = 100, T = .5, σ = .20, M = 100 (N = +1000).
    - P2: short 5 puts, K = 95, T = .5, σ = .22, M = 100 (N = −500).
    - P3: +300 shares.
  - Per-unit values: V1 = 6.307635154954198, Δ1 = 0.5644849344925215; V2 = 3.2961583878719267,
    Δ2 = −0.30409862660233183.
  - Net / gross of N·Greek:
    - delta 1016.5342477936874 / same.
    - gamma 16.31466611271715 / 38.67692271121163.
    - vega 15196.553282792425 / 39795.03554113636.
    - theta −4709.950779305196 / 9044.513076940271.
    - rho 33496.93440917525 / same.
    - vanna 206.6887764728516 / 344.1677485326734.
    - volga −8955.178636003653 / 10673.665786751426.
  - Dollar views:
    - delta_dollars per position [56448.49344925214, 15204.931330116591, 30000.0]; net 101653.42477936874.
    - gamma_pnl_1pct net 8.157333056358574, gross 19.338461355605816 (default `ConventionSet()`).
    - cash_gamma_1pct net 1631.4666112717146, asserted on `aggregate(..., conventions=ConventionSet(gamma=
      "cash_1pct"))`: `to_display` emits only the active gamma key, so the default call has no cash_gamma_1pct.
    - vega per vol point net 151.96553282792428, gross 397.95035541136366.
    - theta per day net −12.903974737822455.
    - rho per 1% net 334.9693440917525.
  - Tolerance: assert_close rtol 1e-12 (fsum references).
- **Fund B** adds underlying "B": S = 400, long 2 calls, M = 100 (N = 200), K = 420, T = .25, r = .05, q = 0,
  σ = .25.
  - Fund totals: delta$ 134444.83104725348, gamma_pnl_1pct 20.596449933225784, vega/vp 307.4544937887644,
    theta/day −38.31883113006907.
  - Raw delta at the fund level is NaN with `raw_applicable=False`; raw vega at the fund level is the finite sum
    (`CROSS_UNDERLYING_RAW`).
- **Infographic book** (N = 100, M = 1; raw Δ .5, Γ .02, ν 15, Θ −29.2): delta_units 50, gamma_units 2, vega 15,
  theta −8. No output equals 0.15 (approx rel 1e-12).
- **Linearity.**
  - (n = 1, M = 100) equals (n = 10, M = 10) (rtol 1e-14).
  - 2× quantity gives 2× every field; short gives −long (rtol 1e-13).
  - On a seeded 200-position, 2-underlying, 2-structure, 2-fund book: sum of parts = total, structure total = leg
    sum, and fund = Σ underlyings = Σ structures + unstructured (|diff| ≤ 1e-12·gross).
- **Equity-only book.** +300 and −120 shares at S = 100 give delta_units 180 and delta$ 18000. Adding equity rows
  changes no gamma, vega, theta or vanna total.
- **vol basis.** BS plus Heston on one underlying raises (the message names both bases and kinds). BS plus Merton
  on one underlying raises too (same vega_kind "sigma", different vol_basis). With `on_mixed_vol="nan"` the same
  books give NaN σ-derivatives in the mixing groups, exact delta/gamma/theta, and a `not_applicable` entry. Equity
  plus Heston works. A direct `aggregate()` call with (n,) `measure`, `vega_kind` and `vol_basis` arrays on a
  mixed book gives the per-group measure unions; a scalar `vega_kind` that differs from `greeks.vega_kind` raises.
- **Vega by expiry (SPEC §3.9).** `levels={"underlying_expiry": ("underlying_id", "expiry_at")}` on a two-expiry
  book: the bucket vegas sum to the underlying vega (rtol 1e-12); equity rows sit in the NaT bucket and contribute
  0 vega.
- **Missing.** A NaN delta on underlying A makes A's, its structure's and its fund's delta NaN with n_missing = 1,
  and leaves B exact. vanna = None gives missing, never a partial sum.
- **Display hygiene.** Aggregated display equals the Σ of per-position `to_display` (rtol 1e-12).
  `tests/exposure/test_exposure_hygiene.py` does a tokenize-based scan, ignoring strings and comments, of
  `dlab/exposure/*.py` and `dlab/attribution/*.py`. It fails on the regex `[/*]\s*(365|252|100|0\.01)\b` and on
  the identifier `gamma_usd`.
- **Performance (binding).** `aggregate` on 1e5 positions runs in < 1 s best-of-3 with `levels` = DEFAULT_LEVELS
  plus one 4-key level ("fund_id", "underlying_id", "structure_id", "position_id"), 500 underlyings, 5 funds and
  2e4 structures, order-2 Greeks, net and gross. The timed region excludes `Book.from_arrays` and Greek
  computation. A critic's prototype measured 0.39–0.43 s (about 2× margin).
  - Report `exposure()` end-to-end on 1e5 European BS positions; it is not asserted.
  - Measured baselines: bsm order 2 at 1e5 = 0.03–0.05 s; bincount group-by = 0.02 s; BookRow objects ≈ 2.9 s per
    1e5. That is why the target is defined on columnar input.

## 3. `dlab.exposure.scenarios` (B5)
Sources: SPEC_GREEK_PNL §3.11, §6 A9; SPEC_DERIVATIVES_LAB §3.12/§6.12; SPEC_heston_pq_box_rates §3.8 (mechanism);
catalog GP.C13, MS.C34, HP.C15, DO.C12 (shock set accepted); ERRATA GP-09, GP-16, GP-24, DO-17, MS-10, HP-28. The
name is `revalue_grid`. The existing `dlab.core.market.scenario_grid` stays unchanged and exported (its facade test is
pinned); its silent 1e-8 vol floor is not reused.
```
DEFAULT_SPOT_SHOCKS = np.linspace(-0.10, 0.10, 9)     # relative
DEFAULT_VOL_SHOCKS  = np.linspace(-0.10, 0.10, 9)     # absolute decimal (0.10 = 10 vol points)

def revalue_scenarios(book, snapshot, *, spot_shocks, vol_shocks, policy=PricingPolicy(), taylor_level="B",
                      horizon=0.0, group_by=None, shock_source="deterministic", allow_large_vol_shocks=False,
                      chunk_elements=2_000_000, seed=DEFAULT_SEED, tau_source="auto") -> ScenarioResult
    # spot_shocks: (m,) or {underlying_id: (m,)}; vol_shocks: (m,); one scenario per index
def revalue_grid(book, snapshot, *, spot_shocks=DEFAULT_SPOT_SHOCKS, vol_shocks=DEFAULT_VOL_SHOCKS,
                 **same_kwargs) -> GridResult              # tensor product, reshaped to (n_s, n_v)

@dataclass(frozen=True)
class GridResult:   # ScenarioResult is identical with a flat (m,) scenario axis instead of (n_s, n_v)
    spot_shocks: np.ndarray; vol_shocks: np.ndarray; horizon: float
    pnl: np.ndarray                    # (n_s, n_v) currency: sum_i N_i [V_i(shocked) - V_i(base)]
    taylor: np.ndarray | None; error: np.ndarray | None   # error = pnl - taylor (same sign as attribution residual)
    taylor_level: str                  # "A" | "B" | "B+" | "none"
    group_keys: tuple | None; group_labels: np.ndarray | None
    pnl_by_group, taylor_by_group, error_by_group: np.ndarray | None   # (g, n_s, n_v)
    base_value: float                  # sum_i N_i V_i(base)
    stderr_shocked_value: np.ndarray   # (n_s, n_v) sqrt(sum_i (N_i se_i)^2) of the SHOCKED values; deterministic rows
                                       #   contribute 0 via np.where(np.isnan(se), 0.0, se) (never nansum)
    n_invalid: np.ndarray              # (n_s, n_v) int: positions with sigma_i + dv < 0
    n_engine_error: np.ndarray         # (n_s, n_v) int: position cells that failed in the engine (§1.7)
    shock_source: str; measures: tuple[str, ...]; units: Mapping[str, str]; diagnostics: dict
    vol_move: str = "sticky_strike"    # defaulted fields last (dataclass rule)
```
- `stderr_shocked_value` is not the SE of the P&L cell: under CRN the shocked − base difference has a much smaller
  SE, which the api engines do not expose (they return no paired per-path values). Paired P&L SE is deferred
  (§13); the docstring states this.
- **Shocks and P&L.** Per position: S_u(1 + ds_u), σ_i + dv. τ, r and q are held, unless `horizon` > 0 is given, in
  which case τ − horizon is used (any τ − horizon < 0 raises). Per-contract σ_i stays frozen apart from the
  parallel dv (sticky-strike, DO-17).
  - Equity P&L = E·S·ds, with Taylor = E·ΔS and error 0.
  - `book pnl = Σ_i`, with NaN propagating (L10).
- **Taylor surface.** It calls `dlab.attribution.taylor.taylor_terms` (§6) with Greeks from `price_positions(...,
  greeks=True, order=2)` at the base and dS = S_u·ds, dσ = dv, dt = horizon, dr = dq = 0. Exposure never
  duplicates Taylor terms.
  - Level B with horizon 0 is third order along (S, σ) (GP-16). Level A is second order on joint moves.
  - Missing Greeks follow the §6 rule: a component whose Greek is None is NaN only in cells where its move product
    is nonzero, plus a diagnostic. It never silently degrades to Level A.
  - A Dirac-cell NaN Greek makes the Taylor surface NaN while the P&L stays finite.
- **Input guards.**
  - σ_i + dv < −1e-12 gives NaN for that position in that cell, counted in `n_invalid` (no floor). Values in
    [−1e-12, 0] are set to exactly 0.0 and use the σ = 0 limits (documented rounding tolerance).
  - Absolute shocks with no floor mean that one position with σ_i < |min dv| makes that whole book column NaN
    (L10). With DEFAULT_VOL_SHOCKS (±.10) any book holding a contract below 10 vol has a NaN dv = −.10 column. The
    docstring states this; `n_invalid` shows the count. Relative vol shocks are deferred (§13, §14 #13).
  - max|dv| ≥ 1 raises unless `allow_large_vol_shocks=True`: it is likely vol points passed as decimals.
  - ds < −1 raises; ds = −1 is S = 0, which uses the limits.
  - A row with `vol_basis != "bs_iv"` and any dv ≠ 0 raises, naming the basis and vega_kind (L11).
  - Engine failures in a cell give NaN for that position in that cell, counted in `n_engine_error` (§1.7); the
    grid never aborts.
- **Chunking.** Cells are processed in chunks of at most `chunk_elements` cell × position elements. Report the
  timing for 1e4 BS positions × 1e3 cells.

**Acceptance.** Tests go in tests/exposure/test_scenarios.py and test_scenarios_golden.py; goldens are independent
closed forms with rtol 1e-12 and atol 1e-9 near 0.
- **Single long call** (N = 1; S = K = 100, T = .5, r = .05, q = .02, σ = .20).
  - Rows ds = −10%, −5%, 0, +5%, +10%; columns dv = −.05, 0, +.05:
    - [−5.2249410537, −4.2242799163, −3.1108097278]
    - [−3.7596179872, −2.4691953320, −1.1575760243]
    - [−1.3730013995, 0, 1.3754056729]
    - [1.9125135184, 3.1505197711, 4.4556607728]
    - [5.9095328422, 6.8788051306, 8.0153772613]
  - Level B error samples: (+10%, 0) −1.408339e-01; (0, +.05) −4.581021e-04; (−10%, −.05) +4.532040e-01;
    (−5%, 0) +9.531910e-03 (rtol 1e-6).
- **Book A grid.**
  - P&L rows (same grid):
    - [−9756.00828222, −9369.05874764, −8877.78221104]
    - [−5515.95337546, −4878.37270653, −4220.15250548]
    - [−773.77640172, 0, 750.45624565]
    - [4528.52368939, 5281.29096672, 6034.52035194]
    - [10307.97836908, 10923.81102806, 11605.08722274]
  - Level B errors:
    - [261.2781, −19.44958, −173.4623]
    - [82.13398, 0.3652060, −38.37609]
    - [−2.754764, 0, 1.822555]
    - [64.61296, −5.313599, −52.39010]
    - [201.2686, −57.26476, −227.9666]
    - rtol 1e-6 on these (they are quoted at 7 significant figures).
  - Base value: 34659.55596101823.
- **Centre cell.** |pnl(0, 0)| ≤ 1e-12·Σ|N_iV_i|.
- **Additivity.** The book grid equals the Σ of `group_by=("position_id",)` grids (|diff| ≤ 1e-12·Σ|cells|).
- **Order.** Rays (ds, dv) = (±h, ±h), h ∈ {1%, .5%, .25%, .125%}, at four points: (K = S, σ = .2, τ = .25,
  r = q = 0), (K = 100, T = .5, r = .05, q = .02, σ = .2), (K = 110, T = .25, r = .05, q = 0, σ = .2) and
  (K = S, σ = .540370243444252, τ = .138793726912051, r = q = 0); S = 100, ds relative, dv absolute.
  - The Level B slope of max|error| over the four rays at each point is in [2.85, 3.15] (measured 3.004–3.054).
  - Do not test on GP-09's 2%→0.25% window (GP-24).
- **Guards.**
  - σ_i = .03 with dv = −.05 gives NaN plus n_invalid = 1; dv = −.03 gives the σ = 0 limit value.
  - `vol_shocks=[-3, 0, 3]` raises.
  - A Heston or Merton position with dv ≠ 0 raises, naming vol_basis and vega_kind. The same positions on a
    spot-only grid (`vol_shocks=[0.0]`) run.
  - First-order-only spec (`greeks="analytic"` on binomial, which has no vanna or volga), horizon 0: cells with
    dv ≠ 0 have a NaN Taylor value; the dv = 0 column equals the delta + gamma terms (+ theta·horizon when
    horizon > 0) and is finite; the P&L is finite everywhere.
  - A T = 0, S = K position gives a NaN gamma term and a finite P&L.
  - A CRR American row with σ_i = .051 under dv = −.05 (σ = .001) gives a NaN cell, `n_engine_error` = 1 there and
    an `engine_errors` diagnostic, while every other cell stays finite.
- **Mixed engines.** A BS European + CRR American put book runs on the default grid; the American leg equals direct
  `dlab.price` binomial calls per cell (rel 1e-12). With a Merton row added, the book runs on a spot-only grid. An MC position's
  centre cell reproduces across runs (assert_close rtol 1e-15, same seed).
- **Scenario list.** The DO T3 set {−10, −5, −2, 0, 2, 5, 10}% × {−.03, 0, .03} is accepted.

## 4. `dlab.exposure.translate` (B3)
Sources: SPEC_black_scholes_1973 §3.4 (eq. 15), §3.6, §6.4; SPEC_black_scholes_1973_v2 §3.6, §7; catalog BS.C13,
BS.C16; ERRATA BS-08, BS-17, GP-12.
```
def delta_notional(delta, *, spot, quantity=1.0, multiplier=1.0)   # = greeks.units.delta_dollars (R1)
def elasticity(value, delta, *, spot, mask_rel=1e-12) -> tuple      # (omega, masked): S*delta/V; NaN where V < 1e-12*S or V NaN
def translate_priced(book, prices: BookPrices, *, spot, conventions=ConventionSet()) -> Translation   # any engine
def translate(book, snapshot, *, policy=PricingPolicy(), conventions=ConventionSet(), seed=DEFAULT_SEED,
              tau_source="auto") -> Translation

@dataclass(frozen=True)
class Translation:        # all (n,) arrays
    position_id, underlying_id, fund_id, structure_id
    delta_notional        # n M Delta S (currency; pricing measure)
    omega, omega_masked   # S Delta / V (dimensionless); NaN + True where masked; equity omega = 1
    beta_opt              # omega * beta_u (P label); NaN where beta missing or omega masked
    beta_adjusted_notional# n M Delta S beta_u computed DIRECTLY (P label); NaN only where beta missing
    gamma_pnl_1pct, cash_gamma_1pct, vega_per_vol_point, theta_per_day   # via greeks.units (pricing measure)
    measure, beta_measure, beta_source   # per position
    units: Mapping[str, str]; diagnostics: dict   # n_masked, n_beta_missing
    def totals(self, by=("underlying_id",)) -> dict   # net/gross; Q fields and P fields in SEPARATE dicts;
                                                      # mixed P labels within one P sum -> ValueError
```
- The primary path is model-agnostic: `translate_priced` takes any `BookPrices`. The snapshot convenience prices
  with the policy; BS at per-contract IV is a documented heuristic.
- S = 0 rows: display fields (gamma_pnl_1pct, cash_gamma_1pct, vega_per_vol_point, theta_per_day) are NaN and the
  ids go to `diagnostics["display_spot_zero"]` (`greeks.units` requires S > 0); delta_notional is 0 and Ω is
  masked.
- Package export: `dlab.exposure` does not re-export the function `translate` (it would shadow the submodule);
  callers use `dlab.exposure.translate.translate`. `translate_priced`, `Translation`, `delta_notional` and
  `elasticity` are re-exported.
- Mixed rights take one vectorized call. An American row without an American spec raises.
- `Translation` also carries per-position `vega_kind` and `vol_basis`; `totals()` applies L11 to
  `vega_per_vol_point` (it raises when a total would mix vol bases).
- Do NOT assert |Ω_put| > 1: deep-ITM puts reach |Ω| = 0.421.

**Acceptance (tests/exposure/test_translate.py; rtol 1e-12 unless stated).**
- **Book A.** delta notional [56448.49344925214, 15204.931330116591, 30000.0]. A long put has a negative delta
  notional.
- **Elasticity.** Ω_call(P1) = 8.949232487696419, Ω_put(P2) = −9.225849938560286.
- **Beta.** With β_u = 1.10:
  - β_opt 9.844155736466062 / −10.148434932416315.
  - Beta-adjusted [62093.34279417736, 16725.424463128253, 33000.0], net 111818.76725730562.
  - Identity N·V·β_opt = N·Δ·S·β_u (rtol 1e-12).
  - Label "P"; beta_source copied.
- **Hull 49/50/20wk.** Call Ω = 10.647089139322603; put Ω = −9.575037479941718.
- **BS-17 cell.** S = 90, K = 100, T = 1/365, r = .05, σ = .05 has V = 0.0 and is masked.
- **Property grid.** K = 100, S/K ∈ {0.5, 0.8, 0.9, 1.0, 1.1, 1.25, 2.0}, T ∈ {1/365, 0.1, 0.5, 1.0, 3.0},
  σ ∈ {.05, .2, .6}, q ∈ {0, .03}, r ∈ {−.01, 0, .05}; masked where V ≤ 1e-12·S. Every unmasked call has Ω > 1
  (min 1.4109) and every unmasked put has Ω < 0.
- **Gamma dollars.** gamma_pnl_1pct per position [13.747897205982195, −5.590564149623622, 0.0] (the equity row is
  0.0); cash_gamma_1pct net = 200 × net gamma_pnl_1pct (MS-11 clarification, §0.3).
- **Missing beta.** A missing β_u gives NaN beta fields, never 0.
- **Vectorization.** A scalar loop equals the vector call (rtol 1e-13). 1e5 positions translate in < 1 s best-of-3
  from arrays (bound to the §2 timing setup).
- **Labels.** A label test covers every field.

## 5. `dlab.exposure.quality` (B3)
Sources: SPEC_black_scholes_1973 §3.6, §6.4; v2 §6.2; SPEC_MERTON_1973 B16; catalog BS.C15, ME.C12 (parity only);
ERRATA ME-15, VS-18, VS-23, GP-17, ME-09, MS-28.
```
QUALITY_STATUS = ("ok", "breach", "american", "spread_unavailable", "crossed", "missing")
def parity_quality(chain: OptionChainSnapshot, *, k=1.0, floor_rel=1e-6, mask=None,
                   forward="carry") -> ParityQuality

@dataclass(frozen=True)
class ParityQuality:
    tau, K, call_mid, put_mid, residual, tol, r, q, df: np.ndarray       # per matched pair
    status: np.ndarray; breach: np.ndarray                               # str, bool
    n_pairs, n_breach, n_american, n_excluded: int; max_abs, median_abs: float
    expiry_tau, expiry_mean_residual, expiry_intercept, expiry_slope, expiry_n: np.ndarray   # OLS eps = a + b K
    forward_source: str                    # "carry" (S e^{(r-q)tau} from exogenous r, q) | "chain"
    units: Mapping[str, str]; diagnostics: dict
    measure: str = "traded"                # defaulted field last (dataclass rule)
```
- **Matched legs** must carry equal r and q (exact equality of the chain's per-row values); otherwise the pair's
  status is "missing" with `diagnostics["rq_mismatch"]` listing it.
- **Per-expiry OLS.** `expiry_intercept` and `expiry_slope` are NaN for an expiry with fewer than 2 evaluated
  strikes (`expiry_n` says how many).
- **Residual.** ε = C − P − (S e^{−qτ} − K e^{−rτ}), using exogenous per-row r and q from the chain.
  - `forward="carry"` (default) ignores `chain.F`.
  - `forward="chain"` uses `chain.forward()` and records the warning "if F is parity-implied from the same
    quotes, the check is tautological (VS-18)".
- **Tolerance.** tol = max(floor_rel·S, k·(hs_C + hs_P)) with hs = (ask − bid)/2. This is the half-width of the
  executable synthetic-forward band.
- **Status precedence**: missing (a NaN mid) > american (chain style) > crossed (bid > ask in either leg) >
  spread_unavailable (NaN bid or ask; tol = floor) > breach (|ε| > tol) > ok.
  - `breach` is True only for evaluated pairs, i.e. not missing, american or crossed.
  - American pairs never count as breaches; the dividend-adjusted bracket belongs to Phase 5.
- **Pairing** uses `chain.matched_pairs(mask, finite_only=False)` (§1.5). There is no third pairing or parity code.

**Acceptance (tests/exposure/test_quality.py).**
- **Synthetic chain.** `data.synthetic.bs_chain` (noise = 0, mids explicit or spreads that do not clip the bid),
  ≥ 2 expiries, both rights, q > 0, b ≠ r: max|ε| ≤ 1e-12·(S + K·max(τ, 1)) and n_breach = 0.
- **Model pair.** K = 110, τ = 1, S = 100, r = .05, q = .02, σ = .2: C = 5.18858175378017, P = 11.803951118183186,
  |ε| ≤ 1e-12·(S + K).
- **Wrong carry.**
  - Omitting q gives per-expiry intercept −S(1 − e^{−qτ}): −0.498752080731768 at τ = .25 and −1.9801326693244747
    at τ = 1, with slope ≈ 0.
  - r = 4% vs a true 5% gives a slope of 0.009560014651609 per unit K at τ = 1 (rtol 1e-10).
  - K = 110 gives ε = 1.0516016116770075.
- **Corruption.** +0.05 on one call mid with full spreads of 0.02 per leg (tol 0.02) flags only that pair; +0.015
  is not flagged.
- **American and data quality.** A CRR-priced American chain has all pairs "american" with n_breach = 0. NaN quotes
  are excluded and counted. The measure is "traded".

## 6. `dlab.attribution.taylor` (B4): the single Taylor engine (plan §1.5; GV.C07 folded in)
Sources: SPEC_GREEK_PNL §1.2, §3.6, §6 A4; SPEC_GREEKS_DISTRIBUTIONS §3.4, §6 A5; catalog GP.C07, GV.C07; ERRATA
GP-04, GP-07, GP-08, GP-09, GP-13, GP-16, GP-20, GP-22, GP-24, GP-25, GP-26, HP-28, GP-10/GP-15 (τ differences).
The kernel is pure array math and imports nothing from `dlab.exposure`.
```
# TAYLOR_LEVELS = ("A", "B", "B+") and GREEK_EVAL = ("t0", "avg") live in dlab.attribution._schema (lead, wave 0);
# taylor.py re-exports them. "B+" = GV.C07 extension [X], off by default (owner decision).
TRUNCATION = {"A": ..., "B": ..., "B+": ..., "avg": ...}   # label text below, stored on every result

def taylor_terms(g0: GreekVector, *, dS, dsigma, dt, dr=0.0, dq=0.0, N=1.0, level="B", greek_eval="t0",
                 g1: GreekVector | None = None, theta_tt=None, measure="Q") -> TaylorTerms
def bsm_theta_tt(S, K, T, r, sigma, q=0.0, right="call")     # d^2V/dt^2 = -dTheta/dT by central T difference,
                                                             # h = min(1e-5, T/10); NaN for T <= 0 (R1; frozen name T)
@dataclass(frozen=True)
class TaylorTerms:
    components: dict[str, np.ndarray | float]   # ordered; these and only these are summed
    total: np.ndarray | float
    info: dict[str, np.ndarray | float]         # informational, never summed (avg: "delta_convexity")
    level: str | None; greek_eval: str; truncation: str; vega_kind: str
    uses_t1_information: bool; point_in_time: bool          # point_in_time = not uses_t1_information (conventions §7)
    missing: tuple[str, ...]                    # Greeks that were None AND needed in >= 1 cell -> NaN there
    measure: str                                # validated; the caller passes the PricerSpec label
    units: Mapping[str, str]                    # every component: "currency (N applied)"; moves' units stated
```
**Components** (N applied; Greeks raw; charm and theta are d/dt per year, so the signs are +).

| level | components |
|---|---|
| A (t0) | delta NΔΔS · gamma N½ΓΔS² · vega NνΔσ · theta NΘΔt |
| B (t0) | A + rho NρΔr · epsilon NεΔq · vanna N·Vanna·ΔSΔσ · volga N½Volga·Δσ² · charm N·Charm·ΔSΔt |
| B+ (t0) | B + veta N·Veta·ΔσΔt · theta_tt N½Θ_tt·Δt² (Θ_tt required; BS policy only in P3) |
| avg | delta N½(Δ0+Δ1)ΔS · vega N½(ν0+ν1)Δσ · theta N½(Θ0+Θ1)Δt · rho N½(ρ0+ρ1)Δr · epsilon N½(ε0+ε1)Δq; NO second-order term; info `delta_convexity` = N½(Δ1−Δ0)ΔS |

- **Combinations.**
  - `greek_eval="avg"` requires `level=None` and `g1`. Any level with avg raises ValueError (GP-04 / GP-13: avg is
    exclusive with Levels A, B and B+).
  - `greek_eval="t0"` requires a level.
- **avg mode.** The result sets `uses_t1_information=True` and `point_in_time=False`: it is ex-post only and must
  never feed ex-ante exposure.
- **The `delta_convexity` label** is "gamma + ½vanna + ½charm + ½(∂Δ/∂r)ΔSΔr + ½(∂Δ/∂q)ΔSΔq (GP-25)".
- **vega_kind.** `g0.vega_kind != "sigma"` with any Δσ ≠ 0 raises ValueError (HP-28). The kernel sees only
  vega_kind; callers (scenarios, attribution) enforce the vol_basis rule (L11) before calling it.
- **Missing Greeks ("needed" = required by the level AND the component's move product is nonzero).**
  - Per cell: if a component's Greek is None and its move product (e.g. ΔSΔσ for vanna, Δq for epsilon, Δt² for
    theta_tt) is exactly 0, the component is exactly 0.0. Where the product is nonzero, the component and the
    total are NaN. A Greek that is None and needed in at least one cell is listed in `missing`.
  - A Greek that is present but NaN (an R2 Dirac cell, an engine NaN) keeps NaN·0 = NaN: it is never treated as
    "not needed".
  - Pinned by a test with an analytic binomial spec (no epsilon, vanna, volga): Level B with Δq = 0, Δσ = 0 is
    finite and lists nothing in `missing`; with Δσ ≠ 0 it is NaN and lists vanna and volga.
- **Truncation labels (GP-16), stored verbatim.**
  - A: "O(‖Δx‖²) on joint moves; O(ΔS³) for pure spot moves (Δσ=Δt=Δr=Δq=0) and under diffusive scaling
    Δt∝ΔS² with Δσ=Δr=Δq=0; O(Δt²) for pure time moves".
  - B: "O(‖(ΔS,Δσ)‖³) along (S,σ) with Δt=Δr=Δq=0; second order otherwise (omits veta·ΔσΔt, ½Θ_tt·Δt², rate and
    dividend cross terms)".
  - B+: "O(‖(ΔS,Δσ,Δt)‖³) with Δr=Δq=0 (complete second order in S, σ, t)".
  - avg: "trapezoid rule on ∫∇V·dx: O(‖Δx‖³) on joint moves of (S, σ, t, r, q)".
- **Equity rows** never enter the kernel. The caller sets delta = N·ΔS and every other component to 0.0.

**Acceptance.** Tests go in tests/attribution/test_taylor.py, test_taylor_order.py and test_taylor_golden.py. The
orders use `loglog_slope`.
- **Zero move.** ΔS = Δσ = Δr = Δq = 0, Δt > 0: under A and B only theta is nonzero; under B+ only theta and
  theta_tt are nonzero (others |x| ≤ 1e-15·scale).
- **Linearity.** short = −long; 2N gives 2×.
- **Pure-spot Level A.** Points (call, S = 100, τ = .25): (σ .2, K 100, r = q = 0), (σ .2, K 105, r .05, q 0) and
  (σ .540370243444252, K 100, r = q = 0). Up and down moves, each fitted separately (6 slopes), over
  ΔS ∈ {1, .5, .25, .125}% of S: every slope is in [2.85, 3.15] (measured 2.926–3.060; GP-24). Alternatively,
  the ratio on the 2%→1% halving is in [6, 10] (GP-09; measured 6.407–9.051).
- **Pure time** at the infographic parameters (N = 100):
  - full −7.9263742834, theta term −7.8866685508.
  - Per-unit residuals −6.5507e-3, −1.6043e-3, −3.9706e-4, −9.8772e-5 at 4, 2, 1 and 0.5 days; slope in Δt is
    2 ± 0.1.
- **Level B joint (S, σ).** Rays h·(±2% S, ±1 vol pt), Δt = Δr = Δq = 0, h ∈ {1, .5, .25, .125}, at (σ, K, τ, r, q)
  = (.2, 100, .25, 0, 0), (.2, 105, .25, .05, .02), (.3, 95, .5, .05, .02) and
  (.540370243444252, 100, .138793726912051, 0, 0); call, S = 100. Slopes are fitted per ray (16 rays).
  - Level B slope in [2.85, 3.15] on every ray (measured 2.927–3.047).
  - Level A slope ≤ 2.6 on every ray (measured 1.358–2.460).
  - **SPEC §8 Phase 1 acceptance (GP-26).** At h = .125 on all 16 rays, |res_B| < |res_A| (measured 16/16).
    Both residuals are reported (test output and the notebook) at every h. Do not assert it at larger h or with
    Δt > 0, where it fails by design (GP-26).
- **B+.** Rays h·(±2, ±.01, 5/365) with Δr = Δq = 0 at (S = K = 100, τ = .25, r = .05, q = .02, σ = .2) and
  (K = 95, τ = .5, σ = .3, r = .05, q = .02).
  - B+ slope in [2.85, 3.15] (measured 2.987–3.057).
  - Level B on the same rays has slope ≤ 2.6 (measured 2.01–2.43).
- **Diffusive Level A.** ΔS = ±2h, Δt = (ΔS/S)²/σ², Δσ = Δr = Δq = 0, at the 4 Level-B joint points above, up and
  down fitted separately (8 slopes), over h ∈ {.5, .25, .125, .0625}: every slope in [2.85, 3.15] (measured
  2.923–3.066). Do not use h from 1: the up move at (.2, 100, .25, 0, 0) then gives 2.824.
- **avg mode.** 5-factor paths at S = 100, h ∈ {1, .5, .25, .125}:
  - Paths:
    1. h·(2, .02, 5/365, .001, .0005), call, K = 100, τ = .25, r = .05, q = .02, σ = .2.
    2. h·(−2, .01, 3/365, −.001, .0005), put, K = 105, τ = .25, r = .05, q = .02, σ = .2.
    3. h·(1.5, −.015, 7/365, .0005, −.0003), call, K = 95, τ = .5, r = .05, q = .02, σ = .3.
  - avg residual slope in [2.85, 3.15] (measured 2.936, 2.991, 3.023).
  - No double counting on path 1 at h = 1: full 1.42297148, avg 1.42016105, avg + ½ΓΔS² 1.49893374. Assert
    |full − avg| < 0.1·|full − (avg + ½ΓΔS²)|.
  - Level B(t0) on path 1 has slope ≈ 2.17; assert ≤ 2.5.
  - avg combined with any level raises.
  - The Δr, Δq on these paths are too small for the GP-25 label gap to show (slope 3.25 on the window); the
    `delta_convexity` label text is asserted verbatim instead.
- **GP-11 point.** Level B with εΔq gives 0.756237 vs full 0.751987; without εΔq it would be 0.920148
  (abs 1e-6).
- **§9.6 corrected table** (GP-08/GP-22; S = K = 100, r = q = 0, call, σ = √0.292 = 0.540370243444252,
  τ = 0.075/σ = 0.138793726912051, N = 100, Δt = 1/365).
  - Rows (ΔS, Δσ) → full / A / A+vanna+volga / true B:
    - (+1, 0) → 47.0335339505 / 47.1080494399 / 47.1080494399 / 47.0686160971
    - (+1, +.01) → 61.7295027542 / 61.8955529726 / 61.9681041618 / 61.9286708191
    - (+5, +.01) → 300.6585878377 / 301.5910963124 / 301.9593975723 / 301.7622308585
    - (−10, 0) → −445.0997366269 / −449.3921558840 / −449.3921558840 / −448.9978224565
    - (−10, +.05) → −384.0103139020 / −375.4546382202 / −379.1861723148 / −378.7918388872
  - Compare at rel 1e-9 against both the hard-coded values and an in-test regeneration from `_p3_oracle`. Use the
    unrounded parameters; the rounded σ = .540, τ = .139 do not reproduce the table.
- **Infographic combined.** Raw ν = 15, Θ = −29.2 and Δσ = .01, Δt = 1/365 give a Level A total of
  58.00000000000001 (approx rel 1e-12; never ==).

## 7. `dlab.attribution.states` and `dlab.attribution.revaluation` (B5)
Sources: SPEC_GREEK_PNL §3.7, §3.8, §5.6, §6 A5–A7, §7.2 #3/#5; catalog GP.C08, GP.C09, GP.C10; ERRATA GP-11,
GP-19.
```
# FACTORS = ("t", "S", "sigma", "r", "q") and FACTOR_COMPONENT = {"t": "time", "S": "spot", "sigma": "vol",
# "r": "rate", "q": "div"} live in dlab.attribution._schema (lead, wave 0); states.py re-exports them.

@dataclass(frozen=True)
class FactorStates:                                         # all (n,) over held positions
    S0, S1, tau0, tau1, sigma0, sigma1, r0, r1, q0, q1, mark0, mark1: np.ndarray
    dt: float; tau_source: str; iv_source: str              # "snapshot" | "self_consistent"
    vol_basis: np.ndarray                                   # str (n,) per §1.7 ("" for equity)
    model_state_frozen: np.ndarray                          # bool: vol_basis != "bs_iv" (sigma0 == sigma1 by construction)
    iv_failed0, iv_failed1: np.ndarray                      # bool: the solved sigma is NaN at t0 / at t1
    iv_from_mark0, iv_from_mark1: np.ndarray                # bool: snapshot IV missing, solved from the mark (A4)
    iv_ill_posed: np.ndarray                                # bool: a solve returned code "low_vega" at t0 or t1
    iv_codes0, iv_codes1: np.ndarray                        # str reason codes ("" where not solved)
    def state(self, at_t1: np.ndarray) -> dict              # at_t1 (m, 5) bool in FACTORS order -> S,tau,sigma,r,q (m, n)
    def moves(self) -> dict                                 # dS, dsigma, dt (scalar), dr, dq

def factor_states(book, snap0, snap1, *, policy=PricingPolicy(), tau_source="expiry_at", iv="snapshot",
                  need_marks=False) -> FactorStates
def self_consistent_iv(book, snap, *, tau, policy=PricingPolicy()) -> tuple
    # (sigma (n,), failed (n,) bool, codes (n,) str); rows outside its scope get NaN, False, ""

def shapley_core(value_of_subsets: Callable[[np.ndarray], np.ndarray], factors: Sequence[str]) -> dict[str, np.ndarray]
def stepwise_core(value_of_subsets, order: Sequence[str]) -> dict[str, np.ndarray]
def full_revaluation(book, states, *, policy=PricingPolicy(), seed=DEFAULT_SEED) -> RevalResult
def stepwise_attribution(book, states, *, order=FACTORS, split_spot=False, policy=..., seed=...) -> RevalResult
def shapley_attribution(book, states, *, factors=FACTORS, policy=..., seed=...) -> RevalResult
@dataclass(frozen=True)
class RevalResult:
    components: dict[str, np.ndarray]       # (n,) currency, N applied; keys FACTOR_COMPONENT values (+ "other",
                                            #   + "spot_delta"/"spot_gamma_higher" when split_spot)
    V0, V1, full: np.ndarray                # per-unit V0, V1; full = N (V1 - V0)
    stderr: np.ndarray; measure, model_id: np.ndarray; method: str
    order_or_factors: tuple[str, ...]
    flags: np.ndarray                       # uint32 (n,) over _schema.FLAGS
    units: Mapping[str, str]; diagnostics: dict
```
- **Generic cores.** `value_of_subsets` receives the whole (2^k, k) boolean subset matrix at once (the rows of
  `itertools.product([False, True], repeat=k)`) and returns values of shape (2^k, *batch). This lets one batched
  pricing call cover every subset. k ≤ 10 for the core; the option wrappers use k ≤ 5.
  - Shapley: φ_i = Σ_{A ⊆ F∖{i}} |A|!(k−|A|−1)!/k! · [V(A∪{i}) − V(A)], where V(A) has the factors in A at t1 and
    the rest at t0.
  - Step-wise: step_j = V(o_1..o_j) − V(o_1..o_{j−1}).
- **Unlisted moving factors (GP-11).** If a factor outside `factors` or `order` moves, its joint effect is the
  component `"other"` = V1 − V(all listed at t1, unlisted at t0). It is flagged `unlisted_factor_moved`, so the
  components always telescope. The default lists all five factors, including q (2^5 = 32 pricings per position,
  batched (32, n)).
- **Split spot.** With `split_spot=True`, `spot_delta` = N·Δ(base of the spot step)·ΔS, using the Greek at that
  step's base state (e.g. (S0, σ0, τ1, r0, q0) for the default order). `spot_gamma_higher` = spot step −
  spot_delta. The order is recorded; components depend on order and the total does not.
- **Common random numbers.** Every subset and both snapshots use the same position seeds (L12, CRN). Each public
  function here resolves its seed once (`resolve_book_seed`) and passes the int base to every pricing call.
- **Engine failures** inside a subset or state give NaN for that position's affected components (§1.7) and the
  `engine_error` flag; the call never aborts.
- **Self-consistent IV.**
  `iv, info = implied_vol(mark, S, K, τ, r, q, right, return_info=True)` in one vectorized call per date, then
  `sigma = np.asarray(iv, float).reshape(n)` and `codes = np.asarray(info["code"]).reshape(n)`.
  - `at_lower_bound` is a legitimate σ = 0 (the mark sits on the forward-intrinsic bound): it takes the σ → 0
    route (§9.3) and the code is recorded.
  - `low_vega` keeps the finite σ and sets `iv_ill_posed`.
  - Any NaN (below or above the bounds, expired, NaN input, no convergence) sets `iv_failed0` / `iv_failed1` and
    keeps the reason code. It never gives 0 silently.
  - It applies only to option rows priced by a European `black_scholes` spec. Other bs_iv rows keep the snapshot
    IV and are flagged `iv_not_self_consistent`; model-parameter rows keep their model vol.
- **`factor_states`**
  - Raises when `t1 ≤ t0`.
  - With `tau_source="expiry_at"`, raises if an option lacks `expiry_at`.
  - `tau_source="roll"`: τ0 = `option.expiry`, τ1 = τ0 − Δt.
  - Missing spot raises naming the ids; missing q raises for option rows only.
  - **σ per row (L4a).** bs_iv rows read the snapshot IV at each date (or solve it, `iv="self_consistent"`).
    Model-parameter rows (Merton, Heston, declared callables) get σ0 = σ1 = the spec's vol state, so Δσ ≡ 0, and
    are marked `model_state_frozen`. Their snapshot IVs are never read, so a moving snapshot IV changes nothing and
    raises nothing. Equity rows get NaN.
  - **Missing IV (SPEC §6 A4).** With `iv="snapshot"`, a bs_iv row with no IV at t0 or t1 and a European
    `black_scholes` spec is solved from that date's mark as above and marked `iv_from_mark0/1`; a failed solve
    takes the IV-failure route (§9.3). With no mark, or a non-BS-European spec (American-engine IV inversion is
    deferred, §13), it raises naming the ids.
  - `need_marks=True` requires marks at both dates.
  - Rows with τ1 ≤ 0 are returned. The caller (§9.3) routes them before pricing, because pricing a negative τ
    raises.

**Acceptance.** Tests go in tests/attribution/test_states.py, test_revaluation.py, test_shapley.py and
test_self_consistent_iv.py. Goldens are an independent closed form, abs 1e-9 unless stated.
- **GP-11** (call, K = 95, τ0 = .5, Δt = 1/365 via `expiry_at`; S 100→101, σ .30→.31, r .05→.051, q .02→.025,
  N = 1). V0 = 11.660451871450, V1 = 12.412438913221, full = 0.751987041771.
  - Step-wise (t, S, σ, r, q): t −0.0248521486, S 0.6642149942, σ 0.2528819710, r 0.0274072587, q −0.1676650335.
  - Shapley k = 5: t −0.0247720098, S 0.6603641248, σ 0.2547530753, r 0.0270879288, q −0.1654460774.
  - Factors (t, S, σ, r) without q add `other` = −0.1676650335 (stepwise last-step form) and still telescope.
    Without it they would sum to 0.919652.
- **Telescoping / efficiency (GP-19).** |Σ components − full| ≤ 1e-12·max(|V0|, |V1|)·|N| per position, on:
  - the GP-11 point;
  - the four-leg structure. Legs (qty × 100): +C K100, −C K110, −P K95, +P K85. Moves: S 100→100.3,
    σ .18→.181, τ 1→1−1/365, r .04→.0401, q .013→.0131. Leg ΔV (N applied): +20.152, −14.106, +6.007, −2.085;
    net +9.968 on a book value of 150.31; net delta 37.706 units. It is NOT hedged. The measured per-position
    error is 0.0.
  - **Structure level, net P&L ≈ 0 (the GP-19 failure mode).** The same four legs plus E shares with
    E = −(Σ_legs N·ΔV)/ΔS computed in-test from `_p3_oracle` (≈ −33.228 shares), so the structure's net actual is
    0 to rounding. Assert |Σ_rows components − Σ_rows full| ≤ 1e-12·Σ|N·V| over the structure; a tolerance
    relative to the net P&L would be ill-posed here.
- **Order.** Permuting the order changes components but not the total. Shapley equals the mean over all 120
  step-wise orders (|diff| ≤ 1e-12·max|V|; measured 1.1e-16).
- **Null factor.** A factor that does not move has |φ| ≤ 1e-15·max|V| (measured 0).
- **Symmetry.** On a synthetic V = x1·x2 with equal moves, φ1 = φ2 (core test).
- **Leading-order agreement with Taylor.** (S, σ) moves h·(2, .01) with t, r, q null, k = 5, at (K = 100, τ = .25,
  r = q = 0, σ = .2) and (K = 95, τ = .5, r = .05, q = .02, σ = .3):
  - φ_S − (ΔΔS + ½ΓΔS² + ½VannaΔSΔσ): slope in [2.85, 3.15] (measured 3.017, 2.992).
  - φ_σ − (νΔσ + ½VolgaΔσ² + ½VannaΔSΔσ): slope in [2.85, 3.15] (measured 2.972, 2.967).
  - φ_S − ΔΔS: slope in [1.85, 2.15] (measured 1.985).
- **Self-consistent IV.** 2000 seeded random European calls and puts, K/S ∈ e^{±0.3}, τ ∈ [5 d, 2 y],
  σ ∈ [.08, .6], 1-day moves, marks from the oracle.
  - |ΔV_model − ΔV_marks| ≤ 1e-10·S·|N| absolute (measured 6.0e-16·S). Never relative: |ΔV| reaches 2.4e-29.
  - A mark below intrinsic sets iv_failed1 (or 0) and the reason code; it is never 0.
  - A mark exactly on the lower bound gives σ = 0 with code `at_lower_bound` and no failure flag.
  - A one-element book returns shape (1,) σ and codes (the float collapse of `implied_vol` is undone).
- **Missing IV from mark (A4).** A BS European row with no IV at t1 but a mark: σ1 equals the oracle IV of the mark
  (rel 1e-10) and `iv_from_mark1` is set. Without a mark it raises naming the id. A CRR American row with no IV
  raises.
- **Model-parameter rows.** A Heston row and a Merton row whose snapshot IVs differ between t0 and t1 do not raise:
  σ0 = σ1 = the spec's vol state, the Shapley and step-wise `vol` components are exactly 0.0, and
  `model_state_frozen` is set.
- **Seeds.** `shapley_attribution(seed=None)` and `(seed=Generator)` on an MC row telescope to 1e-12·max|V|·|N|
  and record one base.
- **Shapes.** A one-position book returns (1,) arrays.

## 8. `dlab.attribution.variance` (B4)
Sources: SPEC_GREEK_PNL §3.5, §3.8 (gamma–theta), §6 A8; SPEC_GREEKS_DISTRIBUTIONS §3.4, §3.5.1; catalog GP.C11;
plan §3 attribution.variance; conventions §7; ERRATA GP-03, GV-14.
```
def gamma_theta(*, gamma, theta, delta, value, S0, sigma0, dS, dt, r, q, N=1.0, value1=None,
                measure="Q") -> GammaTheta   # R1 arrays
@dataclass(frozen=True)
class GammaTheta:
    realized_sq_return   # (dS/S0)^2 (dimensionless)
    implied_var          # sigma0^2 dt
    gamma_pnl, theta_pnl # N 1/2 Gamma dS^2, N Theta dt (currency)
    gamma_theta_net      # N 1/2 Gamma S0^2 [(dS/S0)^2 - sigma0^2 dt]
    carry                # N (r V0 - b S0 Delta0) dt, b = r - q
    hedged_pnl           # GV.C07 one-period delta-hedged explain (None unless value1 is given):
                         #   N[(V1 - V0) - Delta0 dS] - N(V0 - Delta0 S0)(e^{r dt} - 1) - N Delta0 S0 (e^{q dt} - 1)
    label: str           # "option-only decomposition (GP-03); for a self-financed delta-hedged book the carry
                         #  term is offset exactly by hedge financing (cash at r, short stock pays q)"
    measure: str; units: Mapping[str, str]
def hedged_pnl_ledger(paths: GBMPaths, *, K, T, r, q, sigma_implied, right="call", N=1.0, cost_rate=0.0,
                      discount="fv") -> LedgerResult
@dataclass(frozen=True)
class LedgerResult:
    pnl, accumulator, difference: np.ndarray   # (n_paths,)
    mean, stderr: dict                          # for pnl / accumulator / difference
    discount: str; measure: str                 # paths.measure ("P" or "P-forecast:..."); Greeks "Q" (stated)
    flags: tuple[str, ...]                      # e.g. "transaction_costs_zero"
    units: Mapping[str, str]
    diagnostics: dict                           # seed (from paths.diagnostics), mu, sigma_realized, n_steps
```
- **Identity.** gamma_pnl + theta_pnl = gamma_theta_net + carry holds when Θ = rV − bSΔ − ½σ²S²Γ (BS PDE).
- **Hedged explain (GV.C07, [X]).** With `value1` = V1, `hedged_pnl` − gamma_theta_net is third order under
  diffusive scaling: hedged_pnl ≈ gamma_pnl + theta_pnl − carry = gamma_theta_net.
- **Ledger (point-in-time).** Rebalance at every path step t_i using only S_i; Δ_i and Γ_I are BS at σ_I.
  - Start: cash_0 = −N·V_0 + N·Δ_0·S_0 − cost_rate·|N|·|Δ_0|·S_0.
  - Each step i:
    - cash ← cash·e^{rΔt} − N·Δ_i·S_i·(e^{qΔt} − 1). The second term is dividends owed on the short hedge
      (left point).
    - Then, if i + 1 < n: cash ← cash + N(Δ_{i+1} − Δ_i)S_{i+1} − cost_rate·|N|·|Δ_{i+1} − Δ_i|·S_{i+1}.
  - End: PnL_T = N·V_T − N·Δ_{n−1}·S_n + cash_n − cost_rate·|N|·|Δ_{n−1}|·S_n. V_T = payoff if T equals the last
    time, else BS at the remaining τ; T < last time raises.
  - Costs are always a charge (|N|): a short option position pays costs too.
  - `discount="pv"` multiplies by e^{−rT}.
- **Accumulator (GV-14).** Σ_i e^{r(T_end − t_{i+1})}·½·N·Γ_I(S_i, T − t_i)·S_i²·[(ΔS_i/S_i)² − σ_I²Δt]. The
  physical drift μ is explicit in the paths, never defaulted.
- **Tests** take `gbm_paths(..., seed=independent_seeds(k)[j])` and pass a fresh Generator per cell.

**Acceptance.** Tests go in tests/attribution/test_variance.py and test_variance_mc.py. Mark a test slow only if
it exceeds 5 s.
- **GP-03** (call, S0 = 100, K = 95, τ = .5, r = .05, q = .02, σ = .25, ΔS = 1.7, Δt = 1/365).
  - V0 = 10.392429683992, Δ0 = 0.671710306722, Γ0 = 0.020068367113, Θ0 = −7.766874158757/yr.
  - Gamma P&L 0.028998790478; theta P&L −0.021279107284; realized leg 0.028998790478; implied leg 0.017181821158;
    carry −0.004097286126; both sides 0.007719683194.
  - The identity holds to rel 1e-12 of max(|lhs|, |rhs|) (measured 1.24e-15).
  - With r = q = 0 (S = K = 100, τ = .25, σ = .2) the carry is 0 (|carry| ≤ 1e-15) and the identity holds to
    rel 1e-12.
  - Cross-check (SPEC "gamma + theta from A4 equals the γ–θ formula"): at the GP-03 point, gamma_pnl and theta_pnl
    equal the gamma and theta components of `taylor_terms(level="A")` with the same Greeks and moves (rel 1e-14).
- **Hedged explain.** Points (call, S = 100) (σ .2, K 100, τ .25, r .05, q .02), (σ .3, K 95, τ .5, r .05,
  q .02) and (σ .2, K 105, τ .25, r = q = 0); ΔS = ±2h, Δt = (ΔS/S)²/σ², h ∈ {.5, .25, .125, .0625}, up and down
  fitted separately: the slope of hedged_pnl − (gamma_pnl + theta_pnl − carry) is in [2.85, 3.15] (measured
  2.959–3.039).
- **Costs.** A short N with cost_rate > 0 has a lower ledger P&L than with cost_rate = 0 on every path.
- **Pathwise convergence.** S0 = K = 100, T = .5, r = .05, q = .02, σ_I = .2; cells (μ, σ_R) ∈ {(.08, .2),
  (.08, .25), (0, .15)}; 4000 paths; n_steps ∈ {25, 50, 100, 200, 400}.
  - RMS(ledger − accumulator) is strictly decreasing.
  - The loglog slope against Δt is ≥ 0.6 (measured 0.73–0.77). It is below 1 because of the near-expiry gamma
    singularity; state this in the docstring.
- **Mean agreement.** Same cells, n_steps = 400, 4000 paths, paired difference: `assert_mc_within(mean(diff),
  se(diff), 0, n_tests=3, abs_floor=2e-5·S0)` (measured |z| ≤ 1.12). The floor is the documented O(Δt)
  discretization bias allowance.
- **σ_R = σ_I.** μ = .08, σ_R = σ_I = .2, n_steps = 252, 20000 paths: mean ledger P&L within
  `assert_mc_within(..., truth=0, abs_floor=2e-5·S0)` (design run: z = −0.35, 1.2 s; builders re-report).
- **Inputs.** `paths.measure` must start with "P", else ValueError. Costs default to 0 and are flagged.

## 9. Attribution result, orchestration, events, diagnostics (B6) + A11 diagnostic (B4)
Sources: SPEC_GREEK_PNL §1.3, §3.6 (residual), §5.2 (AttributionInput / AttributionResult), §6 A4 edge cases, §7.2
#3–#9, §8 Phase 3 (events, fund totals), §10.6; catalog GP.C07, GP.C14, GP.C16, GP.C17, GP.C20 (events part); plan §7;
ERRATA GP-03, GP-04, GP-11, GP-14, GP-16, GP-19, GP-26, GP-27, HP-28.

### 9.1 `dlab.attribution._schema` (lead, wave 0) and `dlab.attribution.result` (B6)
`_schema.py` holds every shared constant, so states, revaluation, result and events import it and none of them
imports another at module level (this breaks the B5↔B6 cycle). It contains ROLES, COMPONENTS, FLAGS,
`flag_bit(name) -> int`, `flags_of(*names) -> np.uint32`, `has_flag(flags, name) -> bool ndarray`, FACTORS,
FACTOR_COMPONENT, TAYLOR_LEVELS and GREEK_EVAL. `result.py`, `states.py` and `taylor.py` re-export what they use.
`_schema.py` imports only numpy. `test_p3_imports.py` imports it first in a fresh subprocess.
```
TAYLOR_LEVELS = ("A", "B", "B+"); GREEK_EVAL = ("t0", "avg")
FACTORS = ("t", "S", "sigma", "r", "q")
FACTOR_COMPONENT = {"t": "time", "S": "spot", "sigma": "vol", "r": "rate", "q": "div"}
ROLES = ("explain", "residual", "actual", "info", "event", "cash")
COMPONENTS = {"explain": ("delta","gamma","vega","theta","rho","epsilon","vanna","volga","charm","veta","theta_tt",
                          "time","spot","vol","rate","div","other","spot_delta","spot_gamma_higher"),
              "residual": ("residual",), "actual": ("actual",),
              "info": ("delta_convexity","gamma_theta_net","carry","mark_model_gap","model_revaluation"),
              "event": ("new_trade","closed_trade","intraperiod_trading","fees","expiry"),
              "cash": ("financing","dividend")}
FLAGS = ("short_dated","iv_failed","expired_in_period","missing_settlement","greek_missing","dirac_cell",
         "financing_not_supplied","dividends_not_supplied","unlisted_factor_moved","uses_t1_information",
         "iv_not_self_consistent","monte_carlo","marks_fallback",
         "engine_error","iv_from_mark","iv_ill_posed","model_state_frozen")   # bit i = 1 << i (17 of 32 used)
```
`result.py` (B6):
```
@dataclass(frozen=True)
class AttributionConfig:
    method: str = "taylor"                 # taylor | stepwise | shapley | full
    level: str | None = "auto"             # A | B | B+ ; resolved: taylor+t0 -> "B"; otherwise None
    greek_eval: str | None = "auto"        # t0 | avg ; resolved: taylor -> "t0" (or "avg" when level=None); else None
    vol_move: str = "sticky_strike"        # anything else -> ValueError ("sticky-delta / surface-consistent: P7")
    actual_source: str = "model"           # model | marks
    step_order: tuple[str, ...] = FACTORS
    factors: tuple[str, ...] = FACTORS
    split_spot: bool = False               # stepwise only
    iv: str = "snapshot"                   # snapshot | self_consistent
    tau_source: str = "expiry_at"          # expiry_at | roll
    cross_check: str | tuple[str, ...] = "auto"   # extra methods for held positions (plan §7); "auto" -> ("shapley",)
                                                  #   for taylor, () otherwise; () to skip
    gamma_theta: bool = False              # add info rows gamma_theta_net, carry (§8)
    short_dated_tau: float | None = None   # None -> max(1/8760, 2*dt) years (lead default; owner decision)

@dataclass(frozen=True)
class AttributionResult:                   # long format; every row array has shape (R,)
    position_id, instrument_id, underlying_id, fund_id, structure_id: np.ndarray
    method, role, component, measure, model_id, link_id: np.ndarray        # str ("" for no link)
    value: np.ndarray                      # float64, currency
    flags: np.ndarray                      # uint32 bitmask over FLAGS
    period_start, period_end: np.datetime64; dt: float
    day_count: str                         # "ACT/365F" (L1)
    tau_source: str                        # "expiry_at" | "roll"
    point_in_time: bool                    # False when any avg-mode block used t1 Greeks (conventions §7)
    config: AttributionConfig; truncation: str | None; units: Mapping[str, str]; diagnostics: dict
    def columns(self) -> dict[str, np.ndarray]   # rows + per-row expansions of period_start/end, level, greek_eval,
                                                 #   vol_move, actual_source, day_count, tau_source (io/pandas input)
    def select(self, **eq_filters) -> "AttributionResult"
    def has_flag(self, name) -> np.ndarray; def flag_names(self, i) -> tuple[str, ...]
    def pivot(self, index=("position_id",), *, method=None, roles=("explain","residual","actual")) -> Pivot
    def totals(self, by=("fund_id",), *, method=None, roles=("explain","residual","actual","event","cash")) -> Pivot
@dataclass(frozen=True)
class Pivot:  index_keys: tuple; index_labels: np.ndarray; columns: tuple[str, ...]; values: np.ndarray  # NaN = absent
```
- **Config resolution.**
  - taylor: (A | B | B+, t0) or (None, avg). Level B with avg raises (GP-04).
  - Non-taylor methods need level and greek_eval to be "auto" or None (stored as None); anything else raises.
  - `step_order` and `factors` must be unique names from FACTORS.
  - `split_spot` requires stepwise.
  - `cross_check`: "auto", or a tuple ⊂ {stepwise, shapley, full} that excludes `method`. So
    `AttributionConfig(method="shapley")` is valid by default.
  - `B+` requires a BS European policy for every option row.
- **Row measures (§0.4).**
  - Explain and residual rows carry the position's pricing measure ("traded" for equity).
  - The actual row is "traded" for marks and the pricing measure for model.
  - Event rows are "traded" with marks and the pricing measure with model.
  - Cash rows are "traded".
  - Every label is validated. P never appears.
- **Primary method.** `method=None` in pivot or totals means `config.method`. Event and cash rows carry
  `config.method`. Cross-check rows exist only for held positions; each method block repeats explain + residual +
  actual. Totals never mix methods.

### 9.2 `dlab.attribution.report.attribute`
```
def attribute(book0, snap0, snap1, *, config=AttributionConfig(), policy=PricingPolicy(), book1=None,
              trades=(), settlement=None, fund_cash=None, dividends=None, seed=DEFAULT_SEED,
              check_as_of=True) -> AttributionResult
```
- **Inputs.**
  - `book0` holds positions at t0 = `snap0.as_of`; `book1` holds positions at t1. With `check_as_of=True`, each
    `as_of` must equal its snapshot's.
  - `book1=None` means "no position changes": book1 = book0 minus expiries, with each option's `expiry` rolled to
    τ1 (so the §9.4 identity check passes under either tau_source), and a non-empty `trades` raises.
  - `seed` is resolved once (L12) and the int base is used by every pricing call of the run (t0, t1, subsets,
    cross-checks, Greeks); `diagnostics["seed"]` records it.
  - `settlement`: {underlying_id: S_settle}.
  - `fund_cash`: {fund_id: cash balance at t0 (currency)}.
  - `dividends`: {position_id: cash received (currency) on the held quantity}.
- **Flow.**
  1. Δt = `snap0.dt_to(snap1)`.
  2. Split each position_id into held, closed, opened and expired quantities (§9.4).
  3. `factor_states` on the held sub-book.
  4. Compute the primary method components plus `cross_check` methods:
     - taylor: Greeks from `price_positions(order=2, or 1 for A/avg)` at t0 (and at t1 for avg);
     - revaluation methods: §7.
  5. actual:
     - "model": `full_revaluation`;
     - "marks": N(mark1 − mark0), with equity marks = spot.
  6. residual = actual − Σ explain. For revaluation methods with a model actual it is |residual| ≤
     1e-12·max|V|·|N|; it is reported and never forced to 0.
  7. Events, cash and info rows (§9.3, §9.4).
- **Equity held rows**: delta = E·ΔS, every other explain component 0.0, residual = actual − E·ΔS.
- **Model-parameter rows** (vol_basis ≠ "bs_iv"): Δσ ≡ 0 (L4a), so their vega-family Taylor terms and revaluation
  `vol` component are exactly 0.0. Every row of such a position carries `model_state_frozen`: any change in the
  model's own parameters between t0 and t1 is not modelled (recalibration → P7). With `actual_source="marks"` it
  shows up in the residual.
- **Gamma–theta info rows** (`gamma_theta=True`) use §8 with held-option Greeks at t0. Realized and implied
  variance arrays go to `diagnostics["gamma_theta"]` because rows are currency only.

### 9.3 Edge-case routing (one test each in tests/attribution/test_routing.py; no route returns a plausible-looking number silently)

| case | detection | route / value | flag |
|---|---|---|---|
| expired in period | τ1 ≤ 0 for a book0 option | excluded from Taylor and revaluation; event row `expiry` = N_exp[payoff(S_settle) − V0], N_exp = (n0 − n_c)·M (= N0 without closing trades; see the S_settle note below) | expired_in_period |
| missing settlement | expiry before t1, no `settlement[u]` | `expiry` value NaN plus a diagnostic (never S1) | missing_settlement |
| short-dated | τ0 < `short_dated_tau` (default max(1/8760, 2Δt)) | Taylor reported; `model_revaluation` info row always present (with marks actual) | short_dated |
| IV failure at t0 | solved σ0 NaN (self-consistent, or from mark under A4) | every Taylor and revaluation component NaN (all t0 Greeks need σ0); actual taken from marks (the spec's "revaluation-only" fallback: mark-to-mark actual, no explain); residual NaN | iv_failed, marks_fallback |
| IV failure at t1 only | solved σ1 NaN, σ0 finite | Taylor: vega, vanna, volga and veta terms NaN (they need Δσ); delta, gamma, theta, charm, rho, epsilon terms finite; every revaluation component NaN; actual from marks | iv_failed, marks_fallback |
| IV from mark (A4) | snapshot IV missing, BS European spec, mark present | σ solved from the mark; normal path | iv_from_mark |
| ill-posed IV | solve code `low_vega` | normal path with the finite σ | iv_ill_posed |
| σ → 0 | σ ≤ 1e-12, τ > 0 (incl. code `at_lower_bound`) | normal path; Phase-2 forward-moneyness limits (finite θ, ρ); PDE holds (GP-14) | — |
| Dirac cell | `BookPrices.flags["dirac_cell"]` (§1.7: NaN Greek, finite V and inputs, τ or σ ≤ 1e-12) | that term NaN, residual NaN | dirac_cell |
| engine failure | `BookPrices.flags["engine_error"]` | affected components (and the model actual) NaN; actual from marks when present | engine_error (+ marks_fallback) |
| Greek not computed | `greeks="analytic"` engine lacks a field that is needed (§6 rule) | component NaN | greek_missing |
| model-parameter vol | vol_basis ≠ "bs_iv" | Δσ ≡ 0; vol terms 0.0 | model_state_frozen |
| vol_basis ≠ bs_iv and Δσ ≠ 0 | cannot arise in attribution (Δσ ≡ 0); in Taylor kernels called directly, vega_kind ≠ sigma with Δσ ≠ 0 | ValueError (HP-28) | — |
| expiring option closed intraday | τ1 ≤ 0 and closing trades in (t0, min(t1, expiry_at)] | traded quantity n_c → `closed_trade` n_c·M·(P_c − V0); the remainder n0 − n_c → `expiry` (n0 − n_c)·M·[payoff − V0] | expired_in_period |
| stochastic engine | MC spec | values carry SE in diagnostics | monte_carlo |
| expiring position with opening or sign-flipping trades, trades after its expiry instant, trades under `tau_source="roll"` (no instant to check), or nonzero book1 quantity; a book0 option with τ0 ≤ 0; trades outside (t0, t1]; trade kinds other than "trade"; unreconciled trades; t1 ≤ t0; missing spot, q, bs_iv IV (when A4 cannot apply) or a needed mark | | ValueError naming ids | — |

S_settle in the expiry row is S1 when the expiry instant equals t1 (exact datetime64 equality, or |τ1| ≤ 1e-12 with
`tau_source="roll"`). Otherwise it is `settlement[u]`. V0 is the t0 value, taken from model or marks per
`actual_source`.

### 9.4 Events and cash (`dlab.attribution.events`; IMPLEMENTATION_PLAN §7)
For each position_id: n0 = its book0 quantity (0 when absent from book0) and n1 = its book1 quantity (0 when
absent from book1). n_held = sign(n0)·min(|n0|, |n1|) if sign(n0) = sign(n1) ≠ 0, else 0. Then n_c = n0 − n_held
(closed) and n_o = n1 − n_held (opened). For an expiring option (§9.3) n1 = 0 and n_c is the traded closing
quantity; the rest expires.

**Reconciliation.**
- Σ trade quantity = n1 − n0 (for an expiring option: = −n_c), and every trade time t must satisfy t0 < t ≤ t1.
  Otherwise ValueError ("trades do not reconcile book0 → book1 for <id>").
- P_c = the VWAP of trades whose sign is opposite to n0, defined only when n_c ≠ 0; P_o = the VWAP of trades with
  the sign of n1, defined only when n_o ≠ 0. A term n·M·P whose quantity is 0 is exactly 0.0 and never evaluates
  P (an empty VWAP is 0/0 = NaN, and NaN·0 = NaN would poison the identity).
- **Contract identity.** A position_id present in both books must map to the same contract. Compare
  instrument_id, kind, right, style, strike, multiplier and underlying_id exactly, and `expiry_at` by exact
  datetime64 equality (both NaT counts as equal). Raw `expiry` floats are never compared across dates: each book
  holds τ at its own as_of, or NaN when expiry_at is set.
  - With `tau_source="expiry_at"`: expiry_at must be set and equal in both books.
  - With `tau_source="roll"`: both expiry values must be finite and satisfy |expiry1 − (expiry0 − Δt)| ≤ 1e-12.
  - Any mismatch raises ValueError naming the position_id and the differing field.
- Worked checks:
  - Sell 4 of a long 10 at P: n_c = 4, closed_trade = 4M(P − V0), intraperiod_trading = 0.
  - Long 10 → 10 with buy 5 @ P_a and sell 5 @ P_b: intraperiod_trading = 5M(P_b − P_a).
  - Open from flat (n0 = 0 → n1 = 5, buy 5 @ P): new_trade = 5M(V1 − P); closed_trade and intraperiod_trading are
    exactly 0.0.
  - Flat → flat round trip (buy 3 @ P_a, sell 3 @ P_b): intraperiod_trading = 3M(P_b − P_a); closed_trade =
    new_trade = 0.0.

**Rows** (M = multiplier; V from model or marks per `actual_source`):

| component | value |
|---|---|
| closed_trade | n_c·M·(P_c − V0) |
| new_trade | n_o·M·(V1 − P_o) |
| intraperiod_trading | C_trades − n_c·M·P_c + n_o·M·P_o + Σ fees, where C_trades = −Σ q_k·M·P_k − Σ fees (round trips inside the period; 0 when every trade only closes or only opens) |
| fees | −Σ fees |
| expiry | §9.3 |
| financing (per fund) | cash0_f·(e^{r0·Δt} − 1); position_id "<cash>", instrument_id "<cash>", underlying_id "<cash>", structure_id "<unstructured>" |
| dividend (per position) | `dividends[position_id]` |

- **Missing cash inputs.**
  - `fund_cash` None: financing value 0.0, flagged `financing_not_supplied` (the L10 exception).
  - `dividends` None while equity rows exist: no dividend rows, flag `dividends_not_supplied` on the equity actual
    rows.
- **Rolls** are a closed_trade row and a new_trade row sharing `link_id` from TradeRow.
- **Identity (asserted).** ΔNAV = Σ_book1 N·V1 − Σ_book0 N·V0 + C_trades + Σ N_exp·payoff + financing +
  dividends, with N_exp = (n0 − n_c)·M the expiring quantity. It equals Σ actual(held) + Σ event + Σ cash.

### 9.5 Diagnostics (`report.py`)
```
@dataclass(frozen=True)
class ExplainThresholds:                     # NO defaults: the owner sets production thresholds
    abs_floor: float; rel: float; label: str = "owner-set"
    @classmethod
    def provisional(cls, abs_floor) -> "ExplainThresholds"   # rel=0.05, label "provisional (SPEC §7.2 proposal;
                                                             #   calibration on history is deferred)"
def explain_diagnostics(result, thresholds, *, method=None) -> ExplainDiagnostics
```
- **Per held position**: actual, explained = Σ explain, residual, ratio = explained/actual (NaN where |actual| ≤
  abs_floor), and outlier = |ε| > max(abs_floor, rel·|actual|).
- **Summary**: n, n_outliers, mean, sd, max|ε|, Σε, and Σ|ε|/Σ|actual|, computed over rows with finite residual
  and actual (explicit mask; the L10 nan-function ban covers aggregation sums only), with `n_missing` reported.
- **Cross-check statistics** (`diagnostics["cross_check"]`): max|Taylor total − Shapley total| per position and in
  total.

### 9.6 A11 parameter inference diagnostic (`dlab.attribution.infographic`; B4)
```
def infer_bs_parameters(display: DisplayGreeks, *, rel_tol=0.05, delta_tol=0.01) -> ParameterInference
# ParameterInference carries measure="Q", a note "inferred BS (display input)" and units for every field (§0.4).
```
- **Inputs.** Per-option display Greeks with quantity = multiplier = 1. Keys gamma_units, vega and theta are
  required; delta_units is optional. Raw values come via `greeks.units.from_display`, the only scaling path.
- **Premises, stated on the result:** S = K = display.spot and r = q = 0.
- **Closed form (GP-05).** σ = √(−2Θ_raw/(S²Γ)), τ = ν_raw/(S²σΓ).
- **Joint solve (GP-06).** x = σ√τ solves φ(x/2)/x = SΓ by brentq; the root is unique because the left side
  decreases strictly. Then y = ν/(S²Γ), σ = x²/y, τ = y²/x².
- **Report.**
  - Both (σ, τ) pairs.
  - Implied delta N(σ√τ/2) for both, against the quoted delta.
  - Theta per calendar day and per trading day at the joint parameters, via `to_display` with time_basis 365 and
    252.
  - Step-1 σ and τ under the 365 and 252 display bases.
  - The flags:
    - `sigma_tau_consistent` = both relative gaps ≤ rel_tol;
    - `theta_basis` ∈ {"calendar", "trading", "neither"} (within 10%);
    - `delta_consistent` = |Δ_implied − Δ_quoted| ≤ delta_tol.
  - The note "Δ = 0.5 at the money needs r = −σ²/2 with q = 0; via q it gives e^{−qτ}/2 ≈ 0.490 (GP-23)".
- It is a diagnostic only and never produces production Greeks.

**Acceptance (tests/attribution/test_parameter_inference.py).**
- **Infographic input.**
  - Closed form: σ = 0.540370243444252, τ = 0.138793726912051 (rel 1e-12).
  - Joint: σ = 0.525317, τ = 0.142771 (rel 1e-5); implied Δ 0.53953; θ −0.075605 per calendar day and −0.109507
    per trading day (rel 1e-4).
  - 252 basis: σ = 0.448999, τ = 0.167038.
  - Flags: `sigma_tau_consistent` True, `theta_basis` "calendar", `delta_consistent` False (the known §4.7
    inconsistency).
- **Wrong units.** vega 15 read as per vol point (`values["vega"]=15`) is flagged `sigma_tau_consistent=False`.
  `ConventionSet(time_basis=252)` with theta −0.08 is also flagged.

### 9.7 Acceptance for §9.1–9.5 (tests/attribution/test_result.py, test_attribute.py, test_events.py, test_diagnostics.py, test_attribution_e2e.py)
- **Config.** Every invalid combination raises. `AttributionConfig(method="shapley")` is valid (cross_check
  "auto" → ()). The result echoes method, level, greek_eval, vol_move, actual_source, step_order, factors,
  model_ids, measures, day_count "ACT/365F" and tau_source, and `columns()` expands them per row.
- **Additivity.**
  - Per position: |Σ explain + residual − actual| ≤ 1e-12·max(|V0|, |V1|)·|N|.
  - Fund totals − Σ rows within 1e-12·Σ|rows| for every component (fsum reference).
  - Pivot round-trip: pivoted cells map back to the rows.
- **Equity exactness.** Taylor = revaluation = E·ΔS, residual |·| ≤ 1e-12·|E|·S.
- **Events.** A synthetic book with one open, one close, one roll (linked) and one expiry at t1, with marks from
  the oracle and `actual_source="marks"`: the §9.4 identity holds (rel 1e-12 of Σ|terms|). Every bucket row is
  labelled.
  - The identity also holds, long and short, for: open from flat, full close to flat, partial reduce, add, flip,
    a flat → flat intraperiod round trip, and an expiring option partly closed intraday on its expiry day.
    Each of these has finite event rows (no NaN from empty VWAPs).
- **Contract identity.** The same contract in both books with `expiry_at` set and expiry = τ0 / τ1 (and also
  NaN / NaN) reconciles; a different `expiry_at`, strike or multiplier raises naming the field. Under
  `tau_source="roll"`, expiry1 = expiry0 − Δt reconciles and a stale expiry1 = expiry0 raises.
- **Cash flags.** Without `fund_cash`, the financing row is 0.0 and flagged.
- **Labels.** Every row has a valid measure, and every result type in §0.4 (TaylorTerms, GammaTheta,
  ParameterInference, InfographicTable, SignTable, ValueCurve, Waterfall, GridResult, Translation,
  ParityQuality, RevalResult, AttributionResult, Exposure) carries a valid measure label and units.
- **Deterministic rerun (SPEC §8 Phase 3 "reproducible from stored inputs").** Two identical `attribute` calls on
  a book with an MC row give identical rows (assert_close rtol 1e-15 on values; equal strings and flags). A call
  with `seed=None` replayed with `seed=result.diagnostics["seed"]` gives the same rows. `columns()` round-trips:
  rebuilding the rows from it gives the same values.
- **Model-parameter rows.** A Heston row whose snapshot IVs move between t0 and t1 attributes without raising,
  with vol components 0.0 and `model_state_frozen` on every row of that position.
- **Diagnostics** on a synthetic book with planted residuals give the expected outlier set.
  `ExplainThresholds()` without arguments raises TypeError.
- **End to end** (test_attribution_e2e.py): the four-leg structure plus 100 shares with the default config,
  t0 = Thu 2026-11-19T21:00Z → t1 = Fri 2026-11-20T21:00Z (Δt = 1/365). Taylor B plus Shapley cross-check;
  Shapley telescopes; Taylor residual is small relative to the actual for 1-day moves (report the value, assert
  |res| ≤ 1e-2·Σ|explain|); structure total = leg sum. The near-zero-net structure of §7 also runs end to end with
  the structure-level efficiency assertion.
- **Performance.** Report the timings of Taylor B on 1e5 BS positions, Shapley k = 5 on 1e4 BS positions and the
  grid on 1e4 × 1e3; nothing asserted. The full-book target is the owner's call.

## 10. Infographic fixture and reproduction (B4)
Sources: SPEC_GREEK_PNL §4.1, §4.2 (F-1..F-5), §6 A10, §9.4, §9.6; catalog GP.C15; plan §4 P3, §8; ERRATA GP-05,
GP-06, GP-07, GP-08, GP-20, GP-22, GV-09.

- **`data/fixtures/greek_pnl_infographic.json`** (repo root, not packaged) holds the printed values verbatim:
  ```
  {"id": "greek_pnl_infographic_F1",
   "source": "SPEC_GREEK_PNL_ATTRIBUTION.md §4.1 Figure F1 (OBSERVED, verbatim)",
   "position": "Long 100 Call Options", "quantity": 100, "right": "call", "strike": 100, "spot": 100,
   "delta": 0.50, "gamma": 0.02, "vega": 0.15, "theta": -0.08, "footnote": "(Greeks are per option)",
   "not_printed": ["time to expiry", "implied volatility", "interest rate", "dividend yield",
                   "contract multiplier", "units of vega and theta"],
   "reading": {"multiplier": 1, "vega": "per vol point (F-2)", "theta": "per calendar day (F-3; GP-05, GP-06)",
               "tag": "INFERRED"}}
  ```
- **`dlab.attribution.infographic`**
  - `INFOGRAPHIC_F1` is a read-only package mirror of the printed fields. A test asserts it equals the JSON:
    strings ==, numbers with assert_close rtol 1e-15, skipped when the repo root is absent.
  - `INFERRED_SIGMA` = √(−2Θ_raw/(S²Γ)) and `INFERRED_TAU` = ν_raw/(S²σΓ) are computed from the fixture through
    `from_display`, never typed in.
- **`reproduce_infographic(conventions=ConventionSet()) -> InfographicTable`.**
  - Rows are (key, label, value, expected, tag ∈ {OBSERVED, INFERRED, PROPOSED}, unit, formula) with `.get(key)`.
  - Route: printed per-option display values → `DisplayGreeks(..., quantity=1, multiplier=1, conventions)` →
    `from_display` (raw ν 15, Θ −29.2/yr) → portfolio display via `to_display(quantity=100, multiplier=1)` → P&L
    rows via `taylor_terms` Level A (raw route).
  - The display route (vega $/vp × 1 vp + theta $/day × 1 day) is reported as a separate row.
  - Keys and expected values:

| key | expected | tag |
|---|---|---|
| portfolio_delta | 50 | OBSERVED |
| pnl_delta_up | +50 | OBSERVED |
| pnl_delta_down | −50 | OBSERVED |
| new_delta_up | 0.52 | OBSERVED |
| new_delta_down | 0.48 | INFERRED (F-5) |
| new_portfolio_delta | 52 | OBSERVED |
| portfolio_vega | 15 $/vp | OBSERVED |
| pnl_vega_up | +15 | OBSERVED |
| pnl_vega_down | −15 | OBSERVED |
| portfolio_theta | −8 $/day | OBSERVED |
| pnl_delta_gamma_up | +51 | INFERRED (F-1) |
| pnl_delta_gamma_down | −49 | INFERRED (F-1) |
| pnl_combined_raw | 58 | PROPOSED |
| pnl_combined_display | 58 | PROPOSED |
| raw_vega_per_option | 15 | INFERRED (F-2) |
| raw_theta_per_option | −29.2/yr | INFERRED (F-3) |

- **`taylor_accuracy_table(moves=((1,0),(1,.01),(5,.01),(-10,0),(-10,.05)), *, N=100, dt=1/DAYS_PER_YEAR)`**
  returns full, level_a, a_vanna_volga and level_b arrays at `INFERRED_SIGMA` / `INFERRED_TAU` through
  `greeks.bsm` + `taylor_terms`. The notebook prints it; the golden values are in §6.
- **Acceptance (tests/attribution/test_infographic.py).**
  - Every expected value matches at approx rel 1e-12 (58.00000000000001, never ==).
  - No row whose key starts with `pnl_` or `portfolio_` equals 0.15 (rel 1e-9): the trap 100 × 0.15 × 0.01. The
    printed per-option vega 0.15 is an OBSERVED input row and is exempt.
  - Changing to `ConventionSet(time_basis=252)` changes `raw_theta_per_option` to −20.16 and flags a mismatch
    against the expected value.

## 11. `dlab.viz.attribution` and `notebooks/greek_pnl_attribution.py` (B7)
Sources: SPEC_GREEK_PNL §4.3–4.5, §8 Phases 1 and 4; catalog GP.C18; plan §4 P3 bullet 3, §8 (Phase 3 demo); ERRATA
GP-05, GP-06 (illustrative parameters).

**Import rules.**
- Module-level imports are numpy and dlab only. Every plot function calls `require_extra("matplotlib.pyplot")`
  inside itself.
- `import dlab.viz.attribution` must succeed without matplotlib; the numpy-1.26 venv proves it.
- `dlab/__init__` does not import viz.

```
COMPONENT_COLORS: Mapping[str, str]   # delta, gamma, vega, theta + rho, epsilon, cross terms, residual, total.
                                      # The four base colours stand in for the infographic's (hex values are not
                                      # in the spec; owner may supply)
def sign_table_data(*, moneyness=(0.8,0.9,1.0,1.1,1.2), maturities=(1/12,0.25,0.5,1.0), r=0.05, q=0.0,
                    sigma=0.2, right="call", counterexamples=True) -> SignTable   # signs of computed bsm Greeks
def value_curve_data(*, K=100.0, sigma=INFERRED_SIGMA, tau=INFERRED_TAU, r=0.0, q=0.0,
                     spots=(85.0, 100.0, 115.0), s_range=(0.6, 1.4), n=241) -> ValueCurve   # F4 + tangents + Δ/Γ
def waterfall_data(result: AttributionResult, *, position_id=None, by=None, group=None, method=None) -> Waterfall
def plot_sign_table(table, *, ax=None); def plot_value_curve(curve, *, greeks_panel=True)
def plot_waterfall(wf, *, ax=None, title=None); def plot_taylor_error_heatmap(grid: GridResult, *, ax=None,
                                                                              relative=False)
def save_figure(fig, path) -> pathlib.Path
```
- **Captions.** Every data object carries a `caption` that states its parameters. F4: "illustrative; original is
  schematic (σ = 0.54037, τ = 0.13879 y inferred per §4.7, r = q = 0)". No hand-entered numbers.
- **F3** asserts the exact BS sign of every computed cell. Sign tests are not limited to the "typical" region.
  - Counterexample cells are marked: deep-ITM call S = 150, K = 100, τ = 1, r = .01, q = .08, σ = .2 has
    Θ = +8.587432/yr; deep-ITM put S = 50, K = 100, τ = 1, r = .05, q = 0, σ = .2 has Θ = +4.738419/yr
    (rtol 1e-6).
  - Typical ATM call (S = K = 100, τ = .25, r = .05, σ = .2): Δ .569460, Γ .039288, ν 19.644000,
    Θ −10.474151/yr, giving (+, +, +, −).
- **Waterfall.** Bars in role order: explain components, then residual, then total (= actual).
  Σ bars + residual = total (rel 1e-12).
- **Notebook** (`# %%` cells; headless with `matplotlib.use("Agg")`; output dir = `$DLAB_FIGURE_DIR` or
  `docs/figures/greek_pnl/`). It does the following, in order:
  1. Prints `reproduce_infographic()` (58).
  2. Prints the A11 report.
  3. Prints the §9.6 corrected table.
  4. Attributes the synthetic four-leg structure plus 100 shares (§7 telescoping fixture, `expiry_at` instants,
     t0 = Thu 2026-11-19T21:00Z, t1 = Fri 2026-11-20T21:00Z, Δt = 1/365) with Taylor B + Shapley + full, then
     prints per-leg, structure and fund totals and the telescoping error.
  5. Prints the GP-26 table: Level A and Level B residuals on the §6 joint rays, with Δt = 0 and Δt = 1/365.
  6. Writes `f3_sign_table.png`, `f4_delta_gamma.png`, `f5_waterfall.png` and `taylor_error_heatmap.png`.
- **Tests.**
  - tests/viz/test_attribution_plot_data.py is pure numpy and always runs.
  - tests/viz/test_attribution_figures.py uses `importorskip("matplotlib")`; each figure saves to tmp_path.
  - tests/viz/test_greek_pnl_notebook.py uses importorskip and `runpy` with `DLAB_FIGURE_DIR=tmp_path`. It asserts
    the four files and "58" in stdout, and is marked slow if > 5 s.
- **Figures** in `docs/figures/greek_pnl/` are regenerated by the lead at close-out with the [plot] extra.

## 12. Builders, order, commands, working rules

### 12.1 File ownership (disjoint; nobody edits another builder's file)

| builder | source files (new [N] / extend [X]) | test files (new, under `src/dlab/tests/`) |
|---|---|---|
| **B1** core substrate | core/instruments.py [X], core/snapshot.py [N], core/daycount.py [X] (`to_utc_instant` moved in), core/__init__.py [X], data/schemas.py [X], data/io.py [X], data/__init__.py [X] | core/test_instruments_p3.py, core/test_snapshot.py, data/test_book_row_p3.py, data/test_trade_row.py, data/test_matched_pairs.py, data/test_io_p3.py |
| **B2** book, pricing, aggregation | exposure/book.py, exposure/pricing.py, exposure/aggregation.py [N] | exposure/test_book.py, test_pricing.py, test_aggregation.py, test_aggregation_golden.py, test_aggregation_perf.py, test_exposure_hygiene.py; shared fixtures `tests/_p3_books.py` [N], delivered COMPLETE at G3, after which the lead owns it (see below) |
| **B3** translate, quality | exposure/translate.py, exposure/quality.py [N] | exposure/test_translate.py, test_quality.py |
| **B4** Taylor, variance, infographic, A11 | attribution/taylor.py, attribution/variance.py, attribution/infographic.py [N]; data/fixtures/greek_pnl_infographic.json [N] | attribution/test_taylor.py, test_taylor_order.py, test_taylor_golden.py, test_variance.py, test_variance_mc.py, test_infographic.py, test_parameter_inference.py |
| **B5** revaluation, scenarios | attribution/states.py, attribution/revaluation.py, exposure/scenarios.py [N] | attribution/test_states.py, test_revaluation.py, test_shapley.py, test_self_consistent_iv.py; exposure/test_scenarios.py, test_scenarios_golden.py |
| **B6** result, orchestration, events, report | attribution/result.py, attribution/events.py, attribution/report.py [N] | attribution/test_result.py, test_attribute.py, test_events.py, test_routing.py, test_diagnostics.py, test_attribution_e2e.py |
| **B7** viz, notebook | viz/attribution.py, viz/_style.py [N]; notebooks/greek_pnl_attribution.py [N]; docs/figures/greek_pnl/* (generated) | viz/test_attribution_plot_data.py, test_attribution_figures.py, test_greek_pnl_notebook.py |
| **Lead** | wave 0: attribution/_schema.py [N] (§9.1), tests/_p3_oracle.py [N] (§0.5), package `__init__` docstrings, ERRATA entries (§0.3), [plot] install; then src/dlab/__init__.py; exposure/, attribution/, viz/ `__init__.py`; tests/{exposure,attribution,viz}/`__init__.py`; tests/_p3_books.py after G3; tests/infra/test_repo_hygiene.py (facade list); tests/infra/test_p3_imports.py [N]; pyproject.toml; specs/ERRATA.md; CHANGELOG.md; IMPLEMENTATION_PLAN.md (incl. the L6 deviation); docs/TRACEABILITY.md (TR-P3-NN rows; spec-phase row → "P3: events buckets, scenario grid, multi-fund/structure rollups; P7: sticky-delta, recalibration; deferred: SQL/Flask, backtest, vega bucket edges"); docs/conventions.md; README | infra/test_p3_imports.py; infra/test_p3_oracle.py (oracle vs central FD of its own price and vs `_bsm_oracle`) |

**Shared fixtures `tests/_p3_books.py`.** B2 delivers the complete list at G3: Book A, Fund B (fixtures as
Book objects plus their snapshots), the four-leg structure plus 100 shares with `expiry_at` instants and its
near-zero-net variant (§7), Thu→Fri and Fri→Mon snapshot pairs with marks from `_p3_oracle`, the Hull 49/50/20wk
option, the infographic book, one Heston and one Merton spec with explicit params, and a trades list for the §9.7
events book. After G3 the lead owns the file; a builder needing another fixture writes it in its own test module
or asks the lead.

**Package `__init__` import order and exports** (the lead writes them at kickoff, docstring only, and fills in
exports at integration; `test_p3_imports.py` imports each package and `dlab.attribution._schema` first in a fresh
subprocess):
- `exposure/__init__`: book, pricing, aggregation, translate, quality, then **scenarios last**.
- `attribution/__init__`: _schema, taylor, variance, infographic, then states, revaluation, result, events, report.
- `attribution/taylor.py` never imports `dlab.exposure`. `exposure/book.py` and `exposure/pricing.py` never import
  `dlab.attribution` (pricing defines its own flag masks; attribution maps them onto `_schema.FLAGS`).
  states, revaluation, result and events import `_schema`, never each other at module level.
- No package re-exports a function under the name of one of its submodules (`translate`, `scenarios`, `quality`,
  ...): that would shadow the submodule. `dlab/__init__` exports only the subpackages `exposure` and `attribution`
  (not the `exposure()` function).

### 12.2 Dependency order (gates; a builder may start its independent parts early but integrates only after its gate)
0. **Wave 0 (lead, before any builder starts):** gate G0 = `attribution/_schema.py`, `tests/_p3_oracle.py` (with
   its FD self-test), the package `__init__` docstrings, the §0.3 ERRATA entries, and the [plot] install (L16).
1. **Wave 1, in parallel (after G0):**
   - **B1**: gate G1 is the §1.1–1.5 types merged (including `core.daycount.to_utc_instant`).
   - **B4**: gate G2 is `taylor_terms` plus the infographic constants `INFOGRAPHIC_F1`, `INFERRED_SIGMA`,
     `INFERRED_TAU` merged. B4 has no other Phase 3 dependency.
   - **B3**: `quality` (needs only `matched_pairs` from G1 for its final pairing call) and the array kernels
     `delta_notional` / `elasticity`.
   - **B5**: the generic `shapley_core` / `stepwise_core` only.
   - **B6**: `result.py` (AttributionConfig, AttributionResult, Pivot) only: it depends on `_schema` alone.
   - **B7**: `sign_table_data` first; `value_curve_data` after G2 (it needs B4's inferred constants).
2. **Wave 2, after G1:** **B2**, whose gate G3 is `Book`, `PricerSpec`/`PricingPolicy`, `resolve_book_seed`,
   `price_positions`, `snapshot_states` and the complete `_p3_books.py`. B2 may write `Book.from_arrays`,
   `PricerSpec` and `aggregate` during wave 1, since they don't touch B1 code.
3. **After G2 + G3:**
   - **B5**: gate G4 is `factor_states`, `self_consistent_iv`, revaluation and `revalue_grid`.
   - **B3** finishes `translate` / `translate_priced`.
4. **After G4:** **B6** writes `events.py` and `report.py`; its gate G5 is `attribute` and `AttributionResult`.
5. **After G5:** **B7** finishes `waterfall_data`, the plots and the notebook.

### 12.3 Commands (Git Bash)
- Project venv (numpy 2.x): `cd <repo> && .venv/Scripts/python -m pytest -q <paths>`.
- numpy-1.26 floor: `cd <repo> && PYTHONPATH=src <scratch>/venv126/Scripts/python -m pytest -q -p no:cacheprovider <paths>`.
  matplotlib and pandas are absent there, so viz figure tests and io tests skip.
- Before finishing, run both with `-W error::RuntimeWarning`, then `.venv/Scripts/python tools/trace_check.py`
  (it also runs in the suite).

### 12.4 Working rules for every builder (as Phase 2 §10, plus Phase 3 items)
- **Tests first.** Write a failing test before every behaviour, then implement. Module docstrings carry purpose,
  equations, units, a `Sources:` line (spec §, catalog id, ERRATA ids, including §0.3's GP-24 … GP-27, which the
  lead adds in wave 0) and limitations. Tag replication vs extension: B+, the hedged explain, the events buckets
  and `exposure.translate` (plan card) are [X]; Shapley is [H].
- **File ownership** (§12.1).
  - New tests go in new files you own.
  - Small targeted `Edit`s to shared legacy test files are allowed only to update an assertion that pins behaviour
    this contract changes. None is expected. List every such edit.
  - Never edit specs/*, CHANGELOG.md, IMPLEMENTATION_PLAN.md, docs/TRACEABILITY.md, docs/conventions.md, README.md,
    specs/ERRATA.md or another builder's files. The lead does docs and ERRATA.
- **Concurrent edits.** Other builders edit concurrently. Run your own tests and the legacy tests of modules you
  touch while working. Run the full suite at the end and REPORT, without fixing, failures in files you do not own.
- **Public signatures** in this contract are frozen. If one cannot be implemented as written, stop and report to
  the lead with evidence; never silently deviate. Never reorder existing arguments.
- **Golden values** come from closed forms or independent implementations (`_p3_oracle`, `_bsm_oracle`, in-test scipy), never
  from the code under test.
  - Use `dlab.tests._helpers` (assert_close with atol/rtol, assert_mc_within with Bonferroni bands and justified
    abs_floor, loglog_slope, independent_seeds). Never use exact float equality: "reproducible" and
    "deterministic" checks use `assert_close(rtol=1e-15)`.
  - Avoid test points where speed ≈ 0 (order tests) or d1 = 0 / d2 = 0 (relative Greek checks).
- **Dependencies and helpers.**
  - No `np.trapezoid`, `np.trapz` or `np.math`; numpy + scipy only in core.
  - No pandas outside `dlab/data/io.py`; no matplotlib outside `dlab/viz/` and `notebooks/`, and lazily there.
  - No `np.nansum` / `np.nanmean` in exposure or attribution sums (L10; diagnostic summaries use explicit masks).
  - Frozen dataclasses: Mapping defaults are `EMPTY` (a `MappingProxyType`), never `{}`; defaulted fields come
    last or after `KW_ONLY`.
  - Code must run on numpy 1.26 and 2.x: call `.ravel()` on `np.unique` inverses, and use no numpy-2-only APIs.
- **Shapes and validation.**
  - R1 for kernels; L9 for book outputs.
  - Invalid input raises ValueError naming the argument or ids.
  - Unreachable numerics give NaN plus a flag or diagnostic, never a plausible-looking number.
- **Housekeeping.** Do not commit, push or install packages (the lead installs [plot]). Write helper scripts with
  the Write tool into the scratchpad (bash heredocs have misbehaved here); keep the repo clean.
- **Final report.**
  - Implemented dotted function names, test ids (`<path under src/dlab/tests>::<test>`) and ERRATA ids, for the
    lead's TRACEABILITY rows.
  - Limitations, measured timings and slopes against the contract's measured values.
  - Any legacy-test edits, and suite failures in files you don't own.

## 13. Deferred (explicitly not Phase 3)
- **Data-gated work.**
  - Historical attribution backtest on real fund data (GP.C19) and GV Track A A7/A8. These ship as a skipped test
    plus a runbook later.
  - Calibration of the "explained" thresholds on history.
  - Residual time series and explained-vs-actual scatter on real data.
- **Application layer.** SQL schema and persistence of raw Greeks / attribution rows, Flask endpoints and report
  export (MS.C35, HP.C18).
- **Vol dynamics and model work.**
  - Sticky-delta / surface-consistent delta (ν·∂σ/∂S, SABR/Heston-consistent) and the recalibration decomposition
    (GP.C20 parts) → P7.
  - The Heston four-way vega → P7. Until then, Heston positions aggregate σ-derivatives only with other
    `model:heston:sqrt_v0` positions and take no implied-vol shocks.
  - Model-parameter recalibration between t0 and t1 (a per-date PricingPolicy or snapshot-keyed model params for
    Merton/Heston) → P7 with GP.C20. P3 freezes them and flags `model_state_frozen`.
  - Vol shocks to model-parameter vols (Merton diffusion σ, Heston sqrt(v0)) in scenario grids.
  - Relative (proportional) vol shocks in scenario grids.
  - American-engine IV inversion from marks (A4 fallback for non-BS-European rows).
  - Paired (CRN) standard errors of scenario P&L cells; P3 reports `stderr_shocked_value` only.
- **Bucketing and diagnostics research.**
  - Vega bucketing by expiry beyond the generic group key (dedicated bucket edges, non-parallel vol scenarios).
  - FRTB-style Taylor-vs-revaluation distribution tests (research).
- **Dividends, rates and calendars.**
  - Discrete-dividend ex-date attribution (DividendSchedule exists; continuous q until a source exists).
  - Escrowed-dividend lattice / exercise router (ME.C19 → P5). The lead fixes the DividendSchedule docstring
    wording.
  - DiscountCurve rates in snapshots; Δr is a scalar factor in P3.
  - Trading-day theta in attribution with a holiday calendar.
  - The intraday close-choice (4:00 vs 4:15).
- **Scope exclusions.**
  - Corporate actions, assignments and exercises; buffer-fund outcome-period resets (structures → P4).
  - Management fees in the fund rollup.
  - NAV per share reporting (SPEC §7.3 #10): needs shares outstanding per fund, which no P3 input carries.
  - A generic per-object revaluation path for Instruments other than Option and Equity (L6) → P4 structures.
- **Other phases.**
  - The P-scenario generation / VaR side of HP.C15 (P6), greeks.surfaces and shadow Greeks (P6), and the GV
    identification lab, panels and synthetic world (P8).
  - The American parity bracket (ME.C12 B16 battery → P5). DO.C10/DO.C12 acceptance (package delta ≈ 0.5463,
    T3 grid on Ticket B) → P4; it consumes `aggregate` / `revalue_grid`.
  - Bachelier pricing (P8). P3 only refuses mixing `normal_sigma`.
- **Adapters and conversions.**
  - An `OptionChainSnapshot` → `MarketSnapshot` adapter (mid → mark, parity forward); a TradeRow pandas adapter.
  - Converting `vol.implied_vol` to R1 / D-inf raising (an owner-visible behaviour change).
- **Documentation.** The living reference doc `docs/greek-attribution-reference.md` (GP.C21) is optional at
  close-out, not an exit criterion.

## 14. Open questions for the owner (lead defaults apply until answered)
1. **Short-dated threshold**: default τ0 < max(1 hour, 2Δt). The spec says "e.g. < 1 hour".
2. **"Explained" thresholds**: no production default. `ExplainThresholds.provisional(abs_floor)` uses rel 5% plus
   your floor.
3. **Extended Level "B+"** (veta, ½Θ_tt; GV.C07): it ships off by default. Keep it, or drop it?
4. **Equity dividends and the cash line**: explicit `dividends` / `fund_cash` inputs, defaulting to absent and
   flagged. Acceptable, or should a dividend source be required?
5. **Default `actual_source`**: "model", with a mark-vs-model gap info row. Or "marks"?
6. **Vega bucketing by expiry**: generic group key now, with dedicated bucket edges deferred. Or build them in P3?
7. **Gross definition**: position-level Σ|x|. Do you want a netted-by-underlying gross as well?
8. **Parity-quality measure label**: "traded" (alternative "Q-model-free").
9. **Performance target** for full-book daily attribution: unresolved. Phase 3 reports measured timings.
10. **Event buckets in P3**, per plan §7. TRACEABILITY's spec-phase row (P7/deferred) is updated at close-out.
    Confirm.
11. **Position ids and the Instrument protocol (plan §2.2, §4 P3 bullet 1).** Default: ids live on BookRow and the
    columnar Book, not on `core.Position` (L6); the protocol is defined, but book-level aggregation covers Option
    and Equity only, and other instruments wait for P4 structures. The lead records this as a plan deviation.
    Alternative: add ids to `Position` and a generic per-object slow path now.
12. **Merton / Heston vol state (L4a).** Default: the model's vol (Merton diffusion σ, Heston v0) comes from
    `PricerSpec.params`, is frozen over the period, and is never a BS IV. Δσ ≡ 0 for those rows and they are
    flagged `model_state_frozen`. Mixing their σ-derivatives with BS-IV vegas raises (`on_mixed_vol="raise"`).
    Alternatives: read Merton's σ from the snapshot as a documented model input; accept per-date params now; or
    default `on_mixed_vol="nan"`.
13. **Scenario vol shocks.** Default: absolute, no floor (a contract below |dv| makes that column NaN). Do you want
    relative shocks, or a floor with a flag?
14. **Missing IV at t1 (SPEC §6 A4).** Default: solved from the mark for BS-European rows (flag `iv_from_mark`);
    raises for American-engine rows. Acceptable?

## Appendix: Critique log (revision 2)
Before acting, each claim was checked against the repo (read-only) or re-measured with the critics' scipy-only
oracle (`<scratch>/p3_design/crit_oracle.py`). Verified directly:
- api.price ignores market.sigma for heston, and `_REQUIRED_PARAMS` includes v0.
- `numerical_greeks` rejects v0 in model_kwargs and reads its σ slot as sqrt(v0).
- Merton vega is per 1.00 of the diffusion σ, while `GreekVector.vega_kind` is "sigma".
- `implied_vol(return_info=True)` returns a tuple, collapses one-element results to a float, and gives
  `at_lower_bound` → 0.0.
- `make_rng(None)` draws new entropy on every call.
- `Option.expiry` is a year fraction.
- `units.to_display` emits only the active gamma key and requires S > 0.
- `assert_close` refuses rtol = atol = 0.
- B vs A: 13/14/15/16 of 16 with Δt = 0; 12/12/10/9 with Δt = 1/365.
- Diffusive Level A: up slope 2.824 at point 1 on h from 1; 2.923–3.066 on h ∈ {.5 … .0625}.
- Level A joint-ray maximum 2.460; Level B per-ray minimum 2.927.
- GP-25 window slope 1.22 on the stated path.
- Four-leg net ΔV +9.968, net delta 37.706.
- MS-11 ratio 200.
- New measurement for the hedged explain: slope 2.959–3.039.

**Completeness critic**
| # | sev | issue | disposition |
|---|---|---|---|
| C1 | blocker | §9.4 identity compares τ-valued `expiry` across dates | Applied. Contract identity (ids, kind, right, style, strike, multiplier, underlying, `expiry_at` by datetime64 equality); `roll` checks expiry1 = expiry0 − Δt; tests in §9.7. |
| C2 | major | diffusive Level A points and fit unnamed; fails per-direction | Applied. 4 named points, per direction, h ∈ {.5, .25, .125, .0625}; measured 2.923–3.066. |
| C3 | major | σ meaning per model (Heston frozen, Merton vega mislabelled) | Applied. L4a and the §1.7 table; `vol_basis`; `model_state_frozen` flag; L11 on vol_basis (BS + Merton raises; `on_mixed_vol="nan"` option); tests. |
| C4 | major | spec B<A acceptance dropped without ERRATA | Applied. Asserted at h = .125, Δt = 0 (16/16); GP-26 records the Δt > 0 failure and the §9.6 counterexamples. |
| C5 | major | A4 "missing IV at t1 → solve from mark" replaced silently | Applied option (a) for BS-European rows (`iv_from_mark`); American rows raise (§13, §14 #14). |
| C6 | major | results lack measure/units | Applied. §0.4 rule plus fields on TaylorTerms, GammaTheta, RevalResult, ParityQuality, LedgerResult, Exposure, AttributionResult and plot data; labels test extended. |
| minors | — | IV-failure split; four-leg wording; cash-gamma conventions; implied_vol unpacking; GP-25 path and MS-11 200×; measured ranges and named points; group_codes overflow; zero-move B+ and "needed" rule; grid stderr; VWAP of empty sets; L6/protocol; GV.C07 hedged Π; deterministic rerun and vega-by-expiry tests; GP-27 and day_count/tau_source; per-row measure; nits 1–9 | All applied, except: grid stderr was renamed `stderr_shocked_value` rather than made a paired P&L SE (the api engines expose no per-path values; deferred, §13); and L6 is recorded as a plan deviation and owner question #11 rather than adding a generic slow path. |

**Feasibility critic**
| # | sev | issue | disposition |
|---|---|---|---|
| F1 | blocker | Heston σ slot undefined; snapshot IV silently feeds v0 bumps | Applied (L4a, §1.7): Heston reads v0 from params; numerical Greeks at sqrt(v0) with v0 stripped from model_kwargs; snapshot IV neither required nor read; reserved params validated; tests. **Partly rejected:** Merton's σ comes from `params["sigma"]`, not `snapshot.implied_vol`. The snapshot mapping is defined as BS IV, and reusing it would apply sticky-strike BS-IV moves to a model parameter (the HP-28 mismatch). The alternative is recorded as §14 #12. |
| F2 | blocker | B5↔B6 schedule/import cycle over FLAGS/FACTORS | Applied. Lead-owned `attribution/_schema.py` at wave 0 (G0); the modules import it and never each other at module level; import test. |
| F3 | major | aggregate cannot express mixed kinds/labels | Applied. `measure`, `vega_kind`, `vol_basis` each str or (n,); BookPrices arrays are authoritative; direct mixed test. |
| F4 | major | CRN breaks with seed=None/Generator; crc32 collisions; per-row cost | Applied. `resolve_book_seed` once per entry point; 128-bit blake2b seeds (the earlier `generate_state(1)` was also 32-bit, so it was replaced too); lazy derivation for stochastic rows; tests. |
| F5 | major | engine ValueError in one cell aborts grids/attribution | Applied. Validate first, then per-cell NaN plus `engine_error` (flag, diagnostics, `n_engine_error`), with a cell-by-cell retry for vectorized calls; test with CRR at σ = .001. |
| F6 | major | empty VWAP gives NaN event rows | Applied (§9.4, n0/n1 = 0 when absent; open, close, reduce, add, flip, round-trip tests). |
| F7 | major | missing-Greek rule with zero move | Applied (§6 "needed" rule; scenario test restated). |
| F8 | major | dataclass mutable defaults and field order raise TypeError | Applied (`EMPTY` notation; GridResult and ParityQuality defaults last; §12.4 rule). |
| minors | — | market_for 0.0; implied_vol reshape; NaN r/q on api route; S = 0 display; snapshot_states lookups; group_codes; perf setup; Level A ≤ 2.6; oracle with theta/vanna/volga/charm; cross_check "auto"; L10 financing exception; G2 constants; fixture ownership; export name collisions; EXP ids; kernel measure; ledger cost sign; exact-reproducible tests; notebook dates; rho_b for non-BS; Dirac detection; parity r/q and slope; diagnostic masks; IV-failure split; expiring position closed intraday; currency-denominated raw fields; vol-shock floor; to_utc_instant in core; with_quantity and point_in_time | All applied. The vol-shock floor is documented, with owner question #13. The suggested "slope_B − slope_A ≥ 0.5" assertion was not adopted: its measured margin is only 0.035 (2.995 vs 2.460 on one ray). |
