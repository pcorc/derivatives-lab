# SPEC_variance_swaps.md
## Technical Implementation Specification — Variance Swap Mechanics, Replication, and Notional Conversion

**Target repository:** `derivatives-lab` (package `dlab`)
**Spec version:** 0.1 — 2026-11-22
**Status:** Draft for conceptual sign-off. Per project ways-of-working, no repo code is to be written until the design decisions in §7 and §10 are reviewed and signed off by the human owner.
**Origin:** Distilled from a research conversation covering (a) why variance is tradable and volatility is not, (b) the vega-notional / variance-notional conversion, (c) static replication of variance via the log contract, (d) delta-hedging and gamma P&L as the mechanical origin of variance exposure, and (e) convexity/Jensen effects.

---

## 1. Project Objective

### 1.1 Problem being solved
Add a variance-swap module to `dlab` that:
1. Converts between the two notional conventions (vega notional ↔ variance notional) used to quote and book variance swaps.
2. Accrues **realized variance** from a price series under market conventions.
3. Computes the **model-free fair variance strike** from an observed option chain (log-contract / VIX-style strip), reusing or extending the existing `dlab.measures` model-free implied variance implementation.
4. Marks a seasoned variance swap to market (realized-to-date plus remaining implied).
5. Provides a **simulation harness** demonstrating the two theoretical pillars: (i) the delta-hedged option P&L decomposition into gamma-vs-theta (variance-denominated P&L), and (ii) the log-contract replication of realized variance.
6. (Later phase) Approximates the **volatility swap** fair strike via a convexity adjustment, explicitly flagged as model-dependent.

### 1.2 Underlying theory (summary of conversation conclusions)
Three layered reasons "variance is tradable, volatility is not":

1. **Additivity.** Realized variance is a running sum of squared log returns — each day contributes a known, independent increment ("odometer"). Volatility is the square root of the final total; its daily accrual is undefined until all other days are known. Contracts with well-defined daily accrual are the ones markets can settle, margin, and decompose.
2. **Static, model-free replication.** A variance swap's payoff is replicated by a **static** strip of OTM options weighted `1/K²` plus a **dynamic but model-free** position in the underlying (the log contract). Its fair strike is therefore readable off the options screen with no model — this is exactly the model-free implied variance already implemented in `dlab.measures`, and it is the VIX² methodology. Volatility = √variance is **concave** in the replicable quantity; by Jensen's inequality no static vanilla portfolio produces a payoff linear in vol, so a vol swap's fair strike requires a vol-of-vol model (convexity adjustment). "Tradable" here means *synthesizable from traded instruments without a model*.
3. **Gamma P&L denomination.** A delta-hedged long option mechanically buys low / sells high as delta drifts with spot; the per-step P&L is `½ Γ S² [(dS/S)² − σ²_imp dt]` — squared realized returns against an implied-variance allowance. Option P&L is denominated in variance whether the trader intends it or not; the variance swap removes the strike-dependence and rebalancing and pays `(realized variance − strike)` directly.

**Convexity corollary.** Because variance = vol², a variance payoff is convex in vol: a long variance swap gains at an accelerating rate as vol rises and loses at a decelerating rate as it falls. The vega-notional linearization (§3.2) is the tangent-line approximation to this convex payoff at the strike; the convexity itself is one reason fair variance strikes sit above ATM implied vol (along with skew loading from the `1/K²` put-wing weights).

### 1.3 Intended users, inputs, outputs
- **User:** the fund's quant/exposure stack (Flask + SQL backend); interactive research in PyCharm Scientific Mode (`#%%` cells); pytest suite.
- **Inputs:** underlying price series (close-to-close), option chain snapshots (strike, expiry, bid/ask or mid, underlying/forward, rate, dividend yield), swap contract terms (strike in vol points, vega or variance notional, start/end dates, annualization factor).
- **Outputs:** notional conversions, accrued realized variance, fair strike, MTM value and Greeks (vega of the swap), simulation diagnostics, plots (Phase 4).

---

## 2. Research and Source Material

| Source | Role | Review status |
|---|---|---|
| Demeterfi, Derman, Kamal, Zou (1999), *"A Guide to Volatility and Variance Swaps"* / *"More Than You Ever Wanted to Know About Volatility Swaps"* (Goldman Sachs QS) | Canonical replication derivation, `1/K²` weights, fair-strike integral, discrete-strike implementation | **Referenced by name only in conversation; full text NOT reviewed. Must be obtained and read before Phase 2 coding.** |
| Neuberger (1994), *"The Log Contract"* | Original log-contract result | **Referenced by name only; NOT reviewed.** |
| CBOE VIX White Paper (current methodology) | Discretization benchmark; validation target (§9) | **Methodology known at a high level; exact current document NOT reviewed in conversation. Fetch current version before implementing the discrete estimator.** |
| Carr & Madan / Carr & Wu (jump bias of log-contract replication) | Justifies the continuous-path assumption flag | **Not reviewed; cited for the existence of jump bias only.** |
| Brockhaus & Long (2000) convexity-adjustment approximation | Vol-swap strike approximation (Phase 3) | **Not reviewed; formula used is the standard second-order Taylor of √x (derived independently in §3.6).** |
| Heston (1993) | Project reference file exists (`heston_1993_reference.md`); context for "variance is a latent state variable" and for simulating vol-of-vol in Phase 3 | Reviewed (project reference file) |
| Black-Scholes/Merton (1973) | Vega formula, gamma P&L decomposition; project reference files exist | Reviewed (project reference files) |
| Project file `p_vs_q_measures_reference.md` | Model-free implied variance, variance risk premium — the seam this module plugs into | Reviewed (in project knowledge) |

**Established vs. interpretation.** Items 1–5 are established literature results. The three-level "tradability" framing, the odometer/recipe/buy-low-sell-high-machine analogies, and the decision to treat the variance swap module as the bridge between `dlab`'s Q-measure pricing pillar and P-measure realized quantities are **our own organization**, not claims from any single paper.

---

## 3. Mathematical Framework

### 3.0 Conventions (binding for all formulas below)
- Log returns `rᵢ = ln(Sᵢ / Sᵢ₋₁)`, close-to-close.
- **No mean subtraction** in realized variance (market convention for swap settlement).
- Annualization factor `A = 252` (confirm vs. contract terms; see §7 Unresolved).
- Vol quoted in **vol points** (e.g., `K_var = 20` means 20%). Variance in **variance points** = vol points squared (e.g., `K²_var = 400`). The ×10⁴ factors below convert from decimal variance to variance points.
- `N_var` in $ per variance point; `N_vega` in $ per vol point.
- Day counts: `N` = number of return observations over the accrual period; `N_exp` = expected observations fixed in the contract.

### 3.1 Realized variance
```
σ²_R = 10⁴ · (A / N_exp) · Σᵢ₌₁ᴺ [ln(Sᵢ / Sᵢ₋₁)]²
```
Intuition: an odometer — each day adds `10⁴·A·rᵢ²/N_exp` variance points to the pot, independent of other days. **Additivity identity** (a unit test, §9): the variance over `[0,T]` equals the observation-weighted average of sub-period variances.

### 3.2 Payoff and notional conversion
Payoff at expiry (receiver of realized):
```
V_T = N_var · (σ²_R − K²_var)
```
Vega notional is defined as the P&L per 1 vol-point move of realized vol in the neighborhood of the strike. First-order Taylor of `x²` at `x = K_var`:
```
σ² − K² = (σ − K)(σ + K) ≈ 2·K_var·(σ − K)
⇒ N_vega = 2 · K_var · N_var
⇒ N_var  = N_vega / (2 · K_var)
```
This is `d(σ²)/dσ = 2σ` evaluated at the strike — the tangent-line slope of a convex payoff. Exact P&L exceeds the linearization when `σ_R > K_var` and beats it (smaller loss) when `σ_R < K_var`; the gap is `N_var·(σ_R − K_var)²` (a clean closed-form test, §9).

### 3.3 Fair variance strike — continuous (model-free) form
Assuming continuous price paths (no jumps) and a continuum of strikes, with forward `F₀ = S₀·e^{(r−q)T}`:
```
K²_var,fair = 10⁴ · (2·e^{rT} / T) · [ ∫₀^{F₀} P(K)/K² dK + ∫_{F₀}^{∞} C(K)/K² dK ]
```
where `P(K)`, `C(K)` are undiscounted-strike European put/call prices in decimals of spot currency. This is the log-contract result and the quantity `dlab.measures` already computes as model-free implied variance — **reuse, do not reimplement; reconcile units** (that function's output convention must be confirmed, §7).

**Why `1/K²`:** the strip must deliver constant *dollar gamma* across spot levels so that the hedged portfolio's gamma P&L (§3.5) integrates to realized variance independent of path location; vanilla dollar gamma scales like `K²`, so weights `∝ 1/K²` flatten it.

### 3.4 Discrete estimator (VIX-style)
```
σ²_strip = (2/T) · Σᵢ (ΔKᵢ / Kᵢ²) · e^{rT} · Q(Kᵢ)  −  (1/T) · (F/K₀ − 1)²
```
with `Q(Kᵢ)` = OTM option mid at strike `Kᵢ`, `K₀` = first strike ≤ `F`, `ΔKᵢ` = half-distance between adjacent strikes (one-sided at the wings), and the second term the ATM correction for `K₀ ≠ F`. Exact term definitions must be taken from the current CBOE white paper at implementation time (§2 review flag).

### 3.5 Delta-hedged P&L decomposition and log-contract replication
Per-step P&L of a delta-hedged long option (the "buy-low-sell-high machine"):
```
dΠ ≈ ½ · Γ · S² · [ (dS/S)² − σ²_imp · dt ]
```
Log-contract replication identity (Itô, continuous paths): holding a static short log contract and dynamically holding `2/(T·Sₜ)` shares,
```
(2/T) · [ Σₜ (ΔSₜ / Sₜ) − ln(S_T / S₀) ] → realized variance  as Δt → 0
```
The simulation harness (Phase 2) demonstrates both numerically under GBM.

### 3.6 Vega of the swap, MTM, and BS vega
MTM at time `t` of a swap struck at `K_var` with remaining fair strike `K_{t,T}` (from §3.3 on the remaining tenor):
```
V_t = N_var · e^{−r(T−t)} · [ (n_t/N_exp)·σ²_{0,t} + ((N_exp−n_t)/N_exp)·K²_{t,T} − K²_var ]
```
Sensitivity to a parallel implied-vol move `σ → σ + 1` (vol point) at level `σ`: `∂(σ²)/∂σ = 2σ`, so swap vega = `2σ·N_var·(remaining-weight)·discount`. **Identity test:** at inception (`n_t = 0`, `σ = K_var`), swap vega = `N_vega` exactly — the quoting convention is the trade-date Greek. The swap's vega *grows* with vol (`2σN_var`), unlike an ATM vanilla's roughly flat vega — long variance gets longer vega in a selloff.

Black-Scholes vanilla vega (for the strip, the simulation, and book aggregation):
```
ν = S · e^{−qT} · √T · φ(d₁)        (per unit σ; divide by 100 for per-vol-point)
d₁ = [ln(S/K) + (r − q + σ²/2)T] / (σ√T)
```
Identical for calls and puts (put-call parity: the forward has no vega).

### 3.7 Volatility swap convexity adjustment (Phase 3; PROPOSED, model-dependent)
Jensen: `K_vol,fair ≤ √(K²_var,fair)` always. Second-order Taylor of `√x` about `E[x]`:
```
E[√X] ≈ √E[X] − Var(X) / (8 · E[X]^{3/2})
⇒ K_vol ≈ K_var − Var(σ²_R) / (8 · K_var³)      (vol-point units)
```
`Var(σ²_R)` requires a model of vol-of-vol (e.g., simulate under calibrated Heston from `dlab` Phase 1). This is the one deliberately model-dependent component — it must be labeled as such in code and docs (provenance rule: every number labeled by its measure and model-dependence).

### 3.8 Known failure modes of the replication (flags, not implementations)
- **Jumps:** the log-contract identity assumes continuous paths; jumps bias the strip's fair strike relative to true expected realized variance (third-order in jump size, sign depends on direction — cite Carr-Wu after review).
- **Wing truncation:** finite strike grids truncate the integrals; deep put wing matters most (skew).
- **Caps:** many OTC variance swaps cap realized variance at `(2.5·K_var)²`; a capped swap is NOT fully model-free (the cap is an option on variance). Contract feature flag required.

---

## 4. Figures, Charts, and Graphics

**No figures were produced or reviewed in the source conversation** — it was text-only. The project file `greek_attribution_template.png` exists but is unrelated to this module. Nothing in this spec is derived from reading values off a chart.

Proposed figures to generate in Phase 4 (all reproducible from module outputs, no external data beyond an option chain):
1. **Payoff convexity:** swap P&L vs. realized vol, overlaying the exact `N_var(σ²−K²)` curve and the `N_vega(σ−K)` tangent line; annotate the always-favorable gap `N_var(σ−K)²`. Inputs: `K_var`, `N_vega`.
2. **Strip weights:** `1/K²` portfolio weights across strikes with the discrete `ΔKᵢ/Kᵢ²` bars; optional overlay of per-strike dollar gamma showing flatness. Inputs: a real or synthetic strike grid.
3. **Gamma P&L simulation:** histogram of cumulative delta-hedged P&L under GBM at σ_real vs. σ_imp (several gaps), converging to `½∫ΓS²(σ²_real−σ²_imp)dt`. Inputs: GBM paths, BS Greeks.
4. **Replication convergence:** log-contract replication error vs. rebalancing frequency and vs. strike-grid density. Inputs: simulated paths + synthetic flat-vol chain.
5. **Jensen gap:** `K_var − K_vol` vs. vol-of-vol under Heston (Phase 3 only).

---

## 5. Proposed Python Architecture

New subpackage `dlab/varswaps/` (alternative — folding into `dlab.measures` — is a sign-off decision, §7):

```
dlab/varswaps/
    __init__.py
    conventions.py     # dataclasses: VarSwapTerms (strike, notionals, dates, A, cap flag), units helpers
    notional.py        # vega_to_variance_notional, variance_to_vega_notional, linearization_gap
    realized.py        # realized_variance(prices, A, N_exp), subperiod_additivity
    fair_strike.py     # continuous + VIX-style discrete strip; wraps/reconciles dlab.measures MFIV
    mtm.py             # seasoned-swap value, swap vega (2σN_var scaling), inception identity
    hedging_sim.py     # GBM paths; delta-hedged option P&L ledger; log-contract replication
    convexity.py       # Phase 3: Brockhaus-Long-style vol-swap strike (model-dependent, labeled)
tests/varswaps/        # mirrors module layout; python -m pytest
sandbox/varswaps_*.py  # #%% cell exploration scripts, git-ignored
```

- **Dependencies:** numpy, scipy (quad/interp, `scipy.stats.norm`); pandas only at the SQL/Flask boundary, not inside the math core. Reuse `dlab` Phase-1 BS pricer/Greeks and (Phase 3) the Heston simulator.
- **Data structures:** plain dataclasses + numpy arrays in the core; an `OptionChain` input schema `(strike, expiry, call_mid, put_mid, F, r, q, asof)` matching whatever the SQL layer already serves `dlab.measures` (confirm schema, §7).
- **Reusable beyond this module:** `hedging_sim.py` (general delta-hedge ledger) and the strip discretizer (any `1/K²`-weighted integral, e.g., future corridor variance or VIX replication work).
- **Module dependency order:** conventions → notional/realized (pure functions) → fair_strike (needs chain) → mtm (needs both) → hedging_sim (needs BS core) → convexity (needs Heston).

---

## 6. Implementation Logic

### 6.1 `notional.py` (pure, deterministic)
- In: `N_vega` or `N_var`, `K_var` (vol points, > 0). Out: the other notional; `linearization_gap(σ_R) = N_var·(σ_R−K_var)²`.
- Edge cases: reject `K_var ≤ 0`; document units in docstrings (vol points, not decimals).
- Validate: round-trip identity; gap formula vs. exact-minus-tangent.

### 6.2 `realized.py`
- In: price array (≥ 2), `A`, `N_exp` (default `len(returns)`). Out: annualized variance points; optional per-day accrual vector.
- Edge cases: non-positive prices (reject), NaN handling (explicit policy — reject, do not silently drop; holiday handling belongs upstream), `N ≠ N_exp` mid-life.
- Validate: hand-computed 3-day example; additivity identity; scaling (doubling every return quadruples variance).

### 6.3 `fair_strike.py`
- In: `OptionChain`, tenor `T`, rate `r`. Out: `K²_var,fair` (variance points), diagnostics (wing truncation share, `K₀`, min/max strikes used).
- Process: select OTM side per strike relative to `F`; compute `ΔKᵢ`; apply §3.4; optionally also the smooth-interpolation + quadrature variant of §3.3 for cross-checking.
- Edge cases: sparse/irregular grids; crossed or zero bids (filtering policy needed, §7); strike grid not bracketing `F`.
- Stability: integrand `Q(K)/K²` blows up weighting errors at low strikes — report wing-contribution diagnostics rather than silently extrapolating (extrapolation policy is a sign-off decision).
- Validate: flat-vol synthetic chain → fair strike → flat vol as grid densifies and widens (convergence test); reconciliation against `dlab.measures` MFIV on identical inputs; CBOE white-paper worked example once fetched.

### 6.4 `mtm.py`
- In: `VarSwapTerms`, accrued `σ²_{0,t}`, remaining fair strike `K_{t,T}`, `r`, times. Out: `V_t`, swap vega at current vol level.
- Validate: inception identities (`V_0 = 0` when `K_var = K_{0,T}`; swap vega = `N_vega`); expiry limit reproduces §3.2 payoff.

### 6.5 `hedging_sim.py`
- In: GBM params (`S₀, σ_real, r, q`), option spec, `σ_imp`, rebalance frequency, n_paths, seed. Out: per-path P&L ledger (gamma term, theta term, residual), summary stats.
- Process: simulate; at each step reprice option at `σ_imp`, compute Δ and Γ, book hedge trades and carry; decompose P&L per §3.5. Separately: log-contract replication per §3.5 identity.
- Edge cases/stability: near-expiry Γ explosion (cap the final steps or exclude last step, documented); discretization error scales like `√Δt` — report it, don't hide it.
- Validate: mean P&L ≈ `½ E[∫ΓS²]·(σ²_real−σ²_imp)` with matching sign and magnitude; replication error → 0 as `Δt → 0` at documented rate.

### 6.6 `convexity.py` (Phase 3)
- In: `K_var`, a variance distribution source (Heston simulation or user-supplied `Var(σ²_R)`). Out: `K_vol` approximation, labeled `model_dependent=True`.
- Validate: `K_vol ≤ K_var` always; adjustment → 0 as vol-of-vol → 0; Monte Carlo `E[√X]` vs. the Taylor approximation (quantify approximation error, it is known to degrade at high vol-of-vol).

**Established vs. heuristic:** §6.1–6.5 implement established results; §6.6 and any wing-extrapolation choice in §6.3 are heuristics requiring explicit labeling and validation.

---

## 7. Assumptions and Open Questions

**Confirmed (in conversation / project materials)**
- Payoff convention `N_var(σ²_R − K²_var)` with vol-point quoting; `N_var = N_vega/(2K_var)` as tangent-slope identity.
- Realized variance uses log returns, no mean subtraction, running-sum accrual.
- Fair strike is the model-free `1/K²` strip; reuse of `dlab.measures` MFIV is the intended integration point.
- Delta-hedged P&L decomposition `½ΓS²[(dS/S)² − σ²dt]` as the gamma/theta ledger.
- Vol swap requires a model-dependent convexity adjustment; must carry a provenance label.
- No repo code without human sign-off (project working agreement).

**Proposed (reasonable, needs validation)**
- `A = 252`, `N_exp` fixed at trade date, close-to-close observations.
- VIX-style discretization as the production estimator, quadrature-on-interpolated-smile as cross-check.
- New subpackage `dlab/varswaps/` rather than extension of `dlab.measures`.
- Brockhaus-Long-style Taylor adjustment for vol swaps; Heston as the vol-of-vol engine.
- Near-expiry gamma capping policy in the simulator.

**Unresolved (could materially change implementation)**
- Exact output units/convention of the existing `dlab.measures` MFIV function (decimal variance vs. variance points) — must be read from source before `fair_strike.py` is designed.
- Option-chain SQL schema and quote-filtering rules (zero bids, crossed markets, min open interest).
- Wing extrapolation policy (truncate-and-report vs. flat-vol extrapolation vs. fitted-smile extension).
- Whether target contracts include **caps** on realized variance (breaks pure model-freeness).
- Discount rate source — project learnings favor traded funding (box rates) over proxy curves; which curve applies here is unconfirmed.
- Whether Demeterfi et al. / Neuberger / current CBOE white paper, once actually read, alter any term definition above (none has been reviewed in full).

---

## 8. Implementation Priorities

**Phase 1 — Minimal working core.** `conventions.py`, `notional.py`, `realized.py`, `mtm.py` with payoff-limit behavior; full unit tests. *Acceptance:* all §9 deterministic identities pass; a `#%%` sandbox script prices a worked example end-to-end (terms → accrual → payoff) with hand-checkable numbers. Deliberately deterministic and immediately testable.

**Phase 2 — Validation against theory and market methodology.** `fair_strike.py` (after reading Demeterfi et al. + current CBOE paper), reconciliation with `dlab.measures`; `hedging_sim.py` demonstrating §3.5 both ways. *Acceptance:* flat-vol convergence test; CBOE worked example reproduced within documented tolerance; simulation means match theory within Monte Carlo error.

**Phase 3 — Extensions.** `convexity.py` on the Heston simulator; jump-bias diagnostic (compare strip strike vs. simulated expected realized variance under Merton jump-diffusion, both already in `dlab`); cap-feature pricing stub; swap-vega feed into the Phase-3 exposure engine (vega bucketing note: a var swap's vega is `2σN_var`, vol-level-dependent — do not aggregate as a constant). *Acceptance:* Jensen inequality holds across a Heston parameter grid; jump-bias sign/order documented.

**Phase 4 — Research replication and reporting.** Figures 1–5 of §4; draft `variance-swaps-reference.md` (already on the project roadmap) with the plain-English layer (odometer / recipe / buy-low-sell-high machine) above the math, plus CHANGELOG entry; variance-risk-premium time series tie-in (strip strike minus subsequent realized — the seam to the P-measure pillar). *Acceptance:* reference file reviewed; figures regenerate from module code alone.

---

## 9. Verification and Testing

**Unit tests (deterministic):** notional round trip; `N_vega = 2·K_var·N_var`; linearization gap `= N_var(σ−K)²`; 3-day hand-computed realized variance; additivity of sub-period variances; `V_0 = 0` at fair strike; inception swap vega `= N_vega`; expiry MTM = payoff; BS vega call/put equality and `S·e^{−qT}√T·φ(d₁)` closed form vs. finite difference.

**Numerical sanity:** fair-strike convergence (grid density, wing width) on a flat-vol synthetic chain to the flat vol; strip-vs-quadrature agreement; put-call parity check on every input chain (data-quality gate, reuse existing project convention); replication error → 0 at ~`√Δt` rate.

**Mathematical invariants:** `K_vol ≤ K_var` (Jensen); fair strike weakly increases when any OTM option price increases; realized variance ≥ 0; convex payoff dominates its tangent line everywhere except at the strike.

**Benchmarks / validation targets:** CBOE VIX white-paper worked example (fetch first); `dlab.measures` MFIV on identical inputs; simulated GBM gamma-P&L mean vs. closed-form expectation.

**Known non-replicable:** dealer variance-swap quotes (OTC, include margins/caps/skew adjustments beyond the clean strip) — document as out of scope; exact VIX prints (require CBOE's exact quote snapshot and filtering) — match methodology, not the print.

---

## 10. Coding Agent Handoff

**Execution order:** (1) read this spec top to bottom; (2) read `dlab.measures` MFIV source and record its unit convention; (3) obtain and read Demeterfi et al. (1999), Neuberger (1994), current CBOE VIX white paper — update §3.4 term definitions if they differ; (4) present the §7 Proposed/Unresolved decisions to the human owner for sign-off; (5) implement Phase 1 with tests; (6) Phases 2–4 in order, each gated on its acceptance criteria.

**Critical dependencies:** `dlab` Phase-1 BS pricer/Greeks (exists); `dlab.measures` MFIV (exists — reconcile, don't duplicate); Heston simulator (exists, Phase 3 only); option-chain data access via the existing SQL/Flask layer (schema unconfirmed).

**Major technical risks:** unit-convention mismatch between vol points, decimal vol, and variance points (the single most likely silent-error source — enforce via dataclass types and docstrings, test with asymmetric magnitudes so transposed units fail loudly); wing truncation materially biasing fair strikes low on skewed chains; near-expiry gamma blow-up in the simulator; treating the vol-swap Taylor adjustment as exact.

**Decisions requiring human review before coding (do not proceed without sign-off):** subpackage vs. `dlab.measures` extension; `A` and observation conventions; quote-filtering and wing policy; discount-curve source; cap handling; anything in §3.4 contradicted by the actual CBOE/Demeterfi texts.

**Definition of completion:** all four phase acceptance criteria met; `python -m pytest` green on the full suite; `variance-swaps-reference.md` drafted with CHANGELOG entry; every output labeled by measure (Q strip strike vs. P realized) and by model-dependence (vol-swap adjustment flagged); no unresolved §7 item silently assumed.

---

*End of specification. Environment reminders for the implementing agent: Python 3.11+, PyCharm Scientific Mode with `#%%` cells, `.venv` + `pip install -e .`, run tests as `python -m pytest`, sandbox scripts git-ignored under `sandbox/`.*
