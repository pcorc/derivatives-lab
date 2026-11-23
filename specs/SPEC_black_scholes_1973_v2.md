# SPEC_black_scholes_1973.md — Technical Implementation Specification

> **Purpose:** Self-contained handoff document for an AI coding agent (VS Code) to implement the research from the Black-Scholes (1973) study conversation as production-quality Python inside the `derivatives-lab` (`dlab`) repository.
> **Status:** DRAFT — pending human sign-off on the Unresolved items in §7 before any code touches the repo (standing project rule: conceptual sign-off precedes code generation).
> **Scope rule:** This spec covers the paper reviewed in full in the source conversation — Black & Scholes (1973) — its mathematics, its corporate-liabilities application, and the fund-exposure translation layer derived from it. It does NOT cover successor models (Heston, jumps, trees, etc.) except as routing targets; those have their own reference documents and existing implementations.

---

## 1. Project Objective

### 1.1 Problem being solved
Implement, validate, and operationalize the Black-Scholes (1973) option-pricing framework as (a) a paper-faithful academic reference module and (b) the default Greek engine for aggregating option exposures alongside equity exposures in a fund book (buffer/cap defined-outcome funds built from four-leg European FLEX option structures).

### 1.2 Underlying financial theory (one paragraph)
Under "ideal conditions" (constant known rate, geometric Brownian motion with constant variance, no dividends, European exercise, frictionless markets), a continuously rebalanced portfolio of one share long and 1/w₁ options short is instantaneously riskless. No-arbitrage forces its return to equal the risk-free rate, which yields a parabolic PDE for the option value. Solving that PDE with the terminal payoff as boundary condition (via a transformation to the heat equation) gives a closed-form price containing **no expected-return or preference parameters** — the seed of risk-neutral valuation. Because the market is complete under these assumptions, the price is unique and equals the discounted risk-neutral expected payoff: V₀ = e^(−rT)·E^Q[payoff]. The same machinery prices corporate liabilities: levered equity is a call on firm assets struck at debt face value; the risky bond is firm value minus that call, which prices default risk.

### 1.3 What the Python implementation should accomplish
1. **Core pricing:** Vectorized European call/put prices and full analytic Greeks under BS 1973 (no-dividend paper case) and the generalized-carry extension (dividend yield q / cost-of-carry b).
2. **Paper-faithful invariants as tests:** PDE residual ≈ 0 on the closed form; put-call parity; delta = N(d₁); elasticity > 1; monotonicity and limiting behavior.
3. **Corporate-liabilities module:** equity-as-call valuation, risky-bond value, default-risk discount, warrant valuation with dilution (fixed-point iteration).
4. **Exposure translation layer:** delta-adjusted notional, option elasticity Ω, beta scaling of option positions (β_option = Ω·β_underlying), parity-based mark-quality diagnostics.
5. **Research replication:** reproduce the paper's Figure 1 (value curves vs. bounds) and a discrete-vs-continuous delta-hedging simulation demonstrating that hedge risk is second-order and vanishes as rebalancing frequency increases.

### 1.4 Users, inputs, outputs
- **Users:** the desk's quant library (`dlab`) consumers: pricing/validation notebooks, pytest suite, and (Phase 3 of the repo roadmap) a Flask/SQL exposure engine aggregating dollar Greeks across equity and option books.
- **Inputs:** per instrument: spot S, strike K, time to expiry T (years), rate r, volatility σ, carry q (0 in the paper case), right (call/put), style (European), contract multiplier, position quantity. Corporate module: firm asset value V, asset volatility σ_V, debt face value F, debt maturity T.
- **Outputs:** price, GreekVector (Δ, Γ, vega, θ, ρ), elasticity, delta-adjusted notional, parity residuals, diagnostics; plots for Figure-1 replication and hedging simulation.

---

## 2. Research and Source Material

### 2.1 Primary source — reviewed in full
- **Black, Fischer & Scholes, Myron (1973). "The Pricing of Options and Corporate Liabilities." *Journal of Political Economy*, 81(3), pp. 637–654.** Full PDF reviewed in the source conversation. All paper equation numbers below refer to this paper. Key sections: valuation formula derivation (pp. 640–644), CAPM re-derivation (pp. 645–646), puts/American/dividends (pp. 646–648), warrants (pp. 648–649), common stock and bond valuation (pp. 649–652), empirical tests (p. 653).

### 2.2 Referenced inside the paper or conversation — NOT reviewed in this conversation (flag)
- Merton, R.C. (1973). "Theory of Rational Option Pricing." *Bell J. Econ. & Mgmt. Sci.* — source of: American call = European call (no dividends); American put > European put; early exercise only pre-ex-dividend; monotonicity of value in t*, r, v². A separate reference file (`merton_1973_reference.md`) exists in the project; the agent should consult it rather than re-derive. **The dividend-yield "r → r−q" generalization attributed to Merton was asserted in conversation, not derived from a reviewed source.**
- Black & Scholes (1972). "The Valuation of Option Contracts and a Test of Market Efficiency." *J. Finance* 27 — empirical results summarized in the 1973 paper only; underlying data unavailable (see §9.7).
- Stoll (1969) — first statement of put-call parity (European only). Sprenkle (1961), Samuelson (1965), Samuelson & Merton (1969), Thorp & Kassouf (1967) — prior-literature context only; no implementation content.
- Churchill (1963), *Fourier Series and Boundary Value Problems*, p. 155 — heat-equation solution used in the paper's derivation; not needed for implementation (we use the closed form).
- Leland (1985) transaction-cost adjustment, Leisen-Reimer, BAW/Bjerksund-Stensland, Heston (1993), Merton (1976) jumps, Bachelier (1900), Dupire local vol, rough volatility — named in the conversation's "shortcoming → successor" genealogy as routing targets. Covered by other project reference files (`option-pricing-models.md`, `quant_finance_paper_reference.md`, `quant_foundations_reference.md`, `rough_volatility_reference.md`); **out of scope here**.

### 2.3 Established research vs. our interpretations/extensions
- **Established (paper):** Eqs. (1)–(27) as listed in §3; the corporate-liabilities mapping; the dilution treatment of warrants; qualitative empirical findings.
- **Established (standard calculus, not printed in the paper):** Greeks beyond delta (Γ, vega, θ, ρ) derived from Eq. (13); put delta = N(d₁) − 1. Mathematically settled; must still be verified against finite-difference bumps in tests.
- **Our extensions (conversation decisions, to implement):** (i) exposure translation layer (delta-adjusted notional = contracts × multiplier × Δ × S; β_option = Ω·β_underlying from Eq. 15); (ii) parity residual as a data-quality check on DB option marks; (iii) "BS as interpolator" operating doctrine — per-strike implied vols for marking, with American-style positions routed to tree/BAW engines; (iv) PDE-residual unit test; (v) hedging-error simulation.
- **Our heuristics (proposed, §7):** tolerance levels for parity checks; dollar-Greek conventions; credit-spread convenience formula in the corporate module.

---

## 3. Mathematical Framework

### 3.1 Notation and conventions
Paper → modern mapping (use **modern** names in code, document the mapping in docstrings):

| Paper | Modern / code | Meaning | Units |
|---|---|---|---|
| x | `S` | spot price | currency |
| c | `K` | strike | currency |
| t* − t | `T` | time to expiry | **years** (day-count: Unresolved, §7) |
| v | `sigma` | volatility of returns | annualized, decimal (0.20 = 20%) |
| r | `r` | risk-free rate | annualized, **continuous compounding**, decimal |
| — | `q` | carry / dividend yield (0 in paper) | annualized, continuous, decimal |
| w(x,t) | `C` | call value | currency |
| u(x,t) | `P` | put value | currency |
| w₁ = ∂w/∂x | `delta` (Δ) | hedge ratio | dimensionless |
| w₁₁ = ∂²w/∂x² | `gamma` (Γ) | convexity | 1/currency |
| w₂ = ∂w/∂t | calendar-time derivative | note sign: trader "theta" = −w₂ convention must be documented at the API boundary | currency/year |
| N(·), φ(·) | `norm.cdf`, `norm.pdf` | standard normal CDF / PDF | — |

Constraints on inputs: S > 0, K > 0, σ ≥ 0, T ≥ 0; r, q unconstrained in sign (negative rates admissible in the formula even though the paper assumes a constant positive r).

### 3.2 Model dynamics (Assumption b)
Geometric Brownian motion under the physical measure:
```
dS = μ S dt + σ S dW
```
Continuous paths ⇒ the only stochastic term in the option's Itô expansion is first-order in ΔS, which the delta hedge cancels; constant σ ⇒ closed form; lognormal S_T ⇒ N(d) terms. μ never enters the price.

### 3.3 The hedge and the PDE (paper Eqs. 1–8)
- **(1)** Options shorted per share long: `1/w₁`. Equivalently hold Δ = w₁ shares per option.
- **(2)** Hedge equity: `x − w/w₁`.  **(3)** Its change over Δt: `Δx − Δw/w₁`.
- **(4)** Itô expansion: `Δw = w₁Δx + ½ w₁₁ v² x² Δt + w₂ Δt`.
- **(5)** Substituting (4) into (3), the Δx terms cancel: change in equity = `−(½ w₁₁ v² x² + w₂) Δt / w₁` — deterministic.
- **(6)** Riskless ⇒ must earn r: `−(½ w₁₁v²x² + w₂)Δt/w₁ = (x − w/w₁) r Δt`.
- **(7)** **Black-Scholes PDE:** `w₂ = r w − r x w₁ − ½ v² x² w₁₁`. Modern form: ∂C/∂t + ½σ²S²C_SS + rS·C_S − rC = 0.
- **(8)** Terminal condition: `w(x, t*) = max(x − c, 0)`.
Equations (9)–(12) transform (7)+(8) into the heat equation y₂ = y₁₁ and solve it; **implementation uses the resulting closed form directly — do not implement the transform.** The PDE itself is retained as a *test* (§9.3).

### 3.4 Closed-form prices
**Paper case (q = 0), Eq. (13):**
```
C = S·N(d₁) − K·e^(−rT)·N(d₂)
d₁ = [ ln(S/K) + (r + σ²/2)·T ] / (σ·√T)
d₂ = [ ln(S/K) + (r − σ²/2)·T ] / (σ·√T) = d₁ − σ√T
```
**European put, Eq. (27):** `P = K·e^(−rT)·N(−d₂) − S·N(−d₁)`.
**Put-call parity, Eq. (25) (derived in-paper, European only):** `C − P = S − K·e^(−rT)`.

**Generalized-carry extension (Merton; NOT in the paper — flag in docstrings):**
```
C = S·e^(−qT)·N(d₁) − K·e^(−rT)·N(d₂),   d₁ = [ln(S/K) + (r − q + σ²/2)T]/(σ√T),  d₂ = d₁ − σ√T
P = K·e^(−rT)·N(−d₂) − S·e^(−qT)·N(−d₁)
Parity with carry:  C − P = S·e^(−qT) − K·e^(−rT)
```
Cost-of-carry unification (from the project's model doc): b = r (paper case), b = r − q (dividend payer/index), b = 0 (futures/Black-76), b = r − r_f (FX).

### 3.5 Greeks
**In-paper:** Eq. (14): `Δ_call = w₁ = N(d₁)` (q = 0). Generalized: `Δ_call = e^(−qT)N(d₁)`, `Δ_put = e^(−qT)(N(d₁) − 1)`.
**Standard derivations from (13) (established calculus, not printed in the paper):**
```
Γ      = e^(−qT)·φ(d₁) / (S·σ·√T)                      (same for call and put)
vega   = S·e^(−qT)·φ(d₁)·√T                            (per 1.00 of σ; divide by 100 for per-vol-point)
θ_call = −S·e^(−qT)·φ(d₁)·σ/(2√T) − r·K·e^(−rT)·N(d₂) + q·S·e^(−qT)·N(d₁)     (per year; calendar sign convention — document)
ρ_call = K·T·e^(−rT)·N(d₂);     ρ_put = −K·T·e^(−rT)·N(−d₂)
```
All analytic Greeks must be cross-checked against central-difference bumps with **relative** bump sizes (e.g., 1e−4·S for spot) — a catalogued bug class in prior reference code was absolute bumps on large spots.

### 3.6 Elasticity and option beta (Eqs. 15–21)
- **Elasticity:** `Ω = S·Δ/C = x·w₁/w`, the % option move per % stock move. **Paper result: Ω > 1 always** — an option is always more volatile than its stock.
- **Eq. (15):** `β_option = Ω · β_underlying`. (The paper's CAPM re-derivation, Eqs. 16–21, substitutes CAPM expected returns into the Itô expansion; the risk-premium terms cancel and PDE (7) reappears — implement nothing, but note it as the theoretical license for using Ω to beta-scale option exposures.)

### 3.7 Corporate liabilities as options (pp. 649–652)
Let V = firm asset value, σ_V = asset-return volatility, F = face value of pure-discount debt maturing at T:
```
Equity       E = BS_call(S=V, K=F, T, r, σ=σ_V, q=0)
Risky bond   D = V − E
Default-risk discount = F·e^(−rT) − D          (riskless bond value minus risky bond value)
```
Paper-stated comparative statics to verify numerically: D rises less than proportionally in F; higher leverage (V fixed) transfers value from bondholders to stockholders. **Limitation stated in the paper:** coupon bonds make equity a *compound option*, and formula (13) **cannot** be used even as an approximation there (an option's return variance is not constant). The module must refuse or clearly flag coupon-bond inputs.
*Convenience output (our proposal, not in paper):* implied credit spread `s = −(1/T)·ln(D / (F·e^(−rT)))` — mark Proposed (§7).

### 3.8 Warrant valuation with dilution (pp. 648–649)
Paper construction (doubling case): treat warrants as options on the firm's **equity** (all stock + all warrants) at **half** the stated strike, with σ measured on equity returns; a share-in-equity = (stock value + warrant value)/(2 × shares outstanding). Generalization to arbitrary dilution is sanctioned by the paper ("a similar modification…") but the general formula is not printed — implement as: warrants on equity at strike scaled by post-exercise ownership fraction, with the circularity (warrant value appears on both sides via equity value) resolved by **fixed-point iteration** (§6.4). Mark the general-ratio formula Proposed.

### 3.9 Timing, units, boundary behavior
- T in **years**; all rates/vols annualized; prices in instrument currency; value dates and day-count are Unresolved (§7).
- Boundary/limiting values (used as both edge-case handling and tests):
  - T → 0: C → max(S − K, 0); P → max(K − S, 0).
  - σ → 0 (T > 0): C → max(S·e^(−qT) − K·e^(−rT), 0) (deterministic forward); analogously for puts.
  - S → ∞: C → S·e^(−qT) − K·e^(−rT), Δ → e^(−qT); S → 0: C → 0.
  - No-arbitrage bounds (paper's Fig. 1 lines A and B, q = 0): `max(S − K·e^(−rT), 0) ≤ C ≤ S`.
  - Monotonicity (paper, citing Merton): C strictly increasing in each of T, r, σ², approaching S in the limit.

### 3.10 Numerical methods required
- Standard normal CDF/PDF: `scipy.stats.norm` (or `scipy.special.ndtr` for speed). Adequate double-precision accuracy for |d| ≲ 8; beyond that N saturates to 0/1 — acceptable for pricing; if tail precision ever matters use `log_ndtr` (Proposed).
- Vectorization: all formulas broadcast over numpy arrays of (S, K, T, σ, r, q).
- Guarded evaluation: compute `ln(S/K)` only for S, K > 0; branch to limiting formulas when `σ·√T` underflows a threshold (e.g., < 1e−12) instead of dividing by ~0.
- Fixed-point iteration (warrants): damped iteration or Brent on the scalar equity-value equation; convergence tolerance 1e−10 on value, iteration cap with failure diagnostics.
- Central finite differences (for Greek verification and the PDE-residual test): relative bumps; second derivatives via standard 3-point stencil.

---

## 4. Figures, Charts, and Graphics

### 4.1 Paper Figure 1 — "The relation between option value and stock price" (p. 638)
- **Demonstrates:** call value as a function of S for successively shorter maturities (curves T₁, T₂, T₃) trapped between the upper bound A (the 45° line C = S) and lower bound B (C = max(S − K, 0)); convexity of the value curve; decay toward intrinsic value as maturity shrinks. Exercise price K = $20; S-axis $0–$40.
- **Variables/relationships:** C(S; T, r, σ, K=20) for three T values; bounds independent of T.
- **Reproduction recipe:** S grid 0.01…40 (dense), plot line A: y = S; line B: y = max(S − 20, 0); three BS call curves for three maturities. **The paper does not state the r, σ, T values used to draw its curves** (footnote 4 says the figures are "purely for illustrative purposes… not an option on any actual security"), so choose and label representative values (e.g., r = 5%, σ = 30%, T ∈ {1.5, 0.75, 0.25}y) — the qualitative shape, not the exact curves, is the replication target. **Do not treat any pixel-read value from the figure as data.**
- **Required inputs:** the Phase-1 pricer only.

### 4.2 Worked hedging illustration (pp. 641–642) — numbers table, not a figure
Stock $15, option $5, slope w₁ = ½ ⇒ long 1 share, short 2 options; equity $5. Unrebalanced, a ±$5 stock move takes equity to ≈ $4.25 in *either* direction (direction-independent loss), offset over time by option decay. **Footnote 4 explicitly marks these numbers illustrative** — they correspond to no real parameter set and are **not** validation targets. The hedging simulation (§6.5 / Phase 4) reproduces the *phenomena* (direction-independent second-order loss; risk → 0 with rebalancing frequency), not these numbers.

### 4.3 Graphics that cannot be replicated
- The 1972 empirical-test results (buyer overpayment, variance-underweighting) summarized on p. 653: underlying option dataset is proprietary/unavailable; qualitative claims only. No charts exist for them in the paper.
- No other figures appear in the paper. The conversation itself produced no original charts; the project file `greek_attribution_template.png` was not discussed in this conversation and is out of scope here.

---

## 5. Proposed Python Architecture

### 5.1 Repository context (critical)
The target repo is `derivatives-lab` (package `dlab`, Python 3.11+, numpy/scipy only inside model code, pandas confined to the application layer, tests run as `python -m pytest`). **A generalized Black-Scholes pricer with analytic Greeks, implied-vol inversion, and a parity/convergence test suite already shipped in repo Phase 1 (`dlab/models/black_scholes.py` per DESIGN.md).** The first implementation task is therefore an **audit, not a rewrite**: diff the existing module against §3 of this spec, close gaps, and add the genuinely new modules below. Do not create a parallel BS implementation.

### 5.2 Module layout (new or extended; follows the repo's one-pricing-contract design)
```
src/dlab/
├── models/
│   └── black_scholes.py        # EXISTS — audit vs §3; ensure: generalized carry (q/b), guarded
│                               #   σ√T→0 and T→0 branches, put delta, documented theta sign
├── corporate/                  # NEW subpackage — the "corporate liabilities" half of the paper
│   ├── structural.py           # equity_as_call(V, F, T, r, sigma_V) -> E, D, default_discount
│   │                           #   (+ Proposed: implied credit spread); refuses coupon-bond inputs
│   └── warrants.py             # diluted warrant valuation; fixed-point solver with diagnostics
├── exposure/                   # NEW subpackage — conversation's fund-exposure translation layer
│   ├── translate.py            # delta_notional(position, greeks, S), elasticity(S, delta, price),
│   │                           #   beta_scale(elasticity, beta_underlying)   [Eq. 14/15 layer]
│   └── quality.py              # parity_residual(C, P, S, K, r, q, T) + tolerance policy; bound
│                               #   checks max(S·e^{-qT}−K·e^{-rT},0) ≤ C ≤ S·e^{-qT}
├── research/                   # NEW — paper-replication layer (academic-reference pillar)
│   └── bs1973.py               # figure1(), hedging_simulation(); imports models + dlab MC paths
└── tests/
    ├── test_bs1973_paper.py    # NEW — PDE residual, Eq.14 delta, Ω>1, limits, monotonicity
    ├── test_corporate.py       # NEW — comparative statics of §3.7, warrant fixed point
    └── test_exposure.py        # NEW — translation identities, parity-residual behavior
```

### 5.3 Core data structures (reuse, don't reinvent)
- `Option` dataclass (style, right, K, T, multiplier) and `Market` dataclass (S, r, q or b, sigma) from `dlab.core` — extend only if a required field is missing.
- `PricingResult` (price, greeks, stderr=None, diagnostics) — corporate and exposure functions should return plain dataclasses in the same spirit: `StructuralResult(equity, bond, default_discount, credit_spread, diagnostics)`, `ExposureRow(delta_notional, elasticity, beta_adjusted_notional, parity_residual)`.
- Everything broadcasts over numpy arrays; scalar in ⇒ scalar out.

### 5.4 Dependencies and reuse
- `numpy`, `scipy` only in library code; `matplotlib` allowed inside `research/` and sandbox scripts; `pytest` for tests.
- `research/bs1973.hedging_simulation` must reuse the existing `dlab.models.monte_carlo` GBM path engine (seeded `numpy.random.Generator`) rather than rolling its own paths.
- The exposure layer is deliberately model-agnostic: it consumes a `GreekVector` regardless of which pricer produced it, so Phase-3 (repo roadmap) book aggregation can route American positions through binomial/BAW and still flow through the same translation functions.

---

## 6. Implementation Logic

### 6.1 Algorithm: generalized BS price + Greeks (audit/extend)
- **Inputs:** arrays S, K, T, σ, r, q; right.
- **Process:** compute moneyness ln(S/K); if σ√T below threshold or T == 0, return limiting values (§3.9) with Greeks defined by the limit (Δ → e^(−qT)·1{S·e^(−qT) > K·e^(−rT)} as σ√T → 0; Γ, vega → 0); else compute d₁, d₂ once and evaluate price and all Greeks from them (φ(d₁) computed once, shared).
- **Outputs:** `PricingResult`.
- **Edge cases:** S ≤ 0 or K ≤ 0 → ValueError; σ < 0 or T < 0 → ValueError; NaN propagation documented.
- **Stability/performance:** single pass, no Python loops; d values beyond ±8 saturate N — acceptable.
- **Validation:** §9 invariants; golden values; bump-vs-analytic Greeks.

### 6.2 Algorithm: parity-based mark-quality check (conversation decision)
- **Inputs:** matched European C, P marks with shared (S, K, T), plus r, q.
- **Process:** residual = C − P − S·e^(−qT) + K·e^(−rT). Flag |residual| > tolerance.
- **Outputs:** residual array + boolean flags + summary stats.
- **Edge cases:** American-style pairs must be excluded or flagged "parity not applicable — early-exercise premium" (the paper is explicit that parity is European-only); unknown dividend treatment inflates residuals — report q used.
- **Tolerance policy is Proposed (§7):** default to max(abs_floor, k × quoted spread) with abs_floor and k configurable; desk calibration required.
- **Validation:** residual ≡ 0 (to 1e−12) when C and P are generated by the model itself.

### 6.3 Algorithm: structural (corporate-liability) valuation
- **Inputs:** V, σ_V, F, T, r.
- **Process:** E = BS call(V, F, T, r, σ_V, q=0); D = V − E; discount = F·e^(−rT) − D; (Proposed) spread = −ln(D/(F·e^(−rT)))/T.
- **Edge cases:** D ≤ 0 impossible for V > 0 (E < V always since N(d₁) < 1 and the subtracted term > 0 — assert anyway); deep-insolvency V ≪ F·e^(−rT) → E → 0, D → V; spread undefined if D ≤ 0 → return inf with diagnostic.
- **Observability caveat (must appear in docstrings):** V and σ_V are not directly observable for real firms; the KMV-style simultaneous-equation inversion from equity value/vol was **not** part of this conversation and is out of scope — inputs are taken as given.
- **Validation:** comparative statics of §3.7; E + D ≡ V exactly; discount ≥ 0; discount → 0 as σ_V → 0 or F → 0.

### 6.4 Algorithm: warrant valuation with dilution (fixed point)
- **Inputs:** shares n, warrants m (1 share each), stated strike c, stock price, σ on equity, T, r.
- **Process (paper's doubling case generalized — Proposed):** equity value Q = n·S_stock + m·W; per-share-of-equity value and scaled strike per §3.8; W appears on both sides ⇒ iterate W⁽ᵏ⁺¹⁾ = f(W⁽ᵏ⁾) from W⁽⁰⁾ = unadjusted BS value; damp if oscillating; or solve g(W) = W − f(W) = 0 with Brent on [0, S_stock].
- **Outputs:** W, iterations, residual.
- **Edge cases:** m → 0 must reproduce the plain BS value; non-convergence → diagnostic failure, never silent.
- **Validation:** m→0 limit; monotone decrease of W in m (dilution hurts); doubling case reproduces the paper's verbal construction (option on equity at half strike).

### 6.5 Algorithm: hedging simulation (research replication)
- **Inputs:** GBM parameters (μ, σ), hedge rebalancing frequencies (e.g., daily/hourly/×10), seeded path count.
- **Process:** short 1 option, hold Δ_t shares, cash accrues at r; roll to expiry; record terminal hedging P&L distribution per frequency.
- **Outputs:** P&L std vs. Δt plot/table; demonstration targets: (i) std → 0 as Δt → 0 (paper's continuous-hedge claim); (ii) P&L is **independent of μ** across drift settings (the paper's punchline); (iii) unhedged-interval loss is direction-independent and second-order (Fig./example phenomena, §4.2).
- **Validation:** slope of log(std) vs log(Δt) ≈ ½ (discrete-hedging error ~ √Δt — standard result; mark as expected, verify empirically).

### 6.6 Separation of established vs. heuristic
Established: 6.1, 6.3 core identities, parity residual formula, fixed-point *existence* of the paper's warrant construction. Heuristic/Proposed: tolerance policies (6.2), general dilution formula and solver details (6.4), credit-spread output (6.3), simulation parameter choices (6.5).

---

## 7. Assumptions and Open Questions

### Confirmed (established in conversation/source)
1. Scope = BS 1973 paper + its corporate-liabilities application + exposure translation; successor models out of scope here.
2. Delta-adjusted notional = contracts × multiplier × Δ × S is the fund's equity-equivalent convention; β_option = Ω·β_underlying for beta-adjusted views.
3. Parity (European only) is adopted as a DB mark-quality diagnostic.
4. Operating doctrine: BS with per-strike implied vols for European vanillas/Greeks; American-style positions route to tree/BAW engines (exist in repo); escalation beyond BS only where surface-consistent dynamics matter.
5. The PDE (7), delta = N(d₁), Ω > 1, bounds, monotonicity, and limiting behavior are mandatory test invariants.
6. Formula (13) must NOT be applied to compound options (coupon-bond equity) — hard refusal/flag.
7. Repo conventions: conceptual sign-off before code; `python -m pytest`; numpy/scipy only in models; vectorized; seeded randomness.

### Proposed (reasonable, needs validation)
1. Day-count ACT/365F for T; continuous compounding for r, q.
2. `scipy.special.ndtr`/`norm.cdf` for N; saturation beyond |d| ≈ 8 accepted.
3. Parity tolerance = max(abs_floor, k × spread), configurable.
4. Credit-spread convenience output in the structural module.
5. General-ratio warrant dilution formula + Brent/fixed-point solver.
6. Dollar-Greek display conventions (e.g., Γ$ per 1% move = Γ·S²·0.01) — proposal only; desk convention to confirm.
7. Benchmark golden value: S=100, K=100, r=5%, σ=20%, T=1, q=0 ⇒ C ≈ 10.4506 (well-known textbook value — **verify independently at implementation time**, it is not from the paper).

### Unresolved (could materially change implementation)
1. **σ source for production Greeks:** implied (per-strike, from chains) vs. historical — flagged "decide early" in conversation; affects every downstream exposure number. Interim: accept σ as input, no internal sourcing.
2. **Rate input:** scalar r vs. tenor-matched curve; source (e.g., box-spread-implied vs. OIS — a live debate in the project's variance-swap thread).
3. **Dividend handling for real underlyings:** continuous q vs. discrete dividends (SPY ex-div schedule matters for the fund's FLEX structures).
4. **DB schema / Flask contract** for positions and marks feeding the exposure layer (repo Phase 3) — not specified anywhere in this conversation.
5. **Contract multiplier & quantity sign conventions** across the book (FLEX specifics).
6. **Corporate module purpose:** academic-reference only, or production use (which would require the V/σ_V inversion explicitly excluded in 6.3)?
7. Exact overlap with the existing Phase-1 `black_scholes.py` — unknown until the audit (5.1); gaps found there may add tasks.

**Do not silently fill these gaps; surface them in the audit report (§10).**

---

## 8. Implementation Priorities

### Phase 1 — Minimal working implementation
**Deliverables:** audit report on existing `dlab/models/black_scholes.py` vs §3 (gap list); any gap-fix patches (guarded limits, put delta, generalized carry, theta sign documentation); `exposure/translate.py` + `exposure/quality.py` with parity residual.
**Acceptance:** all existing repo tests still green; new unit tests for translation identities pass; parity residual ≡ 0 on model-generated pairs; scalar and array inputs both work.

### Phase 2 — Mathematical and statistical validation
**Deliverables:** `test_bs1973_paper.py` encoding the paper's invariants (§9.2–9.4) including the PDE-residual test; analytic-vs-bump Greek agreement; golden-value checks.
**Acceptance:** every invariant passes across a moneyness × maturity × vol lattice (e.g., S/K ∈ [0.5, 2], T ∈ [1/365, 3], σ ∈ [0.05, 0.8]); PDE residual < 1e−6 in relative terms away from the σ√T guard; bump Greeks within 1e−6 relative of analytic.

### Phase 3 — Extensions
**Deliverables:** `corporate/structural.py`, `corporate/warrants.py` with tests; credit-spread output behind a flag; wiring of exposure translation to the existing implied-vol solver (per-strike IV workflow demo in a sandbox script).
**Acceptance:** §6.3/§6.4 validations pass; coupon-bond refusal tested; warrant m→0 limit exact to 1e−10; sandbox demo runs end-to-end on synthetic chain data.

### Phase 4 — Research replication, visualization, reporting
**Deliverables:** `research/bs1973.py` — Figure-1 reproduction (labeled as illustrative parameters) and the hedging simulation with its three demonstration targets (§6.5); a short results note appended to `quant_finance_foundations.md`'s CHANGELOG.
**Acceptance:** figure renders with bounds A/B and three maturity curves; simulation shows log-log slope ≈ 0.5 ± 0.1 of hedge-P&L std vs Δt and μ-invariance within Monte Carlo error (seeded, reproducible).

---

## 9. Verification and Testing

### 9.1 Unit tests
Pricing (call/put, q = 0 and q > 0), each Greek, parity residual, elasticity, structural outputs, warrant solver, translation functions — scalar and broadcast array forms; input-validation errors.

### 9.2 Invariants and mathematical identities (the heart of the suite)
1. **Put-call parity:** C − P − S·e^(−qT) + K·e^(−rT) = 0 to 1e−12 for model prices (Eq. 25).
2. **PDE residual:** finite-difference w₂, w₁, w₁₁ of the closed form satisfy Eq. (7) to tight tolerance — the derivation-level test.
3. **Delta identity:** analytic Δ equals N(d₁)·e^(−qT) and equals bumped ∂C/∂S.
4. **Bounds:** max(S·e^(−qT) − K·e^(−rT), 0) ≤ C ≤ S·e^(−qT); 0 ≤ Δ_call ≤ e^(−qT); −e^(−qT) ≤ Δ_put ≤ 0; Γ, vega ≥ 0.
5. **Elasticity:** Ω = SΔ/C > 1 for all tested calls (paper claim).
6. **Monotonicity:** C nondecreasing in T, r, σ (q = 0 case, per Merton via the paper); strictly increasing away from boundaries.
7. **Symmetry:** N(−d) = 1 − N(d) consistency between Eq. (13) and Eq. (27) — put priced directly equals put via parity.
8. **Structural:** E + D = V exactly; default discount ≥ 0, → 0 as σ_V → 0 or F → 0; leverage comparative statics (§3.7).

### 9.3 Numerical sanity checks and edge cases
T = 0; σ = 0; σ√T = 1e−15 (guard branch); deep ITM/OTM (|d| > 10); K or S near 0 (reject at ≤ 0); negative r and negative q; T = 1/365 with high σ; very long T (30y) — no NaN/inf except documented saturations.

### 9.4 Benchmarks
- Golden value §7-Proposed-7 (verify independently before freezing).
- Cross-model (already repo doctrine): CRR/FDM/MC convergence to this closed form in the European/GBM limit — reuse existing convergence tests as regression protection for any gap-fix patches.

### 9.5 Research results usable as validation targets
Only qualitative: Figure-1 geometry, hedging-example phenomena, structural comparative statics. The paper prints **no numeric option-value tables**.

### 9.6 Exact replication impossible
The 1972 empirical findings (buyer overpayment; variance-effect underweighting): proprietary 50-year-old OTC option data; qualitative citation only. Figure 1's exact curves: parameters unstated (footnote 4). Paper-example dollar figures: explicitly illustrative.

---

## 10. Coding Agent Handoff

### 10.1 Execution order
1. Read this spec fully; read `DESIGN.md`, `ROADMAP.md`, `option-pricing-models.md` §§1–2, and `quant_finance_foundations.md` (Black-Scholes section) in the repo/project.
2. **Audit** existing `dlab/models/black_scholes.py` + its tests against §3; produce a written gap report (file: `docs/audits/bs1973_audit.md`). STOP for human review if gaps imply breaking API changes.
3. Implement Phase 1 deliverables; run full repo suite (`python -m pytest`).
4. Implement Phase 2 invariant suite; fix anything it catches.
5. Implement Phase 3 (corporate + warrants + IV wiring demo).
6. Implement Phase 4 (research replication) last.
7. Update CHANGELOG entries in the touched reference markdown files (project convention: every substantive change is logged).

### 10.2 Critical dependencies
Existing `dlab.core` dataclasses and `PricingResult` contract; existing MC path engine (for §6.5); existing implied-vol solver (for the per-strike-IV demo); scipy/numpy only in library code; Windows note — always `python -m pytest`, never bare `pytest`.

### 10.3 Major technical risks
- Divergence between this spec and the already-shipped BS module (mitigated by the audit-first rule).
- Silent misuse of European formulas on American/dividend-paying instruments at the exposure layer — enforce style checks and parity-applicability flags.
- σ√T guard thresholds chosen poorly → Greeks discontinuous near expiry (0DTE positions are a known downstream concern); test the guard boundary explicitly.
- Warrant fixed-point non-convergence on extreme dilution — must fail loudly.
- Theta sign-convention confusion between calculus w₂ and trader theta — document at API boundary and test both.

### 10.4 Decisions requiring human review (blockers)
All seven **Unresolved** items in §7, plus: parity tolerance defaults, dollar-Greek conventions, and whether the credit-spread output ships. Per project rule, **no repo-touching code is generated before explicit sign-off** on this spec and the audit report.

### 10.5 Definition of completion
All four phases' acceptance criteria met; full repo test suite green; audit report + gap fixes merged; new modules documented with paper-equation references in docstrings; Figure-1 and hedging-simulation artifacts reproducible from a seeded script; CHANGELOG entries written; open Unresolved items either resolved by the human or explicitly carried as documented limitations.

---

*Spec drafted 2026-11-22 from the Black-Scholes (1973) study conversation. Source paper equation numbers preserved throughout. Suggested location: repo root or `docs/specs/`.*
