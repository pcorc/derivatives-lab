# SPEC_black_scholes_1973.md — Technical Implementation Specification

**Target repo:** `derivatives-lab` (package `dlab`), Python 3.11+, GitHub-hosted
**Audience:** AI coding agent operating in VS Code (with human review gates — see §10)
**Source conversation:** study of Black & Scholes (1973) "The Pricing of Options and Corporate Liabilities" (full paper reviewed), with layered summaries, assumptions deep-dive, and model-landscape analysis. Companion reference file in repo: `quant_finance_foundations.md`.
**Status:** DRAFT — pending human sign-off on open design decisions (§7 Unresolved, §10 Human review)

**CHANGELOG**
- 2026-11-22: Initial draft from the Black-Scholes 1973 study conversation.

---

## 1. Project Objective

### 1.1 Problem being solved

`dlab` is a quant finance library that serves two purposes: an academic reference architecture built up from primary sources, and a practical pricing/exposure engine for defined-outcome (buffer/cap) funds built from four-leg European FLEX option structures on SPY. Black-Scholes (1973) is the foundational paper of the pricing pillar.

**Critical framing: `dlab` already ships a Black-Scholes pricer.** Phase 1 of the library is complete (v0.2.0, 43 passing tests) and includes `models/black_scholes.py` with generalized carry, analytic Greeks, implied-vol inversion (`vol/implied.py`), and rational-bounds diagnostics. **This spec is therefore NOT a greenfield "implement Black-Scholes" task.** It is four things:

1. **Audit module (paper-fidelity pass):** verify the existing BS implementation against the 1973 paper's exact equations, boundary conditions, comparative statics, and derivation-level invariants; document any divergences (deliberate generalizations vs. bugs).
2. **Corporate-liabilities module (new):** implement the second half of the paper's title — equity as a call on firm assets, risky-bond valuation, the default-risk discount, and the warrant-dilution adjustment. This is new scope not covered by the existing pricer.
3. **Exposure-translation module (new):** the practical layer connecting the paper to fund operations — delta-equivalent exposure, elasticity, and beta-adjusted exposure for option positions, designed as the computational core that the Phase 3 SQL/Flask exposure engine will call.
4. **Paper-replication module (new):** programmatic reproduction of the paper's Figure 1 and hedging illustration, for the reference-architecture pillar.

### 1.2 Underlying theory (summary; full math in §3)

If options are correctly priced, no sure profit is possible from long/short combinations of an option and its stock. A position long one share and short 1/w₁ options (w₁ = ∂w/∂x, the delta) is locally riskless; continuously rebalanced, it is exactly riskless and must earn the risk-free rate r. Equating the hedged position's drift with r times its equity yields a parabolic PDE. Solving it with the option's payoff as terminal condition — via a change of variables to the heat equation — gives the closed-form valuation. The stock's expected return μ cancels in the derivation: valuation is preference-free, the seed of risk-neutral (Q-measure) pricing. Because levered equity is itself a call on firm assets with strike equal to debt face value, the same formula prices corporate securities and default risk.

Measure discipline (library-wide provenance rule): everything in this spec is **Q-measure** pricing. P-measure forecasting (GARCH etc.) lives on the other side of the library's two-pillar architecture; the variance risk premium is the seam. Every output number must be labelable Q or P.

### 1.3 What the Python implementation should accomplish

- Confirm (or fix) that the shipped BS pricer reproduces eq. (13)/(27) of the paper exactly in the zero-dividend special case, including degenerate limits.
- Price levered equity, risky debt, the default discount, and (optionally) the implied credit spread from firm-level inputs (V, F, T, r, σ_V).
- Apply the warrant-dilution adjustment of the paper.
- Translate option positions into delta-equivalent, gamma, elasticity, and beta-adjusted exposures, vectorized over a book.
- Reproduce Figure 1 of the paper and the hedging illustration as runnable examples.
- Encode the paper's structural invariants as pytest tests (see §9).

### 1.4 Users, inputs, outputs

- **Users:** the desk (Patrick + small team) for exposure reporting; the library itself as reference architecture; the Phase 3 exposure engine as a downstream consumer.
- **Inputs:** per-position option specs (right, strike, expiry, multiplier, contract count, underlying id), market data (spot, r, carry q, per-position implied vol), firm-level inputs for the structural module (V, F, T, σ_V), underlying betas (supplied externally) for beta-adjusted exposure.
- **Outputs:** `PricingResult` objects (existing contract); exposure rows (per-position and aggregated dollar deltas/gammas, elasticity, beta-adjusted exposure); structural valuations (E, D, discount, spread); matplotlib figures for replication; an audit report (markdown).

---

## 2. Research and Source Material

### 2.1 Fully reviewed (primary source for this spec)

- **Black, F., and Scholes, M. (1973). "The Pricing of Options and Corporate Liabilities." *Journal of Political Economy* 81(3): 637–654.** Complete paper reviewed as attached PDF. All equation numbers below refer to this paper. Sections: prior literature critique; the seven "ideal conditions"; hedging derivation of the PDE (eqs. 1–8); heat-equation solution (eqs. 9–12); the valuation formula (eq. 13); delta (eq. 14); CAPM alternative derivation (eqs. 15–21); puts and parity (eqs. 22–27); dividends and early exercise; warrant valuation with dilution; common stock and bond valuation; compound options; empirical tests summary.

### 2.2 Cited in the paper but NOT reviewed in this conversation

Flag: contents known only via the paper's characterization and standard literature knowledge; do not treat details as verified.

- Merton, R.C. (1973). "Theory of Rational Option Pricing." *Bell J. Econ. and Management Sci.* — relied on for: no early exercise of American calls absent dividends; American put > European put; comparative statics (value increasing in t\*, r, v², approaching S); inadequacy of dividend strike-adjustment. **The repo contains `merton_1973_reference.md`; the coding agent may consult it, but this spec does not depend on it.**
- Black & Scholes (1972). "The Valuation of Option Contracts and a Test of Market Efficiency." *J. Finance* 27 — empirical results summarized in §4.4/§9.7.
- Sprenkle (1961); Boness (1964); Ayres (1963); Samuelson (1965); Baumol–Malkiel–Quandt (1966); Chen (1970); Samuelson & Merton (1969); Thorp & Kassouf (1967) *Beat the Market*; Stoll (1969) (put-call parity attribution, European-only caveat); Churchill (1963) *Fourier Series and Boundary Value Problems* (heat-equation solution, p. 155); McKean (1969) *Stochastic Integrals*; Modigliani & Miller (1958); Miller & Modigliani (1961); Fama (1970); Sharpe (1964, 1970); Lintner (1965); Mossin (1966); Treynor (1961a,b).

### 2.3 Discussed in the conversation (model landscape) but NOT reviewed

These were invoked to map each BS assumption failure to its successor model. They are context, not implementation targets of this spec: Cox–Ross–Rubinstein (1979) binomial; Barone-Adesi–Whaley; Merton (1976) jump-diffusion; Bates; Dupire (1994) local vol; Heston (1993); Hagan et al. (2002) SABR; Gatheral–Jaisson–Rosenbaum rough volatility; Leland (1985) transaction-cost vol adjustment; Black (1976) futures-options model; Hull-White / HJM; post-2008 OIS/multi-curve/XVA. Several already have `dlab` implementations (binomial, BAW/BjS, Merton JD, Heston) or repo reference files (`heston_1993_reference.md`, `sabr_hagan_2002_reference.md`, `option-pricing-models.md`, `stochastic-volatility-models.md`).

### 2.4 Established findings vs. our interpretations

**Established (in the paper):** the PDE and formula set; μ-independence; delta = N(d₁); elasticity > 1; put-call parity (eq. 25); equity-as-call / bond = V − call; dilution adjustment; compound-option framing of coupon bonds; the maturity-scaling property (maturity enters only multiplied by r or v²).

**Standard literature, not in the paper (label as such in docstrings):** risk-neutral expectation form C = e^(−rT)·E_Q[max(S_T−K,0)]; closed-form Γ, vega, θ, ρ (only delta is printed in the paper); Merton continuous dividend-yield extension (replace S with S·e^(−qT)); implied volatility as a quoting convention; the volatility smile as evidence of assumption failure.

**Our proposed practice (conversation decisions, not literature):** "wrong model, right vol" — use BS + per-strike market implied vol for portfolio-wide Greeks; decision heuristic matching model to instrument/maturity/job; the exposure-translation design in §5–§6; treating put-call parity as a marks data-integrity check.

### 2.5 Known paper typographical issues (handle in audit)

- Eq. (27) as printed shows the put's discount factor as `ce^{−rt*}N(−d₂)`; consistency with eqs. (13)/(25)/(26) requires `c·e^{r(t−t*)}·N(−d₂)` (i.e., K·e^(−rT)). Implement the corrected form.
- Figure 1's line B is drawn as intrinsic value S−K; the tighter rational lower bound for a European call is S − K·e^(−rT). Replicate the figure as drawn, but the diagnostics module should use the tighter bound.

---

## 3. Mathematical Framework

### 3.1 Notation and conventions

| Paper | Modern (`dlab`) | Meaning | Units / convention |
|---|---|---|---|
| x | S | spot price | currency |
| c | K | strike | currency |
| t\* − t | T (τ) | time to expiry | **years** (proposed: ACT/365 fixed — see §7) |
| v | σ | volatility of returns | annualized, decimal |
| r | r | short rate | annualized, **continuous compounding** |
| — | q | carry / dividend yield | annualized, continuous (Merton extension; q=0 recovers the paper) |
| w(x,t) | C(S,t) | European call value | currency |
| u(x,t) | P(S,t) | European put value | currency |
| w₁ | Δ | ∂C/∂S | dimensionless |
| w₁₁ | Γ | ∂²C/∂S² | 1/currency |
| w₂ | ∂C/∂t | calendar-time derivative | currency/year (note sign vs. trading θ = −∂C/∂t convention; existing `dlab` documents θ sign at the API boundary — audit must confirm) |
| N(·) | Φ(·) | standard normal CDF | — |
| — | φ(·) | standard normal PDF | — |

### 3.2 Dynamics and the seven ideal conditions

Underlying follows geometric Brownian motion (assumption b): dS = μS dt + σS dW, giving lognormal S_T with constant variance rate σ². The full assumption set: (a) constant known r; (b) GBM, constant σ²; (c) no dividends; (d) European exercise; (e) no transaction costs; (f) unlimited borrowing at r; (g) frictionless shorting with full proceeds. Each assumption's significance and the successor model it spawned are documented in `quant_finance_foundations.md` (assumptions deep-dive section) and summarized in §2.3.

### 3.3 Derivation chain (what the audit must trace)

- **Eq. (1):** hedge = short 1/w₁ options per share long (equivalently hold Δ shares per short option).
- **Eqs. (2)–(3):** position equity x − w/w₁; its change Δx − Δw/w₁.
- **Eq. (4) (Itô):** Δw = w₁Δx + ½w₁₁v²x²Δt + w₂Δt. The ½Γσ²S² term exists because Brownian quadratic variation accrues at σ²dt.
- **Eqs. (5)–(6):** substituting (4) into (3), the Δx terms cancel exactly (that is what the ratio was chosen to do); μ leaves with them. Riskless ⇒ return = r·(equity)·Δt.
- **Eq. (7), the Black-Scholes PDE:** w₂ = rw − rxw₁ − ½v²x²w₁₁. Modern form:
  ∂C/∂t + ½σ²S²·∂²C/∂S² + rS·∂C/∂S − rC = 0.
- **Eq. (8):** terminal condition w(x,t\*) = max(x − c, 0).
- **Eqs. (9)–(12):** substitution reducing (7)+(8) to the heat equation y₂ = y₁₁; solution per Churchill (1963).
- **Eqs. (15)–(21):** CAPM re-derivation. β_w = (xw₁/w)·β_x (eq. 15); substituting CAPM expected returns into the Itô expansion cancels all terms in the market premium and β_x, recovering eq. (7) identically.

### 3.4 Valuation formulas (implementation targets)

**European call (eq. 13), with the q-generalization in brackets:**

C = S·[e^(−qT)]·Φ(d₁) − K·e^(−rT)·Φ(d₂)

d₁ = [ln(S/K) + (r [− q] + ½σ²)T] / (σ√T)
d₂ = d₁ − σ√T

**Delta (eq. 14):** Δ_call = [e^(−qT)]·Φ(d₁). Paper result (q=0): w₁ = N(d₁) exactly.

**European put (eq. 27, corrected form):**

P = K·e^(−rT)·Φ(−d₂) − S·[e^(−qT)]·Φ(−d₁); Δ_put = [e^(−qT)]·(Φ(d₁) − 1).

**Put-call parity (eq. 25):** C − P = S·[e^(−qT)] − K·e^(−rT). Long call + short put replicates a margined stock purchase. European-only (Stoll's analysis applies only there).

**Other Greeks (standard literature; q=0 forms):**
Γ = φ(d₁)/(Sσ√T); vega = S·φ(d₁)·√T; θ_call = −Sφ(d₁)σ/(2√T) − rK·e^(−rT)·Φ(d₂); ρ_call = K·T·e^(−rT)·Φ(d₂). (Audit: confirm existing module's forms and the carry generalization.)

**Elasticity (from eq. 15):** Ω = S·Δ/C = xw₁/w, with Ω > 1 always for calls (paper result: option strictly more volatile than stock). Option β = Ω·β_underlying.

**Structural properties (paper statements → test invariants):**
- μ does not appear in (13).
- T enters only as T·r and T·σ² ⇒ pricing is invariant under T→λT, r→r/λ, σ²→σ²/λ (strike, spot fixed). This is a sharp, cheap property test.
- C is increasing in each of T, r, σ², approaching S in the limit (attributed to Merton 1973).
- Rational bounds: max(S − K·e^(−rT), 0) ≤ C ≤ S.
- American call (q=0) = European call; American put ≥ European put, no closed form (out of scope here; `dlab` already has binomial/FDM/BAW for it).

### 3.5 Corporate liabilities (new module's math)

Setup from the paper: firm with asset value V, single pure-discount debt issue of face F maturing at T, no dividends until debt repaid, constant r, asset-return variance σ_V².

- **Equity** = call on assets: E = BS_call(S=V, K=F, T, r, σ=σ_V, q=0).
- **Debt** = D = V − E.
- **Default-risk discount** = F·e^(−rT) − D ≥ 0 (riskless PV of face minus market value of risky debt).
- **Implied credit spread (our extension, standard practice):** s = −(1/T)·ln(D/F) − r. Label as interpretation, not paper content.
- Paper comparative statics to encode as tests: as F increases (V fixed), D increases less than proportionally; higher leverage or larger dividends shift value from bondholders to stockholders.
- **Compound options:** coupon bonds make equity an option-on-option; the paper states eq. (13) **cannot** be used even as an approximation there (variance of an option's return is not constant). Out of scope — document the boundary; Merton (1974) and CRR are next in the repo's paper registry.

**Warrant dilution (paper's worked rule, generalized):** firm has n shares and m warrants, each warrant converting 1:1 at stated strike K_w. Treat the warrant as an option on the firm's **equity** (all stock + all warrants), with dilution factor λ = n/(n+m):

W = λ · BS_call(S = (n·S_stock + m·W)/n … )

The paper's concrete case (m = n, i.e., exercise doubles share count): warrant = option on a share of equity at **half** the stated strike, with σ² measured on **equity**, not the stock. General form: per-warrant value = (1/(n+m))·BS_call(V_E + m·K_w·?…) — the paper gives only the doubling case plus "a similar modification" for other ratios; the general fixed-point formulation W = λ·BS_call(S_E + (m/n)·W·…) is **our extension** and requires an iterative solve (fixed-point on W). Mark established vs. extended accordingly; implement the paper's stated case exactly and the general case behind a clearly labeled function.

### 3.6 Exposure translation (new module's math)

Per position i with contract count nᵢ, multiplier mᵢ, underlying spot Sᵢ:
- **Delta-equivalent (dollar) exposure:** nᵢ·mᵢ·Δᵢ·Sᵢ. Signed by position direction and option right.
- **Gamma dollar exposure (1% convention, proposal):** nᵢ·mᵢ·½·Γᵢ·(0.01·Sᵢ)² per 1% move; convention subject to sign-off (§7).
- **Elasticity:** Ωᵢ = SᵢΔᵢ/Vᵢ (V = option value).
- **Beta-adjusted exposure:** nᵢ·mᵢ·Δᵢ·Sᵢ·β_underlying (equivalently option-β weighting via Ω). β_underlying is an **external input** — its source is unresolved (§7).
- Aggregation: group-by underlying and book-level sums; net and gross variants.
- Diagnostic: **put-call parity residual** per matched European (K,T) pair: ε = C − P − S·e^(−qT) + K·e^(−rT). |ε| above tolerance flags bad marks, unhandled dividends, or American-style early-exercise premium.

### 3.7 Numerical methods

- Φ via `scipy.stats.norm.cdf` (or erf); never hand-rolled polynomials.
- **Edge handling (existing module claims T→0 handling; audit it):** T ≤ 0 → payoff; σ√T → 0 → discounted-forward intrinsic: C → e^(−rT)·max(F_fwd − K, 0) with F_fwd = S·e^((r−q)T); S → 0, K → 0 limits; guard ln(S/K) domain; avoid overflow in deep ITM/OTM via the limits rather than evaluating d's.
- Implied vol: existing `vol/implied.py` uses bracketed Brent — audit bracket bounds against rational-bounds pre-check; round-trip accuracy target in §9.
- Structural module: direct evaluation given (V, σ_V). The classic inversion from observed (E, σ_E) to (V, σ_V) is **Merton-1974 territory and out of scope** (flag in §7 Unresolved).
- Warrant general case: fixed-point iteration with damping; prove convergence empirically over a parameter grid in tests.
- Vectorization: numpy broadcasting end-to-end (books and scenario grids are the real workload); no pandas inside `dlab` modules — dataframes stay at the application (Flask/SQL) layer, per existing design rule.

---

## 4. Figures, Charts, and Graphics

### 4.1 Paper Figure 1 — option value vs. stock price (strike $20)

- **Demonstrates:** C(S) for three successively shorter maturities (T₁ > T₂ > T₃), bounded above by line A (C = S, the 45° line) and below by line B (intrinsic S − K); curves are convex, lie between the bounds, and sink toward intrinsic as maturity shortens.
- **Variables:** S on [0, 40], K = 20, curves parameterized by T.
- **Reproduction:** grid S ∈ (0, 40]; plot C(S; K=20, r, σ, Tⱼ) for three maturities plus lines A and B. Annotate the tighter bound S − K·e^(−rT) as a dashed overlay (our addition, labeled).
- **Required inputs:** r, σ, and the three maturities. **The paper does not state them — values must be chosen and labeled as chosen, not observed.** Footnote 4 of the paper says the illustration's figures "correspond roughly to the way figure 1 was drawn, but not to an option on any actual security."
- **Cannot be replicated exactly** for that reason; qualitative replication only. Acceptance: shape, bounds, ordering T₁ > T₂ > T₃, convexity.

### 4.2 Paper hedging illustration (text, not a chart)

Stock $15, option $5, slope w₁ = ½ → long 1 share, short 2 options, equity $5. For ±$5 stock moves, two options go $10→$15.75 (up) or $10→$5.75 (down), equity $5→$4.25 either way — direction-independent loss, offset by time decay. **Explicitly labeled illustrative by the paper (footnote 4) — do NOT use these numbers as validation targets.** Reproduce as a worked example script demonstrating: (i) the discrete-hedge P&L asymmetry is second-order (gamma), (ii) direction-independence, (iii) shrinking rebalance interval → riskless. Inputs (σ, r, T) must be chosen to make w₁ ≈ ½ at S=15, K=20; label as chosen.

### 4.3 Volatility smile/surface (discussed, no data)

The conversation used the smile as the "map of assumption failure." **No market data exists in this conversation; cannot be produced without an options-chain feed.** Out of scope here; Phase 2 of the library (calibration, real iv(K) surfaces) owns it.

### 4.4 Model-landscape table (documentation, not a chart)

The failed-assumption → successor-model table (CRR; Merton-JD/Bates; Dupire; Heston/SABR; rough vol; OIS/XVA) lives in `quant_finance_foundations.md`. Carry into module docstrings where relevant; no computation.

---

## 5. Proposed Python Architecture

Conform to the existing `dlab` layout and design principles (one pricing contract `price(option, mkt, **params) -> PricingResult`; vectorized by default; generalized carry; determinism; cross-validation as tests; no pandas in library modules; dependencies numpy + scipy only, pytest for tests).

```
src/dlab/
├── core/                      # EXISTS — reuse Option, Position, Market, PricingResult, GreekVector
├── models/black_scholes.py    # EXISTS — audit target; modify only on documented audit findings
├── vol/implied.py             # EXISTS — audit bracket/bounds behavior only
├── structural/                # NEW package (room for merton_1974.py later)
│   ├── __init__.py
│   └── bs1973.py              # CapitalStructure dataclass; equity_value, debt_value,
│                              #   default_discount, credit_spread (labeled extension),
│                              #   warrant_value (paper case + general fixed-point, labeled)
├── exposure/                  # NEW package (computational core for Phase 3 engine)
│   ├── __init__.py
│   └── translate.py           # delta_exposure, gamma_exposure, elasticity, beta_adjusted,
│                              #   parity_residual, aggregate (pure numpy; arrays in/out)
└── tests/
    ├── test_bs1973_audit.py   # paper-fidelity invariants (§9.1–9.4)
    ├── test_structural.py
    └── test_exposure.py
examples/
├── replicate_bs1973_figure1.py
└── bs1973_hedging_illustration.py
docs/audits/
└── bs1973_audit.md            # audit findings: equation-by-equation conformance report
```

**Data structures (new):**
- `CapitalStructure(V: float|ndarray, F: float, T: float, r: float, sigma_V: float)`.
- Exposure inputs as parallel numpy arrays (right, S, K, T, r, q, iv, contracts, multiplier, side, beta) with a thin constructor from column dicts; output as a plain dict of named arrays plus aggregation helpers. DataFrame conversion happens at the application layer.

**Libraries:** numpy, scipy (stats, optimize); matplotlib only inside `examples/`; pytest (+ hypothesis optional, flag as optional dependency decision).

**Reusable beyond this spec:** `exposure/translate.py` is deliberately model-agnostic — it consumes any `PricingResult`-shaped Greeks, so Heston/binomial positions flow through the same aggregation later. `structural/` is the landing zone for Merton (1974), next in the paper registry.

**Environment constraints (from repo conventions):** Python 3.11+, editable install (`pip install -e .`), tests invoked as `python -m pytest` (not bare `pytest`; Anaconda PATH conflicts on Windows). Sandbox scripts live in git-ignored `sandbox/` and use `#%%` cells; repo code does not.

---

## 6. Implementation Logic

### 6.1 Audit procedure (Phase 1 deliverable)

Inputs: existing `models/black_scholes.py`, `vol/implied.py`, this spec.
Process:
1. Map each public function/branch to the paper equation or labeled extension it implements.
2. Verify q=0 reduction reproduces eqs. (13), (14), (27-corrected) symbolically/numerically.
3. Verify θ sign convention is documented at the API boundary and consistent with eq. (7) when converted (calendar w₂ vs. trading θ).
4. Verify T→0 / σ→0 / S→0 limits against §3.7.
5. Run the new invariant tests (§9) against the existing module **before any modification**.
Outputs: `docs/audits/bs1973_audit.md` with a table: item | paper ref | status (conforms / deliberate generalization / defect) | action.
Edge cases: distinguish *defect* from *generalization* (e.g., carry q is a deliberate extension, not a divergence).
Validation: all audit-driven changes gated on human review (§10); existing 43 tests must stay green.

### 6.2 Structural valuation

Inputs: `CapitalStructure`. Process: E = BS_call(V, F, T, r, σ_V, q=0); D = V − E; discount = F·e^(−rT) − D; spread = −ln(D/F)/T − r (guard D ≤ 0 impossible for V > 0; D → 0⁺ as V → 0 ⇒ spread → ∞, return inf with warning). Outputs: named tuple (E, D, discount, spread). Edge cases: V→0 (E→0, D→V); F→0 (E→V, D→0); σ_V→0 (D → min(V, F·e^(−rT)) via the forward-intrinsic limit); T→0 (E → max(V−F,0), D → min(V,F)). Validation: identity E + D = V to machine precision; discount ≥ 0; monotonicity sweeps per §9.5.

### 6.3 Warrant dilution

Paper case (m = n): W = ½ · BS_call(S = per-share equity value, K = K_w/2, σ = σ_equity, …) — implement exactly as stated, documented with the paper's reasoning (warrant holders end with half the new equity, which equals old equity plus exercise proceeds).
General case (labeled extension): solve W = λ·BS_call(S_E(W), K_w·adjustment, σ_E, …), λ = n/(n+m), by damped fixed-point iteration; inputs n, m, per-share stock value, σ_E; convergence tolerance 1e−10, max 200 iters, raise on non-convergence. Validation: m→0 recovers plain BS on the stock; paper's m=n case matches the closed form.

### 6.4 Exposure translation

Inputs: position arrays (§5). Process per position: price + Greeks via the existing BS pricer with **per-position market implied vol** ("wrong model, right vol" — a deliberate, documented practice decision); delta/gamma dollar exposures, elasticity, option β = Ω·β_u; signed by side and right. Aggregate by underlying and book (net, gross). Parity diagnostic: match European call/put pairs on (underlying, K, T); compute residual ε; emit flag list where |ε| > tol (tol default proposed 0.01·S·bid-ask-free placeholder — **tolerance calibration unresolved**, §7). Outputs: per-position arrays + aggregation dict + diagnostics list. Performance: single vectorized pass; target ≥10⁵ positions well under a second (no Python loops). Validation: scalar-vs-vectorized agreement; hand-computed 3-position book as a golden test.

### 6.5 Figure/illustration replication

Per §4.1–4.2; pure matplotlib scripts in `examples/`; parameters at the top of each file, clearly labeled "chosen for qualitative replication; not stated in the paper." Validation: visual + automated shape assertions (convexity via second differences ≥ 0; bound compliance; maturity ordering).

### 6.6 Established vs. heuristic (summary)

Established math: §6.2 identities, §6.3 paper case, BS formulas, parity. Proposed heuristics requiring validation: gamma 1%-move convention; parity tolerance; fixed-point damping; credit-spread definition; the "wrong model, right vol" operating practice (established *practice*, but a modeling choice).

---

## 7. Assumptions and Open Questions

**Confirmed (conversation / paper / repo state):**
- The paper's full equation set and the seven ideal conditions as documented in §3.
- `dlab` already ships a generalized BS pricer; this spec is audit + extension, not reimplementation.
- Design principles of the existing architecture (one contract, vectorized, carry-generalized, numpy/scipy only, no pandas in modules).
- Measure-provenance rule: all outputs here are Q-measure.
- Buffer funds use **European** FLEX structures, so the European-only parity check is applicable to the core book.
- Limitations to design around (from the conversation): no dividends in the paper (q-extension required for SPY underlyings), constant vol (feed market IVs), European exercise.

**Proposed (reasonable, needs validation):**
- Day count ACT/365-fixed for T; r and q continuously compounded.
- Gamma dollar exposure per 1% move convention.
- Parity-residual tolerance starting point and its escalation policy.
- `structural/` and `exposure/` package placement and API shapes (§5).
- Fixed-point formulation of the general warrant case.
- hypothesis as an optional dev dependency for property tests.

**Unresolved (could materially change implementation — do not fill silently):**
1. Figure 1 parameters (r, σ, maturities) — must be chosen; whose choice is final?
2. Dividend treatment for live books: continuous q per underlying vs. discrete schedules; data source for q.
3. Risk-free input: which curve/proxy (the repo has separate findings favoring market-traded rates — box-spread rates — over proxies; does that apply here, and at which tenors?).
4. Source and definition of β_underlying for beta-adjusted exposure (vs. SPY? estimation window? supplied by whom?).
5. Position schema: exact SQL column names/types the Flask layer will deliver to `exposure.translate` (multiplier conventions, side encoding).
6. Parity-tolerance calibration against real marks (needs historical tickets).
7. Scope boundary: is the (E, σ_E) → (V, σ_V) inversion wanted now, or deferred to the Merton (1974) module?
8. Whether audit findings authorize code changes to the shipped BS module directly, or go to a findings report first (recommended: report first; see §10).
9. Borrow costs / hard-to-borrow adjustment (assumption g failure) — in scope for exposure engine now or later?

---

## 8. Implementation Priorities

**Phase 1 — Minimal working implementation.**
Deliverables: audit report (`docs/audits/bs1973_audit.md`) with zero unexplained divergences; `exposure/translate.py` with delta/gamma/elasticity/aggregation on synthetic books; parity diagnostic.
Acceptance: existing 43 tests green; new audit-invariant tests green against the *unmodified* existing module (or divergences documented and signed off); golden 3-position book matches hand calculation.

**Phase 2 — Mathematical and statistical validation.**
Deliverables: full §9 test suite (identities, scaling invariance, limits, finite-difference Greek cross-checks, IV round-trip, property tests).
Acceptance: all invariants pass at stated tolerances; FD-vs-analytic Greeks agree to ≤1e−6 relative (relative bumps, per existing design rule); cross-model spot-checks vs. existing CRR/MC pricers within their documented tolerances.

**Phase 3 — Extensions.**
Deliverables: `structural/bs1973.py` (equity/debt/discount/spread; warrant paper-case + general case); dividend-yield handling confirmed for SPY-like underlyings; performance pass on 10⁵-position vectorized exposure.
Acceptance: §6.2–6.3 validations; benchmark timing recorded; API reviewed against Phase-3 engine needs.

**Phase 4 — Research replication, visualization, reporting.**
Deliverables: Figure 1 and hedging-illustration example scripts with shape assertions; docstring/model-landscape documentation; CHANGELOG entries; updates cross-referenced into `quant_finance_foundations.md`.
Acceptance: scripts run clean from a fresh editable install; automated shape assertions pass; human visual sign-off.

---

## 9. Verification and Testing

Run via `python -m pytest`. Relative-bump numerical Greeks (never absolute bumps).

**9.1 Identities (machine-precision tolerances, ~1e−10 unless noted):**
- Put-call parity residual = 0 across a (S,K,T,r,q,σ) grid.
- Δ_call − Δ_put = e^(−qT) (parity derivative).
- E + D = V in the structural module.
- Maturity-scaling invariance: price(T, r, σ²) = price(λT, r/λ, σ²/λ).

**9.2 Limits and bounds:**
- T→0: price → payoff; σ→0: price → discounted forward intrinsic; S→0; K→0.
- max(S·e^(−qT) − K·e^(−rT), 0) ≤ C ≤ S·e^(−qT); mirror for puts.
- C increasing in T (q=0), r, σ; C → S as σ√T → ∞.
- Deep ITM/OTM (|d| > 40): no overflow/NaN; monotone behavior preserved.

**9.3 Paper-exact checks:**
- Δ = Φ(d₁) exactly at q=0 (eq. 14).
- Elasticity SΔ/C > 1 for all calls on the grid (paper: option always more volatile than stock).
- μ-independence is structural (μ is not an input) — assert API has no drift parameter on the Q side.

**9.4 Cross-checks:**
- Finite-difference Δ, Γ, vega, θ vs. analytic (≤1e−6 relative, relative bumps).
- IV round-trip: σ → price → implied σ within 1e−8 across moneyness/maturity grid, including near-bounds prices.
- BS vs. existing CRR (high step count) and MC (within 3·SE) on shared European cases — reuses the library's established test-triangle pattern.

**9.5 Structural-module sweeps:**
- discount ≥ 0 everywhere; discount → 0 as σ_V→0 with V ≫ F.
- As F increases (V fixed): D increases, dD/dF < 1 in the relevant region (paper's "increases by a smaller percentage" — encode as D(F₂)/D(F₁) < F₂/F₁ for F₂ > F₁).
- Equity convex in V; E decreasing in F.
- Warrant: m→0 recovers plain call; m=n matches paper closed form; fixed-point converges on a parameter grid.

**9.6 Exposure module:**
- Scalar vs. vectorized equality; golden hand-computed book; sign conventions (long put ⇒ negative delta exposure); parity flags fire on a deliberately corrupted mark.

**9.7 Validation targets that CANNOT be replicated (do not fabricate):**
- Black-Scholes (1972) empirical results (proprietary/era OTC data; summary-level only: buyers overpay vs. formula, writers receive ≈ formula, variance effect underestimated).
- Figure 1 exact curves (parameters unstated) and the hedging illustration's dollar values (footnote 4: illustrative only).
- Any real-book parity tolerances until historical tickets are provided (§7.6).

---

## 10. Coding Agent Handoff

**Recommended execution order:**
1. Read this spec fully; read `quant_finance_foundations.md`; read the existing `models/black_scholes.py`, `vol/implied.py`, `core/*`, and the existing test suite.
2. **STOP — present an implementation plan for human sign-off before writing repo code.** (House rule: conceptual sign-off precedes code generation; do not modify the repo without consultation.)
3. Phase 1: write invariant tests; run against existing module; draft audit report. No source changes yet.
4. Human review of audit findings → authorized fixes only.
5. Phase 2 validation suite → Phase 3 `structural/` + `exposure/` → Phase 4 examples/docs, in that order, with tests accompanying each module in the same commit.
6. CHANGELOG entry per substantive change; update `quant_finance_foundations.md` cross-references at the end.

**Critical dependencies:** numpy, scipy, pytest (hypothesis optional, pending approval); Python 3.11+; editable install; Windows note: invoke tests as `python -m pytest`.

**Major technical risks:**
- Convention mismatches (day count, compounding, θ sign) masquerading as formula bugs — most spec-vs-implementation discrepancies are conventions; check conventions first.
- Silent divergence between audit expectations and deliberate generalizations in the shipped module — classify before changing anything.
- Numerical edges (σ√T→0, deep ITM/OTM) in vectorized code paths where masks must not evaluate invalid logs.
- Warrant fixed-point non-convergence in extreme parameter corners.
- Treating illustrative paper numbers (Figure 1, hedging example) as benchmarks — they are not.

**Decisions requiring human review (blockers where marked):**
- §7 Unresolved items 1–9; items 2 (dividends), 5 (SQL schema), and 8 (change authorization) **block** their respective phases.
- Any modification to the shipped BS module (audit gate).
- Gamma convention and parity tolerance before desk use.

**Definition of completion:**
- Audit report accepted; all §9 tests green at stated tolerances alongside the pre-existing 43; `structural/` and `exposure/` shipped with tests and docstrings labeling paper-established vs. extension content and Q-measure provenance; example scripts run from fresh install with shape assertions passing; CHANGELOG and reference-file cross-links updated; open §7 items either resolved with recorded decisions or explicitly deferred with owners.
