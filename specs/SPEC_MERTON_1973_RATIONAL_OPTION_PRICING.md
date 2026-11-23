# SPEC_MERTON_1973_RATIONAL_OPTION_PRICING.md

**Technical Implementation Specification — Merton (1973) "Theory of Rational Option Pricing" for the `dlab` derivatives library**

> Handoff document for an AI coding agent operating in VS Code / Visual Studio. Produced from a research session that reviewed the full Merton (1973) paper and produced a layered study reference (`merton_1973_reference.md`). This document is self-contained: it restates every equation, decision, and open question needed to implement without access to the originating conversation. **Do not write production code until the human-review items in §10.4 are signed off** — the project owner's standing workflow is conceptual sign-off before code generation.

---

## 1. Project Objective

### 1.1 Problem being solved

The host project (`derivatives-lab`, package name `dlab`) is a Python pricing and exposure library for an ETF desk running defined-outcome (buffer/cap) option-based funds. The desk computes fund exposures across equity and listed-option positions, with data in a SQL store accessed via Flask. The library is being built in phases (per the repo `ROADMAP.md`): Phase 1 core pricers, Phase 2 vol/calibration, Phase 3 exposure engine, Phase 4 event/expiry analytics.

This specification covers the **Merton (1973) work package**, which contributes three things to that library:

1. **A model-free validation layer** (`rational bounds`): a suite of distribution-free inequalities and identities — proved by Merton from a single no-dominance axiom — that every pricing model's output and every market quote must satisfy. These become automated diagnostics run in CI against every pricer and optionally against live option-chain snapshots pulled from the SQL store.
2. **A generalized Black-Scholes-Merton (BSM) pricer refinement**: Merton's re-derivation shows the correct discounting object is the traded zero-coupon bond price `P(τ)` (curve-based, not a flat rate) and the correct volatility input is **integrated total variance** `T_eff = ∫₀^τ V²(s) ds`. The Phase-1 BSM pricer must accept these as first-class inputs.
3. **Closed-form exotic and perpetual solutions**: perpetual American put, perpetual call under constant dividends (confluent hypergeometric), down-and-out (barrier) call in finite-τ and perpetual form, and the perpetual callable warrant. These serve as (a) priceable instruments, (b) golden-value convergence targets for the numerical engines (binomial/FDM/MC), and (c) the first barrier-option capability.
4. **American-exercise policy logic**: Merton's Theorem 2 ("American call on a non-dividend-paying stock is never exercised early") becomes an engine routing rule — European closed form prices American calls exactly when the no-dividend/positive-rate conditions hold — and his free-boundary conditions (value-matching + smooth-pasting) become the specification for the FDM American projection.

### 1.2 Underlying theory (summary)

Merton (1973) has two parts:

- **Part I (distribution-free restrictions).** From the axiom that a rationally priced security can be neither dominant nor dominated (portfolio A dominates B if A pays ≥ B in every state and > in some state), plus limited liability and positive interest rates, Merton derives: lower bounds on call prices tighter than conventional intrinsic value; no-early-exercise of calls absent dividends; convexity and derivative bounds in the strike; degree-one homogeneity in (spot, strike); monotonicity in riskiness; European put-call parity; and the strict premium of American over European puts. None of these require a distributional model, so they hold for *every* pricer in the library.
- **Part II (exact pricing under added structure).** Under frictionless markets, continuous trading, Itô dynamics with nonstochastic volatility, and a bond market with nonstochastic bond-return volatility, a zero-net-investment hedge of {stock, option, bond maturing with the option} eliminates all risk; no-arbitrage then yields a PDE containing **no drift terms** — pricing is preference-free. Its solution is the Black-Scholes formula with `P(τ)` replacing `e^{−rτ}` and integrated total variance replacing `σ²τ`. The same PDE machinery, with appropriate boundary conditions, prices dividends, American puts, barrier options, and callable warrants.

### 1.3 What the Python implementation should accomplish

- Price European calls/puts under generalized BSM with (i) flat-rate or curve discounting and (ii) flat, term-structured, or integrated-variance volatility inputs; vectorized over numpy arrays.
- Price the four closed-form Merton instruments (perpetual American put; perpetual constant-dividend call; down-and-out call, finite and perpetual; perpetual callable warrant).
- Route American calls through the Theorem-2 shortcut when its preconditions hold; otherwise defer to numerical engines (binomial/FDM — separate work packages).
- Check any set of option prices (model output or market marks) against the full rational-bounds battery and return structured violation reports with configurable tolerances.
- Reproduce the paper's four schematic figures as matplotlib charts for documentation.

### 1.4 Intended users, inputs, outputs

- **Users:** the desk's quant workflow (the project owner and team); downstream, the Phase-3 exposure engine and Flask API endpoints.
- **Inputs:** scalars or numpy arrays of spot `S`, strike `E` (library convention `K`), time to expiry `τ` in years, rate `r` or discount factor `P(τ)`, volatility `σ` or variance curve, dividend specification (none / continuous yield / discrete schedule / constant dollar rate), barrier parameters where applicable. Market chains arrive as arrays/dataframes at the application layer (no pandas inside `models/`, per `DESIGN.md`).
- **Outputs:** `PricingResult` objects (price, Greeks, diagnostics) per the library's one-pricing-contract principle; `BoundsReport` objects listing each inequality checked, pass/fail, magnitude of violation, and tolerance used.

---

## 2. Research and Source Material

### 2.1 Fully reviewed in this work package

| Source | Details | Status |
|---|---|---|
| **Merton, R. C. (1973), "Theory of Rational Option Pricing."** | *The Bell Journal of Economics and Management Science*, Vol. 4, No. 1 (Spring 1973), pp. 141–183. JSTOR stable URL: `http://links.jstor.org/sici?sici=0005-8556%28197321%294%3A1%3C141%3ATOROP%3E2.0.CO%3B2-0` | **Complete PDF reviewed** in the originating session (all 15 theorems, Sections 1–11, Appendices 1–2). Primary source for every equation in §3. |
| `merton_1973_reference.md` (project artifact) | Layered study reference produced this session: TL;DR, high-level, elementary, labeled equations, section walkthrough, assumptions/drawbacks table, practical notes. | Authoritative companion; equation labels (E1)–(E13) used there are reused here. |

### 2.2 Companion project sources (reviewed in prior sessions; summarized in project files)

These were consulted as context, not re-reviewed in this session:

- **Black, F. & Scholes, M. (1973), "The Pricing of Options and Corporate Liabilities,"** *J. Political Economy* 81(3), 637–654 — summarized in `quant_finance_foundations.md` and the Black-Scholes sections of `quant_finance_paper_reference.md`/`quant_finance_papers_reference.md` lineage. Supplies BS Eq. (21) that Merton's Eq. (38) generalizes.
- **Heston (1993)** (`heston_1993_reference.md`), **Hagan et al. SABR (2002)** (`sabr_hagan_2002_reference.md`), **rough volatility** (`rough_volatility_reference.md`), **Bachelier (1900)** (`quant_foundations_reference.md`) — successor/predecessor models; relevant here only as the destinations of Merton's relaxed assumptions.
- **`option-pricing-models.md`** — the project's 7-model study document (BS, binomial, MC, FDM, BAW/BjS, Heston, Merton jump-diffusion) with a bug catalog and carry-forward list.
- **`DESIGN.md`** — the proposed (status: PROPOSED, awaiting sign-off) `src/dlab/` Phase-1 architecture; §5 below conforms to it.
- **`ROADMAP.md`** — phase plan referenced in §8.

### 2.3 Discussed but NOT reviewed (flag)

- **Merton (1974)** on corporate debt pricing — repeatedly referenced as the sequel (firm-as-options program in Merton 1973 §11); contents not reviewed. Do not implement anything attributed to it.
- **Cox-Ross-Rubinstein (1979)** binomial — named as a next paper candidate; the binomial engine is specified in `DESIGN.md`/`option-pricing-models.md`, not from the CRR paper itself.
- Papers cited inside Merton 1973 (Samuelson 1965, Samuelson-Merton 1969, McKean 1965, Rothschild-Stiglitz 1970, etc.) — known only through Merton's characterization of them.
- Black & Scholes (1972) empirical option data — referenced by Merton; data not available; empirical claims are not replication targets (§9.7).

### 2.4 Established findings vs. our interpretations

**Established (in the paper):** every theorem and equation in §3; the high-contact condition as a consequence of value maximization (paper footnote 60); the incorrectness of the strike-reduction dividend adjustment (paper footnote 23); the loss approximation `≈ (d/S)` of warrant value for the standard adjustment at `S = E`.

**Our interpretations / proposed extensions (this project, requiring validation):**
- Packaging Part-I theorems as a CI diagnostics module (`rational_bounds`) with bid/ask-aware tolerance bands.
- The Phase-1 scoping argument: European-only pricer + Theorem-2 routing covers American calls on non-dividend underlyings exactly; American puts route to numerical engines.
- Gating the Theorem-2 shortcut on `r > 0` and a dividend flag (negative-rate caveat is our extension of Merton's positive-rate assumption, not in the paper).
- Using integrated total variance as the seam for feeding externally projected (e.g., GARCH) variance paths into quote space.
- Treating distance-to-exercise-boundary as a risk report field.

---

## 3. Mathematical Framework

### 3.1 Notation and conventions

| Symbol | Meaning | Units / convention |
|---|---|---|
| `S` | Spot price of the underlying | currency |
| `E` | Exercise (strike) price. Library code may call this `K`; keep `E` in docstrings mapping to the paper | currency |
| `τ` | Time to expiration | **years**; day-count convention is an open question (§7.3) |
| `t*` | Expiration date; `τ = t* − t` | — |
| `P(τ)` | Price today of a default-free discount bond paying 1 at `τ` | dimensionless ∈ (0, 1] for `r > 0`; `P(0) = 1`; strictly decreasing in `τ` under positive rates (paper Eq. 9) |
| `r` | Continuously compounded riskless rate; flat-rate special case `P(τ) = e^{−rτ}` | per year |
| `σ` | Instantaneous volatility of the stock; **nonstochastic**, at most a known function of time | per √year |
| `δ(τ)` | Instantaneous volatility of the τ-maturity bond's return; `δ(0) = 0` | per √year |
| `ρ` | Instantaneous correlation between stock and bond returns | ∈ [−1, 1] |
| `F, f` | American / European warrant (call) value | currency |
| `G, g` | American / European put value | currency |
| `W, H` | Call value functions in the PDE sections (`H(S, P, τ; E)` with stochastic rates; `W(S, τ; E)` with constant rate) | currency |
| `D(S, τ)` | Dividend outflow per share per unit time | currency / year |
| `d` | Constant dollar dividend rate (special case `D = d`) | currency / year |
| `Φ(·)` | Standard normal CDF | — |
| `erfc(·)` | Complementary error function; `Φ(x) = ½·erfc(−x/√2)` | — |
| `γ` | `≡ 2r/σ²` (perpetual solutions) | dimensionless |
| `B[τ]` | Knock-out barrier, `B[τ] = bE·e^{−ητ}`, `0 ≤ b ≤ 1`, `η ≥ 0` | currency |
| `K` (in §3.10 only) | Call-back price of a callable warrant (paper §10). **Name clash** with the library's strike symbol — in code, call it `call_price` | currency |

Timing conventions: all stochastic differentials are in calendar time; `τ` decreases as calendar time advances (`dτ = −dt`). All formulas assume continuous compounding.

### 3.2 Part-I inequalities and identities (the rational-bounds battery)

All of the following are distribution-free. Each line gives the paper source and the computational check.

**(B1) Limited liability / payoff** — Eqs. (1)–(2):
```
F(S, τ; E) ≥ 0;  f(S, τ; E) ≥ 0;  F(S, 0; E) = f(S, 0; E) = Max[0, S − E]
```

**(B2) American weak bound** — Eq. (3): `F ≥ Max[0, S − E]`.

**(B3) Rational lower bound (Theorem 1)** — the key tightening:
```
f(S, τ; E) ≥ Max[0, S − E·P(τ)]        (no payouts, or payout-protected)
```
Merton's redefinition of "intrinsic value." Holds for American calls too via (B5).

**(B4) Maturity monotonicity** — Eq. (4): `F(S, τ₁; E) ≥ F(S, τ₂; E)` for `τ₁ > τ₂` (American only; NOT generally true for European options).

**(B5) American ≥ European** — Eq. (5): `F ≥ f`; and for puts Eq. (18): `G ≥ g`.

**(B6) Strike monotonicity** — Eq. (6): `F(S, τ; E₁) ≤ F(S, τ; E₂)` and `f(S, τ; E₁) ≤ f(S, τ; E₂)` for `E₁ > E₂` (higher strike → lower call value; note paper's ordering convention).

**(B7) Upper bound** — Eq. (7): `S ≥ F(S, τ; E)`; and Eq. (8): `F(0, τ; E) = f(0, τ; E) = 0`.

**(B8) No-early-exercise (Theorem 2):** under no dividends (or payout protection), fixed strike, and positive rates: `F(S, τ; E) = f(S, τ; E)`. **Routing rule, not just a check.**

**(B9) Perpetual warrant (Theorem 3):** `F(S, ∞; E) = S`. (Asymptotic test for long-dated pricing.)

**(B10) Strike convexity (Theorem 4):** for `E₃ = λE₁ + (1−λ)E₂`, `λ ∈ [0,1]`:
```
F(S, τ; E₃) ≤ λ·F(S, τ; E₁) + (1−λ)·F(S, τ; E₂)
```
Equivalent to non-negative butterfly prices. Checked on strike triples from a chain.

**(B11) Strike-derivative bounds (Theorem 5, European):**
```
−P(τ)·(E₂ − E₁) ≤ f(S, τ; E₂) − f(S, τ; E₁) ≤ 0,   E₁ < E₂
⇒ −P(τ) ≤ ∂f/∂E ≤ 0
```
American weak form: `−(E₂ − E₁) ≤ F(·; E₂) − F(·; E₁) ≤ 0`, i.e. `−1 ≤ ∂F/∂E ≤ 0`. (Breeden-Litzenberger precursor: `−(∂f/∂E)/P(τ)` is a probability.)

**(B12) Scale homogeneity (Theorem 6):** `F(kS, τ; kE) = k·F(S, τ; E)` for `k > 0` — unconditionally as a units theorem; as an economic theorem under competitive markets. **(B12′) Theorem 9:** the same homogeneity holds as a pricing restriction when the return distribution is independent of the stock-price level ("D.I.S.P."). **(B13) Convexity in S (Theorem 10):** under D.I.S.P., `F` convex in `S`. *Appendix 1 exhibits a counterexample without D.I.S.P. — so (B12′)/(B13) are model-conditional checks: enable for level-independent models (BSM, Heston at fixed v₀, Merton-JD), do not enforce against raw market data or local-vol models.*

**(B14) Riskiness monotonicity (Theorem 8):** mean-preserving spreads of the underlying's return cannot decrease `F`. Not directly checkable on data; its BSM specialization is (B20).

**(B15) Portfolio sub-additivity (Theorem 7):** an option on a portfolio is worth ≤ the matching portfolio of options (same S, τ, E; weights λᵢ ∈ [0,1], Σλᵢ = 1). Relevant to index-vs-components checks; implement as an optional multi-asset diagnostic (Phase 3+).

**(B16) Put payoff/parity block (Section 4):**
```
Payoff (14):            G(S, 0; E) = g(S, 0; E) = Max[0, E − S]
European parity (Th.12): g(S, τ; E) = f(S, τ; E) − S + E·P(τ)         [requires borrow rate = lend rate, P'(τ) = P(τ)]
Parity inequalities (15)-(16): g + S − E·P'(τ) ≥ f  and  f − S + E·P(τ) ≥ g
American put floor (17): G ≥ Max[0, E − S]
American inequalities (19)-(20): G + S − E·P'(τ) ≥ F  and  G ≤ E − S + F
```
`P'(τ)` is the *borrowing* discount factor, `P'(τ) ≤ P(τ)`. With a single curve, (19)–(20) bracket the American put: `F − S + E·P(τ) ≤ G ≤ F − S + E`.

**(B17) European put corollaries:** Corollary 1: `E·P(τ) ≥ g(S, τ; E)` (a European put can't exceed the PV of its max payoff). Corollary 2: perpetual European put value = 0.

**(B18) American put premium (Theorem 13):** if for some `T < τ` there is positive probability that `f(S, T; E) < E·[1 − P(T)]`, then `G > g` strictly. Practically: expect strict American-put premia whenever rates are positive; a pricer returning `G = g` for ITM puts with material `τ·r` is suspect.

**(B19) No-early-exercise sufficient conditions (Section 3):**
```
Strike schedule (Eq. 11): no early exercise if E_{j+1}/E_j > P(τ_{j+1} − τ_j)   for all j
Known dividends (Eq. 12): E > Σ_{t=0}^{τ} d(t)·P(τ − t) / [1 − P(τ)]
Constant continuous dividend (Eq. 13): E > d/r
```
Used by the engine router to decide whether an American call still collapses to European despite payouts.

**(B20)–(B21) BSM comparative statics (Theorems 14–15):** warrant price non-increasing in `P(τ)` ⇒ non-decreasing in the τ-year rate; non-decreasing in variance (`vega ≥ 0`). Model-output checks via finite differences.

### 3.3 Dynamics (Part II assumptions) — paper Eqs. (23)–(24)

```
Stock:  dS/S = α dt + σ dz                       (23)
Bond:   dP/P = μ(τ) dt + δ(τ) dq(t; τ)           (24)
        dq(t;τ)·dq(t;T) = ρ_{τT} dt (24a);  no serial correlation (24b)
```
- `α` may be stochastic and level-dependent — **drift is unrestricted** and drops out of pricing.
- `σ` nonstochastic (at most a known function of time); likewise `δ(τ)` with `δ(0) = 0`.
- Investors must agree on `σ`, `δ`, and the distributions of `dz, dq` — **not** on `α` or `μ`.
- Constant-rate special case: `δ ≡ 0`, `μ = r`, `P(τ) = e^{−rτ}`.

### 3.4 The hedge, homogeneity, and the PDE — paper Eqs. (25)–(34)

Zero-net-investment portfolio with dollar weights `W₁` (stock), `W₂` (option), `W₃ = −(W₁+W₂)` (τ-maturity bond). Setting the `dz` and `dq` exposures of the portfolio return (Eq. 27) to zero and requiring zero expected return (no-arbitrage on a riskless zero-investment position) yields the 3×2 linear system (28); a nontrivial solution exists iff (Eq. 29):
```
(β − μ)/(α − μ) = γ_h/σ = (δ − η)/δ
```
(where `β, γ_h, η` are the option's drift, stock-exposure, and bond-exposure coefficients from Itô expansion (25)–(26); `γ_h` here is the hedge coefficient, not `2r/σ²`). Consequences:

**(E-hom) First-degree homogeneity** — Eq. (31): `H = S·H₁ + P·H₂` (subscripts = partials w.r.t. 1st, 2nd args).

**(E-PDE) The option PDE** — Eq. (34):
```
½[ σ²S²·H₁₁ + 2ρσδ·SP·H₁₂ + δ²P²·H₂₂ ] − H₃ = 0
```
subject to `H(0, P, τ; E) = 0` (34a) and `H(S, 1, 0; E) = Max[0, S − E]` (34b). **No α, no μ** — preference-free. (34c) for American style appends `H ≥ Max[0, S − E]`.

### 3.5 Reduction and the generalized BSM solution — paper Eqs. (35)–(40)

Change of variables `x ≡ S/(E·P(τ))` ("moneyness in forward units"); then `h(x, τ) ≡ H/(E·P)` satisfies (Eq. 36):
```
½V²(τ)·x²·h₁₁ − h₂ = 0,     V²(τ) = σ² + δ²(τ) − 2ρσδ(τ)
```
with `h(0, τ) = 0`, `h(x, 0) = Max[0, x − 1]`. A time change `T ≡ ∫₀^τ V²(s) ds` gives the standardized problem (Eq. 37) `½x²y₁₁ − y₂ = 0`, whose solution (Eq. 40, via `Z = log x + T/2`, Fourier/separation methods) is:
```
y(x, T) = [ x·erfc(h₁) − erfc(h₂) ] / 2
h₁ ≡ −[ log x + ½T ] / √(2T),     h₂ ≡ −[ log x − ½T ] / √(2T)
```
**(E-BSM) Full solution** — Eq. (38):
```
H(S, P, τ; E) = E·P(τ) · y[ S/(E·P(τ)),  ∫₀^τ V²(s) ds ]
```
Deterministic-rate reduction (`δ=0`, `P=e^{−rτ}`, `T=σ²τ`) recovers Black-Scholes Eq. (21):
```
f(S, τ; E) = S·Φ(d₁) − E·e^{−rτ}·Φ(d₂)
d₁ = [ log(S/E) + (r + ½σ²)τ ] / (σ√τ),    d₂ = d₁ − σ√τ
```
Intuition: price in units of the maturity-matched bond; in those units the only risk is the *relative* wiggle of stock vs. bond, whose variance rate is `V²`. The correct hedge instrument is the bond maturing with the option.

### 3.6 Dividends and the American free boundary — paper Eqs. (41)–(45), (44a)–(44b)

Constant rate `r`; dividend flow `D(S, τ)`:
```
(E-divPDE)  ½σ²S²·W₁₁ + (rS − D)·W₁ − W₂ − r·W = 0        (44)
Boundary:   W(0, τ; E) = 0;  W(S, 0; E) = Max[0, S − E]
American:   W(S, τ; E) ≥ Max[0, S − E]
```
If early exercise has positive probability there is a critical price `C[τ]` with, for the call:
```
(44a) value matching:   W(C[τ], τ; E) = C[τ] − E
(44b) high contact:     W₁(C[τ], τ; E) = 1
(45)  optimality:       W(S, τ; E) = Max over C[·] of f(S, τ; E, C)
```
Merton proves (44b) follows from (45) (footnote 60) — smooth pasting is a theorem, not an assumption. `C[τ]` is independent of current `S`. *This block is the normative spec for the FDM American projection and for any PSOR/LCP solver (Phase-4 item in ROADMAP).* Proportional dividends `D = ρ_d·S`: early exercise always has positive probability; European solution under proportional yield is `W = e^{−ρ_d τ}SΦ(d₁) − Ee^{−rτ}Φ(d₂)` (footnote 62) — i.e., the standard continuous-yield BSM, which the generalized pricer must support via carry input.

### 3.7 Perpetual call, constant dividend — paper Eq. (46)

For `D = d` (constant dollars/yr) and `E > d/r` (no early exercise, Eq. 13):
```
W(S, ∞; E) = S − d/r·[ 1 − ( (2d/(σ²S))^{2r/σ²} / Γ(2 + 2r/σ²) ) · M( 2r/σ², 2 + 2r/σ², −2d/(σ²S) ) ]
```
where `M(a, b, z)` is the confluent hypergeometric function (Kummer; `scipy.special.hyp1f1`) and `Γ` the gamma function. Derivation substitutions (footnote 66): `Z ≡ δ_s/S` with `δ_s = 2d/σ²`, `h(Z) = e^{Z}Z^{−γ}W`, giving `Zh'' + (γ+2−Z)h' − 2h = 0`. Properties: `W` passes through the origin, is convex, and is asymptotic to `S − d/r` for large S. *Note: transcribe the exact bracket structure from the paper (p. 172, Eq. 46) during implementation and verify against the asymptote and the d→0 limit `W → S` (Theorem 3); the grouping above follows the paper's display.*

### 3.8 Perpetual American put — paper Eqs. (48)–(52)

Finite-τ American put PDE (no dividends):
```
(48)  ½σ²S²G₁₁ + rSG₁ − rG − G₂ = 0,   G(∞,τ)=0, G(S,0)=Max[0,E−S], G ≥ Max[0,E−S]
```
No closed form for finite τ (free-boundary/heat-equation problem per Samuelson-McKean). Perpetual case (`G₂ = 0`), valid on `C ≤ S ≤ ∞`:
```
(49) ½σ²S²G'' + rSG' − rG = 0
(50) general solution G = a₁S + a₂S^{−γ},   γ ≡ 2r/σ² > 0
(51) G(S, ∞; E) = (E − C)·(S/C)^{−γ}
(52) optimal boundary C* = γE/(1+γ);  G(S, ∞; E) = [E/(1+γ)]·[ (1+γ)S/(γE) ]^{−γ}
```
High-contact check: `G₁(C*, ∞; E) = −1`. Exercise rule: exercise the first time `S ≤ C*`; for `S ≤ C*`, value is `E − S`.

### 3.9 Down-and-out call — paper Eqs. (53)–(57)

Contract: standard call that is nullified (value 0, possibly with rebate — rebates out of scope, see paper footnote 69) if `S` touches `B[τ] = bE·e^{−ητ}`, `η ≥ 0`, `0 ≤ b ≤ 1`.
```
(53)  ½σ²S²f₁₁ + rSf₁ − rf − f₂ = 0,  f(B[τ], τ) = 0,  f(S, 0) = Max[0, S − E]
```
Transform (`x = log(S/B(τ))`, `T = σ²τ`, `H = e^{ax+γ_c τ} f/E`, `a = [r − η − σ²/2]/σ²`, `γ_c = r + a²σ²/2`) reduces to the heat equation; solution:
```
(55)  f(S, τ; E) = [ S·erfc(h₁) − E·e^{−rτ}·erfc(h₂) ]/2
                 − (S/B[τ])^{−δ̄} · [ B[τ]·erfc(h₃) − (S/B[τ])·E·e^{−rτ}·erfc(h₄) ]/2
h₁ ≡ −[ log(S/E) + (r + σ²/2)τ ] / √(2σ²τ)
h₂ ≡ −[ log(S/E) + (r − σ²/2)τ ] / √(2σ²τ)
h₃ ≡ −[ 2·log(B[τ]/E) − log(S/E) + (r + σ²/2)τ ] / √(2σ²τ)
h₄ ≡ −[ 2·log(B[τ]/E) − log(S/E) + (r − σ²/2)τ ] / √(2σ²τ)
δ̄ ≡ 2(r − η)/σ²
```
First bracket = vanilla BS call (in erfc form); second bracket = the barrier "discount" via reflected images. Perpetual, constant barrier (`η = 0`, barrier `bE`):
```
(56)-(57)  f(S) = S − bE·( S/(bE) )^{−γ},   γ = 2r/σ²
```
Properties to enforce in tests: `f ≥ Max[0, S − E]`; worth more alive than dead (so (55)/(57) price the American down-and-out too); **concave** in S (unlike vanilla); elasticity `S·f'/f > 1`; `b → 0 ⇒ vanilla call`; `S → B⁺ ⇒ f → 0`.

### 3.10 Perpetual callable warrant — paper Eqs. (58)–(62)

Company may repurchase ("call") the American warrant at fixed price `K_c` (paper's `K`); holder may exercise instead (forced conversion when exercise value > `K_c`). Decomposition `H = F + C_prov` (noncallable value = callable value + call-provision value). The company chooses the call boundary `S̄` to *minimize* F (maximize `C_prov`); optimal `S̄ = K_c + E`. Perpetual solutions:
```
(60)  ½σ²S²C'' + rSC' − rC = 0  on 0 ≤ S ≤ S̄,  C(0)=0, C(S̄) = S̄ − Max(K_c, S̄ − E)
(61)  C_prov(S) = ( E/(K_c + E) )·S
(62)  F(S) = ( K_c/(K_c + E) )·S
```
Limits: `K_c → ∞ ⇒ F → S` (Theorem 3 recovered); `K_c → 0 ⇒ F → 0`. Blueprint for convertible/callable pricing (future phases).

### 3.11 Numerical methods required

- **Normal CDF / erfc:** use `scipy.special.erfc` or `scipy.stats.norm.cdf`; prefer erfc-based forms in deep tails (|d| large) to avoid `Φ` underflow; compute everything in log-space (`log(S/E)`).
- **Confluent hypergeometric:** `scipy.special.hyp1f1(a, b, z)` with `a = 2r/σ²`, `b = a + 2`, `z = −2d/(σ²S) < 0`. For large `|z|` or large `a` use Kummer's transformation `M(a,b,z) = e^z M(b−a, b, −z)` to keep arguments stable; document the switch threshold.
- **Integrated variance:** accept (i) scalar σ (T_eff = σ²τ), (ii) piecewise-constant σ(t) (closed-form sum), (iii) callable V²(t) integrated by `scipy.integrate.quad` (tolerance 1e-10) or trapezoid on a supplied grid. Also accept `T_eff` directly.
- **Finite differences for comparative-statics checks:** relative bumps (per the project's bug catalog: never absolute bumps), central differences.
- **No root-finding needed** for the closed forms; free-boundary solvers are explicitly out of scope here (FDM work package).

### 3.12 Computational translation summary

| Paper object | Computational artifact |
|---|---|
| Theorems 1–15 inequalities | `rational_bounds` check functions over arrays |
| Eq. (38)/(40) | generalized BSM pricer with `(discount, total_variance)` inputs |
| Eq. (21) | flat-rate convenience wrapper / reduction test |
| Eqs. (11)–(13) | early-exercise router predicates |
| Eqs. (44a)–(44b), (45) | interface contract consumed by the FDM American solver |
| Eq. (46) | `perpetual_call_constant_dividend(S, E, r, sigma, d)` |
| Eq. (52) | `perpetual_american_put(S, E, r, sigma)` (+ boundary `C*`) |
| Eqs. (55)/(57) | `down_and_out_call(S, E, tau, r, sigma, b, eta)` / perpetual variant |
| Eq. (62) | `callable_warrant_perpetual(S, E, call_price)` |
| Figures 1–4 | plotting functions in `docs/figures` tooling (§4) |

---

## 4. Figures, Charts, and Graphics

All four figures in Merton (1973) are **schematic** — qualitative shape illustrations with labeled asymptotes but **no numerical data points**. Nothing numeric should be read off them; reproductions use parameter choices of our own (record them in the plot captions).

**Figure 1 (p. 150) — Rational warrant price vs. stock price.** Shows `F(S, τ; E)` curves for `τ ∈ {0, τ₁, τ₂, ∞}` sandwiched between the 45° line `S` (above) and the piecewise floors `Max[0, S − E·P(τ)]` (dashed) and `Max[0, S − E]`. Demonstrates: bounds (B1–B3, B7), maturity monotonicity (B4), convexity in S, Theorem 3 (`τ=∞` curve = S). **Reproduce:** plot BS Eq. (21) over `S ∈ [0, 2.5E]` for e.g. `E=100, r=0.05, σ=0.3, τ ∈ {0.25, 1, 5}` plus the bounding lines. Inputs: formula only. Nothing non-replicable.

**Figure 2 (p. 172) — Perpetual warrant with constant dividend.** `W(S, ∞; E)` from Eq. (46) between the `S` line and the asymptote `S − d/r` (dashed), with `S − E` below; x-intercepts marked at `d/r` and `E`. Demonstrates convexity, origin pass-through, asymptotic dividend drag. **Reproduce:** evaluate Eq. (46) via `hyp1f1` for e.g. `E=100, r=0.05, σ=0.3, d=3` (checks `E > d/r = 60`) over `S ∈ (0, 4E]`; overlay asymptote. Fully replicable from the formula.

**Figure 3 (p. 174) — American put vs. stock price.** `G(S, τᵢ; E)` curves tangent to the `E − S` line at boundary points `C(τ₂) < C(τ₁)`, decaying to 0 for large S; intercept `E` at `S=0` region. Demonstrates value-matching + smooth pasting and boundary monotonicity in τ. **Reproduce (two options):** (a) perpetual curve exactly from Eq. (52); (b) finite-τ curves require a numerical American pricer (CRR or FDM from the other work packages) — **not replicable from this package's closed forms alone**; mark the finite-τ curves as engine-dependent. Inputs: `E, r, σ`, and for (b) an American pricer.

**Figure 4 (p. 176) — Down-and-out vs. standard call.** Perpetual down-and-out `f(S)` from Eq. (57): starts at `(bE, 0)`, concave, approaching the `S` line from below; vanilla regions `S` and `S − E` shown. Demonstrates concavity and the knock-out discount. **Reproduce:** Eq. (57) with e.g. `E=100, b=0.7, r=0.05, σ=0.3` over `S ∈ [bE, 4E]`. Fully replicable.

No other graphics were discussed. The reference file `merton_1973_reference.md` contains no figures.

---

## 5. Proposed Python Architecture

Conforms to the repo's `DESIGN.md` (status: PROPOSED — architecture sign-off is itself pending; see §10.4). Dependencies: `numpy`, `scipy` only inside the library; `pytest` (+ optionally `hypothesis`) for tests; `matplotlib` only in docs tooling; **no pandas inside `models/`**.

```
src/dlab/
├── core/
│   ├── instruments.py        # Option dataclass (style, right, K, T, multiplier); add Barrier mixin/fields
│   ├── market.py             # Market dataclass (S, r or discount curve, q/b carry, sigma or variance spec)
│   ├── curves.py             # NEW: DiscountCurve (P(τ)), VarianceSpec (flat | piecewise | callable | total)
│   └── result.py             # PricingResult, GreekVector  (shared contract)
├── models/
│   ├── black_scholes.py      # EXTEND: generalized BSM per Eq. (38) — price(S, K, discount_factor,
│   │                         #   total_variance, carry) + flat-rate wrapper per Eq. (21); analytic Greeks
│   └── merton1973.py         # NEW: closed forms — perpetual_american_put (Eq. 52, returns price + C*),
│                             #   perpetual_call_constant_dividend (Eq. 46),
│                             #   down_and_out_call (Eq. 55) + perpetual variant (Eq. 57),
│                             #   callable_warrant_perpetual (Eq. 62)
├── exercise/
│   └── router.py             # NEW: american_call_route(option, market, dividends) -> {EUROPEAN_EXACT |
│                             #   NUMERICAL_REQUIRED, reason}; predicates for Eqs. (11)-(13), r>0 gate;
│                             #   FreeBoundaryConditions spec object (44a)/(44b) consumed by FDM engine
├── diagnostics/
│   └── rational_bounds.py    # NEW: the (B1)-(B21) battery; chain-level checks (monotonicity, convexity,
│                             #   parity, bounds) over arrays; BoundsReport dataclass; tolerance policy
└── tests/
    ├── test_merton1973_closed_forms.py
    ├── test_rational_bounds.py
    ├── test_exercise_router.py
    └── test_bsm_generalized.py      # Eq.(38) ↔ Eq.(21) reduction, integrated-variance equivalence
```

**Key function contracts (signatures indicative, not final code):**

- `black_scholes.price_generalized(S, K, discount_factor, total_variance, right, carry_factor=1.0) -> PricingResult` — arrays broadcastable; `carry_factor = e^{−qτ}` folds continuous yield (§3.6 footnote-62 form). Flat wrapper: `price(S, K, tau, r, sigma, right, q=0.0)`.
- `merton1973.perpetual_american_put(S, K, r, sigma) -> PricingResult` — `diagnostics` includes `exercise_boundary = γK/(1+γ)`; for `S ≤ C*` returns intrinsic `K − S` with a flag.
- `merton1973.down_and_out_call(S, K, tau, r, sigma, b, eta=0.0) -> PricingResult` — validates `0 ≤ b ≤ 1`, `S ≥ B(τ)`; returns 0 at/below barrier with flag.
- `merton1973.perpetual_call_constant_dividend(S, K, r, sigma, d) -> PricingResult` — asserts `K > d/r` (Eq. 13) else raises with guidance (early exercise possible → numerical engine).
- `router.american_call_route(...)` — pure function returning an enum + human-readable reason string (for logs/UI).
- `rational_bounds.check_chain(S, strikes, taus, prices_call, prices_put, discount, *, style, tol) -> BoundsReport` — runs the applicable subset of (B1)–(B21); each finding: `{check_id, indices, magnitude, tol_used, severity}`. Model-conditional checks (B12′/B13) behind an opt-in flag.
- `rational_bounds.check_model(pricer_callable, grid) -> BoundsReport` — comparative-statics checks (B4/B6/B10/B11/B20/B21) by evaluation on structured grids with relative bumps.

**Data structures:** plain dataclasses + numpy arrays; `BoundsReport` serializable to dict/JSON so the Flask layer can expose it; SQL/pandas adaptation stays at the application layer (project convention).

**Reusable beyond this package:** `curves.DiscountCurve`/`VarianceSpec` (used by every future pricer and the Phase-2 calibration layer); `BoundsReport` (used against Heston/Merton-JD outputs too); `FreeBoundaryConditions` (consumed by the FDM engine and any LSM American MC).

---

## 6. Implementation Logic

### 6.1 Generalized BSM (Eq. 38 / 21)

- **Inputs:** arrays `S > 0`, `K > 0`; either (`tau`, `r`) or `discount_factor ∈ (0,1]`; either `sigma` or `VarianceSpec` or `total_variance ≥ 0`; `right ∈ {call, put}`; optional carry.
- **Process:** compute `T_eff` (per §3.11); `x = S·carry / (K·discount)`; `d₁ = (log x + T_eff/2)/√T_eff`, `d₂ = d₁ − √T_eff`; call `= S·carry·Φ(d₁) − K·discount·Φ(d₂)`; put via parity (B16) or direct `Φ(−d)` form (implement direct, test parity).
- **Edge cases:** `T_eff = 0` → discounted-forward intrinsic `Max[0, S·carry − K·discount]` exactly (no NaN from division); `S = 0` → call 0 / put `K·discount`; deep tails → erfc formulation; negative `total_variance` → ValueError; vectorization must broadcast all inputs.
- **Validation:** reduction test Eq. (38) ↔ Eq. (21) when `discount = e^{−rτ}`, `T_eff = σ²τ`; piecewise-σ equals flat-σ with matched `∫σ²`; golden textbook values; all (B*) checks pass on a (moneyness × τ) lattice.
- **Performance:** pure vectorized numpy; a full chain (10³–10⁴ rows) must price in ≪ 10 ms.

### 6.2 Rational-bounds battery

- **Inputs:** a chain slice sharing `S` and discount curve: strikes (sorted per expiry), expiries, call/put marks (model or market), style flags, tolerance policy.
- **Process per expiry:** (B1/B3/B7/B17) pointwise bounds; (B6) first differences across strikes ≤ 0; (B11) first differences within `[−P(τ)ΔE, 0]` (European); (B10) second differences ≥ 0 (butterflies, unequal spacing handled via the λ-form); (B16) parity residual `f − g − S + K·P(τ)`; across expiries at common strikes: (B4) for American marks only. Aggregate into `BoundsReport`.
- **Tolerance policy (proposed, needs sign-off §7.2):** `tol = max(abs_floor, half_spread)` when bid/ask available; else `abs_floor` default 1e-8 for model outputs and a configurable cents-level floor for market marks. Severity: `violation > 10×tol` → ERROR, else WARNING.
- **Edge cases:** single-strike expiries (skip difference checks); missing puts (skip parity); American marks (use weak forms: skip B3-as-equality implications, use `−1 ≤ ΔF/ΔE ≤ 0`, skip parity, apply (19)–(20) bracket instead); zero/negative rates (disable the `r>0`-dependent implications; flag).
- **Validation:** unit tests with hand-built violating chains (one per check id) asserting detection; BSM-generated chains assert zero findings at machine tolerance.
- **Separation of status:** every check maps to a theorem (established); the tolerance/severity policy is **our heuristic**.

### 6.3 Exercise router

- **Inputs:** option (style/right/K/T), dividend spec (none | continuous q | discrete schedule {tᵢ, dᵢ} | constant rate d), rate/curve.
- **Process:** American call + no dividends + `P(τ)` strictly < 1 (i.e. positive rates over the life) → `EUROPEAN_EXACT` (Theorem 2). With dividends, test Eq. (12) (discrete, known) or Eq. (13) (constant rate) — if satisfied → `EUROPEAN_EXACT`, reason cites the inequality values; else → `NUMERICAL_REQUIRED`. American puts → always `NUMERICAL_REQUIRED` for finite τ (Theorem 13), with the perpetual closed form offered when `τ = inf`. Strike schedules → Eq. (11) per step.
- **Edge cases:** `r ≤ 0` → never claim `EUROPEAN_EXACT` for calls (our conservative gate — Merton assumes positive rates); dividend amounts unknown → `NUMERICAL_REQUIRED` with reason "dividend data missing"; proportional dividends → always `NUMERICAL_REQUIRED` (paper: positive exercise probability always).
- **Validation:** property test — wherever router says `EUROPEAN_EXACT`, a 2000-step CRR American price must match European BSM within tree tolerance.

### 6.4 Perpetual American put (Eq. 52)

- Inputs `S, K, r > 0, σ > 0`. Compute `γ = 2r/σ²`, `C* = γK/(1+γ)`; if `S ≤ C*` return `K − S` (flag EXERCISE_NOW); else `[K/(1+γ)]·[(1+γ)S/(γK)]^{−γ}` computed in log-space: `exp(log(K/(1+γ)) − γ·[log S + log(1+γ) − log γ − log K])`.
- Edge cases: `r → 0⁺` ⇒ `γ → 0` ⇒ value → `K·(…)⁰`-type degeneracy — document that the formula requires `r > 0` and raise below a floor (e.g. `γ < 1e-8`); huge `γ` (low vol/high r) underflows gracefully in log-space; verify continuity and slope −1 at `C*` in tests.
- Validation: high-contact numeric check; monotonicity (↓ in S, ↑ in σ via (B21)-analog for puts, ↓? in r — note puts *decrease* in r); CRR American put at `τ = 50–100y` converges to it (tolerance ~0.1% at 5k steps); dominance `G ≥ Max[0, K − S]` and `G ≤ K`.

### 6.5 Perpetual constant-dividend call (Eq. 46)

- Inputs `S, K, r, σ, d` with `K > d/r` enforced. Compute via `hyp1f1` with the Kummer-transform fallback (§3.11). Edge cases: `d → 0` ⇒ `W → S` (Theorem 3) — test the limit numerically; large `2r/σ²` → use transform; `S → 0⁺` ⇒ `W → 0`; large `S` ⇒ `W → S − d/r` (asymptote test).
- **Transcription risk flag:** this is the paper's most typographically delicate formula (nested bracket in Eq. 46). Acceptance requires the three limit tests above *plus* an independent numerical PDE/ODE solve of Eq. (44) with `D = d, W₂ = 0` on a log-grid agreeing to 1e-4 relative. Do not ship on formula transcription alone.

### 6.6 Down-and-out call (Eqs. 55, 57)

- Inputs `S, K, τ, r, σ, b ∈ [0,1], η ≥ 0`; require `S ≥ B(τ) = bK·e^{−ητ}` (else price 0, flag KNOCKED_OUT). Implement the four `h` terms exactly as §3.9, in log-space; `δ̄ = 2(r−η)/σ²`; assemble `vanilla_part − (S/B)^{−δ̄}·image_part`.
- Edge cases: `b = 0` ⇒ second bracket vanishes ⇒ vanilla (exact test); `S → B⁺` ⇒ price → 0 (continuity test); `τ → 0` ⇒ `Max[0, S−K]` for `S > B`; `η` large with `r` small makes `δ̄ < 0` — formula still valid, test it; barrier above strike (`b` near 1) stresses `h₃, h₄` — include in tests.
- **Sign-error risk flag:** image-method formulas are the classic home of sign mistakes. Acceptance requires agreement with a Monte-Carlo knock-out pricer (Brownian-bridge barrier correction or fine time grid, ≥10⁶ paths, within 3·SE) across a (b, moneyness, τ) lattice, plus the perpetual limit: Eq. (55) with `η=0`, `τ → large` → Eq. (57).
- Validation extras: `f_dao ≤ f_vanilla` always; `f_dao ≥ Max[0, S − K]` (paper claim); concavity in S (second differences ≤ 0); elasticity > 1.

### 6.7 Callable perpetual warrant (Eq. 62)

- Trivial evaluation `F = K_c/(K_c + K_strike)·S` with provision value `C = K_strike/(K_c + K_strike)·S` and `S̄ = K_c + K_strike` reported in diagnostics. Edge/limit tests: `K_c → ∞ ⇒ F → S`; `K_c = 0 ⇒ F = 0`; `F + C = S` identity.

### 6.8 Established vs. heuristic (summary)

**Established:** all formulas and inequalities of §3; routing logic of §6.3 insofar as it applies Eqs. (11)–(13) and Theorem 2. **Our heuristics requiring validation:** tolerance/severity policy (§6.2); the `r ≤ 0` conservative gate; `γ` floor in §6.4; Kummer-transform switch threshold; MC acceptance thresholds; choice of parameters for figure reproduction.

---

## 7. Assumptions and Open Questions

### 7.1 Confirmed (established in conversation / sources)

- The project is the `dlab` library per `DESIGN.md`/`ROADMAP.md`; numpy+scipy only in core; vectorized-by-default; one `PricingResult` contract; deterministic seeding for stochastic code.
- Merton 1973 contributes: rational-bounds diagnostics, generalized BSM inputs (curve discounting + integrated total variance), closed-form perpetuals/barrier, Theorem-2 routing, and the free-boundary condition spec for the (separate) FDM engine.
- American puts have no finite-τ closed form and must route to numerical engines; American calls on non-dividend, positive-rate underlyings are exactly European.
- The street "reduce strike by dividend" adjustment is wrong and must not be implemented as the dividend model; continuous-yield (carry) and proper discrete handling are the sanctioned approaches.
- Discounting should come off a curve object `P(τ)`; volatility input seam is integrated total variance.
- The paper's figures carry no numeric data; all reproductions use our parameters.
- Project owner workflow: top-down design and explicit sign-off **before** code generation; immediately testable code; debug-first.

### 7.2 Proposed (reasonable, needs validation/sign-off)

- Module layout of §5 (`core/curves.py`, `models/merton1973.py`, `exercise/router.py`, `diagnostics/rational_bounds.py`) as extensions to the PROPOSED `DESIGN.md` tree.
- Tolerance policy: `max(abs_floor, half_spread)`; 10× severity escalation; model-conditional checks (B12′/B13) opt-in.
- Conservative `r ≤ 0` gate on Theorem-2 routing; `γ < 1e-8` guard on perpetual formulas.
- `scipy.special.hyp1f1` + Kummer transform for Eq. (46); erfc-based tail evaluation.
- MC cross-validation as the acceptance gate for the barrier formula; ODE solve as the gate for Eq. (46).
- Figure parameter sets listed in §4.

### 7.3 Unresolved (could materially change implementation — do not invent)

1. **`DESIGN.md` itself is unsigned** (its own open questions: package name, Python ≥3.11 floor, Phase-1 model scope, Greeks eager vs. opt-in). This spec inherits all four; the Greeks question directly affects every function contract in §5.
2. **Day-count / calendar convention** for `τ` (ACT/365F vs. ACT/365.25 vs. business-time) — affects every price; must match the desk's existing SQL conventions. Not established anywhere in the reviewed materials.
3. **Dividend data source and per-underlying modeling policy** (continuous yield for indices vs. discrete forecast schedules for single names; where forecasts come from in the SQL store). Blocks full `exercise/router.py` behavior on real books.
4. **Volatility source** feeding `T_eff` for production use: implied (from Phase-2 calibration), historical, or externally projected variance paths. The seam is built either way, but defaults matter for the exposure engine.
5. **Negative/zero-rate handling requirements:** the desk's UCITS work may touch non-USD curves; whether the library must *price correctly* (vs. merely refuse Theorem-2 shortcuts) under `r ≤ 0` is undecided.
6. **Parity-check funding basis:** Merton's `P'(τ) ≤ P(τ)` borrow/lend distinction — whether the bounds module should accept a second (funding) curve or treat basis as part of tolerance.
7. **American numerical engine ordering** (CRR first vs. FDM first) — determines which engine the §6.3 property tests and §6.4 convergence tests target initially.
8. **Barrier instruments in scope?** No current fund position in down-and-outs was confirmed; the formula's primary role may be test-oracle rather than production pricer. Affects how much of §6.6 (rebates? up-and-outs?) to build.
9. **Exact transcription of Eq. (46)'s bracket nesting** — to be re-verified against the PDF (p. 172) at implementation time; §6.5's independent ODE check is mandatory regardless.

---

## 8. Implementation Priorities

**Phase 1 — Minimal working implementation.**
Deliverables: `core/curves.py` (DiscountCurve flat + from-nodes; VarianceSpec flat + total); generalized BSM (`price_generalized` + flat wrapper + analytic Greeks delta/gamma/vega/theta/rho); `merton1973.py` four closed forms (log-space, scalar + broadcast); `exercise/router.py` with Theorem-2 + Eq. (13) predicates; `rational_bounds` core checks (B1, B3, B6, B7, B10, B11, B16) for European model outputs; pytest suite green.
Acceptance: Eq. (38)↔(21) reduction exact to 1e-12; textbook BSM golden values; parity residual < 1e-10 on a lattice; router property test vs. placeholder CRR (or deferred with xfail if engine absent); perpetual-put high-contact numeric check.

**Phase 2 — Mathematical and statistical validation.**
Deliverables: MC barrier cross-validation harness; Eq. (46) ODE cross-check; CRR/FDM long-maturity convergence tests to both perpetuals; hypothesis-based property tests (homogeneity `F(kS,kK)=kF`, monotonicities B4/B6/B20/B21, convexity B10, bounds under random parameter draws); full American-mark weak-form checks (Eqs. 17, 19, 20) in `rational_bounds`.
Acceptance: barrier vs. MC within 3·SE across the lattice; Eq. (46) vs. ODE ≤ 1e-4 rel.; zero property-test counterexamples over ≥10⁴ draws.

**Phase 3 — Extensions and optimization.**
Deliverables: piecewise/callable variance integration; curve-node discounting with interpolation; discrete-dividend router predicates (Eq. 12) wired to a dividend-schedule input; chain-level vectorized `check_chain` with bid/ask tolerance; carry/yield unification (Black-76 via carry factor); optional funding-curve parity (pending §7.3-6); performance pass (chain of 10⁴ in <10 ms for BSM; bounds battery <50 ms).
Acceptance: perf numbers met; discrete-dividend router validated against binomial with escrowed dividends.

**Phase 4 — Research replication, visualization, reporting.**
Deliverables: matplotlib reproductions of Figures 1–4 (perpetual + available finite-τ curves) saved under `docs/figures/merton1973/`; `BoundsReport` → JSON/HTML summary for the Flask layer; cross-links from `merton_1973_reference.md` to code symbols; docstrings citing paper equation numbers throughout.
Acceptance: figures visually match the paper's qualitative features (bounds, tangency, concavity) as described in §4; a sample chain report renders end-to-end.

---

## 9. Verification and Testing

### 9.1 Unit tests
Per function: shape/broadcasting; dtype stability; scalar↔array equivalence; input validation (negative σ/τ, b∉[0,1], K≤d/r, S below barrier/boundary flags); deterministic outputs.

### 9.2 Mathematical identities (exact, machine tolerance)
- Put-call parity `f − g = S·carry − K·P(τ)` on lattices.
- Homogeneity `price(kS, kK, …) = k·price(S, K, …)` for all closed forms (B12).
- Decomposition `F + C_prov = S` (callable warrant); `vanilla = dao + discount_bracket` reconstruction at `b→0`.
- Eq. (38) with `P=e^{−rτ}, T=σ²τ` ≡ Eq. (21); piecewise-σ ≡ flat-σ at matched `∫σ²`.
- Perpetual put: `G(C*) = K − C*` and `G′(C*) = −1` (numeric derivative).

### 9.3 Inequality invariants (the paper as test oracle)
Run the full (B1)–(B21) battery against every pricer in the library (BSM, binomial, MC within SE bands, FDM, BAW/BjS, Heston, Merton-JD) on a standard (moneyness × τ × σ × r) grid. Model-conditional checks (B12′/B13) enabled for level-independent models only. **These are the paper's lasting gift: distribution-free, so a failure is always a bug or an arbitrage, never a modeling choice.**

### 9.4 Numerical sanity and edge cases
`τ→0`, `σ→0` (→ discounted-forward intrinsic), `S→0`, `S→∞` asymptotes (`S` for perpetual warrant; `S − d/r` for Eq. 46; `S` for dao-perpetual), deep ITM/OTM tails (price error < 1e-12 relative vs. erfc reference), `γ` extremes, `δ̄ < 0` barrier case, `b→1⁻`.

### 9.5 Benchmark / golden values
- BSM: standard textbook vectors (e.g., S=100, K=100, r=5%, σ=20%, τ=1 → call ≈ 10.4506) — recompute and pin at 1e-4.
- Perpetual put: pin `C* = γK/(1+γ)` and `G` for (S=100, K=100, r=5%, σ=30%) after independent computation; cross-check vs. 5000-step CRR at τ=100y.
- Down-and-out: pin values after MC validation; `b=0` row must equal BSM row bit-for-bit.
- Callable: `F(S=100, E=50, K_c=50) = 50` exactly.

### 9.6 Validation targets from the research
The paper's *qualitative* results are the targets: Figure shapes (§4), concavity/elasticity claims (§3.9), tangency (Fig. 3), monotonicity theorems. There are **no numerical tables in the paper** to replicate.

### 9.7 Impossible exact replication (flagged)
- Black & Scholes (1972) empirical option-market results cited by Merton: proprietary/era data, not available — out of scope.
- Finite-τ American put values and finite-τ early-exercise boundaries: no closed form exists (established); only convergence-style validation vs. numerical engines is possible.
- Samuelson/McKean perpetual-warrant tangency constructions referenced in §32 footnotes: known only via Merton's description.

---

## 10. Coding Agent Handoff

### 10.1 Recommended execution order
1. Read `merton_1973_reference.md`, `DESIGN.md`, `option-pricing-models.md` (bug catalog §), and this spec in full.
2. **Stop for human sign-off** on §10.4 items. Do not scaffold code before it.
3. Implement `core/curves.py` + tests → generalized BSM + reduction tests (§6.1) → `merton1973.py` closed forms in order: callable (trivial) → perpetual put → dao-perpetual → dao-finite → Eq. (46) last (highest risk) → `exercise/router.py` → `rational_bounds` core → wire the battery into the test suite for all existing pricers → Phase-2 validation harnesses → figures.
4. Keep each step merge-ready with green tests (project preference: immediately testable increments; debug-first — when a formula disagrees with a check, isolate with a targeted script before touching shared modules).

### 10.2 Critical dependencies
- `numpy`, `scipy` (≥ versions supporting `scipy.special.hyp1f1`, `erfc`); `pytest`; optional `hypothesis`; `matplotlib` (docs only). **Do not use `np.math.*`** (removed in NumPy 2.0 — known catalogued bug class).
- Inter-package: §6.3 property tests and §6.4 convergence tests depend on the binomial/FDM work packages; implement with `xfail`/skip markers if those land later. The FDM package consumes `FreeBoundaryConditions` from here — freeze that dataclass's fields early (value-matching payoff, smooth-pasting derivative, boundary-independence-of-S note).

### 10.3 Major technical risks
1. **Eq. (46) transcription** (bracket nesting + hyp1f1 stability) — mitigated by mandatory ODE cross-check and limit tests (§6.5). Highest-risk item; schedule last.
2. **Barrier formula sign/image errors** — mitigated by mandatory MC cross-validation and the `b=0`/continuity/perpetual-limit tests (§6.6).
3. **Tail numerics** in erfc/Φ for extreme moneyness — log-space discipline throughout.
4. **Convention drift** (day count, compounding) between this library and the desk's SQL data — blocked on §7.3-2; until resolved, every public function must state its convention in the docstring.
5. **Over-eager bounds enforcement on market data** — American marks and funding bases legitimately violate naive European checks; the style-aware weak forms (§6.2) must be respected or the diagnostics will cry wolf.

### 10.4 Decisions requiring human review (before coding)
- [ ] `DESIGN.md` sign-off (package name, Python floor, Phase-1 scope, Greeks eager vs. opt-in) — §7.3-1.
- [ ] Day-count convention — §7.3-2.
- [ ] Dividend modeling policy + data source — §7.3-3.
- [ ] Negative-rate support level — §7.3-5.
- [ ] Tolerance/severity policy for `rational_bounds` on market data; single vs. dual (funding) curve — §7.3-6.
- [ ] American engine ordering (CRR vs. FDM first) for the dependent tests — §7.3-7.
- [ ] Barrier scope (test-oracle only vs. production instrument; rebates/up-variants) — §7.3-8.

### 10.5 Definition of completion
All Phase-1 and Phase-2 deliverables merged with green CI; the rational-bounds battery runs against every existing pricer in the repo with zero ERROR-severity findings; Eq. (46) and Eq. (55) pass their independent cross-validations; the router's `EUROPEAN_EXACT` claims verified against a numerical American engine on ≥100 random cases; Figures 1–4 reproduced and committed; every public function's docstring cites its paper equation number; `merton_1973_reference.md` §2.7 items 1–6 each map to a shipped module or an explicitly deferred ticket.

---

*Prepared 2026-11-22 from the Merton (1973) study session. Companion artifact: `merton_1973_reference.md`. Spec supersedes nothing; it layers onto `DESIGN.md` (PROPOSED) and `ROADMAP.md`.*
