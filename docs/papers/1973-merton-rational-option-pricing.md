# Project Reference: Merton (1973), "Theory of Rational Option Pricing"

*The Bell Journal of Economics and Management Science*, Vol. 4, No. 1 (Spring 1973), pp. 141–183.

> One paper per file. Registry, reading order, and the cross-paper concept index live in [`INDEX.md`](INDEX.md). Same layered format as the Heston and SABR references: TL;DR → high-level → elementary → key equations → section walkthrough → assumptions/drawbacks → ELI5 → practical notes. Direct companion to `1973-black-scholes-pricing-of-options.md`.
> **Consolidation note (2026-07-13):** formerly `merton_1973_reference.md`; content unchanged.

---

## 2.0 TL;DR

Merton does two distinct things in one paper. **Part I (Sections 2–4):** using almost no assumptions beyond "investors prefer more money to less," he derives a set of *model-free restrictions* that ANY rational option pricing formula must obey — bounds, monotonicity, convexity, homogeneity, and the celebrated result that **an American call on a non-dividend-paying stock should never be exercised early** (so it's worth exactly its European counterpart). **Part II (Sections 5–10):** he re-derives the Black-Scholes formula *rigorously* and under **weaker assumptions than Black and Scholes themselves used** — no CAPM needed, and interest rates are allowed to be stochastic — then extends the machinery to dividends, changing exercise prices, American puts, "down-and-out" (barrier) options, and callable warrants. The closing conjecture — that all corporate liabilities can be priced as options on firm value — becomes Merton (1974).

**Why it matters for us:** the Part I theorems are distribution-free, so they survive even when Black-Scholes assumptions fail — which makes them perfect *validation tests* for any pricing engine we build. The Part II results tell us exactly which assumptions the BS formula actually needs (fewer than advertised) and give us the first closed-form barrier option formula.

---

## 2.1 High-Level Summary

The paper opens with a taxonomy problem: by 1973 there were many option pricing formulas (Sprenkle, Samuelson, Boness, Baumol-Malkiel-Quandt...), each resting on different, strong, often unverifiable assumptions. Merton asks: *what can we say about option prices that virtually everyone must agree on?*

**The dominance principle.** The engine of Part I is a single weak axiom (Assumption 1): a rationally priced option can be neither a *dominant* nor a *dominated* security — where portfolio A dominates B if A's payoff is at least B's in every state of the world and strictly greater in some state. From this one axiom plus limited liability, a cascade of theorems follows via portfolio-comparison arguments (no distributional assumptions, no utility functions, no equilibrium model):

1. **The true lower bound of a call.** A European call is worth at least `Max[0, S − E·P(τ)]` where `P(τ)` is the price of a riskless discount bond paying $1 in τ years (Theorem 1). The conventional "intrinsic value" `Max[0, S − E]` is the *wrong* floor — the exercise price is paid at expiry, so only its present value should be subtracted. The gap matters most for long-dated options.
2. **No early exercise of calls without dividends** (Theorem 2). Since the option is always worth more "alive" than "dead," an American call on a payout-protected or non-dividend stock has the same value as a European one. Early exercise can only ever be rational because of dividends or unfavorable exercise-price changes.
3. **A perpetual warrant equals the stock** (Theorem 3) — independent of any distributional assumption.
4. **Shape restrictions.** The rational warrant price is convex in the exercise price (Th. 4), bounded in its strike-sensitivity between −P(τ) and 0 (Th. 5), homogeneous of degree one in (S, E) when returns are independent of the price level (Th. 9), convex in the stock price under the same condition (Th. 10), and non-decreasing in the riskiness of the underlying (Th. 8) — "diversification hurts warrant value" (Th. 7) is a corollary in disguise.
5. **Puts** (Section 4): European put-call parity (Theorem 12) determines the European put completely from the call. But American puts are genuinely harder — there is almost always a positive probability of rational early exercise (Theorem 13), so the American put strictly exceeds its European counterpart and no parity-style shortcut exists.

**Part II: Black-Scholes on a stronger foundation.** Merton re-derives the BS formula using a three-asset hedge (stock, option, *and a bond maturing with the option*) that requires zero net investment and eliminates both sources of risk. The punchline assumptions: frictionless markets, continuous trading, Itô dynamics for the stock with nonstochastic σ, and bond price dynamics with nonstochastic δ. Notably **not** required: the CAPM, homogeneous expectations about drift, constant interest rates, or stationary dynamics. With stochastic rates, the option formula is the standard one with two substitutions — the discount factor becomes the traded bond price P(τ), and the variance becomes the *total variance of the stock/bond price ratio*, `V² = σ² + δ² − 2ρσδ`, integrated over the option's life. The correct hedging instrument is the bond whose maturity matches the option's expiry.

**Extensions.** Dividends produce a PDE with an extra term and, for American options, a free boundary `C[τ]` (the early-exercise frontier) pinned down by value-maximization — Merton proves the Samuelson "high-contact" (smooth-pasting) condition follows from optimality rather than being an extra assumption. Closed forms are obtained for: the perpetual American call under constant dividends (confluent hypergeometric function), the perpetual American put (a simple power function — the first genuine American-option closed form), the down-and-out call (the first barrier option formula), and the perpetual callable warrant.

---

## 2.2 Elementary Explanation

**What is "dominance"?** Suppose two lottery tickets cost the same, and ticket A pays at least as much as ticket B no matter what happens — and strictly more in at least one scenario. Nobody sane buys B. Merton's whole first half is built on nothing more than this. He constructs pairs of portfolios (one containing the option, one not), shows one dominates the other unless the option price satisfies some inequality, and concludes the inequality must hold. No forecasts, no bell curves, no risk preferences — just "more money is better than less."

**The early-exercise insight, in words.** Exercising a call today means paying the strike E *now*. Waiting means: (a) you keep earning interest on E in the meantime, (b) you keep the insurance — if the stock collapses below E before expiry, you're glad you never paid. Both effects make waiting strictly better... *unless* the stock is leaking value to shareholders via dividends that you, the option holder, don't receive. Then there can come a moment (just before an ex-dividend date) where grabbing the stock is worth more than the wait. Hence: **no dividends → never exercise a call early**. Puts are the mirror image and the logic flips: exercising a put delivers cash E *now*, which you can invest — so for a deep-enough in-the-money put, taking the money early beats waiting, and American puts genuinely cost more than European ones.

**Why "intrinsic value" is mis-defined.** Textbooks say a call's floor is S − E. Merton points out you don't pay E today — you pay it at expiry — so the true floor is S minus the *present value* of E. A 10-year option on a $100 stock struck at $100 isn't at-the-money in any economic sense; if rates are 5%, the present value of the strike is roughly $60, so the option is economically $40 in the money before the stock moves an inch.

**The hedge with stochastic interest rates.** Black-Scholes hedged an option with stock and "cash." Merton notices that if interest rates move around, "cash" is itself risky relative to a payment due at the option's expiry. The right riskless asset for an option expiring in June is *a bond maturing in June*. Hedging with stock + that bond removes both stock risk and rate risk, and the BS formula survives with the bond price standing in for the discount factor and a "total variance" that accounts for bond-price wobble too.

**Down-and-out options.** A call that is cancelled (becomes worthless) if the stock ever touches a lower barrier. It must be cheaper than a plain call — Merton derives exactly how much cheaper, in closed form. This is the ancestor of every barrier-option formula.

---

## 2.3 Key Equations (Labeled)

Notation: `F(S, τ; E)` American warrant/call value, `f(S, τ; E)` European; `G`, `g` the American/European puts; `S` stock price; `E` exercise price; `τ` time to expiry; `P(τ)` price of a default-free discount bond paying $1 in τ years.

### (E1) The rational lower bound — *Theorem 1, from Paper Eqs. (1)–(3)*
```
f(S, τ; E) ≥ Max[0, S − E·P(τ)]
```
Proof by dominance: portfolio A = {call + E bonds} vs. portfolio B = {stock}. A's terminal value is Max[S*, E] ≥ S* = B's value, so A can't cost less than B. Merton proposes `Max[0, S − E·P(τ)]` as the *correct* definition of intrinsic value.

### (E2) No-early-exercise result — *Theorem 2*
```
F(S, τ; E) = f(S, τ; E)      (no dividends, fixed strike)
```
Since (E1) exceeds `Max[0, S − E]` for τ > 0, the call is always worth more alive than dead → never exercised early → American = European. **This is the single most implementation-relevant theorem in the paper** (see §2.7).

### (E3) Strike convexity and bounds — *Theorems 4–5*
```
F(S, τ; λE₁ + (1−λ)E₂) ≤ λF(S, τ; E₁) + (1−λ)F(S, τ; E₂)
−P(τ) ≤ ∂f/∂E ≤ 0
```
Convexity in strike is exactly the no-butterfly-arbitrage condition we will later use on volatility surfaces; the derivative bound is a Breeden-Litzenberger precursor (−∂f/∂E / P(τ) is a probability).

### (E4) Homogeneity — *Theorems 6 & 9*
```
F(kS, τ; kE) = k·F(S, τ; E)
```
Holds whenever the return distribution is independent of the stock-price *level* (D.I.S.P.). Lets you price everything in strike-normalized units (moneyness) — one table/function of (S/E, τ) prices all options. Appendix 1 gives a counterexample when returns depend on price level (level-dependent vol breaks it — foreshadows local vol).

### (E5) Riskiness monotonicity — *Theorem 8*
```
σ-riskier underlying (mean-preserving spread)  ⟹  F non-decreasing
```
More uncertainty → more valuable option, proved distribution-free. (Theorem 15 later specializes this: ∂F/∂σ² ≥ 0 in the BS world — vega is non-negative.)

### (E6) European put-call parity — *Theorem 12, Paper Eqs. (15)–(16)*
```
g(S, τ; E) = f(S, τ; E) − S + E·P(τ)
```
Requires equal borrowing/lending rates; holds regardless of the stock's distribution. **Does not hold for American puts** — only the weak inequalities (19)–(20):
```
F − S + E·P'(τ) ≤ G ≤ E − S + F
```

### (E7) Stock and bond dynamics — *Paper Eqs. (23)–(24)*
```
dS/S = α dt + σ dz
dP/P = μ(τ) dt + δ(τ) dq(t; τ)
```
α may be stochastic and level-dependent (drift is unrestricted!); σ must be nonstochastic (at most a known function of time). Bonds of different maturities are imperfectly correlated (ρ_τT ≤ 1); δ(0) = 0 (a maturing bond has no risk).

### (E8) The general option PDE with stochastic rates — *Paper Eq. (34)*
```
½[σ²S²H₁₁ + 2ρσδSPH₁₂ + δ²P²H₂₂] − H₃ = 0
```
where `H(S, P, τ; E)` and subscripts denote partials w.r.t. (S, P, τ). Derived from a zero-net-investment, three-asset hedge (stock + option + τ-maturity bond) whose dz and dq exposures are both zeroed; no-arbitrage forces the remaining deterministic return to zero. Note **no drift terms (α, μ) appear** — preference-free pricing without CAPM. Euler's theorem on the hedge condition gives `H = SH₁ + PH₂` (degree-one homogeneity in (S, P), Paper Eq. (31)).

### (E9) The Merton/Black-Scholes solution with stochastic rates — *Paper Eq. (38)*
```
H(S, P, τ; E) = E·P(τ) · y[ S / (E·P(τ)),  ∫₀^τ V²(s) ds ]

V²(τ) = σ² + δ²(τ) − 2ρσδ(τ)
```
where `y(x, T)` is the "standard" warrant price (unit strike, unit variance, zero rates — Paper Eq. (40), expressible via erfc). Two substitutions convert textbook BS into this: discount factor → traded bond price P(τ); constant variance → **integrated total variance of the ratio S/EP(τ)**. When rates are deterministic (δ=0, P=e^{−rτ}, T=σ²τ) this collapses exactly to Black-Scholes Eq. (21):
```
f(S, τ; E) = S·Φ(d₁) − E·e^{−rτ}·Φ(d₂),   d₁ = [ln(S/E) + (r + ½σ²)τ]/(σ√τ)
```
Comparative statics: non-increasing in P(τ) hence non-decreasing in the interest rate (Th. 14); non-decreasing in variance (Th. 15).

### (E10) The dividend PDE and the free boundary — *Paper Eqs. (44)–(44b)*
```
½σ²S²W₁₁ + (rS − D)W₁ − W₂ − rW = 0
W(C[τ], τ; E) = C[τ] − E          (value-matching at the exercise boundary)
W₁(C[τ], τ; E) = 1                 (high-contact / smooth-pasting)
```
`D(S, τ)` = dividend flow; `C[τ]` = critical stock price above which early exercise is optimal, determined *as part of the solution* by choosing the boundary that maximizes the warrant's value. Merton proves (footnote 60) that smooth-pasting (44b) is a consequence of that maximization, not an independent assumption. This is the template for every American-option PDE solver we will write.

### (E11) Perpetual American put — *Paper Eqs. (49)–(52)*
```
G(S, ∞; E) = (E / (1+γ)) · [ (1+γ)S / (γE) ]^(−γ),    γ ≡ 2r/σ²
C* = γE / (1+γ)                                        (optimal exercise boundary)
```
A genuine closed form for an American option — a power function of S, exercised the first time S falls to C*.

### (E12) Down-and-out call — *Paper Eqs. (55)–(57)*
Finite-lived (Eq. 55): standard-call term minus a barrier "discount" term in `(S/B[τ])^{−δ̄}` reflected images, with `δ̄ = 2(r−η)/σ²`. Perpetual version with constant barrier bE:
```
f(S) = S − bE·(S/(bE))^(−γ),    γ = 2r/σ²
```
First closed-form barrier option. Concave in S (unlike a vanilla call) and worth more alive than dead — so the formula prices the American version too.

### (E13) Perpetual callable warrant — *Paper Eq. (62)*
```
F(S) = (K/(K+E)) · S
```
K = call-back price. The company's optimal call policy (S̄ = K + E) minimizes the warrant's value — a minimax structure that reappears in convertible/callable bond pricing.

---

## 2.4 Section-by-Section Walkthrough

**§1 Introduction.** Positions option pricing as the gateway to a general theory of contingent-claims pricing — firm liabilities, term structure, speculative markets. The paper's plan: derive what *must* hold under weak assumptions (Part I), then add structure to get exact formulas (Part II).

**§2 Restrictions on rational option pricing.** Definitions (American/European, warrant vs. call, the "bucket shop"/incipient zero-net-supply assumption so the option's existence doesn't distort the stock's distribution). Assumption 1 (no dominance). Then the theorem cascade: bounds (Th. 1), no early exercise without dividends (Th. 2), perpetual warrant = stock (Th. 3), convexity in E (Th. 4), strike-derivative bounds (Th. 5), scale/units homogeneity (Th. 6), warrant-on-portfolio ≤ portfolio-of-warrants, i.e. diversification hurts (Th. 7 + corollary), monotonicity in riskiness via mean-preserving-spread definition à la Rothschild-Stiglitz (Th. 8), degree-one homogeneity in (S,E) under D.I.S.P. (Th. 9), convexity in S (Th. 10). Figure 1 sketches the admissible shape of F(S).

**§3 Dividends and changing exercise prices.** Payout-protection adjustments (Th. 11 + corollary): scaling the share claim by (1 + d/Sˣ) on each ex-payout date makes a warrant payout-protected; the *common street practice* of just reducing the strike by the dividend is demonstrably wrong (footnote 23 quantifies the loss via homogeneity). Variable exercise-price schedules: an American warrant facing scheduled strike increases is equivalent to a "modified European" warrant exercisable only at the schedule dates — priced by a dynamic-programming recursion of European valuations. Sufficient no-early-exercise conditions: `E_{j+1}/E_j > P(τ_{j+1} − τ_j)` (Eq. 11); for continuous constant dividends, `E > d/r` (Eq. 13).

**§4 Puts.** Parity for European puts (Th. 12) — distribution-free once you have the call. For American puts, the interim value of the replicating portfolio can dip below exercise value, so parity fails; Theorem 13 shows early exercise has positive probability essentially always (linked to Corollary 2: a *perpetual European* put is worth zero, an absurdity that signals the European treatment can't price American puts).

**§5 Rational option pricing along Black-Scholes lines.** Critical review of the original BS derivations. Merton argues BS's CAPM assumption is a "red herring": their formula depends only on total variance, not beta, and the only piece of CAPM ever used is the no-sure-thing-profits condition. Cites the alternative-formula comparison with Samuelson-Merton's util-prob approach (Eqs. 21–22): they coincide only for lognormal returns with iso-elastic utility at incipient supplies.

**§6 An alternative derivation.** The heart of Part II. Assumptions listed explicitly (frictionless markets; Itô dynamics (23)–(24); no serial correlation in unanticipated returns — Fama-Samuelson efficient-markets consistent; investors agree on σ and δ but *not necessarily on drifts*). Three-asset zero-investment hedge → linear system (28) → no-arbitrage condition (29) → homogeneity (31) → PDE (34) with boundary conditions. Change of variables x = S/EP(τ), time change T = ∫V², reduction to the heat-equation-like (37), solution (38)/(40). Theorem 14 (rates) and Theorem 15 (variance) as comparative statics. Discussion of exactly which assumptions are load-bearing: continuous trading (needed for the perfect hedge), nonstochastic σ and δ (needed so option price depends only on S, P, τ). Verdict on BS: "the only formula consistent with equilibrium" is too strong — it is the rational theory *relative to these assumptions*.

**§7 Dividends and exercise-price changes in the continuous model.** Constant rate case (δ=0). Dividend PDE (44); American case introduces the free boundary C[τ] and the appended conditions (44a)/(44b); Samuelson's high-contact condition proved from value maximization. Proportional dividends D = ρS: always positive early-exercise probability (maps to Samuelson's β > α case); constant dividend D = d: no early exercise iff E > d/r, perpetual solution (46) via confluent hypergeometric M. Continuously changing exercise price E(τ): transforms into a fixed-strike problem with an effective "interest rate" η(τ) = r − Ė/E (Eq. 47).

**§8 The American put.** PDE (48); no closed form for finite τ (citing Samuelson-McKean free-boundary analysis for the heat equation); the perpetual case solved exactly — Eqs. (49)–(52), boundary C* = γE/(1+γ). Figure 3 shows the put price kissing the E−S line at C(τ).

**§9 The down-and-out call.** Contract description (knock-out barrier B[τ] = bE·e^{−ητ}), PDE (53) with absorbing boundary f(B[τ], τ) = 0, solved via transform to the heat equation → closed form (55); perpetual limit (57); the option is a *concave* levered security; rebate variants handled in footnote 69 by superposition.

**§10 The callable warrant.** Callable American warrant as noncallable warrant minus the company's call provision C = H − F; company chooses the call boundary S̄ to *minimize* F; perpetual solution (60)–(62). Explicitly flagged as the blueprint for convertible bonds.

**§11 Conclusion.** The B-S-type model derives from the weak no-dominance condition, uses only observables, and extends to any option type. The firm-as-a-bundle-of-options program is sketched: use total firm value as the "basic" security and price debt, equity, convertibles as contingent claims → risk structure of interest rates. (Delivered in Merton 1974.)

**Appendix 1.** Counterexample (constructed by B. Goldman) showing Theorems 9–10 genuinely need the D.I.S.P. condition: with level-dependent return distributions, homogeneity and even local convexity of the warrant price can fail.

**Appendix 2.** Proof that variance is a valid measure of risk (in the Rothschild-Stiglitz sense) within the lognormal/BS model, so Theorem 15 really is a special case of Theorem 8.

---

## 2.5 Assumptions, Drawbacks & Implications

The paper's two halves rest on very different amounts of structure. Keeping them separate is the whole point.

### Part I assumptions (Sections 2–4) — nearly assumption-free

| Assumption | What it buys | Drawback / failure mode | Implication for us |
|---|---|---|---|
| **A1. No dominance** (investors prefer more to less) | Every theorem in §§2–4: bounds, convexity, homogeneity, no-early-exercise, parity | Requires *someone* able to act on dominance: in illiquid or short-sale-constrained markets, dominated prices can persist. Merton notes dominance ≠ arbitrage in imperfect markets | These results are **model-free invariants** → they belong in the pricing library's *test suite*, not just its documentation. Any model output violating Th. 1, 4, 5, 9, 12 is a bug or an arbitrage |
| **A2. Limited liability, positive rates** (Eq. 9: P(τ) strictly decreasing) | Th. 1–3 orderings | Near-zero/negative-rate regimes (post-2008 EUR/JPY) break `P(τ) < 1` → early exercise of calls can become rational even without dividends; perpetual-put γ = 2r/σ² degenerates | The engine should not hard-code "American call = European call" as an axiom; gate it on `r > 0` and dividend flags |
| **Bucket-shop / incipient supply** (zero net supply of options) | Option's existence doesn't shift the stock's distribution | Massive listed-option open interest arguably feeds back into the underlying (pinning, gamma squeezes) | Relevant later for our 0DTE/pinning phase — the assumption our Phase 4 analytics deliberately probes |
| **D.I.S.P.** (returns independent of price level) — only for Th. 9, 10 | Homogeneity + convexity in S; moneyness-normalized pricing | Level-dependent vol (local vol, leverage effect) violates it; Appendix 1 shows convexity can fail *locally* | Don't assume convexity-in-S as a universal sanity check; it is model-conditional. Homogeneity justifies our (moneyness, expiry) surface parameterization |

### Part II assumptions (Sections 5–10) — the load-bearing ones

| Assumption | What it buys | Drawback / failure mode | Implication |
|---|---|---|---|
| **Frictionless markets** (no transaction costs/taxes; unrestricted borrowing and short-selling; borrow rate = lend rate) | The zero-net-investment hedge portfolio | Real books pay spreads and funding bases; borrowing ≠ lending breaks exact parity (Merton's own P'(τ) ≤ P(τ) caveat) | Formula prices are mid-market idealizations; our exposure engine should treat parity residuals within cost bands as noise, outside as data errors |
| **Continuous trading** | Perfect instantaneous hedge → preference-free PDE | Impossible in practice; discrete rebalancing leaves residual (gamma) risk. Merton flags Samuelson-Merton discrete model as a counterexample | Hedge-slippage is second-order and diversifiable (per BS 1973), but it is exactly the P&L our gamma/theta reporting must capture |
| **Itô price dynamics** (continuous sample paths, finite moments) | Itô's lemma applies; PDE machinery works | Excludes **jumps** — Merton's own footnote 42 notes stable-Paretian infinite-variance processes would make the warrant equal the stock, "grossly inconsistent" with data. Jumps are real (→ Merton 1976 jump-diffusion, our Model 7) | The BS layer is the *base case* in our engine; jump and stoch-vol layers are corrections we already have mapped (Merton JD, Heston) |
| **Nonstochastic σ (and δ)** — at most known functions of time | Option price depends only on (S, P, τ) → closed form | Empirically false: vol is stochastic, correlated with spot, and rough — the entire motivation for Heston/SABR/RFSV branches of our reference library | This is *the* relaxed assumption of the successor-model map. Merton even anticipates it (footnote 57): level-dependent variance keeps the derivation but destroys the closed form → local vol |
| **Drift α unrestricted; no agreement on drifts needed** | Preference-free pricing; the P vs. Q separation in embryo | None — this is a *weakening*, and it's the deep reason Q-measure pricing works: drifts drop out of Eq. (34) entirely | Cornerstone of our Q-side/P-side architecture: Greeks come from a machine that never asked anyone's return forecast |
| **Bond dynamics (24) with no serial correlation of unanticipated returns** | Stochastic-rate extension; correct hedge = maturity-matched bond | Term-structure model is primitive (single-factor per maturity, nonstochastic δ) | For equity-book horizons, deterministic-rate BS is fine; the lasting lesson is *discount with the traded curve* (P(τ)), not a flat r, and that vega should be quoted against **total/integrated variance** (T = ∫V²ds), which cleanly accommodates term-structured vol |

### The meta-implication

The paper is effectively a proof-layering diagram: results proved under A1 alone survive **every** model failure above; results needing continuous trading + nonstochastic vol are exactly the fragile ones the 1987 crash and the vol-smile literature falsified. When we design the pricing engine's validation layer, the Part I theorems are the *invariant tests* (run against every model: BS, CRR, Heston, Merton-JD, SABR) and the Part II formulas are *model-specific golden values*.

---

## 2.6 Explain It Like I'm Five (and in Layman's Terms)

**ELI5.** Imagine a coupon that lets you buy a toy for $10 any time this year. Three things Merton figured out:

1. **Never use the coupon early (usually).** If the toy costs $15 today, you *could* use the coupon and pocket $5. But waiting is better: your $10 stays in your piggy bank earning interest, and if the toy suddenly goes on sale for $6, you're happy you never spent the $10 — you just throw the coupon away. The only reason to use it early is if the toy is about to hand out free candy (dividends) to people who *own* it, and coupon-holders get none.
2. **You don't need to predict anything to say smart things about the coupon's price.** Without knowing whether the toy will get more or less popular, you can still prove the coupon must cost at least *this* much and at most *that* much, and that a coupon with a lower buy-price must cost more than one with a higher buy-price. He proves lots of rules like this using only one idea: *nobody pays more for something that pays less in every possible future.*
3. **A "sell coupon" is trickier than a "buy coupon."** A coupon letting you *sell* the toy for $10 is sometimes worth using early — if the toy price crashes to $1, sell now, get your $10, and start earning interest — so those coupons cost extra for the early-use privilege, and there's no simple shortcut formula for them.

**Layman's version of Part II.** Black and Scholes showed that if you own a stock and sell just the right number of options against it, the ups and downs cancel and you've built something riskless — which must therefore earn the bank rate, and that requirement alone pins down the option's price. Merton's contribution: he showed this trick needs *fewer* beliefs than advertised (you never have to agree with anyone about where the stock is going — only about how much it wiggles), it still works when interest rates themselves bounce around (just hedge with a bond that matures when the option does), and the same trick prices a whole zoo of exotic contracts — options that die if the stock falls too far, options the company can buy back, options on stocks paying dividends. He also planted the flag for the biggest idea of all: a company's stock is itself just an option on the company's assets, with the debt as the strike price — which is how modern credit risk models were born.

---

## 2.7 Practical Relevance to Our Project (fund exposures; `dlab` implementation)

Ranked by how directly each result touches open design decisions:

1. **Phase-1 scope decision (DESIGN.md open question) — Theorem 2 is the deciding argument.** For non-dividend (or dividend-protected) underlyings, American calls = European calls, so a *European-vanilla-only* Phase-1 pricer already covers American calls exactly on that subset. What it can never cover: **American puts** (Th. 13) and calls over discrete dividends. Concrete recommendation this paper supports: Phase 1 = generalized BSM European pricer + the Th.-2 shortcut for American calls with a dividend guard; American puts route to CRR/FDM (already in ROADMAP Phase 1) with the free-boundary + smooth-pasting conditions (E10) as the FDM's American projection spec.
2. **The invariant test suite.** Every model in the library, every calibration output, and every mark pulled from the SQL store can be checked against: `f ≥ Max[0, S − E·P(τ)]` (E1); monotonicity and convexity in E (E3); `−P(τ) ≤ ∂f/∂E ≤ 0`; homogeneity `F(kS, kE) = kF(S,E)` (E4); European parity (E6); vega ≥ 0 (Th. 15); ∂F/∂r ≥ 0 (Th. 14). These are cheap, distribution-free, and catch both code bugs and bad data. Suggest a `dlab.diagnostics.rational_bounds` module run in CI and optionally against live chain snapshots.
3. **Dividend handling policy.** Merton demonstrates the street convention "reduce the strike by the dividend" is wrong (footnote 23 quantifies ~(d/S) proportional value loss at-the-money). Our engine should implement proper adjustments: continuous-yield (Merton) for indices, discrete escrowed/adjusted-tree handling for single names — a DESIGN.md line item.
4. **Discounting and vol inputs.** Eq. (38) says: discount with the *traded* zero price P(τ) (i.e., off the curve, not a flat r) and price off **integrated total variance** `T = ∫V²(s)ds`. The latter is exactly the hook for term-structured σ(t) and, later, for feeding GARCH-projected variance paths from the existing GARCH repo into a BS-consistent quote — a clean P→Q seam.
5. **Early-exercise boundary as a first-class output.** For American puts on the book, C[τ] (E10/E11) is risk information, not just pricing plumbing: distance-to-boundary tells the desk which puts are candidates for assignment/exercise. The perpetual closed forms (E11) double as FDM/tree convergence tests at long maturities.
6. **Barrier options.** If the book ever holds knock-outs, Eq. (55) is the closed-form benchmark; its image-solution structure is also the standard unit test for our FDM solver with absorbing boundaries.
7. **Corporate-liability lens.** The conclusion's firm-as-options program is Merton (1974) — already the next flagged paper. When we get there, the machinery is literally this paper's Section 6 PDE with firm value as the underlying.
8. **P/Q architecture confirmation.** The disappearance of α and μ from PDE (34) is the cleanest statement in the early literature of *why* our exposure engine can compute Greeks on the Q-side without any return forecasts, then hand them to P-side scenarios — the seam our whole two-pillar design sits on.

**Where each item lives in `dlab` (Phase 5, v0.6.0, 2026-11-24).** Row ids refer to [`../TRACEABILITY.md`](../TRACEABILITY.md).

| # | Item above | Shipped module (or deferred phase) | TRACEABILITY |
|---|---|---|---|
| 1 | Theorem 2 (no early exercise of American calls) | `dlab.models.exercise.route`: a pure router returning EUROPEAN_EXACT, NUMERICAL_REQUIRED or PERPETUAL_CLOSED_FORM with the checks it ran (Theorem 2, Eqs. 11–13; ERRATA ME-06, ME-07, ME-08, ME-16, ME-26). `dlab.api` does not route through it yet (owner question) | TR-P5-21 |
| 2 | The invariant test suite | the `dlab.diagnostics` battery: `check_chain`, `check_snapshot`, `check_model`, `check_portfolio`, `BoundsReport`, `TolerancePolicy` (B1–B21; the Phase 1 `rational_bounds_report` kept frozen). Runs on live snapshots are data-gated | TR-P5-24, TR-P5-25, TR-P5-26, TR-P5-43 |
| 3 | Dividend handling policy | `dlab.models.exercise.escrowed_binomial_price` (discrete escrowed dividends) together with the router's Eq. 12 check before every ex-date; the continuous yield q is in every pricer since P1/P2 | TR-P5-22, TR-P5-21 |
| 4 | Discounting with P(τ) and integrated total variance | `dlab.models.black_scholes.price_generalized` (Eq. 38/40, with `DiscountCurve` / `VarianceSpec` from P2); feeding GARCH-projected variance is P6/P7 | TR-P5-16, TR-P2-13 |
| 5 | Early-exercise boundary as a first-class output | `diagnostics["exercise_boundary_curve"]` / `["boundary_at_valuation"]` on single-option American `binomial` and `finite_difference` runs, `dlab.models.exercise.FreeBoundaryConditions`, and the perpetual closed forms in `dlab.models.perpetuals` | TR-P5-23, TR-P5-17, TR-P5-18 |
| 6 | Barrier options | `dlab.models.barriers` (Eq. 55, Eq. 57) and `dlab.models.paths.knock_out_call_mc` (Brownian-bridge Monte Carlo); an FDM solver with an absorbing boundary is deferred | TR-P5-19, TR-P5-02, TR-P5-51 |
| 7 | Corporate-liability lens | `dlab.structural` (the Black-Scholes 1973 version: equity, risky debt, default discount, credit spread, warrants); Merton (1974) and the (E, σ_E) → (V, σ_V) inversion are deferred | TR-P5-27, TR-P5-28, TR-P5-52 |
| 8 | P/Q architecture | measure labels on every result (`docs/conventions.md` §4, Phase 5 table in §10): pricers `"Q"`, the MFIV `"Q-model-free"`, realized variance and hedging simulations `"P"`, never summed | TR-P5-34 |

---

## 2.8 Limitations & Later Literature

- **Nonstochastic vol** → relaxed by Heston (1993) [our `1993-heston-closed-form-stochastic-volatility.md`], SABR (2002) [`2002-hagan-sabr-managing-smile-risk.md`], rough vol [`2014-gjr-volatility-is-rough.md`]. Merton's footnote 57 anticipates local vol (Dupire 1994).
- **No jumps** → Merton himself (1976) jump-diffusion; Kou (2002). Already Model 7 in `../option-pricing-models.md`.
- **Primitive rate model** → HJM (1992) and short-rate models supply the modern stochastic-rate option theory; the maturity-matched-bond hedging insight survives intact (it becomes the forward-measure/numeraire-change technique, Geman–El Karoui–Rochet 1995).
- **American finite-τ puts still have no closed form** → CRR (1979, next paper candidate), LSM Monte Carlo (Longstaff-Schwartz 2001, our Phase 4), analytic approximations (Barone-Adesi–Whaley 1987, Bjerksund-Stensland — Phase 1 items).
- **Positive-rate assumption** → negative-rate era required shifted/Bachelier-style models; our Bachelier coverage (`1900-bachelier-theory-of-speculation.md`) closes the loop.
- **Firm-as-options conjecture** → Merton (1974), the flagged next paper: structural credit, distance-to-default, KMV.

## 2.9 Glossary Additions

| Term (Merton 1973) | Meaning |
|---|---|
| Dominant / dominated security | A dominates B if A pays ≥ B in all states, > in some; rational prices admit neither |
| Bucket-shop / incipient assumption | Options in zero net supply; their existence doesn't perturb the underlying's distribution |
| Intrinsic value (Merton's definition) | Max[0, S − E·P(τ)] — strike at *present value*, not Max[0, S − E] |
| Worth more "alive" than "dead" | Option value if held exceeds value if exercised now → no early exercise |
| Payout-protected | Contract adjusted so its value is invariant to the firm's dividend policy |
| Modified European warrant | American warrant exercisable only at discrete dates (strike-change/dividend dates); priced by backward recursion |
| D.I.S.P. | Distribution of returns Independent of Stock Price level — the condition behind homogeneity/convexity theorems |
| High-contact / smooth-pasting condition | ∂W/∂S = 1 at the early-exercise boundary; a consequence of value-maximization, not an assumption |
| Down-and-out option | Call nullified if spot touches a lower barrier; first closed-form barrier option |
| Total variance V² | σ² + δ² − 2ρσδ — variance of the stock/bond ratio; the correct vol input under stochastic rates |
| Forced conversion | Company calls a warrant when exercise value exceeds the call price, forcing holders to exercise |

## 2.10 dlab implementation (cross-links, Phase 5 — v0.6.0, 2026-11-24)

Paper equations and theorems → `dlab` code → rows in [`../TRACEABILITY.md`](../TRACEABILITY.md). Conventions (units, measure labels, model ids, the M-rules) are in [`../conventions.md`](../conventions.md) §10; corrections to the spec are the ME entries of `specs/ERRATA.md`. Every closed form is labelled `"Q"` with a `merton73:*` or `black_scholes:generalized` model id.

| Paper | `dlab` | TRACEABILITY |
|---|---|---|
| (E1)–(E6) Theorems 1–15 as no-arbitrage checks (bounds, convexity, homogeneity, parity, American brackets) | `dlab.diagnostics.check_chain`, `check_snapshot`, `check_model`, `check_portfolio` (Theorem 7), `BoundsReport`, `TolerancePolicy`, `CHECK_IDS` | TR-P5-24, TR-P5-25, TR-P5-26 |
| (E2) Theorem 2; Eqs. (11)–(13) | `dlab.models.exercise.route`, `RouteResult` | TR-P5-21 |
| (E9) Eq. (38) / (40), stochastic rates and total variance | `dlab.models.black_scholes.price_generalized` | TR-P5-16 |
| (E10) Eqs. (44a)/(44b)/(45), free boundary and smooth pasting | `dlab.models.exercise.FreeBoundaryConditions`; boundary diagnostics of `dlab.models.binomial.price` / `dlab.models.finite_difference.price` | TR-P5-23 |
| Eq. (46), perpetual call with a constant dollar dividend | `dlab.models.perpetuals.perpetual_call_constant_dividend` (gammaincc form; ERRATA ME-01, ME-12) | TR-P5-18 |
| (E11) Eqs. (49)–(52), perpetual American put | `dlab.models.perpetuals.perpetual_american_put`; the [X] dividend-yield version `perpetual_american_put_q` | TR-P5-17 |
| (E12) Eqs. (53)–(57), down-and-out call | `dlab.models.barriers.down_and_out_call`, `dlab.models.barriers.perpetual_down_and_out_call`; Monte Carlo check `dlab.models.paths.knock_out_call_mc` | TR-P5-19, TR-P5-02 |
| (E13) Eq. (62), perpetual callable warrant | `dlab.models.perpetuals.callable_warrant_perpetual` | TR-P5-20 |
| Section 5, dividends and discrete payouts | `dlab.models.exercise.escrowed_binomial_price` on `dlab.core.curves.DividendSchedule` | TR-P5-22, TR-P2-14 |
| Figures 1–4 | `dlab.viz.merton1973` (`me73_figure1_data` … `me73_figure4_data`, `plot_me73_figure1` … `plot_me73_figure4`); `docs/figures/merton1973/` from `notebooks/merton1973.py` | TR-P5-31, TR-P5-32 |

**Results note.** The perpetual put at S = K = 100, r 5%, σ 30% has γ = 1.1111111111, boundary C* = 52.6315789474 and value 23.2146791256; a 5000-step CRR American put at τ = 100 years is within 0.042% of it, while at 50 years the gap is a real finite-maturity gap, not lattice error (ERRATA ME-02). Eq. (46) is evaluated as S·Q(γ+1, x) − (d/r)·Q(γ, x) because the hyp1f1 form cancels catastrophically. Eq. (55) at τ = 300 differs from Eq. (57) by up to 2.3e-5, bounded by K·e^{−rτ}, not 1e-8 (ME-04 clarification). Eq. (62) holds only up to S̄ = K_c + K; beyond it the value is S − K (ME-05). Checking Eq. (12) only on the valuation date is not enough: a dividend just before expiry can make early exercise optimal (S 150, K 100, D 3 at t = 0.99: American 55.7069 vs European 53.1666; ME-06). The American weak strike-slope bound uses max_t P(0,t) (ME-27).

---

*Created: 2026-07-13. Source: `merton_option_pricing.pdf` (JSTOR scan of Bell J. Econ. & Mgmt. Sci. 4(1), 1973). Fits the paper registry as the direct companion to Black-Scholes (1973); flagged successors: Merton (1974) corporate debt, Cox-Ross-Rubinstein (1979).*
