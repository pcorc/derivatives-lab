# Paper Reference: Black & Scholes (1973), "The Pricing of Options and Corporate Liabilities"

> One paper per file. Registry, reading order, and the cross-paper concept index live in [`INDEX.md`](INDEX.md). Structure: TL;DR (thesis) → high-level summary → elementary explanation → labeled key equations → assumptions → detailed section notes → practical relevance.
> **Consolidation note (2026-07-13):** formerly `quant_finance_foundations.md`; content unchanged.
> **Companions:** `1973-merton-rational-option-pricing.md` (the direct companion paper — early-exercise theorems, stochastic rates, barriers) · `../option-pricing-models.md` §2 (Model 1, incl. reference-code study).

---

# Black & Scholes (1973), "The Pricing of Options and Corporate Liabilities"

*Journal of Political Economy, Vol. 81. Fischer Black (U. Chicago) and Myron Scholes (MIT).*

## TL;DR / Thesis in one paragraph

If options are correctly priced, no riskless arbitrage profit can be made by combining long/short positions in an option and its underlying stock. Because a continuously rebalanced hedge of stock and option is riskless, it must earn exactly the risk-free rate. That single equilibrium condition pins down a unique partial differential equation whose solution — with the option's payoff as the boundary condition — is the option valuation formula. Crucially, the expected return of the stock does not appear anywhere in the answer. The same machinery values corporate liabilities (equity, bonds, warrants) because they are themselves options on firm assets.

---

## High-level summary

1. **The gap being filled.** Prior valuation work (Sprenkle, Boness, Samuelson, Baumol–Malkiel–Quandt, Chen) produced formulas of the right general shape but all contained arbitrary, unestimable parameters — typically an expected growth rate of the stock and/or a risk-adjusted discount rate for the option. Thorp & Kassouf got close by computing empirical hedge ratios, but never imposed the equilibrium condition that a hedged position must earn the riskless rate.

2. **The core argument.** Under "ideal conditions" (constant known rate, lognormal diffusion with constant variance, no dividends, European exercise, no frictions, unrestricted borrowing/shorting), the option value w(x, t) depends only on the stock price x, time t, and known constants. Holding one share long and 1/w₁ options short creates a locally riskless position. Continuous rebalancing makes the hedge exact; its return must equal r. Equating the hedged position's drift with r·(equity in position) yields the Black-Scholes PDE. Solving it with the terminal payoff condition — via a substitution that turns it into the physics heat equation — gives the closed-form call value.

3. **The punchline insight.** The stock's expected return (its drift, μ) cancels out. Valuation is preference-free: two investors who violently disagree about where the stock is going must still agree on the option's price relative to the stock. Only volatility, rate, strike, spot, and time to maturity matter. This is the seed of risk-neutral pricing.

4. **Verification by a second route.** They re-derive the same PDE from CAPM: an option's beta equals the stock's beta scaled by the option's elasticity (xw₁/w). Substituting expected returns from CAPM into the stochastic expansion of Δw cancels the market-risk terms, recovering the identical PDE — a good consistency check that the result doesn't hinge on the hedging construction alone.

5. **Extensions inside the paper.**
   - American calls on non-dividend stock = European calls (early exercise never optimal, per Merton).
   - European puts follow from the same PDE with a different boundary condition; put-call parity drops out of the derivation.
   - American puts can be worth more than European (early exercise can pay); no closed form exists.
   - Dividends break the formula; the conventional strike-adjustment for dividends is shown to be inadequate protection.
   - Warrants: handle dilution by treating the warrant as an option on the firm's *equity* (stock + warrants) at a scaled strike, with variance measured on equity.
   - **Corporate liabilities as options**: common stock of a leveraged firm is a call option on firm assets with strike = face value of debt; the bond is firm value minus that call. This prices default risk — the discount on a risky bond versus a riskless one falls straight out of the formula. Coupon bonds make equity a *compound* option (option on an option on...), which the constant-variance formula cannot handle.
   - Capital structure and dividend policy shift value *between* stockholders and bondholders (leverage and dividends favor equity at bondholders' expense), motivating indenture covenants.

6. **Empirical results (Black & Scholes 1972).** Market prices deviate systematically: option buyers overpay relative to the formula, writers receive roughly formula value — the spread is transaction costs, borne by buyers. The market underweights variance differences (low-risk stock options are relatively overpriced). Deviations are not exploitable net of costs.

---

## Elementary explanation (plain English, no jargon)

**What's an option?** A call option is a ticket that gives you the right — but not the obligation — to buy a stock at a fixed price (the "strike") on or before a set date. A put is the same idea for selling. "European" means you can only use the ticket on the final date; "American" means any time up to it.

**The problem.** What is that ticket worth *today*? Intuitively it depends on where you think the stock is headed — and that's exactly what made earlier attempts fail, because nobody agrees on where a stock is headed, and any formula containing "expected growth" is a formula containing a guess.

**The trick.** Black and Scholes noticed that an option and its stock move together in a predictable way over any tiny instant. If the stock ticks up $1 and the option reliably ticks up 50 cents, then owning one share while being short two options means the moves cancel: you're holding a position whose value doesn't care what the stock does next. A position with no risk must earn the same as a savings account (the risk-free rate) — if it earned more, everyone would borrow money to pile in until the excess vanished.

**Why that solves everything.** "This hedged bundle must earn the risk-free rate at every instant" is a very strict requirement. Written out mathematically, it becomes an equation the option price has to satisfy at every stock price and every moment, plus one known fact: at expiration, the option is worth exactly max(stock − strike, 0). One equation + one known endpoint = exactly one possible price function. That function is the Black-Scholes formula.

**The surprising part.** Your opinion about the stock's future direction is irrelevant to the option's fair price. What matters is only:
- today's stock price,
- the strike price,
- time left until expiration,
- the risk-free interest rate,
- how *jumpy* the stock is (its volatility).

More volatility = more valuable option (both calls and puts), because the option captures the upside of big swings while capping the downside at zero.

**A physical analogy.** The equation they derived is literally the heat-diffusion equation from physics. The option's expiration payoff is like an initial temperature pattern along a metal bar; the value today is what that pattern looks like after heat has diffused. Uncertainty spreads value the way heat spreads through metal.

**And the corporate finance bonus.** Own stock in a company that has debt? You effectively own a call option: at debt maturity, shareholders "buy the company back" from bondholders by paying off the face value — or walk away (default) if the company is worth less. So the same formula prices equity, risky bonds, and the default discount on those bonds.

---

## Key equations, labeled

Paper notation: **x** = stock price, **c** = exercise (strike) price, **t** = current time, **t\*** = maturity, **v²** = variance rate of stock return, **r** = short-term rate, **w(x,t)** = call value, **u(x,t)** = put value, **N(·)** = cumulative standard normal. Subscripts denote partials: w₁ = ∂w/∂x, w₂ = ∂w/∂t, w₁₁ = ∂²w/∂x².

### Notation map (paper → modern)

| Paper | Modern | Meaning |
|---|---|---|
| x | S | spot price of underlying |
| c | K | strike price |
| t* − t | T (or τ) | time to expiration |
| v | σ | volatility (std dev of returns, annualized) |
| w(x,t) | C(S,t) | call value |
| u(x,t) | P(S,t) | put value |
| w₁ = ∂w/∂x | Δ (delta) | hedge ratio / first derivative w.r.t. spot |
| w₁₁ | Γ (gamma) | second derivative w.r.t. spot |
| w₂ = ∂w/∂t | θ-related | time derivative |

### Eq. (1) — Hedge ratio
```
Options sold short per share held long = 1 / w₁(x,t)
```
Equivalently: hold w₁ (= Δ) shares per option shorted. This is the birth of **delta hedging**.

### Eq. (2)–(3) — Equity in the hedged position and its change
```
Equity = x − w/w₁          (2)
ΔEquity = Δx − Δw/w₁       (3)
```

### Eq. (4) — Itô expansion of the option price (stochastic calculus)
```
Δw = w₁Δx + ½ w₁₁ v² x² Δt + w₂ Δt
```
Modern reading: dC = Δ·dS + ½Γσ²S²dt + (∂C/∂t)dt.

### Eq. (6)–(7) — The no-arbitrage condition and the Black-Scholes PDE
Setting the (riskless) hedged return equal to r yields:
```
w₂ = r·w − r·x·w₁ − ½ v² x² w₁₁        (7)
```
Modern form:
```
∂C/∂t + ½σ²S² ∂²C/∂S² + rS ∂C/∂S − rC = 0
```
**This is the Black-Scholes PDE** — the paper's central result. Note μ (expected stock return) is absent.

### Eq. (8) — Boundary (terminal) condition for a European call
```
w(x, t*) = x − c   if x ≥ c
         = 0       if x < c
```
i.e., payoff = max(S − K, 0).

### Eq. (9)–(12) — Solution technique
A change of variables transforms (7)+(8) into the **heat equation** y₂ = y₁₁ (eq. 10), whose solution is known (Churchill 1963). Substituting back gives:

### Eq. (13) — ★ The Black-Scholes call formula ★
```
w(x,t) = x·N(d₁) − c·e^{r(t−t*)}·N(d₂)

d₁ = [ln(x/c) + (r + ½v²)(t* − t)] / (v·√(t* − t))
d₂ = [ln(x/c) + (r − ½v²)(t* − t)] / (v·√(t* − t))    (= d₁ − v√(t*−t))
```
Modern form: **C = S·N(d₁) − K·e^{−rT}·N(d₂)**.
Two structural remarks made in the paper:
- Expected stock return does not appear → valuation is preference-free.
- Maturity (t*−t) enters only multiplied by r or v², so lengthening maturity is equivalent to scaling up both r and v² proportionally. Value is increasing in each of t*, r, v² and approaches the stock price in the limit (Merton 1973).

### Eq. (14) — Delta of a call
```
w₁(x,t) = N(d₁)
```
The hedge ratio in closed form. Also implies xw₁/w > 1 always: **an option is always more volatile (in % terms) than its stock**.

### Eq. (15) — Option beta via elasticity (CAPM derivation)
```
β_w = (x·w₁ / w) · β_x
```
Option beta = stock beta × elasticity Ω = SΔ/C. The quantity xw₁/w is the % change in option price per % change in stock price. (Directly relevant to translating option positions into equity-equivalent exposure.)

### Eq. (16)–(21) — Alternative derivation
Plugging CAPM expected returns E(Δx/x) = rΔt + aβₓΔt and E(Δw/w) = rΔt + aβ_wΔt into the Itô expansion cancels all terms in a and βₓ, reproducing PDE (7). Same answer, no hedging argument needed.

### Eq. (22)–(23) — Put PDE and boundary condition
Same PDE; terminal condition u(x,t*) = max(c − x, 0).

### Eq. (25) — Put-call parity (derived, not assumed)
```
w(x,t) − u(x,t) = x − c·e^{r(t−t*)}
```
Modern: **C − P = S − K·e^{−rT}**. Long call + short put replicates a leveraged (margined) stock purchase. (Attribution: relation first noted by Stoll 1969, valid only for European options.)

### Eq. (27) — European put formula
```
u(x,t) = −x·N(−d₁) + c·e^{r(t−t*)}·N(−d₂)
```
Modern: **P = K·e^{−rT}·N(−d₂) − S·N(−d₁)**.

---

## The seven "ideal conditions" (assumptions)

a) Short-term interest rate is **known and constant**.
b) Stock follows a **continuous random walk** with variance proportional to price² → **lognormal** terminal distribution; **constant variance rate**.
c) **No dividends** or distributions.
d) Option is **European** (exercise only at maturity).
e) **No transaction costs**.
f) **Unlimited borrowing** at the short rate, any fraction of price.
g) **No short-selling penalties** (full use of proceeds).

Each is a lever for later literature: stochastic rates, stochastic/local vol, dividends, American exercise, frictions.

---

## Detailed notes by section

### Prior literature and why it failed
Sprenkle's formula (shown explicitly in the paper) has the modern shape kxN(b₁) − k\*cN(b₂), but k (expected price-appreciation ratio) and k\* (risk discount factor) are free parameters he could not estimate. Samuelson (1965) requires α (stock's expected return) and β (warrant's discount rate) — no equilibrium model determines them. Samuelson & Merton (1969) advance to treating option price as a function of stock price but end up dependent on an assumed utility function, having ignored diversification. Thorp & Kassouf (1967) compute empirical hedge ratios but never impose that the hedged return must be riskless-rate — the exact step Black-Scholes supply.

### The hedging illustration (worked example in paper)
Stock at $15, option at $5, slope w₁ = ½ → buy 1 share, short 2 options; equity = $15 − $10 = $5. If unadjusted, a ±$5 stock move drops equity to ~$4.25 in *either* direction (change is direction-independent → zero covariance with the stock/market), and time decay of the shorted options works in the hedger's favor, offsetting it. Discretely rebalanced hedge risk is diversifiable; continuously rebalanced, it is zero.

### Dividends and early exercise
- American call, no dividends: never exercise early → worth same as European (Merton 1973).
- American put: early exercise can be optimal (e.g., stock near zero — take c now and earn interest); worth more than European; **no closed-form** (as of the paper).
- Dividends: early exercise of American calls can be optimal only just before ex-dividend. The market convention of reducing strike by the dividend is *not* adequate protection (holding-company counterexample: pay out all assets as a dividend → option worthless regardless of strike adjustment).

### Warrants (dilution)
If exercising outstanding warrants would double share count: treat warrants as options on the firm's *equity* (all stock + all warrants) at **half** the stated strike, with v² = variance of return on equity, not the stock. Generalizes to other dilution ratios.

### Corporate liabilities as options (the "corporate liabilities" half of the title)
- Levered firm, pure-discount debt with face value c maturing in 10 yrs: **stock = call on firm assets**, value w(x,t) with x = firm asset value; **bonds = x − w(x,t)**.
- **Default-risk discount** on the bond = riskless bond value − (x − w(x,t)).
- Higher face value c → bond market value rises less than proportionally; more leverage (holding firm value fixed) transfers value from bondholders to stockholders. Similarly, larger dividends always favor stockholders over bondholders (extreme case: pay out everything, "steal" the firm). Hence covenants.
- Coupon bonds → equity is a **compound option** (option on option on ... on the firm). Formula (13) *cannot* be used even approximately here, because the variance of an option's return is not constant. Callable and convertible features add further options to the package (convertibles: bondholders hold an option to buy part of the company from stockholders).
- Capital structure irrelevance (Modigliani-Miller) is invoked: total firm value is independent of the debt/equity split; the option framework describes how the *split* is priced.

### Empirical tests
Black & Scholes (1972, J. Finance): buyers pay above formula value, writers receive ≈ formula value; gap = transaction costs, borne by buyers. Market underestimates the effect of variance differences (options on low-variance stocks relatively overpriced). No exploitable profit net of costs.

---

## Practical relevance to this project (fund exposure calculations)

- **Delta / equity-equivalent exposure**: eq. (14), Δ = N(d₁). An option position's notional-adjusted contribution to equity exposure is contracts × multiplier × Δ × S. This is the standard way to fold option books into a fund's net/gross equity exposure.
- **Elasticity / leverage**: Ω = SΔ/C = xw₁/w (eq. 15) > 1 always. Useful for beta-adjusted exposure: option beta = Ω × underlying beta.
- **Put-call parity** (eq. 25) as a data-integrity check: C − P − S + Ke^{−rT} should be ≈ 0 for matched European strikes/expiries; deviations flag bad marks, dividend effects, or American-style early-exercise premium.
- **Gamma term** in eq. (4) is the basis for second-order exposure (convexity) reporting.
- **Known limitations to respect in implementation**: no dividends (need Merton's dividend-yield extension for index/equity options), constant vol (real books need per-strike implied vols), European exercise (American puts and dividend-paying American calls need binomial/other numerics).

---

## dlab implementation (cross-links, Phase 5 — v0.6.0, 2026-11-24)

Where the paper's results live in `dlab`, with their rows in [`../TRACEABILITY.md`](../TRACEABILITY.md). Conventions (units, labels, the C-rules) are in [`../conventions.md`](../conventions.md) §10; errata in `specs/ERRATA.md` (BS section and "Phase 5 additions").

| Paper result | `dlab` | TRACEABILITY |
|---|---|---|
| Eq. (13) / (27) call and put, Eq. (14) delta, Eq. (25) parity | `dlab.models.black_scholes.price`, math in `dlab.greeks.bsm.price` (audit: `../audits/bs1973_audit.md`) | TR-BASE-01, TR-P1-01, TR-P2-05 |
| Corporate liabilities: stock = call on the firm, bonds = firm − stock, default discount, credit spread; coupon bonds refused as compound options | `dlab.structural.structural_value`, `dlab.structural.StructuralResult`, `dlab.structural.CompoundOptionError` | TR-P5-27 |
| Warrants: the "doubling" case (options on equity at half the strike) and the general dilution rule | `dlab.structural.warrant_price_doubling`, `dlab.structural.warrant_price_from_equity`, `dlab.structural.warrant_price` ([X] general λ = n/(n + m)) | TR-P5-28 |
| Figure 1 (option value vs stock price at three maturities, with lines A and B) | `dlab.viz.bs1973.bs73_figure1_data`, `dlab.viz.bs1973.plot_bs73_figure1`; `docs/figures/bs1973/bs73_f1_option_value.png` (`notebooks/bs1973.py`) | TR-P5-29, TR-P5-32 |
| Hedging illustration (long 1 share, short 2 options at Δ = ½) | `dlab.viz.bs1973.bs73_hedging_illustration`, `dlab.viz.bs1973.format_bs73_hedging_table`; `docs/figures/bs1973/bs73_hedging_illustration.txt` | TR-P5-29 |
| Discretely rebalanced hedge: risk diversifiable, zero in the continuous limit | `dlab.varswaps.hedge_error_study` (on the P3 ledger `dlab.attribution.variance.hedged_pnl_ledger`), `dlab.viz.bs1973.bs73_hedging_convergence_data`; `docs/figures/bs1973/bs73_hedging_convergence.png` | TR-P5-13, TR-P5-40, TR-P5-29 |

**Results (all labelled `"Q"`; goldens from the independent oracle `src/dlab/tests/_p5_oracle.py`).**
- *Corporate liabilities* (V 100, F 80, T 5, r 5%, σ_V 25%): equity 42.4669272031, debt 57.5330727969, default discount 4.7709898489 (the BS put on the firm, computed directly so it is never negative), credit spread 0.015933334629 per year, and E + D = V. The spread uses a log1p route that keeps tiny spreads accurate (ERRATA BS-15, BS-25). Coupon bonds raise `CompoundOptionError`, because the paper itself says Eq. (13) cannot be used for them. A payout yield on firm assets, and with it the paper's "larger dividends favour stockholders" statement, is deferred (TR-P5-52).
- *Warrants:* the doubling case at S = K = 10 (r 5%, σ 30%, T 1) gives W = 1.0842899487 as the fixed point W = ½·BS(S + W, K); the literal "half the strike" reading needs that fixed point (ERRATA BS-01, BS-13). W is non-increasing in the dilution ratio, not strictly decreasing (BS-18).
- *Figure 1:* the paper states no parameters (footnote 4), so the figure uses r 5%, σ 30%, T 1.5 / 0.75 / 0.25 and K 20, labelled "chosen, not stated in the paper". Line B is drawn as printed, S − K, and the tighter rational bound S − K·e^{−rT} is added dashed (ERRATA BS-20).
- *Hedging illustration:* Black-Scholes cannot produce the paper's "$5 option, equity $5 → $4.25" numbers with K = 20 and r ≥ 0 (ERRATA BS-24). At σ = 0.6894665655 (Δ = ½ at S = 15, r 5%, T 1) the call is 2.833937 and a ±$5 move costs −0.859 / −1.065: the loss is second-order and direction-independent to leading order, and the asymmetry is third-order (BS-16).
- *Discrete hedging:* the hedge-error sd falls like n^{−1/2} in the number of rebalances, and E^Q[P&L] = 0 at μ = r − q. The study never claims the P&L is μ-invariant at finite Δt (ERRATA BS-07).

---

# Successors

*The paper queue has moved to the central registry in [`INDEX.md`](INDEX.md).* The direct companion — Merton (1973), "Theory of Rational Option Pricing," referenced throughout this paper for the early-exercise results, dividend adjustments, and comparative statics — is now fully reviewed in `1973-merton-rational-option-pricing.md`.
