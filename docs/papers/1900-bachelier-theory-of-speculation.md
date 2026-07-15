# Paper Reference: Bachelier (1900), "The Theory of Speculation" (*Théorie de la Spéculation*)

> One paper per file. Registry, reading order, and the cross-paper concept index live in [`INDEX.md`](INDEX.md).
> Internal structure: TL;DR → High-Level Summary → Elementary Version → Section-by-Section
> Walkthrough → Key Equations (labeled) → Numerical Results & Calibration → Modern
> Connections → Limitations → Glossary.
> **Consolidation note (2026-07-13):** formerly `quant_foundations_reference.md`; content unchanged, scaffolding for other papers moved to `INDEX.md`.

*Annales scientifiques de l'École Normale Supérieure, Sér. 3, 17 (1900), p. 21–86. English translation by D. May.*

## 1.0 TL;DR

Bachelier's doctoral thesis is the birth certificate of mathematical finance. Five years
before Einstein's Brownian motion paper, he models stock-price fluctuations as a continuous
random walk, derives the Gaussian transition density from first principles, connects the
evolution of probability to the heat equation, prices options by imposing that every
speculation is a fair game (expected P&L = 0), proves that at-the-money option value grows
like √t, solves first-passage (barrier-touch) problems with the reflection principle, and
validates all of it against five years of Paris Bourse data on French government bonds
(Rentes). Nearly every core object of modern derivatives theory — martingale pricing,
diffusion PDEs, the strike-density relationship, payoff diagrams, barrier probabilities —
appears here in embryonic form.

---

## 1.1 High-Level Summary

**The problem.** Price movements are driven by innumerable, unforecastable influences, so
Bachelier argues an exact *dynamic* theory of prices is impossible. What *is* possible is a
*static* theory: at any instant, the market implicitly assigns a probability law to future
price fluctuations, and that law can be characterized mathematically.

**The central axiom (the fair-game / martingale principle).** Since every trade has a buyer
and a seller with opposite views, the market as a whole "believes, at any given instant, in
neither a rise nor a fall." Formally: *the mathematical expectation of a speculator is nil*
— provided prices are measured relative to what Bachelier calls the **true price**, which is
the current price adjusted for carry (coupon accrual net of financing/contango). In modern
language: the forward price is a martingale, and all pricing is done relative to the
forward, i.e., under something very close to the forward measure.

**The distribution.** From the requirement that the transition density be consistent over
time (his consistency equation is exactly the Chapman–Kolmogorov equation), Bachelier
derives that price changes are Gaussian, centered at the true price, with dispersion growing
as √t. He re-derives the same result a second way as the continuum limit of a symmetric
coin-flip random walk (binomial → Gaussian via Stirling), and a third way by showing the
probability field obeys Fourier's heat equation — his "radiation of probability."

**Option pricing.** Applying the fair-game axiom to the buyer of an option yields an
integral equation linking the option premium, its distance from the forward, and the
density. Two landmark corollaries: (i) the value of an at-the-money ("simple") option is
a = k√t — option value is proportional to the square root of time to expiry, with k the
volatility coefficient; (ii) differentiating his pricing equation twice with respect to the
strike-like variable recovers the probability density — the Breeden–Litzenberger (1978)
result, 78 years early.

**Path-dependent results.** Using a combinatorial argument of Désiré André (the reflection
principle), Bachelier proves that the probability a level is *touched* at any time before t
is exactly *twice* the probability the price ends *beyond* it at t. He derives the
first-passage-time density (a Lévy distribution: infinite mean, mode at c²/3σ²), and — via
the method of images — the conditional price distribution given a barrier was never touched.
This is the mathematical core of every barrier-option and stop-loss-probability calculation
used today.

**Empirics.** He calibrates two coefficients (carry drift b, volatility k) to the 3% French
Rente over 1894–1898 and checks the theory against observed option spreads, exercise
frequencies, and touch frequencies. Agreement is good, and he closes with the famous line
that the market, "unwittingly, obeys a law which governs it: the Law of Probability."

**Why it matters for this project.** The paper contains, in one place: the martingale/fair-
value pricing principle, the arithmetic-Brownian ("normal") model still used for rate and
spread options, the √t scaling that underlies every vol/exposure calculation, ATM straddle
approximations, strike-space density extraction, and first-passage machinery. It is the
common ancestor of everything we will layer on top of it.

---

## 1.2 Elementary Version (plain-language concepts)

**The market as a coin flip.** Imagine a price that, every tiny slice of time, ticks up by a
small fixed amount or down by the same amount, each with probability ½. Nobody knows the
next flip. After many flips, the *sum* of the flips — the total price change — follows the
familiar bell curve (that is the Central Limit Theorem in action). This is Bachelier's model
of a market price.

**Why √t.** Independent random moves don't add in size; they add in *variance* (size²).
Variance grows linearly with time, so the typical size of the total move grows like the
square root of time. A stock that typically moves 1 in a day typically moves about √30 ≈ 5.5
in a month, not 30. Everything in the paper — option values, median ranges, barrier
probabilities — inherits this √t scaling.

**The fair game.** For every buyer there is a seller. If the market genuinely expected the
price to rise, sellers would refuse to sell at the current price. So, after correcting for
mechanical carry effects (bond coupons you earn while holding, financing charges you pay),
the expected profit of any position is zero. This doesn't say you can't make money — it says
that *a priori*, before events unfold, gains and losses are balanced. Modern finance calls a
process with this property a **martingale**.

**True price = forward price.** A bond that pays a coupon drifts upward in price between
payments (it accrues value), and forward positions pay/receive a financing spread
(contango). Bachelier strips out these known, mechanical drifts and measures everything
relative to the drift-adjusted price — the "true price." Today we'd say: quote everything
against the forward, and the forward is the fair bet.

**The bell curve as the market's opinion.** The market can't predict the future price, but
it *does* have an opinion about how likely various moves are. Bachelier says that opinion is
a bell curve centered on the true price: small moves likely, large moves increasingly rare,
symmetric up vs. down, and widening with the square root of time.

**Options in 1900 Paris (the "prime" system) — slightly different from today's options.**
A modern equity option has a negotiated strike and a negotiated premium. A Paris *prime*
had a **fixed, standardized premium** (e.g., 50, 25, or 10 centimes) and a **negotiated
price level** (the "spread" above the forward at which you transact). If at declaration day
the price was below the "foot of the option" (transaction price minus premium), you
abandoned the trade and lost exactly the premium; above it, the trade became a regular
forward purchase. Economically it is a call option: capped loss, uncapped gain. A **simple
option** is the special case where premium = spread — this corresponds to an at-the-money
option, and it's where Bachelier's cleanest results live.

**Why an ATM option is worth k√t.** The buyer of a simple option pays `a` to receive the
upside of a forward without the downside. Fair-game logic says `a` must equal the expected
value of the upside alone: the average of all positive outcomes weighted by probability.
For a bell curve widening like √t, that average positive move is proportional to √t. So
option value grows with the square root of time — buying 4× the time only doubles the cost.

**The mirror trick (reflection principle).** What's the chance the price touches +10 at
some point this month? Take every path that touches +10 and then ends *below* it, and flip
the post-touch part in a mirror at +10 — you get an equally likely path ending *above* +10.
Touching paths therefore come in mirror pairs, one ending above and one ending below the
level, so: **P(touch level by time t) = 2 × P(end beyond level at time t)**. A wonderfully
simple result with real risk-management uses (stop-loss touch probabilities).

**Payoff diagrams.** Bachelier draws profit-vs-price diagrams — the "hockey stick" charts —
for forwards, options, straddles, spreads, and ratio combinations. These are the earliest
known payoff diagrams, and they are exactly what an options desk sketches today.

---

## 1.3 Section-by-Section Walkthrough

### A. The Operations of the Stock Exchange (market mechanics)
- **Forward contracts** (*opérations fermes*): linear P&L, settled at month-end
  "liquidation," rolled by paying/receiving the **contango** (*report*; negative contango =
  *déport*, backwardation). Coupon detachment drops the price by the coupon; buyer receives
  the coupon, seller receives the contango.
- **Equivalent / true prices**: the price path implied by pure carry. Daily drift
  `b = (accrued coupon over n days − contango C)/n`. The **true price** for m days ahead =
  quoted price + m·b. This isolates the martingale component of the price.
- **Options** (*primes*): fixed premium h, negotiated spread; abandonment vs. exercise at
  the "declaration of options" (day before liquidation); foot of the option = transaction
  price − premium. Also **options for a fall** (synthetic puts: sell forward + buy call),
  next-day micro-options, and options for the following liquidation.
- **Calls-of-more** (*options du double/triple*): pay a spread r above the forward for a
  position that loses 1 unit below the transaction price but gains n units above —
  economically a forward plus (n−1) embedded ATM-ish calls struck at the transaction price.
- **A static-arbitrage aside**: Bachelier exhibits a 3-leg option combination (1 long /
  4 short / 3 long across three premium levels) that would profit at *every* price if quoted
  spreads violated a convexity-like restriction — and notes such quotes "never occur in
  practice." This is an early no-arbitrage consistency condition across strikes.

### B. Probabilities in the Operations of the Stock Exchange (the axioms)
- Two kinds of probability: objective/mathematical vs. subjective expectations about future
  events. The theory only models the first; the second nets out across buyers and sellers.
- **Mathematical expectation** (probability-weighted profit) and **mathematical advantage**
  (positive expectation / total absolute expectation; = ½ for a fair game).
- **Fundamental principle:** relative to true prices, *the mathematical expectation of a
  speculator is nil* — and this holds for complex, multi-stage strategies too (e.g., "buy
  intending to resell after a 50c rise" still has zero expectation). This is the martingale
  property including stopped strategies — a proto optional-stopping statement.

### C. The Probability Law (three derivations of the Gaussian)
1. **Consistency argument.** The probability of reaching z at t₁+t₂ must equal the
   convolution over intermediate prices x at t₁ (Chapman–Kolmogorov). A Gaussian family
   solves it, with parameter evolving so that the density is
   N(0, variance ∝ t). Dispersion ∝ √t follows from the functional equation.
2. **Random-walk limit.** Symmetric binomial (p = q = ½) over m = t/Δt steps of size Δx;
   Stirling's formula gives the Gaussian, with the same √t law and the identification of the
   expectation coefficient k.
3. **Radiation/diffusion of probability.** Each price "radiates" probability to its
   neighbors in proportion to the probability difference — a discrete Fick's-law argument —
   giving **Fourier's heat equation** for the cumulative probability. He then re-derives it
   without assuming discrete jumps (a continuity/local-move argument), and solves it with
   the correct boundary conditions to recover the Gaussian tail integral.
- Along the way: inflection points of the density at x = ±σ√t (where the probability of a
  given price, viewed as a function of t, peaks); series and continued-fraction methods
  (Laplace) for the Gaussian integral; use of tabulated Θ (erf) functions.

### D. Option Pricing (fair-game valuation)
- Setting the buyer's total expectation to zero over the three payoff regions (abandon /
  partial loss / profit) yields the **integral pricing equation** (B6 below), a normal-model
  call-pricing formula in disguise.
- Differentiation gives **d²h/dm² = p(m)**: curvature of option value in strike space equals
  the probability density (B7) — Breeden–Litzenberger avant la lettre.
- **Simple (ATM) options:** a = k√t (B8). Buyer's probability of profit = 0.345,
  *independent of expiry* (B9). Positive expectation of the buyer ≈ 0.55a? (value given in
  source tables; the structural point is that it is a fixed multiple of a).
- **Put-and-call (stellage / straddle):** buy an ATM call + ATM put for total 2a; the seller
  profits inside ±2a; buyer's success probability ≈ 0.42, seller's ≈ 0.58 (time-invariant).
- **Approximate law of spreads:** premium × spread ≈ a² = k²t (B10) — an isoprice hyperbola
  in (premium, spread) space, maximized when premium = spread (the ATM case). Consequences:
  on securities (fixed premium), spreads grow ≈ linearly in t and in k²; option-for-a-fall
  premia likewise.
- **Calls-of-more:** fair spread r solves r = (n−1)·E[(X−r)⁺]; numerically r ≈ ⅔·a for the
  call-of-twice-more and ≈ 1.1·a for thrice-more; success probabilities time-invariant
  (≈ 0.40 and ≈ 0.33).

### E. Forward-Dated Operations & Options (empirical calibration)
- Calibrates to the **3% Rente, 1894–1898**: b = 0.264 centimes/day, k = 5 centimes/√day
  (see §1.5). Computes calculated-vs-observed tables for option spreads (50c, 25c, 10c
  premia at various horizons), probabilities of exercise (≈ ¾, ≈ ½, ≈ ¼ respectively for
  the 50/25/10 premia) and of profit (≈ 0.40 / 0.30 / 0.20). Discusses systematic quoting
  biases in short-dated options — an early observation of an implied-vol term-structure
  anomaly.

### F. Complex Operations (combination payoffs)
- Classifies double operations: forward vs. option, option vs. option, 1×1 and 1×2 ratios.
  Works through covered call sales (forward + short option), synthetic puts (short forward +
  long call), short strangle/ratio structures (forward vs. pair of short options), bull call
  spreads (long big-premium / short small-premium), ratio call spreads (1×2), each with a
  payoff diagram and success probability. Finishes with a practical four-way classification
  of strategies: bets on rise, fall, large move either way, small move.

### G. Probability that a Price Be Attained in a Given Interval (path properties)
- First-passage problem set up as a nested multiple integral, then solved by the
  **reflection principle** (crediting D. André): P(touch by t) = 2·P(beyond at t) (B11).
- **First-passage-time density** (B12): mode at t* = c²/(3σ²) — for the ATM spread this is
  ≈ t/18 of the horizon; median ≈ 6× the mode; **mean = infinite** (the St. Petersburg-like
  pathology of Brownian first passage).
- Relative median epoch: an ATM-spread resale is as likely in the first fifth of the
  contract's life as in the remaining four fifths; a 2a spread splits at ≈ 0.4t.
- **Method of images** (B13): the price distribution at t *conditional on never touching c*
  is the free Gaussian minus its mirror image reflected at c — the absorbed-Brownian density
  used today for barrier options.
- **Effective expectation**: value of a "buy, take profit at +c, else liquidate at t"
  strategy — an expected-value analysis of a stop-profit rule, decomposed into resale
  expectation cP plus the truncated-distribution remainder. He tabulates the full risk
  profile of the strategy (probability of resale, of profit without resale, average loss,
  most probable and median resale times).

### H. Closing
- The comparisons with data are offered "not to verify the formulae … but to demonstrate
  only that the market, unwittingly, obeys a law which governs it: the Law of Probability."

---

## 1.4 Key Equations (labeled, Bachelier form + modern form)

Notation bridge used throughout: Bachelier's coefficient of instability k relates to the
modern **normal (Bachelier) volatility** σ_N of arithmetic Brownian motion
S_t = F₀ + σ_N·W_t via

    σ_N = k·√(2π)      ⇔      k = σ_N / √(2π) ≈ 0.3989·σ_N

with x = S_t − F₀ the deviation from the true (forward) price. Time in his units is days.

---

**(B1) Fair-game / martingale principle**

    E[ speculator's gain ] = 0        (relative to true prices)

Modern reading: the forward price is a martingale; pricing = expectation under a measure in
which the forward is driftless (≈ the forward measure). Holds for stopped/complex strategies
as stated by Bachelier — an informal optional-stopping theorem.

---

**(B2) Chapman–Kolmogorov consistency equation**

    p(z, t₁+t₂) = ∫ p(x, t₁) · p(z−x, t₂) dx      (integral over all x)

The transition densities of the process must be self-consistent under convolution. The
Gaussian family is the solution he exhibits.

---

**(B3) The Gaussian transition density (the "law of the market")**

    Bachelier:   p(x, t) = 1/(2π·k·√t) · exp( −x² / (4π·k²·t) )
    Modern:      X_t ~ N(0, σ_N²·t),  σ_N² = 2π·k²

    density  p(x,t) = 1/(σ_N√(2πt)) · exp( −x² / (2σ_N²t) )

Price deviations from the forward are normal, mean zero, standard deviation σ_N√t.

---

**(B4) √t scaling of dispersion (median spread / probable error)**

    α = 1.688·k·√t  =  0.6745·σ_N·√t        with  P(|X_t| ≤ α) = ½

Any fixed-probability interval, and any fixed-multiple-of-a spread, scales as √t.

---

**(B5) Heat equation for the probability field ("radiation of probability")**

    c² · ∂P/∂t − ∂²P/∂x² = 0        (P = tail probability;  c constant)

Modern: the Fokker–Planck / Kolmogorov forward equation of driftless Brownian motion,
∂p/∂t = (σ_N²/2)·∂²p/∂x². Bachelier derives it twice: from discrete probability exchange
between neighboring prices, and from a continuous small-move argument. Direct ancestor of
the Black–Scholes PDE (which is a heat equation after a change of variables).

---

**(B6) Option-pricing integral equation (normal-model call pricing)**

Setup: h = premium (fixed by convention); m + h = true spread (transaction level above the
forward); m = foot of the option relative to the forward (≈ strike − forward). Fair game for
the option buyer ⇒

    h + m·∫ₘ^∞ p dx = ∫ₘ^∞ x·p dx

Modern equivalent — undiscounted Bachelier call formula on strike K = F + m:

    C = E[(X_t − m)⁺] = (−m)·Φ(−m/(σ_N√t)) + σ_N√t · φ(m/(σ_N√t))

where Φ, φ are the standard normal CDF/PDF. (Bachelier's h is C net of the intrinsic
positioning of the prime contract; the two formulations are algebraically identical.)

---

**(B7) Density from strike curvature (Breeden–Litzenberger precursor)**

    dh/dm = −∫ₘ^∞ p dx = −P(X_t > m)          d²h/dm² = p(m)

First derivative of option value in strike space = (minus) the exercise probability
(digital); second derivative = the probability density. The 1978 Breeden–Litzenberger
result, and the reason implied densities can be read off an option chain.

---

**(B8) Value of the simple (at-the-money) option**

    a = ∫₀^∞ x·p dx = k·√t          Modern:  C_ATM = σ_N·√(t/2π) ≈ 0.3989·σ_N·√t

**"The value of a simple option must be proportional to the square root of the elapsed
time."** The single most quoted result of the thesis. ATM straddle = 2a ≈ 0.7979·σ_N√t —
the trader's "0.8·σ·√t" rule.

---

**(B9) Time-invariant success probabilities**

    P(ATM option buyer profits) = P(X_t > a) = 1 − Φ(1/√(2π)) ≈ 0.345   (any expiry)
    P(straddle buyer profits)   = P(|X_t| > 2a) ≈ 0.42                   (any expiry)

Because both the breakeven (∝ √t) and the dispersion (∝ √t) scale identically, the
probability is a pure number. Same logic gives ≈ 0.40 for the call-of-twice-more and
≈ 0.33 for thrice-more.

---

**(B10) Approximate law of option spreads**

    h·(m + h) ≈ a² = k²·t        (premium × spread ≈ constant per expiry)

Exact expansion: h = a − m/2 + m²/(2πa) − …  The product h(m+h) is maximized when the two
factors are equal (the ATM case). Practical corollaries for fixed-premium primes: quoted
spreads grow ≈ linearly in time-to-expiry and in k².

---

**(B11) Reflection principle / first-passage probability**

    P( max_{s≤t} X_s ≥ c ) = 2 · P( X_t ≥ c ) = 2·(1 − Φ( c/(σ_N√t) ))

"The probability that a price be attained at epoch t is half the probability that it be
attained in the interval up to t." Combinatorial proof via D. André's ballot-problem
argument; also proved by the elegant symmetry argument (a path at the level is equally
likely to finish either side).

---

**(B12) First-passage-time density and its pathologies**

    f(τ) dτ = c/(σ_N·√(2π)·τ^{3/2}) · exp( −c²/(2σ_N²τ) ) dτ      (Lévy distribution)

    mode:    t* = c²/(3σ_N²)     (= t/18 of horizon when c = a; = t/5 when c = 2a... structural results:
                                  ATM spread: t*/t = 1/(6π) ≈ 1/18.8; 2a spread: 2/(3π) ≈ 1/4.7)
    median:  ≈ 6.6 × mode        (T with Φ(c/(σ_N√T)) = ¾, i.e., T ≈ 2.20·c²/σ_N²)
    mean:    infinite

Also the *relative* median: as much chance of touching the ATM spread in the first ≈ 1/5 of
the horizon as in the remaining ≈ 4/5.

---

**(B13) Method of images — density conditional on a barrier never touched**

    p_abs(x, t) = 1/(σ_N√(2πt)) · [ exp(−x²/(2σ_N²t)) − exp(−(2c−x)²/(2σ_N²t)) ]

(Bachelier writes the image term with (c−x) under his 4πk²t convention; in modern form the
image charge sits at the reflection 2c−x.) The absorbed-Brownian density: subtract the
mirror image of the free density reflected at the barrier c. Foundation of all closed-form
barrier-option and stopped-process results.

---

**(B14) Carry / true-price adjustment**

    b = (coupon accrual over n days − contango C) / n        true price (m days) = quoted + m·b

The deterministic drift stripped out before applying the martingale axiom. Buyer's
mathematical advantage over n days: (a + n·b)/(2a + n·b) — "almost equal to its
probability" of profit.

---

## 1.5 Numerical Results & Empirical Calibration (3% Rente, 1894–1898)

Values verified against the source PDF (the translation's tables use old-style figures that
don't survive text extraction; pages were re-read as images where it mattered).

**Calibrated coefficients** (time in days, prices in centimes):

    b = 0.264 centimes/day        (net carry drift)
    k = 5 centimes/√day           (coefficient of instability ⇒ σ_N = 5√(2π) ≈ 12.5 c/√day)

**ATM option value a = 5√t:**

| Horizon | a (centimes) |
|---|---|
| 10 days | 16.13 |
| 20 days | 22.36 |
| 30 days | 27.38 |
| 45 days | 33.54 |

Trading-day adjustment: 365 calendar / 307 trading days ⇒ for a single trading day use
t = 365/307, giving a₁ = 5.45 and b₁ = (365/307)·b = 0.313.

**Median spread checks:** one month: α = ±46c predicted; observed over 60 months, the move
stayed inside on 33 occasions vs. 27 outside. One day: α = ±9c; observed 815 of 1,452 days
inside. (Both consistent with the coin-flip null of ½.)

**Directional probabilities (long side, including carry):** forward purchase over a month
(nb = 7.91, a = 27.38): P(gain) = 0.55. Cash purchase, 30 days: 0.64; one year (nb = 96,
a = 95.5): 0.89 — "a cash purchase of a Rente yields a profit nine times out of ten after
one year." (Positive drift from carry, not from violated martingale pricing.)

**Option frequencies (structure):** options at 50c / 25c / 10c premium are exercised roughly
¾ / ½ / ¼ of the time and profit for the buyer roughly 0.40 / 0.30 / 0.20 of the time,
approximately independent of horizon — matching the time-invariance results (B9). Bachelier
notes the market persistently quoted short-dated spreads too wide, then over-corrected in
1898 — an early implied-vol mispricing observation.

---

## 1.6 Modern Connections (mapped to our work: fund exposures, equity & options)

**The Bachelier (normal) model is not just history.** It is the quoting standard for
swaptions/rate options (normal vols, esp. post-2015 low-rate era) and the natural model for
*spread* options and any underlying that can go negative (famously, WTI futures April 2020,
when CME switched to Bachelier). For short-dated equity options near the money, Bachelier
and Black–Scholes prices converge, with the vol translation **σ_N ≈ S·σ_LN** at the money.

**ATM approximations we use daily descend from B8:**

    C_ATM ≈ 0.3989·σ_N·√t          Straddle_ATM ≈ 0.7979·σ_N·√t   ("0.8 σ √t")

In BS terms the same rule is Straddle ≈ 0.8·S·σ_LN·√t. Useful for quick exposure sanity
checks on option books.

**Martingale pricing under the forward measure.** Bachelier's "price everything relative to
the true price with zero drift" is operationally the modern practice of modeling the forward
as driftless and taking expectations — his fair-game axiom is risk-neutral valuation minus
the hedging argument (see Limitations).

**Implied densities (B7).** d²C/dK² = risk-neutral density is exactly how we'd extract a
market-implied distribution from a listed option chain to characterize a fund's implicit
distributional bet. Bachelier had the identity; Breeden–Litzenberger (1978) made it a tool.

**First-passage results (B11–B13) are exposure-monitoring tools:**
- P(touch barrier by T) = 2·P(finish beyond) — instant stop-loss / knock-out touch
  probabilities from a plain normal CDF.
- The Lévy first-passage density's *infinite mean* is a standing warning about
  expected-time-to-target reasoning in trade planning.
- The image-method density is the closed-form backbone for barrier option Greeks and for
  P&L distributions of stop-managed positions (his "effective expectation" section is
  literally an expected-P&L analysis of a take-profit rule).

**Payoff/structure taxonomy.** His complex-operations chapter is a catalog of covered
calls, synthetic puts, bull spreads, ratio spreads, and short strangles, each with payoff
diagram and success probability — the same decomposition we'd use to bucket a fund's
option overlay by directionality and convexity (his four classes: rise / fall / large move /
small move ≈ delta long / delta short / long gamma / short gamma).

**PDE lineage.** Radiation of probability (B5) → Kolmogorov equations → Black–Scholes PDE.
Any finite-difference pricer we build sits on this equation.

**Statistical lineage.** Random walk of prices → Working, Kendall, Osborne, Samuelson →
efficient-market hypothesis (Fama). Bachelier's "the market believes neither in a rise nor a
fall" is the EMH's opening sentence, sixty-five years early.

---

## 1.7 Limitations & Historical Caveats

1. **Additive, not multiplicative.** Arithmetic Brownian motion admits negative prices and
   makes volatility a currency amount, not a percentage — fine for a bond oscillating near
   100 over weeks, wrong for equities over years. Samuelson's geometric Brownian motion
   (1965) fixes this; Black–Scholes–Merton (1973) builds on it. When we implement, we'll
   want both normal and lognormal machinery and the σ_N ↔ σ_LN translation.
2. **Expectation pricing, not replication.** Bachelier prices by the fair-game axiom, not by
   dynamic hedging. There is no self-financing portfolio, no Δ-hedge, no risk-free rate
   argument; discounting is absent (acceptable at 1900 French rates and monthly horizons,
   not in general). The economic *justification* of the price (no-arbitrage replication) is
   the genuinely new content of 1973.
3. **Constant volatility, Gaussian tails.** No vol clustering, no skew/smile, no jumps, no
   fat tails (Mandelbrot 1963 begins that critique). His own calculated-vs-observed spread
   tables already hint at term-structure misfit.
4. **Zero drift beyond carry.** Risk premia are assumed away by the fair-game axiom rather
   than derived; his own 0.55/0.64/0.89 long-side probabilities all come from carry (b), not
   from any modeled equity-style premium.
5. **Market microstructure of 1900 Paris.** The prime option (fixed premium, negotiated
   spread, abandonment at declaration) is not a modern listed option; care needed when
   translating his h/m variables into (premium, strike) — the mapping is given in B6.
6. **Rigor.** Several steps (interchange of limits, the continuum limit, uniqueness of the
   Gaussian solution to B2 — non-Gaussian stable laws also solve it, foreshadowing Lévy)
   are heuristic by modern standards; Wiener (1923) and Kolmogorov (1931/33) supplied the
   rigor. Two small numerical slips in the original are flagged by the translator (the
   most-probable-price constants, pp. 44–45).

---

## 1.8 Glossary (1900 Paris Bourse → modern)

| Bachelier / French | Modern equivalent |
|---|---|
| Opération à terme | Forward-dated trade |
| Opération ferme / forward contract | Forward (monthly settlement) |
| Liquidation day | Monthly expiry/settlement date |
| Report / contango | Financing charge to roll a long forward |
| Déport / backwardation | Negative contango (roll credit to longs) |
| Rente (3%) | French perpetual government bond, 75c quarterly coupon |
| True price (cours vrai) | Carry-adjusted price ≈ forward price |
| Prime (option à la hausse) | Call option, fixed premium h, negotiated level |
| Foot of the option (pied de la prime) | Transaction price − premium ≈ strike |
| Declaration of options (réponse des primes) | Exercise/abandon decision date |
| Écart (spread) | Distance of option transaction level above forward |
| Simple option (prime simple) | ATM option: premium = spread; value a = k√t |
| Put-and-call / stellage (double prime) | Straddle |
| Call-of-more (option du double/triple) | Forward + (n−1) embedded calls (ratio structure) |
| Coefficient of instability k | Normal volatility: σ_N = k√(2π) |
| Mathematical expectation | Expected value of P&L |
| Radiation of probability | Diffusion / Kolmogorov forward equation |

---

## Notes on the Source File

- Source: `theory_of_speculation_bachelier.pdf` (D. May translation of Annales ENS 1900).
- The translation's numerals are typeset in a font that defeats text extraction: most
  numbers in the raw text layer appear blank. Key constants in §1.5 were recovered by
  reading rasterized pages (27–28) directly; all other numeric values quoted in this
  document are either (a) derivable from the model and independently re-derived (e.g.,
  0.345, 1.69·k√t, t/18, the ⅔·a call-of-more spread), or (b) taken from Bachelier's prose
  statements ("two chances in three," "three times out of four"). If a downstream
  calculation needs a specific table value not listed here, re-read the relevant PDF page
  as an image before relying on it.

---

*Successor candidates and cross-paper synthesis have moved to [`INDEX.md`](INDEX.md).*
