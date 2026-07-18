# P-Measure vs. Q-Measure — Foundational Reference

> Standalone foundations document for the derivatives-lab project. Everything here is measure theory as it actually gets used: pricing, forecasting, risk premia, identification, and the architecture of an exposure engine that straddles both measures.
>
> **Status:** v1.1 (2026-07-15) — imported into the repo from the project library; cross-links swept to post-consolidation paths. v1.0 (2026-07-13) was promoted out of the since-retired `quant_finance_paper_reference.md` §10 (see CHANGELOG, 2026-07-13 consolidation map).
> **Role:** the canonical *deep* treatment of P vs. Q. `core-concepts.md` §1 carries the summary layer and points here; model docs point to core-concepts. One topic, one home, two depths.
> **Companions:** `core-concepts.md` §1 (summary layer) · `papers/1993-heston-closed-form-stochastic-volatility.md` (Eq. 27 is the cleanest single illustration of the wedge) · `stochastic-volatility-models.md` §4 (the ARCH/GARCH P-side bridge) · GARCH repo (the P-side machine).

---

## 0. The One-Liner

**P is for predicting, Q is for pricing, and the difference between them is the price of fear.**

Everything below is an unpacking of that sentence.

---

## 1. What P and Q Actually Are

They are not two models. They are two **probability measures** — two different assignments of likelihood to the same set of future states of the world. Every model in quantitative finance lives under one of them, and the entire field splits along this line.

### 1.1 P — the physical (real-world, statistical, objective) measure
The probabilities of what *actually happens*. The 30%-chance-of-rain number. P can only be learned the way real frequencies are learned: **longitudinally, from historical time series**. A GARCH(1,1) volatility forecast is a P-machine. An eigenportfolio mean-reversion signal is a P-claim. A VaR number is a P-quantile.

### 1.2 Q — the risk-neutral (pricing, martingale) measure
An artificial, deliberately distorted set of probabilities under which **every traded asset's expected return equals the risk-free rate** — equivalently, under which every discounted asset price is a martingale. Nobody believes Q describes reality; that is not its job. Its job is to make pricing mechanical: under Q, the fair value of any derivative is its **expected payoff, discounted at the riskless rate**:

```
Price_t = E^Q[ e^{-r(T-t)} · Payoff_T | F_t ]
```

Q is learned **cross-sectionally, from today's market quotes** — a calibration snapshot, not a time series. Heston calibrated to an option surface is a Q-machine; its starred parameters (κ*, θ*) are Q-objects.

### 1.3 The cultural split (Meucci's "P-quants vs. Q-quants")
The two measures map onto two professional tribes with different toolkits:

| | Q-quants (sell side / pricing) | P-quants (buy side / investing & risk) |
|---|---|---|
| Question | What is this worth? How do I hedge it? | What will happen? What should I hold? |
| Data direction | Cross-sectional (today's quote surface) | Longitudinal (history through time) |
| Core math | Itô calculus, PDEs, martingales, Fourier | Econometrics, statistics, time series, ML |
| Calibration target | Reproduce market prices exactly-ish | Forecast reality as well as possible |
| Truth standard | Internal consistency / no-arbitrage | Out-of-sample predictive accuracy |
| Our project | Pricing engine, Greeks, surface | GARCH repo, stat-arb, scenarios |

Our exposure engine is deliberately a bridge between the tribes — see §9.

---

## 2. Why Q Exists at All

### 2.1 Pricing is replication, not forecasting
The fair price of a derivative is **the cost of the hedge portfolio that reproduces it**. That cost does not depend on whether the stock is likely to go up. If a delta-hedged option seller is indifferent to the stock's direction, the stock's real drift μ cannot appear in the option's fair value — which is exactly why the Black-Scholes formula contains σ but not μ.

The alternative — estimate real-world probabilities, then argue about the correct risk-adjusted discount rate for each instrument — is hopeless in practice (see §8 on why drifts are nearly unestimable). Q solves this by a change of accounting: **shove all risk aversion into the probabilities themselves**, then discount everything at the one riskless rate. Distorted probabilities + easy discounting, in exchange for honest probabilities + impossible discounting. It is a spectacular trade.

### 2.2 The Fundamental Theorems of Asset Pricing (FTAP)
The rigorous foundation (Harrison-Kreps 1979, Harrison-Pliska 1981):

- **First FTAP:** the market admits *no arbitrage* ⟺ there exists at least one measure Q, equivalent to P, under which discounted asset prices are martingales.
- **Second FTAP:** that measure Q is *unique* ⟺ the market is **complete** (every payoff can be replicated by trading the primitives).

The second theorem is the hinge for everything stochastic-vol: Black-Scholes markets are complete → one Q → prices are forced. Heston markets are **incomplete** (variance is untraded, §6) → infinitely many valid Q's → the market must *choose* one, and the model must *assume* which (the λ specification). Incompleteness is not a technicality; it is where fear becomes visible.

### 2.3 Historical arc (anchors for `docs/papers/`)
- **Bachelier (1900):** priced options under what is essentially P with zero drift — measure distinction not yet conceived.
- **Black-Scholes-Merton (1973):** the replication argument makes μ vanish — Q is present but implicit.
- **Cox-Ross (1976):** risk-neutral valuation named and used as a technique.
- **Harrison-Kreps (1979), Harrison-Pliska (1981):** martingale measures formalized; the FTAP era.
- **Heston (1993), Eq. 27:** the cleanest worked example of P-dynamics vs. Q-dynamics differing by an explicit premium parameter.

---

## 3. The Machinery of the Measure Change

### 3.1 Radon-Nikodym: the exchange rate between measures
Two equivalent measures are linked state-by-state by a positive random variable, the Radon-Nikodym derivative dQ/dP. Pointwise:

```
Q-probability(state) = P-probability(state) × weight(state)
```

In asset pricing that weight is (proportional to) the **stochastic discount factor (SDF)** — marginal utility of wealth in that state. Marginal utility is high exactly where money hurts most to lose: crashes, vol spikes, recessions. Hence:

> **Q = P reweighted by fear.** Q systematically up-weights disaster states and down-weights boom states. Q-probabilities are P-probabilities viewed through the market's risk aversion.

### 3.2 Girsanov's theorem: what the reweighting does to dynamics
For diffusion models the measure change has exactly one effect: **it shifts drifts. Volatilities are untouched.** For each Brownian motion there is one number — the *market price of risk* for that shock — and the P-drift minus that premium is the Q-drift.

Two consequences worth engraving:

1. **"Where does fear live in this model?" always has the same answer:** compare each risk factor's drift under P and under Q; the difference is the premium attached to that factor. Fear never spreads mysteriously through a model — it lives entirely in drift gaps.
2. **Volatility is measure-invariant** (for continuous paths). Quadratic variation is a property of the path itself, not of the probabilities assigned to paths. This is the deep reason it is even *coherent* to compare a Q-calibrated vol parameter to P-realized vol — they are estimates of the same path property, differing only by risk premia in their dynamics' drifts. It is also why the P-vs-Q wedge concentrates in *drift-like* objects: expected returns, expected variance, jump intensities.

### 3.3 Girsanov for jumps: fear gets a second lever
For jump processes the measure change can do more than shift a drift: it can **reweight the entire jump distribution** — both the *intensity* (how often jumps arrive) and the *size distribution* (how bad they are). This is why jump fear is two-dimensional (§5.3) and why crash premia are the most dramatic premia in finance.

### 3.4 Numeraire changes: there are more measures than just P and Q
"Q" conventionally means the money-market-account numeraire. Changing numeraire changes measure again, and Heston's own solution quietly uses this: **P₂** is the in-the-money probability under standard Q, while **P₁** is the same probability under the *stock-numeraire measure* (the "share measure"). The Black-Scholes N(d₁)/N(d₂) pair is the same trick. The **T-forward measure** (discount-bond numeraire) is the standard tool once rates are stochastic — relevant to Heston §2's bond/FX extensions. File this as: *Q is a family, indexed by numeraire; all members are fear-adjusted, none is P.*

---

## 4. The Wedge, Made Concrete: The Variance Risk Premium

### 4.1 Definition and the business model
Implied volatility persistently sits above subsequently realized volatility. That gap is the **variance risk premium (VRP)** — the market's fee for bearing volatility risk. As a business:

> **Short-vol strategies sell insurance at Q prices and pay claims at P frequencies.** Premium collected is fear-inflated; losses arrive at reality's rate. The long-run average of collected-minus-paid *is* the premium.

Why does it exist? Because vol spikes arrive in exactly the states where marginal utility is high (markets crash and vol explodes together — the negative ρ of the Heston review). Being long volatility is disaster insurance; insurance trades above actuarial value; therefore λ < 0 for equities and implied > expected realized.

### 4.2 The premium is model-free; measuring it is not
The VRP is a real economic object that exists whether or not anyone has written down Heston. But when you compare an observable price to what *your model* says, the gap you see is **three things fused together**:

1. **True risk premium** — genuine compensation for genuinely unhedgeable risk;
2. **Model misspecification** — your model is missing jumps, a second factor, roughness;
3. **Estimation noise.**

The market never labels which is which. This is the central epistemic hazard of the whole enterprise, and the stat-arb version of it is mandatory doctrine for the Avellaneda-Lee work: *when your model screams "mispriced," the three suspects are (a) you found edge, (b) the market is charging a premium for a risk your model doesn't see, (c) your model is wrong.*

### 4.3 Clean measurement: keep the model out of the Q leg
Best practice makes the Q side nearly assumption-free:

```
VRP(τ) ≈ [ model-free implied variance over τ ]  −  [ P-forecast of realized variance over τ ]
```

- **Q leg:** the log-contract / VIX-style construction recovers E^Q[variance] directly from a strip of option prices across strikes, without assuming any dynamics. (Breeden-Litzenberger is the underlying identity: ∂²C/∂K² equals the Q-density — the Q side of the world is *readable off prices* to remarkable precision.)
- **P leg:** a realized-variance forecast — this is precisely the GARCH repo's job. All model assumptions now live on one clearly-labeled side of the subtraction.

Reading the premium instead through Heston's (κ*, θ*) vs. (κ, θ) gap is legitimate but inherits every Heston assumption on top.

### 4.4 Heston's Eq. (27) as the canonical worked example
Under Q the variance process is the same CIR family with:

```
κ* = κ + λ        θ* = κθ / (κ + λ)
```

With λ < 0 (equities): **κ* < κ and θ* > θ** — under Q, volatility reverts *more slowly* toward a *higher* long-run level than it really does. The market prices options as if vol spikes are bigger and more persistent than history says. That parameter distortion — a raised ceiling and a slowed decay on variance — literally *is* the fear, written in the model's own coordinates. Options identify only the starred pair; time series identifies the unstarred pair; **λ is the wedge, and neither side alone can see it.**

---

## 5. Where Fear Lives, Model by Model

The general principle first, then the tour:

> **Fear appears in derivative prices only attached to risks that cannot be hedged away.** Hedgeable risk premia are replicated out of existence; unhedgeable ones survive into prices.

### 5.1 Black-Scholes: the zero-fear degenerate case
Complete market; the only shock (spot) is perfectly delta-hedgeable; the equity premium is replicated away. The option price contains **zero fear** — which is why μ vanishes. BS is the control experiment for the whole section.

### 5.2 Heston: two premia, one visible
- **Equity premium** (shifts spot drift μ → r): the biggest fear in the economy, and *invisible* in option prices, because delta-hedging removes spot risk from the seller's book.
- **Volatility premium λ**: variance is untraded (§6), vol risk is unhedgeable within the model's primitives, so this premium **survives into prices** via κ*, θ* (§4.4). One incomplete dimension → one visible fear.

### 5.3 Merton / Bates: jump fear, two-dimensional
Jumps cannot be delta-hedged — the move completes before any rebalance. So jump fear survives, and via §3.3 it distorts *two* objects: under Q the jump **intensity is inflated** (crashes priced as more frequent than they occur) and the **size distribution is shifted more negative** (crashes priced as bigger than they are). Empirically the distortion is enormous — risk-neutral crash frequencies implied by index puts exceed historical frequencies by multiples. Post-1987 "crash-o-phobia" in the index put wing is jump fear made visible. In Bates, fear therefore lives in three places at once: the invisible equity premium, the (κ*, θ*) distortion, and the inflated jump intensity/severity.

### 5.4 Bergomi / forward-variance models
Calibrated directly to Q-objects — the forward variance curve read off variance swaps or the surface. Fear is not a parameter; it is **baked into the input curve itself**: the forward variance curve sits above any honest P-forecast maturity-by-maturity, and that gap *is* the term structure of the VRP, handed to the model as data.

### 5.5 SABR
A pure Q-interpolator: (α, β, ρ, ν) are risk-neutral parameters fit to a smile slice. Nobody estimates SABR under P. Fear is present in every fitted slice but never separated out — the model has no ambition to decompose it.

### 5.6 Rates and credit (for completeness)
- **Rates:** fear = the **term premium**; the Q-drift of the short rate is distorted so that long bonds yield more than the pure-expectations path.
- **Credit:** the most dramatic example in finance — Q default intensities backed out of CDS spreads run roughly **2×–10× historical default frequencies**. Most of a credit spread is not expected loss; it is fear.

### 5.7 Rough premia magnitudes (orientation, not gospel)
| Premium | Carrier instrument | Order of magnitude |
|---|---|---|
| Equity risk premium | Stocks vs. bills | ~3–6%/yr, estimated with huge error |
| Variance risk premium | Options / var swaps vs. realized | Implied vol ≈ 2–4 vol pts over realized on average (index) |
| Jump/crash premium | Deep OTM index puts | Q crash frequency multiples of P frequency |
| Term premium | Long bonds | ~0–2%/yr, time-varying, sign flips |
| Credit risk premium | CDS / corporate spreads | Q default intensity 2–10× P frequency |

---

## 6. Market Incompleteness: "Variance Isn't Traded" — Then What Is Vol Trading?

### 6.1 Asset vs. property-of-a-path
A stock is a **primitive security** — you can hold ten shares of it. Instantaneous variance, the v(t) of the model, is **a statistical property of how the price path wiggles** — there is no certificate of variance to put in a portfolio. In 1993 there was not even a liquid derivative on it.

### 6.2 Why this matters mechanically
Replication needs one traded instrument per source of randomness. Spot hedges dz₁. Nothing in the spot-plus-bond universe hedges dz₂. One unhedgeable dimension ⇒ incomplete market ⇒ (Second FTAP) infinitely many valid Q's ⇒ λ must be *assumed*, not derived. The entire §5.2 story is a corollary of this single fact.

### 6.3 What "trading vol" actually trades
**Claims whose payoffs are functions of the path's variance** — derivatives on the state variable, never the state variable itself:
- **Options** — impure vol bets bundled with spot exposure;
- **Variance swaps** (liquid from the late 1990s) — the purest claim: pays realized variance minus a strike;
- **VIX futures & options** (2004–06) — claims on an *index of Q-expected variance*: a derivative on a derivative.

### 6.4 Do these instruments complete the market?
Substantially — and Heston anticipated exactly this in the paper: use one volatility-dependent asset to pin down λ, then price all other volatility-dependent assets consistently. The variance-swap curve today effectively **publishes the market's chosen λ**. Two catches keep the original point alive:

1. **v(t) remains latent.** The VIX is a 30-day integrated Q-expectation, not the instantaneous state; v(t) is still *inferred through a model*, never read off a screen.
2. **The hedging asymmetry.** Hedging spot risk is model-light: hold shares; the hedge ratio needs no model. Hedging vol risk means offsetting one derivative with another, and **the hedge ratio between two derivatives is itself a model output.** This is why vol books carry model risk in a way delta books never do — every assumption failure in the Heston review's §6 (`papers/1993-heston-closed-form-stochastic-volatility.md`) translates directly into *hedging slippage*, not merely pricing error.

---

## 7. Identification: You Observe a Product, Never Its Factors

### 7.1 The joint-unidentifiability problem, precisely
Every option price is an integral of the payoff against the **Q-density**, and state-by-state (§3.1):

```
q(state) = p(state) × fear(state)
```

From market prices the Q-density is recoverable almost model-free (Breeden-Litzenberger: q(K) = e^{rτ} ∂²C/∂K²). **And that is where the information ends.** Prices hand you the product; a product has no unique factorization. A 10% Q-probability of a crash is equally consistent with:

- 5% real probability × fear weight 2
- 2% real probability × fear weight 5
- 10% real probability × fear weight 1 (no fear)

All three generate **identical option prices at every strike and maturity**, because every option price is built from the same q. More option data cannot break the tie. That is joint unidentifiability: *one observed object, two latent ones, infinitely many decompositions.*

**ELI5:** I tell you two numbers multiply to 12. Is it 3×4? 2×6? 12×1? You cannot know — and asking me for *more products of the same two numbers* doesn't help.

### 7.2 Breaking the tie costs you either data or assumptions
- **Route 1 — time series (data):** watch reality long enough to estimate p directly, then divide it out of q; the ratio is the fear. This is why *every* premium estimate straddles both measures, and why the GARCH-repo-plus-Heston-surface pairing is not incidental but structural.
- **Route 2 — preferences (assumptions):** assume a utility function; that pins the SDF's shape; back out what p must be. Structural asset pricing lives here. **Ross's recovery theorem** (2015) famously claimed to conjure the split from prices alone by restricting how the SDF may depend on states; the consensus critique (Borovička-Hansen-Scheinkman) is that the restrictions are strong enough to have smuggled the answer in. No free lunch: the factorization is bought with data or with assumptions, never with prices alone.

### 7.3 Why the P leg is the hard leg
The Q leg is a **cross-sectional snapshot** — thousands of quotes today, aggregated in an afternoon, tiny sampling error. The P leg is **longitudinal** and inherits three curses:

1. **Slow convergence.** Expectation-type estimates converge at 1/√T, and realized variance is violently fat-tailed — a handful of episodes (2008, Covid) dominate any sample mean, so the effective sample is far smaller than the calendar suggests.
2. **Nonstationarity.** Estimation assumes the past is a fair draw of the future; vol regimes shift underneath the estimator. Pre-2008 data mis-forecasts post-2008 variance not because the estimator failed but because the world changed.
3. **The peso problem** — uniquely poisonous here because of *where fear lives*. The premium is concentrated in disaster states, precisely the states rare or absent in sample. A short-vol P&L looks like a money machine for six quiet years; the naive P-estimate of the premium is biased **upward** exactly because the states being insured are missing from the data. Judging earthquake insurance by a decade without earthquakes.

### 7.4 Calibrated pessimism, not fatalism
"Fruitless" overstates it, and the overstatement is instructive. Among all risk premia the **variance premium is one of the most measurable**, because — unlike returns — **variance is forecastable**: vol clusters; today's vol strongly predicts next month's. A GARCH-family 21-day forecast is a legitimately decent P-estimate at that horizon. Contrast the **equity risk premium**, where a century of data barely pins the P-drift to within a few percent — *that* estimation borders on fruitless. The variance premium sits between the poles:

- The **short-horizon, business-as-usual component**: measurable, monitorable nightly, worth building.
- The **tail component** — how much of the wedge compensates the crash not yet in sample — is where unidentifiability never fully lets go.

**Synthesis in one sentence:** prices give you Q cleanly but only ever the product p × fear; time series is the tool that splits the product, and it splits the *middle* of the distribution tolerably well while leaving the *tails* — where most of the fear actually lives — stubbornly dark.

---

## 8. When to Use Which Measure

| Task | Measure | Why |
|---|---|---|
| Price a vanilla or exotic | Q | Pricing is replication; fair value is the hedge cost |
| Compute Greeks / hedge ratios | Q | Sensitivities of the pricing function |
| Mark a book | Q | Consistency with the market's own prices |
| Build/interpolate a vol surface | Q | Cross-sectional fit to quotes |
| Forecast volatility | P | A claim about reality → time series (GARCH) |
| VaR / stress testing | P (scenarios) over Q (valuations) | See §9 pipeline |
| Portfolio construction | P | Expected real-world outcomes |
| Statistical arbitrage | P | Spread mean reversion is a real-frequency claim |
| Estimate a risk premium | Both | The premium *is* the P-vs-Q gap; straddling is mandatory |

**Cardinal sins (one per side):**
- **Q-sin:** reading Q-probabilities as forecasts. A Q-implied 10% crash probability is real probability × fear, jointly unidentifiable from prices alone (§7.1).
- **P-sin:** pricing directly off a P-forecast. Converting a forecast into a fair price requires a risk-premium assumption — smuggling Q back in — and ignores the replication logic that actually disciplines prices.

**Assumption inventories:**
- **Q's load-bearing assumptions:** no arbitrage (safe), and — for *uniqueness* — completeness and frictionlessness (false in SV markets; hence assumed λ, hence model risk in every vol hedge ratio). Calibration is a decaying snapshot: always freshly wrong by tomorrow.
- **P's load-bearing assumptions:** stationarity (regimes shift), adequate sample (1/√T + fat tails say no for tails), and representativeness of history for the future (the peso problem's direct target).

---

## 9. The Exposure Engine: Q-Sensitivities × P-Scenarios

This is the project's architectural seam, stated precisely.

### 9.1 Q-sensitivities are the Greeks
Partial derivatives of book value with respect to each risk factor, computed from the pricing model: delta, gamma, theta — and in Heston not one vega but **four**: ∂V/∂v₀ (short vol), ∂V/∂θ* (long vol), ∂V/∂ρ (skew), ∂V/∂σ (smile convexity). A Greek is a purely **conditional** statement — *if* spot −5% and vol +10 pts, the book moves by X. It carries no probability, and Q's probabilities would be the wrong ones anyway (fear-inflated frequencies).

### 9.2 P-scenarios are the probability side
The shocks actually fed into those sensitivities, drawn from the real world: historical stress episodes (2008, Covid, Volmageddon 2018), GARCH-forecast vol paths, Monte Carlo under estimated P-dynamics with fat tails and the empirical spot-vol correlation.

### 9.3 The pipeline
**Q builds the payoff function; P supplies the distribution of inputs.**

```
Heston engine (Q):   book Greeks — e.g., −$2mm/vol-pt, −$50k gamma
P-scenario service:  "spot −5%, vol +12" ~ twice a decade
        ⇒ push shock through sensitivities ⇒ P&L with a real-world frequency attached
```

VaR is precisely this composition: **the quantile of a P-distribution of shocks pushed through Q-derived valuations.** Each measure does the one job the other cannot: P cannot produce fair, hedge-consistent marks; Q cannot produce honest frequencies.

### 9.4 Design consequences for our build (flagged for DESIGN.md)

*(Status 2026-07-15: DESIGN.md has since been approved and Phase 1 shipped. Item 1 is reflected in the package layout — `dlab.models`/`dlab.vol` are the Q side, `dlab.statarb` the P side, meeting only in the Phase-3 exposure engine. Items 2–4 remain open ROADMAP candidates for Phases 2–3, item 2 touching the SQL schema. **2026-07-16:** `dlab.measures` ships this document's quantitative bridges — the Breeden-Litzenberger Q-density (§7.1), lognormal P-density and the q/p fear ratio with SDF (§3.1), the model-free implied-variance leg and `variance_risk_premium` (§4.3) — the computational core of the item-2 VRP monitor — and the Eq.-27 (κ, θ, λ) ↔ (κ\*, θ\*) transforms (§4.4).)*
1. **Architectural separation:** pricing/Greeks service (Q) and scenario/forecast service (P) as distinct components with a clean interface — first-order design decision, not an implementation detail.
2. **VRP monitor as a product:** nightly job computing model-free implied variance (from the stored surface) minus GARCH-forecast variance, per maturity, persisted to SQL. Output: is the book *paying* fear or *collecting* it, and how much — with the §7.4 caveat attached (the tail component is an estimate conditioned on the disasters not yet in sample).
3. **Recalibration decomposition:** day-over-day Greek changes conflate *market moved* with *calibration moved*; the engine should decompose them or quiet re-fits will masquerade as real risk changes. (Cross-ref: Heston review §6.6.)
4. **Provenance labeling:** every number in the system should carry its measure. A column of vols where some are implied (Q) and some are forecast (P) is a bug factory.

---

## 10. ELI5 Corner — All the Analogies in One Place

- **Weather:** P is the forecaster — "30% chance of rain," the honest truth. Q is the umbrella-insurance salesman's price — he charges as if it were 50%, because people hate getting soaked and pay extra to feel safe. The 20-point gap isn't a lie; it's the price of fear, and he pockets it on average. Selling options is being that salesman.
- **Bookie:** racetrack odds aren't the horses' true chances — they're *prices*, set so the bookie balances both sides and profits either way. Q is the bookie's board; P is what you learn from studying the horses' past races. Where your P study disagrees with the Q board, the gap is either your edge — or your mistake.
- **Two notebooks:** notebook one records how often Timmy *actually* falls off the swing — twice a month (P). Notebook two records what kids will *pay* for a card paying dessert if Timmy falls — priced as if he falls five times a month, because dessert on a sad Timmy-fell day feels extra precious (Q). Notebook two isn't wrong; it measures worry, not falls.
- **Tilted map:** P is a map of the real mountains — some assets climb steeply. Q is the same map redrawn on a magic table tilted until *every* road looks flat — everything drifting at the riskless rate. Flat maps make one calculation (pricing) incredibly easy. Never use the flat map to plan a real hike.
- **Multiplication (identification):** two numbers multiply to 12 — you can't recover which two, and more products of the same pair won't help. Prices only ever show you the product p × fear.
- **Earthquake insurance (peso problem):** the insurer looks brilliant every year there's no earthquake. Judging the premium from quiet years alone overstates the free lunch — the states being insured are exactly the ones missing from the sample.
- **Insurance rate card (fear by model):** a Q-model is an insurer's rate card — every peril marked up over its actuarial frequency, **but only the perils the insurer can't lay off carry a markup at all.** Heston's rate card has exactly one markup line, written in the starred parameters.

---

## 11. Glossary

| Term | Meaning |
|---|---|
| Measure | An assignment of probabilities to future states |
| P / physical measure | Real-world probabilities; estimated from time series |
| Q / risk-neutral measure | Pricing probabilities; all assets drift at r; calibrated to quotes |
| Equivalent measures | Agree on which events are impossible (probability zero) |
| Radon-Nikodym derivative dQ/dP | State-by-state reweighting factor linking the measures |
| Stochastic discount factor (SDF) | Marginal-utility weighting; high in bad states; the "fear" in Q = P × fear |
| Market price of risk | Per-shock drift adjustment applied by the measure change (Girsanov) |
| Girsanov's theorem | Measure change shifts drifts, leaves diffusion coefficients untouched |
| Martingale | Process whose expected future value equals its current value |
| FTAP I / II | No arbitrage ⟺ some Q exists; completeness ⟺ Q unique |
| Complete market | Every payoff replicable from traded primitives |
| Numeraire | The asset prices are denominated in; each choice induces its own measure (money market → Q; stock → share measure, Heston's P₁; T-bond → forward measure) |
| Variance risk premium | E^Q[variance] − E^P[variance]; the fee for bearing vol risk |
| λ (Heston) | Vol risk premium parameter; the wedge between (κ,θ) and (κ*,θ*) |
| Breeden-Litzenberger | q-density = e^{rτ} ∂²C/∂K²; the Q-density is readable off prices |
| Model-free implied variance | Log-contract / VIX construction of E^Q[variance] from an option strip |
| Peso problem | Sample missing the rare disasters that the premium exists to insure |
| Ross recovery | Attempt to split p from fear using prices alone; requires strong SDF restrictions |
| Sticky-strike / sticky-delta | Competing empirical rules for how the surface moves with spot (a P-dynamics question about Q-objects) |
| P-quants / Q-quants | Buy-side forecasting culture vs. sell-side pricing culture (Meucci) |

---

## 12. Open Threads for Future Sessions

- The **measure-invariance of quadratic variation** (§3.2) deserves a worked note once we implement realized-variance estimators: it is the licence for comparing GARCH output to calibrated surfaces at all.
- **Sticky-strike vs. sticky-delta** is really a *P-question about Q-objects* (how does the Q-surface actually move under P-dynamics?) — natural bridge topic when we design hedging P&L attribution.
- The **VRP monitor** spec (§9.4.2) should be drafted alongside DESIGN.md sign-off — it touches the SQL schema (surface storage, forecast storage, per-maturity premium table).
- Candidate papers for the reference library that anchor this document: Harrison-Pliska (1981), Breeden-Litzenberger (1978), Carr-Wu "Variance Risk Premiums" (2009), Bollerslev-Tauchen-Zhou (2009), Ross (2015) + Borovička-Hansen-Scheinkman critique.
