# Core Concepts — Standalone Foundations

> **Status:** v1.0 (2026-07-14).
> **Why this file exists:** several load-bearing ideas — P vs. Q measures chief among them — previously lived *inside* model-family documents even though they belong to no specific model or white paper. This is their standalone home. Model docs now summarize and link here rather than owning these topics.
> **Companions:** `option-pricing-models.md` (the 7 pricing models) · `stochastic-volatility-models.md` (SV family; §2 now points here) · `model-selection-guide.md` (per-model assumptions & competitor guide) · `papers/INDEX.md` (paper registry & concept index).

---

## Table of Contents

1. [P vs. Q: The Two Probability Measures](#p-vs-q)
2. [Risk-Neutral Valuation: Why the Drift Disappears](#risk-neutral)
3. [Martingales and the Fair Game](#martingales)
4. [Greeks: Definitions, Conventions, and Dollar Aggregation](#greeks)
5. [Model-Free No-Arbitrage Invariants](#invariants)
6. [Implied vs. Realized Volatility and the Variance Risk Premium](#vrp)
7. [Model Risk Meta-Rules](#meta-rules)

---

<a name="p-vs-q"></a>
## 1. P vs. Q: The Two Probability Measures

*(Canonical treatment — moved here 2026-07-14 from `stochastic-volatility-models.md` §2 and expanded. That section now carries a summary and a pointer.)*

There are two different probability measures in quantitative finance, and confusing them is the single most common conceptual error in the field.

**The P-measure (physical, real-world, statistical)** is the measure under which prices *actually* evolve. It is what you estimate from historical time series. Expected returns under P contain risk premia — stocks drift upward on average because investors demand compensation for bearing risk. P-measure models answer: *what will actually happen, probabilistically?*

**The Q-measure (risk-neutral, pricing)** is an artificial measure constructed so that discounted asset prices are martingales. Under Q, every asset's expected return is the risk-free rate (adjusted for carry) — not because anyone believes that, but because Q is the measure under which *no-arbitrage prices are expectations*. Q-measure models answer: *what dynamics are consistent with today's market prices?*

| | **Q-measure (risk-neutral)** | **P-measure (physical)** |
|---|---|---|
| Examples | Black-Scholes, Heston, SABR, Bates, rough Heston, local vol | ARCH, GARCH, EGARCH, HAR-RV, realized variance, RFSV forecasting |
| Fit to | Option prices / the IV surface (a cross-section, *today*) | Historical return time series (MLE, method of moments) |
| Question answered | "What vol dynamics are options markets *pricing in*?" | "What will realized vol *actually be*?" |
| Primary uses | Pricing, hedging exotics, smile-consistent Greeks, surface interpolation | Vol forecasting, VaR, position sizing, risk-premium studies |
| Time convention | Continuous-time SDEs (usually) | Discrete-time difference equations (usually) |
| Drift | Risk-free rate minus carry — *by construction* | Whatever the data says — contains risk premia |

**How you get from P to Q (the Girsanov sketch).** A change of measure re-weights the probabilities of paths without changing which paths are possible. Girsanov's theorem says: for diffusions, changing measure changes *only the drift*, not the volatility. The quantity that shifts the drift is the **market price of risk** — the excess return per unit of risk that the P-measure world demands. Under Q, that compensation is stripped out: the asset drifts at `r − q`. The crucial corollary: **volatility is the same under P and Q** (for a given diffusion model). That is why an option's price can depend on σ, which is measurable, and not on μ, which is not.

**Non-traded risk complicates the story.** When a risk factor isn't spanned by traded assets — variance itself, in stochastic-vol models — arbitrage alone doesn't pin down its Q-drift. A *market price of volatility risk* (Heston's λ) must be specified or, better, absorbed: Heston's Eq. (27) shows λ just re-parameterizes (κ, θ) into risk-neutral (κ\*, θ\*), which is what calibration to options identifies. This is the precise statement of "calibrated parameters are Q-parameters, not forecasts."

**Numeraires: Q is a family, not a single measure.** "Risk-neutral" usually means the money-market numeraire. Change the numeraire and you get sibling measures, each making a different quantity a martingale: the **forward measure** (zero-coupon bond numeraire — Bachelier's "true price" reasoning, and Merton 1973's maturity-matched bond hedge, are this measure avant la lettre), the **share measure** (asset numeraire — Heston's P₁, which *is* the call's delta), and the **annuity measure** (PV01 numeraire — under which the forward swap rate is a martingale; SABR's natural habitat). Picking the numeraire that makes your payoff simple is half of modern derivatives pricing.

**Where P and Q meet — three bridges:**

1. **The variance risk premium.** Implied variance (Q) systematically exceeds subsequently realized variance (P); the gap is a *tradeable* risk premium (see §6).
2. **Nelson (1990).** GARCH(1,1) has a continuous-time diffusion limit of exactly Heston type — the same beast sampled at two frequencies. The P-side and Q-side vol models are relatives, not strangers.
3. **Realized variance.** High-frequency data (2000s) made spot variance almost directly observable on the P-side — which is what later made the roughness measurement (H ≈ 0.1) possible, and rough models are the rare framework where *one parameter fits both sides*.

**The operating rule for a fund workflow:** *forecast with P-models, price and hedge with Q-models, and monitor the gap between them.* The exposure engine sits exactly on this seam: Greeks are computed from Q-side machinery and fed into P-side scenarios.

---

<a name="risk-neutral"></a>
## 2. Risk-Neutral Valuation: Why the Drift Disappears

Every pricing model in this library computes the same object:

$$V_0 = e^{-rT}\,\mathbb{E}^{\mathbb{Q}}[\text{payoff}]$$

Why is this legitimate? The informal version of the **Fundamental Theorem of Asset Pricing**: *no arbitrage* ⟺ *there exists a measure Q under which discounted traded prices are martingales*; and if markets are complete (every payoff replicable), that Q is *unique*, so the price is unique.

The mechanism, in Black-Scholes miniature: hold Δ shares against a short option and the stochastic terms cancel over an instant. A riskless position must earn r. Writing that requirement down produces a PDE in which the stock's drift μ *never appears* — it was annihilated by the hedge. Since the answer can't depend on μ, you may compute it in any world you like, including the fictitious one where μ = r. That fictitious world is Q. **Risk-neutral valuation is not an assumption about investors; it is a computational consequence of hedging.**

Two practical corollaries for the library: (a) every pricer takes `r` and carry `q` (or `b`), never an expected return; (b) when replication fails — jumps you can't rebalance through, unspanned volatility — Q is no longer unique, and model choice quietly becomes a choice *of measure*. That is why jump and SV model parameters are conventions to be calibrated, not constants of nature.

---

<a name="martingales"></a>
## 3. Martingales and the Fair Game

A **martingale** is a process whose expected future value, given everything known today, equals today's value: a fair game. Bachelier's 1900 axiom — "the market believes, at any given instant, in neither a rise nor a fall" — is the first statement of it in finance, and his insistence on measuring relative to the carry-adjusted "true price" is the first use of the forward measure. The modern edifice keeps his intuition and adds the *reason*: prices are martingales under Q not because markets are indifferent but because hedged positions must earn the riskless rate.

Working consequences: the tree probability p in CRR is exactly the number making the discounted stock a martingale; MC path generators must use the Q-drift `r − q − ½σ²` in log-space or prices come out biased; and any simulated discounted price process whose sample mean drifts from S₀ is a bug detector (we use it as one in the test suite).

---

<a name="greeks"></a>
## 4. Greeks: Definitions, Conventions, and Dollar Aggregation

**Definitions (raw calculus, the library's contract):**

| Greek | Definition | Reading |
|---|---|---|
| Delta (Δ) | ∂V/∂S | Hedge ratio in shares; equity-equivalent exposure per unit |
| Gamma (Γ) | ∂²V/∂S² | Convexity; how fast delta moves; the hedging-P&L engine |
| Vega (ν) | ∂V/∂σ | Sensitivity to (implied) volatility |
| Theta (Θ) | ∂V/∂t | Calendar decay — **negative** for plain long options |
| Rho (ρ) | ∂V/∂r | Rate sensitivity (under the (r, q) parameterization) |

**Convention traps, settled once for this repo:**
1. **Raw vs. display scaling.** The library returns raw calculus Greeks. Per-day theta (Θ/365), per-vol-point vega (ν/100), per-1% rho (ρ/100) are *presentation-layer* transforms. Mixing the two inside pricing code is a classic silent-error source (bug catalog #8).
2. **Theta's sign.** Θ ≡ ∂V/∂t (value falls as calendar time advances, all else fixed). Some references quote +∂V/∂T; ours never does.
3. **Which vol?** For BS-family models vega is ∂V/∂σ. For Heston, "vega" is reported as sensitivity to spot vol √v₀, with the four surface coordinates (∂/∂v₀, ∂/∂θ\*, ∂/∂ρ, ∂/∂ξ) plus ∂/∂κ\* in `PricingResult.greeks.extras` (keys `dv0, dtheta, drho, dxi, dkappa`; since the vega definitions differ, results will carry a `vega_kind` label from plan Phase 2 so mixed-model books are never summed blindly — see `docs/conventions.md`) — flat vega is a lossy summary of surface risk (Heston review §1.5b; SABR review S7 argues the vanna/volga extension).
4. **What's held fixed?** Delta depends on whether σ (or α, or σ_ATM) is held fixed as S moves — sticky-strike vs. sticky-delta. SABR's two-delta discussion (S6) is the canonical treatment; any smile-consistent Greek must name its convention.

**Dollar aggregation (the exposure engine's currency)** — full table and design notes in `option-pricing-models.md` §11: Δ$ = n·M·Δ·S aggregates 1:1 with equity notional; Γ$ per 1% = n·M·½Γ(0.01·S)²; vega$ per point = n·M·ν/100 (bucketed, shifted *proportionally* per SABR S7); Θ$ per day = n·M·Θ/365. A share of stock is the trivial case (Δ=1, all else 0) — which is why one `Position → GreekVector` abstraction covers both books.

---

<a name="invariants"></a>
## 5. Model-Free No-Arbitrage Invariants

These hold for *any* rational pricing model — they are distribution-free consequences of "more money is better than less" (Merton 1973, Part I), which makes them the perfect universal test layer: any model output or market mark violating them is a bug or an arbitrage.

1. **True lower bound:** European call C ≥ max(0, S·e^{−qT} − K·e^{−rT}). Note the *discounted* strike — "intrinsic value" as S − K is the wrong floor.
2. **Monotonicity & bounded strike-slope:** C non-increasing in K, with −e^{−rT} ≤ ∂C/∂K ≤ 0 (and −∂C/∂K·e^{rT} is a probability — the Breeden-Litzenberger precursor).
3. **Convexity in strike:** no-butterfly-arbitrage; equivalently d²C/dK² ≥ 0, the risk-neutral density.
4. **European put-call parity:** C − P = S·e^{−qT} − K·e^{−rT}. Distribution-free; fails (only inequalities survive) for American puts.
5. **No early exercise of calls without dividends:** American call = European call when carry gives no reason to exercise — gate on r > 0 and dividends, don't hard-code.
6. **Homogeneity:** F(kS, kE) = k·F(S, E) when return distributions don't depend on the price *level* — the license for moneyness-normalized surfaces, and a check that fails informatively under level-dependent vol.
7. **Monotonicity in risk:** vega ≥ 0 (more uncertainty never lowers an option's value), and value non-decreasing in r for calls.

Implemented as `dlab.diagnostics.rational_bounds_report` — run it against every model, every calibration, and (eventually) live chain snapshots from the SQL store.

---

<a name="vrp"></a>
## 6. Implied vs. Realized Volatility and the Variance Risk Premium

**Realized vol** is a P-measure *measurement*: what the underlying actually did (sum of squared returns, or better, high-frequency realized variance). **Implied vol** is a Q-measure *price*: the σ that makes a BS formula match a market quote — "the wrong number in the wrong formula to get the right price," i.e., a quoting convention for the option's price, not a forecast.

Empirically, implied variance exceeds subsequently realized variance on average — the **variance risk premium**. It is compensation for bearing vol risk (options are crash insurance; insurance costs more than its actuarial value), and it is the P/Q wedge made tradeable: systematically short implied vs. realized harvests it, at the price of catastrophic left tails. For the fund workflow it yields a standing monitor — GARCH/RFSV forecast (P) vs. VIX²-style implied (Q) — whose spread is both a regime indicator and a risk-premium gauge. Heston makes the wedge precise: time-series (κ, θ) vs. option-calibrated (κ\*, θ\*) differ by exactly the vol risk premium λ.

---

<a name="meta-rules"></a>
## 7. Model Risk Meta-Rules

Distilled from across the library; the per-model version lives in `model-selection-guide.md`.

1. **Fit is not dynamics.** A model can reprice today's surface perfectly and still hedge you wrong (local vol is the canonical case — SABR paper §2.2). A photograph is not a film.
2. **Match the model to the risk that dominates the trade** — skew exposure wants ρ; gap risk wants jumps; vol-of-vol products want 3/2 or rough dynamics.
3. **Parameter count trades against identifiability.** Heston's five are already hard to pin from one day's surface; regularize toward yesterday, fit whole surfaces, weight by vega, calibrate in IV space.
4. **Every numerical price needs an independent cross-check** — closed form vs. lattice vs. MC. Every catalogued reference-code bug would have been caught by one.
5. **Models are tools, not truth.** Each is a lens whose distortions you must know before trusting what it shows.
