# Model Selection Guide — Assumptions, ELI5, and Competitors

> **Status:** v1.0 (2026-07-14).
> **What this is:** the decision layer. For each of the seven model families, in one standard block: **main assumptions → why each matters (significance) → the contextual math → ELI5 → where it shows up across quant finance → when to use it vs. competitors → the shortcomings that spawned its successors.** Derivations, Greeks tables, and reference-code studies stay in `option-pricing-models.md` (linked per model as “§”); cross-cutting concepts (P vs. Q, invariants, Greeks conventions) live standalone in `core-concepts.md`.
> **The organizing principle** (also `papers/INDEX.md` §3): each successor model exists because it relaxes a *named* assumption of its predecessor. Read the “shortcomings → successors” rows in sequence and you get the history of the field.

---

## Model 1 — Black-Scholes(-Merton) *(master doc §2)*

**Main assumptions.** (a) Underlying follows geometric Brownian motion: continuous paths, constant volatility σ, lognormal terminal prices. (b) Constant, known risk-free rate r. (c) No dividends (relaxed to continuous yield q in the Merton extension we implement). (d) European exercise. (e) Frictionless markets: no costs, continuous rebalancing, unlimited borrowing/shorting.

**Significance of each.**

| Assumption | What it buys mathematically | What breaks when it's false |
|---|---|---|
| GBM / constant σ | Terminal distribution is a two-parameter lognormal ⇒ a closed form exists; one σ prices every strike | The smile/skew: markets price fat tails and asymmetry that one σ cannot; vol clusters and mean-reverts |
| Continuous paths | Delta hedging works through *every* move ⇒ perfect replication ⇒ unique price, drift drops out | Gaps (earnings, macro prints) can't be rebalanced through; jump risk is unhedgeable and commands premium |
| Constant r | Discounting is e^{−rT}; one less state variable | Second-order for short-dated equity options; material for long-dated (Merton 1973 fixes with the maturity-matched bond) |
| European exercise | Value = one terminal expectation; no free boundary | American puts and dividend-spanning calls need lattices/PDEs/approximations |
| Frictionless + continuous trading | The riskless hedge is exact, so the position must earn r — the equation *is* this sentence | Discrete rebalancing leaves gamma-shaped P&L; costs make the “unique” price a band |

**Contextual math.** The hedge argument in one line: hold Δ = ∂V/∂S shares against a short option; the dW terms cancel; the remaining deterministic return must equal r; writing that down gives
$$\frac{\partial V}{\partial t} + (r-q)S\frac{\partial V}{\partial S} + \tfrac12\sigma^2S^2\frac{\partial^2 V}{\partial S^2} - rV = 0,$$
whose solution with terminal payoff max(S−K,0) is C = S e^{−qT}N(d₁) − K e^{−rT}N(d₂). Every assumption is visible in the equation: constant σ² sits on the convexity term, constant r on the drift and discount, continuity is what licensed Itô's lemma, and the absence of μ *is* the hedge.

**ELI5.** You own a lemonade-stand coupon that pays off if lemonade prices go up. Your parent owns actual lemonade. If you two team up in just the right ratio, price moves cancel out — the team's piggy bank grows the same whether lemonade booms or busts. A piggy bank with no surprises must grow exactly like the boring bank account. That one rule — “no surprises means bank-account growth” — is strict enough that there's only one fair coupon price, and amazingly it doesn't depend on whether anyone *thinks* lemonade prices will rise. Only on how *jumpy* they are.

**Broader quant finance.** BS is the field's coordinate system: implied vol (the quoting convention for every option market), the Greeks vocabulary risk systems speak, the inner engine of BAW and the Merton series, the control variate for fancier MC, and — via “equity is a call on the firm” — the seed of structural credit models. Even models built to replace it are quoted *through* it.

**When to use vs. competitors.** European vanillas, instant book pricing/greeking, benchmarks, and any time you need a number *now*: BS. It beats trees/PDEs on speed by orders of magnitude and matches them exactly in the European/GBM limit (which is our universal convergence test). Prefer competitors when their one relaxed assumption is the risk you're paid for: American exercise → binomial/FDM/BAW; smile dynamics → Heston/SABR; gaps → Merton jumps.

**Shortcomings → successors.** Constant σ → Heston (1993), SABR (2002), rough vol (2014). Continuity → Merton (1976)/Kou jumps. European-only → CRR (1979), FDM, BAW (1987). Constant r → Merton (1973) stochastic-rate form. The 1987 crash — a ~10⁻¹⁰⁰ event under Gaussian constant vol — is the empirical exhibit for why every one of these successors exists.

---

## Model 2 — Binomial / CRR lattice *(master doc §3)*

**Main assumptions.** (a) In each small step Δt the price moves to exactly two values, u·S or d·S. (b) A riskless bond exists per step. (c) Recombination (u·d = 1 in CRR) so the tree stays polynomial-sized. (d) CRR parameterization u = e^{σ√Δt} matches a target GBM vol, so assumptions (a)–(c) are a *discretization of* Model 1, not a new economy.

**Significance.** Two states + two instruments per step ⇒ every one-step payoff is replicable ⇒ pricing is forced, with the martingale probability p = (e^{(r−q)Δt} − d)/(u − d) that has nothing to do with real-world odds — the cleanest classroom for risk-neutrality there is. Recombination is what makes n steps cost O(n²) instead of O(2ⁿ). The no-arbitrage band d < e^{(r−q)Δt} < u is a hard input check (we assert it).

**Contextual math.** Backward induction with an exercise check at every node,
$$V_{i,j} = \max\big(\text{intrinsic}(S_{i,j}),\; e^{-r\Delta t}[pV_{i+1,j+1} + (1-p)V_{i+1,j}]\big),$$
is a dynamic program whose “max” is precisely what closed forms can't do — the early-exercise boundary is *discovered*, not assumed. As n → ∞ the terminal distribution converges to the lognormal and the price to BS (CRR 1979).

**ELI5.** Pretend the price can only take one stair-step up or down each minute, and you know the fair odds of each. Stand at the end (where the coupon's worth is obvious), then walk backwards one stair at a time, averaging the two futures — and at every stair ask “would I rather cash the coupon right here?” Whichever is bigger is the coupon's value on that stair. Keep walking back to today.

**Broader quant finance.** The workhorse for American-style listed equity options; the pedagogical bridge from discrete to continuous time; discrete dividends handled naturally (shift the tree at ex-div); trinomial cousin ≡ explicit FDM; Leisen-Reimer variant is the fast-convergence production choice; the exercise boundary it traces is the object BAW approximates.

**When to use vs. competitors.** American single-name equity options at full accuracy: lattice (LR, or 500–1000 CRR steps) or FDM. Vs. FDM: trees are simpler and self-gridding; FDM wins when you want the whole value surface, local-vol σ(S,t), or barriers on grid lines. Vs. BAW: the lattice is the *referee* — BAW is checked against it. Vs. MC: trees can't do path-dependence or high dimensions.

**Shortcomings → successors.** Oscillatory (“saw-tooth”) convergence → Leisen-Reimer trees, Richardson extrapolation. One diffusion factor only → Heston-style dynamics need 2-D PDEs or MC. Path-dependent payoffs → Monte Carlo. Curse of dimensionality in baskets → MC again.

---

## Model 3 — Monte Carlo *(master doc §4)*

**Main assumptions.** (a) You can *simulate* the risk-neutral dynamics — any dynamics, which is the point. (b) LLN/CLT apply: the estimate converges at SE ∝ 1/√M regardless of dimension. (c) For non-GBM dynamics, a discretization scheme whose bias you understand.

**Significance.** Dimension-independence is the franchise: lattices and PDE grids blow up beyond ~2 state variables; MC does not care. The CLT gives an *error bar with every price* — the only family with built-in honesty about its own accuracy (“a MC price without an error bar is a rumor”). The cost: √-slow convergence, hence the variance-reduction craft (antithetics, control variates) that buys 4× path-savings for free.

**Contextual math.** For GBM European payoffs no discretization is needed — sample terminal values exactly:
$$S_T = S_0\exp[(r-q-\tfrac{\sigma^2}{2})T + \sigma\sqrt{T}Z], \qquad \hat V = e^{-rT}\tfrac1M\textstyle\sum \text{payoff}(S_T^{(i)}),\; \text{SE} = \tfrac{\text{sd}}{\sqrt M}.$$
The Q-drift in that exponent is martingale pricing made operational: get it wrong and the sample-mean of discounted S_T drifts from S₀ (a test we run).

**ELI5.** Instead of solving the puzzle, play out thousands of pretend futures with fair dice, see what the coupon paid in each, and average. The more games you play, the closer the average gets to the true fair price — and the dice even tell you how close (that's the error bar). Tricks like “also play every game's mirror image” make the average settle faster without more games.

**Broader quant finance.** Exotics and path-dependence (Asians, barriers, lookbacks), multi-asset baskets, XVA, scenario revaluation, and the *validation* role: MC is the independent second opinion for every closed form (Merton series ↔ Merton MC; Heston CF ↔ Heston MC are permanent tests here).

**When to use vs. competitors.** Anything path-dependent, multi-asset, or with bespoke payoffs: MC, full stop. European GBM vanillas: never (BS is exact and 10⁴× faster) — except as a test. American exercise: only via Longstaff-Schwartz regression (Phase 4), and prefer lattices/FDM when dimensionality allows. Greeks are its weak suit — pathwise/likelihood-ratio methods or careful common-random-number bumps.

**Shortcomings → successors (refinements, mostly internal).** Slow √M convergence → variance reduction, quasi-MC (Sobol). No native early exercise → Longstaff-Schwartz (2001). Discretization bias off-GBM → exact schemes where they exist, Andersen QE for Heston. Noisy Greeks → pathwise/LRM estimators, adjoint (AAD) methods on the frontier.

---

## Model 4 — Finite Difference Methods *(master doc §5)*

**Main assumptions.** (a) The price satisfies a (parabolic) PDE — true for any Markovian diffusion model, BS being the base case. (b) A bounded grid with boundary conditions that faithfully encode the payoff's asymptotics. (c) A stable time-stepping scheme (θ-family: explicit / implicit / Crank-Nicolson).

**Significance.** The PDE view trades one expectation for a *whole field*: solve once, and value plus delta/gamma at every (S, t) fall out of the grid for free. Boundary placement is part of correctness — a domain that ignores σ√T puts the artificial walls inside the region where the option has value (exactly the reference-code bug #7; we size to ±5σ√T by construction). Scheme choice is a stability/accuracy trade: explicit is a trinomial tree in disguise with a hard Δt ceiling; implicit and CN are unconditionally stable; CN's payoff-kink oscillation is cured with Rannacher start-up steps.

**Contextual math.** In log-space x = ln S the BS PDE has constant coefficients,
$$V_t + \nu V_x + \tfrac12\sigma^2V_{xx} - rV = 0,\qquad \nu = r - q - \tfrac{\sigma^2}{2},$$
and the θ-scheme is (I − θΔt·L)V^m = (I + (1−θ)Δt·L)V^{m+1} with L tridiagonal — a banded solve per step. American exercise = clamp to intrinsic after each step (projection; PSOR for the exact LCP is Phase 4).

**ELI5.** Draw a big graph-paper sheet: price across, time down. Fill in the bottom row (expiry — you know the coupon's worth exactly there) and the side edges (where it's obviously worthless or obviously huge). Then fill the sheet upward row by row, each square a blend of its three neighbors below. When you reach the top row, today's value at *every* price is just sitting there.

**Broader quant finance.** The natural home of local volatility σ(S,t) (per-node coefficients are trivial here, painful everywhere else), barriers (put the barrier on a grid line), American/exercise features, and whole-surface risk (one solve = the entire spot ladder — which is a scenario matrix). Heston's 2-D PDE with ADI schemes is this machinery one dimension up.

**When to use vs. competitors.** Exercise features + complex payoffs in ≤2 state dimensions, local vol, barriers: FDM. Vs. trees: same physics (explicit FDM ≡ trinomial), but FDM gives the surface, flexible coefficients, and higher-order accuracy (CN is O(Δt²)). Vs. MC: FDM wins in low dimensions, loses hopelessly in high ones. Vs. closed forms: only when no closed form exists — and always converge-test against one in the limit where it does.

**Shortcomings → successors.** Curse of dimensionality (≥3 states) → MC. CN kink oscillation → Rannacher. American LCP done properly → PSOR/penalty methods (Phase 4). Model risk is inherited, not fixed: FDM solves *whatever PDE you give it* — garbage dynamics in, beautifully-converged garbage out.

---

## Model 5 — Analytical American Approximations: BAW & Bjerksund-Stensland *(master doc §6)*

**Main assumptions.** All of Black-Scholes, *plus* an approximation about the early-exercise premium: BAW (1987) assumes the premium approximately satisfies a simpler ODE (dropping a slowly-varying time term), collapsing the free boundary to a one-dimensional root-find for the critical price S\*; Bjerksund-Stensland assumes a *specific exercise policy* (flat boundary in 1993; two-step in 2002) and prices it exactly — yielding a closed-form **lower bound**.

**Significance.** American option = European option + early-exercise premium; the premium is governed by an unknown boundary that lattices find at real cost. BAW's quadratic trick buys near-tree accuracy at ~closed-form speed — the difference between revaluing a full book of American equity options node-by-node and calling a formula. Two structural facts do heavy lifting: q ≤ min(r, 0) ⇒ American call = European call *exactly* (never exercise early absent effective dividends and with non-negative rates — Merton 1973 Th. 2; the older "b ≥ r" form is wrong for r < 0, ERRATA ME-08/ME-26); and American *puts* essentially always carry premium (r > 0 makes receiving K early valuable), so this family matters most for puts and dividend-payer calls.

**Contextual math.** BAW: for S < S\*, C_Am = C_Eu + A₂(S/S\*)^{q₂}, with q₂ from the quadratic q² + (N−1)q − M/K(T) = 0 (N = 2b/σ², M = 2r/σ², K(T) = 1 − e^{−rT}) and S\* pinned by value-matching S\* − K = C_Eu(S\*) + A₂ — which simultaneously enforces smooth pasting. The Newton iteration for S\* is where the reference gist hid its PDF-vs-CDF slope bug (#11); ours uses the correct φ(d₁) slope.

**ELI5.** An American coupon is a European coupon plus a “quit early” button. Figuring out exactly when to press the button is the expensive part. These formulas say: the button's value follows a much simpler pattern (a power curve), so instead of mapping the whole decision, just find the *one* price where pressing beats waiting — a single knob to tune — and the rest is a formula.

**Broader quant finance.** Book-level revaluation of American-style listed options where speed matters (market-making, EOD risk); the standard “fast path” with a lattice as referee; the smooth-pasting condition it exploits is the same free-boundary machinery behind real options, prepayment models, and optimal stopping generally.

**When to use vs. competitors.** Whole books of American equity options, speed-critical: BAW/BjS, spot-checked against a 1000-step lattice (our standing test). Full accuracy on a single position, long-dated deep-ITM, or discrete dividends: lattice/FDM (BAW's K(T)→1 approximation weakens exactly there). BjS is non-iterative (no root-find) and a guaranteed lower bound — attractive properties for production fast paths.

**Shortcomings → successors.** BAW degrades long-dated → Bjerksund-Stensland 2002 two-step boundary; both approximate → Leisen-Reimer lattices and PSOR-FDM as truth; MC-side American pricing → Longstaff-Schwartz. In this library BjS ships as the 1993 flat-boundary variant validated numerically against CRR, with the 2002 upgrade queued pending a line-by-line primary-source check.

---

## Model 6 — Stochastic Volatility: Heston *(master doc §7 · paper: `papers/1993-heston-...md` · family: `stochastic-volatility-models.md`)*

**Main assumptions.** (a) Variance v_t is itself a stochastic process — CIR/square-root: mean-reverting to θ at speed κ, vol-of-vol ξ scaled by √v. (b) The variance shock is correlated ρ with the asset shock. (c) A vol risk premium exists but folds into risk-neutral (κ\*, θ\*) — options never identify λ. (d) Still: continuous paths, constant r.

**Significance.** Each assumption owns a visible surface feature — the reason the parameters are interpretable: **ρ owns skew** (ρ < 0: crashes happen in high-vol regimes ⇒ fat left tail ⇒ the equity skew, endogenously); **ξ owns smile curvature** (symmetric fat tails); **κ owns the term-structure decay**, θ the long-end level, v₀ the short-end level. The square-root form keeps variance non-negative and gives the affine structure that makes the characteristic function closed-form — *tractability is an assumption here, deliberately purchased*. The Feller condition 2κθ ≥ ξ² is routinely violated by calibrated equity params: fine for CF pricing, decisive for simulation-scheme choice (full truncation/QE — bug catalog #9–10 are what naive Euler does).

**Contextual math.**
$$dS = \mu S\,dt + \sqrt{v}\,S\,dW^{(1)},\qquad dv = \kappa(\theta - v)\,dt + \xi\sqrt{v}\,dW^{(2)},\qquad dW^{(1)}dW^{(2)} = \rho\,dt.$$
The price looks like BS — C = S e^{−qτ}P₁ − K e^{−rτ}P₂ — but the P's come from Fourier-inverting an exponential-affine characteristic function e^{C(τ)+D(τ)v+iφx} whose C, D solve Riccati ODEs. Hard in price space, easy in frequency space: transform, solve, invert. That *technique* outlived the model (Bates, affine jump-diffusions, rough Heston's fractional Riccati).

**ELI5.** In Black-Scholes the market's “jumpiness dial” is glued in place. Heston lets the dial wander: it drifts back toward a usual setting, wiggles more when it's already high, and — the key — it's *linked* to the price: when prices fall, the dial jumps up. That link is why crashes are wilder than rallies, and why insurance against crashes (puts) costs extra. The math trick: the messy probability has a clean “fingerprint” (like a barcode); read the barcode instead of the face.

**Broader quant finance.** The default equity-index surface model; smile-consistent Greeks including the vol-surface risk coordinates flat BS hides (∂/∂v₀, ∂/∂θ\*, ∂/∂ρ, ∂/∂ξ); the calibration standard-bearer (five parameters, milliseconds per price via the CF); the base for Bates (add jumps), double Heston (add a factor), rough Heston (add memory); and — via the κ\*,θ\* vs κ,θ wedge — the precise definition of the variance risk premium.

**When to use vs. competitors.** Equity/index vanillas and light exotics needing full-surface calibration with sane dynamics: Heston. Vs. SABR: Heston is a term-structure dynamic model with mean reversion (whole surfaces, path-dependent vol claims); SABR is a per-expiry smile quoting device with the better *within-expiry* dynamics story and instant calibration — rates/FX quote in SABR, equity desks calibrate Heston. Vs. local vol: local vol fits today perfectly with wrong dynamics; Heston has right-shaped dynamics with imperfect fit; SLV hybrids buy both. Vs. jumps: Heston's short-dated skew is too flat — if the trade lives at the short end, you need Bates or roughness.

**Shortcomings → successors.** Flat short-dated skew → Bates 1996 (jumps), rough Heston 2018 (H ≈ 0.1 makes ψ(τ) ~ τ^{H−1/2} explode correctly). One factor can't fit short & long smiles jointly → double Heston 2009. √v vol-of-vol understates crisis explosiveness → 3/2 model (and the upward VIX smile Heston gets backwards). Wrong roughness of vol paths entirely → the rough-vol program (`papers/2014-gjr-volatility-is-rough.md`).

---

## Model 7 — Jump-Diffusion: Merton (and Kou) *(master doc §8)*

**Main assumptions.** (a) On top of the diffusion, prices gap at random times: a compound Poisson process, intensity λ jumps/year. (b) Jump sizes are lognormal, ln J ~ N(μ_J, δ²) (Kou: double-exponential — asymmetric tails, barrier tractability). (c) Jump risk is *diversifiable*, so the compensated Q-drift just subtracts λk̄ — the assumption that lets a unique price survive incompleteness. (d) Diffusion vol constant between jumps.

**Significance.** Continuity was BS's most violated assumption at short horizons: a 9% earnings gap is a near-impossible event under GBM yet routine for single names. Jumps produce fat tails and an *endogenous smile* — steepest exactly at short expiries where diffusion smiles die (√T) and empirical smiles explode. And they carve out a genuinely different risk class: you cannot rebalance through a discontinuity, so short-gamma-through-events ≠ short-gamma-in-calm-markets, and jump risk commands premium. Assumption (c) is the model's philosophical load-bearing wall — priced jump risk (Bates) relaxes it.

**Contextual math.** Conditioning on the jump count k turns the price into a Poisson-weighted ladder of Black-Scholes prices with jump-adjusted inputs:
$$V = \sum_{k\ge0} \frac{e^{-\lambda' T}(\lambda'T)^k}{k!}\,V_{BS}(S,K,T,r_k,\sigma_k),\qquad \sigma_k = \sqrt{\sigma^2 + k\delta^2/T},$$
a mixture of lognormals — and a mixture of lognormals has a smile by construction: wings priced off the jump scenarios, ATM off the diffusion. (Implementation carry-forwards baked in here: recursive Poisson weights, adaptive truncation with a mass check, and *named* dual parameterizations μ_J vs. m = e^{μ_J+δ²/2} with explicit converters — bug catalog #13–14.)

**ELI5.** Most of the time the price drifts like a leaf on a stream. But occasionally — you never know when — someone throws a rock in: the leaf lurches. Options far from today's price are really bets on rocks, not on drifting, so a model with rocks charges properly for them. And there's no clever paddling that protects you *during* the splash — which is exactly why splash insurance costs extra.

**Broader quant finance.** Earnings/event pricing, overnight-gap and 0DTE tail risk, short-dated smile generation, credit-adjacent gap-to-default thinking, and the intraday “mixture” view (small diffusive noise + possible discrete repricing) that beats pure diffusion around scheduled prints. The Poisson-mixture technique itself recurs across the field.

**When to use vs. competitors.** Gap-dominated risk — earnings, macro events, deep short-dated wings: Merton/Kou. Vs. Heston: jumps own the *short-dated* smile, SV owns the *term structure* — they're complements, which is why Bates (Heston + Merton, CFs multiply) is the capstone rather than a contest. Vs. BS intraday: even uncalibrated, jump-thinking matches 0DTE smiles that no diffusion can produce. Kou over Merton when you need asymmetric tails or analytic barriers.

**Shortcomings → successors.** Constant diffusion vol between jumps → Bates (SVJ). Jumps in *price* only → SVJJ (Duffie-Pan-Singleton: variance gaps upward in crashes). Diversifiable-jump-risk assumption → equilibrium/priced-jump treatments. Calibration identifiability (wings vs. σ trade-off, the reference tutorial's suspicious σ\* ≈ 0.065) → surface-wide, vega-weighted, IV-space objectives — Phase 2's calibration module spec.

---

## Cross-model quick reference

The capability matrix and operational decision tree live in `option-pricing-models.md` §9; the SV-family-specific selection table in `stochastic-volatility-models.md` §6; the meta-rules in `core-concepts.md` §7. One sentence to rule them: **identify the feature of the surface or dynamics your trade is actually exposed to, pick the model whose parameter owns that feature, and cross-validate the implementation against an independent one before trusting either.**
