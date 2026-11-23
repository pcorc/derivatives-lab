# SPEC_DEFINED_OUTCOME_STRUCTURES.md

**Technical Implementation Specification — Defined-Outcome Buffer/Cap Structures Engine (`dlab.structures`)**

Prepared 2026-11-22 as a self-contained handoff for an AI coding agent operating in Microsoft Visual Studio / VS Code. Source: a multi-session design-and-build conversation covering the `derivatives-lab` quant library and its application to four-leg buffer/cap defined-outcome ETF structures. The agent is expected to have the `derivatives-lab` GitHub repository available; this document does not require conversation access.

---

## 1. Project Objective

### 1.1 Problem being solved

The desk runs **buffer/cap defined-outcome ETFs**: each fund holds exactly four European cash-settled FLEX option legs on SPY (plus a small cash sleeve), all expiring on one date roughly a year out. Two recurring computational jobs exist, and today they live only as validated prototype scripts in a git-ignored `sandbox/` folder:

1. **The roll ("solve the plug")** — at each annual roll, three leg strikes are fixed by the product definition (a deep in-the-money ~1%-strike call providing synthetic equity exposure; a long put at ~100% of the reference level; a short put at ~90% of the reference, the two puts jointly forming a 10% downside buffer). The fourth leg — a **short out-of-the-money call** — has its strike solved such that the net premium of the whole package equals the options budget. The solved strike is "the plug," and the resulting ratio minus one is the fund's **cap** for the outcome period. The budget is `multiplier × reference price` per share; `(1 − multiplier)` of the reference is held back as the cash sleeve.

2. **The daily mark** — once the structure is set, revalue the four legs on any date: per-leg prices and implied vols, package value, fund NAV per reference share, aggregated Greeks (including dollarized delta/gamma/vega/theta), outcome status (remaining cap, distance to buffer), and scenario grids.

A third, analytical job rides on the first two: **cap attribution and sensitivity** — what the cap would be under different option prices (vol level, skew steepness, per-leg mark shading, rates) and under different volatility models (flat vol, skewed marks, Merton jump-diffusion, Heston stochastic volatility, lattice/PDE methods), including the clean separation of *numerical method* effects (which must be nil) from *model/smile* effects (which are the whole story).

### 1.2 Underlying financial/mathematical theory

- All four legs are **European vanillas**, so every leg's value is an integral of its payoff against the **terminal risk-neutral density** (the Q-density) of SPY at expiry. By Breeden-Litzenberger, that density is itself recoverable from a call-price strip: $q(K) = e^{rT}\,\partial^2 C/\partial K^2$. Consequence (established theory, load-bearing for this spec): *any two models calibrated to the same vanilla surface assign (nearly) the same value to the package and therefore solve (nearly) the same cap*. Model choice moves the cap only insofar as the models imply different surfaces. Local volatility (Dupire) reprices the input surface exactly by construction, so its cap is identically the cap solved off the market marks — it needs no separate engine.
- The plug solve is **one-dimensional root finding** on a strictly monotone function: the package cost is strictly increasing in the short-call strike (the call credit $C(K)$ is strictly decreasing in $K$), so the root is unique when it exists.
- The **smile/skew** must enter as a *function of strike*: the root-finder queries the short-call vol at each trial strike. Solving against a single frozen vol is a documented bias (with a downward equity skew, ATM vol overstates OTM call credit, so the solved cap is one that cannot actually be traded at zero net cost).
- Greeks follow the parent library's conventions: raw calculus, $\theta = \partial V/\partial t$ (calendar decay, negative for long options), with dollarization rules for desk reporting. Spot-bump scenarios hold each leg's IV fixed at its strike — the **sticky-strike** convention, which must be named wherever used (per the project's core-concepts doc, any smile-consistent Greek must declare its convention).

### 1.3 What the Python implementation should accomplish

Promote the three validated sandbox prototypes into a tested, importable package module `dlab.structures` inside the existing `derivatives-lab` repository, with:

- data definitions for legs, ticket terms, and set structures (both strike conventions: ratio-of-reference and dollar strikes);
- a pluggable vol-marks abstraction (flat, parametric skew, per-leg explicit marks, interpolated dealer quote ladders; adapter stub for future calibrated surfaces);
- a pluggable pricing-engine abstraction wrapping the existing `dlab.models` families;
- `solve_plug(...)` (roll) and `mark_structure(...)` (daily) with blotter-style outputs, dollar Greeks, and invariant checks;
- sensitivity tooling: cap vs vol level / skew slope / rates / budget, per-leg mark-bump Jacobian, multi-engine cap comparison;
- a reconciliation harness against a real historical ticket (acceptance target defined in §9).

### 1.4 Intended users, inputs, outputs

- **Users:** the desk lead (Python-fluent; PyCharm Scientific Mode, `#%%` cell workflow) and, later, the Phase-3 exposure engine (Flask/SQL backend) consuming the same functions programmatically.
- **Inputs:** ticket terms (reference price, multiplier, expiry/term, strike ratios or dollar strikes, contract quantity, leg sides); market data (spot, continuously-compounded rate, continuous dividend yield, per-strike implied vols or a quote ladder); valuation date.
- **Outputs:** solved plug strike and cap; per-leg blotters (price, IV, signed value in dollars); package value and fund NAV per reference share; `GreekVector` plus dollarized Greeks; outcome diagnostics (remaining cap, buffer distance); scenario P&L grids; sensitivity tables/curves; matplotlib figures (optional extra, never a core dependency).

### 1.5 Scope note (explicit)

The parent library `dlab` (v0.2.0: seven pricing-model families, implied vol, measures, diagnostics, hedge ratios; 43 passing tests) **already exists and is not to be re-implemented**. This spec documents it in §3/§5 as the foundation layer, both so the agent can verify it and so this document stands alone if the repository must be partially reconstructed (flagged as a risk in §10). The build target of this spec is the structures engine and its validation. Per the project's working agreement, merging new code into the repository requires the human's conceptual sign-off; this specification is the artifact that sign-off reviews.

---

## 2. Research and Source Material

### 2.1 Primary desk source material (proprietary; directly reviewed)

Two Excel trade tickets were read in full during the conversation. **Directly observed values** (these are real and must not be altered):

| Field | Ticket A ("XFA / FJUL" roll) | Ticket B ("WEX / FMAY" set structure) |
|---|---|---|
| Underlying / style | SPY, European cash-settled FLEX | SPY, European cash-settled FLEX |
| Trade date | 2026-07-17 | 2026-05-19 |
| Expiry | 2027-07-16 | 2027-05-21 |
| Reference price | 745.38 | 734.53 |
| Multiplier (budget fraction) | 0.9889 | 0.9889 |
| Contracts (×100 shares) | 15,997 | 206 |
| Leg 1 (BYO call, synthetic equity) | strike ratio 0.01 | strike \$7.39 (= 1.006% of ref) |
| Leg 2 (BYO put, buffer start) | strike ratio 1.00 | strike \$739.17 (= 100.63% of ref) |
| Leg 3 (SLO put, buffer end) | strike ratio 0.90 | strike \$665.25 (= 90.57% of ref) |
| Leg 4 (SLO call, the cap) | **PLUG** (to be solved) | strike \$865.49 (= 117.83% of ref) |

Ticket A quotes strikes as **ratios of reference**; Ticket B in **dollars**. Ticket B's solved cap (17.83%) is the designated reconciliation target (§9). **Not present in the tickets** (flagged missing, §7): execution-time spot, traded per-leg prices/IVs, rate and dividend assumptions used at execution, day-count and settlement conventions.

### 2.2 Repository documents (the project's own research corpus)

All in the `derivatives-lab` repo; these consolidate and extend the academic sources and are the controlling references for conventions:

- `DESIGN.md` — approved architecture (package `dlab`, Python ≥ 3.11, numpy+scipy only in core, Greeks opt-in via `greeks: bool = False`).
- `docs/core-concepts.md` — P vs Q summary, risk-neutral valuation, martingales, **Greeks conventions** (raw calculus; $\theta = \partial V/\partial t$; sticky-strike vs sticky-delta), model-free invariants, VRP, model-risk meta-rules.
- `docs/p-vs-q-measures.md` — canonical deep P-vs-Q treatment (Radon-Nikodym "q = p × fear", fear located model-by-model, identification limits, exposure-engine design consequences §9.4).
- `docs/option-pricing-models.md` — the seven model families in depth, including a 15-entry implementation bug catalog (§12) that several library guards encode.
- `docs/model-selection-guide.md` — per-model assumptions / when-to-use / shortcomings→successors.
- `docs/stochastic-volatility-models.md` — SV family; §4 covers ARCH/GARCH (the P-side vol forecasting bridge).
- `docs/statistical-arbitrage.md`, `docs/papers/` (seven reviewed papers + INDEX), `references/resources.md`.

### 2.3 Academic sources (established research)

| Source | Role in this spec |
|---|---|
| Black & Scholes (1973), *The Pricing of Options and Corporate Liabilities*, JPE 81(3); Merton (1973), *Theory of Rational Option Pricing*, Bell J. Econ. 4(1) | Leg pricing under the generalized BSM with cost-of-carry $b = r - q$; model-free rational bounds used by `dlab.diagnostics` |
| Cox, Ross & Rubinstein (1979) | CRR lattice (method check) |
| Leisen & Reimer (1996) | LR lattice with Peizer-Pratt inversion (fast convergence; method check) |
| Merton (1976) jump-diffusion | Alternative dynamics engine for cap comparison |
| Heston (1993), *A Closed-Form Solution for Options with Stochastic Volatility…*, RFS 6(2); Albrecher/Schoutens "little Heston trap" formulation | Alternative dynamics engine; Eq. 27 P↔Q parameter transforms in `dlab.measures` |
| Breeden & Litzenberger (1978) | Q-density from call strips; the theoretical basis for "calibrated models agree on European packages" |
| Demeterfi, Derman, Kamal & Zou (1999) / CBOE VIX methodology | Log-contract model-free implied variance in `dlab.measures` (supporting analytics) |
| Barone-Adesi & Whaley (1987); Bjerksund & Stensland (1993) | American approximations in the library (not needed for European FLEX legs; present for completeness) |
| Dupire (1994) local volatility | **Discussed, deliberately not implemented**: for European legs its cap equals the marks-implied cap by construction |
| Hagan et al. (2002) SABR; Gatheral-Jaisson-Rosenbaum (2014) rough vol | Phase-2 calibration targets; background only here |

**Sources discussed but not fully reviewed in the source conversation** (flag, do not treat as verified): Bjerksund-Stensland (2002) two-step boundary — queued pending a primary-source check; the 1993 variant ships validated numerically against a 1000-step CRR grid instead. CBOE VIX white paper mechanics were applied from standard knowledge, not re-read. MacKinnon critical values in the hedge-ratio module are asymptotic approximations (documented backlog).

### 2.4 Established findings vs. our interpretations

- **Established:** BSM pricing; BL density; uniqueness of the plug root given monotonicity; method-vs-model equivalence (lattice/PDE/MC converge to the same price for the same model); calibrated-surface equivalence for European payoffs; Heston Eq. 27.
- **Our interpretations / desk mechanics (confirmed by tickets):** the four-leg composition, ratio-vs-dollar strike conventions, budget identity `package cost = multiplier × reference`, cash sleeve `(1 − multiplier) × reference`.
- **Our proposals (require validation, §7):** the linear-log-moneyness mock skew; the specific mock market parameters; sticky-strike scenarios; interpreting Ticket B's 100.63% put as strikes being set off a different level than the printed reference (e.g., prior close or inception NAV) — this is an inference, not a documented fact.

---

## 3. Mathematical Framework

### 3.1 Conventions (fixed for the whole implementation)

- Time: $T$ in years, ACT/365 from valuation date to expiry (proposed; see §7 Unresolved for FLEX day-count confirmation).
- Rates: continuously compounded risk-free rate $r$; continuous dividend yield $q$; cost of carry $b = r - q$. Discount factors $e^{-rT}$, $e^{-qT}$.
- Vols: annualized decimals. Prices: per share. One contract = 100 shares. Sides: BYO (buy-to-open) $= +1$, SLO (sell-to-open) $= -1$.
- Greeks: raw calculus. $\Delta = \partial V/\partial S$, $\Gamma = \partial^2 V/\partial S^2$, vega $= \partial V/\partial \sigma$ (per unit vol, i.e., per 1.00), $\theta = \partial V/\partial t$ (so negative for long decaying options), $\rho = \partial V/\partial r$. Opt-in on every pricer via `greeks=True`; `PricingResult.greeks is None` otherwise.

### 3.2 Leg pricing — generalized Black-Scholes-Merton (foundation; implemented in `dlab.models.black_scholes`)

$$d_1 = \frac{\ln(S/K) + (b + \tfrac{1}{2}\sigma^2)T}{\sigma\sqrt{T}}, \qquad d_2 = d_1 - \sigma\sqrt{T}, \qquad b = r - q$$

$$C = S e^{-qT} N(d_1) - K e^{-rT} N(d_2), \qquad P = K e^{-rT} N(-d_2) - S e^{-qT} N(-d_1)$$

Analytic Greeks as standard; edge handling: $T \to 0$ or $\sigma \to 0$ returns discounted forward intrinsic with Heaviside delta. European put-call parity (used repeatedly as an invariant): $C - P = S e^{-qT} - K e^{-rT}$.

**Deep leg note:** at strike ratio 0.01, the call is forward intrinsic to machine precision, $C \approx S e^{-qT} - K e^{-rT}$, with vega $\approx 0$. Its value is therefore driven by the *dividend yield and discounting*, not by vol — the IV assigned to it is irrelevant, but $q$ is not.

### 3.3 The package and the plug equation

Let $S_0$ = reference price, $m$ = multiplier, and strikes $K_d = 0.01\,S_0$ (deep call), $K_a = 1.00\,S_0$ (long put), $K_b = 0.90\,S_0$ (short put), $K_c$ = short-call strike. Package cost per share as a function of the cap strike:

$$\Pi(K_c) = C(K_d) + P(K_a) - P(K_b) - C(K_c)$$

**Plug equation (the roll solve):**

$$\boxed{\;\Pi(K_{plug}) = m\,S_0\;}$$

equivalently, with $\text{fixed} = C(K_d) + P(K_a) - P(K_b)$ computed once:

$$C(K_{plug}) = \text{fixed} - m S_0 \;\equiv\; c^\* \quad (\text{the required call credit})$$

Cash sleeve: $(1 - m)\,S_0$ per share. Fund NAV per reference share at any time $= \Pi_{mark} + (1-m)S_0$; at inception, by construction, $= S_0$ (up to fees — see §7).

**Existence and uniqueness (established):** $C(K)$ is continuous and strictly decreasing in $K$ on $(0,\infty)$ with $C(K) \to S e^{-qT}$ as $K \to 0$ and $C(K) \to 0$ as $K \to \infty$. Hence a root exists iff $0 < c^\* < C(K_{lo})$ for the chosen lower bracket $K_{lo}$, and is unique. Implementation: `scipy.optimize.brentq` on $g(K) = \text{fixed} - C(K) - mS_0$ (strictly increasing), bracket $[1.01\,S_0,\; 3\,S_0]$ with pre-check and bracket expansion; `xtol` $\le 10^{-6}$ in strike units.

**Cap definition:** $\text{cap} = K_{plug}/S_0 - 1$.

### 3.4 The smile enters as a function

Mock skew used throughout the prototypes (placeholder — replace with marks/surface):

$$F = S_0\,e^{(r-q)T}, \qquad \sigma(K) = \max\!\big(\sigma_{ATM} - s \cdot \ln(K/F)\cdot \sigma_{ATM},\; \sigma_{floor}\big)$$

with prototype values $\sigma_{ATM} = 0.16$, slope $s = 0.55$, floor $0.09$ (roll file) and $\sigma_{ATM} = 0.155$ (daily-mark file). Properties: linear in log-moneyness; downward-sloping (puts over calls); evaluates to ≈17.2% at the 90% put, ≈16.3% at the 100% put, ≈15.0% near the solved plug under the roll parameters. **Critical requirement carried into the architecture:** every pricer adapter receives the vol *at the strike being priced*, and the root-finder therefore re-queries the smile at each trial $K$. (The absurd extrapated value at the 1% strike is harmless — zero vega — but implementations may clamp for cosmetics.)

### 3.5 Expiry payoff and the defined-outcome profile

Per reference share, with side $\epsilon_i \in \{+1,-1\}$ and $\phi_i = +1$ for calls, $-1$ for puts:

$$\text{nav}_T(S_T) = \sum_{i=1}^{4} \epsilon_i \max\big(\phi_i (S_T - K_i), 0\big) + (1-m)S_0$$

Piecewise structure (for $S_T > K_d$, always true in practice): participation 1:1 below $K_b$ (shifted up by the buffer width), flat loss-absorption between $K_b$ and $K_a$ (the buffer), 1:1 participation between $K_a$ and $K_c$, flat at the cap above $K_c$. Payoff slope $\in \{0, 1\}$ by region — a testable invariant. Fund return at expiry is bounded in $[\,\text{nav}_T(K_b)/S_0 - 1,\; \text{cap} + (1-m)\,]$ over the buffered region and capped above.

### 3.6 Greeks aggregation and dollarization (daily mark)

Package Greek $= \sum_i \epsilon_i \cdot g_i$ per unit. With $M = \text{contracts} \times 100$ and spot $S$:

$$\Delta\$ = \Delta \cdot S \cdot M, \qquad \Gamma\$_{1\%} = \tfrac{1}{2}\,\Gamma\,(0.01 S)^2 M, \qquad \text{vega}\$_{pt} = \frac{\text{vega}}{100} M, \qquad \Theta\$_{day} = \frac{\theta}{365} M$$

Expected signatures mid-term after a rally (sanity, not exact targets): package $\Delta < 1$ (cap drag), $\Gamma$ and vega negative on the cap side, $\theta$ positive when the short legs decay faster — the buffer/cap book is short vol above spot. At inception under the prototype parameters the package delta computed to ≈0.55 (deep call +0.99, long ATM put −0.42, short 90% put +0.24, short cap −0.30) — a parameter-dependent sanity anchor, not a constant.

### 3.7 Alternative-dynamics engines (implemented in `dlab.models`; used for cap comparison)

- **Merton (1976) series:** Poisson-weighted BSM ladder with recursive weights $w_k = w_{k-1}\lambda' T/k$, $\lambda' = \lambda m_J$, $m_J = e^{\mu_J + \delta^2/2}$, $\sigma_k = \sqrt{\sigma^2 + k\delta^2/T}$, $r_k = r - \lambda(m_J - 1) + k \ln m_J / T$; adaptive truncation to Poisson mass $\ge 1 - 10^{-12}$ (cap 400 terms). For total-variance matching in comparisons: $\sigma_{diff} = \sqrt{\max(\sigma_{ATM}^2 - \lambda(\mu_J^2 + \delta^2), \varepsilon)}$.
- **Heston (1993), trap-free CF (Albrecher/Schoutens branch):** with $\beta = \kappa - \rho\xi i u$, $d = \sqrt{\beta^2 + \xi^2(iu + u^2)}$, $g_2 = (\beta - d)/(\beta + d)$:
  $$C(u) = iu(r-q)\tau + \frac{\kappa\theta}{\xi^2}\Big[(\beta - d)\tau - 2\ln\frac{1 - g_2 e^{-d\tau}}{1 - g_2}\Big], \quad D(u) = \frac{\beta - d}{\xi^2}\,\frac{1 - e^{-d\tau}}{1 - g_2 e^{-d\tau}}$$
  $$\varphi(u) = \exp(iu\ln S + C + D v_0); \qquad P_2 = \tfrac12 + \tfrac1\pi \int_0^\infty \Re\frac{e^{-iu\ln K}\varphi(u)}{iu}du, \quad P_1 \text{ via } \frac{\varphi(u - i)}{iu\,\varphi(-i)},\ \varphi(-i) = S e^{(r-q)\tau}$$
  Call $= S e^{-q\tau}P_1 - K e^{-r\tau}P_2$; Gauss-Legendre 160 nodes on $(0, 200]$; CF cached across the strike vector. Risk-neutral (starred) parameters; Feller diagnostic $2\kappa\theta - \xi^2$ reported.
- **Lattice/PDE (method checks):** CRR and Leisen-Reimer trees (LR requires odd steps); log-space $\theta$-scheme Crank-Nicolson FDM with Rannacher start, vol-aware domain halfwidth $\max(5\sigma\sqrt{T}, |\ln(K/S)| + 3\sigma\sqrt{T})$. A trinomial tree is mathematically an explicit finite-difference scheme; the FDM engine stands in for it.
- **Implied vol inversion:** per-element Brent on $[10^{-8}, 5]$ with expanding upper bracket to 10; prices outside no-arbitrage bounds return NaN (never a garbage root).

### 3.8 Supporting measures analytics (implemented in `dlab.measures`)

Available for fund-level analysis of the structure's own chain (optional in Phase 4): BL density $q(K) = e^{rT}\partial^2 C/\partial K^2$ (uniform and non-uniform 3-point stencils; mass/mean-vs-forward diagnostics; negative density = butterfly arbitrage surfaced, not clipped); lognormal P-density; fear ratio $q/p$ with SDF $e^{-rT}q/p$ and $E^P[dQ/dP] \approx 1$ trapezoid check; model-free implied variance $\sigma^2_{MF} = \frac{2}{T}\sum_i \frac{\Delta K_i}{K_i^2} e^{rT} Q_{OTM}(K_i) - \frac{1}{T}(F/K_0 - 1)^2$ with coverage diagnostics (finite strips bias low); `variance_risk_premium` with Q/P provenance labels; Heston Eq. 27 transforms $\kappa^* = \kappa + \lambda$, $\theta^* = \kappa\theta/(\kappa + \lambda)$ (invariant $\kappa^*\theta^* = \kappa\theta$; $\lambda$ must be supplied — options cannot identify it).

### 3.9 Sensitivities (computed by re-solving, not differentiating)

All cap sensitivities are finite re-solves of the plug equation under perturbed inputs (the solve is cheap; see §6). Directions established by the prototype runs (magnitudes are parameter-dependent and recorded in §4/§9 as regression anchors, not universal constants):

- Cap **increases** in ATM vol level (richer call credit at any strike) and in rates (calls richer, puts cheaper).
- Cap **decreases** as the long 100% put's mark is shaded up (+1 vol pt ⇒ cap −1.66 pts under prototype parameters: expensive protection consumes budget); cap **increases** when the short 90% put or the short-call mark is shaded up (+1.35 / +1.47 pts: richer credits); deep-leg vol shading does nothing (zero vega).
- Cap **increases** in the multiplier $m$ (larger budget ⇒ smaller required credit $c^*$ ⇒ higher strike).

---

## 4. Figures, Charts, and Graphics

All figures in the source conversation were **generated programmatically from the prototypes under stated mock parameters** — none plot observed market data, so every one is exactly reproducible given the inputs below, and none should be read as containing market observations. The only observed numerical data in the conversation are the ticket fields tabulated in §2.1.

Shared mock market parameters unless stated otherwise: $S_0 = 745.38$, $r = 0.042$, $q = 0.0118$, $T = 1.0$, skew $(\sigma_{ATM}, s, \text{floor}) = (0.16, 0.55, 0.09)$, $m = 0.9889$, buffer legs at ratios $0.01/1.00/0.90$.

**F1 — Binomial convergence ("the sawtooth and its cure").** Semilog-y plot of $|V_{tree}(n) - V_{BS}|$ vs steps $n \in \{11, 21, \dots, 401\}$ (odd), for CRR and Leisen-Reimer, European call $S=100, K=105, T=0.5, r=0.05, q=0.01, \sigma=0.22$. Demonstrates: CRR's $O(1/n)$ oscillatory convergence vs LR's smooth, orders-of-magnitude-better accuracy (LR at 201 steps within $7\times10^{-6}$ of the closed form in the recorded run). Inputs: none beyond parameters; reproduce with `dlab.models.binomial` and `black_scholes`.

**F2 — One chain, three dynamics, IV space.** Implied-vol curves vs strike (70–130% of spot) for (a) flat BS 22%, (b) Merton ($\lambda=0.75, \mu_J=-0.10, \delta=0.25$, diffusion $\sigma=0.22$), (c) Heston ($\kappa=2, \theta=0.05, \xi=0.6, \rho=-0.7, v_0=0.22^2$); chains priced then inverted via `dlab.implied_vol`. Demonstrates: identical payoffs, legitimately different prices — flat line vs jump skew vs SV skew; ATM calls recorded at 7.1433 / 9.1557 / 6.7993 respectively under these parameters.

**F3 — Package cost vs plug strike.** $\Pi$-cost curve $\text{fixed} - C(K)$ over $K/S_0 \in [1.02, 1.5]$ with a horizontal budget line at $mS_0$; the intersection *is* the solve. Annotated with solved plug ratio and cap. Reproduce from §3.3 with the skewed marks.

**F4 — Defined-outcome payoff.** Fund return at expiry vs SPY return (both relative to reference), from §3.5 including the cash sleeve; 45° SPY line for comparison; buffer band $[-10\%, 0]$ shaded; cap level marked. Under the mock inputs the solved cap was 15.68% (see T1).

**F5 — "The mark walks down to the outcome."** Same payoff axes plus the *current* package mark across spot (sticky-strike revaluation at remaining $T$) and a point at today's spot — visualizes time value converging to the outcome profile as $\theta$ burns. Daily-mark parameters: Ticket-B strikes, valuation 2026-07-18, spot 745.38, $T \approx 0.84$, $\sigma_{ATM}=0.155$.

**F6 — Smile per engine with structure strikes marked.** IV curves (70–130% of reference) implied by: flat 16%, the skewed marks, Merton ($\lambda=0.5, \mu_J=-0.08, \delta=0.15$, $\sigma_{diff}$ variance-matched per §3.7), Heston ($\kappa=2, \theta=v_0=0.0256, \xi=0.5, \rho=-0.7$); vertical markers at the 90%/100% puts and a shaded "plug zone" (112–122%). This figure explains table T1: cap differences across engines are exactly the vol differences at the structure's strikes.

**F7 — Cap vs vol level; cap vs skew slope.** Two panels: solved cap over $\sigma_{ATM} \in [0.10, 0.25]$ (slope fixed) and over $s \in [0, 1]$ (ATM fixed), each point a full re-solve with the skewed-marks pricer. Monotone increasing in level; slope effect as computed (do not assert its sign a priori in tests — pin to regression values).

**T1 — Caps by engine (recorded run; regression anchor).** Under the shared mock parameters:

| Engine | Plug K | Cap |
|---|---|---|
| BS flat 16% (closed form) | 866.27 | 16.2182% |
| Binomial 801 steps, flat 16% (method check) | 866.20 | 16.2088% |
| FDM Crank-Nicolson, flat 16% (method check) | 866.28 | 16.2198% |
| BS + skewed marks (sticky strike) | 862.22 | 15.6756% |
| Merton jumps (λ=.5, μJ=−8%, δ=15%, variance-matched) | 862.83 | 15.7565% |
| Heston (uncalibrated textbook params) | 921.41 | 23.6158% |

Readings: rows 1–3 agree to ~1bp of cap (method ≠ model); the Heston row is *expected* to be far off because those parameters imply a different surface than the marks — it is the motivation for Phase-2 calibration, not a bug.

**T2 — Per-leg mark-bump Jacobian (recorded run; regression anchor).** Base cap 15.6756% (skewed marks); bump one leg's IV by +1 vol pt and re-solve: deep call → +0.0000%; long 100% put → 14.0154% (−1.6602); short 90% put → 17.0251% (+1.3495); short call (plug) → 17.1439% (+1.4682).

**T3 — Scenario P&L grid.** Package P&L in dollars over spot shocks $\{-10,-5,-2,0,+2,+5,+10\}\%$ × parallel vol shifts $\{-3,0,+3\}$ pts, sticky-strike, Ticket-B structure at the §F5 valuation. Reproduce by revaluation; corners read: down-spot/up-vol is where the long puts work, up-spot/up-vol is where the short cap fights the rally.

**F8 — American engines panel** (library validation context, peripheral to structures): European vs American put values and intrinsic across strikes; deviations of FDM/BAW/BjS from an 801-step lattice (recorded maxima under $S=100, T=1, r=0.06, q=0.02, \sigma=0.25$ grid: FDM 0.0045; BAW 0.0974; BjS 0.1210 with BjS ≤ lattice everywhere, honoring its lower-bound property).

**Graphics that cannot be replicated without additional data:** none of the above require external data; the *reconciliation* figure proposed in §9 (model cap vs Ticket B's actual 865.49) cannot be produced until execution-day marks are supplied.

---

## 5. Proposed Python Architecture

### 5.1 Foundation layer (exists; verify, do not rebuild)

`derivatives-lab` repo, package `dlab` v0.2.0, Python ≥ 3.11, **core dependencies numpy + scipy only** (hard constraint from the approved DESIGN.md; matplotlib/pandas must not leak into `src/dlab` core):

```
src/dlab/
├── core/            # Option, Position, Market (b = r − q, scenario_grid),
│                    # GreekVector (delta/gamma/vega/theta/rho + extras), PricingResult (greeks|None, stderr, diagnostics)
├── models/          # black_scholes, binomial (CRR+LR), monte_carlo, finite_difference,
│                    # approximations (BAW + BjS-1993), merton, heston
├── vol/implied.py   # Brent per element, no-arb guarded → NaN
├── statarb/         # hedge-ratio ladder (peripheral here)
├── measures.py      # BL density, P-density, fear ratio/SDF, MFIV, VRP, Heston Eq. 27
├── diagnostics.py   # Merton-1973 rational-bounds checker
├── api.py           # dlab.price(option, market, model=..., greeks=False) dispatcher;
│                    # American-style routing guard (_EUROPEAN_ONLY set)
└── tests/           # 43-test battery, ~5 s (must stay green)
```

Verification command (Windows note: use `python -m pytest`, not bare `pytest`, to dodge Anaconda PATH shadowing): `python -m pytest src/dlab/tests -q` → 43 passed.

### 5.2 New package: `src/dlab/structures/`

```
structures/
├── __init__.py        # re-export public API
├── definitions.py     # data layer
├── marks.py           # vol-marks abstraction
├── pricing.py         # engine adapters over dlab.models
├── roll.py            # solve_plug
├── mark.py            # mark_structure (daily)
├── sensitivity.py     # cap curves, leg-bump Jacobian, engine comparison
├── scenarios.py       # spot × vol grids (sticky-strike flag explicit)
└── io.py              # OPTIONAL, decision required (§7): ticket ingestion (Excel/SQL);
                       # if included, openpyxl/pandas live ONLY here as an optional extra
```

**definitions.py**
- `Leg` (frozen dataclass): `strike: float`, `right: Literal["call","put"]`, `side: Literal[+1,-1]`.
- `BufferCapTerms`: `reference: float`, `multiplier: float`, `expiry: date | None`, `term_years: float | None`, `deep_ratio: float = 0.01`, `buffer_start: float = 1.00`, `buffer_end: float = 0.90`, `contracts: int`, `strike_convention: Literal["ratio","dollar"]`. Helper: `fixed_legs() -> list[Leg]` in dollars.
- `SetStructure`: four `Leg`s with dollar strikes + `reference`, `multiplier`, `contracts`, `expiry` (Ticket-B shape).
- `RollResult` / `MarkResult` (dataclasses): see I/O schemas §5.4.

**marks.py** — `VolMarks` protocol: `__call__(K: float | ndarray) -> float | ndarray` (Phase-1 single-expiry; Phase-3 extends to `(K, T)`). Implementations: `FlatVol(sigma)`; `LogMoneynessSkew(atm, slope, floor, forward)` (the §3.4 form); `PerLegMarks(mapping, interpolator)` (explicit leg vols + interpolation for the moving plug strike); `QuoteLadder(strikes, call_quotes, r, q, T)` — monotone interpolation of *prices* (e.g., PCHIP on call prices, shape-preserving) enabling a fully model-free plug solve; `CalibratedSurfaceAdapter` — **stub raising NotImplementedError** with a docstring pointing at the Phase-2 calibration roadmap.

**pricing.py** — `PackagePricer` protocol: `price(K, right) -> float` per share, plus `name` and `kind: Literal["model","method-check","quotes"]`. Adapters: `BSMarksPricer(spot, r, q, T, marks)`; `LatticePricer(..., steps)`; `FDMPricer(...)`; `MertonPricer(..., lam, mu_j, delta, sigma_diff)`; `HestonPricer(..., kappa, theta, xi, rho, v0)`; `LadderPricer(QuoteLadder)`. All European. Each adapter queries `marks(K)` per strike where applicable — never caches a scalar vol.

**roll.py** — `solve_plug(terms, pricer, bracket=(1.01, 3.0), xtol=1e-6) -> RollResult`: computes `fixed` once; existence pre-check with diagnosis strings ("budget exceeds fixed-leg cost: no short call needed / cap unbounded" vs "required credit exceeds C(K_lo): budget unattainably small"); brentq; post-check budget identity $|\Pi(K_{plug}) - mS_0| \le 10^{-8} S_0$; assembles blotter (per-leg price, IV where applicable, signed dollar value on `contracts × 100`) and package `GreekVector` + dollarized dict.

**mark.py** — `mark_structure(structure, valuation_date | T, spot, r, q, marks, greeks=True) -> MarkResult`: per-leg blotter; package value/share; options NAV; cash sleeve `(1−m)·reference·contracts·100`; fund NAV per reference share; dollar Greeks per §3.6; outcome stats: `cap_remaining_vs_spot = K_cap/spot − 1`, `cap_vs_reference`, `buffer_start_distance = K_a/spot − 1`, `spot_vs_reference`.

**sensitivity.py** — `cap_curve(terms, pricer_factory, over: {"atm","slope","rate","multiplier"}, grid)`; `leg_bump_jacobian(terms, marks, bump=0.01)` (re-solve per leg, deep leg expected ≈ 0); `compare_engines(terms, pricers) -> table` with the method-check assertion available as a test helper.

### 5.3 Dependencies between modules

`definitions` ← (`marks`, `pricing`) ← (`roll`, `mark`) ← (`sensitivity`, `scenarios`) ← optional `io`/reporting. `pricing` depends on `dlab.models` + `dlab.vol`; `mark` reuses `dlab.core.result.GreekVector`. Nothing in `structures/` imports matplotlib or pandas except the optional `io`/report edges, gated behind extras (`pip install derivatives-lab[viz]`, `[io]`).

### 5.4 I/O schemas

`RollResult`: `{plug_strike, cap, required_credit, fixed_cost, budget, blotter: [LegRow], greeks: GreekVector, dollar_greeks: {delta_usd, gamma_usd_1pct, vega_usd_pt, theta_usd_day}, diagnostics: {bracket, iterations?, budget_residual, pricer_name, marks_name}}`. `LegRow`: `{strike, ratio, right, side, price, iv|None, value_usd}`. `MarkResult`: analogous plus `{package_value_share, options_nav_usd, cash_sleeve_usd, fund_nav_per_ref_share, outcome: {...§5.2}, valuation_date, T_years}`. Ticket-ingestion schema (if `io` approved): columns `symbol, exercise_style, settlement, trade_date, expiry, type, strike_or_ratio, strike_convention, qty, side, reference, multiplier` — mirrors the Excel tickets.

### 5.5 Reusable components for future projects

`VolMarks` is the seam Phase-2 calibration plugs into (a calibrated Heston/SABR surface becomes just another `VolMarks`); the dollar-Greek aggregation is a one-fund prototype of the Phase-3 exposure engine and should be written to be lifted (pure function of legs + market, no fund-specific state); `QuoteLadder` generalizes to any strike-ladder product on the desk.

---

## 6. Implementation Logic

### 6.1 Algorithm A — plug solve (roll)

*Inputs:* `BufferCapTerms`; market $(S_0$ — by default the reference, but accept a separate strike-setting level, see §7; $r, q, T)$; a `PackagePricer`.
*Steps:* (1) build fixed legs in dollars; (2) price them once → `fixed`; (3) required credit $c^* = \text{fixed} - mS_0$; (4) existence check: raise with diagnosis if $c^* \le 0$ or $c^* \ge C(K_{lo})$; (5) brentq on $g(K) = \text{fixed} - C(K) - mS_0$ over $[1.01 S_0, 3 S_0]$, expanding the upper bracket (×2, cap 10 $S_0$) if $g(hi) < 0$; (6) verify budget identity to $10^{-8} S_0$; (7) blotter + Greeks (Greeks opt-in; note bump-based Greeks for non-BS engines reuse each engine's own conventions from `dlab`).
*Edge cases:* $r \approx 0$ and very small $T$ fall through to the library's edge handling; a marks floor prevents negative vols under extreme slope inputs; `LadderPricer` must refuse extrapolation beyond the quoted strike range (raise, don't extrapolate silently).
*Stability:* $g$ monotone ⇒ brentq is safe; the only failure modes are bracketing (handled) and pathological marks (non-monotone interpolated *call prices* would imply butterfly arbitrage — run `dlab.diagnostics.rational_bounds_report` on any user-supplied quote ladder before solving and surface violations).
*Performance:* `fixed` computed once (do **not** re-price fixed legs inside the objective); brentq ≈ 20–40 pricer evaluations; all engines evaluate a single strike in ≲ milliseconds except FDM (~50–100 ms/solve at 301×200 — acceptable; offer reduced grids for Jacobian loops).
*Validation:* budget identity; uniqueness via monotonicity spot-check (evaluate $g$ at 3 points); method-check caps within tolerance (§9); reconciliation vs Ticket B (§9).

### 6.2 Algorithm B — daily mark

*Inputs:* `SetStructure`; valuation date (→ $T$ ACT/365) or $T$ directly; spot; $r, q$; `VolMarks`.
*Steps:* price four legs with per-strike vols (`greeks=True` path); signed sums; NAV assembly; dollar Greeks; outcome stats; optional expiry-payoff and current-mark curves for charting.
*Edge cases:* $T \to 0$ (mark → payoff; library intrinsic edge covers it); spot deep through the cap or buffer (values pin to parity-consistent bounds); leg with $K <$ marks' sensible domain (the deep leg) priced with any clamped vol — document that its value is carry-driven.
*Validation:* inception identity — marking the structure on its roll date with the *same* marks used to solve reproduces package value $= mS_0$ and fund NAV per reference share $= S_0$ exactly; per-leg values satisfy parity against synthesized counterparts; comparison against custodian/accountant marks on a chosen date (human-supplied; §7).

### 6.3 Algorithm C — engine comparison and the method/model separation

*Steps:* run `solve_plug` under each registered pricer; assert all `kind == "method-check"` engines (lattice, FDM at the same flat vol as the BS row) agree with BS-flat within tolerance (recorded dispersion ~1bp of cap ⇒ test at $|{\Delta cap}| < 5$ bp or $|\Delta K| < 0.5$); report model rows without assertion (differences are findings). Attach each engine's implied smile (price a chain, invert via `dlab.implied_vol`) so cap differences are attributable to wing vols (F6).
*Separation of established vs heuristic:* the agreement assertion is established math; the variance-matching recipe for Merton parameters is a heuristic for "fair" comparison, not a calibration.

### 6.4 Algorithm D — sensitivities

Loops of Algorithm A under perturbed inputs: vol level grid, slope grid, rate grid, multiplier grid, per-leg +1-vol bumps (bump applied at the leg's strike only; for the plug leg, bump the marks function on the call wing so the moving strike sees it). Performance: reuse `fixed` where the bump doesn't touch fixed legs (plug-leg and rate bumps invalidate different pieces — recompute conservatively unless profiling demands caching).

### 6.5 Optional Algorithm E — measures pipeline on the fund's own chain (Phase 4)

Given a dense call strip of marks: BL density → mass/mean/forward diagnostics; MFIV with coverage; fear ratio against a P-density whose drift/vol the user supplies (the P leg is an assumption — label provenance). Established methods throughout; the only heuristic is the user's P-side inputs.

---

## 7. Assumptions and Open Questions

### Confirmed (established in the conversation or source material)

- Four-leg composition, sides, and both strike conventions, per the two tickets (§2.1); European cash-settled FLEX on SPY; contract multiplier 100.
- Plug equation $\Pi(K_{plug}) = m S_0$; cash sleeve $(1-m)S_0$; cap $= K_{plug}/S_0 - 1$; Ticket B's realized plug 865.49 (17.83% cap) as the reconciliation target.
- The smile must be queried at the moving strike inside the solve (fixed-vol solve is biased).
- Method ≠ model: lattice/PDE/closed-form at identical vol agree (recorded ~1bp of cap); model differences are smile differences; calibrated-to-same-surface models agree on European packages (Breeden-Litzenberger); local vol's cap ≡ marks cap by construction.
- Parent library contracts: `dlab` v0.2.0, Python ≥ 3.11, numpy+scipy-only core, opt-in Greeks (`greeks=False` default, `PricingResult.greeks is None`), $\theta = \partial V/\partial t$, MC results always carry `stderr`, implied vol returns NaN outside no-arb bounds; 43-test battery green is the baseline.
- Working agreement: human conceptual sign-off before repo code generation; sandbox prototypes exist for all three algorithms and their recorded outputs (§4 T1/T2, §9) are the regression anchors.

### Proposed (reasonable design choices requiring validation)

- Linear-log-moneyness skew with floor as the *placeholder* marks object (prototype parameters $0.16/0.55/0.09$); mock market $r = 4.2\%$, $q = 1.18\%$. These produced a 15.68% cap vs Ticket B's real 17.83% — plausible neighborhood, but the gap is unexplained until real execution-day marks are used.
- ACT/365 day count; valuation off continuous dividend yield rather than discrete dividends.
- Sticky-strike convention for spot scenarios and Greeks.
- Brentq bracket $[1.01 S_0, 3 S_0]$ with doubling expansion; budget-identity tolerance $10^{-8} S_0$.
- Mertonvariance-matching recipe for engine comparison; Heston "textbook" comparison parameters.
- Interpreting Ticket B's buffer-start strike at 100.63% of the printed reference as evidence that strikes are set off a different level (prior close / inception NAV) than the ticket's reference field — **interpretation only**; the `solve_plug` API therefore accepts an optional strike-setting level distinct from the budget reference.
- Package layout §5.2, including quarantining any pandas/openpyxl into an optional `io` module.

### Unresolved (missing information that could materially change the implementation)

1. **Execution-day market data for Ticket B** (spot at fill, funding rate, dividend assumption, per-leg traded IVs or prices): required for the §9 reconciliation; without it, exact replication of the 865.49 plug is impossible and the harness must stay parameterized.
2. **Strike-setting level vs reference**: which level are the 1.00/0.90 ratios applied to, and is the budget `m × reference` or `m ×` that level?
3. **Dividend treatment on FLEX pricing at the desk**: continuous yield vs discrete dividend schedule (materially affects the deep leg, whose value is carry-driven).
4. **Fees/expenses inside $(1-m)$**: is the sleeve pure cash, or does it amortize known expenses — affects the "fund NAV per reference share = $S_0$ at inception" identity and the F4/F5 payoff offsets.
5. **Day-count and settlement conventions** for FLEX expiry/valuation (ACT/365 assumed).
6. **Marks data source and schema**: where per-strike IVs/quotes live (SQL tables? vendor feed?) and whether `io.py` should ingest the Excel ticket format directly — human decision required before building `io`.
7. **Multi-fund rollup requirements**: whether `structures` should expose aggregation hooks now or defer entirely to Phase 3.
8. Parent-library inherited open item: Bjerksund-Stensland 2002 primary-source check (does not block this module — legs are European).

Do **not** silently resolve any of these; each has a named owner decision in §10.

---

## 8. Implementation Priorities

**Phase 1 — minimal working implementation.** Deliverables: `definitions.py`, `marks.py` (`FlatVol`, `LogMoneynessSkew`, `PerLegMarks`), `pricing.py` (`BSMarksPricer` only), `roll.py`, `mark.py`, package exports; a smoke-test module. Acceptance: under the §4 shared mock parameters, `solve_plug` reproduces plug 862.22 / cap 15.6756% (skewed marks) and the T2 Jacobian numbers to 4 decimal places of cap; `mark_structure` on Ticket-B terms at the F5 valuation reproduces the prototype blotter; inception identity holds to $10^{-8}S_0$; the original 43 library tests remain green; no new hard dependencies.

**Phase 2 — mathematical and statistical validation.** Deliverables: full invariant test battery (§9 list) wired into `src/dlab/tests/test_structures.py`; existence-failure diagnostics tested; `rational_bounds_report` integration for quote ladders; the Ticket-B reconciliation harness as a parameterized test marked `skip` until §7-item-1 data is supplied, with a documented runbook for the human to fill the inputs. Acceptance: all invariants pass; coverage of edge cases enumerated in §6; CHANGELOG entry and README tree update drafted per repo convention (every substantive change gets a dated CHANGELOG entry).

**Phase 3 — extensions and optimizations.** Deliverables: remaining pricers (`LatticePricer`, `FDMPricer`, `MertonPricer`, `HestonPricer`, `LadderPricer` with PCHIP + no-arb pre-check), `sensitivity.py` (curves + Jacobian + `compare_engines` with the method-check assertion), `scenarios.py`, `CalibratedSurfaceAdapter` stub, optional `io.py` **only if §7-item-6 is decided**. Acceptance: T1 engine table reproduced to 4dp of cap; method-check rows within 5bp; Jacobian loop under 10 s wall-clock with default grids.

**Phase 4 — research replication, visualization, reporting.** Deliverables: a reporting layer (repo `examples/` or notebook, matplotlib behind a `[viz]` extra) regenerating figures F1–F7 and tables T1–T3; blotter pretty-printers; optional measures pipeline (Algorithm E) on a supplied chain. Acceptance: every §4 figure reproducible from one command each; outputs match recorded anchors where anchors exist.

---

## 9. Verification and Testing

**Unit tests and invariants (Phase 2 battery):**

1. *Budget identity:* $|\Pi(K_{plug}) - mS_0| \le 10^{-8} S_0$ for every pricer.
2. *Uniqueness/monotonicity:* $g$ increasing at three probe strikes; solving twice with permuted brackets returns the same root to `xtol`.
3. *Cap monotonicity:* cap strictly increasing in $\sigma_{ATM}$, in $r$, and in $m$ (three-point grids).
4. *Jacobian signs:* +1-vol bump → long 100% put: cap down; short 90% put: cap up; short call: cap up; deep call: $|\Delta cap| < 10^{-6}$.
5. *Payoff invariants:* expiry payoff slope $\in \{0, 1\}$ by region (finite differences on a dense grid); fund outcome bounded by buffer floor and cap + sleeve; payoff continuous.
6. *Inception identity:* marking at roll inputs returns package value $mS_0$ and NAV/ref-share $S_0$.
7. *Mark → payoff as $T \to 0$:* package mark at $T = 10^{-6}$ within $10^{-6}$ of expiry payoff at several spots.
8. *Method ≠ model:* caps from `LatticePricer(801)` and `FDMPricer` at flat vol within 5bp of BS-flat cap.
9. *Greeks sanity:* deep-leg vega $\approx 0$; package delta at inception in a broad band (0.3, 0.8) under reasonable parameters (sanity, not exact); dollarization arithmetic exact against hand values.
10. *Quote-ladder safety:* a ladder with an injected butterfly violation is refused (via `rational_bounds_report`), and extrapolation beyond quoted strikes raises.
11. *Regression anchors:* T1 caps and T2 Jacobian to 4dp of cap under the exact §4 parameters; F1 anchor $|LR(201) - BS| < 10^{-5}$ at the §4/F1 parameters; library anchors remain (Hull call 4.759422 at $S{=}42, K{=}40, r{=}0.10, \sigma{=}0.20, T{=}0.5$; MFIV $= \sigma^2$ to $5\times10^{-5}$ on a wide strip; BL mass ≈ 1 / mean ≈ forward; Heston Eq. 27 round-trip and $\kappa^*\theta^* = \kappa\theta$).

**Benchmark examples serving as validation targets:** every number in §4 T1/T2 and the §6 recorded magnitudes, all reproducible because inputs are fully stated and pricers are deterministic (no RNG in the structures path).

**Research-grade validation target:** the Ticket-B reconciliation — feed 2026-05-19 execution-day spot/rates/dividends and per-leg marks; assert the solved plug lands within a documented tolerance of 865.49, and report the residual decomposition (mid-vs-fill, skew-mark differences). **Exact replication is impossible until that data is supplied** (proprietary/not in the tickets); the test ships skipped with a runbook. Similarly, custodian-mark comparison for `mark_structure` requires human-supplied marks for a chosen date.

---

## 10. Coding Agent Handoff

**Recommended execution order:**
1. Clone the repo; create venv (Python ≥ 3.11); `pip install -e .`; run `python -m pytest src/dlab/tests -q` → must show 43 passed before any new code.
2. Read, in order: `DESIGN.md`, `docs/core-concepts.md` (§ Greeks conventions), `docs/model-selection-guide.md`, `docs/p-vs-q-measures.md` §9.4, `CHANGELOG.md` head.
3. Build Phase 1 in dependency order: `definitions` → `marks` → `pricing` (BS adapter) → `roll` → `mark` → smoke tests → hit the Phase-1 acceptance numbers.
4. Build the Phase-2 test battery; wire CHANGELOG/README drafts.
5. Phase 3 pricers and sensitivity; Phase 4 reporting.
6. Stop before merging: present the diff, test output, and the §7 decision list for human review.

**Critical dependencies:** the existing `dlab` package (editable install) and its green test suite; scipy (`brentq`, interpolation); nothing else in core. Matplotlib/pandas/openpyxl only behind extras, only outside `src/dlab` core modules.

**Major technical risks:** (a) convention mismatches — strike-setting level vs reference, day count, discrete dividends — can shift the deep leg and the solved cap by more than the model effects under study; (b) sign conventions ($\theta = \partial V/\partial t$; SLO legs negative) silently flipping in aggregation; (c) scope creep of pandas into core, violating the approved DESIGN; (d) root-find bracket failures on extreme budgets if the existence pre-check is skipped; (e) treating the uncalibrated-Heston cap divergence as a bug and "fixing" it; (f) if the repository is unavailable, reconstruction from this spec alone is possible for the structures math but NOT for the full library — halt and request the repo rather than re-deriving seven model families.

**Decisions requiring human review (map to §7):** strike-setting level semantics; dividend modeling; fee treatment in the sleeve; marks data source and whether to build `io.py`; Ticket-B reconciliation inputs; multi-fund rollup scope; final merge sign-off (mandatory per the project's working agreement — this spec is the sign-off document, not a substitute for it).

**Definition of completion:** Phases 1–2 delivered with all new tests and the original 43 green; Phase-1 acceptance numbers reproduced exactly; Phase-3 engine table and Jacobian reproduced; every §7 Unresolved item either resolved with a documented answer or explicitly carried forward in the CHANGELOG entry; reconciliation harness present (skipped-with-runbook acceptable); human sign-off recorded before merge.

---

*End of specification.*
