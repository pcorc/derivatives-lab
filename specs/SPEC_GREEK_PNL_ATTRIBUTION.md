# SPEC_GREEK_PNL_ATTRIBUTION.md — Greek Exposure & P&L Attribution Engine

**Project:** `derivatives-lab` (package `dlab`)
**Spec version:** 0.1.0 (draft for human sign-off)
**Date:** 2026-11-22
**Status:** PROPOSED. No code has been written for this spec. Per project convention, the coding agent must obtain conceptual sign-off from the project owner before generating any code that touches the repository.
**Suggested repo location:** `docs/specs/SPEC_GREEK_PNL_ATTRIBUTION.md`

**Provenance tags used throughout this document**

| Tag | Meaning |
|---|---|
| **[OBSERVED]** | Read directly from the source infographic (exact text or number as printed). |
| **[ESTABLISHED]** | Standard, textbook-level mathematics (Taylor expansion, Black-Scholes-Merton Greeks, BS PDE). Not specific to this project. |
| **[PROJECT]** | Decision or convention already recorded in the `dlab` project documents (`DESIGN.md`, `ROADMAP.md`, `option-pricing-models.md`, reference files). |
| **[INFERRED]** | Derived by us from the observed values (e.g., reverse-engineered parameters). Not stated in any source. |
| **[PROPOSED]** | A design choice made in this spec that still needs validation or sign-off. |
| **[UNRESOLVED]** | Missing information that could materially change the implementation. |

---

## 0. Scope of the Source Conversation (read this first)

The conversation that produced this spec contained exactly two inputs:

1. An infographic titled **"The Greeks Explained Through a Real Options Portfolio — Delta, Gamma, Vega & Theta"** (file `greek_attribution_template.png`, also stored in the project knowledge).
2. The instruction to convert the research into an implementation specification.

No academic paper on P&L attribution was read, discussed, or quoted in this conversation. The mathematical content beyond the infographic comes from (a) standard derivatives mathematics and (b) existing `dlab` project documents (pricing-model study notes, Heston/SABR/P-vs-Q reference files, the design doc, and the roadmap). Every place where this spec goes beyond the infographic is tagged accordingly.

The infographic's file name (`greek_attribution_template`) and the project roadmap (Phase 3, "Exposure engine") indicate the intended deliverable: a module that computes position- and portfolio-level Greeks and decomposes observed P&L into Greek contributions, for the option books (four-leg European FLEX structures on SPY) and equity books managed by the project owner.

---

## 1. Project Objective

### 1.1 Problem being solved

A portfolio of options is a portfolio of sensitivities. Its value changes because several market variables move at once: the underlying price, implied volatility, the passage of time, and (to a lesser degree) interest rates and dividends. Risk managers and portfolio managers need answers to two related questions:

1. **Exposure (ex ante):** How much will the book gain or lose for a given move in each risk factor? This is the Greek vector of the book, aggregated from positions.
2. **Attribution (ex post):** Over a period from $t_0$ to $t_1$, how much of the realized P&L came from direction (delta), convexity (gamma), volatility repricing (vega), time decay (theta), rates (rho), cross effects, and what is left unexplained (residual)?

### 1.2 Underlying theory (summary; detail in §3)

[ESTABLISHED] If the value of a position $V$ is a smooth function of the risk factors $(S, \sigma, t, r, q)$, a multivariate Taylor expansion approximates the change in value:

$$
\Delta V \approx \frac{\partial V}{\partial S}\Delta S + \frac{1}{2}\frac{\partial^2 V}{\partial S^2}(\Delta S)^2 + \frac{\partial V}{\partial \sigma}\Delta\sigma + \frac{\partial V}{\partial t}\Delta t + \frac{\partial V}{\partial r}\Delta r + \text{higher-order and cross terms}
$$

[OBSERVED] The infographic uses the four-term truncation:

$$
\Delta V \approx \Delta \times \Delta S + \tfrac{1}{2} \times \Gamma \times (\Delta S)^2 + \nu \times \Delta\sigma + \Theta \times \Delta t
$$

The difference between actual (full-revaluation or market-observed) P&L and the Taylor sum is the **unexplained residual**, which measures both truncation error and data/model inconsistency.

### 1.3 What the Python implementation should accomplish

1. Compute raw analytic Greeks (first and second order) for European options under generalized Black-Scholes-Merton, vectorized over positions, reusing the existing `dlab` pricers.
2. Convert raw Greeks to display/dollar units through a single, explicit conventions layer.
3. Aggregate position Greeks to underlying, structure (four-leg package), and fund level, combining option and equity positions.
4. Decompose period P&L into Greek components by:
   - (a) Taylor ("risk-based") attribution with a residual;
   - (b) full revaluation (actual P&L under the model);
   - (c) step-wise and symmetric revaluation attribution (residual-free by construction).
5. Provide diagnostics: residual size, explained ratio, gamma–theta (realized vs implied variance) decomposition.
6. Reproduce every quantitative statement on the infographic as a worked example and test fixture.
7. Produce standard visual outputs (attribution waterfall, Greek-vs-spot curves, Taylor-vs-revaluation heat maps).

### 1.4 Intended users

- [PROJECT] The project owner (ETF desk lead running buffer/cap defined-outcome funds built from four-leg European FLEX options on SPY) and his team.
- The Flask/SQL application layer that serves exposure and attribution reports (Phase 3 of the `dlab` roadmap).

### 1.5 Inputs and outputs (high level)

| Inputs | Outputs |
|---|---|
| Positions at $t_0$ (instrument, signed quantity, multiplier) | Per-position raw Greek vector at $t_0$ (and $t_1$) |
| Market snapshot at $t_0$ and $t_1$: spot, rate, dividend yield, option marks and/or implied vols | Dollar Greeks per position / underlying / fund |
| Convention settings (day count, theta basis, vol-move convention) | Attribution table: actual P&L, component P&L, residual, per position and aggregated |
| Optional: trades, expiries, dividends during the period | Diagnostics, charts, JSON/DataFrame payloads for Flask |

---

## 2. Research and Source Material

### 2.1 Primary source discussed in this conversation

| Item | Details | Review status |
|---|---|---|
| Infographic: "The Greeks Explained Through a Real Options Portfolio — Delta, Gamma, Vega & Theta" | Author, publisher, date, and URL **unknown** (not printed on the graphic). Contents: portfolio setup table, four Greek panels with portfolio arithmetic, a sign table, a schematic option-value chart, the combined P&L approximation, takeaways. | Fully read (it is a single image). All numbers in §4 are transcribed from it. |

### 2.2 Project documents used as context (existing `dlab` knowledge base)

| Document | Relevant content used here |
|---|---|
| `DESIGN.md` | Single pricing contract `price(option, mkt, **params) -> PricingResult`; vectorized by default; generalized carry `q`/`b`; determinism; cross-validation as tests; numpy/scipy only inside `models/`; no pandas inside models. Note: the copy in project knowledge is marked "PROPOSED — no code generated yet"; project notes record that Phase 1 has since shipped (v0.2.0, 43 passing tests, opt-in Greeks). **The coding agent must inspect the actual repository to confirm the current API.** |
| `ROADMAP.md` | Phase 3: unified `Position → GreekVector`, dollar Greek aggregation, spot×vol scenario matrices, persistence of raw Greeks per position/model/timestamp, Flask endpoints. |
| `option-pricing-models.md` §2.4 | Generalized BSM Greek formulas with carry $q$; rule: **library returns raw calculus Greeks, display scaling only at the presentation layer.** Theta quoted per day as $\Theta/365$; rho per 1% as $\rho/100$. |
| `option-pricing-models.md` §11 | Dollar Greek definitions (delta dollars, gamma dollars per 1% move, vega dollars per vol point, theta dollars per day); "never persist display-scaled numbers"; spot×vol scenario matrix; equity book as the trivial $\Delta=1$ case. |
| `option-pricing-models.md` §10 | As $T\to 0$, ATM gamma and theta blow up and vega collapses; point Greeks become unreliable for 0DTE; scenario grids preferred. |
| `option-pricing-models.md` §12, bug #8 | A reference implementation returned theta as $+\partial V/\partial T$; trading convention is $\partial V/\partial t = -\partial V/\partial T$. Fix signs at the API boundary. Bug #12: use relative, central bumps for numerical Greeks. |
| `p_vs_q_measures_reference.md` §9.4 | Day-over-day Greek changes conflate market moves with calibration moves ("recalibration decomposition"); every number must carry its measure (Q vs P); sticky-strike vs sticky-delta flagged as the bridge topic for "hedging P&L attribution". |
| `sabr_hagan_2002_reference.md` (S6 and implementation note 4) | Delta depends on what is held fixed when spot moves (α vs σ_ATM; sticky-strike vs sticky-delta). "Our Greek API should name its convention explicitly." |
| `heston_1993_reference.md` (§6.6, per project notes) | Daily recalibration means day-over-day Greek changes mix market and calibration effects. |
| Project notes on variance swaps | Delta-hedged option P&L is denominated in squared returns ($\tfrac12\Gamma S^2$ times realized minus implied variance). |

### 2.3 Established theory relied upon (standard material; NOT reviewed in this conversation)

These are standard references for the mathematics in §3. They were not opened or quoted in this conversation; the coding agent should treat formulas here as textbook results and verify them numerically (finite differences) rather than by citation.

| Reference | Relevance |
|---|---|
| Black, F. & Scholes, M. (1973), "The Pricing of Options and Corporate Liabilities," *Journal of Political Economy* 81(3). | BS price and PDE. Already in the project reference library. |
| Merton, R. C. (1973), "Theory of Rational Option Pricing," *Bell Journal of Economics and Management Science* 4(1). | Continuous dividend yield $q$ / generalized carry. Already in the project reference library (`merton_1973_reference.md`). |
| Hull, J. C., *Options, Futures, and Other Derivatives* (Greek letters chapter). | Textbook Greek definitions and the worked numerical example used as a benchmark in §9.5. Edition not confirmed. |
| Haug, E. G. (2007), *The Complete Guide to Option Pricing Formulas*, 2nd ed. | Already cited as an expository source in `resources.md`; catalogue of higher-order Greeks (vanna, volga/vomma, charm). |
| Taleb, N. N. (1997), *Dynamic Hedging*. | Practitioner treatment of higher-order Greeks and P&L explain. |
| Bergomi, L. (2016), *Stochastic Volatility Modeling*, ch. 1. | Delta-hedged P&L as $\tfrac12\Gamma S^2(\text{realized} - \text{implied variance})$; smile dynamics. |
| Basel Committee (FRTB) P&L Attribution test | Regulatory concept comparing "risk-theoretical" and "hypothetical" P&L. Mentioned only as an optional Phase 3 diagnostic idea; not reviewed. |

### 2.4 Our own interpretations and extensions (NOT from the infographic)

- Identification of unit inconsistencies inside the infographic (§4.2).
- Reverse-engineered Black-Scholes parameters consistent with the infographic's Greeks (§4.7).
- The extended attribution (second-order cross terms, rho, carry, residual) and the revaluation-based methods (§3.6–3.8).
- All architecture, schema, and testing decisions (§5–§10).

---

## 3. Mathematical Framework

### 3.1 Notation, units, and timing conventions

| Symbol | Meaning | Internal (raw) unit | Notes |
|---|---|---|---|
| $S$ | Underlying spot price | currency per share | SPY for the FLEX book |
| $K$ | Strike | currency per share | |
| $t$ | Calendar valuation time | years | |
| $T$ | Expiry time | years | |
| $\tau = T - t$ | Time to expiry | years | ACT/365 calendar basis [PROPOSED] |
| $\sigma$ | Implied volatility (annualized) | decimal (0.20 = 20%) | One vol point = 0.01 |
| $r$ | Risk-free rate, continuous compounding | decimal per year | |
| $q$ | Continuous dividend yield | decimal per year | |
| $b = r - q$ | Cost of carry | decimal per year | [PROJECT] generalized carry is first-class |
| $V$ | Value of one option (per unit of underlying) | currency | |
| $n$ | Signed number of contracts | contracts | Long > 0, short < 0 |
| $M$ | Contract multiplier | units of underlying per contract | 100 for standard US equity/ETF options; FLEX: **[UNRESOLVED]** confirm |
| $N = nM$ | Signed units of underlying controlled | units | |
| $\varphi, N(\cdot)$ | Standard normal pdf and cdf | — | |

Timing: $t_0$ = start of attribution period, $t_1$ = end; $\Delta x = x(t_1) - x(t_0)$ for every factor; $\Delta t = t_1 - t_0$ in years.

[PROJECT] **Theta sign convention:** $\Theta = \partial V/\partial t$ (calendar time forward, expiry date fixed) $= -\partial V/\partial \tau$. A long vanilla option normally has $\Theta < 0$.

[PROJECT] **Raw vs display Greeks:** all library computation and all persistence use raw calculus Greeks in the units above. Display scaling (per day, per vol point, per 1% rate, dollar) happens only in the conventions/presentation layer.

### 3.2 Generalized Black-Scholes-Merton price

[ESTABLISHED]

$$
d_1 = \frac{\ln(S/K) + (b + \tfrac12\sigma^2)\tau}{\sigma\sqrt{\tau}}, \qquad d_2 = d_1 - \sigma\sqrt{\tau}
$$

$$
C = S e^{-q\tau} N(d_1) - K e^{-r\tau} N(d_2), \qquad P = K e^{-r\tau} N(-d_2) - S e^{-q\tau} N(-d_1)
$$

Boundary conditions: at $\tau = 0$, $C = (S-K)^+$, $P = (K-S)^+$. As $\sigma \to 0$, the price tends to the discounted intrinsic value of the forward, $\left(S e^{-q\tau} - K e^{-r\tau}\right)^+$ for a call.

### 3.3 First-order and second-order Greeks (raw units)

[ESTABLISHED] (first-order formulas match `option-pricing-models.md` §2.4)

| Greek | Definition | Call | Put | Raw unit |
|---|---|---|---|---|
| Delta $\Delta$ | $\partial V/\partial S$ | $e^{-q\tau}N(d_1)$ | $-e^{-q\tau}N(-d_1)$ | per \$1 of $S$ |
| Gamma $\Gamma$ | $\partial^2 V/\partial S^2$ | $\dfrac{e^{-q\tau}\varphi(d_1)}{S\sigma\sqrt\tau}$ | same | per \$1² |
| Vega $\nu$ | $\partial V/\partial\sigma$ | $S e^{-q\tau}\varphi(d_1)\sqrt\tau$ | same | per 1.00 of $\sigma$ (i.e., per 100 vol points) |
| Theta $\Theta$ | $\partial V/\partial t$ | $-\dfrac{S e^{-q\tau}\varphi(d_1)\sigma}{2\sqrt\tau} - rKe^{-r\tau}N(d_2) + qSe^{-q\tau}N(d_1)$ | $-\dfrac{S e^{-q\tau}\varphi(d_1)\sigma}{2\sqrt\tau} + rKe^{-r\tau}N(-d_2) - qSe^{-q\tau}N(-d_1)$ | per year |
| Rho $\rho$ | $\partial V/\partial r$ | $K\tau e^{-r\tau}N(d_2)$ | $-K\tau e^{-r\tau}N(-d_2)$ | per 1.00 of $r$ |
| Vanna | $\partial^2 V/\partial S\,\partial\sigma$ | $-e^{-q\tau}\varphi(d_1)\,d_2/\sigma$ | same | per \$1 per 1.00 of $\sigma$ |
| Volga (vomma) | $\partial^2 V/\partial\sigma^2$ | $\nu\, d_1 d_2/\sigma$ | same | per (1.00 of $\sigma$)² |
| Charm | $\partial\Delta/\partial t$ | $q e^{-q\tau}N(d_1) - e^{-q\tau}\varphi(d_1)\dfrac{2b\tau - d_2\sigma\sqrt\tau}{2\tau\sigma\sqrt\tau}$ | $-q e^{-q\tau}N(-d_1) - e^{-q\tau}\varphi(d_1)\dfrac{2b\tau - d_2\sigma\sqrt\tau}{2\tau\sigma\sqrt\tau}$ | per \$1 per year |

Notes:
- Charm sign conventions differ across vendors (some quote $-\partial\Delta/\partial\tau$ per day). Our charm is $\partial\Delta/\partial t$ with $t$ in years, consistent with our theta. The charm formulas above were derived for this spec from $\partial d_1/\partial\tau = (2b\tau - d_2\sigma\sqrt\tau)/(2\tau\sigma\sqrt\tau)$ and **must be verified against central finite differences** before use (§9.2).
- Rho here holds $q$ fixed (so $b$ moves with $r$). A separate dividend sensitivity $\partial V/\partial q$ (call: $-S\tau e^{-q\tau}N(d_1)$; put: $S\tau e^{-q\tau}N(-d_1)$) is [PROPOSED] as an optional field.
- Equity positions (shares): $\Delta = 1$ per share, all other Greeks $= 0$ (dividends handled as cash, §3.9).

**Intuition.** Delta is the hedge ratio (how many shares the option behaves like). Gamma is how fast that hedge ratio changes; it is largest at the money and short-dated. Vega is sensitivity to the market's price of volatility. Theta is the rent paid (or collected) for holding convexity as the calendar advances. Vanna says how delta changes when vol moves (and equivalently how vega changes with spot). Volga is the convexity of value in vol.

### 3.4 Put–call relationships (invariants)

[ESTABLISHED] For the same $(S, K, \tau, r, q, \sigma)$:

$$
C - P = S e^{-q\tau} - K e^{-r\tau}
$$
$$
\Delta_C - \Delta_P = e^{-q\tau},\quad \Gamma_C = \Gamma_P,\quad \nu_C = \nu_P,\quad \text{Vanna}_C = \text{Vanna}_P,\quad \text{Volga}_C = \text{Volga}_P
$$
$$
\Theta_C - \Theta_P = q S e^{-q\tau} - r K e^{-r\tau}, \qquad \rho_C - \rho_P = K\tau e^{-r\tau}
$$

### 3.5 The Black-Scholes PDE (gamma–theta identity)

[ESTABLISHED] For any European claim priced in BSM at a constant implied vol:

$$
\Theta + b\, S\,\Delta + \tfrac12\sigma^2 S^2\Gamma - rV = 0
$$

With $r = q = 0$ this reduces to $\Theta = -\tfrac12\sigma^2 S^2 \Gamma$: theta is the price of gamma. This identity is (i) a unit test for every Greek implementation, (ii) the basis of the gamma–theta P&L decomposition (§3.8), and (iii) the tool used to reverse-engineer the infographic's parameters (§4.7).

### 3.6 Taylor ("risk-based") attribution

[ESTABLISHED] For one position of $N$ units, with Greeks evaluated at $t_0$:

**Level A — infographic four-term model [OBSERVED form]**

$$
\widehat{\Delta V}_A = N\left[\Delta\,\Delta S + \tfrac12\Gamma(\Delta S)^2 + \nu\,\Delta\sigma + \Theta\,\Delta t\right]
$$

**Level B — extended model [PROPOSED default for production]**

$$
\widehat{\Delta V}_B = \widehat{\Delta V}_A + N\left[\rho\,\Delta r + \text{Vanna}\,\Delta S\,\Delta\sigma + \tfrac12\text{Volga}(\Delta\sigma)^2 + \text{Charm}\,\Delta S\,\Delta t\right]
$$

**Residual (unexplained P&L)**

$$
\varepsilon = \Delta V_{\text{actual}} - \widehat{\Delta V}
$$

where $\Delta V_{\text{actual}}$ is either (a) the change in observed marks, $N\,[V^{\text{mkt}}(t_1) - V^{\text{mkt}}(t_0)]$, or (b) the model full-revaluation change (§3.7). Which one is used must be recorded on the result ([PROPOSED] field `actual_source ∈ {"marks", "model"}`).

**Component definitions (per position, in currency):**

| Component | Formula (Level B) |
|---|---|
| Delta P&L | $N\,\Delta\,\Delta S$ |
| Gamma P&L | $N\,\tfrac12\Gamma(\Delta S)^2$ |
| Vega P&L | $N\,\nu\,\Delta\sigma$ |
| Theta P&L | $N\,\Theta\,\Delta t$ |
| Rho P&L | $N\,\rho\,\Delta r$ |
| Vanna P&L | $N\,\text{Vanna}\,\Delta S\,\Delta\sigma$ |
| Volga P&L | $N\,\tfrac12\text{Volga}(\Delta\sigma)^2$ |
| Charm P&L | $N\,\text{Charm}\,\Delta S\,\Delta t$ |
| Residual | $\varepsilon$ |

**Units rule (critical).** Every product must be formed in raw units: $\Delta S$ in currency, $\Delta\sigma$ in decimal vol, $\Delta t$ in years, $\Delta r$ in decimal. If display Greeks are used (vega per vol point, theta per day), then $\Delta\sigma$ must be in vol points and $\Delta t$ in days. Mixing these is the most likely silent bug (see §4.2, finding F-2).

**Error order.** [ESTABLISHED] For a function smooth in all arguments, the remainder of a second-order expansion is $O(\lVert\Delta x\rVert^3)$. In practice: large spot moves (third-order "speed" term), short-dated options near the strike (gamma changes rapidly), and large vol moves inflate the residual. Expiry inside the period ($\tau_1 \le 0$) invalidates the expansion entirely (§6, edge cases).

**Greek evaluation point.** [PROPOSED] Support two modes:
- `"t0"`: Greeks at $t_0$ (forward-looking; matches the infographic).
- `"avg"`: first-order terms use $\tfrac12(g_{t_0} + g_{t_1})$ (trapezoidal). **Pitfall:** averaged delta already contains approximately half of the gamma effect, since $\tfrac12(\Delta_0 + \Delta_1)\Delta S \approx \Delta_0\Delta S + \tfrac12\Gamma(\Delta S)^2$. In `"avg"` mode the separate gamma term must be omitted (or reported as the difference $\tfrac12(\Delta_1-\Delta_0)\Delta S$ re-labeled as gamma). The implementation must make the two modes mutually exclusive, not additive.

### 3.7 Full revaluation P&L

[ESTABLISHED]

$$
\Delta V_{\text{model}} = N\left[V(S_1, \sigma_1, t_1, r_1, q_1) - V(S_0, \sigma_0, t_0, r_0, q_0)\right]
$$

If implied vols $\sigma_0, \sigma_1$ are themselves backed out of the observed marks with the same pricer (the `dlab` implied-vol solver), the model revaluation reproduces the mark change exactly (up to solver tolerance). This "self-consistent implied vol" approach [PROPOSED] removes model-versus-mark inconsistency from the residual, so the residual measures only Taylor truncation.

### 3.8 Revaluation-based attribution (residual-free methods)

**Step-wise (sequential) revaluation** [ESTABLISHED practice; ordering is a choice]

Move factors one at a time in a fixed order, e.g. time → spot → vol → rate:

$$
\begin{aligned}
\text{Theta}_{\text{rv}} &= V(S_0,\sigma_0,t_1,r_0) - V(S_0,\sigma_0,t_0,r_0)\\
\text{Spot}_{\text{rv}} &= V(S_1,\sigma_0,t_1,r_0) - V(S_0,\sigma_0,t_1,r_0)\\
\text{Vol}_{\text{rv}} &= V(S_1,\sigma_1,t_1,r_0) - V(S_1,\sigma_0,t_1,r_0)\\
\text{Rate}_{\text{rv}} &= V(S_1,\sigma_1,t_1,r_1) - V(S_1,\sigma_1,t_1,r_0)
\end{aligned}
$$

The components telescope, so they sum exactly to the full-revaluation P&L. Drawback: results depend on the ordering (cross effects are assigned to whichever factor moves later). The spot step can be further split into delta ($\Delta\cdot\Delta S$ at the step's base point) and "gamma + higher order" (the remainder of the spot step).

**Symmetric (Shapley) revaluation** [PROPOSED heuristic]

For $k$ factors, assign factor $i$ the average of its marginal contribution over all $k!$ orderings. Equivalently, using subsets $A$ of the other factors:

$$
\phi_i = \sum_{A \subseteq F\setminus\{i\}} \frac{|A|!\,(k-|A|-1)!}{k!}\left[V(A\cup\{i\}) - V(A)\right]
$$

where $V(A)$ means revaluing with factors in $A$ at their $t_1$ values and all others at $t_0$. Requires $2^k$ revaluations per position ($k=4$ → 16), all vectorizable. Components sum exactly to full revaluation and are order-independent.

**Gamma–theta (realized vs implied variance) decomposition** [ESTABLISHED, Bergomi ch. 1 / standard]

For a delta-hedged position with $r=q=0$ over a short interval, combining the gamma and theta terms using §3.5:

$$
\text{Gamma P\&L} + \text{Theta P\&L} \approx \tfrac12\Gamma S_0^2\left[\left(\frac{\Delta S}{S_0}\right)^2 - \sigma_0^2\,\Delta t\right]
$$

The bracket is realized squared return minus implied variance over the interval. Positive when the market moved more than the implied vol priced in. With non-zero $r, q$, financing and carry terms ($b S\Delta$, $rV$) must be added from the PDE. This is the bridge to the project's variance-swap material.

### 3.9 Portfolio aggregation

[ESTABLISHED] Greeks are linear in position size. For a book of option positions $i$ on underlying $u$ plus $E_u$ shares:

$$
\Delta_u^{\text{book}} = E_u + \sum_{i \in u} N_i\Delta_i,\qquad \Gamma_u^{\text{book}} = \sum_{i\in u} N_i\Gamma_i,\qquad \nu_u^{\text{book}} = \sum_{i\in u} N_i\nu_i,\qquad \Theta_u^{\text{book}} = \sum_{i\in u} N_i\Theta_i
$$

Attribution components are additive across positions within a method and a mode.

**Aggregation caveats:**
- Raw delta and gamma are only additive **within one underlying** (they are per \$1 of that underlying). Across underlyings, use dollar Greeks.
- Summing vega across expiries assumes a parallel vol shift; [PROJECT] vega must also be reportable bucketed by expiry and underlier ("vol moves are not parallel").
- Equity P&L for a held share position over the period is exactly $E_u\,\Delta S$ plus dividends received; no residual.

### 3.10 Dollar Greeks (display layer)

[PROJECT] definitions from `option-pricing-models.md` §11, with $N = nM$:

| Exposure | Definition | Meaning |
|---|---|---|
| Delta dollars | $N\,\Delta\,S$ | Equivalent stock notional; a share contributes $S$. |
| Gamma dollars per 1% move | $N\,\tfrac12\Gamma(0.01\,S)^2$ | P&L from convexity alone for a 1% spot move. |
| Vega dollars per vol point | $N\,\nu/100$ | P&L for a 1 vol point (0.01) rise in implied vol. |
| Theta dollars per day | $N\,\Theta/365$ | P&L from one calendar day of decay, all else fixed. |
| Rho dollars per 1% | $N\,\rho/100$ | P&L for a 100 bp rise in rates. |

[PROPOSED] A second gamma convention, "1% gamma" $= N\,\Gamma\,S^2/100$ (change in delta dollars for a 1% move), is common in vendor systems. Only one should be the default; which one is a human decision (§10.4).

### 3.11 Vol-move convention (what is $\Delta\sigma$?)

[UNRESOLVED policy; options below]

- **Sticky-strike (per-contract implied vol)** [PROPOSED default]: $\Delta\sigma_i = \sigma_i(t_1) - \sigma_i(t_0)$ for the same contract (same $K$, $T$). Simple, needs only each contract's own implied vol, and is what self-consistent implied vols (§3.7) produce. Any smile movement caused by spot appears in the vega bucket.
- **Sticky-delta / model-consistent delta**: delta includes $\nu\,\partial\sigma/\partial S$ (cf. SABR delta, `sabr_hagan_2002_reference.md` S6). Moves smile dynamics into the delta bucket. Requires a calibrated surface (roadmap Phase 2).

The chosen convention must be stored on every attribution result.

### 3.12 Numerical methods required

| Need | Method | Status |
|---|---|---|
| Normal cdf/pdf | `scipy.stats.norm` or `scipy.special.ndtr` | standard |
| Implied vol from marks | Bracketed Brent (existing `dlab.vol.implied`, per design) | [PROJECT] exists per project notes; verify |
| Greek verification | Central finite differences with relative bumps | [PROJECT] bug-catalog lesson #12 |
| Non-BS models (Heston, Merton, American) | Bump-and-reprice Greeks via the common `price()` contract | Phase 3 |
| Shapley weights | Closed-form combinatorial weights over $2^k$ subsets | [PROPOSED] |

---

## 4. Figures, Charts, and Graphics

All items below come from the single infographic. **No chart in the infographic carries numeric axis values; none of its curves may be digitized into data.**

### 4.1 Figure F1 — "Real Portfolio Setup" table

**[OBSERVED] values (exact as printed):**

| Field | Value |
|---|---|
| Position | Long 100 Call Options |
| Strike Price (K) | \$100 |
| Spot Price (S) | \$100 |
| Delta | 0.50 |
| Gamma | 0.02 |
| Vega | 0.15 |
| Theta | −0.08 |
| Footnote | "(Greeks are per option)" |

**What it demonstrates:** an at-the-money long call position and its per-option Greeks.
**Not given:** time to expiry, implied volatility, interest rate, dividend yield, contract multiplier, units of vega and theta (units are only implied by the panels; see F2).
**Reproduction:** a static fixture (`fixtures/infographic.py` or JSON) holding the printed values verbatim, used to recompute F2 arithmetic. The Greeks cannot be regenerated from a pricer without assumed parameters (see §4.7).

### 4.2 Figure F2 — Four Greek panels with portfolio arithmetic

**[OBSERVED] content:**

| Panel | Definition shown | Portfolio arithmetic shown |
|---|---|---|
| Delta (Directional Exposure) | "changes when the underlying moves by \$1"; $\Delta C \approx \Delta \times \Delta S$ | $\Delta_P = 100 \times 0.50 = +50$; S up \$1 → P&L ≈ +\$50; S down \$1 → P&L ≈ −\$50 |
| Gamma (Change in Delta) | $\Gamma = \partial\Delta/\partial S$ | New $\Delta \approx 0.50 + 0.02 = 0.52$; portfolio delta $100 \times 0.52 = 52$; "Exposure increases from 50 to 52" |
| Vega (Volatility Exposure) | $\nu = \partial V/\partial\sigma$ | $\nu_P = 100 \times 0.15 = 15$; σ up 0.01 (1 pp) → P&L ≈ +\$15; σ down 0.01 → ≈ −\$15 |
| Theta (Time Decay) | $\Theta = \partial V/\partial t$ | $\Theta_P = 100 \times (-0.08) = -8$; P&L ≈ −\$8 per day (if other factors constant) |

**Findings (our analysis, not stated in the infographic):**

- **F-1 (delta panel omits gamma).** For a \$1 up-move, the infographic's own combined formula gives $100\times(0.50 + \tfrac12\cdot 0.02\cdot 1^2) = \$51$, not \$50; for a \$1 down-move, $-\$49$. The delta panel is a first-order statement only. Tests must encode both numbers and label which is which.
- **F-2 (vega unit inconsistency).** The panel defines $\nu = \partial V/\partial\sigma$ but states that a 0.01 rise in σ gives +\$15 on 100 options. That is only true if the printed 0.15 is **per vol point** (raw $\partial V/\partial\sigma = 15$ per option). Using the combined formula literally with $\nu = 0.15$ and $\Delta\sigma = 0.01$ yields \$0.15, a factor of 100 too small. Implementation rule: printed vega 0.15 ⇒ raw vega 15.
- **F-3 (theta unit).** The panel defines $\Theta = \partial V/\partial t$ but the value −0.08 is per day. Raw theta (per year) is about $-0.08 \times 365 = -29.2$ if calendar days are meant (supported by §4.7), or $-0.08\times 252 = -20.2$ if trading days are meant (not supported by §4.7).
- **F-4 (multiplier).** "100 × 0.50 = 50" and "P&L ≈ +\$50" imply a multiplier of 1 (each "option" controls one unit of underlying). Listed US options normally have $M = 100$, which would make every portfolio number 100× larger (e.g., delta dollars \$5,000 per \$1). The fixture must use $M = 1$ to reproduce the graphic; production must take $M$ from instrument data.
- **F-5 (gamma panel direction).** "New Δ ≈ 0.52" is for an up-move of \$1 only; for a down-move the analogous statement is 0.48. Not printed.

**Reproduction:** a function that takes the F1 fixture, a `ConventionSet` (display units), and a list of scenarios, and returns the panel numbers. Golden values are in §9.4.

### 4.3 Figure F3 — "Greeks at a Glance" sign table

**[OBSERVED]:** Δ (directional sensitivity, ∂V/∂S): +; Γ (change in delta, ∂Δ/∂S): +; ν (volatility sensitivity, ∂V/∂σ): +; Θ (time decay, ∂V/∂t): − ; column header "Typical Sign (Long Call)".

**What it demonstrates:** sign pattern of a long call.
**Reproduction:** compute BS Greeks on a grid of moneyness and maturity and tabulate signs; render as a table.
**Caveat [ESTABLISHED]:** "typical" matters. With a large dividend yield $q$, a deep in-the-money European call can have $\Theta > 0$; deep ITM European puts with $r > 0$ can also have positive theta. Sign tests must use the "typical" region (near the money, moderate $r, q$) or assert the exact BS sign of each computed value instead.

### 4.4 Figure F4 — "Delta & Gamma in Action (Call Option)" chart

**[OBSERVED]:** a convex, increasing curve of Option Value (V) on the vertical axis against Underlying Price (S) on the horizontal axis, with three marked points labeled "Lower Δ (less sensitivity)", "Higher Δ (after a price rise)", and "Positive Γ (Δ increases as S rises)". **No tick labels, no numbers, no parameters.**

**What it demonstrates:** delta is the slope of the value curve; positive gamma means the slope increases with S.

**Reproduction [PROPOSED]:** plot the BS call value $C(S)$ over, e.g., $S \in [0.6K, 1.4K]$ with assumed parameters (default: the inferred parameters of §4.7, labeled as illustrative), mark three spot levels, and draw tangent lines whose slopes are $\Delta(S)$. Optional second panel: $\Delta(S)$ and $\Gamma(S)$.

**Cannot be replicated exactly:** the drawn curve is schematic (it looks exponential and does not show the asymptotic slope $e^{-q\tau}$ of a real call deep in the money). Any reproduction is qualitative only and must say so in its caption.

### 4.5 Figure F5 — "Combined P&L Approximation"

**[OBSERVED]:** $\Delta V \approx \Delta\times\Delta S + \tfrac12\times\Gamma\times(\Delta S)^2 + \nu\times\Delta\sigma + \Theta\times\Delta t$, with four colored labels: Δ — Direction (linear move); Γ — Curvature (non-linear move); ν — Volatility (repricing of risk); Θ — Time decay (passage of time; printed with a typo, "passsage").

**No numeric combined example is printed.** §9.4 defines one as a [PROPOSED] fixture.

**Reproduction [PROPOSED]:** an attribution **waterfall chart** (bars for delta, gamma, vega, theta, [rho, cross terms], residual, total) for any scenario or historical period, using the same four colors as the graphic for the four base components.

### 4.6 Figure F6 — "Key Takeaways" and "The Real Lesson"

Text only; no quantitative content. Not reproduced in code. May be reused as documentation copy.

### 4.7 Inferred parameters consistent with the printed Greeks [INFERRED]

The infographic gives no σ or τ. Assuming BSM with $r = q = 0$ and $S = K = 100$, two independent identities pin them down:

1. Gamma–theta identity (§3.5): $\sigma^2 = -2\Theta_{\text{annual}}/(S^2\Gamma)$. With $\Theta_{\text{annual}} = -0.08\times365$ and $\Gamma = 0.02$: $\sigma \approx 0.540$.
2. Vega–gamma identity: raw $\nu = S^2\sigma\tau\Gamma$ ⇒ $\tau = 15/(10{,}000\times0.540\times0.02) \approx 0.139$ years (≈ 51 calendar days).

Cross-check (computed for this spec): solving gamma = 0.02 and vega = 0.15 per vol point jointly gives $\sigma \approx 0.529$, $\tau \approx 0.143$ years (≈ 52 days), and then BS theta $\approx -0.076$ per **calendar** day (rounds to −0.08) versus $\approx -0.110$ per trading day (does not). So the theta is most consistent with a per-calendar-day convention.

**Inconsistency:** at those parameters BS delta is $N(\sigma\sqrt\tau/2) \approx 0.54$, not 0.50. Delta = 0.50 at the money would need $b \approx -\sigma^2/2 \approx -14\%$, which is implausible. **Conclusion:** the four printed Greeks are stylized/rounded and are not jointly an exact BS output. They are suitable as arithmetic fixtures, not as pricer golden values.

---

## 5. Proposed Python Architecture

### 5.1 Placement in the existing package

[PROJECT] existing (per `DESIGN.md`; confirm in repo): `dlab.core` (instruments, market, result), `dlab.models` (black_scholes, binomial, monte_carlo, finite_difference, approximations, merton, heston), `dlab.vol.implied`, `dlab.calibration`, `dlab.measures`.

[PROPOSED] additions:

```
src/dlab/
├── core/
│   ├── instruments.py        # EXTEND: add Equity instrument; Option gains multiplier, underlying_id, contract_id
│   ├── market.py             # EXTEND: MarketSnapshot (timestamp, spots, r, q, per-contract marks & IVs, provenance)
│   └── result.py             # EXTEND: GreekVector gains vanna, volga, charm, dV_dq (optional fields, raw units)
├── greeks/
│   ├── conventions.py        # ConventionSet: day count, theta basis, vega/rho/gamma display units, vol-move policy
│   ├── bsm_higher_order.py   # analytic vanna/volga/charm for BSM (if not added to models/black_scholes.py)
│   └── numerical.py          # model-agnostic central-difference Greeks via the common price() contract
├── exposure/
│   ├── aggregation.py        # position → underlying → structure → fund rollups (pure numpy)
│   ├── dollar_greeks.py      # raw → dollar/display conversion (uses ConventionSet only here)
│   └── scenarios.py          # spot×vol grid: full revaluation vs Taylor on the grid
├── attribution/
│   ├── inputs.py             # AttributionInput: positions at t0, snapshots t0/t1, conventions, method
│   ├── taylor.py             # Level A / Level B Taylor attribution; "t0" and "avg" modes
│   ├── revaluation.py        # full revaluation; step-wise; Shapley
│   ├── variance.py           # gamma–theta realized-vs-implied decomposition
│   ├── diagnostics.py        # residual stats, explained ratio, outlier flags
│   └── result.py             # AttributionResult (long format) + helpers to pivot
├── examples/
│   └── infographic.py        # fixture + reproduction of every infographic number
└── viz/                      # Phase 4; matplotlib only; no imports from viz into core/models
    ├── greek_curves.py       # F4 reproduction; Greeks vs spot/maturity
    ├── waterfall.py          # F5 waterfall
    └── heatmaps.py           # Taylor-vs-revaluation error over spot×vol
tests/
├── test_greeks_bsm_higher_order.py
├── test_conventions.py
├── test_aggregation.py
├── test_attribution_taylor.py
├── test_attribution_revaluation.py
├── test_attribution_variance.py
└── test_infographic_fixture.py
sandbox/                       # git-ignored, #%% cell scripts for interactive checks
```

Application layer (outside `dlab`, in the Flask service): SQL repository functions, pandas DataFrame conversion, Flask blueprint. [PROJECT] No pandas inside `models/`. [PROPOSED] extend that rule to `greeks/`, `exposure/`, `attribution/` (numpy arrays + dataclasses only), with a thin `to_frame()` helper living in the app layer or a `dlab.io` module.

### 5.2 Core data structures (schemas)

All dataclasses `frozen=True`, fields typed, arrays as `numpy.ndarray` (broadcastable).

**`Instrument`**
| Field | Type | Notes |
|---|---|---|
| `instrument_id` | str | unique key |
| `kind` | Literal["equity", "option"] | |
| `underlying_id` | str | e.g. "SPY" |
| `right` | Literal["C","P"] or None | options only |
| `style` | Literal["european","american"] or None | FLEX book: european [PROJECT] |
| `strike` | float or None | |
| `expiry` | date or None | |
| `multiplier` | float | 1 for shares; options from instrument data |

**`Position`**: `instrument_id`, `fund_id`, `structure_id` (optional; groups the four legs), `quantity` (signed contracts or shares), `as_of`.

**`MarketSnapshot`**: `as_of` (timezone-aware datetime), `spot: dict[underlying_id, float]`, `rate` (flat float in Phase 1; curve later), `div_yield: dict[underlying_id, float]`, `option_mark: dict[instrument_id, float]` (optional), `implied_vol: dict[instrument_id, float]` (optional), `source`, `measure = "Q"` [PROJECT provenance rule].

**`GreekVector`** (raw units only): `delta, gamma, vega, theta, rho` (required), `vanna, volga, charm, dV_dq` (optional, may be `None`), `model_id`, `convention_tag` (e.g., `"sticky_strike"`), `measure="Q"`.

**`ConventionSet`** [PROPOSED defaults]: `day_count="ACT/365"`, `theta_basis="calendar"` (divide annual theta by 365), `vega_unit="vol_point"` (×0.01), `rho_unit="pct"` (×0.01), `gamma_dollar="half_gamma_1pct"` (§3.10), `vol_move="sticky_strike"`, `greek_eval="t0"`, `taylor_level="B"`.

**`AttributionInput`**: positions at $t_0$, snapshot $t_0$, snapshot $t_1$, `ConventionSet`, `method ∈ {"taylor", "stepwise", "shapley"}`, `step_order` (for stepwise), `actual_source ∈ {"marks","model"}`.

**`AttributionResult`** (long/tidy format, one row per position × component):
`position_id, instrument_id, underlying_id, fund_id, structure_id, period_start, period_end, method, greek_eval, convention_tag, component ∈ {delta, gamma, vega, theta, rho, vanna, volga, charm, carry, residual, actual}, value_ccy`. Long format makes SQL aggregation and new components trivial.

### 5.3 Core functions (signatures, proposed)

```text
bsm_greeks(right, S, K, tau, r, q, sigma, *, higher_order: bool = True) -> GreekVector   # vectorized
numerical_greeks(price_fn, option, mkt, *, rel_bump_S=1e-4, abs_bump_sigma=1e-4, bump_t_days=1) -> GreekVector
to_display(greeks: GreekVector, N, S, conv: ConventionSet) -> DisplayGreeks
aggregate(positions, greeks, level: Literal["underlying","structure","fund"]) -> dict / arrays
taylor_attribution(inp: AttributionInput, g0: GreekVector, g1: GreekVector | None) -> AttributionResult
full_revaluation(inp: AttributionInput, price_fn) -> np.ndarray
stepwise_attribution(inp, price_fn, order=("t","S","sigma","r")) -> AttributionResult
shapley_attribution(inp, price_fn, factors=("t","S","sigma","r")) -> AttributionResult
gamma_theta_decomposition(inp, g0) -> AttributionResult
scenario_grid(positions, snapshot, spot_shocks, vol_shocks, price_fn, *, compare_taylor=True) -> GridResult
reproduce_infographic(conv: ConventionSet) -> dict   # every printed number + combined fixture
```

`price_fn` is the existing `dlab` pricing contract, so any model (BS, Heston CF, binomial for American) can drive revaluation attribution; Taylor attribution uses whichever Greeks the model returns or `numerical_greeks`.

### 5.4 Libraries

| Library | Use | Scope |
|---|---|---|
| numpy | arrays, vectorization | everywhere |
| scipy | `stats.norm` / `special.ndtr`, `optimize.brentq` | greeks, implied vol |
| pytest (+ optional hypothesis) | unit and property tests; run via `python -m pytest` [PROJECT] | tests |
| matplotlib | figures | `viz/` only |
| pandas | DataFrames | app layer / `dlab.io` only |
| Flask, SQL driver (existing stack) | API & persistence | app layer only; driver **[UNRESOLVED]** (SQLAlchemy vs pyodbc vs other — follow existing service) |

Python 3.11+ [PROJECT].

### 5.5 Module dependency graph

```
core  ←  models  ←  greeks  ←  exposure  ←  attribution  ←  viz
  ↑                     ↑            ↑             ↑
  └──── vol.implied ────┘            └── conventions (greeks.conventions) used only at display edges
app layer (Flask/SQL/pandas) depends on everything; nothing in dlab depends on the app layer.
```

### 5.6 Reusable components for future projects

- `ConventionSet` and `to_display` (any future risk report).
- `numerical_greeks` (Heston, Merton, SABR, American models; `dlab.structures` four-leg packages).
- `shapley_attribution` is factor-agnostic: it can attribute fund-level P&L across any named factor set (including tax-lot or exposure work outside options).
- `scenario_grid` (Phase 3 risk matrix and stress tests).

---

## 6. Implementation Logic

Each algorithm is tagged **[ESTABLISHED]** (standard math) or **[HEURISTIC]** (design choice).

### A1. Analytic BSM Greeks, first and second order [ESTABLISHED]

- **Inputs:** right, $S, K, \tau, r, q, \sigma$ (broadcastable arrays).
- **Process:** compute $d_1, d_2$ once; evaluate §3.3 formulas; return raw units.
- **Outputs:** `GreekVector`.
- **Edge cases:**
  - $\tau \le 0$: return intrinsic value; $\Delta = \mathbb 1[S>K]$ for calls (choose a documented value at $S=K$, e.g. 0.5); $\Gamma, \nu$, vanna, volga = 0; $\Theta$ undefined → return `nan` and flag; never divide by zero.
  - Very small $\tau$ (e.g., < 1 hour): Γ and Θ explode ATM [PROJECT §10]; return values but set a `short_dated` diagnostic flag so attribution can fall back to revaluation.
  - $\sigma \to 0$: same treatment as $\tau \to 0$ using forward moneyness.
  - Deep ITM/OTM: $\varphi(d_1)$ underflows to 0 harmlessly; use `ndtr` for accuracy in tails.
- **Performance:** fully vectorized; a 10,000-position book × 1,000 scenarios is 10⁷ evaluations — keep memory in mind (chunk if needed).
- **Validation:** finite-difference agreement (§9.2), put–call identities (§3.4), BS PDE identity (§3.5), Hull benchmark (§9.5).

### A2. Conventions and display conversion [ESTABLISHED arithmetic; HEURISTIC defaults]

- **Inputs:** raw `GreekVector`, $N$, $S$, `ConventionSet`.
- **Process:** apply §3.10 scalings only here.
- **Outputs:** `DisplayGreeks` with explicit unit strings.
- **Edge cases:** theta basis "trading" requires a holiday calendar — [UNRESOLVED] which one; default calendar basis avoids it.
- **Validation:** round-trip raw → display → raw equality; infographic F2 numbers.

### A3. Aggregation [ESTABLISHED]

- **Inputs:** positions, per-position raw Greeks, grouping keys.
- **Process:** multiply by $N$; sum by `underlying_id` (raw), by `structure_id` and `fund_id` (dollar Greeks only across underlyings); equity rows contribute $E_u$ to delta.
- **Outputs:** aggregated raw and dollar Greeks.
- **Edge cases:** mixed multipliers on one underlying; missing Greeks (`None`) must propagate as missing, not zero.
- **Validation:** linearity (doubling quantity doubles everything); sum of parts equals total; four-leg structure total equals leg sum.

### A4. Taylor attribution [ESTABLISHED form; HEURISTIC mode choices]

- **Inputs:** `AttributionInput`, Greeks at $t_0$ (and $t_1$ for `"avg"` mode).
- **Process:**
  1. Build per-position factor moves: $\Delta S$ (from the underlying), $\Delta\sigma$ (per §3.11 policy), $\Delta t$ in years (ACT/365 from timestamps), $\Delta r$.
  2. Compute components per §3.6 (Level A or B). In `"avg"` mode use averaged first-order Greeks and **do not** add the separate gamma term.
  3. Compute actual P&L (marks or model, per `actual_source`).
  4. Residual = actual − sum of components.
- **Outputs:** `AttributionResult`.
- **Edge cases:**
  - Option expires within the period: Taylor invalid → exclude from Taylor, route to revaluation with expiry settlement, flag `expired_in_period`.
  - Position opened/closed within the period: out of scope for Phase 1 (positions held over the whole period only); Phase 3 adds "new trade" and "closed trade" buckets [PROPOSED].
  - Ex-dividend date inside the period: spot drops mechanically; with continuous $q$ this shows up in delta + residual. [UNRESOLVED] discrete dividend handling for SPY.
  - Missing implied vol at $t_1$: compute from mark via implied-vol solver; if solver fails (price outside no-arbitrage bounds), flag and fall back to revaluation-only.
- **Performance:** O(number of positions), vectorized.
- **Validation:** §9.3 residual-order test; zero-move test; infographic combined fixture.

### A5. Full revaluation [ESTABLISHED]

- **Inputs:** positions, both snapshots, `price_fn`.
- **Process:** price at $t_0$ state and $t_1$ state; difference × $N$.
- **Validation:** with self-consistent IVs, equals mark-to-mark change within solver tolerance (e.g., 1e-8 relative).

### A6. Step-wise revaluation [ESTABLISHED telescoping; HEURISTIC ordering]

- **Inputs:** as A5 plus `order`.
- **Process:** §3.8; one extra pricing per factor.
- **Outputs:** components summing exactly to A5.
- **Edge cases:** report the ordering on the result; default order [PROPOSED] time → spot → vol → rate.
- **Validation:** telescoping sum equals A5 to machine precision; permuting order changes components but not the total.

### A7. Shapley revaluation [HEURISTIC]

- **Inputs:** as A5, factor list ($k \le 5$ recommended).
- **Process:** enumerate $2^k$ subsets; price each (vectorized as one batch of shape $(2^k, n_{\text{positions}})$); apply weights.
- **Outputs:** order-independent components summing exactly to A5.
- **Performance:** $2^k$ pricings per position; for BS this is negligible; for Heston CF it is the dominant cost (cache characteristic-function evaluations if needed).
- **Validation:** efficiency (sum = total), symmetry (identical factors get identical credit), null factor (a factor that did not move gets 0), agreement with Taylor components to leading order for small moves.

### A8. Gamma–theta decomposition [ESTABLISHED]

- **Inputs:** $t_0$ Greeks, $S_0$, $\sigma_0$, $\Delta S$, $\Delta t$, $r$, $q$.
- **Process:** §3.8 formula; with $r, q \ne 0$ include the PDE carry terms.
- **Outputs:** "gamma–theta net" component, realized squared return, implied variance over the interval.
- **Validation:** with $r=q=0$ and BS Greeks, gamma P&L + theta P&L from A4 equals the formula exactly (it is an algebraic identity there).

### A9. Scenario grid [ESTABLISHED]

- **Inputs:** positions, snapshot, spot shocks (e.g., −10%…+10%), vol shocks (e.g., −10…+10 vol points) [PROJECT example ranges].
- **Process:** full revaluation on the grid; optional Taylor estimate on the same grid; error surface.
- **Outputs:** P&L matrix, Taylor error matrix.
- **Validation:** centre cell = 0; Taylor error → 0 near the centre at third order.

### A10. Infographic reproduction [ESTABLISHED arithmetic]

- **Inputs:** F1 fixture, `ConventionSet` with `vega_unit="vol_point"`, `theta_basis="calendar"`, multiplier 1.
- **Process:** compute every printed number plus the combined fixture of §9.4.
- **Validation:** exact equality with §9.4 golden values.

### A11. Parameter inference diagnostic [HEURISTIC; diagnostic only]

- **Inputs:** a set of quoted display Greeks without parameters.
- **Process:** §4.7 identities (gamma–theta and vega–gamma) and a consistency report (implied delta vs quoted delta).
- **Use:** detecting unit mistakes in vendor or spreadsheet Greeks. Never used to produce production Greeks.

---

## 7. Assumptions and Open Questions

### 7.1 Confirmed

1. The infographic's numbers and formulas are as transcribed in §4.1–§4.5.
2. [PROJECT] Library computes and stores **raw calculus Greeks**; display scaling only at the presentation edge; never persist display-scaled values.
3. [PROJECT] Theta sign: $\partial V/\partial t$ (trading convention), fixed at the API boundary.
4. [PROJECT] Dollar Greek definitions in §3.10 (delta dollars, gamma dollars per 1% move as $\tfrac12\Gamma(0.01S)^2$, vega per vol point, theta per day /365).
5. [PROJECT] Vectorized, deterministic code; numpy/scipy in core; no pandas in `models/`; Python 3.11+; tests run with `python -m pytest`.
6. [PROJECT] Common pricing contract `price(option, mkt, **params) -> PricingResult`; Phase 1 pricers shipped (per project notes: v0.2.0, 43 tests, opt-in Greeks) — exact API to be confirmed in repo.
7. [PROJECT] The option book is four-leg European FLEX structures on SPY; backend is Flask + SQL.
8. [PROJECT] Every stored number carries its measure; Greeks and implied vols are Q-measure quantities.
9. [PROJECT] No code is generated into the repo without the owner's conceptual sign-off.

### 7.2 Proposed (require validation)

1. ACT/365 calendar time for $\Delta t$ and theta per calendar day.
2. Vega displayed per vol point; rho per 1%.
3. Default attribution: Taylor Level B with Greeks at $t_0$, plus Shapley revaluation as the residual-free cross-check.
4. Sticky-strike vol convention (per-contract IV change) as default.
5. Self-consistent implied vols (backed out of marks with the same pricer) so that model revaluation equals mark change.
6. Step-wise default order time → spot → vol → rate.
7. Long-format `AttributionResult` and SQL table.
8. Attribution Phase 1 covers positions held over the whole period only.
9. Residual tolerance for "explained" status, e.g. $|\varepsilon| \le \max(\$X, 5\% \text{ of } |\text{actual}|)$ — thresholds to be set from historical data.
10. Charm formula as derived in §3.3 (pending finite-difference verification).

### 7.3 Unresolved

1. **Contract multiplier for SPY FLEX positions** (assumed 100; confirm from trade data).
2. **Source of marks and implied vols:** vendor IVs vs dlab-implied from marks; mid vs close vs model marks for FLEX (which may have no public quotes).
3. **Attribution frequency and timestamps:** end-of-day only, or intraday? Which close (4:00 pm vs 4:15 pm)?
4. **Weekend/holiday theta:** calendar decay over weekends (3-day Δt on Mondays) vs trading-day convention.
5. **Dividends:** continuous $q$ vs discrete SPY dividend schedule; how ex-date drops are attributed.
6. **Rates input:** flat rate vs curve; which curve (Treasury, OIS, box-spread rates — the project has previously argued for market box rates).
7. **Vol-move convention** for reporting (sticky-strike vs sticky-delta) — a policy question, not a math question.
8. **Model for FLEX Greeks:** BS with per-contract IV (proposed) vs a calibrated surface model (Heston/SABR, Phase 2). If a recalibrated model is used, the recalibration-vs-market decomposition [PROJECT] becomes mandatory.
9. **Intra-period events:** trades, expiries/rolls (outcome-period resets of buffer funds), assignments, corporate actions.
10. **Reporting level:** per leg, per four-leg structure, per fund, per NAV share; whether cash, fees, and financing are included.
11. **Existing SQL schema** for positions and marks (table names, keys) and the SQL driver used by the Flask service.
12. **Gamma dollar convention** shown to users (half-gamma P&L per 1% vs "1% gamma" delta change).
13. Repository file naming: project docs use kebab-case; this spec uses the requested `SPEC_` upper-case name.

---

## 8. Implementation Priorities

### Phase 1 — Minimal working implementation

**Deliverables**
- `ConventionSet` and `to_display`.
- BSM higher-order Greeks (vanna, volga, charm) added to the existing BS model or `greeks/bsm_higher_order.py`.
- `Equity` instrument; `GreekVector` extension (optional higher-order fields).
- `aggregate()` for one underlying and one fund.
- `taylor_attribution()` Level A and Level B, `"t0"` mode.
- `full_revaluation()` with BS.
- `examples/infographic.py` reproducing all printed numbers.
- Tests: `test_infographic_fixture.py`, `test_conventions.py`, `test_attribution_taylor.py` (basic), `test_greeks_bsm_higher_order.py`.
- One `#%%` sandbox script showing an end-to-end attribution for a synthetic four-leg structure.

**Acceptance criteria**
- All §9.4 golden values reproduced exactly.
- Analytic Greeks match central finite differences to the tolerances in §9.2.
- For a synthetic small move, Level B residual is smaller than Level A residual in the documented test cases, and both residuals are reported.
- All existing tests still pass (`python -m pytest`).

### Phase 2 — Mathematical and statistical validation

**Deliverables**
- Residual-order tests (§9.3), PDE identity tests, put–call Greek identity tests.
- `stepwise_attribution()` and `shapley_attribution()`.
- `gamma_theta_decomposition()`.
- `"avg"` Greek-evaluation mode with the no-double-counting rule.
- `numerical_greeks()` for non-BS models; cross-check vs analytic BS.
- Historical backtest script on real fund data (if provided): daily attribution over a historical window, explained-ratio statistics, residual distribution.

**Acceptance criteria**
- Shapley and step-wise components sum to full revaluation within 1e-10 relative.
- Residual-order test shows third-order scaling (ratio ≈ 8 when halving $\Delta S$, tolerance documented).
- Gamma + theta from Taylor equals the gamma–theta formula when $r=q=0$ (identity to 1e-12).
- Historical backtest: residual statistics reported; thresholds for "explained" proposed to the owner for sign-off.

### Phase 3 — Extensions, optimization, advanced features

**Deliverables**
- Multi-underlying, multi-fund aggregation; structure-level (four-leg) rollups; vega bucketing by expiry.
- Intra-period events: new trades, closed trades, expiries, dividends buckets.
- Sticky-delta / surface-consistent delta option (depends on roadmap Phase 2 calibration).
- Recalibration decomposition for model-based Greeks.
- Scenario grid with Taylor-error surface.
- SQL schema (raw Greeks per position/model/timestamp; attribution long table) and Flask endpoints (application layer).
- Performance: chunked vectorization for large books × scenario grids.
- Optional: FRTB-style attribution diagnostics (rank correlation and distribution tests between Taylor and revaluation P&L) — research item.

**Acceptance criteria**
- End-to-end run from SQL positions + snapshots to stored attribution rows, reproducible from stored inputs (deterministic).
- Fund-level totals equal sum of position rows for every component.
- Performance target agreed with owner (e.g., full-book daily attribution under N seconds) — [UNRESOLVED] number.

### Phase 4 — Research replication, visualization, reporting

**Deliverables**
- F4 reproduction (value curve with tangent deltas, captioned as illustrative).
- F3 sign table generated from computed Greeks.
- F5 attribution waterfall using the infographic's four colors.
- Taylor-vs-revaluation error heat map over spot×vol; residual time series; explained-vs-actual scatter.
- `docs/greek-attribution-reference.md` living reference file (layered explanation: executive summary, plain English, labeled equations, walkthrough, voice-friendly summary) with a CHANGELOG entry [PROJECT convention].
- Report export (CSV/JSON; HTML optional) from the app layer.

**Acceptance criteria**
- Every chart regenerates from code and fixtures with no hand-entered numbers.
- Charts that rest on assumed parameters say so in the caption.
- Reference doc reviewed and signed off by the owner.

---

## 9. Verification and Testing

### 9.1 Unit tests (by module)

| Module | Tests |
|---|---|
| conventions | raw→display→raw round trip; per-day theta = annual/365; vega per point = raw × 0.01; gamma dollar formula. |
| bsm greeks | finite-difference agreement; put–call identities; PDE identity; edge cases ($\tau\to0$, $\sigma\to0$, deep ITM/OTM); vectorized vs scalar loop equality. |
| aggregation | linearity; additivity; equity delta = share count; missing-value propagation. |
| taylor attribution | zero-move; pure-time move; pure-spot move; infographic fixture; `"avg"` mode does not double count gamma. |
| revaluation | telescoping; Shapley efficiency, symmetry, null factor; ordering dependence documented. |
| variance | gamma–theta identity. |

### 9.2 Numerical sanity checks (finite-difference verification)

Central differences with relative spot bump $h_S = 10^{-4} S$, vol bump $h_\sigma = 10^{-4}$, time bump one day (forward in $t$, i.e. backward in $\tau$), rate bump $10^{-4}$:

- $\Delta \approx [V(S+h_S) - V(S-h_S)]/(2h_S)$
- $\Gamma \approx [V(S+h_S) - 2V(S) + V(S-h_S)]/h_S^2$
- $\nu \approx [V(\sigma+h_\sigma) - V(\sigma-h_\sigma)]/(2h_\sigma)$
- $\Theta \approx [V(\tau - h_t) - V(\tau)]/h_t$ (sign: calendar forward)
- Vanna, volga, charm by the corresponding mixed/second differences.

Suggested tolerances: relative error < 1e-5 for first-order Greeks, < 1e-3 for second-order (FD noise), away from $\tau < 1$ day.

### 9.3 Invariants and identities

1. **Put–call Greek identities** (§3.4) to 1e-12.
2. **BS PDE:** $\Theta + bS\Delta + \tfrac12\sigma^2S^2\Gamma - rV = 0$ to 1e-10 (relative to $V$).
3. **Zero move:** $\Delta S = \Delta\sigma = \Delta r = 0$, $\Delta t>0$ ⇒ Taylor P&L = theta (+ charm·0) only.
4. **Linearity:** attribution scales with quantity; short = −long.
5. **Telescoping/efficiency:** step-wise and Shapley components sum exactly to full revaluation.
6. **Residual order:** with $\Delta\sigma = \Delta t = 0$, halving $\Delta S$ divides the Level A residual by ≈ 8 (third-order), for moderate $\tau$ (e.g., 0.25 y) and $\Delta S$ from 2% down to 0.25% of $S$.
7. **Equity exactness:** share P&L attribution = $E\,\Delta S$ with zero residual.
8. **Sign sanity:** long ATM call: $\Delta>0$, $\Gamma>0$, $\nu>0$, $\Theta<0$ (typical region only; §4.3 caveat).

### 9.4 Golden values from the infographic (fixture, multiplier 1, display units)

| Check | Computation | Expected | Tag |
|---|---|---|---|
| Portfolio delta | 100 × 0.50 | 50 | OBSERVED |
| P&L, S +\$1, delta only | 50 × 1 | +50 | OBSERVED |
| P&L, S −\$1, delta only | 50 × (−1) | −50 | OBSERVED |
| New delta after S +\$1 | 0.50 + 0.02 × 1 | 0.52 | OBSERVED |
| New portfolio delta | 100 × 0.52 | 52 | OBSERVED |
| Portfolio vega | 100 × 0.15 | 15 (\$ per vol point) | OBSERVED |
| P&L, σ +1 vol point | 15 × 1 | +15 | OBSERVED |
| P&L, σ −1 vol point | 15 × (−1) | −15 | OBSERVED |
| Portfolio theta | 100 × (−0.08) | −8 (\$ per day) | OBSERVED |
| P&L, S +\$1, delta + gamma | 100 × (0.50 + ½·0.02·1) | +51 | INFERRED (finding F-1) |
| P&L, S −\$1, delta + gamma | 100 × (−0.50 + ½·0.02·1) | −49 | INFERRED (finding F-1) |
| Combined fixture: ΔS = +\$1, Δσ = +1 vol pt, Δt = 1 day | 100 × (0.50 + 0.01 + 0.15 − 0.08) | +58 | PROPOSED fixture |
| Raw vega per option implied by panel | 0.15 / 0.01 | 15 | INFERRED (F-2) |
| Literal-units trap | 100 × 0.15 × 0.01 | 0.15 (wrong) | Test must assert the library never produces this |

### 9.5 Benchmark example (pricer golden values)

Computed for this spec with BSM, $S=49$, $K=50$, $r=0.05$, $q=0$, $\sigma=0.20$, $\tau=20/52$ (a widely used textbook example, Hull's Greek-letters chapter; edition not verified):

| Quantity | Value (raw) |
|---|---|
| Call price | 2.4005 |
| Delta | 0.5216 |
| Gamma | 0.06554 |
| Vega | 12.105 (per 1.00 σ) → 0.121 per vol point |
| Theta | −4.3053 per year → −0.01180 per calendar day |
| Rho | 8.9070 |

The commonly quoted textbook values (delta ≈ 0.522, gamma ≈ 0.066, vega ≈ 12.1, theta ≈ −4.31/yr, rho ≈ 8.91) agree to the printed precision; the coding agent should recompute these independently and, if possible, confirm against the book before freezing them as golden values.

### 9.6 Taylor accuracy reference (illustrative, computed for this spec)

Using the inferred infographic parameters ($S=K=100$, $r=q=0$, $\sigma=0.540$, $\tau=0.139$ y), 100 units, $\Delta t$ = 1 calendar day:

| ΔS | Δσ | Full reval | Level A (4-term) | Level B (adds vanna, volga) |
|---|---|---|---|---|
| +1 | 0 | 47.03 | 47.11 | 47.11 |
| +1 | +0.01 | 61.73 | 61.90 | 61.97 |
| +5 | +0.01 | 300.66 | 301.59 | 301.96 |
| −10 | 0 | −445.10 | −449.39 | −449.39 |
| −10 | +0.05 | −384.01 | −375.46 | −379.19 |

Observations: (1) these use BS delta ≈ 0.54, not the printed 0.50, so they are not the infographic's numbers; (2) adding vanna/volga does not always reduce the residual, because omitted terms (speed, vol-dependence of theta, charm·Δt) can offset; (3) large spot moves produce residuals of several dollars per \$450 — the reason revaluation methods are required alongside Taylor. These figures are a sanity reference, not golden values; regenerate them in tests rather than hard-coding.

### 9.7 Situations where exact replication is impossible

- The infographic's underlying parameters ($\tau$, $\sigma$, $r$, $q$) are not given; its delta is inconsistent with its other Greeks under BS (§4.7). Pricer outputs cannot match all four printed Greeks simultaneously.
- F4 is schematic with no scale; only qualitative reproduction is possible.
- Real-book validation requires historical positions, marks, and implied vols for the FLEX book, which are not part of this conversation.
- If FLEX marks come from a vendor model with an undisclosed methodology, residuals will include vendor-model differences that cannot be separated without the vendor's model.

---

## 10. Coding Agent Handoff

### 10.1 Recommended execution order

0. **Read the repository first.** Confirm the real APIs of `dlab.core` (Option, Market, PricingResult, GreekVector), `dlab.models.black_scholes`, and `dlab.vol.implied`. Note any divergence from this spec. Report back before writing code.
1. **Checkpoint: human sign-off** on §10.4 decisions (at minimum items 1–5). Do not generate repo code before sign-off.
2. Implement `ConventionSet` + `to_display` + tests.
3. Extend `GreekVector` (optional higher-order fields, backward compatible) + BSM vanna/volga/charm + finite-difference tests.
4. Implement `examples/infographic.py` + `test_infographic_fixture.py` (golden values §9.4).
5. Implement `Equity` instrument and `aggregate()` + tests.
6. Implement `taylor_attribution()` (Level A/B, `"t0"`) and `full_revaluation()` + tests.
7. Sandbox `#%%` script: end-to-end synthetic four-leg structure attribution. **Checkpoint: owner review of outputs.**
8. Phase 2: step-wise, Shapley, gamma–theta, `"avg"` mode, `numerical_greeks()`, invariant tests.
9. Phase 2: historical backtest (only if the owner provides data and confirms §7.3 items 1–6).
10. Phase 3: events, multi-fund, scenario grid, SQL/Flask layer (app side), performance.
11. Phase 4: visualizations and the living reference doc with CHANGELOG entry.

### 10.2 Critical dependencies

- Existing `dlab` BS pricer and implied-vol solver (Phase 1).
- Owner decisions on conventions (§10.4).
- For Phase 2 backtest and Phase 3: access to positions, marks, IVs, rates, dividends (SQL schema).
- For sticky-delta and model-based Greeks: roadmap Phase 2 calibration (smile surfaces).

### 10.3 Major technical risks

1. **Unit mixing** (raw vs display vega/theta) producing 100× or 365× errors silently — mitigated by the conventions layer and the literal-units trap test.
2. **Theta sign and time basis** errors (∂/∂T vs ∂/∂t; calendar vs trading) — known historical bug class in this project.
3. **Double counting gamma** in `"avg"` mode.
4. **Short-dated / expiring options** where Taylor breaks down — must route to revaluation and flag.
5. **Inconsistent vol inputs** (vendor IV vs mark-implied IV) inflating residuals.
6. **Recalibration noise** masquerading as P&L components when model Greeks come from daily refits.
7. **Breaking the existing `GreekVector` API** — extensions must be optional and backward compatible; all 43 existing tests must keep passing.
8. **Order dependence** in step-wise attribution misread as economic meaning.

### 10.4 Decisions requiring human review

1. Default theta basis (calendar /365 vs trading /252) and weekend treatment.
2. Default vol-move convention (sticky-strike vs sticky-delta).
3. Default attribution method for reports (Taylor Level B + residual, Shapley, or both side by side).
4. Gamma dollar convention shown to users.
5. Source of marks and implied vols for FLEX options; mid vs close; vendor vs dlab-implied.
6. Contract multiplier and dividend treatment for SPY FLEX.
7. Rates curve source.
8. Residual tolerance thresholds for "explained" status.
9. Reporting hierarchy (leg / structure / fund / NAV share) and whether cash, fees, and financing are in scope.
10. File naming and location of this spec in the repo.

### 10.5 Implementation checklist

- [ ] Repo API inspected; divergences reported.
- [ ] §10.4 decisions 1–5 signed off.
- [ ] `ConventionSet` + display conversion + tests.
- [ ] `GreekVector` extended (backward compatible); existing tests green.
- [ ] BSM vanna, volga, charm implemented; FD-verified.
- [ ] Infographic fixture reproduces all §9.4 values; literal-units trap test present.
- [ ] Equity instrument + aggregation + tests.
- [ ] Taylor attribution Level A/B + residual + tests (zero-move, linearity, residual order).
- [ ] Full revaluation + self-consistent IV option.
- [ ] Sandbox end-to-end script reviewed by owner.
- [ ] Step-wise and Shapley attribution; telescoping/efficiency tests.
- [ ] Gamma–theta decomposition; identity test.
- [ ] `"avg"` mode with no gamma double counting; test.
- [ ] Numerical Greeks for non-BS models.
- [ ] Edge-case routing (expiry in period, tiny τ, IV solve failure) with flags.
- [ ] Scenario grid with Taylor error surface.
- [ ] SQL schema + Flask endpoints (app layer) — after schema decisions.
- [ ] Visualizations (F3, F4, F5 reproductions; heat map; residual series).
- [ ] `docs/greek-attribution-reference.md` + CHANGELOG entry.

### 10.6 Definition of completion

The work is complete when:

1. Every number printed on the infographic is reproduced by code from the fixture, with the documented unit conventions, and tested.
2. For any set of positions held over a period and two market snapshots, the library returns per-position and aggregated attribution by Taylor (with residual) and by at least one residual-free revaluation method, with the convention set, method, and measure recorded on every result.
3. All identities in §9.3 pass in CI via `python -m pytest`, and all pre-existing tests still pass.
4. Edge cases (expiry in period, very short-dated options, missing or unsolvable IVs) are flagged rather than silently mis-attributed.
5. The owner has signed off on the convention decisions and reviewed an end-to-end run on either synthetic or real four-leg structures.
6. The living reference document and CHANGELOG entry are in the repo.

---

## Changelog

- **0.1.0 (2026-11-22):** Initial draft from the Greek-attribution infographic and existing `dlab` project documents. No code generated.
