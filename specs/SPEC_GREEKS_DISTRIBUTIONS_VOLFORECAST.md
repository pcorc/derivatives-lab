# SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST.md
## Technical Implementation Specification — Higher-Order Greeks, Greek-P&L Identification, Distribution Pricing Lab, Volatility-Forecasting Lab

| Field | Value |
|---|---|
| Target repo | `derivatives-lab` (package `dlab`, Python 3.11+, `src/` layout) |
| Status | **DRAFT — PENDING SIGN-OFF. No code to be generated until Patrick approves §7 "Decisions requiring human review".** |
| Drafted | 2026-11-22 |
| Pillars touched | Q-pricing pillar (`greeks`, `distributions`), P-forecasting pillar (`volforecast`), the seam (`attribution`, forecast→price bridge) |
| Companion specs | `SPEC_black_scholes_1973.md` (audit of existing BS Greeks — **dependency**), `SPEC_variance_swaps.md`, `SPEC_ROUGH_VOLATILITY.md`, `SPEC_DEFINED_OUTCOME_STRUCTURES.md` |
| Companion references | `docs/stochastic-volatility-models.md` §4 (ARCH/GARCH theory), `merton_1973_reference.md` (integrated-variance hook), `p_vs_q_measures_reference.md` (GARCH as P-machine; VRP monitor), `heston_1993_reference.md` (variance-matched comparison methodology), `docs/option-pricing-models.md` |

> **Reading guide for the coding agent.** This document has four work tracks that share one substrate:
> - **Track G — Greeks engine & visualization** (closed-form + numerical higher-order Greeks, unit/display layer, surfaces).
> - **Track A — Attribution & identification** (Taylor P&L explain with cross terms; the "is your gamma P&L really vega?" challenge).
> - **Track D — Distribution lab** (price the same European option under different terminal return laws; trace cause → effect).
> - **Track V — Volatility-forecasting lab** (ARCH, GARCH, GJR, EGARCH, APARCH, EWMA, DCC; trace cause → effect into prices and Greeks).
>
> Track G is a hard dependency of A, D, V. Tracks D and V share the standardized-innovation-law module (§5.3). Every number produced must carry a **measure label** (`"Q"`, `"P"`, `"P-forecast"`, `"Q-model:<law>"`) — this is a standing repo rule.

---

## 1. Project Objective

### 1.1 Problem being solved

Patrick's desk runs defined-outcome (buffer/cap) funds built from four-leg European FLEX option packages on SPY, plus equity and option books whose exposures are aggregated via a Flask/SQL backend. `dlab` Phase 1 (v0.2.0, 43 tests) ships pricers with opt-in first-order Greeks. Four gaps motivate this spec:

1. **Second- and third-order risk is invisible.** A book that is delta-hedged is not vol-hedged (vanna, volga) or time-hedged (charm, veta). The desk needs these computed, scaled to tradable units (vol points, sessions, $ and futures-equivalent contracts), and visualized over spot × time-to-expiry grids.
2. **The standard Greek P&L decomposition may be mis-identified at the daily horizon.** A 2026 paper (Willeboordse, *Does Gamma Survive the Close?*) reports that the daily $\tfrac12\Gamma_{BS}(\Delta S)^2$ "gamma P&L" term loads primarily on vega contamination from negative spot–implied-vol comovement. Any strategy evaluation that credits returns to "convexity" must pass an explicit identification check. The desk wants a tool to challenge its own strategies against this failure mode.
3. **Distributional assumptions drive prices, smiles and Greeks, but the causal chain is not visualized.** Patrick wants a "probability distribution folder" showing how derivative values change when the terminal return law changes (normal → fat-tailed → jump mixture → …), anchored to the classic "relationships among common distributions" chart.
4. **Volatility-forecast model choice drives P-side vol estimates, which flow into fair-value, VRP and hedge sizing.** Patrick wants the same cause → effect view across seven conditional-volatility models.

### 1.2 Underlying theory (summary; full math in §3)

- **Greeks** are partial derivatives of an option value $V(S,\sigma,t;\,K,T,r,b)$. Second-order Greeks are the derivatives of first-order exposures: Gamma $\partial^2V/\partial S^2$, Vanna $\partial^2V/\partial S\partial\sigma$, Volga $\partial^2V/\partial\sigma^2$, Charm $\partial^2V/\partial S\partial t$, Veta $\partial^2V/\partial\sigma\partial t$.
- **Taylor P&L explain**: $\Delta V \approx \Delta\,\Delta S + \tfrac12\Gamma(\Delta S)^2 + \nu\,\Delta\sigma + \Theta\,\Delta t$ + cross terms. The expansion is an algebraic identity up to the remainder; what can fail is the *economic interpretation* of each term when regressors comove (e.g. $\mathrm{Corr}(\Delta S,\Delta\sigma)<0$).
- **Risk-neutral pricing under an arbitrary law**: $V = e^{-r\tau}\mathbb E^{\mathbb Q}[\text{payoff}(S_T)]$ with $S_T = F\,e^{X}$ and $\mathbb E^{\mathbb Q}[e^X]=1$ (martingale condition). Changing the law of $X$ at fixed variance changes the skew/kurtosis of $S_T$, hence the implied-vol smile and every Greek.
- **Conditional-volatility (GARCH-family) models** are P-measure forecasting machines: they describe how variance responds to past shocks. Their forecast variance can be integrated over an option's life and plugged into Black-Scholes (Merton 1973 integrated variance), producing a **P-forecast valuation** — not an arbitrage-free Q price — whose gap to market implied variance is the variance risk premium.

### 1.3 What the Python implementation must accomplish

| # | Capability | Track |
|---|---|---|
| C1 | Vectorized closed-form generalized-BSM Greeks through third order (Δ, Γ, ν, Θ, ρ, vanna, volga, charm, veta, speed, zomma, color, ultima) with documented sign/time conventions | G |
| C2 | Model-agnostic finite-difference Greek engine (any `dlab` pricer, incl. cross derivatives) | G |
| C3 | Display/units layer: per vol point, per session/day, dollar Greeks, futures-equivalent contracts, hedge-flow sign convention | G |
| C4 | Greek surfaces over (S × τ) and (S × σ) grids for a single option, a position, or a multi-leg package | G |
| C5 | Full second-order Taylor P&L explain with cross terms and residual; "shadow" (smile-adjusted) Greeks | A |
| C6 | Identification diagnostics for gamma/vega/theta/delta channels across horizons; synthetic lab to demonstrate contamination | A |
| C7 | Distribution catalog + relationship graph (the Image-1 chart) with simulation-verified edges | D |
| C8 | European pricer under any admissible log-return law, variance-matched and martingale-corrected; implied-vol smile; Greeks | D |
| C9 | Seven conditional-volatility models: fit (QMLE), filter, forecast, simulate, news-impact curve; DCC for multivariate | V |
| C10 | Forecast evaluation (QLIKE, MSE, Diebold-Mariano, Mincer-Zarnowitz) | V |
| C11 | Forecast → integrated variance → P-forecast valuation & Greeks; VRP vs market IV | V |
| C12 | Visualization suite reproducing/extending every figure in §4 | all |

### 1.4 Intended users, inputs, outputs

- **Users:** Patrick (desk lead, Python/Flask/SQL, non-beginner), his small team, research use. Primary consumption in PyCharm Scientific Mode (`#%%` cells), notebooks, and later Flask endpoints.
- **Inputs:** option contract specs and market state (existing `dlab.core` `Option`, `Market`); grids; return time series (daily, possibly intraday); option quote/trade panels with IV; multi-asset return panels (DCC).
- **Outputs:** `PricingResult`/`GreekVector`-compatible arrays; surface objects; attribution tables; identification reports; fitted model objects with forecasts; matplotlib/plotly figures; all tagged with measure and units.

---

## 2. Research and Source Material

### 2.1 Source inventory and review status

Legend — **R** = content read in full during this work; **S** = only a summary/abstract/snippet read; **N** = cited from general knowledge, *not reviewed*; must be verified before being treated as authoritative.

| ID | Source | Status | What it contributes | Notes |
|---|---|---|---|---|
| S1 | Image 1: "Relationships among common distributions" chart (screenshot, no caption) | R (image) | 28 distribution nodes/edges: transformations (solid), limits (dashed), closure self-loops | **Attribution inferred, not confirmed:** visually matches the figure in Casella & Berger, *Statistical Inference* (2nd ed., 2002), adapted from L. Leemis (1986), "Relationships among common univariate distributions," *The American Statistician* 40(2). Parameterization inconsistency flagged in §4.1. |
| S2 | Image 2: Helvia Capital, "The Oyster — One option, three hedges, one life" | R (image) | Volga/Vanna/Charm surfaces for a dealer short 1,000 S&P 500 options, K = 7,500, IV 18%, Black-Scholes, no rates; "vega-to-gamma flip" ≈ 4 sessions before expiry | States source "GMTT proprietary flow analytics; market data IBKR"; descriptive only. |
| S3 | "The Vega-to-Gamma Flip," SSRN 7679718 (cited on Image 2) | **N** | Claimed basis for the ~4-session flip | Web search did not locate it. Content unknown. No method may be attributed to it. |
| S4 | Image 3: infographic "ARCH … DCC-GARCH" (author unknown) | R (image) | Seven model equations, qualitative mini-charts, usage taxonomy | GJR equation in image has a rendering defect ("β σ̊_{t−1}"); read as $\beta\sigma^2_{t-1}$. |
| S5 | User-pasted text on second-order Greeks (Gamma, Vanna, Volga, Charm, Veta) and dealer-hedging narrative ("months out volga, weeks out vanna, last sessions charm"; "one vol point ≈ 25,000 ES contracts of hedging, one session ≈ 21,000" on the S&P book at the 10 Nov close) | R | Definitions; regime narrative; book-level figures | Unattributed social-media text. Book-level figures are proprietary (GMTT); **not reproducible**. |
| S6 | Willeboordse, F. H. (2026), *Does Gamma Survive the Close?*, *Finance Research Letters*, Article 110281. https://www.sciencedirect.com/science/article/pii/S1544612326008093 | **S** | Empirical failure of daily $\tfrac12\Gamma_{BS}(\Delta S)^2$ as a convexity measure; vega contamination via negative spot–IV comovement; horizon-specific Greek identification | Full text not accessible (publisher blocked fetch). Read: highlights/abstract snippets, Harbourfront Quant summary (https://harbourfrontquant.substack.com/p/does-gamma-p-and-l-really-measure), user-pasted LinkedIn summary. Exact estimators, bucketing, IV source and exposure-ratio definition are **unknown** (§7.3). |
| S7 | Project file `greek_attribution_template.png` ("The Greeks Explained Through a Real Options Portfolio") | R | Combined P&L approximation $\Delta V\approx\Delta\Delta S+\tfrac12\Gamma\Delta S^2+\nu\Delta\sigma+\Theta\Delta t$; toy portfolio (long 100 calls, K=S=100, Δ 0.50, Γ 0.02, ν 0.15/vol-pt, Θ −0.08/day) | Toy numbers are approximately BS-consistent (≈ σ 52.5%, T ≈ 52 days) except Δ (BS gives ≈0.54 at those inputs). Treat as illustrative. |
| S8 | Haug, E. G. (2007), *The Complete Guide to Option Pricing Formulas*, 2nd ed., McGraw-Hill, Ch. 2 (generalized BSM Greeks) | **N** | Closed forms for higher-order Greeks | Formulas in §3.2 were **checked numerically against central finite differences during drafting** (one parameter point, $b\ne r$, call and put). Agent must re-verify over a grid (§9). |
| S9 | Engle (1982) ARCH, *Econometrica* 50(4); Bollerslev (1986) GARCH, *J. Econometrics* 31; Glosten-Jagannathan-Runkle (1993), *J. Finance* 48(5); Nelson (1991) EGARCH, *Econometrica* 59(2); Ding-Granger-Engle (1993) APARCH, *J. Empirical Finance* 1(1); J.P. Morgan/Reuters (1996) *RiskMetrics Technical Document* (EWMA, λ = 0.94 daily); Engle (2002) DCC, *J. Bus. Econ. Stat.* 20(3) | **N** | Original model papers for Image 3 | Equations used are those **as printed in Image 3**; original papers not reviewed. |
| S10 | Patrick's existing GARCH volatility repository (studied in an earlier session) | S (prior session summary) | ADF/KPSS → ARIMA/Ljung-Box → Engle LM → GARCH(p,q) BIC grid; GARCH(1,1) BIC-optimal on S&P simple returns ×100 | ×100 return scaling changes ω's units. Integration vs re-implementation is an open decision. |
| S11 | Existing `dlab` docs: `stochastic-volatility-models.md` §4; `merton_1973_reference.md` (Eq. 38 integrated variance); `p_vs_q_measures_reference.md` (GARCH = P-machine; VRP monitor); `heston_1993_reference.md` (variance-matched comparisons; ρ owns skew, σ_v owns smile curvature) | R (project files) | House conventions and conceptual seams | — |

### 2.2 Proposed extensions drawn from literature *not* discussed in the source material

These are established methods the agent may need, but they were not part of the screenshots or discussion and were **not reviewed**. Each is gated as Phase 3 or later and requires human sign-off.

| Ref | Method | Use here |
|---|---|---|
| Duan (1995), "The GARCH option pricing model," *Math. Finance* 5(1) | Locally risk-neutral valuation (LRNVR) of GARCH → Q-dynamics, MC pricing | Q-pricing under GARCH (Track V extension) |
| Heston & Nandi (2000), *Rev. Fin. Stud.* 13(3) | Closed-form GARCH option price | Same; cross-check |
| Madan, Carr & Chang (1998), *Eur. Finance Rev.* 2 | Variance Gamma (Gamma-subordinated BM) | Track D law (links to chart's Gamma node) |
| Barndorff-Nielsen (1997), *Scand. J. Stat.* 24 | Normal Inverse Gaussian | Track D law |
| Fang & Oosterlee (2008), *SIAM J. Sci. Comput.* 31(2) | COS method | Fast CF-based pricing for Track D |
| Cassidy, Hamp & Ouyed (2010), log-Student-t pricing ("Gosset formula") | Truncated-t pricing | Resolves infinite call value under log-t |
| Hansen (1994) skew-t; Patton (2011) robust loss functions (QLIKE); Diebold & Mariano (1995); Engle & Sheppard (2001) DCC multi-step approximation | Innovations, evaluation, DCC forecasting | Track V |
| Practitioner "shadow gamma" / smile-adjusted Greeks | $\Gamma + 2s\,\text{Vanna} + s^2\,\text{Volga}$ under a spot-vol beta | Track A (our derivation, §3.6) |
| Daviaud (2024) "Rethinking P&L attribution for options," *Risk*; Herrmann & Muhle-Karbe (2017) delta-vega hedging | Alternative attribution frameworks | Background only; surfaced by search, not reviewed |

### 2.3 Established findings vs. our interpretations

| Statement | Classification |
|---|---|
| Closed-form generalized-BSM Greeks (§3.2) | Established (standard calculus; numerically verified in drafting) |
| GARCH-family recursions and their stationarity/positivity conditions (§3.9) | Established |
| Taylor expansion of $V$ is an identity up to remainder | Established |
| Daily $\tfrac12\Gamma_{BS}(\Delta S)^2$ recovers empirical gamma poorly; correlation −0.25 to −0.47; vega contamination via leverage effect | **Reported empirical finding (S6)**, not independently verified |
| Contamination operates through the vanna/volga cross terms under a spot–vol beta (§3.6) | **Our interpretation**, consistent with but not taken from S6 |
| Vega-to-gamma flip ≈ 4 sessions | **Claim from S2/S3**, method unknown |
| Flip criterion $\tau^* = \sigma\sqrt{\Delta t}/(2\sigma_\sigma)$ (§3.5.3) | **Our proposed heuristic** |
| Variance-matched, martingale-corrected comparison across laws (§3.8) | Proposed design choice (methodology mirrors Heston 1993 §3's variance-matched BS comparisons) |
| Forecast-integrated-variance → BS value | Established mechanics (Merton 1973 integrated variance), but the output is a **P-forecast valuation, not a Q price** |

---

## 3. Mathematical Framework

### 3.1 Conventions (apply everywhere)

| Symbol | Meaning | Unit / convention |
|---|---|---|
| $S$ | spot of underlying | price units (index points or $) |
| $K$ | strike | same as $S$ |
| $t$ | calendar time | years |
| $T$ | expiry | years |
| $\tau = T-t$ | time to expiry | years; **library input** |
| $r$ | continuously-compounded risk-free rate | per year |
| $b$ | cost of carry ($b=r-q$ stock/index; $b=0$ futures/Black-76; $b=r-r_f$ FX) | per year |
| $\sigma$ | Black-Scholes (implied) volatility | decimal per $\sqrt{\text{year}}$ (0.18 = 18%) |
| $V$ | option value per unit underlying | price units |
| $\phi,\ N$ | standard normal pdf, cdf | — |
| $\omega_{cp}$ | $+1$ call, $-1$ put | — |

**Time-derivative convention (must be documented at the API boundary):** all library time-Greeks are **calendar-time derivatives** $\partial/\partial t = -\partial/\partial\tau$. Thus $\Theta<0$ for a long vanilla in the usual case, and Charm $=\partial\Delta/\partial t$, Veta $=\partial\nu/\partial t$, Color $=\partial\Gamma/\partial t$.

**Raw calculus in the library, display scaling at the edge** (standing `dlab` rule). Raw Greeks are per unit of each variable (per 1.00 of $\sigma$, per 1 year). The display layer (§3.3) converts.

### 3.2 Generalized Black-Scholes-Merton closed forms

$$
d_1 = \frac{\ln(S/K) + (b + \tfrac12\sigma^2)\tau}{\sigma\sqrt\tau},\qquad d_2 = d_1 - \sigma\sqrt\tau,\qquad e_b \equiv e^{(b-r)\tau}
$$

$$
V = \omega_{cp}\left[S e_b N(\omega_{cp} d_1) - K e^{-r\tau} N(\omega_{cp} d_2)\right]
$$

**First order**

| Greek | Formula | Intuition |
|---|---|---|
| Delta $\Delta=\partial V/\partial S$ | call $e_b N(d_1)$; put $e_b[N(d_1)-1]$ | hedge ratio |
| Gamma $\Gamma=\partial^2V/\partial S^2$ | $e_b\,\phi(d_1)/(S\sigma\sqrt\tau)$ (call = put) | delta's sensitivity to spot; rebalancing cost |
| Vega $\nu=\partial V/\partial\sigma$ | $S e_b\phi(d_1)\sqrt\tau$ (call = put) | value per unit vol |
| Theta $\Theta=\partial V/\partial t$ | call: $-\dfrac{S e_b\phi(d_1)\sigma}{2\sqrt\tau} - (b-r)S e_b N(d_1) - rKe^{-r\tau}N(d_2)$; put: $-\dfrac{S e_b\phi(d_1)\sigma}{2\sqrt\tau} + (b-r)S e_b N(-d_1) + rKe^{-r\tau}N(-d_2)$ | decay; calendar-time |
| Rho $\partial V/\partial r$ | call $\tau K e^{-r\tau}N(d_2)$, put $-\tau K e^{-r\tau}N(-d_2)$ (for $b$ held fixed; if $b=r-q$ moves with $r$ the agent must expose both variants) | rate exposure |

**Second order (the five named in the brief)**

| Greek | Definition | Closed form | Intuition |
|---|---|---|---|
| Gamma | $\partial^2V/\partial S^2$ | above | convexity engine |
| Vanna | $\partial^2V/\partial S\partial\sigma=\partial\Delta/\partial\sigma=\partial\nu/\partial S$ | $-e_b\phi(d_1)\,d_2/\sigma \;=\; \dfrac{\nu}{S}\left(1-\dfrac{d_1}{\sigma\sqrt\tau}\right)$ (call = put) | vol move changes the hedge without spot moving |
| Volga (Vomma) | $\partial^2V/\partial\sigma^2=\partial\nu/\partial\sigma$ | $\nu\, d_1 d_2/\sigma$ (call = put) | vega is not constant; ≥ 0 in the wings ($d_1d_2>0$), slightly < 0 near ATM |
| Charm | $\partial^2V/\partial S\,\partial t=\partial\Delta/\partial t$ | call: $-e_b\left[\phi(d_1)\left(\dfrac{b}{\sigma\sqrt\tau}-\dfrac{d_2}{2\tau}\right)+(b-r)N(d_1)\right]$; put: $-e_b\left[\phi(d_1)\left(\dfrac{b}{\sigma\sqrt\tau}-\dfrac{d_2}{2\tau}\right)-(b-r)N(-d_1)\right]$ | hedge drifts with time alone |
| Veta | $\partial^2V/\partial\sigma\,\partial t=\partial\nu/\partial t$ | $\nu\left[(r-b)+\dfrac{b\,d_1}{\sigma\sqrt\tau}-\dfrac{1+d_1d_2}{2\tau}\right]$ (call = put) | vega bleeds as expiry nears |

**Third order ("all the other Greeks" — Phase 3 for visualization, Phase 1 for the formulas)**

| Greek | Definition | Closed form |
|---|---|---|
| Speed | $\partial\Gamma/\partial S$ | $-\dfrac{\Gamma}{S}\left(1+\dfrac{d_1}{\sigma\sqrt\tau}\right)$ |
| Zomma | $\partial\Gamma/\partial\sigma$ | $\Gamma\,\dfrac{d_1d_2-1}{\sigma}$ |
| Color | $\partial\Gamma/\partial t$ | $\Gamma\left[(r-b)+\dfrac{b\,d_1}{\sigma\sqrt\tau}+\dfrac{1-d_1d_2}{2\tau}\right]$ |
| Ultima | $\partial^3V/\partial\sigma^3$ | $\dfrac{\text{Volga}}{\sigma}\left(d_1d_2-\dfrac{d_1}{d_2}-\dfrac{d_2}{d_1}-1\right)$ (singular where $d_1d_2=0$; fall back to FD) |

> **Verification performed during drafting** (S=100, K=105, τ=0.4, r=0.05, b=0.03, σ=0.25): vanna, volga, charm (call & put), veta, speed, zomma, color, ultima all matched central finite differences to ≥5 significant figures, **with the time-Greeks equal to $+\partial/\partial t = -\partial/\partial\tau$** as stated above. Any implementation returning the opposite sign has adopted $\partial/\partial\tau$ and must be relabeled.

**Identities the implementation must satisfy (used as tests, §9):**

1. Schwarz symmetry: $\partial_S\nu = \partial_\sigma\Delta$ (vanna two ways).
2. $\nu = \Gamma S^2\sigma\tau$ (strike-independent BSM identity).
3. BSM PDE: $\Theta + bS\Delta + \tfrac12\sigma^2S^2\Gamma - rV = 0$.
4. Call–put: Γ, ν, vanna, volga, veta, speed, zomma, color equal for same $(K,T)$; charm differs only via the $(b-r)$ term (equal when $b=r$, e.g. the Helvia "no rates" case).
5. Homogeneity (degree-1 in $(S,K)$): $S^2\Gamma = K^2\,\partial^2V/\partial K^2$.

**Boundary conditions / numerical edge cases:** $\tau\to0$: Γ, vanna, charm, color, speed diverge like $\tau^{-1/2}$ to $\tau^{-3/2}$ at $S=K$ and vanish elsewhere → clamp $\tau\ge\tau_{\min}$ (proposed $\tau_{\min}$ = 1 minute in years) and return the limiting values (0) away from the strike, `NaN`-free; $\sigma\to0$: same treatment; deep ITM/OTM: use `scipy.special.ndtr`/`log_ndtr` for tail stability.

### 3.3 Display / units layer (raw → tradable)

Let $q$ = signed number of option contracts (dealer short 1,000 ⇒ $q=-1000$), $m_o$ = option contract multiplier (SPX = 100), $m_f$ = futures multiplier (ES = 50), $A$ = sessions per year (proposed 252; §7).

| Display quantity | Formula |
|---|---|
| Position delta (index units) | $D = q\,m_o\,\Delta$ |
| Futures-equivalent delta | $D/m_f$ contracts |
| Dollar delta | $D\cdot S$ |
| Dollar gamma per 1% move | $q\,m_o\,\Gamma\,S^2\cdot 0.01^2/2$ (P&L of a 1% move from Γ) — also expose $q\,m_o\Gamma S\cdot 0.01$ (Δ change per 1%) |
| Vega per vol point | $q\,m_o\,\nu\cdot 0.01$ |
| Volga, $ of vega-per-vol-pt per vol pt | $q\,m_o\,\text{Volga}\cdot 0.01\cdot 0.01$ |
| Vanna, futures per vol point | $q\,m_o\,\text{Vanna}\cdot 0.01/m_f$ |
| Charm, futures per session | $q\,m_o\,\text{Charm}\cdot (1/A)/m_f$ |
| Veta, $ vega-per-vol-pt per session | $q\,m_o\,\text{Veta}\cdot 0.01/A$ |
| Theta per session / per calendar day | $q\,m_o\,\Theta/A$ or $/365$ |

**Hedge-flow sign convention (proposed, must be signed off):** the hedge trade required to restore delta-neutrality after a factor move $dx$ is
$$\text{Flow}_x = -\frac{\partial D}{\partial x}\,dx\;/\;m_f \quad\text{(futures contracts; + = buy)}.$$
"Flow per +1 vol point" uses $dx=+0.01$ on σ; "flow per session" uses $dx=+1/A$ on $t$. Helvia's "green = dealers buy futures as vol (vanna) or time (charm) moves on" is interpreted as $\text{Flow}>0$, but the direction of the vol move behind their coloring is not stated (§7.3).

### 3.4 Taylor P&L explain (full second order)

Over an interval with increments $(\Delta S, \Delta\sigma, \Delta t)$:
$$
\Delta V = \underbrace{\Delta\,\Delta S}_{\text{delta}} + \underbrace{\tfrac12\Gamma(\Delta S)^2}_{\text{gamma}} + \underbrace{\nu\,\Delta\sigma}_{\text{vega}} + \underbrace{\Theta\,\Delta t}_{\text{theta}} + \underbrace{\text{Vanna}\,\Delta S\,\Delta\sigma}_{\text{vanna}} + \underbrace{\tfrac12\text{Volga}(\Delta\sigma)^2}_{\text{volga}} + \underbrace{\text{Charm}\,\Delta S\,\Delta t}_{\text{charm}} + \underbrace{\text{Veta}\,\Delta\sigma\,\Delta t}_{\text{veta}} + \tfrac12\tfrac{\partial^2V}{\partial t^2}(\Delta t)^2 + \varepsilon
$$
with all Greeks evaluated at the start state, and optionally $\Delta r$, $\Delta b$ (rho) terms. The four-term version in `greek_attribution_template.png` is the truncation that drops all cross terms. **Residual** $\varepsilon$ = full revaluation $V(S_1,\sigma_1,t_1)-V(S_0,\sigma_0,t_0)$ minus the sum of included terms. The implementation must always report the residual and the truncation level used.

Delta-hedged portfolio: $\Pi = V - \Delta_0 S$ (financing at $r$ over $\Delta t$ added explicitly), so $\Delta\Pi$ removes the first term.

### 3.5 Delta-hedged P&L, horizon scaling, and the vega-to-gamma flip

**3.5.1 Classical result (established; quoted in S6's snippets).** Under continuous delta-hedging at implied vol $\sigma_I$ with $\sigma_I$ constant, cumulative hedged P&L $= \tfrac12\int_0^T \Gamma S^2(\sigma_R^2-\sigma_I^2)\,dt$, where $\Gamma S^2$ is cash gamma.

**3.5.2 Horizon scaling (established heuristic).** For diffusive $S$ and σ: $\Delta S\sim O(\sqrt{\Delta t})$, $\Delta\sigma\sim O(\sqrt{\Delta t})$, so delta and vega terms are $O(\sqrt{\Delta t})$ while gamma, theta, vanna, volga terms are $O(\Delta t)$. Identification of each channel therefore depends on horizon and on noise floors (bid-ask) — S6's "Greek identification is horizon-specific."

**3.5.3 Proposed flip criterion (our heuristic, not from S3).** Compare the typical one-period gamma P&L to the typical one-period vega P&L:
$$
R(\tau)=\frac{\tfrac12|\Gamma|S^2\sigma^2\Delta t}{|\nu|\,\sigma_\sigma\sqrt{\Delta t}}
\;\overset{\nu=\Gamma S^2\sigma\tau}{=}\;
\frac{\sigma\sqrt{\Delta t}}{2\,\tau\,\sigma_\sigma},
\qquad
\tau^* = \frac{\sigma\sqrt{\Delta t}}{2\sigma_\sigma}
$$
where $\sigma_\sigma$ is the annualized s.d. of absolute implied-vol changes (vol-of-implied-vol). Under BSM the ratio is **strike-independent**, so the flip is a plane in $(S,\tau)$ — consistent with Image 2's flat gold plane. With σ = 0.18, Δt = 1/252: $\tau^*_{\text{sessions}} \approx 9.0/d$ where $d$ = daily s.d. of IV changes in vol points; Helvia's "≈4 sessions" corresponds to $d\approx2.25$ vol pts/day. This is a calibration-dependent heuristic; it ignores Corr(ΔS, Δσ) and must be presented as such.

### 3.6 Vega contamination of the gamma term (Track A core)

**Reported (S6):** at the daily horizon, Corr(Γ̂_emp, Γ_BS) ≈ −0.25 to −0.47 (SPY, QQQ, NVDA, AAPL, JNJ; 2020–25); down to −0.75 for SPY in the top decile of vega-relative-to-gamma exposure; vega correlation falls .92–.96 → .18–.32 intraday→daily, theta rises .08–.24 → .67–.76, delta stable .91–.95; in a model-free regression $(\Delta S)^2$ explains < 1% of delta-hedged return variation vs 7–15% for Δσ alone; NVDA's squared-return loading is negative. Data: 182 M intraday trade pairs and up to 2.6 M daily pairs per symbol.

**Our mechanism derivation (interpretation).** Suppose implied vol comoves with spot, $\Delta\sigma = s\,\Delta S/S + \eta$ with $s<0$ (leverage effect), $\mathrm{Cov}(\Delta S,\eta)=0$. Substituting into §3.4 and collecting $(\Delta S)^2$ terms:
$$
\Delta\Pi \approx \tfrac12\left[\Gamma + \frac{2s}{S}\text{Vanna} + \frac{s^2}{S^2}\text{Volga}\right](\Delta S)^2 + \left(\nu + \text{Vanna}\,\Delta S\right)\eta + \tfrac12\text{Volga}\,\eta^2 + \tfrac{s}{S}\nu\,\Delta S + \Theta\Delta t + \dots
$$
Hence (i) a regression of hedged P&L on $\tfrac12(\Delta S)^2$ estimates the **shadow gamma** $\Gamma^{sh}=\Gamma + 2(s/S)\text{Vanna} + (s/S)^2\text{Volga}$, not $\Gamma$; (ii) the vega term $\nu\Delta\sigma$ contains $s\nu\Delta S/S$, which is linear in $\Delta S$ and is mistaken for delta unless σ-moves are separately measured; (iii) if the vega effect is removed with mis-measured Δσ (stale IV, wrong IV for the trade, surface interpolation error), the error is correlated with ΔS and contaminates every remaining coefficient. Because Vanna changes sign across the strike (≈ $-\phi(d_1)d_2/\sigma$), the cross-sectional relationship between $\Gamma^{sh}$ and $\Gamma$ can be negative — one plausible route to the reported negative correlations. **This is a hypothesis for the synthetic lab (A6) to test, not a reproduction of S6.**

**Shadow Greeks (proposed API):** given a spot–vol beta $s$ (estimated from history, or from the skew under a sticky-delta assumption), return $\Delta^{sh}=\Delta + (s/S)\nu$ and $\Gamma^{sh}$ above.

### 3.7 Identification diagnostics (Track A regressions)

Panel of observation pairs $i$ (contract $j$, start $t_0$, end $t_1$, horizon $h$). Let $y_i = \Delta V_i - \Delta_i\Delta S_i$ (delta-hedged P&L, financing-adjusted).

| ID | Specification | Identified if | Status |
|---|---|---|---|
| R1 | $\Delta V_i = \beta_\Delta\Delta_i\Delta S_i + \beta_\Gamma\tfrac12\Gamma_i\Delta S_i^2 + \beta_\nu\nu_i\Delta\sigma_i + \beta_\Theta\Theta_i\Delta t_i + e_i$ | all $\beta\approx1$; stable across horizons | Established Greek-loading regression |
| R2 | Per bucket $B$ (moneyness × maturity × horizon): $\hat\Gamma_B = \arg\min\sum_{i\in B}\left(y_i - \nu_i\Delta\sigma_i - \Theta_i\Delta t_i - \tfrac12\hat\Gamma_B\Delta S_i^2\right)^2$; report $\mathrm{Corr}_B(\hat\Gamma_B,\bar\Gamma_{BS,B})$ | positive, near 1 | **Approximation of S6's "empirical gamma"; exact estimator unknown** |
| R3 | Model-free: $y_i/V_i = c_0 + c_1(\Delta S_i/S_i)^2 + c_2\Delta\sigma_i + e_i$; report partial $R^2$ of each regressor | $c_1>0$ with material $R^2$ | Matches S6's description; exact normalization unknown |
| R4 | Collinearity: $\mathrm{Corr}(\Delta S,\Delta\sigma)$, $\mathrm{Corr}(\tfrac12\Gamma\Delta S^2,\nu\Delta\sigma)$, VIF, condition number of the R1 design | VIF < 5, |corr| small | Established diagnostics |
| R5 | Sort by exposure ratio $X_i=\nu_i\,\widehat{sd}(\Delta\sigma)\,/\,\big(\tfrac12\Gamma_iS_i^2\widehat{var}(\Delta S/S)\big)$ into deciles; R2 per decile | no trend in correlation | **Proposed definition; S6's ratio is unknown** |
| R6 | Shadow-gamma test: re-run R2 with $\Gamma^{sh}$ in place of $\Gamma_{BS}$ | correlation improves | Our hypothesis test |

Standard errors: heteroskedasticity- and autocorrelation-robust (Newey-West) with overlapping-observation correction; clustered by date for panels.

### 3.8 Distribution lab: pricing under alternative terminal laws (Track D)

**Model.** Forward $F = S e^{b\tau}$. Terminal $S_T = F e^{X}$, with
$$
X = \mu + s\,Z,\qquad s=\sigma\sqrt\tau,\qquad Z\sim\mathcal L(\theta)\ \text{standardized: }\mathbb E Z=0,\ \mathrm{Var}\,Z=1.
$$
- **Variance matching:** every law gets the same log-return variance $\sigma^2\tau$, so differences are attributable to *shape* (skew, kurtosis, tails) only.
- **Martingale correction:** $\mu = -\ln M_Z(s)$, $M_Z(u)=\mathbb E[e^{uZ}]$, guaranteeing $\mathbb E^{\mathbb Q}[S_T]=F$. **Admissibility requires $M_Z(s)<\infty$.**
- **Price** with $k=\ln(K/F)$:
$$
C = e^{-r\tau}\Big[F\!\int_{k}^{\infty}\! e^{x}f_X(x)\,dx - K\,\mathbb P(X>k)\Big],\qquad P = C - e^{-r\tau}(F-K)\ \text{(parity) or direct integration.}
$$
- **Greeks** (law shape fixed, $\mu$ independent of $S$):
$$
\Delta_C = e_b\int_k^\infty e^x f_X(x)\,dx,\qquad \Gamma = \frac{e^{-r\tau}K f_X(k)}{S^2},\qquad \nu^{(\mathcal L)}=\frac{\partial C}{\partial\sigma}\Big|_{\theta}\ (\text{scale-vega, by differentiation under the integral or FD}).
$$
  The Γ expression links to Breeden-Litzenberger ($\partial^2C/\partial K^2 = e^{-r\tau}f_{S_T}(K)$) and to the existing `dlab.measures` Q-density code. Vanna/volga/charm/veta by the FD engine (C2) on a fixed quadrature grid (common random numbers analogue) to keep surfaces smooth.
- **Implied vol:** invert BS (existing `dlab.vol.implied`) on each law's price → smile $\sigma_{IV}(K)$.

**Admissibility of chart nodes as log-return laws** (Image 1 nodes mapped to roles):

| Chart node | Role in derivatives pricing | $M_Z(s)$ | Track D treatment |
|---|---|---|---|
| Normal | Log-return law → Black-Scholes | $e^{s^2/2}$ | Baseline; must reproduce BS exactly |
| Lognormal | Law of $S_T$ under BS (chart edge $e^X$) | — | Display: terminal price density |
| Normal (price level) | Bachelier normal model | — | Already specced (`SPEC_bachelier_1900.md`); show as comparator |
| Double exponential (Laplace) | Fat-tailed symmetric log-return law; Kou jump sizes (asymmetric extension) | $1/(1-s^2/2)$ for $s<\sqrt2$ (standardized scale $1/\sqrt2$) | Phase 1 law; closed-form available |
| Student-$t$ ($\nu>2$) | Fat-tailed law | **∞ for all $s\neq0$ ⇒ call price infinite, parity fails** | Truncated & re-standardized $t$ only (truncation point = human decision); raw $t$ must raise `InadmissibleLawError` |
| Cauchy | Pathological | undefined (no mean) | Must raise; used in a test demonstrating failure |
| Poisson | Jump count in Merton → normal mixture | finite | Mixture law; cross-validate against existing `dlab.models.merton` |
| Bernoulli / Binomial | CRR one-step / n-step law; chart edge Binomial → Normal ($n\to\infty$) | finite | Visualize CRR→BS convergence (reuse existing test) |
| Gamma | Subordinator for Variance Gamma (extension); integrated-variance proxy | — | Phase 3 (VG) |
| Exponential | Jump magnitudes (Kou); waiting times | — | Component only |
| Chi-squared, F | Sampling law of realized variance ($\hat\sigma^2 \sim \sigma^2\chi^2_n/n$ under iid normal); variance-ratio test between regimes | — | Inference tools (Track V evaluation, Track A) |
| Uniform | Inverse-transform sampling source (edge $-\lambda\log X$) | — | `sampling.py` |
| Beta, Beta-binomial, Hypergeometric, Discrete uniform, Geometric, Negative binomial, Weibull | No direct log-return pricing role | — | Catalog + relationship verification only |

### 3.9 Volatility-forecasting lab (Track V)

**Setup.** Returns $r_t$ (decimal log returns proposed internally; ×100 scaling allowed only inside optimizers and must be undone on output — §7). $\varepsilon_t = r_t-\mu$ (μ constant or 0), $\varepsilon_t=\sigma_t z_t$, $z_t\stackrel{iid}{\sim}D(0,1)$ with $D\in\{\text{Normal},\ \text{std. Student-}t(\nu),\ \text{skew-}t\ (\text{ext.})\}$ — **the same standardized laws as Track D** (§5.3).

Equations exactly as in Image 3, with constraints added:

| Model | Recursion | Constraints | Unconditional variance / persistence | $h$-step forecast |
|---|---|---|---|---|
| ARCH(1) | $\sigma_t^2=\omega+\alpha_1\varepsilon_{t-1}^2$ | $\omega>0,\ 0\le\alpha_1<1$ | $\bar\sigma^2=\omega/(1-\alpha_1)$; persistence $\alpha_1$ | $\mathbb E_t\sigma^2_{t+h}=\bar\sigma^2+\alpha_1^{h-1}(\sigma^2_{t+1}-\bar\sigma^2)$ |
| GARCH(1,1) | $\sigma_t^2=\omega+\alpha_1\varepsilon_{t-1}^2+\beta_1\sigma_{t-1}^2$ | $\omega>0,\ \alpha_1,\beta_1\ge0,\ \alpha_1+\beta_1<1$ | $\bar\sigma^2=\omega/(1-\alpha_1-\beta_1)$; half-life $\ln0.5/\ln(\alpha_1+\beta_1)$ | $\bar\sigma^2+(\alpha_1+\beta_1)^{h-1}(\sigma^2_{t+1}-\bar\sigma^2)$ |
| GJR-GARCH(1,1) | $\sigma_t^2=\omega+\alpha\varepsilon_{t-1}^2+\gamma\varepsilon_{t-1}^2 I(\varepsilon_{t-1}<0)+\beta\sigma_{t-1}^2$ | $\omega>0,\ \alpha\ge0,\ \alpha+\gamma\ge0,\ \beta\ge0,\ \alpha+\kappa\gamma+\beta<1$, $\kappa=\mathbb P(z<0)$ ($=\tfrac12$ symmetric) | $\bar\sigma^2=\omega/(1-\alpha-\kappa\gamma-\beta)$ | as GARCH with persistence $\alpha+\kappa\gamma+\beta$ |
| EGARCH(1,1) | $\ln\sigma_t^2=\omega+\beta\ln\sigma_{t-1}^2+\alpha(|z_{t-1}|-\mathbb E|z|)+\gamma z_{t-1}$ | $|\beta|<1$; no sign constraints (positivity automatic) | $\mathbb E\ln\sigma^2=\omega/(1-\beta)$; $\mathbb E|z|=\sqrt{2/\pi}$ (normal), $\frac{2\sqrt{\nu-2}\,\Gamma(\frac{\nu+1}{2})}{(\nu-1)\Gamma(\frac\nu2)\sqrt\pi}$ (std. $t$) | Simulation (Phase 1); closed-form normal case optional |
| APARCH(1,1) | $\sigma_t^\delta=\omega+\alpha(|\varepsilon_{t-1}|-\gamma\varepsilon_{t-1})^\delta+\beta\sigma_{t-1}^\delta$ | $\omega>0,\ \alpha\ge0,\ \beta\ge0,\ \delta>0,\ -1<\gamma<1$; $\alpha\,\mathbb E(|z|-\gamma z)^\delta+\beta<1$ | nests GARCH ($\delta=2,\gamma=0$), TGARCH ($\delta=1$), GJR-type ($\delta=2$) | Recursion for $\mathbb E\sigma^\delta$; $\sigma^2$ by simulation unless $\delta=2$ |
| EWMA (RiskMetrics) | $\sigma_t^2=\lambda\sigma_{t-1}^2+(1-\lambda)\varepsilon_{t-1}^2$ | $0<\lambda<1$; $\lambda=0.94$ daily default (RiskMetrics); not estimated by default | IGARCH(1,1): $\omega=0$, no mean reversion; weights $w_k=(1-\lambda)\lambda^{k-1}$; effective window $\approx1/(1-\lambda)\approx16.7$ obs | **Flat**: $\mathbb E_t\sigma^2_{t+h}=\sigma^2_{t+1}$ |
| DCC(1,1)-GARCH | $H_t=D_tR_tD_t$; $Q_t=(1-a-b)\bar Q+a\,z_{t-1}z_{t-1}'+b\,Q_{t-1}$; $R_t=\mathrm{diag}(Q_t)^{-1/2}Q_t\,\mathrm{diag}(Q_t)^{-1/2}$ | $a,b\ge0,\ a+b<1$; $\bar Q$ = sample covariance of standardized residuals $z$ (correlation targeting); $D_t=\mathrm{diag}(\sigma_{1,t},\dots,\sigma_{n,t})$ from univariate fits | — | $R_{t+h}\approx(1-(a+b)^{h-1})\bar R+(a+b)^{h-1}R_{t+1}$ (Engle-Sheppard approximation; ext.) |

**Estimation (established):** QMLE. Gaussian log-likelihood $\ell=-\tfrac12\sum_t[\ln2\pi+\ln\sigma_t^2+\varepsilon_t^2/\sigma_t^2]$; std. Student-$t$:
$\ell_t=\ln\Gamma(\tfrac{\nu+1}2)-\ln\Gamma(\tfrac\nu2)-\tfrac12\ln(\pi(\nu-2))-\tfrac12\ln\sigma_t^2-\tfrac{\nu+1}2\ln\!\big(1+\tfrac{z_t^2}{\nu-2}\big)$.
DCC two-step: $\ell=\ell_{\text{vol}}+\ell_{\text{corr}}$, $\ell_{\text{corr}}=-\tfrac12\sum_t(\ln|R_t|+z_t'R_t^{-1}z_t-z_t'z_t)$, maximize univariate first, then $(a,b)$.
Variance initialization $\sigma_0^2$: sample variance or exponential backcast (decision §7).

**News-impact curve (NIC)** — exact, reproduces Image 3's asymmetry panels: $\mathrm{NIC}(\varepsilon)=\sigma_t^2$ as a function of $\varepsilon_{t-1}$ with $\sigma_{t-1}^2=\bar\sigma^2$ (EGARCH: evaluate at $\ln\sigma_{t-1}^2=\omega/(1-\beta)$).

**Forecast evaluation (established):** QLIKE $L(\hat h,\tilde h)=\tilde h/\hat h-\ln(\tilde h/\hat h)-1$; MSE on variance; Mincer-Zarnowitz $\tilde h_{t}=a+b\hat h_t+u_t$ ($a=0,b=1$); Diebold-Mariano on loss differentials (HAC variance). Proxies $\tilde h$: squared return (noisy), Parkinson range $\frac{(\ln H/L)^2}{4\ln2}$, realized variance (data-dependent).

**Forecast → price bridge (established mechanics, P-label).** For an option with $n$ sessions to expiry,
$$
\bar\sigma^2_{\text{fcst}}(n) = \frac{A}{n}\sum_{h=1}^{n}\mathbb E_t[\sigma^2_{t+h}]\quad(\text{decimal-return units}),\qquad V^{P\text{-fcst}} = V_{BSM}(\sigma=\bar\sigma_{\text{fcst}}(n)),
$$
with Greeks from §3.2 at that σ. Variance risk premium per maturity: $\mathrm{VRP}(n)=\sigma^2_{IV}(n)-\bar\sigma^2_{\text{fcst}}(n)$ (requires market IV; ties to the VRP monitor in `p_vs_q_measures_reference.md`). **Q-pricing under GARCH (Duan LRNVR; Heston-Nandi) is a Phase 3 extension requiring sign-off**: under LRNVR $r_t=r-\tfrac12\sigma_t^2+\sigma_t z_t^*$, $z_t^*=z_t+\lambda$, with the variance recursion rewritten in $z^*_t-\lambda$; priced by MC; λ must be estimated (P-side) — a measure seam to be labeled explicitly.

### 3.10 Distribution-relationship verification (Track D, catalog)

Each chart edge is a testable statement. Transformation edges are verified by simulation (two-sample KS / Anderson-Darling at fixed seed, moment checks); limit edges by showing a distance (KS statistic or total variation) decreasing monotonically along the limit parameter. Parameter conventions **must be explicit** because the chart mixes them (§4.1).

---

## 4. Figures, Charts, and Graphics

Rule for the agent: a screenshot is evidence of *structure and approximate magnitude*, never of exact numbers. Every reproduced figure must state which inputs were **observed** (printed on the image), **assumed** (our convention), or **inferred** (back-solved).

### 4.1 Image 1 — Relationships among common distributions

**What it shows.** A directed graph of 28 univariate distributions. Solid arrows = exact transformations or special cases; dashed arrows = limiting relationships; self-loops = closure under an operation.

**Edges as read from the screenshot** (direction as read; verify against the published figure if obtained):

| # | From → To | Label | Type |
|---|---|---|---|
| 1 | Geometric(p) ⟲ | min $X_i$ | closure |
| 2 | Geometric → Negative binomial(n,p) | $\sum X_i$ | transform |
| 3 | Negative binomial → Geometric | $n=1$ | special case |
| 4 | Negative binomial ⇢ Poisson(λ) | $\lambda=n(1-p),\ n\to\infty$ | limit |
| 5 | Beta-binomial(n,α,β) → Discrete uniform | $\alpha=\beta=1$ | special case |
| 6 | Beta-binomial ⇢ Binomial(n,p) | $p=\alpha/(\alpha+\beta),\ \alpha+\beta\to\infty$ | limit |
| 7 | Hypergeometric(M,N,K) ⇢ Binomial | $p=M/N,\ n=K,\ N\to\infty$ | limit |
| 8 | Binomial ⇢ Poisson | $\lambda=np,\ n\to\infty$ | limit |
| 9 | Bernoulli(p) → Binomial | $\sum X_i$ | transform |
| 10 | Binomial → Bernoulli | $n=1$ | special case |
| 11 | Binomial ⇢ Normal(μ,σ²) | $\mu=np,\ \sigma^2=np(1-p),\ n\to\infty$ | limit |
| 12 | Poisson ⟲ | $\sum X_i$ | closure |
| 13 | Poisson ⇢ Normal | $\lambda=\sigma^2$ (i.e. $\mu=\sigma^2=\lambda$), $\lambda\to\infty$ | limit |
| 14 | Normal → Lognormal | $e^X$ | transform |
| 15 | Lognormal → Normal | $\log X$ | transform |
| 16 | Lognormal ⟲ | $\prod X_i$ | closure |
| 17 | Normal ⟲ | $\sum X_i$ | closure |
| 18 | Normal → Normal(0,1) | $(X-\mu)/\sigma$ | transform |
| 19 | Normal(0,1) → Normal | printed "$\mu+\alpha X$" (read as $\mu+\sigma X$; likely glyph error) | transform |
| 20 | Beta(α,β) ⇢ Normal | $\alpha=\beta\to\infty$ (after standardization) | limit |
| 21 | Gamma(r,λ) ⇢ Normal | $\mu=r\lambda,\ \sigma^2=r\lambda^2,\ r\to\infty$ | limit |
| 22 | Normal(0,1) → Cauchy | $X_1/X_2$ | transform |
| 23 | Normal(0,1) → Chi-squared(ν) | $\sum X_i^2$ | transform |
| 24 | $t(\nu)$ ⇢ Normal(0,1) | $\nu\to\infty$ | limit |
| 25 | $t$ ↔ Cauchy | $\nu=1$ | special case |
| 26 | Cauchy ⟲ | $\sum X_i$; $1/X$ | closure |
| 27 | $t$ → F | $X^2$ (gives $F(1,\nu)$) | transform |
| 28 | Chi-squared → F(ν₁,ν₂) | $\dfrac{X_1/\nu_1}{X_2/\nu_2}$ | transform |
| 29 | F ⇢ Chi-squared | $\nu_1X,\ \nu_2\to\infty$ | limit |
| 30 | Chi-squared ⟲ | $\sum X_i$ | closure |
| 31 | Gamma → Chi-squared | $r=\nu/2,\ \lambda=2$ | special case |
| 32 | Chi-squared → Exponential | $\nu=2$ | special case |
| 33 | Exponential → Chi-squared | $\lambda=2$ | special case |
| 34 | Gamma → Beta | $X_1/(X_1+X_2)$ | transform |
| 35 | Gamma → Exponential | $r=1$ | special case |
| 36 | Exponential → Gamma | $\sum X_i$ | transform |
| 37 | Beta → Uniform | $\alpha=\beta=1$ | special case |
| 38 | Uniform → Exponential | $-\lambda\log X$ | transform |
| 39 | Exponential → Uniform | $e^{-\lambda X}$ | transform |
| 40 | Exponential ⟲ | min $X_i$ | closure |
| 41 | Weibull(γ,λ) → Exponential | $\gamma=1$ | special case |
| 42 | Exponential → Weibull | (unlabeled; $X^{1/\gamma}$) | transform |
| 43 | Exponential → Double exponential | $X_1-X_2$ | transform |
| 44 | Double exponential → Exponential | $|X|$ | transform |

**Parameterization warning (observed inconsistency).** The Gamma/Chi-squared/Normal-limit edges use λ as a **scale** (mean $r\lambda$; χ²(ν) = Gamma(ν/2, 2)). Edge 38 ($-\lambda\log U$ ~ Exponential with mean λ) is also scale. Edge 39 ($e^{-\lambda X}$ ~ Uniform) is only correct if λ is a **rate**; under the scale convention it should read $e^{-X/\lambda}$. The implementation must adopt **one** convention (proposed: SciPy's `loc`/`scale`), map every edge onto it, and record the correction. Edge 4's Poisson limit assumes the negative binomial counts failures.

**Reproduction.** A `RelationshipGraph` object (nodes with parameter schemas; edges with type, label, a callable `transform(samples, params)` for transformation edges and a `limit_sequence(params, k)` for limit edges). Render with a fixed hand-specified layout (coordinates approximating the screenshot) via matplotlib or plotly; color/annotate nodes by Track-D role (§3.8 table). Interactive version: clicking a node opens its density/ CDF, and for pricing-admissible nodes, its smile.

**Data required:** none (synthetic). **Fully reproducible.** Exact coordinates are cosmetic.

### 4.2 Image 2 — Helvia "One option, three hedges, one life"

**Observed:** dealer short 1,000 S&P 500 options; K = 7,500; IV = 18%; Black-Scholes; no rates; x-axis index level 7,200–7,800; y-axis "sessions left" with ticks 1, 2, 5, 10, 20, 60 (non-linear — log-like); panel 1 Volga, z ticks 0 to −18, "$k per vol point"; panel 2 Vanna, z ticks −15 to 15, "ES per vol point"; panel 3 Charm, z ticks −200 to 200, "ES per session"; gold plane ≈ 4 sessions ("vega-to-gamma flip"); green = dealers buy futures, red = sell.

**Not observed / assumed:** option right (call vs put) — *immaterial here*: with $b=r=0$ all five second-order Greeks are identical for calls and puts (§3.2 identity 4); SPX multiplier 100; ES multiplier 50; 252 sessions/year; vol point = 0.01; colour = sign of hedge flow per +1 vol point / per +1 session (direction of vol move behind the colouring not stated).

**Inferred check (performed during drafting):** with the §3.3 conversions, a BSM grid gives volga min ≈ −15 to −22 $k/vol-pt (largest around 10–20 sessions), vanna ≈ ±27 ES/vol-pt, charm ≈ ±240 ES/session at 1 session. Volga and charm magnitudes are consistent with the printed ticks; vanna's range exceeds the ±15 tick labels, so either the plotted surface exceeds its tick labels, Helvia uses a different convention, or a different session-time basis. **Exact replication is not claimed** (§7.3).

**Reproduction.** Three `plotly` `Surface` plots (and matplotlib `plot_surface` fallback) over $S\in[7200,7800]$ (≥ 241 points) × sessions on a log-spaced grid 1–60 (≥ 120 points), z = display-unit Greek for $q=-1000$. Overlay a translucent vertical plane at $\tau^*$ (default: user-supplied sessions; option: §3.5.3 heuristic with user $\sigma_\sigma$). Colour map diverging on sign of hedge flow. Generalize: same plotting function accepts any position (e.g. Patrick's four-leg buffer package) and any Greek (all of §3.2).

**Book-level statements ("one vol point ≈ 25,000 ES; one session ≈ 21,000 ES on the S&P book at the 10 Nov close")** — require proprietary dealer-positioning data (GMTT). **Cannot be replicated.** The engine can compute the same aggregate for any position file the desk supplies.

### 4.3 Image 3 — Seven volatility models infographic

| Panel | What it demonstrates | Variables | Reproduce how | Exactness |
|---|---|---|---|---|
| 01 ARCH | Volatility clustering in returns | $r_t$ over time | Plot real (or ARCH-simulated) returns; overlay fitted $\sigma_t$ | Image is schematic; our version uses data |
| 02 GARCH | Conditional vol series | $\sigma_t$ | Fit GARCH(1,1), plot $\sigma_t$ (annualized) | Schematic → data-driven |
| 03 GJR | Asymmetric response (V-shaped) | NIC vs $\varepsilon_{t-1}$ | Exact NIC from fitted params (§3.9) | **Exactly computable** |
| 04 EGARCH | Negative vs positive shock paths | σ response to ±shock | Impulse response: inject $z=\pm2$ at $t_0$, plot $\mathbb E\sigma_{t_0+h}$ for both signs | Exactly computable (simulation) |
| 05 APARCH | Flexible power/asymmetry dynamics | $\sigma_t$, NIC | NIC for several δ; fitted path | Exactly computable |
| 06 EWMA | Weight decay | $w_k=(1-\lambda)\lambda^{k-1}$ | Bar chart for λ = 0.94 (and 0.97 monthly-style comparison) | **Exact** |
| 07 DCC | Dynamic correlation heatmap (SPX, EUR, JPY, Gold, Oil shown) | $R_t$ | Heatmap of $R_{t}$ at a selected date + time series of selected pairs | Asset list in image is illustrative; actual universe = §7.3 |
| Where used / Key takeaway | Taxonomy (market risk, derivatives, quant trading, portfolio mgmt) | — | Not a figure to reproduce; informs docstrings | — |

### 4.4 `greek_attribution_template.png` (project file)

Demonstrates the four-term combined P&L approximation on a toy portfolio. Reproduce as (i) a unit test of the display layer (100 × 0.15 = $15 per vol point; 100 × (−0.08) = −$8/day; new Δ ≈ 0.52 after +$1), and (ii) an **attribution waterfall** figure (delta, gamma, vega, theta, cross terms, residual) for any revaluation. Its numbers are illustrative (not exactly BS-consistent, §2.1 S7) and must not be used as BS golden values.

### 4.5 New figures to build (no source image — specified here)

| ID | Figure | Purpose | Inputs | Computation |
|---|---|---|---|---|
| G1 | Greek atlas: each Greek (§3.2) vs $S/K$ for τ ∈ {60, 20, 5, 1} sessions | "Visualize all the other Greeks" | σ, r, b | §3.2 closed forms |
| G2 | Greek surfaces (S × τ) and (S × σ) for any position | Helvia-style for any Greek | position list | §3.2 + §3.3 |
| G3 | Vega-vs-gamma dominance map with flip line | §3.5.3 heuristic | σ, $\sigma_\sigma$ | ratio $R(\tau)$ |
| G4 | Regime timeline: $|$volga$|$, $|$vanna$|$, $|$charm$|$ (display units, ATM ± k%) vs sessions left | "months out volga, weeks out vanna, last sessions charm" narrative test | K, σ | §3.2; normalize each to its own max |
| D1 | Variance-matched densities (linear and log-y) per law | cause | laws, σ, τ | pdfs |
| D2 | Price difference vs BS across strikes | effect 1 | same | §3.8 |
| D3 | Implied-vol smile per law | effect 2 | same | price → IV |
| D4 | Greek profiles per law (Δ, Γ, scale-vega, vanna, volga, charm) | effect 3 | same | §3.8 + FD |
| D5 | Binomial → Normal convergence (CRR price error vs n) | chart edge 11 in pricing form | n grid | existing CRR |
| V1 | Conditional σ paths, all models, one series | cause | returns | fits |
| V2 | Forecast term structures $\mathbb E_t\sigma^2_{t+h}$, h = 1…252 | mean reversion vs EWMA flat | fits | §3.9 |
| V3 | NIC overlay (all univariate models) | asymmetry | fits | §3.9 |
| V4 | Forecast → $\bar\sigma_{\text{fcst}}(n)$ → BS value & Greeks per model, for a chosen option (e.g. SPY buffer legs) | effect | fits + option | bridge |
| V5 | VRP by maturity per model | seam | fits + market IV | bridge |
| V6 | DCC correlation heatmap + pair time series | multivariate | multi-asset returns | DCC |
| V7 | Forecast evaluation table/plot (QLIKE, DM p-values) | which model to trust | returns, proxy | §3.9 |
| A1 | Greek-recovery correlation by horizon (Δ, Γ, ν, Θ; intraday vs daily) — table shape of S6 | identification | panel | R1/R2 |
| A2 | Γ̂ vs Γ_BS correlation by exposure-ratio decile | contamination | panel | R5 |
| A3 | Attribution waterfall per day/position | explain | revaluation | §3.4 |
| A4 | Synthetic lab: same plots under BS-world vs Heston(ρ<0)-world | causal demonstration | simulation | A6 |

---

## 5. Proposed Python Architecture

### 5.1 Principles (inherited from `DESIGN.md`, binding)

1. One pricing contract: `price(option, mkt, **params) -> PricingResult`; new pricers (distribution lab, GARCH bridge) conform.
2. Vectorized via NumPy broadcasting over S, K, σ, τ grids.
3. Generalized carry $b$ everywhere.
4. Determinism: every stochastic routine takes `rng: numpy.random.Generator` (or seed).
5. Cross-validation as tests.
6. Raw calculus Greeks in models; scaling only in `greeks/units.py`.
7. `numpy` + `scipy` only inside computational modules; no pandas there. pandas/matplotlib/plotly confined to `viz/` and application code.
8. Measure provenance: every result object has `measure: str`.

### 5.2 Package layout (proposed)

```
src/dlab/
├── core/                       # EXISTING — Option, Market, PricingResult, GreekVector (audit; extend GreekVector)
├── models/                     # EXISTING pricers (BS, CRR, MC, FDM, BAW/BjS, Merton, Heston)
├── greeks/                     # NEW — Track G
│   ├── __init__.py
│   ├── bsm_analytic.py         # all §3.2 closed forms, vectorized; time-Greeks calendar convention
│   ├── finite_difference.py    # model-agnostic FD engine: 1st/2nd/3rd order + cross derivatives
│   ├── units.py                # §3.3 display conversions; ContractSpec (multipliers); hedge-flow sign
│   ├── surfaces.py             # GreekSurface over grids for option / position / package
│   ├── taylor.py               # §3.4 P&L explain w/ cross terms + residual; shadow Greeks (§3.6)
│   └── regimes.py              # §3.5.3 flip heuristic; regime-dominance metrics (G3, G4)
├── distributions/              # NEW — Track D ("probability distribution folder")
│   ├── __init__.py
│   ├── laws.py                 # StandardizedLaw protocol + Normal, Laplace, TruncatedStudentT, StudentT(innovation-only),
│   │                           #   NormalMixture(Poisson-weighted), Cauchy(inadmissible demo); ext: NIG, VG, skew-t
│   ├── catalog.py              # metadata for all 28 chart nodes; parameter-convention registry (scale vs rate)
│   ├── relationships.py        # RelationshipGraph: §4.1 edges, transform/limit callables, verification routines
│   ├── sampling.py             # inverse-transform & other samplers (chart's Uniform→Exponential edge)
│   ├── pricing.py              # LawPricer: variance-matched, martingale-corrected European pricing (§3.8)
│   └── smile.py                # price grid → IV smile via dlab.vol.implied; law comparison runner
├── volforecast/                # NEW — Track V (P-measure pillar)
│   ├── __init__.py
│   ├── base.py                 # VolModel protocol; FitResult, ForecastResult dataclasses
│   ├── innovations.py          # thin adapters over distributions.laws (Normal, std-t, ext. skew-t) → loglik, E|z|, P(z<0)
│   ├── arch.py  garch.py  gjr.py  egarch.py  aparch.py  ewma.py
│   ├── dcc.py                  # two-step DCC(1,1); correlation targeting; forecasts
│   ├── estimation.py           # QMLE driver, reparameterizations, backcast, robust SEs (Phase 3)
│   ├── evaluation.py           # QLIKE, MSE, Mincer-Zarnowitz, Diebold-Mariano (HAC)
│   ├── diagnostics.py          # wrap the house ladder: ADF/KPSS, Ljung-Box, Engle LM (may use statsmodels; decision)
│   └── bridge.py               # forecast → integrated variance → BSM value/Greeks (P-forecast); VRP; ext: Duan LRNVR, Heston-Nandi
├── attribution/                # NEW — Track A (the seam)
│   ├── __init__.py
│   ├── panel.py                # AttributionPanel schema validation; pair construction at horizons
│   ├── identification.py       # R1–R6 (§3.7); IdentificationReport
│   ├── regression.py           # OLS + Newey-West/clustered SEs in numpy (no statsmodels dependency, or optional)
│   └── synthetic.py            # A6 lab: BS-world and Heston-world panels with BS-implied revaluation
└── viz/                        # NEW — figures (§4); optional extra `dlab[viz]`
    ├── greeks.py  distributions.py  volforecast.py  attribution.py
    └── style.py                # shared palette (diverging buy/sell), units in axis labels, measure badges

tests/
├── greeks/  distributions/  volforecast/  attribution/   # mirrors package
sandbox/                        # git-ignored #%% cell scripts for Patrick (PyCharm Scientific Mode)
docs/
├── higher-order-greeks.md  distributions-lab.md  volatility-forecasting.md  greek-pnl-identification.md   # kebab-case, living, CHANGELOG'd (Phase 4)
```

### 5.3 Core types and signatures (illustrative signatures, not implementation)

```text
# greeks/bsm_analytic.py
bsm_greeks(S, K, tau, r, b, sigma, cp, order: {1,2,3} | Iterable[str]) -> dict[str, ndarray]
    # keys: delta gamma vega theta rho vanna volga charm veta speed zomma color ultima

# greeks/finite_difference.py
fd_greeks(pricer: Callable[..., ndarray], base: dict[str, ndarray], greeks: Iterable[str],
          bumps: dict[str, float] | None = None, scheme: "central") -> dict[str, ndarray]
    # relative bump for S (h_S = ε·S), absolute for σ (e.g. 1e-4), τ bump capped at τ/2; mixed partials via 4-point stencil

# greeks/units.py
@dataclass ContractSpec(option_multiplier: float, futures_multiplier: float | None, sessions_per_year: float = 252)
to_display(raw: dict, quantity: ndarray, spec: ContractSpec, S: ndarray) -> dict[str, ndarray]   # §3.3 table
hedge_flow(raw, quantity, spec, factor: {"sigma","t","S"}, move: float) -> ndarray              # + = buy futures

# greeks/surfaces.py
@dataclass GreekSurface(x_name, x, y_name, y, greek, values, units, measure, meta)
greek_surface(legs: Sequence[Leg], mkt_grid, greek, axes=("S","sessions"), spec) -> GreekSurface

# greeks/taylor.py
explain(state0, state1, greeks0, order="full2", include=("vanna","volga","charm","veta")) -> AttributionResult
    # AttributionResult: per-term contributions, revaluation P&L, residual, truncation label
shadow_greeks(greeks, S, spot_vol_beta) -> dict   # Δ^sh, Γ^sh

# distributions/laws.py
class StandardizedLaw(Protocol):
    name: str; params: dict; support: tuple[float,float]
    def pdf(x), cdf(x), ppf(u), rvs(size, rng)
    def mgf(u) -> float | inf           # E[e^{uZ}]
    def cf(u) -> complex                # for COS (Phase 3)
    def mean_abs() -> float             # E|Z|  (EGARCH)
    def prob_negative() -> float        # P(Z<0) (GJR)
    def logpdf_scaled(eps, sigma)       # innovation log-likelihood (Track V)

# distributions/pricing.py
price_european(law: StandardizedLaw, option, mkt, method="quad"|"cos") -> PricingResult(measure=f"Q-model:{law.name}")
    # raises InadmissibleLawError if law.mgf(sigma*sqrt(tau)) is not finite

# volforecast/base.py
class VolModel(Protocol):
    def fit(returns, dist: StandardizedLaw = Normal(), **opts) -> FitResult
    def filter(returns, params) -> ndarray          # sigma2_t
    def forecast(fit: FitResult, horizon: int, method="analytic"|"simulation", n_sims=..., rng=None) -> ForecastResult
    def simulate(params, n, rng, burn=500) -> (returns, sigma2)
    def news_impact(params, eps_grid) -> ndarray
@dataclass FitResult(model, params, se, loglik, aic, bic, sigma2, std_resid, converged, scale, measure="P")
@dataclass ForecastResult(horizons, variance, annualized_vol, method, measure="P-forecast")

# volforecast/bridge.py
forecast_value(fit, option, mkt, sessions_to_expiry, A=252) -> PricingResult(measure="P-forecast:<model>")
vrp_term_structure(fit, iv_term: dict[int, float]) -> dict[int, float]

# attribution/identification.py
identify(panel: AttributionPanel, horizons, buckets, spot_vol_beta=None) -> IdentificationReport
```

### 5.4 Data schemas

**AttributionPanel** (long format; one row per contract per timestamp; pairs built in `panel.py`):

| Column | Type | Unit | Required |
|---|---|---|---|
| `ts` | datetime64[ns, tz] | exchange time | ✓ |
| `underlying` | str | — | ✓ |
| `contract_id` | str | — | ✓ |
| `cp` | int8 (+1/−1) | — | ✓ |
| `K`, `expiry` | float, datetime | price, — | ✓ |
| `S` | float | price | ✓ |
| `V` | float | option price (mid or trade) | ✓ |
| `price_type` | {"trade","mid","close"} | — | ✓ |
| `iv` | float | decimal | ✓ (or computed) |
| `r`, `b` | float | per year | ✓ |
| `bid`, `ask` | float | — | optional (noise filters) |

**Return series:** 1-D float array, decimal log returns, with a parallel `dates` array; frequency tag; for DCC an (T × n) array with asset names.

**Position/legs:** reuse `dlab.core.instruments.Position`; add `quantity` sign convention (+ long).

### 5.5 Libraries

| Library | Where | Purpose | Status |
|---|---|---|---|
| numpy, scipy (`special.ndtr`, `stats`, `integrate`, `optimize`) | all compute modules | core | existing |
| matplotlib | `viz/` | static figures | proposed (optional extra) |
| plotly | `viz/` | interactive 3-D surfaces (Helvia style), interactive graph | proposed (optional extra) |
| pandas | `viz/`, `attribution/panel.py` I/O boundary only | panel handling | proposed |
| arch (K. Sheppard) | **tests only** (oracle) or runtime | cross-validate GARCH/GJR/EGARCH/APARCH/EWMA fits | **decision** (§7) |
| statsmodels | `volforecast/diagnostics.py` | ADF/KPSS/Ljung-Box/Engle-LM | **decision** |
| networkx / graphviz | `viz/distributions.py` | relationship graph | not proposed (manual layout suffices) |

### 5.6 Module dependency graph

```
core ─┬─> models ─┬─> greeks.finite_difference
      │           └─> vol.implied ──────────────┐
      ├─> greeks.bsm_analytic ─> greeks.units ─> greeks.surfaces ─> viz.greeks
      │                         └─> greeks.taylor ─> attribution.* ─> viz.attribution
      ├─> distributions.laws ─┬─> distributions.pricing ─> distributions.smile ─> viz.distributions
      │                       └─> volforecast.innovations ─> volforecast.{models} ─> volforecast.bridge ─> greeks.bsm_analytic
      └─> measures (existing; VRP/Q-density hooks)
```

### 5.7 Reusable components for future projects

`fd_greeks` (any future pricer, incl. `dlab.structures` four-leg packages), `ContractSpec`/`hedge_flow` (Phase 3 exposure engine; Flask endpoints), `GreekSurface` (0DTE/expiry analytics in Roadmap Phase 4), `StandardizedLaw` (Monte Carlo engine innovations, rough-vol work), `VolModel` (VRP monitor, vol-targeted sizing, stat-arb regime flags), `explain` (daily desk P&L explain against the SQL store).

---

## 6. Implementation Logic

Each algorithm is tagged **[EST]** (mathematically established) or **[HEUR]** (proposed heuristic/design choice).

### A1. Vectorized BSM higher-order Greeks [EST]
- **Inputs:** broadcastable arrays S, K, τ, r, b, σ, cp; requested Greek set.
- **Process:** compute $d_1,d_2,e_b,\phi(d_1)$ once; evaluate §3.2; clamp τ, σ at minima; use `ndtr`.
- **Outputs:** dict of arrays (raw units).
- **Edge cases:** τ ≤ τ_min, σ ≤ σ_min → limiting values; ultima singularity at $d_1d_2=0$ → FD fallback or exact limit; overflow in $e_b$ for extreme $(b-r)\tau$ (guard).
- **Performance:** O(N) elementwise; 10⁶ grid points < 1 s target.
- **Validation:** identities §3.2 (1–5); FD agreement (A2) across a 5×5×5×3 grid (moneyness, τ, σ, b); call/put equalities.
- **Audit-first:** before writing, inspect `dlab.models.black_scholes` / `GreekVector` for any existing second-order Greeks and their sign conventions; reconcile, do not duplicate (dependency on `SPEC_black_scholes_1973.md`).

### A2. Model-agnostic finite-difference Greeks [EST]
- **Inputs:** pricer callable, base state, Greeks list, bump config.
- **Process:** central differences; mixed partials $\partial^2V/\partial x\partial y\approx[V_{++}-V_{+-}-V_{-+}+V_{--}]/(4h_xh_y)$; for MC pricers enforce common random numbers (same `rng` state per bump); for trees/grids use grid-read Greeks where the pricer provides them.
- **Edge cases:** τ-bump must not cross 0 (one-sided forward-in-t near expiry); payoff kinks → Richardson extrapolation or smoothing flag; American early-exercise boundary noise.
- **Validation:** reproduce A1 within tolerance (e.g. rel 1e-5 analytic pricer); convergence order check (error ∝ h²).

### A3. Display/units and hedge flow [EST mechanics, HEUR conventions]
- **Inputs:** raw Greeks, signed quantities, ContractSpec.
- **Process:** §3.3 table.
- **Validation:** template example (§4.4); Helvia magnitude reproduction (§4.2) as a smoke test, not a golden value.

### A4. Greek surfaces [EST]
- **Inputs:** legs, grid spec (S range, sessions range — log-spaced default), σ (flat or from a surface callable), Greek name.
- **Process:** broadcast grid → A1 (BS) or A2 (other models) → A3 → `GreekSurface`.
- **Edge cases:** sessions → 0 near strike (A1 clamps); multi-expiry packages (τ per leg).
- **Performance:** 241×120 grid × 4 legs analytic: trivial; for Heston/FD-based use coarser grids + caching.

### A5. Taylor explain & shadow Greeks [EST explain; HEUR shadow β]
- **Inputs:** state₀, state₁ (S, σ per contract, t), Greeks at state₀, truncation level.
- **Process:** compute term contributions §3.4; full revaluation; residual; shadow Greeks given β (β estimated by rolling OLS of Δσ on ΔS/S, or user-supplied).
- **Validation:** residual → 0 as increments shrink (order check); in a BS world with constant σ, explain(Δ,Γ,Θ) residual is $O(\Delta S^3)$.

### A6. Synthetic identification lab [HEUR design, EST components]
- **Purpose:** demonstrate, with known ground truth, when ½Γ(ΔS)² is and is not identified.
- **Process:**
  1. *BS world:* simulate GBM spot at intraday resolution (e.g. 78 five-minute steps/day) for N days; σ constant; price contracts on a moneyness × maturity lattice with BS; build pairs at horizons {5 min, 1 h, 1 d, overnight}; add optional bid-ask noise.
  2. *Heston world (ρ < 0):* simulate with existing `dlab.models.heston` MC (full truncation), price with Heston CF, convert each price to BS IV with `dlab.vol.implied`, compute BS Greeks at those IVs (this mimics the empirical practice of plug-in BS Greeks).
  3. Run R1–R6 on both panels.
- **Expected (hypotheses, not facts):** BS world → $\beta_\Gamma\approx1$, Corr(Γ̂, Γ_BS) > 0 at all horizons once noise is small; Heston world → degraded/negative correlation at the daily horizon, improved by shadow gamma (R6). If the Heston lab does **not** reproduce contamination, that is a finding to report, not to tune away.
- **Outputs:** IdentificationReport + A1–A4 figures.
- **Performance:** vectorize across contracts; Heston CF repricing is the bottleneck → cache per (τ, v) or use a coarse IV-surface interpolation (document the error).

### A7. Identification on real data [EST regressions; data UNRESOLVED]
- **Inputs:** AttributionPanel (§5.4) from a data source to be chosen (§7.3).
- **Process:** pair construction (same contract; matched timestamps; trade-to-trade vs quote mid), filters (min price, max spread, staleness), R1–R6 with robust SEs; report by symbol, horizon, bucket, decile.
- **Validation targets (qualitative, from S6):** daily Corr(Γ̂, Γ_BS) negative for liquid index ETFs over 2020–25; vega recovery falling and theta recovery rising from intraday to daily; Δσ explaining more hedged-return variance than (ΔS)². Exact values are **not** expected to match (different data/methodology).

### A8. "Challenge a strategy" report [HEUR]
- **Inputs:** a strategy's daily P&L series and its daily Greeks (from the desk's SQL store), plus Δσ series.
- **Process:** A5 explain per day; R1/R3/R4 on the strategy's own history; flag if (a) Corr(ΔS, Δσ) magnitude above threshold, (b) VIF > 5 between gamma and vega regressors, (c) $\beta_\Gamma$ CI excludes 1, (d) gamma-term P&L sign disagrees with shadow-gamma P&L sign on > x% of days. Thresholds = human decision.
- **Output:** one-page report: "Gamma attribution identified? yes/no/inconclusive" with evidence.

### A9. Law pricer [EST pricing identity; HEUR comparison design]
- **Inputs:** StandardizedLaw, option(s), market, σ (variance-matching), method.
- **Process:** $s=\sigma\sqrt\tau$; check $M_Z(s)<\infty$; $\mu=-\ln M_Z(s)$; integrate §3.8 with adaptive quadrature over $[k, x_{\max}]$ where $x_{\max}$ satisfies tail mass < 1e-14 (or COS in Phase 3); vectorize over strikes by sharing nodes; Greeks: Δ and Γ analytically (§3.8), others via A2 with fixed nodes.
- **Edge cases:** Laplace requires $s<\sqrt2$; truncated-t must be re-standardized to unit variance after truncation (numerically compute variance; rescale); deep OTM prices near 0 → IV inversion ill-conditioned (mask below price floor); Cauchy/raw-t → `InadmissibleLawError`.
- **Validation:** Normal law ≡ BS to 1e-10; Poisson-mixture ≡ `dlab.models.merton` series to 1e-8; put-call parity; monotonicity/convexity in K (no-arbitrage); $\int$ density = 1; $\mathbb E[S_T]=F$ by quadrature.

### A10. Relationship-graph verification [EST]
- **Process:** for each transform edge, sample source (seed fixed, n = 10⁵), apply transform, KS test vs target at α = 0.001; for limit edges, compute KS distance along a sequence (e.g. n = 10, 100, 1000) and assert monotone decrease; parameter conventions mapped explicitly (scale vs rate).
- **Output:** table edge → pass/fail → convention note; feeds the interactive graph.

### A11. Volatility models — fit / filter / forecast / simulate [EST]
- **Process:** reparameterize to unconstrained space (e.g. softplus for positivity, logistic for persistence < 1 via $(\alpha,\beta)=p\cdot(w,1-w)$); optimize negative log-likelihood with L-BFGS-B from multiple starts; backcast σ²₀; analytic forecasts where §3.9 gives them, simulation (seeded) otherwise; NIC on an ε-grid.
- **Edge cases:** IGARCH boundary (α+β→1) → flag; EGARCH log-variance overflow → clip; APARCH δ near 0 → bound δ ≥ 0.1 (proposed); t-dist ν → bound ν > 2.05; scaling: optimize on ×100 returns if needed, then convert ω (ω_decimal = ω_pct / 10⁴ for variance models; for APARCH ω scales by 100^δ).
- **Validation:** parameter recovery on simulated data (true params within 2 SE at n = 5,000); log-likelihood and params vs `arch` package on the same data (if adopted as oracle) to 1e-4 relative; EWMA with λ fixed reproduces closed-form weights; forecast → $\bar\sigma^2$ as h → ∞ (mean-reverting models).

### A12. DCC [EST]
- **Process:** fit univariate GARCH per series → standardized residuals; $\bar Q$ = sample covariance of $z$; maximize $\ell_{\text{corr}}$ over $(a,b)$ with $a,b\ge0$, $a+b<1$; recursion for $Q_t, R_t$; forecasts via Engle-Sheppard approximation.
- **Edge cases:** ensure $R_t$ PSD (it is, by construction, if $\bar Q$ PSD); missing data alignment across assets (decision: inner join); n > ~20 assets → composite likelihood (out of scope).
- **Validation:** simulate DCC with known (a,b) → recover; constant-correlation special case $a=0$; $R_t$ diagonal = 1 exactly.

### A13. Forecast → price bridge and VRP [EST mechanics; label P-forecast]
- **Process:** horizon n = sessions to expiry; $\bar\sigma^2_{\text{fcst}}(n)$ (§3.9); BSM value and full Greeks at that σ; VRP vs market IV per maturity; side-by-side across the 7 models (DCC contributes via portfolio variance for baskets only).
- **Validation:** EWMA bridge σ equals current EWMA σ for all n (flat); GARCH bridge σ → long-run as n grows.
- **Extension (Phase 3, sign-off):** Duan LRNVR Monte Carlo and Heston-Nandi closed form; Q-labelled; λ estimation documented as a measure seam.

---

## 7. Assumptions and Open Questions

### 7.1 Confirmed (explicit in the request, the source images, or standing repo conventions)

1. Patrick wants a **probability-distribution folder** showing how derivative prices change under different distributions, anchored on Image 1.
2. Patrick wants **visualization of all the other Greeks**, with the five second-order Greeks (Gamma, Vanna, Volga, Charm, Veta) defined as in §3.2, and Helvia-style surfaces (Image 2).
3. Patrick wants to **challenge strategies against the gamma-P&L-is-mostly-vega failure mode** (S6).
4. Patrick wants the **same cause → effect view for volatility forecasting** across the seven Image-3 models, visualized.
5. This document is a spec only; **no code** until sign-off; consult before generating Python that touches the repo.
6. House rules: unified pricing contract; vectorized; generalized carry; deterministic RNG; cross-validation tests; raw Greeks in library, scaling at the edge; numpy/scipy core; no pandas in compute modules; measure labels on every number; `python -m pytest`; `pip install -e .`; `.venv`; PyCharm Scientific Mode `#%%`; git-ignored `sandbox/`; kebab-case docs with CHANGELOG entries.
7. `dlab` Phase 1 is shipped (v0.2.0, 43 tests): BS, CRR/LR, MC, FDM, BAW/BjS, Merton, Heston, opt-in Greeks, IV inversion, `dlab.measures`.
8. Image 2 inputs: short 1,000 S&P 500 options, K 7,500, IV 18%, BS, no rates.
9. Image 3 equations as transcribed in §3.9 (GJR glyph defect corrected to $\beta\sigma^2_{t-1}$).
10. EWMA λ = 0.94 for daily data per RiskMetrics (stated on Image 3).

### 7.2 Proposed (reasonable design choices that require validation/sign-off)

| # | Proposal | Rationale |
|---|---|---|
| P1 | Calendar-time convention for all time-Greeks ($\partial/\partial t$) | matches Θ sign convention; Haug-form formulas verified with it |
| P2 | Sessions/year A = 252; vol point = 0.01; ES = 50, SPX = 100 multipliers via `ContractSpec` | Helvia units; desk-standard |
| P3 | Hedge-flow sign: + = buy futures, per +1 vol point / +1 session | needed to colour surfaces unambiguously |
| P4 | Variance matching + martingale correction for law comparisons | isolates shape effects (Heston 1993 methodology) |
| P5 | Student-t as pricing law only in truncated, re-standardized form | raw log-t has infinite call value |
| P6 | Laplace and Poisson-normal-mixture as first non-normal laws (Phase 1); NIG/VG/skew-t later | closed forms / existing cross-checks |
| P7 | Shared `StandardizedLaw` module for both option-pricing laws and GARCH innovations | one source of truth for E\|z\|, P(z<0), likelihoods |
| P8 | Own QMLE implementations for the seven models; `arch` as **test oracle** only | transparency, no heavy runtime dep |
| P9 | Decimal log returns at the API; ×100 only inside optimizers, converted back | removes the silent ω-unit change in the old GARCH repo |
| P10 | Flip heuristic $\tau^*=\sigma\sqrt{\Delta t}/(2\sigma_\sigma)$ shown as *our* heuristic | S3 unavailable |
| P11 | Shadow gamma $\Gamma+2(s/S)\text{Vanna}+(s/S)^2\text{Volga}$ as the contamination hypothesis | derived §3.6 |
| P12 | Exposure ratio for decile sorts as defined in R5 | S6 definition unknown |
| P13 | Viz in `dlab.viz` behind optional extra `dlab[viz]` (matplotlib + plotly) | keeps core light |
| P14 | τ_min = 1 minute (in years) clamp; σ_min = 1e-4 | numerical stability near expiry |
| P15 | One spec, four tracks (vs. three separate specs) | shared substrate; can be split on request |

### 7.3 Unresolved (could materially change the implementation)

| # | Question | Why it matters |
|---|---|---|
| U1 | **Data source for Track A real-data work**: intraday option trades/quotes with IV for SPY/QQQ/etc. (OptionMetrics? Cboe DataShop? IBKR history? internal FLEX marks?) | S6-style analysis is impossible without it; determines panel schema details and horizons available |
| U2 | Return data source for Track V (SPX/SPY daily; intraday for realized variance?) and the DCC asset universe (Image 3's SPX/EUR/JPY/Gold/Oil is illustrative; desk may prefer SPY + sector ETFs or the fund's holdings) | model inputs; realized-vol proxy quality |
| U3 | Market IV term structure source for VRP (V5) and for Helvia-style surfaces with a smile instead of flat σ | flat-σ vs surface Greeks differ materially in the wings |
| U4 | S6 exact methodology: empirical-gamma estimator, bucketing, IV source (trade-level vs surface), definition of "vega exposure relative to gamma exposure", trade-pair matching rules | R2/R5 are approximations until resolved; obtain the full paper |
| U5 | Content of "The Vega-to-Gamma Flip" (SSRN 7679718) | determines whether our flip heuristic should be replaced |
| U6 | Helvia conventions: vanna z-range mismatch (our ±27 vs ticks ±15), colour = flow for vol up or down, session basis | affects only the "reproduce Image 2" acceptance test |
| U7 | Time basis for the desk: trading sessions (252) vs calendar days (365) for theta/charm/veta in reports; FLEX expiries and weekends | P&L explain consistency with the SQL store |
| U8 | Integrate vs supersede Patrick's existing GARCH repo (and whether to keep its ADF/KPSS/Ljung-Box/Engle-LM ladder via statsmodels) | dependency choice; duplication |
| U9 | Truncation point for log-t (e.g. ±10 sd? ±5?) and whether to include raw t at all for simple-return pricing | prices in the wings depend strongly on it |
| U10 | Which strategies/books are to be "challenged" first (four-leg buffer packages? CEF/SB/AC books?) and where their daily Greeks and P&L live (SQL tables/fields) | defines A8 inputs |
| U11 | Thresholds for the A8 report (corr, VIF, CI, sign-disagreement %) | report verdicts |
| U12 | Whether Track V must deliver Q-pricing under GARCH (Duan/Heston-Nandi) or only P-forecast valuations | adds λ-estimation and MC machinery |
| U13 | Existing `GreekVector` fields and naming (audit outcome of `SPEC_black_scholes_1973.md`) | API compatibility |
| U14 | Whether Track D should include a model-based (non-terminal-law) comparison — Heston/Merton/Bates surfaces — alongside pure terminal laws | the "different distributions" brief could mean either |

### 7.4 Decisions requiring human review (gate before coding)

D1 accept P1–P3 conventions · D2 accept P5/U9 (log-t handling) · D3 P8/U8 (own GARCH vs `arch`; GARCH repo fate) · D4 P13 (viz location, plotly dependency) · D5 U1–U3 data sources (or explicitly defer Track A real-data work to Phase 3 and run synthetic only) · D6 U10/U11 (first strategy to challenge, thresholds) · D7 U12 (Q-pricing under GARCH in or out) · D8 P15 (single spec vs split).

---

## 8. Implementation Priorities

### Phase 1 — Minimal working implementation

| Deliverable | Acceptance criteria |
|---|---|
| `greeks/bsm_analytic.py` (all §3.2 Greeks, vectorized) | All identities §3.2 pass; FD agreement rel ≤ 1e-5 on the validation grid; call/put equalities; no NaN/inf on τ, σ edge grid |
| `greeks/finite_difference.py` | Reproduces analytic Greeks for BS; works on CRR, Merton, Heston pricers with documented tolerances |
| `greeks/units.py`, `greeks/surfaces.py` | Template example (§4.4) exact; Helvia smoke test within order of magnitude (§4.2) |
| `viz/greeks.py`: G1 atlas, G2 surfaces (Helvia trio for the stated position) | Figures render from a `#%%` sandbox script in < 10 s |
| `greeks/taylor.py` explain (full2) + residual | Residual order check passes |
| `distributions/laws.py` (Normal, Laplace, TruncatedStudentT, PoissonNormalMixture, Cauchy-inadmissible) + `pricing.py` (quadrature) + `smile.py` | Normal ≡ BS 1e-10; mixture ≡ Merton 1e-8; parity; inadmissible raises |
| `viz/distributions.py`: D1–D4 for the Phase-1 laws | Renders; legend shows measure label `Q-model:<law>` |
| `volforecast/` ARCH(1), GARCH(1,1), GJR, EWMA with Normal and std-t innovations; analytic forecasts; NIC | Parameter recovery on simulated data; EWMA weights exact |
| `volforecast/bridge.py` P-forecast valuation | EWMA flat / GARCH mean-reverting property tests |
| `viz/volforecast.py`: V1–V4 | Renders on a user-supplied return series |

### Phase 2 — Mathematical and statistical validation

| Deliverable | Acceptance criteria |
|---|---|
| Full test matrix §9 | All green under `python -m pytest`; runtime < 2 min (slow MC tests marked) |
| `distributions/relationships.py` + A10 verification for all 44 edges | Each edge pass/fail recorded; parameter-convention corrections documented (edge 39) |
| `arch`-oracle comparisons (if D3 accepts) | loglik/params within 1e-4 rel on 3 datasets |
| `attribution/synthetic.py` (A6) + R1–R6 | BS-world identification passes; Heston-world results reported (whatever they are) with figures A1–A4 |
| Forecast evaluation (QLIKE, MZ, DM) | DM test matches a hand-computed example; QLIKE ≥ 0 with equality iff equal |

### Phase 3 — Extensions, optimizations, advanced features

EGARCH, APARCH (simulation forecasts), DCC (A12) with V6; skew-t innovations; robust (sandwich) SEs; NIG and Variance Gamma laws + COS pricer; shadow Greeks in surfaces; Greek surfaces under Heston/Merton (FD engine) and under a smile; A7 real-data identification (pending U1); A8 "challenge a strategy" report wired to the desk's SQL Greeks/P&L (pending U10); optional Duan/Heston-Nandi Q-pricing (pending D7); performance (caching, `numba` only if profiling demands and approved).

Acceptance: each feature has a cross-validation test (e.g. VG via COS vs quadrature; APARCH δ=2,γ=0 ≡ GARCH); A8 produces a one-page report for one real book.

### Phase 4 — Research replication, visualization, reporting

Interactive relationship graph (Image 1) linked to D-figures; regime figure G4 and flip map G3; the full "cause → effect" dashboards for Tracks D and V; S6-shaped tables on available data (A1–A2); living docs (`higher-order-greeks.md`, `distributions-lab.md`, `volatility-forecasting.md`, `greek-pnl-identification.md`) with layered depth (executive summary → plain English → equations → walkthrough) and CHANGELOG entries; optional Flask endpoints for surfaces and explain.

Acceptance: every figure in §4 reproducible from one sandbox script per track; every figure carries measure and unit labels and a "source/assumption" footer.

---

## 9. Verification and Testing

### 9.1 Unit tests (by module)

- **bsm_analytic:** each Greek vs FD over grid {S/K ∈ 0.7…1.3, τ ∈ {1/252, 5/252, 0.1, 1}, σ ∈ {0.05, 0.18, 0.6}, b ∈ {0, r, r−0.02}}; known-value spot checks generated by independent FD (no external golden numbers are claimed from Haug).
- **finite_difference:** O(h²) convergence; mixed partial symmetry; CRN for MC.
- **units:** template example; hedge-flow sign for a short OTM call (vanna > 0 region) when vol rises 1 point — expected value derived from the §3.3 definition ($\text{Flow}=-q\,m_o\,\text{Vanna}\cdot0.01/m_f$, positive ⇒ buy), asserted numerically rather than hard-coded from intuition.
- **taylor:** term sums + residual = revaluation exactly.
- **laws:** pdf integrates to 1; mean 0, var 1 (standardized); mgf vs numerical integral; `ppf(cdf(x)) = x`.
- **pricing:** BS/Merton equivalence; parity; $\mathbb E[S_T]=F$; convexity and monotonicity in K; Γ formula vs FD; homogeneity $S^2\Gamma=K^2C_{KK}$.
- **volforecast:** recursion correctness on hand-computed 5-step sequences; constraint enforcement; forecast formulas vs simulation mean (n = 10⁵ paths) within 3 SE; NIC shapes (GJR slope ratio left/right = (α+γ)/α).
- **dcc:** $R_t$ unit diagonal, PSD; $a=b=0$ ⇒ $R_t=\bar R$.
- **identification:** OLS/Newey-West vs hand example; R1 on noiseless BS synthetic data gives β = 1 to 1e-3.

### 9.2 Numerical sanity checks
Greeks finite everywhere on the test grid; Γ ≥ 0, ν ≥ 0 for long vanillas; volga ≥ 0 when $d_1d_2>0$; |charm| peaks near the strike as τ→0; vega → 0 and gamma spikes as τ→0 at the money; GARCH σ²_t > 0 always; EGARCH no overflow on 30-year simulated series.

### 9.3 Edge cases
τ = 0 exactly; S = K exactly with τ → 0; σ → 0; deep ITM/OTM (|d1| > 8); negative rates; b ≠ r large; Laplace with $s\to\sqrt2$; truncated-t with small ν (2.05); IGARCH boundary; constant return series (zero variance) → informative error; DCC with 2 assets and perfectly correlated inputs.

### 9.4 Invariants and identities (collected)
Schwarz symmetry; $\nu=\Gamma S^2\sigma\tau$; BSM PDE; call/put Greek equalities; homogeneity; put-call parity for every law; martingale $\mathbb E[S_T]=F$; Breeden-Litzenberger $\partial^2C/\partial K^2=e^{-r\tau}f_{S_T}(K)$; GARCH long-run forecast limit; EWMA weights sum to $1-\lambda^n$; DCC $R_t$ unit diagonal; chart edges (A10).

### 9.5 Benchmark examples
- Helvia position (§4.2) — magnitude smoke test.
- Template portfolio (§4.4) — display-layer exact test.
- Normal law ≡ BS; Poisson mixture ≡ Merton; CRR → BS convergence (existing).
- Simulated GARCH(1,1) with (ω, α, β) = (1e-6, 0.08, 0.90) on decimal returns, n = 5,000 → parameter recovery.
- Patrick's GARCH repo result (GARCH(1,1) BIC-optimal on S&P) — re-run as a regression check if data supplied.

### 9.6 Research results usable as validation targets
- S6 qualitative pattern (sign flip of gamma recovery at daily horizon; vega recovery collapse; theta recovery rise; Δσ ≫ (ΔS)² in model-free R²) — **qualitative only**.
- Heston 1993 §3: variance-matched non-normal laws change wings, barely change ATM — expect D2 price differences to be small at ATM and larger in wings for symmetric fat-tailed laws.
- GARCH literature: persistence α+β typically close to 1 for daily equity index returns; GJR γ > 0 for S&P (leverage) — expectation, not a test assertion.

### 9.7 Where exact replication is impossible
Image 2 exact surfaces (conventions unknown); GMTT book-level hedge numbers (proprietary); S6 numerical tables (data and full methodology unavailable); Image 3 mini-charts (schematic, no data); "Vega-to-Gamma Flip" results (source unavailable).

---

## 10. Coding Agent Handoff

### 10.1 Pre-flight (do not skip)
1. Confirm sign-off on §7.4 D1–D8 with Patrick. **Do not write code before this.**
2. Pull `derivatives-lab`; create `.venv`; `pip install -e .`; run `python -m pytest` → expect 43 passing.
3. Audit `dlab.core.result.GreekVector`, `dlab.models.black_scholes` Greeks, and their sign/time conventions; write findings to `sandbox/audit_greeks.md`; reconcile with §3.1/§3.2 (per `SPEC_black_scholes_1973.md`).

### 10.2 Execution order
1. `greeks/bsm_analytic.py` + tests (identities, FD).
2. `greeks/finite_difference.py` + tests.
3. `greeks/units.py` (+ ContractSpec, hedge flow) + template test.
4. `greeks/surfaces.py` + `viz/greeks.py` (G1, G2, Helvia trio) + sandbox script.
5. `greeks/taylor.py` (explain, shadow Greeks) + tests.
6. `distributions/laws.py` → `pricing.py` → `smile.py` + tests → `viz/distributions.py` (D1–D4).
7. `volforecast/base.py`, `innovations.py`, `arch.py`, `garch.py`, `gjr.py`, `ewma.py`, `estimation.py` + tests → `bridge.py` → `viz/volforecast.py` (V1–V4).
8. Phase 2: `distributions/relationships.py` (A10), `attribution/` synthetic lab (A6) + R1–R6, `volforecast/evaluation.py`, oracle tests.
9. Phase 3: EGARCH, APARCH, DCC, extra laws/COS, real-data identification, strategy-challenge report, optional GARCH Q-pricing.
10. Phase 4: interactive graph, dashboards, docs, CHANGELOG.

Bump version and add a CHANGELOG entry at the end of each phase.

### 10.3 Critical dependencies
- Track G before A, D, V.
- `distributions.laws` before `volforecast.innovations`.
- Existing `dlab.vol.implied` (IV inversion), `dlab.models.merton` and `dlab.models.heston` (cross-checks and synthetic lab).
- Data (U1–U3) for any real-data deliverable.

### 10.4 Major technical risks
| Risk | Mitigation |
|---|---|
| Sign/time-convention mismatch with existing Greeks | audit first; explicit convention tests |
| Near-expiry blow-ups in Γ/charm/color surfaces | τ clamp; log-spaced session grid; limiting values |
| Log-t infinite prices silently returned as large finite numbers by quadrature | admissibility check via `mgf` before integrating |
| GARCH optimizer non-convergence / boundary solutions | reparameterization, multi-start, convergence flags in FitResult |
| ×100 scaling unit bugs in ω | single conversion point; unit tests |
| Synthetic lab fails to show contamination | report honestly; do not tune to match S6 |
| Over-interpreting S6 without full text | all S6-derived logic labelled approximate until U4 resolved |
| Heston repricing cost in synthetic lab | caching; coarse IV interpolation with documented error |

### 10.5 Definition of done
- All Phase 1–2 deliverables merged with tests green via `python -m pytest`.
- Every public function documents units, measure label, and time convention.
- Every §4 figure (Phase 1–2 scope) reproducible from one `sandbox/` `#%%` script per track.
- Helvia trio reproduced for the stated position with an on-figure note listing assumed conventions.
- Distribution lab shows D1–D4 for ≥ 4 laws with Normal ≡ BS proven by test.
- Vol lab shows V1–V4 for ≥ 4 models on a real return series with P-forecast labels.
- Synthetic identification lab produces an IdentificationReport for BS-world and Heston-world panels.
- Open items in §7.3 either resolved or carried forward explicitly in the CHANGELOG.

---

*End of specification. Draft for sign-off; no implementation code included by design.*
