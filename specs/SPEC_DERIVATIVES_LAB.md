# SPEC_DERIVATIVES_LAB.md — Technical Implementation Specification

> **Purpose:** Self-contained handoff specification for an AI coding agent (VS Code / Visual Studio) to implement `dlab`, the Python library behind the derivatives-lab research project. This document converts the research, papers, reference-code studies, equations, and decisions from the originating research conversation into an implementable plan.
> **Task boundary:** This document specifies; it does not implement. The coding agent produces the Python.
> **Version:** 1.0 — 2026-11-22.
> **Companion documents** (in the project repository; the spec is self-contained but these add depth): `docs/option-pricing-models.md` (v0.2), `docs/stochastic-volatility-models.md`, `docs/statistical-arbitrage.md`, `docs/papers/heston_1993_reference.md`, `docs/papers/sabr_hagan_2002_reference.md`, `DESIGN.md`, `ROADMAP.md`, `references/resources.md`.

---

## 1. Project Objective

### 1.1 Problem being solved

Build a single, tested, vectorized Python library for a fund workflow that spans equity and option books:

1. **Derivatives pricing** across seven model families — Black-Scholes-Merton (incl. Black-76), binomial trees, Monte Carlo, finite differences, analytical American approximations (Barone-Adesi & Whaley, Bjerksund-Stensland), stochastic volatility (Heston, SABR), and jump-diffusion (Merton) — under one common pricing contract.
2. **Volatility analytics** — implied volatility, smile construction (SABR), model calibration to option surfaces, and P-measure volatility forecasting (ARCH/GARCH pipeline).
3. **Statistical arbitrage estimators** — eigenportfolio factor decomposition and a hedge-ratio estimation ladder (OLS + cointegration, Kalman-filtered time-varying β, quantile regression, endogeneity-aware variants).
4. **A fund exposure engine** — dollar Greek aggregation (Δ$, Γ$, vega$, θ$, plus vanna/volga) across option and equity positions, scenario grids (spot × vol revaluation), with later persistence to SQL and a Flask API layer.

### 1.2 Underlying theory (one paragraph)

All pricing rests on risk-neutral valuation: the arbitrage-free value of a claim is $V_0 = e^{-rT}\,\mathbb{E}^{\mathbb{Q}}[\text{payoff}(S_T, \text{path})]$, where under $\mathbb{Q}$ the underlying's drift is its cost of carry, not its real-world expected return. The model families differ only in (a) assumed dynamics under $\mathbb{Q}$ and (b) how the expectation is evaluated (closed form / lattice / simulation / PDE / analytic approximation). Identical assumptions imply identical prices across evaluation methods — the foundation of the cross-validation test strategy in §9. The statistical-arbitrage pillar rests on a second decomposition: stock returns = systematic factor exposure + mean-reverting idiosyncratic residual; its estimators isolate and trade the residual. The two pillars meet in the exposure engine: an option's delta and a pair's hedge ratio are the same object ("units of X that neutralize Y") obtained by different epistemologies (model-derived vs. data-estimated).

### 1.3 What the implementation should accomplish

- Price and Greek any supported instrument through a uniform API; every stochastic result carries a standard error; every numerical method is validated against an independent implementation.
- Vectorize over strikes/spots/positions (books and scenario grids are the real workload, not single options).
- Reproduce designated research results (Heston 1993 simulation figures; SABR smile-dynamics demonstrations; Merton smile generation; GARCH(1,1) specification result) as living validation targets.
- Fix, by construction, the 15 catalogued defects found in the studied reference implementations (§2.4, §6).

### 1.4 Users, inputs, outputs

- **Users:** quantitative desk staff (experienced Python; Flask + SQL environment downstream). Primary consumer after Phase 1 is the exposure engine and research notebooks.
- **Inputs:** instrument definitions (style, right, strike, expiry, multiplier); market data (spot/forward, rate, carry, vol or surface parameters); position tables; price/return time series (for GARCH and stat-arb).
- **Outputs:** `PricingResult` objects (price, Greeks, stderr, diagnostics); calibrated parameter sets with fit diagnostics; implied-vol curves/surfaces; hedge-ratio paths; dollar-exposure tables and scenario matrices.

---

## 2. Research and Source Material

### 2.1 Primary papers — read in full during the research phase

| Source | Citation | What was extracted |
|---|---|---|
| **Heston (1993)** | "A Closed-Form Solution for Options with Stochastic Volatility with Applications to Bond and Currency Options," *Review of Financial Studies* 6(2), 327–343 | Full model, PDE, characteristic-function solution (all equations in §3.8), risk-neutralization (κ\*, θ\*), simulation findings (ρ→skew, σ→kurtosis), default parameter table, validation numbers (§4.6) |
| **Hagan, Kumar, Lesniewski & Woodward (2002)** | "Managing Smile Risk," *Wilmott Magazine*, 84–108 | SABR model, full implied-vol formula and ATM case (§3.9), local-vol dynamics critique, parameter roles, β determination, delta/vega/vanna/volga risk definitions, empirical ν/ρ term-structure tables |

### 2.2 Reference code — studied at source level (cloned/fetched and read)

| Repo / resource | Model | License | Role |
|---|---|---|---|
| `github.com/TFSM00/Black-Scholes-Calculator` | BSM + Greeks (Streamlit) | MIT | Design lessons + bug catalog #1–2 |
| `github.com/ivganev/binomial-option-pricing` | CRR (European terminal-sum, notebook) | none stated | Theory exposition; bugs #3; parity/convergence test designs |
| `github.com/732jhy/Monte-Carlo-Option-Pricing` | MC + variance reduction; Asian; a Heston MC script | none stated | Variance-reduction ladder; bugs #4–6, #9–10 |
| `github.com/732jhy/Finite-Difference-Option-Pricing` | Explicit/implicit/Crank-Nicolson FDM | none stated | Scheme structure; bugs #7–8 |
| gist `rwev/BAW.py` (gist.github.com/rwev/4694f898ab972d402e07816a9f3fbd93) | Barone-Adesi & Whaley + bumped Greeks | none stated | BAW structure, seeds, iteration; bugs #11–12 |
| `codearmo.com/python-tutorial/merton-jump-diffusion-model-python` | Merton JD: simulation, series, smile, SPX calibration | site content | End-to-end workflow; bugs #13–15 |
| `github.com/Dannymjdavis/VolatilityPredictionProject` | ARCH/GARCH pipeline (OpenBB data) | MIT | P-side methodology ladder (ADF/KPSS → ARIMA/Ljung-Box → ARCH-LM → BIC grid → GARCH(1,1)); the user's own project |

**Licensing rule (confirmed decision):** implement from the mathematics and primary sources, not by copying studied code; several sources carry no license.

### 2.3 Articles and notes — read in full or supplied as notes

- Dempsey, "Super-Consistency: The Hedge Ratio Converges Faster Than You Expect" (dempseyh.substack.com, 2026-07-08) — read in full.
- Dempsey, "Quantile Regression on the Spread" (2026-07-08) — read in full.
- Dempsey, "Endogeneity and Instrumental Variables" (2026-07-08) — read in full.
- "The Hedge Ratio Is Not a Constant" (Kalman-filter hedge-ratio notes) — supplied as notes in-conversation.
- Eigenportfolio research notes (Avellaneda-Lee framework) — **supplied as pasted notes only; the LinkedIn source post was login-walled and not accessed.**
- Three infographics (7-pricing-models poster; handwritten stochastic-vol SDE sheet; SV evolution timeline) — reviewed as images; timeline dates were reconciled against the literature (the graphic misdates BSM, ARCH, rough vol, and garbles "Hull-White").

### 2.4 Our own findings vs. established research

**Established research findings** are everything in §3 attributed to a named paper. **Our interpretations/extensions** (ours, to be treated as design decisions, not literature): the 15-entry bug catalog from the reference-code reviews; the "estimation ladder" organization of hedge-ratio methods; the P-vs-Q organizing frame for the volatility family; the exposure-engine mapping (hedge ratio ≅ equity-book delta); the test-triangle validation strategy; all architecture choices in §5.

The bug catalog (abbreviated; full detail in `docs/option-pricing-models.md` §12): (1) UI displays price as "Delta"; (2) missing dividend yield, silenced math errors; (3) binomial repo cannot price American (terminal-sum only); (4) `NameError` (`beta1`) in put branch of combined CV+AV estimator; (5) antithetic SE computed on pooled draws rather than pair means; (6) "Euler" docstring on exact sampling; (7) FDM implicit/CN grid spacing `dx = 1/(2Nj+1)` ignores σ, T (domain can sit inside the option's value region); (8) theta returned as +∂V/∂T (opposite trading convention); (9) Heston MC diffuses the asset on √V₀ instead of √Vₜ (variance path never used); (10) no negative-variance handling in CIR Euler; (11) BAW Newton slope uses CDF where PDF belongs inside the loop; (12) absolute bump dS=0.001 for Greeks (noise on high-priced underlyings); (13) `m` means log-jump-mean in the simulator but jump multiplier in the closed form (silent `exp(m+v²/2)` conversion); (14) `np.math.factorial` (removed in NumPy 2.0) and fixed 40-term truncation; (15) single-expiry, ITM-heavy, price-space calibration → implausible σ\*.

### 2.5 Sources referenced but NOT reviewed in the research conversation — flag for the agent

The following are cited in the project documents and this spec but their full contents were **not** read during the research phase; where the spec depends on them, that dependency is listed in §7 (Unresolved) and the agent must consult the source before implementing: Black & Scholes (1973); Merton (1973; 1976); Cox-Ross-Rubinstein (1979); **Barone-Adesi & Whaley (1987)** (the gist encodes its formulas; cross-check against Haug, *The Complete Guide to Option Pricing Formulas*); **Bjerksund & Stensland (1993; 2002)** (discussed at overview level only — formulas not transcribed); Kemna & Vorst (1990) (geometric Asian closed form); Longstaff & Schwartz (2001); **Andersen (2008)** (QE scheme — adopted by name, algorithm not transcribed); **Albrecher, Mayer, Schoutens & Tistaert (2007)** ("The Little Heston Trap" — trap-free CF form stated in §3.8 from standard knowledge; verify against the paper); Lord, Koekkoek & van Dijk (2010) (full-truncation Euler); Bates (1996); Kou (2002); Dupire (1994); Engle (1982); Bollerslev (1986); Nelson (1990); Hansen & Lunde (2005); **Avellaneda & Lee (2010)** (framework from notes only — eigenportfolio normalization and s-score thresholds not verified); Gatheral-Jaisson-Rosenbaum (2014) (a full review exists in the project file `rough_volatility_reference.md`); Christoffersen-Heston-Jacobs (2009); El Euch & Rosenbaum (2018); Hagan et al. (2014, arbitrage-free SABR); Obłój (2008).

---

## 3. Mathematical Framework

### 3.0 Global conventions (confirmed decisions unless marked proposed)

- **Time:** $T$ = time to expiry in years. Day count ACT/365 for converting calendar dates (proposed; see §7).
- **Rates/carry:** continuously compounded. $r$ = risk-free rate; $q$ = continuous dividend/carry yield; generalized cost of carry $b$: stock $b=r$; dividend payer/index $b=r-q$; **options on futures (Black-76) $b=0$**; FX $b=r-r_f$. Internally parameterize by $(r, q)$ with $q = r - b$.
- **Greeks are raw calculus derivatives** in the library core: vega = ∂V/∂σ per 1.00 of vol; rho = ∂V/∂r per 1.00 of rate; **theta = ∂V/∂t (calendar; negative for long options normally)**. Display scalings (/365 per-day theta, /100 per-vol-point vega, per-1% rho) live only in the presentation layer. Every Greek-producing function documents this convention in its docstring (fixes bug #8 class).
- **Numerical Greeks** where no analytic form exists: central differences with **relative** bumps (default $h_S = 10^{-4} S$, $h_\sigma = 10^{-4}$, $h_T = 1/365$) (fixes bug #12).
- **Randomness:** every stochastic routine takes `rng: np.random.Generator` (or an int seed); identical seeds ⇒ identical results.
- $N(\cdot)$ = standard normal CDF, $\varphi(\cdot)$ = standard normal PDF (use `scipy.stats.norm`; do not re-implement Hart's rational approximation).
- **Vectorization:** all pricers broadcast over numpy arrays of $S, K, T, \sigma$.

### 3.1 Generalized Black-Scholes-Merton (and Black-76)

$$d_1 = \frac{\ln(S/K) + (r - q + \sigma^2/2)T}{\sigma\sqrt T}, \qquad d_2 = d_1 - \sigma\sqrt T$$

$$C = S e^{-qT} N(d_1) - K e^{-rT} N(d_2), \qquad P = K e^{-rT} N(-d_2) - S e^{-qT} N(-d_1)$$

**Black-76:** replace $S e^{-qT} \to F e^{-rT}$ (equivalently set $q = r$, $S = F$): $C = e^{-rT}[F N(d_1) - K N(d_2)]$ with $d_1 = [\ln(F/K) + \sigma^2 T/2]/(\sigma\sqrt T)$. Implement as the $b=0$ case of the same function, not a separate pricer.

**Analytic Greeks (call / put):**

| Greek | Call | Put |
|---|---|---|
| Delta | $e^{-qT}N(d_1)$ | $-e^{-qT}N(-d_1)$ |
| Gamma | $e^{-qT}\varphi(d_1)/(S\sigma\sqrt T)$ | same |
| Vega | $S e^{-qT}\varphi(d_1)\sqrt T$ | same |
| Theta | $-\frac{S e^{-qT}\varphi(d_1)\sigma}{2\sqrt T} - rKe^{-rT}N(d_2) + qSe^{-qT}N(d_1)$ | $-\frac{S e^{-qT}\varphi(d_1)\sigma}{2\sqrt T} + rKe^{-rT}N(-d_2) - qSe^{-qT}N(-d_1)$ |
| Rho | $KTe^{-rT}N(d_2)$ | $-KTe^{-rT}N(-d_2)$ |

**Edge cases (must be explicit, never exception-swallowed — fixes bug #2):** $T \to 0$: price → intrinsic $[\omega(S-K)]^+$ ($\omega=\pm1$), delta → $\omega e^{-qT}\mathbb 1[\omega S > \omega K]$ (0.5 convention at $S=K$ documented), gamma/vega → 0 off-ATM (∞ at the strike — return `inf` or cap, documented). $\sigma \to 0$: deterministic forward; price = discounted intrinsic on the forward. Validate inputs ($T \ge 0$, $\sigma \ge 0$, $S, K > 0$) and raise `ValueError` with informative messages.

**Put-call parity (invariant for tests):** $C - P = S e^{-qT} - K e^{-rT}$.

### 3.2 Binomial (CRR), European and American

With $n$ steps, $\Delta t = T/n$:

$$u = e^{\sigma\sqrt{\Delta t}}, \quad d = 1/u, \quad p = \frac{e^{(r-q)\Delta t} - d}{u - d}, \quad \text{require } d < e^{(r-q)\Delta t} < u \ \text{(assert)}$$

- **European (reference/teaching path):** terminal sum $V_0 = e^{-rT}\sum_k \binom nk p^k(1-p)^{n-k}\,\text{payoff}(S u^k d^{n-k})$ — compute weights **in log space or recursively** (never float products of factorials; fixes bug #3's cousin).
- **American (the production path):** backward induction on a single numpy array per time slice (never materialize the full tree):
$$V_{i,j} = \max\big(\text{intrinsic}(S_{i,j}),\; e^{-r\Delta t}[p V_{i+1,j+1} + (1-p)V_{i+1,j}]\big)$$
- **Greeks from the tree:** Δ from step-1 nodes, Γ from step-2 nodes, Θ from the recombining center node at step 2 vs. node 0 — do not re-price with bumps for these three.
- **Convergence:** oscillatory in $n$; default smoother = average of $n$ and $n{+}1$ step prices. Leisen-Reimer parameterization is a Phase-3 extension (source needed, §7).
- **Discrete dividends** (Phase-3): escrowed-dividend spot adjustment first; true tree-shift later.

### 3.3 Monte Carlo (GBM engine; Asians; variance reduction)

- **Exact terminal sampling (European under GBM — one normal per path, no time stepping; fixes bug #6's confusion):**
$$S_T = S\exp\big[(r - q - \sigma^2/2)T + \sigma\sqrt T Z\big], \qquad \hat V = e^{-rT}\,\overline{\text{payoff}}, \qquad \text{SE} = \frac{\text{sd(discounted payoffs)}}{\sqrt M}$$
- **Path generation (for path-dependents / non-GBM):** per step $\ln S_{k+1} = \ln S_k + (r - q - \sigma^2/2)\Delta t + \sigma\sqrt{\Delta t}\,Z_k$, vectorized as an $(M, N)$ normal array (batched in M to bound memory).
- **Antithetic variates:** for each $Z$ also $-Z$; the estimator is the mean of **pair averages** $Y_i = \tfrac12[f(Z_i) + f(-Z_i)]$ and **SE uses sd(Y)/√(M/2)** (fixes bug #5).
- **Delta-hedge control variate** (Clewlow-Strickland form): along each path accumulate $cv = \sum_i \Delta^{BS}(t_i, S_i)\,[S_{i+1} - S_i e^{(r-q)\Delta t}]\,e^{r(T - t_{i+1})}$; estimator = discounted payoff $- cv$ (β = 1 known analytically; a regression-estimated β variant is optional). Gamma CV analogous with a second-order rebalancing term. **Both call and put branches must be implemented and tested** (fixes bug #4).
- **Arithmetic Asian** (discrete monitoring at $t_i = iT/N$): payoff on $\bar S_{arith} = \frac1N\sum S_{t_i}$. **Geometric Asian closed form** (control variate + standalone pricer), discrete-monitoring parameters:
$$\sigma_G^2 = \sigma^2\frac{(N+1)(2N+1)}{6N^2}, \qquad \mu_G = (r - q - \tfrac12\sigma^2)\frac{N+1}{2N} + \tfrac12\sigma_G^2$$
price = BSM with effective carry/vol $(\mu_G, \sigma_G)$ on the geometric mean; **verify this parameterization against Kemna & Vorst (1990)/Haug before relying on it** (§7 Proposed).
- **American MC (LSM)** is Phase 3 (Longstaff-Schwartz 2001; polynomial basis, ITM-paths-only regression).

### 3.4 Finite differences (log-space θ-scheme; American projection)

PDE: $V_t + (r-q)S V_S + \tfrac12\sigma^2 S^2 V_{SS} - rV = 0$. In $x = \ln S$ (constant coefficients): $V_t + \nu V_x + \tfrac12\sigma^2 V_{xx} - rV = 0$, $\nu = r - q - \sigma^2/2$.

- **Grid (fixes bug #7):** center $x_0 = \ln S_0$; half-width $L = c\,\sigma\sqrt T$ with default $c = 5$ (proposed); $N_j$ space nodes, $N_t$ time steps; $\Delta x = L/N_j$.
- **Explicit scheme** weights: $p_u = \tfrac12\Delta t(\sigma^2/\Delta x^2 + \nu/\Delta x)$, $p_m = 1 - \Delta t\,\sigma^2/\Delta x^2 - r\Delta t$, $p_d = \tfrac12\Delta t(\sigma^2/\Delta x^2 - \nu/\Delta x)$; **stability requires $\Delta x \ge \sigma\sqrt{3\Delta t}$** — enforce by choosing $N_t$ from $N_j$ (assert positivity of weights).
- **Implicit / Crank-Nicolson:** θ-scheme with θ = 1 / θ = ½; tridiagonal solve each step via `scipy.linalg.solve_banded` (or Thomas). Boundary conditions: linearity (fixed node-difference) at both edges — call: $V \to 0$ low, $\partial V/\partial S \to e^{-qT}$ high; put mirrored. **Rannacher start-up** (first 2–4 steps fully implicit) as a flag, default on for CN (kills payoff-kink oscillation).
- **American:** after each step apply $V_j \leftarrow \max(V_j, \text{intrinsic}_j)$ (projection). PSOR (true LCP solve) is Phase 3.
- **Greeks:** Δ, Γ by central differences **on the grid** at $t=0$; Θ from the first two time slices with the §3.0 sign convention; vega/rho only by re-solve with bumps.

### 3.5 Barone-Adesi & Whaley (1987) quadratic approximation

Define $M = 2r/\sigma^2$, $N_b = 2b/\sigma^2$, $K(T) = 1 - e^{-rT}$; $q_{1,2} = \tfrac12\big[-(N_b - 1) \mp \sqrt{(N_b-1)^2 + 4M/K(T)}\big]$ ($q_1$ with $-\sqrt\cdot$ for puts, $q_2$ with $+\sqrt\cdot$ for calls).

**Call** ($b \ge r$ ⇒ American = European exactly — implement this shortcut first):
$$C_{Am}(S) = \begin{cases} c_{Eu}(S) + A_2 (S/S^*)^{q_2}, & S < S^* \\ S - K, & S \ge S^* \end{cases}, \qquad A_2 = \frac{S^*}{q_2}\big(1 - e^{(b-r)T}N(d_1(S^*))\big)$$

$S^*$ solves the value-matching equation $S^* - K = c_{Eu}(S^*) + \big(1 - e^{(b-r)T}N(d_1(S^*))\big)S^*/q_2$ by Newton iteration:
- Seed (Haug): $S^*_\infty = K/(1 - 1/q_2(\infty))$ with $K(T) \to 1$ in $q_2$; $h_2 = -(bT + 2\sigma\sqrt T)\,\frac{K}{S^*_\infty - K}$; $S_0 = K + (S^*_\infty - K)(1 - e^{h_2})$.
- **Correct Newton slope (fixes bug #11):** $b_i = e^{(b-r)T}N(d_1)\,(1 - 1/q_2) + \big[1 - e^{(b-r)T}\varphi(d_1)/(\sigma\sqrt T)\big]/q_2$ — note the **PDF** $\varphi$, not the CDF, in the second term; update $S_{i+1} = [K + \text{RHS} - b_i S_i]/(1 - b_i)$; converge on relative residual $< 10^{-6}$ (tighter than the gist's $10^{-3}$); **fallback to Brent bisection on a bracket if Newton fails** (max 50 iterations).

**Put:** mirror with $q_1$, boundary $S^{**}$ below which exercise, $A_1 = -(S^{**}/q_1)(1 - e^{(b-r)T}N(-d_1(S^{**})))$, $P_{Am} = p_{Eu} + A_1(S/S^{**})^{q_1}$ for $S > S^{**}$, else $K - S$; seed with $h_1$ analog.

**Bjerksund-Stensland 2002:** adopted by decision as the second approximation (closed-form, no iteration, better long-dated); **formulas were not transcribed — implement from Haug or the original paper** (§7 Unresolved).

### 3.6 Merton (1976) jump-diffusion

Risk-neutral dynamics: $\frac{dS}{S_{t^-}} = (r - q - \lambda\bar k)dt + \sigma dW + (J-1)dN_t$, $N_t \sim$ Poisson($\lambda$), $\ln J \sim \mathcal N(\mu_J, \delta^2)$, compensator $\bar k = m - 1$, $m \equiv \mathbb E[J] = e^{\mu_J + \delta^2/2}$.

**Named dual parameterization (fixes bug #13):** the API exposes `mu_j` (mean log jump) and provides `jump_mean_multiplier(mu_j, delta) = exp(mu_j + delta**2/2)`; the two never share a symbol.

**Closed-form series:** with $\lambda' = \lambda m$,
$$V = \sum_{k \ge 0} w_k\, V_{BS}(S, K, T, r_k, \sigma_k; q), \quad w_k = e^{-\lambda' T}\frac{(\lambda' T)^k}{k!}, \quad \sigma_k = \sqrt{\sigma^2 + k\delta^2/T}, \quad r_k = r - \lambda(m - 1) + \frac{k\ln m}{T}$$
**Recursive weights** $w_0 = e^{-\lambda' T}$, $w_k = w_{k-1}\lambda' T/k$ (no factorials; fixes bug #14); **adaptive truncation**: stop when cumulative weight $> 1 - 10^{-12}$ *and* the current term's price contribution $< 10^{-12}\cdot S$ (hard cap $k_{max} = \lceil\lambda T + 10\sqrt{\lambda T}\rceil + 20$).

**Path simulation** (shares the MC engine): per step, $\ln S_{k+1} = \ln S_k + (r - q - \tfrac12\sigma^2 - \lambda(e^{\mu_J + \delta^2/2} - 1))\Delta t + \sigma\sqrt{\Delta t}Z + \sum_{j=1}^{P_k} Y_j$, with $P_k \sim \text{Poisson}(\lambda\Delta t)$ and $Y_j \sim \mathcal N(\mu_J, \delta^2)$ (vectorized: draw the Poisson counts array, then normal sums via `count * mu_j + sqrt(count) * delta * Z'`).

### 3.7 Implied volatility and calibration

- **Implied vol:** Brent root-find of $V_{model}(\sigma) - V_{mkt}$ on a bracket (default $[10^{-4}, 5.0]$); pre-checks: reject prices violating no-arb bounds (below discounted intrinsic on the forward / above $Se^{-qT}$) with informative errors; vectorized wrapper over arrays.
- **Calibration harness (generic):** bounded least squares over model parameters θ: objective $\sum_i w_i\,[\text{IV}_{model}(K_i, T_i; \theta) - \text{IV}_{mkt,i}]^2$ — **IV-space, vega-weighted ($w_i = $ market vega or 1), multi-expiry** (fixes bug #15's pathology); optimizer `scipy.optimize.minimize` (L-BFGS-B or SLSQP) with bounds, optional multi-start, and warm starts from a prior fit. Per-model bound defaults: Merton $\sigma \in (0.01, 2), \lambda \in (0, 5), \mu_J \in (-1, 1), \delta \in (0.01, 1)$; Heston $\kappa \in (0.1, 15), \theta, v_0 \in (10^{-4}, 1), \xi \in (0.01, 3), \rho \in (-0.999, 0.5)$ (proposed defaults).

### 3.8 Heston (1993) — characteristic-function pricing and simulation

**Model:** $dS = \mu S dt + \sqrt v S dz_1$; $dv = \kappa(\theta - v)dt + \xi\sqrt v dz_2$; $\text{corr} = \rho$. (Paper's vol-of-vol symbol σ renamed ξ here to avoid clashing with BS σ.) Feller condition $2\kappa\theta \ge \xi^2$: **check and warn, never error** (calibrations routinely violate it).

**Pricing (paper's form):** $C = S e^{-qT} P_1 - K e^{-rT} P_2$ (carry added to the paper's $q{=}0$ setup in the standard way), with $u_1 = \tfrac12, u_2 = -\tfrac12, a = \kappa\theta, b_1 = \kappa + \lambda - \rho\xi, b_2 = \kappa + \lambda$; **set λ = 0 and calibrate risk-neutral (κ\*, θ\*) directly** — options only identify starred parameters ($\kappa^* = \kappa + \lambda$, $\theta^* = \kappa\theta/(\kappa+\lambda)$).

Characteristic functions $f_j = \exp[C_j(\tau;\phi) + D_j(\tau;\phi)v + i\phi x]$, $x = \ln S$:
$$d = \sqrt{(\rho\xi\phi i - b_j)^2 - \xi^2(2u_j\phi i - \phi^2)}, \qquad g = \frac{b_j - \rho\xi\phi i + d}{b_j - \rho\xi\phi i - d}$$
$$C_j = (r{-}q)\phi i\tau + \frac{a}{\xi^2}\Big[(b_j - \rho\xi\phi i + d)\tau - 2\ln\frac{1 - ge^{d\tau}}{1 - g}\Big], \qquad D_j = \frac{b_j - \rho\xi\phi i + d}{\xi^2}\cdot\frac{1 - e^{d\tau}}{1 - ge^{d\tau}}$$
$$P_j = \frac12 + \frac1\pi\int_0^\infty \text{Re}\Big[\frac{e^{-i\phi\ln K} f_j(\phi)}{i\phi}\Big]\,d\phi$$

**Branch-cut requirement ("little Heston trap"):** the original $(+d, g)$ form develops complex-log discontinuities at long maturities. Implement the rotated form — flip to $-d$ and $\tilde g = 1/g$:
$$C_j = (r{-}q)\phi i\tau + \frac{a}{\xi^2}\Big[(b_j - \rho\xi\phi i - d)\tau - 2\ln\frac{1 - \tilde g e^{-d\tau}}{1 - \tilde g}\Big], \qquad D_j = \frac{b_j - \rho\xi\phi i - d}{\xi^2}\cdot\frac{1 - e^{-d\tau}}{1 - \tilde g e^{-d\tau}}$$
**Verify this exact form against Albrecher et al. (2007) before shipping** (§7). Add a continuity unit test: integrand smooth in φ for $T = 30$, extreme ρ.

**Quadrature (proposed defaults):** Gauss-Legendre with 128 nodes on $\phi \in (0, 200]$ after a $\phi \to$ transformed domain, or adaptive `scipy.integrate.quad` as the reference; CF evaluated **once per φ-grid and reused across strikes** (the paper's own optimization). Delta = $e^{-qT}P_1$ directly.

**Simulation — full-truncation Euler (fixes bugs #9–10):** with $v^+ = \max(v, 0)$:
$$v_{k+1} = v_k + \kappa(\theta - v_k^+)\Delta t + \xi\sqrt{v_k^+}\sqrt{\Delta t}\,Z_v, \qquad \ln S_{k+1} = \ln S_k + (r - q - \tfrac12 v_k^+)\Delta t + \sqrt{v_k^+}\sqrt{\Delta t}\,Z_s$$
$$Z_s = \rho Z_v + \sqrt{1 - \rho^2}\,Z_\perp \ \text{(one consistent correlation convention, documented)}$$
The asset update must use the **simulated path variance $v_k^+$** — the defining fix of bug #9. Andersen QE scheme: Phase 3, from Andersen (2008).

### 3.9 SABR (Hagan et al. 2002)

**Model:** $dF = \alpha F^\beta dW_1$, $d\alpha = \nu\alpha dW_2$, corr ρ; per-expiry smile model on the forward; prices via Black-76 with the implied vol below.

**Hagan Black-vol formula (lognormal vol; the production formula):**
$$\sigma_B(K, f) = \frac{\alpha}{(fK)^{\frac{1-\beta}2}\big[1 + \frac{(1-\beta)^2}{24}\ln^2\frac fK + \frac{(1-\beta)^4}{1920}\ln^4\frac fK\big]}\cdot\frac{z}{x(z)}\cdot\Big\{1 + \Big[\tfrac{(1-\beta)^2}{24}\tfrac{\alpha^2}{(fK)^{1-\beta}} + \tfrac{\rho\beta\nu\alpha}{4(fK)^{\frac{1-\beta}2}} + \tfrac{2-3\rho^2}{24}\nu^2\Big]T\Big\}$$
$$z = \frac\nu\alpha(fK)^{\frac{1-\beta}2}\ln\frac fK, \qquad x(z) = \ln\frac{\sqrt{1 - 2\rho z + z^2} + z - \rho}{1 - \rho}$$
ATM limit ($K \to f$): $z/x(z) \to 1$ (implement the limit explicitly — the raw ratio is 0/0); $\sigma_{ATM} = \frac{\alpha}{f^{1-\beta}}\{1 + [\ldots]T\}$ per the same bracket with $fK = f^2$.

- **α ↔ σ_ATM inversion:** the ATM equation is cubic in α; solve numerically (Brent) or by the cubic, **selecting the smallest positive real root**.
- **Calibration:** β fixed by convention (0, ½, 1) or backbone regression $\ln\sigma_{ATM} = \ln\alpha - (1-\beta)\ln f$ on historical pairs; fit (ρ, ν) with (β, σ_ATM) given — never fit β and ρ jointly to one smile (non-identifiable; established in the paper).
- **Risk conventions (established in the paper, adopted):** vega = bump α, equivalent to **proportional** (not parallel) vol-curve shifts, rescaled by $\sigma_B(K,f)/\sigma_{ATM}$; vanna = ∂/∂ρ; volga = ∂/∂ν; two delta conventions (α-fixed vs σ_ATM-fixed) exposed as an enum, default documented.
- **Wing-arbitrage guard (proposed):** after any fit, check density $e^{rT}\partial^2 C/\partial K^2 \ge 0$ (Breeden-Litzenberger) on a strike grid; warn on violation. Shifted SABR $(F + s)^\beta$ for near-zero/negative underlyings (Phase 3).

### 3.10 ARCH/GARCH (P-measure pipeline)

$r_t = \mu_t + \varepsilon_t$, $\varepsilon_t = \sigma_t z_t$; **GARCH(p,q):** $\sigma_t^2 = \omega + \sum_{i=1}^p\alpha_i\varepsilon_{t-i}^2 + \sum_{j=1}^q\beta_j\sigma_{t-j}^2$. GARCH(1,1): persistence $\alpha + \beta$; unconditional variance $\omega/(1 - \alpha - \beta)$; k-step forecast decays geometrically to it. Pipeline (established in the studied repo, adopted as the standard ladder): ADF **and** KPSS on returns → ARIMA mean equation + Ljung-Box on residuals → Engle ARCH-LM (`het_arch`) on residuals → specification search over (p, q) ranked by BIC → asymmetric candidates (GJR: extra $\gamma\varepsilon_{t-1}^2\mathbb 1[\varepsilon_{t-1}<0]$; EGARCH on $\ln\sigma_t^2$) → Student-t innovations. **Forecast evaluation:** rolling one-step forecasts vs. a realized-variance proxy under QLIKE loss $L(\sigmâ^2; RV) = RV/\sigmâ^2 - \ln(RV/\sigmâ^2) - 1$ with Diebold-Mariano comparison. Returns scaled ×100 before fitting (numerical stability; document the ω-units consequence). Implementation via the `arch` package (proposed) rather than hand-rolled MLE.

### 3.11 Statistical arbitrage

**Eigenportfolios:** standardize returns; PCA on the **correlation** matrix of the cross-section; top $k$ components = factors (k by variance-explained cutoff or Marchenko-Pastur noise edge — proposed); regress each stock's returns on the factor portfolios; residual = idiosyncratic component. Eigenvector sign/order matching across re-estimation windows required (align by maximal absolute correlation with the prior window's vectors, sign-fix by correlation sign). **Exact Avellaneda-Lee normalization of eigenportfolio weights and their entry/exit thresholds are NOT confirmed (paper not reviewed) — §7 Unresolved.**

**s-score (standard OU-from-AR(1) mapping; established econometrics):** fit the cumulative residual $X_t$ to AR(1) $X_{t+1} = a + bX_t + \zeta_t$ over a window; $\kappa = -\ln b/\Delta t$ (require $b \in (0,1)$), $m = a/(1-b)$, $\sigma_{eq} = \sqrt{\text{Var}(\zeta)/(1 - b^2)}$, $s_t = (X_t - m)/\sigma_{eq}$; discard names with half-life $\ln 2/\kappa$ above a threshold.

**Hedge-ratio ladder:**
1. **OLS on levels + cointegration gate:** $P^A_t = \alpha + \beta P^B_t + u_t$; Engle-Granger test = ADF on $\hat u_t$ with **residual-based (MacKinnon) critical values** (`statsmodels.tsa.stattools.coint`); under true cointegration $\hat\beta$ is super-consistent (rate T); on a spurious pair the regression estimates nothing — the gate is mandatory before use.
2. **Kalman random-walk β:** state $\theta_t = [\alpha_t, \beta_t]'$, transition $\theta_t = \theta_{t-1} + \eta_t$, $\eta \sim \mathcal N(0, Q)$; observation $y_t = [1, x_t]\theta_t + \epsilon_t$, $\epsilon \sim \mathcal N(0, R)$. Recursions: predict $\hat\theta_{t|t-1} = \hat\theta_{t-1}$, $P_{t|t-1} = P_{t-1} + Q$; innovation $e_t = y_t - H_t\hat\theta_{t|t-1}$, $S_t = H_tP_{t|t-1}H_t' + R$; gain $K_t = P_{t|t-1}H_t'/S_t$; update $\hat\theta_t = \hat\theta_{t|t-1} + K_te_t$, $P_t = (I - K_tH_t)P_{t|t-1}$. Only $Q/R$ matters for the gain; tune by MLE (prediction-error decomposition) or grid on hedged-residual stationarity (proposed). **API returns filtered estimates only by default; smoothed output requires an explicit `allow_lookahead=True` flag** (confirmed decision — look-ahead guard).
3. **Quantile regression:** $\hat\beta_\tau = \arg\min\sum\rho_\tau(y - \alpha - \beta x)$, $\rho_\tau(u) = u(\tau - \mathbb 1[u<0])$; default grid τ ∈ {0.05, 0.25, 0.5, 0.75, 0.95} (`statsmodels.QuantReg`); report $\beta_\tau$ profile and the median-vs-tail gap as a tail-dependence diagnostic.
4. **Endogeneity handling:** errors-in-variables attenuates $\hat\beta$ toward zero and is not cured by sample size. Provide 2SLS ($\beta_{IV}$ from projecting the regressor on instrument Z; first-stage F with a weak-instrument warning at F < 10) and total least squares (orthogonal regression via SVD) as alternatives; document that instrument validity is a human judgment, not a library guarantee.

### 3.12 Exposure engine

Per position (signed quantity n, contract multiplier $M$ — 100 for US equity options; equity shares: Δ=1, all else 0, M=1):

| Exposure | Formula |
|---|---|
| Delta dollars | $n\,M\,\Delta\,S$ |
| Gamma dollars (per 1% move) | $n\,M\,\tfrac12\Gamma(0.01S)^2$ |
| Vega dollars (per vol pt) | $n\,M\,\nu_{raw}/100$ |
| Theta dollars (per day) | $n\,M\,\Theta_{raw}/365$ |
| Vanna / volga dollars (smile books) | from SABR/Heston bumps, analogous scaling |

Scenario matrix: revalue the book on a grid of spot shocks × vol shocks (defaults ±10% × ±10 vol pts, configurable) — a batch pricing call, which is why all pricers vectorize. Persistence rule (confirmed): store **raw** Greeks per position/model/timestamp; dollar scalings computed in queries/views, never persisted.

---

## 4. Figures, Charts, and Graphics

For each graphic in the source material: what it shows, how to reproduce, and its data status. **No graphic below encodes exact data unless explicitly quoted; do not invent values.**

1. **"7 Option Pricing Models" infographic.** Taxonomy poster (models, best-for tags, resource links). No data. Reproduction: not needed; superseded by the comparison matrix in `docs/option-pricing-models.md` §9.
2. **Handwritten SV-models sheet.** SDEs for Heston/SABR/Rough-Heston/3-2/Bates with qualitative path sketches (mean-reverting $V_t$ around θ; lognormal $\alpha_t$; widening rough envelope; spike-and-fast-decay for 3/2; jumpy $S_t$ for Bates). Reproduce as simulated sample paths per §3.8/§3.9 dynamics with fixed seeds — illustrative only, no target values. Rough-Heston paths are Phase-4+ (non-Markovian simulation not specified here).
3. **"Pricing Models Used in Derivatives" sheet.** Formula summary + model/limitation matrix. Reproduce as the §9.2 decision table in the master doc. No data.
4. **SV evolution timeline graphic.** Chronology 1973→2009+; **dates in the graphic are partly wrong** (BSM shown 1976; ARCH 1987; rough vol 1998; "Helen White") — the reconciled table in `docs/stochastic-volatility-models.md` §5 is authoritative. Static table; no computation.
5. **TFSM00 Greek-sensitivity plots.** Each BS Greek vs. spot over a range. Reproduce: `plot_greek(greek, S_grid, fixed_params)` from the analytic formulas — a Phase-4 utility. Known source bug: its headline "Delta" metric displayed the price.
6. **ivganev convergence plots.** Binomial price vs. Δt → BS limit; put-call parity checks. Reproduce directly from §3.2 + §3.1; these become test assets, not just figures.
7. **732jhy variance-reduction comparison.** SE across estimators (plain / antithetic / delta-CV / delta+gamma-CV / combined) at fixed M. Reproduce with §3.3 on a fixed seed; assert SE ordering in tests.
8. **GARCH BIC heatmap (VolatilityPredictionProject).** p×q grid of BIC for GARCH(p,q) on S&P-500 simple returns ×100, zero-mean; winning cell GARCH(1,1), **annotated BIC ≈ 10,430 as observed in the notebook output** — value depends on their sample window and OpenBB pull; **exact replication impossible without their parquet data**; the method (grid + heatmap + argmin box) is fully reproducible on any return series.
9. **Heston (1993) Figure 1 / Figure 3** — return densities vs. ρ ∈ {−.5, 0, .5} and vs. ξ ∈ {0, .2, .4}, normalized to zero mean/unit variance, horizon 0.5y. Reproduce: density via CF inversion (FFT of $f_2$) or large-M simulation, parameters from the paper's Table 1: κ\*=2, θ\*=0.01, v₀=0.01, ρ=0 (except as varied), ξ=0.1 (except as varied), T=0.5, r=0, K=100. Fully reproducible.
10. **Heston (1993) Figure 2 / Figure 4** — (SV price − BS price) vs. spot 70–130. **Directly observed caption values (validation targets):** Fig 2: at ρ = −.5 and +.5, matched BS vols are **7.10%** and **7.04%**, ATM option values **$2.83** and **$2.81**; price differences peak around ±$0.10 near 90/110. Fig 4 caption prints BS vol **7.07%** and ATM value "**12.82**" — **almost certainly an OCR/typesetting artifact of $2.82** given identical parameters; treat the figure-4 ATM dollar value as approximate, flag in tests.
11. **Hagan (2002) Fig 1.1, 3.4–3.11** — SABR fits to June-99…Mar-00 Eurodollar option vols and m-into-n USD swaption smiles. **Cannot be replicated:** underlying Bloomberg (1999-03-23) and Cantor-Fitzgerald (2000-04-28) quotes are proprietary/not supplied. The *method* (per-smile (α, ρ, ν) fit at fixed β=1) is reproducible on synthetic or current data.
12. **Hagan (2002) Fig 2.2–2.4** — the local-vol indictment pictures: start from today's parabolic smile $\sigma_0(K) = \sigma + \gamma(K - f_0)^2$, imply local vol $\sigma_{loc}(F) = \sigma + 3\gamma(F - f_0)^2$, reprice by FDM after moving $f$, show the smile translating opposite to $f$ and lifting. Fully reproducible synthetically (choose e.g. σ=0.2, γ, f₀=100 — illustrative, not from the paper); an excellent Phase-4 demonstration notebook.
13. **Hagan (2002) Tables 3.1–3.2** — fitted ν and ρ by expiry × tenor (Apr-2000 USD swaptions). **Directly observed values** (quote, don't refit): ν from ~76.2% (1M×1Y) declining to ~24.5% (10Y×10Y); ρ from +4.2% (1M×1Y) to −33.7% (10Y×10Y). Usable as qualitative sanity anchors (ν falls, ρ grows negative with expiry), not as replication targets.
14. **Dempsey hedge-ratio monitors** — rolling/Kalman β drifting ≈0.8 → ≈1.3 over a sample; quantile-β fan across τ. **Exact pair and sample unknown — cannot replicate**; the method reproduces on any cointegrated pair (Phase-4 notebook: synthetic pair with programmed β drift, show OLS vs. rolling vs. filtered Kalman tracking).
15. **CodeArmo Merton artifacts** — simulated jump paths; MC-vs-closed-form check; model-generated IV smile; SPX calibration. **Recorded in our study notes:** closed form ≈ 14.50 vs. MC ≈ 14.60, vs. BS ≈ 8.92 on the tutorial's example — **re-verify the tutorial's exact parameters before hard-coding these as test targets** (tool outputs no longer in hand); the smile-generation figure reproduces from §3.6 + §3.7 (price a strike grid under Merton, invert to BS IVs).

---

## 5. Proposed Python Architecture

Package name `dlab` (**pending human sign-off**, §7). Python ≥ 3.11 proposed. Core dependencies: `numpy`, `scipy` (models); `statsmodels` (stat-arb/econometrics); `arch` (GARCH; proposed); `pytest` (+ `pytest-cov`); `pandas` **only** at the application/exposure layer, never inside `models/`. Optional: `matplotlib` for Phase-4 figure modules.

```
src/dlab/
├── core/
│   ├── instruments.py   # Option(style, right, K, T, multiplier), Position(instrument, qty)
│   ├── market.py        # Market(S, r, q, sigma=None); from_cost_of_carry(b); ScenarioGrid
│   └── result.py        # GreekVector(delta..rho, vanna, volga), PricingResult(price, greeks,
│                        #   stderr, diagnostics: dict)
├── models/
│   ├── black_scholes.py     # price/greeks, generalized carry, Black-76 helper, edge handling
│   ├── binomial.py          # crr_price (eur/amer), tree greeks, n/n+1 smoothing
│   ├── monte_carlo.py       # PathEngine (exact GBM, log-Euler, batching, rng);
│   │                        #   estimators: plain/antithetic/control-variates;
│   │                        #   asian_arithmetic (MC+CV), asian_geometric (closed form)
│   ├── finite_difference.py # ThetaSchemeSolver (explicit/implicit/CN), American projection,
│   │                        #   grid sizing, Rannacher, grid greeks
│   ├── approximations.py    # baw_price (corrected Newton + Brent fallback), bjs2002_price
│   ├── merton.py            # series price (recursive weights), jump path simulator,
│   │                        #   param converters (mu_j <-> multiplier)
│   └── heston.py            # trap-free CF, P1/P2 integrator (Gauss-Legendre), price/delta,
│                            #   full_truncation_euler simulator; feller_check -> warning
├── vol/
│   ├── implied.py           # implied_vol (Brent, bracketed, bound checks), vectorized
│   └── sabr.py              # hagan_vol (S2, ATM limit), alpha_from_atm, fit_smile(beta fixed),
│                            #   density_check (Breeden-Litzenberger), delta conventions enum
├── calibration/
│   └── least_squares.py     # CalibrationProblem(model_iv_fn, quotes, weights, bounds),
│                            #   fit(x0, multistart, warm_start) -> CalibrationResult
├── econometrics/
│   ├── diagnostics.py       # adf_kpss_report, ljung_box, arch_lm   (shared by garch & statarb)
│   └── garch.py             # spec_search(returns, pmax, qmax) -> BIC table; fit; forecast;
│                            #   qlike, diebold_mariano
├── statarb/
│   ├── factors.py           # eigenportfolios (corr-PCA, k selection, sign/order alignment)
│   ├── cointegration.py     # engle_granger gate, half_life, ou_from_ar1 -> s_score
│   └── hedge_ratios.py      # ols_levels, rolling_ols, KalmanHedgeRatio (filtered-only default),
│                            #   quantile_betas, tls_beta, iv_2sls (first-stage F warning)
├── exposures/
│   └── aggregate.py         # position -> GreekVector dispatch per model; dollar_exposures;
│                            #   scenario_matrix(book, spot_shocks, vol_shocks)
└── tests/                   # §9; mirrors module layout + cross-model tests
```

**The single pricing contract (all models):**
```
price(option: Option, mkt: Market, *, model_params..., greeks: bool = True,
      rng: np.random.Generator | int | None = None) -> PricingResult
```
`stderr` is `None` for deterministic methods; `diagnostics` carries method-specific info (iterations, S\*, truncation k, integration nodes, grid sizes, Feller flag). Whether `greeks=True` is the default is an open sign-off question (§7).

**Dependency order:** `core` → `black_scholes` → {`binomial`, `monte_carlo`} → `finite_difference` → `approximations` (needs BS) → `merton` (needs BS + MC) → `heston` (needs MC) → `vol` (needs BS; sabr standalone) → `calibration` (needs vol + models) → `econometrics` → `statarb` (needs econometrics.diagnostics) → `exposures` (needs everything above it). Reusable beyond this project: `core.result`, `monte_carlo.PathEngine`, `calibration`, `econometrics.diagnostics`.

---

## 6. Implementation Logic

Per module: inputs → process → outputs → edge cases/stability → performance → validation. (Established mathematics vs. proposed heuristics is marked; anything labeled "default" without a literature citation is a proposed heuristic.)

**6.1 `black_scholes`.** Inputs: arrays S, K, T, σ, scalars/arrays r, q, right. Process: §3.1 with shared d₁/d₂ computed once. Edge: T=0/σ=0 branches via `np.where`, input validation, no bare `except`. Performance: pure numpy broadcasting; this function is the hot inner loop of BAW, Merton, implied vol, and scenario grids — no Python loops. Validation: parity identity; Greeks vs. central-difference bumps (rel. tol 1e-5); textbook golden values.

**6.2 `binomial`.** Inputs: option, market, n. Process: one array of terminal payoffs, rolled back n times with `np.maximum` for American; Greeks read at steps 1–2 before overwriting (retain the first three slices). Edge: assert no-arbitrage on p ∈ (0,1); n ≥ 3 for tree Greeks. Performance: O(n²) ops on vectorized slices; n=1000 American in milliseconds. Validation: European CRR → BS (|diff| ≤ tol(n), decreasing); American ≥ European ≥ intrinsic; American call with q=0 equals European.

**6.3 `monte_carlo`.** Inputs: option/payoff callable, market, M, N, estimator flags, rng. Process: §3.3; batch M (default 2²⁰ paths/batch, proposed) accumulating sums and sum-of-squares. Edge: antithetic requires even M; CV requires path grids; both rights tested. Stability: generate normals once per batch; Welford or two-pass variance. Performance: (batch, N) arrays; no per-path Python loops. Validation: plain-MC within 3·SE of BS (seeded); Var(CV estimator) < Var(plain) on fixed seed; geometric-Asian MC within 3·SE of its closed form; arithmetic ≥ geometric Asian price.

**6.4 `finite_difference`.** Inputs: option, market, scheme, (Nj, Nt or auto), american flag. Process: §3.4; banded solve; projection after each step; grid Greeks. Edge: payoff kink on-grid (place K on a node — proposed); explicit-scheme stability asserted; boundary rows consistent with linearity condition. Performance: O(Nj·Nt); CN with Nj≈400, Nt≈200 adequate for vanilla (proposed defaults). Validation: European CN → BS (2nd-order in Δt observed empirically); American put vs. 1000-step CRR within tolerance; Rannacher removes CN oscillation at the strike (test gamma positivity near K).

**6.5 `approximations` (BAW; BjS).** Inputs: option, market (b derived). Process: §3.5; b ≥ r call shortcut; Newton with corrected slope; Brent fallback on bracket [K, 10K] (call) when Newton diverges or leaves the bracket. Edge: T→0 (American→intrinsic vs European limit), deep ITM where S ≥ S\* immediately. Performance: vectorize over strikes by looping only the scalar root-find (or vectorized Newton with per-element convergence masks — proposed). Validation: **BAW vs. 1000-step CRR across a moneyness×maturity×(b) lattice, max abs error within published-order tolerance (set empirically, document)**; b ≥ r call identity with European. BjS: blocked on source transcription (§7).

**6.6 `merton`.** Inputs: option, market, (σ, λ, μ_J, δ). Process: §3.6 recursive series over the vectorized BS core; simulator in PathEngine. Edge: λ=0 reduces exactly to BS (test); large λT truncation cap; δ→0 reduces to shifted-drift BS. Validation: series ↔ MC within 3·SE; smile generation produces a convex IV smile for OTM wings; re-verified CodeArmo example (§4.15).

**6.7 `heston`.** Inputs: option, market, (κ, θ, ξ, ρ, v₀). Process: trap-free CF; fixed Gauss-Legendre nodes shared across strikes; P₁, P₂; price & delta. Edge: φ→0 integrand limit handled analytically; very small ξ (→ near-deterministic variance: compare to BS with averaged variance); long T continuity test (the trap test). Stability: complex128 throughout; no `np.log` on negative-real-axis crossings (the trap-free form's purpose). Performance: CF reuse across K; vectorize nodes×strikes as a 2-D complex array. Validation: MC (full-truncation, small Δt, large M) ↔ CF within 3·SE — **the test that catches bug #9 by construction**; ρ=0 symmetric smile; ATM ≈ BS at matched total variance; long-T price → BS(θ\*).

**6.8 `vol.implied` / `vol.sabr`.** Implied: bracket checks, Brent, vectorized; reject sub-intrinsic quotes with a named error. SABR: formula with series-expanded z/x(z) for |z| < 1e-6 (proposed cutoff); ATM cubic root selection; fit (ρ, ν) by least squares with bounds ρ ∈ (−0.999, 0.999), ν > 0; density check post-fit. Validation: ν→0, β=1 ⇒ σ_B = α exactly (flat Black); round-trip α ↔ σ_ATM; fitted smile reprices input vols within tolerance; (advanced, Phase 4) Hagan formula vs. direct MC of the SABR SDE at moderate ν√T.

**6.9 `calibration`.** Generic residual builder in IV space, vega weights, bounds, multistart (proposed: 5 LHS starts), warm start; returns parameters, objective, per-quote residuals, convergence info. Validation: synthetic round-trips — generate quotes from known (Merton, Heston) parameters, recover them within tolerance from perturbed starts; demonstrate the §2.4 bug-#15 pathology (single-expiry ITM-heavy price-space fit mis-identifies σ) as a cautionary test.

**6.10 `econometrics` + `garch`.** Diagnostics return tidy result objects (statistic, p-value, lags, conclusion string). Spec search mirrors the studied repo: grid (p, q) with p ≥ 1, zero-mean or ARMA mean, BIC table + argmin; forecasting via `arch` with rolling re-fit; QLIKE/DM evaluation. Validation: simulate GARCH(1,1) with known (ω, α, β), recover within CI; on real S&P-like data GARCH(1,1) should be at/near the BIC optimum (qualitative, per Hansen-Lunde and the studied repo's result).

**6.11 `statarb`.** Factors: corr-PCA via SVD on standardized returns; alignment across windows as §3.11. Cointegration: `coint` gate before any β is marked "tradeable". Kalman: recursions as §3.11 (2-state); Q/R via MLE (prediction-error likelihood) with grid fallback; **filtered output default, smoothed behind `allow_lookahead=True`**. Quantile: statsmodels per τ; TLS via SVD; 2SLS with first-stage F. Validation: synthetic cointegrated pair with programmed β path — Kalman tracks with lag, fixed OLS doesn't, hedged-residual ADF stat better under Kalman; EV simulation shows OLS attenuation and TLS/IV recovery; quantile β on simulated tail-dependent data separates τ=0.05 from τ=0.5.

**6.12 `exposures`.** Dispatch table instrument→model (config-driven; American single-names → BAW or CRR, index options → BS or Heston — policy is user configuration, not hard-coded). Dollar formulas §3.12; scenario matrix as one vectorized revaluation per (shock-pair). Validation: a hand-computed 3-position book; equity-only book reduces to net share Δ$; scenario matrix center cell equals base-case book value.

---

## 7. Assumptions and Open Questions

**Confirmed (established in the conversation/source material):**
- Risk-neutral framework; generalized carry everywhere; Black-76 as the b=0 case.
- Raw calculus Greeks in core, display scaling at the edge; calendar theta sign.
- Vectorization-first; seeded reproducibility; SE reported with every stochastic estimate (pair-average SE for antithetic).
- Cross-validation test triangle as the acceptance mechanism (each catalogued bug has a corresponding test).
- Implement from mathematics/primary sources, not from the studied (often unlicensed) code.
- Heston: calibrate risk-neutral starred parameters, λ=0 in code; trap-free CF; full-truncation Euler minimum for simulation; Feller as warning.
- SABR: β fixed by convention/backbone, never co-fit with ρ; proportional vega shifts; vanna/volga as first-class book risks; two documented delta conventions.
- Merton: named dual jump parameterization with explicit converters; recursive Poisson weights; IV-space vega-weighted multi-expiry calibration.
- Stat-arb: cointegration gate before trusting level-regression β; Kalman filtered-only in backtests; endogeneity treated as bias, not noise.
- Exposure persistence: raw Greeks stored, scalings computed downstream.
- pytest as the test framework; tests delivered with, not after, each module.

**Proposed (reasonable defaults requiring validation):**
- ACT/365 day count; FDM domain half-width 5σ√T and Nj/Nt defaults; Gauss-Legendre 128 nodes on φ ∈ (0, 200]; MC batch size 2²⁰; bump sizes in §3.0; calibration bounds in §3.7; truncation tolerances in §3.6; n/n+1 binomial smoothing as default; `arch` and `statsmodels` as the econometrics backbones; Marchenko-Pastur factor-count rule; Kalman Q/R by MLE; strike-on-node FDM grid alignment; discrete geometric-Asian parameterization in §3.3 (verify vs. Kemna-Vorst/Haug).
- CodeArmo cross-check numbers (14.50/14.60/8.92) as test targets — pending parameter re-verification.

**Unresolved (materially affects implementation; do not silently fill):**
1. **Four design sign-offs (human):** package name (`dlab`?); Python floor (3.11+?); Phase-1 scope (all seven families vs. BS+binomial+MC first); Greeks always-on vs. opt-in flag.
2. **Bjerksund-Stensland 2002 formulas** — not transcribed; requires the original paper or Haug before `bjs2002_price` can be written.
3. **Andersen QE scheme details** (Phase-3 Heston simulation) — from Andersen (2008).
4. **Exact trap-free Heston CF form** — verify §3.8 against Albrecher et al. (2007).
5. **Avellaneda-Lee specifics** — eigenportfolio weight normalization, s-score entry/exit thresholds, factor count used — pending the 2010 paper (currently notes-only).
6. **Market-data layer** — no vendor/schema was specified for live option chains or return series (the GARCH repo used OpenBB; nothing confirmed for options). Exposure-engine SQL schema and Flask API shapes are undefined beyond the raw-Greeks rule.
7. **Which smile model serves the equity desk's exposure Greeks** (Heston-based vs. SABR-as-interpolator vs. flat-vol per strike) — a policy decision the engine must take as configuration.
8. **Rough Heston / rough volatility implementation** — explicitly deferred; no numerical scheme specified (fractional Riccati or Markovian approximation would need its own spec).
9. **Day-count and calendar handling for real positions** (holidays, expiry-time-of-day) — unaddressed.

---

## 8. Implementation Priorities

**Phase 1 — Minimal working implementation.** Deliverables: `core`, `black_scholes` (+Black-76), `binomial` (European+American, tree Greeks), `monte_carlo` (exact GBM, antithetic, delta-CV, geometric+arithmetic Asian), `approximations.baw`, `vol.implied`; pytest suite for all of it. Acceptance: all §9 Phase-1 tests green; parity/convergence/3·SE/BAW-vs-CRR assertions pass; every public function docstring states conventions; no pandas imports inside `models/`.

**Phase 2 — Mathematical & statistical validation + the harder models.** Deliverables: `finite_difference` (3 schemes, American projection, Rannacher), `merton` (series + simulator), `heston` (trap-free CF + full-truncation MC), `vol.sabr`, `calibration` round-trips, `econometrics` + `garch` pipeline. Acceptance: Merton series↔MC and Heston CF↔MC agree within 3·SE; Heston long-T continuity test passes; SABR ν→0 identity and density check pass; synthetic calibration round-trips recover parameters; GARCH simulation-recovery test passes.

**Phase 3 — Extensions & optimizations.** Deliverables: Bjerksund-Stensland 2002 (after source acquisition), Leisen-Reimer trees, LSM American MC, PSOR, Andersen QE, Bates (Heston CF × Merton jump CF), shifted SABR, Student-t/GJR/EGARCH candidates, `statarb` module complete (factors, cointegration gate, Kalman, quantile, TLS/2SLS), `exposures.aggregate` + scenario matrices. Acceptance: Bates reduces to Heston at λ=0 and to Merton at ξ→0, v₀=θ=σ²; LSM within tolerance of CRR American; statarb synthetic-recovery tests pass; book-level exposure example reproduces hand calculations.

**Phase 4 — Research replication, visualization, reporting.** Deliverables: notebooks/figure modules reproducing — Heston Figures 1–4 with Table-1 parameters (hitting the §4.10 caption values within stated tolerance); the Hagan local-vol smile-dynamics demonstration (§4.12); Merton IV-smile generation; GARCH BIC heatmap on user data; Kalman-vs-OLS β tracking demo; variance-reduction SE ladder chart; 0DTE Greek-surfaces-vs-hours stress module; exposure reporting (SQL schema + Flask endpoints) once §7-6 is resolved. Acceptance: each notebook runs clean from a fresh environment with seeds fixed; replication limits (§4, §9) documented inline.

---

## 9. Verification and Testing

Framework: **pytest**, deterministic seeds, module-mirrored layout, cross-model tests in `tests/test_cross_model.py`. Target: every bug in §2.4 has a test that would have caught it.

**Unit tests / invariants (all phases):**
- Put-call parity for every European pricer (BS, Black-76, CRR-European, MC within SE, FDM, Merton, Heston).
- No-arbitrage bounds: price ∈ [discounted intrinsic on forward, Se^{-qT}]; monotonicity in σ; convexity in K (sampled); American ≥ European ≥ intrinsic; American-call = European when b ≥ r (BS/CRR/BAW agree).
- Greeks vs. central-difference bumps for every analytic/semi-analytic Greek.
- Theta sign convention test (long ATM option: Θ < 0) — catches bug #8.
- Antithetic SE computed on pair averages (regression test vs. a hand computation) — catches #5.
- Put branches of every estimator executed — catches #4.
- Vectorization: array inputs return correctly shaped outputs equal to scalar loops.

**Convergence tests:** CRR → BS in n (monotone envelope after n/n+1 smoothing); FDM → BS in (Δt, Δx) with expected orders (empirical slope check); MC SE ∝ 1/√M (log-log slope ≈ −½).

**Cross-model triangle:** on a shared parameter grid — BS = CRR(large n) = FDM(CN) = MC(±3SE) for Europeans; BAW ≈ CRR-1000 for Americans (tolerance documented); Merton series = Merton MC (±3SE); Heston CF = Heston full-truncation MC (±3SE); λ=0 Merton = BS; ξ→0 Heston ≈ BS; Bates degenerations (Phase 3).

**Benchmark / golden values:**
- Heston (1993) Table-1 setup: ATM values ≈ $2.83 (ρ=−.5) and $2.81 (ρ=+.5) with matched BS vols 7.10%/7.04% — tolerance ±$0.02 (figure-caption precision); Fig-4's "12.82" treated as suspect (likely 2.82) and tested loosely with a comment.
- CodeArmo Merton example (≈14.50 series / ≈14.60 MC / ≈8.92 BS) — **activate only after re-verifying the tutorial's parameters** (§4.15).
- Textbook BS values (e.g., Hull-style vectors) — agent to source and cite in test comments.
- SABR qualitative anchors: fitted ν decreasing and ρ increasingly negative with expiry on any realistic rates surface (sanity, not equality).

**Statistical tests:** GARCH(1,1) parameter recovery on simulated data (CI coverage); ADF/KPSS/Ljung-Box/ARCH-LM behavior on simulated null/alternative series; Kalman β tracking error < fixed-OLS error on synthetic drifting-β pairs; EG gate rejects independent random walks at nominal size (Monte-Carlo size check); quantile-β separation on tail-dependent simulations; attenuation-bias demonstration with TLS/IV recovery.

**Edge cases:** T=0, σ=0, S=K exactly, deep ITM/OTM (|d₁| > 8 — CDF saturation), very long T (Heston trap test at T=30), λT large (Merton truncation), ρ → ±1 (Heston/SABR), ν=0 SABR identity, negative p guard in CRR (high r·Δt), FDM payoff-kink gamma positivity.

**Replication impossible (document, don't fake):** Hagan's 1999–2000 market fits (proprietary quotes); the GARCH repo's exact BIC = 10,430 (private data sample); Dempsey's specific pair (unidentified); Avellaneda-Lee portfolio results (paper + universe not in hand); CodeArmo SPX calibration output (chain snapshot not preserved).

---

## 10. Coding Agent Handoff

**Recommended execution order** (respects §5 dependency graph):
1. Repo scaffolding: `pyproject.toml`, `src/dlab/`, pytest config, CI hook (ruff + pytest), `conftest.py` with shared fixtures (standard option/market parameter grids, seeded rng).
2. `core` (instruments, market, result) + its tests.
3. `black_scholes` + parity/Greek/edge tests. **Nothing else starts until this is green — it is the reference implementation for everything.**
4. `binomial` + convergence tests. 5. `monte_carlo` + SE/CV tests. 6. `vol.implied`. 7. `approximations.baw` + CRR cross-check. ← **end of Phase 1; stop for human review.**
8. `finite_difference`. 9. `merton`. 10. `heston`. 11. `vol.sabr`. 12. `calibration`. 13. `econometrics`/`garch`. ← end of Phase 2 review gate.
14. Phase-3 items in §8 order (BjS blocked on source; QE blocked on source). 15. `statarb`. 16. `exposures`. 17. Phase-4 replication notebooks.

**Critical dependencies:** numpy ≥ 2.0 compatibility (no `np.math`; fixes #14); scipy (stats, optimize, linalg, integrate); statsmodels (coint, QuantReg, diagnostics); `arch` (decision pending — hand-rolled MLE is the fallback); complex128 discipline in `heston.py`.

**Major technical risks:** (1) Heston branch cuts — mitigated by the rotated CF + the T=30 continuity test, but verify the form against Albrecher 2007; (2) BAW Newton non-convergence in corners (short T, extreme b) — Brent fallback mandatory; (3) CIR discretization bias at coarse Δt — document Δt requirements for the MC↔CF test; (4) calibration non-convexity — multistart + warm start + regularization hooks; (5) look-ahead leakage in statarb backtests — the `allow_lookahead` flag plus code review of any `smooth` usage; (6) silent convention drift (theta signs, vega scaling) — the docstring-convention rule plus the sign tests; (7) float overflow in naive binomial coefficient code — never form factorials.

**Decisions requiring human review before/at the Phase-1 gate:** the four design sign-offs (§7-1); BjS source acquisition; `arch` adoption; day-count policy; exposure-engine model-dispatch policy (§7-7); market-data layer scope (§7-6); whether CodeArmo numbers graduate to hard test targets after re-verification.

**Definition of completion:** all Phase-1–2 modules implemented with the §9 suite green under fixed seeds; every §2.4 bug demonstrably caught by a named test; public API documented with conventions; `pytest -q` clean on a fresh clone with pinned dependencies; the four §7-1 decisions recorded in `DESIGN.md` as resolved; replication notebooks (Phase 4) runnable end-to-end with their irreproducibility notes intact. Anything in §7-Unresolved that remains open at handoff-back must appear in the agent's closing report, not be silently resolved.

---

*End of specification. Prepared from the derivatives-lab research conversation (option-pricing model studies, reference-code reviews, Heston 1993 and Hagan 2002 full reads, stochastic-volatility family analysis, ARCH/GARCH pipeline study, and statistical-arbitrage estimator research). The companion documents listed in the header provide extended derivations and the complete bug catalog.*
