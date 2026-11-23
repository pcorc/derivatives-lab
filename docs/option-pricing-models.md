# Option Pricing Models — Master Study Document

> **Status:** Living document — v0.1 (2026-07-10)
> **Scope:** The 7 core option pricing frameworks, studied from first principles plus a code review of each reference implementation from the source infographic.
> **How to use:** Each model section follows the same skeleton — *Intuition → Math → Assumptions → Greeks/Practical → When to use → Resource study (what the reference code does, what it gets right, what's broken, what we'll do better)*. The comparison tables and the 0DTE/triple-witching lens at the end tie everything together.
> **This feeds:** `derivatives-lab`, our grand derivatives repository. White paper summaries from other chats layer in on top of this foundation (see `ROADMAP.md`).

---

## Table of Contents

1. [The Big Picture: One Goal, Many Tools](#big-picture)
2. [Model 1 — Black-Scholes(-Merton)](#model-1)
3. [Model 2 — Binomial (Cox-Ross-Rubinstein)](#model-2)
4. [Model 3 — Monte Carlo Simulation](#model-3)
5. [Model 4 — Finite Difference Methods](#model-4)
6. [Model 5 — Analytical Approximations (BAW, Bjerksund-Stensland)](#model-5)
7. [Model 6 — Stochastic Volatility (Heston)](#model-6)
8. [Model 7 — Jump-Diffusion (Merton, Kou)](#model-7)
9. [Cross-Model Comparison](#comparison)
10. [The 0DTE / Vol Spike / Triple Witching Lens](#odte-lens)
11. [Fund Exposure Integration Notes](#exposure-notes)
12. [Bug & Gotcha Catalog from the Reference Code](#bug-catalog)
13. [Glossary](#glossary)
14. [Changelog & Backlog](#changelog)

---

<a name="big-picture"></a>
## 1. The Big Picture: One Goal, Many Tools

Every model in this document is trying to compute the same number: the arbitrage-free price of a claim whose payoff depends on an underlying asset. Under the risk-neutral pricing framework, that price is always the same expression:

$$V_0 = e^{-rT}\,\mathbb{E}^{\mathbb{Q}}\left[\,\text{payoff}(S_T, \text{path})\,\right]$$

The models differ only in **(a)** what dynamics they assume for $S_t$ under the risk-neutral measure $\mathbb{Q}$, and **(b)** how they evaluate that expectation:

| Evaluation strategy | Models |
|---|---|
| Solve the expectation in closed form | Black-Scholes, Merton jump-diffusion (series), Heston (semi-closed via characteristic function) |
| Discretize time into a lattice and roll back | Binomial / trinomial trees |
| Sample paths and average | Monte Carlo |
| Solve the equivalent PDE on a grid | Finite difference methods |
| Approximate the hard part analytically | Barone-Adesi & Whaley, Bjerksund-Stensland |

Two consequences worth internalizing:

**Same assumptions ⇒ same price.** A binomial tree with CRR parameters, an FDM grid, and a Monte Carlo simulation all priced under GBM converge to the Black-Scholes price as their discretizations refine. This is the single most useful validation technique we have: *every numerical implementation in our library must be tested against the BS closed form in the European/GBM limit.*

**Different assumptions ⇒ different prices, and the market prices none of them exactly.** The market's disagreement with Black-Scholes is visible directly in the implied volatility smile/skew. Stochastic volatility and jump models exist precisely to reproduce that smile endogenously. "Models are tools, not truth" — each one is a lens whose distortions you must know before you trust what it shows you.

**Key shared machinery** (used everywhere, defined once):

- **Risk-neutral drift.** Under $\mathbb{Q}$, the expected return of the asset is the cost of carry, not the real-world drift $\mu$. For an asset with continuous dividend yield $q$: drift $= r - q$. The generalized cost-of-carry parameter $b$ unifies underlyings: $b = r$ (non-dividend stock), $b = r - q$ (dividend payer / index), $b = 0$ (options on futures, Black-76), $b = r - r_f$ (FX, Garman-Kohlhagen).
- **No-arbitrage bounds & put-call parity** (European, carry $q$): $C - P = S e^{-qT} - K e^{-rT}$. Any pricer that violates parity is wrong before you check anything else — we bake this into the test suite.
- **Greeks are the actual product.** For a fund running exposures across equity and option books, prices are almost incidental; the deliverables are $\Delta, \Gamma, \nu, \Theta, \rho$ and their dollar-aggregated versions. Every model section covers how its Greeks are obtained (analytic vs. finite-difference bump vs. read-off-the-lattice).

---

<a name="model-1"></a>
## 2. Model 1 — Black-Scholes(-Merton)

### 2.1 Intuition

Assume the stock follows geometric Brownian motion (GBM) — continuous paths, constant volatility, log-normal terminal distribution. Then a European option's payoff can be **perfectly replicated** by continuously rebalancing a portfolio of the stock and the risk-free bond. Perfect replication means the option has exactly one arbitrage-free price, and remarkably, the stock's real-world expected return $\mu$ drops out entirely. Only volatility matters.

### 2.2 Dynamics and formula

Risk-neutral SDE:

$$dS_t = (r - q)\,S_t\,dt + \sigma\,S_t\,dW_t
\quad\Longrightarrow\quad
S_T = S_0\,\exp\!\Big[(r - q - \tfrac{\sigma^2}{2})T + \sigma\sqrt{T}\,Z\Big],\; Z\sim\mathcal N(0,1)$$

Prices (with continuous dividend yield $q$; set $q=0$ to recover the textbook form on the infographic):

$$C = S_0 e^{-qT} N(d_1) - K e^{-rT} N(d_2), \qquad
P = K e^{-rT} N(-d_2) - S_0 e^{-qT} N(-d_1)$$

$$d_1 = \frac{\ln(S_0/K) + (r - q + \sigma^2/2)\,T}{\sigma\sqrt{T}}, \qquad d_2 = d_1 - \sigma\sqrt{T}$$

Interpretation that actually sticks: $N(d_2)$ is the risk-neutral probability the option finishes in the money; $S_0 e^{-qT} N(d_1)$ is the present value of receiving the stock *conditional on exercise* (the $d_1$ vs $d_2$ gap is the covariance between the stock level and the exercise event).

### 2.3 Assumptions (and what each one breaks)

| Assumption | Reality check | Which model fixes it |
|---|---|---|
| Constant volatility | Vol clusters, mean-reverts, spikes; smile/skew exists | Heston (Model 6) |
| Continuous paths (no gaps) | Earnings, macro prints, overnight gaps | Merton/Kou (Model 7) |
| European exercise only | US single-name equity options are American | Binomial, FDM, BAW (Models 2, 4, 5) |
| Log-normal returns / thin tails | Fat tails, skewness in realized returns | Jumps + stochastic vol |
| Frictionless continuous hedging | Transaction costs, discrete rebalancing | Practical hedging literature (backlog) |
| Constant known $r$ | Rate curves move | Usually second-order for short-dated equity options |

### 2.4 Greeks (analytic, with carry $q$)

| Greek | Call | Put | Notes |
|---|---|---|---|
| Delta $\partial V/\partial S$ | $e^{-qT}N(d_1)$ | $-e^{-qT}N(-d_1)$ | Hedge ratio; call delta ∈ (0, 1) |
| Gamma $\partial^2 V/\partial S^2$ | \multicolumn{2}{c}{$\dfrac{e^{-qT}\varphi(d_1)}{S\sigma\sqrt{T}}$} | Same for call/put; explodes ATM as $T\to0$ |
| Vega $\partial V/\partial \sigma$ | \multicolumn{2}{c}{$S e^{-qT}\varphi(d_1)\sqrt{T}$} | Same for call/put; collapses as $T\to0$ |
| Theta $\partial V/\partial t$ | $-\dfrac{S e^{-qT}\varphi(d_1)\sigma}{2\sqrt{T}} - rKe^{-rT}N(d_2) + qSe^{-qT}N(d_1)$ | $-\dfrac{S e^{-qT}\varphi(d_1)\sigma}{2\sqrt{T}} + rKe^{-rT}N(-d_2) - qSe^{-qT}N(-d_1)$ | Quote per-day as $\Theta/365$ |
| Rho $\partial V/\partial r$ | $KTe^{-rT}N(d_2)$ | $-KTe^{-rT}N(-d_2)$ | Quote per 1% as $\rho/100$ |

($\varphi$ = standard normal pdf.) Convention traps: vendor systems differ on per-day theta, per-1%-vol vega, per-1%-rate rho. Our library returns **raw calculus Greeks** and applies display scaling only at the presentation layer — mixing the two inside pricing code is a classic source of silent errors.

### 2.5 Where it's used in practice

Quoting convention and benchmark (IV is "the wrong number in the wrong formula to get the right price"), instant pricing/greeking of large books, control variate for fancier models, and the inner engine of both BAW (Model 5) and the Merton series (Model 7). **Best for:** European options, quick pricing, benchmarking — exactly as the infographic says.

### 2.6 Resource study — `TFSM00/Black-Scholes-Calculator` (MIT license)

**What it is.** A Streamlit web app: BS price plus all five Greeks with sensitivity plots over a spot range. Clean educational structure — one function per Greek, formulas matching §2.4 with $q=0$.

**What it does well.** Correct call/put prices and Greeks (theta returned per-day via `/365`, vega and rho scaled per-1% via `*0.01`); good README covering assumptions; visualizing Greeks vs. spot is exactly how intuition gets built (watch gamma peak ATM, delta S-curve steepen as $T\to0$).

**What we found (study notes).**
1. **UI bug:** the "Delta" metric displays `blackScholes(...)` — the *price* — instead of `optionDelta(...)`. The plots use the correct function; only the headline metric is wrong. Lesson: numbers that happen to look plausible are the most dangerous kind of bug.
2. **No dividend yield $q$** — unusable as-is for index options (SPX carries a real dividend yield) or futures options.
3. `d1, d2` recomputed inside every function (6× duplication), and `d2` computed even where unused — fine for a demo, but our library computes shared intermediates once.
4. Bare `try/except` blocks that swallow math errors and print a UI message — silently hides domain errors like $T=0$ or $\sigma=0$. We validate inputs explicitly instead.

**Carry-forward for our repo:** a vectorized generalized BSM (`b`/`q`-aware) with analytic Greeks, explicit edge-case handling ($T\to0$: price → intrinsic, delta → Heaviside), and the Greek-visualization idea rebuilt as a proper function of the library rather than app code.

---

<a name="model-2"></a>
## 3. Model 2 — Binomial (Cox-Ross-Rubinstein)

### 3.1 Intuition

Chop time-to-expiry into $n$ steps. Each step the price moves up by factor $u$ or down by $d$. In a one-step world with two outcomes and two instruments (stock + bond), *any* payoff can be replicated — so pricing is forced, and it looks like discounting an expectation under an artificial "risk-neutral" probability $p$ that has nothing to do with the real-world odds of up vs. down. Chain the steps into a tree and roll the value backward from expiry.

### 3.2 Math

Risk-neutral (martingale) up-probability, with carry:

$$p = \frac{e^{(r-q)\Delta t} - d}{u - d}, \qquad \text{no-arbitrage requires } d < e^{(r-q)\Delta t} < u$$

**CRR parameterization** (matches vol and guarantees a recombining tree): $u = e^{\sigma\sqrt{\Delta t}},\; d = 1/u$. As $n \to \infty$, the tree price converges to Black-Scholes (Cox-Ross-Rubinstein 1979) — the binomial terminal distribution converges to the log-normal.

**European pricing** can skip the rollback and sum over the terminal distribution directly:

$$V_0 = e^{-rT}\sum_{k=0}^{n}\binom{n}{k} p^k (1-p)^{n-k}\,\text{payoff}\big(S_0 u^k d^{n-k}\big)$$

**American pricing** is where the tree earns its keep. Backward induction with an early-exercise check at every node:

$$V_{i,j} = \max\Big(\underbrace{\text{intrinsic}(S_{i,j})}_{\text{exercise now}},\; \underbrace{e^{-r\Delta t}\big[p\,V_{i+1,j+1} + (1-p)\,V_{i+1,j}\big]}_{\text{continuation value}}\Big)$$

The set of nodes where exercise wins traces out the **early exercise boundary** — the same object BAW approximates analytically in Model 5.

### 3.3 Practical notes

- **Greeks from the tree:** delta and gamma read directly off nodes at steps 1–2 ($\Delta \approx (V_{1,1}-V_{1,0})/(S_{1,1}-S_{1,0})$); theta from the recombining center node two steps in. Cheaper and smoother than re-pricing with bumps.
- **Convergence is oscillatory** in $n$ (the "saw-tooth" as the strike moves relative to terminal nodes). Standard fixes: average $n$ and $n+1$, or Richardson extrapolation. Rule of thumb: 500–1000 steps for penny-accurate American equity options.
- **Discrete dividends** are handled naturally by shifting the tree at the ex-div date — one of the tree's genuine advantages over closed forms.
- Cousins: Jarrow-Rudd (equal-probability) trees, trinomial trees (equivalent to explicit FDM — see Model 4), Leisen-Reimer trees (much faster convergence, on our backlog).

### 3.4 Resource study — `ivganev/binomial-option-pricing`

**What it is.** A single Jupyter notebook building the model from Steven Roman's *Introduction to the Mathematics of Finance*: martingale probability with a no-arbitrage `assert`, the European terminal-sum formula, an every-loop **put-call parity check**, convergence plots as $\Delta t \to 0$, and a numerical demonstration that CRR converges to Black-Scholes.

**What it does well.** The theory exposition is the best of all seven resources: the martingale probability is front and center, and asserting put-call parity inside the example loop is exactly the "invariants as tests" discipline we want. The convergence-to-BS section is a ready-made unit test design.

**What we found (study notes).**
1. **It cannot price American options.** It implements only the terminal-distribution summation — there is no tree data structure and no backward induction, so no early-exercise check is possible. Notable because "handles American options" is the binomial model's headline feature on the infographic; the linked resource doesn't actually demonstrate it. Gap #1 for our implementation.
2. Hand-rolled `choose()` builds binomial coefficients via floating-point products — fine at $n=20$, drifts at large $n$. Working in log-space (or just doing the rollback, which never forms coefficients) avoids it.
3. Everything is scalar Python + `math.exp` — no vectorization; pricing a strike grid at $n=1000$ would crawl.

**Carry-forward for our repo:** a vectorized CRR engine holding one numpy array per time-slice (never the full tree), American exercise via `np.maximum(intrinsic, continuation)` in the rollback, tree-read Greeks, parity + BS-convergence tests lifted straight from this notebook's ideas.

---

<a name="model-3"></a>
## 4. Model 3 — Monte Carlo Simulation

### 4.1 Intuition

If you can *simulate* the risk-neutral world, you can price anything you can write a payoff for: draw $M$ paths, compute each payoff, average, discount. The law of large numbers guarantees convergence; the central limit theorem tells you exactly how fast — the standard error shrinks as $1/\sqrt{M}$, independent of problem dimension. That dimension-independence is why MC owns the territory of path-dependent and multi-asset payoffs where lattices and PDE grids blow up.

### 4.2 Math

For GBM, no discretization is needed for European payoffs — sample the terminal value **exactly**:

$$S_T^{(i)} = S_0 \exp\!\Big[(r - q - \tfrac{\sigma^2}{2})T + \sigma\sqrt{T}\,Z_i\Big], \qquad
\hat V = e^{-rT}\,\frac{1}{M}\sum_{i=1}^{M}\text{payoff}\big(S_T^{(i)}\big)$$

$$\text{SE}(\hat V) = \frac{\text{sd(discounted payoffs)}}{\sqrt{M}} \qquad \text{(always report it — a MC price without an error bar is a rumor)}$$

Path-dependent payoffs (Asians, barriers, lookbacks) need the whole path on a time grid; under GBM the exact log-Euler update per step is $S_{t+\Delta t} = S_t\exp[(r-q-\sigma^2/2)\Delta t + \sigma\sqrt{\Delta t}\,Z]$. For non-GBM dynamics (Heston, jumps) genuine discretization schemes and their biases enter — see Models 6–7.

### 4.3 Variance reduction (the craft of MC)

Halving SE by brute force costs 4× the paths; these techniques buy the same for ~free:

- **Antithetic variates.** For every $Z$ also use $-Z$. The pair's payoffs are negatively correlated for monotone payoffs, cutting variance and guaranteeing the sampled drift is exact.
- **Control variates.** Simulate the difference between your payoff and something correlated with a *known* expectation, then add the known value back. Classic choices: the underlying itself ($\mathbb E[S_T] = S_0e^{(r-q)T}$); the **delta-hedge control variate** (accumulate $\sum_t \Delta^{BS}_t (S_{t+1} - \mathbb E_t[S_{t+1}])$ along each path — this is literally "simulate a hedged book," and the hedge P&L has expectation zero); a gamma-based second-order version; and for arithmetic Asians, the **geometric Asian** whose closed form is known — the single most effective CV in the standard toolkit.
- **Others on backlog:** stratified sampling, importance sampling (deep OTM), quasi-Monte Carlo (Sobol).

**American options via MC** need regression for the continuation value — **Longstaff-Schwartz (LSM)**: backlog item, the standard machinery for American/Bermudan pricing when the state space is too rich for lattices.

### 4.4 Resource study — `732jhy/Monte-Carlo-Option-Pricing`

**What it is.** Three scripts by Justin Yu (Stevens FE): European pricing with a full ladder of variance-reduction estimators (plain, antithetic, delta-CV, delta+gamma-CV, and combined CV+AV — all returning `(price, sd, se)`), arithmetic & geometric Asian pricing with 95% CIs, and a Heston MC (covered in Model 6's resource study).

**What it does well.** The variance-reduction ladder is the pedagogical gold here — you can price the same option five ways and watch the standard error drop. Returning the SE with every estimate is exactly right. The delta-CV implementation (BS delta accumulated against discounted increments) is a faithful rendering of the Clewlow-Strickland hedge-based control variate.

**What we found (study notes).**
1. **Genuine bug — `NameError`:** in `monte_carlo_deltCV_AV`, the put branch references `beta1`, which is never defined. The call branch works; pricing a put with the combined CV+AV estimator crashes. (Also note the sign asymmetry vs. the call branch — the intended code was presumably `paths[0] - paths[2]` as in the call case with $\beta = -1$ folded in.)
2. **European "paths" simulate $N$ increments then keep only the sum** — mathematically exact for the terminal value, but wasteful: $N$ normals per path where 1 suffices. The docstrings say "Euler discretization"; it's actually exact log-space sampling. Worth being precise about, since exact-vs-Euler matters enormously once we leave GBM.
3. **Python `for` loop over paths** (with per-path numpy work) — orders of magnitude slower than one vectorized `(M, N)` array of normals. Our implementation vectorizes across paths and supports batched generation to bound memory.
4. Asian scripts use $-\sigma W$ in the exponent — valid by symmetry of Brownian motion, but confusing to a reader diffing against the European scripts.
5. No seeding/reproducibility interface, and antithetic SE computation subtly treats pair means correctly in one estimator but averages differently in another — a reminder that **the SE of an antithetic estimator must be computed over pair-averages, not pooled draws** (pooled draws overstate the effective sample size).

**Carry-forward for our repo:** a vectorized path engine (`numpy.random.Generator`, explicit seeds), estimator objects that always return `(price, stderr, n_effective)`, antithetic + control-variate toggles, geometric-Asian closed form as both a pricer and a CV for arithmetic Asians, and a regression test that CV variance ≤ plain variance on a fixed seed.

---

<a name="model-4"></a>
## 5. Model 4 — Finite Difference Methods (FDM)

### 5.1 Intuition

Black-Scholes is secretly a PDE. Instead of solving it symbolically (only possible for simple payoffs), discretize spot and time into a grid, replace derivatives with difference quotients, impose the payoff at expiry and boundary behavior at the spot extremes, and march backward in time. You get the option value not at one point but on the **whole grid** — the entire delta/gamma profile falls out for free, and early exercise is handled by clamping the grid to intrinsic value at every step.

### 5.2 Math

The Black-Scholes PDE (any payoff, same PDE — only terminal/boundary conditions change):

$$\frac{\partial V}{\partial t} + (r-q)S\frac{\partial V}{\partial S} + \tfrac{1}{2}\sigma^2 S^2 \frac{\partial^2 V}{\partial S^2} - rV = 0$$

In log-space $x = \ln S$ the coefficients become constant (numerically much friendlier):

$$\frac{\partial V}{\partial t} + \nu\frac{\partial V}{\partial x} + \tfrac{1}{2}\sigma^2\frac{\partial^2 V}{\partial x^2} - rV = 0,
\qquad \nu = r - q - \tfrac{\sigma^2}{2}$$

Three canonical schemes for stepping backward from expiry ($\theta$-scheme family):

| Scheme | Update | Stability | Accuracy | Cost/step |
|---|---|---|---|---|
| **Explicit** | next slice = weighted sum $p_u V_{j+1} + p_m V_j + p_d V_{j-1}$ of the *known* later slice | Conditional: needs $\Delta x \ge \sigma\sqrt{3\Delta t}$ (weights stay positive ⇒ it's a trinomial tree in disguise) | $O(\Delta t, \Delta x^2)$ | Cheapest |
| **Implicit** | solve tridiagonal system $A\,V^{(i)} = V^{(i+1)}$ | Unconditionally stable | $O(\Delta t, \Delta x^2)$ | Thomas algorithm, $O(N_j)$ |
| **Crank-Nicolson** | average of the two (trapezoidal in time) | Unconditionally stable (but can oscillate at payoff kinks — fix with Rannacher start-up steps) | $O(\Delta t^2, \Delta x^2)$ | Tridiagonal solve |

with (explicit case, log-space):
$p_u = \tfrac{1}{2}\Delta t\big(\tfrac{\sigma^2}{\Delta x^2} + \tfrac{\nu}{\Delta x}\big)$, 
$p_m = 1 - \Delta t\tfrac{\sigma^2}{\Delta x^2} - r\Delta t$, 
$p_d = \tfrac{1}{2}\Delta t\big(\tfrac{\sigma^2}{\Delta x^2} - \tfrac{\nu}{\Delta x}\big)$.

**Boundary conditions** encode payoff asymptotics: for a call, $V \to 0$ as $S\to 0$ and $\partial V/\partial S \to e^{-qT}$ ("linearity" boundary, implemented as a fixed difference between the top two nodes); mirrored for puts.

**American exercise:** after each time step apply $V_{i,j} \leftarrow \max(V_{i,j}, \text{intrinsic}_j)$ (projection); for implicit schemes done properly this is a linear complementarity problem solved by **PSOR** or penalty methods (backlog); the simple projection after a tridiagonal solve is a good practical approximation.

### 5.3 Practical notes

- Greeks: $\Delta$ and $\Gamma$ by central differences **on the grid** at $t=0$ (smooth, nearly free); $\Theta$ from the first two time slices. Only vega/rho require re-solving with bumped parameters.
- FDM shines for: American/exercise features, local-volatility surfaces $\sigma(S,t)$ (coefficients vary per node — trivial for FDM, painful elsewhere), barriers (put the barrier *on* a grid line), and getting the whole value surface for risk scenarios in one solve.
- Curse of dimensionality: 1–2 state dimensions fine (Heston PDE = 2D, ADI schemes), 3+ → Monte Carlo.

### 5.4 Resource study — `732jhy/Finite-Difference-Option-Pricing`

**What it is.** Two scripts: `finite_difference_methods.py` with explicit, implicit, and Crank-Nicolson solvers for European calls/puts in log-space (matching Clewlow & Strickland's classic exposition), and `finite_difference_greeks.py` computing delta/gamma/theta/vega by re-running the explicit solver with bumped inputs.

**What it does well.** The explicit scheme is textbook-correct, including the stability discussion ($\Delta x = \sigma\sqrt{3\Delta t}$ as the efficient choice) written straight into the docstring — the single most important practical fact about explicit FDM. The implicit solver hand-rolls the tridiagonal elimination (Thomas-style with boundary offsets $\lambda_U, \lambda_L$) rather than calling a dense solver — the right instinct.

**What we found (study notes).**
1. **The implicit and Crank-Nicolson solvers hard-code `dx = 1.0/(2*Nj+1)`** — a grid spacing that ignores $\sigma$ and $T$ entirely. With default-ish parameters the spatial domain spans only $\pm N_j \cdot dx \approx \pm 0.5$ in log-space regardless of vol; for high vol / long expiry, the boundaries sit *inside* the region where the option has value, and boundary error contaminates the price. (The commented-out `dx = sigma*np.sqrt(3*dt)` suggests the author knew.) Proper practice: size the domain to cover roughly $\pm 5\sigma\sqrt T$ around $\ln S_0$ (or center on the strike), then choose $N_j$.
2. **Theta sign convention:** `exp_fin_diff_theta` returns $(V(T+\Delta) - V(T))/\Delta = \partial V/\partial T$ — the *calendar* theta traders quote is $\partial V/\partial t = -\partial V/\partial T$. Off by a sign from the trading convention.
3. **Bumped Greeks re-run the whole solve** even though delta/gamma/theta are free on the grid (see §5.3) — and the delta/gamma bumps re-discretize, so grid noise leaks into the differences. Grid-read Greeks are both faster and smoother.
4. European only — no early-exercise projection, despite American options being FDM's headline use case. Gap #2 for our implementation (same pattern as the binomial resource).

**Carry-forward for our repo:** log-space $\theta$-scheme solver (explicit/implicit/CN as one parameterized engine), vol-aware domain sizing, `scipy.linalg.solve_banded` (or Thomas) for the implicit legs, American projection step + optional PSOR, Greeks read from the grid, Rannacher smoothing flag, and a convergence test vs. BS closed form.

---

<a name="model-5"></a>
## 6. Model 5 — Analytical Approximations (Barone-Adesi & Whaley, Bjerksund-Stensland)

### 6.1 Intuition

American option = European option + **early exercise premium**. The premium is the value of the right to convert to intrinsic before expiry, and it's governed by an unknown free boundary — the critical price $S^*$ above (calls) or below (puts) which immediate exercise beats holding. Trees and grids find that boundary numerically at real cost; BAW's insight (1987) is that the premium itself approximately satisfies a simpler ODE whose solution is a power function $A\,(S/S^*)^{q}$ — so the whole problem collapses to a one-dimensional root-find for $S^*$. Result: near-tree accuracy at ~closed-form speed. That's why the infographic tags this family "**Best for American options when speed matters**" — think revaluing a full book of American-style equity options node-by-node vs. calling a formula.

### 6.2 Math (BAW quadratic approximation, cost-of-carry form)

Work with generalized BSM under cost of carry $b$ (so one formula covers stocks, indices, FX, futures). Define

$$N = \frac{2b}{\sigma^2}, \qquad M = \frac{2r}{\sigma^2}, \qquad K(T) = 1 - e^{-rT},
\qquad q_{1,2} = \frac{-(N-1) \mp \sqrt{(N-1)^2 + 4M/K(T)}}{2}$$

**American call**, when $b < r$ (i.e., positive effective dividend — otherwise early exercise is never optimal and $C_{Am} = C_{Eu}$ exactly):

$$C_{Am}(S) =
\begin{cases}
C_{Eu}(S) + A_2\left(\dfrac{S}{S^*}\right)^{q_2}, & S < S^*\\[4pt]
S - K, & S \ge S^*
\end{cases}
\qquad A_2 = \frac{S^*}{q_2}\Big(1 - e^{(b-r)T}N\big(d_1(S^*)\big)\Big)$$

with $S^*$ the root of the **value-matching condition** $S^* - K = C_{Eu}(S^*) + A_2$ (which also enforces smooth pasting), solved by Newton iteration from a smart seed. The put is the mirror image with $q_1$ and boundary $S^{**}$ below which you exercise.

Two facts to internalize: **(1)** $b \ge r \Rightarrow$ American call = European call (never exercise a call early on a non-dividend payer — you'd forfeit optionality and time value of the strike for nothing). **(2)** American *puts* essentially always carry a premium ($r > 0$ makes receiving $K$ early valuable), which is why BAW matters most for puts and for calls on dividend payers.

**Bjerksund-Stensland (1993/2002)** takes a different route — a closed-form *lower bound* from an exercise-boundary policy of flat (1993) or two-step (2002) barriers. No iteration at all, tighter than BAW for long maturities; the 2002 version is the workhorse in many production systems. On our implementation list next to BAW.

**Accuracy profile:** BAW is excellent for short/moderate maturities and small premia; degrades for long-dated deep ITM (the quadratic term $K(T)\to1$ approximation weakens). Standard practice: validate against a 1000-step binomial; switch to lattice/FDM when the disagreement exceeds tolerance.

### 6.3 Resource study — gist `rwev/BAW.py`

**What it is.** A self-contained Python translation (clearly from the VBA in Haug's *The Complete Guide to Option Pricing Formulas*) of BAW: generalized BSM European core with cost-of-carry `b`, `_Kc`/`_Kp` Newton-style iterations for the critical prices with the documented seed values, a `b >= r ⇒ European` shortcut for calls (correct only for r ≥ 0; the exact flat-rate gate is q ≤ min(r, 0), ERRATA ME-08/ME-26 — dlab fixed this in plan Phase 1), and greeks (delta/gamma/vega/theta) by central/forward finite-difference bumps ($dS = 0.001$, $dT = 1/365$, $dV = 10^{-5}$).

**What it does well.** The structure is exactly the theory in §6.2, including the seed for $S^*$ (`Si = X + (su - X)(1 - e^{h_2})`) and the relative convergence test $|LHS - RHS|/X < 10^{-3}$. It also ships **Hart's rational approximation** to the normal CDF (the double-precision-accurate polynomial ladder) instead of calling scipy — a deliberate zero-dependency choice worth knowing exists, even though we'll just use `scipy.stats.norm`.

**What we found (study notes).**
1. **Subtle bug in the Newton slope:** the *initial* slope `bi` correctly uses the normal **PDF** ($\varphi(d_1)$) in its second term, but the slope recomputed **inside** the iteration loop uses the **CDF** ($N(d_1)$) in the same position — in both `_Kc` and `_Kp`. The value-matching residual is still correct, so the iteration usually converges anyway (wrong slope ⇒ more iterations / occasional wrong basin), which is why the bug survives. Great case study: *an incorrect derivative in Newton's method is nearly invisible in output tests.*
2. **Absolute bump $dS = 0.001$** for delta/gamma on, say, a 4000-point index means dividing by $10^{-3}$ against price differences near machine noise — gamma especially gets noisy. Bumps should be relative ($10^{-4} S$) and Greeks central-differenced.
3. `import cmath` for $\pi$ and the module returns some intermediate values through complex-capable code paths — harmless but sloppy; `math`/`numpy` suffice.
4. Scalar-only; no vectorization over strikes/spots — the one thing you'd most want from a "speed" model when running a book.

**Carry-forward for our repo:** BAW with corrected Newton slope (analytic $\partial(\text{RHS})/\partial S_i$), relative-bump central-difference Greeks (until we add analytic ones), vectorized over strikes, Bjerksund-Stensland 2002 alongside it, and a test asserting BAW ≈ 1000-step CRR within tolerance across a moneyness × maturity lattice.

---

<a name="model-6"></a>
## 7. Model 6 — Stochastic Volatility (Heston)

### 7.1 Intuition

Black-Scholes' deepest empirical failure: implied vol is not flat across strikes (smile/skew) or time, and realized vol clusters and mean-reverts. Heston (1993) makes **variance itself a mean-reverting stochastic process, correlated with the asset**. Negative correlation (spot down ⇒ vol up — the leverage effect) generates the equity index skew *endogenously*; vol-of-vol generates smile curvature; mean reversion generates the term structure. And uniquely among realistic stochastic-vol models, Heston has a semi-closed-form price — which is what makes calibration to a whole option surface tractable.

### 7.2 Math

$$dS_t = \mu S_t\,dt + \sqrt{v_t}\,S_t\,dW_t^{(1)}, \qquad
dv_t = \kappa(\theta - v_t)\,dt + \xi\sqrt{v_t}\,dW_t^{(2)}, \qquad
dW^{(1)}dW^{(2)} = \rho\,dt$$

Five parameters, each with a visible fingerprint on the surface:

| Param | Meaning | Surface fingerprint |
|---|---|---|
| $v_0$ | today's instantaneous variance | overall short-dated IV level |
| $\theta$ | long-run variance | long-dated IV level |
| $\kappa$ | mean-reversion speed | how fast the term structure flattens toward $\sqrt\theta$ |
| $\xi$ | vol-of-vol | smile curvature (convexity across strikes) |
| $\rho$ | spot-vol correlation | skew tilt (equity indices: $\rho \approx -0.5$ to $-0.9$) |

**Feller condition** $2\kappa\theta > \xi^2$: variance can't hit zero. Calibrated equity parameters violate it routinely — the model still works, but simulation schemes must handle $v_t \to 0$ gracefully (see below).

**Pricing:** the log-price characteristic function $\phi(u)$ is known in closed form, so European prices come from one numerical integral (Heston's original two-integral $P_1/P_2$ form, or better the single-integral Lewis/Lipton and **Carr-Madan FFT / COS** formulations — use the "little Heston trap" branch-cut-safe formulation of the CF). Milliseconds per price ⇒ full-surface least-squares calibration is feasible, exactly like the Merton calibration in Model 7 but over $(\kappa, \theta, \xi, \rho, v_0)$.

**Simulation** (needed for exotics): naive Euler fails because a discretized CIR variance goes negative and $\sqrt{v}$ produces NaNs. Standard fixes, in ascending quality: reflection, **full truncation** ($\sqrt{v^+}$ everywhere and drift on $v^+$ — the best of the simple Euler family), and Andersen's **QE scheme** (the production standard). Correlate the shocks via $W^{(2)} = \rho W^{(1)} + \sqrt{1-\rho^2}\,W^{\perp}$ (or Cholesky).

### 7.3 When it matters

Vol spikes, regime changes, event-driven markets (the infographic's tags): any situation where you're pricing or hedging **vega and its dynamics** — vol derivatives, forward-start options, cliquets, long-dated skew — or where you need one consistent dynamic connecting today's whole surface. Limits: Heston's short-dated skew is too flat vs. markets (jumps fix that ⇒ **Bates model** = Heston + Merton jumps, the natural capstone for our library), and calibration is a non-convex 5-parameter problem needing good seeds and regularization.

### 7.4 Resource study — `732jhy` Heston MC script + CodeArmo Heston article

The infographic ships no repo link for this model ("exploring implementations"), so we studied the Heston MC script that lives inside the Monte Carlo repo (`European Option Stochastic Vol.py`) and the CodeArmo Heston simulation article from the same tutorial series as the Merton resource.

**What the script does.** Euler simulation of the two correlated SDEs, correlating via $Z = \rho W_1 + \sqrt{1-\rho^2} W_2$ (asset driven by $W_1$, variance by $Z$ — equivalent to the standard convention), then discounted mean payoff.

**What we found (study notes) — this one is a bug bestiary, and each bug is a lesson:**
1. **The asset update uses $\sqrt{V}$ — the *initial* variance — instead of $\sqrt{V_t}$**, the simulated path value. The variance process is simulated and then never actually drives the asset's diffusion: the "Heston" price collapses to nearly-BS with constant vol. The most instructive bug of the whole study — the model looks implemented, runs without error, and produces plausible numbers that are wrong by construction.
2. **No negative-variance handling.** One step with $V_t < 0$ ⇒ `sqrt` NaN silently propagates (or would, if bug #1 weren't hiding it). This is precisely why full-truncation/QE schemes exist (§7.2).
3. Loop starts at `j=1`, silently dropping one time step; inner Python loop per step per path (slow); returns a bare mean with no standard error.
4. The CodeArmo Heston article (companion to the Merton tutorial) covers the same ground correctly at the conceptual level and emphasizes the point that matters most: *the closed form via the characteristic function is what makes calibration possible* — simulation alone can't realistically be calibrated to a surface.

**Carry-forward for our repo:** Heston characteristic-function pricer (Lewis single-integral with Gauss-Legendre, "trap-free" CF), full-truncation Euler MC + Andersen QE for exotics, Feller-condition check with warning (not error), calibration harness reusing the Merton least-squares machinery, and the killer unit test this script fails: *MC price must converge to the CF price on the same parameters.*

---

<a name="model-7"></a>
## 8. Model 7 — Jump-Diffusion (Merton, Kou)

### 8.1 Intuition

GBM paths are continuous — under Black-Scholes a 9% overnight gap on earnings is a ~zero-probability event, yet single names do it every quarter. Merton (1976) superimposes a **compound Poisson jump process** on the diffusion: most of the time the price diffuses normally; at random (Poisson) times it gaps by a random (log-normal) multiplier. Consequences: fat tails and skew in returns, an **implied volatility smile generated endogenously**, and a piece of risk that **cannot be delta-hedged away** — you can't rebalance through a discontinuity, which is exactly why jump risk commands premium and why short-gamma-through-events is a distinct risk class from short-gamma-in-calm-markets.

### 8.2 Math

Risk-neutral dynamics (compensated so the total expected return stays $r - q$):

$$\frac{dS_t}{S_{t^-}} = (r - q - \lambda\bar k)\,dt + \sigma\,dW_t + (J - 1)\,dN_t$$

where $N_t$ is Poisson with intensity $\lambda$ (expected jumps/year), $\ln J \sim \mathcal N(\mu_J, \delta^2)$, and the **compensator** $\bar k = \mathbb E[J-1] = e^{\mu_J + \delta^2/2} - 1$ subtracts the jumps' expected drift contribution. Number of jumps in $[0,T]$: $\mathbb P(N_T = k) = e^{-\lambda T}(\lambda T)^k / k!$.

**Closed form by conditioning:** given exactly $k$ jumps, terminal log-price is again normal — so the price is a **Poisson-weighted series of Black-Scholes prices** with jump-adjusted inputs:

$$V_{MJD} = \sum_{k=0}^{\infty} \frac{e^{-\lambda' T}(\lambda' T)^k}{k!}\; V_{BS}\big(S, K, T, r_k, \sigma_k\big),
\qquad \lambda' = \lambda m,\; m = \mathbb E[J] = e^{\mu_J + \delta^2/2}$$

$$\sigma_k = \sqrt{\sigma^2 + \frac{k\,\delta^2}{T}}, \qquad
r_k = r - \lambda(m - 1) + \frac{k\ln m}{T}$$

Truncate the series when the Poisson weight is negligible (~$k \le \lambda T + 10\sqrt{\lambda T} + 10$; the resource hard-codes 40 terms). Intuition for the smile: OTM wings are priced off the *jump* scenarios (high effective $\sigma_k$), ATM off the diffusion — mixture of lognormals ⇒ smile.

**Simulation** (for exotics/backtests): per step, diffusion increment + `Poisson(λ·dt)` count × normal jump sizes, with the compensated drift $r - q - \tfrac{\sigma^2}{2} - \lambda(\mu_J + \tfrac{\delta^2}{2})$-style adjustment matching whichever jump-size parameterization you chose (see the notation trap below).

**Calibration:** least squares of model vs. market mid prices over $(\sigma, \mu_J\,\text{or}\,m, \delta, \lambda)$ with bounds (SLSQP or L-BFGS-B). The wings identify the jump parameters; ATM identifies $\sigma$.

**Kou (2002) double-exponential jumps:** asymmetric fat tails (separate up/down tail decay rates) + analytic tractability for barriers/lookbacks — first cousin on the backlog.

### 8.3 Resource study — CodeArmo "Merton Jump Diffusion Model with Python"

**What it is.** The strongest end-to-end resource of the seven: (1) vectorized path simulation of the jump-diffusion SDE, (2) the closed-form series implementation, (3) MC vs. closed-form cross-validation (14.60 vs. 14.50 on the test case — and both nearly double the BS price of 8.92, a vivid demonstration of what jump risk costs), (4) demonstration that the model produces a genuine IV smile from artificial data, and (5) **calibration to real SPX option data** via `scipy.optimize.minimize(SLSQP)` with reasoned bounds.

**What it does well.** It's the only resource that closes the loop *model → simulate → validate → smile → calibrate to market* — precisely the workflow our repo institutionalizes. The path simulator is neatly vectorized: `np.random.poisson(λ·dt, size) × np.random.normal(m, v, size)` cumulatively summed and added to the GBM log-path, with the drift compensated as $r - \tfrac{\sigma^2}{2} - \lambda(m + \tfrac{v^2}{2})$ in the log-jump-mean parameterization.

**What we found (study notes).**
1. **The notation trap is the headline lesson.** The simulator's `m` is the *mean of log jump size* ($\mu_J$), but the closed-form `merton_jump_call`'s `m` is the *expected jump multiplier* ($\mathbb E[J] = e^{\mu_J + \delta^2/2}$) — the article silently converts via `np.exp(m + v**2*0.5)` when cross-validating. Miss that one line and your MC and closed form disagree by construction. Our implementation names these `mu_j` and `jump_mean_multiplier` and converts explicitly.
2. The calibrated parameters on the single-expiry SPX chain come out with $\sigma^* \approx 0.065$ — which the author rightly flags as suspiciously low. Diagnosis worth remembering: a single expiry dominated by deep-ITM quotes (almost pure intrinsic) barely identifies $\sigma$ vs. jump parameters — **parameter identifiability requires fitting the whole surface, weighting by vega or using OTM options**, and ideally calibrating to IVs rather than dollar prices so deep-ITM rows don't dominate the $\ell_2$ objective.
3. `np.math.factorial` — removed in NumPy 2.0 (`np.math` alias is gone); use `math.factorial`, or better, build Poisson weights recursively ($w_{k} = w_{k-1}\cdot \lambda' T/k$) and avoid factorials entirely.
4. Series truncation hard-coded at 40 terms with no weight-mass check; fine for $\lambda T \lesssim 5$, silently wrong beyond.

**Carry-forward for our repo:** Merton closed form with recursive Poisson weights + adaptive truncation, explicit dual parameterization with named conversions, vectorized path simulator (shared engine with Model 3), the MC↔closed-form cross-check as a permanent test, IV-smile generation as a library function, and a calibration module with IV-space objectives and vega weighting.

---

<a name="comparison"></a>
## 9. Cross-Model Comparison

### 9.1 Capability matrix

| | BS | Binomial | Monte Carlo | FDM | BAW / BjS | Heston | Merton JD |
|---|---|---|---|---|---|---|---|
| Speed (single price) | ★★★★★ | ★★★ | ★ | ★★ | ★★★★★ | ★★★★ (CF) | ★★★★ |
| American exercise | ✗ | ✓ (native) | LSM only | ✓ (native) | ✓ (approx.) | hard | hard |
| Path-dependent payoffs | ✗ | limited | ✓ (native) | some (barriers) | ✗ | via MC | via MC |
| Multi-asset | ✗ | ✗ | ✓ (native) | ≤2 dims | ✗ | via MC | via MC |
| Produces a vol smile | ✗ (flat by construction) | ✗ | inherits dynamics | inherits dynamics | ✗ | ✓ (skew + curvature) | ✓ (esp. short-dated) |
| Captures gaps/jumps | ✗ | ✗ | if simulated | ✗ | ✗ | ✗ | ✓ (native) |
| Discrete dividends | awkward | ✓ (natural) | ✓ | ✓ | via b | via MC | via MC |
| # params to calibrate | 1 (σ) | 1 | dynamics-dependent | 1 (+local vol) | 1 | 5 | 3–4 |
| Greeks | analytic | from tree | pathwise/LR or bump | from grid | bump (or analytic) | semi-analytic | series-analytic |
| Error control | exact (given σ) | steps n | SE ∝ 1/√M | Δt, Δx orders | approx. gap vs. lattice | integration error | truncation error |

### 9.2 Decision guide (from the infographic's "model selection depends on," made operational)

- **European vanilla, need it now / need a benchmark →** Black-Scholes.
- **American equity option, full accuracy →** binomial (Leisen-Reimer or 500+ CRR steps) or FDM with projection/PSOR.
- **American, whole book, speed matters →** BAW or Bjerksund-Stensland 2002, spot-checked against a lattice.
- **Path-dependent / multi-asset / custom payoff →** Monte Carlo with variance reduction (LSM if also early-exercise).
- **Exercise features + complex payoff in ≤2 dims, or local vol →** FDM.
- **Need the smile/skew and vol dynamics to be *right* (vol products, event regimes, long-dated skew) →** Heston (→ Bates when short-dated skew matters too).
- **Earnings / macro events / gap risk / 0DTE tails →** Merton or Kou jumps.
- Always: match the model to the *risk that dominates the trade*, and cross-validate any two independent implementations before trusting either.

---

<a name="odte-lens"></a>
## 10. The 0DTE / Vol Spike / Triple Witching Lens

The infographic's framing ("exploring, backtesting & building during 0DTE, volatility spikes & triple witching") deserves its own section, because expiry-day dynamics are where model differences stop being academic.

**As $T \to 0$, Black-Scholes Greeks degenerate.** ATM gamma scales like $1/(S\sigma\sqrt T)$ and theta like $\sigma S/\sqrt T$ — both blow up — while vega $\propto \sqrt T$ collapses. Practical readings: (1) 0DTE risk is a **gamma/theta trade, not a vega trade**; (2) delta becomes nearly discontinuous at the strike (digital-like), so hedging error per rebalance grows just as rebalancing frequency hits practical limits; (3) tiny IV changes translate to huge price *proportional* moves in OTM 0DTEs.

**Diffusion becomes the wrong null hypothesis.** Over hours, a meaningful share of variance is event-driven (CPI/FOMC prints, opening auctions) — closer to a scheduled jump than a diffusion. This is why Merton-type thinking beats BS thinking intraday even when neither is formally calibrated: the *mixture* view (small diffusive noise + possible discrete repricing) matches the observed intraday smile of 0DTEs, which is far steeper than any diffusion can produce. Deterministic-time-change tricks (event vol / "variance budgeting" across the day) are the practitioner's bridge — backlog topic.

**Triple witching (third Friday of Mar/Jun/Sep/Dec)** — simultaneous expiry of index futures, index options, and single-stock options — adds mechanical flows: delta-hedge unwinds concentrate volume at the open/close, and **pin risk** emerges as dealer gamma positioning attracts spot toward large open-interest strikes. Modeling relevance: (a) exercise/assignment discreteness matters (American mechanics, Model 2/4/5 territory); (b) realized vol *around* the event is bimodal — calm pinning vs. violent unpinning — which no constant-vol model represents; (c) for backtesting these windows, path simulation (Model 3) with jump overlays (Model 7) is the honest baseline, and regime-conditional parameters (Model 6 spirit) the refinement.

**What our library will do about it** (backlog → `ROADMAP.md`): a 0DTE stress module (Greek surfaces vs. hours-to-expiry), event-jump overlay for intraday simulation, and a triple-witching backtest harness once the pricing core exists.

---

<a name="exposure-notes"></a>
## 11. Fund Exposure Integration Notes

Where this study plugs into a fund-exposure workflow across equity and option books — the design target for the later `exposures/` module:

**Dollar Greeks are the aggregation currency.** Per position with contract multiplier $M$ (100 for US equity options) and quantity $n$ (signed):

| Exposure | Definition | Aggregates with |
|---|---|---|
| Delta dollars | $n \cdot M \cdot \Delta \cdot S$ | equity notional 1:1 (a share of stock is Δ$ = S) |
| Gamma dollars (per 1% move) | $n \cdot M \cdot \tfrac{1}{2}\Gamma \cdot (0.01\,S)^2$ | convexity budget; sign of hedging P&L |
| Vega dollars (per vol pt) | $n \cdot M \cdot \nu / 100$ | bucket by expiry/underlier — vol moves are not parallel |
| Theta dollars (per day) | $n \cdot M \cdot \Theta / 365$ | carry |

The equity book is the trivial case ($\Delta = 1$, all else 0), which is exactly what makes a **unified instrument abstraction** the right design: one `Position` → `GreekVector` interface, options and shares flowing through the same aggregation SQL.

**Model choice shows up as exposure error.** American single-name puts greeked with plain BS instead of BAW/lattice misstate delta near the exercise boundary; BS gamma on 0DTE index positions is numerically explosive and should be capped/bucketed by a scenario grid instead of a point Greek. This motivates the standard fund-risk deliverable: the **spot × vol scenario matrix** (revalue the book on a grid of e.g. ±10% spot × ±10 vol pts) — which is a batch pricing problem, i.e., exactly why every pricer in our library must be vectorized over positions and scenarios from day one.

**Persistence design note** (for the Flask/SQL layer, later phase): store raw calculus Greeks per position per model per timestamp; compute dollar exposures in views/queries. Never persist display-scaled numbers — scaling conventions change, stored raw values don't.

---

<a name="bug-catalog"></a>
## 12. Bug & Gotcha Catalog from the Reference Code

Collected here because *finding bugs in reference implementations is the highest-yield study technique there is* — each one marks a spot where theory and code diverge quietly.

| # | Resource | Bug / gotcha | Lesson |
|---|---|---|---|
| 1 | TFSM00 BS calculator | "Delta" metric displays the *price* (calls `blackScholes` instead of `optionDelta`) | Plausible-looking numbers hide wiring bugs; label-vs-value tests matter |
| 2 | TFSM00 BS calculator | No dividend yield; bare `except` swallows domain errors | Generalized carry from day one; validate inputs, never silence math errors |
| 3 | ivganev binomial | Terminal-sum form only — cannot price American despite that being binomial's raison d'être | Implementations often cover less than their model's headline capability |
| 4 | 732jhy MC | `beta1` undefined → `NameError` in put branch of the CV+AV estimator | Untested branches are unwritten code; test calls **and** puts, always |
| 5 | 732jhy MC | Antithetic SE handling inconsistent across estimators | SE of antithetic estimators must use pair-averages (effective $M$, not $2M$) |
| 6 | 732jhy MC | Docstrings say Euler; code does exact log-space sampling ($N$ normals summed for 1 terminal draw) | Know exact-vs-Euler — it's irrelevant for GBM and critical for Heston |
| 7 | 732jhy FDM | Implicit/CN hard-code $dx = 1/(2N_j+1)$, ignoring $\sigma, T$ ⇒ domain can be far too small | Size grids in units of $\sigma\sqrt T$; boundary placement is part of correctness |
| 8 | 732jhy FDM | Theta returned as $+\partial V/\partial T$ (opposite of trading convention) | Fix sign conventions at the API boundary and document them |
| 9 | 732jhy Heston MC | Asset diffusion uses $\sqrt{V_0}$ (constant) instead of $\sqrt{V_t}$ — variance path never drives the asset | Cross-validate MC vs. closed form; "runs and looks plausible" ≠ correct |
| 10 | 732jhy Heston MC | No negative-variance scheme → latent NaN factory | CIR discretization needs full truncation / QE, not naive Euler |
| 11 | rwev BAW gist | Newton slope uses CDF where the PDF belongs inside the iteration loop (initializer is correct) | Wrong derivatives in Newton hide behind eventual convergence |
| 12 | rwev BAW gist | Absolute bump $dS=0.001$ for greeks — noise on high-priced underlyings | Relative bumps, central differences |
| 13 | CodeArmo Merton | `m` = log-jump-mean in the simulator but jump *multiplier* in the closed form; one silent `exp(m+v²/2)` bridges them | Name parameterizations explicitly; conversion functions, not conventions |
| 14 | CodeArmo Merton | `np.math.factorial` (removed in NumPy 2.0); fixed 40-term truncation | Recursive Poisson weights; adaptive truncation with mass check |
| 15 | CodeArmo Merton | Single-expiry, ITM-heavy price-space calibration ⇒ implausible $\sigma^*$ | Calibrate in IV space / vega-weighted, across the surface |

---

<a name="glossary"></a>
## 13. Glossary

**Cost of carry ($b$)** — net drift of the underlying under $\mathbb Q$ before vol adjustment; unifies stock/index/FX/futures pricing in one formula. **Risk-neutral measure ($\mathbb Q$)** — the probability measure under which discounted asset prices are martingales; prices are discounted $\mathbb Q$-expectations. **Martingale probability** — the tree-world $p$ making the discounted stock a martingale. **Early exercise boundary / critical price ($S^*$)** — spot level at which immediate exercise of an American option becomes optimal. **Smooth pasting** — the condition that value and delta are continuous at $S^*$; pins down the free boundary. **Compensator** — drift subtraction $\lambda\bar k$ keeping total expected return at $r-q$ when jumps are added. **Feller condition** — $2\kappa\theta > \xi^2$; keeps CIR variance strictly positive. **Leverage effect** — negative spot-vol correlation; source of equity index skew. **Control variate** — correlated quantity with known expectation used to cancel MC noise. **Antithetic variates** — paired $\pm Z$ draws exploiting payoff monotonicity. **LSM (Longstaff-Schwartz)** — regression-based continuation-value estimate enabling American MC. **PSOR** — projected successive over-relaxation; solves the American-exercise linear complementarity problem in implicit FDM. **Rannacher smoothing** — replacing the first CN steps with implicit steps to kill payoff-kink oscillation. **Pin risk** — expiry-day attraction of spot to high-open-interest strikes via dealer hedging. **Triple witching** — simultaneous quarterly expiry of index futures, index options, and stock options. **IV smile/skew** — strike-dependence of implied vol; the market's disagreement with GBM, and the object stochastic-vol and jump models exist to reproduce.

---

<a name="changelog"></a>
## 14. Changelog & Backlog

**v0.1 — 2026-07-10**
Initial version. All 7 models documented from first principles; all 7 infographic resources studied at code level (4 GitHub repos cloned and read in full, BAW gist read in full, CodeArmo Merton tutorial read in full, Heston covered via the MC repo's script + CodeArmo Heston article); 15-entry bug catalog compiled; comparison matrix, 0DTE lens, and fund-exposure integration notes drafted.

**Backlog (roughly ordered):**
1. Implement the pricing library per `DESIGN.md` (pending approval — see repo README).
2. Bjerksund-Stensland 2002 alongside BAW; Leisen-Reimer trees alongside CRR.
3. Implied-vol solver (Brent with smart bracketing) + smile construction utilities.
4. Heston characteristic-function pricer (Lewis integral, trap-free CF) + QE simulation; Bates (Heston+jumps) as capstone.
5. Longstaff-Schwartz American MC; PSOR for implicit FDM.
6. Kou double-exponential jumps.
7. Calibration module: IV-space objectives, vega weighting, multi-expiry surfaces.
8. 0DTE stress module: Greek surfaces vs. hours-to-expiry; event-jump intraday overlay; triple-witching backtest harness.
9. Exposure engine: unified Position → GreekVector aggregation, spot×vol scenario grids, SQL persistence schema + Flask endpoints.
10. Layer in white-paper summaries from other chats as `docs/papers/` (one file per paper, cross-linked into model sections here).
