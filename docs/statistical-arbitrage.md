# Statistical Arbitrage — Eigenportfolios & Hedge Ratio Estimation

> **Status:** Living document — v0.1 (2026-07-10)
> **Sources for this version:** the eigenportfolio research notes (Avellaneda & Lee framework); three Dempsey posts on hedge-ratio estimation — "Super-Consistency" (2026-07-08), "Quantile Regression on the Spread" (2026-07-08), "Endogeneity and Instrumental Variables" (2026-07-08) — all read in full; plus the "Hedge Ratio Is Not a Constant" Kalman-filter notes.
> **Where this fits:** this opens a *second pillar* of derivatives-lab — relative value / statistical arbitrage — alongside the derivatives-pricing pillar. §6 maps the connections explicitly.

---

## Table of Contents

1. [The Core Decomposition](#decomposition)
2. [Eigenportfolios (Avellaneda & Lee)](#eigenportfolios)
3. [The Hedge Ratio: Estimation Ladder](#hedge-ratio)
4. [Quantile Regression on the Spread](#quantile)
5. [Endogeneity and Instrumental Variables](#endogeneity)
6. [Where This Fits in derivatives-lab](#where-it-fits)
7. [Changelog & Backlog](#changelog)

---

<a name="decomposition"></a>
## 1. The Core Decomposition

Everything in this document flows from one identity. A stock's return splits into **systematic exposure** — market and common-factor risk — and an **idiosyncratic component**:

$$r_i = \underbrace{\beta_{i,0}\,F_0 + \beta_{i,1}\,F_1 + \dots + \beta_{i,k}\,F_k}_{\text{systematic (fitted)}} \; + \; \underbrace{\varepsilon_i}_{\text{idiosyncratic (residual)}}$$

Empirically, the idiosyncratic piece is on the order of **a third of the variance** — and it is *the part that mean-reverts*. Systematic risk trends, regime-shifts, and carries premia; the residual, having had the common drivers projected out, oscillates around zero. Statistical arbitrage is the business of isolating that residual cleanly and trading its reversion. Everything that follows — eigenportfolios, hedge ratios, Kalman filters, quantile fits, instruments — is machinery for making the isolation *actually clean*, because every estimation error leaks unhedged systematic exposure back into what you're trading as "the spread."

---

<a name="eigenportfolios"></a>
## 2. Eigenportfolios (Avellaneda & Lee)

### 2.1 The construction

Avellaneda & Lee's statistical arbitrage (the canonical paper: *Statistical Arbitrage in the U.S. Equities Market*, 2010) estimates the systematic factors **from the data itself** rather than from named factors:

1. **PCA on the return correlation matrix** of the cross-section (correlation, not covariance — otherwise high-vol names dominate the components). The top principal components are the **eigenportfolios**: the first is recognizably "the market" (roughly equal-weighted, all-positive loadings); the next few align with sector/style structure.
2. **Regress each stock on the top eigenportfolios.** The fitted part is that stock's systematic exposure; the **residual is what remains after that exposure is projected out**.
3. **The residual is the tradeable object.** Model it as mean-reverting (an OU process in the original paper), standardize it into a **z-score (s-score)**, and trade against entry/exit thresholds — enter short when z > +s̄, enter long when z < −s̄, exit near zero — exactly as a pairs spread is traded.

### 2.2 The unifying insight

**The "pair" is the stock against its own factor replication.** Classic pairs trading hedges stock A with one similar stock B; the eigenportfolio framework hedges stock A with the portfolio of eigenportfolios that best replicates it. This *extends pairs trading from two names to the whole cross-section* — every stock gets a synthetic twin built from common factors, and every residual is a spread. Pairs trading becomes the k=1, hand-picked-factor special case of a general residual-reversion strategy.

### 2.3 Practical notes for our implementation (future module)

Number of factors: enough components to absorb the systematic variance (Avellaneda-Lee used ~15 or a variance-explained cutoff; random-matrix theory / Marchenko-Pastur gives a principled noise floor). Estimation window vs. stability tradeoff: short windows adapt but make eigenvectors noisy; eigenvector *rotation* between windows is a real operational problem (sign/order matching needed). Residual model: OU fit per name gives both the z-score scale and a mean-reversion speed κ — names with slow κ are weak candidates regardless of z. And the deepest link to §3: **the regression betas on the eigenportfolios are themselves hedge ratios**, so every issue below (drift, tails, errors-in-variables) applies to the factor loadings too.

---

<a name="hedge-ratio"></a>
## 3. The Hedge Ratio: Estimation Ladder

The hedge ratio β is *the number of units of one asset held against another to cancel their shared exposure*. It is the stat-arb sibling of the option delta — both answer "how much of X neutralizes the risk of Y" (§6 makes this precise). The material below organizes into a ladder: each rung fixes a failure mode of the one before.

### 3.1 Rung 1 — Static OLS, and why it's better than it looks (super-consistency)

Regress price levels: $P^A_t = \alpha + \beta P^B_t + u_t$. If the pair is **cointegrated** — the residual $u_t$ is stationary — then OLS on levels has a remarkable property: **the estimate converges to the true β at rate $T$, not the usual $\sqrt{T}$.** This is *super-consistency*. The intuition from the Dempsey note: the levels carry a strong signal — they are tied together — while deviations from the relationship are stationary and bounded, so a long sample pins the ratio down tightly. Consequence: a genuinely cointegrated pair's hedge ratio is well estimated even in a modest sample.

**The non-negotiable caveat:** super-consistency holds *only under true cointegration*. On a spurious pair, the same OLS isn't estimating anything stable, and the apparent precision is illusory — levels regressions on non-cointegrated series produce classic spurious-regression pathology (high R², nonsense β). **Workflow rule: confirm cointegration first** (Engle-Granger: ADF on the regression residual, with the correct residual-based critical values; or Johansen for >2 legs), *then* lean on the β. Note the pleasant tooling overlap: the ADF machinery is the same one the VolatilityPredictionProject diagnostics layer already runs for stationarity.

### 3.2 Rung 2 — The hedge ratio is not a constant

Re-estimating β as new data arrives, instead of fixing it once, shows it **drifting steadily over the sample** — in the monitored example, from roughly **0.8 to 1.3**. That drift is the thing worth studying, and it is not noise: the relationships underlying a pair are not themselves constant — *capital structure, business mix, and factor loadings all evolve* — so the β that balanced the pair early in the sample need not balance it later.

The cost of ignoring it: **when the ratio is held fixed while the underlying relationship moves, the residual traded as "the spread" picks up a slow directional component** — part of its variation becomes unhedged factor exposure rather than the mean-reverting signal the strategy is meant to isolate. In §1's language: estimation staleness leaks systematic risk back into the residual. The z-score then measures a mixture of reversion signal and drift, and thresholds calibrated on the mixture misfire.

### 3.3 Rung 3 — Kalman-filtered β (time-varying state)

The standard fix: treat β as a **latent state evolving over time** and estimate it recursively.

**State-space form.** Observation: $P^A_t = \alpha_t + \beta_t P^B_t + \epsilon_t$, $\epsilon_t \sim \mathcal N(0, R)$. State: random walk, $\beta_t = \beta_{t-1} + \eta_t$, $\eta_t \sim \mathcal N(0, Q)$ (and similarly for $\alpha_t$). Each day the filter predicts, observes, and updates — the filtered estimate **tracks the drift with a short lag and keeps the hedged residual closer to stationary than a fixed ratio does.**

**The two governing choices, per the source notes:**
1. **Process-noise variance $Q$** sets how quickly the estimate may move — smaller $Q$ ⇒ smoother, slower-adapting β; larger $Q$ ⇒ responsive but noisy. $Q/R$ is the real knob (only the ratio matters for the gain). Tune it like a bias-variance dial: too slow re-creates Rung 2's problem, too fast lets β chase the spread itself and hedges away your own signal.
2. **Filtered, never smoothed, in backtests.** The filtered estimate conditions only on data through the current day; the **smoothed estimate uses future observations and would introduce look-ahead** into a backtest. This is the state-space version of the most classic backtesting sin, and it's easy to commit accidentally because smoother output *looks* better.

(Same trick, other pillar: a Kalman random-walk state is exactly how one would track a drifting option-market parameter — e.g., a slowly-moving implied-vol beta to VIX. The machinery is reusable.)

### 3.4 The ladder, summarized

| Rung | Estimator | Fixes | Introduces |
|---|---|---|---|
| 1 | Static OLS on levels + cointegration test | Nothing to fix yet; super-consistent **if** cointegrated | Assumes β constant |
| 1.5 | Rolling-window OLS | Some drift adaptation | Window-size arbitrariness; jumpy at window edges |
| 2/3 | **Kalman filter, random-walk β** | Drift tracked with short lag; residual closer to stationary | $Q/R$ tuning; must use filtered estimates |
| 4 | **Quantile regression** (§4) | Mean-vs-tail β divergence | Which quantile to hedge; slower estimation |
| 5 | **IV / errors-in-variables handling** (§5) | Attenuation & simultaneity bias | Needs a valid instrument |

---

<a name="quantile"></a>
## 4. Quantile Regression on the Spread

OLS estimates the hedge ratio **at the mean of the conditional distribution**. Quantile regression estimates it **across the distribution** — minimize the asymmetrically weighted absolute error (pinball loss) at quantile $\tau$:

$$\hat\beta_\tau = \arg\min_\beta \sum_t \rho_\tau\big(P^A_t - \alpha - \beta P^B_t\big), \qquad
\rho_\tau(u) = u\,(\tau - \mathbb 1_{u<0})$$

Fitting at $\tau \in \{0.05, 0.25, 0.5, 0.75, 0.95\}$ reveals — per the source post — that **$\beta_\tau$ varies dramatically**. The reading:

- **If the tail β differs from the mean β, the OLS single number hedges the typical day and mis-hedges the extreme one.** For a book that cares about tail behavior, *the tail hedge ratio is the relevant one*: the median relationship can hold while the joint tail carries a different beta — **which is where the losses concentrate.**
- **A large gap between median and tail fits is itself a diagnostic**: it reveals tail dependence that the mean regression hides. (Deep connection to the derivatives pillar: strike-dependent hedge ratios are exactly what an IV *smile* is — the market's statement that the right hedge in the tail differs from the hedge at the mean. Quantile-β is the linear-book analog of skew.)
- Side benefit: quantile regression doesn't square residuals, so it is **robust to outliers** — a few large spread moves don't dominate the fit.

Practical uses: hedge the quantile you fear (e.g., run the 0.05-tail β on the short leg of a crowded pair); monitor $\beta_{0.05}$ vs $\beta_{0.5}$ vs $\beta_{0.95}$ as a standing tail-dependence dashboard; combine with Rung 3 (time-varying quantile fits) only with care — the data demands grow quickly.

---

<a name="endogeneity"></a>
## 5. Endogeneity and Instrumental Variables

OLS assumes regressors are uncorrelated with the error term. When they're not, **the coefficient is biased — and more data does not remove the bias.** (Consistency fails, not just efficiency; this is a different disease from noise.) Endogeneity arises three ways, per the source post:

1. **Simultaneity** — regressor and outcome determine each other. The canonical market example: a **price-impact regression** of returns on order flow. Order flow moves the price, but informed traders also route *on* the price — so order flow is correlated with the error, and the OLS impact coefficient is biased.
2. **Omitted variables** correlated with a regressor — e.g., regressing stock A on stock B while both load on an omitted common factor; the factor hides in the error and correlates with B. (Eigenportfolios in §2 are, among other things, an omitted-variable *remedy*: estimate the common factors explicitly and project them out.)
3. **Measurement error in a regressor** — directly relevant to hedge ratios: **when the right-hand price is measured with noise** (stale quotes, bid-ask bounce, asynchronous closes), the slope is **biased toward zero** (attenuation). Your hedge is systematically too small, and no sample size fixes it.

**The instrumental-variables remedy.** An instrument $Z$ is a variable **correlated with the endogenous regressor (relevance)** but **uncorrelated with the error (exogeneity)**. Two-stage least squares: project the regressor onto $Z$, then regress the outcome on the projection — recovering an unbiased coefficient. Both conditions are load-bearing, and **a weak instrument (low relevance) reintroduces bias** — check first-stage strength (the F > 10 folk rule) before trusting 2SLS. Finding credible instruments in market data is genuinely hard (lagged values, market-microstructure instruments, and for the measurement-error case specifically, total least squares / orthogonal regression is the pragmatic alternative when both legs are noisy).

**Operating rule from the source:** identify which regressors are correlated with the error; use an instrument or a design that breaks the correlation where one is available; and **treat an OLS coefficient on an endogenous regressor as *biased*, not merely noisy** — averaging more of it doesn't help.

---

<a name="where-it-fits"></a>
## 6. Where This Fits in derivatives-lab

You asked where hedge ratios fit — here is the map.

**Conceptually: the hedge ratio is the equity-book delta.** The derivatives pillar computes "units of underlying that neutralize an option" ($\Delta$ from a pricing model); this pillar computes "units of asset B that neutralize asset A" (β from an estimation model). Same question, two epistemologies: **delta is derived from a model's assumed dynamics; β is estimated from data.** The failure modes rhyme perfectly — delta drifts as spot/vol move (that's gamma/vanna), β drifts as relationships evolve (Rung 2); delta differs in the tails (skew), β differs in the tails (quantile regression); inputs are measured with error in both. Recognizing the rhyme means the *exposure engine treats them identically*.

**Architecturally: a second pillar, one shared exposure layer.**

```
derivatives-lab
├── Pillar 1: Derivatives pricing        ├── Pillar 2: Statistical arbitrage
│   docs/option-pricing-models.md        │   docs/statistical-arbitrage.md   ← this doc
│   docs/stochastic-volatility-models.md │   (eigenportfolios, hedge ratios)
│   future: src/dlab/models, vol, calib  │   future: src/dlab/statarb
│                                        │     (pca_factors, cointegration,
│                                        │      hedge_ratios: ols/rolling/kalman/quantile,
│                                        │      spreads & s-scores)
└──────────────── shared ────────────────┘
    Exposure engine (Phase 3): Position → exposure vector
      option → (Δ$, Γ$, vega$, θ$) from Pillar 1 models
      spread leg → (β·notional, factor loadings) from Pillar 2 estimators
      → one aggregation across the whole book (SQL/Flask layer)
    Shared econometrics: ADF/KPSS/Ljung-Box (also used by the GARCH pipeline),
      Kalman filtering, regression diagnostics
```

Concretely, three integration points: **(1) Exposure engine (Phase 3):** a pairs position's net factor exposure — including the *residual* exposure from β-drift or tail-β divergence — aggregates in the same dollar-exposure tables as option deltas; a stale hedge ratio is an exposure leak the engine should surface, exactly like an unhedged delta. **(2) Eigenportfolios feed the exposure engine directly:** the factor loadings from §2 are the natural decomposition for reporting *what* the equity book is long/short beyond names. **(3) The GARCH/P-side work shares diagnostics:** stationarity and residual tests from the VolatilityPredictionProject pipeline are the same tests §3.1's cointegration workflow needs — one econometrics utility module serves both.

**Roadmap placement:** this becomes **Phase 3.5** (after the exposure engine's skeleton, before the event/expiry analytics), since the statarb estimators are consumers of the same Position/exposure abstractions. Updated in `ROADMAP.md`.

---

<a name="changelog"></a>
## 7. Changelog & Backlog

**v0.1 — 2026-07-10.** Initial version: return decomposition; Avellaneda-Lee eigenportfolio framework (from the provided research notes — the LinkedIn post itself is login-walled, so the pasted notes are the source of record); hedge-ratio estimation ladder assembled from the three Dempsey posts (super-consistency read in full 2026-07-08 post; quantile regression read in full; endogeneity/IV read in full) plus the Kalman-filter drift notes; architecture mapping into derivatives-lab.

**Backlog:** (1) Avellaneda & Lee (2010) full paper review → `quant papers` reference format, once the PDF is added to the project library; (2) OU-process s-score mechanics (κ, equilibrium σ, half-life) as its own section; (3) Johansen procedure notes for multi-leg baskets; (4) random-matrix (Marchenko-Pastur) factor-count selection; (5) total least squares vs. IV comparison for the errors-in-variables case; (6) `src/dlab/statarb/` module spec into DESIGN.md **(pending the same code-generation sign-off as Phase 1)**; (7) backtest harness requirements: filtered-only estimates, transaction costs, borrow.
