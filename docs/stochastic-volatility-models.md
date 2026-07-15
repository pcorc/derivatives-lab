# Stochastic Volatility Models — Family Deep Dive & Historical Evolution

> **Status:** Living document — v0.1 (2026-07-10)
> **Sources for this version:** handwritten "Stochastic Volatility Models" sheet (Heston, SABR, Rough Heston, 3/2, Bates); "Pricing Models Used in Derivatives" sheet (adds Black-76 and the summary matrix); "The Evolution of Stochastic Volatility Models" timeline; the accompanying LinkedIn write-ups; the `Dannymjdavis/VolatilityPredictionProject` ARCH/GARCH repo (studied at code level); and our existing project references.
> **Companions:** `option-pricing-models.md` (master doc — Heston appears there as Model 6; this doc is the whole family in depth) · `papers/2014-gjr-volatility-is-rough.md` (full paper review of Gatheral-Jaisson-Rosenbaum "Volatility is Rough" — cross-referenced, not duplicated here).

---

## Table of Contents

1. [Why This Family Exists](#why)
2. [P vs. Q: Two Kinds of Volatility Model](#p-vs-q)
3. [The Q-Side: Continuous-Time SV Models](#q-models)
   - Heston · SABR · Hull-White SV · 3/2 · Bates · Rough Heston · Local Volatility (Dupire) · Double Heston
4. [The P-Side: ARCH/GARCH Econometrics](#p-models)
   - Theory · The bridge to SV · Study of `VolatilityPredictionProject`
5. [The Evolution Timeline (Reconciled)](#timeline)
6. [Model Selection: Which SV Model, When, and Why](#selection)
7. [Common Features & Common Failure Modes](#features)
8. [Changelog & Backlog](#changelog)

---

<a name="why"></a>
## 1. Why This Family Exists

Black-Scholes assumes one number, $\sigma$, forever. Markets tell us four ways that this is wrong:

1. **The smile/skew.** Implied vol varies by strike and expiry. A constant-$\sigma$ model cannot produce this at all — the entire IV surface above/below ATM is the market pricing something BS omits.
2. **Clustering.** Volatile days follow volatile days; calm follows calm (Mandelbrot's observation, formalized by ARCH). Squared returns are strongly autocorrelated even when returns themselves are not.
3. **The leverage effect** (Black, 1976). Price down ⇒ volatility up. Negative spot-vol correlation is one of the most robust stylized facts in equities, and it is the *mechanical source of the equity index skew*.
4. **Mean reversion in variance.** Vol spikes decay back toward a long-run level; VIX at 60 doesn't stay at 60.

Every model in this document is a different compromise between capturing these facts and staying tractable enough to calibrate, hedge, and risk-manage. The one-line motto from the source material stands: *most people learn Black-Scholes first, but stochastic volatility is the backbone of modern derivatives pricing, vol trading, and risk management.*

---

<a name="p-vs-q"></a>
## 2. P vs. Q: Two Kinds of Volatility Model

> **Moved (2026-07-14):** the canonical, expanded treatment of P vs. Q measures — including the Girsanov sketch, market price of risk, numeraires, and the three P/Q bridges — now lives standalone in [`core-concepts.md`](core-concepts.md) §1, since the distinction belongs to no specific model family. Summary retained here for reading flow.

One-paragraph version: **Q-measure models** (Heston, SABR, Bates, rough Heston, local vol) are calibrated to option prices and answer "what vol dynamics are options markets pricing in?" — use them to price and hedge. **P-measure models** (ARCH/GARCH, HAR-RV, realized variance, RFSV forecasting) are estimated from historical returns and answer "what will realized vol actually be?" — use them to forecast, size, and set VaR. They meet at the **variance risk premium** (implied minus realized — tradeable), the **Nelson (1990) limit** (GARCH(1,1) → Heston-type diffusion), and **realized variance** (which made spot vol nearly observable and the roughness measurement possible). Operating rule: *forecast with P, price and hedge with Q, monitor the gap.*

---

<a name="q-models"></a>
## 3. The Q-Side: Continuous-Time Stochastic Volatility Models

Common setup (from the handwritten sheet): asset $S_t$, two Brownian motions $W^S_t, W^V_t$ with $\text{corr}(dW^S, dW^V) = \rho \in [-1, 1]$. What distinguishes the models is the *variance/vol SDE* and what it implies.

### 3.1 Heston (1993) — the industry standard for equity derivatives

$$dS_t = \mu S_t\,dt + \sqrt{V_t}\,S_t\,dW^S_t, \qquad
dV_t = \kappa(\theta - V_t)\,dt + \sigma\sqrt{V_t}\,dW^V_t$$

Variance follows a **CIR (square-root) process**: mean-reverting to $\theta > 0$ at speed $\kappa$, with vol-of-vol $\sigma$ scaled by $\sqrt{V_t}$ so variance stays non-negative; the **Feller condition** $2\kappa\theta \ge \sigma^2$ makes it strictly positive a.s. Key properties: semi-closed-form prices via the characteristic function (fast calibration to full surfaces), leverage effect via $\rho < 0$ (equity indices typically calibrate to $\rho \in [-0.9, -0.5]$), and each parameter has a visible surface fingerprint ($v_0$ short-end level, $\theta$ long-end level, $\kappa$ term-structure decay, $\sigma$ smile curvature, $\rho$ skew tilt). **Known weaknesses:** short-dated skew too flat vs. market (jumps or roughness fix it); calibrated params routinely violate Feller (fine for pricing, demands care in simulation — full-truncation Euler / Andersen QE); square-root vol-of-vol can understate explosive vol regimes (the 3/2 model's opening). *Full treatment incl. the reference-code bug study: master doc §7.*

### 3.2 SABR (Hagan, Kumar, Lesniewski, Woodward, 2002) — the workhorse of rates & FX smiles

$$dF_t = \alpha_t F_t^{\beta}\,dW^S_t, \qquad d\alpha_t = \nu\,\alpha_t\,dW^V_t$$

Modeled on the **forward** $F_t$ (so it plugs into Black-76 conventions natively), with **lognormal** stochastic vol $\alpha_t$ (no mean reversion — a deliberate simplification for its use case) and vol-of-vol $\nu$. The elasticity $\beta \in [0,1]$ interpolates between **normal/Bachelier dynamics** ($\beta = 0$) and **lognormal** ($\beta = 1$); in rates desks $\beta$ is usually *fixed by convention* (0.5 common) and $(\alpha, \rho, \nu)$ calibrated per expiry.

Why it conquered rates/FX: **Hagan's asymptotic formula** maps SABR parameters directly to Black implied vol — calibration to a smile is nearly instant, each parameter moves one feature ($\alpha$ level, $\rho$ skew, $\nu$ curvature), and desks can *quote in SABR parameters*. It is best understood as a **smile interpolator per expiry**, not a full term-structure dynamic model.

Caveats that matter: the Hagan expansion degrades for long expiries and low strikes (can imply arbitrage — negative density — in the wings; fixes: Obłój correction, arbitrage-free SABR via the density PDE); negative rates broke $F^\beta$ and spawned **shifted SABR** $(F + s)^\beta$; no mean reversion means SABR shouldn't be trusted for path-dependent vol claims.

### 3.3 Hull-White Stochastic Volatility (1987) — the ancestor with a beautiful trick

The first mainstream SV option model: variance follows its own **lognormal** diffusion (Hull & White also studied general cases). Its enduring contribution is the **mixing result**: when spot and vol are *uncorrelated* ($\rho = 0$), the option price is just the **Black-Scholes price averaged over the distribution of average variance along the path**:

$$V = \mathbb{E}\big[\,BS(\bar\sigma_{path})\,\big], \qquad \bar\sigma^2_{path} = \tfrac1T\int_0^T V_t\,dt$$

This one identity explains *why uncorrelated SV produces a symmetric smile* (mixing lognormals fattens both tails) *and why you need $\rho \ne 0$ for skew*. It also gives a free variance-reduction trick for SV Monte Carlo (conditional MC: simulate only the vol path, use BS in closed form for the rest). Historically: published in 1987, the same year Black Monday demonstrated exactly why constant vol was untenable.

### 3.4 The 3/2 Model — for when vol explodes

$$dS_t = \mu S_t\,dt + \sqrt{V_t}\,S_t\,dW^S_t, \qquad
dV_t = \kappa V_t(\theta - V_t)\,dt + \sigma\,V_t^{3/2}\,dW^V_t$$

(Equivalent statement: $1/V_t$ follows a CIR process.) The vol-of-vol term scales as $V^{3/2}$ instead of Heston's $V^{1/2}$: **the more volatile the market, the more violently volatility itself moves** — matching crisis behavior far better than Heston. Mean reversion is also state-dependent ($\kappa V_t$ multiplies the pull), so large $V$ gets yanked back harder ("explodes less," as the sheet puts it), and the process stays positive **without needing a Feller condition**. It retains a closed-form characteristic function (confluent hypergeometric functions), so it's calibratable.

Where it earns its keep: **VIX derivatives.** Heston generates a *downward-sloping* VIX option smile; the market's VIX smile slopes *upward* (upside vol-of-vol is expensive). The 3/2 dynamics reproduce the upward VIX smile — a clean example of "right model, right situation." Attribution note: our handwritten sheet credits Ball & Torous (1983); the model as used today is usually associated with Heston's 1997 GARCH-continuous-time work, Lewis (2000), and Carr & Sun (2007) — the lineage is genuinely tangled, worth knowing both citations exist.

### 3.5 Bates (1996) — Heston + Merton jumps (SVJ)

$$dS_t = S_{t^-}\big(\mu\,dt + \sqrt{V_t}\,dW^S_t + (J - 1)\,dN_t\big), \qquad
dV_t = \kappa(\theta - V_t)\,dt + \sigma\sqrt{V_t}\,dW^V_t$$

with $N_t$ Poisson (intensity $\lambda$) and $\ln J \sim \mathcal N(\mu_J, \sigma_J^2)$ — exactly the Merton jump machinery (master doc §8) bolted onto Heston. Division of labor: **jumps own the short-dated smile** (steep skew at 1-week expiries that no diffusion can produce — the 0DTE-relevant part), **stochastic vol owns the term structure and long-dated skew**. The characteristic function is Heston's times Merton's jump CF (independent components ⇒ CFs multiply), so calibration machinery carries over intact. This is our library's designated capstone: implement Heston and Merton properly and Bates is nearly free. Extension: SVJJ (Duffie-Pan-Singleton 2000) adds jumps *in variance* too — vol itself gaps upward in crashes.

### 3.6 Rough Heston (El Euch & Rosenbaum; Gatheral-Jaisson-Rosenbaum lineage) — the new generation

$$V_t = \xi_0(t) + \int_0^t K(t-s)\,\big(\kappa(\theta - V_s)\,ds + \sigma\sqrt{V_s}\,dW^V_s\big),
\qquad K(u) = \frac{u^{\alpha - 1}}{\Gamma(\alpha)}$$

Heston's variance SDE, but *convolved with a fractional (power-law) kernel*: today's variance is a weighted integral of the entire shock history, with slowly decaying weights. The kernel exponent maps to a **Hurst parameter $H = \alpha - 1/2 \approx 0.1$** — variance paths are far *rougher* than Brownian ($H = 1/2$). Two headline consequences: **(1)** the model reproduces the empirically observed **power-law explosion of ATM skew** $\psi(\tau) \sim \tau^{H - 1/2}$ as expiry $\to 0$ — the thing Heston can't do and Bates does only via jumps; **(2)** it is simultaneously consistent with the *time-series* behavior of realized vol — the same $H$ fits both P and Q sides, a rare unification. Cost: $V_t$ is neither Markovian nor a semimartingale; pricing goes through a **fractional Riccati equation** for the CF (El Euch-Rosenbaum) or Markovian multi-factor kernel approximations; simulation is genuinely harder.

> **Deep dive already in our library:** `papers/2014-gjr-volatility-is-rough.md` contains the full review of "Volatility is Rough" (RFSV model, the H ≈ 0.1 measurement, the spurious-long-memory result, forecasting gains, the microstructure/Hawkes mechanism). This section is the pricing-side summary; that document is the evidence base.

### 3.7 Local Volatility (Dupire 1994; Derman-Kani) — the other road entirely

Not stochastic vol, but its great rival and complement: make $\sigma$ a *deterministic function* $\sigma(S, t)$, chosen so the model **reprices the entire observed vanilla surface exactly** (Dupire's formula extracts $\sigma_{loc}(K, T)$ from the surface's derivatives). Perfect fit, one-factor, FDM-friendly (master doc §5 noted FDM handles $\sigma(S,t)$ trivially). The catch: the *dynamics* are wrong — local vol predicts the smile flattens/moves the wrong way as spot moves, so forward skew and cliquets are mispriced, and hedges are biased. Practitioner resolution: **stochastic-local volatility (SLV)** hybrids — SV dynamics, local-vol correction factor for exact vanilla fit — the default in FX exotics desks. Rule of thumb: *local vol fits today's surface perfectly with wrong dynamics; SV has right-shaped dynamics but imperfect fit; SLV buys both at the cost of complexity.*

### 3.8 Double Heston (Christoffersen, Heston & Jacobs, 2009)

Two independent CIR variance factors, $V_t = V^{(1)}_t + V^{(2)}_t$, one fast-reverting (short-term vol events) and one slow (long-run regime). Fixes single-Heston's inability to fit short- and long-dated smiles *simultaneously* with one set of parameters, at the price of ~10 parameters and a harder identification problem. CF is the product of two Heston CFs — machinery carries over. On our backlog behind Bates.

---

<a name="p-models"></a>
## 4. The P-Side: ARCH/GARCH Volatility Econometrics

### 4.1 The models

**ARCH(p)** (Engle 1982 — Nobel 2003): today's conditional variance is a function of recent *squared shocks*:

$$r_t = \mu_t + \varepsilon_t,\quad \varepsilon_t = \sigma_t z_t,\quad z_t \sim \text{iid}(0,1),\qquad
\sigma_t^2 = \omega + \sum_{i=1}^{p} \alpha_i\,\varepsilon_{t-i}^2$$

This formalized *heteroskedasticity* — variance that changes over time — and made vol clustering estimable by MLE.

**GARCH(p, q)** (Bollerslev 1986) adds persistence through *past variance itself*:

$$\sigma_t^2 = \omega + \underbrace{\sum_{i=1}^{p} \alpha_i\,\varepsilon_{t-i}^2}_{\text{ARCH terms: past shocks}} + \underbrace{\sum_{j=1}^{q} \beta_j\,\sigma_{t-j}^2}_{\text{GARCH terms: past variance}}$$

GARCH(1,1) facts every user needs: **persistence** $= \alpha + \beta$ (equity indices typically 0.95–0.99 — shocks decay slowly); **unconditional variance** $= \omega/(1 - \alpha - \beta)$; multi-step forecasts decay geometrically toward it; $\alpha + \beta \ge 1$ ⇒ IGARCH, shocks never die. A GARCH(1,1) is an exponentially-weighted moving average of squared shocks *plus* mean reversion — which is why it beats naive EWMA (RiskMetrics) at longer horizons.

**Asymmetry extensions** (the leverage effect in discrete time): **GJR-GARCH** adds an extra term for *negative* shocks ($\gamma\,\varepsilon_{t-1}^2\,\mathbb 1_{\varepsilon_{t-1}<0}$); **EGARCH** models $\ln\sigma_t^2$ (no positivity constraints, asymmetry built in). For equities these materially beat plain GARCH — the discrete-time analog of needing $\rho < 0$ in Heston.

**The bridge to the Q-side:** Nelson (1990) — as the sampling interval shrinks, GARCH(1,1) converges weakly to a continuous-time SV diffusion of Heston type. And GARCH *option pricing* exists in its own right (Duan 1995; Heston-Nandi 2000 closed form) — a backlog curiosity, rarely used on desks but conceptually tidy.

### 4.2 Resource study — `Dannymjdavis/VolatilityPredictionProject`

**What it is.** An open-source equity vol forecasting pipeline (OpenBB data, no paid sources), structured as three notebook layers: `data_exploration/` (S&P, VIX futures curve, COT reports) → `time_series_tests/` (diagnostics) → `time_series_modelling/` (ARCH/GARCH fitting), with shared `utils/` for returns, plotting, and file IO. MIT-licensed, work-in-progress, ML approaches (LSTM/XGBoost) planned.

**The methodology it implements — a textbook-correct Box-Jenkins-style ladder, worth codifying as *our* standard P-side workflow:**
1. **Stationarity first:** ADF (H₀: unit root) *and* KPSS (H₀: stationary) on the return series — running both catches the cases where they disagree.
2. **Mean equation:** fit ARIMA candidates; **Ljung-Box** on residuals for remaining autocorrelation (the notebook correctly rejects H₀ across candidates and iterates).
3. **ARCH effects test:** Engle's LM test (`het_arch`) on mean-equation residuals — the formal license to fit a GARCH at all — plus ACF/PACF of *squared* residuals.
4. **Specification search:** grid over GARCH(p, q) for p, q up to 20 (zero-mean equation on S&P simple returns ×100), ranked by **BIC**, visualized as a p×q heatmap.
5. **Result: GARCH(1,1) wins on BIC (≈10,430)** — independently rediscovering the most famous empirical regularity in vol econometrics (Hansen & Lunde 2005 asked "does anything beat a GARCH(1,1)?" across 330 specifications; for exchange-rate vol, essentially no).

**Study notes / suggested next steps for the repo** (offered as roadmap items, not criticisms of WIP code):
1. The ×100 return scaling is correct practice for `arch`-package numerical stability — worth a comment in the code since it silently changes $\omega$'s units.
2. The BIC grid ranks *in-sample fit*; the natural next notebook is **out-of-sample forecast evaluation** — rolling one-step forecasts scored against a realized-vol proxy (squared returns are noisy; a range-based or realized-variance proxy is far better) via QLIKE loss (the standard for vol, penalizes under-prediction) and Diebold-Mariano comparisons.
3. Add an **asymmetric candidate set** (GJR, EGARCH) — for S&P specifically, the leverage term is usually decisive, and it would connect this repo's P-side directly to the $\rho < 0$ story on the Q-side.
4. Student-t or skew-t innovations: Gaussian GARCH understates tail risk; `arch` supports `dist='t'` natively.
5. The pipeline's diagnostics (ADF/KPSS → Ljung-Box → het_arch → BIC) is exactly the ladder our future `dlab` P-side module should wrap into one reproducible report.

**Connection to the whole:** this repo *is* the P-column of §2's table. Its GARCH(1,1) forecast is the natural input to: vol-scaled position sizing, the variance-risk-premium monitor (GARCH forecast vs. VIX²), and regime flags feeding Q-side model selection (e.g., switch exposure Greeks from BS to jump-aware models when forecast vol spikes).

---

<a name="timeline"></a>
## 5. The Evolution Timeline (Reconciled)

Reconciled against the literature — the two source graphics disagree on a few dates, so the canonical dates below are the publication record, with divergences noted. The arc: *constant vol → vol changes over time → vol is a process → vol is tradable → vol is rough.*

| Year | Development | Why it mattered |
|---|---|---|
| 1900 | **Bachelier**, *Théorie de la Spéculation* | Brownian motion for prices, 73 years early (full review: `papers/1900-bachelier-theory-of-speculation.md`) |
| 1973 | **Black-Scholes-Merton** | Constant-vol closed form; the baseline everything else corrects |
| 1976 | **Black-76** | BSM on the *forward/futures* price — the convention SABR later plugs into |
| 1976 | **Black's leverage effect**; **Merton jump-diffusion** | Price↓ ⇒ vol↑ documented; first major departure from GBM (jumps) |
| 1982 | **Engle — ARCH** | Volatility clustering made estimable; heteroskedasticity empirically proven |
| 1986 | **Bollerslev — GARCH** | Past variance + past shocks; the workhorse P-model to this day |
| 1987 | **Hull-White SV**; **Scott; Wiggins**; **Black Monday (Oct)** | First mainstream SV option models — and the crash that made constant vol indefensible (−20% in a day is a ~$10^{-100}$ event under Gaussian constant vol) |
| 1991 | **Stein & Stein** | Mean-reverting (OU) vol process; closed-form via Fourier methods |
| 1993 | **Heston**; **VIX launched (CBOE/Whaley)** | The CF-based SV standard; the market gets a fear gauge |
| 1994 | **Dupire local volatility** (& Derman-Kani) | The vanilla surface inverted into $\sigma_{loc}(K,T)$; perfect fit, wrong dynamics |
| 1995–2000 | **GARCH option pricing** (Duan; Heston-Nandi) | P-side models pressed into Q-side service |
| 1996 | **Bates (SVJ)** | Heston + Merton jumps; short-dated skew finally right |
| 1998 | **Comte & Renault — long-memory (fractional) SV** | First fractional-vol models ($H > 1/2$, persistence) — the ancestor the rough-vol literature later inverted. (One source graphic places "rough vol" here; the rough era proper starts 2014) |
| 2000 | **Lewis, *Option Valuation under Stochastic Volatility*** | The CF/Fourier toolkit systematized; 3/2 model developed |
| 2002 | **SABR (Hagan et al.)**; **realized variance matures** (Andersen-Bollerslev-Diebold-Labys; Barndorff-Nielsen-Shephard) | Rates/FX smile quoting standard; HF data makes spot vol nearly observable |
| 2003 | **VIX methodology revised** | Model-free (variance-swap) VIX — no longer BS-dependent |
| 2004–06 | **VIX futures (2004), VIX options (2006)** | Volatility becomes a tradable asset class of its own |
| 2009 | **Double Heston** (Christoffersen-Heston-Jacobs) | Two variance factors: short and long vol regimes separated |
| 2014 | **Gatheral-Jaisson-Rosenbaum, "Volatility is Rough"** | $H \approx 0.1$ measured; long memory reinterpreted as roughness (full review in our library) |
| 2016–18 | **Rough Bergomi (Bayer-Friz-Gatheral); Rough Heston (El Euch-Rosenbaum)** | Rough models made pricable (fractional Riccati CF); short-dated skew explosion reproduced without jumps |
| Today | **Neural SDEs, ML calibration, deep hedging** | Learning dynamics/hedges directly; the open frontier |

**Date discrepancies in the source graphics, for the record:** the timeline image places BSM at 1976 (1973), ARCH at 1987 (Engle 1982; GARCH 1986), rough volatility at 1998 (that year belongs to Comte-Renault long-memory SV; roughness is 2014+), and garbles "Hull-White" as "Helen White." The LinkedIn text version has the dates right. Trust, but verify — even (especially) infographics.

---

<a name="selection"></a>
## 6. Model Selection: Which SV Model, When, and Why

The decision framework, extending the master doc's §9 table into the SV family specifically:

| Situation | Model | Why |
|---|---|---|
| Equity/index vanillas & light exotics; need full-surface calibration fast | **Heston** | CF pricing; 5 params with interpretable surface fingerprints |
| Short-dated skew must be right (incl. 0DTE-adjacent work) | **Bates** (or rough vol) | Jumps (or roughness) produce the skew explosion Heston can't |
| Rates/FX smile quoting & interpolation per expiry | **SABR** | Hagan formula = instant calibration; desk-standard parameters |
| Negative or near-zero rates | **Shifted SABR / normal SABR** ($\beta$=0) | $F^\beta$ undefined for $F<0$ |
| VIX options / vol-of-vol products / crisis regimes | **3/2** | Upward VIX smile; vol-of-vol grows with vol level |
| Exact vanilla fit needed; exotic priced by FDM/MC on one factor | **Local vol (Dupire)** | Perfect fit; but distrust its forward skew and smile dynamics |
| FX barriers/exotics where both fit *and* dynamics matter | **SLV hybrid** | The industry compromise |
| Short- and long-dated smiles jointly, one model | **Double Heston** | Fast + slow variance factors |
| Research-grade consistency between realized-vol behavior and the surface | **Rough Heston / rough Bergomi** | One $H$ fits both P and Q sides |
| Forecasting realized vol; VaR; position sizing (no options involved) | **GARCH family (P-side)** | Right tool — don't calibrate a Heston to do a GARCH's job |

Meta-rules: **(1)** identify which *feature of the surface or the dynamics* your trade is actually exposed to, and pick the model whose parameters own that feature; **(2)** parameter count trades against identifiability — Heston's 5 are already hard to pin down from one day's surface (regularize toward yesterday's calibration); **(3)** a model that fits today's surface but implies absurd dynamics will hedge you wrong even while pricing right — local vol is the canonical example.

---

<a name="features"></a>
## 7. Common Features & Common Failure Modes

**The family resemblances** (from the sheet's red box, expanded): leverage effect ($\rho < 0$) creating skew; volatility clustering; mean reversion in variance (except SABR, deliberately); smiles produced endogenously by randomizing vol (Hull-White mixing intuition: a mixture of lognormals has fat tails).

**The recurring failure modes to design against:**
1. **Simulation of square-root processes.** Naive Euler on CIR variance goes negative ⇒ NaN. Full-truncation Euler minimum; Andersen QE for production. (We caught exactly this — plus worse — in the reference Heston MC; master doc §7.4 and bug catalog #9–10.)
2. **Calibration non-convexity & identifiability.** $\kappa$ and $\sigma$ trade off against each other; single-expiry fits are underdetermined (we saw the same pathology in the Merton calibration, master doc bug #15). Mitigations: fit whole surfaces, IV-space objectives, vega weighting, warm starts from prior day, penalize parameter jumps.
3. **Feller violations** in calibrated Heston params — accept for CF pricing, respect in simulation scheme choice.
4. **Wing arbitrage in asymptotic formulas** (SABR's Hagan expansion at low strikes/long expiry) — check density positivity before shipping a smile fit.
5. **P/Q conflation** — calibrated Q-parameters (e.g., Heston $\kappa, \theta$) are *not* forecasts of physical vol; the variance risk premium sits between them, and it is large.

---

<a name="changelog"></a>
## 8. Changelog & Backlog

**v0.1 — 2026-07-10.** Initial version from: handwritten SV models sheet (Heston/SABR/Rough Heston/3-2/Bates with SDEs), "Pricing Models Used in Derivatives" overview sheet, SV evolution timeline graphic + LinkedIn text (dates reconciled against the literature), Hull-White & local vol & double Heston added from the accompanying write-up, ARCH/GARCH section written from theory + code-level study of `Dannymjdavis/VolatilityPredictionProject` (pipeline: ADF/KPSS → ARIMA/Ljung-Box → het_arch → BIC grid → GARCH(1,1) winner). Cross-linked to `papers/2014-gjr-volatility-is-rough.md` and `option-pricing-models.md`.

**v0.2 — 2026-07-14.** §2 (P vs. Q) condensed to a summary; canonical expanded treatment moved to the new standalone `core-concepts.md` (cross-cutting concepts no longer live under a model-family doc).

**Backlog:** (1) SLV mechanics note (particle method calibration); (2) variance swaps & the model-free VIX construction (bridges §2's P/Q gap and is the natural next study topic given VIX futures curve work already in the vol repo); (3) Heston-Nandi GARCH option pricing curiosity note; (4) out-of-sample GARCH forecast evaluation study (QLIKE, DM tests) mirrored as a `dlab` module spec; (5) primary-paper reviews to layer in when added to the project library: Heston (1993), Hagan et al. (2002), Bates (1996), El Euch-Rosenbaum (2018).
